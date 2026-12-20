// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include <unistd.h>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/scm_rev.h"
#include "core/core.h"
#include "video_core/nx2_prov.h"

extern char** environ;

namespace VideoCommon::Prov {
namespace {

const char* Directory() {
    static const char* const dir = [] {
        const char* value = std::getenv("EDEN_NX2_PROV");
        return value != nullptr && value[0] != '\0' ? value : nullptr;
    }();
    return dir;
}

u64 EnvU64(const char* name, u64 fallback) {
    const char* value = std::getenv(name);
    return value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 10) : fallback;
}

struct Recorder {
    ~Recorder();

    std::mutex mutex;
    std::FILE* file{};
    u64 window{};
    u64 bytes{};
    u64 budget{EnvU64("EDEN_NX2_PROV_MAX_MB", 512) << 20};
    u64 drain_presents{EnvU64("EDEN_NX2_PROV_DRAIN", 4)};
    u64 drain_left{};
    bool truncated{};
    bool manifest_written{};
    std::string line;
    std::map<u64, Writer> writers; ///< by interval begin; intervals never overlap
    std::unordered_set<u64> interned;
    std::vector<std::function<void(bool)>> window_listeners;
    std::vector<std::function<void(u64)>> present_listeners;
    std::vector<std::function<void()>> close_listeners;
};

Recorder& Get() {
    static Recorder recorder;
    return recorder;
}

std::atomic<bool> g_recording{false};
std::atomic<u64> g_seq{0};
std::atomic<u64> g_window{0};

struct ThreadState {
    Origin origin{};
    u64 writer{};
    u64 draw{};
    std::string ssbos;
    std::string images;
    std::string textures;
};
thread_local ThreadState t_state;

/// Under the recorder's lock.
u64 WriteLocked(Recorder& r, u64 seq, std::string_view kind, std::string_view body) {
    // Window events are written past the budget too.
    const bool event = kind == "win";
    if (r.file == nullptr || (r.truncated && !event)) {
        return 0;
    }
    const u64 present = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    r.line.clear();
    fmt::format_to(std::back_inserter(r.line), R"({{"k":"{}","s":{},"p":{})", kind, seq, present);
    if (!body.empty()) {
        r.line += ',';
        r.line += body;
    }
    r.line += "}\n";
    if (!event && r.bytes + r.line.size() > r.budget) {
        r.truncated = true;
        r.line = fmt::format(R"({{"k":"trunc","s":{},"p":{},"bytes":{}}})"
                             "\n",
                             seq, present, r.bytes);
        std::fwrite(r.line.data(), 1, r.line.size(), r.file);
        std::fflush(r.file);
        LOG_WARNING(HW_GPU, "Provenance window {} reached EDEN_NX2_PROV_MAX_MB: records dropped",
                    r.window);
        return 0;
    }
    std::fwrite(r.line.data(), 1, r.line.size(), r.file);
    r.bytes += r.line.size();
    return seq;
}

void WriteManifest(Recorder& r, const std::filesystem::path& dir) {
    std::string env;
    for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
        const std::string_view text{*entry};
        if (!text.starts_with("EDEN_NX2_")) {
            continue;
        }
        const size_t equals = text.find('=');
        if (equals == std::string_view::npos) {
            continue;
        }
        if (!env.empty()) {
            env += ',';
        }
        env += Quote(text.substr(0, equals));
        env += ':';
        env += Quote(text.substr(equals + 1));
    }
    std::error_code error;
    const auto cwd = std::filesystem::current_path(error);
    const std::string manifest = fmt::format(
        R"({{"version":1,"time":{},"pid":{},"scm_rev":{},"scm_branch":{},"scm_desc":{},)"
        R"("build":{},"config_dir":{},"cwd":{},"budget_mb":{},"drain_presents":{},"env":{{{}}}}})"
        "\n",
        static_cast<u64>(std::time(nullptr)), static_cast<u64>(getpid()),
        Quote(Common::g_scm_rev), Quote(Common::g_scm_branch), Quote(Common::g_scm_desc),
        Quote(Common::g_build_fullname),
        Quote(Common::FS::GetEdenPathString(Common::FS::EdenPath::ConfigDir)),
        Quote(cwd.string()), r.budget >> 20, r.drain_presents, env);
    if (std::FILE* file = std::fopen((dir / "manifest.json").string().c_str(), "wb")) {
        std::fwrite(manifest.data(), 1, manifest.size(), file);
        std::fclose(file);
    }
    r.manifest_written = true;
}

/// Under the recorder's lock. `cut`: the process exits with the window (or its drain) open.
void CloseFile(Recorder& r, bool cut = false) {
    if (r.file == nullptr) {
        return;
    }
    WriteLocked(r, ++g_seq, "win", fmt::format(R"("ev":"close","w":{},"bytes":{}{})", r.window,
                                               r.bytes, cut ? R"(,"cut":true)" : ""));
    std::fclose(r.file);
    r.file = nullptr;
    g_recording.store(false, std::memory_order_relaxed);
    if (!cut) {
        // Not at exit: the logger may be gone then.
        LOG_INFO(HW_GPU, "Provenance window {} closed ({} bytes)", r.window, r.bytes);
    }
}

/// Under the recorder's lock.
void OpenWindow(Recorder& r, u64 present) {
    CloseFile(r);
    const std::filesystem::path dir{Directory()};
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (!r.manifest_written) {
        WriteManifest(r, dir);
    }
    ++r.window;
    g_window.store(r.window, std::memory_order_relaxed);
    const auto path = dir / fmt::format("w{:03}.jsonl", r.window);
    r.file = std::fopen(path.string().c_str(), "wb");
    if (r.file == nullptr) {
        LOG_ERROR(HW_GPU, "Provenance: cannot create {}", path.string());
        return;
    }
    // stdio owns the buffer: it lives until fclose, wherever that happens.
    std::setvbuf(r.file, nullptr, _IOFBF, 1 << 20);
    r.bytes = 0;
    r.truncated = false;
    r.drain_left = 0;
    r.writers.clear();
    r.interned.clear();
    g_recording.store(true, std::memory_order_relaxed);
    WriteLocked(r, ++g_seq, "win", fmt::format(R"("ev":"begin","w":{},"present":{})", r.window,
                                               present));
    LOG_INFO(HW_GPU, "Provenance window {} opened at present {}: {}", r.window, present,
             path.string());
}

Recorder::~Recorder() {
    // Static destruction at exit: hooks still running on other threads find no file.
    detail::g_on.store(false, std::memory_order_relaxed);
    std::scoped_lock lock{mutex};
    CloseFile(*this, true);
}

void AppendBinding(std::string& list, std::string_view entry) {
    list += list.empty() ? '[' : ',';
    list += entry;
}

std::string TakeList(std::string& list) {
    if (list.empty()) {
        return "[]";
    }
    std::string result = std::move(list);
    list.clear();
    result += ']';
    return result;
}

} // Anonymous namespace

bool Enabled() {
    return Directory() != nullptr;
}

bool Recording() {
    return g_recording.load(std::memory_order_relaxed);
}

u64 Window() {
    return g_window.load(std::memory_order_relaxed);
}

void OnPresent(u64 present, bool trigger_active) {
    if (!Enabled()) {
        return;
    }
    auto& r = Get();
    // Listeners run outside the lock (they write records).
    const auto copy = [&r](const auto& listeners) {
        std::scoped_lock lock{r.mutex};
        return listeners;
    };
    const auto run_present_listeners = [&] {
        for (const auto& listener : copy(r.present_listeners)) {
            listener(present);
        }
    };
    const auto run_close_listeners = [&] {
        for (const auto& listener : copy(r.close_listeners)) {
            listener();
        }
    };
    if (trigger_active && !On()) {
        if (Recording()) {
            // The next window cuts the previous one's drain short.
            run_close_listeners();
        }
        {
            std::scoped_lock lock{r.mutex};
            OpenWindow(r, present);
            if (r.file == nullptr) {
                return;
            }
            detail::g_on.store(true, std::memory_order_relaxed);
        }
        for (const auto& listener : copy(r.window_listeners)) {
            listener(true);
        }
    } else if (!trigger_active && On()) {
        // Still On(): the end listeners' records land in the window.
        for (const auto& listener : copy(r.window_listeners)) {
            listener(false);
        }
        std::scoped_lock lock{r.mutex};
        detail::g_on.store(false, std::memory_order_relaxed);
        WriteLocked(r, ++g_seq, "win",
                    fmt::format(R"("ev":"end","w":{},"present":{},"drain":{})", r.window, present,
                                r.drain_presents));
        if (r.file != nullptr) {
            std::fflush(r.file);
        }
        r.drain_left = r.drain_presents;
        return;
    } else if (!On()) {
        if (!Recording()) {
            return;
        }
        // The drain: the listeners collect late results (and start nothing new, see On()).
        run_present_listeners();
        bool close;
        {
            std::scoped_lock lock{r.mutex};
            close = r.file != nullptr && r.drain_left == 0;
            if (r.drain_left != 0) {
                --r.drain_left;
            }
        }
        if (close) {
            run_close_listeners();
            std::scoped_lock lock{r.mutex};
            CloseFile(r);
        }
        return;
    }
    run_present_listeners();
}

u64 NextSeq() {
    return ++g_seq;
}

u64 Write(std::string_view kind, std::string_view body) {
    if (!Recording()) {
        return 0;
    }
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    return WriteLocked(r, ++g_seq, kind, body);
}

u64 WriteReserved(u64 seq, std::string_view kind, std::string_view body) {
    if (!Recording() || seq == 0) {
        return 0;
    }
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    return WriteLocked(r, seq, kind, body);
}

bool Intern(u64 key) {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    return r.interned.insert(key).second;
}

void NoteWrite(u64 daddr, u64 size, u32 kind, u64 seq) {
    if (!On() || size == 0) {
        return;
    }
    const u64 end = daddr + size;
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    auto& map = r.writers;
    auto it = map.upper_bound(daddr);
    if (it != map.begin() && std::prev(it)->second.end > daddr) {
        --it;
    }
    // Cut the overlapped intervals; keep what lies outside [daddr, end).
    std::optional<Writer> left, right;
    while (it != map.end() && it->second.begin < end) {
        const Writer old = it->second;
        if (old.begin < daddr) {
            left = Writer{old.seq, old.kind, old.begin, daddr};
        }
        if (old.end > end) {
            right = Writer{old.seq, old.kind, end, old.end};
        }
        it = map.erase(it);
    }
    if (left) {
        map.emplace(left->begin, *left);
    }
    if (right) {
        map.emplace(right->begin, *right);
    }
    map.emplace(daddr, Writer{seq, kind, daddr, end});
}

std::optional<Writer> LastWriter(u64 daddr, u64 size) {
    if (!Recording()) {
        return std::nullopt;
    }
    const u64 end = daddr + (size != 0 ? size : 1);
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    const auto& map = r.writers;
    auto it = map.upper_bound(daddr);
    if (it != map.begin() && std::prev(it)->second.end > daddr) {
        --it;
    }
    std::optional<Writer> latest;
    for (; it != map.end() && it->second.begin < end; ++it) {
        if (!latest || it->second.seq > latest->seq) {
            latest = it->second;
        }
    }
    return latest;
}

Origin& CurrentOrigin() {
    Origin& origin = t_state.origin;
    if (const u64 window = Window(); origin.window != window) {
        origin = Origin{.sub = 0, .pbe = 0, .mac = 0, .window = window};
    }
    return origin;
}

u64& CurrentWriter() {
    return t_state.writer;
}

u64 CurrentDrawSeq() {
    return t_state.draw;
}

void SetCurrentDrawSeq(u64 seq) {
    t_state.draw = seq;
}

void ClearBindings() {
    t_state.ssbos.clear();
    t_state.images.clear();
    t_state.textures.clear();
}

void NoteSsbo(u32 stage, u64 va, u64 daddr, u64 size, bool written) {
    const auto writer = LastWriter(daddr, size);
    AppendBinding(t_state.ssbos, fmt::format("[{},\"{:x}\",{},{},{},\"{:x}\"]", stage, va, size,
                                             written ? 1 : 0, writer ? writer->seq : 0, daddr));
}

void NoteImage(u64 va, bool written) {
    AppendBinding(t_state.images, fmt::format("[\"{:x}\",{}]", va, written ? 1 : 0));
}

void NoteTexture(u32 stage, u64 va, u32 kind) {
    AppendBinding(t_state.textures, fmt::format("[{},\"{:x}\",{}]", stage, va, kind));
}

std::string TakeSsbos() {
    return TakeList(t_state.ssbos);
}

std::string TakeImages() {
    return TakeList(t_state.images);
}

std::string TakeTextures() {
    return TakeList(t_state.textures);
}

void AddWindowListener(std::function<void(bool begin)> listener) {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    r.window_listeners.push_back(std::move(listener));
}

void AddPresentListener(std::function<void(u64 present)> listener) {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    r.present_listeners.push_back(std::move(listener));
}

void AddCloseListener(std::function<void()> listener) {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    r.close_listeners.push_back(std::move(listener));
}

std::string Quote(std::string_view text) {
    std::string result;
    result.reserve(text.size() + 2);
    result += '"';
    for (const char c : text) {
        switch (c) {
        case '"':
            result += "\\\"";
            break;
        case '\\':
            result += "\\\\";
            break;
        case '\n':
            result += "\\n";
            break;
        case '\t':
            result += "\\t";
            break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                result += fmt::format("\\u{:04x}", static_cast<unsigned>(c));
            } else {
                result += c;
            }
        }
    }
    result += '"';
    return result;
}

} // namespace VideoCommon::Prov
