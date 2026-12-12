// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/nx2_switches.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <climits>
#include <csignal>
#include <mach-o/dyld.h>
#include <spawn.h>
#include "common/fs/path_util.h"
#endif

#include "common/logging.h"
#include "common/settings.h"
#include "common/settings_common.h"

#ifndef _WIN32
extern char** environ;
#endif

namespace Common::Nx2Switches {

namespace {

constexpr SwitchInfo kRegistry[] = {
#include "common/nx2_switch_registry.inc"
};

/// Set by the switch loader before its re-exec; the new image reads and removes it first thing.
/// Not an EDEN_/MESA_/KK_/MTL_ name, so no switch log or manifest would ever list it.
constexpr const char* kOriginVar = "GLANTINE_SWITCH_ORIGIN";
constexpr const char* kMarker = "EDEN_NX2_SWITCHES_APPLIED";

using StringMap = std::map<std::string, std::string, std::less<>>;

struct StartupState {
    bool loaded{};
    /// argv[0] as started (owned: QApplication compacts the live argv). A relaunch passes only
    /// this, like a Finder launch: it returns to the library and never boots a game again.
    std::string argv0;
    std::filesystem::path cwd;
    std::filesystem::path exe_dir;
    std::filesystem::path template_path;
    /// NAME=VALUE entries of the real environment (no file-originated variables, no marker).
    std::vector<std::string> real_environment;
    std::set<std::string, std::less<>> real_names;
    std::map<std::string, Source, std::less<>> file_origin;
    StringMap values; ///< Registry env names set at start
    StringMap bundle_default;
    StringMap bundle_template;
};

StartupState& State() {
    static StartupState state;
    return state;
}

std::mutex pending_mutex;
std::vector<std::pair<std::string, std::string>> pending; ///< (id, value), in change order
Settings::Linkage* ui_linkage{};
bool relaunch_requested{};
/// The updater relaunches the app itself (SuppressRelaunch): no second start.
bool relaunch_suppressed{};

using Merged = std::map<std::string, std::pair<std::string, Source>, std::less<>>;

struct FileStamp {
    bool exists{};
    std::filesystem::file_time_type time{};
    std::uintmax_t size{};
    bool operator==(const FileStamp&) const = default;
};

struct MergedCache {
    std::mutex mutex;
    bool valid{};
    std::array<FileStamp, 3> stamps{};
    Merged merged;
};

MergedCache& Cache() {
    static MergedCache cache;
    return cache;
}

char OriginTag(Source source) {
    switch (source) {
    case Source::BundleTemplate:
        return 'R';
    case Source::BundleDefault:
        return 'M';
    default:
        return 'U';
    }
}

Source OriginSource(char tag) {
    return tag == 'R' ? Source::BundleTemplate
                      : (tag == 'M' ? Source::BundleDefault : Source::UserFile);
}

std::string EncodeOrigin(const std::map<std::string, Source, std::less<>>& origin) {
    std::string text;
    for (const auto& [name, source] : origin) {
        text += OriginTag(source);
        text += ':';
        text += name;
        text += '\n';
    }
    return text;
}

void DecodeOrigin(std::string_view text, std::map<std::string, Source, std::less<>>& origin) {
    while (!text.empty()) {
        const size_t end = text.find('\n');
        const std::string_view line = text.substr(0, end);
        if (line.size() > 2 && line[1] == ':') {
            origin.insert_or_assign(std::string{line.substr(2)}, OriginSource(line[0]));
        }
        if (end == std::string_view::npos) {
            break;
        }
        text.remove_prefix(end + 1);
    }
}

// Next to the data (Common::FS, path_util.cpp); read before the path manager exists.
std::filesystem::path UserFileFromEnvironment() {
    if (const char* home = std::getenv("HOME")) {
        return std::filesystem::path{home} / "Library" / "Application Support" / "Glantine" /
               "nx2_switches.txt";
    }
    return {};
}

FileStamp Stamp(const std::filesystem::path& path) {
    std::error_code ec;
    FileStamp stamp;
    if (path.empty() || !std::filesystem::is_regular_file(path, ec)) {
        return stamp;
    }
    stamp.exists = true;
    stamp.time = std::filesystem::last_write_time(path, ec);
    stamp.size = std::filesystem::file_size(path, ec);
    return stamp;
}

/// The files merged in precedence order, each name with its value and file; parsed again only
/// when a file's modification time or size changed.
Merged MergedFiles() {
    const std::array<std::filesystem::path, 3> paths{BundleTemplateFilePath(),
                                                     BundleDefaultFilePath(), UserFilePath()};
    constexpr std::array<Source, 3> sources{Source::BundleTemplate, Source::BundleDefault,
                                            Source::UserFile};
    std::array<FileStamp, 3> stamps;
    for (size_t i = 0; i < paths.size(); ++i) {
        stamps[i] = Stamp(paths[i]);
    }
    MergedCache& cache = Cache();
    std::scoped_lock lock{cache.mutex};
    if (cache.valid && cache.stamps == stamps) {
        return cache.merged;
    }
    Merged merged;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (!stamps[i].exists) {
            continue;
        }
        for (auto& [name, value] : ParseSwitchFile(paths[i])) {
            merged.insert_or_assign(name, std::pair{std::move(value), sources[i]});
        }
    }
    cache.stamps = stamps;
    cache.merged = merged;
    cache.valid = true;
    return merged;
}

void InvalidateMergedFiles() {
    MergedCache& cache = Cache();
    std::scoped_lock lock{cache.mutex};
    cache.valid = false;
}

/// Name of an active line of a switch file as ParseSwitchFile reads it, or "".
std::string LineName(std::string line) {
    line.erase(0, line.find_first_not_of(" \t\r\""));
    if (line.empty() || line[0] == '#') {
        return {};
    }
    const auto eq = line.find('=');
    if (eq == std::string::npos) {
        return {};
    }
    std::string name = line.substr(0, eq);
    name.erase(name.find_last_not_of(" \t") + 1);
    return name;
}

bool Fail(std::string* error, std::string text) {
    if (error != nullptr) {
        *error = std::move(text);
    }
    return false;
}

const SwitchInfo* FindUserFileRow(std::string_view id, std::string* error) {
    const SwitchInfo* const info = Find(id);
    if (info == nullptr) {
        Fail(error, "unknown switch");
        return nullptr;
    }
    if (info->kind != SwitchKind::Env) {
        Fail(error, "not an environment switch");
        return nullptr;
    }
    return info;
}

/// The file a (chain of) symlink(s) points to, so an edit replaces the target, not the link.
std::filesystem::path ResolveLinks(std::filesystem::path path) {
    std::error_code ec;
    for (int depth = 0; depth < 16 && std::filesystem::is_symlink(path, ec); ++depth) {
        std::filesystem::path target = std::filesystem::read_symlink(path, ec);
        if (ec) {
            break;
        }
        path = target.is_absolute() ? target : path.parent_path() / target;
    }
    return path;
}

#ifndef _WIN32
struct LockFile {
    int fd{-1};
    ~LockFile() {
        if (fd >= 0) {
            close(fd);
        }
    }
};
#endif

/// Rewrites the user file with NAME's active lines replaced by `line` (removed when empty).
/// Writers are serialised by an flock on "<file>.lock"; the new content goes to a unique temp
/// file in the same directory that replaces the file atomically with its mode kept. A file that
/// exists but cannot be read is never replaced.
bool EditUserFile(std::string_view name, const std::string& line, std::string* error) {
#ifdef _WIN32
    return Fail(error, "not supported on this platform");
#else
    const std::filesystem::path user_path = UserFilePath();
    if (user_path.empty()) {
        return Fail(error, "no home directory");
    }
    const std::filesystem::path path = ResolveLinks(user_path);
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        return Fail(error, path.parent_path().string() + ": " + ec.message());
    }
    LockFile lock;
    const std::string lock_path = path.string() + ".lock";
    lock.fd = open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock.fd < 0 || flock(lock.fd, LOCK_EX) != 0) {
        return Fail(error, lock_path + ": " + std::strerror(errno));
    }

    std::vector<std::string> lines;
    mode_t mode = 0644;
    struct stat info {};
    if (stat(path.c_str(), &info) == 0) {
        mode = info.st_mode & 07777;
        std::ifstream in{path};
        if (!in) {
            return Fail(error, "cannot read " + path.string());
        }
        std::string text;
        while (std::getline(in, text)) {
            lines.push_back(std::move(text));
        }
        if (in.bad()) {
            return Fail(error, "cannot read " + path.string());
        }
    } else if (errno != ENOENT) {
        return Fail(error, path.string() + ": " + std::strerror(errno));
    }

    bool placed = false;
    std::string content;
    for (const auto& text : lines) {
        if (LineName(text) != name) {
            content += text;
            content += '\n';
            continue;
        }
        if (!placed && !line.empty()) {
            content += line;
            content += '\n';
        }
        placed = true;
    }
    if (!placed && !line.empty()) {
        content += line;
        content += '\n';
    }

    std::string temp = (path.parent_path() / ("." + path.filename().string() + ".XXXXXX")).string();
    const int fd = mkstemp(temp.data());
    if (fd < 0) {
        return Fail(error, temp + ": " + std::strerror(errno));
    }
    // The first step that fails names the error.
    std::string failure;
    const auto step = [&failure](bool ok, const char* what) {
        if (!ok && failure.empty()) {
            failure = std::string{what} + ": " + std::strerror(errno);
        }
    };
    step(fchmod(fd, mode) == 0, "chmod");
    for (size_t done = 0; failure.empty() && done < content.size();) {
        const ssize_t written = write(fd, content.data() + done, content.size() - done);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        step(written > 0, "write");
        done += written > 0 ? size_t(written) : 0;
    }
    if (failure.empty()) {
        step(fsync(fd) == 0, "fsync");
    }
    step(close(fd) == 0, "close");
    if (failure.empty()) {
        step(rename(temp.c_str(), path.c_str()) == 0, "rename");
    }
    if (!failure.empty()) {
        unlink(temp.c_str());
        return Fail(error, "cannot write " + path.string() + " (" + failure + ")");
    }
    InvalidateMergedFiles();
    // Make the rename itself durable. The new content is already in place either way.
    const int dir = open(path.parent_path().c_str(), O_RDONLY | O_CLOEXEC);
    const bool synced = dir >= 0 && fsync(dir) == 0;
    const int sync_errno = errno;
    if (dir >= 0) {
        close(dir);
    }
    if (!synced) {
        return Fail(error, "written, but syncing the folder failed: " +
                               std::string{std::strerror(sync_errno)});
    }
    return true;
#endif
}

Settings::Linkage* LinkageOf(SwitchKind kind) {
    return kind == SwitchKind::Setting ? &Settings::values.linkage : ui_linkage;
}

} // Anonymous namespace

std::span<const SwitchInfo> Registry() {
    return kRegistry;
}

const SwitchInfo* Find(std::string_view id) {
    const auto it = std::ranges::find(kRegistry, id, &SwitchInfo::id);
    return it != std::end(kRegistry) ? &*it : nullptr;
}

const SwitchInfo* FindEnv(std::string_view env_name) {
    const auto it = std::ranges::find_if(kRegistry, [env_name](const SwitchInfo& info) {
        return info.kind == SwitchKind::Env && info.name == env_name;
    });
    return it != std::end(kRegistry) ? &*it : nullptr;
}

std::vector<std::string_view> Choices(const SwitchInfo& info) {
    std::vector<std::string_view> out;
    std::string_view text = info.choices;
    while (!text.empty()) {
        const size_t bar = text.find('|');
        out.push_back(text.substr(0, bar));
        if (bar == std::string_view::npos) {
            break;
        }
        text.remove_prefix(bar + 1);
    }
    return out;
}

StringMap ParseSwitchFile(const std::filesystem::path& path) {
    StringMap switches;
    std::ifstream file{path};
    if (!file) {
        return switches;
    }
    std::string line;
    while (std::getline(file, line)) {
        line.erase(0, line.find_first_not_of(" \t\r\""));
        line.erase(line.find_last_not_of(" \t\r\"") + 1);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string name = line.substr(0, eq);
        std::string value = line.substr(eq + 1);
        name.erase(name.find_last_not_of(" \t") + 1);
        value.erase(0, value.find_first_not_of(" \t\""));
        if (!name.empty()) {
            switches.insert_or_assign(std::move(name), std::move(value));
        }
    }
    return switches;
}

std::filesystem::path UserFilePath() {
    return UserFileFromEnvironment();
}

std::filesystem::path BundleDefaultFilePath() {
    const auto& dir = State().exe_dir;
    return dir.empty() ? std::filesystem::path{} : dir / "nx2_switches.txt";
}

std::filesystem::path BundleTemplateFilePath() {
#ifdef __APPLE__
    StartupState& state = State();
    if (state.template_path.empty()) {
        state.template_path =
            Common::FS::GetBundleDirectory() / "Contents/Resources/nx2_switches.txt";
    }
    return state.template_path;
#else
    return {};
#endif
}

void LoadAtStartup(char* argv[]) {
    StartupState& state = State();
    state.argv0 = argv[0];
    std::error_code cwd_ec;
    state.cwd = std::filesystem::current_path(cwd_ec);
    std::error_code ec;
    const std::filesystem::path exe = std::filesystem::absolute(argv[0], ec);
    if (!ec) {
        state.exe_dir = exe.parent_path();
    }

    // Provenance from the image before the re-exec: remove it before anything reads environ.
    const bool after_reexec = std::getenv(kOriginVar) != nullptr;
    if (after_reexec) {
        DecodeOrigin(std::getenv(kOriginVar), state.file_origin);
#ifndef _WIN32
        unsetenv(kOriginVar);
#endif
    }

    // Files in precedence order (later wins); the real environment wins over all of them.
    std::map<std::string, std::pair<std::string, Source>, std::less<>> switches;
    const auto add = [&switches](const std::filesystem::path& path, Source source,
                                 StringMap* keep) {
        StringMap parsed = ParseSwitchFile(path);
        for (const auto& [name, value] : parsed) {
            switches.insert_or_assign(name, std::pair{value, source});
        }
        if (keep != nullptr) {
            *keep = std::move(parsed);
        }
    };
#ifdef __APPLE__
    add(BundleTemplateFilePath(), Source::BundleTemplate, &state.bundle_template);
#endif
    if (!ec) {
        add(state.exe_dir / "nx2_switches.txt", Source::BundleDefault, &state.bundle_default);
    }
    add(UserFileFromEnvironment(), Source::UserFile, nullptr);

    bool newly_set = false;
    for (const auto& [name, entry] : switches) {
        if (std::getenv(name.c_str()) != nullptr) {
            continue;
        }
#ifdef _WIN32
        _putenv_s(name.c_str(), entry.first.c_str());
#else
        setenv(name.c_str(), entry.first.c_str(), 1);
#endif
        state.file_origin.insert_or_assign(name, entry.second);
        newly_set = true;
    }

#ifndef _WIN32
    // The real environment: what a clean relaunch starts with.
    for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
        const std::string_view text{*entry};
        const std::string_view name = text.substr(0, text.find('='));
        // The marker never counts as real: exported by an outer launcher it would make a
        // relaunched image skip its re-exec.
        if (state.file_origin.contains(name) || name == kMarker) {
            continue;
        }
        state.real_environment.emplace_back(text);
        state.real_names.emplace(name);
    }
#endif
    for (const SwitchInfo& info : kRegistry) {
        if (info.kind != SwitchKind::Env) {
            continue;
        }
        const std::string name{info.name};
        if (const char* value = std::getenv(name.c_str())) {
            state.values.insert_or_assign(name, value);
        }
    }
    state.loaded = true;

#ifdef __APPLE__
    // Several switches are read by static initialisers (Nx2Perf::enabled, the frame timeline):
    // they ran before main, so a switch set only here is missed by them and a GUI run differs
    // from a CLI run with the same switches. Re-executing the same image keeps the pid (so
    // LaunchServices keeps tracking the app) and runs the initialisers with the switches in the
    // environment; the marker stops the second image from doing it again.
    if (newly_set && std::getenv(kMarker) == nullptr) {
        setenv(kMarker, "1", 1);
        setenv(kOriginVar, EncodeOrigin(state.file_origin).c_str(), 1);
        char path[PATH_MAX];
        uint32_t size = sizeof(path);
        if (_NSGetExecutablePath(path, &size) == 0) {
            char resolved[PATH_MAX];
            execv(realpath(path, resolved) != nullptr ? resolved : path, argv);
        }
        // Only reached when execv failed: run on, with the static-init switches missing.
        unsetenv(kOriginVar);
        std::fprintf(stderr, "nx2cfg re-exec failed: %s\n", std::strerror(errno));
    }
#endif
}

std::vector<std::pair<std::string, Source>> FileOriginated() {
    const auto& origin = State().file_origin;
    return {origin.begin(), origin.end()};
}

std::optional<Effective> Query(std::string_view id) {
    const SwitchInfo* const info = Find(id);
    if (info == nullptr) {
        return std::nullopt;
    }
    Effective out;
    if (info->kind == SwitchKind::Env) {
        const StartupState& state = State();
        const auto value = state.values.find(info->name);
        out.set = value != state.values.end();
        out.value = out.set ? value->second : std::string{};
        const auto origin = state.file_origin.find(info->name);
        if (origin != state.file_origin.end()) {
            out.source = origin->second;
        } else if (out.set) {
            out.source = Source::Environment;
            out.locked = true;
        }
        if (const auto it = state.bundle_default.find(info->name);
            it != state.bundle_default.end()) {
            out.default_value = it->second;
        } else if (const auto tmpl = state.bundle_template.find(info->name);
                   tmpl != state.bundle_template.end()) {
            out.default_value = tmpl->second;
        } else {
            out.default_value = info->default_value;
        }
        if (!out.locked) {
            const auto merged = MergedFiles();
            const auto next = merged.find(info->name);
            const bool next_set = next != merged.end();
            const std::string next_value = next_set ? next->second.first : std::string{};
            if (next_set != out.set || next_value != out.value) {
                out.next = next_value;
                out.next_set = next_set;
            }
        }
        return out;
    }
    Settings::BasicSetting* const setting = FindSetting(*info);
    if (setting == nullptr) {
        return std::nullopt;
    }
    out.set = true;
    out.value = setting->ToString();
    out.default_value = setting->DefaultToString();
    if (setting->Switchable() && !setting->UsingGlobal()) {
        out.source = Source::GameOverride;
    } else if (setting->ToStringGlobal() != out.default_value) {
        out.source = Source::UserSetting;
    }
    std::scoped_lock lock{pending_mutex};
    for (const auto& [pending_id, value] : pending) {
        if (pending_id == id) {
            out.next = value;
            out.next_set = true;
        }
    }
    return out;
}

bool WriteUserValue(std::string_view id, std::string_view value, std::string* error) {
    const SwitchInfo* const info = FindUserFileRow(id, error);
    if (info == nullptr) {
        return false;
    }
    if (value.find_first_of(std::string_view{"\r\n\0", 3}) != std::string_view::npos) {
        return Fail(error, "the value has a line break");
    }
    constexpr std::string_view trimmed = " \t\"";
    if (!value.empty() && (trimmed.find(value.front()) != std::string_view::npos ||
                           trimmed.find(value.back()) != std::string_view::npos)) {
        return Fail(error, "the value starts or ends with a blank or a quote");
    }
    return EditUserFile(info->name, std::string{info->name} + '=' + std::string{value}, error);
}

bool RemoveUserValue(std::string_view id, std::string* error) {
    const SwitchInfo* const info = FindUserFileRow(id, error);
    return info != nullptr && EditUserFile(info->name, {}, error);
}

bool SetUserFlag(std::string_view id, bool on, std::string* error) {
    const SwitchInfo* const info = FindUserFileRow(id, error);
    if (info == nullptr) {
        return false;
    }
    if (info->type == SwitchType::Presence) {
        return on ? WriteUserValue(id, info->on, error) : RemoveUserValue(id, error);
    }
    if (info->type != SwitchType::Bool) {
        return Fail(error, "not an on/off switch");
    }
    return WriteUserValue(id, on ? info->on : info->off, error);
}

bool RelaunchPending() {
    const StartupState& state = State();
    const auto merged = MergedFiles();
    std::set<std::string, std::less<>> names;
    for (const auto& [name, source] : state.file_origin) {
        names.insert(name);
    }
    for (const auto& [name, entry] : merged) {
        names.insert(name);
    }
    for (const auto& name : names) {
        if (state.real_names.contains(name)) {
            continue; // the environment wins either way
        }
        const auto now = state.values.find(name);
        const auto next = merged.find(name);
        const bool now_set = now != state.values.end();
        const bool next_set = next != merged.end();
        if (!FindEnv(name)) {
            // Not a registry name: its start value was not captured; compare with the origin.
            if (state.file_origin.contains(name) != next_set) {
                return true;
            }
            continue;
        }
        if (now_set != next_set || (now_set && now->second != next->second.first)) {
            return true;
        }
    }
    return false;
}

void RequestRelaunch(bool relaunch) {
    relaunch_requested = relaunch;
}

void SuppressRelaunch() {
    relaunch_suppressed = true;
}

void AllowRelaunch() {
    relaunch_suppressed = false;
}

bool ConsumeRelaunchRequest() {
    return std::exchange(relaunch_requested, false) && !relaunch_suppressed;
}

bool RelaunchNow() {
#ifdef __APPLE__
    StartupState& state = State();
    if (!state.loaded) {
        return false;
    }
    char path[PATH_MAX];
    uint32_t size = sizeof(path);
    if (_NSGetExecutablePath(path, &size) != 0) {
        return false;
    }
    char resolved[PATH_MAX];
    const char* const exe = realpath(path, resolved) != nullptr ? resolved : path;
    std::vector<char*> envp;
    envp.reserve(state.real_environment.size() + 1);
    for (std::string& entry : state.real_environment) {
        envp.push_back(entry.data());
    }
    envp.push_back(nullptr);
    std::array<char*, 2> args{state.argv0.data(), nullptr};

    LOG_INFO(Frontend, "Relaunching to apply the switch files");
    Common::Log::Stop();
    std::fflush(nullptr);

    // CLOEXEC_DEFAULT: only the standard streams survive, like a fresh launch; the signal mask
    // and handlers start clean.
    const auto spawn = [&](short extra_flags, pid_t* pid) {
        posix_spawnattr_t attr;
        posix_spawn_file_actions_t actions;
        posix_spawnattr_init(&attr);
        posix_spawn_file_actions_init(&actions);
        sigset_t no_signals;
        sigset_t all_signals;
        sigemptyset(&no_signals);
        sigfillset(&all_signals);
        posix_spawnattr_setsigmask(&attr, &no_signals);
        posix_spawnattr_setsigdefault(&attr, &all_signals);
        posix_spawnattr_setflags(&attr, static_cast<short>(POSIX_SPAWN_CLOEXEC_DEFAULT |
                                                           POSIX_SPAWN_SETSIGMASK |
                                                           POSIX_SPAWN_SETSIGDEF | extra_flags));
        for (int fd = 0; fd <= 2; ++fd) {
            // A closed standard stream would fail the spawn: give the new image /dev/null.
            if (fcntl(fd, F_GETFD) != -1) {
                posix_spawn_file_actions_addinherit_np(&actions, fd);
            } else {
                posix_spawn_file_actions_addopen(&actions, fd, "/dev/null",
                                                 fd == 0 ? O_RDONLY : O_WRONLY, 0);
            }
        }
        if (!state.cwd.empty()) {
            posix_spawn_file_actions_addchdir_np(&actions, state.cwd.c_str());
        }
        const int result = posix_spawn(pid, exe, &actions, &attr, args.data(), envp.data());
        posix_spawn_file_actions_destroy(&actions);
        posix_spawnattr_destroy(&attr);
        return result;
    };
    // SETEXEC replaces this image like execve: same pid, LaunchServices keeps the app.
    pid_t pid{};
    const int result = spawn(POSIX_SPAWN_SETEXEC, &pid);
    // Only reached when that failed: start a separate instance and let this one exit.
    const int fallback = spawn(0, &pid);
    if (fallback == 0) {
        LOG_WARNING(Frontend, "In-place relaunch failed ({}); started a new instance (pid {})",
                    std::strerror(result), pid);
        Common::Log::Stop();
        return true;
    }
    LOG_ERROR(Frontend, "Relaunch failed: {}; new instance: {}", std::strerror(result),
              std::strerror(fallback));
    Common::Log::Stop();
    return false;
#else
    return false;
#endif
}

void RegisterUiLinkage(Settings::Linkage& linkage) {
    ui_linkage = &linkage;
}

Settings::BasicSetting* FindSetting(const SwitchInfo& info) {
    if (info.kind == SwitchKind::Env) {
        return nullptr;
    }
    Settings::Linkage* const linkage = LinkageOf(info.kind);
    if (linkage == nullptr) {
        return nullptr;
    }
    const auto it = linkage->by_key.find(std::string{info.name});
    return it != linkage->by_key.end() ? it->second : nullptr;
}

ChangeResult ChangeSetting(std::string_view id, const std::string& value, bool game_running) {
    const SwitchInfo* const info = Find(id);
    if (info == nullptr || info->kind == SwitchKind::Env) {
        return ChangeResult::Rejected;
    }
    Settings::BasicSetting* const setting = FindSetting(*info);
    if (setting == nullptr) {
        return ChangeResult::Rejected;
    }
    if (!setting->AcceptsString(value)) {
        return ChangeResult::Rejected;
    }
    // A string setting written while the game runs could free the buffer a reader is using:
    // strings always wait for the game to stop.
    const bool string_value = info->kind == SwitchKind::Setting && setting->TypeId() == "string";
    if (game_running && (info->apply != ApplyClass::Immediately || string_value)) {
        std::scoped_lock lock{pending_mutex};
        std::erase_if(pending, [id](const auto& entry) { return entry.first == id; });
        pending.emplace_back(std::string{id}, value);
        return ChangeResult::Queued;
    }
    return setting->LoadGlobalString(value) ? ChangeResult::Applied : ChangeResult::Rejected;
}

ChangeResult ResetSetting(std::string_view id, bool game_running) {
    const SwitchInfo* const info = Find(id);
    Settings::BasicSetting* const setting = info != nullptr ? FindSetting(*info) : nullptr;
    if (setting == nullptr) {
        return ChangeResult::Rejected;
    }
    return ChangeSetting(id, setting->DefaultToString(), game_running);
}

std::vector<std::pair<std::string, std::string>> PendingSettings() {
    std::scoped_lock lock{pending_mutex};
    return pending;
}

bool ApplyPendingSettings() {
    std::vector<std::pair<std::string, std::string>> queued;
    {
        std::scoped_lock lock{pending_mutex};
        queued.swap(pending);
    }
    bool changed = false;
    for (const auto& [id, value] : queued) {
        const SwitchInfo* const info = Find(id);
        Settings::BasicSetting* const setting = info != nullptr ? FindSetting(*info) : nullptr;
        if (setting == nullptr) {
            continue;
        }
        changed = setting->LoadGlobalString(value) || changed;
    }
    return changed;
}

void DiscardPendingSettings() {
    std::scoped_lock lock{pending_mutex};
    pending.clear();
}

} // namespace Common::Nx2Switches
