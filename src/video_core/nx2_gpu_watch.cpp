// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/nx2_gpu_watch.h"

#ifdef __APPLE__

#include <atomic>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>

#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <sys/param.h>
#include <time.h>
#include <unistd.h>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/nx2_host_fault.h"
#include "common/thread.h"

namespace VideoCommon::GpuWatch {

namespace {

enum class Stage : u32 { Quiet, Suspect, Standstill };

/// Written by the watchdog thread before `stage`, read by the two others after it.
struct {
    std::atomic<u32> what;
    std::atomic<u32> place;
    std::atomic<u64> row;
} finding;
std::atomic<Stage> stage{Stage::Quiet};

Record* record{};
const Row* rows{};
std::string record_path; ///< Empty: the record is in memory only

u64 NowNs() noexcept {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); // stops while the Mac sleeps
}

/// Plain memory and atomics only: no log, no lock, no driver call, no allocation.
void WatchThread() {
    Common::SetCurrentThreadName("GpuWatch");
    Judge judge{*record, rows};
    u64 last = NowNs();
    for (Stage now = Stage::Quiet;;) {
        constexpr timespec Pause{0, static_cast<long>(LookMs) * 1'000'000};
        nanosleep(&Pause, nullptr);
        const u64 time = NowNs();
        const Finding found = judge.Look((time - last) / 1'000'000);
        last = time;

        // The stop of the game is final; a suspicion ends when the work goes on.
        const Stage next = now == Stage::Standstill || found.stood_ms >= StandstillMs
                               ? Stage::Standstill
                           : found.stood_ms >= SuspectMs ? Stage::Suspect
                                                         : Stage::Quiet;
        if (next == now) {
            continue;
        }
        if (next != Stage::Quiet) {
            record->verdict = static_cast<u32>(found.what);
            record->verdict_place = found.place;
            record->verdict_row = found.row;
            record->verdict_ns = time;
            finding.what.store(static_cast<u32>(found.what), std::memory_order_relaxed);
            finding.place.store(found.place, std::memory_order_relaxed);
            finding.row.store(found.row, std::memory_order_relaxed);
        }
        if (next == Stage::Standstill) {
            record->closed.store(1, std::memory_order_seq_cst); // the verdict, in one step
        }
        now = next;
        stage.store(next, std::memory_order_release);
        stage.notify_all();
    }
}

std::string Describe() {
    const u32 place = finding.place.load(std::memory_order_relaxed);
    switch (static_cast<What>(finding.what.load(std::memory_order_relaxed))) {
    case What::InDriver:
        return fmt::format("a submit to queue {} does not return from the driver", place);
    case What::Signal:
        return fmt::format("timeline {} stands at {}, {} was handed over and is waited for", place,
                           Read(record->seen[place]), Read(record->handed[place]));
    default:
        break;
    }
    const u64 seq = finding.row.load(std::memory_order_relaxed);
    const Row& row = rows[(seq - 1) % NumRows];
    return fmt::format(
        "queue {}: the oldest unfinished commit is row {} (submit {}, picture {}{}, waits {}:{}, "
        "signals {}:{}, {} render and {} compute encoders, {} draws, {} dispatches, {} indirect, "
        "pipelines {:016x} {:016x} {:016x} {:016x})",
        place, seq, row.submit, row.picture, (row.flags & 1) != 0 ? ", to a drawable" : "",
        row.wait_event, row.wait_value, row.signal_event, row.signal_value, row.renders,
        row.computes, row.draws, row.dispatches, row.indirects, row.pipe[0], row.pipe[1],
        row.pipe[2], row.pipe[3]);
}

/// A copy beside the record, which goes on, through the drive's own cache: the next thing may be
/// a forced restart. (Rows taken during the copy may be torn; unfinished ones do not change.)
bool SaveCopy() {
    if (record_path.empty()) {
        return false;
    }
    const std::string copy = record_path + ".stall";
    const std::string part = copy + ".part";
    const int file = open(part.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (file < 0) {
        return false;
    }
    constexpr std::size_t Size = HeadSize + NumRows * sizeof(Row);
    std::size_t done = 0;
    for (ssize_t n; done < Size; done += static_cast<std::size_t>(n)) {
        n = write(file, reinterpret_cast<const char*>(record) + done, Size - done);
        if (n <= 0) {
            break;
        }
    }
    const bool saved = done == Size && fcntl(file, F_FULLFSYNC) == 0;
    close(file);
    return saved && rename(part.c_str(), copy.c_str()) == 0;
}

/// Disk and log. Nothing waits for this thread.
void NoteThread() {
    Common::SetCurrentThreadName("GpuWatchNote");
    u32 copies = 0;
    for (Stage told = Stage::Quiet; told != Stage::Standstill;) {
        stage.wait(told, std::memory_order_acquire);
        const Stage now = stage.load(std::memory_order_acquire);
        if (now == told) {
            continue;
        }
        told = now;
        if (now == Stage::Quiet) {
            LOG_WARNING(Render, "gpuwatch: the chip goes on");
            continue;
        }
        const bool saved = (now == Stage::Standstill || copies++ < MaxCopies) && SaveCopy();
        LOG_ERROR(Render, "gpuwatch: nothing finished on the chip for {} ms; {}; copy of the "
                          "record {}",
                  now == Stage::Suspect ? SuspectMs : StandstillMs, Describe(),
                  saved ? "saved" : "not saved");
    }
}

/// The stop of the game, apart from the thread that may be stuck at the disk or the log.
void StopThread() {
    Common::SetCurrentThreadName("GpuWatchStop");
    for (Stage now; (now = stage.load(std::memory_order_acquire)) != Stage::Standstill;) {
        stage.wait(now, std::memory_order_acquire);
    }
    Common::HostFault::Report(Common::HostFault::Kind::Standstill, Describe());
}

} // Anonymous namespace

void Start() {
    static std::atomic<bool> started{};
    if (started.exchange(true)) {
        return;
    }
    int record_file = -1;
    for (u32 i = 0, n = _dyld_image_count(); i < n; ++i) {
        const char* const name = _dyld_get_image_name(i);
        if (name == nullptr || std::strstr(name, "libvulkan_kosmickrisp") == nullptr) {
            continue;
        }
        void* const handle = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
        if (handle == nullptr) {
            continue;
        }
        if (const auto map{reinterpret_cast<Record* (*)(int*)>(dlsym(handle, "kk_record_map"))}) {
            record = map(&record_file);
        }
        dlclose(handle); // the record is never unmapped
        break;
    }
    if (record == nullptr || record->layout != Layout || record->rows != NumRows ||
        record->row_size != sizeof(Row) || record->head_size != HeadSize) {
        LOG_WARNING(Render, "gpuwatch: off, the driver keeps no commit record this program reads");
        return;
    }
    rows = reinterpret_cast<const Row*>(reinterpret_cast<const char*>(record) + HeadSize);
    if (std::array<char, MAXPATHLEN> path{};
        record_file >= 0 && fcntl(record_file, F_GETPATH, path.data()) == 0) {
        record_path = path.data();
    }
    LOG_INFO(Render,
             "gpuwatch: on, {} queues, {} rows so far; record {}; suspicion after {} ms, stop "
             "after {} ms",
             record->queues, Read(record->next),
             record_path.empty() ? "in memory" : "in the log folder", SuspectMs, StandstillMs);
    Common::HostFault::SetStandstillWord(record->closed);
    std::thread{WatchThread}.detach();
    std::thread{NoteThread}.detach();
    std::thread{StopThread}.detach();
}

} // namespace VideoCommon::GpuWatch

#else

namespace VideoCommon::GpuWatch {
void Start() {}
} // namespace VideoCommon::GpuWatch

#endif
