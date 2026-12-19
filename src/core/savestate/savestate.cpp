// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <system_error>
#include <thread>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <share.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "common/cpu_features.h"
#include "common/fs/file.h"
#include "common/logging.h"
#include "common/scm_rev.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_process.h"
#include "core/savestate/core_timing_state.h"
#include "core/savestate/cpu_state.h"
#include "core/savestate/driver_globals.h"
#include "core/savestate/enabled.h"
#include "core/savestate/exception_boundary.h"
#include "core/savestate/gpu_state.h"
#include "core/savestate/kernel_state.h"
#include "core/savestate/nvn_state.h"
#include "core/savestate/page_table_state.h"
#include "core/savestate/process_memory.h"
#include "core/savestate/savestate.h"
#include "core/savestate/service_inventory.h"
#include "core/savestate/service_state.h"

namespace Core::SaveState {

namespace {

using Common::SaveState::Archive;

constexpr std::array BuiltinSubsystems{
    Subsystem{PageTableState::Tag, "page table", 1, PageTableState::Version,
              &PageTableState::Save, &PageTableState::Load},
    Subsystem{DriverGlobals::Tag, "driver globals", 1, DriverGlobals::Version,
              &DriverGlobals::Save, &DriverGlobals::Load},
    Subsystem{ServiceInventory::Tag, "service inventory", 1, ServiceInventory::Version,
              &ServiceInventory::Save, &ServiceInventory::Load, true},
    Subsystem{ProcessMemory::Tag, "process memory", 1, ProcessMemory::Version,
              &ProcessMemory::Save, &ProcessMemory::Load},
    Subsystem{ServiceState::Tag, "service state", 2, ServiceState::Version,
              &ServiceState::Save, &ServiceState::Load},
    Subsystem{GpuState::Tag, "gpu state", 1, GpuState::Version, &GpuState::Save,
              &GpuState::Load},
    Subsystem{NvnState::Tag, "nvn hle", 1, NvnState::Version, &NvnState::Save, &NvnState::Load,
              true, &NvnState::ShouldSave, &NvnState::LoadMissing},
    Subsystem{CoreTimingState::Tag, "core timing", 1, CoreTimingState::Version,
              &CoreTimingState::Save, &CoreTimingState::Load},
    Subsystem{CpuState::Tag, "cpu state", 1, CpuState::Version, &CpuState::Save,
              &CpuState::Load},
    Subsystem{KernelState::Tag, "kernel state", 1, KernelState::Version, &KernelState::Save,
              &KernelState::Load},
};

const Subsystem* FindSubsystem(u32 tag) {
    for (const auto& subsystem : BuiltinSubsystems) {
        if (subsystem.tag == tag) {
            return &subsystem;
        }
    }
    return nullptr;
}

[[nodiscard]] bool RefuseWhenDisabled() {
    if (Enabled()) {
        return false;
    }
    LOG_ERROR(Core, "Save states are disabled: enable Settings > System > Core (Enable save states "
                    "(experimental)) and restart the game");
    return true;
}

Result CheckReady(Core::System& system, bool require_paused) {
    if (!system.IsPoweredOn()) {
        return Result::NotPoweredOn;
    }
    if (require_paused && !system.IsPaused()) {
        return Result::NotPaused;
    }
    if (system.ApplicationProcess() == nullptr) {
        return Result::NoApplication;
    }
    return Result::Success;
}

Result RunLoadPass(Core::System& system, std::span<const u8> body, const LoadContext& ctx,
                   bool framing_only = false) {
    Archive ar = Archive::ForRead(body);
    std::array<bool, BuiltinSubsystems.size()> seen{};
    size_t min_index = 0;
    while (const auto tag = ar.PeekSectionTag()) {
        const Subsystem* subsystem = FindSubsystem(*tag);
        if (subsystem == nullptr) {
            LOG_ERROR(Core, "Save state: unknown section {}",
                      Common::SaveState::TagToString(*tag));
            return Result::UnknownSection;
        }
        const size_t index = static_cast<size_t>(subsystem - BuiltinSubsystems.data());
        if (index < min_index) {
            LOG_ERROR(Core, "Save state: section {} is out of order or duplicated",
                      subsystem->name);
            return Result::Corrupt;
        }
        min_index = index + 1;
        Common::SaveState::SectionScope section{ar, subsystem->tag, subsystem->min_version,
                                                subsystem->version};
        if (!section) {
            LOG_ERROR(Core, "Save state: {}", ar.Error());
            return Result::Corrupt;
        }
        const Result result =
            framing_only ? Result::Success : subsystem->load(system, ar, section.Version(), ctx);
        if (result != Result::Success) {
            LOG_ERROR(Core, "Save state: loading {} failed: {} {}", subsystem->name,
                      ResultToString(result), ar.Error());
            return result;
        }
        seen[index] = true;
    }
    if (!ar.Ok() || ar.Remaining() != 0) {
        LOG_ERROR(Core, "Save state: trailing or unreadable data: {}", ar.Error());
        return Result::Corrupt;
    }
    for (size_t i = 0; i < seen.size(); ++i) {
        if (seen[i]) {
            continue;
        }
        if (!BuiltinSubsystems[i].optional_on_load) {
            LOG_ERROR(Core, "Save state: missing section {}", BuiltinSubsystems[i].name);
            return Result::MissingSection;
        }
        const bool preflight_missing = BuiltinSubsystems[i].tag == NvnState::Tag;
        if ((!framing_only || preflight_missing) && BuiltinSubsystems[i].load_missing != nullptr) {
            if (const Result result = BuiltinSubsystems[i].load_missing(system, ctx);
                result != Result::Success) {
                return result;
            }
        }
    }
    return Result::Success;
}

Result ValidateHeader(Core::System& system, const Common::SaveState::FileHeader& header,
                      bool any_build) {
    const auto check = Common::SaveState::CheckFileHeader(
        header, any_build ? std::string_view{} : std::string_view{Common::g_scm_rev});
    if (any_build && check == Common::SaveState::FileCheck::Ok &&
        Common::SaveState::ViewString(header.build_revision) != Common::g_scm_rev) {
        LOG_WARNING(
            Core, "Save state: written by build {}, loading anyway (EDEN_NX2_SAVESTATE_ANY_BUILD)",
            Common::SaveState::ViewString(header.build_revision));
    }
    if (check != Common::SaveState::FileCheck::Ok) {
        LOG_ERROR(Core, "Save state: {} (written by {})",
                  Common::SaveState::FileCheckToString(check),
                  Common::SaveState::ViewString(header.build_revision));
        return check == Common::SaveState::FileCheck::BuildMismatch ? Result::BuildMismatch
                                                                    : Result::BadFile;
    }
    if (header.program_id != system.ApplicationProcess()->GetProgramId()) {
        return Result::ProgramMismatch;
    }
    return Result::Success;
}

template <typename Fn>
bool RunPreApply(std::string& error, Fn&& fn) {
    return RunCatchingExceptions([&fn] { fn(); }, error);
}

Result WaitForNvnCallsToReturn(Core::System& system) {
    constexpr int MaxTries = 600;
    std::string busy;
    for (int attempt = 0; attempt < MaxTries; ++attempt) {
        busy = NvnState::BusyReason();
        if (busy.empty()) {
            if (attempt > 0) {
                LOG_INFO(Core, "Save state: no NVN call in progress after {} short runs", attempt);
            }
            return Result::Success;
        }
        if (attempt == 0) {
            LOG_INFO(Core, "Save state: {}; letting the game run briefly before loading", busy);
        }
        void(system.Run());
        std::this_thread::sleep_for(std::chrono::milliseconds(1 + attempt % 4));
        void(system.Pause());
    }
    busy = NvnState::BusyReason();
    if (busy.empty()) {
        LOG_INFO(Core, "Save state: no NVN call in progress after {} short runs", MaxTries);
        return Result::Success;
    }
    LOG_ERROR(Core, "Save state: still after {} tries: {}", MaxTries, busy);
    return Result::Unsupported;
}

Result LoadFromBufferImpl(Core::System& system, std::span<const u8> file, bool fresh_boot) {
    if (const Result ready = CheckReady(system, !fresh_boot); ready != Result::Success) {
        return ready;
    }

    if (file.size() < sizeof(Common::SaveState::FileHeader)) {
        LOG_ERROR(Core, "Save state: {}",
                  Common::SaveState::FileCheckToString(Common::SaveState::FileCheck::TooShort));
        return Result::BadFile;
    }
    Common::SaveState::FileHeader header{};
    std::memcpy(&header, file.data(), sizeof(header));
    const bool any_build = AllowAnyBuild();
    if (const Result header_result = ValidateHeader(system, header, any_build);
        header_result != Result::Success) {
        return header_result;
    }

    std::vector<u8> body_storage;
    std::span<const u8> body;
    Common::SaveState::FileCheck check = Common::SaveState::FileCheck::Ok;
    std::string pre_apply_error;
    if (!RunPreApply(pre_apply_error, [&] {
            check = Common::SaveState::UnpackFileView(
                file, any_build ? std::string_view{} : std::string_view{Common::g_scm_rev}, header,
                body_storage, body);
        })) {
        LOG_ERROR(Core, "Save state: failed to unpack state before applying: {}", pre_apply_error);
        return Result::IoError;
    }
    if (check != Common::SaveState::FileCheck::Ok) {
        LOG_ERROR(Core, "Save state: {} (written by {})",
                  Common::SaveState::FileCheckToString(check),
                  Common::SaveState::ViewString(header.build_revision));
        return check == Common::SaveState::FileCheck::BuildMismatch ? Result::BuildMismatch
                                                                    : Result::BadFile;
    }
    Result framed = Result::Success;
    if (!RunPreApply(pre_apply_error, [&] {
            framed = RunLoadPass(system, body, LoadContext{LoadPhase::Validate, fresh_boot}, true);
        })) {
        LOG_ERROR(Core, "Save state: failed to inspect state before applying: {}", pre_apply_error);
        return Result::IoError;
    }
    if (framed != Result::Success) {
        return framed;
    }
    if (!fresh_boot && NvnState::HleRunning()) {
        if (const Result quiet = WaitForNvnCallsToReturn(system); quiet != Result::Success) {
            return quiet;
        }
    }

    SCOPE_EXIT {
        PageTableState::ClearPendingSharedBlocks();
        ServiceInventory::ClearValidated();
        ServiceState::ClearValidated();
        CpuState::ClearSavedThreadContexts();
    };

    if (!fresh_boot) {
        Result drained = Result::Success;
        if (!RunPreApply(pre_apply_error,
                         [&] { drained = GpuState::DrainBeforeSave(system); })) {
            LOG_ERROR(Core, "Save state: failed to drain the GPU before applying: {}",
                      pre_apply_error);
            return Result::IoError;
        }
        if (drained != Result::Success) {
            return drained;
        }
    }
    Result result = Result::Success;
    if (!RunPreApply(pre_apply_error, [&] {
            result = RunLoadPass(system, body, LoadContext{LoadPhase::Validate, fresh_boot});
        })) {
        LOG_ERROR(Core, "Save state: failed to validate state before applying: {}",
                  pre_apply_error);
        return Result::IoError;
    }
    if (result != Result::Success) {
        return result;
    }
    ServiceState::ServiceHold hold;
    bool held = true;
    std::string refusal;
    if (!RunPreApply(pre_apply_error, [&] {
            if (!fresh_boot) {
                held = hold.Acquire(system, refusal);
            }
        })) {
        hold.Release();
        LOG_ERROR(Core, "Save state: failed to hold services before applying: {}", pre_apply_error);
        return Result::IoError;
    }
    if (!held) {
        LOG_ERROR(Core, "Save state: {} before loading", refusal);
        return Result::Unsupported;
    }
    Result apply_result = Result::ApplyFailed;
    std::string apply_error;
    if (!RunCatchingExceptions(
            [&] {
                apply_result = RunLoadPass(system, body, LoadContext{LoadPhase::Apply, fresh_boot});
            },
            apply_error)) {
        LOG_CRITICAL(Core, "Save state apply failed after validation: {}", apply_error);
        return Result::ApplyFailed;
    }
    if (apply_result != Result::Success) {
        LOG_CRITICAL(Core, "Save state apply failed after validation: {}",
                     ResultToString(apply_result));
        return Result::ApplyFailed;
    }
    if (const s64 applied = CoreTimingState::TakeClockAppliedAtNs();
        applied != 0 && system.CoreTiming().IsMulticore()) {
        const std::chrono::nanoseconds spent{Common::g_wall_clock.GetTimeNS().count() - applied};
        if (spent.count() > 0 && Common::g_wall_clock.RewindForSaveState(spent)) {
            LOG_INFO(Core, "Save state: guest clock held for the {} ms the load took after "
                           "CoreTiming", spent.count() / 1'000'000);
        }
    }
    ServiceState::FinishRestore();
    return Result::Success;
}

Result ReadFileBytes(Core::System& system, const std::filesystem::path& path, bool fresh_boot,
                     std::vector<u8>& out_file) {
    Common::FS::IOFile in{path, Common::FS::FileAccessMode::Read,
                          Common::FS::FileType::BinaryFile};
    if (!in.IsOpen()) {
        return Result::IoError;
    }
    if (const Result ready = CheckReady(system, !fresh_boot); ready != Result::Success) {
        return ready;
    }
    const u64 file_size = in.GetSize();
    if (file_size < sizeof(Common::SaveState::FileHeader)) {
        return Result::BadFile;
    }
    Common::SaveState::FileHeader header{};
    if (!in.ReadObject(header)) {
        return Result::IoError;
    }
    if (const Result header_result = ValidateHeader(system, header, AllowAnyBuild());
        header_result != Result::Success) {
        return header_result;
    }
    const u64 payload_size = file_size - sizeof(header);
    const bool compressed =
        (header.flags & Common::SaveState::FileHeader::FlagBodyCompressed) != 0;
    if (payload_size > Common::SaveState::MaxBodySize ||
        file_size > std::numeric_limits<size_t>::max() ||
        (!compressed && payload_size != header.body_size) ||
        (compressed && header.body_size > Common::SaveState::MaxBodySize)) {
        return Result::BadFile;
    }
    out_file.resize(static_cast<size_t>(file_size));
    std::memcpy(out_file.data(), &header, sizeof(header));
    const std::span<u8> payload{out_file.data() + sizeof(header),
                                static_cast<size_t>(payload_size)};
    if (in.ReadSpan(payload) != payload.size()) {
        return Result::IoError;
    }
    return Result::Success;
}

struct TempWriteFile {
    std::filesystem::path path;
    std::FILE* file = nullptr;
    bool created = false;
    bool committed = false;

    ~TempWriteFile() {
        if (file != nullptr) {
            std::fclose(file);
            file = nullptr;
        }
        if (created && !committed) {
            std::error_code remove_ec;
            std::filesystem::remove(path, remove_ec);
        }
    }

    bool OpenUnique(const std::filesystem::path& target) {
        static std::atomic<u64> counter{0};
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        constexpr int MaxAttempts = 64;
        for (int attempt = 0; attempt < MaxAttempts; ++attempt) {
            std::filesystem::path candidate = target;
            candidate += ".tmp." + std::to_string(pid) + "." +
                         std::to_string(counter.fetch_add(1, std::memory_order_relaxed));
#ifdef _WIN32
            int fd = -1;
            const int open_err = _wsopen_s(&fd, candidate.c_str(),
                                           _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _SH_DENYWR,
                                           _S_IREAD | _S_IWRITE);
            if (open_err != 0) {
                if (open_err == EEXIST) {
                    continue;
                }
                return false;
            }
            file = _fdopen(fd, "wb");
            if (file == nullptr) {
                _close(fd);
                std::error_code remove_ec;
                std::filesystem::remove(candidate, remove_ec);
                return false;
            }
#else
            const int fd = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (fd < 0) {
                if (errno == EEXIST || errno == EINTR) {
                    continue;
                }
                return false;
            }
            file = ::fdopen(fd, "wb");
            if (file == nullptr) {
                ::close(fd);
                std::error_code remove_ec;
                std::filesystem::remove(candidate, remove_ec);
                return false;
            }
#endif
            path = std::move(candidate);
            created = true;
            return true;
        }
        return false;
    }

    template <typename T>
    bool WriteObject(const T& object) const {
        return file != nullptr && std::fwrite(&object, sizeof(object), 1, file) == 1;
    }

    bool WriteSpan(std::span<const u8> data) const {
        return file != nullptr &&
               (data.empty() || std::fwrite(data.data(), 1, data.size(), file) == data.size());
    }

    bool Commit() const {
        if (file == nullptr || std::fflush(file) != 0) {
            return false;
        }
#ifdef _WIN32
        return _commit(_fileno(file)) == 0;
#else
        while (::fsync(fileno(file)) != 0) {
            if (errno != EINTR) {
                return false;
            }
        }
        return true;
#endif
    }

    bool Close() {
        if (file == nullptr) {
            return true;
        }
        const bool ok = std::fclose(file) == 0;
        file = nullptr;
        return ok;
    }
};

class ParentDirectory {
public:
    ParentDirectory() = default;
    ParentDirectory(const ParentDirectory&) = delete;
    ParentDirectory& operator=(const ParentDirectory&) = delete;

    ~ParentDirectory() {
#ifdef __linux__
        if (dir_fd >= 0) {
            ::close(dir_fd);
        }
#endif
    }

    bool Open(const std::filesystem::path& path) {
#ifdef __linux__
        parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
        dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        if (dir_fd < 0) {
            LOG_ERROR(Core, "Save state: failed to open directory {}: {}", parent.string(),
                      std::strerror(errno));
            return false;
        }
#else
        (void)path;
#endif
        return true;
    }

    bool Sync() {
#ifdef __linux__
        int sync_rc = 0;
        while ((sync_rc = ::fsync(dir_fd)) != 0 && errno == EINTR) {
        }
        if (sync_rc != 0) {
            LOG_ERROR(Core,
                      "Save state: the slot was replaced, but syncing directory {} failed ({}), "
                      "so it may not survive a crash",
                      parent.string(), std::strerror(errno));
            return false;
        }
#endif
        return true;
    }

private:
#ifdef __linux__
    std::filesystem::path parent;
    int dir_fd = -1;
#endif
};

}

bool AllowAnyBuild() {
    static const bool any_build = [] {
        const char* value = std::getenv("EDEN_NX2_SAVESTATE_ANY_BUILD");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return any_build;
}

std::string_view ResultToString(Result result) {
    switch (result) {
    case Result::Success:
        return "success";
    case Result::NotPoweredOn:
        return "no game is running";
    case Result::NotPaused:
        return "emulation must be paused";
    case Result::NoApplication:
        return "no application process";
    case Result::IoError:
        return "file could not be read or written";
    case Result::SyncFailed:
        return "save state replaced the slot, but directory sync failed";
    case Result::BadFile:
        return "not a valid save state";
    case Result::BuildMismatch:
        return "save state was written by a different build";
    case Result::ProgramMismatch:
        return "save state belongs to a different game";
    case Result::UnknownSection:
        return "save state has a section this build does not know";
    case Result::MissingSection:
        return "save state lacks a required section";
    case Result::LayoutMismatch:
        return "the game's memory layout differs from the save state";
    case Result::Unsupported:
        return "save state contains unsupported objects or state";
    case Result::Corrupt:
        return "save state is corrupt";
    case Result::ApplyFailed:
        return "save state failed while applying; emulation state is partly restored";
    }
    return "unknown";
}

std::span<const Subsystem> Subsystems() {
    return BuiltinSubsystems;
}

namespace {
std::atomic<s64> save_start_wall_ns{0};
}

s64 SaveStartWallTimeNs() {
    return save_start_wall_ns.load(std::memory_order_relaxed);
}

static Result WaitForSaveableThreads(Core::System& system) {
    const bool nvn = NvnState::HleRunning();
    const int max_tries = nvn ? 600 : 200;
    std::string nvn_busy;
    for (int attempt = 0; attempt < max_tries; ++attempt) {
        const u64 tid = KernelState::FindThreadNotReadyToSave(system);
        nvn_busy = nvn ? NvnState::BusyReason() : std::string{};
        if (tid == 0 && nvn_busy.empty()) {
            if (attempt > 0) {
                LOG_INFO(Core, "Save state: every thread can be saved after {} short runs",
                         attempt);
            }
            return Result::Success;
        }
        if (attempt == 0) {
            if (tid != 0) {
                LOG_INFO(Core,
                         "Save state: thread {:#x} is in a mutex hand-off or an svc that can't "
                         "be saved; letting the game run briefly before saving",
                         tid);
            } else {
                LOG_INFO(Core, "Save state: {}; letting the game run briefly before saving",
                         nvn_busy);
            }
        }
        void(system.Run());
        std::this_thread::sleep_for(std::chrono::milliseconds(nvn ? 1 + attempt % 4 : 1));
        void(system.Pause());
    }
    nvn_busy = nvn ? NvnState::BusyReason() : std::string{};
    if (KernelState::FindThreadNotReadyToSave(system) == 0 && nvn_busy.empty()) {
        LOG_INFO(Core, "Save state: every thread can be saved after {} short runs", max_tries);
        return Result::Success;
    }
    if (!nvn_busy.empty()) {
        LOG_ERROR(Core, "Save state: still after {} tries: {}", max_tries, nvn_busy);
    } else {
        LOG_ERROR(Core, "Save state: a thread stayed unsaveable for {} tries", max_tries);
    }
    return Result::Unsupported;
}

static Result SaveBody(Core::System& system, Common::SaveState::FileHeader& out_header,
                       std::vector<u8>& out_body,
                       std::optional<std::chrono::nanoseconds> clock_start = std::nullopt) {
    if (RefuseWhenDisabled()) {
        return Result::Unsupported;
    }
    if (const Result ready = CheckReady(system, true); ready != Result::Success) {
        return ready;
    }
    if (const Result handoff = WaitForSaveableThreads(system); handoff != Result::Success) {
        return handoff;
    }
    ServiceState::ServiceHold hold;
    if (std::string refusal; !hold.Acquire(system, refusal)) {
        LOG_ERROR(Core, "Save state: {} before saving memory", refusal);
        return Result::Unsupported;
    }
    if (const Result drained = GpuState::DrainBeforeSave(system); drained != Result::Success) {
        return drained;
    }
    if (const Result drained = NvnState::DrainBeforeSave(system); drained != Result::Success) {
        return drained;
    }
    save_start_wall_ns.store(clock_start.value_or(Common::g_wall_clock.GetTimeNS()).count(),
                             std::memory_order_relaxed);

    Archive ar = Archive::ForWrite();
    for (const auto& subsystem : BuiltinSubsystems) {
        if (subsystem.should_save != nullptr && !subsystem.should_save(system)) {
            continue;
        }
        ar.BeginSection(subsystem.tag, subsystem.min_version, subsystem.version);
        const Result result = subsystem.save(system, ar);
        ar.EndSection();
        if (result != Result::Success || !ar.Ok()) {
            LOG_ERROR(Core, "Save state: saving {} failed: {} {}", subsystem.name,
                      ResultToString(result), ar.Error());
            return result != Result::Success ? result : Result::Corrupt;
        }
    }
    out_body = ar.TakeBuffer();
    if (!ar.Ok()) {
        return Result::Corrupt;
    }

    Common::SaveState::FileHeader& header = out_header;
    header = {};
    header.program_id = system.ApplicationProcess()->GetProgramId();
    header.code_aslr_offset = system.ApplicationProcess()->GetCodeAslrOffset();
    header.flags |= Common::SaveState::FileHeader::FlagHasCodeAslrOffset;
    header.created_unix_seconds = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
    Common::SaveState::CopyString(header.build_revision, Common::g_scm_rev);
    Common::SaveState::CopyString(header.build_version, Common::g_build_version);
    header.body_size = out_body.size();
    return Result::Success;
}

Result SaveToBuffer(Core::System& system, std::vector<u8>& out_file) {
    Common::SaveState::FileHeader header{};
    std::vector<u8> body;
    if (const Result result = SaveBody(system, header, body); result != Result::Success) {
        return result;
    }
    out_file = Common::SaveState::PackFile(header, body, false);
    return Result::Success;
}

Result LoadFromBuffer(Core::System& system, std::span<const u8> file) {
    if (RefuseWhenDisabled()) {
        return Result::Unsupported;
    }
    return LoadFromBufferImpl(system, file, false);
}

Result LoadIntoFreshProcessBuffer(Core::System& system, std::span<const u8> file) {
    if (RefuseWhenDisabled()) {
        return Result::Unsupported;
    }
    return LoadFromBufferImpl(system, file, true);
}

Result SaveToFile(Core::System& system, const std::filesystem::path& path) {
    if (RefuseWhenDisabled()) {
        return Result::Unsupported;
    }
    if (const Result ready = CheckReady(system, true); ready != Result::Success) {
        return ready;
    }
    if (const Result handoff = WaitForSaveableThreads(system); handoff != Result::Success) {
        return handoff;
    }
    const auto start = Common::g_wall_clock.GetTimeNS();
    SCOPE_EXIT {
        if (!system.CoreTiming().IsMulticore()) {
            return;
        }
        const auto spent = Common::g_wall_clock.GetTimeNS() - start;
        if (Common::g_wall_clock.RewindForSaveState(spent)) {
            LOG_INFO(Core, "Save state: guest clock held for the {} ms the save took",
                     std::chrono::duration_cast<std::chrono::milliseconds>(spent).count());
        } else {
            LOG_WARNING(Core, "Save state: the guest clock can't be held; the game sees {} ms pass",
                        std::chrono::duration_cast<std::chrono::milliseconds>(spent).count());
        }
    };
    Common::SaveState::FileHeader header{};
    std::vector<u8> body;
    if (const Result result = SaveBody(system, header, body, start); result != Result::Success) {
        return result;
    }
    TempWriteFile out;
    if (!out.OpenUnique(path) || !out.WriteObject(header) ||
        !out.WriteSpan(std::span<const u8>{body}) || !out.Commit() || !out.Close()) {
        return Result::IoError;
    }
    ParentDirectory parent;
    if (!parent.Open(path)) {
        return Result::IoError;
    }
    std::error_code rename_ec;
    std::filesystem::rename(out.path, path, rename_ec);
    if (rename_ec) {
        LOG_ERROR(Core, "Save state: failed to replace {}: {}", path.string(),
                  rename_ec.message());
        return Result::IoError;
    }
    out.committed = true;
    if (!parent.Sync()) {
        return Result::SyncFailed;
    }
    LOG_INFO(Core, "Save state written: {} ({} MiB)", path.string(),
             (sizeof(header) + body.size()) >> 20);
    return Result::Success;
}

Result LoadFromFile(Core::System& system, const std::filesystem::path& path) {
    if (RefuseWhenDisabled()) {
        return Result::Unsupported;
    }
    std::vector<u8> file;
    Result read_result = Result::IoError;
    std::string read_error;
    if (!RunPreApply(read_error,
                     [&] { read_result = ReadFileBytes(system, path, false, file); })) {
        LOG_ERROR(Core, "Save state: failed to read file before applying: {}", read_error);
        return Result::IoError;
    }
    if (read_result != Result::Success) {
        return read_result;
    }
    return LoadFromBuffer(system, file);
}

Result LoadIntoFreshProcess(Core::System& system, const std::filesystem::path& path) {
    if (RefuseWhenDisabled()) {
        return Result::Unsupported;
    }
    std::vector<u8> file;
    Result read_result = Result::IoError;
    std::string read_error;
    if (!RunPreApply(read_error,
                     [&] { read_result = ReadFileBytes(system, path, true, file); })) {
        LOG_ERROR(Core, "Save state: failed to read file before applying: {}", read_error);
        return Result::IoError;
    }
    if (read_result != Result::Success) {
        return read_result;
    }
    return LoadIntoFreshProcessBuffer(system, file);
}

void PrepareFreshBootLoad(Core::System& system, const std::filesystem::path& path) {
    system.SetFreshBootCodeAslrOffset(std::nullopt);
    Common::FS::IOFile in{path, Common::FS::FileAccessMode::Read,
                          Common::FS::FileType::BinaryFile};
    Common::SaveState::FileHeader header{};
    if (!in.IsOpen() || !in.ReadObject(header)) {
        return;
    }
    const auto check = Common::SaveState::CheckFileHeader(
        header, AllowAnyBuild() ? std::string_view{} : std::string_view{Common::g_scm_rev});
    if (check != Common::SaveState::FileCheck::Ok ||
        (header.flags & Common::SaveState::FileHeader::FlagHasCodeAslrOffset) == 0) {
        return;
    }
    system.SetFreshBootCodeAslrOffset(header.code_aslr_offset, header.program_id);
}

}
