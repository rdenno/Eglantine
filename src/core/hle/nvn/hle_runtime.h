// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <source_location>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/common_types.h"
#include "core/hle/nvn/hle_call.h"
#include "core/hle/nvn/present_pacing.h"
#include "video_core/nvn/recorder.h"
#include "video_core/nvn/sink_gate.h"

namespace Kernel {
class KernelCore;
class KThread;
}

namespace Core::NvnHle::Hle {

struct UnsupportedRow {
    std::string where;
    std::string reason;
    u64 count{};
};

class Runtime {
public:
    using WaitHook =
        std::function<bool(const std::function<bool()>& ready, std::chrono::nanoseconds timeout)>;

    Runtime();
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    static Runtime& Instance();

    [[nodiscard]] static bool GpuProfileEnabled();
    void NoteSyncWait(u64 fence, u64 last, u64 completed, std::chrono::nanoseconds waited);
    [[nodiscard]] static bool TimelineEnabled();
    static void TimelineNote(const char* event, u64 seq, std::string_view detail = {});

    void Dispatch(Core::System& system, Kernel::Svc::ThreadContext& ctx, Handler handler,
                  bool observer = false);

    [[nodiscard]] VideoCommon::Nvn::Recorder* ReadyScalarRecorder(Core::System& system);

    void Run(Kernel::Svc::ThreadContext& ctx, VideoCommon::Nvn::GuestMemory& memory,
             VideoCommon::Nvn::Recorder& recorder, Handler handler);

    bool Start(VideoCommon::Nvn::Sink& target,
               std::unique_ptr<VideoCommon::Nvn::GuestMemory> guest_memory,
               Kernel::KernelCore* kernel_);

    void Shutdown();
    void Release();
    void ResetForNewProcess();
    [[nodiscard]] bool IsStopped() const {
        return stopped.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool HasFailed() const {
        return failed.load(std::memory_order_acquire);
    }

    [[nodiscard]] u32 CallsInProgress() const {
        return calls_in_progress.load(std::memory_order_acquire);
    }
    [[nodiscard]] u32 WaiterCount() const {
        return waiter_count.load(std::memory_order_acquire);
    }

    void WakeWaiters();
    void WakeQueueFinish(u64 seq);
    bool WaitUntil(Core::System* system, const std::function<bool()>& ready,
                   std::chrono::nanoseconds timeout, const std::source_location& where,
                   u64 queue_finish_seq = 0);
    void SetWaitHook(WaitHook hook) {
        wait_hook = std::move(hook);
    }

    DeviceState device;

    struct WindowState {
        u32 acquired_mask{};
        u32 count{};
        u32 active_count{};
        u64 presents{};
        u64 native_window{};
        u32 color_space{};
        s32 present_interval{1};
        s32 crop[4]{};
        u32 first_width{};
        u32 first_height{};
        u64 last_display_ns{};
        u64 last_display_period_ns{};
        s32 displayed_slot{-1};
        u64 avail_ns[4]{};
    };
    std::mutex window_mutex;
    std::map<u64, WindowState> windows;
    u64 guest_request_producer{};
    std::optional<PresentDepthLimit> present_depth;
    bool present_depth_read{};
    std::atomic<u32> next_debug_domain_id{1};

    std::atomic<u64> presents{};
    std::atomic<u64> blocking_waits{};
    std::atomic<u64> blocking_wait_ns{};
    std::atomic<u64> acquire_wait_ns{};
    std::atomic<u64> sync_wait_ns{};
    std::mutex wait_by_mutex;
    std::map<std::string, std::pair<u64, u64>> wait_by_function;
    std::atomic<u64> sync_wait_n{};
    std::atomic<u64> sync_after_fence_sum{};
    std::atomic<u64> sync_behind_sum{};
    std::atomic<u64> wait_timeouts{};
    std::atomic<bool> nv_initialized{};
    std::atomic<u64> nv_pool_size{};

    [[nodiscard]] std::vector<UnsupportedRow> UnsupportedRows();

    [[nodiscard]] VideoCommon::Nvn::Recorder* GetRecorder() {
        return recorder.get();
    }
    bool EnsureRecorderForSaveState(Core::System& system) {
        return EnsureRecorder(system);
    }
    void RunWithCallForSaveState(Core::System& system, const std::function<void(Call&)>& fn);
    [[nodiscard]] std::unique_lock<std::mutex> PauseHeartbeatForSaveState();

    void NotifyHostWrite(u64 address, u64 size) {
        if (!created.load(std::memory_order_acquire) || stopped.load(std::memory_order_acquire)) {
            return;
        }
        if (VideoCommon::Nvn::Recorder* const target = recorder.get()) {
            target->NotifyHostWrite(address, size);
        }
    }

private:
    class ProcessMemory;
    bool EnsureRecorder(Core::System& system);
    void OnSinkFailure(Core::System& system, std::string reason);

    std::mutex create_mutex;
    std::atomic<bool> created{};
    std::atomic<bool> stopped{false};
    std::atomic<bool> failed{false};
    std::unique_ptr<VideoCommon::Nvn::GuestMemory> memory;
    std::unique_ptr<VideoCommon::Nvn::SinkGate> gate;
    std::unique_ptr<VideoCommon::Nvn::Recorder> recorder;
    Kernel::KernelCore* kernel{};
    WaitHook wait_hook;
    std::mutex heartbeat_mutex;
    std::jthread heartbeat;
    void HeartbeatLoop(std::stop_token token);
    std::atomic<u64> synth_list_cap_mib{0};

    struct Waiter {
        Kernel::KThread* thread;
        u64 queue_finish_seq;
    };
    std::vector<Waiter> waiters;
    std::atomic<u32> waiter_count{};
    std::atomic<u32> calls_in_progress{};
};

void ClearPoolTable();
void ClearTextureBindings();

struct PoolTableEntry {
    u64 serial;
    u64 va;
    u64 address;
    u64 size;
    u32 flags;
    u32 pad;
};
struct TextureBindingEntry {
    u64 serial;
    u64 pool_va;
    u64 address;
};
struct EventStorageEntry {
    u64 serial;
    u64 pool;
    s64 offset;
};
[[nodiscard]] std::vector<PoolTableEntry> SnapshotPoolTable();
[[nodiscard]] std::vector<TextureBindingEntry> SnapshotTextureBindings();
[[nodiscard]] std::vector<EventStorageEntry> SnapshotEventStorage();
void RestoreTextureBindings(const std::vector<TextureBindingEntry>& entries);
void RestoreEventStorage(const std::vector<EventStorageEntry>& entries);
void RestorePoolTable(const std::vector<PoolTableEntry>& entries);
void RestoreWindowHdrRequest(Call& c, u64 window, u32 color_space);
[[nodiscard]] u32 NextDlssNetworkHandle();
void RaiseNextDlssNetworkHandle(u32 at_least);

}
