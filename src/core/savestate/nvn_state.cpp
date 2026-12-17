// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <iterator>
#include <mutex>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "core/core.h"
#include "core/hle/nvn/bridge.h"
#include "core/hle/nvn/hle_runtime.h"
#include "core/hle/nvn/hle_running.h"
#include "core/savestate/nvn_state.h"
#include "video_core/nvn/recorder.h"

namespace Core::SaveState::NvnState {

namespace {

using Common::SaveState::Archive;
using Core::NvnHle::Bridge;
using Core::NvnHle::Hle::Runtime;
using VideoCommon::Nvn::RecorderSaveState;

constexpr std::chrono::seconds DrainTimeout{5};

constexpr u32 CpuNoAccessFlag = 0x1;
constexpr u32 VirtualPoolFlag = 0x200;

struct Header {
    u64 title_id;
    u64 region_base;
    u32 next_slot;
    u32 sdk_table_size;
    u8 hle_state;
    u8 binding_queues;
    u8 pad0[2];
    s32 window_origin_mode;
    s32 depth_mode;
    u32 device_flags;
    s32 sdk_api_minor;
    u32 next_debug_domain_id;
    u8 nv_initialized;
    u8 pad1[3];
    u32 pad2;
    u64 nv_pool_size;
    u64 presents;
    u64 guest_request_producer;
    u64 open_wrapped_calls;
};
static_assert(sizeof(Header) == 88);

struct SavedWindow {
    u64 va;
    u32 acquired_mask;
    u32 count;
    u32 active_count;
    u32 color_space;
    u64 presents;
    u64 native_window;
    s32 present_interval;
    s32 crop[4];
    u32 first_width;
    u32 first_height;
    s32 displayed_slot;
};
static_assert(sizeof(SavedWindow) == 72);

struct Snapshot {
    Header header{};
    std::string build_id;
    std::vector<Bridge::SaveSlot> slots;
    std::vector<SavedWindow> windows;
    std::vector<Core::NvnHle::Hle::PoolTableEntry> pool_table;
    std::vector<Core::NvnHle::Hle::TextureBindingEntry> texture_bindings;
    std::vector<Core::NvnHle::Hle::EventStorageEntry> event_storage;
    RecorderSaveState recorder;
};

bool DoCount(Archive& ar, u64& count, size_t size, u64 min_bytes) {
    count = size;
    ar.Do(count);
    if (ar.IsReading() && ar.Ok() && count > ar.Remaining() / min_bytes) {
        ar.Fail("NVNH: element count exceeds the remaining data");
        return false;
    }
    return ar.Ok();
}

void DoCommandBuffer(Archive& ar, RecorderSaveState::CommandBuffer& cb) {
    ar.Do(cb.serial);
    ar.Do(cb.bindings_va);
    ar.Do(cb.callback);
    ar.Do(cb.callback_data);
    ar.Do(cb.cur);
    ar.Do(cb.end);
    ar.Do(cb.piece_start);
    ar.Do(cb.used);
    ar.Do(cb.begin);
    ar.Do(cb.last_record);
    ar.Do(cb.control_size);
    ar.Do(cb.copy_row_stride);
    ar.Do(cb.copy_image_stride);
    ar.Do(cb.tex_base);
    ar.Do(cb.samp_base);
    ar.Do(cb.recording);
    ar.Do(cb.has_calls);
    ar.Do(cb.index_end);
    ar.Do(cb.pieces);
    ar.Do(cb.words);
    ar.Do(cb.index_expand);
    ar.Do(cb.index_uniforms);
    ar.Do(cb.refs);
    ar.Do(cb.actions);
}

void DoRecorder(Archive& ar, RecorderSaveState& r) {
    ar.Do(r.next_seq);
    ar.Do(r.completed_seq);
    ar.Do(r.synthetic_cursor);
    ar.Do(r.virtual_pool_cursor);
    ar.Do(r.next_queue_index);
    ar.Do(r.lists);
    ar.Do(r.synthetic_lists);
    ar.Do(r.list_fingerprint);
    ar.Do(r.objects);
    ar.Do(r.memory_pools);
    ar.Do(r.texture_pools);
    ar.Do(r.sampler_pools);
    ar.Do(r.syncs);
    ar.Do(r.queues);
    ar.Do(r.events);
    ar.Do(r.windows);
    ar.Do(r.texture_table);
    ar.Do(r.sampler_table);
    u64 count = 0;
    if (!DoCount(ar, count, r.command_buffers.size(), 64)) {
        return;
    }
    if (ar.IsReading()) {
        r.command_buffers.resize(static_cast<size_t>(count));
    }
    for (auto& cb : r.command_buffers) {
        DoCommandBuffer(ar, cb);
    }
}

void Serialize(Archive& ar, Snapshot& s) {
    ar.Do(s.header);
    ar.Do(s.build_id);
    u64 count = 0;
    if (!DoCount(ar, count, s.slots.size(), 13)) {
        return;
    }
    if (ar.IsReading()) {
        s.slots.resize(static_cast<size_t>(count));
    }
    for (auto& slot : s.slots) {
        ar.Do(slot.index);
        ar.Do(slot.kind);
        ar.Do(slot.function_id);
        ar.Do(slot.span);
        ar.Do(slot.name);
    }
    ar.Do(s.windows);
    ar.Do(s.pool_table);
    ar.Do(s.texture_bindings);
    ar.Do(s.event_storage);
    DoRecorder(ar, s.recorder);
}

void CaptureHost(Snapshot& s) {
    Bridge& bridge = Bridge::Instance();
    Runtime& runtime = Runtime::Instance();
    Bridge::SaveStateView view = bridge.CaptureSaveState();
    Header& h = s.header;
    h.title_id = view.title_id;
    h.region_base = view.region_base;
    h.next_slot = view.next_slot;
    h.sdk_table_size = view.sdk_table_size;
    h.hle_state = view.hle_state;
    h.binding_queues = view.binding_queues ? 1 : 0;
    h.window_origin_mode = runtime.device.window_origin_mode.load();
    h.depth_mode = runtime.device.depth_mode.load();
    h.device_flags = runtime.device.flags.load();
    h.sdk_api_minor = runtime.device.sdk_api_minor.load();
    h.next_debug_domain_id = runtime.next_debug_domain_id.load();
    h.nv_initialized = runtime.nv_initialized.load() ? 1 : 0;
    h.nv_pool_size = runtime.nv_pool_size.load();
    h.presents = runtime.presents.load();
    h.open_wrapped_calls = view.open_wrapped_calls;
    s.build_id = std::move(view.build_id);
    s.slots = std::move(view.slots);
    {
        std::scoped_lock lock{runtime.window_mutex};
        h.guest_request_producer = runtime.guest_request_producer;
        for (const auto& [va, w] : runtime.windows) {
            SavedWindow saved{};
            saved.va = va;
            saved.acquired_mask = w.acquired_mask;
            saved.count = w.count;
            saved.active_count = w.active_count;
            saved.color_space = w.color_space;
            saved.presents = w.presents;
            saved.native_window = w.native_window;
            saved.present_interval = w.present_interval;
            std::copy(std::begin(w.crop), std::end(w.crop), std::begin(saved.crop));
            saved.first_width = w.first_width;
            saved.first_height = w.first_height;
            saved.displayed_slot = w.displayed_slot;
            s.windows.push_back(saved);
        }
    }
    s.pool_table = Core::NvnHle::Hle::SnapshotPoolTable();
    s.texture_bindings = Core::NvnHle::Hle::SnapshotTextureBindings();
    s.event_storage = Core::NvnHle::Hle::SnapshotEventStorage();
}

std::string CheckSlots(const Snapshot& s, const Bridge::SaveStateView& now) {
    if (now.next_slot < s.header.next_slot) {
        return fmt::format("the bridge handed out {} thunk slots, the save {}", now.next_slot,
                           s.header.next_slot);
    }
    size_t j = 0;
    for (const Bridge::SaveSlot& saved : s.slots) {
        while (j < now.slots.size() && now.slots[j].index < saved.index) {
            ++j;
        }
        if (j == now.slots.size() || now.slots[j].index != saved.index) {
            return fmt::format("thunk slot {} ({}) is free now", saved.index, saved.name);
        }
        const Bridge::SaveSlot& live = now.slots[j];
        if (live.kind != saved.kind || live.function_id != saved.function_id ||
            live.name != saved.name) {
            return fmt::format("thunk slot {} is {} (kind {}) now, {} (kind {}) in the save",
                               saved.index, live.name, live.kind, saved.name, saved.kind);
        }
    }
    return {};
}

template <typename Entry, typename Equal>
std::string CheckTable(const char* what, const std::vector<Entry>& saved,
                       const std::vector<Entry>& now, Equal&& equal) {
    size_t j = 0;
    for (const Entry& entry : saved) {
        while (j < now.size() && now[j].serial < entry.serial) {
            ++j;
        }
        if (j == now.size() || now[j].serial != entry.serial) {
            return fmt::format("{} has no entry for serial {:#x} any more", what, entry.serial);
        }
        if (!equal(entry, now[j])) {
            return fmt::format("{} entry of serial {:#x} changed", what, entry.serial);
        }
    }
    return {};
}

u64 CountCpuNoAccessPools(const RecorderSaveState& r) {
    return static_cast<u64>(std::ranges::count_if(r.memory_pools, [](const auto& pool) {
        return (pool.flags & CpuNoAccessFlag) != 0 && (pool.flags & VirtualPoolFlag) == 0;
    }));
}

u64 CountRecording(const RecorderSaveState& r, u64& words) {
    u64 recording = 0;
    words = 0;
    for (const auto& cb : r.command_buffers) {
        if (cb.recording != 0) {
            ++recording;
            words += cb.words.size();
        }
    }
    return recording;
}

VideoCommon::Nvn::Recorder* LiveRecorder() {
    return Runtime::Instance().GetRecorder();
}

}

bool HleRunning() {
    return Core::NvnHle::HleRunning();
}

std::string BusyReason() {
    if (!HleRunning()) {
        return {};
    }
    Runtime& runtime = Runtime::Instance();
    const u32 calls = runtime.CallsInProgress();
    const u32 waiters = runtime.WaiterCount();
    const size_t wrapped = Bridge::Instance().OpenWrappedCalls();
    if (calls == 0 && waiters == 0 && wrapped == 0) {
        return {};
    }
    return fmt::format("{} guest threads are inside an NVN HLE call ({} asleep in a wait), {} "
                       "wrapped GetProcAddress calls are open",
                       calls, waiters, wrapped);
}

Result DrainBeforeSave(Core::System& system) {
    static_cast<void>(system);
    if (!HleRunning()) {
        return Result::Success;
    }
    if (const std::string busy = BusyReason(); !busy.empty()) {
        LOG_ERROR(Core, "Save state: NVNH can't drain: {}", busy);
        return Result::Unsupported;
    }
    if (Runtime::Instance().HasFailed()) {
        LOG_ERROR(Core, "Save state: NVNH the host GPU failed (device lost); nothing to save");
        return Result::Unsupported;
    }
    VideoCommon::Nvn::Recorder* const recorder = LiveRecorder();
    if (recorder == nullptr) {
        return Result::Success;
    }
    const auto start = std::chrono::steady_clock::now();
    const u64 last = recorder->LastSeq();
    const u64 completed = recorder->CompletedSeq();
    std::string reason;
    if (!recorder->WaitIdleForSaveState(DrainTimeout, reason)) {
        LOG_ERROR(Core, "Save state: NVNH the NVN replay did not get idle within {} s: {}",
                  DrainTimeout.count(), reason);
        return Result::Unsupported;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    LOG_INFO(Core,
             "Save state: NVNH drained the NVN replay in {} ms (submissions up to seq {}, {} "
             "still running when the save began)",
             ms, last, last - std::min(last, completed));
    return Result::Success;
}

bool ShouldSave(Core::System& system) {
    static_cast<void>(system);
    return HleRunning();
}

Result Save(Core::System& system, Archive& ar) {
    static_cast<void>(system);
    if (const std::string busy = BusyReason(); !busy.empty()) {
        LOG_ERROR(Core, "Save state: NVNH {}", busy);
        return Result::Unsupported;
    }
    VideoCommon::Nvn::Recorder* const recorder = LiveRecorder();
    if (recorder == nullptr || Runtime::Instance().IsStopped()) {
        LOG_ERROR(Core, "Save state: NVNH the NVN HLE has not started yet (no NVN call so far) or "
                        "has stopped; save once the game draws");
        return Result::Unsupported;
    }
    Snapshot s;
    CaptureHost(s);
    if (s.header.hle_state != 1) {
        LOG_ERROR(Core, "Save state: NVNH the HLE is not confirmed active (state {})",
                  s.header.hle_state);
        return Result::Unsupported;
    }
    s.recorder = recorder->CaptureSaveState();
    if (s.recorder.completed_seq < s.recorder.next_seq) {
        LOG_ERROR(Core, "Save state: NVNH submissions up to {} are not complete ({}) after the drain",
                  s.recorder.next_seq, s.recorder.completed_seq);
        return Result::Unsupported;
    }
    Serialize(ar, s);
    u64 words = 0;
    const u64 recording = CountRecording(s.recorder, words);
    LOG_INFO(Core,
             "Save state: NVNH {} thunk slots, {} windows, {} recorder objects ({} pools, {} "
             "textures/samplers in the tables), {} command buffers ({} recording, {} words), "
             "seq {}, {} recorded lists ({} synthetic) not saved",
             s.slots.size(), s.windows.size(), s.recorder.objects.size(),
             s.recorder.memory_pools.size(),
             std::ranges::count_if(s.recorder.texture_table, [](u64 v) { return v != 0; }) +
                 std::ranges::count_if(s.recorder.sampler_table, [](u64 v) { return v != 0; }),
             s.recorder.command_buffers.size(), recording, words, s.recorder.next_seq,
             s.recorder.lists, s.recorder.synthetic_lists);
    if (const u64 gpu_only = CountCpuNoAccessPools(s.recorder); gpu_only != 0) {
        LOG_WARNING(Core,
                    "Save state: NVNH {} CPU-no-access pools and the GPU-written images hold data "
                    "only the GPU has; it is not saved (a same-boot load keeps the GPU's current "
                    "contents, a fresh-boot load is refused)",
                    gpu_only);
    }
    return ar.Ok() ? Result::Success : Result::Corrupt;
}

Result Load(Core::System& system, Archive& ar, u32 version, const LoadContext& ctx) {
    static_cast<void>(system);
    static_cast<void>(version);
    Snapshot s;
    Serialize(ar, s);
    if (!ar.Ok()) {
        return Result::Corrupt;
    }
    if (ctx.fresh_boot) {
        LOG_ERROR(Core,
                  "Save state: NVNH fresh-boot loads with the VTX-HLE (NVN) graphics path are not "
                  "supported yet: the recorder's objects, recorded command lists, Vulkan objects "
                  "and GPU-only memory contents would have to be rebuilt (state written at seq {}, "
                  "{} objects, {} recorded lists, {} CPU-no-access pools); load it into the "
                  "running game it was saved from",
                  s.recorder.next_seq, s.recorder.objects.size(), s.recorder.lists,
                  CountCpuNoAccessPools(s.recorder));
        return Result::Unsupported;
    }
    if (!HleRunning()) {
        LOG_ERROR(Core, "Save state: NVNH the state was saved with the VTX-HLE graphics path, "
                        "which is not running now");
        return Result::Unsupported;
    }
    VideoCommon::Nvn::Recorder* const recorder = LiveRecorder();
    Runtime& runtime = Runtime::Instance();
    if (recorder == nullptr || runtime.IsStopped() || runtime.HasFailed()) {
        LOG_ERROR(Core, "Save state: NVNH the NVN HLE of this boot has not started, has stopped "
                        "or lost its GPU");
        return Result::Unsupported;
    }
    Bridge& bridge = Bridge::Instance();

    if (ctx.phase == LoadPhase::Validate) {
        const Bridge::SaveStateView now = bridge.CaptureSaveState();
        if (now.title_id != s.header.title_id || now.region_base != s.header.region_base ||
            now.build_id != s.build_id) {
            LOG_ERROR(Core,
                      "Save state: NVNH the NVN SDK differs: title {:016x} vs {:016x}, thunk "
                      "region {:#x} vs {:#x}, build {} vs {}",
                      s.header.title_id, now.title_id, s.header.region_base, now.region_base,
                      s.build_id, now.build_id);
            return Result::LayoutMismatch;
        }
        if (const std::string slots = CheckSlots(s, now); !slots.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", slots);
            return Result::LayoutMismatch;
        }
        if (const std::string busy = BusyReason(); !busy.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {} (the load would be undone when they return)",
                      busy);
            return Result::Unsupported;
        }
        std::string reason;
        const auto start = std::chrono::steady_clock::now();
        if (!recorder->WaitIdleForSaveState(DrainTimeout, reason)) {
            LOG_ERROR(Core, "Save state: NVNH the NVN replay did not get idle within {} s: {}",
                      DrainTimeout.count(), reason);
            return Result::Unsupported;
        }
        LOG_INFO(Core, "Save state: NVNH NVN replay idle after {} ms (seq {})",
                 std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - start)
                     .count(),
                 recorder->LastSeq());
        if (const std::string objects = recorder->CheckSaveState(s.recorder); !objects.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", objects);
            return Result::Unsupported;
        }
        std::string table = CheckTable(
            "the memory pool table", s.pool_table, Core::NvnHle::Hle::SnapshotPoolTable(),
            [](const auto& a, const auto& b) {
                return a.va == b.va && a.address == b.address && a.size == b.size &&
                       a.flags == b.flags;
            });
        if (table.empty()) {
            table = CheckTable("the texture storage table", s.texture_bindings,
                               Core::NvnHle::Hle::SnapshotTextureBindings(),
                               [](const auto& a, const auto& b) {
                                   return a.pool_va == b.pool_va && a.address == b.address;
                               });
        }
        if (table.empty()) {
            table = CheckTable("the event storage table", s.event_storage,
                               Core::NvnHle::Hle::SnapshotEventStorage(),
                               [](const auto& a, const auto& b) {
                                   return a.pool == b.pool && a.offset == b.offset;
                               });
        }
        if (!table.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", table);
            return Result::Unsupported;
        }
        return Result::Success;
    }

    const Header& h = s.header;
    runtime.device.window_origin_mode.store(h.window_origin_mode);
    runtime.device.depth_mode.store(h.depth_mode);
    runtime.device.flags.store(h.device_flags);
    recorder->SetDeviceModes(static_cast<u32>(h.window_origin_mode),
                             static_cast<u32>(h.depth_mode));
    runtime.next_debug_domain_id.store(h.next_debug_domain_id);
    runtime.nv_initialized.store(h.nv_initialized != 0);
    runtime.nv_pool_size.store(h.nv_pool_size);
    runtime.presents.store(h.presents);
    {
        std::scoped_lock lock{runtime.window_mutex};
        runtime.guest_request_producer = h.guest_request_producer;
        runtime.windows.clear();
        for (const SavedWindow& saved : s.windows) {
            Runtime::WindowState& w = runtime.windows[saved.va];
            w.acquired_mask = saved.acquired_mask;
            w.count = saved.count;
            w.active_count = saved.active_count;
            w.color_space = saved.color_space;
            w.presents = saved.presents;
            w.native_window = saved.native_window;
            w.present_interval = saved.present_interval;
            std::copy(std::begin(saved.crop), std::end(saved.crop), std::begin(w.crop));
            w.first_width = saved.first_width;
            w.first_height = saved.first_height;
            w.displayed_slot = -1;
        }
    }
    const RecorderSaveState now = recorder->CaptureSaveState();
    const std::string summary = recorder->ApplySaveState(s.recorder);
    LOG_INFO(Core, "Save state: NVNH restored {} windows; recorder: {}", s.windows.size(),
             summary);
    if (now.list_fingerprint != s.recorder.list_fingerprint) {
        LOG_WARNING(Core,
                    "Save state: NVNH the recorded command lists changed since the save ({} -> {} "
                    "lists, {} -> {} synthetic); they are kept as they are now",
                    s.recorder.lists, now.lists, s.recorder.synthetic_lists, now.synthetic_lists);
    }
    if (const u64 gpu_only = CountCpuNoAccessPools(s.recorder); gpu_only != 0) {
        LOG_WARNING(Core,
                    "Save state: NVNH {} CPU-no-access pools and the GPU-written images keep "
                    "their current contents (not saved)",
                    gpu_only);
    }
    return Result::Success;
}

Result LoadMissing(Core::System& system, const LoadContext& ctx) {
    static_cast<void>(system);
    static_cast<void>(ctx);
    if (!HleRunning()) {
        return Result::Success;
    }
    LOG_ERROR(Core, "Save state: the state has no NVNH section (written with the emulated GPU "
                    "path, or by a build that did not save the VTX-HLE), but the VTX-HLE (NVN) "
                    "graphics path runs now");
    return Result::Unsupported;
}

}
