// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <iterator>
#include <span>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "common/hdr.h"
#include "common/logging.h"
#include "common/zstd_compression.h"
#include "core/core.h"
#include "core/hle/nvn/bridge.h"
#include "core/hle/nvn/hle_runtime.h"
#include "core/hle/nvn/hle_running.h"
#include "core/savestate/nvn_state.h"
#include "video_core/nvn/recorder.h"
#include "video_core/renderer_base.h"

namespace Core::SaveState::NvnState {

namespace {

using Common::SaveState::Archive;
using Core::NvnHle::Bridge;
using Core::NvnHle::Hle::Runtime;
using VideoCommon::Nvn::RecorderSaveState;

constexpr std::chrono::seconds DrainTimeout{5};
constexpr std::chrono::seconds FreshDrainTimeout{60};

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
    u32 dlss_next_network_handle{};
    u32 pad{};
    struct ListChunk {
        u64 raw_size;
        std::span<const u8> compressed;
    };
    std::vector<ListChunk> list_chunks;
};

constexpr u64 ListChunkBytes = u64{64} << 20;
constexpr u64 MaxListChunkBytes = u64{512} << 20;
constexpr s32 ListCompressionLevel = 1;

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

void DoRecorder(Archive& ar, RecorderSaveState& r, u32 version) {
    ar.Do(r.next_seq);
    ar.Do(r.completed_seq);
    ar.Do(r.synthetic_cursor);
    ar.Do(r.virtual_pool_cursor);
    ar.Do(r.next_queue_index);
    ar.Do(r.lists);
    ar.Do(r.synthetic_lists);
    ar.Do(r.list_fingerprint);
    ar.Do(r.objects);
    if (version >= 2) {
        ar.Do(r.textures);
        ar.Do(r.samplers);
        ar.Do(r.buffers);
        ar.Do(r.programs);
    }
    if (version >= 3) {
        ar.Do(r.descriptor_pool_memory);
        ar.Do(r.window_textures);
        ar.Do(r.program_controls);
        ar.Do(r.program_control_bytes);
        ar.Do(r.slab_generations);
        ar.Do(r.lru_clock);
        ar.Do(r.presents_stat);
    }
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

void Serialize(Archive& ar, Snapshot& s, u32 version) {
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
    DoRecorder(ar, s.recorder, version);
    if (version >= 3) {
        ar.Do(s.dlss_next_network_handle);
        ar.Do(s.pad);
    }
}

Result WriteLists(Archive& ar, VideoCommon::Nvn::Recorder& recorder) {
    const auto start = std::chrono::steady_clock::now();
    u64 compressed_bytes = 0;
    bool too_large = false;
    const VideoCommon::Nvn::RecorderListStats stats = recorder.CaptureListsForSaveState(
        ListChunkBytes, [&](std::span<const u8> raw) {
            if (raw.size() > MaxListChunkBytes) {
                too_large = true;
                LOG_ERROR(Core,
                          "Save state: NVNH recorded-list chunk ({} bytes) exceeds the {} byte "
                          "limit",
                          raw.size(), MaxListChunkBytes);
                return false;
            }
            const std::vector<u8> compressed = Common::Compression::CompressDataZSTD(
                raw.data(), raw.size(), ListCompressionLevel);
            if (compressed.empty()) {
                return false;
            }
            u8 marker = 1;
            u64 raw_size = raw.size();
            u64 size = compressed.size();
            ar.Do(marker);
            ar.Do(raw_size);
            ar.Do(size);
            ar.WriteSpan(compressed);
            compressed_bytes += size;
            return ar.Ok();
        });
    u8 end = 0;
    ar.Do(end);
    if (stats.chunks == ~u64{0}) {
        if (!too_large) {
            LOG_ERROR(Core, "Save state: NVNH could not compress the recorded command lists");
        }
        return Result::Corrupt;
    }
    LOG_INFO(Core,
             "Save state: NVNH {} recorded command lists ({} synthetic, {} MiB of records, {} "
             "refs): {} MiB raw in {} chunks, {} MiB compressed, {} ms",
             stats.lists, stats.synthetic, (stats.words * sizeof(u64)) >> 20, stats.refs,
             stats.raw_bytes >> 20, stats.chunks, compressed_bytes >> 20,
             std::chrono::duration_cast<std::chrono::milliseconds>(
                 std::chrono::steady_clock::now() - start)
                 .count());
    return ar.Ok() ? Result::Success : Result::Corrupt;
}

void ReadLists(Archive& ar, Snapshot& s) {
    for (;;) {
        u8 marker = 0;
        ar.Do(marker);
        if (!ar.Ok() || marker == 0) {
            return;
        }
        if (marker != 1) {
            ar.Fail("NVNH: bad recorded-list chunk marker");
            return;
        }
        u64 raw_size = 0;
        u64 size = 0;
        ar.Do(raw_size);
        ar.Do(size);
        if (!ar.Ok() || size > ar.Remaining()) {
            ar.Fail("NVNH: recorded-list chunk exceeds the remaining data");
            return;
        }
        if (raw_size > MaxListChunkBytes) {
            ar.Fail("NVNH: recorded-list chunk exceeds the raw size limit");
            return;
        }
        const std::span<const u8> compressed = ar.ReadSpan(static_cast<size_t>(size));
        s.list_chunks.push_back({raw_size, compressed});
    }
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

std::string CheckWindows(const Snapshot& s) {
    for (const SavedWindow& window : s.windows) {
        if (window.count > 4 || window.active_count > window.count) {
            return fmt::format("window {:#x} has invalid texture count {}/{}", window.va,
                               window.active_count, window.count);
        }
    }
    return {};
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

std::string CheckTextureBindings(const Snapshot& s, u32 version) {
    std::unordered_set<u64> seen;
    seen.reserve(s.texture_bindings.size());
    for (const auto& entry : s.texture_bindings) {
        if (!seen.insert(entry.serial).second) {
            return fmt::format("texture binding for serial {:#x} is duplicated", entry.serial);
        }
    }
    if (version < 2) {
        return {};
    }
    std::unordered_map<u64, u32> object_finalized;
    object_finalized.reserve(s.recorder.objects.size());
    for (const auto& object : s.recorder.objects) {
        if (!object_finalized.emplace(object.serial, object.finalized).second) {
            return fmt::format("object serial {:#x} is duplicated in the save", object.serial);
        }
    }
    std::unordered_map<u64, const VideoCommon::Nvn::TextureDesc*> textures;
    textures.reserve(s.recorder.textures.size());
    for (const auto& texture : s.recorder.textures) {
        if (!textures.emplace(texture.serial, &texture).second) {
            return fmt::format("texture record for serial {:#x} is duplicated", texture.serial);
        }
    }
    std::unordered_map<u64, const RecorderSaveState::Pool*> pools;
    pools.reserve(s.recorder.memory_pools.size());
    for (const auto& pool : s.recorder.memory_pools) {
        if (!pools.emplace(pool.serial, &pool).second) {
            return fmt::format("memory pool record for serial {:#x} is duplicated", pool.serial);
        }
    }
    std::unordered_map<u64, const Core::NvnHle::Hle::PoolTableEntry*> pool_table;
    pool_table.reserve(s.pool_table.size());
    std::unordered_set<u64> pool_vas;
    pool_vas.reserve(s.pool_table.size());
    for (const auto& pool : s.pool_table) {
        if (!pool_table.emplace(pool.serial, &pool).second) {
            return fmt::format("memory pool table entry for serial {:#x} is duplicated",
                               pool.serial);
        }
        if (!pool_vas.insert(pool.va).second) {
            return fmt::format("memory pool table entry for pool {:#x} is duplicated", pool.va);
        }
    }
    for (const auto& entry : s.texture_bindings) {
        const auto obj_it = object_finalized.find(entry.serial);
        if (obj_it == object_finalized.end() || obj_it->second != 0) {
            return fmt::format("texture binding names serial {:#x} which is not live in the save",
                               entry.serial);
        }
        const auto tex_it = textures.find(entry.serial);
        if (tex_it == textures.end()) {
            return fmt::format("texture binding names serial {:#x} without a saved texture record",
                               entry.serial);
        }
        const VideoCommon::Nvn::TextureDesc& tex = *tex_it->second;
        if (tex.view_of != 0) {
            return fmt::format("texture binding names view texture {:#x}", entry.serial);
        }
        const auto pool_it = pools.find(tex.pool_serial);
        if (pool_it == pools.end()) {
            return fmt::format("texture binding for serial {:#x} names missing memory pool {:#x}",
                               entry.serial, tex.pool_serial);
        }
        const RecorderSaveState::Pool& pool = *pool_it->second;
        const auto table_it = pool_table.find(tex.pool_serial);
        if (table_it == pool_table.end()) {
            return fmt::format(
                "texture binding for serial {:#x} names pool {:#x} missing from the pool table",
                entry.serial, tex.pool_serial);
        }
        const Core::NvnHle::Hle::PoolTableEntry& table = *table_it->second;
        if (table.va != entry.pool_va) {
            return fmt::format("texture binding for serial {:#x} has pool {:#x}, expected {:#x}",
                               entry.serial, entry.pool_va, table.va);
        }
        if (table.address != pool.address || table.size != pool.size ||
            table.flags != pool.flags) {
            return fmt::format(
                "memory pool table entry for serial {:#x} disagrees with the saved pool record",
                tex.pool_serial);
        }
        if (entry.address != pool.address + tex.pool_offset) {
            return fmt::format("texture binding for serial {:#x} has address {:#x}, expected {:#x}",
                               entry.serial, entry.address, pool.address + tex.pool_offset);
        }
    }
    for (const auto& texture : s.recorder.textures) {
        if (texture.view_of != 0) {
            continue;
        }
        const auto obj_it = object_finalized.find(texture.serial);
        if (obj_it == object_finalized.end() || obj_it->second != 0) {
            continue;
        }
        if (!seen.contains(texture.serial)) {
            return fmt::format("live texture {:#x} is missing its texture binding", texture.serial);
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

u64 CountVirtualPools(const RecorderSaveState& r) {
    return static_cast<u64>(std::ranges::count_if(r.memory_pools, [](const auto& pool) {
        return (pool.flags & VirtualPoolFlag) != 0;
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

void ApplyRuntime(Runtime& runtime, VideoCommon::Nvn::Recorder& recorder, const Snapshot& s) {
    const Header& h = s.header;
    runtime.device.window_origin_mode.store(h.window_origin_mode);
    runtime.device.depth_mode.store(h.depth_mode);
    runtime.device.flags.store(h.device_flags);
    recorder.SetDeviceModes(static_cast<u32>(h.window_origin_mode),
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
            if (saved.displayed_slot >= 0 &&
                saved.displayed_slot < static_cast<s32>(saved.count) &&
                saved.displayed_slot < static_cast<s32>(std::size(w.avail_ns))) {
                w.displayed_slot = saved.displayed_slot;
                w.avail_ns[saved.displayed_slot] = ~u64{0};
            } else {
                w.displayed_slot = -1;
            }
        }
    }
}

void RestoreHdrRequest(Core::System& system, Runtime& runtime, const Snapshot& s) {
    if (const u64 producer = s.header.guest_request_producer; producer != 0) {
        u32 color_space = 0;
        for (const SavedWindow& window : s.windows) {
            if (window.va == producer) {
                color_space = window.color_space;
                break;
            }
        }
        runtime.RunWithCallForSaveState(system, [producer, color_space](auto& c) {
            Core::NvnHle::Hle::RestoreWindowHdrRequest(c, producer, color_space);
        });
    } else if (Common::Hdr::GetGuestRequest().has_metadata) {
        Common::Hdr::PublishGuestRequest({});
    }
}

Result ValidateListChunks(const Snapshot& s, u64& raw, u64& compressed) {
    raw = 0;
    compressed = 0;
    std::unordered_set<u64> seen_lists;
    std::string list_error;
    for (const Snapshot::ListChunk& chunk : s.list_chunks) {
        const auto decompressed = Common::Compression::TryDecompressDataZSTD(
            chunk.compressed, static_cast<size_t>(chunk.raw_size));
        if (!decompressed || decompressed->size() != chunk.raw_size) {
            LOG_ERROR(Core,
                      "Save state: NVNH recorded-list chunk is corrupt (expected {} bytes)",
                      chunk.raw_size);
            return Result::Corrupt;
        }
        if (!VideoCommon::Nvn::CheckFreshListChunk(*decompressed, seen_lists, list_error)) {
            LOG_ERROR(Core, "Save state: NVNH recorded command lists: {}", list_error);
            return Result::Corrupt;
        }
        raw += chunk.raw_size;
        compressed += chunk.compressed.size();
    }
    if (static_cast<u64>(seen_lists.size()) != s.recorder.lists) {
        LOG_ERROR(Core, "Save state: NVNH recorded command lists: expected {}, found {}",
                  s.recorder.lists, seen_lists.size());
        return Result::Corrupt;
    }
    return Result::Success;
}

u64 ReadSinkStat(const VideoCommon::Nvn::Sink* sink, const char* name) {
    if (sink == nullptr) {
        return 0;
    }
    std::vector<VideoCommon::Nvn::SinkStat> stats;
    sink->CollectStats(stats);
    for (const auto& stat : stats) {
        if (stat.reason == name) {
            return stat.count;
        }
    }
    return 0;
}

Result LoadFresh(Core::System& system, const Snapshot& s, u32 version, const LoadContext& ctx) {
    Bridge& bridge = Bridge::Instance();
    Runtime& runtime = Runtime::Instance();
    if (ctx.phase == LoadPhase::Validate) {
        if (version < 3) {
            LOG_ERROR(Core,
                      "Save state: NVNH v{} states can't be loaded into a fresh boot (written "
                      "before NVNH v3, without the recorded command lists and creation records it "
                      "needs; state at seq {}, {} objects, {} recorded lists); load it into the "
                      "running game it was saved from, or save again with this build",
                      version, s.recorder.next_seq, s.recorder.objects.size(), s.recorder.lists);
            return Result::Unsupported;
        }
        if (!HleRunning()) {
            LOG_ERROR(Core, "Save state: NVNH the state was saved with the VTX-HLE graphics path, "
                            "which this boot does not use");
            return Result::Unsupported;
        }
        if (system.Renderer().NvnSink() == nullptr) {
            LOG_ERROR(Core, "Save state: NVNH the renderer has no NVN replay (not Vulkan, or its "
                            "NVN context was not created)");
            return Result::Unsupported;
        }
        if (LiveRecorder() != nullptr || runtime.IsStopped()) {
            LOG_ERROR(Core, "Save state: NVNH the NVN HLE of this boot already started or stopped; "
                            "a fresh-boot load must run before the game's first NVN call");
            return Result::Unsupported;
        }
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
        if (s.header.hle_state != 1 || s.header.open_wrapped_calls != 0) {
            LOG_ERROR(Core, "Save state: NVNH the saved HLE was not active (state {}) or had {} "
                            "wrapped calls open",
                      s.header.hle_state, s.header.open_wrapped_calls);
            return Result::Unsupported;
        }
        if (const std::string windows = CheckWindows(s); !windows.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", windows);
            return Result::Corrupt;
        }
        if (const std::string slots = bridge.CheckFreshSaveState(
                s.header.next_slot, s.slots, s.header.binding_queues != 0);
            !slots.empty()) {
            LOG_ERROR(Core, "Save state: NVNH thunk slots: {}", slots);
            return Result::LayoutMismatch;
        }
        if (const std::string refused = VideoCommon::Nvn::CheckFreshRecorderSaveState(
                s.recorder, bridge.BindingQueues());
            !refused.empty()) {
            LOG_ERROR(Core,
                      "Save state: NVNH this state can't be loaded into a fresh boot yet: {} (a "
                      "same-boot load of it still works)",
                      refused);
            return Result::Unsupported;
        }
        if (const std::string bindings = CheckTextureBindings(s, version); !bindings.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", bindings);
            return Result::Corrupt;
        }
        u64 raw = 0;
        u64 compressed = 0;
        if (const Result lists = ValidateListChunks(s, raw, compressed); lists != Result::Success) {
            return lists;
        }
        LOG_INFO(Core,
                 "Save state: NVNH fresh-boot load: {} thunk slots, {} recorder objects, {} "
                 "recorded lists in {} chunks ({} MiB, {} MiB compressed) to rebuild",
                 s.slots.size(), s.recorder.objects.size(), s.recorder.lists,
                 s.list_chunks.size(), raw >> 20, compressed >> 20);
        return Result::Success;
    }

    if (!bridge.RestoreSaveState(&system, s.header.next_slot, s.slots)) {
        LOG_ERROR(Core, "Save state: NVNH the renderer can't host the NVN HLE");
        return Result::Unsupported;
    }
    if (!runtime.EnsureRecorderForSaveState(system) || LiveRecorder() == nullptr) {
        LOG_ERROR(Core, "Save state: NVNH the NVN recorder could not be created");
        return Result::Unsupported;
    }
    VideoCommon::Nvn::Recorder& recorder = *LiveRecorder();
    VideoCommon::Nvn::Sink* const sink = system.Renderer().NvnSink();
    const u64 pools_unsupported_before = ReadSinkStat(sink, "pools_unsupported");
    ApplyRuntime(runtime, recorder, s);
    std::string error;
    const std::string summary = recorder.ApplyFreshSaveState(
        s.recorder, s.list_chunks.size(),
        [&s](size_t index, std::vector<u8>& out) {
            const Snapshot::ListChunk& chunk = s.list_chunks[index];
            out.resize(static_cast<size_t>(chunk.raw_size));
            return Common::Compression::DecompressDataZSTD(chunk.compressed, out) ==
                   chunk.raw_size;
        },
        error);
    Core::NvnHle::Hle::RestorePoolTable(s.pool_table);
    Core::NvnHle::Hle::RestoreTextureBindings(s.texture_bindings);
    Core::NvnHle::Hle::RestoreEventStorage(s.event_storage);
    Core::NvnHle::Hle::RaiseNextDlssNetworkHandle(s.dlss_next_network_handle);
    RestoreHdrRequest(system, runtime, s);
    LOG_INFO(Core, "Save state: NVNH fresh-boot load: {} thunk slots, {} windows; recorder: {}",
             s.slots.size(), s.windows.size(), summary);
    LOG_WARNING(Core,
                "Save state: NVNH fresh-boot load: Vulkan images are not saved, so textures the "
                "GPU wrote (render targets, depth buffers, compute outputs) start from the bytes "
                "guest memory holds; what the game redraws every frame is right after a frame or "
                "two, a texture it rendered once and only samples since stays wrong");
    if (s.dlss_next_network_handle > 1) {
        LOG_INFO(Core, "Save state: NVNH DLSS networks restart their history (next handle {})",
                 s.dlss_next_network_handle);
    }
    if (!error.empty()) {
        LOG_ERROR(Core, "Save state: NVNH {}", error);
        return Result::Corrupt;
    }
    std::string wait_reason;
    if (!recorder.WaitIdleForSaveState(FreshDrainTimeout, wait_reason)) {
        LOG_ERROR(Core,
                  "Save state: NVNH fresh-boot load: the NVN replay did not finish restoring "
                  "resources within {} s: {}",
                  FreshDrainTimeout.count(), wait_reason);
        return Result::Unsupported;
    }
    const u64 pools_unsupported_after = ReadSinkStat(sink, "pools_unsupported");
    if (pools_unsupported_after > pools_unsupported_before) {
        LOG_ERROR(Core,
                  "Save state: NVNH fresh-boot load: {} Vulkan memory pools failed to allocate "
                  "backing storage",
                  pools_unsupported_after - pools_unsupported_before);
        return Result::Unsupported;
    }
    return Result::Success;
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
    {
        const auto heartbeat_pause = Runtime::Instance().PauseHeartbeatForSaveState();
        CaptureHost(s);
        if (s.header.hle_state != 1) {
            LOG_ERROR(Core, "Save state: NVNH the HLE is not confirmed active (state {})",
                      s.header.hle_state);
            return Result::Unsupported;
        }
        s.recorder = recorder->CaptureSaveState();
    }
    if (s.recorder.completed_seq < s.recorder.next_seq) {
        LOG_ERROR(Core, "Save state: NVNH submissions up to {} are not complete ({}) after the drain",
                  s.recorder.next_seq, s.recorder.completed_seq);
        return Result::Unsupported;
    }
    const u64 virtual_pools = CountVirtualPools(s.recorder);
    const u64 virtual_table_pools = static_cast<u64>(std::ranges::count_if(
        s.pool_table, [](const auto& pool) { return (pool.flags & VirtualPoolFlag) != 0; }));
    if (virtual_pools != 0 || virtual_table_pools != 0) {
        LOG_ERROR(Core,
                  "Save state: NVNH {} virtual memory pools are not supported (their MapVirtual "
                  "mappings are not saved)",
                  std::max(virtual_pools, virtual_table_pools));
        return Result::Unsupported;
    }
    s.dlss_next_network_handle = Core::NvnHle::Hle::NextDlssNetworkHandle();
    Serialize(ar, s, Version);
    if (const Result lists = WriteLists(ar, *recorder); lists != Result::Success) {
        return lists;
    }
    u64 words = 0;
    const u64 recording = CountRecording(s.recorder, words);
    LOG_INFO(Core,
             "Save state: NVNH {} thunk slots, {} windows, {} recorder objects ({} pools, {} "
             "textures/samplers in the tables), {} command buffers ({} recording, {} words), "
             "seq {}, {} recorded lists ({} synthetic)",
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
                    "contents, a fresh-boot load of this state is refused)",
                    gpu_only);
    }
    return ar.Ok() ? Result::Success : Result::Corrupt;
}

Result Load(Core::System& system, Archive& ar, u32 version, const LoadContext& ctx) {
    Snapshot s;
    Serialize(ar, s, version);
    if (version >= 3) {
        ReadLists(ar, s);
    }
    if (!ar.Ok()) {
        return Result::Corrupt;
    }
    if (ctx.fresh_boot) {
        return LoadFresh(system, s, version, ctx);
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
        if (const std::string windows = CheckWindows(s); !windows.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", windows);
            return Result::Corrupt;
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
        const auto live_pool_table = Core::NvnHle::Hle::SnapshotPoolTable();
        const auto is_virtual = [](const auto& pool) {
            return (pool.flags & VirtualPoolFlag) != 0;
        };
        if (CountVirtualPools(s.recorder) != 0 || std::ranges::any_of(s.pool_table, is_virtual) ||
            std::ranges::any_of(live_pool_table, is_virtual)) {
            LOG_ERROR(Core, "Save state: NVNH virtual memory pools are not supported (their "
                            "MapVirtual mappings are not saved)");
            return Result::Unsupported;
        }
        const std::string table = CheckTable(
            "the memory pool table", s.pool_table, live_pool_table,
            [](const auto& a, const auto& b) {
                return a.va == b.va && a.address == b.address && a.size == b.size &&
                       a.flags == b.flags;
            });
        if (!table.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", table);
            return Result::Unsupported;
        }
        if (const std::string bindings = CheckTextureBindings(s, version); !bindings.empty()) {
            LOG_ERROR(Core, "Save state: NVNH {}", bindings);
            return Result::Corrupt;
        }
        if (version >= 3) {
            u64 raw = 0;
            u64 compressed = 0;
            if (const Result lists = ValidateListChunks(s, raw, compressed);
                lists != Result::Success) {
                return lists;
            }
        }
        return Result::Success;
    }

    std::string error;
    RecorderSaveState now;
    std::string summary;
    {
        const auto heartbeat_pause = runtime.PauseHeartbeatForSaveState();
        ApplyRuntime(runtime, *recorder, s);
        if (version >= 3) {
            summary = recorder->ApplySaveState(
                s.recorder, s.list_chunks.size(),
                [&s](size_t index, std::vector<u8>& out) {
                    const Snapshot::ListChunk& chunk = s.list_chunks[index];
                    out.resize(static_cast<size_t>(chunk.raw_size));
                    return Common::Compression::DecompressDataZSTD(chunk.compressed, out) ==
                           chunk.raw_size;
                },
                error);
        } else {
            now = recorder->CaptureSaveState();
            summary = recorder->ApplySaveState(s.recorder, error);
        }
        Core::NvnHle::Hle::RestoreTextureBindings(s.texture_bindings);
        Core::NvnHle::Hle::RestoreEventStorage(s.event_storage);
        RestoreHdrRequest(system, runtime, s);
    }
    LOG_INFO(Core, "Save state: NVNH restored {} windows; recorder: {}", s.windows.size(),
             summary);
    if (!error.empty()) {
        LOG_ERROR(Core, "Save state: NVNH {}", error);
        return Result::Corrupt;
    }
    if (version < 3 && now.list_fingerprint != s.recorder.list_fingerprint) {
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
