// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/boot_counter.h"
#include "common/logging.h"
#include "core/core.h"
#include "core/debugger/mapped_range_hook.h"
#include "core/hle/nvn/config.h"
#include "core/hle/nvn/hle_call.h"
#include "core/hle/nvn/hle_runtime.h"

namespace Core::NvnHle::Hle {

namespace {

struct PoolEntry {
    u64 va;
    u64 address;
    u64 size;
    u32 flags;
};

class PoolTable {
public:
    void Insert(u64 serial, const PoolEntry& entry) {
        std::lock_guard lock{mutex};
        for (auto it = entries.begin(); it != entries.end();) {
            it = it->second.va == entry.va ? entries.erase(it) : std::next(it);
        }
        entries[serial] = entry;
    }
    void EraseByVa(u64 va) {
        std::lock_guard lock{mutex};
        for (auto it = entries.begin(); it != entries.end();) {
            it = it->second.va == va ? entries.erase(it) : std::next(it);
        }
    }
    void Clear() {
        std::lock_guard lock{mutex};
        entries.clear();
    }
    bool FindBySerial(u64 serial, PoolEntry& out) {
        std::lock_guard lock{mutex};
        const auto it = entries.find(serial);
        if (it == entries.end()) {
            return false;
        }
        out = it->second;
        return true;
    }
    template <typename Visitor>
    void ForEach(Visitor&& visit) {
        std::lock_guard lock{mutex};
        for (const auto& [serial, entry] : entries) {
            if (visit(serial, entry)) {
                return;
            }
        }
    }

private:
    std::mutex mutex;
    std::unordered_map<u64, PoolEntry> entries;
};

PoolTable& Table() {
    static PoolTable* const table = new PoolTable;
    return *table;
}

}

bool FindMemoryPoolBySerial(u64 serial, u64& pool_va, u32& flags);
bool FindMemoryPoolByAddress(VideoCommon::Nvn::Recorder& rec, u64 address, u64& pool_va,
                             u64& offset);

bool FindMemoryPoolBySerial(u64 serial, u64& pool_va, u32& flags) {
    PoolEntry entry{};
    if (!Table().FindBySerial(serial, entry)) {
        return false;
    }
    pool_va = entry.va;
    flags = entry.flags;
    return true;
}

bool FindMemoryPoolByAddress(VideoCommon::Nvn::Recorder& rec, u64 address, u64& pool_va,
                             u64& offset) {
    bool found = false;
    Table().ForEach([&](u64 serial, const PoolEntry& entry) {
        if (entry.address == 0 || address < entry.address || address >= entry.address + entry.size) {
            return false;
        }
        const auto info = rec.GetMemoryPool(entry.va);
        if (!info || info->serial != serial) {
            return false;
        }
        pool_va = entry.va;
        offset = address - entry.address;
        found = true;
        return true;
    });
    return found;
}

void ClearPoolTable() {
    Table().Clear();
}

std::vector<PoolTableEntry> SnapshotPoolTable() {
    std::vector<PoolTableEntry> out;
    Table().ForEach([&out](u64 serial, const PoolEntry& entry) {
        out.push_back({serial, entry.va, entry.address, entry.size, entry.flags, 0});
        return false;
    });
    std::sort(out.begin(), out.end(),
              [](const PoolTableEntry& a, const PoolTableEntry& b) { return a.serial < b.serial; });
    return out;
}

void RestorePoolTable(const std::vector<PoolTableEntry>& entries) {
    Table().Clear();
    for (const PoolTableEntry& entry : entries) {
        Table().Insert(entry.serial, PoolEntry{entry.va, entry.address, entry.size, entry.flags});
    }
}

namespace {

constexpr u64 PbDevice = 0x00;
constexpr u64 PbMemory = 0x08;
constexpr u64 PbSize = 0x10;
constexpr u64 PbFlags = 0x18;
constexpr u64 PbNativeHandle = 0x20;

constexpr u64 MapRequestStride = 0x28;
constexpr s32 MapRequestBatch = 512;

constexpr u32 PoolCpuNoAccess = 0x1;
constexpr u32 PoolCpuUncached = 0x2;
constexpr u32 PoolCpuCached = 0x4;
constexpr u32 PoolGpuNoAccess = 0x8;
constexpr u32 PoolGpuUncached = 0x10;
constexpr u32 PoolGpuCached = 0x20;
constexpr u32 PoolPhysical = 0x100;
constexpr u32 PoolVirtual = 0x200;
constexpr u32 PoolBuilderDefaultFlags = 0x21;

constexpr u32 PoolGetFlagsMask = 0x1fffff;
constexpr u32 PoolGetFlagsMaskOlderSdk = 0x3fffff;

constexpr u64 PoolStorageAlignment = 0x1000;
constexpr u64 PoolPageSize = 0x10000;

constexpr u32 DeviceFlagUpgradeCpuUncached = 0x8000;

u32 StoredPoolFlags(u32 flags, u32 device_flags) {
    u32 cpu;
    bool uncached;
    if ((flags & PoolCpuUncached) != 0) {
        cpu = PoolCpuUncached;
        uncached = true;
    } else if ((flags & PoolCpuCached) != 0) {
        cpu = PoolCpuCached;
        uncached = false;
    } else if ((flags & PoolCpuNoAccess) != 0) {
        cpu = PoolCpuNoAccess;
        uncached = false;
    } else {
        cpu = PoolCpuUncached;
        uncached = true;
    }
    if (uncached && (device_flags & DeviceFlagUpgradeCpuUncached) != 0) {
        cpu = PoolCpuCached;
    }
    u32 gpu;
    if ((flags & PoolGpuCached) != 0) {
        gpu = PoolGpuCached;
    } else if ((flags & PoolGpuUncached) != 0) {
        gpu = PoolGpuUncached;
    } else if ((flags & PoolGpuNoAccess) != 0) {
        gpu = PoolGpuNoAccess;
    } else {
        gpu = PoolGpuCached;
    }
    if ((flags & PoolPhysical) != 0) {
        gpu = PoolGpuNoAccess;
    }
    if ((flags & PoolVirtual) != 0) {
        cpu = PoolCpuNoAccess;
    }
    return cpu | (flags & ~u32{0x3f}) | gpu;
}

void nvnMemoryPoolBuilderSetDefaults(Call& c) {
    const u64 builder = c.args.NextPointer();
    c.Store<u64>(builder + PbMemory, 0);
    c.Store<u64>(builder + PbSize, 0);
    c.Store<u64>(builder + PbFlags, PoolBuilderDefaultFlags);
    c.Store<s32>(builder + PbNativeHandle, 0);
}

void nvnMemoryPoolBuilderSetDevice(Call& c) {
    const u64 builder = c.args.NextPointer();
    c.Store<u64>(builder + PbDevice, c.args.NextPointer());
}

void nvnMemoryPoolBuilderSetStorage(Call& c) {
    const u64 builder = c.args.NextPointer();
    const u64 memory = c.args.NextPointer();
    const u64 size = c.args.NextU64();
    c.Store<u64>(builder + PbMemory, memory);
    c.Store<u64>(builder + PbSize, size);
    c.Store<s32>(builder + PbNativeHandle, 0);
}

void nvnMemoryPoolBuilderSetNativeHandleNVX(Call& c) {
    const u64 builder = c.args.NextPointer();
    const s32 handle = c.args.NextS32();
    c.Store<u64>(builder + PbMemory, 0);
    c.Store<u64>(builder + PbSize, 0);
    c.Store<s32>(builder + PbNativeHandle, handle);
}

void nvnMemoryPoolBuilderSetFlags(Call& c) {
    const u64 builder = c.args.NextPointer();
    c.Store<u32>(builder + PbFlags, static_cast<u32>(c.args.NextS32()));
}

void nvnMemoryPoolBuilderGetDevice(Call& c) {
    c.ret.SetU64(c.Load<u64>(c.args.NextPointer() + PbDevice));
}

void nvnMemoryPoolBuilderGetMemory(Call& c) {
    c.ret.SetU64(c.Load<u64>(c.args.NextPointer() + PbMemory));
}

void nvnMemoryPoolBuilderGetSize(Call& c) {
    c.ret.SetU64(c.Load<u64>(c.args.NextPointer() + PbSize));
}

void nvnMemoryPoolBuilderGetFlags(Call& c) {
    c.ret.SetU32(c.Load<u32>(c.args.NextPointer() + PbFlags));
}

void nvnMemoryPoolInitialize(Call& c) {
    const u64 pool = c.args.NextPointer();
    const u64 builder = c.args.NextPointer();
    if (c.Load<s32>(builder + PbNativeHandle) != 0) {
        c.ret.SetBool(false);
        return;
    }
    const u64 storage = c.Load<u64>(builder + PbMemory);
    const u64 size = c.Load<u64>(builder + PbSize);
    const u32 flags =
        StoredPoolFlags(c.Load<u32>(builder + PbFlags), c.runtime.device.flags.load());
    bool valid;
    if ((flags & PoolVirtual) != 0) {
        valid = storage == 0 && size != 0 && size % PoolPageSize == 0;
    } else {
        valid = storage != 0 && storage % PoolStorageAlignment == 0 && size != 0 &&
                size % PoolStorageAlignment == 0 &&
                ((flags & PoolPhysical) == 0 || size % PoolPageSize == 0);
    }
    if (!valid) {
        static Common::BootCounter logged;
        if (logged.First()) {
            LOG_WARNING(Core, "[nvn] MemoryPoolInitialize refused: storage {:#x}, size {:#x}, "
                              "flags {:#x}",
                        storage, size, flags);
        }
        c.ret.SetBool(false);
        return;
    }
    if (!c.rec.MemoryPoolInitialize(pool, storage, size, flags)) {
        c.ret.SetBool(false);
        return;
    }
    if (const auto info = c.rec.GetMemoryPool(pool)) {
        Table().Insert(info->serial, PoolEntry{pool, info->address, info->size, info->flags});
    }
    c.ret.SetBool(true);
}

void nvnMemoryPoolFinalize(Call& c) {
    const u64 pool = c.args.NextPointer();
    Table().EraseByVa(pool);
    c.rec.MemoryPoolFinalize(pool);
}

void nvnPoolSetDebugLabel(Call& c) {
    static_cast<void>(c);
}

}

namespace {

bool DiagMappedRanges() {
    static const bool on = SwitchOn("EDEN_NX2_DIAG_INVALIDATE");
    return on;
}

size_t DiagMappedRangeWords() {
    static const size_t count = [] {
        const char* text = std::getenv("EDEN_NX2_DIAG_INVALIDATE_WORDS");
        const unsigned long n = text != nullptr ? std::strtoul(text, nullptr, 10) : 0;
        return n == 0 ? size_t{16} : static_cast<size_t>((std::min)(n, 64UL));
    }();
    return count;
}

void LogMappedRange(Call& c, const char* what, u64 address, u64 size, const std::string& note) {
    if (size == 0) {
        return;
    }
    static std::atomic<u64> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) >= 200000) {
        return;
    }
    std::array<u32, 64> words{};
    const u64 bytes = (std::min<u64>)(size, DiagMappedRangeWords() * sizeof(u32));
    c.mem.Read(address, words.data(), bytes);
    std::string hex;
    for (u64 i = 0; i < bytes / 4; ++i) {
        hex += fmt::format(" {:08x}", words[i]);
    }
    LOG_INFO(Core,
             "[nvn] mapped-range {} f{} addr={:#x} size={:#x} last_seq={} completed={} words:{}{}",
             what, Core::g_nx2_present_count.load(std::memory_order_relaxed), address, size,
             c.rec.LastSeq(), c.rec.CompletedSeq(), hex, note);
}

}

void NoteMappedRangeWritten(Call& c, u64 address, u64 size) {
    c.rec.NotifyCpuWrite(address, size);
    if (DiagMappedRanges()) {
        LogMappedRange(c, "flush", address, size, {});
    }
}

void InvalidateMappedRange(Call& c, u64 address, u64 size) {
    std::string note;
    const u64 last_seq = c.rec.LastSeq();
    const u64 marker = c.rec.GpuWriteMarker();
    if (marker != 0 && size != 0) {
        const auto begin = std::chrono::steady_clock::now();
        bool reached = false;
        u64 writer = 0;
        u32 limit_ms = 0;
        const auto ready = [&] {
            if (!reached) {
                const VideoCommon::Nvn::GpuWriteState state =
                    c.rec.PollGpuWrites(marker, address, size, last_seq);
                limit_ms = state.wait_limit_ms;
                if (!state.replay_reached) {
                    return false;
                }
                reached = true;
                writer = state.writer_seq;
            }
            return writer == 0 || c.rec.CompletedSeq() >= writer;
        };
        bool done = ready();
        if (!done) {
            while (!done) {
                const auto waited = std::chrono::steady_clock::now() - begin;
                if (waited >= std::chrono::milliseconds{limit_ms} || c.runtime.HasFailed()) {
                    break;
                }
                done = c.WaitUntil(ready, std::chrono::milliseconds{1});
            }
        }
        const auto waited_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
        static std::atomic<u64> waits{0};
        static std::atomic<u64> timeouts{0};
        static std::atomic<u64> waited_total_us{0};
        if (writer != 0) {
            waits.fetch_add(1, std::memory_order_relaxed);
            waited_total_us.fetch_add(static_cast<u64>(waited_us), std::memory_order_relaxed);
        }
        if (!done) {
            if (timeouts.fetch_add(1, std::memory_order_relaxed) == 0) {
                LOG_WARNING(Core,
                            "[nvn] INVALIDATE_WRITEBACK: seq {} (last {}) not complete after {} ms "
                            "(completed {}, replay reached: {}); the read goes on without it",
                            writer, last_seq, limit_ms, c.rec.CompletedSeq(), reached);
            }
        }
        if (const u64 n = waits.load(std::memory_order_relaxed); n != 0 && n % 600 == 0 && writer != 0) {
            LOG_INFO(Core,
                     "[nvn] INVALIDATE_WRITEBACK: {} waits, {} timeouts, {} ms waited in all",
                     n, timeouts.load(std::memory_order_relaxed),
                     waited_total_us.load(std::memory_order_relaxed) / 1000);
        }
        note = fmt::format(" writer_seq={} waited_us={} done={}", writer, waited_us, done);
    }
    if (DiagMappedRanges()) {
        LogMappedRange(c, "invalidate", address, size, note);
    }
    if (const auto hook = Core::Trace::g_invalidate_hook.load(std::memory_order_acquire)) {
        hook(address, size);
    }
}

namespace {

void nvnMemoryPoolFlushMappedRange(Call& c) {
    const u64 pool = c.args.NextPointer();
    const s64 offset = c.args.NextS64();
    const u64 size = c.args.NextU64();
    if (const auto info = c.rec.QueryMemoryPool(pool);
        info && offset >= 0 && static_cast<u64>(offset) < info->size) {
        NoteMappedRangeWritten(c, info->address + static_cast<u64>(offset),
                               (std::min)(size, info->size - static_cast<u64>(offset)));
    }
}

void nvnMemoryPoolInvalidateMappedRange(Call& c) {
    const u64 pool = c.args.NextPointer();
    const s64 offset = c.args.NextS64();
    const u64 size = c.args.NextU64();
    if (const auto info = c.rec.QueryMemoryPool(pool);
        info && offset >= 0 && static_cast<u64>(offset) < info->size) {
        InvalidateMappedRange(c, info->address + static_cast<u64>(offset),
                              (std::min)(size, info->size - static_cast<u64>(offset)));
    }
}

void nvnMemoryPoolMap(Call& c) {
    const auto info = c.rec.QueryMemoryPool(c.args.NextPointer());
    c.ret.SetU64(info && (info->flags & (PoolCpuNoAccess | PoolVirtual)) == 0 ? info->address : 0);
}

void nvnMemoryPoolGetBufferAddress(Call& c) {
    const auto info = c.rec.QueryMemoryPool(c.args.NextPointer());
    c.ret.SetU64(info && (info->flags & PoolPhysical) == 0 ? info->address : 0);
}

void nvnMemoryPoolGetSize(Call& c) {
    const auto info = c.rec.QueryMemoryPool(c.args.NextPointer());
    c.ret.SetU64(info ? info->size : 0);
}

bool TryMemoryPoolGetFlags(VideoCommon::Nvn::Recorder& rec, u64& x0, const std::array<u64, 4>&) {
    const auto flags = rec.TryMemoryPoolFlags(x0);
    if (!flags) {
        return false;
    }
    const bool older = Runtime::Instance().device.OlderSdk();
    x0 = *flags & (older ? PoolGetFlagsMaskOlderSdk : PoolGetFlagsMask);
    return true;
}

void nvnMemoryPoolGetFlags(Call& c) {
    const auto info = c.rec.QueryMemoryPool(c.args.NextPointer());
    const u32 mask = c.runtime.device.OlderSdk() ? PoolGetFlagsMaskOlderSdk : PoolGetFlagsMask;
    c.ret.SetU32(info ? info->flags & mask : 0);
}

void nvnMemoryPoolMapVirtual(Call& c) {
    const u64 pool = c.args.NextPointer();
    const s32 count = c.args.NextS32();
    const u64 requests = c.args.NextPointer();
    const auto info = c.rec.GetMemoryPool(pool);
    if (!info || (info->flags & PoolVirtual) == 0) {
        c.ret.SetBool(false);
        return;
    }
    struct GuestRequest {
        u64 physical_pool;
        s64 physical_offset;
        s64 virtual_offset;
        u64 size;
        u64 storage_class;
    };
    static_assert(sizeof(GuestRequest) == MapRequestStride);
    std::array<GuestRequest, MapRequestBatch> batch;
    std::vector<VideoCommon::Nvn::Recorder::VirtualMapRequest> mapped;
    mapped.reserve((std::min)(static_cast<size_t>((std::max)(count, 0)), batch.size()));
    for (s64 first = 0; first < count; first += MapRequestBatch) {
        const s32 n = static_cast<s32>((std::min<s64>)(count - first, MapRequestBatch));
        if (!c.mem.Read(requests + static_cast<u64>(first) * MapRequestStride, batch.data(),
                        static_cast<size_t>(n) * MapRequestStride)) {
            c.ret.SetBool(false);
            return;
        }
        mapped.clear();
        for (s32 i = 0; i < n; ++i) {
            const GuestRequest& r = batch[static_cast<size_t>(i)];
            if (((static_cast<u64>(r.physical_offset) | static_cast<u64>(r.virtual_offset) |
                  r.size) &
                 (PoolPageSize - 1)) != 0) {
                c.ret.SetBool(false);
                return;
            }
            if (r.physical_pool == 0) {
                if (r.virtual_offset < 0 || r.size > info->size ||
                    static_cast<u64>(r.virtual_offset) > info->size - r.size) {
                    c.ret.SetBool(false);
                    return;
                }
                mapped.push_back({0, 0, static_cast<u64>(r.virtual_offset), r.size});
                continue;
            }
            const auto physical_info = c.rec.GetMemoryPool(r.physical_pool);
            if (!physical_info || r.physical_offset < 0 || r.virtual_offset < 0 ||
                r.size > info->size || static_cast<u64>(r.virtual_offset) > info->size - r.size ||
                r.size > physical_info->size ||
                static_cast<u64>(r.physical_offset) > physical_info->size - r.size) {
                static Common::BootCounter logged;
                if (logged.First()) {
                    LOG_WARNING(Core,
                                "[nvn] MapVirtual: bad request (virtual {:#x}+{:#x} of {:#x}, "
                                "physical pool {:#x} offset {:#x})",
                                r.virtual_offset, r.size, info->size, r.physical_pool,
                                r.physical_offset);
                }
                c.ret.SetBool(false);
                return;
            }
            mapped.push_back({r.physical_pool, static_cast<u64>(r.physical_offset),
                              static_cast<u64>(r.virtual_offset), r.size});
        }
        if (!c.rec.MemoryPoolMapVirtual(pool, mapped)) {
            c.ret.SetBool(false);
            return;
        }
    }
    c.ret.SetBool(true);
}


void nvnTexturePoolInitialize(Call& c) {
    const u64 texture_pool = c.args.NextPointer();
    const u64 memory_pool = c.args.NextPointer();
    const s64 offset = c.args.NextS64();
    const s32 count = c.args.NextS32();
    c.ret.SetBool(c.rec.TexturePoolInitialize(texture_pool, memory_pool, offset, count));
}

void nvnTexturePoolFinalize(Call& c) {
    c.rec.TexturePoolFinalize(c.args.NextPointer());
}

void nvnTexturePoolRegisterTexture(Call& c) {
    const u64 pool = c.args.NextPointer();
    const s32 id = c.args.NextS32();
    const u64 texture = c.args.NextPointer();
    const u64 view = c.args.NextPointer();
    c.rec.RegisterTexture(pool, id, texture, view);
}

void nvnTexturePoolRegisterImage(Call& c) {
    const u64 pool = c.args.NextPointer();
    const s32 id = c.args.NextS32();
    const u64 texture = c.args.NextPointer();
    const u64 view = c.args.NextPointer();
    c.rec.RegisterImage(pool, id, texture, view);
}

u64 MemoryPoolVaOfSerial(u64 pool_serial) {
    u64 va = 0;
    u32 flags = 0;
    return FindMemoryPoolBySerial(pool_serial, va, flags) ? va : 0;
}

void nvnTexturePoolGetMemoryPool(Call& c) {
    const auto info = c.rec.GetTexturePool(c.args.NextPointer());
    c.ret.SetU64(info ? MemoryPoolVaOfSerial(info->pool_serial) : 0);
}

void nvnTexturePoolGetMemoryOffset(Call& c) {
    const auto info = c.rec.GetTexturePool(c.args.NextPointer());
    c.ret.SetU64(info ? info->pool_offset : 0);
}

void nvnTexturePoolGetSize(Call& c) {
    const auto info = c.rec.GetTexturePool(c.args.NextPointer());
    c.ret.SetU32(info ? info->count : 0);
}

VideoCommon::Nvn::SamplerDesc ReservedSampler(u8 filter, f32 max_anisotropy) {
    constexpr u8 WrapClampToEdge = 7;
    constexpr u8 CompareFuncLess = 2;
    VideoCommon::Nvn::SamplerDesc desc{};
    desc.min_filter = filter;
    desc.mag_filter = filter;
    desc.wrap_s = desc.wrap_t = desc.wrap_r = WrapClampToEdge;
    desc.compare_func = CompareFuncLess;
    desc.lod_max = 1000.0f;
    desc.max_anisotropy = max_anisotropy;
    return desc;
}

void nvnSamplerPoolInitialize(Call& c) {
    const u64 sampler_pool = c.args.NextPointer();
    const u64 memory_pool = c.args.NextPointer();
    const s64 offset = c.args.NextS64();
    const s32 count = c.args.NextS32();
    if (!c.rec.SamplerPoolInitialize(sampler_pool, memory_pool, offset, count)) {
        c.ret.SetBool(false);
        return;
    }
    constexpr u8 FilterNearest = 0;
    constexpr u8 FilterLinear = 1;
    const VideoCommon::Nvn::SamplerDesc reserved[] = {
        ReservedSampler(FilterLinear, 1.0f),
        ReservedSampler(FilterLinear, 2.0f),
        ReservedSampler(FilterNearest, 2.0f),
    };
    for (s32 id = 0; id < static_cast<s32>(std::size(reserved)) && id < count; ++id) {
        c.rec.RegisterSamplerParams(sampler_pool, id, reserved[id]);
    }
    c.ret.SetBool(true);
}

void nvnSamplerPoolFinalize(Call& c) {
    c.rec.SamplerPoolFinalize(c.args.NextPointer());
}

void nvnSamplerPoolRegisterSampler(Call& c) {
    const u64 pool = c.args.NextPointer();
    const s32 id = c.args.NextS32();
    const u64 sampler = c.args.NextPointer();
    c.rec.RegisterSampler(pool, id, sampler);
}

void nvnSamplerPoolGetMemoryPool(Call& c) {
    const auto info = c.rec.GetSamplerPool(c.args.NextPointer());
    c.ret.SetU64(info ? MemoryPoolVaOfSerial(info->pool_serial) : 0);
}

void nvnSamplerPoolGetMemoryOffset(Call& c) {
    const auto info = c.rec.GetSamplerPool(c.args.NextPointer());
    c.ret.SetU64(info ? info->pool_offset : 0);
}

void nvnSamplerPoolGetSize(Call& c) {
    const auto info = c.rec.GetSamplerPool(c.args.NextPointer());
    c.ret.SetU32(info ? info->count : 0);
}

}

void RegisterPoolFunctions(Registry& registry) {
    NVN_HLE(registry, nvnMemoryPoolBuilderSetDefaults);
    NVN_HLE(registry, nvnMemoryPoolBuilderSetDevice);
    NVN_HLE(registry, nvnMemoryPoolBuilderSetStorage);
    NVN_HLE(registry, nvnMemoryPoolBuilderSetNativeHandleNVX);
    NVN_HLE(registry, nvnMemoryPoolBuilderSetFlags);
    NVN_HLE(registry, nvnMemoryPoolBuilderGetDevice);
    NVN_HLE(registry, nvnMemoryPoolBuilderGetMemory);
    NVN_HLE(registry, nvnMemoryPoolBuilderGetSize);
    NVN_HLE(registry, nvnMemoryPoolBuilderGetFlags);
    NVN_HLE(registry, nvnMemoryPoolInitialize);
    NVN_HLE(registry, nvnMemoryPoolFinalize);
    NVN_HLE(registry, nvnMemoryPoolMap);
    NVN_HLE(registry, nvnMemoryPoolGetBufferAddress);
    NVN_HLE(registry, nvnMemoryPoolGetSize);
    registry.Add<&nvnMemoryPoolGetFlags>("nvnMemoryPoolGetFlags", &TryMemoryPoolGetFlags);
    NVN_HLE(registry, nvnMemoryPoolMapVirtual);
    NVN_HLE(registry, nvnMemoryPoolFlushMappedRange);
    NVN_HLE(registry, nvnMemoryPoolInvalidateMappedRange);
    registry.Add<&nvnPoolSetDebugLabel>("nvnMemoryPoolSetDebugLabel");

    NVN_HLE(registry, nvnTexturePoolInitialize);
    NVN_HLE(registry, nvnTexturePoolFinalize);
    NVN_HLE(registry, nvnTexturePoolRegisterTexture);
    NVN_HLE(registry, nvnTexturePoolRegisterImage);
    NVN_HLE(registry, nvnTexturePoolGetMemoryPool);
    NVN_HLE(registry, nvnTexturePoolGetMemoryOffset);
    NVN_HLE(registry, nvnTexturePoolGetSize);
    registry.Add<&nvnPoolSetDebugLabel>("nvnTexturePoolSetDebugLabel");

    NVN_HLE(registry, nvnSamplerPoolInitialize);
    NVN_HLE(registry, nvnSamplerPoolFinalize);
    NVN_HLE(registry, nvnSamplerPoolRegisterSampler);
    NVN_HLE(registry, nvnSamplerPoolGetMemoryPool);
    NVN_HLE(registry, nvnSamplerPoolGetMemoryOffset);
    NVN_HLE(registry, nvnSamplerPoolGetSize);
    registry.Add<&nvnPoolSetDebugLabel>("nvnSamplerPoolSetDebugLabel");
}

}
