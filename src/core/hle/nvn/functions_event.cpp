// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>

#include "core/hle/nvn/hle_call.h"
#include "core/hle/nvn/hle_runtime.h"

namespace Core::NvnHle::Hle {
namespace {

constexpr u64 EbPool = 0x00;
constexpr u64 EbOffset = 0x08;
constexpr u64 EbBytes = 0x10;

constexpr u32 SignalModeAdd = 1;

struct EventStorage {
    u64 pool;
    s64 offset;
};

class StorageTable {
public:
    void Set(u64 serial, const EventStorage& storage) {
        std::lock_guard lock{mutex};
        entries[serial] = storage;
    }
    void Erase(u64 serial) {
        std::lock_guard lock{mutex};
        entries.erase(serial);
    }
    bool Find(u64 serial, EventStorage& out) {
        std::lock_guard lock{mutex};
        const auto it = entries.find(serial);
        if (it == entries.end()) {
            return false;
        }
        out = it->second;
        return true;
    }
    void Replace(const std::vector<EventStorageEntry>& saved) {
        std::lock_guard lock{mutex};
        entries.clear();
        for (const EventStorageEntry& entry : saved) {
            entries[entry.serial] = EventStorage{entry.pool, entry.offset};
        }
    }
    std::vector<EventStorageEntry> Entries() {
        std::lock_guard lock{mutex};
        std::vector<EventStorageEntry> out;
        out.reserve(entries.size());
        for (const auto& [serial, storage] : entries) {
            out.push_back({serial, storage.pool, storage.offset});
        }
        return out;
    }

private:
    std::mutex mutex;
    std::unordered_map<u64, EventStorage> entries;
};

StorageTable& Storage() {
    static StorageTable* const table = new StorageTable;
    return *table;
}

u64 TagSerial(Call& c, u64 va) {
    const auto tag = c.Load<VideoCommon::Nvn::GuestTag>(va);
    return tag.magic == VideoCommon::Nvn::GUEST_TAG_MAGIC &&
                   tag.kind == static_cast<u32>(VideoCommon::Nvn::ObjectKind::Event)
               ? tag.serial
               : 0;
}

void nvnEventBuilderSetDefaults(Call& c) {
    c.Zero(c.args.NextPointer(), EbBytes);
}

void nvnEventBuilderSetStorage(Call& c) {
    const u64 builder = c.args.NextPointer();
    const u64 pool = c.args.NextPointer();
    const s64 offset = c.args.NextS64();
    c.Store<u64>(builder + EbPool, pool);
    c.Store<s64>(builder + EbOffset, offset);
}

void nvnEventBuilderGetMemoryPool(Call& c) {
    c.ret.SetU64(c.Load<u64>(c.args.NextPointer() + EbPool));
}

void nvnEventBuilderGetMemoryOffset(Call& c) {
    c.ret.SetU64(c.Load<u64>(c.args.NextPointer() + EbOffset));
}

void nvnEventBuilderGetStorage(Call& c) {
    const u64 builder = c.args.NextPointer();
    const u64 offset_out = c.args.NextPointer();
    if (offset_out != 0) {
        c.Store<s64>(offset_out, c.Load<s64>(builder + EbOffset));
    }
    c.ret.SetU64(c.Load<u64>(builder + EbPool));
}

void nvnEventInitialize(Call& c) {
    const u64 event = c.args.NextPointer();
    const u64 builder = c.args.NextPointer();
    const u64 pool = c.Load<u64>(builder + EbPool);
    const s64 offset = c.Load<s64>(builder + EbOffset);
    if (!c.rec.EventInitialize(event, pool, offset)) {
        c.ret.SetBool(false);
        return;
    }
    if (const u64 serial = TagSerial(c, event)) {
        Storage().Set(serial, EventStorage{pool, offset});
    }
    c.ret.SetBool(true);
}

void nvnEventFinalize(Call& c) {
    const u64 event = c.args.NextPointer();
    if (const u64 serial = TagSerial(c, event)) {
        Storage().Erase(serial);
    }
    c.rec.EventFinalize(event);
}

void nvnEventGetValue(Call& c) {
    const u64 event = c.args.NextPointer();
    const auto value = c.rec.EventGetValue(event);
    if (Runtime::TimelineEnabled()) {
        Runtime::TimelineNote("guest_eventget", 0,
                              fmt::format("event={:#x} value={}", event, value.value_or(0)));
    }
    c.ret.SetU32(value ? *value : 0);
}

void nvnEventSignal(Call& c) {
    const u64 event = c.args.NextPointer();
    const u32 mode = c.args.NextU32();
    const u32 value = c.args.NextU32();
    if (Runtime::TimelineEnabled()) {
        Runtime::TimelineNote("guest_eventsignal", 0,
                              fmt::format("event={:#x} mode={} value={}", event, mode, value));
    }
    c.rec.EventSignal(event, mode == SignalModeAdd ? 1 : 0, value);
    c.runtime.WakeWaiters();
}

void nvnEventGetMemoryPool(Call& c) {
    EventStorage storage{};
    const u64 serial = TagSerial(c, c.args.NextPointer());
    c.ret.SetU64(serial != 0 && Storage().Find(serial, storage) ? storage.pool : 0);
}

void nvnEventGetMemoryOffset(Call& c) {
    EventStorage storage{};
    const u64 serial = TagSerial(c, c.args.NextPointer());
    c.ret.SetU64(serial != 0 && Storage().Find(serial, storage)
                     ? static_cast<u64>(storage.offset)
                     : 0);
}

}

std::vector<EventStorageEntry> SnapshotEventStorage() {
    std::vector<EventStorageEntry> out = Storage().Entries();
    std::sort(out.begin(), out.end(), [](const EventStorageEntry& a, const EventStorageEntry& b) {
        return a.serial < b.serial;
    });
    return out;
}

void RestoreEventStorage(const std::vector<EventStorageEntry>& entries) {
    Storage().Replace(entries);
}

void RegisterEventFunctions(Registry& registry) {
    NVN_HLE(registry, nvnEventBuilderSetDefaults);
    NVN_HLE(registry, nvnEventBuilderSetStorage);
    NVN_HLE(registry, nvnEventBuilderGetMemoryPool);
    NVN_HLE(registry, nvnEventBuilderGetMemoryOffset);
    NVN_HLE(registry, nvnEventBuilderGetStorage);
    NVN_HLE(registry, nvnEventInitialize);
    NVN_HLE(registry, nvnEventFinalize);
    NVN_HLE(registry, nvnEventGetValue);
    NVN_HLE(registry, nvnEventSignal);
    NVN_HLE(registry, nvnEventGetMemoryPool);
    NVN_HLE(registry, nvnEventGetMemoryOffset);
}

}
