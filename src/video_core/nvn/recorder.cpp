// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <string_view>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <iterator>
#include <cstring>
#include <unordered_set>

#include "common/scope_exit.h"
#include "video_core/nvn/recorder_impl.h"
#include "video_core/textures/texture.h"

namespace VideoCommon::Nvn {


u32 DescriptorTable::Allocate(u32 count) {
    const u32 span = std::max<u32>(256, (count + 255) & ~255U);
    std::lock_guard lock{mutex};
    for (Range& range : ranges) {
        if (!range.used && range.span >= span) {
            range.used = true;
            return range.base;
        }
    }
    const u32 base = ranges.empty() ? 0 : ranges.back().base + ranges.back().span;
    ranges.push_back(Range{base, span, true});
    return base;
}

std::vector<u64> DescriptorTable::Release(u32 base) {
    std::lock_guard lock{mutex};
    for (Range& range : ranges) {
        if (range.base == base && range.used) {
            range.used = false;
            const size_t first = std::min<size_t>(base, entries.size());
            const size_t last = std::min<size_t>(static_cast<size_t>(base) + range.span, entries.size());
            std::vector<u64> removed;
            for (size_t i = first; i < last; ++i) {
                if (entries[i] != 0) {
                    removed.push_back(entries[i]);
                    entries[i] = 0;
                    MarkDirty(i);
                }
            }
            return removed;
        }
    }
    return {};
}

bool DescriptorTable::Set(u32 base, u32 id, u64 serial, u64& previous) {
    std::lock_guard lock{mutex};
    const size_t index = static_cast<size_t>(base) + id;
    if (index >= entries.size()) {
        block_revisions.resize(index / EntriesPerBlock + 1);
        entries.resize(index + 1, 0);
    }
    previous = entries[index];
    if (previous == serial) {
        return false;
    }
    entries[index] = serial;
    MarkDirty(index);
    return true;
}

u32 DescriptorTable::ReplaceSerial(u64 old_serial, u64 new_serial) {
    if (old_serial == new_serial) {
        return 0;
    }
    std::lock_guard lock{mutex};
    u32 replaced = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i] == old_serial) {
            entries[i] = new_serial;
            MarkDirty(i);
            ++replaced;
        }
    }
    return replaced;
}

IdSnapshot DescriptorTable::Snapshot() {
    std::lock_guard lock{mutex};
    if (dirty || !snapshot) {
        size_t size = entries.size();
        while (size > 0 && entries[size - 1] == 0) {
            --size;
        }
        snapshot.reset();
        std::unique_ptr<std::vector<u64>> next;
        u64 previous{};
        {
            std::lock_guard guard{spare->mutex};
            next = std::move(spare->table);
            previous = spare->revision;
        }
        if (!next) {
            next = std::make_unique<std::vector<u64>>(entries.begin(), entries.begin() + size);
        } else {
            next->resize(size);
            for (size_t i = 0; i < size; i += EntriesPerBlock) {
                if (block_revisions[i / EntriesPerBlock] > previous) {
                    std::copy_n(entries.data() + i, std::min(EntriesPerBlock, size - i),
                                next->data() + i);
                }
            }
        }
        snapshot = {next.release(), [slot = spare, current = ++revision](std::vector<u64>* old) {
                        std::unique_ptr<std::vector<u64>> retired{old};
                        std::lock_guard guard{slot->mutex};
                        slot->table.swap(retired);
                        slot->revision = current;
                    }};
        dirty = false;
    }
    return IdSnapshot{snapshot};
}


Recorder::Impl::Impl(GuestMemory& memory_, Sink& sink_)
    : memory{memory_}, sink{sink_}, recorded_word_pool{[] {
          const char* value = std::getenv("EDEN_NX2_NVN_RECYCLE_RECORDED_WORDS");
          return value == nullptr || std::string_view{value} != "0"
                     ? std::make_shared<RecordedWordPool>()
                     : nullptr;
      }()} {}

bool Recorder::Impl::GuestRead(u64 va, void* dst, size_t size) {
    if (size <= 0x1000 && (va & 0xFFF) + size <= 0x1000) {
        if (const u8* host = memory.Pointer(va)) {
            std::memcpy(dst, host, size);
            return true;
        }
    }
    if (!memory.Read(va, dst, size)) {
        ++stats.bad_guest_read;
        return false;
    }
    return true;
}

bool Recorder::Impl::GuestWrite(u64 va, const void* src, size_t size) {
    if (!memory.Write(va, src, size)) {
        ++stats.bad_guest_write;
        return false;
    }
    return true;
}

bool Recorder::Impl::ReadTag(u64 va, GuestTag& tag) {
    return GuestRead(va, &tag, sizeof(tag));
}

bool Recorder::Impl::WriteTag(u64 va, ObjectKind kind, u64 serial) {
    const GuestTag tag{GUEST_TAG_MAGIC, static_cast<u32>(kind), serial};
    return GuestWrite(va, &tag, sizeof(tag));
}

void Recorder::Impl::ClearTag(u64 va) {
    const GuestTag tag{};
    GuestWrite(va, &tag, sizeof(tag));
}

void Recorder::Impl::FreeSimple(u64 serial) {
    switch (SerialKind(serial)) {
    case ObjectKind::Device:
        devices.Free(serial);
        break;
    case ObjectKind::Queue:
        queues.Free(serial);
        break;
    case ObjectKind::CommandBuffer:
        command_buffers.Free(serial);
        break;
    case ObjectKind::MemoryPool:
        memory_pools.Free(serial);
        break;
    case ObjectKind::TexturePool:
        texture_pools.Free(serial);
        break;
    case ObjectKind::SamplerPool:
        sampler_pools.Free(serial);
        break;
    case ObjectKind::Texture:
        textures.Free(serial);
        break;
    case ObjectKind::Sampler:
        samplers.Free(serial);
        break;
    case ObjectKind::Buffer:
        buffers.Free(serial);
        break;
    case ObjectKind::Program:
        programs.Free(serial);
        break;
    case ObjectKind::Sync:
        syncs.Free(serial);
        break;
    case ObjectKind::Event:
        events.Free(serial);
        break;
    case ObjectKind::Window:
        windows.Free(serial);
        break;
    case ObjectKind::Invalid:
        break;
    }
}

void Recorder::Impl::Release(ObjectKind kind, u64 va, u64 serial) {
    ClearTag(va);
    switch (kind) {
    case ObjectKind::MemoryPool:
    case ObjectKind::Texture:
    case ObjectKind::Sampler:
    case ObjectKind::Program:
        MarkFinalized(serial);
        break;
    default:
        FreeSimple(serial);
        break;
    }
}

SinkObject* Recorder::Impl::StateOf(u64 serial) {
    switch (SerialKind(serial)) {
    case ObjectKind::MemoryPool:
        return memory_pools.Get(serial);
    case ObjectKind::Texture:
        return textures.Get(serial);
    case ObjectKind::Sampler:
        return samplers.Get(serial);
    case ObjectKind::Program:
        return programs.Get(serial);
    default:
        return nullptr;
    }
}

SinkObject* Recorder::Impl::PoolRefOwner(u64 serial) {
    switch (SerialKind(serial)) {
    case ObjectKind::Texture: {
        TextureObject* texture = textures.Get(serial);
        if (!texture) {
            return nullptr;
        }
        return texture->desc.view_of != 0 ? textures.Get(texture->desc.view_of) : texture;
    }
    case ObjectKind::Sampler:
        return samplers.Get(serial);
    default:
        return nullptr;
    }
}

void Recorder::Impl::AddPoolRef(u64 serial, u32 count) {
    if (serial == 0 || count == 0) {
        return;
    }
    if (SinkObject* owner = PoolRefOwner(serial)) {
        owner->pool_refs.fetch_add(count, std::memory_order_acq_rel);
    }
}

bool Recorder::Impl::ReleasePoolRef(u64 serial, u32 count) {
    if (serial == 0 || count == 0) {
        return false;
    }
    bool queued = false;
    if (SinkObject* owner = PoolRefOwner(serial)) {
        const u32 prev = owner->pool_refs.fetch_sub(count, std::memory_order_acq_rel);
        if (prev <= count) {
            std::lock_guard lock{retire_mutex};
            if (owner->finalized) {
                owner->destroy_after = (std::max)(owner->destroy_after, next_seq.load());
                if (!owner->in_retire_list &&
                    owner->pool_refs.load(std::memory_order_acquire) == 0) {
                    owner->in_retire_list = true;
                    retire_list.push_back(owner->serial);
                    retire_pending.store(static_cast<u32>(retire_list.size()),
                                         std::memory_order_release);
                    queued = true;
                }
            }
        }
    }
    return queued;
}

bool Recorder::Impl::ReleasePoolRefs(const std::vector<u64>& serials) {
    bool queued = false;
    for (const u64 serial : serials) {
        queued |= ReleasePoolRef(serial);
    }
    return queued;
}

void Recorder::Impl::MarkFinalized(u64 serial) {
    SinkObject* state = StateOf(serial);
    if (!state) {
        return;
    }
    bool queued = false;
    {
        std::lock_guard lock{retire_mutex};
        if (state->finalized) {
            return;
        }
        state->finalized = true;
        state->destroy_after = next_seq.load();
        if (!state->in_retire_list && state->pool_refs.load(std::memory_order_acquire) == 0) {
            state->in_retire_list = true;
            retire_list.push_back(serial);
            retire_pending.store(static_cast<u32>(retire_list.size()),
                                 std::memory_order_release);
            queued = true;
        }
    }
    if (queued) {
        RunRetire();
    }
}

void Recorder::Impl::AbandonRecording(CommandBufferObject& cb) {
    if (cb.recording == 0 && cb.refs.empty()) {
        return;
    }
    if (cb.bindings_va) {
        DrainBindings(cb);
        FinishBindings(cb);
    }
    ReleaseRefs(cb.refs);
    cb.words.clear();
    cb.index = {};
    cb.refs.clear();
    cb.actions.clear();
    cb.pieces.clear();
    cb.ref_cache.fill(0);
    cb.recording = 0;
    RunRetire();
}

void Recorder::Impl::ReleaseRefs(const std::vector<u64>& refs) {
    for (const u64 serial : refs) {
        if (SinkObject* state = StateOf(serial)) {
            state->list_refs.fetch_sub(1);
        }
    }
}

void Recorder::Impl::RunRetire() {
    if (retire_pending.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::vector<u64> ready;
    {
        std::lock_guard lock{retire_mutex};
        const u64 completed = completed_seq.load();
        for (size_t i = 0; i < retire_list.size();) {
            const u64 serial = retire_list[i];
            SinkObject* const state = StateOf(serial);
            if (!state) {
                retire_list[i] = retire_list.back();
                retire_list.pop_back();
                continue;
            }
            if (state->pool_refs.load(std::memory_order_acquire) != 0) {
                state->in_retire_list = false;
                retire_list[i] = retire_list.back();
                retire_list.pop_back();
                continue;
            }
            if (completed >= state->destroy_after && state->list_refs.load() == 0) {
                state->in_retire_list = false;
                ready.push_back(serial);
                retire_list[i] = retire_list.back();
                retire_list.pop_back();
                continue;
            }
            ++i;
        }
        retire_pending.store(static_cast<u32>(retire_list.size()), std::memory_order_release);
    }
    if (ready.empty()) {
        return;
    }
    std::vector<u64> destroy;
    for (const u64 serial : ready) {
        switch (SerialKind(serial)) {
        case ObjectKind::Texture: {
            if (TextureObject* texture = textures.Get(serial)) {
                for (const auto& view : texture->views) {
                    destroy.push_back(view.second);
                    textures.Free(view.second);
                }
            }
            destroy.push_back(serial);
            break;
        }
        case ObjectKind::Program: {
            const ProgramObject* program = programs.Get(serial);
            if (program && program->created.load()) {
                destroy.push_back(serial);
            }
            break;
        }
        default:
            destroy.push_back(serial);
            break;
        }
        FreeSimple(serial);
    }
    std::lock_guard lock{destroy_mutex};
    destroy_queue.insert(destroy_queue.end(), destroy.begin(), destroy.end());
}

void Recorder::Impl::FlushDestroysLocked() {
    std::vector<u64> serials;
    {
        std::lock_guard lock{destroy_mutex};
        serials.swap(destroy_queue);
    }
    for (const u64 serial : serials) {
        sink.Destroy(serial);
        ++stats.retired_objects;
    }
}


bool Recorder::Impl::EnsureProgramLocked(ProgramObject& program, bool force) {
    if (program.created.load()) {
        return true;
    }
    for (u32 stage = 0; stage < PROGRAM_STAGES; ++stage) {
        if (!(program.pending_mask & (1U << stage))) {
            continue;
        }
        std::vector<u8> code(program.code_size[stage]);
        if (memory.Read(program.code_address[stage], code.data(), code.size())) {
            program.desc.code[stage] = std::move(code);
            program.pending_mask &= ~(1U << stage);
        }
    }
    if (program.pending_mask != 0) {
        if (!force) {
            return false;
        }
        NVN_WARN_LIMITED(stats.program_code_unavailable,
                         "[nvn] program {:#x} created with unreadable code (pending mask {:#x})",
                         program.serial, program.pending_mask);
        program.pending_mask = 0;
    }
    FlushDestroysLocked();
    sink.CreateProgram(program.desc);
    program.created.store(true);
    for (u32 stage = 0; stage < PROGRAM_STAGES; ++stage) {
        std::vector<u8>{}.swap(program.desc.control[stage]);
        std::vector<u8>{}.swap(program.desc.code[stage]);
    }
    return true;
}


u64 Recorder::Impl::ViewSerialFor(TextureObject& texture, const TextureViewDesc& view) {
    std::lock_guard lock{sink_mutex};
    for (const auto& entry : texture.views) {
        if (std::memcmp(&entry.first, &view, sizeof(view)) == 0) {
            return entry.second;
        }
    }
    TextureObject* object = textures.Allocate();
    if (!object) {
        NVN_BAD_ARGUMENT(stats, "texture table full");
        return texture.serial;
    }
    object->desc = texture.desc;
    object->desc.serial = object->serial;
    object->desc.view_of = texture.serial;
    object->desc.view = view;
    FlushDestroysLocked();
    sink.CreateTexture(object->desc);
    texture.views.emplace_back(view, object->serial);
    return object->serial;
}

u64 Recorder::Impl::AnonymousSamplerSerial(const SamplerDesc& desc) {
    u64 hash = 0xCBF29CE484222325ULL;
    const auto mix = [&hash](const void* data, size_t size) {
        const auto* bytes = static_cast<const u8*>(data);
        for (size_t i = 0; i < size; ++i) {
            hash = (hash ^ bytes[i]) * 0x100000001B3ULL;
        }
    };
    const u8 small[8] = {desc.min_filter, desc.mag_filter,   desc.wrap_s,   desc.wrap_t,
                         desc.wrap_r,     desc.compare_mode, desc.compare_func, desc.reduction};
    mix(small, sizeof(small));
    mix(&desc.lod_min, 4);
    mix(&desc.lod_max, 4);
    mix(&desc.lod_bias, 4);
    mix(&desc.max_anisotropy, 4);
    mix(desc.border, sizeof(desc.border));
    mix(desc.border_words.data(), sizeof(desc.border_words));
    mix(&desc.lod_snap, sizeof(desc.lod_snap));

    const auto same = [&desc](const SamplerDesc& other) {
        return std::memcmp(&desc.min_filter, &other.min_filter, 8) == 0 &&
               desc.lod_min == other.lod_min && desc.lod_max == other.lod_max &&
               desc.lod_bias == other.lod_bias && desc.max_anisotropy == other.max_anisotropy &&
               desc.lod_snap == other.lod_snap && desc.border_words == other.border_words &&
               std::memcmp(desc.border, other.border, sizeof(desc.border)) == 0;
    };
    std::lock_guard anonymous_lock{anonymous_sampler_mutex};
    auto& bucket = anonymous_samplers[hash];
    for (const u64 serial : bucket) {
        if (const SamplerObject* existing = samplers.Get(serial); existing && same(existing->desc)) {
            return serial;
        }
    }
    SamplerObject* object = samplers.Allocate();
    if (!object) {
        NVN_BAD_ARGUMENT(stats, "sampler table full");
        return 0;
    }
    object->desc = desc;
    object->desc.serial = object->serial;
    {
        std::lock_guard lock{sink_mutex};
        FlushDestroysLocked();
        sink.CreateSampler(object->desc);
    }
    bucket.push_back(object->serial);
    return object->serial;
}


ListLookup Recorder::Impl::FindListLocked(u64 handle, u64 presents) {
    if (handle < SYNTHETIC_BASE) {
        const auto it = lists_by_handle.find(handle);
        return it == lists_by_handle.end() ? ListLookup{} : it->second;
    }
    const auto it = lists.find(handle);
    if (it == lists.end()) {
        return {};
    }
    ListEntry& entry = it->second;
    entry.last_used_present = presents;
    if (synthetic_cap_bytes != 0 || synthetic_lru.size() >= MAX_SYNTHETIC_LISTS / 2) {
        synthetic_lru.erase(entry.stamp);
        entry.stamp = ++lru_clock;
        synthetic_lru.emplace(entry.stamp, handle);
    }
    return {entry.list.get(), {}};
}

void Recorder::Impl::NoteCalleesLocked(const List& list, bool add) {
    for (const u64 callee : list.callees) {
        const auto it = lists.find(callee);
        if (it == lists.end()) {
            continue;
        }
        if (add) {
            ++it->second.callers;
        } else if (it->second.callers != 0) {
            --it->second.callers;
        }
    }
}

std::map<u64, ListEntry>::iterator Recorder::Impl::EraseListLocked(
    std::map<u64, ListEntry>::iterator it, std::vector<std::shared_ptr<const List>>& removed) {
    if (it->first >= SYNTHETIC_BASE) {
        synthetic_lru.erase(it->second.stamp);
        synthetic_count -= (std::min<u64>)(synthetic_count, 1);
        synthetic_bytes -= (std::min)(synthetic_bytes, it->second.bytes);
        stats.synthetic_lists.store(synthetic_count, std::memory_order_relaxed);
        stats.synthetic_list_bytes.store(synthetic_bytes, std::memory_order_relaxed);
    } else {
        lists_by_handle.erase(it->first);
    }
    if (it->second.list) {
        NoteCalleesLocked(*it->second.list, false);
    }
    removed.push_back(std::move(it->second.list));
    return lists.erase(it);
}

void Recorder::Impl::EvictSyntheticOverCapLocked(std::vector<std::shared_ptr<const List>>& removed) {
    if (synthetic_cap_bytes == 0) {
        return;
    }
    constexpr size_t MAX_SKIPPED = 1024;
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    size_t skipped = 0;
    auto it = synthetic_lru.begin();
    while (it != synthetic_lru.end() && synthetic_bytes > synthetic_cap_bytes) {
        const auto victim = lists.find(it->second);
        if (victim == lists.end()) {
            it = synthetic_lru.erase(it);
            continue;
        }
        const ListEntry& entry = victim->second;
        if (presents - (std::min)(presents, entry.last_used_present) < synthetic_idle_presents) {
            break;
        }
        if (entry.callers != 0) {
            if (++skipped > MAX_SKIPPED) {
                break;
            }
            ++it;
            continue;
        }
        const auto next = std::next(it);
        EraseListLocked(victim, removed);
        ++stats.synthetic_cap_evictions;
        it = next;
    }
}

void Recorder::Impl::InsertList(u64 handle, const std::vector<std::pair<u64, u64>>& ranges,
                                std::shared_ptr<const List> list) {
    std::vector<std::shared_ptr<const List>> removed;
    {
        std::lock_guard lock{lists_mutex};
        for (const auto& [low, high] : ranges) {
            auto it = lists.lower_bound(low);
            if (it != lists.begin()) {
                const auto previous = std::prev(it);
                if (previous->second.end > low) {
                    EraseListLocked(previous, removed);
                }
            }
            while (it != lists.end() && it->first < high) {
                it = EraseListLocked(it, removed);
            }
        }
        if (const auto existing = lists.find(handle); existing != lists.end()) {
            EraseListLocked(existing, removed);
        }
        const List& inserted = *list;
        auto [inserted_it, inserted_ok] = lists.try_emplace(handle);
        ListEntry& entry = inserted_it->second;
        if (handle < SYNTHETIC_BASE) {
            ListLookup lookup{&inserted, {}};
            if (inserted.index.expand.empty() && inserted.refs.empty() &&
                inserted.actions.empty()) {
                lookup.plain = {inserted.words.data(), inserted.index.end};
            }
            lists_by_handle[handle] = lookup;
        }
        entry.end = ranges.front().second;
        entry.bytes = ListBytes(inserted);
        entry.last_used_present = stats.presents.load(std::memory_order_relaxed);
        entry.list = std::move(list);
        NoteCalleesLocked(inserted, true);
        if (handle >= SYNTHETIC_BASE) {
            entry.stamp = ++lru_clock;
            synthetic_lru.emplace(entry.stamp, handle);
            ++synthetic_count;
            synthetic_bytes += entry.bytes;
            stats.synthetic_lists.store(synthetic_count, std::memory_order_relaxed);
            stats.synthetic_list_bytes.store(synthetic_bytes, std::memory_order_relaxed);
            while (synthetic_lru.size() > MAX_SYNTHETIC_LISTS) {
                const auto oldest = synthetic_lru.begin();
                const auto victim = lists.find(oldest->second);
                if (victim != lists.end()) {
                    EraseListLocked(victim, removed);
                    ++stats.synthetic_evictions;
                } else {
                    synthetic_lru.erase(oldest);
                }
            }
        }
        EvictSyntheticOverCapLocked(removed);
    }
    if (removed.empty()) {
        return;
    }
    for (const auto& list_ptr : removed) {
        if (list_ptr) {
            ReleaseRefs(list_ptr->refs);
        }
    }
    RunRetire();
}


Submission::~Submission() {
    if (auto pool = word_pool.lock()) {
        for (auto& words : lists) {
            pool->TryPut(words);
        }
    }
}

namespace {

bool ReadGuestFast(GuestMemory& memory, u64 va, void* dst, size_t size) {
    if (size <= 0x1000 && (va & 0xFFF) + size <= 0x1000) {
        if (const u8* host = memory.Pointer(va)) {
            std::memcpy(dst, host, size);
            return true;
        }
    }
    return memory.Read(va, dst, size);
}

}

void Recorder::Impl::ResolveDeferred(u64* record) {
    auto* header = reinterpret_cast<RecordHeader*>(record);
    const Op op = static_cast<Op>(header->op);
    switch (op) {
    case Op::BindUniformBuffers:
    case Op::BindStorageBuffers: {
        auto* payload = const_cast<BindBuffersPayload*>(RecordPayload<BindBuffersPayload>(header));
        auto* ranges = const_cast<BufferRange*>(TrailingArray<BufferRange>(payload));
        if (!ReadGuestFast(memory, payload->src, ranges, sizeof(BufferRange) * payload->count)) {
            ++stats.deferred_read_failed;
        } else if (op == Op::BindUniformBuffers) {
            for (u32 i = 0; i < payload->count; ++i) {
                ranges[i].size = (ranges[i].size + 0xFF) & ~u64{0xFF};
            }
        }
        break;
    }
    case Op::BindTextures:
    case Op::BindSeparateTextures:
    case Op::BindSeparateSamplers:
    case Op::BindImages: {
        auto* payload = const_cast<BindHandlesPayload*>(RecordPayload<BindHandlesPayload>(header));
        auto* handles = const_cast<u64*>(TrailingArray<u64>(payload));
        if (!ReadGuestFast(memory, payload->src, handles, sizeof(u64) * payload->count)) {
            ++stats.deferred_read_failed;
            break;
        }
        for (u32 i = 0; i < payload->count; ++i) {
            handles[i] = RebaseHandle(op, handles[i], payload->tex_base, payload->samp_base);
        }
        break;
    }
    default:
        break;
    }
    if (IsDeferrableOp(op)) {
        header->flags &= static_cast<u16>(~RECORD_FLAG_DEFERRED);
    }
}

bool Recorder::Impl::ExpandLocked(u64 handle, std::vector<u64>& out, std::vector<Action>& actions,
                                  std::vector<u64>& refs, u32 depth, u64 presents,
                                  UniformBindingCollector* uniforms) {
    const ListLookup lookup = FindListLocked(handle, presents);
    const List* const list = lookup.list;
    if (uniforms && list) {
        for (size_t offset : list->index.uniforms) {
            uniforms->Add(reinterpret_cast<const RecordHeader*>(&list->words[offset]));
        }
    }
    if (depth && !lookup.plain.empty() && batch_command_copies.load(std::memory_order_relaxed)) {
        out.insert(out.end(), lookup.plain.begin(), lookup.plain.end());
        return true;
    }
    if (list == nullptr) {
        return false;
    }
    if (!list->refs.empty()) {
        refs.insert(refs.end(), list->refs.begin(), list->refs.end());
    }
    const std::vector<u64>& words = list->words;
    if (depth == 0) {
        const size_t required = list->index.expand.empty()
                                    ? words.size()
                                    : (std::max)(words.size(), last_expanded_words);
        size_t reserve = required;
        if (recorded_word_pool && RecordedWordPool::Fits(required)) {
            const bool nested = !list->index.expand.empty();
            const size_t limit = nested ? required * 2 : required + required / 2;
            out = recorded_word_pool->TryTake(required, limit);
            if (nested && out.capacity() == 0 && RecordedWordPool::Fits(required + required / 8)) {
                reserve += required / 8;
            }
        }
        out.reserve(reserve);
    }
    size_t action_index = 0;
    const auto copy = [&](size_t begin, size_t end) {
        if (end > begin) {
            out.insert(out.end(), words.data() + begin, words.data() + end);
        }
    };
    const auto expand_record = [&](size_t offset) {
        const auto* header = reinterpret_cast<const RecordHeader*>(&words[offset]);
        const size_t next = offset + header->size / 8;
        while (action_index < list->actions.size() && list->actions[action_index].word <= offset) {
            actions.push_back(list->actions[action_index++]);
        }
        const Op op = RecordOp(header);
        if (op == Op::CallList) {
            const u64 callee = RecordPayload<CallListPayload>(header)->handle;
            if (depth + 1 > MAX_CALL_DEPTH) {
                ++stats.call_depth_exceeded;
            } else if (!ExpandLocked(callee, out, actions, refs, depth + 1, presents, uniforms)) {
                NVN_WARN_LIMITED(stats.unknown_call_handle,
                                 "[nvn] CallList of unknown command handle {:#x}", callee);
            }
        } else {
            const size_t start = out.size();
            copy(offset, next);
            if ((header->flags & RECORD_FLAG_DEFERRED) && IsDeferrableOp(op)) {
                ResolveDeferred(&out[start]);
                if (uniforms && op == Op::BindUniformBuffers) {
                    uniforms->Add(reinterpret_cast<const RecordHeader*>(&out[start]));
                }
            }
        }
        return next;
    };
    if (batch_command_copies.load(std::memory_order_relaxed)) {
        size_t begin = 0;
        for (size_t offset : list->index.expand) {
            copy(begin, offset);
            begin = expand_record(offset);
        }
        copy(begin, list->index.end);
    } else {
        for (size_t offset = 0; offset < list->index.end;) {
            offset = expand_record(offset);
        }
    }
    if (action_index != list->actions.size()) {
        actions.insert(actions.end(), list->actions.begin() + action_index, list->actions.end());
    }
    return true;
}

u64 Recorder::Impl::FinishSubmitLocked(QueueObject& queue, Submission&& submission,
                                       std::vector<Action>&& actions, std::vector<u64>&& refs) {
    std::sort(refs.begin(), refs.end());
    refs.erase(std::unique(refs.begin(), refs.end()), refs.end());
    for (const u64 serial : refs) {
        if (SerialKind(serial) == ObjectKind::Program) {
            if (ProgramObject* program = programs.Get(serial)) {
                EnsureProgramLocked(*program, true);
            }
        }
    }
    submission.retained_serials = std::move(refs);
    submission.texture_pool_snapshot = texture_table.Snapshot();
    submission.sampler_pool_snapshot = sampler_table.Snapshot();
    const u64 seq = ++next_seq;
    submission.seq = seq;
    submission.queue = queue.index;

    Pending completion{seq, {}};
    if (actions.empty() && submission.lists.size() == 1 &&
        IsEndOnlyList(submission.lists.front())) {
        completion.finish_marker = true;
        completion.finish_predecessor = queue.last_seq.load();
    }
    for (const Action& action : actions) {
        if (action.kind == Action::Kind::FenceSync) {
            if (SyncObject* sync = syncs.Get(action.a)) {
                sync->fence_seq.store(seq);
            }
        } else if (action.kind == Action::Kind::SignalEvent) {
            completion.actions.push_back(action);
        }
    }
    {
        std::lock_guard lock{completion_mutex};
        pending.push_back(std::move(completion));
    }
    queue.last_seq.store(seq);
    ++stats.submissions;
    stats.lists_submitted += submission.lists.size();
    sink.Submit(std::move(submission));
    return seq;
}

void Recorder::Impl::CaptureUniformsLocked(Submission& submission) {
    const auto start = std::chrono::steady_clock::now();
    const u64 completed = completed_seq.load(std::memory_order_acquire);
    submission.uniform_snapshot = CaptureUniformSnapshot(
        snapshot_pools, snapshot_cpu, SharedUniformSnapshot(), memory,
        completed, snapshot_scratch, snapshot_totals);
    const auto now = std::chrono::steady_clock::now();
    snapshot_ns += static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count());
    ++snapshot_submissions;
    if (now - snapshot_log_time >= std::chrono::seconds{1}) {
        if (snapshot_log_time != std::chrono::steady_clock::time_point{}) {
            LOG_DEBUG(Render_Vulkan,
                      "[nvn] uniform snapshot: {} submissions, {} bindings ({} left live: not "
                      "CPU-written lately, {} left live: GPU-written pages), {} ranges, {} KiB "
                      "copied, {:.3f} ms on the submit threads in the last second ({} GPU-written "
                      "runs known)",
                      snapshot_submissions, snapshot_totals.bindings, snapshot_totals.not_cpu,
                      snapshot_totals.gpu_written, snapshot_totals.ranges,
                      snapshot_totals.bytes / 1024, static_cast<double>(snapshot_ns) / 1e6,
                      SharedUniformSnapshot().Runs());
        }
        snapshot_log_time = now;
        snapshot_totals = {};
        snapshot_submissions = 0;
        snapshot_ns = 0;
    }
}

u64 Recorder::Impl::SubmitInternal(QueueObject& queue, std::vector<u64>&& list_words,
                                   std::vector<Action>&& actions, std::vector<u64>&& refs) {
    std::lock_guard lock{sink_mutex};
    FlushDestroysLocked();
    Submission submission{};
    submission.lists.push_back(std::move(list_words));
    return FinishSubmitLocked(queue, std::move(submission), std::move(actions), std::move(refs));
}

void Recorder::Impl::ApplyAction(const Action& action) {
    ++stats.completion_actions;
    switch (action.kind) {
    case Action::Kind::SignalEvent: {
        u32 value = action.d;
        std::lock_guard event_lock{event_mutex};
        if (action.c == 1) {
            u32 current = 0;
            if (GuestRead(action.a, &current, sizeof(current))) {
                value += current;
            }
        }
        GuestWrite(action.a, &value, sizeof(value));
        break;
    }
    case Action::Kind::FenceSync:
        break;
    }
}

void Recorder::Impl::OnComplete(u64 seq) {
    bool notify_queue_finish = false;
    {
        std::lock_guard lock{completion_mutex};
        while (!pending.empty() && pending.front().seq <= seq) {
            for (const Action& action : pending.front().actions) {
                ApplyAction(action);
            }
            pending.pop_front();
        }
        if (seq > completed_seq.load()) {
            completed_seq.store(seq);
        }
        notify_queue_finish = native_queue_finish_waiters != 0;
    }
    completion_cv.notify_all();
    if (notify_queue_finish) {
        queue_finish_cv.notify_all();
    }
    RunRetire();
    std::function<void(u64)> observer;
    {
        std::lock_guard lock{observer_mutex};
        observer = completion_observer;
    }
    if (observer) {
        observer(seq);
    }
}

void Recorder::Impl::OnQueueFinish(u64 seq) {
    bool notify_queue_finish;
    {
        std::lock_guard lock{completion_mutex};
        const auto it = std::ranges::lower_bound(pending, seq, {}, &Pending::seq);
        if (it == pending.end() || it->seq != seq || !it->finish_marker || it->finish_ready ||
            completed_seq.load() < it->finish_predecessor) {
            return;
        }
        it->finish_ready = true;
        notify_queue_finish = native_queue_finish_waiters != 0;
    }
    if (notify_queue_finish) {
        queue_finish_cv.notify_all();
    }
    std::function<void(u64)> observer;
    {
        std::lock_guard lock{observer_mutex};
        observer = queue_finish_observer;
    }
    if (observer) {
        observer(seq);
    }
}

bool Recorder::Impl::QueueFinishReadyLocked(u64 seq) const {
    if (completed_seq.load() >= seq) {
        return true;
    }
    const auto it = std::ranges::lower_bound(pending, seq, {}, &Pending::seq);
    return it != pending.end() && it->seq == seq && it->finish_ready;
}


Recorder::Recorder(GuestMemory& memory, Sink& sink) : impl{std::make_unique<Impl>(memory, sink)} {
    SharedUniformSnapshot().Reset(UniformSnapshotMode::Off);
    sink.SetGuestMemory(&memory);
    Impl* state = impl.get();
    sink.SetCompletionCallback([state](u64 seq) { state->OnComplete(seq); });
    sink.SetQueueFinishCallback([state](u64 seq) { state->OnQueueFinish(seq); });
}

void Recorder::SetCompletionObserver(std::function<void(u64)> observer) {
    std::lock_guard lock{impl->observer_mutex};
    impl->completion_observer = std::move(observer);
}

void Recorder::SetQueueFinishObserver(std::function<void(u64)> observer) {
    std::lock_guard lock{impl->observer_mutex};
    impl->queue_finish_observer = std::move(observer);
}

Recorder::~Recorder() {
    impl->sink.SetCompletionCallback({});
    impl->sink.SetQueueFinishCallback({});
    FlushDestroys();
}

void Recorder::SetDeviceModes(u32 window_origin, u32 depth_mode) {
    impl->sink.SetDeviceModes(window_origin, depth_mode);
}

void Recorder::SetCommandListBatching(bool enabled) {
    impl->batch_command_copies.store(enabled, std::memory_order_relaxed);
}

void Recorder::SetUniformSnapshot(UniformSnapshotMode mode) {
    impl->uniform_snapshot.store(mode, std::memory_order_relaxed);
    SharedUniformSnapshot().Reset(mode);
}

bool Recorder::UniformSnapshotEnabled() const {
    return impl->uniform_snapshot.load(std::memory_order_relaxed) != UniformSnapshotMode::Off;
}

RecorderStats Recorder::Stats() const {
    const AtomicStats& s = impl->stats;
    return RecorderStats{
        s.tag_mismatch.load(),       s.stale_serial.load(),         s.bad_guest_read.load(),
        s.bad_guest_write.load(),    s.bad_argument.load(),         s.callbacks_skipped.load(),
        s.synthetic_segments.load(), s.unknown_call_handle.load(),  s.call_depth_exceeded.load(),
        s.deferred_read_failed.load(), s.program_code_unavailable.load(), s.stage_fallback.load(),
        s.reinitialized_objects.load(), s.submissions.load(),       s.presents.load(),
        s.lists_submitted.load(),    s.records_recorded.load(),     s.records_dropped.load(),
        s.completion_actions.load(), s.retired_objects.load(), s.synthetic_evictions.load(),
        s.finalized_pool_lists.load(), s.synthetic_lists.load(), s.synthetic_list_bytes.load(),
        s.synthetic_cap_evictions.load(),
    };
}

void Recorder::SetSyntheticListCap(u64 bytes, u64 idle_presents) {
    std::vector<std::shared_ptr<const List>> removed;
    {
        std::lock_guard lock{impl->lists_mutex};
        impl->synthetic_cap_bytes = bytes;
        impl->synthetic_idle_presents = idle_presents;
        impl->EvictSyntheticOverCapLocked(removed);
    }
    for (const auto& list : removed) {
        if (list) {
            impl->ReleaseRefs(list->refs);
        }
    }
    impl->RunRetire();
}

void Recorder::Impl::PruneReinitializedLocked() {
    std::erase_if(reinitialized_textures, [this](u64 serial) {
        const TextureObject* texture = textures.Get(serial);
        return texture == nullptr || texture->finalized;
    });
    std::sort(reinitialized_textures.begin(), reinitialized_textures.end());
    reinitialized_textures.erase(
        std::unique(reinitialized_textures.begin(), reinitialized_textures.end()),
        reinitialized_textures.end());
    reinitialized_prune_at = (std::max<size_t>)(4096, reinitialized_textures.size() * 2);
}

TextureHolderCounts Recorder::PublishTextureHolders() {
    Impl& s = *impl;
    std::vector<std::pair<bool, std::shared_ptr<const List>>> lists;
    {
        std::lock_guard lock{s.lists_mutex};
        lists.reserve(s.lists.size());
        for (const auto& [handle, entry] : s.lists) {
            if (entry.list) {
                lists.emplace_back(handle >= SYNTHETIC_BASE, entry.list);
            }
        }
    }
    std::unordered_map<u64, TextureHolder> holders;
    {
        std::lock_guard lock{s.retire_mutex};
        for (const u64 serial : s.retire_list) {
            if (SerialKind(serial) != ObjectKind::Texture) {
                continue;
            }
            const TextureObject* texture = s.textures.Get(serial);
            if (texture != nullptr && texture->desc.view_of == 0 &&
                texture->pool_refs.load(std::memory_order_acquire) == 0) {
                holders.emplace(serial, TextureHolder::Retiring);
            }
        }
        s.PruneReinitializedLocked();
        for (const u64 serial : s.reinitialized_textures) {
            holders.emplace(serial, TextureHolder::Reinitialized);
        }
    }
    std::unordered_map<u64, u8> referenced;
    for (const auto& [synthetic, list] : lists) {
        for (const u64 ref : list->refs) {
            const auto it = holders.find(ref);
            if (it != holders.end() && it->second == TextureHolder::Retiring) {
                u8& bits = referenced[ref];
                bits = static_cast<u8>(bits | (synthetic ? 2 : 1));
            }
        }
    }
    for (const auto& [serial, bits] : referenced) {
        holders[serial] = (bits & 1) != 0 ? TextureHolder::GuestList : TextureHolder::SyntheticList;
    }
    TextureHolderCounts counts;
    for (const auto& [serial, holder] : holders) {
        switch (holder) {
        case TextureHolder::Retiring:
            ++counts.retiring;
            break;
        case TextureHolder::GuestList:
            ++counts.guest_lists;
            break;
        case TextureHolder::SyntheticList:
            ++counts.synthetic_lists;
            break;
        case TextureHolder::Reinitialized:
            ++counts.reinitialized;
            break;
        case TextureHolder::Game:
            break;
        }
    }
    std::lock_guard lock{s.sink_mutex};
    TextureHolderReport report;
    report.serials.reserve(holders.size());
    for (const auto& [serial, holder] : holders) {
        report.serials.emplace_back(serial, holder);
        if (const TextureObject* texture = s.textures.Get(serial)) {
            for (const auto& view : texture->views) {
                report.serials.emplace_back(view.second, holder);
            }
        }
    }
    std::sort(report.serials.begin(), report.serials.end());
    s.FlushDestroysLocked();
    s.sink.NoteTextureHolders(std::move(report));
    return counts;
}


bool Recorder::DeviceInitialize(u64 device_va) {
    return impl->Create(impl->devices, ObjectKind::Device, device_va) != nullptr;
}

void Recorder::DeviceFinalize(u64 device_va) {
    if (const DeviceObject* device =
            impl->Lookup(impl->devices, ObjectKind::Device, device_va, __func__)) {
        impl->Release(ObjectKind::Device, device_va, device->serial);
    }
}

bool Recorder::QueueInitialize(u64 queue_va) {
    QueueObject* queue = impl->Create(impl->queues, ObjectKind::Queue, queue_va);
    if (!queue) {
        return false;
    }
    queue->index = impl->next_queue_index++;
    return true;
}

void Recorder::QueueFinalize(u64 queue_va) {
    if (const QueueObject* queue =
            impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__)) {
        impl->Release(ObjectKind::Queue, queue_va, queue->serial);
    }
}

std::optional<u32> Recorder::QueueIndex(u64 queue_va) {
    if (const QueueObject* queue =
            impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__)) {
        return queue->index;
    }
    return std::nullopt;
}

u64 Recorder::QueueSubmitCommands(u64 queue_va, std::span<const u64> handles) {
    QueueObject* queue = impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__);
    if (!queue) {
        return 0;
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->FlushDestroysLocked();
    Submission submission{};
    std::vector<Action> actions;
    std::vector<u64> refs;
    actions.reserve(64);
    refs.reserve(256);
    std::optional<UniformBindingCollector> uniforms;
    if (UniformSnapshotEnabled() && !impl->snapshot_pools.empty()) {
        uniforms.emplace(impl->snapshot_scratch, impl->snapshot_totals);
    }
    {
        std::lock_guard lists_lock{impl->lists_mutex};
        const u64 presents = impl->stats.presents.load(std::memory_order_relaxed);
        for (const u64 handle : handles) {
            std::vector<u64> words;
            if (!impl->ExpandLocked(handle, words, actions, refs, 0, presents,
                                     uniforms ? &*uniforms : nullptr)) {
                NVN_WARN_LIMITED(impl->stats.unknown_call_handle,
                                 "[nvn] QueueSubmitCommands of unknown command handle {:#x}",
                                 handle);
                continue;
            }
            if (++impl->expand_submit_count % 64 == 0) {
                impl->last_expanded_words =
                    (std::max<size_t>)(4096, impl->last_expanded_words * 15 / 16);
            }
            impl->last_expanded_words = (std::min<size_t>)(
                (std::max)(words.size() + 1, impl->last_expanded_words), size_t{4} << 20);
            words.push_back(u64{8} << 32);
            if (RecordedWordPool::Fits(words.capacity())) {
                submission.word_pool = impl->recorded_word_pool;
            }
            submission.lists.push_back(std::move(words));
        }
    }
    if (submission.lists.empty()) {
        return queue->last_seq.load();
    }
    if (uniforms) {
        impl->CaptureUniformsLocked(submission);
    }
    return impl->FinishSubmitLocked(*queue, std::move(submission), std::move(actions),
                                    std::move(refs));
}

u64 Recorder::QueueSubmitCommands(u64 queue_va, s32 count, u64 handles_va) {
    if (count < 0 || count > 4096) {
        NVN_BAD_ARGUMENT(impl->stats, "{} submitted lists (limit 4096)", count);
        return 0;
    }
    std::vector<u64> handles(static_cast<size_t>(count));
    if (count > 0 && !impl->GuestRead(handles_va, handles.data(), handles.size() * sizeof(u64))) {
        return 0;
    }
    return QueueSubmitCommands(queue_va, handles);
}

u64 Recorder::QueueFenceSync(u64 queue_va, u64 sync_va, u32 condition, u32 flags) {
    QueueObject* queue = impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__);
    const SyncObject* sync = impl->Lookup(impl->syncs, ObjectKind::Sync, sync_va, __func__);
    if (!queue || !sync) {
        return 0;
    }
    std::vector<u64> words(3 + 1, 0);
    auto* header = reinterpret_cast<RecordHeader*>(words.data());
    *header = RecordHeader{static_cast<u16>(Op::FenceSync), 0, 8 + sizeof(FenceSyncPayload)};
    *reinterpret_cast<FenceSyncPayload*>(words.data() + 1) =
        FenceSyncPayload{sync->serial, condition, flags};
    words[3] = u64{8} << 32;
    Action action;
    action.kind = Action::Kind::FenceSync;
    action.a = sync->serial;
    return impl->SubmitInternal(*queue, std::move(words), {action}, {sync->serial});
}

u64 Recorder::QueueWaitSync(u64 queue_va, u64 sync_va) {
    QueueObject* queue = impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__);
    const SyncObject* sync = impl->Lookup(impl->syncs, ObjectKind::Sync, sync_va, __func__);
    if (!queue || !sync) {
        return 0;
    }
    std::vector<u64> words(2 + 1, 0);
    auto* header = reinterpret_cast<RecordHeader*>(words.data());
    *header = RecordHeader{static_cast<u16>(Op::WaitSync), 0, 8 + sizeof(WaitSyncPayload)};
    *reinterpret_cast<WaitSyncPayload*>(words.data() + 1) = WaitSyncPayload{sync->serial};
    words[2] = u64{8} << 32;
    return impl->SubmitInternal(*queue, std::move(words), {}, {sync->serial});
}

u64 Recorder::QueueLastSeq(u64 queue_va) {
    if (const QueueObject* queue =
            impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__)) {
        return queue->last_seq.load();
    }
    return 0;
}

bool Recorder::QueueFinish(u64 queue_va, std::chrono::nanoseconds timeout) {
    const QueueObject* queue = impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__);
    if (!queue) {
        return false;
    }
    const u64 seq = queue->last_seq.load();
    if (!RequestQueueFinish(seq)) {
        return WaitForSeq(seq, timeout);
    }
    std::unique_lock lock{impl->completion_mutex};
    const auto ready = [&] { return impl->QueueFinishReadyLocked(seq); };
    if (ready()) {
        return true;
    }
    ++impl->native_queue_finish_waiters;
    SCOPE_EXIT { --impl->native_queue_finish_waiters; };
    if (timeout.count() < 0 || timeout >= std::chrono::hours{24 * 365}) {
        impl->queue_finish_cv.wait(lock, ready);
        return true;
    }
    return impl->queue_finish_cv.wait_for(lock, timeout, ready);
}

bool Recorder::RequestQueueFinish(u64 seq) {
    if (impl->completed_seq.load() >= seq) {
        return false;
    }
    u64 predecessor{};
    {
        std::lock_guard lock{impl->completion_mutex};
        const auto it = std::ranges::lower_bound(impl->pending, seq, {}, &Impl::Pending::seq);
        if (it == impl->pending.end() || it->seq != seq || !it->finish_marker) {
            return false;
        }
        if (it->finish_ready) {
            return true;
        }
        predecessor = it->finish_predecessor;
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->sink.RequestQueueFinish(seq, predecessor);
    return true;
}

bool Recorder::QueueFinishReady(u64 seq) {
    if (impl->completed_seq.load() >= seq) {
        return true;
    }
    std::lock_guard lock{impl->completion_mutex};
    return impl->QueueFinishReadyLocked(seq);
}

u64 Recorder::QueuePresentTexture(u64 queue_va, u64 window_va, u32 slot) {
    QueueObject* queue = impl->Lookup(impl->queues, ObjectKind::Queue, queue_va, __func__);
    WindowObject* window = impl->Lookup(impl->windows, ObjectKind::Window, window_va, __func__);
    if (!queue || !window || slot >= window->count) {
        NVN_BAD_ARGUMENT(impl->stats,
                         "queue {:#x} ({}), window {:#x} ({}), slot {} of {}", queue_va,
                         queue != nullptr ? "found" : "unknown", window_va,
                         window != nullptr ? "found" : "unknown", slot,
                         window != nullptr ? window->count : 0u);
        return 0;
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->FlushDestroysLocked();
    const u64 seq = ++impl->next_seq;
    {
        std::lock_guard completion_lock{impl->completion_mutex};
        impl->pending.push_back(Impl::Pending{seq, {}});
    }
    queue->last_seq.store(seq);
    window->slot_seq[slot].store(seq);
    ++impl->stats.presents;
    if (impl->uniform_snapshot.load(std::memory_order_relaxed) != UniformSnapshotMode::Off) {
        RearmUniformSnapshotPools(impl->snapshot_pools, impl->snapshot_cpu, impl->memory,
                                  impl->snapshot_scratch.runs, impl->snapshot_cpu.presents + 1);
    }
    ++impl->snapshot_cpu.presents;
    impl->snapshot_cpu.last_rearm_presents = impl->snapshot_cpu.presents;
    impl->sink.Present(PresentRequest{seq, queue->index, window->textures[slot], slot,
                                      window->interval, window->crop});
    return seq;
}


u64 Recorder::LastSeq() const {
    return impl->next_seq.load();
}

u64 Recorder::CompletedSeq() const {
    return impl->completed_seq.load();
}

bool Recorder::WaitForSeq(u64 seq, std::chrono::nanoseconds timeout) {
    std::unique_lock lock{impl->completion_mutex};
    const auto done = [&] { return impl->completed_seq.load() >= seq; };
    if (done()) {
        return true;
    }
    if (timeout.count() < 0 || timeout >= std::chrono::hours{24 * 365}) {
        impl->completion_cv.wait(lock, done);
        return true;
    }
    return impl->completion_cv.wait_for(lock, timeout, done);
}

void Recorder::FlushDestroys() {
    impl->RunRetire();
    std::lock_guard lock{impl->sink_mutex};
    impl->FlushDestroysLocked();
}


bool Recorder::MemoryPoolInitialize(u64 pool_va, u64 storage_va, u64 size, u32 flags) {
    MemoryPoolObject* pool = impl->Create(impl->memory_pools, ObjectKind::MemoryPool, pool_va);
    if (!pool) {
        return false;
    }
    constexpr u32 VirtualPoolFlag = 0x200;
    if ((flags & VirtualPoolFlag) != 0 && storage_va == 0) {
        const u64 span = (size + VIRTUAL_POOL_ALIGNMENT - 1) / VIRTUAL_POOL_ALIGNMENT *
                         VIRTUAL_POOL_ALIGNMENT;
        storage_va = impl->virtual_pool_cursor.fetch_add(span ? span : VIRTUAL_POOL_ALIGNMENT);
    }
    pool->address = storage_va;
    pool->size = size;
    pool->flags = flags;
    std::lock_guard lock{impl->sink_mutex};
    constexpr u32 CpuNoAccessFlag = 0x1;
    if ((flags & (VirtualPoolFlag | CpuNoAccessFlag)) == 0 && storage_va != 0 && size != 0) {
        impl->snapshot_pools[storage_va] = UniformSnapshotPool{storage_va + size};
    }
    impl->FlushDestroysLocked();
    impl->sink.CreatePool(PoolDesc{pool->serial, storage_va, size, flags, 0});
    return true;
}

bool Recorder::MemoryPoolMapVirtual(u64 pool_va, std::span<const VirtualMapRequest> requests) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, pool_va, __func__);
    if (!pool || (pool->flags & 0x200) == 0) {
        NVN_BAD_ARGUMENT(impl->stats, "pool {:#x} is {}", pool_va,
                         pool != nullptr ? "not a virtual pool" : "not a pool");
        return false;
    }
    std::vector<VirtualMapping> mappings;
    mappings.reserve(requests.size());
    for (const VirtualMapRequest& request : requests) {
        u64 physical_serial = 0;
        if (request.physical_pool_va != 0) {
            const MemoryPoolObject* physical = impl->Lookup(
                impl->memory_pools, ObjectKind::MemoryPool, request.physical_pool_va, __func__);
            if (!physical || request.physical_offset > physical->size ||
                request.size > physical->size - request.physical_offset) {
                NVN_BAD_ARGUMENT(impl->stats,
                                 "physical pool {:#x} offset {:#x} size {:#x} ({})",
                                 request.physical_pool_va, request.physical_offset, request.size,
                                 physical != nullptr ? "outside the pool" : "not a pool");
                return false;
            }
            physical_serial = physical->serial;
        }
        if (request.virtual_offset > pool->size || request.size > pool->size - request.virtual_offset) {
            NVN_BAD_ARGUMENT(impl->stats, "virtual range {:#x}+{:#x} outside the {:#x}-byte pool",
                             request.virtual_offset, request.size, pool->size);
            return false;
        }
        mappings.push_back({request.virtual_offset, physical_serial, request.physical_offset,
                            request.size});
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->FlushDestroysLocked();
    impl->sink.MapVirtual(pool->serial, std::move(mappings));
    return true;
}

void Recorder::NotifyCpuWrite(u64 address, u64 size) {
    if (size == 0) {
        return;
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->sink.NotifyCpuWrite(address, size);
}

void Recorder::NotifyHostWrite(u64 address, u64 size) {
    if (size == 0) {
        return;
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->sink.NotifyHostWrite(address, size);
}

u64 Recorder::GpuWriteMarker() {
    std::lock_guard lock{impl->sink_mutex};
    return impl->sink.GpuWriteMarker();
}

GpuWriteState Recorder::PollGpuWrites(u64 marker, u64 address, u64 size, u64 max_seq) {
    return impl->sink.PollGpuWrites(marker, address, size, max_seq);
}

void Recorder::NotifyTextureWritten(u64 texture_va) {
    const TextureObject* texture =
        impl->Lookup(impl->textures, ObjectKind::Texture, texture_va, __func__);
    if (!texture) {
        return;
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->sink.NotifyTextureWritten(texture->serial);
}

bool Recorder::FlushTextureToGuest(u64 texture_va) {
    const TextureObject* texture =
        impl->Lookup(impl->textures, ObjectKind::Texture, texture_va, __func__);
    if (!texture) {
        return false;
    }
    const u64 serial = texture->serial;
    return impl->sink.FlushTextureToGuest(serial);
}

void Recorder::MemoryPoolFinalize(u64 pool_va) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, pool_va, __func__);
    if (!pool) {
        return;
    }
    const u64 low = pool->address;
    const u64 high = pool->address + pool->size;
    const u64 serial = pool->serial;
    {
        std::lock_guard lock{impl->sink_mutex};
        if (const auto it = impl->snapshot_pools.find(low);
            it != impl->snapshot_pools.end() && it->second.end == high) {
            if (it->second.track_id != 0) {
                impl->memory.Untrack(it->second.track_id);
            }
            impl->snapshot_pools.erase(it);
            boost::unordered::erase_if(impl->snapshot_cpu.written, [low, high](const auto& page) {
                return (page.first << 12) >= low && (page.first << 12) < high;
            });
            SharedUniformSnapshot().Forget(low, high);
        }
    }
    std::vector<std::shared_ptr<const List>> removed;
    {
        std::lock_guard lock{impl->lists_mutex};
        auto it = impl->lists.lower_bound(low);
        while (it != impl->lists.end() && it->first < high) {
            it = impl->EraseListLocked(it, removed);
        }
    }
    impl->stats.finalized_pool_lists += removed.size();
    for (const auto& list : removed) {
        if (list) {
            impl->ReleaseRefs(list->refs);
        }
    }
    const std::vector<u64> removed_textures = impl->texture_table.ClearIf([&](u64 tex_serial) {
        const TextureObject* texture = impl->textures.Get(tex_serial);
        return texture == nullptr || texture->desc.pool_serial == serial;
    });
    const bool queued = impl->ReleasePoolRefs(removed_textures);
    impl->Release(ObjectKind::MemoryPool, pool_va, serial);
    if (queued) {
        impl->RunRetire();
    }
}

std::optional<PoolInfo> Recorder::GetMemoryPool(u64 pool_va) {
    if (const MemoryPoolObject* pool =
            impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, pool_va, __func__)) {
        return PoolInfo{pool->serial, pool->address, pool->size, pool->flags};
    }
    return std::nullopt;
}

std::optional<PoolInfo> Recorder::QueryMemoryPool(u64 pool_va) {
    if (const MemoryPoolObject* pool = impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool,
                                                    pool_va, __func__, true)) {
        return PoolInfo{pool->serial, pool->address, pool->size, pool->flags};
    }
    return std::nullopt;
}


bool Recorder::TexturePoolInitialize(u64 pool_va_of_tp, u64 memory_pool_va, s64 offset, s32 count) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, memory_pool_va, __func__);
    if (!pool || count <= 0 || offset < 0) {
        NVN_BAD_ARGUMENT(impl->stats, "texture pool {:#x}: memory pool {:#x} ({}), count {}, offset {}",
                         pool_va_of_tp, memory_pool_va, pool != nullptr ? "found" : "not a pool",
                         count, offset);
        return false;
    }
    DescriptorPoolObject* object =
        impl->Create(impl->texture_pools, ObjectKind::TexturePool, pool_va_of_tp);
    if (!object) {
        return false;
    }
    object->pool_serial = pool->serial;
    object->offset = static_cast<u64>(offset);
    object->count = static_cast<u32>(count);
    object->base = impl->texture_table.Allocate(object->count);
    return true;
}

void Recorder::TexturePoolFinalize(u64 texture_pool_va) {
    if (const DescriptorPoolObject* object = impl->Lookup(
            impl->texture_pools, ObjectKind::TexturePool, texture_pool_va, __func__)) {
        const std::vector<u64> removed = impl->texture_table.Release(object->base);
        const bool queued = impl->ReleasePoolRefs(removed);
        impl->Release(ObjectKind::TexturePool, texture_pool_va, object->serial);
        if (queued) {
            impl->RunRetire();
        }
    }
}

std::optional<DescriptorPoolInfo> Recorder::GetTexturePool(u64 texture_pool_va) {
    if (const DescriptorPoolObject* object = impl->Lookup(
            impl->texture_pools, ObjectKind::TexturePool, texture_pool_va, __func__)) {
        return DescriptorPoolInfo{object->serial, object->pool_serial, object->offset,
                                  object->count, object->base};
    }
    return std::nullopt;
}

namespace {
bool PlainView(const TextureViewDesc& view) {
    return !view.set_levels && !view.set_layers && !view.set_format && !view.set_target &&
           !view.set_swizzle && !view.set_dsmode && !view.is_image;
}

void SetDescriptorSlot(Recorder::Impl& impl, DescriptorTable& table, u32 base, u32 id, u64 serial) {
    impl.AddPoolRef(serial);
    u64 previous = 0;
    if (table.Set(base, id, serial, previous)) {
        if (previous != 0 && impl.ReleasePoolRef(previous)) {
            impl.RunRetire();
        }
    } else {
        static_cast<void>(impl.ReleasePoolRef(serial));
    }
}

void WriteSamplerDescriptor(Recorder::Impl& impl, const DescriptorPoolObject& pool, u32 id,
                            const SamplerDesc* sampler) {
    using namespace Tegra::Texture;
    const MemoryPoolObject* memory = impl.memory_pools.Get(pool.pool_serial);
    constexpr u64 bytes = sizeof(TSCEntry);
    if (!memory || memory->address == 0 || pool.offset > memory->size ||
        (u64{id} + 1) * bytes > memory->size - pool.offset) {
        return;
    }

    TSCEntry entry{};
    if (sampler) {
        constexpr std::array wrap_modes{
            WrapMode::Clamp, WrapMode::Wrap, WrapMode::MirrorOnceClampOGL,
            WrapMode::MirrorOnceClampToEdge, WrapMode::MirrorOnceBorder, WrapMode::Border,
            WrapMode::Mirror, WrapMode::ClampToEdge,
        };
        const auto wrap = [&](u8 mode) {
            return mode < wrap_modes.size() ? wrap_modes[mode] : WrapMode::ClampToEdge;
        };
        const auto filter = [](u8 mode) {
            return (mode & 1) != 0 ? TextureFilter::Linear : TextureFilter::Nearest;
        };
        const auto fixed = [](f32 value, f32 min, f32 max) {
            return std::isnan(value) ? 0
                                     : static_cast<s32>(std::clamp(value, min, max) * 256.0f);
        };
        entry.wrap_u.Assign(wrap(sampler->wrap_s));
        entry.wrap_v.Assign(wrap(sampler->wrap_t));
        entry.wrap_p.Assign(wrap(sampler->wrap_r));
        entry.depth_compare_enabled.Assign(sampler->compare_mode != 0);
        entry.depth_compare_func.Assign(
            static_cast<DepthCompareFunc>(std::clamp<u32>(sampler->compare_func, 1, 8) - 1));
        const f32 aniso = sampler->max_anisotropy;
        entry.max_anisotropy.Assign(aniso >= 16 ? 4 : aniso >= 8 ? 3 : aniso >= 4 ? 2 :
                                    aniso >= 2 ? 1 : 0);
        entry.mag_filter.Assign(filter(sampler->mag_filter));
        entry.min_filter.Assign(filter(sampler->min_filter));
        entry.mipmap_filter.Assign(sampler->min_filter >= 4 ? TextureMipmapFilter::Linear :
                                   sampler->min_filter >= 2 ? TextureMipmapFilter::Nearest :
                                                              TextureMipmapFilter::None);
        entry.float_coord_normalization.Assign(1);
        entry.reduction_filter.Assign(
            static_cast<SamplerReduction>(std::min<u32>(sampler->reduction, 2)));
        entry.mip_lod_bias.Assign(static_cast<u32>(fixed(sampler->lod_bias, -16.0f, 4095.0f / 256)));
        entry.min_lod_clamp.Assign(static_cast<u32>(fixed(sampler->lod_min, 0, 4095.0f / 256)));
        entry.max_lod_clamp.Assign(static_cast<u32>(fixed(sampler->lod_max, 0, 4095.0f / 256)));
        std::memcpy(entry.border_color.data(), sampler->border_words.data(),
                    sizeof(entry.border_color));
    }
    impl.GuestWrite(memory->address + pool.offset + u64{id} * bytes, &entry, bytes);
}
}

bool Recorder::Impl::ReadView(u64 view_va, TextureViewDesc& view) {
    std::memset(&view, 0, sizeof(view));
    if (view_va == 0) {
        return true;
    }
    GuestTextureView guest{};
    if (!GuestRead(view_va, &guest, sizeof(guest))) {
        return false;
    }
    view.set_levels = (guest.set_bits & GUEST_VIEW_SET_LEVELS) ? 1 : 0;
    view.set_layers = (guest.set_bits & GUEST_VIEW_SET_LAYERS) ? 1 : 0;
    view.set_format = (guest.set_bits & GUEST_VIEW_SET_FORMAT) ? 1 : 0;
    view.set_target = (guest.set_bits & GUEST_VIEW_SET_TARGET) ? 1 : 0;
    view.set_swizzle = (guest.set_bits & GUEST_VIEW_SET_SWIZZLE) ? 1 : 0;
    view.set_dsmode = (guest.set_bits & GUEST_VIEW_SET_DSMODE) ? 1 : 0;
    view.dsmode = static_cast<u8>(guest.set_bits >> 6);
    view.target = guest.target;
    view.base_level = guest.base_level;
    view.nlevels = guest.nlevels;
    view.format = guest.format;
    view.min_layer = guest.min_layer;
    view.nlayers = guest.nlayers;
    std::memcpy(view.swizzle, guest.swizzle, sizeof(view.swizzle));
    return true;
}

namespace {
void RegisterTextureImpl(Recorder::Impl& impl, u64 texture_pool_va, s32 id, u64 texture_va,
                         u64 view_va, bool image, const char* function) {
    const DescriptorPoolObject* pool =
        impl.Lookup(impl.texture_pools, ObjectKind::TexturePool, texture_pool_va, function);
    if (!pool) {
        return;
    }
    if (id < 0 || static_cast<u32>(id) >= pool->count) {
        NVN_BAD_ARGUMENT_IN(impl.stats, function, "texture pool {:#x}: id {} of {} descriptors",
                            texture_pool_va, id, pool->count);
        return;
    }
    u64 serial = 0;
    if (texture_va != 0) {
        TextureObject* texture = impl.Lookup(impl.textures, ObjectKind::Texture, texture_va, function);
        if (!texture) {
            return;
        }
        TextureViewDesc view;
        if (!impl.ReadView(view_va, view)) {
            return;
        }
        view.is_image = image ? 1 : 0;
        serial = PlainView(view) ? texture->serial : impl.ViewSerialFor(*texture, view);
    }
    SetDescriptorSlot(impl, impl.texture_table, pool->base, static_cast<u32>(id), serial);
}
}

void Recorder::RegisterTexture(u64 texture_pool_va, s32 id, u64 texture_va, u64 view_va) {
    RegisterTextureImpl(*impl, texture_pool_va, id, texture_va, view_va, false, __func__);
}

void Recorder::RegisterImage(u64 texture_pool_va, s32 id, u64 texture_va, u64 view_va) {
    RegisterTextureImpl(*impl, texture_pool_va, id, texture_va, view_va, true, __func__);
}

bool Recorder::SamplerPoolInitialize(u64 sampler_pool_va, u64 memory_pool_va, s64 offset,
                                     s32 count) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, memory_pool_va, __func__);
    if (!pool || count <= 0 || offset < 0) {
        NVN_BAD_ARGUMENT(impl->stats, "sampler pool {:#x}: memory pool {:#x} ({}), count {}, offset {}",
                         sampler_pool_va, memory_pool_va, pool != nullptr ? "found" : "not a pool",
                         count, offset);
        return false;
    }
    DescriptorPoolObject* object =
        impl->Create(impl->sampler_pools, ObjectKind::SamplerPool, sampler_pool_va);
    if (!object) {
        return false;
    }
    object->pool_serial = pool->serial;
    object->offset = static_cast<u64>(offset);
    object->count = static_cast<u32>(count);
    object->base = impl->sampler_table.Allocate(object->count);
    return true;
}

void Recorder::SamplerPoolFinalize(u64 sampler_pool_va) {
    if (const DescriptorPoolObject* object = impl->Lookup(
            impl->sampler_pools, ObjectKind::SamplerPool, sampler_pool_va, __func__)) {
        const std::vector<u64> removed = impl->sampler_table.Release(object->base);
        const bool queued = impl->ReleasePoolRefs(removed);
        impl->Release(ObjectKind::SamplerPool, sampler_pool_va, object->serial);
        if (queued) {
            impl->RunRetire();
        }
    }
}

std::optional<DescriptorPoolInfo> Recorder::GetSamplerPool(u64 sampler_pool_va) {
    if (const DescriptorPoolObject* object = impl->Lookup(
            impl->sampler_pools, ObjectKind::SamplerPool, sampler_pool_va, __func__)) {
        return DescriptorPoolInfo{object->serial, object->pool_serial, object->offset,
                                  object->count, object->base};
    }
    return std::nullopt;
}

void Recorder::RegisterSampler(u64 sampler_pool_va, s32 id, u64 sampler_va) {
    const DescriptorPoolObject* pool = impl->Lookup(impl->sampler_pools, ObjectKind::SamplerPool,
                                                    sampler_pool_va, __func__);
    if (!pool) {
        return;
    }
    if (id < 0 || static_cast<u32>(id) >= pool->count) {
        NVN_BAD_ARGUMENT(impl->stats, "sampler pool {:#x}: id {} of {} descriptors", sampler_pool_va,
                         id, pool->count);
        return;
    }
    const SamplerObject* sampler = nullptr;
    if (sampler_va != 0) {
        sampler = impl->Lookup(impl->samplers, ObjectKind::Sampler, sampler_va, __func__);
        if (!sampler) {
            return;
        }
    }
    WriteSamplerDescriptor(*impl, *pool, id, sampler ? &sampler->desc : nullptr);
    SetDescriptorSlot(*impl, impl->sampler_table, pool->base, static_cast<u32>(id),
                      sampler ? sampler->serial : 0);
}

void Recorder::RegisterSamplerParams(u64 sampler_pool_va, s32 id, const SamplerDesc& desc) {
    const DescriptorPoolObject* pool = impl->Lookup(impl->sampler_pools, ObjectKind::SamplerPool,
                                                    sampler_pool_va, __func__);
    if (!pool) {
        return;
    }
    if (id < 0 || static_cast<u32>(id) >= pool->count) {
        NVN_BAD_ARGUMENT(impl->stats, "sampler pool {:#x}: id {} of {} descriptors", sampler_pool_va,
                         id, pool->count);
        return;
    }
    const u64 serial = impl->AnonymousSamplerSerial(desc);
    if (serial != 0) {
        WriteSamplerDescriptor(*impl, *pool, id, &desc);
    }
    SetDescriptorSlot(*impl, impl->sampler_table, pool->base, static_cast<u32>(id), serial);
}


bool Recorder::TextureInitialize(u64 texture_va, const TextureDesc& desc, u64 memory_pool_va,
                                 u64 pool_offset) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, memory_pool_va, __func__);
    if (!pool) {
        return false;
    }
    const TextureObject* previous = nullptr;
    if (GuestTag old; impl->ReadTag(texture_va, old) && old.magic == GUEST_TAG_MAGIC &&
        old.kind == static_cast<u32>(ObjectKind::Texture)) {
        previous = impl->textures.Get(old.serial);
    }
    const u64 previous_serial = previous ? previous->serial : 0;
    const auto previous_views = previous ? previous->views : decltype(previous->views){};
    TextureObject* texture = impl->Create(impl->textures, ObjectKind::Texture, texture_va);
    if (!texture) {
        return false;
    }
    texture->desc = desc;
    texture->desc.serial = texture->serial;
    texture->desc.pool_serial = pool->serial;
    texture->desc.pool_offset = pool_offset;
    texture->desc.view_of = 0;
    std::memset(&texture->desc.view, 0, sizeof(texture->desc.view));
    {
        std::lock_guard lock{impl->sink_mutex};
        impl->FlushDestroysLocked();
        impl->sink.CreateTexture(texture->desc);
    }
    if (previous) {
        const auto replace_pool_serial = [&](u64 old_serial, u64 new_serial) {
            const u32 replaced = impl->texture_table.ReplaceSerial(old_serial, new_serial);
            if (replaced != 0) {
                impl->AddPoolRef(new_serial, replaced);
                return impl->ReleasePoolRef(old_serial, replaced);
            }
            return false;
        };
        bool queued = replace_pool_serial(previous_serial, texture->serial);
        for (const auto& [view, old_view_serial] : previous_views) {
            if (replace_pool_serial(old_view_serial, impl->ViewSerialFor(*texture, view))) {
                queued = true;
            }
        }
        if (queued) {
            impl->RunRetire();
        }
    }
    return true;
}

void Recorder::TextureFinalize(u64 texture_va) {
    if (const TextureObject* texture =
            impl->Lookup(impl->textures, ObjectKind::Texture, texture_va, __func__)) {
        impl->Release(ObjectKind::Texture, texture_va, texture->serial);
    }
}

std::optional<TextureDesc> Recorder::GetTexture(u64 texture_va) {
    if (const TextureObject* texture =
            impl->Lookup(impl->textures, ObjectKind::Texture, texture_va, __func__)) {
        return texture->desc;
    }
    return std::nullopt;
}

bool Recorder::SamplerInitialize(u64 sampler_va, const SamplerDesc& desc) {
    SamplerObject* sampler = impl->Create(impl->samplers, ObjectKind::Sampler, sampler_va);
    if (!sampler) {
        return false;
    }
    sampler->desc = desc;
    sampler->desc.serial = sampler->serial;
    std::lock_guard lock{impl->sink_mutex};
    impl->FlushDestroysLocked();
    impl->sink.CreateSampler(sampler->desc);
    return true;
}

void Recorder::SamplerFinalize(u64 sampler_va) {
    if (const SamplerObject* sampler =
            impl->Lookup(impl->samplers, ObjectKind::Sampler, sampler_va, __func__)) {
        impl->Release(ObjectKind::Sampler, sampler_va, sampler->serial);
    }
}

std::optional<SamplerDesc> Recorder::GetSampler(u64 sampler_va) {
    if (const SamplerObject* sampler =
            impl->Lookup(impl->samplers, ObjectKind::Sampler, sampler_va, __func__)) {
        return sampler->desc;
    }
    return std::nullopt;
}

bool Recorder::BufferInitialize(u64 buffer_va, u64 memory_pool_va, u64 offset, u64 size) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, memory_pool_va, __func__);
    if (!pool) {
        return false;
    }
    BufferObject* buffer = impl->Create(impl->buffers, ObjectKind::Buffer, buffer_va);
    if (!buffer) {
        return false;
    }
    buffer->pool_serial = pool->serial;
    const u64 fields[2] = {offset, size};
    if (!impl->GuestWrite(buffer_va + GUEST_BUFFER_OFFSET_OFFSET, fields, sizeof(fields))) {
        impl->Release(ObjectKind::Buffer, buffer_va, buffer->serial);
        return false;
    }
    const u64 begin = pool->address + offset;
    const u64 end = begin + size;
    buffer->gpu_begin = begin;
    buffer->gpu_end = end;
    impl->AddBufferSpan(begin, end, buffer->serial);
    return true;
}

void Recorder::Impl::AddBufferSpan(u64 begin, u64 end, u64 serial) {
    if (end <= begin) {
        return;
    }
    const std::unique_lock lock{buffer_spans_mutex};
    if (end - begin > BUFFER_SPAN_LARGE_LIMIT) {
        buffer_spans_large.emplace(serial, BufferSpan{begin, end, serial});
    } else {
        const u64 first_chunk = begin >> BUFFER_SPAN_CHUNK_SHIFT;
        const u64 last_chunk = (end - 1) >> BUFFER_SPAN_CHUNK_SHIFT;
        for (u64 chunk = first_chunk; chunk <= last_chunk; ++chunk) {
            buffer_span_chunks[chunk].emplace(serial, BufferSpan{begin, end, serial});
        }
    }
}

void Recorder::Impl::RemoveBufferSpan(u64 begin, u64 end, u64 serial) {
    if (end <= begin) {
        return;
    }
    const std::unique_lock lock{buffer_spans_mutex};
    if (end - begin > BUFFER_SPAN_LARGE_LIMIT) {
        buffer_spans_large.erase(serial);
    } else {
        const u64 first_chunk = begin >> BUFFER_SPAN_CHUNK_SHIFT;
        const u64 last_chunk = (end - 1) >> BUFFER_SPAN_CHUNK_SHIFT;
        for (u64 chunk = first_chunk; chunk <= last_chunk; ++chunk) {
            const auto it = buffer_span_chunks.find(chunk);
            if (it == buffer_span_chunks.end()) {
                continue;
            }
            it->second.erase(serial);
            if (it->second.empty()) {
                buffer_span_chunks.erase(it);
            }
        }
    }
}

void Recorder::BufferFinalize(u64 buffer_va) {
    if (const BufferObject* buffer =
            impl->Lookup(impl->buffers, ObjectKind::Buffer, buffer_va, __func__)) {
        const u64 serial = buffer->serial;
        impl->RemoveBufferSpan(buffer->gpu_begin, buffer->gpu_end, serial);
        impl->Release(ObjectKind::Buffer, buffer_va, serial);
    }
}

u32 Recorder::Impl::BufferBytesFrom(u64 address) {
    const std::shared_lock lock{buffer_spans_mutex};
    u64 end = 0;
    if (const auto it = buffer_span_chunks.find(address >> BUFFER_SPAN_CHUNK_SHIFT);
        it != buffer_span_chunks.end()) {
        for (const auto& entry : it->second) {
            const BufferSpan& span = entry.second;
            if (span.begin <= address && address < span.end) {
                end = (std::max)(end, span.end);
            }
        }
    }
    for (const auto& entry : buffer_spans_large) {
        const BufferSpan& span = entry.second;
        if (span.begin <= address && address < span.end) {
            end = (std::max)(end, span.end);
        }
    }
    return static_cast<u32>((std::min<u64>)(end != 0 ? end - address : 0, 0xFFFF'FFFFu));
}

std::optional<u32> Recorder::TryMemoryPoolFlags(u64 pool_va) {
    GuestTag tag{};
    if (!pool_va || !impl->memory.TryReadNormalPage(pool_va, &tag, sizeof(tag)) ||
        tag.magic != GUEST_TAG_MAGIC || tag.kind != static_cast<u32>(ObjectKind::MemoryPool)) {
        return std::nullopt;
    }
    std::optional<u32> flags;
    impl->memory_pools.TryWithLive(tag.serial, [&](const MemoryPoolObject& pool) {
        flags = pool.flags;
        return true;
    });
    return flags;
}

std::optional<BufferInfo> Recorder::TryGetBuffer(u64 buffer_va) {
    struct BufferFields {
        GuestTag tag;
        u64 reserved;
        u64 offset;
        u64 size;
    } fields{};
    static_assert(offsetof(BufferFields, offset) == GUEST_BUFFER_OFFSET_OFFSET);
    static_assert(offsetof(BufferFields, size) == GUEST_BUFFER_SIZE_OFFSET);
    if (!buffer_va || !impl->memory.TryReadNormalPage(buffer_va, &fields, sizeof(fields)) ||
        fields.tag.magic != GUEST_TAG_MAGIC ||
        fields.tag.kind != static_cast<u32>(ObjectKind::Buffer)) {
        return std::nullopt;
    }
    std::optional<BufferInfo> result;
    impl->buffers.TryWithLive(fields.tag.serial, [&](const BufferObject& buffer) {
        return impl->memory_pools.TryWithLive(buffer.pool_serial, [&](const MemoryPoolObject& pool) {
            result = BufferInfo{buffer.serial, pool.serial, pool.address + fields.offset,
                                fields.offset, fields.size, pool.flags};
            return true;
        });
    });
    return result;
}

std::optional<BufferInfo> Recorder::GetBuffer(u64 buffer_va) {
    const BufferObject* buffer =
        impl->Lookup(impl->buffers, ObjectKind::Buffer, buffer_va, __func__);
    if (!buffer) {
        return std::nullopt;
    }
    u64 fields[2]{};
    if (!impl->GuestRead(buffer_va + GUEST_BUFFER_OFFSET_OFFSET, fields, sizeof(fields))) {
        return std::nullopt;
    }
    const MemoryPoolObject* pool = impl->memory_pools.Get(buffer->pool_serial);
    if (!pool) {
        ++impl->stats.stale_serial;
        return std::nullopt;
    }
    return BufferInfo{buffer->serial, buffer->pool_serial, pool->address + fields[0], fields[0],
                      fields[1], pool->flags};
}


namespace {

struct ControlSection {
    std::vector<u8> bytes;
    u32 code_size = 0;
    s32 stage = -1;
};

bool ReadControlSection(Recorder::Impl& impl, u64 va, ControlSection& out) {
    u8 header[0x58]{};
    if (!impl.GuestRead(va, header, sizeof(header))) {
        return false;
    }
    u32 magic = 0;
    u32 version = 0;
    std::memcpy(&magic, header, 4);
    std::memcpy(&version, header + 4, 4);
    if (magic == NVN2_CONTROL_MAGIC && version == NVN2_CONTROL_VERSION) {
        std::memcpy(&out.code_size, header + 0x44, 4);
        u16 stage = 0;
        std::memcpy(&stage, header + 0x56, 2);
        out.stage = stage < PROGRAM_STAGES ? stage : -1;
        out.bytes.resize(0x100);
        if (!impl.memory.Read(va, out.bytes.data(), out.bytes.size())) {
            out.bytes.assign(header, header + sizeof(header));
        }
        return true;
    }
    u32 own = 0;
    std::memcpy(&own, header + 0x20, 4);
    const u32 length = own >= 0x760 && own < 0x880 ? own : 0x880;
    out.bytes.resize(length);
    if (!impl.GuestRead(va, out.bytes.data(), out.bytes.size())) {
        return false;
    }
    std::memcpy(&out.code_size, out.bytes.data() + 0x704, 4);
    return true;
}

}

bool Recorder::ProgramInitialize(u64 program_va) {
    return impl->Create(impl->programs, ObjectKind::Program, program_va) != nullptr;
}

void Recorder::ProgramFinalize(u64 program_va) {
    if (const ProgramObject* program =
            impl->Lookup(impl->programs, ObjectKind::Program, program_va, __func__)) {
        impl->Release(ObjectKind::Program, program_va, program->serial);
    }
}

bool Recorder::ProgramSetShaders(u64 program_va, std::span<const ShaderStageInput> stages) {
    if (stages.size() > PROGRAM_STAGES) {
        NVN_BAD_ARGUMENT(impl->stats, "{} shader stages (limit {})", stages.size(), PROGRAM_STAGES);
        return false;
    }
    ProgramObject* old = impl->Lookup(impl->programs, ObjectKind::Program, program_va, __func__);
    if (!old) {
        return false;
    }
    std::array<ControlSection, PROGRAM_STAGES> controls;
    std::array<s32, PROGRAM_STAGES> assigned{};
    bool use_hints = true;
    u32 seen = 0;
    for (size_t i = 0; i < stages.size(); ++i) {
        if (!ReadControlSection(*impl, stages[i].control_address, controls[i])) {
            return false;
        }
        s32 stage = stages[i].stage >= 0 ? stages[i].stage : controls[i].stage;
        if (stage < 0 || stage >= static_cast<s32>(PROGRAM_STAGES) || (seen & (1U << stage))) {
            use_hints = false;
        } else {
            seen |= 1U << stage;
        }
        assigned[i] = stage;
    }
    if (!use_hints) {
        ++impl->stats.stage_fallback;
        for (size_t i = 0; i < stages.size(); ++i) {
            assigned[i] = static_cast<s32>(i);
        }
    }
    ProgramObject* program =
        impl->Create(impl->programs, ObjectKind::Program, program_va, false);
    if (!program) {
        return false;
    }
    program->desc.serial = program->serial;
    for (size_t i = 0; i < stages.size(); ++i) {
        const u32 stage = static_cast<u32>(assigned[i]);
        program->desc.stage_mask |= 1U << stage;
        program->desc.control[stage] = std::move(controls[i].bytes);
        const u32 code_size = controls[i].code_size;
        if (Core::SaveState::Enabled()) {
            program->control_address[stage] = stages[i].control_address;
        }
        if (stages[i].data_address != 0 && code_size != 0 && code_size < (1U << 24)) {
            program->code_address[stage] = stages[i].data_address;
            program->code_size[stage] = code_size;
            program->pending_mask |= 1U << stage;
        }
    }
    impl->MarkFinalized(old->serial);
    std::lock_guard lock{impl->sink_mutex};
    impl->EnsureProgramLocked(*program, false);
    return true;
}

bool Recorder::ProgramSetShaders(u64 program_va, s32 count, u64 shader_data_va) {
    if (count < 0 || count > static_cast<s32>(PROGRAM_STAGES)) {
        NVN_BAD_ARGUMENT(impl->stats, "{} shaders (limit {})", count, PROGRAM_STAGES);
        return false;
    }
    std::array<GuestShaderData, PROGRAM_STAGES> data{};
    if (count > 0 && !impl->GuestRead(shader_data_va, data.data(), sizeof(GuestShaderData) * count)) {
        return false;
    }
    std::array<ShaderStageInput, PROGRAM_STAGES> inputs{};
    for (s32 i = 0; i < count; ++i) {
        inputs[i] = ShaderStageInput{data[i].data, data[i].control, -1};
    }
    return ProgramSetShaders(program_va, std::span<const ShaderStageInput>{inputs.data(),
                                                                          static_cast<size_t>(count)});
}


bool Recorder::SyncInitialize(u64 sync_va) {
    return impl->Create(impl->syncs, ObjectKind::Sync, sync_va) != nullptr;
}

void Recorder::SyncFinalize(u64 sync_va) {
    if (const SyncObject* sync = impl->Lookup(impl->syncs, ObjectKind::Sync, sync_va, __func__)) {
        impl->Release(ObjectKind::Sync, sync_va, sync->serial);
    }
}

bool Recorder::SyncSetSignaled(u64 sync_va) {
    SyncObject* sync = nullptr;
    GuestTag tag{};
    if (sync_va != 0 && impl->memory.Read(sync_va, &tag, sizeof(tag)) &&
        tag.magic == GUEST_TAG_MAGIC && tag.kind == static_cast<u32>(ObjectKind::Sync)) {
        sync = impl->syncs.Get(tag.serial);
    }
    if (!sync) {
        sync = impl->Create(impl->syncs, ObjectKind::Sync, sync_va);
    }
    if (!sync) {
        return false;
    }
    sync->fence_seq.store(SYNC_SIGNALED_WITHOUT_FENCE);
    return true;
}

std::optional<SyncState> Recorder::GetSyncState(u64 sync_va) {
    const SyncObject* sync = impl->Lookup(impl->syncs, ObjectKind::Sync, sync_va, __func__);
    if (!sync) {
        return std::nullopt;
    }
    const u64 fence = sync->fence_seq.load();
    if (fence == SYNC_SIGNALED_WITHOUT_FENCE) {
        return SyncState{false, true, 0};
    }
    return SyncState{fence != 0, fence != 0 && impl->completed_seq.load() >= fence, fence};
}

SyncWaitResult Recorder::SyncWait(u64 sync_va, std::chrono::nanoseconds timeout) {
    const std::optional<SyncState> state = GetSyncState(sync_va);
    if (!state) {
        return SyncWaitResult::Failed;
    }
    if (state->signaled) {
        return SyncWaitResult::AlreadySignaled;
    }
    if (!state->fenced) {
        return SyncWaitResult::Failed;
    }
    return WaitForSeq(state->fence_seq, timeout) ? SyncWaitResult::ConditionSatisfied
                                                 : SyncWaitResult::TimeoutExpired;
}

bool Recorder::EventInitialize(u64 event_va, u64 memory_pool_va, s64 offset) {
    const MemoryPoolObject* pool =
        impl->Lookup(impl->memory_pools, ObjectKind::MemoryPool, memory_pool_va, __func__);
    if (!pool || offset < 0) {
        NVN_BAD_ARGUMENT(impl->stats, "event {:#x}: memory pool {:#x} ({}), offset {}", event_va,
                         memory_pool_va, pool != nullptr ? "found" : "not a pool", offset);
        return false;
    }
    EventObject* event = impl->Create(impl->events, ObjectKind::Event, event_va);
    if (!event) {
        return false;
    }
    event->address = pool->address + static_cast<u64>(offset);
    {
        std::lock_guard lock{impl->sink_mutex};
        impl->sink.NotifyEventCpu(event->address, EventCpuChange::Forget, 0);
    }
    return true;
}

void Recorder::EventFinalize(u64 event_va) {
    if (const EventObject* event = impl->Lookup(impl->events, ObjectKind::Event, event_va, __func__)) {
        impl->Release(ObjectKind::Event, event_va, event->serial);
    }
}

std::optional<u32> Recorder::EventGetValue(u64 event_va) {
    const EventObject* event = impl->Lookup(impl->events, ObjectKind::Event, event_va, __func__);
    u32 value = 0;
    if (!event || !impl->GuestRead(event->address, &value, sizeof(value))) {
        return std::nullopt;
    }
    return value;
}

void Recorder::EventSignal(u64 event_va, u32 mode, u32 value) {
    const EventObject* event = impl->Lookup(impl->events, ObjectKind::Event, event_va, __func__);
    if (!event) {
        return;
    }
    {
        std::lock_guard event_lock{impl->event_mutex};
        u32 written = value;
        if (mode == 1) {
            u32 current = 0;
            if (impl->GuestRead(event->address, &current, sizeof(current))) {
                written += current;
            }
        }
        impl->GuestWrite(event->address, &written, sizeof(written));
    }
    std::lock_guard lock{impl->sink_mutex};
    impl->sink.NotifyEventCpu(event->address,
                              mode == 1 ? EventCpuChange::Add : EventCpuChange::Write, value);
}


bool Recorder::WindowInitialize(u64 window_va, std::span<const u64> texture_vas,
                                u32 present_interval) {
    if (texture_vas.size() > 4) {
        NVN_BAD_ARGUMENT(impl->stats, "{} window textures (limit 4)", texture_vas.size());
        return false;
    }
    std::array<u64, 4> serials{};
    for (size_t i = 0; i < texture_vas.size(); ++i) {
        const TextureObject* texture =
            impl->Lookup(impl->textures, ObjectKind::Texture, texture_vas[i], __func__);
        if (!texture) {
            return false;
        }
        serials[i] = texture->serial;
    }
    WindowObject* window = impl->Create(impl->windows, ObjectKind::Window, window_va);
    if (!window) {
        return false;
    }
    window->count = static_cast<u32>(texture_vas.size());
    std::copy(serials.begin(), serials.end(), window->textures);
    window->interval = present_interval;
    return true;
}

void Recorder::WindowFinalize(u64 window_va) {
    if (const WindowObject* window =
            impl->Lookup(impl->windows, ObjectKind::Window, window_va, __func__)) {
        impl->Release(ObjectKind::Window, window_va, window->serial);
    }
}

void Recorder::WindowSetPresentInterval(u64 window_va, u32 interval) {
    if (WindowObject* window = impl->Lookup(impl->windows, ObjectKind::Window, window_va, __func__)) {
        window->interval = interval;
    }
}

void Recorder::WindowSetCrop(u64 window_va, PresentCrop crop) {
    if (WindowObject* window = impl->Lookup(impl->windows, ObjectKind::Window, window_va, __func__)) {
        std::lock_guard lock{impl->sink_mutex};
        window->crop = crop;
    }
}

u64 Recorder::WindowSlotSeq(u64 window_va, u32 slot) {
    const WindowObject* window =
        impl->Lookup(impl->windows, ObjectKind::Window, window_va, __func__);
    return window && slot < window->count ? window->slot_seq[slot].load() : 0;
}


namespace {

const Object* FindLiveObject(Recorder::Impl& impl, u64 serial) {
    switch (SerialKind(serial)) {
    case ObjectKind::Device:
        return impl.devices.Get(serial);
    case ObjectKind::Queue:
        return impl.queues.Get(serial);
    case ObjectKind::CommandBuffer:
        return impl.command_buffers.Get(serial);
    case ObjectKind::MemoryPool:
        return impl.memory_pools.Get(serial);
    case ObjectKind::TexturePool:
        return impl.texture_pools.Get(serial);
    case ObjectKind::SamplerPool:
        return impl.sampler_pools.Get(serial);
    case ObjectKind::Texture:
        return impl.textures.Get(serial);
    case ObjectKind::Sampler:
        return impl.samplers.Get(serial);
    case ObjectKind::Buffer:
        return impl.buffers.Get(serial);
    case ObjectKind::Program:
        return impl.programs.Get(serial);
    case ObjectKind::Sync:
        return impl.syncs.Get(serial);
    case ObjectKind::Event:
        return impl.events.Get(serial);
    case ObjectKind::Window:
        return impl.windows.Get(serial);
    case ObjectKind::Invalid:
        break;
    }
    return nullptr;
}

RecorderSaveState::CommandBuffer CaptureCommandBuffer(const CommandBufferObject& cb) {
    RecorderSaveState::CommandBuffer out;
    out.serial = cb.serial;
    out.bindings_va = cb.bindings_va;
    out.callback = cb.callback;
    out.callback_data = cb.callback_data;
    out.cur = cb.cur;
    out.end = cb.end;
    out.piece_start = cb.piece_start;
    out.used = cb.used;
    out.begin = cb.begin;
    out.last_record = static_cast<u64>(cb.last_record);
    out.control_size = cb.control_size;
    out.copy_row_stride = cb.copy_row_stride;
    out.copy_image_stride = cb.copy_image_stride;
    out.tex_base = cb.tex_base;
    out.samp_base = cb.samp_base;
    out.recording = cb.recording;
    out.has_calls = cb.index.has_calls ? 1 : 0;
    out.index_end = static_cast<u64>(cb.index.end);
    out.pieces.reserve(cb.pieces.size() * 2);
    for (const auto& [piece_begin, piece_end] : cb.pieces) {
        out.pieces.push_back(piece_begin);
        out.pieces.push_back(piece_end);
    }
    out.words.assign(cb.words.begin(), cb.words.end());
    out.index_expand.assign(cb.index.expand.begin(), cb.index.expand.end());
    out.index_uniforms.assign(cb.index.uniforms.begin(), cb.index.uniforms.end());
    out.refs = cb.refs;
    out.actions.reserve(cb.actions.size());
    for (const Action& action : cb.actions) {
        out.actions.push_back(RecorderSaveState::Action{action.word,
                                                        static_cast<u32>(action.kind), action.a,
                                                        action.c, action.d});
    }
    return out;
}

constexpr size_t KIND_COUNT = 14;

[[nodiscard]] size_t KindIndex(u64 serial) {
    const auto kind = static_cast<size_t>(SerialKind(serial));
    return kind < KIND_COUNT ? kind : 0;
}

u64 SlotOccupant(Recorder::Impl& impl, u64 serial) {
    const auto index = static_cast<u32>(serial);
    switch (SerialKind(serial)) {
    case ObjectKind::Device:
        return impl.devices.SlotSerial(index);
    case ObjectKind::Queue:
        return impl.queues.SlotSerial(index);
    case ObjectKind::CommandBuffer:
        return impl.command_buffers.SlotSerial(index);
    case ObjectKind::MemoryPool:
        return impl.memory_pools.SlotSerial(index);
    case ObjectKind::TexturePool:
        return impl.texture_pools.SlotSerial(index);
    case ObjectKind::SamplerPool:
        return impl.sampler_pools.SlotSerial(index);
    case ObjectKind::Texture:
        return impl.textures.SlotSerial(index);
    case ObjectKind::Sampler:
        return impl.samplers.SlotSerial(index);
    case ObjectKind::Buffer:
        return impl.buffers.SlotSerial(index);
    case ObjectKind::Program:
        return impl.programs.SlotSerial(index);
    case ObjectKind::Sync:
        return impl.syncs.SlotSerial(index);
    case ObjectKind::Event:
        return impl.events.SlotSerial(index);
    case ObjectKind::Window:
        return impl.windows.SlotSerial(index);
    case ObjectKind::Invalid:
        break;
    }
    return 0;
}

std::string KindCounts(const std::array<u64, KIND_COUNT>& counts) {
    static constexpr std::array<const char*, KIND_COUNT> names{
        "invalid", "device",  "queue",   "command buffer", "memory pool", "texture pool",
        "sampler pool", "texture", "sampler", "buffer", "program", "sync", "event", "window"};
    std::string out;
    for (size_t kind = 0; kind < KIND_COUNT; ++kind) {
        if (counts[kind] != 0) {
            out += fmt::format("{}{} {}", out.empty() ? "" : ", ", counts[kind], names[kind]);
        }
    }
    return out.empty() ? "none" : out;
}

struct RestorePlan {
    std::unordered_set<u64> saved;
    std::vector<u64> gone;
    std::unordered_map<u64, size_t> texture_records;
    std::unordered_map<u64, size_t> sampler_records;
    std::unordered_map<u64, size_t> buffer_records;
    std::unordered_map<u64, size_t> program_records;
    std::unordered_map<u64, size_t> event_records;
    std::unordered_set<u64> sync_records;
    std::unordered_set<u64> command_buffer_records;
    std::vector<u64> occupants;
    std::unordered_set<u64> window_textures;
    std::array<u64, KIND_COUNT> gone_by_kind{};
    std::array<u64, KIND_COUNT> refused_by_kind{};
    u64 finalized_since = 0;
    u64 refs_gone = 0;
    std::string first_problem;
};

void NoteProblem(RestorePlan& plan, u64 serial, std::string_view what) {
    ++plan.refused_by_kind[KindIndex(serial)];
    if (plan.first_problem.empty()) {
        plan.first_problem = fmt::format("object {:#x} (kind {}) {}", serial,
                                         static_cast<u32>(SerialKind(serial)), what);
    }
}

RestorePlan BuildRestorePlan(Recorder::Impl& im, const RecorderSaveState& saved) {
    RestorePlan plan;
    plan.saved.reserve(saved.objects.size());
    for (const RecorderSaveState::Object& object : saved.objects) {
        plan.saved.insert(object.serial);
    }
    for (size_t i = 0; i < saved.textures.size(); ++i) {
        plan.texture_records.emplace(saved.textures[i].serial, i);
    }
    for (size_t i = 0; i < saved.samplers.size(); ++i) {
        plan.sampler_records.emplace(saved.samplers[i].desc.serial, i);
    }
    for (size_t i = 0; i < saved.buffers.size(); ++i) {
        plan.buffer_records.emplace(saved.buffers[i].serial, i);
    }
    for (size_t i = 0; i < saved.programs.size(); ++i) {
        plan.program_records.emplace(saved.programs[i].serial, i);
    }
    for (size_t i = 0; i < saved.events.size(); ++i) {
        plan.event_records.emplace(saved.events[i].serial, i);
    }
    for (const RecorderSaveState::Sync& sync : saved.syncs) {
        plan.sync_records.insert(sync.serial);
    }
    for (const RecorderSaveState::CommandBuffer& cb : saved.command_buffers) {
        plan.command_buffer_records.insert(cb.serial);
    }
    im.windows.ForEachLive([&](WindowObject& window) {
        for (u32 i = 0; i < window.count && i < 4; ++i) {
            plan.window_textures.insert(window.textures[i]);
        }
    });

    std::vector<u64> views;
    std::lock_guard retire{im.retire_mutex};
    for (const RecorderSaveState::Object& object : saved.objects) {
        const u64 serial = object.serial;
        if (FindLiveObject(im, serial) != nullptr) {
            const SinkObject* state = im.StateOf(serial);
            if (state != nullptr && state->finalized && object.finalized == 0) {
                ++plan.finalized_since;
            }
            continue;
        }
        ++plan.gone_by_kind[KindIndex(serial)];
        bool ok = true;
        bool is_view = false;
        switch (SerialKind(serial)) {
        case ObjectKind::Texture: {
            const auto it = plan.texture_records.find(serial);
            if (it == plan.texture_records.end()) {
                NoteProblem(plan, serial, "is gone and the save has no creation record for it");
                ok = false;
                break;
            }
            const TextureDesc& desc = saved.textures[it->second];
            if (im.memory_pools.Get(desc.pool_serial) == nullptr) {
                NoteProblem(plan, serial, "is gone and so is its memory pool");
                ok = false;
            } else if (desc.view_of != 0) {
                is_view = true;
                if (im.textures.Get(desc.view_of) == nullptr &&
                    !plan.texture_records.contains(desc.view_of)) {
                    NoteProblem(plan, serial, "is a view whose texture is gone without a record");
                    ok = false;
                }
            }
            break;
        }
        case ObjectKind::Sampler:
            if (!plan.sampler_records.contains(serial)) {
                NoteProblem(plan, serial, "is gone and the save has no creation record for it");
                ok = false;
            }
            break;
        case ObjectKind::Buffer: {
            const auto it = plan.buffer_records.find(serial);
            if (it == plan.buffer_records.end()) {
                NoteProblem(plan, serial, "is gone and the save has no creation record for it");
                ok = false;
            } else if (im.memory_pools.Get(saved.buffers[it->second].pool_serial) == nullptr) {
                NoteProblem(plan, serial, "is gone and so is its memory pool");
                ok = false;
            }
            break;
        }
        case ObjectKind::Program: {
            const auto it = plan.program_records.find(serial);
            if (it == plan.program_records.end()) {
                NoteProblem(plan, serial, "is gone and the save has no creation record for it");
                ok = false;
                break;
            }
            const RecorderSaveState::Program& program = saved.programs[it->second];
            for (u32 stage = 0; stage < PROGRAM_STAGES; ++stage) {
                if ((program.stage_mask & (1U << stage)) != 0 &&
                    program.control_address[stage] == 0) {
                    NoteProblem(plan, serial,
                                "is a gone program without its control section addresses");
                    ok = false;
                    break;
                }
            }
            break;
        }
        case ObjectKind::Sync:
            ok = plan.sync_records.contains(serial);
            if (!ok) {
                NoteProblem(plan, serial, "is a gone sync the save has no record of");
            }
            break;
        case ObjectKind::Event:
            ok = plan.event_records.contains(serial);
            if (!ok) {
                NoteProblem(plan, serial, "is a gone event the save has no record of");
            }
            break;
        case ObjectKind::CommandBuffer:
            ok = plan.command_buffer_records.contains(serial);
            if (!ok) {
                NoteProblem(plan, serial, "is a gone command buffer the save has no record of");
            }
            break;
        default:
            NoteProblem(plan, serial, "is gone and objects of its kind can't be recreated yet");
            ok = false;
            break;
        }
        if (!ok) {
            continue;
        }
        if (const u64 occupant = SlotOccupant(im, serial); occupant != 0) {
            if (plan.saved.contains(occupant)) {
                NoteProblem(plan, serial, "is gone and another object of the save holds its slot");
                continue;
            }
            if (plan.window_textures.contains(occupant)) {
                NoteProblem(plan, serial,
                            "is gone and a window texture made after the save holds its slot");
                continue;
            }
            plan.occupants.push_back(occupant);
        }
        (is_view ? views : plan.gone).push_back(serial);
    }
    plan.gone.insert(plan.gone.end(), views.begin(), views.end());
    for (const RecorderSaveState::CommandBuffer& cb : saved.command_buffers) {
        for (const u64 ref : cb.refs) {
            if (!plan.saved.contains(ref) && FindLiveObject(im, ref) == nullptr) {
                ++plan.refs_gone;
            }
        }
    }
    return plan;
}

[[nodiscard]] u64 Sum(const std::array<u64, KIND_COUNT>& counts) {
    u64 sum = 0;
    for (const u64 count : counts) {
        sum += count;
    }
    return sum;
}

}

bool Recorder::WaitIdleForSaveState(std::chrono::nanoseconds timeout, std::string& reason) {
    using std::chrono::duration_cast;
    using std::chrono::nanoseconds;
    const auto start = std::chrono::steady_clock::now();
    const auto left = [&] {
        const auto spent = duration_cast<nanoseconds>(std::chrono::steady_clock::now() - start);
        return (std::max)(nanoseconds{std::chrono::milliseconds{1}}, timeout - spent);
    };
    FlushDestroys();
    const u64 last = LastSeq();
    if (!WaitForSeq(last, timeout)) {
        reason = fmt::format("submission {} did not complete (completed {})", last,
                             CompletedSeq());
        return false;
    }
    if (!impl->sink.WaitIdleForSaveState(left(), reason)) {
        return false;
    }
    FlushDestroys();
    if (!impl->sink.WaitIdleForSaveState(left(), reason)) {
        return false;
    }
    {
        std::lock_guard lock{impl->completion_mutex};
        if (!impl->pending.empty()) {
            reason = fmt::format("{} submissions still wait for their completion actions (first "
                                 "seq {}, completed {})",
                                 impl->pending.size(), impl->pending.front().seq,
                                 impl->completed_seq.load());
            return false;
        }
    }
    if (LastSeq() != last) {
        reason = "a submission was made while waiting (a guest thread is not paused)";
        return false;
    }
    return true;
}

RecorderSaveState Recorder::CaptureSaveState() {
    Impl& im = *impl;
    RecorderSaveState out;
    const auto add = [&out](u64 serial, bool finalized) {
        out.objects.push_back(RecorderSaveState::Object{serial, finalized ? 1U : 0U, 0});
    };
    std::unordered_set<u64> anonymous;
    {
        std::lock_guard anonymous_lock{im.anonymous_sampler_mutex};
        for (const auto& bucket : im.anonymous_samplers) {
            anonymous.insert(bucket.second.begin(), bucket.second.end());
        }
    }
    {
        std::lock_guard retire{im.retire_mutex};
        im.devices.ForEachLive([&](DeviceObject& o) { add(o.serial, false); });
        im.queues.ForEachLive([&](QueueObject& o) {
            add(o.serial, false);
            out.queues.push_back(RecorderSaveState::Queue{o.serial, o.last_seq.load(), o.index, 0});
        });
        im.command_buffers.ForEachLive([&](CommandBufferObject& o) {
            add(o.serial, false);
            out.command_buffers.push_back(CaptureCommandBuffer(o));
        });
        im.memory_pools.ForEachLive([&](MemoryPoolObject& o) {
            add(o.serial, o.finalized);
            out.memory_pools.push_back(
                RecorderSaveState::Pool{o.serial, o.address, o.size, o.flags, 0});
        });
        im.texture_pools.ForEachLive([&](DescriptorPoolObject& o) {
            add(o.serial, false);
            out.texture_pools.push_back(RecorderSaveState::DescriptorPool{o.serial, o.base, o.count});
        });
        im.sampler_pools.ForEachLive([&](DescriptorPoolObject& o) {
            add(o.serial, false);
            out.sampler_pools.push_back(RecorderSaveState::DescriptorPool{o.serial, o.base, o.count});
        });
        im.textures.ForEachLive([&](TextureObject& o) {
            add(o.serial, o.finalized);
            out.textures.push_back(o.desc);
            out.textures.back().serial = o.serial;
        });
        im.samplers.ForEachLive([&](SamplerObject& o) {
            add(o.serial, o.finalized);
            RecorderSaveState::Sampler record{};
            record.desc = o.desc;
            record.desc.serial = o.serial;
            record.anonymous = anonymous.contains(o.serial) ? 1U : 0U;
            out.samplers.push_back(record);
        });
        im.buffers.ForEachLive([&](BufferObject& o) {
            add(o.serial, false);
            out.buffers.push_back(
                RecorderSaveState::Buffer{o.serial, o.pool_serial, o.gpu_begin, o.gpu_end});
        });
        im.programs.ForEachLive([&](ProgramObject& o) {
            add(o.serial, o.finalized);
            RecorderSaveState::Program record{};
            record.serial = o.serial;
            for (size_t stage = 0; stage < PROGRAM_STAGES; ++stage) {
                record.control_address[stage] = o.control_address[stage];
                record.code_address[stage] = o.code_address[stage];
                record.code_size[stage] = o.code_size[stage];
            }
            record.stage_mask = o.desc.stage_mask;
            record.created = o.created.load() ? 1U : 0U;
            out.programs.push_back(record);
        });
        im.syncs.ForEachLive([&](SyncObject& o) {
            add(o.serial, false);
            out.syncs.push_back(RecorderSaveState::Sync{o.serial, o.fence_seq.load()});
        });
        im.events.ForEachLive([&](EventObject& o) {
            add(o.serial, false);
            out.events.push_back(RecorderSaveState::Event{o.serial, o.address});
        });
        im.windows.ForEachLive([&](WindowObject& o) {
            add(o.serial, false);
            RecorderSaveState::Window window{};
            window.serial = o.serial;
            window.count = o.count;
            window.interval = o.interval;
            window.crop = o.crop;
            for (size_t i = 0; i < 4; ++i) {
                window.slot_seq[i] = o.slot_seq[i].load();
            }
            out.windows.push_back(window);
        });
    }
    std::sort(out.objects.begin(), out.objects.end(),
              [](const RecorderSaveState::Object& a, const RecorderSaveState::Object& b) {
                  return a.serial < b.serial;
              });
    out.texture_table = im.texture_table.Entries();
    out.sampler_table = im.sampler_table.Entries();
    out.next_seq = im.next_seq.load();
    out.completed_seq = im.completed_seq.load();
    out.synthetic_cursor = im.synthetic_cursor.load();
    out.virtual_pool_cursor = im.virtual_pool_cursor.load();
    out.next_queue_index = im.next_queue_index.load();
    {
        std::lock_guard lock{im.lists_mutex};
        u64 fingerprint = 0xcbf29ce484222325ULL;
        const auto mix = [&fingerprint](u64 value) {
            fingerprint = (fingerprint ^ value) * 0x100000001b3ULL;
        };
        for (const auto& [handle, entry] : im.lists) {
            ++out.lists;
            if (handle >= SYNTHETIC_BASE) {
                ++out.synthetic_lists;
            }
            mix(handle);
            mix(static_cast<u64>(reinterpret_cast<std::uintptr_t>(entry.list.get())));
            mix(entry.list ? static_cast<u64>(entry.list->words.size()) : 0);
        }
        out.list_fingerprint = fingerprint;
    }
    return out;
}

std::string Recorder::CheckSaveState(const RecorderSaveState& saved) {
    const RestorePlan plan = BuildRestorePlan(*impl, saved);
    const u64 refused = Sum(plan.refused_by_kind);
    if (refused == 0 && plan.refs_gone == 0) {
        return {};
    }
    return fmt::format(
        "{} of the {} objects the save state names are gone ({}); {} of them can't be recreated "
        "({}), {} references of open recordings name objects that are neither alive nor in the "
        "save (first: {})",
        Sum(plan.gone_by_kind), saved.objects.size(), KindCounts(plan.gone_by_kind), refused,
        KindCounts(plan.refused_by_kind), plan.refs_gone,
        plan.first_problem.empty() ? "-" : plan.first_problem);
}

std::string Recorder::ApplySaveState(const RecorderSaveState& saved) {
    Impl& im = *impl;
    RestorePlan plan = BuildRestorePlan(im, saved);

    u64 unfinalized = 0;
    {
        std::lock_guard retire{im.retire_mutex};
        for (const RecorderSaveState::Object& object : saved.objects) {
            SinkObject* state = object.finalized == 0 ? im.StateOf(object.serial) : nullptr;
            if (state == nullptr || !state->finalized) {
                continue;
            }
            state->finalized = false;
            state->destroy_after = 0;
            if (state->in_retire_list) {
                state->in_retire_list = false;
                std::erase(im.retire_list, object.serial);
                im.retire_pending.store(static_cast<u32>(im.retire_list.size()),
                                        std::memory_order_release);
            }
            ++unfinalized;
        }
    }

    std::vector<u64> drop;
    {
        std::unordered_set<u64> anonymous;
        {
            std::lock_guard anonymous_lock{im.anonymous_sampler_mutex};
            for (const auto& bucket : im.anonymous_samplers) {
                anonymous.insert(bucket.second.begin(), bucket.second.end());
            }
        }
        const auto orphan = [&plan](u64 serial) { return !plan.saved.contains(serial); };
        im.textures.ForEachLive([&](TextureObject& o) {
            if (orphan(o.serial) && o.desc.view_of == 0 && !plan.window_textures.contains(o.serial)) {
                drop.push_back(o.serial);
            }
        });
        im.samplers.ForEachLive([&](SamplerObject& o) {
            if (orphan(o.serial) && !anonymous.contains(o.serial)) {
                drop.push_back(o.serial);
            }
        });
        im.buffers.ForEachLive([&](BufferObject& o) {
            if (orphan(o.serial)) {
                drop.push_back(o.serial);
            }
        });
        im.programs.ForEachLive([&](ProgramObject& o) {
            if (orphan(o.serial)) {
                drop.push_back(o.serial);
            }
        });
        im.syncs.ForEachLive([&](SyncObject& o) {
            if (orphan(o.serial)) {
                drop.push_back(o.serial);
            }
        });
        im.events.ForEachLive([&](EventObject& o) {
            if (orphan(o.serial)) {
                drop.push_back(o.serial);
            }
        });
        im.command_buffers.ForEachLive([&](CommandBufferObject& o) {
            if (orphan(o.serial)) {
                drop.push_back(o.serial);
            }
        });
    }
    std::unordered_set<u64> dropped{drop.begin(), drop.end()};
    for (const u64 occupant : plan.occupants) {
        if (dropped.insert(occupant).second) {
            drop.push_back(occupant);
        }
    }
    for (const u64 serial : drop) {
        if (const TextureObject* texture = im.textures.Get(serial)) {
            for (const auto& view : texture->views) {
                dropped.insert(view.second);
            }
        }
    }
    u64 lists_dropped = 0;
    if (!dropped.empty()) {
        std::vector<std::shared_ptr<const List>> removed;
        {
            std::lock_guard lock{im.lists_mutex};
            for (auto it = im.lists.begin(); it != im.lists.end();) {
                const List* list = it->second.list.get();
                const bool hit = list != nullptr &&
                                 std::ranges::any_of(list->refs, [&dropped](u64 ref) {
                                     return dropped.contains(ref);
                                 });
                it = hit ? im.EraseListLocked(it, removed) : std::next(it);
            }
        }
        lists_dropped = removed.size();
        for (const auto& list_ptr : removed) {
            if (list_ptr) {
                im.ReleaseRefs(list_ptr->refs);
            }
        }
    }
    std::array<u64, KIND_COUNT> dropped_by_kind{};
    std::vector<u64> sink_destroys;
    for (const u64 serial : drop) {
        switch (SerialKind(serial)) {
        case ObjectKind::Texture: {
            TextureObject* texture = im.textures.Get(serial);
            if (texture == nullptr) {
                continue;
            }
            for (const auto& view : texture->views) {
                sink_destroys.push_back(view.second);
                im.textures.Free(view.second);
            }
            texture->views.clear();
            if (texture->desc.view_of != 0) {
                if (TextureObject* parent = im.textures.Get(texture->desc.view_of)) {
                    std::erase_if(parent->views,
                                  [serial](const auto& view) { return view.second == serial; });
                }
            }
            sink_destroys.push_back(serial);
            break;
        }
        case ObjectKind::Sampler: {
            std::lock_guard anonymous_lock{im.anonymous_sampler_mutex};
            for (auto& bucket : im.anonymous_samplers) {
                std::erase(bucket.second, serial);
            }
            sink_destroys.push_back(serial);
            break;
        }
        case ObjectKind::Program:
            if (const ProgramObject* program = im.programs.Get(serial);
                program != nullptr && program->created.load()) {
                sink_destroys.push_back(serial);
            }
            break;
        case ObjectKind::Buffer:
            if (const BufferObject* buffer = im.buffers.Get(serial)) {
                im.RemoveBufferSpan(buffer->gpu_begin, buffer->gpu_end, serial);
            }
            break;
        case ObjectKind::CommandBuffer:
            if (CommandBufferObject* cb = im.command_buffers.Get(serial)) {
                im.ReleaseRefs(cb->refs);
                cb->refs.clear();
            }
            break;
        default:
            break;
        }
        ++dropped_by_kind[KindIndex(serial)];
        im.FreeSimple(serial);
    }
    if (!sink_destroys.empty()) {
        std::lock_guard lock{im.sink_mutex};
        im.FlushDestroysLocked();
        for (const u64 serial : sink_destroys) {
            im.sink.Destroy(serial);
            ++im.stats.retired_objects;
        }
    }

    std::array<u64, KIND_COUNT> recreated_by_kind{};
    u64 recreate_failed = 0;
    u64 programs_unreadable = 0;
    std::vector<u64> finalize_again;
    std::unordered_map<u64, u32> saved_finalized;
    for (const RecorderSaveState::Object& object : saved.objects) {
        if (object.finalized != 0) {
            saved_finalized.emplace(object.serial, object.finalized);
        }
    }
    for (const u64 serial : plan.gone) {
        bool ok = false;
        switch (SerialKind(serial)) {
        case ObjectKind::Texture: {
            const TextureDesc& desc = saved.textures[plan.texture_records.at(serial)];
            TextureObject* parent = desc.view_of != 0 ? im.textures.Get(desc.view_of) : nullptr;
            if (desc.view_of != 0 && parent == nullptr) {
                break;
            }
            TextureObject* texture = im.textures.Restore(serial);
            if (texture == nullptr) {
                break;
            }
            texture->desc = desc;
            {
                std::lock_guard lock{im.sink_mutex};
                im.FlushDestroysLocked();
                im.sink.CreateTexture(texture->desc);
                if (parent != nullptr) {
                    parent->views.emplace_back(desc.view, serial);
                }
            }
            ok = true;
            break;
        }
        case ObjectKind::Sampler: {
            SamplerObject* sampler = im.samplers.Restore(serial);
            if (sampler == nullptr) {
                break;
            }
            sampler->desc = saved.samplers[plan.sampler_records.at(serial)].desc;
            std::lock_guard lock{im.sink_mutex};
            im.FlushDestroysLocked();
            im.sink.CreateSampler(sampler->desc);
            ok = true;
            break;
        }
        case ObjectKind::Buffer: {
            BufferObject* buffer = im.buffers.Restore(serial);
            if (buffer == nullptr) {
                break;
            }
            const RecorderSaveState::Buffer& record = saved.buffers[plan.buffer_records.at(serial)];
            buffer->pool_serial = record.pool_serial;
            buffer->gpu_begin = record.gpu_begin;
            buffer->gpu_end = record.gpu_end;
            im.AddBufferSpan(record.gpu_begin, record.gpu_end, serial);
            ok = true;
            break;
        }
        case ObjectKind::Program: {
            ProgramObject* program = im.programs.Restore(serial);
            if (program == nullptr) {
                break;
            }
            const RecorderSaveState::Program& record =
                saved.programs[plan.program_records.at(serial)];
            program->desc.serial = serial;
            program->desc.stage_mask = record.stage_mask;
            bool readable = true;
            for (u32 stage = 0; stage < PROGRAM_STAGES; ++stage) {
                if ((record.stage_mask & (1U << stage)) == 0) {
                    continue;
                }
                program->control_address[stage] = record.control_address[stage];
                ControlSection control;
                if (ReadControlSection(im, record.control_address[stage], control)) {
                    program->desc.control[stage] = std::move(control.bytes);
                } else {
                    readable = false;
                }
                if (record.code_address[stage] != 0 && record.code_size[stage] != 0) {
                    program->code_address[stage] = record.code_address[stage];
                    program->code_size[stage] = record.code_size[stage];
                    program->pending_mask |= 1U << stage;
                }
            }
            if (!readable) {
                ++programs_unreadable;
            }
            std::lock_guard lock{im.sink_mutex};
            im.EnsureProgramLocked(*program, record.created != 0);
            ok = true;
            break;
        }
        case ObjectKind::Sync:
            ok = im.syncs.Restore(serial) != nullptr;
            break;
        case ObjectKind::Event:
            if (EventObject* event = im.events.Restore(serial)) {
                event->address = saved.events[plan.event_records.at(serial)].address;
                ok = true;
            }
            break;
        case ObjectKind::CommandBuffer:
            ok = im.command_buffers.Restore(serial) != nullptr;
            break;
        default:
            break;
        }
        if (!ok) {
            ++recreate_failed;
            LOG_ERROR(Render_Vulkan, "[nvn] save state: could not recreate object {:#x} (kind {})",
                      serial, static_cast<u32>(SerialKind(serial)));
            continue;
        }
        ++recreated_by_kind[KindIndex(serial)];
        if (saved_finalized.contains(serial)) {
            finalize_again.push_back(serial);
        }
    }
    for (const RecorderSaveState::Sync& sync : saved.syncs) {
        if (SyncObject* object = im.syncs.Get(sync.serial)) {
            object->fence_seq.store(sync.fence_seq);
        }
    }
    for (const RecorderSaveState::Queue& queue : saved.queues) {
        if (QueueObject* object = im.queues.Get(queue.serial)) {
            object->last_seq.store(queue.last_seq);
        }
    }
    for (const RecorderSaveState::Window& window : saved.windows) {
        if (WindowObject* object = im.windows.Get(window.serial)) {
            std::lock_guard lock{im.sink_mutex};
            object->interval = window.interval;
            object->crop = window.crop;
            for (size_t i = 0; i < 4; ++i) {
                object->slot_seq[i].store(window.slot_seq[i]);
            }
        }
    }

    u64 restored_recordings = 0;
    u64 dropped_recordings = 0;
    for (const RecorderSaveState::CommandBuffer& saved_cb : saved.command_buffers) {
        CommandBufferObject* cb = im.command_buffers.Get(saved_cb.serial);
        if (cb == nullptr) {
            continue;
        }
        if (cb->recording != 0 || !cb->refs.empty()) {
            im.ReleaseRefs(cb->refs);
            ++dropped_recordings;
        }
        cb->bindings_va = saved_cb.bindings_va;
        cb->callback = saved_cb.callback;
        cb->callback_data = saved_cb.callback_data;
        cb->cur = saved_cb.cur;
        cb->end = saved_cb.end;
        cb->piece_start = saved_cb.piece_start;
        cb->used = saved_cb.used;
        cb->begin = saved_cb.begin;
        cb->recording = saved_cb.recording;
        cb->pieces.clear();
        for (size_t i = 0; i + 1 < saved_cb.pieces.size(); i += 2) {
            cb->pieces.emplace_back(saved_cb.pieces[i], saved_cb.pieces[i + 1]);
        }
        cb->words.assign(saved_cb.words.begin(), saved_cb.words.end());
        cb->index = {};
        cb->index.end = static_cast<size_t>(saved_cb.index_end);
        cb->index.expand.assign(saved_cb.index_expand.begin(), saved_cb.index_expand.end());
        cb->index.uniforms.assign(saved_cb.index_uniforms.begin(), saved_cb.index_uniforms.end());
        cb->index.has_calls = saved_cb.has_calls != 0;
        cb->last_record = static_cast<size_t>(saved_cb.last_record);
        cb->refs = saved_cb.refs;
        for (const u64 ref : cb->refs) {
            if (SinkObject* state = im.StateOf(ref)) {
                state->list_refs.fetch_add(1);
            }
        }
        cb->ref_cache.fill(0);
        cb->actions.clear();
        for (const RecorderSaveState::Action& action : saved_cb.actions) {
            Action restored;
            restored.word = action.word;
            restored.kind = static_cast<Action::Kind>(action.kind);
            restored.a = action.a;
            restored.c = action.c;
            restored.d = action.d;
            cb->actions.push_back(restored);
        }
        cb->tex_base = saved_cb.tex_base;
        cb->samp_base = saved_cb.samp_base;
        cb->copy_row_stride = saved_cb.copy_row_stride;
        cb->copy_image_stride = saved_cb.copy_image_stride;
        cb->control_size = saved_cb.control_size;
        if (saved_cb.recording != 0) {
            ++restored_recordings;
        }
    }

    const auto restore_table = [&im](DescriptorTable& table, const std::vector<u64>& entries) {
        const std::vector<u64> current = table.Entries();
        u64 changed = 0;
        const size_t count = (std::max)(current.size(), entries.size());
        for (size_t i = 0; i < count; ++i) {
            const u64 want = i < entries.size() ? entries[i] : 0;
            const u64 have = i < current.size() ? current[i] : 0;
            if (want != have) {
                SetDescriptorSlot(im, table, 0, static_cast<u32>(i), want);
                ++changed;
            }
        }
        return changed;
    };
    const u64 texture_slots = restore_table(im.texture_table, saved.texture_table);
    const u64 sampler_slots = restore_table(im.sampler_table, saved.sampler_table);

    constexpr u32 CpuNoAccessFlag = 0x1;
    constexpr u32 VirtualPoolFlag = 0x200;
    u64 pools = 0;
    u64 pool_bytes = 0;
    u64 gpu_only_pools = 0;
    {
        std::lock_guard lock{im.sink_mutex};
        for (const RecorderSaveState::Event& event : saved.events) {
            im.sink.NotifyEventCpu(event.address, EventCpuChange::Forget, 0);
        }
        for (const RecorderSaveState::Pool& pool : saved.memory_pools) {
            if ((pool.flags & VirtualPoolFlag) != 0 || pool.size == 0) {
                continue;
            }
            if ((pool.flags & CpuNoAccessFlag) != 0) {
                ++gpu_only_pools;
                continue;
            }
            im.sink.NotifyCpuWrite(pool.address, pool.size);
            ++pools;
            pool_bytes += pool.size;
        }
    }
    for (const u64 serial : finalize_again) {
        im.MarkFinalized(serial);
    }
    im.RunRetire();
    FlushDestroys();
    return fmt::format("recreated {} destroyed objects ({}){}{}; dropped {} objects made after "
                       "the save ({}) and {} recorded lists that reference them; {} objects "
                       "finalized since the save live again; "
                       "{} syncs, {} queues, {} windows, {} command buffers ({} open recordings "
                       "restored, {} newer ones dropped), descriptor slots changed: {} texture, "
                       "{} sampler; {} event words re-read; {} pools ({} MiB) re-checked against "
                       "guest memory, {} CPU-no-access pools keep their current GPU contents",
                       Sum(recreated_by_kind), KindCounts(recreated_by_kind),
                       recreate_failed != 0 ? fmt::format(", {} FAILED", recreate_failed) : "",
                       programs_unreadable != 0
                           ? fmt::format(", {} programs with unreadable control sections",
                                         programs_unreadable)
                           : "",
                       Sum(dropped_by_kind), KindCounts(dropped_by_kind), lists_dropped,
                       unfinalized, saved.syncs.size(), saved.queues.size(), saved.windows.size(),
                       saved.command_buffers.size(), restored_recordings, dropped_recordings,
                       texture_slots, sampler_slots, saved.events.size(), pools, pool_bytes >> 20,
                       gpu_only_pools);
}

}
