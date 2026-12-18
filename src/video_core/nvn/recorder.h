// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/sink.h"
#include "video_core/nvn/uniform_snapshot.h"

namespace VideoCommon::Nvn {

enum class ScalarCommand : u8 {
    None,
    Viewport,
    Scissor,
    BindTexture,
    BindUniformBuffer,
    BindStorageBuffer,
    BindVertexBuffer,
    BindState,
    BindProgram,
    CallCommands,
    DrawElementsInstanced,
};

struct BindingQueue {
    static constexpr u32 Slots = 256;
    struct Entry {
        u32 command;
        u32 stage;
        s32 index;
        u32 reserved;
        u64 value;
        u64 size;
    };
    struct IndexedDraw {
        u32 command;
        u32 mode_and_type;
        u32 count;
        s32 base_vertex;
        u64 index_address;
        u32 base_instance;
        u32 instance_count;
    };
    static_assert(sizeof(IndexedDraw) == sizeof(Entry));
    static constexpr u32 Capacity = 15;
    u64 serial;
    u32 count;
    u32 reserved[5];
    Entry entries[Capacity];
};
static_assert(sizeof(BindingQueue) == 512 && sizeof(BindingQueue::Entry) == 32);

inline thread_local const char* g_current_nvn_call = nullptr;

struct RecorderStats {
    u64 tag_mismatch;
    u64 stale_serial;
    u64 bad_guest_read;
    u64 bad_guest_write;
    u64 bad_argument;
    u64 callbacks_skipped;
    u64 synthetic_segments;
    u64 unknown_call_handle;
    u64 call_depth_exceeded;
    u64 deferred_read_failed;
    u64 program_code_unavailable;
    u64 stage_fallback;
    u64 reinitialized_objects;
    u64 submissions;
    u64 presents;
    u64 lists_submitted;
    u64 records_recorded;
    u64 records_dropped;
    u64 completion_actions;
    u64 retired_objects;
    u64 synthetic_evictions;
    u64 finalized_pool_lists;
    u64 synthetic_lists;
    u64 synthetic_list_bytes;
    u64 synthetic_cap_evictions;
};

struct TextureHolderCounts {
    u64 retiring{};
    u64 guest_lists{};
    u64 synthetic_lists{};
    u64 reinitialized{};
};

inline constexpr u64 DEFAULT_SYNTHETIC_LIST_IDLE_PRESENTS = 600;

struct PoolInfo {
    u64 serial;
    u64 address;
    u64 size;
    u32 flags;
};

struct DescriptorPoolInfo {
    u64 serial;
    u64 pool_serial;
    u64 pool_offset;
    u32 count;
    u32 base;
};

struct BufferInfo {
    u64 serial;
    u64 pool_serial;
    u64 address;
    u64 offset;
    u64 size;
    u32 pool_flags;
};

struct SyncState {
    bool fenced;
    bool signaled;
    u64 fence_seq;
};

enum class SyncWaitResult { AlreadySignaled, ConditionSatisfied, TimeoutExpired, Failed };

struct RecorderSaveState {
    struct Object {
        u64 serial;
        u32 finalized;
        u32 pad;
    };
    struct Pool {
        u64 serial;
        u64 address;
        u64 size;
        u32 flags;
        u32 pad;
    };
    struct DescriptorPool {
        u64 serial;
        u32 base;
        u32 count;
    };
    struct Sync {
        u64 serial;
        u64 fence_seq;
    };
    struct Queue {
        u64 serial;
        u64 last_seq;
        u32 index;
        u32 pad;
    };
    struct Event {
        u64 serial;
        u64 address;
    };
    struct Window {
        u64 serial;
        u32 count;
        u32 interval;
        PresentCrop crop;
        u64 slot_seq[4];
    };
    struct Action {
        u32 word;
        u32 kind;
        u64 a;
        u32 c;
        u32 d;
    };
    struct CommandBuffer {
        u64 serial{};
        u64 bindings_va{};
        u64 callback{};
        u64 callback_data{};
        u64 cur{};
        u64 end{};
        u64 piece_start{};
        u64 used{};
        u64 begin{};
        u64 last_record{};
        u64 control_size{};
        s64 copy_row_stride{};
        s64 copy_image_stride{};
        u32 tex_base{};
        u32 samp_base{};
        u8 recording{};
        u8 has_calls{};
        u64 index_end{};
        std::vector<u64> pieces;
        std::vector<u64> words;
        std::vector<u64> index_expand;
        std::vector<u64> index_uniforms;
        std::vector<u64> refs;
        std::vector<Action> actions;
    };

    struct Sampler {
        SamplerDesc desc;
        u32 anonymous;
        u32 pad;
    };
    struct Buffer {
        u64 serial;
        u64 pool_serial;
        u64 gpu_begin;
        u64 gpu_end;
    };
    struct Program {
        u64 serial;
        u64 control_address[PROGRAM_STAGES];
        u64 code_address[PROGRAM_STAGES];
        u32 code_size[PROGRAM_STAGES];
        u32 stage_mask;
        u32 created;
    };

    std::vector<Object> objects;
    std::vector<TextureDesc> textures;
    std::vector<Sampler> samplers;
    std::vector<Buffer> buffers;
    std::vector<Program> programs;
    std::vector<Pool> memory_pools;
    std::vector<DescriptorPool> texture_pools;
    std::vector<DescriptorPool> sampler_pools;
    std::vector<Sync> syncs;
    std::vector<Queue> queues;
    std::vector<Event> events;
    std::vector<Window> windows;
    std::vector<CommandBuffer> command_buffers;
    std::vector<u64> texture_table;
    std::vector<u64> sampler_table;
    u64 next_seq{};
    u64 completed_seq{};
    u64 synthetic_cursor{};
    u64 virtual_pool_cursor{};
    u32 next_queue_index{};
    u64 lists{};
    u64 synthetic_lists{};
    u64 list_fingerprint{};

    struct DescriptorPoolMemory {
        u64 serial;
        u64 pool_serial;
        u64 offset;
    };
    struct WindowTextures {
        u64 serial;
        u64 textures[4];
    };
    struct ProgramControl {
        u64 serial;
        u32 stage;
        u32 size;
        u64 offset;
    };
    std::vector<DescriptorPoolMemory> descriptor_pool_memory;
    std::vector<WindowTextures> window_textures;
    std::vector<ProgramControl> program_controls;
    std::vector<u8> program_control_bytes;
    std::vector<u32> slab_generations;
    u64 lru_clock{};
    u64 presents_stat{};
};

struct RecorderListStats {
    u64 lists{};
    u64 synthetic{};
    u64 words{};
    u64 refs{};
    u64 raw_bytes{};
    u64 chunks{};
};

[[nodiscard]] std::string CheckFreshRecorderSaveState(const RecorderSaveState& saved,
                                                      u64 binding_queues = 0);
[[nodiscard]] bool CheckFreshListChunk(std::span<const u8> raw,
                                       std::unordered_set<u64>& seen_handles, std::string& error);

struct ShaderStageInput {
    u64 data_address;
    u64 control_address;
    s32 stage = -1;
};

class Recorder {
public:
    Recorder(GuestMemory& memory, Sink& sink);
    ~Recorder();
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    [[nodiscard]] RecorderStats Stats() const;
    void SetDeviceModes(u32 window_origin, u32 depth_mode);
    void SetCommandListBatching(bool enabled);
    void SetUniformSnapshot(UniformSnapshotMode mode);
    [[nodiscard]] bool UniformSnapshotEnabled() const;
    void SetSyntheticListCap(u64 bytes, u64 idle_presents = DEFAULT_SYNTHETIC_LIST_IDLE_PRESENTS);
    TextureHolderCounts PublishTextureHolders();

    bool DeviceInitialize(u64 device_va);
    void DeviceFinalize(u64 device_va);

    bool QueueInitialize(u64 queue_va);
    void QueueFinalize(u64 queue_va);
    [[nodiscard]] std::optional<u32> QueueIndex(u64 queue_va);
    u64 QueueSubmitCommands(u64 queue_va, std::span<const u64> handles);
    u64 QueueSubmitCommands(u64 queue_va, s32 count, u64 handles_va);
    u64 QueueFenceSync(u64 queue_va, u64 sync_va, u32 condition, u32 flags);
    u64 QueueWaitSync(u64 queue_va, u64 sync_va);
    [[nodiscard]] u64 QueueLastSeq(u64 queue_va);
    bool QueueFinish(u64 queue_va, std::chrono::nanoseconds timeout);
    [[nodiscard]] bool RequestQueueFinish(u64 seq);
    [[nodiscard]] bool QueueFinishReady(u64 seq);
    u64 QueuePresentTexture(u64 queue_va, u64 window_va, u32 slot);

    [[nodiscard]] u64 LastSeq() const;
    [[nodiscard]] u64 CompletedSeq() const;
    bool WaitForSeq(u64 seq, std::chrono::nanoseconds timeout);
    void SetCompletionObserver(std::function<void(u64 seq)> observer);
    void SetQueueFinishObserver(std::function<void(u64)> observer);
    void FlushDestroys();

    bool WaitIdleForSaveState(std::chrono::nanoseconds timeout, std::string& reason);
    [[nodiscard]] RecorderSaveState CaptureSaveState();
    [[nodiscard]] std::string CheckSaveState(const RecorderSaveState& saved);
    std::string ApplySaveState(const RecorderSaveState& saved, std::string& error);
    std::string ApplySaveState(
        const RecorderSaveState& saved, size_t list_chunks,
        const std::function<bool(size_t, std::vector<u8>&)>& read_chunk, std::string& error);
    RecorderListStats CaptureListsForSaveState(
        u64 chunk_bytes, const std::function<bool(std::span<const u8>)>& emit);
    std::string ApplyFreshSaveState(
        const RecorderSaveState& saved, size_t list_chunks,
        const std::function<bool(size_t, std::vector<u8>&)>& read_chunk, std::string& error);

    bool MemoryPoolInitialize(u64 pool_va, u64 storage_va, u64 size, u32 flags);
    void MemoryPoolFinalize(u64 pool_va);
    [[nodiscard]] std::optional<PoolInfo> GetMemoryPool(u64 pool_va);
    [[nodiscard]] std::optional<PoolInfo> QueryMemoryPool(u64 pool_va);
    struct VirtualMapRequest {
        u64 physical_pool_va;
        u64 physical_offset;
        u64 virtual_offset;
        u64 size;
    };
    bool MemoryPoolMapVirtual(u64 pool_va, std::span<const VirtualMapRequest> requests);
    void NotifyCpuWrite(u64 address, u64 size);
    void NotifyHostWrite(u64 address, u64 size);
    [[nodiscard]] u64 GpuWriteMarker();
    [[nodiscard]] GpuWriteState PollGpuWrites(u64 marker, u64 address, u64 size, u64 max_seq);
    void NotifyTextureWritten(u64 texture_va);
    bool FlushTextureToGuest(u64 texture_va);

    bool TexturePoolInitialize(u64 pool_va_of_tp, u64 memory_pool_va, s64 offset, s32 count);
    void TexturePoolFinalize(u64 texture_pool_va);
    [[nodiscard]] std::optional<DescriptorPoolInfo> GetTexturePool(u64 texture_pool_va);
    void RegisterTexture(u64 texture_pool_va, s32 id, u64 texture_va, u64 view_va);
    void RegisterImage(u64 texture_pool_va, s32 id, u64 texture_va, u64 view_va);

    bool SamplerPoolInitialize(u64 sampler_pool_va, u64 memory_pool_va, s64 offset, s32 count);
    void SamplerPoolFinalize(u64 sampler_pool_va);
    [[nodiscard]] std::optional<DescriptorPoolInfo> GetSamplerPool(u64 sampler_pool_va);
    void RegisterSampler(u64 sampler_pool_va, s32 id, u64 sampler_va);
    void RegisterSamplerParams(u64 sampler_pool_va, s32 id, const SamplerDesc& desc);

    bool TextureInitialize(u64 texture_va, const TextureDesc& desc, u64 memory_pool_va,
                           u64 pool_offset);
    void TextureFinalize(u64 texture_va);
    [[nodiscard]] std::optional<TextureDesc> GetTexture(u64 texture_va);

    bool SamplerInitialize(u64 sampler_va, const SamplerDesc& desc);
    void SamplerFinalize(u64 sampler_va);
    [[nodiscard]] std::optional<SamplerDesc> GetSampler(u64 sampler_va);

    bool BufferInitialize(u64 buffer_va, u64 memory_pool_va, u64 offset, u64 size);
    void BufferFinalize(u64 buffer_va);
    [[nodiscard]] std::optional<BufferInfo> GetBuffer(u64 buffer_va);
    [[nodiscard]] std::optional<BufferInfo> TryGetBuffer(u64 buffer_va);
    [[nodiscard]] std::optional<u32> TryMemoryPoolFlags(u64 pool_va);

    bool ProgramInitialize(u64 program_va);
    void ProgramFinalize(u64 program_va);
    bool ProgramSetShaders(u64 program_va, std::span<const ShaderStageInput> stages);
    bool ProgramSetShaders(u64 program_va, s32 count, u64 shader_data_va);

    bool SyncInitialize(u64 sync_va);
    void SyncFinalize(u64 sync_va);
    bool SyncSetSignaled(u64 sync_va);
    [[nodiscard]] std::optional<SyncState> GetSyncState(u64 sync_va);
    SyncWaitResult SyncWait(u64 sync_va, std::chrono::nanoseconds timeout);

    bool EventInitialize(u64 event_va, u64 memory_pool_va, s64 offset);
    void EventFinalize(u64 event_va);
    [[nodiscard]] std::optional<u32> EventGetValue(u64 event_va);
    void EventSignal(u64 event_va, u32 mode, u32 value);

    bool WindowInitialize(u64 window_va, std::span<const u64> texture_vas, u32 present_interval);
    void WindowFinalize(u64 window_va);
    void WindowSetPresentInterval(u64 window_va, u32 interval);
    void WindowSetCrop(u64 window_va, PresentCrop crop);
    [[nodiscard]] u64 WindowSlotSeq(u64 window_va, u32 slot);

    bool CommandBufferInitialize(u64 cmd_va);
    void CommandBufferFinalize(u64 cmd_va);
    void SetMemoryCallback(u64 cmd_va, u64 callback_va);
    void SetMemoryCallbackData(u64 cmd_va, u64 data_va);
    [[nodiscard]] u64 GetMemoryCallback(u64 cmd_va);
    [[nodiscard]] u64 GetMemoryCallbackData(u64 cmd_va);
    void AddCommandMemory(u64 cmd_va, u64 memory_pool_va, s64 offset, u64 size);
    void AddControlMemory(u64 cmd_va, u64 size);
    [[nodiscard]] u64 GetCommandMemoryUsed(u64 cmd_va);
    [[nodiscard]] u64 GetCommandMemoryFree(u64 cmd_va);
    [[nodiscard]] u64 GetCommandMemorySize(u64 cmd_va);
    [[nodiscard]] u64 GetControlMemoryFree(u64 cmd_va);
    [[nodiscard]] u64 GetControlMemorySize(u64 cmd_va);
    void SetBindingQueues(u64 address);
    void BeginRecording(u64 cmd_va);
    u64 EndRecording(u64 cmd_va);
    [[nodiscard]] bool IsRecording(u64 cmd_va);
    void CallCommands(u64 cmd_va, std::span<const u64> handles);
    void CallCommands(u64 cmd_va, s32 count, u64 handles_va);

    void ClearTexture(u64 cmd_va, u64 texture_va, u64 view_va, u64 region_va, u64 value_va,
                      u32 mask, bool is_integer);
    void ClearBuffer(u64 cmd_va, u64 address, u64 size, u32 value);
    void CopyBufferToBuffer(u64 cmd_va, u64 src, u64 dst, u64 size, u32 flags);
    void CopyBufferToTexture(u64 cmd_va, u64 src_address, u64 texture_va, u64 view_va,
                             u64 region_va, u32 flags);
    void CopyTextureToBuffer(u64 cmd_va, u64 texture_va, u64 view_va, u64 region_va,
                             u64 dst_address, u32 flags);
    void CopyTextureToTexture(u64 cmd_va, u64 src_va, u64 src_view_va, u64 src_region_va,
                              u64 dst_va, u64 dst_view_va, u64 dst_region_va, u32 flags);
    void Downsample(u64 cmd_va, u64 src_va, u64 dst_va);
    void SetCopyRowStride(u64 cmd_va, s64 stride);
    void SetCopyImageStride(u64 cmd_va, s64 stride);
    [[nodiscard]] s64 GetCopyRowStride(u64 cmd_va);
    [[nodiscard]] s64 GetCopyImageStride(u64 cmd_va);
    void UpdateUniformBuffer(u64 cmd_va, u64 buffer_address, u64 offset, u64 size, u64 data_va);
    void FenceSync(u64 cmd_va, u64 sync_va, u32 condition, u32 flags);
    void WaitSync(u64 cmd_va, u64 sync_va);
    void SignalEvent(u64 cmd_va, u64 event_va, u32 mode, u32 location, u32 flags, u32 value);
    void WaitEvent(u64 cmd_va, u64 event_va, u32 mode, u32 value);
    void ReportValue(u64 cmd_va, u32 value, u64 address);
    void ReportCounter(u64 cmd_va, u32 counter_type, u64 address);
    void ResetCounter(u64 cmd_va, u32 counter_type);
    void Barrier(u64 cmd_va, u32 bits);

    void SetRenderTargets(u64 cmd_va, s32 count, u64 textures_va, u64 views_va, u64 depth_va,
                          u64 depth_view_va);
    void ClearColor(u64 cmd_va, s32 index, u64 values_va, u32 mask, bool is_integer);
    void ClearDepthStencil(u64 cmd_va, f32 depth, u32 depth_mask, s32 stencil, u32 stencil_mask);
    void RecordScalar(ScalarCommand command, u64 cmd_va, const std::array<s32, 4>& values);
    [[nodiscard]] bool TryRecordScalar(ScalarCommand command, u64 cmd_va,
                                       const std::array<u64, 4>& args);
    void SetViewports(u64 cmd_va, s32 first, s32 count, u64 values_va);
    void SetScissors(u64 cmd_va, s32 first, s32 count, u64 values_va);
    void SetDepthRanges(u64 cmd_va, s32 first, s32 count, u64 values_va);
    void SetViewportSwizzles(u64 cmd_va, s32 first, s32 count, u64 values_va);
    void BindProgram(u64 cmd_va, u64 program_va, u32 stages);
    void BindState(u64 cmd_va, StateKind kind, u64 state_va);
    void BindVertexAttribState(u64 cmd_va, s32 count, u64 states_va);
    void BindVertexStreamState(u64 cmd_va, s32 count, u64 states_va);
    void BindVertexBuffers(u64 cmd_va, s32 first, s32 count, u64 ranges_va);
    void BindVertexBuffer(u64 cmd_va, s32 index, u64 address, u64 size);
    void BindUniformBuffers(u64 cmd_va, u32 stage, s32 first, s32 count, u64 ranges_va,
                            bool deferred);
    void BindUniformBuffer(u64 cmd_va, u32 stage, s32 index, u64 address, u64 size);
    void BindStorageBuffers(u64 cmd_va, u32 stage, s32 first, s32 count, u64 ranges_va,
                            bool deferred);
    void BindStorageBuffer(u64 cmd_va, u32 stage, s32 index, u64 address, u64 size);
    void BindHandles(u64 cmd_va, Op kind, u32 stage, s32 first, s32 count, u64 handles_va,
                     bool deferred);
    void BindHandle(u64 cmd_va, Op kind, u32 stage, s32 index, u64 handle);
    void SetTexturePool(u64 cmd_va, u64 texture_pool_va);
    void SetSamplerPool(u64 cmd_va, u64 sampler_pool_va);
    void SetStencil(u64 cmd_va, s32 face, u32 which, s32 value);
    void SetPolygonOffsetClamp(u64 cmd_va, f32 factor, f32 units, f32 clamp);
    void SetBlendColor(u64 cmd_va, u64 values_va);
    void SetDepthClamp(u64 cmd_va, bool enable);
    void SetAlphaRef(u64 cmd_va, f32 reference);
    void SetPrimitiveRestart(u64 cmd_va, bool enable, u32 index);
    void SetRasterizerDiscard(u64 cmd_va, bool enable);
    void SetSampleMask(u64 cmd_va, u32 mask);
    void SetProvokingVertexMode(u64 cmd_va, u32 mode);
    void SetPatchSize(u64 cmd_va, u32 vertices);
    void SetPointSize(u64 cmd_va, f32 size);
    void SetLineWidth(u64 cmd_va, f32 width);
    void SetRenderEnable(u64 cmd_va, bool enable);
    void SetRenderEnableConditional(u64 cmd_va, u32 mode, u64 address);
    void PushConstants(u64 cmd_va, bool compute, u64 word, u64 offset, u64 size, u64 data_va);
    void BindTransformFeedbackBuffer(u64 cmd_va, s32 index, u64 address, u64 size);
    void TransformFeedbackState(u64 cmd_va, u32 what, u64 address);
    void DrawTransformFeedback(u64 cmd_va, u32 mode, u64 address);

    struct DlssEvaluateArgs {
        u64 input_texture, input_view;
        u64 output_texture, output_view;
        u64 motion_vectors_texture, motion_vectors_view;
        u64 depth_texture, depth_view;
        u64 bias_texture, bias_view;
        u64 exposure_texture, exposure_view;
        DlssRect input_base, depth_base, motion_vector_base, bias_base, output_base;
        s32 input_width, input_height;
        s32 output_width, output_height;
        f32 motion_scale[2];
        f32 jitter[2];
        f32 pre_exposure;
        bool history_reset;
        u32 flags, method, preset;
        u32 network;
    };
    void EvaluateDlss(u64 cmd_va, const DlssEvaluateArgs& args);

    void DrawArrays(u64 cmd_va, u32 mode, s32 first, u32 count, u32 instance_count,
                    u32 base_instance);
    void DrawArraysIndirect(u64 cmd_va, u32 mode, u64 indirect);
    void MultiDrawArraysIndirectCount(u64 cmd_va, u32 mode, u64 indirect, u64 count_address,
                                      u32 max_draws, s64 stride);
    void DrawElements(u64 cmd_va, u32 mode, u32 index_type, u32 count, u64 index_address,
                      s32 base_vertex, u32 base_instance, u32 instance_count);
    void DrawElementsIndirect(u64 cmd_va, u32 mode, u32 index_type, u64 index_address,
                              u64 indirect);
    void MultiDrawElementsIndirectCount(u64 cmd_va, u32 mode, u32 index_type, u64 index_address,
                                        u64 indirect, u64 count_address, u32 max_draws,
                                        s64 stride);
    void DrawTexture(u64 cmd_va, u64 handle, u64 dst_region_va, u64 src_region_va);
    void DispatchCompute(u64 cmd_va, u32 x, u32 y, u32 z, u64 caller);
    void DispatchComputeIndirect(u64 cmd_va, u64 indirect, u64 caller);
    void DrawMeshTasks(u64 cmd_va, u32 dims, u32 first, u32 x, u32 y, u32 z);
    void DrawMeshTasksIndirect(u64 cmd_va, u32 dims, u64 indirect, u64 count_address,
                               u32 max_draws, u32 stride);

    void EmitRaw(u64 cmd_va, u16 op, u16 flags, const void* payload, u32 payload_bytes);

    struct Impl;

private:
    std::unique_ptr<Impl> impl;
};

}
