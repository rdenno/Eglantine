// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <shared_mutex>

#include "video_core/nvn/sink.h"

namespace VideoCommon::Nvn {

class SinkGate final : public Sink {
public:
    explicit SinkGate(Sink& target_) : target{&target_} {}
    ~SinkGate() override = default;

    void Detach();
    void Abandon();
    [[nodiscard]] bool Attached() const;

    void CreatePool(const PoolDesc& desc) override;
    void CreateTexture(const TextureDesc& desc) override;
    void CreateSampler(const SamplerDesc& desc) override;
    void CreateProgram(const ProgramDesc& desc) override;
    void Destroy(u64 serial) override;
    void Submit(Submission&& submission) override;
    void Present(const PresentRequest& request) override;
    bool Wait(u64 seq, std::chrono::nanoseconds timeout) override;
    void SetCompletionCallback(std::function<void(u64 seq)> callback) override;
    void RequestQueueFinish(u64 seq, u64 predecessor) override;
    void SetQueueFinishCallback(std::function<void(u64)> callback) override;
    void SetFailureCallback(std::function<void(std::string reason)> callback) override;
    void SetGuestMemory(GuestMemory* memory) override;
    void SetDeviceModes(u32 window_origin, u32 depth_mode) override;
    void SetTitleId(u64 title_id, const std::array<u8, 32>& build_id = {}) override;
    void CollectStats(std::vector<SinkStat>& out) const override;
    void MapVirtual(u64 pool_serial, std::vector<VirtualMapping>&& mappings) override;
    void NotifyCpuWrite(u64 guest_address, u64 size) override;
    void NotifyHostWrite(u64 guest_address, u64 size) override;
    [[nodiscard]] u64 GpuWriteMarker() override;
    [[nodiscard]] GpuWriteState PollGpuWrites(u64 marker, u64 guest_address, u64 size,
                                              u64 max_seq) override;
    void NotifyEventCpu(u64 address, EventCpuChange change, u32 value) override;
    void NotifyTextureWritten(u64 texture_serial) override;
    bool FlushTextureToGuest(u64 texture_serial) override;
    bool WaitIdleForSaveState(std::chrono::nanoseconds timeout, std::string& reason) override;
    [[nodiscard]] std::string DescribeState() const override;
    [[nodiscard]] std::string DescribeMemory() const override;
    void NoteTextureHolders(TextureHolderReport&& report) override;
    [[nodiscard]] bool SupportsTextureFormat(s32 format) const override;
    void RestoreCompletedSync(u64 serial) override;
    void ClearSync(u64 serial) override;

private:
    mutable std::shared_mutex mutex;
    Sink* target;
};

}
