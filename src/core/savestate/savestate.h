// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "common/savestate/archive.h"

namespace Core {
class System;
}

namespace Core::SaveState {

enum class Result : u32 {
    Success,
    NotPoweredOn,
    NotPaused,
    NoApplication,
    IoError,
    SyncFailed,
    BadFile,
    BuildMismatch,
    ProgramMismatch,
    UnknownSection,
    MissingSection,
    LayoutMismatch,
    Unsupported,
    Corrupt,
    ApplyFailed,
};

[[nodiscard]] std::string_view ResultToString(Result result);

[[nodiscard]] bool AllowAnyBuild();

enum class LoadPhase : u8 { Validate, Apply };

struct LoadContext {
    LoadPhase phase = LoadPhase::Validate;
    bool fresh_boot = false;
};

struct Subsystem {
    u32 tag;
    std::string_view name;
    u32 min_version;
    u32 version;
    Result (*save)(Core::System& system, Common::SaveState::Archive& ar);
    Result (*load)(Core::System& system, Common::SaveState::Archive& ar, u32 version,
                   const LoadContext& ctx);
    bool optional_on_load = false;
    bool (*should_save)(Core::System& system) = nullptr;
    Result (*load_missing)(Core::System& system, const LoadContext& ctx) = nullptr;
};

[[nodiscard]] std::span<const Subsystem> Subsystems();

[[nodiscard]] Result SaveToBuffer(Core::System& system, std::vector<u8>& out_file);

[[nodiscard]] s64 SaveStartWallTimeNs();
[[nodiscard]] Result LoadFromBuffer(Core::System& system, std::span<const u8> file);
[[nodiscard]] Result LoadIntoFreshProcessBuffer(Core::System& system, std::span<const u8> file);

[[nodiscard]] Result SaveToFile(Core::System& system, const std::filesystem::path& path);
[[nodiscard]] Result LoadFromFile(Core::System& system, const std::filesystem::path& path);
[[nodiscard]] Result LoadIntoFreshProcess(Core::System& system,
                                          const std::filesystem::path& path);

void PrepareFreshBootLoad(Core::System& system, const std::filesystem::path& path);

}
