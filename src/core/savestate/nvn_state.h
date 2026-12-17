// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

#include "core/savestate/savestate.h"

namespace Core::SaveState::NvnState {

inline constexpr u32 Tag = Common::SaveState::MakeTag("NVNH");
inline constexpr u32 Version = 2;


[[nodiscard]] bool HleRunning();

[[nodiscard]] std::string BusyReason();

Result DrainBeforeSave(Core::System& system);

[[nodiscard]] bool ShouldSave(Core::System& system);
Result Save(Core::System& system, Common::SaveState::Archive& ar);
Result Load(Core::System& system, Common::SaveState::Archive& ar, u32 version,
            const LoadContext& ctx);
Result LoadMissing(Core::System& system, const LoadContext& ctx);

}
