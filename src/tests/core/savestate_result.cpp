// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/savestate/archive.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/savestate/enabled.h"
#include "core/savestate/savestate.h"
#include "tests/core/system_test_context.h"
#include "tests/temp_path.h"

using namespace Core::SaveState;

namespace {

class ScopedSaveStateFlag {
public:
    explicit ScopedSaveStateFlag(bool enabled) {
        Detail::g_enabled = enabled;
    }
    ~ScopedSaveStateFlag() {
        Detail::g_enabled = previous_flag;
        Settings::values.save_states.SetValue(previous_setting);
    }
    ScopedSaveStateFlag(const ScopedSaveStateFlag&) = delete;
    ScopedSaveStateFlag& operator=(const ScopedSaveStateFlag&) = delete;

private:
    const bool previous_flag = Detail::g_enabled;
    const bool previous_setting = Settings::values.save_states.GetValue();
};

bool AnySaveStateSwitchSet() {
    for (const char* name : {"EDEN_NX2_SAVESTATE_LOAD", "EDEN_NX2_SAVESTATE_REWIND",
                             "EDEN_NX2_SAVESTATE_TEST", "EDEN_NX2_SAVESTATE_RETRY"}) {
        if (const char* value = std::getenv(name); value != nullptr && value[0] != '\0') {
            return true;
        }
    }
    return false;
}

}

TEST_CASE("SaveState result strings", "[core][savestate]") {
    std::vector<std::string_view> seen;
    for (u32 i = 0; i <= static_cast<u32>(Result::ApplyFailed); ++i) {
        const std::string_view text = ResultToString(static_cast<Result>(i));
        INFO("result " << i);
        CHECK(!text.empty());
        CHECK(text != "unknown");
        CHECK(std::find(seen.begin(), seen.end(), text) == seen.end());
        seen.push_back(text);
    }
    CHECK(ResultToString(static_cast<Result>(static_cast<u32>(Result::ApplyFailed) + 1)) ==
          "unknown");
}

TEST_CASE("SaveState subsystem registry", "[core][savestate]") {
    using Common::SaveState::MakeTag;
    const auto subsystems = Subsystems();
    const std::array expected{MakeTag("PMAP"), MakeTag("DRVG"), MakeTag("SVCI"), MakeTag("PMEM"),
                              MakeTag("SVST"), MakeTag("GPUS"), MakeTag("NVNH"), MakeTag("CTIM"),
                              MakeTag("CPUS"), MakeTag("KRNL")};
    REQUIRE(subsystems.size() == expected.size());
    for (size_t i = 0; i < subsystems.size(); ++i) {
        const Subsystem& subsystem = subsystems[i];
        INFO("section " << Common::SaveState::TagToString(subsystem.tag));
        CHECK(subsystem.tag == expected[i]);
        CHECK(!subsystem.name.empty());
        CHECK(subsystem.min_version >= 1);
        CHECK(subsystem.min_version <= subsystem.version);
        CHECK(subsystem.save != nullptr);
        CHECK(subsystem.load != nullptr);
        CHECK(subsystem.optional_on_load ==
              (subsystem.tag == MakeTag("SVCI") || subsystem.tag == MakeTag("NVNH")));
    }
}

TEST_CASE("SaveState refuses while the setting is off", "[core][savestate]") {
    ScopedSystemTestContext environment;
    ScopedSaveStateFlag flag{false};
    Core::System system;

    std::vector<u8> file;
    CHECK(SaveToBuffer(system, file) == Result::Unsupported);
    CHECK(file.empty());
    const std::vector<u8> junk(512, 0);
    CHECK(LoadFromBuffer(system, junk) == Result::Unsupported);
    CHECK(LoadIntoFreshProcessBuffer(system, junk) == Result::Unsupported);

    const Tests::TempDir dir{"eglantine-savestate-off"};
    const auto path = dir.Path() / "state.egss";
    CHECK(SaveToFile(system, path) == Result::Unsupported);
    CHECK_FALSE(std::filesystem::exists(path));
    CHECK(LoadFromFile(system, path) == Result::Unsupported);
    CHECK(LoadIntoFreshProcess(system, path) == Result::Unsupported);
}

TEST_CASE("SaveState refuses without a running game", "[core][savestate]") {
    ScopedSystemTestContext environment;
    ScopedSaveStateFlag flag{true};
    Core::System system;

    std::vector<u8> file;
    CHECK(SaveToBuffer(system, file) == Result::NotPoweredOn);
    CHECK(file.empty());
    const std::vector<u8> junk(512, 0);
    CHECK(LoadFromBuffer(system, junk) == Result::NotPoweredOn);
    CHECK(LoadIntoFreshProcessBuffer(system, junk) == Result::NotPoweredOn);

    const Tests::TempDir dir{"eglantine-savestate-missing-file"};
    const auto missing = dir.Path() / "state.egss";
    CHECK(LoadFromFile(system, missing) == Result::IoError);
    CHECK(LoadIntoFreshProcess(system, missing) == Result::IoError);
}

TEST_CASE("SaveState setting latch", "[core][savestate]") {
    ScopedSaveStateFlag flag{false};

    Settings::values.save_states.SetValue(true);
    LatchEnabled();
    CHECK(Enabled());

    Settings::values.save_states.SetValue(false);
    LatchEnabled();
    CHECK(Enabled() == AnySaveStateSwitchSet());
}
