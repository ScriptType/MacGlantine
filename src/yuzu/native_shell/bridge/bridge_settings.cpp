// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Settings (eg_bridge.h, "Settings"): Common::Nx2Switches as JSON.

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>

#include <fmt/format.h>

#include "audio_core/sink/sink_details.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/nx2_switches.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "common/settings_common.h"
#include "common/settings_input.h"
#include "core/core.h"
#include "core/hle/service/acc/profile_manager.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "frontend_common/setting_labels.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/native_shell.h"

namespace {

namespace Sw = Common::Nx2Switches;
using NativeShell::GetHost;
using NativeShell::Bridge::Dup;
using NativeShell::Bridge::DupJson;
using NativeShell::Bridge::Queue;
using NativeShell::Bridge::Str;

const char* Name(Sw::SwitchKind kind) {
    switch (kind) {
    case Sw::SwitchKind::Env:
        return "env";
    case Sw::SwitchKind::Setting:
        return "setting";
    case Sw::SwitchKind::UiSetting:
        return "ui_setting";
    }
    return "";
}

const char* Name(Sw::SwitchType type) {
    switch (type) {
    case Sw::SwitchType::Bool:
        return "bool";
    case Sw::SwitchType::Presence:
        return "presence";
    case Sw::SwitchType::Int:
        return "int";
    case Sw::SwitchType::Float:
        return "float";
    case Sw::SwitchType::Enum:
        return "enum";
    case Sw::SwitchType::Flags:
        return "flags";
    case Sw::SwitchType::String:
        return "string";
    case Sw::SwitchType::Path:
        return "path";
    case Sw::SwitchType::Setting:
        return "setting";
    }
    return "";
}

const char* Name(Sw::SwitchTier tier) {
    switch (tier) {
    case Sw::SwitchTier::User:
        return "user";
    case Sw::SwitchTier::Advanced:
        return "advanced";
    case Sw::SwitchTier::Developer:
        return "developer";
    case Sw::SwitchTier::Test:
        return "test";
    }
    return "";
}

const char* Name(Sw::SwitchPane pane) {
    switch (pane) {
    case Sw::SwitchPane::General:
        return "general";
    case Sw::SwitchPane::System:
        return "system";
    case Sw::SwitchPane::Graphics:
        return "graphics";
    case Sw::SwitchPane::Input:
        return "input";
    case Sw::SwitchPane::Audio:
        return "audio";
    case Sw::SwitchPane::Firmware:
        return "firmware";
    case Sw::SwitchPane::Profiles:
        return "profiles";
    case Sw::SwitchPane::Library:
        return "library";
    case Sw::SwitchPane::Shortcuts:
        return "shortcuts";
    case Sw::SwitchPane::Advanced:
        return "advanced";
    case Sw::SwitchPane::Developer:
        return "developer";
    case Sw::SwitchPane::Overlays:
        return "overlays";
    }
    return "";
}

const char* Name(Sw::ApplyClass apply) {
    switch (apply) {
    case Sw::ApplyClass::Immediately:
        return "immediately";
    case Sw::ApplyClass::NextGameStart:
        return "next_game_start";
    case Sw::ApplyClass::AfterRelaunch:
        return "after_relaunch";
    }
    return "";
}

const char* Name(Sw::SwitchRisk risk) {
    switch (risk) {
    case Sw::SwitchRisk::None:
        return "none";
    case Sw::SwitchRisk::Perf:
        return "perf";
    case Sw::SwitchRisk::Visual:
        return "visual";
    case Sw::SwitchRisk::Correctness:
        return "correctness";
    case Sw::SwitchRisk::Crash:
        return "crash";
    }
    return "";
}

const char* Name(Sw::Source source) {
    switch (source) {
    case Sw::Source::CodeDefault:
        return "code_default";
    case Sw::Source::BundleTemplate:
        return "bundle_template";
    case Sw::Source::BundleDefault:
        return "bundle_default";
    case Sw::Source::UserFile:
        return "user_file";
    case Sw::Source::Environment:
        return "environment";
    case Sw::Source::UserSetting:
        return "user_setting";
    case Sw::Source::GameOverride:
        return "game_override";
    }
    return "";
}

using Options = std::vector<std::pair<std::string, std::string>>; // value, label

/// Enum values in their canonical spelling, for enums the label table (setting_labels) leaves out.
template <typename T>
std::pair<u32, Options> EnumEntry(std::map<std::string_view, std::string_view> labels = {}) {
    Options options;
    for (const auto& [name, value] : Settings::EnumMetadata<T>::Canonicalizations()) {
        const auto label = labels.find(name);
        std::string text{label != labels.end() ? label->second : name};
        if (label == labels.end() && !text.empty()) {
            std::replace(text.begin(), text.end(), '_', ' ');
            text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
        }
        options.emplace_back(std::to_string(static_cast<u32>(value)), std::move(text));
    }
    return {Settings::EnumMetadata<T>::Index(), std::move(options)};
}

/// Picker entries per enum type (Settings::EnumMetadata<T>::Index()): the settings' own labels
/// (frontend_common/setting_labels.h), plus the enums named here.
const std::map<u32, Options>& EnumOptions() {
    static const std::map<u32, Options> table = [] {
        std::map<u32, Options> result;
        for (const auto& [index, entries] : SettingLabels::Enumerations()) {
            Options& options = result[index];
            for (const auto& [value, label] : entries) {
                options.emplace_back(std::to_string(value), label);
            }
        }
        // Said by what the player sees; the technical name follows for those who know it.
        result.insert(EnumEntry<Settings::VSyncMode>(
            {{"Immediate", "Fastest, may tear (Immediate)"},
             {"Mailbox", "Newest frame, no tearing (Mailbox)"},
             {"Fifo", "Smooth, no tearing (FIFO)"},
             {"FifoRelaxed", "Relaxed, tears when late (FIFO Relaxed)"}}));
        result.insert(EnumEntry<Settings::AudioEngine>(
            {{"auto", "Auto"}, {"cubeb", "Cubeb"}, {"sdl3", "SDL3"}, {"null", "Null (silent)"}}));
        result.insert(EnumEntry<Settings::HudPerformance>(
            {{"Off", "Off"},
             {"Fps", "Frame rate"},
             {"FpsFrameTime", "Frame rate and frame time"},
             {"Detailed", "Detailed"}}));
        result.insert(EnumEntry<Settings::HudShaders>(
            {{"Off", "Off"}, {"Dot", "Dot"}, {"Pill", "Pill with count"}, {"Detailed", "Detailed"}}));
        result.insert(EnumEntry<Settings::HudPosition>({{"TopLeft", "Top left"},
                                                        {"Top", "Top"},
                                                        {"TopRight", "Top right"},
                                                        {"Left", "Left"},
                                                        {"Right", "Right"},
                                                        {"BottomLeft", "Bottom left"},
                                                        {"Bottom", "Bottom"},
                                                        {"BottomRight", "Bottom right"}}));
        result.insert(EnumEntry<Settings::HudSize>());
        result.insert(EnumEntry<Settings::GameBarPosition>());
        result.insert(EnumEntry<Settings::StorageReadThrottle>(
            {{"Off", "Off"}, {"Mbps100", "100 MB/s"}, {"Mbps40", "40 MB/s (Switch 1 card)"}}));
        result.insert(EnumEntry<Settings::GpuLogLevel>());
        result.insert(EnumEntry<Settings::TemperatureUnits>());
        return result;
    }();
    return table;
}

nlohmann::json OptionsJson(const Sw::SwitchInfo& info, const Settings::BasicSetting* basic) {
    auto list = nlohmann::json::array();
    const auto add = [&list](std::string value, std::string label) {
        list.push_back({{"value", std::move(value)}, {"label", std::move(label)}});
    };
    if (info.kind == Sw::SwitchKind::Env) {
        if (info.type == Sw::SwitchType::Enum || info.type == Sw::SwitchType::Flags) {
            for (const auto choice : Sw::Choices(info)) {
                add(std::string{choice}, std::string{choice});
            }
        }
        return list;
    }
    if (basic == nullptr) {
        return list;
    }
    if (basic->IsEnum()) {
        const auto& table = EnumOptions();
        if (const auto it = table.find(basic->EnumIndex()); it != table.end()) {
            for (const auto& [value, label] : it->second) {
                add(value, label);
            }
        }
        return list;
    }
    if (info.id == "audio_output_device_id" || info.id == "audio_input_device_id") {
        const bool capture = info.id == "audio_input_device_id";
        add("auto", "Auto");
        for (const auto& device : AudioCore::Sink::GetDeviceListForSink(
                 Settings::values.sink_id.GetValue(true), capture)) {
            if (device != "auto") {
                add(device, device);
            }
        }
    } else if (info.id == "current_user") {
        const auto& profiles = GetHost().System().GetProfileManager();
        for (std::size_t i = 0; i < profiles.GetUserCount(); ++i) {
            Service::Account::ProfileBase base{};
            const auto uuid = profiles.GetUser(i);
            std::string name = fmt::format("User {}", i + 1);
            if (uuid && profiles.GetProfileBase(*uuid, base)) {
                const auto* begin = reinterpret_cast<const char*>(base.username.data());
                name = std::string{begin, strnlen(begin, base.username.size())};
            }
            add(std::to_string(i), name);
        }
    }
    return list;
}

nlohmann::json RowJson(const Sw::SwitchInfo& info) {
    auto choices = nlohmann::json::array();
    for (const auto choice : Sw::Choices(info)) {
        choices.push_back(choice);
    }
    nlohmann::json setting = nullptr;
    const Settings::BasicSetting* basic =
        info.kind != Sw::SwitchKind::Env ? Sw::FindSetting(info) : nullptr;
    if (basic != nullptr) {
        setting = {
            {"type_id", basic->TypeId()},
            {"is_enum", basic->IsEnum()},
            {"ranged", basic->Ranged()},
            {"integral", basic->IsIntegral()},
            {"floating", basic->IsFloatingPoint()},
            {"min", basic->MinVal()},
            {"max", basic->MaxVal()},
            {"default", basic->DefaultToString()},
            {"switchable", basic->Switchable()},
        };
    }
    return {
        {"id", info.id},
        {"kind", Name(info.kind)},
        {"name", info.name},
        {"label", info.label},
        {"description", info.description},
        {"type", Name(info.type)},
        {"choices", std::move(choices)},
        {"min", info.min},
        {"max", info.max},
        {"on", info.on},
        {"off", info.off},
        {"default", info.default_value},
        {"default_text", info.default_text},
        {"shipped", info.shipped},
        {"tier", Name(info.tier)},
        {"pane", Name(info.pane)},
        {"section", info.section},
        {"order", info.order},
        {"subsystem", info.subsystem},
        {"apply", Name(info.apply)},
        {"read", info.read},
        {"risk", Name(info.risk)},
        {"per_game", info.per_game},
        {"quick", info.quick},
        {"system_apply", info.system_apply},
        {"options", OptionsJson(info, basic)},
        {"setting", std::move(setting)},
    };
}

nlohmann::json EffectiveJson(const Sw::SwitchInfo* info, const Sw::Effective& effective) {
    std::string global = effective.value;
    if (info != nullptr && info->kind != Sw::SwitchKind::Env) {
        if (const Settings::BasicSetting* basic = Sw::FindSetting(*info)) {
            global = basic->ToStringGlobal();
        }
    }
    return {
        {"global", std::move(global)},
        {"value", effective.value},
        {"set", effective.set},
        {"source", Name(effective.source)},
        {"locked", effective.locked},
        {"default", effective.default_value},
        {"next", effective.next ? nlohmann::json(*effective.next) : nlohmann::json(nullptr)},
        {"next_set", effective.next_set},
    };
}

void SetError(char** error, const std::string& message) {
    if (error != nullptr) {
        *error = Dup(message);
    }
}

int32_t ResultCode(Sw::ChangeResult result) {
    switch (result) {
    case Sw::ChangeResult::Applied:
        return EG_CHANGE_APPLIED;
    case Sw::ChangeResult::Queued:
        return EG_CHANGE_QUEUED;
    case Sw::ChangeResult::Rejected:
        return EG_CHANGE_REJECTED;
    }
    return EG_CHANGE_REJECTED;
}

/// A change is applied now only when the Host is idle or a game runs normally; while a boot
/// or a stop is under way it queues like during a game, and an orphaned session refuses it.
bool QueueChanges() {
    return !GetHost().Idle();
}

/// Rows that apply at once would touch the core while a boot or stop is under way (or an
/// orphaned core): refused then. Others queue.
bool Refused(const Sw::SwitchInfo& info) {
    if (GetHost().Orphaned()) {
        return true;
    }
    return info.apply == Sw::ApplyClass::Immediately && !GetHost().MayChangeLive(info.id);
}

/// After ChangeSetting: save, push to a running game where the registry says so, tell the shell.
/// `save` false: the caller saves once for a batch.
int32_t Finish(const Sw::SwitchInfo& info, Sw::ChangeResult result, bool save = true) {
    if (result == Sw::ChangeResult::Applied) {
        if (info.system_apply && GetHost().GameRunning() && !GetHost().Busy()) {
            GetHost().ApplySystemSettings();
        }
        if (std::string_view{info.id} == "ui.hide_mouse") {
            GetHost().ApplyHideMouse();
        }
        if (save) {
            GetHost().SaveConfig();
        }
    }
    if (result != Sw::ChangeResult::Rejected) {
        NativeShell::SettingsChanged();
        NativeShell::SessionChanged();
    }
    return ResultCode(result);
}

const char* StyleName(Core::HID::NpadStyleIndex style) {
    using Core::HID::NpadStyleIndex;
    switch (style) {
    case NpadStyleIndex::Fullkey:
        return "Pro Controller";
    case NpadStyleIndex::Handheld:
        return "Handheld";
    case NpadStyleIndex::JoyconDual:
        return "Dual Joy-Cons";
    case NpadStyleIndex::JoyconLeft:
        return "Left Joy-Con";
    case NpadStyleIndex::JoyconRight:
        return "Right Joy-Con";
    case NpadStyleIndex::GameCube:
        return "GameCube Controller";
    case NpadStyleIndex::Pokeball:
        return "Poke Ball Plus";
    case NpadStyleIndex::NES:
        return "NES Controller";
    case NpadStyleIndex::SNES:
        return "SNES Controller";
    case NpadStyleIndex::N64:
        return "N64 Controller";
    case NpadStyleIndex::SegaGenesis:
        return "Sega Genesis";
    default:
        return "None";
    }
}

std::string DeviceName(const Common::ParamPackage& device) {
    const std::string engine = device.Get("engine", "");
    const int port = device.Get("port", 0);
    if (engine == "keyboard") {
        return "Keyboard";
    }
    if (engine == "mouse") {
        return "Mouse";
    }
    if (engine == "sdl") {
        return fmt::format("Controller {}", port + 1);
    }
    if (engine == "joycon") {
        return "Joy-Con";
    }
    if (engine == "gcpad") {
        return "GameCube adapter";
    }
    if (engine == "cemuhookudp") {
        return "UDP (cemuhook)";
    }
    if (engine == "tas") {
        return "TAS";
    }
    return engine;
}

bool IsSpecialGameDir(const std::string& path) {
    return path == "SDMC" || path == "UserNAND" || path == "SysNAND";
}

/// Edits the game folders, then saves the config and rescans. A failed save puts the previous
/// list back (also into the file's in-memory state) and says so.
template <typename Edit>
void EditGameDirs(Edit&& edit) {
    const auto previous = GetHost().GameFolders();
    auto folders = previous;
    if (!edit(folders)) {
        return;
    }
    GetHost().SetGameFolders(folders);
    if (!GetHost().SaveConfigChecked()) {
        GetHost().SetGameFolders(previous);
        GetHost().SaveConfig();
        NativeShell::Message(2, "The configuration could not be saved, so the game folders were "
                                "not changed.");
        NativeShell::SettingsChanged();
        return;
    }
    GetHost().LibraryRefresh();
    NativeShell::SettingsChanged();
}

} // namespace

extern "C" {

char* eg_settings_registry_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& info : Sw::Registry()) {
        list.push_back(RowJson(info));
    }
    return DupJson(list);
}

char* eg_settings_query_json(const char* id) {
    const std::string name = Str(id);
    const auto effective = Sw::Query(name);
    return DupJson(effective ? EffectiveJson(Sw::Find(name), *effective)
                             : nlohmann::json(nullptr));
}

char* eg_settings_query_many_json(const char* ids_json) {
    auto result = nlohmann::json::object();
    const auto ids = nlohmann::json::parse(Str(ids_json), nullptr, false);
    if (ids.is_array()) {
        for (const auto& id : ids) {
            if (!id.is_string()) {
                continue;
            }
            const std::string name = id.get<std::string>();
            if (const auto effective = Sw::Query(name)) {
                result[name] = EffectiveJson(Sw::Find(name), *effective);
            }
        }
    }
    return DupJson(result);
}

bool eg_settings_bool(const char* id) {
    const auto effective = Sw::Query(Str(id));
    return effective && effective->value == "true";
}

int32_t eg_settings_change(const char* id, const char* value) {
    const std::string name = Str(id);
    const Sw::SwitchInfo* info = Sw::Find(name);
    if (info == nullptr || info->kind == Sw::SwitchKind::Env) {
        return EG_CHANGE_REJECTED;
    }
    // Docked mode also reconnects the controllers and tells the guest (and may warn about the
    // handheld controller): Host::SetDocked does all of it, from the event loop.
    if (name == "use_docked_mode") {
        const std::string mode = Str(value);
        if (mode != "0" && mode != "1") {
            return EG_CHANGE_REJECTED;
        }
        if (!GetHost().MayChangeLive("docked mode")) {
            return EG_CHANGE_BUSY;
        }
        NativeShell::Bridge::Queue([docked = mode == "1"] { GetHost().SetDocked(docked); });
        return EG_CHANGE_APPLIED;
    }
    if (Refused(*info)) {
        return EG_CHANGE_BUSY;
    }
    return Finish(*info, Sw::ChangeSetting(name, Str(value), QueueChanges()));
}

namespace {

bool DefaultDocked() {
    return Settings::values.use_docked_mode.DefaultToString() == "1";
}

/// Reset of one Setting row (docked mode: see the callers, it goes through Host::SetDocked).
int32_t ResetRow(const std::string& name, const Sw::SwitchInfo& info, bool save) {
    if (Refused(info)) {
        return EG_CHANGE_BUSY;
    }
    return Finish(info, Sw::ResetSetting(name, QueueChanges()), save);
}

} // namespace

int32_t eg_settings_reset(const char* id) {
    const std::string name = Str(id);
    const Sw::SwitchInfo* info = Sw::Find(name);
    if (info == nullptr || info->kind == Sw::SwitchKind::Env) {
        return EG_CHANGE_REJECTED;
    }
    if (name == "use_docked_mode") {
        if (!GetHost().MayChangeLive("docked mode")) {
            return EG_CHANGE_BUSY;
        }
        NativeShell::Bridge::Queue([docked = DefaultDocked()] { GetHost().SetDocked(docked); });
        return EG_CHANGE_APPLIED;
    }
    return ResetRow(name, *info, true);
}

int32_t eg_settings_reset_many(const char* ids_json) {
    const auto ids = nlohmann::json::parse(Str(ids_json), nullptr, false);
    if (!ids.is_array()) {
        return EG_CHANGE_REJECTED;
    }
    if (GetHost().Orphaned()) {
        return EG_CHANGE_BUSY;
    }
    bool any = false;
    bool docked = false;
    bool refused = false;
    for (const auto& id : ids) {
        if (!id.is_string()) {
            continue;
        }
        const std::string name = id.get<std::string>();
        const Sw::SwitchInfo* info = Sw::Find(name);
        if (info == nullptr || info->kind == Sw::SwitchKind::Env) {
            continue;
        }
        if (name == "use_docked_mode") {
            docked = true;
            continue;
        }
        const int32_t result = ResetRow(name, *info, false);
        refused = refused || result == EG_CHANGE_BUSY;
        any = any || (result != EG_CHANGE_REJECTED && result != EG_CHANGE_BUSY);
    }
    if (docked && GetHost().MayChangeLive("docked mode")) {
        // SetDocked runs from the event loop; the one save of the batch follows it there.
        NativeShell::Bridge::Queue([value = DefaultDocked()] {
            GetHost().SetDocked(value, false);
            GetHost().SaveConfig();
        });
    } else {
        refused = refused || docked;
        if (any) {
            GetHost().SaveConfig(); // One save for the batch
        }
    }
    return refused ? EG_CHANGE_BUSY : EG_CHANGE_APPLIED;
}

char* eg_settings_pending_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& [id, value] : Sw::PendingSettings()) {
        list.push_back({{"id", id}, {"value", value}});
    }
    return DupJson(list);
}

void eg_settings_discard_pending(void) {
    Sw::DiscardPendingSettings();
    NativeShell::SettingsChanged();
}

bool eg_settings_write_user_value(const char* id, const char* value, char** error) {
    std::string message;
    const bool ok = Sw::WriteUserValue(Str(id), Str(value), &message);
    if (!ok) {
        SetError(error, message);
    } else {
        NativeShell::SettingsChanged();
    }
    return ok;
}

bool eg_settings_remove_user_value(const char* id, char** error) {
    std::string message;
    const bool ok = Sw::RemoveUserValue(Str(id), &message);
    if (!ok) {
        SetError(error, message);
    } else {
        NativeShell::SettingsChanged();
    }
    return ok;
}

bool eg_settings_set_user_flag(const char* id, bool on, char** error) {
    std::string message;
    const bool ok = Sw::SetUserFlag(Str(id), on, &message);
    if (!ok) {
        SetError(error, message);
    } else {
        NativeShell::SettingsChanged();
    }
    return ok;
}

bool eg_settings_relaunch_pending(void) {
    return Sw::RelaunchPending();
}

// ---- Per-game values --------------------------------------------------------------------------

namespace {

/// Name of a game's per-game config, as ConfigurePerGame builds it: the title ID, or the file
/// name for a game without one.
std::string GameConfigName(const std::string& path, const std::string& program_id) {
    const u64 title_id = std::strtoull(program_id.c_str(), nullptr, 16);
    return title_id == 0
               ? Common::FS::PathToUTF8String(std::filesystem::path{path}.filename())
               : fmt::format("{:016X}", title_id);
}

bool GameConfigExists(const std::string& name) {
    std::error_code ec;
    return std::filesystem::exists(Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) /
                                       "custom" / (name + ".ini"),
                                   ec);
}

/// A game's per-game config loaded into Settings::values for the lifetime of the object and
/// taken out again at its end (MainWindow::OpenPerGameConfiguration does the same around its
/// dialog). The loaded values are the live ones meanwhile, so it is used only while nothing else
/// reads them: the Host is idle and no library scan runs (GameSettingsFree).
class GameConfigScope {
public:
    explicit GameConfigScope(const std::string& name)
        : players_global{Settings::values.players.UsingGlobal()} {
        Settings::SetConfiguringGlobal(false);
        config = GetHost().OpenGameConfig(name);
    }
    ~GameConfigScope() {
        config.reset();
        Settings::RestoreGlobalState(false);
        Settings::SetConfiguringGlobal(true);
        // The per-game config also read its controllers into the per-game player set and made
        // that the one in use; RestoreGlobalState does not cover it.
        Settings::values.players.SetGlobal(players_global);
        if (!players_global) {
            // The per-game set was in use before and now holds this game's: bring the devices
            // in line with it.
            GetHost().System().HIDCore().ReloadInputDevices();
        }
    }
    GameConfigScope(const GameConfigScope&) = delete;
    GameConfigScope& operator=(const GameConfigScope&) = delete;

    /// False when the file could not be written.
    bool Save() {
        return config->Save();
    }

private:
    bool players_global;
    std::unique_ptr<NativeShell::GameConfig> config;
};

/// Nothing else reads the live settings now: no game, no boot, and no library scan (its worker
/// reads them on its own thread, e.g. the language for a game's name and icon).
bool GameSettingsFree() {
    return GetHost().Idle() && !GetHost().LibraryScanning();
}

/// The row's Setting when it can differ per game, else nullptr.
Settings::BasicSetting* PerGameSetting(const Sw::SwitchInfo& info) {
    if (!info.per_game || info.kind != Sw::SwitchKind::Setting) {
        return nullptr;
    }
    Settings::BasicSetting* basic = Sw::FindSetting(info);
    return basic != nullptr && basic->Switchable() ? basic : nullptr;
}

} // namespace

char* eg_game_settings_json(const char* path, const char* program_id) {
    if (!GameSettingsFree()) {
        return Dup("null");
    }
    const std::string name = GameConfigName(Str(path), Str(program_id));
    auto result = nlohmann::json::object();
    // No file: nothing is the game's own (and reading must not create one).
    const bool exists = GameConfigExists(name);
    std::unique_ptr<GameConfigScope> scope;
    if (exists) {
        scope = std::make_unique<GameConfigScope>(name);
    }
    for (const auto& info : Sw::Registry()) {
        if (const Settings::BasicSetting* basic = PerGameSetting(info)) {
            result[info.id] = {{"custom", exists && !basic->UsingGlobal()},
                               {"value", exists ? basic->ToString() : basic->ToStringGlobal()},
                               {"global", basic->ToStringGlobal()}};
        }
    }
    return DupJson(result);
}

int32_t eg_game_settings_change(const char* path, const char* program_id, const char* id,
                                const char* value) {
    if (!GameSettingsFree()) {
        return EG_CHANGE_BUSY;
    }
    const Sw::SwitchInfo* info = Sw::Find(Str(id));
    if (info == nullptr || PerGameSetting(*info) == nullptr) {
        return EG_CHANGE_REJECTED;
    }
    if (value != nullptr && !PerGameSetting(*info)->AcceptsString(Str(value))) {
        return EG_CHANGE_REJECTED;
    }
    const std::string name = GameConfigName(Str(path), Str(program_id));
    if (value == nullptr && !GameConfigExists(name)) {
        return EG_CHANGE_APPLIED; // nothing of its own to take away
    }
    {
        GameConfigScope scope{name};
        Settings::BasicSetting* basic = PerGameSetting(*info);
        if (value == nullptr) {
            basic->SetGlobal(true);
        } else {
            basic->SetGlobal(false);
            basic->LoadString(Str(value));
        }
        if (!scope.Save()) {
            LOG_ERROR(Frontend, "native shell: per-game config {} could not be written", name);
            return EG_CHANGE_REJECTED;
        }
    }
    LOG_INFO(Frontend, "native shell: per-game {} {} = {}", name, info->id,
             value != nullptr ? value : "(same as all games)");
    return EG_CHANGE_APPLIED;
}

char* eg_settings_game_folders_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& dir : GetHost().GameFolders()) {
        if (!IsSpecialGameDir(dir.path)) {
            list.push_back({{"path", dir.path}, {"deep_scan", dir.deep_scan}});
        }
    }
    return DupJson(list);
}

void eg_settings_remove_game_folder(const char* path) {
    Queue([path = Str(path)] {
        EditGameDirs([&](std::vector<NativeShell::GameFolder>& dirs) {
            return std::erase_if(dirs, [&](const NativeShell::GameFolder& dir) {
                       return dir.path == path;
                   }) > 0;
        });
    });
}

void eg_settings_set_game_folder_deep(const char* path, bool deep_scan) {
    Queue([path = Str(path), deep_scan] {
        EditGameDirs([&](std::vector<NativeShell::GameFolder>& dirs) {
            bool changed = false;
            for (auto& dir : dirs) {
                if (dir.path == path && dir.deep_scan != deep_scan) {
                    dir.deep_scan = deep_scan;
                    changed = true;
                }
            }
            return changed;
        });
    });
}

char* eg_settings_players_json(void) {
    using Core::HID::NpadIdType;
    auto list = nlohmann::json::array();
    auto& hid = GetHost().System().HIDCore();
    constexpr std::array ids{NpadIdType::Player1, NpadIdType::Player2, NpadIdType::Player3,
                             NpadIdType::Player4, NpadIdType::Player5, NpadIdType::Player6,
                             NpadIdType::Player7, NpadIdType::Player8, NpadIdType::Handheld};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto* controller = hid.GetEmulatedController(ids[i]);
        if (controller == nullptr) {
            continue;
        }
        auto devices = nlohmann::json::array();
        for (const auto& device : controller->GetMappedDevices()) {
            const std::string name = DeviceName(device);
            if (std::find(devices.begin(), devices.end(), name) == devices.end()) {
                devices.push_back(name);
            }
        }
        list.push_back({
            {"index", i},
            {"name", ids[i] == NpadIdType::Handheld ? std::string{"Handheld"}
                                                    : fmt::format("Player {}", i + 1)},
            {"connected", controller->IsConnected(true)},
            {"type", StyleName(controller->GetNpadStyleIndex(true))},
            {"devices", std::move(devices)},
        });
    }
    return DupJson(list);
}

char* eg_settings_hotkeys_json(void) {
    auto list = nlohmann::json::array();
    for (const auto& hotkey : GetHost().Hotkeys()) {
        list.push_back(
            {{"group", hotkey.group}, {"name", hotkey.name}, {"controller", hotkey.controller}});
    }
    return DupJson(list);
}

void eg_settings_set_controller_hotkey(const char* name, const char* buttons) {
    GetHost().SetControllerHotkey(Str(name), Str(buttons));
}

char* eg_settings_build_info_json(void) {
    auto list = nlohmann::json::array();
    const auto add = [&list](std::string_view group, std::string_view name, std::string value) {
        list.push_back({{"group", group}, {"name", name}, {"value", std::move(value)}});
    };
    const auto yes = [](bool on) { return std::string{on ? "on" : "off"}; };
    add("Build", "Version", Common::g_build_version);
    add("Build", "Build name", Common::g_build_fullname);
    add("Build", "Revision", Common::g_scm_rev);
    add("Build", "Branch", Common::g_scm_branch);
    add("Build", "Description", Common::g_scm_desc);
    add("Build", "Build date", Common::g_build_date);
    add("Build", "Compiler", Common::g_compiler_id);
#ifdef __MAC_OS_X_VERSION_MIN_REQUIRED
    add("Build", "Deployment target", fmt::format("macOS {}.{}", __MAC_OS_X_VERSION_MIN_REQUIRED / 10000,
                                                  __MAC_OS_X_VERSION_MIN_REQUIRED / 100 % 100));
#endif
#ifdef NDEBUG
    add("Build", "Assertions", "off (release)");
#else
    add("Build", "Assertions", "on (debug)");
#endif
#ifdef USE_DISCORD_PRESENCE
    add("Options", "Discord presence", yes(true));
#else
    add("Options", "Discord presence", yes(false));
#endif
#ifdef ENABLE_UPDATE_CHECKER
    add("Options", "Update checker", yes(true));
#else
    add("Options", "Update checker", yes(false));
#endif
#ifdef YUZU_CRASH_DUMPS
    add("Options", "Crash dumps", yes(true));
#else
    add("Options", "Crash dumps", yes(false));
#endif
    const auto file = [&](std::string_view name, const std::filesystem::path& path) {
        std::error_code ec;
        const bool exists = !path.empty() && std::filesystem::exists(path, ec);
        add("Switch files", name,
            path.empty() ? std::string{"-"}
                         : fmt::format("{} ({})", path.string(), exists ? "present" : "absent"));
    };
    file("User file", Sw::UserFilePath());
    file("Bundle defaults", Sw::BundleDefaultFilePath());
    file("Bundle template", Sw::BundleTemplateFilePath());
    std::size_t from_files = 0;
    for (const auto& origin : Sw::FileOriginated()) {
        (void)origin;
        ++from_files;
    }
    add("Switch files", "Variables set from the files at start", std::to_string(from_files));
    return DupJson(list);
}

} // extern "C"

extern "C" char* eg_settings_ui_script(void) {
    // Registry row EDEN_NX2_UI_SCRIPT (test tier): scripted UI checks of the native shell.
    const char* path = std::getenv("EDEN_NX2_UI_SCRIPT");
    return NativeShell::Bridge::Dup(path != nullptr ? path : "");
}

extern "C" uint64_t eg_settings_ui_script_next(void) {
    return NativeShell::UiScriptNext();
}

extern "C" void eg_settings_set_ui_script_next(uint64_t step) {
    NativeShell::SetUiScriptNext(step);
}

namespace NativeShell {

namespace {
u64 g_ui_script_next{};
}

u64 UiScriptNext() {
    return g_ui_script_next;
}

void SetUiScriptNext(u64 step) {
    g_ui_script_next = step;
}

} // namespace NativeShell
