// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Controllers (eg_bridge.h, "Controllers"): the players, their controller types and devices, and
// the mapping of every button, stick direction and motion input. No UI toolkit: only the HID
// core and the input subsystem.
//
// An editing turn (eg_input_begin .. eg_input_end) puts every emulated controller into
// configuration mode, as the controller applet does: a running game reads neutral pads while the
// mapping is changed. Changes apply to the live controllers at once; "keep" stores them in the
// settings and saves the config, otherwise the mapping the turn started with comes back.
//
// Seats (ui.auto_seat, "Assign controllers automatically"): a controller that no player uses gets
// the first free seat (player 1 while it is on the keyboard, else the first player that is off)
// with the mapping last kept for that model of controller (controller_maps.json, by vendor and
// product without the bus), else its driver's default. A seat whose controller comes back on
// another bus or port (USB <-> Bluetooth) keeps it. Player 1 goes back to the keyboard when its
// controller is gone.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/fs/file.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/param_package.h"
#include "common/settings.h"
#include "common/settings_input.h"
#include "core/core.h"
#include "frontend_common/key_codes.h"
#include "frontend_common/shell_settings.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "hid_core/hid_util.h"
#include "input_common/drivers/keyboard.h"
#include "input_common/main.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/bridge/eg_shell.h"
#include "yuzu/native_shell/native_shell.h"

namespace {

using Common::ParamPackage;
using Core::HID::EmulatedController;
using Core::HID::NpadIdType;
using Core::HID::NpadStyleIndex;
using NativeShell::GetHost;
using NativeShell::Bridge::DupJson;
using NativeShell::Bridge::Str;

constexpr int NumPlayers = 8;
constexpr std::array<const char*, 4> directions{"up", "down", "left", "right"};

struct ButtonRow {
    Settings::NativeButton::Values id;
    const char* name;
    const char* group;
};

// In the order the pane lists them.
constexpr ButtonRow button_rows[] = {
    {Settings::NativeButton::A, "A", "Face buttons"},
    {Settings::NativeButton::B, "B", "Face buttons"},
    {Settings::NativeButton::X, "X", "Face buttons"},
    {Settings::NativeButton::Y, "Y", "Face buttons"},
    {Settings::NativeButton::DUp, "Up", "Direction pad"},
    {Settings::NativeButton::DDown, "Down", "Direction pad"},
    {Settings::NativeButton::DLeft, "Left", "Direction pad"},
    {Settings::NativeButton::DRight, "Right", "Direction pad"},
    {Settings::NativeButton::L, "L", "Shoulder buttons"},
    {Settings::NativeButton::R, "R", "Shoulder buttons"},
    {Settings::NativeButton::ZL, "ZL", "Shoulder buttons"},
    {Settings::NativeButton::ZR, "ZR", "Shoulder buttons"},
    {Settings::NativeButton::Plus, "Plus", "System buttons"},
    {Settings::NativeButton::Minus, "Minus", "System buttons"},
    {Settings::NativeButton::Home, "Home", "System buttons"},
    {Settings::NativeButton::Screenshot, "Capture", "System buttons"},
    {Settings::NativeButton::SLLeft, "SL (left Joy-Con)", "Joy-Con side buttons"},
    {Settings::NativeButton::SRLeft, "SR (left Joy-Con)", "Joy-Con side buttons"},
    {Settings::NativeButton::SLRight, "SL (right Joy-Con)", "Joy-Con side buttons"},
    {Settings::NativeButton::SRRight, "SR (right Joy-Con)", "Joy-Con side buttons"},
};

struct TypeRow {
    NpadStyleIndex style;
    const char* value;
    const char* label;
};

constexpr TypeRow type_rows[] = {
    {NpadStyleIndex::Fullkey, "pro", "Pro Controller"},
    {NpadStyleIndex::JoyconDual, "joycon_dual", "Dual Joy-Cons"},
    {NpadStyleIndex::JoyconLeft, "joycon_left", "Left Joy-Con"},
    {NpadStyleIndex::JoyconRight, "joycon_right", "Right Joy-Con"},
    {NpadStyleIndex::Handheld, "handheld", "Handheld"},
    {NpadStyleIndex::GameCube, "gamecube", "GameCube Controller"},
};

Core::HID::HIDCore& Hid() {
    return GetHost().System().HIDCore();
}

InputCommon::InputSubsystem& Input() {
    return GetHost().Input();
}

/// The controller a player's mapping lives in: player 1 uses the handheld one while its type is
/// Handheld (as the console does; HIDCore::GetPlayerOneSeat).
EmulatedController* Pad(int player) {
    if (player < 0 || player >= NumPlayers) {
        return nullptr;
    }
    auto& hid = Hid();
    if (player == 0) {
        return hid.GetPlayerOneSeat(true);
    }
    return hid.GetEmulatedControllerByIndex(static_cast<std::size_t>(player));
}

/// The settings slot of a player's seat (the handheld seat has its own, 8): where its vibration
/// is stored and read.
std::size_t Slot(int player) {
    return Service::HID::NpadIdTypeToIndex(Pad(player)->GetNpadIdType());
}

/// Every controller an editing turn holds (the eight players and the handheld).
std::vector<EmulatedController*> AllPads() {
    std::vector<EmulatedController*> pads;
    auto& hid = Hid();
    for (int i = 0; i < NumPlayers; ++i) {
        pads.push_back(hid.GetEmulatedControllerByIndex(static_cast<std::size_t>(i)));
    }
    pads.push_back(hid.GetEmulatedController(NpadIdType::Handheld));
    return pads;
}

bool editing = false;

struct Vibration {
    bool enabled;
    int strength;
};
/// The seats' vibration settings when the turn began (they live in the settings, not in the
/// controllers, so giving the turn's changes back has to put them back by hand). The players
/// and the handheld seat (slot 8).
constexpr std::size_t NumSlots = NumPlayers + 1;
std::array<Vibration, NumSlots> vibration_before{};

void RememberVibration() {
    const auto& players = Settings::values.players.GetValue();
    for (std::size_t i = 0; i < NumSlots; ++i) {
        vibration_before[i] = {players[i].vibration_enabled, players[i].vibration_strength};
    }
}

void RestoreVibration() {
    auto& players = Settings::values.players.GetValue();
    for (std::size_t i = 0; i < NumSlots; ++i) {
        players[i].vibration_enabled = vibration_before[i].enabled;
        players[i].vibration_strength = vibration_before[i].strength;
    }
}

const char* DirectionName(const std::string& direction) {
    return direction == "left"    ? "Left"
           : direction == "right" ? "Right"
           : direction == "up"    ? "Up"
           : direction == "down"  ? "Down"
                                  : "";
}

const char* CommonButtonName(Common::Input::ButtonNames name) {
    using Common::Input::ButtonNames;
    switch (name) {
    case ButtonNames::ButtonLeft:
        return "Left";
    case ButtonNames::ButtonRight:
        return "Right";
    case ButtonNames::ButtonDown:
        return "Down";
    case ButtonNames::ButtonUp:
        return "Up";
    case ButtonNames::TriggerZ:
        return "Z";
    case ButtonNames::TriggerR:
        return "R";
    case ButtonNames::TriggerL:
        return "L";
    case ButtonNames::TriggerZR:
        return "ZR";
    case ButtonNames::TriggerZL:
        return "ZL";
    case ButtonNames::TriggerSR:
        return "SR";
    case ButtonNames::TriggerSL:
        return "SL";
    case ButtonNames::ButtonStickL:
        return "Stick L";
    case ButtonNames::ButtonStickR:
        return "Stick R";
    case ButtonNames::ButtonA:
        return "A";
    case ButtonNames::ButtonB:
        return "B";
    case ButtonNames::ButtonX:
        return "X";
    case ButtonNames::ButtonY:
        return "Y";
    case ButtonNames::ButtonStart:
        return "Start";
    case ButtonNames::ButtonPlus:
        return "Plus";
    case ButtonNames::ButtonMinus:
        return "Minus";
    case ButtonNames::ButtonHome:
        return "Home";
    case ButtonNames::ButtonCapture:
        return "Capture";
    case ButtonNames::L1:
        return "L1";
    case ButtonNames::L2:
        return "L2";
    case ButtonNames::L3:
        return "L3";
    case ButtonNames::R1:
        return "R1";
    case ButtonNames::R2:
        return "R2";
    case ButtonNames::R3:
        return "R3";
    case ButtonNames::Circle:
        return "Circle";
    case ButtonNames::Cross:
        return "Cross";
    case ButtonNames::Square:
        return "Square";
    case ButtonNames::Triangle:
        return "Triangle";
    case ButtonNames::Share:
        return "Share";
    case ButtonNames::Options:
        return "Options";
    case ButtonNames::Home:
        return "Home";
    case ButtonNames::Touch:
        return "Touch";
    case ButtonNames::ButtonMouseWheel:
        return "Wheel";
    case ButtonNames::ButtonBackward:
        return "Backward";
    case ButtonNames::ButtonForward:
        return "Forward";
    case ButtonNames::ButtonTask:
        return "Task";
    case ButtonNames::ButtonExtra:
        return "Extra";
    default:
        return "";
    }
}

/// What a button is mapped to, in words ("" = not set).
std::string ButtonText(const ParamPackage& param) {
    if (!param.Has("engine")) {
        return {};
    }
    if (param.Get("engine", "") == "keyboard") {
        return KeyCodes::Name(param.Get("code", 0));
    }
    const auto common = Input().GetButtonName(param);
    if (common == Common::Input::ButtonNames::Invalid) {
        return "Unknown input";
    }
    if (common == Common::Input::ButtonNames::Engine) {
        return param.Get("engine", "");
    }
    std::string name;
    if (common == Common::Input::ButtonNames::Value) {
        if (param.Has("hat")) {
            return fmt::format("Hat {}", DirectionName(param.Get("direction", "")));
        }
        if (param.Has("axis")) {
            return fmt::format("Axis {}{}", param.Get("axis", ""),
                               param.Get("invert", "+") == "-" ? "-" : "+");
        }
        if (param.Has("axis_x") && param.Has("axis_y") && param.Has("axis_z")) {
            return fmt::format("Axes {}, {}, {}", param.Get("axis_x", ""), param.Get("axis_y", ""),
                               param.Get("axis_z", ""));
        }
        if (param.Has("motion")) {
            return fmt::format("Motion {}", param.Get("motion", ""));
        }
        if (param.Has("button")) {
            return fmt::format("Button {}", param.Get("button", ""));
        }
        return "Unknown input";
    }
    name = CommonButtonName(common);
    if (param.Has("hat")) {
        return fmt::format("Hat {}", name);
    }
    if (param.Has("axis")) {
        return fmt::format("Axis {}", name);
    }
    if (param.Has("motion")) {
        return fmt::format("Motion {}", name);
    }
    if (param.Has("button")) {
        return name.empty() ? std::string{"Button"} : name;
    }
    return "Unknown input";
}

/// What one direction of a stick is mapped to ("" = not set).
std::string StickText(const ParamPackage& param, const std::string& direction) {
    if (!param.Has("engine")) {
        return {};
    }
    if (param.Get("engine", "") == "analog_from_button") {
        return ButtonText(ParamPackage{param.Get(direction, "")});
    }
    if (!param.Has("axis_x") || !param.Has("axis_y")) {
        return "Unknown input";
    }
    const bool invert_x = param.Get("invert_x", "+") == "-";
    const bool invert_y = param.Get("invert_y", "+") == "-";
    if (direction == "left") {
        return fmt::format("Axis {}{}", param.Get("axis_x", ""), invert_x ? "+" : "-");
    }
    if (direction == "right") {
        return fmt::format("Axis {}{}", param.Get("axis_x", ""), invert_x ? "-" : "+");
    }
    if (direction == "up") {
        return fmt::format("Axis {}{}", param.Get("axis_y", ""), invert_y ? "-" : "+");
    }
    if (direction == "down") {
        return fmt::format("Axis {}{}", param.Get("axis_y", ""), invert_y ? "+" : "-");
    }
    return {};
}

/// Puts a polled input into a stick: a whole stick replaces the mapping, a button becomes one
/// direction of a stick made of buttons.
void SetStickDirection(const ParamPackage& input, ParamPackage& stick, const std::string& part) {
    if (input.Has("axis_x") && input.Has("axis_y")) {
        stick = input;
        return;
    }
    if (!stick.Has("engine") || stick.Has("axis_x") || stick.Has("axis_y")) {
        stick = ParamPackage{{"engine", "analog_from_button"}};
    }
    stick.Set(part, input.Serialize());
}

/// Where on a controller a bound input sits ("south", "l1", "up", ...; "" = not known). The
/// device's own default mapping is by position, so the Switch button that maps to the same
/// input by default names the place: the shell draws that controller's symbol for it.
std::string Element(const ParamPackage& bound, const InputCommon::ButtonMapping& defaults) {
    if (!bound.Has("engine")) {
        return {};
    }
    const auto same = [&bound](const ParamPackage& other) {
        if (other.Get("engine", "") != bound.Get("engine", "") ||
            other.Get("guid", "") != bound.Get("guid", "") ||
            other.Get("port", 0) != bound.Get("port", 0)) {
            return false;
        }
        for (const char* key : {"button", "hat", "direction", "axis"}) {
            if (other.Has(key) != bound.Has(key) || other.Get(key, "") != bound.Get(key, "")) {
                return false;
            }
        }
        return true;
    };
    using Settings::NativeButton::Values;
    static constexpr std::pair<Values, const char*> places[] = {
        {Values::A, "east"},      {Values::B, "south"},    {Values::X, "north"},
        {Values::Y, "west"},      {Values::L, "l1"},       {Values::R, "r1"},
        {Values::ZL, "l2"},       {Values::ZR, "r2"},      {Values::LStick, "l3"},
        {Values::RStick, "r3"},   {Values::Plus, "menu"},  {Values::Minus, "options"},
        {Values::Home, "home"},   {Values::DUp, "up"},     {Values::DDown, "down"},
        {Values::DLeft, "left"},  {Values::DRight, "right"},
    };
    for (const auto& [button, place] : places) {
        if (const auto it = defaults.find(button); it != defaults.end() && same(it->second)) {
            return place;
        }
    }
    return {};
}

bool IsKeyboardOrMouse(const std::string& engine) {
    return engine == "keyboard" || engine == "mouse";
}

/// A device as the shell names it (stable while the device stays: the list's order is not).
std::string Token(const ParamPackage& device) {
    return fmt::format("{}/{}/{}/{}", device.Get("engine", ""), device.Get("guid", ""),
                       device.Get("port", 0), device.Get("guid2", ""));
}

/// The entry of the device list a player's mapping uses (0 = "Any": none or several).
int DeviceIndex(const EmulatedController& pad, const std::vector<ParamPackage>& devices) {
    const auto mapped = pad.GetMappedDevices();
    if (mapped.empty() || mapped.size() > 2) {
        return 0;
    }
    const auto find = [&devices](auto&& match) {
        const auto it = std::find_if(devices.begin(), devices.end(), match);
        return it != devices.end() ? static_cast<int>(std::distance(devices.begin(), it)) : 0;
    };
    const std::string engine = mapped[0].Get("engine", "");
    const std::string guid = mapped[0].Get("guid", "");
    const int port = mapped[0].Get("port", 0);
    if (mapped.size() == 1) {
        const int pad_number = mapped[0].Get("pad", 0);
        return find([&](const ParamPackage& device) {
            return device.Get("engine", "") == engine && device.Get("guid", "") == guid &&
                   device.Get("port", 0) == port && device.Get("pad", 0) == pad_number;
        });
    }
    const std::string engine_2 = mapped[1].Get("engine", "");
    if (IsKeyboardOrMouse(engine) && IsKeyboardOrMouse(engine_2)) {
        return find([](const ParamPackage& device) { return device.Get("engine", "") == "mouse"; });
    }
    if (engine != engine_2 || port != mapped[1].Get("port", 0)) {
        return 0;
    }
    const std::string guid_2 = mapped[1].Get("guid", "");
    return find([&](const ParamPackage& device) {
        const bool guids = (device.Get("guid", "") == guid && device.Get("guid2", "") == guid_2) ||
                           (device.Get("guid", "") == guid_2 && device.Get("guid2", "") == guid);
        return device.Get("engine", "") == engine && guids && device.Get("port", 0) == port;
    });
}

nlohmann::json PlayerJson(int player, const std::vector<ParamPackage>& devices) {
    const EmulatedController& pad = *Pad(player);
    const NpadStyleIndex style = pad.GetNpadStyleIndex(true);
    const auto supported = Hid().GetSupportedStyleTag();
    auto types = nlohmann::json::array();
    std::string type = "pro";
    for (const TypeRow& row : type_rows) {
        const bool offered = row.style == NpadStyleIndex::Fullkey       ? supported.fullkey == 1
                             : row.style == NpadStyleIndex::JoyconDual  ? supported.joycon_dual == 1
                             : row.style == NpadStyleIndex::JoyconLeft  ? supported.joycon_left == 1
                             : row.style == NpadStyleIndex::JoyconRight ? supported.joycon_right == 1
                             : row.style == NpadStyleIndex::Handheld
                                   ? player == 0 && supported.handheld == 1
                                   : supported.gamecube == 1;
        if (offered || row.style == style) {
            types.push_back({{"value", row.value}, {"label", row.label}});
        }
        if (row.style == style) {
            type = row.value;
        }
    }
    // The player's own device (when it is one controller) says where its buttons sit.
    const int device = DeviceIndex(pad, devices);
    InputCommon::ButtonMapping defaults;
    if (device > 0 && !IsKeyboardOrMouse(devices[static_cast<std::size_t>(device)].Get("engine", ""))) {
        defaults = Input().GetButtonMappingForDevice(devices[static_cast<std::size_t>(device)]);
    }
    auto buttons = nlohmann::json::array();
    for (const ButtonRow& row : button_rows) {
        const ParamPackage param = pad.GetButtonParam(row.id);
        buttons.push_back({{"id", static_cast<int>(row.id)},
                           {"name", row.name},
                           {"group", row.group},
                           {"binding", ButtonText(param)},
                           {"element", Element(param, defaults)}});
    }
    auto sticks = nlohmann::json::array();
    for (int id = 0; id < Settings::NativeAnalog::NumAnalogs; ++id) {
        const ParamPackage param = pad.GetStickParam(static_cast<std::size_t>(id));
        const bool axis = Input().IsController(param);
        nlohmann::json stick{
            {"id", id},
            {"name", id == Settings::NativeAnalog::LStick ? "Left stick" : "Right stick"},
            {"axis", axis},
            {"press", ButtonText(pad.GetButtonParam(id == Settings::NativeAnalog::LStick
                                                        ? Settings::NativeButton::LStick
                                                        : Settings::NativeButton::RStick))},
            {"press_element",
             Element(pad.GetButtonParam(id == Settings::NativeAnalog::LStick
                                            ? Settings::NativeButton::LStick
                                            : Settings::NativeButton::RStick),
                     defaults)},
            {"modifier", axis ? std::string{}
                              : ButtonText(ParamPackage{param.Get("modifier", "")})},
            {"deadzone", static_cast<int>(param.Get("deadzone", 0.15f) * 100.0f + 0.5f)},
            {"range", static_cast<int>(param.Get("range", 0.95f) * 100.0f + 0.5f)},
            {"modifier_scale", static_cast<int>(param.Get("modifier_scale", 0.5f) * 100.0f + 0.5f)},
        };
        for (const char* direction : directions) {
            stick[direction] = StickText(param, direction);
        }
        sticks.push_back(std::move(stick));
    }
    auto motions = nlohmann::json::array();
    for (int id = 0; id < Settings::NativeMotion::NumMotions; ++id) {
        motions.push_back(
            {{"id", id},
             {"name", id == 0 ? "Motion (left)" : "Motion (right)"},
             {"binding", ButtonText(pad.GetMotionParam(static_cast<std::size_t>(id)))}});
    }
    const auto& stored = Settings::values.players.GetValue()[Slot(player)];
    return {
        {"index", player},
        {"name", fmt::format("Player {}", player + 1)},
        {"connected", pad.IsConnected(true)},
        {"type", type},
        {"types", std::move(types)},
        {"device", device > 0 ? Token(devices[static_cast<std::size_t>(device)]) : std::string{}},
        {"vibration", stored.vibration_enabled},
        {"vibration_strength", stored.vibration_strength},
        {"buttons", std::move(buttons)},
        {"sticks", std::move(sticks)},
        {"motions", std::move(motions)},
    };
}

// ---- Capture (the next input becomes the mapping of one target) ---------------------------------

struct Target {
    enum class Kind { Button, StickDirection, StickModifier, Motion } kind{};
    int id{};
    std::string part; ///< Stick direction
};

/// "button:<id>", "stick:<id>:<up|down|left|right|modifier>", "motion:<id>".
std::optional<Target> ParseTarget(const std::string& text) {
    const auto first = text.find(':');
    if (first == std::string::npos) {
        return std::nullopt;
    }
    const std::string kind = text.substr(0, first);
    const auto second = text.find(':', first + 1);
    int id = 0;
    try {
        id = std::stoi(text.substr(first + 1, second == std::string::npos ? second
                                                                         : second - first - 1));
    } catch (const std::exception&) {
        return std::nullopt;
    }
    if (kind == "button" && id >= 0 && id < Settings::NativeButton::NumButtons) {
        return Target{Target::Kind::Button, id, {}};
    }
    if (kind == "motion" && id >= 0 && id < Settings::NativeMotion::NumMotions) {
        return Target{Target::Kind::Motion, id, {}};
    }
    if (kind == "stick" && id >= 0 && id < Settings::NativeAnalog::NumAnalogs &&
        second != std::string::npos) {
        const std::string part = text.substr(second + 1);
        if (part == "modifier") {
            return Target{Target::Kind::StickModifier, id, part};
        }
        if (std::find(directions.begin(), directions.end(), part) != directions.end()) {
            return Target{Target::Kind::StickDirection, id, part};
        }
    }
    return std::nullopt;
}

struct Capture {
    int player{};
    Target target;
    ParamPackage device; ///< The player's device when the capture began ("any" = every input)
    std::chrono::steady_clock::time_point deadline;
    int key{}; ///< The key handed to the keyboard driver for this capture (0 = none)
};

std::optional<Capture> capture;

/// An input of another device than the player's does not answer (a second pad lying around).
bool Acceptable(const ParamPackage& input, const ParamPackage& device) {
    const std::string wanted = device.Get("engine", "any");
    if (wanted == "any" || input.Has("motion")) {
        return true;
    }
    const std::string engine = input.Get("engine", "");
    if (IsKeyboardOrMouse(wanted)) {
        return IsKeyboardOrMouse(engine);
    }
    return engine == wanted &&
           (input.Get("guid", "") == device.Get("guid", "") ||
            input.Get("guid", "") == device.Get("guid2", "")) &&
           input.Get("port", 0) == device.Get("port", 0);
}

void Apply(const Capture& what, const ParamPackage& input) {
    EmulatedController& pad = *Pad(what.player);
    const auto id = static_cast<std::size_t>(what.target.id);
    switch (what.target.kind) {
    case Target::Kind::Button:
        pad.SetButtonParam(id, input);
        break;
    case Target::Kind::Motion:
        pad.SetMotionParam(id, input);
        break;
    case Target::Kind::StickModifier: {
        ParamPackage stick = pad.GetStickParam(id);
        stick.Set("modifier", input.Serialize());
        pad.SetStickParam(id, stick);
        break;
    }
    case Target::Kind::StickDirection: {
        ParamPackage stick = pad.GetStickParam(id);
        SetStickDirection(input, stick, what.target.part);
        // A stick whose axes the driver reports inverted is turned the right way round.
        if (Input().IsStickInverted(stick)) {
            const char* axis = what.target.id == Settings::NativeAnalog::LStick ? "invert_x"
                                                                                : "invert_y";
            stick.Set(axis, stick.Get(axis, "+") == "-" ? "+" : "-");
        }
        pad.SetStickParam(id, stick);
        break;
    }
    }
}

void EndCapture() {
    if (capture) {
        Input().StopMapping();
        if (capture->key != 0) {
            // The key's release goes to the window, not to the driver.
            Input().GetKeyboard()->ReleaseKey(capture->key);
        }
        capture.reset();
    }
}

/// Maps every button, stick and motion input of a pad to a device's defaults (the keyboard's,
/// the mouse's on top of them, or a controller's own mapping).
void UseDevice(EmulatedController& pad, const ParamPackage& device);

/// Keeps a seat's mapping for its model of controller (when the seat uses one controller).
void Remember(const EmulatedController& pad);
/// Notes which controller (by serial) the seat has.
void NoteSeat(const EmulatedController& pad);
/// Same engine, guid and port.
bool SameDevice(const ParamPackage& input, const ParamPackage& device);
/// Seats every connected controller no player uses (ui.auto_seat).
void SeatAll();
/// Player 1 on a controller that is gone goes back to the keyboard (ui.auto_seat).
void SeatGone();
/// The seat takes the device (a player that had it takes the seat's earlier one).
void GiveTo(EmulatedController& seat, const ParamPackage& device, bool keep);

/// The pad's mapping differs from the one stored in the settings (the turn changed it).
bool MappingChanged(const EmulatedController& pad) {
    const auto& stored =
        Settings::values.players.GetValue()[Service::HID::NpadIdTypeToIndex(pad.GetNpadIdType())];
    for (std::size_t i = 0; i < stored.buttons.size(); ++i) {
        if (pad.GetButtonParam(i).Serialize() != stored.buttons[i]) {
            return true;
        }
    }
    for (std::size_t i = 0; i < stored.analogs.size(); ++i) {
        if (pad.GetStickParam(i).Serialize() != stored.analogs[i]) {
            return true;
        }
    }
    for (std::size_t i = 0; i < stored.motions.size(); ++i) {
        if (pad.GetMotionParam(i).Serialize() != stored.motions[i]) {
            return true;
        }
    }
    return false;
}

void EndTurn(bool keep) {
    EndCapture();
    for (EmulatedController* pad : AllPads()) {
        if (keep) {
            // Only a mapping this turn changed is kept for its model (an untouched pad of the
            // same model must not overwrite it).
            const bool changed = MappingChanged(*pad);
            pad->DisableConfiguration();
            pad->SaveCurrentConfig();
            if (changed) {
                Remember(*pad);
            }
            NoteSeat(*pad);
        } else {
            pad->RestoreConfig();
            pad->DisableConfiguration();
        }
    }
    if (!keep) {
        RestoreVibration();
    }
    editing = false;
}

} // namespace

extern "C" {

bool eg_input_begin(void) {
    if (editing) {
        return true;
    }
    if (!NativeShell::Started() || GetHost().Orphaned() || GetHost().Busy()) {
        return false;
    }
    // The game bar or the controller applet has the pads.
    if (Hid().GetEmulatedController(NpadIdType::Player1)->IsConfiguring()) {
        return false;
    }
    for (EmulatedController* pad : AllPads()) {
        pad->SaveCurrentConfig();
        pad->EnableConfiguration();
    }
    RememberVibration();
    editing = true;
    return true;
}

void eg_input_end(bool keep) {
    if (!editing) {
        return;
    }
    EndTurn(keep);
    if (keep) {
        GetHost().SaveConfig();
    }
    // A controller that came or went while the sheet was open.
    SeatGone();
    SeatAll();
    NativeShell::SettingsChanged();
}

void eg_input_revert(void) {
    if (!editing) {
        return;
    }
    EndCapture();
    // The stored mapping comes back; the turn goes on from it.
    for (EmulatedController* pad : AllPads()) {
        pad->RestoreConfig();
    }
    RestoreVibration();
}

char* eg_input_state_json(void) {
    const auto devices = Input().GetInputDevices();
    auto device_list = nlohmann::json::array();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const std::string engine = devices[i].Get("engine", "");
        device_list.push_back({{"index", i},
                               {"token", i == 0 ? std::string{} : Token(devices[i])},
                               {"name", i == 0 ? std::string{"Any device"}
                                               : devices[i].Get("display", "Unknown")},
                               {"kind", engine == "any"                ? "any"
                                        : IsKeyboardOrMouse(engine) ? "keyboard"
                                                                    : "controller"}});
    }
    auto players = nlohmann::json::array();
    for (int player = 0; player < NumPlayers; ++player) {
        players.push_back(PlayerJson(player, devices));
    }
    return DupJson({{"editing", editing},
                    {"players", std::move(players)},
                    {"devices", std::move(device_list)}});
}

void eg_input_set_connected(int32_t player, bool connected) {
    EmulatedController* pad = Pad(player);
    if (!editing || pad == nullptr) {
        return;
    }
    if (connected) {
        pad->Connect(true);
    } else {
        pad->Disconnect();
    }
}

void eg_input_set_type(int32_t player, const char* value) {
    if (!editing || player < 0 || player >= NumPlayers) {
        return;
    }
    const std::string wanted = Str(value);
    const auto row = std::find_if(std::begin(type_rows), std::end(type_rows),
                                  [&](const TypeRow& type) { return wanted == type.value; });
    if (row == std::end(type_rows)) {
        return;
    }
    auto& hid = Hid();
    if (player == 0) {
        // Player 1 and the handheld controller are one seat: the type decides which is connected.
        auto* player_1 = hid.GetEmulatedController(NpadIdType::Player1);
        auto* handheld = hid.GetEmulatedController(NpadIdType::Handheld);
        const bool connected = Pad(0)->IsConnected(true);
        player_1->SetNpadStyleIndex(row->style);
        handheld->SetNpadStyleIndex(row->style);
        if (connected) {
            if (row->style == NpadStyleIndex::Handheld) {
                player_1->Disconnect();
                handheld->Connect(true);
            } else {
                handheld->Disconnect();
                player_1->Connect(true);
            }
        }
        return;
    }
    hid.GetEmulatedControllerByIndex(static_cast<std::size_t>(player))->SetNpadStyleIndex(row->style);
}

void eg_input_use_device(int32_t player, const char* token) {
    EmulatedController* pad = Pad(player);
    const std::string wanted = Str(token);
    const auto devices = Input().GetInputDevices();
    // "Any device" (the first entry) is no device to take a mapping from.
    const auto device = std::find_if(devices.begin() + (devices.empty() ? 0 : 1), devices.end(),
                                     [&wanted](const ParamPackage& entry) { return Token(entry) == wanted; });
    if (!editing || pad == nullptr || wanted.empty() || device == devices.end()) {
        return;
    }
    EndCapture();
    UseDevice(*pad, *device);
}

bool eg_input_use_pressed(int32_t player, int32_t milliseconds_ago) {
    EmulatedController* pad = Pad(player);
    // The controller whose A made the press the shell saw then (not whichever pad pressed last).
    const ParamPackage device = Input().SouthPressedDevice(milliseconds_ago, 250);
    if (!editing || pad == nullptr || !device.Has("engine")) {
        return false;
    }
    // Not a controller that went away since the press.
    const auto present = Input().GetInputDevices();
    if (std::none_of(present.begin(), present.end(),
                     [&device](const ParamPackage& here) { return SameDevice(here, device); })) {
        return false;
    }
    EndCapture();
    GiveTo(*pad, device, false);
    return true;
}

} // extern "C"

namespace {

void UseDevice(EmulatedController& pad_ref, const ParamPackage& device) {
    EmulatedController* pad = &pad_ref;
    for (const ButtonRow& row : button_rows) {
        pad->SetButtonParam(row.id, {});
    }
    pad->SetButtonParam(Settings::NativeButton::LStick, {});
    pad->SetButtonParam(Settings::NativeButton::RStick, {});
    for (std::size_t id = 0; id < Settings::NativeAnalog::NumAnalogs; ++id) {
        pad->SetStickParam(id, {});
    }
    for (std::size_t id = 0; id < Settings::NativeMotion::NumMotions; ++id) {
        pad->SetMotionParam(id, {});
    }
    const std::string engine = device.Get("engine", "");
    if (IsKeyboardOrMouse(engine)) {
        for (std::size_t id = 0; id < Settings::NativeButton::NumButtons; ++id) {
            pad->SetButtonParam(
                id, ParamPackage{InputCommon::GenerateKeyboardParam(KeyCodes::default_buttons[id])});
        }
        for (std::size_t id = 0; id < Settings::NativeAnalog::NumAnalogs; ++id) {
            ParamPackage stick;
            for (std::size_t part = 0; part < directions.size(); ++part) {
                const ParamPackage key{
                    InputCommon::GenerateKeyboardParam(KeyCodes::default_analogs[id][part])};
                SetStickDirection(key, stick, directions[part]);
            }
            stick.Set("modifier",
                      InputCommon::GenerateKeyboardParam(KeyCodes::default_stick_mod[id]));
            pad->SetStickParam(id, stick);
        }
        for (std::size_t id = 0; id < Settings::NativeMotion::NumMotions; ++id) {
            pad->SetMotionParam(
                id, ParamPackage{InputCommon::GenerateKeyboardParam(KeyCodes::default_motions[id])});
        }
        if (engine == "keyboard") {
            return;
        }
        // The mouse adds what its driver maps on top of the keyboard.
    }
    for (const auto& [id, param] : Input().GetButtonMappingForDevice(device)) {
        pad->SetButtonParam(static_cast<std::size_t>(id), param);
    }
    for (const auto& [id, param] : Input().GetAnalogMappingForDevice(device)) {
        pad->SetStickParam(static_cast<std::size_t>(id), param);
    }
    for (const auto& [id, param] : Input().GetMotionMappingForDevice(device)) {
        pad->SetMotionParam(static_cast<std::size_t>(id), param);
    }
}

} // namespace

extern "C" {

void eg_input_clear(int32_t player, const char* target_text) {
    EmulatedController* pad = Pad(player);
    if (!editing || pad == nullptr) {
        return;
    }
    const auto target = ParseTarget(Str(target_text));
    if (!target) {
        return;
    }
    const auto id = static_cast<std::size_t>(target->id);
    switch (target->kind) {
    case Target::Kind::Button:
        pad->SetButtonParam(id, {});
        break;
    case Target::Kind::Motion:
        pad->SetMotionParam(id, {});
        break;
    case Target::Kind::StickModifier: {
        ParamPackage stick = pad->GetStickParam(id);
        stick.Set("modifier", "");
        pad->SetStickParam(id, stick);
        break;
    }
    case Target::Kind::StickDirection: {
        ParamPackage stick = pad->GetStickParam(id);
        if (stick.Get("engine", "") != "analog_from_button") {
            pad->SetStickParam(id, {}); // A real stick is one mapping
        } else {
            stick.Erase(target->part);
            pad->SetStickParam(id, stick);
        }
        break;
    }
    }
}

void eg_input_set_stick_value(int32_t player, int32_t stick_id, const char* name, int32_t percent) {
    EmulatedController* pad = Pad(player);
    const std::string key = Str(name);
    if (!editing || pad == nullptr || stick_id < 0 || stick_id >= Settings::NativeAnalog::NumAnalogs ||
        (key != "deadzone" && key != "range" && key != "modifier_scale")) {
        return;
    }
    ParamPackage stick = pad->GetStickParam(static_cast<std::size_t>(stick_id));
    if (!stick.Has("engine")) {
        return;
    }
    stick.Set(key, static_cast<float>(std::clamp(percent, 0, 150)) / 100.0f);
    pad->SetStickParam(static_cast<std::size_t>(stick_id), stick);
}

void eg_input_invert_stick(int32_t player, int32_t stick_id, bool vertical) {
    EmulatedController* pad = Pad(player);
    if (!editing || pad == nullptr || stick_id < 0 || stick_id >= Settings::NativeAnalog::NumAnalogs) {
        return;
    }
    ParamPackage stick = pad->GetStickParam(static_cast<std::size_t>(stick_id));
    if (!stick.Has("axis_x") || !stick.Has("axis_y")) {
        return; // A stick made of buttons is turned by mapping its directions
    }
    const char* axis = vertical ? "invert_y" : "invert_x";
    stick.Set(axis, stick.Get(axis, "+") == "-" ? "+" : "-");
    pad->SetStickParam(static_cast<std::size_t>(stick_id), stick);
}

void eg_input_set_vibration(int32_t player, bool enabled, int32_t strength) {
    if (!editing || player < 0 || player >= NumPlayers) {
        return;
    }
    auto& stored = Settings::values.players.GetValue()[Slot(player)];
    stored.vibration_enabled = enabled;
    stored.vibration_strength = std::clamp(strength, 1, 150);
}

bool eg_input_capture_begin(int32_t player, const char* target_text) {
    EmulatedController* pad = Pad(player);
    const auto target = ParseTarget(Str(target_text));
    if (!editing || pad == nullptr || !target) {
        return false;
    }
    EndCapture();
    const auto devices = Input().GetInputDevices();
    const int device = DeviceIndex(*pad, devices);
    capture = Capture{
        .player = player,
        .target = *target,
        .device = devices[static_cast<std::size_t>(device)],
        // As long as the earlier dialog waited.
        .deadline = std::chrono::steady_clock::now() + std::chrono::seconds{4},
    };
    using InputCommon::Polling::InputType;
    Input().BeginMapping(target->kind == Target::Kind::StickDirection ? InputType::Stick
                         : target->kind == Target::Kind::Motion       ? InputType::Motion
                                                                      : InputType::Button);
    return true;
}

int32_t eg_input_capture_poll(void) {
    if (!capture) {
        return EG_CAPTURE_ENDED;
    }
    const ParamPackage input = Input().GetNextInput();
    if (input.Has("engine") && Acceptable(input, capture->device)) {
        const Capture done = *capture;
        EndCapture();
        Apply(done, input);
        return EG_CAPTURE_MAPPED;
    }
    if (std::chrono::steady_clock::now() >= capture->deadline) {
        EndCapture();
        return EG_CAPTURE_ENDED;
    }
    return EG_CAPTURE_WAITING;
}

void eg_input_capture_key(uint16_t virtual_key, uint16_t character) {
    if (!capture) {
        return;
    }
    if (const int code = KeyCodes::FromMacKey(virtual_key, static_cast<char16_t>(character));
        code != 0 && capture->key == 0) {
        capture->key = code;
        Input().GetKeyboard()->PressKey(code);
    }
}

void eg_input_capture_cancel(void) {
    EndCapture();
}

char* eg_input_held_chord(void) {
    // The names controller hotkeys are stored with, in their fixed order.
    using Core::HID::NpadButton;
    static constexpr std::pair<NpadButton, const char*> names[] = {
        {NpadButton::A, "A"},           {NpadButton::B, "B"},
        {NpadButton::X, "X"},           {NpadButton::Y, "Y"},
        {NpadButton::L, "L"},           {NpadButton::R, "R"},
        {NpadButton::ZL, "ZL"},         {NpadButton::ZR, "ZR"},
        {NpadButton::Left, "Dpad_Left"}, {NpadButton::Right, "Dpad_Right"},
        {NpadButton::Up, "Dpad_Up"},     {NpadButton::Down, "Dpad_Down"},
        {NpadButton::StickL, "Left_Stick"}, {NpadButton::StickR, "Right_Stick"},
        {NpadButton::Minus, "Minus"},   {NpadButton::Plus, "Plus"},
    };
    // Hotkeys listen to player 1 (the handheld controller when that is the seat).
    const EmulatedController& pad = *Pad(0);
    const auto held = pad.GetNpadButtons().raw;
    std::string chord;
    const auto add = [&chord](const char* name) {
        if (!chord.empty()) {
            chord += '+';
        }
        chord += name;
    };
    if (pad.GetHomeButtons().home != 0) {
        add("Home");
    }
    if (pad.GetCaptureButtons().capture != 0) {
        add("Screenshot");
    }
    for (const auto& [button, name] : names) {
        if (True(held & button)) {
            add(name);
        }
    }
    return NativeShell::Bridge::Dup(chord);
}

void eg_input_hotkeys_suspend(bool suspended) {
    if (NativeShell::Started()) {
        GetHost().SuspendControllerHotkeys(suspended);
    }
}

} // extern "C"

namespace {

// ---- Seats -----------------------------------------------------------------------------------

/// The parts of a mapping that hold another input inside (a stick made of buttons).
constexpr std::array<const char*, 5> nested{"up", "down", "left", "right", "modifier"};

bool SameDevice(const ParamPackage& input, const ParamPackage& device) {
    return input.Get("engine", "") == device.Get("engine", "") &&
           input.Get("guid", "") == device.Get("guid", "") &&
           input.Get("port", 0) == device.Get("port", 0);
}

/// A controller model without its bus: vendor and product from SDL's GUID (bytes 4-5 and 8-9),
/// so the same controller over USB and Bluetooth has one key. "" for other devices.
std::string DeviceKey(const ParamPackage& device) {
    const std::string guid = device.Get("guid", "");
    if (device.Get("engine", "") != "sdl" || guid.size() != 32) {
        return {};
    }
    return guid.substr(8, 4) + ":" + guid.substr(16, 4);
}

/// The device with its serial number when SDL has one for it (looked up among the connected
/// controllers by guid and port when the package has none).
ParamPackage WithSerial(ParamPackage device) {
    if (!device.Get("serial", "").empty() || device.Get("engine", "") != "sdl") {
        return device;
    }
    for (const ParamPackage& here : Input().GetInputDevices()) {
        if (SameDevice(here, device) && !here.Get("serial", "").empty()) {
            device.Set("serial", here.Get("serial", ""));
            break;
        }
    }
    return device;
}

/// One controller among identical ones: its model key and its serial number ("" without one).
std::string UnitKey(const ParamPackage& device) {
    const std::string key = DeviceKey(device);
    const std::string serial = WithSerial(device).Get("serial", "");
    return key.empty() || serial.empty() ? std::string{} : key + ":" + serial;
}

/// `param` (and the inputs inside it) with the inputs of `from` moved to `to`; `to` empty: with
/// their guid and port taken out (as stored per model).
ParamPackage Retarget(ParamPackage param, const ParamPackage& from, const ParamPackage& to) {
    if (!param.Has("engine")) {
        return param;
    }
    for (const char* part : nested) {
        if (param.Has(part)) {
            const ParamPackage inner = Retarget(ParamPackage{param.Get(part, "")}, from, to);
            param.Set(part, inner.Serialize());
        }
    }
    if (param.Get("engine", "") == from.Get("engine", "") &&
        (from.Get("guid", "").empty() || SameDevice(param, from))) {
        if (to.Has("engine")) {
            param.Set("guid", to.Get("guid", ""));
            param.Set("port", to.Get("port", 0));
        } else {
            param.Erase("guid");
            param.Erase("port");
        }
    }
    return param;
}

bool Holds(const EmulatedController& pad, const ParamPackage& device) {
    const auto mapped = pad.GetMappedDevices();
    return std::any_of(mapped.begin(), mapped.end(),
                       [&device](const ParamPackage& used) { return SameDevice(used, device); });
}

bool KeyboardOnly(const EmulatedController& pad) {
    const auto mapped = pad.GetMappedDevices();
    return std::all_of(mapped.begin(), mapped.end(), [](const ParamPackage& used) {
        return IsKeyboardOrMouse(used.Get("engine", ""));
    });
}

std::filesystem::path MapsPath() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir) / "controller_maps.json";
}

nlohmann::json LoadMaps() {
    auto maps = nlohmann::json::parse(
        Common::FS::ReadStringFromFile(MapsPath(), Common::FS::FileType::TextFile), nullptr, false);
    return maps.is_object() ? maps : nlohmann::json::object();
}

void Remember(const EmulatedController& pad) {
    const auto mapped = pad.GetMappedDevices();
    if (mapped.size() != 1) {
        return;
    }
    const ParamPackage& device = mapped[0];
    // Per controller when SDL tells identical ones apart by serial, else per model.
    const std::string unit = UnitKey(device);
    const std::string key = unit.empty() ? DeviceKey(device) : unit;
    if (key.empty()) {
        return;
    }
    const ParamPackage strip{{"engine", device.Get("engine", "")}};
    nlohmann::json entry{{"buttons", nlohmann::json::array()},
                         {"sticks", nlohmann::json::array()},
                         {"motions", nlohmann::json::array()}};
    for (std::size_t i = 0; i < Settings::NativeButton::NumButtons; ++i) {
        entry["buttons"].push_back(Retarget(pad.GetButtonParam(i), strip, {}).Serialize());
    }
    for (std::size_t i = 0; i < Settings::NativeAnalog::NumAnalogs; ++i) {
        entry["sticks"].push_back(Retarget(pad.GetStickParam(i), strip, {}).Serialize());
    }
    for (std::size_t i = 0; i < Settings::NativeMotion::NumMotions; ++i) {
        entry["motions"].push_back(Retarget(pad.GetMotionParam(i), strip, {}).Serialize());
    }
    auto maps = LoadMaps();
    if (maps.value(key, nlohmann::json{}) == entry) {
        return;
    }
    maps[key] = std::move(entry);
    if (!Common::FS::WriteStringToFile(MapsPath(), Common::FS::FileType::TextFile, maps.dump(1))) {
        LOG_WARNING(Frontend, "controller_maps.json could not be written");
    }
}

/// The mapping kept for this controller (by serial), else for its model, else its driver's
/// default.
void Recall(EmulatedController& pad, const ParamPackage& device) {
    const auto maps = LoadMaps();
    auto it = maps.find(UnitKey(device));
    if (it == maps.end() || !it->is_object()) {
        it = maps.find(DeviceKey(device));
    }
    if (it == maps.end() || !it->is_object()) {
        UseDevice(pad, device);
        return;
    }
    const ParamPackage from{{"engine", device.Get("engine", "")}};
    const auto list = [&](const char* name, std::size_t count, auto set) {
        const auto found = it->find(name);
        const auto values = found != it->end() && found->is_array() ? *found : nlohmann::json::array();
        for (std::size_t i = 0; i < count; ++i) {
            const std::string text = i < values.size() && values[i].is_string() ? values[i].get<std::string>() : "";
            set(i, Retarget(ParamPackage{text}, from, device));
        }
    };
    list("buttons", Settings::NativeButton::NumButtons,
         [&pad](std::size_t i, ParamPackage param) { pad.SetButtonParam(i, std::move(param)); });
    list("sticks", Settings::NativeAnalog::NumAnalogs,
         [&pad](std::size_t i, ParamPackage param) { pad.SetStickParam(i, std::move(param)); });
    list("motions", Settings::NativeMotion::NumMotions,
         [&pad](std::size_t i, ParamPackage param) { pad.SetMotionParam(i, std::move(param)); });
}

/// Moves every input of `from` in the seat's mapping to `to`.
void Rebind(EmulatedController& pad, const ParamPackage& from, const ParamPackage& to) {
    for (std::size_t i = 0; i < Settings::NativeButton::NumButtons; ++i) {
        pad.SetButtonParam(i, Retarget(pad.GetButtonParam(i), from, to));
    }
    for (std::size_t i = 0; i < Settings::NativeAnalog::NumAnalogs; ++i) {
        pad.SetStickParam(i, Retarget(pad.GetStickParam(i), from, to));
    }
    for (std::size_t i = 0; i < Settings::NativeMotion::NumMotions; ++i) {
        pad.SetMotionParam(i, Retarget(pad.GetMotionParam(i), from, to));
    }
}

/// Seats are changed only outside an editing turn and while nothing else has the pads. The
/// shell's own hold (pause card, game bar, a game's sheet) is no one else: a controller that
/// comes back while the card is up must reach it (Host::TakePads reads player 1's seat).
bool SeatsFree() {
    return NativeShell::Started() && !editing && !GetHost().Orphaned() &&
           (GetHost().PadsTaken() ||
            !Hid().GetEmulatedController(NpadIdType::Player1)->IsConfiguring());
}

/// ui.auto_seat, except in runs a harness drives with keys (player 1 has to stay on the keyboard
/// whatever controller lies around).
bool AutoSeat() {
    static const bool driven =
        std::getenv("EDEN_NX2_KEY_SCRIPT") != nullptr || std::getenv("EDEN_NX2_KEY_LIVE") != nullptr;
    return !driven && ShellSettings::values.auto_seat.GetValue();
}

/// Which controller (by serial) each seat had last ("seats" in controller_maps.json), so that
/// identical controllers coming back on swapped ports go back to their own seats.
/// A seat's note in "seats" ("" none; anything but a string counts as none).
std::string SeatNote(const nlohmann::json& seats, const std::string& seat) {
    const auto it = seats.find(seat);
    return it != seats.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

void NoteSeat(const EmulatedController& pad) {
    const auto mapped = pad.GetMappedDevices();
    // A seat that is no longer one controller with a serial forgets the one it had (the user
    // gave it something else).
    const std::string unit = mapped.size() == 1 ? UnitKey(mapped[0]) : std::string{};
    auto maps = LoadMaps();
    const std::string seat = std::to_string(static_cast<int>(pad.GetNpadIdType()));
    if (!maps["seats"].is_object()) {
        maps["seats"] = nlohmann::json::object();
    }
    if (SeatNote(maps["seats"], seat) == unit) {
        return;
    }
    // A controller has one seat.
    if (!unit.empty()) {
        for (auto& [other, value] : maps["seats"].items()) {
            if (value == unit) {
                value = "";
            }
        }
    }
    maps["seats"][seat] = unit;
    if (!Common::FS::WriteStringToFile(MapsPath(), Common::FS::FileType::TextFile, maps.dump(1))) {
        LOG_WARNING(Frontend, "controller_maps.json could not be written");
    }
}

/// The seat this controller had last (NoteSeat), if any.
EmulatedController* SeatOf(const ParamPackage& device) {
    const std::string unit = UnitKey(device);
    if (unit.empty()) {
        return nullptr;
    }
    const auto maps = LoadMaps();
    const auto seats = maps.find("seats");
    if (seats == maps.end() || !seats->is_object()) {
        return nullptr;
    }
    for (EmulatedController* pad : AllPads()) {
        if (SeatNote(*seats, std::to_string(static_cast<int>(pad->GetNpadIdType()))) == unit) {
            return pad;
        }
    }
    return nullptr;
}

void Keep(EmulatedController& pad) {
    pad.SaveCurrentConfig();
    GetHost().SaveConfig();
    NoteSeat(pad);
}

/// One half of a Joy-Con pair (left 057e:2006, right 057e:2007): it plays as a pair, which
/// the user sets up in Customize Buttons, so it is not seated by itself.
bool JoyConHalf(const ParamPackage& device) {
    const std::string key = DeviceKey(device);
    return key == "7e05:0620" || key == "7e05:0720";
}

/// The seat takes the device. A player that had it takes the seat's earlier controller instead
/// (or is turned off when that was not one controller). `keep`: saved at once (outside an editing
/// turn; inside one the turn's end keeps it).
void GiveTo(EmulatedController& seat, const ParamPackage& device, bool keep) {
    if (Holds(seat, device) && seat.GetMappedDevices().size() == 1) {
        return;
    }
    const auto previous = seat.GetMappedDevices();
    const bool was_pad = previous.size() == 1 && previous[0].Get("engine", "") == "sdl";
    for (EmulatedController* pad : AllPads()) {
        if (pad != &seat && Holds(*pad, device)) {
            if (was_pad) {
                Recall(*pad, previous[0]);
            } else {
                pad->Disconnect();
            }
            if (keep) {
                Keep(*pad);
            }
        }
    }
    Recall(seat, device);
    seat.Connect(true);
    if (keep) {
        Keep(seat);
    }
}

/// A connected controller that no player uses: its seat (see the top of the file).
void Seat(const ParamPackage& device) {
    if (!AutoSeat() || !SeatsFree() || device.Get("engine", "") != "sdl" || device.Has("guid2") ||
        JoyConHalf(device)) {
        return;
    }
    const auto pads = AllPads();
    // One of identical controllers on another port than before (SDL numbers them in the order
    // they come): it goes back to its own seat, and the controller there (connected now) takes
    // the seat this one landed on. Only that real swap: a seat that is off stays off, and a lone
    // controller keeps playing where its port puts it.
    const auto present_now = Input().GetInputDevices();
    const auto connected = [&present_now](const ParamPackage& used) {
        return std::any_of(present_now.begin(), present_now.end(),
                           [&used](const ParamPackage& here) { return SameDevice(used, here); });
    };
    EmulatedController* own = SeatOf(device);
    const auto own_mapped = own != nullptr ? own->GetMappedDevices() : std::vector<ParamPackage>{};
    const bool holder = std::any_of(pads.begin(), pads.end(), [&](const EmulatedController* pad) {
        return pad != own && Holds(*pad, device);
    });
    if (own != nullptr && own->IsConnected() && !Holds(*own, device) && holder &&
        own_mapped.size() == 1 && connected(own_mapped[0])) {
        LOG_INFO(Frontend, "seat {} takes its own {} back", static_cast<int>(own->GetNpadIdType()),
                 device.Get("display", ""));
        GiveTo(*own, device, true);
        return;
    }
    // A player that has it, on or off (turned off on purpose: it stays so).
    if (std::any_of(pads.begin(), pads.end(), [&](const EmulatedController* pad) { return Holds(*pad, device); })) {
        return;
    }
    const std::string key = DeviceKey(device);
    const auto present = Input().GetInputDevices();
    for (EmulatedController* pad : pads) {
        for (const ParamPackage& used : pad->GetMappedDevices()) {
            const bool gone = std::none_of(present.begin(), present.end(),
                                           [&used](const ParamPackage& here) { return SameDevice(used, here); });
            if (gone && !key.empty() && DeviceKey(used) == key) {
                // The same controller on another bus or port: the seat follows it.
                LOG_INFO(Frontend, "seat {} follows {} to {}", static_cast<int>(pad->GetNpadIdType()),
                         key, device.Get("display", ""));
                Rebind(*pad, used, device);
                Keep(*pad);
                return;
            }
        }
    }
    EmulatedController* seat = Hid().GetPlayerOneSeat();
    if (!KeyboardOnly(*seat)) {
        seat = nullptr;
        for (int player = 1; player < NumPlayers; ++player) {
            auto* pad = Hid().GetEmulatedControllerByIndex(static_cast<std::size_t>(player));
            if (!pad->IsConnected()) {
                seat = pad;
                break;
            }
        }
    }
    if (seat == nullptr) {
        return;
    }
    LOG_INFO(Frontend, "seat {} gets {}", static_cast<int>(seat->GetNpadIdType()), device.Get("display", ""));
    Recall(*seat, device);
    seat->Connect();
    Keep(*seat);
}

void SeatAll() {
    if (!AutoSeat()) {
        return;
    }
    for (const ParamPackage& device : Input().GetInputDevices()) {
        Seat(device);
    }
}

void SeatLeft(const ParamPackage& device);

/// After the pads were taken (a removal could not change the seats then): player 1 still on a
/// controller that is gone goes back to the keyboard.
void SeatGone() {
    if (!AutoSeat() || !SeatsFree()) {
        return;
    }
    EmulatedController* seat = Hid().GetPlayerOneSeat();
    const auto mapped = seat->GetMappedDevices();
    if (mapped.size() != 1 || mapped[0].Get("engine", "") != "sdl") {
        return;
    }
    const auto present = Input().GetInputDevices();
    if (std::none_of(present.begin(), present.end(),
                     [&](const ParamPackage& here) { return SameDevice(mapped[0], here); })) {
        SeatLeft(mapped[0]);
    }
}

/// Player 1's controller is gone: player 1 plays on the keyboard until a controller comes.
void SeatLeft(const ParamPackage& device) {
    if (!AutoSeat() || !SeatsFree()) {
        return;
    }
    EmulatedController* seat = Hid().GetPlayerOneSeat();
    if (!Holds(*seat, device)) {
        return;
    }
    Remember(*seat);
    LOG_INFO(Frontend, "player 1 back on the keyboard");
    UseDevice(*seat, ParamPackage{{"engine", "keyboard"}, {"port", "0"}});
    Keep(*seat);
}

} // namespace

extern "C" {

char* eg_input_claim_player_one(void) {
    // The press reached the driver a moment before the shell asked.
    const ParamPackage device = Input().LastPressedDevice(400);
    if (!SeatsFree() || device.Get("engine", "") != "sdl") {
        return NativeShell::Bridge::Dup("");
    }
    EmulatedController* seat = Hid().GetPlayerOneSeat();
    if (!Holds(*seat, device)) {
        LOG_INFO(Frontend, "player 1 takes {}", device.Get("display", ""));
        GiveTo(*seat, device, true);
    }
    return NativeShell::Bridge::Dup(device.Get("name", "Controller"));
}

} // extern "C"

namespace NativeShell {

void DeviceChanged(const ParamPackage& device, bool connected) {
    if (connected) {
        Seat(device);
        return;
    }
    if (GetHost().GameRunning()) {
        // One notice per pad: the first seat it held (players, then the handheld one = 8).
        const auto pads = AllPads();
        for (std::size_t seat = 0; seat < pads.size(); ++seat) {
            if (pads[seat]->IsConnected() && Holds(*pads[seat], device)) {
                const std::string name = device.Get("name", "A controller");
                LOG_INFO(Frontend, "controller of seat {} removed: {}", seat, name);
                eg_shell_seat_lost(static_cast<int32_t>(seat), name.c_str());
                break;
            }
        }
    }
    SeatLeft(device);
}

void SeatControllers() {
    SeatAll();
}

void SeatsReleased() {
    SeatGone();
    SeatAll();
}

} // namespace NativeShell

namespace NativeShell::Bridge {

void EndInputEditing() {
    if (editing) {
        EndTurn(false);
    }
}

} // namespace NativeShell::Bridge
