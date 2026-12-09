// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The controllers while the shell's game bar (or a sheet of a game's applet) has them:
// Host::TakePads, DropPads and RearmPads. The same for every host app.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <utility>

#include "common/param_package.h"
#include "common/settings.h"
#include "common/settings_input.h"
#include "core/core.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "input_common/main.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/native_shell.h"

namespace NativeShell {

// ---- The game bar by controller ----------------------------------------------------------------

namespace {

/// Exists only while the game bar has the controllers. The pads are in configuration mode (as
/// under the controller applet): the game reads neutral buttons and sticks, the frontend still
/// sees the real ones. The direction pad, the left stick and the two face buttons of player 1 or
/// the handheld pad become steps for the bar. After the bar closes it stays until every button is
/// up, then the game reads the pads again. Callbacks run on the input thread; everything they
/// start is queued to the main thread.
///
/// Accept is the lower face button and back the right one, as everywhere on a Mac and in the
/// Library (the controller's own A and B on most pads). In the console's names those are B and A
/// by default; a mapping that moved them follows the buttons where they are (FaceButtons), so the
/// bar and the Library answer the same physical buttons.
class PadSteps {
public:
    explicit PadSteps(Core::HID::HIDCore& hid_) : hid{hid_} {
        std::tie(accept, back) = FaceButtons(*hid.GetPlayerOneSeat());
        hid.EnableAllControllerConfiguration();
        pads = {hid.GetEmulatedController(Core::HID::NpadIdType::Player1),
                hid.GetEmulatedController(Core::HID::NpadIdType::Handheld)};
        // What is held when the bar opens (the hotkey's own buttons) is not a step.
        Read(buttons, stick);
        held = Held(buttons, stick);
        await_release = AnswerDown(buttons);
        const Core::HID::ControllerUpdateCallback callback{
            .on_change = [this](Core::HID::ControllerTriggerType type) { Changed(type); },
            .is_npad_service = false,
        };
        for (std::size_t i = 0; i < pads.size(); ++i) {
            keys[i] = pads[i]->SetCallback(callback);
        }
    }

    ~PadSteps() {
        // DeleteCallback waits for a callback that is running.
        for (std::size_t i = 0; i < pads.size(); ++i) {
            pads[i]->DeleteCallback(keys[i]);
        }
        hid.DisableAllControllerConfiguration();
    }

    /// The bar opened again before the buttons came up: steps again, the pads stay taken.
    void Resume() {
        std::scoped_lock lock{mutex};
        releasing = false;
        done = nullptr;
        await_release = AnswerDown(buttons);
    }

    /// A question came up: accept and back count again only after both were up once, so the
    /// press that asked (or one still held) is never the answer.
    void Rearm() {
        std::scoped_lock lock{mutex};
        await_release = AnswerDown(buttons);
    }

    /// The bar closed: no more steps; `done` runs (GUI thread) once every button is up.
    void Release(std::function<void()> done_) {
        std::scoped_lock lock{mutex};
        releasing = true;
        done = std::move(done_);
        if (!AnyDown(buttons)) {
            Finish();
        }
    }

private:
    using Buttons = std::array<bool, Settings::NativeButton::NumButtons>;
    enum class Direction { None, Up, Down, Left, Right };

    /// The buttons of both pads, and where the left stick points: it has to pass 0.6 along its
    /// stronger axis to point somewhere, and it rests again when it is back under 0.35 along the
    /// axis it pointed on (`stick_` is where it pointed before).
    void Read(Buttons& now, Direction& stick_) const {
        now = {};
        float x = 0.0f;
        float y = 0.0f;
        for (const auto* pad : pads) {
            const auto values = pad->GetButtonsValues();
            for (std::size_t i = 0; i < now.size(); ++i) {
                now[i] = now[i] || values[i].value;
            }
            const auto left = pad->GetSticksValues()[Settings::NativeAnalog::LStick];
            if (std::abs(left.x.value) > std::abs(x)) {
                x = left.x.value;
            }
            if (std::abs(left.y.value) > std::abs(y)) {
                y = left.y.value;
            }
        }
        const float along = stick_ == Direction::Left    ? -x
                            : stick_ == Direction::Right ? x
                            : stick_ == Direction::Up    ? y
                            : stick_ == Direction::Down  ? -y
                                                         : 0.0f;
        if (along < 0.35f) {
            stick_ = Direction::None;
        }
        const bool sideways = std::abs(x) >= std::abs(y);
        if ((sideways ? std::abs(x) : std::abs(y)) > 0.6f) {
            stick_ = sideways ? (x > 0 ? Direction::Right : Direction::Left)
                              : (y > 0 ? Direction::Up : Direction::Down);
        }
    }

    /// The one direction held: the direction pad's, else the stick's.
    static Direction Held(const Buttons& now, Direction stick_) {
        using Settings::NativeButton::Values;
        return now[Values::DUp]      ? Direction::Up
               : now[Values::DDown]  ? Direction::Down
               : now[Values::DLeft]  ? Direction::Left
               : now[Values::DRight] ? Direction::Right
                                     : stick_;
    }

    static bool AnyDown(const Buttons& now) {
        return std::ranges::any_of(now, [](bool down) { return down; });
    }

    /// Accept or back is down. (Not every button: one that never comes up, a toggle or a
    /// resting trigger, must not take the answers away.)
    bool AnswerDown(const Buttons& now) const {
        return now[accept] || now[back];
    }

    /// The Switch buttons on the controller's lower and right face buttons: the ones bound to
    /// what its own default mapping puts on B (lower) and A (right). B and A when the seat is not
    /// one controller or nothing is bound there.
    static std::pair<std::size_t, std::size_t> FaceButtons(const Core::HID::EmulatedController& pad) {
        using Settings::NativeButton::Values;
        std::pair<std::size_t, std::size_t> face{Values::B, Values::A};
        const auto devices = pad.GetMappedDevices();
        if (devices.size() != 1 || devices[0].Get("engine", "") == "keyboard" ||
            devices[0].Get("engine", "") == "mouse") {
            return face;
        }
        const auto defaults = GetHost().Input().GetButtonMappingForDevice(devices[0]);
        const auto bound = [&pad](const Common::ParamPackage& input) -> std::optional<std::size_t> {
            for (std::size_t i = 0; i < Settings::NativeButton::NumButtons; ++i) {
                const auto param = pad.GetButtonParam(i);
                bool same = param.Get("engine", "") == input.Get("engine", "") &&
                            param.Get("guid", "") == input.Get("guid", "") &&
                            param.Get("port", 0) == input.Get("port", 0);
                for (const char* key : {"button", "hat", "direction", "axis"}) {
                    same = same && param.Has(key) == input.Has(key) &&
                           param.Get(key, "") == input.Get(key, "");
                }
                if (same) {
                    return i;
                }
            }
            return std::nullopt;
        };
        if (const auto it = defaults.find(Values::B); it != defaults.end()) {
            face.first = bound(it->second).value_or(face.first);
        }
        if (const auto it = defaults.find(Values::A); it != defaults.end()) {
            face.second = bound(it->second).value_or(face.second);
        }
        if (face.first == face.second) {
            return {Values::B, Values::A};
        }
        return face;
    }

    void Changed(Core::HID::ControllerTriggerType type) {
        if (type != Core::HID::ControllerTriggerType::Button &&
            type != Core::HID::ControllerTriggerType::Stick) {
            return;
        }
        std::scoped_lock lock{mutex};
        Buttons now;
        Read(now, stick);
        const Buttons before = std::exchange(buttons, now);
        const Direction held_before = std::exchange(held, Held(now, stick));
        if (releasing) {
            if (!AnyDown(now)) {
                Finish();
            }
            return;
        }
        const auto step = [](NativeShell::PadStepKind kind) {
            Bridge::Invoke([kind] { NativeShell::PadStep(kind); });
        };
        if (!pads[0]->IsConfiguring()) {
            // Something else ended configuration mode (a controller dialog that closed): the
            // game reads the pads again, so the bar gives them up.
            step(NativeShell::PadLost);
            return;
        }
        if (held != held_before) {
            // One step per push; PadRest when the direction is let go (it ends a repeat).
            switch (held) {
            case Direction::None:
                step(NativeShell::PadRest);
                break;
            case Direction::Up:
                step(NativeShell::PadUp);
                break;
            case Direction::Down:
                step(NativeShell::PadDown);
                break;
            case Direction::Left:
                step(NativeShell::PadLeft);
                break;
            case Direction::Right:
                step(NativeShell::PadRight);
                break;
            }
        }
        if (await_release) {
            await_release = AnswerDown(now);
            return;
        }
        const auto pressed = [&](std::size_t button) { return now[button] && !before[button]; };
        if (pressed(accept)) {
            step(NativeShell::PadAccept);
        } else if (pressed(back)) {
            step(NativeShell::PadBack);
        }
    }

    /// Once, with the mutex held.
    void Finish() {
        if (auto run = std::exchange(done, nullptr)) {
            Bridge::Invoke(std::move(run));
        }
    }

    Core::HID::HIDCore& hid;
    std::array<Core::HID::EmulatedController*, 2> pads{};
    std::array<int, 2> keys{};
    std::mutex mutex;
    Buttons buttons{};
    Direction stick{Direction::None};
    Direction held{Direction::None};
    bool releasing{};
    bool await_release{};
    std::function<void()> done;
    /// The Switch buttons that accept and go back (FaceButtons).
    std::size_t accept{Settings::NativeButton::B};
    std::size_t back{Settings::NativeButton::A};
};

std::unique_ptr<PadSteps> pad_steps;
/// Counts the bar's turns with the pads: a release that finishes late must not end a newer turn.
int pad_turn = 0;

} // namespace

bool Host::TakePads(bool taken) {
    ++pad_turn;
    if (taken) {
        auto& hid = System().HIDCore();
        if (pad_steps) {
            // The last turn was still waiting for its buttons to come up: it goes on.
            pad_steps->Resume();
        } else if (hid.GetEmulatedController(Core::HID::NpadIdType::Player1)->IsConfiguring()) {
            // A controller dialog or the controller applet has the pads: not the bar's turn.
            return false;
        } else {
            pad_steps = std::make_unique<PadSteps>(hid);
        }
        return true;
    }
    if (!pad_steps) {
        return true;
    }
    const auto end = [turn = pad_turn] {
        if (turn == pad_turn && pad_steps) {
            pad_steps.reset();
            SeatsReleased();
        }
    };
    pad_steps->Release(end);
    // A button that never comes up (a pad that went away) must not keep the pads from the game.
    Bridge::After(1500, end);
    return true;
}

bool Host::PadsTaken() const {
    return pad_steps != nullptr;
}

void Host::DropPads() {
    ++pad_turn;
    pad_steps.reset();
}

void Host::RearmPads() {
    if (pad_steps) {
        pad_steps->Rearm();
    }
}

} // namespace NativeShell
