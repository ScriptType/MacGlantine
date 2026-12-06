// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The guest's software keyboard and error display, drawn by the shell (eg_bridge.h, "Applets").
//
// The core calls the applet objects on emulation threads. Every request is handed to the main
// thread, where the shell shows it (eg_shell_applet) and answers through eg_applet_*; the answer
// runs the core's callback on the main thread, as the earlier frontends did. The callbacks live
// in a state shared with the queued blocks, so an applet object the core has replaced or
// destroyed meanwhile is simply not answered.

#include <memory>
#include <mutex>
#include <string>

#import <Foundation/Foundation.h>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/logging.h"
#include "common/string_util.h"
#include "core/frontend/applets/error.h"
#include "core/frontend/applets/software_keyboard.h"
#include "core/hle/result.h"
#include "yuzu/native_shell/bridge/bridge_internal.h"
#include "yuzu/native_shell/bridge/eg_bridge.h"
#include "yuzu/native_shell/bridge/eg_shell.h"
#include "yuzu/native_shell/native_shell.h"

namespace {

using Service::AM::Frontend::SwkbdReplyType;
using Service::AM::Frontend::SwkbdResult;
using Service::AM::Frontend::SwkbdTextCheckResult;
using Service::AM::Frontend::SwkbdType;

void OnMain(std::function<void()> work) {
    auto* boxed = new std::function<void()>(std::move(work));
    dispatch_async(dispatch_get_main_queue(), ^{
        (*boxed)();
        delete boxed;
    });
}

void Send(const nlohmann::json& event) {
    if (!NativeShell::Started()) {
        return;
    }
    const std::string text =
        event.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    eg_shell_applet(text.c_str());
}

// ---- Software keyboard ---------------------------------------------------------------------------

struct KeyboardState {
    std::mutex mutex;
    bool alive{true};
    bool is_inline{};
    Core::Frontend::KeyboardInitializeParameters parameters;
    Core::Frontend::SoftwareKeyboardApplet::SubmitNormalCallback submit_normal;
    Core::Frontend::SoftwareKeyboardApplet::SubmitInlineCallback submit_inline;
};

/// The keyboard the shell shows or showed last (main thread).
std::weak_ptr<KeyboardState> shown_keyboard;

nlohmann::json KeyboardJson(const Core::Frontend::KeyboardInitializeParameters& p, bool is_inline) {
    // The characters the guest does not take, as the on-screen keyboard greys them out.
    std::string denied;
    const auto& flags = p.key_disable_flags;
    if (flags.space) {
        denied += ' ';
    }
    if (flags.at || flags.username) {
        denied += '@';
    }
    if (flags.percent || flags.username) {
        denied += '%';
    }
    if (flags.slash) {
        denied += '/';
    }
    if (flags.backslash || flags.username) {
        denied += '\\';
    }
    if (flags.numbers) {
        denied += "0123456789";
    }
    std::string allowed; // Number pad: digits and the two optional keys only
    if (p.type == SwkbdType::NumberPad) {
        allowed = "0123456789";
        for (const char16_t key : {p.left_optional_symbol_key, p.right_optional_symbol_key}) {
            if (key != 0) {
                allowed += Common::UTF16ToUTF8(std::u16string_view{&key, 1});
            }
        }
    }
    using Service::AM::Frontend::SwkbdPasswordMode;
    using Service::AM::Frontend::SwkbdTextDrawType;
    return {
        {"applet", "keyboard"},
        {"event", "show"},
        {"inline", is_inline},
        {"ok", Common::UTF16ToUTF8(p.ok_text)},
        {"header", Common::UTF16ToUTF8(p.header_text)},
        {"sub", Common::UTF16ToUTF8(p.sub_text)},
        {"guide", Common::UTF16ToUTF8(p.guide_text)},
        {"initial", Common::UTF16ToUTF8(p.initial_text)},
        {"max", p.max_text_length},
        {"min", p.min_text_length},
        {"password", p.password_mode == SwkbdPasswordMode::Enabled},
        {"multiline", p.text_draw_type == SwkbdTextDrawType::Box && p.enable_return_button},
        {"denied", denied},
        {"allowed", allowed},
        {"can_cancel", !p.disable_cancel_button},
    };
}

class NativeSoftwareKeyboard final : public Core::Frontend::SoftwareKeyboardApplet {
public:
    ~NativeSoftwareKeyboard() override {
        {
            std::scoped_lock lock{state->mutex};
            state->alive = false;
            state->submit_normal = nullptr;
            state->submit_inline = nullptr;
        }
        Hide();
    }

    void Close() const override {
        ExitKeyboard();
    }

    void InitializeKeyboard(bool is_inline, Core::Frontend::KeyboardInitializeParameters parameters,
                            SubmitNormalCallback submit_normal,
                            SubmitInlineCallback submit_inline) override {
        LOG_INFO(Service_AM, "Software keyboard: inline={} type={} max={} min={}", is_inline,
                 parameters.type, parameters.max_text_length, parameters.min_text_length);
        std::scoped_lock lock{state->mutex};
        state->is_inline = is_inline;
        state->parameters = std::move(parameters);
        if (is_inline) {
            state->submit_inline = std::move(submit_inline);
        } else {
            state->submit_normal = std::move(submit_normal);
        }
    }

    void ShowNormalKeyboard() const override {
        Show();
    }

    void ShowTextCheckDialog(SwkbdTextCheckResult result,
                             std::u16string message) const override {
        if (result != SwkbdTextCheckResult::Failure && result != SwkbdTextCheckResult::Confirm) {
            return;
        }
        OnMain([confirm = result == SwkbdTextCheckResult::Confirm,
                text = Common::UTF16ToUTF8(message)] {
            Send({{"applet", "keyboard"},
                  {"event", "check"},
                  {"confirm", confirm},
                  {"message", text}});
        });
    }

    void ShowInlineKeyboard(Core::Frontend::InlineAppearParameters appear) const override {
        {
            std::scoped_lock lock{state->mutex};
            auto& p = state->parameters;
            p.max_text_length = appear.max_text_length;
            p.min_text_length = appear.min_text_length;
            p.type = appear.type;
            p.key_disable_flags = appear.key_disable_flags;
            p.enable_backspace_button = appear.enable_backspace_button;
            p.enable_return_button = appear.enable_return_button;
            p.disable_cancel_button = appear.disable_cancel_button;
        }
        Show();
    }

    void HideInlineKeyboard() const override {
        Hide();
    }

    void InlineTextChanged(Core::Frontend::InlineTextParameters text) const override {
        OnMain([shared = state, value = Common::UTF16ToUTF8(text.input_text),
                cursor = text.cursor_position] {
            if (shown_keyboard.lock() == shared) {
                Send({{"applet", "keyboard"},
                      {"event", "text"},
                      {"text", value},
                      {"cursor", cursor}});
            }
        });
    }

    void ExitKeyboard() const override {
        Hide();
    }

private:
    void Show() const {
        OnMain([shared = state] {
            nlohmann::json event;
            {
                std::scoped_lock lock{shared->mutex};
                if (!shared->alive) {
                    return;
                }
                event = KeyboardJson(shared->parameters, shared->is_inline);
            }
            shown_keyboard = shared;
            Send(event);
        });
    }

    void Hide() const {
        // The block keeps the state, so this also works from the destructor.
        OnMain([shared = state] {
            if (shown_keyboard.lock() == shared) {
                shown_keyboard.reset();
                Send({{"applet", "keyboard"}, {"event", "hide"}});
            }
        });
    }

    std::shared_ptr<KeyboardState> state = std::make_shared<KeyboardState>();
};

// ---- Error display -------------------------------------------------------------------------------

struct ErrorState {
    std::mutex mutex;
    Core::Frontend::ErrorApplet::FinishedCallback finished;
};

std::weak_ptr<ErrorState> shown_error;

std::string ErrorCode(Result error) {
    return fmt::format("{:04}-{:04} (0x{:08X})", static_cast<u32>(error.GetModule()) + 2000,
                       static_cast<u32>(error.GetDescription()), error.raw);
}

class NativeErrorDisplay final : public Core::Frontend::ErrorApplet {
public:
    ~NativeErrorDisplay() override {
        std::scoped_lock lock{state->mutex};
        state->finished = nullptr;
    }

    void Close() const override {
        {
            std::scoped_lock lock{state->mutex};
            state->finished = nullptr;
        }
        OnMain([shared = state] {
            if (shown_error.lock() == shared) {
                shown_error.reset();
                Send({{"applet", "error"}, {"event", "hide"}});
            }
        });
    }

    void ShowError(Result error, FinishedCallback finished) const override {
        Show(error, "The game reported an error. Try again; if it keeps happening, the game's "
                    "maker can tell what the code means.",
             std::move(finished));
    }

    void ShowErrorWithTimestamp(Result error, std::chrono::seconds time,
                                FinishedCallback finished) const override {
        NSDate* date = [NSDate dateWithTimeIntervalSince1970:static_cast<double>(time.count())];
        NSString* when = [NSDateFormatter localizedStringFromDate:date
                                                        dateStyle:NSDateFormatterLongStyle
                                                        timeStyle:NSDateFormatterMediumStyle];
        Show(error,
             fmt::format("The game reported an error that occurred on {}.", [when UTF8String]),
             std::move(finished));
    }

    void ShowCustomErrorText(Result error, std::string dialog_text, std::string fullscreen_text,
                             FinishedCallback finished) const override {
        std::string text = std::move(dialog_text);
        if (!fullscreen_text.empty()) {
            text += text.empty() ? "" : "\n\n";
            text += fullscreen_text;
        }
        Show(error, text.empty() ? std::string{"The game reported an error."} : text,
             std::move(finished));
    }

private:
    void Show(Result error, std::string text, FinishedCallback finished) const {
        LOG_WARNING(Service_AM, "Guest error display: {} {}", ErrorCode(error), text);
        {
            std::scoped_lock lock{state->mutex};
            state->finished = std::move(finished);
        }
        OnMain([shared = state, code = ErrorCode(error), text = std::move(text)] {
            shown_error = shared;
            if (!NativeShell::Started()) {
                // Nobody to show it to: the guest goes on.
                eg_applet_error_finished();
                return;
            }
            Send({{"applet", "error"}, {"event", "show"}, {"code", code}, {"text", text}});
        });
    }

    std::shared_ptr<ErrorState> state = std::make_shared<ErrorState>();
};

} // namespace

namespace NativeShell {

std::unique_ptr<Core::Frontend::SoftwareKeyboardApplet> MakeSoftwareKeyboard() {
    return std::make_unique<NativeSoftwareKeyboard>();
}

std::unique_ptr<Core::Frontend::ErrorApplet> MakeErrorDisplay() {
    return std::make_unique<NativeErrorDisplay>();
}

} // namespace NativeShell

extern "C" {

void eg_applet_keyboard_submit(bool ok, const char* text, bool confirmed) {
    const auto state = shown_keyboard.lock();
    if (!state) {
        return;
    }
    Core::Frontend::SoftwareKeyboardApplet::SubmitNormalCallback submit;
    {
        std::scoped_lock lock{state->mutex};
        if (state->is_inline) {
            return;
        }
        submit = state->submit_normal;
    }
    if (submit) {
        submit(ok ? SwkbdResult::Ok : SwkbdResult::Cancel,
               Common::UTF8ToUTF16(NativeShell::Bridge::Str(text)), confirmed);
    }
}

void eg_applet_keyboard_inline(int32_t reply, const char* text, int32_t cursor) {
    const auto state = shown_keyboard.lock();
    if (!state) {
        return;
    }
    Core::Frontend::SoftwareKeyboardApplet::SubmitInlineCallback submit;
    {
        std::scoped_lock lock{state->mutex};
        if (!state->is_inline) {
            return;
        }
        submit = state->submit_inline;
    }
    const SwkbdReplyType type = reply == EG_KEYBOARD_ENTER    ? SwkbdReplyType::DecidedEnter
                                : reply == EG_KEYBOARD_CANCEL ? SwkbdReplyType::DecidedCancel
                                : reply == EG_KEYBOARD_CURSOR ? SwkbdReplyType::MovedCursor
                                                              : SwkbdReplyType::ChangedString;
    if (submit) {
        submit(type, Common::UTF8ToUTF16(NativeShell::Bridge::Str(text)), cursor);
    }
}

void eg_applet_error_finished(void) {
    const auto state = shown_error.lock();
    shown_error.reset();
    if (!state) {
        return;
    }
    Core::Frontend::ErrorApplet::FinishedCallback finished;
    {
        std::scoped_lock lock{state->mutex};
        finished = std::exchange(state->finished, nullptr);
    }
    if (finished) {
        finished();
    }
}

} // extern "C"
