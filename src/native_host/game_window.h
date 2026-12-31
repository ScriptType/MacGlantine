// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The game window of the native host: an NSWindow whose content view takes the keyboard and the
// pointer for the game, with one render view per session (a CAMetalLayer the driver presents
// in). The shell puts its chrome over this window (GameController.swift).

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "common/common_types.h"
#include "core/frontend/emu_window.h"

namespace Core {
class System;
}
namespace InputCommon {
class InputSubsystem;
}

namespace NativeHost {

class GameWindow final : public Core::Frontend::EmuWindow {
public:
    /// Called on the main thread.
    struct Events {
        std::function<void()> first_frame;
        /// The window's close button.
        std::function<void()> close_requested;
        std::function<void(const std::string& path)> screenshot_saved; ///< "": it was not
        /// A session runs and is not paused (input capture follows it).
        std::function<bool()> game_running;
    };

    GameWindow(Core::System& system, std::shared_ptr<InputCommon::InputSubsystem> input_subsystem,
               Events events);
    ~GameWindow() override;

    // EmuWindow (any thread)
    void OnFrameDisplayed() override;
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override;
    bool IsShown() const override;

    /// A fresh render view and layer for the next session, at the size the mode asks for.
    bool InitRenderTarget();
    void ReleaseRenderTarget();
    /// The session has shown its first frame.
    bool IsLoadingComplete() const;

    /// The content gets the size of the console's screen (docked 1080p, else 720p), no larger
    /// than the screen allows; the top left corner stays.
    void ResetSize(bool docked);
    void Show(bool activate);
    /// At once, whatever macOS is doing with the window: for a quit.
    void Hide();
    /// Puts the window away for good, until Show. In full screen it leaves that first, and it goes
    /// when macOS says that it has left. `gone` runs once, on the main thread: at once for an
    /// ordinary window, else then; after 3 s in any case, the window still being wanted gone.
    void PutAway(std::function<void()> gone);
    /// On screen, and not on its way out (PutAway).
    bool IsVisible() const;
    /// The window's style: already off while macOS still leaves full screen.
    bool IsFullScreen() const;
    /// The window's content view (NSView*), as the shell takes it.
    void* View() const;
    void SetTitle(const std::string& title);
    /// Where the window will be when it is shown next (Host::GameWindowFrame).
    bool ExpectedFrame(bool docked, double* frame);

    /// Asks the renderer for the next frame and writes it to `path` (PNG).
    void CaptureScreenshot(const std::string& path);
    /// Asks the renderer for the next frame and writes it to `path` as a JPEG `height` pixels
    /// high (width from the aspect ratio), not announced as a screenshot. `done` runs on the
    /// main thread with whether the file is in place (at once when no request could be made;
    /// never when the window is gone first). A paused game presents no frame: no answer.
    void CapturePicture(const std::string& path, u32 height, std::function<void(bool)> done);
    /// The pointer settings (hide when idle, mouse as stick) or the session's state changed.
    void UpdatePointer();
    /// A point of the picture (in pixels) on the console's touch screen.
    std::pair<f32, f32> TouchPoint(u32 x, u32 y) const {
        return MapToTouchScreen(x, y);
    }

    struct Impl;

private:
    std::unique_ptr<Impl> impl;
};

} // namespace NativeHost
