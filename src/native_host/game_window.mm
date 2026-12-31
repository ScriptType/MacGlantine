// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#import <AppKit/AppKit.h>
#import <ImageIO/ImageIO.h>
#import <QuartzCore/QuartzCore.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

#include "common/display_hdr.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/settings_input.h"
#include "core/core.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/graphics_context.h"
#include "frontend_common/key_codes.h"
#include "frontend_common/shell_settings.h"
#include "input_common/drivers/keyboard.h"
#include "input_common/drivers/mouse.h"
#include "input_common/drivers/touch_screen.h"
#include "input_common/main.h"
#include "native_host/game_window.h"
#include "yuzu/native_shell/native_shell.h"
#include "video_core/renderer_base.h"

@class EGGameView;
@class EGRenderView;
@class EGGameWindowDelegate;

namespace NativeHost {

struct GameWindow::Impl {
    Impl(GameWindow& owner_, Core::System& system_,
         std::shared_ptr<InputCommon::InputSubsystem> input_, Events events_);
    ~Impl();

    void FramebufferSizeChanged();
    void ReleaseInputs();
    void UpdatePointer();
    void PointerActivity();
    void SetCaptured(bool capture);
    NSSize TargetSize(bool docked) const;
    void PushScreenHdr();

    /// Where macOS is with the window, from its own events (the delegate's); the style mask is
    /// ahead of them on the way out.
    enum class Screen { Windowed, Entering, Full, Leaving };
    void ScreenChanged(Screen to, const char* event);
    void Away();

    GameWindow& owner;
    Core::System& system;
    std::shared_ptr<InputCommon::InputSubsystem> input;
    Events events;

    NSWindow* window = nil;
    EGGameView* content = nil;
    EGRenderView* render = nil;
    EGGameWindowDelegate* delegate = nil;
    NSTimer* hide_timer = nil;
    id screen_observer = nil;

    std::atomic_bool first_frame{false};
    /// Counts render targets: a first frame posted for an earlier one is dropped.
    std::atomic<u64> target{0};
    std::atomic_bool minimized{false};
    bool captured = false; ///< The pointer is the game's (mouse as stick)
    Screen screen = Screen::Windowed;
    bool away = false;          ///< PutAway: the window is to be gone, also should it come back
    bool asked = false;         ///< To leave full screen, since the last event
    u64 away_number = 0;        ///< Which PutAway the 3 s belong to
    std::function<void()> gone; ///< Not called yet
    std::shared_ptr<bool> alive = std::make_shared<bool>(true);
};

} // namespace NativeHost

using NativeHost::GameWindow;

// ---- The render view ----------------------------------------------------------------------------

/// One per session. Set up like the view the Qt app rendered in (the layer line in the log is
/// the same for both): a plain backing layer holding the Metal layer, whose drawable follows the
/// view's size in pixels.
@interface EGRenderView : NSView <CALayerDelegate>
@property(nonatomic, readonly) CAMetalLayer* metalLayer;
@property(nonatomic) GameWindow::Impl* owner;
@end

@implementation EGRenderView {
    CAMetalLayer* _metal;
}

- (instancetype)initWithFrame:(NSRect)frame {
    if ((self = [super initWithFrame:frame])) {
        self.wantsLayer = YES;
        self.layerContentsRedrawPolicy = NSViewLayerContentsRedrawDuringViewResize;
        self.layerContentsPlacement = NSViewLayerContentsPlacementTopLeft;
        self.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    }
    return self;
}

- (CALayer*)makeBackingLayer {
    CALayer* container = [CALayer layer];
    _metal = [CAMetalLayer layer];
    // The view answers for the layer's actions: no implicit animation of its frame.
    _metal.delegate = self;
    // Its picture keeps its size and its corner while the view changes size (the drawable
    // follows at once; nothing is stretched in between). As in the Qt app's view when shown.
    _metal.contentsGravity = kCAGravityBottomLeft;
    [container addSublayer:_metal];
    return container;
}

- (CAMetalLayer*)metalLayer {
    return _metal;
}

- (BOOL)isFlipped {
    return YES;
}

- (BOOL)isOpaque {
    return YES;
}

- (BOOL)wantsUpdateLayer {
    return YES;
}

- (void)updateLayer {
}

/// Input belongs to the content view under it.
- (NSView*)hitTest:(NSPoint)point {
    return nil;
}

- (void)fit {
    const CGFloat scale = self.window != nil ? self.window.backingScaleFactor : 1.0;
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    self.layer.contentsScale = scale;
    _metal.frame = self.layer.bounds;
    _metal.contentsScale = scale;
    CGSize pixels = _metal.bounds.size;
    pixels.width *= scale;
    pixels.height *= scale;
    _metal.drawableSize = pixels;
    [CATransaction commit];
    if (_owner != nullptr) {
        _owner->FramebufferSizeChanged();
    }
}

- (void)setFrameSize:(NSSize)size {
    [super setFrameSize:size];
    [self fit];
}

- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    [self fit];
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    [self fit];
}

@end

// ---- The content view ---------------------------------------------------------------------------

namespace {

/// macOS virtual key -> HID keyboard usage (Settings::NativeKeyboard::Keys), by key position.
int HidKey(unsigned short key) {
    static constexpr auto map = std::to_array<std::pair<unsigned short, int>>({
        {0x00, 4},  {0x0B, 5},  {0x08, 6},  {0x02, 7},  {0x0E, 8},  {0x03, 9},  {0x05, 10},
        {0x04, 11}, {0x22, 12}, {0x26, 13}, {0x28, 14}, {0x25, 15}, {0x2E, 16}, {0x2D, 17},
        {0x1F, 18}, {0x23, 19}, {0x0C, 20}, {0x0F, 21}, {0x01, 22}, {0x11, 23}, {0x20, 24},
        {0x09, 25}, {0x0D, 26}, {0x07, 27}, {0x10, 28}, {0x06, 29}, {0x12, 30}, {0x13, 31},
        {0x14, 32}, {0x15, 33}, {0x17, 34}, {0x16, 35}, {0x1A, 36}, {0x1C, 37}, {0x19, 38},
        {0x1D, 39}, {0x24, 40}, {0x35, 41}, {0x33, 42}, {0x30, 43}, {0x31, 44}, {0x1B, 45},
        {0x18, 46}, {0x21, 47}, {0x1E, 48}, {0x2A, 49}, {0x29, 51}, {0x27, 52}, {0x32, 53},
        {0x2B, 54}, {0x2F, 55}, {0x2C, 56}, {0x39, 57}, {0x7A, 58}, {0x78, 59}, {0x63, 60},
        {0x76, 61}, {0x60, 62}, {0x61, 63}, {0x62, 64}, {0x64, 65}, {0x65, 66}, {0x6D, 67},
        {0x67, 68}, {0x6F, 69}, {0x72, 73}, {0x73, 74}, {0x74, 75}, {0x75, 76}, {0x77, 77},
        {0x79, 78}, {0x7C, 79}, {0x7B, 80}, {0x7D, 81}, {0x7E, 82}, {0x47, 83}, {0x4B, 84},
        {0x43, 85}, {0x4E, 86}, {0x45, 87}, {0x4C, 88}, {0x53, 89}, {0x54, 90}, {0x55, 91},
        {0x56, 92}, {0x57, 93}, {0x58, 94}, {0x59, 95}, {0x5B, 96}, {0x5C, 97}, {0x52, 98},
        {0x41, 99}, {0x0A, 100}, {0x51, 103}, {0x69, 104}, {0x6B, 105}, {0x71, 106},
        {0x6A, 107}, {0x40, 108}, {0x4F, 109}, {0x50, 110}, {0x5A, 111}, {0x6E, 101},
        {0x5D, 137}, {0x5E, 135}, {0x66, 139}, {0x68, 136},
    });
    for (const auto& [mac, hid] : map) {
        if (mac == key) {
            return hid;
        }
    }
    return Settings::NativeKeyboard::None;
}

int HidModifiers(NSEventModifierFlags flags) {
    int modifier = 0;
    if ((flags & NSEventModifierFlagShift) != 0) {
        modifier |= 1 << Settings::NativeKeyboard::LeftShift;
    }
    if ((flags & NSEventModifierFlagControl) != 0) {
        modifier |= 1 << Settings::NativeKeyboard::LeftControl;
    }
    if ((flags & NSEventModifierFlagOption) != 0) {
        modifier |= 1 << Settings::NativeKeyboard::LeftAlt;
    }
    if ((flags & NSEventModifierFlagCommand) != 0) {
        modifier |= 1 << Settings::NativeKeyboard::LeftMeta;
    }
    return modifier;
}

/// The modifier flag a modifier key sets (0: not a modifier key).
NSEventModifierFlags FlagOfKey(unsigned short key) {
    switch (key) {
    case 0x38:
    case 0x3C:
        return NSEventModifierFlagShift;
    case 0x3B:
    case 0x3E:
        return NSEventModifierFlagControl;
    case 0x3A:
    case 0x3D:
        return NSEventModifierFlagOption;
    case 0x37:
    case 0x36:
        return NSEventModifierFlagCommand;
    case 0x39:
        return NSEventModifierFlagCapsLock;
    default:
        return 0;
    }
}

InputCommon::MouseButton ButtonOf(NSEvent* event) {
    switch (event.buttonNumber) {
    case 0:
        return InputCommon::MouseButton::Left;
    case 1:
        return InputCommon::MouseButton::Right;
    case 2:
        return InputCommon::MouseButton::Wheel;
    case 3:
        return InputCommon::MouseButton::Backward;
    case 4:
        return InputCommon::MouseButton::Forward;
    case 5:
        return InputCommon::MouseButton::Task;
    default:
        return InputCommon::MouseButton::Extra;
    }
}

} // namespace

@interface EGGameView : NSView
@property(nonatomic) GameWindow::Impl* owner;
@end

@implementation EGGameView {
    NSTrackingArea* _tracking;
}

- (instancetype)initWithFrame:(NSRect)frame {
    if ((self = [super initWithFrame:frame])) {
        self.wantsLayer = YES;
        self.layer.backgroundColor = NSColor.blackColor.CGColor;
        self.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    }
    return self;
}

- (BOOL)isFlipped {
    return YES;
}

- (BOOL)isOpaque {
    return YES;
}

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (BOOL)acceptsFirstMouse:(NSEvent*)event {
    return YES;
}

- (BOOL)resignFirstResponder {
    if (_owner != nullptr) {
        _owner->ReleaseInputs();
    }
    return [super resignFirstResponder];
}

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    if (_tracking != nil) {
        [self removeTrackingArea:_tracking];
    }
    _tracking = [[NSTrackingArea alloc]
        initWithRect:NSZeroRect
             options:NSTrackingMouseMoved | NSTrackingMouseEnteredAndExited |
                     NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect
               owner:self
            userInfo:nil];
    [self addTrackingArea:_tracking];
}

// Keyboard. A key reaches the game as the code its mapping stores (KeyCodes) and, for the
// console's own keyboard, as the key at that position.

- (void)keyDown:(NSEvent*)event {
    if (_owner == nullptr || event.isARepeat) {
        return;
    }
    auto* const keyboard = _owner->input->GetKeyboard();
    keyboard->SetKeyboardModifiers(HidModifiers(event.modifierFlags));
    keyboard->PressKeyboardKey(HidKey(event.keyCode));
    NSString* characters = event.charactersIgnoringModifiers;
    const char16_t character = characters.length > 0 ? [characters characterAtIndex:0] : 0;
    if (const int code = KeyCodes::FromMacKey(event.keyCode, character); code != 0) {
        keyboard->PressKey(code);
    }
}

- (void)keyUp:(NSEvent*)event {
    if (_owner == nullptr || event.isARepeat) {
        return;
    }
    auto* const keyboard = _owner->input->GetKeyboard();
    keyboard->SetKeyboardModifiers(HidModifiers(event.modifierFlags));
    keyboard->ReleaseKeyboardKey(HidKey(event.keyCode));
    NSString* characters = event.charactersIgnoringModifiers;
    const char16_t character = characters.length > 0 ? [characters characterAtIndex:0] : 0;
    if (const int code = KeyCodes::FromMacKey(event.keyCode, character); code != 0) {
        keyboard->ReleaseKey(code);
    }
}

- (void)flagsChanged:(NSEvent*)event {
    if (_owner == nullptr) {
        return;
    }
    auto* const keyboard = _owner->input->GetKeyboard();
    keyboard->SetKeyboardModifiers(HidModifiers(event.modifierFlags));
    const NSEventModifierFlags flag = FlagOfKey(event.keyCode);
    const int code = KeyCodes::FromMacKey(event.keyCode, 0);
    if (flag == 0 || code == 0) {
        return;
    }
    if ((event.modifierFlags & flag) != 0) {
        keyboard->PressKey(code);
    } else {
        keyboard->ReleaseKey(code);
    }
}

// Pointer

- (void)press:(NSEvent*)event {
    if (_owner == nullptr) {
        return;
    }
    const NSPoint pos = [self convertPoint:event.locationInWindow fromView:nil];
    const CGFloat scale = self.window.backingScaleFactor;
    const auto [touch_x, touch_y] = _owner->owner.TouchPoint(
        static_cast<u32>(std::max<CGFloat>(std::round(pos.x * scale), 0)),
        static_cast<u32>(std::max<CGFloat>(std::round(pos.y * scale), 0)));
    const auto button = ButtonOf(event);
    auto* const mouse = _owner->input->GetMouse();
    mouse->PressMouseButton(button);
    mouse->PressButton(static_cast<int>(pos.x), static_cast<int>(pos.y), button);
    mouse->PressTouchButton(touch_x, touch_y, button);
    _owner->PointerActivity();
}

- (void)release:(NSEvent*)event {
    if (_owner != nullptr) {
        _owner->input->GetMouse()->ReleaseButton(ButtonOf(event));
    }
}

- (void)move:(NSEvent*)event {
    if (_owner == nullptr) {
        return;
    }
    const NSSize size = self.bounds.size;
    const int center_x = static_cast<int>(size.width) / 2;
    const int center_y = static_cast<int>(size.height) / 2;
    const CGFloat scale = self.window.backingScaleFactor;
    auto* const mouse = _owner->input->GetMouse();
    if (_owner->captured) {
        // The pointer stays where it is; what the mouse moved by is what the game gets.
        const auto [touch_x, touch_y] = _owner->owner.TouchPoint(
            static_cast<u32>(center_x * scale), static_cast<u32>(center_y * scale));
        mouse->MouseMove(touch_x, touch_y);
        mouse->TouchMove(touch_x, touch_y);
        mouse->Move(center_x + static_cast<int>(std::lround(event.deltaX)),
                    center_y + static_cast<int>(std::lround(event.deltaY)), center_x, center_y);
        return;
    }
    const NSPoint pos = [self convertPoint:event.locationInWindow fromView:nil];
    const auto [touch_x, touch_y] = _owner->owner.TouchPoint(
        static_cast<u32>(std::max<CGFloat>(std::round(pos.x * scale), 0)),
        static_cast<u32>(std::max<CGFloat>(std::round(pos.y * scale), 0)));
    mouse->MouseMove(touch_x, touch_y);
    mouse->TouchMove(touch_x, touch_y);
    mouse->Move(static_cast<int>(pos.x), static_cast<int>(pos.y), center_x, center_y);
    _owner->PointerActivity();
}

- (void)mouseDown:(NSEvent*)event {
    [self press:event];
}
- (void)rightMouseDown:(NSEvent*)event {
    [self press:event];
}
- (void)otherMouseDown:(NSEvent*)event {
    [self press:event];
}
- (void)mouseUp:(NSEvent*)event {
    [self release:event];
}
- (void)rightMouseUp:(NSEvent*)event {
    [self release:event];
}
- (void)otherMouseUp:(NSEvent*)event {
    [self release:event];
}
- (void)mouseMoved:(NSEvent*)event {
    [self move:event];
}
- (void)mouseDragged:(NSEvent*)event {
    [self move:event];
}
- (void)rightMouseDragged:(NSEvent*)event {
    [self move:event];
}
- (void)otherMouseDragged:(NSEvent*)event {
    [self move:event];
}

- (void)scrollWheel:(NSEvent*)event {
    if (_owner == nullptr) {
        return;
    }
    // In the units of a wheel notch (120), as the mouse driver expects them.
    const CGFloat unit = event.hasPreciseScrollingDeltas ? 2.0 : 120.0;
    _owner->input->GetMouse()->MouseWheelChange(
        static_cast<int>(std::lround(event.scrollingDeltaX * unit)),
        static_cast<int>(std::lround(event.scrollingDeltaY * unit)));
}

@end

// ---- The window's delegate ----------------------------------------------------------------------

@interface EGGameWindowDelegate : NSObject <NSWindowDelegate>
@property(nonatomic) GameWindow::Impl* owner;
@end

@implementation EGGameWindowDelegate

- (BOOL)windowShouldClose:(NSWindow*)sender {
    // Closing the game window stops the game; the app quits from its menu.
    if (_owner != nullptr && _owner->events.close_requested) {
        _owner->events.close_requested();
    }
    return NO;
}

- (void)windowWillEnterFullScreen:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->ScreenChanged(GameWindow::Impl::Screen::Entering, "enters full screen");
    }
}

- (void)windowDidEnterFullScreen:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->ScreenChanged(GameWindow::Impl::Screen::Full, "is in full screen");
    }
}

- (void)windowDidFailToEnterFullScreen:(NSWindow*)window {
    if (_owner != nullptr) {
        _owner->ScreenChanged(GameWindow::Impl::Screen::Windowed, "did not get into full screen");
    }
}

- (void)windowWillExitFullScreen:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->ScreenChanged(GameWindow::Impl::Screen::Leaving, "leaves full screen");
    }
}

- (void)windowDidExitFullScreen:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->ScreenChanged(GameWindow::Impl::Screen::Windowed, "has left full screen");
    }
}

- (void)windowDidFailToExitFullScreen:(NSWindow*)window {
    if (_owner != nullptr) {
        _owner->ScreenChanged(GameWindow::Impl::Screen::Full, "did not get out of full screen");
    }
}

- (void)windowDidChangeOcclusionState:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->Away(); // macOS may order it in again after its last event
    }
}

- (void)windowDidMiniaturize:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->minimized = true;
    }
}

- (void)windowDidDeminiaturize:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->minimized = false;
    }
}

- (void)windowDidChangeScreen:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->PushScreenHdr();
    }
}

- (void)windowDidBecomeKey:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->UpdatePointer();
    }
}

- (void)windowDidResignKey:(NSNotification*)notification {
    if (_owner != nullptr) {
        _owner->ReleaseInputs();
        _owner->UpdatePointer();
    }
}

@end

// ---- GameWindow ---------------------------------------------------------------------------------

namespace NativeHost {

namespace {

class NoContext final : public Core::Frontend::GraphicsContext {};

/// As the Qt app's pointer timer.
constexpr NSTimeInterval HideDelay = 2.5;

} // namespace

GameWindow::Impl::Impl(GameWindow& owner_, Core::System& system_,
                       std::shared_ptr<InputCommon::InputSubsystem> input_, Events events_)
    : owner{owner_}, system{system_}, input{std::move(input_)}, events{std::move(events_)} {
    // Where the Qt app's window started: two thirds of the main screen, a little above the
    // middle. AppKit then keeps the frame the user gave it (autosave).
    const NSRect screen = NSScreen.screens.firstObject != nil ? NSScreen.screens.firstObject.frame
                                                              : NSMakeRect(0, 0, 1920, 1080);
    const CGFloat width = Layout::ScreenUndocked::Width;
    const CGFloat height = Layout::ScreenUndocked::Height;
    const NSRect rect = NSMakeRect(NSMidX(screen) - width / 2,
                                   NSMidY(screen) - height * 47 / 100, width, height);
    window = [[NSWindow alloc]
        initWithContentRect:rect
                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                            NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                    backing:NSBackingStoreBuffered
                      defer:YES];
    window.releasedWhenClosed = NO;
    window.title = @"MacGlantine";
    window.backgroundColor = NSColor.blackColor;
    window.tabbingMode = NSWindowTabbingModeDisallowed;
    [window setFrameAutosaveName:@"EGGameWindow"];

    content = [[EGGameView alloc] initWithFrame:[window contentRectForFrameRect:window.frame]];
    content.owner = this;
    window.contentView = content;
    [window makeFirstResponder:content];

    delegate = [[EGGameWindowDelegate alloc] init];
    delegate.owner = this;
    window.delegate = delegate;

    // Turning HDR on or off for a display changes its EDR headroom and posts this.
    screen_observer = [NSNotificationCenter.defaultCenter
        addObserverForName:NSApplicationDidChangeScreenParametersNotification
                    object:nil
                     queue:NSOperationQueue.mainQueue
                usingBlock:^(NSNotification*) {
                  PushScreenHdr();
                }];
    PushScreenHdr();
}

// The HDR state of the screen showing the window, for the display service and the presenter. An
// HDR frame is relative to the screen's SDR white (EDR 1.0); the game is told its paper white is
// at BT.2408's 203 nits and its peak at the screen's potential headroom above that: macOS raises
// the current headroom while HDR content shows (smoke v2 on an external HDR TV: 8x brighter than
// 4x with a current headroom of 4.48 logged before). Capped at 16x (Pro Display XDR).
void GameWindow::Impl::PushScreenHdr() {
    constexpr float PaperWhite = 203.0f;
    constexpr float MaxHeadroom = 16.0f;
    // For Auto only. Screens without real HDR report a potential headroom of 2.0 (reported for
    // MacBook Air; it exists only while the brightness is turned down). XDR screens report 16 by default.
    constexpr float HdrScreenHeadroom = 2.1f;
    NSScreen* const screen = window.screen != nil ? window.screen : NSScreen.mainScreen;
    std::optional<Common::DisplayHdrInfo> info;
    if (screen != nil) {
        const float headroom =
            static_cast<float>(screen.maximumPotentialExtendedDynamicRangeColorComponentValue);
        info = Common::DisplayHdrInfo{
            .hdr_enabled = headroom >= HdrScreenHeadroom,
            .max_luminance = PaperWhite * std::clamp(headroom, 1.0f, MaxHeadroom),
            .sdr_white_level = PaperWhite,
        };
    }
    if (Common::DisplayHdrMonitor::Instance().Update(info)) {
        LOG_INFO(Frontend, "Screen HDR: {} (potential EDR headroom {:.2f}, current {:.2f})",
                 info && info->hdr_enabled ? "on" : "off",
                 screen != nil ? screen.maximumPotentialExtendedDynamicRangeColorComponentValue : 0.0,
                 screen != nil ? screen.maximumExtendedDynamicRangeColorComponentValue : 0.0);
    }
}

GameWindow::Impl::~Impl() {
    *alive = false;
    SetCaptured(false);
    [hide_timer invalidate];
    [NSNotificationCenter.defaultCenter removeObserver:screen_observer];
    content.owner = nullptr;
    delegate.owner = nullptr;
    render.owner = nullptr;
    window.delegate = nil;
    [window orderOut:nil];
}

void GameWindow::Impl::FramebufferSizeChanged() {
    NSView* const view = render != nil ? static_cast<NSView*>(render) : static_cast<NSView*>(content);
    const CGFloat scale = window.backingScaleFactor;
    const NSSize size = view.bounds.size;
    owner.UpdateCurrentFramebufferLayout(static_cast<u32>(size.width * scale),
                                         static_cast<u32>(size.height * scale));
}

void GameWindow::Impl::ScreenChanged(Screen to, const char* event) {
    LOG_INFO(Frontend, "Game window: {}", event);
    screen = to;
    asked = false;
    Away();
}

/// The one place that puts the window away after PutAway. Ordered out while macOS takes it in or
/// out of full screen, its Space would be stranded, or macOS would order it in again.
void GameWindow::Impl::Away() {
    if (!away) {
        return;
    }
    switch (screen) {
    case Screen::Windowed:
        if (gone || window.isVisible) {
            LOG_INFO(Frontend, "Game window: put away{}", gone ? "" : " again");
            [window orderOut:nil];
            owner.UpdatePointer();
        }
        if (const auto report = std::exchange(gone, nullptr)) {
            report();
        }
        break;
    case Screen::Full: {
        // On the next turn: the shell may have asked already, and this can be inside an event.
        // Once per event, and not after the 3 s.
        if (asked || !gone) {
            break;
        }
        asked = true;
        const std::weak_ptr<bool> token{alive};
        dispatch_async(dispatch_get_main_queue(), ^{
          const auto here = token.lock();
          if (here && *here && away && screen == Screen::Full) {
              [window toggleFullScreen:nil];
          }
        });
        break;
    }
    case Screen::Entering:
    case Screen::Leaving:
        break; // The next event
    }
}

void GameWindow::Impl::ReleaseInputs() {
    input->GetKeyboard()->ReleaseAllKeys();
    input->GetTouchScreen()->ReleaseAllTouch();
    input->GetMouse()->ReleaseAllButtons();
}

void GameWindow::Impl::SetCaptured(bool capture) {
    if (capture == captured) {
        return;
    }
    captured = capture;
    if (capture) {
        // From the middle of the picture, so the moves arrive wherever the pointer was.
        const NSRect in_window = [content convertRect:content.bounds toView:nil];
        const NSRect on_screen = [window convertRectToScreen:in_window];
        const CGFloat top = NSMaxY(NSScreen.screens.firstObject.frame);
        CGWarpMouseCursorPosition(CGPointMake(NSMidX(on_screen), top - NSMidY(on_screen)));
        CGAssociateMouseAndMouseCursorPosition(false);
        [NSCursor hide];
    } else {
        CGAssociateMouseAndMouseCursorPosition(true);
        [NSCursor unhide];
    }
}

void GameWindow::Impl::UpdatePointer() {
    const bool running = events.game_running && events.game_running();
    const bool ours = running && window.isVisible && window.isKeyWindow && NSApp.isActive;
    // Mouse as stick: the pointer is the game's while its window has the keyboard.
    SetCaptured(ours && Settings::values.mouse_panning.GetValue() &&
                !Settings::values.mouse_enabled.GetValue());
    [hide_timer invalidate];
    hide_timer = nil;
    if (!ours || captured || !ShellSettings::values.hide_mouse.GetValue()) {
        return;
    }
    const std::weak_ptr<bool> token{alive};
    hide_timer = [NSTimer scheduledTimerWithTimeInterval:HideDelay
                                                 repeats:NO
                                                   block:^(NSTimer*) {
                                                     const auto here = token.lock();
                                                     if (!here || !*here) {
                                                         return;
                                                     }
                                                     hide_timer = nil;
                                                     const NSPoint at = [content
                                                         convertPoint:window
                                                                          .mouseLocationOutsideOfEventStream
                                                             fromView:nil];
                                                     if (window.isKeyWindow &&
                                                         NSPointInRect(at, content.bounds)) {
                                                         [NSCursor setHiddenUntilMouseMoves:YES];
                                                     }
                                                   }];
}

void GameWindow::Impl::PointerActivity() {
    if (hide_timer != nil) {
        hide_timer.fireDate = [NSDate dateWithTimeIntervalSinceNow:HideDelay];
    } else if (ShellSettings::values.hide_mouse.GetValue()) {
        UpdatePointer();
    }
}

NSSize GameWindow::Impl::TargetSize(bool docked) const {
    const u32 width = docked ? Layout::ScreenDocked::Width : Layout::ScreenUndocked::Width;
    const u32 height = docked ? Layout::ScreenDocked::Height : Layout::ScreenUndocked::Height;
    const float aspect_ratio = Layout::EmulationAspectRatio(
        Settings::values.aspect_ratio.GetValue(), static_cast<float>(height) / width);
    CGFloat target_h = height;
    CGFloat target_w = std::round(height / aspect_ratio);
    NSScreen* const screen = window.screen != nil ? window.screen : NSScreen.mainScreen;
    if (screen != nil) {
        const NSSize available = screen.visibleFrame.size;
        if (available.width > 0 && available.height > 0 &&
            (target_w > available.width || target_h > available.height)) {
            const CGFloat scale =
                std::min(available.width / target_w, available.height / target_h);
            target_w = std::max<CGFloat>(1, std::round(target_w * scale));
            target_h = std::max<CGFloat>(1, std::round(target_h * scale));
        }
    }
    return NSMakeSize(target_w, target_h);
}

GameWindow::GameWindow(Core::System& system,
                       std::shared_ptr<InputCommon::InputSubsystem> input_subsystem, Events events)
    : impl{std::make_unique<Impl>(*this, system, std::move(input_subsystem), std::move(events))} {
    window_info.type = Core::Frontend::WindowSystemType::Cocoa;
}

GameWindow::~GameWindow() = default;

void GameWindow::OnFrameDisplayed() {
    if (impl->first_frame.exchange(true)) {
        return;
    }
    const std::weak_ptr<bool> token{impl->alive};
    Impl* const self = impl.get();
    const u64 of_target = impl->target;
    dispatch_async(dispatch_get_main_queue(), ^{
      const auto here = token.lock();
      if (here && *here && of_target == self->target && self->events.first_frame) {
          self->events.first_frame();
      }
    });
}

std::unique_ptr<Core::Frontend::GraphicsContext> GameWindow::CreateSharedContext() const {
    return std::make_unique<NoContext>();
}

bool GameWindow::IsShown() const {
    return !impl->minimized;
}

bool GameWindow::InitRenderTarget() {
    ReleaseRenderTarget();
    ++impl->target;
    impl->first_frame = false;

    impl->render = [[EGRenderView alloc] initWithFrame:impl->content.bounds];
    impl->render.owner = impl.get();
    [impl->content addSubview:impl->render];

    window_info.type = Core::Frontend::WindowSystemType::Cocoa;
    window_info.render_surface = (__bridge void*)impl->render.metalLayer;
    window_info.render_surface_scale = static_cast<float>(impl->window.backingScaleFactor);
    impl->PushScreenHdr();

    const auto minimum = GetActiveConfig().min_client_area_size;
    impl->window.contentMinSize =
        NSMakeSize(std::max<u32>(minimum.first, 1), std::max<u32>(minimum.second, 1));
    impl->FramebufferSizeChanged();
    return true;
}

void GameWindow::ReleaseRenderTarget() {
    if (impl->render != nil) {
        impl->render.owner = nullptr;
        [impl->render removeFromSuperview];
        impl->render = nil;
        ++impl->target;
    }
    window_info.render_surface = nullptr;
}

bool GameWindow::IsLoadingComplete() const {
    return impl->first_frame;
}

void GameWindow::ResetSize(bool docked) {
    if (IsFullScreen() || impl->screen != Impl::Screen::Windowed) {
        return;
    }
    const NSSize target = impl->TargetSize(docked);
    const NSRect old_frame = impl->window.frame;
    NSRect frame = [impl->window frameRectForContentRect:NSMakeRect(0, 0, target.width, target.height)];
    frame.origin.x = NSMinX(old_frame);
    frame.origin.y = NSMaxY(old_frame) - NSHeight(frame);
    [impl->window setFrame:frame display:impl->window.isVisible];
}

void GameWindow::Show(bool activate) {
    impl->away = false;
    impl->gone = nullptr;
    if (NativeShell::Host::Quiet()) {
        // Parked before it is shown: the shell's own parking runs on the main queue, which a
        // boot can hold up.
        impl->window.collectionBehavior |= NSWindowCollectionBehaviorTransient |
                                           NSWindowCollectionBehaviorIgnoresCycle |
                                           NSWindowCollectionBehaviorStationary;
        impl->window.level = CGWindowLevelForKey(kCGDesktopWindowLevelKey) - 1;
    }
    if (activate) {
        [impl->window makeKeyAndOrderFront:nil];
        [NSApp activate];
    } else {
        [impl->window orderFront:nil];
    }
    [impl->window makeFirstResponder:impl->content];
    impl->UpdatePointer();
}

void GameWindow::Hide() {
    impl->SetCaptured(false);
    impl->ReleaseInputs();
    [impl->window orderOut:nil];
    impl->UpdatePointer();
}

void GameWindow::PutAway(std::function<void()> gone) {
    impl->SetCaptured(false);
    impl->ReleaseInputs();
    impl->away = true;
    impl->gone = std::move(gone);
    const u64 number = ++impl->away_number;
    impl->Away();
    if (!impl->gone) {
        return;
    }
    // Should macOS's event never come: the Library is reached all the same. The window is not
    // ordered out for that, and still goes when the event comes late.
    Impl* const window = impl.get();
    const std::weak_ptr<bool> token{impl->alive};
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
      const auto here = token.lock();
      if (!here || !*here || number != window->away_number || !window->gone) {
          return;
      }
      LOG_WARNING(Frontend, "Game window: not out of full screen after 3 s; the Library comes "
                            "without that");
      std::exchange(window->gone, nullptr)();
    });
}

bool GameWindow::IsVisible() const {
    return impl->window.isVisible && !impl->away;
}

bool GameWindow::IsFullScreen() const {
    return (impl->window.styleMask & NSWindowStyleMaskFullScreen) != 0;
}

void* GameWindow::View() const {
    return (__bridge void*)impl->content;
}

void GameWindow::SetTitle(const std::string& title) {
    NSString* text = [NSString stringWithUTF8String:title.c_str()];
    impl->window.title = text != nil ? text : @"";
}

bool GameWindow::ExpectedFrame(bool docked, double* frame) {
    if (impl->window.isVisible) {
        return false;
    }
    ResetSize(docked);
    NSWindow* const window = impl->window;
    NSScreen* screen = NSScreen.screens.firstObject;
    const NSRect asked = window.frame;
    for (NSScreen* candidate in NSScreen.screens) {
        if (NSPointInRect(NSMakePoint(NSMidX(asked), NSMidY(asked)), candidate.frame)) {
            screen = candidate;
            break;
        }
    }
    // As AppKit will place it when it is ordered in (a titled window is kept on its screen and
    // under the menu bar).
    const NSRect placed = [window constrainFrameRect:asked toScreen:screen];
    if (NSWidth(placed) < 1 || NSHeight(placed) < 1) {
        return false;
    }
    const CGFloat bar = NSHeight(placed) - NSHeight([window contentRectForFrameRect:placed]);
    LOG_INFO(Frontend, "native host: game window expected at {},{} {}x{} (asked {}x{}, title bar {})",
             NSMinX(placed), NSMinY(placed), NSWidth(placed), NSHeight(placed), NSWidth(asked),
             NSHeight(asked), bar);
    frame[0] = NSMinX(placed);
    frame[1] = NSMinY(placed);
    frame[2] = NSWidth(placed);
    frame[3] = NSHeight(placed);
    frame[4] = bar;
    return true;
}

namespace {

/// Asks the renderer for its next frame at `layout` and writes it to `path` (PNG, or JPEG at
/// quality 0.85) through a temporary file next to it. `done` runs on the main thread with
/// whether the file is in place (also at once when no request could be made), unless the
/// window is gone by then.
void RequestCapture(Core::System& system, std::weak_ptr<bool> token,
                    const std::string& path, const Layout::FramebufferLayout& layout, bool jpeg,
                    std::function<void(bool)> done) {
    auto& renderer = system.Renderer();
    if (renderer.IsScreenshotPending()) {
        LOG_WARNING(Render,
                    "A screenshot is already requested or in progress, ignoring the request");
        done(false);
        return;
    }
    const u32 width = layout.width;
    const u32 height = layout.height;
    // One buffer per request, owned by its callback: the renderer's thread fills and encodes it
    // whatever happens to the window or to a later request meanwhile.
    const auto pixels_buffer =
        std::make_shared<std::vector<u8>>(static_cast<std::size_t>(width) * height * 4);
    // Called on the renderer's thread with the pixels in place (BGRX, 8 bits each).
    renderer.RequestScreenshot(
        pixels_buffer->data(),
        [token, pixels_buffer, path, width, height, jpeg, done](bool invert_y) {
            const std::size_t stride = static_cast<std::size_t>(width) * 4;
            if (invert_y) {
                std::vector<u8> row(stride);
                u8* const pixels = pixels_buffer->data();
                for (u32 y = 0; y < height / 2; ++y) {
                    u8* const upper = pixels + y * stride;
                    u8* const lower = pixels + (height - 1 - y) * stride;
                    std::memcpy(row.data(), upper, stride);
                    std::memcpy(upper, lower, stride);
                    std::memcpy(lower, row.data(), stride);
                }
            }
            const std::string temporary = path + ".tmp";
            bool saved = false;
            @autoreleasepool {
                CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                CGDataProviderRef provider = CGDataProviderCreateWithData(
                    nullptr, pixels_buffer->data(), pixels_buffer->size(), nullptr);
                CGImageRef image = CGImageCreate(
                    width, height, 8, 32, stride, space,
                    static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipFirst) |
                        static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Little),
                    provider, nullptr, false, kCGRenderingIntentDefault);
                NSURL* url =
                    [NSURL fileURLWithPath:[NSString stringWithUTF8String:temporary.c_str()]];
                CFStringRef type = (__bridge CFStringRef)(jpeg ? UTTypeJPEG : UTTypePNG).identifier;
                CGImageDestinationRef destination =
                    url != nil ? CGImageDestinationCreateWithURL((__bridge CFURLRef)url, type, 1,
                                                                 nullptr)
                               : nullptr;
                if (destination != nullptr && image != nullptr) {
                    NSDictionary* options =
                        jpeg ? @{(__bridge NSString*)kCGImageDestinationLossyCompressionQuality : @0.85}
                             : nil;
                    CGImageDestinationAddImage(destination, image,
                                               (__bridge CFDictionaryRef)options);
                    saved = CGImageDestinationFinalize(destination);
                }
                if (destination != nullptr) {
                    CFRelease(destination);
                }
                CGImageRelease(image);
                CGDataProviderRelease(provider);
                CGColorSpaceRelease(space);
            }
            saved = saved && std::rename(temporary.c_str(), path.c_str()) == 0;
            if (!saved) {
                std::remove(temporary.c_str());
                LOG_ERROR(Frontend, "Failed to save the frame to \"{}\"", path);
            }
            dispatch_async(dispatch_get_main_queue(), ^{
              const auto here = token.lock();
              if (here && *here) {
                  done(saved);
              }
            });
        },
        layout);
}

} // namespace

void GameWindow::CaptureScreenshot(const std::string& path) {
    const Layout::FramebufferLayout layout{[]() {
        u32 height = ShellSettings::values.screenshot_height.GetValue();
        if (height == 0) {
            height = Settings::IsDockedMode() ? Layout::ScreenDocked::Height
                                              : Layout::ScreenUndocked::Height;
            height *= Settings::values.resolution_info.up_factor;
        }
        const u32 width =
            ShellSettings::CalculateWidth(height, Settings::values.aspect_ratio.GetValue());
        return Layout::DefaultFrameLayout(width, height);
    }()};
    if (impl->system.Renderer().IsScreenshotPending()) {
        return; // The key was pressed twice: the first one's picture is on its way.
    }
    Impl* const self = impl.get();
    RequestCapture(impl->system, impl->alive, path, layout, false, [self, path](bool saved) {
        if (saved) {
            LOG_INFO(Frontend, "Screenshot saved to \"{}\"", path);
        }
        if (self->events.screenshot_saved) {
            self->events.screenshot_saved(saved ? path : std::string{});
        }
    });
}

void GameWindow::CapturePicture(const std::string& path, u32 height,
                                std::function<void(bool)> done) {
    const u32 width =
        ShellSettings::CalculateWidth(height, Settings::values.aspect_ratio.GetValue());
    RequestCapture(impl->system, impl->alive, path,
                   Layout::DefaultFrameLayout(width, height), true, std::move(done));
}

void GameWindow::UpdatePointer() {
    impl->UpdatePointer();
}

} // namespace NativeHost
