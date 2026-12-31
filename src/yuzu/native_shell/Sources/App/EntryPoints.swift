// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// C entry points the bridge calls (declared in bridge/eg_shell.h). All run on the main thread;
// pointer arguments become Sendable values before entering the main actor (Swift 6).

import AppKit

@_cdecl("eg_shell_start")
public func eg_shell_start() {
    MainActor.assumeIsolated {
        let shell = Shell()
        Shell.shared = shell
        shell.start()
    }
}

@_cdecl("eg_shell_game_window")
public func eg_shell_game_window(_ view: UnsafeMutableRawPointer?) {
    let address = view.map { UInt(bitPattern: $0) } ?? 0
    MainActor.assumeIsolated {
        let nsView = UnsafeMutableRawPointer(bitPattern: address)
            .map { Unmanaged<NSView>.fromOpaque($0).takeUnretainedValue() }
        Shell.shared?.gameWindow(view: nsView)
    }
}

@_cdecl("eg_shell_session_changed")
public func eg_shell_session_changed() {
    MainActor.assumeIsolated { Shell.shared?.sessionChanged() }
}

@_cdecl("eg_shell_library_changed")
public func eg_shell_library_changed() {
    MainActor.assumeIsolated { Shell.shared?.libraryChanged() }
}

@_cdecl("eg_shell_settings_changed")
public func eg_shell_settings_changed() {
    MainActor.assumeIsolated { Shell.shared?.settingsChanged() }
}

@_cdecl("eg_shell_modal_changed")
public func eg_shell_modal_changed(_ active: Bool) {
    MainActor.assumeIsolated { Shell.shared?.modalChanged(active) }
}

@_cdecl("eg_shell_reopen")
public func eg_shell_reopen() {
    MainActor.assumeIsolated { Shell.shared?.reopen() }
}

@_cdecl("eg_shell_open_game")
public func eg_shell_open_game(_ path: UnsafePointer<CChar>?) {
    let file = path.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.openFromFinder(file) }
}

@_cdecl("eg_shell_message")
public func eg_shell_message(_ level: Int32, _ text: UnsafePointer<CChar>?) {
    let message = text.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.message(level: Int(level), text: message) }
}

@_cdecl("eg_shell_confirm")
public func eg_shell_confirm(_ action: Int32, _ reason: Int32) {
    MainActor.assumeIsolated {
        Shell.shared?.confirm(ConfirmAction(rawValue: action) ?? .stop, exitLocked: reason & 2 != 0,
                              byPad: reason & 4 != 0)
    }
}

@_cdecl("eg_shell_loading")
public func eg_shell_loading(_ stage: Int32, _ value: UInt64, _ total: UInt64) {
    MainActor.assumeIsolated { Shell.shared?.game.loading(stage: Int(stage), value: value, total: total) }
}

@_cdecl("eg_shell_shaders_building")
public func eg_shell_shaders_building(_ count: Int32) {
    MainActor.assumeIsolated { Shell.shared?.game.shadersBuilding(Int(count)) }
}

@_cdecl("eg_shell_stats")
public func eg_shell_stats(_ fps: Double, _ frameMs: Double, _ speed: Double) {
    MainActor.assumeIsolated { Shell.shared?.game.stats(fps: fps, frameMs: frameMs, speed: speed) }
}

@_cdecl("eg_shell_screenshot_saved")
public func eg_shell_screenshot_saved(_ path: UnsafePointer<CChar>?) {
    let file = path.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.game.screenshotSaved(file) }
}

@_cdecl("eg_shell_cover_captured")
public func eg_shell_cover_captured(_ path: UnsafePointer<CChar>?) {
    let file = path.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.game.coverCaptured(file) }
}

@_cdecl("eg_shell_load_failed")
public func eg_shell_load_failed(_ json: UnsafePointer<CChar>?) {
    let text = json.map { String(cString: $0) } ?? "{}"
    MainActor.assumeIsolated { Shell.shared?.loadFailed(json: text) }
}

@_cdecl("eg_shell_guest_error")
public func eg_shell_guest_error(_ text: UnsafePointer<CChar>?) {
    let message = text.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.game.guestError(message) }
}

@_cdecl("eg_shell_graphics_fault")
public func eg_shell_graphics_fault(_ kind: Int32) {
    // (2: out of graphics memory; 3: the graphics chip stands still; 1: the graphics device was
    // lost for another reason.)
    MainActor.assumeIsolated {
        Shell.shared?.graphicsFault(outOfMemory: kind == 2, chipStands: kind == 3)
    }
}

@_cdecl("eg_shell_next_question")
public func eg_shell_next_question(_ what: Int32) {
    MainActor.assumeIsolated { Shell.shared?.nextQuestion(what) }
}

@_cdecl("eg_shell_relaunch_needed")
public func eg_shell_relaunch_needed(_ text: UnsafePointer<CChar>?) {
    let message = text.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.relaunchNeeded(message) }
}

@_cdecl("eg_shell_task")
public func eg_shell_task(_ json: UnsafePointer<CChar>?) {
    let text = json.map { String(cString: $0) } ?? "{}"
    MainActor.assumeIsolated {
        if let shell = Shell.shared { shell.tasks.event(json: text, shell: shell) }
    }
}

@_cdecl("eg_shell_applet")
public func eg_shell_applet(_ json: UnsafePointer<CChar>?) {
    let text = json.map { String(cString: $0) } ?? "{}"
    MainActor.assumeIsolated {
        if let shell = Shell.shared { shell.applets.event(json: text, shell: shell) }
    }
}

@_cdecl("eg_shell_leave_full_screen")
public func eg_shell_leave_full_screen() {
    MainActor.assumeIsolated { Shell.shared?.game.leaveFullScreen() }
}

@_cdecl("eg_shell_toggle_full_screen")
public func eg_shell_toggle_full_screen() {
    MainActor.assumeIsolated { Shell.shared?.game.toggleFullScreen() }
}

@_cdecl("eg_shell_game_bar_pad")
public func eg_shell_game_bar_pad() {
    MainActor.assumeIsolated { Shell.shared?.game.padAsksForBar() }
}

@_cdecl("eg_shell_choose_amiibo")
public func eg_shell_choose_amiibo() {
    MainActor.assumeIsolated { Shell.shared?.chooseAmiibo() }
}

@_cdecl("eg_shell_pad_step")
public func eg_shell_pad_step(_ step: Int32) {
    MainActor.assumeIsolated { Shell.shared?.game.padStep(Int(step)) }
}

@_cdecl("eg_shell_seat_lost")
public func eg_shell_seat_lost(_ player: Int32, _ name: UnsafePointer<CChar>?) {
    let text = name.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated { Shell.shared?.game.seatLost(player: Int(player), name: text) }
}

@_cdecl("eg_shell_dock_menu")
public func eg_shell_dock_menu() -> UnsafeMutableRawPointer? {
    // The address crosses the actor boundary as a number (pointers are not Sendable).
    let address: UInt = MainActor.assumeIsolated {
        guard let shell = Shell.shared else { return 0 }
        return UInt(bitPattern: Unmanaged.passUnretained(DockMenu.menu(shell)).toOpaque())
    }
    return UnsafeMutableRawPointer(bitPattern: address)
}

@_cdecl("eg_shell_continue_activity")
public func eg_shell_continue_activity(_ id: UnsafePointer<CChar>?) {
    let identifier = id.map { String(cString: $0) } ?? ""
    MainActor.assumeIsolated {
        if let shell = Shell.shared { Spotlight.open(identifier, shell: shell) }
    }
}
