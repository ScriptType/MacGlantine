// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// EDEN_NX2_UI_SCRIPT=<file> (registry test row): scripted checks of the native UI without
// pointer automation (the windows may be on another Space). One step per line, '#' comments:
//   settings [pane]     open Settings (general, system, ..., switches, buildInfo)
//   search <text>       type into the Settings search ("search" alone clears it)
//   set <id> <value>    change a row as its control would ("-" = unset/default)
//   on <id> | off <id>  toggle rows
//   reset <id>          Reset to Default
//   expand <pane>       open the pane's Advanced disclosure
//   scrollto <id>       bring a row of the shown pane into view
//   scope all|now       "Show: All | Adjustable now" while a game runs
//   info <id>           open the row's "Learn more"
//   dump <id>           log the row's state (shown value, source, pending, modified)
//   counts              log pending / relaunch / environment counts
//   pad a|b             a controller's press, wherever it steers now
//   relaunch            as the "Relaunch" buttons; the script goes on in the new instance
//   boot <path>         start a game; stop / restart take the normal paths (they may ask)
//   play <title>        the Library's Play on the first game whose title contains <title>
//   games               log the Library's games (title, state, path)
//   rescan              rescan the game folders; coverinfo logs each game's picture source,
//                       file and generated-cover file; cover <title id> <image>|- sets/removes
//                       the cover, dropcover <title id> <file> drops a file on its tile,
//                       capturecover is the game bar's Use as Cover
//   library             show the Library window
//   welcome skip|<step> the welcome flow: skip it, or go to hello|keys|firmware|games|controller|
//                       picture|ready
//   removefolder <path> Settings > Library & Data: remove a game folder
//   addgames <path>     the Library's Add Games with this file or folder
//   installkeys <path>  what Settings > Firmware > Install Keys does with the chosen file
//   verifyinstalled     Develop > Verify Installed Contents; verifygame <title> checks a game file
//   installfirmware <path>  Install Firmware with this folder or .zip; task logs the task sheet's
//                       state, endtask closes it (its Done)
//   uncapped on|off     the Frame rate row
//   session             log the session phase (and why it is paused: reason=user|background|sleep|
//                       controller|away)
//   pointer             a pointer move over the game (summons the game bar)
//   bar show|hide       the game bar; quick: More… (Quick Settings) on/off
//   cycle <id>          click a bar cycler (vsync_mode, scaling_filter, anti_aliasing)
//   barstate            log the bar's values and which chrome pieces are shown
//   pause on|off        Pause / Resume; screenshot: Game > Screenshot
//   autopause sleep|away  what the Mac's sleep / away (lock, screen saver) notifications do;
//                       autopause controller: pauseForLostSeat(player 1, "Test pad") (logs the result)
//   notify sleep|screens|switch  post the workspace's sleep / display sleep / user switch
//                       notification in this process (the real observers answer it);
//                       notify resign|become: the app's own deactivation / activation
//   setting <id> <v>    eg_settings_change without the Settings window
//   alert               log the open confirmation; answer <button>|suppress|dismiss answers it
//                       (dismiss: OK on the load failure sheet)
//   forcestop           the closing sheet's Force Stop
//   closingdemo         show the closing sheet in its Force Stop state; endclosing ends it
//   command <id> [arg]  a command of the host by its id (eg_command_list_json)
//   guesterror <text>   what the core's fatal-error notification does
//   keeprunning         the banner's Keep Running
//   exportdiag <zip>    Export Diagnostics without the save panel
//   wait <seconds>
//   mark <name>         log "ui-script: mark <name> window <number>" (a capture point for tools)
//   gamesettings <title>  open "Settings for this game" on the first game whose title contains it;
//                       gameset <id> <value|-> changes a row in it ("-" = same as all games);
//                       endgamesettings closes it
//   controllers [n]     open Customize Buttons (on player n); endcontrollers closes it (keeps)
//   appletdemo keyboard|check|error|hide  a game's keyboard or error request, as a demo
//   mapkey <target> <keycode> <char>  map a target ("button:0", "stick:0:up") of the shown
//                       player to a key; bindings logs the player's first mappings;
//                       revertcontrollers is the sheet's Revert Changes
//   users               log the console's users; adduser, renameuser <index> <new name>,
//                       removeuser <index>, undouser act as the Profiles pane does
//   watch               log whether the controller watch is armed and how many controllers it lists
//   hud                 log the HUD's settings, its last values and which pieces are shown
//   closesettings       close the Settings window (as its close button does)
//   history <title>     log the save history of the first game whose title contains <title>
//                       (index, id, kind, ended, played, bytes, unclean, restorable; undo id)
//   restore <title> <i> restore copy i of that list; undorestore <title> undoes the last
//                       restore; clearhistory <title> deletes the game's copies
//                       (EDEN_NX2_HISTORY_FAULT=<step> ends the process inside a restore);
//                       historykeep: keep the save as it is after a restore that could not be undone
//   historysheet <title>  open the game's Save History sheet; historypad left|right|a|b|y presses
//                       as a controller does; historystate logs the sheet; endhistory closes it
//   cmdq                Cmd+Q without ending the script; quit: the normal quit path (last step)
//   movein scan         log what Move-in finds (eg_movein_scan_json; EDEN_NX2_MOVEIN_ROOT: a fake home)
//   movein run <source> [<choice json>]  copy from a source (queued task "movein"; "task" logs it);
//                       the JSON as eg_movein_run's, its "source" set to <source>
//   movein undo         undo the newest move-in; movein state logs its manifest
//   movein card         log the Move-in card's model (sources, switches, outcome); movein sheet
//                       opens Settings > Overview's Move In sheet, movein copy presses its Copy,
//                       movein endsheet closes it; movein off <part> switches a part off
//                       (keys|firmware|saves|playtime|folders); movein pad up|down|left|right|a|b
//                       steps the card as the controller does (AppPad .moveIn)
//   dockmenu [n]        log the Dock menu's entries (title, enabled, subtitle); with n: choose entry n
//   spotlight           log what Spotlight would hold (ui.spotlight, items, their hash; scripted
//                       runs never write the system index); spotlightopen <title id> is a chosen result
// Every step is logged with a "ui-script:" prefix.
// Stop trigger: once the file <script>.stop exists the script quits the app through the normal
// quit path at the next step (waits are checked every second; also after the last step), so a
// run can be ended from outside without killing the process. A quit that is not answered within
// 30 s ends the process with status 70 and an ERROR line (UIScript.quit).

import AppKit

@MainActor
enum UIScript {
    static func startIfRequested(shell: Shell) {
        let path = SettingsBridge.uiScript
        guard !path.isEmpty else { return }
        guard let text = try? String(contentsOfFile: path, encoding: .utf8) else {
            Log.write("ui-script: cannot read \(path)")
            return
        }
        let steps = text.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !$0.hasPrefix("#") }
        Log.write("ui-script: \(steps.count) steps from \(path)")
        // A scripted run usually has every window covered: without this the system naps the
        // app and its timers come minutes late (seen in a test run, 2026-12-04).
        activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiatedAllowingIdleSystemSleep],
                                                        reason: "UI script")
        // Another game started a new instance of the app: the script goes on behind that step.
        run(steps[min(SettingsBridge.uiScriptNext, steps.count)...], shell: shell)
    }

    private static var activity: NSObjectProtocol?

    /// The script is over: the app may nap again like any other.
    private static func endActivity() {
        if let activity { ProcessInfo.processInfo.endActivity(activity) }
        activity = nil
    }

    private static var stopRequested: Bool {
        FileManager.default.fileExists(atPath: SettingsBridge.uiScript + ".stop")
    }

    /// The script's end of the app: the normal quit path, watched. A quit that is not answered
    /// (a sheet nobody closes, a question nobody answers) must not leave the run's process
    /// behind: after 15 s every open sheet is ended and the quit asked once more; after another
    /// 15 s the process ends itself with an error status.
    private static func quit(_ shell: Shell, again: Bool = false) {
        shell.quit()
        DispatchQueue.main.asyncAfter(deadline: .now() + 15) {
            MainActor.assumeIsolated {
                guard again else {
                    Log.write("ui-script: ERROR quit not answered after 15 s; ending open sheets and asking again")
                    for window in NSApp.windows {
                        if let sheet = window.attachedSheet {
                            window.endSheet(sheet)
                            sheet.orderOut(nil)
                        }
                    }
                    quit(shell, again: true)
                    return
                }
                Log.write("ui-script: ERROR quit not answered after 30 s; the process ends itself")
                exit(70)
            }
        }
    }

    /// A script that ended without "quit": the stop trigger still ends the run.
    private static func awaitStop(_ shell: Shell) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
            MainActor.assumeIsolated {
                if stopRequested {
                    Log.write("ui-script: stop trigger found, quitting")
                    quit(shell)
                } else {
                    awaitStop(shell)
                }
            }
        }
    }

    /// The first Library game whose title contains `query` (logged when there is none).
    private static func scriptGame(_ shell: Shell, _ query: String) -> LibraryGame? {
        let game = shell.library.games.first { $0.displayTitle.localizedCaseInsensitiveContains(query) }
        if game == nil { Log.write("ui-script: no game matches \(query)") }
        return game
    }

    private static func run(_ steps: ArraySlice<String>, shell: Shell) {
        guard let step = steps.first else {
            Log.write("ui-script: done")
            endActivity()
            awaitStop(shell)
            return
        }
        if stopRequested {
            Log.write("ui-script: stop trigger found, quitting")
            endActivity()
            quit(shell)
            return
        }
        QuietWindows.sweep()
        let rest = steps.dropFirst()
        SettingsBridge.uiScriptNext = rest.startIndex
        let words = step.split(separator: " ", maxSplits: 2).map(String.init)
        var delay = 0.4
        Log.write("ui-script: \(step)")
        let model = shell.settingsModel
        switch words[0] {
        case "settings":
            shell.showSettings(pane: words.count > 1 ? SettingsPane(rawValue: words[1]) : nil)
            if let window = NSApp.windows.first(where: { $0.title == "Settings" }) {
                Log.write("ui-script: settings window \(window.windowNumber)")
            }
        case "search":
            model?.search = words.dropFirst().joined(separator: " ")
        case "set" where words.count == 3:
            if let model, let item = model.item(words[1]) {
                model.set(item, words[2] == "-" ? nil : words[2])
            }
        case "on", "off":
            if let model, words.count > 1, let item = model.item(words[1]) {
                model.setOn(item, words[0] == "on")
            }
        case "reset":
            if let model, words.count > 1, let item = model.item(words[1]) {
                model.reset(item)
            }
        case "expand":
            if words.count > 1, let pane = SettingsPane(rawValue: words[1]) {
                model?.expandedAdvanced.insert(pane)
            }
        case "scrollto" where words.count > 1:
            model?.scrollTarget = words[1]
        case "scope":
            model?.showAll = words.count > 1 && words[1] == "all"
        case "info":
            if let model, words.count > 1 { model.expandedRows.insert(words[1]) }
        case "dump":
            if let model, words.count > 1, let item = model.item(words[1]) {
                Log.write("ui-script: \(item.id) shown=\(item.shown ?? "unset") default=\(item.defaultValue) source=\(item.effective?.source ?? "-") locked=\(item.locked) modified=\(item.modified) pendingStart=\(item.pendingStart) pendingRelaunch=\(item.pendingRelaunch) error=\(model.errors[item.id] ?? "")")
            }
        case "counts":
            if let model {
                Log.write("ui-script: pending=\(model.pendingCount) relaunch=\(model.relaunchCount) environment=\(model.environmentCount) rows=\(model.items.count)")
            }
        case "boot" where words.count > 1:
            shell.play(words.dropFirst().joined(separator: " "))
        case "play" where words.count > 1:
            let query = words.dropFirst().joined(separator: " ")
            if let game = shell.library.games.first(where: { $0.displayTitle.localizedCaseInsensitiveContains(query) }) {
                GameActions.play(shell, game)
            } else {
                Log.write("ui-script: no game matches \(query)")
            }
        case "history" where words.count > 1:
            if let game = scriptGame(shell, words.dropFirst().joined(separator: " ")) {
                let list = HistoryBridge.list(game)
                Log.write("ui-script: history \(game.displayTitle) count=\(list.sessions.count) bytes=\(list.bytes) undo=\(list.undo.isEmpty ? "-" : list.undo) pending=\(list.pending) last=\(game.lastSession) picture=\(game.lastPicture.isEmpty ? "-" : game.lastPicture)")
                for (index, item) in list.sessions.enumerated() {
                    Log.write("ui-script: history \(index) \(item.id) \(item.kind) ended=\(item.ended) played=\(item.playedSeconds) bytes=\(item.bytes) unclean=\(item.unclean) restorable=\(item.restorable) user=\(item.userName)")
                }
            }
        case "restore" where words.count == 3:
            // "restore <title> <index>": the title may not contain spaces here.
            if let game = scriptGame(shell, words[1]), let index = Int(words[2]) {
                let list = HistoryBridge.list(game)
                if list.sessions.indices.contains(index) {
                    let reason = HistoryBridge.restore(game, list.sessions[index].id)
                    Log.write("ui-script: restore \(list.sessions[index].id) -> \(reason.isEmpty ? "ok" : reason)")
                } else {
                    Log.write("ui-script: restore: no copy \(index)")
                }
            }
        case "undorestore" where words.count > 1:
            if let game = scriptGame(shell, words.dropFirst().joined(separator: " ")) {
                let reason = HistoryBridge.undo(game)
                Log.write("ui-script: undorestore -> \(reason.isEmpty ? "ok" : reason)")
            }
        case "historysheet" where words.count > 1:
            if let game = scriptGame(shell, words.dropFirst().joined(separator: " ")) {
                shell.showHistory(game)
            }
        case "historypad" where words.count == 2:
            if let model = shell.historyModel {
                let input: HistoryPadInput? = ["left": .left, "right": .right, "a": .accept, "b": .back, "y": .undo][words[1]]
                if let input, !model.pad(input) { shell.endHistory() }
                Log.write("ui-script: historypad \(words[1]) place=\(shell.padPlace.map { "\($0)" } ?? "-")")
            }
        case "historystate":
            if let model = shell.historyModel {
                Log.write("ui-script: historystate cards=\(model.list.sessions.count) selected=\(model.selected) confirming=\(model.confirming) clearing=\(model.clearing) restored=\(model.restored ?? "-") error=\(model.error.isEmpty ? "-" : model.error) pending=\(model.list.pending) bytes=\(model.list.bytes)")
            } else {
                Log.write("ui-script: historystate closed")
            }
        case "endhistory":
            shell.endHistory()
        case "historykeep":
            let reason = HistoryBridge.keepAsIs()
            Log.write("ui-script: historykeep -> \(reason.isEmpty ? "ok" : reason)")
        case "clearhistory" where words.count > 1:
            if let game = scriptGame(shell, words.dropFirst().joined(separator: " ")) {
                let reason = HistoryBridge.clear(game)
                Log.write("ui-script: clearhistory -> \(reason.isEmpty ? "ok" : reason)")
            }
        case "rescan":
            LibraryBridge.refresh()
        case "cover" where words.count > 2, "dropcover" where words.count > 2:
            // By title ID: cover <id> <image>|- (Choose Cover… / Remove Custom Cover), dropcover
            // <id> <file> (a file dropped on the tile).
            let file = words.dropFirst(2).joined(separator: " ")
            if let game = shell.library.games.first(where: { $0.programId.caseInsensitiveCompare(words[1]) == .orderedSame }) {
                if words[0] == "dropcover" {
                    GameActions.attach(shell, [URL(fileURLWithPath: file)], to: game)
                } else if file == "-" {
                    Covers.remove(game)
                } else {
                    GameActions.setCover(shell, game, from: URL(fileURLWithPath: file))
                }
            } else {
                Log.write("ui-script: \(words[0]): no game \(words[1])")
            }
        case "capturecover":
            SessionBridge.captureCover()
        case "coverinfo":
            for game in shell.library.games {
                let generated = GeneratedCoverFile.path(game)
                Log.write("ui-script: cover \(game.programId) \(game.displayTitle) | source=\(game.iconSource.isEmpty ? "generated" : game.iconSource) | auto_allowed=\(game.coverAutoAllowed) | icon=\(game.iconPath) | generated=\(generated) exists=\(FileManager.default.fileExists(atPath: generated)) | message=\(shell.state.message)")
            }
        case "games":
            for game in shell.library.games {
                Log.write("ui-script: game \(game.displayTitle) | \(game.state) | \(game.path)")
            }
        case "gamesjson" where words.count > 1:
            // What the library hands the shell, as it comes (two host apps can be compared).
            let file = words.dropFirst().joined(separator: " ")
            let text = LibraryBridge.gamesJson()
            try? text.write(toFile: file, atomically: true, encoding: .utf8)
            Log.write("ui-script: gamesjson \(text.utf8.count) bytes to \(file)")
        case "installkeys" where words.count > 1:
            let error = SetupBridge.installKeys(words.dropFirst().joined(separator: " ")) ?? ""
            model?.setupError = error
            Log.write("ui-script: installkeys result \(error.isEmpty ? "ok" : error)")
        case "verifyinstalled":
            ToolsBridge.verifyInstalled()
        case "verifygame" where words.count > 1:
            let query = words.dropFirst().joined(separator: " ")
            if let game = shell.library.games.first(where: { $0.displayTitle.localizedCaseInsensitiveContains(query) }) {
                ToolsBridge.verifyGame(game.path)
            }
        case "installfirmware" where words.count > 1:
            // A folder of .nca files or a .zip; the task sheet shows how it goes ("task" logs it).
            SetupBridge.installFirmware(words.dropFirst().joined(separator: " "))
        case "task":
            let event = shell.tasks.model.event
            Log.write("ui-script: task \(event?.kind ?? "-") state=\(event?.state ?? "-") fraction=\(event?.fraction ?? 0) detail=\(event?.detail ?? "")")
        case "endtask":
            shell.tasks.end()
        case "removefolder" where words.count > 1:
            SettingsBridge.removeGameFolder(words.dropFirst().joined(separator: " "))
        case "addgames" where words.count > 1:
            shell.addGames([words.dropFirst().joined(separator: " ")])
        case "library":
            shell.showLibrary()
        case "welcome" where words.count > 1:
            let steps: [String: LibraryModel.WelcomeStep] = [
                "hello": .hello, "movein": .moveIn, "keys": .keys, "firmware": .firmware, "games": .games,
                "controller": .controller, "picture": .picture, "ready": .ready,
            ]
            if words[1] == "skip" {
                shell.library.finishWelcome()
            } else if let step = steps[words[1]] {
                shell.library.welcomeStep = step
            }
        case "stop":
            SessionBridge.stop()
        case "relaunch":
            AppBridge.relaunch()
        case "restart":
            SessionBridge.restart()
        case "uncapped":
            SessionBridge.setUncapped(words.count > 1 && words[1] == "on")
        case "session":
            let state = SessionBridge.state()
            Log.write("ui-script: session phase=\(state.phase) reason=\(state.pauseReason) uncapped=\(state.uncapped) docked=\(state.docked) volume=\(state.volume)")
        case "mark":
            let number = NSApp.windows.first(where: { $0.title == "Settings" && $0.isVisible })?.windowNumber ?? 0
            let game = shell.game.window.flatMap { $0.isVisible ? $0.windowNumber : nil } ?? 0
            let library = shell.libraryWindow.window.isVisible ? shell.libraryWindow.window.windowNumber : 0
            var pieces = shell.game.shownPieces
            if let alert = shell.alert { pieces += (pieces.isEmpty ? "" : ",") + "alert:\(alert.window.windowNumber)" }
            if let sheet = shell.failureSheet { pieces += (pieces.isEmpty ? "" : ",") + "failure:\(sheet.windowNumber)" }
            // Other visible windows (sheets, panels): "window<number>".
            let known = Set([number, game, library] + pieces.split(separator: ",").compactMap { Int($0.split(separator: ":").last ?? "") })
            for window in NSApp.windows where window.isVisible && !known.contains(window.windowNumber) && window.frame.width > 120 {
                pieces += (pieces.isEmpty ? "" : ",") + "window\(window.windowNumber):\(window.windowNumber)"
            }
            let snaps = URL(fileURLWithPath: SettingsBridge.uiScript).deletingLastPathComponent()
                .appendingPathComponent("snaps")
            shell.game.snapshot(into: snaps, mark: words.count > 1 ? words[1] : "mark")
            Log.write("ui-script: mark \(words.count > 1 ? words[1] : "") window \(number) game \(game) lib \(library) pieces \(pieces.isEmpty ? "-" : pieces) frames \(shell.game.shownFrames) onscreen \(shell.game.window?.isOnActiveSpace == true ? 1 : 0)")
            delay = 3
        case "pointer":
            shell.game.pointerMoved()
        case "bar":
            if words.count > 1 && words[1] == "hide" { shell.game.hideBar() } else { shell.game.showBar() }
        case "quick":
            shell.game.toggleQuickSettings()
        case "cycle" where words.count > 1:
            shell.game.bar.cycle(words[1])
        case "barstate":
            let bar = shell.game.bar
            let state = SessionBridge.state()
            Log.write("ui-script: bar shown=\(shell.game.barShown) uncapped=\(state.uncapped) vsync=\(bar.label("vsync_mode")) filter=\(bar.label("scaling_filter")) aa=\(bar.label("anti_aliasing")) docked=\(state.docked) volume=\(state.volume) muted=\(state.muted) pieces=\(shell.game.shownPieces) title=\(shell.game.window?.title ?? "-")")
        case "livekey" where words.count > 1:
            // Keys of the keyboard as the harness sends them (EDEN_NX2_KEY_LIVE): pressed now,
            // let go 0.15 s later. With a player's button mapped to it this is a press of that
            // button on the emulated controller.
            // Several codes ("livekey 72 80") go down together: a chord.
            let codes = words.dropFirst().joined(separator: " ").split(separator: " ").compactMap { Int($0) }
            guard let file = ProcessInfo.processInfo.environment["EDEN_NX2_KEY_LIVE"], !codes.isEmpty else {
                Log.write("ui-script: livekey needs EDEN_NX2_KEY_LIVE and key codes")
                break
            }
            func append(_ lines: [Int]) {
                if !FileManager.default.fileExists(atPath: file) {
                    FileManager.default.createFile(atPath: file, contents: nil)
                }
                guard let handle = FileHandle(forWritingAtPath: file) else { return }
                handle.seekToEndOfFile()
                handle.write(Data(lines.map { "\($0)\n" }.joined().utf8))
                try? handle.close()
            }
            append(codes)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { append(codes.map { -$0 }) }
        case "autopause" where words.count > 1:
            // What the Mac's notifications (sleep, away) do, without the Mac doing it.
            switch words[1] {
            case "sleep": SessionBridge.autoPause(.sleep)
            case "away": SessionBridge.autoPause(.away)
            case "controller":
                // What a lost seat does when the toggle is on (player 1).
                let paused = shell.game.pauseForLostSeat(player: 0, name: "Test pad")
                Log.write("ui-script: autopause controller -> \(paused ? "pause card" : "toast")")
            default: Log.write("ui-script: autopause sleep|away|controller")
            }
        case "notify" where words.count > 1:
            // The workspace's own notification, posted in this process only (the observers
            // App::WatchSystemAway registered): sleep, screens (display sleep), switch (user).
            let names: [String: Notification.Name] = [
                "sleep": NSWorkspace.willSleepNotification, "screens": NSWorkspace.screensDidSleepNotification,
                "switch": NSWorkspace.sessionDidResignActiveNotification,
            ]
            // resign / become: the app's own activation notifications (the delegate's
            // ActiveChanged), as if the app went to the background and came back.
            let app: [String: Notification.Name] = [
                "resign": NSApplication.didResignActiveNotification, "become": NSApplication.didBecomeActiveNotification,
            ]
            if let name = names[words[1]] {
                NSWorkspace.shared.notificationCenter.post(name: name, object: NSWorkspace.shared)
            } else if let name = app[words[1]] {
                NotificationCenter.default.post(name: name, object: NSApp)
            } else {
                Log.write("ui-script: notify sleep|screens|switch|resign|become")
            }
        case "pad" where words.count == 2:
            // A press of A or B as from a controller (AppPad), wherever it steers now.
            let place = shell.padPlace.map { "\($0)" } ?? "none"
            Log.write("ui-script: pad \(words[1]) place=\(place) taken=\(shell.pad.press(words[1]))")
        case "pausepad":
            Log.write("ui-script: pausepad \(shell.game.state.pausePad.map { "\($0)" } ?? "-") phase=\(SessionBridge.state().phase)")
        case "precache":
            // The first-start shader step as the shell has it now.
            let state = shell.game.state
            Log.write("ui-script: precache loading=\(state.loading) stage=\(state.stage) value=\(state.value) total=\(state.total) skipped=\(state.precacheSkipped) remaining=\(state.precacheRemaining.map(String.init) ?? "-")")
        case "waitprecache":
            // Goes on when the step is shown (stage 3 with a total), or after the seconds given.
            let left = Double(words.count > 1 ? words[1] : "60") ?? 60
            let state = shell.game.state
            if !(state.loading && state.stage == LoadStage.precache && state.total > 0), left > 0 {
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                    MainActor.assumeIsolated { run((["waitprecache \(left - 0.5)"] + rest)[...], shell: shell) }
                }
                return
            }
            Log.write("ui-script: waitprecache \(left > 0 ? "shown" : "not shown") stage=\(state.stage) value=\(state.value) total=\(state.total)")
        case "skipprecache":
            shell.game.skipPrecache(by: "script")
        case "precachedemo":
            // The step's view without the core: loading stage 3 at 412 of 3,120 (a game runs).
            shell.game.loading(stage: LoadStage.precache, value: 412, total: 3120)
        case "fullscreen":
            // Toggles the game window's full screen (a watched run: it takes the display).
            shell.game.toggleFullScreen()
        case "fsstate":
            let window = shell.game.window
            Log.write("ui-script: fullscreen=\(shell.game.inFullScreen) frame=\(window.map { NSStringFromRect($0.frame) } ?? "-") screen=\(window?.screen.map { NSStringFromRect($0.frame) } ?? "-")")
        case "pause":
            SessionBridge.setPaused(words.count > 1 && words[1] == "on")
        case "screenshot":
            SessionBridge.screenshot()
        case "preset" where words.count == 2:
            // The card's own action (Overview by mouse, Welcome): SettingsModel.requestApply.
            let target = model ?? shell.presetModel
            let id = words[1] == "lowmemory" ? PicturePreset.lowMemory.id : words[1]
            if let preset = PicturePreset.all.first(where: { $0.id == id }) {
                if model == nil, shell.library.welcomeStep == .picture {
                    shell.library.clickWelcomePreset(preset, in: target) // the Welcome card's click
                } else {
                    target.requestApply(preset)
                }
                Log.write("ui-script: preset \(preset.id) requested")
            } else {
                Log.write("ui-script: preset \(words[1]) unknown")
            }
        case "welcomepad" where words.count == 2:
            // The controller in Welcome's picture step: left and right move the card it stands
            // on (AppPad's .welcome moves), accept is A. Then where it stands.
            let library = shell.library
            switch words[1] {
            case "left", "right":
                let moved = library.padWelcomePreset(dx: words[1] == "left" ? -1 : 1)
                Log.write("ui-script: welcomepad \(words[1]) moved=\(moved)")
            case "accept":
                library.padWelcome(forward: true)
            default:
                Log.write("ui-script: welcomepad \(words[1]) unknown")
            }
            shell.presetModel.reload()
            let cards = PicturePreset.all
            let focus = library.welcomePresetFocus.flatMap { cards.indices.contains($0) ? cards[$0].id : nil }
            Log.write("ui-script: welcomepad \(words[1]) step=\(library.welcomeStep.map { "\($0)" } ?? "-") focus=\(focus ?? "-") selected=\(shell.presetModel.currentPreset?.id ?? "custom")")
        case "presetstate":
            let target = model ?? shell.presetModel
            target.reload()
            let current = target.currentPreset
            for preset in PicturePreset.all {
                Log.write("ui-script: card \(preset.id) name=\(preset.name) badge=\(preset.badge ?? "-") points=\(preset.points) available=\(target.available(preset)) selected=\(current?.id == preset.id)")
            }
            Log.write("ui-script: presets current=\(current?.id ?? "custom") lowMemoryActive=\(target.lowMemoryActive) hostGiB=\(LowMemory.hostGiB)")
        case "graphicsfault":
            // As the host's notice when it stops a game after a graphics fault ("lost": the
            // device was lost without a sign of memory running out; "stands": the graphics chip
            // stopped responding).
            let what = words.count > 1 ? words[1] : ""
            shell.graphicsFault(outOfMemory: what != "lost" && what != "stands",
                                chipStands: what == "stands")
        case "setting" where words.count == 3:
            Log.write("ui-script: setting \(words[1]) -> \(SettingsBridge.change(words[1], words[2]))")
        case "alert":
            if let alert = shell.alert {
                Log.write("ui-script: alert \(alert.messageText) | \(alert.informativeText) | buttons \(alert.buttons.map(\.title)) suppress=\(alert.suppressionButton?.title ?? "-")")
            } else {
                Log.write("ui-script: alert none\(shell.failureSheet != nil ? " (load failure sheet open)" : "")")
            }
        case "answer" where words.count > 1:
            let answer = words.dropFirst().joined(separator: " ")
            if answer == "dismiss" {
                shell.endFailureSheet()
            } else if answer == "suppress" {
                shell.alert?.suppressionButton?.state = .on
            } else if let button = shell.alert?.buttons.first(where: { $0.title == answer }) {
                button.performClick(nil)
            } else {
                Log.write("ui-script: no button \(answer)")
            }
        case "command" where words.count > 1:
            // A command of the host by its id, with an optional argument.
            Commands.perform(words[1], words.count > 2 ? words[2] : "")
        case "controllers":
            // Customize Buttons; "controllers <n>" also selects player n (1-8).
            shell.showControllers()
            if words.count > 1, let player = Int(words[1]) { shell.controllerSheets.model?.player = player - 1 }
            let model = shell.controllerSheets.model
            Log.write("ui-script: controllers open=\(shell.controllerSheets.isOpen) refused=\(model?.refused ?? false) players=\(model?.state.players.filter(\.connected).map(\.name) ?? []) devices=\(model?.state.devices.map(\.name) ?? [])")
        case "appletdemo" where words.count > 1:
            // What a game's keyboard or error request looks like, without a game asking.
            switch words[1] {
            case "keyboard":
                shell.applets.event(json: #"{"applet":"keyboard","event":"show","inline":false,"ok":"OK","header":"Name your island","sub":"You can change the name later.","guide":"Island name","initial":"Brightwater","max":10,"min":1,"password":false,"multiline":false,"denied":"@%","allowed":"","can_cancel":true}"#, shell: shell)
            case "check":
                shell.applets.event(json: #"{"applet":"keyboard","event":"check","confirm":false,"message":"This name cannot be used. Try another one."}"#, shell: shell)
            case "error":
                shell.applets.event(json: #"{"applet":"error","event":"show","code":"2002-4005 (0x0001F402)","text":"The game reported an error. Try again; if it keeps happening, the game's maker can tell what the code means."}"#, shell: shell)
            default:
                shell.applets.event(json: #"{"applet":"keyboard","event":"hide"}"#, shell: shell)
                shell.applets.event(json: #"{"applet":"error","event":"hide"}"#, shell: shell)
            }
        case "users":
            shell.users.reload()
            let state = shell.users.state
            Log.write("ui-script: users current=\(state.current) locked=\(state.locked.isEmpty ? "-" : state.locked) names=\(state.users.map(\.name))")
        case "mapkey" where words.count == 3:
            // Customize Buttons: map a target of the shown player to a key (virtual key code and
            // the character it types), as a click on the row and a key press do.
            let key = words[2].split(separator: " ")
            if let model = shell.controllerSheets.model, key.count == 2, let code = UInt16(key[0]) {
                model.capture(words[1])
                InputBridge.captureKey(code, key[1].utf16.first ?? 0)
            }
        case "bindings":
            shell.controllerSheets.model?.reload()
            if let player = shell.controllerSheets.model?.current {
                let buttons = player.buttons.prefix(4).map { "\($0.name)=\($0.binding)" }.joined(separator: " ")
                let stick = player.sticks.first.map { "up=\($0.up) down=\($0.down) left=\($0.left) right=\($0.right) mod=\($0.modifier) axis=\($0.axis)" } ?? ""
                Log.write("ui-script: bindings \(player.name) connected=\(player.connected) type=\(player.type) device=\(player.device) \(buttons) | \(stick) | changed=\(shell.controllerSheets.model?.changed ?? false) capturing=\(shell.controllerSheets.model?.capturing ?? "-")")
            }
        case "usedevice" where words.count == 3:
            // Customize Buttons: player n (1-8) takes the first device whose name contains the text.
            if let model = shell.controllerSheets.model, let player = Int(words[1]),
               let device = model.state.devices.first(where: { $0.index > 0 && $0.name.contains(words[2]) }) {
                model.edit { InputBridge.useDevice(player - 1, device.token) }
                Log.write("ui-script: usedevice \(player) -> \(device.name) [\(device.token)]")
            }
        case "padplace":
            Log.write("ui-script: padplace \(shell.padPlace.map { "\($0)" } ?? "none") welcome=\(shell.library.welcomeStep.map { "\($0)" } ?? "-")")
        case "padstep" where words.count > 1:
            // A controller step in Settings as AppPad makes it (up, down, left, right, accept), and
            // where it lands: the row or action and the stops of the page.
            let steps: [String: PadStep] = ["up": .up, "down": .down, "left": .left, "right": .right, "accept": .accept]
            if let model, let step = steps[words[1]] {
                let rows = model.padRows(developer: shell.preferences.showDeveloperFeatures)
                model.padStep(step, rows: rows)
                Log.write("ui-script: padstep \(words[1]) -> \(model.padRow ?? "-") [\(model.padAction?.title ?? "row")] stops=\(model.padIDs(rows).count) actions=\(model.padActions.map(\.id).joined(separator: ","))")
            }
        case "revertcontrollers":
            shell.controllerSheets.model?.revert()
        case "adduser":
            shell.users.add()
            shell.users.renaming = nil
            Log.write("ui-script: adduser error=\(shell.users.error) names=\(shell.users.state.users.map(\.name))")
        case "renameuser" where words.count == 3:
            if let user = shell.users.state.users.first(where: { String($0.index) == words[1] }) {
                shell.users.beginRename(user)
                shell.users.draft = words[2]
                shell.users.commitRename()
            }
            Log.write("ui-script: renameuser error=\(shell.users.error) names=\(shell.users.state.users.map(\.name))")
        case "removeuser" where words.count == 2:
            if let user = shell.users.state.users.first(where: { String($0.index) == words[1] }) { shell.users.remove(user) }
            Log.write("ui-script: removeuser error=\(shell.users.error) names=\(shell.users.state.users.map(\.name))")
        case "undouser":
            shell.users.undoRemove()
            Log.write("ui-script: undouser error=\(shell.users.error) names=\(shell.users.state.users.map(\.name))")
        case "endcontrollers":
            shell.controllerSheets.end()
        case "closingdemo":
            // The closing sheet as it looks after 5 s (a real stop of the title screen is fast).
            shell.game.beginClosingSheet()
            shell.game.state.stopSlow = true
        case "endclosing":
            shell.game.endClosingSheet()
        case "forcestop":
            shell.game.forceStop()
        case "guesterror" where words.count > 1:
            shell.game.guestError(words.dropFirst().joined(separator: " "))
        case "keeprunning":
            shell.game.dismissGuestError()
        case "exportdiag" where words.count > 1:
            let url = URL(fileURLWithPath: words.dropFirst().joined(separator: " "))
            Diagnostics.export(to: url) { error in
                Log.write("ui-script: exportdiag \(error ?? "ok")")
            }
            delay = 3
        case "gamesettings" where words.count > 1:
            let query = words.dropFirst().joined(separator: " ")
            if let game = shell.library.games.first(where: { $0.displayTitle.localizedCaseInsensitiveContains(query) }) {
                shell.showGameSettings(game)
                Log.write("ui-script: gamesettings rows=\(shell.gameSettingsModel?.items.count ?? 0) busy=\(shell.gameSettingsModel?.gameBusy ?? false) own=\(shell.gameSettingsModel?.items.filter(\.modified).map(\.id) ?? [])")
            } else {
                Log.write("ui-script: no game matches \(query)")
            }
        case "gameset" where words.count == 3:
            if let model = shell.gameSettingsModel, let item = model.item(words[1]) {
                if words[2] == "-" { model.reset(item) } else { model.set(item, words[2]) }
                let now = model.item(words[1])
                Log.write("ui-script: gameset \(words[1]) shown=\(now?.shown ?? "-") own=\(now?.modified ?? false) all=\(now?.inherited ?? "-") error=\(model.errors[words[1]] ?? "")")
            }
        case "endgamesettings":
            shell.endGameSettings()
        case "watch":
            let watch = shell.controllers
            Log.write("ui-script: watch armed=\(watch.armed) pads=\(watch.pads.count) wanted=\(shell.controllersOnScreen) session=\(shell.session.state.phase)")
        case "hud":
            let hud = shell.game.hud
            Log.write("ui-script: hud performance=\(hud.performance) at \(hud.performanceAnchor) shaders=\(hud.shaders) at \(hud.shadersAnchor) notices=\(hud.notices) hasStats=\(hud.hasStats) fps=\(String(format: "%.1f", hud.fps)) ms=\(hud.frameMs.map { String(format: "%.2f", $0) } ?? "-") speed=\(hud.speed.map { String(format: "%.0f", $0) } ?? "-") samples=\(hud.history.count) shaderCount=\(hud.shaderCount) shaderShown=\(hud.shaderShown) pieces=\(shell.game.shownPieces)")
        case "closesettings":
            shell.closeSettings()
        case "foreground":
            // First step of a watched run (AppBridge.quiet): nothing to do here.
            break
        case "wait":
            // In one-second pieces, so the stop trigger is seen during a long wait.
            let seconds = Double(words.count > 1 ? words[1] : "1") ?? 1
            if seconds > 1 {
                delay = 1
                DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                    MainActor.assumeIsolated { run((["wait \(seconds - 1)"] + rest)[...], shell: shell) }
                }
                return
            }
            delay = seconds
        case "cmdq":
            // Cmd+Q in the middle of a script (the script goes on: "quit" ends it).
            shell.quit()
        case "quit":
            endActivity()
            quit(shell)
            return
        case "movein" where words.count > 1 && words[1] == "scan":
            Log.write("ui-script: movein scan \(MoveInBridge.scanJSON())")
        case "movein" where words.count > 2 && words[1] == "run":
            let parts = words[2].split(separator: " ", maxSplits: 1).map(String.init)
            var choice = (parts.count > 1 ? try? JSONSerialization.jsonObject(with: Data(parts[1].utf8)) as? [String: Any] : nil) ?? [:]
            choice["source"] = parts[0]
            let data = (try? JSONSerialization.data(withJSONObject: choice)) ?? Data()
            MoveInBridge.run(String(decoding: data, as: UTF8.self))
        case "movein" where words.count > 1 && words[1] == "undo":
            MoveInBridge.undo()
        case "movein" where words.count > 1 && words[1] == "state":
            Log.write("ui-script: movein state \(MoveInBridge.stateJSON())")
        case "movein" where words.count > 1 && words[1] == "card":
            Log.write("ui-script: movein card \(shell.moveIn.summary) pad=\(shell.padPlace.map { "\($0)" } ?? "-") item=\(shell.moveIn.padItem.map { "\($0)" } ?? "-")")
        case "movein" where words.count > 2 && words[1] == "pad":
            // A controller on the card: up, down, left, right, a, b (as AppPad's .moveIn).
            let welcome = shell.library.welcomeStep == .moveIn
            shell.moveIn.padShown = true
            switch words[2] {
            case "up": shell.moveIn.padMove(dx: 0, dy: -1, shell, welcome: welcome)
            case "down": shell.moveIn.padMove(dx: 0, dy: 1, shell, welcome: welcome)
            case "left": shell.moveIn.padMove(dx: -1, dy: 0, shell, welcome: welcome)
            case "right": shell.moveIn.padMove(dx: 1, dy: 0, shell, welcome: welcome)
            case "a": shell.moveIn.padAccept(shell, welcome: welcome)
            case "b": if welcome { shell.library.padWelcome(forward: true) } else { shell.endMoveIn() }
            default: Log.write("ui-script: unknown pad step")
            }
        case "movein" where words.count > 1 && words[1] == "sheet":
            shell.showMoveIn()
        case "movein" where words.count > 1 && words[1] == "endsheet":
            shell.endMoveIn()
        case "movein" where words.count > 1 && words[1] == "copy":
            shell.moveIn.copy(status: shell.setup.status)
            shell.endMoveIn()
        case "movein" where words.count > 2 && words[1] == "off":
            switch words[2] {
            case "keys": shell.moveIn.keys = false
            case "firmware": shell.moveIn.firmware = false
            case "saves": shell.moveIn.saves = false
            case "playtime": shell.moveIn.playTime = false
            case "folders": shell.moveIn.folders = false
            default: Log.write("ui-script: unknown part")
            }
        case "dockmenu":
            // What a right-click on the Dock icon shows (the same menu AppKit gets), or entry n
            // of it as the Dock's choice does.
            let menu = DockMenu.menu(shell)
            if words.count > 1, let index = Int(words[1]) {
                if let item = menu.items.indices.contains(index) ? menu.items[index] as? ClosureItem : nil {
                    item.fire()
                } else {
                    Log.write("ui-script: dockmenu no entry \(index)")
                }
            } else {
                Log.write("ui-script: dockmenu \(menu.items.count) entries")
                for (index, item) in menu.items.enumerated() {
                    Log.write("ui-script: dockmenu \(index) \"\(item.title)\" enabled=\(item.isEnabled) subtitle=\(item.subtitle ?? "-") icon=\(item.image != nil)")
                }
            }
        case "spotlight":
            Log.write("ui-script: spotlight \(Spotlight.describe(shell))")
        case "spotlightopen" where words.count > 1:
            Spotlight.open(words[1], shell: shell)
        default:
            Log.write("ui-script: unknown step")
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
            MainActor.assumeIsolated { run(rest, shell: shell) }
        }
    }
}
