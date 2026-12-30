// SPDX-FileCopyrightText: Copyright 2026 MacGlantine contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// In-app updates of official builds (GLANTINE_UPDATER, Sparkle). The feed and its key are in the
// Info.plist (SUFeedURL, SUPublicEDKey; written by tools/macos/package.sh); an update is installed
// only after the user confirms it. Background checks never come up over a game start, a running
// game or a task: such a check is refused and runs again once the app is idle. An update a
// scheduled check found is shown only while the app is idle and in front (Sparkle's gentle
// reminders); otherwise it waits for the next such moment. The user's own "Check for Updates…"
// is always allowed, also during a game, and brings such a waiting update up. Without the build
// option, without a feed, in scripted runs (AppBridge.testMode) and with GLANTINE_NO_UPDATER set
// there is no updater at all (Shell.updates is nil: no menu item, no Settings section).

import AppKit
import Observation
#if GLANTINE_UPDATER
@preconcurrency import Sparkle
#endif

@MainActor @Observable
final class Updates {
    /// A check may start now (menu item, Settings button).
    private(set) var canCheck = false
    /// Daily checks in the background (Settings toggle; Sparkle keeps the value and reports
    /// changes back, see init).
    var automaticChecks = false {
        didSet {
            if !automaticChecks { deferred = false }
#if GLANTINE_UPDATER
            if controller.updater.automaticallyChecksForUpdates != automaticChecks {
                controller.updater.automaticallyChecksForUpdates = automaticChecks
            }
#endif
        }
    }
    /// A background check was refused because the app was busy.
    private var deferred = false
    /// A scheduled check found an update while the app was busy or not in front: its alert waits.
    fileprivate var pendingAlert = false
    private let idle: () -> Bool

#if GLANTINE_UPDATER
    @ObservationIgnored private var controller: SPUStandardUpdaterController!
    @ObservationIgnored private var delegate: UpdaterDelegate!
    @ObservationIgnored private var observations: [NSKeyValueObservation] = []
    @ObservationIgnored private var activation: NSObjectProtocol?
#endif

    /// The updater, or nil where there is none (see the top of the file). `idle`: no game starts
    /// or runs and no task runs.
    static func make(idle: @escaping () -> Bool) -> Updates? {
#if GLANTINE_UPDATER
        guard Bundle.main.object(forInfoDictionaryKey: "SUFeedURL") != nil, !AppBridge.testMode,
              ProcessInfo.processInfo.environment["GLANTINE_NO_UPDATER"] == nil else {
            return nil
        }
        return Updates(idle: idle)
#else
        return nil
#endif
    }

    private init(idle: @escaping () -> Bool) {
        self.idle = idle
#if GLANTINE_UPDATER
        delegate = UpdaterDelegate(owner: self)
        controller = SPUStandardUpdaterController(startingUpdater: true, updaterDelegate: delegate,
                                                  userDriverDelegate: delegate)
        let updater = controller.updater
        observations = [
            // Sparkle reopens its gates without a callback (e.g. after the probe it starts right
            // after an update cycle): a deferred check or waiting alert gets its chance then.
            updater.observe(\.canCheckForUpdates, options: [.initial, .new]) { [weak self] _, change in
                let value = change.newValue ?? false
                MainActor.assumeIsolated {
                    self?.canCheck = value
                    if value { self?.resumeDeferred() }
                }
            },
            updater.observe(\.automaticallyChecksForUpdates, options: [.initial, .new]) { [weak self] _, change in
                let value = change.newValue ?? false
                MainActor.assumeIsolated { self?.automaticChecks = value }
            },
        ]
        activation = NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification,
                                                            object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.resumeDeferred() }
        }
        Log.write("updates: feed \(Bundle.main.object(forInfoDictionaryKey: "SUFeedURL") ?? ""), automatic checks \(automaticChecks)")
#endif
    }

    /// "Check for Updates…": the user's own check, always allowed.
    func check() {
#if GLANTINE_UPDATER
        controller.checkForUpdates(nil)
#endif
    }

    /// The app may have become idle (or came to the front): a waiting update alert is shown, or a
    /// refused background check runs (still wanted, and no update session runs; otherwise it stays
    /// deferred).
    func resumeDeferred() {
#if GLANTINE_UPDATER
        guard idle() else { return }
        if pendingAlert {
            guard NSApp.isActive else { return }
            pendingAlert = false
            Log.write("updates: the update found while the app was busy is shown")
            // Brings the session's update alert to the front (Sparkle's gentle-reminder pattern).
            controller.checkForUpdates(nil)
            return
        }
        let updater = controller.updater
        guard deferred, automaticChecks, updater.canCheckForUpdates, !updater.sessionInProgress else {
            return
        }
        deferred = false
        Log.write("updates: the deferred background check runs")
        controller.updater.checkForUpdatesInBackground()
#endif
    }

#if GLANTINE_UPDATER
    /// Sparkle shows a scheduled update itself only in immediate focus while the app is idle.
    fileprivate func showsScheduledUpdate(immediateFocus: Bool) -> Bool {
        immediateFocus && idle()
    }

    /// The user's checks always; background ones only while the app is idle.
    fileprivate func allow(_ check: SPUUpdateCheck) throws {
        if check == .updates || idle() { return }
        deferred = true
        Log.write("updates: background check deferred (the app is busy)")
        throw NSError(domain: "app.glantine.updates", code: 1,
                      userInfo: [NSLocalizedDescriptionKey: "A game or a task runs; the check waits."])
    }
#endif
}

#if GLANTINE_UPDATER
@MainActor
private final class UpdaterDelegate: NSObject, SPUUpdaterDelegate, @preconcurrency SPUStandardUserDriverDelegate {
    private unowned let owner: Updates

    init(owner: Updates) {
        self.owner = owner
    }

    func updater(_ updater: SPUUpdater, mayPerform updateCheck: SPUUpdateCheck) throws {
        try owner.allow(updateCheck)
    }

    // A check that started while idle may find its update after a game started.
    func updater(_ updater: SPUUpdater, shouldProceedWithUpdate updateItem: SUAppcastItem,
                 updateCheck: SPUUpdateCheck) throws {
        try owner.allow(updateCheck)
    }

    // A session that ended (also a refused one) may leave a deferred check that can run now.
    func updater(_ updater: SPUUpdater, didFinishUpdateCycleFor updateCheck: SPUUpdateCheck, error: (any Error)?) {
        // After Sparkle has closed the session.
        Task { @MainActor [owner] in owner.resumeDeferred() }
    }

    // From here on the installer waits for this instance to end, also after "later". Then it quits
    // every instance and replaces the app: no second one may be open.
    func updater(_ updater: SPUUpdater, willExtractUpdate item: SUAppcastItem) {
        AppBridge.updateRelaunch()
    }

    // Sparkle starts the new version itself: a pending settings relaunch must not.
    func updaterWillRelaunchApplication(_ updater: SPUUpdater) {
        AppBridge.updateRelaunch()
    }

    // No install after all (error, or the installer gave up): the app relaunches for settings again.
    func updater(_ updater: SPUUpdater, didAbortWithError error: any Error) {
        AppBridge.updateRelaunchCancelled()
    }

    // Gentle reminders: a scheduled update never comes up over a game or behind the user's back.
    var supportsGentleScheduledUpdateReminders: Bool { true }

    func standardUserDriverShouldHandleShowingScheduledUpdate(_ update: SUAppcastItem,
                                                              andInImmediateFocus immediateFocus: Bool) -> Bool {
        owner.showsScheduledUpdate(immediateFocus: immediateFocus)
    }

    func standardUserDriverWillHandleShowingUpdate(_ handleShowingUpdate: Bool, forUpdate update: SUAppcastItem,
                                                   state: SPUUserUpdateState) {
        guard !handleShowingUpdate else { return }
        owner.pendingAlert = true
        Log.write("updates: \(update.displayVersionString) found while the app is busy or in the background; the alert waits")
        // Idle and in front after all: shown right away (after this callback).
        Task { @MainActor [owner] in owner.resumeDeferred() }
    }

    func standardUserDriverDidReceiveUserAttention(forUpdate update: SUAppcastItem) {
        owner.pendingAlert = false
    }

    func standardUserDriverWillFinishUpdateSession() {
        owner.pendingAlert = false
    }
}
#endif
