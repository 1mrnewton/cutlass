import os
import UIKit

/// Whether the app is in front, for the threads of a job that draws with
/// the GPU and keeps what it drew: a matte, or a filled photo.
///
/// iOS refuses Metal work from the background, and the refusal comes back
/// as work done, so what is drawn then is wrong without an error. A job
/// that keeps its result in the project would keep that wrong picture for
/// good. So such a job starts only while the app is active, and waits
/// between two frames from the moment the app stops being active, which
/// comes before the background on a lock, a call or a switch of apps.
/// Entering the background waits a moment for the frame in hand. A job
/// still drawing after that is told its work is spoiled: it stops, keeps
/// nothing of the piece in hand, and is run again.
nonisolated final class Front: @unchecked Sendable {
    static let shared = Front()

    /// What a job throws when the app left in the middle of its work.
    nonisolated struct Left: LocalizedError {
        var errorDescription: String? {
            "Cutlass left the screen in the middle of this, so it was not kept. Try again."
        }
    }

    private let state = OSAllocatedUnfairLock(
        initialState: (away: false, drawing: 0, parked: 0, spoils: 0))
    private let watched = OSAllocatedUnfairLock(initialState: false)

    /// Start hearing the app come and go. Called on the main thread before
    /// a job that draws; once is enough.
    @MainActor
    func watch() {
        guard !watched.withLock({ was in defer { was = true }; return was }) else { return }
        set(away: UIApplication.shared.applicationState != .active)
        let center = NotificationCenter.default
        let hear = { (name: Notification.Name, then: @escaping @Sendable () -> Void) in
            _ = center.addObserver(forName: name, object: nil, queue: .main) { _ in then() }
        }
        hear(UIApplication.willResignActiveNotification) { self.set(away: true) }
        hear(UIApplication.didEnterBackgroundNotification) { self.enteredBackground(wait: Self.wait) }
        hear(UIApplication.didBecomeActiveNotification) { self.set(away: false) }
    }

    func set(away: Bool) {
        state.withLock { $0.away = away }
    }

    /// The app is in the background now. Wait up to `wait` seconds for
    /// every job that draws to stand between two frames; one still drawing
    /// then has its work spoiled.
    func enteredBackground(wait: TimeInterval) {
        set(away: true)
        let end = Date().addingTimeInterval(wait)
        while state.withLock({ $0.parked < $0.drawing }) {
            if Date() >= end {
                state.withLock { $0.spoils += 1 }
                return
            }
            Thread.sleep(forTimeInterval: 0.005)
        }
    }

    /// How many times work in hand was spoiled so far.
    var spoils: Int { state.withLock { $0.spoils } }

    /// A job that draws begins: wait until the app is in front, then count
    /// it. Answers [`spoils`] as it stood then, or nil when `stopped` said
    /// so first and nothing was counted.
    func begin(stopped: () -> Bool) -> Int? {
        while true {
            if stopped() { return nil }
            let began = state.withLock { state -> Int? in
                guard !state.away else { return nil }
                state.drawing += 1
                return state.spoils
            }
            if let began { return began }
            Thread.sleep(forTimeInterval: 0.05)
        }
    }

    /// The job counted by [`begin`] is over.
    func end() {
        state.withLock { $0.drawing -= 1 }
    }

    /// Between two frames of a job that draws: wait here while the app is
    /// not in front. A suspended app's threads stop here with it, and go
    /// on from here when it is active again. False once `stopped` says so.
    func pass(stopped: () -> Bool) -> Bool {
        var parked = false
        defer { if parked { state.withLock { $0.parked -= 1 } } }
        while true {
            if stopped() { return false }
            let was = parked
            let away = state.withLock { state -> Bool in
                guard state.away else { return false }
                if !was { state.parked += 1 }
                return true
            }
            if !away { return true }
            parked = true
            Thread.sleep(forTimeInterval: 0.05)
        }
    }

    /// The longest entering the background waits for the frame in hand.
    /// iOS gives that step about five seconds in all.
    private static let wait: TimeInterval = 2
}
