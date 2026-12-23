import BackgroundTasks
import UIKit

/// Keeps a model's download going: the screen stays on while it runs, and
/// when the person leaves the app it goes on under the system's own
/// progress, with its own Stop.
///
/// iOS suspends an app soon after it leaves the screen, and the download
/// with it. A continued processing task (iOS 26) keeps it running for as
/// long as bytes come in. Where the system gives none, as before iOS 26,
/// the app asks for the half minute or so every app may have, which ends
/// most small downloads. What came in is kept either way.
///
/// A download agreed to on Wi-Fi does not go on over mobile data, or in Low
/// Data Mode, without another yes: it stops there and says why.
///
/// Each download goes by a name of its own, as in `StayAwake`.
enum LongDownload {
    private static var running: [String: Running] = [:]
    /// Why the last download was stopped, when its connection was why.
    private(set) static var held: String?
    /// What to say of a download that was stopped.
    static var stopped: String { held ?? "Download stopped. It goes on from here next time." }

    /// `job` starts. `title` says what is downloading, for the system's
    /// progress; `stop` pauses it, when the person stops it there or the
    /// system takes its time back.
    static func begin(_ job: String, _ title: String, stop: @escaping () -> Void) {
        end(job, done: false)
        StayAwake.keep(job, true)
        held = nil
        let now = Running(title: title, stop: stop)
        running[job] = now
        now.ask()
    }

    /// Bring a model in with `get`. A bench stands in for the bytes.
    nonisolated static func fetch(_ get: () throws -> Void) throws {
        #if DEBUG
        if ScreenBench.check == "arrived" { return }
        #endif
        try get()
    }

    /// `share` of `job`, 0 to 1, is in.
    static func progress(_ job: String, _ share: Double) {
        running[job]?.progress(share)
    }

    /// `job` ended, `done` or not.
    static func end(_ job: String, done: Bool) {
        guard let was = running.removeValue(forKey: job) else { return }
        StayAwake.keep(job, false)
        was.end(done: done)
    }

    /// The phone went over to a connection that costs `cost`: stop what was
    /// agreed to on a cheaper one.
    static func connectionChanged(to cost: Connection.Cost) {
        for download in running.values where cost.isDearer(than: download.agreed) {
            held = (cost.low ? "Low Data Mode is on" : cost.cellular ? "You are on mobile data" : "You are on a hotspot")
                + " now, so the download stopped. It goes on from here when you start it again."
            download.stop()
        }
    }

    /// Returns once the app is on screen. What waited for a model runs on
    /// the GPU, which iOS refuses an app in the background.
    static func onScreen() async {
        while UIApplication.shared.applicationState == .background {
            try? await Task.sleep(for: .milliseconds(200))
        }
    }

    /// One download and the time the system gave it.
    private final class Running {
        /// `Info.plist` permits every name that starts like this.
        private let id = (Bundle.main.bundleIdentifier ?? "") + ".download." + UUID().uuidString
        private let title: String
        let stop: () -> Void
        /// The connection the person said yes to it on.
        let agreed = Connection.now.cost
        private var brief = UIBackgroundTaskIdentifier.invalid
        /// The `BGContinuedProcessingTask` once the system starts it.
        private var continued: BGTask?
        private var share = 0.0
        private var ended = false

        init(title: String, stop: @escaping () -> Void) {
            self.title = title
            self.stop = stop
        }

        func ask() {
            brief = UIApplication.shared.beginBackgroundTask(withName: title) { [weak self] in
                self?.endBrief()
            }
            guard #available(iOS 26.0, *) else { return }
            let known = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: .main) { [weak self] task in
                MainActor.assumeIsolated {
                    // Started after the download ended.
                    guard let self else { return task.setTaskCompleted(success: true) }
                    self.took(task)
                }
            }
            guard known else { return }
            let request = BGContinuedProcessingTaskRequest(identifier: id, title: title, subtitle: "Cutlass")
            // The call may block, so not on the main thread.
            Task.detached(priority: .userInitiated) {
                do {
                    try BGTaskScheduler.shared.submit(request)
                } catch {
                    logWarning(message: "a download has no time of its own in the background: \(error)")
                }
            }
        }

        private func took(_ task: BGTask) {
            guard !ended else {
                task.setTaskCompleted(success: true)
                return
            }
            continued = task
            task.expirationHandler = { [weak self] in
                DispatchQueue.main.async { self?.expired() }
            }
            progress(share)
        }

        private func expired() {
            guard !ended else { return }
            stop()
            finish(success: false)
        }

        func progress(_ share: Double) {
            self.share = share
            guard #available(iOS 26.0, *), let task = continued as? BGContinuedProcessingTask else { return }
            task.progress.totalUnitCount = 1000
            task.progress.completedUnitCount = Int64(min(max(share, 0), 1) * 1000)
        }

        func end(done: Bool) {
            ended = true
            BGTaskScheduler.shared.cancel(taskRequestWithIdentifier: id)
            finish(success: done)
            endBrief()
        }

        private func finish(success: Bool) {
            continued?.setTaskCompleted(success: success)
            continued = nil
        }

        private func endBrief() {
            guard brief != .invalid else { return }
            UIApplication.shared.endBackgroundTask(brief)
            brief = .invalid
        }
    }
}
