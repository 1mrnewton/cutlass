import AVFAudio
import OSLog
import SwiftUI

@main struct MyApp: App {
    init() {
        Scratch.sweep()
        Connection.now.watch()
        // An editor's preview is heard with the ring switch off, like a video.
        // The session is made active when play starts, off the main thread.
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .moviePlayback)
        do {
            try start(root: Places.root)
            setAiDevice(device: AIDevice.name)
            let root = Places.root
            Task.detached(priority: .utility) { Places.keepRemadeOutOfBackups(root: root) }
        } catch {
            Logger(subsystem: "cutlass", category: "app").error("\(error.localizedDescription)")
        }
    }

    var body: some Scene {
        WindowGroup {
            AppScreen()
                .preferredColorScheme(.dark)
                .onAppear { UIApplication.shared.isIdleTimerDisabled = StayAwake.wanted }
        }
    }
}

/// Keeps the screen on while a long job runs, so the phone does not lock
/// in the middle of it and send the app to the background.
///
/// Each job says when it starts and ends under a name of its own. The
/// screen may dim again only once none is left, so one job ending does not
/// let the phone lock under another: an export stops the sweep before it,
/// and that sweep's end arrives after the export began.
///
/// Launched with `-cutlassStayAwake`, the screen never dims while the app
/// is in front: for unattended device tests and benches.
enum StayAwake {
    static let always = ProcessInfo.processInfo.arguments.contains("-cutlassStayAwake")

    private static var jobs: Set<String> = []

    /// `job` starts (`on`) or ends work the screen stays on for.
    static func keep(_ job: String, _ on: Bool) {
        if on { jobs.insert(job) } else { jobs.remove(job) }
        UIApplication.shared.isIdleTimerDisabled = wanted
    }

    /// Whether the screen is to stay on now.
    static var wanted: Bool { always || !jobs.isEmpty }
}
