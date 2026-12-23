import AVFAudio
import OSLog
import SwiftUI

@main struct MyApp: App {
    init() {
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
                .onAppear { UIApplication.shared.isIdleTimerDisabled = StayAwake.always }
        }
    }
}

/// Launched with `-cutlassStayAwake`, the screen never dims while the app
/// is in front: for unattended device tests and benches.
enum StayAwake {
    static let always = ProcessInfo.processInfo.arguments.contains("-cutlassStayAwake")
}
