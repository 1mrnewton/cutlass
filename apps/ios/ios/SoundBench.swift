#if DEBUG
import AVFAudio

/// A check that play pauses when the sound is taken away, for Debug builds
/// only.
///
/// Launched with `-cutlassBenchSound <project name>`, the app opens that
/// project and plays it four times. During each it posts what iOS does
/// when a call begins, when headphones are pulled out, when headphones are
/// put in and when a call ends: the first two must pause and hold the
/// playhead, the others must not. It prints each, then `BENCH sound PASS`
/// or `FAIL`, and quits. A real call and real headphones need a phone.
@MainActor
enum SoundBench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchSound"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    static func run(_ model: EditorModel) async {
        while model.isOpening { try? await Task.sleep(for: .milliseconds(50)) }
        try? await Task.sleep(for: .seconds(2))
        var passed = true
        func check(
            _ name: String, _ note: Notification.Name, _ key: String, _ value: UInt, pauses: Bool
        ) async {
            model.seek(0)
            model.play()
            try? await Task.sleep(for: .seconds(1))
            let playing = model.isPlaying
            let heard = model.playheadUs
            NotificationCenter.default.post(
                name: note, object: AVAudioSession.sharedInstance(), userInfo: [key: value])
            try? await Task.sleep(for: .milliseconds(300))
            let after = model.isPlaying
            let first = model.playheadUs
            try? await Task.sleep(for: .milliseconds(500))
            let moved = model.playheadUs - first
            print(
                "BENCH sound \(name): playing \(playing) at \(heard / 1000) ms, "
                    + "after it playing \(after), then moved \(moved / 1000) ms")
            if !playing || heard <= 0 || after == pauses || (moved == 0) != pauses { passed = false }
            model.pause()
            try? await Task.sleep(for: .milliseconds(300))
        }
        let interruption = AVAudioSession.interruptionNotification
        let route = AVAudioSession.routeChangeNotification
        await check(
            "a call begins", interruption, AVAudioSessionInterruptionTypeKey,
            AVAudioSession.InterruptionType.began.rawValue, pauses: true)
        await check(
            "headphones out", route, AVAudioSessionRouteChangeReasonKey,
            AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue, pauses: true)
        await check(
            "headphones in", route, AVAudioSessionRouteChangeReasonKey,
            AVAudioSession.RouteChangeReason.newDeviceAvailable.rawValue, pauses: false)
        await check(
            "a call ends", interruption, AVAudioSessionInterruptionTypeKey,
            AVAudioSession.InterruptionType.ended.rawValue, pauses: false)
        print(passed ? "BENCH sound PASS" : "BENCH sound FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }
}
#endif
