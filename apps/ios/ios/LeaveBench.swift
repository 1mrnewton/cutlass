#if DEBUG
import UIKit

/// A check that play pauses when the app leaves the screen, for Debug
/// builds only.
///
/// Launched with `-cutlassBenchLeave <project name>`, the app opens that
/// project, plays it and prints `BENCH leave now`. Bring another app to the
/// front then, and this one back some seconds later (`simctl launch` does
/// both). The playhead must stand still from the moment the app is in the
/// background, and play must not be on when it is back. The screen must be
/// kept on while it plays, and not once it is paused or has reached the
/// end. It prints what it saw, then `BENCH leave PASS` or `FAIL`, and quits.
@MainActor
enum LeaveBench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchLeave"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    static func run(_ model: EditorModel) async {
        setvbuf(stdout, nil, _IOLBF, 0)
        while model.isOpening { try? await Task.sleep(for: .milliseconds(50)) }
        try? await Task.sleep(for: .seconds(2))
        model.seek(0)
        model.play()
        try? await Task.sleep(for: .seconds(1))
        let played = model.isPlaying && model.playheadUs > 0
        let lit = kept
        // Keep running there for a while, so a play that goes on is seen.
        let task = UIApplication.shared.beginBackgroundTask()
        print("BENCH leave now: playing \(played)")
        await reach(.background)
        try? await Task.sleep(for: .milliseconds(300))
        let left = model.playheadUs
        let away = model.isPlaying
        await reach(.active)
        UIApplication.shared.endBackgroundTask(task)
        try? await Task.sleep(for: .seconds(1))
        let moved = model.playheadUs - left
        let back = model.isPlaying
        let idle = kept
        print(
            "BENCH leave: in the background playing \(away) at \(left / 1000) ms, "
                + "back playing \(back), moved \(moved / 1000) ms")
        // Play still works after it.
        model.play()
        try? await Task.sleep(for: .seconds(1))
        let again = model.isPlaying && model.playheadUs > left
        model.pause()
        print("BENCH leave: plays again \(again)")
        // The last half second, to its end.
        let paused = kept
        model.seek(max(model.durationUs - 500_000, 0))
        model.play()
        try? await Task.sleep(for: .milliseconds(200))
        let near = kept
        try? await Task.sleep(for: .seconds(2))
        let ended = !model.isPlaying
        print(
            "BENCH leave: screen kept on playing \(lit) and \(near), paused \(paused), "
                + "back \(idle), at the end \(kept), ended \(ended)")
        let screen = lit && near && !paused && !idle && !kept && ended
        let passed = played && !away && !back && moved == 0 && again && screen
        print(passed ? "BENCH leave PASS" : "BENCH leave FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }

    private static var kept: Bool { UIApplication.shared.isIdleTimerDisabled }

    private static func reach(_ state: UIApplication.State) async {
        while UIApplication.shared.applicationState != state {
            try? await Task.sleep(for: .milliseconds(50))
        }
    }
}
#endif
