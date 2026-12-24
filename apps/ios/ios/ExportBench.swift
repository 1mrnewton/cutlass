#if DEBUG
import SwiftUI
import UIKit

/// An export made without a hand on the phone, for Debug builds: it checks
/// that the screen is kept on from Export to the saved movie, and that the
/// export waits while the app is not in front and finishes after.
///
/// Launched with `-cutlassBenchExport <photos>`, the app makes the project
/// "Export test" afresh from that many photos it draws, opens the export
/// sheet and starts it. `-cutlassBenchExportSide <pixels>` and
/// `-cutlassBenchExportRate <frames>` pick the size and rate (1080 and 30).
/// While it writes, send the app to the background and bring it back, as
/// with `simctl launch` of another app and then of this one.
///
/// Each line starts with `BENCH export`. At each step of the sheet it
/// prints whether the screen is kept on; on the way back to the front,
/// how many frames were written while away. Then `BENCH export PASS` when
/// the screen was kept on at every working step and let go after, no more
/// than the frame in hand was written away, and the movie was finished;
/// else `FAIL`. The app stays open on the sheet.
///
/// `-cutlassBenchExportBare` runs the sheet without its screen hold and
/// background hold, to show what the bench says without them.
///
/// `-cutlassBenchExportAway` begins the export as if the app were not in
/// front, as when the steps before the frames ended in the background,
/// and tells it three seconds later that the app is active again. No
/// frame may be written before that, not even the first.
@MainActor
enum ExportBench {
    struct Asked {
        var photos: Int
        var side: UInt32
        var rate: UInt32
    }

    nonisolated static let asked: Asked? = {
        let arguments = ProcessInfo.processInfo.arguments
        let value = { (name: String) -> Int? in
            guard let at = arguments.firstIndex(of: name), at + 1 < arguments.count else {
                return nil
            }
            return Int(arguments[at + 1])
        }
        guard let photos = value("-cutlassBenchExport") else { return nil }
        return Asked(
            photos: max(1, photos),
            side: UInt32(value("-cutlassBenchExportSide") ?? 1080),
            rate: UInt32(value("-cutlassBenchExportRate") ?? 30))
    }()

    nonisolated static let bare =
        ProcessInfo.processInfo.arguments.contains("-cutlassBenchExportBare")

    /// Whether the export begins held, as if the app were not in front.
    nonisolated static let startsAway =
        ProcessInfo.processInfo.arguments.contains("-cutlassBenchExportAway")

    static let projectName = "Export test"

    /// The test project, made afresh each launch.
    static func summary() -> ProjectSummary? {
        guard asked != nil else { return nil }
        let root = Places.root
        for found in listProjects(root: root) where found.name == projectName {
            try? deleteProject(root: root, project: found.path)
        }
        guard let path = try? createProject(root: root) else { return nil }
        try? renameProject(root: root, project: path, name: projectName)
        return listProjects(root: root).first { $0.name == projectName }
    }

    static func say(_ text: String) {
        print("BENCH export " + text)
    }

    /// Fill the project with photos, then `show` the export sheet, which
    /// starts by itself.
    static func run(_ model: EditorModel, show: () -> Void) async {
        guard let asked else { return }
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        guard let editor = model.editor else { return say("no editor") }
        let folder = URL.documentsDirectory
        var files: [String] = []
        for index in 0..<asked.photos {
            let file = folder.appending(path: "export-bench-\(index).png")
            try? photo(index).write(to: file)
            files.append(file.path(percentEncoded: false))
        }
        let failed = await Task.detached { () -> String? in
            do {
                for file in files {
                    _ = try editor.append(materialId: try editor.import(path: file))
                }
                try editor.save()
                return nil
            } catch {
                return "\(error)"
            }
        }.value
        if let failed { return say("FAILED to make the project: \(failed)") }
        model.reload()
        try? await Task.sleep(for: .seconds(1))
        say(
            "\(asked.photos) photos, \(model.durationUs / 1000) ms, \(asked.side)p at \(asked.rate)"
                + (bare ? ", bare" : ""))
        watch()
        show()
    }

    /// A picture with a number on a colour of its own, so each frame of
    /// the movie can be told from the next photo's.
    private static func photo(_ index: Int) -> Data {
        let size = CGSize(width: 1920, height: 1080)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        return UIGraphicsImageRenderer(size: size, format: format).pngData { context in
            UIColor(hue: CGFloat(index % 12) / 12, saturation: 0.7, brightness: 0.8, alpha: 1)
                .setFill()
            context.fill(CGRect(origin: .zero, size: size))
            let text = "\(index + 1)" as NSString
            text.draw(
                at: CGPoint(x: 820, y: 340),
                withAttributes: [
                    .font: UIFont.boldSystemFont(ofSize: 360),
                    .foregroundColor: UIColor.white,
                ])
        }
    }

    // MARK: What it saw

    private static var listener: ExportListener?
    /// The working steps where the screen was not kept on.
    private static var dimmed: [String] = []
    /// Frames done when the app entered the background.
    private static var left: UInt64?
    private static var trips = 0
    /// The most frames written during one stay in the background.
    private static var writtenAway: UInt64 = 0
    private static var task = UIBackgroundTaskIdentifier.invalid
    /// Frames written while the export was held from its start; nil
    /// until that was looked at.
    private static var writtenHeld: UInt64?
    private static var releasing = false

    /// The sheet moved to `phase`; `listener` hears its frames.
    static func saw(_ phase: ExportSheet.Phase, _ listener: ExportListener?) {
        guard asked != nil else { return }
        if let listener { self.listener = listener }
        let on = UIApplication.shared.isIdleTimerDisabled
        let (name, working): (String, Bool) =
            switch phase {
            case .choosing: ("choosing", false)
            case let .cleaning(step, _): ("checking (\(step))", true)
            case .writing: ("writing", true)
            case .saving: ("saving", true)
            case .finished: ("finished", false)
            case .failed: ("failed", false)
            }
        if case .writing(let share) = phase, share > 0 {
            if !on, !dimmed.contains(name) { dimmed.append(name) }
            return
        }
        say("\(name): screen kept on \(on)")
        if working, !on, !dimmed.contains(name) { dimmed.append(name) }
        if case .writing = phase, startsAway, !releasing {
            releasing = true
            Task {
                try? await Task.sleep(for: .seconds(3))
                let done = self.listener?.done ?? 0
                writtenHeld = done
                say("held from the start for 3 s: \(done) frames written, "
                    + "waiting \(self.listener?.parked ?? false)")
                NotificationCenter.default.post(
                    name: UIApplication.didBecomeActiveNotification, object: nil)
            }
        }
        switch phase {
        case let .finished(file, photos):
            let size = (try? FileManager.default.attributesOfItem(
                atPath: file.path(percentEncoded: false))[.size] as? Int) ?? 0
            say("movie \(file.path(percentEncoded: false)), \(size) bytes, in Photos \(photos == .saved)")
            say("frames \(self.listener?.done ?? 0), trips to the background \(trips), "
                + "most frames written away \(writtenAway)")
            let passed = dimmed.isEmpty && (!on || StayAwake.always) && writtenAway <= 1 && size > 0
                && (!startsAway || writtenHeld == 0)
            if !dimmed.isEmpty { say("the screen could dim while " + dimmed.joined(separator: ", ")) }
            say(passed ? "PASS" : "FAIL")
            say("DONE")
        case let .failed(message):
            say("the export failed: \(message)")
            say("FAIL")
            say("DONE")
        default: break
        }
    }

    /// Count the frames written while the app is in the background. A
    /// background task keeps the app running there for a while, so an
    /// export that does not wait is seen to go on.
    private static func watch() {
        let center = NotificationCenter.default
        center.addObserver(
            forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                trips += 1
                left = listener?.done
                say("in the background at frame \(left ?? 0), waiting \(listener?.parked ?? false)")
                task = UIApplication.shared.beginBackgroundTask {
                    UIApplication.shared.endBackgroundTask(task)
                    task = .invalid
                }
            }
        }
        center.addObserver(
            forName: UIApplication.willEnterForegroundNotification, object: nil, queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                let now = listener?.done ?? 0
                let away = now - min(now, left ?? now)
                writtenAway = max(writtenAway, away)
                say("back at frame \(now): \(away) written while away")
                if task != .invalid {
                    UIApplication.shared.endBackgroundTask(task)
                    task = .invalid
                }
            }
        }
    }
}
#endif
