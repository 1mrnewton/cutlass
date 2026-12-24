import SwiftUI

/// How often the editor's big views were built, and templates opened to be
/// played, counted in Debug builds for `StepBench` and `TemplateBench`. In
/// Release each call is empty.
@MainActor
enum Built {
    #if DEBUG
    static var screens = 0
    static var strips = 0
    static var speechReads = 0
    static var templates = 0
    /// The clips each row of the strip was last built with.
    static var clips: [String: Int] = [:]
    /// The spans the thin line of each kind was last built with.
    static var spans: [RowGroup: Int] = [:]
    /// Where parts of the editor were last laid out, on the screen.
    static var frames: [String: CGRect] = [:]
    #endif

    /// The editor laid `part` out in `frame`, of the screen.
    @inline(__always) static func laid(_ part: String, _ frame: CGRect) {
        #if DEBUG
        frames[part] = frame
        #endif
    }

    /// Launched with `-cutlassEveryClip`, a Debug build's strip builds the
    /// clips and the thin lines out of sight too, to compare.
    static let everyClip: Bool = {
        #if DEBUG
        ProcessInfo.processInfo.arguments.contains("-cutlassEveryClip")
        #else
        false
        #endif
    }()

    /// `TimelineStrip` built row `lane` with `count` clips.
    @inline(__always) static func row(_ lane: String, clips count: Int) {
        #if DEBUG
        clips[lane] = count
        #endif
    }

    /// `KindLines` built the line of `group` with `count` spans.
    @inline(__always) static func line(_ group: RowGroup, spans count: Int) {
        #if DEBUG
        spans[group] = count
        #endif
    }

    /// `EditorScreen.body` ran.
    @inline(__always) static func screen() {
        #if DEBUG
        screens += 1
        #endif
    }

    /// `TimelineStrip` built its rows.
    @inline(__always) static func strip() {
        #if DEBUG
        strips += 1
        #endif
    }

    /// The chosen speech model was read from Rust.
    @inline(__always) static func speechRead() {
        #if DEBUG
        speechReads += 1
        #endif
    }

    /// A template's project began to open for its page.
    @inline(__always) static func template() {
        #if DEBUG
        templates += 1
        #endif
    }
}

#if DEBUG
import Darwin

/// A check that a playhead step builds neither the editor screen nor the
/// timeline again, for Debug builds only.
///
/// Launched with `-cutlassBenchSteps <project name>`, the app opens that
/// project and moves the playhead a hundred steps, three times over. For
/// each round it prints how often the screen and the timeline were built,
/// how often the speech settings were read, and the main thread's CPU
/// time; then `BENCH steps PASS` or `FAIL`, and quits. Only the clock, the
/// ruler and the views that slide the rows may follow the playhead: a
/// screen or a timeline built on each step fails, and so does a timeline
/// that builds clips, or spans of the thin lines, more than two screens
/// away. `-cutlassEveryClip` makes it do that.
@MainActor
enum StepBench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchSteps"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    /// The project to open at launch, when this bench was asked for.
    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    /// The most builds a hundred steps may cause: the strip is built again
    /// when the tiles it shows change, never once a step.
    private static let most = (screens: 2, strips: 10, speechReads: 6)

    static func run(_ model: EditorModel) async {
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        try? await Task.sleep(for: .seconds(3))
        print("BENCH steps: \(model.lanes.reduce(0) { $0 + $1.clips.count }) clips")
        var time: Int64 = 0
        var passed = true
        // The most clips the strip held at once, and the most there were
        // within three screens of the playhead: the strip's window reaches
        // a screen and a half past it, and up to one more behind.
        var held = 0
        var near = 0
        for round in 1...3 {
            Built.screens = 0
            Built.strips = 0
            Built.speechReads = 0
            let before = mainCPU()
            for _ in 0..<100 {
                time += 33_333
                model.seek(time)
                try? await Task.sleep(for: .milliseconds(16))
                held = max(held, Built.clips.values.reduce(0, +))
                near = max(near, clipsNear(model))
            }
            let ms = (mainCPU() - before) * 1000
            print(
                "BENCH steps round \(round): \(Built.screens) screen bodies, "
                    + "\(Built.strips) strip bodies, \(Built.speechReads) speech reads, "
                    + String(format: "%.0f ms main-thread CPU", ms))
            if Built.screens > most.screens || Built.strips > most.strips
                || Built.speechReads > most.speechReads
            {
                passed = false
            }
        }
        print("BENCH steps: \(held) clips built at once, \(near) within three screens")
        if held > near + 1 { passed = false }
        // The thin lines, drawn while one kind is open: none of them is an
        // effect's here, so every other kind of the project has one.
        model.rowFocus = .effects
        Built.spans = [:]
        var spans = 0
        var spansNear = 0
        for _ in 0..<100 {
            time += 33_333
            model.seek(time)
            try? await Task.sleep(for: .milliseconds(16))
            spans = max(spans, Built.spans.values.reduce(0, +))
            let reach = Int64(6 * model.lastHalfWidth / model.pixelSize)
            spansNear = max(spansNear, model.lines.flatMap(\.spans).filter {
                $0.startUs <= model.playheadUs + reach && $0.endUs >= model.playheadUs - reach
            }.count)
        }
        print(
            "BENCH steps: \(spans) spans of lines built at once, \(spansNear) within three screens, "
                + "of \(model.lines.reduce(0) { $0 + $1.spans.count })")
        if spans > spansNear + 1 { passed = false }
        print(passed ? "BENCH steps PASS" : "BENCH steps FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }

    private static func clipsNear(_ model: EditorModel) -> Int {
        let reach = Int64(6 * model.lastHalfWidth / model.pixelSize)
        return model.lanes.flatMap(\.clips).filter {
            $0.startUs <= model.playheadUs + reach && $0.endUs >= model.playheadUs - reach
        }.count
    }

    /// The CPU seconds this thread, the main one, has used.
    private static func mainCPU() -> Double {
        var spent = timespec()
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &spent)
        return Double(spent.tv_sec) + Double(spent.tv_nsec) / 1e9
    }
}
#endif
