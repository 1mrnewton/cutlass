#if DEBUG
import os
import SwiftUI

/// A check that the voice model, over a gigabyte, does not outlive the
/// Text to speech panel, for Debug builds only.
///
/// Launched with `-cutlassBenchVoice <project name>`, the app opens that
/// project, selects its first clip and opens the panel. A stand-in makes
/// each sample, as the simulator has no voice model, and notes that the
/// model is loaded; only the app letting go of it clears that. The panel
/// is left in every way there is: its button after a sample, its button
/// during one, a tap that clears the selection, and Home. It prints
/// whether the model was kept while the panel was open and after each way
/// out, then `BENCH voice PASS` or `FAIL`, and quits.
@MainActor
enum VoiceBench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchVoice"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    nonisolated static var on: Bool { project != nil }

    /// Whether the voice model would be in memory now.
    nonisolated static var loaded: Bool {
        get { held.withLock { $0 } }
        set { held.withLock { $0 = newValue } }
    }

    nonisolated private static let held = OSAllocatedUnfairLock(initialState: false)

    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    /// Stands in for `voiceSample`: half a second, stopped as Rust is.
    nonisolated static func sample(_ listener: VoiceListener) throws -> String {
        loaded = true
        listener.stage(stage: .speaking, line: 1, lines: 1)
        for _ in 0..<50 {
            if listener.wasStopped { throw EditorError.Failed(message: "stopped") }
            Thread.sleep(forTimeInterval: 0.01)
        }
        return "/dev/null"
    }

    /// On a task of its own, as Home ends the editor screen's.
    static func run(
        _ model: EditorModel, panel: @escaping @MainActor (Bool) -> Void,
        home: @escaping @MainActor () -> Void
    ) {
        Task { @MainActor in
            while model.isOpening { try? await Task.sleep(for: .milliseconds(50)) }
            try? await Task.sleep(for: .seconds(2))
            let clip = model.lanes.first(where: \.main)?.clips.first?.id
            var passed = clip != nil
            @MainActor func leave(_ name: String, during: Bool = false, _ way: @MainActor () -> Void) async {
                model.selectedClip = clip
                try? await Task.sleep(for: .milliseconds(300))
                panel(true)
                try? await Task.sleep(for: .milliseconds(700))
                model.run(.sample)
                try? await Task.sleep(for: .milliseconds(during ? 200 : 1200))
                let kept = loaded
                way()
                try? await Task.sleep(for: .milliseconds(1500))
                print("BENCH voice \(name): loaded with the panel open \(kept), after it \(loaded)")
                if !kept || loaded { passed = false }
                loaded = false
            }
            await leave("Done after a sample") { panel(false) }
            await leave("Done during a sample", during: true) { panel(false) }
            await leave("selection cleared") { model.selectedClip = nil }
            await leave("Home") { home() }
            print(passed ? "BENCH voice PASS" : "BENCH voice FAIL")
            print("BENCH DONE")
            exit(passed ? 0 : 1)
        }
    }
}
#endif
