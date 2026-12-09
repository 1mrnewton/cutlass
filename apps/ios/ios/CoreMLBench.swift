#if DEBUG
import Darwin
import Foundation

/// Whisper's encoder on Core ML against our own, on the phone without a
/// hand on it, for Debug builds.
///
/// Launched with `-cutlassCoreML <modes>` (joined by commas), the app works
/// on its own project named "AI test coreml" and, for each mode, hears the
/// first 30 s and 60 s of `Documents/coreml-speech.m4a` through the same
/// calls the captions panel makes, timed. A mode is a Core ML compute-unit
/// choice (`ane`, `gpu`, `all`, `cpu`), `ours` for our own encoder, or
/// `parakeet`. Every line is printed with `COREML` and kept in
/// `Documents/coremlbench.txt`, with each stage the banner would show;
/// Rust's stage times and the Core ML load and check go to the Cutlass log.
/// Launch once per mode for its memory peak, which is the process's. With
/// `-cutlassCoreMLFresh` too, Whisper's Core ML check record and Core ML's
/// compiled cache are deleted first, so the first load's work runs again.
@MainActor
enum CoreMLBench {
    static let modes: [String]? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassCoreML"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    nonisolated static func say(_ text: String) {
        print("COREML " + text)
        fflush(stdout)
        let file = URL.documentsDirectory.appending(path: "coremlbench.txt")
        let line = Data((Date().ISO8601Format() + " " + text + "\n").utf8)
        if let handle = try? FileHandle(forWritingTo: file) {
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: line)
            try? handle.close()
        } else {
            try? line.write(to: file)
        }
    }

    private static var ran = false

    static func run() async {
        guard let modes, !ran else { return }
        ran = true
        let root = Places.root
        let bundle = Places.bundle
        if ProcessInfo.processInfo.arguments.contains("-cutlassCoreMLFresh") {
            let record = URL(filePath: root)
                .appending(path: "Models/whisper-large-v3-turbo/coreml/checked.txt")
            let cache = URL.cachesDirectory.appending(path: Bundle.main.bundleIdentifier ?? "")
                .appending(path: "com.apple.e5rt.e5bundlecache")
            for gone in [record, cache] {
                let removed = (try? FileManager.default.removeItem(at: gone)) != nil
                say("fresh: \(gone.lastPathComponent) \(removed ? "deleted" : "was not there")")
            }
        }
        say("start \(modes.joined(separator: ",")), footprint \(megabytes(footprint().now))")
        await Task.detached(priority: .userInitiated) {
            do {
                try bench(modes: modes, root: root, bundle: bundle)
            } catch {
                say("failed: \(error)")
            }
            say("DONE, peak footprint \(megabytes(footprint().peak))")
        }.value
    }

    nonisolated static func bench(modes: [String], root: String, bundle: String) throws {
        let name = "AI test coreml"
        if let found = listProjects(root: root).first(where: { $0.name == name }) {
            try deleteProject(root: root, project: found.path)
        }
        let path = try createProject(root: root)
        try renameProject(root: root, project: path, name: name)
        let editor = try Editor.open(root: root, bundle: bundle, project: path)
        let file = URL.documentsDirectory.appending(path: "coreml-speech.m4a").path(percentEncoded: false)
        let material = try editor.import(path: file)
        let kept = speechChoice(root: root)
        defer { try? setSpeechChoice(root: root, choice: kept) }
        for mode in modes {
            let model = mode == "parakeet" ? "parakeet-unified-en-0.6b" : "whisper-large-v3-turbo"
            setenv("CUTLASS_COREML_UNITS", mode == "ours" ? "off" : mode, 1)
            try setSpeechChoice(root: root, choice: SpeechChoice(model: model, language: "en"))
            for seconds: Int64 in [30, 60] {
                let clip = try editor.append(materialId: material)
                _ = try editor.trim(
                    clipId: clip, startEdge: false, timeUs: seconds * 1_000_000, snapUs: 0, playheadUs: 0)
                let started = ContinuousClock.now
                try editor.transcribe(clipId: clip, progress: Quiet())
                let took = ContinuousClock.now - started
                let lines = try captionText(editor)
                say(String(format: "%@ %llds heard in %.2f s, footprint now %@ peak %@: %d captions: ",
                           mode, seconds, inSeconds(took), megabytes(footprint().now),
                           megabytes(footprint().peak), lines.count) + lines.joined(separator: " | "))
                try editor.undo()
                try editor.undo()
                try editor.undo()
            }
        }
        try editor.save()
    }

    nonisolated static func inSeconds(_ took: Duration) -> Double {
        Double(took.components.seconds) + Double(took.components.attoseconds) / 1e18
    }

    nonisolated static func captionText(_ editor: Editor) throws -> [String] {
        guard let first = try editor.lanes().first(where: { $0.kind == .text })?.clips.first else {
            return []
        }
        return try editor.captionLines(clipId: first.id).map(\.text)
    }

    nonisolated static func megabytes(_ bytes: UInt64) -> String {
        String(format: "%.0f MB", Double(bytes) / 1e6)
    }

    /// The process's memory footprint now and its peak since launch.
    nonisolated static func footprint() -> (now: UInt64, peak: UInt64) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return (0, 0) }
        return (info.phys_footprint, UInt64(info.ledger_phys_footprint_peak))
    }
}

/// Says each stage the captions banner would show, as it starts.
private final class Quiet: SpeechProgress, @unchecked Sendable {
    func stage(stage: SpeechStage) { CoreMLBench.say("stage \(stage)") }
    func fraction(done: Float) -> Bool { true }
}
#endif
