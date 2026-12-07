#if DEBUG
import Foundation
import os
import SwiftUI

/// The AI tools tried on the phone without a hand on it, for Debug builds.
///
/// Launched with `-cutlassAI <steps>`, the app opens (or makes) the project
/// "AI test enhance" and, for each step named (joined by commas):
///
/// - `fresh`: deletes the test project first, so it starts empty.
/// - `download`: downloads every AI model not on the phone yet, through
///   the call the download question makes.
/// - `bench`: times the Auto reframe and Auto beats models on the GPU and
///   the CPU, on a made-up 720p frame and 30 s of sound.
/// - `tools`: brings in `Documents/ai-clip.mp4` and `Documents/ai-song.wav`
///   when the project has no clip yet, then runs each tool on them through
///   the same calls the panels make, and reads back what landed.
///
/// - `elsewhere`: brings in `Documents/ai-short.mp4` when the project has
///   no clip yet, sets Reduce image noise on it as a computer would (only in
///   builds with `AI_TEST_LEVELS`), then checks that the phone keeps the
///   copy, refuses Remove flicker plainly and plays.
/// - `elsewhere-check`: on a later launch, checks the clip still has its
///   copy and plays.
///
/// Every line it prints starts with `AIBENCH`. It does not quit: the app is
/// left open on the project.
@MainActor
enum AIBench {
    static let steps: [String]? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassAI"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    /// `-cutlassAIModels denoise,depth` benches only those models.
    static let only: [String]? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassAIModels"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    /// `-cutlassAISkip deflicker` leaves Remove flicker out of `tools`.
    static let skip: [String] = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassAISkip"), at + 1 < arguments.count else {
            return []
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    /// What the system still lets the app take before it is stopped.
    static var headroom: String {
        "\(os_proc_available_memory() / 1_048_576) MB free"
    }

    static let projectName = "AI test enhance"

    /// The test project, made the first time.
    static func summary() -> ProjectSummary? {
        guard steps != nil else { return nil }
        let root = Places.root
        if let found = listProjects(root: root).first(where: { $0.name == projectName }) {
            guard steps?.contains("fresh") == true else { return found }
            // Its clips may carry levels a phone does not set: start clean.
            try? deleteProject(root: root, project: found.path)
        }
        guard let path = try? createProject(root: root) else { return nil }
        try? renameProject(root: root, project: path, name: projectName)
        return listProjects(root: root).first { $0.name == projectName }
    }

    static func say(_ text: String) {
        print("AIBENCH " + text)
    }

    static func run(_ model: EditorModel) async {
        guard let steps else { return }
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        let root = Places.root
        let started = ContinuousClock.now
        let processor = await Task.detached { (try? aiProcessor(root: root)) ?? "error" }.value
        say("processor \(processor), settled in \(ContinuousClock.now - started)")
        if steps.contains("download") { await download(root) }
        if steps.contains("bench") { await bench(root) }
        if steps.contains("tools") { await tools(model) }
        if steps.contains("elsewhere") { await elsewhere(model, make: true) }
        if steps.contains("elsewhere-check") { await elsewhere(model, make: false) }
        say("DONE")
    }

    private static func download(_ root: String) async {
        let models: [AiModelKind] = [.depth, .beats]
        for kind in models where !aiModelReady(root: root, model: kind) {
            let started = ContinuousClock.now
            let listener = AIListener { _, _ in }
            let result = await Task.detached {
                Result { try downloadAiModel(root: root, model: kind, progress: listener) }
            }.value
            say("download \(kind): \(result.map { "ok" }) in \(ContinuousClock.now - started)")
        }
        for kind in models {
            say("ready \(kind): \(aiModelReady(root: root, model: kind))")
        }
    }

    /// Each model on each processor: (model, width, height, GPU runs, CPU runs).
    private static let benches: [(AiModelKind, UInt32, UInt32, UInt32, UInt32)] = [
        (.depth, 1280, 720, 5, 3),
        (.beats, 0, 0, 3, 2),
    ]

    private static func bench(_ root: String) async {
        for (kind, width, height, gpuRuns, cpuRuns) in benches
        where only.map({ $0.contains("\(kind)") }) ?? true {
            for gpu in [true, false] {
                say("bench \(kind) on the \(gpu ? "GPU" : "CPU") at \(width)x\(height): \(headroom)")
                let line = await Task.detached {
                    do {
                        return try aiBench(
                            root: root, model: kind, gpu: gpu, width: width, height: height,
                            runs: gpu ? gpuRuns : cpuRuns)
                    } catch {
                        return "\(kind) on the \(gpu ? "GPU" : "CPU"): \(error)"
                    }
                }.value
                say("bench " + line + ", then \(headroom)")
            }
        }
    }

    /// Wait until the AI work under way ends, and say how it went.
    private static func settle(_ model: EditorModel, _ what: String) async {
        try? await Task.sleep(for: .milliseconds(200))
        while model.ai != nil || model.aiAsk != nil {
            if model.aiAsk != nil {
                say("\(what): asked to download \(model.aiAsk!.model); accepting")
                model.acceptAIModel()
            }
            try? await Task.sleep(for: .milliseconds(100))
        }
        if let took = model.aiTook {
            say("\(what): \(took.tool) \(took.landed ? "landed" : "failed") in \(took.took)")
        }
        say("\(what): \(headroom)")
        if let notice = model.notice { say("\(what): notice \(notice.text)") }
        model.aiTook = nil
        try? await Task.sleep(for: .milliseconds(300))
    }

    private static func wait(_ until: () -> Bool) async {
        for _ in 0..<200 where !until() {
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    private static func tools(_ model: EditorModel) async {
        guard let editor = model.editor else { return }
        let documents = URL.documentsDirectory
        let movie = documents.appending(path: "ai-clip.mp4")
        let song = documents.appending(path: "ai-song.wav")
        if model.lanes.flatMap(\.clips).isEmpty {
            model.importFile(at: movie)
            await wait { !model.lanes.flatMap(\.clips).isEmpty }
            model.selectedClip = nil
            model.importSound(at: song)
            await wait { model.lanes.flatMap(\.clips).count >= 2 }
        }
        let video = model.lanes.first(where: \.main)?.clips.first?.id
        let sound = model.lanes.first(where: { $0.kind == .audio })?.clips.first?.id
        guard let video else {
            say("tools: no video clip")
            return
        }
        say("tools: video \(video), sound \(sound ?? "none")")
        let flicker = { (try? editor.flickerOf(clipId: video)).flatMap { $0 }?.level }
        // Off first, so the run makes the copy again.
        model.setDeflicker(video, 0)
        await settle(model, "flicker off")
        if !skip.contains("deflicker") {
            // A stopped job changes nothing.
            model.setDeflicker(video, 1)
            try? await Task.sleep(for: .milliseconds(300))
            model.stopAI()
            await settle(model, "stopped flicker")
            say("after stop: \(String(describing: flicker()))")
            model.setDeflicker(video, 1)
            await settle(model, "flicker on")
            say("flicker: \(String(describing: flicker()))")
        }
        // Off first, so the run finds the subject again only when the
        // project lacks it.
        model.reframe(video, "")
        await settle(model, "reframe off")
        model.reframe(video, "9:16")
        await settle(model, "reframe 9:16")
        say("reframe: \(String(describing: (try? editor.reframeOf(clipId: video)).flatMap { $0 }))")
        if let sound {
            model.selectedClip = sound
            try? await Task.sleep(for: .milliseconds(300))
            model.autoBeats()
            await settle(model, "auto beats")
            let beats = model.lanes.flatMap(\.clips).first { $0.id == sound }?.beatsUs.count ?? -1
            say("beats marked on the sound: \(beats)")
        }
        // The picture with every tool on, at a second in.
        model.selectedClip = video
        model.seek(1_000_000)
    }

    /// A clip with levels only a computer sets: its copy, the refusal and
    /// playback.
    private static func elsewhere(_ model: EditorModel, make: Bool) async {
        guard let editor = model.editor else { return }
        // The project's clips show a moment after it opens.
        await wait { !model.lanes.flatMap(\.clips).isEmpty }
        if model.lanes.flatMap(\.clips).isEmpty {
            model.importFile(at: URL.documentsDirectory.appending(path: "ai-short.mp4"))
            await wait { !model.lanes.flatMap(\.clips).isEmpty }
        }
        guard let video = model.lanes.first(where: \.main)?.clips.first?.id else {
            say("elsewhere: no video clip")
            return
        }
        let flicker = { (try? editor.flickerOf(clipId: video)).flatMap { $0 } }
        if make {
            #if AI_TEST_LEVELS
            let started = ContinuousClock.now
            let listener = AIListener { _, _ in }
            let result = await Task.detached {
                Result { try editor.testDenoiseAsAComputer(clipId: video, denoise: 1, progress: listener) }
            }.value
            say("elsewhere: denoise as a computer \(result.map { "ok" }) in \(ContinuousClock.now - started)")
            // Kept in the project, as a computer would have left it.
            say("elsewhere: saved \(Result { try editor.save() }.map { "ok" })")
            #else
            say("elsewhere: this build cannot set levels as a computer")
            #endif
        }
        let found = flicker()
        say("elsewhere: flicker \(String(describing: found))")
        if let copy = found?.copy {
            say("elsewhere: copy on disk \(FileManager.default.fileExists(atPath: copy))")
        }
        model.clearNotice()
        model.setDeflicker(video, 1)
        await settle(model, "elsewhere flicker on")
        say("elsewhere: flicker after \(String(describing: flicker()))")
        model.selectedClip = nil
        model.seek(0)
        model.play()
        for wait in [250, 1000] {
            try? await Task.sleep(for: .milliseconds(wait))
            say("elsewhere: playing \(model.isPlaying), at \(model.playheadUs) us")
        }
        model.pause()
        model.selectedClip = video
    }
}
#endif
