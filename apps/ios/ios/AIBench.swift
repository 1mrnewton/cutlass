#if DEBUG
import Foundation
import os
import SwiftUI

/// The AI tools tried on the phone without a hand on it, for Debug builds.
///
/// Launched with `-cutlassAI <steps>`, the app opens (or makes) the project
/// "AI test enhance" and, for each step named (joined by commas):
///
/// - `download`: downloads every AI model not on the phone yet, through
///   the call the download question makes.
/// - `bench`: times each model on the GPU and the CPU on a made-up 720p
///   frame (Auto beats: 30 s of sound).
/// - `tools`: brings in `Documents/ai-clip.mp4` and `Documents/ai-song.wav`
///   when the project has no clip yet, then runs each tool on them through
///   the same calls the panels make, and reads back what landed.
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

    /// `-cutlassAISkip enhance,denoise` leaves those tools out of `tools`.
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
            return found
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
        say("DONE")
    }

    private static func download(_ root: String) async {
        let models: [AiModelKind] = [.enhance, .denoise, .interpolate, .depth, .beats]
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
        (.enhance, 640, 360, 5, 2),
        (.enhance, 1280, 720, 4, 2),
        (.denoise, 1280, 720, 6, 3),
        (.interpolate, 1280, 720, 5, 3),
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
        let levels = { (try? editor.copyLevels(clipId: video)).flatMap { $0 } }
        // Each tool off first, so every run makes its copy again.
        for tool in [CopyTool.enhance, .denoise, .deflicker, .interpolate] {
            model.setCopyLevel(video, tool, 0)
            await settle(model, "off \(tool)")
        }
        // A stopped job changes nothing.
        model.setCopyLevel(video, .enhance, 2)
        try? await Task.sleep(for: .seconds(3))
        model.stopAI()
        await settle(model, "stopped enhance UHD")
        say("after stop: \(String(describing: levels()))")
        for (tool, level) in [(CopyTool.deflicker, Int64(1)), (.denoise, 1), (.interpolate, 60), (.enhance, 1)]
        where !skip.contains("\(tool)") {
            model.setCopyLevel(video, tool, level)
            await settle(model, "\(tool) \(level)")
            say("levels: \(String(describing: levels()))")
        }
        model.relight(video, "warm_key", 0.8)
        await settle(model, "relight warm_key")
        say("light: \(String(describing: (try? editor.relightOf(clipId: video)).flatMap { $0 }))")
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
}
#endif
