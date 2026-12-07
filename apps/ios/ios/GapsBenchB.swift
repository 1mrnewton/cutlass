#if DEBUG
import Darwin
import Foundation

/// Loudness, undo across a reopen, caption speech models and saved effect
/// presets tried on the phone without a hand on it, for Debug builds.
///
/// Launched with `-cutlassGapsB <steps>` (joined by commas), the app works
/// on its own projects named "Gaps test …" through the same Rust calls the
/// panels make, prints every line with `GAPSB`, and stays open on the
/// projects screen. The speech clip is `Documents/gaps-speech.m4a`.
///
/// - `loudness`: the clip's mix as it sums, then for each loudness target
///   an export, read back in a project of its own and measured as it sums.
/// - `undo-edit`: four edits and an undo, the project closed and opened
///   again, then undo and redo through every step.
/// - `undo-kill`: one more edit, saved, then the app is killed.
/// - `undo-killcheck`: after a kill, the edit is there and undoes.
/// - `undo-clear`: Clear undo history, and nothing to undo after a reopen.
/// - `captions`: 30 s of the clip heard with each speech model, timed,
///   each downloaded first when it is not on the phone.
/// - `presets`: a noise effect saved as a preset under Yours, found on the
///   shelf and in `Presets/Effects`, then deleted again.
@MainActor
enum GapsBenchB {
    static let steps: [String]? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassGapsB"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    nonisolated static func say(_ text: String) {
        print("GAPSB " + text)
        fflush(stdout)
        // Also kept in Documents/gapsb.txt, for when the console drops.
        let file = URL.documentsDirectory.appending(path: "gapsb.txt")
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
    nonisolated(unsafe) static var root = ""
    nonisolated(unsafe) static var bundle = ""

    static func run() async {
        guard let steps, !ran else { return }
        ran = true
        root = Places.root
        bundle = Places.bundle
        say("start \(steps.joined(separator: ","))")
        await Task.detached(priority: .userInitiated) {
            for step in steps {
                do {
                    switch step {
                    case "loudness": try loudness()
                    case "undo-edit": try undoEdit()
                    case "undo-kill": try undoKill()
                    case "undo-killcheck": try undoKillCheck()
                    case "undo-clear": try undoClear()
                    case "captions": try captions()
                    case "presets": try presets()
                    default: say("unknown step \(step)")
                    }
                } catch {
                    say("\(step) failed: \(error)")
                }
            }
            say("DONE")
        }.value
    }

    // MARK: Projects

    nonisolated static var speechFile: String {
        URL.documentsDirectory.appending(path: "gaps-speech.m4a").path(percentEncoded: false)
    }

    /// The project named `name`, made when there is none, or made again
    /// when `fresh`.
    nonisolated static func project(_ name: String, fresh: Bool) throws -> String {
        if let found = listProjects(root: root).first(where: { $0.name == name }) {
            if !fresh { return found.path }
            try deleteProject(root: root, project: found.path)
        }
        let path = try createProject(root: root)
        try renameProject(root: root, project: path, name: name)
        return path
    }

    nonisolated static func open(_ path: String) throws -> Editor {
        try Editor.open(root: root, bundle: bundle, project: path)
    }

    nonisolated static func seconds(since start: ContinuousClock.Instant) -> String {
        let took = ContinuousClock.now - start
        let seconds = Double(took.components.seconds) + Double(took.components.attoseconds) / 1e18
        return String(format: "%.2f s", seconds)
    }

    /// The speech clip, `seconds` long, at the start of the project.
    nonisolated static func speechClip(_ editor: Editor, seconds: Int64) throws -> String {
        let clip = try editor.append(materialId: try editor.import(path: speechFile))
        _ = try editor.trim(
            clipId: clip, startEdge: false, timeUs: seconds * 1_000_000, snapUs: 0, playheadUs: 0)
        return clip
    }

    nonisolated static func clips(_ editor: Editor) throws -> [Clip] {
        try editor.lanes().flatMap(\.clips)
    }

    // MARK: Loudness

    nonisolated static func levels(_ levels: MixLevels) -> String {
        let loudness = levels.integrated.map { String(format: "%.2f LUFS", $0) } ?? "no loudness"
        return loudness + String(format: ", true peak %.2f dBTP, gain %.2f dB over %.1f s",
                                 levels.truePeakDb, levels.gainDb, levels.seconds)
    }

    nonisolated static func loudness() throws {
        let path = try project("Gaps test loudness", fresh: true)
        let editor = try open(path)
        _ = try speechClip(editor, seconds: 30)
        let asMixed = Mastering(ceiling: nil, loudness: nil)
        say("loudness: the clip as it sums: \(levels(try editor.measureMix(mastering: asMixed)))")
        for target in loudnessTargets() where target == -14 || target == -23 {
            let mastering = Mastering(ceiling: -1, loudness: target)
            try editor.setMastering(mastering: mastering)
            try editor.save()
            say("loudness: target \(target), stored \(try editor.mastering())")
            say("loudness: mastered mix measures \(levels(try editor.measureMix(mastering: mastering)))")
            let file = FileManager.default.temporaryDirectory
                .appending(path: "gaps-loudness\(Int(-target)).mp4").path(percentEncoded: false)
            try? FileManager.default.removeItem(atPath: file)
            let started = ContinuousClock.now
            let exported = try editor.export(path: file, shortSide: 720, progress: Quiet())
            say("loudness: exported \(exported.frames) frames \(exported.width)x\(exported.height) in \(seconds(since: started))")
            // Read the file back as a clip of a project of its own, as it sums.
            let check = try project("Gaps test loudness check", fresh: true)
            say("loudness: check project made")
            let reader = try open(check)
            _ = try reader.append(materialId: try reader.import(path: file))
            say("loudness: export brought in")
            let heard = try reader.measureMix(mastering: asMixed)
            say("loudness: the export read back measures \(levels(heard)); target \(target)")
            try? FileManager.default.removeItem(atPath: file)
        }
        try editor.save()
    }

    // MARK: Undo

    nonisolated static func state(_ editor: Editor) throws -> String {
        let shown = try clips(editor).map { String(format: "%.2fs@%.2f", Double($0.durationUs) / 1e6, $0.volume) }
        let undo = try editor.undoState()
        return "clips [\(shown.joined(separator: " "))], undo \(undo.canUndo), redo \(undo.canRedo)"
    }

    nonisolated static func undoEdit() throws {
        let path = try project("Gaps test undo", fresh: true)
        do {
            let editor = try open(path)
            let clip = try speechClip(editor, seconds: 10)
            let second = try editor.split(clipId: clip, atUs: 5_000_000)
            try editor.setVolume(clipId: clip, volume: 0.5)
            try editor.setVolume(clipId: second, volume: 0.25)
            try editor.undo()
            try editor.save()
            say("undo-edit: before closing: \(try state(editor))")
        }
        // Closed: the editor is let go, which waits for the last save.
        let editor = try open(path)
        say("undo-edit: opened again: \(try state(editor))")
        try editor.redo()
        say("undo-edit: redo: \(try state(editor))")
        var undone = 0
        while (try editor.undoState()).canUndo {
            try editor.undo()
            undone += 1
            say("undo-edit: undo \(undone): \(try state(editor))")
        }
        for step in 1...undone {
            try editor.redo()
            say("undo-edit: redo \(step): \(try state(editor))")
        }
        try editor.save()
    }

    nonisolated static func undoKill() throws {
        let path = try project("Gaps test undo", fresh: false)
        let editor = try open(path)
        guard let first = try clips(editor).first else {
            say("undo-kill: no clip; run undo-edit first")
            return
        }
        try editor.setVolume(clipId: first.id, volume: 0.75)
        // As every edit does: handed to the save thread, not waited for.
        try editor.save()
        say("undo-kill: before the kill: \(try state(editor))")
        Thread.sleep(forTimeInterval: 1)
        say("undo-kill: killing the app")
        kill(getpid(), SIGKILL)
    }

    nonisolated static func undoKillCheck() throws {
        let path = try project("Gaps test undo", fresh: false)
        let editor = try open(path)
        say("undo-killcheck: opened after the kill: \(try state(editor))")
        try editor.undo()
        say("undo-killcheck: undo: \(try state(editor))")
        try editor.redo()
        say("undo-killcheck: redo: \(try state(editor))")
        try editor.save()
    }

    nonisolated static func undoClear() throws {
        let path = try project("Gaps test undo", fresh: false)
        do {
            let editor = try open(path)
            say("undo-clear: before: \(try state(editor))")
            say("undo-clear: asks \"\(clearUndoQuestion())\"")
            try editor.clearUndoHistory()
            say("undo-clear: cleared: \(try state(editor))")
        }
        let editor = try open(path)
        say("undo-clear: opened again: \(try state(editor))")
    }

    // MARK: Captions

    nonisolated static func captions() throws {
        let path = try project("Gaps test captions", fresh: true)
        let editor = try open(path)
        let clip = try speechClip(editor, seconds: 30)
        let kept = speechChoice(root: root)
        for model in speechModels(root: root) {
            say("captions: \(model.name), on the phone \(model.ready)")
            if !model.ready {
                say("captions: asks \"\(model.question)\"")
                let started = ContinuousClock.now
                try downloadSpeechModelOf(root: root, model: model.id, progress: Listener())
                say("captions: downloaded \(model.short) in \(seconds(since: started))")
            }
            // The panel's path: the choice kept in the settings, then
            // Auto captions hears with it.
            try setSpeechChoice(root: root, choice: SpeechChoice(model: model.id, language: ""))
            let started = ContinuousClock.now
            try editor.transcribe(clipId: clip, progress: Listener())
            let took = seconds(since: started)
            let words = try captionText(editor)
            say("captions: \(model.short) heard 30 s in \(took): \(words.count) captions, \"\(words.joined(separator: " ").prefix(160))\"")
            try editor.undo()
        }
        try setSpeechChoice(root: root, choice: kept)
        try editor.save()
    }

    nonisolated static func captionText(_ editor: Editor) throws -> [String] {
        guard let first = try editor.lanes().first(where: { $0.kind == .text })?.clips.first else {
            return []
        }
        return try editor.captionLines(clipId: first.id).map(\.text)
    }

    // MARK: Presets

    nonisolated static func presets() throws {
        let path = try project("Gaps test presets", fresh: true)
        let editor = try open(path)
        _ = try speechClip(editor, seconds: 5)
        let folder = URL(filePath: root).appending(path: "Presets/Effects").path(percentEncoded: false)
        for (recipe, wanted) in [("recipe/fractal-clouds", "Gaps test noise"), ("recipe/bulge-pulse", "Gaps test distortion")] {
            let effect = try editor.addEffect(effectId: recipe, atUs: 0)
            let size = try editor.effectPresetSize(clipId: effect, atUs: 500_000)
            let name = try editor.saveEffectPreset(clipId: effect, atUs: 500_000, name: wanted)
            say("presets: \(recipe) saved as \"\(name)\" keeping \(size) effect")
            let yours = effectChoicesIn(query: "", category: "Yours")
            let mine = yours.first { $0.name == name }
            say("presets: Yours lists \(yours.map(\.name)); found \(mine?.id ?? "nothing")")
            say("presets: Presets/Effects holds \((try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? [])")
            if let mine {
                let placed = try editor.addEffect(effectId: mine.id, atUs: 6_000_000)
                say("presets: the preset placed again as clip \(placed)")
                try editor.forgetEffectPreset(effectId: mine.id)
                say("presets: deleted again; Presets/Effects holds \((try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? [])")
            }
        }
        try editor.save()
    }
}

private final class Quiet: ExportProgress, @unchecked Sendable {
    func progress(done: UInt64, total: UInt64) -> Bool { true }
}

private final class Listener: SpeechProgress, @unchecked Sendable {
    private var last = -1
    func stage(stage: SpeechStage) { GapsBenchB.say("captions: stage \(stage)") }
    func fraction(done: Float) -> Bool {
        let tenth = Int(done * 10)
        if tenth != last {
            last = tenth
            GapsBenchB.say("captions: download \(tenth * 10)%")
        }
        return true
    }
}
#endif
