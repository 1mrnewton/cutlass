#if DEBUG
import Foundation
import os
import SwiftUI

/// Remove BG, AI remove and Tracking tried on the phone without a hand on
/// it, for Debug builds only.
///
/// Launched with `-cutlassPicks <steps>`, the app opens (or makes) the
/// project "AI test picks", brings in `Documents/picks-clip.mp4` when it
/// has no clip yet, and runs each step named (joined by commas) through
/// the same calls the panels make:
///
/// - `cpu`: holds the picking models to the CPU for the steps after.
/// - `download`: downloads every picking model not on the phone yet.
/// - `bench`: times each picking model on the GPU and the CPU on a made-up
///   720 by 1280 frame.
/// - `select`: taps the middle of the frame at 1 s, then a second tap,
///   and says how long each selection took (the first reads the frame).
/// - `auto`: turns Auto removal on and makes the matte.
/// - `followbench`: times the follower at several sides and memories.
/// - `peoplebench`: times the person finder (PP-HumanSeg), MODNet and
///   Auto removal's model at 512, 768 and 1024, for Remove BG's routing.
/// - `autoprofile`: where Auto removal's model (BiRefNet_lite) spends a
///   run at 512 and 384, each kind of operation's share.
/// - `photoauto`: brings in the photo and turns Auto removal on there.
/// - `custom`: Custom removal from a tap in the middle at 1 s.
/// - `custom2`: the same from a tap on another object.
/// - `remove`: AI remove from a tap in the middle at 1 s (a phone hides it
///   on videos; the step shows that it is refused there).
/// - `photo`: brings in `Documents/picks-photo.jpg` after the video, and
///   AI removes what a tap in its middle picks, on the GPU, then once more
///   on the CPU (with a new grow, so a new fill is made), timing each.
/// - `track`: puts a shape over the video, finds a face (else a body,
///   else the box around the shape) and makes the shape follow it.
/// - `off`: takes Remove BG and AI remove off again.
///
/// `-cutlassPicksAutoSide n` makes `auto` on a video use BiRefNet_lite read
/// at short side `n` instead of routing.
///
/// Every line it prints starts with `PICKS`, and also goes to the Cutlass
/// log. It does not quit: the app is left open on the project.
@MainActor
enum PicksBench {
    static let steps: [String]? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassPicks"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    /// `-cutlassPicksPhotoAt x,y`: where `photo` taps, as shares of the
    /// canvas; its middle when not given.
    static let photoAt: CGPoint? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassPicksPhotoAt"), at + 1 < arguments.count else {
            return nil
        }
        let shares = arguments[at + 1].split(separator: ",").compactMap { Double($0) }
        return shares.count == 2 ? CGPoint(x: shares[0], y: shares[1]) : nil
    }()

    /// `-cutlassPicksAutoSide n`: Auto removal on a video is BiRefNet_lite
    /// read at short side `n`, not routed, to time smaller reads.
    static let autoSide: UInt32? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassPicksAutoSide"), at + 1 < arguments.count else {
            return nil
        }
        return UInt32(arguments[at + 1])
    }()

    /// `-cutlassPicksProject name`: the project to use or make, "AI test
    /// picks" when not given.
    /// `-cutlassPicksClip name`: the file in Documents a new project brings
    /// in, `picks-clip.mp4` when not given.
    static let clipName: String = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassPicksClip"), at + 1 < arguments.count else {
            return "picks-clip.mp4"
        }
        return arguments[at + 1]
    }()

    static let projectName: String = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassPicksProject"), at + 1 < arguments.count else {
            return "AI test picks"
        }
        return arguments[at + 1]
    }()
    private static let log = Logger(subsystem: "cutlass", category: "picks")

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
        print("PICKS " + text)
        log.notice("PICKS \(text, privacy: .public)")
    }

    static func run(_ model: EditorModel) async {
        guard let steps else { return }
        if let autoSide {
            pickBenchAutoSide(side: autoSide)
            say("auto removal: BiRefNet_lite at \(autoSide)")
        }
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        let root = Places.root
        // How hot the phone runs, every 15 s: a run that slows as it goes
        // may be the phone cooling itself.
        let heat = Task.detached {
            while !Task.isCancelled {
                await say("thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
                try? await Task.sleep(for: .seconds(15))
            }
        }
        defer { heat.cancel() }
        if steps.contains("cpu") { setPicksOnCpu(cpu: true) }
        let started = ContinuousClock.now
        let processor = await Task.detached { (try? pickComputeName(root: root)) ?? "error" }.value
        say("processor \(processor), settled in \(ContinuousClock.now - started)")
        if steps.contains("download") { await download(root) }
        if steps.contains("bench") { await bench(root) }
        if steps.contains("followbench") { await bench(root, followBenches) }
        if steps.contains("peoplebench") { await bench(root, peopleBenches) }
        if steps.contains("autoprofile") { await profileAuto(root) }
        guard let video = await video(model) else {
            say("no video clip")
            say("DONE")
            return
        }
        model.selectedClip = video
        let middle = model.canvasSize.map { CGPoint(x: $0.width / 2, y: $0.height / 2) }
            ?? CGPoint(x: 540, y: 960)
        for step in steps {
            switch step {
            case "select": await select(model, video, middle)
            case "auto":
                model.setAutoRemoval(video, true)
                await settle(model, "auto")
                say("remove bg: \(String(describing: state(model, video)))")
            case "custom": await pick(model, video, middle, .keep)
            case "custom2":
                // Another object (the boy on the right), so a matte made
                // before is not reused.
                let side = model.canvasSize.map { CGPoint(x: $0.width * 0.8, y: $0.height * 0.6) }
                    ?? CGPoint(x: 864, y: 1152)
                await pick(model, video, side, .keep, what: "custom2")
            case "remove": await pick(model, video, middle, .remove)
            case "photo":
                let spot = photoAt.map { CGPoint(x: middle.x * 2 * $0.x, y: middle.y * 2 * $0.y) } ?? middle
                await photo(model, video, spot)
            case "photoauto": await photoAuto(model)
            case "track": await track(model, video)
            case "off":
                model.clearRemoveBg(video)
                model.clearAiRemove(video)
                try? await Task.sleep(for: .seconds(1))
                say("off: \(String(describing: state(model, video)))")
            default: break
            }
        }
        model.picks.reset()
        model.selectedClip = video
        model.seek(1_000_000)
        say("DONE")
    }

    private static func state(_ model: EditorModel, _ clip: String) -> (RemoveBgState?, AiRemoveState?) {
        guard let editor = model.editor else { return (nil, nil) }
        return (
            (try? editor.removeBgState(clipId: clip)).flatMap { $0 },
            (try? editor.aiRemoveState(clipId: clip)).flatMap { $0 })
    }

    private static func download(_ root: String) async {
        let features: [PickFeature] = [.autoRemoval, .autoRemovalPhoto, .customRemoval, .aiRemove, .tracking]
        for feature in features where !pickModelsReady(root: root, feature: feature) {
            let started = ContinuousClock.now
            let listener = AIListener { _, _ in }
            let result = await Task.detached {
                Result { try downloadPickModels(root: root, feature: feature, progress: listener) }
            }.value
            say("download \(feature): \(result.map { "ok" }) in \(ContinuousClock.now - started)")
        }
        for feature in features {
            say("ready \(feature): \(pickModelsReady(root: root, feature: feature))")
        }
    }

    /// Each picking model on each processor: (model, GPU runs, CPU runs),
    /// on a 720 by 1280 frame, as the test clip's.
    private static let benches: [(PickBenchModel, UInt32, UInt32)] = [
        (.select, 4, 3),
        (.face, 4, 0),
        (.portrait, 4, 3),
        (.auto(side: 512), 4, 2),
        (.auto(side: 768), 3, 2),
        (.auto(side: 1024), 3, 2),
        (.follow(side: 1024, recent: 6, half: false), 4, 3),
        (.inpaint, 3, 2),
    ]

    /// The follower at the side and memory it was trained at, and at
    /// quicker ones, in 32-bit and 16-bit floats, each run long enough to
    /// fill its memory.
    private static let followBenches: [(PickBenchModel, UInt32, UInt32)] = [
        (.follow(side: 1024, recent: 6, half: false), 12, 0),
        (.follow(side: 640, recent: 3, half: false), 12, 0),
        (.follow(side: 640, recent: 3, half: true), 12, 0),
        (.follow(side: 576, recent: 3, half: true), 12, 0),
        (.follow(side: 512, recent: 3, half: true), 12, 0),
    ]

    /// The models Remove BG's routing would choose between, each run long
    /// enough for a steady middle.
    private static let peopleBenches: [(PickBenchModel, UInt32, UInt32)] = [
        (.people, 12, 8),
        (.portrait, 8, 3),
        (.auto(side: 512), 6, 0),
        (.auto(side: 768), 5, 0),
        (.auto(side: 1024), 4, 0),
    ]

    /// Where Auto removal's model spends a run at 512 and 384, kind by kind.
    private static func profileAuto(_ root: String) async {
        for side: UInt32 in [512, 384] {
            let text = await Task.detached { () -> String in
                do { return try pickProfileAuto(root: root, side: side) } catch { return "failed: \(error)" }
            }.value
            for line in text.split(separator: "\n") { say("profile \(line)") }
        }
    }

    private static func bench(_ root: String, _ benches: [(PickBenchModel, UInt32, UInt32)] = benches) async {
        for (kind, gpuRuns, cpuRuns) in benches {
            for gpu in [true, false] where (gpu ? gpuRuns : cpuRuns) > 0 {
                let line = await Task.detached {
                    do {
                        return try pickBench(
                            root: root, model: kind, gpu: gpu, width: 720, height: 1280,
                            runs: gpu ? gpuRuns : cpuRuns)
                    } catch {
                        return "\(kind) on the \(gpu ? "GPU" : "CPU"): \(error)"
                    }
                }.value
                say("bench " + line)
            }
        }
    }

    private static func wait(_ until: () -> Bool) async {
        for _ in 0..<400 where !until() {
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    /// The project's video, brought in the first time.
    private static func video(_ model: EditorModel) async -> String? {
        if model.lanes.flatMap(\.clips).isEmpty {
            model.importFile(at: URL.documentsDirectory.appending(path: clipName))
            await wait { !model.lanes.flatMap(\.clips).isEmpty }
        }
        return model.lanes.first(where: \.main)?.clips.first?.id
    }

    /// Wait until the job under way ends, accepting any download asked.
    private static func settle(_ model: EditorModel, _ what: String) async {
        try? await Task.sleep(for: .milliseconds(200))
        while model.ai != nil || model.picks.ask != nil || model.aiAsk != nil {
            if model.picks.ask != nil {
                say("\(what): asked to download; accepting")
                model.acceptPickModels()
            }
            if model.aiAsk != nil { model.acceptAIModel() }
            try? await Task.sleep(for: .milliseconds(100))
        }
        if let took = model.aiTook {
            say("\(what): \(took.tool) \(took.landed ? "landed" : "failed") in \(took.took)")
        }
        if let notice = model.notice { say("\(what): notice \(notice.text)") }
        model.aiTook = nil
        try? await Task.sleep(for: .milliseconds(300))
    }

    private static func tap(_ model: EditorModel, _ clip: String, _ at: CGPoint) async {
        model.pickTap(clip, at)
        try? await Task.sleep(for: .milliseconds(50))
        await wait { !model.picks.selecting }
    }

    private static func select(_ model: EditorModel, _ clip: String, _ middle: CGPoint) async {
        model.seek(1_000_000)
        try? await Task.sleep(for: .milliseconds(500))
        model.startPicking(clip, .keep)
        await settle(model, "select models")
        model.picks.finger = .select
        model.picks.lastSelectMs = nil
        await tap(model, clip, middle)
        say("select first tap (reads the frame): \(model.picks.lastSelectMs.map { "\($0) ms" } ?? "failed")")
        for (index, offset) in [(2, 80.0), (3, -80.0), (4, 40.0)] {
            await tap(model, clip, CGPoint(x: middle.x + offset, y: middle.y - offset))
            say("select tap \(index): \(model.picks.lastSelectMs.map { "\($0) ms" } ?? "failed")")
        }
        model.clearPickMarks(clip)
        model.picks.finger = nil
        try? await Task.sleep(for: .milliseconds(300))
    }

    /// The selected clip's AI remove tool, as its bar shows it.
    private static func offersAiRemove(_ model: EditorModel, _ clip: String) async -> Bool {
        model.selectedClip = clip
        await wait { model.selectionRead == clip && model.clipState != nil }
        return model.clipState?.canAiRemove == true
    }

    /// Brings in `Documents/picks-photo.jpg` as a new clip on the main row.
    private static func importPhoto(_ model: EditorModel, _ what: String) async -> Clip? {
        let before = Set(model.lanes.flatMap(\.clips).map(\.id))
        model.selectedClip = nil
        model.importFile(at: URL.documentsDirectory.appending(path: "picks-photo.jpg"))
        await wait { model.lanes.flatMap(\.clips).count > before.count }
        guard let clip = model.lanes.first(where: \.main)?.clips.first(where: { !before.contains($0.id) })
        else {
            say("\(what): it did not land")
            return nil
        }
        return clip
    }

    /// Auto removal on a photo, which the desktop's model cuts.
    private static func photoAuto(_ model: EditorModel) async {
        guard let clip = await importPhoto(model, "photo auto") else { return }
        model.selectedClip = clip.id
        model.seek(clip.startUs + clip.durationUs / 2)
        await wait { model.selectionRead == clip.id && model.clipState != nil }
        say("photo auto: a photo: \(model.clipState?.isPhoto == true)")
        model.setAutoRemoval(clip.id, true)
        await settle(model, "photo auto")
        say("photo auto: \(String(describing: state(model, clip.id)))")
    }

    private static func photo(_ model: EditorModel, _ video: String, _ middle: CGPoint) async {
        say("photo: the video offers AI remove: \(await offersAiRemove(model, video))")
        guard let clip = await importPhoto(model, "photo") else { return }
        say("photo: the photo offers AI remove: \(await offersAiRemove(model, clip.id))")
        let at = clip.startUs + clip.durationUs / 2
        await pick(model, clip.id, middle, .remove, at: at, what: "photo gpu")
        setPicksOnCpu(cpu: true)
        model.setAiRemoveGrow(clip.id, 0.75)
        await settle(model, "photo cpu")
        say("photo cpu: \(String(describing: state(model, clip.id)))")
        setPicksOnCpu(cpu: false)
        model.selectedClip = clip.id
        model.seek(at)
    }

    private static func pick(
        _ model: EditorModel, _ clip: String, _ middle: CGPoint, _ target: PickTarget,
        at: Int64 = 1_000_000, what: String? = nil
    ) async {
        let what = what ?? (target == .keep ? "custom" : "remove")
        model.seek(at)
        try? await Task.sleep(for: .milliseconds(500))
        model.startPicking(clip, target)
        await settle(model, "\(what) models")
        model.picks.finger = .select
        await tap(model, clip, middle)
        say("\(what) tap: \(model.picks.lastSelectMs.map { "\($0) ms" } ?? "failed")")
        model.applyPicks(clip, target)
        await settle(model, what)
        say("\(what): \(String(describing: state(model, clip)))")
    }

    private static func track(_ model: EditorModel, _ video: String) async {
        model.seek(1_000_000)
        try? await Task.sleep(for: .milliseconds(500))
        guard let shape = model.shapeList.first else {
            say("track: no shape to add")
            return
        }
        let before = Set(model.lanes.flatMap(\.clips).map(\.id))
        model.selectedClip = nil
        model.addShape(shape.id)
        await wait { model.lanes.flatMap(\.clips).count > before.count }
        guard let item = model.lanes.flatMap(\.clips).map(\.id).first(where: { !before.contains($0) })
        else {
            say("track: the shape did not land")
            return
        }
        model.selectedClip = item
        for part in [BodyPart.face, .body, .hand] {
            model.picks.box = nil
            let started = ContinuousClock.now
            model.findTrackPart(item, part)
            await settle(model, "track \(part) models")
            await wait { !model.picks.finding }
            say("track find \(part): \(String(describing: model.picks.box)) in \(ContinuousClock.now - started)")
            if model.picks.box != nil { break }
        }
        if model.picks.box == nil {
            model.startTrackBox(item)
            await wait { model.picks.box != nil }
            say("track box around the shape: \(String(describing: model.picks.box))")
        }
        model.trackItem(item)
        await settle(model, "track")
        let following = (try? model.editor?.following(itemId: item)).flatMap { $0 }
        say("track: follows \(String(describing: following))")
    }
}
#endif
