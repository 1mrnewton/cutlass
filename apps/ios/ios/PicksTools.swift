import Observation
import SwiftUI

/// What a finger on the preview does while Remove BG, AI remove or
/// Tracking is open.
enum PickFinger: Equatable {
    /// A tap selects the object under it (MobileSAM) on this frame.
    case select
    /// A drag paints what to keep or take out.
    case paint
    /// A drag draws the box a track starts from.
    case box
    /// A tap boxes the object under it, for a track.
    case tapBox
}

/// The models a pick feature waits for, asked about before they download.
struct PicksAsk {
    let feature: PickFeature
    let question: String
    let then: () -> Void
}

/// What is being picked on the preview: the taps and strokes on one frame
/// not yet added, or the box a track starts from. Rust keeps the picks
/// added; this is only what the finger has done since.
@MainActor
@Observable
final class PicksState {
    var finger: PickFinger?
    /// Whether this phone has been timed following a video, which decides
    /// whether Custom removal is offered on one.
    var followTimed = false
    /// New taps and strokes keep (add to) or take out.
    var keep = true
    /// Painting finds the edge of what the brush touches.
    var smart = true
    /// The brush's size, 0 (smallest) to 1.
    var brush = 0.35
    var taps: [PickTap] = []
    var strokes: [PickStroke] = []
    /// The stroke being painted, in canvas pixels.
    var live: [CGPoint] = []
    /// The timeline time the taps and strokes were made at.
    var at: Int64 = 0
    /// MobileSAM is reading taps.
    var selecting = false
    /// Taps came in while MobileSAM was busy: read them again after.
    var selectAgain = false
    /// How long the last selection took, in milliseconds.
    var lastSelectMs: UInt64?
    /// The box a track starts from, in canvas pixels.
    var box: CanvasRect?
    /// A detector or a tap is finding the box.
    var finding = false
    var ask: PicksAsk?

    var hasPicks: Bool { !taps.isEmpty || !strokes.isEmpty }

    func reset() {
        finger = nil
        keep = true
        taps = []
        strokes = []
        live = []
        selecting = false
        selectAgain = false
        box = nil
        finding = false
    }
}

/// `AIListener` hears the picking jobs too, so they share the AI banner,
/// its share and its Stop.
extension AIListener: JobProgress {}

extension EditorModel {
    // MARK: Reading

    /// The clip's Remove BG; nil for a clip that cannot take it.
    func removeBgState(_ clip: String) -> RemoveBgState? {
        reading("removeBg:" + clip, also: picks.followTimed, or: nil) { try $0.removeBgState(clipId: clip) }
    }

    /// The clip's AI remove; nil for a clip that is not a video.
    func aiRemoveState(_ clip: String) -> AiRemoveState? {
        reading("aiRemove:" + clip, or: nil) { try $0.aiRemoveState(clipId: clip) }
    }

    /// What the item follows; nil when it follows nothing.
    func followState(_ item: String) -> FollowState? {
        reading("following:" + item, or: nil) { try $0.following(itemId: item) }
    }

    // MARK: Models and jobs

    /// Run `then` once `feature`'s models are on the phone, asking before
    /// they download.
    func withPickModels(_ feature: PickFeature, then: @escaping () -> Void) {
        let root = Places.root
        if pickModelsReady(root: root, feature: feature) {
            then()
            return
        }
        guard let question = pickModelsQuestion(root: root, feature: feature) else {
            then()
            return
        }
        picks.ask = PicksAsk(feature: feature, question: question, then: then)
    }

    /// Download the models asked about, then do what waited for them.
    func acceptPickModels() {
        guard let ask = picks.ask else { return }
        picks.ask = nil
        if let now = ai {
            say("\(now.tool) is still working")
            return
        }
        ai = AIWork(tool: "Download", clip: "", stage: "Downloading", fraction: 0)
        let listener = picksListener()
        aiListener = listener
        LongDownload.begin(self.job("models"), "Downloading the model") { listener.stop() }
        let root = Places.root
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try LongDownload.fetch { try downloadPickModels(root: root, feature: ask.feature, progress: listener) }
            }
            await LongDownload.end(self.job("models"), done: result.isSuccess)
            await LongDownload.onScreen()
            await MainActor.run {
                self.ai = nil
                self.aiListener = nil
                switch result {
                case .success: self.onceFree(ask.then)
                case let .failure(error):
                    if listener.stopped {
                        self.say(LongDownload.stopped)
                    } else {
                        self.show(error)
                    }
                }
            }
        }
    }

    func declinePickModels() {
        picks.ask = nil
    }

    /// The banner's name for [`sweepMattes`].
    static let cutTool = "AI edits"

    /// After new media goes in a template's places, make the mattes its
    /// Remove BG clips lack and fill its AI remove photos, in the
    /// background with the banner's share and Stop: a clip inside a
    /// template has no panel to make one from, and without it the place
    /// shows its background, or what was to go. Nothing is downloaded for
    /// it: without the model it waits for the export, which asks.
    func sweepMattes() {
        guard let editor, ai == nil, aiAsk == nil, !exporting else { return }
        Task.detached(priority: .utility) {
            guard let due = try? editor.mattesDue(forExport: false),
                  due.count > 0, due.needs.isEmpty
            else { return }
            await MainActor.run {
                guard self.ai == nil, self.aiAsk == nil, !self.exporting else { return }
                self.ai = AIWork(
                    tool: Self.cutTool, clip: "", stage: "Finishing AI edits", fraction: 0)
                let listener = self.picksListener()
                self.aiListener = listener
                StayAwake.keep(self.job("mattes"), true)
                Front.shared.watch()
                Task.detached(priority: .utility) {
                    // A matte drawn while the app is away would be kept
                    // wrong for good: the sweep waits in front instead.
                    let swept = Result {
                        try listener.drawing {
                            try editor.sweepMattes(forExport: false, progress: listener)
                        }
                    }
                    await MainActor.run {
                        StayAwake.keep(self.job("mattes"), false)
                        self.ai = nil
                        self.aiListener = nil
                        switch swept {
                        case .success: self.reload()
                        // The one in hand was not kept: make it again.
                        case .failure(is Front.Left): self.sweepMattes()
                        case let .failure(error): if !listener.stopped { self.show(error) }
                        }
                    }
                }
            }
        }
    }

    private func picksListener() -> AIListener {
        AIListener { [weak self] stage, fraction in
            Task { @MainActor in
                guard let self, var now = self.ai else { return }
                if let stage { now.stage = stage; now.fraction = nil }
                if let fraction {
                    now.fraction = fraction
                    LongDownload.progress(self.job("models"), fraction)
                }
                self.ai = now
            }
        }
    }

    /// Run a slow picking job on `clip` once `feature`'s models are in, with
    /// the AI banner showing its share and a Stop.
    func runPicks(
        _ tool: String,
        clip: String,
        feature: PickFeature,
        done: @escaping () -> Void = {},
        work: @escaping @Sendable (Editor, AIListener) throws -> Void
    ) {
        withPickModels(feature) { [weak self] in
            Front.shared.watch()
            self?.runAI(tool, clip: clip, needs: []) { editor, listener in
                // What it draws is kept: not while the app is away.
                try listener.drawing { try work(editor, listener) }
                return 0
            } done: { _ in
                done()
            }
        }
    }

    // MARK: Remove BG

    /// Turn Auto removal on, which cuts the clip, or take Remove BG off.
    func setAutoRemoval(_ clip: String, _ on: Bool) {
        if on {
            // A photo is cut by the desktop's model, a video by the
            // lighter portrait one.
            let photo = selectionRead == clip && clipState?.isPhoto == true
            runPicks("Remove BG", clip: clip, feature: photo ? .autoRemovalPhoto : .autoRemoval) { editor, listener in
                try editor.setAutoRemoval(clipId: clip, on: true, progress: listener)
            }
        } else {
            edit { try $0.clearRemoveBg(clipId: clip) }
        }
    }

    func setRemoveBgEdge(_ clip: String, feather: Double, cleanUp: Double) {
        edit { try $0.setRemoveBgEdge(clipId: clip, feather: feather, cleanUp: cleanUp) }
    }

    func clearRemoveBg(_ clip: String) {
        picks.reset()
        edit { try $0.clearRemoveBg(clipId: clip) }
    }

    // MARK: Picking on the preview

    /// Start picking on `clip` for `target`: the preview takes taps.
    func startPicking(_ clip: String, _ target: PickTarget) {
        let feature: PickFeature = target == .keep ? .customRemoval : .aiRemove
        withPickModels(feature) { [weak self] in
            guard let self else { return }
            pause()
            picks.taps = []
            picks.strokes = []
            picks.keep = true
            picks.finger = .select
        }
    }

    /// The taps and strokes so far are on another frame: start again.
    private func pickHere() {
        if picks.hasPicks, picks.at != playheadUs {
            picks.taps = []
            picks.strokes = []
        }
        picks.at = playheadUs
    }

    /// A tap at canvas `point`: select what is under it with the taps
    /// before, and show the selection on the clip.
    func pickTap(_ clip: String, _ point: CGPoint) {
        pickHere()
        picks.taps.append(PickTap(x: point.x, y: point.y, keep: picks.keep))
        select(clip)
    }

    private func select(_ clip: String) {
        guard let editor else { return }
        if picks.selecting {
            picks.selectAgain = true
            return
        }
        let taps = picks.taps
        let at = picks.at
        picks.selecting = true
        Task.detached(priority: .userInitiated) {
            let result = Result { try editor.selectByTaps(clipId: clip, timeUs: at, taps: taps) }
            await MainActor.run {
                self.picks.selecting = false
                switch result {
                case let .success(ms):
                    self.picks.lastSelectMs = ms
                    self.reload()
                case let .failure(error):
                    self.show(error)
                }
                if self.picks.selectAgain {
                    self.picks.selectAgain = false
                    if !self.picks.taps.isEmpty { self.select(clip) }
                }
            }
        }
    }

    /// A painted stroke, in canvas pixels.
    func pickStroke(_ points: [CGPoint]) {
        guard points.count > 1 else { return }
        pickHere()
        picks.strokes.append(PickStroke(
            points: points.map { CanvasPoint(x: $0.x, y: $0.y) },
            size: picks.brush, keep: picks.keep, smart: picks.smart))
    }

    /// Take the last tap or stroke back.
    func undoPickMark(_ clip: String) {
        if picks.finger == .paint, !picks.strokes.isEmpty {
            picks.strokes.removeLast()
        } else if !picks.taps.isEmpty {
            picks.taps.removeLast()
            if picks.taps.isEmpty { clearPickMarks(clip) } else { select(clip) }
        } else if !picks.strokes.isEmpty {
            picks.strokes.removeLast()
        }
    }

    /// Forget the taps and strokes not yet added, and the selection shown.
    func clearPickMarks(_ clip: String) {
        picks.taps = []
        picks.strokes = []
        edit { try $0.clearPickSelection(clipId: clip) }
    }

    /// Add the taps and strokes to the clip's Custom removal (`keep`) or AI
    /// remove (`remove`), and follow them through the clip.
    func applyPicks(_ clip: String, _ target: PickTarget) {
        guard picks.hasPicks else {
            say("Tap or paint on the preview first")
            return
        }
        let taps = picks.taps
        let strokes = picks.strokes
        let at = picks.at
        let (tool, feature): (String, PickFeature) =
            target == .keep ? ("Remove BG", .customRemoval) : ("AI remove", .aiRemove)
        runPicks(tool, clip: clip, feature: feature, done: { [weak self] in
            self?.picks.taps = []
            self?.picks.strokes = []
            self?.picks.finger = nil
        }) { editor, listener in
            try editor.addPick(
                clipId: clip, timeUs: at, target: target, taps: taps, strokes: strokes,
                progress: listener)
        }
    }

    /// Take a pick out, and follow what is left.
    func removePick(_ clip: String, _ target: PickTarget, frameUs: Int64) {
        let feature: PickFeature = target == .keep ? .customRemoval : .aiRemove
        runPicks(target == .keep ? "Remove BG" : "AI remove", clip: clip, feature: feature) {
            editor, listener in
            try editor.removePick(clipId: clip, target: target, frameUs: frameUs, progress: listener)
        }
    }

    /// Make what a stopped job left unmade.
    func makePicked(_ clip: String, _ target: PickTarget) {
        let feature: PickFeature = target == .keep ? .customRemoval : .aiRemove
        runPicks(target == .keep ? "Remove BG" : "AI remove", clip: clip, feature: feature) {
            editor, listener in
            try editor.makePicked(clipId: clip, progress: listener)
        }
    }

    // MARK: AI remove

    func setAiRemoveGrow(_ clip: String, _ grow: Double) {
        runPicks("AI remove", clip: clip, feature: .aiRemove) { editor, listener in
            try editor.setAiRemoveGrow(clipId: clip, grow: grow, progress: listener)
        }
    }

    func clearAiRemove(_ clip: String) {
        picks.reset()
        edit { try $0.clearAiRemove(clipId: clip) }
    }

    // MARK: Tracking

    /// Show the box a track for `item` starts with, around where it sits.
    func startTrackBox(_ item: String) {
        let at = playheadUs
        ask({ try $0.trackStart(itemId: item, timeUs: at) }) { [weak self] result in
            guard let self else { return }
            switch result {
            case let .success(rect):
                picks.box = rect
                if picks.finger == nil { picks.finger = .box }
            case let .failure(error):
                picks.box = nil
                picks.finger = nil
                show(error)
            }
        }
    }

    /// Box the face, body or hand in the video under `item` nearest it.
    func findTrackPart(_ item: String, _ part: BodyPart) {
        withPickModels(.tracking) { [weak self] in
            guard let self, let editor else { return }
            pause()
            let at = playheadUs
            picks.finding = true
            Task.detached(priority: .userInitiated) {
                let result = Result { try editor.findTrackPart(itemId: item, timeUs: at, part: part) }
                await MainActor.run {
                    self.picks.finding = false
                    switch result {
                    case let .success(rect?):
                        self.picks.box = rect
                        self.picks.finger = .box
                    case .success(nil):
                        self.say("No \(part) found in this frame")
                    case let .failure(error):
                        self.show(error)
                    }
                }
            }
        }
    }

    /// Box the object tapped at canvas `point` in the video under `item`.
    func tapTrackBox(_ item: String, _ point: CGPoint) {
        guard let editor, !picks.finding else { return }
        let at = playheadUs
        picks.finding = true
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try editor.tapTrackBox(itemId: item, timeUs: at, x: point.x, y: point.y)
            }
            await MainActor.run {
                self.picks.finding = false
                switch result {
                case let .success(rect):
                    self.picks.box = rect
                    self.picks.finger = .box
                case let .failure(error):
                    self.show(error)
                }
            }
        }
    }

    /// Track what the box holds through the video under `item`, and make
    /// the item follow it.
    func trackItem(_ item: String) {
        guard let rect = picks.box else {
            say("Draw a box around what to follow")
            return
        }
        let at = playheadUs
        runPicks("Tracking", clip: item, feature: .tracking, done: { [weak self] in
            self?.picks.box = nil
            self?.picks.finger = nil
        }) { editor, listener in
            try editor.trackItem(itemId: item, timeUs: at, rect: rect, progress: listener)
        }
    }

    func stopFollowing(_ item: String) {
        edit { try $0.stopFollowing(itemId: item) }
    }
}

/// The download question for the models a picking tool waits for.
struct PicksModelAlert: ViewModifier {
    let model: EditorModel

    func body(content: Content) -> some View {
        content.alert("Download the models?", isPresented: Binding(
            get: { model.picks.ask != nil },
            set: { if !$0 { model.declinePickModels() } }
        )) {
            Button(Connection.now.download) { model.acceptPickModels() }
            Button("Not now", role: .cancel) { model.declinePickModels() }
        } message: {
            Text(Connection.now.asking(model.picks.ask?.question ?? ""))
        }
    }
}

/// Taps, strokes and the track box on the preview, in canvas pixels, laid
/// over the picture as the draw and mask overlays are.
struct PicksOverlay: View {
    let model: EditorModel
    @State private var boxFrom: CGPoint?

    var body: some View {
        GeometryReader { geometry in
            let canvas = model.canvasSize ?? CGSize(width: 16, height: 9)
            let scale = min(geometry.size.width / canvas.width, geometry.size.height / canvas.height)
            let origin = CGPoint(
                x: (geometry.size.width - canvas.width * scale) / 2,
                y: (geometry.size.height - canvas.height * scale) / 2)
            let toView = { (p: CGPoint) in
                CGPoint(x: origin.x + p.x * scale, y: origin.y + p.y * scale)
            }
            let toCanvas = { (p: CGPoint) in
                CGPoint(x: (p.x - origin.x) / scale, y: (p.y - origin.y) / scale)
            }
            let brushWidth = max(
                2 * (0.005 + 0.095 * model.picks.brush) * min(canvas.width, canvas.height) * scale, 2)
            ZStack {
                Color.clear.contentShape(Rectangle())
                ForEach(Array(model.picks.strokes.enumerated()), id: \.offset) { _, stroke in
                    line(stroke.points.map { toView(CGPoint(x: $0.x, y: $0.y)) })
                        .stroke(
                            (stroke.keep ? Color.green : Color.red).opacity(0.45),
                            style: StrokeStyle(
                                lineWidth: max(
                                    2 * (0.005 + 0.095 * stroke.size)
                                        * min(canvas.width, canvas.height) * scale, 2),
                                lineCap: .round, lineJoin: .round))
                }
                line(model.picks.live.map(toView))
                    .stroke(
                        (model.picks.keep ? Color.green : Color.red).opacity(0.45),
                        style: StrokeStyle(lineWidth: brushWidth, lineCap: .round, lineJoin: .round))
                ForEach(Array(model.picks.taps.enumerated()), id: \.offset) { _, tap in
                    let at = toView(CGPoint(x: tap.x, y: tap.y))
                    Circle()
                        .fill(tap.keep ? Color.green : Color.red)
                        .overlay(Circle().strokeBorder(.white, lineWidth: 2))
                        .frame(width: 18, height: 18)
                        .position(at)
                }
                if let box = model.picks.box {
                    let low = toView(CGPoint(x: box.x0, y: box.y0))
                    let high = toView(CGPoint(x: box.x1, y: box.y1))
                    Rectangle()
                        .strokeBorder(Palette.accent, lineWidth: 2)
                        .frame(width: abs(high.x - low.x), height: abs(high.y - low.y))
                        .position(x: (low.x + high.x) / 2, y: (low.y + high.y) / 2)
                }
                if model.picks.selecting || model.picks.finding {
                    ProgressView().tint(.white)
                }
            }
            .gesture(gesture(toCanvas))
        }
        .accessibilityLabel("Picking area")
    }

    private func line(_ points: [CGPoint]) -> Path {
        Path { path in
            guard let first = points.first else { return }
            path.move(to: first)
            if points.count == 1 {
                path.addLine(to: first)
            } else {
                points.dropFirst().forEach { path.addLine(to: $0) }
            }
        }
    }

    private func gesture(_ toCanvas: @escaping (CGPoint) -> CGPoint) -> some Gesture {
        DragGesture(minimumDistance: 0)
            .onChanged { drag in
                switch model.picks.finger {
                case .paint:
                    model.picks.live.append(toCanvas(drag.location))
                case .box:
                    let from = toCanvas(drag.startLocation)
                    let to = toCanvas(drag.location)
                    if hypot(drag.translation.width, drag.translation.height) > 6 {
                        model.picks.box = CanvasRect(x0: from.x, y0: from.y, x1: to.x, y1: to.y)
                    }
                default: break
                }
            }
            .onEnded { drag in
                guard let clip = model.selectedClip else { return }
                let moved = hypot(drag.translation.width, drag.translation.height) > 6
                switch model.picks.finger {
                case .select where !moved:
                    model.pickTap(clip, toCanvas(drag.location))
                case .tapBox where !moved:
                    model.tapTrackBox(clip, toCanvas(drag.location))
                case .paint:
                    var points = model.picks.live
                    if points.count == 1, let only = points.first {
                        points.append(CGPoint(x: only.x + 0.5, y: only.y))
                    }
                    model.picks.live = []
                    model.pickStroke(points)
                default: break
                }
            }
    }
}
