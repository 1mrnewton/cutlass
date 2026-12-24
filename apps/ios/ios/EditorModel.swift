import AVFAudio
import CoreGraphics
import QuartzCore
import Foundation
import UIKit
import ImageIO
import Observation
import os

/// The open project as the screens see it.
///
/// Every edit goes through the Rust editor, which owns the draft and its
/// history. This model keeps what the screens draw: the rows, the length,
/// the playhead, and the picture at the playhead. A picture is drawn off the
/// main thread; while one draws, only the newest time asked for waits.
/// Rust draws the live picture straight into the preview's Metal layer; a
/// still is read back only while a sheet that shows one is open.
///
/// The main thread never waits on Rust. Calls go through one `RustQueue`
/// in order and their answers come back here; what a screen shows is kept
/// in this model and read again after an edit or a new selection.
@MainActor
@Observable
final class EditorModel {
    private(set) var lanes: [Lane] = []
    /// The group of rows the timeline shows: nil shows main and one row for
    /// each kind; a group shows main and that kind's own rows. It follows
    /// the selection (see `focusAfterSelect`).
    var rowFocus: RowGroup? {
        didSet { if rowFocus != oldValue { regroup() } }
    }
    /// The rows the timeline draws, top first, as Rust groups `lanes`.
    private(set) var rows: [ShownRow] = []
    /// The kinds not open while one is, each a thin line by main.
    private(set) var lines: [TimelineLine] = []
    /// While a clip is held to move, the rows stay as they are, so the
    /// finger keeps its place; the focus catches up when it lets go.
    var holdingRows = false {
        didSet { if !holdingRows && oldValue { followSelection() } }
    }
    /// The cuts between touching main clips, with their transitions.
    private(set) var cuts: [Cut] = []
    /// The cut whose transition the panel edits, by the clip before it.
    var selectedCut: String?
    private(set) var durationUs: Int64 = 0
    private(set) var playheadUs: Int64 = 0 {
        didSet {
            guard playheadUs != oldValue else { return }
            refreshStrip(halfWidth: lastHalfWidth)
            if selectedClip != nil { refreshAtPlayhead() }
        }
    }
    /// The picture at the playhead as a still, read back only while a
    /// sheet showing it holds it (see `holdStill`); the preview itself is
    /// drawn by Rust into its layer.
    private(set) var picture: CGImage?
    /// The project's cover picture, read again after each edit.
    private(set) var coverImage: UIImage?
    private(set) var canvasAspect: CGFloat = 16 / 9
    /// The canvas ratios, Original first, as Rust sizes them for this project.
    private(set) var ratios: [CanvasRatio] = []
    /// What fills the canvas around the main clips.
    private(set) var background: Background = .none
    private(set) var isPlaying = false
    private(set) var isOpening = true
    /// Whether picked clips are still coming in. Picks overlap: Replace or
    /// Add overlay can be used while an earlier pick still downloads, and
    /// the quick one ends first.
    var isImporting: Bool { importsOut > 0 }
    private var importsOut = 0
    /// Why the project did not open. This model never will: `of` makes
    /// another for the next try.
    private(set) var failedOpen: String?
    private(set) var notice: Notice?
    var selectedClip: String? {
        didSet {
            if selectedClip != oldValue {
                refreshStage(now: true)
                followSelection()
            }
        }
    }
    /// The clips picked with Multi-select, in the order picked; nil when
    /// not picking. A tap on a clip adds or drops it.
    var picked: [String]?
    /// The selected picture clip's box on the canvas, as the picture on
    /// screen shows it. Text and sound have none.
    private(set) var stage: Stage?
    /// The box for the draft as it is now. After an edit it waits for the
    /// picture drawn from that draft, so the box never runs ahead of it.
    private var placed: (clip: String?, stage: Stage?) = (nil, nil)
    /// The selected clip's keyframes, and whether one is under the
    /// playhead. Clips that take none have nil.
    private(set) var keys: Keyframes?
    /// The selected clip's in and out animations. Clips that take none
    /// have nil.
    private(set) var animations: ClipAnimations?
    /// The tool bar for the selected clip, as Rust picks it for its row.
    private(set) var selectionBar: ToolBar?
    /// Whether the selected clip is linked to the clips it moves with.
    private(set) var selectionLinked = false
    /// How the selected shape looks; nil when it is not a shape.
    private(set) var selectionShape: ShapeStyle?
    /// What the selected title says; nil when it is not a text clip.
    private(set) var selectionText: TextInfo?
    /// The clip the selection's values above were read for.
    private(set) var selectionRead: String?
    /// How the selected clip stands at the playhead, for its clip tools.
    private(set) var clipState: ClipState?
    /// Whether clips on other rows move and go with the main clip under them.
    private(set) var linkage = false
    /// The Filters panel's filters; they never change.
    let filterList = filterChoices()
    /// The filter the selected clip keeps, or a selected filter layer's own.
    private(set) var clipFilter: ClipFilter?
    /// The selected picture's or adjustment layer's sliders.
    private(set) var adjustSliders: [AdjustSlider]?
    /// The selected clip's masks at the playhead, in order.
    private(set) var masks: [ClipMask] = []
    /// The mask the Mask panel has in hand, by its place in `masks`.
    var maskIndex = 0 {
        didSet { if maskIndex != oldValue { refreshMaskHandles() } }
    }
    /// Where the mask in hand's handles are on the canvas.
    private(set) var maskHandles: MaskHandles?
    /// What a finger on the preview does while the Mask panel is open.
    var maskTool: MaskTool = .handles
    /// A brush mask's stroke width, in canvas pixels.
    var maskBrushSize: Double = 40
    /// The corners of a pen outline being put down, in canvas pixels.
    var penPoints: [CGPoint] = []
    /// The Mask panel's shapes; they never change.
    let maskShapeList = maskShapes()
    /// What hearing speech is doing now, for its banner; nil when nothing is.
    var speech: SpeechWork?
    /// The speech model is not on the phone: ask before its download.
    var askSpeechModel = false
    /// The clip that waits for the speech model's download.
    var speechClip: String?
    /// Hears the speech work under way, and keeps its Stop.
    var speechListener: SpeechListener?
    /// What Text to speech is doing now, for its panel and banner.
    var voiceWork: VoiceWork?
    /// Hears the Text to speech job under way, and keeps its Stop.
    var voiceListener: VoiceListener?
    /// The voice model is not on the phone: what to ask, and the job that
    /// waits for the answer.
    var voiceAsk: VoiceAsk?
    /// The voice picked last, by id; empty is the first voice.
    var voicePicked = ""
    /// The speed picked last; 1 is the voice's own pace.
    var voiceSpeed: Double = 1
    /// The Text to speech panels on screen: one, or two for a moment while
    /// one takes the place of another.
    var voicePanels = 0
    /// Plays a voice's sample.
    var voicePlayer: AVAudioPlayer?
    /// A clip being measured for Stabilize: its id and how far it is.
    var steadying: (clip: String, fraction: Double)?
    /// Hears the Stabilize job under way, and keeps its Stop.
    var steadyListener: JobListener?
    /// The AI tool or model download under way, for its banner and panel.
    var ai: AIWork?
    /// Hears the AI work under way, and keeps its Stop.
    var aiListener: AIListener?
    /// A model an AI tool waits for: ask before its download.
    var aiAsk: AIAsk?
    /// The AI tool that runs once the model asked about is in.
    var aiWaiting: (() -> Void)?
    /// The project is being asked what a voice sweep is due to make.
    var askingVoiceSweep = false
    /// The last AI tool to end: its name, how long it took, and whether it
    /// landed.
    var aiTook: (tool: String, took: Duration, landed: Bool)?
    /// What Remove BG, AI remove and Tracking pick on the preview.
    let picks = PicksState()
    /// Filter tile pictures by filter id, drawn by Rust once each.
    private(set) var posters: [String: CGImage] = [:]
    private(set) var designPosters: [String: CGImage] = [:]

    /// Points per microsecond on the timeline. Rust holds it inside what
    /// the cut allows.
    private(set) var pixelSize: Double = 60 / 1_000_000
    /// Ruler ticks and filmstrip tiles for the window around the playhead.
    private(set) var ticks: [Tick] = []
    private(set) var films: [String: [Tile]] = [:]
    /// Each clip's sound over the window read, by clip id.
    private(set) var waves: [String: Wave] = [:]
    /// Filmstrip pictures by tile key.
    private(set) var thumbs: [String: CGImage] = [:]
    /// While an edge is dragged: the clip's tiles as the trim would leave
    /// it, and where that edge lands, held by the media's length.
    private(set) var trimFilm: (id: String, edgeUs: Int64, tiles: [Tile])?
    /// The latest edge asked for, and whether a read is out.
    private var trimAsk: (id: String, startEdge: Bool, timeUs: Int64)?
    private var trimReading = false
    /// The clip the Slip page has open: a drag on it slides its media.
    var slipClip: String?
    /// While a slip is dragged: where it would leave the media, and the
    /// clip's tiles then. The latest move asked for, and whether a read is out.
    var slipLook: (id: String, look: SlipLook)?
    @ObservationIgnored var slipAsk: (id: String, movedUs: Int64)?
    @ObservationIgnored var slipReading = false

    struct Notice: Equatable {
        let id = UUID()
        let text: String
    }

    private static let log = Logger(subsystem: "cutlass", category: "editor")
    /// The faces text can be set in, as Rust found them.
    private(set) var fonts: [Font] = []
    /// The Rust editor once open, for work already off the main thread.
    /// Hidden while an export holds its thread.
    var editor: Editor? { exporting ? nil : opened?.editor }
    /// The road to Rust once open. Hidden while an export holds its thread,
    /// so nothing more is sent until it gives it back.
    private var rust: RustQueue? { exporting ? nil : opened }
    private var opened: RustQueue?
    /// The template's folder, until `openTemplate` opens it.
    @ObservationIgnored private var template: String?
    /// Whether an edit made now reaches the project: not once it is closed
    /// or while an export has it.
    var takesEdits: Bool { rust != nil }
    /// Values the panels show, by what was read, and when each was read.
    private(set) var readings: [String: Any] = [:]
    @ObservationIgnored private var readStamps: [String: ReadStamp] = [:]
    /// When each value was last asked for, by the count of asks.
    @ObservationIgnored private var readAsks: [String: Int] = [:]
    @ObservationIgnored private var asks = 0
    /// How many values are held before the unasked ones are let go.
    @ObservationIgnored private var readingsMost = EditorModel.readingsUsual
    private static let readingsUsual = 400
    /// The count of asks when the values passed `readingsMost`; what is not
    /// asked for after it is let go.
    @ObservationIgnored private var readingsMarked: Int?
    @ObservationIgnored private var readsOut: Set<String> = []
    @ObservationIgnored private var readsAgain: Set<String> = []
    /// A read of the selection is on the queue, and another is due.
    private var readingStage = false
    private var stageAgain: (now: Bool, draw: Bool)?
    private(set) var exporting = false
    /// Counts the asks of `keepTyped`; a field sends its words when it changes.
    private(set) var typedAsks = 0
    /// What waits for the export under way to give the project back.
    @ObservationIgnored private var afterExport: [() -> Void] = []
    private var drawing = false
    private var waiting: Int64?
    /// When the draw running was sent, and whether its stall was logged.
    private var drawSent: ContinuousClock.Instant?
    private var stallLogged = false
    /// A read of what follows the playhead is running, and another is due.
    private var readingPlayhead = false
    private var playheadAgain = false
    /// Counts full reads of the selection, so an older playhead read that
    /// lands after one is dropped.
    private var stageGeneration = 0
    /// The cover file shown, and when it was written.
    private var coverRead: (path: String, date: Date?)?
    /// The preview's box and the full screen's, in screen pixels: Rust
    /// draws pictures no larger than the one showing.
    private var inlineBox: (width: UInt32, height: UInt32) = (0, 0)
    private var fullBox: (width: UInt32, height: UInt32)?
    /// The box Rust was last told, so it is told only of a change.
    private var toldBox: (width: UInt32, height: UInt32) = (0, 0)
    /// The preview's layer and the full screen's, with their size in
    /// pixels. Rust shows on the full screen's while it is open.
    private var inlineView: PreviewView?
    private var fullView: PreviewView?
    /// The layer Rust shows on now, and the size it was told.
    private var toldView: PreviewView?
    /// In the background Rust shows on no layer: iOS refuses GPU work then.
    private(set) var isInBackground = false
    /// Sheets showing the still; while any is open each picture is also
    /// read back.
    private var stillHolds = 0
    private var playback: Task<Void, Never>?
    /// Hears the sound being taken away while the project plays.
    private var soundWatch: SoundWatch?
    /// The strip sliding on after a swipe.
    private var coasting: Task<Void, Never>?
    /// Time sliding under a clip or edge held near a side of the strip, and
    /// how fast, in points a second.
    private var edgeSliding: Task<Void, Never>?
    private var edgeSpeed: Double = 0
    /// The window the ticks and tiles cover, and the edit they were read for.
    private var stripWindow: (from: Int64, to: Int64, pixelSize: Double, edit: Int)?
    /// The times whose clips the strip draws: the window last read, which
    /// reaches a screen at least past each side of the one in sight.
    private(set) var clipWindow: ClosedRange<Int64>?
    /// The tiles of the window last read, and the zoom and cut `films` and
    /// `ticks` were laid out at.
    private var readFilm: [String: [Tile]] = [:]
    private var layoutOf: (size: Double, edit: Int)?
    /// Counts the project's changes, so a panel showing a clip rereads it.
    private(set) var edits = 0
    private var stripRetry: Task<Void, Never>?
    private var fetching: Set<String> = []

    /// The models still alive, by project folder.
    private static var alive: [String: Alive] = [:]

    private struct Alive {
        weak var model: EditorModel?
    }

    /// The model of the project folder at `project`: the one still alive
    /// for it, or a new one.
    ///
    /// Captions, an AI tool, Stabilize and a voice hold their model until
    /// they end, after Home has closed its screen. Opening the project
    /// again meanwhile shows that same model, with the job still running
    /// and its result landing in what is on screen. A second model would
    /// hold a second copy of the project, and whichever saved last would
    /// undo the other's work. A model whose project did not open is not
    /// used again.
    static func of(project: String) -> EditorModel {
        if let model = held(project: project) { return model }
        let model = EditorModel(project: project)
        alive = alive.filter { $0.value.model != nil }
        alive[project] = Alive(model: model)
        return model
    }

    /// The model still alive for the project folder at `project`, as a
    /// long job keeps one after its screen has closed. While there is one,
    /// Home changes nothing in that folder behind its back: the model
    /// would go on showing, and saving, what it read before.
    static func held(project: String) -> EditorModel? {
        guard let model = alive[project]?.model, model.isOpening || model.opened != nil else { return nil }
        return model
    }

    /// The project folder at `project` was deleted. A model a job still
    /// holds for it is never shown again, as the next new project is given
    /// the same folder, and its jobs are told to stop. Rust refuses what
    /// such a job saves.
    static func deleted(project: String) {
        guard let model = alive.removeValue(forKey: project)?.model else { return }
        model.speechListener?.stop()
        model.voiceListener?.stop()
        model.steadyListener?.stop()
        model.aiListener?.stop()
    }

    /// Open the project folder at `project`. Rust reads it off the main
    /// thread; the screen shows a spinner until it is open.
    /// With `asTemplate`, `project` is a template's folder, opened only to
    /// play it: Rust writes nothing there and refuses a save. That waits
    /// for `openTemplate`: SwiftUI makes a page, and this model with it,
    /// several times for one showing, and each would read the project.
    init(project: String, asTemplate: Bool = false) {
        hearMemoryWarnings()
        if asTemplate { template = project } else { open(project, asTemplate: false) }
    }

    /// Open the template this model was made for, the first time its page
    /// is on screen.
    func openTemplate() {
        guard let project = template else { return }
        template = nil
        open(project, asTemplate: true)
    }

    private func open(_ project: String, asTemplate: Bool) {
        let root = Places.root
        let bundle = Places.bundle
        if asTemplate { Built.template() }
        Task.detached(priority: .userInitiated) { [weak self] in
            let opened = Result {
                let editor = asTemplate
                    ? try Editor.lookAtTemplate(root: root, bundle: bundle, template: project)
                    : try Editor.open(root: root, bundle: bundle, project: project)
                try editor.setFontFolders(folders: Places.fontFolders)
                return (editor, (try? editor.fonts()) ?? [])
            }
            await MainActor.run {
                guard let self else { return }
                switch opened {
                case let .success((editor, fonts)):
                    self.opened = RustQueue(editor, project: project)
                    self.tellView()
                    self.fonts = fonts
                    self.reload()
                    self.findMissingFaces()
                case let .failure(error):
                    // Files are named from the project's own folder.
                    let reason = Self.words(error).replacing(project + "/", with: "")
                    self.say(reason)
                    self.failedOpen = reason
                }
                self.isOpening = false
            }
        }
    }

    var hasClips: Bool { lanes.contains { !$0.clips.isEmpty } }

    /// The clip a split cuts: the selection when it covers the playhead,
    /// else the main-lane clip under it.
    var splitTarget: Clip? {
        if let clip = selection, clip.covers(playheadUs) { return clip }
        return clipUnderPlayhead
    }

    /// The clip a delete removes: the selection wherever it is, else the
    /// main-lane clip under the playhead.
    var deleteTarget: Clip? { selection ?? clipUnderPlayhead }

    /// The selected clip as the project holds it now.
    var selection: Clip? {
        guard let id = selectedClip else { return nil }
        return lanes.lazy.flatMap(\.clips).first { $0.id == id }
    }

    var clipUnderPlayhead: Clip? {
        lanes.first(where: \.main)?.clips.first { $0.covers(playheadUs) }
    }

    // MARK: Playhead

    /// Move the playhead. Rust is told without waiting, after every call
    /// sent before.
    func seek(_ time: Int64) {
        playheadUs = min(max(time, 0), durationUs)
        let at = playheadUs
        rust?.post { try? $0.editor.seek(timeUs: at) }
        draw()
    }

    /// Let the strip slide on after a swipe let go at `velocity` points a
    /// second, finger right being back in time. Rust steps the slowing.
    func coast(from velocity: Double) {
        coasting?.cancel()
        coasting = nil
        var speed = flingStart(velocity: velocity)
        guard speed != 0 else {
            stopMoving()
            return
        }
        coasting = Task { [weak self] in
            let beat = Duration.microseconds(16_667)
            var last = ContinuousClock.now
            var next = last
            while speed != 0 {
                next = max(next + beat, ContinuousClock.now)
                try? await Task.sleep(until: next, clock: .continuous)
                guard let self, !Task.isCancelled else { return }
                let now = ContinuousClock.now
                let elapsed = (now - last).components
                last = now
                let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
                let step = flingStep(velocity: speed, elapsed: seconds)
                speed = step.velocity
                let target = playheadUs - Int64(step.distance / pixelSize)
                seek(target)
                if target <= 0 || target >= durationUs { break }
            }
            guard let self, !Task.isCancelled else { return }
            coasting = nil
            stopMoving()
        }
    }

    /// While a dragged clip or edge is held near a side of the strip, slide
    /// time under it at `speed` points a second, later in time when
    /// positive. 0 stops. A new speed takes over the running slide.
    func edgeSlide(_ speed: Double) {
        edgeSpeed = speed
        guard speed != 0 else {
            edgeSliding?.cancel()
            edgeSliding = nil
            return
        }
        guard edgeSliding == nil else { return }
        stopCoast()
        edgeSliding = Task { [weak self] in
            let beat = Duration.microseconds(16_667)
            var last = ContinuousClock.now
            var next = last
            while true {
                next = max(next + beat, ContinuousClock.now)
                try? await Task.sleep(until: next, clock: .continuous)
                guard let self, !Task.isCancelled else { return }
                let now = ContinuousClock.now
                let elapsed = (now - last).components
                last = now
                let seconds = Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18
                seek(playheadUs + Int64(edgeSpeed * seconds / pixelSize))
            }
        }
    }

    /// Stop a coast where it is, as a finger landing on the strip does.
    func stopCoast() {
        coasting?.cancel()
        coasting = nil
        stopMoving()
    }

    /// Whether Rust was told the timeline is sliding under a finger or a fling.
    private var moving = false

    /// The timeline starts sliding under a finger: until `stopMoving`, the
    /// preview shows a clip's last decoded picture instead of waiting for a
    /// far jump to decode, so the strip's ruler and filmstrips, read on the
    /// same Rust thread, keep up with a fast swipe.
    func startMoving() {
        guard !moving else { return }
        moving = true
        rust?.post { try? $0.editor.setMoving(moving: true) }
    }

    /// The slide ended: the preview waits for the exact picture again.
    func stopMoving() {
        guard moving else { return }
        moving = false
        rust?.post { try? $0.editor.setMoving(moving: false) }
        draw()
    }

    func togglePlay() {
        isPlaying ? pause() : play()
    }

    /// Play with sound. Rust moves the playhead with the heard audio; each
    /// screen frame asks it where the playhead is, off the main thread, and
    /// draws that picture.
    ///
    /// The audio session is made active again first, off the main thread:
    /// iOS lets it go when another app or a video preview takes the sound,
    /// and Rust starts its stopped output again on play. Play pauses when
    /// the sound is taken away: see `SoundWatch`.
    ///
    /// The screen stays on meanwhile. iOS does that for its own video
    /// player only, and a project watched with no touch would dim and lock.
    /// Not with `awake` off: play that starts over by itself has no end, and
    /// would keep a phone that was put down lit until its battery is empty.
    func play(awake: Bool = true) {
        guard let editor, durationUs > 0 else { return }
        stopCoast()
        isPlaying = true
        if awake { StayAwake.keep(job("play"), true) }
        soundWatch = SoundWatch { [weak self] in self?.pause() }
        playback = Task.detached(priority: .userInitiated) { [weak self] in
            try? AVAudioSession.sharedInstance().setActive(true)
            do {
                guard try await self?.startSound() == true else { return }
            } catch {
                await MainActor.run {
                    guard !Task.isCancelled else { return }
                    self?.show(error)
                    self?.stopped()
                }
                return
            }
            // Each step is aimed at a fixed beat, so the time a step takes
            // does not add to the wait before the next; a step that ran late
            // starts the next at once rather than bunching several up.
            let beat = Duration.microseconds(16_667)
            var last = ContinuousClock.now
            var next = last
            while !Task.isCancelled {
                next = max(next + beat, ContinuousClock.now)
                try? await Task.sleep(until: next, clock: .continuous)
                if Task.isCancelled { return }
                let now = ContinuousClock.now
                let elapsed = (now - last).components
                last = now
                let micros = elapsed.seconds * 1_000_000 + elapsed.attoseconds / 1_000_000_000_000
                let resize = await MainActor.run { self?.boxToTell() } ?? nil
                if let resize { try? editor.showPreviewAt(width: resize.width, height: resize.height) }
                guard let step = try? editor.presentStep(elapsedUs: micros) else {
                    await MainActor.run { if !Task.isCancelled { self?.stopped() } }
                    return
                }
                let aspect = step.shown.map { CGFloat($0.width) / CGFloat(max($0.height, 1)) }
                let going = await MainActor.run { () -> Bool in
                    // Paused while this step was made. Play may have been
                    // tapped again since, and is another task's by now.
                    guard let self, !Task.isCancelled else { return false }
                    self.playheadUs = step.timeUs
                    if let aspect, !self.drawing {
                        if self.canvasAspect != aspect { self.canvasAspect = aspect }
                        if self.placed.clip == self.selectedClip, self.stage != self.placed.stage {
                            self.stage = self.placed.stage
                        }
                    }
                    if !step.playing {
                        self.stopped()
                        self.draw()
                    }
                    return step.playing
                }
                if !going { return }
            }
        }
    }

    /// Start Rust playing, unless paused meanwhile. It waits its turn after
    /// the calls sent before, so a pause just tapped does not land on the
    /// play tapped after it, nor a play on the pause.
    private func startSound() async throws -> Bool {
        guard !Task.isCancelled else { return false }
        try await answer { try $0.play() }
        return !Task.isCancelled
    }

    /// The preview box not yet told to Rust, marked told.
    private func boxToTell() -> (width: UInt32, height: UInt32)? {
        let shown = fullBox ?? inlineBox
        guard shown != toldBox else { return nil }
        toldBox = shown
        return shown
    }

    func pause() {
        rust?.post { try? $0.editor.pause() }
        stopped()
        // Play does not wait for a late picture; paused, the frame does. In
        // the background it waits for the way back: iOS refuses GPU work.
        if !isInBackground { draw() }
    }

    private func stopped() {
        playback?.cancel()
        playback = nil
        soundWatch?.end()
        soundWatch = nil
        isPlaying = false
        StayAwake.keep(job("play"), false)
    }

    /// The name of a job of `kind` in `StayAwake` and `LongDownload`, of this
    /// project's own. A template's page can play over an editor that stops,
    /// and a job goes on after Home closed its project, so the same kind can
    /// run in two at once.
    func job(_ kind: String) -> String { "\(kind) \(ObjectIdentifier(self))" }

    // MARK: Export

    /// Stop playing and hand the editor to an export. Every other call
    /// waits until [`endExport`] gives it back.
    func beginExport() -> Editor? {
        guard let editor, durationUs > 0 else {
            say("Add a photo or video first")
            return nil
        }
        // The movie would lack them, and the project too: an edit that
        // lands while the export has it is not made.
        guard !isImporting else {
            say("Clips are still coming in")
            return nil
        }
        stopCoast()
        pause()
        exporting = true
        return editor
    }

    /// Wait for every call sent before the export took the project, so an
    /// edit sent just before, as words a field gave up when Export was
    /// tapped, is in the movie.
    func sentBeforeExport() async {
        guard let opened else { return }
        await withCheckedContinuation { done in
            opened.send({ _ in }, then: { _ in done.resume() })
        }
    }

    /// Have every field send the words typed in it that the project does
    /// not have yet: Export is tapped, and the movie is made from the
    /// project, not from the fields.
    func keepTyped() { typedAsks += 1 }

    func endExport() {
        exporting = false
        reload()
        let due = afterExport
        afterExport = []
        due.forEach { $0() }
    }

    /// Run `job`, which needs the project: now, or once the export that has
    /// it ends. A model can finish downloading during one.
    func onceFree(_ job: @escaping () -> Void) {
        if exporting { afterExport.append(job) } else { job() }
    }

    // MARK: Edits

    /// Bring in a file at the end of the main row. `libraryId` is the
    /// photo library's id for the item it was copied from, when it was.
    func importFile(at url: URL, libraryId: String? = nil) {
        let path = url.path(percentEncoded: false)
        edit {
            try $0.append(materialId: try Self.imported($0, path, libraryId))
        } then: { self.selectedClip = $0 }
    }

    /// Copy the file at `path` into the project, keeping the photo library
    /// id it came from, if any. Returns the material id.
    nonisolated static func imported(_ editor: Editor, _ path: String, _ libraryId: String?) throws -> String {
        if let libraryId {
            try editor.importFromLibrary(path: path, libraryId: libraryId)
        } else {
            try editor.import(path: path)
        }
    }

    /// The photo library ids of the items the project's clips play, for
    /// the media browser's "in project" marks.
    func libraryIdsInUse() -> Set<String> {
        Set(reading("libraryIdsInUse", or: []) { try $0.libraryIdsInUse() })
    }

    /// One more pick is coming in. Each is ended once, by `endImport`.
    func beginImport() { importsOut += 1 }
    func endImport() { importsOut = max(0, importsOut - 1) }

    /// Write a picked item to a file and hand it to `use`, as an import of
    /// its own: an iCloud item downloads first, and Export waits for it.
    /// The copy is dropped once Rust has read it.
    func bring(_ item: PickedMedia, use: @escaping (URL) -> Void) {
        beginImport()
        Task {
            do {
                let file = try await item.load()
                use(file)
                afterSent { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
            } catch {
                show(error)
            }
            afterSent { self.endImport() }
        }
    }

    /// Select the main clip under the playhead, for its tools.
    func editUnderPlayhead() {
        guard let clip = clipUnderPlayhead ?? lanes.first(where: \.main)?.clips.last else {
            say("Add a photo or video first")
            return
        }
        selectedClip = clip.id
    }

    func split() {
        guard let clip = splitTarget else {
            say("Move the playhead over a clip to split it")
            return
        }
        let (id, at) = (clip.id, playheadUs)
        edit { _ = try $0.split(clipId: id, atUs: at) }
    }

    // MARK: Effects

    /// The effects that ship in the app, in picker order.
    let effects: [EffectChoice] = effectChoices()

    /// Add `effect` at the playhead and select it.
    func addEffect(_ effect: String) {
        let at = playheadUs
        edit { try $0.addEffect(effectId: effect, atUs: at) } then: { self.selectedClip = $0 }
    }

    /// Run `effect` over the selected picture alone, for its span.
    func addClipEffect(_ effect: String) {
        guard let clip = selectedClip else { return }
        pause()
        edit { _ = try $0.addClipEffect(clipId: clip, effectId: effect) }
    }

    // MARK: Filters and adjust

    /// Pick `filter` (empty for none): on the selected picture or filter
    /// layer it takes the place of the one there; with nothing selected a
    /// filter layer goes at the playhead and is selected.
    func pickFilter(_ filter: String) {
        pause()
        if let clip = selectedClip {
            edit { try $0.setClipFilter(clipId: clip, filterId: filter) } then: { placed in
                // A filter layer swapped in place is a new clip: select it.
                if let placed, self.selectedClip == nil { self.selectedClip = placed }
            }
        } else if !filter.isEmpty {
            let at = playheadUs
            edit { try $0.addFilter(filterId: filter, atUs: at) } then: { self.selectedClip = $0 }
        }
    }

    /// How strong the kept filter is, 0 to 1.
    func setFilterStrength(_ value: Double) {
        guard let layer = clipFilter?.layerId else { return }
        edit { try $0.setStrength(clipId: layer, value: value) }
    }

    /// Put an adjustment layer at the playhead and select it.
    func addAdjustment() {
        pause()
        let at = playheadUs
        edit { try $0.addAdjustment(atUs: at) } then: { self.selectedClip = $0 }
    }

    func setAdjust(_ key: String, _ value: Double) {
        guard let clip = selectedClip else { return }
        edit { try $0.setAdjust(clipId: clip, key: key, value: value) }
    }

    /// The tile picture for `filter`, drawn off the main thread once.
    func poster(_ filter: String) -> CGImage? {
        if let image = posters[filter] { return image }
        if !drawingPosters.contains(filter) {
            drawingPosters.insert(filter)
            OffPool.run(on: OffPool.pictures, {
                filterPoster(filterId: filter, width: 120, height: 120)?.image
            }, then: { image in
                if let image { self.posters[filter] = image }
            })
        }
        return nil
    }

    private var drawingPosters: Set<String> = []

    /// The tile picture for the drawn background `name`, drawn off the main
    /// thread once.
    func designPoster(_ name: String) -> CGImage? {
        if let image = designPosters[name] { return image }
        if !drawingDesigns.contains(name) {
            drawingDesigns.insert(name)
            OffPool.run(on: OffPool.pictures, {
                backgroundDesignPoster(name: name, width: 156, height: 156)?.image
            }, then: { image in
                if let image { self.designPosters[name] = image }
            })
        }
        return nil
    }

    private var drawingDesigns: Set<String> = []

    // MARK: Text

    /// Type into the clip of `target` as the words change, or add a title
    /// at the playhead in `face` once the words are not blank, and select
    /// it. The whole typing is one undo step. `then` hears the clip, or nil
    /// while none exists.
    func typeText(
        into target: TypingTarget, _ content: String, face: String,
        then: @escaping (String?) -> Void
    ) {
        let at = playheadUs
        edit {
            let typed = try $0.typeText(clipId: target.clip, content: content, face: face, atUs: at)
            target.clip = typed
            return typed
        } then: { typed in
            if let typed { self.selectedClip = typed }
            then(typed)
        }
    }

    func setTextFont(_ clip: String, face: String) {
        edit { try $0.setTextFont(clipId: clip, face: face) }
    }

    /// Hand `then` the faces whose names have every word of `query`, as
    /// Rust matches them; all of them for no words.
    func fontsMatching(_ query: String, then: @escaping ([Font]) -> Void) {
        let all = fonts
        ask({ try $0.fontsMatching(query: query) }) { then((try? $0.get()) ?? all) }
    }

    /// What the text panel shows of title `clip`: its style, which of bold,
    /// italic and underline every letter in `letters` has (counting
    /// characters; nil without letters), and the axes its face varies
    /// along. nil when it is not a text clip.
    func readText(
        _ clip: String, letters: Range<Int>?,
        then: @escaping ((style: TextStyle, pattern: TextPattern?, axes: [FontAxis])?) -> Void
    ) {
        let range = letters.flatMap { letters -> (UInt32, UInt32)? in
            guard let start = UInt32(exactly: letters.lowerBound),
                  let end = UInt32(exactly: letters.upperBound)
            else { return nil }
            return (start, end)
        }
        ask({ editor -> (style: TextStyle, pattern: TextPattern?, axes: [FontAxis])? in
            guard let style = try editor.text(clipId: clip)?.style else { return nil }
            let pattern: TextPattern? = range.flatMap { range in
                (try? editor.textRangePattern(clipId: clip, start: range.0, end: range.1)) ?? nil
            }
            return (style, pattern, (try? editor.textFontAxes(clipId: clip)) ?? [])
        }) { then((try? $0.get()) ?? nil) }
    }

    /// Turn bold, italic or underline on or off for `letters` of `clip`; a
    /// part left nil stays as it is.
    func setTextPattern(
        _ clip: String, letters: Range<Int>,
        bold: Bool? = nil, italic: Bool? = nil, underline: Bool? = nil
    ) {
        guard let start = UInt32(exactly: letters.lowerBound),
              let end = UInt32(exactly: letters.upperBound)
        else { return }
        edit {
            try $0.setTextRangePattern(
                clipId: clip, start: start, end: end,
                bold: bold, italic: italic, underline: underline)
        }
    }

    /// Move the face of `clip` along the axis `tag`. Changes while `live`
    /// join one undo step and are saved when the last one, not live, arrives.
    func setTextFontAxis(_ clip: String, tag: String, value: Double, live: Bool) {
        edit(save: !live) {
            try $0.setTextFontAxis(clipId: clip, tag: tag, value: value, live: live)
        }
    }

    /// Change how `clip` looks. Changes while `live` join one undo step and
    /// are saved when the last one, not live, arrives.
    func styleText(_ clip: String, _ change: TextStyleChange, live: Bool) {
        edit(save: !live) { try $0.styleText(clipId: clip, change: change, live: live) }
    }

    /// Hand `then` what `clip` says, or nil when it is not a text clip.
    func text(of clip: String, then: @escaping (TextInfo?) -> Void) {
        ask({ try $0.text(clipId: clip) }) { then((try? $0.get()) ?? nil) }
    }

    /// Start Multi-select with the selected clip picked.
    func startPicking() {
        picked = selectedClip.map { [$0] } ?? []
        selectedClip = nil
    }

    /// Add `clip` to the picked clips, or drop it when it is there.
    func togglePicked(_ clip: String) {
        guard var list = picked else { return }
        if let at = list.firstIndex(of: clip) { list.remove(at: at) } else { list.append(clip) }
        picked = list
    }

    func deletePicked() {
        guard let list = picked, !list.isEmpty else { return say("Pick clips to delete") }
        edit { try $0.removeClips(clipIds: list) }
        picked = nil
    }

    /// Copy the picked clips after the last of them, and pick the copies.
    func duplicatePicked() {
        guard let list = picked, !list.isEmpty else { return say("Pick clips to duplicate") }
        edit { try $0.duplicateClips(clipIds: list) } then: { self.picked = $0 }
    }

    func deleteClip() {
        guard let clip = deleteTarget else {
            say("Select a clip to delete")
            return
        }
        let id = clip.id
        edit { try $0.remove(clipId: id) }
        selectedClip = nil
    }

    /// Drop `clip` on `row` near `startUs`, or, with `between`, in the gap
    /// above `row`, where it opens a row of its own when its kind may sit
    /// there. It may snap within `snapUs` and packs in on a magnetic row.
    /// `landed` hears when the rows are read back after it, refused or not.
    func moveClip(
        _ clip: String, row: Int, between: Bool, startUs: Int64, snapUs: Int64,
        landed: @escaping () -> Void = {}
    ) {
        let at = playheadUs
        edit {
            _ = try $0.moveClip(
                clipId: clip, row: UInt32(max(row, 0)), between: between,
                startUs: max(startUs, 0), snapUs: snapUs, playheadUs: at)
        } then: { _ in } read: { landed() }
    }

    /// Where `clip` would land if let go there, as `moveClip` reads it:
    /// `nil` when it would miss the rows or Rust refused.
    func moveLanding(
        _ clip: String, row: Int, between: Bool, startUs: Int64, snapUs: Int64,
        then: @escaping @MainActor (MoveLanding?) -> Void
    ) {
        let at = playheadUs
        ask({
            try $0.moveLanding(
                clipId: clip, row: UInt32(max(row, 0)), between: between,
                startUs: max(startUs, 0), snapUs: snapUs, playheadUs: at)
        }, then: { then((try? $0.get()) ?? nil) })
    }

    /// Snapping for a timeline drag starting now: of the whole clip when
    /// `edge` is nil, else of its start (`true`) or end edge. `got` hears it
    /// on the main actor; a refusal shows nothing, and the drag goes on
    /// without live snapping.
    func dragSnap(_ clip: String, edge: Bool?, snapUs: Int64, got: @escaping (DragSnap) -> Void) {
        ask({ try $0.dragSnap(clipId: clip, edge: edge, snapUs: snapUs) }) { result in
            if case let .success(snap) = result { got(snap) }
        }
    }

    /// Drag the start or end edge of `clip` to `timeUs`. `landed` hears
    /// when the rows are read back after it, refused or not.
    func trim(
        _ clip: String, startEdge: Bool, timeUs: Int64, snapUs: Int64,
        landed: @escaping () -> Void = {}
    ) {
        let at = playheadUs
        edit {
            _ = try $0.trim(
                clipId: clip, startEdge: startEdge, timeUs: timeUs, snapUs: snapUs,
                playheadUs: at)
        } then: { _ in } read: { landed() }
    }

    /// Set the clip's linear gain: 1 is unity and 0 is silence.
    func setVolume(_ clip: String, _ volume: Double) {
        edit { try $0.setVolume(clipId: clip, volume: volume) }
    }

    /// Give the canvas a ratio. The clips keep their place and fit the new frame.
    func setRatio(_ ratio: String) {
        edit { try $0.setRatio(ratio: ratio) }
    }

    /// Fill the canvas around the main clips.
    func setBackground(_ background: Background) {
        edit { try $0.setBackground(background: background) }
    }

    /// Play the clip at a constant speed. Its length follows.
    func setSpeed(_ clip: String, _ speed: Double) {
        edit { try $0.setSpeed(clipId: clip, speed: speed) }
    }

    // MARK: Clip tools

    /// Put a copy of the selected clip right after it, and select the copy.
    func duplicate() {
        guard let clip = selectedClip else { return say("Select a clip to duplicate") }
        edit { try $0.duplicate(clipId: clip) } then: { self.selectedClip = $0 }
    }

    func toggleMirror() {
        guard let clip = selectedClip else { return }
        edit { try $0.toggleMirror(clipId: clip) }
    }

    func turn() {
        guard let clip = selectedClip else { return }
        edit { try $0.turn(clipId: clip) }
    }

    func toggleReverse() {
        guard let clip = selectedClip else { return }
        pause()
        let backward = !(clipState?.reversed ?? false)
        edit { try $0.toggleReverse(clipId: clip) }
        say(backward ? "The clip plays backward" : "The clip plays forward")
    }

    /// Hold the frame under the playhead as a still there, and select it.
    func freeze() {
        guard let clip = selectedClip else { return }
        pause()
        let at = playheadUs
        edit { try $0.freeze(clipId: clip, atUs: at) } then: { self.selectedClip = $0 }
    }

    /// Put the video's sound on its own clip, or give it back when it was
    /// already taken out.
    func extractOrRecoverAudio() {
        guard let clip = selectedClip else { return }
        if clipState?.extracted == true {
            edit { try $0.recoverAudio(clipId: clip) }
            say("The clip has its sound again")
        } else {
            edit { try $0.extractAudio(clipId: clip) }
        }
    }

    /// Mark a beat at the playhead on the selected sound, or take it off.
    func toggleBeat() {
        guard let clip = selectedClip else { return }
        pause()
        let at = playheadUs
        edit { try $0.toggleBeat(clipId: clip, atUs: at) }
    }

    /// Move the selected picture from its row onto main.
    func toMain() {
        guard let clip = selectedClip else { return }
        edit { try $0.toMain(clipId: clip) }
    }

    /// Crop the selected video to its middle at `ratio`; empty shows it all.
    func setCrop(_ ratio: String) {
        guard let clip = selectedClip else { return }
        edit { try $0.setCrop(clipId: clip, ratio: ratio) }
    }

    func setOpacity(_ opacity: Double) {
        guard let clip = selectedClip else { return }
        edit { try $0.setOpacity(clipId: clip, opacity: opacity) }
    }

    func setFade(inUs: Int64, outUs: Int64) {
        guard let clip = selectedClip else { return }
        edit { try $0.setFade(clipId: clip, fadeInUs: inUs, fadeOutUs: outUs) }
    }

    /// Turn linkage on or off, saying what it means.
    func toggleLinkage() {
        let on = !linkage
        edit { try $0.setLinkageEnabled(on: on) }
        say(on
            ? "Text, stickers and effects move with the main clip under them"
            : "Text, stickers and effects no longer move or delete with main clips")
    }

    /// Mute or unmute every clip on a row.
    func setMuted(_ lane: Lane, _ muted: Bool) {
        edit { try $0.setRowMuted(rowId: lane.id, muted: muted) }
    }

    /// Bring in a picked photo or video as an overlay at the playhead.
    func addOverlay(at url: URL, libraryId: String? = nil) {
        let at = playheadUs
        let path = url.path(percentEncoded: false)
        edit {
            try $0.addOverlay(materialId: try Self.imported($0, path, libraryId), atUs: at)
        } then: { self.selectedClip = $0 }
    }

    /// Bring in a sound file from Files at the end of the sound row.
    func importSound(at url: URL) {
        let access = FileAccess(url)
        let path = url.path(percentEncoded: false)
        // The file stays open to the app until Rust has copied it.
        edit {
            try $0.append(materialId: try $0.import(path: path))
        } then: {
            self.selectedClip = $0
        } read: {
            access.end()
        }
    }

    /// Bring in the sound of a picked video at the end of the sound row.
    func extractSound(at url: URL) {
        let path = url.path(percentEncoded: false)
        edit {
            try $0.append(materialId: try $0.importSoundOf(path: path))
        } then: { self.selectedClip = $0 }
    }

    /// Play the picked file in `clip` in place of its media.
    func replace(_ clip: String, with url: URL, libraryId: String? = nil) {
        let access = FileAccess(url)
        let path = url.path(percentEncoded: false)
        // The file stays open to the app until Rust has read it.
        edit {
            if let libraryId {
                try $0.replaceFileFromLibrary(clipId: clip, path: path, libraryId: libraryId)
            } else {
                try $0.replaceFile(clipId: clip, path: path)
            }
        } read: {
            access.end()
        }
    }

    /// Bring in an SRT or LRC file from Files as captions.
    func importCaptions(at url: URL) {
        let access = FileAccess(url)
        let path = url.path(percentEncoded: false)
        // The file stays open to the app until Rust has read it.
        edit {
            try $0.importSubtitleFile(path: path)
        } read: {
            access.end()
        }
    }

    // MARK: Stickers and drawing

    let stickerList = stickerChoices()
    let shapeList = shapeChoices()

    /// Put a sticker at the playhead and select it.
    func addSticker(_ id: String) {
        let at = playheadUs
        edit { try $0.addSticker(stickerId: id, atUs: at) } then: { self.selectedClip = $0 }
    }

    /// Hand `then` your own stickers, kept for every project.
    func ownStickers(then: @escaping ([OwnStickerChoice]) -> Void) {
        ask({ $0.ownStickers() }) { then((try? $0.get()) ?? []) }
    }

    /// Keep the picked files as your own stickers; one that does not read
    /// says why. `then` hears your stickers once they are kept.
    func importOwnStickers(_ urls: [URL], then: @escaping ([OwnStickerChoice]) -> Void) {
        let accesses = urls.map(FileAccess.init)
        let paths = urls.map { $0.path(percentEncoded: false) }
        ask({ editor in
            paths.map { path in Result { _ = try editor.importOwnSticker(path: path) } }
        }) { [weak self] kept in
            guard let self else { return }
            var added = 0
            for result in (try? kept.get()) ?? [] {
                switch result {
                case .success: added += 1
                case let .failure(error): show(error)
                }
            }
            if added > 0 { say(added == 1 ? "Added 1 sticker to Yours" : "Added \(added) stickers to Yours") }
            ownStickers(then: then)
        }
        // With no project to ask, the answer above never comes.
        afterSent { for access in accesses { access.end() } }
    }

    /// Forget one of your own stickers; `then` hears the ones left.
    func removeOwnSticker(_ fileName: String, then: @escaping ([OwnStickerChoice]) -> Void) {
        tell { try $0.removeOwnSticker(fileName: fileName) }
        ownStickers(then: then)
    }

    /// Put one of your own stickers at the playhead and select it.
    func addOwnSticker(_ fileName: String) {
        let at = playheadUs
        edit { try $0.addOwnSticker(fileName: fileName, atUs: at) } then: { self.selectedClip = $0 }
    }

    /// The tile of one of your own stickers: a picture's first frame as
    /// the system reads it, a Lottie one's pose drawn by Rust.
    func ownStickerPoster(_ sticker: OwnStickerChoice) -> CGImage? {
        let key = "own-sticker:" + sticker.path
        if let image = posters[key] { return image }
        guard let editor, !drawingPosters.contains(key) else { return nil }
        drawingPosters.insert(key)
        OffPool.run(on: OffPool.pictures, { () -> CGImage? in
            if sticker.lottie {
                return editor.ownStickerPoster(fileName: sticker.fileName, side: 128)?.image
            }
            let url = URL(fileURLWithPath: sticker.path) as CFURL
            // The whole picture is decoded for its tile. Rust refuses one
            // too large to draw, but an earlier version may have kept one.
            guard let source = CGImageSourceCreateWithURL(url, nil),
                  let known = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let width = known[kCGImagePropertyPixelWidth] as? Double,
                  let height = known[kCGImagePropertyPixelHeight] as? Double,
                  width * height <= 8192 * 8192
            else { return nil }
            return CGImageSourceCreateThumbnailAtIndex(source, 0, [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: 128,
            ] as CFDictionary)
        }, then: { image in
            if let image { self.posters[key] = image }
        })
        return nil
    }

    /// Put a shape at the playhead and select it.
    func addShape(_ id: String) {
        let at = playheadUs
        edit { try $0.addShape(shapeId: id, atUs: at) } then: { self.selectedClip = $0 }
    }

    /// The pen's color, `#RRGGBB`, and weight in canvas pixels.
    var penColor = "#FFFFFF"
    var penWidth = shapeStyleRanges().penStart

    /// Put a finger's stroke, in canvas pixels, at the playhead, in the
    /// pen's color and weight.
    func drawStroke(_ points: [CGPoint]) {
        let at = playheadUs
        let trace = points.map { CanvasPoint(x: $0.x, y: $0.y) }
        let (color, width) = (penColor, penWidth)
        edit { _ = try $0.drawStroke(trace: trace, atUs: at, color: color, width: width) }
    }

    /// Hand `then` how `clip` looks, or nil when it is not a shape.
    func readShapeStyle(_ clip: String, then: @escaping (ShapeStyle?) -> Void) {
        ask({ try $0.shapeStyle(clipId: clip) }) { then((try? $0.get()) ?? nil) }
    }

    /// Change how shape `clip` looks. Changes while `live` join one undo
    /// step and are saved when the last one, not live, arrives.
    func styleShape(_ clip: String, _ change: ShapeStyleChange, live: Bool) {
        edit(save: !live) { try $0.styleShape(clipId: clip, change: change, live: live) }
    }

    /// A sticker's shelf tile, drawn once off the main thread.
    func stickerPoster(_ id: String) -> CGImage? {
        let key = "sticker:" + id
        if let image = posters[key] { return image }
        if !drawingPosters.contains(key) {
            drawingPosters.insert(key)
            OffPool.run(on: OffPool.pictures, {
                cutlassStickerPoster(id)
            }, then: { image in
                if let image { self.posters[key] = image }
            })
        }
        return nil
    }

    /// A tile of the text panel's Effects or Bubble page, drawn once off
    /// the main thread by Rust: a short text in its look.
    func textTile(_ catalog: TextCatalog, _ id: String) -> CGImage? {
        let key = "text:\(catalog):" + id
        if let image = posters[key] { return image }
        guard let editor, !drawingPosters.contains(key) else { return nil }
        drawingPosters.insert(key)
        OffPool.run(on: OffPool.pictures, {
            (try? editor.textCatalogTile(catalog: catalog, id: id))?.image
        }, then: { image in
            if let image { self.posters[key] = image }
        })
        return nil
    }

    // MARK: Transitions

    let transitionList = transitionChoices()
    let transitionTabs = transitionCategories()

    /// The cut the transition panel edits.
    var cut: Cut? { cuts.first { $0.outgoingId == selectedCut } }

    /// Put transition `id` on the selected cut, or take it off for nil.
    func setTransition(_ id: String?) {
        guard let outgoing = selectedCut else { return }
        pause()
        edit {
            if let id {
                try $0.setTransition(outgoingId: outgoing, transitionId: id)
            } else {
                try $0.removeTransition(outgoingId: outgoing)
            }
        } then: {
            // Play the cut so the transition shows.
            if let cut = self.cut { self.seek(max(cut.atUs - cut.durationUs, 0)) }
        }
    }

    func setTransitionLength(_ us: Int64) {
        guard let outgoing = selectedCut else { return }
        edit { try $0.setTransitionLength(outgoingId: outgoing, durationUs: us) }
    }

    /// Put the selected cut's transition on every cut of the main row.
    func transitionEverywhere() {
        guard let outgoing = selectedCut else { return }
        edit { try $0.transitionEverywhere(outgoingId: outgoing) }
        say("Applied to every cut")
    }

    // MARK: Stage

    /// The canvas size in pixels, from the chosen ratio.
    var canvasSize: CGSize? {
        guard let ratio = ratios.first(where: \.chosen), ratio.width > 0, ratio.height > 0 else {
            return nil
        }
        return CGSize(width: Double(ratio.width), height: Double(ratio.height))
    }

    /// Select the topmost picture under the canvas point, or clear the
    /// selection when there is none.
    func pick(at point: CGPoint) {
        let at = playheadUs
        ask({ try $0.stagePick(atUs: at, x: point.x, y: point.y) }) { [weak self] picked in
            self?.selectedClip = (try? picked.get()) ?? nil
        }
    }

    /// Start moving `clip` on the preview, selecting it. Rust is asked
    /// without waiting, so this answers false only with no project open;
    /// `refused` hears when Rust would not take it, and the drags sent
    /// meanwhile are dropped.
    func beginStage(_ clip: String, refused: @escaping () -> Void) -> Bool {
        guard let rust else { return false }
        pause()
        let at = playheadUs
        rust.send({ rust in
            rust.stageHeld = false
            try rust.editor.stageBegin(clipId: clip, atUs: at)
            rust.stageHeld = true
        }, then: { [weak self] began in
            switch began {
            case .success: self?.selectedClip = clip
            case .failure: refused()
            }
        })
        return true
    }

    /// Select the topmost picture under the canvas point and start moving
    /// it, as `beginStage` does; `refused` hears when there is none there
    /// or Rust would not take it.
    func beginStage(at point: CGPoint, refused: @escaping () -> Void) -> Bool {
        guard let rust else { return false }
        pause()
        let at = playheadUs
        rust.send({ rust -> (picked: String?, held: Bool) in
            rust.stageHeld = false
            let editor = rust.editor
            guard let clip = try editor.stagePick(atUs: at, x: point.x, y: point.y) else {
                return (nil, false)
            }
            guard try editor.stage(clipId: clip, atUs: at) != nil else { return (clip, false) }
            try editor.stageBegin(clipId: clip, atUs: at)
            rust.stageHeld = true
            return (clip, true)
        }, then: { [weak self] began in
            let (picked, held) = (try? began.get()) ?? (nil, false)
            self?.selectedClip = picked
            if !held { refused() }
        })
        return true
    }

    /// Place the clip being moved. Rust snaps it and keeps one undo step.
    /// The move is sent without waiting; its box is read after it and shows
    /// with the picture drawn after it.
    func moveStage(shift: CGSize, pinch: Double, turn: Double) {
        nextMove = (shift, pinch, turn)
        if !moveSent { sendMove() }
    }

    /// The newest place not yet sent, from where the gesture began, and
    /// whether one is on the queue. One place is on the queue at a time
    /// and only the newest waits: each waits behind a frame drawn, so
    /// sending every finger move backed the queue up and the clip trailed
    /// the finger. Skipping one loses nothing.
    private var nextMove: (shift: CGSize, pinch: Double, turn: Double)?
    private var moveSent = false

    private func sendMove() {
        guard let rust, let move = nextMove else { return }
        nextMove = nil
        moveSent = true
        rust.send({ rust in
            guard rust.stageHeld else { return }
            try rust.editor.stageDrag(
                shiftX: move.shift.width, shiftY: move.shift.height, pinch: move.pinch, turn: move.turn)
        }, then: { [weak self] moved in
            guard let self else { return }
            moveSent = false
            if case let .failure(error) = moved {
                show(error)
            } else {
                refreshAtPlayhead()
                draw()
            }
            sendMove()
        })
    }

    /// End the preview gesture and save, after the last place.
    func endStage() {
        guard let rust else { return }
        sendMove()
        edit { _ in
            guard rust.stageHeld else { return }
            rust.stageHeld = false
            try rust.editor.stageEnd()
        }
    }

    /// What about the selected clip follows the playhead, as one read.
    nonisolated private struct AtPlayhead {
        var stage: Stage?
        var keys: Keyframes?
        var state: ClipState?
        var masks: [ClipMask] = []
        var handles: MaskHandles?
    }

    /// Read `clip` at `at`, with the handles of mask `index`.
    nonisolated private static func readAtPlayhead(
        _ editor: Editor, _ clip: String, _ at: Int64, _ index: UInt32
    ) -> AtPlayhead {
        var read = AtPlayhead()
        read.stage = (try? editor.stage(clipId: clip, atUs: at)) ?? nil
        read.keys = (try? editor.keyframes(clipId: clip, atUs: at)) ?? nil
        read.state = (try? editor.clipState(clipId: clip, atUs: at)) ?? nil
        read.masks = (try? editor.masks(clipId: clip, color: false, atUs: at)) ?? []
        if !read.masks.isEmpty {
            read.handles = (try? editor.maskHandles(
                clipId: clip, color: false, index: min(index, UInt32(read.masks.count - 1)), atUs: at)) ?? nil
        }
        return read
    }

    /// Show what was read about `clip` at the playhead, setting only what
    /// changed: each set redraws what reads it.
    private func showAtPlayhead(_ read: AtPlayhead, of clip: String) {
        placed = (clip, read.stage)
        if keys != read.keys { keys = read.keys }
        if clipState != read.state { clipState = read.state }
        if masks != read.masks { masks = read.masks }
        if maskIndex >= masks.count { maskIndex = max(masks.count - 1, 0) }
        if maskHandles != read.handles { maskHandles = read.handles }
    }

    /// Read again, off the main thread, what about the selected clip
    /// follows the playhead: its box, keyframes, state and masks. Play and
    /// a scrub move the playhead each screen frame; while one read runs,
    /// only the newest playhead waits, and a read begun before an edit is
    /// dropped. The box still waits for the next picture.
    private func refreshAtPlayhead() {
        guard let rust else { return }
        if readingPlayhead {
            playheadAgain = true
            return
        }
        guard let clip = selectedClip else { return }
        readingPlayhead = true
        let at = playheadUs
        let index = UInt32(max(maskIndex, 0))
        let generation = stageGeneration
        rust.send({ Self.readAtPlayhead($0.editor, clip, at, index) }, then: { [weak self] read in
            guard let self else { return }
            readingPlayhead = false
            if generation == stageGeneration, clip == selectedClip, case let .success(read) = read {
                showAtPlayhead(read, of: clip)
            }
            if playheadAgain {
                playheadAgain = false
                refreshAtPlayhead()
            }
        })
    }

    /// Everything about the selected clip a screen shows, as one read.
    private struct SelectionRead {
        var atPlayhead: AtPlayhead
        var bar: ToolBar?
        var linked = false
        var animations: ClipAnimations?
        var filter: ClipFilter?
        var sliders: [AdjustSlider]?
        var shape: ShapeStyle?
        var text: TextInfo?
    }

    /// Read the selection again off the main thread. `now` shows its box
    /// as soon as it lands, for a new selection; otherwise the box waits
    /// for the next picture, and `thenDraw` draws that picture once the
    /// box is read, so the box never runs behind it. While one read runs,
    /// only the newest waits.
    private func refreshStage(now: Bool = false, thenDraw: Bool = false) {
        stageGeneration += 1
        guard let clip = selectedClip else {
            if thenDraw { draw() }
            placed = (nil, nil)
            stage = nil
            keys = nil
            animations = nil
            clipState = nil
            clipFilter = nil
            adjustSliders = nil
            masks = []
            maskHandles = nil
            selectionBar = nil
            selectionLinked = false
            selectionShape = nil
            selectionText = nil
            selectionRead = nil
            return
        }
        // Another clip's box is not shown on this one while it is read.
        if now, placed.clip != clip { stage = nil }
        if readingStage {
            let again = stageAgain ?? (now: false, draw: false)
            stageAgain = (again.now || now, again.draw || thenDraw)
            return
        }
        guard let rust else {
            if thenDraw { draw() }
            return
        }
        readingStage = true
        let at = playheadUs
        let index = UInt32(max(maskIndex, 0))
        let generation = stageGeneration
        rust.send({ rust in
            let editor = rust.editor
            return SelectionRead(
                atPlayhead: Self.readAtPlayhead(editor, clip, at, index),
                bar: (try? editor.clipBar(clipId: clip)) ?? nil,
                linked: (try? editor.clipLinked(clipId: clip)) ?? false,
                animations: (try? editor.animations(clipId: clip)) ?? nil,
                filter: (try? editor.clipFilter(clipId: clip)) ?? nil,
                sliders: (try? editor.adjustSliders(clipId: clip)) ?? nil,
                shape: (try? editor.shapeStyle(clipId: clip)) ?? nil,
                text: (try? editor.text(clipId: clip)) ?? nil)
        }, then: { [weak self] read in
            guard let self else { return }
            readingStage = false
            if let again = stageAgain {
                stageAgain = nil
                refreshStage(now: again.now || now, thenDraw: again.draw || thenDraw)
                return
            }
            defer { if thenDraw { draw() } }
            guard generation == stageGeneration, clip == selectedClip, case let .success(read) = read
            else { return }
            showAtPlayhead(read.atPlayhead, of: clip)
            if now { stage = read.atPlayhead.stage }
            if animations != read.animations { animations = read.animations }
            if clipFilter != read.filter { clipFilter = read.filter }
            if adjustSliders != read.sliders { adjustSliders = read.sliders }
            if selectionBar != read.bar { selectionBar = read.bar }
            if selectionLinked != read.linked { selectionLinked = read.linked }
            if selectionShape != read.shape { selectionShape = read.shape }
            if selectionText != read.text { selectionText = read.text }
            selectionRead = clip
        })
    }

    // MARK: Masks

    /// The mask in hand, kept inside the list.
    var maskInHand: ClipMask? {
        masks.indices.contains(maskIndex) ? masks[maskIndex] : nil
    }

    /// Read the handles of the mask in hand again, off the main thread.
    /// The masks themselves may still be on their way after an edit, so
    /// the index is kept inside them when they land, not here.
    private func refreshMaskHandles() {
        guard let clip = selectedClip else {
            maskHandles = nil
            return
        }
        let at = playheadUs
        let index = UInt32(max(maskIndex, 0))
        ask({ try $0.maskHandles(clipId: clip, color: false, index: index, atUs: at) }) { [weak self] read in
            guard let self, clip == selectedClip, index == UInt32(max(maskIndex, 0)) else { return }
            let handles = (try? read.get()) ?? nil
            if maskHandles != handles { maskHandles = handles }
        }
    }

    /// Put a new mask of `shape` at the end of the list and take it in hand.
    func addMask(_ shape: String) {
        guard let clip = selectedClip else { return }
        pause()
        let at = playheadUs
        edit { try $0.addMask(clipId: clip, color: false, shape: shape, atUs: at) } then: {
            self.maskIndex = Int($0)
        }
    }

    /// Make the mask in hand `mask`. Changes while `live` join one undo
    /// step and are saved when the last one, not live, arrives.
    func editMask(_ mask: ClipMask, live: Bool) {
        guard let clip = selectedClip else { return }
        let index = UInt32(maskIndex)
        let at = playheadUs
        edit(save: !live) {
            try $0.editMask(clipId: clip, color: false, index: index, atUs: at, mask: mask, live: live)
        }
    }

    func removeMask() {
        guard let clip = selectedClip, maskInHand != nil else { return }
        let index = UInt32(maskIndex)
        edit { try $0.removeMask(clipId: clip, color: false, index: index) }
    }

    /// Move the mask in hand one place up the list (earlier), or down.
    func moveMask(up: Bool) {
        guard let clip = selectedClip else { return }
        let to = up ? maskIndex - 1 : maskIndex + 1
        guard maskInHand != nil, masks.indices.contains(to) else { return }
        let from = UInt32(maskIndex)
        edit { try $0.moveMask(clipId: clip, color: false, from: from, to: UInt32(to)) }
        maskIndex = to
    }

    func setMaskText(_ text: String) {
        guard let clip = selectedClip else { return }
        let index = UInt32(maskIndex)
        edit { try $0.setMaskText(clipId: clip, color: false, index: index, text: text) }
    }

    /// Paint, or rub out, a stroke `size` canvas pixels wide through
    /// canvas points on the brush mask in hand.
    func paintMask(_ points: [CGPoint], size: Double, erase: Bool) {
        guard let clip = selectedClip else { return }
        let index = UInt32(maskIndex)
        let at = playheadUs
        let trace = points.flatMap { [Double($0.x), Double($0.y)] }
        edit {
            try $0.paintMask(
                clipId: clip, color: false, index: index, atUs: at, trace: trace, size: size, erase: erase)
        }
    }

    /// Make the pen mask in hand the outline through canvas points.
    func drawMaskOutline(_ points: [CGPoint]) {
        guard let clip = selectedClip else { return }
        let index = UInt32(maskIndex)
        let at = playheadUs
        let corners = points.flatMap { [Double($0.x), Double($0.y)] }
        edit { try $0.drawMaskOutline(clipId: clip, color: false, index: index, atUs: at, corners: corners) }
    }

    /// Take hold of a handle of the mask in hand at a canvas point. Rust
    /// is asked without waiting, so this answers false only when there is
    /// no mask in hand; `refused` hears when no handle is there, and the
    /// drags sent meanwhile are dropped.
    func beginMaskDrag(at point: CGPoint, refused: @escaping () -> Void) -> Bool {
        guard let rust, let clip = selectedClip, maskInHand != nil else { return false }
        pause()
        let index = UInt32(maskIndex)
        let at = playheadUs
        rust.send({ rust in
            rust.maskHeld = try rust.editor.maskBegin(
                clipId: clip, color: false, index: index, atUs: at, x: point.x, y: point.y)
            return rust.maskHeld
        }, then: { held in
            if (try? held.get()) != true { refused() }
        })
        return true
    }

    /// Move the handle held to a canvas point. Rust keeps one undo step.
    func dragMask(to point: CGPoint) {
        guard let rust else { return }
        rust.send({ rust in
            guard rust.maskHeld else { return }
            _ = try rust.editor.maskDrag(x: point.x, y: point.y)
        }, then: { [weak self] dragged in
            guard let self else { return }
            if case let .failure(error) = dragged {
                show(error)
                return
            }
            refreshStage(thenDraw: true)
        })
    }

    /// End the mask drag and save.
    func endMaskDrag() {
        guard let rust else { return }
        edit { _ in
            guard rust.maskHeld else { return }
            rust.maskHeld = false
            try rust.editor.maskEnd()
        }
    }

    /// The keyframe button: remove the keyframe under the playhead, else key
    /// the selected clip there.
    func toggleKeyframe() {
        guard let clip = selectedClip else { return }
        pause()
        let at = playheadUs
        edit { try $0.toggleKeyframe(clipId: clip, atUs: at) }
    }

    /// Ease the span the playhead is in along the named curve; an empty
    /// name makes it straight.
    func easeKeyframes(_ graph: String) {
        guard let clip = selectedClip else { return }
        pause()
        let at = playheadUs
        edit { try $0.easeKeyframes(clipId: clip, atUs: at, graph: graph) }
    }

    /// Give the selected clip the in (`enter`) or out animation `id`, or
    /// clear that side with an empty id, as one undo step.
    func setAnimation(side: AnimationSide, id: String, durationUs: Int64) {
        guard let clip = selectedClip else { return }
        pause()
        edit { try $0.setAnimationOn(clipId: clip, side: side, id: id, durationUs: durationUs) }
    }

    /// Put a main clip at `place` in the main row's order.
    func reorder(_ clip: String, place: Int, read: @escaping () -> Void = {}) {
        edit({ try $0.reorder(clipId: clip, place: UInt32(max(place, 0))) }, read: read)
    }

    func undo() { edit { try $0.undo() } }
    func redo() { edit { try $0.redo() } }

    func clearNotice() { notice = nil }

    func say(_ text: String) {
        Self.log.notice("\(text, privacy: .public)")
        notice = Notice(text: text)
        Spoken.say(text)
    }

    func show(_ error: Error) {
        say(Self.words(error))
    }

    private static func words(_ error: Error) -> String {
        if case let EditorError.Failed(message) = error { message } else { error.localizedDescription }
    }

    /// Run one edit, save the project, and redraw, off the main thread. A
    /// refusal shows its reason and leaves the project as it was. `then`
    /// gets what the edit answered once the project is read again; `read`
    /// hears that the project was read again, refused or not. With no
    /// project to change, a notice says why, and only `read` is told.
    func edit<T>(
        save: Bool = true,
        _ change: @escaping @Sendable (Editor) throws -> T,
        then: @escaping (T) -> Void = { _ in },
        read: @escaping () -> Void = {}
    ) {
        guard let rust else {
            say(exporting ? "The project is being exported" : failedOpen ?? "The project is still opening")
            return read()
        }
        rust.send({ rust in
            let editor = rust.editor
            let done = Result { () throws -> T in
                let answer = try change(editor)
                if save { try editor.save() }
                return answer
            }
            return (done, Result { try editor.snapshot() })
        }, then: { [weak self] sent in
            defer { read() }
            guard let self, case let .success((done, snapshot)) = sent else { return }
            if case let .failure(error) = done { show(error) }
            apply(snapshot)
            if case let .success(answer) = done { then(answer) }
        })
    }

    /// Ask Rust off the main thread. `then` gets the answer on the main
    /// actor, after the answers to every call sent before.
    func ask<T>(
        _ read: @escaping @Sendable (Editor) throws -> T,
        then: @escaping @MainActor (Result<T, Error>) -> Void
    ) {
        rust?.send({ try read($0.editor) }, then: then)
    }

    /// Ask Rust off the main thread and wait for the answer, after the
    /// answers to every call sent before.
    func answer<T>(_ read: @escaping @Sendable (Editor) throws -> T) async throws -> T {
        guard let rust else { throw ImportFailure("The project is busy") }
        return try await withCheckedThrowingContinuation { done in
            rust.send({ try read($0.editor) }, then: { done.resume(with: $0) })
        }
    }

    /// Run `work` on the main actor once every call sent before it is done,
    /// as dropping a picked file Rust is reading.
    func afterSent(_ work: @escaping () -> Void) {
        guard let rust else { return work() }
        rust.send({ _ in }, then: { _ in work() })
    }

    /// Tell Rust something whose answer nothing needs; a refusal shows.
    func tell(_ work: @escaping @Sendable (Editor) throws -> Void) {
        ask(work) { [weak self] result in
            if case let .failure(error) = result { self?.show(error) }
        }
    }

    /// A value a panel shows, for its body: the last one read for `key`,
    /// else `fallback`. When the project changed since, or the playhead or
    /// `also` moved, it is read again off the main thread, and its answer
    /// redraws what showed it.
    func reading<T: Equatable>(
        _ key: String,
        atPlayhead: Bool = false,
        also: AnyHashable? = nil,
        or fallback: T,
        _ read: @escaping @Sendable (Editor) throws -> T
    ) -> T {
        let stamp = ReadStamp(edits: edits, playhead: atPlayhead ? playheadUs : nil, also: also)
        asks += 1
        readAsks[key] = asks
        let value = readings[key].flatMap { $0 as? T } ?? fallback
        if readStamps[key] != stamp { fetch(key, stamp, fallback, read) }
        return value
    }

    private func fetch<T: Equatable>(
        _ key: String, _ stamp: ReadStamp, _ fallback: T,
        _ read: @escaping @Sendable (Editor) throws -> T
    ) {
        guard !readsOut.contains(key) else {
            readsAgain.insert(key)
            return
        }
        guard let rust else { return }
        readsOut.insert(key)
        rust.send({ try read($0.editor) }, then: { [weak self] result in
            guard let self else { return }
            readsOut.remove(key)
            dropUnaskedReadings()
            readStamps[key] = stamp
            let value = (try? result.get()) ?? fallback
            if readings[key].flatMap({ $0 as? T }) != value || readings[key] == nil {
                readings[key] = value
                // Set only here: this change redraws all that shows a value.
                if readingsMarked == nil, readings.count > readingsMost { readingsMarked = asks }
            }
            if readsAgain.remove(key) != nil {
                let now = ReadStamp(
                    edits: edits, playhead: stamp.playhead == nil ? nil : playheadUs, also: stamp.also)
                if now != stamp { fetch(key, now, fallback, read) }
            }
        })
    }

    /// Read `key` again after every call sent before, whatever is held for
    /// it. `then` hears once `reading` gives that answer, so what a field
    /// holds meanwhile can give way to the project's own value with nothing
    /// older shown between. During an export that is once it ends.
    func readAgain<T: Equatable>(
        _ key: String, or fallback: T,
        _ read: @escaping @Sendable (Editor) throws -> T, then: @escaping () -> Void
    ) {
        guard let rust else {
            guard exporting else { return then() }
            afterExport.append { [weak self] in self?.readAgain(key, or: fallback, read, then: then) }
            return
        }
        let stamp = ReadStamp(edits: edits, playhead: nil, also: nil)
        rust.send({ try read($0.editor) }, then: { [weak self] result in
            guard let self else { return }
            readStamps[key] = stamp
            let value = (try? result.get()) ?? fallback
            if readings[key].flatMap({ $0 as? T }) != value || readings[key] == nil { readings[key] = value }
            then()
        })
    }

    /// Let go of the values no redraw asks for any more, those of clips and
    /// panels long gone, with their stamps, so one shown again is read again.
    ///
    /// Never one that is on screen, however many the screen holds: when the
    /// values pass `readingsMost` the count of asks is marked, and that same
    /// change of `readings` makes everything that shows one ask again in the
    /// next redraw. Only a later answer, with an ask after the mark, lets go
    /// of what was last asked for before it. What stays may be more than
    /// `readingsMost`; the next look is then 200 further on.
    private func dropUnaskedReadings() {
        guard let marked = readingsMarked, asks > marked else { return }
        readingsMarked = nil
        let unasked = readings.keys.filter { readAsks[$0, default: 0] <= marked }
        if !unasked.isEmpty {
            var kept = readings
            for key in unasked {
                kept[key] = nil
                readStamps[key] = nil
            }
            readings = kept
        }
        // Asks whose value never came, as while an export had the project.
        readAsks = readAsks.filter { $0.value > marked || readsOut.contains($0.key) }
        readingsMost = max(Self.readingsUsual, readings.count + Self.readingsUsual / 2)
    }

    /// Read the project again off the main thread, and redraw.
    func reload() {
        rust?.send({ try $0.editor.snapshot() }, then: { [weak self] in self?.apply($0) })
    }

    /// Show the project as `snapshot` read it.
    private func apply(_ snapshot: Result<Snapshot, Error>) {
        edits += 1
        switch snapshot {
        case let .success(read):
            if lanes != read.lanes {
                lanes = read.lanes
                regroup()
            }
            if cuts != read.cuts { cuts = read.cuts }
            durationUs = read.durationUs
            if ratios != read.ratios { ratios = read.ratios }
            if background != read.background { background = read.background }
            linkage = read.linkageEnabled
            readCover(read.coverFile)
        case let .failure(error):
            show(error)
        }
        if let id = selectedClip, !lanes.contains(where: { $0.clips.contains { $0.id == id } }) {
            selectedClip = nil
        }
        if let id = selectedCut, !cuts.contains(where: { $0.outgoingId == id }) {
            selectedCut = nil
        }
        playheadUs = min(playheadUs, durationUs)
        refreshStage(thenDraw: true)
        sweepVoices()
    }

    /// Show the cover at `path`, decoding it only when it is a new file
    /// or was written again: every edit asks, and few change it.
    private func readCover(_ path: String?) {
        guard let path else {
            coverRead = nil
            coverImage = nil
            return
        }
        let date = (try? FileManager.default.attributesOfItem(atPath: path))?[.modificationDate] as? Date
        if let read = coverRead, read.path == path, read.date == date, coverImage != nil { return }
        coverRead = (path, date)
        coverImage = UIImage(contentsOfFile: path)
    }

    // MARK: Strip

    /// Zoom by `factor` for a strip `width` points wide.
    func zoom(from start: Double, by factor: Double, width: Double) {
        ask({ try $0.zoom(pixelSize: start, factor: factor, laneWidth: width) }) { [weak self] size in
            if let size = try? size.get() { self?.pixelSize = size }
        }
    }

    /// Read the ticks and tiles when the strip, `halfWidth` points each side
    /// of the playhead, leaves the window last read, the zoom changes, or
    /// the cut changes. The window reaches a screen past each side.
    func refreshStrip(halfWidth: Double) {
        guard let editor, halfWidth > 0 else { return }
        lastHalfWidth = halfWidth
        let reach = Int64(halfWidth / pixelSize)
        let from = playheadUs - reach
        let to = playheadUs + reach
        // A screen's margin each side, so the next window is read before
        // the strip reaches the edge of this one.
        if let window = stripWindow, window.pixelSize == pixelSize, window.edit == edits,
           window.from <= max(from - reach, 0), window.to >= to + reach
        {
            return
        }
        let wide = (from: max(playheadUs - 3 * reach, 0), to: playheadUs + 3 * reach)
        // Read off the main thread; the tiles of clips an edit kept show
        // until the new ones land.
        stripWindow = (wide.from, wide.to, pixelSize, edits)
        if clipWindow != wide.from...wide.to { clipWindow = wide.from...wide.to }
        readStrip(editor, wide: wide)
    }

    /// Read the window `wide` off the main thread and show it, unless the
    /// window moved on or the cut changed meanwhile.
    private func readStrip(_ editor: Editor, wide: (from: Int64, to: Int64)) {
        let size = pixelSize
        let edit = edits
        let height = Self.filmHeight
        OffPool.run(on: OffPool.reads, {
            Result {
                (ticks: try editor.ruler(pixelSize: size, fromUs: wide.from, toUs: wide.to),
                 films: try editor.film(fromUs: wide.from, toUs: wide.to, pixelSize: size, height: height),
                 waves: try editor.waves(fromUs: wide.from, toUs: wide.to, pixelSize: size))
            }
        }, then: { read in
            guard let window = self.stripWindow, window.from == wide.from, window.to == wide.to,
                  window.pixelSize == size, window.edit == edit
            else { return }
            switch read {
            case let .success(read):
                let films = Dictionary(read.films.map { ($0.clipId, $0.tiles) }, uniquingKeysWith: { a, _ in a })
                let waves = Dictionary(read.waves.map { ($0.clipId, $0) }, uniquingKeysWith: { a, _ in a })
                self.keepLayout(size: size, edit: edit, ruler: read.ticks, film: films)
                if self.waves != waves { self.waves = waves }
                self.fetchThumbs()
            case let .failure(error):
                self.show(error)
            }
        })
    }

    /// Lay the window just read over the ticks and tiles already laid out
    /// at the same zoom and cut, so a part of the cut seen before draws at
    /// once when the strip comes back to it: the next window read waits its
    /// turn on the editor thread, behind a picture being decoded, for up to
    /// a second where it takes 5 to 15 ms.
    private func keepLayout(size: Double, edit: Int, ruler: [Tick], film: [String: [Tile]]) {
        readFilm = film
        let laidOut = films.values.reduce(0) { $0 + $1.count } + ticks.count
        let same = layoutOf.map { $0.size == size && $0.edit == edit } == true && laidOut < Self.maxLaidOut
        layoutOf = (size, edit)
        guard same else {
            if ticks != ruler { ticks = ruler }
            if films != film { films = film }
            return
        }
        if let first = ruler.first, let last = ruler.last {
            let kept = ticks.filter { $0.timeUs < first.timeUs || $0.timeUs > last.timeUs }
            let merged = (kept + ruler).sorted { $0.timeUs < $1.timeUs }
            if ticks != merged { ticks = merged }
        }
        var laid = films
        for (id, tiles) in film {
            guard let old = laid[id], !old.isEmpty, let first = tiles.first, let last = tiles.last else {
                if !tiles.isEmpty || laid[id] == nil { laid[id] = tiles }
                continue
            }
            let from = first.left
            let to = last.left + last.width
            let kept = old.filter { $0.left + $0.width <= from + 0.5 || $0.left >= to - 0.5 }
            laid[id] = (kept + tiles).sorted { $0.left < $1.left }
        }
        if films != laid { films = laid }
    }

    /// Ticks and tiles kept laid out past the window read, before starting
    /// over from the window.
    private static let maxLaidOut = 6000

    /// While an edge of `clip` is dragged to `timeUs`, read the clip's tiles
    /// as the trim would leave it, so the frames follow the finger. One read
    /// is out at a time; the latest ask is read next.
    func trimPreview(_ clip: String, startEdge: Bool, timeUs: Int64) {
        trimAsk = (clip, startEdge, timeUs)
        readTrimFilm()
    }

    /// The edge was let go and its clip read back.
    func endTrimPreview() {
        trimAsk = nil
        trimFilm = nil
    }

    private func readTrimFilm() {
        guard !trimReading, let ask = trimAsk, let editor, lastHalfWidth > 0 else { return }
        trimReading = true
        let size = pixelSize
        let height = Self.filmHeight
        let at = playheadUs
        let reach = Int64(lastHalfWidth / size) * 3
        OffPool.run(on: OffPool.reads, {
            try? editor.trimFilm(
                clipId: ask.id, startEdge: ask.startEdge, timeUs: ask.timeUs, playheadUs: at,
                fromUs: max(at - reach, 0), toUs: at + reach, pixelSize: size, height: height)
        }, then: { [weak self] read in
            guard let self else { return }
            self.trimReading = false
            guard let now = self.trimAsk, now.id == ask.id else { return }
            if let read, size == self.pixelSize {
                self.trimFilm = (ask.id, read.edgeUs, read.tiles)
                self.fetchThumbs()
            }
            if now != ask {
                self.readTrimFilm()
            } else if read?.tiles.contains(where: { !$0.ready }) == true {
                // Pictures still decoding: ask again shortly.
                Task { [weak self] in
                    try? await Task.sleep(for: .milliseconds(150))
                    guard let self, let again = self.trimAsk, again == ask else { return }
                    self.readTrimFilm()
                }
            }
        })
    }

    /// Tile height the filmstrip asks for, in points.
    static let filmHeight: Double = 52

    /// Fetch the stored pictures not yet held. While some are still being
    /// decoded, read the tiles again shortly.
    func fetchThumbs() {
        guard let editor else { return }
        // The window last read, not all that is laid out: a tile kept from an
        // earlier read may say it is not ready long after it is.
        let tiles = Array(readFilm.values.joined()) + (trimFilm?.tiles ?? [])
            + (slipLook?.look.tiles ?? [])
        let shown = tiles.map(\.key)
        // A read marks the shown tiles as the most recently used.
        for key in shown { touchThumb(key) }
        trimThumbs(keeping: Set(shown))
        var seen = Set<String>()
        let wanted = tiles.filter { tile in
            tile.ready && seen.insert(tile.key).inserted && thumbs[tile.key] == nil
                && !fetching.contains(tile.key)
        }.map(\.key)
        if !wanted.isEmpty {
            fetching.formUnion(wanted)
            // One call for the window's pictures, where one each stood in
            // line behind the preview's.
            OffPool.run(on: OffPool.pictures, {
                ((try? editor.thumbs(keys: wanted)) ?? []).compactMap { named in
                    named.frame.image.map { (named.key, $0) }
                }
            }, then: { pictures in
                self.fetching.subtract(wanted)
                for (key, image) in pictures {
                    self.thumbs[key] = image
                    self.thumbBytes += image.bytesPerRow * image.height - (self.thumbSizes[key] ?? 0)
                    self.thumbSizes[key] = image.bytesPerRow * image.height
                    self.touchThumb(key)
                }
                self.trimThumbs(keeping: Set(shown))
            })
        }
        stripRetry?.cancel()
        if tiles.contains(where: { !$0.ready }) || waves.values.contains(where: { !$0.ready }) {
            stripRetry = Task { [weak self] in
                try? await Task.sleep(for: .milliseconds(250))
                guard !Task.isCancelled, let self else { return }
                self.readStripAgain()
            }
        }
    }

    /// Read the strip's window again, though nothing about it changed.
    func readStripAgain() {
        stripWindow = nil
        refreshStrip(halfWidth: lastHalfWidth)
    }

    /// The half width the strip last drew at, for a retry.
    var lastHalfWidth: Double = 0

    /// Bytes of filmstrip pictures held to draw, past which the least
    /// recently shown go. Pictures scrolled away stay, so a part of the
    /// cut visited before shows at once.
    private static let thumbBudget = 64 << 20

    /// Each held picture's bytes, and the keys from least to most recently
    /// shown, with their total.
    private var thumbSizes: [String: Int] = [:]
    private var thumbOrder: [String: Int] = [:]
    private var thumbClock = 0
    private var thumbBytes = 0

    private func touchThumb(_ key: String) {
        thumbClock += 1
        thumbOrder[key] = thumbClock
    }

    /// Drop the least recently shown pictures past the budget, never one
    /// of `shown`.
    private func trimThumbs(keeping shown: Set<String>) {
        guard thumbBytes > Self.thumbBudget else { return }
        let oldest = thumbSizes.keys.filter { !shown.contains($0) }
            .sorted { (thumbOrder[$0] ?? 0) < (thumbOrder[$1] ?? 0) }
        for key in oldest {
            guard thumbBytes > Self.thumbBudget else { break }
            thumbBytes -= thumbSizes.removeValue(forKey: key) ?? 0
            thumbOrder[key] = nil
            thumbs[key] = nil
        }
    }

    // MARK: Picture

    /// The preview shows pictures `size` points large at `scale` pixels a
    /// point; `full` for the full screen, nil when it closes.
    func showPreview(in size: CGSize?, scale: CGFloat, full: Bool = false) {
        let pixels = size.map { size in
            (width: UInt32(max(0, (size.width * scale).rounded())),
             height: UInt32(max(0, (size.height * scale).rounded())))
        }
        if full {
            fullBox = pixels
        } else if let pixels {
            inlineBox = pixels
        }
        let shown = fullBox ?? inlineBox
        if shown != toldBox { draw() }
    }

    /// The preview's layer was laid out at `pixels`, or left the screen
    /// with nil. `full` for the full screen's.
    func previewLaidOut(_ layer: CAMetalLayer, pixels: CGSize?, full: Bool) {
        let view = pixels.map { pixels in
            PreviewView(
                layer: layer,
                width: UInt32(max(0, pixels.width.rounded())),
                height: UInt32(max(0, pixels.height.rounded())))
        }
        if full {
            if view != nil || fullView?.layer === layer { fullView = view }
        } else if view != nil || inlineView?.layer === layer {
            inlineView = view
        }
        tellView()
    }

    /// The app went to the background, or came back. Leaving pauses play,
    /// so nothing goes on unseen or starts by itself on the way back, and
    /// gives back the memory the project does without meanwhile.
    func inBackground(_ background: Bool) {
        let was = isInBackground
        isInBackground = background
        if background, isPlaying { pause() }
        tellView()
        if background { giveMemoryBack() } else if was { readStripAgain() }
    }

    /// A sheet showing the still opened; it is read back from now on.
    func holdStill() {
        stillHolds += 1
        if stillHolds == 1 { draw() }
    }

    /// A sheet showing the still closed.
    func releaseStill() {
        stillHolds = max(0, stillHolds - 1)
    }

    /// Tell Rust which layer to show on, and its size, if that changed,
    /// and show the picture there. Neither call waits for the editor.
    private func tellView() {
        guard let editor = opened?.editor else { return }
        let want = isInBackground ? nil : fullView ?? inlineView
        guard want != toldView else { return }
        let before = toldView
        toldView = want
        if let want, let before, want.layer === before.layer {
            try? editor.resizePreview(width: want.width, height: want.height)
        } else if let want {
            let address = UInt64(UInt(bitPattern: Unmanaged.passUnretained(want.layer).toOpaque()))
            do {
                try editor.attachPreview(layer: address, width: want.width, height: want.height)
            } catch {
                toldView = nil
                show(error)
                return
            }
        } else {
            try? editor.detachPreview()
            return
        }
        if !isPlaying { draw() }
    }

    private func draw() {
        waiting = playheadUs
        if drawing {
            noteStall()
            return
        }
        guard let editor, let time = waiting else { return }
        waiting = nil
        drawing = true
        let sent = ContinuousClock.now
        drawSent = sent
        stallLogged = false
        let box = placed
        let shown = fullBox ?? inlineBox
        let resize = shown != toldBox ? shown : nil
        toldBox = shown
        let onView = toldView != nil
        let still = stillHolds > 0
        OffPool.run(on: OffPool.preview, {
            let began = ContinuousClock.now
            if let resize { try? editor.showPreviewAt(width: resize.width, height: resize.height) }
            let presented = onView ? Result { try editor.presentFrame(timeUs: time) } : nil
            let read = still ? Result { try editor.frame(timeUs: time) } : nil
            return (presented, read, began, ContinuousClock.now)
        }, then: { [self] answer in
            let (presented, read, began, ended) = answer
            noteSlowDraw(sent: sent, began: began, ended: ended)
            switch presented {
            case let .success(size):
                canvasAspect = CGFloat(size.width) / CGFloat(max(size.height, 1))
            case let .failure(error):
                // A layer let go meanwhile has nothing to show on.
                if toldView != nil { show(error) }
            case nil: break
            }
            switch read {
            case let .success(frame):
                if let image = frame.image {
                    picture = image
                    if !onView {
                        canvasAspect = CGFloat(frame.width) / CGFloat(max(frame.height, 1))
                    }
                }
            case let .failure(error):
                show(error)
            case nil: break
            }
            if box.clip == selectedClip, stage != box.stage { stage = box.stage }
            drawing = false
            drawSent = nil
            if waiting != nil { draw() }
        })
    }

    /// A draw was asked for while one sent over a second ago has not come
    /// back: say so in the log, once a draw, for the next time the picture
    /// stops following the playhead.
    private func noteStall() {
        guard !stallLogged, let sent = drawSent else { return }
        let waited = ContinuousClock.now - sent
        guard waited > .seconds(1) else { return }
        stallLogged = true
        logWarning(message: "the preview draw sent \(Self.millis(waited)) ms ago has not come back")
    }

    /// Log a draw that took over a second, split into its wait for the
    /// preview queue, its time in Rust and its wait for the main thread,
    /// so the log says where it stalled.
    private func noteSlowDraw(
        sent: ContinuousClock.Instant, began: ContinuousClock.Instant, ended: ContinuousClock.Instant
    ) {
        let back = ContinuousClock.now
        guard back - sent > .seconds(1) else { return }
        logWarning(message: "a preview draw took \(Self.millis(back - sent)) ms: "
            + "\(Self.millis(began - sent)) ms waiting for its queue, "
            + "\(Self.millis(ended - began)) ms in Rust, "
            + "\(Self.millis(back - ended)) ms back to the main thread")
    }

    private static func millis(_ duration: Duration) -> Int64 {
        let parts = duration.components
        return parts.seconds * 1000 + parts.attoseconds / 1_000_000_000_000_000
    }
}

extension Clip {
    var endUs: Int64 { startUs + durationUs }

    func covers(_ time: Int64) -> Bool {
        time >= startUs && time < endUs
    }
}

/// A layer the live picture is shown on, and its size in pixels.
struct PreviewView: Equatable {
    let layer: CAMetalLayer
    let width: UInt32
    let height: UInt32

    static func == (a: PreviewView, b: PreviewView) -> Bool {
        a.layer === b.layer && a.width == b.width && a.height == b.height
    }
}

extension Frame {
    /// The RGBA bytes as an image, or `nil` when the size and bytes disagree.
    nonisolated var image: CGImage? {
        let width = Int(self.width)
        let height = Int(self.height)
        guard width > 0, height > 0, rgba.count == width * height * 4,
              let provider = CGDataProvider(data: rgba as CFData)
        else { return nil }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }
}

/// A sticker's shelf tile. Kept outside the model, whose own
/// `stickerPoster` would hide the Rust call of the same name.
nonisolated private func cutlassStickerPoster(_ id: String) -> CGImage? {
    stickerPoster(stickerId: id, side: 128)?.image
}

/// When a panel's value was read: the project's edit count, the playhead
/// for a value that follows it, and whatever else the value depends on.
struct ReadStamp: Equatable {
    let edits: Int
    let playhead: Int64?
    let also: AnyHashable?
}

/// A row the timeline draws: one lane, or every lane of a kind on one line.
struct ShownRow: Equatable {
    /// What it draws: the lane itself, or one holding every clip of its
    /// lanes, earliest first.
    let lane: Lane
    /// The lanes it draws, by their index in `EditorModel.lanes`.
    let lanes: [Int]
    let group: RowGroup?
    /// Several lanes on one line: a clip on it moves in time only.
    let summary: Bool
    /// Clips drawn over another of the same start and end, which show the
    /// edge of a card behind them.
    var stacked: Set<String> = []
}

extension EditorModel {
    /// The focus the selection leaves, as Rust decides it.
    fileprivate func followSelection() {
        guard !holdingRows else { return }
        let next = focusAfterSelect(lanes: lanes, previous: rowFocus, clipId: selectedClip)
        if next != rowFocus { rowFocus = next }
    }

    /// Group `lanes` into the rows to draw for the focus.
    fileprivate func regroup() {
        let lanes = lanes
        let grouped = timelineRows(lanes: lanes, focus: rowFocus).compactMap { row -> ShownRow? in
            let indices = row.lanes.map { Int($0) }.filter { lanes.indices.contains($0) }
            guard let first = indices.first else { return nil }
            let lane: Lane
            if row.summary {
                let members = indices.map { lanes[$0] }
                // Rust's order, bottom first, so a later clip draws over.
                let byId = Dictionary(
                    members.flatMap(\.clips).map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first }
                )
                lane = Lane(
                    id: lanes[first].id, kind: lanes[first].kind, main: false, group: row.group,
                    locked: members.allSatisfy(\.locked), muted: members.allSatisfy(\.muted),
                    off: members.allSatisfy(\.off),
                    clips: row.order.compactMap { byId[$0] }
                )
            } else {
                lane = lanes[first]
            }
            return ShownRow(
                lane: lane, lanes: indices, group: row.group, summary: row.summary,
                stacked: Set(row.stacked)
            )
        }
        if grouped != rows { rows = grouped }
        let lined = timelineLines(lanes: lanes, focus: rowFocus)
        if lined != lines { lines = lined }
    }

    /// The lane a clip dropped on drawn row `shown` goes to: a row's own
    /// lane, the clip's own lane when it was taken from a row of several,
    /// or one past the last lane below the rows.
    func laneRow(dropped shown: Int, from start: Int, clip: String) -> Int {
        let own = lanes.firstIndex { $0.clips.contains { $0.id == clip } } ?? lanes.count
        if rows.indices.contains(start), rows[start].summary { return own }
        guard rows.indices.contains(shown), let lane = rows[shown].lanes.first else {
            return lanes.count
        }
        // Main is pinned: a clip let go over it stays on its own row.
        if lanes.indices.contains(lane), lanes[lane].main, !(lanes.indices.contains(own) && lanes[own].main) {
            return own
        }
        return lane
    }

    /// What Rust is told for a clip dropped on drawn `spot`: a lane as
    /// `laneRow` reads it, or, for the gap above drawn row `spot.row`, a gap
    /// between lanes (the lanes above it).
    ///
    /// Rows are drawn main first and then by kind, while lanes keep the
    /// desktop's order, so a gap is read by the held clip's kind: under a
    /// row of its kind it is after that row's last lane, else above a row of
    /// its kind it is before that row's first lane. A gap by no row of its
    /// kind is a drop on the row above it. A clip taken from a row of
    /// several moves in time only.
    func laneSpot(dropped spot: (row: Int, between: Bool), from start: Int, clip: String) -> (row: Int, between: Bool) {
        guard spot.between else { return (laneRow(dropped: spot.row, from: start, clip: clip), false) }
        if rows.indices.contains(start), rows[start].summary {
            return (laneRow(dropped: start, from: start, clip: clip), false)
        }
        guard let own = lanes.firstIndex(where: { $0.clips.contains { $0.id == clip } }) else {
            return (laneRow(dropped: spot.row, from: start, clip: clip), false)
        }
        let kind = lanes[own].group
        let ofKind = { (drawn: Int) -> Bool in
            self.rows.indices.contains(drawn) && !self.rows[drawn].lane.main && self.rows[drawn].group == kind
        }
        if ofKind(spot.row - 1), let last = rows[spot.row - 1].lanes.max() {
            return (last + 1, true)
        }
        if ofKind(spot.row), let first = rows[spot.row].lanes.min() {
            return (first, true)
        }
        return (laneRow(dropped: max(spot.row - 1, 0), from: start, clip: clip), false)
    }

    /// The drawn gap, as `laneSpot` reads gaps, where a new lane at `lane`
    /// (the lanes above it) for a clip of `kind` shows: under the drawn row
    /// of that kind whose last lane is just above it, else above the drawn
    /// row that holds it, else under the rows.
    func drawnGap(lane: Int, kind: RowGroup?) -> Int {
        if let above = rows.firstIndex(where: { !$0.lane.main && $0.group == kind && $0.lanes.max() == lane - 1 }) {
            return above + 1
        }
        return rows.firstIndex { $0.lanes.contains(lane) } ?? rows.count
    }

    /// Turn drawn row `shown` off from its icon, or on again when it is off:
    /// a kind's row turns every lane of that kind, an open kind's row its
    /// own lane. Rust decides what off means for each kind.
    func toggleRowOff(_ shown: Int) {
        guard rows.indices.contains(shown) else { return }
        let row = rows[shown]
        let ids = row.lanes.filter { lanes.indices.contains($0) }.map { lanes[$0].id }
        let off = !row.lane.off
        edit { try $0.setRowsOff(rowIds: ids, off: off) }
    }
}

