import Photos
import SwiftUI
import os

/// Export the whole cut as an MP4 and save it to Photos.
///
/// Rust draws, encodes and writes the file; this sheet picks the size,
/// shows the frames done, stops it on request, and hands the finished file
/// to Photos or the share sheet. The file is written in the temporary
/// folder and removed when the sheet closes.
///
/// A clip with Reduce noise or Enhance voice on must not go out playing
/// its file uncleaned, and Rust refuses to write such a movie. So before
/// the frames the sheet has Rust make any cleaned sound the project
/// lacks, with its progress and a Stop, after asking to download the
/// voice model when the phone has none.
///
/// A clip with Remove BG must not go out with its background either. One
/// on the timeline is cut in its own panel, but one inside a template or
/// a compound clip has no panel there: the sheet makes those mattes too,
/// after asking to download their model.
///
/// The screen stays on from Export to the saved movie, as a locked phone
/// sends the app to the background. While the app is not in front the
/// export waits between two frames ([`ExportHold`]): iOS refuses GPU work
/// there and closes the hardware encoder, which Rust opens again on a
/// keyframe when the frames go on.
struct ExportSheet: View {
    let model: EditorModel
    let name: String
    /// Go on to make a template of the project instead; nil hides it.
    var makeTemplate: (() -> Void)?
    @Environment(\.dismiss) private var dismiss
    @State private var side: UInt32 = 1080
    /// Frames a second; 0 keeps the project's own.
    @State private var rate: UInt32 = 0
    @State private var quality: ExportQuality = .recommended
    @State private var phase: Phase = .choosing
    @State private var listener: ExportListener?
    /// The editor while this sheet holds it for an export.
    @State private var exporting: Editor?
    /// Hears the sounds cleaned before the frames, and keeps their Stop.
    @State private var cleaner: AIListener?
    /// A model's download question, while it is asked.
    @State private var question: String?
    /// The Remove BG models the question is about; none for the voice one.
    @State private var needs: [PickFeature] = []

    enum Phase: Equatable {
        case choosing
        /// Cleaned sounds are made first: the step, and its share once known.
        case cleaning(String, Double?)
        /// The share of the frames written, 0 to 1.
        case writing(Double)
        case saving
        /// The file, and what became of it in Photos.
        case finished(URL, InPhotos)
        case failed(String)
    }

    /// What Photos did with the finished movie.
    enum InPhotos {
        case saved
        /// The person did not let the app add to Photos.
        case noAccess
        /// The phone has no room for the copy Photos keeps.
        case noRoom
        case refused

        var words: String {
            switch self {
            case .saved: "Saved to Photos"
            case .noAccess: "Photos access is off. Share the movie instead."
            case .noRoom: "There is not enough space to save the movie to Photos. Share it instead."
            case .refused: "Photos did not take the movie. Share it instead."
            }
        }
    }

    private static let sides = exportSides()
    private static let rates = exportRates()

    var body: some View {
        VStack(spacing: 0) {
            header
                .padding(.horizontal, 20)
            // Close stays in place, and the rest scrolls when the screen is
            // too low for it, as a phone on its side is.
            ScrollView {
                Group {
                    switch phase {
                    case .choosing: choosing
                    case let .cleaning(step, share): cleaning(step, share)
                    case let .writing(share): writing(share)
                    case .saving: writing(1)
                    case let .finished(file, photos): finished(file, photos)
                    case let .failed(message): failed(message)
                    }
                }
                .padding(.horizontal, 20)
                .padding(.top, 20)
                .padding(.bottom, 24)
            }
            .scrollBounceBehavior(.basedOnSize)
        }
        .foregroundStyle(Palette.text)
        .padding(.top, 16)
        .frame(maxHeight: .infinity, alignment: .top)
        .background(Palette.panel)
        .presentationDetents([.height(phase == .choosing ? (makeTemplate == nil ? 540 : 592) : 280)])
        .presentationDragIndicator(busy ? .hidden : .visible)
        .interactiveDismissDisabled(busy)
        .onChange(of: phase) { _, _ in
            StayAwake.keep("export", busy && Self.guarded)
            #if DEBUG
            ExportBench.saw(phase, listener)
            #endif
        }
        .onDisappear {
            StayAwake.keep("export", false)
            removeFile()
        }
        #if DEBUG
        .task {
            if let asked = ExportBench.asked {
                (side, rate) = (asked.side, asked.rate)
                start()
            }
        }
        #endif
        .alert("Download the model?", isPresented: Binding(
            get: { question != nil },
            set: { if !$0 { declineModel() } }
        )) {
            Button(Connection.now.download) {
                if needs.isEmpty { clean(download: true) } else { cutOut(download: needs) }
            }
            Button("Not now", role: .cancel) { declineModel() }
        } message: {
            Text(Connection.now.asking(question ?? ""))
        }
    }

    /// False only in the Debug bench's bare run, which shows an export
    /// without its screen hold and background hold.
    private static var guarded: Bool {
        #if DEBUG
        !ExportBench.bare
        #else
        true
        #endif
    }

    private var busy: Bool {
        switch phase {
        case .cleaning, .writing, .saving: true
        default: false
        }
    }

    private var header: some View {
        ZStack {
            Text("Export").font(.headline)
            if !busy {
                HStack {
                    Spacer()
                    Button { dismiss() } label: {
                        HugeIcon("close", size: 20)
                            .frame(width: 40, height: 32)
                            .contentShape(Rectangle())
                    }
                    .accessibilityLabel("Close")
                }
            }
        }
    }

    private var choosing: some View {
        VStack(spacing: 20) {
            option("Resolution") {
                Picker("Resolution", selection: $side) {
                    ForEach(Self.sides, id: \.self) { side in
                        Text(Self.label(side)).tag(side)
                    }
                }
            }
            option("Frame rate") {
                Picker("Frame rate", selection: $rate) {
                    Text("Auto").tag(UInt32(0))
                    ForEach(Self.rates, id: \.self) { rate in
                        Text("\(rate)").tag(rate)
                    }
                }
            }
            option("Quality") {
                Picker("Quality", selection: $quality) {
                    Text("Lower").tag(ExportQuality.lower)
                    Text("Recommended").tag(ExportQuality.recommended)
                    Text("Higher").tag(ExportQuality.higher)
                }
            }
            MasteringRows(model: model)
            Text("H.264 and AAC, saved to Photos")
                .font(.footnote)
                .foregroundStyle(Palette.muted)
            wideButton("Export", action: start)
            if let makeTemplate {
                Button("Save as template", action: makeTemplate)
                    .font(.subheadline.weight(.semibold))
                    .frame(minHeight: 32)
            }
        }
    }

    /// A labelled segmented picker.
    private func option<Choice: View>(
        _ title: String, @ViewBuilder picker: () -> Choice
    ) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title)
                .font(.footnote)
                .foregroundStyle(Palette.muted)
            picker().pickerStyle(.segmented)
        }
    }

    private func writing(_ share: Double) -> some View {
        VStack(spacing: 14) {
            ProgressView(value: share)
                .tint(Palette.accent)
            Text(phase == .saving ? "Saving to Photos" : "\(Int(share * 100))%")
                .font(.footnote.monospacedDigit())
                .foregroundStyle(Palette.muted)
            if phase != .saving {
                Button("Stop") { listener?.stop() }
                    .font(.subheadline.weight(.semibold))
                    .padding(.top, 8)
            }
        }
        .padding(.top, 12)
    }

    private func cleaning(_ step: String, _ share: Double?) -> some View {
        VStack(spacing: 14) {
            if let share {
                ProgressView(value: share).tint(Palette.accent)
            } else {
                ProgressView().tint(Palette.accent)
            }
            Text(step + (share.map { " \(Int(($0 * 100).rounded()))%" } ?? "…"))
                .font(.footnote.monospacedDigit())
                .foregroundStyle(Palette.muted)
            if cleaner != nil {
                Button("Stop") { cleaner?.stop() }
                    .font(.subheadline.weight(.semibold))
                    .padding(.top, 8)
            }
        }
        .padding(.top, 12)
    }

    private func finished(_ file: URL, _ photos: InPhotos) -> some View {
        VStack(spacing: 16) {
            HStack(spacing: 8) {
                HugeIcon("saved", size: 20)
                    .foregroundStyle(photos == .saved ? Palette.accent : Palette.muted)
                Text(photos.words)
                    .font(.subheadline)
                    .multilineTextAlignment(.center)
            }
            ShareLink(item: file) {
                HStack(spacing: 6) {
                    HugeIcon("share", size: 18)
                    Text("Share")
                }
                .font(.subheadline.weight(.semibold))
            }
            wideButton("Done") { dismiss() }
        }
        .padding(.top, 8)
    }

    private func failed(_ message: String) -> some View {
        VStack(spacing: 16) {
            Text(message)
                .font(.subheadline)
                .multilineTextAlignment(.center)
                .foregroundStyle(Palette.muted)
            wideButton("Try again") { phase = .choosing }
        }
        .padding(.top, 8)
    }

    private func wideButton(_ title: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.headline)
                .foregroundStyle(Palette.buttonInk)
                .frame(maxWidth: .infinity)
                .frame(height: 46)
                .background(Palette.button, in: RoundedRectangle(cornerRadius: 10))
        }
    }

    static func label(_ side: UInt32) -> String {
        side >= 2160 ? "4K" : "\(side)p"
    }

    /// Take the editor for the export and see whether cleaned sounds are
    /// missing: make them first, or go straight to the frames.
    private func start() {
        // The sweep after an edit gives way: this one makes what is left.
        if let tool = model.ai?.tool, [EditorModel.sweepTool, EditorModel.cutTool].contains(tool) {
            model.stopAI()
        }
        guard let editor = model.beginExport() else {
            dismiss()
            return
        }
        exporting = editor
        removeFile()
        phase = .cleaning("Checking the sound", nil)
        Task {
            // What was sent before is in the project first.
            await model.sentBeforeExport()
            let due = await Task.detached(priority: .userInitiated) {
                (try? editor.voiceSweepDue(forExport: true)) ?? 0
            }.value
            if due == 0 {
                checkMattes()
            } else if aiModelReady(root: Places.root, model: .voice) {
                clean(download: false)
            } else {
                question = aiModelQuestion(model: .voice)
            }
        }
    }

    /// Without the model the sounds cannot be made, and the movie does
    /// not go out uncleaned: back to the choices.
    private func declineModel() {
        guard question != nil else { return }
        question = nil
        needs = []
        giveBack()
        phase = .choosing
    }

    private func giveBack() {
        exporting = nil
        cleaner = nil
        model.endExport()
    }

    /// Download the voice model when asked to, make the missing sounds,
    /// then write the movie.
    private func clean(download: Bool) {
        question = nil
        guard let editor = exporting else { return }
        phase = .cleaning(download ? "Downloading the model" : "Cleaning sound", download ? 0 : nil)
        let listener = AIListener { step, share in
            Task { @MainActor in
                guard case let .cleaning(was, shown) = phase else { return }
                // The download names no steps of its own.
                phase = .cleaning(download ? was : (step ?? was), step == nil ? (share ?? shown) : nil)
                if download, let share { LongDownload.progress("export model", share) }
            }
        }
        cleaner = listener
        if download {
            LongDownload.begin("export model", "Downloading the model") { listener.stop() }
        }
        let root = Places.root
        Task {
            let made = await Task.detached(priority: .userInitiated) {
                Result {
                    if download {
                        try downloadAiModel(root: root, model: .voice, progress: listener)
                    } else {
                        try editor.sweepVoices(forExport: true, progress: listener)
                    }
                }
            }.value
            LongDownload.end("export model", done: made.isSuccess)
            await LongDownload.onScreen()
            cleaner = nil
            switch made {
            case .success:
                if download { clean(download: false) } else { checkMattes() }
            case let .failure(error):
                giveBack()
                if listener.stopped {
                    phase = (download ? LongDownload.held : nil).map { .failed($0) } ?? .choosing
                } else if case let EditorError.Failed(message) = error {
                    phase = .failed(message)
                } else {
                    phase = .failed(error.localizedDescription)
                }
            }
        }
    }

    /// See whether Remove BG still has mattes to make, or AI remove photos
    /// to fill: make them first, asking before their model downloads, or go straight to the frames.
    private func checkMattes() {
        guard let editor = exporting else { return }
        phase = .cleaning("Checking AI edits", nil)
        Task {
            let due = await Task.detached(priority: .userInitiated) {
                try? editor.mattesDue(forExport: true)
            }.value
            // What cannot be counted is left for the export to refuse.
            guard let due, due.count > 0 else { return write() }
            let root = Places.root
            let missing = due.needs.filter { !pickModelsReady(root: root, feature: $0) }
            if let first = missing.first,
               let ask = pickModelsQuestion(root: root, feature: first)
            {
                needs = missing
                question = ask
            } else {
                cutOut(download: [])
            }
        }
    }

    /// Download the models in `download`, or with none make the missing
    /// mattes and fills; then write the movie.
    private func cutOut(download: [PickFeature]) {
        question = nil
        needs = []
        guard let editor = exporting else { return }
        let downloading = !download.isEmpty
        phase = .cleaning(downloading ? "Downloading the model" : "Finishing AI edits", 0)
        let listener = AIListener { _, share in
            Task { @MainActor in
                guard case let .cleaning(was, shown) = phase else { return }
                phase = .cleaning(was, share ?? shown)
                if downloading, let share { LongDownload.progress("export model", share) }
            }
        }
        cleaner = listener
        if downloading {
            LongDownload.begin("export model", "Downloading the model") { listener.stop() }
        }
        let root = Places.root
        let guarded = Self.guarded
        if guarded { Front.shared.watch() }
        Task {
            let made = await Task.detached(priority: .userInitiated) {
                Result {
                    if downloading {
                        for feature in download {
                            try downloadPickModels(root: root, feature: feature, progress: listener)
                        }
                    } else if guarded {
                        // A matte drawn while the app is away would be
                        // kept wrong for good, and go into every export.
                        try listener.drawing {
                            try editor.sweepMattes(forExport: true, progress: listener)
                        }
                    } else {
                        try editor.sweepMattes(forExport: true, progress: listener)
                    }
                }
            }.value
            LongDownload.end("export model", done: made.isSuccess)
            await LongDownload.onScreen()
            cleaner = nil
            switch made {
            case .success:
                if downloading { cutOut(download: []) } else { write() }
            // The app left in the middle of a frame, and the one in hand
            // was not kept: make what is left, now that it is back.
            case .failure(is Front.Left):
                cutOut(download: [])
            case let .failure(error):
                giveBack()
                if listener.stopped {
                    phase = (downloading ? LongDownload.held : nil).map { .failed($0) } ?? .choosing
                } else if case let EditorError.Failed(message) = error {
                    phase = .failed(message)
                } else {
                    phase = .failed(error.localizedDescription)
                }
            }
        }
    }

    /// Write the movie off the main thread, then save it to Photos.
    private func write() {
        guard let editor = exporting else { return }
        let file = Self.file(named: name)
        let options = ExportOptions(shortSide: side, frameRate: rate, quality: quality)
        phase = .writing(0)
        let listener = ExportListener { share in
            Task { @MainActor in
                if case .writing = phase { phase = .writing(share) }
            }
        }
        self.listener = listener
        let hold = Self.guarded ? ExportHold(listener) : nil
        Task {
            let written = await Task.detached(priority: .userInitiated) {
                Result {
                    defer { listener.finish() }
                    // Not even the first frame is drawn while the app is
                    // away, as when the steps before ended there.
                    guard listener.waitToStart() else { throw CancellationError() }
                    return try editor.exportWith(
                        path: file.path(percentEncoded: false),
                        options: options,
                        progress: listener
                    )
                }
            }.value
            hold?.end()
            giveBack()
            self.listener = nil
            switch written {
            case .success:
                phase = .saving
                phase = .finished(file, await Self.saveToPhotos(file))
            case let .failure(error):
                if listener.stopped {
                    phase = .choosing
                } else if case let EditorError.Failed(message) = error {
                    phase = .failed(message)
                } else {
                    phase = .failed(error.localizedDescription)
                }
            }
        }
    }

    private func removeFile() {
        try? FileManager.default.removeItem(at: Self.folder)
    }

    private static let log = Logger(subsystem: "cutlass", category: "export")

    /// Where exports wait to be saved or shared.
    private static var folder: URL {
        Scratch.folder.appending(path: "Exports", directoryHint: .isDirectory)
    }

    /// A file in [`folder`] named after the project.
    private static func file(named name: String) -> URL {
        let kept = name.unicodeScalars.filter {
            CharacterSet.alphanumerics.contains($0) || $0 == " " || $0 == "-"
        }
        let trimmed = String(String.UnicodeScalarView(kept)).trimmingCharacters(in: .whitespaces)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder.appending(path: (trimmed.isEmpty ? "Cutlass" : trimmed) + ".mp4")
    }

    /// Add the movie to Photos, asking first.
    private static func saveToPhotos(_ file: URL) async -> InPhotos {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return .noAccess }
        #if DEBUG
        ScreenBench.beforePhotos(file)
        #endif
        do {
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetCreationRequest.forAsset().addResource(with: .video, fileURL: file, options: nil)
            }
            return .saved
        } catch {
            log.error("photos refused the movie: \(error.localizedDescription, privacy: .public)")
            return (error as? PHPhotosError)?.code == .notEnoughSpace ? .noRoom : .refused
        }
    }
}

/// Hears Rust's progress on the editor's thread. Reports only whole
/// percents, so the main thread is not woken for every frame.
///
/// Rust asks after each frame whether to go on, so this is also where an
/// export waits while it is held: the frame before is written whole, and
/// the next is not begun.
final class ExportListener: ExportProgress, @unchecked Sendable {
    private let report: @Sendable (Double) -> Void
    private let state = OSAllocatedUnfairLock(
        initialState: (
            stop: false, percent: -1, done: UInt64(0), hold: false, parked: false, over: false
        ))

    init(report: @escaping @Sendable (Double) -> Void) {
        self.report = report
    }

    nonisolated var stopped: Bool { state.withLock { $0.stop } }

    /// The frames written so far.
    nonisolated var done: UInt64 { state.withLock { $0.done } }

    /// Whether the export is waiting between two frames, or has drawn
    /// its last one.
    nonisolated var parked: Bool { state.withLock { $0.parked || $0.over } }

    /// The export returned: no frame is being drawn any more.
    nonisolated func finish() {
        state.withLock { $0.over = true }
    }

    nonisolated func stop() {
        state.withLock { $0.stop = true }
    }

    /// Make the export wait once the frame in hand is written, or let it
    /// go on.
    nonisolated func hold(_ on: Bool) {
        state.withLock { $0.hold = on }
    }

    /// Wait until a held export has stopped between two frames, for at
    /// most `limit` seconds. False when it was still drawing then.
    nonisolated func waitParked(limit: TimeInterval) -> Bool {
        let end = Date().addingTimeInterval(limit)
        while !parked {
            if Date() >= end { return false }
            Thread.sleep(forTimeInterval: 0.005)
        }
        return true
    }

    nonisolated func progress(done: UInt64, total: UInt64) -> Bool {
        let share = total == 0 ? 1 : Double(done) / Double(total)
        let percent = Int(share * 100)
        let fresh = state.withLock { state in
            let fresh = percent != state.percent
            state.percent = percent
            state.done = done
            // After the last frame the file is only closed: nothing to hold.
            if done >= total { state.over = true }
            return fresh
        }
        if fresh { report(share) }
        if done >= total { return !stopped }
        return waitHeld()
    }

    /// Before the export begins: wait while it is held, so that its first
    /// frame is not drawn away from the front either. False when it was
    /// stopped meanwhile.
    nonisolated func waitToStart() -> Bool {
        waitHeld()
    }

    /// Wait while the export is held; false once it is stopped.
    private nonisolated func waitHeld() -> Bool {
        // A suspended app's threads stop here with it, and go on from
        // here when it is in front again.
        while true {
            let (stop, hold) = state.withLock { state in
                state.parked = state.hold && !state.stop
                return (state.stop, state.hold)
            }
            if stop { return false }
            if !hold { return true }
            Thread.sleep(forTimeInterval: 0.05)
        }
    }
}

/// Holds an export between two frames while the app is not in front.
///
/// iOS refuses Metal work from the background, and a frame drawn then
/// would be written blank or stale; it also closes the hardware encoder.
/// So the export is held as soon as the app stops being active, which
/// comes before the background on a lock, a call or a switch of apps, and
/// entering the background waits a moment for the frame in hand to be
/// written. It goes on when the app is active again.
@MainActor
final class ExportHold {
    private var watching: [NSObjectProtocol] = []

    init(_ listener: ExportListener) {
        if Self.away { listener.hold(true) }
        let center = NotificationCenter.default
        let wait = Self.wait
        let watch = { (name: Notification.Name, then: @escaping @Sendable () -> Void) in
            center.addObserver(forName: name, object: nil, queue: .main) { _ in then() }
        }
        watching = [
            watch(UIApplication.willResignActiveNotification) { listener.hold(true) },
            watch(UIApplication.didEnterBackgroundNotification) {
                listener.hold(true)
                _ = listener.waitParked(limit: wait)
            },
            watch(UIApplication.didBecomeActiveNotification) { listener.hold(false) },
        ]
    }

    /// Whether the app is not in front as an export begins.
    private static var away: Bool {
        #if DEBUG
        if ExportBench.startsAway { return true }
        #endif
        return UIApplication.shared.applicationState != .active
    }

    /// The export is over: stop watching.
    func end() {
        watching.forEach(NotificationCenter.default.removeObserver)
        watching = []
    }

    /// The longest entering the background waits for the frame in hand.
    /// iOS gives that step about five seconds in all.
    private static let wait: TimeInterval = 2
}
