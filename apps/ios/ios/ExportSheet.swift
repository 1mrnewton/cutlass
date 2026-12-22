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
    /// The voice model's download question, while it is asked.
    @State private var question: String?

    enum Phase: Equatable {
        case choosing
        /// Cleaned sounds are made first: the step, and its share once known.
        case cleaning(String, Double?)
        /// The share of the frames written, 0 to 1.
        case writing(Double)
        case saving
        /// The file, and whether Photos took it.
        case finished(URL, saved: Bool)
        case failed(String)
    }

    private static let sides = exportSides()
    private static let rates = exportRates()

    var body: some View {
        VStack(spacing: 20) {
            header
            switch phase {
            case .choosing: choosing
            case let .cleaning(step, share): cleaning(step, share)
            case let .writing(share): writing(share)
            case .saving: writing(1)
            case let .finished(file, saved): finished(file, saved: saved)
            case let .failed(message): failed(message)
            }
        }
        .foregroundStyle(Palette.text)
        .padding(.horizontal, 20)
        .padding(.top, 16)
        .padding(.bottom, 24)
        .frame(maxHeight: .infinity, alignment: .top)
        .background(Palette.panel)
        .presentationDetents([.height(phase == .choosing ? (makeTemplate == nil ? 540 : 592) : 280)])
        .presentationDragIndicator(busy ? .hidden : .visible)
        .interactiveDismissDisabled(busy)
        .onDisappear { removeFile() }
        .alert("Download the model?", isPresented: Binding(
            get: { question != nil },
            set: { if !$0 { declineModel() } }
        )) {
            Button("Download") { clean(download: true) }
            Button("Not now", role: .cancel) { declineModel() }
        } message: {
            Text(question ?? "")
        }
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

    private func finished(_ file: URL, saved: Bool) -> some View {
        VStack(spacing: 16) {
            HStack(spacing: 8) {
                HugeIcon("saved", size: 20)
                    .foregroundStyle(saved ? Palette.accent : Palette.muted)
                Text(saved ? "Saved to Photos" : "Photos access is off. Share the movie instead.")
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
                .foregroundStyle(Palette.exportInk)
                .frame(maxWidth: .infinity)
                .frame(height: 46)
                .background(Palette.export, in: RoundedRectangle(cornerRadius: 10))
        }
    }

    static func label(_ side: UInt32) -> String {
        side >= 2160 ? "4K" : "\(side)p"
    }

    /// Take the editor for the export and see whether cleaned sounds are
    /// missing: make them first, or go straight to the frames.
    private func start() {
        // The sweep after an edit gives way: this one makes what is left.
        if model.ai?.tool == EditorModel.sweepTool { model.stopAI() }
        guard let editor = model.beginExport() else {
            dismiss()
            return
        }
        exporting = editor
        removeFile()
        phase = .cleaning("Checking the sound", nil)
        Task {
            let due = await Task.detached(priority: .userInitiated) {
                (try? editor.voiceSweepDue(forExport: true)) ?? 0
            }.value
            if due == 0 {
                write()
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
            }
        }
        cleaner = listener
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
            cleaner = nil
            switch made {
            case .success:
                if download { clean(download: false) } else { write() }
            case let .failure(error):
                giveBack()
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
        Task {
            let written = await Task.detached(priority: .userInitiated) {
                Result {
                    try editor.exportWith(
                        path: file.path(percentEncoded: false),
                        options: options,
                        progress: listener
                    )
                }
            }.value
            giveBack()
            self.listener = nil
            switch written {
            case .success:
                phase = .saving
                let saved = await Self.saveToPhotos(file)
                phase = .finished(file, saved: saved)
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
        FileManager.default.temporaryDirectory.appending(path: "Exports", directoryHint: .isDirectory)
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

    /// Add the movie to Photos, asking first. False when the person said no
    /// or Photos refused it.
    private static func saveToPhotos(_ file: URL) async -> Bool {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { return false }
        do {
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetCreationRequest.forAsset().addResource(with: .video, fileURL: file, options: nil)
            }
            return true
        } catch {
            log.error("photos refused the movie: \(error.localizedDescription, privacy: .public)")
            return false
        }
    }
}

/// Hears Rust's progress on the editor's thread. Reports only whole
/// percents, so the main thread is not woken for every frame.
final class ExportListener: ExportProgress {
    private let report: @Sendable (Double) -> Void
    private let state = OSAllocatedUnfairLock(initialState: (stop: false, percent: -1))

    init(report: @escaping @Sendable (Double) -> Void) {
        self.report = report
    }

    var stopped: Bool { state.withLock { $0.stop } }

    func stop() {
        state.withLock { $0.stop = true }
    }

    func progress(done: UInt64, total: UInt64) -> Bool {
        let share = total == 0 ? 1 : Double(done) / Double(total)
        let percent = Int(share * 100)
        let (stop, fresh) = state.withLock { state in
            let fresh = percent != state.percent
            state.percent = percent
            return (state.stop, fresh)
        }
        if fresh { report(share) }
        return !stop
    }
}
