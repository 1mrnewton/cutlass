import AVFAudio
import os
import SwiftUI
import UIKit

/// One step of Text to speech: the model's download, or the speech being
/// made, with the line being said and how far it is.
struct VoiceWork: Equatable {
    var stage: VoiceStage
    var line: UInt32 = 0
    var lines: UInt32 = 0
    var fraction: Double = 0
    /// A sample to hear, not speech for the timeline.
    var sample = false
}

/// What Text to speech waits to do once the voice model is on the phone.
enum VoiceJob: Equatable {
    /// Say this clip and place the sound.
    case make(String)
    /// Say a few words in the picked voice and play them.
    case sample
}

/// The question before the voice model's download, and the job behind it.
struct VoiceAsk: Equatable {
    let question: String
    let job: VoiceJob
}

/// Hears Rust's stages and progress on its threads and hands them to the
/// main thread. A stop is kept here for Rust to read.
final class VoiceListener: VoiceProgress, @unchecked Sendable {
    private let report: @Sendable (VoiceStage?, UInt32, UInt32, Double?) -> Void
    private let state = OSAllocatedUnfairLock(initialState: (stop: false, shown: Float(0)))

    init(report: @escaping @Sendable (VoiceStage?, UInt32, UInt32, Double?) -> Void) {
        self.report = report
    }

    var wasStopped: Bool { state.withLock { $0.stop } }

    func stop() { state.withLock { $0.stop = true } }

    nonisolated func stage(stage: VoiceStage, line: UInt32, lines: UInt32) {
        state.withLock { $0.shown = 0 }
        report(stage, line, lines, nil)
    }

    nonisolated func fraction(done: Float) {
        let fresh = state.withLock { state in
            let fresh = abs(done - state.shown) >= 0.005 || done >= 1
            if fresh { state.shown = done }
            return fresh
        }
        if fresh { report(nil, 0, 0, Double(done)) }
    }

    nonisolated func stopped() -> Bool {
        state.withLock { $0.stop }
    }
}

extension EditorModel {
    /// How many lines Text to speech would say for `clip`: one for a text
    /// clip, one per caption on a caption's list, none without words.
    func speechLineCount(_ clip: String) -> UInt32 {
        reading("speechLineCount:" + clip, or: 0) { try $0.speechLineCount(clipId: clip) }
    }

    /// Say `clip`'s words in the picked voice and place the sound under
    /// them, asking for the voice model first when it is not on the phone.
    func makeSpeech(_ clip: String) {
        startVoice(.make(clip))
    }

    /// Say a few words in the picked voice and play them.
    func sampleVoice() {
        startVoice(.sample)
    }

    /// The memory the system says this phone has; Rust decides with it
    /// whether Text to speech can run here.
    static var phoneMemory: UInt64 { ProcessInfo.processInfo.physicalMemory }

    /// Why Text to speech cannot run on this phone; empty when it can.
    func voiceRefusal() -> String {
        voiceModel(root: Places.root, memory: Self.phoneMemory).refusal
    }

    /// Take up the voice and speed used last, as the settings keep them.
    func loadVoiceChoice() {
        let kept = voiceChoice(root: Places.root)
        voicePicked = kept.voice
        voiceSpeed = Double(kept.speed)
    }

    /// Keep the voice and speed picked for the next launch.
    func keepVoiceChoice() {
        guard !voicePicked.isEmpty else { return }
        try? setVoiceChoice(
            root: Places.root,
            choice: VoiceChoice(voice: voicePicked, speed: Float(voiceSpeed)))
    }

    private func startVoice(_ job: VoiceJob) {
        if voiceWork != nil {
            say("Text to speech is already working")
            return
        }
        pause()
        voicePlayer?.stop()
        let asked = voiceModel(root: Places.root, memory: Self.phoneMemory)
        if !asked.refusal.isEmpty {
            say(asked.refusal)
            return
        }
        if !asked.ready {
            voiceAsk = VoiceAsk(question: asked.question, job: job)
            return
        }
        run(job)
    }

    /// Not now: nothing downloads and nothing is said.
    func declineVoiceModel() {
        voiceAsk = nil
    }

    /// Download the voice model with its voices, then do the job that
    /// waited for it.
    func acceptVoiceModel() {
        guard let ask = voiceAsk else { return }
        voiceAsk = nil
        voiceWork = VoiceWork(stage: .downloading, sample: ask.job == .sample)
        let listener = makeVoiceListener()
        voiceListener = listener
        let root = Places.root
        let memory = Self.phoneMemory
        LongDownload.begin(self.job("voices"), "Downloading the voice model") { listener.stop() }
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try LongDownload.fetch { try downloadVoiceModel(root: root, memory: memory, progress: listener) }
            }
            await LongDownload.end(self.job("voices"), done: result.isSuccess)
            await LongDownload.onScreen()
            await MainActor.run {
                self.voiceWork = nil
                self.voiceListener = nil
                switch result {
                case .success:
                    self.onceFree {
                        // The panel closed meanwhile: nobody waits to hear a sample.
                        if ask.job == .sample, self.voicePanels == 0 { return }
                        self.run(ask.job)
                    }
                case let .failure(error):
                    if listener.wasStopped {
                        self.say(LongDownload.stopped)
                    } else {
                        self.show(error)
                    }
                }
            }
        }
    }

    /// Stop the download or the speech. A stopped download keeps what
    /// came in.
    func stopVoice() {
        voiceListener?.stop()
    }

    /// The panel came on screen. While one is there the model stays loaded
    /// between samples.
    func openVoice() {
        voicePanels += 1
    }

    /// The panel left the screen, whichever way: its button, the selection
    /// cleared, or Home. Stop a sample that plays or is being made, and give
    /// back the model's memory, over a gigabyte. Speech for the timeline
    /// goes on, and Rust lets the model go after it.
    func closeVoice() {
        voicePanels -= 1
        guard voicePanels == 0 else { return }
        voicePlayer?.stop()
        voicePlayer = nil
        if voiceWork == nil {
            Self.letVoiceGo()
        } else if voiceWork?.sample == true, voiceWork?.stage != .downloading {
            stopVoice()
        }
    }

    /// The system wants memory back: let the voice model go, panel open or
    /// not. Rust keeps one that is speaking.
    func releaseVoiceModel() {
        if voiceWork == nil { Self.letVoiceGo() }
    }

    private static func letVoiceGo() {
        #if DEBUG
        VoiceBench.loaded = false
        #endif
        releaseVoice()
    }

    func run(_ job: VoiceJob) {
        guard let editor else { return }
        voiceWork = VoiceWork(stage: .loading, sample: job == .sample)
        let listener = makeVoiceListener()
        voiceListener = listener
        let root = Places.root
        let voice = voicePicked
        let speed = Float(voiceSpeed)
        let memory = Self.phoneMemory
        StayAwake.keep(self.job("speech"), true)
        Task.detached(priority: .userInitiated) {
            let result = Result<VoiceMade, Error> {
                switch job {
                case let .make(clip):
                    let lines = try editor.speak(
                        clipId: clip, memory: memory, voice: voice, speed: speed,
                        progress: listener)
                    try editor.save()
                    return .placed(lines)
                case .sample:
                    #if DEBUG
                    if VoiceBench.on { return .sample(try VoiceBench.sample(listener)) }
                    #endif
                    return .sample(try voiceSample(
                        root: root, memory: memory, voice: voice, speed: speed,
                        progress: listener))
                }
            }
            await MainActor.run {
                StayAwake.keep(self.job("speech"), false)
                self.voiceWork = nil
                self.voiceListener = nil
                // A sample leaves the model loaded for the next one, but the
                // panel that would ask is gone.
                let left = job == .sample && self.voicePanels == 0
                if left { Self.letVoiceGo() }
                switch result {
                case let .success(.placed(lines)):
                    self.reload()
                    self.say(lines == 1
                        ? "The speech is on the timeline"
                        : "\(lines) lines of speech are on the timeline")
                case let .success(.sample(file)):
                    if !left { self.play(sample: file) }
                case let .failure(error):
                    if case let EditorError.Failed(message) = error, message == "stopped" { return }
                    self.show(error)
                }
            }
        }
    }

    private func play(sample file: String) {
        do {
            let player = try AVAudioPlayer(contentsOf: URL(fileURLWithPath: file))
            voicePlayer = player
            player.play()
        } catch {
            say("The sample could not be played")
        }
    }

    private func makeVoiceListener() -> VoiceListener {
        VoiceListener { [weak self] stage, line, lines, fraction in
            Task { @MainActor in
                guard let self, var now = self.voiceWork else { return }
                if let stage {
                    now.stage = stage
                    now.line = line
                    now.lines = lines
                    if stage != .speaking { now.fraction = 0 }
                }
                if let fraction {
                    now.fraction = fraction
                    LongDownload.progress(self.job("voices"), fraction)
                }
                self.voiceWork = now
            }
        }
    }
}

/// What a Text to speech job gave back.
private enum VoiceMade {
    case placed(UInt32)
    case sample(String)
}

extension VoiceWork {
    /// The step in words.
    var title: String {
        switch stage {
        case .downloading: "Downloading the voice model"
        case .loading: "Loading the voice model"
        case .speaking:
            if sample {
                "Making the sample"
            } else if lines > 1 {
                "Making line \(line) of \(lines)"
            } else {
                "Making the speech"
            }
        }
    }

    /// The step has a share done to show.
    var measured: Bool { stage == .downloading || stage == .speaking }
}

/// Text to speech: a voice with a sample to hear, a speed, and Make, which
/// says the clip's words (every caption on a caption's list) on this phone
/// and places the sound under them as one undo step. The first time, the
/// voice model downloads after its question. A phone with too little
/// memory is told so and offered nothing. The voice and speed picked are
/// kept for the next launch.
struct TextToSpeechPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    @State private var voiceList: [VoiceCard] = []
    @State private var refusal = ""
    private static let speeds = speechSpeeds()

    var body: some View {
        let _ = model.edits
        let lines = model.speechLineCount(clip)
        PanelFrame(title: "Text to speech", close: close) {
            VStack(alignment: .leading, spacing: 12) {
                if !refusal.isEmpty {
                    Text(refusal)
                        .font(.footnote)
                        .foregroundStyle(Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                } else if lines == 0 {
                    Text("This clip has no words to say.")
                        .font(.footnote)
                        .foregroundStyle(Palette.muted)
                } else if let work = model.voiceWork {
                    working(work)
                } else {
                    Text(lines > 1
                        ? "Says every caption on this list, each from its own start, on audio rows under them."
                        : "Says this clip's words from its start, on an audio row under it.")
                        .font(.footnote)
                        .foregroundStyle(Palette.muted)
                        .fixedSize(horizontal: false, vertical: true)
                    voiceRow
                    speed
                    actions(lines)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .onDisappear { model.closeVoice() }
        .onAppear {
            model.openVoice()
            voiceList = voices()
            refusal = model.voiceRefusal()
            if model.voiceWork == nil { model.loadVoiceChoice() }
        }
        .alert("Download the voice model?", isPresented: Binding(
            get: { model.voiceAsk != nil },
            set: { if !$0 { model.declineVoiceModel() } }
        )) {
            Button(Connection.now.download) { model.acceptVoiceModel() }
            Button("Not now", role: .cancel) { model.declineVoiceModel() }
        } message: {
            Text(Connection.now.asking(model.voiceAsk?.question ?? ""))
        }
    }

    private var picked: String {
        model.voicePicked.isEmpty ? (voiceList.first?.id ?? "") : model.voicePicked
    }

    private var voiceRow: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(voiceList, id: \.id) { voice in
                    let chosen = voice.id == picked
                    Button {
                        model.voicePicked = voice.id
                        model.keepVoiceChoice()
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(voice.name)
                                .font(.footnote.weight(chosen ? .semibold : .regular))
                            Text("\(voice.accent) \(voice.kind.lowercased())")
                                .font(.caption2)
                                .foregroundStyle(Palette.muted)
                        }
                        .padding(.horizontal, 12)
                        .frame(minHeight: 44)
                        .background(
                            chosen ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                            in: RoundedRectangle(cornerRadius: 8))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .strokeBorder(chosen ? Palette.accent : .clear))
                    }
                    .accessibilityLabel("\(voice.name), \(voice.accent) \(voice.kind.lowercased())")
                    .accessibilityAddTraits(chosen ? .isSelected : [])
                }
            }
        }
    }

    private var speed: some View {
        HStack(spacing: 12) {
            Text("Speed").font(.footnote).foregroundStyle(Palette.muted)
            Slider(
                value: Binding(get: { model.voiceSpeed }, set: { model.voiceSpeed = ($0 * 10).rounded() / 10 }),
                in: Double(Self.speeds.slowest)...Double(Self.speeds.fastest),
                onEditingChanged: { moving in if !moving { model.keepVoiceChoice() } }
            )
            .tint(Palette.accent)
            .accessibilityLabel("Speed")
            .accessibilityValue(String(format: "%.1fx", model.voiceSpeed))
            Text(String(format: "%.1fx", model.voiceSpeed))
                .font(.footnote.monospacedDigit())
                .frame(minWidth: 40, alignment: .trailing)
        }
    }

    private func actions(_ lines: UInt32) -> some View {
        HStack(spacing: 10) {
            Button { model.sampleVoice() } label: {
                Text("Preview")
                    .font(.footnote.weight(.medium))
                    .frame(maxWidth: .infinity, minHeight: 40)
                    .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
            }
            .accessibilityHint("Hear a few words in this voice")
            Button { model.makeSpeech(clip) } label: {
                Text(lines > 1 ? "Make \(lines) lines" : "Make")
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(Palette.buttonInk)
                    .frame(maxWidth: .infinity, minHeight: 40)
                    .background(Palette.button, in: RoundedRectangle(cornerRadius: 8))
            }
            .accessibilityHint("Make the speech on this phone and place it on the timeline")
        }
    }

    private func working(_ work: VoiceWork) -> some View {
        VStack(spacing: 8) {
            if work.measured {
                Text("\(work.title)… \(Int((work.fraction * 100).rounded()))%")
                    .font(.footnote.monospacedDigit())
                ProgressView(value: work.fraction).tint(Palette.accent)
            } else {
                Text(work.title + "…").font(.footnote)
                ProgressView().tint(.white)
            }
            Button("Stop", role: .destructive) { model.stopVoice() }
                .font(.footnote.weight(.semibold))
        }
        .frame(maxWidth: .infinity)
    }
}

/// What Text to speech is doing, with a Stop, while its panel is closed.
struct VoiceBanner: View {
    let model: EditorModel

    var body: some View {
        if let work = model.voiceWork {
            HStack(spacing: 10) {
                ProgressView().tint(.black).controlSize(.small)
                VStack(alignment: .leading, spacing: 2) {
                    Text(work.title)
                        .font(.footnote.weight(.medium))
                        .lineLimit(1)
                    if work.measured {
                        ProgressView(value: work.fraction).tint(.black)
                            .frame(width: 160)
                    }
                }
                Button("Stop") { model.stopVoice() }
                    .font(.footnote.weight(.semibold))
            }
            .foregroundStyle(.black)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.white, in: Capsule())
            .padding(.top, 8)
            .transition(.move(edge: .top).combined(with: .opacity))
            .accessibilityElement(children: .combine)
        }
    }
}
