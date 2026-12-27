import os
import SwiftUI
import UIKit

/// One step of hearing speech; `fraction` is how much has downloaded.
struct SpeechWork: Equatable {
    var stage: SpeechStage
    var fraction: Double?
}

/// Hears Rust's stages and download share on its threads, and hands them
/// to the main thread. A stop is kept here for Rust to read.
final class SpeechListener: SpeechProgress, @unchecked Sendable {
    private let report: @Sendable (SpeechStage?, Double?) -> Void
    private let state = OSAllocatedUnfairLock(initialState: (stop: false, shown: Float(0)))

    init(report: @escaping @Sendable (SpeechStage?, Double?) -> Void) {
        self.report = report
    }

    var stopped: Bool { state.withLock { $0.stop } }

    func stop() { state.withLock { $0.stop = true } }

    nonisolated func stage(stage: SpeechStage) {
        report(stage, nil)
    }

    nonisolated func fraction(done: Float) -> Bool {
        let (stop, fresh) = state.withLock { state in
            let fresh = done - state.shown >= 0.002 || done >= 1
            if fresh { state.shown = done }
            return (state.stop, fresh)
        }
        if fresh { report(nil, Double(done)) }
        return !stop
    }
}

extension EditorModel {
    /// Hear the chosen clip's speech into captions, asking for the model
    /// first when it is not on the phone.
    func autoCaptions() {
        if speech != nil {
            say("Captions are already on their way")
            return
        }
        guard let clip = captionTarget else {
            say("Add a video or sound with speech first")
            return
        }
        pause()
        let chosen = chosenSpeechModel
        if !chosen.ready || !chosen.speedup.isEmpty {
            // Missing, or here without its faster encoder: ask first.
            speechClip = clip.id
            askSpeechModel = true
            return
        }
        transcribe(clip.id)
    }

    /// The speech model the settings choose, and whether it is on the
    /// phone: Parakeet until another is picked.
    var chosenSpeechModel: SpeechModelCard {
        Built.speechRead()
        let root = Places.root
        let models = speechModels(root: root)
        let choice = speechChoice(root: root)
        return models.first { $0.id == choice.model } ?? models[0]
    }

    /// The selected video or sound, else the main clip under the playhead,
    /// else the first main clip.
    private var captionTarget: Clip? {
        let heard = lanes.filter { $0.kind == .video || $0.kind == .audio }
        if let chosen = selection, heard.contains(where: { $0.clips.contains { $0.id == chosen.id } }) {
            return chosen
        }
        return clipUnderPlayhead ?? lanes.first(where: \.main)?.clips.first
    }

    /// Rust's question before the chosen model's download, with its size
    /// and license: the faster encoder's when only that is missing.
    var speechQuestion: String {
        let chosen = chosenSpeechModel
        return chosen.ready ? chosen.speedup : chosen.question
    }

    /// The title over `speechQuestion`.
    var speechTitle: String {
        chosenSpeechModel.ready ? "Download the faster speech encoder?" : "Download the speech model?"
    }

    /// Not now. For the faster encoder the no is kept and the clip is
    /// heard on the encoder the phone has.
    func declineSpeechModel() {
        askSpeechModel = false
        let chosen = chosenSpeechModel
        guard chosen.ready, let clip = speechClip else {
            speechClip = nil
            return
        }
        speechClip = nil
        do {
            try declineSpeechSpeedup(root: Places.root, model: chosen.id)
        } catch {
            show(error)
        }
        transcribe(clip)
    }

    /// Download the model, then hear the clip that waited for it.
    func acceptSpeechModel() {
        askSpeechModel = false
        guard let clip = speechClip else { return }
        speechClip = nil
        speech = SpeechWork(stage: .downloading, fraction: 0)
        let listener = makeSpeechListener()
        speechListener = listener
        LongDownload.begin(self.job("speech model"), "Downloading the speech model") { listener.stop() }
        let root = Places.root
        let wanted = chosenSpeechModel.id
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try LongDownload.fetch { try downloadSpeechModelOf(root: root, model: wanted, progress: listener) }
            }
            await LongDownload.end(self.job("speech model"), done: result.isSuccess)
            await LongDownload.onScreen()
            await MainActor.run {
                self.speech = nil
                self.speechListener = nil
                switch result {
                case .success: self.onceFree { self.transcribe(clip) }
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

    /// Stop the download; what came in is kept.
    func stopSpeech() {
        speechListener?.stop()
    }

    private func transcribe(_ clip: String) {
        guard let editor else { return }
        speech = SpeechWork(stage: .loading)
        let listener = makeSpeechListener()
        speechListener = listener
        StayAwake.keep(self.job("captions"), true)
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try editor.transcribe(clipId: clip, progress: listener)
                try editor.save()
            }
            await MainActor.run {
                StayAwake.keep(self.job("captions"), false)
                self.speech = nil
                self.speechListener = nil
                switch result {
                case .success:
                    self.reload()
                    self.say("Captions added")
                case let .failure(error): self.show(error)
                }
            }
        }
    }

    private func makeSpeechListener() -> SpeechListener {
        SpeechListener { [weak self] stage, fraction in
            Task { @MainActor in
                guard let self, var now = self.speech else { return }
                if let stage, stage != now.stage { now = SpeechWork(stage: stage) }
                if let fraction, now.stage == .downloading {
                    now.fraction = fraction
                    LongDownload.progress(self.job("speech model"), fraction)
                }
                self.speech = now
            }
        }
    }
}

/// What hearing speech is doing, with the download's share and a Stop
/// while it downloads.
struct SpeechBanner: View {
    let model: EditorModel

    var body: some View {
        if let work = model.speech {
            HStack(spacing: 10) {
                ProgressView().tint(.black).controlSize(.small)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title(work.stage))
                        .font(.footnote.weight(.medium))
                    if let fraction = work.fraction, work.stage == .downloading {
                        ProgressView(value: fraction).tint(.black)
                            .frame(width: 140)
                    }
                }
                if work.stage == .downloading {
                    Button("Stop") { model.stopSpeech() }
                        .font(.footnote.weight(.semibold))
                }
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

    private func title(_ stage: SpeechStage) -> String {
        switch stage {
        case .downloading: "Downloading the speech model"
        case .preparing: "Preparing the speech model"
        case .loading: "Loading the speech model"
        case .readyingOnDevice: "Getting the speech model ready on this device, the first time only"
        case .listening: "Listening for speech"
        }
    }
}
