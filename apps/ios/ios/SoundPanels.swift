import SwiftUI

extension EditorModel {
    /// The clip's own sound settings: its normalize, filled side and
    /// voice; nil for a clip that holds no sound.
    func soundOf(_ clip: String) -> ClipSoundSettings? {
        reading("sound:" + clip, or: nil) { try $0.clipSound(clipId: clip) }
    }

    /// The clip's Reduce noise, Enhance voice and Isolate voice; nil for a
    /// clip with no sound of its own.
    func voiceToolsOf(_ clip: String) -> ClipVoiceTools? {
        reading("voiceTools:" + clip, or: nil) { try $0.voiceToolsOf(clipId: clip) }
    }

    /// Bring the clip to `target` LUFS, measuring it first with the banner
    /// and a Stop, or take its normalize off with nil.
    func normalize(_ clip: String, target: Double?) {
        guard let target else {
            edit { try $0.clearNormalize(clipId: clip) }
            return
        }
        runAI("Normalize", clip: clip, needs: []) { editor, listener in
            try editor.normalize(clipId: clip, target: target, progress: listener)
            return 0
        }
    }

    /// Play one side of the clip in both ears, or each where it is.
    func setFillChannel(_ clip: String, _ side: FillSide?) {
        edit { try $0.setFillChannel(clipId: clip, side: side) }
    }

    /// Change the clip's voice, or give it its own back with nil.
    func setVoice(_ clip: String, _ voice: String?, amount: Double = 1) {
        edit { try $0.setVoice(clipId: clip, voice: voice, amount: amount) }
    }

    /// Turn Reduce noise and Enhance voice on or off for the clip. Turning
    /// one on makes the clip's cleaned sound first, after the voice
    /// model's download the first time.
    func cleanVoice(_ tool: String, clip: String, reduceNoise: Bool, enhance: Double?) {
        let on = reduceNoise || enhance != nil
        runAI(tool, clip: clip, needs: on ? [.voice] : []) { editor, listener in
            try editor.cleanVoice(
                clipId: clip, reduceNoise: reduceNoise, enhance: enhance, progress: listener)
            return 0
        }
    }

    /// What the banner calls the sweep that cleans sounds again.
    static let sweepTool = "Cleaning sound"

    /// After an edit, make the cleaned sounds that went missing, in the
    /// background with the banner's progress and Stop: a cleaned clip was
    /// trimmed longer, or its setting came from another device. Rust says
    /// what is due and leaves what failed or was stopped. Nothing is
    /// downloaded for it: without the voice model it waits for the export
    /// or the clip's own panel, which ask.
    func sweepVoices() {
        guard let editor, ai == nil, aiAsk == nil, !exporting, !askingVoiceSweep else { return }
        guard aiModelReady(root: Places.root, model: .voice) else { return }
        askingVoiceSweep = true
        Task.detached(priority: .utility) {
            let due = (try? editor.voiceSweepDue(forExport: false)) ?? 0
            await MainActor.run {
                self.askingVoiceSweep = false
                guard due > 0, self.ai == nil, self.aiAsk == nil, !self.exporting else { return }
                self.ai = AIWork(tool: Self.sweepTool, clip: "", stage: "Starting")
                let listener = self.makeAIListener()
                self.aiListener = listener
                Task.detached(priority: .utility) {
                    let swept = Result { try editor.sweepVoices(forExport: false, progress: listener) }
                    await MainActor.run {
                        self.ai = nil
                        self.aiListener = nil
                        switch swept {
                        case .success: self.reload()
                        case let .failure(error): if !listener.stopped { self.show(error) }
                        }
                    }
                }
            }
        }
    }

    /// Put the clip's voice, and the rest when kept, on clips of their own.
    func isolateVoice(_ clip: String, keepRest: Bool) {
        runAI("Isolate voice", clip: clip, needs: [.voice]) { editor, listener in
            try editor.isolateVoice(clipId: clip, keepRest: keepRest, progress: listener)
            return 0
        } done: { [weak self] _ in
            self?.say(keepRest ? "The voice and the rest are on their own clips" : "The voice is on its own clip")
        }
    }
}

/// Said in a sound panel for a clip the tool cannot change.
private struct NoSound: View {
    var text = "This clip has no sound of its own"

    var body: some View {
        Text(text)
            .font(.footnote)
            .foregroundStyle(.white.opacity(0.6))
            .multilineTextAlignment(.center)
    }
}

/// A line under a panel's control that says what it does or did.
private struct SoundNote: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.caption)
            .foregroundStyle(.white.opacity(0.6))
            .multilineTextAlignment(.center)
    }
}

/// Normalize: bring the clip to one loudness. A target measures the clip,
/// which shows here with a Stop; Off plays it as recorded.
struct NormalizePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    private static let targets = normalizeTargets()

    var body: some View {
        let _ = model.edits
        let sound = model.soundOf(clip)
        PanelFrame(title: "Normalize", close: close) {
            if let work = model.ai, work.clip == clip {
                AIProgressRow(model: model, work: work)
            } else if let sound {
                AIChoices(
                    choices: [(Double?.none, "Off")]
                        + Self.targets.map { (Double?.some($0), "\(Self.number($0)) LUFS") },
                    chosen: .some(sound.normalizeTarget)
                ) { model.normalize(clip, target: $0) }
                SoundNote(text: sound.normalizeTarget == nil
                    ? "Pick how loud the clip plays. −14 suits online video."
                    : String(format: "Gain %+.1f dB", sound.normalizeGainDb))
            } else {
                NoSound(text: "This clip holds no sound")
            }
        }
    }

    private static func number(_ value: Double) -> String {
        value == value.rounded() ? String(Int(value)) : String(format: "%.1f", value)
    }
}

/// Fill channel: one side of the clip's sound in both ears, for a
/// microphone recorded on one side only.
struct FillChannelPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let sound = model.soundOf(clip)
        PanelFrame(title: "Fill channel", close: close) {
            if let sound {
                AIChoices(
                    choices: [(FillSide?.none, "Off"), (.left, "Left"), (.right, "Right")],
                    chosen: .some(sound.fill)
                ) { model.setFillChannel(clip, $0) }
                SoundNote(text: "Plays the side you pick in both ears.")
            } else {
                NoSound(text: "This clip holds no sound")
            }
        }
    }
}

/// Voice changer: a filter or a character on the clip's sound, and how
/// much of it. Tap one and play; no model is needed.
struct VoiceChangerPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void
    @State private var amount: Double = 1

    private static let filters = voiceFilters()
    private static let characters = voiceCharacters()

    var body: some View {
        let _ = model.edits
        let sound = model.soundOf(clip)
        PanelFrame(title: "Voice changer", close: close) {
            if let sound, sound.takesVoice {
                row("Filters", [VoiceEffect(id: "", name: "None")] + Self.filters, sound)
                row("Characters", Self.characters, sound)
                if let voice = sound.voice {
                    HStack(spacing: 12) {
                        Text("Amount")
                            .font(.footnote)
                            .foregroundStyle(.white.opacity(0.7))
                            .frame(width: 64, alignment: .leading)
                        Slider(value: $amount, in: 0.05...1) { editing in
                            if !editing { model.setVoice(clip, voice, amount: amount) }
                        }
                        .tint(Palette.accent)
                        .accessibilityLabel("Amount")
                        .accessibilityValue("\(Int((amount * 100).rounded())) percent")
                        Text("\(Int((amount * 100).rounded()))%")
                            .font(.footnote.monospacedDigit())
                            .frame(width: 40, alignment: .trailing)
                    }
                }
            } else if sound != nil {
                NoSound(text: "Change the voice on the clips inside this one")
            } else {
                NoSound(text: "This clip holds no sound")
            }
        }
        .onAppear { amount = sound?.voiceAmount ?? 1 }
        .onChange(of: sound?.voiceAmount) { _, stored in
            if let stored { amount = stored }
        }
    }

    private func row(_ title: String, _ voices: [VoiceEffect], _ sound: ClipSoundSettings) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.caption).foregroundStyle(.white.opacity(0.7))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(voices, id: \.id) { voice in
                        let on = (sound.voice ?? "") == voice.id
                        Button {
                            if !on { model.setVoice(clip, voice.id.isEmpty ? nil : voice.id, amount: amount) }
                        } label: {
                            Text(voice.name)
                                .font(.footnote.weight(on ? .semibold : .regular))
                                .lineLimit(1)
                                .padding(.horizontal, 12)
                                .frame(minHeight: 34)
                                .background(
                                    on ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                                    in: RoundedRectangle(cornerRadius: 8))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 8)
                                        .strokeBorder(on ? Palette.accent : .clear))
                        }
                        .accessibilityAddTraits(on ? .isSelected : [])
                    }
                }
            }
        }
    }
}

/// What the two cleaning panels share: the job or download under way, a
/// clip with no sound of its own, and a sound that must be made again.
private struct CleanVoiceFrame<Controls: View>: View {
    let model: EditorModel
    let clip: String
    let title: String
    let note: String
    let close: () -> Void
    @ViewBuilder let controls: (ClipVoiceTools) -> Controls

    var body: some View {
        let _ = model.edits
        let tools = model.voiceToolsOf(clip)
        PanelFrame(title: title, close: close) {
            if let work = model.ai,
                work.clip == clip || work.tool == "Download" || work.tool == EditorModel.sweepTool
            {
                AIProgressRow(model: model, work: work)
            } else if let tools {
                controls(tools)
                if (tools.reduceNoise || tools.enhance != nil) && !tools.made {
                    // The sweep cleans a changed clip again by itself; this
                    // is for a sweep that failed, was stopped, or waits for
                    // the model. The clip plays its file meanwhile.
                    Button("Clean again") {
                        model.cleanVoice(
                            title, clip: clip, reduceNoise: tools.reduceNoise, enhance: tools.enhance)
                    }
                    .font(.footnote.weight(.semibold))
                    .tint(Palette.accent)
                    SoundNote(text: "This clip's cleaned sound is not made yet.")
                } else {
                    SoundNote(text: note)
                }
            } else {
                NoSound()
            }
        }
    }
}

/// Reduce noise: hum, hiss and the room taken out of the clip's sound.
/// Turning it on cleans the clip, which shows here with a Stop.
struct ReduceNoisePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        CleanVoiceFrame(
            model: model, clip: clip, title: "Reduce noise",
            note: "Takes hum, hiss and room noise out of the sound.", close: close
        ) { tools in
            AIChoices(choices: [(false, "Off"), (true, "On")], chosen: tools.reduceNoise) {
                model.cleanVoice("Reduce noise", clip: clip, reduceNoise: $0, enhance: tools.enhance)
            }
        }
    }
}

/// Enhance voice: the voice made fuller and clearer, and how strongly.
/// Turning it on, or moving the slider, cleans the clip again.
struct EnhanceVoicePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void
    @State private var intensity = enhanceVoiceDefault()

    var body: some View {
        CleanVoiceFrame(
            model: model, clip: clip, title: "Enhance voice",
            note: "Makes a voice fuller and clearer.", close: close
        ) { tools in
            AIChoices(choices: [(false, "Off"), (true, "On")], chosen: tools.enhance != nil) { on in
                model.cleanVoice(
                    "Enhance voice", clip: clip, reduceNoise: tools.reduceNoise,
                    enhance: on ? intensity : nil)
            }
            if tools.enhance != nil {
                HStack(spacing: 12) {
                    Text("Intensity")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.7))
                        .frame(width: 64, alignment: .leading)
                    Slider(value: $intensity, in: 0...100, step: 1) { editing in
                        if !editing {
                            model.cleanVoice(
                                "Enhance voice", clip: clip, reduceNoise: tools.reduceNoise,
                                enhance: intensity)
                        }
                    }
                    .tint(Palette.accent)
                    .accessibilityLabel("Intensity")
                    Text("\(Int(intensity.rounded()))")
                        .font(.footnote.monospacedDigit())
                        .frame(width: 40, alignment: .trailing)
                }
                .onAppear { intensity = tools.enhance ?? intensity }
                .onChange(of: tools.enhance) { _, stored in
                    if let stored { intensity = stored }
                }
            }
        }
    }
}

/// Isolate voice: the clip's voice on a clip of its own under it, alone or
/// with everything else on another. The clip itself goes silent, so
/// nothing is heard twice; undo brings it all back.
struct IsolateVoicePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let tools = model.voiceToolsOf(clip)
        PanelFrame(title: "Isolate voice", close: close) {
            if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else if let tools, tools.isolateRefusal.isEmpty {
                HStack(spacing: 8) {
                    choice("Voice only") { model.isolateVoice(clip, keepRest: false) }
                    choice("Voice and the rest") { model.isolateVoice(clip, keepRest: true) }
                }
                SoundNote(text: "Each lands on its own clip under this one, which goes silent.")
            } else if let tools {
                NoSound(text: tools.isolateRefusal.prefix(1).uppercased() + tools.isolateRefusal.dropFirst())
            } else {
                NoSound()
            }
        }
    }

    private func choice(_ title: String, _ act: @escaping () -> Void) -> some View {
        Button(action: act) {
            Text(title)
                .font(.footnote)
                .lineLimit(1)
                .minimumScaleFactor(0.7)
                .frame(maxWidth: .infinity, minHeight: 34)
                .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
        }
    }
}
