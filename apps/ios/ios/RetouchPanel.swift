import SwiftUI

extension EditorModel {
    /// The clip's Retouch at the playhead: its skin sliders with their
    /// keyframes, and where its face search stands. Nil for a clip that is
    /// not a video or a photo, and until the first read lands.
    func retouch(_ clip: String) -> ClipRetouch? {
        let at = playheadUs
        return reading("retouch:" + clip, atPlayhead: true, or: nil) {
            try $0.retouch(clipId: clip, atUs: at)
        }
    }

    /// Set a skin slider, 0 to 1. Rust keys a keyed slider at the playhead.
    func setSkin(_ clip: String, _ key: String, _ value: Double) {
        let at = playheadUs
        edit { try $0.setSkin(clipId: clip, key: key, value: value, atUs: at) }
    }

    /// The slider's keyframe button: key it at the playhead, or take the
    /// keyframe there off.
    func toggleSkinKey(_ clip: String, _ key: String) {
        let at = playheadUs
        edit { try $0.toggleSkinKey(clipId: clip, key: key, atUs: at) }
    }

    /// Take every skin slider and its keyframes off the clip.
    func resetSkin(_ clip: String) {
        edit { try $0.resetSkin(clipId: clip) }
    }

    /// Find the clip's faces off the main thread, with the job's share and
    /// a Stop showing in the panel. The face detector downloads first, once
    /// the user agrees to it.
    func findFaces(_ clip: String) {
        runPicks("Retouch", clip: clip, feature: .retouch) { editor, listener in
            listener.stage(text: "Finding faces")
            _ = try editor.findFaces(clipId: clip, progress: listener)
        }
    }

    /// Find the faces of clips retouched somewhere else, on a computer or
    /// by the assistant, one clip after another in the background. Does
    /// nothing while the face detector is not on this phone.
    func findMissingFaces() {
        guard let editor, pickModelsReady(root: Places.root, feature: .retouch) else { return }
        Task.detached(priority: .utility) {
            let quiet = JobListener { _ in }
            var found = false
            // A search that fails ends the sweep: it is not tried again
            // until the project opens next.
            while (try? editor.findFaces(clipId: nil, progress: quiet)) == true {
                found = true
            }
            if found {
                await MainActor.run { self.reload() }
            }
        }
    }
}

/// Retouch: the eight skin sliders, one chip each with the chosen slider
/// below, its keyframe button and a Reset. The clip's faces are found
/// first, which shows here with a Stop; a clip with no face says so
/// instead of offering sliders that would do nothing.
struct RetouchPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void
    @State private var key = "skin_smooth"
    @State private var value: Double = 0
    /// The search was started from this panel once: a stopped one waits
    /// for the button.
    @State private var searched = false

    var body: some View {
        let _ = model.edits
        let retouch = model.retouch(clip)
        let current = retouch?.sliders.first { $0.key == key }
        PanelFrame(title: "Retouch", close: close) {
            if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else if let retouch {
                switch retouch.faces {
                case .faces:
                    sliders(retouch, current)
                case .noFace:
                    note(noFaceMessage())
                    if retouch.sliders.contains(where: { $0.value > 0 || $0.keyed }) {
                        Button("Reset", role: .destructive) { model.resetSkin(clip) }
                            .font(.footnote.weight(.semibold))
                    }
                case .notLooked:
                    note("Retouch finds the faces in this clip first.")
                    Button("Find faces") { model.findFaces(clip) }
                        .font(.footnote.weight(.semibold))
                        .tint(Palette.accent)
                case .noDetector:
                    note("Retouch needs the face detector, a small download.")
                    Button("Download") { model.findFaces(clip) }
                        .font(.footnote.weight(.semibold))
                        .tint(Palette.accent)
                }
            } else {
                Color.clear.frame(height: 44)
            }
        }
        .onAppear { value = current?.value ?? 0 }
        // A keyed slider moves with the playhead, and the first read lands
        // after the panel opens.
        .onChange(of: current?.value) { _, stored in
            if let stored { value = stored }
        }
        // With the detector here the search starts by itself, once.
        .onChange(of: retouch?.faces, initial: true) { _, faces in
            if faces == .notLooked, !searched, model.ai == nil {
                searched = true
                model.findFaces(clip)
            }
        }
    }

    private func note(_ text: String) -> some View {
        Text(text)
            .font(.footnote)
            .foregroundStyle(.white.opacity(0.6))
            .frame(maxWidth: .infinity, minHeight: 28)
    }

    @ViewBuilder
    private func sliders(_ retouch: ClipRetouch, _ current: SkinSliderInfo?) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(retouch.sliders, id: \.key) { slider in
                    chip(slider)
                }
            }
            .padding(.horizontal, 2)
        }
        if let current {
            HStack(spacing: 12) {
                Button { model.toggleSkinKey(clip, current.key) } label: {
                    HugeIcon("keyframe")
                        .foregroundStyle(current.keyed ? Palette.accent : .white)
                        .overlay(alignment: .topTrailing) {
                            Text(current.keyHere ? "−" : "+")
                                .font(.system(size: 11, weight: .bold))
                                .offset(x: 5, y: -5)
                        }
                }
                .accessibilityLabel(
                    current.keyHere ? "Remove \(current.label) keyframe" : "Add \(current.label) keyframe")
                Slider(value: $value, in: 0...1) { editing in
                    if !editing { model.setSkin(clip, current.key, value) }
                }
                .tint(Palette.accent)
                .accessibilityLabel(current.label)
                .accessibilityValue("\(Int((value * 100).rounded()))")
                Text("\(Int((value * 100).rounded()))")
                    .font(.footnote.monospacedDigit())
                    .frame(minWidth: 32, alignment: .trailing)
                Button("Reset") { model.resetSkin(clip) }
                    .font(.footnote.weight(.semibold))
                    .disabled(!retouch.sliders.contains { $0.value > 0 || $0.keyed })
            }
        }
    }

    private func chip(_ slider: SkinSliderInfo) -> some View {
        let chosen = slider.key == key
        return Button {
            key = slider.key
            value = slider.value
        } label: {
            VStack(spacing: 4) {
                Text("\(Int((slider.value * 100).rounded()))")
                    .font(.caption2.monospacedDigit())
                    .frame(width: 40, height: 40)
                    .background(Circle().fill(chosen ? Palette.accent.opacity(0.25) : Color(white: 0.18)))
                    .overlay {
                        Circle().strokeBorder(chosen ? Palette.accent : .clear, lineWidth: 1.5)
                    }
                    .overlay(alignment: .topTrailing) {
                        if slider.keyed { KeyDiamond() }
                    }
                Text(slider.label).font(.caption2).lineLimit(1)
            }
            .frame(width: 72)
        }
        .accessibilityLabel(slider.label)
        .accessibilityValue(slider.keyed ? "Keyframed" : "")
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }
}
