import SwiftUI

extension EditorModel {
    /// Ask where moving the clip's media `movedUs` of timeline right would
    /// leave it, and its frames then. Nothing is recorded.
    func slipPreview(_ clip: String, movedUs: Int64) {
        slipAsk = (clip, movedUs)
        readSlipLook()
    }

    /// The slip was let go and its clip read back.
    func endSlipPreview() {
        slipAsk = nil
        slipLook = nil
    }

    /// Slide the clip's media `movedUs` of timeline right, its linked sound
    /// with it, as one undo step.
    func slip(_ clip: String, movedUs: Int64, landed: @escaping () -> Void = {}) {
        edit {
            _ = try $0.slip(clipId: clip, movedUs: movedUs)
        } then: { _ in } read: { landed() }
    }

    private func readSlipLook() {
        guard !slipReading, let ask = slipAsk, let editor, lastHalfWidth > 0 else { return }
        slipReading = true
        let size = pixelSize
        let height = Self.filmHeight
        let at = playheadUs
        let reach = Int64(lastHalfWidth / size) * 3
        Task.detached(priority: .userInitiated) {
            let read = try? editor.slipLook(
                clipId: ask.id, movedUs: ask.movedUs, fromUs: max(at - reach, 0), toUs: at + reach,
                pixelSize: size, height: height)
            await MainActor.run {
                self.slipReading = false
                guard let now = self.slipAsk, now.id == ask.id else { return }
                if let read, size == self.pixelSize {
                    self.slipLook = (ask.id, read)
                    self.fetchThumbs()
                }
                if now != ask {
                    self.readSlipLook()
                } else if read?.tiles.contains(where: { !$0.ready }) == true {
                    // Pictures still decoding: ask again shortly.
                    Task { [weak self] in
                        try? await Task.sleep(for: .milliseconds(150))
                        guard let self, let again = self.slipAsk, again == ask else { return }
                        self.readSlipLook()
                    }
                }
            }
        }
    }

    /// Frames of its own travel that smear the picture; nil for a clip with
    /// no picture that moves.
    func moveBlur(_ clip: String) -> Double? {
        reading("moveBlur:" + clip, or: nil) { try $0.moveBlur(clipId: clip) }
    }

    func setMoveBlur(_ clip: String, _ frames: Double) {
        edit { try $0.setMoveBlur(clipId: clip, frames: frames) }
    }

    /// Whether the compound clip is drawn frameless; nil for another clip.
    func frameless(_ clip: String) -> Bool? {
        reading("frameless:" + clip, or: nil) { try $0.frameless(clipId: clip) }
    }

    func setFrameless(_ clip: String, _ on: Bool) {
        edit { try $0.setFrameless(clipId: clip, on: on) }
    }
}

/// `micros` as m:ss.t, for the source a slip shows.
func slipClock(_ micros: Int64) -> String {
    let tenths = max(micros, 0) / 100_000
    return String(format: "%d:%02d.%d", tenths / 600, tenths / 10 % 60, tenths % 10)
}

/// Slip: while it is open, a drag on the selected clip slides its footage
/// under it; the clip keeps its place and length. Each drag is one undo
/// step. It shows the stretch of the media the clip plays.
struct SlipPanel: View {
    let model: EditorModel
    let clip: Clip
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let look = model.slipLook.flatMap { $0.id == clip.id ? $0.look : nil }
        PanelFrame(title: "Slip", close: close) {
            VStack(spacing: 8) {
                Text("Drag the clip to slide its footage. It keeps its place and length.")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.7))
                    .frame(maxWidth: .infinity, alignment: .leading)
                if let look {
                    Text(range(look))
                        .font(.footnote.monospacedDigit().weight(.semibold))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .accessibilityElement()
                        .accessibilityLabel("Footage")
                        .accessibilityValue(range(look))
                        .accessibilityHint("Swipe up for later footage, down for earlier")
                        .accessibilityAdjustableAction { step($0 == .increment, look) }
                }
            }
        }
        .onAppear {
            model.pause()
            model.slipClip = clip.id
            // Read the stretch now, so the page shows it before a drag.
            model.slipPreview(clip.id, movedUs: 0)
        }
        .onDisappear {
            if model.slipClip == clip.id { model.slipClip = nil }
            model.endSlipPreview()
        }
    }

    /// One swipe with VoiceOver, which cannot drag the clip: a tenth of a
    /// second of footage, the step the page shows. Media slid right shows
    /// earlier footage, or later in a clip that plays backward.
    private func step(_ later: Bool, _ look: SlipLook) {
        guard look.lengthUs > 0 else { return }
        // Slip is told in time on the timeline, which speed stretches.
        let speed = Double(look.lengthUs) / Double(max(clip.durationUs, 1))
        let moved = Int64((Double(StripAccess.trimStepUs) / speed).rounded(.up))
        model.pause()
        let left = later != (model.clipState?.reversed ?? false)
        model.slip(clip.id, movedUs: left ? -moved : moved) {
            // The page reads the stretch the clip plays now.
            if model.slipClip == clip.id { model.slipPreview(clip.id, movedUs: 0) }
        }
    }

    private func range(_ look: SlipLook) -> String {
        let end = look.startUs + look.lengthUs
        let of = look.mediaUs > 0 ? " of \(slipClock(look.mediaUs))" : ""
        return "\(slipClock(look.startUs)) – \(slipClock(end))\(of)"
    }
}

/// Frameless: a compound clip's clips drawn straight onto the canvas
/// through its pose, so one that reaches past its frame shows uncut.
struct FramelessPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        PanelFrame(title: "Frameless", close: close) {
            if let on = model.frameless(clip) {
                VStack(spacing: 8) {
                    Toggle(isOn: Binding(get: { on }, set: { model.setFrameless(clip, $0) })) {
                        Text("Frameless").font(.footnote)
                    }
                    .tint(Palette.accent)
                    Text("Draw the clips inside straight onto the canvas, so one past the compound clip's frame shows uncut.")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.6))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                Text("Select a compound clip")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.6))
                    .frame(height: 64)
            }
        }
    }
}
