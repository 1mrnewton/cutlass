import SwiftUI

extension EditorModel {
    /// What the effect clip runs over, and the overlays at the playhead it
    /// could run over instead; nil when it is not an effect clip.
    func effectAims(_ clip: String) -> EffectAims? {
        let at = playheadUs
        return reading("effectAims:" + clip, atPlayhead: true, or: nil) {
            try $0.effectAims(effectId: clip, atUs: at)
        }
    }

    /// Run the effect clip over `target`, as one undo step.
    func aimEffect(_ clip: String, _ target: EffectTarget) {
        pause()
        edit { try $0.aimEffect(effectId: clip, target: target) }
    }
}

/// An effect clip's Applies to: one tile for every video, one for the main
/// video and one for each overlay at the playhead. A tap aims the effect
/// there at once; the framed tile is what it runs over now. Over the main
/// video, an overlay stays on top of the effect.
struct EffectTargetPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let _ = model.playheadUs
        PanelFrame(title: "Applies to", close: close) {
            if let aims = model.effectAims(clip) {
                VStack(alignment: .leading, spacing: 10) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 10) {
                            tile("All videos", icon: "layers", target: .allVideos, aims)
                            tile("Main video", icon: "video", target: .mainVideo, aims)
                            ForEach(aims.clips, id: \.clipId) { overlay in
                                tile(
                                    overlay.name.isEmpty ? "Overlay" : overlay.name,
                                    icon: "media",
                                    target: .clip(clipId: overlay.clipId),
                                    aims)
                            }
                        }
                    }
                    Text(note(aims))
                        .font(.caption2)
                        .foregroundStyle(.white.opacity(0.55))
                }
            } else {
                Text("Select an effect clip to choose what it applies to")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.6))
                    .frame(height: 64)
            }
        }
    }

    private func tile(
        _ title: String, icon: String, target: EffectTarget, _ aims: EffectAims
    ) -> some View {
        let chosen = aims.current == target
        return Button {
            if !chosen { model.aimEffect(clip, target) }
        } label: {
            VStack(spacing: 6) {
                HugeIcon(icon, size: 24)
                    .frame(width: 64, height: 48)
                    .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .strokeBorder(chosen ? Palette.accent : .clear, lineWidth: 2)
                    }
                Text(title)
                    .font(.caption2)
                    .lineLimit(1)
                    .frame(width: 72)
            }
            .foregroundStyle(chosen ? Palette.accent : .white)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    private func note(_ aims: EffectAims) -> String {
        switch aims.current {
        case .allVideos: "Runs over the main video and every overlay under it"
        case .mainVideo: "Runs over the main video; overlays stay on top"
        case .clip: "Runs over one overlay alone, and moves with it"
        }
    }
}
