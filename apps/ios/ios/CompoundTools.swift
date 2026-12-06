import SwiftUI

extension EditorModel {
    /// How many compound clips deep the editor is: 0 on the project.
    var compoundDepth: Int {
        Int(reading("compoundDepth", or: 0) { try $0.compoundDepth() })
    }

    /// Put the clips picked with Multi-select together as one compound
    /// clip, and select it.
    func compoundPicked() {
        guard let list = picked, list.count > 0 else { return say("Pick clips to put together") }
        edit { try $0.createCompound(clipIds: list) } then: { made in
            self.picked = nil
            self.selectedClip = made
            self.say("Compound clip made")
        }
    }

    /// Edit inside the selected compound clip.
    func openCompound() {
        guard let clip = selectedClip else { return }
        pause()
        selectedClip = nil
        edit(save: false) { try $0.openCompound(clipId: clip) }
        seek(0)
    }

    /// Go back out of the open compound clip, keeping what changed inside,
    /// and select it again.
    func leaveCompound() {
        pause()
        selectedClip = nil
        edit {
            (back: try $0.closeCompound(), playhead: try? $0.playheadUs())
        } then: { left in
            if let playhead = left.playhead { self.seek(playhead) }
            self.selectedClip = left.back
        }
    }

    /// Put the selected compound clip's clips back on the timeline.
    func ungroupSelected() {
        guard let clip = selectedClip else { return }
        edit { try $0.ungroup(clipId: clip) }
        selectedClip = nil
    }
}

/// While a compound clip is open: a strip over the timeline saying so,
/// with Back to the project.
struct CompoundStrip: View {
    let model: EditorModel

    var body: some View {
        let depth = model.compoundDepth
        if depth > 0 {
            HStack(spacing: 10) {
                Button { model.leaveCompound() } label: {
                    HStack(spacing: 6) {
                        HugeIcon("leaveCompound", size: 18)
                        Text("Back")
                            .font(.footnote.weight(.semibold))
                    }
                    .padding(.horizontal, 10)
                    .frame(height: 30)
                    .background(Palette.accent.opacity(0.2), in: RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Back out of the compound clip")
                Text(depth == 1 ? "Editing inside a compound clip" : "Editing \(depth) compound clips deep")
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .lineLimit(1)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(Color(white: 0.1))
        }
    }
}
