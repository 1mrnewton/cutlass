import SwiftUI

/// What VoiceOver is given for the timeline strip, whose clips are drawn
/// and held by gestures it cannot make: each clip is a button that selects
/// it, with actions that move it; the selected clip's grips and the
/// playhead take a swipe up or down.
struct ClipAccess: ViewModifier {
    let model: EditorModel
    let clip: Clip
    let lane: Lane
    let selected: Bool
    /// What a tap on the clip does.
    let tap: () -> Void

    func body(content: Content) -> some View {
        // Its place on the row: starts are compared first, as that is quick.
        let place = lane.clips.firstIndex { $0.startUs == clip.startUs && $0.id == clip.id } ?? 0
        content
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(clip.name.isEmpty ? kind : "\(kind), \(clip.name)")
            .accessibilityValue("\(StripAccess.seconds(clip.durationUs)), \(place + 1) of \(lane.clips.count)")
            .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
            .accessibilityAction(.default, tap)
            .accessibilityActions {
                if !lane.locked, model.picked == nil {
                    if !lane.main {
                        Button("Move to playhead") { model.moveToPlayhead(clip.id) }
                    } else {
                        if place > 0 {
                            Button("Move earlier") { moveOnMain(to: place - 1) }
                        }
                        if place + 1 < lane.clips.count {
                            Button("Move later") { moveOnMain(to: place + 1) }
                        }
                    }
                }
            }
    }

    private func moveOnMain(to place: Int) {
        model.pause()
        model.reorder(clip.id, place: place)
    }

    private var kind: String {
        switch lane.kind {
        case .video: "Clip"
        case .audio: "Sound"
        case .text: "Text"
        case .sticker: "Sticker"
        case .effect: "Effect"
        case .filter: "Filter"
        case .adjust: "Adjustment"
        case .other: "Item"
        }
    }
}

/// A trim grip that takes a swipe: up makes the clip longer at that edge by
/// a tenth of a second, the step its length shows, and down shorter.
struct GripAccess: ViewModifier {
    let model: EditorModel
    let clip: Clip
    let startEdge: Bool

    func body(content: Content) -> some View {
        content
            .accessibilityElement()
            .accessibilityLabel(startEdge ? "Trim start" : "Trim end")
            .accessibilityValue(StripAccess.seconds(clip.durationUs))
            .accessibilityHint("Swipe up for a longer clip, down for a shorter one")
            .accessibilityAdjustableAction { direction in
                let longer = direction == .increment
                let edge = startEdge ? clip.startUs : clip.endUs
                model.pause()
                model.trim(
                    clip.id, startEdge: startEdge,
                    timeUs: edge + (longer == startEdge ? -StripAccess.trimStepUs : StripAccess.trimStepUs),
                    snapUs: 0)
            }
    }
}

/// The playhead, moved a second by a swipe. A view of its own, as it reads
/// the playhead, which changes on every step of play.
struct PlayheadAccess: View {
    let model: EditorModel

    var body: some View {
        Color.clear
            .allowsHitTesting(false)
            .accessibilityElement()
            .accessibilityLabel("Playhead")
            .accessibilityValue("\(clock(timeUs: model.playheadUs)) of \(clock(timeUs: model.durationUs))")
            .accessibilityHint("Swipe up or down to move a second")
            .accessibilityAdjustableAction { direction in
                model.stopCoast()
                model.pause()
                model.seek(model.playheadUs + (direction == .increment ? 1_000_000 : -1_000_000))
            }
    }
}

enum StripAccess {
    static let trimStepUs: Int64 = 100_000

    static func seconds(_ us: Int64) -> String {
        String(format: "%.1f seconds", Double(us) / 1_000_000)
    }
}

extension EditorModel {
    /// Move `clip`, which is not on main, along its own row to the playhead.
    func moveToPlayhead(_ clip: String) {
        guard let row = lanes.firstIndex(where: { $0.clips.contains { $0.id == clip } }) else { return }
        pause()
        let at = playheadUs
        edit {
            _ = try $0.moveClip(
                clipId: clip, row: UInt32(row), between: false, startUs: at, snapUs: 0, playheadUs: at)
        }
    }
}
