import SwiftUI

/// A clip or edge held on the timeline strip, or let go and not yet read
/// back from the project. Rust says how it shows.
struct HeldClip: Equatable {
    let clip: String
    let grab: StripGrab
    var look: HeldLook
    /// The finger lifted: it stays where it was left until it is read back,
    /// so it does not jump back.
    var letGo = false

    var moves: Bool { grab == .move }
    /// Whether a trim takes the start edge.
    var startEdge: Bool { grab == .trimStart }

    /// How far a moved clip shows from its place.
    var offset: CGSize {
        guard case let .move(x, y, _) = look.place else { return .zero }
        return CGSize(width: x, height: y)
    }

    /// The middle of the gap where a moved clip would open a row, down from
    /// the top of main.
    var opensY: CGFloat? {
        guard case let .move(_, _, opensY) = look.place else { return nil }
        return opensY.map { CGFloat($0) }
    }

    /// How a trimmed clip shows, and what goes with its edge.
    var trimmed: Trimmed? {
        guard case let .trim(cut, width, shownUs, push, lead, _) = look.place else { return nil }
        return Trimmed(cut: cut, width: width, shownUs: shownUs, push: push, lead: lead)
    }

    /// See `HeldPlace.trim`.
    struct Trimmed {
        let cut: CGFloat
        let width: CGFloat
        let shownUs: Int64
        let push: CGFloat
        let lead: CGFloat
    }
}

/// Moving and trimming on the strip. The strip view recognizes the touch;
/// Rust snaps, slides time and says where a drop goes, and the edits here
/// send that on.
extension EditorModel {
    /// A finger took hold of `clip`. Nothing is held when it has gone or its
    /// row is locked.
    func hold(_ clip: String, _ grab: StripGrab) {
        endHold()
        guard let start = strip.begin(clipId: clip, grab: grab, playheadUs: playheadUs) else { return }
        held = HeldClip(clip: clip, grab: grab, look: start.look)
        holdSnapUs = start.snapUs
        askSnap()
    }

    /// The finger has gone by `travel` since it took the clip, and is `x`
    /// points into the strip.
    func dragHeld(by travel: CGSize, x: CGFloat) {
        guard let held, !held.letGo else { return }
        show(strip.drag(dx: travel.width, dy: travel.height, x: x, playheadUs: playheadUs))
    }

    /// Time moved, or the zoom changed, and the finger did not.
    func lookHeld() {
        guard held != nil else { return }
        show(strip.look(playheadUs: playheadUs))
    }

    /// The finger lifted after going by `travel`: record what Rust says.
    func dropHeld(by travel: CGSize) {
        guard let held, !held.letGo else { return }
        let drag = held.look.drag
        let landed = { [weak self] in
            // Not when the clip has been taken again since.
            guard let self, strip.landed(drag: drag) else { return }
            endHold()
        }
        let dropped = strip.dropHeld(dx: travel.width, dy: travel.height, playheadUs: playheadUs)
        self.held?.letGo = true
        lookHeld()
        switch dropped {
        case .nothing:
            endHold()
        case let .move(clip, spot, startUs, snapUs):
            moveClip(clip, to: spot, startUs: startUs, snapUs: snapUs, landed: landed)
        case let .trim(clip, startEdge, timeUs, snapUs):
            trim(clip, startEdge: startEdge, timeUs: timeUs, snapUs: snapUs, landed: landed)
        }
    }

    /// The system took the touch away: the clip goes back and nothing is
    /// recorded. One already let go still waits to be read back.
    func cancelHeld() {
        guard let held, !held.letGo else { return }
        strip.cancel()
        endHold()
    }

    /// The lanes were read again. A clip still under the finger lost its
    /// snapping, which was read for the lanes before.
    func heldLanesChanged() {
        guard let held, !held.letGo else { return }
        lookHeld()
        askSnap()
    }

    /// Ask for the held clip's snapping. Until it comes the clip follows the
    /// finger, and Rust drops an answer for an earlier drag.
    private func askSnap() {
        guard let held else { return }
        let edge: Bool? = held.moves ? nil : held.startEdge
        dragSnap(held.clip, edge: edge, snapUs: holdSnapUs) { [weak self] snap in
            guard let self,
                let look = strip.giveSnap(drag: held.look.drag, snap: snap, playheadUs: playheadUs)
            else { return }
            show(look)
        }
    }

    /// Show the held clip as Rust says: `nil` when it has gone.
    private func show(_ look: HeldLook?) {
        guard let look else { return endHold() }
        guard let held else { return }
        if held.look != look { self.held?.look = look }
        slideEdge(look.ticking)
        if case let .trim(_, _, _, _, _, edgeUs) = look.place, !held.letGo {
            trimPreview(held.clip, startEdge: held.startEdge, timeUs: edgeUs)
        }
    }

    /// Nothing is held any more: the clip rests in its row, and the rows
    /// kept for it follow the selection again.
    private func endHold() {
        slideEdge(false)
        if let held {
            self.held = nil
            if !held.moves { endTrimPreview() }
        }
        followSelection()
    }
}
