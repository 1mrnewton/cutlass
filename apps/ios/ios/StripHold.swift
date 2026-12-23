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
    var reorders: Bool { grab == .reorder }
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

    /// How main shows folded into squares while one of its clips is
    /// reordered.
    var squares: Squares? {
        guard case let .reorder(middle, first, place, square, step) = look.place else { return nil }
        return Squares(middle: middle, first: first, place: Int(place), side: square, step: step)
    }

    /// See `HeldPlace.reorder`.
    struct Squares {
        let middle: CGFloat
        let first: CGFloat
        let place: Int
        let side: CGFloat
        let step: CGFloat

        /// The left edge of the place at `index`.
        func left(_ index: Int) -> CGFloat { first + CGFloat(index) * step }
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

/// Moving, trimming and reordering on the strip. The strip view recognizes
/// the touch; Rust snaps, slides time or the squares and says where a drop
/// goes, and the edits here send that on.
extension EditorModel {
    /// A finger took hold of `clip`. Nothing is held when it has gone or its
    /// row is locked.
    func hold(_ clip: String, _ grab: StripGrab) {
        endHold()
        guard let start = strip.begin(clipId: clip, grab: grab, playheadUs: playheadUs) else { return }
        folding(grab) { held = HeldClip(clip: clip, grab: grab, look: start.look) }
        #if DEBUG
        if grab == .reorder { MoveBench.begin(clips: lanes.first(where: \.main)?.clips.count ?? 0) }
        #endif
        holdSnapUs = start.snapUs
        askSnap()
        // Squares taken near a side scroll before the finger moves.
        slideEdge(start.look.ticking)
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
        case let .reorder(clip, place):
            #if DEBUG
            MoveBench.end { read in
                reorder(clip, place: Int(place)) {
                    read()
                    landed()
                }
            }
            #else
            reorder(clip, place: Int(place), read: landed)
            #endif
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
        // A reorder snaps to nothing.
        guard let held, !held.reorders else { return }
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
            folding(held.grab) { self.held = nil }
            if held.trimmed != nil { endTrimPreview() }
            #if DEBUG
            // Let go in place, or taken away: nothing is read back.
            if held.reorders { MoveBench.end { _ in } }
            #endif
        }
        followSelection()
    }

    /// Main folds into squares, and out of them, at an ease. Any other clip
    /// is taken and put back at once.
    private func folding(_ grab: StripGrab, _ change: () -> Void) {
        if grab == .reorder {
            withAnimation(.easeOut(duration: 0.18), change)
        } else {
            change()
        }
    }
}
