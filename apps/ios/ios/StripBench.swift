#if DEBUG
import QuartzCore
import SwiftUI

/// The strip's part of the bench: a main clip held still near a side, main
/// reordered, an overlay moved, both edges trimmed, and the zoom.
///
/// Android's bench sends touches into its window. An iPhone app cannot, so
/// this gives the model what the strip's gestures give it, once a frame. The
/// recognizing itself is not timed. Each edit is undone after it.
extension Bench {
    static func strip(_ model: EditorModel) async {
        let parts: [(String, (EditorModel) async -> Void)] = [
            ("still", still), ("reorder", reorder), ("overlay-move", overlayMove),
            ("trim", trim), ("zoom", zoom),
        ]
        for (name, part) in parts where runs(name) {
            model.pause()
            model.selectedClip = nil
            await part(model)
        }
    }

    /// A main clip that shows only at the right side is held there, and the
    /// finger does not move: the squares have to scroll under it all the same.
    private static func still(_ model: EditorModel) async {
        // Its start stands this far before the playhead's right half ends.
        let ahead = Int64((model.lastHalfWidth - 40) / model.pixelSize)
        guard let clip = main(model)?.dropLast().first(where: { $0.startUs >= ahead }) else {
            return skip("still", "no main clip with others after it can show at the side")
        }
        model.seek(clip.startUs - ahead)
        await wait(800)
        await holding("still", model, clip.id, .reorder) {
            let from = model.held?.squares?.place
            await wait(3_000)
            let to = model.held?.squares?.place
            print("BENCH still: from place \(from ?? -1) to \(to ?? -1) with no finger move"
                + (from == to ? " (WARNING the squares did not scroll)" : ""))
            return .zero
        }
    }

    /// Main's second clip goes three places right.
    private static func reorder(_ model: EditorModel) async {
        guard let clips = main(model), clips.count > 4 else { return skip("reorder", "under five main clips") }
        await center(model, clips[1])
        await holding("reorder", model, clips[1].id, .reorder) {
            guard let step = model.held?.squares?.step else { return .zero }
            return await glide(model, for: 1, to: CGSize(width: step * 3, height: 0))
        }
    }

    /// An overlay goes along its row, then along and down a row.
    private static func overlayMove(_ model: EditorModel) async {
        for down in [0.0, 56] {
            let overlays = model.lanes.filter { !$0.main && !$0.locked && $0.kind == .video }
            guard let clip = overlays.first?.clips.first else { return skip("overlay-move", "no overlay") }
            await center(model, clip)
            await holding("overlay-move", model, clip.id, .move) {
                let along = await glide(model, for: 0.8, to: CGSize(width: 90, height: 0))
                return await glide(model, for: 0.6, from: along, to: CGSize(width: 90, height: down))
            }
        }
    }

    /// Each edge of a main clip goes 60 points in and half the way back.
    private static func trim(_ model: EditorModel) async {
        for (grab, inward) in [(StripGrab.trimEnd, -1.0), (.trimStart, 1.0)] {
            guard let clips = main(model), let clip = clips.dropFirst(2).first ?? clips.first else {
                return skip("trim", "no main clip")
            }
            await center(model, clip)
            model.selectedClip = clip.id
            await wait(500)
            await holding("trim", model, clip.id, grab) {
                let far = await glide(model, for: 0.8, to: CGSize(width: inward * 60, height: 0))
                return await glide(model, for: 0.5, from: far, to: CGSize(width: inward * 30, height: 0))
            }
        }
    }

    /// Two fingers spread to three times as far apart, then back past where
    /// they began. The zoom is put back after.
    private static func zoom(_ model: EditorModel) async {
        let size = model.pixelSize
        let width = model.lastHalfWidth * 2
        model.seek(model.durationUs / 2)
        await wait(800)
        let timed = Timed()
        var widest = size
        await frames(for: 1) { part in
            model.zoom(from: size, by: 1 + 2 * part, width: width)
            widest = max(widest, model.pixelSize)
        }
        await frames(for: 1) { part in
            widest = max(widest, model.pixelSize)
            model.zoom(from: size, by: 3 - 2.6 * part, width: width)
        }
        await wait(1_000)
        timed.stop("zoom")
        print(String(format: "BENCH zoom: %.1f points a second, out to %.1f, back to %.1f",
                     size * 1e6, widest * 1e6, model.pixelSize * 1e6)
            + (widest == size ? " (WARNING it did not zoom)" : ""))
        model.zoom(from: size, by: 1, width: width)
        await wait(500)
    }

    // MARK: Helpers

    /// Take hold of `clip`, move the finger with `drag`, which gives how far
    /// it has gone, and let go there. Times it all, to a second after the
    /// project was read again. Then undo it.
    private static func holding(
        _ name: String, _ model: EditorModel, _ clip: String, _ grab: StripGrab,
        _ drag: () async -> CGSize
    ) async {
        let before = model.lanes
        let timed = Timed()
        model.hold(clip, grab)
        guard model.held != nil else {
            timed.stop(name)
            return skip(name, "the clip was not held")
        }
        await wait(150)
        let travel = await drag()
        await wait(100)
        let lifted = CACurrentMediaTime()
        let edits = model.edits
        model.dropHeld(by: travel)
        if model.held == nil {
            print("BENCH \(name): WARNING nothing to record")
        } else if await read(model, after: edits) {
            print(String(format: "BENCH %@ read back %.1f ms after release", name,
                         (CACurrentMediaTime() - lifted) * 1000))
        } else {
            print("BENCH \(name): WARNING not read back in 5 s")
        }
        await wait(1_000)
        timed.stop(name)
        guard model.lanes != before else { return }
        let changed = model.edits
        model.undo()
        _ = await read(model, after: changed)
        if model.lanes != before { print("BENCH \(name): WARNING undo did not put the rows back") }
    }

    /// The finger, which took the clip in the middle of the strip, goes from
    /// `start` to `end`. Gives `end`.
    private static func glide(
        _ model: EditorModel, for seconds: Double, from start: CGSize = .zero, to end: CGSize
    ) async -> CGSize {
        await frames(for: seconds) { part in
            let by = CGSize(
                width: start.width + (end.width - start.width) * part,
                height: start.height + (end.height - start.height) * part)
            model.dragHeld(by: by, x: model.lastHalfWidth + by.width)
        }
        return end
    }

    /// Call `move` about once a frame with how much of `seconds` has gone,
    /// ending on 1.
    private static func frames(for seconds: Double, _ move: (Double) -> Void) async {
        let started = CACurrentMediaTime()
        var part = 0.0
        while part < 1 {
            await wait(16)
            part = min((CACurrentMediaTime() - started) / seconds, 1)
            move(part)
        }
    }

    /// Whether the project is read again within five seconds.
    private static func read(_ model: EditorModel, after edits: Int) async -> Bool {
        let until = CACurrentMediaTime() + 5
        while model.edits == edits {
            guard CACurrentMediaTime() < until else { return false }
            await wait(2)
        }
        return true
    }

    private static func main(_ model: EditorModel) -> [Clip]? {
        model.lanes.first(where: \.main)?.clips
    }

    private static func center(_ model: EditorModel, _ clip: Clip) async {
        model.seek(clip.startUs + clip.durationUs / 2)
        await wait(800)
    }

    private static func wait(_ milliseconds: Int) async {
        try? await Task.sleep(for: .milliseconds(milliseconds))
    }

    private static func skip(_ name: String, _ why: String) {
        print("BENCH \(name): WARNING not run, \(why)")
    }

    /// The screen's refreshes and the main thread's late answers.
    @MainActor
    private struct Timed {
        let refreshes = Refreshes()
        let watch = MainWatch()

        func stop(_ name: String) {
            refreshes.stop()
            Bench.report(name, refreshes)
            print("BENCH \(name) main thread late (ms at s): " + watch.stop()
                .map { String(format: "%.0f@%.2f", $0.late * 1000, $0.at) }.joined(separator: " "))
        }
    }
}
#endif
