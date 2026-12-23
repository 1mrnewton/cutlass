import QuartzCore
import SwiftUI

/// The rows under a fixed playhead in the middle of the strip.
///
/// Dragging sideways moves time under the playhead, and a swipe let go
/// slides on and slows to a stop until a tap or drag; a pinch zooms. Picture
/// clips show a filmstrip. A tap selects a clip and a tap on empty space
/// clears it. A selected clip shows its length and a grip at each end to
/// trim it. A long press on a main clip folds the main row into squares to
/// reorder; on any other row it moves the clip in time or to another row.
/// While a clip or edge is dragged it sits where Rust would snap it, with a
/// line on the time it lines up with and a tap as it catches; Rust places,
/// snaps and packs when the finger lifts.
struct TimelineStrip: View {
    @Bindable var model: EditorModel
    /// A tap on the add button over the main row.
    var addMedia: () -> Void = {}
    /// A tap on the button between two main clips, with the clip before it.
    var openCut: (String) -> Void = { _ in }
    /// A tap on Cover, left of the main row.
    var openCover: () -> Void = {}
    /// A tap on "+ Add audio" or "+ Add text", shown while no row holds
    /// that kind.
    var addAudio: () -> Void = {}
    var addText: () -> Void = {}
    @State private var dragStart: Int64?
    @State private var pinchStart: Double?
    /// A clip off main being moved, and how far the finger has gone.
    @State private var moving: (id: String, offset: CGSize)?
    /// Where the moved clip would land as Rust last read it, and the spot
    /// and start it was asked about. A new row it would open shows as a line.
    @State private var landing: MoveLanding?
    @State private var landingAsked: (row: Int, between: Bool, startUs: Int64)?
    /// The edge being trimmed and how far it has gone, in points.
    @State private var trimming: (id: String, startEdge: Bool, dx: CGFloat)?
    /// The clip whose media a slip is sliding, and how far the finger has gone.
    @State private var slipping: (id: String, dx: CGFloat)?
    /// A main clip being reordered: where the finger went down and where it is.
    @State private var reordering: (id: String, pressX: CGFloat, fingerX: CGFloat)?
    /// How far the squares have scrolled right while a main clip is held
    /// near a side, in points; the loop that scrolls them.
    @State private var rowShift: CGFloat = 0
    @State private var rowScroll: Task<Void, Never>?
    /// How far the rows are scrolled up, in points: 0 or less.
    @State private var scrollY: CGFloat = 0
    /// Where `scrollY` was when a mostly upright drag began.
    @State private var scrollStart: CGFloat?
    /// The playhead when a clip move or trim began; time slid under the
    /// finger since then counts toward the drag.
    @State private var heldAt: Int64?
    /// The held clip's or edge's snapping, asked on every move; how far it
    /// pulls the clip from the finger, in points; and where its line goes.
    @State private var snapper: DragSnap?
    @State private var snapShift: CGFloat = 0
    @State private var snapLine: Int64?
    @State private var stripWidth: CGFloat = 0
    /// These step from clip to clip, also to one out of sight.
    @Environment(\.accessibilityVoiceOverEnabled) private var voiceOver
    @Environment(\.accessibilitySwitchControlEnabled) private var switchControl

    private let rulerHeight: CGFloat = 26
    private let laneGap: CGFloat = 8
    /// Room between the ruler and main, where the lines of the kinds not
    /// open are drawn.
    private let mainTop: CGFloat = 10
    private let square: CGFloat = 52

    var body: some View {
        GeometryReader { geometry in
            let _ = Built.strip()
            let middle = geometry.size.width / 2
            let shown = geometry.size.height - rulerHeight - mainTop
            ZStack(alignment: .topLeading) {
                Color.clear.contentShape(Rectangle())
                TimelineRuler(model: model, middle: middle, width: geometry.size.width)
                    .frame(height: rulerHeight)
                    .allowsHitTesting(false)
                VStack(alignment: .leading, spacing: laneGap) {
                    ForEach(Array(model.rows.enumerated()), id: \.offset) { index, shownRow in
                        let lane = shownRow.lane
                        // The held clip's row stays under the squares: it
                        // owns the gesture, which ends only while it is there.
                        let folded = lane.main && reordering != nil
                        PlayheadSlide(model: model, middle: middle) {
                            row(
                                lane, index: index, group: shownRow.group,
                                summary: shownRow.summary, stacked: shownRow.stacked
                            )
                        }
                            .opacity(folded ? 0 : 1)
                            .overlay(alignment: .topLeading) {
                                if folded, let reordering {
                                    squares(lane, reordering: reordering)
                                        .allowsHitTesting(false)
                                }
                            }
                            // Main stays under the ruler; the other rows
                            // scroll up behind it.
                            .background {
                                if lane.main {
                                    Color(white: 0.09)
                                        .padding(.top, -mainTop)
                                        .padding(.bottom, -laneGap / 2)
                                        .padding(.horizontal, -geometry.size.width)
                                }
                            }
                            .offset(y: lane.main ? 0 : scrollY)
                            // A clip being moved rides over every row, main too.
                            .zIndex(movingIn(lane) ? 3 : lane.main ? 2 : 0)
                    }
                    if addRows > 0, !focused, !model.lanes.contains(where: { $0.kind == .audio }) {
                        PlayheadSlide(model: model, middle: middle) {
                            addRow("Add audio", icon: "audio", action: addAudio)
                        }
                        .offset(y: scrollY)
                    }
                    if addRows > 0, !focused, !model.lanes.contains(where: { $0.kind == .text }) {
                        PlayheadSlide(model: model, middle: middle) {
                            addRow("Add text", icon: "text", action: addText)
                        }
                        .offset(y: scrollY)
                    }
                }
                .overlay(alignment: .topLeading) {
                    // Where a held clip would open a row of its own.
                    if moving != nil, let landing, landing.opens {
                        Capsule()
                            .fill(.white)
                            .frame(height: 3)
                            .offset(y: gapY(Int(landing.row)) - 1.5)
                            .allowsHitTesting(false)
                    }
                }
                // One kind's rows come and go together.
                .animation(.easeInOut(duration: 0.2), value: model.rowFocus)
                // Inside the clip, so the lines above main show.
                .padding(.top, mainTop)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .clipped()
                .contentShape(Rectangle())
                .padding(.top, rulerHeight)
                Rectangle()
                    .fill(.white)
                    .frame(width: 2)
                    .offset(x: middle - 1)
                    .allowsHitTesting(false)
                PlayheadAccess(model: model)
                    .frame(width: 60, height: rulerHeight)
                    .offset(x: middle - 30)
                if let snapLine {
                    Rectangle()
                        .fill(Palette.accent)
                        .frame(width: 1.5)
                        .padding(.top, rulerHeight)
                        .offset(x: middle + x(snapLine - model.playheadUs) - 0.75)
                        .allowsHitTesting(false)
                }
                addButton
                    .offset(x: geometry.size.width - 52, y: rulerHeight + mainTop + 6)
            }
            .coordinateSpace(.named("strip"))
            .clipped()
            .sensoryFeedback(.impact(weight: .light), trigger: snapLine) { old, new in
                new != nil && new != old
            }
            .gesture(scrub(shown: shown))
            .simultaneousGesture(zoom(width: geometry.size.width))
            .onTapGesture {
                model.stopCoast()
                model.selectedClip = nil
            }
            .onAppear {
                stripWidth = geometry.size.width
                model.refreshStrip(halfWidth: middle)
            }
            .onChange(of: model.pixelSize) { model.refreshStrip(halfWidth: middle) }
            // Time sliding under a held edge moves the edge too. Watched
            // from a view of its own: read here, each step of the playhead
            // built every row again.
            .background {
                PlayheadWatch(model: model) {
                    updateSnap()
                    if trimming != nil { askTrimFilm() }
                }
            }
            .onChange(of: model.rows) {
                model.refreshStrip(halfWidth: middle)
                scrollY = clamped(scrollY, shown: shown)
            }
            .onChange(of: shown) { scrollY = clamped(scrollY, shown: shown) }
            .onChange(of: geometry.size.width) {
                stripWidth = geometry.size.width
                model.refreshStrip(halfWidth: middle)
            }
        }
    }

    // MARK: Time and points

    private func x(_ time: Int64) -> CGFloat {
        CGFloat(Double(time) * model.pixelSize)
    }

    private func micros(_ points: CGFloat) -> Int64 {
        Int64(Double(points) / model.pixelSize)
    }

    /// Points a snap reaches, as time at this zoom.
    private var snapUs: Int64 { micros(10) }

    private func rowHeight(_ lane: Lane) -> CGFloat { lane.main ? 56 : 40 }

    /// The rows' whole height, with a gap below the last.
    private var rowsHeight: CGFloat {
        model.rows.reduce(0) { $0 + rowHeight($1.lane) + laneGap }
            + CGFloat(focused ? 0 : addRows) * (34 + laneGap)
    }

    /// Whether one kind's own rows are shown, rather than every kind.
    private var focused: Bool {
        guard let focus = model.rowFocus else { return false }
        return model.rows.contains { $0.group == focus }
    }

    /// How many "+ Add" rows show under the others.
    private var addRows: Int {
        guard model.hasClips else { return 0 }
        return (model.lanes.contains { $0.kind == .audio } ? 0 : 1)
            + (model.lanes.contains { $0.kind == .text } ? 0 : 1)
    }

    /// `offset` kept between the rows under main starting right under it
    /// and the last row at the bottom of `shown` points. Main itself never
    /// moves.
    private func clamped(_ offset: CGFloat, shown: CGFloat) -> CGFloat {
        min(0, max(offset, min(0, shown - rowsHeight)))
    }

    /// Points time has slid under a held clip or edge since it was taken.
    private var slid: CGFloat {
        heldAt.map { x(model.playheadUs - $0) } ?? 0
    }

    private func heldClip(_ id: String) -> Clip? {
        model.lanes.lazy.flatMap(\.clips).first { $0.id == id }
    }

    /// Ask for snapping as a clip move (`edge` nil) or an edge trim begins.
    private func startSnap(_ clip: String, edge: Bool?) {
        snapper = nil
        snapShift = 0
        snapLine = nil
        model.dragSnap(clip, edge: edge, snapUs: snapUs) { snap in
            // Only for the drag still going on.
            guard trimming?.id == clip || moving?.id == clip else { return }
            snapper = snap
            updateSnap()
        }
    }

    /// Where Rust would put the held clip or edge with the finger where it
    /// is: shift it there and show the line it lines up with.
    private func updateSnap() {
        guard let snapper else { return }
        let raw: Int64
        if let trim = trimming, let clip = heldClip(trim.id) {
            raw = (trim.startEdge ? clip.startUs : clip.endUs) + micros(trim.dx + slid)
        } else if let move = moving, let clip = heldClip(move.id) {
            raw = clip.startUs + micros(move.offset.width + slid)
        } else {
            return
        }
        let look = snapper.at(timeUs: raw, playheadUs: model.playheadUs)
        snapShift = x(look.timeUs - raw)
        snapLine = look.lineUs
    }

    /// The finger lifted: stop asking and hide the line. The shift stays
    /// until the clip is read back where it landed.
    private func liftSnap() {
        snapper = nil
        snapLine = nil
    }

    /// Slide time while a held clip or edge is within `edgeReach` points
    /// of a side of the strip, faster the nearer the side.
    ///
    /// Only once the finger has gone toward that side since it took the
    /// clip or edge: a clip held where it already sits near a side, as an
    /// overlay running off the right often does, stays still under the
    /// finger rather than sliding off while it is only held.
    private func slideNear(_ fingerX: CGFloat, from startX: CGFloat) {
        let right = stripWidth - fingerX
        if right < edgeReach, fingerX > startX + edgeLead {
            model.edgeSlide(edgePace(right))
        } else if fingerX < edgeReach, fingerX < startX - edgeLead {
            model.edgeSlide(-edgePace(fingerX))
        } else {
            model.edgeSlide(0)
        }
    }

    /// How far a finger goes toward a side before time slides there.
    private let edgeLead: CGFloat = 12

    /// Narrow, so a clip dragged a little toward a side on a phone does not
    /// set time sliding.
    private let edgeReach: CGFloat = 32

    /// 120 points a second at the reach's inner end, rising to 720 at the
    /// side: 2 to 12 points a frame at 60 frames a second.
    private func edgePace(_ distance: CGFloat) -> Double {
        let inside = Double(edgeReach - min(max(distance, 0), edgeReach)) / Double(edgeReach)
        return 120 + 600 * inside
    }

    /// While the start of the first main clip is dragged out past the row's
    /// start, how far left its edge has gone, so Cover and Sound stay beside
    /// it rather than over the footage it shows.
    private func leadingPull(in lane: Lane) -> CGFloat {
        guard lane.main, let trim = trimming, trim.startEdge,
            trim.id == lane.clips.first?.id
        else { return 0 }
        return min(trim.dx + slid + snapShift, 0)
    }

    /// While the end of a main clip is dragged, how far what sits at `time`
    /// or later on that row moves with it: the main row stays packed, as it
    /// will be when the finger lifts.
    private func pushed(at time: Int64, in lane: Lane) -> CGFloat {
        guard lane.main, let trim = trimming, !trim.startEdge,
              let held = lane.clips.first(where: { $0.id == trim.id }),
              time >= held.endUs
        else { return 0 }
        return max(trim.dx + slid + snapShift, 4 - x(held.durationUs))
    }

    /// Whether `cut` sits on an edge of the selected main clip. Its button
    /// would cover that edge's grip, so it hides until the clip is let go.
    private func onSelectedEdge(_ cut: Cut, in lane: Lane) -> Bool {
        guard let id = model.selectedClip,
              let clip = lane.clips.first(where: { $0.id == id })
        else { return false }
        return cut.outgoingId == id || cut.atUs == clip.startUs
    }

    /// Ask for the dragged clip's frames at the edge's time now.
    private func askTrimFilm() {
        guard let trim = trimming,
              let clip = model.lanes.lazy.flatMap(\.clips).first(where: { $0.id == trim.id })
        else { return }
        let edge = trim.startEdge ? clip.startUs : clip.endUs
        model.trimPreview(
            trim.id, startEdge: trim.startEdge, timeUs: edge + micros(trim.dx + slid + snapShift))
    }

    private func movingIn(_ lane: Lane) -> Bool {
        guard let id = moving?.id else { return false }
        return lane.clips.contains { $0.id == id }
    }

    // MARK: Ruler

    // MARK: Rows

    private func row(
        _ lane: Lane, index: Int, group: RowGroup?, summary: Bool = false,
        stacked: Set<String> = []
    ) -> some View {
        let height = rowHeight(lane)
        let near = nearby(lane)
        let clips = lane.clips.filter { near($0.startUs, $0.endUs) || held($0.id) }
        let _ = Built.row(lane.id, clips: clips.count)
        return ZStack(alignment: .topLeading) {
            Color.clear.frame(height: height)
            ForEach(clips, id: \.id) { clip in
                clipView(
                    clip, lane: lane, index: index, height: height,
                    summary: summary, stacked: stacked.contains(clip.id)
                )
                // A row turned off from its icon is faded along its length.
                .opacity(lane.off ? 0.4 : 1)
                // The clip being moved, then the selected one, over the rest.
                .zIndex(moving?.id == clip.id ? 2 : model.selectedClip == clip.id ? 1 : 0)
            }
            if lane.main {
                ForEach(
                    model.cuts.filter { near($0.atUs, $0.atUs) && !onSelectedEdge($0, in: lane) },
                    id: \.outgoingId
                ) { cut in
                    junction(cut)
                        .offset(x: x(cut.atUs) - 11 + pushed(at: cut.atUs, in: lane), y: (height - 22) / 2)
                }
            }
            if lane.main {
                kindLines(height: height)
            }
            if lane.main && !lane.clips.isEmpty {
                let lead = leadingPull(in: lane)
                coverButton
                    .offset(x: -96 + lead, y: (height - 40) / 2)
                muteButton(lane)
                    .offset(x: -50 + lead, y: (height - 40) / 2)
            }
            if let group {
                groupButton(group, off: lane.off, row: index)
                    .offset(x: -48, y: (height - 36) / 2)
            }
            if lane.main && lane.clips.isEmpty {
                Text("Tap + to add a photo or video")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.45))
                    .frame(height: height)
                    .offset(x: 12)
            }
        }
        .frame(height: height)
    }

    /// Tells whether what plays from one time to another on `lane` is in
    /// sight or within a screen or so of it. Only that is built: SwiftUI
    /// slides every view of a row on each step of the playhead, and a long
    /// project has hundreds.
    private func nearby(_ lane: Lane) -> (Int64, Int64) -> Bool {
        guard !voiceOver, !switchControl, !Built.everyClip, let window = model.clipWindow
        else { return { _, _ in true } }
        // Clips after a main clip whose end is dragged come along with it.
        guard lane.main, let trim = trimming, !trim.startEdge, let end = heldClip(trim.id)?.endUs
        else { return { from, to in from <= window.upperBound && to >= window.lowerBound } }
        let push = micros(pushed(at: end, in: lane))
        return { from, to in
            let shift = from >= end ? push : 0
            return from + shift <= window.upperBound && to + shift >= window.lowerBound
        }
    }

    /// Whether clip `id` is selected or under a finger, and is built
    /// wherever it is: a gesture ends when its view goes.
    private func held(_ id: String) -> Bool {
        id == model.selectedClip || id == moving?.id || id == trimming?.id
            || id == slipping?.id || id == reordering?.id
    }

    /// The kinds not open while one is, each a thin line by main where its
    /// clips are, as Rust lays them out: the picture kinds above main, the
    /// last nearest it, audio below.
    private func kindLines(height: CGFloat) -> some View {
        let above = model.lines.filter(\.above)
        let below = model.lines.filter { !$0.above }
        return ZStack(alignment: .topLeading) {
            ForEach(Array(above.enumerated()), id: \.offset) { place, line in
                let fromMain = CGFloat(above.count - 1 - place)
                spans(line, y: -KindLine.aboveGap - KindLine.thickness - fromMain * KindLine.step)
            }
            ForEach(Array(below.enumerated()), id: \.offset) { place, line in
                spans(line, y: height + KindLine.belowGap + CGFloat(place) * KindLine.step)
            }
        }
        .allowsHitTesting(false)
    }

    private func spans(_ line: TimelineLine, y: CGFloat) -> some View {
        ForEach(Array(line.spans.enumerated()), id: \.offset) { _, span in
            Capsule()
                .fill(KindLine.color(line.group))
                .frame(width: max(x(span.endUs - span.startUs), KindLine.thickness), height: KindLine.thickness)
                .offset(x: x(span.startUs), y: y)
        }
    }

    private func clipView(
        _ clip: Clip, lane: Lane, index: Int, height: CGFloat, summary: Bool = false,
        stacked: Bool = false
    ) -> some View {
        let selected = model.selectedClip == clip.id
        let picked = model.picked?.contains(clip.id) == true
        var left = x(clip.startUs)
        var width = x(clip.durationUs)
        var shown = clip.durationUs
        if let trim = trimming, trim.id == clip.id {
            if trim.startEdge {
                let dx = min(trim.dx + slid + snapShift, width - 4)
                left += dx
                width -= dx
            } else {
                width = max(width + trim.dx + slid + snapShift, 4)
            }
            shown = micros(width)
        }
        var moved = moving?.id == clip.id ? moving?.offset ?? .zero : .zero
        if moving?.id == clip.id { moved.width += slid + snapShift }
        let cutLeft = left - x(clip.startUs)
        // While an edge is dragged, the frames the trim would show; until
        // they come, the clip's own, slid along. They are read from the
        // trimmed clip's left edge: where a dragged start lands (`edgeUs`,
        // which stops where the media does), or the clip's own start while
        // its end is dragged.
        let preview = trimming?.id == clip.id
            ? model.trimFilm.flatMap { $0.id == clip.id ? $0 : nil } : nil
        let previewStart = trimming?.startEdge == true ? preview?.edgeUs : clip.startUs
        // While a slip is dragged, the frames the slid media would show.
        let slipTiles = slipping?.id == clip.id
            ? model.slipLook.flatMap { $0.id == clip.id && !$0.look.tiles.isEmpty ? $0.look.tiles : nil }
            : nil
        let slipMode = selected && model.slipClip == clip.id && !lane.locked
        return ClipBlock(
            clip: clip, kind: lane.kind, selected: selected || picked, height: height,
            tiles: slipTiles ?? preview?.tiles ?? model.films[clip.id] ?? [], thumbs: model.thumbs,
            wave: model.waves[clip.id],
            trimmedLeft: preview != nil
                ? cutLeft - x((previewStart ?? clip.startUs) - clip.startUs) : cutLeft,
            waveLeft: cutLeft
        )
        .frame(width: max(width - 2, 2), height: height)
        .modifier(ClipAccess(model: model, clip: clip, lane: lane, selected: selected || picked) { tap(clip) })
        // On a row of several lanes a thin ring of the strip's colour sets
        // each clip apart from one it starts over, as the reference does.
        .overlay {
            if summary {
                RoundedRectangle(cornerRadius: 6)
                    .strokeBorder(Color(white: 0.09), lineWidth: StackEdge.ring)
                    .allowsHitTesting(false)
            }
        }
        // On a row of several lanes, a clip over another of the same start
        // and end shows the edge of a card behind it.
        .background(alignment: .top) {
            if stacked {
                StackEdge(kind: lane.kind)
                    .frame(width: max(width - 2 - 2 * StackEdge.inset, 2), height: height)
                    .offset(y: -StackEdge.rise)
                    .allowsHitTesting(false)
            }
        }
        // A clip that shows its name keeps the length below it.
        .overlay(alignment: model.films[clip.id]?.isEmpty == false ? .topLeading : .bottomLeading) {
            if selected {
                Text(String(format: "%.1fs", Double(shown) / 1_000_000))
                    .font(.system(size: 10, weight: .semibold).monospacedDigit())
                    .foregroundStyle(.white)
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 3))
                    .padding(.leading, lane.locked ? 4 : 16)
                    .padding(.vertical, 4)
                    // The clip says its length itself.
                    .accessibilityHidden(true)
            }
        }
        .overlay(alignment: .top) {
            // Slip shows the stretch of the media the clip plays.
            if slipMode, let look = model.slipLook.flatMap({ $0.id == clip.id ? $0.look : nil }) {
                Text("\(slipClock(look.startUs)) – \(slipClock(look.startUs + look.lengthUs))")
                    .font(.system(size: 10, weight: .semibold).monospacedDigit())
                    .foregroundStyle(Palette.accentInk)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(Palette.accent, in: RoundedRectangle(cornerRadius: 3))
                    .padding(.top, 4)
                    .allowsHitTesting(false)
            }
        }
        .overlay {
            if slipMode {
                RoundedRectangle(cornerRadius: 4)
                    .strokeBorder(Palette.accent, style: StrokeStyle(lineWidth: 2, dash: [5, 3]))
                    .allowsHitTesting(false)
            }
        }
        .overlay {
            if selected && !lane.locked && !slipMode {
                HStack(spacing: 0) {
                    grip(clip, startEdge: true)
                    Spacer(minLength: 0)
                    grip(clip, startEdge: false)
                }
            }
        }
        .overlay(alignment: .bottomLeading) {
            if !clip.beatsUs.isEmpty {
                ZStack(alignment: .bottomLeading) {
                    ForEach(clip.beatsUs, id: \.self) { time in
                        Circle()
                            .fill(Color(red: 1, green: 0.82, blue: 0.2))
                            .frame(width: 6, height: 6)
                            .offset(x: x(time - clip.startUs) - 3, y: -3)
                    }
                }
                .allowsHitTesting(false)
            }
        }
        .overlay(alignment: .leading) {
            if selected, let keys = model.keys {
                ZStack(alignment: .leading) {
                    ForEach(keys.timesUs, id: \.self) { time in
                        KeyDiamond()
                            .offset(x: x(time - clip.startUs) - 1 - KeyDiamond.side / 2)
                    }
                }
                .allowsHitTesting(false)
            }
        }
        // Lifted in height only: grown along time, a long clip's edges
        // would leave their times and the finger.
        .scaleEffect(x: 1, y: moving?.id == clip.id ? 1.04 : 1)
        .shadow(radius: moving?.id == clip.id ? 6 : 0)
        .offset(x: left + 1 + moved.width + (trimming?.id == clip.id ? 0 : pushed(at: clip.startUs, in: lane)), y: moved.height)
        .onTapGesture { tap(clip) }
        .highPriorityGesture(slipMode ? slipDrag(clip) : nil)
        .gesture(lane.locked ? nil : (lane.main ? reorder(clip) : nil))
        .gesture(lane.locked || lane.main ? nil : move(clip, row: index))
    }

    /// Select `clip`, or pick it while several are being picked.
    private func tap(_ clip: Clip) {
        model.stopCoast()
        if model.picked != nil {
            model.togglePicked(clip.id)
        } else {
            model.selectedClip = clip.id
        }
    }

    /// The button on a cut between two main clips: white, marked when the
    /// cut has a transition. A tap opens the transitions.
    private func junction(_ cut: Cut) -> some View {
        let chosen = model.selectedCut == cut.outgoingId
        return Button {
            model.stopCoast()
            model.pause()
            model.selectedClip = nil
            model.selectedCut = cut.outgoingId
            openCut(cut.outgoingId)
        } label: {
            Group {
                if cut.transition != nil || !cut.name.isEmpty {
                    HugeIcon("slip", size: 14)
                } else {
                    Rectangle().frame(width: 2, height: 10)
                }
            }
            .foregroundStyle(.black)
            .frame(width: 22, height: 22)
            .background(chosen ? Palette.accent : .white, in: RoundedRectangle(cornerRadius: 5))
            .shadow(color: .black.opacity(0.4), radius: 2)
            .contentShape(Rectangle().inset(by: -6))
        }
        .accessibilityLabel(cut.name.isEmpty ? "Add transition" : "Transition \(cut.name)")
    }

    /// A row's switch, like main's sound switch: a tap turns its kind off,
    /// or the one row while its kind is open, and on again. Off, its icon is
    /// struck through.
    private func groupButton(_ group: RowGroup, off: Bool, row: Int) -> some View {
        Button {
            model.stopCoast()
            model.toggleRowOff(row)
        } label: {
            HugeIcon(group.icon, size: 18)
                .foregroundStyle(.white.opacity(off ? 0.5 : 0.85))
                .overlay { if off { StrikeThrough() } }
                .frame(width: 36, height: 36)
                .background(Color(white: 0.17), in: RoundedRectangle(cornerRadius: 6))
        }
        .accessibilityLabel(off ? "Turn \(group.label) on" : "Turn \(group.label) off")
    }

    /// The main row's sound switch, left of time zero; it scrolls away with
    /// the rows.
    private func muteButton(_ lane: Lane) -> some View {
        Button { model.setMuted(lane, !lane.muted) } label: {
            VStack(spacing: 2) {
                HugeIcon(lane.muted ? "volumeOff" : "volume", size: 18)
                Text(lane.muted ? "Muted" : "Sound").font(.system(size: 9))
            }
            .foregroundStyle(.white.opacity(0.85))
            .frame(width: 40, height: 40)
            .background(Color(white: 0.17), in: RoundedRectangle(cornerRadius: 6))
        }
        .accessibilityLabel(lane.muted ? "Unmute clip audio" : "Mute clip audio")
    }

    /// A row with nothing on it yet: a button that adds the first clip of
    /// its kind, from time zero.
    private func addRow(_ label: String, icon: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                HugeIcon(icon, size: 16)
                Text("+ " + label).font(.footnote)
            }
            .foregroundStyle(.white.opacity(0.75))
            .padding(.horizontal, 12)
            .frame(height: 34)
            .background(Color(white: 0.15), in: RoundedRectangle(cornerRadius: 6))
        }
        .accessibilityLabel(label)
    }

    /// Cover, left of the sound switch: the cover when there is one.
    private var coverButton: some View {
        Button(action: openCover) {
            ZStack {
                if let image = model.coverImage {
                    Image(uiImage: image).resizable().scaledToFill()
                        .overlay(Color.black.opacity(0.35))
                }
                Text("Cover").font(.system(size: 10, weight: .semibold))
            }
            .foregroundStyle(.white.opacity(0.9))
            .frame(width: 40, height: 40)
            .background(Color(white: 0.17))
            .clipShape(RoundedRectangle(cornerRadius: 6))
        }
        .accessibilityLabel("Cover")
    }

    /// In slip mode, a drag on the clip slides its media under it: right
    /// shows earlier footage, left later. Rust shows the frames as the
    /// finger goes and records one slip when it lifts.
    private func slipDrag(_ clip: Clip) -> some Gesture {
        DragGesture(minimumDistance: 1, coordinateSpace: .named("strip"))
            .onChanged { drag in
                if slipping == nil { model.pause() }
                slipping = (clip.id, drag.translation.width)
                model.slipPreview(clip.id, movedUs: micros(drag.translation.width))
            }
            .onEnded { drag in
                let ended = slipping
                model.slip(clip.id, movedUs: micros(drag.translation.width)) {
                    if let now = slipping, let ended, now == ended { slipping = nil }
                    // The page reads the stretch the clip plays now.
                    model.slipPreview(clip.id, movedUs: 0)
                }
            }
    }

    /// A white tab on one end of the selected clip. Dragging it trims that end.
    private func grip(_ clip: Clip, startEdge: Bool) -> some View {
        UnevenRoundedRectangle(
            topLeadingRadius: startEdge ? 6 : 0, bottomLeadingRadius: startEdge ? 6 : 0,
            bottomTrailingRadius: startEdge ? 0 : 6, topTrailingRadius: startEdge ? 0 : 6
        )
        .fill(.white)
        .frame(width: 12)
        .overlay {
            Capsule().fill(.black.opacity(0.45)).frame(width: 2, height: 16)
        }
        .contentShape(Rectangle().inset(by: -8))
        // Measured in the strip, which stays put: the grip itself moves
        // with the edge, and a drag read in its own space would feed that
        // move back in and shake the edge. Pause once, at the start.
        .highPriorityGesture(
            DragGesture(minimumDistance: 1, coordinateSpace: .named("strip"))
                .onChanged { drag in
                    let starting = trimming == nil
                    if starting {
                        model.pause()
                        heldAt = model.playheadUs
                    }
                    trimming = (clip.id, startEdge, drag.translation.width)
                    if starting { startSnap(clip.id, edge: startEdge) }
                    updateSnap()
                    slideNear(drag.location.x, from: drag.startLocation.x)
                    askTrimFilm()
                }
                .onEnded { drag in
                    model.edgeSlide(0)
                    liftSnap()
                    let edge = startEdge ? clip.startUs : clip.endUs
                    let ended = trimming
                    // The edge stays where the finger left it until the
                    // trimmed clip is read back, so it does not jump back.
                    model.trim(
                        clip.id, startEdge: startEdge,
                        timeUs: edge + micros(drag.translation.width + slid), snapUs: snapUs
                    ) {
                        if let now = trimming, let ended, now == ended {
                            trimming = nil
                            heldAt = nil
                            snapShift = 0
                            model.endTrimPreview()
                        }
                    }
                }
        )
        .modifier(GripAccess(model: model, clip: clip, startEdge: startEdge))
    }

    /// The pinned add button over the main row.
    private var addButton: some View {
        Button(action: addMedia) {
            HugeIcon("plus", size: 22)
                .foregroundStyle(.black)
                .frame(width: 40, height: 40)
                .background(.white, in: RoundedRectangle(cornerRadius: 8))
                .shadow(color: .black.opacity(0.4), radius: 4)
        }
        .disabled(model.isOpening || model.isImporting)
        .accessibilityLabel("Add media")
    }

    // MARK: Move off main

    /// Hold, then drag a clip to another time or row, or into the gap
    /// between two rows, where it opens a row of its own. A line shows where
    /// such a row would open. Held near a side of the strip, time slides
    /// under it.
    private func move(_ clip: Clip, row: Int) -> some Gesture {
        LongPressGesture(minimumDuration: 0.3)
            .sequenced(before: DragGesture(minimumDistance: 0, coordinateSpace: .named("strip")))
            .onChanged { value in
                guard case .second(true, let drag) = value else { return }
                let starting = moving == nil
                if starting {
                    takeTouch()
                    model.pause()
                    model.holdingRows = true
                    model.selectedClip = clip.id
                    heldAt = model.playheadUs
                    landing = nil
                    landingAsked = nil
                }
                moving = (clip.id, drag?.translation ?? .zero)
                if starting { startSnap(clip.id, edge: nil) }
                updateSnap()
                if let drag {
                    slideNear(drag.location.x, from: drag.startLocation.x)
                    askLanding(clip, row: row, drag: drag.translation)
                }
            }
            .onEnded { value in
                model.edgeSlide(0)
                liftSnap()
                landing = nil
                landingAsked = nil
                guard case .second(true, let drag?) = value else {
                    moving = nil
                    heldAt = nil
                    snapShift = 0
                    model.holdingRows = false
                    return
                }
                let ended = moving
                let spot = model.laneSpot(
                    dropped: drawnSpot(from: row, dy: drag.translation.height), from: row, clip: clip.id
                )
                // The clip stays where the finger left it until it is read
                // back in its new place, so it does not jump back.
                model.moveClip(
                    clip.id, row: spot.row, between: spot.between,
                    startUs: clip.startUs + micros(drag.translation.width + slid), snapUs: snapUs
                ) {
                    if let now = moving, let ended, now == ended {
                        moving = nil
                        heldAt = nil
                        snapShift = 0
                    }
                    model.holdingRows = false
                }
            }
    }

    /// Ask Rust where the held clip would land, when the spot under it or
    /// its start has moved by a few points since the last ask.
    private func askLanding(_ clip: Clip, row: Int, drag: CGSize) {
        let spot = model.laneSpot(dropped: drawnSpot(from: row, dy: drag.height), from: row, clip: clip.id)
        let startUs = clip.startUs + micros(drag.width + slid)
        if let asked = landingAsked, asked.row == spot.row, asked.between == spot.between,
           abs(x(asked.startUs) - x(startUs)) < 4
        {
            return
        }
        landingAsked = (spot.row, spot.between, startUs)
        model.moveLanding(
            clip.id, row: spot.row, between: spot.between, startUs: startUs, snapUs: snapUs
        ) { answer in
            // A later ask, or a lifted finger, wins over this answer.
            guard moving?.id == clip.id, let asked = landingAsked, asked.row == spot.row,
                  asked.between == spot.between, asked.startUs == startUs
            else { return }
            landing = answer
        }
    }

    /// How far into a row, from its top or bottom, a held clip is between
    /// rows. With the gap itself, about half of a 40-point row's pitch.
    private let rowEdge: CGFloat = 8

    /// The tops of the drawn rows, as they show: main where it is pinned,
    /// the others scrolled by `scrollY`.
    private func drawnTops() -> [CGFloat] {
        var tops: [CGFloat] = []
        var top: CGFloat = 0
        for shown in model.rows {
            tops.append(top + (shown.lane.main ? 0 : scrollY))
            top += rowHeight(shown.lane) + laneGap
        }
        return tops
    }

    /// What the middle of a clip on drawn row `row`, dragged down by `dy`,
    /// is over: a drawn row, or the gap above drawn row `row` (the row
    /// count is under the last). Main covers the rows scrolled behind it,
    /// and the gap under it is the gap above the row after it.
    private func drawnSpot(from row: Int, dy: CGFloat) -> (row: Int, between: Bool) {
        let rows = model.rows
        guard rows.indices.contains(row) else { return (row, false) }
        let tops = drawnTops()
        let finger = tops[row] + rowHeight(rows[row].lane) / 2 + dy
        var below: CGFloat = -.infinity
        if let main = rows.firstIndex(where: \.lane.main) {
            let bottom = tops[main] + rowHeight(rows[main].lane)
            if finger <= bottom - rowEdge { return (main, false) }
            if finger <= bottom + laneGap { return (main + 1, true) }
            below = bottom + laneGap
        }
        for (index, shown) in rows.enumerated() where !shown.lane.main {
            let top = tops[index]
            let bottom = top + rowHeight(shown.lane)
            // Hidden behind main.
            if bottom <= below { continue }
            if finger < top + rowEdge { return (index, true) }
            if finger <= bottom - rowEdge { return (index, false) }
            if finger <= bottom + laneGap { return (index + 1, true) }
        }
        return (rows.count, true)
    }

    /// The middle of the drawn gap where a new lane at `lane` for the held
    /// clip shows, as the rows show.
    private func gapY(_ lane: Int) -> CGFloat {
        let rows = model.rows
        let kind = moving.flatMap { held in
            model.lanes.first { $0.clips.contains { $0.id == held.id } }
        }?.group
        let drawn = model.drawnGap(lane: lane, kind: kind)
        guard drawn > 0, !rows.isEmpty else { return 0 }
        let tops = drawnTops()
        let above = drawn - 1
        return tops[above] + rowHeight(rows[above].lane) + laneGap / 2
    }

    // MARK: Reorder main

    /// Hold a main clip: the row folds into squares, the held one follows the
    /// finger, and the others make room where it would land.
    private func reorder(_ clip: Clip) -> some Gesture {
        LongPressGesture(minimumDuration: 0.3)
            .sequenced(before: DragGesture(minimumDistance: 0, coordinateSpace: .named("strip")))
            .onChanged { value in
                guard case .second(true, let drag) = value else { return }
                if reordering == nil {
                    // The hold ends before the finger moves, so there is no
                    // drag location yet: the squares gather on the middle of
                    // the held clip's part on screen.
                    takeTouch()
                    model.pause()
                    model.selectedClip = clip.id
                    #if DEBUG
                    MoveBench.begin(clips: model.lanes.first(where: \.main)?.clips.count ?? 0)
                    #endif
                    let x = shownMiddle(of: clip)
                    rowShift = 0
                    withAnimation(.easeOut(duration: 0.18)) {
                        reordering = (clip.id, x, x)
                    }
                    startRowScroll()
                } else if let current = reordering {
                    let moved = drag.map { $0.location.x - $0.startLocation.x } ?? 0
                    reordering = (current.id, current.pressX, current.pressX + moved)
                }
            }
            .onEnded { _ in
                rowScroll?.cancel()
                rowScroll = nil
                guard let current = reordering, let main = model.lanes.first(where: \.main)
                else {
                    reordering = nil
                    return
                }
                let place = landing(current, count: main.clips.count, from: main)
                withAnimation(.easeOut(duration: 0.18)) {
                    reordering = nil
                    rowShift = 0
                }
                let moved = place != main.clips.firstIndex(where: { $0.id == current.id })
                let commit = { (read: @escaping () -> Void) in
                    if moved { model.reorder(current.id, place: place, read: read) }
                }
                #if DEBUG
                MoveBench.end(commit)
                #else
                commit {}
                #endif
            }
    }

    /// Where the held square starts: the middle of the part of `clip` inside
    /// the strip, slid so the whole row of squares stays clear of the edges
    /// and the add button when it fits.
    private func shownMiddle(of clip: Clip) -> CGFloat {
        let origin = stripWidth / 2 - x(model.playheadUs)
        let left = max(origin + x(clip.startUs), 0)
        let right = min(origin + x(clip.startUs + clip.durationUs), stripWidth)
        var middle = right > left ? (left + right) / 2 : stripWidth / 2
        guard let main = model.lanes.first(where: \.main),
            let index = main.clips.firstIndex(where: { $0.id == clip.id })
        else { return middle }
        let step = square + 6
        let margin: CGFloat = 8
        let room = stripWidth - 60
        // A row too long for the strip is not slid, so the held square starts
        // where the finger pressed; holding it near a side scrolls the rest in.
        guard CGFloat(main.clips.count) * step - 6 <= room - 2 * margin else {
            return min(max(middle, margin + square / 2), room - margin - square / 2)
        }
        let rowLeft = middle - CGFloat(index) * step - square / 2
        let rowRight = rowLeft + CGFloat(main.clips.count) * step - 6
        if rowRight > room - margin { middle -= rowRight - (room - margin) }
        if middle - CGFloat(index) * step - square / 2 < margin {
            middle = margin + CGFloat(index) * step + square / 2
        }
        return middle
    }

    /// The place the held clip lands in the order without it.
    private func landing(
        _ held: (id: String, pressX: CGFloat, fingerX: CGFloat), count: Int, from lane: Lane
    ) -> Int {
        let start = lane.clips.firstIndex { $0.id == held.id } ?? 0
        let steps = Int(((heldMiddle(held) - held.pressX - rowShift) / (square + 6)).rounded())
        return min(max(start + steps, 0), max(count - 1, 0))
    }

    /// The middle of the held square: it follows the finger but stays on
    /// screen, clear of the add button.
    private func heldMiddle(_ held: (id: String, pressX: CGFloat, fingerX: CGFloat)) -> CGFloat {
        min(max(held.fingerX, square / 2 + 2), stripWidth - 60 - square / 2)
    }

    /// While a main clip is held, scroll the squares at the screen's pace
    /// when the held one is near a side and more squares lie past it.
    private func startRowScroll() {
        rowScroll?.cancel()
        rowScroll = Task { @MainActor in
            var last = CACurrentMediaTime()
            while !Task.isCancelled {
                try? await Task.sleep(for: .microseconds(16_667))
                let now = CACurrentMediaTime()
                scrollRow(seconds: now - last)
                last = now
            }
        }
    }

    private func scrollRow(seconds: Double) {
        guard let held = reordering, let main = model.lanes.first(where: \.main),
            let start = main.clips.firstIndex(where: { $0.id == held.id })
        else { return }
        let step = square + 6
        let margin: CGFloat = 8
        let room = stripWidth - 60
        // The row may slide until its first square reaches the left margin
        // or its last one the add button's.
        let first = held.pressX - CGFloat(start) * step - square / 2
        let end = held.pressX + CGFloat(main.clips.count - 1 - start) * step + square / 2
        let most = max(margin - first, 0)
        let least = min(room - margin - end, 0)
        let middle = heldMiddle(held)
        let left = middle - square / 2
        let right = room - (middle + square / 2)
        var speed: CGFloat = 0
        if left < edgeReach {
            speed = CGFloat(edgePace(left)) / 2
        } else if right < edgeReach {
            speed = -CGFloat(edgePace(right)) / 2
        }
        let shifted = min(max(rowShift + speed * seconds, least), most)
        if shifted != rowShift { rowShift = shifted }
    }

    private func squares(
        _ lane: Lane, reordering held: (id: String, pressX: CGFloat, fingerX: CGFloat)
    ) -> some View {
        let start = lane.clips.firstIndex { $0.id == held.id } ?? 0
        let place = landing(held, count: lane.clips.count, from: lane)
        let others = lane.clips.filter { $0.id != held.id }
        let slot = { (index: Int) -> CGFloat in
            held.pressX + rowShift + CGFloat(index - start) * (square + 6) - square / 2
        }
        return ZStack(alignment: .topLeading) {
            Color.clear.frame(height: rowHeight(lane))
            ForEach(Array(others.enumerated()), id: \.element.id) { index, clip in
                SquareClip(clip: clip, tile: model.films[clip.id]?.first, thumbs: model.thumbs)
                    .frame(width: square, height: square)
                    .offset(x: slot(index < place ? index : index + 1), y: 2)
            }
            if let clip = lane.clips.first(where: { $0.id == held.id }) {
                SquareClip(clip: clip, tile: model.films[clip.id]?.first, thumbs: model.thumbs)
                    .frame(width: square, height: square)
                    .overlay {
                        RoundedRectangle(cornerRadius: 6).strokeBorder(.white, lineWidth: 2)
                    }
                    .scaleEffect(1.08)
                    .shadow(radius: 6)
                    .offset(x: heldMiddle(held) - square / 2, y: 2)
                    .zIndex(1)
            }
        }
        .frame(height: rowHeight(lane))
        .animation(.easeOut(duration: 0.15), value: place)
    }

    // MARK: Scrub and zoom

    /// A sideways drag moves time; a mostly upright one scrolls the rows
    /// when they are taller than the `shown` points.
    private func scrub(shown: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 4)
            .onChanged { drag in
                // A held clip has the touch.
                guard reordering == nil, moving == nil else { return }
                if dragStart == nil, scrollStart == nil {
                    let upright = abs(drag.translation.height) > abs(drag.translation.width)
                    if upright, rowsHeight > shown {
                        scrollStart = scrollY
                    } else {
                        model.stopCoast()
                        model.pause()
                        model.startMoving()
                        dragStart = model.playheadUs
                    }
                }
                if let scrollStart {
                    scrollY = clamped(scrollStart + drag.translation.height, shown: shown)
                    return
                }
                let start = dragStart ?? model.playheadUs
                model.seek(start - micros(drag.translation.width))
            }
            .onEnded { drag in
                if scrollStart != nil {
                    scrollStart = nil
                    return
                }
                guard dragStart != nil else { return }
                dragStart = nil
                model.coast(from: drag.velocity.width)
            }
    }

    /// A clip held long enough takes the touch from the strip. A finger
    /// never holds still, so the strip's drag may have begun sliding time
    /// or scrolling the rows during the hold: that is put back, with any
    /// fling, so the clip lifts where it was pressed and time stays still
    /// under it. The strip's drag then sits out the rest of the touch.
    private func takeTouch() {
        model.stopCoast()
        if let start = dragStart {
            model.seek(start)
            dragStart = nil
        }
        if let start = scrollStart {
            scrollY = start
            scrollStart = nil
        }
    }

    private func zoom(width: CGFloat) -> some Gesture {
        MagnifyGesture()
            .onChanged { pinch in
                let start = pinchStart ?? model.pixelSize
                pinchStart = start
                model.zoom(from: start, by: pinch.magnification, width: width)
            }
            .onEnded { _ in pinchStart = nil }
    }
}

/// One clip: a filmstrip for a picture, else its colour by kind and its
/// name, with a white frame when selected.
struct ClipBlock: View {
    let clip: Clip
    let kind: LaneKind
    let selected: Bool
    let height: CGFloat
    let tiles: [Tile]
    let thumbs: [String: CGImage]
    let wave: Wave?
    /// Points the filmstrip is slid left: those cut off the left while the
    /// start edge is dragged, less any the tiles were already read without.
    let trimmedLeft: CGFloat
    /// Points cut off the left while the start edge is dragged, for the
    /// sound, which is read for the clip as it stands.
    var waveLeft: CGFloat = 0

    /// The band a video's sound draws in over the foot of its picture.
    static let band: CGFloat = 16

    var body: some View {
        RoundedRectangle(cornerRadius: 6)
            .fill(fill)
            .overlay(alignment: .topLeading) {
                if tiles.isEmpty {
                    Text(clip.name)
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(.white.opacity(0.9))
                        .lineLimit(1)
                        // Clear of the trim grip while selected.
                        .padding(.leading, selected ? 16 : 6)
                        .padding(.trailing, 6)
                        .padding(.top, 4)
                } else {
                    film
                }
            }
            .overlay(alignment: .bottomLeading) { sound }
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay {
                RoundedRectangle(cornerRadius: 6)
                    .strokeBorder(.white, lineWidth: selected ? 2 : 0)
            }
            .contentShape(Rectangle())
    }

    private var film: some View {
        ZStack(alignment: .topLeading) {
            ForEach(tiles, id: \.left) { tile in
                Group {
                    if let image = thumbs[tile.key] {
                        Image(decorative: image, scale: 1)
                            .resizable()
                            .aspectRatio(contentMode: .fill)
                    } else {
                        Color(white: 0.16)
                    }
                }
                .frame(width: tile.width, height: height)
                .clipped()
                .offset(x: tile.left - trimmedLeft)
            }
        }
    }

    /// The clip's waveform: bars from the middle of an audio clip, from the
    /// foot of a video's band. Dim when the row is muted.
    @ViewBuilder
    private var sound: some View {
        if let wave, !wave.levels.isEmpty {
            let under = wave.underPicture
            let tall = under ? Self.band : height
            Canvas { context, size in
                var path = Path()
                let left = CGFloat(wave.first) - waveLeft
                for (index, level) in wave.levels.enumerated() {
                    let x = left + CGFloat(index)
                    guard x >= -1, x <= size.width else { continue }
                    let bar = max(CGFloat(level) * (under ? size.height - 2 : size.height * 0.8), 1)
                    let top = under ? size.height - bar : (size.height - bar) / 2
                    path.addRect(CGRect(x: x, y: top, width: 1, height: bar))
                }
                context.fill(path, with: .color(.white.opacity(wave.muted ? 0.25 : 0.7)))
            }
            .frame(height: tall)
            .background(under ? Color.black.opacity(0.45) : Color.clear)
        } else if let wave, wave.underPicture {
            Color.black.opacity(0.45).frame(height: Self.band)
        }
    }

    private var fill: Color { Self.fill(kind) }

    static func fill(_ kind: LaneKind) -> Color {
        switch kind {
        case .video: Color(red: 30 / 255, green: 76 / 255, blue: 81 / 255)
        case .audio: Color(red: 29 / 255, green: 54 / 255, blue: 94 / 255)
        case .text: Color(red: 120 / 255, green: 84 / 255, blue: 40 / 255)
        default: Color(white: 0.3)
        }
    }
}

/// A slash across an icon that is turned off, edged in the tile's colour so
/// it reads over the icon's strokes.
struct StrikeThrough: View {
    var body: some View {
        GeometryReader { geometry in
            let size = geometry.size
            let line = Path { path in
                path.move(to: CGPoint(x: size.width * 0.1, y: size.height * 0.1))
                path.addLine(to: CGPoint(x: size.width * 0.9, y: size.height * 0.9))
            }
            ZStack {
                line.stroke(Color(white: 0.17), style: StrokeStyle(lineWidth: 4.5, lineCap: .round))
                line.stroke(.white.opacity(0.9), style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
            }
        }
        .allowsHitTesting(false)
    }
}

/// How the line of a kind not open is drawn by main.
enum KindLine {
    static let thickness: CGFloat = 1
    /// From one line to the next.
    static let step: CGFloat = 2.75
    /// Between main and the line above it nearest it, and the one below.
    static let aboveGap: CGFloat = 3
    static let belowGap: CGFloat = 3

    /// Each kind's colour, brighter than its clips' so a thin line shows.
    static func color(_ group: RowGroup) -> Color {
        switch group {
        case .overlays: Color(red: 70 / 255, green: 170 / 255, blue: 180 / 255)
        case .audio: Color(red: 80 / 255, green: 140 / 255, blue: 230 / 255)
        case .textAndStickers: Color(red: 215 / 255, green: 140 / 255, blue: 55 / 255)
        case .effects: Color(white: 0.6)
        }
    }
}

/// The edge of a card behind a clip on a row of several lanes: the clip's
/// colour, darker, set in at the sides and peeking out above it.
struct StackEdge: View {
    let kind: LaneKind

    /// Points it shows above the clip, its ring included.
    static let rise: CGFloat = 2
    /// The width of the ring that sets a clip apart on a row of several
    /// lanes.
    static let ring: CGFloat = 0.6
    /// Points it is set in from each side of the clip.
    static let inset: CGFloat = 4

    var body: some View {
        RoundedRectangle(cornerRadius: 6)
            .fill(ClipBlock.fill(kind))
            .overlay(RoundedRectangle(cornerRadius: 6).fill(.black.opacity(0.35)))
    }
}

/// A main clip folded to a square while the row is reordered.
struct SquareClip: View {
    let clip: Clip
    let tile: Tile?
    let thumbs: [String: CGImage]

    var body: some View {
        // The square sets the size; a tall or wide frame fills it and is cut
        // to it rather than spilling past.
        Color(red: 30 / 255, green: 76 / 255, blue: 81 / 255)
            .overlay {
                if let key = tile?.key, let image = thumbs[key] {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                } else {
                    Text(clip.name)
                        .font(.system(size: 9))
                        .foregroundStyle(.white.opacity(0.8))
                        .lineLimit(2)
                        .padding(3)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 6))
    }
}

/// A keyframe's mark on the selected clip.
struct KeyDiamond: View {
    static let side: CGFloat = 11

    var body: some View {
        Rectangle()
            .fill(Color(red: 1, green: 0.3, blue: 0.45))
            .overlay(Rectangle().strokeBorder(.white, lineWidth: 1.5))
            .frame(width: Self.side / 1.414, height: Self.side / 1.414)
            .rotationEffect(.degrees(45))
            .frame(width: Self.side, height: Self.side)
    }
}

/// Calls `moved` each time the playhead moves, and draws nothing. The
/// strip hears of a step through it without being built again itself.
private struct PlayheadWatch: View {
    let model: EditorModel
    let moved: () -> Void

    var body: some View {
        Color.clear
            .allowsHitTesting(false)
            .onChange(of: model.playheadUs) { moved() }
    }
}

/// Slides its rows so the playhead's time sits at `middle`. Only this and
/// the ruler read the playhead, so play and a scrub move the rows without
/// building them again each screen frame.
private struct PlayheadSlide<Content: View>: View {
    let model: EditorModel
    let middle: CGFloat
    @ViewBuilder let content: Content

    var body: some View {
        content.offset(x: middle - CGFloat(Double(model.playheadUs) * model.pixelSize))
    }
}

/// A label on each major tick and a dot on each minor one, as Rust laid
/// them out for this zoom, slid with the playhead.
private struct TimelineRuler: View {
    let model: EditorModel
    let middle: CGFloat
    let width: CGFloat

    var body: some View {
        let origin = middle - x(model.playheadUs)
        let ticks = model.ticks
        Canvas { context, size in
            // A dot is left out within 22 points of a label, or 14 of the
            // dot before it.
            let labels = ticks.filter(\.major).map { origin + x($0.timeUs) }
            var last = -CGFloat.infinity
            for tick in ticks {
                let position = origin + x(tick.timeUs)
                guard position > -40, position < width + 40 else { continue }
                if !tick.major {
                    if position - last < 14 { continue }
                    if labels.contains(where: { abs($0 - position) < 22 }) { continue }
                    last = position
                }
                if tick.major, let label = tick.label {
                    context.draw(
                        Text(label).font(.system(size: 10).monospacedDigit())
                            .foregroundStyle(.white.opacity(0.55)),
                        at: CGPoint(x: position, y: size.height / 2)
                    )
                } else {
                    let dot = Path(ellipseIn: CGRect(
                        x: position - 1.5, y: size.height / 2 - 1.5, width: 3, height: 3))
                    context.fill(dot, with: .color(.white.opacity(0.3)))
                }
            }
        }
    }

    private func x(_ time: Int64) -> CGFloat {
        CGFloat(Double(time) * model.pixelSize)
    }
}

extension RowGroup {
    /// The icon a grouped row shows left of time zero.
    var icon: String {
        switch self {
        case .overlays: "overlay"
        case .audio: "audio"
        case .textAndStickers: "text"
        case .effects: "effects"
        }
    }

    /// What its rows are called, for VoiceOver.
    var label: String {
        switch self {
        case .overlays: "overlay"
        case .audio: "audio"
        case .textAndStickers: "text and sticker"
        case .effects: "effect"
        }
    }
}

