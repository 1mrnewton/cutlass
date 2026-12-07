import SwiftUI

/// A slider row as Chroma key lays them out: name, slider, percent. The
/// change is sent when the finger lifts.
private struct PickSlider: View {
    let name: String
    let current: Double
    let send: (Double) -> Void
    @State private var value = 0.0

    var body: some View {
        HStack(spacing: 12) {
            Text(name)
                .font(.footnote)
                .frame(width: 68, alignment: .leading)
            Slider(value: $value, in: 0...1) { editing in
                if !editing { send(value) }
            }
            .tint(Palette.accent)
            .accessibilityLabel(name)
            .accessibilityValue("\(Int((value * 100).rounded())) percent")
            Text("\(Int((value * 100).rounded()))")
                .font(.footnote.monospacedDigit())
                .frame(width: 32, alignment: .trailing)
        }
        .onAppear { value = current }
        .onChange(of: current) { _, now in value = now }
    }
}

private func seconds(_ us: Int64) -> String {
    String(format: "%.1fs", Double(us) / 1_000_000)
}

/// The tools for picking on the preview: select by taps or paint, keep
/// or take out, the brush, and Undo, Clear and Apply.
private struct PickingTools: View {
    let model: EditorModel
    let clip: String
    let target: PickTarget

    var body: some View {
        let picks = model.picks
        VStack(spacing: 10) {
            HStack(spacing: 8) {
                AIChoices(
                    choices: [(PickFinger.select, "Select"), (.paint, "Paint")],
                    chosen: picks.finger
                ) { picks.finger = $0 }
                AIChoices(
                    choices: [(true, target == .keep ? "Keep" : "Take out"), (false, "Erase")],
                    chosen: picks.keep
                ) { picks.keep = $0 }
            }
            if picks.finger == .paint {
                HStack(spacing: 12) {
                    Text("Brush").font(.footnote).frame(width: 68, alignment: .leading)
                    Slider(value: Binding(get: { picks.brush }, set: { picks.brush = $0 }), in: 0...1)
                        .tint(Palette.accent)
                        .accessibilityLabel("Brush size")
                    Toggle("Smart", isOn: Binding(get: { picks.smart }, set: { picks.smart = $0 }))
                        .toggleStyle(.button)
                        .font(.caption)
                }
            }
            Text(hint(picks))
                .font(.caption)
                .foregroundStyle(.white.opacity(0.6))
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: 10) {
                Button("Undo") { model.undoPickMark(clip) }
                    .disabled(!picks.hasPicks)
                Button("Clear") { model.clearPickMarks(clip) }
                    .disabled(!picks.hasPicks)
                Spacer()
                Button("Cancel") {
                    model.clearPickMarks(clip)
                    picks.finger = nil
                }
                Button("Apply") { model.applyPicks(clip, target) }
                    .font(.footnote.weight(.semibold))
                    .disabled(!picks.hasPicks || picks.selecting)
            }
            .font(.footnote)
        }
    }

    private func hint(_ picks: PicksState) -> String {
        if picks.selecting { return "Selecting…" }
        if picks.finger == .paint {
            return picks.strokes.isEmpty ? "Paint over it on the preview" : "\(picks.strokes.count) strokes"
        }
        if picks.taps.isEmpty { return "Tap what to \(target == .keep ? "keep" : "take out")" }
        let took = picks.lastSelectMs.map { " · \($0) ms" } ?? ""
        return "\(picks.taps.count) taps\(took)"
    }
}

/// The picks a clip has, each on its frame: tap to go there, × to take it
/// out.
private struct PickRows: View {
    let model: EditorModel
    let clip: String
    let target: PickTarget
    let rows: [PickRowInfo]

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(rows, id: \.frameUs) { row in
                    HStack(spacing: 4) {
                        Button {
                            if let at = row.atUs { model.seek(at) }
                        } label: {
                            Text(row.atUs.map(seconds) ?? "off the clip")
                                .font(.caption.monospacedDigit())
                        }
                        .disabled(row.atUs == nil)
                        Button {
                            model.removePick(clip, target, frameUs: row.frameUs)
                        } label: {
                            Image(systemName: "xmark").font(.caption2)
                        }
                        .accessibilityLabel("Take this pick out")
                    }
                    .padding(.horizontal, 10)
                    .frame(height: 28)
                    .background(Color.white.opacity(0.08), in: Capsule())
                }
            }
        }
    }
}

/// Remove BG: Auto removal cuts people out; Custom removal keeps what is
/// tapped or painted on a frame, followed through the clip.
struct RemoveBgPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let state = model.removeBgState(clip)
        PanelFrame(title: "Remove BG", close: done) {
            if state == nil {
                Text("Only a video or a photo can have its background removed")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.6))
            } else if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else if let state {
                VStack(spacing: 12) {
                    AIChoices(
                        // Custom follows a video only on a phone quick enough for it
                        // (timed once, as the panel first opens).
                        choices: [(RemoveBgMode.off, "Off"), (.auto, "Auto")]
                            + (state.customOffered || state.mode == .custom ? [(.custom, "Custom")] : []),
                        chosen: model.picks.finger != nil ? .custom : state.mode
                    ) { mode in
                        switch mode {
                        case .off: model.clearRemoveBg(clip)
                        case .auto: model.setAutoRemoval(clip, true)
                        case .custom: model.startPicking(clip, .keep)
                        }
                    }
                    if model.picks.finger != nil {
                        PickingTools(model: model, clip: clip, target: .keep)
                    } else if state.mode == .custom {
                        HStack {
                            PickRows(model: model, clip: clip, target: .keep, rows: state.picks)
                            Button("Add") { model.startPicking(clip, .keep) }
                                .font(.footnote.weight(.semibold))
                        }
                    }
                    if state.mode != .off, model.picks.finger == nil {
                        if !state.made {
                            Button("Cut the clip") { model.makePicked(clip, .keep) }
                                .font(.footnote.weight(.semibold))
                        }
                        PickSlider(name: "Feather", current: state.feather) {
                            model.setRemoveBgEdge(clip, feather: $0, cleanUp: state.cleanUp)
                        }
                        PickSlider(name: "Clean up", current: state.cleanUp) {
                            model.setRemoveBgEdge(clip, feather: state.feather, cleanUp: $0)
                        }
                    }
                }
            }
        }
        .task { await timeFollowing() }
    }

    /// Times this phone following a video the first time the panel opens
    /// with the follower here (a few seconds, off the main thread), so
    /// Custom is offered only where it can follow one.
    private func timeFollowing() async {
        guard !model.picks.followTimed else { return }
        let root = Places.root
        _ = await Task.detached { pickFollowMs(root: root) }.value
        model.picks.followTimed = true
    }

    private func done() {
        if model.picks.hasPicks { model.clearPickMarks(clip) }
        model.picks.reset()
        close()
    }
}

/// AI remove: tap or paint what to take out on a frame; it is followed
/// through the clip and filled from the frames around it.
struct AiRemovePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let state = model.aiRemoveState(clip)
        PanelFrame(title: "AI remove", close: done) {
            if state == nil {
                Text("Only a video clip can have things taken out")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.6))
            } else if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else if let state {
                VStack(spacing: 12) {
                    if model.picks.finger != nil {
                        PickingTools(model: model, clip: clip, target: .remove)
                    } else {
                        HStack {
                            if state.picks.isEmpty {
                                Text("Tap or paint what to take out")
                                    .font(.footnote)
                                    .foregroundStyle(.white.opacity(0.6))
                            } else {
                                PickRows(model: model, clip: clip, target: .remove, rows: state.picks)
                            }
                            Spacer()
                            Button(state.picks.isEmpty ? "Pick" : "Add") {
                                model.startPicking(clip, .remove)
                            }
                            .font(.footnote.weight(.semibold))
                        }
                        if state.on {
                            if !state.made {
                                Button("Fill the clip") { model.makePicked(clip, .remove) }
                                    .font(.footnote.weight(.semibold))
                            }
                            PickSlider(name: "Grow", current: state.grow) {
                                model.setAiRemoveGrow(clip, $0)
                            }
                            Button("Turn off", role: .destructive) { model.clearAiRemove(clip) }
                                .font(.footnote)
                        }
                    }
                }
            }
        }
    }

    private func done() {
        if model.picks.hasPicks { model.clearPickMarks(clip) }
        model.picks.reset()
        close()
    }
}

/// Tracking, on the item that moves: it follows a face, a body, a hand or
/// a boxed region of the video under it.
struct TrackingPanel: View {
    let model: EditorModel
    let item: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let following = model.followState(item)
        PanelFrame(title: "Tracking", close: done) {
            if let work = model.ai, work.clip == item || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else if following != nil {
                VStack(spacing: 10) {
                    Text("This follows the video under it")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.7))
                    HStack {
                        Button("Track again") {
                            model.stopFollowing(item)
                            model.startTrackBox(item)
                        }
                        Spacer()
                        Button("Stop following", role: .destructive) { model.stopFollowing(item) }
                    }
                    .font(.footnote.weight(.semibold))
                }
            } else {
                VStack(spacing: 10) {
                    AIChoices(
                        choices: [
                            ("face", "Face"), ("body", "Body"), ("hand", "Hand"),
                            ("tap", "Tap"), ("box", "Box"),
                        ],
                        chosen: chosen
                    ) { choice in
                        switch choice {
                        case "face": model.findTrackPart(item, .face)
                        case "body": model.findTrackPart(item, .body)
                        case "hand": model.findTrackPart(item, .hand)
                        case "tap":
                            model.withPickModels(.tracking) { model.picks.finger = .tapBox }
                        default:
                            model.picks.finger = .box
                            if model.picks.box == nil { model.startTrackBox(item) }
                        }
                    }
                    Text(hint)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.6))
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Button("Track") { model.trackItem(item) }
                        .font(.footnote.weight(.semibold))
                        .disabled(model.picks.box == nil || model.picks.finding)
                }
            }
        }
        .onAppear {
            if following == nil { model.startTrackBox(item) }
        }
    }

    private var chosen: String? {
        switch model.picks.finger {
        case .tapBox: "tap"
        case .box: "box"
        default: nil
        }
    }

    private var hint: String {
        if model.picks.finding { return "Finding…" }
        switch model.picks.finger {
        case .tapBox: return "Tap what to follow"
        case .box: return "Drag a box around what to follow, then Track"
        default: return "Pick what to follow"
        }
    }

    private func done() {
        model.picks.reset()
        close()
    }
}
