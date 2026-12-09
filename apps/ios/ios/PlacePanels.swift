import SwiftUI

extension EditorModel {
    /// Where the selected clip sits at the playhead; nil for a clip with no
    /// place on the canvas.
    func place(of clip: String) -> ClipPlace? {
        let at = playheadUs
        return reading("place:" + clip, atPlayhead: true, or: nil) { try $0.place(clipId: clip, atUs: at) }
    }

    func setPlace(_ clip: String, _ change: PlaceChange) {
        pause()
        let at = playheadUs
        edit { try $0.setPlace(clipId: clip, atUs: at, change: change) }
    }

    func arrange(_ clip: String, _ step: LayerStep) {
        pause()
        edit { try $0.arrange(clipId: clip, step: step) }
    }
}

/// The Basic page: the clip's place in canvas pixels from the middle, its
/// size and its turn, each typed or dragged, and a Reset. A keyed clip is
/// keyed at the playhead, as a drag on the stage does. Each change is one
/// undo step.
struct BasicPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    /// The slider values while a finger is on them.
    @State private var scale: Double?
    @State private var turn: Double?
    @State private var blur: Double?

    private static let scales = placeScaleRange()
    private static let mostBlur = maxMoveBlur()

    var body: some View {
        let _ = model.edits
        let _ = model.playheadUs
        PanelFrame(title: "Basic", close: close) {
            if let place = model.place(of: clip) {
                VStack(spacing: 12) {
                    HStack(spacing: 10) {
                        NumberField(label: "X", value: place.x, unit: "") { x in
                            model.setPlace(clip, .position(x: x, y: place.y))
                        }
                        NumberField(label: "Y", value: place.y, unit: "") { y in
                            model.setPlace(clip, .position(x: place.x, y: y))
                        }
                    }
                    row("Scale", shown: "\(Int(((scale ?? place.scale) * 100).rounded()))%") {
                        Slider(
                            value: Binding(get: { scale ?? place.scale }, set: { scale = $0 }),
                            in: Self.scales[0]...min(Self.scales[1], 5)
                        ) { editing in
                            guard !editing, let value = scale else { return }
                            scale = nil
                            model.setPlace(clip, .scale(scale: (value * 100).rounded() / 100))
                        }
                    }
                    row("Rotate", shown: "\(Int((turn ?? place.rotation).rounded()))°") {
                        Slider(
                            value: Binding(get: { turn ?? place.rotation }, set: { turn = $0 }),
                            in: 0...359
                        ) { editing in
                            guard !editing, let value = turn else { return }
                            turn = nil
                            model.setPlace(clip, .rotation(degrees: value.rounded()))
                        }
                    }
                    // How much of its own travel smears the clip: 100% is
                    // a frame's, as on the desktop.
                    if let moveBlur = model.moveBlur(clip) {
                        row("Move blur", shown: "\(Int(((blur ?? moveBlur) * 100).rounded()))%") {
                            Slider(
                                value: Binding(get: { blur ?? moveBlur }, set: { blur = $0 }),
                                in: 0...Self.mostBlur
                            ) { editing in
                                guard !editing, let value = blur else { return }
                                blur = nil
                                model.setMoveBlur(clip, (value * 100).rounded() / 100)
                            }
                            .accessibilityLabel("Move blur")
                        }
                    }
                    HStack {
                        Spacer()
                        Button("Reset") { model.setPlace(clip, .reset) }
                            .font(.footnote)
                    }
                }
            } else {
                Text("Select a picture, title or sticker to place it")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.6))
                    .frame(height: 64)
            }
        }
    }

    private func row(_ label: String, shown: String, @ViewBuilder slider: () -> some View) -> some View {
        HStack(spacing: 12) {
            Text(label).font(.footnote).frame(width: 64, alignment: .leading)
            slider().tint(Palette.accent)
            Text(shown).font(.footnote.monospacedDigit()).frame(width: 48, alignment: .trailing)
        }
    }
}

/// A number typed in a field, sent when the keyboard's return is pressed
/// or the field is left.
private struct NumberField: View {
    let label: String
    let value: Double
    let unit: String
    let send: (Double) -> Void

    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        HStack(spacing: 6) {
            Text(label).font(.footnote).foregroundStyle(.white.opacity(0.6))
            TextField(label, text: $text)
                .keyboardType(.numbersAndPunctuation)
                .font(.footnote.monospacedDigit())
                .focused($focused)
                .onSubmit(commit)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
        .onAppear { text = shown }
        .onChange(of: value) { _, _ in if !focused { text = shown } }
        .onChange(of: focused) { _, focused in if !focused { commit() } }
        .accessibilityLabel(label)
    }

    private var shown: String { String(Int(value.rounded())) + unit }

    private func commit() {
        guard let typed = Double(text.trimmingCharacters(in: .whitespaces)), typed != value.rounded()
        else {
            text = shown
            return
        }
        send(typed)
    }
}

/// Layers: move the clip up or down among the clips of its kind it
/// overlaps, a step or all the way. Each is one undo step.
struct LayersPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        PanelFrame(title: "Layers", close: close) {
            HStack(spacing: 8) {
                button("Bring to front", icon: "layerFront", step: .front)
                button("Forward", icon: "layerForward", step: .forward)
                button("Backward", icon: "layerBackward", step: .backward)
                button("Send to back", icon: "layerBack", step: .back)
            }
        }
    }

    private func button(_ label: String, icon: String, step: LayerStep) -> some View {
        Button { model.arrange(clip, step) } label: {
            VStack(spacing: 6) {
                HugeIcon(icon, size: 22)
                Text(label).font(.caption2).lineLimit(1).minimumScaleFactor(0.7)
            }
            .frame(maxWidth: .infinity, minHeight: 64)
            .background(Color(white: 0.15), in: RoundedRectangle(cornerRadius: 6))
        }
        .accessibilityLabel(label)
    }
}
