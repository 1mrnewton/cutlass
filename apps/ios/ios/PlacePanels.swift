import SwiftUI
import UIKit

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

    /// Put `clip` at `place` among the clips it overlaps, 0 the front.
    func arrange(_ clip: String, to place: Int) {
        pause()
        let place = UInt32(max(place, 0))
        edit { try $0.arrangeTo(clipId: clip, place: place) }
    }

    /// The Layers cards for `clip`, front first, read again after an edit.
    func layerStack(of clip: String) -> [LayerCard] {
        reading("layers:" + clip, or: []) { try $0.layerStack(clipId: clip) }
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

/// Layers: the clip and the clips of its kind it overlaps, as cards, the
/// front at the left. Hold a card and drag it to a new place, or send the
/// clip to the front or the back. Each drop or tap is one undo step.
struct LayersPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    /// The card held, where it started, and how far the finger has gone.
    @State private var held: (id: String, from: Int, dx: CGFloat)?
    @State private var tick = UISelectionFeedbackGenerator()
    @AppStorage("layersHintShown") private var hintShown = false

    private static let card: CGFloat = 64
    private static let gap: CGFloat = 8

    var body: some View {
        let cards = model.layerStack(of: clip)
        PanelFrame(title: "Arrange layers", close: close) {
            VStack(spacing: 10) {
                if !hintShown && cards.count > 1 {
                    Text("Hold a card and drag it")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.6))
                }
                HStack(spacing: 10) {
                    end("Bring to front", icon: "layerFront", step: .front)
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: Self.gap) {
                            ForEach(Array(cards.enumerated()), id: \.element.id) { index, card in
                                cardView(card, index: index, count: cards.count)
                            }
                        }
                        .padding(.vertical, 6)
                        .padding(.horizontal, 2)
                    }
                    .scrollDisabled(held != nil)
                    end("Send to back", icon: "layerBack", step: .back)
                }
                HStack {
                    Text("Front").font(.caption2)
                    Spacer()
                    Text("Back").font(.caption2)
                }
                .foregroundStyle(.white.opacity(0.45))
                .padding(.horizontal, 64)
            }
        }
    }

    /// Where the held card would land, and how far each other card moves to
    /// make room for it.
    private func landing(count: Int) -> Int? {
        guard let held else { return nil }
        let steps = Int((held.dx / (Self.card + Self.gap)).rounded())
        return min(max(held.from + steps, 0), count - 1)
    }

    private func shift(_ index: Int, count: Int) -> CGFloat {
        guard let held, let to = landing(count: count), index != held.from else { return 0 }
        let step = Self.card + Self.gap
        if held.from < to, index > held.from, index <= to { return -step }
        if held.from > to, index < held.from, index >= to { return step }
        return 0
    }

    private func cardView(_ card: LayerCard, index: Int, count: Int) -> some View {
        let isHeld = held?.id == card.id
        return LayerCardView(card: card, model: model)
            .frame(width: Self.card, height: Self.card + 18)
            .scaleEffect(isHeld ? 1.08 : 1)
            .shadow(radius: isHeld ? 6 : 0)
            .offset(x: isHeld ? held?.dx ?? 0 : shift(index, count: count))
            .zIndex(isHeld ? 1 : 0)
            .animation(.easeInOut(duration: 0.15), value: shift(index, count: count))
            .gesture(
                LongPressGesture(minimumDuration: 0.25)
                    .sequenced(before: DragGesture(minimumDistance: 0))
                    .onChanged { value in
                        guard case .second(true, let drag) = value else { return }
                        let before = landing(count: count)
                        held = (card.id, index, drag?.translation.width ?? 0)
                        if before != landing(count: count) { tick.selectionChanged() }
                    }
                    .onEnded { _ in
                        defer { held = nil }
                        guard let held, let to = landing(count: count), to != held.from else { return }
                        hintShown = true
                        model.arrange(held.id, to: to)
                    }
            )
            .accessibilityElement(children: .combine)
            .accessibilityLabel("\(card.name), layer \(index + 1) of \(count)")
            .accessibilityAction(named: "Forward") { if index > 0 { model.arrange(card.id, to: index - 1) } }
            .accessibilityAction(named: "Backward") { model.arrange(card.id, to: index + 1) }
    }

    private func end(_ label: String, icon: String, step: LayerStep) -> some View {
        Button { model.arrange(clip, step) } label: {
            VStack(spacing: 4) {
                HugeIcon(icon, size: 20)
                Text(label).font(.system(size: 9)).lineLimit(2).multilineTextAlignment(.center)
            }
            .frame(width: 54, height: 64)
            .background(Color(white: 0.15), in: RoundedRectangle(cornerRadius: 6))
        }
        .accessibilityLabel(label)
    }
}

/// One clip on the Layers sheet: its picture when the timeline has one,
/// else its kind's colour, its kind and its name; ringed when it is the
/// clip the sheet was opened for.
private struct LayerCardView: View {
    let card: LayerCard
    let model: EditorModel

    var body: some View {
        VStack(spacing: 4) {
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 6).fill(fill)
                if let key = model.films[card.id]?.first?.key, let image = model.thumbs[key] {
                    Image(decorative: image, scale: 1)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: 64, height: 64)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                } else {
                    Text(card.name)
                        .font(.system(size: 10, weight: .medium))
                        .lineLimit(3)
                        .padding(5)
                }
                Text(kindLabel)
                    .font(.system(size: 8, weight: .bold))
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 3))
                    .padding(3)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
            }
            .frame(width: 64, height: 64)
            .overlay {
                RoundedRectangle(cornerRadius: 6)
                    .strokeBorder(.white, lineWidth: card.selected ? 2 : 0)
            }
            Text(card.name)
                .font(.system(size: 9))
                .lineLimit(1)
                .foregroundStyle(.white.opacity(0.75))
        }
    }

    private var kindLabel: String {
        switch card.kind {
        case .video: "Video"
        case .sticker: "Sticker"
        case .text: "Text"
        default: "Clip"
        }
    }

    private var fill: Color {
        switch card.kind {
        case .video: Color(red: 30 / 255, green: 76 / 255, blue: 81 / 255)
        case .text: Color(red: 120 / 255, green: 84 / 255, blue: 40 / 255)
        default: Color(white: 0.3)
        }
    }
}
