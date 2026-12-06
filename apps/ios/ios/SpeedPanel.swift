import SwiftUI

extension EditorModel {
    /// How `clip` plays, or nil for a clip with no speed.
    func clipSpeed(_ clip: String) -> ClipSpeed? {
        reading("speed:" + clip, or: nil) { try $0.speed(clipId: clip) }
    }

    /// How long `clip` would run on `curve`; nil when it cannot. Until the
    /// length for this curve lands, the last one read shows.
    func speedLength(_ clip: String, curve: [CurvePoint]) -> Int64? {
        reading("speedLength:" + clip, also: curve, or: nil) {
            try $0.speedLength(clipId: clip, curve: curve)
        }
    }

    func setSpeedCurve(_ clip: String, _ curve: [CurvePoint]) {
        pause()
        edit { try $0.setSpeedCurve(clipId: clip, curve: curve) }
    }

    func setSpeedPreset(_ clip: String, _ id: String) {
        pause()
        edit { try $0.setSpeedPreset(clipId: clip, id: id) }
    }

    func setChangePitch(_ clip: String, _ on: Bool) {
        edit { try $0.setChangePitch(clipId: clip, on: on) }
    }
}

/// Speed: Normal plays the clip at one speed from 0.1× to 100×; Curve runs
/// a video on a preset or a curve shaped point by point. The clip's length
/// before and after shows on top, and whether the pitch follows the speed.
struct SpeedPanel: View {
    let model: EditorModel
    let clip: Clip
    let close: () -> Void
    @State private var tab: Tab = .normal

    enum Tab: String, CaseIterable {
        case normal = "Normal"
        case curve = "Curve"
    }

    init(model: EditorModel, clip: Clip, close: @escaping () -> Void) {
        self.model = model
        self.clip = clip
        self.close = close
        let curved = !(model.clipSpeed(clip.id)?.curve.isEmpty ?? true)
        _tab = State(initialValue: curved ? .curve : .normal)
    }

    var body: some View {
        // Read again after every edit, undo included.
        let _ = model.edits
        let speed = model.clipSpeed(clip.id)
        PanelFrame(title: "Speed", close: close) {
            if speed?.takesCurve == true {
                Picker("Speed", selection: $tab) {
                    ForEach(Tab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
            }
            if let speed {
                if tab == .curve, speed.takesCurve {
                    CurvePage(model: model, clip: clip, speed: speed)
                } else {
                    NormalPage(model: model, clip: clip, speed: speed)
                }
                Toggle("Change audio pitch", isOn: Binding(
                    get: { speed.changePitch },
                    set: { model.setChangePitch(clip.id, $0) }
                ))
                .font(.footnote)
                .tint(Palette.accent)
            }
        }
        // The speed is read off the main thread: a curve read for the
        // first time opens on Curve, as one known at the start does.
        .onChange(of: speed) { old, new in
            if old == nil, new?.curve.isEmpty == false { tab = .curve }
        }
    }
}

/// "Duration a → b".
private struct LengthLine: View {
    let before: Int64
    let after: Int64
    var trailing: String?

    var body: some View {
        HStack(spacing: 6) {
            Text("Duration").foregroundStyle(.white.opacity(0.55))
            Text(seconds(before)).foregroundStyle(.white.opacity(0.55))
            HugeIcon("arrowRight", size: 14).foregroundStyle(Palette.accent)
            Text(seconds(after))
            Spacer()
            if let trailing {
                Text(trailing).font(.footnote.weight(.semibold).monospacedDigit())
            }
        }
        .font(.footnote.monospacedDigit())
        .accessibilityElement(children: .combine)
    }
}

private func seconds(_ micros: Int64) -> String {
    String(format: "%.1fs", Double(micros) / 1_000_000)
}

private func speedLabel(_ speed: Double) -> String {
    let text = speed == speed.rounded() ? String(Int(speed)) : String(format: "%g", speed)
    return text + "×"
}

/// One speed on a scale whose marks sit the same distance apart.
private struct NormalPage: View {
    let model: EditorModel
    let clip: Clip
    let speed: ClipSpeed
    @State private var position: Double

    static let marks: [Double] = [0.1, 1, 2, 5, 10, 100]
    /// Space at each end of the scale, so its end labels fit.
    private static let inset: CGFloat = 20

    init(model: EditorModel, clip: Clip, speed: ClipSpeed) {
        self.model = model
        self.clip = clip
        self.speed = speed
        _position = State(initialValue: speedPosition(speed: speed.speed))
    }

    var body: some View {
        VStack(spacing: 10) {
            LengthLine(
                before: speed.sourceUs, after: newLength,
                trailing: speedLabel(speedAt(position: position)))
            if !speed.curve.isEmpty {
                Text("The clip runs on a curve; a speed here replaces it.")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.55))
            }
            scale
        }
        .onChange(of: speed.speed) { _, speed in position = speedPosition(speed: speed) }
    }

    /// The source length stays; the timeline length follows the speed.
    private var newLength: Int64 {
        Int64(Double(speed.sourceUs) / max(speedAt(position: position), 0.01))
    }

    private var scale: some View {
        GeometryReader { geometry in
            let width = geometry.size.width - 2 * Self.inset
            let thumbX = Self.inset + width * position
            ZStack(alignment: .topLeading) {
                Canvas { context, size in
                    let minors = 35
                    for index in 0...minors {
                        let fraction = Double(index) / Double(minors)
                        let major = index % 7 == 0
                        let x = Self.inset + width * fraction
                        var line = Path()
                        line.move(to: CGPoint(x: x, y: major ? 6 : 10))
                        line.addLine(to: CGPoint(x: x, y: major ? 26 : 22))
                        context.stroke(
                            line, with: .color(.white.opacity(major ? 0.8 : 0.35)), lineWidth: 1.5)
                    }
                    for (index, mark) in Self.marks.enumerated() {
                        let x = Self.inset + width * Double(index) / Double(Self.marks.count - 1)
                        context.draw(
                            Text(speedLabel(mark)).font(.caption.monospacedDigit())
                                .foregroundStyle(.white.opacity(0.75)),
                            at: CGPoint(x: x, y: size.height - 8))
                    }
                }
                Circle()
                    .strokeBorder(Palette.accent, lineWidth: 3)
                    .background(Circle().fill(Color(white: 0.11)))
                    .frame(width: 24, height: 24)
                    .offset(x: thumbX - 12, y: 4)
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        position = Self.snapped(
                            min(max((drag.location.x - Self.inset) / width, 0), 1), width: width)
                    }
                    .onEnded { _ in
                        model.setSpeed(clip.id, speedAt(position: position))
                    }
            )
        }
        .frame(height: 58)
        .accessibilityElement()
        .accessibilityLabel("Speed")
        .accessibilityValue(speedLabel(speedAt(position: position)))
        .accessibilityAdjustableAction { direction in
            let step = 0.2 / 7
            position = min(max(position + (direction == .increment ? step : -step), 0), 1)
            model.setSpeed(clip.id, speedAt(position: position))
        }
    }

    /// A position within 8 points of a mark lands on the mark.
    private static func snapped(_ position: Double, width: CGFloat) -> Double {
        let gaps = Double(marks.count - 1)
        let nearest = (position * gaps).rounded() / gaps
        return abs(nearest - position) * width < 8 ? nearest : position
    }
}

/// The presets, Custom, and the graph to shape the curve on.
private struct CurvePage: View {
    let model: EditorModel
    let clip: Clip
    let speed: ClipSpeed
    /// The curve while a finger moves a point; nil shows the stored one.
    @State private var dragged: [CurvePoint]?
    /// The point the finger holds or last held.
    @State private var held: Int?
    /// The curve this page last sent; any other one (an undo) lets go of
    /// the held point, which may now name another.
    @State private var sent: [CurvePoint]?

    private let presets = speedCurvePresets()

    var body: some View {
        let curve = dragged ?? speed.curve
        VStack(spacing: 10) {
            LengthLine(
                before: speed.sourceUs,
                after: model.speedLength(clip.id, curve: curve) ?? speed.lengthUs,
                trailing: held.flatMap { curve.indices.contains($0) ? speedLabel(curve[$0].y) : nil })
            tiles
            if curve.isEmpty {
                Text("Pick a curve to speed the clip up and slow it down as it plays.")
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.55))
                    .frame(maxWidth: .infinity, minHeight: 120)
            } else {
                graph(curve)
                HStack {
                    Button("Reset") {
                        held = nil
                        model.setSpeedCurve(clip.id, evenSpeedCurve())
                    }
                    Spacer()
                    if let held, curve.indices.contains(held), held > 0, held < curve.count - 1 {
                        Button("Delete point") {
                            if let left = removeCurvePoint(points: curve, index: UInt32(held)) {
                                self.held = nil
                                model.setSpeedCurve(clip.id, left)
                            }
                        }
                    } else {
                        Text("Tap to add a point, drag one to shape it.")
                            .foregroundStyle(.white.opacity(0.55))
                    }
                }
                .font(.caption)
            }
        }
        .onChange(of: speed.curve) { _, now in
            if now != sent { held = nil }
        }
    }

    private var tiles: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 10) {
                tile("None", points: nil, chosen: speed.curve.isEmpty) {
                    held = nil
                    model.setSpeedCurve(clip.id, [])
                }
                ForEach(presets, id: \.id) { preset in
                    tile(preset.label, points: preset.points, chosen: speed.preset == preset.id) {
                        held = nil
                        model.setSpeedPreset(clip.id, preset.id)
                    }
                }
                tile(
                    "Custom", points: evenSpeedCurve(),
                    chosen: !speed.curve.isEmpty && speed.preset.isEmpty
                ) {
                    guard speed.curve.isEmpty || !speed.preset.isEmpty else { return }
                    held = nil
                    model.setSpeedCurve(clip.id, speed.curve.isEmpty ? evenSpeedCurve() : speed.curve)
                }
            }
            .padding(.horizontal, 2)
        }
    }

    private func tile(
        _ label: String, points: [CurvePoint]?, chosen: Bool, pick: @escaping () -> Void
    ) -> some View {
        Button(action: pick) {
            VStack(spacing: 4) {
                ZStack {
                    RoundedRectangle(cornerRadius: 8).fill(Color(white: 0.17))
                    if let points {
                        Canvas { context, size in
                            context.stroke(
                                line(points, in: CGRect(origin: .zero, size: size).insetBy(dx: 6, dy: 8)),
                                with: .color(.yellow), lineWidth: 1.5)
                        }
                    } else {
                        Image(systemName: "nosign").foregroundStyle(.white.opacity(0.6))
                    }
                }
                .frame(width: 56, height: 44)
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .strokeBorder(chosen ? Palette.accent : .clear, lineWidth: 2))
                Text(label).font(.caption2).lineLimit(1)
            }
            .frame(width: 60)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    /// The curve's line, sampled in Rust so it bends as the log scale bends it.
    private func line(_ points: [CurvePoint], in rect: CGRect) -> Path {
        var path = Path()
        for (index, step) in curveLine(points: points).enumerated() {
            let at = CGPoint(x: rect.minX + step.x * rect.width, y: rect.maxY - step.y * rect.height)
            if index == 0 { path.move(to: at) } else { path.addLine(to: at) }
        }
        return path
    }

    private func place(_ point: CurvePoint, in rect: CGRect) -> CGPoint {
        CGPoint(
            x: rect.minX + point.x * rect.width,
            y: rect.maxY - curveHeight(speed: point.y) * rect.height)
    }

    private func graph(_ curve: [CurvePoint]) -> some View {
        GeometryReader { geometry in
            let rect = CGRect(origin: .zero, size: geometry.size).insetBy(dx: 10, dy: 10)
            ZStack {
                Canvas { context, _ in
                    for (speed, label) in [(10.0, "10×"), (1.0, "1×"), (0.1, "0.1×")] {
                        let y = rect.maxY - curveHeight(speed: speed) * rect.height
                        var guide = Path()
                        guide.move(to: CGPoint(x: rect.minX, y: y))
                        guide.addLine(to: CGPoint(x: rect.maxX, y: y))
                        context.stroke(
                            guide, with: .color(.white.opacity(speed == 1 ? 0.35 : 0.15)),
                            style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
                        context.draw(
                            Text(label).font(.caption2).foregroundStyle(.white.opacity(0.5)),
                            at: CGPoint(x: rect.minX + 14, y: y + (speed == 10 ? 8 : -8)))
                    }
                    context.stroke(line(curve, in: rect), with: .color(.yellow), lineWidth: 2)
                    for (index, point) in curve.enumerated() {
                        let at = place(point, in: rect)
                        let dot = Path(ellipseIn: CGRect(x: at.x - 6, y: at.y - 6, width: 12, height: 12))
                        context.fill(dot, with: .color(index == held ? .white : .black))
                        context.stroke(dot, with: .color(.white), lineWidth: 2)
                    }
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in moved(drag, curve: curve, rect: rect) }
                    .onEnded { drag in ended(drag, rect: rect) }
            )
        }
        .frame(height: 130)
        .background(Color(white: 0.08), in: RoundedRectangle(cornerRadius: 8))
        .accessibilityLabel("Speed curve")
    }

    private func share(_ x: CGFloat, in rect: CGRect) -> Double {
        min(max((x - rect.minX) / rect.width, 0), 1)
    }

    private func moved(_ drag: DragGesture.Value, curve: [CurvePoint], rect: CGRect) {
        if dragged == nil {
            // A finger landing within reach of a point takes it.
            let reach = 22 / rect.width
            let start = share(drag.startLocation.x, in: rect)
            let near = curvePointNear(points: curve, x: start, reach: reach).map(Int.init)
            guard let near else { return }
            held = near
            dragged = curve
        }
        guard let held, let now = dragged else { return }
        let up = (rect.maxY - drag.location.y) / rect.height
        if let shaped = dragCurvePoint(
            points: now, index: UInt32(held), x: share(drag.location.x, in: rect),
            y: curveSpeedOfHeight(height: up))
        {
            dragged = shaped
        }
    }

    private func ended(_ drag: DragGesture.Value, rect: CGRect) {
        if let shaped = dragged {
            dragged = nil
            sent = shaped
            model.setSpeedCurve(clip.id, shaped)
            return
        }
        // A tap off the points adds one on the line.
        let moved = abs(drag.translation.width) + abs(drag.translation.height)
        guard moved < 6,
              let added = addCurvePoint(points: speed.curve, x: share(drag.location.x, in: rect))
        else { return }
        held = added.firstIndex { abs($0.x - share(drag.location.x, in: rect)) < 1e-9 }
        sent = added
        model.setSpeedCurve(clip.id, added)
    }
}
