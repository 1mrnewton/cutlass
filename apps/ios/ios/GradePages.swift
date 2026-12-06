import SwiftUI

extension EditorModel {
    /// The selected picture's HSL, curves and wheels at the playhead.
    func grade(_ clip: String) -> ClipGrade? {
        let at = playheadUs
        return reading("grade:" + clip, atPlayhead: true, or: nil) { try $0.grade(clipId: clip, atUs: at) }
    }

    func setHsl(_ clip: String, _ color: Int, _ value: HslColor) {
        pause()
        let at = playheadUs
        edit { try $0.setHsl(clipId: clip, atUs: at, color: UInt8(color), value: value) }
    }

    func setCurve(_ clip: String, _ channel: Int, _ points: [GradePoint]) {
        pause()
        edit { try $0.setCurve(clipId: clip, channel: UInt8(channel), points: points) }
    }

    func setWheel(_ clip: String, _ wheel: Int, _ value: GradeWheel) {
        pause()
        let at = playheadUs
        edit { try $0.setWheel(clipId: clip, atUs: at, wheel: UInt8(wheel), value: value) }
    }
}

/// HSL: a dot for each colour, then its hue, saturation and lightness.
/// Each release is one undo step.
struct GradeHslPage: View {
    let model: EditorModel
    let clip: String

    @State private var color = 0
    /// The three values while a finger is on a slider.
    @State private var moving: HslColor?

    private static let names = hslColorNames()
    private static let swatches: [Color] = [
        Color(hex: "#E5484D"), Color(hex: "#F7863B"), Color(hex: "#F5D90A"), Color(hex: "#46A758"),
        Color(hex: "#05A2C2"), Color(hex: "#3E63DD"), Color(hex: "#8E4EC6"), Color(hex: "#D6409F"),
    ]

    var body: some View {
        let _ = model.edits
        let stored = model.grade(clip)?.hsl[safe: color] ?? HslColor(hue: 0, saturation: 0, lightness: 0)
        VStack(spacing: 10) {
            HStack(spacing: 0) {
                ForEach(Array(Self.swatches.enumerated()), id: \.offset) { index, swatch in
                    Button { color = index; moving = nil } label: {
                        Circle()
                            .fill(swatch)
                            .frame(width: 24, height: 24)
                            .overlay(Circle().strokeBorder(.white, lineWidth: color == index ? 2 : 0))
                            .frame(maxWidth: .infinity, minHeight: 32)
                    }
                    .accessibilityLabel(Self.names[safe: index] ?? "")
                    .accessibilityAddTraits(color == index ? .isSelected : [])
                }
            }
            row("Hue", \.hue, stored: stored)
            row("Saturation", \.saturation, stored: stored)
            row("Lightness", \.lightness, stored: stored)
        }
    }

    private func row(
        _ label: String, _ part: WritableKeyPath<HslColor, Double>, stored: HslColor
    ) -> some View {
        let value = (moving ?? stored)[keyPath: part]
        return HStack(spacing: 12) {
            Text(label).font(.footnote).frame(width: 74, alignment: .leading)
            Slider(
                value: Binding(
                    get: { (moving ?? stored)[keyPath: part] },
                    set: {
                        var next = moving ?? stored
                        next[keyPath: part] = $0
                        moving = next
                    }),
                in: -1...1
            ) { editing in
                guard !editing, let value = moving else { return }
                moving = nil
                model.setHsl(clip, color, value)
            }
            .tint(Palette.accent)
            .accessibilityLabel(label)
            Text("\(Int((value * 100).rounded()))")
                .font(.footnote.monospacedDigit())
                .frame(width: 36, alignment: .trailing)
        }
    }
}

/// Curves: RGB, red, green and blue. A touch on the curve's box picks up
/// the point under it or adds one there, and dragging moves it between its
/// neighbours; a long press on a point takes it off. Each release is one
/// undo step; Reset makes the curve straight.
struct GradeCurvesPage: View {
    let model: EditorModel
    let clip: String

    @State private var channel = 0
    /// The points and the one in hand while a finger is down.
    @State private var drag: (points: [GradePoint], index: Int)?

    private static let channels = ["RGB", "Red", "Green", "Blue"]
    private static let tints: [Color] = [.white, Color(hex: "#F05555"), Color(hex: "#55D06E"), Color(hex: "#5A8CF0")]

    var body: some View {
        let _ = model.edits
        let curve = model.grade(clip)?.curves[safe: channel]
        let stored = gradeCurvePoints(points: curve?.points ?? [])
        let points = drag?.points ?? stored
        let shape = drag.map { curveShape(points: $0.points) } ?? curve?.shape ?? curveShape(points: [])
        let tint = Self.tints[channel]
        VStack(spacing: 10) {
            HStack(spacing: 16) {
                ForEach(Array(Self.channels.enumerated()), id: \.offset) { index, name in
                    Button { channel = index } label: {
                        Text(name)
                            .font(.footnote.weight(channel == index ? .semibold : .regular))
                            .foregroundStyle(channel == index ? Self.tints[index] : .white.opacity(0.5))
                    }
                    .accessibilityAddTraits(channel == index ? .isSelected : [])
                }
                Spacer()
                Button("Reset") { model.setCurve(clip, channel, []) }
                    .font(.footnote)
                    .disabled((curve?.points ?? []).isEmpty)
            }
            GeometryReader { box in
                let size = box.size
                let at = { (point: GradePoint) in
                    CGPoint(x: point.x * size.width, y: (1 - point.y) * size.height)
                }
                ZStack {
                    RoundedRectangle(cornerRadius: 6).fill(Color(white: 0.15))
                    Path { grid in
                        for step in 1..<4 {
                            let x = size.width * Double(step) / 4
                            let y = size.height * Double(step) / 4
                            grid.move(to: CGPoint(x: x, y: 0))
                            grid.addLine(to: CGPoint(x: x, y: size.height))
                            grid.move(to: CGPoint(x: 0, y: y))
                            grid.addLine(to: CGPoint(x: size.width, y: y))
                        }
                    }
                    .stroke(.white.opacity(0.08), lineWidth: 1)
                    Path { line in
                        for (step, height) in shape.enumerated() {
                            let x = size.width * Double(step) / Double(max(shape.count - 1, 1))
                            let point = CGPoint(x: x, y: (1 - height) * size.height)
                            if step == 0 { line.move(to: point) } else { line.addLine(to: point) }
                        }
                    }
                    .stroke(tint, lineWidth: 2)
                    ForEach(Array(points.enumerated()), id: \.offset) { index, point in
                        Circle()
                            .fill(drag?.index == index ? tint : Color(white: 0.15))
                            .overlay(Circle().strokeBorder(tint, lineWidth: 2))
                            .frame(width: 14, height: 14)
                            .position(at(point))
                    }
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { touch in
                            let x = min(max(touch.location.x / size.width, 0), 1)
                            let y = min(max(1 - touch.location.y / size.height, 0), 1)
                            if var held = drag {
                                held.points = gradeMovePoint(
                                    points: held.points, index: UInt32(held.index), x: x, y: y)
                                drag = held
                            } else if let near = nearest(points, touch.startLocation, size) {
                                drag = (points, near)
                            } else if let added = gradeAddPoint(points: points, x: x, y: y) {
                                drag = (added.points, Int(added.index))
                            }
                        }
                        .onEnded { _ in
                            guard let held = drag else { return }
                            model.setCurve(clip, channel, held.points)
                            drag = nil
                        }
                )
                .simultaneousGesture(
                    LongPressGesture(minimumDuration: 0.5)
                        .onEnded { _ in
                            guard let held = drag else { return }
                            let fewer = gradeRemovePoint(points: held.points, index: UInt32(held.index))
                            drag = nil
                            if fewer.count < held.points.count { model.setCurve(clip, channel, fewer) }
                        }
                )
            }
            .frame(height: 150)
            .accessibilityLabel("\(Self.channels[channel]) curve")
        }
    }

    private func nearest(_ points: [GradePoint], _ touch: CGPoint, _ size: CGSize) -> Int? {
        var best: (Int, Double)?
        for (index, point) in points.enumerated() {
            let dx = point.x * size.width - touch.x
            let dy = (1 - point.y) * size.height - touch.y
            let distance = (dx * dx + dy * dy).squareRoot()
            if distance < 22, distance < (best?.1 ?? .infinity) { best = (index, distance) }
        }
        return best?.0
    }
}

/// Wheels: lift, gamma and gain, each a puck dragged in its circle and a
/// ring slider for its brightness. Each release is one undo step.
struct GradeWheelsPage: View {
    let model: EditorModel
    let clip: String

    @State private var moving: [Int: GradeWheel] = [:]

    private static let names = ["Lift", "Gamma", "Gain"]

    var body: some View {
        let _ = model.edits
        let wheels = model.grade(clip)?.wheels ?? []
        HStack(alignment: .top, spacing: 12) {
            ForEach(0..<3, id: \.self) { index in
                let stored = wheels[safe: index] ?? GradeWheel(x: 0, y: 0, luma: 0)
                wheel(index, stored: stored)
            }
        }
    }

    private func wheel(_ index: Int, stored: GradeWheel) -> some View {
        let value = moving[index] ?? stored
        return VStack(spacing: 6) {
            Text(Self.names[index]).font(.caption)
            GeometryReader { box in
                let radius = min(box.size.width, box.size.height) / 2
                let middle = CGPoint(x: box.size.width / 2, y: box.size.height / 2)
                ZStack {
                    Circle()
                        .fill(AngularGradient(
                            colors: [.red, .yellow, .green, .cyan, .blue, .purple, .red],
                            center: .center, angle: .degrees(0)))
                        .opacity(0.55)
                    Circle().fill(RadialGradient(
                        colors: [Color(white: 0.5), Color(white: 0.5).opacity(0)],
                        center: .center, startRadius: 0, endRadius: radius))
                    Circle()
                        .fill(.white)
                        .frame(width: 12, height: 12)
                        .shadow(radius: 2)
                        .position(x: middle.x + value.x * radius, y: middle.y - value.y * radius)
                }
                .contentShape(Circle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { touch in
                            var x = (touch.location.x - middle.x) / radius
                            var y = (middle.y - touch.location.y) / radius
                            let length = (x * x + y * y).squareRoot()
                            if length > 1 { x /= length; y /= length }
                            moving[index] = GradeWheel(x: x, y: y, luma: (moving[index] ?? stored).luma)
                        }
                        .onEnded { _ in
                            guard let held = moving[index] else { return }
                            moving[index] = nil
                            model.setWheel(clip, index, held)
                        }
                )
                .onTapGesture(count: 2) {
                    model.setWheel(clip, index, GradeWheel(x: 0, y: 0, luma: value.luma))
                }
            }
            .aspectRatio(1, contentMode: .fit)
            Slider(
                value: Binding(
                    get: { (moving[index] ?? stored).luma },
                    set: {
                        let now = moving[index] ?? stored
                        moving[index] = GradeWheel(x: now.x, y: now.y, luma: $0)
                    }),
                in: -1...1
            ) { editing in
                guard !editing, let held = moving[index] else { return }
                moving[index] = nil
                model.setWheel(clip, index, held)
            }
            .tint(Palette.accent)
            .accessibilityLabel("\(Self.names[index]) brightness")
        }
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Self.names[index])
    }
}

extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}
