import SwiftUI

/// The kinds not open while one is, each a thin line by main where its
/// clips are, as Rust lays them out: the picture kinds above main, the
/// last nearest it, audio below.
///
/// Only what lies in `window` is built, or all of it without one: SwiftUI
/// slides every view of a row on each step of the playhead, and a captioned
/// project has a span for each caption. A finger or VoiceOver reaches none
/// of them, so none is needed out of sight. A long span is cut to the window
/// too: beside one 60 seconds long, SwiftUI may leave the other kinds' lines
/// undrawn (seen in the iOS 27.2 simulator).
struct KindLines: View {
    let lines: [TimelineLine]
    let window: ClosedRange<Int64>?
    /// Points for a microsecond.
    let pixelSize: Double
    /// Main's height in points.
    let height: CGFloat

    var body: some View {
        let above = lines.filter(\.above)
        let below = lines.filter { !$0.above }
        ZStack(alignment: .topLeading) {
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
        let near = shown(line)
        let _ = Built.line(line.group, spans: near.count)
        return ForEach(near, id: \.startUs) { span in
            let from = max(span.startUs, window?.lowerBound ?? span.startUs)
            let to = min(span.endUs, window?.upperBound ?? span.endUs)
            Capsule()
                .fill(KindLine.color(line.group))
                .frame(width: max(x(to - from), KindLine.thickness), height: KindLine.thickness)
                .offset(x: x(from), y: y)
        }
    }

    /// The spans of `line` that touch the window. No two start together.
    private func shown(_ line: TimelineLine) -> [LineSpan] {
        guard let window else { return line.spans }
        return line.spans.filter { $0.startUs <= window.upperBound && $0.endUs >= window.lowerBound }
    }

    private func x(_ time: Int64) -> CGFloat {
        CGFloat(Double(time) * pixelSize)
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
