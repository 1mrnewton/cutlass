import SwiftUI

/// A row of a panel: a slider's name, the slider, and what it is set to.
/// The name's column grows with the text size. At the accessibility sizes
/// the name and the value stand over the slider, which then has the width.
struct SliderRow<Control: View, End: View>: View {
    let name: String
    /// The name's column at the usual text size.
    let width: CGFloat
    let color: Color
    @ViewBuilder let control: Control
    @ViewBuilder let end: End

    @Environment(\.dynamicTypeSize) private var size
    @ScaledMetric(relativeTo: .footnote) private var scale = 1.0

    init(
        _ name: String, width: CGFloat, color: Color = .white,
        @ViewBuilder control: () -> Control, @ViewBuilder end: () -> End
    ) {
        self.name = name
        self.width = width
        self.color = color
        self.control = control()
        self.end = end()
    }

    var body: some View {
        // Larger text than this would leave the picture no height under the
        // panels with four of these rows.
        row.dynamicTypeSize(...DynamicTypeSize.accessibility1)
    }

    @ViewBuilder private var row: some View {
        if size.isAccessibilitySize {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 12) {
                    title.layoutPriority(1)
                    Spacer(minLength: 0)
                    end
                }
                control
            }
        } else {
            HStack(spacing: 12) {
                title.frame(width: width * max(scale, 1), alignment: .leading)
                control
                end
            }
        }
    }

    private var title: some View {
        Text(name)
            .font(.footnote)
            .lineLimit(1)
            .minimumScaleFactor(0.8)
            // Smaller only for want of width, not of height.
            .fixedSize(horizontal: false, vertical: true)
            .foregroundStyle(color)
    }
}

extension View {
    /// The height `count` slider rows take at the accessibility text sizes,
    /// where a row stands its name over its slider, and `more`: for a box
    /// that keeps its height whether it holds one row, two or none. At the
    /// usual sizes the view is left as it is.
    func sliderRoom(_ count: Int, more: CGFloat = 0) -> some View {
        modifier(SliderRoom(count: count, more: more))
    }
}

private struct SliderRoom: ViewModifier {
    let count: Int
    let more: CGFloat
    @Environment(\.dynamicTypeSize) private var size

    func body(content: Content) -> some View {
        ZStack(alignment: .top) {
            if size.isAccessibilitySize {
                // Measured, not worked out: the rows themselves, unseen.
                VStack(spacing: 6) {
                    ForEach(0..<count, id: \.self) { _ in
                        SliderRow(" ", width: 0) {
                            Slider(value: .constant(0))
                        } end: {
                            Text(" ").font(.caption.monospacedDigit())
                        }
                    }
                }
                .padding(.top, more)
                .hidden()
                .accessibilityHidden(true)
            }
            content
        }
    }
}
