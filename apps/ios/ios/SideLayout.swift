import SwiftUI

/// What a view of the editor is, for [`SideLayout`].
enum EditorPart {
    /// The picture, which takes what height the others leave.
    case preview
    /// A row that keeps its own height, such as the transport.
    case row
    case strip
    /// A tool bar, along the foot.
    case bar
    /// A tool's panel: any view not named.
    case panel
}

private struct EditorPartKey: LayoutValueKey {
    static let defaultValue = EditorPart.panel
}

extension View {
    func editorPart(_ part: EditorPart) -> some View { layoutValue(key: EditorPartKey.self, value: part) }
}

/// The editor on a phone on its side, about 300 points high under its bar:
/// a tool's panel stands beside the picture and the timeline rather than
/// under them, where it left them no height at all.
struct SideLayout: Layout {
    /// The strip beside a panel shows main and one more row; the picture
    /// has the rest of a higher screen.
    private static let stripMost: CGFloat = 140
    /// Panels are laid out for a phone held upright, so they get as much
    /// width as a small one has where they can.
    private static let panelLeast: CGFloat = 360

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let panels = subviews.filter { $0[EditorPartKey.self] == .panel }
        let bars = subviews.filter { $0[EditorPartKey.self] == .bar }
        let side = panels.isEmpty ? 0 : max(bounds.width / 2, min(Self.panelLeast, bounds.width * 0.6))
        let width = bounds.width - side
        let high = { (view: LayoutSubview, width: CGFloat) -> CGFloat in
            view.sizeThatFits(ProposedViewSize(width: width, height: nil)).height
        }
        for panel in panels {
            panel.place(
                at: CGPoint(x: bounds.maxX - side, y: bounds.minY),
                proposal: ProposedViewSize(width: side, height: bounds.height))
        }
        let foot = panels.isEmpty ? bars.map { high($0, bounds.width) }.max() ?? 0 : 0
        for bar in bars {
            bar.place(
                at: CGPoint(x: bounds.minX, y: bounds.maxY - foot),
                proposal: ProposedViewSize(width: bounds.width, height: foot))
        }
        let rows = subviews.reduce(0) { $1[EditorPartKey.self] == .row ? $0 + high($1, width) : $0 }
        let room = max(bounds.height - foot - rows, 0)
        // Over the keyboard there is height for one: the picture shows the
        // words as they are typed.
        let strip = panels.isEmpty ? room / 2 : room < Self.stripMost ? 0 : min(room / 2, Self.stripMost)
        var top = bounds.minY
        for view in subviews {
            let height: CGFloat
            switch view[EditorPartKey.self] {
            case .preview: height = room - strip
            case .strip: height = strip
            case .row: height = high(view, width)
            case .bar, .panel: continue
            }
            view.place(
                at: CGPoint(x: bounds.minX, y: top), proposal: ProposedViewSize(width: width, height: height))
            top += height
        }
    }
}

extension EnvironmentValues {
    /// Tool panels stand beside the picture, in a height that can be less
    /// than their own: what is under their title scrolls.
    @Entry var panelBeside = false
}

/// Scrolls a panel's content when the panel stands beside the picture.
struct ScrollsBeside: ViewModifier {
    @Environment(\.panelBeside) private var beside

    func body(content: Content) -> some View {
        if beside {
            ScrollView {
                content.frame(maxWidth: .infinity, alignment: .leading)
            }
            .scrollBounceBehavior(.basedOnSize)
        } else {
            content
        }
    }
}
