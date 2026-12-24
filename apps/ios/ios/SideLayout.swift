import SwiftUI

/// What a view of the editor is, for [`SideLayout`] and [`UprightLayout`].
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

/// The editor on a phone held upright once the grip has set the picture's
/// height: the views under one another, the picture as high as was asked
/// for where there is room. A tool's panel is much higher than the bar the
/// height was chosen over, so with one open the picture gives way until the
/// panel is gone. As a fixed height it left the strip none and pushed the
/// panel off the screen's foot.
struct UprightLayout: Layout {
    /// The picture's height as asked for.
    let picture: CGFloat
    /// The least the strip keeps.
    let stripLeast: CGFloat

    /// The picture's share of the `room` it has with the strip: what was
    /// asked for, less what the strip needs. Where there is not enough for
    /// both, as over the keyboard, each has half, as at the usual size.
    static func picture(_ asked: CGFloat, in room: CGFloat, stripLeast: CGFloat) -> CGFloat {
        max(min(asked, max(room - stripLeast, room / 2)), 0)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let own = ProposedViewSize(width: bounds.width, height: nil)
        let heights = subviews.map { view -> CGFloat in
            switch view[EditorPartKey.self] {
            case .preview, .strip: 0
            case .row, .bar, .panel: view.sizeThatFits(own).height
            }
        }
        let room = max(bounds.height - heights.reduce(0, +), 0)
        let preview = Self.picture(picture, in: room, stripLeast: stripLeast)
        var top = bounds.minY
        for (view, own) in zip(subviews, heights) {
            let height = switch view[EditorPartKey.self] {
            case .preview: preview
            case .strip: room - preview
            case .row, .bar, .panel: own
            }
            view.place(
                at: CGPoint(x: bounds.midX, y: top), anchor: .top,
                proposal: ProposedViewSize(width: bounds.width, height: height))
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
