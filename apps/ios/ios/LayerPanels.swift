import SwiftUI
import UniformTypeIdentifiers

/// Stickers and shapes: a tab for each, a grid of tiles. A tap puts the
/// sticker or shape at the playhead on a sticker row and selects it; the
/// panel stays so another can follow. Under the sticker tiles are the
/// sticker sets to download, whose stickers follow the drawn ones.
struct StickersPanel: View {
    let model: EditorModel
    let close: () -> Void

    private enum Shelf: String, CaseIterable { case yours = "Yours", stickers = "Stickers", shapes = "Shapes" }

    @State private var group: Shelf = .stickers
    @State private var query = ""
    @State private var set = ""
    @State private var mine: [OwnStickerChoice] = []
    @State private var importing = false

    private let columns = Array(repeating: GridItem(.flexible(), spacing: 10), count: 5)
    private let shelf = StickerSetShelf.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 18) {
                ForEach(Shelf.allCases, id: \.self) { item in
                    tab(item.rawValue, on: group == item) { group = item }
                }
                Spacer()
                Button(action: close) {
                    HugeIcon("done", size: 20)
                        .frame(width: 40, height: 32)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("Done")
            }
            if group != .shapes {
                HStack(spacing: 8) {
                    HugeIcon("search", size: 16).foregroundStyle(.white.opacity(0.5))
                    TextField("Search stickers", text: $query)
                        .font(.footnote)
                        .submitLabel(.search)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
            }
            if group == .stickers {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 14) {
                        chip("All", "")
                        ForEach(sets, id: \.self) { chip($0, $0) }
                    }
                }
            }
            ScrollView {
                LazyVGrid(columns: columns, spacing: 12) {
                    switch group {
                    case .shapes:
                        ForEach(model.shapeList, id: \.id) { shape in
                            Button { model.addShape(shape.id) } label: {
                                ShapeTile(name: shape.name)
                                    .padding(12)
                                    .aspectRatio(1, contentMode: .fit)
                                    .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
                            }
                            .accessibilityLabel(shape.name)
                        }
                    case .stickers:
                        ForEach(stickers, id: \.id) { sticker in
                            Button { model.addSticker(sticker.id) } label: {
                                tile(model.stickerPoster(sticker.id), animated: sticker.animated)
                            }
                            .accessibilityLabel(sticker.name)
                        }
                    case .yours:
                        Button { importing = true } label: {
                            VStack(spacing: 2) {
                                Image(systemName: "plus")
                                Text("Import").font(.caption2)
                            }
                            .frame(maxWidth: .infinity)
                            .aspectRatio(1, contentMode: .fit)
                            .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
                        }
                        .accessibilityLabel("Import a sticker")
                        ForEach(shownMine, id: \.fileName) { sticker in
                            Button { model.addOwnSticker(sticker.fileName) } label: {
                                tile(model.ownStickerPoster(sticker), animated: false)
                            }
                            .accessibilityLabel(sticker.name)
                            .contextMenu {
                                Button("Delete", role: .destructive) {
                                    model.removeOwnSticker(sticker.fileName) { mine = $0 }
                                }
                            }
                        }
                    }
                }
                if group == .stickers, query.trimmingCharacters(in: .whitespaces).isEmpty {
                    StickerSetsSection(model: model, shelf: shelf)
                }
                if group == .yours, mine.isEmpty {
                    Text("Import a PNG, GIF, WebP or Lottie file to keep it here for every project.")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.55))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .frame(height: 200)
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.top, 10)
        .padding(.bottom, 12)
        .background(Color(white: 0.11))
        .onAppear {
            model.ownStickers { mine = $0 }
            shelf.appear()
        }
        .fileImporter(
            isPresented: $importing,
            allowedContentTypes: [.png, .gif, .webP, .json],
            allowsMultipleSelection: true
        ) { result in
            switch result {
            case let .success(urls):
                model.importOwnStickers(urls) { mine = $0 }
            case let .failure(error): model.show(error)
            }
        }
    }

    /// The shelf's categories, read again when a set comes or goes.
    private var sets: [String] {
        _ = shelf.generation
        return stickerSets()
    }

    private var stickers: [StickerChoice] {
        _ = shelf.generation
        return stickerChoicesIn(query: query, set: set)
    }

    private var shownMine: [OwnStickerChoice] {
        let wanted = query.trimmingCharacters(in: .whitespaces).lowercased()
        return wanted.isEmpty ? mine : mine.filter { $0.name.lowercased().contains(wanted) }
    }

    private func tile(_ poster: CGImage?, animated: Bool) -> some View {
        Group {
            if let poster {
                Image(decorative: poster, scale: 1).resizable().scaledToFit()
            } else {
                Color(white: 0.18)
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(alignment: .bottomTrailing) {
            if animated {
                Image(systemName: "play.fill")
                    .font(.system(size: 7))
                    .padding(3)
                    .background(.black.opacity(0.5), in: Circle())
                    .padding(3)
            }
        }
    }

    private func chip(_ label: String, _ value: String) -> some View {
        Button { set = value } label: {
            Text(label)
                .font(.footnote.weight(set == value ? .semibold : .regular))
                .foregroundStyle(set == value ? .white : .white.opacity(0.55))
        }
        .accessibilityAddTraits(set == value ? .isSelected : [])
    }

    private func tab(_ label: String, on: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(label)
                .font(.subheadline.weight(on ? .semibold : .regular))
                .foregroundStyle(on ? .white : .white.opacity(0.5))
        }
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}

/// A shape's tile, drawn by its name.
private struct ShapeTile: View {
    let name: String

    var body: some View {
        GeometryReader { geometry in
            let size = geometry.size
            path(in: CGRect(origin: .zero, size: size))
                .fill(name == "Line" || name == "Arrow" ? .clear : .white)
                .overlay {
                    path(in: CGRect(origin: .zero, size: size))
                        .stroke(.white, style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round))
                }
        }
    }

    private func path(in rect: CGRect) -> Path {
        Path { path in
            let (w, h) = (rect.width, rect.height)
            switch name {
            case "Circle":
                path.addEllipse(in: rect)
            case "Triangle":
                path.move(to: CGPoint(x: w / 2, y: 0))
                path.addLine(to: CGPoint(x: w, y: h))
                path.addLine(to: CGPoint(x: 0, y: h))
                path.closeSubpath()
            case "Parallelogram":
                path.move(to: CGPoint(x: w * 0.25, y: h * 0.2))
                path.addLine(to: CGPoint(x: w, y: h * 0.2))
                path.addLine(to: CGPoint(x: w * 0.75, y: h * 0.8))
                path.addLine(to: CGPoint(x: 0, y: h * 0.8))
                path.closeSubpath()
            case "Trapezoid":
                path.move(to: CGPoint(x: w * 0.25, y: h * 0.2))
                path.addLine(to: CGPoint(x: w * 0.75, y: h * 0.2))
                path.addLine(to: CGPoint(x: w, y: h * 0.8))
                path.addLine(to: CGPoint(x: 0, y: h * 0.8))
                path.closeSubpath()
            case "Line":
                path.move(to: CGPoint(x: 0, y: h / 2))
                path.addLine(to: CGPoint(x: w, y: h / 2))
            case "Arrow":
                path.move(to: CGPoint(x: 0, y: h / 2))
                path.addLine(to: CGPoint(x: w, y: h / 2))
                path.move(to: CGPoint(x: w * 0.65, y: h * 0.25))
                path.addLine(to: CGPoint(x: w, y: h / 2))
                path.addLine(to: CGPoint(x: w * 0.65, y: h * 0.75))
            default:
                path.addRect(rect.insetBy(dx: 0, dy: h * 0.12))
            }
        }
    }
}

/// Draw: each finger stroke on the preview becomes a smooth line at the
/// playhead, one undo step each, in the pen's color and weight chosen here.
struct DrawPanel: View {
    @Bindable var model: EditorModel
    let close: () -> Void

    private static let colors = textColors()
    private static let ranges = shapeStyleRanges()

    var body: some View {
        PanelFrame(title: "Draw", close: close) {
            VStack(alignment: .leading, spacing: 10) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(Self.colors, id: \.self) { color in
                            SwatchTile(
                                color: color,
                                chosen: color.caseInsensitiveCompare(model.penColor) == .orderedSame,
                                size: 36
                            ) { model.penColor = color }
                        }
                    }
                    .padding(4)
                }
                HStack(spacing: 12) {
                    Text("Width")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.75))
                        .frame(width: 72, alignment: .leading)
                    Slider(value: $model.penWidth, in: Self.ranges.penMin...Self.ranges.penMax)
                        .tint(Palette.accent)
                        .accessibilityLabel("Pen width")
                    Circle()
                        .fill(Color(hex: model.penColor))
                        .frame(width: min(model.penWidth, 28), height: min(model.penWidth, 28))
                        .frame(width: 36)
                }
                Text("Draw on the picture with one finger. Each stroke is its own layer.")
                    .font(.footnote)
                    .foregroundStyle(.white.opacity(0.6))
                    .frame(maxWidth: .infinity)
            }
        }
    }
}

/// The stroke a finger draws on the preview, sent in canvas pixels when
/// the finger lifts.
struct DrawOverlay: View {
    let model: EditorModel
    @State private var stroke: [CGPoint] = []

    var body: some View {
        GeometryReader { geometry in
            let canvas = model.canvasSize ?? CGSize(width: 16, height: 9)
            let scale = min(geometry.size.width / canvas.width, geometry.size.height / canvas.height)
            let origin = CGPoint(
                x: (geometry.size.width - canvas.width * scale) / 2,
                y: (geometry.size.height - canvas.height * scale) / 2
            )
            ZStack {
                Color.clear.contentShape(Rectangle())
                Path { path in
                    guard let first = stroke.first else { return }
                    path.move(to: first)
                    stroke.dropFirst().forEach { path.addLine(to: $0) }
                }
                .stroke(
                    Color(hex: model.penColor),
                    style: StrokeStyle(
                        lineWidth: max(model.penWidth * scale, 1), lineCap: .round, lineJoin: .round))
                .shadow(color: .black.opacity(0.4), radius: 1)
            }
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { stroke.append($0.location) }
                    .onEnded { _ in
                        let points = stroke.map {
                            CGPoint(x: ($0.x - origin.x) / scale, y: ($0.y - origin.y) / scale)
                        }
                        stroke = []
                        if points.count > 1 { model.drawStroke(points) }
                    }
            )
        }
        .accessibilityLabel("Drawing area")
    }
}
