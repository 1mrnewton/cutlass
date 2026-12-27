import SwiftUI
import UIKit

/// Video effects: a search, the shelf's categories with your own under
/// Yours, and a grid of the effects Rust lists, each tile playing
/// the effect live over its scene. Tapping one adds it at the playhead, over every
/// clip below it. A long press on one of yours deletes it.
struct EffectsPanel: View {
    let model: EditorModel
    var title = "Video effects"
    /// What a tap does; adding at the playhead when nil.
    var pick: ((String) -> Void)?
    let close: () -> Void

    @State private var query = ""
    @State private var category = ""
    /// Bumped when one of yours is deleted, so the grid reads again.
    @State private var shelf = 0
    @State private var live = LiveTiles()
    @Environment(\.panelBeside) private var beside

    private let columns = Array(repeating: GridItem(.flexible(), spacing: 10), count: 4)

    var body: some View {
        let _ = shelf
        let items = effectChoicesIn(query: query, category: category)
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Button(action: close) {
                    HugeIcon("done", size: 20)
                        .frame(width: 40, height: 32)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("Done")
            }
            HStack(spacing: 8) {
                HugeIcon("search", size: 16).foregroundStyle(.white.opacity(0.5))
                TextField("Search effects", text: $query)
                    .font(.footnote)
                    .submitLabel(.search)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 14) {
                    chip("All", "")
                    ForEach(effectCategories(), id: \.self) { chip($0, $0) }
                }
            }
            ScrollView {
                LazyVGrid(columns: columns, spacing: 12) {
                    ForEach(items, id: \.id) { effect in
                        tile(effect)
                    }
                }
                if items.isEmpty {
                    Text(category == "Yours" && query.isEmpty
                         ? "Select an effect clip and use Settings, Save as preset to keep one here"
                         : "Nothing matches")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.55))
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: .infinity, minHeight: 84)
                }
            }
            .frame(height: beside ? nil : 190)
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.top, 10)
        .padding(.bottom, 12)
        .background(Color(white: 0.11))
        .onDisappear { live.stop() }
    }

    private func chip(_ label: String, _ value: String) -> some View {
        Button { category = value } label: {
            Text(label)
                .font(.footnote.weight(category == value ? .semibold : .regular))
                .foregroundStyle(category == value ? .white : .white.opacity(0.55))
        }
        .accessibilityAddTraits(category == value ? .isSelected : [])
    }

    @ViewBuilder
    private func tile(_ effect: EffectChoice) -> some View {
        let button = Button {
            if let pick { pick(effect.id) } else { model.addEffect(effect.id) }
            close()
        } label: {
            VStack(spacing: 5) {
                LiveTile(id: effect.id, tiles: live)
                    .overlay(alignment: .topTrailing) {
                        if effect.mine {
                            HugeIcon("plugin", size: 12)
                                .foregroundStyle(Palette.accent)
                                .padding(4)
                        }
                    }
                    .aspectRatio(1, contentMode: .fit)
                .clipShape(RoundedRectangle(cornerRadius: 8))
                Text(effect.name)
                    .font(.caption2)
                    .lineLimit(1)
                    .foregroundStyle(.white.opacity(0.85))
            }
        }
        .accessibilityLabel(effect.name)
        if effect.mine {
            button.contextMenu {
                Button("Delete", role: .destructive) {
                    model.forgetEffectPreset(effect.id)
                    shelf += 1
                }
            }
        } else {
            button
        }
    }
}
