import SwiftUI

extension EditorModel {
    /// The tile of `catalog` the title wears: "none" for no effect, empty
    /// for a look no tile is, nil when it is not a title.
    func wornTextCatalog(_ clip: String, _ catalog: TextCatalog) -> String? {
        reading("wornTextCatalog:\(catalog):" + clip, or: nil) {
            try $0.wornTextCatalog(clipId: clip, catalog: catalog)
        }
    }

    func setTextCatalog(_ clip: String, _ catalog: TextCatalog, _ id: String) {
        edit { try $0.setTextCatalog(clipId: clip, catalog: catalog, id: id) }
    }

    func setTextPreset(_ clip: String, _ index: Int) {
        edit { try $0.setTextPreset(clipId: clip, index: UInt32(index)) }
    }

    /// Hand `then` the looks saved with "Save as preset", oldest first;
    /// every project shares them.
    func savedLooks(then: @escaping ([TextPresetLook]) -> Void) {
        ask({ try $0.savedLooks() }) { then((try? $0.get()) ?? []) }
    }

    /// Keep the title's look; `then` hears the saved looks after it.
    func saveLook(_ clip: String, then: @escaping ([TextPresetLook]) -> Void) {
        ask({ try $0.saveLook(clipId: clip) }) { [weak self] saved in
            switch saved {
            case let .success(name): self?.say("Saved \(name)")
            case let .failure(error): self?.show(error)
            }
        }
        savedLooks(then: then)
    }

    /// Forget saved look `index`; `then` hears the looks left.
    func forgetLook(_ index: Int, then: @escaping ([TextPresetLook]) -> Void) {
        tell { try $0.forgetLook(index: UInt32(index)) }
        savedLooks(then: then)
    }

    func setSavedLook(_ clip: String, _ index: Int) {
        edit { try $0.setSavedLook(clipId: clip, index: UInt32(index)) }
    }
}

/// The text panel's Effects or Bubble page: a search, the page's
/// categories, and a tile for each look drawn by Rust, the one the title
/// wears outlined. A tap gives the title that look as one undo step.
struct TextCatalogPage: View {
    let model: EditorModel
    let clip: String
    let catalog: TextCatalog

    @State private var query = ""
    @State private var category = ""

    var body: some View {
        let _ = model.edits
        let worn = model.wornTextCatalog(clip, catalog)
        let items = textCatalog(catalog: catalog, query: query, category: category)
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                HugeIcon("search", size: 16).foregroundStyle(.white.opacity(0.5))
                TextField(catalog == .effects ? "Search effects" : "Search bubbles", text: $query)
                    .font(.footnote)
                    .submitLabel(.search)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 8))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 14) {
                    chip("All", "")
                    ForEach(textCatalogCategories(catalog: catalog), id: \.self) { chip($0, $0) }
                }
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    if catalog == .effects, query.isEmpty, category.isEmpty {
                        tile(id: "none", name: "None", worn: worn)
                    }
                    ForEach(items, id: \.id) { item in
                        tile(id: item.id, name: item.name, worn: worn)
                    }
                    if items.isEmpty {
                        Text("Nothing matches")
                            .font(.footnote)
                            .foregroundStyle(.white.opacity(0.55))
                            .frame(height: 84)
                    }
                }
                .padding(.horizontal, 2)
            }
        }
    }

    private func chip(_ label: String, _ value: String) -> some View {
        Button { category = value } label: {
            Text(label)
                .font(.footnote.weight(category == value ? .semibold : .regular))
                .foregroundStyle(category == value ? .white : .white.opacity(0.55))
        }
        .accessibilityAddTraits(category == value ? .isSelected : [])
    }

    private func tile(id: String, name: String, worn: String?) -> some View {
        let chosen = worn == id
        return Button {
            if !chosen { model.setTextCatalog(clip, catalog, id) }
        } label: {
            VStack(spacing: 4) {
                ZStack {
                    RoundedRectangle(cornerRadius: 8).fill(Color(white: 0.17))
                    if id == "none" {
                        Image(systemName: "nosign").foregroundStyle(.white.opacity(0.6))
                    } else if let picture = model.textTile(catalog, id) {
                        Image(decorative: picture, scale: 1)
                            .resizable()
                            .interpolation(.high)
                            .padding(4)
                    } else {
                        ProgressView().controlSize(.mini)
                    }
                }
                .frame(width: 64, height: 64)
                .overlay(
                    RoundedRectangle(cornerRadius: 8)
                        .stroke(chosen ? Palette.accent : .clear, lineWidth: 2))
                Text(name)
                    .font(.caption2)
                    .lineLimit(1)
                    .frame(width: 64)
                    .foregroundStyle(chosen ? Palette.accent : .white)
            }
        }
        .accessibilityLabel(name)
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }
}

/// The preset looks: each tile shows "Aa" in its letters' color, outline,
/// box and shadow, and a tap gives the title the whole look as one undo
/// step. Under them, Yours: the looks saved with Save, which every project
/// shares; a long press takes one off.
struct TextPresetRow: View {
    let model: EditorModel
    let clip: String

    @State private var mine: [TextPresetLook] = []

    private static let presets = textPresetLooks()

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(Array(Self.presets.enumerated()), id: \.offset) { index, preset in
                        Button { model.setTextPreset(clip, index) } label: {
                            PresetTile(preset: preset, none: index == 0)
                        }
                        .accessibilityLabel(preset.name)
                    }
                }
                .padding(.horizontal, 2)
            }
            Text("Yours").font(.caption).foregroundStyle(.white.opacity(0.55))
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    Button {
                        model.saveLook(clip) { mine = $0 }
                    } label: {
                        ZStack {
                            RoundedRectangle(cornerRadius: 8).fill(Color(white: 0.17))
                            VStack(spacing: 2) {
                                Image(systemName: "plus")
                                Text("Save").font(.caption2)
                            }
                            .foregroundStyle(.white.opacity(0.8))
                        }
                        .frame(width: 48, height: 48)
                    }
                    .accessibilityLabel("Save as preset")
                    ForEach(Array(mine.enumerated()), id: \.offset) { index, look in
                        Button { model.setSavedLook(clip, index) } label: {
                            PresetTile(preset: look, none: false)
                        }
                        .accessibilityLabel(look.name)
                        .contextMenu {
                            Button("Delete", role: .destructive) {
                                model.forgetLook(index) { mine = $0 }
                            }
                        }
                    }
                }
                .padding(.horizontal, 2)
            }
        }
        .onAppear { model.savedLooks { mine = $0 } }
    }
}

private struct PresetTile: View {
    let preset: TextPresetLook
    let none: Bool

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 8).fill(Color(white: 0.17))
            if none {
                Image(systemName: "nosign").foregroundStyle(.white.opacity(0.6))
            } else {
                let letters = Text("Aa").font(.system(size: 20, weight: .heavy))
                ZStack {
                    if !preset.plate.isEmpty {
                        RoundedRectangle(cornerRadius: 4)
                            .fill(Color(hex: preset.plate))
                            .frame(width: 40, height: 28)
                    }
                    if !preset.outline.isEmpty {
                        ForEach(0..<8, id: \.self) { step in
                            let angle = Double(step) * .pi / 4
                            letters.foregroundStyle(Color(hex: preset.outline))
                                .offset(x: cos(angle) * 1.5, y: sin(angle) * 1.5)
                        }
                    }
                    letters.foregroundStyle(Color(hex: preset.color))
                        .shadow(
                            color: preset.shadow.isEmpty ? .clear : Color(hex: preset.shadow),
                            radius: 0, x: 1.5, y: 1.5)
                }
            }
        }
        .frame(width: 48, height: 48)
    }
}
