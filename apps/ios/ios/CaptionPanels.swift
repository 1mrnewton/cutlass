import SwiftUI

extension EditorModel {
    func captionLines(_ clip: String) -> [CaptionLine] {
        reading("captionLines:" + clip, or: []) { try $0.captionLines(clipId: clip) }
    }

    func isMainCaption(_ clip: String) -> Bool {
        reading("isMainCaption:" + clip, or: false) { try $0.isMainCaption(clipId: clip) }
    }

    /// Hand `then` whether a caption's change reaches every main caption.
    func allCaptions(then: @escaping (Bool) -> Void) {
        ask({ try $0.allCaptions() }) { then((try? $0.get()) ?? true) }
    }

    func setAllCaptions(_ on: Bool) {
        ask({ try $0.setAllCaptions(on: on) }) { _ in }
    }

    func setCaptionLine(_ clip: String, _ text: String) {
        edit { try $0.setCaptionLine(clipId: clip, text: text) }
    }

    /// Add a caption after `clip` and select it.
    func addCaption(after clip: String) {
        edit { try $0.addCaptionAfter(clipId: clip) } then: { self.selectedClip = $0 }
    }

    /// Take caption `clip` off; the caption before or after it is selected,
    /// so the list stays open.
    func removeCaption(_ clip: String) {
        let lines = captionLines(clip)
        guard lines.count > 1, let at = lines.firstIndex(where: { $0.clipId == clip }) else {
            return say("A caption lane keeps at least one caption; delete the clip instead")
        }
        let next = lines[at > 0 ? at - 1 : at + 1].clipId
        edit { try $0.remove(clipId: clip) }
        selectedClip = next
    }

    func setCaptionCase(_ clip: String, _ letters: CaptionCase) {
        edit { try $0.setCaptionCase(clipId: clip, letters: letters) }
    }

    /// `replaced` hears when anything was.
    func replaceInCaptions(
        _ clip: String, find: String, with: String, replaced: @escaping () -> Void = {}
    ) {
        edit { try $0.replaceInCaptions(clipId: clip, find: find, with: with) } then: { count in
            guard count > 0 else { return }
            self.say(count == 1 ? "Replaced 1" : "Replaced \(count)")
            replaced()
        }
    }

    func captionPreset(_ clip: String) -> String? {
        reading("captionPreset:" + clip, or: nil) { try $0.captionPresetOf(clipId: clip) }
    }

    func setCaptionPreset(_ clip: String, _ id: String?) {
        if let id {
            edit { try $0.setCaptionPreset(clipId: clip, id: id) }
        } else {
            edit { try $0.clearCaptionPreset(clipId: clip) }
        }
    }
}

/// "Apply to all main captions": a look or place change on a caption
/// reaches every caption on its subtitle lane.
private struct AllCaptionsToggle: View {
    let model: EditorModel
    let clip: String
    @State private var on = true

    var body: some View {
        if model.isMainCaption(clip) {
            Toggle("Apply to all main captions", isOn: $on)
                .font(.footnote)
                .tint(Palette.accent)
                .onAppear { model.allCaptions { on = $0 } }
                .onChange(of: on) { _, value in model.setAllCaptions(value) }
        }
    }
}

/// Every caption on the lane as a list: each line typed over in place,
/// keeping its word times, a tap on its time to go there, Add after and
/// Delete, a search, find and replace, and letter case.
struct CaptionListPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    @State private var query = ""
    @State private var replacing = false
    @State private var with = ""
    @State private var typed: [String: String] = [:]

    var body: some View {
        let _ = model.edits
        let lines = model.captionLines(clip)
        let shown = lines.filter {
            query.trimmingCharacters(in: .whitespaces).isEmpty
                || $0.text.localizedCaseInsensitiveContains(query.trimmingCharacters(in: .whitespaces))
        }
        PanelFrame(title: "Captions", close: close) {
            VStack(alignment: .leading, spacing: 10) {
                search
                if replacing { replaceRow }
                cases
                AllCaptionsToggle(model: model, clip: clip)
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 6) {
                            ForEach(shown, id: \.clipId) { line in row(line) }
                        }
                    }
                    .frame(height: 220)
                    .onAppear { proxy.scrollTo(clip, anchor: .center) }
                }
                if shown.isEmpty {
                    Text(lines.isEmpty ? "Select a caption" : "No caption says that")
                        .font(.footnote)
                        .foregroundStyle(Palette.muted)
                }
            }
        }
    }

    private var search: some View {
        HStack(spacing: 8) {
            TextField("Search captions", text: $query)
                .textFieldStyle(.roundedBorder)
                .autocorrectionDisabled()
                .textInputAutocapitalization(.never)
                .accessibilityLabel("Search captions")
            Button { replacing.toggle() } label: {
                Text("Replace")
                    .font(.footnote.weight(.semibold))
                    .padding(.horizontal, 10)
                    .frame(height: 32)
                    .background(
                        replacing ? Palette.accent.opacity(0.25) : Color(white: 0.2),
                        in: RoundedRectangle(cornerRadius: 6))
            }
            .buttonStyle(.plain)
        }
    }

    private var replaceRow: some View {
        HStack(spacing: 8) {
            TextField("Replace with", text: $with)
                .textFieldStyle(.roundedBorder)
                .autocorrectionDisabled()
                .textInputAutocapitalization(.never)
                .accessibilityLabel("Replace with")
            Button {
                model.replaceInCaptions(clip, find: query, with: with) {
                    // Show every line again, the replaced ones among them.
                    query = ""
                    replacing = false
                }
            } label: {
                Text("Replace all")
                    .font(.footnote.weight(.semibold))
                    .padding(.horizontal, 10)
                    .frame(height: 32)
                    .background(Palette.accent.opacity(0.3), in: RoundedRectangle(cornerRadius: 6))
            }
            .buttonStyle(.plain)
            .disabled(query.trimmingCharacters(in: .whitespaces).isEmpty)
        }
    }

    private var cases: some View {
        HStack(spacing: 8) {
            ForEach(
                [(CaptionCase.upper, "AA"), (.lower, "aa"), (.title, "Aa")], id: \.1
            ) { letters, label in
                Button { model.setCaptionCase(clip, letters) } label: {
                    Text(label)
                        .font(.footnote.weight(.semibold))
                        .frame(maxWidth: .infinity, minHeight: 30)
                        .background(Color(white: 0.18), in: RoundedRectangle(cornerRadius: 6))
                }
                .buttonStyle(.plain)
                .accessibilityLabel(
                    letters == .upper ? "Upper case" : letters == .lower ? "Lower case" : "Title case")
            }
        }
    }

    private func row(_ line: CaptionLine) -> some View {
        let current = line.clipId == clip
        return HStack(spacing: 8) {
            Button {
                model.selectedClip = line.clipId
                model.seek(line.startUs)
            } label: {
                Text(ProjectCard.length(line.startUs))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(current ? Palette.accent : Palette.muted)
                    .frame(width: 44, alignment: .leading)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Go to this caption")
            TextField(
                "Caption",
                text: Binding(
                    get: { typed[line.clipId] ?? line.text },
                    set: { typed[line.clipId] = $0 }),
                axis: .vertical
            )
            .font(.footnote)
            .lineLimit(1...3)
            .submitLabel(.done)
            .onSubmit { commit(line) }
            .onChange(of: typed[line.clipId]) { _, value in
                // A return typed in a vertical field ends the edit.
                if let value, value.contains("\n") {
                    typed[line.clipId] = value.replacingOccurrences(of: "\n", with: "")
                    commit(line)
                }
            }
            Menu {
                Button("Add after") { model.addCaption(after: line.clipId) }
                Button("Delete", role: .destructive) { model.removeCaption(line.clipId) }
            } label: {
                HugeIcon("more", size: 18)
                    .frame(width: 32, height: 32)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Caption actions")
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(
            current ? Palette.accent.opacity(0.15) : Color(white: 0.15),
            in: RoundedRectangle(cornerRadius: 8))
        .id(line.clipId)
    }

    private func commit(_ line: CaptionLine) {
        guard let text = typed[line.clipId] else { return }
        typed[line.clipId] = nil
        if text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            model.say("A caption needs a word; delete it instead")
            return
        }
        if text != line.text { model.setCaptionLine(line.clipId, text) }
    }
}

/// Caption presets by group: a tap styles the caption, or every main
/// caption while "Apply to all main captions" is on; None takes it off.
struct CaptionPresetsPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    private static let presets = captionPresets()
    private static let groups = captionPresetCategories()
    @State private var group = CaptionPresetsPanel.groups.first ?? ""

    var body: some View {
        let _ = model.edits
        let chosen = model.captionPreset(clip)
        PanelFrame(title: "Caption presets", close: close) {
            VStack(alignment: .leading, spacing: 10) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(Self.groups, id: \.self) { name in
                            Button { group = name } label: {
                                Text(name)
                                    .font(.footnote.weight(.medium))
                                    .padding(.horizontal, 10)
                                    .frame(height: 28)
                                    .background(
                                        group == name ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                                        in: Capsule())
                            }
                            .buttonStyle(.plain)
                            .accessibilityAddTraits(group == name ? .isSelected : [])
                        }
                    }
                }
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        NoneTile(chosen: chosen == nil, size: 64) { model.setCaptionPreset(clip, nil) }
                        ForEach(Self.presets.filter { $0.categories.contains(group) }, id: \.id) {
                            preset in tile(preset, chosen: chosen == preset.id)
                        }
                    }
                    .padding(2)
                }
                AllCaptionsToggle(model: model, clip: clip)
            }
        }
    }

    private func outline(_ preset: CaptionPresetCard) -> Color {
        preset.outline.isEmpty ? .clear : Color(hex: preset.outline)
    }

    private func tile(_ preset: CaptionPresetCard, chosen: Bool) -> some View {
        Button { model.setCaptionPreset(clip, preset.id) } label: {
            VStack(spacing: 4) {
                Text("Aa")
                    .font(.title3.weight(.heavy))
                    .foregroundStyle(Color(hex: preset.color))
                    .shadow(color: outline(preset), radius: 0, x: 1, y: 1)
                    .shadow(color: outline(preset), radius: 0, x: -1, y: -1)
                    .frame(width: 64, height: 44)
                    .background(Color(white: 0.22), in: RoundedRectangle(cornerRadius: 6))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(chosen ? Palette.accent : .clear, lineWidth: 2))
                Text(preset.name)
                    .font(.caption2)
                    .lineLimit(1)
                    .frame(width: 64)
            }
        }
        .buttonStyle(.plain)
        .accessibilityLabel(preset.name)
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }
}
