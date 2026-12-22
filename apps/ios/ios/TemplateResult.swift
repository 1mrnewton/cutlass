import SwiftUI
import UniformTypeIdentifiers

extension EditorModel {
    /// The template clip with each of its clips on its own.
    func templateResult(_ clip: String) -> TemplateResult? {
        reading("templateResult:" + clip, or: nil) { try $0.templateResult(clipId: clip) }
    }

    func setResultVolume(_ clip: String, _ slot: String, _ volume: Double) {
        edit { try $0.setResultVolume(clipId: clip, slotId: slot, volume: volume) }
    }

    /// Play one clip's video from `startUs` of it. `then` runs once the
    /// project is read again.
    func trimResult(_ clip: String, _ slot: String, startUs: Int64, then: @escaping () -> Void) {
        edit({ try $0.trimResult(clipId: clip, slotId: slot, startUs: startUs) }, read: then)
    }
}

/// A project just made from a template: the player, and what a person may
/// change under it. Clips, then the music, then the words. The timeline is
/// one tap away for more.
struct TemplateResultScreen: View {
    let model: EditorModel
    /// Go on to the timeline.
    let openEditor: () -> Void

    private enum Tab: String, CaseIterable { case media = "Media", audio = "Audio", text = "Text" }

    /// A tool open on the chosen clip, in place of the tabs.
    private enum Tool { case trim, volume }

    @State private var tab = Tab.media
    /// The chosen clip's slot.
    @State private var chosen: String?
    @State private var tool: Tool?
    @State private var picking = false
    /// The clip a photo or video is being picked for.
    @State private var replacing: ResultClip?
    /// The photo or video picked, while asking about the linked clips.
    @State private var picked: PickedMedia?
    @State private var asking = false
    @State private var choosingMusic = false
    /// The player bar's time while a finger is on it.
    @State private var dragging: Double?
    @Environment(\.displayScale) private var displayScale

    /// The project is the template as one clip.
    private var clip: String? { model.lanes.first(where: \.main)?.clips.first?.id }

    var body: some View {
        let _ = model.edits
        let result = clip.flatMap { model.templateResult($0) }
        let current = result?.clips.first { $0.slotId == chosen }
        VStack(spacing: 0) {
            player
            transport
            Group {
                if let clip, let current, tool == .trim, let trim = current.trim, let file = current.file {
                    PanelFrame(title: "Trim", close: { tool = nil }) {
                        PartStrip(trim: trim, file: file) { start in
                            model.trimResult(clip, current.slotId, startUs: start) {
                                model.seek(current.startUs)
                            }
                        }
                        .id(current.slotId + file)
                    }
                } else if let clip, let current, tool == .volume, let volume = current.volume {
                    PanelFrame(title: "Volume", close: { tool = nil }) {
                        VolumeSlider(label: "Volume", volume: volume) {
                            model.setResultVolume(clip, current.slotId, $0)
                        }
                    }
                } else {
                    tabs(result, current)
                }
            }
            // The player keeps its size when a tool opens.
            .frame(minHeight: 214, alignment: .top)
            .background(Palette.panel)
        }
        .animation(.easeOut(duration: 0.2), value: tool)
        .mediaBrowser(
            isPresented: $picking, most: 1, kinds: replacing.map { .taken(by: $0.takes) } ?? .all,
            leastUs: replacing?.needsUs ?? 0, afterClosing: true
        ) { items in
            guard let item = items.first, let replacing else { return }
            if replacing.asks {
                picked = item
                asking = true
            } else {
                put(item, in: replacing, linked: true)
            }
        }
        .alert("Change the linked clips too?", isPresented: $asking) {
            Button("Change all") { putPicked(linked: true) }
            Button("Only this one", role: .cancel) { putPicked(linked: false) }
        } message: {
            Text("The clips with the same color dot use another photo or video.")
        }
        .fileImporter(
            isPresented: $choosingMusic, allowedContentTypes: [.audio], allowsMultipleSelection: false
        ) { result in
            switch result {
            case let .success(urls):
                if let clip, let url = urls.first { model.setTemplateMusic(clip, with: url) }
            case let .failure(error): model.show(error)
            }
        }
    }

    // MARK: Player

    private var player: some View {
        ZStack {
            Color(white: 0.06)
            Color.black
                .aspectRatio(model.canvasAspect, contentMode: .fit)
            PreviewLayer(model: model)
                .aspectRatio(model.canvasAspect, contentMode: .fit)
            WaitSpinner(busy: model.isOpening || model.isImporting)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .contentShape(Rectangle())
        .onTapGesture { if model.hasClips { model.togglePlay() } }
        .accessibilityElement()
        .accessibilityLabel("Preview")
        .accessibilityHidden(true)
        .onGeometryChange(for: CGSize.self, of: \.size) { model.showPreview(in: $0, scale: displayScale) }
    }

    private var transport: some View {
        HStack(spacing: 12) {
            Button { model.togglePlay() } label: {
                HugeIcon(model.isPlaying ? "pause" : "play", size: 24)
            }
            .disabled(!model.hasClips)
            .accessibilityLabel(model.isPlaying ? "Pause" : "Play")
            Text(clock(timeUs: Int64(dragging ?? Double(model.playheadUs))))
                .font(.caption.monospacedDigit())
            Slider(
                value: Binding(
                    get: { dragging ?? Double(model.playheadUs) },
                    set: { value in
                        dragging = value
                        model.seek(Int64(value))
                    }),
                in: 0...Double(max(model.durationUs, 1))
            ) { editing in
                if editing { model.pause() } else { dragging = nil }
            }
            .tint(.white)
            .accessibilityLabel("Playhead")
            Text(clock(timeUs: model.durationUs))
                .font(.caption.monospacedDigit())
            Button { model.undo() } label: { HugeIcon("undo") }
                .accessibilityLabel("Undo")
            Button { model.redo() } label: { HugeIcon("redo") }
                .accessibilityLabel("Redo")
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
    }

    // MARK: Tabs

    private func tabs(_ result: TemplateResult?, _ current: ResultClip?) -> some View {
        VStack(spacing: 14) {
            HStack(spacing: 12) {
                Picker("What to change", selection: $tab) {
                    ForEach(Tab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                Button("Edit more", action: openEditor)
                    .font(.subheadline.weight(.medium))
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .tint(.white)
                    .accessibilityHint("Opens the timeline")
            }
            .padding(.horizontal, 16)
            Group {
                if let result {
                    switch tab {
                    case .media: media(result, current)
                    case .audio: audio(result)
                    case .text: ResultTexts(model: model, clip: clip ?? "", texts: result.texts)
                    }
                } else {
                    Color.clear
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 156, alignment: .top)
        }
        .padding(.top, 12)
    }

    private func media(_ result: TemplateResult, _ current: ResultClip?) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: 8) {
                    ForEach(Array(result.clips.enumerated()), id: \.element.slotId) { index, item in
                        tile(item, index, flexible: result.flexible)
                    }
                }
            }
            .contentMargins(.horizontal, 16, for: .scrollContent)
            .scrollIndicators(.hidden)
            if let current {
                HStack(spacing: 0) {
                    action("Replace", "replace") { replace(current) }
                    if current.trim != nil { action("Trim", "trimLeft") { open(.trim) } }
                    if current.volume != nil { action("Volume", "volume") { open(.volume) } }
                }
                .transition(.opacity)
            } else {
                Text(hint(result))
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .padding(.horizontal, 16)
                    .padding(.top, 6)
            }
        }
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
    }

    private func hint(_ result: TemplateResult) -> String {
        switch result.clips.count(where: { !$0.filled }) {
        case 0: "Tap a clip to change it"
        case 1: "1 clip still shows the template's own. Tap it to add yours."
        case let left: "\(left) clips still show the template's own. Tap one to add yours."
        }
    }

    /// One clip: a filled one is chosen by a tap, one with the template's
    /// own still in it asks for a photo or video at once.
    private func tile(_ item: ResultClip, _ index: Int, flexible: Bool) -> some View {
        VStack(spacing: 6) {
            Button {
                model.pause()
                model.seek(item.startUs)
                if item.filled { chosen = item.slotId } else { replace(item) }
            } label: {
                Palette.lane
                    .overlay {
                        if let clip, let poster = model.templatePoster(clip, item.slotId) {
                            Image(decorative: poster, scale: 1).resizable().scaledToFill()
                        }
                    }
                    .overlay {
                        if !item.filled {
                            Color.black.opacity(0.55)
                            HugeIcon("plus", size: 20).foregroundStyle(.white)
                        }
                    }
                    .overlay(alignment: .topLeading) {
                        caption("\(index + 1)").padding(4)
                    }
                    .overlay(alignment: .bottom) { caption(item.length).padding(3) }
                    .frame(width: 64, height: 64)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .overlay {
                        RoundedRectangle(cornerRadius: 8)
                            .strokeBorder(chosen == item.slotId ? .white : .clear, lineWidth: 2)
                    }
            }
            .buttonStyle(.plain)
            .accessibilityLabel(label(item, index))
            .accessibilityHint(item.filled ? "" : "Picks a photo or video")
            .accessibilityAddTraits(chosen == item.slotId ? .isSelected : [])
            .contextMenu {
                if flexible, let clip {
                    Button("Add a clip after") { model.addTemplatePlace(clip, after: item.slotId) }
                    Button("Take this clip out", role: .destructive) {
                        model.removeTemplatePlace(clip, item.slotId)
                    }
                }
            }
            Circle()
                .fill(item.link.map { PlacesBar.dot($0) } ?? .clear)
                .frame(width: 6, height: 6)
                .accessibilityHidden(true)
        }
    }

    private func caption(_ text: String) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold).monospacedDigit())
            .foregroundStyle(.white)
            .shadow(color: .black.opacity(0.8), radius: 2)
    }

    private func label(_ item: ResultClip, _ index: Int) -> String {
        var text = "Clip \(index + 1), \(item.length), \(item.filled ? "yours" : "the template's own")"
        if !item.linked.isEmpty {
            text += ", linked with " + item.linked.map { "\($0 + 1)" }.formatted(.list(type: .and))
        }
        return text
    }

    private func action(_ name: String, _ icon: String, _ run: @escaping () -> Void) -> some View {
        Button(action: run) {
            VStack(spacing: 5) {
                HugeIcon(icon, size: 22)
                Text(name).font(.caption)
            }
            .frame(width: 84, height: 54)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(Palette.text)
    }

    @ViewBuilder
    private func audio(_ result: TemplateResult) -> some View {
        if let music = result.music, let clip {
            VStack(alignment: .leading, spacing: 14) {
                HStack(spacing: 12) {
                    HugeIcon("audio").foregroundStyle(Palette.muted)
                    Text(music.name.isEmpty ? "Music" : music.name)
                        .font(.subheadline.weight(.medium))
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    Button("Replace") { choosingMusic = true }
                        .font(.subheadline.weight(.medium))
                        .buttonStyle(.bordered)
                        .buttonBorderShape(.capsule)
                        .tint(.white)
                        .accessibilityLabel("Replace music")
                }
                VolumeSlider(label: "Music volume", volume: music.volume) {
                    model.setTemplateMusicVolume(clip, $0)
                }
            }
            .padding(.horizontal, 16)
        } else {
            nothing("This template has no music to change. Tap Edit more to add a sound.")
        }
    }

    // MARK: Changes

    private func open(_ tool: Tool) {
        model.pause()
        self.tool = tool
    }

    private func replace(_ item: ResultClip) {
        model.pause()
        replacing = item
        picking = true
    }

    private func putPicked(linked: Bool) {
        guard let picked, let replacing else { return }
        self.picked = nil
        put(picked, in: replacing, linked: linked)
    }

    /// Put the photo or video in the clip, and with `linked` in the clips
    /// linked to it, as one undo step.
    private func put(_ item: PickedMedia, in place: ResultClip, linked: Bool) {
        guard let clip, let result = model.templateResult(clip),
              let index = result.clips.firstIndex(where: { $0.slotId == place.slotId })
        else { return }
        let places = [UInt32(index)] + (linked ? place.linked : [])
        model.beginImport()
        model.fill(clip, places.map { PlacePick(place: $0, id: "picked", media: item) }) { _ in
            chosen = place.slotId
            model.seek(place.startUs)
        }
    }
}

/// A line in place of what a template does not have.
private func nothing(_ text: String) -> some View {
    Text(text)
        .font(.footnote)
        .foregroundStyle(Palette.muted)
        .multilineTextAlignment(.center)
        .padding(.horizontal, 32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
}

/// The template's texts, each changed where it stands. Tapping one shows
/// it in the player.
private struct ResultTexts: View {
    let model: EditorModel
    let clip: String
    let texts: [ResultWords]
    /// Words typed and not yet sent, by text.
    @State private var typed: [String: String] = [:]
    @FocusState private var focused: String?

    var body: some View {
        if texts.isEmpty {
            nothing("This template has no text to change. Tap Edit more to add one.")
        } else {
            ScrollView {
                VStack(spacing: 8) {
                    ForEach(texts, id: \.textId) { text in
                        TextField(
                            "Words",
                            text: Binding(
                                get: { typed[text.textId] ?? text.words },
                                set: { typed[text.textId] = $0 }),
                            axis: .vertical
                        )
                        .lineLimit(1...3)
                        .focused($focused, equals: text.textId)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 11)
                        .background(Palette.bar, in: RoundedRectangle(cornerRadius: 8))
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 12)
            }
            .scrollBounceBehavior(.basedOnSize)
            .toolbar {
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("Done") { focused = nil }
                }
            }
            .onChange(of: focused) { before, now in
                if let before { send(before) }
                if let text = texts.first(where: { $0.textId == now }) {
                    model.pause()
                    model.seek(text.middleUs)
                }
            }
            .onDisappear { if let focused { send(focused) } }
        }
    }

    private func send(_ text: String) {
        guard let words = typed[text] else { return }
        model.edit({ [clip] in
            try $0.setTemplateText(clipId: clip, textId: text, words: words)
        }, read: { if focused != text { typed[text] = nil } })
    }
}

/// Loudness from silence to 1000%, as in the clip's Volume panel: 100% is
/// in the middle.
private struct VolumeSlider: View {
    let label: String
    let volume: Double
    let set: (Double) -> Void
    @State private var position: Double

    init(label: String, volume: Double, set: @escaping (Double) -> Void) {
        self.label = label
        self.volume = volume
        self.set = set
        _position = State(initialValue: volumePosition(volume: volume))
    }

    var body: some View {
        HStack(spacing: 12) {
            HugeIcon(position == 0 ? "volumeOff" : "volume", size: 20)
                .foregroundStyle(Palette.muted)
            Slider(value: $position, in: 0...1) { editing in
                if !editing { set(volumeAt(position: position)) }
            }
            .tint(Palette.accent)
            .accessibilityLabel(label)
            .accessibilityValue(percent)
            Text(percent)
                .font(.footnote.monospacedDigit())
                .frame(minWidth: 48, alignment: .trailing)
        }
        .onChange(of: volume) { _, now in position = volumePosition(volume: now) }
    }

    private var percent: String { "\(Int((volumeAt(position: position) * 100).rounded()))%" }
}
