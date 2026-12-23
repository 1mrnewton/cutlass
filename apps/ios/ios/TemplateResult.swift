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

    private enum Tab: String, CaseIterable {
        case media = "Media", audio = "Audio", text = "Text"

        var icon: String {
            switch self {
            case .media: "clips"
            case .audio: "audio"
            case .text: "text"
            }
        }
    }

    /// A tool open in place of the tabs: on the chosen clip, on the music,
    /// or on one text.
    private enum Tool: Equatable { case trim, volume, music, words(String) }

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

    private var typing: Bool {
        if case .words = tool { true } else { false }
    }

    var body: some View {
        let _ = model.edits
        let result = clip.flatMap { model.templateResult($0) }
        let current = result?.clips.first { $0.slotId == chosen }
        VStack(spacing: 0) {
            player
            PlayLine(
                timeUs: model.playheadUs, durationUs: model.durationUs, dragging: $dragging,
                flush: true, seek: { model.seek($0) }, began: { model.pause() })
                .zIndex(1)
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
                } else if let clip, let music = result?.music, tool == .music {
                    PanelFrame(title: "Volume", close: { tool = nil }) {
                        VolumeSlider(label: "Music volume", volume: music.volume) {
                            model.setTemplateMusicVolume(clip, $0)
                        }
                    }
                } else if let clip, case let .words(id) = tool,
                          let text = result?.texts.first(where: { $0.textId == id }) {
                    WordsField(words: text.words, asks: model.typedAsks, close: { tool = nil }) { words in
                        model.edit { try $0.setTemplateText(clipId: clip, textId: id, words: words) }
                    }
                    .id(id)
                } else {
                    tabs(result, current)
                }
            }
            // The player keeps its size when a tool opens. The keyboard takes
            // that room itself.
            .frame(minHeight: typing ? nil : 220, alignment: .top)
        }
        .background(.black)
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
        ZStack {
            HStack(spacing: 8) {
                Text(clock(timeUs: Int64(dragging ?? Double(model.playheadUs))))
                Rectangle().fill(Palette.muted).frame(width: 1, height: 8)
                Text(clock(timeUs: model.durationUs)).foregroundStyle(Palette.muted)
                Spacer()
                Button(action: openEditor) {
                    Text("Edit")
                        .fontWeight(.semibold)
                        .frame(minWidth: 56, minHeight: 44, alignment: .trailing)
                        .contentShape(Rectangle())
                }
                .accessibilityHint("Opens the timeline")
            }
            .font(.subheadline.monospacedDigit().weight(.medium))
            Button { model.togglePlay() } label: {
                Image(systemName: model.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 20))
                    .frame(width: 56, height: 44)
                    .contentShape(Rectangle())
            }
            .disabled(!model.hasClips)
            .accessibilityLabel(model.isPlaying ? "Pause" : "Play")
        }
        .buttonStyle(.plain)
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.vertical, 4)
        .dynamicTypeSize(...DynamicTypeSize.large)
    }

    // MARK: Tabs

    private func tabs(_ result: TemplateResult?, _ current: ResultClip?) -> some View {
        VStack(spacing: 0) {
            Group {
                if let result {
                    switch tab {
                    case .media: media(result, current)
                    case .audio: audio(result)
                    case .text: texts(result)
                    }
                } else {
                    Color.clear
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 152, alignment: .top)
            HStack(spacing: 0) {
                ForEach(Tab.allCases, id: \.self) { tabButton($0) }
            }
        }
        .padding(.top, 10)
    }

    /// The open tab has a bar where the others have their name.
    private func tabButton(_ item: Tab) -> some View {
        Button { tab = item } label: {
            VStack(spacing: 5) {
                HugeIcon(item.icon, size: 24)
                Text(item.rawValue)
                    .font(.caption2.weight(.medium))
                    .opacity(tab == item ? 0 : 1)
                    .overlay {
                        if tab == item {
                            Capsule().fill(Palette.accent).frame(width: 18, height: 4)
                        }
                    }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 54)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(.white)
        .accessibilityLabel(item.rawValue)
        .accessibilityAddTraits(tab == item ? .isSelected : [])
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
    }

    private func media(_ result: TemplateResult, _ current: ResultClip?) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ScrollView(.horizontal) {
                HStack(alignment: .top, spacing: 12) {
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
            } else if let left = unfilled(result) {
                Text(left)
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .padding(.horizontal, 16)
                    .padding(.top, 6)
            }
        }
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
    }

    /// How many clips still wait for the user's own; nil when none do.
    private func unfilled(_ result: TemplateResult) -> String? {
        switch result.clips.count(where: { !$0.filled }) {
        case 0: nil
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
        if let music = result.music {
            VStack(alignment: .leading, spacing: 20) {
                HStack(spacing: 12) {
                    Palette.lane
                        .overlay { HugeIcon("audio", size: 24).foregroundStyle(.white) }
                        .frame(width: 64, height: 64)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                    Text(music.name.isEmpty ? "Music" : music.name)
                        .font(.subheadline.weight(.medium))
                        .lineLimit(2)
                }
                .accessibilityElement(children: .combine)
                .padding(.horizontal, 16)
                HStack(spacing: 0) {
                    action("Replace", "replace") { choosingMusic = true }
                    action("Volume", "volume") { open(.music) }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .dynamicTypeSize(...DynamicTypeSize.xxLarge)
        } else {
            nothing("This template has no music to change. Tap Edit to add a sound.")
        }
    }

    @ViewBuilder
    private func texts(_ result: TemplateResult) -> some View {
        if result.texts.isEmpty {
            nothing("This template has no text to change. Tap Edit to add one.")
        } else {
            VStack(alignment: .leading, spacing: 20) {
                ScrollView(.horizontal) {
                    HStack(spacing: 12) {
                        ForEach(result.texts, id: \.textId) { text in
                            Button {
                                model.seek(text.middleUs)
                                open(.words(text.textId))
                            } label: {
                                Text(text.words.isEmpty ? "Text" : text.words)
                                    .font(.caption.weight(.medium))
                                    .lineLimit(3)
                                    .multilineTextAlignment(.center)
                                    .minimumScaleFactor(0.8)
                                    .padding(6)
                                    .frame(width: 64, height: 64)
                                    .background(Palette.lane, in: RoundedRectangle(cornerRadius: 8))
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(text.words.isEmpty ? Palette.muted : .white)
                            .accessibilityHint("Changes the words")
                        }
                    }
                }
                .contentMargins(.horizontal, 16, for: .scrollContent)
                .scrollIndicators(.hidden)
                Text("Tap a text to change it")
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .padding(.horizontal, 16)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .dynamicTypeSize(...DynamicTypeSize.xxLarge)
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

/// One text's words over the keyboard. They are kept however it is closed,
/// when the app leaves the screen, as iOS may remove it there, and when
/// Export is tapped, which `asks` counts: the movie is made from the project.
private struct WordsField: View {
    let words: String
    let asks: Int
    let close: () -> Void
    let set: (String) -> Void
    @State private var typed: String
    @FocusState private var focused: Bool
    @Environment(\.scenePhase) private var scenePhase

    init(words: String, asks: Int, close: @escaping () -> Void, set: @escaping (String) -> Void) {
        self.words = words
        self.asks = asks
        self.close = close
        self.set = set
        _typed = State(initialValue: words)
    }

    var body: some View {
        PanelFrame(title: "Text", close: close) {
            TextField("Words", text: $typed, axis: .vertical)
                .lineLimit(1...3)
                .focused($focused)
                .padding(.horizontal, 12)
                .padding(.vertical, 11)
                .background(Palette.bar, in: RoundedRectangle(cornerRadius: 8))
        }
        .onAppear { focused = true }
        .onDisappear(perform: keep)
        .onChange(of: scenePhase) { was, _ in
            if was == .active { keep() }
        }
        .onChange(of: asks) { keep() }
    }

    private func keep() {
        if typed != words { set(typed) }
    }
}

/// Loudness from silence to 1000%, as in the clip's Volume panel: 100% is
/// in the middle.
struct VolumeSlider: View {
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
