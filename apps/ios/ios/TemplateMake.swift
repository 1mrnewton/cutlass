import SwiftUI

extension EditorModel {
    /// What of the project a template can let a person change.
    func templateMaking() -> TemplateMaking? {
        reading("templateMaking", or: nil) { try $0.templateMaking() }
    }
}

/// A saved project becoming a template, opened for it on its own.
struct TemplateMakeCover: View {
    let name: String
    let close: () -> Void
    let saved: () -> Void
    @State private var model: EditorModel
    @Environment(\.scenePhase) private var scenePhase

    init(project: ProjectSummary, close: @escaping () -> Void, saved: @escaping () -> Void) {
        name = project.name
        self.close = close
        self.saved = saved
        _model = State(initialValue: EditorModel.of(project: project.path))
    }

    var body: some View {
        TemplateMakeScreen(model: model, name: name, close: close, saved: saved)
            .onDisappear { model.pause() }
            .onChange(of: scenePhase) { _, phase in
                // iOS refuses GPU work in the background: let the layer go.
                if phase == .background {
                    model.inBackground(true)
                } else if phase == .active {
                    model.inBackground(false)
                }
            }
    }
}

/// Making a template from the open project, in two steps under one player:
/// its cover and name, then what a person may change in it. The clips come
/// first there, each a tap to make replaceable; clips with the same color
/// dot take one photo or video together.
struct TemplateMakeScreen: View {
    let model: EditorModel
    let close: () -> Void
    let saved: () -> Void

    private enum Step { case cover, clips }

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

    @State private var step = Step.cover
    @State private var name: String
    @State private var coverUs: Int64 = 0
    /// The videos people add keep their own sound.
    @State private var sound = true
    /// People may add clips and take clips out.
    @State private var flexible = false
    @State private var tab = Tab.media
    /// The clips picked to link; nil while taps choose what is replaceable.
    @State private var linking: [String]?
    @State private var saving = false
    @State private var failure: String?
    @State private var dragging: Double?
    @FocusState private var naming: Bool
    @Environment(\.displayScale) private var displayScale

    init(
        model: EditorModel, name: String, close: @escaping () -> Void, saved: @escaping () -> Void
    ) {
        self.model = model
        self.close = close
        self.saved = saved
        _name = State(initialValue: name)
    }

    private var named: Bool { !name.trimmingCharacters(in: .whitespaces).isEmpty }

    var body: some View {
        let _ = model.edits
        let making = model.templateMaking()
        let chosen = making?.clips.count(where: \.replaceable) ?? 0
        NavigationStack {
            VStack(spacing: 0) {
                player
                PlayLine(
                    timeUs: step == .cover ? coverUs : model.playheadUs,
                    durationUs: model.durationUs, dragging: $dragging, flush: true,
                    seek: { time in
                        if step == .cover { coverUs = min(time, max(model.durationUs - 1, 0)) }
                        model.seek(time)
                    },
                    began: { model.pause() })
                    .zIndex(1)
                switch step {
                case .cover: cover
                case .clips: clips(making)
                }
            }
            .background(.black)
            .navigationTitle(step == .cover ? "Save as template" : "What people can change")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button(action: back) {
                        if step == .cover { HugeIcon("close") } else { Image(systemName: "chevron.left") }
                    }
                        .tint(.white)
                        .disabled(saving)
                        .accessibilityLabel(step == .cover ? "Close" : "Back")
                }
                if step == .clips {
                    ToolbarItem(placement: .topBarTrailing) {
                        Button(action: save) {
                            Text("Save")
                                .fontWeight(.semibold)
                                .foregroundStyle(chosen > 0 && !saving ? Palette.buttonInk : Palette.muted)
                        }
                            .buttonStyle(.borderedProminent)
                            .buttonBorderShape(.capsule)
                            .tint(Palette.button)
                            .disabled(chosen == 0 || saving)
                            .accessibilityHint(chosen == 0 ? "Choose a replaceable clip first" : "")
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
        .onChange(of: model.notice) { _, notice in
            // The editor's own notice is under this screen.
            guard let notice else { return }
            failure = notice.text
            model.clearNotice()
        }
        .onDisappear {
            model.pause()
            model.showPreview(in: nil, scale: displayScale, full: true)
        }
    }

    private var player: some View {
        ZStack {
            Color.black
            PreviewLayer(model: model, full: true)
                .aspectRatio(model.canvasAspect, contentMode: .fit)
            WaitSpinner(busy: model.isOpening || saving)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .contentShape(Rectangle())
        .onTapGesture {
            if naming {
                naming = false
            } else if step == .clips, model.hasClips {
                model.togglePlay()
            }
        }
        .accessibilityHidden(true)
        .onGeometryChange(for: CGSize.self, of: \.size) {
            model.showPreview(in: $0, scale: displayScale, full: true)
        }
    }

    // MARK: Cover and name

    private var cover: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Slide the line to choose the cover")
                .font(.footnote)
                .foregroundStyle(Palette.muted)
            TextField("Name", text: $name)
                .focused($naming)
                .submitLabel(.done)
                .padding(.horizontal, 12)
                .padding(.vertical, 12)
                .background(Palette.bar, in: RoundedRectangle(cornerRadius: 10))
                .accessibilityLabel("Template name")
            wrong
            Button {
                naming = false
                failure = nil
                step = .clips
            } label: {
                Text("Next").font(.headline).frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .buttonBorderShape(.capsule)
            .controlSize(.large)
            .tint(Palette.button)
            .foregroundStyle(named && model.hasClips ? Palette.buttonInk : Palette.muted)
            .disabled(!named || !model.hasClips)
        }
        .padding(.horizontal, 16)
        .padding(.top, 4)
        .padding(.bottom, 12)
    }

    @ViewBuilder private var wrong: some View {
        if let failure {
            Text(failure).font(.footnote).foregroundStyle(.red)
        }
    }

    // MARK: What people can change

    private func clips(_ making: TemplateMaking?) -> some View {
        VStack(spacing: 0) {
            transport
            wrong.padding(.horizontal, 16)
            Group {
                if let making {
                    switch tab {
                    case .media: media(making)
                    case .audio: audio(making)
                    case .text: texts(making)
                    }
                } else {
                    Color.clear
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 164, alignment: .top)
            HStack(spacing: 0) {
                ForEach(Tab.allCases, id: \.self) { tabButton($0, making) }
            }
        }
    }

    private var transport: some View {
        ZStack {
            HStack(spacing: 8) {
                Text(clock(timeUs: Int64(dragging ?? Double(model.playheadUs))))
                Rectangle().fill(Palette.muted).frame(width: 1, height: 8)
                Text(clock(timeUs: model.durationUs)).foregroundStyle(Palette.muted)
                Spacer()
                Menu {
                    Toggle("Keep sound of added videos", isOn: $sound)
                    Toggle("Let people add or remove clips", isOn: $flexible)
                } label: {
                    HugeIcon("adjustments", size: 20)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .menuActionDismissBehavior(.disabled)
                .accessibilityLabel("Template options")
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
        .padding(.leading, 16)
        .padding(.trailing, 6)
        .padding(.vertical, 4)
        .dynamicTypeSize(...DynamicTypeSize.large)
    }

    /// The open tab has a bar where the others have their name.
    private func tabButton(_ item: Tab, _ making: TemplateMaking?) -> some View {
        Button {
            linking = nil
            tab = item
        } label: {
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

    @ViewBuilder private func media(_ making: TemplateMaking) -> some View {
        if making.clips.isEmpty {
            nothing("This project has no photo or video clip to replace.")
        } else {
            VStack(alignment: .leading, spacing: 6) {
                Text(hint(making))
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .padding(.horizontal, 16)
                row(making.clips.enumerated().map { ($0.offset, $0.element) }, id: \.1.clipId) {
                    tile($0.1, $0.0)
                }
                HStack(spacing: 8) {
                    if let linking {
                        pill("Link", "linkage", linking.count > 1) {
                            model.edit { try $0.linkReplaceable(clipIds: linking) }
                            self.linking = nil
                        }
                        if making.clips.contains(where: { linking.contains($0.clipId) && $0.link != nil }) {
                            pill("Unlink", "unlink", true) {
                                model.edit { try $0.unlinkReplaceable(clipIds: linking) }
                                self.linking = nil
                            }
                        }
                        pill("Cancel", nil, true) { self.linking = nil }
                    } else {
                        let all = making.clips.allSatisfy(\.replaceable)
                        pill(all ? "Clear all" : "Select all", nil, true) {
                            model.edit { try $0.setAllReplaceable(on: !all) }
                        }
                        if making.clips.count > 1 {
                            pill("Link clips", "linkage", true) { linking = [] }
                        }
                    }
                }
                .padding(.horizontal, 16)
            }
            .dynamicTypeSize(...DynamicTypeSize.xLarge)
        }
    }

    private func hint(_ making: TemplateMaking) -> String {
        if linking != nil { return "Tap the clips that should show the same photo or video" }
        let count = making.clips.count(where: \.replaceable)
        return switch count {
        case 0: "Tap the clips people can replace"
        case 1: "People can replace 1 clip"
        default: "People can replace \(count) clips"
        }
    }

    private func row<Item, ID: Hashable, Tile: View>(
        _ items: [Item], id: KeyPath<Item, ID>, @ViewBuilder tile: @escaping (Item) -> Tile
    ) -> some View {
        ScrollView(.horizontal) {
            LazyHStack(alignment: .top, spacing: 12) { ForEach(items, id: id, content: tile) }
        }
        .contentMargins(.horizontal, 16, for: .scrollContent)
        .scrollIndicators(.hidden)
        .frame(height: 78)
    }

    private func tile(_ item: MakeClip, _ index: Int) -> some View {
        let picked = linking?.contains(item.clipId)
        return VStack(spacing: 6) {
            Button { tap(item) } label: {
                MakePoster(model: model, clip: item.clipId)
                    .overlay { if picked == nil, !item.replaceable { Color.black.opacity(0.45) } }
                    .overlay(alignment: .topLeading) { caption("\(index + 1)").padding(4) }
                    .overlay(alignment: .bottom) { caption(item.length).padding(3) }
                    .modifier(TileFrame(on: picked ?? item.replaceable))
            }
            .buttonStyle(.plain)
            .accessibilityLabel(label(item, index))
            .accessibilityAddTraits((picked ?? item.replaceable) ? .isSelected : [])
            Circle()
                .fill(item.link.map { PlacesBar.dot($0) } ?? .clear)
                .frame(width: 6, height: 6)
                .accessibilityHidden(true)
        }
    }

    private func tap(_ item: MakeClip) {
        model.pause()
        model.seek(item.startUs)
        if let picked = linking {
            linking = picked.contains(item.clipId)
                ? picked.filter { $0 != item.clipId } : picked + [item.clipId]
        } else {
            let (clip, on) = (item.clipId, !item.replaceable)
            model.edit { try $0.setReplaceable(clipId: clip, on: on) }
        }
    }

    private func label(_ item: MakeClip, _ index: Int) -> String {
        var text = "Clip \(index + 1), \(item.length)"
        if item.replaceable { text += ", people can replace it" }
        if !item.linked.isEmpty {
            text += ", linked with " + item.linked.map { "\($0 + 1)" }.formatted(.list(type: .and))
        }
        return text
    }

    private func caption(_ text: String) -> some View {
        Text(text)
            .font(.caption2.weight(.semibold).monospacedDigit())
            .foregroundStyle(.white)
            .shadow(color: .black.opacity(0.8), radius: 2)
    }

    private func pill(
        _ name: String, _ icon: String?, _ ready: Bool, _ run: @escaping () -> Void
    ) -> some View {
        Button(action: run) {
            HStack(spacing: 6) {
                if let icon { HugeIcon(icon, size: 16) }
                Text(name).font(.footnote.weight(.medium))
            }
            .padding(.horizontal, 12)
            .frame(height: 32)
            .background(Palette.lane, in: Capsule())
            .frame(height: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(ready ? .white : Palette.faint)
        .disabled(!ready)
    }

    @ViewBuilder private func audio(_ making: TemplateMaking) -> some View {
        if making.sounds.isEmpty {
            nothing("This project has no sound to swap.")
        } else {
            VStack(alignment: .leading, spacing: 10) {
                Text("Tap the sound people can swap. One at most.")
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .padding(.horizontal, 16)
                row(making.sounds, id: \.clipId) { sound in
                    Button {
                        model.seek(sound.startUs)
                        model.setTemplateMark(sound.clipId, sound.swappable ? .none : .music)
                    } label: {
                        VStack(spacing: 4) {
                            HugeIcon("audio", size: 20)
                            Text(sound.name.isEmpty ? "Sound" : sound.name)
                                .font(.caption2.weight(.medium))
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 6)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(Palette.lane)
                        .modifier(TileFrame(on: sound.swappable, width: 104))
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.white)
                    .accessibilityLabel("\(sound.name.isEmpty ? "Sound" : sound.name), \(sound.length)")
                    .accessibilityAddTraits(sound.swappable ? .isSelected : [])
                }
            }
            .dynamicTypeSize(...DynamicTypeSize.xLarge)
        }
    }

    @ViewBuilder private func texts(_ making: TemplateMaking) -> some View {
        if making.texts.isEmpty {
            nothing("This project has no text to change.")
        } else {
            VStack(alignment: .leading, spacing: 10) {
                Text("Tap the texts people can change")
                    .font(.footnote)
                    .foregroundStyle(Palette.muted)
                    .padding(.horizontal, 16)
                row(making.texts, id: \.clipId) { text in
                    Button {
                        model.pause()
                        model.seek(text.middleUs)
                        model.setTemplateMark(text.clipId, text.editable ? .none : .text)
                    } label: {
                        Text(text.words.isEmpty ? "Text" : text.words)
                            .font(.caption.weight(.medium))
                            .lineLimit(3)
                            .multilineTextAlignment(.center)
                            .minimumScaleFactor(0.8)
                            .padding(6)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .background(Palette.lane)
                            .modifier(TileFrame(on: text.editable, width: 104))
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(.white)
                    .accessibilityAddTraits(text.editable ? .isSelected : [])
                }
            }
            .dynamicTypeSize(...DynamicTypeSize.xLarge)
        }
    }

    private func nothing(_ text: String) -> some View {
        Text(text)
            .font(.footnote)
            .foregroundStyle(Palette.muted)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 32)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: Steps

    private func back() {
        model.pause()
        failure = nil
        guard step == .clips else { return close() }
        linking = nil
        step = .cover
        model.seek(coverUs)
    }

    private func save() {
        model.pause()
        failure = nil
        linking = nil
        saving = true
        let (name, cover, sound, flexible) = (name, coverUs, sound, flexible)
        model.ask {
            try $0.saveTemplate(name: name, coverUs: cover, sound: sound, flexible: flexible)
        } then: { result in
            saving = false
            switch result {
            case .success: saved()
            case let .failure(EditorError.Failed(message)): failure = message
            case let .failure(error): failure = error.localizedDescription
            }
        }
    }
}

/// The first frame of a clip, read once: a tap on a tile changes marks,
/// never pictures.
private struct MakePoster: View {
    let model: EditorModel
    let clip: String
    @State private var picture: CGImage?

    var body: some View {
        Palette.lane
            .overlay {
                if let picture {
                    Image(decorative: picture, scale: 1).resizable().scaledToFill()
                }
            }
            .task(id: clip) {
                let clip = clip
                picture = try? await model.answer { try $0.makingPoster(clipId: clip, side: 160) }?.image
            }
    }
}

/// A tile's shape, with a tick in its corner when it is on.
private struct TileFrame: ViewModifier {
    let on: Bool
    var width: CGFloat = 64

    func body(content: Content) -> some View {
        content
            .frame(width: width, height: 64)
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay {
                RoundedRectangle(cornerRadius: 8)
                    .strokeBorder(on ? Palette.accent : .clear, lineWidth: 2)
            }
            .overlay(alignment: .topTrailing) {
                Image(systemName: on ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 16, weight: .semibold))
                    .symbolRenderingMode(.palette)
                    .foregroundStyle(on ? Palette.accentInk : .white, on ? Palette.accent : .white)
                    .shadow(color: .black.opacity(on ? 0 : 0.6), radius: 2)
                    .padding(4)
            }
            .contentShape(Rectangle())
    }
}
