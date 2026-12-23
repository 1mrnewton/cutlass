import SwiftUI
import UniformTypeIdentifiers

extension EditorModel {
    /// The clip as a template; nil for any other clip.
    func templateView(_ clip: String) -> TemplateView? {
        reading("templateView:" + clip, or: nil) { try $0.templateView(clipId: clip) }
    }

    func templatePoster(_ clip: String, _ slot: String) -> CGImage? {
        reading("templatePoster:\(clip):\(slot)", or: nil) {
            try $0.templatePoster(clipId: clip, slotId: slot, side: 160)
        }?.image
    }

    func fillTemplateSlot(_ clip: String, _ slot: String, with url: URL) {
        let path = url.path(percentEncoded: false)
        edit { try $0.fillTemplateSlot(clipId: clip, slotId: slot, path: path) } then: {
            self.sweepMattes()
        }
    }

    /// Read the template again behind everything sent; `then` hears once
    /// `templateView` gives what was read.
    func readTemplateView(_ clip: String, then: @escaping () -> Void) {
        readAgain("templateView:" + clip, or: nil as TemplateView?, { try $0.templateView(clipId: clip) }, then: then)
    }

    /// `read` hears that the project was read again, the words kept or not.
    func setTemplateText(_ clip: String, _ text: String, _ words: String, read: @escaping () -> Void = {}) {
        edit({ try $0.setTemplateText(clipId: clip, textId: text, words: words) }, read: read)
    }

    func setTemplateMusic(_ clip: String, with url: URL) {
        let access = FileAccess(url)
        let path = url.path(percentEncoded: false)
        // The file stays open to the app until Rust has read it.
        edit { try $0.setTemplateMusic(clipId: clip, path: path) } read: {
            access.end()
        }
    }

    func setTemplateMusicVolume(_ clip: String, _ volume: Double) {
        edit { try $0.setTemplateMusicVolume(clipId: clip, volume: volume) }
    }

    func setSlotSound(_ clip: String, _ slot: String, _ on: Bool) {
        edit { try $0.setSlotSound(clipId: clip, slotId: slot, on: on) }
    }

    func addTemplatePlace(_ clip: String, after slot: String) {
        edit { try $0.addTemplatePlace(clipId: clip, slotId: slot) }
    }

    func removeTemplatePlace(_ clip: String, _ slot: String) {
        edit { try $0.removeTemplatePlace(clipId: clip, slotId: slot) }
    }

    func templateMark(_ clip: String) -> TemplateMarkKind {
        reading("templateMark:" + clip, or: .none) { try $0.templateMark(clipId: clip) }
    }

    func setTemplateMark(_ clip: String, _ mark: TemplateMarkKind) {
        edit { try $0.setTemplateMark(clipId: clip, mark: mark) }
    }
}

/// A template clip: its places to fill, each with its picture, then its
/// words and its music. A tap on a place picks a photo or video for it;
/// Rust builds every fill as one undo step, as on the desktop.
struct TemplatePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    @State private var filling: String?
    @State private var picking = false
    /// What the place being filled takes, so the browser shows only that.
    @State private var fillingKinds = MediaLibrary.Kinds.all
    @State private var choosingMusic = false
    /// The words typed that the project is not yet seen to hold, by text,
    /// and the texts typed in since their words were last sent. A field
    /// with no entry says what the project says, so it follows an Undo.
    @State private var words: [String: String] = [:]
    @State private var unsent: Set<String> = []
    /// How many times each text's words were sent: only the last send's
    /// answer lets the field go back to the project's words.
    @State private var sends: [String: Int] = [:]
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        let _ = model.edits
        let view = model.templateView(clip)
        PanelFrame(title: view?.badge ?? "Template", close: close) {
            if let view {
                VStack(alignment: .leading, spacing: 12) {
                    places(view)
                    ForEach(view.texts, id: \.textId) { text in
                        TextField(
                            "Words",
                            text: Binding(
                                get: { words[text.textId] ?? text.words },
                                set: { typed in
                                    guard typed != words[text.textId] ?? text.words else { return }
                                    words[text.textId] = typed
                                    unsent.insert(text.textId)
                                })
                        )
                        // Done sends what the field says whether or not it
                        // was typed just now: Rust drops words that are no
                        // change, and saves again after a save that failed.
                        .onSubmit { send(text.textId, words[text.textId] ?? text.words) }
                        .textFieldStyle(.roundedBorder)
                        .submitLabel(.done)
                        .accessibilityLabel("Template words")
                    }
                    if view.hasMusic { music(view.musicVolume) }
                }
            } else {
                Text("Select a template clip").font(.footnote).foregroundStyle(Palette.muted)
            }
        }
        .onDisappear(perform: keepWords)
        .onChange(of: scenePhase) { was, _ in
            if was == .active { keepWords() }
        }
        .onChange(of: model.typedAsks) { keepWords() }
        .mediaBrowser(isPresented: $picking, most: 1, kinds: fillingKinds) { fill($0) }
        .fileImporter(
            isPresented: $choosingMusic, allowedContentTypes: [.audio], allowsMultipleSelection: false
        ) { result in
            switch result {
            case let .success(urls): if let url = urls.first { model.setTemplateMusic(clip, with: url) }
            case let .failure(error): model.show(error)
            }
        }
    }

    private func places(_ view: TemplateView) -> some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(Array(view.places.enumerated()), id: \.element.slotId) { index, place in
                    tile(place, index: index, flexible: view.flexible)
                }
            }
            .padding(2)
        }
    }

    private func tile(_ place: TemplatePlace, index: Int, flexible: Bool) -> some View {
        VStack(spacing: 4) {
            Button {
                filling = place.slotId
                fillingKinds = .taken(by: place.takes)
                picking = true
            } label: {
                Color(white: 0.18)
                    .overlay {
                        if let poster = model.templatePoster(clip, place.slotId) {
                            Image(decorative: poster, scale: 1).resizable().scaledToFill()
                        }
                    }
                    .overlay(alignment: .bottomLeading) {
                        Text(ProjectCard.length(place.lengthUs))
                            .font(.caption2.monospacedDigit())
                            .padding(3)
                            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 3))
                            .padding(3)
                    }
                    .frame(width: 64, height: 64)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                    .overlay(
                        RoundedRectangle(cornerRadius: 6)
                            .stroke(place.filled ? Palette.accent : .clear, lineWidth: 2))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Place \(index + 1), \(place.filled ? "replaced" : "to be replaced")")
            .contextMenu {
                if flexible {
                    Button("Add a place after") { model.addTemplatePlace(clip, after: place.slotId) }
                    Button("Take this place out", role: .destructive) {
                        model.removeTemplatePlace(clip, place.slotId)
                    }
                }
            }
            if let sound = place.sound {
                Button { model.setSlotSound(clip, place.slotId, !sound) } label: {
                    HugeIcon(sound ? "volume" : "volumeOff", size: 16)
                        .frame(width: 32, height: 24)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel(sound ? "Turn sound off" : "Turn sound on")
            } else {
                Color.clear.frame(height: 24)
            }
        }
    }

    private func music(_ volume: Double) -> some View {
        HStack(spacing: 12) {
            Button { choosingMusic = true } label: {
                Text("Replace music")
                    .font(.footnote.weight(.semibold))
                    .padding(.horizontal, 10)
                    .frame(height: 30)
                    .background(Color(white: 0.2), in: RoundedRectangle(cornerRadius: 6))
            }
            .buttonStyle(.plain)
            VolumeSlider(label: "Music volume", volume: volume) {
                model.setTemplateMusicVolume(clip, $0)
            }
        }
    }

    /// Give the project the words typed since they were last sent: when
    /// the panel closes, when the app leaves the screen, where iOS may
    /// remove it, and when Export is tapped.
    private func keepWords() {
        for text in unsent {
            if let typed = words[text] { send(text, typed) }
        }
    }

    /// Give the project `typed` as the words of `text`. Once the template
    /// is read again behind that edit the field says what it says, unless
    /// more was typed or sent meanwhile: so words that were refused, or
    /// taken back by Undo, do not stay in the field as if the project held
    /// them. Until that reading is here the field keeps the typed words:
    /// the one held from before the edit would put the old words back for
    /// a moment, and a letter typed then would be added to those.
    private func send(_ text: String, _ typed: String) {
        // Closed because its clip went, or while an export has the project.
        guard model.takesEdits, model.lanes.contains(where: { $0.clips.contains { $0.id == clip } })
        else { return }
        unsent.remove(text)
        let mine = (sends[text] ?? 0) + 1
        sends[text] = mine
        let clip = clip
        model.setTemplateText(clip, text, typed) {
            model.readTemplateView(clip) {
                if sends[text] == mine, !unsent.contains(text) { words[text] = nil }
            }
        }
    }

    private func fill(_ items: [PickedMedia]) {
        guard let item = items.first, let slot = filling else { return }
        let clip = clip
        model.bring(item) { [model] in model.fillTemplateSlot(clip, slot, with: $0) }
    }
}

/// Template mark: whether a clip is a place to fill, words to change or
/// the music to swap when its project is saved as a template.
struct TemplateMarkPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    private static let marks: [(TemplateMarkKind, String)] = [
        (.none, "None"), (.slot, "Replaceable"), (.text, "Editable text"), (.music, "Music"),
    ]

    var body: some View {
        let _ = model.edits
        let mark = model.templateMark(clip)
        PanelFrame(title: "Template mark", close: close) {
            HStack(spacing: 8) {
                ForEach(Self.marks, id: \.1) { kind, label in
                    Button { model.setTemplateMark(clip, kind) } label: {
                        Text(label)
                            .font(.footnote.weight(.medium))
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                            .frame(maxWidth: .infinity, minHeight: 40)
                            .background(
                                mark == kind ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                                in: RoundedRectangle(cornerRadius: 8))
                            .overlay(
                                RoundedRectangle(cornerRadius: 8)
                                    .stroke(mark == kind ? Palette.accent : .clear, lineWidth: 1.5))
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(mark == kind ? .isSelected : [])
                }
            }
        }
    }
}
