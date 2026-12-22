import PhotosUI
import SwiftUI

/// A template's own page: it plays, over and over, with its clip count and
/// length under it, and one button to use it. Using it picks clips for all
/// its places; the project is made once they are picked.
struct TemplatePage: View {
    let template: TemplateSummary
    /// Open the project made from the template and put the picks in it.
    let onOpen: (ProjectSummary, [PlacePick]) -> Void
    let delete: () -> Void

    @State private var model: EditorModel
    /// The cover, until the first picture is drawn.
    @State private var cover: UIImage?
    /// It starts again at its end, until it is paused.
    @State private var repeats = true
    /// The bar's time while a finger is on it.
    @State private var dragging: Double?
    @State private var deleting = false
    @State private var failure: String?
    /// The template clips are being picked for, over this page.
    @State private var picking: TemplatePlaces?
    /// The same with the system's picker, when the library is closed to
    /// Cutlass.
    @State private var systemPlaces: TemplatePlaces?
    @State private var systemPicking = false
    @State private var systemPicked: [PhotosPickerItem] = []
    /// What to do once the library has gone.
    @State private var afterPicking: (() -> Void)?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.displayScale) private var displayScale
    @Environment(\.scenePhase) private var scenePhase

    init(
        template: TemplateSummary, onOpen: @escaping (ProjectSummary, [PlacePick]) -> Void,
        delete: @escaping () -> Void
    ) {
        self.template = template
        self.onOpen = onOpen
        self.delete = delete
        _model = State(initialValue: EditorModel(project: template.path, asTemplate: true))
    }

    private var aspect: CGFloat {
        CGFloat(max(template.width, 1)) / CGFloat(max(template.height, 1))
    }

    private var ready: Bool { !model.isOpening && model.durationUs > 0 }

    var body: some View {
        VStack(spacing: 0) {
            player
            VStack(alignment: .leading, spacing: 16) {
                transport
                VStack(alignment: .leading, spacing: 4) {
                    Text(template.name)
                        .font(.title3.weight(.semibold))
                        .foregroundStyle(Palette.text)
                        .lineLimit(2)
                    Text(template.asks)
                        .font(.subheadline)
                        .foregroundStyle(Palette.muted)
                    if let more = template.changesToo {
                        Text(more)
                            .font(.subheadline)
                            .foregroundStyle(Palette.muted)
                    }
                }
                if let failure = failure ?? model.notice?.text {
                    Text(failure)
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
                Button(action: pick) {
                    Text("Use template")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.capsule)
                .controlSize(.large)
                .tint(Palette.accent)
                .foregroundStyle(Palette.exportInk)
                .accessibilityHint("Picks clips for this template")
            }
            .padding(.horizontal, 16)
            .padding(.top, 8)
            .padding(.bottom, 12)
        }
        .background(Palette.ink)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.hidden, for: .tabBar)
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Button(role: .destructive) { deleting = true } label: {
                        Label("Delete", image: HugeIcon.asset("delete"))
                    }
                } label: {
                    HugeIcon("more")
                }
                .tint(.white)
                .accessibilityLabel("More")
                .confirmationDialog(
                    "Delete \(template.name)?", isPresented: $deleting, titleVisibility: .visible
                ) {
                    Button("Delete", role: .destructive) {
                        hold()
                        dismiss()
                        delete()
                    }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("Projects made from it keep their clips.")
                }
            }
        }
        .task { cover = await ProjectPictures.picture(of: template.path) }
        .onChange(of: ready) { _, ready in if ready { play() } }
        .onChange(of: model.isPlaying) { _, playing in
            // It stopped by itself at the end.
            if !playing, repeats, model.playheadUs >= model.durationUs { model.play() }
        }
        .onDisappear(perform: hold)
        .onChange(of: scenePhase) { _, phase in
            // iOS refuses GPU work in the background: let the layer go.
            if phase == .background {
                hold()
                model.inBackground(true)
            } else if phase == .active {
                model.inBackground(false)
            }
        }
        .fullScreenCover(item: $picking, onDismiss: {
            afterPicking?()
            afterPicking = nil
        }) { places in
            MediaBrowser(
                kinds: places.kinds, places: places,
                add: { _ in
                    afterPicking = { use(places) }
                    picking = nil
                },
                close: { picking = nil },
                useSystemPicker: {
                    afterPicking = { pickWithSystem(places) }
                    picking = nil
                })
        }
        .photosPicker(
            isPresented: $systemPicking, selection: $systemPicked,
            maxSelectionCount: systemPlaces?.places.count, selectionBehavior: .ordered,
            matching: .any(of: [.images, .videos]), preferredItemEncoding: .current)
        .onChange(of: systemPicked) { _, items in
            guard !items.isEmpty, let places = systemPlaces else { return }
            systemPicked = []
            systemPlaces = nil
            for (index, item) in items.enumerated() {
                let media = PickedMedia.system(item)
                _ = places.tap(media, id: item.itemIdentifier ?? "\(index)", video: media.isVideo)
            }
            use(places)
        }
    }

    // MARK: Player

    private var player: some View {
        ZStack {
            if let cover {
                Image(uiImage: cover)
                    .resizable()
                    .aspectRatio(aspect, contentMode: .fit)
            }
            PreviewLayer(model: model)
                .aspectRatio(aspect, contentMode: .fit)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .contentShape(Rectangle())
        .onTapGesture(perform: toggle)
        .accessibilityHidden(true)
        .onGeometryChange(for: CGSize.self, of: \.size) { model.showPreview(in: $0, scale: displayScale) }
    }

    private var transport: some View {
        HStack(spacing: 12) {
            Button(action: toggle) {
                HugeIcon(model.isPlaying ? "pause" : "play", size: 24)
                    .frame(width: 32, height: 44, alignment: .leading)
                    .contentShape(Rectangle())
            }
            .disabled(!ready)
            .accessibilityLabel(model.isPlaying ? "Pause" : "Play")
            Slider(
                value: Binding(
                    get: { dragging ?? Double(model.playheadUs) },
                    set: { value in
                        dragging = value
                        model.seek(Int64(value))
                    }),
                in: 0...Double(max(model.durationUs, 1))
            ) { editing in
                if editing { hold() } else { dragging = nil }
            }
            .tint(.white)
            .disabled(!ready)
            .accessibilityLabel("Playhead")
            .accessibilityValue(clock(timeUs: Int64(dragging ?? Double(model.playheadUs))))
            Text(clock(timeUs: Int64(dragging ?? Double(model.playheadUs))))
                .font(.caption.monospacedDigit())
        }
        .foregroundStyle(.white)
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
    }

    private func toggle() {
        guard ready else { return }
        if model.isPlaying { hold() } else { play() }
    }

    private func play() {
        repeats = true
        model.play()
    }

    /// Pause, and stay paused.
    private func hold() {
        repeats = false
        model.pause()
    }

    // MARK: Using it

    /// Pick clips for the template's places.
    private func pick() {
        hold()
        attempt {
            let places = try TemplatePlaces(template)
            if MediaLibrary.currentAccess() == .none {
                pickWithSystem(places)
            } else {
                picking = places
            }
        }
    }

    private func pickWithSystem(_ places: TemplatePlaces) {
        systemPlaces = places
        systemPicking = true
    }

    /// Start a new project from the template and open it with the picks.
    private func use(_ places: TemplatePlaces) {
        attempt {
            let path = try useTemplate(root: Places.root, template: template.path)
            guard let made = listProjects(root: Places.root).first(where: { $0.path == path })
            else { return }
            onOpen(made, places.picked)
            // The project closes onto the list, not onto this page.
            dismiss()
        }
    }

    /// Run a change in Rust, showing its refusal.
    private func attempt(_ body: () throws -> Void) {
        do {
            try body()
            failure = nil
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }
}

extension TemplateSummary {
    /// What else a person may change, or nil when only the clips.
    var changesToo: String? {
        let words = texts == 1 ? "1 text" : "\(texts) texts"
        return switch (texts > 0, music) {
        case (true, true): "You can also change \(words) and the music"
        case (true, false): "You can also change \(words)"
        case (false, true): "You can also change the music"
        case (false, false): nil
        }
    }
}
