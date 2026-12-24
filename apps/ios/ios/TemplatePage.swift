import PhotosUI
import SwiftUI

/// A template's own page: it plays over and over, as wide as the screen,
/// with its length and clip count over its foot and one button to use it. A
/// tap pauses it, which brings out the bar to look through it. Using it picks clips for all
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
    /// Picks of the system's picker that no place takes, for the alert.
    @State private var unused: UnusedPicks?
    @State private var showsUnused = false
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
        ZStack(alignment: .bottom) {
            player
            spokenPlayer
            details
        }
        .background(.black)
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
        .onAppear(perform: model.openTemplate)
        .task { cover = await ProjectPictures.picture(of: template.path) }
        .onChange(of: ready) { _, ready in if ready { play() } }
        .onChange(of: model.isPlaying) { _, playing in
            // It stopped by itself at the end. The screen stays on for the
            // first time through only, so a phone put down still locks.
            if !playing, repeats, model.playheadUs >= model.durationUs { model.play(awake: false) }
        }
        .onDisappear(perform: hold)
        .onChange(of: scenePhase) { _, phase in
            // iOS refuses GPU work in the background: let the layer go.
            if phase == .background {
                repeats = false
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
            maxSelectionCount: systemPlaces?.separate, selectionBehavior: .ordered,
            matching: (systemPlaces?.kinds ?? .all).filter, preferredItemEncoding: .current)
        .onChange(of: systemPicked) { _, items in
            guard !items.isEmpty, let places = systemPlaces else { return }
            systemPicked = []
            systemPlaces = nil
            put(items.map { .system($0) }, in: places)
        }
        .alert(unused?.title ?? "", isPresented: $showsUnused, presenting: unused) { unused in
            if !unused.places.picked.isEmpty {
                Button("Use the rest") { use(unused.places) }
            }
            Button("Pick again") { attempt { pickWithSystem(try TemplatePlaces(template)) } }
            Button("Cancel", role: .cancel) {}
        } message: { unused in
            Text(unused.message)
        }
        #if DEBUG
        .onAppear {
            TemplateBench.pick = { files in
                attempt { put(files.map { .file($0) }, in: try TemplatePlaces(template)) }
            }
        }
        #endif
    }

    // MARK: Player

    /// Behind the bars too, on the black a video's own bars have, so the
    /// picture has no edge around it.
    private var player: some View {
        ZStack {
            if let cover {
                Image(uiImage: cover)
                    .resizable()
                    .aspectRatio(aspect, contentMode: .fit)
            }
            PreviewLayer(model: model)
                .aspectRatio(aspect, contentMode: .fit)
            if paused {
                Image(systemName: "play.fill")
                    .font(.system(size: 44))
                    .foregroundStyle(.white)
                    .shadow(color: .black.opacity(0.4), radius: 8)
                    .transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .contentShape(Rectangle())
        .onTapGesture(perform: toggle)
        .onGeometryChange(for: CGSize.self, of: \.size) { model.showPreview(in: $0, scale: displayScale) }
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }

    /// The player as VoiceOver finds it, clear of the top bar, whose buttons
    /// it would otherwise cover.
    private var spokenPlayer: some View {
        Color.clear
            .accessibilityElement()
            .accessibilityLabel(model.isPlaying ? "Pause" : "Play")
            .accessibilityAddTraits(.isButton)
            .accessibilityAction(.default, toggle)
            .allowsHitTesting(false)
    }

    /// Paused by the person, rather than starting over at its end.
    private var paused: Bool { ready && !model.isPlaying && !repeats }

    private var details: some View {
        VStack(alignment: .leading, spacing: 16) {
            if paused { bar }
            VStack(alignment: .leading, spacing: 6) {
                Text(template.name)
                    .font(.title3.weight(.semibold))
                    .lineLimit(2)
                TemplateFacts(template: template, full: true, icon: 18)
                    .font(.subheadline.weight(.medium))
            }
            .allowsHitTesting(false)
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
            .tint(Palette.button)
            .foregroundStyle(Palette.buttonInk)
            .accessibilityHint("Picks clips for this template")
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.top, 48)
        .padding(.bottom, 12)
        // The words stay readable over a bright picture.
        .background {
            LinearGradient(
                stops: [
                    .init(color: .clear, location: 0),
                    .init(color: .black.opacity(0.55), location: 0.3),
                    .init(color: .black.opacity(0.8), location: 1),
                ],
                startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()
                .allowsHitTesting(false)
        }
        .animation(.easeOut(duration: 0.15), value: paused)
    }

    private var bar: some View {
        HStack(spacing: 12) {
            PlayLine(
                timeUs: model.playheadUs, durationUs: model.durationUs, dragging: $dragging,
                seek: { model.seek($0) })
            Text(time)
                .font(.caption.monospacedDigit())
        }
        .dynamicTypeSize(...DynamicTypeSize.xxLarge)
        .transition(.opacity)
    }

    private var time: String { clock(timeUs: Int64(dragging ?? Double(model.playheadUs))) }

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

    /// Put what the system's picker gave in the places, and go on when all
    /// of it went in. What does not fit is told first.
    private func put(_ items: [PickedMedia], in places: TemplatePlaces) {
        var left: [PickedMedia] = []
        for (index, media) in items.enumerated() {
            switch places.putWhereItFits(media, id: media.libraryId ?? "\(index)") {
            case .filled, .askLinked: break
            case .full, .refused: left.append(media)
            }
        }
        if left.isEmpty { return use(places) }
        unused = UnusedPicks(places: places, count: items.count, left: left)
        showsUnused = true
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

/// Items picked for a template that none of its empty places takes.
private struct UnusedPicks {
    let places: TemplatePlaces
    /// How many were picked in all.
    let count: Int
    let left: [PickedMedia]

    var title: String {
        if left.count == count { return count == 1 ? "Your pick does not fit" : "None of your picks fit" }
        return left.count == 1 ? "1 of \(count) picks does not fit" : "\(left.count) of \(count) picks do not fit"
    }

    var message: String {
        if places.current == nil { return "Every clip of the template is filled." }
        return "The clips still empty take only \(left.contains(where: \.isVideo) ? "photos" : "videos")."
    }
}
