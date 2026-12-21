import Photos
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// The clips picked on the home screen, kept while a project is open so
/// coming back finds them still picked. Starting a project empties them.
@Observable
final class HomePicks {
    @ObservationIgnored let pick = LibraryPick(most: 0)
    /// The picks in order and the trimmed parts, mirrored for SwiftUI.
    private(set) var ids: [String] = []
    private(set) var parts: [String: ClipPart] = [:]

    func number(_ id: String) -> UInt32? { ids.isEmpty ? nil : pick.number(id: id) }

    func tap(_ id: String) {
        _ = pick.tap(id: id)
        ids = pick.ids()
    }

    /// Keep `start..end` of a video and pick it. Returns the part kept.
    func keep(_ asset: PHAsset, _ start: Int64, _ end: Int64) -> ClipPart {
        let id = asset.localIdentifier
        let kept = pick.setPart(
            id: id, startUs: start, endUs: end, lengthUs: Int64(asset.duration * 1_000_000))
        parts[id] = pick.part(id: id)
        if pick.number(id: id) == nil { tap(id) }
        return kept
    }

    func clear() {
        pick.clear()
        ids = []
        parts = [:]
    }
}

/// The launch screen: the last projects in one row, then the phone's own
/// photos and videos. Tapping them in the order they play and pressing
/// Start editing makes a project of them.
struct HomeScreen: View {
    let picks: HomePicks
    /// Changes when an editor closes over this screen.
    let closed: Int
    /// Open a project, bringing the picked items onto its main row.
    let open: (ProjectSummary, [PickedMedia]) -> Void

    @State private var projects: [ProjectSummary] = []
    @State private var failure: String?
    @State private var library = MediaLibrary(kinds: .all)
    @State private var glow = HomeScreen.lastGlow
    @State private var scroll = HomeScroll()
    @State private var frames = TileFrames()
    @State private var previewing: PHAsset?
    /// The item the previewer shows now; its tile is hidden meanwhile.
    @State private var showing: String?
    @State private var scrollTarget: String?
    @State private var showsAll = false
    @State private var showsAbout = false
    @State private var showsSources = false
    /// Files was chosen; its picker opens once the sheet has gone.
    @State private var wantsFiles = false
    /// Counts the choices of what to show; each takes the page to its top.
    @State private var toTop = 0
    @State private var importingFiles = false
    @State private var systemPicking = false
    @State private var systemPicked: [PhotosPickerItem] = []

    /// The glow shown last, so a new home screen does not flash.
    private static var lastGlow: UIImage?
    private static let glowHeight: CGFloat = 430
    private static let pageTop = "home.top"

    var body: some View {
        ZStack {
            if showsAll {
                ProjectsScreen(closed: closed, back: { showsAll = false; reload() }) { open($0, []) }
                    .transition(.move(edge: .trailing))
                    .zIndex(1)
            }
            home
                // Covered by the page of all projects or a preview.
                .accessibilityHidden(showsAll || previewing != nil)
            if let previewing { preview(previewing) }
        }
        .coordinateSpace(.named(MediaBrowser.space))
        .animation(.easeOut(duration: 0.2), value: showsAll)
        .onAppear(perform: reload)
        .onChange(of: closed) { reload() }
        .task(id: projects.first.map { "\($0.path)\($0.modifiedMs)" }) {
            let made: UIImage? = if let last = projects.first {
                await ProjectPictures.glow(of: last.path)
            } else { nil }
            guard !Task.isCancelled else { return }
            glow = made
            Self.lastGlow = made
        }
        .sheet(isPresented: $showsAbout) { AboutSheet() }
        .sheet(isPresented: $showsSources) {
            if wantsFiles {
                wantsFiles = false
                importingFiles = true
            }
        } content: { sourceSheet }
        .photosPicker(
            isPresented: $systemPicking, selection: $systemPicked,
            matching: .any(of: [.images, .videos]), preferredItemEncoding: .current)
        .onChange(of: systemPicked) { _, items in
            guard !items.isEmpty else { return }
            systemPicked = []
            start(with: items.map(PickedMedia.system))
        }
        .fileImporter(
            isPresented: $importingFiles, allowedContentTypes: [.movie, .image],
            allowsMultipleSelection: true
        ) { result in
            switch result {
            case let .success(urls): if !urls.isEmpty { start(with: urls.map(PickedMedia.file)) }
            case let .failure(error): failure = error.localizedDescription
            }
        }
    }

    private var home: some View {
        ScrollViewReader { scroller in
            ScrollView {
                VStack(spacing: 0) {
                    top
                        .id(Self.pageTop)
                        .onGeometryChange(for: CGFloat.self, of: \.size.height) { scroll.headerAt = $0 }
                    LazyVGrid(
                        columns: Array(repeating: GridItem(.flexible(), spacing: 2), count: 3),
                        spacing: 2, pinnedViews: [.sectionHeaders]
                    ) {
                        Section { tiles } header: { clipsHeader }
                    }
                    if !showsLibrary { access }
                    else if library.items.count == 0 { nothingHere }
                }
                .onGeometryChange(for: CGFloat.self) { proxy in
                    -proxy.frame(in: .scrollView).minY
                } action: { scroll.y = $0 }
            }
            .scrollIndicators(.hidden)
            // The last clips scroll clear of the floating button.
            .contentMargins(.bottom, 84, for: .scrollContent)
            .onGeometryChange(for: CGRect.self) { proxy in
                proxy.frame(in: .named(MediaBrowser.space))
            } action: { frames.grid = $0 }
            .onChange(of: toTop) { scroller.scrollTo(Self.pageTop, anchor: .top) }
            .onChange(of: scrollTarget) { _, target in
                guard let target else { return }
                scroller.scrollTo(target, anchor: .center)
                scrollTarget = nil
            }
        }
        .background { HomeGlow(picture: glow, height: Self.glowHeight, scroll: scroll) }
        .overlay(alignment: .top) { StatusBarCover(scroll: scroll) }
        .overlay(alignment: .bottomTrailing) {
            if picks.ids.isEmpty { newProject }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !picks.ids.isEmpty { tray }
        }
        .animation(.easeOut(duration: 0.2), value: picks.ids.isEmpty)
    }

    // MARK: The projects

    private var top: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Cutlass")
                    .font(.title.weight(.bold))
                    .foregroundStyle(.white)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                Button { showsAbout = true } label: {
                    HugeIcon("settings")
                        .foregroundStyle(.white)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .padding(.trailing, -11)
                .accessibilityLabel("About")
            }
            .padding(.top, 4)
            if !projects.isEmpty {
                HStack {
                    Text("Projects")
                        .font(.headline)
                        .foregroundStyle(.white)
                        .accessibilityAddTraits(.isHeader)
                    Spacer()
                    Button { showsAll = true } label: {
                        HStack(spacing: 4) {
                            Text("All \(projects.count)")
                                .font(.subheadline.monospacedDigit())
                            HugeIcon("chevron", size: 14)
                        }
                        .foregroundStyle(Palette.onGlow)
                        .frame(minHeight: 44)
                        .contentShape(Rectangle())
                    }
                    .accessibilityLabel("All \(projects.count) projects")
                }
            }
            if !projects.isEmpty { projectRow }
            if let failure {
                Text(failure)
                    .font(.footnote)
                    .foregroundStyle(.red)
                    .padding(.top, 10)
            }
        }
        .padding(.horizontal, 16)
        .padding(.bottom, 14)
    }

    /// Every project, the last edited first. The row runs to the screen's
    /// edges.
    private var projectRow: some View {
        ScrollViewReader { scroller in
            ScrollView(.horizontal) {
                LazyHStack(alignment: .top, spacing: 10) {
                    ForEach(projects, id: \.path) { project in
                        Button { open(project, []) } label: {
                            HomeCard(project: project, last: project.path == projects.first?.path)
                        }
                        .buttonStyle(.plain)
                        .accessibilityHint("Continues this project")
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
            }
            // A margin, not padding: scrolling to the first card keeps it.
            .contentMargins(.horizontal, 16, for: .scrollContent)
            .scrollIndicators(.hidden)
            // A project just edited moves to the front: show it there.
            .onChange(of: projects.first?.path) { _, first in
                if let first { scroller.scrollTo(first) }
            }
        }
        .padding(.horizontal, -16)
    }

    /// A new empty project, floating over the clips. It gives way to the
    /// tray, whose button starts a project too.
    private var newProject: some View {
        Button { start(with: []) } label: {
            HugeIcon("plus", size: 26)
                .foregroundStyle(.white)
                .frame(width: 60, height: 60)
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .modifier(FloatingGlass())
        .padding(.trailing, 20)
        .padding(.bottom, 8)
        .accessibilityLabel("New project")
        .transition(.scale(scale: 0.6).combined(with: .opacity))
    }

    // MARK: The clips

    /// Whether Cutlass may read the library, all of it or a part.
    private var showsLibrary: Bool { library.access == .all || library.access == .some }

    private var clipsHeader: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Start from your clips")
                    .font(.headline)
                    .foregroundStyle(.white)
                    .accessibilityAddTraits(.isHeader)
                Spacer()
                if showsLibrary { sourceButton }
            }
            .padding(.horizontal, 16)
            .frame(height: 44)
            if library.access == .some {
                HStack(spacing: 10) {
                    Text("Cutlass sees only the items you chose.")
                        .foregroundStyle(Palette.onGlow)
                    Spacer()
                    Button("Manage") { library.manage() }
                        .fontWeight(.semibold)
                        .foregroundStyle(Palette.accent)
                }
                .font(.footnote)
                .padding(.horizontal, 16)
                .padding(.bottom, 10)
            }
        }
        .background { PinnedBase(scroll: scroll) }
    }

    /// What shows now; a tap opens the sheet to change it.
    private var sourceButton: some View {
        Button { showsSources = true } label: {
            HStack(spacing: 4) {
                Text(library.album?.title ?? library.tab.rawValue)
                    .font(.subheadline)
                    .lineLimit(1)
                HugeIcon("chevron", size: 14)
                    .rotationEffect(.degrees(90))
            }
            .foregroundStyle(Palette.onGlow)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .accessibilityLabel("Showing \(library.album?.title ?? library.tab.rawValue)")
        .accessibilityHint("Chooses which clips show")
    }

    @ViewBuilder private var tiles: some View {
        if showsLibrary {
            let items = library.items
            ForEach(0..<items.count, id: \.self) { index in
                let asset = items.object(at: index)
                let id = asset.localIdentifier
                LibraryTile(
                    asset: asset, number: picks.number(id), used: false, part: picks.parts[id],
                    showsCircle: true, holdsToPreview: true, side: 140,
                    thumbnails: library.thumbnails,
                    tap: { picks.tap(id) },
                    preview: {
                        previewing = asset
                        showing = id
                    }
                )
                .opacity(showing == id ? 0 : 1)
                .onGeometryChange(for: CGRect.self) { proxy in
                    proxy.frame(in: .named(MediaBrowser.space))
                } action: { frames.frames[id] = $0 }
                .onDisappear { frames.frames[id] = nil }
                .id(id)
            }
        }
    }

    private var nothingHere: some View {
        Text("No photos or videos")
            .font(.subheadline)
            .foregroundStyle(Palette.muted)
            .padding(.top, 60)
    }

    /// Shown in place of the clips until the library is open to Cutlass.
    /// iOS asks only after the button says what for; once it was refused,
    /// the system picker does the same job.
    private var access: some View {
        let asks = library.access == .notAsked
        return VStack(spacing: 14) {
            Text(asks
                ? "See your photos and videos here and tap them in the order they play."
                : "Pick photos and videos in the order they play.")
                .font(.subheadline)
                .foregroundStyle(Palette.onGlow)
                .multilineTextAlignment(.center)
            Button {
                if asks { Task { await library.ask() } } else { systemPicking = true }
            } label: {
                Text(asks ? "Show my clips" : "Choose clips")
                    .font(.headline)
                    .foregroundStyle(Palette.exportInk)
                    .frame(maxWidth: 260)
                    .padding(.vertical, 12)
                    .background(Palette.accent, in: Capsule())
            }
            if asks {
                Button("Choose clips without access") { systemPicking = true }
                    .font(.subheadline)
                    .foregroundStyle(Palette.onGlow)
                    .frame(minHeight: 44)
            } else if let settings = URL(string: UIApplication.openSettingsURLString) {
                Link("Allow access in Settings", destination: settings)
                    .font(.subheadline)
                    .foregroundStyle(Palette.onGlow)
                    .frame(minHeight: 44)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 24)
        .padding(.vertical, 32)
        .background(Palette.inkCard, in: RoundedRectangle(cornerRadius: 16))
        .padding(.horizontal, 16)
        .padding(.top, 6)
    }

    /// Which clips show: a kind, the Files app, or an album. The system's
    /// own sheet, bar and list, so it looks and closes like every other
    /// sheet on the phone; it floats at half height and stays there.
    private var sourceSheet: some View {
        NavigationStack {
            List {
                Section {
                    kindRow(.recents, icon: "clock")
                    kindRow(.videos, icon: "video")
                    kindRow(.photos, icon: "photo")
                    Button {
                        wantsFiles = true
                        showsSources = false
                    } label: { sourceLabel("Files", icon: "folder", chosen: false) }
                }
                if !library.albums.isEmpty {
                    Section("Albums") {
                        ForEach(library.albums) { albumRow($0) }
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .navigationTitle("Show clips from")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if #available(iOS 26, *) {
                        Button(role: .close) { showsSources = false }
                    } else {
                        Button("Close") { showsSources = false }
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
        .onAppear { library.readAlbums() }
        .presentationDetents([.medium])
        .presentationDragIndicator(.visible)
    }

    private func kindRow(_ tab: MediaLibrary.Tab, icon: String) -> some View {
        let chosen = library.album == nil && library.tab == tab
        return Button { show(tab, nil) } label: {
            sourceLabel(tab.rawValue, icon: icon, chosen: chosen)
        }
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    private func albumRow(_ album: MediaLibrary.Album) -> some View {
        let chosen = library.album?.id == album.id
        return Button { show(.albums, album) } label: {
            AlbumRow(album: album, thumbnails: library.thumbnails) {
                if chosen { chosenMark }
            }
        }
        .accessibilityLabel("\(album.title), \(album.count) items")
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    private func sourceLabel(_ title: String, icon: String, chosen: Bool) -> some View {
        HStack {
            Label {
                Text(title).foregroundStyle(Palette.text)
            } icon: {
                Image(systemName: icon).foregroundStyle(Palette.onGlow)
            }
            Spacer()
            if chosen { chosenMark }
        }
        .contentShape(Rectangle())
    }

    private var chosenMark: some View {
        Image(systemName: "checkmark")
            .fontWeight(.semibold)
            .foregroundStyle(Palette.accent)
            .accessibilityHidden(true)
    }

    /// Show a kind or an album from its newest item, the page at its top.
    private func show(_ tab: MediaLibrary.Tab, _ album: MediaLibrary.Album?) {
        library.tab = tab
        library.album = album
        toTop += 1
        showsSources = false
    }

    // MARK: Starting

    /// What is picked, and the button that makes a project of it.
    private var tray: some View {
        let assets = library.assets(picks.ids)
        return HStack(spacing: 12) {
            HStack(spacing: -10) {
                ForEach(assets.suffix(3), id: \.localIdentifier) { asset in
                    AssetThumbnail(asset: asset, side: 40, thumbnails: library.thumbnails)
                        .frame(width: 40, height: 40)
                        .clipShape(RoundedRectangle(cornerRadius: 8))
                        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Palette.inkCard, lineWidth: 2))
                }
            }
            .accessibilityHidden(true)
            Text(trayLabel(assets))
                .font(.subheadline.monospacedDigit())
                .foregroundStyle(Palette.onGlow)
                .lineLimit(1)
            Spacer(minLength: 0)
            Button {
                start(with: assets.map { .library($0, picks.parts[$0.localIdentifier]) })
            } label: {
                Text("Start editing")
                    .font(.headline)
                    .foregroundStyle(Palette.exportInk)
                    .lineLimit(1)
                    .fixedSize()
                    .padding(.horizontal, 20)
                    .padding(.vertical, 12)
                    .background(Palette.accent, in: Capsule())
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background {
            UnevenRoundedRectangle(topLeadingRadius: 18, topTrailingRadius: 18)
                .fill(Palette.inkCard)
                .ignoresSafeArea(edges: .bottom)
        }
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    /// The count, with the running time when every pick is a video: how
    /// long a photo stays is the editor's to say.
    private func trayLabel(_ assets: [PHAsset]) -> String {
        let count = assets.count == 1 ? "1 clip" : "\(assets.count) clips"
        guard assets.allSatisfy({ $0.mediaType == .video }) else { return count }
        let length = assets.reduce(Int64(0)) { sum, asset in
            sum + (picks.parts[asset.localIdentifier].map { $0.endUs - $0.startUs }
                ?? Int64(asset.duration * 1_000_000))
        }
        return "\(count), \(mediaLength(lengthUs: length))"
    }

    private func reload() {
        projects = listProjects(root: Places.root)
    }

    /// Make a project, open it and bring `items` onto its main row.
    private func start(with items: [PickedMedia]) {
        do {
            let path = try createProject(root: Places.root)
            failure = nil
            guard let made = listProjects(root: Places.root).first(where: { $0.path == path }) else {
                return reload()
            }
            if !items.isEmpty { picks.clear() }
            open(made, items)
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }

    private func preview(_ first: PHAsset) -> some View {
        MediaPreview(
            items: library.items, first: first,
            tile: { frames.frames[$0] },
            number: { picks.number($0) },
            used: { _ in false },
            trims: true, part: { picks.parts[$0] },
            toggle: { picks.tap($0) },
            setPart: { asset, start, end in picks.keep(asset, start, end) },
            moved: { asset in
                let id = asset.localIdentifier
                showing = id
                if !frames.shows(id) { scrollTarget = id }
            },
            close: {
                previewing = nil
                showing = nil
            })
        .id(first.localIdentifier)
    }
}

/// The system's own glass behind a round button, which bends what is under
/// it and answers a touch; a frosted circle before iOS 26.
private struct FloatingGlass: ViewModifier {
    func body(content: Content) -> some View {
        if #available(iOS 26, *) {
            content.glassEffect(.regular.interactive(), in: .circle)
        } else {
            content
                .background(.ultraThinMaterial, in: Circle())
                .overlay(Circle().stroke(.white.opacity(0.18), lineWidth: 1))
                .shadow(color: .black.opacity(0.35), radius: 10, y: 4)
        }
    }
}

/// The base behind the clips' header once it stays at the top, so tiles
/// pass under it.
private struct PinnedBase: View {
    let scroll: HomeScroll
    var body: some View { Palette.ink.opacity(scroll.pinned) }
}

/// The same base behind the status bar.
private struct StatusBarCover: View {
    let scroll: HomeScroll
    var body: some View {
        Color.clear
            .frame(maxWidth: .infinity)
            .frame(height: 0)
            .background(Palette.ink.opacity(scroll.pinned), ignoresSafeAreaEdges: .top)
            .allowsHitTesting(false)
    }
}

/// A project in the home row: its picture in the project's own shape, over
/// its name and when it was edited. The last one has a play mark.
struct HomeCard: View {
    let project: ProjectSummary
    let last: Bool
    @State private var picture: UIImage?

    static let height: CGFloat = 124
    /// The least width for the words under a tall, narrow picture.
    static let textWidth: CGFloat = 84

    /// The picture's width at the row's height. The picture decides once it
    /// is here; until then the canvas does, so the card keeps its size. A
    /// very long or very narrow one is cropped to a shape that can be seen.
    private var width: CGFloat {
        let size = picture?.size
            ?? CGSize(width: CGFloat(project.width), height: CGFloat(project.height))
        guard size.width > 0, size.height > 0 else { return Self.height }
        return (Self.height * min(2.4, max(0.45, size.width / size.height))).rounded()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Color.white.opacity(0.08)
                .frame(width: width, height: Self.height)
                .overlay {
                    if let picture {
                        Image(uiImage: picture).resizable().scaledToFill()
                    } else {
                        HugeIcon("media").foregroundStyle(Palette.faint)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(alignment: .bottomLeading) {
                    if last {
                        HugeIcon("play", size: 14)
                            .foregroundStyle(.white)
                            .frame(width: 28, height: 28)
                            .background(.black.opacity(0.55), in: Circle())
                            .padding(6)
                    }
                }
            VStack(alignment: .leading, spacing: 2) {
                Text(project.name)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(.white)
                Text(editedLabel(
                    modifiedMs: project.modifiedMs,
                    nowMs: Int64(Date.now.timeIntervalSince1970 * 1000)))
                    .font(.caption)
                    .foregroundStyle(Palette.onGlow)
                    .minimumScaleFactor(0.8)
            }
            .lineLimit(1)
        }
        .frame(width: max(width, Self.textWidth), alignment: .leading)
        .contentShape(Rectangle())
        .task(id: project.modifiedMs) {
            picture = await ProjectPictures.picture(of: project.path)
        }
    }
}
