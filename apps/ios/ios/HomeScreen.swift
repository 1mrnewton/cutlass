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

/// The pages of the launch screen's tab bar.
enum HomeTab { case home, templates, tools, projects }

/// The launch screen: a tab bar with home, the templates, the tools
/// and the projects.
/// Home is the last projects in one row, then the phone's own photos and
/// videos. Tapping them in the order they play and pressing
/// Start editing makes a project of them.
struct HomeScreen: View {
    let picks: HomePicks
    /// Changes when an editor closes over this screen.
    let closed: Int
    /// Open a project, bringing the picked items onto its main row, with a
    /// tool from the Tools tab ready when one was tapped.
    let open: (ProjectSummary, [PickedMedia], QuickTool?) -> Void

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
    @State private var tab = HomeTab.home
    @State private var showsAbout = false
    @State private var showsSources = false
    @State private var showsRatios = false
    /// Files was chosen; its picker opens once the sheet has gone.
    @State private var wantsFiles = false
    /// Counts the choices of what to show; each takes the page to its top.
    @State private var toTop = 0
    @State private var importingFiles = false
    @State private var systemPicking = false
    @State private var systemPicked: [PhotosPickerItem] = []

    /// The glow shown last, so a new home screen does not flash.
    private static var lastGlow: UIImage?
    private static let glowHeight: CGFloat = 390
    private static let pageTop = "home.top"
    private static let rowStart = "home.blank"
    /// How many projects the row shows; the rest are on the page of all.
    private static let recents = 8

    var body: some View {
        ZStack {
            TabView(selection: $tab) {
                NavigationStack {
                    page
                        .modifier(FixedTitle(name: "Cutlass"))
                        .toolbar {
                            ToolbarItem(placement: .primaryAction) {
                                Button { showsAbout = true } label: { HugeIcon("settings") }
                                    .tint(.white)
                                    .accessibilityLabel("About")
                            }
                        }
                        // While clips are picked, the way on is Start editing.
                        .toolbar(picks.ids.isEmpty ? .automatic : .hidden, for: .tabBar)
                }
                .tint(nil as Color?)
                .tabItem { TabMark(name: "Home", icon: "home") }
                .tag(HomeTab.home)
                NavigationStack {
                    TemplatesScreen(
                        closed: closed, onOpen: { open($0, [], nil) }, toProjects: { tab = .projects })
                }
                .tint(nil as Color?)
                .tabItem { TabMark(name: "Templates", icon: "templates") }
                .tag(HomeTab.templates)
                NavigationStack { ToolsScreen(glow: glow, open: open) }
                    .tint(nil as Color?)
                    .tabItem { TabMark(name: "Tools", icon: "tools") }
                    .tag(HomeTab.tools)
                NavigationStack {
                    ProjectsScreen(
                        closed: closed, onOpen: { open($0, [], nil) }, onTemplate: { tab = .templates })
                }
                .tint(nil as Color?)
                .tabItem { TabMark(name: "Projects", icon: "folder") }
                .tag(HomeTab.projects)
            }
            // The chosen tab only: each page takes the tint off again.
            .tint(Palette.accent)
            .modifier(ShrinkingTabBar())
            .accessibilityHidden(previewing != nil)
            // Over the bar too, so the bar and the tiles stay where they are.
            // The two are measured on the screen: a named space does not
            // reach into the navigation.
            if let previewing { preview(previewing) }
        }
        // On the whole screen: a hidden tab hears of neither, and Tools has the
        // glow too.
        .onChange(of: closed) { reload() }
        .task(id: projects.first.map { "\($0.path)\($0.modifiedMs)" }) {
            let made: UIImage? = if let last = projects.first {
                await ProjectPictures.glow(of: last.path)
            } else { nil }
            guard !Task.isCancelled else { return }
            glow = made
            Self.lastGlow = made
        }
    }

    private var page: some View {
        home
        // Also when this tab comes back.
        .onAppear(perform: reload)
        .sheet(isPresented: $showsAbout) { AboutSheet() }
        .sheet(isPresented: $showsSources) {
            if wantsFiles {
                wantsFiles = false
                importingFiles = true
            }
        } content: { sourceSheet }
        .newProjectRatio(isPresented: $showsRatios) { start(with: [], ratio: $0) }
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
                    LazyVGrid(
                        columns: Array(repeating: GridItem(.flexible(), spacing: 2), count: 3),
                        spacing: 2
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
            .softTitleEdge()
            .reopensTabBar()
            .onGeometryChange(for: CGRect.self) { proxy in
                proxy.frame(in: .global)
            } action: { frames.grid = $0 }
            .onChange(of: toTop) { scroller.scrollTo(Self.pageTop, anchor: .top) }
            .onChange(of: scrollTarget) { _, target in
                guard let target else { return }
                scroller.scrollTo(target, anchor: .center)
                scrollTarget = nil
            }
        }
        .background { HomeGlow(picture: glow, height: Self.glowHeight, scroll: scroll) }
        .background(Palette.ink)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !picks.ids.isEmpty { tray }
        }
        .animation(.easeOut(duration: 0.2), value: picks.ids.isEmpty)
    }

    // MARK: The projects

    private var top: some View {
        VStack(alignment: .leading, spacing: 0) {
            projectRow
            if let failure {
                Text(failure)
                    .font(.footnote)
                    .foregroundStyle(.red)
                    .padding(.top, 10)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 10)
        .padding(.bottom, 14)
    }

    /// Blank first, where it can always be reached, then the last projects
    /// edited, newest next to it, and the way to all of them at the end. The
    /// row runs to the screen's edges.
    private var projectRow: some View {
        ScrollViewReader { scroller in
            ScrollView(.horizontal) {
                LazyHStack(alignment: .top, spacing: 10) {
                    blank.id(Self.rowStart)
                    ForEach(projects.prefix(Self.recents), id: \.path) { project in
                        Button { open(project, [], nil) } label: {
                            HomeCard(project: project, last: project.path == projects.first?.path)
                        }
                        .buttonStyle(.plain)
                        .accessibilityHint("Continues this project")
                    }
                    // Also with few projects: that page renames and deletes.
                    if !projects.isEmpty { seeAll }
                }
                .fixedSize(horizontal: false, vertical: true)
            }
            // A margin, not padding: scrolling to the first card keeps it.
            .contentMargins(.horizontal, 16, for: .scrollContent)
            .scrollIndicators(.hidden)
            // A project just edited moves to the front: show it there.
            .onChange(of: projects.first?.path) { scroller.scrollTo(Self.rowStart) }
        }
        .padding(.horizontal, -16)
    }

    private var seeAll: some View {
        Button { tab = .projects } label: {
            RoundedRectangle(cornerRadius: 10)
                .fill(.white.opacity(0.1))
                .frame(width: 84, height: HomeCard.height)
                .overlay {
                    VStack(spacing: 6) {
                        HugeIcon("chevron", size: 24)
                        Text("See all").font(.footnote.weight(.semibold))
                    }
                    .foregroundStyle(.white)
                }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("See all \(projects.count) projects")
    }

    private var blank: some View {
        Button { showsRatios = true } label: {
            RoundedRectangle(cornerRadius: 10)
                .fill(.white.opacity(0.1))
                .frame(width: 84, height: HomeCard.height)
                .overlay { HugeIcon("plus", size: 24).foregroundStyle(.white) }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("New project")
        .accessibilityHint("Asks for its aspect ratio")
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
                    proxy.frame(in: .global)
                } action: { frames.frames[id] = $0 }
                // Scrolled away, not covered by another tab: the place is not
                // told again when this tab comes back.
                .onDisappear { if tab == .home { frames.frames[id] = nil } }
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
            Button { picks.clear() } label: {
                HugeIcon("close", size: 20)
                    .foregroundStyle(Palette.onGlow)
                    .frame(width: 32, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Clear the picked clips")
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
                .minimumScaleFactor(0.8)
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

    /// Make a project, open it and bring `items` onto its main row. An
    /// original canvas takes the shape of the first of them.
    private func start(with items: [PickedMedia], ratio: String = "original") {
        do {
            let path = try createProjectIn(root: Places.root, ratio: ratio)
            failure = nil
            guard let made = listProjects(root: Places.root).first(where: { $0.path == path }) else {
                return reload()
            }
            if !items.isEmpty { picks.clear() }
            open(made, items, nil)
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }

    private func preview(_ first: PHAsset) -> some View {
        MediaPreview(
            items: library.items, first: first,
            tile: { frames.frames[$0] }, space: .global,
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

/// A tab's icon with no words under it; VoiceOver still reads the name.
private struct TabMark: View {
    let name: String
    let icon: String

    var body: some View {
        Image(HugeIcon.asset(icon)).accessibilityLabel(name)
    }
}

/// Scrolling down shrinks the tab bar to the open tab's button, so more of
/// the page shows; a short scroll up (`reopensTabBar`) or a tap on it brings
/// the bar back. Before iOS 26 the bar stays whole.
private struct ShrinkingTabBar: ViewModifier {
    func body(content: Content) -> some View {
        if #available(iOS 26, *) {
            content.tabBarMinimizeBehavior(.onScrollDown)
        } else {
            content
        }
    }
}

/// Opens the shrunk tab bar when a finger scrolls the page up a little. The
/// system says it does so itself, but on iOS 27 it waits for the page's top.
/// Only a finger counts, since the bounce at the page's end moves up alone.
private struct TabBarReopening: ViewModifier {
    @State private var touch = Touch()

    private final class Touch {
        /// The lowest point of the page this touch got to; nil with no finger.
        var lowest: CGFloat?
        var y: CGFloat = 0
    }
    /// How far up counts while the finger is still down, past its wobble.
    private static let drag: CGFloat = 24
    /// And as it lifts, when a short flick has said which way it goes.
    private static let flick: CGFloat = 6

    func body(content: Content) -> some View {
        if #available(iOS 26, *) {
            content
                .onScrollGeometryChange(for: CGFloat.self) { $0.contentOffset.y } action: { _, y in
                    touch.y = y
                    guard let lowest = touch.lowest else { return }
                    touch.lowest = max(lowest, y)
                    reopen(past: Self.drag)
                }
                .onScrollPhaseChange { _, phase in
                    if phase == .interacting {
                        touch.lowest = touch.y
                    } else {
                        reopen(past: Self.flick)
                        touch.lowest = nil
                    }
                }
                .onDisappear { touch.lowest = nil }
        } else {
            content
        }
    }

    private func reopen(past distance: CGFloat) {
        guard let lowest = touch.lowest, touch.y < lowest - distance else { return }
        // Once for each turn upward.
        touch.lowest = nil
        ShrunkTabBar.open()
    }
}

/// The system has no call to open a shrunk tab bar, and turning the shrinking
/// off swaps the bars in one frame. Pressing its one button, as a finger
/// would, plays the system's own morph.
@MainActor
private enum ShrunkTabBar {
    static func open() {
        let windows = UIApplication.shared.connectedScenes
            .compactMap { ($0 as? UIWindowScene)?.keyWindow }
        for window in windows {
            guard let bar = tabBar(in: window.rootViewController) else { continue }
            // Whole, it shows a button for each tab, and pressing the open
            // tab's would scroll the page to its top.
            let shown = buttons(in: bar)
            if shown.count == 1, (bar.items?.count ?? 0) > 1 {
                shown[0].sendActions(for: .touchUpInside)
            }
        }
    }

    private static func tabBar(in controller: UIViewController?) -> UITabBar? {
        guard let controller else { return nil }
        if let tabs = controller as? UITabBarController { return tabs.tabBar }
        return controller.children.lazy.compactMap { tabBar(in: $0) }.first
    }

    private static func buttons(in view: UIView) -> [UIControl] {
        guard !view.isHidden else { return [] }
        if let button = view as? UIControl { return [button] }
        return view.subviews.flatMap { buttons(in: $0) }
    }
}

extension View {
    /// Brings the tab bar back when this page scrolls up a little.
    func reopensTabBar() -> some View { modifier(TabBarReopening()) }

    /// Content blurs away under the title bar instead of meeting a line, which
    /// is what iOS 27 picks by itself.
    @ViewBuilder func softTitleEdge() -> some View {
        if #available(iOS 26, *) {
            scrollEdgeEffectStyle(.soft, for: .top)
        } else {
            self
        }
    }
}

/// A page's name, large at the bar's leading edge, where it stays while the
/// page scrolls. The system's own large title shrinks to the middle. Before
/// iOS 26 a bar item cannot go without a button's look, so that one stays.
struct FixedTitle: ViewModifier {
    let name: String

    func body(content: Content) -> some View {
        if #available(iOS 26, *) {
            content
                // Still the page's name for the system, only not drawn.
                .navigationTitle(name)
                .navigationBarTitleDisplayMode(.inline)
                .toolbar(removing: .title)
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Text(name)
                            .font(.largeTitle.bold())
                            .foregroundStyle(.white)
                            // The bar has one height at every text size.
                            .dynamicTypeSize(.large)
                            .fixedSize()
                            .accessibilityAddTraits(.isHeader)
                    }
                    .sharedBackgroundVisibility(.hidden)
                }
        } else {
            content
                .navigationTitle(name)
                .toolbarTitleDisplayMode(.inlineLarge)
        }
    }
}

/// A project in the home row: its picture in the project's own shape, with
/// its name written over the bottom. The last one has a play mark.
struct HomeCard: View {
    let project: ProjectSummary
    let last: Bool
    @State private var picture: UIImage?

    static let height: CGFloat = 124

    /// The picture's width at the row's height. The picture decides once it
    /// is here; until then the canvas does, so the card keeps its size. A
    /// very long or very narrow one is cropped to a shape that can be seen.
    private var width: CGFloat {
        let size = picture?.size
            ?? CGSize(width: CGFloat(project.width), height: CGFloat(project.height))
        guard size.width > 0, size.height > 0 else { return Self.height }
        return (Self.height * min(2.4, max(0.45, size.width / size.height))).rounded()
    }

    private var edited: String {
        editedLabel(
            modifiedMs: project.modifiedMs,
            nowMs: Int64(Date.now.timeIntervalSince1970 * 1000))
    }

    var body: some View {
        Color.white.opacity(0.08)
            .frame(width: width, height: Self.height)
            .overlay {
                if let picture {
                    Image(uiImage: picture).resizable().scaledToFill()
                } else {
                    HugeIcon("media").foregroundStyle(Palette.faint)
                }
            }
            .overlay(alignment: .bottom) {
                LinearGradient(
                    colors: [.clear, .black.opacity(0.75)], startPoint: .top, endPoint: .bottom)
                    .frame(height: 52)
            }
            .overlay(alignment: .bottomLeading) { CardTitle(text: project.name) }
            .overlay(alignment: .topLeading) {
                if last {
                    HugeIcon("play", size: 14)
                        .foregroundStyle(.white)
                        .frame(width: 28, height: 28)
                        .background(.black.opacity(0.55), in: Circle())
                        .padding(6)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .contentShape(Rectangle())
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(project.name), \(edited)")
            .task(id: project.modifiedMs) {
                picture = await ProjectPictures.picture(of: project.path)
            }
    }
}

/// The name on a card of the home row: one line, its end cut when long.
private struct CardTitle: View {
    let text: String

    var body: some View {
        Text(text)
            .font(.footnote.weight(.semibold))
            .foregroundStyle(.white)
            .lineLimit(1)
            .truncationMode(.tail)
            .padding(.horizontal, 8)
            .padding(.bottom, 7)
    }
}
