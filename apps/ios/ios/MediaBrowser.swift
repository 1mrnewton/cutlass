import Photos
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// Cutlass's own media browser: the phone library in tabs, picked in order.
///
/// Each tap numbers the item, and that number is its place on the
/// timeline. The picks are kept in Rust (`LibraryPick`), so Android numbers
/// them the same way. When the library is closed to Cutlass, the screen
/// that opened the browser uses the system picker instead.
struct MediaBrowser: View {
    /// The most items the screen takes, 0 for any number, and of what kind.
    let most: UInt32
    let kinds: MediaLibrary.Kinds
    /// The library ids of the items the project's clips play now.
    let inProject: () -> Set<String>
    /// Whether the screen takes a part of a video, trimmed in the previewer.
    let trims: Bool
    /// A template's places, filled by the taps instead of a numbered list.
    let places: TemplatePlaces?
    /// How long a video must be, in microseconds; a shorter one is greyed.
    let leastUs: Int64
    /// The picked items, in pick order. Empty for a template, whose places
    /// hold them.
    let add: ([PickedMedia]) -> Void
    /// Close without picking.
    let close: () -> Void
    /// Access was refused: close, and pick with the system picker instead.
    let useSystemPicker: () -> Void

    @State private var library: MediaLibrary
    @State private var pick: LibraryPick
    /// The picks, mirrored so SwiftUI redraws the numbers when they change.
    @State private var picks: [String] = []
    @State private var notice: String?
    /// The notice is about linked places, whose fill can be taken back.
    @State private var undoes = false
    /// Asking whether linked places take the new clip too.
    @State private var askingLinked = false
    /// The trimmed parts, mirrored from `pick` for the tiles.
    @State private var parts: [String: ClipPart] = [:]
    @State private var frames = TileFrames()
    /// The item the previewer opened on.
    @State private var previewing: PHAsset?
    /// The item the previewer shows now; its tile is hidden meanwhile.
    @State private var showing: String?
    /// A tile to scroll the grid to, so the previewer can close onto it.
    @State private var scrollTarget: String?
    /// The Files picker is open.
    @State private var importingFiles = false
    /// The list of albums is open.
    @State private var showsSources = false

    init(
        most: UInt32 = 0, kinds: MediaLibrary.Kinds = .all,
        inProject: @escaping () -> Set<String> = { [] }, trims: Bool = false,
        places: TemplatePlaces? = nil, leastUs: Int64 = 0,
        add: @escaping ([PickedMedia]) -> Void, close: @escaping () -> Void,
        useSystemPicker: @escaping () -> Void
    ) {
        self.most = most
        self.kinds = kinds
        self.inProject = inProject
        self.trims = trims
        self.places = places
        self.leastUs = leastUs
        self.add = add
        self.close = close
        self.useSystemPicker = useSystemPicker
        _library = State(initialValue: MediaLibrary(kinds: kinds))
        _pick = State(initialValue: LibraryPick(most: most))
    }

    var body: some View {
        ZStack {
            browser
            if let previewing {
                MediaPreview(
                    items: library.items, first: previewing,
                    tile: { frames.frames[$0] },
                    number: { picks.isEmpty ? nil : pick.number(id: $0) },
                    used: { inProject().contains($0) },
                    trims: trims, part: { parts[$0] },
                    toggle: { tap($0) },
                    setPart: { asset, start, end in keep(asset.localIdentifier, start, end, asset) },
                    moved: { asset in
                        let id = asset.localIdentifier
                        showing = id
                        if !frames.shows(id) { scrollTarget = id }
                    },
                    close: {
                        self.previewing = nil
                        showing = nil
                    })
                .id(previewing.localIdentifier)
            }
        }
        .overlay(alignment: .bottom) {
            if let notice {
                HStack(spacing: 14) {
                    Text(notice).foregroundStyle(Palette.text)
                    if undoes, let places {
                        Button("Undo") {
                            places.undo()
                            self.notice = nil
                        }
                        .fontWeight(.semibold)
                        .foregroundStyle(Palette.accent)
                    }
                }
                .font(.footnote)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Palette.bar, in: Capsule())
                .padding(.bottom, noticeBottom)
                .transition(.opacity)
            }
        }
        .alert("Change the linked clips too?", isPresented: $askingLinked) {
            Button("Change all") { places?.replaceLinked() }
            Button("Only this one", role: .cancel) {}
        } message: {
            Text("The clips with the same color dot use another photo or video.")
        }
        .animation(.easeOut(duration: 0.2), value: notice)
        .sheet(isPresented: $showsSources) {
            LibrarySourceSheet(
                title: "Show from", library: library, kinds: Array(kinds.tabs.prefix(1))
            ) { tab, album in
                library.tab = tab
                library.album = album
                showsSources = false
            }
        }
        .fileImporter(
            isPresented: $importingFiles, allowedContentTypes: fileTypes,
            allowsMultipleSelection: most != 1
        ) { result in
            switch result {
            case let .success(urls): addFiles(urls)
            case let .failure(error): say(error.localizedDescription)
            }
        }
        .preferredColorScheme(.dark)
    }

    /// How far up a notice sits, clear of the bar under the grid.
    private var noticeBottom: CGFloat {
        if previewing != nil { return 24 }
        if places != nil { return PlacesBar.height + 10 }
        return picks.isEmpty ? 24 : 84
    }

    /// The kinds of file Files offers: the same kinds the library tabs show.
    private var fileTypes: [UTType] {
        switch kinds {
        case .all: [.movie, .image]
        case .videos: [.movie]
        case .photos: [.image]
        }
    }

    /// Add the files picked in Files after the library picks, keeping the
    /// newest when the screen takes only so many.
    private func addFiles(_ urls: [URL]) {
        guard !urls.isEmpty else { return }
        if let places {
            for url in urls {
                let file = PickedMedia.file(url)
                answer(places.tap(file, id: url.absoluteString, video: file.isVideo))
            }
            return
        }
        var items = library.assets(picks).map { PickedMedia.library($0, parts[$0.localIdentifier]) }
        items += urls.map(PickedMedia.file)
        if most > 0 { items = Array(items.suffix(Int(most))) }
        add(items)
    }

    private var browser: some View {
        NavigationStack {
            VStack(spacing: 0) {
                switch library.access {
                case .notAsked: askFirst
                case .none: Color.clear.onAppear(perform: useSystemPicker)
                case .all, .some:
                    grid
                    if let places {
                        PlacesBar(places: places, thumbnails: library.thumbnails) { add([]) }
                    } else if !picks.isEmpty {
                        addBar
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(white: 0.06))
            .animation(.easeOut(duration: 0.15), value: picks.isEmpty)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { header }
        }
    }

    /// Close, what the grid shows, and Files, in the system's bar, which
    /// draws the glass and the blur the grid scrolls into.
    @ToolbarContentBuilder private var header: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Button(action: close) { HugeIcon("close") }
                .tint(.white)
                .accessibilityLabel("Close")
        }
        ToolbarItem(placement: .principal) {
            if library.access == .all || library.access == .some { tabs }
        }
        ToolbarItem(placement: .topBarTrailing) {
            Button { importingFiles = true } label: { HugeIcon("folder") }
                .tint(.white)
                .accessibilityLabel("Files")
                .accessibilityHint("Pick from the Files app")
        }
    }

    /// The first kind also stands for the albums: its name is the open
    /// album's, and a tap while it shows opens the list of them.
    private var tabs: some View {
        HStack(spacing: 20) {
            ForEach(kinds.tabs) { tab in
                let first = tab == kinds.tabs.first
                let on = library.tab == tab || (first && library.tab == .albums)
                Button {
                    if first && on { showsSources = true } else { library.tab = tab }
                } label: {
                    HStack(spacing: 4) {
                        AtMost(width: kinds.tabs.count > 1 ? 84 : 200) {
                            Text(first ? library.album?.title ?? tab.rawValue : tab.rawValue)
                                .font(.subheadline.weight(on ? .semibold : .regular))
                                .lineLimit(1)
                        }
                        if first {
                            HugeIcon("chevron", size: 14)
                                .rotationEffect(.degrees(90))
                        }
                    }
                    .foregroundStyle(on ? Palette.text : Palette.onGlow)
                    .frame(height: 44)
                    .overlay(alignment: .bottom) {
                        Capsule()
                            .fill(on ? Palette.text : .clear)
                            .frame(width: 18, height: 2.5)
                            .padding(.bottom, 4)
                    }
                    .contentShape(Rectangle())
                }
                .accessibilityAddTraits(on ? .isSelected : [])
                .accessibilityHint(first && on ? "Shows your albums" : "")
            }
        }
        // The bar has one height at every text size.
        .dynamicTypeSize(.large)
    }

    /// Limited access: say so, and offer to change the chosen items.
    private var someBanner: some View {
        HStack(spacing: 10) {
            Text("Cutlass sees only the items you chose.")
                .font(.footnote)
                .foregroundStyle(Palette.muted)
            Spacer()
            Button("Manage") { library.manage() }
                .font(.footnote.weight(.semibold))
                .foregroundStyle(Palette.accent)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Palette.panel)
    }

    /// Before iOS asks, one line on what the access is for.
    private var askFirst: some View {
        VStack(spacing: 14) {
            Spacer()
            HugeIcon("media", size: 40)
                .foregroundStyle(Palette.text)
            Text("Your photos and videos")
                .font(.title3.weight(.semibold))
                .foregroundStyle(Palette.text)
            Text("Cutlass shows your library here so you can pick clips in the order they play. You can allow all of it or only some items.")
                .font(.subheadline)
                .foregroundStyle(Palette.muted)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 32)
            Button {
                Task { await library.ask() }
            } label: {
                Text("Continue")
                    .font(.headline)
                    .foregroundStyle(Palette.buttonInk)
                    .frame(maxWidth: 260)
                    .padding(.vertical, 12)
                    .background(Palette.button, in: Capsule())
            }
            .padding(.top, 8)
            Button("Use the system picker", action: useSystemPicker)
                .font(.subheadline)
                .foregroundStyle(Palette.muted)
            Spacer()
            Spacer()
        }
    }

    private var grid: some View {
        let items = library.items
        let used = inProject()
        return Group {
            if items.count == 0 {
                empty
            } else {
                ScrollViewReader { scroller in
                ScrollView {
                    if library.access == .some { someBanner }
                    LazyVGrid(
                        columns: Array(repeating: GridItem(.flexible(), spacing: 2), count: 4),
                        spacing: 2
                    ) {
                        ForEach(0..<items.count, id: \.self) { index in
                            let asset = items.object(at: index)
                            let id = asset.localIdentifier
                            LibraryTile(
                                asset: asset, number: picks.isEmpty ? nil : pick.number(id: id),
                                used: used.contains(id), part: parts[id],
                                showsCircle: most != 1 && places == nil,
                                places: places, leastUs: leastUs, thumbnails: library.thumbnails,
                                tap: { tap(id) },
                                preview: {
                                    previewing = asset
                                    showing = id
                                }
                            )
                            .opacity(showing == id ? 0 : 1)
                            .onGeometryChange(for: CGRect.self) { proxy in
                                proxy.frame(in: .global)
                            } action: { frame in
                                frames.frames[id] = frame
                            }
                            .onDisappear { frames.frames[id] = nil }
                            .id(id)
                        }
                    }
                    .padding(.bottom, picks.isEmpty ? 0 : 8)
                }
                .onGeometryChange(for: CGRect.self) { proxy in
                    proxy.frame(in: .global)
                } action: { frame in
                    frames.grid = frame
                }
                .softTitleEdge()
                // Another kind or album starts at its newest item.
                .id(library.album?.id ?? library.tab.rawValue)
                .onChange(of: scrollTarget) { _, target in
                    guard let target else { return }
                    // Only as far as it takes: centering a tile near the top
                    // leaves a gap under the bar on iOS 27.
                    scroller.scrollTo(target)
                    scrollTarget = nil
                }
                }
            }
        }
        .frame(maxHeight: .infinity)
    }

    private var empty: some View {
        VStack(spacing: 12) {
            Text(emptyText)
                .font(.subheadline)
                .foregroundStyle(Palette.muted)
            if library.access == .some {
                Button("Choose items") { library.manage() }
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(Palette.accent)
            }
        }
    }

    private var emptyText: String {
        switch library.tab {
        case .recents: "No photos or videos"
        case .videos: "No videos"
        case .photos: "No photos"
        case .albums: "Nothing in this album"
        }
    }

    private var addBar: some View {
        HStack {
            Text(picks.count == 1 ? "1 selected" : "\(picks.count) selected")
                .font(.subheadline)
                .foregroundStyle(Palette.muted)
            Spacer()
            Button {
                add(library.assets(picks).map { .library($0, parts[$0.localIdentifier]) })
            } label: {
                Text(most == 1 ? "Add" : "Add (\(picks.count))")
                    .font(.headline)
                    .foregroundStyle(Palette.buttonInk)
                    .padding(.horizontal, 22)
                    .padding(.vertical, 10)
                    .background(Palette.button, in: Capsule())
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Palette.panel)
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }

    private func tap(_ id: String) {
        if let places {
            guard let asset = library.assets([id]).first else { return }
            previewing = nil
            showing = nil
            answer(places.tap(asset))
            return
        }
        if leastUs > 0, let asset = library.assets([id]).first, asset.isShorter(than: leastUs) {
            say("This clip needs a video of at least \(placeLength(lengthUs: leastUs))")
            return
        }
        if pick.tap(id: id) == .full {
            say("You can add up to \(most) items")
        }
        picks = pick.ids()
    }

    /// Keep `start..end` of the video `id` and pick it, as trimming says
    /// "this one". Returns the part kept.
    private func keep(_ id: String, _ start: Int64, _ end: Int64, _ asset: PHAsset) -> ClipPart {
        let length = Int64(asset.duration * 1_000_000)
        let kept = pick.setPart(id: id, startUs: start, endUs: end, lengthUs: length)
        parts[id] = pick.part(id: id)
        if pick.number(id: id) == nil { tap(id) }
        return kept
    }

    /// Say what a tap did to a template's places, when it was more than
    /// filling the chosen one.
    private func answer(_ tap: PlaceTap) {
        switch tap {
        case let .filled(places):
            if places > 1 { say("Filled \(places) linked clips", undoes: true) } else { notice = nil }
        case .askLinked:
            notice = nil
            askingLinked = true
        case .full: say("All clips are picked. Tap one to change it.")
        case let .refused(reason): say(reason)
        }
    }

    private func say(_ text: String, undoes: Bool = false) {
        notice = text
        Spoken.say(text)
        self.undoes = undoes
        Task {
            try? await Task.sleep(for: .seconds(undoes ? 4 : 2))
            if notice == text { notice = nil }
        }
    }
}

/// Its content's own width up to a limit. The bar gives its middle all the
/// width it asks for, so a long album name would run under the buttons.
private struct AtMost: Layout {
    let width: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let content = subviews.first else { return .zero }
        let own = content.sizeThatFits(.unspecified)
        return own.width <= width ? own : content.sizeThatFits(.init(width: width, height: nil))
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
    ) {
        subviews.first?.place(at: bounds.origin, proposal: .init(bounds.size))
    }
}

/// Which items a screen shows: a kind, the Files app, or an album. The
/// system's own sheet, bar and list, so it looks and closes like every other
/// sheet on the phone; it floats at half height and stays there.
struct LibrarySourceSheet: View {
    let title: String
    let library: MediaLibrary
    let kinds: [MediaLibrary.Tab]
    /// Open the Files app; nil where the screen has its own button for it.
    var files: (() -> Void)?
    let choose: (MediaLibrary.Tab, MediaLibrary.Album?) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(kinds) { kindRow($0) }
                    if let files {
                        Button(action: files) { label("Files", icon: "folder", chosen: false) }
                    }
                }
                if !library.albums.isEmpty {
                    Section("Albums") {
                        ForEach(library.albums) { albumRow($0) }
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if #available(iOS 26, *) {
                        Button(role: .close) { dismiss() }
                    } else {
                        Button("Close") { dismiss() }
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
        .onAppear { library.readAlbums() }
        .presentationDetents([.medium])
        .presentationDragIndicator(.visible)
    }

    private func kindRow(_ tab: MediaLibrary.Tab) -> some View {
        let chosen = library.album == nil && library.tab == tab
        let icon = switch tab {
        case .recents: "clock"
        case .videos: "video"
        case .photos: "photo"
        case .albums: "rectangle.stack"
        }
        return Button { choose(tab, nil) } label: {
            label(tab.rawValue, icon: icon, chosen: chosen)
        }
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    private func albumRow(_ album: MediaLibrary.Album) -> some View {
        let chosen = library.album?.id == album.id
        return Button { choose(.albums, album) } label: {
            AlbumRow(album: album, thumbnails: library.thumbnails) {
                if chosen { chosenMark }
            }
        }
        .accessibilityLabel("\(album.title), \(album.count) items")
        .accessibilityAddTraits(chosen ? .isSelected : [])
    }

    private func label(_ title: String, icon: String, chosen: Bool) -> some View {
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
}

/// An album's newest picture, name and count, and what follows them.
struct AlbumRow<Trailing: View>: View {
    let album: MediaLibrary.Album
    let thumbnails: PHCachingImageManager
    @ViewBuilder let trailing: Trailing

    var body: some View {
        HStack(spacing: 12) {
            AssetThumbnail(asset: album.cover, side: 64, thumbnails: thumbnails)
                .frame(width: 64, height: 64)
                .clipShape(RoundedRectangle(cornerRadius: 6))
            VStack(alignment: .leading, spacing: 3) {
                Text(album.title)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Palette.text)
                    .lineLimit(1)
                Text("\(album.count)")
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(Palette.onGlow)
            }
            Spacer()
            trailing
        }
        .contentShape(Rectangle())
    }
}

/// One library item: its picture, its length when it is a video, and its
/// pick number.
struct LibraryTile: View {
    let asset: PHAsset
    let number: UInt32?
    /// A clip in the project plays this item already.
    let used: Bool
    /// The trimmed part of a video, when it has one.
    let part: ClipPart?
    let showsCircle: Bool
    /// A template's places, read by the tile itself: the grid does not make
    /// its tiles again when only these change.
    var places: TemplatePlaces?
    /// How long a video must be to fit.
    var leastUs: Int64 = 0
    /// The tile's width in points, for how sharp a picture to ask for.
    var side: CGFloat = 110
    let thumbnails: PHCachingImageManager
    let tap: () -> Void
    /// Open the item in the previewer.
    let preview: () -> Void

    /// In how many places of a template the item is.
    private var count: Int { places?.count(asset.localIdentifier) ?? 0 }
    /// Whether the template's chosen place takes the item.
    private var fits: Bool { places?.takes(asset) ?? !asset.isShorter(than: leastUs) }

    var body: some View {
        Palette.lane
                .aspectRatio(1, contentMode: .fit)
                .overlay { AssetThumbnail(asset: asset, side: side, thumbnails: thumbnails) }
                .clipped()
                .overlay {
                    if !fits {
                        Color.black.opacity(0.65)
                    } else if number != nil || count > 0 {
                        Color.black.opacity(0.35)
                    }
                }
                .overlay(alignment: .bottomTrailing) {
                    if asset.mediaType == .video {
                        HStack(spacing: 3) {
                            if part != nil { HugeIcon("scissors", size: 10) }
                            Text(mediaLength(lengthUs: shownLength))
                                .font(.caption2.weight(.semibold).monospacedDigit())
                        }
                        .foregroundStyle(part != nil ? Palette.accent : .white)
                        .shadow(color: .black.opacity(0.6), radius: 2)
                        .padding(5)
                    }
                }
                .overlay(alignment: .topLeading) {
                    Button(action: preview) {
                        HugeIcon("fullScreen", size: 12)
                            .foregroundStyle(.white)
                            .frame(width: 22, height: 22)
                            .background(.black.opacity(0.45), in: Circle())
                            .padding(5)
                            .frame(width: 40, height: 40, alignment: .topLeading)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Preview")
                }
                .overlay(alignment: .topTrailing) { badge.padding(5) }
                .overlay(alignment: .bottomLeading) {
                    if used {
                        Text("Added")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(.black.opacity(0.6), in: Capsule())
                            .padding(5)
                    }
                }
                .overlay {
                    if number != nil || count > 0 {
                        Rectangle().strokeBorder(Palette.accent, lineWidth: 2)
                            .allowsHitTesting(false)
                    }
                }
                .contentShape(Rectangle())
                .onTapGesture(perform: tap)
                .accessibilityElement(children: .ignore)
                .accessibilityAddTraits(.isButton)
                .accessibilityAction(named: "Preview", preview)
                .accessibilityLabel(label)
        .accessibilityValue(picked)
        .accessibilityAddTraits(number != nil || count > 0 ? .isSelected : [])
    }

    @ViewBuilder
    private var badge: some View {
        if let number {
            Text("\(number)")
                .font(.caption.weight(.bold).monospacedDigit())
                .foregroundStyle(Palette.accentInk)
                .frame(width: 22, height: 22)
                .background(Palette.accent, in: Circle())
        } else if count > 0 {
            Text("×\(count)")
                .font(.caption.weight(.bold).monospacedDigit())
                .foregroundStyle(Palette.accentInk)
                .padding(.horizontal, 6)
                .frame(minWidth: 22, minHeight: 22)
                .background(Palette.accent, in: Capsule())
        } else if showsCircle {
            Circle()
                .strokeBorder(.white.opacity(0.9), lineWidth: 1.5)
                .background(Circle().fill(.black.opacity(0.2)))
                .frame(width: 22, height: 22)
        }
    }

    /// The video's length, or its kept part's when trimmed.
    private var shownLength: Int64 {
        part.map { $0.endUs - $0.startUs } ?? Int64(asset.duration * 1_000_000)
    }

    private var picked: String {
        if let number { return "Picked, number \(number)" }
        if count > 0 { return count == 1 ? "In 1 clip" : "In \(count) clips" }
        return fits ? "" : "Does not fit this clip"
    }

    private var label: String {
        let kind = asset.mediaType == .video
            ? "Video, \(mediaLength(lengthUs: shownLength))"
            : "Photo"
        return used ? kind + ", in this project" : kind
    }
}

/// A library item's picture, filled to its frame; `side` is the frame's
/// width in points. Nothing is drawn for no item.
struct AssetThumbnail: View {
    let asset: PHAsset?
    let side: CGFloat
    let thumbnails: PHCachingImageManager

    @Environment(\.displayScale) private var scale
    @State private var image: UIImage?
    @State private var request: PHImageRequestID?

    var body: some View {
        Palette.lane
            .overlay {
                if let image {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFill()
                }
            }
            .clipped()
            .onAppear(perform: load)
            .onDisappear(perform: cancel)
    }

    private func load() {
        guard request == nil, let asset else { return }
        let options = PHImageRequestOptions()
        options.deliveryMode = .opportunistic
        options.resizeMode = .fast
        options.isNetworkAccessAllowed = true
        let pixels = side * scale
        // Photos calls back on the main thread, first with a quick picture
        // and then the sharp one.
        request = thumbnails.requestImage(
            for: asset, targetSize: CGSize(width: pixels, height: pixels),
            contentMode: .aspectFill, options: options
        ) { picture, _ in
            if let picture { image = picture }
        }
    }

    private func cancel() {
        if let request { thumbnails.cancelImageRequest(request) }
        request = nil
    }
}

/// One item the user picked, from Cutlass's browser or, when the library
/// is closed to Cutlass, from the system picker.
enum PickedMedia {
    /// A library item, and the part of a video trimmed in the previewer.
    case library(PHAsset, ClipPart?)
    case system(PhotosPickerItem)
    /// A file picked in the Files app.
    case file(URL)

    /// The photo library's id for the item, when Cutlass may know it.
    var libraryId: String? {
        switch self {
        case let .library(asset, _): asset.localIdentifier
        case let .system(item): item.itemIdentifier
        case .file: nil
        }
    }

    /// Write the item to a temporary file of its own, for Rust to read.
    /// The caller removes the file's folder once Rust has it.
    func load() async throws -> URL {
        switch self {
        case let .library(asset, _): try await LibraryFile.load(asset)
        case let .system(item): try await PickedFile.load(item)
        case let .file(url): try await FilesFile.load(url)
        }
    }
}

extension View {
    /// Open Cutlass's media browser while `isPresented` is set, or the
    /// system picker when the library is closed to Cutlass. `picked` gets
    /// the items in the order they were picked; with `afterClosing`, once
    /// the browser is gone, for a screen that then opens a cover of its own.
    func mediaBrowser(
        isPresented: Binding<Bool>, most: UInt32 = 0, kinds: MediaLibrary.Kinds = .all,
        inProject: @escaping () -> Set<String> = { [] }, trims: Bool = false,
        leastUs: Int64 = 0, afterClosing: Bool = false,
        picked: @escaping ([PickedMedia]) -> Void
    ) -> some View {
        modifier(MediaBrowserPresenter(
            isPresented: isPresented, most: most, kinds: kinds, inProject: inProject,
            trims: trims, leastUs: leastUs, afterClosing: afterClosing, picked: picked))
    }
}

private extension PHAsset {
    /// A video shorter than `us`; a photo never is.
    func isShorter(than us: Int64) -> Bool {
        mediaType == .video && Int64(duration * 1_000_000) < us
    }
}

private struct MediaBrowserPresenter: ViewModifier {
    @Binding var isPresented: Bool
    let most: UInt32
    let kinds: MediaLibrary.Kinds
    let inProject: () -> Set<String>
    let trims: Bool
    let leastUs: Int64
    let afterClosing: Bool
    let picked: ([PickedMedia]) -> Void

    /// The items picked, kept until the browser is gone.
    @State private var waiting: [PickedMedia] = []
    @State private var browsing = false
    @State private var system = false
    /// The browser closed because access was refused: open the system
    /// picker once it is gone.
    @State private var systemAfterBrowser = false
    @State private var systemPicked: [PhotosPickerItem] = []

    func body(content: Content) -> some View {
        content
            .onChange(of: isPresented) { _, open in
                guard open else { return }
                isPresented = false
                if MediaLibrary.currentAccess() == .none {
                    system = true
                } else {
                    browsing = true
                }
            }
            .photosPicker(
                isPresented: $system, selection: $systemPicked,
                maxSelectionCount: most == 0 ? nil : Int(most), matching: filter,
                preferredItemEncoding: .current)
            .onChange(of: systemPicked) { _, items in
                guard !items.isEmpty else { return }
                systemPicked = []
                picked(items.map(PickedMedia.system))
            }
            .fullScreenCover(isPresented: $browsing, onDismiss: {
                if !waiting.isEmpty {
                    let items = waiting
                    waiting = []
                    picked(items)
                }
                if systemAfterBrowser {
                    systemAfterBrowser = false
                    system = true
                }
            }) {
                MediaBrowser(
                    most: most, kinds: kinds, inProject: inProject, trims: trims, leastUs: leastUs,
                    add: { items in
                        browsing = false
                        if afterClosing { waiting = items } else { picked(items) }
                    },
                    close: { browsing = false },
                    useSystemPicker: {
                        systemAfterBrowser = true
                        browsing = false
                    })
            }
    }

    private var filter: PHPickerFilter {
        switch kinds {
        case .all: .any(of: [.images, .videos])
        case .videos: .videos
        case .photos: .images
        }
    }
}
