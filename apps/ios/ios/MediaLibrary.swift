import ImageIO
import Photos
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// The phone's photo library as the media browser sees it: whether Cutlass
/// may read it, and the items of the open tab, newest first.
///
/// Limited access is a normal state here, not an error: the fetch then
/// returns only the items the user chose, and the browser offers Manage.
@Observable
final class MediaLibrary {
    enum Access {
        /// Never asked; the browser explains before iOS asks.
        case notAsked
        /// Every item.
        case all
        /// Only the items the user chose.
        case some
        /// Refused or restricted; the app falls back to the system picker.
        case none
    }

    /// Which items a tab lists.
    enum Tab: String, CaseIterable, Identifiable {
        case recents = "Recents"
        case videos = "Videos"
        case photos = "Photos"
        case albums = "Albums"

        var id: Self { self }
    }

    /// One album in the Albums tab, counted for what the screen takes.
    struct Album: Identifiable {
        let collection: PHAssetCollection
        let title: String
        let count: Int
        /// Its newest item, for its picture.
        let cover: PHAsset?

        var id: String { collection.localIdentifier }
    }

    /// What the screen that opened the browser takes.
    enum Kinds {
        case all, videos, photos

        /// The kinds to switch between; albums are chosen from a sheet.
        var tabs: [Tab] {
            switch self {
            case .all: [.recents, .videos, .photos]
            case .videos: [.videos]
            case .photos: [.photos]
            }
        }
    }

    private(set) var access: Access
    private(set) var items = PHFetchResult<PHAsset>()
    var tab: Tab {
        didSet {
            guard tab != oldValue else { return }
            album = nil
            fetch()
        }
    }
    /// The albums with anything the screen takes, Favorites first.
    private(set) var albums: [Album] = []
    /// The album open in the Albums tab; nil shows the list.
    var album: Album? {
        didSet { if album?.id != oldValue?.id { fetch() } }
    }
    private let kinds: Kinds

    let thumbnails = PHCachingImageManager()
    @ObservationIgnored private var watcher: ChangeWatcher?

    init(kinds: Kinds) {
        access = Self.access(PHPhotoLibrary.authorizationStatus(for: .readWrite))
        self.kinds = kinds
        tab = kinds.tabs[0]
        start()
    }

    deinit {
        if let watcher { PHPhotoLibrary.shared().unregisterChangeObserver(watcher) }
    }

    /// The library access iOS reports now, without asking.
    static func currentAccess() -> Access {
        access(PHPhotoLibrary.authorizationStatus(for: .readWrite))
    }

    /// Ask iOS for access, after the browser has said what it is for.
    func ask() async {
        let status = await PHPhotoLibrary.requestAuthorization(for: .readWrite)
        access = Self.access(status)
        start()
    }

    /// Let the user change which items a limited library shows.
    func manage() {
        guard let top = Self.topController() else { return }
        PHPhotoLibrary.shared().presentLimitedLibraryPicker(from: top)
    }

    /// The picked items, in the order of `ids`.
    func assets(_ ids: [String]) -> [PHAsset] {
        let found = PHAsset.fetchAssets(withLocalIdentifiers: ids, options: nil)
        var byId: [String: PHAsset] = [:]
        found.enumerateObjects { asset, _, _ in byId[asset.localIdentifier] = asset }
        return ids.compactMap { byId[$0] }
    }

    /// Read the albums for a list shown apart from the Albums tab.
    func readAlbums() {
        guard access == .all || access == .some else { return }
        albums = findAlbums()
    }

    private func start() {
        guard access == .all || access == .some else { return }
        if watcher == nil {
            let watcher = ChangeWatcher { [weak self] in
                guard let self else { return }
                access = Self.currentAccess()
                fetch()
            }
            PHPhotoLibrary.shared().register(watcher)
            self.watcher = watcher
        }
        fetch()
    }

    private func fetch() {
        switch tab {
        case .recents: items = PHAsset.fetchAssets(with: Self.newest(.all))
        case .videos: items = PHAsset.fetchAssets(with: Self.newest(.videos))
        case .photos: items = PHAsset.fetchAssets(with: Self.newest(.photos))
        case .albums:
            if let album {
                items = PHAsset.fetchAssets(in: album.collection, options: Self.newest(kinds))
            } else {
                items = PHFetchResult()
                albums = findAlbums()
            }
        }
    }

    /// Newest first, only what `kinds` takes.
    private static func newest(_ kinds: Kinds) -> PHFetchOptions {
        let options = PHFetchOptions()
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        let image = PHAssetMediaType.image.rawValue
        let video = PHAssetMediaType.video.rawValue
        options.predicate = switch kinds {
        case .all: NSPredicate(format: "mediaType == %d OR mediaType == %d", image, video)
        case .videos: NSPredicate(format: "mediaType == %d", video)
        case .photos: NSPredicate(format: "mediaType == %d", image)
        }
        return options
    }

    /// Favorites, then the user's own albums by name, each counted for
    /// what the screen takes; an album with nothing to offer is left out.
    private func findAlbums() -> [Album] {
        var collections: [PHAssetCollection] = []
        PHAssetCollection.fetchAssetCollections(with: .smartAlbum, subtype: .smartAlbumFavorites, options: nil)
            .enumerateObjects { collection, _, _ in collections.append(collection) }
        var own: [PHAssetCollection] = []
        PHAssetCollection.fetchAssetCollections(with: .album, subtype: .any, options: nil)
            .enumerateObjects { collection, _, _ in own.append(collection) }
        own.sort { ($0.localizedTitle ?? "").localizedStandardCompare($1.localizedTitle ?? "") == .orderedAscending }
        collections += own
        let options = Self.newest(kinds)
        return collections.compactMap { collection in
            let inside = PHAsset.fetchAssets(in: collection, options: options)
            guard inside.count > 0 else { return nil }
            return Album(
                collection: collection, title: collection.localizedTitle ?? "Album",
                count: inside.count, cover: inside.firstObject)
        }
    }

    private static func access(_ status: PHAuthorizationStatus) -> Access {
        switch status {
        case .notDetermined: .notAsked
        case .authorized: .all
        case .limited: .some
        default: .none
        }
    }

    /// The view controller on top, to present the limited-library picker
    /// from: SwiftUI has no call for it.
    private static func topController() -> UIViewController? {
        let scene = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .first { $0.activationState == .foregroundActive }
        var top = scene?.keyWindow?.rootViewController
        while let next = top?.presentedViewController { top = next }
        return top
    }
}

/// Hears library changes on Photos' own queue and hands them to the main
/// thread.
private final class ChangeWatcher: NSObject, PHPhotoLibraryChangeObserver {
    private let changed: @MainActor () -> Void

    init(_ changed: @escaping @MainActor () -> Void) {
        self.changed = changed
    }

    nonisolated func photoLibraryDidChange(_ changeInstance: PHChange) {
        Task { @MainActor [changed] in changed() }
    }
}

extension EditorModel {
    /// Where a library video goes in the project.
    enum Placement {
        /// At the end of the main row.
        case main
        /// Over the main row at the playhead.
        case overlay
    }

    /// Bring in a library video by writing it straight into the project,
    /// where Rust imports it without a copy, and place it. One the project
    /// already has is not written again.
    func placeLibraryVideo(_ asset: PHAsset, _ placement: Placement, part: ClipPart?) async throws {
        if try await placeAgain(asset, placement, part: part) { return }
        let resource = try LibraryFile.resource(of: asset)
        let id = asset.localIdentifier
        let name = resource.originalFilename
        let path = try await answer { try $0.libraryDestination(name: name) }
        try await LibraryFile.write(resource, to: URL(filePath: path))
        try placeWritten(path, libraryId: id, placement, part: part)
    }

    /// Import the library video written at `path`, inside the project, and
    /// place it. When the project was closed or given to an export while
    /// the video was written, the file goes and the reason is thrown: no
    /// clip would ever play it.
    func placeWritten(_ path: String, libraryId id: String, _ placement: Placement, part: ClipPart?) throws {
        guard takesEdits else {
            try? FileManager.default.removeItem(atPath: path)
            throw ImportFailure("The project is busy")
        }
        place(path, libraryId: id, placement, part: part)
    }

    /// Place a library item from the file the project has of it, when it
    /// has one and the item was not changed in the library since. Ask this
    /// before writing any library item: Rust keeps the item's date from here.
    func placeAgain(_ asset: PHAsset, _ placement: Placement, part: ClipPart?) async throws -> Bool {
        let id = asset.localIdentifier
        // The picked one may have been read before a change in Photos.
        let now = PHAsset.fetchAssets(withLocalIdentifiers: [id], options: nil).firstObject
        let modified = Int64((now?.modificationDate?.timeIntervalSince1970 ?? 0) * 1000)
        guard let path = try await answer({ try $0.libraryFile(libraryId: id, modifiedMs: modified) })
        else { return false }
        place(path, libraryId: id, placement, part: part)
        return true
    }

    /// Import the file at `path`, inside the project, and place it.
    private func place(_ path: String, libraryId id: String, _ placement: Placement, part: ClipPart?) {
        let at = playheadUs
        edit {
            let material = try $0.importInPlace(path: path, libraryId: id)
            return switch placement {
            case .main: try $0.appendPart(materialId: material, part: part)
            case .overlay: try $0.addOverlayPart(materialId: material, atUs: at, part: part)
            }
        } then: { self.selectedClip = $0 }
    }
}

/// A library item written out to a temporary file that keeps its own name,
/// for Rust to read and copy into the project.
///
/// A movie is written as it is now, edits included when it has any. A
/// photo that is not JPEG or PNG (HEIC, say) is written as JPEG, the way
/// the system picker hands it over.
enum LibraryFile {
    static func load(_ asset: PHAsset) async throws -> URL {
        let resource = try resource(of: asset)
        return try await inScratch { folder in
            let file = folder.appending(path: resource.originalFilename)
            try await write(resource, to: file)
            if asset.mediaType == .video { return file }

            let type = UTType(resource.uniformTypeIdentifier)
            if type?.conforms(to: .jpeg) == true || type?.conforms(to: .png) == true { return file }
            // Decoding and coding a photo takes a tenth of a second or more.
            return try await Task.detached(priority: .userInitiated) { try jpeg(from: file) }.value
        }
    }

    /// The file that stands for `asset` as it looks now: the edited version
    /// when it has edits, else the original.
    static func resource(of asset: PHAsset) throws -> PHAssetResource {
        let resources = PHAssetResource.assetResources(for: asset)
        let wanted: [PHAssetResourceType] =
            asset.mediaType == .video ? [.fullSizeVideo, .video] : [.fullSizePhoto, .photo]
        guard let resource = wanted.lazy.compactMap({ kind in resources.first { $0.type == kind } }).first
        else { throw ImportFailure("The item could not be read") }
        return resource
    }

    /// Write `resource` to `file`, which must not exist yet: one that is
    /// there is another item's, and is refused and left alone. An item kept
    /// only in iCloud downloads first. A failed write leaves no file.
    static func write(_ resource: PHAssetResource, to file: URL) async throws {
        guard !FileManager.default.fileExists(atPath: file.path(percentEncoded: false)) else {
            throw ImportFailure("A file with that name is already there")
        }
        let options = PHAssetResourceRequestOptions()
        options.isNetworkAccessAllowed = true
        do {
            try await PHAssetResourceManager.default().writeData(for: resource, toFile: file, options: options)
        } catch {
            try? FileManager.default.removeItem(at: file)
            throw error
        }
    }

    /// Write `file` again as JPEG beside it, keeping its orientation, and
    /// drop the original.
    nonisolated private static func jpeg(from file: URL) throws -> URL {
        let out = file.deletingPathExtension().appendingPathExtension("jpg")
        guard let source = CGImageSourceCreateWithURL(file as CFURL, nil),
              let sink = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil)
        else { throw ImportFailure("The photo could not be read") }
        CGImageDestinationAddImageFromSource(sink, source, 0, [kCGImageDestinationLossyCompressionQuality: 0.92] as CFDictionary)
        guard CGImageDestinationFinalize(sink) else { throw ImportFailure("The photo could not be read") }
        try? FileManager.default.removeItem(at: file)
        return out
    }
}
