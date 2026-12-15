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

        var id: Self { self }
    }

    /// What the screen that opened the browser takes.
    enum Kinds {
        case all, videos, photos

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
        didSet { if tab != oldValue { fetch() } }
    }

    let thumbnails = PHCachingImageManager()
    @ObservationIgnored private var watcher: ChangeWatcher?

    init(kinds: Kinds) {
        access = Self.access(PHPhotoLibrary.authorizationStatus(for: .readWrite))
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
        let options = PHFetchOptions()
        options.sortDescriptors = [NSSortDescriptor(key: "creationDate", ascending: false)]
        let image = PHAssetMediaType.image.rawValue
        let video = PHAssetMediaType.video.rawValue
        options.predicate = switch tab {
        case .recents: NSPredicate(format: "mediaType == %d OR mediaType == %d", image, video)
        case .videos: NSPredicate(format: "mediaType == %d", video)
        case .photos: NSPredicate(format: "mediaType == %d", image)
        }
        items = PHAsset.fetchAssets(with: options)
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

/// A library item written out to a temporary file that keeps its own name,
/// for Rust to read and copy into the project.
///
/// A movie is written as it is now, edits included when it has any. A
/// photo that is not JPEG or PNG (HEIC, say) is written as JPEG, the way
/// the system picker hands it over.
enum LibraryFile {
    static func load(_ asset: PHAsset) async throws -> URL {
        let resources = PHAssetResource.assetResources(for: asset)
        let video = asset.mediaType == .video
        let wanted: [PHAssetResourceType] = video ? [.fullSizeVideo, .video] : [.fullSizePhoto, .photo]
        guard let resource = wanted.lazy.compactMap({ kind in resources.first { $0.type == kind } }).first
        else { throw ImportFailure("The item could not be read") }

        let file = try scratchFolder().appending(path: resource.originalFilename)
        let options = PHAssetResourceRequestOptions()
        // An item kept only in iCloud downloads first.
        options.isNetworkAccessAllowed = true
        try await PHAssetResourceManager.default().writeData(for: resource, toFile: file, options: options)
        if video { return file }

        let type = UTType(resource.uniformTypeIdentifier)
        if type?.conforms(to: .jpeg) == true || type?.conforms(to: .png) == true { return file }
        return try jpeg(from: file)
    }

    /// Write `file` again as JPEG beside it, keeping its orientation, and
    /// drop the original.
    private static func jpeg(from file: URL) throws -> URL {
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
