import CoreTransferable
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// A picked item, copied out of the Photos library into a temporary file
/// that keeps its own name. Rust reads the file: what it is, its upright
/// size, and its length.
///
/// A movie comes as recorded; the Apple decoder plays HEVC, so nothing is
/// converted. A photo is asked for as PNG or JPEG, so Photos hands a HEIC
/// photo over as JPEG.
struct PickedFile: Transferable {
    let url: URL

    /// Copy `item` out of the Photos library.
    static func load(_ item: PhotosPickerItem) async throws -> URL {
        guard let file = try await item.loadTransferable(type: PickedFile.self) else {
            throw ImportFailure("The item could not be read")
        }
        return file.url
    }

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .movie) { try await copy($0) }
        FileRepresentation(importedContentType: .png) { try await copy($0) }
        FileRepresentation(importedContentType: .jpeg) { try await copy($0) }
    }

    private static func copy(_ received: ReceivedTransferredFile) async throws -> PickedFile {
        PickedFile(url: try await inScratch { folder in
            let copy = folder.appending(path: received.file.lastPathComponent)
            try FileManager.default.copyItem(at: received.file, to: copy)
            return copy
        })
    }
}

/// The temporary files of this run of the app: copies of picked files, and
/// an export until its sheet closes. An app that is killed never removes
/// them, so the next launch does.
nonisolated enum Scratch {
    /// This run's own folder, so what goes at launch is never in use.
    static let folder = FileManager.default.temporaryDirectory
        .appending(path: UUID().uuidString, directoryHint: .isDirectory)

    /// Remove what earlier runs left. Call it at launch, before anything is
    /// written: the names are read here, and the files go off this thread.
    static func sweep() {
        let temporary = FileManager.default.temporaryDirectory
        let names = (try? FileManager.default.contentsOfDirectory(atPath: temporary.path(percentEncoded: false))) ?? []
        // Up to 0.9 each copy had such a folder too, and exports had "Exports".
        let left = names.filter { UUID(uuidString: $0) != nil || $0 == "Exports" }
        guard !left.isEmpty else { return }
        Task.detached(priority: .utility) {
            for name in left { try? FileManager.default.removeItem(at: temporary.appending(path: name)) }
        }
    }
}

/// A fresh folder in the temporary directory, so a picked file keeps its own
/// name. The caller removes the folder once the file is imported.
nonisolated func scratchFolder() throws -> URL {
    let folder = Scratch.folder.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    return folder
}

/// The file `fill` writes in a fresh scratch folder. When it fails, the
/// folder goes with whatever is in it.
nonisolated func inScratch(_ fill: (URL) async throws -> URL) async throws -> URL {
    let folder = try scratchFolder()
    do {
        return try await fill(folder)
    } catch {
        try? FileManager.default.removeItem(at: folder)
        throw error
    }
}

nonisolated struct ImportFailure: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// Leave to read a file picked in the Files app, from here to `end`. Each
/// one left open holds a piece of the system's memory until the app quits.
struct FileAccess {
    private let url: URL
    private let given: Bool
    #if DEBUG
    /// How many were given and how many of them ended, for the bench.
    static var (given, ended) = (0, 0)
    #endif

    init(_ url: URL) {
        self.url = url
        given = url.startAccessingSecurityScopedResource()
        #if DEBUG
        if given { Self.given += 1 }
        #endif
    }

    func end() {
        guard given else { return }
        url.stopAccessingSecurityScopedResource()
        #if DEBUG
        Self.ended += 1
        #endif
    }
}

/// A file picked in the Files app, copied into a scratch folder of its own
/// so it keeps its name. The copy is read through a file coordinator, which
/// downloads a file kept only in iCloud first.
enum FilesFile {
    static func load(_ url: URL) async throws -> URL {
        try await Task.detached(priority: .userInitiated) {
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            let copy = try scratchFolder().appending(path: url.lastPathComponent)
            var coordinated: NSError?
            var failure: Error?
            NSFileCoordinator().coordinate(readingItemAt: url, error: &coordinated) { readable in
                do {
                    try FileManager.default.copyItem(at: readable, to: copy)
                } catch {
                    failure = error
                }
            }
            if let error = coordinated ?? failure {
                try? FileManager.default.removeItem(at: copy.deletingLastPathComponent())
                throw error
            }
            return copy
        }.value
    }
}
