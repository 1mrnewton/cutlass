#if DEBUG
import Darwin
import Photos

/// A check that bringing in a photo from the library leaves the main
/// thread free, for Debug builds only.
///
/// Launched with `-cutlassBenchPhotos`, the app writes the library's HEIC
/// photos out, six at most, as picking them does. A photo that is not JPEG
/// or PNG is decoded and written again as JPEG on the way, which takes a
/// tenth of a second or more; the CPU time the main thread spends on each
/// photo says whether it was done there. It prints those, then
/// `BENCH photos PASS` or `FAIL`, and quits. The app needs the photo
/// library's permission, and a HEIC photo in it.
@MainActor
enum PhotoBench {
    private static let on = ProcessInfo.processInfo.arguments.contains("-cutlassBenchPhotos")

    /// The most of the main thread one photo may take, in milliseconds.
    private static let most = 15.0

    static func run() async {
        guard on else { return }
        try? await Task.sleep(for: .seconds(3))
        var photos: [PHAsset] = []
        PHAsset.fetchAssets(with: .image, options: nil).enumerateObjects { asset, _, _ in
            let type = (try? LibraryFile.resource(of: asset))?.uniformTypeIdentifier
            if type == "public.heic", photos.count < 6 { photos.append(asset) }
        }
        var passed = !photos.isEmpty
        if photos.isEmpty { print("BENCH photos: no HEIC photo in the library") }
        for asset in photos {
            let before = mainCPU()
            let start = ContinuousClock.now
            let file = try? await PickedMedia.library(asset, nil).load()
            let main = (mainCPU() - before) * 1000
            let took = (ContinuousClock.now - start).formatted(.units(allowed: [.milliseconds]))
            let bytes = file.flatMap { try? Data(contentsOf: $0) } ?? Data()
            let isJPEG = file?.pathExtension == "jpg" && bytes.starts(with: [0xFF, 0xD8])
            print(
                "BENCH photos: \(asset.pixelWidth) x \(asset.pixelHeight) in \(took), "
                    + String(format: "%.0f ms of the main thread, ", main)
                    + "\(isJPEG ? "JPEG" : "not JPEG") of \(bytes.count) bytes")
            if main > most || !isJPEG { passed = false }
            if let file { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
        }
        print(passed ? "BENCH photos PASS" : "BENCH photos FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }

    /// The CPU seconds this thread, the main one, has used.
    private static func mainCPU() -> Double {
        var spent = timespec()
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &spent)
        return Double(spent.tv_sec) + Double(spent.tv_nsec) / 1e9
    }
}
#endif
