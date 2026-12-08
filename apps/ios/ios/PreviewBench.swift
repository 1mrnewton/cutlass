#if DEBUG
import Foundation
import os

/// Drawing effect tiles live on the GPU in place of the preview videos,
/// timed on the phone without a hand on it, for Debug builds.
///
/// Launched with `-cutlassPreviewBench`, the app draws every bundled
/// effect's card once cold and once warm, then plays grids of 1 to 20
/// tiles at the preview rate, through Rust, and prints each result on a
/// line starting with `PREVIEWBENCH` (also to the log). Then it quits.
@MainActor
enum PreviewBench {
    static let asked = ProcessInfo.processInfo.arguments.contains("-cutlassPreviewBench")
    private static let log = Logger(subsystem: "cutlass", category: "previewbench")

    static func run() async {
        guard asked else { return }
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        print("PREVIEWBENCH thermal state at start: \(thermal)")
        let report = await Task.detached(priority: .userInitiated) {
            benchLivePreviews()
        }.value
        for line in report.split(separator: "\n") {
            print(line)
            log.notice("\(line, privacy: .public)")
        }
        print("PREVIEWBENCH thermal state at end: \(ProcessInfo.processInfo.thermalState.rawValue)")
        print("PREVIEWBENCH done")
        exit(0)
    }
}
#endif
