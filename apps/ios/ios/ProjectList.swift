import Foundation

/// The list of projects, read off the main thread: reading a project parses
/// all of it. Rust keeps what it read, so later reads only look at the
/// projects that changed.
nonisolated enum ProjectList {
    private static let queue = DispatchQueue(label: "cutlass.project-list", qos: .userInitiated)

    /// The projects in the Cutlass folder at `root` now, newest first.
    static func read(root: String) async -> [ProjectSummary] {
        await withCheckedContinuation { done in
            queue.async { done.resume(returning: listProjects(root: root)) }
        }
    }
}

#if DEBUG
import Darwin

/// A check that coming back to the home screen does not read the projects
/// on the main thread, for Debug builds only.
///
/// Launched with `-cutlassBenchList`, the app does ten times what closing an
/// editor does to its lists, and prints the CPU time the main thread spent
/// each time, then `BENCH list PASS` or `FAIL`, and quits. It needs twenty
/// projects or more, large ones for the reading to show.
@MainActor
enum ListBench {
    /// The middle time one return may take of the main thread, in ms.
    private static let most = 10.0

    static func run(_ close: () -> Void) async {
        guard ProcessInfo.processInfo.arguments.contains("-cutlassBenchList") else { return }
        setvbuf(stdout, nil, _IOLBF, 0)
        try? await Task.sleep(for: .seconds(8))
        let count = listProjects(root: Places.root).count
        var spent: [Double] = []
        for _ in 0..<10 {
            let before = mainCPU()
            close()
            try? await Task.sleep(for: .seconds(1))
            spent.append((mainCPU() - before) * 1000)
        }
        let middle = spent.sorted()[spent.count / 2]
        print("BENCH list: \(count) projects, main thread ms each return: "
            + spent.map { String(format: "%.1f", $0) }.joined(separator: " "))
        let passed = count >= 20 && middle < most
        print(passed ? "BENCH list PASS" : "BENCH list FAIL")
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
