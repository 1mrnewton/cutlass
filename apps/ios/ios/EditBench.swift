#if DEBUG
import Darwin
import SwiftUI

/// A check that the main thread never waits for a project's save, for
/// Debug builds only.
///
/// Launched with `-cutlassBenchEdits <project name>`, the app opens that
/// project, sets a clip's volume ten times and undoes it ten times, then
/// closes a copy of the project right after an edit, five times over. A
/// thread of its own asks the main one for its time every millisecond; the
/// longest answer to each step, less the CPU time the main thread spent in
/// it, is how long it stood waiting. It prints those, then
/// `BENCH edits PASS` or `FAIL`, and quits. It also hands over a library
/// video written into the project while an export has it: the file must go
/// and the reason be told. Last, it keeps a copy of the project open as a
/// long job does and changes it from Home: the rename must be refused, and
/// after the delete that copy must not be the one a project in its folder
/// opens on.
@MainActor
enum EditBench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchEdits"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    /// The project to open at launch, when this bench was asked for.
    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    /// The middle wait a step may cause, in milliseconds. A save is tens.
    private static let most = 10.0

    static func run(_ model: EditorModel) async {
        while model.isOpening { try? await Task.sleep(for: .milliseconds(50)) }
        try? await Task.sleep(for: .seconds(3))
        guard let clip = model.lanes.first(where: \.main)?.clips.first?.id else {
            print("BENCH edits FAIL: no clip")
            exit(1)
        }
        let watch = StallWatch()
        var edits: [Double] = []
        for step in 0..<20 {
            watch.reset()
            if step < 10 { model.setVolume(clip, 0.5 + Double(step) / 100) } else { model.undo() }
            try? await Task.sleep(for: .milliseconds(700))
            edits.append(watch.worst)
        }
        var closes: [Double] = []
        for step in 0..<5 {
            guard let path = summary()?.path,
                  let copy = try? duplicateProject(root: Places.root, project: path)
            else { break }
            var other: EditorModel? = EditorModel(project: copy)
            while other?.isOpening == true { try? await Task.sleep(for: .milliseconds(50)) }
            try? await Task.sleep(for: .seconds(1))
            watch.reset()
            let before = other?.edits ?? 0
            other?.setVolume(clip, 0.4 + Double(step) / 100)
            while (other?.edits ?? .max) == before { try? await Task.sleep(for: .milliseconds(1)) }
            other = nil
            try? await Task.sleep(for: .seconds(1))
            closes.append(watch.worst)
            try? deleteProject(root: Places.root, project: copy)
        }
        let left = await leftByExport(model)
        print("BENCH edits: a video written during an export left \(left)")
        let held = await heldAtHome()
        print("BENCH edits: a project a job holds, changed from Home: \(held)")
        let passed = edits.count == 20 && closes.count == 5 && left == "nothing, and said so"
            && held == "rename refused, delete forgot it"
            && middle(edits) < most && middle(closes) < most
        print("BENCH edits: main waited ms, each edit then each undo: \(line(edits))")
        print("BENCH edits: main waited ms, each close: \(line(closes))")
        print(passed ? "BENCH edits PASS" : "BENCH edits FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }

    /// What is left of a library video whose writing ended during an export.
    private static func leftByExport(_ model: EditorModel) async -> String {
        guard let path = try? await model.answer({ try $0.libraryDestination(name: "bench.mov") }),
              FileManager.default.createFile(atPath: path, contents: Data(count: 1000)),
              model.beginExport() != nil
        else { return "no answer" }
        defer {
            model.endExport()
            try? FileManager.default.removeItem(atPath: path)
        }
        do {
            try model.placeWritten(path, libraryId: "bench", .main, part: nil)
            return FileManager.default.fileExists(atPath: path) ? "the file, silently" : "nothing, silently"
        } catch {
            return FileManager.default.fileExists(atPath: path) ? "the file" : "nothing, and said so"
        }
    }

    /// What Home's rename and delete do to a project whose model a job
    /// still holds, as this holds one.
    private static func heldAtHome() async -> String {
        guard let path = summary()?.path,
              let copy = try? duplicateProject(root: Places.root, project: path),
              let card = listProjects(root: Places.root).first(where: { $0.path == copy })
        else { return "no copy" }
        let job = EditorModel.of(project: copy)
        while job.isOpening { try? await Task.sleep(for: .milliseconds(50)) }
        guard EditorModel.of(project: copy) === job else { return "a second copy while it is held" }
        var said: [String] = []
        do {
            try HeldProject.rename(card, to: "Renamed behind a job")
            said.append("renamed")
        } catch {
            said.append("rename refused")
        }
        let name = listProjects(root: Places.root).first { $0.path == copy }?.name
        if name != card.name { said.append("the name changed") }
        do { try HeldProject.delete(card) } catch { return "not deleted" }
        // The next new project may be given this folder.
        said.append(EditorModel.of(project: copy) === job ? "delete kept it" : "delete forgot it")
        EditorModel.deleted(project: copy)
        return said.joined(separator: ", ")
    }

    private static func middle(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }

    private static func line(_ values: [Double]) -> String {
        values.map { String(format: "%.0f", $0) }.joined(separator: " ")
            + String(format: ", middle %.1f", middle(values))
    }
}

/// Asks the main thread for its time again and again from its own thread.
nonisolated private final class StallWatch: @unchecked Sendable {
    private let lock = NSLock()
    private var longest = 0.0

    init() {
        Thread.detachNewThread { [self] in
            var last = Self.main()
            while true {
                usleep(1000)
                let now = Self.main()
                let waited = (now.wall - last.wall) - (now.cpu - last.cpu)
                lock.withLock { longest = max(longest, waited * 1000) }
                last = now
            }
        }
    }

    /// The longest the main thread stood still since `reset`, in ms.
    var worst: Double { lock.withLock { longest } }

    func reset() { lock.withLock { longest = 0 } }

    private static func main() -> (wall: Double, cpu: Double) {
        DispatchQueue.main.sync { (seconds(CLOCK_MONOTONIC), seconds(CLOCK_THREAD_CPUTIME_ID)) }
    }

    private static func seconds(_ clock: clockid_t) -> Double {
        var time = timespec()
        clock_gettime(clock, &time)
        return Double(time.tv_sec) + Double(time.tv_nsec) / 1e9
    }
}
#endif
