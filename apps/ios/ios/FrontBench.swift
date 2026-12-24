#if DEBUG
import Foundation

/// A check of how a job that draws and keeps its work waits while the app
/// is not in front, for Debug builds only.
///
/// Launched with `-cutlassBenchFront`, the app runs stand-in jobs through
/// an `AIListener` on a `Front` it moves by hand, as the app's coming and
/// going would: one begun while away, one that goes away between two
/// frames, one still drawing a frame when the background comes, one that
/// is and stays away after, and one stopped while it waits. It prints a
/// line each, then `BENCH front PASS` or `FAIL`, and quits.
enum FrontBench {
    nonisolated static let on = ProcessInfo.processInfo.arguments.contains("-cutlassBenchFront")

    static func run() async {
        guard on else { return }
        let jobs = (0..<5).map { _ in AIListener { _, _ in } }
        let export = ExportListener { _ in }
        let failed = await Task.detached { checks(jobs, export) }.value
        for line in failed { print("BENCH front: \(line)") }
        print(failed.isEmpty ? "BENCH front PASS" : "BENCH front FAIL")
        print("BENCH DONE")
        exit(failed.isEmpty ? 0 : 1)
    }

    /// A flag set on one thread and read on another.
    nonisolated private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        var isSet: Bool { lock.withLock { value } }
        func set() { lock.withLock { value = true } }
    }

    /// What a job on its own thread came to.
    nonisolated private final class Outcome: @unchecked Sendable {
        private let lock = NSLock()
        private var value: String?
        var said: String? { lock.withLock { value } }
        func say(_ text: String) { lock.withLock { value = text } }
    }

    private nonisolated static func job(
        _ listener: AIListener, _ work: @escaping @Sendable () throws -> Void
    ) -> Outcome {
        let outcome = Outcome()
        Thread.detachNewThread {
            do {
                try listener.drawing(work)
                outcome.say("kept")
            } catch is Front.Left {
                outcome.say("left")
            } catch {
                outcome.say("stopped")
            }
        }
        return outcome
    }

    private nonisolated static func wait(_ seconds: TimeInterval) {
        Thread.sleep(forTimeInterval: seconds)
    }

    /// What went wrong, one line each; empty when nothing did.
    private nonisolated static func checks(_ jobs: [AIListener], _ export: ExportListener) -> [String] {
        let front = Front.shared
        var wrong: [String] = []

        // Begun while the app is away: nothing is drawn until it is back.
        front.set(away: true)
        let drew = Flag()
        var listener = jobs[0]
        var outcome = job(listener) { drew.set() }
        wait(0.4)
        if drew.isSet { wrong.append("a job begun while away drew its first frame") }
        front.set(away: false)
        wait(0.4)
        if outcome.said != "kept" { wrong.append("a job begun while away did not run once back") }

        // Away between two frames: it waits there, the background finds
        // it waiting, and it goes on with its work kept.
        let second = Flag()
        listener = jobs[1]
        outcome = job(listener) { [listener] in
            wait(0.3)
            guard listener.fraction(done: 0.5) else { throw CancellationError() }
            second.set()
            guard listener.fraction(done: 1) else { throw CancellationError() }
        }
        wait(0.1)
        front.set(away: true)
        let spoils = front.spoils
        front.enteredBackground(wait: 2)
        if front.spoils != spoils { wrong.append("a job waiting between two frames was spoiled") }
        wait(0.4)
        if second.isSet { wrong.append("a job drew its next frame while away") }
        front.set(away: false)
        wait(0.4)
        if outcome.said != "kept" { wrong.append("a job that waited did not go on: \(outcome.said ?? "still running")") }

        // Still drawing a frame when the background comes: that work is
        // thrown away, and said to have been left.
        listener = jobs[2]
        outcome = job(listener) { [listener] in
            wait(0.8)
            guard listener.fraction(done: 1) else { throw CancellationError() }
        }
        wait(0.1)
        front.enteredBackground(wait: 0.2)
        front.set(away: false)
        wait(1)
        if outcome.said != "left" { wrong.append("a frame drawn into the background was \(outcome.said ?? "still running")") }

        // The same, and the app stays away, as it does when iOS closes it
        // there: the job hears at once that its frame is no good, and does
        // not wait for the app to come back with its work still kept.
        listener = jobs[4]
        outcome = job(listener) { [listener] in
            wait(0.5)
            guard listener.fraction(done: 1) else { throw CancellationError() }
        }
        wait(0.1)
        front.enteredBackground(wait: 0.2)
        wait(0.8)
        if outcome.said != "left" {
            wrong.append("a frame drawn into the background waited while away: \(outcome.said ?? "still waiting")")
        }
        front.set(away: false)
        wait(0.2)

        // Stopped while it waits: it ends, and is not called left.
        listener = jobs[3]
        outcome = job(listener) { [listener] in
            guard listener.fraction(done: 0.5) else { throw CancellationError() }
        }
        front.set(away: true)
        wait(0.3)
        listener.stop()
        wait(0.3)
        if outcome.said != "stopped" { wrong.append("a job stopped while it waited was \(outcome.said ?? "still waiting")") }
        front.set(away: false)

        // An export held as it begins waits too, and a stop ends the wait.
        export.hold(true)
        let began = Outcome()
        Thread.detachNewThread { began.say(export.waitToStart() ? "began" : "stopped") }
        wait(0.3)
        if began.said != nil || !export.parked { wrong.append("an export held at its start began") }
        export.hold(false)
        wait(0.3)
        if began.said != "began" { wrong.append("an export let go did not begin") }
        return wrong
    }
}
#endif
