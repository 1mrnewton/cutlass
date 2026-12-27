#if DEBUG
import Darwin
import QuartzCore
import SwiftUI

/// A repeatable play test, for Debug builds only.
///
/// Launched with `-cutlassBench <project name>`, the app opens that project,
/// plays it from the start for twenty seconds while the interface reloads
/// the project and changes the selection as an editing user would, then
/// scrubs for five seconds, then holds, trims and zooms on the strip (see
/// `strip`). It prints how smooth the main thread stayed (every gap between
/// two screen refreshes) and then quits. Rust writes its own stage timings
/// to the Cutlass log. `-cutlassBenchOnly a,b` runs only the parts named, of
/// play, scrub, still, reorder, overlay-move, trim and zoom.
@MainActor
enum Bench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBench"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1]
    }()

    /// The project to open at launch, when a bench was asked for.
    static func summary() -> ProjectSummary? {
        if StepBench.project != nil { return StepBench.summary() }
        if AIBench.steps != nil { return AIBench.summary() }
        if GapsBench.steps != nil { return GapsBench.summary() }
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    /// `-cutlassBenchQuiet`: play without reloading or changing the selection.
    static let quiet = ProcessInfo.processInfo.arguments.contains("-cutlassBenchQuiet")

    /// `-cutlassBenchOnly`: the parts to run. `nil` runs them all.
    private static let only: Set<String>? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchOnly"), at + 1 < arguments.count else {
            return nil
        }
        return Set(arguments[at + 1].split(separator: ",").map(String.init))
    }()

    static func runs(_ part: String) -> Bool { only?.contains(part) ?? true }

    /// When play started, for `mark`.
    nonisolated(unsafe) static var zero: CFTimeInterval = 0

    /// Print `what` with the seconds since play started, during a bench.
    nonisolated static func mark(_ what: @autoclosure () -> String) {
        guard project != nil, zero > 0 else { return }
        print(String(format: "BENCH mark %.3f ", CACurrentMediaTime() - zero) + what())
    }

    /// `-cutlassBenchFrom <seconds>`: where play starts.
    static let from: Int64 = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchFrom"), at + 1 < arguments.count,
              let seconds = Double(arguments[at + 1]) else { return 0 }
        return Int64(seconds * 1_000_000)
    }()

    static func run(_ model: EditorModel) async {
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        try? await Task.sleep(for: .seconds(2))
        if runs("play") { await play(model) }
        if runs("scrub") { await scrub(model) }
        await strip(model)
        model.seek(0)
        print("BENCH DONE")
        exit(0)
    }

    private static func play(_ model: EditorModel) async {
        let clips = model.lanes.flatMap(\.clips).map(\.id)
        let play = Refreshes()
        let watch = MainWatch()
        model.seek(from)
        try? await Task.sleep(for: .seconds(1))
        zero = CACurrentMediaTime()
        model.play()
        let started = ContinuousClock.now
        var turn = 0
        while ContinuousClock.now - started < .seconds(20) {
            try? await Task.sleep(for: .milliseconds(250))
            turn += 1
            if quiet { continue }
            if !clips.isEmpty { model.selectedClip = clips[turn % clips.count] }
            if turn % 2 == 0 { model.reload() }
        }
        model.pause()
        play.stop()
        report("play", play)
        print("BENCH play main thread late (ms at s): " + watch.stop().map { String(format: "%.0f@%.2f", $0.late * 1000, $0.at) }.joined(separator: " "))
    }

    private static func scrub(_ model: EditorModel) async {
        try? await Task.sleep(for: .seconds(1))
        let scrub = Refreshes()
        let from = ContinuousClock.now
        var time: Int64 = 0
        while ContinuousClock.now - from < .seconds(5) {
            try? await Task.sleep(for: .milliseconds(16))
            time += 33_333
            model.seek(time)
        }
        scrub.stop()
        report("scrub", scrub)
        // Let Rust write its last timing window.
        try? await Task.sleep(for: .seconds(6))
    }

    static func report(_ name: String, _ refreshes: Refreshes) {
        let gaps = refreshes.gaps.sorted()
        guard !gaps.isEmpty else {
            print("BENCH \(name): no refreshes")
            return
        }
        let ms = { (s: Double) in String(format: "%.1f", s * 1000) }
        let p = { (f: Double) in gaps[min(gaps.count - 1, Int(Double(gaps.count - 1) * f))] }
        let seconds = gaps.reduce(0, +)
        let late = gaps.filter { $0 > 0.034 }.count
        let frozen = gaps.filter { $0 > 0.1 }.count
        print(
            "BENCH \(name): \(gaps.count) refreshes in \(ms(seconds)) ms, "
                + "\(String(format: "%.0f", Double(gaps.count) / seconds)) per second, "
                + "median gap \(ms(p(0.5))) ms, p95 \(ms(p(0.95))) ms, p99 \(ms(p(0.99))) ms, "
                + "longest \(ms(gaps.last!)) ms, \(late) over 34 ms, \(frozen) over 100 ms"
        )
        print("BENCH \(name) late at: " + refreshes.late.map { String(format: "%.2f", $0) }.joined(separator: " "))
    }
}

/// With `-cutlassBenchMove`, each hold-to-move on the main row is timed:
/// every screen refresh from the hold to a second after the release, how
/// late the main thread answered, and how long the reorder took from the
/// release until the project was read again.
@MainActor
enum MoveBench {
    static let on = ProcessInfo.processInfo.arguments.contains("-cutlassBenchMove")
    private static var refreshes: Refreshes?
    private static var watch: MainWatch?
    private static var count = 0
    /// The finger lifted, and the second after it is still timed.
    private static var ending = false

    /// The main row folded into squares.
    static func begin(clips: Int) {
        guard on, refreshes == nil else { return }
        count += 1
        print("BENCH move \(count) held, \(clips) clips on the main row")
        refreshes = Refreshes()
        watch = MainWatch()
    }

    /// The finger lifted; `commit` runs the reorder, if any, and calls its
    /// argument once the project is read again. The first call after a hold
    /// is the one timed.
    static func end(_ commit: (@escaping () -> Void) -> Void) {
        guard on, !ending, let refreshes, let watch else { return commit {} }
        ending = true
        let lifted = CACurrentMediaTime()
        commit {
            print(String(format: "BENCH move reorder read back %.1f ms after release",
                         (CACurrentMediaTime() - lifted) * 1000))
        }
        Task {
            try? await Task.sleep(for: .seconds(1))
            refreshes.stop()
            Bench.report("move", refreshes)
            print("BENCH move main thread late (ms at s): " + watch.stop()
                .map { String(format: "%.0f@%.2f", $0.late * 1000, $0.at) }.joined(separator: " "))
            Self.refreshes = nil
            Self.watch = nil
            ending = false
        }
    }
}

/// Every gap between two screen refreshes the main thread saw.
@MainActor
final class Refreshes: NSObject {
    private(set) var gaps: [Double] = []
    /// When each refresh over 34 ms came, in seconds from the start.
    private(set) var late: [Double] = []
    private let started = CACurrentMediaTime()
    private var link: CADisplayLink?
    private var last: CFTimeInterval?

    override init() {
        super.init()
        let link = CADisplayLink(target: self, selector: #selector(tick(_:)))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    @objc private func tick(_ link: CADisplayLink) {
        if let last {
            gaps.append(link.timestamp - last)
            if link.timestamp - last > 0.034 { late.append(link.timestamp - started) }
        }
        last = link.timestamp
    }

    func stop() {
        link?.invalidate()
        link = nil
    }
}

/// Asks the main thread to answer every 5 ms from a thread of its own, and
/// keeps each answer more than 20 ms late: the main thread was busy then.
/// When an answer is 30 ms late, the main thread's stack is taken once.
final class MainWatch: @unchecked Sendable {
    private let lock = NSLock()
    private var running = true
    private var lates: [(late: Double, at: Double)] = []
    private(set) var stacks: [(at: Double, frames: [String])] = []

    init() {
        let started = CACurrentMediaTime()
        Sampler.install()
        Thread.detachNewThread { [self] in
            while lock.withLock({ running }) {
                let asked = CACurrentMediaTime()
                let answered = DispatchSemaphore(value: 0)
                DispatchQueue.main.async { answered.signal() }
                if answered.wait(timeout: .now() + .milliseconds(30)) == .timedOut {
                    let frames = Sampler.sampleMain()
                    lock.withLock { stacks.append((asked - started, frames)) }
                    answered.wait()
                }
                let late = CACurrentMediaTime() - asked
                if late > 0.02 { lock.withLock { lates.append((late, asked - started)) } }
                Thread.sleep(forTimeInterval: 0.005)
            }
        }
    }

    func stop() -> [(late: Double, at: Double)] {
        lock.withLock {
            running = false
            for stack in stacks {
                print(String(format: "BENCH stack at %.2f:", stack.at))
                for frame in stack.frames.prefix(40) { print("BENCH   " + frame) }
            }
            return lates
        }
    }
}

/// Takes the main thread's stack from another thread, with a signal the
/// main thread answers by writing its own backtrace.
private enum Sampler {
    nonisolated(unsafe) static var main = pthread_self()
    nonisolated(unsafe) static let buffer = UnsafeMutablePointer<UnsafeMutableRawPointer?>.allocate(capacity: 128)
    nonisolated(unsafe) static var count: Int32 = 0
    nonisolated(unsafe) static var done = false

    /// Call on the main thread.
    static func install() {
        main = pthread_self()
        signal(SIGUSR2) { _ in
            Sampler.count = backtrace(Sampler.buffer, 128)
            Sampler.done = true
        }
    }

    static func sampleMain() -> [String] {
        done = false
        pthread_kill(main, SIGUSR2)
        let until = CACurrentMediaTime() + 0.5
        while !done, CACurrentMediaTime() < until { usleep(100) }
        guard done, let symbols = backtrace_symbols(buffer, count) else { return ["no stack"] }
        defer { free(symbols) }
        return (0..<Int(count)).map { String(cString: symbols[$0]!) }
    }
}
#endif
