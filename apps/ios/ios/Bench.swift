#if DEBUG
import QuartzCore
import SwiftUI

/// A repeatable play test, for Debug builds only.
///
/// Launched with `-cutlassBench <project name>`, the app opens that project,
/// plays it from the start for twenty seconds while the interface reloads
/// the project and changes the selection as an editing user would, then
/// scrubs for five seconds. It prints how smooth the main thread stayed
/// (every gap between two screen refreshes) and then quits. Rust writes
/// its own stage timings to the Cutlass log.
@MainActor
enum Bench {
    static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBench"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1]
    }()

    /// The project to open at launch, when a bench was asked for.
    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    static func run(_ model: EditorModel) async {
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        try? await Task.sleep(for: .seconds(2))
        let clips = model.lanes.flatMap(\.clips).map(\.id)

        let play = Refreshes()
        model.seek(0)
        model.play()
        let started = ContinuousClock.now
        var turn = 0
        while ContinuousClock.now - started < .seconds(20) {
            try? await Task.sleep(for: .milliseconds(250))
            turn += 1
            if !clips.isEmpty { model.selectedClip = clips[turn % clips.count] }
            if turn % 2 == 0 { model.reload() }
        }
        model.pause()
        play.stop()
        report("play", play)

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
        model.seek(0)
        print("BENCH DONE")
        exit(0)
    }

    private static func report(_ name: String, _ refreshes: Refreshes) {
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
    }
}

/// Every gap between two screen refreshes the main thread saw.
@MainActor
private final class Refreshes: NSObject {
    private(set) var gaps: [Double] = []
    private var link: CADisplayLink?
    private var last: CFTimeInterval?

    override init() {
        super.init()
        let link = CADisplayLink(target: self, selector: #selector(tick(_:)))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    @objc private func tick(_ link: CADisplayLink) {
        if let last { gaps.append(link.timestamp - last) }
        last = link.timestamp
    }

    func stop() {
        link?.invalidate()
        link = nil
    }
}
#endif
