import Foundation
import Network
import Observation

/// What the connection a download would use costs the person: mobile data,
/// another phone's hotspot, or one they turned Low Data Mode on for.
///
/// Rust downloads over sockets of its own, so the system does not hold a
/// download back as it would the app's `URLSession`s. The question before
/// one says what the connection is instead, and a download does not go over
/// to a dearer one than it was agreed to on: see `LongDownload`.
@Observable
final class Connection {
    static let now = Connection()

    struct Cost: Equatable {
        /// Paid for by the byte: cellular, or a hotspot over Wi-Fi.
        var metered = false
        /// The bytes are this phone's own mobile data.
        var cellular = false
        /// Low Data Mode is on for it.
        var low = false

        /// Whether it costs what `agreed` did not.
        func isDearer(than agreed: Cost) -> Bool {
            metered && !agreed.metered || low && !agreed.low
        }

        /// What to say of it before a download, if anything.
        var words: String? {
            var words: [String] = []
            if low { words.append("Low Data Mode is on, so it is better to wait for another connection.") }
            if metered {
                words.append(cellular
                    ? "You are on mobile data, and this counts against your plan."
                    : "You are on a hotspot, and this counts against its mobile data.")
            }
            return words.isEmpty ? nil : words.joined(separator: " ")
        }
    }

    private(set) var cost = Cost() {
        didSet { if cost != oldValue { LongDownload.connectionChanged(to: cost) } }
    }

    @ObservationIgnored private let monitor = NWPathMonitor()

    /// Follow the phone's connection from now on.
    func watch() {
        #if DEBUG
        if pretended() { return }
        #endif
        monitor.pathUpdateHandler = { path in
            // With no connection nothing downloads, and the last one's cost
            // stands until there is another.
            guard path.status == .satisfied else { return }
            let cost = Cost(
                metered: path.isExpensive,
                cellular: path.usesInterfaceType(.cellular),
                low: path.isConstrained)
            MainActor.assumeIsolated { Connection.now.cost = cost }
        }
        monitor.start(queue: .main)
    }

    /// A download's `question` with what the connection costs.
    func asking(_ question: String) -> String {
        guard let words = cost.words else { return question }
        return question.isEmpty ? words : question + "\n\n" + words
    }

    /// What the button that starts it says: in Low Data Mode the download
    /// is held unless the person insists.
    var download: String { cost.low ? "Download anyway" : "Download" }

    #if DEBUG
    /// Stand in for the phone's connection, as the simulator has the Mac's.
    func pretend(_ cost: Cost) {
        monitor.cancel()
        self.cost = cost
    }

    /// Launched with `-cutlassConnection mobile`, `hotspot` or `low`, a
    /// Debug build takes the connection for that.
    private func pretended() -> Bool {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassConnection"), at + 1 < arguments.count
        else { return false }
        switch arguments[at + 1] {
        case "mobile": cost = Cost(metered: true, cellular: true)
        case "hotspot": cost = Cost(metered: true)
        case "low": cost = Cost(metered: true, cellular: true, low: true)
        default: cost = Cost()
        }
        return true
    }
    #endif
}
