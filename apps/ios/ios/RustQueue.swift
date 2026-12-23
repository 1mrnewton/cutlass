import Foundation

/// The one road from the main thread to the Rust editor.
///
/// Rust answers on its editor thread, which also steps playback, so a call
/// made on the main thread waited behind a frame being drawn and the screen
/// froze. The screens send every call here instead. One serial queue runs
/// them in the order they were sent, so a read sent after an edit sees it,
/// and hands each answer back on the main queue in that same order.
///
/// The last hold on an `Editor` waits for its thread to end and its last
/// save to be on the disk, and a screen lets go of its queue on the main
/// thread. So the queue's own hold is let go of on `OffPool.closing`, once
/// that save is answered: a failure is told by the next one, and after the
/// last there is none, so `LostSave` hears it.
nonisolated final class RustQueue: @unchecked Sendable {
    /// Held by hand: a property would be let go of where the queue is.
    private let held: Unmanaged<Editor>
    var editor: Editor { held.takeUnretainedValue() }
    private let queue = DispatchQueue(label: "cutlass.rust", qos: .userInitiated)

    /// Whether Rust took the preview move begun last, so the drags after it
    /// are sent and its end is saved. Read and written on the queue only.
    var stageHeld = false
    /// Whether Rust took the mask handle grabbed last. Queue only.
    var maskHeld = false

    /// The project's folder, which a failure's words leave out.
    private let project: String

    init(_ editor: Editor, project: String) {
        held = .passRetained(editor)
        self.project = project
    }

    deinit {
        let held = Handed(held)
        let project = project
        OffPool.closing.async {
            do {
                try held.value.takeUnretainedValue().settle()
            } catch {
                LostSave.tell(error, project: project)
            }
            held.value.release()
        }
    }

    /// Run `work` after every call sent before it, then give its answer to
    /// `then` on the main actor.
    func send<T>(
        _ work: @escaping @Sendable (RustQueue) throws -> T,
        then: @escaping @MainActor (Result<T, Error>) -> Void
    ) {
        queue.async {
            let result = Result { try work(self) }
            let answer = Answer(result)
            DispatchQueue.main.async {
                MainActor.assumeIsolated { then(answer.result) }
            }
        }
    }

    /// Run `work` after every call sent before it; nothing waits for it.
    func post(_ work: @escaping @Sendable (RustQueue) -> Void) {
        queue.async { work(self) }
    }
}

/// An answer handed from the queue to the main queue, which only the main
/// actor reads after the queue is done with it.
nonisolated private struct Answer<T>: @unchecked Sendable {
    let result: Result<T, Error>
    init(_ result: Result<T, Error>) { self.result = result }
}

/// What a typing session added, kept on the queue so each letter typed
/// goes into the clip the first one made, however fast they come.
nonisolated final class TypingTarget: @unchecked Sendable {
    /// Read and written on the queue only, once the session starts.
    var clip: String?

    init(_ clip: String?) {
        self.clip = clip
    }
}

/// Queues for work that blocks, kept off Swift's shared task threads.
///
/// Those threads are about one per CPU core and must never wait. A pinch
/// sent hundreds of strip reads there, each blocking its thread while it
/// waited its turn on the editor thread, and the preview's draw queued
/// behind them; on a phone it then did not come back for minutes. Each
/// queue here runs its work in the order sent, and blocking is fine on it.
nonisolated enum OffPool {
    /// The preview's picture, alone, so nothing else holds it up.
    static let preview = DispatchQueue(label: "cutlass.preview", qos: .userInitiated)
    /// The strip's ruler, filmstrips and waves.
    static let reads = DispatchQueue(label: "cutlass.reads", qos: .userInitiated)
    /// Tile pictures and stored thumbnails.
    static let pictures = DispatchQueue(label: "cutlass.pictures", qos: .utility)
    /// Letting go of editors, which waits for their threads.
    static let closing = DispatchQueue(label: "cutlass.closing", qos: .userInitiated)

    /// Run `work` on `queue`, then hand its answer to `then` on the main
    /// actor.
    static func run<T>(
        on queue: DispatchQueue,
        _ work: @escaping @Sendable () -> T,
        then: @escaping @MainActor (T) -> Void
    ) {
        queue.async {
            let answer = Handed(work())
            DispatchQueue.main.async {
                MainActor.assumeIsolated { then(answer.value) }
            }
        }
    }
}

/// A value handed from one queue to another, read only there after the
/// first is done with it.
nonisolated private struct Handed<T>: @unchecked Sendable {
    let value: T
    init(_ value: T) { self.value = value }
}
