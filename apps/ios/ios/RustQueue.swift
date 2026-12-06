import Foundation

/// The one road from the main thread to the Rust editor.
///
/// Rust answers on its editor thread, which also steps playback, so a call
/// made on the main thread waited behind a frame being drawn and the screen
/// froze. The screens send every call here instead. One serial queue runs
/// them in the order they were sent, so a read sent after an edit sees it,
/// and hands each answer back on the main queue in that same order.
nonisolated final class RustQueue: @unchecked Sendable {
    let editor: Editor
    private let queue = DispatchQueue(label: "cutlass.rust", qos: .userInitiated)

    /// Whether Rust took the preview move begun last, so the drags after it
    /// are sent and its end is saved. Read and written on the queue only.
    var stageHeld = false
    /// Whether Rust took the mask handle grabbed last. Queue only.
    var maskHeld = false

    init(_ editor: Editor) {
        self.editor = editor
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
