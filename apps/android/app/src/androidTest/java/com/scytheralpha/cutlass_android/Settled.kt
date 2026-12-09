package com.scytheralpha.cutlass_android

import kotlin.coroutines.resume
import kotlinx.coroutines.suspendCancellableCoroutine

/**
 * Wait, on the main thread, until every call this model sent to Rust before
 * now has answered: an edit such as an import returns at once and lands later
 * ([RustQueue]). An answer can send reads of its own (the selected clip's
 * state), so the queue is waited on a few rounds.
 */
suspend fun EditorModel.settled() {
    repeat(3) {
        suspendCancellableCoroutine { done -> afterSent { done.resume(Unit) } }
    }
}
