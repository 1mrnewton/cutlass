package com.scytheralpha.cutlass_android

import kotlin.coroutines.resume
import kotlinx.coroutines.suspendCancellableCoroutine
import org.junit.Assert.assertEquals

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

/**
 * Make each clip on the main row `us` long. A photo comes in five seconds
 * long, and an export draws its 150 frames at the movie's size however
 * small the photo is: minutes on an emulator with no GPU, for a test that
 * asks only that a movie is written.
 */
suspend fun EditorModel.shorten(us: Long = 500_000) {
    settled()
    val count = lanes.first { it.main }.clips.size
    repeat(count) { index ->
        val clip = lanes.first { it.main }.clips[index]
        trim(clip.id, startEdge = false, timeUs = clip.startUs + us, snapUs = 0)
        settled()
    }
    assertEquals(notice?.text ?: "the clips were shortened", count * us, durationUs)
}
