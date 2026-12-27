package com.scytheralpha.cutlass_android

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * The project list's slow work: duplicating a project, saving or using a
 * template and the like copy the project's media, which can be gigabytes.
 * Each job runs off the thread that asks, so the screen keeps drawing and
 * answering touches, and one job runs at a time, so a second tap cannot
 * start a second copy. A job goes on to its end even when the screen that
 * asked has gone, so no copy is left half made.
 */
class ListJobs(private val worker: CoroutineDispatcher = Dispatchers.IO) {
    private val taken = AtomicBoolean(false)

    /** What the running job is doing, in words for the screen, or null when none runs. */
    var doing by mutableStateOf<String?>(null)
        private set

    /**
     * Run `work` on the worker and wait for it without holding the caller's
     * thread. Returns what it gave or how it failed, or null, having run
     * nothing, when another job is still running.
     */
    suspend fun <T> run(label: String, work: () -> T): Result<T>? {
        if (!taken.compareAndSet(false, true)) return null
        doing = label
        try {
            return withContext(worker) { runCatching(work) }
        } finally {
            doing = null
            taken.set(false)
        }
    }

    companion object {
        /** The one line of jobs the app's project list uses, kept across screens. */
        val shared = ListJobs()
    }
}
