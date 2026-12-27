package com.scytheralpha.cutlass_android

import android.os.Handler
import android.os.Looper
import android.os.Process
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import uniffi.cutlass_ffi_bindings.EditorInterface

/**
 * The one road from the main thread to the Rust editor.
 *
 * Rust answers on its editor thread, which also steps playback, so a call
 * made on the main thread waited behind a frame being drawn and the screen
 * stuttered. The screens send their calls here instead. One thread runs
 * them in the order they were sent, so a read sent after an edit sees it,
 * and hands each answer back on the main thread in that same order.
 */
class RustQueue(val editor: EditorInterface) {
    /**
     * Whether Rust took the preview move begun last, so the drags after it
     * are sent and its end is saved. Read and written on the queue only.
     */
    var stageHeld = false

    /** Whether Rust took the mask knob grabbed last. Queue only. */
    var maskHeld = false

    private val worker: ExecutorService = Executors.newSingleThreadExecutor { work ->
        Thread({
            // Above the default, as the editor thread is: the interface waits on it.
            Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY)
            work.run()
        }, "cutlass-rust")
    }
    private val main = Handler(Looper.getMainLooper())

    /**
     * Run `work` after every call sent before it, then give its answer to
     * `then` on the main thread, after the answers to every call before it.
     */
    fun <T> send(work: (RustQueue) -> T, then: (Result<T>) -> Unit) {
        run {
            val answer = runCatching { work(this) }.recoverCatching { throw it.rustError }
            main.post { then(answer) }
        }
    }

    /** Run `work` after every call sent before it; nothing waits for it, and a refusal is dropped. */
    fun post(work: (RustQueue) -> Unit) {
        run { runCatching { work(this) } }
    }

    /** Stop taking calls; those already sent still run. */
    fun close() {
        worker.shutdown()
    }

    /**
     * Wait for the calls already sent to run, their saves with them, for at
     * most `seconds`. Never on the main thread. False when some are still
     * running.
     */
    fun drained(seconds: Long): Boolean {
        worker.shutdown()
        return runCatching { worker.awaitTermination(seconds, TimeUnit.SECONDS) }.getOrDefault(false)
    }

    private fun run(work: () -> Unit) {
        try {
            worker.execute(work)
        } catch (_: RejectedExecutionException) {
            // Closed: the project is gone.
        }
    }
}

/** What a typing session added, kept on the queue so each letter typed goes into the clip the first one made, however fast they come. */
class TypingTarget(clip: String?) {
    /** Read and written on the queue only, once the session starts. */
    @Volatile var clip: String? = clip
}
