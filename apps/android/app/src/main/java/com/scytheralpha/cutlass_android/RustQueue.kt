package com.scytheralpha.cutlass_android

import android.os.Handler
import android.os.Looper
import android.os.Process
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import uniffi.cutlass_ffi_bindings.Editor

/**
 * The one road from the main thread to the Rust editor.
 *
 * Rust answers on its editor thread, which also steps playback, so a call
 * made on the main thread waited behind a frame being drawn and the screen
 * stuttered. The screens send their calls here instead. One thread runs
 * them in the order they were sent, so a read sent after an edit sees it,
 * and hands each answer back on the main thread in that same order.
 */
class RustQueue(val editor: Editor) {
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
    fun <T> send(work: (Editor) -> T, then: (Result<T>) -> Unit) {
        run {
            val answer = runCatching { work(editor) }
            main.post { then(answer) }
        }
    }

    /** Run `work` after every call sent before it; nothing waits for it, and a refusal is dropped. */
    fun post(work: (Editor) -> Unit) {
        run { runCatching { work(editor) } }
    }

    /**
     * Run `work` after every call sent before it and wait here for its
     * answer. Only for the few calls whose caller needs the answer at once
     * (a gesture deciding whether it takes hold) and only while nothing long
     * is queued; never from the queue's own thread.
     */
    fun <T> await(work: (Editor) -> T): Result<T> = try {
        worker.submit(Callable { runCatching { work(editor) } }).get()
    } catch (error: Exception) {
        Result.failure(error)
    }

    /** Stop taking calls; those already sent still run. */
    fun close() {
        worker.shutdown()
    }

    private fun run(work: () -> Unit) {
        try {
            worker.execute(work)
        } catch (_: RejectedExecutionException) {
            // Closed: the project is gone.
        }
    }
}
