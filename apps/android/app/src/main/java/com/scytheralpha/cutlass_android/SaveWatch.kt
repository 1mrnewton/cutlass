package com.scytheralpha.cutlass_android

import android.os.Handler
import android.os.Looper
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import uniffi.cutlass_ffi_bindings.EditorInterface

/**
 * Asks Rust how a project's saves went, on a thread of its own.
 *
 * The question waits until the save is written, and a nearly full phone
 * writes slowly before it refuses. Asked on the road every seek and edit
 * takes ([RustQueue]), that wait held the whole editor.
 */
class SaveWatch {
    private val worker: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "cutlass-saved") }
    private val main = Handler(Looper.getMainLooper())

    /**
     * Wait for the saves `editor` was asked for so far, then give a failed
     * one to `failed` on the main thread. A good save says nothing.
     */
    fun look(editor: EditorInterface, failed: (Throwable) -> Unit) {
        try {
            worker.execute {
                runCatching { editor.settle() }.onFailure { error -> main.post { failed(error.rustError) } }
            }
        } catch (_: RejectedExecutionException) {
            // Closed: the screen that left asks for itself.
        }
    }

    /**
     * Take no more questions and wait for the one being answered, for at
     * most `seconds`. Never on the main thread. False when it still waits.
     */
    fun drained(seconds: Long): Boolean {
        worker.shutdown()
        return runCatching { worker.awaitTermination(seconds, TimeUnit.SECONDS) }.getOrDefault(false)
    }
}
