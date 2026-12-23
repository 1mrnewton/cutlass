package com.scytheralpha.cutlass_android

import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.asCoroutineDispatcher

/**
 * Projects open and close here, one after another on a thread of their
 * own.
 *
 * A Rust editor holds a thread, a sound stream, decoders and pictures, and
 * closing it waits for its thread, so it is neither left for the garbage
 * collector, which does not see that memory, nor closed on the main
 * thread. A project also opens only after every project left before it has
 * closed: the edits still on their way to the old editor are saved first,
 * and the project opened again reads them.
 */
class EditorDoor(private val thread: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "cutlass-door") }) {
    /** Where a project opens: after everything left before it has closed. */
    val opens: CoroutineDispatcher = thread.asCoroutineDispatcher()

    /** Run `close` for a screen that left, after every close and open asked for before it. */
    fun leave(close: () -> Unit) {
        thread.execute { runCatching(close) }
    }

    companion object {
        /** The app's one door. */
        val shared = EditorDoor()
    }
}

/**
 * What a screen holds open, from the thread that opens it to the screen
 * leaving. Whichever comes first, the opening or the leaving, the thing is
 * handed to exactly one of them to close: a project that finishes opening
 * after its screen has left is not kept open with nobody to close it.
 */
class Held<T : Any> {
    private var held: T? = null
    private var left = false

    /** Keep `opened` for the screen. False when the screen has left: the caller closes it. */
    @Synchronized
    fun keep(opened: T): Boolean {
        if (left) return false
        held = opened
        return true
    }

    /** The screen left: what was kept, for the caller to close, and nothing is kept from now on. */
    @Synchronized
    fun leave(): T? {
        left = true
        return held.also { held = null }
    }

    /** Whether the screen has left. */
    val hasLeft: Boolean @Synchronized get() = left
}
