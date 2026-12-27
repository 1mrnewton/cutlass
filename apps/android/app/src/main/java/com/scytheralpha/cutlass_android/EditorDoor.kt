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

    /** The projects open through this door. */
    val projects = OpenProjects()

    companion object {
        /** The app's one door. */
        val shared = EditorDoor()
    }
}

/**
 * The projects open now, by folder. Each editor holds the whole project
 * and saves it whole, so a project open in two editors at once is saved by
 * each over the other's edits: the second is refused. An editor's close
 * and the next open are in order on the door's thread, so a project opened
 * again after its screen left is never refused.
 */
class OpenProjects {
    private val open = HashSet<String>()

    /** Take `project` for an editor. False when one has it: do not open it. */
    @Synchronized
    fun take(project: String): Boolean = open.add(project)

    /** The editor that took `project` has closed, or never opened. */
    @Synchronized
    fun leave(project: String) {
        open.remove(project)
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
