package com.scytheralpha.cutlass_android

/**
 * Lets a long job save the project only while its editor screen is there.
 *
 * A job (an AI tool, captions, speech) runs on a thread of its own, holds
 * the editor it started in, and saves when it ends. Once that screen has
 * left, the project may be open again in a new editor and changed there;
 * the old editor still holds the project as it was, and its save would
 * write that over the newer edits. So the screen shuts the gate as it
 * leaves, and a save asked for after that is refused.
 *
 * A save already being written when the gate shuts is finished first, so
 * the project opened next reads it: the two never overlap.
 */
class SaveGate {
    private var shut = false

    /** Whether the screen has left. */
    val isShut: Boolean @Synchronized get() = shut

    /** Run `write`, or throw [Left], writing nothing, when the screen has left. */
    @Synchronized
    fun <T> save(write: () -> T): T {
        if (shut) throw Left()
        return write()
    }

    /** The screen left: refuse every save from now on, after one being written ends. */
    @Synchronized
    fun shut() {
        shut = true
    }

    /** A save refused because its editor screen had left. */
    class Left : IllegalStateException("the project is closed")
}
