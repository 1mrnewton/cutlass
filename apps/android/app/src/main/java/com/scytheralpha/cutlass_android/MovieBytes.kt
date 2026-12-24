package com.scytheralpha.cutlass_android

import java.io.File
import java.io.FileDescriptor
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer

/** Where a movie's bytes are: read and written at any place, each call giving the bytes it took. */
internal interface MovieSink {
    fun read(into: ByteBuffer, at: Long): Int

    fun write(from: ByteBuffer, at: Long): Int

    /** Cut it to `length` bytes; the storage of what was past them is free again. */
    fun truncate(length: Long)
}

/** The open file `descriptor` as a sink. Closing it stays with whoever opened it. */
internal class FileSink(descriptor: FileDescriptor) : MovieSink {
    private val source = FileInputStream(descriptor).channel
    private val sink = FileOutputStream(descriptor).channel

    override fun read(into: ByteBuffer, at: Long) = source.read(into, at)

    override fun write(from: ByteBuffer, at: Long) = sink.write(from, at)

    override fun truncate(length: Long) {
        sink.truncate(length)
    }
}

/**
 * Room kept aside while a movie is moved, and let go when the move fails:
 * the way back then has it to start with, however full the phone has
 * become meanwhile.
 */
internal interface Ballast {
    /** Take the room. Throws when the phone has not even that. */
    fun hold()

    fun drop()
}

/** [BALLAST] bytes in a file beside the movie. */
private class FileBallast(private val file: File) : Ballast {
    override fun hold() {
        try {
            FileOutputStream(file).use { out ->
                val block = ByteArray(64 * 1024) { it.toByte() }
                repeat((BALLAST / block.size).toInt()) { out.write(block) }
                // Written through, so the room is the file's and not only promised to it.
                out.fd.sync()
            }
        } catch (error: IOException) {
            file.delete()
            throw error
        }
    }

    override fun drop() {
        file.delete()
    }
}

/** How much of a movie is in both places while it is moved. */
internal const val MOVE_STEP = 8L * 1024 * 1024

/** How much of a movie is in both places while it is put back. */
internal const val BACK_STEP = 1024L * 1024

/** The room kept aside for the way back: two of its steps. */
internal const val BALLAST = 2 * BACK_STEP

/** The move failed and the movie could not be put back whole: neither place has all of it. */
internal class MovieLost(cause: IOException) : IOException("The movie could not be put back", cause)

/**
 * Put the whole of `movie` into the empty `sink`, whose storage has `room`
 * bytes free, and say whether it was moved. A movie that fits a second time
 * is copied, and stays. One that does not, or whose copy ran out of room, is
 * moved from its end, each step cut off `movie` once it is in `sink`, so a
 * phone with room for one movie can save it; `movie` is left empty.
 *
 * When the move fails, what was moved is put back from its end in small
 * steps, each cut off `sink` once it is back, so the way back needs no more
 * room than the phone has: a little is kept aside for its first step
 * before anything is moved. `movie` is whole again then. Only if not even
 * that can be done is `movie` deleted, as a part of it does not play, and
 * [MovieLost] thrown.
 */
internal fun putMovie(movie: File, sink: MovieSink, room: Long): Boolean {
    val size = movie.length()
    return RandomAccessFile(movie, "rw").use { file ->
        try {
            putMovie(FileSink(file.fd), size, sink, room, FileBallast(File(movie.path + ".room")))
        } catch (lost: MovieLost) {
            movie.delete()
            throw lost
        }
    }
}

/** [putMovie] between two sinks: `movie` holds `size` bytes. A movie that could not be put back is left as it is. */
internal fun putMovie(movie: MovieSink, size: Long, sink: MovieSink, room: Long, ballast: Ballast): Boolean {
    if (room >= size) {
        try {
            carry(movie, sink, 0, size)
            return false
        } catch (_: IOException) {
            // The room went to something else meanwhile, or was never the
            // movie's to take. The movie is whole: move it instead.
            sink.truncate(0)
        }
    }
    // With no room for the way back nothing is moved.
    ballast.hold()
    var end = size
    try {
        while (end > 0) {
            val start = maxOf(0, end - MOVE_STEP)
            carry(movie, sink, start, end)
            movie.truncate(start)
            end = start
        }
    } catch (error: IOException) {
        ballast.drop()
        if (takeBack(movie, sink, end, size) != end) throw MovieLost(error)
        // What the failed step left of itself.
        runCatching { sink.truncate(0) }
        throw error
    }
    ballast.drop()
    return true
}

/** How taking a movie back went. */
internal enum class TakenBack {
    /** The movie is whole in its file again and the sink is empty. */
    WHOLE,

    /** Nothing could be taken: the sink still has all of it, and the file is gone. */
    IN_SINK,

    /** Neither has all of it, and the file is gone. */
    LOST,
}

/**
 * Put a movie of `size` bytes that was moved whole into `sink` back into
 * the empty file `movie`, emptying `sink`. No part of a movie is left in
 * the file.
 */
internal fun takeMovieBack(movie: File, sink: MovieSink, size: Long): TakenBack {
    val reached = RandomAccessFile(movie, "rw").use { file -> takeBack(FileSink(file.fd), sink, 0, size) }
    if (reached == 0L) return TakenBack.WHOLE
    movie.delete()
    return if (reached == size) TakenBack.IN_SINK else TakenBack.LOST
}

/**
 * Carry the bytes from `from` up to `size` back from `sink` to `movie`,
 * from the end, cutting each step off `sink` once `movie` has it: the room
 * a step takes is given back before the next. `movie` has a gap until the
 * last step. Gives how far down it came: `from` when all of it is back,
 * `size` when nothing was cut off `sink`.
 */
internal fun takeBack(movie: MovieSink, sink: MovieSink, from: Long, size: Long): Long {
    var top = size
    while (top > from) {
        val low = maxOf(from, top - BACK_STEP)
        if (!tried { carry(sink, movie, low, top) }) return top
        // Not cut, the step is in both, and the next one finds less room.
        tried { sink.truncate(low) }
        top = low
    }
    return top
}

/** Do `work`, again a few times when it fails: room on a full phone comes and goes. */
private fun tried(work: () -> Unit): Boolean {
    repeat(BACK_TRIES) { again ->
        if (again > 0) Thread.sleep(BACK_WAIT_MS)
        try {
            work()
            return true
        } catch (_: IOException) {
        }
    }
    return false
}

private const val BACK_TRIES = 4
private const val BACK_WAIT_MS = 100L

/** Write the bytes from `start` up to `end` of `source` at the same place in `sink`. */
private fun carry(source: MovieSink, sink: MovieSink, start: Long, end: Long) {
    val buffer = ByteBuffer.allocateDirect(BACK_STEP.toInt())
    var at = start
    while (at < end) {
        buffer.clear().limit(minOf(buffer.capacity().toLong(), end - at).toInt())
        if (source.read(buffer, at) <= 0) throw IOException("The movie ended early")
        buffer.flip()
        while (buffer.hasRemaining()) at += sink.write(buffer, at)
    }
}
