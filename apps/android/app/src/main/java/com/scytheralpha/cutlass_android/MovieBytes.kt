package com.scytheralpha.cutlass_android

import java.io.File
import java.io.FileDescriptor
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer

/** What a finished movie is put into: read and written at any place, each call giving the bytes it took. */
internal interface MovieSink {
    fun read(into: ByteBuffer, at: Long): Int

    fun write(from: ByteBuffer, at: Long): Int
}

/** The open file `descriptor` as a sink. Closing it stays with whoever opened it. */
internal class FileSink(descriptor: FileDescriptor) : MovieSink {
    private val source = FileInputStream(descriptor).channel
    private val sink = FileOutputStream(descriptor).channel

    override fun read(into: ByteBuffer, at: Long) = source.read(into, at)

    override fun write(from: ByteBuffer, at: Long) = sink.write(from, at)
}

/** How much of a movie is in both places while it is moved. */
internal const val MOVE_STEP = 8L * 1024 * 1024

/** What is left free beside a copy, for the rest of the phone. */
internal const val COPY_SPARE = 64L * 1024 * 1024

/**
 * Put the whole of `movie` into the empty `sink`, whose storage has `room`
 * bytes free. With room for a second one the movie is copied, and stays. With
 * less it is moved from its end, each step cut off `movie` once it is in
 * `sink`, so a phone with room for one movie can save it; `movie` is left
 * empty.
 *
 * When that fails what was moved is put back, and `movie` is whole again. If
 * not even that can be done `movie` is deleted, as a part of it does not play.
 */
internal fun putMovie(movie: File, sink: MovieSink, room: Long) {
    val size = movie.length()
    RandomAccessFile(movie, "rw").use { file ->
        val source = FileSink(file.fd)
        if (room >= size + COPY_SPARE) {
            carry(source, sink, 0, size)
            return
        }
        var end = size
        try {
            while (end > 0) {
                val start = maxOf(0, end - MOVE_STEP)
                carry(source, sink, start, end)
                file.setLength(start)
                end = start
            }
        } catch (error: IOException) {
            runCatching { carry(sink, source, end, size) }.onFailure { movie.delete() }
            throw error
        }
    }
}

/** Write the bytes from `start` up to `end` of `source` at the same place in `sink`. */
private fun carry(source: MovieSink, sink: MovieSink, start: Long, end: Long) {
    val buffer = ByteBuffer.allocateDirect(1024 * 1024)
    var at = start
    while (at < end) {
        buffer.clear().limit(minOf(buffer.capacity().toLong(), end - at).toInt())
        if (source.read(buffer, at) <= 0) throw IOException("The movie ended early")
        buffer.flip()
        while (buffer.hasRemaining()) at += sink.write(buffer, at)
    }
}
