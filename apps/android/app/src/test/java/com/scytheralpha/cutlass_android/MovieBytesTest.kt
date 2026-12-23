package com.scytheralpha.cutlass_android

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import kotlin.random.Random
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** A finished movie is saved with room for one of it, and is never lost by a save that fails. */
class MovieBytesTest {
    private val folder = File(System.getProperty("java.io.tmpdir"), "movie-${System.nanoTime()}").apply { mkdirs() }
    private val movie = File(folder, "Film.mp4")
    private val saved = File(folder, "Saved.mp4")

    @After
    fun close() {
        folder.deleteRecursively()
    }

    /** A phone that holds `size` bytes, the movie among them. */
    private inner class Phone(private val size: Long, private val readsBack: Boolean = true) : MovieSink, AutoCloseable {
        private val file = RandomAccessFile(saved, "rw")
        private val sink = FileSink(file.fd)
        private var written = 0L
        var most = movie.length()

        val room get() = size - movie.length() - written

        override fun read(into: ByteBuffer, at: Long): Int {
            if (!readsBack) throw IOException("gone")
            return sink.read(into, at)
        }

        override fun write(from: ByteBuffer, at: Long): Int {
            if (from.remaining() > room) throw IOException("No space left on device")
            return sink.write(from, at).also {
                written += it
                most = maxOf(most, movie.length() + written)
            }
        }

        override fun close() = file.close()
    }

    private fun film(size: Long): ByteArray = Random(7).nextBytes(size.toInt()).also { movie.writeBytes(it) }

    @Test
    fun with_room_for_two_the_movie_is_copied_and_stays() {
        val bytes = film(3 * MOVE_STEP + 5)
        Phone(size = 2L * bytes.size + COPY_SPARE).use { putMovie(movie, it, it.room) }
        assertArrayEquals(bytes, saved.readBytes())
        assertArrayEquals(bytes, movie.readBytes())
    }

    @Test
    fun with_room_for_one_the_movie_is_moved_in_steps() {
        for (size in listOf(3 * MOVE_STEP + 5, 2 * MOVE_STEP, 1L)) {
            saved.delete()
            val bytes = film(size)
            val phone = Phone(size = size + MOVE_STEP)
            phone.use { putMovie(movie, it, it.room) }
            assertArrayEquals(bytes, saved.readBytes())
            assertEquals(0L, movie.length())
            assertTrue("held ${phone.most} bytes for $size", phone.most <= size + MOVE_STEP)
        }
    }

    @Test
    fun a_move_that_fails_puts_the_movie_back() {
        val bytes = film(3 * MOVE_STEP + 5)
        // Another app fills the phone after the first steps.
        Phone(size = bytes.size + MOVE_STEP).use { phone ->
            val full = object : MovieSink by phone {
                private var left = 2 * MOVE_STEP + 100
                override fun write(from: ByteBuffer, at: Long): Int {
                    left -= from.remaining()
                    if (left < 0) throw IOException("No space left on device")
                    return phone.write(from, at)
                }
            }
            assertThrows(IOException::class.java) { putMovie(movie, full, phone.room) }
        }
        assertArrayEquals(bytes, movie.readBytes())
    }

    @Test
    fun a_movie_that_cannot_be_put_back_is_not_left_in_part() {
        val bytes = film(3 * MOVE_STEP + 5)
        Phone(size = bytes.size + MOVE_STEP, readsBack = false).use { phone ->
            val full = object : MovieSink by phone {
                override fun write(from: ByteBuffer, at: Long): Int {
                    if (at < 2 * MOVE_STEP) throw IOException("No space left on device")
                    return phone.write(from, at)
                }
            }
            assertThrows(IOException::class.java) { putMovie(movie, full, phone.room) }
        }
        assertFalse(movie.exists())
    }
}
