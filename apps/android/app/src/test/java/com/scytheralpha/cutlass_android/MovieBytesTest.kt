package com.scytheralpha.cutlass_android

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.util.BitSet
import kotlin.random.Random
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** A finished movie is saved with room for one of it, and is not lost by a save that fails. */
class MovieBytesTest {
    private val folder = File(System.getProperty("java.io.tmpdir"), "movie-${System.nanoTime()}").apply { mkdirs() }
    private val movie = File(folder, "Film.mp4")
    private val saved = File(folder, "Saved.mp4")

    @After
    fun close() {
        folder.deleteRecursively()
    }

    /**
     * A phone with `free` bytes left beside the movie. Every byte written
     * to the movie's file, to the saved one or kept aside comes out of
     * them, on the way there and on the way back, and a byte cut off
     * either file goes back in. A gap in a file takes no room.
     */
    private inner class Phone(var free: Long) : AutoCloseable {
        /** The most the phone held past where it began. */
        var most = 0L
        private val began = free
        val film = Stored(movie, movie.length())
        val movies = Stored(saved, 0)

        /** Called before each write to the saved movie, with the bytes written there so far. */
        var beforeSaving: (Long) -> Unit = {}

        /** Whether the saved movie can be read back. */
        var readsBack = true

        val aside = Aside()

        /** The room kept aside for the way back. */
        inner class Aside : Ballast {
            var held = false

            override fun hold() {
                take(BALLAST)
                held = true
            }

            override fun drop() {
                if (held) free += BALLAST
                held = false
            }
        }

        private fun take(bytes: Long) {
            if (bytes > free) throw IOException("No space left on device")
            free -= bytes
            most = maxOf(most, began - free)
        }

        inner class Stored(target: File, filled: Long) : MovieSink, AutoCloseable {
            private val file = RandomAccessFile(target, "rw")
            private val sink = FileSink(file.fd)
            private val written = BitSet().apply { set(0, filled.toInt()) }
            var wrote = 0L

            override fun read(into: ByteBuffer, at: Long): Int {
                if (this === movies && !readsBack) throw IOException("gone")
                return sink.read(into, at)
            }

            override fun write(from: ByteBuffer, at: Long): Int {
                if (this === movies) beforeSaving(wrote)
                val to = at.toInt() + from.remaining()
                take((to - at.toInt() - written.get(at.toInt(), to).cardinality()).toLong())
                written.set(at.toInt(), to)
                return sink.write(from, at).also { wrote += it }
            }

            override fun truncate(length: Long) {
                val past = written.get(length.toInt(), maxOf(length.toInt(), written.length()))
                free += past.cardinality()
                written.clear(length.toInt(), maxOf(length.toInt(), written.length()))
                sink.truncate(length)
            }

            override fun close() = file.close()
        }

        fun put(room: Long = free): Boolean = putMovie(film, movie.length(), movies, room, aside)

        override fun close() {
            film.close()
            movies.close()
        }
    }

    private fun film(size: Long): ByteArray = Random(7).nextBytes(size.toInt()).also { movie.writeBytes(it) }

    @Test
    fun with_room_for_two_the_movie_is_copied_and_stays() {
        val bytes = film(3 * MOVE_STEP + 5)
        Phone(free = bytes.size + 1L).use { assertFalse(it.put()) }
        assertArrayEquals(bytes, saved.readBytes())
        assertArrayEquals(bytes, movie.readBytes())
    }

    /** No more than its own size free is room enough to copy: nothing is risked for a movie that fits. */
    @Test
    fun a_movie_that_just_fits_is_copied_too() {
        val bytes = film(2 * MOVE_STEP + 5)
        Phone(free = bytes.size.toLong()).use { assertFalse(it.put()) }
        assertArrayEquals(bytes, saved.readBytes())
        assertArrayEquals(bytes, movie.readBytes())
    }

    @Test
    fun with_room_for_one_the_movie_is_moved_in_steps() {
        for (size in listOf(3 * MOVE_STEP + 5, 2 * MOVE_STEP, 1L)) {
            saved.delete()
            val bytes = film(size)
            Phone(free = minOf(size, MOVE_STEP) + BALLAST).use { phone ->
                assertTrue(phone.put(room = minOf(phone.free, size - 1)))
                assertTrue("held ${phone.most} bytes past the movie's $size", phone.most <= MOVE_STEP + BALLAST)
                assertFalse("the room kept aside was let go", phone.aside.held)
            }
            assertArrayEquals(bytes, saved.readBytes())
            assertEquals(0L, movie.length())
        }
    }

    /**
     * Another app fills the phone to the last byte after part of the movie
     * has moved. The way back has only the room kept aside and what each
     * step gives back, and the movie is whole again.
     */
    @Test
    fun a_move_that_fails_on_a_full_phone_puts_the_movie_back() {
        val bytes = film(5 * MOVE_STEP + 5)
        Phone(free = MOVE_STEP + BALLAST + 1000).use { phone ->
            phone.beforeSaving = { wrote -> if (wrote >= 3 * MOVE_STEP + 5) phone.free = 0 }
            val error = assertThrows(IOException::class.java) { phone.put() }
            assertFalse("the movie was given up", error is MovieLost)
            assertEquals("the saved part was left", 0L, saved.length())
        }
        assertArrayEquals(bytes, movie.readBytes())
    }

    /** The same when the phone fills in the middle of a step. */
    @Test
    fun a_move_that_fails_inside_a_step_puts_the_movie_back() {
        val bytes = film(3 * MOVE_STEP + 5)
        Phone(free = MOVE_STEP + BALLAST).use { phone ->
            phone.beforeSaving = { wrote -> if (wrote >= MOVE_STEP + 3 * BACK_STEP) phone.free = 0 }
            assertThrows(IOException::class.java) { phone.put() }
            assertEquals(0L, saved.length())
        }
        assertArrayEquals(bytes, movie.readBytes())
    }

    /** A copy that runs out of room, the room having gone elsewhere, turns into a move. */
    @Test
    fun a_copy_that_runs_out_of_room_is_moved_instead() {
        val bytes = film(3 * MOVE_STEP + 5)
        Phone(free = bytes.size + 100L).use { phone ->
            var taken = false
            phone.beforeSaving = { wrote ->
                if (!taken && wrote >= MOVE_STEP) {
                    taken = true
                    // With what the copy has written given back, a step's room and the room kept aside.
                    phone.free = MOVE_STEP + BALLAST - wrote
                }
            }
            assertTrue(phone.put())
        }
        assertArrayEquals(bytes, saved.readBytes())
        assertEquals(0L, movie.length())
    }

    /** With no room even to keep aside for the way back, nothing is moved. */
    @Test
    fun nothing_is_moved_without_room_for_the_way_back() {
        val bytes = film(2 * MOVE_STEP)
        Phone(free = BALLAST - 1).use { phone ->
            assertThrows(IOException::class.java) { phone.put() }
            assertEquals(0L, phone.movies.wrote)
        }
        assertArrayEquals(bytes, movie.readBytes())
    }

    @Test
    fun a_movie_that_cannot_be_put_back_is_not_left_in_part() {
        film(3 * MOVE_STEP + 5)
        Phone(free = MOVE_STEP + BALLAST).use { phone ->
            phone.readsBack = false
            phone.beforeSaving = { wrote -> if (wrote >= 2 * MOVE_STEP) phone.free = 0 }
            assertThrows(MovieLost::class.java) { phone.put() }
        }
    }

    /** Through the file, as the app calls it, the part is removed, with the room kept aside. */
    @Test
    fun a_movie_file_that_cannot_be_put_back_is_removed() {
        film(3 * MOVE_STEP + 5)
        val gone = object : MovieSink {
            override fun read(into: ByteBuffer, at: Long): Int = throw IOException("gone")

            override fun write(from: ByteBuffer, at: Long): Int {
                if (at < 2 * MOVE_STEP) throw IOException("No space left on device")
                return from.remaining().also { from.position(from.limit()) }
            }

            override fun truncate(length: Long) = Unit
        }
        assertThrows(MovieLost::class.java) { putMovie(movie, gone, room = 0) }
        assertFalse(movie.exists())
        assertFalse("the room kept aside was left", File(movie.path + ".room").exists())
    }

    /** A movie moved whole and then not wanted there comes back, on a phone with room for one. */
    @Test
    fun a_movie_moved_whole_is_taken_back() {
        val bytes = film(3 * MOVE_STEP + 5)
        Phone(free = MOVE_STEP + BALLAST).use { phone ->
            assertTrue(phone.put())
            assertEquals(0L, takeBack(phone.film, phone.movies, 0, bytes.size.toLong()))
            assertTrue("held ${phone.most} bytes past the movie", phone.most <= MOVE_STEP + BALLAST)
        }
        assertArrayEquals(bytes, movie.readBytes())
        assertEquals(0L, saved.length())
    }

    /** Taking back that cannot begin leaves the saved movie whole, and says so. */
    @Test
    fun a_movie_that_cannot_be_taken_back_stays_where_it_is_whole() {
        val bytes = film(2 * MOVE_STEP + 5)
        Phone(free = MOVE_STEP + BALLAST).use { phone ->
            assertTrue(phone.put())
            phone.readsBack = false
            assertEquals(TakenBack.IN_SINK, takeMovieBack(movie, phone.movies, bytes.size.toLong()))
        }
        assertArrayEquals(bytes, saved.readBytes())
        assertFalse(movie.exists())
    }
}
