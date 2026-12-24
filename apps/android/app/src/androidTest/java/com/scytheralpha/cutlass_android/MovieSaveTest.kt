package com.scytheralpha.cutlass_android

import android.content.ContentValues
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import kotlin.random.Random
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/**
 * A movie moved into Movies, on a phone with no room for two, is not lost
 * when the save fails after all: it comes back whole out of the real
 * Movies entry, to be shared.
 */
@RunWith(AndroidJUnit4::class)
class MovieSaveTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val folder = File(target.cacheDir, "exports/save-${System.nanoTime()}")
    private val movie = File(folder, "Kept film.mp4")
    private val entries = mutableListOf<Uri>()

    @Before
    fun prepare() {
        folder.mkdirs()
    }

    @After
    fun close() {
        folder.deleteRecursively()
        for (entry in entries) runCatching { target.contentResolver.delete(entry, null, null) }
    }

    private fun film(size: Long): ByteArray = Random(11).nextBytes(size.toInt()).also { movie.writeBytes(it) }

    private fun exists(entry: Uri): Boolean =
        runCatching { target.contentResolver.openFileDescriptor(entry, "r")?.close() }.isSuccess

    @Test
    fun a_movie_moved_and_then_not_published_comes_back_whole() {
        val bytes = film(2 * MOVE_STEP + 4321)
        val saved = saveExportToMediaStore(target, movie, room = 0) { entry ->
            entries += entry
            assertEquals("moved, not copied", 0L, movie.length())
            throw IllegalStateException("Movies did not answer")
        }
        assertEquals(ExportSheetSave.Failed, saved)
        assertArrayEquals(bytes, movie.readBytes())
        assertFalse("the emptied entry was left in Movies", exists(entries.single()))
    }

    @Test
    fun a_move_into_movies_that_fails_part_way_comes_back_whole() {
        val bytes = film(3 * MOVE_STEP + 4321)
        val resolver = target.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Video.Media.DISPLAY_NAME, movie.name)
            put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
            put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Cutlass")
            put(MediaStore.Video.Media.IS_PENDING, 1)
        }
        val entry = resolver.insert(MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY), values)!!
        entries += entry
        resolver.openFileDescriptor(entry, "rw")!!.use { opened ->
            val real = FileSink(opened.fileDescriptor)
            var wrote = 0L
            // The phone fills in the middle of the third step.
            val filling = object : MovieSink by real {
                override fun write(from: ByteBuffer, at: Long): Int {
                    if (wrote >= 2 * MOVE_STEP + BACK_STEP) throw IOException("No space left on device")
                    return real.write(from, at).also { wrote += it }
                }
            }
            val error = assertThrows(IOException::class.java) { putMovie(movie, filling, room = 0) }
            assertFalse("the movie was given up", error is MovieLost)
            assertTrue("part of the movie had moved", wrote >= 2 * MOVE_STEP)
            assertEquals("the part in Movies was left", 0L, opened.statSize)
        }
        assertArrayEquals(bytes, movie.readBytes())
        assertFalse("the room kept aside was left", File(movie.path + ".room").exists())
    }
}
