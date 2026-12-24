package com.scytheralpha.cutlass_android

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.lang.reflect.Proxy
import java.nio.file.Files
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.cutlass_ffi_bindings.EditorInterface

/**
 * A picked item's scratch copy is moved into the project, not copied a
 * second time, and is written out in large pieces.
 */
class ImportOnceTest {
    private val folder = Files.createTempDirectory("import-once").toFile()
    private val resources = File(folder, "Resources").apply { mkdirs() }

    /** The calls Rust got, in order: the three an import can make. */
    private val calls = ArrayList<String>()

    /** An editor that hands out `place` (or refuses when null) and takes either import. */
    private fun editor(place: (String) -> String?): EditorInterface =
        Proxy.newProxyInstance(javaClass.classLoader, arrayOf(EditorInterface::class.java)) { _, method, arguments ->
            when (method.name) {
                "libraryDestination" -> place(arguments[0] as String) ?: throw IllegalStateException("the file has no name")
                "importInPlace" -> "mat-1".also { calls += "in place ${arguments[0]}" }
                "import" -> "mat-1".also { calls += "copy ${arguments[0]}" }
                else -> throw AssertionError("not expected: ${method.name}")
            }
        } as EditorInterface

    private fun scratch(name: String, bytes: ByteArray): File =
        File(File(folder, "scratch").apply { mkdirs() }, name).apply { writeBytes(bytes) }

    private fun inode(file: File): Any = Files.getAttribute(file.toPath(), "unix:ino")

    @Test
    fun the_scratch_copy_is_moved_into_the_project_and_imported_where_it_lies() {
        val bytes = ByteArray(300_000) { it.toByte() }
        val file = scratch("clip.mp4", bytes)
        val was = inode(file)
        val place = File(resources, "clip.mp4")

        val material = editor { place.path }.importMoved(file)

        assertEquals("mat-1", material)
        assertEquals("imported in place, with no copy", listOf("in place ${place.path}"), calls)
        assertFalse("the scratch copy is gone", file.exists())
        assertArrayEquals(bytes, place.readBytes())
        assertEquals("the same file, moved: nothing was written again", was, inode(place))
    }

    @Test
    fun a_name_rust_gives_no_place_for_is_imported_by_copy() {
        val file = scratch(".hidden.mp4", byteArrayOf(1, 2, 3))
        editor { null }.importMoved(file)
        assertEquals(listOf("copy ${file.path}"), calls)
        assertTrue("left for the copy to read", file.exists())
    }

    @Test
    fun a_place_taken_in_between_is_not_written_over() {
        val file = scratch("clip.mp4", byteArrayOf(1, 2, 3))
        val place = File(resources, "clip.mp4").apply { writeBytes(byteArrayOf(9)) }
        editor { place.path }.importMoved(file)
        assertEquals(listOf("copy ${file.path}"), calls)
        assertArrayEquals("the file already there is untouched", byteArrayOf(9), place.readBytes())
        assertTrue(file.exists())
    }

    @Test
    fun a_place_whose_folder_is_missing_is_imported_by_copy() {
        val file = scratch("clip.mp4", byteArrayOf(1, 2, 3))
        editor { File(folder, "gone/clip.mp4").path }.importMoved(file)
        assertEquals(listOf("copy ${file.path}"), calls)
        assertTrue(file.exists())
    }

    @Test
    fun a_file_for_a_clip_or_a_template_place_is_handed_over_from_inside_the_project() {
        val file = scratch("clip.mp4", byteArrayOf(1, 2, 3))
        val was = inode(file)
        val place = File(resources, "clip.mp4")
        assertEquals("done", editor { place.path }.movedIn(file) { path -> "done".also { calls += path } })
        assertEquals(listOf(place.path), calls)
        assertFalse(file.exists())
        assertEquals("the same file, moved", was, inode(place))
    }

    @Test
    fun a_file_rust_refuses_is_not_left_in_the_project() {
        val file = scratch("notes.mp4", byteArrayOf(1, 2, 3))
        val place = File(resources, "notes.mp4")
        val refused = runCatching {
            editor { place.path }.movedIn(file) { throw IllegalStateException("not a movie") }
        }
        assertEquals("not a movie", refused.exceptionOrNull()?.message)
        assertFalse(place.exists())
    }

    @Test
    fun a_file_that_cannot_be_moved_is_handed_over_where_it_is() {
        val file = scratch(".hidden.mp4", byteArrayOf(1, 2, 3))
        editor { null }.movedIn(file) { path -> calls += path }
        assertEquals(listOf(file.path), calls)
        assertTrue("left for the copy to read", file.exists())
    }

    @Test
    fun a_picked_item_is_written_out_in_megabyte_pieces() {
        // 4 MiB: 512 reads and 512 writes at the 8 KiB default.
        val bytes = ByteArray(4 shl 20) { (it * 31).toByte() }
        var reads = 0
        var writes = 0
        val source = object : InputStream() {
            private val inner = ByteArrayInputStream(bytes)
            override fun read(): Int = inner.read()
            override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                reads += 1
                return inner.read(buffer, offset, length)
            }
        }
        val kept = ByteArrayOutputStream()
        val sink = object : OutputStream() {
            override fun write(byte: Int) = kept.write(byte)
            override fun write(buffer: ByteArray, offset: Int, length: Int) {
                writes += 1
                kept.write(buffer, offset, length)
            }
        }
        assertEquals(bytes.size.toLong(), pour(source, sink))
        assertArrayEquals(bytes, kept.toByteArray())
        assertEquals("one write a MiB", 4, writes)
        // One more read finds the end.
        assertEquals(5, reads)
    }

    @Test
    fun a_pour_with_a_most_stops_there_and_a_shorter_source_is_poured_whole() {
        val bytes = ByteArray(3 * POUR_BUFFER + 7) { (it % 251).toByte() }
        for (most in listOf(0L, 1L, 5L, POUR_BUFFER.toLong(), POUR_BUFFER + 1L, bytes.size.toLong(), bytes.size + 9L)) {
            val kept = ByteArrayOutputStream()
            val wanted = minOf(most, bytes.size.toLong())
            assertEquals("most $most", wanted, pour(ByteArrayInputStream(bytes), kept, most))
            assertArrayEquals("most $most", bytes.copyOf(wanted.toInt()), kept.toByteArray())
        }
    }
}
