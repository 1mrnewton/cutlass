package com.scytheralpha.cutlass_android

import java.io.File
import java.util.UUID
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** What a run of the app that was ended leaves in the cache goes at the next start. */
class ScratchTest {
    private val cache = File(System.getProperty("java.io.tmpdir"), "scratch-${System.nanoTime()}").apply { mkdirs() }

    @After
    fun close() {
        cache.deleteRecursively()
    }

    private fun file(path: String): File = File(cache, path).apply {
        parentFile?.mkdirs()
        writeText("bytes")
    }

    private fun names(): Set<String> = cache.list().orEmpty().toSet()

    @Test
    fun copies_and_movies_cut_short_go_once_a_run_and_nothing_else_does() {
        file("${UUID.randomUUID()}/holiday.mp4")
        file("cover-pick/cover.jpg")
        file("exports/.Film.mp4.part")
        // Not the app's own to remove: Android's and the libraries'.
        file("image_cache/a.png")
        file("1-1-1-1-1/a.png")
        file("notes.txt")
        val others = setOf("image_cache", "1-1-1-1-1", "notes.txt")

        Scratch.sweep(cache)
        val until = System.currentTimeMillis() + 10_000
        while (names() != others && System.currentTimeMillis() < until) Thread.sleep(10)
        assertEquals(others, names())

        // A second screen of the same run leaves the files now in use alone.
        val pick = file("${UUID.randomUUID()}/second.mp4")
        Scratch.sweep(cache)
        Thread.sleep(200)
        assertTrue(pick.exists())
    }

    @Test
    fun an_empty_or_missing_cache_has_nothing_to_remove() {
        assertEquals(emptyList<File>(), Scratch.left(cache))
        assertEquals(emptyList<File>(), Scratch.left(File(cache, "missing")))
    }
}
