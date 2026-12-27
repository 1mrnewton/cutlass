package com.scytheralpha.cutlass_android

import android.net.Uri
import androidx.core.content.FileProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.charset.Charset
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * A picked subtitle file keeps its letters however it was saved. The app
 * used to read every file as UTF-8: one saved by an older Windows tool
 * came in with a mark in place of each accented letter, and one in UTF-16
 * was refused as not a subtitle file.
 */
@RunWith(AndroidJUnit4::class)
class SubtitleFileTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val folder = File(target.cacheDir, "exports/subtitles-${System.nanoTime()}")
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        Places.set(target)
        folder.mkdirs()
        project = createProject(Places.root)
        onMain { model = EditorModel(project, scope) }
        waitFor("the project opens") { !read { model.isOpening } }
    }

    @After
    fun close() {
        if (::model.isInitialized) onMain { model.close() }
        scope.cancel()
        folder.deleteRecursively()
        if (::project.isInitialized) runCatching { deleteProject(Places.root, project) }
    }

    private fun onMain(work: () -> Unit) = instrumentation.runOnMainSync(work)

    private fun <T> read(value: () -> T): T {
        var read: T? = null
        onMain { read = value() }
        @Suppress("UNCHECKED_CAST")
        return read as T
    }

    private fun waitFor(what: String, seconds: Int = 60, met: () -> Boolean) {
        val until = System.nanoTime() + seconds * 1_000_000_000L
        while (!met()) {
            assertTrue(what, System.nanoTime() < until)
            Thread.sleep(50)
        }
    }

    /** Pick `bytes` saved as `name`, as the system's picker hands a file over, and wait for it to be taken in. */
    private fun pick(name: String, bytes: ByteArray) {
        val file = File(folder, name).apply { writeBytes(bytes) }
        val uri: Uri = FileProvider.getUriForFile(target, "${target.packageName}.files", file)
        onMain { model.importCaptions(target, uri) }
        waitFor("the file is taken in") { !read { model.isImporting } }
        waitFor("the captions are in, or a reason is said") {
            read { model.notice != null || model.lanes.any { it.clips.isNotEmpty() } }
        }
    }

    /** Undo, and wait for it. */
    private fun undo() {
        var done = false
        onMain {
            model.undo()
            model.afterSent { done = true }
        }
        waitFor("the undo lands") { read { done } }
        assertEquals(emptyList<String>(), captions())
    }

    /** What the captions in the project say. */
    private fun captions(): List<String> {
        var words: Result<List<String>>? = null
        onMain {
            val clips = model.lanes.flatMap { it.clips }.map { it.id }
            model.ask({ editor -> clips.mapNotNull { editor.text(it)?.content } }) { words = it }
        }
        waitFor("the captions are read") { read { words } != null }
        return words!!.getOrThrow()
    }

    private val srt = "1\r\n00:00:00,000 --> 00:00:01,000\r\nCaf\u00e9 d\u00e9j\u00e0 \u201cvu\u201d\r\n"
    private val said = listOf("Caf\u00e9 d\u00e9j\u00e0 \u201cvu\u201d")

    @Test
    fun a_file_saved_in_windows_1252_keeps_its_accents_and_quotes() {
        pick("old.srt", srt.toByteArray(Charset.forName("windows-1252")))
        assertEquals(null, read { model.notice?.text })
        assertEquals(said, captions())
    }

    @Test
    fun a_file_saved_in_utf_16_is_taken_with_and_without_its_mark() {
        pick("wide.srt", byteArrayOf(0xff.toByte(), 0xfe.toByte()) + srt.toByteArray(Charsets.UTF_16LE))
        assertEquals(null, read { model.notice?.text })
        assertEquals(said, captions())
        undo()
        pick("wide-be.srt", srt.toByteArray(Charsets.UTF_16BE))
        assertEquals(null, read { model.notice?.text })
        assertEquals(said, captions())
    }

    @Test
    fun a_utf_8_file_reads_as_before_and_a_lyrics_file_is_told_by_its_ending() {
        pick("new.srt", srt.toByteArray(Charsets.UTF_8))
        assertEquals(said, captions())
        undo()
        // Android has no type for .lrc: the copy must keep the name, or Rust cannot tell what it is.
        pick("song.lrc", "[00:01.00]\u00dcber uns\n[00:03.00]Fin\n".toByteArray(Charset.forName("windows-1252")))
        assertEquals(null, read { model.notice?.text })
        assertEquals(listOf("\u00dcber uns", "Fin"), captions())
    }

    @Test
    fun a_file_over_8_mb_is_refused_and_not_copied_whole() {
        val large = ByteArray(9 * 1024 * 1024) { '1'.code.toByte() }
        val file = File(folder, "large.srt").apply { writeBytes(large) }
        val uri: Uri = FileProvider.getUriForFile(target, "${target.packageName}.files", file)
        val copy = kotlinx.coroutines.runBlocking { copyPicked(target, uri, ownName = true, most = SUBTITLE_MOST) }.getOrThrow()
        assertEquals(SUBTITLE_MOST, copy.length())
        copy.parentFile?.deleteRecursively()

        pick("large.srt", large)
        assertTrue(read { model.notice?.text }.orEmpty().contains("8 MB"))
        assertEquals(emptyList<String>(), captions())
    }
}
