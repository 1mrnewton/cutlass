package com.scytheralpha.cutlass_android

import android.os.Process
import android.system.Os
import android.util.Log
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * A picked item is written to the phone once: its scratch copy in the
 * cache folder is moved into the project, where Rust imports it as it
 * lies, instead of being copied there and then deleted.
 */
@RunWith(AndroidJUnit4::class)
class ImportMoveTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        Places.set(target)
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** A scratch folder of its own in the cache folder, as a picked item gets. */
    private fun scratch(name: String): File =
        File(File(target.cacheDir, UUID.randomUUID().toString()).apply { mkdirs() }, name)

    private fun settle() {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(60_000) { done.get() }
        }
        compose.waitForIdle()
    }

    private fun inode(file: File): Long = Os.stat(file.path).st_ino

    /**
     * Android counts an app's storage by group. A file made in the cache
     * folder has the app's cache group and keeps it when moved, so a moved
     * video went on counting as Cache in the phone's storage page. One in
     * the project must have the app's own group, the same number as its user.
     */
    private fun assertCountedAsTheAppsOwn(file: File) {
        assertEquals(
            "${file.name} in the project is counted as the app's data, not its cache",
            Process.myUid(),
            Os.stat(file.path).st_gid,
        )
    }

    /** The file in the project that is `inode`, wherever it is. */
    private fun inProject(inode: Long): File? =
        File(project).walkTopDown().firstOrNull { it.isFile && inode(it) == inode }

    @Test
    fun a_picked_photo_is_moved_into_the_project_not_copied() {
        val picked = scratch("pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> picked.outputStream().use { input.copyTo(it) } }
        val was = inode(picked)
        Log.i("cutlass-import", "GROUP in the cache folder ${Os.stat(picked.path).st_gid}, the app's own ${Process.myUid()}")

        compose.runOnUiThread { model.importScratch(picked) }
        settle()

        assertTrue(model.notice?.text ?: "no clip", model.hasClips)
        assertFalse("the scratch copy is gone from the cache folder", picked.exists())
        val kept = inProject(was)
        assertTrue("the project holds the very file that was written, not a second copy of it", kept != null)
        assertEquals("pattern.png", kept?.name)
        assertEquals("Resources", kept?.parentFile?.name)
        assertCountedAsTheAppsOwn(kept!!)

        // A second item of the same name gets the next free name, as before.
        val again = scratch("pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> again.outputStream().use { input.copyTo(it) } }
        val second = inode(again)
        compose.runOnUiThread { model.importScratch(again, overlay = true) }
        settle()
        assertEquals("pattern 2.png", inProject(second)?.name)
        assertCountedAsTheAppsOwn(inProject(second)!!)
        assertEquals("the first is untouched", was, inode(kept!!))
    }

    /** A silent 16-bit stereo sound of `bytes` bytes of samples. */
    private fun sound(file: File, bytes: Int) {
        val head = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
        head.put("RIFF".toByteArray()).putInt(36 + bytes).put("WAVE".toByteArray())
        head.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(2).putInt(48_000).putInt(192_000).putShort(4).putShort(16)
        head.put("data".toByteArray()).putInt(bytes)
        RandomAccessFile(file, "rw").use {
            it.write(head.array())
            it.setLength(44L + bytes)
        }
    }

    /** Bytes this process has handed to the system to write, and the calls it made, so far. */
    private fun written(): Pair<Long, Long> {
        // Android shows an app its own counts only when it can be debugged, which the shrunk build cannot.
        assumeTrue(BuildConfig.DEBUG)
        val io = File("/proc/self/io").readLines().associate { line ->
            line.substringBefore(':') to line.substringAfter(':').trim().toLong()
        }
        return io.getValue("wchar") to io.getValue("syscw")
    }

    /** What importing a sound of `size` bytes with `bring` writes: bytes and calls. */
    private fun cost(size: Int, bring: (File) -> Unit): Pair<Long, Long> {
        val file = scratch("quiet.wav")
        sound(file, size)
        settle()
        val before = written()
        val clips = model.lanes.sumOf { it.clips.size }
        compose.runOnUiThread { bring(file) }
        settle()
        val after = written()
        assertEquals(model.notice?.text ?: "the sound was not imported", clips + 1, model.lanes.sumOf { it.clips.size })
        file.parentFile?.deleteRecursively()
        return (after.first - before.first) to (after.second - before.second)
    }

    @Test
    fun importing_a_scratch_copy_writes_none_of_it_again() {
        val size = 32 shl 20
        // As it was: Rust copies the scratch file into the project.
        val copied = cost(size) { file -> model.importFile(file.path) }
        val moved = cost(size) { file -> model.importScratch(file) }
        Log.i("cutlass-import", "IMPORT of $size bytes: by copy wrote ${copied.first} bytes in ${copied.second} calls, by move ${moved.first} bytes in ${moved.second} calls")
        assertTrue("the copy writes the file again (${copied.first} bytes)", copied.first >= size)
        assertTrue("the move writes none of the file again (${moved.first} bytes)", moved.first < size / 8)
    }

    /**
     * Rust runs one call at a time, and letting go of the preview as the app
     * is left waits for the one running: a copy of a large file there held
     * the screen.
     */
    @Test
    fun replacing_a_clips_media_writes_none_of_the_picked_file_again() {
        val size = 32 shl 20
        cost(size) { file -> model.importScratch(file) }
        val clip = model.lanes.flatMap { it.clips }.single()
        val picked = scratch("other.wav")
        sound(picked, size)
        val was = inode(picked)
        settle()
        val before = written()
        compose.runOnUiThread { model.replaceMedia(clip.id, picked) }
        settle()
        val wrote = written().first - before.first
        Log.i("cutlass-import", "REPLACE with $size bytes wrote $wrote bytes")
        assertEquals("the clip plays the very file that was picked", "other.wav", inProject(was)?.name)
        assertCountedAsTheAppsOwn(inProject(was)!!)
        assertTrue("the replace writes none of the file again ($wrote bytes)", wrote < size / 8)
        picked.parentFile?.deleteRecursively()
    }
}
