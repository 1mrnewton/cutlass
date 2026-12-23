package com.scytheralpha.cutlass_android

import android.content.ComponentCallbacks2
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.os.Debug
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.lifecycle.Lifecycle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/** Out of sight, the editor gives its open clips and pictures back, and shows the same ones on return. */
@RunWith(AndroidJUnit4::class)
class MemoryTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var folder: File
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        Places.set(target)
        folder = File(target.cacheDir, "memory-${System.nanoTime()}").apply { mkdirs() }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        repeat(PHOTOS) { index -> act { model.importFile(photo(index).path) } }
        assertTrue(model.notice?.text ?: "no clips", model.lanes.sumOf { it.clips.size } == PHOTOS)
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        folder.deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    /** A photo of 12 megapixels, as a phone's camera takes. */
    private fun photo(index: Int): File {
        val bitmap = Bitmap.createBitmap(4000, 3000, Bitmap.Config.ARGB_8888)
        val paint = Paint().apply {
            shader = LinearGradient(0f, 0f, 4000f, 3000f, Color.rgb(40 * index, 90, 200), Color.YELLOW, Shader.TileMode.CLAMP)
        }
        Canvas(bitmap).drawPaint(paint)
        val file = File(folder, "photo$index.jpg")
        file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 90, it) }
        bitmap.recycle()
        return file
    }

    /** Do `work` on the main thread, and wait for what it sent to Rust. */
    private fun act(work: () -> Unit) {
        compose.runOnUiThread(work)
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(60_000) { done.get() }
        }
    }

    private fun nativeHeap(): Long {
        Runtime.getRuntime().gc()
        System.runFinalization()
        Thread.sleep(300)
        return Debug.getNativeHeapAllocatedSize()
    }

    private fun picture(timeUs: Long): ByteArray = model.offMain!!.frame(timeUs).rgba

    @Test
    fun clips_and_pictures_are_given_back_out_of_sight() {
        compose.setContent { OnMemoryAsked { model.rest() } }
        compose.waitForIdle()
        act { model.refreshStrip(400.0) }
        compose.waitUntil(60_000) { model.thumbs.isNotEmpty() }
        // The size a phone shows it at.
        act { model.tell { it.showPreviewAt(400u, 300u) } }
        val length = model.durationUs / PHOTOS
        val times = List(PHOTOS) { it * length + length / 2 }
        val shown = times.map { picture(it) }

        val held = nativeHeap()
        @Suppress("DEPRECATION")
        compose.runOnUiThread { Places.app.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) }
        act {}
        val inFront = nativeHeap()
        compose.runOnUiThread { Places.app.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) }
        act {}
        val left = nativeHeap()
        Log.i("cutlass-memory", "native heap $held, asked in front $inFront, out of sight $left")
        assertTrue("given back in front: $held to $inFront", held - inFront < 5L shl 20)
        assertTrue("held out of sight: $held to $left", held - left > 20L shl 20)

        // Back: the strip is read again and every picture is the same.
        act { model.wake() }
        compose.waitUntil(60_000) {
            val tiles = model.films.values.flatten()
            tiles.isNotEmpty() && tiles.all { it.ready && model.thumbs[it.key] != null }
        }
        for ((time, before) in times.zip(shown)) assertArrayEquals(before, picture(time))
    }

    /** The threads reading filmstrip pictures: one while the strip's pictures are held. */
    private fun readers(): Int =
        File("/proc/self/task").listFiles().orEmpty().count { task ->
            runCatching { File(task, "comm").readText().trim() }.getOrDefault("").startsWith("cutlass-thumb")
        }

    private fun waitForReaders(what: String, count: Int) {
        val deadline = System.currentTimeMillis() + 30_000
        while (readers() != count && System.currentTimeMillis() < deadline) {
            compose.mainClock.advanceTimeByFrame()
            Thread.sleep(50)
        }
        assertEquals(what, count, readers())
    }

    /**
     * The editor's own screen hears it. Android does not tell an app under
     * test that it is hidden, so the test does.
     */
    @Test
    fun the_editor_gives_back_when_the_app_leaves_the_screen() {
        compose.runOnUiThread { model.close() }
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
        val before = readers()
        val summary = listProjects(Places.root).first { it.path == project }
        compose.setContent { EditorScreen(summary) {} }
        waitForReaders("the strip is read", before + 1)

        // Come late, with the editor in sight, it changes nothing.
        compose.runOnUiThread { Places.app.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) }
        Thread.sleep(500)
        assertEquals(before + 1, readers())

        compose.activityRule.scenario.moveToState(Lifecycle.State.CREATED)
        compose.runOnUiThread { Places.app.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) }
        waitForReaders("held out of sight", before)
        compose.activityRule.scenario.moveToState(Lifecycle.State.RESUMED)
        waitForReaders("read again on return", before + 1)
    }

    private companion object {
        const val PHOTOS = 5
    }
}
