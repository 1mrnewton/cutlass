package com.scytheralpha.cutlass_android

import android.accessibilityservice.AccessibilityService
import android.content.ComponentCallbacks2
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.os.Debug
import android.os.ParcelFileDescriptor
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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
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

    private fun editorInSight(): Int {
        compose.runOnUiThread { model.close() }
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
        val before = readers()
        val summary = listProjects(Places.root).first { it.path == project }
        compose.setContent { EditorScreen(summary) {} }
        waitForReaders("the strip is read", before + 1)
        return before
    }

    private fun hidden() = compose.runOnUiThread { Places.app.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) }

    /**
     * The editor's own screen gives back when the app leaves the screen.
     * Android does not tell an app under test that it is hidden, so the
     * test does, in the order a press of Home mostly has it: the word
     * first, with the editor still counted as in sight, then the stop, and
     * no word after it.
     */
    @Test
    fun the_editor_gives_back_when_android_says_hidden_before_the_stop() {
        val before = editorInSight()

        hidden()
        Thread.sleep(500)
        assertEquals("given back in sight", before + 1, readers())

        compose.activityRule.scenario.moveToState(Lifecycle.State.CREATED)
        waitForReaders("held out of sight", before)
        compose.activityRule.scenario.moveToState(Lifecycle.State.RESUMED)
        waitForReaders("read again on return", before + 1)
    }

    /** The other order, and what Android asks for later in the background. */
    @Test
    fun the_editor_gives_back_when_android_says_hidden_after_the_stop() {
        val before = editorInSight()

        compose.activityRule.scenario.moveToState(Lifecycle.State.CREATED)
        hidden()
        waitForReaders("held out of sight", before)
        compose.runOnUiThread { Places.app.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND) }
        Thread.sleep(500)
        assertEquals("read again out of sight", before, readers())
        compose.activityRule.scenario.moveToState(Lifecycle.State.RESUMED)
        waitForReaders("read again on return", before + 1)

        // Come late, with the editor in sight again, the word changes nothing.
        hidden()
        Thread.sleep(500)
        assertEquals(before + 1, readers())
    }

    /** A real press of Home, which stops the screen whatever Android says and when. */
    @Test
    fun the_editor_gives_back_on_a_press_of_home() {
        val before = editorInSight()

        val automation = InstrumentationRegistry.getInstrumentation().uiAutomation
        assertTrue(automation.performGlobalAction(AccessibilityService.GLOBAL_ACTION_HOME))
        try {
            waitForReaders("held behind the home screen", before)
        } finally {
            comeBack()
        }
        waitForReaders("read again on return", before + 1)
    }

    /**
     * Bring the test's screen back in front from behind the home screen.
     * Android lets no app do that for itself there, the test's own way of
     * moving a screen included, so the shell starts it.
     */
    private fun comeBack() {
        val screen = "${target.packageName}/${ComponentActivity::class.java.name}"
        val automation = InstrumentationRegistry.getInstrumentation().uiAutomation
        ParcelFileDescriptor.AutoCloseInputStream(
            automation.executeShellCommand("am start --activity-single-top -n $screen"),
        ).use { it.readBytes() }
        val deadline = System.currentTimeMillis() + 30_000
        while (compose.activity.lifecycle.currentState != Lifecycle.State.RESUMED && System.currentTimeMillis() < deadline) {
            Thread.sleep(50)
        }
        assertEquals("back in front", Lifecycle.State.RESUMED, compose.activity.lifecycle.currentState)
    }

    /** The clips the preview has open: each has a thread that decodes ahead for it. */
    private fun clips(): Int =
        File("/proc/self/task").listFiles().orEmpty().count { task ->
            runCatching { File(task, "comm").readText().trim() }.getOrDefault("") == READ_AHEAD
        }

    private fun waitForClips(what: String, open: Boolean) {
        val deadline = System.currentTimeMillis() + 30_000
        while ((clips() > 0) != open && System.currentTimeMillis() < deadline) Thread.sleep(50)
        assertEquals("$what: ${clips()} clips open", open, clips() > 0)
    }

    /**
     * Left while playing, play ends, or Rust would give nothing back. The
     * picture a pause asks for is not drawn then: it would open its clips
     * again behind what was given back, and hold them until the return.
     */
    @Test
    fun a_rest_that_ends_play_leaves_no_clip_open_behind_it() {
        // A sheet with the still open draws without a surface, as the preview does with one.
        compose.runOnUiThread { model.holdStill() }
        waitForClips("the picture is drawn", open = true)
        compose.runOnUiThread { model.play() }
        compose.waitUntil(30_000) { model.isPlaying }
        Thread.sleep(300)

        act { model.rest() }
        assertFalse("still playing at rest", model.isPlaying)
        waitForClips("given back", open = false)
        // A picture asked for at the pause has had its time by now.
        Thread.sleep(1_500)
        assertEquals("opened again at rest", 0, clips())

        act { model.wake() }
        waitForClips("drawn again on return", open = true)
    }

    /**
     * An export has the editor, so a rest during it asks Rust for nothing.
     * What it held is given back when the export ends with the app still
     * out of sight, and not only at the next stop.
     */
    @Test
    fun what_was_kept_for_an_export_is_given_back_when_it_ends_out_of_sight() {
        val before = readers()
        act { model.refreshStrip(400.0) }
        waitForReaders("the strip is read", before + 1)

        compose.runOnUiThread {
            assertNotNull(model.beginExport())
            model.rest()
        }
        Thread.sleep(500)
        assertEquals("taken from under an export", before + 1, readers())

        compose.runOnUiThread { model.endExport() }
        waitForReaders("given back when the export ended", before)
        act { model.wake() }
        waitForReaders("read again on return", before + 1)
    }

    private companion object {
        const val PHOTOS = 5

        /** A thread's name as Linux keeps it, cut to fifteen letters. */
        const val READ_AHEAD = "cutlass-read-ah"
    }
}
