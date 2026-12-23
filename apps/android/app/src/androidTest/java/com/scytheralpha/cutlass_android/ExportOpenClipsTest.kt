package com.scytheralpha.cutlass_android

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ExportOptions
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.ExportQuality
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * An export lets go of each photo the movie has passed. It kept every one
 * open to its last frame, with a thread and its full-size picture each, so
 * a slideshow's memory grew with the number of photos and a phone ran out.
 */
@RunWith(AndroidJUnit4::class)
class ExportOpenClipsTest {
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
        folder = File(target.cacheDir, "export-open-${System.nanoTime()}").apply { mkdirs() }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        repeat(PHOTOS) { index -> act { model.importFile(photo(index).path) } }
        assertEquals(model.notice?.text ?: "no clips", PHOTOS, model.lanes.sumOf { it.clips.size })
        // A second and a half each, so the test's movie is short.
        repeat(PHOTOS) { index ->
            act {
                val clip = model.lanes.first { it.main }.clips[index]
                model.trim(clip.id, startEdge = false, timeUs = clip.startUs + LENGTH_US, snapUs = 0)
            }
        }
        assertEquals("every photo was shortened", PHOTOS * LENGTH_US, model.durationUs)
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
            shader = LinearGradient(0f, 0f, 4000f, 3000f, Color.rgb(20 * index, 90, 200), Color.YELLOW, Shader.TileMode.CLAMP)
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

    private fun threads(): Int = File("/proc/self/task").list().orEmpty().size

    /** The process's memory that no file backs, in kilobytes: where decoded pictures are. */
    private fun anonymousKb(): Long =
        File("/proc/self/status").readLines().firstOrNull { it.startsWith("RssAnon:") }
            ?.filter { it.isDigit() }?.toLongOrNull() ?: 0

    @Test
    fun an_export_of_photos_holds_only_the_ones_near_its_frame() {
        var editor: uniffi.cutlass_ffi_bindings.Editor? = null
        compose.runOnUiThread { editor = model.beginExport() }
        val movie = File(folder, "slides.mp4")
        val threadsBefore = threads()
        val memoryBefore = anonymousKb()
        var threadsEarly = 0
        var mostThreads = 0
        var mostMemory = 0L
        var frames = 0uL
        try {
            editor!!.exportWith(
                movie.path,
                ExportOptions(shortSide = 720u, frameRate = 24u, quality = ExportQuality.LOWER),
                object : ExportProgress {
                    override fun progress(done: ULong, total: ULong): Boolean {
                        frames = total
                        // Half a second in: the first photo is open and the encoder runs.
                        if (done == EARLY) threadsEarly = threads()
                        mostThreads = maxOf(mostThreads, threads())
                        mostMemory = maxOf(mostMemory, anonymousKb())
                        return true
                    }
                },
            )
        } finally {
            compose.runOnUiThread { model.endExport() }
        }
        val moreThreads = mostThreads - threadsEarly
        val moreMemory = (mostMemory - memoryBefore) / 1024
        Log.i(
            "cutlass-export-open",
            "$PHOTOS photos, $frames frames: threads $threadsBefore before, $threadsEarly with one photo open, $mostThreads at most, anonymous memory ${memoryBefore / 1024} to ${mostMemory / 1024} MB",
        )
        assertTrue("the movie was written", movie.length() > 0)
        assertTrue("the export was sampled with one photo open", threadsEarly > 0)
        // Each open photo has a thread of its own. Past the first, the one
        // the last second showed and the next may be open; never them all.
        assertTrue("$moreThreads more threads than with one photo open, for $PHOTOS photos", moreThreads < PHOTOS / 2)
        assertTrue("$moreMemory MB more at once for $PHOTOS photos", moreMemory < PHOTOS * 50L / 2)
    }

    private companion object {
        const val PHOTOS = 10
        const val LENGTH_US = 1_500_000L
        const val EARLY: ULong = 12u
    }
}
