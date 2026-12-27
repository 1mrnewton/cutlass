package com.scytheralpha.cutlass_android

import android.graphics.Bitmap
import android.graphics.Color
import android.media.MediaMetadataRetriever
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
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
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.ExportOptions
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.ExportQuality
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * An exported movie shows what the project does: a movie can be written
 * whole, at the right length, and be black or have its colours swapped.
 */
@RunWith(AndroidJUnit4::class)
class ExportPictureTest {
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
        folder = File(target.cacheDir, "export-picture-${System.nanoTime()}").apply { mkdirs() }
        open()
    }

    @After
    fun close() {
        leave()
        scope.cancel()
        folder.deleteRecursively()
    }

    private fun open() {
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    private fun leave() {
        compose.runOnUiThread { model.close() }
        runCatching { deleteProject(Places.root, project) }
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

    /** A picture with `left` on its left half and `right` on its right. */
    private fun photo(index: Int, left: Int, right: Int): File {
        val bitmap = Bitmap.createBitmap(1280, 720, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(left)
        for (x in 640 until 1280) for (y in 0 until 720) bitmap.setPixel(x, y, right)
        val file = File(folder, "photo$index.png")
        file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        bitmap.recycle()
        return file
    }

    private fun export(movie: File) {
        var editor: Editor? = null
        compose.runOnUiThread { editor = model.beginExport() }
        try {
            editor!!.exportWith(
                movie.path,
                ExportOptions(shortSide = 720u, frameRate = 24u, quality = ExportQuality.LOWER),
                object : ExportProgress {
                    override fun progress(done: ULong, total: ULong) = true
                },
            )
        } finally {
            act { model.endExport() }
        }
    }

    private fun assertColour(what: String, wanted: Int, seen: Int) {
        val off = listOf(Color.red(wanted) - Color.red(seen), Color.green(wanted) - Color.green(seen), Color.blue(wanted) - Color.blue(seen))
        Log.i("cutlass-export-picture", "$what: wanted ${Integer.toHexString(wanted)}, seen ${Integer.toHexString(seen)}")
        assertTrue("$what is ${Integer.toHexString(seen)}, not ${Integer.toHexString(wanted)}", off.all { abs(it) <= 24 })
    }

    /** Look at the middle of each clip's time in `movie`, on both halves. */
    private fun assertShows(what: String, movie: File) {
        val reader = MediaMetadataRetriever()
        try {
            reader.setDataSource(movie.path)
            SHOWN.forEachIndexed { index, (left, right) ->
                val frame = reader.getFrameAtTime(index * LENGTH_US + LENGTH_US / 2, MediaMetadataRetriever.OPTION_CLOSEST)!!
                assertEquals("$what is 720p", 1280 to 720, frame.width to frame.height)
                assertColour("$what, clip $index left", left, frame.getPixel(320, 360))
                assertColour("$what, clip $index right", right, frame.getPixel(960, 360))
            }
        } finally {
            reader.release()
        }
    }

    @Test
    fun a_movie_of_photos_and_one_made_from_that_movie_show_the_same_pictures() {
        SHOWN.forEachIndexed { index, (left, right) -> act { model.importFile(photo(index, left, right).path) } }
        SHOWN.indices.forEach { index ->
            act {
                val clip = model.lanes.first { it.main }.clips[index]
                model.trim(clip.id, startEdge = false, timeUs = clip.startUs + LENGTH_US, snapUs = 0)
            }
        }
        assertEquals(model.notice?.text ?: "not all there", SHOWN.size * LENGTH_US, model.durationUs)
        val photos = File(folder, "photos.mp4")
        export(photos)
        assertShows("the movie of photos", photos)

        // Now through the phone's video decoder as well.
        leave()
        open()
        act { model.importFile(photos.path) }
        val again = File(folder, "again.mp4")
        export(again)
        assertShows("the movie of a video", again)
    }

    private companion object {
        const val LENGTH_US = 1_000_000L

        /** Each clip's left and right halves; no two swap into each other unseen. */
        val SHOWN = listOf(
            Color.rgb(200, 40, 40) to Color.rgb(40, 60, 200),
            Color.rgb(40, 180, 60) to Color.rgb(230, 200, 40),
            Color.rgb(220, 220, 220) to Color.rgb(60, 60, 60),
        )
    }
}
