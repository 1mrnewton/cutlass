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
import org.junit.Assume.assumeTrue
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
    }

    /** Put `count` photos `width` wide on the main row, each `lengthUs` long, so the test's movie is short. */
    private fun photos(count: Int, lengthUs: Long, width: Int = CAMERA) {
        repeat(count) { index -> act { model.importFile(photo(index, width).path) } }
        assertEquals(model.notice?.text ?: "no clips", count, model.lanes.sumOf { it.clips.size })
        repeat(count) { index ->
            act {
                val clip = model.lanes.first { it.main }.clips[index]
                model.trim(clip.id, startEdge = false, timeUs = clip.startUs + lengthUs, snapUs = 0)
            }
        }
        assertEquals("every photo was shortened", count * lengthUs, model.durationUs)
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        folder.deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    /** A photo `width` wide and three quarters as high. */
    private fun photo(index: Int, width: Int): File {
        val height = width * 3 / 4
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val paint = Paint().apply {
            shader = LinearGradient(0f, 0f, width.toFloat(), height.toFloat(), Color.rgb(6 * index, 90, 200), Color.YELLOW, Shader.TileMode.CLAMP)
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

    /** How many threads have each name. */
    private fun threadNames(): Map<String, Int> =
        File("/proc/self/task").listFiles().orEmpty()
            .map { task -> runCatching { File(task, "comm").readText().trim() }.getOrDefault("") }
            .groupingBy { it }.eachCount()

    /** The open clips: each has a thread that decodes ahead for it. */
    private fun Map<String, Int>.clips(): Int = this[READ_AHEAD] ?: 0

    /** The threads Android's video decoders and the encoder run on. */
    private fun Map<String, Int>.codecs(): Int = this[CODEC] ?: 0

    /** The process's memory that no file backs, in kilobytes: where decoded pictures are. */
    private fun anonymousKb(): Long =
        File("/proc/self/status").readLines().firstOrNull { it.startsWith("RssAnon:") }
            ?.filter { it.isDigit() }?.toLongOrNull() ?: 0

    /** The most an export held at once: open clips, threads of Android's codecs, and megabytes past where it began. */
    private class Held(val clips: Int, val codecs: Int, val megabytes: Long)

    /** Export the project to `movie`, watching the threads and the memory at every frame. */
    private fun export(movie: File, what: String): Held {
        var editor: Editor? = null
        compose.runOnUiThread { editor = model.beginExport() }
        val threadsBefore = threadNames().values.sum()
        val memoryBefore = anonymousKb()
        var early = emptyMap<String, Int>()
        var mostThreads = 0
        var mostClips = 0
        var mostCodecs = 0
        var mostMemory = 0L
        var frames = 0uL
        try {
            editor!!.exportWith(
                movie.path,
                ExportOptions(shortSide = 720u, frameRate = 24u, quality = ExportQuality.LOWER),
                object : ExportProgress {
                    override fun progress(done: ULong, total: ULong): Boolean {
                        frames = total
                        val names = threadNames()
                        // Four frames in: the first clip is open and the encoder runs.
                        if (done == EARLY) early = names
                        mostThreads = maxOf(mostThreads, names.values.sum())
                        mostClips = maxOf(mostClips, names.clips())
                        mostCodecs = maxOf(mostCodecs, names.codecs())
                        mostMemory = maxOf(mostMemory, anonymousKb())
                        return true
                    }
                },
            )
        } finally {
            act { model.endExport() }
        }
        Log.i(
            "cutlass-export-open",
            "$what, $frames frames: open clips ${early.clips()} early, $mostClips at most; codec threads ${early.codecs()} early, " +
                "$mostCodecs at most; threads $threadsBefore before, ${early.values.sum()} early, $mostThreads at most; " +
                "anonymous memory ${memoryBefore / 1024} to ${mostMemory / 1024} MB",
        )
        assertTrue("the movie was written", movie.length() > 0)
        assertTrue("the export's open clips were counted", early.clips() > 0)
        return Held(mostClips, mostCodecs, (mostMemory - memoryBefore) / 1024)
    }

    /**
     * Small photos: an emulator with no GPU takes most of a second over
     * each frame of a 12 megapixel one. What the full size takes of memory
     * is for [a_slideshow_of_forty_photos_holds_no_more].
     */
    @Test
    fun an_export_of_photos_holds_only_the_ones_near_its_frame() {
        photos(PHOTOS, LENGTH_US, SMALL)
        val held = export(File(folder, "slides.mp4"), "$PHOTOS photos")
        // The photo on screen and the one the last second showed; never them all.
        assertTrue("${held.clips} photos open at once of $PHOTOS", held.clips <= 3)
    }

    /**
     * The size the fault was first measured at, which takes the emulator
     * ten minutes. Run with
     * `-Pandroid.testInstrumentationRunnerArguments.long=true`.
     */
    @Test
    fun a_slideshow_of_forty_photos_holds_no_more() {
        assumeTrue("asked for with long=true", InstrumentationRegistry.getArguments().getString("long") == "true")
        photos(40, 500_000)
        val held = export(File(folder, "forty.mp4"), "40 photos")
        assertTrue("${held.clips} photos open at once of 40", held.clips <= 5)
        assertTrue("${held.megabytes} MB more at once for 40 photos", held.megabytes < 250)
    }

    /** A video's clips each hold the phone's decoders, and a phone has few. */
    @Test
    fun an_export_of_a_video_in_many_cuts_lets_go_of_the_cuts_behind_it() {
        // Six seconds of movie, as one video cut in twelve.
        photos(4, 1_500_000, SMALL)
        val source = File(folder, "source.mp4")
        export(source, "4 photos")
        compose.runOnUiThread { model.close() }
        runCatching { deleteProject(Places.root, project) }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        act { model.importFile(source.path) }
        for (cut in 1 until CUTS) {
            act { model.seek(cut * CUT_US) }
            act { model.split() }
        }
        assertEquals(model.notice?.text ?: "the cuts", CUTS, model.lanes.first { it.main }.clips.size)
        val held = export(File(folder, "cuts.mp4"), "a video in $CUTS cuts")
        // The cut on screen and the two the last second showed, with one more as a cut is crossed.
        assertTrue("${held.clips} cuts open at once of $CUTS", held.clips <= 4)
    }

    /** The preview does the same while a person looks through the project: it kept a thread and a picture for every photo seen until the next edit. */
    @Test
    fun looking_through_the_photos_keeps_few_of_them_open() {
        photos(PHOTOS, LENGTH_US)
        // The size a phone shows it at.
        act { model.tell { it.showPreviewAt(400u, 300u) } }
        var most = 0
        var memoryFirst = 0L
        var mostMemory = 0L
        repeat(PHOTOS) { index ->
            model.offMain!!.frame(index * LENGTH_US + LENGTH_US / 2)
            // A closed photo's thread takes a moment to end.
            Thread.sleep(200)
            if (index == 0) memoryFirst = anonymousKb()
            most = maxOf(most, threadNames().clips())
            mostMemory = maxOf(mostMemory, anonymousKb())
        }
        Log.i(
            "cutlass-export-open",
            "preview of $PHOTOS photos: $most open at most, anonymous memory ${memoryFirst / 1024} to ${mostMemory / 1024} MB",
        )
        assertTrue("the preview's open clips were counted", most > 0)
        assertTrue("$most photos open at once of $PHOTOS", most <= 4)
    }

    private companion object {
        const val PHOTOS = 10
        const val LENGTH_US = 1_000_000L

        /** How wide a photo of 12 megapixels is, as a phone's camera takes. */
        const val CAMERA = 4000
        const val SMALL = 1280
        const val EARLY: ULong = 4u
        const val CUTS = 12
        const val CUT_US = 500_000L

        /** The names Linux shows, cut to fifteen letters, for the thread that decodes ahead for an open clip and for a codec's own. */
        const val READ_AHEAD = "cutlass-read-ah"
        const val CODEC = "NDK MediaCodec_"
    }
}
