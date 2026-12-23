package com.scytheralpha.cutlass_android

import android.os.Debug
import android.util.Log
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** The strip composes the clips near the screen, however many the project holds. */
@RunWith(AndroidJUnit4::class)
class StripWorkTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var scratch: File
    private lateinit var model: EditorModel

    @Before
    fun open() {
        Places.set(target)
        scratch = File(target.cacheDir, "strip-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(30_000) { !model.isOpening }
        compose.runOnUiThread {
            model.edit { editor ->
                val photo = editor.import(still.path)
                repeat(CLIPS) { editor.append(photo) }
            }
        }
        compose.waitUntil(120_000) { mainClips().size == CLIPS }
        compose.runOnUiThread {
            model.selectedClip = null
            model.zoom(model.pixelSize, 60.0 / 1_000_000 / model.pixelSize, STRIP / 2.0)
            model.seek(0)
        }
        settle()
        compose.setContent {
            Column {
                TimelineStrip(model, onAdd = {}, modifier = Modifier.width(STRIP.dp).height(300.dp).testTag("strip"))
            }
        }
        settle()
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        scratch.deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private fun mainClips() = model.lanes.firstOrNull { it.main }?.clips.orEmpty()

    /** Wait until nothing more is composed: a clip's film and sound land some time after the strip moves. */
    private fun quiet() {
        var seen: Int
        do {
            settle()
            seen = StripWork.runs
            Thread.sleep(400)
            settle()
        } while (StripWork.runs != seen)
    }

    /** The clips composed, and how often, while `work` runs and lands. */
    private fun counted(name: String, work: () -> Unit): Pair<Int, Int> {
        quiet()
        var before = 0L
        compose.runOnUiThread { StripWork.clear(); before = Debug.threadCpuTimeNanos() }
        work()
        quiet()
        var spent = 0L
        compose.runOnUiThread { spent = Debug.threadCpuTimeNanos() - before }
        Log.i("cutlass-strip", "STRIP $name: ${StripWork.runs} runs of ${StripWork.clips.size} clips, main thread ${spent / 1_000_000} ms")
        return StripWork.clips.size to StripWork.runs
    }

    /** At most this many clips fit in what the strip draws: itself and its width more each side. */
    private fun near(): Int {
        val narrowest = mainClips().minOf { it.durationUs } * model.pixelSize
        return (3 * STRIP / narrowest).toInt() + 3
    }

    @Test
    fun only_the_clips_near_the_screen_are_composed() {
        val clips = mainClips()
        val middle = clips[CLIPS / 2]

        val (sought, _) = counted("seek") { compose.runOnUiThread { model.seek(middle.startUs + middle.durationUs / 2) } }
        assertTrue("a seek composed $sought clips of $CLIPS, ${near()} are near", sought <= 2 * near())

        val (tapped, runs) = counted("select") { compose.runOnUiThread { model.selectedClip = middle.id } }
        assertTrue("selecting composed the clip selected", middle.id in StripWork.clips)
        assertTrue("selecting a clip composed $tapped clips, $runs times", tapped <= 1)

        val (edited, _) = counted("volume") { compose.runOnUiThread { model.edit { it.setVolume(middle.id, 0.5) } } }
        assertTrue("an edit composed $edited clips of $CLIPS", edited <= near())

        val most = near()
        val (pinched, _) = counted("pinch") {
            repeat(30) { compose.runOnUiThread { model.zoom(model.pixelSize, 1.01, STRIP / 2.0) }; compose.waitForIdle() }
        }
        assertTrue("a pinch composed $pinched clips of $CLIPS", pinched <= most)

        // The selected clip stays while time moves far from it: a finger may hold it.
        counted("far") {
            compose.runOnUiThread { model.seek(0) }
            compose.waitUntil(5_000) { clips.first().id in StripWork.clips }
        }
        assertTrue("the selected clip stays composed", middle.id in StripWork.clips)
    }

    @Test
    fun a_clip_far_along_is_there_to_tap() {
        val clip = mainClips()[CLIPS - 5]
        compose.runOnUiThread { model.seek(clip.startUs + clip.durationUs / 2) }
        settle()
        compose.onNodeWithTag("strip").performTouchInput {
            val at = Offset(centerX, (26f + 10f + 28f).dp.toPx())
            down(at)
            advanceEventTime(40)
            up()
        }
        compose.waitUntil(5_000) { model.selectedClip != null }
        assertEquals(clip.id, model.selectedClip)
    }

    private companion object {
        const val CLIPS = 200
        const val STRIP = 320
    }
}
