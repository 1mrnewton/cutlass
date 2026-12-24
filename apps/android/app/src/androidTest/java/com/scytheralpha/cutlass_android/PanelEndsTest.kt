package com.scytheralpha.cutlass_android

import android.media.AudioManager
import androidx.activity.ComponentActivity
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.PickTap
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/**
 * What a tool panel sets up only while it is open ends with it, whatever
 * closes it. Only the panel's check used to do that: system Back out of
 * Remove BG left the clip cut to the tapped object, and the next clip got
 * the first one's marks.
 *
 * The app's own editor screen is driven. What finds the object under a tap
 * is a stand-in that keeps which clips are cut, as the real one needs a
 * model's download.
 */
@RunWith(AndroidJUnit4::class)
class PanelEndsTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    /** The Rust editor, but for the cut that taps make. */
    private class Cuts(real: EditorInterface) : EditorInterface by real {
        val cut: MutableSet<String> = Collections.synchronizedSet(mutableSetOf())
        val asked: MutableList<Pair<String, Int>> = Collections.synchronizedList(mutableListOf())

        /** Closed, finding the object takes until it opens. */
        @Volatile var found = CountDownLatch(0)

        override fun selectByTaps(clipId: String, timeUs: Long, taps: List<PickTap>): ULong {
            asked += clipId to taps.size
            found.await(30, TimeUnit.SECONDS)
            cut += clipId
            return 1uL
        }

        override fun clearPickSelection(clipId: String) {
            cut -= clipId
        }
    }

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private lateinit var project: String
    private lateinit var model: EditorModel
    private lateinit var cuts: Cuts
    private lateinit var clips: List<String>
    private var shown by mutableStateOf(true)

    @Before
    fun open() {
        Places.set(target)
        project = createProject(Places.root)
        val summary: ProjectSummary = listProjects(Places.root).first { it.path == project }
        compose.setContent {
            if (shown) EditorScreen(summary, { scope -> EditorModel(project, scope).also { model = it } }) {}
        }
        compose.waitUntil(60_000) { !model.isOpening }
        val still = File(target.cacheDir, "ends-${System.nanoTime()}.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        repeat(2) {
            compose.runOnUiThread { model.importFile(still.path) }
            settle()
        }
        still.delete()
        clips = model.lanes.first { it.main }.clips.map { it.id }
        assertEquals(2, clips.size)
        compose.runOnUiThread { standIn() }
    }

    /** Put [Cuts] in the editor's place, on both roads to it. */
    private fun standIn() {
        fun field(name: String) = EditorModel::class.java.getDeclaredField(name).apply { isAccessible = true }
        val opened = field("opened")
        val queue = field("queue")
        cuts = Cuts(opened.get(model) as EditorInterface)
        opened.set(model, cuts)
        (queue.get(model) as RustQueue).close()
        queue.set(model, RustQueue(cuts))
    }

    @After
    fun close() {
        shown = false
        compose.waitForIdle()
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        closed.await(60, TimeUnit.SECONDS)
        runCatching { deleteProject(Places.root, project) }
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private fun until(what: String, met: () -> Boolean) {
        runCatching { compose.waitUntil(20_000) { met() } }
        assertTrue(what, met())
    }

    private fun shows(text: String) = compose.onAllNodes(hasText(text)).fetchSemanticsNodes().isNotEmpty()

    /** Select `clip` and open `tool` from its bar. */
    private fun openTool(clip: String, tool: String) {
        compose.runOnUiThread { model.selectedClip = clip }
        until("$tool is on the clip's bar") { shows(tool) }
        compose.onNodeWithText(tool).performScrollTo().performClick()
        until("the panel opens") { compose.onAllNodes(hasContentDescription("Done")).fetchSemanticsNodes().isNotEmpty() }
        settle()
    }

    /** Pick on `clip` as Custom does once its models are here, and tap an object. */
    private fun tapObject(clip: String) {
        compose.runOnUiThread {
            model.picks.finger = PickFinger.SELECT
            model.pickTap(clip, Offset(4f, 4f))
        }
        until("the tap is asked about") { cuts.asked.lastOrNull()?.first == clip }
    }

    private fun back() {
        compose.runOnUiThread { compose.activity.onBackPressedDispatcher.onBackPressed() }
        compose.waitForIdle()
    }

    private fun nothingIsPicked() {
        assertFalse("marks are kept", model.picks.hasPicks)
        assertEquals("still picking", null, model.picks.finger)
    }

    @Test
    fun back_out_of_remove_bg_takes_the_tapped_cut_off() {
        openTool(clips[0], "Remove BG")
        tapObject(clips[0])
        until("the clip is cut") { clips[0] in cuts.cut && !model.picks.selecting }
        back()
        settle()
        assertEquals("the clip stays cut", emptySet<String>(), cuts.cut.toSet())
        nothingIsPicked()
        // Back closed the panel only: the clip is still selected.
        assertEquals(clips[0], model.selectedClip)

        // The tool opens on the other clip with nothing marked.
        openTool(clips[1], "Remove BG")
        nothingIsPicked()
        assertFalse("the picking view is open", shows("Apply"))
        assertEquals(null, model.notice)
    }

    @Test
    fun another_clip_tapped_takes_the_cut_off_the_first() {
        openTool(clips[0], "AI remove")
        tapObject(clips[0])
        until("the clip is cut") { clips[0] in cuts.cut && !model.picks.selecting }
        compose.runOnUiThread { model.selectedClip = clips[1] }
        compose.waitForIdle()
        settle()
        assertEquals("the first clip stays cut", emptySet<String>(), cuts.cut.toSet())
        nothingIsPicked()
        assertEquals(null, model.notice)
    }

    @Test
    fun an_object_found_after_back_does_not_cut_the_clip() {
        cuts.found = CountDownLatch(1)
        openTool(clips[0], "Remove BG")
        tapObject(clips[0])
        back()
        settle()
        // The next clip is tapped while the first one's object is still looked for.
        openTool(clips[1], "Remove BG")
        compose.runOnUiThread {
            model.picks.finger = PickFinger.SELECT
            model.pickTap(clips[1], Offset(4f, 4f))
        }
        cuts.found.countDown()
        until("the second clip is cut") { clips[1] in cuts.cut && !model.picks.selecting }
        settle()
        assertEquals("the object found late cut the clip", setOf(clips[1]), cuts.cut.toSet())
        assertEquals("the second clip got other marks", clips[1] to 1, cuts.asked.last())
        assertEquals(1, model.picks.taps.size)
    }

    @Test
    fun leaving_the_editor_takes_the_tapped_cut_off() {
        openTool(clips[0], "Remove BG")
        tapObject(clips[0])
        until("the clip is cut") { clips[0] in cuts.cut && !model.picks.selecting }
        shown = false
        compose.waitForIdle()
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
        assertEquals("the project was closed with the clip cut", emptySet<String>(), cuts.cut.toSet())
    }

    @Test
    fun export_does_not_write_the_tapped_cut() {
        openTool(clips[0], "Remove BG")
        tapObject(clips[0])
        until("the clip is cut") { clips[0] in cuts.cut && !model.picks.selecting }
        compose.onNodeWithText("Export").performClick()
        until("the sheet opens") { shows("Resolution") }
        settle()
        assertEquals("the movie would have the cut", emptySet<String>(), cuts.cut.toSet())
    }

    @Test
    fun the_check_still_takes_the_tapped_cut_off() {
        openTool(clips[0], "Remove BG")
        tapObject(clips[0])
        until("the clip is cut") { clips[0] in cuts.cut && !model.picks.selecting }
        compose.onNodeWithContentDescription("Done").performClick()
        compose.waitForIdle()
        settle()
        assertEquals(emptySet<String>(), cuts.cut.toSet())
        nothingIsPicked()
    }

    @Test
    fun back_out_of_mask_puts_the_pen_down() {
        openTool(clips[0], "Mask")
        compose.runOnUiThread {
            model.maskTool = MaskTool.PEN
            model.penPoints = listOf(Offset(1f, 1f), Offset(5f, 5f))
        }
        back()
        assertEquals(MaskTool.HANDLES, model.maskTool)
        assertEquals(emptyList<Offset>(), model.penPoints)
    }

    @Test
    fun back_out_of_text_to_speech_stops_the_sample() {
        var title: String? = null
        compose.runOnUiThread { model.edit(then = { title = it }) { it.addText("Say this", "", 0L) } }
        until("the title is in") { title != null }
        settle()
        openTool(title!!, "Text to speech")
        val sample = File(target.cacheDir, "ends-${System.nanoTime()}.wav")
        // Thirty seconds of silence: only a stop ends it within the test.
        val size = 48_000 * 2 * 30
        val head = ByteBuffer.allocate(44 + size).order(ByteOrder.LITTLE_ENDIAN)
        head.put("RIFF".toByteArray()).putInt(36 + size).put("WAVE".toByteArray())
        head.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(48_000).putInt(96_000).putShort(2).putShort(16)
        head.put("data".toByteArray()).putInt(size)
        sample.writeBytes(head.array())
        val audio = target.getSystemService(AudioManager::class.java)
        try {
            compose.runOnUiThread { model.playSample(sample.path) }
            until("the sample plays") { audio.isMusicActive }
            back()
            until("the sample goes on after Back") { !audio.isMusicActive }
        } finally {
            compose.runOnUiThread { model.closeVoice() }
            sample.delete()
        }
    }
}
