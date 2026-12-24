package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.assertIsNotSelected
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.performSemanticsAction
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

/**
 * The timeline and the preview's handles without a finger, through the
 * actions TalkBack and Switch Access use: find and choose a clip, trim it,
 * move the playhead, and scale and turn the picture.
 */
@RunWith(AndroidJUnit4::class)
class TalkBackTest {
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
        scratch = File(target.cacheDir, "talkback-${System.nanoTime()}").apply { mkdirs() }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(30_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(picture("under.png").path) }
        settle()
        compose.runOnUiThread { model.importScratch(picture("over.png"), overlay = true) }
        settle()
        compose.runOnUiThread {
            model.selectedClip = null
            model.zoom(model.pixelSize, 40.0 / 1_000_000 / model.pixelSize, 160.0)
            model.seek(0)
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

    private fun picture(name: String): File = File(scratch, name).also { file ->
        instrumentation.context.assets.open("pattern.png").use { input -> file.outputStream().use { input.copyTo(it) } }
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private fun strip() {
        compose.setContent {
            Column { TimelineStrip(model, onAdd = {}, modifier = Modifier.fillMaxWidth().height(300.dp)) }
        }
        settle()
    }

    private fun main() = model.lanes.first { it.main }.clips.single()

    private fun clip(kind: String) = compose.onNode(hasContentDescription(kind, substring = true))

    private fun SemanticsNodeInteraction.tap() {
        performSemanticsAction(SemanticsActions.OnClick)
        settle()
    }

    private fun SemanticsNodeInteraction.act(name: String) {
        val actions = fetchSemanticsNode().config.getOrNull(SemanticsActions.CustomActions).orEmpty()
        val action = actions.firstOrNull { it.label == name } ?: error("no action $name in ${actions.map { it.label }}")
        compose.runOnUiThread { assertTrue(name, action.action()) }
        settle()
    }

    @Test
    fun each_clip_is_named_and_chosen() {
        strip()
        clip("Main clip, under.png").assertIsNotSelected()
        clip("Overlay clip, over.png").tap()
        clip("Overlay clip, over.png").assertIsSelected()
        clip("Main clip, under.png").assertIsNotSelected()
        clip("Main clip, under.png").tap()
        assertEquals(main().id, model.selectedClip)
        clip("Main clip, under.png").assertIsSelected()
    }

    @Test
    fun a_clip_is_trimmed_a_step_at_a_time_and_to_the_playhead() {
        strip()
        clip("Main clip").tap()
        val long = main().durationUs
        compose.onNodeWithContentDescription("Trim end").act("Earlier by 0.1 seconds")
        assertEquals(long - 100_000, main().durationUs)
        compose.onNodeWithContentDescription("Trim end").act("Later by 0.1 seconds")
        assertEquals(long, main().durationUs)
        compose.onNodeWithContentDescription("Trim start").act("Later by 0.1 seconds")
        assertEquals(long - 100_000, main().durationUs)
        compose.runOnUiThread { model.seek(1_000_000) }
        settle()
        compose.onNodeWithContentDescription("Trim end").tap()
        assertEquals(1_000_000, main().durationUs)
    }

    @Test
    fun the_playhead_steps_a_second_at_a_time() {
        strip()
        val playhead = compose.onNodeWithContentDescription("Playhead")
        fun step(by: Float) {
            val now = playhead.fetchSemanticsNode().config[SemanticsProperties.ProgressBarRangeInfo].current
            playhead.performSemanticsAction(SemanticsActions.SetProgress) { it(now + by) }
            settle()
        }
        // The least a step may be still moves it a whole second.
        step(0.05f)
        assertEquals(1_000_000, model.playheadUs)
        step(1f)
        assertEquals(2_000_000, model.playheadUs)
        step(-1f)
        assertEquals(1_000_000, model.playheadUs)
        clip("Main clip").act("Put the playhead at its start")
        assertEquals(0, model.playheadUs)
    }

    @Test
    fun the_corner_handle_scales_and_turns() {
        compose.setContent { Box(Modifier.size(320.dp)) { StageOverlay(model) {} } }
        compose.runOnUiThread { model.selectedClip = main().id }
        compose.waitUntil(10_000) { model.stage != null }
        settle()
        val before = model.stage!!
        val handle = compose.onNodeWithContentDescription("Scale and turn")
        handle.act("Larger")
        compose.waitUntil(5_000) { model.stage!!.width > before.width * 1.05 }
        handle.act("Smaller")
        compose.waitUntil(5_000) { model.stage!!.width < before.width * 1.05 }
        handle.act("Turn right")
        compose.waitUntil(5_000) { model.stage!!.turn > before.turn + 10 }
        handle.act("Turn left")
        compose.waitUntil(5_000) { model.stage!!.turn < before.turn + 5 }
    }

    /** What Android hands a screen reader, not only what Compose holds. */
    @Test
    fun android_sees_the_clips_as_things_to_tap() {
        strip()
        clip("Main clip").tap()
        val seen = HashMap<String, android.view.accessibility.AccessibilityNodeInfo>()
        fun walk(node: android.view.accessibility.AccessibilityNodeInfo?) {
            node ?: return
            node.contentDescription?.let { seen[it.toString()] = node }
            for (index in 0 until node.childCount) walk(node.getChild(index))
        }
        val automation = instrumentation.uiAutomation
        compose.waitUntil(20_000) {
            seen.clear()
            walk(automation.rootInActiveWindow)
            "Trim end" in seen
        }
        for (name in listOf("Main clip", "Overlay clip", "Trim start", "Trim end")) {
            val node = seen.entries.firstOrNull { it.key.startsWith(name) }?.value
            assertTrue("$name is not in ${seen.keys}", node != null)
            assertTrue("$name answers a tap", node!!.isClickable)
        }
        assertEquals("android.widget.SeekBar", seen.getValue("Playhead").className)
    }
}
