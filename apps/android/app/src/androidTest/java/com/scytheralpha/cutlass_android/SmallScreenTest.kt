package com.scytheralpha.cutlass_android

import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/** The tool panels and the cover sheet where there is little height: a small phone, or one held sideways. */
@RunWith(AndroidJUnit4::class)
class SmallScreenTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var scratch: File
    private lateinit var model: EditorModel

    @Before
    fun open() {
        Places.set(target)
        scratch = File(target.cacheDir, "small-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        settle()
    }

    @After
    fun close() {
        compose.activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
        compose.runOnUiThread { model.close() }
        scope.cancel()
        scratch.deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private var panel by mutableStateOf<Panel?>(null)

    /** The editor's bottom in the 230 dp a phone held sideways leaves it. */
    private fun bottom() {
        compose.setContent {
            Column(Modifier.width(320.dp).height(230.dp)) {
                Bottom(
                    model = model,
                    panel = panel,
                    setPanel = { panel = it },
                    openBar = ToolBar.ROOT,
                    setOpenBar = {},
                    clipBar = null,
                    setClipBar = {},
                    pick = {},
                )
            }
        }
    }

    private fun show(next: Panel) {
        compose.runOnUiThread { panel = next }
        settle()
    }

    /** The slider called `name`, scrolled to: whole, as tall as its thumb. */
    private fun slider(name: String): Rect {
        val node = compose.onNode(hasContentDescription(name) and !hasSetTextAction())
        node.performScrollTo().assertIsDisplayed()
        val bounds = node.fetchSemanticsNode().boundsInRoot
        val least = 40 * compose.density.density
        assertTrue("$name is ${bounds.height} px tall, under $least", bounds.height >= least)
        return bounds
    }

    @Test
    fun every_mask_and_chroma_control_is_reached() {
        bottom()
        compose.runOnUiThread { model.addMask("circle") }
        settle()
        show(Panel.Mask)
        slider("Feather")
        val rotate = slider("Rotate")
        val feather = compose.onNodeWithContentDescription("Feather").fetchSemanticsNode().boundsInRoot
        assertTrue("Feather $feather is over Rotate $rotate", feather.bottom <= rotate.top)
        // The title and its check stay in sight while the rest scrolls.
        compose.onNodeWithContentDescription("Done").assertIsDisplayed()

        show(Panel.ChromaKey)
        slider("Clean up")
    }

    @Test
    fun every_panel_opens_with_its_check_in_sight() {
        bottom()
        val panels = listOf(
            Panel.Volume, Panel.Speed, Panel.Effects, Panel.Filters, Panel.Adjust, Panel.Ratio, Panel.Background,
            Panel.Graphs, Panel.Animations, Panel.Fade, Panel.Opacity, Panel.Mask, Panel.Stickers, Panel.Draw,
            Panel.Basic, Panel.Slip, Panel.Frameless, Panel.Layers, Panel.Template, Panel.Crop, Panel.ChromaKey,
            Panel.Stabilize, Panel.RemoveBg, Panel.AiRemove, Panel.Retouch, Panel.Tracking, Panel.Deflicker,
            Panel.Reframe, Panel.Normalize, Panel.FillChannel, Panel.VoiceChanger, Panel.ReduceNoise,
            Panel.EnhanceVoice, Panel.IsolateVoice, Panel.ClipEffects,
        )
        for (next in panels) {
            show(next)
            val done = compose.onAllNodes(hasContentDescription("Done")).fetchSemanticsNodes()
            assertTrue("$next has no check", done.isNotEmpty())
            compose.onAllNodes(hasContentDescription("Done"))[0].assertIsDisplayed()
        }
    }

    /**
     * The app's own editor screen, not a box cut to size, on the screen the
     * test runs on: tap Edit, open Mask, add a circle, and reach every row
     * under it, then Chroma key's last row.
     */
    private fun theEditorReachesMaskAndChroma() {
        compose.runOnUiThread { model.close() }
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
        val summary = listProjects(Places.root).first { it.path == project }
        compose.setContent { EditorScreen(summary) {} }
        fun shows(text: String) = compose.onAllNodesWithText(text).fetchSemanticsNodes().isNotEmpty()
        compose.waitUntil(60_000) { shows("Edit") }
        compose.onNodeWithText("Edit").performClick()
        compose.waitUntil(20_000) { shows("Mask") }
        compose.onNodeWithText("Mask").performScrollTo().performClick()
        val circle = hasContentDescription("circle", substring = true, ignoreCase = true) and hasClickAction()
        compose.waitUntil(20_000) { compose.onAllNodes(circle).fetchSemanticsNodes().isNotEmpty() }
        compose.onAllNodes(circle)[0].performScrollTo().performClick()
        compose.waitUntil(20_000) { compose.onAllNodes(hasContentDescription("Rotate")).fetchSemanticsNodes().isNotEmpty() }
        compose.waitForIdle()
        slider("Feather")
        val rotate = slider("Rotate")
        // Where Feather is now, with Rotate scrolled to: above it, or out of sight.
        val feather = compose.onNodeWithContentDescription("Feather").fetchSemanticsNode().boundsInRoot
        assertTrue("Feather $feather is over Rotate $rotate", feather.bottom <= rotate.top)
        val done = compose.onNodeWithContentDescription("Done").assertIsDisplayed().fetchSemanticsNode().boundsInRoot
        Log.i("cutlass-small", "Rotate $rotate under the check $done")
        compose.onNodeWithContentDescription("Done").performClick()

        compose.waitUntil(20_000) { shows("Chroma key") }
        compose.onNodeWithText("Chroma key").performScrollTo().performClick()
        compose.waitUntil(20_000) { compose.onAllNodes(hasContentDescription("Clean up")).fetchSemanticsNodes().isNotEmpty() }
        slider("Clean up")
        compose.onNodeWithContentDescription("Done").assertIsDisplayed()
    }

    /** Upright on a small phone: the emulator's 320 by 640 dp is under the smallest phones sold. */
    @Test
    fun the_editor_upright_reaches_every_mask_and_chroma_control() {
        val shown = compose.activity.resources.configuration
        Log.i("cutlass-small", "upright ${shown.screenWidthDp} by ${shown.screenHeightDp} dp")
        theEditorReachesMaskAndChroma()
    }

    /** Sideways, where the preview has no grip to give the panel more room. */
    @Test
    fun the_editor_sideways_reaches_every_mask_and_chroma_control() {
        compose.activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        compose.waitUntil(20_000) {
            compose.activity.resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        }
        val shown = compose.activity.resources.configuration
        Log.i("cutlass-small", "sideways ${shown.screenWidthDp} by ${shown.screenHeightDp} dp")
        theEditorReachesMaskAndChroma()
    }

    @Test
    fun the_cover_frame_is_saved_with_the_phone_sideways() {
        compose.activity.requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        compose.waitUntil(20_000) {
            compose.activity.resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE
        }
        compose.setContent { CoverSheet(model) {} }
        compose.waitUntil(20_000) { compose.onAllNodesWithText("Cover").fetchSemanticsNodes().isNotEmpty() }
        compose.waitForIdle()
        slider("Cover frame")
        compose.onNodeWithText("Save this frame").performScrollTo().assertIsDisplayed().performClick()
        settle()
        assertTrue("no cover was saved", model.cover() != null)
    }
}
