package com.scytheralpha.cutlass_android

import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.graphics.toPixelMap
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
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
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.Background
import uniffi.cutlass_ffi_bindings.backgroundDesigns
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The Background panel's Designs tab on the phone: a tile puts its drawn
 * background behind the clip, another section shows other tiles, None takes
 * it off, and the panel opens again on the design the project has.
 */
@RunWith(AndroidJUnit4::class)
class BackgroundPanelTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var model: EditorModel

    @Before
    fun open() {
        Places.set(target)
        val scratch = File(target.cacheDir, "background-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        settle()
        assertTrue(model.notice?.text ?: "", model.hasClips)
        compose.runOnUiThread { model.setRatio("9:16") }
        settle()
    }

    @After
    fun close() {
        scope.cancel()
    }

    /** Wait for every call sent to Rust so far, the reads its answers send, then the screen. */
    private fun settle() {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        compose.waitForIdle()
    }

    /** The color at the top left of the picture, which is above the clip. */
    private fun corner(): Int? = model.picture?.toPixelMap()?.let { it[1, 1].toArgb() }

    @Test
    fun a_design_goes_behind_the_clip_and_none_takes_it_off() {
        val designs = backgroundDesigns()
        val first = designs.first()
        val other = designs.first { it.group != first.group }
        compose.setContent { BackgroundPanel(model) {} }
        settle()
        compose.waitUntil(30_000) { model.picture != null }
        val bare = corner()

        compose.onNodeWithText("Designs").performClick()
        settle()
        compose.onNodeWithContentDescription(first.name).performScrollTo().performClick()
        settle()
        assertEquals(Background.Pattern(first.name), model.background)
        compose.onNodeWithContentDescription(first.name).assertIsSelected()
        compose.waitUntil(30_000) { corner() != bare }
        assertNotEquals("the design draws above the clip", bare, corner())

        compose.onAllNodesWithContentDescription(other.name).assertCountEquals(0)
        compose.onNodeWithText(other.group).performScrollTo().performClick()
        settle()
        compose.onAllNodesWithContentDescription(first.name).assertCountEquals(0)
        compose.onNodeWithContentDescription(other.name).performScrollTo().performClick()
        settle()
        assertEquals(Background.Pattern(other.name), model.background)

        compose.runOnUiThread { model.undo() }
        settle()
        assertEquals("one undo step", Background.Pattern(first.name), model.background)

        compose.onNodeWithContentDescription("None").performScrollTo().performClick()
        settle()
        assertEquals(Background.None, model.background)
    }

    @Test
    fun the_panel_opens_on_the_design_the_project_has() {
        val last = backgroundDesigns().last()
        compose.runOnUiThread { model.setBackground(Background.Pattern(last.name)) }
        settle()
        compose.setContent { BackgroundPanel(model) {} }
        settle()
        compose.onNodeWithText(last.group).assertIsSelected()
        compose.onNodeWithContentDescription(last.name).assertIsSelected()
    }
}
