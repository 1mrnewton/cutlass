package com.scytheralpha.cutlass_android

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.hasText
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
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The bottom of the editor while it changes from one thing to another:
 * the panel that opens is there once, and what it set up when it opened
 * is still set when the change has ended.
 */
@RunWith(AndroidJUnit4::class)
class BottomTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var still: File

    @Before
    fun prepare() {
        Places.set(target)
        val scratch = File(target.cacheDir, "bottom-${System.nanoTime()}").apply { mkdirs() }
        still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
    }

    @After
    fun close() {
        scope.cancel()
    }

    private fun settle(model: EditorModel) {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        compose.waitForIdle()
    }

    @Test
    fun slip_stays_on_after_its_panel_has_slid_in() {
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        settle(model)
        val clip = model.lanes.flatMap { it.clips }.first().id
        compose.runOnUiThread { model.selectedClip = clip }
        settle(model)

        var panel by mutableStateOf<Panel?>(null)
        compose.setContent {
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
        compose.waitForIdle()
        assertEquals(null, model.slipClip)

        // Open Slip and let the change run to its end, by the test's own clock.
        compose.mainClock.autoAdvance = false
        compose.runOnUiThread { panel = Panel.Slip }
        compose.mainClock.advanceTimeByFrame()
        // Half way, the bar that leaves and the panel that enters are both there.
        compose.mainClock.advanceTimeBy(60)
        assertEquals("one Slip page while it slides in", 1, pages())
        assertEquals(clip, model.slipClip)
        compose.mainClock.advanceTimeBy(1_000)
        compose.mainClock.autoAdvance = true
        compose.waitForIdle()

        assertEquals("one Slip page", 1, pages())
        assertEquals("the drag that slides the footage was switched off", clip, model.slipClip)

        // Closing it switches the drag back at once, while the page still fades out.
        compose.mainClock.autoAdvance = false
        compose.runOnUiThread { panel = null }
        compose.mainClock.advanceTimeByFrame()
        compose.mainClock.advanceTimeBy(60)
        assertEquals("the page is still fading out", 1, pages())
        assertEquals("a drag begun while the page fades still slides the footage", null, model.slipClip)
        compose.mainClock.advanceTimeBy(1_000)
        compose.mainClock.autoAdvance = true
        compose.waitForIdle()
        assertEquals(0, pages())
        assertEquals(null, model.slipClip)
        compose.runOnUiThread { model.close() }
    }

    private fun pages(): Int =
        compose.onAllNodes(hasText("Drag the clip to slide its footage. It keeps its place and length."))
            .fetchSemanticsNodes().size
}
