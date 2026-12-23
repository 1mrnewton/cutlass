package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.test.TouchInjectionScope
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.getUnclippedBoundsInRoot
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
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
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.RowGroup
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The strip's rows with real touches: each is drawn where Rust laid it out, a kind opens and closes, the rows
 * scroll to both ends, and a held clip goes to the row or the gap it was let go over.
 */
@RunWith(AndroidJUnit4::class)
class StripRowsTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var scratch: File
    private lateinit var model: EditorModel

    @Before
    fun open() {
        Places.set(target)
        scratch = File(target.cacheDir, "rows-${System.nanoTime()}").apply { mkdirs() }
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(30_000) { !model.isOpening }
    }

    @After
    fun close() {
        scope.cancel()
        scratch.deleteRecursively()
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    /** A main clip, `overlays` clips that each take a row of their own, and a title, 20 dp a second. */
    private fun show(overlays: Int) {
        val still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        compose.runOnUiThread {
            model.edit { editor ->
                editor.append(editor.import(still.path))
                repeat(overlays) { editor.addOverlay(editor.import(still.path), 0) }
                editor.addText("Title", "", 0)
            }
            model.selectedClip = null
        }
        settle()
        compose.runOnUiThread { model.zoom(model.pixelSize, 20.0 / 1_000_000 / model.pixelSize, 400.0) }
        compose.setContent {
            Column {
                TimelineStrip(model, onAdd = {}, modifier = Modifier.fillMaxWidth().height(HEIGHT.dp).testTag("strip"))
            }
        }
        settle()
    }

    private fun touch(block: TouchInjectionScope.() -> Unit) {
        compose.onNodeWithTag("strip").performTouchInput(block)
        settle()
    }

    /** The middle of drawn row `row` on the strip, in dp, as Rust laid it out and it shows. */
    private fun middleOf(row: Int) = model.rows[row].let { ROWS + it.top + it.height / 2 + if (row == 0) 0f else model.scrollY }

    private fun tapAt(fromMiddle: Float, y: Float) = touch {
        down(Offset(centerX + fromMiddle.dp.toPx(), y.dp.toPx()))
        advanceEventTime(30)
        up()
    }

    private fun dragUp(points: Float) = touch {
        val start = Offset(centerX - 100.dp.toPx(), 200.dp.toPx())
        down(start)
        for (step in 1..10) {
            advanceEventTime(16)
            moveTo(start - Offset(0f, (points * step / 10).dp.toPx()))
        }
        up()
    }

    /** Hold the clip on drawn row `row` at 40 dp past the playhead, take it to `x`, `y` and let go. */
    private fun holdAndDrag(row: Int, x: Float, y: Float) = touch {
        val start = Offset(centerX + 40.dp.toPx(), middleOf(row).dp.toPx())
        val end = Offset(centerX + x.dp.toPx(), y.dp.toPx())
        down(start)
        advanceEventTime(600)
        for (step in 1..20) {
            moveTo(start + (end - start) * (step / 20f))
            advanceEventTime(16)
        }
        up()
    }

    private fun overlayLanes() =
        model.lanes.filter { it.group == RowGroup.OVERLAYS }.map { lane -> lane.clips.map { it.id } }

    private fun top(description: String) =
        compose.onNodeWithContentDescription(description).getUnclippedBoundsInRoot().top.value

    @Test
    fun a_kind_opens_scrolls_to_both_ends_and_closes() {
        show(overlays = 6)
        assertEquals("main, the overlays and the title", 3, model.rows.size)
        assertTrue(model.rows[1].summary)
        val add = model.addAudioRow!!
        assertEquals(ROWS + add.top.toFloat(), top("Add audio"), 1f)

        tapAt(40f, middleOf(1))
        assertEquals(RowGroup.OVERLAYS, model.rowFocus)
        assertEquals("main and a row for each overlay", 7, model.rows.size)
        assertEquals("the title is a line by main", listOf(RowGroup.TEXT_AND_STICKERS), model.lines.map { it.group })
        assertNull(model.addAudioRow)
        compose.onAllNodesWithContentDescription("Add audio").assertCountEquals(0)

        val icons = "Turn overlay off"
        fun iconMiddles() = List(6) { row ->
            compose.onAllNodesWithContentDescription(icons)[row].getUnclippedBoundsInRoot().let { (it.top + it.bottom).value / 2 }
        }
        iconMiddles().forEachIndexed { row, middle -> assertEquals(middleOf(row + 1), middle, 1f) }

        dragUp(400f)
        val furthest = HEIGHT - ROWS - model.allRowsHeight
        assertTrue("taller than the strip", furthest < 0)
        assertEquals(furthest, model.scrollY, 0.01f)
        iconMiddles().forEachIndexed { row, middle -> assertEquals(middleOf(row + 1), middle, 1f) }

        tapAt(-150f, middleOf(6))
        assertNull("a tap on empty space closes the kind", model.rowFocus)
        assertEquals("three rows fit, so they are not scrolled", 0f, model.scrollY, 0f)

        tapAt(40f, middleOf(1))
        dragUp(400f)
        dragUp(-400f)
        assertEquals(0f, model.scrollY, 0f)

        compose.onAllNodesWithContentDescription(icons)[2].performClick()
        settle()
        assertEquals(listOf(3), model.rows.indices.filter { model.rows[it].lane.off })
    }

    @Test
    fun a_held_overlay_goes_to_the_gap_and_the_row_it_is_let_go_over() {
        show(overlays = 2)
        tapAt(40f, middleOf(1))
        val before = overlayLanes()
        assertEquals(2, before.size)

        // The middle of the gap under the last row.
        holdAndDrag(1, 40f, middleOf(2) + 24f)
        assertEquals("a row of its own under the other", before.reversed(), overlayLanes())

        // On the other row, past the end of its clip.
        val held = model.rows[1].lane.clips.single()
        val width = (held.durationUs * model.pixelSize).toFloat()
        holdAndDrag(1, 40f + width + 8f, middleOf(2))
        assertEquals("both on one row", listOf(listOf(before[0].single(), before[1].single())), overlayLanes())
        assertTrue(model.lanes.none { it.kind == LaneKind.VIDEO && it.clips.isEmpty() && !it.main })
    }

    private companion object {
        const val HEIGHT = 300f

        /** The ruler and the room above main. */
        const val ROWS = 36f
    }
}
