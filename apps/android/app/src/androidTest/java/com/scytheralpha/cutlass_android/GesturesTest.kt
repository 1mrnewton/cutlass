package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.test.TouchInjectionScope
import androidx.compose.ui.test.getUnclippedBoundsInRoot
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.pinch
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.RowGroup
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The timeline and preview gestures with real touches: pinch zooms the
 * strip, a long press then a drag reorders main or moves an overlay, a grip
 * trims, a touch the system takes away changes nothing, and a drag and a
 * pinch on the preview move and grow the picture.
 */
@RunWith(AndroidJUnit4::class)
class GesturesTest {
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
        scratch = File(target.cacheDir, "gestures-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(30_000) { !model.isOpening }
        compose.runOnUiThread {
            model.importFile(still.path)
            model.importFile(still.path)
            model.selectedClip = null
            model.seek(0)
        }
        compose.waitUntil(30_000) { model.lanes.firstOrNull { it.main }?.clips?.size == 2 }
        settle()
    }

    @After
    fun close() {
        scope.cancel()
        scratch.deleteRecursively()
    }

    /**
     * Wait for what the test asked of Rust to land, then for the strip to be laid out with it: a zoom or an
     * import returns at once, and a press aimed at the old layout misses its clip.
     */
    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private fun mainClips() = model.lanes.first { it.main }.clips.map { it.id }

    @Test
    fun a_pinch_zooms_the_strip_and_a_held_drag_reorders_main() {
        compose.setContent {
            Column {
                TimelineStrip(model, onAdd = {}, modifier = Modifier.fillMaxWidth().height(300.dp).testTag("strip"))
            }
        }
        compose.waitForIdle()
        val before = model.pixelSize
        compose.onNodeWithTag("strip").performTouchInput {
            val y = 200.dp.toPx()
            pinch(
                start0 = Offset(centerX - 40.dp.toPx(), y),
                end0 = Offset(centerX - 120.dp.toPx(), y),
                start1 = Offset(centerX + 40.dp.toPx(), y),
                end1 = Offset(centerX + 120.dp.toPx(), y),
            )
        }
        settle()
        assertTrue("pinching out zooms in: ${model.pixelSize} after $before", model.pixelSize > before * 1.5)

        // Narrow the clips to about 20 dp a second, inside what the cut allows.
        compose.runOnUiThread { model.zoom(model.pixelSize, 20.0 / 1_000_000 / model.pixelSize, 400.0) }
        settle()
        val order = mainClips()
        assertEquals(2, order.size)
        val firstWidth = (model.lanes.first { it.main }.clips[0].durationUs * model.pixelSize).toFloat()
        compose.onNodeWithTag("strip").performTouchInput {
            val row = (26f + 6f + 28f).dp.toPx()
            val start = Offset(centerX + (firstWidth / 2).dp.toPx(), row)
            down(start)
            advanceEventTime(600)
            for (step in 1..20) {
                moveTo(start + Offset((firstWidth * 1.6f * step / 20).dp.toPx(), 0f))
                advanceEventTime(16)
            }
            up()
        }
        compose.waitForIdle()
        compose.waitUntil(5_000) { mainClips() != order }
        assertEquals(order.reversed(), mainClips())
    }

    private fun mainEnd() = model.lanes.first { it.main }.clips.first().endUs

    /** Select the first clip and put the playhead 40 dp before its end, which is given back. */
    private fun playheadBeforeTheEnd(): Long {
        val end = mainEnd()
        compose.runOnUiThread {
            model.seek(end - (40 / model.pixelSize).toLong())
            model.selectedClip = mainClips().first()
        }
        settle()
        return end
    }

    /** Drag the end of the selected clip to 4 dp from that playhead and leave the finger there. */
    private fun dragEndToThePlayhead() {
        compose.onNodeWithContentDescription("Trim end").performTouchInput {
            down(center)
            for (step in 1..9) {
                moveBy(Offset(-4.dp.toPx(), 0f))
            }
        }
    }

    private fun snapLines() = compose.onAllNodesWithTag("snapLine").fetchSemanticsNodes().size

    @Test
    fun the_snap_line_goes_with_the_finger_however_late_its_answer() {
        compose.setContent {
            Column {
                TimelineStrip(model, onAdd = {}, modifier = Modifier.fillMaxWidth().height(300.dp))
            }
        }

        // Held until Rust has answered: the line shows the edge on the playhead, and goes as the finger lifts.
        playheadBeforeTheEnd()
        dragEndToThePlayhead()
        settle()
        assertEquals("the line while the finger is down", 1, snapLines())
        compose.onNodeWithContentDescription("Trim end").performTouchInput { up() }
        settle()
        assertEquals("the line after the finger lifted", 0, snapLines())

        // Lifted while Rust is busy with something sent before.
        val end = playheadBeforeTheEnd()
        compose.runOnUiThread { model.rust!!.post { Thread.sleep(1_000) } }
        dragEndToThePlayhead()
        compose.onNodeWithContentDescription("Trim end").performTouchInput { up() }
        settle()
        assertTrue("the clip was trimmed", mainEnd() < end)
        assertEquals("the line after a finger that lifted before the answer", 0, snapLines())
    }

    @Test
    fun a_drag_moves_and_a_pinch_grows_the_picture_on_the_preview() {
        compose.setContent {
            Box(Modifier.size(320.dp).testTag("stage")) {
                Box(Modifier.size(320.dp)) { StageOverlay(model) {} }
            }
        }
        compose.runOnUiThread { model.selectedClip = mainClips().first() }
        compose.waitUntil(10_000) { model.stage != null }
        val placed = model.stage!!
        compose.onNodeWithTag("stage").performTouchInput {
            down(center)
            for (step in 1..10) {
                moveTo(center + Offset((6 * step).dp.toPx(), (3 * step).dp.toPx()))
                advanceEventTime(16)
            }
            up()
        }
        compose.waitForIdle()
        compose.waitUntil(5_000) { model.stage?.centerX != placed.centerX }
        val moved = model.stage!!
        assertNotEquals(placed.centerX, moved.centerX)
        assertNotEquals(placed.centerY, moved.centerY)

        compose.onNodeWithTag("stage").performTouchInput {
            pinch(
                start0 = center - Offset(30.dp.toPx(), 0f),
                end0 = center - Offset(90.dp.toPx(), 0f),
                start1 = center + Offset(30.dp.toPx(), 0f),
                end1 = center + Offset(90.dp.toPx(), 0f),
            )
        }
        compose.waitForIdle()
        compose.waitUntil(5_000) { (model.stage?.width ?: 0.0) > moved.width * 1.3 }
        assertTrue(model.stage!!.width > moved.width * 1.3)
    }

    @Test
    fun a_held_overlay_moves_to_another_row_and_time() {
        showOverlays()
        val (held, other) = overlays()
        val length = clip(held).durationUs
        // Half a clip past the end of the other: 30 dp from anything it could be pulled to.
        val travel = dp(length + length / 2)
        hold(held)
        touch {
            dragBy(travel, rowMiddle(other) - rowMiddle(held))
            up()
        }
        settle()
        assertEquals("both on the row it was let go over", 1, lanesOfOverlays().size)
        assertEquals(setOf(held, other), lanesOfOverlays().single().clips.map { it.id }.toSet())
        assertNear("it starts where the finger took it", length + length / 2, clip(held).startUs)
        assertEquals("the other stays", 0L, clip(other).startUs)
        assertOneUndoGoesBack(listOf(held, other))
    }

    @Test
    fun a_dragged_grip_trims_a_main_clip_and_the_next_one_follows() {
        showOverlays()
        val (first, second) = mainClips()
        val before = model.lanes
        val length = clip(first).durationUs
        select(first)
        touch {
            down(endGrip(first))
            dragBy(-20f, 0f)
            up()
        }
        settle()
        assertNear("a second shorter", length - 1_000_000, clip(first).durationUs)
        assertEquals(0L, clip(first).startUs)
        assertEquals("main stays packed", clip(first).endUs, clip(second).startUs)
        undoAll()
        assertEquals(before, model.lanes)
    }

    @Test
    fun a_grip_and_a_clip_brought_back_leave_nothing_to_undo() {
        showOverlays()
        val (first, _) = mainClips()
        val held = overlays().first()
        val before = model.lanes
        select(first)
        touch {
            down(endGrip(first))
            dragBy(-40f, 0f)
            dragBy(40f, 0f)
            up()
        }
        settle()
        assertNull("the clip rests", model.held)
        assertFalse("nothing to undo", undoable())
        select(overlays().last())
        hold(held)
        touch {
            dragBy(60f, 0f)
            dragBy(-60f, 0f)
            up()
        }
        settle()
        assertNull(model.held)
        assertFalse(undoable())
        assertEquals(before, model.lanes)
    }

    @Test
    fun a_move_the_system_takes_away_changes_nothing() {
        showOverlays()
        val (held, other) = overlays()
        val before = model.lanes
        // Both overlays start at time zero, so the grips rest at one place.
        val rests = left("Trim start")
        hold(held)
        touch {
            dragBy(dp(clip(held).durationUs * 3 / 2), rowMiddle(other) - rowMiddle(held))
        }
        assertTrue("it is off its place while held", left("Trim start") > rests + 60)
        touch { cancel() }
        settle()
        assertEquals(before, model.lanes)
        assertFalse("nothing to undo", undoable())
        assertEquals("drawn where it rests", rests, left("Trim start"), 1f)

        // The clip can be held again after.
        select(other)
        hold(held)
        touch {
            dragBy(0f, rowMiddle(other) - rowMiddle(held) + 24f)
            up()
        }
        settle()
        assertEquals(listOf(other, held), overlays())
    }

    @Test
    fun a_reorder_the_system_takes_away_changes_nothing() {
        show()
        val order = mainClips()
        val (first, second) = order
        val before = model.lanes
        // The squares are 58 dp apart: well past the second one's place.
        fun drag(end: TouchInjectionScope.() -> Unit) {
            select(second)
            hold(first)
            touch { dragBy(90f, 0f) }
            assertEquals("main is folded with room for it after the other", 1, model.held?.squares?.place?.toInt())
            touch(end)
            settle()
            assertNull("main is folded no more", model.held)
        }
        drag { cancel() }
        assertEquals(before, model.lanes)
        assertFalse("nothing to undo", undoable())

        // The clip can be held again after, and dragged away and back it changes nothing either.
        select(second)
        hold(first)
        touch {
            dragBy(90f, 0f)
            dragBy(-90f, 0f)
            up()
        }
        settle()
        assertEquals(before, model.lanes)
        assertFalse("still nothing to undo", undoable())

        drag { up() }
        assertEquals(listOf(second, first), mainClips())
        undoAll()
        assertEquals(before, model.lanes)
    }

    @Test
    fun a_main_clip_held_near_a_side_scrolls_the_squares_to_the_last_place() {
        val still = File(scratch, "pattern.png").path
        compose.runOnUiThread {
            model.edit { editor -> repeat(10) { editor.append(editor.import(still)) } }
        }
        show()
        val order = mainClips()
        assertEquals("more squares than the strip holds", 12, order.size)
        val held = order.first()
        hold(held)
        // The held square stops at the add button, over the fourth place or so, and the finger rests.
        touch { dragBy((width / 2f).toDp().value - 40f, 0f) }
        compose.waitUntil(20_000) { model.held?.squares?.place?.toInt() == 11 }
        assertEquals("time stays", 0L, model.playheadUs)
        touch { up() }
        settle()
        assertNull(model.held)
        assertEquals(order.drop(1) + held, mainClips())
        undoAll()
        assertEquals(order, mainClips())
    }

    @Test
    fun a_trim_the_system_takes_away_changes_nothing() {
        showOverlays()
        val (first, second) = mainClips()
        select(first)
        val before = model.lanes
        val rests = left("Trim end")
        touch {
            down(endGrip(first))
            dragBy(-20f, 0f)
        }
        assertEquals("the edge follows the finger", rests - 20, left("Trim end"), 1f)
        touch { cancel() }
        settle()
        assertEquals(before, model.lanes)
        assertFalse("nothing to undo", undoable())
        assertEquals("drawn where it rests", rests, left("Trim end"), 1f)
        assertEquals(clip(first).endUs, clip(second).startUs)
    }

    @Test
    fun a_slip_the_system_takes_away_changes_nothing() {
        val sound = File(scratch, "tone.wav").apply { writeBytes(wav(seconds = 8)) }
        compose.runOnUiThread {
            model.edit { editor ->
                val clip = editor.append(editor.import(sound.path))
                // Room to slip: two seconds of sound past its end.
                editor.trim(clip, false, 6_000_000, 0, 0)
            }
        }
        show()
        val held = model.lanes.first { it.kind == LaneKind.AUDIO }.clips.single().id
        select(held)
        compose.runOnUiThread { model.slipClip = held }
        compose.waitForIdle()
        fun media() = model.offMain!!.slipLook(held, 0, 0, 1, model.pixelSize, 40.0).startUs
        val before = media()
        fun drag(end: TouchInjectionScope.() -> Unit) {
            touch {
                down(at(40f, rowMiddle(held)))
                dragBy(-20f, 0f)
                end()
            }
            settle()
        }
        drag { cancel() }
        assertEquals("the media stays", before, media())
        assertFalse("nothing to undo", undoable())
        // The same drag, let go, slides it.
        drag { up() }
        assertNear("a second later in the media", before + 1_000_000, media())
        assertTrue(undoable())
    }

    @Test
    fun a_clip_held_near_a_side_slides_time_and_lands_where_it_shows() {
        showOverlays()
        val (held, other) = overlays()
        hold(held)
        var travel = 0f
        touch {
            // From 30 dp past the middle to 10 dp off the right side.
            travel = (width / 2f).toDp().value - 40f
            dragBy(travel, 0f)
        }
        compose.waitUntil(20_000) { model.playheadUs == model.durationUs }
        compose.waitForIdle()
        touch { up() }
        settle()
        assertNull(model.held)
        assertNear(
            "the finger's travel and the time that slid under it",
            model.playheadUs + (travel / model.pixelSize).toLong(),
            clip(held).startUs,
        )
        assertEquals(listOf(held, other), overlays())
        undoAll()
    }

    @Test
    fun a_held_clip_outlives_an_edit_to_it_and_not_its_removal() {
        showOverlays()
        val (held, other) = overlays()
        hold(held)
        val travel = dp(clip(held).durationUs * 3 / 2)
        touch { dragBy(travel / 2, 0f) }
        compose.runOnUiThread { model.edit { it.setVolume(held, 0.5) } }
        settle()
        assertEquals(0.5, clip(held).volume, 0.0)
        touch {
            dragBy(travel / 2, 0f)
            up()
        }
        settle()
        assertNear("still under the finger after the edit", clip(held).durationUs * 3 / 2, clip(held).startUs)

        val moved = model.lanes
        select(held)
        hold(other)
        touch { dragBy(travel, 0f) }
        compose.runOnUiThread { model.edit { it.remove(other) } }
        settle()
        assertNull("gone, so not held", model.held)
        touch { up() }
        settle()
        assertEquals(listOf(held), overlays())
        compose.runOnUiThread { model.undo() }
        settle()
        assertEquals("only the removal was recorded", moved, model.lanes)
    }

    /** Main, and two overlays from time zero on rows of their own with their kind open, 20 dp a second. */
    private fun showOverlays() {
        val still = File(scratch, "pattern.png").path
        compose.runOnUiThread {
            model.edit { editor -> repeat(2) { editor.addOverlay(editor.import(still), 0) } }
        }
        show()
        select(overlays().last())
        assertEquals(RowGroup.OVERLAYS, model.rowFocus)
    }

    /** The strip at 20 dp a second with nothing to undo. */
    private fun show() {
        settle()
        compose.runOnUiThread {
            model.tell { it.clearUndoHistory() }
            model.zoom(model.pixelSize, 20.0 / 1_000_000 / model.pixelSize, 400.0)
        }
        compose.setContent {
            Column {
                TimelineStrip(model, onAdd = {}, modifier = Modifier.fillMaxWidth().height(300.dp).testTag("strip"))
            }
        }
        settle()
        assertFalse(undoable())
    }

    private fun select(clip: String) {
        compose.runOnUiThread { model.selectedClip = clip }
        settle()
    }

    private fun undoable() = model.offMain!!.undoState().canUndo

    private fun undoAll() {
        assertTrue(undoable())
        compose.runOnUiThread { model.undo() }
        settle()
        assertFalse("one step", undoable())
    }

    private fun assertOneUndoGoesBack(overlays: List<String>) {
        undoAll()
        assertEquals(overlays, overlays())
        assertTrue(overlays.all { clip(it).startUs == 0L })
    }

    private fun lanesOfOverlays(): List<Lane> = model.lanes.filter { it.group == RowGroup.OVERLAYS }

    /** The overlays, top row first. */
    private fun overlays() = lanesOfOverlays().flatMap { lane -> lane.clips.map { it.id } }

    private fun clip(id: String) = model.lanes.flatMap { it.clips }.first { it.id == id }

    private fun dp(time: Long) = (time * model.pixelSize).toFloat()

    /** Within a pixel's time: a touch lands on whole pixels, and a drag's time is cut to one microsecond. */
    private fun assertNear(message: String, expected: Long, actual: Long) =
        assertEquals(message, expected.toFloat() / 1_000_000, actual.toFloat() / 1_000_000, 0.06f)

    private fun left(description: String) =
        compose.onNodeWithContentDescription(description).getUnclippedBoundsInRoot().left.value

    /** The middle of the row `clip` is drawn on, in dp down the strip. */
    private fun rowMiddle(clip: String): Float {
        val row = model.rows.first { row -> row.lane.clips.any { it.id == clip } }
        // The ruler and the room above main.
        return 36f + row.top + row.height / 2 + if (row.lane.main) 0f else model.scrollY
    }

    private fun touch(block: TouchInjectionScope.() -> Unit) {
        compose.onNodeWithTag("strip").performTouchInput(block)
        compose.waitForIdle()
    }

    /** `x` dp past the playhead, `y` dp down the strip. */
    private fun TouchInjectionScope.at(x: Float, y: Float) = Offset(centerX + x.dp.toPx(), y.dp.toPx())

    private fun TouchInjectionScope.endGrip(clip: String) = at(dp(clip(clip).endUs) - 6f, rowMiddle(clip))

    /**
     * Press on the middle of `clip` until it lifts. Not of the selected one: on clips this short its grips take a
     * finger there.
     */
    private fun hold(clip: String) {
        touch { down(at(dp(clip(clip).startUs + clip(clip).durationUs / 2), rowMiddle(clip))) }
        compose.mainClock.advanceTimeBy(600)
        touch { move() }
    }

    private fun TouchInjectionScope.dragBy(x: Float, y: Float) {
        repeat(20) {
            moveBy(Offset((x / 20).dp.toPx(), (y / 20).dp.toPx()))
        }
    }

    /** A quiet mono tone, 16 bits at 8 kHz. */
    private fun wav(seconds: Int): ByteArray {
        val samples = 8_000 * seconds
        val bytes = ByteBuffer.allocate(44 + samples * 2).order(ByteOrder.LITTLE_ENDIAN)
        bytes.put("RIFF".toByteArray()).putInt(36 + samples * 2).put("WAVEfmt ".toByteArray())
        bytes.putInt(16).putShort(1).putShort(1).putInt(8_000).putInt(16_000).putShort(2).putShort(16)
        bytes.put("data".toByteArray()).putInt(samples * 2)
        repeat(samples) { bytes.putShort((if (it % 40 < 20) 2_000 else -2_000).toShort()) }
        return bytes.array()
    }
}
