package com.scytheralpha.cutlass_android

import androidx.activity.ComponentActivity
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsSelected
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.isToggleable
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlin.math.abs
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ClipSpeed
import uniffi.cutlass_ffi_bindings.CurvePoint
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.curveHeight
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.speedCurvePresets

/**
 * Speed where the panel has less height than its controls: a swipe up or
 * down over the curve's graph or the speed scale scrolls the panel to the
 * rows below, and changes no speed. Both took every touch from its first
 * press, so on a phone held sideways the graph, as wide as the panel and
 * taller than the room, left nowhere to scroll from, and each try dragged a
 * point or set a speed.
 *
 * And the page Speed opens on: Curve for a clip that has one.
 */
@RunWith(AndroidJUnit4::class)
class SpeedScrollTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val projects = ArrayList<String>()
    private lateinit var scratch: File
    private lateinit var model: EditorModel
    private lateinit var clip: String

    private fun opened(): EditorModel {
        val project = createProject(Places.root).also { projects += it }
        lateinit var made: EditorModel
        compose.runOnUiThread { made = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !made.isOpening }
        return made
    }

    /** A project whose one clip is a video: a curve is for video only. */
    @Before
    fun open() {
        Places.set(target)
        scratch = File(target.cacheDir, "speed-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val first = opened()
        compose.runOnUiThread { first.importFile(still.path) }
        settle(first)
        val movie = File(scratch, "speed.mp4")
        runBlocking(Dispatchers.Main) {
            first.shorten(1_000_000)
            val editor = first.beginExport()!!
            withContext(Dispatchers.Default) {
                editor.export(
                    movie.path,
                    720u,
                    object : ExportProgress {
                        override fun progress(done: ULong, total: ULong) = true
                    },
                )
            }
            first.endExport()
            first.settled()
            first.close()
        }
        model = opened()
        compose.runOnUiThread { model.importFile(movie.path) }
        settle()
        clip = model.selectedClip ?: error(model.notice?.text ?: "no video clip")
    }

    @After
    fun close() {
        if (::model.isInitialized) compose.runOnUiThread { model.close() }
        scope.cancel()
        scratch.deleteRecursively()
        for (project in projects) runCatching { deleteProject(Places.root, project) }
    }

    private fun settle(which: EditorModel = model) {
        runBlocking(Dispatchers.Main) { which.settled() }
        compose.waitForIdle()
    }

    private var panel by mutableStateOf<Panel?>(null)

    /** The editor's bottom in the 230 dp a phone held sideways leaves it, with Speed open. */
    private fun speedPanel() {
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
        compose.runOnUiThread { panel = Panel.Speed }
        settle()
    }

    /** The clip's speed as the panel last read it. */
    private fun speed(): ClipSpeed {
        settle()
        var read: ClipSpeed? = null
        compose.runOnUiThread { read = model.clipSpeed(clip) }
        settle()
        compose.runOnUiThread { read = model.clipSpeed(clip) }
        return read ?: error("the clip's speed was not read")
    }

    private fun length(): Long {
        settle()
        return model.durationUs
    }

    private val pitch get() = compose.onNode(hasContentDescription("Change audio pitch") and isToggleable())
    private val graph get() = compose.onNode(hasContentDescription("Speed curve"))
    private val scale get() = compose.onNode(
        hasContentDescription("Speed") and SemanticsMatcher.keyIsDefined(SemanticsProperties.ProgressBarRangeInfo),
    )

    /** How far down the screen the node's top is. */
    private fun SemanticsNodeInteraction.top(): Float = fetchSemanticsNode().layoutInfo.coordinates.positionInRoot().y

    /** The middle of the widest gap between two points of `curve`, in the graph's own coordinates, clear of both. */
    private fun gap(curve: List<CurvePoint>): Float {
        val widest = (0 until curve.size - 1).maxBy { place(curve[it + 1]).x - place(curve[it]).x }
        val left = place(curve[widest]).x
        val right = place(curve[widest + 1]).x
        assertTrue("no gap between points is wider than a finger's reach of both", right - left > 46 * density)
        return (left + right) / 2
    }

    private val density get() = compose.density.density

    /** The part of the node in sight, in the node's own coordinates. */
    private fun SemanticsNodeInteraction.inSight(): Rect {
        val node = fetchSemanticsNode()
        val origin = node.layoutInfo.coordinates.positionInRoot()
        return node.boundsInRoot.translate(-origin.x, -origin.y)
    }

    /** Where the graph draws `point`, in the graph's own coordinates. */
    private fun place(point: CurvePoint): Offset {
        val size = graph.fetchSemanticsNode().size
        val pad = 10 * density
        val width = size.width - 2 * pad
        val height = size.height - 2 * pad
        return Offset(pad + point.x.toFloat() * width, size.height - pad - curveHeight(point.y).toFloat() * height)
    }

    /** A swipe of `by` over the node from `from`, in steps as a finger makes them. */
    private fun SemanticsNodeInteraction.drag(from: Offset, by: Offset) {
        performTouchInput {
            down(from)
            repeat(10) { step -> moveTo(from + by * ((step + 1) / 10f)) }
            up()
        }
        settle()
    }

    @Test
    fun a_swipe_over_the_curve_scrolls_to_the_pitch_switch_and_shapes_nothing() {
        speedPanel()
        compose.onNodeWithText("Curve").performClick()
        settle()
        compose.onNodeWithText(speedCurvePresets().first().label).performScrollTo().performClick()
        val curve = speed().curve
        assertTrue("the preset gave the clip a curve", curve.size >= 3)
        val long = length()

        graph.performScrollTo()
        compose.waitForIdle()
        val sight = graph.inSight()
        val reach = 22 * density
        assertTrue("the graph is in sight ($sight)", sight.height > 3 * reach)

        // In the column of a point, well above or below it: once this took the point.
        val point = curve[curve.size / 2]
        val at = place(point)
        val low = sight.bottom - 6 * density
        val high = sight.top + 6 * density
        val start = Offset(at.x, if (abs(low - at.y) > abs(high - at.y)) low else high)
        assertTrue("the swipe starts clear of the point ($start, $at)", abs(start.y - at.y) > reach)
        // Up when started low, down when started high: both are the panel's.
        graph.drag(start, Offset(0f, if (start.y == low) -60 * density else 60 * density))
        assertEquals("a swipe over the graph shaped the curve", curve, speed().curve)
        assertEquals("a swipe over the graph changed the clip's length", long, length())

        // Up from the bottom of the graph, between two points.
        graph.performScrollTo()
        compose.waitForIdle()
        val before = graph.top()
        graph.drag(Offset(gap(curve), graph.inSight().bottom - 6 * density), Offset(0f, -120 * density))
        assertTrue("a swipe up over the graph did not scroll the panel", graph.top() < before - 20 * density)
        pitch.assertIsDisplayed()
        assertEquals("a swipe over the graph shaped the curve", curve, speed().curve)
        assertEquals("a swipe over the graph changed the clip's length", long, length())

        // A finger on a point still drags it, up or down too.
        graph.performScrollTo()
        compose.waitForIdle()
        val held = place(point)
        assertTrue("the point is in sight ($held in ${graph.inSight()})", graph.inSight().contains(held))
        val toward = if (held.y - graph.inSight().top > 40 * density) -30 * density else 30 * density
        graph.drag(held, Offset(0f, toward))
        val shaped = speed().curve
        assertEquals("a drag on a point adds none", curve.size, shaped.size)
        assertNotEquals("a drag on a point moves it", point.y, shaped[curve.size / 2].y, 1e-9)

        // And a tap off the points adds one.
        graph.performScrollTo()
        compose.waitForIdle()
        graph.performTouchInput {
            down(Offset(gap(shaped), graph.inSight().center.y))
            up()
        }
        assertEquals("a tap off the points adds one", shaped.size + 1, speed().curve.size)
    }

    /** The page of `label` shows. The curves to pick are on Curve only, the scale on Normal only. */
    private fun assertPage(label: String) {
        settle()
        compose.onNodeWithText(label).assertIsSelected()
        (if (label == "Curve") compose.onNodeWithText("None") else scale).assertExists()
    }

    @Test
    fun a_clip_on_a_curve_opens_on_the_curve_the_first_time() {
        // Not read here first: the panel's own read must be the clip's first.
        compose.runOnUiThread { model.setSpeedPreset(clip, speedCurvePresets().first().id) }
        settle()
        speedPanel()
        assertPage("Curve")
        assertTrue("the clip has a curve", speed().curve.isNotEmpty())

        // Later reads leave the page the user is on.
        compose.runOnUiThread { model.setSpeedCurve(clip, emptyList()) }
        assertPage("Curve")
        compose.runOnUiThread { model.undo() }
        compose.onNodeWithText("Normal").performClick()
        for (on in listOf(true, false)) compose.runOnUiThread { model.setChangePitch(clip, on) }
        assertPage("Normal")
        assertTrue("the clip kept its curve", speed().curve.isNotEmpty())
    }

    @Test
    fun a_clip_at_one_speed_opens_on_normal() {
        speedPanel()
        assertPage("Normal")
    }

    @Test
    fun a_swipe_over_the_speed_scale_scrolls_the_panel_and_sets_no_speed() {
        speedPanel()
        val was = speed().speed
        val long = length()
        scale.performScrollTo()
        compose.waitForIdle()
        val middle = scale.inSight().center
        scale.drag(Offset(middle.x * 1.5f, middle.y), Offset(0f, -60 * density))
        assertEquals("a swipe up over the scale set a speed", was, speed().speed, 1e-9)
        scale.performScrollTo()
        compose.waitForIdle()
        scale.drag(Offset(middle.x * 1.5f, scale.inSight().center.y), Offset(0f, 60 * density))
        assertEquals("a swipe down over the scale set a speed", was, speed().speed, 1e-9)
        assertEquals(long, length())

        // Along the scale it follows the finger.
        scale.performScrollTo()
        compose.waitForIdle()
        scale.drag(Offset(middle.x * 0.5f, scale.inSight().center.y), Offset(middle.x, 3 * density))
        val dragged = speed().speed
        assertNotEquals("a drag along the scale sets the speed", was, dragged, 1e-9)

        // And a tap moves the thumb there.
        scale.performScrollTo().performTouchInput {
                down(Offset(width * 0.1f, centerY))
                up()
            }
        assertNotEquals("a tap on the scale sets the speed", dragged, speed().speed, 1e-9)
    }
}
