package com.scytheralpha.cutlass_android

import androidx.compose.ui.focus.FocusManager
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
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
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ClipPlace
import uniffi.cutlass_ffi_bindings.PlaceChange
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** What a panel shows of a keyed clip is its value at the playhead, however the playhead got there. */
@RunWith(AndroidJUnit4::class)
class PanelReadTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var model: EditorModel
    private lateinit var clip: String

    /** A picture that goes from the middle to (400, 200) in its first two seconds. */
    @Before
    fun prepare() {
        Places.set(target)
        val still = File(File(target.cacheDir, "read-${System.nanoTime()}").apply { mkdirs() }, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        act { model.importFile(still.path) }
        still.parentFile?.deleteRecursively()
        clip = model.lanes.flatMap { it.clips }.single().id
        act {
            model.selectedClip = clip
            model.seek(0)
        }
        act { model.toggleKeyframe() }
        act { model.seek(END) }
        act { model.setPlace(clip, PlaceChange.Position(400.0, 200.0)) }
        assertPlace(400.0, 200.0, truth(END))
        assertPlace(200.0, 100.0, truth(END / 2))
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** Do `work` on the main thread, and wait for what it sent to Rust. */
    private fun act(work: () -> Unit) {
        compose.runOnUiThread(work)
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.notice?.text ?: "", model.notice == null)
    }

    private fun truth(at: Long): ClipPlace? {
        var place: ClipPlace? = null
        act { model.ask({ it.place(clip, at) }) { place = it.getOrThrow() } }
        return place
    }

    private fun assertPlace(x: Double, y: Double, place: ClipPlace?) {
        assertEquals(x, place!!.x, 1.0)
        assertEquals(y, place.y, 1.0)
    }

    @Test
    fun a_scrub_during_a_read_ends_on_the_value_where_it_stopped() {
        act {
            model.seek(END / 2)
            model.place(clip)
            // The playhead moves on while that read is out, and the panel draws again.
            model.seek(END)
            model.place(clip)
        }
        var shown: ClipPlace? = null
        repeat(3) { act { shown = model.place(clip) } }
        assertPlace(400.0, 200.0, shown)
    }

    @Test
    fun a_typed_x_keeps_the_y_the_project_has_there() {
        act { model.seek(0) }
        lateinit var focus: FocusManager
        compose.setContent {
            focus = LocalFocusManager.current
            BasicPanel(model, clip) {}
        }
        compose.onNodeWithContentDescription("X").performClick()
        compose.onNodeWithContentDescription("X").performTextReplacement("50")
        act {
            // The field is left as the playhead lands, before the panel shows the Y there.
            model.seek(END)
            focus.clearFocus()
        }
        assertPlace(50.0, 200.0, truth(END))
        assertPlace(0.0, 0.0, truth(0))
    }

    /** Ask for a value as a panel does, until its answer is in. */
    private fun shown(key: String): String {
        var value = ""
        repeat(2) { act { value = model.reading(key, fallback = "none yet") { "read" } } }
        return value
    }

    @Test
    fun a_value_on_screen_stays_when_hundreds_of_others_are_read() {
        assertEquals("read", shown("open panel"))
        // Every answer that lands draws the panel again, which asks again.
        for (some in (0 until 1000).chunked(50)) {
            act {
                for (other in some) model.reading("other $other", fallback = "none yet") { "read" }
                assertEquals("read", model.reading("open panel", fallback = "none yet") { "read" })
            }
        }
        assertEquals("read", shown("open panel"))
        assertEquals("read", shown("other 0"))
    }

    @Test
    fun a_value_let_go_is_read_again_when_its_panel_opens() {
        assertEquals("read", shown("closed panel"))
        act { model.toggleKeyframe() }
        assertEquals("read", shown("open panel"))
        act { for (other in 0 until 500) model.reading("other $other", fallback = "none yet") { "read" } }
        var first = ""
        act { first = model.reading("closed panel", fallback = "none yet") { "read" } }
        assertEquals("the values of earlier edits are kept for ever", "none yet", first)
        assertEquals("read", shown("closed panel"))
        act { first = model.reading("open panel", fallback = "none yet") { "read" } }
        assertEquals("read", first)
    }

    private companion object {
        const val END = 2_000_000L
    }
}
