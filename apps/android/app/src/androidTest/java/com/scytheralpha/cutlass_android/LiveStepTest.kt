package com.scytheralpha.cutlass_android

import androidx.compose.ui.test.junit4.createComposeRule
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
import uniffi.cutlass_ffi_bindings.TextStyleChange
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * A step of a slider still held changes the preview and not the timeline, so
 * the rows of the whole project are not read again for it; the last step
 * reads them.
 */
@RunWith(AndroidJUnit4::class)
class LiveStepTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        Places.set(target)
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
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
    }

    @Test
    fun a_held_slider_reads_the_rows_once_at_its_end() {
        act { model.edit { it.addText("Hello", "", 0) } }
        val clip = model.lanes.flatMap { it.clips }.single().id
        val rows = model.lanes.size
        // A change the model is not told of: it shows once the rows are read again.
        act { model.tell { it.addText("Behind", "", 0) } }
        assertEquals(rows, model.lanes.size)
        val edits = model.edits
        act { for (size in 20..29) model.styleText(clip, TextStyleChange.Size(size.toDouble()), live = true) }
        assertEquals("the rows were read during the drag", rows, model.lanes.size)
        assertEquals("the panels hear of each step", edits + 10, model.edits)
        act { model.styleText(clip, TextStyleChange.Size(30.0), live = false) }
        assertEquals(rows + 1, model.lanes.size)
        assertEquals(null, model.notice)
    }
}
