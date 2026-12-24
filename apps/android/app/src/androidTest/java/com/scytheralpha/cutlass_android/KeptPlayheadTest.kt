package com.scytheralpha.cutlass_android

import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.junit4.StateRestorationTester
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.performSemanticsAction
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.yield
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.clock
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/** A project opened again after Android ended the app stands where its playhead was left. */
@RunWith(AndroidJUnit4::class)
class KeptPlayheadTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String

    @Before
    fun prepare() {
        Places.set(target)
        val still = File(File(target.cacheDir, "kept-${System.nanoTime()}").apply { mkdirs() }, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread {
                model.importFile(still.path)
                model.afterSent { done.set(true) }
            }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.notice?.text ?: "no clip", model.hasClips)
        compose.runOnUiThread { model.close() }
        doorIdle()
        still.parentFile?.deleteRecursively()
    }

    @After
    fun close() {
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    private fun doorIdle() {
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
    }

    @Test
    fun a_project_is_open_only_once_its_length_is_known() {
        repeat(5) {
            val length = AtomicLong(-1)
            lateinit var model: EditorModel
            compose.runOnUiThread {
                model = EditorModel(project, scope)
                // Looks between every two steps of the main thread.
                scope.launch {
                    while (model.isOpening) yield()
                    length.set(model.durationUs)
                }
            }
            compose.waitUntil(60_000) { length.get() >= 0 }
            assertTrue("open with no length", length.get() > 0)
            compose.runOnUiThread { model.close() }
            doorIdle()
        }
    }

    @Test
    fun the_playhead_is_where_it_was_after_android_ended_the_app() {
        val summary = listProjects(Places.root).first { it.path == project }
        val ended = StateRestorationTester(compose)
        ended.setContent { EditorScreen(summary) {} }
        compose.waitUntil(60_000) { playhead().first.isNotEmpty() }
        compose.onNodeWithContentDescription("Playhead").performSemanticsAction(SemanticsActions.SetProgress) { it(4f) }
        compose.waitForIdle()
        val (left, length) = playhead()
        assertEquals(clock(4_000_000), left)
        repeat(6) {
            ended.emulateSavedInstanceStateRestore()
            // The project is read, so its length shows.
            compose.waitUntil(60_000) { playhead().second == length }
            compose.waitForIdle()
            assertEquals("after restore ${it + 1}", left, playhead().first)
        }
    }

    /** What the playhead says: the second it is on, and the project's length. */
    private fun playhead(): Pair<String, String> {
        val node = compose.onAllNodes(hasContentDescription("Playhead")).fetchSemanticsNodes().firstOrNull()
        val said = node?.config?.getOrNull(SemanticsProperties.StateDescription) ?: return "" to ""
        return said.substringBefore(" of ") to said.substringAfter(" of ")
    }
}
