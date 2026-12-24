package com.scytheralpha.cutlass_android

import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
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
import org.junit.Assume.assumeFalse
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.PickFeature
import uniffi.cutlass_ffi_bindings.RemoveBgMode
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.pickModelsReady
import uniffi.cutlass_ffi_bindings.setPicksOnCpu

/**
 * Stop while Remove BG cuts a clip: the setting is an edit of its own, made
 * before the cutting, so the panel shows it, with the way to finish it or to
 * turn it off, and the project keeps it.
 */
@RunWith(AndroidJUnit4::class)
class StoppedPickTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var model: EditorModel
    private lateinit var clip: String
    private var weights = emptyList<File>()

    @Before
    fun prepare() {
        Places.set(target)
        // A phone that has the real model cuts the picture before Stop is seen.
        assumeFalse(pickModelsReady(Places.root, PickFeature.AUTO_REMOVAL_PHOTO))
        // Stand-ins the app takes for the models: the job starts, and does not get far.
        weights = listOf("matting/birefnet_lite.safetensors", "humanseg/pphumanseg-lite.safetensors")
            .map { File(Places.root, "Models/$it") }
            .filterNot { it.exists() }
        for (file in weights) {
            file.parentFile?.mkdirs()
            file.writeText("x")
        }
        assertTrue(pickModelsReady(Places.root, PickFeature.AUTO_REMOVAL))
        // Checking an emulator's GPU takes minutes.
        setPicksOnCpu(true)
        val still = File(File(target.cacheDir, "stopped-pick").apply { mkdirs() }, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        act { model.importFile(still.path) }
        still.parentFile?.deleteRecursively()
        clip = model.lanes.flatMap { it.clips }.single().id
        act { model.selectedClip = clip }
    }

    @After
    fun close() {
        if (::model.isInitialized) compose.runOnUiThread { model.close() }
        scope.cancel()
        setPicksOnCpu(false)
        for (file in weights) file.delete()
        if (::project.isInitialized) runCatching { deleteProject(Places.root, project) }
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

    /** Turn Auto on and press Stop before the job is through. */
    private fun stopAuto() {
        compose.runOnUiThread {
            model.setAutoRemoval(clip, true)
            assertEquals("Remove BG", model.picks.work?.tool)
            model.stopPicks()
        }
        compose.waitUntil(60_000) { model.picks.work == null }
        act {}
    }

    @Test
    fun the_panel_shows_what_a_stopped_job_was_set_to() {
        compose.setContent { RemoveBgPanel(model, clip) {} }
        compose.waitUntil(30_000) { model.removeBgState(clip)?.mode == RemoveBgMode.OFF }
        stopAuto()
        compose.waitUntil(10_000) { model.removeBgState(clip)?.mode == RemoveBgMode.AUTO }
        assertEquals(false, model.removeBgState(clip)?.made)
        assertEquals(null, model.notice)

        // The way to finish it goes on with the model Auto has, and asks for no other.
        compose.onNodeWithText("Cut the clip").performClick()
        compose.waitForIdle()
        assertEquals(null, model.picks.ask?.question)
        compose.waitUntil(60_000) { model.picks.work == null }
        act {}

        // Off is no longer the choice shown, so it can be tapped.
        compose.onNodeWithText("Off").performClick()
        act {}
        compose.waitUntil(10_000) { model.removeBgState(clip)?.mode == RemoveBgMode.OFF }
    }

    @Test
    fun the_project_keeps_what_a_stopped_job_was_set_to() {
        stopAuto()
        compose.runOnUiThread { model.close() }
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.waitUntil(10_000) {
            var mode: RemoveBgMode? = null
            compose.runOnUiThread { mode = model.removeBgState(clip)?.mode }
            mode != null
        }
        act {}
        assertEquals(RemoveBgMode.AUTO, model.removeBgState(clip)?.mode)
    }
}
