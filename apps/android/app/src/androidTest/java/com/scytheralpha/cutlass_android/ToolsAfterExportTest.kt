package com.scytheralpha.cutlass_android

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.AiModelKind
import uniffi.cutlass_ffi_bindings.PickFeature
import uniffi.cutlass_ffi_bindings.aiModelReady
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.pickModelsReady

/**
 * A tool's model that comes in while an export has the editor: the tool
 * runs once the export ends. It was dropped without a word. Nothing is
 * downloaded here: a stand-in ends at once.
 */
@RunWith(AndroidJUnit4::class)
class ToolsAfterExportTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context

    private suspend fun until(what: String, ready: () -> Boolean) {
        runCatching { withTimeout(30_000) { while (!ready()) delay(20) } }
        assertTrue(what, ready())
    }

    /** Run `body` on the main thread with a project of one photo, given with its clip. */
    private fun withPhoto(body: suspend (EditorModel, String) -> Unit) = runBlocking {
        Places.set(target)
        val still = File(target.cacheDir, "after-${System.nanoTime()}.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val project = createProject(Places.root)
        try {
            withContext(Dispatchers.Main) {
                val model = EditorModel(project, scope)
                try {
                    until("the project opens") { !model.isOpening }
                    model.importFile(still.path)
                    model.settled()
                    assertEquals(null, model.notice?.text)
                    body(model, model.lanes.first { it.main }.clips.single().id)
                } finally {
                    model.close()
                }
            }
        } finally {
            scope.cancel()
            still.delete()
            runCatching { deleteProject(Places.root, project) }
        }
    }

    @Test
    fun an_ai_tool_runs_when_the_export_ends() = withPhoto { model, clip ->
        assumeFalse("the beat model is on this device", aiModelReady(Places.root, AiModelKind.BEATS))
        model.runAI("Auto beats", clip, listOf(AiModelKind.BEATS), { _, _ -> 0L })
        assertNotNull(model.aiAsk)
        assertNotNull(model.beginExport())
        model.acceptAIModel { _, _, _ -> }
        until("the download ends") { model.ai == null }
        delay(300)
        assertNull("the tool ran without the editor", model.aiAsk)
        model.endExport()
        // The model is not really here, so the tool asks for it again: it was run.
        until("the tool was dropped") { model.aiAsk != null }
    }

    @Test
    fun a_picking_tool_runs_when_the_export_ends() = withPhoto { model, clip ->
        assumeFalse("the picking models are on this device", pickModelsReady(Places.root, PickFeature.AI_REMOVE))
        var ran = 0
        var landed = 0
        model.runPicks("AI remove", clip, PickFeature.AI_REMOVE, done = { landed += 1 }) { _, _ -> ran += 1 }
        assertNotNull(model.picks.ask)
        assertNotNull(model.beginExport())
        model.acceptPickModels { _, _, _ -> }
        until("the download ends") { model.picks.work == null }
        delay(300)
        assertEquals("the tool ran while the export had the editor", 0, ran)
        model.endExport()
        until("the tool was dropped") { landed == 1 }
        assertEquals(1, ran)

        // Another export does not run it again.
        assertNotNull(model.beginExport())
        model.endExport()
        model.settled()
        assertEquals(1, ran)
    }

    @Test
    fun speech_is_made_when_the_export_ends() = withPhoto { model, clip ->
        // An emulator has less memory than the voice asks for. The asking is what is looked at, so it is told it has more.
        val memory = Places::class.java.getDeclaredField("memory").apply { isAccessible = true }
        val real = memory.getLong(null)
        memory.setLong(null, 16L shl 30)
        try {
            speechAfterExport(model, clip)
        } finally {
            memory.setLong(null, real)
        }
    }

    private suspend fun speechAfterExport(model: EditorModel, clip: String) {
        model.makeSpeech(clip)
        assumeTrue("the voice model is on this device", model.voiceAsk != null)
        assertNotNull(model.beginExport())
        model.acceptVoiceModel { _, _, _ -> }
        until("the download ends") { model.voiceWork == null }
        model.clearNotice()
        delay(300)
        assertNull(model.notice)
        model.endExport()
        // The model is not really here, so the speech is refused: it was asked for.
        until("the speech was dropped") { model.notice != null && model.voiceWork == null }
    }

    @Test
    fun a_tool_whose_editor_left_during_the_export_does_not_run() = withPhoto { model, clip ->
        assumeFalse("the picking models are on this device", pickModelsReady(Places.root, PickFeature.AI_REMOVE))
        var ran = false
        model.runPicks("AI remove", clip, PickFeature.AI_REMOVE) { _, _ -> ran = true }
        assertNotNull(model.beginExport())
        model.acceptPickModels { _, _, _ -> }
        until("the download ends") { model.picks.work == null }
        model.close()
        model.endExport()
        delay(500)
        assertFalse(ran)
    }
}
