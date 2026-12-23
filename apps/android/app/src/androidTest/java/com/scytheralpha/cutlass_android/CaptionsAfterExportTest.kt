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
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeFalse
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** A speech model that comes in while an export has the editor: its clip is heard once the export ends. */
@RunWith(AndroidJUnit4::class)
class CaptionsAfterExportTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context

    private suspend fun until(what: String, ready: () -> Boolean) {
        runCatching { withTimeout(30_000) { while (!ready()) delay(20) } }
        assertTrue(what, ready())
    }

    /** Run `body` on the main thread, an export under way and the model's download just ended. */
    private fun withModelInDuringExport(body: suspend (EditorModel) -> Unit) = runBlocking {
        Places.set(target)
        val still = File(File(target.cacheDir, "heard-${System.nanoTime()}").apply { mkdirs() }, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val project = createProject(Places.root)
        try {
            withContext(Dispatchers.Main) {
                val model = EditorModel(project, scope)
                until("the project opens") { !model.isOpening }
                model.importFile(still.path)
                model.settled()
                model.captions()
                assumeFalse("the speech model is on this device", model.speech != null)
                assertTrue(model.askSpeechModel)
                assertNotNull(model.beginExport())
                var downloaded = false
                // Stands in for the download: nothing is fetched.
                model.acceptSpeechModel { _, _, _ -> downloaded = true }
                until("the download ends") { downloaded }
                delay(300)
                assertNotNull("the banner went before the captions came", model.speech)
                body(model)
                model.close()
            }
        } finally {
            scope.cancel()
            still.parentFile?.deleteRecursively()
            runCatching { deleteProject(Places.root, project) }
        }
    }

    @Test
    fun the_clip_is_heard_when_the_export_ends() = withModelInDuringExport { model ->
        model.clearNotice()
        model.endExport()
        // The model is not really here, so hearing the clip is refused; that
        // it was tried and is over is what this looks for.
        until("the captions are stuck") { model.speech == null }
        assertNotNull("the clip was not heard", model.notice)
        model.captions()
        assertTrue("captions cannot be asked for again", model.askSpeechModel)
    }

    @Test
    fun stopped_while_the_export_runs_it_is_not_heard() = withModelInDuringExport { model ->
        model.stopSpeech()
        assertNull(model.speech)
        model.clearNotice()
        model.endExport()
        model.settled()
        delay(300)
        assertNull(model.speech)
        assertEquals(null, model.notice)
    }
}
