package com.scytheralpha.cutlass_android

import android.Manifest
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.os.Build
import android.view.View
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The export holds the app up, and the screen on, from the tap on Export
 * through the sounds cleaned before the first frame, but not while only
 * the question before the voice model's download waits. Android refuses a foreground service
 * to an app that is not in front, so one first asked for when the cleaning
 * ended was refused, and the app ended, whenever the screen had slept by
 * then.
 */
@RunWith(AndroidJUnit4::class)
class ExportHoldTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var still: File

    @Before
    fun prepare() {
        Places.set(target)
        // Not granted, the sheet asks, and the question would cover the test.
        if (Build.VERSION.SDK_INT >= 33) {
            instrumentation.uiAutomation.grantRuntimePermission(target.packageName, Manifest.permission.POST_NOTIFICATIONS)
        }
        val scratch = File(target.cacheDir, "hold-${System.nanoTime()}").apply { mkdirs() }
        still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
    }

    @After
    fun close() {
        ExportService.end(target)
        scope.cancel()
    }

    @Suppress("DEPRECATION")
    private fun foreground(): Boolean =
        target.getSystemService(ActivityManager::class.java)
            .getRunningServices(Int.MAX_VALUE)
            .any { it.service.className == ExportService::class.java.name && it.foreground }

    private fun waitFor(what: String, check: () -> Boolean) {
        val deadline = System.currentTimeMillis() + 10_000
        while (!check() && System.currentTimeMillis() < deadline) Thread.sleep(50)
        assertTrue(what, check())
    }

    /** A project with one photo, so there is something to export. */
    private fun project(): EditorModel {
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.notice?.text ?: "no clip", model.hasClips)
        runBlocking(Dispatchers.Main) { model.shorten() }
        return model
    }

    /** Show the sheet over `sounds` and tap Export. The view whose screen-on flag the sheet sets. */
    private fun export(
        model: EditorModel,
        sounds: ExportSounds,
        beside: @Composable () -> Unit = {},
        save: suspend (Context, File, suspend () -> Boolean) -> ExportSheetSave = ::saveExportToMovies,
    ): View {
        lateinit var view: View
        compose.setContent {
            view = LocalView.current
            beside()
            ExportSheet(model, "Test", sounds, save) {}
        }
        compose.waitForIdle()
        assertFalse("nothing holds the app before the tap", foreground())
        compose.onNode(hasText("Export") and hasClickAction()).performScrollTo().performClick()
        return view
    }

    private fun stopInTheNotification() {
        target.startService(Intent(target, ExportService::class.java).setAction(ExportService.STOP))
    }

    @Test
    fun the_app_is_held_up_while_the_sounds_are_cleaned() {
        val model = project()
        val cleaning = CountDownLatch(1)
        val sounds = object : ExportSounds {
            override fun due(editor: Editor): UInt = 1u
            override fun ready(root: String) = true
            override fun question() = ""
            override fun download(root: String, progress: AiProgress) = Unit

            /** Cleans until it is stopped, as a long sound does. */
            override fun clean(editor: Editor, progress: AiProgress) {
                cleaning.countDown()
                while (progress.fraction(0.1f)) Thread.sleep(20)
                throw IllegalStateException("stopped")
            }
        }
        val view = export(model, sounds)
        assertTrue("the cleaning started", cleaning.await(30, TimeUnit.SECONDS))
        waitFor("the service holds the app while the sounds are cleaned") { foreground() }
        compose.waitForIdle()
        assertTrue("the screen stays on while the sounds are cleaned", view.keepScreenOn)

        stopInTheNotification()
        waitFor("Stop reached the cleaning and the editor came back") { !model.exporting }
        waitFor("the service is gone") { !foreground() }
        compose.waitForIdle()
        assertFalse("the screen may sleep again", view.keepScreenOn)
        compose.runOnUiThread { model.close() }
    }

    /**
     * A banner of another long job, as the sweep after an edit has, ends
     * while the export goes on. Its "the screen may sleep" must not undo
     * the export's "stay on": the export's own never runs again, as it
     * stays busy to the end.
     */
    @Test
    fun the_screen_stays_on_when_another_jobs_banner_ends_during_the_export() {
        val model = project()
        val cleaning = CountDownLatch(1)
        val sounds = object : ExportSounds {
            override fun due(editor: Editor): UInt = 1u
            override fun ready(root: String) = true
            override fun question() = ""
            override fun download(root: String, progress: AiProgress) = Unit
            override fun clean(editor: Editor, progress: AiProgress) {
                cleaning.countDown()
                while (progress.fraction(0.1f)) Thread.sleep(20)
                throw IllegalStateException("stopped")
            }
        }
        var banner by mutableStateOf(true)
        val view = export(model, sounds, beside = { if (banner) KeepScreenOn() })
        assertTrue("the cleaning started", cleaning.await(30, TimeUnit.SECONDS))
        compose.waitForIdle()
        assertTrue("the screen stays on while the sounds are cleaned", view.keepScreenOn)

        compose.runOnUiThread { banner = false }
        compose.waitForIdle()
        assertTrue("the screen stays on after the other job's banner has gone", view.keepScreenOn)

        stopInTheNotification()
        waitFor("Stop reached the cleaning and the editor came back") { !model.exporting }
        compose.waitForIdle()
        assertFalse("the screen may sleep again", view.keepScreenOn)
        compose.runOnUiThread { model.close() }
    }

    /**
     * Nothing runs while the question waits, so nothing is held for it: a
     * phone put down with it unanswered sleeps as usual, and no service
     * stays up over an app that was left. The tap on Download, made with
     * the app in front, takes both again.
     */
    @Test
    fun nothing_is_held_while_only_the_model_question_waits() {
        val model = project()
        val downloading = CountDownLatch(1)
        val sounds = object : ExportSounds {
            override fun due(editor: Editor): UInt = 1u
            override fun ready(root: String) = false
            override fun question() = "The voice model is a download."

            /** Comes in until it is stopped. */
            override fun download(root: String, progress: AiProgress) {
                downloading.countDown()
                while (progress.fraction(0.1f)) Thread.sleep(20)
                throw IllegalStateException("stopped")
            }
            override fun clean(editor: Editor, progress: AiProgress) = throw AssertionError("no model")
        }
        val view = export(model, sounds)
        compose.waitUntil(30_000) {
            compose.onAllNodes(hasText("Download the model?")).fetchSemanticsNodes().isNotEmpty()
        }
        waitFor("no service is kept up for a question") { !foreground() }
        // Longer than a service asked for at the tap takes to arrive.
        Thread.sleep(2_000)
        assertFalse("no service came up late over the question", foreground())
        compose.waitForIdle()
        assertFalse("the screen may sleep while the question waits", view.keepScreenOn)
        assertTrue("the editor is still held for the export", model.exporting)

        compose.onNode(hasText("Download") and hasClickAction()).performClick()
        assertTrue("the download started", downloading.await(30, TimeUnit.SECONDS))
        waitFor("the service holds the app while the model comes in") { foreground() }
        compose.waitForIdle()
        assertTrue("the screen stays on while the model comes in", view.keepScreenOn)

        stopInTheNotification()
        waitFor("Stop reached the download and the editor came back") { !model.exporting }
        waitFor("the service is gone") { !foreground() }
        compose.waitForIdle()
        assertFalse("the screen may sleep again", view.keepScreenOn)
        compose.runOnUiThread { model.close() }
    }

    /** The sound check cannot be cut short, so a Stop during it is kept for its end. */
    @Test
    fun stop_in_the_notification_is_heard_while_the_sound_is_checked() {
        val model = project()
        val checking = CountDownLatch(1)
        val checked = CountDownLatch(1)
        val sounds = object : ExportSounds {
            override fun due(editor: Editor): UInt {
                checking.countDown()
                checked.await(30, TimeUnit.SECONDS)
                return 1u
            }
            override fun ready(root: String) = true
            override fun question() = ""
            override fun download(root: String, progress: AiProgress) = Unit
            override fun clean(editor: Editor, progress: AiProgress) = throw AssertionError("stopped before the cleaning")
        }
        export(model, sounds)
        assertTrue("the check started", checking.await(30, TimeUnit.SECONDS))
        stopInTheNotification()
        // The stop is delivered on the main thread, after anything already waiting there.
        waitFor("the service took the stop") { foreground() || !model.exporting }
        Thread.sleep(500)
        compose.waitForIdle()
        checked.countDown()
        waitFor("Stop ended the export once the check answered") { !model.exporting }
        waitFor("the service is gone") { !foreground() }
        compose.waitForIdle()
        assertTrue("the choices are back", compose.onAllNodes(hasText("Export") and hasClickAction()).fetchSemanticsNodes().isNotEmpty())
        assertTrue(model.notice?.text ?: "no notice", model.notice == null)
        compose.runOnUiThread { model.close() }
    }

    @Test
    fun the_app_is_held_up_until_the_movie_is_in_movies() {
        val model = project()
        val clean = object : ExportSounds {
            override fun due(editor: Editor): UInt = 0u
            override fun ready(root: String) = true
            override fun question() = ""
            override fun download(root: String, progress: AiProgress) = Unit
            override fun clean(editor: Editor, progress: AiProgress) = Unit
        }
        val copying = CompletableDeferred<Unit>()
        val copied = CompletableDeferred<Unit>()
        val view = export(model, clean) { _, _, _ ->
            copying.complete(Unit)
            copied.await()
            ExportSheetSave.Failed
        }
        compose.waitUntil(120_000) { copying.isCompleted }
        // Longer than a service that was let go takes to leave.
        Thread.sleep(2_000)
        assertTrue("the service holds the app while the movie is copied", foreground())
        assertTrue("the screen stays on while the movie is copied", view.keepScreenOn)

        copied.complete(Unit)
        compose.waitForIdle()
        waitFor("the service is gone") { !foreground() }
        compose.runOnUiThread { model.close() }
    }
}
