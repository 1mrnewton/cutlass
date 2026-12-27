package com.scytheralpha.cutlass_android

import android.Manifest
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.ParcelFileDescriptor
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isEnabled
import androidx.compose.ui.test.junit4.createEmptyComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.renameProject

/**
 * The phone's look changes while an export runs: its colours, which follow
 * the wallpaper, and its bold text. The app's window is kept, and the
 * export with it. Android used to make the window anew, which ended the
 * export without a word, as it would captions or an AI tool.
 */
@RunWith(AndroidJUnit4::class)
class SystemLookTest {
    @get:Rule
    val compose = createEmptyComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val name = "Look ${System.nanoTime()}"
    private lateinit var project: String
    private lateinit var app: ActivityScenario<MainActivity>

    /** A project of one title, long enough to still be exporting at the test's end. */
    @Before
    fun prepare() {
        assumeTrue("Android 12 brought both", Build.VERSION.SDK_INT >= 31)
        Places.set(target)
        if (Build.VERSION.SDK_INT >= 33) {
            instrumentation.uiAutomation.grantRuntimePermission(target.packageName, Manifest.permission.POST_NOTIFICATIONS)
        }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val made = createProject(Places.root)
        lateinit var model: EditorModel
        instrumentation.runOnMainSync { model = EditorModel(made, scope) }
        until("the project opens") { !model.isOpening }
        instrumentation.runOnMainSync { model.edit { it.addText("A long export", "", 0L) } }
        runBlocking(Dispatchers.Main) { model.settled() }
        instrumentation.runOnMainSync {
            val clip = model.lanes.flatMap { it.clips }.single()
            model.trim(clip.id, startEdge = false, timeUs = 1_800_000_000, snapUs = 0)
        }
        runBlocking(Dispatchers.Main) { model.settled() }
        assertTrue("the project is too short: ${model.durationUs}", model.durationUs > 600_000_000)
        instrumentation.runOnMainSync { model.close() }
        closed()
        scope.cancel()
        renameProject(Places.root, made, name)
        project = listProjects(Places.root).first { it.name == name }.path
        app = ActivityScenario.launch(MainActivity::class.java)
    }

    @After
    fun close() {
        if (!::app.isInitialized) return
        app.close()
        closed()
        runCatching { deleteProject(Places.root, project) }
    }

    /** Wait until every project left before has closed. */
    private fun closed() {
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
    }

    private fun until(what: String, met: () -> Boolean) {
        val deadline = System.nanoTime() + 60_000_000_000
        while (!met() && System.nanoTime() < deadline) Thread.sleep(50)
        assertTrue(what, met())
    }

    private fun shows(text: String) = compose.onAllNodes(hasText(text)).fetchSemanticsNodes().isNotEmpty()

    private fun shell(command: String): String =
        ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand(command))
            .bufferedReader().readText().trim()

    private fun window(): MainActivity {
        lateinit var window: MainActivity
        app.onActivity { window = it }
        return window
    }

    @Suppress("DEPRECATION")
    private fun held(): Boolean = target.getSystemService(ActivityManager::class.java)
        .getRunningServices(Int.MAX_VALUE).any { it.service.className == ExportService::class.java.name && it.foreground }

    /** Change the secure setting `key` to `value` while an export runs, until `changed` says the app heard, with the app out of sight when `away`; then put it back, or to `usual` when it was not set. */
    private fun exportOutlives(key: String, value: String, usual: String, away: Boolean = false, changed: (Context) -> Any) {
        until("the project is listed") { shows(name) }
        compose.onNodeWithText(name).performClick()
        // Export can be tapped once the project is read.
        until("the editor opens") { compose.onAllNodes(hasText("Export") and isEnabled()).fetchSemanticsNodes().isNotEmpty() }
        compose.waitForIdle()
        compose.onNodeWithText("Export").performClick()
        until("the sheet opens") { shows("Resolution") }
        compose.onAllNodes(hasText("Export") and hasClickAction()).let { buttons ->
            buttons[buttons.fetchSemanticsNodes().size - 1].performScrollTo().performClick()
        }
        until("the export runs") { shows("Stop") && held() }

        val window = window()
        val look = changed(window)
        val before = shell("settings get secure $key")
        try {
            if (away) app.moveToState(Lifecycle.State.CREATED)
            shell("settings put secure $key $value")
            until("the phone's look did not change") { changed(target) != look }
            // A window made anew is up well within this.
            Thread.sleep(3_000)
            if (away) app.moveToState(Lifecycle.State.RESUMED)
            instrumentation.waitForIdleSync()
            assertSame("the window was made anew", window, window())
            assertNotEquals(look, changed(window))
            assertTrue("the export's sheet went", shows("Stop"))
            assertTrue("the export is not held", held())
        } finally {
            // Android hears a value put back, and not always one deleted.
            shell("settings put secure $key ${if (before == "null") usual else before}")
            if (before == "null") {
                Thread.sleep(1_000)
                shell("settings delete secure $key")
            }
        }
        compose.onNodeWithText("Stop").performClick()
        until("the export stops") { shows("Resolution") && !held() }
    }

    private fun exportOutlivesNewColours(away: Boolean) = exportOutlives(
        "theme_customization_overlay_packages",
        """{"android.theme.customization.system_palette":"FF3B7D23","android.theme.customization.accent_color":"FF3B7D23","android.theme.customization.color_source":"preset"}""",
        "{}",
        away,
    ) { it.getColor(android.R.color.system_accent1_500) }

    @Test
    fun an_export_goes_on_when_the_wallpapers_colours_change() = exportOutlivesNewColours(away = false)

    @Test
    fun an_export_goes_on_when_the_colours_change_behind_another_app() = exportOutlivesNewColours(away = true)

    @Test
    fun an_export_goes_on_when_bold_text_is_turned_on() =
        exportOutlives("font_weight_adjustment", "300", "0") { it.resources.configuration.fontWeightAdjustment }
}
