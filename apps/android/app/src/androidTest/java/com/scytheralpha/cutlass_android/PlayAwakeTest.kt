package com.scytheralpha.cutlass_android

import android.os.ParcelFileDescriptor
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onLast
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/** The screen stays on while a project plays, in the editor and full screen, and only then. */
@RunWith(AndroidJUnit4::class)
class PlayAwakeTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String

    /** A project of several photos, so it plays for longer than the test looks. */
    @Before
    fun prepare() {
        Places.set(target)
        val still = File(File(target.cacheDir, "awake-${System.nanoTime()}").apply { mkdirs() }, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        repeat(8) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread {
                model.importFile(still.path)
                model.afterSent { done.set(true) }
            }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.notice?.text ?: "no clip", model.hasClips)
        compose.runOnUiThread { model.close() }
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
        still.parentFile?.deleteRecursively()
    }

    @After
    fun close() {
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** Whether the system keeps the screen on for a window of this app. */
    private fun held(): Boolean {
        val out = instrumentation.uiAutomation.executeShellCommand("dumpsys window")
        val dump = ParcelFileDescriptor.AutoCloseInputStream(out).bufferedReader().readText()
        val line = dump.lineSequence().first { "mHoldScreenWindow=" in it }
        return "mHoldScreenWindow=null" !in line
    }

    private fun tap(name: String) {
        val button = (hasText(name) or hasContentDescription(name)) and hasClickAction()
        until { compose.onAllNodes(button).fetchSemanticsNodes().isNotEmpty() }
        // The last is the one in the window on top.
        compose.onAllNodes(button).onLast().performClick()
    }

    /** Wait for `met`, drawing a frame before each look while the clock is held. */
    private fun until(met: () -> Boolean) = compose.waitUntil(60_000) {
        if (!compose.mainClock.autoAdvance) compose.mainClock.advanceTimeByFrame()
        met()
    }

    /**
     * The clock is held while the project plays: left to itself, the rule
     * waits before every look and tap for the screen to stop changing, and a
     * playing one may not until its end, when there is no Pause to tap.
     */
    private fun playsWithTheScreenOn(where: String) {
        until { !held() }
        compose.mainClock.autoAdvance = false
        try {
            tap("Play")
            until { held() }
            tap("Pause")
            until { !held() }
        } finally {
            compose.mainClock.autoAdvance = true
        }
        assertTrue("the screen may sleep again $where", !held())
    }

    @Test
    fun the_screen_stays_on_while_a_project_plays() {
        val summary = listProjects(Places.root).first { it.path == project }
        compose.setContent { EditorScreen(summary) {} }
        compose.waitUntil(60_000) {
            compose.onAllNodes(hasContentDescription("Mute clip audio")).fetchSemanticsNodes().isNotEmpty()
        }
        playsWithTheScreenOn("in the editor")
        tap("Full screen")
        compose.waitUntil(30_000) {
            compose.onAllNodes(hasContentDescription("Exit full screen")).fetchSemanticsNodes().isNotEmpty()
        }
        playsWithTheScreenOn("in full screen")
    }
}
