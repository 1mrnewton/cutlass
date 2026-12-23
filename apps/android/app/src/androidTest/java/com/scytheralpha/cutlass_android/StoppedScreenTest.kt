package com.scytheralpha.cutlass_android

import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.performClick
import androidx.lifecycle.Lifecycle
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
import uniffi.cutlass_ffi_bindings.listProjects

/**
 * Home, another app or a call puts the editor out of sight: play stops
 * there, and the editor is found paused on the way back.
 */
@RunWith(AndroidJUnit4::class)
class StoppedScreenTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var still: File

    @Before
    fun prepare() {
        Places.set(target)
        val scratch = File(target.cacheDir, "stopped-${System.nanoTime()}").apply { mkdirs() }
        still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
    }

    @After
    fun close() {
        scope.cancel()
    }

    /** A project of `count` pictures, saved and closed. */
    private fun projectOfPictures(count: Int): String {
        val path = createProject(Places.root)
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(path, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        repeat(count) {
            compose.runOnUiThread { model.importFile(still.path) }
            repeat(3) {
                val done = AtomicBoolean(false)
                compose.runOnUiThread { model.afterSent { done.set(true) } }
                compose.waitUntil(30_000) { done.get() }
            }
        }
        assertTrue(model.hasClips)
        compose.runOnUiThread { model.close() }
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
        return path
    }

    private fun shows(name: String) =
        compose.onAllNodesWithContentDescription(name).fetchSemanticsNodes().isNotEmpty()

    /** The threads stepping play now. */
    private fun players(): Int =
        File("/proc/self/task").listFiles().orEmpty().count { task ->
            runCatching { File(task, "comm").readText().trim() }.getOrNull() == "cutlass-play"
        }

    @Test
    fun play_stops_when_the_editor_goes_out_of_sight() {
        // Long enough that play cannot reach the end of the movie by itself.
        val path = projectOfPictures(6)
        val project = listProjects(Places.root).first { it.path == path }
        compose.setContent { EditorScreen(project) {} }
        compose.waitUntil(60_000) { shows("Mute clip audio") && shows("Play") }
        compose.onNodeWithContentDescription("Play").performClick()
        compose.waitUntil(30_000) { shows("Pause") && players() == 1 }

        compose.activityRule.scenario.moveToState(Lifecycle.State.CREATED)
        val until = System.currentTimeMillis() + 3_000
        while (players() > 0 && System.currentTimeMillis() < until) Thread.sleep(50)
        val left = players()

        compose.activityRule.scenario.moveToState(Lifecycle.State.RESUMED)
        assertTrue("play went on out of sight", left == 0)
        compose.waitUntil(10_000) { shows("Play") }
    }
}
