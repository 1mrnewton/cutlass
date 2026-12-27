package com.scytheralpha.cutlass_android

import androidx.compose.ui.test.junit4.createComposeRule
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
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject

/**
 * Leaving the editor for the project list: the Rust editor closes, with
 * its thread, and the project opened again has every edit made before.
 */
@RunWith(AndroidJUnit4::class)
class LeavingTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var still: File

    @Before
    fun prepare() {
        Places.set(target)
        val scratch = File(target.cacheDir, "leaving-${System.nanoTime()}").apply { mkdirs() }
        still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
    }

    @After
    fun close() {
        scope.cancel()
    }

    /** The Rust editor threads alive in this process: one for each open editor. */
    private fun editorThreads(): Int =
        File("/proc/self/task").listFiles().orEmpty().count { task ->
            runCatching { File(task, "comm").readText().trim() }.getOrNull() == "cutlass-editor"
        }

    /**
     * The editor threads before a test opens its own. Other tests in this
     * process leave editors for the garbage collector, which may take them
     * at any moment after this, so the count can only fall: a test checks
     * that it has not left one more.
     */
    private fun editorsBefore(): Int {
        repeat(3) {
            Runtime.getRuntime().gc()
            System.runFinalization()
            Thread.sleep(200)
        }
        return editorThreads()
    }

    private fun open(path: String): EditorModel {
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(path, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        return model
    }

    /** Wait for every call sent to Rust so far, the reads its answers send, then the screen. */
    private fun settle(model: EditorModel) {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        compose.waitForIdle()
    }

    /** Wait for everything the door was asked to open or close so far. */
    private fun doorIdle() {
        compose.waitForIdle()
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
    }

    @Test
    fun leaving_a_project_closes_its_editor() {
        var before = editorsBefore()
        repeat(3) {
            val model = open(createProject(Places.root))
            compose.runOnUiThread { model.importFile(still.path) }
            settle(model)
            assertTrue(model.notice?.text ?: "", model.hasClips)
            assertTrue(editorThreads() >= 1)
            before = minOf(before, editorThreads() - 1)

            compose.runOnUiThread { model.close() }
            doorIdle()
            assertTrue(model.closed)
            assertTrue("an editor left open", editorThreads() <= before)
            // A second close and calls made after it do nothing.
            compose.runOnUiThread {
                model.close()
                model.play()
                model.seek(0)
                model.importFile(still.path)
            }
            doorIdle()
            assertTrue("an editor left open", editorThreads() <= before)
        }
    }

    @Test
    fun a_job_still_running_when_the_editor_leaves_is_stopped_and_saves_nothing() {
        val path = createProject(Places.root)
        val first = open(path)
        compose.runOnUiThread { first.importFile(still.path) }
        settle(first)
        val clip = first.lanes.flatMap { it.clips }.first().id

        // A long tool, held where a real one would be working.
        val working = CountDownLatch(1)
        val release = CountDownLatch(1)
        val toldToStop = AtomicBoolean(false)
        compose.runOnUiThread {
            first.runAI("Slow tool", clip, emptyList(), { _, progress ->
                working.countDown()
                release.await()
                toldToStop.set(!progress.fraction(0.5f))
                0L
            })
        }
        assertTrue(working.await(30, TimeUnit.SECONDS))
        compose.waitForIdle()
        assertEquals("Slow tool", first.jobRunning)

        // The screen leaves, the project opens again and gets a second clip.
        compose.runOnUiThread { first.close() }
        assertEquals(null, first.jobRunning)
        val second = open(path)
        compose.runOnUiThread { second.importFile(still.path) }
        settle(second)
        assertEquals(2, second.lanes.sumOf { it.clips.size })
        compose.runOnUiThread { second.close() }
        doorIdle()

        // The old job ends only now. It was told to stop, and its save is
        // refused: it holds the project as it was, with one clip.
        release.countDown()
        compose.waitUntil(30_000) {
            var ended = false
            compose.runOnUiThread { ended = first.takeAITook() != null }
            ended
        }
        assertTrue("the job was left running", toldToStop.get())
        doorIdle()
        val third = open(path)
        settle(third)
        assertEquals("the old job saved over the newer edit", 2, third.lanes.sumOf { it.clips.size })
        compose.runOnUiThread { third.close() }
        doorIdle()
    }

    @Test
    fun a_project_left_while_it_opens_is_closed_too() {
        val before = editorsBefore()
        val path = createProject(Places.root)
        compose.runOnUiThread { EditorModel(path, scope).close() }
        // Once for the screen's own steps to reach the door, once for the door.
        doorIdle()
        doorIdle()
        assertTrue("an editor left open", editorThreads() <= before)
    }

    @Test
    fun a_project_opened_again_at_once_has_the_edit_made_just_before_leaving() {
        val path = createProject(Places.root)
        val first = open(path)
        // The import is still on its way to Rust when the screen leaves.
        compose.runOnUiThread {
            first.importFile(still.path)
            first.close()
        }
        val again = open(path)
        settle(again)
        assertTrue("the import was lost", again.hasClips)
        compose.runOnUiThread { again.close() }
        doorIdle()
    }
}
