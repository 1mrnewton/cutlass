package com.scytheralpha.cutlass_android

import android.os.ParcelFileDescriptor
import android.system.Os
import android.system.OsConstants
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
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
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

// From the system's <fcntl.h>; OsConstants does not have them.
private const val F_SETSIG = 10
private const val F_SETLEASE = 1024
private const val F_GETLEASE = 1025

/**
 * A save the disk does not take is said without another edit, takes nothing
 * from the edit after it, and is said on the project list when the project
 * was closed. A file where the project's folder was stands in for a full
 * phone: neither can be written into.
 */
@RunWith(AndroidJUnit4::class)
class FailedSaveTest {
    @get:Rule
    val compose = createComposeRule()

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: File
    private lateinit var aside: File
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        val target = InstrumentationRegistry.getInstrumentation().targetContext
        Places.set(target)
        LostSave.untold = false
        project = File(createProject(Places.root))
        aside = File(target.cacheDir, "aside-${System.nanoTime()}")
        compose.runOnUiThread { model = EditorModel(project.path, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        compose.runOnUiThread { model.close() }
        doorIdle()
        if (aside.exists()) free()
        LostSave.untold = false
        scope.cancel()
        runCatching { deleteProject(Places.root, project.path) }
    }

    private fun fill() {
        assertTrue(project.renameTo(aside))
        project.writeText("in the way")
    }

    private fun free() {
        project.delete()
        assertTrue(aside.renameTo(project))
    }

    private fun doorIdle() {
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
    }

    /** Add an adjustment layer and wait for its answer; whether its `then` ran. */
    private fun add(): Boolean {
        val took = AtomicBoolean(false)
        val done = AtomicBoolean(false)
        compose.runOnUiThread {
            model.edit(then = { _: String -> took.set(true) }, read = { done.set(true) }) { it.addAdjustment(0) }
        }
        compose.waitUntil(30_000) { done.get() }
        return took.get()
    }

    @Test
    fun a_failed_save_is_said_with_no_edit_after_it() {
        assertTrue(add())
        Thread.sleep(2_000)
        assertNull("a good save says nothing", model.notice)
        fill()
        assertTrue(add())
        compose.waitUntil("the failed save was not said", 10_000) { model.notice != null }
        assertTrue(model.notice!!.text, "not saved" in model.notice!!.text)
        // Room again: the next save writes the whole project.
        free()
        compose.runOnUiThread { model.clearNotice() }
        assertTrue(add())
        Thread.sleep(2_000)
        assertNull(model.notice)
        compose.runOnUiThread { model.close() }
        doorIdle()
        assertFalse(LostSave.untold)
        compose.runOnUiThread { model = EditorModel(project.path, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        assertEquals(3, model.lanes.sumOf { it.clips.size })
    }

    @Test
    fun an_edit_after_a_failed_save_still_ends_as_it_should() {
        fill()
        assertTrue(add())
        // Written, and refused, before the next edit asks.
        Thread.sleep(500)
        assertTrue("the step after the edit was skipped", add())
        assertNotNull("the failed save was not said", model.notice)
        assertEquals(2, model.lanes.sumOf { it.clips.size })
    }

    @Test
    fun a_long_job_after_a_failed_save_is_not_failed_by_it() {
        fill()
        assertTrue(add())
        Thread.sleep(500)
        var threw: Throwable? = null
        val ended = CountDownLatch(1)
        val editor = model.offMain!!
        Thread {
            threw = runCatching { model.saveJob(editor) }.exceptionOrNull()
            ended.countDown()
        }.start()
        assertTrue(ended.await(30, TimeUnit.SECONDS))
        assertNull(threw)
        compose.waitUntil("the failed save was not said", 10_000) { model.notice != null }
    }

    @Test
    fun the_project_list_says_that_the_last_save_of_a_closed_project_failed() {
        compose.setContent { ProjectsScreen(onOpen = {}) }
        fill()
        compose.runOnUiThread {
            model.addAdjustment()
            model.close()
        }
        val title = "Last changes not saved"
        compose.waitUntil("the lost save was not said", 30_000) {
            compose.onAllNodesWithText(title).fetchSemanticsNodes().isNotEmpty()
        }
        compose.onNodeWithText("OK").performClick()
        compose.waitUntil(10_000) { compose.onAllNodesWithText(title).fetchSemanticsNodes().isEmpty() }
    }

    /**
     * Holds the save that comes to read `project.json`, as a nearly full
     * phone holds one, until what this returns is closed. The system makes
     * whoever opens a file wait while its owner has a lease on it, for 45 s
     * at most.
     */
    private fun slowDisk(): ParcelFileDescriptor {
        val file = ParcelFileDescriptor.open(File(project, "project.json"), ParcelFileDescriptor.MODE_READ_WRITE)
        // The lease's holder is told with a signal; the usual one ends the app.
        Os.fcntlInt(file.fileDescriptor, F_SETSIG, OsConstants.SIGURG)
        Os.fcntlInt(file.fileDescriptor, F_SETLEASE, OsConstants.F_WRLCK)
        return file
    }

    /** Whether a save waits for the file held by [slowDisk]. */
    private fun waited(file: ParcelFileDescriptor): Boolean =
        Os.fcntlInt(file.fileDescriptor, F_GETLEASE, 0) != OsConstants.F_WRLCK

    @SdkSuppress(minSdkVersion = 30)
    @Test
    fun a_slow_save_holds_no_edit_and_fails_onto_the_project_list_when_the_screen_left() {
        assertTrue(add())
        val held = slowDisk()
        assertTrue(add())
        // The look at the save is out, and waits for the disk.
        Thread.sleep(2_000)
        assertNull(model.notice)
        val answered = CountDownLatch(1)
        compose.runOnUiThread { model.rust!!.send({ it.editor.durationUs() }) { answered.countDown() } }
        val free = answered.await(10, TimeUnit.SECONDS)
        compose.runOnUiThread { model.close() }
        val waited = waited(held)
        // Full by the time the save goes on.
        fill()
        held.close()
        doorIdle()
        assertTrue("no save was being written", waited)
        assertTrue("the editor waited for the disk", free)
        compose.waitUntil("the lost save was not said", 10_000) { LostSave.untold }
        assertNull("said in an editor that is gone", model.notice)
    }

    @Test
    fun a_failed_save_answered_after_the_screen_left_is_said_on_the_project_list() {
        fill()
        assertTrue(add())
        compose.runOnUiThread {
            model.checkSave()
            // Answered by now; its word waits behind this block, and so
            // comes after the screen has left.
            Thread.sleep(1_000)
            model.close()
        }
        doorIdle()
        compose.waitUntil("the lost save was not said", 10_000) { LostSave.untold }
        assertNull("said in an editor that is gone", model.notice)
    }
}
