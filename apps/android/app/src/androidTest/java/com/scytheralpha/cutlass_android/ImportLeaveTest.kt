package com.scytheralpha.cutlass_android

import android.net.Uri
import android.os.ParcelFileDescriptor
import android.system.Os
import android.system.OsConstants
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.core.app.ActivityOptionsCompat
import androidx.core.content.FileProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects

/**
 * Leaving the editor while picked files are still being copied in asks
 * first, as the ones not in yet are left out, and a copy cut short leaves
 * nothing behind.
 */
@RunWith(AndroidJUnit4::class)
class ImportLeaveTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private lateinit var folder: File
    private lateinit var project: String
    private lateinit var before: Set<String>

    /** The system's picker, which answers when the test does. */
    private class Picker : ActivityResultRegistry(), ActivityResultRegistryOwner {
        var asked: Int? = null
        override val activityResultRegistry: ActivityResultRegistry get() = this
        override fun <I, O> onLaunch(
            requestCode: Int,
            contract: ActivityResultContract<I, O>,
            input: I,
            options: ActivityOptionsCompat?,
        ) {
            asked = requestCode
        }
    }

    @Before
    fun prepare() {
        Places.set(target)
        folder = File(target.cacheDir, "exports/leave-${System.nanoTime()}").apply { mkdirs() }
        project = createProject(Places.root)
        before = scratch()
    }

    @After
    fun close() {
        folder.deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    /** The folders picked files are copied into: a UUID each. */
    private fun scratch(): Set<String> =
        target.cacheDir.list().orEmpty().filter { runCatching { UUID.fromString(it) }.isSuccess }.toSet()

    /** Whether a picked file of this name is being copied into one of them. */
    private fun copying(name: String): Boolean = scratch().any { File(target.cacheDir, "$it/$name").exists() }

    private fun uri(file: File): Uri = FileProvider.getUriForFile(target, "${target.packageName}.files", file)

    private fun picture(name: String): File = File(folder, name).also { file ->
        instrumentation.context.assets.open("pattern.png").use { input -> file.outputStream().use { input.copyTo(it) } }
    }

    /** A picked file whose copy goes on until the test closes what this returns. */
    private fun slow(name: String): Pair<File, ParcelFileDescriptor> {
        val pipe = File(folder, name)
        Os.mkfifo(pipe.path, OsConstants.S_IRUSR or OsConstants.S_IWUSR)
        return pipe to ParcelFileDescriptor.open(pipe, ParcelFileDescriptor.MODE_READ_WRITE)
    }

    private fun tagged(name: String) = compose.onAllNodesWithContentDescription(name).fetchSemanticsNodes().isNotEmpty()

    private fun says(text: String) = compose.onAllNodesWithText(text).fetchSemanticsNodes().isNotEmpty()

    @Test
    fun leaving_during_an_import_asks_and_leaves_no_scratch_file() {
        val picker = Picker()
        val summary = listProjects(Places.root).first { it.path == project }
        var left by mutableStateOf(false)
        compose.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides picker) {
                if (!left) EditorScreen(summary) { left = true }
            }
        }
        compose.waitUntil(60_000) {
            compose.onNodeWithContentDescription("Add media").performClick()
            picker.asked != null
        }
        val (pipe, end) = slow("second.png")
        compose.runOnUiThread {
            picker.dispatchResult(picker.asked!!, listOf(uri(picture("first.png")), uri(pipe), uri(picture("third.png"))))
        }
        // The first is in, and the second is being copied.
        compose.waitUntil(30_000) { tagged("Playhead") && copying("second.png") }

        compose.onNodeWithContentDescription("Home").performClick()
        compose.waitForIdle()
        assertFalse("left with files still to come", left)
        assertTrue(says(QUESTION))
        compose.onNodeWithText("Stay").performClick()
        compose.waitForIdle()
        assertFalse(left)
        assertFalse(says(QUESTION))

        compose.onNodeWithContentDescription("Home").performClick()
        compose.onNodeWithText("Leave").performClick()
        compose.waitUntil(10_000) { left }
        // The editor is gone from the screen before the copy ends.
        compose.waitForIdle()
        assertTrue("the copy is still going on", copying("second.png"))
        end.close()
        val until = System.currentTimeMillis() + 10_000
        while (scratch() != before && System.currentTimeMillis() < until) {
            compose.waitForIdle()
            Thread.sleep(50)
        }
        assertEquals("a copy cut short was left in the cache", before, scratch())
    }

    @Test
    fun the_question_goes_once_every_file_is_in() {
        val picker = Picker()
        val summary = listProjects(Places.root).first { it.path == project }
        var left by mutableStateOf(false)
        compose.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides picker) {
                if (!left) EditorScreen(summary) { left = true }
            }
        }
        compose.waitUntil(60_000) {
            compose.onNodeWithContentDescription("Add media").performClick()
            picker.asked != null
        }
        val (pipe, end) = slow("first.png")
        compose.runOnUiThread { picker.dispatchResult(picker.asked!!, listOf(uri(pipe))) }
        compose.onNodeWithContentDescription("Home").performClick()
        compose.waitUntil(10_000) { says(QUESTION) }
        // The rest of the file arrives.
        ParcelFileDescriptor.AutoCloseOutputStream(end).use { sink ->
            instrumentation.context.assets.open("pattern.png").use { it.copyTo(sink) }
        }
        compose.waitUntil(30_000) { !says(QUESTION) && tagged("Playhead") }
        compose.onNodeWithContentDescription("Home").performClick()
        compose.waitUntil(10_000) { left }
        // The project is let go before its folder is.
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
    }

    private companion object {
        const val QUESTION = "Leave before every file is in?"
    }
}
