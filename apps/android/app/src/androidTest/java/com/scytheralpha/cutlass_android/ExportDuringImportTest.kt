package com.scytheralpha.cutlass_android

import android.Manifest
import android.net.Uri
import android.os.Build
import android.os.ParcelFileDescriptor
import android.system.Os
import android.system.OsConstants
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.core.content.FileProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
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
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * An export takes the editor, and a picked file that ends its copy
 * meanwhile would be dropped without a word and be missing from the movie.
 * So an export asked for while picked files still come in waits for them.
 */
@RunWith(AndroidJUnit4::class)
class ExportDuringImportTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var folder: File
    private lateinit var project: String
    private lateinit var model: EditorModel
    private lateinit var before: Set<String>

    private object NoSounds : ExportSounds {
        override fun due(editor: Editor): UInt = 0u
        override fun ready(root: String) = true
        override fun question() = ""
        override fun download(root: String, progress: AiProgress) = Unit
        override fun clean(editor: Editor, progress: AiProgress) = Unit
    }

    @Before
    fun prepare() {
        Places.set(target)
        if (Build.VERSION.SDK_INT >= 33) {
            instrumentation.uiAutomation.grantRuntimePermission(target.packageName, Manifest.permission.POST_NOTIFICATIONS)
        }
        folder = File(target.cacheDir, "exports/during-${System.nanoTime()}").apply { mkdirs() }
        before = scratch()
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
    }

    @After
    fun close() {
        ExportService.end(target)
        compose.runOnUiThread { model.close() }
        scope.cancel()
        folder.deleteRecursively()
        ExportFolders.writing(target.cacheDir).deleteRecursively()
        runCatching { deleteProject(Places.root, project) }
    }

    /** The folders picked files are copied into: a UUID each. */
    private fun scratch(): Set<String> =
        target.cacheDir.list().orEmpty().filter { runCatching { UUID.fromString(it) }.isSuccess }.toSet()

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

    /** The rest of a slow file arrives. */
    private fun arrive(end: ParcelFileDescriptor) {
        ParcelFileDescriptor.AutoCloseOutputStream(end).use { sink ->
            instrumentation.context.assets.open("pattern.png").use { it.copyTo(sink) }
        }
    }

    private fun settle() {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
    }

    private fun clips(): Int = model.lanes.sumOf { it.clips.size }

    private fun says(text: String) = compose.onAllNodesWithText(text).fetchSemanticsNodes().isNotEmpty()

    private fun exportButton() = compose.onNode(hasText("Export") and hasClickAction())

    /** Three files picked: the first is in, the second is still being copied. */
    private fun pickThreeWithTheSecondSlow(): ParcelFileDescriptor {
        val (pipe, end) = slow("second.png")
        val picked = listOf(uri(picture("first.png")), uri(pipe), uri(picture("third.png")))
        compose.runOnUiThread { importPicked(target, model, picked) }
        compose.waitUntil(30_000) { clips() == 1 && copying("second.png") }
        return end
    }

    @Test
    fun an_export_waits_for_the_picked_files_and_they_all_arrive() {
        var saved = 0L
        compose.setContent {
            ExportSheet(model, "Three photos", NoSounds, { _, file, _ ->
                saved = file.length()
                ExportSheetSave.Failed
            }) {}
        }
        val end = pickThreeWithTheSecondSlow()
        try {
            // The sheet says why, and its button starts nothing.
            compose.waitUntil(10_000) { says(EXPORT_WAITS) }
            exportButton().performScrollTo().assertIsNotEnabled().performClick()
            compose.waitForIdle()
            assertFalse("exporting with a file still to come", model.exporting)

            arrive(end)
            compose.waitUntil(30_000) { !model.isImporting }
            settle()
            assertEquals("a picked file was dropped: ${model.notice?.text}", 3, clips())
            assertEquals("a picked copy was left in the cache", before, scratch())

            runBlocking(Dispatchers.Main) { model.shorten(100_000) }
            compose.waitUntil(10_000) { !says(EXPORT_WAITS) }
            exportButton().performScrollTo().assertIsEnabled().performClick()
            compose.waitUntil(120_000) { says("Share") }
            assertTrue("a movie was written", saved > 1_000)
            settle()
            assertEquals(3, clips())
        } finally {
            runCatching { end.close() }
        }
    }

    /** The editor itself is not handed over, whoever asks for it. */
    @Test
    fun the_editor_is_not_handed_to_an_export_while_a_picked_file_is_copied() {
        val end = pickThreeWithTheSecondSlow()
        try {
            compose.runOnUiThread { assertNull(model.beginExport()) }
            assertFalse(model.exporting)
            assertEquals(EXPORT_WAITS, model.notice?.text)

            arrive(end)
            compose.waitUntil(30_000) { !model.isImporting }
            settle()
            assertEquals("a picked file was dropped: ${model.notice?.text}", 3, clips())
            assertEquals("a picked copy was left in the cache", before, scratch())
            compose.runOnUiThread {
                assertNotNull(model.beginExport())
                model.endExport()
            }
        } finally {
            runCatching { end.close() }
        }
    }
}
