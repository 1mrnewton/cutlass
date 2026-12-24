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
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.core.app.ActivityOptionsCompat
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
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.OwnStickerChoice
import uniffi.cutlass_ffi_bindings.TemplateMarkKind
import uniffi.cutlass_ffi_bindings.TemplateView
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.deleteTemplate
import uniffi.cutlass_ffi_bindings.saveAsTemplate
import uniffi.cutlass_ffi_bindings.useTemplate

/**
 * A file picked in the sticker panel or for a template's place is an import
 * like one picked for the timeline: leaving the project asks first while it
 * is copied, it goes on when its panel closes, and what is in stays.
 */
@RunWith(AndroidJUnit4::class)
class PickerLeaveTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private var scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var folder: File
    private lateinit var before: Set<String>
    private val projects = mutableListOf<String>()
    private var template: String? = null
    private var model: EditorModel? = null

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
        folder = File(target.cacheDir, "exports/picker-${System.nanoTime()}").apply { mkdirs() }
        before = scratch()
    }

    @After
    fun close() {
        compose.runOnUiThread { model?.close() }
        scope.cancel()
        folder.deleteRecursively()
        template?.let { runCatching { deleteTemplate(Places.root, it) } }
        for (project in projects) runCatching { deleteProject(Places.root, project) }
    }

    private fun opened(project: String): EditorModel {
        lateinit var made: EditorModel
        compose.runOnUiThread { made = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !made.isOpening }
        model = made
        return made
    }

    private fun settle(model: EditorModel) {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
    }

    private fun <T> asked(model: EditorModel, read: (uniffi.cutlass_ffi_bindings.EditorInterface) -> T): T {
        var heard: Result<T>? = null
        compose.runOnUiThread { model.ask(read) { heard = it } }
        compose.waitUntil(30_000) { heard != null }
        return heard!!.getOrThrow()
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

    private fun waitForScratchGone() {
        val until = System.currentTimeMillis() + 10_000
        while (scratch() != before && System.currentTimeMillis() < until) {
            compose.waitForIdle()
            Thread.sleep(50)
        }
        assertEquals("a picked copy was left in the cache", before, scratch())
    }

    private fun mine(model: EditorModel): List<OwnStickerChoice> = asked(model) { it.ownStickers() }

    @Test
    fun stickers_picked_go_on_when_their_panel_closes_and_leaving_asks() {
        val model = opened(createProject(Places.root).also(projects::add))
        val had = mine(model).map { it.fileName }.toSet()
        val picker = Picker()
        var open by mutableStateOf(true)
        compose.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides picker) {
                if (open) StickersPanel(model) { open = false }
            }
        }
        compose.onNodeWithText("Yours").performClick()
        compose.onNodeWithContentDescription("Import a sticker").performClick()
        compose.waitUntil(10_000) { picker.asked != null }
        val (pipe, end) = slow("second.png")
        compose.runOnUiThread {
            picker.dispatchResult(picker.asked!!, listOf(uri(picture("first.png")), uri(pipe), uri(picture("third.png"))))
        }
        compose.waitUntil(30_000) { copying("second.png") }
        try {
            assertEquals("leaving would not ask", IMPORTING, model.jobRunning)

            // Done on the panel, with the second file still on its way.
            open = false
            compose.waitForIdle()
            assertEquals(IMPORTING, model.jobRunning)
            arrive(end)
            compose.waitUntil(30_000) { !model.isImporting }

            assertEquals("Added 3 stickers to Yours", model.notice?.text)
            assertTrue("the stickers picked are not kept", mine(model).any { it.fileName !in had })
            assertEquals(null, model.jobRunning)
            waitForScratchGone()
        } finally {
            // Whatever failed, the import ends before its stickers are taken away again.
            runCatching { end.close() }
            runCatching { compose.waitUntil(30_000) { !model.isImporting } }
            for (sticker in mine(model)) {
                if (sticker.fileName !in had) compose.runOnUiThread { model.removeOwnSticker(sticker.fileName) {} }
            }
            settle(model)
        }
    }

    @Test
    fun the_stickers_already_copied_stay_when_the_project_is_left() {
        val model = opened(createProject(Places.root).also(projects::add))
        val had = mine(model).map { it.fileName }.toSet()
        val (pipe, end) = slow("second.png")
        compose.runOnUiThread {
            model.importOwnStickers(target, listOf(uri(picture("first.png")), uri(pipe)))
        }
        compose.waitUntil(30_000) { copying("second.png") }
        try {
            // The first is kept while the second still copies.
            assertTrue("the first sticker waits for the last", mine(model).any { it.fileName !in had })

            // Leave was tapped: the editor and its work end.
            compose.runOnUiThread { model.close() }
            scope.cancel()
            end.close()
            waitForScratchGone()
        } finally {
            runCatching { end.close() }
            scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
            val after = opened(createProject(Places.root).also(projects::add))
            val kept = mine(after).filter { it.fileName !in had }
            for (sticker in kept) compose.runOnUiThread { after.removeOwnSticker(sticker.fileName) {} }
            settle(after)
            compose.runOnUiThread { after.close() }
            this.model = null
            assertEquals("the sticker already in was lost on leaving", 1, kept.size)
        }
    }

    @Test
    fun a_file_picked_for_a_template_place_goes_on_when_the_panel_closes() {
        // A template with one place, made from a project with one photo.
        val source = createProject(Places.root).also(projects::add)
        val first = opened(source)
        val photo = picture("photo.png")
        compose.runOnUiThread { first.importFile(photo.path) }
        settle(first)
        val photoClip = first.lanes.first { it.main }.clips.first().id
        compose.runOnUiThread { first.setTemplateMark(photoClip, TemplateMarkKind.SLOT) }
        settle(first)
        compose.runOnUiThread { first.close() }
        model = null
        val waited = java.util.concurrent.CountDownLatch(1)
        EditorDoor.shared.leave { waited.countDown() }
        assertTrue(waited.await(60, java.util.concurrent.TimeUnit.SECONDS))
        template = saveAsTemplate(Places.root, source, "Leave test ${System.nanoTime()}", "Mine")
        val model = opened(useTemplate(Places.root, template!!).also(projects::add))
        val clip = model.lanes.flatMap { it.clips }.map { it.id }.firstOrNull { id ->
            asked(model) { it.templateView(id) } != null
        }
        assertNotNull("the project made from the template has no template clip", clip)
        fun view(): TemplateView = asked(model) { it.templateView(clip!!) }!!
        assertTrue(view().places.isNotEmpty())
        val filledBefore = view().places.first().file

        val picker = Picker()
        var open by mutableStateOf(true)
        compose.setContent {
            CompositionLocalProvider(LocalActivityResultRegistryOwner provides picker) {
                if (open) TemplatePanel(model, clip!!) { open = false }
            }
        }
        compose.waitUntil(30_000) {
            compose.onAllNodesWithContentDescription("Place 1", substring = true).fetchSemanticsNodes().isNotEmpty()
        }
        compose.onNodeWithContentDescription("Place 1", substring = true).performClick()
        compose.waitUntil(10_000) { picker.asked != null }
        val (pipe, end) = slow("fill.png")
        compose.runOnUiThread { picker.dispatchResult<Uri?>(picker.asked!!, uri(pipe)) }
        compose.waitUntil(30_000) { copying("fill.png") }
        try {
            assertEquals("leaving would not ask", IMPORTING, model.jobRunning)

            open = false
            compose.waitForIdle()
            assertEquals(IMPORTING, model.jobRunning)
            arrive(end)
            compose.waitUntil(30_000) { !model.isImporting }
            settle(model)

            val place = view().places.first()
            assertTrue("the place was not filled: ${model.notice?.text}", place.filled)
            assertTrue("the place still shows its old file", place.file != filledBefore)
            waitForScratchGone()
        } finally {
            runCatching { end.close() }
        }
    }

    @Test
    fun a_pick_that_cannot_be_read_ends_its_import() {
        val model = opened(createProject(Places.root).also(projects::add))
        var used = false
        compose.runOnUiThread { model.takePicked(target, Uri.parse("content://${target.packageName}.files/nowhere")) { used = true } }
        compose.waitUntil(30_000) { !model.isImporting }
        assertEquals(false, used)
        assertNotNull(model.notice)
        waitForScratchGone()
    }
}
