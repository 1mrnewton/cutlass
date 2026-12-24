package com.scytheralpha.cutlass_android

import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performSemanticsAction
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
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
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.TemplateMarkKind
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.deleteTemplate
import uniffi.cutlass_ffi_bindings.saveAsTemplate
import uniffi.cutlass_ffi_bindings.useTemplate

/**
 * The template panel's music volume is the project's. It showed 100 the
 * first time a template's panel was opened, whatever the project held, and
 * did not follow Undo.
 */
@RunWith(AndroidJUnit4::class)
class TemplateVolumeTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val projects = mutableListOf<String>()
    private var template: String? = null
    private var model: EditorModel? = null
    private lateinit var project: String

    /** A project made from a template of one photo and one sound, its music at 30, closed. */
    @Before
    fun prepare() {
        Places.set(target)
        val source = createProject(Places.root).also(projects::add)
        val first = opened(source)
        val folder = File(target.cacheDir, "template-volume-${System.nanoTime()}").apply { mkdirs() }
        val photo = File(folder, "photo.png")
        instrumentation.context.assets.open("pattern.png").use { input -> photo.outputStream().use { input.copyTo(it) } }
        val sound = File(folder, "music.wav")
        silence(sound)
        act(first) { first.importFile(photo.path) }
        val photoClip = first.lanes.flatMap { it.clips }.single().id
        act(first) { first.importFile(sound.path) }
        val soundClip = first.lanes.flatMap { it.clips }.single { it.id != photoClip }.id
        act(first) {
            first.setTemplateMark(photoClip, TemplateMarkKind.SLOT)
            first.setTemplateMark(soundClip, TemplateMarkKind.MUSIC)
        }
        folder.deleteRecursively()
        left(first)
        template = saveAsTemplate(Places.root, source, "Volume test ${System.nanoTime()}", "Mine")
        project = useTemplate(Places.root, template!!).also(projects::add)
        val made = opened(project)
        val clip = templateClip(made)
        act(made) { made.setTemplateMusicVolume(clip, 0.3) }
        left(made)
    }

    @After
    fun close() {
        compose.runOnUiThread { model?.close() }
        scope.cancel()
        template?.let { runCatching { deleteTemplate(Places.root, it) } }
        for (project in projects) runCatching { deleteProject(Places.root, project) }
    }

    /** One second of a silent 16-bit sound. */
    private fun silence(file: File) {
        val size = 48_000 * 2
        val head = ByteBuffer.allocate(44 + size).order(ByteOrder.LITTLE_ENDIAN)
        head.put("RIFF".toByteArray()).putInt(36 + size).put("WAVE".toByteArray())
        head.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(48_000).putInt(96_000).putShort(2).putShort(16)
        head.put("data".toByteArray()).putInt(size)
        file.writeBytes(head.array())
    }

    private fun opened(project: String): EditorModel {
        lateinit var made: EditorModel
        compose.runOnUiThread { made = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !made.isOpening }
        model = made
        return made
    }

    /** Close `model` and wait until it has. */
    private fun left(model: EditorModel) {
        compose.runOnUiThread { model.close() }
        this.model = null
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
    }

    /** Do `work` on the main thread, and wait for what it sent to Rust. */
    private fun act(model: EditorModel, work: () -> Unit) {
        compose.runOnUiThread(work)
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        assertEquals(null, model.notice?.text)
    }

    private fun <T> asked(model: EditorModel, read: (EditorInterface) -> T): T {
        var heard: Result<T>? = null
        compose.runOnUiThread { model.ask(read) { heard = it } }
        compose.waitUntil(30_000) { heard != null }
        return heard!!.getOrThrow()
    }

    private fun templateClip(model: EditorModel): String =
        model.lanes.flatMap { it.clips }.map { it.id }.first { id -> asked(model) { it.templateView(id) } != null }

    private fun assertShown(number: String) {
        compose.waitForIdle()
        compose.onNodeWithText(number).assertExists("the panel does not show $number")
        val slider: ProgressBarRangeInfo? = compose.onNodeWithContentDescription("Music volume")
            .fetchSemanticsNode().config.getOrNull(SemanticsProperties.ProgressBarRangeInfo)
        assertEquals(number.toFloat() / 100, slider!!.current, 0.001f)
    }

    @Test
    fun the_panel_shows_the_volume_the_project_has() {
        val model = opened(project)
        val clip = templateClip(model)
        compose.setContent { TemplatePanel(model, clip) {} }
        compose.waitUntil(30_000) {
            compose.onAllNodesWithContentDescription("Music volume").fetchSemanticsNodes().isNotEmpty()
        }
        act(model) {}
        assertShown("30")

        compose.onNodeWithContentDescription("Music volume")
            .performSemanticsAction(SemanticsActions.SetProgress) { it(1.5f) }
        act(model) {}
        assertShown("150")
        assertEquals(1.5, asked(model) { it.templateView(clip) }!!.musicVolume, 0.001)
        act(model) { model.undo() }
        assertShown("30")
    }
}
