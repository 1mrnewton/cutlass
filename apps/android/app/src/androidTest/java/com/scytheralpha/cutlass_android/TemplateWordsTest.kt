package com.scytheralpha.cutlass_android

import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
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
import org.junit.Assert.assertNotNull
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
 * Words typed into a template are kept however the typing ends: the
 * panel's check, another field, or leaving the editor, and not only the
 * keyboard's Done key. They used to stay in the panel, and go with it.
 */
@RunWith(AndroidJUnit4::class)
class TemplateWordsTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val projects = mutableListOf<String>()
    private var template: String? = null
    private var model: EditorModel? = null
    private lateinit var project: String
    private lateinit var clip: String

    /** Where the panel lists the first text added and the second. */
    private var order = listOf(0, 1)

    /** A project made from a template of one photo and two texts, open. */
    @Before
    fun prepare() {
        Places.set(target)
        val source = createProject(Places.root).also(projects::add)
        val first = opened(source)
        val folder = File(target.cacheDir, "template-words-${System.nanoTime()}").apply { mkdirs() }
        val photo = File(folder, "photo.png")
        instrumentation.context.assets.open("pattern.png").use { input -> photo.outputStream().use { input.copyTo(it) } }
        compose.runOnUiThread { first.importFile(photo.path) }
        settle(first)
        folder.deleteRecursively()
        val photoClip = first.lanes.first { it.main }.clips.first().id
        val texts = listOf("First words", "Second words").map { words ->
            var added: String? = null
            compose.runOnUiThread { first.edit(then = { added = it }) { it.addText(words, "", 0L) } }
            compose.waitUntil(30_000) { added != null }
            added!!
        }
        compose.runOnUiThread {
            first.setTemplateMark(photoClip, TemplateMarkKind.SLOT)
            texts.forEach { first.setTemplateMark(it, TemplateMarkKind.TEXT) }
        }
        settle(first)
        left(first)
        template = saveAsTemplate(Places.root, source, "Words test ${System.nanoTime()}", "Mine")
        project = useTemplate(Places.root, template!!).also(projects::add)
        val made = opened(project)
        clip = templateClip(made)
        val listed = words(made)
        assertEquals(setOf("First words", "Second words"), listed.toSet())
        // The panel lists the texts in the template's order, whichever that is.
        if (listed.first() != "First words") order = listOf(1, 0)
    }

    @After
    fun close() {
        compose.runOnUiThread { model?.close() }
        scope.cancel()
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

    /** Close `model` and wait until it has. */
    private fun left(model: EditorModel) {
        compose.runOnUiThread { model.close() }
        this.model = null
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))
    }

    private fun settle(model: EditorModel) {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
    }

    private fun <T> asked(model: EditorModel, read: (EditorInterface) -> T): T {
        var heard: Result<T>? = null
        compose.runOnUiThread { model.ask(read) { heard = it } }
        compose.waitUntil(30_000) { heard != null }
        return heard!!.getOrThrow()
    }

    private fun templateClip(model: EditorModel): String {
        val found = model.lanes.flatMap { it.clips }.map { it.id }.firstOrNull { id ->
            asked(model) { it.templateView(id) } != null
        }
        assertNotNull("the project made from the template has no template clip", found)
        return found!!
    }

    /** The template's words as the project has them. */
    private fun words(model: EditorModel): List<String> =
        asked(model) { it.templateView(clip) }!!.texts.map { it.words }.let { read -> order.map { read[it] } }

    private fun field(index: Int) = compose.onAllNodesWithContentDescription("Template words")[order[index]]

    private fun waitForFields() = compose.waitUntil(30_000) {
        compose.onAllNodesWithContentDescription("Template words").fetchSemanticsNodes().size == 2
    }

    @Test
    fun the_panels_check_keeps_the_words_typed() {
        val model = model!!
        var open by mutableStateOf(true)
        compose.setContent { if (open) TemplatePanel(model, clip) { open = false } }
        waitForFields()
        field(0).performTextReplacement("Typed, then the check")
        compose.onNodeWithContentDescription("Done").performClick()
        compose.waitForIdle()
        assertEquals(false, open)
        settle(model)
        assertEquals(listOf("Typed, then the check", "Second words"), words(model))
        assertEquals(null, model.notice)
    }

    @Test
    fun going_to_the_next_field_keeps_the_words_of_the_one_left() {
        val model = model!!
        compose.setContent { TemplatePanel(model, clip) {} }
        waitForFields()
        field(0).performTextReplacement("Left for the next")
        field(1).performClick()
        compose.waitForIdle()
        settle(model)
        // The first field's words are in the project with the panel still open.
        assertEquals(listOf("Left for the next", "Second words"), words(model))
        // One undo step for the field, not one a letter.
        field(1).performTextReplacement("And the second")
        field(0).performClick()
        compose.waitForIdle()
        settle(model)
        assertEquals(listOf("Left for the next", "And the second"), words(model))
        compose.runOnUiThread { model.undo() }
        settle(model)
        assertEquals(listOf("Left for the next", "Second words"), words(model))
    }

    @Test
    fun leaving_the_editor_keeps_the_words_typed() {
        val first = model!!
        var open by mutableStateOf(true)
        compose.setContent {
            if (open) {
                // As the editor screen does: the project closes when the screen goes.
                DisposableEffect(first) { onDispose { first.close() } }
                TemplatePanel(first, clip) {}
            }
        }
        waitForFields()
        field(1).performTextReplacement("Typed, then home")
        open = false
        compose.waitForIdle()
        model = null
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        assertTrue(closed.await(60, TimeUnit.SECONDS))

        val again = opened(project)
        clip = templateClip(again)
        assertEquals(listOf("First words", "Typed, then home"), words(again))
    }
}
