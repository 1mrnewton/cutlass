package com.scytheralpha.cutlass_android

import androidx.activity.ComponentActivity
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performImeAction
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.listProjects

/**
 * Words typed into a template and not sent yet go into the project before
 * Export and Undo, in the app's own editor screen. A tap on either does not
 * take the cursor from the field or close the panel, so the words stayed
 * behind: the movie had the template's own words, and Undo took an older
 * step.
 */
@RunWith(AndroidJUnit4::class)
class TemplateWordsScreenTest {
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private lateinit var made: TemplateFixture
    private lateinit var model: EditorModel
    private lateinit var clip: String
    private var shown by mutableStateOf(true)

    /** Where the panel lists the first text added and the second. */
    private var order = listOf(0, 1)

    @Before
    fun open() {
        made = TemplateFixture.make()
        val summary: ProjectSummary = listProjects(Places.root).first { it.path == made.project }
        compose.setContent {
            if (shown) EditorScreen(summary, { scope -> EditorModel(made.project, scope).also { model = it } }) {}
        }
        compose.waitUntil(60_000) { !model.isOpening }
        val found = model.lanes.flatMap { it.clips }.map { it.id }.firstOrNull { id -> asked { it.templateView(id) } != null }
        assertNotNull("the project made from the template has no template clip", found)
        clip = found!!
        if (asked { it.templateView(clip) }!!.texts.first().words != TemplateFixture.FIRST) order = listOf(1, 0)
        assertEquals(listOf(TemplateFixture.FIRST, TemplateFixture.SECOND), words())
    }

    @After
    fun close() {
        shown = false
        compose.waitForIdle()
        val closed = CountDownLatch(1)
        EditorDoor.shared.leave { closed.countDown() }
        closed.await(60, TimeUnit.SECONDS)
        if (::made.isInitialized) made.delete()
    }

    private fun settle() {
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.waitForIdle()
    }

    private fun until(what: String, met: () -> Boolean) {
        runCatching { compose.waitUntil(20_000) { met() } }
        assertTrue(what, met())
    }

    private fun <T> asked(read: (EditorInterface) -> T): T {
        var heard: Result<T>? = null
        compose.runOnUiThread { model.ask(read) { heard = it } }
        compose.waitUntil(30_000) { heard != null }
        return heard!!.getOrThrow()
    }

    /** The template's words as the project has them. */
    private fun words(): List<String> =
        asked { it.templateView(clip) }!!.texts.map { it.words }.let { read -> order.map { read[it] } }

    private fun field(index: Int) = compose.onAllNodesWithContentDescription("Template words")[order[index]]

    /** What the field shows. */
    private fun fieldShows(index: Int): String? =
        field(index).fetchSemanticsNode().config.getOrNull(SemanticsProperties.EditableText)?.let(AnnotatedString::text)

    private fun shows(text: String) = compose.onAllNodes(hasText(text)).fetchSemanticsNodes().isNotEmpty()

    private fun openTemplate() {
        compose.runOnUiThread { model.selectedClip = clip }
        until("Template is on the clip's bar") { shows("Template") }
        compose.onNodeWithText("Template").performScrollTo().performClick()
        until("the panel shows its fields") {
            compose.onAllNodes(hasContentDescription("Template words")).fetchSemanticsNodes().size == 2
        }
        settle()
    }

    @Test
    fun export_takes_the_words_still_in_their_field() {
        openTemplate()
        field(0).performTextReplacement("Typed, then Export")
        compose.onNodeWithText("Export").performClick()
        until("the sheet opens") { shows("Resolution") }
        settle()
        assertEquals(
            "the movie would have the template's own words",
            listOf("Typed, then Export", TemplateFixture.SECOND),
            words(),
        )
        val saved = File(made.project).walk().filter { it.isFile && it.extension == "json" }
            .any { it.readText().contains("Typed, then Export") }
        assertTrue("the words are not in the project on the disk", saved)
        assertEquals(null, model.notice)
    }

    @Test
    fun undo_takes_back_the_words_still_in_their_field() {
        openTemplate()
        field(1).performTextReplacement("Sent first")
        field(1).performImeAction()
        settle()
        assertEquals(listOf(TemplateFixture.FIRST, "Sent first"), words())

        field(0).performTextReplacement("Typed, then Undo")
        compose.onNodeWithContentDescription("Undo").performClick()
        compose.waitForIdle()
        settle()
        assertEquals("Undo took an older step", listOf(TemplateFixture.FIRST, "Sent first"), words())
        until("the field still shows the words Undo took back") { fieldShows(0) == TemplateFixture.FIRST }

        // The panel's check sends nothing more, and Redo brings the typed words back.
        compose.onNodeWithContentDescription("Done").performClick()
        compose.waitForIdle()
        settle()
        assertEquals(listOf(TemplateFixture.FIRST, "Sent first"), words())
        compose.onNodeWithContentDescription("Redo").performClick()
        compose.waitForIdle()
        settle()
        assertEquals("the redo was dropped", listOf("Typed, then Undo", "Sent first"), words())
        assertEquals(null, model.notice)
    }
}
