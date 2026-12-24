package com.scytheralpha.cutlass_android

import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.style.ResolvedTextDirection
import androidx.compose.ui.window.Dialog
import org.junit.Assert.assertNotNull
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.semantics.getOrNull
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.click
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.unit.LayoutDirection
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
import uniffi.cutlass_ffi_bindings.listProjects

/**
 * The editor on a phone whose language reads right to left (Arabic,
 * Hebrew, Persian, Urdu): the timeline's clips and buttons and the
 * preview's handles are where they are on a left-to-right phone, on their
 * ruler and on their item.
 */
@RunWith(AndroidJUnit4::class)
class RightToLeftTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var still: File

    @Before
    fun prepare() {
        Places.set(target)
        val scratch = File(target.cacheDir, "rtl-${System.nanoTime()}").apply { mkdirs() }
        still = File(scratch, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
    }

    @After
    fun close() {
        scope.cancel()
    }

    private fun doorIdle() {
        compose.waitForIdle()
        val idle = CountDownLatch(1)
        EditorDoor.shared.leave { idle.countDown() }
        assertTrue(idle.await(60, TimeUnit.SECONDS))
    }

    /** A project with one picture on the main row, saved and closed. */
    private fun projectWithAPicture(): String {
        val path = createProject(Places.root)
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(path, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
        assertTrue(model.hasClips)
        compose.runOnUiThread { model.close() }
        doorIdle()
        return path
    }

    /** Where everything with a name is on the screen. */
    private fun places(): Map<String, List<Rect>> =
        compose.onAllNodes(SemanticsMatcher("named") {
            it.config.getOrNull(SemanticsProperties.ContentDescription) != null
        }).fetchSemanticsNodes()
            .groupBy { it.config[SemanticsProperties.ContentDescription].joinToString() }
            .mapValues { (_, nodes) -> nodes.map { it.boundsInRoot }.sortedBy { it.left } }

    @Test
    fun the_editor_is_laid_out_the_same_under_a_right_to_left_language() {
        val path = projectWithAPicture()
        val project = listProjects(Places.root).first { it.path == path }
        var reads by mutableStateOf(LayoutDirection.Ltr)
        compose.setContent {
            key(reads) {
                CompositionLocalProvider(LocalLayoutDirection provides reads) {
                    EditorScreen(project) {}
                }
            }
        }

        /** The timeline once the project is open, then with its clip selected and the handles out. */
        fun both(): Pair<Map<String, List<Rect>>, Map<String, List<Rect>>> {
            compose.waitUntil(60_000) {
                compose.onAllNodesWithContentDescription("Mute clip audio").fetchSemanticsNodes().isNotEmpty()
            }
            compose.waitForIdle()
            val open = places()
            // The clip starts at the playhead, just right of the mute button and on its row,
            // with the phone upright or sideways.
            val row = compose.onNodeWithContentDescription("Mute clip audio").fetchSemanticsNode().boundsInRoot
            compose.onRoot().performTouchInput { click(Offset(row.right + 40f * density, row.center.y)) }
            compose.waitUntil(30_000) {
                compose.onAllNodesWithContentDescription("Delete clip").fetchSemanticsNodes().isNotEmpty() &&
                    compose.onAllNodesWithContentDescription("Trim end").fetchSemanticsNodes().isNotEmpty()
            }
            compose.waitForIdle()
            return open to places()
        }

        val (open, selected) = both()
        for (name in listOf("Add media", "Cover", "Mute clip audio")) assertTrue(name, name in open)
        for (name in listOf("Trim start", "Trim end", "Delete clip", "Scale and turn")) assertTrue(name, name in selected)
        // Time runs to the right: the clip's end is right of its start, and both right of the row's buttons.
        assertTrue(selected.getValue("Trim end").first().left > selected.getValue("Trim start").first().left)
        assertTrue(selected.getValue("Trim start").first().right > open.getValue("Mute clip audio").first().right)

        compose.runOnUiThread { reads = LayoutDirection.Rtl }
        doorIdle()
        val (openRtl, selectedRtl) = both()
        assertEquals("the open project", open, openRtl)
        assertEquals("the selected clip", selected, selectedRtl)
    }

    /** How a text or a field has set its words. */
    private fun SemanticsNodeInteraction.laidOut(): TextLayoutResult {
        val results = mutableListOf<TextLayoutResult>()
        performSemanticsAction(SemanticsActions.GetTextLayoutResult) { it(results) }
        return results.first()
    }

    /** The text panel on a title, inside the left-to-right editor, on a phone that reads `reads`. */
    private fun textPanel(reads: LayoutDirection) {
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        var title: String? = null
        compose.runOnUiThread {
            model.typeText(TypingTarget(null), "Hello world", "Inter[opsz,wght].ttf") { title = it }
        }
        compose.waitUntil(10_000) { title != null || model.notice != null }
        assertNotNull(model.notice?.text ?: "no title was added", title)
        compose.setContent {
            CompositionLocalProvider(LocalLayoutDirection provides reads) {
                LeftToRight {
                    Column {
                        Text(ARABIC, Modifier.fillMaxWidth().testTag("shown"))
                        Text("00:00 / 00:06", Modifier.fillMaxWidth().testTag("clock"))
                        TextPanel(model, title) {}
                    }
                }
            }
        }
        compose.waitForIdle()
    }

    @Test
    fun arabic_words_read_right_to_left_in_the_left_to_right_editor() {
        textPanel(LayoutDirection.Rtl)
        // A person's own words, shown: an Arabic sentence, aligned right,
        // its "!" at the left end, where the sentence ends.
        val shown = compose.onNodeWithTag("shown").laidOut()
        assertEquals(ResolvedTextDirection.Rtl, shown.getParagraphDirection(0))
        assertTrue("aligned right", shown.getBoundingBox(0).right > shown.size.width * 0.9f)
        assertTrue("the ! ends the sentence", shown.getBoundingBox(ARABIC.lastIndex).left < shown.getBoundingBox(0).left)
        // Digits alone keep their order: the time now, then the length.
        val clock = compose.onNodeWithTag("clock").laidOut()
        assertEquals(ResolvedTextDirection.Ltr, clock.getParagraphDirection(0))
        assertTrue("aligned left", clock.getBoundingBox(0).left < clock.size.width * 0.1f)

        // The title's field: Latin words typed on this phone are still a left-to-right line.
        val field = compose.onNodeWithContentDescription("Enter text")
        assertEquals(ResolvedTextDirection.Ltr, field.laidOut().getParagraphDirection(0))
        // Typed in Arabic, with a number inside.
        field.performTextReplacement(MIXED)
        compose.waitForIdle()
        val typed = field.laidOut()
        assertEquals(ResolvedTextDirection.Rtl, typed.getParagraphDirection(0))
        assertTrue(
            "the ! ends the sentence",
            typed.getBoundingBox(MIXED.lastIndex).left < typed.getBoundingBox(0).left,
        )
        assertTrue("the line starts at the field's right edge", typed.getBoundingBox(0).right > typed.size.width * 0.9f)
        assertTrue("the words have the field's width", typed.size.width > field.fetchSemanticsNode().size.width * 0.8f)
        assertTrue("the number is after the first word", typed.getBoundingBox(MIXED.indexOf('1')).left < typed.getBoundingBox(0).left)
        assertTrue("the number is before the !", typed.getBoundingBox(MIXED.indexOf('1')).left > typed.getBoundingBox(MIXED.lastIndex).left)
        // An empty field waits on the side this phone's words start from.
        val search = compose.onNodeWithContentDescription("Search fonts").laidOut()
        assertEquals(ResolvedTextDirection.Rtl, search.getParagraphDirection(0))
    }

    @Test
    fun on_a_left_to_right_phone_an_empty_field_waits_on_the_left_and_arabic_still_reads_its_way() {
        textPanel(LayoutDirection.Ltr)
        val search = compose.onNodeWithContentDescription("Search fonts").laidOut()
        assertEquals(ResolvedTextDirection.Ltr, search.getParagraphDirection(0))
        val field = compose.onNodeWithContentDescription("Enter text")
        field.performTextReplacement(MIXED)
        compose.waitForIdle()
        assertEquals(ResolvedTextDirection.Rtl, field.laidOut().getParagraphDirection(0))
        field.performTextReplacement("Hello")
        compose.waitForIdle()
        assertTrue("a left-to-right line starts at the left edge", field.laidOut().getBoundingBox(0).left < 2f)
        assertEquals(ResolvedTextDirection.Rtl, compose.onNodeWithTag("shown").laidOut().getParagraphDirection(0))
    }

    @OptIn(ExperimentalMaterial3Api::class)
    @Test
    fun a_dialog_and_a_sheet_opened_from_the_editor_are_laid_out_left_to_right_too() {
        var inDialog: LayoutDirection? = null
        var inSheet: LayoutDirection? = null
        compose.setContent {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                LeftToRight {
                    Dialog(onDismissRequest = {}) {
                        inDialog = LocalLayoutDirection.current
                        Text(ARABIC, Modifier.fillMaxWidth().testTag("in dialog"))
                    }
                    ModalBottomSheet(onDismissRequest = {}) {
                        inSheet = LocalLayoutDirection.current
                        Text(ARABIC, Modifier.fillMaxWidth().testTag("in sheet"))
                    }
                }
            }
        }
        compose.waitForIdle()
        assertEquals(LayoutDirection.Ltr, inDialog)
        assertEquals(LayoutDirection.Ltr, inSheet)
        for (tag in listOf("in dialog", "in sheet")) {
            assertEquals(tag, ResolvedTextDirection.Rtl, compose.onNodeWithTag(tag).laidOut().getParagraphDirection(0))
        }
    }

    private companion object {
        /** "Hello!" */
        const val ARABIC = "\u0645\u0631\u062D\u0628\u0627!"

        /** "Hello 12 world!" */
        const val MIXED = "\u0645\u0631\u062D\u0628\u0627 12 \u0639\u0627\u0644\u0645!"
    }
}
