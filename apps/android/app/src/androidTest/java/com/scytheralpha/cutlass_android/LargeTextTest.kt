package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.requiredWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.semantics.SemanticsNode
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ExportQuality
import uniffi.cutlass_ffi_bindings.SpeechStage
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.VoiceStage
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.toolBar

/** The editor and the export sheet with the phone's text at its largest: names are whole and nothing runs over play. */
@RunWith(AndroidJUnit4::class)
class LargeTextTest {
    @get:Rule
    val compose = createComposeRule()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    @Before
    fun prepare() {
        Places.set(target)
    }

    @After
    fun close() {
        scope.cancel()
    }

    private fun shown(fontScale: Float, content: @Composable () -> Unit) {
        compose.setContent {
            MaterialTheme {
                val density = LocalDensity.current
                CompositionLocalProvider(LocalDensity provides Density(density.density, fontScale), content = content)
            }
        }
        compose.waitForIdle()
    }

    private fun SemanticsNode.layout(): TextLayoutResult {
        val found = ArrayList<TextLayoutResult>()
        compose.runOnUiThread { config[SemanticsActions.GetTextLayoutResult].action!!(found) }
        return found.single()
    }

    /**
     * Whether all of the words have room and no word is broken in two. Not
     * `hasVisualOverflow`: the layout handed to semantics is made again for
     * them, and says it overflows even where it does not.
     */
    private fun TextLayoutResult.whole(): Boolean {
        if (multiParagraph.didExceedMaxLines || isLineEllipsized(lineCount - 1)) return false
        if (multiParagraph.height > size.height + 1) return false
        if (lineCount == 1 && multiParagraph.maxIntrinsicWidth > size.width + 1) return false
        val words = layoutInput.text.text
        return (0 until lineCount - 1).none { line ->
            val end = getLineEnd(line)
            words[end - 1].isLetterOrDigit() && words.getOrNull(end)?.isLetterOrDigit() == true
        }
    }

    /** Every text on screen that does not show all of its words. */
    private fun cut(): List<String> =
        compose.onAllNodes(
            SemanticsMatcher.keyIsDefined(SemanticsActions.GetTextLayoutResult),
            useUnmergedTree = true,
        ).fetchSemanticsNodes()
            .map { it.layout() }
            .filter { !it.whole() }
            .map { it.layoutInput.text.text }

    private fun toolNamesAreWhole(fontScale: Float) {
        shown(fontScale) { Box(Modifier.requiredWidth(360.dp)) { ToolBarView(toolBar(ToolBar.ROOT), back = {}) {} } }
        assertEquals("cut at $fontScale", emptyList<String>(), cut())
    }

    @Test
    fun tool_names_are_whole_with_large_text() = toolNamesAreWhole(1.3f)

    @Test
    fun tool_names_are_whole_with_the_largest_text() = toolNamesAreWhole(2f)

    private fun choicesAreWhole(fontScale: Float) {
        lateinit var model: EditorModel
        val project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        shown(fontScale) {
            Column(Modifier.requiredWidth(320.dp).height(560.dp).verticalScroll(rememberScrollState())) {
                ExportSheetChoosing(
                    model,
                    sides = listOf(720u, 1080u, 2160u),
                    side = 1080u,
                    chooseSide = {},
                    rates = listOf(24u, 30u, 60u),
                    rate = 0u,
                    chooseRate = {},
                    quality = ExportQuality.RECOMMENDED,
                    chooseQuality = {},
                    start = {},
                )
            }
        }
        assertEquals("cut at $fontScale", emptyList<String>(), cut())
        val lines = compose.onNodeWithText("Recommended", useUnmergedTree = true).fetchSemanticsNode().layout().lineCount
        assertEquals("Recommended is on one line", 1, lines)
        compose.runOnUiThread { model.close() }
    }

    @Test
    fun export_choices_are_whole_with_large_text() = choicesAreWhole(1.3f)

    @Test
    fun export_choices_are_whole_with_the_largest_text() = choicesAreWhole(2f)

    /** The banner of a long job on a narrow phone keeps the whole of its Stop. */
    private fun bannerKeepsStop(begin: (EditorModel) -> Unit, banner: @Composable (EditorModel) -> Unit) {
        lateinit var model: EditorModel
        val project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { begin(model) }
        try {
            shown(2f) { Box(Modifier.requiredWidth(360.dp).testTag("phone")) { banner(model) } }
            val phone = compose.onNodeWithTag("phone").fetchSemanticsNode().boundsInRoot
            val stop = compose.onNodeWithText("Stop", useUnmergedTree = true).fetchSemanticsNode()
            assertTrue("Stop is cut: ${stop.size}", stop.layout().whole())
            assertTrue("Stop ${stop.boundsInRoot} is off $phone", stop.boundsInRoot.right <= phone.right)
        } finally {
            compose.runOnUiThread {
                aiJobs.remove(model)
                voiceJobs.remove(model)
                model.close()
            }
            runCatching { deleteProject(Places.root, project) }
        }
    }

    @Test
    fun the_captions_banner_keeps_stop_with_the_largest_text() = bannerKeepsStop(
        begin = { it.speech = EditorModel.SpeechWork(SpeechStage.DOWNLOADING, 0.5f) },
    ) { SpeechBanner(it) }

    @Test
    fun the_ai_banner_keeps_stop_with_the_largest_text() = bannerKeepsStop(
        begin = { aiJobs[it] = AIWork("Remove background", "clip", "Reading the picture", 0.5) },
    ) { AIBanner(it) }

    @Test
    fun the_voice_banner_keeps_stop_with_the_largest_text() = bannerKeepsStop(
        begin = { voiceJobs[it] = VoiceWork(VoiceStage.DOWNLOADING, fraction = 0.5) },
    ) { VoiceBanner(it, hidden = false) }

    @Test
    fun the_clock_and_the_title_keep_clear_of_the_buttons() {
        val scratch = File(target.cacheDir, "large-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val path = createProject(Places.root)
        lateinit var model: EditorModel
        compose.runOnUiThread { model = EditorModel(path, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        compose.runOnUiThread { model.importFile(still.path) }
        runBlocking(Dispatchers.Main) { model.settled() }
        compose.runOnUiThread { model.close() }
        scratch.deleteRecursively()
        val project = listProjects(Places.root).first { it.path == path }

        shown(2f) { EditorScreen(project) {} }
        compose.waitUntil(60_000) {
            compose.onAllNodesWithContentDescription("Mute clip audio").fetchSemanticsNodes().isNotEmpty()
        }
        compose.waitForIdle()
        val play = compose.onNodeWithContentDescription("Play").fetchSemanticsNode().boundsInRoot
        val clock = compose.onNode(hasText("00:00 / ", substring = true)).fetchSemanticsNode().boundsInRoot
        assertTrue("the clock $clock runs over play $play", clock.right <= play.left)
        val export = compose.onNodeWithText("Export").fetchSemanticsNode().boundsInRoot
        val title = compose.onNodeWithText(project.name).fetchSemanticsNode().boundsInRoot
        assertTrue("the title $title runs under Export $export", title.right <= export.left)
        // The title may end in dots; everything else is whole.
        assertEquals(emptyList<String>(), cut() - project.name)
    }
}
