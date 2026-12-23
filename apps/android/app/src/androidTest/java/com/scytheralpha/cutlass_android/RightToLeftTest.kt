package com.scytheralpha.cutlass_android

import androidx.compose.runtime.CompositionLocalProvider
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
            // The clip starts at the playhead, in the middle of the strip, on the mute button's row.
            val row = compose.onNodeWithContentDescription("Mute clip audio").fetchSemanticsNode().boundsInRoot
            val width = compose.onRoot().fetchSemanticsNode().boundsInRoot.width
            compose.onRoot().performTouchInput { click(Offset(width / 2 + 24f * density, row.center.y)) }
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
        // Time runs to the right: the clip's end is right of its start, right of the playhead.
        val width = compose.onRoot().fetchSemanticsNode().boundsInRoot.width
        assertTrue(selected.getValue("Trim end").first().left > selected.getValue("Trim start").first().left)
        assertTrue(selected.getValue("Trim end").first().left > width / 2)

        compose.runOnUiThread { reads = LayoutDirection.Rtl }
        doorIdle()
        val (openRtl, selectedRtl) = both()
        assertEquals("the open project", open, openRtl)
        assertEquals("the selected clip", selected, selectedRtl)
    }
}
