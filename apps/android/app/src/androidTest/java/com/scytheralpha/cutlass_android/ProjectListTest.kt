package com.scytheralpha.cutlass_android

import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextReplacement
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.renameProject

/**
 * The project list after a quick change. A delete or a rename of a small
 * project ends in a millisecond or two, before the screen draws its next
 * frame, so no frame ever shows the job running. The list is read again
 * all the same: the deleted project is gone and the new name shows.
 */
@RunWith(AndroidJUnit4::class)
class ProjectListTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val name = "Quick ${System.nanoTime()}"
    private val renamed = "$name again"
    private lateinit var path: String

    @Before
    fun prepare() {
        Places.set(target)
        path = createProject(Places.root)
        renameProject(Places.root, path, name)
    }

    @After
    fun remove() {
        if (listProjects(Places.root).any { it.path == path }) deleteProject(Places.root, path)
    }

    private fun listed(): List<String> = listProjects(Places.root).filter { it.path == path }.map { it.name }

    /** How many cards the screen shows under this name. */
    private fun cards(named: String): Int =
        compose.onAllNodesWithContentDescription("More for $named").fetchSemanticsNodes().size

    /** Open the list and the project's menu. */
    private fun menu() {
        compose.setContent { ProjectsScreen {} }
        compose.waitUntil(30_000) { cards(name) == 1 }
        compose.onNodeWithContentDescription("More for $name").performClick()
        compose.waitForIdle()
    }

    /**
     * Tap the question's confirm button and let the job run to its end
     * with no frame drawn meanwhile, as when it is quicker than a frame;
     * then let the screen draw again.
     */
    private fun confirmWithinOneFrame(button: String, ended: () -> Boolean) {
        compose.mainClock.autoAdvance = false
        compose.onNode(hasText(button) and hasClickAction()).performClick()
        val until = System.nanoTime() + 30_000_000_000
        while (!ended() || ListJobs.shared.doing != null) {
            assertTrue("the job did not end", System.nanoTime() < until)
            compose.waitForIdle()
            Thread.sleep(10)
        }
        compose.mainClock.autoAdvance = true
        compose.waitForIdle()
    }

    /** Give the list's read, which runs off the main thread, time to land. */
    private fun shows(what: () -> Boolean): Boolean {
        val until = System.nanoTime() + 5_000_000_000
        while (!what() && System.nanoTime() < until) {
            compose.waitForIdle()
            Thread.sleep(20)
        }
        return what()
    }

    @Test
    fun a_project_deleted_within_one_frame_leaves_the_list() {
        menu()
        compose.onNodeWithText("Delete").performClick()
        compose.waitUntil(10_000) { compose.onAllNodesWithText("Delete $name?").fetchSemanticsNodes().isNotEmpty() }
        compose.waitForIdle()

        confirmWithinOneFrame("Delete") { listed().isEmpty() }

        assertTrue("the deleted project is still on the list", shows { cards(name) == 0 })
    }

    @Test
    fun a_project_renamed_within_one_frame_shows_its_new_name() {
        menu()
        compose.onNodeWithText("Rename").performClick()
        compose.waitUntil(10_000) { compose.onAllNodesWithText("Rename project").fetchSemanticsNodes().isNotEmpty() }
        compose.waitForIdle()
        compose.onNode(hasSetTextAction()).performTextReplacement(renamed)
        compose.waitForIdle()

        confirmWithinOneFrame("Rename") { listed() == listOf(renamed) }

        assertTrue("the list still shows the old name", shows { cards(renamed) == 1 })
        assertEquals(0, cards(name))
    }
}
