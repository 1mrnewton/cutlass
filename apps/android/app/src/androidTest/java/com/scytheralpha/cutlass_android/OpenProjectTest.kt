package com.scytheralpha.cutlass_android

import android.os.Looper
import androidx.compose.ui.test.junit4.StateRestorationTester
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.renameProject

/**
 * Opening a project reads only that one: the list is not read again for
 * it, and where only its path is known, not on the main thread.
 */
@RunWith(AndroidJUnit4::class)
class OpenProjectTest {
    @get:Rule
    val compose = createComposeRule()

    private lateinit var project: String
    private val name = "Opened ${System.nanoTime()}"

    /** Whether each read of the list was on the main thread. */
    private val reads: MutableList<Boolean> = Collections.synchronizedList(mutableListOf())

    @Before
    fun prepare() {
        Places.set(InstrumentationRegistry.getInstrumentation().targetContext)
        project = createProject(Places.root)
        project = renamed(project)
    }

    private fun renamed(path: String): String {
        renameProject(Places.root, path, name)
        return listProjects(Places.root).first { it.name == name }.path
    }

    @After
    fun close() {
        runCatching { deleteProject(Places.root, project) }
    }

    private fun read(): List<ProjectSummary> {
        reads += Looper.myLooper() == Looper.getMainLooper()
        return listProjects(Places.root)
    }

    private fun waitForText(text: String) =
        compose.waitUntil(60_000) { compose.onAllNodesWithText(text).fetchSemanticsNodes().isNotEmpty() }

    private fun waitForEditor() {
        compose.waitUntil(60_000) {
            compose.onAllNodesWithContentDescription("Home").fetchSemanticsNodes().isNotEmpty()
        }
        compose.waitForIdle()
    }

    /**
     * Wait until the project on screen has opened, which the Home button
     * does not wait for: the door does one thing after another, and this is
     * behind the opening. A folder deleted before that is made again by it.
     */
    private fun waitForOpen() {
        val opened = CountDownLatch(1)
        EditorDoor.shared.leave(opened::countDown)
        assertTrue("the project did not open", opened.await(60, TimeUnit.SECONDS))
    }

    @Test
    fun a_tapped_project_opens_without_the_list_read_again() {
        compose.setContent { AppScreen(::read) }
        waitForText(name)
        compose.onNodeWithText(name).performClick()
        waitForEditor()
        assertEquals(emptyList<Boolean>(), reads.toList())
        compose.onNodeWithContentDescription("Home").performClick()
        waitForText("Projects")
    }

    @Test
    fun a_project_open_when_the_app_was_ended_opens_again_without_holding_the_main_thread() {
        val ended = StateRestorationTester(compose)
        ended.setContent { AppScreen(::read) }
        waitForText(name)
        compose.onNodeWithText(name).performClick()
        waitForEditor()

        reads.clear()
        ended.emulateSavedInstanceStateRestore()
        waitForEditor()
        assertEquals(listOf(false), reads.toList())

        // Deleted meanwhile, the list is shown instead.
        waitForOpen()
        File(project).deleteRecursively()
        ended.emulateSavedInstanceStateRestore()
        waitForText("New project")
    }
}
