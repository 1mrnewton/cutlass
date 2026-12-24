package com.scytheralpha.cutlass_android

import android.app.Activity
import android.content.Intent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.runner.lifecycle.ActivityLifecycleMonitorRegistry
import androidx.test.runner.lifecycle.Stage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * The app has one window, and a project is open in one editor. Started by
 * an intent unlike the one that began its task (a store's Open button, then
 * the app's icon), the app used to put a second window over the first; the
 * project opened in both, and the older editor then saved its copy over the
 * newer one's edits.
 */
@RunWith(AndroidJUnit4::class)
class OneWindowTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private var project: String? = null

    /** The app's windows not yet destroyed. */
    private fun windows(): List<Activity> {
        var found = emptyList<Activity>()
        instrumentation.runOnMainSync {
            val registry = ActivityLifecycleMonitorRegistry.getInstance()
            found = Stage.values().filter { it != Stage.DESTROYED }
                .flatMap { registry.getActivitiesInStage(it) }
                .filterIsInstance<MainActivity>()
        }
        return found
    }

    private fun waitFor(what: String, seconds: Int = 30, met: () -> Boolean) {
        val until = System.nanoTime() + seconds * 1_000_000_000L
        while (!met()) {
            assertTrue(what, System.nanoTime() < until)
            Thread.sleep(100)
        }
    }

    @After
    fun close() {
        windows().forEach { window -> instrumentation.runOnMainSync { window.finish() } }
        waitFor("the windows close") { windows().isEmpty() }
        project?.let { runCatching { deleteProject(Places.root, it) } }
    }

    @Test
    fun the_apps_icon_returns_to_the_window_another_intent_opened() {
        // As a store's Open button or another app starts it: not the icon's intent.
        val other = Intent().setClassName(context, MainActivity::class.java.name)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        context.startActivity(other)
        waitFor("the app opens") { windows().size == 1 }
        val first = windows().single()

        // The icon, as the launcher sends it.
        val icon = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
            .setClassName(context, MainActivity::class.java.name)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED)
        context.startActivity(icon)
        // A second window, when one is made, is up well within this.
        Thread.sleep(3_000)
        instrumentation.waitForIdleSync()
        assertEquals(listOf(first), windows())
    }

    @Test
    fun a_project_open_in_one_editor_is_refused_to_a_second() {
        Places.set(context)
        val path = createProject(Places.root).also { project = it }
        val scopes = List(2) { CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate) }
        lateinit var first: EditorModel
        lateinit var second: EditorModel
        instrumentation.runOnMainSync { first = EditorModel(path, scopes[0]) }
        waitFor("the project opens") { !first.isOpening }
        instrumentation.runOnMainSync { second = EditorModel(path, scopes[1]) }
        waitFor("the second editor answers") { !second.isOpening }
        assertEquals(EditorModel.ALREADY_OPEN, second.notice?.text)
        // The refused editor leaves; the first still has the project, and edits it.
        instrumentation.runOnMainSync { second.close() }
        var added: String? = null
        instrumentation.runOnMainSync { first.edit(then = { added = it }) { it.addText("still mine", "", 0L) } }
        waitFor("the first editor's edit lands") { added != null }

        // Once the first has left, the project opens again.
        instrumentation.runOnMainSync { first.close() }
        lateinit var third: EditorModel
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
        instrumentation.runOnMainSync { third = EditorModel(path, scope) }
        waitFor("the project opens again") { !third.isOpening }
        assertEquals(1, third.lanes.sumOf { it.clips.size })
        instrumentation.runOnMainSync { third.close() }
        (scopes + scope).forEach { it.cancel() }
    }
}
