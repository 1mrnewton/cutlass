package com.scytheralpha.cutlass_android

import androidx.activity.ComponentActivity
import androidx.test.ext.junit.rules.ActivityScenarioRule
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/** Rust hears play and pause in the order they were tapped, so the last tap wins. */
@RunWith(AndroidJUnit4::class)
class PlayOrderTest {
    // Android 15 gives the sound only to the app in front.
    @get:Rule
    val screen = ActivityScenarioRule(ComponentActivity::class.java)

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context

    private suspend fun until(what: String, ready: () -> Boolean) {
        runCatching { withTimeout(30_000) { while (!ready()) delay(20) } }
        assertTrue(what, ready())
    }

    /** Run `body` on the main thread with a project long enough to go on playing. */
    private fun withProject(body: suspend (EditorModel) -> Unit) = runBlocking {
        Places.set(target)
        val still = File(File(target.cacheDir, "order-${System.nanoTime()}").apply { mkdirs() }, "pattern.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val project = createProject(Places.root)
        try {
            withContext(Dispatchers.Main) {
                val model = EditorModel(project, scope)
                until("the project opens") { !model.isOpening }
                repeat(8) { model.importFile(still.path) }
                model.settled()
                model.seek(0)
                body(model)
                model.close()
            }
        } finally {
            scope.cancel()
            still.parentFile?.deleteRecursively()
            runCatching { deleteProject(Places.root, project) }
        }
    }

    /** Whether Rust plays, asked after everything sent before. */
    private suspend fun EditorModel.rustPlays(): Boolean {
        var plays: Boolean? = null
        ask({ it.isPlaying() }) { plays = it.getOrThrow() }
        until("Rust answers") { plays != null }
        return plays == true
    }

    @Test
    fun a_pause_still_waiting_does_not_stop_the_play_after_it() = withProject { model ->
        model.play()
        until("it plays") { model.playheadUs > 200_000 }
        // Something slow ahead of the pause, such as a long edit.
        model.rust!!.post { Thread.sleep(400) }
        model.pause()
        delay(50)
        model.play()
        val from = model.playheadUs
        delay(1_500)
        assertTrue("the older pause stopped the newer play", model.isPlaying)
        assertTrue("the playhead stands still", model.playheadUs > from)
        model.pause()
        assertEquals(false, model.rustPlays())
    }

    @Test
    fun a_pause_right_after_play_leaves_nothing_playing() = withProject { model ->
        val left = (1..40).count {
            model.play()
            model.pause()
            // Time for a play that comes late.
            delay(40)
            model.rustPlays().also { plays -> if (plays) model.tell { it.pause() } }
        }
        assertEquals("times Rust went on playing with the screen paused", 0, left)
    }
}
