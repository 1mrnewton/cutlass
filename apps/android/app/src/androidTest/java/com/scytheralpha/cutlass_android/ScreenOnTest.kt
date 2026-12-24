package com.scytheralpha.cutlass_android

import android.view.View
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithContentDescription
import androidx.compose.ui.test.onAllNodesWithText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.VoiceStage
import uniffi.cutlass_ffi_bindings.createProject

/**
 * The screen stays on for the whole of a Text to speech job, also when
 * its panel is closed while it runs and the banner at the top takes over:
 * the panel fades out for a moment after the banner is there, and its
 * leaving must not let the screen sleep under the banner.
 */
@RunWith(AndroidJUnit4::class)
class ScreenOnTest {
    @get:Rule
    val compose = createComposeRule()

    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var model: EditorModel

    @Before
    fun open() {
        Places.set(target)
        compose.runOnUiThread { model = EditorModel(createProject(Places.root), scope) }
        compose.waitUntil(30_000) { !model.isOpening }
        var added: String? = null
        compose.runOnUiThread { model.typeText(TypingTarget(null), "Hello world", "Inter[opsz,wght].ttf") { added = it } }
        compose.waitUntil(10_000) { added != null || model.notice != null }
        assertNotNull(model.notice?.text ?: "no title was added", added)
        compose.runOnUiThread { model.selectedClip = added }
        settle()
        assertNotNull("the title is selected", model.selection)
    }

    @After
    fun close() {
        compose.runOnUiThread {
            voiceJobs.remove(model)
            model.close()
        }
        scope.cancel()
    }

    private fun settle() {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(10_000) { done.get() }
        }
        compose.waitForIdle()
    }

    /** Open panels, by the Done button each has. */
    private fun panels(): Int = compose.onAllNodesWithContentDescription("Done").fetchSemanticsNodes().size

    private fun banners(): Int = compose.onAllNodesWithText("Stop").fetchSemanticsNodes().size

    @Test
    fun the_screen_stays_on_when_text_to_speech_is_closed_while_it_works() {
        var panel by mutableStateOf<Panel?>(Panel.TextToSpeech)
        lateinit var view: View
        compose.setContent {
            view = LocalView.current
            Box {
                Bottom(
                    model = model,
                    panel = panel,
                    setPanel = { panel = it },
                    openBar = ToolBar.ROOT,
                    setOpenBar = {},
                    clipBar = null,
                    setClipBar = {},
                    pick = {},
                )
                VoiceBanner(model, hidden = panel == Panel.TextToSpeech)
            }
        }
        compose.waitForIdle()
        assertEquals("the panel is open", 1, panels())
        assertFalse("nothing runs yet", view.keepScreenOn)

        // A job starts: the model loads, then speaks, for minutes.
        compose.runOnUiThread { voiceJobs[model] = VoiceWork(VoiceStage.LOADING, lines = 1) }
        compose.waitForIdle()
        assertTrue("the screen stays on while the panel shows the job", view.keepScreenOn)

        // The panel is closed while the job runs. Let its fade run to the end.
        compose.mainClock.autoAdvance = false
        compose.runOnUiThread { panel = null }
        compose.mainClock.advanceTimeByFrame()
        compose.mainClock.advanceTimeBy(60)
        assertTrue("the screen stays on while the panel fades out", view.keepScreenOn)
        compose.mainClock.advanceTimeBy(2_000)
        compose.mainClock.autoAdvance = true
        compose.waitForIdle()
        assertEquals("the panel has gone", 0, panels())
        assertTrue("the banner is up", banners() > 0)
        assertTrue("the screen went to sleep under the banner of a running job", view.keepScreenOn)

        // The job ends: the screen may sleep again.
        compose.runOnUiThread { voiceJobs.remove(model) }
        compose.waitForIdle()
        compose.waitUntil(10_000) { banners() == 0 }
        compose.waitForIdle()
        assertFalse("the screen may sleep again", view.keepScreenOn)
    }
}
