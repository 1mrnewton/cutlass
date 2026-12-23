package com.scytheralpha.cutlass_android

import android.os.SystemClock
import android.view.View
import android.view.accessibility.AccessibilityEvent
import androidx.compose.foundation.layout.Column
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.AccessibilityManager
import androidx.compose.ui.platform.LocalAccessibilityManager
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.concurrent.CopyOnWriteArrayList
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.SpeechStage
import uniffi.cutlass_ffi_bindings.VoiceStage
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * What a screen reader is told of the banners at the top: every notice and
 * every step of a long job, from the events Android itself delivers, and
 * how long a notice stays.
 */
@RunWith(AndroidJUnit4::class)
class SpokenTest {
    @get:Rule
    val compose = createComposeRule()

    private val automation = InstrumentationRegistry.getInstrumentation().uiAutomation
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private lateinit var project: String
    private lateinit var model: EditorModel

    /** What the live regions said, in order: what TalkBack reads out. */
    private val heard = CopyOnWriteArrayList<String>()

    @Before
    fun open() {
        Places.set(InstrumentationRegistry.getInstrumentation().targetContext)
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(30_000) { !model.isOpening }
        automation.setOnAccessibilityEventListener { event ->
            if (event.eventType != AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED) return@setOnAccessibilityEventListener
            // New words, not a banner that came or went around them.
            if (event.contentChangeTypes and AccessibilityEvent.CONTENT_CHANGE_TYPE_CONTENT_DESCRIPTION == 0) {
                return@setOnAccessibilityEventListener
            }
            val source = event.source ?: return@setOnAccessibilityEventListener
            if (source.liveRegion != View.ACCESSIBILITY_LIVE_REGION_NONE) {
                source.contentDescription?.let { heard.add(it.toString()) }
            }
        }
    }

    @After
    fun close() {
        automation.setOnAccessibilityEventListener(null)
        compose.runOnUiThread {
            aiJobs.remove(model)
            voiceJobs.remove(model)
            model.close()
        }
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    /** Show `banners` as when a screen reader is on: with none, Compose tells Android nothing. */
    private fun show(banners: @Composable () -> Unit) {
        compose.setContent(banners)
        checkNotNull(compose.onRoot().fetchSemanticsNode().root).forceAccessibilityForTesting(true)
        // From here the test runs the clock, in step with Android's own.
        compose.mainClock.autoAdvance = false
        live(500)
    }

    private fun say(text: String) = compose.runOnUiThread { model.say(text) }

    /** Let `millis` go by: a delay on the test's clock alone would take no time. */
    private fun live(millis: Long) {
        val end = SystemClock.uptimeMillis() + millis
        while (SystemClock.uptimeMillis() < end) {
            compose.mainClock.advanceTimeByFrame()
            Thread.sleep(16)
        }
    }

    private fun waitHeard(want: List<String>) {
        val end = SystemClock.uptimeMillis() + 10_000
        while (heard.size < want.size && SystemClock.uptimeMillis() < end) live(100)
        // And nothing more after them.
        live(500)
        assertEquals(want, heard.toList())
    }

    @Test
    fun a_notice_is_read_out_and_the_same_one_again() {
        show { NoticeBanner(model, Modifier) }
        say("split is not available there")
        waitHeard(listOf("split is not available there"))
        // Tapped again: the same words, in the same place, said again.
        say("split is not available there")
        waitHeard(listOf("split is not available there", "split is not available there"))
    }

    @Test
    fun the_steps_of_a_long_job_are_read_out_once_each_and_not_their_share() {
        show {
            Column {
                SpeechBanner(model)
                VoiceBanner(model, hidden = false)
                AIBanner(model)
            }
        }
        fun share(of: Int) = compose.runOnUiThread { aiJobs[model] = AIWork("Auto beats", "clip", "Listening", of / 100.0) }
        share(10)
        waitHeard(listOf("Auto beats: Listening"))
        for (of in 20..60 step 20) {
            share(of)
            live(250)
        }
        compose.runOnUiThread { aiJobs.remove(model) }
        compose.runOnUiThread { model.speech = EditorModel.SpeechWork(SpeechStage.LISTENING) }
        waitHeard(listOf("Auto beats: Listening", "Listening for speech"))
        compose.runOnUiThread { model.speech = null }
        for (line in 1..3) {
            compose.runOnUiThread { voiceJobs[model] = VoiceWork(VoiceStage.SPEAKING, line, 3, line / 3.0) }
            live(250)
        }
        waitHeard(listOf("Auto beats: Listening", "Listening for speech", "Making the speech"))
        // Reached by hand, the share is there to hear.
        compose.onNodeWithContentDescription("100%", useUnmergedTree = true).assertExists()
        compose.onNodeWithText("Stop").assertExists()
    }

    @Test
    fun a_long_notice_stays_longer_than_a_short_one() {
        compose.setContent { NoticeBanner(model, Modifier) }
        compose.mainClock.autoAdvance = false
        say("Marked 4 beats")
        compose.mainClock.advanceTimeBy(3_000)
        assertNull(model.notice)
        say("This file could not be read: it stops in the middle, as a copy that was cut short does")
        compose.mainClock.advanceTimeBy(5_000)
        assertNotNull("still there to read", model.notice)
        compose.mainClock.advanceTimeBy(2_000)
        assertNull(model.notice)
    }

    @Test
    fun a_notice_stays_as_long_as_the_phone_is_set_to_give() {
        var asked: Triple<Boolean, Boolean, Boolean>? = null
        val slow = object : AccessibilityManager {
            override fun calculateRecommendedTimeoutMillis(
                originalTimeoutMillis: Long,
                containsIcons: Boolean,
                containsText: Boolean,
                containsControls: Boolean,
            ): Long {
                asked = Triple(containsIcons, containsText, containsControls)
                return 30_000
            }
        }
        compose.setContent {
            CompositionLocalProvider(LocalAccessibilityManager provides slow) { NoticeBanner(model, Modifier) }
        }
        compose.mainClock.autoAdvance = false
        say("Marked 4 beats")
        compose.mainClock.advanceTimeBy(29_000)
        assertNotNull("the setting is followed", model.notice)
        assertEquals("only its text is to be read", Triple(false, true, false), asked)
        compose.mainClock.advanceTimeBy(2_000)
        assertNull(model.notice)
    }
}
