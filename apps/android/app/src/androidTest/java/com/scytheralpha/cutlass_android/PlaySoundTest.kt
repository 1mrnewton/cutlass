package com.scytheralpha.cutlass_android

import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build
import android.os.ParcelFileDescriptor
import androidx.activity.ComponentActivity
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.lifecycle.Lifecycle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * Play takes the phone's sound from the app that has it, and pauses when
 * another takes it (music, a call, an alarm) or the headphones are pulled out.
 *
 * The other app is a second asker in this process: Android tells the two
 * apart by their listeners, not by their app.
 */
@RunWith(AndroidJUnit4::class)
class PlaySoundTest {
    // Android 15 gives the sound only to the app in front.
    @get:Rule
    val compose = createAndroidComposeRule<ComponentActivity>()

    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val target = instrumentation.targetContext
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val audio = target.getSystemService(AudioManager::class.java)
    private val told = CopyOnWriteArrayList<Int>()
    private val asked = mutableListOf<AudioFocusRequest>()
    private lateinit var project: String
    private lateinit var model: EditorModel

    @Before
    fun prepare() {
        Places.set(target)
        val scratch = File(target.cacheDir, "play-sound-${System.nanoTime()}").apply { mkdirs() }
        val still = File(scratch, "pattern.png")
        instrumentation.context.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        project = createProject(Places.root)
        compose.runOnUiThread { model = EditorModel(project, scope) }
        compose.waitUntil(60_000) { !model.isOpening }
        // Long enough that play cannot reach the end of the movie by itself.
        repeat(10) {
            compose.runOnUiThread { model.importFile(still.path) }
            settle()
        }
        scratch.deleteRecursively()
        assertTrue(model.durationUs > 20_000_000)
        compose.runOnUiThread { model.seek(0) }
    }

    @After
    fun close() {
        asked.forEach { audio.abandonAudioFocusRequest(it) }
        compose.runOnUiThread { model.close() }
        scope.cancel()
        runCatching { deleteProject(Places.root, project) }
    }

    private fun settle() {
        repeat(3) {
            val done = AtomicBoolean(false)
            compose.runOnUiThread { model.afterSent { done.set(true) } }
            compose.waitUntil(30_000) { done.get() }
        }
    }

    /** Another app takes the sound, for `gain`. */
    private fun anotherAppTakes(gain: Int) {
        val request = AudioFocusRequest.Builder(gain).setOnAudioFocusChangeListener { told += it }.build()
        asked += request
        assertEquals(AudioManager.AUDIOFOCUS_REQUEST_GRANTED, audio.requestAudioFocus(request))
    }

    private fun play() {
        val from = model.playheadUs
        compose.runOnUiThread { model.play() }
        compose.waitUntil(30_000) { model.playheadUs > from + 300_000 }
        assertTrue(model.isPlaying)
    }

    private fun soon(ready: () -> Boolean): Boolean {
        val until = System.currentTimeMillis() + 3_000
        while (!ready() && System.currentTimeMillis() < until) Thread.sleep(20)
        return ready()
    }

    /** What the shell answers to `command`. */
    private fun shell(command: String): String =
        ParcelFileDescriptor.AutoCloseInputStream(instrumentation.uiAutomation.executeShellCommand(command))
            .use { it.readBytes().decodeToString() }

    /** Whether Android's list of who has the sound names this app. */
    private fun holdsTheSound(): Boolean =
        shell("dumpsys audio").substringAfter("Audio Focus stack entries").substringBefore("\n\n")
            .contains("pack: ${target.packageName}")

    @Test
    fun play_takes_the_sound_and_pause_gives_it_back() {
        anotherAppTakes(AudioManager.AUDIOFOCUS_GAIN)
        play()
        assertTrue("the music goes on under the project", soon { AudioManager.AUDIOFOCUS_LOSS in told })
        assertTrue(holdsTheSound())
        compose.runOnUiThread { model.pause() }
        assertTrue("the sound is kept while nothing plays", soon { !holdsTheSound() })
        // Again, as the button does.
        play()
        assertTrue(holdsTheSound())
        compose.runOnUiThread { model.close() }
        assertTrue("the sound is kept once the editor has left", soon { !holdsTheSound() })
    }

    @Test
    fun play_pauses_when_another_app_takes_the_sound() {
        for (gain in listOf(AudioManager.AUDIOFOCUS_GAIN, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)) {
            play()
            anotherAppTakes(gain)
            assertTrue("play went on over another app's sound", soon { !model.isPlaying })
            audio.abandonAudioFocusRequest(asked.last())
            Thread.sleep(300)
            assertFalse("play came back by itself", model.isPlaying)
        }
    }

    @Test
    fun a_short_sound_over_play_does_not_pause_it() {
        play()
        // A message's ping, or a direction from the map: Android turns play down for it.
        anotherAppTakes(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
        Thread.sleep(500)
        assertTrue(model.isPlaying)
    }

    @Test
    fun play_refused_the_sound_says_so_and_stays_paused() {
        // As in a call. Android 15 also refuses an app that is not in front, which a test can be.
        assumeTrue(Build.VERSION.SDK_INT >= 35)
        compose.activityRule.scenario.moveToState(Lifecycle.State.CREATED)
        val refused = soon {
            instrumentation.runOnMainSync {
                model.pause()
                model.play()
            }
            !model.isPlaying
        }
        compose.activityRule.scenario.moveToState(Lifecycle.State.RESUMED)
        assertTrue("play began without the sound", refused)
        assertEquals(PlaySound.REFUSED, model.notice?.text)
        play()
    }

    @Test
    fun play_pauses_when_the_headphones_are_pulled_out() {
        // Only the system may say so: a test phone's root can stand in for it.
        assumeTrue("needs a phone with root", "uid=0" in shell("su 0 id"))
        play()
        shell("su 0 am broadcast -a ${AudioManager.ACTION_AUDIO_BECOMING_NOISY}")
        assertTrue("play went on out loud", soon { !model.isPlaying })
        // And it can be played again, on the speaker.
        play()
    }

    @Test
    fun a_voice_sample_pauses_the_music_and_gives_it_back() {
        anotherAppTakes(AudioManager.AUDIOFOCUS_GAIN)
        val size = 192_000
        val sample = File(target.cacheDir, "sample-${System.nanoTime()}.wav")
        val head = ByteBuffer.allocate(44 + size).order(ByteOrder.LITTLE_ENDIAN)
        head.put("RIFF".toByteArray()).putInt(36 + size).put("WAVE".toByteArray())
        head.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(2).putInt(48_000).putInt(192_000).putShort(4).putShort(16)
        head.put("data".toByteArray()).putInt(size)
        sample.writeBytes(head.array())
        compose.runOnUiThread { model.playSample(sample.path) }
        assertTrue("the music goes on under the sample", soon { AudioManager.AUDIOFOCUS_LOSS_TRANSIENT in told })
        assertTrue("the music stays off after the sample", soon { told.lastOrNull() == AudioManager.AUDIOFOCUS_GAIN })
        // One that cannot be played gives the sound back too.
        sample.writeText("not a sound")
        compose.runOnUiThread { model.playSample(sample.path) }
        assertTrue(soon { model.notice?.text == "The sample could not be played" && told.last() == AudioManager.AUDIOFOCUS_GAIN })
        sample.delete()
    }
}
