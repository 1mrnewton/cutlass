package com.scytheralpha.cutlass_android

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Handler
import android.os.Looper

/**
 * The phone's sound, held while Cutlass plays.
 *
 * Android leaves it to the apps to take turns: one that plays without asking
 * is mixed with the music already on, and is never told of a call. [take]
 * asks, for as long as `gain` says, and `lost` hears when play must stop:
 * another app took the sound, or the headphones were pulled out and it would
 * go on out loud. A short ping does not stop it; Android turns play down by
 * itself. Called on the main thread, where `lost` is heard too.
 */
internal class PlaySound(context: Context, gain: Int, private val lost: () -> Unit) {
    private val context = context.applicationContext
    private val audio = context.getSystemService(AudioManager::class.java)
    private var held = false

    private val request = AudioFocusRequest.Builder(gain)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE)
                .build(),
        )
        .setOnAudioFocusChangeListener({ change ->
            val gone = change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT
            if (gone && held) lost()
        }, Handler(Looper.getMainLooper()))
        .build()

    private val unplugged = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            if (held && intent.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) lost()
        }
    }

    /** Take the sound. False when Android refuses it, as during a call: do not play then. */
    fun take(): Boolean {
        if (held) return true
        if (audio.requestAudioFocus(request) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) return false
        held = true
        // Only the system can send this one.
        context.registerReceiver(unplugged, IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY))
        return true
    }

    /** Give the sound back; nothing when it is not held. */
    fun giveBack() {
        if (!held) return
        held = false
        context.unregisterReceiver(unplugged)
        audio.abandonAudioFocusRequest(request)
    }

    companion object {
        /** What the person is told when [take] is refused. */
        const val REFUSED = "Another app is using the sound. Try again when it is done."
    }
}
