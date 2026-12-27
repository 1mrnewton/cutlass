package com.scytheralpha.cutlass_android

import android.view.View
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.platform.LocalView
import java.util.WeakHashMap

/**
 * Who is holding a switch on, counted: it goes on with the first hold and
 * off with the last release. A plain true and false is wrong as soon as
 * two holders overlap, and they do: a panel that slides away is let go a
 * moment after the banner that takes over from it has set itself up, and
 * its "off" then undid the banner's "on" for the rest of the job.
 * Used from one thread, the main one.
 */
class Holds<K : Any>(private val set: (K, Boolean) -> Unit) {
    private val counts = WeakHashMap<K, Int>()

    fun hold(key: K) {
        val held = counts[key] ?: 0
        counts[key] = held + 1
        if (held == 0) set(key, true)
    }

    fun release(key: K) {
        val held = counts[key] ?: return
        if (held > 1) {
            counts[key] = held - 1
        } else {
            counts.remove(key)
            set(key, false)
        }
    }
}

/** Each window's holds on its screen: the screen stays on while any is left. */
private val screenHolds = Holds<View> { view, on -> view.keepScreenOn = on }

/**
 * Keep the screen on while this is shown and `on` is true: for a job that
 * runs for minutes without a touch. Any number of these can be on screen
 * at once, and the screen may sleep again only when the last has gone.
 */
@Composable
fun KeepScreenOn(on: Boolean = true) {
    val view = LocalView.current
    DisposableEffect(view, on) {
        if (on) screenHolds.hold(view)
        onDispose { if (on) screenHolds.release(view) }
    }
}
