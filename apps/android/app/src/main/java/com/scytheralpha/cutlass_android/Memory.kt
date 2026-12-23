package com.scytheralpha.cutlass_android

import android.content.ComponentCallbacks2
import android.content.res.Configuration
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState

/**
 * Run `give`, on the main thread, when the app has gone out of sight, and
 * when Android then asks for memory. It ends the largest apps in the
 * background first, and an app it ended starts cold.
 */
@Composable
internal fun OnMemoryAsked(give: () -> Unit) {
    val newest by rememberUpdatedState(give)
    DisposableEffect(Unit) {
        val listener = object : ComponentCallbacks2 {
            override fun onTrimMemory(level: Int) {
                // Lower levels come while the app is in front and uses what it holds.
                if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) newest()
            }

            override fun onConfigurationChanged(newConfig: Configuration) = Unit

            @Deprecated("Android calls onTrimMemory instead")
            override fun onLowMemory() = Unit
        }
        Places.app.registerComponentCallbacks(listener)
        onDispose { Places.app.unregisterComponentCallbacks(listener) }
    }
}
