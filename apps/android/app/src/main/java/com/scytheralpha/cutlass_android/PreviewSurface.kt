package com.scytheralpha.cutlass_android

import android.content.Context
import android.view.Surface
import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView

/**
 * The live preview: a `SurfaceView` whose window Rust draws the composited
 * picture into on the GPU (Vulkan), with no copy back to the CPU. It tells
 * the model its size in pixels each time its surface changes, and that the
 * surface is going, so the model attaches and lets it go. The surface goes
 * when the view leaves the screen and when the app goes to the background;
 * it comes back, and is attached again, on return. While the project plays
 * the screen stays on, as in any video player.
 */
@Composable
fun PreviewSurface(model: EditorModel, modifier: Modifier = Modifier, full: Boolean = false) {
    AndroidView(
        factory = { context -> PreviewSurfaceView(context, model, full) },
        modifier = modifier,
        // Set on this view and not on the window's: the panels set theirs
        // there while a job runs, and a pause would turn it off under them.
        update = { view -> view.keepScreenOn = model.isPlaying },
    )
}

/** Touches go to the views around: the preview only shows. */
private class PreviewSurfaceView(
    context: Context,
    private val model: EditorModel,
    private val full: Boolean,
) : SurfaceView(context), SurfaceHolder.Callback {
    init {
        holder.addCallback(this)
        isClickable = false
        isFocusable = false
    }

    override fun surfaceCreated(holder: SurfaceHolder) {}

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
        model.previewLaidOut(holder.surface, width, height, full)
    }

    /** Rust lets go of the window before this returns, as Android asks. */
    override fun surfaceDestroyed(holder: SurfaceHolder) {
        model.previewGone(holder.surface, full)
    }
}

/**
 * The window behind a preview `Surface`, for Rust to draw into. The two
 * calls are JNI exports of the Rust library the bindings load
 * (`crates/platform-android/src/window.rs`).
 */
internal object PreviewWindow {
    init {
        // The bindings open the same library through JNA; this makes its
        // JNI exports known to the runtime as well.
        System.loadLibrary("cutlass_ffi_bindings")
    }

    /** The window behind `surface`, with one reference taken, as an address; 0 for none. `Editor.attachPreview` takes the reference over. */
    @JvmStatic external fun acquire(surface: Surface): Long

    /** Let go of an address from [acquire] that was never attached. */
    @JvmStatic external fun release(window: Long)
}
