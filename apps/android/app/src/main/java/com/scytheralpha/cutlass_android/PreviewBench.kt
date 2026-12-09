package com.scytheralpha.cutlass_android

import android.content.Intent
import android.util.Log
import kotlin.concurrent.thread
import kotlin.system.exitProcess
import uniffi.cutlass_ffi_bindings.benchLivePreviews

/**
 * Drawing picker tiles live on the GPU, timed on the phone without a hand
 * on it, for bench builds only, as the iPhone's `PreviewBench.swift`.
 *
 * Launched with the extra `cutlassPreviewBench` (any value), the app draws
 * every bundled effect's tile cold and warm and plays grids of 1 to 20
 * tiles at the preview rate through Rust, logs each `PREVIEWBENCH` line to
 * the `cutlass-previewbench` tag, then quits.
 */
object PreviewBench {
    private const val TAG = "cutlass-previewbench"

    fun run(intent: Intent?) {
        if (!BuildConfig.BENCH || intent?.hasExtra("cutlassPreviewBench") != true) return
        thread(name = "preview bench") {
            for (line in benchLivePreviews().lines()) {
                if (line.isNotBlank()) Log.i(TAG, line)
            }
            Log.i(TAG, "PREVIEWBENCH done")
            exitProcess(0)
        }
    }
}
