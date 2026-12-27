package com.scytheralpha.cutlass_android

import android.graphics.PixelFormat
import android.media.ImageReader
import android.os.Handler
import android.os.Looper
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
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject

/**
 * A preview that goes while its picture is drawn, with another in its place
 * before the drawing answers, as when the editor is made anew after a
 * picker: nothing is wrong, so nothing is said.
 */
@RunWith(AndroidJUnit4::class)
class PreviewSwapTest {
    private val target = InstrumentationRegistry.getInstrumentation().targetContext
    private val tests = InstrumentationRegistry.getInstrumentation().context
    private val main = Handler(Looper.getMainLooper())

    /** Somewhere to show pictures without a window; each one shown is let go at once. */
    private fun view(): ImageReader = ImageReader.newInstance(320, 180, PixelFormat.RGBA_8888, 3).apply {
        setOnImageAvailableListener({ it.acquireLatestImage()?.close() }, main)
    }

    @Test
    fun a_preview_replaced_while_it_is_drawn_on_says_nothing() = runBlocking {
        Places.set(target)
        val still = File(target.cacheDir, "swap-${System.nanoTime()}.png")
        tests.assets.open("pattern.png").use { input -> still.outputStream().use { input.copyTo(it) } }
        val project = createProject(Places.root)
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val views = listOf(view(), view())
        try {
            withContext(Dispatchers.Main) {
                val model = EditorModel(project, scope)
                withTimeout(60_000) { while (model.isOpening) delay(20) }
                model.importFile(still.path)
                model.settled()
                model.previewLaidOut(views[0].surface, 320, 180, full = false)
                repeat(6) { round ->
                    delay(500)
                    // One message of the main thread: a picture is asked for and
                    // its view goes. The next holds the thread while the drawing
                    // fails, so the other view is in place when it answers.
                    model.seek(100_000L * (round + 1))
                    model.previewGone(views[round % 2].surface, full = false)
                    main.post {
                        Thread.sleep(200)
                        model.previewLaidOut(views[(round + 1) % 2].surface, 320, 180, full = false)
                    }
                }
                delay(500)
                val said = model.notice?.text
                model.previewGone(views[0].surface, full = false)
                model.close()
                assertEquals(null, said)
            }
        } finally {
            scope.cancel()
            views.forEach { it.close() }
            still.delete()
            runCatching { deleteProject(Places.root, project) }
        }
    }
}
