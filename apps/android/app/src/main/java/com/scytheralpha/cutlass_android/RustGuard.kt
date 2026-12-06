package com.scytheralpha.cutlass_android

import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Printer
import androidx.compose.runtime.withFrameNanos
import java.lang.reflect.InvocationTargetException
import java.lang.reflect.Proxy
import java.lang.reflect.UndeclaredThrowableException
import java.util.concurrent.atomic.AtomicInteger
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.EditorInterface

/**
 * A debug build's watch on the Rust editor: every call made on the main
 * thread is logged (tag `cutlass-main`) with how long it took and where it
 * came from, so a panel that still reads Rust straight from the interface
 * shows up in `adb logcat -s cutlass-main`. Every call should go through
 * the ordered queue ([RustQueue]) instead.
 *
 * The few calls that do not wait for the editor (the preview's surface
 * being told its size, attached or let go) are allowed on the main thread,
 * as on the iPhone; `releasePreview` waits, but Android asks that a
 * destroyed surface be let go before `surfaceDestroyed` returns.
 *
 * A release build talks to the editor directly.
 */
object RustGuard {
    private const val TAG = "cutlass-main"

    /** Calls the main thread may make: they post to the editor and return. */
    private val allowed = setOf("attachPreview", "resizePreview", "detachPreview", "releasePreview")

    /** Rust calls made on the main thread outside [allowed] since the app started. */
    val strays = AtomicInteger(0)

    /** The longest the main thread spent on one message since [panelOpened] last read it, in ms. */
    @Volatile private var longest = 0.0
    private var looperWatched = false

    /**
     * Time every message the main thread handles (a frame, a tap, an
     * answer from the queue) and log any over a frame's worth, so a wait
     * shows even when it is not a Rust call.
     */
    private fun watchLooper() {
        if (looperWatched) return
        looperWatched = true
        Looper.getMainLooper().setMessageLogging(
            Printer { line ->
                if (line.startsWith(">>>>> Dispatching")) {
                    began = SystemClock.elapsedRealtimeNanos()
                } else if (line.startsWith("<<<<< Finished") && began != 0L) {
                    val ms = (SystemClock.elapsedRealtimeNanos() - began) / 1e6
                    began = 0L
                    if (ms > longest) longest = ms
                    if (ms > 32) Log.d(TAG, "main thread busy %.1f ms".format(ms))
                }
            },
        )
        watchStalls()
    }

    /** When the current main-thread message began, or 0 between messages. */
    @Volatile private var began = 0L

    /**
     * Look at the main thread every 25 ms and, once a message has run past
     * [STALL_MS], log where it is, once per message: a long wait that is
     * not a Rust call (a heavy composition, a file read) names itself.
     */
    private fun watchStalls() {
        val main = Looper.getMainLooper().thread
        Thread({
            var reported = 0L
            while (true) {
                Thread.sleep(25)
                val start = began
                if (start == 0L || start == reported) continue
                if ((SystemClock.elapsedRealtimeNanos() - start) / 1e6 < STALL_MS) continue
                reported = start
                val stall = Throwable("main thread past $STALL_MS ms, at")
                stall.stackTrace = main.stackTrace
                Log.d(TAG, "main thread stall", stall)
            }
        }, "cutlass-stall-watch").apply { isDaemon = true }.start()
    }

    private const val STALL_MS = 150

    /**
     * Log how a panel opened: the time from its first composition to the
     * second frame after (it drawn and shown), the longest main-thread
     * message meanwhile, and the Rust calls made on the main thread.
     */
    suspend fun panelOpened(name: String) {
        if (!BuildConfig.DEBUG) return
        val began = SystemClock.elapsedRealtimeNanos()
        val calls = strays.get()
        longest = 0.0
        withFrameNanos { }
        withFrameNanos { }
        val ms = (SystemClock.elapsedRealtimeNanos() - began) / 1e6
        Log.i(
            TAG,
            "panel $name open in %.1f ms, longest main-thread message %.1f ms, main-thread Rust calls %d"
                .format(ms, longest, strays.get() - calls),
        )
    }

    /** The editor as the app should use it: watched in a debug build. */
    fun watch(editor: Editor): EditorInterface {
        if (!BuildConfig.DEBUG) return editor
        watchLooper()
        Log.i(TAG, "watching Rust calls on the main thread")
        return Proxy.newProxyInstance(
            EditorInterface::class.java.classLoader,
            arrayOf(EditorInterface::class.java),
        ) { _, method, args ->
            val main = Looper.myLooper() == Looper.getMainLooper()
            val began = if (main) SystemClock.elapsedRealtimeNanos() else 0L
            try {
                method.invoke(editor, *(args ?: emptyArray()))
            } catch (error: InvocationTargetException) {
                throw error.targetException
            } finally {
                if (main) {
                    // Kotlin adds a suffix to names taking unsigned numbers.
                    val name = method.name.substringBefore('-')
                    val ms = (SystemClock.elapsedRealtimeNanos() - began) / 1e6
                    if (name in allowed) {
                        Log.d(TAG, "allowed $name on the main thread, %.2f ms".format(ms))
                    } else {
                        val count = strays.incrementAndGet()
                        Log.w(TAG, "Rust call #$count on the main thread: $name, %.2f ms".format(ms), Throwable("called from"))
                    }
                }
            }
        } as EditorInterface
    }

    /** Log a picture asked of the preview (tag `cutlass-preview`): when, how long, and what came of it. */
    fun drew(timeUs: Long, ms: Double, presented: Result<*>?) {
        if (!BuildConfig.DEBUG) return
        val what = presented?.fold({ "shown $it" }, { "failed: ${it.rustError.message}" }) ?: "not on a view"
        Log.d("cutlass-preview", "picture at $timeUs us in %.1f ms, $what".format(ms))
    }

    /**
     * A main-thread wait that is not a Rust call: logged the same way, so
     * the log shows every time the interface stood still for the editor.
     */
    fun waited(what: String, ms: Double) {
        if (!BuildConfig.DEBUG) return
        if (Looper.myLooper() != Looper.getMainLooper()) return
        strays.incrementAndGet()
        Log.w(TAG, "main thread waited for $what, %.2f ms".format(ms), Throwable("called from"))
    }
}

/**
 * The error Rust gave. A watched editor's checked errors reach the caller
 * wrapped, as its interface declares none; this takes them out again.
 */
val Throwable.rustError: Throwable
    get() = if (this is UndeclaredThrowableException) (undeclaredThrowable ?: this) else this
