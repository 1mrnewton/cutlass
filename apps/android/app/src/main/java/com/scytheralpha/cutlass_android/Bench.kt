package com.scytheralpha.cutlass_android

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.os.SystemClock
import android.util.Log
import android.view.Choreographer
import android.view.FrameMetrics
import android.view.InputDevice
import android.view.MotionEvent
import android.view.View
import android.view.Window
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.layout.LayoutCoordinates
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onPlaced
import java.io.File
import java.io.RandomAccessFile
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resume
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.random.Random
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.Stage
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.renameProject
import uniffi.cutlass_ffi_bindings.timingWritten

/**
 * Repeatable speed tests of the editor, for bench and debug builds only,
 * as the iPhone's Debug bench (`Bench.swift`).
 *
 * Launched with the extra `cutlassBench <project name>`, the app opens that
 * project and runs each scenario (play with and without churn, scrub,
 * seek, hold-to-move on the main row, an overlay moved along and between
 * rows, a pinch and drag on the stage, trims of both edges, a compound
 * clip opened and left, panels opened and closed, pinch zoom on the strip)
 * `cutlassBenchRuns` times (3), driving the real gestures with touches
 * sent into the window, so every run is the same. Each prints, on the
 * `cutlass-bench` log tag, every gap between two screen beats the main
 * thread saw, the interface frames drawn, how late the main thread
 * answered (with its stack when over 30 ms), how long each edit took from
 * the finger's lift until the project was read again, and Rust's own stage
 * timings (`crates/ffi/src/timing.rs`) from the Cutlass log for the same
 * span, with the read-backs counted. Then the app quits.
 *
 * `cutlassBenchMake true` first makes the project when it is missing: nine
 * main clips, about 13 seconds, cut from the videos pushed to the app's
 * external `bench` folder, and one overlay. `cutlassBenchOnly a,b` runs only
 * those scenarios.
 */
object Bench {
    private const val TAG = "cutlass-bench"

    /** The project to open at launch; null when no bench was asked for. */
    var project: String? = null
        private set
    val on: Boolean get() = project != null
    private var make = false
    private var runs = 3
    private var only: Set<String>? = null
    private var media: File? = null
    private var made = false

    /** Where gestures land: the strip, each clip, each grip and the stage, by key. */
    internal val spots = HashMap<String, LayoutCoordinates>()

    fun read(context: Context, intent: Intent?) {
        if (!BuildConfig.BENCH || intent == null) return
        project = intent.getStringExtra("cutlassBench") ?: return
        make = intent.getBooleanExtra("cutlassBenchMake", false)
        runs = intent.getIntExtra("cutlassBenchRuns", 3).coerceAtLeast(1)
        only = intent.getStringExtra("cutlassBenchOnly")?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }?.toSet()
        media = context.getExternalFilesDir("bench")
        say("asked: project=$project make=$make runs=$runs only=$only media=$media")
    }

    /** The path of the project to open at launch, made first when asked; null for none. */
    fun openPath(): String? {
        val name = project ?: return null
        listProjects(Places.root).firstOrNull { it.name == name }?.let { return it.path }
        if (!make) {
            say("no project named $name")
            return null
        }
        return runCatching {
            val path = createProject(Places.root)
            renameProject(Places.root, path, name)
            made = true
            path
        }.onFailure { say("could not make $name: $it") }.getOrNull()
    }

    private fun say(line: String) {
        Log.i(TAG, line)
    }

    private fun ms(nanos: Long) = nanos / 1e6

    private fun f1(value: Double) = String.format(Locale.ROOT, "%.1f", value)

    // The run

    private class Run(
        val model: EditorModel,
        val view: View,
        val window: Window,
        val setPanel: (Panel?) -> Unit,
    ) {
        val touch = Touch(view)
        val density = view.resources.displayMetrics.density
        fun dp(value: Float) = value * density
    }

    private class Scenario(val name: String, val body: suspend (Run, Probe) -> Unit)

    private val scenarios = listOf(
        Scenario("play", ::play),
        Scenario("play-quiet", ::playQuiet),
        Scenario("scrub", ::scrub),
        Scenario("seek", ::seekJumps),
        Scenario("reorder", ::reorder),
        Scenario("overlay-move", ::overlayMove),
        Scenario("stage", ::stageTransform),
        Scenario("trim", ::trim),
        Scenario("compound", ::compound),
        Scenario("panels", ::panels),
        Scenario("zoom", ::zoom),
    )

    /** Run the bench in the open editor; called once from the editor screen. */
    suspend fun run(model: EditorModel, view: View, setPanel: (Panel?) -> Unit) {
        val window = view.context.activity()?.window ?: return say("no window")
        while (model.isOpening || model.edits == 0) delay(50)
        delay(1500)
        if (made && !model.hasClips) {
            val started = SystemClock.elapsedRealtime()
            setup(model)
            say("made the project in ${SystemClock.elapsedRealtime() - started} ms")
            delay(3000)
        }
        val main = model.lanes.firstOrNull { it.main }?.clips.orEmpty()
        say(
            "project ${model.lanes.size} rows, ${main.size} main clips, " +
                "${f1(model.durationUs / 1e6)} s, overlay ${overlay(model) != null}",
        )
        val context = Run(model, view, window, setPanel)
        val chosen = scenarios.filter { only?.contains(it.name) ?: true }
        // Warm up: one play and scrub, not reported, so the first run is not
        // the one that pays for the JIT and the caches.
        model.seek(0)
        model.play()
        delay(3000)
        model.pause()
        delay(500)
        flush(model)
        for (run in 1..runs) {
            for (scenario in chosen) {
                // Another app over this one (the phone is shared) makes the numbers mean nothing: wait for the front.
                if (!view.hasWindowFocus()) {
                    say("WARNING not in front; waiting")
                    while (!view.hasWindowFocus()) delay(500)
                    say("in front again")
                }
                restore(model, setPanel)
                delay(1500)
                flush(model)
                val from = logLength()
                val probe = Probe(window)
                say("start ${scenario.name} run $run")
                runCatching {
                    // A scenario that cannot finish (the app sent to the back, a gesture never taken) gives up.
                    withTimeoutOrNull(120_000) { scenario.body(context, probe) } ?: say("${scenario.name} timed out")
                }.onFailure { say("${scenario.name} failed: $it") }
                if (current?.held == true) current?.cancel()
                probe.pause()
                // What the scenario left on the queue lands in its own window.
                delay(5500)
                flush(model)
                probe.stop()
                if (!view.hasWindowFocus()) say("WARNING ${scenario.name} run $run ended with another window in front")
                probe.report(scenario.name, run)
                rust(scenario.name, run, from)
            }
        }
        say("DONE")
        delay(500)
        Process.killProcess(Process.myPid())
    }

    /** Nothing selected or picked, no panel, the playhead at the start, playing stopped. */
    private suspend fun restore(model: EditorModel, setPanel: (Panel?) -> Unit) {
        model.pause()
        setPanel(null)
        model.picked = null
        model.selectedClip = null
        if (model.compoundDepth > 0) {
            model.leaveCompound()
            delay(800)
            model.selectedClip = null
        }
        model.seek(0)
    }

    // Scenarios

    /** Twenty seconds of play, selecting the next clip every 250 ms and reading the project again every 500 ms. */
    private suspend fun play(context: Run, probe: Probe) = playFor(context, probe, churn = true)

    private suspend fun playQuiet(context: Run, probe: Probe) = playFor(context, probe, churn = false)

    private suspend fun playFor(context: Run, probe: Probe, churn: Boolean) {
        val model = context.model
        val clips = model.lanes.flatMap { it.clips }.map { it.id }
        model.seek(0)
        delay(1000)
        probe.resume()
        model.play()
        val started = SystemClock.elapsedRealtime()
        var turn = 0
        while (SystemClock.elapsedRealtime() - started < 20_000) {
            delay(250)
            turn += 1
            // A project shorter than twenty seconds plays again from the start.
            if (!model.isPlaying) {
                model.seek(0)
                model.play()
            }
            if (!churn) continue
            if (clips.isNotEmpty()) model.selectedClip = clips[turn % clips.size]
            if (turn % 2 == 0) model.reload()
        }
        model.pause()
        probe.pause()
    }

    /** A finger drags the strip back and forth on the main row for 7.5 seconds. */
    private suspend fun scrub(context: Run, probe: Probe) {
        val model = context.model
        model.seek(model.durationUs / 2)
        delay(800)
        val strip = spot("strip") ?: return say("scrub: no strip")
        val row = mainRow(model) ?: return say("scrub: no main row")
        val y = row.center.y
        val x = strip.center.x
        val reach = strip.width * 0.35f
        probe.resume()
        context.touch.down(listOf(Offset(x, y)))
        glide(7_500) { progress ->
            // Three and three quarter swings: the finger stops at the end.
            val t = progress * 7.5f
            listOf(Offset(x + reach * sin(2 * PI * t / 2).toFloat(), y))
        }.let { context.touch.up(it) }
        delay(1000)
        probe.pause()
    }

    /** The playhead jumps to a new place every 120 ms for 8 seconds, as taps on the ruler would. */
    private suspend fun seekJumps(context: Run, probe: Probe) {
        val model = context.model
        val random = Random(7)
        probe.resume()
        val started = SystemClock.elapsedRealtime()
        while (SystemClock.elapsedRealtime() - started < 8_000) {
            model.seek((random.nextDouble() * model.durationUs).toLong())
            delay(120)
        }
        delay(500)
        probe.pause()
    }

    /** Hold a main clip, carry it three places right, let go; then one six places left. Each is undone after. */
    private suspend fun reorder(context: Run, probe: Probe) {
        val model = context.model
        val step = context.dp(52f + 6f)
        for ((place, places) in listOf(1 to 3, 7 to -5)) {
            val clip = model.lanes.firstOrNull { it.main }?.clips?.getOrNull(place) ?: return say("reorder: no clip $place")
            model.seek(clip.startUs + clip.durationUs / 2)
            delay(800)
            val rect = spot("clip:${clip.id}") ?: return say("reorder: clip not placed")
            val from = Offset(rect.center.x, rect.center.y)
            val before = lanes(model)
            probe.resume()
            context.touch.down(listOf(from))
            delay(450)
            val last = glide(1_000) { listOf(from + Offset(places * step * it, 0f)) }
            delay(200)
            gesture(context, probe, "reorder", last)
            undoIfChanged(model, before)
        }
    }

    /** Hold the overlay, carry it along its row, let go; then carry it down a row, let go. Each is undone after. */
    private suspend fun overlayMove(context: Run, probe: Probe) {
        val model = context.model
        for (down in listOf(false, true)) {
            val clip = overlay(model) ?: return say("overlay-move: no overlay")
            model.seek(clip.startUs + clip.durationUs / 2)
            delay(800)
            val rect = spot("clip:${clip.id}") ?: return say("overlay-move: clip not placed")
            val from = Offset(rect.center.x, rect.center.y)
            val before = lanes(model)
            probe.resume()
            context.touch.down(listOf(from))
            delay(450)
            var last = glide(800) { listOf(from + Offset(context.dp(90f) * it, 0f)) }
            if (down) {
                val at = last.first()
                last = glide(600) { listOf(at + Offset(0f, context.dp(56f) * it)) }
            }
            delay(150)
            gesture(context, probe, "overlay", last)
            undoIfChanged(model, before)
        }
    }

    /** Pinch the selected overlay bigger while dragging it, let go; then drag it with one finger. Each is undone after. */
    private suspend fun stageTransform(context: Run, probe: Probe) {
        val model = context.model
        for (pinch in listOf(true, false)) {
            val clip = overlay(model) ?: return say("stage: no overlay")
            model.seek(clip.startUs + clip.durationUs / 2)
            delay(500)
            model.selectedClip = clip.id
            val box = waitFor(2000) { model.stage } ?: return say("stage: no box")
            delay(400)
            val center = stageCenter(model, box) ?: return say("stage: not placed")
            val before = lanes(model) to model.stage
            probe.resume()
            val last = if (pinch) {
                val apart = context.dp(30f)
                context.touch.down(listOf(center - Offset(apart, 0f), center + Offset(apart, 0f)))
                glide(1_200) {
                    val spread = apart + context.dp(50f) * it
                    val shift = Offset(context.dp(40f) * it, context.dp(20f) * it)
                    listOf(center - Offset(spread, 0f) + shift, center + Offset(spread, 0f) + shift)
                }
            } else {
                context.touch.down(listOf(center))
                glide(1_200) { listOf(center + Offset(context.dp(-60f) * it, context.dp(30f) * it)) }
            }
            delay(100)
            gesture(context, probe, "stage", last)
            delay(300)
            if (lanes(model) to model.stage != before) undo(model)
        }
    }

    /** Drag the selected main clip's end grip in and part way back, let go; then the start grip. Each is undone after. */
    private suspend fun trim(context: Run, probe: Probe) {
        val model = context.model
        for (start in listOf(false, true)) {
            val clip = model.lanes.firstOrNull { it.main }?.clips?.getOrNull(4) ?: return say("trim: no clip")
            model.seek(clip.startUs + clip.durationUs / 2)
            delay(500)
            model.selectedClip = clip.id
            delay(800)
            val grip = spot("grip:${clip.id}:$start") ?: return say("trim: no grip")
            val from = Offset(grip.center.x, grip.center.y)
            val inward = if (start) 1f else -1f
            val before = lanes(model)
            probe.resume()
            context.touch.down(listOf(from))
            var last = glide(800) { listOf(from + Offset(inward * context.dp(60f) * it, 0f)) }
            val at = last.first()
            last = glide(500) { listOf(at - Offset(inward * context.dp(30f) * it, 0f)) }
            delay(100)
            gesture(context, probe, "trim", last)
            undoIfChanged(model, before)
        }
    }

    /** Put main clips 3 and 4 together (not timed), then Edit inside and Back, timed; the compound is undone after. */
    private suspend fun compound(context: Run, probe: Probe) {
        val model = context.model
        val main = model.lanes.firstOrNull { it.main }?.clips ?: return
        if (main.size < 5) return say("compound: too few clips")
        val before = lanes(model)
        model.picked = listOf(main[3].id, main[4].id)
        var edits = model.edits
        model.compoundPicked()
        if (awaitEdit(model, edits, 5000) == null) return say("compound: not made")
        delay(800)
        probe.resume()
        edits = model.edits
        val opened = SystemClock.elapsedRealtimeNanos()
        model.openCompound()
        awaitEdit(model, edits, 5000)?.let { probe.readBacks += "open" to ms(SystemClock.elapsedRealtimeNanos() - opened) }
        delay(1200)
        edits = model.edits
        val left = SystemClock.elapsedRealtimeNanos()
        model.leaveCompound()
        awaitEdit(model, edits, 5000)?.let { probe.readBacks += "back" to ms(SystemClock.elapsedRealtimeNanos() - left) }
        delay(1200)
        probe.pause()
        model.selectedClip = null
        undoIfChanged(model, before)
    }

    /** With clip 2 selected, open each of eight panels for 700 ms and close it. */
    private suspend fun panels(context: Run, probe: Probe) {
        val model = context.model
        val clip = model.lanes.firstOrNull { it.main }?.clips?.getOrNull(2) ?: return
        model.seek(clip.startUs + clip.durationUs / 2)
        model.selectedClip = clip.id
        delay(1000)
        probe.resume()
        for (panel in listOf(Panel.Basic, Panel.Speed, Panel.Volume, Panel.Opacity, Panel.Animations, Panel.Adjust, Panel.Crop, Panel.Filters)) {
            context.setPanel(panel)
            delay(700)
            context.setPanel(null)
            delay(400)
        }
        probe.pause()
    }

    /** Two fingers on the strip spread apart and back together, twice; the zoom is put back after. */
    private suspend fun zoom(context: Run, probe: Probe) {
        val model = context.model
        model.seek(model.durationUs / 2)
        delay(800)
        val strip = spot("strip") ?: return say("zoom: no strip")
        val row = mainRow(model) ?: return say("zoom: no main row")
        val zoomed = model.pixelSize
        probe.resume()
        // First on the ruler, then on the clips of the main row: a pinch must zoom on either.
        for (y in listOf(strip.top + context.dp(13f), row.center.y)) {
            val center = Offset(strip.center.x, y)
            val before = model.pixelSize
            var peak = before
            val apart = context.dp(50f)
            context.touch.down(listOf(center - Offset(apart, 0f), center + Offset(apart, 0f)))
            glide(1_000) {
                peak = maxOf(peak, model.pixelSize)
                val spread = apart + context.dp(100f) * it
                listOf(center - Offset(spread, 0f), center + Offset(spread, 0f))
            }
            peak = maxOf(peak, model.pixelSize)
            val last = glide(1_000) {
                val spread = apart + context.dp(100f) - context.dp(130f) * it
                listOf(center - Offset(spread, 0f), center + Offset(spread, 0f))
            }
            context.touch.up(last)
            delay(300)
            say("zoom at y=${y.roundToInt()}: ${before * 1e6} dp a second, spread to ${peak * 1e6}, back to ${model.pixelSize * 1e6}" + if (peak == before) " (WARNING the pinch did not zoom)" else "")
        }
        delay(500)
        probe.pause()
        model.zoom(zoomed, 1.0, (strip.width / context.density).toDouble())
    }

    // Making the project

    /**
     * Nine main clips of 1.45 s, three from each bench video, and one
     * overlay of 3 s at 2 s. Without the videos, nothing is made.
     */
    private suspend fun setup(model: EditorModel) {
        val dir = media ?: return
        val files = listOf("pivot.mp4", "cutlass-reel.mp4", "cutlass-every-clip.mp4").map { File(dir, it) }.filter { it.isFile }
        if (files.isEmpty()) return say("no videos in $dir")
        val made = ask(model) { editor ->
            for (file in files) {
                var clip = editor.append(editor.import(file.path))
                val start = mainClips(editor).first { it.id == clip }.startUs
                for (piece in 1..3) clip = editor.split(clip, start + piece * 1_450_000L)
                editor.remove(clip)
            }
            val overlay = editor.addOverlay(editor.import(files.first().path), 2_000_000)
            editor.trim(overlay, false, 5_000_000, 0, 0)
            editor.save()
            mainClips(editor).size
        }
        say("setup: ${made.getOrNull()} main clips ${made.exceptionOrNull() ?: ""}")
        model.reload()
        delay(500)
    }

    private fun mainClips(editor: EditorInterface) = editor.snapshot().lanes.first { it.main }.clips

    // Helpers

    /** The first clip on a row other than main that holds pictures. */
    private fun overlay(model: EditorModel) =
        model.lanes.filter { !it.main && it.kind == uniffi.cutlass_ffi_bindings.LaneKind.VIDEO }
            .flatMap { it.clips }.firstOrNull()

    private fun lanes(model: EditorModel): List<Lane> = model.lanes

    /** The main clip under the playhead, on screen. */
    private fun mainRow(model: EditorModel): Rect? {
        val clips = model.lanes.firstOrNull { it.main }?.clips ?: return null
        val under = clips.firstOrNull { it.covers(model.playheadUs) }
        under?.let { clip -> spot("clip:${clip.id}")?.let { return it } }
        // Only the row's height is needed: any main clip on screen gives it.
        return clips.firstNotNullOfOrNull { spot("clip:${it.id}") }
            ?: say("main row: none of ${clips.size} clips placed (${spots.keys.count { it.startsWith("clip:") }} spots)").let { null }
    }

    private fun spot(key: String): Rect? = spots[key]?.takeIf { it.isAttached }?.boundsInWindow()?.takeIf { it.width > 0 }

    /** The stage box's centre in the window. The stage overlay is the canvas, so canvas pixels scale straight into it. */
    private fun stageCenter(model: EditorModel, stage: Stage): Offset? {
        val rect = spot("stage") ?: return null
        val canvas = model.canvasSize ?: return null
        val scale = rect.width / canvas.first.toFloat()
        return Offset(rect.left + stage.centerX.toFloat() * scale, rect.top + stage.centerY.toFloat() * scale)
    }

    /** Move the fingers on every screen beat for `millis`, placed by `at` from 0 to 1; returns where they ended. */
    private suspend fun glide(millis: Long, at: (Float) -> List<Offset>): List<Offset> {
        val touch = current ?: return emptyList()
        val started = SystemClock.uptimeMillis()
        var last: List<Offset>
        while (true) {
            withTimeoutOrNull(100) { withFrameNanos { } }
            val progress = ((SystemClock.uptimeMillis() - started).toFloat() / millis).coerceAtMost(1f)
            last = at(progress)
            touch.move(last)
            if (progress >= 1f) return last
        }
    }

    private var current: Touch? = null

    /** Lift the fingers, and time the edit from the lift until the project is read again, then a second more of frames. */
    private suspend fun gesture(context: Run, probe: Probe, what: String, last: List<Offset>) {
        val edits = context.model.edits
        val lifted = SystemClock.elapsedRealtimeNanos()
        context.touch.up(last)
        awaitEdit(context.model, edits, 5000)?.let { probe.readBacks += what to ms(SystemClock.elapsedRealtimeNanos() - lifted) }
        delay(1000)
        probe.pause()
    }

    /** Wait for the project to be read again after `before`; null when it was not within `millis`. */
    private suspend fun awaitEdit(model: EditorModel, before: Int, millis: Long): Long? {
        val started = SystemClock.elapsedRealtime()
        while (model.edits == before) {
            if (SystemClock.elapsedRealtime() - started > millis) return null
            delay(2)
        }
        return SystemClock.elapsedRealtime() - started
    }

    private suspend fun <T> waitFor(millis: Long, read: () -> T?): T? {
        val started = SystemClock.elapsedRealtime()
        while (SystemClock.elapsedRealtime() - started < millis) {
            read()?.let { return it }
            delay(20)
        }
        return null
    }

    private suspend fun undo(model: EditorModel) {
        val edits = model.edits
        model.undo()
        awaitEdit(model, edits, 5000)
        delay(300)
    }

    /** Undo the gesture's edit when the rows changed, so every run starts from the same project. */
    private suspend fun undoIfChanged(model: EditorModel, before: List<Lane>) {
        delay(300)
        if (model.lanes == before) return
        undo(model)
        if (model.lanes != before) say("WARNING the rows differ after undo")
    }

    /** Ask Rust on the model's queue and wait here without holding the main thread. */
    private suspend fun <T> ask(model: EditorModel, work: (EditorInterface) -> T): Result<T> =
        suspendCancellableCoroutine { going ->
            val rust = model.rust
            if (rust == null) going.resume(Result.failure(IllegalStateException("closed"))) else rust.send({ work(it.editor) }) { going.resume(it) }
        }

    // Rust's timings

    private val logFile: File get() = File(Places.root, "Logs/cutlass.log")

    private fun logLength(): Long = logFile.length()

    /**
     * One cheap call, so Rust writes out the stages recorded so far and starts a new window. A thread of Rust's own writes
     * the lines, after the call is back: wait for them, so the log read next holds them all and none land in a later window.
     */
    private suspend fun flush(model: EditorModel) {
        ask(model) { it.playheadUs() }
        val written = withContext(Dispatchers.IO) { timingWritten(5000u) }
        if (!written) say("WARNING Rust's timing lines were not all written; the rust lines that follow may miss stages")
    }

    private val timing = Regex("""timing (.+?): (\d+) times, median ([\d.]+) ms, p95 ([\d.]+) ms, longest ([\d.]+) ms, total (\d+) ms""")

    private class Totals(var count: Long = 0, var weighted: Double = 0.0, var p95: Double = 0.0, var longest: Double = 0.0, var total: Double = 0.0)

    /** Print Rust's stage lines written since `from`, the windows of a stage added together. */
    private fun rust(name: String, run: Int, from: Long) {
        val text = runCatching {
            RandomAccessFile(logFile, "r").use { file ->
                file.seek(from.coerceAtMost(file.length()))
                val bytes = ByteArray((file.length() - file.filePointer).toInt())
                file.readFully(bytes)
                String(bytes)
            }
        }.getOrElse { return say("rust $name: no log ($it)") }
        val stages = LinkedHashMap<String, Totals>()
        for (match in timing.findAll(text)) {
            val (stage, count, median, p95, longest, total) = match.destructured
            if (stage.endsWith("Editor::playhead_us")) continue
            val totals = stages.getOrPut(stage) { Totals() }
            val n = count.toLong()
            totals.count += n
            totals.weighted += median.toDouble() * n
            totals.p95 = maxOf(totals.p95, p95.toDouble())
            totals.longest = maxOf(totals.longest, longest.toDouble())
            totals.total += total.toDouble()
        }
        val readBacks = (stages["preview read back"]?.count ?: 0) + (stages["call Editor::frame"]?.count ?: 0)
        say("rust $name run=$run readbacks=$readBacks stages=${stages.size}")
        for ((stage, t) in stages.entries.sortedByDescending { it.value.total }) {
            say(
                "rust $name run=$run | $stage | n=${t.count} median=${f2(t.weighted / t.count.coerceAtLeast(1))} " +
                    "p95=${f2(t.p95)} max=${f2(t.longest)} total=${t.total.roundToInt()}",
            )
        }
    }

    private fun f2(value: Double) = String.format(Locale.ROOT, "%.2f", value)

    // Measuring

    /**
     * What one scenario saw while resumed: the gap between each two screen
     * beats on the main thread, each interface frame's whole time, and the
     * main thread's lateness.
     */
    private class Probe(private val window: Window) : Choreographer.FrameCallback {
        private val gaps = ArrayList<Double>()
        private val frames = ArrayList<Double>()
        val readBacks = ArrayList<Pair<String, Double>>()
        private var active = false
        private var stopped = false
        private var last = 0L
        private val watch = MainWatch()
        private val metricsThread = HandlerThread("bench-metrics").apply { start() }
        private val listener = Window.OnFrameMetricsAvailableListener { _, metrics, _ ->
            if (active) synchronized(frames) { frames += metrics.getMetric(FrameMetrics.TOTAL_DURATION) / 1e6 }
        }

        init {
            Choreographer.getInstance().postFrameCallback(this)
            window.addOnFrameMetricsAvailableListener(listener, Handler(metricsThread.looper))
            watch.start()
        }

        override fun doFrame(frameTimeNanos: Long) {
            if (stopped) return
            if (active) {
                if (last != 0L) gaps += (frameTimeNanos - last) / 1e6
                last = frameTimeNanos
            } else {
                last = 0L
            }
            Choreographer.getInstance().postFrameCallback(this)
        }

        fun resume() {
            active = true
            watch.active = true
        }

        fun pause() {
            active = false
            watch.active = false
        }

        fun stop() {
            stopped = true
            pause()
            watch.running = false
            runCatching { window.removeOnFrameMetricsAvailableListener(listener) }
            metricsThread.quitSafely()
        }

        fun report(name: String, run: Int) {
            val sorted = gaps.sorted()
            val ui = synchronized(frames) { frames.sorted() }
            val vsync = 1000.0 / 60
            fun pct(list: List<Double>, f: Double) = if (list.isEmpty()) 0.0 else list[((list.size - 1) * f).toInt().coerceIn(0, list.size - 1)]
            val dropped = sorted.sumOf { ((it / vsync).roundToInt() - 1).coerceAtLeast(0) }
            val lates = watch.lates()
            say(
                "result $name run=$run beats=${sorted.size} mean=${f1(sorted.average().takeIf { !it.isNaN() } ?: 0.0)} " +
                    "p50=${f1(pct(sorted, 0.5))} p95=${f1(pct(sorted, 0.95))} p99=${f1(pct(sorted, 0.99))} max=${f1(sorted.lastOrNull() ?: 0.0)} " +
                    "over34=${sorted.count { it > 34 }} over100=${sorted.count { it > 100 }} dropped=$dropped " +
                    "uiFrames=${ui.size} uiP50=${f1(pct(ui, 0.5))} uiP95=${f1(pct(ui, 0.95))} uiMax=${f1(ui.lastOrNull() ?: 0.0)} uiOver16=${ui.count { it > vsync }} " +
                    "late=${lates.size} lateMax=${f1(lates.maxOfOrNull { it.first } ?: 0.0)} lateSum=${f1(lates.sumOf { it.first })} " +
                    "edits=${readBacks.joinToString(",") { "${it.first}:${f1(it.second)}" }}",
            )
            if (lates.isNotEmpty()) {
                say("late $name run=$run (ms@s) " + lates.take(60).joinToString(" ") { "${it.first.roundToInt()}@${f1(it.second)}" })
            }
            for ((at, frames) in watch.stacks().take(12)) {
                say("stack $name run=$run at ${f1(at)} s")
                for (frame in frames.take(28)) say("  $frame")
            }
        }
    }

    /**
     * Asks the main thread to answer every 5 ms from a thread of its own,
     * and keeps each answer more than 20 ms late. When an answer is 30 ms
     * late, the main thread's stack is taken once.
     */
    private class MainWatch : Thread("bench-watch") {
        @Volatile var active = false
        @Volatile var running = true
        private val started = System.nanoTime()
        private val main = Handler(Looper.getMainLooper())
        private val mainThread = Looper.getMainLooper().thread
        private val late = ArrayList<Pair<Double, Double>>()
        private val stacks = ArrayList<Pair<Double, List<String>>>()

        override fun run() {
            while (running) {
                if (!active) {
                    sleep(5)
                    continue
                }
                val asked = System.nanoTime()
                val answered = CountDownLatch(1)
                main.post { answered.countDown() }
                if (!answered.await(30, TimeUnit.MILLISECONDS)) {
                    val frames = mainThread.stackTrace.map { it.toString() }
                    synchronized(this) { stacks += (asked - started) / 1e9 to frames }
                    answered.await()
                }
                val lateness = (System.nanoTime() - asked) / 1e6
                if (lateness > 20) synchronized(this) { late += lateness to (asked - started) / 1e9 }
                sleep(5)
            }
        }

        fun lates() = synchronized(this) { late.toList() }

        fun stacks() = synchronized(this) { stacks.toList() }
    }

    /** Fingers sent into the window as the touch screen sends them. */
    private class Touch(private val view: View) {
        private var downTime = 0L

        private fun send(action: Int, points: List<Offset>) {
            val properties = Array(points.size) { index ->
                MotionEvent.PointerProperties().apply {
                    id = index
                    toolType = MotionEvent.TOOL_TYPE_FINGER
                }
            }
            val coords = Array(points.size) { index ->
                MotionEvent.PointerCoords().apply {
                    x = points[index].x
                    y = points[index].y
                    pressure = 1f
                    size = 1f
                }
            }
            val event = MotionEvent.obtain(
                downTime, SystemClock.uptimeMillis(), action, points.size, properties, coords,
                0, 0, 1f, 1f, 0, 0, InputDevice.SOURCE_TOUCHSCREEN, 0,
            )
            view.dispatchTouchEvent(event)
            event.recycle()
        }

        var held = false

        /** Lift every finger without a release, as the system does when a gesture is taken away. */
        fun cancel() {
            send(MotionEvent.ACTION_CANCEL, listOf(Offset.Zero))
            held = false
        }

        fun down(points: List<Offset>) {
            current = this
            held = true
            downTime = SystemClock.uptimeMillis()
            send(MotionEvent.ACTION_DOWN, listOf(points[0]))
            if (points.size > 1) send(MotionEvent.ACTION_POINTER_DOWN or (1 shl MotionEvent.ACTION_POINTER_INDEX_SHIFT), points)
        }

        fun move(points: List<Offset>) = send(MotionEvent.ACTION_MOVE, points)

        fun up(points: List<Offset>) {
            if (points.isEmpty()) return
            held = false
            if (points.size > 1) send(MotionEvent.ACTION_POINTER_UP or (1 shl MotionEvent.ACTION_POINTER_INDEX_SHIFT), points)
            send(MotionEvent.ACTION_UP, listOf(points[0]))
        }
    }

    private tailrec fun Context.activity(): Activity? = when (this) {
        is Activity -> this
        is ContextWrapper -> baseContext.activity()
        else -> null
    }
}

/** Keep where this element sits, by `key`, for the bench's touches; nothing outside a bench. */
fun Modifier.benchSpot(key: String): Modifier = if (!Bench.on) this else onPlaced { Bench.spots[key] = it }

/**
 * Names the time drawing this element takes in a system trace, while a
 * bench runs: a Perfetto capture then shows which part of the screen a
 * slow interface frame spent its recording on.
 */
fun Modifier.benchDraw(name: String): Modifier = if (!Bench.on) this else drawWithContent {
    android.os.Trace.beginSection(name)
    try {
        drawContent()
    } finally {
        android.os.Trace.endSection()
    }
}
