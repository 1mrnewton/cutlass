package com.scytheralpha.cutlass_android

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.os.SystemClock
import android.util.Log
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.AiModelKind
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.aiBench
import uniffi.cutlass_ffi_bindings.aiModelReady
import uniffi.cutlass_ffi_bindings.aiProcessor
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.downloadAiModel
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.renameProject

/**
 * The AI tools tried on the phone without a hand on it, for bench and debug
 * builds only, as the iPhone's `AIBench.swift`.
 *
 * Launched with the extra `cutlassAI <steps>`, the app opens (or makes) the
 * project "AI test enhance" and, for each step named (joined by commas):
 *
 * - `fresh`: deletes the test project first, so it starts empty.
 * - `download`: downloads every AI model not on the phone yet, through the
 *   call the download question makes.
 * - `bench`: times the Auto reframe and Auto beats models on the GPU and
 *   the CPU, on a made-up 720p frame and 30 s of sound. `cutlassAIModels
 *   depth` times only those models.
 * - `tools`: brings in `ai-clip.mp4` and `ai-song.wav` from the app's
 *   external `ai` folder when the project has no clip yet, then runs each
 *   tool on them through the same calls the panels make, and reads back
 *   what landed. `cutlassAISkip deflicker` leaves Remove flicker out.
 *
 * - `elsewhere`: brings in `ai-short.mp4` when the project has no clip yet,
 *   sets Reduce image noise on it as a computer would (only with a library
 *   built with the `ai-test-levels` feature), then checks that the phone
 *   keeps the copy, refuses Remove flicker plainly and plays.
 * - `elsewhere-check`: on a later launch, checks the clip still has its
 *   copy and plays.
 *
 * Every line goes to the `cutlass-ai-bench` log tag. The app is left open
 * on the project.
 */
object AIBench {
    private const val TAG = "cutlass-ai-bench"
    private const val PROJECT = "AI test enhance"

    private var steps: List<String>? = null
    private var only: List<String>? = null
    private var skip: List<String> = emptyList()
    private var media: File? = null
    private var memory: ActivityManager? = null

    val on: Boolean get() = steps != null

    fun read(context: Context, intent: Intent?) {
        if (!BuildConfig.BENCH || intent == null) return
        steps = intent.getStringExtra("cutlassAI")?.split(',')?.map { it.trim() } ?: return
        only = intent.getStringExtra("cutlassAIModels")?.split(',')?.map { it.trim() }
        skip = intent.getStringExtra("cutlassAISkip")?.split(',')?.map { it.trim() }.orEmpty()
        media = context.getExternalFilesDir("ai")
        memory = context.getSystemService(ActivityManager::class.java)
        say("asked: steps=$steps only=$only media=$media")
    }

    /** The test project's path, made the first time; null when no run was asked for. */
    fun openPath(): String? {
        if (!on) return null
        listProjects(Places.root).firstOrNull { it.name == PROJECT }?.let { found ->
            if ("fresh" !in steps.orEmpty()) return found.path
            // Its clips may carry levels a phone does not set: start clean.
            runCatching { deleteProject(Places.root, found.path) }
        }
        return runCatching {
            val path = createProject(Places.root)
            renameProject(Places.root, path, PROJECT)
            path
        }.onFailure { say("could not make $PROJECT: $it") }.getOrNull()
    }

    private fun say(line: String) {
        Log.i(TAG, line)
    }

    /** What the system has free, and what this process holds outside Java. */
    private val headroom: String
        get() {
            val info = ActivityManager.MemoryInfo()
            memory?.getMemoryInfo(info)
            val native = android.os.Debug.getNativeHeapAllocatedSize() shr 20
            return "${info.availMem shr 20} MB free, native heap $native MB"
        }

    suspend fun run(model: EditorModel) {
        val steps = steps ?: return
        while (model.isOpening) delay(50)
        val root = Places.root
        val started = SystemClock.elapsedRealtime()
        val processor = withContext(Dispatchers.Default) { runCatching { aiProcessor(root) }.getOrElse { "error $it" } }
        say("processor $processor, settled in ${SystemClock.elapsedRealtime() - started} ms")
        if ("download" in steps) download(root)
        if ("bench" in steps) bench(root)
        if ("tools" in steps) tools(model)
        if ("elsewhere" in steps) elsewhere(model, make = true)
        if ("elsewhere-check" in steps) elsewhere(model, make = false)
        say("DONE")
    }

    private val quiet = object : AiProgress {
        override fun stage(text: String) {}
        override fun fraction(done: Float) = true
    }

    private val models = listOf(AiModelKind.DEPTH, AiModelKind.BEATS)

    private suspend fun download(root: String) {
        for (kind in models.filter { !aiModelReady(root, it) }) {
            val started = SystemClock.elapsedRealtime()
            val result = withContext(Dispatchers.IO) { runCatching { downloadAiModel(root, kind, quiet) } }
            say("download $kind: ${result.fold({ "ok" }, { "failed $it" })} in ${SystemClock.elapsedRealtime() - started} ms")
        }
        for (kind in models) say("ready $kind: ${aiModelReady(root, kind)}")
    }

    /** Each model on each processor: model, width, height, GPU runs, CPU runs. */
    private data class Case(val kind: AiModelKind, val width: UInt, val height: UInt, val gpuRuns: UInt, val cpuRuns: UInt)

    private val cases = listOf(
        Case(AiModelKind.DEPTH, 1280u, 720u, 5u, 3u),
        Case(AiModelKind.BEATS, 0u, 0u, 3u, 2u),
    )

    private suspend fun bench(root: String) {
        for (case in cases) {
            if (only?.contains(case.kind.name.lowercase()) == false) continue
            for (gpu in listOf(true, false)) {
                say("bench ${case.kind} on the ${if (gpu) "GPU" else "CPU"} at ${case.width}x${case.height}: $headroom")
                val line = withContext(Dispatchers.Default) {
                    runCatching {
                        aiBench(root, case.kind, gpu, case.width, case.height, if (gpu) case.gpuRuns else case.cpuRuns)
                    }.getOrElse { "${case.kind} on the ${if (gpu) "GPU" else "CPU"}: ${it.rustError.message}" }
                }
                say("bench $line, then $headroom")
            }
        }
    }

    /** Wait until the AI work under way ends, and say how it went. */
    private suspend fun settle(model: EditorModel, what: String) {
        delay(200)
        while (model.ai != null || model.aiAsk != null) {
            model.aiAsk?.let {
                say("$what: asked to download ${it.model}; accepting")
                model.acceptAIModel()
            }
            delay(100)
        }
        model.takeAITook()?.let { say("$what: ${it.tool} ${if (it.landed) "landed" else "failed"} in ${it.millis} ms") }
        model.notice?.let { say("$what: notice ${it.text}") }
        say("$what: $headroom")
        delay(300)
    }

    private suspend fun waitFor(until: () -> Boolean) {
        repeat(200) {
            if (until()) return
            delay(50)
        }
    }

    private suspend fun tools(model: EditorModel) {
        val folder = media ?: return say("tools: no media folder")
        if (model.lanes.flatMap { it.clips }.isEmpty()) {
            model.importFile(File(folder, "ai-clip.mp4").path)
            waitFor { model.lanes.flatMap { it.clips }.isNotEmpty() }
            model.selectedClip = null
            model.importFile(File(folder, "ai-song.wav").path)
            waitFor { model.lanes.flatMap { it.clips }.size >= 2 }
        }
        val video = model.lanes.firstOrNull { it.main }?.clips?.firstOrNull()?.id
            ?: return say("tools: no video clip")
        val sound = model.lanes.firstOrNull { it.kind == LaneKind.AUDIO }?.clips?.firstOrNull()?.id
        say("tools: video $video, sound $sound")
        val editor = model.offMain ?: return say("tools: no editor")
        suspend fun flicker() = withContext(Dispatchers.Default) { runCatching { editor.flickerOf(video)?.level }.getOrNull() }
        // Off first, so the run makes the copy again.
        model.setDeflicker(video, 0)
        settle(model, "flicker off")
        if ("deflicker" !in skip) {
            // A stopped job changes nothing.
            model.setDeflicker(video, 1)
            delay(300)
            model.stopAI()
            settle(model, "stopped flicker")
            say("after stop: ${flicker()}")
            model.setDeflicker(video, 1)
            settle(model, "flicker on")
            say("flicker: ${flicker()}")
        }
        // Off first, so the run finds the subject again only when the project lacks it.
        model.reframe(video, "")
        settle(model, "reframe off")
        model.reframe(video, "9:16")
        settle(model, "reframe 9:16")
        say("reframe: ${withContext(Dispatchers.Default) { runCatching { editor.reframeOf(video) }.getOrNull() }}")
        if (sound != null) {
            model.selectedClip = sound
            delay(300)
            model.autoBeats()
            settle(model, "auto beats")
            val beats = model.lanes.flatMap { it.clips }.firstOrNull { it.id == sound }?.beatsUs?.size ?: -1
            say("beats marked on the sound: $beats")
        }
        // The picture with every tool on, at a second in.
        model.selectedClip = video
        model.seek(1_000_000)
    }

    /** A clip with levels only a computer sets: its copy, the refusal and playback. */
    private suspend fun elsewhere(model: EditorModel, make: Boolean) {
        val folder = media ?: return say("elsewhere: no media folder")
        // The project's clips show a moment after it opens.
        waitFor { model.lanes.flatMap { it.clips }.isNotEmpty() }
        if (model.lanes.flatMap { it.clips }.isEmpty()) {
            model.importFile(File(folder, "ai-short.mp4").path)
            waitFor { model.lanes.flatMap { it.clips }.isNotEmpty() }
        }
        val video = model.lanes.firstOrNull { it.main }?.clips?.firstOrNull()?.id
            ?: return say("elsewhere: no video clip")
        val editor = model.offMain ?: return say("elsewhere: no editor")
        suspend fun flicker() = withContext(Dispatchers.Default) { runCatching { editor.flickerOf(video) }.getOrNull() }
        if (make) {
            // Only in a library built with `ai-test-levels`: found by name, so
            // the bindings without it still build this.
            val started = SystemClock.elapsedRealtime()
            val result = withContext(Dispatchers.Default) {
                runCatching {
                    val call = editor.javaClass.methods.firstOrNull { it.name == "testDenoiseAsAComputer" }
                        ?: error("this build cannot set levels as a computer")
                    call.invoke(editor, video, 1L, quiet)
                }
            }
            val outcome = result.fold({ "ok" }, { "failed ${it.cause ?: it}" })
            say("elsewhere: denoise as a computer $outcome in ${SystemClock.elapsedRealtime() - started} ms")
            // Kept in the project, as a computer would have left it.
            val saved = withContext(Dispatchers.Default) { runCatching { editor.save() } }
            say("elsewhere: saved ${saved.fold({ "ok" }, { "failed $it" })}")
        }
        val found = flicker()
        say("elsewhere: flicker $found")
        found?.copy?.let { say("elsewhere: copy on disk ${File(it).exists()}") }
        model.clearNotice()
        model.setDeflicker(video, 1)
        settle(model, "elsewhere flicker on")
        say("elsewhere: flicker after ${flicker()?.level}")
        model.selectedClip = null
        model.seek(0)
        model.play()
        for (wait in listOf(250L, 1000L)) {
            delay(wait)
            say("elsewhere: playing ${model.isPlaying}, at ${model.playheadUs} us")
        }
        model.pause()
        model.selectedClip = video
    }
}
