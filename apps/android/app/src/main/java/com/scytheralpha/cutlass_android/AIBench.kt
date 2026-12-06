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
import uniffi.cutlass_ffi_bindings.CopyTool
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.aiBench
import uniffi.cutlass_ffi_bindings.aiModelReady
import uniffi.cutlass_ffi_bindings.aiProcessor
import uniffi.cutlass_ffi_bindings.createProject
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
 * - `download`: downloads every AI model not on the phone yet, through the
 *   call the download question makes.
 * - `bench`: times each model on the GPU and the CPU on a made-up 720p
 *   frame (Auto beats: 30 s of sound). `cutlassAIModels a,b` times only
 *   those models.
 * - `tools`: brings in `ai-clip.mp4` and `ai-song.wav` from the app's
 *   external `ai` folder when the project has no clip yet, then runs each
 *   tool on them through the same calls the panels make, and reads back
 *   what landed. `cutlassAISkip enhance,denoise` leaves those tools out.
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
        listProjects(Places.root).firstOrNull { it.name == PROJECT }?.let { return it.path }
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
        say("DONE")
    }

    private val quiet = object : AiProgress {
        override fun stage(text: String) {}
        override fun fraction(done: Float) = true
    }

    private val models = listOf(AiModelKind.ENHANCE, AiModelKind.DENOISE, AiModelKind.INTERPOLATE, AiModelKind.DEPTH, AiModelKind.BEATS)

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
        Case(AiModelKind.ENHANCE, 640u, 360u, 5u, 2u),
        Case(AiModelKind.ENHANCE, 1280u, 720u, 4u, 2u),
        Case(AiModelKind.DENOISE, 1280u, 720u, 6u, 3u),
        Case(AiModelKind.INTERPOLATE, 1280u, 720u, 5u, 3u),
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
        suspend fun levels() = withContext(Dispatchers.Default) { runCatching { editor.copyLevels(video) }.getOrNull() }
        // Each tool off first, so every run makes its copy again.
        for (tool in CopyTool.entries) {
            model.setCopyLevel(video, tool, 0)
            settle(model, "off $tool")
        }
        // A stopped job changes nothing.
        model.setCopyLevel(video, CopyTool.DEFLICKER, 1)
        delay(3000)
        model.stopAI()
        settle(model, "stopped deflicker")
        say("after stop: ${levels()}")
        for ((tool, level) in listOf(CopyTool.DEFLICKER to 1L, CopyTool.DENOISE to 1L, CopyTool.INTERPOLATE to 60L, CopyTool.ENHANCE to 1L)) {
            if (tool.name.lowercase() in skip) continue
            model.setCopyLevel(video, tool, level)
            settle(model, "$tool $level")
            say("levels: ${levels()}")
        }
        model.relight(video, "warm_key", 0.8)
        settle(model, "relight warm_key")
        say("light: ${withContext(Dispatchers.Default) { runCatching { editor.relightOf(video) }.getOrNull() }}")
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
}
