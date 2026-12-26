package com.scytheralpha.cutlass_android

import android.content.Context
import android.content.Intent
import android.util.Log
import androidx.compose.ui.geometry.Offset
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.BodyPart
import uniffi.cutlass_ffi_bindings.JobProgress
import uniffi.cutlass_ffi_bindings.PickFeature
import uniffi.cutlass_ffi_bindings.PickBenchModel
import uniffi.cutlass_ffi_bindings.PickTarget
import uniffi.cutlass_ffi_bindings.pickBench
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.downloadPickModels
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.pickComputeName
import uniffi.cutlass_ffi_bindings.pickModelsReady
import uniffi.cutlass_ffi_bindings.renameProject
import uniffi.cutlass_ffi_bindings.setPicksOnCpu

/**
 * Remove BG, AI remove and Tracking tried on the phone without a hand on
 * it, as the iPhone's `PicksBench.swift`. Only a build with the bench mode
 * on (debug and benchmark) hears it: the launcher activity is open to every
 * app on the phone, so the released app must not take steps from an intent.
 *
 * Launched with the extra `cutlassPicks <steps>`, the app opens (or makes)
 * the project "AI test picks", brings in `picks/picks-clip.mp4` from the
 * app's external files when it has no clip yet, and runs each step named
 * (joined by commas) through the same calls the panels make: `cpu`,
 * `download`, `bench`, `select`, `auto`, `custom`, `custom2`, `remove`, `photo`, `photoauto`, `photopaint`, `followbench`, `track`, `pull`, `pushfill`
 * and `off`, as the iPhone's. `photo` brings in `picks/picks-photo.jpg` after
 * the video and AI removes what a tap in its middle (or at `cutlassPicksPhotoAt x,y`, shares of the canvas) picks, on the GPU, then
 * on the CPU with a new grow, timing each. Every line goes to the `cutlass-picks` log tag. It does
 * not quit: the app is left open on the project.
 */
object PicksBench {
    private const val TAG = "cutlass-picks"
    private const val PROJECT = "AI test picks"

    var steps: List<String>? = null
        private set
    val on: Boolean get() = steps != null
    private var media: File? = null

    /** `cutlassPicksPhotoAt x,y`: where `photo` taps, as shares of the canvas; its middle when not given. */
    private var photoAt: Pair<Float, Float>? = null

    /**
     * The steps an intent's `cutlassPicks` extra names; none where the
     * bench mode is off, whatever the intent says.
     */
    internal fun asked(extra: String?, allowed: Boolean = BuildConfig.BENCH): List<String>? {
        if (!allowed) return null
        return extra?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }
    }

    fun read(context: Context, intent: Intent?) {
        if (!BuildConfig.BENCH || intent == null) return
        steps = asked(intent.getStringExtra("cutlassPicks")) ?: return
        photoAt = intent.getStringExtra("cutlassPicksPhotoAt")?.split(',')?.mapNotNull { it.trim().toFloatOrNull() }
            ?.takeIf { it.size == 2 }?.let { it[0] to it[1] }
        media = context.getExternalFilesDir("picks")
        say("asked: $steps media=$media")
    }

    /** The test project's path, made the first time; null when no run was asked for. */
    fun openPath(): String? {
        if (steps == null) return null
        val root = Places.root
        listProjects(root).firstOrNull { it.name == PROJECT }?.let { return it.path }
        return runCatching {
            val path = createProject(root)
            renameProject(root, path, PROJECT)
            path
        }.onFailure { say("could not make the project: $it") }.getOrNull()
    }

    private fun say(line: String) {
        Log.i(TAG, line)
    }

    private suspend fun waitFor(until: () -> Boolean) {
        repeat(400) {
            if (until()) return
            delay(50)
        }
    }

    suspend fun run(model: EditorModel) {
        val steps = steps ?: return
        waitFor { !model.isOpening }
        val root = Places.root
        if ("cpu" in steps) setPicksOnCpu(true)
        val started = System.nanoTime()
        val processor = withContext(Dispatchers.Default) { runCatching { pickComputeName(root) }.getOrElse { "error $it" } }
        say("processor $processor, settled in ${(System.nanoTime() - started) / 1_000_000} ms")
        if ("download" in steps) download(root)
        if ("bench" in steps) bench(root)
        if ("followbench" in steps) bench(root, followBenches)
        if (model.lanes.flatMap { it.clips }.isEmpty()) {
            val clip = File(media, "picks-clip.mp4")
            model.importFile(clip.path)
            waitFor { model.lanes.flatMap { it.clips }.isNotEmpty() }
        }
        val video = model.lanes.firstOrNull { it.main }?.clips?.firstOrNull()?.id
        if (video == null) {
            say("no video clip")
            say("DONE")
            return
        }
        model.selectedClip = video
        val middle = model.canvasSize?.let { Offset((it.first / 2).toFloat(), (it.second / 2).toFloat()) } ?: Offset(540f, 960f)
        for (step in steps) {
            when (step) {
                "select" -> select(model, video, middle)
                "auto" -> {
                    model.setAutoRemoval(video, true)
                    settle(model, "auto")
                    say("remove bg: ${state(model, video)}")
                }
                "custom" -> pick(model, video, middle, PickTarget.KEEP)
                // Another object (the boy on the right), so a matte made before is not reused.
                "custom2" -> pick(model, video, Offset(middle.x * 1.6f, middle.y * 1.2f), PickTarget.KEEP, label = "custom2")
                "remove" -> pick(model, video, middle, PickTarget.REMOVE)
                "photo" -> photo(model, video, photoAt?.let { (x, y) -> Offset(middle.x * 2 * x, middle.y * 2 * y) } ?: middle)
                "photoauto" -> photoAuto(model)
                "photopaint" -> photoPaint(model, middle)
                "track" -> track(model)
                "pull" -> pull()
                "pushfill" -> pushFill()
                "off" -> {
                    model.clearRemoveBg(video)
                    model.clearAiRemove(video)
                    delay(1000)
                    say("off: ${state(model, video)}")
                }
            }
        }
        model.picks.reset()
        model.selectedClip = video
        model.seek(1_000_000)
        say("DONE")
    }

    /** Copies the test project's made fills and mattes, and the logs, out to `media`/pulled, where adb can read them. */
    private suspend fun pull() {
        val project = openPath() ?: return say("pull: no project")
        val out = File(media, "pulled").apply { deleteRecursively(); mkdirs() }
        withContext(Dispatchers.IO) {
            for (folder in listOf("video_removed", "video_matte")) {
                File(project, "Resources/$folder").listFiles()?.forEach { it.copyTo(File(out, "$folder-${it.name}"), true) }
            }
            File(Places.root, "Logs").listFiles()?.forEach { it.copyTo(File(out, "log-${it.name}"), true) }
        }
        say("pull: ${out.list()?.toList()}")
    }

    /** Puts `media`/fill over every made fill of the test project, to see how the preview draws another picture. */
    private suspend fun pushFill() {
        val project = openPath() ?: return say("pushfill: no project")
        val fill = File(media, "fill")
        if (!fill.isFile) return say("pushfill: no fill")
        val over = withContext(Dispatchers.IO) {
            File(project, "Resources/video_removed").listFiles()?.map { fill.copyTo(it, true).name }
        }
        say("pushfill: $over")
    }

    private suspend fun state(model: EditorModel, clip: String): String {
        val editor = model.offMain ?: return "no editor"
        return withContext(Dispatchers.Default) {
            runCatching { "${editor.removeBgState(clip)} ${editor.aiRemoveState(clip)}" }.getOrElse { it.toString() }
        }
    }

    private suspend fun download(root: String) {
        val features = listOf(PickFeature.AUTO_REMOVAL, PickFeature.AUTO_REMOVAL_PHOTO, PickFeature.CUSTOM_REMOVAL, PickFeature.AI_REMOVE, PickFeature.TRACKING)
        val progress = object : JobProgress {
            override fun fraction(done: Float) = true
        }
        for (feature in features) {
            if (pickModelsReady(root, feature)) continue
            val started = System.nanoTime()
            val result = withContext(Dispatchers.Default) { runCatching { downloadPickModels(root, feature, progress) } }
            say("download $feature: ${result.exceptionOrNull() ?: "ok"} in ${(System.nanoTime() - started) / 1_000_000} ms")
        }
        for (feature in features) say("ready $feature: ${pickModelsReady(root, feature)}")
    }

    /** Each picking model on each processor: (model, GPU runs, CPU runs), on a 720 by 1280 frame. */
    private val benches = listOf(
        Triple(PickBenchModel.Select, 4u, 3u),
        Triple(PickBenchModel.Face, 4u, 0u),
        Triple(PickBenchModel.Portrait, 4u, 3u),
        Triple(PickBenchModel.Auto(512u), 4u, 2u),
        Triple(PickBenchModel.Auto(768u), 3u, 2u),
        Triple(PickBenchModel.Auto(1024u), 3u, 2u),
        Triple(PickBenchModel.Follow(1024u, 6u, false), 4u, 3u),
        Triple(PickBenchModel.Inpaint, 3u, 2u),
    )

    /** The follower at the side and memory it was trained at, and at quicker ones, each run long enough to fill its memory. */
    private val followBenches = listOf(
        Triple(PickBenchModel.Follow(1024u, 6u, false), 12u, 0u),
        Triple(PickBenchModel.Follow(640u, 3u, false), 12u, 0u),
        Triple(PickBenchModel.Follow(640u, 3u, true), 12u, 0u),
        Triple(PickBenchModel.Follow(576u, 3u, true), 12u, 0u),
        Triple(PickBenchModel.Follow(512u, 3u, true), 12u, 0u),
    )

    private suspend fun bench(root: String, list: List<Triple<PickBenchModel, UInt, UInt>> = benches) {
        for ((kind, gpuRuns, cpuRuns) in list) {
            for (gpu in listOf(true, false)) {
                val runs = if (gpu) gpuRuns else cpuRuns
                if (runs == 0u) continue
                val line = withContext(Dispatchers.Default) {
                    runCatching { pickBench(root, kind, gpu, 720u, 1280u, runs) }
                        .getOrElse { "$kind on the ${if (gpu) "GPU" else "CPU"}: $it" }
                }
                say("bench $line")
            }
        }
    }

    /** Wait until the job under way ends, accepting any download asked. */
    private suspend fun settle(model: EditorModel, what: String) {
        delay(200)
        val state = model.picks
        while (state.work != null || state.ask != null) {
            if (state.ask != null) {
                say("$what: asked to download; accepting")
                model.acceptPickModels()
            }
            delay(100)
        }
        state.took?.let { (tool, ms, landed) -> say("$what: $tool ${if (landed) "landed" else "failed"} in $ms ms") }
        model.notice?.let { say("$what: notice $it") }
        state.took = null
        delay(300)
    }

    private suspend fun tap(model: EditorModel, clip: String, at: Offset) {
        model.pickTap(clip, at)
        delay(50)
        waitFor { !model.picks.selecting }
    }

    private suspend fun select(model: EditorModel, clip: String, middle: Offset) {
        model.seek(1_000_000)
        delay(500)
        model.startPicking(PickTarget.KEEP)
        settle(model, "select models")
        model.picks.finger = PickFinger.SELECT
        model.picks.lastSelectMs = null
        tap(model, clip, middle)
        say("select first tap (reads the frame): ${model.picks.lastSelectMs?.let { "$it ms" } ?: "failed"}")
        for ((index, offset) in listOf(2 to 80f, 3 to -80f, 4 to 40f)) {
            tap(model, clip, Offset(middle.x + offset, middle.y - offset))
            say("select tap $index: ${model.picks.lastSelectMs?.let { "$it ms" } ?: "failed"}")
        }
        model.clearPickMarks(clip)
        model.picks.finger = null
        delay(300)
    }

    /** Whether clip `clip`'s bar offers AI remove, as the selection bar reads it. */
    private suspend fun offersAiRemove(model: EditorModel, clip: String): Boolean {
        model.selectedClip = clip
        waitFor { model.clipState(clip) != null }
        return model.clipState(clip)?.canAiRemove == true
    }

    /** Brings in `picks/picks-photo.jpg` as a new clip on the main row. */
    private suspend fun importPhoto(model: EditorModel, what: String): uniffi.cutlass_ffi_bindings.Clip? {
        val before = model.lanes.flatMap { it.clips }.map { it.id }.toSet()
        model.selectedClip = null
        model.importFile(File(media, "picks-photo.jpg").path)
        waitFor { model.lanes.flatMap { it.clips }.size > before.size }
        val clip = model.lanes.firstOrNull { it.main }?.clips?.firstOrNull { it.id !in before }
        if (clip == null) say("$what: it did not land")
        return clip
    }

    /** Auto removal on a photo, which the desktop's model cuts. */
    private suspend fun photoAuto(model: EditorModel) {
        val clip = importPhoto(model, "photo auto") ?: return
        model.selectedClip = clip.id
        model.seek(clip.startUs + clip.durationUs / 2)
        waitFor { model.clipState(clip.id) != null }
        say("photo auto: a photo: ${model.clipState(clip.id)?.isPhoto == true}")
        model.setAutoRemoval(clip.id, true)
        settle(model, "photo auto")
        say("photo auto: ${state(model, clip.id)}")
    }

    /** Custom Remove BG on a new photo from one smart keep stroke down its middle, as Paint makes it. */
    private suspend fun photoPaint(model: EditorModel, middle: Offset) {
        val clip = importPhoto(model, "photo paint") ?: return
        val at = clip.startUs + clip.durationUs / 2
        model.selectedClip = clip.id
        model.seek(at)
        delay(500)
        model.startPicking(PickTarget.KEEP)
        settle(model, "photo paint models")
        model.picks.finger = PickFinger.PAINT
        model.picks.keep = true
        model.picks.smart = true
        val stroke = (0..20).map { Offset(middle.x * 1.1f, middle.y * (0.5f + it * 0.05f)) }
        model.pickStroke(stroke)
        model.applyPicks(clip.id, PickTarget.KEEP)
        settle(model, "photo paint")
        say("photo paint: ${state(model, clip.id)}")
    }

    private suspend fun photo(model: EditorModel, video: String, middle: Offset) {
        say("photo: the video offers AI remove: ${offersAiRemove(model, video)}")
        val clip = importPhoto(model, "photo") ?: return
        say("photo: the photo offers AI remove: ${offersAiRemove(model, clip.id)}")
        val at = clip.startUs + clip.durationUs / 2
        pick(model, clip.id, middle, PickTarget.REMOVE, at, "photo gpu")
        setPicksOnCpu(true)
        model.setAiRemoveGrow(clip.id, 0.75)
        settle(model, "photo cpu")
        say("photo cpu: ${state(model, clip.id)}")
        setPicksOnCpu(false)
        model.selectedClip = clip.id
        model.seek(at)
    }

    private suspend fun pick(
        model: EditorModel,
        clip: String,
        middle: Offset,
        target: PickTarget,
        at: Long = 1_000_000,
        label: String? = null,
    ) {
        val what = label ?: if (target == PickTarget.KEEP) "custom" else "remove"
        model.seek(at)
        delay(500)
        model.startPicking(target)
        settle(model, "$what models")
        model.picks.finger = PickFinger.SELECT
        tap(model, clip, middle)
        say("$what tap: ${model.picks.lastSelectMs?.let { "$it ms" } ?: "failed"}")
        model.applyPicks(clip, target)
        settle(model, what)
        say("$what: ${state(model, clip)}")
    }

    private suspend fun track(model: EditorModel) {
        model.seek(1_000_000)
        delay(500)
        val shape = shapeList.firstOrNull() ?: return say("track: no shape to add")
        val before = model.lanes.flatMap { it.clips }.map { it.id }.toSet()
        model.selectedClip = null
        model.addShape(shape.id)
        waitFor { model.lanes.flatMap { it.clips }.size > before.size }
        val item = model.lanes.flatMap { it.clips }.map { it.id }.firstOrNull { it !in before }
            ?: return say("track: the shape did not land")
        model.selectedClip = item
        val state = model.picks
        for (part in listOf(BodyPart.FACE, BodyPart.BODY, BodyPart.HAND)) {
            state.box = null
            val started = System.nanoTime()
            model.findTrackPart(item, part)
            settle(model, "track $part models")
            delay(50)
            waitFor { !state.finding }
            say("track find $part: ${state.box} in ${(System.nanoTime() - started) / 1_000_000} ms")
            if (state.box != null) break
        }
        if (state.box == null) {
            model.startTrackBox(item)
            waitFor { state.box != null }
            say("track box around the shape: ${state.box}")
        }
        model.trackItem(item)
        settle(model, "track")
        val editor = model.offMain
        val following = withContext(Dispatchers.Default) { runCatching { editor?.following(item) }.getOrNull() }
        say("track: follows $following")
    }
}
