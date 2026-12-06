package com.scytheralpha.cutlass_android

import android.os.Build
import android.os.SystemClock
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.AiModelKind
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.ClipReframe
import uniffi.cutlass_ffi_bindings.ClipRelight
import uniffi.cutlass_ffi_bindings.CopyLevels
import uniffi.cutlass_ffi_bindings.CopyTool
import uniffi.cutlass_ffi_bindings.EditorException
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.aiModelQuestion
import uniffi.cutlass_ffi_bindings.aiModelReady
import uniffi.cutlass_ffi_bindings.copyToolModel
import uniffi.cutlass_ffi_bindings.downloadAiModel

/** What an AI tool is doing now: which tool, on which clip, the step Rust named and how far it is. */
data class AIWork(val tool: String, val clip: String, val stage: String, val fraction: Double? = null)

/** A model the tool waiting needs, asked about before it downloads. */
data class AIAsk(val model: AiModelKind, val question: String)

/** How the last AI job went, for the bench: its tool, how long it took, and whether it landed. */
data class AITook(val tool: String, val millis: Long, val landed: Boolean)

/** The tool name a download shows. */
const val AI_DOWNLOAD = "Download"

/** Each open editor's AI job or download, while one runs, and its question. */
private val aiJobs = mutableStateMapOf<EditorModel, AIWork>()
private val aiAsks = mutableStateMapOf<EditorModel, AIAsk>()
private val aiWaiting = HashMap<EditorModel, () -> Unit>()
private val aiStops = HashMap<EditorModel, AtomicBoolean>()
private val aiTook = HashMap<EditorModel, AITook>()

/** AI jobs outlive their panels, as the iPhone's do; they land on the main thread. */
private val aiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

/** This phone and its system version, as the GPU check keys its answer. */
val aiDeviceName: String get() = "${Build.MANUFACTURER} ${Build.MODEL} Android ${Build.VERSION.RELEASE}"

/** The AI job or download running, or null. */
val EditorModel.ai: AIWork? get() = aiJobs[this]

/** The model download waiting for an answer, or null. */
val EditorModel.aiAsk: AIAsk? get() = aiAsks[this]

/** How the last AI job went, taken once. */
fun EditorModel.takeAITook(): AITook? = aiTook.remove(this)

/**
 * Hears an AI job's or download's steps and share on Rust's threads, and
 * hands them to the main thread. A stop is kept here for Rust to read.
 */
private class AIListener(private val model: EditorModel, private val stop: AtomicBoolean) : AiProgress {
    @Volatile private var shown = -1f

    override fun stage(text: String) {
        shown = -1f
        aiScope.launch { aiJobs[model]?.let { aiJobs[model] = it.copy(stage = text, fraction = null) } }
    }

    override fun fraction(done: Float): Boolean {
        if (done - shown >= 0.005f || done >= 1f) {
            shown = done
            aiScope.launch { aiJobs[model]?.let { aiJobs[model] = it.copy(fraction = done.toDouble()) } }
        }
        return !stop.get()
    }
}

/**
 * Run an AI tool on `clip`: download the models in `needs` first, asking
 * before each, then run `work` off the main thread with the banner showing
 * its steps and a Stop. `done` hears what `work` returned once it landed.
 */
fun EditorModel.runAI(
    tool: String,
    clip: String,
    needs: List<AiModelKind>,
    work: (EditorInterface, AiProgress) -> Long,
    done: (Long) -> Unit = {},
) {
    // A long job, on a thread of its own, as a copy may take minutes.
    val editor = offMain ?: return
    ai?.let {
        say("${it.tool} is still working")
        return
    }
    pause()
    val root = Places.root
    val missing = needs.firstOrNull { !aiModelReady(root, it) }
    if (missing != null) {
        aiAsks[this] = AIAsk(missing, aiModelQuestion(missing))
        aiWaiting[this] = { runAI(tool, clip, needs, work, done) }
        return
    }
    val model = this
    val stop = AtomicBoolean(false)
    aiJobs[model] = AIWork(tool, clip, "Starting")
    aiStops[model] = stop
    val listener = AIListener(model, stop)
    val started = SystemClock.elapsedRealtime()
    aiScope.launch {
        val result = withContext(Dispatchers.Default) {
            runCatching {
                val answer = work(editor, listener)
                editor.save()
                answer
            }
        }
        aiJobs.remove(model)
        aiStops.remove(model)
        aiTook[model] = AITook(tool, SystemClock.elapsedRealtime() - started, result.isSuccess)
        result.onSuccess { answer ->
            // Read the project again: the edit was made off this thread.
            edit(save = false) {}
            done(answer)
        }.onFailure { error ->
            if (stop.get()) return@onFailure
            val cause = error.rustError
            if (cause is EditorException.Failed && cause.message == "stopped") return@onFailure
            show(error)
        }
    }
}

/** Download the model asked about, then run the tool that waited. */
fun EditorModel.acceptAIModel() {
    val ask = aiAsks.remove(this) ?: return
    val then = aiWaiting.remove(this)
    val model = this
    val stop = AtomicBoolean(false)
    aiJobs[model] = AIWork(AI_DOWNLOAD, "", "Downloading", 0.0)
    aiStops[model] = stop
    val listener = AIListener(model, stop)
    val root = Places.root
    aiScope.launch {
        val result = withContext(Dispatchers.IO) { runCatching { downloadAiModel(root, ask.model, listener) } }
        aiJobs.remove(model)
        aiStops.remove(model)
        result.onSuccess { then?.invoke() }.onFailure { error ->
            if (stop.get()) say("Download stopped. It goes on from here next time.") else show(error)
        }
    }
}

fun EditorModel.declineAIModel() {
    aiAsks.remove(this)
    aiWaiting.remove(this)
}

/** Stop the AI job or download under way; a stopped job changes nothing. */
fun EditorModel.stopAI() {
    aiStops[this]?.set(true)
}

// The tools

/** The clip's copy levels; null for a clip that is not a video. */
fun EditorModel.copyLevels(clip: String): CopyLevels? = reading("copyLevels:$clip", fallback = null) { it.copyLevels(clip) }

fun copyToolName(tool: CopyTool): String = when (tool) {
    CopyTool.ENHANCE -> "Enhance quality"
    CopyTool.DENOISE -> "Reduce image noise"
    CopyTool.DEFLICKER -> "Remove flicker"
    CopyTool.INTERPOLATE -> "Optical flow"
}

/**
 * Set the clip's Enhance quality, Reduce image noise, Remove flicker or
 * Optical flow level, making its copy first when the project lacks it.
 */
fun EditorModel.setCopyLevel(clip: String, tool: CopyTool, level: Long) {
    val needs = if (level > 0) listOfNotNull(copyToolModel(tool)) else emptyList()
    runAI(copyToolName(tool), clip, needs, { editor, progress ->
        editor.setCopyLevel(clip, tool, level, progress)
        0L
    })
}

/** The clip's light; null when it is not relit. */
fun EditorModel.relightOf(clip: String): ClipRelight? = reading("relight:$clip", fallback = null) { it.relightOf(clip) }

/** Light the clip with `preset` at `strength`, or turn it off with "". */
fun EditorModel.relight(clip: String, preset: String, strength: Double) {
    val needs = if (preset.isEmpty()) emptyList() else listOf(AiModelKind.DEPTH)
    runAI("Relight", clip, needs, { editor, progress ->
        editor.relight(clip, preset, strength, "", 135.0, progress)
        0L
    })
}

/** The clip's Auto reframe; null when it is off. */
fun EditorModel.reframeOf(clip: String): ClipReframe? = reading("reframe:$clip", fallback = null) { it.reframeOf(clip) }

/** Cut the clip to `ratio` around its subject, or stop with "". */
fun EditorModel.reframe(clip: String, ratio: String, stability: Long = 2, speed: Long = 2) {
    val needs = if (ratio.isEmpty()) emptyList() else listOf(AiModelKind.DEPTH)
    runAI("Auto reframe", clip, needs, { editor, progress ->
        editor.reframe(clip, ratio, stability, speed, progress)
        0L
    })
}

/** Find the selected sound's beats and mark them. */
fun EditorModel.autoBeats() {
    val clip = selectedClip ?: return say("Select a sound first")
    runAI("Auto beats", clip, listOf(AiModelKind.BEATS), { editor, progress ->
        editor.autoBeats(clip, progress)
    }) { marked ->
        say(if (marked == 0L) "No new beats were found" else "Marked $marked beat${if (marked == 1L) "" else "s"}")
    }
}

// The shared pieces

/**
 * What an AI tool or a model's download is doing, with its share and a
 * Stop, in a white capsule at the top. The screen stays on meanwhile.
 */
@Composable
fun AIBanner(model: EditorModel, modifier: Modifier = Modifier) {
    val work = model.ai
    AnimatedVisibility(
        visible = work != null,
        modifier = modifier,
        enter = slideInVertically { -it } + fadeIn(),
        exit = slideOutVertically { -it } + fadeOut(),
    ) {
        val shown = work ?: return@AnimatedVisibility
        val view = LocalView.current
        DisposableEffect(view) {
            view.keepScreenOn = true
            onDispose { view.keepScreenOn = false }
        }
        Row(
            Modifier
                .padding(top = 8.dp)
                .semantics(mergeDescendants = true) {}
                .background(Color.White, CircleShape)
                .padding(horizontal = 14.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            CircularProgressIndicator(color = Color.Black, strokeWidth = 2.dp, modifier = Modifier.size(16.dp))
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                val percent = shown.fraction?.let { " ${(it * 100).roundToInt()}%" } ?: ""
                Text(
                    if (shown.tool == AI_DOWNLOAD) "Downloading the model$percent" else "${shown.tool}: ${shown.stage}$percent",
                    color = Color.Black,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                val share = shown.fraction
                if (share != null) {
                    Box(
                        Modifier
                            .padding(vertical = 3.dp)
                            .width(160.dp)
                            .height(4.dp)
                            .background(Color.Black.copy(alpha = 0.12f), CircleShape),
                    ) {
                        Box(
                            Modifier
                                .fillMaxWidth(share.toFloat().coerceIn(0f, 1f))
                                .fillMaxHeight()
                                .background(Palette.accent, CircleShape),
                        )
                    }
                }
            }
            Text(
                "Stop",
                color = Color.Black,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                modifier = Modifier
                    .clickable(onClick = model::stopAI)
                    .semantics { role = Role.Button },
            )
        }
    }
}

/** The download question for the model an AI tool waits for. */
@Composable
fun AIModelQuestion(model: EditorModel) {
    val ask = model.aiAsk ?: return
    AlertDialog(
        onDismissRequest = model::declineAIModel,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text("Download the model?") },
        text = { Text(ask.question) },
        confirmButton = {
            TextButton(onClick = model::acceptAIModel) { Text("Download", color = Palette.accent) }
        },
        dismissButton = {
            TextButton(onClick = model::declineAIModel) { Text("Not now", color = Palette.text) }
        },
    )
}
