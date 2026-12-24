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
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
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
import uniffi.cutlass_ffi_bindings.ClipFlicker
import uniffi.cutlass_ffi_bindings.AiModelKind
import uniffi.cutlass_ffi_bindings.AiProgress
import uniffi.cutlass_ffi_bindings.ClipReframe
import uniffi.cutlass_ffi_bindings.EditorException
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.aiModelQuestion
import uniffi.cutlass_ffi_bindings.aiModelReady
import uniffi.cutlass_ffi_bindings.downloadAiModel

/** What an AI tool is doing now: which tool, on which clip, the step Rust named and how far it is. */
data class AIWork(val tool: String, val clip: String, val stage: String, val fraction: Double? = null) {
    /** The step in words, without its share. */
    val words: String get() = if (tool == AI_DOWNLOAD) "Downloading the model" else "$tool: $stage"
}

/** A model the tool waiting needs, asked about before it downloads. */
data class AIAsk(val model: AiModelKind, val question: String)

/** How the last AI job went, for the bench: its tool, how long it took, and whether it landed. */
data class AITook(val tool: String, val millis: Long, val landed: Boolean)

/** The tool name a download shows. */
const val AI_DOWNLOAD = "Download"

/** What the banner calls the sweep that cleans sounds again. */
const val AI_SWEEP = "Cleaning sound"

/** Each open editor's AI job or download, while one runs, and its question. */
internal val aiJobs = mutableStateMapOf<EditorModel, AIWork>()
private val aiAsks = mutableStateMapOf<EditorModel, AIAsk>()
private val aiWaiting = HashMap<EditorModel, () -> Unit>()
private val aiStops = HashMap<EditorModel, AtomicBoolean>()

/** The editors being asked what a voice sweep is due to make. */
private val aiSweepAsking = HashSet<EditorModel>()

/** AI jobs outlive their panels, as the iPhone's do; they land on the main thread. */
private val aiScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

/** This phone and its system version, as the GPU check keys its answer. */
val aiDeviceName: String get() = "${Build.MANUFACTURER} ${Build.MODEL} Android ${Build.VERSION.RELEASE}"

/** The AI job or download running, or null. */
val EditorModel.ai: AIWork? get() = aiJobs[this]

/** The model download waiting for an answer, or null. */
val EditorModel.aiAsk: AIAsk? get() = aiAsks[this]

/** How the last AI job went, taken once. */
fun EditorModel.takeAITook(): AITook? = aiTook.also { aiTook = null }

/** The editor screen left: stop its job or download, and forget its question and what waited for an answer. */
internal fun EditorModel.leaveAI() {
    aiStops.remove(this)?.set(true)
    aiJobs.remove(this)
    aiAsks.remove(this)
    aiWaiting.remove(this)
    aiSweepAsking.remove(this)
}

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
                saveJob(editor)
                answer
            }
        }
        aiJobs.remove(model)
        aiStops.remove(model)
        model.aiTook = AITook(tool, SystemClock.elapsedRealtime() - started, result.isSuccess)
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

/**
 * After an edit, make the cleaned sounds that went missing, in the
 * background with the banner's progress and Stop: a cleaned clip was
 * trimmed longer, or its setting came from another device. Rust says what
 * is due and leaves what failed or was stopped. Nothing is downloaded for
 * it: without the voice model it waits for the export or the clip's own
 * panel, which ask.
 */
fun EditorModel.sweepVoices() {
    val editor = offMain ?: return
    val model = this
    if (ai != null || aiAsk != null || model in aiSweepAsking) return
    val root = Places.root
    aiSweepAsking.add(model)
    aiScope.launch {
        // The look for the model is off the main thread too: Rust waits for
        // the save being written before it reads the Cutlass folder, and
        // this runs after every edit, each of which has just saved.
        val due = withContext(Dispatchers.Default) {
            if (!aiModelReady(root, AiModelKind.VOICE)) return@withContext 0u
            runCatching { editor.voiceSweepDue(false) }.getOrDefault(0u)
        }
        aiSweepAsking.remove(model)
        if (due == 0u || closed || ai != null || aiAsk != null || exporting) return@launch
        val stop = AtomicBoolean(false)
        aiJobs[model] = AIWork(AI_SWEEP, "", "Starting")
        aiStops[model] = stop
        val listener = AIListener(model, stop)
        val swept = withContext(Dispatchers.Default) { runCatching { editor.sweepVoices(false, listener) } }
        aiJobs.remove(model)
        aiStops.remove(model)
        swept.onSuccess {
            // Read the project again, so each panel sees its sound made.
            reload()
        }.onFailure { error ->
            if (stop.get()) return@onFailure
            val cause = error.rustError
            if (cause is EditorException.Failed && cause.message == "stopped") return@onFailure
            show(error)
        }
    }
}

/** Download the model asked about, then run the tool that waited: after the export, when one has the editor by then. */
fun EditorModel.acceptAIModel() = acceptAIModel(::downloadAiModel)

/** [acceptAIModel] with the download given, for a test. */
internal fun EditorModel.acceptAIModel(download: (String, AiModelKind, AiProgress) -> Unit) {
    val ask = aiAsks.remove(this) ?: return
    val then = aiWaiting.remove(this)
    val model = this
    val stop = AtomicBoolean(false)
    aiJobs[model] = AIWork(AI_DOWNLOAD, "", "Downloading", 0.0)
    aiStops[model] = stop
    val listener = AIListener(model, stop)
    val root = Places.root
    aiScope.launch {
        val result = withContext(Dispatchers.IO) { runCatching { download(root, ask.model, listener) } }
        aiJobs.remove(model)
        aiStops.remove(model)
        result.onSuccess { then?.let(::onceFree) }.onFailure { error ->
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

/**
 * The clip's Remove flicker: its level, 0 or 1, and whether its other
 * enhancements were made on a computer; null for a clip that is not a video.
 */
fun EditorModel.flickerOf(clip: String): ClipFlicker? = reading("flicker:$clip", fallback = null) { it.flickerOf(clip) }

/** Turn Remove flicker on (1) or off (0), making the clip's copy first when the project lacks it. */
fun EditorModel.setDeflicker(clip: String, level: Long) {
    runAI("Remove flicker", clip, emptyList(), { editor, progress ->
        editor.setDeflicker(clip, level, progress)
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
    Spoken(work?.words, modifier) {
        AnimatedVisibility(
            visible = work != null,
            enter = slideInVertically { -it } + fadeIn(),
            exit = slideOutVertically { -it } + fadeOut(),
        ) {
            val shown = work ?: return@AnimatedVisibility
            KeepScreenOn()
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
                // Measured after Stop, so long or large words never take its room.
                Column(Modifier.weight(1f, fill = false), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    val percent = shown.fraction?.let { " ${(it * 100).roundToInt()}%" } ?: ""
                    Text(
                        "${shown.words}$percent",
                        color = Color.Black,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.shareOnly(shown.fraction),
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
                                    .background(Color.Black, CircleShape),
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
