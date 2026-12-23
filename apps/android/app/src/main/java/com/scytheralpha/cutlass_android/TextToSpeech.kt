package com.scytheralpha.cutlass_android

import android.media.AudioManager
import android.media.MediaPlayer
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.EditorException
import uniffi.cutlass_ffi_bindings.VoiceCard
import uniffi.cutlass_ffi_bindings.VoiceChoice
import uniffi.cutlass_ffi_bindings.VoiceProgress
import uniffi.cutlass_ffi_bindings.VoiceStage
import uniffi.cutlass_ffi_bindings.downloadVoiceModel
import uniffi.cutlass_ffi_bindings.releaseVoice
import uniffi.cutlass_ffi_bindings.speechSpeeds
import uniffi.cutlass_ffi_bindings.setVoiceChoice
import uniffi.cutlass_ffi_bindings.voiceChoice
import uniffi.cutlass_ffi_bindings.voiceModel
import uniffi.cutlass_ffi_bindings.voiceSample
import uniffi.cutlass_ffi_bindings.voices

/**
 * One step of Text to speech: the model's download, or the speech being
 * made, with the line being said and how far it is.
 */
data class VoiceWork(
    val stage: VoiceStage,
    val line: Int = 0,
    val lines: Int = 0,
    val fraction: Double = 0.0,
    /** A sample to hear, not speech for the timeline. */
    val sample: Boolean = false,
) {
    /** The step in words. */
    val title: String
        get() = when (stage) {
            VoiceStage.DOWNLOADING -> "Downloading the voice model"
            VoiceStage.LOADING -> "Loading the voice model"
            VoiceStage.SPEAKING -> when {
                sample -> "Making the sample"
                lines > 1 -> "Making line $line of $lines"
                else -> "Making the speech"
            }
        }

    /** The step as a screen reader hears it once: [title] without its line, as a caption's line takes a second or two. */
    val spoken: String get() = if (stage == VoiceStage.SPEAKING && lines > 1) "Making the speech" else title

    /** The step has a share done to show. */
    val measured: Boolean get() = stage == VoiceStage.DOWNLOADING || stage == VoiceStage.SPEAKING
}

/** What Text to speech waits to do once the voice model is on the phone. */
sealed interface VoiceJob {
    /** Say this clip and place the sound. */
    data class Make(val clip: String) : VoiceJob

    /** Say a few words in the picked voice and play them. */
    data object Sample : VoiceJob
}

/** The question before the voice model's download, and the job behind it. */
data class VoiceAsk(val question: String, val job: VoiceJob)

/**
 * What the picker holds for one open editor: the voice and speed picked
 * last, as the settings keep them from one launch to the next.
 */
internal class VoicePick {
    private val kept = voiceChoice(Places.root)
    var voice by mutableStateOf(kept.voice)
    var speed by mutableStateOf(kept.speed)

    /** Keep the voice and speed picked for the next launch. */
    fun keep() {
        if (voice.isNotEmpty()) runCatching { setVoiceChoice(Places.root, VoiceChoice(voice, speed)) }
    }
}

/** Each open editor's Text to speech job, question and picks. */
internal val voiceJobs = mutableStateMapOf<EditorModel, VoiceWork>()
private val voiceAsks = mutableStateMapOf<EditorModel, VoiceAsk>()
private val voiceStops = HashMap<EditorModel, AtomicBoolean>()

/** Plays a voice's sample. */
private var voicePlayer: MediaPlayer? = null

/** Held for the few seconds of a sample, so music pauses for it and comes back. */
private val sampleSound by lazy {
    PlaySound(Places.app, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) { stopSample() }
}

/** Jobs outlive the panel, as the iPhone's do; they land on the main thread. */
private val voiceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

/** The Text to speech job running, or null. */
val EditorModel.voiceWork: VoiceWork? get() = voiceJobs[this]

/** The download question waiting for an answer, or null. */
val EditorModel.voiceAsk: VoiceAsk? get() = voiceAsks[this]

/** The editor screen left: stop its speech or download, and forget its question. */
internal fun EditorModel.leaveVoice() {
    voiceStops.remove(this)?.set(true)
    voiceJobs.remove(this)
    voiceAsks.remove(this)
}

/**
 * How many lines Text to speech would say for `clip`: one for a text
 * clip, one per caption on a caption's list, none without words.
 */
fun EditorModel.speechLineCount(clip: String): Int =
    reading("speechLineCount:$clip", fallback = 0) { it.speechLineCount(clip).toInt() }

/**
 * Say `clip`'s words in the picked voice and place the sound under them,
 * asking for the voice model first when it is not on the phone.
 */
fun EditorModel.makeSpeech(clip: String) = startVoice(VoiceJob.Make(clip))

/** Say a few words in the picked voice and play them. */
fun EditorModel.sampleVoice() = startVoice(VoiceJob.Sample)

private fun EditorModel.startVoice(job: VoiceJob) {
    if (voiceWork != null) {
        say("Text to speech is already working")
        return
    }
    pause()
    stopSample()
    val asked = voiceModel(Places.root, Places.memory)
    if (asked.refusal.isNotEmpty()) {
        say(asked.refusal)
        return
    }
    if (!asked.ready) {
        voiceAsks[this] = VoiceAsk(asked.question, job)
        return
    }
    runVoice(job)
}

/** Not now: nothing downloads and nothing is said. */
fun EditorModel.declineVoiceModel() {
    voiceAsks.remove(this)
}

/** Download the voice model with its voices, then do the job that waited for it. */
fun EditorModel.acceptVoiceModel() {
    val ask = voiceAsks.remove(this) ?: return
    val model = this
    val stop = AtomicBoolean(false)
    voiceJobs[model] = VoiceWork(VoiceStage.DOWNLOADING, sample = ask.job == VoiceJob.Sample)
    voiceStops[model] = stop
    val listener = listener(model, stop)
    voiceScope.launch {
        val result = withContext(Dispatchers.IO) {
            runCatching { downloadVoiceModel(Places.root, Places.memory, listener) }
        }
        voiceJobs.remove(model)
        voiceStops.remove(model)
        result.onSuccess { runVoice(ask.job) }.onFailure { error ->
            if (stop.get()) say("Download stopped. It goes on from here next time.") else show(error)
        }
    }
}

/** Stop the download or the speech. A stopped download keeps what came in. */
fun EditorModel.stopVoice() {
    voiceStops[this]?.set(true)
}

/**
 * The panel closed: stop a sample that plays and give the model's memory
 * back. A job under way keeps the model until it is done.
 */
fun EditorModel.closeVoice() {
    stopSample()
    if (voiceWork == null) releaseVoice()
}

private fun stopSample() {
    voicePlayer?.let { player ->
        runCatching { player.stop() }
        player.release()
        sampleSound.giveBack()
    }
    voicePlayer = null
}

private fun EditorModel.runVoice(job: VoiceJob) {
    // A long job, on a thread of its own: the editor stays free while the model speaks.
    val editor = offMain ?: return
    val model = this
    val voice = voicePick.voice
    val speed = voicePick.speed
    val stop = AtomicBoolean(false)
    voiceJobs[model] = VoiceWork(VoiceStage.LOADING, sample = job == VoiceJob.Sample)
    voiceStops[model] = stop
    val listener = listener(model, stop)
    voiceScope.launch {
        val result = withContext(Dispatchers.Default) {
            runCatching {
                when (job) {
                    is VoiceJob.Make -> {
                        val lines = editor.speak(job.clip, Places.memory, voice, speed, listener).toInt()
                        saveJob(editor)
                        lines to null
                    }
                    VoiceJob.Sample -> 0 to voiceSample(Places.root, Places.memory, voice, speed, listener)
                }
            }
        }
        voiceJobs.remove(model)
        voiceStops.remove(model)
        result.onSuccess { (lines, sample) ->
            if (sample != null) {
                playSample(sample)
            } else {
                // Read the project again: the edit was made off this thread.
                edit(save = false) {}
                say(if (lines == 1) "The speech is on the timeline" else "$lines lines of speech are on the timeline")
            }
        }.onFailure { error ->
            val cause = error.rustError
            if (cause is EditorException.Failed && cause.message == "stopped") return@onFailure
            show(error)
        }
    }
}

internal fun EditorModel.playSample(sample: String) {
    stopSample()
    if (!sampleSound.take()) {
        say(PlaySound.REFUSED)
        return
    }
    val player = MediaPlayer()
    voicePlayer = player
    runCatching {
        player.setDataSource(sample)
        player.prepare()
        player.setOnCompletionListener { if (voicePlayer === it) stopSample() }
        player.start()
    }.onFailure {
        stopSample()
        say("The sample could not be played")
    }
}

/** Rust calls this from its own threads. */
private fun listener(model: EditorModel, stop: AtomicBoolean): VoiceProgress = object : VoiceProgress {
    @Volatile private var shown = 0f

    override fun stage(stage: VoiceStage, line: UInt, lines: UInt) {
        shown = 0f
        voiceScope.launch {
            voiceJobs[model]?.let { now ->
                voiceJobs[model] = now.copy(
                    stage = stage,
                    line = line.toInt(),
                    lines = lines.toInt(),
                    fraction = if (stage == VoiceStage.SPEAKING) now.fraction else 0.0,
                )
            }
        }
    }

    override fun fraction(done: Float) {
        if (abs(done - shown) >= 0.005f || done >= 1f) {
            shown = done
            voiceScope.launch {
                voiceJobs[model]?.let { voiceJobs[model] = it.copy(fraction = done.toDouble()) }
            }
        }
    }

    override fun stopped(): Boolean = stop.get()
}

private val speeds = speechSpeeds()

/**
 * Text to speech: a voice with a sample to hear, a speed, and Make, which
 * says the clip's words (every caption on a caption's list) on this phone
 * and places the sound under them as one undo step. The first time, the
 * voice model downloads after its question. A phone with too little
 * memory is told so and offered nothing. The voice and speed picked are
 * kept for the next launch.
 */
@Composable
fun TextToSpeechPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val work = model.voiceWork
    val lines = model.speechLineCount(clip)
    val pick = model.voicePick
    val voiceList: List<VoiceCard> = remember { voices() }
    val refusal = remember { voiceModel(Places.root, Places.memory).refusal }
    val picked = pick.voice.ifEmpty { voiceList.firstOrNull()?.id.orEmpty() }
    // The screen stays on while the model downloads or speaks.
    val view = LocalView.current
    DisposableEffect(view, work != null) {
        val busy = work != null
        if (busy) view.keepScreenOn = true
        onDispose { if (busy) view.keepScreenOn = false }
    }
    PanelFrame(title = "Text to speech", close = {
        model.closeVoice()
        done()
    }) {
        Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            when {
                refusal.isNotEmpty() -> Text(refusal, fontSize = 13.sp, color = Palette.muted)
                lines == 0 -> Text("This clip has no words to say.", fontSize = 13.sp, color = Palette.muted)
                work != null -> Working(model, work)
                else -> {
                    Text(
                        if (lines > 1) {
                            "Says every caption on this list, each from its own start, on audio rows under them."
                        } else {
                            "Says this clip's words from its start, on an audio row under it."
                        },
                        fontSize = 13.sp,
                        color = Palette.muted,
                    )
                    VoiceRow(voiceList, picked) {
                        pick.voice = it
                        pick.keep()
                    }
                    SpeedRow(pick.speed, set = { pick.speed = it }, settled = pick::keep)
                    Actions(model, clip, lines)
                }
            }
        }
    }
    model.voiceAsk?.let { ask ->
        AlertDialog(
            onDismissRequest = model::declineVoiceModel,
            containerColor = Palette.panel,
            titleContentColor = Palette.text,
            textContentColor = Palette.muted,
            title = { Text("Download the voice model?") },
            text = { Text(ask.question) },
            confirmButton = {
                TextButton(onClick = model::acceptVoiceModel) { Text("Download", color = Palette.accent) }
            },
            dismissButton = {
                TextButton(onClick = model::declineVoiceModel) { Text("Not now", color = Palette.text) }
            },
        )
    }
}

@Composable
private fun VoiceRow(voiceList: List<VoiceCard>, picked: String, pick: (String) -> Unit) {
    Row(
        Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        for (voice in voiceList) {
            val chosen = voice.id == picked
            val shape = RoundedCornerShape(8.dp)
            val kind = "${voice.accent} ${voice.kind.lowercase(Locale.ROOT)}"
            Column(
                Modifier
                    .heightIn(min = 44.dp)
                    .background(if (chosen) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), shape)
                    .border(1.dp, if (chosen) Palette.accent else Color.Transparent, shape)
                    .clickable { pick(voice.id) }
                    .semantics(mergeDescendants = true) {
                        role = Role.Button
                        selected = chosen
                        contentDescription = "${voice.name}, $kind"
                    }
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(2.dp, Alignment.CenterVertically),
            ) {
                Text(
                    voice.name,
                    fontSize = 13.sp,
                    fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
                    maxLines = 1,
                )
                Text(kind, fontSize = 11.sp, color = Palette.muted, maxLines = 1)
            }
        }
    }
}

@Composable
private fun SpeedRow(speed: Float, set: (Float) -> Unit, settled: () -> Unit) {
    val shown = String.format(Locale.ROOT, "%.1fx", speed)
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text("Speed", fontSize = 13.sp, color = Palette.muted)
        Slider(
            value = speed,
            onValueChange = { set((it * 10).roundToInt() / 10f) },
            onValueChangeFinished = settled,
            valueRange = speeds.slowest..speeds.fastest,
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Palette.white(0.3),
            ),
            modifier = Modifier
                .weight(1f)
                .semantics {
                    contentDescription = "Speed"
                    stateDescription = shown
                },
        )
        Text(shown, style = TextStyle(fontSize = 13.sp, fontFeatureSettings = "tnum"), modifier = Modifier.width(40.dp))
    }
}

@Composable
private fun Actions(model: EditorModel, clip: String, lines: Int) {
    val shape = RoundedCornerShape(8.dp)
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        Box(
            Modifier
                .weight(1f)
                .heightIn(min = 40.dp)
                .background(Palette.white(0.18), shape)
                .clickable { model.sampleVoice() }
                .semantics { role = Role.Button },
            contentAlignment = Alignment.Center,
        ) { Text("Preview", fontSize = 13.sp, fontWeight = FontWeight.Medium) }
        Box(
            Modifier
                .weight(1f)
                .heightIn(min = 40.dp)
                .background(Palette.button, shape)
                .clickable { model.makeSpeech(clip) }
                .semantics { role = Role.Button },
            contentAlignment = Alignment.Center,
        ) {
            Text(
                if (lines > 1) "Make $lines lines" else "Make",
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                color = Palette.buttonInk,
            )
        }
    }
}

@Composable
private fun Working(model: EditorModel, work: VoiceWork) {
    Column(
        Modifier.fillMaxWidth(),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (work.measured) {
            Text(
                "${work.title}… ${(work.fraction * 100).roundToInt()}%",
                style = TextStyle(fontSize = 13.sp, fontFeatureSettings = "tnum"),
            )
            LinearProgressIndicator(
                progress = { work.fraction.toFloat() },
                color = Palette.accent,
                trackColor = Palette.white(0.3),
                strokeCap = StrokeCap.Round,
                gapSize = 0.dp,
                drawStopIndicator = {},
                modifier = Modifier.fillMaxWidth(),
            )
        } else {
            Text("${work.title}…", fontSize = 13.sp)
            CircularProgressIndicator(color = Color.White, strokeWidth = 2.dp, modifier = Modifier.size(18.dp))
        }
        Text(
            "Stop",
            fontSize = 13.sp,
            fontWeight = FontWeight.SemiBold,
            color = Color(0xFFFF453A),
            modifier = Modifier
                .clickable { model.stopVoice() }
                .semantics { role = Role.Button }
                .padding(horizontal = 12.dp, vertical = 4.dp),
        )
    }
}

/**
 * What Text to speech is doing, with a Stop, in a white capsule at the
 * top while its panel is closed. The screen stays on meanwhile.
 */
@Composable
fun VoiceBanner(model: EditorModel, hidden: Boolean, modifier: Modifier = Modifier) {
    val work = model.voiceWork
    Spoken(work?.takeIf { !hidden }?.spoken, modifier) {
        AnimatedVisibility(
            visible = work != null && !hidden,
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
                // Measured after Stop, so long or large words never take its room.
                Column(Modifier.weight(1f, fill = false), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        shown.title,
                        color = Color.Black,
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.shareOnly(shown.fraction.takeIf { shown.measured }),
                    )
                    if (shown.measured) {
                        Box(
                            Modifier
                                .padding(vertical = 3.dp)
                                .width(160.dp)
                                .height(4.dp)
                                .background(Color.Black.copy(alpha = 0.12f), CircleShape),
                        ) {
                            Box(
                                Modifier
                                    .fillMaxWidth(shown.fraction.toFloat().coerceIn(0f, 1f))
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
                        .clickable(onClick = model::stopVoice)
                        .semantics { role = Role.Button },
                )
            }
        }
    }
}
