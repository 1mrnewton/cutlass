package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.AiModelKind
import uniffi.cutlass_ffi_bindings.ClipSoundSettings
import uniffi.cutlass_ffi_bindings.ClipVoiceTools
import uniffi.cutlass_ffi_bindings.FillSide
import uniffi.cutlass_ffi_bindings.VoiceEffect
import uniffi.cutlass_ffi_bindings.enhanceVoiceDefault
import uniffi.cutlass_ffi_bindings.normalizeTargets
import uniffi.cutlass_ffi_bindings.voiceCharacters
import uniffi.cutlass_ffi_bindings.voiceFilters

/** The clip's own sound settings: its normalize, filled side and voice; null for a clip that holds no sound. */
fun EditorModel.soundOf(clip: String): ClipSoundSettings? = reading("sound:$clip", fallback = null) { it.clipSound(clip) }

/** The clip's Reduce noise, Enhance voice and Isolate voice; null for a clip with no sound of its own. */
fun EditorModel.voiceToolsOf(clip: String): ClipVoiceTools? =
    reading("voiceTools:$clip", fallback = null) { it.voiceToolsOf(clip) }

/** Bring the clip to `target` LUFS, measuring it first with the banner and a Stop, or take its normalize off with null. */
fun EditorModel.normalize(clip: String, target: Double?) {
    if (target == null) {
        edit { it.clearNormalize(clip) }
        return
    }
    runAI("Normalize", clip, emptyList(), { editor, progress ->
        editor.normalize(clip, target, progress)
        0L
    })
}

/** Play one side of the clip in both ears, or each where it is. */
fun EditorModel.setFillChannel(clip: String, side: FillSide?) = edit { it.setFillChannel(clip, side) }

/** Change the clip's voice, or give it its own back with null. */
fun EditorModel.setVoice(clip: String, voice: String?, amount: Double = 1.0) = edit { it.setVoice(clip, voice, amount) }

/**
 * Turn Reduce noise and Enhance voice on or off for the clip. Turning one
 * on makes the clip's cleaned sound first, after the voice model's
 * download the first time.
 */
fun EditorModel.cleanVoice(tool: String, clip: String, reduceNoise: Boolean, enhance: Double?) {
    val needs = if (reduceNoise || enhance != null) listOf(AiModelKind.VOICE) else emptyList()
    runAI(tool, clip, needs, { editor, progress ->
        editor.cleanVoice(clip, reduceNoise, enhance, progress)
        0L
    })
}

/** Put the clip's voice, and the rest when kept, on clips of their own. */
fun EditorModel.isolateVoice(clip: String, keepRest: Boolean) {
    runAI("Isolate voice", clip, listOf(AiModelKind.VOICE), { editor, progress ->
        editor.isolateVoice(clip, keepRest, progress)
        0L
    }) {
        say(if (keepRest) "The voice and the rest are on their own clips" else "The voice is on its own clip")
    }
}

/** Said in a sound panel for a clip the tool cannot change. */
@Composable
private fun NoSound(text: String = "This clip has no sound of its own") {
    Text(
        text,
        fontSize = 13.sp,
        color = Color.White.copy(alpha = 0.6f),
        textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth(),
    )
}

/** A line under a panel's control that says what it does or did. */
@Composable
private fun SoundNote(text: String) {
    Text(
        text,
        fontSize = 12.sp,
        color = Color.White.copy(alpha = 0.6f),
        textAlign = TextAlign.Center,
        modifier = Modifier.fillMaxWidth(),
    )
}

/** A named slider with its value at the end, sent when the finger lifts. */
@Composable
private fun SoundSlider(
    name: String,
    value: Double,
    range: ClosedFloatingPointRange<Float>,
    shown: String,
    change: (Double) -> Unit,
    send: () -> Unit,
) {
    Row(
        Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(name, fontSize = 13.sp, color = Color.White.copy(alpha = 0.7f), modifier = Modifier.width(64.dp))
        Slider(
            value = value.toFloat(),
            onValueChange = { change(it.toDouble()) },
            onValueChangeFinished = send,
            valueRange = range,
            colors = SliderDefaults.colors(
                thumbColor = Palette.accent,
                activeTrackColor = Palette.accent,
                inactiveTrackColor = Palette.white(0.3),
            ),
            modifier = Modifier
                .weight(1f)
                .semantics {
                    contentDescription = name
                    stateDescription = shown
                },
        )
        Text(
            shown,
            style = TextStyle(fontSize = 13.sp, fontFeatureSettings = "tnum"),
            textAlign = TextAlign.End,
            modifier = Modifier.width(40.dp),
        )
    }
}

private val targets by lazy { normalizeTargets() }

private fun number(value: Double): String =
    if (value == Math.rint(value)) value.toLong().toString() else String.format(Locale.US, "%.1f", value)

/**
 * Normalize: bring the clip to one loudness. A target measures the clip,
 * which shows here with a Stop; Off plays it as recorded.
 */
@Composable
fun NormalizePanel(model: EditorModel, clip: String, done: () -> Unit) {
    val sound = model.soundOf(clip)
    val work = model.ai?.takeIf { it.clip == clip }
    PanelFrame(title = "Normalize", close = done) {
        when {
            work != null -> AIProgressRow(model, work)
            sound == null -> NoSound("This clip holds no sound")
            else -> {
                val choices = listOf<Pair<Double?, String>>(null to "Off") + targets.map { it to "${number(it)} LUFS" }
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    for ((target, name) in choices) {
                        AIChoice(name, sound.normalizeTarget == target, Modifier.weight(1f)) {
                            model.normalize(clip, target)
                        }
                    }
                }
                SoundNote(
                    if (sound.normalizeTarget == null) {
                        "Pick how loud the clip plays. −14 suits online video."
                    } else {
                        String.format(Locale.US, "Gain %+.1f dB", sound.normalizeGainDb)
                    },
                )
            }
        }
    }
}

/** Fill channel: one side of the clip's sound in both ears, for a microphone recorded on one side only. */
@Composable
fun FillChannelPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val sound = model.soundOf(clip)
    PanelFrame(title = "Fill channel", close = done) {
        if (sound == null) {
            NoSound("This clip holds no sound")
            return@PanelFrame
        }
        val choices = listOf<Pair<FillSide?, String>>(null to "Off", FillSide.LEFT to "Left", FillSide.RIGHT to "Right")
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            for ((side, name) in choices) {
                AIChoice(name, sound.fill == side, Modifier.weight(1f)) { model.setFillChannel(clip, side) }
            }
        }
        SoundNote("Plays the side you pick in both ears.")
    }
}

private val filterVoices by lazy { listOf(VoiceEffect("", "None")) + voiceFilters() }
private val characterVoices by lazy { voiceCharacters() }

/**
 * Voice changer: a filter or a character on the clip's sound, and how much
 * of it. Tap one and play; no model is needed.
 */
@Composable
fun VoiceChangerPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val sound = model.soundOf(clip)
    var amount by remember { mutableDoubleStateOf(1.0) }
    LaunchedEffect(sound?.voiceAmount) { sound?.voiceAmount?.let { amount = it } }
    PanelFrame(title = "Voice changer", close = done) {
        when {
            sound == null -> NoSound("This clip holds no sound")
            !sound.takesVoice -> NoSound("Change the voice on the clips inside this one")
            else -> {
                VoiceRow("Filters", filterVoices, sound.voice ?: "") { model.setVoice(clip, it.ifEmpty { null }, amount) }
                VoiceRow("Characters", characterVoices, sound.voice ?: "") { model.setVoice(clip, it, amount) }
                val voice = sound.voice
                if (voice != null) {
                    SoundSlider(
                        "Amount",
                        amount,
                        0.05f..1f,
                        "${(amount * 100).roundToInt()}%",
                        change = { amount = it },
                        send = { model.setVoice(clip, voice, amount) },
                    )
                }
            }
        }
    }
}

@Composable
private fun VoiceRow(title: String, voices: List<VoiceEffect>, chosen: String, pick: (String) -> Unit) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        RowName(title)
        Row(
            Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            for (voice in voices) {
                AIChoice(voice.name, chosen == voice.id, Modifier.widthIn(min = 56.dp)) { pick(voice.id) }
            }
        }
    }
}

/**
 * What the two cleaning panels share: the job or download under way, a
 * clip with no sound of its own, and a sound that must be made again.
 */
@Composable
private fun CleanVoiceFrame(
    model: EditorModel,
    clip: String,
    title: String,
    note: String,
    done: () -> Unit,
    controls: @Composable (ClipVoiceTools) -> Unit,
) {
    val tools = model.voiceToolsOf(clip)
    val work = model.aiCleaning(clip)
    PanelFrame(title = title, close = done) {
        when {
            work != null -> AIProgressRow(model, work)
            tools == null -> NoSound()
            else -> {
                controls(tools)
                if ((tools.reduceNoise || tools.enhance != null) && !tools.made) {
                    // The sweep cleans a changed clip again by itself; this
                    // is for a sweep that failed, was stopped, or waits for
                    // the model. The clip plays its file meanwhile.
                    SoundButton("Clean again", Modifier.widthIn(min = 140.dp)) {
                        model.cleanVoice(title, clip, tools.reduceNoise, tools.enhance)
                    }
                    SoundNote("This clip's cleaned sound is not made yet.")
                } else {
                    SoundNote(note)
                }
            }
        }
    }
}

/** A plain button of a sound panel. */
@Composable
private fun SoundButton(name: String, modifier: Modifier, act: () -> Unit) {
    Box(
        modifier
            .heightIn(min = 36.dp)
            .background(Palette.white(0.18), RoundedCornerShape(8.dp))
            .clickable(onClick = act)
            .semantics { role = Role.Button },
        contentAlignment = Alignment.Center,
    ) {
        Text(name, fontSize = 13.sp, fontWeight = FontWeight.Normal, maxLines = 1, modifier = Modifier.padding(horizontal = 8.dp))
    }
}

/**
 * Reduce noise: hum, hiss and the room taken out of the clip's sound.
 * Turning it on cleans the clip, which shows here with a Stop.
 */
@Composable
fun ReduceNoisePanel(model: EditorModel, clip: String, done: () -> Unit) {
    CleanVoiceFrame(model, clip, "Reduce noise", "Takes hum, hiss and room noise out of the sound.", done) { tools ->
        AIChoices(listOf(false to "Off", true to "On"), tools.reduceNoise) {
            model.cleanVoice("Reduce noise", clip, it, tools.enhance)
        }
    }
}

/**
 * Enhance voice: the voice made fuller and clearer, and how strongly.
 * Turning it on, or moving the slider, cleans the clip again.
 */
@Composable
fun EnhanceVoicePanel(model: EditorModel, clip: String, done: () -> Unit) {
    var intensity by remember { mutableDoubleStateOf(enhanceVoiceDefault()) }
    CleanVoiceFrame(model, clip, "Enhance voice", "Makes a voice fuller and clearer.", done) { tools ->
        LaunchedEffect(tools.enhance) { tools.enhance?.let { intensity = it } }
        AIChoices(listOf(false to "Off", true to "On"), tools.enhance != null) { on ->
            model.cleanVoice("Enhance voice", clip, tools.reduceNoise, if (on) intensity else null)
        }
        if (tools.enhance != null) {
            SoundSlider(
                "Intensity",
                intensity,
                0f..100f,
                "${intensity.roundToInt()}",
                change = { intensity = Math.rint(it) },
                send = { model.cleanVoice("Enhance voice", clip, tools.reduceNoise, intensity) },
            )
        }
    }
}

/**
 * Isolate voice: the clip's voice on a clip of its own under it, alone or
 * with everything else on another. The clip itself goes silent, so nothing
 * is heard twice; undo brings it all back.
 */
@Composable
fun IsolateVoicePanel(model: EditorModel, clip: String, done: () -> Unit) {
    val tools = model.voiceToolsOf(clip)
    val work = model.aiFor(clip)
    PanelFrame(title = "Isolate voice", close = done) {
        when {
            work != null -> AIProgressRow(model, work)
            tools == null -> NoSound()
            tools.isolateRefusal.isNotEmpty() -> NoSound(tools.isolateRefusal.replaceFirstChar { it.uppercase() })
            else -> {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SoundButton("Voice only", Modifier.weight(1f)) { model.isolateVoice(clip, keepRest = false) }
                    SoundButton("Voice and the rest", Modifier.weight(1f)) { model.isolateVoice(clip, keepRest = true) }
                }
                SoundNote("Each lands on its own clip under this one, which goes silent.")
            }
        }
    }
}
