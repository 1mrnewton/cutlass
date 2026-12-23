package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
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
import uniffi.cutlass_ffi_bindings.EditorException
import uniffi.cutlass_ffi_bindings.JobProgress

/** The clip being steadied and the share of its camera measured. */
data class Steadying(val clip: String, val fraction: Double)

/** Each open editor's Stabilize job, while one runs. */
private val steadyJobs = mutableStateMapOf<EditorModel, Steadying>()
private val steadyStops = HashMap<EditorModel, AtomicBoolean>()

/** Stabilize jobs outlive the panel, as the iPhone's do; they land on the main thread. */
private val steadyScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

/** The Stabilize job running, or null. */
val EditorModel.steadying: Steadying? get() = steadyJobs[this]

/** The clip's Stabilize level, 0 when off; null for a clip that is not a video. */
fun EditorModel.stableLevel(clip: String): Long? = reading("stableLevel:$clip", fallback = null) { it.stableLevel(clip) }

/**
 * Steady the clip at `level`, or stop at 0. A clip not yet measured is
 * measured off the main thread first; the level lands when it is done.
 */
fun EditorModel.stabilize(clip: String, level: Long) {
    // A long job, on a thread of its own, as the measuring may take minutes.
    val editor = offMain ?: return
    if (steadying != null) {
        say("Stabilize is already working")
        return
    }
    pause()
    val model = this
    val stop = AtomicBoolean(false)
    steadyJobs[model] = Steadying(clip, 0.0)
    steadyStops[model] = stop
    // Rust calls this from its own threads.
    val listener = object : JobProgress {
        @Volatile private var shown = 0f

        override fun fraction(done: Float): Boolean {
            if (done - shown >= 0.005f || done >= 1f) {
                shown = done
                steadyScope.launch {
                    steadyJobs[model]?.let { steadyJobs[model] = it.copy(fraction = done.toDouble()) }
                }
            }
            return !stop.get()
        }
    }
    steadyScope.launch {
        val result = withContext(Dispatchers.Default) {
            runCatching {
                editor.stabilize(clip, level, listener)
                saveJob(editor)
            }
        }
        steadyJobs.remove(model)
        steadyStops.remove(model)
        result.onSuccess {
            // Read the project again: the edit was made off this thread.
            edit(save = false) {}
            if (level > 0) say("Stabilized")
        }.onFailure { error ->
            val cause = error.rustError
            if (cause is EditorException.Failed && cause.message == "stopped") return@onFailure
            show(error)
        }
    }
}

/** The editor screen left: stop its measuring. */
internal fun EditorModel.leaveSteady() {
    steadyStops.remove(this)?.set(true)
    steadyJobs.remove(this)
}

fun EditorModel.stopStabilize() {
    steadyStops[this]?.set(true)
}

private val stableLevels = listOf(0L to "Off", 1L to "Least crop", 2L to "Recommended", 3L to "Most stable")

/**
 * Stabilize: Off, or how steady to hold the clip, from cutting the
 * picture least to steadiest. The first time a clip is steadied Rust
 * measures how its camera moved, which shows here with a Stop.
 */
@Composable
fun StabilizePanel(model: EditorModel, clip: String, done: () -> Unit) {
    val work = model.steadying
    val level = model.stableLevel(clip)
    // The screen stays on while the camera is measured.
    val view = LocalView.current
    DisposableEffect(view, work != null) {
        val measuring = work != null
        if (measuring) view.keepScreenOn = true
        onDispose { if (measuring) view.keepScreenOn = false }
    }
    PanelFrame(title = "Stabilize", close = done) {
        Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
            when {
                level == null -> Text(
                    "Only a video clip can be steadied",
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.6f),
                    modifier = Modifier.fillMaxWidth(),
                    textAlign = TextAlign.Center,
                )
                work != null && work.clip == clip -> Column(
                    Modifier.fillMaxWidth(),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        "Measuring the camera… ${(work.fraction * 100).roundToInt()}%",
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
                    Text(
                        "Stop",
                        fontSize = 13.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = Color(0xFFFF453A),
                        modifier = Modifier
                            .clickable { model.stopStabilize() }
                            .semantics { role = Role.Button }
                            .padding(horizontal = 12.dp, vertical = 4.dp),
                    )
                }
                else -> Row(
                    Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    for ((value, name) in stableLevels) {
                        val chosen = level == value
                        val shape = RoundedCornerShape(8.dp)
                        Box(
                            Modifier
                                .weight(1f)
                                .heightIn(min = 36.dp)
                                .background(if (chosen) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), shape)
                                .border(1.dp, if (chosen) Palette.accent else Color.Transparent, shape)
                                .clickable { if (!chosen) model.stabilize(clip, value) }
                                .semantics {
                                    role = Role.Button
                                    selected = chosen
                                },
                            contentAlignment = Alignment.Center,
                        ) {
                            Text(
                                name,
                                fontSize = 13.sp,
                                fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
                                maxLines = 1,
                                overflow = TextOverflow.Visible,
                                softWrap = false,
                                modifier = Modifier.padding(horizontal = 2.dp),
                            )
                        }
                    }
                }
            }
        }
    }
}
