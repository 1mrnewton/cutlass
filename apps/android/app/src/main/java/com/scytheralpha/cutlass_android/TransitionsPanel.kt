package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.Locale
import uniffi.cutlass_ffi_bindings.Cut
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.TransitionChoice
import uniffi.cutlass_ffi_bindings.transitionCategories
import uniffi.cutlass_ffi_bindings.transitionChoices

/** Every transition that ships, and the tabs they sit under. */
private val transitionList: List<TransitionChoice> by lazy { transitionChoices() }
private val transitionTabs: List<String> by lazy { transitionCategories() }

/** The cuts between touching main clips, with their transitions. */
fun EditorModel.cuts(): List<Cut> = runCatching { editor?.cuts() }.getOrNull().orEmpty()

/** The cut the transitions panel edits. */
fun EditorModel.cut(): Cut? {
    val outgoing = selectedCut ?: return null
    return cuts().firstOrNull { it.outgoingId == outgoing }
}

/**
 * Put transition `id` on the selected cut, or take it off for null. The
 * panel plays the cut once the project reads back with it.
 */
fun EditorModel.setTransition(id: String?) {
    val outgoing = selectedCut ?: return
    pause()
    edit { if (id != null) it.setTransition(outgoing, id) else it.removeTransition(outgoing) }
}

fun EditorModel.setTransitionLength(us: Long) {
    val outgoing = selectedCut ?: return
    edit { it.setTransitionLength(outgoing, us) }
}

/** Put the selected cut's transition on every cut of the main row. */
fun EditorModel.transitionEverywhere() {
    val outgoing = selectedCut ?: return
    edit { it.transitionEverywhere(outgoing) }
    say("Applied to every cut")
}

/**
 * Transitions on one cut between main clips: a None tile, then every
 * transition looping its preview under its category's tab. A kept
 * transition shows its length below, and can go on every cut.
 */
@Composable
fun TransitionsPanel(model: EditorModel, done: () -> Unit) {
    val cut = remember(model.edits, model.selectedCut) { model.cut() }
    val kept = cut != null && cut.name.isNotEmpty()
    var category by remember {
        mutableStateOf(
            cut?.transition?.let { id -> transitionList.firstOrNull { it.id == id }?.category }
                ?: transitionTabs.firstOrNull().orEmpty(),
        )
    }
    var seconds by remember { mutableDoubleStateOf((cut?.durationUs ?: 0) / 1e6) }
    LaunchedEffect(cut?.durationUs) { cut?.durationUs?.let { seconds = it / 1e6 } }
    val shown = remember(category) { transitionList.filter { it.category == category } }
    // Set by a tap, so the cut plays once the edit has landed, whether the
    // edit ran at once or was queued.
    var playCut by remember { mutableStateOf(false) }
    LaunchedEffect(model.edits) {
        if (playCut) {
            playCut = false
            cut?.let { model.seek(maxOf(it.atUs - it.durationUs, 0)) }
        }
    }
    val pick = { id: String? ->
        playCut = true
        model.setTransition(id)
    }

    PanelFrame(title = "Transitions", close = done) {
        Row(
            Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            for (name in transitionTabs) {
                val on = name == category
                Text(
                    name.replaceFirstChar { it.uppercase() },
                    fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
                    color = if (on) Color.White else Color.White.copy(alpha = 0.5f),
                    modifier = Modifier
                        .clickable(role = Role.Tab) { category = name }
                        .semantics { selected = on }
                        .padding(vertical = 4.dp),
                )
            }
        }
        key(category) {
            LazyRow(
                Modifier
                    .fillMaxWidth()
                    .height(84.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                item(key = "none") {
                    TransitionTile(
                        name = "None",
                        description = "No transition",
                        chosen = !kept,
                        enabled = kept,
                        tap = { pick(null) },
                    ) {
                        Box(
                            Modifier
                                .size(60.dp)
                                .background(Palette.white(0.18)),
                            contentAlignment = Alignment.Center,
                        ) { HugeIcon("close", size = 22.dp) }
                    }
                }
                items(shown, key = { it.id }) { transition ->
                    TransitionTile(
                        name = transition.name,
                        description = transition.name,
                        chosen = cut?.transition == transition.id,
                        tap = { pick(transition.id) },
                    ) { LoopingVideo(transition.preview, Modifier.size(60.dp)) }
                }
            }
        }
        if (cut != null && kept && cut.longestUs > cut.shortestUs) {
            val label = String.format(Locale.ROOT, "%.1fs", seconds)
            Row(
                Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Slider(
                    value = seconds.toFloat(),
                    onValueChange = { seconds = it.toDouble() },
                    onValueChangeFinished = { model.setTransitionLength((seconds * 1_000_000).toLong()) },
                    valueRange = (cut.shortestUs / 1e6).toFloat()..(cut.longestUs / 1e6).toFloat(),
                    colors = SliderDefaults.colors(
                        thumbColor = Palette.accent,
                        activeTrackColor = Palette.accent,
                        inactiveTrackColor = Palette.white(0.3),
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .semantics {
                            contentDescription = "Length"
                            stateDescription = String.format(Locale.ROOT, "%.1f seconds", seconds)
                        },
                )
                Text(
                    label,
                    fontSize = 13.sp,
                    style = TextStyle(fontFeatureSettings = "tnum"),
                    textAlign = TextAlign.End,
                    modifier = Modifier.width(40.dp),
                )
                Text(
                    "Apply to all",
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = Palette.accent,
                    modifier = Modifier
                        .background(Palette.white(0.2), CircleShape)
                        .clickable(role = Role.Button) { model.transitionEverywhere() }
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                )
            }
        }
    }
}

/** A square tile with a name under it, ringed in the accent when chosen. */
@Composable
private fun TransitionTile(
    name: String,
    description: String,
    chosen: Boolean,
    enabled: Boolean = true,
    tap: () -> Unit,
    picture: @Composable () -> Unit,
) {
    Column(
        Modifier
            .width(64.dp)
            .alpha(if (enabled || chosen) 1f else 0.4f)
            .clickable(enabled = enabled, role = Role.Button, onClick = tap)
            .semantics {
                contentDescription = description
                selected = chosen
            },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        val shape = RoundedCornerShape(8.dp)
        Box(
            Modifier
                .size(60.dp)
                .clip(shape)
                .border(2.dp, if (chosen) Palette.accent else Color.Transparent, shape),
        ) { picture() }
        Text(name, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}
