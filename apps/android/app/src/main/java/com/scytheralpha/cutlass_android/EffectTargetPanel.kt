package com.scytheralpha.cutlass_android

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
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.cutlass_ffi_bindings.EffectAims
import uniffi.cutlass_ffi_bindings.EffectTarget

/** What the effect clip runs over, and the overlays at the playhead it could run over instead; null when it is not an effect clip. */
fun EditorModel.effectAims(clip: String): EffectAims? =
    playheadUs.let { at -> reading("effectAims:$clip", atPlayhead = true, fallback = null) { it.effectAims(clip, at) } }

/** Run the effect clip over `target`, as one undo step. */
fun EditorModel.aimEffect(clip: String, target: EffectTarget) {
    pause()
    edit { it.aimEffect(clip, target) }
}

/**
 * An effect clip's Applies to: one tile for every video, one for the main
 * video and one for each overlay at the playhead. A tap aims the effect
 * there at once; the framed tile is what it runs over now. Over the main
 * video, an overlay stays on top of the effect.
 */
@Composable
fun EffectTargetPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val aims = model.effectAims(clip)
    PanelFrame(title = "Applies to", close = done) {
        if (aims != null) {
            Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(
                    Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    TargetTile("All videos", "layers", EffectTarget.AllVideos, aims, model, clip)
                    TargetTile("Main video", "video", EffectTarget.MainVideo, aims, model, clip)
                    for (overlay in aims.clips) {
                        TargetTile(
                            overlay.name.ifEmpty { "Overlay" },
                            "media",
                            EffectTarget.Clip(overlay.clipId),
                            aims,
                            model,
                            clip,
                        )
                    }
                }
                Text(
                    when (aims.current) {
                        is EffectTarget.AllVideos -> "Runs over the main video and every overlay under it"
                        is EffectTarget.MainVideo -> "Runs over the main video; overlays stay on top"
                        is EffectTarget.Clip -> "Runs over one overlay alone, and moves with it"
                    },
                    fontSize = 11.sp,
                    color = Color.White.copy(alpha = 0.55f),
                )
            }
        } else {
            Box(Modifier.fillMaxWidth().height(64.dp), contentAlignment = Alignment.Center) {
                Text(
                    "Select an effect clip to choose what it applies to",
                    fontSize = 13.sp,
                    color = Color.White.copy(alpha = 0.6f),
                )
            }
        }
    }
}

@Composable
private fun TargetTile(
    title: String,
    icon: String,
    target: EffectTarget,
    aims: EffectAims,
    model: EditorModel,
    clip: String,
) {
    val chosen = aims.current == target
    val shape = RoundedCornerShape(8.dp)
    val tint = if (chosen) Palette.accent else Color.White
    Column(
        Modifier
            .width(72.dp)
            .clickable { if (!chosen) model.aimEffect(clip, target) }
            .semantics(mergeDescendants = true) {
                role = Role.Button
                selected = chosen
                contentDescription = title
            },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Box(
            Modifier
                .size(width = 64.dp, height = 48.dp)
                .background(Palette.white(0.18), shape)
                .border(2.dp, if (chosen) Palette.accent else Color.Transparent, shape),
            contentAlignment = Alignment.Center,
        ) {
            HugeIcon(icon, size = 24.dp, tint = tint)
        }
        Text(
            title,
            fontSize = 11.sp,
            color = tint,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth(),
        )
    }
}
