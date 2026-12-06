package com.scytheralpha.cutlass_android

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.cutlass_ffi_bindings.cropRatios

/** The ratios a video crops to, as Rust lists them; they never change. */
private val cropRatioList: List<String> by lazy { cropRatios() }

/**
 * Crop the selected video to its middle at a ratio, or show the whole
 * frame. Each tap is one undo step; Rust works out the crop.
 */
@Composable
fun CropPanel(model: EditorModel, done: () -> Unit) {
    val chosenRatio = remember(model.selectedClip, model.edits) { model.selectionCrop }
    PanelFrame(title = "Crop", close = done) {
        Row(
            Modifier
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            CropTile("", "Original", chosenRatio == "") { model.setCrop("") }
            for (ratio in cropRatioList) {
                CropTile(ratio, ratio, chosenRatio == ratio) { model.setCrop(ratio) }
            }
        }
    }
}

@Composable
private fun CropTile(ratio: String, label: String, chosen: Boolean, tap: () -> Unit) {
    val shape = cropShape(ratio)
    Column(
        Modifier
            .size(width = 60.dp, height = 70.dp)
            .background(if (chosen) Color.White.copy(alpha = 0.08f) else Color.Transparent, RoundedCornerShape(8.dp))
            .clickable(onClick = tap)
            .semantics {
                contentDescription = if (ratio.isEmpty()) "Original" else "Crop to $ratio"
                selected = chosen
            },
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterVertically),
    ) {
        Box(Modifier.size(44.dp), contentAlignment = Alignment.Center) {
            Box(
                Modifier
                    .size(shape)
                    .border(
                        1.5.dp,
                        if (chosen) Palette.accent else Color.White.copy(alpha = 0.7f),
                        RoundedCornerShape(3.dp),
                    ),
            )
        }
        Text(label, fontSize = 11.sp, color = Color.White, maxLines = 1)
    }
}

/** The tile's outline: the ratio's shape inside 36 dp. */
private fun cropShape(ratio: String): DpSize {
    val parts = ratio.split(":").mapNotNull { it.toDoubleOrNull() }
    if (parts.size != 2 || parts[0] <= 0 || parts[1] <= 0) return DpSize(36.dp, 28.dp)
    val wide = parts[0] / parts[1]
    return if (wide >= 1) DpSize(36.dp, (36 / wide).dp) else DpSize((36 * wide).dp, 36.dp)
}
