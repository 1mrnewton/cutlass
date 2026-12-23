package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.BlurredEdgeTreatment
import androidx.compose.ui.draw.blur
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.cutlass_ffi_bindings.Background
import uniffi.cutlass_ffi_bindings.BackgroundDesign
import uniffi.cutlass_ffi_bindings.backgroundBlurs
import uniffi.cutlass_ffi_bindings.backgroundColors
import uniffi.cutlass_ffi_bindings.backgroundDesigns

/** The kinds of fill the panel offers. */
private enum class BackgroundFillTab(val title: String) {
    COLOR("Color"),
    BLUR("Blur"),
    DESIGNS("Designs"),
}

private val backgroundSwatches: List<String> by lazy { backgroundColors() }
private val backgroundStrengths: List<Double> by lazy { backgroundBlurs() }
private val designs: List<BackgroundDesign> by lazy { backgroundDesigns() }

/** The design sections, in picker order. */
private val designGroups: List<String> by lazy { designs.map { it.group }.distinct() }

/** The side of every tile in the panel. */
private val backgroundTile = 52.dp

private val backgroundTileShape = RoundedCornerShape(8.dp)

/**
 * What fills the canvas around the main clips. Color sets the project
 * color; Blur puts every main clip over a blurred copy of itself; Designs
 * puts every main clip over a drawn background. A tap applies at once, as
 * one undo step.
 */
@Composable
fun BackgroundPanel(model: EditorModel, done: () -> Unit) {
    var tab by remember {
        mutableStateOf(
            when (model.background) {
                is Background.Blur -> BackgroundFillTab.BLUR
                is Background.Pattern -> BackgroundFillTab.DESIGNS
                else -> BackgroundFillTab.COLOR
            },
        )
    }
    var group by remember {
        val chosen = (model.background as? Background.Pattern)?.name
        mutableStateOf(designs.find { it.name == chosen }?.group ?: designGroups.firstOrNull().orEmpty())
    }
    // The blur tiles show the picture at the playhead, read back while this is open.
    DisposableEffect(model) {
        model.holdStill()
        onDispose { model.releaseStill() }
    }

    PanelFrame(title = "Background", close = done) {
        BackgroundTabs(tab) { tab = it }
        if (tab == BackgroundFillTab.DESIGNS) {
            Row(
                Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                for (name in designGroups) {
                    BackgroundGroupChip(name, chosen = group == name) { group = name }
                }
            }
        }
        // Another tab or section starts at its first tile.
        val tiles = key(tab, group) { rememberScrollState() }
        Row(
            Modifier
                .fillMaxWidth()
                .horizontalScroll(tiles)
                // Room for the ring around the chosen tile.
                .padding(4.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            BackgroundNoneTile(chosen = model.background == Background.None) {
                model.setBackground(Background.None)
            }
            when (tab) {
                BackgroundFillTab.COLOR -> {
                    for (color in backgroundSwatches) {
                        val fill = Background.Color(color)
                        BackgroundSwatchTile(color = color, chosen = model.background == fill) {
                            model.setBackground(fill)
                        }
                    }
                }
                BackgroundFillTab.BLUR -> {
                    backgroundStrengths.forEachIndexed { index, blur ->
                        val fill = Background.Blur(blur)
                        BackgroundBlurTile(
                            picture = model.picture,
                            level = index + 1,
                            strength = blur,
                            chosen = model.background == fill,
                        ) { model.setBackground(fill) }
                    }
                }
                BackgroundFillTab.DESIGNS -> {
                    for (design in designs) {
                        if (design.group != group) continue
                        val fill = Background.Pattern(design.name)
                        BackgroundDesignTile(
                            name = design.name,
                            picture = model.designPoster(design.name),
                            chosen = model.background == fill,
                        ) { model.setBackground(fill) }
                    }
                }
            }
        }
    }
}

/** The kinds of fill side by side, the chosen one raised, as iOS's segmented picker draws them. */
@Composable
private fun BackgroundTabs(tab: BackgroundFillTab, choose: (BackgroundFillTab) -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .height(32.dp)
            .background(Palette.white(0.19), RoundedCornerShape(8.dp))
            .padding(2.dp),
    ) {
        for (option in BackgroundFillTab.entries) {
            val chosen = option == tab
            Box(
                Modifier
                    .weight(1f)
                    .fillMaxHeight()
                    .background(
                        if (chosen) Palette.white(0.39) else Color.Transparent,
                        RoundedCornerShape(7.dp),
                    )
                    .clickable { choose(option) }
                    .semantics { selected = chosen },
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    option.title,
                    color = Color.White,
                    fontSize = 13.sp,
                    fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
                )
            }
        }
    }
}

/** A tile that takes the background off. */
@Composable
private fun BackgroundNoneTile(chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .size(backgroundTile)
            .backgroundChosenRing(chosen)
            .background(Palette.raised, backgroundTileShape)
            .clickable(onClick = tap)
            .semantics {
                contentDescription = "None"
                selected = chosen
            },
        contentAlignment = Alignment.Center,
    ) { HugeIcon("unavailable", size = 22.dp, tint = Palette.muted) }
}

/** A tile of one color, ringed when chosen. */
@Composable
private fun BackgroundSwatchTile(color: String, chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .size(backgroundTile)
            .backgroundChosenRing(chosen)
            .background(backgroundHexColor(color), backgroundTileShape)
            .border(1.dp, Color.White.copy(alpha = 0.15f), backgroundTileShape)
            .clickable(onClick = tap)
            .semantics {
                contentDescription = colorName(color)
                selected = chosen
            },
    )
}

/** The picture at the playhead, blurred more at each level. */
@Composable
private fun BackgroundBlurTile(
    picture: ImageBitmap?,
    level: Int,
    strength: Double,
    chosen: Boolean,
    tap: () -> Unit,
) {
    Box(
        Modifier
            .size(backgroundTile)
            .backgroundChosenRing(chosen)
            .clip(backgroundTileShape)
            .background(Palette.raised)
            .clickable(onClick = tap)
            .semantics {
                contentDescription = "Blur $level"
                selected = chosen
            },
    ) {
        if (picture != null) {
            Image(
                picture,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier
                    .fillMaxSize()
                    .blur((strength * 60).dp, BlurredEdgeTreatment.Unbounded),
            )
        }
    }
}

/** A drawn background, as Rust draws it. */
@Composable
private fun BackgroundDesignTile(name: String, picture: ImageBitmap?, chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .size(backgroundTile)
            .backgroundChosenRing(chosen)
            .clip(backgroundTileShape)
            .background(Palette.raised)
            .clickable(onClick = tap)
            .semantics {
                contentDescription = name
                selected = chosen
            },
    ) {
        if (picture != null) {
            Image(
                picture,
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize(),
            )
        }
    }
}

/** A section of designs, tinted when it is the one shown. */
@Composable
private fun BackgroundGroupChip(name: String, chosen: Boolean, tap: () -> Unit) {
    Box(
        Modifier
            .height(32.dp)
            .clip(CircleShape)
            .background(if (chosen) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.19))
            .clickable(onClick = tap)
            .semantics { selected = chosen }
            .padding(horizontal = 12.dp),
        contentAlignment = Alignment.Center,
    ) { Text(name, color = Color.White, fontSize = 13.sp) }
}

/** An accent ring 3 points outside the tile when it is chosen, drawn over it and never clipped by it. */
private fun Modifier.backgroundChosenRing(chosen: Boolean, outset: Dp = 3.dp): Modifier =
    drawWithContent {
        drawContent()
        if (chosen) {
            val out = outset.toPx()
            drawRoundRect(
                color = Palette.accent,
                topLeft = Offset(-out, -out),
                size = Size(size.width + 2 * out, size.height + 2 * out),
                cornerRadius = CornerRadius(8.dp.toPx()),
                style = Stroke(width = 2.dp.toPx()),
            )
        }
    }

/** `#RRGGBB`. Anything else is black. */
private fun backgroundHexColor(hex: String): Color {
    val digits = hex.removePrefix("#")
    val valid = digits.length == 6 && digits.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }
    val value = if (valid) digits.toLong(16) else 0L
    return Color(0xFF000000L or value)
}
