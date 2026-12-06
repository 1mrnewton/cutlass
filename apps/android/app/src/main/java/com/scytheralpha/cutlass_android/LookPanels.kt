package com.scytheralpha.cutlass_android

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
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
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt
import uniffi.cutlass_ffi_bindings.AdjustSlider
import uniffi.cutlass_ffi_bindings.FilterChoice

/**
 * Filters: a None tile, then every filter over its own scene, under its
 * category's tab. A kept filter shows its strength below. With a picture
 * or filter layer selected a tap swaps its filter; with nothing selected
 * it puts a filter layer at the playhead.
 */
@Composable
fun FiltersPanel(model: EditorModel, done: () -> Unit) {
    val clip = model.selectedClip
    val kept = remember(clip, model.edits) { clip?.let(model::clipFilter) }
    val categories = remember { model.filters.map { it.category }.distinct() }
    var category by remember {
        mutableStateOf(
            kept?.let { k -> model.filters.firstOrNull { it.id == k.filterId }?.category }
                ?: categories.firstOrNull().orEmpty(),
        )
    }
    var strength by remember { mutableDoubleStateOf(kept?.strength ?: 1.0) }
    LaunchedEffect(kept?.strength) { kept?.strength?.let { strength = it } }
    val shown = remember(category) { model.filters.filter { it.category == category } }

    PanelFrame(title = "Filters", close = done) {
        Row(
            Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            for (name in categories) {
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
        LazyRow(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            item(key = "none") {
                LookTile(
                    name = "None",
                    description = "No filter",
                    chosen = kept == null,
                    tap = { model.pickFilter("") },
                ) {
                    Box(
                        Modifier
                            .size(60.dp)
                            .background(Palette.white(0.18)),
                        contentAlignment = Alignment.Center,
                    ) { HugeIcon("close", size = 22.dp) }
                }
            }
            items(shown, key = { it.id }) { filter ->
                FilterTile(model, filter, chosen = kept?.filterId == filter.id)
            }
        }
        if (kept != null) {
            val percent = (strength * 100).roundToInt().toString()
            Row(
                Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                LookSlider(
                    value = strength,
                    range = 0.0..1.0,
                    change = { strength = it },
                    finished = { clip?.let { model.setFilterStrength(it, strength) } },
                    label = "Strength",
                    spoken = "$percent%",
                    modifier = Modifier.weight(1f),
                )
                Text(percent, fontSize = 13.sp, textAlign = TextAlign.End, modifier = Modifier.width(32.dp))
            }
        }
    }
}

@Composable
private fun FilterTile(model: EditorModel, filter: FilterChoice, chosen: Boolean) {
    LookTile(name = filter.name, description = filter.name, chosen = chosen, tap = { model.pickFilter(filter.id) }) {
        val poster = model.filterPosters[filter.id] ?: model.filterPoster(filter.id)
        if (poster != null) {
            Image(poster, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.size(60.dp))
        } else {
            Box(
                Modifier
                    .size(60.dp)
                    .background(Palette.white(0.18)),
            )
        }
    }
}

/** A square tile with a name under it, ringed in the accent when chosen. */
@Composable
private fun LookTile(
    name: String,
    description: String,
    chosen: Boolean,
    tap: () -> Unit,
    picture: @Composable () -> Unit,
) {
    Column(
        Modifier
            .width(64.dp)
            .clickable(role = Role.Button, onClick = tap)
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

/**
 * Adjust: one chip per slider, and the chosen slider below. Each slider
 * is sent when the finger lifts, as one undo step.
 */
@Composable
fun AdjustPanel(model: EditorModel, clip: String, done: () -> Unit) {
    val sliders = remember(clip, model.edits) { model.adjustSliders(clip).orEmpty() }
    var key by remember(clip) { mutableStateOf("brightness") }
    val current = sliders.firstOrNull { it.key == key } ?: sliders.firstOrNull()
    var value by remember(clip, current?.key) { mutableDoubleStateOf(current?.value ?: 0.0) }
    LaunchedEffect(current?.value) { current?.value?.let { value = it } }

    var page by remember(clip) { mutableStateOf(AdjustPage.BASIC) }

    PanelFrame(title = "Adjust", close = done) {
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(18.dp),
        ) {
            for (each in AdjustPage.entries) {
                val on = page == each
                Text(
                    each.title,
                    fontSize = 13.sp,
                    fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
                    color = if (on) Color.White else Color.White.copy(alpha = 0.5f),
                    modifier = Modifier
                        .clickable(role = Role.Tab) { page = each }
                        .semantics { selected = on }
                        .padding(vertical = 4.dp),
                )
            }
        }
        when (page) {
            AdjustPage.HSL -> GradeHslPage(model, clip)
            AdjustPage.CURVES -> GradeCurvesPage(model, clip)
            AdjustPage.WHEELS -> GradeWheelsPage(model, clip)
            AdjustPage.BASIC -> AdjustBasic(model, clip, sliders, current, value, { key = it }, { value = it })
        }
    }
}

/** Adjust's pages: the sliders, then the grade's HSL, curves and wheels. */
private enum class AdjustPage(val title: String) {
    BASIC("Adjust"),
    HSL("HSL"),
    CURVES("Curves"),
    WHEELS("Wheels"),
}

/** One chip per slider, and the chosen slider below. */
@Composable
private fun AdjustBasic(
    model: EditorModel,
    clip: String,
    sliders: List<AdjustSlider>,
    current: AdjustSlider?,
    value: Double,
    choose: (String) -> Unit,
    change: (Double) -> Unit,
) {
    LazyRow(
        Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        items(sliders, key = { it.key }) { slider ->
            val on = slider.key == current?.key
            Column(
                Modifier
                    .width(64.dp)
                    .clickable(role = Role.Button) {
                        choose(slider.key)
                        change(slider.value)
                    }
                    .semantics {
                        contentDescription = slider.label
                        selected = on
                    },
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Box(
                    Modifier
                        .size(40.dp)
                        .background(if (on) Palette.accent.copy(alpha = 0.25f) else Palette.white(0.18), CircleShape)
                        .border(1.5.dp, if (on) Palette.accent else Color.Transparent, CircleShape),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(amount(slider.value), fontSize = 11.sp)
                }
                Text(slider.label, fontSize = 11.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
    }
    if (current != null) {
        val shown = amount(value)
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            LookSlider(
                value = value,
                range = current.min..1.0,
                change = change,
                finished = { model.setAdjust(clip, current.key, value) },
                label = current.label,
                spoken = shown,
                modifier = Modifier.weight(1f),
            )
            Text(shown, fontSize = 13.sp, textAlign = TextAlign.End, modifier = Modifier.width(36.dp))
        }
    }
}

/** A slider value as the panel shows it: hundredths, 0 for none. */
private fun amount(value: Double): String = (value * 100).roundToInt().toString()

@Composable
private fun LookSlider(
    value: Double,
    range: ClosedFloatingPointRange<Double>,
    change: (Double) -> Unit,
    finished: () -> Unit,
    label: String,
    spoken: String,
    modifier: Modifier,
) {
    Slider(
        value = value.toFloat(),
        onValueChange = { change(it.toDouble()) },
        onValueChangeFinished = finished,
        valueRange = range.start.toFloat()..range.endInclusive.toFloat(),
        colors = SliderDefaults.colors(
            thumbColor = Palette.accent,
            activeTrackColor = Palette.accent,
            inactiveTrackColor = Palette.white(0.3),
        ),
        modifier = modifier.semantics {
            contentDescription = label
            stateDescription = spoken
        },
    )
}
