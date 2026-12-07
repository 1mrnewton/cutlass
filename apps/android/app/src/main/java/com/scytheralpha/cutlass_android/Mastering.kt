package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.material3.Text
import uniffi.cutlass_ffi_bindings.Mastering
import uniffi.cutlass_ffi_bindings.limiterCeilings
import uniffi.cutlass_ffi_bindings.loudnessTargets

private val masteringCeilings = limiterCeilings()
private val masteringTargets = loudnessTargets()

/**
 * The project's limiter and loudness target, as the desktop's Export
 * dialog offers them. Export carries them and playback follows them, so
 * they are the project's own and each change is one undo step.
 */
@Composable
fun MasteringRows(model: EditorModel) {
    val now = model.reading("mastering", fallback = Mastering(-1f, null)) { it.mastering() }
    fun set(mastering: Mastering) = model.edit<Unit> { it.setMastering(mastering) }
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(20.dp)) {
        MasteringOption("Limiter") {
            ExportSegments(
                masteringCeilings.map<Float, Pair<Float?, String>> { it to "${masteringNumber(it)} dBTP" } +
                    (null to "Off"),
                now.ceiling,
            ) { set(Mastering(it, now.loudness)) }
        }
        MasteringOption("Loudness") {
            ExportSegments(
                listOf<Pair<Float?, String>>(null to "As mixed") +
                    masteringTargets.map { it to "${masteringNumber(it)} LUFS" },
                now.loudness,
            ) { set(Mastering(now.ceiling, it)) }
        }
    }
}

@Composable
private fun MasteringOption(title: String, picker: @Composable () -> Unit) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(title, color = Palette.muted, fontSize = 13.sp)
        picker()
    }
}

private fun masteringNumber(value: Float): String =
    if (value == Math.round(value).toFloat()) Math.round(value).toString() else "%.1f".format(value)
