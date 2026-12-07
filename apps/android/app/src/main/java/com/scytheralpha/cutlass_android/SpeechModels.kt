package com.scytheralpha.cutlass_android

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import uniffi.cutlass_ffi_bindings.SpeechChoice
import uniffi.cutlass_ffi_bindings.SpeechModelCard
import uniffi.cutlass_ffi_bindings.setSpeechChoice
import uniffi.cutlass_ffi_bindings.speechChoice
import uniffi.cutlass_ffi_bindings.speechModels

/** The speech model the settings choose, and whether it is on the phone: Parakeet until another is picked. */
fun chosenSpeechModel(): SpeechModelCard {
    val models = speechModels(Places.root)
    val choice = speechChoice(Places.root)
    return models.firstOrNull { it.id == choice.model } ?: models.first()
}

/**
 * The speech model captions are heard with, and its language, as the
 * desktop's Settings, Speech offers them: Parakeet hears English and is
 * the fastest, Whisper hears about a hundred languages. Each downloads the
 * first time it is needed, after its own question. The choice is kept in
 * the Cutlass folder's settings, as on the desktop.
 */
@Composable
fun SpeechModelDialog(close: () -> Unit) {
    var models by remember { mutableStateOf(speechModels(Places.root)) }
    var choice by remember { mutableStateOf(speechChoice(Places.root)) }
    var failed by remember { mutableStateOf<String?>(null) }
    var languages by remember { mutableStateOf(false) }
    fun pick(model: String, language: String) {
        failed = runCatching { setSpeechChoice(Places.root, SpeechChoice(model, language)) }
            .exceptionOrNull()?.let { it.rustError.message ?: it.toString() }
        models = speechModels(Places.root)
        choice = speechChoice(Places.root)
    }
    val chosen = models.firstOrNull { it.id == choice.model }
    AlertDialog(
        onDismissRequest = close,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text(if (languages) "Language" else "Speech model") },
        text = {
            Column(
                Modifier.heightIn(max = 460.dp).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                if (languages && chosen != null) {
                    LanguageRow("Tell from the speech", choice.language.isEmpty()) {
                        pick(chosen.id, "")
                        languages = false
                    }
                    for (language in chosen.languages) {
                        LanguageRow(language.name, choice.language == language.code) {
                            pick(chosen.id, language.code)
                            languages = false
                        }
                    }
                } else {
                    for (model in models) SpeechModelRow(model, model.id == choice.model) { pick(model.id, "") }
                    if (chosen != null && chosen.languages.size > 1) {
                        val name = chosen.languages.firstOrNull { it.code == choice.language }?.name
                        TextButton(onClick = { languages = true }) {
                            Text("Language: ${name ?: "Tell from the speech"}", color = Palette.accent)
                        }
                    }
                    Text("Downloaded the first time captions need it.", fontSize = 12.sp)
                    failed?.let { Text(it, color = Color(0xFFFF6B6B), fontSize = 12.sp) }
                }
            }
        },
        confirmButton = { TextButton(onClick = close) { Text("Done", color = Palette.accent) } },
    )
}

@Composable
private fun SpeechModelRow(model: SpeechModelCard, chosen: Boolean, pick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clickable(role = Role.RadioButton, onClick = pick),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
            Text(model.name, color = Palette.text, fontSize = 15.sp)
            val size = if (model.ready) "On this phone." else "%.1f GB to download.".format(model.bytes.toDouble() / 1e9)
            Text("${model.note} $size", color = Palette.muted, fontSize = 12.sp)
            Text(model.license, color = Palette.muted, fontSize = 11.sp)
        }
        if (chosen) Text("✓", color = Palette.accent, fontWeight = FontWeight.SemiBold, modifier = Modifier.padding(start = 8.dp))
    }
}

@Composable
private fun LanguageRow(name: String, chosen: Boolean, pick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clickable(role = Role.RadioButton, onClick = pick),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(name, color = Palette.text, fontSize = 15.sp, modifier = Modifier.weight(1f))
        if (chosen) Text("✓", color = Palette.accent, fontWeight = FontWeight.SemiBold)
    }
}
