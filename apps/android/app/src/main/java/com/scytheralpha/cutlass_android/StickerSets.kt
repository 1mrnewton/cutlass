package com.scytheralpha.cutlass_android

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.JobProgress
import uniffi.cutlass_ffi_bindings.StickerSetCard
import uniffi.cutlass_ffi_bindings.downloadStickerSet
import uniffi.cutlass_ffi_bindings.refreshStickerSetList
import uniffi.cutlass_ffi_bindings.removeStickerSet
import uniffi.cutlass_ffi_bindings.stickerSetCards

private val setsScope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

/** A set downloading, and how far it is, 0 to 1. */
data class SetDownload(val id: String, val fraction: Double)

/**
 * The sticker sets Cutlass offers for download, as the desktop's Stickers
 * shelf and the iPhone list them: Download, Update or Remove for each.
 * Rust fetches the signed list, checks every file and reads a set onto the
 * shelf when it lands; this only holds what to draw. One for the app, so a
 * download goes on while the panel is closed.
 */
object StickerSetShelf {
    /** The sets offered, then any on this phone the list no longer names. */
    var cards by mutableStateOf(emptyList<StickerSetCard>())
        private set

    /** A fresh list is on its way. */
    var looking by mutableStateOf(false)
        private set

    /** The last try for a fresh list failed; the cards are the kept list's. */
    var offline by mutableStateOf(false)
        private set

    var downloading by mutableStateOf<SetDownload?>(null)
        private set

    /** Raised whenever the shelf's stickers change, so a panel reads them again. */
    var generation by mutableIntStateOf(0)
        private set

    private var fresh = false
    private var halting: AtomicBoolean? = null

    /** The panel opened: show what is kept, and ask for a fresh list once per launch, or again after it failed. */
    fun appear() {
        reread()
        if (!fresh && !looking) refresh()
    }

    /** Ask for a fresh list. */
    fun refresh() {
        looking = true
        val root = Places.root
        setsScope.launch {
            val (came, list) = withContext(Dispatchers.IO) {
                val came = runCatching { refreshStickerSetList(root) }.isSuccess
                came to stickerSetCards(root)
            }
            looking = false
            fresh = came
            offline = !came
            cards = list
        }
    }

    /** Download set `id`, or its update. `model` says how it went. */
    fun download(id: String, model: EditorModel) {
        if (downloading != null) return
        downloading = SetDownload(id, 0.0)
        val halt = AtomicBoolean(false)
        halting = halt
        val listener = object : JobProgress {
            @Volatile private var shown = -1f

            override fun fraction(done: Float): Boolean {
                if (done - shown >= 0.005f || done >= 1f) {
                    shown = done
                    setsScope.launch { downloading?.let { downloading = it.copy(fraction = done.toDouble()) } }
                }
                return !halt.get()
            }
        }
        val root = Places.root
        val name = cards.firstOrNull { it.id == id }?.name ?: id
        setsScope.launch {
            val (result, list) = withContext(Dispatchers.IO) {
                runCatching { downloadStickerSet(root, id, listener) } to stickerSetCards(root)
            }
            downloading = null
            halting = null
            cards = list
            result.onSuccess { landed ->
                if (landed) {
                    generation += 1
                    model.say("$name is on the sticker shelf")
                }
            }.onFailure { model.show(it) }
        }
    }

    /** Stop the download; nothing of it is kept. */
    fun stop() {
        halting?.set(true)
    }

    /** Take set `id` off this phone. Projects keep the stickers they placed. */
    fun remove(id: String, model: EditorModel) {
        val root = Places.root
        setsScope.launch {
            val (result, list) = withContext(Dispatchers.IO) {
                runCatching { removeStickerSet(root, id) } to stickerSetCards(root)
            }
            cards = list
            generation += 1
            result.onFailure { model.show(it) }
        }
    }

    private fun reread() {
        val root = Places.root
        setsScope.launch { cards = withContext(Dispatchers.IO) { stickerSetCards(root) } }
    }
}

/** A size as the shelf shows it, as the desktop does: KB under a megabyte, else MB. */
fun stickerSetSize(bytes: Long): String =
    if (bytes < 1_000_000) "${(bytes + 999) / 1000} KB" else String.format(java.util.Locale.ROOT, "%.1f MB", bytes / 1_000_000.0)

/** A set's second line: its stickers, its download size while it is not here or has an update, and its license. */
fun stickerSetMeta(stickers: Long, bytes: Long, installed: Boolean, update: Boolean, license: String, author: String): String {
    val parts = mutableListOf<String>()
    if (stickers > 0) parts += "$stickers stickers"
    if (bytes > 0 && (!installed || update)) parts += stickerSetSize(bytes)
    if (license.isNotEmpty()) parts += if (author.isEmpty()) license else "$license by $author"
    return parts.joinToString(" · ")
}

/**
 * Under the sticker tiles: the sets Cutlass offers, each with Download,
 * Update or Remove. With none listed it says why; offline it says so
 * quietly under the sets on this phone.
 */
@Composable
fun StickerSetsSection(model: EditorModel) {
    val shelf = StickerSetShelf
    val muted = Color.White.copy(alpha = 0.55f)
    Column(Modifier.fillMaxWidth().padding(top = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Sticker sets", fontSize = 13.sp, fontWeight = FontWeight.SemiBold, color = Color.White)
        if (shelf.cards.isEmpty()) {
            val message = when {
                shelf.looking -> "Looking for sticker sets…"
                shelf.offline -> "Sticker sets download from cutlass.sh. Connect to the internet and try again."
                else -> "No sticker sets are offered yet."
            }
            Text(message, fontSize = 13.sp, color = muted)
            if (!shelf.looking) SetButton("Try again") { shelf.refresh() }
        } else {
            for (card in shelf.cards) SetRow(card, model)
            if (shelf.offline) {
                Text("Offline: showing the sets kept on this phone.", fontSize = 11.sp, color = Color.White.copy(alpha = 0.45f))
            }
        }
    }
}

@Composable
private fun SetRow(card: StickerSetCard, model: EditorModel) {
    val shelf = StickerSetShelf
    val now = shelf.downloading?.takeIf { it.id == card.id }
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(card.name, fontSize = 13.sp, color = Color.White)
            Text(
                stickerSetMeta(
                    card.stickers.toLong(), card.bytes.toLong(), card.installed, card.update, card.license, card.author,
                ),
                fontSize = 11.sp,
                color = Color.White.copy(alpha = 0.55f),
                maxLines = 2,
            )
            if (now != null) {
                LinearProgressIndicator(
                    progress = { now.fraction.toFloat() },
                    modifier = Modifier.fillMaxWidth(),
                    color = Palette.accent,
                )
            }
        }
        Spacer(Modifier.width(10.dp))
        if (now != null) {
            SetButton("Stop") { shelf.stop() }
        } else {
            if (!card.installed || card.update) {
                SetButton(if (card.installed) "Update" else "Download", strong = true, enabled = shelf.downloading == null) {
                    shelf.download(card.id, model)
                }
            }
            if (card.installed) {
                Spacer(Modifier.width(14.dp))
                SetButton("Remove", color = Color(0xFFFF453A)) { shelf.remove(card.id, model) }
            }
        }
    }
}

@Composable
private fun SetButton(
    label: String,
    strong: Boolean = false,
    enabled: Boolean = true,
    color: Color = Palette.accent,
    tap: () -> Unit,
) {
    Text(
        label,
        fontSize = 13.sp,
        fontWeight = if (strong) FontWeight.SemiBold else FontWeight.Normal,
        color = if (enabled) color else color.copy(alpha = 0.4f),
        modifier = Modifier
            .clickable(enabled = enabled, role = Role.Button, onClick = tap)
            .padding(vertical = 6.dp),
    )
}
