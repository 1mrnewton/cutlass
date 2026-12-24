package com.scytheralpha.cutlass_android

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay

/**
 * A banner's place, which a screen reader reads out when `words` change, or
 * `which` does with the same words: TalkBack cannot otherwise tell that a
 * banner came.
 *
 * Android tells a reader of new words on a live region it already knows,
 * and not of a region that has only just appeared, nor of one with no size.
 * So the region is always here, a dot when there is no banner. The words go
 * for longer than Compose gathers changes in one before they come again.
 *
 * The banner's own copy of `words` says nothing, so they are not read twice.
 */
@Composable
fun Spoken(words: String?, modifier: Modifier = Modifier, which: Any? = words, banner: @Composable BoxScope.() -> Unit) {
    var said by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(which) {
        said = null
        if (words != null) {
            delay(200)
            said = words
        }
    }
    Box(
        modifier.defaultMinSize(1.dp, 1.dp).semantics {
            liveRegion = LiveRegionMode.Polite
            said?.let { contentDescription = it }
        },
        content = banner,
    )
}

/** For a title that [Spoken] already reads out: a screen reader that reaches it hears the `share` done, if there is one. */
fun Modifier.shareOnly(share: Double?): Modifier = clearAndSetSemantics {
    if (share != null) contentDescription = "${(share.coerceIn(0.0, 1.0) * 100).toInt()}%"
}

/**
 * How long a notice stays: a second to see it and a slow reader's time for
 * its letters, never less than the 2.5 s a short one always had, and ten
 * seconds at most.
 */
fun noticeMillis(text: String): Long = (1_000L + 60L * text.length).coerceIn(2_500L, 10_000L)
