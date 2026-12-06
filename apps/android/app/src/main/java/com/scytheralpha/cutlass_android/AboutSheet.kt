package com.scytheralpha.cutlass_android

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import uniffi.cutlass_ffi_bindings.Notice
import uniffi.cutlass_ffi_bindings.cutlassLicense
import uniffi.cutlass_ffi_bindings.noticeText
import uniffi.cutlass_ffi_bindings.notices

/**
 * About Cutlass: the app's version and license, then every notice Rust
 * lists, the sticker sets first. A notice opens to its full text.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AboutSheet(onDismiss: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val list = remember { notices() }
    val license = remember { cutlassLicense() }
    val version = remember { appVersion(context) }
    // The notice open, by its place in the list.
    var open by remember { mutableStateOf<Int?>(null) }
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    val close: () -> Unit = {
        scope.launch { sheetState.hide() }.invokeOnCompletion {
            if (!sheetState.isVisible) onDismiss()
        }
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = Palette.panel,
        contentColor = Palette.text,
        dragHandle = null,
    ) {
        Column(Modifier.fillMaxWidth().fillMaxHeight(0.94f)) {
            val shown = open
            if (shown == null) {
                AboutBar(title = "About", back = null, done = close)
                LazyColumn(Modifier.fillMaxSize()) {
                    item {
                        Group {
                            ValueRow("Version", version)
                            HorizontalDivider(color = Palette.panel)
                            ValueRow("License", license)
                        }
                    }
                    item {
                        Text(
                            "NOTICES",
                            color = Palette.muted,
                            fontSize = 12.sp,
                            modifier = Modifier.padding(start = 32.dp, top = 24.dp, bottom = 6.dp),
                        )
                    }
                    itemsIndexed(list) { index, notice ->
                        NoticeRow(
                            notice,
                            first = index == 0,
                            last = index == list.lastIndex,
                        ) { open = index }
                    }
                    item { Spacer(Modifier.height(24.dp)) }
                }
            } else {
                BackHandler { open = null }
                AboutBar(title = list[shown].title, back = { open = null }, done = close)
                NoticePage(list[shown], shown)
            }
        }
    }
}

/** The sheet's bar: the title in the middle, back on the left, Done on the right. */
@Composable
private fun AboutBar(title: String, back: (() -> Unit)?, done: () -> Unit) {
    Box(
        Modifier
            .fillMaxWidth()
            .height(52.dp),
    ) {
        Text(
            title,
            color = Palette.text,
            fontWeight = FontWeight.SemiBold,
            fontSize = 17.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier
                .align(Alignment.Center)
                .padding(horizontal = 80.dp),
        )
        if (back != null) {
            Box(
                Modifier
                    .align(Alignment.CenterStart)
                    .padding(start = 8.dp)
                    .size(44.dp)
                    .clickable(onClick = back)
                    .semantics { contentDescription = "Back" },
                contentAlignment = Alignment.Center,
            ) { HugeIcon("chevronLeft", size = 20.dp, tint = Palette.accent) }
        }
        Text(
            "Done",
            color = Palette.accent,
            fontWeight = FontWeight.SemiBold,
            fontSize = 17.sp,
            modifier = Modifier
                .align(Alignment.CenterEnd)
                .clickable(role = Role.Button, onClick = done)
                .padding(horizontal = 16.dp, vertical = 12.dp),
        )
    }
}

/** A rounded block of rows, as a list section. */
@Composable
private fun Group(content: @Composable () -> Unit) {
    Column(
        Modifier
            .padding(horizontal = 16.dp)
            .padding(top = 8.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(Palette.bar),
    ) { content() }
}

@Composable
private fun ValueRow(title: String, value: String) {
    Row(
        Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 13.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(title, color = Palette.text, fontSize = 17.sp)
        Spacer(Modifier.weight(1f).width(12.dp))
        Text(value, color = Palette.muted, fontSize = 17.sp)
    }
}

/** One notice: its title over its license, opening to its full text. */
@Composable
private fun NoticeRow(notice: Notice, first: Boolean, last: Boolean, open: () -> Unit) {
    val corner = 10.dp
    val shape = RoundedCornerShape(
        topStart = if (first) corner else 0.dp,
        topEnd = if (first) corner else 0.dp,
        bottomStart = if (last) corner else 0.dp,
        bottomEnd = if (last) corner else 0.dp,
    )
    Column(Modifier.padding(horizontal = 16.dp)) {
        Row(
            Modifier
                .fillMaxWidth()
                .clip(shape)
                .background(Palette.bar)
                .clickable(onClick = open)
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(notice.title, color = Palette.text, fontSize = 17.sp)
                Text(
                    notice.license,
                    color = Palette.muted,
                    fontSize = 12.sp,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            HugeIcon("chevron", size = 14.dp, tint = Palette.muted)
        }
        if (!last) HorizontalDivider(color = Palette.panel)
    }
}

/** One notice's full text, as Rust keeps it. */
@Composable
private fun NoticePage(notice: Notice, index: Int) {
    val context = LocalContext.current
    val text = remember(index) { noticeText(index.toUInt()) }
    Column(
        Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (notice.link.isNotEmpty()) {
            Text(
                notice.link,
                color = Palette.accent,
                fontSize = 13.sp,
                modifier = Modifier.clickable {
                    runCatching {
                        context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(notice.link)))
                    }
                },
            )
        }
        SelectionContainer {
            Text(text, color = Palette.text, fontSize = 12.sp, fontFamily = FontFamily.Monospace)
        }
    }
}

/** "0.8.0 (42)": the version name and its build number. */
private fun appVersion(context: Context): String = runCatching {
    val info = context.packageManager.getPackageInfo(context.packageName, 0)
    val build = if (Build.VERSION.SDK_INT >= 28) info.longVersionCode else {
        @Suppress("DEPRECATION")
        info.versionCode.toLong()
    }
    "${info.versionName} ($build)"
}.getOrDefault("?")
