package com.scytheralpha.cutlass_android

import android.content.Context
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.view.Surface
import android.view.TextureView
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import uniffi.cutlass_ffi_bindings.EffectChoice
import uniffi.cutlass_ffi_bindings.effectCategories
import uniffi.cutlass_ffi_bindings.effectChoicesIn

/** Run `effect` over the selected picture alone, for its span. */
fun EditorModel.addClipEffect(effect: String) {
    val clip = selectedClip ?: return
    pause()
    edit { it.addClipEffect(clip, effect) }
}

/** Forget one of your own effect presets, in every project. */
fun EditorModel.forgetEffectPreset(id: String) {
    runCatching { editor?.forgetEffectPreset(id) }.onFailure(::show)
}

/**
 * Video effects: a search, the shelf's categories with your own under
 * Yours, and a grid of the effects Rust lists, each shipped tile looping
 * its short preview video. Tapping one adds it at the playhead, over every
 * clip below it, or hands it to `pick`. A long press on one of yours
 * deletes it.
 */
@Composable
fun EffectsPanel(
    model: EditorModel,
    done: () -> Unit,
    title: String = "Video effects",
    pick: ((String) -> Unit)? = null,
) {
    var query by remember { mutableStateOf("") }
    var category by remember { mutableStateOf("") }
    // Bumped when one of yours is deleted, so the grid reads again.
    var shelf by remember { mutableIntStateOf(0) }
    val items = remember(query, category, shelf) {
        runCatching { effectChoicesIn(query, category) }.getOrDefault(emptyList())
    }
    val categories = remember { runCatching { effectCategories() }.getOrDefault(emptyList()) }
    val focus = LocalFocusManager.current

    CompositionLocalProvider(LocalContentColor provides Color.White) {
        Column(
            Modifier
                .fillMaxWidth()
                .background(Palette.tools)
                // The search keyboard pushes the panel up instead of covering it.
                .imePadding()
                .padding(start = 16.dp, end = 16.dp, top = 10.dp, bottom = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(title, fontSize = 15.sp, fontWeight = FontWeight.SemiBold, color = Color.White)
                Spacer(Modifier.weight(1f))
                Box(
                    Modifier
                        .size(width = 40.dp, height = 32.dp)
                        .clickable(onClick = done)
                        .semantics { contentDescription = "Done" },
                    contentAlignment = Alignment.Center,
                ) { HugeIcon("done", size = 20.dp) }
            }
            Row(
                Modifier
                    .fillMaxWidth()
                    .background(Palette.white(0.18), RoundedCornerShape(8.dp))
                    .padding(horizontal = 10.dp, vertical = 7.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                HugeIcon("search", size = 16.dp, tint = Color.White.copy(alpha = 0.5f))
                LookField(
                    value = query,
                    change = { query = it },
                    hint = "Search effects",
                    action = ImeAction.Search,
                    submit = { focus.clearFocus() },
                    modifier = Modifier.weight(1f),
                )
            }
            Row(
                Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                EffectsChip("All", category == "") { category = "" }
                for (name in categories) {
                    EffectsChip(name, category == name) { category = name }
                }
            }
            LazyVerticalGrid(
                columns = GridCells.Fixed(4),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(190.dp),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                items(items, key = { it.id }) { effect ->
                    EffectsTile(
                        effect = effect,
                        tap = {
                            if (pick != null) pick(effect.id) else model.addEffect(effect.id)
                            done()
                        },
                        forget = {
                            model.forgetEffectPreset(effect.id)
                            shelf += 1
                        },
                    )
                }
                if (items.isEmpty()) {
                    item(span = { GridItemSpan(maxLineSpan) }) {
                        Box(Modifier.fillMaxWidth().heightIn(min = 84.dp), contentAlignment = Alignment.Center) {
                            Text(
                                if (category == "Yours" && query.isEmpty()) {
                                    "Select an effect clip and use Settings, Save as preset to keep one here"
                                } else {
                                    "Nothing matches"
                                },
                                fontSize = 13.sp,
                                textAlign = TextAlign.Center,
                                color = Color.White.copy(alpha = 0.55f),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun EffectsChip(label: String, chosen: Boolean, tap: () -> Unit) {
    Text(
        label,
        fontSize = 13.sp,
        fontWeight = if (chosen) FontWeight.SemiBold else FontWeight.Normal,
        color = if (chosen) Color.White else Color.White.copy(alpha = 0.55f),
        modifier = Modifier
            .clickable(role = Role.Tab, onClick = tap)
            .semantics { selected = chosen }
            .padding(vertical = 2.dp),
    )
}

/** One effect: its looping preview, or a wand for one of yours, its name under it. */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun EffectsTile(effect: EffectChoice, tap: () -> Unit, forget: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    Box {
        Column(
            Modifier
                .combinedClickable(
                    role = Role.Button,
                    onClick = tap,
                    onLongClick = if (effect.mine) ({ menu = true }) else null,
                )
                .semantics { contentDescription = effect.name },
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            val square = Modifier
                .fillMaxWidth()
                .aspectRatio(1f)
                .clip(RoundedCornerShape(8.dp))
            if (effect.mine) {
                Box(square.background(Palette.raised), contentAlignment = Alignment.Center) {
                    HugeIcon("plugin", size = 22.dp, tint = Palette.accent)
                }
            } else {
                LoopingVideo(effect.preview, square)
            }
            Text(
                effect.name,
                fontSize = 11.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                color = Color.White.copy(alpha = 0.85f),
                modifier = Modifier.clearAndSetSemantics {},
            )
        }
        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }, containerColor = Palette.bar) {
            DropdownMenuItem(
                text = { Text("Delete", color = Color(0xFFFF453A)) },
                onClick = {
                    menu = false
                    forget()
                },
            )
        }
    }
}

/** A one-line field on the panel's grey, with a grey hint while empty. */
@Composable
internal fun LookField(
    value: String,
    change: (String) -> Unit,
    hint: String,
    action: ImeAction,
    submit: () -> Unit,
    modifier: Modifier = Modifier,
) {
    BasicTextField(
        value = value,
        onValueChange = change,
        singleLine = true,
        textStyle = TextStyle(color = Color.White, fontSize = 13.sp),
        cursorBrush = SolidColor(Palette.accent),
        keyboardOptions = KeyboardOptions(imeAction = action),
        keyboardActions = KeyboardActions(onAny = { submit() }),
        modifier = modifier.semantics { contentDescription = hint },
        decorationBox = { field ->
            Box {
                if (value.isEmpty()) Text(hint, fontSize = 13.sp, color = Color.White.copy(alpha = 0.4f))
                field()
            }
        },
    )
}

/**
 * A muted preview from the app's assets that plays over and over, from
 * `EffectPreviews` or `TransitionPreviews` (the iPhone's own folders,
 * linked into the assets). Only the tiles on screen hold a player: a lazy
 * row or grid releases the view of a tile that scrolls away.
 */
@Composable
fun LoopingVideo(name: String, modifier: Modifier) {
    key(name) {
        AndroidView(
            factory = { context -> LoopingVideoView(context, name) },
            modifier = modifier.background(Palette.white(0.18)),
            onRelease = { it.release() },
        )
    }
}

/** The asset folders a preview may be in. */
private val previewFolders = listOf("EffectPreviews", "TransitionPreviews")

/**
 * Plays a preview from the APK's assets, filling its square as the iOS
 * player layer does. The preview is decoration: it never asks for audio
 * focus and plays at no volume, so it stops no other sound.
 */
private class LoopingVideoView(context: Context, private val name: String) :
    TextureView(context),
    TextureView.SurfaceTextureListener {
    private var player: MediaPlayer? = null
    private var surface: Surface? = null
    private var videoWidth = 0
    private var videoHeight = 0

    init {
        // Clear until the first frame, so the grey behind shows.
        isOpaque = false
        surfaceTextureListener = this
    }

    override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) = play(texture)

    override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) = fill()

    override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
        release()
        return true
    }

    override fun onSurfaceTextureUpdated(texture: SurfaceTexture) = Unit

    /** A missing or unreadable preview leaves the tile grey, as on iOS. */
    private fun play(texture: SurfaceTexture) {
        release()
        val output = Surface(texture)
        val media = MediaPlayer()
        try {
            val file = previewFolders.firstNotNullOfOrNull { folder ->
                runCatching { context.assets.openFd("$folder/$name") }.getOrNull()
            } ?: error("no preview $name")
            file.use { media.setDataSource(it.fileDescriptor, it.startOffset, it.length) }
            media.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_MOVIE)
                    .build(),
            )
            media.setVolume(0f, 0f)
            media.isLooping = true
            media.setSurface(output)
            media.setOnVideoSizeChangedListener { _, wide, tall ->
                videoWidth = wide
                videoHeight = tall
                fill()
            }
            media.setOnPreparedListener { it.start() }
            media.prepareAsync()
        } catch (error: Exception) {
            media.release()
            output.release()
            return
        }
        player = media
        surface = output
    }

    /** Scale the picture to cover the view, cropping the overflow evenly. */
    private fun fill() {
        if (videoWidth <= 0 || videoHeight <= 0 || width <= 0 || height <= 0) return
        val scale = maxOf(width.toFloat() / videoWidth, height.toFloat() / videoHeight)
        val matrix = Matrix()
        matrix.setScale(
            videoWidth * scale / width,
            videoHeight * scale / height,
            width / 2f,
            height / 2f,
        )
        setTransform(matrix)
    }

    fun release() {
        player?.release()
        player = null
        surface?.release()
        surface = null
    }
}
