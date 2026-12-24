package com.scytheralpha.cutlass_android

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.isImeVisible
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.material3.LocalTextStyle
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Dp
import kotlin.math.floor
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalAccessibilityManager
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.io.File
import java.util.UUID
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.ProjectSummary
import uniffi.cutlass_ffi_bindings.SpeechStage
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.ToolItem
import uniffi.cutlass_ffi_bindings.ToolKind
import uniffi.cutlass_ffi_bindings.clock
import uniffi.cutlass_ffi_bindings.toolBar

/** The tool panel open over the tool bar. */
sealed interface Panel {
    data object Volume : Panel
    data object Speed : Panel
    data object Effects : Panel
    data object Filters : Panel
    data object Adjust : Panel
    data object Ratio : Panel
    data object Background : Panel
    data object Graphs : Panel
    data object Animations : Panel
    data object Fade : Panel
    data object Opacity : Panel
    data object Mask : Panel
    data object Stickers : Panel
    data object Draw : Panel
    data object ShapeStyle : Panel
    data object Basic : Panel
    data object Slip : Panel
    data object Frameless : Panel
    data object Layers : Panel
    data object Template : Panel
    data object TemplateMark : Panel
    data object CaptionList : Panel
    data object CaptionPresets : Panel
    data object TextToSpeech : Panel

    /** The Captions tool's question: hear the speech, or bring in a file. */
    data object CaptionsChoice : Panel
    data object Crop : Panel
    data object ChromaKey : Panel
    data object Stabilize : Panel
    data object RemoveBg : Panel
    data object AiRemove : Panel
    data object Retouch : Panel
    data object Tracking : Panel
    data object Deflicker : Panel
    data object Reframe : Panel
    data object Normalize : Panel
    data object FillChannel : Panel
    data object VoiceChanger : Panel
    data object ReduceNoise : Panel
    data object EnhanceVoice : Panel
    data object IsolateVoice : Panel
    data object ClipEffects : Panel
    data object EffectSettings : Panel
    data object EffectTarget : Panel
    data object Transitions : Panel

    /** Add text, or change the text clip with this id. */
    data class Text(val clip: String?) : Panel
}

/** Whether this panel picks on the preview. */
val Panel?.picks: Boolean get() = this == Panel.RemoveBg || this == Panel.AiRemove || this == Panel.Tracking

/** What a tool asks the system to pick. */
enum class Pick { OVERLAY, SOUND, REPLACE, REPLACE_SOUND, EXTRACT_SOUND }

/**
 * The editor: preview on top, the transport, the timeline, then the tools.
 * All of it is laid out left to right under every language: the timeline,
 * the preview's handles and the panels' sliders and curves place things by
 * time and by the canvas ([LeftToRight]).
 */
@Composable
fun EditorScreen(project: ProjectSummary, home: () -> Unit) =
    EditorScreen(project, { EditorModel(project.path, it) }, home)

/** [EditorScreen] over the editor `open` makes, for a test to hold. */
@Composable
internal fun EditorScreen(project: ProjectSummary, open: (CoroutineScope) -> EditorModel, home: () -> Unit) {
    LeftToRight { EditorScreenLaidOut(project, open, home) }
}

/**
 * What a tool panel sets up only while it is open ends with it, whatever
 * closed it: its check, system Back, another clip tapped or the editor
 * left. Kept with the screen, not in the panel: the panel's page stays for
 * the length of its fade, when the next one may be open already, and is
 * made anew when the phone is turned.
 */
@Composable
private fun PanelEnds(model: EditorModel, panel: Panel?) {
    if (panel.picks || panel == Panel.Mask) {
        DisposableEffect(panel, model.selectedClip) {
            onDispose { if (panel == Panel.Mask) model.leaveMask() else model.leavePicking() }
        }
    }
    if (panel == Panel.TextToSpeech) {
        DisposableEffect(model) { onDispose { model.closeVoice() } }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EditorScreenLaidOut(project: ProjectSummary, open: (CoroutineScope) -> EditorModel, home: () -> Unit) {
    val scope = rememberCoroutineScope()
    val model = remember(project.path) { open(scope) }
    // Where the playhead was, kept across Android ending the process in the
    // background. The project reopens there with nothing selected.
    var keptPlayhead by rememberSaveable(project.path) { mutableLongStateOf(0L) }
    var restored by remember(project.path) { mutableStateOf(false) }
    LaunchedEffect(model.isOpening) {
        if (!model.isOpening && !restored) {
            restored = true
            if (keptPlayhead > 0) model.seek(keptPlayhead)
        }
    }
    // Kept from a flow, not read in the screen's body, so the screen does
    // not compose again on every frame while playing.
    LaunchedEffect(model) {
        snapshotFlow { model.playheadUs }.collect { if (restored) keptPlayhead = it }
    }
    var panel by remember { mutableStateOf<Panel?>(null) }
    // The bar shown while nothing is selected.
    var openBar by remember { mutableStateOf(ToolBar.ROOT) }
    // The bar a tool on the selected clip's bar opened, such as Sound.
    var clipBar by remember { mutableStateOf<ToolBar?>(null) }
    var exporting by remember { mutableStateOf(false) }
    var fullScreen by remember { mutableStateOf(false) }
    var covering by remember { mutableStateOf(false) }
    val context = LocalContext.current

    val picker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickMultipleVisualMedia(),
    ) { uris -> importPicked(context, model, uris) }
    val overlayPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.PickMultipleVisualMedia(),
    ) { uris -> importPicked(context, model, uris, overlay = true) }
    val soundPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri -> importPicked(context, model, listOfNotNull(uri)) }
    val clipPick = rememberClipPickers(model)
    val panelPickers = rememberPanelPickers(model)
    val pick = { what: Pick ->
        when (what) {
            Pick.OVERLAY -> overlayPicker.launch(
                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo),
            )
            Pick.SOUND -> soundPicker.launch("audio/*")
            else -> clipPick(what)
        }
    }

    DisposableEffect(model) { onDispose { model.close() } }
    // After the line above, so that it ends first, with the project still open.
    PanelEnds(model, panel)
    // Home, another app or a call over the editor stops play: the playhead
    // would go on moving unseen and the sound play over whatever is in
    // front. An export is not play, and goes on.
    // Out of sight, the editor also gives back what it holds. The stop is
    // the cue for that, not Android's word that the app is hidden: on most
    // presses of Home that word comes a moment before the stop, with the
    // editor still counted as in sight, and is not said again after it.
    LifecycleEventEffect(Lifecycle.Event.ON_STOP) { model.rest() }
    val screen = LocalLifecycleOwner.current
    // What Android asks for later, still out of sight, is given too. Asked
    // late, the editor may be in sight again already.
    OnMemoryAsked { if (!screen.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) model.rest() }
    LifecycleEventEffect(Lifecycle.Event.ON_START) { model.wake() }
    if (PicksBench.on) {
        LaunchedEffect(model) { PicksBench.run(model) }
    }
    if (Bench.on) {
        val view = LocalView.current
        LaunchedEffect(model) { Bench.run(model, view) { panel = it } }
    }
    if (AIBench.on) {
        LaunchedEffect(model) { AIBench.run(model) }
    }
    if (GapsBench.on) {
        LaunchedEffect(model) { GapsBench.run(model) }
    }
    // Leaving stops a long job, so back asks first. Declared before the
    // layers' handler, which goes first while a layer is open.
    var leaving by remember { mutableStateOf(false) }
    BackHandler(enabled = model.jobRunning != null) { leaving = true }
    // System back steps out one layer at a time: the open panel, then the
    // selection, then a sub bar. Only then does it leave for the projects.
    BackHandler(
        enabled = panel != null || model.selectedClip != null || model.picked != null ||
            openBar != ToolBar.ROOT || model.compoundDepth > 0,
    ) {
        when {
            panel != null -> panel = null
            model.selectedClip != null && clipBar != null -> clipBar = null
            model.selectedClip != null -> model.selectedClip = null
            model.picked != null -> model.picked = null
            model.compoundDepth > 0 && openBar == ToolBar.ROOT -> model.leaveCompound()
            else -> openBar = ToolBar.ROOT
        }
    }
    LaunchedEffect(model.selectedClip) {
        clipBar = null
        if (model.selectedClip == null && panel !is Panel.Text && panel != Panel.Effects &&
            panel != Panel.Filters &&
            panel != Panel.Ratio && panel != Panel.Background &&
            panel != Panel.Stickers && panel != Panel.Draw &&
            panel != Panel.Transitions
        ) {
            panel = null
        }
        if (model.selectedClip != null && (panel == Panel.Transitions || panel == Panel.Slip)) panel = null
    }
    // A tapped cut opens the transitions; any other panel lets the cut go.
    LaunchedEffect(model.selectedCut) { if (model.selectedCut != null) panel = Panel.Transitions }
    LaunchedEffect(panel) { if (panel != Panel.Transitions) model.selectedCut = null }
    LaunchedEffect(panel) { panel?.let { RustGuard.panelOpened(it.toString()) } }

    Box(
        Modifier
            .fillMaxSize()
            .background(Palette.editor)
            .windowInsetsPadding(WindowInsets.safeDrawing),
    ) {
        Column(Modifier.fillMaxSize()) {
            TitleBar(
                title = project.name,
                background = Palette.editor,
                leading = {
                    Box(
                        Modifier
                            .size(44.dp)
                            .clickable {
                                model.pause()
                                if (model.jobRunning != null) leaving = true else home()
                            }
                            .semantics { contentDescription = "Home" },
                        contentAlignment = Alignment.Center,
                    ) { HugeIcon("home", tint = Palette.text) }
                },
                trailing = {
                    val enabled = model.hasClips && !model.isOpening
                    Text(
                        "Export",
                        color = Palette.buttonInk,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 15.sp,
                        lineHeight = 1.2.em,
                        maxLines = 1,
                        modifier = Modifier
                            .alpha(if (model.hasClips) 1f else 0.4f)
                            .padding(end = 6.dp)
                            .heightIn(min = 30.dp)
                            .background(Palette.button, CircleShape)
                            .clickable(role = Role.Button, enabled = enabled) {
                                model.pause()
                                // Words typed and not sent yet are for the movie: this tap
                                // does not take the cursor from their field.
                                model.sendTyped()
                                // A clip cut only to show what was tapped is not for the movie.
                                if (model.picks.cut != null) panel = null
                                exporting = true
                            }
                            .wrapContentHeight()
                            .padding(horizontal = 12.dp),
                    )
                },
            )
            // The transport, timeline and tool bar under the preview, or
            // beside it on a phone held sideways, where a preview on top
            // would leave the timeline one row tall.
            // While the keyboard is up the preview gives the panel the
            // room the timeline had, so a panel's search keeps its tiles in
            // view above the keyboard, as on the iPhone.
            val keyboardUp = WindowInsets.isImeVisible
            val sideways = LocalConfiguration.current.let { it.screenWidthDp > it.screenHeightDp }
            val sizer = rememberPreviewSizer()
            val controls: @Composable ColumnScope.() -> Unit = {
                Transport(
                    model,
                    openGraphs = { panel = Panel.Graphs },
                    openFullScreen = {
                        model.sendTyped()
                        fullScreen = true
                    },
                )
                CompoundStrip(model)
                if (!sideways && !keyboardUp) TimelineGrip(sizer)
                TimelineStrip(
                    model = model,
                    onAdd = {
                        picker.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageAndVideo),
                        )
                    },
                    modifier = Modifier
                        .then(if (keyboardUp) Modifier.height(0.dp) else Modifier.weight(1f))
                        .fillMaxWidth()
                        .measuredFor(sizer, preview = false)
                        .background(Palette.strip),
                    openCover = {
                        model.pause()
                        model.sendTyped()
                        covering = true
                    },
                    addAudio = {
                        model.selectedClip = null
                        openBar = ToolBar.AUDIO
                    },
                    addText = {
                        model.selectedClip = null
                        panel = Panel.Text(null)
                    },
                )
                CompositionLocalProvider(
                    LocalPanelsCovered provides (exporting || fullScreen || covering),
                    LocalPanelPickers provides panelPickers,
                ) {
                    Bottom(
                        model = model,
                        panel = panel,
                        setPanel = { panel = it },
                        openBar = openBar,
                        setOpenBar = { openBar = it },
                        clipBar = clipBar,
                        setClipBar = { clipBar = it },
                        pick = pick,
                    )
                }
            }
            if (sideways) {
                Row(Modifier.weight(1f).fillMaxWidth()) {
                    Preview(model, Modifier.weight(0.42f).fillMaxHeight(), panel == Panel.Mask, panel == Panel.Draw, picking = panel.picks) { panel = Panel.Text(it) }
                    Column(Modifier.weight(0.58f).fillMaxHeight(), content = controls)
                }
            } else {
                Preview(
                    model,
                    area = if (keyboardUp) Modifier.fillMaxWidth().weight(1f) else null,
                    masking = panel == Panel.Mask,
                    drawing = panel == Panel.Draw,
                    picking = panel.picks,
                    sizer = sizer,
                ) { panel = Panel.Text(it) }
                controls()
            }
        }
        Column(Modifier.align(Alignment.TopCenter), horizontalAlignment = Alignment.CenterHorizontally) {
            SpeechBanner(model)
            VoiceBanner(model, hidden = panel == Panel.TextToSpeech)
            AIBanner(model)
            NoticeBanner(model, Modifier)
        }
    }
    // Always here, so its file picker still hears the file after the question closes.
    CaptionsChooser(model, open = panel == Panel.CaptionsChoice) { panel = null }
    PicksModelQuestion(model)
    if (leaving) {
        LeaveQuestion(
            job = model.jobRunning,
            stay = { leaving = false },
            leave = {
                leaving = false
                home()
            },
        )
    }
    if (model.askSpeechModel) {
        SpeechModelQuestion(model)
    }
    AIModelQuestion(model)
    if (exporting) {
        ExportSheet(model = model, name = project.name, onDismiss = { exporting = false })
    }
    if (fullScreen) {
        FullScreenPreview(model) { fullScreen = false }
    }
    if (covering) {
        CoverSheet(model) { covering = false }
    }
}

/**
 * The preview. Given no `area`, it fits 16:10 into the width but never past
 * this share of the screen's height; given one, as beside the timeline on a
 * phone held sideways, it fills it. The canvas inside keeps its own ratio
 * either way.
 */
@Composable
private fun Preview(
    model: EditorModel,
    area: Modifier? = null,
    masking: Boolean = false,
    drawing: Boolean = false,
    picking: Boolean = false,
    sizer: PreviewSizer? = null,
    editText: (String) -> Unit,
) {
    val tallest = (LocalConfiguration.current.screenHeightDp * 0.45f).dp
    BoxWithConstraints(area ?: Modifier.fillMaxWidth()) {
        val canvasFirst = area == null && model.canvasAspect < 1.6f ||
            area != null && model.canvasAspect < maxWidth / maxHeight
        Box(
            Modifier
                .fillMaxWidth()
                .then(if (area == null) Modifier.height(sizer?.height ?: minOf(maxWidth / 1.6f, tallest)) else Modifier.fillMaxHeight())
                .then(if (sizer != null) Modifier.measuredFor(sizer, preview = true) else Modifier)
                // A box larger than the preview stays inside it.
                .clipToBounds()
                .background(Palette.editor),
            contentAlignment = Alignment.Center,
        ) {
            // Lighter than the canvas, so the canvas shows its ratio.
            Box(
                Modifier
                    .aspectRatio(model.canvasAspect, matchHeightConstraintsFirst = canvasFirst)
                    .background(Color.Black)
                    .benchSpot("stage"),
            ) {
                PreviewSurface(model, Modifier.fillMaxSize())
                if (drawing) {
                    DrawOverlay(model)
                } else if (masking) {
                    MaskOverlay(model)
                } else if (picking && model.picks.finger != null && model.selectedClip != null) {
                    PicksOverlay(model)
                } else if (!model.isPlaying) {
                    StageOverlay(model = model, editText = editText)
                }
            }
            if (shownAfterWait(model.isOpening || model.isImporting)) {
                CircularProgressIndicator(color = Color.White, modifier = Modifier.size(32.dp))
            }
        }
    }
}

/**
 * Whether a wait that is still `busy` has lasted [SPINNER_WAIT_MS]: a
 * project opens on a Pixel 6 Pro in about 0.1 s, and a spinner shown for
 * that long only flashes.
 */
@Composable
private fun shownAfterWait(busy: Boolean): Boolean {
    var waited by remember { mutableStateOf(false) }
    LaunchedEffect(busy) {
        waited = false
        if (busy) {
            delay(SPINNER_WAIT_MS)
            waited = true
        }
    }
    return busy && waited
}

private const val SPINNER_WAIT_MS = 300L

/**
 * The clock on the left, play pinned to the middle so it never moves with
 * the clock, undo and redo on the right. A selected picture or title adds
 * the keyframe button before undo, and the Graphs button when the playhead
 * is between two of its keyframes.
 */
@Composable
private fun Transport(model: EditorModel, openGraphs: () -> Unit, openFullScreen: () -> Unit) {
    CompositionLocalProvider(LocalContentColor provides Color.White) {
        Box(
            Modifier
                .fillMaxWidth()
                .benchDraw("transport")
                .padding(horizontal = 16.dp, vertical = 10.dp),
        ) {
            // Kept left of play, 14 dp each side of the middle: the clock takes
            // a second line where large text would run it under the button.
            Row(
                Modifier.align(Alignment.CenterStart).fillMaxWidth(0.5f).padding(end = 18.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(Modifier.alpha(if (model.hasClips) 1f else 0.4f)) {
                    IconButton("fullScreen", "Full screen", size = 20, enabled = model.hasClips, onClick = openFullScreen)
                }
                Spacer(Modifier.width(10.dp))
                // The clock shows whole seconds, so play recomposes it once a second, not every frame.
                val second by remember(model) { derivedStateOf { model.playheadUs / 1_000_000 } }
                Text(
                    clock(second * 1_000_000) + " / " + clock(model.durationUs),
                    color = Color.White.copy(alpha = 0.7f),
                    fontSize = 13.sp,
                    lineHeight = 1.2.em,
                    style = androidx.compose.ui.text.TextStyle(
                        fontFeatureSettings = "tnum",
                    ),
                )
            }
            Row(Modifier.align(Alignment.CenterEnd), verticalAlignment = Alignment.CenterVertically) {
                val keys = model.keys
                if (keys != null && keys.inSpan) {
                    IconButton("graphs", "Graphs", onClick = openGraphs)
                    Spacer(Modifier.width(16.dp))
                }
                if (keys != null) {
                    Box(contentAlignment = Alignment.Center) {
                        IconButton(
                            "keyframe",
                            if (keys.here) "Remove keyframe" else "Add keyframe",
                        ) { model.toggleKeyframe() }
                        Text(
                            if (keys.here) "−" else "+",
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            color = Color.White,
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .offset(x = 5.dp, y = (-5).dp),
                        )
                    }
                    Spacer(Modifier.width(16.dp))
                }
                if (keys == null) {
                    val linkage = model.rememberLinkage()
                    Box(
                        Modifier
                            .clickable { model.toggleLinkage(!linkage) }
                            .padding(2.dp)
                            .semantics {
                                contentDescription = "Linkage"
                                stateDescription = if (linkage) "On" else "Off"
                            },
                    ) {
                        HugeIcon(
                            if (linkage) "linkage" else "unlink",
                            tint = if (linkage) Palette.accent else Color.White,
                        )
                    }
                    Spacer(Modifier.width(16.dp))
                }
                UndoButton(model)
                Spacer(Modifier.width(16.dp))
                IconButton("redo", "Redo") { model.redo() }
            }
            Box(Modifier.align(Alignment.Center).alpha(if (model.hasClips) 1f else 0.4f)) {
                IconButton(
                    if (model.isPlaying) "pause" else "play",
                    if (model.isPlaying) "Pause" else "Play",
                    size = 24,
                    enabled = model.hasClips,
                ) { model.togglePlay() }
            }
        }
    }
}

/** A bare glyph that answers a tap, labelled for TalkBack. */
@Composable
fun IconButton(
    icon: String,
    label: String,
    size: Int = 22,
    enabled: Boolean = true,
    onClick: () -> Unit,
) {
    Box(
        Modifier
            .clickable(enabled = enabled, onClick = onClick)
            .padding(2.dp)
            .semantics { contentDescription = label },
        contentAlignment = Alignment.Center,
    ) { HugeIcon(icon, size = size.dp) }
}

/**
 * What the bottom shows at one moment. A change of [key] slides the new
 * content in over the old; anything else that changes is drawn in place.
 */
private data class BottomShown(
    val key: Any,
    val panel: Panel?,
    val openBar: ToolBar,
    val clipBar: ToolBar?,
    val selectionBar: ToolBar?,
    val selection: Clip?,
    val picked: Boolean,
    val cut: Boolean,
)

/**
 * A panel when one is open, the selected clip's bar, else the bar the root
 * tools opened. Rust lists every bar.
 */
@Composable
internal fun Bottom(
    model: EditorModel,
    panel: Panel?,
    setPanel: (Panel?) -> Unit,
    openBar: ToolBar,
    setOpenBar: (ToolBar) -> Unit,
    clipBar: ToolBar?,
    setClipBar: (ToolBar?) -> Unit,
    pick: (Pick) -> Unit,
) {
    val done = { setPanel(null) }
    val selectionBar = model.selectionBar
    val selection = model.selection
    // One key per thing the bottom can show, so a change slides.
    val key: Any = when {
        panel is Panel.Text -> "text:${panel.clip}"
        panel != null && panel !is Panel.Volume && panel !is Panel.Speed -> panel
        panel != null && selection != null -> panel
        model.picked != null -> "picked"
        selectionBar != null && clipBar != null -> "clip:$clipBar"
        selectionBar != null -> selectionBar
        else -> "open:$openBar"
    }
    // During a change the old content and the new are both on screen. Each
    // draws from what it was shown for, never from the newest values: drawn
    // from those, the leaving copy became a second copy of the new panel,
    // and its leaving undid what the real one had set up (Slip's drag).
    // Slip's drag goes with what was asked for, not with the page: the page
    // that leaves stays for the length of its fade, and a drag begun then
    // moves the clip again and no longer slides its footage.
    val slipping = selection?.id?.takeIf { panel == Panel.Slip }
    DisposableEffect(slipping) {
        model.slipClip = slipping
        onDispose {}
    }
    val now = BottomShown(
        key, panel, openBar, clipBar, selectionBar, selection,
        picked = model.picked != null,
        cut = model.selectedCut != null,
    )
    AnimatedContent(
        targetState = now,
        modifier = Modifier.benchDraw("bottom"),
        transitionSpec = {
            (slideInVertically(tween(200)) { it / 3 } + fadeIn(tween(200))) togetherWith
                fadeOut(tween(120))
        },
        contentKey = { it.key },
        label = "bottom",
    ) { shown ->
        val panel = shown.panel
        val openBar = shown.openBar
        val clipBar = shown.clipBar
        val selectionBar = shown.selectionBar
        val selection = shown.selection
        val use: (ToolItem) -> Unit = { tool ->
            // A clip's bar opens a bar of its own, and goes back to it.
            val open: (ToolBar) -> Unit = if (selectionBar != null) setClipBar else setOpenBar
            useTool(tool, model, setPanel, open, pick)
        }
        when {
            panel == Panel.Effects -> EffectsPanel(model, done)
            panel == Panel.Filters -> FiltersPanel(model, done)
            panel == Panel.Adjust && selection != null -> AdjustPanel(model, selection.id, done)
            panel == Panel.Ratio -> RatioPanel(model, done)
            panel == Panel.Background -> BackgroundPanel(model, done)
            panel == Panel.Animations -> AnimationsPanel(model, done)
            panel == Panel.Graphs -> GraphsPanel(model, done)
            panel is Panel.Text -> TextPanel(model, panel.clip, done)
            panel == Panel.Volume && selection != null -> VolumePanel(model, selection, done)
            panel == Panel.Speed && selection != null -> SpeedPanel(model, selection, done)
            panel == Panel.Fade && selection != null -> FadePanel(model, selection, done)
            panel == Panel.Opacity && selection != null -> OpacityPanel(model, selection, done)
            panel == Panel.Mask && selection != null -> MaskPanel(model, done)
            panel == Panel.Stickers -> StickersPanel(model, done)
            panel == Panel.Draw -> DrawPanel(model, done)
            panel == Panel.ShapeStyle && selection != null -> ShapeStylePanel(model, selection.id, done)
            panel == Panel.Basic && selection != null -> BasicPanel(model, selection.id, done)
            panel == Panel.Slip && selection != null -> key(selection.id) { SlipPanel(model, selection.id, done) }
            panel == Panel.Frameless && selection != null -> key(selection.id) { FramelessPanel(model, selection.id, done) }
            panel == Panel.Layers && selection != null -> LayersPanel(model, selection.id, done)
            panel == Panel.Template && selection != null -> TemplatePanel(model, selection.id, done)
            panel == Panel.TemplateMark && selection != null -> TemplateMarkPanel(model, selection.id, done)
            panel == Panel.CaptionList && selection != null -> CaptionListPanel(model, selection.id, done)
            panel == Panel.CaptionPresets && selection != null -> CaptionPresetsPanel(model, selection.id, done)
            panel == Panel.TextToSpeech && selection != null -> TextToSpeechPanel(model, selection.id, done)
            panel == Panel.Crop && selection != null -> CropPanel(model, done)
            panel == Panel.ChromaKey && selection != null -> key(selection.id) { ChromaPanel(model, selection.id, done) }
            panel == Panel.Stabilize && selection != null -> key(selection.id) { StabilizePanel(model, selection.id, done) }
            panel == Panel.RemoveBg && selection != null -> key(selection.id) { RemoveBgPanel(model, selection.id, done) }
            panel == Panel.AiRemove && selection != null -> key(selection.id) { AiRemovePanel(model, selection.id, done) }
            panel == Panel.Retouch && selection != null -> key(selection.id) { RetouchPanel(model, selection.id, done) }
            panel == Panel.Tracking && selection != null -> key(selection.id) { TrackingPanel(model, selection.id, done) }
            panel == Panel.Deflicker && selection != null -> key(selection.id) { DeflickerPanel(model, selection.id, done) }
            panel == Panel.Reframe && selection != null -> key(selection.id) { ReframePanel(model, selection.id, done) }
            panel == Panel.Normalize && selection != null -> key(selection.id) { NormalizePanel(model, selection.id, done) }
            panel == Panel.FillChannel && selection != null -> key(selection.id) { FillChannelPanel(model, selection.id, done) }
            panel == Panel.VoiceChanger && selection != null -> key(selection.id) { VoiceChangerPanel(model, selection.id, done) }
            panel == Panel.ReduceNoise && selection != null -> key(selection.id) { ReduceNoisePanel(model, selection.id, done) }
            panel == Panel.EnhanceVoice && selection != null -> key(selection.id) { EnhanceVoicePanel(model, selection.id, done) }
            panel == Panel.IsolateVoice && selection != null -> key(selection.id) { IsolateVoicePanel(model, selection.id, done) }
            panel == Panel.ClipEffects && selection != null -> key(selection.id) {
                EffectsPanel(model, done, title = "Effects", pick = model::addClipEffect)
            }
            panel == Panel.EffectSettings && selection != null -> key(selection.id) {
                EffectSettingsPanel(model, selection.id, done)
            }
            panel == Panel.EffectTarget && selection != null -> key(selection.id) {
                EffectTargetPanel(model, selection.id, done)
            }
            panel == Panel.Transitions && shown.cut -> TransitionsPanel(model, done)
            shown.picked -> ToolBarView(
                tools = toolBar(ToolBar.PICKED).map { tool ->
                    if (tool.kind == ToolKind.DESELECT_ALL) tool.copy(label = "${tool.label} (${model.picked?.size ?: 0})") else tool
                },
                back = { model.picked = null },
                tap = use,
            )
            selectionBar != null && clipBar != null -> ToolBarView(
                tools = toolBar(clipBar),
                back = { setClipBar(null) },
                tap = use,
            )
            selectionBar != null -> ToolBarView(
                tools = model.selectionTools(toolBar(selectionBar)),
                back = { model.selectedClip = null },
                tap = use,
            )
            else -> ToolBarView(
                tools = toolBar(openBar),
                back = if (openBar == ToolBar.ROOT) null else ({ setOpenBar(ToolBar.ROOT) }),
                tap = use,
            )
        }
    }
}

/** Open a bar, act, or say the tool is not ready yet. */
private fun useTool(
    tool: ToolItem,
    model: EditorModel,
    setPanel: (Panel?) -> Unit,
    setOpenBar: (ToolBar) -> Unit,
    pick: (Pick) -> Unit,
) {
    tool.opens?.let {
        setOpenBar(it)
        return
    }
    if (!tool.ready) {
        model.say("${tool.label} is coming soon")
        return
    }
    when (tool.kind) {
        ToolKind.EDIT -> model.editUnderPlayhead()
        ToolKind.SPLIT -> model.split()
        ToolKind.VOLUME -> setPanel(Panel.Volume)
        ToolKind.SPEED -> setPanel(Panel.Speed)
        ToolKind.ANIMATIONS -> setPanel(Panel.Animations)
        ToolKind.DELETE -> if (model.picked != null) model.deletePicked() else model.deleteClip()
        ToolKind.MULTI_SELECT -> model.startPicking()
        ToolKind.DESELECT_ALL -> model.picked = null
        ToolKind.COMPOUND -> model.compoundPicked()
        ToolKind.OPEN_COMPOUND -> model.openCompound()
        ToolKind.UNGROUP -> model.ungroupSelected()
        ToolKind.BASIC -> setPanel(Panel.Basic)
        ToolKind.SLIP -> model.selectedClip?.let { clip ->
            model.ask({ it.canSlip(clip) }) { can ->
                if (can.getOrNull() == true && model.selectedClip == clip) {
                    setPanel(Panel.Slip)
                } else {
                    model.say("Only a video or sound clip slips")
                }
            }
        }
        ToolKind.FRAMELESS -> setPanel(Panel.Frameless)
        ToolKind.LAYERS -> setPanel(Panel.Layers)
        ToolKind.ADD_TEXT -> setPanel(Panel.Text(null))
        ToolKind.EDIT_TEXT -> setPanel(Panel.Text(model.selectedClip))
        ToolKind.MIRROR -> model.selectedClip?.let(model::toggleMirror)
        ToolKind.ROTATE -> model.selectedClip?.let(model::turn)
        ToolKind.REVERSE -> model.reverseSelected()
        ToolKind.CROP -> setPanel(Panel.Crop)
        ToolKind.FREEZE -> model.freezeSelected()
        // The Audio bar takes a video's sound; a clip gives up its own.
        ToolKind.EXTRACT_AUDIO -> if (model.selectedClip == null) pick(Pick.EXTRACT_SOUND) else model.extractOrRecoverAudio()
        ToolKind.BEATS -> model.selectedClip?.let(model::toggleBeat)
        ToolKind.SPLICE -> model.selectedClip?.let(model::toMain)
        ToolKind.FADE -> setPanel(Panel.Fade)
        ToolKind.OPACITY -> setPanel(Panel.Opacity)
        ToolKind.MASK -> {
            model.pause()
            model.maskTool = MaskTool.HANDLES
            setPanel(Panel.Mask)
        }
        ToolKind.DUPLICATE -> if (model.picked != null) model.duplicatePicked() else model.duplicateSelected()
        ToolKind.UNLINK -> model.toggleLink()
        ToolKind.REPLACE -> pick(if (model.selectionBar == ToolBar.AUDIO_CLIP) Pick.REPLACE_SOUND else Pick.REPLACE)
        ToolKind.CHROMA_KEY -> setPanel(Panel.ChromaKey)
        ToolKind.STABILIZE -> setPanel(Panel.Stabilize)
        ToolKind.REMOVE_BG -> {
            model.pause()
            setPanel(Panel.RemoveBg)
        }
        ToolKind.AI_REMOVE -> {
            model.pause()
            setPanel(Panel.AiRemove)
        }
        ToolKind.RETOUCH -> {
            model.pause()
            setPanel(Panel.Retouch)
        }
        ToolKind.TRACKING -> {
            model.pause()
            setPanel(Panel.Tracking)
        }
        ToolKind.DEFLICKER -> setPanel(Panel.Deflicker)
        ToolKind.AUTO_REFRAME -> setPanel(Panel.Reframe)
        ToolKind.AUTO_BEATS -> model.autoBeats()
        ToolKind.NORMALIZE -> setPanel(Panel.Normalize)
        ToolKind.FILL_CHANNEL -> setPanel(Panel.FillChannel)
        ToolKind.VOICE_CHANGER -> setPanel(Panel.VoiceChanger)
        ToolKind.REDUCE_NOISE -> setPanel(Panel.ReduceNoise)
        ToolKind.ENHANCE_VOICE -> setPanel(Panel.EnhanceVoice)
        ToolKind.ISOLATE_VOICE -> setPanel(Panel.IsolateVoice)
        ToolKind.ADD_OVERLAY -> pick(Pick.OVERLAY)
        ToolKind.IMPORT_SOUND -> pick(Pick.SOUND)
        ToolKind.VIDEO_EFFECTS -> setPanel(Panel.Effects)
        ToolKind.ASPECT_RATIO -> {
            model.selectedClip = null
            setPanel(Panel.Ratio)
        }
        ToolKind.BACKGROUND -> {
            model.selectedClip = null
            setPanel(Panel.Background)
        }
        ToolKind.CAPTIONS -> setPanel(Panel.CaptionsChoice)
        ToolKind.CAPTION_LIST -> setPanel(Panel.CaptionList)
        ToolKind.CAPTION_PRESETS -> setPanel(Panel.CaptionPresets)
        ToolKind.TEXT_TO_SPEECH -> {
            model.pause()
            setPanel(Panel.TextToSpeech)
        }
        ToolKind.FILTERS -> setPanel(Panel.Filters)
        ToolKind.ADJUST -> {
            // The new layer is selected once the queued add lands; the panel waits for it.
            if (model.selectedClip == null) model.addAdjustment()
            setPanel(Panel.Adjust)
        }
        ToolKind.STICKERS -> setPanel(Panel.Stickers)
        ToolKind.DRAW -> {
            model.pause()
            model.selectedClip = null
            setPanel(Panel.Draw)
        }
        ToolKind.SHAPE_STYLE -> setPanel(Panel.ShapeStyle)
        ToolKind.TEMPLATE -> setPanel(Panel.Template)
        ToolKind.TEMPLATE_MARK -> setPanel(Panel.TemplateMark)
        ToolKind.EFFECTS -> setPanel(Panel.ClipEffects)
        ToolKind.EFFECT_SETTINGS -> setPanel(Panel.EffectSettings)
        ToolKind.EFFECT_TARGET -> setPanel(Panel.EffectTarget)
        else -> model.say("${tool.label} is coming soon")
    }
}

/**
 * One tool bar as Rust lists it: a back chevron when there is somewhere to
 * go back to, then the tools, scrolling sideways. A tool that does not work
 * yet is dimmed but still answers a tap.
 */
@Composable
fun ToolBarView(tools: List<ToolItem>, back: (() -> Unit)?, tap: (ToolItem) -> Unit) {
    CompositionLocalProvider(LocalContentColor provides Color.White) {
        Row(
            Modifier
                .fillMaxWidth()
                .background(Palette.tools)
                .padding(top = 10.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (back != null) {
                Box(
                    Modifier
                        .padding(start = 8.dp)
                        .size(width = 40.dp, height = 52.dp)
                        .background(Palette.raised, RoundedCornerShape(6.dp))
                        .clickable(onClick = back)
                        .semantics { contentDescription = "Back" },
                    contentAlignment = Alignment.Center,
                ) { HugeIcon("chevronLeft", size = 20.dp) }
            }
            Row(
                Modifier
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                // Larger text gets a taller bar, and a long name a wider place.
                val room = 68.dp * textGrowth()
                for (tool in tools) {
                    Column(
                        Modifier
                            .widthIn(min = 68.dp, max = room)
                            .heightIn(min = 52.dp)
                            .alpha(if (tool.ready) 1f else 0.4f)
                            .clickable(role = Role.Button) { tap(tool) }
                            .semantics { if (!tool.ready) stateDescription = "Not available yet" },
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterVertically),
                    ) {
                        // Link shows a whole link; Unlink, on a linked clip, a broken one.
                        HugeIcon(if (tool.kind == ToolKind.UNLINK && tool.label == "Link") "linkage" else tool.kind.icon)
                        ToolLabel(tool.label, room = room)
                    }
                }
            }
        }
    }
}

/**
 * A tool's name on one line, shrinking to 0.8 of its size before it is
 * cut, as on iOS. It is measured once at full size and the size worked out
 * from that, rather than by a step-by-step search, which laid out each
 * label up to a dozen times whenever the bar came back (200 ms a panel
 * close on the Note10+).
 */
@Composable
private fun ToolLabel(label: String, room: Dp) {
    val measurer = rememberTextMeasurer()
    val style = LocalTextStyle.current
    val density = LocalDensity.current
    val size = remember(label, style, density) {
        // Kept for the run: the bars show the same few names again and again.
        labelSizes.getOrPut(Triple(label, density.density, density.fontScale)) {
            val full = measurer.measure(label, style.copy(fontSize = 11.sp), maxLines = 1, softWrap = false).size.width
            val space = with(density) { room.toPx() }
            if (full <= space) {
                11f
            } else {
                // Down to the 0.2 step below the fit, as the search did.
                (floor(11f * space / full / 0.2f) * 0.2f).coerceAtLeast(8.8f)
            }
        }
    }
    Text(
        label,
        fontSize = size.sp,
        // The usual line at the usual size, and no more than larger text needs.
        lineHeight = with(density) { maxOf(24.dp, (size * 1.3f).sp.toDp()).toSp() },
        maxLines = 1,
        softWrap = false,
        textAlign = TextAlign.Center,
        color = Color.White,
    )
}

/** Each tool name's font size, by name and screen, once measured. */
private val labelSizes = HashMap<Triple<String, Float, Float>, Float>()

/** The name in `crates/icons/icons.txt`. */
val ToolKind.icon: String
    get() = when (this) {
        ToolKind.EDIT -> "scissors"
        ToolKind.AUDIO -> "audio"
        ToolKind.TEXT -> "text"
        ToolKind.EFFECTS -> "effects"
        ToolKind.OVERLAY -> "overlay"
        ToolKind.CAPTIONS -> "captions"
        ToolKind.FILTERS -> "filters"
        ToolKind.ADJUST -> "adjustments"
        ToolKind.STICKERS -> "stickers"
        ToolKind.ASPECT_RATIO -> "aspectRatio"
        ToolKind.BACKGROUND -> "background"
        ToolKind.SPLIT -> "split"
        ToolKind.VOLUME -> "volume"
        ToolKind.SPEED -> "speed"
        ToolKind.ANIMATIONS -> "animations"
        ToolKind.DELETE -> "delete"
        ToolKind.DUPLICATE -> "duplicate"
        ToolKind.REPLACE -> "replace"
        ToolKind.CROP -> "crop"
        ToolKind.MIRROR -> "mirror"
        ToolKind.ROTATE -> "rotate"
        ToolKind.REVERSE -> "reverse"
        ToolKind.FREEZE -> "freeze"
        ToolKind.EXTRACT_AUDIO -> "extractAudio"
        ToolKind.FADE -> "fade"
        ToolKind.OPACITY -> "opacity"
        ToolKind.MASK -> "mask"
        ToolKind.BEATS -> "beat"
        ToolKind.UNLINK -> "unlink"
        ToolKind.SPLICE -> "splice"
        ToolKind.ADD_OVERLAY -> "addOverlay"
        ToolKind.IMPORT_SOUND -> "importSound"
        ToolKind.RECORD -> "record"
        ToolKind.ADD_TEXT -> "addText"
        ToolKind.EDIT_TEXT -> "editText"
        ToolKind.DRAW -> "draw"
        ToolKind.VIDEO_EFFECTS -> "plugin"
        ToolKind.SHAPE_STYLE -> "shapes"
        ToolKind.BASIC -> "basic"
        ToolKind.LAYERS -> "layers"
        ToolKind.MULTI_SELECT -> "multiSelect"
        ToolKind.DESELECT_ALL -> "deselectAll"
        ToolKind.EFFECT_SETTINGS -> "settings"
        ToolKind.EFFECT_TARGET -> "overlay"
        ToolKind.CHROMA_KEY -> "chromaKey"
        ToolKind.STABILIZE -> "stabilize"
        ToolKind.REMOVE_BG -> "removeBg"
        ToolKind.AI_REMOVE -> "aiRemove"
        ToolKind.RETOUCH -> "retouch"
        ToolKind.TRACKING -> "tracking"
        ToolKind.DEFLICKER -> "deflicker"
        ToolKind.AUTO_REFRAME -> "autoReframe"
        ToolKind.AUTO_BEATS -> "autoBeats"
        ToolKind.TEMPLATE, ToolKind.TEMPLATE_MARK -> "templates"
        ToolKind.COMPOUND -> "compound"
        ToolKind.OPEN_COMPOUND -> "openCompound"
        ToolKind.UNGROUP -> "ungroup"
        ToolKind.SLIP -> "slip"
        ToolKind.FRAMELESS -> "frameless"
        ToolKind.CAPTION_LIST -> "subtitles"
        ToolKind.CAPTION_PRESETS -> "captionPresets"
        ToolKind.TEXT_TO_SPEECH -> "textToSpeech"
        ToolKind.SOUND -> "sound"
        ToolKind.NORMALIZE -> "normalize"
        ToolKind.FILL_CHANNEL -> "fillChannel"
        ToolKind.VOICE_CHANGER -> "voiceChanger"
        ToolKind.REDUCE_NOISE -> "reduceNoise"
        ToolKind.ENHANCE_VOICE -> "enhanceVoice"
        ToolKind.ISOLATE_VOICE -> "isolateVoice"
    }

/**
 * What Rust or a tool answered, in a white capsule at the top, read out by
 * a screen reader. It stays as long as its text takes to read, and longer
 * where the phone's "Time to read" setting asks for more.
 */
@Composable
internal fun NoticeBanner(model: EditorModel, modifier: Modifier) {
    val notice = model.notice
    val reader = LocalAccessibilityManager.current
    // By its id: the same refusal twice is read out both times.
    Spoken(notice?.text, modifier, which = notice?.id) {
        AnimatedVisibility(
            visible = notice != null,
            enter = slideInVertically { -it } + fadeIn(),
            exit = slideOutVertically { -it } + fadeOut(),
        ) {
            val shown = notice ?: return@AnimatedVisibility
            Text(
                shown.text,
                color = Color.Black,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 2,
                modifier = Modifier
                    .padding(top = 8.dp)
                    .background(Color.White, CircleShape)
                    .padding(horizontal = 14.dp, vertical = 8.dp)
                    .clearAndSetSemantics {},
            )
        }
    }
    LaunchedEffect(notice?.id) {
        if (notice == null) return@LaunchedEffect
        val stay = noticeMillis(notice.text)
        delay(reader?.calculateRecommendedTimeoutMillis(stay, containsText = true) ?: stay)
        if (model.notice == notice) model.clearNotice()
    }
}

/**
 * Write each picked item out of the photo picker into a fresh scratch folder
 * that keeps its own name, and hand it to Rust, which reads the file (what
 * it is, its upright size, and its length) and takes it into the project
 * by a move, so the item is written to the phone once.
 */
internal fun importPicked(
    context: Context,
    model: EditorModel,
    uris: List<Uri>,
    overlay: Boolean = false,
) {
    if (uris.isEmpty()) return
    model.importing {
        for (uri in uris) {
            val copy = copyPicked(context, uri)
            copy.onSuccess { file ->
                model.importScratch(file, overlay)
                // The import runs on the Rust queue and moves the copy into
                // the project: its folder, and the copy where it could not
                // be moved, go once that has run.
                model.afterSent { file.parentFile?.deleteRecursively() }
            }.onFailure { model.show(it) }
        }
        model.sent()
    }
}

/**
 * Copy the picked item into a new folder in the cache, off the main thread.
 * The caller removes the folder once the file is used. When the item could
 * not be read whole, or the screen left meanwhile, nobody has the folder, so
 * it goes here.
 */
internal suspend fun copyPicked(
    context: Context,
    uri: Uri,
    ownName: Boolean = false,
    most: Long = Long.MAX_VALUE,
): Result<File> {
    val folder = File(context.cacheDir, UUID.randomUUID().toString())
    var handed = false
    try {
        val copy = withContext(Dispatchers.IO) { runCatching { copyOut(context, uri, folder, ownName, most) } }
        handed = copy.isSuccess
        return copy
    } finally {
        if (!handed) withContext(NonCancellable + Dispatchers.IO) { folder.deleteRecursively() }
    }
}

/**
 * `ownName` keeps the name the provider gives whatever it ends in, for a
 * file Rust tells by an ending Android has no type for (.lrc). No more
 * than `most` bytes are written.
 */
private fun copyOut(context: Context, uri: Uri, folder: File, ownName: Boolean, most: Long): File {
    val called = context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { cursor -> if (cursor.moveToFirst()) cursor.getString(0) else null }
    val types = android.webkit.MimeTypeMap.getSingleton()
    val name = pickedName(called, { ownName || types.hasExtension(it) }) {
        context.contentResolver.getType(uri)?.let { types.getExtensionFromMimeType(it) }
    }
    val file = File(folder.apply { mkdirs() }, name)
    val input = context.contentResolver.openInputStream(uri)
        ?: throw IllegalStateException("The item could not be read")
    input.use { source -> file.outputStream().use { pour(source, it, most) } }
    return file
}

/**
 * The file name for a picked item its provider calls `name`. With no name,
 * or one that ends in no extension Android has a type for, as a file in the
 * cloud may have, it gets the `extension` of the item's type: Rust tells a
 * sticker's kind by it. What follows a dot is not always an extension:
 * "logo v1.2" and "Screenshot 2026.12.23" end in none, which `known` tells.
 * A name of dots alone is no name, and one that is only an extension
 * (".png") gets a stem, as Rust reads such a name as having none.
 */
internal fun pickedName(name: String?, known: (String) -> Boolean, extension: () -> String?): String {
    val given = name?.replace('/', '_')?.trim()?.trimEnd('.')?.ifBlank { null } ?: "picked"
    val own = if (given.startsWith('.')) "picked$given" else given
    val ending = own.substringAfterLast('.', "")
    if (ending.isNotEmpty() && known(ending.lowercase())) return own
    return extension()?.let { "$own.$it" } ?: own
}

/** The [EditorModel.jobRunning] of picked files still being copied in. */
internal const val IMPORTING = "Import"

/**
 * Asked before leaving the editor while a long job runs: leaving stops the
 * job, and what it has done so far is lost. Files being copied in stop too,
 * but the ones already in stay. A job that ended meanwhile leaves nothing to
 * ask.
 */
@Composable
private fun LeaveQuestion(job: String?, stay: () -> Unit, leave: () -> Unit) {
    if (job == null) {
        LaunchedEffect(Unit) { stay() }
        return
    }
    AlertDialog(
        onDismissRequest = stay,
        containerColor = Palette.panel,
        titleContentColor = Palette.text,
        textContentColor = Palette.muted,
        title = { Text(if (job == IMPORTING) "Leave before every file is in?" else "Stop $job?") },
        text = {
            Text(
                if (job == IMPORTING) {
                    "The files you picked are still being copied in. Leaving the project now leaves out the ones not in yet."
                } else {
                    "$job is still working. Leaving the project stops it, and what it has done so far is lost."
                },
            )
        },
        confirmButton = { TextButton(onClick = leave) { Text("Leave", color = Color(0xFFFF453A)) } },
        dismissButton = { TextButton(onClick = stay) { Text("Stay", color = Palette.text) } },
    )
}
