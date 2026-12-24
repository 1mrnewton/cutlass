package com.scytheralpha.cutlass_android

import android.graphics.Bitmap
import android.media.AudioManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.util.Log
import android.view.Choreographer
import android.view.Surface
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import java.io.File
import java.nio.ByteBuffer
import java.util.UUID
import kotlin.coroutines.resume
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import uniffi.cutlass_ffi_bindings.AnimationPreset
import uniffi.cutlass_ffi_bindings.Background
import uniffi.cutlass_ffi_bindings.DragSnap
import uniffi.cutlass_ffi_bindings.AdjustSlider
import uniffi.cutlass_ffi_bindings.CanvasRatio
import uniffi.cutlass_ffi_bindings.Clip
import uniffi.cutlass_ffi_bindings.RowGroup
import uniffi.cutlass_ffi_bindings.focusAfterSelect
import uniffi.cutlass_ffi_bindings.timelineLines
import uniffi.cutlass_ffi_bindings.timelineRows
import uniffi.cutlass_ffi_bindings.ClipMask
import uniffi.cutlass_ffi_bindings.ClipAnimations
import uniffi.cutlass_ffi_bindings.ClipFilter
import uniffi.cutlass_ffi_bindings.ClipState
import uniffi.cutlass_ffi_bindings.EffectChoice
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.EditorInterface
import uniffi.cutlass_ffi_bindings.FilterChoice
import uniffi.cutlass_ffi_bindings.FontAxis
import uniffi.cutlass_ffi_bindings.Frame
import uniffi.cutlass_ffi_bindings.Keyframes
import uniffi.cutlass_ffi_bindings.Lane
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.MaskHandles
import uniffi.cutlass_ffi_bindings.MoveLanding
import uniffi.cutlass_ffi_bindings.PresentStep
import uniffi.cutlass_ffi_bindings.ShapeStyle
import uniffi.cutlass_ffi_bindings.Snapshot
import uniffi.cutlass_ffi_bindings.SpeechProgress
import uniffi.cutlass_ffi_bindings.SpeechStage
import uniffi.cutlass_ffi_bindings.Stage
import uniffi.cutlass_ffi_bindings.TextInfo
import uniffi.cutlass_ffi_bindings.TextPattern
import uniffi.cutlass_ffi_bindings.TextStyle
import uniffi.cutlass_ffi_bindings.TextStyleChange
import uniffi.cutlass_ffi_bindings.Tick
import uniffi.cutlass_ffi_bindings.Tile
import uniffi.cutlass_ffi_bindings.TimelineLine
import uniffi.cutlass_ffi_bindings.ToolBar
import uniffi.cutlass_ffi_bindings.Wave
import uniffi.cutlass_ffi_bindings.animationPresets
import uniffi.cutlass_ffi_bindings.cropRatios
import uniffi.cutlass_ffi_bindings.effectChoices
import uniffi.cutlass_ffi_bindings.filterChoices
import uniffi.cutlass_ffi_bindings.flingStart
import uniffi.cutlass_ffi_bindings.flingStep
import uniffi.cutlass_ffi_bindings.maskShapes
import uniffi.cutlass_ffi_bindings.downloadSpeechModelOf
import uniffi.cutlass_ffi_bindings.backgroundDesignPoster as drawDesignPoster
import uniffi.cutlass_ffi_bindings.filterPoster as drawFilterPoster
import uniffi.cutlass_ffi_bindings.Font as FaceInfo

/**
 * The open project as the screens see it.
 *
 * Every edit goes through the Rust editor, which owns the draft and its
 * history. This model keeps what the screens draw: the rows, the length,
 * the playhead, and the picture at the playhead.
 *
 * Threads, as on iOS: every function here is called on the main thread,
 * and the state the screens read changes only there. The Rust calls go
 * through one ordered queue ([RustQueue]) whose answers come back on the
 * main thread in the order sent, so the interface never waits behind the
 * editor thread while it draws or plays. What the screens show of the
 * selection is read after each edit into this model's state; a panel's
 * own values come through [reading], which shows the last answer until
 * the new one lands. The picture is drawn by Rust straight into the
 * preview's `SurfaceView` ([PreviewSurface]) and never read back; play
 * steps it on the screen's beat from a thread of its own. A debug build
 * logs any Rust call still made on the main thread ([RustGuard]).
 */
class EditorModel(project: String, private val scope: CoroutineScope) {
    /** The project's folder. */
    private val path = project

    var lanes by mutableStateOf(emptyList<Lane>())
        private set

    private var focusValue by mutableStateOf<RowGroup?>(null)

    /**
     * The group of rows the timeline shows: null shows main and one row for each kind; a group
     * shows main and that kind's own rows. It follows the selection ([focusAfterSelect]).
     */
    var rowFocus: RowGroup?
        get() = focusValue
        set(value) {
            if (value != focusValue) {
                focusValue = value
                regroup()
            }
        }

    /** The rows the timeline draws, top first, as Rust groups [lanes]. */
    var rows by mutableStateOf(emptyList<ShownRow>())
        private set

    /** The kinds not open while one is, each a thin line by main. */
    var lines by mutableStateOf(emptyList<TimelineLine>())
        private set

    /** While a clip is held to move, the rows stay as they are; the focus catches up on release. */
    var holdingRows: Boolean = false
        set(value) {
            val was = field
            field = value
            if (was && !value) followSelection()
        }
    var durationUs by mutableLongStateOf(0L)
        private set
    private var playheadValue by mutableLongStateOf(0L)
    var playheadUs: Long
        get() = playheadValue
        private set(value) {
            if (value != playheadValue) {
                playheadValue = value
                if (selectedClip != null) followPlayhead()
            }
        }
    var picture by mutableStateOf<ImageBitmap?>(null)
        private set
    var canvasAspect by mutableStateOf(16f / 9f)
        private set

    /** The canvas ratios, Original first, as Rust sizes them for this project. */
    var ratios by mutableStateOf(emptyList<CanvasRatio>())
        private set

    /** What fills the canvas around the main clips. */
    // Named apart from setBackground(), which edits the draft.
    @set:JvmName("keepBackground")
    var background by mutableStateOf<Background>(Background.None)
        private set
    var isPlaying by mutableStateOf(false)
        private set

    /** Until the project is open and its clips and length are read. */
    var isOpening by mutableStateOf(true)
        private set
    var isImporting by mutableStateOf(false)
        private set
    var notice by mutableStateOf<Notice?>(null)
        private set

    private var selectedValue by mutableStateOf<String?>(null)
    var selectedClip: String?
        get() = selectedValue
        set(value) {
            if (value != selectedValue) {
                selectedValue = value
                refreshStage(now = true)
                followSelection()
            }
        }

    /** The clips picked with Multi-select, in the order picked; null when not picking. A tap on a clip adds or drops it. */
    var picked by mutableStateOf<List<String>?>(null)

    /**
     * The selected picture clip's box on the canvas, as the picture on
     * screen shows it. Text and sound have none.
     */
    var stage by mutableStateOf<Stage?>(null)
        private set

    /**
     * The box for the draft as it is now. After an edit it waits for the
     * picture drawn from that draft, so the box never runs ahead of it.
     */
    private var placed: Pair<String?, Stage?> = null to null

    /** The selected clip's keyframes; clips that take none have null. */
    var keys by mutableStateOf<Keyframes?>(null)
        private set

    /** The selected clip's in and out animations; clips that take none have null. */
    var animations by mutableStateOf<ClipAnimations?>(null)
        private set

    /** The Animations panel's presets; they never change. */
    val animationList: List<AnimationPreset> = animationPresets()

    /** The selected clip's masks, in the order they combine, as at the playhead. */
    var masks by mutableStateOf(emptyList<ClipMask>())
        private set

    /** The place of the mask in hand in [masks]. */
    var maskIndex by mutableIntStateOf(0)
        private set

    /** Where the mask in hand's knobs are on the canvas. */
    var maskHandles by mutableStateOf<MaskHandles?>(null)
        private set

    /** What a finger on the preview does while the Mask panel is open. */
    var maskTool by mutableStateOf(MaskTool.HANDLES)

    /** The brush width in canvas pixels. */
    var maskBrushSize by mutableStateOf(40.0)

    /** The pen outline drawn so far, in canvas pixels. */
    var penPoints by mutableStateOf(emptyList<Offset>())

    /** The Mask panel's shape tiles; they never change. */
    val maskShapeList = maskShapes()

    /** dp per microsecond on the timeline, as iOS uses points. Rust holds it inside what the cut allows. */
    var pixelSize by mutableStateOf(60.0 / 1_000_000)
        private set

    /** Ruler ticks and filmstrip tiles for the window around the playhead. */
    var ticks by mutableStateOf(emptyList<Tick>())
        private set
    var films by mutableStateOf(emptyMap<String, List<Tile>>())
        private set

    /** Each clip's sound over the window read, by clip id. */
    var waves by mutableStateOf(emptyMap<String, Wave>())
        private set

    /** Filmstrip pictures by tile key. */
    val thumbs = mutableStateMapOf<String, ImageBitmap>()

    /** The held pictures' sizes and order of use, for dropping the oldest. */
    internal val thumbLedger = ThumbLedger()

    data class Notice(val text: String, val id: String = UUID.randomUUID().toString())

    /** The faces text can be set in, as Rust found them. */
    var fonts by mutableStateOf(emptyList<FaceInfo>())
        private set

    /**
     * The Rust editor once open, for work on a thread of its own (filmstrip
     * pictures, a trim's frames); never call it on the main thread. Hidden
     * while an export holds its thread. Panels in other files (extension
     * functions, one file per feature, as on iOS) read through [reading]
     * or [ask] and edit through [edit], all queued.
     */
    internal val offMain: EditorInterface? get() = if (exporting) null else opened
    private var opened: EditorInterface? = null

    /** The editor without the debug watch, handed to an export. */
    private var raw: Editor? = null

    /** Why the project did not open, said again with what was then not done, so the reason is not lost under it. */
    private var openFailed: String? = null

    /** Done once the project has opened, or has failed to: [isOpening] for those who wait. */
    private val openEnded = CompletableDeferred<Unit>()

    /** The editor from the moment it opens until [close] takes it to close it. */
    private val held = Held<Editor>()

    /** Whether the editor screen has left: [close] was called, and Rust is no longer reached. */
    val closed: Boolean get() = held.hasLeft

    /** Shut by [close]: a long job that ends after the screen left saves nothing. */
    private val saves = SaveGate()

    /**
     * Save the project at the end of a long job (an AI tool, captions,
     * speech), on the job's thread. Refused once the screen has left: the
     * project may be open again and changed since, and this editor still
     * holds it as it was, so its save would write the old project over the
     * new edits. A save the disk refuses is said on its own, as in [edit].
     */
    internal fun saveJob(editor: EditorInterface) {
        val failed = saves.save { runCatching { editor.save() }.exceptionOrNull() }
        scope.launch { saved(failed) }
    }

    /** The look at the disk after the last save, once the edits pause. */
    private var saveCheck: Job? = null

    /** Who waits for a save to be written, off the road the edits take. */
    private val saveWatch = SaveWatch()

    /**
     * After a save was asked for: say `failed`, which may be the one before
     * it, and ask how this one went once it has had time to be written.
     * Rust writes on a thread of its own, so the save cannot say it itself.
     */
    private fun saved(failed: Throwable?) {
        failed?.let(::sayNotSaved)
        saveCheck?.cancel()
        saveCheck = scope.launch {
            delay(SAVE_CHECK_MS)
            checkSave()
        }
    }

    /**
     * Ask how the saves so far went. The answer waits for a slow disk on
     * [saveWatch]'s thread, so no seek, edit or frame waits with it.
     */
    internal fun checkSave() {
        rust?.let { saveWatch.look(it.editor, ::sayNotSaved) }
    }

    /**
     * Say a save that failed where it will be read: in the editor, or on
     * the project list when the answer comes after the screen has left.
     */
    private fun sayNotSaved(error: Throwable) {
        if (closed) return LostSave.tell(error.rustError)
        Log.w("cutlass", "save: ${error.rustError.message}")
        say("Your last changes are not saved. Check that this phone has free space.")
    }

    /**
     * What the picking tools, Text to speech and the AI tools keep for this
     * project (Picks.kt, TextToSpeech.kt, AITools.kt). They live here, not
     * in maps keyed by the model, so they go when the model does.
     */
    val picks = PicksState()
    internal val voicePick by lazy { VoicePick() }
    internal var aiTook: AITook? = null

    /** The ordered road to [editor], once open; null while an export holds it. */
    internal val rust: RustQueue? get() = if (exporting) null else queue
    private var queue: RustQueue? = null
    var exporting by mutableStateOf(false)
        private set
    private var drawing = false
    private var waiting: Long? = null
    private var playback: Player? = null

    /** Held while play runs; another app taking it, or the headphones pulled out, pauses play. */
    private val sound = PlaySound(Places.app, AudioManager.AUDIOFOCUS_GAIN) { pause() }

    /** The inline preview's surface and the full screen's, with their size in pixels. Rust shows on the full screen's while it is open. */
    private var inlineView: PreviewView? = null
    private var fullView: PreviewView? = null

    /** The surface Rust shows on now, and the size it was told. */
    private var toldView: PreviewView? = null

    /** Sheets showing the still; while any is open each picture is also read back into [picture]. */
    private var stillHolds = 0

    /** A read of the selection's box is out, and another is due. */
    private var stageReading = false
    private var stageAgain: Boolean? = null
    private var stageDrawAgain = false

    /** A read of the strip is out, and another is due. */
    private var stripReading = false
    private var stripAgain = false

    /** The strip sliding on after a swipe. */
    private var coasting: Job? = null

    /** The window the ticks and tiles cover, and the edit they were read for. */
    private data class StripWindow(val from: Long, val to: Long, val pixelSize: Double, val edit: Int)

    private var stripWindow: StripWindow? = null

    /** The tiles of the window last read, and the zoom and cut `films` and `ticks` were laid out at. */
    private var readFilm = emptyMap<String, List<Tile>>()
    private var layoutOf: Pair<Double, Int>? = null

    /** Counts the project's changes, so a panel showing a clip rereads it. */
    var edits by mutableIntStateOf(0)
        private set
    private var stripRetry: Job? = null
    private val fetching = mutableSetOf<String>()

    /** The half width the strip last drew at, for a retry. */
    var lastHalfWidth = 0.0

    /** The strip's cuts, cover, trim frames and edge slide (TimelineModel.kt). */
    internal val timeline = TimelineState(scope)

    init {
        val root = Places.root
        val bundle = Places.bundle
        scope.launch {
            // Through the door: after any project left before has closed.
            val result = withContext(EditorDoor.shared.opens) {
                runCatching {
                    // Another editor still showing this project would save
                    // its older copy over this one's edits.
                    check(EditorDoor.shared.projects.take(project)) { ALREADY_OPEN }
                    val editor = runCatching {
                        Editor.open(root, bundle, project).also {
                            if (!held.keep(it)) {
                                // The screen left while the project opened, and
                                // nothing is left to close it later.
                                it.close()
                                error("the project is closed")
                            }
                        }
                    }.onFailure { EditorDoor.shared.projects.leave(project) }.getOrThrow()
                    editor.setFontFolders(Places.fontFolders)
                    editor to runCatching { editor.fonts() }.getOrDefault(emptyList())
                }
            }
            if (closed) {
                openEnded.complete(Unit)
                return@launch
            }
            result.onSuccess { (editor, faces) ->
                raw = editor
                val watched = RustGuard.watch(editor)
                opened = watched
                queue = RustQueue(watched)
                fonts = faces
                // Open once the project is read: the screen then seeks to
                // the playhead it kept, which needs the project's length.
                queue?.send({ it.editor.snapshot() }) {
                    applySnapshot(it)
                    isOpening = false
                    openEnded.complete(Unit)
                }
                // A surface laid out while the project opened is shown on now.
                tellView()
                findMissingFaces()
            }.onFailure {
                show(it)
                openFailed = it.rustError.let { why -> why.message ?: why.toString() }
                isOpening = false
                openEnded.complete(Unit)
            }
        }
    }

    val hasClips: Boolean get() = lanes.any { it.clips.isNotEmpty() }

    /** The clip a split cuts: the selection when it covers the playhead, else the main-lane clip under it. */
    val splitTarget: Clip?
        get() = selection?.takeIf { it.covers(playheadUs) } ?: clipUnderPlayhead

    /** The clip a delete removes: the selection wherever it is, else the main-lane clip under the playhead. */
    val deleteTarget: Clip? get() = selection ?: clipUnderPlayhead

    /** The selected clip as the project holds it now. */
    val selection: Clip?
        get() {
            val id = selectedClip ?: return null
            return lanes.asSequence().flatMap { it.clips }.firstOrNull { it.id == id }
        }

    /** The tool bar for the selected clip, as Rust picks it for its row. */
    var selectionBar by mutableStateOf<ToolBar?>(null)
        private set

    /** Whether the selected clip is linked to the clips it moves with. */
    var selectionLinked by mutableStateOf(false)
        private set

    /** How the selected shape looks; null when it is not a shape. */
    var selectionShape by mutableStateOf<ShapeStyle?>(null)
        private set

    /** What the selected title says; null when it is not a text clip. */
    var selectionText by mutableStateOf<TextInfo?>(null)
        private set

    /** The clip the selection's values above were read for. */
    var selectionRead by mutableStateOf<String?>(null)
        private set

    /** How the selected clip stands at the playhead, for its clip tools. */
    var clipState by mutableStateOf<ClipState?>(null)
        private set

    /** The filter the selected clip keeps, or a selected filter layer's own. */
    var clipFilter by mutableStateOf<ClipFilter?>(null)
        private set

    /** The selected picture's or adjustment layer's sliders. */
    var adjustSliders by mutableStateOf<List<AdjustSlider>?>(null)
        private set

    /** Whether clips on other rows move and go with the main clip under them. */
    var linkage by mutableStateOf(false)
        private set

    private val clipUnderPlayhead: Clip?
        get() = lanes.firstOrNull { it.main }?.clips?.firstOrNull { it.covers(playheadUs) }

    // Playhead

    /** Move the playhead. Rust is told without waiting, after every call sent before. */
    fun seek(time: Long) {
        playheadUs = time.coerceIn(0, durationUs)
        val at = playheadUs
        rust?.post { it.editor.seek(at) }
        draw()
    }

    /**
     * Let the strip slide on after a swipe let go at `velocity` dp a
     * second, finger right being back in time. Rust steps the slowing.
     */
    fun coast(velocity: Double) {
        coasting?.cancel()
        coasting = null
        var speed = flingStart(velocity)
        if (speed == 0.0) {
            stopMoving()
            return
        }
        coasting = scope.launch {
            var last = System.nanoTime()
            while (speed != 0.0 && isActive) {
                delay(16)
                val now = System.nanoTime()
                val step = flingStep(speed, (now - last) / 1e9)
                last = now
                speed = step.velocity
                val target = playheadUs - (step.distance / pixelSize).toLong()
                seek(target)
                if (target <= 0 || target >= durationUs) break
            }
            if (isActive) {
                coasting = null
                stopMoving()
            }
        }
    }

    /** Stop a coast where it is, as a finger landing on the strip does. */
    fun stopCoast() {
        coasting?.cancel()
        coasting = null
        stopMoving()
    }

    /** Whether Rust was told the timeline is sliding under a finger or a fling. */
    private var moving = false

    /**
     * The timeline starts sliding under a finger: until [stopMoving], the
     * preview shows a clip's last decoded picture instead of waiting for a
     * far jump to decode, so the strip's ruler and filmstrips, read on the
     * same Rust thread, keep up with a fast swipe.
     */
    fun startMoving() {
        if (moving) return
        moving = true
        rust?.post { it.editor.setMoving(true) }
    }

    /** The slide ended: the preview waits for the exact picture again. */
    fun stopMoving() {
        if (!moving) return
        moving = false
        rust?.post { it.editor.setMoving(false) }
        draw()
    }

    fun togglePlay() = if (isPlaying) pause() else play()

    /**
     * Play with sound. Rust moves the playhead with the heard audio through
     * AAudio; on each beat of the screen (a `Choreographer` frame, on a
     * thread of its own) it is asked where the playhead is and shows that
     * picture on the preview's surface, never read back.
     *
     * Play is sent on the same queue as [pause], so Rust hears the two in
     * the order they were tapped.
     */
    fun play() {
        val rust = rust ?: return
        if (durationUs <= 0) return
        if (!sound.take()) {
            say(PlaySound.REFUSED)
            return
        }
        stopCoast()
        isPlaying = true
        playback?.stop()
        val player = Player(rust.editor)
        playback = player
        rust.post { player.start() }
    }

    fun pause() {
        rust?.post { it.editor.pause() }
        stopped()
        // Play does not wait for a late picture; paused, the frame does.
        draw()
    }

    private fun stopped() {
        playback?.stop()
        playback = null
        isPlaying = false
        sound.giveBack()
        // Read where play left the selection, which play read only now and then.
        if (selectedClip != null) refreshAtPlayhead()
    }

    /** One step of play, on the main thread, from the player that took it. */
    private fun stepped(player: Player, step: PresentStep?) {
        if (playback !== player || !isPlaying) return
        if (step == null) {
            stopped()
            return
        }
        playheadUs = step.timeUs
        val shown = step.shown
        if (shown != null && !drawing) {
            val aspect = shown.width.toFloat() / shown.height.toFloat().coerceAtLeast(1f)
            if (canvasAspect != aspect) canvasAspect = aspect
            if (placed.first == selectedClip && stage != placed.second) stage = placed.second
        }
        if (!step.playing) {
            stopped()
            draw()
        }
    }

    /**
     * Steps play on the screen's beat. Each `Choreographer` frame asks Rust
     * for the time the heard audio reached, shows that picture, and is
     * handed to the main thread; the time between frames is measured from
     * the frames' own times, so a late step does not slow the clock.
     */
    private inner class Player(private val editor: EditorInterface) : Choreographer.FrameCallback {
        private val thread = HandlerThread("cutlass-play", Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        private val handler = Handler(thread.looper)
        private val main = Handler(Looper.getMainLooper())

        @Volatile private var running = true
        private var last = 0L

        /** Tell Rust to play, on the queue, then step on the player's own thread. Not at all once stopped. */
        fun start() {
            if (!running) return
            runCatching { editor.play() }.onFailure { error ->
                main.post {
                    if (playback === this) {
                        show(error)
                        stopped()
                    }
                }
                return
            }
            handler.post {
                if (running) Choreographer.getInstance().postFrameCallback(this)
            }
        }

        override fun doFrame(frameTimeNanos: Long) {
            if (!running) return
            val elapsed = if (last == 0L) 0L else (frameTimeNanos - last) / 1_000
            last = frameTimeNanos
            val step = runCatching { editor.presentStep(elapsed) }.getOrNull()
            main.post { stepped(this, step) }
            if (running && step?.playing == true) {
                Choreographer.getInstance().postFrameCallback(this)
            }
        }

        fun stop() {
            running = false
            handler.post {
                Choreographer.getInstance().removeFrameCallback(this)
                thread.quitSafely()
            }
        }
    }

    // Export

    /** Stop playing and hand the editor to an export. Every other call waits until [endExport]. */
    fun beginExport(): Editor? {
        val editor = raw.takeIf { !exporting }
        if (editor == null || durationUs <= 0) {
            say("Add a photo or video first")
            return null
        }
        // A picked file that ends its copy while the export holds the editor
        // has nowhere to go: its edit is not taken and its copy is removed,
        // without a word, and it is not in the movie either.
        if (isImporting) {
            say(EXPORT_WAITS)
            return null
        }
        stopCoast()
        pause()
        exporting = true
        return editor
    }

    fun endExport() {
        exporting = false
        // The app left during the export: what [rest] could not ask for then is asked for now.
        if (rested) release()
        reload()
        // A look due while the export had the editor was not taken.
        saved(null)
        speechAfterExport?.let { clip ->
            speechAfterExport = null
            transcribe(clip)
        }
        val due = afterExport.toList()
        afterExport.clear()
        due.forEach { it() }
    }

    /** What waits for the export that has the editor to hand it back, in the order it was asked for. */
    private val afterExport = mutableListOf<() -> Unit>()

    /**
     * Run `job`, which needs the editor: now, or once the export that has
     * it ends. A tool's model can finish downloading during one, and its
     * job then found no editor and was dropped without a word.
     */
    internal fun onceFree(job: () -> Unit) {
        when {
            closed -> {}
            exporting -> afterExport += job
            else -> job()
        }
    }

    // Edits

    fun importFile(path: String) {
        edit(then = { clip -> selectedClip = clip }) { it.append(it.import(path)) }
    }

    /**
     * Bring in `scratch`, a copy made only for this import (a picked item
     * written to the cache folder), at the end of the main row, or over it
     * at the playhead. The file is moved into the project, not copied a
     * second time ([importMoved]); what is left of it is the caller's to
     * remove once this edit has run.
     */
    fun importScratch(scratch: File, overlay: Boolean = false) {
        val at = playheadUs
        edit(then = { clip -> selectedClip = clip }) {
            val material = it.importMoved(scratch)
            if (overlay) it.addOverlay(material, at) else it.append(material)
        }
    }

    /** Counts up when your own stickers were added to or taken from: the shelf reads them again. */
    var ownStickersKept by mutableIntStateOf(0)
        internal set

    /** The picks being copied in: a sound can be picked while videos still come. */
    private var importsOut = 0

    fun beginImport() {
        importsOut += 1
        isImporting = true
    }

    fun endImport() {
        importsOut -= 1
        isImporting = importsOut > 0
    }

    /**
     * Copy picked files in as `work` says, counted as an import until it
     * ends, however it ends. It runs for as long as the editor is open and
     * not only the panel that asked: a panel closed while a file still
     * copies would take the pick with it without a word, and leaving the
     * editor asks first ([jobRunning]).
     */
    fun importing(work: suspend () -> Unit) {
        beginImport()
        scope.launch {
            try {
                // A pick can land while the project still opens: Android
                // ended the app behind the picker and starts it again with
                // the answer. Its edit would find no project to go into.
                openEnded.await()
                work()
            } finally {
                endImport()
            }
        }
    }

    /** Wait until every call sent to Rust so far has answered. */
    suspend fun sent() = suspendCancellableCoroutine { waiting ->
        afterSent { if (waiting.isActive) waiting.resume(Unit) }
    }

    /** Select the main clip under the playhead, for its tools. */
    fun editUnderPlayhead() {
        val clip = clipUnderPlayhead ?: lanes.firstOrNull { it.main }?.clips?.lastOrNull()
        if (clip == null) {
            say("Add a photo or video first")
            return
        }
        selectedClip = clip.id
    }

    fun split() {
        val clip = splitTarget
        if (clip == null) {
            say("Move the playhead over a clip to split it")
            return
        }
        val at = playheadUs
        edit { it.split(clip.id, at) }
    }

    // Effects

    /** The effects that ship in the app, in picker order. */
    val effects: List<EffectChoice> = effectChoices()

    /** Add `effect` at the playhead and select it. */
    fun addEffect(effect: String) {
        val at = playheadUs
        edit(then = { added -> selectedClip = added }) { it.addEffect(effect, at) }
    }

    // Filters and adjust

    /** The filters that ship in the app, in picker order, each with its tab. */
    val filters: List<FilterChoice> = filterChoices()

    /**
     * Pick `filter` (empty for none): on the selected picture or filter
     * layer it takes the place of the one there; with nothing selected a
     * filter layer goes at the playhead and is selected.
     */
    fun pickFilter(filter: String) {
        pause()
        val clip = selectedClip
        if (clip != null) {
            edit(then = { swapped ->
                // A filter layer swapped in place is a new clip: select it.
                if (selectedClip == null) swapped?.let { selectedClip = it }
            }) { it.setClipFilter(clip, filter) }
        } else if (filter.isNotEmpty()) {
            val at = playheadUs
            edit(then = { added -> selectedClip = added }) { it.addFilter(filter, at) }
        }
    }

    /** How strongly the filter kept by `clip` works, 0 to 1. */
    /** The filter `clip` keeps, or a filter layer's own, as last read; null for none or another clip. */
    fun clipFilter(clip: String): ClipFilter? = clipFilter.takeIf { selectionRead == clip }

    /** Every adjust slider of `clip`, as last read; null for a clip that takes none or another clip. */
    fun adjustSliders(clip: String): List<AdjustSlider>? = adjustSliders.takeIf { selectionRead == clip }

    fun setFilterStrength(clip: String, value: Double) {
        val layer = clipFilter(clip)?.layerId ?: return
        edit { it.setStrength(layer, value) }
    }

    /** Put an adjustment layer at the playhead and select it. */
    fun addAdjustment() {
        pause()
        val at = playheadUs
        edit(then = { added -> selectedClip = added }) { it.addAdjustment(at) }
    }

    fun setAdjust(clip: String, key: String, value: Double) = edit { it.setAdjust(clip, key, value) }

    /** Filter tiles, each drawn once off the main thread. */
    val filterPosters = mutableStateMapOf<String, ImageBitmap>()
    private val drawingPosters = mutableSetOf<String>()

    /** The tile picture for `filter`, or null until it has been drawn. */
    fun filterPoster(filter: String): ImageBitmap? {
        filterPosters[filter]?.let { return it }
        if (drawingPosters.add(filter)) {
            scope.launch {
                val image = withContext(Dispatchers.Default) {
                    runCatching { drawFilterPoster(filter, 120u, 120u)?.bitmap() }.getOrNull()
                }
                if (image != null) filterPosters[filter] = image
            }
        }
        return null
    }

    /** Drawn background tiles, each drawn once off the main thread. */
    private val designPosters = mutableStateMapOf<String, ImageBitmap>()
    private val drawingDesigns = mutableSetOf<String>()

    /** The tile picture for the drawn background `name`, or null until it has been drawn. */
    fun designPoster(name: String): ImageBitmap? {
        designPosters[name]?.let { return it }
        if (drawingDesigns.add(name)) {
            scope.launch {
                val image = withContext(Dispatchers.Default) {
                    runCatching { drawDesignPoster(name, 156u, 156u)?.bitmap() }.getOrNull()
                }
                if (image != null) designPosters[name] = image
            }
        }
        return null
    }

    // Text

    /**
     * Type into the session's clip as the words change, or add a title at
     * the playhead in `face` once the words are not blank, and select it.
     * The whole typing is one undo step. The clip is kept in `target` on the
     * queue, so the next letter goes into it before its answer lands;
     * `then` hears the clip, or null while none exists.
     */
    fun typeText(target: TypingTarget, content: String, face: String, then: (String?) -> Unit = {}) {
        val at = playheadUs
        edit(then = { typed: String? ->
            typed?.let { selectedClip = it }
            then(typed)
        }) {
            val typed = it.typeText(target.clip, content, face, at)
            target.clip = typed
            typed
        }
    }

    fun setTextFont(clip: String, face: String) = edit { it.setTextFont(clip, face) }

    /** Change how `clip` looks. Changes while `live` join one undo step and are saved when the last one, not live, arrives. */
    fun styleText(clip: String, change: TextStyleChange, live: Boolean) =
        edit(save = !live, rows = !live) { it.styleText(clip, change, live) }

    /** Hand `then` the faces whose names have every word of `query`, as Rust matches them; all of them for no words. */
    fun fontsMatching(query: String, then: (List<FaceInfo>) -> Unit) {
        val all = fonts
        ask({ it.fontsMatching(query) }) { then(it.getOrNull() ?: all) }
    }

    /** Hand `then` what title `clip` says, or null when it is not a text clip. */
    fun textOf(clip: String, then: (TextInfo?) -> Unit) {
        ask({ it.text(clip) }) { then(it.getOrNull()) }
    }

    /**
     * What the text panel shows of title `clip`: its style, which of bold,
     * italic and underline every letter from `start` up to `end` has (the
     * two counting characters; null without letters), and the axes its face
     * varies along. Null when it is not a text clip.
     */
    fun readText(clip: String, letters: IntRange?, then: (TextRead?) -> Unit) {
        ask({ editor ->
            editor.text(clip)?.style?.let { style ->
                TextRead(
                    style,
                    letters?.let { runCatching { editor.textRangePattern(clip, it.first.toUInt(), (it.last + 1).toUInt()) }.getOrNull() },
                    runCatching { editor.textFontAxes(clip) }.getOrNull() ?: emptyList(),
                )
            }
        }) { then(it.getOrNull()) }
    }

    /** Turn bold, italic or underline on or off for those letters, as one undo step. A part left null stays as it is. */
    fun setTextPattern(
        clip: String,
        start: Int,
        end: Int,
        bold: Boolean? = null,
        italic: Boolean? = null,
        underline: Boolean? = null,
    ) = edit { it.setTextRangePattern(clip, start.toUInt(), end.toUInt(), bold, italic, underline) }

    /** Move the face of `clip` along one axis. Changes while `live` join one undo step and are saved when the last one, not live, arrives. */
    fun setTextFontAxis(clip: String, tag: String, value: Double, live: Boolean) =
        edit(save = !live, rows = !live) { it.setTextFontAxis(clip, tag, value, live) }

    fun deleteClip() {
        val clip = deleteTarget
        if (clip == null) {
            say("Select a clip to delete")
            return
        }
        edit { it.remove(clip.id) }
        selectedClip = null
    }

    /**
     * Drop `clip` on `row` near `startUs`, or, with `between`, in the gap above `row`, where it opens a row of
     * its own when its kind may sit there. It may snap within `snapUs` and packs in on a magnetic row.
     * `landed` runs as the rows are read back, refused or not.
     */
    fun moveClip(clip: String, row: Int, between: Boolean, startUs: Long, snapUs: Long, landed: () -> Unit = {}) {
        val at = playheadUs
        edit(read = landed) {
            it.moveClip(clip, row.coerceAtLeast(0).toUInt(), between, startUs.coerceAtLeast(0), snapUs, at)
        }
    }

    /** Where `clip` would land if let go there, as [moveClip] reads it: null when it would miss the rows or Rust refused. */
    fun moveLanding(clip: String, row: Int, between: Boolean, startUs: Long, snapUs: Long, then: (MoveLanding?) -> Unit) {
        val at = playheadUs
        ask({ it.moveLanding(clip, row.coerceAtLeast(0).toUInt(), between, startUs.coerceAtLeast(0), snapUs, at) }) {
            then(it.getOrNull())
        }
    }

    /** Drag the start or end edge of `clip` to `timeUs`. `landed` runs as the rows are read back, refused or not. */
    /**
     * Snapping for a timeline drag starting now: of the whole clip when `edge` is null, else of its
     * start (`true`) or end edge. `got` hears it on the main thread; a refusal shows nothing, and the
     * drag goes on without live snapping.
     */
    fun dragSnap(clip: String, edge: Boolean?, snapUs: Long, got: (DragSnap) -> Unit) {
        ask({ it.dragSnap(clip, edge, snapUs) }) { result -> result.onSuccess(got) }
    }

    fun trim(clip: String, startEdge: Boolean, timeUs: Long, snapUs: Long, landed: () -> Unit = {}) {
        val at = playheadUs
        edit(read = landed) { it.trim(clip, startEdge, timeUs, snapUs, at) }
    }

    /** Set the clip's linear gain: 1 is unity and 0 is silence. */
    fun setVolume(clip: String, volume: Double) = edit { it.setVolume(clip, volume) }

    /** Give the canvas a ratio. The clips keep their place and fit the new frame. */
    fun setRatio(ratio: String) = edit { it.setRatio(ratio) }

    /** Fill the canvas around the main clips. */
    fun setBackground(background: Background) = edit { it.setBackground(background) }

    /** Play the clip at a constant speed. Its length follows. */
    fun setSpeed(clip: String, speed: Double) = edit { it.setSpeed(clip, speed) }

    // Clip bar edits. Each is one undo step; a clip it does not suit shows
    // Rust's reason as a notice.

    /** How `clip` stands at the playhead, as last read, when it is the selection. */
    fun clipState(clip: String): ClipState? = clipState.takeIf { selectionRead == clip }

    fun toggleMirror(clip: String) = edit { it.toggleMirror(clip) }

    fun turn(clip: String) = edit { it.turn(clip) }

    fun toggleReverse(clip: String) = edit { it.toggleReverse(clip) }

    /** Crop to the first ratio Rust offers, or show the whole frame again. */
    fun toggleCrop(clip: String) {
        val at = playheadUs
        edit { editor ->
            val cropped = editor.clipState(clip, at)?.crop?.isNotEmpty() ?: return@edit
            val ratio = if (cropped) "" else cropRatios().firstOrNull() ?: return@edit
            editor.setCrop(clip, ratio)
        }
    }

    /** Hold the frame under the playhead as a still, and select the still. */
    fun freeze(clip: String) {
        val at = playheadUs
        edit(then = { still ->
            selectedClip = still
            say("Frame held")
        }) { it.freeze(clip, at) }
    }

    /** Put the video's sound on its own clip on an audio row, and select that. */
    fun extractAudio(clip: String) {
        val before = soundClips()
        edit(then = {
            (soundClips() - before).firstOrNull()?.let { selectedClip = it }
            say("Sound extracted")
        }) { it.extractAudio(clip) }
    }

    private fun soundClips(): Set<String> =
        lanes.filter { it.kind == LaneKind.AUDIO }.flatMap { lane -> lane.clips.map { it.id } }.toSet()

    /** Drop a beat on the sound at the playhead, or take away the one there. */
    fun toggleBeat(clip: String) {
        pause()
        val at = playheadUs
        edit { it.toggleBeat(clip, at) }
    }

    /** The clip's fade in and fade out, or none. */
    fun fade(clip: String): Fade = clipState(clip)?.let { Fade(it.fadeInUs, it.fadeOutUs) } ?: Fade(0, 0)

    fun setFade(clip: String, inUs: Long, outUs: Long) = edit { it.setFade(clip, inUs, outUs) }

    /** Put a copy of `clip` right after it, and select the copy. */
    fun duplicate(clip: String) {
        edit(then = { copy ->
            selectedClip = copy
            say("Duplicated")
        }) { it.duplicate(clip) }
    }

    /** How solid the picture is, 1 solid and 0 clear, or 1 when it is gone. */
    fun opacity(clip: String): Double = clipState(clip)?.opacity ?: 1.0

    fun setOpacity(clip: String, opacity: Double) = edit { it.setOpacity(clip, opacity) }

    /** Move an overlay picture onto the main row where it starts. */
    fun toMain(clip: String) = edit { it.toMain(clip) }

    /** Import a picture and put it on an overlay row at the playhead, selected. */
    fun importOverlay(path: String) {
        val at = playheadUs
        edit(then = { clip -> selectedClip = clip }) { it.addOverlay(it.import(path), at) }
    }

    /** The beats on each sound clip, as timeline times, read again after each edit. */
    var beats by mutableStateOf<Map<String, List<Long>>>(emptyMap())
        private set

    // Stage

    /** The canvas size in pixels, from the chosen ratio. */
    val canvasSize: Pair<Double, Double>?
        get() {
            val ratio = ratios.firstOrNull { it.chosen } ?: return null
            if (ratio.width <= 0 || ratio.height <= 0) return null
            return ratio.width.toDouble() to ratio.height.toDouble()
        }

    /** Select the topmost picture under the canvas point, or clear the selection when there is none. */
    fun pick(point: Offset) {
        val rust = rust ?: return
        val at = playheadUs
        rust.send({ it.editor.stagePick(at, point.x.toDouble(), point.y.toDouble()) }) { picked ->
            selectedClip = picked.getOrNull()
        }
    }

    /**
     * Start moving `clip` on the preview, selecting it once Rust takes it.
     * Rust answers off the main thread: the gesture goes on (true) until
     * `refused` hears that it would not; false only with no project open.
     */
    fun beginStage(clip: String, refused: () -> Unit): Boolean {
        val rust = rust ?: return false
        pause()
        val at = playheadUs
        rust.send({ queue ->
            queue.stageHeld = false
            queue.editor.stageBegin(clip, at)
            queue.stageHeld = true
        }) { began ->
            if (began.isSuccess) selectedClip = clip else refused()
        }
        return true
    }

    /**
     * Select the topmost picture under the canvas point and start moving
     * it, as [beginStage] does; `refused` hears when there is none there or
     * Rust would not take it.
     */
    fun beginStage(point: Offset, refused: () -> Unit): Boolean {
        val rust = rust ?: return false
        pause()
        val at = playheadUs
        rust.send({ queue ->
            queue.stageHeld = false
            val editor = queue.editor
            val clip = editor.stagePick(at, point.x.toDouble(), point.y.toDouble())
            when {
                clip == null -> null to false
                editor.stage(clip, at) == null -> clip to false
                else -> {
                    editor.stageBegin(clip, at)
                    queue.stageHeld = true
                    clip to true
                }
            }
        }) { began ->
            val (picked, held) = began.getOrNull() ?: (null to false)
            selectedClip = picked
            if (!held) refused()
        }
        return true
    }

    /** A place for the clip being moved, from where the gesture began. */
    private class StageMove(val shiftX: Double, val shiftY: Double, val pinch: Double, val turn: Double)

    /** The newest place not yet sent, and whether one is on the queue. */
    private var nextMove: StageMove? = null
    private var moveSent = false

    /**
     * Place the clip being moved. Rust snaps it and keeps one undo step.
     * One place is on the queue at a time and only the newest waits: a
     * finger moves about 120 times a second and each place waits behind a
     * frame drawn, so sending every one backed the queue up and the clip
     * trailed the finger by up to two seconds on a Pixel 6 Pro. Each place
     * counts from where the gesture began, so skipping one loses nothing.
     */
    fun moveStage(shiftX: Double, shiftY: Double, pinch: Double, turn: Double) {
        nextMove = StageMove(shiftX, shiftY, pinch, turn)
        if (!moveSent) sendMove()
    }

    private fun sendMove() {
        val rust = rust ?: return
        val move = nextMove ?: return
        nextMove = null
        moveSent = true
        val clip = selectedClip
        rust.send({ queue ->
            if (queue.stageHeld) queue.editor.stageMove(move.shiftX, move.shiftY, move.pinch, move.turn) else null
        }) { moved ->
            moveSent = false
            moved.onSuccess { box ->
                if (box != null) {
                    placed = clip to box
                    draw()
                }
            }.onFailure { show(it) }
            sendMove()
        }
    }

    /** End the preview gesture and save, after the last place. */
    fun endStage() {
        val queue = rust ?: return
        sendMove()
        edit { _ ->
            if (queue.stageHeld) {
                queue.stageHeld = false
                queue.editor.stageEnd()
            }
        }
    }

    /** What about the selected clip follows the playhead, as one read. */
    private class AtPlayhead(
        val box: Stage?,
        val keys: Keyframes?,
        val state: ClipState?,
        val masks: List<ClipMask>,
        val handles: MaskHandles?,
    )

    /** Everything about the selected clip a screen shows, as one read. */
    private class SelectionRead(
        val atPlayhead: AtPlayhead,
        val bar: ToolBar?,
        val linked: Boolean,
        val animations: ClipAnimations?,
        val filter: ClipFilter?,
        val sliders: List<AdjustSlider>?,
        val shape: ShapeStyle?,
        val text: TextInfo?,
    )

    /** Read `clip` at `at`, with the knobs of mask `index`. On the queue. */
    private fun readAtPlayhead(editor: EditorInterface, clip: String, at: Long, index: Int): AtPlayhead {
        val masks = runCatching { editor.masks(clip, false, at) }.getOrNull() ?: emptyList()
        return AtPlayhead(
            box = runCatching { editor.stage(clip, at) }.getOrNull(),
            keys = runCatching { editor.keyframes(clip, at) }.getOrNull(),
            state = runCatching { editor.clipState(clip, at) }.getOrNull(),
            masks = masks,
            handles = if (masks.isEmpty()) {
                null
            } else {
                val held = index.coerceIn(0, masks.size - 1).toUInt()
                runCatching { editor.maskHandles(clip, false, held, at) }.getOrNull()
            },
        )
    }

    /** Show what was read about `clip` at the playhead, setting only what changed: each set redraws what reads it. */
    private fun showAtPlayhead(read: AtPlayhead, clip: String) {
        placed = clip to read.box
        if (keys != read.keys) keys = read.keys
        if (clipState != read.state) clipState = read.state
        if (masks != read.masks) masks = read.masks
        if (masks.isNotEmpty() && maskIndex >= masks.size) maskIndex = masks.size - 1
        if (maskHandles != read.handles) maskHandles = read.handles
    }

    /** Counts selection reads asked for, so an answer older than the newest ask is dropped. */
    private var stageGeneration = 0
    private var readingPlayhead = false
    private var playheadAgain = false

    /**
     * Read again, off the main thread, what about the selected clip follows
     * the playhead: its box, keys, state and masks. Play and a scrub move
     * the playhead each screen frame; while one read runs only the newest
     * playhead waits, and a read begun before a selection read is dropped.
     * The box still waits for the next picture.
     */
    /** When the selection was last read for a playhead moved by play, in ns. */
    private var playReadAt = 0L

    /**
     * The playhead moved: read what follows it. While playing, at most
     * every [PLAY_READ_NS], not every frame, so play's own steps on the
     * editor thread do not queue behind five reads each frame; the rest is
     * read when play stops.
     */
    private fun followPlayhead() {
        if (isPlaying) {
            val now = System.nanoTime()
            if (now - playReadAt < PLAY_READ_NS) return
            playReadAt = now
        }
        refreshAtPlayhead()
    }

    private fun refreshAtPlayhead() {
        val rust = rust ?: return
        if (readingPlayhead) {
            playheadAgain = true
            return
        }
        val clip = selectedClip ?: return
        readingPlayhead = true
        val at = playheadUs
        val index = maskIndex.coerceAtLeast(0)
        val generation = stageGeneration
        rust.send({ readAtPlayhead(it.editor, clip, at, index) }) { read ->
            readingPlayhead = false
            val answer = read.getOrNull()
            if (generation == stageGeneration && clip == selectedClip && answer != null) {
                showAtPlayhead(answer, clip)
            }
            if (playheadAgain) {
                playheadAgain = false
                refreshAtPlayhead()
            }
        }
    }

    /**
     * Read the selection again off the main thread: its box, keys, masks,
     * state, tool bar, link, animations, filter, sliders, shape and words.
     * `now` shows the box as soon as it lands, for a new selection;
     * otherwise it waits for the next picture, which `thenDraw` asks for
     * once the box is read, so the box never runs ahead of it. While a read
     * is out only the newest ask waits. The values shown stay until the
     * new ones land, so a panel never flickers empty.
     */
    private fun refreshStage(now: Boolean = false, thenDraw: Boolean = false) {
        stageGeneration += 1
        val clip = selectedClip
        if (clip == null) {
            if (thenDraw) draw()
            placed = null to null
            stage = null
            keys = null
            animations = null
            clipState = null
            clipFilter = null
            adjustSliders = null
            masks = emptyList()
            maskHandles = null
            selectionBar = null
            selectionLinked = false
            selectionShape = null
            selectionText = null
            selectionRead = null
            return
        }
        // Another clip's box is not shown on this one while it is read.
        if (now && placed.first != clip) stage = null
        if (stageReading) {
            stageAgain = (stageAgain ?: false) || now
            if (thenDraw) stageDrawAgain = true
            return
        }
        val rust = rust
        if (rust == null) {
            if (thenDraw) draw()
            return
        }
        stageReading = true
        val at = playheadUs
        val index = maskIndex.coerceAtLeast(0)
        val generation = stageGeneration
        rust.send({ queue ->
            val editor = queue.editor
            SelectionRead(
                atPlayhead = readAtPlayhead(editor, clip, at, index),
                bar = runCatching { editor.clipBar(clip) }.getOrNull(),
                linked = runCatching { editor.clipLinked(clip) }.getOrNull() ?: false,
                animations = runCatching { editor.animations(clip) }.getOrNull(),
                filter = runCatching { editor.clipFilter(clip) }.getOrNull(),
                sliders = runCatching { editor.adjustSliders(clip) }.getOrNull(),
                shape = runCatching { editor.shapeStyle(clip) }.getOrNull(),
                text = runCatching { editor.text(clip) }.getOrNull(),
            )
        }) { read ->
            stageReading = false
            val again = stageAgain
            stageAgain = null
            val drawAgain = thenDraw || stageDrawAgain
            stageDrawAgain = false
            if (again != null) {
                // Asked again meanwhile: read again, and show that.
                refreshStage(now = again || now, thenDraw = drawAgain)
                return@send
            }
            val selected = read.getOrNull()
            if (generation == stageGeneration && clip == selectedClip && selected != null) {
                showAtPlayhead(selected.atPlayhead, clip)
                if (now) stage = selected.atPlayhead.box
                if (animations != selected.animations) animations = selected.animations
                if (clipFilter != selected.filter) clipFilter = selected.filter
                if (adjustSliders != selected.sliders) adjustSliders = selected.sliders
                if (selectionBar != selected.bar) selectionBar = selected.bar
                if (selectionLinked != selected.linked) selectionLinked = selected.linked
                if (selectionShape != selected.shape) selectionShape = selected.shape
                if (selectionText != selected.text) selectionText = selected.text
                selectionRead = clip
            }
            if (drawAgain) draw()
        }
    }

    // Masks

    /** The mask in hand, kept inside the list. */
    val maskInHand: ClipMask? get() = masks.getOrNull(maskIndex)

    /** Take the mask at `index` in hand. */
    fun chooseMask(index: Int) {
        maskIndex = index
        refreshMaskHandles()
    }

    /**
     * Read the knobs of the mask in hand. `clamp` keeps the index inside the
     * masks shown; a mask just added is not among them until the selection
     * is read again, which clamps then.
     */
    private fun refreshMaskHandles(clamp: Boolean = true) {
        if (clamp && masks.isNotEmpty() && maskIndex >= masks.size) maskIndex = masks.size - 1
        val clip = selectedClip
        val index = maskIndex.coerceAtLeast(0).toUInt()
        val at = playheadUs
        val rust = rust
        if (clip == null || masks.isEmpty() || rust == null) {
            maskHandles = null
            return
        }
        rust.send({ it.editor.maskHandles(clip, false, index, at) }) { read ->
            if (clip == selectedClip && index == maskIndex.coerceAtLeast(0).toUInt()) maskHandles = read.getOrNull()
        }
    }

    /** Put a new mask of `shape` at the end of the list and take it in hand. */
    fun addMask(shape: String) {
        val clip = selectedClip ?: return
        pause()
        val at = playheadUs
        edit(then = { index ->
            maskIndex = index.toInt()
            refreshMaskHandles(clamp = false)
        }) { it.addMask(clip, false, shape, at) }
    }

    /** Make the mask in hand `mask`. Changes while `live` join one undo step; the last, not live, saves. */
    fun editMask(mask: ClipMask, live: Boolean) {
        val clip = selectedClip ?: return
        val index = maskIndex.toUInt()
        val at = playheadUs
        edit(save = !live, rows = !live) { it.editMask(clip, false, index, at, mask, live) }
    }

    fun removeMask() {
        val clip = selectedClip ?: return
        if (maskInHand == null) return
        val index = maskIndex.toUInt()
        edit { it.removeMask(clip, false, index) }
    }

    /** Move the mask in hand one place earlier in the list, or later. */
    fun moveMask(up: Boolean) {
        val clip = selectedClip ?: return
        val to = if (up) maskIndex - 1 else maskIndex + 1
        if (maskInHand == null || to !in masks.indices) return
        val from = maskIndex.toUInt()
        maskIndex = to
        edit { it.moveMask(clip, false, from, to.toUInt()) }
    }

    fun setMaskText(text: String) {
        val clip = selectedClip ?: return
        val index = maskIndex.toUInt()
        edit { it.setMaskText(clip, false, index, text) }
    }

    /** Paint, or rub out, a stroke through canvas points on the brush mask in hand. */
    fun paintMask(points: List<Offset>, erase: Boolean) {
        val clip = selectedClip ?: return
        val index = maskIndex.toUInt()
        val at = playheadUs
        val trace = points.flatMap { listOf(it.x.toDouble(), it.y.toDouble()) }
        val size = maskBrushSize
        edit { it.paintMask(clip, false, index, at, trace, size, erase) }
    }

    /** Make the pen mask in hand the outline through the pen points, then put the pen down. */
    fun finishOutline() {
        val clip = selectedClip ?: return
        val index = maskIndex.toUInt()
        val at = playheadUs
        val corners = penPoints.flatMap { listOf(it.x.toDouble(), it.y.toDouble()) }
        penPoints = emptyList()
        maskTool = MaskTool.HANDLES
        edit { it.drawMaskOutline(clip, false, index, at, corners) }
    }

    /**
     * Take hold of a knob of the mask in hand at a canvas point. Rust
     * answers off the main thread: the drag goes on (true) until `refused`
     * hears there is no knob there; false with no mask in hand.
     */
    fun beginMaskDrag(point: Offset, refused: () -> Unit): Boolean {
        val rust = rust ?: return false
        val clip = selectedClip ?: return false
        if (maskInHand == null) return false
        pause()
        val index = maskIndex.toUInt()
        val at = playheadUs
        rust.send({ queue ->
            queue.maskHeld = queue.editor.maskBegin(clip, false, index, at, point.x.toDouble(), point.y.toDouble())
            queue.maskHeld
        }) { held -> if (held.getOrNull() != true) refused() }
        return true
    }

    /** Move the knob held to a canvas point. Rust keeps one undo step. */
    fun dragMask(point: Offset) {
        val rust = rust ?: return
        rust.send({ queue ->
            if (queue.maskHeld) queue.editor.maskDrag(point.x.toDouble(), point.y.toDouble())
        }) { dragged ->
            dragged.onSuccess { refreshStage(thenDraw = true) }.onFailure { show(it) }
        }
    }

    /** End the mask drag and save. */
    fun endMaskDrag() {
        val queue = rust ?: return
        edit { _ ->
            if (queue.maskHeld) {
                queue.maskHeld = false
                queue.editor.maskEnd()
            }
        }
    }

    /** The keyframe button: remove the keyframe under the playhead, else key the selected clip there. */
    fun toggleKeyframe() {
        val clip = selectedClip ?: return
        pause()
        val at = playheadUs
        edit { it.toggleKeyframe(clip, at) }
    }

    /** Ease the span the playhead is in along the named curve; an empty name makes it straight. */
    fun easeKeyframes(graph: String) {
        val clip = selectedClip ?: return
        pause()
        val at = playheadUs
        edit { it.easeKeyframes(clip, at, graph) }
    }

    /** Give the selected clip the in (`enter`) or out animation `id`, or clear that side with an empty id. */
    fun setAnimation(enter: Boolean, id: String, durationUs: Long) {
        val clip = selectedClip ?: return
        pause()
        edit { it.setAnimation(clip, enter, id, durationUs) }
    }

    /** Put a main clip at `place` in the main row's order. */
    fun reorder(clip: String, place: Int) = edit { it.reorder(clip, place.coerceAtLeast(0).toUInt()) }

    /**
     * Undo the last step. Words typed in a panel and not sent yet are the
     * last step: left waiting, an older one was undone, and the words then
     * sent on top of it took the redo away.
     */
    fun undo() {
        sendTyped()
        edit(then = { _: Unit -> history += 1 }) { it.undo() }
    }

    fun redo() {
        sendTyped()
        edit(then = { _: Unit -> history += 1 }) { it.redo() }
    }

    /** Counts the steps undone and redone: a field showing what it sent last shows the project's words again. */
    var history by mutableIntStateOf(0)
        private set

    /** The sends of what panels hold typed and not sent yet, such as a template's words. */
    private val typed = mutableListOf<() -> Unit>()

    /**
     * Keep `send`, which sends what a panel holds typed and not sent yet,
     * until the call returned is made. A field sends its words when it is
     * left or its panel goes, but neither happens at a tap on Export, Undo
     * or a compound clip's Back, which do not take the cursor: those call
     * [sendTyped] first.
     */
    internal fun holdTyped(send: () -> Unit): () -> Unit {
        typed += send
        return { typed -= send }
    }

    /** Send what panels hold typed and not sent yet, before something reads the whole project or steps its history. */
    fun sendTyped() {
        typed.toList().forEach { it() }
    }

    fun clearNotice() {
        notice = null
    }

    fun say(text: String) {
        Log.i("cutlass", text)
        notice = Notice(text)
    }

    fun show(error: Throwable) = error.rustError.let { say(it.message ?: it.toString()) }

    /**
     * Run one edit, save the project, and redraw, off the main thread.
     *
     * `change` runs on the Rust queue ([RustQueue]), after every call sent
     * before it, so it must not touch this model's state: read what it needs
     * (the playhead, the selection) into a value before the call. Its answer
     * comes back on the main thread through `then`, once the project is read
     * again, and only when the edit was taken. A refusal shows its reason
     * and leaves the project as it was. So does an edit asked for while the
     * project is not open: it is not made, and that is said. `read` hears, in the same main-thread
     * step that redraws the rows, that the project was read again, refused or
     * not. Returns at once.
     *
     * A save that fails takes nothing from the edit, which is in the project
     * all the same: it is said on its own, after the edit's answer.
     *
     * `rows` false is for a step of a slider still held, whose change shows
     * on the preview and not on the timeline: the rows and cuts of the whole
     * project are not read for it. The last step reads them.
     */
    internal fun <T> edit(
        save: Boolean = true,
        rows: Boolean = true,
        then: (T) -> Unit = {},
        read: () -> Unit = {},
        change: (EditorInterface) -> T,
    ) {
        val rust = rust ?: return notMade()
        rust.send({ queue ->
            val editor = queue.editor
            val done = runCatching { change(editor) }.recoverCatching { throw it.rustError }
            val saving = save && done.isSuccess
            val failed = if (saving) runCatching { editor.save() }.exceptionOrNull() else null
            val snapshot = if (rows) runCatching { editor.snapshot() } else null
            Edited(done, snapshot, saving, failed)
        }) { sent ->
            try {
                val (done, snapshot, saving, failed) = sent.getOrElse {
                    show(it)
                    return@send
                }
                done.onFailure { show(it) }
                if (snapshot != null) {
                    applySnapshot(snapshot)
                } else {
                    edits += 1
                    refreshStage(thenDraw = true)
                }
                done.onSuccess { then(it) }
                if (saving) saved(failed)
            } finally {
                read()
            }
        }
    }

    /**
     * An edit was asked for with no project to make it in. Said, as the
     * screen still shows what was asked for as if it were done. Not once
     * the screen has left, nor during an export, whose sheet covers the
     * editor and which waits for the picks itself.
     */
    private fun notMade() {
        if (closed || exporting) return
        say(if (isOpening) NOT_OPEN_YET else openFailed?.let { "$NOT_OPEN $it" } ?: NOT_OPEN)
    }

    /** What an [edit] brings back: its answer, the project read again, and whether a save was asked for and what it said. */
    private data class Edited<T>(
        val done: Result<T>,
        val snapshot: Result<Snapshot>?,
        val saving: Boolean,
        val failed: Throwable?,
    )

    /**
     * Run `work` on the main thread once every call sent before it is done.
     */
    fun afterSent(work: () -> Unit) {
        val rust = rust ?: return work()
        rust.send({ }) { work() }
    }

    /** Ask Rust off the main thread; `then` gets the answer on the main thread, after the answers to every call sent before. */
    fun <T> ask(read: (EditorInterface) -> T, then: (Result<T>) -> Unit) {
        rust?.send({ read(it.editor) }, then)
    }

    /** Tell Rust something whose answer nothing needs; a refusal shows. */
    fun tell(work: (EditorInterface) -> Unit) {
        ask(work) { it.onFailure(::show) }
    }

    /** When a reading was last read: the edit, the playhead (for a reading that follows it) and anything else it hangs on. */
    private data class ReadStamp(val edits: Int, val playhead: Long?, val also: Any?)

    /** A reading's answer; a box, so a null answer is told apart from none yet. */
    private class Read(val value: Any?)

    /** The last answer of each reading, by key. */
    private val readings = mutableStateMapOf<String, Read>()

    /** The stamp of each of them, the one asked for longest ago first. */
    private val readStamps = LinkedHashMap<String, ReadStamp>(16, 0.75f, true)
    private val readsOut = HashSet<String>()

    /** What to read next for a key whose read is out: the last one asked for, which has its own time in it. */
    private val readsNext = HashMap<String, () -> Unit>()

    /**
     * A value a panel shows, for its composition: the last one read for
     * `key`, else `fallback`. When the project changed since, or the
     * playhead (`atPlayhead`) or `also` moved, it is read again off the
     * main thread, and its answer redraws what showed it. A panel opened
     * again shows the last answer until the new one lands.
     */
    fun <T> reading(
        key: String,
        atPlayhead: Boolean = false,
        also: Any? = null,
        fallback: T,
        read: (EditorInterface) -> T,
    ): T {
        val stamp = ReadStamp(edits, if (atPlayhead) playheadUs else null, also)
        val held = readings[key]
        @Suppress("UNCHECKED_CAST")
        val value = if (held != null) held.value as T else fallback
        if (readStamps[key] != stamp) fetch(key, stamp, fallback, read)
        return value
    }

    private fun <T> fetch(key: String, stamp: ReadStamp, fallback: T, read: (EditorInterface) -> T) {
        if (key in readsOut) {
            readsNext[key] = { if (readStamps[key] != stamp) fetch(key, stamp, fallback, read) }
            return
        }
        val rust = rust ?: return
        readsOut += key
        rust.send({ read(it.editor) }) { result ->
            readsOut -= key
            readStamps[key] = stamp
            val value = result.getOrElse { fallback }
            val held = readings[key]
            if (held == null || held.value != value) {
                if (held == null) dropOldReadings()
                readings[key] = Read(value)
            }
            // Moved on since: the panel asks once more when it next draws.
            readsNext.remove(key)?.invoke()
        }
    }

    /**
     * Make room for one more reading: let go of those asked for longest
     * ago, such as of clips long gone, each with its stamp, so it is read
     * again if a panel wants it. One read since the last edit stays, as it
     * may be on screen: let go, it would be read again and push out another.
     */
    private fun dropOldReadings() {
        var over = readings.size + 1 - MOST_READINGS
        if (over <= 0) return
        val oldest = readStamps.entries.iterator()
        while (over > 0 && oldest.hasNext()) {
            val (key, stamp) = oldest.next()
            if (stamp.edits == edits) continue
            oldest.remove()
            if (readings.remove(key) != null) over -= 1
        }
    }

    /** Read the project again off the main thread, and redraw. */
    internal fun reload() {
        val rust = rust ?: return
        rust.send({ it.editor.snapshot() }) { applySnapshot(it) }
    }

    /** The focus the selection leaves, as Rust decides it. */
    private fun followSelection() {
        if (holdingRows) return
        val next = focusAfterSelect(lanes, rowFocus, selectedClip)
        if (next != rowFocus) rowFocus = next
    }

    /** Group [lanes] into the rows to draw for the focus. */
    private fun regroup() {
        val lanes = lanes
        val grouped = timelineRows(lanes, rowFocus).mapNotNull { row ->
            val indices = row.lanes.map { it.toInt() }.filter { it in lanes.indices }
            val first = indices.firstOrNull() ?: return@mapNotNull null
            val lane = if (row.summary) {
                val members = indices.map { lanes[it] }
                lanes[first].copy(
                    main = false,
                    group = row.group,
                    locked = members.all { it.locked },
                    muted = members.all { it.muted },
                    off = members.all { it.off },
                    // Rust's order, bottom first, so a later clip draws over.
                    clips = members.flatMap { it.clips }.associateBy { it.id }.let { byId ->
                        row.order.mapNotNull { byId[it] }
                    },
                )
            } else {
                lanes[first]
            }
            ShownRow(lane, indices, row.group, row.summary, row.stacked.toSet())
        }
        if (grouped != rows) rows = grouped
        val lined = timelineLines(lanes, rowFocus)
        if (lined != lines) lines = lined
    }

    /**
     * The lane a clip dropped on drawn row [shown] goes to: that row's own lane, the clip's own
     * lane when it was taken from a row of several, or one past the last lane below the rows.
     */
    fun laneRow(shown: Int, start: Int, clip: String): Int {
        val found = lanes.indexOfFirst { lane -> lane.clips.any { it.id == clip } }
        val own = if (found < 0) lanes.size else found
        if (start in rows.indices && rows[start].summary) return own
        val lane = rows.getOrNull(shown)?.lanes?.firstOrNull() ?: return lanes.size
        // Main is pinned: a clip let go over it stays on its own row.
        if (lanes.getOrNull(lane)?.main == true && lanes.getOrNull(own)?.main != true) return own
        return lane
    }

    /**
     * What Rust is told for a clip dropped on drawn row [row], or, with [between], the gap above it: a lane as
     * [laneRow] reads it, or a gap between lanes (the lanes above it).
     *
     * Rows are drawn main first and then by kind, while lanes keep the desktop's order, so a gap is read by the
     * held clip's kind: under a row of its kind it is after that row's last lane, else above a row of its kind it
     * is before that row's first lane. A gap by no row of its kind is a drop on the row above it. A clip taken
     * from a row of several moves in time only.
     */
    fun laneSpot(row: Int, between: Boolean, start: Int, clip: String): Pair<Int, Boolean> {
        if (!between) return laneRow(row, start, clip) to false
        if (start in rows.indices && rows[start].summary) return laneRow(start, start, clip) to false
        val own = lanes.indexOfFirst { lane -> lane.clips.any { it.id == clip } }
        if (own < 0) return laneRow(row, start, clip) to false
        val kind = lanes[own].group
        fun ofKind(drawn: Int) = drawn in rows.indices && !rows[drawn].lane.main && rows[drawn].group == kind
        if (ofKind(row - 1)) rows[row - 1].lanes.maxOrNull()?.let { return it + 1 to true }
        if (ofKind(row)) rows[row].lanes.minOrNull()?.let { return it to true }
        return laneRow((row - 1).coerceAtLeast(0), start, clip) to false
    }

    /**
     * The drawn gap, as [laneSpot] reads gaps, where a new lane at [lane] (the lanes above it) for a clip of [kind]
     * shows: under the drawn row of that kind whose last lane is just above it, else above the drawn row that holds
     * it, else under the rows.
     */
    fun drawnGap(lane: Int, kind: RowGroup?): Int {
        val above = rows.indexOfFirst { !it.lane.main && it.group == kind && it.lanes.maxOrNull() == lane - 1 }
        if (above >= 0) return above + 1
        val holds = rows.indexOfFirst { lane in it.lanes }
        return if (holds >= 0) holds else rows.size
    }

    /**
     * Turn drawn row [shown] off from its icon, or on again when it is off: a kind's row turns every
     * lane of that kind, an open kind's row its own lane. Rust decides what off means for each kind.
     */
    fun toggleRowOff(shown: Int) {
        val row = rows.getOrNull(shown) ?: return
        val ids = row.lanes.mapNotNull { lanes.getOrNull(it)?.id }
        val off = !row.lane.off
        edit { it.setRowsOff(ids, off) }
    }

    private fun applySnapshot(snapshot: Result<Snapshot>) {
        edits += 1
        snapshot.onSuccess { read ->
            if (lanes != read.lanes) {
                lanes = read.lanes
                regroup()
            }
            durationUs = read.durationUs
            if (ratios != read.ratios) ratios = read.ratios
            if (background != read.background) background = read.background
            if (linkage != read.linkageEnabled) linkage = read.linkageEnabled
            showTimeline(read.cuts, read.coverFile)
            beats = lanes.filter { it.kind == LaneKind.AUDIO }
                .flatMap { lane -> lane.clips }
                .associate { clip -> clip.id to clip.beatsUs }
                .filterValues { it.isNotEmpty() }
        }.onFailure { show(it) }
        val id = selectedClip
        if (id != null && lanes.none { lane -> lane.clips.any { it.id == id } }) {
            selectedClip = null
        }
        playheadUs = playheadUs.coerceAtMost(durationUs)
        refreshStage(thenDraw = true)
        sweepVoices()
    }

    // Strip

    /** Zoom by `factor` for a strip `width` dp wide. */
    fun zoom(start: Double, factor: Double, width: Double) {
        val rust = rust ?: return
        rust.send({ it.editor.zoom(start, factor, width) }) { zoomed -> zoomed.onSuccess { pixelSize = it } }
    }

    /**
     * Read the ticks and tiles when the strip, `halfWidth` dp each side
     * of the playhead, leaves the window last read, the zoom changes, or the
     * cut changes. The window reaches a screen past each side.
     */
    fun refreshStrip(halfWidth: Double) {
        val rust = rust ?: return
        if (halfWidth <= 0) return
        lastHalfWidth = halfWidth
        // At rest nothing is read: it would start again what was given back. [wake] reads.
        if (rested) return
        if (stripReading) {
            stripAgain = true
            return
        }
        val reach = (halfWidth / pixelSize).toLong()
        val from = playheadUs - reach
        val to = playheadUs + reach
        // A screen's margin each side, so the next window is read before the
        // strip reaches the edge of this one; the window starts no earlier
        // than zero, so near the start it is not read again every frame.
        stripWindow?.let { window ->
            if (window.pixelSize == pixelSize && window.edit == edits &&
                window.from <= (from - reach).coerceAtLeast(0) && window.to >= to + reach
            ) {
                return
            }
        }
        val wideFrom = (playheadUs - 3 * reach).coerceAtLeast(0)
        val wideTo = playheadUs + 3 * reach
        val size = pixelSize
        val edit = edits
        stripWindow = StripWindow(wideFrom, wideTo, size, edit)
        stripReading = true
        rust.send({ queue ->
            val editor = queue.editor
            Triple(
                editor.ruler(size, wideFrom, wideTo),
                editor.film(wideFrom, wideTo, size, FILM_HEIGHT).associate { it.clipId to it.tiles },
                editor.waves(wideFrom, wideTo, size).associateBy { it.clipId },
            )
        }) { read ->
            stripReading = false
            read.onSuccess { (ruler, film, wave) ->
                keepLayout(size, edit, ruler, film)
                waves = wave
                fetchThumbs()
            }.onFailure {
                stripWindow = null
                show(it)
            }
            if (stripAgain) {
                stripAgain = false
                refreshStrip(lastHalfWidth)
            }
        }
    }

    /**
     * Fetch the stored pictures of `tiles` not yet held, all in one call, and
     * keep the least recently shown within [THUMB_BYTES]: the tiles in `shown`
     * are never dropped. Pictures scrolled away stay, so a part of the cut
     * visited before shows at once.
     */
    internal fun fetchThumbs(tiles: List<Tile>, fetching: MutableSet<String>, shown: Collection<String>) {
        // A read marks the shown tiles as the most recently used.
        for (key in shown) thumbLedger.use[key]
        trimThumbs(shown)
        val editor = offMain ?: return
        val wanted = tiles.filter { it.ready && thumbs[it.key] == null && it.key !in fetching }.map { it.key }.distinct()
        if (wanted.isEmpty()) return
        fetching += wanted
        scope.launch {
            val pictures = withContext(Dispatchers.Default) {
                runCatching { editor.thumbs(wanted).mapNotNull { named -> named.frame.bitmap()?.let { named.key to it } } }
                    .getOrDefault(emptyList())
            }
            fetching -= wanted.toSet()
            for ((key, image) in pictures) {
                thumbs[key] = image
                val bytes = image.width * image.height * 4
                thumbLedger.use.put(key, bytes)?.let { thumbLedger.bytes -= it }
                thumbLedger.bytes += bytes
            }
            trimThumbs(shown)
        }
    }

    /** Whether the editor is at [rest]: until [wake] nothing is read for the strip again. */
    private var rested = false

    /**
     * The app went out of sight: give back the preview's open clips and the
     * filmstrip pictures not on screen. An export keeps its editor busy and
     * is left alone.
     */
    fun rest() {
        rested = true
        // Play ends first: Rust gives nothing back while it plays, and the
        // picture a pause asks for is not drawn at rest.
        if (isPlaying) pause()
        stripRetry?.cancel()
        trimThumbs(readFilm.values.flatten().map { it.key }, limit = 0)
        release()
    }

    /** Ask Rust for what it holds. Nothing is asked while an export has the editor: [endExport] asks then. */
    private fun release() {
        rust?.post { it.editor.releaseMemory() }
    }

    /**
     * The app is back in sight: read the strip again, as Rust dropped the
     * pictures it had ready, and draw the picture not drawn at rest.
     */
    fun wake() {
        if (!rested) return
        rested = false
        stripWindow = null
        refreshStrip(lastHalfWidth)
        if (waiting != null) draw()
    }

    /** Drop the least recently shown pictures past `limit` bytes, never one of `shown`. */
    private fun trimThumbs(shown: Collection<String>, limit: Long = THUMB_BYTES) {
        if (thumbLedger.bytes <= limit) return
        val keep = shown.toHashSet()
        val entries = thumbLedger.use.entries.iterator()
        while (thumbLedger.bytes > limit && entries.hasNext()) {
            val (key, bytes) = entries.next()
            if (key in keep) continue
            entries.remove()
            thumbLedger.bytes -= bytes
            thumbs.remove(key)
        }
    }

    /**
     * Lay the window just read over the ticks and tiles already laid out at
     * the same zoom and cut, so a part of the cut seen before draws at once
     * when the strip comes back to it: the next window read waits its turn
     * on the editor thread, behind a picture being decoded, for up to a
     * second where it takes 5 to 15 ms.
     */
    private fun keepLayout(size: Double, edit: Int, ruler: List<Tick>, film: Map<String, List<Tile>>) {
        readFilm = film
        val same = layoutOf == Pair(size, edit) && films.values.sumOf { it.size } + ticks.size < MAX_LAID_OUT
        layoutOf = Pair(size, edit)
        if (!same) {
            ticks = ruler
            films = film
            return
        }
        ticks = if (ruler.isEmpty()) {
            ticks
        } else {
            val from = ruler.first().timeUs
            val to = ruler.last().timeUs
            (ticks.filter { it.timeUs < from || it.timeUs > to } + ruler).sortedBy { it.timeUs }
        }
        val laid = films.toMutableMap()
        for ((id, tiles) in film) {
            val old = laid[id]
            laid[id] = if (old.isNullOrEmpty() || tiles.isEmpty()) {
                tiles.ifEmpty { old.orEmpty() }
            } else {
                val from = tiles.first().left
                val to = tiles.last().let { it.left + it.width }
                (old.filter { it.left + it.width <= from + 0.5 || it.left >= to - 0.5 } + tiles).sortedBy { it.left }
            }
        }
        films = laid
    }

    /** Fetch the stored pictures not yet held. While some are still being decoded, read the tiles again shortly. */
    private fun fetchThumbs() {
        // The window last read, not all that is laid out: a tile kept from
        // an earlier read may say it is not ready long after it is.
        val tiles = readFilm.values.flatten()
        val shown = tiles.map { it.key }
        fetchThumbs(tiles, fetching, shown)
        stripRetry?.cancel()
        if (rested) return
        if (tiles.any { !it.ready } || waves.values.any { !it.ready }) {
            stripRetry = scope.launch {
                delay(250)
                stripWindow = null
                refreshStrip(lastHalfWidth)
            }
        }
    }

    // Picture

    /** A preview surface and its size in pixels. */
    private class PreviewView(val surface: Surface, val width: Int, val height: Int) {
        fun sameAs(other: PreviewView?) =
            other != null && other.surface === surface && other.width == width && other.height == height
    }

    /**
     * A preview's surface was laid out at `width` by `height` pixels. `full`
     * for the full screen's. Rust is told without waiting.
     */
    fun previewLaidOut(surface: Surface, width: Int, height: Int, full: Boolean) {
        val view = PreviewView(surface, width, height)
        if (full) fullView = view else inlineView = view
        tellView()
    }

    /**
     * A preview's surface is going. Rust lets go of it before this returns,
     * as Android asks of `surfaceDestroyed`, and shows on the other preview
     * if one is left.
     */
    fun previewGone(surface: Surface, full: Boolean) {
        if (full) {
            if (fullView?.surface === surface) fullView = null
        } else if (inlineView?.surface === surface) {
            inlineView = null
        }
        if (toldView?.surface === surface) {
            toldView = null
            val editor = opened
            if (exporting) {
                // The export holds the editor thread, so nothing draws now;
                // the window is let go once it is done.
                runCatching { editor?.detachPreview() }
            } else {
                runCatching { editor?.releasePreview() }
            }
        }
        tellView()
    }

    /** A sheet showing the still opened; each picture is read back into [picture] from now on. */
    fun holdStill() {
        stillHolds += 1
        if (stillHolds == 1) draw()
    }

    /** A sheet showing the still closed. */
    fun releaseStill() {
        stillHolds = (stillHolds - 1).coerceAtLeast(0)
    }

    /**
     * Tell Rust which surface to show on, and its size, if that changed, and
     * show the picture there. Neither call waits for the editor.
     */
    private fun tellView() {
        val editor = opened ?: return
        val want = fullView ?: inlineView
        val before = toldView
        if (want?.sameAs(before) == true || want == null && before == null) return
        toldView = want
        if (want != null && before != null && want.surface === before.surface) {
            runCatching { editor.resizePreview(want.width.toUInt(), want.height.toUInt()) }
        } else if (want != null) {
            val window = PreviewWindow.acquire(want.surface)
            if (window == 0L) {
                toldView = null
                return
            }
            try {
                // Takes the window's reference over, attached or not.
                editor.attachPreview(window.toULong(), want.width.toUInt(), want.height.toUInt())
            } catch (error: Exception) {
                toldView = null
                show(error)
                return
            }
        } else {
            runCatching { editor.detachPreview() }
            return
        }
        if (!isPlaying) draw()
    }

    /**
     * Show the picture at the playhead on the preview's surface, off the
     * main thread; while one draws, only the newest time asked for waits.
     * Nothing is read back unless a sheet holds the still.
     */
    private fun draw() {
        waiting = playheadUs
        // Out of sight nothing is drawn: a picture would open its clips
        // again behind what [rest] gave back. [wake] draws it.
        if (rested) return
        val editor = offMain ?: return
        if (drawing) return
        val time = waiting ?: return
        waiting = null
        val onView = toldView != null
        val still = stillHolds > 0
        if (!onView && !still) {
            // No picture to wait for: the box shows at once.
            if (placed.first == selectedClip && stage != placed.second) stage = placed.second
            return
        }
        drawing = true
        val box = placed
        scope.launch {
            val began = System.nanoTime()
            val presented = if (onView) {
                withContext(Dispatchers.Default) { runCatching { editor.presentFrame(time) } }
            } else {
                null
            }
            RustGuard.drew(time, (System.nanoTime() - began) / 1e6, presented)
            val read = if (still) {
                withContext(Dispatchers.Default) {
                    runCatching {
                        val frame = editor.frame(time)
                        Triple(frame.bitmap(), frame.width.toFloat(), frame.height.toFloat())
                    }
                }
            } else {
                null
            }
            presented?.onSuccess { shown ->
                canvasAspect = shown.width.toFloat() / shown.height.toFloat().coerceAtLeast(1f)
            }?.onFailure {
                // A surface let go meanwhile has nothing to show on.
                if (toldView != null) show(it)
            }
            read?.onSuccess { (image, width, height) ->
                if (image != null) {
                    picture = image
                    if (!onView) canvasAspect = width / height.coerceAtLeast(1f)
                }
            }?.onFailure { show(it) }
            if (box.first == selectedClip) stage = box.second
            drawing = false
            // A picture already on its way when the app left opened its clips after they were given back.
            if (rested) release() else if (waiting != null) draw()
        }
    }

    /**
     * The editor screen left: stop playing, let the queue go, and close the
     * Rust editor, which gives back its thread, its sound stream, its
     * decoders and its pictures. Left open it kept them until the app was
     * killed, for every project opened.
     *
     * A long job still running is told to stop and can no longer save:
     * it would write this editor's old copy of the project over whatever
     * the project, opened again, has become. Its screen with its Stop
     * button is gone too, so left running it would only use the battery.
     *
     * Nothing here waits, but for a job's save being written at this very
     * moment: the calls already sent to Rust run first, their saves with
     * them, then the editor closes, on the door's thread. After this the
     * model reaches Rust no more.
     */
    fun close() {
        if (closed) return
        stopCoast()
        pause()
        saves.shut()
        speechStop = true
        afterExport.clear()
        leaveJobs()
        // Rust lets go of the preview's surface before it is destroyed, as
        // [previewGone] does when the surface goes first.
        if (toldView != null) runCatching { opened?.releasePreview() }
        toldView = null
        inlineView = null
        fullView = null
        val road = queue
        queue = null
        opened = null
        raw = null
        val editor = held.leave()
        road?.close()
        EditorDoor.shared.leave {
            // A call still running then keeps the editor until it returns.
            road?.drained(DRAIN_SECONDS)
            // A look still waiting for a slow save answers first: its
            // answer finds the screen gone and goes to the project list.
            saveWatch.drained(DRAIN_SECONDS)
            // No save comes after the last one to say that it failed.
            editor?.let { runCatching { it.settle() } }?.onFailure(LostSave::tell)
            editor?.close()
            // Only an editor that opened took the project.
            if (editor != null) EditorDoor.shared.projects.leave(path)
        }
    }

    /** Stop the long jobs of the panels' own files, and forget what they keep for this editor outside it. */
    private fun leaveJobs() {
        stopPicks()
        picks.ask = null
        leaveAI()
        leaveVoice()
        leaveSteady()
    }

    /**
     * The long job running in this editor, in words, or null. Leaving the
     * editor stops it, so the screen asks first.
     */
    val jobRunning: String?
        get() = ai?.tool
            ?: picks.work?.tool
            ?: voiceWork?.let { "Text to speech" }
            ?: steadying?.let { "Stabilize" }
            ?: speech?.let { "Captions" }
            ?: IMPORTING.takeIf { isImporting }

    // Captions

    /** What hearing speech is doing now, for its banner; null when nothing is. */
    var speech by mutableStateOf<SpeechWork?>(null)
        internal set

    /** The speech model is not on the phone: ask before its download. */
    var askSpeechModel by mutableStateOf(false)
        private set

    /** One step of hearing speech; `fraction` is how much has downloaded. */
    data class SpeechWork(val stage: SpeechStage, val fraction: Float? = null)

    /** The clip that waits for the model to download. */
    private var speechClip: String? = null

    @Volatile private var speechStop = false

    @Volatile private var speechShown = 0f

    /** Rust's question before the chosen model's download, with its size and license. */
    val speechQuestion: String get() = chosenSpeechModel().question

    /** Hear the chosen clip's speech into captions, asking for the model first when it is not here. */
    fun captions() {
        if (speech != null) {
            say("Captions are already on their way")
            return
        }
        val clip = captionTarget
        if (clip == null) {
            say("Add a video or sound with speech first")
            return
        }
        pause()
        if (!chosenSpeechModel().ready) {
            speechClip = clip.id
            askSpeechModel = true
            return
        }
        transcribe(clip.id)
    }

    /** The selected video or sound, else the main clip under the playhead, else the first main clip. */
    private val captionTarget: Clip?
        get() {
            val heard = lanes.filter { it.kind == LaneKind.VIDEO || it.kind == LaneKind.AUDIO }
            val chosen = selection?.takeIf { clip -> heard.any { lane -> lane.clips.any { it.id == clip.id } } }
            return chosen ?: clipUnderPlayhead ?: lanes.firstOrNull { it.main }?.clips?.firstOrNull()
        }

    fun declineSpeechModel() {
        askSpeechModel = false
        speechClip = null
    }

    /** Download the model, then hear the clip that waited for it. */
    fun acceptSpeechModel() = acceptSpeechModel { root, wanted, progress ->
        downloadSpeechModelOf(root, wanted, progress)
    }

    /** [acceptSpeechModel] with the download given, off the main thread, for a test. */
    internal fun acceptSpeechModel(download: (String, String, SpeechProgress) -> Unit) {
        askSpeechModel = false
        val clip = speechClip ?: return
        speechClip = null
        speechStop = false
        speechShown = 0f
        speech = SpeechWork(SpeechStage.DOWNLOADING, 0f)
        val root = Places.root
        val wanted = chosenSpeechModel().id
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { download(root, wanted, speechProgress) }
            }
            result.onSuccess { transcribe(clip) }.onFailure {
                speech = null
                if (speechStop) say("Download stopped. It goes on from here next time.") else show(it)
            }
        }
    }

    /** Stop the download; what came in is kept. */
    fun stopSpeech() {
        speechStop = true
        if (speechAfterExport != null) {
            speechAfterExport = null
            speech = null
        }
    }

    /** The clip to hear once the export that has the editor ends: its model came in meanwhile. */
    private var speechAfterExport: String? = null

    private fun transcribe(clip: String) {
        val editor = offMain
        if (editor == null) {
            // The banner stays: the captions still come, after the export.
            if (exporting) speechAfterExport = clip else speech = null
            return
        }
        speech = SpeechWork(SpeechStage.LOADING)
        scope.launch {
            val result = withContext(Dispatchers.Default) {
                runCatching {
                    editor.transcribe(clip, speechProgress)
                    saveJob(editor)
                }
            }
            speech = null
            result.onSuccess {
                reload()
                say("Captions added")
            }.onFailure { show(it) }
        }
    }

    /** Rust calls these from its own threads; the state changes on the main thread. */
    private val speechProgress = object : SpeechProgress {
        override fun stage(stage: SpeechStage) {
            scope.launch {
                val now = speech
                if (now != null && now.stage != stage) speech = SpeechWork(stage)
            }
        }

        override fun fraction(done: Float): Boolean {
            if (done - speechShown >= 0.002f || done >= 1f) {
                speechShown = done
                scope.launch {
                    val now = speech
                    if (now?.stage == SpeechStage.DOWNLOADING) speech = now.copy(fraction = done)
                }
            }
            return !speechStop
        }
    }

    companion object {
        /** Tile height the filmstrip asks for, in dp. */
        const val FILM_HEIGHT = 52.0

        /** How long after the last save the disk is asked how it went: longer than a save takes, so nothing waits for it. */
        private const val SAVE_CHECK_MS = 1_000L

        /** How many readings are kept, but for those read since the last edit. */
        private const val MOST_READINGS = 400

        /** Said for an edit asked for before the project has opened, and for one after it failed to. */
        internal const val NOT_OPEN_YET = "The project is still opening, so that was not done. Try again."
        internal const val NOT_OPEN = "The project did not open, so that was not done."

        /** Said by an editor asked to open a project another editor still has open. */
        internal const val ALREADY_OPEN = "This project is already open. Go back to it to keep editing."

        /** The longest the calls already sent are waited for before a left editor closes. */
        private const val DRAIN_SECONDS = 30L

        /** How often play reads the selection's box, keys and masks again: 5 times a second. */
        private const val PLAY_READ_NS = 200_000_000L
    }
}

/** What the text panel shows of a title: its style, the pattern of the letters selected, and its face's axes. */
data class TextRead(val style: TextStyle, val pattern: TextPattern?, val axes: List<FontAxis>)

/** A clip's fade in and fade out. Zero is no fade. */
data class Fade(val inUs: Long, val outUs: Long)

val Clip.endUs: Long get() = startUs + durationUs

fun Clip.covers(time: Long): Boolean = time in startUs until endUs

/** Bytes of filmstrip pictures held to draw, past which the least recently shown go. */
private const val THUMB_BYTES = 64L shl 20

/** Ticks and tiles kept laid out past the window read, before starting over from the window. */
private const val MAX_LAID_OUT = 6000

/** What the held filmstrip pictures weigh, kept beside [EditorModel.thumbs]. */
class ThumbLedger {
    val use = LinkedHashMap<String, Int>(64, 0.75f, true)
    var bytes = 0L
}

/** The premultiplied RGBA bytes as an image, or null when the size and bytes disagree. */
fun Frame.bitmap(): ImageBitmap? {
    val width = width.toInt()
    val height = height.toInt()
    if (width <= 0 || height <= 0 || rgba.size != width * height * 4) return null
    // ARGB_8888 keeps its bytes in R, G, B, A order in memory.
    val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(rgba))
    return bitmap.asImageBitmap()
}

/** A row the timeline draws: one lane, or every lane of a kind on one line. */
data class ShownRow(
    /** What it draws: the lane itself, or one holding every clip of its lanes in the order to draw them. */
    val lane: Lane,
    /** The lanes it draws, by their index in [EditorModel.lanes]. */
    val lanes: List<Int>,
    val group: RowGroup?,
    /** Several lanes on one line: a clip on it moves in time only. */
    val summary: Boolean,
    /** Clips drawn over another of the same start and end, which show the edge of a card behind them. */
    val stacked: Set<String> = emptySet(),
)

