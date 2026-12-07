package com.scytheralpha.cutlass_android

import android.content.Context
import android.content.Intent
import android.os.Process
import android.os.SystemClock
import android.util.Log
import java.io.File
import uniffi.cutlass_ffi_bindings.Editor
import uniffi.cutlass_ffi_bindings.ExportProgress
import uniffi.cutlass_ffi_bindings.LaneKind
import uniffi.cutlass_ffi_bindings.Mastering
import uniffi.cutlass_ffi_bindings.MixLevels
import uniffi.cutlass_ffi_bindings.SpeechChoice
import uniffi.cutlass_ffi_bindings.SpeechProgress
import uniffi.cutlass_ffi_bindings.SpeechStage
import uniffi.cutlass_ffi_bindings.clearUndoQuestion
import uniffi.cutlass_ffi_bindings.createProject
import uniffi.cutlass_ffi_bindings.deleteProject
import uniffi.cutlass_ffi_bindings.downloadSpeechModelOf
import uniffi.cutlass_ffi_bindings.effectChoicesIn
import uniffi.cutlass_ffi_bindings.listProjects
import uniffi.cutlass_ffi_bindings.loudnessTargets
import uniffi.cutlass_ffi_bindings.renameProject
import uniffi.cutlass_ffi_bindings.setSpeechChoice
import uniffi.cutlass_ffi_bindings.speechChoice
import uniffi.cutlass_ffi_bindings.speechModels

/**
 * Loudness, undo across a reopen, caption speech models and saved effect
 * presets tried on the phone without a hand on it, for bench builds only,
 * as the iPhone's `GapsBenchB.swift`.
 *
 * Launched with the extra `cutlassGapsB <steps>` (joined by commas), the
 * app works on its own projects named "Gaps test …" through the same Rust
 * calls the panels make, logs every line to the `cutlass-gapsb` tag, and
 * stays on the projects screen. The speech clip is `gaps-speech.m4a` in
 * the app's external `gaps` folder. The steps are the iPhone's: loudness,
 * undo-edit, undo-kill, undo-killcheck, undo-clear, captions, presets.
 */
object GapsBenchB {
    private const val TAG = "cutlass-gapsb"

    private var steps: List<String>? = null
    private var media: File? = null

    fun read(context: Context, intent: Intent?) {
        if (!BuildConfig.BENCH || intent == null) return
        steps = intent.getStringExtra("cutlassGapsB")?.split(',')?.map { it.trim() } ?: return
        media = context.getExternalFilesDir("gaps")
    }

    private fun say(text: String) {
        Log.i(TAG, text)
    }

    /** Run the steps asked for on a thread of their own. */
    fun run() {
        val steps = steps ?: return
        this.steps = null
        Thread {
            say("start ${steps.joinToString(",")}")
            for (step in steps) {
                runCatching {
                    when (step) {
                        "loudness" -> loudness()
                        "undo-edit" -> undoEdit()
                        "undo-kill" -> undoKill()
                        "undo-killcheck" -> undoKillCheck()
                        "undo-clear" -> undoClear()
                        "captions" -> captions()
                        "presets" -> presets()
                        else -> say("unknown step $step")
                    }
                }.onFailure { say("$step failed: ${it.rustError.message ?: it}") }
            }
            say("DONE")
        }.start()
    }

    // Projects

    private val speechFile: String get() = File(media, "gaps-speech.m4a").path

    /** The project named `name`, made when there is none, or made again when `fresh`. */
    private fun project(name: String, fresh: Boolean): String {
        listProjects(Places.root).firstOrNull { it.name == name }?.let { found ->
            if (!fresh) return found.path
            deleteProject(Places.root, found.path)
        }
        val path = createProject(Places.root)
        renameProject(Places.root, path, name)
        return path
    }

    private fun open(path: String): Editor = Editor.open(Places.root, Places.bundle, path)

    private fun seconds(since: Long): String = "%.2f s".format((SystemClock.elapsedRealtime() - since) / 1000.0)

    /** The speech clip, `seconds` long, at the start of the project. */
    private fun speechClip(editor: Editor, seconds: Long): String {
        val clip = editor.append(editor.import(speechFile))
        editor.trim(clip, false, seconds * 1_000_000, 0, 0)
        return clip
    }

    // Loudness

    private fun levels(levels: MixLevels): String {
        val loudness = levels.integrated?.let { "%.2f LUFS".format(it) } ?: "no loudness"
        return loudness + ", true peak %.2f dBTP, gain %.2f dB over %.1f s".format(
            levels.truePeakDb, levels.gainDb, levels.seconds,
        )
    }

    private fun loudness() {
        val asMixed = Mastering(null, null)
        open(project("Gaps test loudness", fresh = true)).use { editor ->
            speechClip(editor, 30)
            say("loudness: the clip as it sums: ${levels(editor.measureMix(asMixed))}")
            for (target in loudnessTargets().filter { it == -14f || it == -23f }) {
                val mastering = Mastering(-1f, target)
                editor.setMastering(mastering)
                editor.save()
                say("loudness: target $target, stored ${editor.mastering()}")
                say("loudness: mastered mix measures ${levels(editor.measureMix(mastering))}")
                val file = File(media, "gaps-loudness${(-target).toInt()}.mp4")
                file.delete()
                val started = SystemClock.elapsedRealtime()
                val exported = editor.export(file.path, 720u, Quiet)
                say("loudness: exported ${exported.frames} frames ${exported.width}x${exported.height} in ${seconds(started)}")
                // Read the file back as a clip of a project of its own, as it sums.
                open(project("Gaps test loudness check", fresh = true)).use { reader ->
                    reader.append(reader.import(file.path))
                    say("loudness: the export read back measures ${levels(reader.measureMix(asMixed))}; target $target")
                }
                file.delete()
            }
            editor.save()
        }
    }

    // Undo

    private fun state(editor: Editor): String {
        val shown = editor.lanes().flatMap { it.clips }.joinToString(" ") {
            "%.2fs@%.2f".format(it.durationUs / 1e6, it.volume)
        }
        val undo = editor.undoState()
        return "clips [$shown], undo ${undo.canUndo}, redo ${undo.canRedo}"
    }

    private fun undoEdit() {
        val path = project("Gaps test undo", fresh = true)
        open(path).use { editor ->
            val clip = speechClip(editor, 10)
            val second = editor.split(clip, 5_000_000)
            editor.setVolume(clip, 0.5)
            editor.setVolume(second, 0.25)
            editor.undo()
            editor.save()
            say("undo-edit: before closing: ${state(editor)}")
        }
        // Closed: the editor is let go, which waits for the last save.
        open(path).use { editor ->
            say("undo-edit: opened again: ${state(editor)}")
            editor.redo()
            say("undo-edit: redo: ${state(editor)}")
            var undone = 0
            while (editor.undoState().canUndo) {
                editor.undo()
                undone += 1
                say("undo-edit: undo $undone: ${state(editor)}")
            }
            for (step in 1..undone) {
                editor.redo()
                say("undo-edit: redo $step: ${state(editor)}")
            }
            editor.save()
        }
    }

    private fun undoKill() {
        val editor = open(project("Gaps test undo", fresh = false))
        val first = editor.lanes().flatMap { it.clips }.firstOrNull()
        if (first == null) {
            say("undo-kill: no clip; run undo-edit first")
            return
        }
        editor.setVolume(first.id, 0.75)
        // As every edit does: handed to the save thread, not waited for.
        editor.save()
        say("undo-kill: before the kill: ${state(editor)}")
        Thread.sleep(1000)
        say("undo-kill: killing the app")
        Process.killProcess(Process.myPid())
    }

    private fun undoKillCheck() {
        open(project("Gaps test undo", fresh = false)).use { editor ->
            say("undo-killcheck: opened after the kill: ${state(editor)}")
            editor.undo()
            say("undo-killcheck: undo: ${state(editor)}")
            editor.redo()
            say("undo-killcheck: redo: ${state(editor)}")
            editor.save()
        }
    }

    private fun undoClear() {
        val path = project("Gaps test undo", fresh = false)
        open(path).use { editor ->
            say("undo-clear: before: ${state(editor)}")
            say("undo-clear: asks \"${clearUndoQuestion()}\"")
            editor.clearUndoHistory()
            say("undo-clear: cleared: ${state(editor)}")
        }
        open(path).use { editor -> say("undo-clear: opened again: ${state(editor)}") }
    }

    // Captions

    private fun captions() {
        open(project("Gaps test captions", fresh = true)).use { editor ->
            val clip = speechClip(editor, 30)
            val kept = speechChoice(Places.root)
            for (model in speechModels(Places.root)) {
                say("captions: ${model.name}, on the phone ${model.ready}")
                if (!model.ready) {
                    say("captions: asks \"${model.question}\"")
                    val started = SystemClock.elapsedRealtime()
                    downloadSpeechModelOf(Places.root, model.id, Listener())
                    say("captions: downloaded ${model.short} in ${seconds(started)}")
                }
                // The panel's path: the choice kept in the settings, then
                // Auto captions hears with it.
                setSpeechChoice(Places.root, SpeechChoice(model.id, ""))
                val started = SystemClock.elapsedRealtime()
                editor.transcribe(clip, Listener())
                val took = seconds(started)
                val words = captionText(editor)
                say("captions: ${model.short} heard 30 s in $took: ${words.size} captions, \"${words.joinToString(" ").take(160)}\"")
                editor.undo()
            }
            setSpeechChoice(Places.root, kept)
            editor.save()
        }
    }

    private fun captionText(editor: Editor): List<String> {
        val first = editor.lanes().firstOrNull { it.kind == LaneKind.TEXT }?.clips?.firstOrNull() ?: return emptyList()
        return editor.captionLines(first.id).map { it.text }
    }

    // Presets

    private fun presets() {
        open(project("Gaps test presets", fresh = true)).use { editor ->
            speechClip(editor, 5)
            val folder = File(Places.root, "Presets/Effects")
            for ((recipe, wanted) in listOf("recipe/fractal-clouds" to "Gaps test noise", "recipe/bulge-pulse" to "Gaps test distortion")) {
                val effect = editor.addEffect(recipe, 0)
                val size = editor.effectPresetSize(effect, 500_000)
                val name = editor.saveEffectPreset(effect, 500_000, wanted)
                say("presets: $recipe saved as \"$name\" keeping $size effect")
                val yours = effectChoicesIn("", "Yours")
                val mine = yours.firstOrNull { it.name == name }
                say("presets: Yours lists ${yours.map { it.name }}; found ${mine?.id ?: "nothing"}")
                say("presets: Presets/Effects holds ${folder.list()?.toList()}")
                if (mine != null) {
                    val placed = editor.addEffect(mine.id, 6_000_000)
                    say("presets: the preset placed again as clip $placed")
                    editor.forgetEffectPreset(mine.id)
                    say("presets: deleted again; Presets/Effects holds ${folder.list()?.toList()}")
                }
            }
            editor.save()
        }
    }

    private object Quiet : ExportProgress {
        override fun progress(done: ULong, total: ULong): Boolean = true
    }

    private class Listener : SpeechProgress {
        private var last = -1

        override fun stage(stage: SpeechStage) = say("captions: stage $stage")

        override fun fraction(done: Float): Boolean {
            val tenth = (done * 10).toInt()
            if (tenth != last) {
                last = tenth
                say("captions: download ${tenth * 10}%")
            }
            return true
        }
    }
}
