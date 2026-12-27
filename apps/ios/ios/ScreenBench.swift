#if DEBUG
import AVFoundation
import Darwin
import os
import Photos
import SwiftUI
import UIKit

/// Checks of the editor's screen made without a hand on the phone, for
/// Debug builds only.
///
/// Launched with `-cutlassBenchScreen <check>`, the app makes the project
/// "Screen test" afresh from three photos it draws and a title, runs one
/// check on it, prints what it saw and `BENCH screen PASS` or `FAIL`, and
/// quits. The checks:
///
/// - `replace`: Replace is tapped on the first clip and the second is
///   selected while the pick still loads. The first one's media changes.
/// - `export`: with the phone on its side, the export sheet's Close shows,
///   and Export and Save as template can be reached.
/// - `panels`: with the phone on its side, the picture and the main row
///   stay in sight beside every tool panel, and its Done can be reached.
///   Over the keyboard only the picture has to.
///   The heights upright are printed, to compare builds.
/// - `enlarged`: with the picture dragged as large as the grip lets it, a
///   tool panel leaves the timeline in sight and is wholly on the screen,
///   and the picture is as large again once the panel is closed.
/// - `access`: what VoiceOver is given for the strip: every clip, selected
///   by its action, moved, and trimmed by its grips, and the playhead.
/// - `slip`: VoiceOver slips a clip in the Slip panel, a tenth of a second of
///   footage a swipe, at another speed and backward too.
/// - `notice`: what the editor says is handed to VoiceOver too.
/// - `cover`: the Cover sheet shows that a cover is saved, why one is not and
///   that a picture is coming in, and says it is saved only once it is.
/// - `importing`: Export waits while clips come in, also once a quick
///   Replace has ended during a slow pick, and for a pick for a template's
///   place or the cover; an edit made while an export has the project says
///   that it was not done.
/// - `broken`: a project listed but not opening keeps its reason on screen.
/// - `twins`: a library video brought in twice at once, for the main row and
///   over it, is two clips with a file each, and a write to a name in use
///   leaves the file there. Needs a video in the photo library and leave to
///   read it.
/// - `again`: a library video, then a photo, brought in a second time is a
///   second clip and no second file. Needs both in the photo library.
/// - `captions`: a subtitle file in Windows-1252 comes in with its letters.
/// - `missing`: with the second clip's file gone, Export says which it is and
///   writes no movie.
/// - `unsaved`: a movie Photos refuses, one spoiled on its way there, is not
///   put down to Photos access. Needs `simctl privacy <device> grant photos-add`.
/// - `noaccess`: with that access and `photos` revoked, the sheet does say it is off.
/// - `refused`: leave to read a file from Files ends when Rust refuses the
///   file, and when an export has the project.
/// - `leave`, then `swept` in a second launch: copies of picked files and an
///   export the first one leaves behind, as a killed app does, are gone.
/// - `halfread`: a photo that fails to load leaves no copy behind. Needs
///   a HEIC photo of the simulator's library spoiled on the Mac's disk, and
///   another photo's file taken away there.
/// - `sticker`: a small PNG file of 144 megapixels is refused as a sticker,
///   and one kept by an earlier build is not decoded for its tile.
///
/// - `memory`: a memory warning from the system, and the way to the
///   background, close the clips the preview holds open and let the voice
///   model go, and what is on screen is drawn again after.
/// - `ruler`: the ruler has its labels right after each jump of a fast scroll.
/// - `taps`: play tapped again right after a pause plays, and a pause right
///   after play leaves nothing playing.
/// - `loops`: a template's page plays over and over, and keeps the screen on
///   for the first time through only, and again after a tap on Play.
/// - `words`: words typed into a template's text are in the project once the
///   app has left the screen, with the field still open, and once Export
///   is tapped; after Done the timeline's field never says older words. It prints `BENCH
///   screen leave now`, twice: bring another app to the front then, and this
///   one back some seconds later (`simctl launch` does both).
///
/// - `readings`: a value on screen stays as read when many more are read, and
///   one let go is read again when it is shown again.
/// - `targets`: each button of the row under the picture is 44 points or more
///   each way, none lies over another, and Play stays in the middle; the
///   grip under it has 20 points of its own and asks for no finger outside
///   them; Play over the full screen picture is 44 points each way. Upright,
///   on a phone 402 points wide or more.
/// - `largetext`: the clock and Play stay apart, and in Basic the sliders'
///   names and values are shown whole. Launch it also with
///   `-UIPreferredContentSizeCategoryName UICTContentSizeCategoryAccessibilityXL`.
/// - `speech`: the speech model in use says that it is selected.
/// - `speechrefused`: a speech model that cannot be kept says why, in words.
/// - `previewer`: the handles of the media previewer's kept part say where
///   they are and take a swipe. Needs a video in the photo library and leave
///   to read it.
/// - `swatches`: each color of Background and Chroma key has a name of its own.
/// - `length`: the slider of an animation's length says what it is and its seconds.
/// - `arrived`: a model whose download ends during an export is used once the
///   export gives the project back, for captions, the AI tools, picking and
///   Text to speech. No bytes are downloaded.
///
/// `export`, `panels`, `access`, `importing`, `broken`, `missing`, `unsaved`, `noaccess`, `words`, `targets`, `largetext`, `speech`, `speechrefused`, `previewer`, `swatches` and `length` read the accessibility tree, which the system builds only
/// when asked. In the simulator, before the launch:
/// `simctl spawn <device> defaults write com.apple.Accessibility
/// ApplicationAccessibilityEnabled -bool true`.
/// What the tiles of the `readings` check saw.
@Observable final class TileTally {
    /// Counts up for a new value to be asked for.
    var others = 0
    /// Tiles showing their default, as last drawn.
    @ObservationIgnored var blanks: Set<Int> = []
    @ObservationIgnored var bodies = 0
    var blank: Int { blanks.count }
}

private struct BenchTiles: View {
    let model: EditorModel
    let tally: TileTally
    let reads: OSAllocatedUnfairLock<Int>

    var body: some View {
        ScrollView {
            // Not lazy: all of them are drawn, as the template panel's places.
            VStack(spacing: 0) {
                BenchOther(model: model, tally: tally)
                ForEach(0..<500, id: \.self) { BenchTile(model: model, tally: tally, reads: reads, index: $0) }
            }
        }
        .background(.black)
    }
}

private struct BenchTile: View {
    let model: EditorModel
    let tally: TileTally
    let reads: OSAllocatedUnfairLock<Int>
    let index: Int

    var body: some View {
        let value = model.reading("bench tile \(index)", or: -1) { [reads, index] _ in
            reads.withLock { $0 += 1 }
            return index
        }
        tally.bodies += 1
        if value == index { tally.blanks.remove(index) } else { tally.blanks.insert(index) }
        return Text("\(value)").font(.system(size: 9)).foregroundStyle(.white).frame(height: 10)
    }
}

private struct BenchOther: View {
    let model: EditorModel
    let tally: TileTally

    var body: some View {
        let other = tally.others
        let value = model.reading("bench tile other \(other)", or: 0) { _ in other }
        return Text("other \(value)").font(.system(size: 9)).foregroundStyle(.white)
    }
}

@MainActor
enum ScreenBench {
    /// What the bench does to the editor's screen, as a finger would.
    struct Hands {
        let panel: (EditorScreen.Panel?) -> Void
        let export: (Bool) -> Void
        /// Tap Replace on the selected clip and pick these.
        let replace: ([PickedMedia]) -> Void
        /// Pick these for the main row.
        let add: ([PickedMedia]) -> Void
        /// The preview's and the strip's heights as laid out.
        let heights: () -> (preview: CGFloat, strip: CGFloat)
    }

    nonisolated static let check: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchScreen"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    private static let projectName = "Screen test"
    /// The project `words` makes from a template of the test project.
    private static let filledName = "Screen words"

    /// The test project, made afresh each launch.
    static func summary() -> ProjectSummary? {
        guard check != nil else { return nil }
        let root = Places.root
        for found in listProjects(root: root) where [projectName, filledName].contains(found.name) {
            try? deleteProject(root: root, project: found.path)
        }
        guard let path = try? createProject(root: root) else { return nil }
        try? renameProject(root: root, project: path, name: projectName)
        let made = listProjects(root: root).first { $0.name == projectName }
        if check == "broken" { spoil(path) }
        if check == "words" || check == "music" {
            do { return try filled(from: path) } catch { say("no project from a template: \(error)") }
        }
        return made
    }

    /// Put a photo and a title in the project at `path`, and make a project
    /// from it as a template.
    private static func filled(from path: String) throws -> ProjectSummary? {
        let root = Places.root
        let editor = try Editor.open(root: root, bundle: Places.bundle, project: path)
        _ = try editor.append(materialId: editor.import(path: photo("photo 1", hue: 0.3).path(percentEncoded: false)))
        let title = try editor.typeText(clipId: nil, content: "Hello there", face: "", atUs: 0)
        if check == "music" {
            _ = try editor.append(materialId: editor.import(path: quiet().path(percentEncoded: false)))
        }
        try editor.setAllReplaceable(on: true)
        for lane in try editor.lanes() where lane.kind == .audio {
            for clip in lane.clips { try editor.setTemplateMark(clipId: clip.id, mark: .music) }
        }
        if let title { try editor.setTemplateMark(clipId: title, mark: .text) }
        try editor.save()
        let template = try editor.saveTemplate(name: "Bench words", coverUs: 0, sound: true, flexible: true)
        defer { try? deleteTemplate(root: root, template: template) }
        let made = try useTemplate(root: root, template: template)
        try renameProject(root: root, project: made, name: filledName)
        return listProjects(root: root).first { $0.name == filledName }
    }

    /// Write over every project file of the folder at `path`, its copies and
    /// its timelines too: with any one of them whole, the project opens.
    private static func spoil(_ path: String) {
        let folder = URL(fileURLWithPath: path)
        let files = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil)?
            .compactMap { $0 as? URL }
            .filter { $0.lastPathComponent.contains(".json") } ?? []
        for file in files {
            try? Data("not a project".utf8).write(to: file)
        }
        say("files \(files.map(\.lastPathComponent))")
    }

    private static var failures: [String] = []

    private static func say(_ text: String) { print("BENCH screen " + text) }

    private static func expect(_ holds: Bool, _ what: String) {
        say((holds ? "ok: " : "NOT: ") + what)
        if !holds { failures.append(what) }
    }

    private static func nap(_ seconds: Double) async { try? await Task.sleep(for: .seconds(seconds)) }

    static func run(_ model: EditorModel, _ hands: Hands) async {
        setvbuf(stdout, nil, _IOLBF, 0)
        while model.isOpening { await nap(0.05) }
        if check == "broken" {
            await broken(model)
            return end()
        }
        if check == "words" {
            await words(model, hands)
            return end()
        }
        if check == "music" {
            await music(model, hands)
            return end()
        }
        await fill(model)
        let main = clips(model)
        expect(main.count == 3, "the project has three clips")
        if main.count == 3 {
            switch check {
            case "replace": await replace(model, hands)
            case "export": await export(hands)
            case "panels": await panels(model, hands)
            case "enlarged": await enlarged(model, hands)
            case "access": await access(model)
            case "slip": await slip(model, hands)
            case "notice": await notice(model)
            case "cover": await cover(model)
            case "importing": await importing(model, hands)
            case "twins": await twins(model)
            case "again": await again(model, hands)
            case "captions": await captions(model)
            case "sticker": await sticker(model)
            case "memory": await memory(model)
            case "missing": await missing(hands)
            case "taps": await taps(model)
            case "ruler": await ruler(model)
            case "loops": await loops(model)
            case "unsaved": await unsaved(hands, says: "Photos did not take the movie")
            case "noaccess": await unsaved(hands, says: "Photos access is off")
            case "refused": await refused(model)
            case "leave": leave()
            case "swept": await swept()
            case "halfread": await halfRead()
            case "readings": await readings(model)
            case "targets": await targets(model)
            case "largetext": await largeText(model, hands)
            case "speech": await speech()
            case "speechrefused": await speechRefused()
            case "previewer": await previewer()
            case "browser": await browser()
            case "swatches": await swatches(hands)
            case "length": await animationLength(model, hands)
            case "arrived": await arrived(model)
            default: expect(false, "a check named \(check ?? "")")
            }
        }
        end()
    }

    private static func end() {
        say(failures.isEmpty ? "PASS" : "FAIL")
        print("BENCH DONE")
        exit(failures.isEmpty ? 0 : 1)
    }

    private static func clips(_ model: EditorModel) -> [Clip] {
        model.lanes.first(where: \.main)?.clips ?? []
    }

    private static func fill(_ model: EditorModel) async {
        for index in 1...3 { model.importFile(at: photo("photo \(index)", hue: CGFloat(index) / 4)) }
        await nap(2)
        model.seek(500_000)
        model.typeText(into: TypingTarget(nil), "Hello there", face: model.fonts.first?.name ?? "") { _ in }
        await nap(2)
        model.selectedClip = nil
        await nap(0.5)
    }

    // MARK: The ruler

    /// Close in, so the project is many screens long, time jumps most of a
    /// screen at a time, as a hard flick moves it from one frame to the next.
    private static func ruler(_ model: EditorModel) async {
        let screen = model.lastHalfWidth * 2
        for _ in 0..<4 {
            model.zoom(from: model.pixelSize, by: 2, width: screen)
            await nap(0.3)
        }
        let step = Int64(screen * 0.8 / model.pixelSize)
        var (jumps, bare) = (0, 0)
        for pass in 0..<10 {
            var at: Int64 = 0
            while at < model.durationUs {
                model.seek(pass.isMultiple(of: 2) ? at : model.durationUs - at)
                await nap(0.016)
                let reach = Int64(model.lastHalfWidth / model.pixelSize)
                let first = model.ticks.first?.timeUs ?? .max
                let last = model.ticks.last?.timeUs ?? .min
                jumps += 1
                // Two labels at least in sight, and ticks to both sides.
                let from = max(model.playheadUs - reach, 0)
                let seen = model.ticks.filter { $0.major && (from...(model.playheadUs + reach)).contains($0.timeUs) }
                if seen.count < 2 || first > from || last < model.playheadUs + reach { bare += 1 }
                at += step
            }
        }
        expect(jumps >= 50, "time jumped \(jumps) times")
        expect(bare == 0, "the ruler was short of the screen's edge after \(bare) of them")
    }

    // MARK: Play

    private static func taps(_ model: EditorModel) async {
        for gap in [0, 10, 30, 60, 100] {
            var (lost, still) = (0, 0)
            for _ in 0..<30 {
                model.seek(0)
                model.play()
                await nap(0.25)
                model.pause()
                if gap > 0 { await nap(Double(gap) / 1000) }
                model.play()
                await nap(0.25)
                let at = model.playheadUs
                await nap(0.1)
                if !model.isPlaying { lost += 1 } else if model.playheadUs == at { still += 1 }
                model.pause()
                await nap(0.05)
            }
            expect(lost == 0 && still == 0, "play \(gap) ms after a pause: \(lost) of 30 lost, \(still) standing still")
        }
        var on = 0
        for wait in 0..<30 {
            model.play()
            await nap(Double(wait) / 1000)
            model.pause()
            await nap(0.2)
            if (try? await model.answer { try $0.isPlaying() }) != false { on += 1 }
        }
        expect(on == 0, "a pause right after play: \(on) of 30 still playing")
    }

    /// The page of a template of the test project, left alone for more than
    /// two times through.
    private static func loops(_ model: EditorModel) async {
        let saved = try? await model.answer { editor in
            try editor.setAllReplaceable(on: true)
            return try editor.saveTemplate(name: "Bench loops", coverUs: 0, sound: true, flexible: true)
        }
        defer { if let saved { try? deleteTemplate(root: Places.root, template: saved) } }
        guard let template = listTemplates(root: Places.root).first(where: { $0.path == saved }),
              var shown = top?.window.rootViewController
        else { return expect(false, "a template") }
        while let next = shown.presentedViewController { shown = next }
        expect(!StayAwake.wanted, "nothing keeps the screen on before")
        shown.present(
            UIHostingController(rootView: NavigationStack {
                TemplatePage(template: template, onOpen: { _, _ in }, delete: {})
            }), animated: false)
        let player = { find { ["Play", "Pause"].contains($0.accessibilityLabel) } }
        let playing = { player()?.accessibilityLabel == "Pause" }
        for _ in 0..<100 where !playing() { await nap(0.1) }
        let once = Double(model.durationUs) / 1_000_000
        say("one time through is \(once) s")
        await nap(once / 2)
        expect(playing() && StayAwake.wanted, "the first time through keeps the screen on")
        await nap(once * 0.8)
        var (looks, plays, held) = (0, 0, 0)
        for _ in 0..<Int(once * 1.5 / 0.1) {
            looks += 1
            if playing() { plays += 1 }
            if StayAwake.wanted { held += 1 }
            await nap(0.1)
        }
        expect(plays * 10 > looks * 9, "it plays on after that: \(plays) of \(looks) looks")
        expect(held == 0, "and the phone may lock: the screen was kept on in \(held) of \(looks) looks")
        await picture("loops")
        _ = player()?.accessibilityActivate()
        await nap(0.5)
        expect(!playing() && !StayAwake.wanted, "a tap pauses it")
        _ = player()?.accessibilityActivate()
        await nap(0.5)
        expect(playing() && StayAwake.wanted, "played by hand, it keeps the screen on again")
        shown.dismiss(animated: false)
        await nap(1)
        expect(!StayAwake.wanted, "and not once the page is left")
    }

    // MARK: The panels' values

    private static func readings(_ model: EditorModel) async {
        // Asked for over and over, as a panel on screen does.
        let shown = { model.reading("bench shown", or: 0) { _ in 7 } }
        _ = shown()
        await nap(0.3)
        expect(shown() == 7, "a value is read")
        var blank = 0
        for index in 1...900 {
            _ = model.reading("bench \(index)", or: 0) { _ in index }
            await nap(0.01)
            if shown() != 7 { blank += 1 }
        }
        await nap(0.3)
        expect(blank == 0, "the value on screen fell to its default \(blank) of 900 times")
        expect(model.readings.count <= 410, "\(model.readings.count) values are held")
        var wrong = 0
        for index in 1...100 {
            let again = { model.reading("bench \(index)", or: 0) { _ in index } }
            _ = again()
            await nap(0.05)
            if again() != index { wrong += 1 }
        }
        expect(wrong == 0, "shown again, \(wrong) of 100 older values stay at their default")
        for count in [300, 500] { await screenful(model, of: count) }
        await tiles(model)
    }

    /// The same with SwiftUI doing the redraws: 500 tiles on screen at once,
    /// as the places of a large template, each asking for its own value in
    /// its body, while another view asks for new ones.
    private static func tiles(_ model: EditorModel) async {
        guard let window = top?.window, var shown = window.rootViewController else { return expect(false, "a window") }
        while let next = shown.presentedViewController { shown = next }
        let reads = OSAllocatedUnfairLock(initialState: 0)
        let tally = TileTally()
        shown.present(UIHostingController(rootView: BenchTiles(model: model, tally: tally, reads: reads)), animated: false)
        await nap(3)
        expect(tally.blank == 0, "500 tiles show their values, \(tally.blank) do not")
        let settled = reads.withLock { $0 }
        let drawn = tally.bodies
        var fell = 0
        for _ in 1...300 {
            tally.others += 1
            await nap(0.02)
            fell += tally.blank
        }
        await nap(0.5)
        let again = reads.withLock { $0 } - settled
        say("the tiles were drawn \(tally.bodies - drawn) times meanwhile, \(model.readings.count) values are held")
        expect(tally.bodies - drawn >= 500, "the tiles ask again when another value comes")
        expect(fell == 0 && tally.blank == 0, "500 tiles on screen: a tile was at its default in \(fell) of 300 looks")
        expect(again == 0, "500 tiles on screen: Rust was asked again \(again) times")
        expect(model.readings.count <= 500 + 410, "no more than 910 values are held")
        await picture("readings-tiles")
        shown.dismiss(animated: false)
        await nap(0.5)
    }

    /// A panel with `count` values on screen, as a template of that many
    /// places: each redraw asks for all of them, and a redraw follows every
    /// change of the values held. Once all are read none may fall back to its
    /// default, and Rust may not be asked again.
    private static func screenful(_ model: EditorModel, of count: Int) async {
        let reads = OSAllocatedUnfairLock(initialState: 0)
        var blank = 0
        let redraw = {
            for index in 0..<count {
                let value = model.reading("bench \(count) place \(index)", or: -1) { _ in
                    reads.withLock { $0 += 1 }
                    return index
                }
                if value != index { blank += 1 }
            }
        }
        // Until all have come; every pass but the first few is a redraw
        // after an answer.
        var passes = 0
        repeat {
            blank = 0
            redraw()
            passes += 1
            await nap(0.02)
        } while blank > 0 && passes < 2000
        expect(blank == 0, "\(count) values on screen are all read, after \(passes) redraws")
        let settled = reads.withLock { $0 }
        var fell = 0
        for index in 1...300 {
            // Other values come and go meanwhile, as a strip behind the panel.
            _ = model.reading("bench \(count) other \(index)", or: 0) { _ in index }
            await nap(0.01)
            blank = 0
            redraw()
            fell += blank
        }
        await nap(0.3)
        let again = reads.withLock { $0 } - settled
        expect(fell == 0, "with \(count) on screen, a value fell to its default \(fell) times in 300 redraws")
        expect(again == 0, "with \(count) on screen, Rust was asked again \(again) times")
        expect(model.readings.count >= count, "\(model.readings.count) values are held for \(count) on screen")
        expect(model.readings.count <= count + 410, "and no more than \(count + 410)")
    }

    // MARK: The row under the picture

    private static let rowButtons = [
        "Full screen", "Play", "Graphs", "Add keyframe", "Remove keyframe", "Linkage", "Undo", "Redo",
    ]

    /// The frames of the row's buttons and its clock.
    private static func row() -> [(name: String, frame: CGRect)] {
        guard let top else { return [] }
        return elements(top.view).compactMap { element in
            guard let label = element.accessibilityLabel else { return nil }
            let button = rowButtons.contains(label) && element.accessibilityTraits.contains(.button)
            guard button || label.contains(" / ") else { return nil }
            return (button ? label : "the clock", place(element, in: top.window))
        }
    }

    private static func apart(_ parts: [(name: String, frame: CGRect)]) {
        for (index, one) in parts.enumerated() {
            for other in parts[(index + 1)...] {
                let over = one.frame.intersection(other.frame)
                expect(over.isNull || over.width < 0.5 || over.height < 0.5, "\(one.name) and \(other.name) are apart")
            }
        }
    }

    private static func targets(_ model: EditorModel) async {
        let clip = clips(model)[1]
        model.selectedClip = clip.id
        model.seek(clip.startUs)
        await nap(0.5)
        model.toggleKeyframe()
        await nap(0.5)
        model.seek(clip.startUs + clip.durationUs - 100_000)
        await nap(0.5)
        model.toggleKeyframe()
        await nap(0.5)
        model.seek(clip.startUs + clip.durationUs / 2)
        await nap(1)
        for (name, chosen, count) in [("a keyed clip selected", clip.id, 6), ("nothing selected", nil, 5)] {
            model.selectedClip = chosen
            await nap(1)
            let parts = row()
            say(name + ": " + parts.map { "\($0.name) \(text($0.frame))" }.joined(separator: ", "))
            let buttons = parts.filter { $0.name != "the clock" }
            expect(buttons.count == count, "\(name): \(count) buttons")
            for button in buttons {
                expect(button.frame.width > 43.9 && button.frame.height > 43.9, "\(button.name) is 44 by 44")
            }
            apart(parts)
            // The area iOS reports for the grip is where it asks for
            // fingers, which is not where it gets them: the strip under it
            // is drawn later and takes what lies over it, and the row's
            // buttons must keep what is theirs. So the height counted is
            // of the grip as laid out, and the area may not leave it.
            let grip = find { $0.accessibilityLabel == "Timeline height" }
                .flatMap { grip in top.map { place(grip, in: $0.window) } }
            let laid = Built.frames["grip"], strip = Built.frames["strip"]
            expect(grip != nil && laid != nil && strip != nil, "\(name): the grip and the strip are there")
            if let grip, let laid, let strip {
                say("the grip asks for fingers in \(text(grip)), is laid out in \(text(laid)), the strip in \(text(strip))")
                for button in buttons {
                    let lost = button.frame.intersection(grip)
                    expect(lost.isNull || lost.height < 0.5,
                           "all of \(button.name) is its own: the grip takes its lowest \(lost.isNull ? 0 : lost.height) points")
                }
                let under = grip.intersection(strip)
                expect(under.isNull || under.height < 0.5,
                       "the grip asks for none of the strip, which would take it: \(under.isNull ? 0 : under.height) points")
                expect(laid.height >= 20, "the grip itself is \(laid.height) points high")
                expect(abs(laid.maxY - strip.minY) < 0.5, "and the strip begins where it ends")
            }
            let middle = parts.first { $0.name == "Play" }?.frame.midX ?? 0
            expect(abs(middle - (top?.window.bounds.midX ?? 0)) < 0.6, "Play is in the middle: \(middle)")
            await picture("targets-\(count)")
        }
        // Play over the full screen picture: a miss there hides the controls.
        _ = find { $0.accessibilityLabel == "Full screen" }?.accessibilityActivate()
        await nap(1.5)
        let play = find { $0.accessibilityLabel == "Play" && $0.accessibilityTraits.contains(.button) }
            .flatMap { play in top.map { place(play, in: $0.window) } }
        expect(find { $0.accessibilityLabel == "Exit full screen" } != nil, "the picture fills the screen")
        say("Play over the full screen picture \(play.map(text) ?? "is not there")")
        expect((play?.width ?? 0) > 43.9 && (play?.height ?? 0) > 43.9, "Play there is 44 by 44")
        await picture("targets-full")
    }

    private static func text(_ frame: CGRect) -> String {
        "[\(Int(frame.minX)),\(Int(frame.minY)) \(Int(frame.width))x\(Int(frame.height))]"
    }

    private static func largeText(_ model: EditorModel, _ hands: Hands) async {
        say("text size \(UIApplication.shared.preferredContentSizeCategory.rawValue)")
        let parts = row()
        say(parts.map { "\($0.name) \(text($0.frame))" }.joined(separator: ", "))
        expect(parts.contains { $0.name == "the clock" } && parts.contains { $0.name == "Play" }, "the clock and Play show")
        apart(parts)
        await picture("largetext-row")

        model.selectedClip = clips(model)[1].id
        await nap(0.5)
        hands.panel(.basic)
        await nap(1.5)
        dump()
        let heights = hands.heights()
        say("picture \(Int(heights.preview)), strip \(Int(heights.strip))")
        // The rows' text grows up to this size.
        let size = UITraitCollection(preferredContentSizeCategory: min(
            UIApplication.shared.preferredContentSizeCategory, .accessibilityMedium))
        let font = UIFont.preferredFont(forTextStyle: .footnote, compatibleWith: size)
        for words in ["Scale", "Rotate", "Move blur", "100%"] {
            let needed = (words as NSString).size(withAttributes: [.font: font])
            let element = find { $0.accessibilityLabel == words && !$0.accessibilityTraits.contains(.adjustable) }
            let width = element.flatMap { element in top.map { place(element, in: $0.window).width } } ?? 0
            expect(width >= needed.width - 1, "\(words) is \(Int(width)) wide and needs \(Int(needed.width))")
        }
        expect(inside("Done") && inside("Reset", button: true), "Done and Reset are on the screen")
        await picture("largetext-basic")
        await twoSliders(model, hands)
    }

    /// The pages that keep room for two sliders, a title's Format and a
    /// shape's Shadow: the second slider can be brought wholly into sight,
    /// upright and on its side.
    private static func twoSliders(_ model: EditorModel, _ hands: Hands) async {
        hands.panel(nil)
        guard let title = model.lanes.first(where: { !$0.main })?.clips.first?.id
        else { return expect(false, "a title") }
        let before = Set(model.lanes.flatMap(\.clips).map(\.id))
        model.selectedClip = nil
        if let shape = model.shapeList.first { model.addShape(shape.id) }
        await nap(1.5)
        let shape = model.lanes.flatMap(\.clips).map(\.id).first { !before.contains($0) }
        expect(shape != nil, "a shape was added")
        if let shape {
            model.styleShape(shape, .shadow(color: "#000000", distance: 10, angle: 0, opacity: 0.5), live: false)
            await nap(1)
        }
        for side in [false, true] {
            if side { await turn(.landscapeRight) }
            let way = side ? "on its side" : "upright"
            model.selectedClip = title
            await nap(0.5)
            hands.panel(.text(title))
            await nap(1.5)
            for control in views(UISegmentedControl.self, in: top?.view) where control.numberOfSegments == 4 {
                control.selectedSegmentIndex = 1
                control.sendActions(for: .valueChanged)
            }
            await nap(1)
            _ = find { $0.accessibilityLabel == "Format" && $0.accessibilityTraits.contains(.button) }?
                .accessibilityActivate()
            await nap(1)
            for name in ["Letters", "Lines"] {
                expect(await reached(name), "\(way), a title's Format: the \(name) slider is wholly in reach")
            }
            await picture("largetext-format-\(side ? "side" : "upright")")
            hands.panel(nil)
            guard let shape else { continue }
            model.selectedClip = shape
            await nap(0.8)
            hands.panel(.shapeStyle)
            await nap(1.5)
            _ = find { $0.accessibilityLabel == "Shadow" && $0.accessibilityTraits.contains(.button) }?
                .accessibilityActivate()
            await nap(1)
            for name in ["Distance", "Opacity"] {
                expect(await reached(name), "\(way), a shape's Shadow: the \(name) slider is wholly in reach")
            }
            await picture("largetext-shadow-\(side ? "side" : "upright")")
            hands.panel(nil)
            await nap(0.5)
        }
    }

    /// Whether the slider named `label` is, or can be scrolled, wholly inside
    /// the window's safe area and every scrolling view it lies in.
    private static func reached(_ label: String) async -> Bool {
        guard let top else { return false }
        let safe = top.window.bounds.inset(by: top.window.safeAreaInsets)
        let scrolling = scrolls(top.view).filter { $0.contentSize.height > $0.bounds.height + 1 }
        let seen = { () -> Bool in
            guard let slider = find({ $0.accessibilityLabel == label && $0.accessibilityTraits.contains(.adjustable) })
            else {
                say("no slider named \(label)")
                return false
            }
            let frame = place(slider, in: top.window)
            let holders = scrolling.map { $0.convert($0.bounds, to: top.window) }.filter { $0.intersects(frame) }
            say("\(label) \(text(frame)), safe \(text(safe)), scrolling \(holders.map { text($0) })")
            return frame.height > 0 && safe.insetBy(dx: -0.5, dy: -0.5).contains(frame)
                && holders.allSatisfy { $0.insetBy(dx: -0.5, dy: -0.5).contains(frame) }
        }
        if seen() { return true }
        for scroll in scrolling {
            let end = scroll.contentSize.height - scroll.bounds.height + scroll.adjustedContentInset.bottom
            scroll.setContentOffset(CGPoint(x: scroll.contentOffset.x, y: max(end, 0)), animated: false)
        }
        await nap(0.8)
        return seen()
    }

    private static func views<Kind: UIView>(_ kind: Kind.Type, in view: UIView?) -> [Kind] {
        guard let view else { return [] }
        return ((view as? Kind).map { [$0] } ?? []) + view.subviews.flatMap { views(kind, in: $0) }
    }

    // MARK: The speech model

    private static func speech() async {
        let before = speechChoice(root: Places.root)
        defer { try? setSpeechChoice(root: Places.root, choice: before) }
        guard let window = top?.window, var shown = window.rootViewController else { return expect(false, "a window") }
        while let next = shown.presentedViewController { shown = next }
        shown.present(UIHostingController(rootView: SpeechModelSheet()), animated: false)
        await nap(1.5)
        let models = speechModels(root: Places.root)
        expect(models.count > 1, "there are \(models.count) models")
        for model in models {
            _ = find { $0.accessibilityLabel?.contains(model.name) == true }?.accessibilityActivate()
            await nap(1)
            expect(speechChoice(root: Places.root).model == model.id, "a double tap picks \(model.name)")
            for other in models {
                let element = find { $0.accessibilityLabel?.contains(other.name) == true }
                expect(element?.accessibilityTraits.contains(.button) == true, "\(other.name) is a button")
                expect(element?.accessibilityTraits.contains(.selected) == (other.id == model.id),
                       "with \(model.name) picked, \(other.name) says \(other.id == model.id ? "selected" : "nothing")")
            }
        }
        await picture("speech")
    }

    private static func speechRefused() async {
        let before = speechChoice(root: Places.root)
        // Settings are written to a new file that takes the old one's name,
        // so it is their folder that has to refuse, not the file.
        let files = FileManager.default
        let mode = (try? files.attributesOfItem(atPath: Places.root))?[.posixPermissions] ?? 0o755
        try? files.setAttributes([.posixPermissions: 0o555], ofItemAtPath: Places.root)
        defer { try? files.setAttributes([.posixPermissions: mode], ofItemAtPath: Places.root) }
        guard let window = top?.window, var shown = window.rootViewController else { return expect(false, "a window") }
        while let next = shown.presentedViewController { shown = next }
        shown.present(UIHostingController(rootView: SpeechModelSheet()), animated: false)
        await nap(1.5)
        guard let other = speechModels(root: Places.root).first(where: { $0.id != before.model })
        else { return expect(false, "another speech model") }
        _ = find { $0.accessibilityLabel?.contains(other.name) == true }?.accessibilityActivate()
        await nap(1)
        let told = find { $0.accessibilityLabel?.contains("settings were not saved") == true }?.accessibilityLabel
        expect(told != nil, "the sheet says: \(told ?? "nothing")")
        for code in ["Failed(", "message:", "\"", "{"] {
            expect(told?.contains(code) == false, "it holds no \(code)")
        }
        await picture("speechrefused")
    }

    // MARK: The media previewer

    private static func previewer() async {
        let videos = PHAsset.fetchAssets(with: .video, options: nil)
        guard let video = videos.firstObject, let window = top?.window, var shown = window.rootViewController
        else { return expect(false, "a video in the photo library") }
        while let next = shown.presentedViewController { shown = next }
        var kept: ClipPart?
        shown.present(UIHostingController(rootView: MediaPreview(
            items: videos, first: video, tile: { _ in nil }, number: { _ in nil }, used: { _ in false },
            trims: true, part: { _ in nil }, toggle: { _ in },
            setPart: { _, start, end in
                kept = ClipPart(startUs: start, endUs: end)
                return ClipPart(startUs: start, endUs: end)
            },
            moved: { _ in }, close: {})), animated: false)
        await nap(3)
        dump()
        let length = Int64(video.duration * 1_000_000)
        say("the video is \(length) us")
        let handle = { (name: String) in find { $0.accessibilityLabel == "\(name) of the kept part" } }
        for name in ["Start", "End"] {
            expect(handle(name)?.accessibilityTraits.contains(.adjustable) == true, "\(name) is adjustable")
        }
        let first = handle("Start")?.accessibilityValue
        expect(first == "0.0 seconds", "Start says where it is: \(first ?? "nothing")")
        handle("Start")?.accessibilityIncrement()
        await nap(1)
        let start = kept?.startUs ?? 0
        expect(start >= 100_000 && start < length, "a swipe up moves the start later: \(start)")
        let moved = handle("Start")?.accessibilityValue
        expect(moved != nil && moved != first, "and it says so: \(moved ?? "nothing")")
        handle("End")?.accessibilityDecrement()
        await nap(1)
        let end = kept?.endUs ?? length
        expect(end < length && end > start, "a swipe down moves the end earlier: \(end)")
        expect(kept?.startUs == start, "and leaves the start")
        act("0.1 seconds later", on: "Start of the kept part")
        await nap(1)
        expect(abs((kept?.startUs ?? 0) - start - 100_000) < 2, "the start moves by a tenth: \(kept?.startUs ?? 0)")
        await picture("previewer")
        for _ in 0..<40 { handle("Start")?.accessibilityIncrement(); await nap(0.05) }
        await nap(0.5)
        let least = (kept?.endUs ?? 0) - (kept?.startUs ?? 0)
        expect(kept?.endUs == end && abs(least - 100_000) < 2, "the start stops before the end: \(least) us are left")
        for _ in 0..<40 { handle("Start")?.accessibilityDecrement(); await nap(0.05) }
        await nap(0.5)
        expect(kept?.startUs == 0, "and at the video's beginning")
    }

    // MARK: The media browser under the previewer

    private static func browser() async {
        guard PHAsset.fetchAssets(with: .image, options: nil).count > 0, var shown = top?.window.rootViewController
        else { return expect(false, "a photo in the photo library") }
        while let next = shown.presentedViewController { shown = next }
        shown.present(
            UIHostingController(rootView: MediaBrowser(add: { _ in }, close: {}, useSystemPicker: {})), animated: false)
        await nap(3)
        let tiles = {
            all { $0.accessibilityCustomActions?.contains { $0.name == "Preview" } == true }.count
        }
        let files = { find { $0.accessibilityLabel == "Files" } != nil }
        expect(tiles() > 0 && files(), "the grid's \(tiles()) tiles and Files are there")
        guard let first = find({ $0.accessibilityCustomActions?.contains { $0.name == "Preview" } == true })?
            .accessibilityLabel
        else { return }
        act("Preview", on: first)
        await nap(2)
        dump()
        expect(find { $0.accessibilityLabel == "Pick" } != nil, "the previewer is open")
        expect(tiles() == 0, "no tile is behind it: \(tiles())")
        expect(!files(), "nor Files")
        expect(all { $0.accessibilityLabel == "Close" }.count == 1, "the one Close is the previewer's")
        await picture("browser")
        _ = find { $0.accessibilityLabel == "Close" }?.accessibilityActivate()
        await nap(2)
        expect(tiles() > 0 && files(), "closed, the grid is there again: \(tiles()) tiles")
    }

    // MARK: Colors and an animation's length

    private static func swatches(_ hands: Hands) async {
        for (name, panel, square) in [("Background", .background, tile), ("Chroma key", .chromaKey, 36)]
            as [(String, EditorScreen.Panel, CGFloat)] {
            if name == "Chroma key" {
                hands.panel(nil)
                await nap(0.5)
                _ = find { $0.accessibilityLabel?.contains("photo 2") == true }?.accessibilityActivate()
                await nap(0.5)
            }
            hands.panel(panel)
            await nap(1.5)
            let labels = top.map { top in
                elements(top.view).filter {
                    let frame = place($0, in: top.window)
                    return $0.accessibilityTraits.contains(.button) && abs(frame.width - square) < 1
                        && abs(frame.height - square) < 1
                }.map { $0.accessibilityLabel ?? "" }
            } ?? []
            say("\(name): \(labels)")
            expect(labels.count >= 6, "\(name) has \(labels.count) tiles")
            expect(!labels.contains { $0.isEmpty || $0.hasPrefix("#") }, "none is read as a code")
            expect(Set(labels).count == labels.count, "no two have the same name")
            await picture("swatches")
        }
    }

    private static func animationLength(_ model: EditorModel, _ hands: Hands) async {
        model.selectedClip = clips(model)[1].id
        await nap(0.5)
        guard let preset = animationChoices(side: .in, title: false).first else { return expect(false, "an animation") }
        model.setAnimation(side: .in, id: preset.id, durationUs: 500_000)
        await nap(0.5)
        hands.panel(.animations)
        await nap(1.5)
        dump()
        let slider = { find { $0.accessibilityLabel == "Length" && $0.accessibilityTraits.contains(.adjustable) } }
        expect(slider() != nil, "the slider has a name")
        expect(slider()?.accessibilityValue == "0.5 seconds", "it says its seconds: \(slider()?.accessibilityValue ?? "nothing")")
        slider()?.accessibilityIncrement()
        await nap(1.5)
        let now = model.animations?.inUs ?? 0
        expect(now > 500_000, "a swipe up makes it longer: \(now)")
        let said = slider()?.accessibilityValue ?? "nothing"
        expect(said == StripAccess.seconds(now), "and it says so: \(said)")
        slider()?.accessibilityDecrement()
        await nap(1)
        expect(model.animations?.inUs == 500_000, "a swipe down takes it back: \(model.animations?.inUs ?? 0)")
        await picture("length")
    }

    // MARK: A model that comes in during an export

    private static func arrived(_ model: EditorModel) async {
        let clip = clips(model)[0].id
        // Captions and speech get as far as saying that the model is not
        // there, as no bytes came in.
        for exports in [false, true] {
            let when = exports ? "during an export" : "with the project free"
            /// Download, with an export holding the project until the model
            /// is in, and see that the job runs once the project is back.
            func job(_ name: String, _ start: () -> Void, busy: () -> Bool, ran: () -> Bool) async {
                if exports { expect(model.beginExport() != nil, "an export takes the project") }
                model.clearNotice()
                start()
                if exports {
                    await nap(1)
                    expect(!busy() && !ran(), "\(name), its model in \(when): nothing runs or shows as running yet")
                    model.endExport()
                }
                var went = ran()
                for _ in 0..<100 where !went { await nap(0.02); went = ran() }
                expect(went, "\(name), its model in \(when): it runs, says \(model.notice?.text ?? "nothing")")
                for _ in 0..<100 where busy() { await nap(0.1) }
                expect(!busy(), "\(name) ends")
                await nap(0.3)
            }
            await job("captions", {
                model.speechClip = clip
                model.acceptSpeechModel()
            }, busy: { model.speech != nil }, ran: { model.notice != nil })
            var tools = 0
            await job("an AI tool", {
                model.aiAsk = AIAsk(model: .beats, question: "")
                model.aiWaiting = {
                    model.runAI("Bench", clip: clip, needs: []) { _, _ in 0 } done: { _ in tools += 1 }
                }
                model.acceptAIModel()
            }, busy: { model.ai != nil }, ran: { tools == 1 })
            var picks = 0
            await job("picking", {
                model.picks.ask = PicksAsk(feature: .customRemoval, question: "") {
                    model.runAI("Bench", clip: clip, needs: []) { _, _ in 0 } done: { _ in picks += 1 }
                }
                model.acceptPickModels()
            }, busy: { model.ai != nil }, ran: { picks == 1 })
            await job("speech", {
                model.voiceAsk = VoiceAsk(question: "", job: .make(clip))
                model.acceptVoiceModel()
            }, busy: { model.voiceWork != nil }, ran: { model.notice != nil })
        }
        // The panel that asked for a sample closes while the export goes on.
        expect(model.beginExport() != nil, "an export takes the project")
        model.openVoice()
        model.voiceAsk = VoiceAsk(question: "", job: .sample)
        model.acceptVoiceModel()
        await nap(1)
        model.closeVoice()
        model.endExport()
        expect(model.voiceWork == nil, "a sample nobody waits for any more is not made")
    }

    // MARK: A template's words

    private static func words(_ model: EditorModel, _ hands: Hands) async {
        await nap(2)
        _ = find { $0.accessibilityLabel == "Text" }?.accessibilityActivate()
        await nap(1)
        _ = find { $0.accessibilityLabel == "Hello there" }?.accessibilityActivate()
        await nap(1.5)
        await typed(model, " friend", into: "the result's field", all: "Hello there friend")
        await picture("words")
        _ = find { $0.accessibilityLabel == "Done" }?.accessibilityActivate()
        await nap(1)
        expect(await written(model) == "Hello there friend", "closing the field keeps them")
        model.undo()
        await nap(1)
        expect(await written(model) == "Hello there", "one undo takes them back")
        // Export tapped with words still in the field: the sheet makes the
        // movie from the project, so they have to be in it by then.
        _ = find { $0.accessibilityLabel == "Hello there" }?.accessibilityActivate()
        await nap(1.5)
        (fields(top?.view).first(where: \.isFirstResponder) as? UITextInput)?.insertText(" now")
        await nap(0.5)
        await tapExport(model, "the result's field", says: "Hello there now", hands)
        _ = find { $0.accessibilityLabel == "Done" }?.accessibilityActivate()
        await nap(1)
        model.undo()
        await nap(1)
        expect(await written(model) == "Hello there", "and one undo takes those back")

        _ = find { $0.accessibilityLabel == "Edit" }?.accessibilityActivate()
        await nap(1.5)
        model.selectedClip = clips(model).first?.id
        await nap(0.5)
        hands.panel(.template)
        await nap(1.5)
        let field = fields(top?.view).first { ($0 as? UITextField)?.text == "Hello there" }
        field?.becomeFirstResponder()
        await nap(1)
        await typed(model, " again", into: "the timeline's field", all: "Hello there again")
        // Undo, from the row over the panel, takes them back in the field
        // too, and Done then gives the project what the field says.
        model.undo()
        await nap(1)
        expect(await written(model) == "Hello there", "undo takes the panel's words back")
        let shown = (field as? UITextField)?.text ?? "nothing"
        expect(shown == "Hello there", "after the undo the timeline's field says \(shown)")
        field?.becomeFirstResponder()
        await nap(0.5)
        if shown == "Hello there" { (field as? UITextField)?.insertText(" again") }
        await nap(0.5)
        // Done on the keyboard, by whichever road this system takes it.
        var again = await written(model)
        var done: (() -> Void)?
        if let field = field as? UITextField {
            let roads: [(String, () -> Void)] = [
                ("the delegate", { _ = field.delegate?.textFieldShouldReturn?(field) }),
                ("a line end", { field.insertText("\n") }),
                ("the primary action", { field.sendActions(for: .primaryActionTriggered) }),
                ("the end on exit", { field.sendActions(for: .editingDidEndOnExit) }),
            ]
            for (road, press) in roads where again != "Hello there again" {
                press()
                await nap(1)
                again = await written(model)
                say("Done by \(road): the project says \(again ?? "nothing")")
                if again == "Hello there again" { done = press }
            }
        }
        expect(again == "Hello there again", "Done after the undo: the project says \(again ?? "nothing")")
        await picture("panel")
        // After Done the field keeps the typed words until the template is
        // read again, with the road to Rust busy, as when it draws or
        // decodes: never the words from before, which a letter typed then
        // would be added to.
        if let field = field as? UITextField, let done {
            field.becomeFirstResponder()
            await nap(0.5)
            field.insertText(" more")
            await nap(0.3)
            done()
            for _ in 0..<3 { model.ask({ _ in Thread.sleep(forTimeInterval: 0.15) }, then: { _ in }) }
            var seen: [String] = []
            let until = ContinuousClock.now + .seconds(2)
            while ContinuousClock.now < until {
                let says = field.text ?? ""
                if seen.last != says { seen.append(says) }
                await nap(0.002)
            }
            expect(seen == ["Hello there again more"], "after Done the field says only the typed words: \(seen)")
            let kept = await written(model)
            expect(kept == "Hello there again more", "and the project has them: \(kept ?? "nothing")")
            // A letter typed in that moment is added to the typed words.
            field.becomeFirstResponder()
            await nap(0.3)
            field.insertText(" and")
            await nap(0.3)
            done()
            for _ in 0..<3 { model.ask({ _ in Thread.sleep(forTimeInterval: 0.15) }, then: { _ in }) }
            await nap(0.2)
            field.insertText("!")
            await nap(2)
            let shown = field.text ?? ""
            expect(shown == "Hello there again more and!", "a letter typed right after Done joins them: \(shown)")
            await tapExport(model, "the timeline's field", says: "Hello there again more and!", hands)
            model.undo()
            await nap(0.5)
            model.undo()
            await nap(0.5)
            model.undo()
            await nap(1)
            let back = field.text ?? ""
            expect(back == "Hello there again", "three undos later the field says \(back)")
        }
        field?.becomeFirstResponder()
        await nap(0.5)
        (field as? UITextField)?.insertText("!")
        await nap(0.5)
        hands.panel(nil)
        await nap(1)
        expect(await written(model) == "Hello there again!", "closing the panel keeps what was typed")
    }

    /// Tap Export with words typed and not sent; the project has to say
    /// `says` once the sheet is up. Then close the sheet.
    private static func tapExport(_ model: EditorModel, _ name: String, says: String, _ hands: Hands) async {
        let export = find { $0.accessibilityLabel == "Export" && $0.accessibilityTraits.contains(.button) }
        expect(export?.accessibilityActivate() == true, "\(name): Export is tapped")
        await nap(2)
        expect(covered, "\(name): the export sheet is up")
        let kept = await written(model)
        expect(kept == says, "\(name), Export tapped: the project says \(kept ?? "nothing")")
        await picture("words-export")
        hands.export(false)
        await nap(1.5)
    }

    /// Two seconds of silence, as a sound file.
    private static func quiet() throws -> URL {
        let file = URL.temporaryDirectory.appending(path: "bench quiet.wav")
        let format = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 1)
        guard let format, let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 88_200) else { return file }
        buffer.frameLength = 88_200
        try AVAudioFile(forWriting: file, settings: format.settings).write(from: buffer)
        return file
    }

    // MARK: A template's music

    /// The music goes as loud as its slider, and both sliders say so.
    private static func music(_ model: EditorModel, _ hands: Hands) async {
        await nap(2)
        guard let clip = clips(model).first?.id else { return expect(false, "the template is a clip") }
        let slider = { find { $0.accessibilityLabel == "Music volume" }?.accessibilityValue ?? "nothing" }
        _ = find { $0.accessibilityLabel == "Audio" }?.accessibilityActivate()
        await nap(1)
        _ = find { $0.accessibilityLabel == "Volume" }?.accessibilityActivate()
        await nap(1)
        expect(slider() == "100%", "the result screen's slider says \(slider()) at first")
        for volume in [4.0, 10.0] {
            model.setTemplateMusicVolume(clip, volume)
            await nap(1)
            let kept = model.templateResult(clip)?.music?.volume
            expect(kept == volume, "\(volume) is kept as \(kept ?? -1)")
            expect(slider() == "\(Int(volume * 100))%", "the result screen's slider says \(slider())")
        }
        await picture("music-result")
        _ = find { $0.accessibilityLabel == "Close" }?.accessibilityActivate()
        await nap(1)
        _ = find { $0.accessibilityLabel == "Edit" }?.accessibilityActivate()
        await nap(1.5)
        model.selectedClip = clips(model).first?.id
        await nap(0.5)
        hands.panel(.template)
        await nap(1.5)
        expect(slider() == "1000%", "the timeline panel's slider says \(slider())")
        await picture("music-panel")
    }

    /// Type `text` where the keyboard is, leave the app and look at the
    /// project then, and come back.
    private static func typed(_ model: EditorModel, _ text: String, into name: String, all: String) async {
        guard let field = fields(top?.view).first(where: \.isFirstResponder) as? UITextInput else {
            return expect(false, "\(name) has the keyboard")
        }
        field.selectedTextRange = field.textRange(from: field.endOfDocument, to: field.endOfDocument)
        field.insertText(text)
        await nap(1)
        let task = UIApplication.shared.beginBackgroundTask()
        say("leave now")
        while UIApplication.shared.applicationState != .background { await nap(0.05) }
        await nap(1)
        let kept = await written(model)
        expect(kept == all, "\(name), the app left: the project says \(kept ?? "nothing")")
        while UIApplication.shared.applicationState != .active { await nap(0.05) }
        UIApplication.shared.endBackgroundTask(task)
        await nap(1)
        let shown = (fields(top?.view).first(where: \.isFirstResponder) as? UITextInput)
            .flatMap { field in field.textRange(from: field.beginningOfDocument, to: field.endOfDocument).flatMap(field.text) }
        expect(shown == nil || shown == all, "back, the field still says \(shown ?? "nothing")")
    }

    /// The words of the template's text in the files on the disk, as a
    /// launch after the app was removed would read them.
    private static func written(_ model: EditorModel) async -> String? {
        let root = Places.root
        guard let project = listProjects(root: root).first(where: { $0.name == filledName }),
              let copy = try? duplicateProject(root: root, project: project.path)
        else { return nil }
        defer { try? deleteProject(root: root, project: copy) }
        guard let clip = clips(model).first?.id,
              let editor = try? Editor.open(root: root, bundle: Places.bundle, project: copy)
        else { return nil }
        return try? editor.templateResult(clipId: clip)?.texts.first?.words
    }

    private static func fields(_ view: UIView?) -> [UIView] {
        guard let view else { return [] }
        return (view is UITextField || view is UITextView ? [view] : []) + view.subviews.flatMap { fields($0) }
    }

    /// Look through large photos, then have the system ask for memory. The
    /// voice model is one VoiceBench stands in for: only the app letting go
    /// of it clears that.
    private static func memory(_ model: EditorModel) async {
        for index in 1...8 {
            model.importFile(at: photo("large \(index)", hue: CGFloat(index) / 9, size: CGSize(width: 4000, height: 3000)))
        }
        await nap(6)
        for (name, ask) in [
            ("a warning", { NotificationCenter.default.post(
                name: UIApplication.didReceiveMemoryWarningNotification, object: UIApplication.shared) }),
            ("the background", { model.inBackground(true) }),
        ] as [(String, () -> Void)] {
            for clip in clips(model) {
                model.seek(clip.startUs + clip.durationUs / 2)
                await nap(0.6)
            }
            VoiceBench.loaded = true
            await nap(1)
            let held = footprint()
            ask()
            await nap(1.5)
            let kept = footprint()
            say("\(name): \(held) MB held, \(kept) MB after")
            expect(kept + 20 < held, "\(name) gives the open clips back")
            expect(!VoiceBench.loaded, "\(name) lets the voice model go")
            model.inBackground(false)
            await nap(1)
            let shown = try? await model.answer { try $0.frame(timeUs: 500_000) }
            expect(shown?.rgba.contains { $0 != 0 } == true, "the picture is drawn again after \(name)")
        }
    }

    /// The memory the system counts for the app, in MB.
    private static func footprint() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let read = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return read == KERN_SUCCESS ? Int(info.phys_footprint >> 20) : 0
    }

    static func photo(_ name: String, hue: CGFloat, size: CGSize = CGSize(width: 1280, height: 720)) -> URL {
        let file = URL.temporaryDirectory.appending(path: name + ".png")
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        let data = UIGraphicsImageRenderer(size: size, format: format).pngData { context in
            UIColor(hue: hue, saturation: 0.7, brightness: 0.8, alpha: 1).setFill()
            context.fill(CGRect(origin: .zero, size: size))
            (name as NSString).draw(
                at: CGPoint(x: 340, y: 270),
                withAttributes: [.font: UIFont.boldSystemFont(ofSize: 150), .foregroundColor: UIColor.white])
        }
        try? data.write(to: file)
        return file
    }

    // MARK: Replace

    private static func replace(_ model: EditorModel, _ hands: Hands) async {
        let before = clips(model)
        model.selectedClip = before[0].id
        await nap(0.5)
        hands.replace([.file(photo("other", hue: 0.9))])
        // The pick loads in a task of its own, so it is not in yet.
        model.selectedClip = before[1].id
        await nap(2)
        let after = clips(model)
        say("names before \(before.map(\.name)), after \(after.map(\.name))")
        expect(after[0].name != before[0].name, "the clip Replace was tapped on has the new media")
        expect(after[1].name == before[1].name, "the clip selected meanwhile keeps its own")
        expect(model.selectedClip == before[1].id, "the clip selected meanwhile stays selected")
        // With nothing selected by then, the pick still lands.
        model.selectedClip = before[2].id
        await nap(0.5)
        hands.replace([.file(photo("third", hue: 0.1))])
        model.selectedClip = nil
        await nap(2)
        expect(clips(model)[2].name != before[2].name, "a pick lands with nothing selected")
    }

    // MARK: Telling the person

    private static func notice(_ model: EditorModel) async {
        Spoken.last = nil
        // Past the last clip, where there is nothing to split.
        model.seek(model.durationUs)
        model.split()
        await nap(0.5)
        say("shown \(model.notice?.text ?? "nothing"), spoken \(Spoken.last ?? "nothing")")
        expect(model.notice != nil, "a refused split shows why")
        expect(Spoken.last == model.notice?.text, "and says it to VoiceOver")
        await picture("notice")
    }

    private static func twins(_ model: EditorModel) async {
        guard let asset = PHAsset.fetchAssets(with: .video, options: nil).firstObject,
              let resource = try? LibraryFile.resource(of: asset)
        else { return expect(false, "a video in the photo library") }
        let before = files()
        let clipsBefore = model.lanes.flatMap(\.clips).count
        async let first: Void = model.placeLibraryVideo(asset, .main, part: nil)
        async let second: Void = model.placeLibraryVideo(asset, .overlay, part: nil)
        do { try await first } catch { say("the first: \(error)") }
        do { try await second } catch { say("the second: \(error)") }
        await nap(3)
        let brought = files().subtracting(before)
        say("files \(brought.sorted())")
        expect(model.lanes.flatMap(\.clips).count == clipsBefore + 2, "two clips came in")
        expect(brought.count == 2, "each has its own file")

        let taken = FileManager.default.temporaryDirectory.appending(path: "twins.mov")
        try? Data("another item".utf8).write(to: taken)
        var refused = false
        do { try await LibraryFile.write(resource, to: taken) } catch { refused = true }
        expect(refused, "a write to a name in use is refused")
        expect((try? Data(contentsOf: taken)) == Data("another item".utf8), "the file under that name stays")
        try? FileManager.default.removeItem(at: taken)
    }

    private static func again(_ model: EditorModel, _ hands: Hands) async {
        for kind in [PHAssetMediaType.video, .image] {
            let name = kind == .video ? "video" : "photo"
            guard let asset = PHAsset.fetchAssets(with: kind, options: nil).firstObject
            else { return expect(false, "a \(name) in the photo library") }
            let before = files()
            let clipsBefore = clips(model).count
            for _ in 0..<2 {
                hands.add([.library(asset, nil)])
                await nap(0.2)
                while model.isImporting { await nap(0.1) }
                await nap(0.5)
            }
            let brought = files().subtracting(before)
            say("\(name) files \(brought.sorted())")
            expect(clips(model).count == clipsBefore + 2, "two clips of the \(name) came in")
            expect(brought.count == 1, "they play one file")
        }
        await picture("again")
    }

    private static func captions(_ model: EditorModel) async {
        let file = URL.temporaryDirectory.appending(path: "bench.srt")
        defer { try? FileManager.default.removeItem(at: file) }
        let text = "1\r\n00:00:00,000 --> 00:00:02,000\r\nCafé déjà vu\r\n"
        try? text.data(using: .windowsCP1252)?.write(to: file)
        let before = Set(model.lanes.flatMap(\.clips).map(\.id))
        model.importCaptions(at: file)
        await nap(1)
        let new = model.lanes.flatMap(\.clips).filter { !before.contains($0.id) }
        say("said \(model.notice?.text ?? "nothing"), new \(new.map(\.name))")
        expect(new.map(\.name) == ["Café déjà vu"], "the caption came in with its letters")
    }

    private static func sticker(_ model: EditorModel) async {
        let side = 12_000
        let folder = FileManager.default.temporaryDirectory
        let (small, huge) = (folder.appending(path: "bench small.png"), folder.appending(path: "bench huge.png"))
        guard blank(side: 64, to: small), blank(side: side, to: huge) else {
            return expect(false, "the test pictures were written")
        }
        defer {
            try? FileManager.default.removeItem(at: small)
            try? FileManager.default.removeItem(at: huge)
        }
        var mine: [OwnStickerChoice] = []
        model.importOwnStickers([huge]) { mine = $0 }
        await nap(1)
        say("said \(model.notice?.text ?? "nothing")")
        expect(!mine.contains { $0.name.hasPrefix("bench huge") }, "a picture too large is refused")
        for sticker in mine where sticker.name.hasPrefix("bench") { model.removeOwnSticker(sticker.fileName) { _ in } }

        model.importOwnStickers([small]) { mine = $0 }
        await nap(1)
        guard let kept = mine.first(where: { $0.name == "bench small" }) else {
            return expect(false, "a small one is kept")
        }
        let old = URL(filePath: kept.path).deletingLastPathComponent().appending(path: "bench old.png")
        try? FileManager.default.copyItem(at: huge, to: old)
        model.ownStickers { mine = $0 }
        await nap(1)
        for sticker in mine where sticker.name.hasPrefix("bench") {
            let before = CoreMLBench.footprint().peak
            _ = model.ownStickerPoster(sticker)
            await nap(4)
            let grew = (CoreMLBench.footprint().peak - before) / 1_000_000
            say("\(sticker.name): tile \(model.ownStickerPoster(sticker) == nil ? "none" : "drawn"), the peak grew \(grew) MB")
            expect(grew < 50, "its tile takes little memory")
            if sticker.name == "bench small" { expect(model.ownStickerPoster(sticker) != nil, "it has a tile") }
        }
        for sticker in mine where sticker.name.hasPrefix("bench") { model.removeOwnSticker(sticker.fileName) { mine = $0 } }
        await nap(1)
        expect(!mine.contains { $0.name.hasPrefix("bench") }, "both can be deleted")
    }

    private static func missing(_ hands: Hands) async {
        guard let project = listProjects(root: Places.root).first(where: { $0.name == projectName })
        else { return expect(false, "the project is listed") }
        try? FileManager.default.removeItem(
            at: URL(filePath: project.path).appending(path: "Resources/photo 2.png"))
        hands.export(true)
        await nap(2)
        _ = find { $0.accessibilityLabel == "Export" && $0.accessibilityTraits.contains(.button) }?
            .accessibilityActivate()
        await nap(6)
        dump()
        expect(find { $0.accessibilityLabel?.contains("photo 2.png at 0:03") == true } != nil,
               "the sheet names the clip")
        expect(find { $0.accessibilityLabel == "Share" } == nil, "no movie is offered")
        await picture("missing")
    }

    // MARK: Files

    /// The export's movie is about to go to Photos: spoil it for `unsaved`.
    static func beforePhotos(_ file: URL) {
        if check == "unsaved" { try? Data("not a movie".utf8).write(to: file) }
    }

    private static func unsaved(_ hands: Hands, says words: String) async {
        hands.export(true)
        await nap(2)
        _ = find { $0.accessibilityLabel == "Export" && $0.accessibilityTraits.contains(.button) }?
            .accessibilityActivate()
        for _ in 0..<60 where find({ $0.accessibilityLabel == "Done" }) == nil { await nap(1) }
        dump()
        expect(find { $0.accessibilityLabel?.contains(words) == true } != nil, "the sheet says \"\(words)\"")
        expect(find { $0.accessibilityLabel == "Share" } != nil, "the movie can be shared")
        await picture(check ?? "")
    }

    private static func refused(_ model: EditorModel) async {
        // A bookmark's URL needs leave to be read, as one from Files does.
        let plain = URL.temporaryDirectory.appending(path: "bench bad.wav")
        try? Data("not a sound".utf8).write(to: plain)
        defer { try? FileManager.default.removeItem(at: plain) }
        var stale = false
        guard let mark = try? plain.bookmarkData(),
              let bad = try? URL(resolvingBookmarkData: mark, bookmarkDataIsStale: &stale)
        else { return expect(false, "a bookmark of the test file") }
        let clip = clips(model)[0].id
        let tries: [(String, () -> Void)] = [
            ("a sound", { model.importSound(at: bad) }),
            ("a replacement", { model.replace(clip, with: bad) }),
            ("a template's music", { model.setTemplateMusic(clip, with: bad) }),
            ("captions", { model.importCaptions(at: bad) }),
            ("a sticker", { model.importOwnStickers([bad]) { _ in } }),
        ]
        for busy in [false, true] {
            if busy { expect(model.beginExport() != nil, "an export takes the project") }
            for (name, attempt) in tries {
                (FileAccess.given, FileAccess.ended) = (0, 0)
                attempt()
                await nap(1)
                say("\(name): given \(FileAccess.given), ended \(FileAccess.ended), said \(model.notice?.text ?? "nothing")")
                expect(FileAccess.given == 1 && FileAccess.ended == 1,
                       "leave to read \(name) ends once it is refused" + (busy ? " during an export" : ""))
            }
            if busy { model.endExport() }
        }
    }

    /// Every file in the temporary folder, by its path there.
    private static func temporary() -> Set<String> {
        let folder = FileManager.default.temporaryDirectory.path(percentEncoded: false)
        return Set(FileManager.default.enumerator(atPath: folder)?.compactMap { $0 as? String } ?? [])
    }

    private static func leave() {
        let old = FileManager.default.temporaryDirectory
        // As an import and an export leave them now, and as earlier versions did.
        let folders = [try? scratchFolder(), old.appending(path: UUID().uuidString), old.appending(path: "Exports")]
        for folder in folders.compactMap(\.self) {
            try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try? Data(count: 1_000_000).write(to: folder.appending(path: "left behind.mov"))
        }
        expect(temporary().count { $0.hasSuffix("left behind.mov") } == 3, "three files are left behind")
    }

    private static func swept() async {
        let left = temporary().filter { $0.hasSuffix("left behind.mov") }
        say("left \(left.sorted())")
        expect(left.isEmpty, "nothing an earlier run left is there")
        let file = try? scratchFolder().appending(path: "this run.mov")
        if let file { try? Data("a copy".utf8).write(to: file) }
        await nap(1)
        expect(file.map { FileManager.default.fileExists(atPath: $0.path(percentEncoded: false)) } == true,
               "a copy made in this run stays")
        if let file { try? FileManager.default.removeItem(at: file.deletingLastPathComponent()) }
    }

    private static func halfRead() async {
        let photos = PHAsset.fetchAssets(with: .image, options: nil)
        var (read, failed) = (0, 0)
        for index in 0..<photos.count {
            let before = temporary()
            do {
                let file = try await LibraryFile.load(photos[index])
                try? FileManager.default.removeItem(at: file.deletingLastPathComponent())
                read += 1
            } catch {
                failed += 1
                let left = temporary().subtracting(before).filter { !$0.hasSuffix(".png") }
                say("\(error.localizedDescription), left \(left.sorted())")
                expect(left.isEmpty, "a photo that failed to load leaves nothing")
            }
        }
        say("read \(read), failed \(failed)")
        expect(failed > 0, "some photo failed to load")
    }

    /// Write a black 1-bit PNG `side` pixels square to `file`.
    private static func blank(side: Int, to file: URL) -> Bool {
        let row = (side + 7) / 8
        guard let data = CGDataProvider(data: Data(count: row * side) as CFData),
              let image = CGImage(
                width: side, height: side, bitsPerComponent: 1, bitsPerPixel: 1, bytesPerRow: row,
                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                provider: data, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let sink = CGImageDestinationCreateWithURL(file as CFURL, "public.png" as CFString, 1, nil)
        else { return false }
        CGImageDestinationAddImage(sink, image, nil)
        return CGImageDestinationFinalize(sink)
    }

    /// The names in the test project's `Resources`.
    private static func files() -> Set<String> {
        guard let project = listProjects(root: Places.root).first(where: { $0.name == projectName })
        else { return [] }
        let folder = URL(filePath: project.path).appending(path: "Resources")
        return Set((try? FileManager.default.contentsOfDirectory(atPath: folder.path(percentEncoded: false))) ?? [])
    }

    private static func cover(_ model: EditorModel) async {
        _ = find { $0.accessibilityLabel == "Cover" }?.accessibilityActivate()
        await nap(1.5)
        let save = find { $0.accessibilityLabel == "Save this frame" }
        expect(covered && save != nil, "the Cover sheet is open")
        let shows = { (text: String?) in text != nil && find { $0.accessibilityLabel == text } != nil }

        Spoken.last = nil
        model.clearNotice()
        _ = save?.accessibilityActivate()
        expect(Spoken.last == nil, "nothing is said before it is saved: \(Spoken.last ?? "nothing")")
        await nap(0.5)
        expect(model.cover() != nil && Spoken.last == "Cover saved", "then VoiceOver hears it is")
        expect(shows("Cover saved"), "and the sheet shows it")
        await picture("cover-saved")
        expect(!shows("Cover saved"), "for a moment")

        // A file that is no picture is refused.
        let bad = URL.temporaryDirectory.appending(path: "no picture.jpg")
        try? Data("no picture".utf8).write(to: bad)
        Spoken.last = nil
        model.setCoverImage(bad)
        expect(Spoken.last == nil, "nothing is said before a picture is refused: \(Spoken.last ?? "nothing")")
        await nap(1)
        expect(Spoken.last != nil && Spoken.last != "Cover saved", "then why: \(Spoken.last ?? "nothing")")
        expect(shows(Spoken.last), "and the sheet shows it")
        try? FileManager.default.removeItem(at: bad)
        await nap(3)

        // One that does not load, as from iCloud with no network.
        Spoken.last = nil
        model.bring(.file(URL.temporaryDirectory.appending(path: "gone.jpg"))) { model.setCoverImage($0) }
        await nap(0.5)
        expect(Spoken.last != nil && Spoken.last != "Cover saved", "one that does not load says why: \(Spoken.last ?? "nothing")")
        expect(shows(Spoken.last), "and the sheet shows it")
        await picture("cover-refused")

        let pages = views(UISegmentedControl.self, in: top?.view).first
        pages?.selectedSegmentIndex = 1
        pages?.sendActions(for: .valueChanged)
        await nap(0.5)
        let waits = { views(UIActivityIndicatorView.self, in: top?.view).contains { $0.isAnimating } }
        expect(!waits(), "the Picture page waits for nothing")
        model.beginImport()
        await nap(1)
        expect(waits(), "it shows that a picture is coming in")
        await picture("cover-wait")
        model.endImport()
        await nap(0.5)
        expect(!waits(), "until it is in")
        model.bring(.file(photo("cover", hue: 0.3))) { model.setCoverImage($0) }
        await nap(1.5)
        if case .picture = model.cover() {} else { expect(false, "the picture is the cover") }
        expect(shows("Cover saved"), "and the sheet shows that it is saved")
        await picture("cover-picture")
    }

    private static func importing(_ model: EditorModel, _ hands: Hands) async {
        expect(enabled("Export") == true, "Export can be tapped")
        // A slow pick, as one that downloads from iCloud first.
        model.beginImport()
        await nap(0.5)
        expect(enabled("Export") == false, "Export waits while clips come in")
        await picture("importing")
        // Replace is not held back meanwhile, and a file here is in at once.
        let before = clips(model)
        model.selectedClip = before[1].id
        await nap(0.5)
        hands.replace([.file(photo("quick", hue: 0.9))])
        await nap(2)
        expect(clips(model)[1].name != before[1].name, "a quick Replace lands while the slow pick is out")
        expect(model.isImporting, "the slow pick is still coming in after it")
        expect(enabled("Export") == false, "Export still waits for the slow pick")
        model.clearNotice()
        let taken = model.beginExport()
        if taken != nil { model.endExport() }
        expect(taken == nil, "no export takes the project meanwhile: \(model.notice?.text ?? "nothing said")")
        model.endImport()
        await nap(0.5)
        expect(enabled("Export") == true, "Export can be tapped once they are in")
        // A pick for a template's place or the cover is written to a file
        // first too, and is an import for as long.
        var cover: URL?
        var held = false
        model.bring(.file(photo("cover", hue: 0.3))) {
            cover = $0
            held = model.isImporting
        }
        expect(model.isImporting, "a pick for a place or the cover is coming in")
        await nap(0.02)
        expect(cover != nil || enabled("Export") == false, "Export waits for it")
        await nap(2)
        expect(cover != nil && held, "and it still is when its file is handed over")
        expect(!model.isImporting && enabled("Export") == true, "Export can be tapped once it is in")
        let left = cover.map { FileManager.default.fileExists(atPath: $0.path(percentEncoded: false)) }
        expect(left == false, "and its copy is gone")

        model.clearNotice()
        expect(model.beginExport() != nil, "an export takes the project")
        model.importFile(at: photo("late", hue: 0.5))
        await nap(0.5)
        expect(model.notice != nil, "a clip that comes in now says it is left out: \(model.notice?.text ?? "nothing")")
        model.endExport()
        await nap(1)
        expect(clips(model).count == 3, "and the project is as it was")
    }

    private static func broken(_ model: EditorModel) async {
        await nap(4)
        dump()
        expect(!model.takesEdits, "the project did not open")
        expect(find { $0.accessibilityLabel == "This project did not open" } != nil, "the screen still says so")
        expect(enabled("Back to Home") == true, "and offers the way back")
        expect(find { $0.accessibilityLabel == "Add media" } == nil, "there is no timeline to add to")
        await picture("broken")
    }

    /// Whether the button with this label can be tapped; nil without one.
    private static func enabled(_ label: String) -> Bool? {
        find { $0.accessibilityLabel == label && $0.accessibilityTraits.contains(.button) }
            .map { !$0.accessibilityTraits.contains(.notEnabled) }
    }

    // MARK: On its side

    private static var scene: UIWindowScene? {
        UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first
    }

    /// The window and the view on top in it: a sheet, or the editor's cover.
    private static var top: (window: UIWindow, view: UIView)? {
        guard let window = scene?.windows.first(where: \.isKeyWindow) ?? scene?.windows.first,
              var shown = window.rootViewController
        else { return nil }
        while let next = shown.presentedViewController { shown = next }
        return (window, shown.view)
    }

    /// Whether a sheet or a cover is over the first screen.
    static var covered: Bool {
        guard let over = top?.window.rootViewController?.presentedViewController else { return false }
        return !(over is UIAlertController) && !over.isBeingDismissed
    }

    /// Close whatever is over the first screen.
    static func dismissAll() async {
        top?.window.rootViewController?.dismiss(animated: false)
        await nap(1)
    }

    private static func turn(_ way: UIInterfaceOrientationMask) async {
        scene?.requestGeometryUpdate(.iOS(interfaceOrientations: way)) { say("did not turn: \($0)") }
        await nap(3)
    }

    /// Time for a picture from outside.
    private static func picture(_ name: String) async {
        await nap(1)
        say("shot \(name)")
        await nap(3)
    }

    private static func export(_ hands: Hands) async {
        await turn(.landscapeRight)
        hands.export(true)
        await nap(2)
        await picture("export")
        expect(inside("Close"), "Close shows")
        for scroll in scrolls(top?.view) {
            let end = scroll.contentSize.height + scroll.adjustedContentInset.bottom - scroll.bounds.height
            if end > scroll.contentOffset.y { scroll.setContentOffset(CGPoint(x: 0, y: end), animated: false) }
        }
        await picture("export-end")
        expect(inside("Close"), "Close stays")
        expect(inside("Export", button: true), "Export can be reached")
        expect(inside("Save as template"), "Save as template can be reached")
        hands.export(false)
        await turn(.portrait)
        hands.export(true)
        await nap(2)
        await picture("export-upright")
    }

    private static func panels(_ model: EditorModel, _ hands: Hands) async {
        let clip = clips(model)[1].id
        let ofClip: [(String, EditorScreen.Panel)] = [
            ("speed", .speed), ("volume", .volume), ("basic", .basic), ("filters", .filters),
            ("mask", .mask), ("adjust", .adjust), ("animations", .animations), ("crop", .crop),
            ("opacity", .opacity), ("layers", .layers), ("chromaKey", .chromaKey),
            ("effects", .clipEffects),
        ]
        let ofProject: [(String, EditorScreen.Panel)] = [
            ("ratio", .ratio), ("background", .background), ("stickers", .stickers),
            ("video effects", .effects), ("text", .text(nil)),
        ]
        for side in [false, true] {
            if side { await turn(.landscapeRight) }
            let bare = hands.heights()
            say("\(side ? "on its side" : "upright"), no panel: picture \(Int(bare.preview)), strip \(Int(bare.strip))")
            if side { await picture("panel-none") }
            for (name, panel) in ofClip + ofProject {
                model.selectedClip = ofClip.contains { $0.0 == name } ? clip : nil
                await nap(0.4)
                hands.panel(panel)
                await nap(1)
                let now = hands.heights()
                let text = "\(name): picture \(Int(now.preview)), strip \(Int(now.strip))"
                if side {
                    // The keyboard is up for new text, and leaves room for one.
                    let fits = name == "text" ? now.preview >= 50 : now.preview >= 110 && now.strip >= 92
                    expect(fits && inside("Done"), text + ", Done shows")
                    if ["speed", "basic", "filters", "mask", "stickers", "text"].contains(name) {
                        await picture("panel-\(name)")
                    }
                } else {
                    say(text)
                }
            }
            hands.panel(nil)
            model.selectedClip = nil
            await nap(0.5)
        }
    }

    private static func enlarged(_ model: EditorModel, _ hands: Hands) async {
        let usual = hands.heights()
        // The grip's own action, which goes the way a drag does.
        for _ in 0..<12 {
            find { $0.accessibilityLabel == "Timeline height" }?.accessibilityDecrement()
            await nap(0.1)
        }
        await nap(0.5)
        let large = hands.heights()
        say("usual \(Int(usual.preview)) and \(Int(usual.strip)), enlarged \(Int(large.preview)) and \(Int(large.strip))")
        expect(large.preview > usual.preview + 100 && large.strip > 119, "the picture is larger and the strip at its least")
        await picture("enlarged-none")
        let clip = clips(model)[1].id
        let open: [(String, EditorScreen.Panel, String?)] = [
            ("basic", .basic, clip), ("chroma key", .chromaKey, clip), ("effects", .effects, nil),
            ("stickers", .stickers, nil), ("text", .text(nil), nil),
        ]
        for (name, panel, chosen) in open {
            model.selectedClip = chosen
            await nap(0.4)
            hands.panel(panel)
            await nap(1.5)
            let now = hands.heights()
            // Over the keyboard the two share what is left.
            let least: CGFloat = name == "text" ? 60 : 119
            expect(now.strip >= least && now.preview >= least,
                   "\(name): picture \(Int(now.preview)), strip \(Int(now.strip))")
            expect(inside("Done"), "\(name): Done shows")
            await picture("enlarged-\(name)")
            hands.panel(nil)
            model.selectedClip = nil
            await nap(1)
            let after = hands.heights()
            expect(abs(after.preview - large.preview) < 1, "\(name) closed: the picture is \(Int(after.preview)) again")
        }
    }

    // MARK: What VoiceOver is given

    private static func access(_ model: EditorModel) async {
        dump()
        let first = clips(model)
        for clip in first {
            let element = find { $0.accessibilityLabel?.contains(clip.name) == true }
            expect(element != nil, "\(clip.name) is there")
            if let element { expect(element.accessibilityTraits.contains(.button), "\(clip.name) is a button") }
        }
        _ = find { $0.accessibilityLabel?.contains(first[1].name) == true }?.accessibilityActivate()
        await nap(1)
        expect(model.selectedClip == first[1].id, "a double tap selects the clip")
        dump()
        let chosen = find { $0.accessibilityLabel?.contains(first[1].name) == true }
        expect(chosen?.accessibilityTraits.contains(.selected) == true, "the selected clip says so")
        await picture("access")

        let long = first[1].durationUs
        for (edge, name) in [("Trim end", "end"), ("Trim start", "start")] {
            let before = clips(model)[1].durationUs
            let grip = find { $0.accessibilityLabel == edge }
            expect(grip?.accessibilityTraits.contains(.adjustable) == true, "\(edge) is adjustable")
            grip?.accessibilityDecrement()
            await nap(1)
            let after = clips(model)[1].durationUs
            expect(after == before - 100_000, "a swipe down on the \(name) takes 0.1 s off: \(before) to \(after)")
        }
        model.undo()
        model.undo()
        await nap(1)
        expect(clips(model)[1].durationUs == long, "two undos put both back")

        act("Move later", on: first[1].name)
        await nap(1)
        expect(clips(model).map(\.id) == [first[0].id, first[2].id, first[1].id], "Move later moves the clip")
        act("Move earlier", on: first[1].name)
        await nap(1)
        expect(clips(model).map(\.id) == first.map(\.id), "Move earlier moves it back")

        model.seek(1_500_000)
        await nap(0.5)
        let playhead = find { $0.accessibilityLabel == "Playhead" }
        expect(playhead?.accessibilityTraits.contains(.adjustable) == true, "the playhead is adjustable")
        playhead?.accessibilityIncrement()
        await nap(0.5)
        expect(model.playheadUs == 2_500_000, "a swipe up moves it 1 s: \(model.playheadUs)")

        act("Move to playhead", on: "Hello there")
        await nap(1)
        let title = model.lanes.first { $0.kind == .text }?.clips.first
        expect(title?.startUs == 2_500_000, "Move to playhead moves the title: \(title?.startUs ?? -1)")
    }

    private static func slip(_ model: EditorModel, _ hands: Hands) async {
        // Half of a sound of two seconds.
        guard let sound = try? quiet() else { return expect(false, "a sound") }
        model.importFile(at: sound)
        await nap(1.5)
        let clip = { model.lanes.first { $0.kind == .audio }?.clips.first }
        guard let id = clip()?.id, let start = clip()?.startUs else { return expect(false, "a sound clip") }
        model.trim(id, startEdge: false, timeUs: start + 1_000_000, snapUs: 0)
        await nap(1)
        model.selectedClip = id
        await nap(0.5)
        hands.panel(.slip)
        await nap(1)
        dump()
        let footage = { find { $0.accessibilityLabel == "Footage" } }
        expect(footage()?.accessibilityTraits.contains(.adjustable) == true, "the footage is adjustable")
        func swipe(up: Bool, _ says: String, _ what: String) async {
            if up { footage()?.accessibilityIncrement() } else { footage()?.accessibilityDecrement() }
            await nap(0.7)
            let now = footage()?.accessibilityValue ?? "nothing"
            expect(now == says, "\(what): \(now)")
        }
        let place = (clip()?.startUs, clip()?.durationUs)
        await swipe(up: false, "0:00.0 – 0:01.0 of 0:02.0", "a swipe down at the beginning stays there")
        await swipe(up: true, "0:00.1 – 0:01.1 of 0:02.0", "a swipe up plays later footage")
        await swipe(up: true, "0:00.2 – 0:01.2 of 0:02.0", "and again")
        await swipe(up: false, "0:00.1 – 0:01.1 of 0:02.0", "a swipe down plays earlier")
        expect(clip().map { ($0.startUs, $0.durationUs) == (place.0, place.1) } == true, "the clip keeps its place and length")
        await picture("slip")
        model.setSpeed(id, 2)
        await nap(1)
        expect(clip()?.durationUs == 500_000, "twice as fast it is half as long")
        await swipe(up: true, "0:00.2 – 0:01.2 of 0:02.0", "a swipe is still 0.1 s of footage")
        model.toggleReverse()
        await nap(1)
        await swipe(up: true, "0:00.3 – 0:01.3 of 0:02.0", "backward, a swipe up still goes later")
        await swipe(up: false, "0:00.2 – 0:01.2 of 0:02.0", "and down earlier")
    }

    /// Take the custom action `name` of the element whose label has `label`.
    private static func act(_ name: String, on label: String) {
        let element = find { $0.accessibilityLabel?.contains(label) == true && $0.accessibilityCustomActions?.isEmpty == false }
        let action = element?.accessibilityCustomActions?.first { $0.name == name }
        expect(action != nil, "\(label) has the action \(name)")
        guard let action else { return }
        if let handler = action.actionHandler {
            _ = handler(action)
        } else if let target = action.target as? NSObject {
            _ = target.perform(action.selector, with: action)
        }
    }

    private static func dump() {
        guard let top else { return say("no window") }
        say("the tree, \(Int(top.window.bounds.width)) by \(Int(top.window.bounds.height)):")
        for element in elements(top.view) {
            let frame = place(element, in: top.window)
            let actions = (element.accessibilityCustomActions ?? []).map(\.name).joined(separator: ", ")
            var traits: [String] = []
            if element.accessibilityTraits.contains(.button) { traits.append("button") }
            if element.accessibilityTraits.contains(.selected) { traits.append("selected") }
            if element.accessibilityTraits.contains(.adjustable) { traits.append("adjustable") }
            say("  [\(Int(frame.minX)),\(Int(frame.minY)) \(Int(frame.width))x\(Int(frame.height))] "
                + "\(element.accessibilityLabel ?? "-") = \(element.accessibilityValue ?? "-") \(traits) \(actions)")
        }
    }

    private static func all(_ matches: (NSObject) -> Bool) -> [NSObject] {
        top.map { elements($0.view).filter(matches) } ?? []
    }

    static func find(_ matches: (NSObject) -> Bool) -> NSObject? {
        top.flatMap { elements($0.view).first(where: matches) }
    }

    /// Whether the element with this label is wholly inside the window's
    /// safe width and height.
    private static func inside(_ label: String, button: Bool = false) -> Bool {
        guard let top else { return false }
        return elements(top.view).contains { element in
            guard element.accessibilityLabel == label,
                  !button || element.accessibilityTraits.contains(.button)
            else { return false }
            let frame = place(element, in: top.window)
            return top.window.bounds.contains(frame) && frame.height > 0
        }
    }

    private static func place(_ element: NSObject, in window: UIWindow) -> CGRect {
        window.convert(element.accessibilityFrame, from: window.screen.coordinateSpace)
    }

    private static func scrolls(_ view: UIView?) -> [UIScrollView] {
        guard let view else { return [] }
        return ((view as? UIScrollView).map { [$0] } ?? []) + view.subviews.flatMap { scrolls($0) }
    }

    /// The accessibility elements under `object`, in the order given.
    private static func elements(_ object: NSObject, depth: Int = 0) -> [NSObject] {
        guard depth < 60 else { return [] }
        if let view = object as? UIView, view.isHidden || view.alpha < 0.01 || view.accessibilityElementsHidden {
            return []
        }
        if object.isAccessibilityElement { return [object] }
        if let inner = object.accessibilityElements, !inner.isEmpty {
            return inner.compactMap { $0 as? NSObject }.flatMap { elements($0, depth: depth + 1) }
        }
        let count = object.accessibilityElementCount()
        if count != NSNotFound, count > 0 {
            return (0..<count).compactMap { object.accessibilityElement(at: $0) as? NSObject }
                .flatMap { elements($0, depth: depth + 1) }
        }
        return (object as? UIView)?.subviews.flatMap { elements($0, depth: depth + 1) } ?? []
    }
}
#endif
