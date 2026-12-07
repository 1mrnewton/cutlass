#if DEBUG
import AVFoundation
import Foundation
import SwiftUI

/// Move blur, slip and frameless compounds tried on the phone without a
/// hand on it, for Debug builds.
///
/// Launched with `-cutlassGapsA <steps>`, the app makes the project
/// "Gaps test A" afresh from `Documents/gaps-blue.png`,
/// `Documents/gaps-red.png` and `Documents/gaps-clip.mp4`, and for each
/// step named (joined by commas) runs the feature through the calls its
/// page makes, then reads back what landed:
///
/// - `blur`: a red picture keyed to travel 400 canvas pixels a second over
///   blue; the edge's soft pixels in the preview and in an export, with
///   Move blur at 0 and at 2 frames.
/// - `slip`: the video trimmed to 1 s to 3 s with its sound taken off; a
///   look at a slip, the slip, the sound following, undo, and a photo's
///   refusal.
/// - `frameless`: a compound clip whose red picture is moved half past its
///   frame and the compound halved; the colour past its frame with
///   Frameless off and on.
///
/// Every line it prints starts with `GAPSA`. It does not quit: the app is
/// left open on the project.
@MainActor
enum GapsBench {
    static let steps: [String]? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassGapsA"), at + 1 < arguments.count else {
            return nil
        }
        return arguments[at + 1].split(separator: ",").map(String.init)
    }()

    static let projectName = "Gaps test A"

    /// The test project, made afresh each launch.
    static func summary() -> ProjectSummary? {
        guard steps != nil else { return nil }
        let root = Places.root
        for found in listProjects(root: root) where found.name == projectName {
            try? deleteProject(root: root, project: found.path)
        }
        guard let path = try? createProject(root: root) else { return nil }
        try? renameProject(root: root, project: path, name: projectName)
        return listProjects(root: root).first { $0.name == projectName }
    }

    static func say(_ text: String) {
        print("GAPSA " + text)
    }

    static func run(_ model: EditorModel) async {
        guard let steps else { return }
        while model.isOpening {
            try? await Task.sleep(for: .milliseconds(50))
        }
        guard let editor = model.editor else { return say("no editor") }
        let documents = URL.documentsDirectory
        let file = { (name: String) in documents.appending(path: name).path(percentEncoded: false) }
        let exportPath = documents.appending(path: "gaps-blur.mp4").path(percentEncoded: false)
        let lines = await Task.detached {
            var lines: [String] = []
            let report = { (line: String) in lines.append(line) }
            do {
                if steps.contains("blur") {
                    try blur(editor, file, exportPath, report)
                }
                if steps.contains("slip") { try slip(editor, file, report) }
                if steps.contains("frameless") { try frameless(editor, file, report) }
                try editor.save()
            } catch {
                report("FAILED \(error)")
            }
            return lines
        }.value
        for line in lines { say(line) }
        if steps.contains("blur") {
            say("export blur 2: \(await exportedSoftPixels(exportPath, at: 1.0))")
            let sharp = exportPath.replacingOccurrences(of: "blur.mp4", with: "sharp.mp4")
            say("export blur 0: \(await exportedSoftPixels(sharp, at: 1.0))")
        }
        model.reload()
        say("DONE")
    }

    // MARK: Move blur

    /// Pixels along the middle row that are neither the red picture nor the
    /// blue under it: the width of the smear at its two edges.
    nonisolated static func softPixels(_ rgba: Data, width: Int, height: Int) -> Int {
        let row = height / 2
        var soft = 0
        rgba.withUnsafeBytes { bytes in
            for x in 0..<width {
                let red = Int(bytes[(row * width + x) * 4])
                if red > 40 && red < 215 { soft += 1 }
            }
        }
        return soft
    }

    nonisolated static func blur(
        _ editor: Editor, _ file: (String) -> String, _ exportPath: String,
        _ report: (String) -> Void
    ) throws {
        _ = try editor.append(materialId: try editor.import(path: file("gaps-blue.png")))
        let red = try editor.addOverlay(materialId: try editor.import(path: file("gaps-red.png")), atUs: 0)
        try editor.setPlace(clipId: red, atUs: 0, change: .scale(scale: 0.5))
        try editor.toggleKeyframe(clipId: red, atUs: 500_000)
        try editor.setPlace(clipId: red, atUs: 500_000, change: .position(x: -200, y: 0))
        try editor.toggleKeyframe(clipId: red, atUs: 1_500_000)
        try editor.setPlace(clipId: red, atUs: 1_500_000, change: .position(x: 200, y: 0))
        let at = { (time: Int64) in try editor.place(clipId: red, atUs: time).map { Int($0.x) } }
        report("red keyed: x \(String(describing: try at(500_000))) at 0.5 s, \(String(describing: try at(1_000_000))) at 1 s, \(String(describing: try at(1_500_000))) at 1.5 s")
        for frames in [0.0, 2.0, 4.0] {
            try editor.setMoveBlur(clipId: red, frames: frames)
            let read = try editor.moveBlur(clipId: red)
            let clock = ContinuousClock.now
            let frame = try editor.frame(timeUs: 1_000_000)
            let took = ContinuousClock.now - clock
            let soft = softPixels(frame.rgba, width: Int(frame.width), height: Int(frame.height))
            report("preview blur \(frames) (read \(String(describing: read))): \(soft) soft pixels of \(frame.width)x\(frame.height), frame in \(took)")
        }
        // Still: no travel, no smear, whatever the setting.
        let still = try editor.frame(timeUs: 2_500_000)
        report("preview blur 4 standing still at 2.5 s: \(softPixels(still.rgba, width: Int(still.width), height: Int(still.height))) soft pixels")
        do {
            try editor.setMoveBlur(clipId: red, frames: 4.5)
            report("blur 4.5 was taken: WRONG")
        } catch {
            report("blur 4.5 refused: \(error)")
        }
        try editor.setMoveBlur(clipId: red, frames: 2)
        try? FileManager.default.removeItem(atPath: exportPath)
        let clock = ContinuousClock.now
        let done = try editor.export(path: exportPath, shortSide: 720, progress: ExportListener { _ in })
        report("exported \(done.width)x\(done.height), \(done.frames) frames in \(ContinuousClock.now - clock)")
        try editor.undo()
        report("undo: blur \(String(describing: try editor.moveBlur(clipId: red)))")
        try editor.setMoveBlur(clipId: red, frames: 0)
        let sharp = try editor.frame(timeUs: 1_000_000)
        report("preview blur 0 again: \(softPixels(sharp.rgba, width: Int(sharp.width), height: Int(sharp.height))) soft pixels")
        let sharpPath = exportPath.replacingOccurrences(of: "blur.mp4", with: "sharp.mp4")
        try? FileManager.default.removeItem(atPath: sharpPath)
        _ = try editor.export(path: sharpPath, shortSide: 720, progress: ExportListener { _ in })
        try editor.setMoveBlur(clipId: red, frames: 2)
    }

    /// The export's soft pixels at `seconds`, read back by the system.
    static func exportedSoftPixels(_ path: String, at seconds: Double) async -> String {
        let asset = AVURLAsset(url: URL(fileURLWithPath: path))
        let reader = AVAssetImageGenerator(asset: asset)
        reader.requestedTimeToleranceBefore = .zero
        reader.requestedTimeToleranceAfter = .zero
        guard let (image, _) = try? await reader.image(at: CMTime(seconds: seconds, preferredTimescale: 600))
        else { return "no frame" }
        let width = image.width
        let height = image.height
        var bytes = Data(count: width * height * 4)
        bytes.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(
                data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
        return "\(softPixels(bytes, width: width, height: height)) soft pixels of \(width)x\(height)"
    }

    // MARK: Slip

    nonisolated static func slip(
        _ editor: Editor, _ file: (String) -> String, _ report: (String) -> Void
    ) throws {
        let start = try editor.snapshot().durationUs
        let clip = try editor.append(materialId: try editor.import(path: file("gaps-clip.mp4")))
        // Trim it to 1 s to 3 s of the file.
        _ = try editor.trim(clipId: clip, startEdge: true, timeUs: start + 1_000_000, snapUs: 0, playheadUs: 0)
        let lanes = try editor.snapshot().lanes
        guard let placed = lanes.flatMap(\.clips).first(where: { $0.id == clip }) else {
            return report("slip: the clip is gone")
        }
        _ = try editor.trim(
            clipId: clip, startEdge: false, timeUs: placed.startUs + 2_000_000, snapUs: 0, playheadUs: 0)
        try editor.extractAudio(clipId: clip)
        let sound = try editor.snapshot().lanes.filter { $0.kind == .audio }.flatMap(\.clips).last?.id
        let look = { (id: String, moved: Int64) in
            try editor.slipLook(clipId: id, movedUs: moved, fromUs: 0, toUs: 20_000_000, pixelSize: 0.0001, height: 52)
        }
        let before = try editor.snapshot().lanes.flatMap(\.clips).first { $0.id == clip }
        let first = try look(clip, 0)
        report("slip: clip \(first.startUs) for \(first.lengthUs) of \(first.mediaUs), at \(before?.startUs ?? -1) for \(before?.durationUs ?? -1); sound \(sound.map { (try? look($0, 0).startUs).map(String.init) ?? "?" } ?? "none")")
        // Dragging left half a second shows later footage.
        let clock = ContinuousClock.now
        let ahead = try look(clip, -500_000)
        report("slip look -0.5 s: start \(ahead.startUs), \(ahead.tiles.count) tiles, in \(ContinuousClock.now - clock)")
        let landed = try editor.slip(clipId: clip, movedUs: -500_000)
        let after = try editor.snapshot().lanes.flatMap(\.clips).first { $0.id == clip }
        report("slip -0.5 s: start \(landed), clip at \(after?.startUs ?? -1) for \(after?.durationUs ?? -1); sound \(sound.map { (try? look($0, 0).startUs).map(String.init) ?? "?" } ?? "none")")
        report("slip far right: start \(try editor.slip(clipId: clip, movedUs: 9_000_000)); far left: start \(try editor.slip(clipId: clip, movedUs: -9_000_000))")
        try editor.undo()
        try editor.undo()
        try editor.undo()
        report("undo three: clip \(try look(clip, 0).startUs); sound \(sound.map { (try? look($0, 0).startUs).map(String.init) ?? "?" } ?? "none")")
        let photo = try editor.snapshot().lanes.first(where: \.main)?.clips.first?.id ?? ""
        report("photo can slip: \(try editor.canSlip(clipId: photo))")
        do {
            _ = try editor.slip(clipId: photo, movedUs: 100_000)
            report("photo slipped: WRONG")
        } catch {
            report("photo slip refused: \(error)")
        }
        _ = try editor.slip(clipId: clip, movedUs: -500_000)
    }

    // MARK: Frameless

    /// The colour of the canvas at a share of its width, on the middle row.
    nonisolated static func colour(_ frame: Frame, at share: Double) -> String {
        let width = Int(frame.width)
        let x = min(Int(Double(width) * share), width - 1)
        let at = (Int(frame.height) / 2 * width + x) * 4
        let (r, g, b) = (frame.rgba[at], frame.rgba[at + 1], frame.rgba[at + 2])
        let name = r > 180 && b < 80 ? "red" : b > 180 && r < 80 ? "blue" : "other"
        return "\(name) (\(r),\(g),\(b))"
    }

    nonisolated static func frameless(
        _ editor: Editor, _ file: (String) -> String, _ report: (String) -> Void
    ) throws {
        let start = try editor.snapshot().durationUs + 1_000_000
        // A blue ground and a red picture over it, from `start`.
        _ = try editor.append(materialId: try editor.import(path: file("gaps-blue.png")))
        let red = try editor.addOverlay(materialId: try editor.import(path: file("gaps-red.png")), atUs: start)
        let compound = try editor.createCompound(clipIds: [red])
        try editor.openCompound(clipId: compound)
        let inside = try editor.snapshot().lanes.flatMap(\.clips).first?.id ?? ""
        // Half its width right: its right half past the compound's frame.
        let canvas = try editor.place(clipId: inside, atUs: 0)
        try editor.setPlace(clipId: inside, atUs: 0, change: .position(x: 320, y: 0))
        report("inside: \(String(describing: canvas)) then \(String(describing: try editor.place(clipId: inside, atUs: 0)))")
        _ = try editor.closeCompound()
        try editor.setPlace(clipId: compound, atUs: start, change: .scale(scale: 0.5))
        let time = start + 500_000
        report("frameless read: \(String(describing: try editor.frameless(clipId: compound)))")
        for on in [false, true, false] {
            try editor.setFrameless(clipId: compound, on: on)
            let frame = try editor.frame(timeUs: time)
            report("frameless \(on): at 70% \(colour(frame, at: 0.7)), at 87% \(colour(frame, at: 0.87)), at 20% \(colour(frame, at: 0.2))")
        }
        try editor.undo()
        report("undo: frameless \(String(describing: try editor.frameless(clipId: compound)))")
        let photo = try editor.snapshot().lanes.first(where: \.main)?.clips.first?.id ?? ""
        do {
            try editor.setFrameless(clipId: photo, on: true)
            report("photo went frameless: WRONG")
        } catch {
            report("photo frameless refused: \(error)")
        }
    }
}
#endif
