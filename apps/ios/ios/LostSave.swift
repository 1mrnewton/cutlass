import OSLog
import SwiftUI

/// The save of a closed project that failed, for the home screen to say:
/// its editor is gone, and what was changed last is not on the disk.
@MainActor @Observable
final class LostSave {
    static let shared = LostSave()

    /// Why the save failed, until it is read.
    var reason: String?

    nonisolated static func tell(_ error: Error, project: String) {
        let words = if case let EditorError.Failed(message) = error { message } else { error.localizedDescription }
        // Files are named from the project's own folder.
        let reason = words.replacing(project + "/", with: "")
        Logger(subsystem: "cutlass", category: "app").error("last save: \(reason, privacy: .public)")
        Task { @MainActor in shared.reason = reason }
    }
}

extension View {
    /// Say that a closed project's last change was not saved, once nothing
    /// covers this screen.
    func tellsLostSave(covered: Bool) -> some View {
        let lost = LostSave.shared
        return alert(
            "Last change not saved",
            isPresented: Binding(
                get: { lost.reason != nil && !covered },
                set: { if !$0 { lost.reason = nil } }),
            presenting: lost.reason
        ) { _ in
            Button("OK", role: .cancel) {}
        } message: { reason in
            Text("The project you closed is as it was when it last saved. Check that this device has free space.\n\n\(reason)")
        }
    }
}

#if DEBUG
/// A check that a last save that fails is told, for Debug builds only.
///
/// Launched with `-cutlassBenchLastSave <project name>`, the app copies that
/// project, opens the copy, makes its folder read-only as a stand-in for a
/// full disk, changes a clip's volume and closes it. It prints what the home
/// screen was told, then `BENCH lastsave PASS` or `FAIL`, and stays open
/// with the alert on screen.
@MainActor
enum LastSaveBench {
    static func run() async {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchLastSave"), at + 1 < arguments.count
        else { return }
        setvbuf(stdout, nil, _IOLBF, 0)
        let root = Places.root
        guard let path = listProjects(root: root).first(where: { $0.name == arguments[at + 1] })?.path,
              let copy = try? duplicateProject(root: root, project: path)
        else { return print("BENCH lastsave FAIL: no project") }
        var told: [String?] = []
        for full in [false, true] {
            var model: EditorModel? = EditorModel(project: copy)
            while model?.isOpening == true { try? await Task.sleep(for: .milliseconds(50)) }
            try? await Task.sleep(for: .seconds(1))
            guard let clip = model?.lanes.first(where: \.main)?.clips.first?.id else {
                return print("BENCH lastsave FAIL: no clip")
            }
            allowWrites(copy, !full)
            let before = model?.edits ?? 0
            model?.setVolume(clip, full ? 0.3 : 0.6)
            while (model?.edits ?? .max) == before { try? await Task.sleep(for: .milliseconds(1)) }
            if let notice = model?.notice { print("BENCH lastsave: the editor said \(notice.text)") }
            model = nil
            try? await Task.sleep(for: .seconds(2))
            told.append(LostSave.shared.reason)
        }
        allowWrites(copy, true)
        try? deleteProject(root: root, project: copy)
        print("BENCH lastsave: told \(told.map { $0 ?? "nothing" })")
        print(told.count == 2 && told[0] == nil && told[1] != nil ? "BENCH lastsave PASS" : "BENCH lastsave FAIL")
    }

    private static func allowWrites(_ folder: String, _ on: Bool) {
        let files = FileManager.default
        let inside = (files.enumerator(atPath: folder)?.allObjects as? [String]) ?? []
        for path in [folder] + inside.map({ folder + "/" + $0 }) {
            var isFolder: ObjCBool = false
            guard files.fileExists(atPath: path, isDirectory: &isFolder), isFolder.boolValue else { continue }
            try? files.setAttributes([.posixPermissions: on ? 0o755 : 0o555], ofItemAtPath: path)
        }
    }
}
#endif
