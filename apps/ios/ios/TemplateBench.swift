#if DEBUG
import UIKit

/// A check that a template's page opens its template once, for Debug
/// builds only.
///
/// Launched with `-cutlassBenchTemplate <project name>`, the app saves that
/// project as a template, opens the template's page twice from the
/// Templates tab, and counts how often the template was opened to be
/// played. It prints that, then `BENCH template PASS` or `FAIL`, deletes
/// the template and quits. SwiftUI makes a page's value several times for
/// one showing; only the one shown may read the project.
///
/// Launched with `-cutlassBenchTemplatePicks`, it makes a template of a clip
/// that takes only videos and one that takes only photos, and gives its page
/// photos as the system's picker does: one goes in the place that takes it,
/// a second is told about before a project is made, and so is one no place
/// takes.
@MainActor
enum TemplateBench {
    private static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchTemplate"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    private static let picks = ProcessInfo.processInfo.arguments.contains("-cutlassBenchTemplatePicks")
    /// Gives the page on screen files as the system's picker does.
    static var pick: (([URL]) -> Void)?

    static var on: Bool { project != nil || picks }

    private static var ran = false

    /// `show` opens a template's page, and nil goes back to the list. The
    /// list's own `task` would end when the page covers it, so this runs in
    /// one of its own.
    static func start(show: @escaping (TemplateSummary?) -> Void) {
        guard on, !ran else { return }
        ran = true
        Task { if picks { await runPicks(show: show) } else { await run(show: show) } }
    }

    private static func run(show: (TemplateSummary?) -> Void) async {
        guard let name = project else { return }
        try? await Task.sleep(for: .seconds(2))
        guard let path = try? saved(project: name),
              let template = listTemplates(root: Places.root).first(where: { $0.path == path })
        else {
            print("BENCH template FAIL: no template")
            print("BENCH DONE")
            exit(1)
        }
        var opens: [Int] = []
        for _ in 0..<2 {
            Built.templates = 0
            show(template)
            try? await Task.sleep(for: .seconds(5))
            opens.append(Built.templates)
            show(nil)
            try? await Task.sleep(for: .seconds(2))
        }
        try? deleteTemplate(root: Places.root, template: path)
        print("BENCH template: opened \(opens) times, for one showing each")
        let passed = opens == [1, 1]
        print(passed ? "BENCH template PASS" : "BENCH template FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }

    /// Save a copy of the project named `name`, every clip a place, as a
    /// template, and return its folder. The project itself is not changed.
    private static func saved(project name: String) throws -> String? {
        guard let project = listProjects(root: Places.root).first(where: { $0.name == name })
        else { return nil }
        let copy = try duplicateProject(root: Places.root, project: project.path)
        defer { try? deleteProject(root: Places.root, project: copy) }
        let editor = try Editor.open(root: Places.root, bundle: Places.bundle, project: copy)
        try editor.setAllReplaceable(on: true)
        return try editor.saveTemplate(name: "Bench template", coverUs: 0, sound: true, flexible: true)
    }

    // MARK: Picks that do not fit

    private static func runPicks(show: @escaping (TemplateSummary?) -> Void) async {
        setvbuf(stdout, nil, _IOLBF, 0)
        try? await Task.sleep(for: .seconds(2))
        var failures = 0
        func expect(_ holds: Bool, _ what: String) {
            print("BENCH picks " + (holds ? "ok: " : "NOT: ") + what)
            if !holds { failures += 1 }
        }
        let photos = ["one", "two"].map { ScreenBench.photo($0, hue: $0 == "one" ? 0.3 : 0.6) }
        let made = { listProjects(root: Places.root).filter { $0.name.hasPrefix(name) } }
        for old in made() { try? deleteProject(root: Places.root, project: old.path) }
        for (takes, files, title) in [
            (["video", "photo"], 1, nil), (["video", "photo"], 2, "1 of 2 picks does not fit"),
            (["video", "video"], 1, "Your pick does not fit"),
        ] as [([String], Int, String?)] {
            let what = "\(files) photos for \(takes.joined(separator: " and "))"
            guard let path = try? template(of: photos, taking: takes),
                  let template = listTemplates(root: Places.root).first(where: { $0.path == path })
            else { return expect(false, "a template is made") }
            show(template)
            try? await Task.sleep(for: .seconds(3))
            pick?(Array(photos.prefix(files)))
            try? await Task.sleep(for: .seconds(2))
            print("BENCH shot \(files)-\(takes.last ?? "")")
            try? await Task.sleep(for: .seconds(2))
            if let title {
                expect(ScreenBench.find { $0.accessibilityLabel == title } != nil, "\(what): it says \(title)")
                expect(made().isEmpty, "\(what): no project is made before an answer")
            } else {
                expect(made().count == 1, "\(what): the project is made")
            }
            let rest = ScreenBench.find { $0.accessibilityLabel == "Use the rest" && $0.accessibilityTraits.contains(.button) }
            expect((rest != nil) == (title != nil && takes.contains("photo")), "\(what): Use the rest is offered only with one")
            if let rest {
                _ = rest.accessibilityActivate()
                try? await Task.sleep(for: .seconds(3))
                expect(made().count == 1, "\(what): Use the rest makes the project")
            }
            if title != nil, rest == nil {
                _ = ScreenBench.find { $0.accessibilityLabel == "Pick again" }?.accessibilityActivate()
                try? await Task.sleep(for: .seconds(4))
                expect(ScreenBench.covered, "\(what): Pick again opens the picker")
                print("BENCH shot again")
                try? await Task.sleep(for: .seconds(3))
            }
            for project in made() { try? deleteProject(root: Places.root, project: project.path) }
            try? deleteTemplate(root: Places.root, template: path)
            await ScreenBench.dismissAll()
            show(nil)
            try? await Task.sleep(for: .seconds(2))
        }
        print(failures == 0 ? "BENCH picks PASS" : "BENCH picks FAIL")
        print("BENCH DONE")
        exit(failures == 0 ? 0 : 1)
    }

    private static let name = "Bench picks"

    /// A template of `photos`, one clip each, that take what `takes` says.
    private static func template(of photos: [URL], taking takes: [String]) throws -> String {
        let root = Places.root
        let project = try createProject(root: root)
        defer { try? deleteProject(root: root, project: project) }
        let editor = try Editor.open(root: root, bundle: Places.bundle, project: project)
        for photo in photos {
            _ = try editor.append(materialId: editor.import(path: photo.path(percentEncoded: false)))
        }
        try editor.setAllReplaceable(on: true)
        try editor.save()
        let path = try editor.saveTemplate(name: name, coverUs: 0, sound: true, flexible: false)
        // The app makes places that take either; an author's file may not.
        let files = FileManager.default.enumerator(at: URL(filePath: path), includingPropertiesForKeys: nil)
        for case let file as URL in files ?? .init() {
            guard let data = try? Data(contentsOf: file), let json = try? JSONSerialization.jsonObject(with: data)
            else { continue }
            var left = takes[...]
            let changed = taking(&left, json)
            if left.count < takes.count { try JSONSerialization.data(withJSONObject: changed).write(to: file) }
        }
        return path
    }

    private static func taking(_ left: inout ArraySlice<String>, _ json: Any) -> Any {
        if let list = json as? [Any] { return list.map { taking(&left, $0) } }
        guard var item = json as? [String: Any] else { return json }
        if item["role"] as? String == "slot", let next = left.popFirst() { item["takes"] = next }
        for (key, value) in item { item[key] = taking(&left, value) }
        return item
    }
}
#endif
