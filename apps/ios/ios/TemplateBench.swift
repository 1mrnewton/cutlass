#if DEBUG
import Foundation

/// A check that a template's page opens its template once, for Debug
/// builds only.
///
/// Launched with `-cutlassBenchTemplate <project name>`, the app saves that
/// project as a template, opens the template's page twice from the
/// Templates tab, and counts how often the template was opened to be
/// played. It prints that, then `BENCH template PASS` or `FAIL`, deletes
/// the template and quits. SwiftUI makes a page's value several times for
/// one showing; only the one shown may read the project.
@MainActor
enum TemplateBench {
    private static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchTemplate"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    static var on: Bool { project != nil }

    private static var ran = false

    /// `show` opens a template's page, and nil goes back to the list. The
    /// list's own `task` would end when the page covers it, so this runs in
    /// one of its own.
    static func start(show: @escaping (TemplateSummary?) -> Void) {
        guard on, !ran else { return }
        ran = true
        Task { await run(show: show) }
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
}
#endif
