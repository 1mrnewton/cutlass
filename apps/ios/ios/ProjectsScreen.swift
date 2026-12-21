import SwiftUI

/// The two paths the app hands to Rust. Rust lays out everything under the
/// root: the projects, the cache, the downloads, the proxies, the logs.
enum Places {
    /// The one Cutlass folder, private to the app.
    static let root = URL.applicationSupportDirectory
        .appending(path: "Cutlass").path(percentEncoded: false)
    /// The app's read-only resources.
    static let bundle = Bundle.main.resourceURL?.path(percentEncoded: false) ?? root
    /// Where the system keeps the faces text can be set in.
    nonisolated static let fontFolders = ["/System/Library/Fonts"]
}

/// The whole app: the home screen, with one open project in the editor as a
/// cover over it. Home stays as it was underneath, so closing the editor
/// comes back to the same place; only the projects are read again.
struct AppScreen: View {
    /// A project being opened, with the clips picked at home for it.
    private struct Opened: Identifiable {
        let project: ProjectSummary
        var bringing: [PickedMedia] = []
        var id: String { project.path }
    }

    @State private var open: Opened?
    @State private var picks = HomePicks()
    /// Changes when an editor closes, for the lists under it to read the
    /// projects again.
    @State private var closed = 0

    var body: some View {
        HomeScreen(picks: picks, closed: closed) { project, items in
            open = Opened(project: project, bringing: items)
        }
        // Read once more after the editor is gone: letting go of the
        // project can still write to it.
        .fullScreenCover(item: $open, onDismiss: { closed += 1 }) { opened in
            EditorScreen(project: opened.project, bringing: opened.bringing) {
                closed += 1
                open = nil
            }
            .preferredColorScheme(.dark)
        }
        .onAppear { if open == nil { open = PicksBench.summary().map { Opened(project: $0) } } }
        #if DEBUG
        .onAppear { if open == nil { open = Bench.summary().map { Opened(project: $0) } } }
        .task { await GapsBenchB.run() }
        .task { await CoreMLBench.run() }
        .task { await PreviewBench.run() }
        #endif
    }
}

/// Every project, opened from the home screen: a new-project button, the
/// saved templates, and the projects newest first, as on the desktop. A tap
/// opens the project.
struct ProjectsScreen: View {
    /// Changes when an editor closes over this page.
    let closed: Int
    let back: () -> Void
    let onOpen: (ProjectSummary) -> Void
    @State private var projects: [ProjectSummary] = []
    @State private var failure: String?
    /// The project being renamed, and the name typed so far.
    @State private var renaming: ProjectSummary?
    @State private var newName = ""
    /// The project waiting for its delete to be confirmed.
    @State private var deleting: ProjectSummary?
    @State private var templates: [TemplateSummary] = []
    /// The project being saved as a template, and the name typed so far.
    @State private var templating: ProjectSummary?
    @State private var templateName = ""
    /// The template waiting for its delete to be confirmed.
    @State private var deletingTemplate: TemplateSummary?

    private let columns = [GridItem(.adaptive(minimum: 160), spacing: 12)]

    var body: some View {
        VStack(spacing: 0) {
            TitleBar(title: "Projects", background: Palette.ink) {
                Button(action: back) {
                    HugeIcon("chevronLeft")
                        .foregroundStyle(Palette.text)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("Home")
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    Button(action: newProject) {
                        Text("New project")
                            .font(.body.weight(.semibold))
                            .foregroundStyle(Palette.exportInk)
                            .frame(maxWidth: .infinity)
                            .frame(height: 48)
                            .background(Palette.export, in: RoundedRectangle(cornerRadius: 8))
                    }
                    if let failure {
                        Text(failure)
                            .font(.footnote)
                            .foregroundStyle(.red)
                    }
                    if !templates.isEmpty {
                        Text("Templates")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(Palette.text)
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: 12) {
                                ForEach(templates, id: \.path) { template in
                                    Button { use(template) } label: { TemplateCard(template: template) }
                                        .buttonStyle(.plain)
                                        .contextMenu {
                                            Button(role: .destructive) { deletingTemplate = template } label: {
                                                Label("Delete", image: HugeIcon.asset("delete"))
                                            }
                                        }
                                        .accessibilityHint("Starts a new project from this template")
                                }
                            }
                        }
                        Text("Projects")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(Palette.text)
                    }
                    if projects.isEmpty {
                        Text("No projects yet.")
                            .font(.subheadline)
                            .foregroundStyle(Palette.muted)
                    }
                    LazyVGrid(columns: columns, spacing: 12) {
                        ForEach(projects, id: \.path) { project in
                            // The more button sits beside the name and date, off
                            // the picture.
                            ZStack(alignment: .bottomTrailing) {
                                Button { onOpen(project) } label: { ProjectCard(project: project) }
                                    .buttonStyle(.plain)
                                    .contextMenu { actions(for: project) }
                                Menu { actions(for: project) } label: {
                                    HugeIcon("more", size: 18)
                                        .foregroundStyle(Palette.muted)
                                        .frame(width: 40, height: ProjectCard.footHeight)
                                        .contentShape(Rectangle())
                                }
                                .accessibilityLabel("More for \(project.name)")
                            }
                        }
                    }
                }
                .padding(16)
            }
        }
        .background(Palette.ink)
        .onAppear(perform: reload)
        .onChange(of: closed) { reload() }
        // The dialogs hand their project to the buttons: the binding is
        // cleared before a button's action runs.
        .alert(
            "Rename project",
            isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } }),
            presenting: renaming
        ) { project in
            TextField("Name", text: $newName)
            Button("Cancel", role: .cancel) {}
            Button("Rename") { rename(project) }
        }
        .confirmationDialog(
            "Delete \(deleting?.name ?? "")?",
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
            titleVisibility: .visible,
            presenting: deleting
        ) { project in
            Button("Delete", role: .destructive) { delete(project) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("The project and its imported media are removed from this phone.")
        }
        .alert(
            "Save as template",
            isPresented: Binding(get: { templating != nil }, set: { if !$0 { templating = nil } }),
            presenting: templating
        ) { project in
            TextField("Name", text: $templateName)
            Button("Cancel", role: .cancel) {}
            Button("Save") { saveTemplate(project) }
        } message: { _ in
            Text("Clips marked Replaceable become the places to fill.")
        }
        .confirmationDialog(
            "Delete \(deletingTemplate?.name ?? "")?",
            isPresented: Binding(
                get: { deletingTemplate != nil }, set: { if !$0 { deletingTemplate = nil } }),
            titleVisibility: .visible,
            presenting: deletingTemplate
        ) { template in
            Button("Delete", role: .destructive) {
                change { try deleteTemplate(root: Places.root, template: template.path) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Projects made from it keep their clips.")
        }
    }

    @ViewBuilder private func actions(for project: ProjectSummary) -> some View {
        Button {
            newName = project.name
            renaming = project
        } label: { Label("Rename", image: HugeIcon.asset("rename")) }
        Button { duplicate(project) } label: {
            Label("Duplicate", image: HugeIcon.asset("duplicate"))
        }
        Button {
            templateName = project.name
            templating = project
        } label: { Label("Save as template", image: HugeIcon.asset("templates")) }
        Button(role: .destructive) { deleting = project } label: {
            Label("Delete", image: HugeIcon.asset("delete"))
        }
    }

    /// Run a project change in Rust, showing its refusal, then read the list again.
    private func change(_ body: () throws -> Void) {
        do {
            try body()
            failure = nil
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
        reload()
    }

    private func rename(_ project: ProjectSummary) {
        let name = newName
        change { try renameProject(root: Places.root, project: project.path, name: name) }
    }

    private func duplicate(_ project: ProjectSummary) {
        change { _ = try duplicateProject(root: Places.root, project: project.path) }
    }

    private func delete(_ project: ProjectSummary) {
        change { try deleteProject(root: Places.root, project: project.path) }
    }

    private func reload() {
        projects = listProjects(root: Places.root)
        templates = listTemplates(root: Places.root)
    }

    private func saveTemplate(_ project: ProjectSummary) {
        let name = templateName
        change {
            _ = try saveAsTemplate(
                root: Places.root, project: project.path, name: name, category: "Mine")
        }
    }

    /// Start a new project from the template and open it.
    private func use(_ template: TemplateSummary) {
        do {
            let path = try useTemplate(root: Places.root, template: template.path)
            failure = nil
            reload()
            if let made = projects.first(where: { $0.path == path }) { onOpen(made) }
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }

    private func newProject() {
        do {
            let path = try createProject(root: Places.root)
            failure = nil
            reload()
            if let made = projects.first(where: { $0.path == path }) {
                onOpen(made)
            }
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }
}

/// A slim bar with a centered title, and an optional button on the left.
struct TitleBar<Leading: View>: View {
    let title: String
    let background: Color
    @ViewBuilder let leading: Leading

    init(title: String, background: Color = Palette.bar, @ViewBuilder leading: () -> Leading) {
        self.title = title
        self.background = background
        self.leading = leading()
    }

    var body: some View {
        ZStack {
            Text(title)
                .font(.headline)
                .foregroundStyle(Palette.text)
                .lineLimit(1)
                .padding(.horizontal, 60)
            HStack {
                leading
                Spacer()
            }
            .padding(.horizontal, 8)
        }
        .frame(height: 48)
        .frame(maxWidth: .infinity)
        .background(background.ignoresSafeArea(edges: .top))
    }
}

extension TitleBar where Leading == EmptyView {
    init(title: String, background: Color = Palette.bar) {
        self.init(title: title, background: background) { EmptyView() }
    }
}

/// One saved project: its first frame over its name, then its length and
/// the day it changed, as on the desktop. Until the picture is drawn a
/// quiet field shows there instead.
struct ProjectCard: View {
    let project: ProjectSummary
    @State private var picture: UIImage?

    /// The desktop card's picture shape, 220 by 124.
    private static let pictureShape: CGFloat = 220.0 / 124.0
    /// The height of the name and date under the picture.
    static let footHeight: CGFloat = 60

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Palette.lane
                .aspectRatio(Self.pictureShape, contentMode: .fit)
                .overlay {
                    if let picture {
                        Image(uiImage: picture)
                            .resizable()
                            .scaledToFill()
                    } else {
                        HugeIcon("media", size: 22)
                            .foregroundStyle(Palette.faint)
                    }
                }
                .clipped()
            VStack(alignment: .leading, spacing: 6) {
                Text(project.name)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Palette.text)
                    .lineLimit(1)
                Text(meta)
                    .font(.caption)
                    .foregroundStyle(Palette.muted)
                    .lineLimit(1)
            }
            // Room for the card's more button.
            .padding(.leading, 14)
            .padding(.trailing, 38)
            .frame(maxWidth: .infinity, minHeight: Self.footHeight, alignment: .leading)
        }
        .background(Palette.inkCard)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .contentShape(RoundedRectangle(cornerRadius: 12))
        // Asked again after each save, which may have drawn a new picture.
        .task(id: project.modifiedMs) {
            picture = await ProjectPictures.picture(of: project.path)
        }
    }

    private var meta: String {
        let day = Self.day.string(
            from: Date(timeIntervalSince1970: Double(project.modifiedMs) / 1000))
        return project.durationUs > 0 ? "\(Self.length(project.durationUs))  \(day)" : day
    }

    /// "4.2s" under a minute, "1:05.3" from a minute.
    static func length(_ micros: Int64) -> String {
        let millis = micros / 1_000
        let minutes = millis / 60_000
        let whole = millis % 60_000 / 1_000
        let tenth = millis % 1_000 / 100
        return minutes > 0
            ? String(format: "%lld:%02lld.%lld", minutes, whole, tenth)
            : "\(whole).\(tenth)s"
    }

    private static let day: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"
        formatter.timeZone = TimeZone(identifier: "UTC")
        return formatter
    }()
}

/// The pictures on the project cards, drawn by Rust one after another on a
/// queue of their own, so the list never waits for one and the editor's
/// queue never waits behind them.
nonisolated enum ProjectPictures {
    private static let queue = DispatchQueue(label: "cutlass.project-pictures", qos: .utility)

    /// The card picture of the project at `path`, drawn first when it is
    /// missing or older than the project's last save.
    static func picture(of path: String) async -> UIImage? {
        await withCheckedContinuation { done in
            queue.async {
                let file = projectCard(project: path, fontFolders: Places.fontFolders)
                done.resume(returning: file.flatMap { UIImage(contentsOfFile: $0)?.preparingForDisplay() })
            }
        }
    }
}

/// One saved template: its name, how many places it has and its length.
struct TemplateCard: View {
    let template: TemplateSummary

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(template.name)
                .font(.subheadline.weight(.medium))
                .foregroundStyle(Palette.text)
                .lineLimit(1)
            Text("\(template.slots) \(template.slots == 1 ? "clip" : "clips")  \(ProjectCard.length(template.durationUs))")
                .font(.caption)
                .foregroundStyle(Palette.muted)
        }
        .frame(width: 150, alignment: .topLeading)
        .padding(12)
        .background(Palette.inkCard, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Palette.accent.opacity(0.5), lineWidth: 1))
        .contentShape(RoundedRectangle(cornerRadius: 12))
    }
}

/// The desktop's colors for the launch screen.
enum Palette {
    static let panel = Color(red: 0x1c / 255, green: 0x1c / 255, blue: 0x1c / 255)
    static let bar = Color(red: 0x26 / 255, green: 0x26 / 255, blue: 0x26 / 255)
    static let export = Color(red: 0x00 / 255, green: 0xc8 / 255, blue: 0xd7 / 255)
    static let exportInk = Color(red: 0x06 / 255, green: 0x22 / 255, blue: 0x26 / 255)
    static let text = Color(red: 0xf3 / 255, green: 0xf3 / 255, blue: 0xf3 / 255)
    static let muted = Color(red: 0xa3 / 255, green: 0xa3 / 255, blue: 0xa3 / 255)
    static let faint = Color(red: 0x73 / 255, green: 0x73 / 255, blue: 0x73 / 255)
    /// A project card's picture before it is drawn.
    static let lane = Color(red: 0x24 / 255, green: 0x24 / 255, blue: 0x24 / 255)
    /// Sliders, the selected control, and other live accents.
    static let accent = export
}
