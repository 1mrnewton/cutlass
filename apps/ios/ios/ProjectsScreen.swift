import OSLog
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

    /// Keep what can be downloaded or made again out of the person's
    /// iCloud and computer backups: the models are gigabytes, and the
    /// free iCloud tier holds five. Projects, templates, presets,
    /// stickers and settings stay in. Rust names the folders. Done at
    /// each launch, off the main thread, as the mark sits on the folder
    /// and a folder made later has none yet.
    nonisolated static func keepRemadeOutOfBackups(root: String) {
        for path in foldersMadeAgain(root: root) {
            guard FileManager.default.fileExists(atPath: path) else { continue }
            var folder = URL(filePath: path, directoryHint: .isDirectory)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            do {
                try folder.setResourceValues(values)
            } catch {
                Logger(subsystem: "cutlass", category: "app")
                    .error("backup mark on \(folder.lastPathComponent, privacy: .public): \(error.localizedDescription, privacy: .public)")
            }
        }
    }
}

/// The whole app: the home screen, with one open project in the editor as a
/// cover over it. Home stays as it was underneath, so closing the editor
/// comes back to the same place; only the projects are read again.
struct AppScreen: View {
    /// A project being opened, with the clips picked at home for it.
    private struct Opened: Identifiable {
        let project: ProjectSummary
        var bringing: [PickedMedia] = []
        var tool: QuickTool?
        /// Clips picked for the places of the template it was made from.
        var places: [PlacePick] = []
        var id: String { project.path }
    }

    @State private var open: Opened?
    @State private var picks = HomePicks()
    /// Changes when an editor closes, for the lists under it to read the
    /// projects again.
    @State private var closed = 0
    /// Whether an editor is over home, until it has slid away.
    @State private var covered = false

    var body: some View {
        HomeScreen(picks: picks, closed: closed) { project, items, tool in
            open = Opened(project: project, bringing: items, tool: tool)
        } openTemplate: { project, places in
            open = Opened(project: project, places: places)
        }
        // Read once more after the editor is gone: letting go of the
        // project can still write to it.
        .fullScreenCover(item: $open, onDismiss: {
            closed += 1
            covered = false
        }) { opened in
            EditorScreen(
                project: opened.project, bringing: opened.bringing, tool: opened.tool,
                places: opened.places
            ) {
                closed += 1
                open = nil
            }
            .preferredColorScheme(.dark)
            .onAppear { covered = true }
        }
        .tellsLostSave(covered: covered)
        #if DEBUG
        .onAppear { if open == nil { open = PicksBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = Bench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = ExportBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = EditBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = DownloadBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = VoiceBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = SoundBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = LeaveBench.summary().map { Opened(project: $0) } } }
        .onAppear { if open == nil { open = ScreenBench.summary().map { Opened(project: $0) } } }
        .task { await GapsBenchB.run() }
        .task { await CoreMLBench.run() }
        .task { await FrontBench.run() }
        .task { await PreviewBench.run() }
        .task { await PhotoBench.run() }
        .task { await LastSaveBench.run() }
        .task { await ListBench.run { closed += 1 } }
        #endif
    }
}

/// The Projects tab: a + for a new one, and every project newest first, as
/// on the desktop. A tap opens the project.
struct ProjectsScreen: View {
    /// Changes when an editor closes over this page.
    let closed: Int
    let onOpen: (ProjectSummary) -> Void
    /// A project was saved as a template, which shows on another tab.
    let onTemplate: () -> Void
    /// Nil until they were read once.
    @State private var projects: [ProjectSummary]?
    /// The last read of them, which one asked for later replaces.
    @State private var reading: Task<Void, Never>?
    @State private var failure: String?
    @State private var showsRatios = false
    /// The project being renamed, and the name typed so far.
    @State private var renaming: ProjectSummary?
    @State private var newName = ""
    /// The project waiting for its delete to be confirmed.
    @State private var deleting: ProjectSummary?
    /// The project being made into a template.
    @State private var templating: Templating?

    private struct Templating: Identifiable {
        let project: ProjectSummary
        var id: String { project.path }
    }

    private let columns = [GridItem(.adaptive(minimum: 160), spacing: 12)]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if let failure {
                    Text(failure)
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
                if projects?.isEmpty == true {
                    Text("No projects yet.")
                        .font(.subheadline)
                        .foregroundStyle(Palette.muted)
                }
                LazyVGrid(columns: columns, spacing: 12) {
                    ForEach(projects ?? [], id: \.path) { project in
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
        .softTitleEdge()
        .reopensTabBar()
        .background(Palette.ink)
        .modifier(FixedTitle(name: "Projects"))
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button { showsRatios = true } label: { HugeIcon("plus") }
                    .tint(.white)
                    .accessibilityLabel("New project")
                    .accessibilityHint("Asks for its aspect ratio")
            }
        }
        .newProjectRatio(isPresented: $showsRatios, start: newProject)
        .onAppear { reload() }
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
        .fullScreenCover(item: $templating) { made in
            TemplateMakeCover(project: made.project) {
                templating = nil
                reload()
            } saved: {
                templating = nil
                reload()
                onTemplate()
            }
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
        // One still filled in as a template has no clips of its own to mark.
        if !project.asTemplate {
            Button {
                templating = Templating(project: project)
            } label: { Label("Save as template", image: HugeIcon.asset("templates")) }
        }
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
        change { try HeldProject.rename(project, to: name) }
    }

    private func duplicate(_ project: ProjectSummary) {
        change { _ = try duplicateProject(root: Places.root, project: project.path) }
    }

    private func delete(_ project: ProjectSummary) {
        change { try HeldProject.delete(project) }
    }

    /// Read the projects again; the ones shown stay until that is done.
    /// `then` runs with the new list, unless a later read replaced this one.
    private func reload(then: @escaping ([ProjectSummary]) -> Void = { _ in }) {
        reading?.cancel()
        reading = Task {
            let read = await ProjectList.read(root: Places.root)
            guard !Task.isCancelled else { return }
            projects = read
            then(read)
        }
    }

    private func newProject(ratio: String) {
        do {
            let path = try createProjectIn(root: Places.root, ratio: ratio)
            failure = nil
            reload { read in
                if let made = read.first(where: { $0.path == path }) { onOpen(made) }
            }
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }
}

/// Home's changes to a project that a long job may still be working in,
/// after its editor closed.
enum HeldProject {
    /// Rename `project`. One that a job still works in is not renamed
    /// behind it: the job would save the old name back, and opening the
    /// project again shows the job's copy of it.
    static func rename(_ project: ProjectSummary, to name: String) throws {
        guard EditorModel.held(project: project.path) == nil else {
            throw EditorError.Failed(
                message: "\(project.name) is still working. Rename it when that is done.")
        }
        try renameProject(root: Places.root, project: project.path, name: name)
    }

    /// Delete `project`, and never show the copy a job still holds of it:
    /// the next new project is given the same folder.
    static func delete(_ project: ProjectSummary) throws {
        try deleteProject(root: Places.root, project: project.path)
        EditorModel.deleted(project: project.path)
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

/// The app's colors, by what they are for. The values live in the shared Rust
/// crate `cutlass-theme`, which every platform reads: change them there.
enum Palette {
    private static let shared = themeColors()

    /// The button a screen is for, such as Export, and ink over it.
    static let button = Color(hex: shared.button)
    static let buttonInk = Color(hex: shared.buttonInk)
    /// Sliders, the selected control, and other live accents, and ink over them.
    static let accent = Color(hex: shared.accent)
    static let accentInk = Color(hex: shared.accentInk)
    static let panel = Color(hex: shared.panel)
    static let bar = Color(hex: shared.bar)
    /// A project card's picture before it is drawn.
    static let lane = Color(hex: shared.lane)
    static let text = Color(hex: shared.text)
    static let muted = Color(hex: shared.muted)
    static let faint = Color(hex: shared.faint)
}

extension Color {
    /// From `0xRRGGBB`.
    fileprivate init(hex: UInt32) {
        self.init(
            red: Double(hex >> 16 & 0xff) / 255,
            green: Double(hex >> 8 & 0xff) / 255,
            blue: Double(hex & 0xff) / 255)
    }
}
