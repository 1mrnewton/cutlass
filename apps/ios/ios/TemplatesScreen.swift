import PhotosUI
import SwiftUI

/// The Templates tab: the templates saved on this phone. A tap picks clips
/// for all its places; the project is made once they are picked. With none yet, the page says how one is made.
struct TemplatesScreen: View {
    /// Changes when an editor closes over this page.
    let closed: Int
    /// Open the project made from a template and put the picks in it.
    let onOpen: (ProjectSummary, [PlacePick]) -> Void
    /// Go to the projects, where a template is made from.
    let toProjects: () -> Void
    @State private var templates = listTemplates(root: Places.root)
    @State private var failure: String?
    /// The template waiting for its delete to be confirmed.
    @State private var deleting: TemplateSummary?
    /// The template clips are being picked for, over this page.
    @State private var picking: TemplatePlaces?
    /// The same with the system's picker, when the library is closed to
    /// Cutlass.
    @State private var systemPlaces: TemplatePlaces?
    @State private var systemPicking = false
    @State private var systemPicked: [PhotosPickerItem] = []
    /// What to do once the library has gone.
    @State private var afterPicking: (() -> Void)?

    private let columns = [GridItem(.adaptive(minimum: 160), spacing: 12)]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if let failure {
                    Text(failure)
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
                LazyVGrid(columns: columns, spacing: 12) {
                    ForEach(templates, id: \.path) { template in
                        Button { pick(for: template) } label: { TemplateCard(template: template) }
                            .buttonStyle(.plain)
                            .contextMenu {
                                Button(role: .destructive) { deleting = template } label: {
                                    Label("Delete", image: HugeIcon.asset("delete"))
                                }
                            }
                            .accessibilityHint("Picks clips for this template")
                    }
                }
            }
            .padding(16)
        }
        .softTitleEdge()
        .reopensTabBar()
        .overlay { if templates.isEmpty { none } }
        .background(Palette.ink)
        .modifier(FixedTitle(name: "Templates"))
        .onAppear(perform: reload)
        .onChange(of: closed) { reload() }
        .fullScreenCover(item: $picking, onDismiss: {
            afterPicking?()
            afterPicking = nil
        }) { places in
            MediaBrowser(
                kinds: places.kinds, places: places,
                add: { _ in
                    afterPicking = { use(places) }
                    picking = nil
                },
                close: { picking = nil },
                useSystemPicker: {
                    afterPicking = { pickWithSystem(places) }
                    picking = nil
                })
        }
        .photosPicker(
            isPresented: $systemPicking, selection: $systemPicked,
            maxSelectionCount: systemPlaces?.places.count, selectionBehavior: .ordered,
            matching: .any(of: [.images, .videos]), preferredItemEncoding: .current)
        .onChange(of: systemPicked) { _, items in
            guard !items.isEmpty, let places = systemPlaces else { return }
            systemPicked = []
            systemPlaces = nil
            for (index, item) in items.enumerated() {
                let media = PickedMedia.system(item)
                _ = places.tap(media, id: item.itemIdentifier ?? "\(index)", video: media.isVideo)
            }
            use(places)
        }
        .confirmationDialog(
            "Delete \(deleting?.name ?? "")?",
            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
            titleVisibility: .visible,
            presenting: deleting
        ) { template in
            Button("Delete", role: .destructive) { delete(template) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Projects made from it keep their clips.")
        }
    }

    private var none: some View {
        ContentUnavailableView {
            Label("No templates yet", image: HugeIcon.asset("templates"))
        } description: {
            Text("""
                Reuse an edit with new clips. In a project, tap a clip, then Template mark, \
                then Replaceable. Then choose Save as template from the project's menu.
                """)
        } actions: {
            Button("Go to projects", action: toProjects)
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.capsule)
                .tint(Palette.accent)
                .foregroundStyle(Palette.exportInk)
        }
    }

    private func reload() { templates = listTemplates(root: Places.root) }

    /// Pick clips for the template's places.
    private func pick(for template: TemplateSummary) {
        change {
            let places = try TemplatePlaces(template)
            if MediaLibrary.currentAccess() == .none {
                pickWithSystem(places)
            } else {
                picking = places
            }
        }
    }

    private func pickWithSystem(_ places: TemplatePlaces) {
        systemPlaces = places
        systemPicking = true
    }

    /// Start a new project from the template and open it with the picks.
    private func use(_ places: TemplatePlaces) {
        change {
            let path = try useTemplate(root: Places.root, template: places.template.path)
            if let made = listProjects(root: Places.root).first(where: { $0.path == path }) {
                onOpen(made, places.picked)
            }
        }
    }

    private func delete(_ template: TemplateSummary) {
        change { try deleteTemplate(root: Places.root, template: template.path) }
    }

    /// Run a change in Rust, showing its refusal, then read the list again.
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
}

/// One saved template: its cover, its name, how many places it has and its
/// length.
struct TemplateCard: View {
    let template: TemplateSummary
    @State private var picture: UIImage?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Palette.lane
                .aspectRatio(3.0 / 4.0, contentMode: .fit)
                .overlay {
                    if let picture {
                        Image(uiImage: picture).resizable().scaledToFill()
                    } else {
                        HugeIcon("templates", size: 22).foregroundStyle(Palette.faint)
                    }
                }
                .clipped()
            VStack(alignment: .leading, spacing: 6) {
                Text(template.name)
                    .font(.subheadline.weight(.medium))
                    .foregroundStyle(Palette.text)
                Text("\(template.slots) \(template.slots == 1 ? "clip" : "clips")  \(ProjectCard.length(template.durationUs))")
                    .font(.caption)
                    .foregroundStyle(Palette.muted)
            }
            .lineLimit(1)
            .padding(.horizontal, 14)
            .frame(maxWidth: .infinity, minHeight: ProjectCard.footHeight, alignment: .leading)
        }
        .background(Palette.inkCard)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .contentShape(RoundedRectangle(cornerRadius: 12))
        .task(id: template.modifiedMs) {
            picture = await ProjectPictures.picture(of: template.path)
        }
    }
}
