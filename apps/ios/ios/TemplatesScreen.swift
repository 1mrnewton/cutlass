import SwiftUI

/// The Templates tab: the templates saved on this phone. A tap opens the
/// template's own page, where it plays and is used. With none yet, the page
/// says how one is made.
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
    /// The template whose page is open.
    @State private var shown: TemplateSummary?
    @Namespace private var space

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
                        Button { shown = template } label: { TemplateCard(template: template) }
                            .buttonStyle(.plain)
                            .modifier(GrowsFrom(id: template.path, space: space, page: false))
                            .contextMenu {
                                Button(role: .destructive) { deleting = template } label: {
                                    Label("Delete", image: HugeIcon.asset("delete"))
                                }
                            }
                            .accessibilityHint("Plays this template")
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
        #if DEBUG
        .onAppear { TemplateBench.start { shown = $0 } }
        #endif
        .navigationDestination(item: $shown) { template in
            TemplatePage(template: template, onOpen: onOpen, delete: { delete(template) })
                .modifier(GrowsFrom(id: template.path, space: space, page: true))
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
                Reuse an edit with new clips. Choose Save as template from a project's menu, \
                then tap the clips people can replace.
                """)
        } actions: {
            Button("Go to projects", action: toProjects)
                .buttonStyle(.borderedProminent)
                .buttonBorderShape(.capsule)
                .tint(Palette.button)
                .foregroundStyle(Palette.buttonInk)
        }
    }

    private func reload() { templates = listTemplates(root: Places.root) }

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

/// A template's length and how many clips it takes, each behind its icon.
/// `full` adds the texts and the music a person may change.
struct TemplateFacts: View {
    let template: TemplateSummary
    var full = false
    var icon: CGFloat = 14

    var body: some View {
        HStack(spacing: 12) {
            fact("clock", clock(timeUs: template.durationUs))
            fact("clips", "\(template.clips)")
            if full, template.texts > 0 { fact("text", "\(template.texts)") }
            if full, template.music { HugeIcon("audio", size: icon) }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(spoken)
    }

    private func fact(_ name: String, _ value: String) -> some View {
        HStack(spacing: 4) {
            HugeIcon(name, size: icon)
            Text(value).monospacedDigit()
        }
    }

    private var spoken: String {
        var parts = [
            Duration.microseconds(template.durationUs)
                .formatted(.units(allowed: [.hours, .minutes, .seconds], width: .wide)),
            template.clips == 1 ? "1 clip" : "\(template.clips) clips",
        ]
        if full, template.texts > 0 {
            parts.append(template.texts == 1 ? "1 text you can change" : "\(template.texts) texts you can change")
        }
        if full, template.music { parts.append("music you can change") }
        return parts.joined(separator: ", ")
    }
}

/// The page grows out of the card tapped and goes back into it, as the
/// system does for a picture in a grid. Before iOS 18 it slides in.
private struct GrowsFrom: ViewModifier {
    let id: String
    let space: Namespace.ID
    /// The page, rather than the card.
    let page: Bool

    func body(content: Content) -> some View {
        if #available(iOS 18, *) {
            if page {
                content.navigationTransition(.zoom(sourceID: id, in: space))
            } else {
                content.matchedTransitionSource(id: id, in: space)
            }
        } else {
            content
        }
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
                TemplateFacts(template: template)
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
