import SwiftUI

/// One of the editor's tools that makes sense on its own, named as the
/// editor names it, so it is found again there.
struct QuickTool: Identifiable, Equatable {
    let kind: ToolKind
    let name: String
    /// What it takes from the library; nil for one that starts from words.
    var takes: MediaLibrary.Kinds? = .videos

    var id: String { name }

    struct Group: Identifiable {
        let name: String
        let tools: [QuickTool]
        var id: String { name }
    }

    static let groups = [
        Group(name: "Video", tools: [
            QuickTool(kind: .captions, name: "Auto captions"),
            QuickTool(kind: .speed, name: "Speed"),
            QuickTool(kind: .stabilize, name: "Stabilize"),
            QuickTool(kind: .autoReframe, name: "Auto reframe"),
            QuickTool(kind: .crop, name: "Crop", takes: .all),
            QuickTool(kind: .reverse, name: "Reverse"),
            QuickTool(kind: .deflicker, name: "Remove flicker"),
        ]),
        Group(name: "Look", tools: [
            QuickTool(kind: .removeBg, name: "Remove background", takes: .all),
            QuickTool(kind: .retouch, name: "Retouch", takes: .all),
            QuickTool(kind: .filters, name: "Filters", takes: .all),
            QuickTool(kind: .adjust, name: "Adjust", takes: .all),
            QuickTool(kind: .chromaKey, name: "Chroma key", takes: .all),
            // A photo only: a video is too heavy for a phone.
            QuickTool(kind: .aiRemove, name: "AI remove", takes: .photos),
        ]),
        Group(name: "Sound", tools: [
            QuickTool(kind: .textToSpeech, name: "Text to speech", takes: nil),
            QuickTool(kind: .reduceNoise, name: "Reduce noise"),
            QuickTool(kind: .enhanceVoice, name: "Enhance voice"),
            QuickTool(kind: .isolateVoice, name: "Isolate voice"),
            QuickTool(kind: .voiceChanger, name: "Voice changer"),
            QuickTool(kind: .normalize, name: "Normalize"),
        ]),
    ]
}

/// The Tools tab: every one-clip job, in groups, with the ones used last on
/// top. A tap asks for the clip, then opens it in a new project with the
/// tool ready.
struct ToolsScreen: View {
    /// Home's color, from the last project.
    let glow: UIImage?
    let open: (ProjectSummary, [PickedMedia], QuickTool?) -> Void
    /// The tool waiting for its clip.
    @State private var tool: QuickTool?
    @State private var picking = false
    @State private var failure: String?
    @State private var recent = UserDefaults.standard.stringArray(forKey: recentKey) ?? []
    /// The color stays put while the tools scroll over it.
    @State private var still = HomeScroll()

    private static let recentKey = "tools.recent"
    private static let perRow = 4

    private var recents: [QuickTool] {
        let all = QuickTool.groups.flatMap(\.tools)
        return recent.compactMap { name in all.first { $0.name == name } }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 32) {
                if let failure {
                    Text(failure)
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
                if !recents.isEmpty { section("Recent", recents) }
                ForEach(QuickTool.groups) { section($0.name, $0.tools) }
            }
            .padding(.horizontal, 16)
            .padding(.top, 16)
            .padding(.bottom, 24)
        }
        .scrollIndicators(.hidden)
        .softTitleEdge()
        .background { HomeGlow(picture: glow, height: 760, scroll: still) }
        // Behind the tab bar too, which the glow stops short of.
        .background(Palette.ink)
        .navigationTitle("Tools")
        .toolbarTitleDisplayMode(.inlineLarge)
        .mediaBrowser(
            isPresented: $picking, most: 1, kinds: tool?.takes ?? .all, trims: true,
            afterClosing: true
        ) { start(with: $0) }
    }

    private func section(_ name: String, _ tools: [QuickTool]) -> some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(name)
                .font(.headline)
                .foregroundStyle(.white)
                .accessibilityAddTraits(.isHeader)
            // Rows, not a grid: the first circle starts under the heading and
            // the last ends at the margin.
            VStack(spacing: 20) {
                ForEach(Array(stride(from: 0, to: tools.count, by: Self.perRow)), id: \.self) { first in
                    HStack(alignment: .top, spacing: 0) {
                        ForEach(0..<Self.perRow, id: \.self) { column in
                            if column > 0 { Spacer(minLength: 0) }
                            if first + column < tools.count {
                                mark(tools[first + column])
                            } else {
                                Color.clear.frame(width: ToolMark.side, height: 1)
                            }
                        }
                    }
                }
            }
        }
    }

    private func mark(_ tool: QuickTool) -> some View {
        Button { choose(tool) } label: { ToolMark(tool: tool) }
            .buttonStyle(ToolPress())
            .accessibilityHint(tool.takes == nil ? "Asks for the words" : "Asks for a clip")
    }

    private func choose(_ tool: QuickTool) {
        self.tool = tool
        if tool.takes == nil { start(with: []) } else { picking = true }
    }

    /// Make a project for the clip, in its shape, and open it.
    private func start(with items: [PickedMedia]) {
        guard let tool else { return }
        do {
            let path = try createProjectIn(root: Places.root, ratio: "original")
            failure = nil
            recent = Array(([tool.name] + recent.filter { $0 != tool.name }).prefix(Self.perRow))
            UserDefaults.standard.set(recent, forKey: Self.recentKey)
            if let made = listProjects(root: Places.root).first(where: { $0.path == path }) {
                open(made, items, tool)
            }
        } catch let EditorError.Failed(message) {
            failure = message
        } catch {
            failure = error.localizedDescription
        }
    }
}

/// A tool's mark in a circle, its name under it.
private struct ToolMark: View {
    let tool: QuickTool
    static let side: CGFloat = 64

    var body: some View {
        VStack(spacing: 8) {
            HugeIcon(tool.kind.icon, size: 26)
                .frame(width: Self.side, height: Self.side)
                .background(.white.opacity(0.12), in: Circle())
            Text(tool.name)
                .font(.caption2)
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
                // A long name reaches past its circle on both sides.
                .frame(width: 84)
                .padding(.horizontal, (Self.side - 84) / 2)
        }
        .foregroundStyle(.white)
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
    }
}

/// The mark dims while it is pressed.
private struct ToolPress: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.opacity(configuration.isPressed ? 0.5 : 1)
    }
}
