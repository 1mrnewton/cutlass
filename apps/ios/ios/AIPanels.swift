import SwiftUI

/// A row of choices, one picked, as Stabilize lays them out.
struct AIChoices<Value: Hashable>: View {
    let choices: [(Value, String)]
    let chosen: Value?
    let pick: (Value) -> Void

    var body: some View {
        HStack(spacing: 8) {
            ForEach(choices, id: \.0) { value, name in
                let on = chosen == value
                Button {
                    if !on { pick(value) }
                } label: {
                    Text(name)
                        .font(.footnote.weight(on ? .semibold : .regular))
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                        .frame(maxWidth: .infinity, minHeight: 34)
                        .background(
                            on ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                            in: RoundedRectangle(cornerRadius: 8))
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .strokeBorder(on ? Palette.accent : .clear))
                }
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }
    }
}

/// A job under way on this clip, in a panel: its step, share and Stop.
struct AIProgressRow: View {
    let model: EditorModel
    let work: AIWork

    var body: some View {
        VStack(spacing: 8) {
            Text(work.stage + (work.fraction.map { " \(Int(($0 * 100).rounded()))%" } ?? "…"))
                .font(.footnote.monospacedDigit())
            if let fraction = work.fraction {
                ProgressView(value: fraction).tint(Palette.accent)
            } else {
                ProgressView().tint(Palette.accent)
            }
            Button("Stop", role: .destructive) { model.stopAI() }
                .font(.footnote.weight(.semibold))
        }
    }
}

/// Said in a panel when the selected clip cannot take the tool.
private struct OnlyVideo: View {
    let what: String

    var body: some View {
        Text("Only a video clip can be \(what)")
            .font(.footnote)
            .foregroundStyle(.white.opacity(0.6))
    }
}

/// Enhance: Enhance quality, Reduce image noise, Remove flicker and Optical
/// flow on the selected video. A level whose copy the project lacks makes
/// it first, which shows here with a Stop.
struct EnhancePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    private static let rows: [(CopyTool, String, [(Int64, String)])] = [
        (.enhance, "Enhance quality", [(0, "Off"), (1, "HD"), (2, "UHD")]),
        (.denoise, "Reduce image noise", [(0, "Off"), (1, "Weak"), (2, "Strong")]),
        (.deflicker, "Remove flicker", [(0, "Off"), (1, "On")]),
        (.interpolate, "Optical flow", [(0, "Off"), (30, "30 fps"), (50, "50 fps"), (60, "60 fps")]),
    ]

    var body: some View {
        let _ = model.edits
        let levels = model.copyLevels(clip)
        PanelFrame(title: "Enhance", close: close) {
            if levels == nil {
                OnlyVideo(what: "enhanced")
            } else if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else if let levels {
                VStack(alignment: .leading, spacing: 10) {
                    ForEach(Self.rows, id: \.1) { tool, name, choices in
                        Text(name).font(.caption).foregroundStyle(.white.opacity(0.7))
                        AIChoices(choices: choices, chosen: level(levels, tool)) {
                            model.setCopyLevel(clip, tool, $0)
                        }
                    }
                }
            }
        }
    }

    private func level(_ levels: CopyLevels, _ tool: CopyTool) -> Int64 {
        switch tool {
        case .enhance: levels.enhance
        case .denoise: levels.denoise
        case .deflicker: levels.deflicker
        case .interpolate: levels.interpolate
        }
    }
}

/// Relight: a light from the clip's guessed depth, and its strength. The
/// first light on a clip guesses its depth, which shows here with a Stop.
struct RelightPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void
    @State private var strength = 0.8

    private static let presets = relightPresets()

    var body: some View {
        let _ = model.edits
        let light = model.relightOf(clip)
        let video = model.copyLevels(clip) != nil
        PanelFrame(title: "Relight", close: close) {
            if !video {
                OnlyVideo(what: "relit")
            } else if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else {
                VStack(spacing: 12) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            preset("", "None", light == nil)
                            ForEach(Self.presets, id: \.id) { item in
                                preset(item.id, item.name, light?.preset == item.id)
                            }
                        }
                    }
                    if let light {
                        HStack {
                            Text("Strength").font(.caption)
                            Slider(value: $strength, in: 0...1) { editing in
                                if !editing { model.relight(clip, light.preset, strength) }
                            }
                            .tint(Palette.accent)
                        }
                        .onAppear { strength = light.strength }
                    }
                }
            }
        }
    }

    private func preset(_ id: String, _ name: String, _ on: Bool) -> some View {
        Button {
            if !on { model.relight(clip, id, strength) }
        } label: {
            Text(name)
                .font(.footnote.weight(on ? .semibold : .regular))
                .padding(.horizontal, 12)
                .frame(minHeight: 34)
                .background(
                    on ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                    in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(on ? Palette.accent : .clear))
        }
        .accessibilityAddTraits(on ? .isSelected : [])
    }
}

/// Auto reframe: a shape the clip is cut to around its subject. The first
/// shape on a clip finds its subject, which shows here with a Stop.
struct ReframePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    private static let ratios: [(String, String)] =
        [("", "Off")] + reframeRatios().filter { $0 != "original" }.map { ($0, $0) }

    var body: some View {
        let _ = model.edits
        let reframe = model.reframeOf(clip)
        let video = model.copyLevels(clip) != nil
        PanelFrame(title: "Auto reframe", close: close) {
            if !video {
                OnlyVideo(what: "reframed")
            } else if let work = model.ai, work.clip == clip || work.tool == "Download" {
                AIProgressRow(model: model, work: work)
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        AIChoices(choices: Self.ratios, chosen: reframe?.ratio ?? "") {
                            model.reframe(clip, $0)
                        }
                        .frame(minWidth: CGFloat(Self.ratios.count) * 62)
                    }
                    if let reframe {
                        Text("Camera").font(.caption).foregroundStyle(.white.opacity(0.7))
                        AIChoices(
                            choices: [(Int64(1), "Flexible"), (2, "Default"), (3, "Stable")],
                            chosen: reframe.stability
                        ) { model.reframe(clip, reframe.ratio, stability: $0, speed: reframe.speed) }
                    }
                }
            }
        }
    }
}
