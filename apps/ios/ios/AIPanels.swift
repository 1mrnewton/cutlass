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

/// Remove flicker: Off or On on the selected video. The first time it is
/// on, the clip's copy without flicker is made, which shows here with a
/// Stop.
struct DeflickerPanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    var body: some View {
        let _ = model.edits
        let flicker = model.flickerOf(clip)
        PanelFrame(title: "Remove flicker", close: close) {
            if let flicker, flicker.madeElsewhere {
                MadeElsewhere(on: flicker.level != 0)
            } else if flicker == nil {
                OnlyVideo(what: "cleared of flicker")
            } else if let work = model.ai, work.clip == clip {
                AIProgressRow(model: model, work: work)
            } else {
                AIChoices(choices: [(Int64(0), "Off"), (1, "On")], chosen: flicker?.level) {
                    model.setDeflicker(clip, $0)
                }
            }
        }
    }
}

/// A clip whose other enhancements were made on a computer: the phone keeps
/// them and its copy, and says where they can be changed.
private struct MadeElsewhere: View {
    let on: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(on ? "On" : "Off").font(.headline).foregroundStyle(.white)
            Text("This clip's other enhancements were made on a computer and can be changed there.")
                .font(.footnote)
                .foregroundStyle(.white.opacity(0.6))
        }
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
        let video = model.flickerOf(clip) != nil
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
