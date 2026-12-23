import SwiftUI

/// A tool panel over the tool bar: a title, the control, and a check that
/// closes it. A value is sent once the finger lifts, so one drag is one
/// undo step.
struct PanelFrame<Content: View>: View {
    let title: String
    let close: () -> Void
    @ViewBuilder let content: Content
    @Environment(\.panelBeside) private var beside

    var body: some View {
        VStack(spacing: 14) {
            ZStack {
                Text(title).font(.subheadline.weight(.semibold))
                HStack {
                    Spacer()
                    Button(action: close) {
                        HugeIcon("done", size: 20)
                            .frame(width: 40, height: 32)
                            .contentShape(Rectangle())
                    }
                    .accessibilityLabel("Done")
                }
            }
            if beside {
                ScrollView {
                    VStack(spacing: 14) { content }
                }
                .scrollBounceBehavior(.basedOnSize)
            } else {
                content
            }
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16)
        .padding(.top, 10)
        .padding(.bottom, 16)
        .background(Color(white: 0.11))
    }
}

/// Clip gain from silence to 1000%, unity in the middle of the slider.
struct VolumePanel: View {
    let model: EditorModel
    let clip: Clip
    let close: () -> Void
    @State private var position: Double

    init(model: EditorModel, clip: Clip, close: @escaping () -> Void) {
        self.model = model
        self.clip = clip
        self.close = close
        _position = State(initialValue: volumePosition(volume: clip.volume))
    }

    var body: some View {
        PanelFrame(title: "Volume", close: close) {
            HStack(spacing: 12) {
                Text("0").font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.5))
                Slider(value: $position, in: 0...1) { editing in
                    if !editing { model.setVolume(clip.id, volumeAt(position: position)) }
                }
                .tint(Palette.accent)
                .accessibilityLabel("Volume")
                .accessibilityValue(percent)
                Text("1000").font(.caption.monospacedDigit()).foregroundStyle(.white.opacity(0.5))
            }
            Text(percent)
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.white.opacity(0.75))
        }
        .onChange(of: clip.volume) { _, volume in position = volumePosition(volume: volume) }
    }

    private var percent: String {
        "\(Int((volumeAt(position: position) * 100).rounded()))%"
    }
}

