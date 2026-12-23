import SwiftUI

/// The preview filling the screen: the picture on black, a tap shows or
/// hides the controls, which are close, play, the clock and a bar to drag
/// the playhead along. Playing and seeking are the editor's own, so the
/// playhead is where it was left when this closes.
struct FullScreenPreview: View {
    let model: EditorModel
    let close: () -> Void

    @State private var controls = true
    /// The bar's time while a finger is on it.
    @State private var dragging: Double?
    @Environment(\.displayScale) private var displayScale

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            PreviewLayer(model: model, full: true)
                .aspectRatio(model.canvasAspect, contentMode: .fit)
            if controls {
                VStack {
                    HStack {
                        Button {
                            model.pause()
                            close()
                        } label: {
                            HugeIcon("close")
                                .frame(width: 44, height: 44)
                                .contentShape(Rectangle())
                        }
                        .accessibilityLabel("Exit full screen")
                        Spacer()
                    }
                    Spacer()
                    bar
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 12)
                .transition(.opacity)
            }
        }
        .contentShape(Rectangle())
        .onTapGesture { withAnimation(.easeOut(duration: 0.15)) { controls.toggle() } }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .onGeometryChange(for: CGSize.self, of: \.size) { size in
            model.showPreview(in: size, scale: displayScale, full: true)
        }
        .onDisappear { model.showPreview(in: nil, scale: displayScale, full: true) }
    }

    private var bar: some View {
        let duration = Double(max(model.durationUs, 1))
        return HStack(spacing: 12) {
            Button { model.togglePlay() } label: {
                // A miss beside a bare icon is the screen's tap, which
                // hides the controls.
                HugeIcon(model.isPlaying ? "pause" : "play", size: 24).fingerSized()
            }
            .accessibilityLabel(model.isPlaying ? "Pause" : "Play")
            Text(clock(timeUs: Int64(dragging ?? Double(model.playheadUs))))
                .font(.caption.monospacedDigit())
            Slider(
                value: Binding(
                    get: { dragging ?? Double(model.playheadUs) },
                    set: { value in
                        dragging = value
                        model.seek(Int64(value))
                    }),
                in: 0...duration
            ) { editing in
                if editing {
                    model.pause()
                } else {
                    dragging = nil
                }
            }
            .tint(.white)
            .accessibilityLabel("Playhead")
            Text(clock(timeUs: model.durationUs))
                .font(.caption.monospacedDigit())
        }
        .padding(.bottom, 8)
    }
}
