import SwiftUI

/// How far a video has played, as a slim line without a knob. A finger
/// anywhere on it moves the playhead there, and the line thickens under it.
struct PlayLine: View {
    let timeUs: Int64
    let durationUs: Int64
    /// The time under the finger, and nil once it is lifted.
    @Binding var dragging: Double?
    let seek: (Int64) -> Void
    /// A finger came down.
    var began: () -> Void = {}

    var body: some View {
        let length = Double(max(durationUs, 1))
        let time = min(max(dragging ?? Double(timeUs), 0), length)
        GeometryReader { box in
            ZStack(alignment: .leading) {
                Rectangle().fill(.white.opacity(0.3))
                Rectangle().fill(.white).frame(width: box.size.width * time / length)
            }
            .frame(height: dragging == nil ? 4 : 10)
            .clipShape(Capsule())
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { drag in
                        if dragging == nil { began() }
                        let at = min(max(drag.location.x / max(box.size.width, 1), 0), 1) * length
                        dragging = at
                        seek(Int64(at))
                    }
                    .onEnded { _ in dragging = nil })
        }
        .frame(height: 44)
        .animation(.easeOut(duration: 0.15), value: dragging == nil)
        // VoiceOver reads the time, and a swipe up or down moves a tenth.
        .accessibilityElement()
        .accessibilityLabel("Playhead")
        .accessibilityValue(clock(timeUs: Int64(time)))
        .accessibilityAdjustableAction { way in
            let step = way == .increment ? length / 10 : -length / 10
            began()
            seek(Int64(min(max(time + step, 0), length)))
        }
    }
}
