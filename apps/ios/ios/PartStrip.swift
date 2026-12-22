import AVFoundation
import SwiftUI

/// The part of a video a template's clip plays. The window is as long as
/// the clip and stands still; the video's frames slide under it.
struct PartStrip: View {
    let trim: ResultTrim
    let file: String
    /// The strip was let go with the clip starting at this time of its video.
    let set: (Int64) -> Void

    /// The video's time at the window's left edge while a finger moves it,
    /// and until the edit is read back.
    @State private var sliding: Double?
    /// That time when the finger came down.
    @State private var grabbed: Double?
    @State private var frames: PartFrames

    private static let height: CGFloat = 56
    private static let tile: CGFloat = 44

    init(trim: ResultTrim, file: String, set: @escaping (Int64) -> Void) {
        self.trim = trim
        self.file = file
        self.set = set
        _frames = State(initialValue: PartFrames(file: file))
    }

    /// Points for a microsecond of the video. A video much longer than the
    /// clip gets a narrower window, so its strip is not endless.
    private var scale: CGFloat { window / CGFloat(max(trim.lengthUs, 1)) }
    private var window: CGFloat {
        let times = CGFloat(trim.mediaUs) / CGFloat(max(trim.lengthUs, 1))
        return min(max(6000 / max(times, 1), 56), 200)
    }
    private var strip: CGFloat { CGFloat(trim.mediaUs) * scale }
    private var latest: Int64 { max(trim.mediaUs - trim.lengthUs, 0) }
    private var start: Int64 { min(max(Int64((sliding ?? Double(trim.startUs)).rounded()), 0), latest) }

    var body: some View {
        VStack(spacing: 10) {
            GeometryReader { box in
                let side = (box.size.width - window) / 2
                // The frames move freely past the ends and come back.
                let left = side - CGFloat(sliding ?? Double(trim.startUs)) * scale
                ZStack(alignment: .topLeading) {
                    ForEach(shown(left, box.size.width), id: \.self) { index in
                        let x = CGFloat(index) * Self.tile
                        PartFrame(frames: frames, timeUs: Int64((x + Self.tile / 2) / scale))
                            .frame(width: min(Self.tile, strip - x), height: Self.height)
                            .clipped()
                            .offset(x: left + x)
                    }
                }
                .frame(width: box.size.width, height: Self.height, alignment: .topLeading)
                .overlay {
                    HStack(spacing: 0) {
                        Color.black.opacity(0.55)
                        RoundedRectangle(cornerRadius: 6)
                            .strokeBorder(.white, lineWidth: 3)
                            .frame(width: window)
                        Color.black.opacity(0.55)
                    }
                }
                .contentShape(Rectangle())
                .gesture(slide)
            }
            .frame(height: Self.height)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .accessibilityElement()
            .accessibilityLabel("Part of the video")
            .accessibilityValue(range)
            .accessibilityAdjustableAction { direction in
                let step: Int64 = direction == .increment ? 500_000 : -500_000
                set(min(max(trim.startUs + step, 0), latest))
            }
            Text(range)
                .font(.footnote.monospacedDigit())
                .foregroundStyle(Palette.muted)
        }
        // The edit was read back, or undone.
        .onChange(of: trim.startUs) { if grabbed == nil { sliding = nil } }
    }

    private var slide: some Gesture {
        DragGesture(minimumDistance: 2)
            .onChanged { drag in
                let from = grabbed ?? Double(start)
                grabbed = from
                sliding = from - Double(drag.translation.width / scale)
            }
            .onEnded { _ in
                grabbed = nil
                let kept = start
                withAnimation(.easeOut(duration: 0.2)) { sliding = Double(kept) }
                if kept != trim.startUs { set(kept) } else { sliding = nil }
            }
    }

    /// The frames in view, with the strip's left end at `left`.
    private func shown(_ left: CGFloat, _ width: CGFloat) -> Range<Int> {
        let count = Int((strip / Self.tile).rounded(.up))
        let first = min(max(Int((-left / Self.tile).rounded(.down)), 0), count)
        let end = min(max(Int(((width - left) / Self.tile).rounded(.up)), first), count)
        return first..<end
    }

    private var range: String {
        "\(slipClock(start)) – \(slipClock(start + trim.lengthUs)) of \(slipClock(trim.mediaUs))"
    }
}

/// One frame of the strip, read when it comes near the window.
private struct PartFrame: View {
    let frames: PartFrames
    let timeUs: Int64
    @State private var image: CGImage?

    var body: some View {
        Palette.lane
            .overlay {
                if let image {
                    Image(decorative: image, scale: 1).resizable().scaledToFill()
                }
            }
            .task(id: timeUs) { image = await frames.frame(at: timeUs) }
    }
}

/// Small frames of one video, for its strip.
@MainActor
private final class PartFrames {
    private let generator: AVAssetImageGenerator

    init(file: String) {
        generator = AVAssetImageGenerator(asset: AVURLAsset(url: URL(fileURLWithPath: file)))
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 160, height: 160)
        let near = CMTime(seconds: 0.1, preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = near
        generator.requestedTimeToleranceAfter = near
    }

    func frame(at timeUs: Int64) async -> CGImage? {
        try? await generator.image(at: CMTime(value: timeUs, timescale: 1_000_000)).image
    }
}
