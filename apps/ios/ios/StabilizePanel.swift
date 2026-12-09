import os
import SwiftUI
import UIKit

/// Hears a long job's share done on Rust's threads and hands it to the
/// main thread. A stop is kept here for Rust to read.
final class JobListener: JobProgress, @unchecked Sendable {
    private let report: @Sendable (Double) -> Void
    private let state = OSAllocatedUnfairLock(initialState: (stop: false, shown: Float(0)))

    init(report: @escaping @Sendable (Double) -> Void) {
        self.report = report
    }

    func stop() { state.withLock { $0.stop = true } }

    nonisolated func fraction(done: Float) -> Bool {
        let (stop, fresh) = state.withLock { state in
            let fresh = done - state.shown >= 0.005 || done >= 1
            if fresh { state.shown = done }
            return (state.stop, fresh)
        }
        if fresh { report(Double(done)) }
        return !stop
    }
}

extension EditorModel {
    /// The clip's Stabilize level, 0 when off; nil for a clip that is not
    /// a video.
    func stableLevel(_ clip: String) -> Int64? {
        reading("stableLevel:" + clip, or: nil) { try $0.stableLevel(clipId: clip) }
    }

    /// Steady the clip at `level`, or stop at 0. A clip not yet measured is
    /// measured off the main thread first; the level lands when it is done.
    func stabilize(_ clip: String, _ level: Int64) {
        guard let editor else { return }
        if steadying != nil {
            say("Stabilize is already working")
            return
        }
        pause()
        steadying = (clip, 0)
        let listener = JobListener { [weak self] fraction in
            Task { @MainActor in
                guard let self, let now = self.steadying else { return }
                self.steadying = (now.clip, fraction)
            }
        }
        steadyListener = listener
        UIApplication.shared.isIdleTimerDisabled = true
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try editor.stabilize(clipId: clip, level: level, progress: listener)
                try editor.save()
            }
            await MainActor.run {
                UIApplication.shared.isIdleTimerDisabled = StayAwake.always
                self.steadying = nil
                self.steadyListener = nil
                switch result {
                case .success:
                    self.reload()
                    if level > 0 { self.say("Stabilized") }
                case let .failure(error):
                    if case let EditorError.Failed(message) = error, message == "stopped" { return }
                    self.show(error)
                }
            }
        }
    }

    func stopStabilize() {
        steadyListener?.stop()
    }
}

/// Stabilize: Off, or how steady to hold the clip, from cutting the
/// picture least to steadiest. The first time a clip is steadied Rust
/// measures how its camera moved, which shows here with a Stop.
struct StabilizePanel: View {
    let model: EditorModel
    let clip: String
    let close: () -> Void

    private static let levels: [(Int64, String)] = [
        (0, "Off"), (1, "Least crop"), (2, "Recommended"), (3, "Most stable"),
    ]

    var body: some View {
        let _ = model.edits
        let level = model.stableLevel(clip)
        PanelFrame(title: "Stabilize", close: close) {
            VStack(spacing: 14) {
                if level == nil {
                    Text("Only a video clip can be steadied")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.6))
                } else if let work = model.steadying, work.clip == clip {
                    VStack(spacing: 8) {
                        Text("Measuring the camera… \(Int((work.fraction * 100).rounded()))%")
                            .font(.footnote.monospacedDigit())
                        ProgressView(value: work.fraction).tint(Palette.accent)
                        Button("Stop", role: .destructive) { model.stopStabilize() }
                            .font(.footnote.weight(.semibold))
                    }
                } else {
                    HStack(spacing: 8) {
                        ForEach(Self.levels, id: \.0) { value, name in
                            let chosen = level == value
                            Button {
                                if !chosen { model.stabilize(clip, value) }
                            } label: {
                                Text(name)
                                    .font(.footnote.weight(chosen ? .semibold : .regular))
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.8)
                                    .frame(maxWidth: .infinity, minHeight: 36)
                                    .background(
                                        chosen ? Palette.accent.opacity(0.25) : Color(white: 0.18),
                                        in: RoundedRectangle(cornerRadius: 8))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 8)
                                            .strokeBorder(chosen ? Palette.accent : .clear))
                            }
                            .accessibilityAddTraits(chosen ? .isSelected : [])
                        }
                    }
                }
            }
        }
    }
}
