import os
import SwiftUI
import UIKit

/// What an AI tool is doing now: which tool, on which clip, the step Rust
/// named and how far it is.
struct AIWork: Equatable {
    var tool: String
    var clip: String
    var stage: String
    var fraction: Double?
}

/// A model the tool waiting needs, asked about before it downloads.
struct AIAsk: Equatable {
    var model: AiModelKind
    var question: String
}

/// Hears an AI job's or download's steps and share on Rust's threads, and
/// hands them to the main thread. A stop is kept here for Rust to read.
final class AIListener: AiProgress, @unchecked Sendable {
    private let report: @Sendable (String?, Double?) -> Void
    private let state = OSAllocatedUnfairLock(initialState: (stop: false, shown: Float(-1)))

    init(report: @escaping @Sendable (String?, Double?) -> Void) {
        self.report = report
    }

    var stopped: Bool { state.withLock { $0.stop } }

    func stop() { state.withLock { $0.stop = true } }

    nonisolated func stage(text: String) {
        state.withLock { $0.shown = -1 }
        report(text, nil)
    }

    nonisolated func fraction(done: Float) -> Bool {
        let (stop, fresh) = state.withLock { state in
            let fresh = done - state.shown >= 0.005 || done >= 1
            if fresh { state.shown = done }
            return (state.stop, fresh)
        }
        if fresh { report(nil, Double(done)) }
        return !stop
    }
}

/// This phone and its system version, as the GPU check keys its answer.
enum AIDevice {
    static var name: String {
        var system = utsname()
        uname(&system)
        let machine = withUnsafeBytes(of: &system.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
        return "\(machine) iOS \(UIDevice.current.systemVersion)"
    }
}

extension EditorModel {
    /// Run an AI tool on `clip`: download the models in `needs` first,
    /// asking before each, then run `work` off the main thread with the
    /// banner showing its steps and a Stop. `done` hears what `work`
    /// returned once it landed.
    func runAI(
        _ tool: String,
        clip: String,
        needs: [AiModelKind],
        work: @escaping @Sendable (Editor, AIListener) throws -> Int64,
        done: @escaping (Int64) -> Void = { _ in }
    ) {
        guard let editor else { return }
        if let now = ai {
            say("\(now.tool) is still working")
            return
        }
        pause()
        let root = Places.root
        if let missing = needs.first(where: { !aiModelReady(root: root, model: $0) }) {
            aiAsk = AIAsk(model: missing, question: aiModelQuestion(model: missing))
            aiWaiting = { [weak self] in
                self?.runAI(tool, clip: clip, needs: needs, work: work, done: done)
            }
            return
        }
        ai = AIWork(tool: tool, clip: clip, stage: "Starting")
        let listener = makeAIListener()
        aiListener = listener
        UIApplication.shared.isIdleTimerDisabled = true
        let started = ContinuousClock.now
        Task.detached(priority: .userInitiated) {
            let result = Result {
                let answer = try work(editor, listener)
                try editor.save()
                return answer
            }
            await MainActor.run {
                UIApplication.shared.isIdleTimerDisabled = StayAwake.always
                self.ai = nil
                self.aiListener = nil
                self.aiTook = (tool, ContinuousClock.now - started, result.isSuccess)
                switch result {
                case let .success(answer):
                    self.reload()
                    done(answer)
                case let .failure(error):
                    if listener.stopped { return }
                    self.show(error)
                }
            }
        }
    }

    /// Download the model asked about, then run the tool that waited.
    func acceptAIModel() {
        guard let ask = aiAsk else { return }
        aiAsk = nil
        let then = aiWaiting
        aiWaiting = nil
        ai = AIWork(tool: "Download", clip: "", stage: "Downloading", fraction: 0)
        let listener = makeAIListener()
        aiListener = listener
        let root = Places.root
        Task.detached(priority: .userInitiated) {
            let result = Result { try downloadAiModel(root: root, model: ask.model, progress: listener) }
            await MainActor.run {
                self.ai = nil
                self.aiListener = nil
                switch result {
                case .success: then?()
                case let .failure(error):
                    if listener.stopped {
                        self.say("Download stopped. It goes on from here next time.")
                    } else {
                        self.show(error)
                    }
                }
            }
        }
    }

    func declineAIModel() {
        aiAsk = nil
        aiWaiting = nil
    }

    /// Stop the AI job or download under way; a stopped job changes nothing.
    func stopAI() {
        aiListener?.stop()
    }

    private func makeAIListener() -> AIListener {
        AIListener { [weak self] stage, fraction in
            Task { @MainActor in
                guard let self, var now = self.ai else { return }
                if let stage { now.stage = stage; now.fraction = nil }
                if let fraction { now.fraction = fraction }
                self.ai = now
            }
        }
    }

    // MARK: The tools

    /// The clip's copy levels; nil for a clip that is not a video.
    func copyLevels(_ clip: String) -> CopyLevels? {
        reading("copyLevels:" + clip, or: nil) { try $0.copyLevels(clipId: clip) }
    }

    /// Set the clip's Enhance quality, Reduce image noise, Remove flicker or
    /// Optical flow level, making its copy first when the project lacks it.
    func setCopyLevel(_ clip: String, _ tool: CopyTool, _ level: Int64) {
        let needs = level > 0 ? [copyToolModel(tool: tool)].compactMap { $0 } : []
        runAI(copyToolName(tool), clip: clip, needs: needs) { editor, listener in
            try editor.setCopyLevel(clipId: clip, tool: tool, level: level, progress: listener)
            return 0
        }
    }

    func copyToolName(_ tool: CopyTool) -> String {
        switch tool {
        case .enhance: "Enhance quality"
        case .denoise: "Reduce image noise"
        case .deflicker: "Remove flicker"
        case .interpolate: "Optical flow"
        }
    }

    /// The clip's light; nil when it is not relit.
    func relightOf(_ clip: String) -> ClipRelight? {
        reading("relight:" + clip, or: nil) { try $0.relightOf(clipId: clip) }
    }

    /// Light the clip with `preset` at `strength`, or turn it off with "".
    func relight(_ clip: String, _ preset: String, _ strength: Double) {
        runAI("Relight", clip: clip, needs: preset.isEmpty ? [] : [.depth]) { editor, listener in
            try editor.relight(
                clipId: clip, preset: preset, strength: strength, color: "", angle: 135,
                progress: listener)
            return 0
        }
    }

    /// The clip's Auto reframe; nil when it is off.
    func reframeOf(_ clip: String) -> ClipReframe? {
        reading("reframe:" + clip, or: nil) { try $0.reframeOf(clipId: clip) }
    }

    /// Cut the clip to `ratio` around its subject, or stop with "".
    func reframe(_ clip: String, _ ratio: String, stability: Int64 = 2, speed: Int64 = 2) {
        runAI("Auto reframe", clip: clip, needs: ratio.isEmpty ? [] : [.depth]) { editor, listener in
            try editor.reframe(
                clipId: clip, ratio: ratio, stability: stability, speed: speed, progress: listener)
            return 0
        }
    }

    /// Find the selected sound's beats and mark them.
    func autoBeats() {
        guard let clip = selectedClip else {
            say("Select a sound first")
            return
        }
        runAI("Auto beats", clip: clip, needs: [.beats]) { editor, listener in
            try editor.autoBeats(clipId: clip, progress: listener)
        } done: { [weak self] marked in
            self?.say(
                marked == 0 ? "No new beats were found"
                    : "Marked \(marked) beat\(marked == 1 ? "" : "s")")
        }
    }
}

private extension Result {
    var isSuccess: Bool {
        if case .success = self { return true }
        return false
    }
}

/// What an AI tool or a model's download is doing, with its share and a
/// Stop.
struct AIBanner: View {
    let model: EditorModel

    var body: some View {
        if let work = model.ai {
            HStack(spacing: 10) {
                ProgressView().tint(.black).controlSize(.small)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title(work))
                        .font(.footnote.weight(.medium))
                        .lineLimit(1)
                    if let fraction = work.fraction {
                        ProgressView(value: fraction).tint(Palette.accent)
                            .frame(width: 160)
                    }
                }
                Button("Stop") { model.stopAI() }
                    .font(.footnote.weight(.semibold))
            }
            .foregroundStyle(.black)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.white, in: Capsule())
            .padding(.top, 8)
            .transition(.move(edge: .top).combined(with: .opacity))
            .accessibilityElement(children: .combine)
        }
    }

    private func title(_ work: AIWork) -> String {
        let percent = work.fraction.map { " \(Int(($0 * 100).rounded()))%" } ?? ""
        if work.tool == "Download" { return "Downloading the model" + percent }
        return "\(work.tool): \(work.stage)" + percent
    }
}

/// The download question for the model an AI tool waits for.
struct AIModelAlert: ViewModifier {
    let model: EditorModel

    func body(content: Content) -> some View {
        content.alert("Download the model?", isPresented: Binding(
            get: { model.aiAsk != nil },
            set: { if !$0 { model.declineAIModel() } }
        )) {
            Button("Download") { model.acceptAIModel() }
            Button("Not now", role: .cancel) { model.declineAIModel() }
        } message: {
            Text(model.aiAsk?.question ?? "")
        }
    }
}
