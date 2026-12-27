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
///
/// A job that draws with the GPU and keeps what it drew runs inside
/// [`drawing`]: Rust asks after each frame whether to go on, so that is
/// where it waits while the app is not in front ([`Front`]).
final class AIListener: AiProgress, @unchecked Sendable {
    private let report: @Sendable (String?, Double?) -> Void
    private let state = OSAllocatedUnfairLock(
        initialState: (stop: false, shown: Float(-1), began: Int?.none, left: false))

    init(report: @escaping @Sendable (String?, Double?) -> Void) {
        self.report = report
    }

    nonisolated var stopped: Bool { state.withLock { $0.stop } }

    nonisolated func stop() { state.withLock { $0.stop = true } }

    /// Run `work`, which draws with the GPU and keeps what it drew, such
    /// as a matte. It starts once the app is in front, and each
    /// [`fraction`] it asks waits while the app is not. When the app went
    /// to the background in the middle of a frame, the work is stopped and
    /// this throws [`Front.Left`]: what was drawn then may be wrong, and
    /// Rust keeps nothing of a job that was told to stop.
    nonisolated func drawing<T>(_ work: () throws -> T) throws -> T {
        let front = Front.shared
        guard let began = front.begin(stopped: { self.state.withLock { $0.stop } }) else {
            throw CancellationError()
        }
        state.withLock { $0.began = began }
        defer {
            state.withLock { $0.began = nil }
            front.end()
        }
        do {
            return try work()
        } catch {
            if state.withLock({ $0.left && !$0.stop }) { throw Front.Left() }
            throw error
        }
    }

    nonisolated func stage(text: String) {
        state.withLock { $0.shown = -1 }
        report(text, nil)
    }

    nonisolated func fraction(done: Float) -> Bool {
        let (stop, fresh, began) = state.withLock { state in
            let fresh = done - state.shown >= 0.005 || done >= 1
            if fresh { state.shown = done }
            return (state.stop, fresh, state.began)
        }
        if fresh { report(nil, Double(done)) }
        guard !stop else { return false }
        guard let began else { return true }
        let front = Front.shared
        // The app went to the background while a frame was being drawn.
        // Looked at before waiting as well as after: the app may be closed
        // while it waits, and Rust must have heard the no by then, so that
        // nothing of the frame is in the project when it opens again.
        let spoiled = {
            guard front.spoils != began else { return false }
            self.state.withLock { $0.left = true }
            return true
        }
        if spoiled() { return false }
        guard front.pass(stopped: { self.state.withLock { $0.stop } }) else { return false }
        return !spoiled()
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
        StayAwake.keep(self.job("ai"), true)
        let started = ContinuousClock.now
        Task.detached(priority: .userInitiated) {
            let result = Result {
                let answer = try work(editor, listener)
                try editor.save()
                return answer
            }
            await MainActor.run {
                StayAwake.keep(self.job("ai"), false)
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
        LongDownload.begin(self.job("models"), "Downloading the model") { listener.stop() }
        let root = Places.root
        Task.detached(priority: .userInitiated) {
            let result = Result {
                try LongDownload.fetch { try downloadAiModel(root: root, model: ask.model, progress: listener) }
            }
            await LongDownload.end(self.job("models"), done: result.isSuccess)
            await LongDownload.onScreen()
            await MainActor.run {
                self.ai = nil
                self.aiListener = nil
                switch result {
                case .success: if let then { self.onceFree(then) }
                case let .failure(error):
                    if listener.stopped {
                        self.say(LongDownload.stopped)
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

    func makeAIListener() -> AIListener {
        AIListener { [weak self] stage, fraction in
            Task { @MainActor in
                guard let self, var now = self.ai else { return }
                if let stage { now.stage = stage; now.fraction = nil }
                if let fraction {
                    now.fraction = fraction
                    LongDownload.progress(self.job("models"), fraction)
                }
                self.ai = now
            }
        }
    }

    // MARK: The tools

    /// The clip's Remove flicker: its level, 0 or 1, and whether its other
    /// enhancements were made on a computer; nil for a clip that is not a
    /// video.
    func flickerOf(_ clip: String) -> ClipFlicker? {
        reading("flicker:" + clip, or: nil) { try $0.flickerOf(clipId: clip) }
    }

    /// Turn Remove flicker on (1) or off (0), making the clip's copy first
    /// when the project lacks it.
    func setDeflicker(_ clip: String, _ level: Int64) {
        runAI("Remove flicker", clip: clip, needs: []) { editor, listener in
            try editor.setDeflicker(clipId: clip, level: level, progress: listener)
            return 0
        }
    }

    /// The clip's Auto reframe; nil when it is off.
    func reframeOf(_ clip: String) -> ClipReframe? {
        reading("reframe:" + clip, or: nil) { try $0.reframeOf(clipId: clip) }
    }

    /// Cut the clip to `ratio` around its subject, or stop with "".
    func reframe(_ clip: String, _ ratio: String, stability: Int64 = 2, speed: Int64 = 2) {
        Front.shared.watch()
        runAI("Auto reframe", clip: clip, needs: ratio.isEmpty ? [] : [.depth]) { editor, listener in
            // Where the subject is found is kept in the project and used
            // from then on: it is not looked for while the app is away.
            try listener.drawing {
                try editor.reframe(
                    clipId: clip, ratio: ratio, stability: stability, speed: speed, progress: listener)
            }
            return 0
        }
    }

    /// Find the selected sound's beats and mark them.
    func autoBeats() {
        guard let clip = selectedClip else {
            say("Select a sound first")
            return
        }
        Front.shared.watch()
        runAI("Auto beats", clip: clip, needs: [.beats]) { editor, listener in
            // The beats heard are marked on the clip: not while away.
            try listener.drawing { try editor.autoBeats(clipId: clip, progress: listener) }
        } done: { [weak self] marked in
            self?.say(
                marked == 0 ? "No new beats were found"
                    : "Marked \(marked) beat\(marked == 1 ? "" : "s")")
        }
    }
}

extension Result {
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
                        ProgressView(value: fraction).tint(.black)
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
            Button(Connection.now.download) { model.acceptAIModel() }
            Button("Not now", role: .cancel) { model.declineAIModel() }
        } message: {
            Text(Connection.now.asking(model.aiAsk?.question ?? ""))
        }
    }
}
