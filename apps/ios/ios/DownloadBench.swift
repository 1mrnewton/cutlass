#if DEBUG
import SwiftUI

/// A check that a model's download keeps the screen on, for Debug builds
/// only.
///
/// Launched with `-cutlassBenchDownload <project name>`, the app opens that
/// project, starts each of the four model downloads, reads whether the
/// screen is kept on, and stops it at once. It prints
/// `BENCH download PASS` or `FAIL` and quits. That a download goes on in
/// the background only a phone can show: the simulator has no
/// `BGTaskScheduler` and never suspends the app.
@MainActor
enum DownloadBench {
    nonisolated static let project: String? = {
        let arguments = ProcessInfo.processInfo.arguments
        guard let at = arguments.firstIndex(of: "-cutlassBenchDownload"), at + 1 < arguments.count
        else { return nil }
        return arguments[at + 1]
    }()

    static func summary() -> ProjectSummary? {
        guard let name = project else { return nil }
        return listProjects(root: Places.root).first { $0.name == name }
    }

    static func run(_ model: EditorModel) async {
        while model.isOpening { try? await Task.sleep(for: .milliseconds(50)) }
        let clip = model.lanes.first?.clips.first?.id ?? ""
        var passed = true
        func check(_ name: String, _ start: () -> Void, stop: () -> Void, busy: () -> Bool) async {
            start()
            let on = UIApplication.shared.isIdleTimerDisabled
            stop()
            while busy() { try? await Task.sleep(for: .milliseconds(50)) }
            let after = UIApplication.shared.isIdleTimerDisabled
            print("BENCH download \(name): screen kept on \(on), after it \(after)")
            if !on || after { passed = false }
        }
        await check("speech", {
            model.speechClip = clip
            model.acceptSpeechModel()
        }, stop: model.stopSpeech, busy: { model.speech != nil })
        await check("ai", {
            model.aiAsk = AIAsk(model: .depth, question: "")
            model.acceptAIModel()
        }, stop: model.stopAI, busy: { model.ai != nil })
        await check("picks", {
            model.picks.ask = PicksAsk(feature: .autoRemoval, question: "", then: {})
            model.acceptPickModels()
        }, stop: model.stopAI, busy: { model.ai != nil })
        await check("voices", {
            model.voiceAsk = VoiceAsk(question: "", job: .sample)
            model.acceptVoiceModel()
        }, stop: model.stopVoice, busy: { model.voiceWork != nil })

        print(passed ? "BENCH download PASS" : "BENCH download FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }
}
#endif
