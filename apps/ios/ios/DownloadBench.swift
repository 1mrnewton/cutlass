#if DEBUG
import SwiftUI

/// A check that a model's download keeps the screen on, for Debug builds
/// only.
///
/// Launched with `-cutlassBenchDownload <project name>`, the app opens that
/// project, starts each of the four model downloads, reads whether the
/// screen is kept on, and stops it at once. Then it starts one on Wi-Fi and
/// takes the phone to mobile data, which must stop it with the reason, and
/// reads what the questions say on each connection. It prints
/// `BENCH download PASS` or `FAIL` and quits. With `-cutlassAskOnly` it
/// only opens a question and leaves it there, to look at with
/// `-cutlassConnection low`. That a download goes on in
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
        if ProcessInfo.processInfo.arguments.contains("-cutlassAskOnly") {
            model.aiAsk = AIAsk(model: .depth, question: aiModelQuestion(model: .depth))
            return
        }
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

        func expect(_ holds: Bool, _ what: String) {
            print("BENCH download \(holds ? "ok" : "NOT"): \(what)")
            if !holds { passed = false }
        }
        let connection = Connection.now
        let mobile = Connection.Cost(metered: true, cellular: true)
        let low = Connection.Cost(low: true)
        connection.pretend(.init())
        expect(connection.asking("Get it?") == "Get it?" && connection.download == "Download", "Wi-Fi asks as before")
        /// Start a download on `from`, go over to `to`, and say whether it
        /// was stopped by that.
        func moved(_ from: Connection.Cost, _ to: Connection.Cost) async -> Bool {
            connection.pretend(from)
            model.aiAsk = AIAsk(model: .depth, question: "")
            model.acceptAIModel()
            try? await Task.sleep(for: .milliseconds(200))
            connection.pretend(to)
            let stopped = LongDownload.held != nil
            if !stopped { model.stopAI() }
            // Stopped by the connection, it ends without being told to.
            let deadline = Date.now + 20
            while model.ai != nil, .now < deadline { try? await Task.sleep(for: .milliseconds(50)) }
            return stopped && model.ai == nil
        }
        expect(await moved(.init(), mobile), "Wi-Fi to mobile data stops a download")
        expect(model.notice?.text.contains("You are on mobile data now") == true, "and says so: \(model.notice?.text ?? "nothing")")
        expect(connection.asking("Get it?").contains("You are on mobile data"), "the question names mobile data")
        expect(await moved(mobile, low), "going over to Low Data Mode stops one")
        expect(connection.download == "Download anyway", "Low Data Mode wants a yes of its own")
        expect(await !moved(mobile, .init()), "one agreed to on mobile data goes on over Wi-Fi")

        print(passed ? "BENCH download PASS" : "BENCH download FAIL")
        print("BENCH DONE")
        exit(passed ? 0 : 1)
    }
}
#endif
