import SwiftUI

/// iOS warns an app before it closes it for the memory it holds, and closes
/// the largest apps in the background first. What an open project can make
/// again is given back then.
extension EditorModel {
    /// Give back the preview's open clips, the filmstrips' pictures in Rust,
    /// the voice model and the selection model. What is on screen stays, and
    /// each is opened or loaded again when next needed. Rust keeps what is in
    /// use: the clips of a project that plays, a model at work.
    func giveMemoryBack() {
        releaseVoiceModel()
        // An export has the editor to itself, and closed the clips.
        ask({ try $0.releaseMemory() }) { [weak self] _ in
            // Rust dropped the pictures it said were ready: read them again.
            guard let self, !isInBackground else { return }
            readStripAgain()
        }
        DispatchQueue.global(qos: .userInitiated).async { releaseSelectModel() }
    }

    /// Hear the system's memory warnings until this model goes.
    func hearMemoryWarnings() {
        NotificationCenter.default.addObserver(
            self, selector: #selector(memoryWarned),
            name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
    }

    @objc private func memoryWarned() {
        logWarning(message: "the system asked for memory")
        giveMemoryBack()
    }
}
