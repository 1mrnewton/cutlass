import AVFAudio

/// Hears when the sound is taken away while something plays.
///
/// A call, an alarm or another app interrupts the audio session, and iOS
/// stops the output: the picture would go on in silence. Headphones that
/// are pulled out or go out of reach move the sound to the speaker, for
/// everyone near to hear, and Apple asks a player to pause then. A new
/// device, such as headphones put in, does not stop play.
///
/// Play does not start again by itself when a call ends: the person left
/// the project, and it waits where it was.
final class SoundWatch {
    private var watching: [NSObjectProtocol] = []

    init(lost: @escaping @MainActor () -> Void) {
        let center = NotificationCenter.default
        let session = AVAudioSession.sharedInstance()
        watching = [
            center.addObserver(
                forName: AVAudioSession.interruptionNotification, object: session, queue: .main
            ) { note in
                let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
                guard type == AVAudioSession.InterruptionType.began.rawValue else { return }
                MainActor.assumeIsolated { lost() }
            },
            center.addObserver(
                forName: AVAudioSession.routeChangeNotification, object: session, queue: .main
            ) { note in
                let reason = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
                guard reason == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue
                else { return }
                MainActor.assumeIsolated { lost() }
            },
        ]
    }

    /// Play stopped: stop listening.
    func end() {
        watching.forEach(NotificationCenter.default.removeObserver)
        watching = []
    }
}
