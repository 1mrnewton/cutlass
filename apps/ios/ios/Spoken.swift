import Accessibility

/// What the app says of its own accord to someone using VoiceOver: a notice
/// that shows for a moment and goes is never reached by a swipe.
enum Spoken {
    #if DEBUG
    /// The words said last, for the benches: only VoiceOver hears the rest.
    static var last: String?
    #endif

    /// Say `text`. It is heard to its end, not cut short by VoiceOver
    /// reading the control just tapped.
    static func say(_ text: String) {
        #if DEBUG
        last = text
        #endif
        var words = AttributedString(text)
        words.accessibilitySpeechAnnouncementPriority = .high
        AccessibilityNotification.Announcement(words).post()
    }
}
