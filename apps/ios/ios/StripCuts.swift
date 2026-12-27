/// The cuts whose buttons show on main, whose clips are `clips`. A button on
/// an edge of the selected clip would cover that edge's grip, so it hides
/// until the clip is let go.
///
/// Main is drawn again on every finger move, so the selected clip is looked
/// for once, not once for each cut.
func shownCuts(_ cuts: [Cut], on clips: [Clip], selected: String?) -> [Cut] {
    guard let selected, let clip = clips.first(where: { $0.id == selected }) else { return cuts }
    return cuts.filter { $0.outgoingId != selected && $0.atUs != clip.startUs }
}
