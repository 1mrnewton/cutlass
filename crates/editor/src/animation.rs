//! A clip's in and out animations, as the Animation panels show them.

use cutlass_model::{
    ANIMATION_PRESETS, AnimType, AnimationPreset, Draft, TrackType, animation_preset, in_space,
    segment_animations,
};
use cutlass_session::{Micros, SegmentId};

use crate::stage::{TextSizes, stage_box};

/// One side of a clip's animations: the preset's resource id and length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipAnimation {
    pub resource_id: String,
    pub duration: Micros,
}

/// A clip's in and out animations and its length, which they share, and
/// the loop that plays the whole clip, a round each `duration`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipAnimations {
    pub enter: Option<ClipAnimation>,
    pub leave: Option<ClipAnimation>,
    pub looped: Option<ClipAnimation>,
    pub length: Micros,
    /// A title: it takes a loop and the animations that move its letters.
    pub title: bool,
    /// In 3D: it takes a loop, and the ones that turn it in space too.
    pub spaced: bool,
}

impl ClipAnimations {
    /// Whether the panel has a Loop side for the clip: it takes loops, or it
    /// has one from when it was in 3D, which plays on a flat picture too and
    /// must be there to change and take off.
    #[must_use]
    pub fn has_loop_side(&self) -> bool {
        self.title || self.spaced || self.looped.is_some()
    }

    /// [`animation_choices`] for this clip; a title's letters only with
    /// `letters`. The loop it has is always among them.
    #[must_use]
    pub fn choices(&self, kind: AnimType, letters: bool) -> Vec<&'static AnimationPreset> {
        if kind != AnimType::Loop || !self.has_loop_side() {
            return animation_choices(kind, letters, self.spaced);
        }
        let has = |preset: &AnimationPreset| {
            self.looped
                .as_ref()
                .is_some_and(|looped| looped.resource_id == preset.resource_id)
        };
        let mut offered = animation_choices(kind, letters, true);
        offered.retain(|preset| self.spaced || !preset.motion.is_for_space() || has(preset));
        offered
    }
}

/// What one side of the Animation panel offers a clip, in order after
/// None: the presets of `kind`, those that move a title's letters only on
/// a `title`, those that turn a clip in space only on one that is `spaced`,
/// and a loop only on either, as the panel shows Combo for a flat picture
/// instead.
#[must_use]
pub fn animation_choices(
    kind: AnimType,
    title: bool,
    spaced: bool,
) -> Vec<&'static AnimationPreset> {
    if !matches!(kind, AnimType::In | AnimType::Out | AnimType::Loop)
        || (kind == AnimType::Loop && !title && !spaced)
    {
        return Vec::new();
    }
    ANIMATION_PRESETS
        .iter()
        .filter(|preset| preset.kind == kind)
        .filter(|preset| title || !preset.motion.is_for_text())
        .filter(|preset| spaced || !preset.motion.is_for_space())
        .collect()
}

/// The animations the panel can show for `segment_id`, or `None` when the
/// clip is not a picture or title on the canvas. One the panel does not
/// offer, such as a package from the reference editor, reads as none.
#[must_use]
pub fn clip_animations(
    draft: &Draft,
    segment_id: &SegmentId,
    sizes: &dyn TextSizes,
) -> Option<ClipAnimations> {
    let (segment, title) = draft.tracks.iter().find_map(|track| {
        track
            .segments
            .iter()
            .find(|segment| &segment.id == segment_id)
            .map(|segment| (segment, track.kind == TrackType::Text))
    })?;
    stage_box(draft, segment_id, segment.target.start, sizes)?;
    let side = |kind: AnimType| {
        segment_animations(draft, segment)?
            .animations
            .iter()
            .filter(|animation| animation_preset(animation).is_some_and(|p| p.kind == kind))
            .find_map(|animation| {
                Some(ClipAnimation {
                    resource_id: animation.resource_id.clone(),
                    duration: animation.duration?,
                })
            })
    };
    Some(ClipAnimations {
        enter: side(AnimType::In),
        leave: side(AnimType::Out),
        looped: side(AnimType::Loop),
        length: segment.target.duration,
        title,
        spaced: in_space(draft, segment),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_alone_gets_loops_and_letters() {
        let letters =
            |presets: &[&AnimationPreset]| presets.iter().any(|preset| preset.motion.is_for_text());
        let picture_in = animation_choices(AnimType::In, false, false);
        let title_in = animation_choices(AnimType::In, true, false);
        assert!(!picture_in.is_empty() && !letters(&picture_in));
        assert!(letters(&title_in) && title_in.len() > picture_in.len());
        assert!(animation_choices(AnimType::Loop, false, false).is_empty());
        let loops = animation_choices(AnimType::Loop, true, false);
        assert!(!loops.is_empty());
        assert!(loops.iter().all(|preset| preset.kind == AnimType::Loop));
        assert!(animation_choices(AnimType::Caption, true, true).is_empty());
        // A title can be written on and off; a picture has no letters to.
        let named = |kind, title, name| {
            animation_choices(kind, title, false)
                .iter()
                .any(|preset| preset.name == name)
        };
        assert!(named(AnimType::In, true, "Write On"));
        assert!(named(AnimType::Out, true, "Write Off"));
        assert!(!named(AnimType::In, false, "Write On"));
        // Nor does it streak.
        assert!(named(AnimType::Out, true, "Streak Left"));
        assert!(!named(AnimType::Out, false, "Streak Left"));
    }

    #[test]
    fn a_flat_clip_with_a_loop_keeps_the_loop_side_until_it_is_off() {
        let clip = |looped: Option<&str>| ClipAnimations {
            enter: None,
            leave: None,
            looped: looped.map(|id| ClipAnimation {
                resource_id: id.to_owned(),
                duration: Micros(1_000_000),
            }),
            length: Micros(4_000_000),
            title: false,
            spaced: false,
        };
        let names = |clip: &ClipAnimations| -> Vec<&str> {
            let choices = clip.choices(AnimType::Loop, false);
            choices.iter().map(|preset| preset.name).collect()
        };
        let none = clip(None);
        assert!(!none.has_loop_side() && names(&none).is_empty());
        let swing = clip(Some("cutlass-anim-loop-swing"));
        assert!(swing.has_loop_side() && names(&swing).contains(&"Swing"));
        // One that turns it in space shows only on the clip that has it.
        assert!(!names(&swing).contains(&"Turntable"));
        let turntable = clip(Some("cutlass-anim-loop-turntable"));
        assert!(names(&turntable).contains(&"Turntable"));
    }

    #[test]
    fn a_clip_in_3d_gets_loops_and_alone_a_turntable() {
        let loops = |title, spaced| -> Vec<&str> {
            animation_choices(AnimType::Loop, title, spaced)
                .iter()
                .map(|preset| preset.name)
                .collect()
        };
        assert!(!loops(true, false).contains(&"Turntable"));
        for title in [false, true] {
            let offered = loops(title, true);
            assert!(offered.contains(&"Turntable") && offered.contains(&"Float"));
        }
        // Its ins and outs are any picture's.
        assert_eq!(
            animation_choices(AnimType::In, false, true),
            animation_choices(AnimType::In, false, false)
        );
    }
}
