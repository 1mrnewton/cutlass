//! In and out animations the app draws itself: fades, slides and zooms.
//!
//! The reference editor stores a clip's animations in one
//! `sticker_animation` row of `material_animations`, named in the
//! segment's `extra_material_refs`. Each animation has a `type` of `in` or
//! `out`, a `start` from the segment's target start, a `duration`, and the
//! `resource_id` of its effect package. An in animation starts at 0; an out
//! animation ends where the segment ends. The presets here carry a motion
//! instead of a package, so a row whose `resource_id` is one of theirs is
//! drawn here and not looked up as a package.

use crate::clip::{Clip, UniformScale};
use crate::draft::Draft;
use crate::enums::AnimType;
use crate::keyframe::clip_at;
use crate::materials::{MaterialAnimations, MaterialRef, StickerAnimation};
use crate::segment::Segment;
use crate::time::Micros;

/// How a preset moves the clip on its way in or out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    /// Opacity from nothing.
    Fade,
    /// Travel in this direction, in canvas half-widths, y up. In arrives
    /// travelling this way; out leaves travelling this way.
    Slide(f64, f64),
    /// Size away from rest, faded at the far end.
    Zoom(f64),
    /// A title's letters or words move one after another; the clip stays.
    Letters(LetterMotion),
    /// A title travels this way across, 1 right and -1 left, leaning, its
    /// near letters smeared into a trail; the clip stays.
    Streak(f64),
    /// Over and over for as long as the clip shows, once each `duration`.
    Loop(LoopMotion),
}

impl Motion {
    /// Whether only a title can move like this.
    #[must_use]
    pub const fn is_for_text(self) -> bool {
        matches!(self, Self::Letters(_) | Self::Streak(_))
    }

    /// Whether only a clip in 3D shows it: a flat one stays as it is.
    #[must_use]
    pub const fn is_for_space(self) -> bool {
        matches!(self, Self::Loop(LoopMotion::Turntable))
    }
}

/// How a loop moves the clip through one round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopMotion {
    /// Grows a little and back.
    Pulse,
    /// Dims now and then, like a failing light.
    Flicker,
    /// Drifts up and down.
    Float,
    /// Jitters side to side.
    Shake,
    /// Rocks about its middle.
    Swing,
    /// Slowly swells and fades a little, and back.
    Breathe,
    /// Turns all the way round its upright line at an even speed, from the
    /// clip's own turn. A clip in 3D only.
    Turntable,
}

/// How a title's letters arrive one after another, or leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LetterMotion {
    /// Each letter appears whole, in turn.
    Typewriter,
    /// Each letter fades up, overlapping the next.
    Fade,
    /// Each letter grows from nothing past its size and settles.
    Pop,
    /// Each word rises into place as it fades up.
    Rise,
    /// Each letter is written on in turn: a pen traces its outline, and
    /// its fill comes up as the trace closes.
    WriteOn,
}

/// How one letter is drawn at a moment of a letter animation: its opacity,
/// its shift in ems (y down), its size around its own middle, and its turn
/// about its own middle in degrees, clockwise; how much of its outline a
/// pen has traced, and how much of its fill shows, each from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetterPose {
    pub alpha: f64,
    pub dx: f64,
    pub dy: f64,
    pub scale: f64,
    pub turn: f64,
    /// The share of the letter's outline traced by a pen; under 1 the
    /// letter is being written and the trace is drawn.
    pub trace: f64,
    /// The share of the letter's fill shown, under its opacity.
    pub fill: f64,
}

impl LetterPose {
    /// Where every letter rests.
    pub const REST: Self = Self {
        alpha: 1.0,
        dx: 0.0,
        dy: 0.0,
        scale: 1.0,
        turn: 0.0,
        trace: 1.0,
        fill: 1.0,
    };

    /// This pose and then `other` on top of it.
    #[must_use]
    pub fn then(self, other: Self) -> Self {
        Self {
            alpha: self.alpha * other.alpha,
            dx: self.dx + other.dx,
            dy: self.dy + other.dy,
            scale: self.scale * other.scale,
            turn: self.turn + other.turn,
            trace: self.trace * other.trace,
            fill: self.fill * other.fill,
        }
    }
}

/// Which letter of a title one is: its place among the drawn letters, the
/// word it is in, and the first character it draws among all the
/// characters, spaces and line breaks too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Letter {
    pub index: usize,
    pub count: usize,
    pub word: usize,
    pub words: usize,
    pub character: usize,
    pub characters: usize,
}

/// One letter animation of a title at a moment: how it moves and how far
/// along it is, from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetterStep {
    pub motion: LetterMotion,
    pub kind: AnimType,
    pub along: f64,
}

impl LetterStep {
    /// How `letter` is drawn at this step. An in animation brings the
    /// letters in first to last; an out one takes them away last to first.
    /// A typewriter types every character, spaces too, in an even beat.
    #[must_use]
    pub fn pose(&self, letter: Letter) -> LetterPose {
        let at = match self.kind {
            AnimType::Out => 1.0 - self.along,
            _ => self.along,
        };
        let (unit, units) = match self.motion {
            LetterMotion::Rise => (letter.word, letter.words),
            LetterMotion::Typewriter => (letter.character, letter.characters),
            _ => (letter.index, letter.count),
        };
        let units = units.max(1);
        if self.motion == LetterMotion::Typewriter {
            let shown = (at * units as f64).floor() as usize > unit || at >= 1.0;
            let alpha = if shown { 1.0 } else { 0.0 };
            return LetterPose {
                alpha,
                ..LetterPose::REST
            };
        }
        // Each unit takes a window of the animation; the windows overlap so
        // the next starts before this one settles.
        let window = (3.0 / (units as f64 + 2.0)).min(1.0);
        let start = if units > 1 {
            unit.min(units - 1) as f64 * (1.0 - window) / (units - 1) as f64
        } else {
            0.0
        };
        let t = ((at - start) / window).clamp(0.0, 1.0);
        let eased = 1.0 - (1.0 - t).powi(3);
        match self.motion {
            LetterMotion::Typewriter | LetterMotion::Fade => LetterPose {
                alpha: eased,
                ..LetterPose::REST
            },
            LetterMotion::Pop => {
                // Grows past its size and settles back.
                let back = 1.701_58;
                let u = t - 1.0;
                LetterPose {
                    alpha: (t * 3.0).min(1.0),
                    scale: (1.0 + (back + 1.0) * u.powi(3) + back * u.powi(2)).max(0.0),
                    ..LetterPose::REST
                }
            }
            LetterMotion::Rise => LetterPose {
                alpha: eased,
                dy: 0.6 * (1.0 - eased),
                ..LetterPose::REST
            },
            // The pen runs round the letter over the first part of its
            // window, at an even pace, and the fill comes up over the last.
            LetterMotion::WriteOn => LetterPose {
                trace: (t / WRITE_TRACE).min(1.0),
                fill: ((t - WRITE_FILL) / (1.0 - WRITE_FILL)).clamp(0.0, 1.0),
                ..LetterPose::REST
            },
        }
    }
}

/// The share of a written letter's window its pen takes to trace it.
const WRITE_TRACE: f64 = 0.75;

/// Where in a written letter's window its fill starts to come up.
const WRITE_FILL: f64 = 0.6;

/// The letter animations of a title at `time`, in the order stored.
#[must_use]
pub fn letters_at(draft: &Draft, segment: &Segment, time: Micros) -> Vec<LetterStep> {
    let Some(group) = segment_animations(draft, segment) else {
        return Vec::new();
    };
    let offset = time.0.saturating_sub(segment.target.start.0);
    let length = segment.target.duration.0;
    played(group)
        .into_iter()
        .filter_map(|(animation, preset)| {
            let Motion::Letters(motion) = preset.motion else {
                return None;
            };
            let along = progress(preset, animation, offset, length)?;
            Some(LetterStep {
                motion,
                kind: preset.kind,
                along,
            })
        })
        .collect()
}

/// How a title streaks at `time`: how far it is from rest, from 0 to 1, to
/// the right of its place above zero and to the left below; 0 at rest or
/// with no such animation. An in slows as it arrives, an out speeds up.
#[must_use]
pub fn streak_at(draft: &Draft, segment: &Segment, time: Micros) -> f64 {
    let Some(group) = segment_animations(draft, segment) else {
        return 0.0;
    };
    let offset = time.0.saturating_sub(segment.target.start.0);
    let length = segment.target.duration.0;
    played(group)
        .into_iter()
        .filter_map(|(animation, preset)| {
            let Motion::Streak(way) = preset.motion else {
                return None;
            };
            let along = progress(preset, animation, offset, length)?;
            // In comes from behind the way it travels; out ends ahead.
            Some(match preset.kind {
                AnimType::Out => way * along * along,
                _ => -way * (1.0 - along) * (1.0 - along),
            })
        })
        .find(|away| *away != 0.0)
        .unwrap_or(0.0)
}

/// One animation the panel offers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationPreset {
    pub name: &'static str,
    pub kind: AnimType,
    pub resource_id: &'static str,
    pub motion: Motion,
    /// The length a new animation starts with.
    pub duration: Micros,
}

const HALF: Micros = Micros(500_000);
/// A streak is over in a few frames.
const STREAK: Micros = Micros(300_000);

/// The presets, in the order the panel shows them. Fade In and Fade Out
/// keep the reference editor's resource ids, so its drafts play here too.
pub const ANIMATION_PRESETS: &[AnimationPreset] = &[
    AnimationPreset {
        name: "Fade In",
        kind: AnimType::In,
        resource_id: "7649736866270350613",
        motion: Motion::Fade,
        duration: Micros(1_200_000),
    },
    AnimationPreset {
        name: "Slide Right",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-slide-right",
        motion: Motion::Slide(1.0, 0.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Left",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-slide-left",
        motion: Motion::Slide(-1.0, 0.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Up",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-slide-up",
        motion: Motion::Slide(0.0, 1.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Down",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-slide-down",
        motion: Motion::Slide(0.0, -1.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Zoom In",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-zoom-in",
        motion: Motion::Zoom(0.5),
        duration: HALF,
    },
    AnimationPreset {
        name: "Zoom Out",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-zoom-out",
        motion: Motion::Zoom(1.6),
        duration: HALF,
    },
    AnimationPreset {
        name: "Typewriter",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-typewriter",
        motion: Motion::Letters(LetterMotion::Typewriter),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Letter Fade",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-letter-fade",
        motion: Motion::Letters(LetterMotion::Fade),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Pop",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-pop",
        motion: Motion::Letters(LetterMotion::Pop),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Word Rise",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-word-rise",
        motion: Motion::Letters(LetterMotion::Rise),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Write On",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-write-on",
        motion: Motion::Letters(LetterMotion::WriteOn),
        duration: Micros(2_000_000),
    },
    AnimationPreset {
        name: "Streak Left",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-streak-left",
        motion: Motion::Streak(-1.0),
        duration: STREAK,
    },
    AnimationPreset {
        name: "Streak Right",
        kind: AnimType::In,
        resource_id: "cutlass-anim-in-streak-right",
        motion: Motion::Streak(1.0),
        duration: STREAK,
    },
    AnimationPreset {
        name: "Fade Out",
        kind: AnimType::Out,
        resource_id: "6798320902548230669",
        motion: Motion::Fade,
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Right",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-slide-right",
        motion: Motion::Slide(1.0, 0.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Left",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-slide-left",
        motion: Motion::Slide(-1.0, 0.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Up",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-slide-up",
        motion: Motion::Slide(0.0, 1.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Slide Down",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-slide-down",
        motion: Motion::Slide(0.0, -1.0),
        duration: HALF,
    },
    AnimationPreset {
        name: "Zoom In",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-zoom-in",
        motion: Motion::Zoom(1.6),
        duration: HALF,
    },
    AnimationPreset {
        name: "Zoom Out",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-zoom-out",
        motion: Motion::Zoom(0.5),
        duration: HALF,
    },
    AnimationPreset {
        name: "Erase",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-erase",
        motion: Motion::Letters(LetterMotion::Typewriter),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Letter Fade",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-letter-fade",
        motion: Motion::Letters(LetterMotion::Fade),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Pop",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-pop",
        motion: Motion::Letters(LetterMotion::Pop),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Word Sink",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-word-sink",
        motion: Motion::Letters(LetterMotion::Rise),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Write Off",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-write-off",
        motion: Motion::Letters(LetterMotion::WriteOn),
        duration: Micros(2_000_000),
    },
    AnimationPreset {
        name: "Streak Left",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-streak-left",
        motion: Motion::Streak(-1.0),
        duration: STREAK,
    },
    AnimationPreset {
        name: "Streak Right",
        kind: AnimType::Out,
        resource_id: "cutlass-anim-out-streak-right",
        motion: Motion::Streak(1.0),
        duration: STREAK,
    },
    AnimationPreset {
        name: "Pulse",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-pulse",
        motion: Motion::Loop(LoopMotion::Pulse),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Flicker",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-flicker",
        motion: Motion::Loop(LoopMotion::Flicker),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Float",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-float",
        motion: Motion::Loop(LoopMotion::Float),
        duration: Micros(2_000_000),
    },
    AnimationPreset {
        name: "Shake",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-shake",
        motion: Motion::Loop(LoopMotion::Shake),
        duration: Micros(1_000_000),
    },
    AnimationPreset {
        name: "Swing",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-swing",
        motion: Motion::Loop(LoopMotion::Swing),
        duration: Micros(1_500_000),
    },
    AnimationPreset {
        name: "Breathe",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-breathe",
        motion: Motion::Loop(LoopMotion::Breathe),
        duration: Micros(3_000_000),
    },
    AnimationPreset {
        name: "Turntable",
        kind: AnimType::Loop,
        resource_id: "cutlass-anim-loop-turntable",
        motion: Motion::Loop(LoopMotion::Turntable),
        duration: Micros(8_000_000),
    },
];

impl AnimationPreset {
    /// The longest one round or run of it may be asked to take on a clip
    /// `length` long. A turntable may take its own time on a shorter clip,
    /// which then ends part of the way round: hurried into the clip, a
    /// short one would whirl.
    #[must_use]
    pub fn longest(&self, length: Micros) -> Micros {
        if self.motion.is_for_space() {
            Micros(length.0.max(self.duration.0))
        } else {
            length
        }
    }
}

/// The preset a stored animation names, if it is one of ours.
#[must_use]
pub fn animation_preset(animation: &StickerAnimation) -> Option<&'static AnimationPreset> {
    let kind = animation.anim_type()?;
    ANIMATION_PRESETS
        .iter()
        .find(|preset| preset.resource_id == animation.resource_id && preset.kind == kind)
}

/// True when the row names a package: a path or a resource id.
fn names_a_package(animation: &StickerAnimation) -> bool {
    !animation.path.is_empty() || !animation.resource_id.is_empty()
}

/// The rows that play, each with its preset, in the order stored.
///
/// A caption animation that names a package takes the loop slot with its own
/// start and duration, and clears the in, out, and loop rows. It plays the
/// loop preset its resource id names; a package that is not one of ours
/// still clears the others and draws nothing here.
fn played(group: &MaterialAnimations) -> Vec<(&StickerAnimation, &'static AnimationPreset)> {
    let caption = group.animations.iter().find(|animation| {
        animation.anim_type() == Some(AnimType::Caption) && names_a_package(animation)
    });
    if let Some(caption) = caption {
        return ANIMATION_PRESETS
            .iter()
            .find(|preset| {
                preset.kind == AnimType::Loop && preset.resource_id == caption.resource_id
            })
            .map(|preset| vec![(caption, preset)])
            .unwrap_or_default();
    }
    group
        .animations
        .iter()
        .filter_map(|animation| Some((animation, animation_preset(animation)?)))
        .collect()
}

/// The clip's animation row: the first `material_animations` row its
/// `extra_material_refs` name.
#[must_use]
pub fn segment_animations<'a>(
    draft: &'a Draft,
    segment: &Segment,
) -> Option<&'a MaterialAnimations> {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Animations(group)) => Some(group),
            _ => None,
        })
}

/// The clip at `time` with its keyframes and then its animations applied.
/// A clip whose Blend switch is off is drawn solid before its animations.
#[must_use]
pub fn animated_at(draft: &Draft, segment: &Segment, time: Micros) -> Option<(Clip, UniformScale)> {
    let (mut clip, mut uniform) = clip_at(segment, &draft.keyframe_graph_list, time)?;
    // With the Blend switch off the clip is solid; its fades still play.
    if segment.blend_off {
        clip.alpha = 1.0;
    }
    let offset = time.0.saturating_sub(segment.target.start.0);
    let length = segment.target.duration.0;
    clip.alpha *= fade_at(draft, segment, offset, length);
    if let Some(group) = segment_animations(draft, segment) {
        for (animation, preset) in played(group) {
            if preset.motion.is_for_space() && !in_space(draft, segment) {
                continue;
            }
            animate(&mut clip, &mut uniform, animation, preset, offset, length);
        }
    }
    Some((clip, uniform))
}

/// Whether the clip is drawn in 3D: it says so, or it is a 3D model, which
/// always is.
#[must_use]
pub fn in_space(draft: &Draft, segment: &Segment) -> bool {
    segment.clip.space.on
        || matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Video(video)) if video.is_model()
        )
}

/// How far the clip's stored fade lets its picture through at `offset` from
/// its start, `length` long: a straight ramp up over its fade in and down
/// over its fade out, 1 between them and for a clip with no fade. The same
/// record fades the clip's sound.
fn fade_at(draft: &Draft, segment: &Segment, offset: i64, length: i64) -> f64 {
    let Some((fade_in, fade_out)) =
        segment
            .extra_material_refs
            .iter()
            .find_map(|id| match draft.materials.get(id.as_str()) {
                Some(MaterialRef::Fade(fade)) => {
                    Some((fade.fade_in_duration.0, fade.fade_out_duration.0))
                }
                _ => None,
            })
    else {
        return 1.0;
    };
    let ramp = |into: i64, over: i64| {
        if over <= 0 {
            1.0
        } else {
            (into as f64 / over as f64).clamp(0.0, 1.0)
        }
    };
    ramp(offset, fade_in) * ramp(length.saturating_sub(offset), fade_out)
}

/// Move `clip` by one animation at `offset` from the segment's start. An
/// out animation ends with the segment, `length` long, whatever its stored
/// `start` says, so a trim keeps it on the end.
fn animate(
    clip: &mut Clip,
    uniform: &mut UniformScale,
    animation: &StickerAnimation,
    preset: &AnimationPreset,
    offset: i64,
    length: i64,
) {
    let Some(along) = progress(preset, animation, offset, length) else {
        return;
    };
    // How far from rest, 1 being all the way away: an in eases out of its
    // far end, an out eases into it.
    if let Motion::Loop(motion) = preset.motion {
        swing(clip, uniform, motion, along);
        return;
    }
    let away = match preset.kind {
        AnimType::In => (1.0 - along).powi(3),
        AnimType::Out => along.powi(3),
        _ => return,
    };
    if away == 0.0 {
        return;
    }
    match preset.motion {
        Motion::Fade => clip.alpha *= 1.0 - away,
        Motion::Slide(dx, dy) => {
            // In arrives travelling (dx, dy), so it starts behind; out
            // leaves travelling (dx, dy), so it ends ahead. Far enough is
            // the canvas half plus the clip's own half, grown by its size
            // and its turn, so a large or turned clip leaves the frame too.
            let size = if uniform.on {
                uniform.value.abs()
            } else {
                clip.scale.x.abs().max(clip.scale.y.abs())
            };
            let (sin, cos) = clip.rotation.to_radians().sin_cos();
            let far = 1.0 + size * (cos.abs() + sin.abs());
            let sign = if preset.kind == AnimType::In {
                -far
            } else {
                far
            };
            clip.transform.x += dx * sign * away;
            clip.transform.y += dy * sign * away;
        }
        Motion::Letters(_) | Motion::Streak(_) | Motion::Loop(_) => {}
        Motion::Zoom(far) => {
            let factor = 1.0 + (far - 1.0) * away;
            if uniform.on {
                uniform.value *= factor;
            } else {
                clip.scale.x *= factor;
                clip.scale.y *= factor;
            }
            clip.alpha *= 1.0 - away;
        }
    }
}

/// Move `clip` by a loop `round` of the way through one of its rounds.
fn swing(clip: &mut Clip, uniform: &mut UniformScale, motion: LoopMotion, round: f64) {
    let wave = (round * std::f64::consts::TAU).sin();
    let rise = 0.5 - 0.5 * (round * std::f64::consts::TAU).cos();
    let grow = |clip: &mut Clip, uniform: &mut UniformScale, factor: f64| {
        if uniform.on {
            uniform.value *= factor;
        } else {
            clip.scale.x *= factor;
            clip.scale.y *= factor;
        }
    };
    match motion {
        LoopMotion::Pulse => grow(clip, uniform, 1.0 + 0.1 * rise),
        LoopMotion::Flicker => {
            // Two short dips each round.
            if (0.10..0.16).contains(&round) || (0.52..0.60).contains(&round) {
                clip.alpha *= 0.25;
            }
        }
        LoopMotion::Float => clip.transform.y += 0.04 * wave,
        LoopMotion::Shake => clip.transform.x += 0.02 * (round * std::f64::consts::TAU * 4.0).sin(),
        LoopMotion::Swing => clip.rotation += 8.0 * wave,
        LoopMotion::Breathe => {
            grow(clip, uniform, 1.0 + 0.05 * rise);
            clip.alpha *= 1.0 - 0.2 * rise;
        }
        LoopMotion::Turntable => spin(clip, 360.0 * round),
    }
}

/// Turn `clip` by `degrees` about its own upright line, as a thing on a
/// turntable goes round: one that is tipped stays tipped the same way.
/// [`crate::Space::rotation_y`] alone turns it about the scene's upright
/// line, tip and all, and would swing a tipped clip over to its side.
fn spin(clip: &mut Clip, degrees: f64) {
    let space = &mut clip.space;
    if clip.rotation == 0.0 && space.rotation_x == 0.0 {
        space.rotation_y += degrees;
        return;
    }
    let sin_cos = |degrees: f64| degrees.to_radians().sin_cos();
    let ((sin, cos), (sin_x, cos_x)) = (sin_cos(clip.rotation), sin_cos(space.rotation_x));
    let (sin_y, cos_y) = sin_cos(space.rotation_y);
    // The clip's right and front as it stands: turned in its own plane,
    // tipped, then turned.
    let stood = |[x, y, z]: [f64; 3]| {
        let (y, z) = (y * cos_x + z * sin_x, z * cos_x - y * sin_x);
        [x * cos_y + z * sin_y, y, z * cos_y - x * sin_y]
    };
    let (right, front) = (stood([cos, sin, 0.0]), stood([0.0, 0.0, 1.0]));
    // Its upright line stays, and the other two go round it.
    let (away, toward) = sin_cos(degrees);
    let (right, front) = (
        [0, 1, 2].map(|axis| toward * right[axis] - away * front[axis]),
        [0, 1, 2].map(|axis| away * right[axis] + toward * front[axis]),
    );
    // The three angles that stand a clip so.
    let level = front[0].hypot(front[2]);
    space.rotation_x = front[1].atan2(level).to_degrees();
    if level > 1e-9 {
        space.rotation_y = front[0].atan2(front[2]).to_degrees();
        clip.rotation = right[1].atan2(cos * cos_x).to_degrees();
    } else {
        // On its back or its face, where both turns are the same one.
        space.rotation_y = 0.0;
        clip.rotation = (-right[2] * front[1]).atan2(right[0]).to_degrees();
    }
}

/// How far along one animation is at `offset` from the segment's start,
/// from 0 to 1. An out animation ends with the segment, `length` long,
/// whatever its stored `start` says, so a trim keeps it on the end. A loop
/// starts over each `duration`, so this is how far through its round.
fn progress(
    preset: &AnimationPreset,
    animation: &StickerAnimation,
    offset: i64,
    length: i64,
) -> Option<f64> {
    let duration = animation.duration.map(|d| d.0).filter(|d| *d > 0)?;
    if preset.kind == AnimType::Loop {
        let into = (offset - animation.start.0).max(0);
        return Some((into % duration) as f64 / duration as f64);
    }
    let start = if preset.kind == AnimType::Out {
        length - duration
    } else {
        animation.start.0
    };
    Some(((offset - start) as f64 / duration as f64).clamp(0.0, 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored(preset: &AnimationPreset, start: i64, duration: i64) -> StickerAnimation {
        StickerAnimation {
            kind: match preset.kind {
                AnimType::In => "in",
                AnimType::Out => "out",
                _ => "loop",
            }
            .into(),
            resource_id: preset.resource_id.into(),
            start: Micros(start),
            duration: Some(Micros(duration)),
            ..StickerAnimation::default()
        }
    }

    /// One row moved through its own preset.
    fn animate(
        clip: &mut Clip,
        uniform: &mut UniformScale,
        animation: &StickerAnimation,
        offset: i64,
        length: i64,
    ) {
        let preset = animation_preset(animation).expect("preset");
        super::animate(clip, uniform, animation, preset, offset, length);
    }

    fn caption(resource_id: &str, start: i64, duration: i64) -> StickerAnimation {
        StickerAnimation {
            kind: "caption".into(),
            resource_id: resource_id.into(),
            start: Micros(start),
            duration: Some(Micros(duration)),
            ..StickerAnimation::default()
        }
    }

    fn group(animations: Vec<StickerAnimation>) -> MaterialAnimations {
        MaterialAnimations {
            animations,
            ..MaterialAnimations::default()
        }
    }

    fn played_ids(group: &MaterialAnimations) -> Vec<(String, AnimType)> {
        played(group)
            .into_iter()
            .map(|(animation, preset)| (animation.kind.clone(), preset.kind))
            .collect()
    }

    #[test]
    fn a_caption_clears_in_out_and_loop_and_plays_in_the_loop_slot() {
        let pulse = by("Pulse", AnimType::Loop);
        let rows = group(vec![
            stored(by("Fade In", AnimType::In), 0, 500),
            stored(by("Pop", AnimType::Out), 0, 500),
            stored(by("Swing", AnimType::Loop), 0, 1_000),
            caption(pulse.resource_id, 0, 2_000),
        ]);
        assert_eq!(played_ids(&rows), [("caption".to_owned(), AnimType::Loop)]);
        // Its own duration sets the round: half of 2000 is the peak.
        let (row, preset) = played(&rows)[0];
        let at = |offset| {
            let mut clip = Clip::default();
            let mut uniform = UniformScale::default();
            super::animate(&mut clip, &mut uniform, row, preset, offset, 10_000);
            if uniform.on {
                uniform.value
            } else {
                clip.scale.x
            }
        };
        assert!((at(1_000) - 1.1).abs() < 1e-9);
        assert!((at(5_000) - 1.1).abs() < 1e-9);
        assert!((at(2_000) - 1.0).abs() < 1e-9);
        // At the clip's start the fade in would have hidden it.
        let mut clip = Clip::default();
        let mut uniform = UniformScale::default();
        super::animate(&mut clip, &mut uniform, row, preset, 0, 10_000);
        assert_eq!(clip.alpha, 1.0);
    }

    #[test]
    fn a_clip_with_a_caption_animation_skips_its_fade_in_at_any_time() {
        let mut draft = Draft::empty("D");
        let mut rows = group(vec![
            stored(by("Fade In", AnimType::In), 0, 1_000_000),
            caption(by("Float", AnimType::Loop).resource_id, 0, 2_000_000),
        ]);
        rows.id = "moves".into();
        draft.materials.material_animations.push(rows);
        let mut segment = Segment::new("line", "line", crate::TimeRange::new(0, 4_000_000));
        segment.extra_material_refs.push("moves".into());
        let (clip, _) = animated_at(&draft, &segment, Micros(0)).expect("clip");
        assert_eq!(clip.alpha, 1.0);
        let (clip, _) = animated_at(&draft, &segment, Micros(500_000)).expect("clip");
        assert!((clip.transform.y - 0.04).abs() < 1e-9);
        assert!(letters_at(&draft, &segment, Micros(0)).is_empty());
    }

    #[test]
    fn a_clips_fade_in_and_fade_out_fade_its_picture() {
        let mut draft = Draft::empty("D");
        draft
            .materials
            .audio_fades
            .push(crate::materials::MaterialAudioFade {
                id: "fade".into(),
                fade_type: 2,
                fade_in_duration: Micros(800_000),
                fade_out_duration: Micros(400_000),
                ..crate::materials::MaterialAudioFade::default()
            });
        let mut segment = Segment::new(
            "still",
            "photo",
            crate::TimeRange::new(1_000_000, 4_000_000),
        );
        segment.extra_material_refs.push("fade".into());
        let alpha = |segment: &Segment, time: i64| {
            animated_at(&draft, segment, Micros(time))
                .expect("clip")
                .0
                .alpha
        };
        assert_eq!(alpha(&segment, 1_000_000), 0.0);
        assert!((alpha(&segment, 1_400_000) - 0.5).abs() < 1e-9);
        assert_eq!(alpha(&segment, 1_800_000), 1.0);
        assert_eq!(alpha(&segment, 3_000_000), 1.0);
        assert!((alpha(&segment, 4_800_000) - 0.5).abs() < 1e-9);
        assert_eq!(alpha(&segment, 5_000_000), 0.0);
        // The fade multiplies the clip's own opacity.
        segment.clip.alpha = 0.5;
        assert!((alpha(&segment, 1_400_000) - 0.25).abs() < 1e-9);
    }

    #[test]
    fn a_caption_package_we_do_not_have_still_clears_the_others() {
        let rows = group(vec![
            stored(by("Fade In", AnimType::In), 0, 500),
            caption("7000000000000000001", 0, 2_000),
        ]);
        assert!(played(&rows).is_empty());
        // A letter animation is an in or out row, so it goes too.
        let rows = group(vec![
            stored(by("Pop", AnimType::In), 0, 500),
            caption("7000000000000000001", 0, 2_000),
        ]);
        assert!(played(&rows).is_empty());
    }

    #[test]
    fn an_empty_caption_row_leaves_in_and_out_playing() {
        let rows = group(vec![
            stored(by("Fade In", AnimType::In), 0, 500),
            caption("", 0, 2_000),
            stored(by("Fade Out", AnimType::Out), 0, 500),
        ]);
        assert_eq!(
            played_ids(&rows),
            [
                ("in".to_owned(), AnimType::In),
                ("out".to_owned(), AnimType::Out)
            ]
        );
    }

    fn by(name: &str, kind: AnimType) -> &'static AnimationPreset {
        ANIMATION_PRESETS
            .iter()
            .find(|p| p.name == name && p.kind == kind)
            .expect("preset")
    }

    #[test]
    fn a_fade_in_rises_from_nothing_and_a_fade_out_falls_to_it() {
        let mut uniform = UniformScale::default();
        let fade_in = stored(by("Fade In", AnimType::In), 0, 1_000);
        let mut clip = Clip::default();
        animate(&mut clip, &mut uniform, &fade_in, 0, 10_000);
        assert_eq!(clip.alpha, 0.0);
        let mut clip = Clip::default();
        animate(&mut clip, &mut uniform, &fade_in, 500, 10_000);
        assert!((clip.alpha - 0.875).abs() < 1e-9);
        let mut clip = Clip::default();
        animate(&mut clip, &mut uniform, &fade_in, 2_000, 10_000);
        assert_eq!(clip, Clip::default());

        let fade_out = stored(by("Fade Out", AnimType::Out), 9_000, 1_000);
        let mut clip = Clip::default();
        animate(&mut clip, &mut uniform, &fade_out, 8_000, 10_000);
        assert_eq!(clip.alpha, 1.0);
        let mut clip = Clip::default();
        animate(&mut clip, &mut uniform, &fade_out, 10_000, 10_000);
        assert_eq!(clip.alpha, 0.0);
    }

    #[test]
    fn a_slide_comes_from_behind_and_leaves_ahead_at_the_clip_end() {
        let mut uniform = UniformScale::default();
        let mut clip = Clip::default();
        animate(
            &mut clip,
            &mut uniform,
            &stored(by("Slide Right", AnimType::In), 0, 100),
            0,
            10_000,
        );
        assert_eq!(clip.transform.x, -2.0);
        let mut clip = Clip::default();
        animate(
            &mut clip,
            &mut uniform,
            &stored(by("Slide Up", AnimType::Out), 0, 100),
            10_000,
            10_000,
        );
        assert_eq!(clip.transform.y, 2.0);
    }

    #[test]
    fn a_zoom_scales_whichever_size_drives_the_clip() {
        let zoom = stored(by("Zoom Out", AnimType::Out), 0, 100);
        let mut clip = Clip::default();
        let mut uniform = UniformScale {
            on: true,
            value: 2.0,
            ..UniformScale::default()
        };
        animate(&mut clip, &mut uniform, &zoom, 10_000, 10_000);
        assert_eq!(uniform.value, 1.0);
        assert_eq!(clip.scale.x, 1.0);
        assert_eq!(clip.alpha, 0.0);
    }

    fn letter(index: usize, count: usize) -> Letter {
        Letter {
            index,
            count,
            word: index / 2,
            words: count.div_ceil(2),
            character: index,
            characters: count,
        }
    }

    #[test]
    fn a_typewriter_gives_every_character_the_same_beat_spaces_too() {
        // "a b": three characters, two drawn letters.
        let first = Letter {
            index: 0,
            count: 2,
            word: 0,
            words: 2,
            character: 0,
            characters: 3,
        };
        let second = Letter {
            index: 1,
            character: 2,
            word: 1,
            ..first
        };
        let at = |along: f64, letter: Letter| {
            LetterStep {
                motion: LetterMotion::Typewriter,
                kind: AnimType::In,
                along,
            }
            .pose(letter)
            .alpha
        };
        // A third of the way the first is typed, two thirds the space, and
        // the b at the end: the space takes its third like a letter.
        assert_eq!(at(0.32, first), 0.0);
        assert_eq!(at(0.34, first), 1.0);
        assert_eq!(at(0.67, second), 0.0);
        assert_eq!(at(0.99, second), 0.0);
        assert_eq!(at(1.0, second), 1.0);
    }

    #[test]
    fn a_typewriter_shows_letters_in_turn_and_an_erase_takes_them_from_the_end() {
        let step = |kind, along| LetterStep {
            motion: LetterMotion::Typewriter,
            kind,
            along,
        };
        let shown = |s: LetterStep| {
            (0..4)
                .map(|i| s.pose(letter(i, 4)).alpha > 0.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(shown(step(AnimType::In, 0.0)), [false; 4]);
        assert_eq!(shown(step(AnimType::In, 0.5)), [true, true, false, false]);
        assert_eq!(shown(step(AnimType::In, 1.0)), [true; 4]);
        assert_eq!(shown(step(AnimType::Out, 0.25)), [true, true, true, false]);
        assert_eq!(shown(step(AnimType::Out, 1.0)), [false; 4]);
    }

    #[test]
    fn letters_fade_pop_and_rise_one_after_another_to_rest() {
        for motion in [LetterMotion::Fade, LetterMotion::Pop, LetterMotion::Rise] {
            let at = |along| LetterStep {
                motion,
                kind: AnimType::In,
                along,
            };
            assert_eq!(at(1.0).pose(letter(5, 6)), LetterPose::REST, "{motion:?}");
            assert_eq!(at(0.0).pose(letter(0, 6)).alpha, 0.0, "{motion:?}");
            // Partway, the first is further in than the last.
            let first = at(0.3).pose(letter(0, 6));
            let last = at(0.3).pose(letter(5, 6));
            assert!(first.alpha > last.alpha, "{motion:?}");
        }
        let pop = LetterStep {
            motion: LetterMotion::Pop,
            kind: AnimType::In,
            along: 0.7,
        };
        assert!(pop.pose(letter(0, 1)).scale > 1.0);
        let rise = LetterStep {
            motion: LetterMotion::Rise,
            kind: AnimType::In,
            along: 0.1,
        };
        assert!(rise.pose(letter(0, 4)).dy > 0.0);
    }

    #[test]
    fn a_letter_is_traced_then_filled_and_written_off_from_the_end() {
        let at = |kind, along, index| {
            LetterStep {
                motion: LetterMotion::WriteOn,
                kind,
                along,
            }
            .pose(letter(index, 4))
        };
        // Nothing yet; at the end every letter rests whole.
        let start = at(AnimType::In, 0.0, 0);
        assert_eq!((start.trace, start.fill, start.alpha), (0.0, 0.0, 1.0));
        assert_eq!(at(AnimType::In, 1.0, 3), LetterPose::REST);
        // The first letter's pen runs at an even pace before any fill.
        let window = 3.0 / 6.0;
        let early = at(AnimType::In, window * 0.3, 0);
        assert!((early.trace - 0.4).abs() < 1e-9, "{early:?}");
        assert_eq!(early.fill, 0.0);
        // Traced whole, then filled; the last letter not begun.
        let late = at(AnimType::In, window * 0.9, 0);
        assert!(late.trace == 1.0 && late.fill > 0.5 && late.fill < 1.0);
        assert_eq!(at(AnimType::In, window * 0.9, 3).trace, 0.0);
        // Written off, the last letter goes first.
        let off = |index| at(AnimType::Out, 0.3, index);
        assert_eq!(off(0), LetterPose::REST);
        assert!(off(3).trace < 1.0);
        // A pose on a pose multiplies the trace and the fill.
        let half = LetterPose {
            trace: 0.5,
            fill: 0.5,
            ..LetterPose::REST
        };
        assert_eq!(half.then(half).trace, 0.25);
        assert_eq!(
            by("Write On", AnimType::In).resource_id,
            "cutlass-anim-in-write-on"
        );
        assert_eq!(
            by("Write Off", AnimType::Out).resource_id,
            "cutlass-anim-out-write-off"
        );
    }

    #[test]
    fn a_letter_animation_moves_letters_not_the_clip() {
        let mut uniform = UniformScale::default();
        let mut clip = Clip::default();
        let pop = stored(by("Pop", AnimType::In), 0, 1_000);
        animate(&mut clip, &mut uniform, &pop, 0, 10_000);
        assert_eq!(clip, Clip::default());
    }

    #[test]
    fn a_loop_comes_round_again_each_duration() {
        let swing = stored(by("Swing", AnimType::Loop), 0, 1_000);
        let at = |offset| {
            let mut clip = Clip::default();
            let mut uniform = UniformScale::default();
            animate(&mut clip, &mut uniform, &swing, offset, 10_000);
            clip.rotation
        };
        assert!((at(250) - 8.0).abs() < 1e-9);
        assert!((at(750) + 8.0).abs() < 1e-9);
        assert!((at(5_250) - at(250)).abs() < 1e-9);
        assert!(at(1_000).abs() < 1e-9);
        let pulse = stored(by("Pulse", AnimType::Loop), 0, 1_000);
        let mut clip = Clip::default();
        let mut uniform = UniformScale::default();
        animate(&mut clip, &mut uniform, &pulse, 500, 10_000);
        let size = if uniform.on {
            uniform.value
        } else {
            clip.scale.x
        };
        assert!((size - 1.1).abs() < 1e-9);
    }

    /// A clip `length` long that starts 1 s in, turned 30 degrees, on a
    /// turntable of `round`.
    fn on_a_turntable(length: i64, round: i64) -> Draft {
        let mut draft = Draft::empty("D");
        let turntable = stored(by("Turntable", AnimType::Loop), 0, round);
        draft
            .materials
            .material_animations
            .push(MaterialAnimations {
                id: "turning".into(),
                ..group(vec![turntable])
            });
        let mut segment = Segment::new("a", "media", crate::TimeRange::new(1_000_000, length));
        segment.extra_material_refs.push("turning".into());
        segment.clip.space.on = true;
        segment.clip.space.rotation_y = 30.0;
        draft.tracks[0].segments.push(segment);
        draft
    }

    fn turn_at(draft: &Draft, time: i64) -> f64 {
        let segment = &draft.tracks[0].segments[0];
        let (clip, _) = animated_at(draft, segment, Micros(time)).expect("a clip");
        clip.space.rotation_y
    }

    #[test]
    fn a_turntable_goes_round_evenly_from_the_clips_own_turn() {
        let round = by("Turntable", AnimType::Loop).duration.0;
        assert_eq!(round, 8_000_000);
        let draft = on_a_turntable(20_000_000, round);
        let turned = |seconds: f64| turn_at(&draft, 1_000_000 + (seconds * 1e6) as i64);
        for (seconds, wanted) in [(0.0, 30.0), (2.0, 120.0), (4.0, 210.0), (6.0, 300.0)] {
            assert!((turned(seconds) - wanted).abs() < 1e-9, "{seconds} s");
        }
        // The next round starts where the last one ended, a whole turn on.
        assert!((turned(7.999_999) - (30.0 + 360.0)).abs() < 1e-4);
        assert!((turned(8.0) - 30.0).abs() < 1e-9);
        assert!((turned(10.0) - turned(2.0)).abs() < 1e-9);
    }

    /// A clip's right, up and front in space, as the renderer stands them.
    fn axes(clip: &Clip) -> [[f64; 3]; 3] {
        let sin_cos = |degrees: f64| degrees.to_radians().sin_cos();
        let (sin, cos) = sin_cos(clip.rotation);
        let (sin_x, cos_x) = sin_cos(clip.space.rotation_x);
        let (sin_y, cos_y) = sin_cos(clip.space.rotation_y);
        [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]].map(|[x, y, z]| {
            let (y, z) = (y * cos_x + z * sin_x, -y * sin_x + z * cos_x);
            [x * cos_y + z * sin_y, y, -x * sin_y + z * cos_y]
        })
    }

    #[test]
    fn a_tipped_clip_goes_round_its_own_upright_line_and_not_the_scenes() {
        for (rotation, tilt, turn) in [
            (0.0, -15.0, 0.0),
            (0.0, 25.0, 140.0),
            (30.0, -40.0, -70.0),
            (-120.0, 0.0, 10.0),
            (0.0, 90.0, 20.0),
            (15.0, -90.0, 0.0),
            (90.0, 0.0, 0.0),
        ] {
            let mut clip = Clip {
                rotation,
                ..Clip::default()
            };
            clip.space.rotation_x = tilt;
            clip.space.rotation_y = turn;
            let [right, up, front] = axes(&clip);
            for degrees in (0..=360).step_by(15).map(f64::from) {
                let mut turned = clip.clone();
                spin(&mut turned, degrees);
                let (sin, cos) = degrees.to_radians().sin_cos();
                let wanted = [
                    [0, 1, 2].map(|axis| cos * right[axis] - sin * front[axis]),
                    up,
                    [0, 1, 2].map(|axis| sin * right[axis] + cos * front[axis]),
                ];
                for (found, wanted) in axes(&turned).iter().zip(wanted) {
                    for (found, wanted) in found.iter().zip(wanted) {
                        assert!(
                            (found - wanted).abs() < 1e-6,
                            "{rotation}, {tilt}, {turn} by {degrees}: {turned:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_turntable_leaves_a_flat_clip_alone_and_turns_a_model_whatever_it_says() {
        let mut draft = on_a_turntable(8_000_000, 8_000_000);
        draft.tracks[0].segments[0].clip.space.on = false;
        assert_eq!(turn_at(&draft, 3_000_000), 30.0);
        draft.materials.videos.push(crate::MaterialVideo {
            id: "media".into(),
            path: "chair.glb".into(),
            ..crate::MaterialVideo::default()
        });
        assert_eq!(turn_at(&draft, 3_000_000), 120.0);
    }

    #[test]
    fn a_turntable_alone_may_take_longer_than_its_clip() {
        let second = Micros(1_000_000);
        for preset in ANIMATION_PRESETS {
            let longest = preset.longest(second);
            let wanted = if preset.name == "Turntable" { 8 } else { 1 };
            assert_eq!(longest, Micros(wanted * second.0), "{}", preset.name);
            assert_eq!(preset.longest(Micros(20_000_000)), Micros(20_000_000));
        }
    }

    #[test]
    fn a_package_or_a_mismatched_type_is_not_ours() {
        let mut other = stored(by("Fade In", AnimType::In), 0, 100);
        other.resource_id = "123".into();
        assert!(animation_preset(&other).is_none());
        let mut flipped = stored(by("Fade In", AnimType::In), 0, 100);
        flipped.kind = "out".into();
        assert!(animation_preset(&flipped).is_none());
    }
}
