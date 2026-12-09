//! A clip's speed as a phone shows it: a constant speed, or a curve picked
//! from the presets and shaped point by point, and whether the pitch
//! follows the speed.
//!
//! The curve's rules are `cutlass-editor`'s and how it is stored is the
//! session's; this reads them for one clip and sends one change at a time.

use cutlass_editor::FreshIds;
use cutlass_model::{
    MaterialId, SpeedPoint, SpeedPreset, TrackType, constant_target_duration,
    curve_target_duration, segment_speed_curve,
};
use cutlass_session::{Micros, Request, SegmentId};

use crate::{FfiError, PhoneHost, clip};

/// A curve the Curve tab offers. `id` names it in a pick; `points` are
/// `(share of the clip, speed)`.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneSpeedPreset {
    pub id: String,
    pub label: String,
    pub points: Vec<(f64, f64)>,
}

/// How a clip plays its source.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneSpeed {
    /// Its constant speed; 1 while it runs on a curve.
    pub speed: f64,
    /// The curve it runs on, empty at a constant speed.
    pub curve: Vec<(f64, f64)>,
    /// The preset `curve` is, empty for none or a curve of its own.
    pub preset: String,
    /// The pitch follows the speed.
    pub change_pitch: bool,
    /// The clip's source length, and its length on the timeline.
    pub source: Micros,
    pub length: Micros,
    /// Only a video takes a curve; a sound keeps a constant speed.
    pub takes_curve: bool,
}

/// The id of `preset` in a pick.
fn preset_id(preset: SpeedPreset) -> String {
    preset.label().to_lowercase().replace(' ', "-")
}

/// The Curve tab's presets, in order.
#[must_use]
pub fn speed_presets() -> Vec<PhoneSpeedPreset> {
    SpeedPreset::ALL
        .into_iter()
        .map(|preset| PhoneSpeedPreset {
            id: preset_id(preset),
            label: preset.label().to_owned(),
            points: pairs(&preset.points()),
        })
        .collect()
}

fn pairs(points: &[SpeedPoint]) -> Vec<(f64, f64)> {
    points.iter().map(|point| (point.x, point.y)).collect()
}

fn points(pairs: &[(f64, f64)]) -> Vec<SpeedPoint> {
    pairs.iter().map(|&(x, y)| SpeedPoint::new(x, y)).collect()
}

impl PhoneHost {
    /// How `segment_id` plays. `None` for a clip that has no speed: text,
    /// stickers, effects, or one no row holds.
    #[must_use]
    pub fn speed(&self, segment_id: &SegmentId) -> Option<PhoneSpeed> {
        let draft = self.draft();
        let (segment, track) = clip::locate(draft, segment_id)?;
        if !matches!(track.kind, TrackType::Video | TrackType::Audio) {
            return None;
        }
        let curve = segment_speed_curve(&draft.materials.speeds, segment).unwrap_or_default();
        let preset = SpeedPreset::of(&curve).map(preset_id).unwrap_or_default();
        let source = segment
            .source_range
            .as_ref()
            .map_or(segment.target.duration, |range| range.duration);
        Some(PhoneSpeed {
            speed: if curve.is_empty() { segment.speed } else { 1.0 },
            curve: pairs(&curve),
            preset,
            change_pitch: segment.is_tone_modify,
            source: Micros(source.0),
            length: Micros(segment.target.duration.0),
            takes_curve: track.kind == TrackType::Video,
        })
    }

    /// How long `segment_id` would run on `curve`, or at a constant 1× for
    /// an empty one: the panel's "before → after" while a point moves.
    pub fn speed_length(
        &self,
        segment_id: &SegmentId,
        curve: &[(f64, f64)],
    ) -> Result<Micros, FfiError> {
        let speed = self
            .speed(segment_id)
            .ok_or_else(|| refused("that clip has no speed"))?;
        let length = if curve.is_empty() {
            constant_target_duration(speed.source, 1.0)
        } else {
            curve_target_duration(speed.source, &points(curve))
        };
        length.map_err(|_| refused("that curve does not fit the clip"))
    }

    /// Run `segment_id` on `curve`, `(share of the clip, speed)` from 0 to
    /// 1, as one undo step; its length follows. An empty curve plays it
    /// at a constant 1× again.
    pub fn set_speed_curve(
        &mut self,
        segment_id: &SegmentId,
        curve: &[(f64, f64)],
    ) -> Result<(), FfiError> {
        let speed = self
            .speed(segment_id)
            .ok_or_else(|| refused("that clip has no speed"))?;
        clip::unlocked(self.draft(), segment_id)?;
        if curve.is_empty() {
            return self.set_speed(segment_id, 1.0);
        }
        if !speed.takes_curve {
            return Err(refused("a speed curve belongs on a video"));
        }
        let shaped = curve.len() >= 2
            && curve.first().is_some_and(|point| point.0 == 0.0)
            && curve.last().is_some_and(|point| point.0 == 1.0)
            && curve.windows(2).all(|pair| pair[0].0 < pair[1].0)
            && curve
                .iter()
                .all(|point| point.1 > 0.0 && point.1.is_finite());
        if !shaped {
            return Err(refused(
                "a curve runs from the clip's start to its end, left to right",
            ));
        }
        if curve == speed.curve.as_slice() {
            return Ok(());
        }
        let speed_id = MaterialId::new(FreshIds::new(self.draft(), 0).make("speed"));
        self.apply(
            self.revision(),
            &[Request::SetCurveSpeed {
                segment_id: segment_id.clone(),
                speed_id,
                points: points(curve),
                ease: false,
            }],
        )?;
        Ok(())
    }

    /// Run `segment_id` on preset `id` as one undo step.
    pub fn set_speed_preset(&mut self, segment_id: &SegmentId, id: &str) -> Result<(), FfiError> {
        let preset = SpeedPreset::ALL
            .into_iter()
            .find(|preset| preset_id(*preset) == id)
            .ok_or_else(|| refused("that is not one of the speed curves"))?;
        self.set_speed_curve(segment_id, &pairs(&preset.points()))
    }

    /// Let the pitch of `segment_id` follow its speed, or keep it, as one
    /// undo step.
    pub fn set_change_pitch(&mut self, segment_id: &SegmentId, on: bool) -> Result<(), FfiError> {
        let speed = self
            .speed(segment_id)
            .ok_or_else(|| refused("that clip has no speed"))?;
        clip::unlocked(self.draft(), segment_id)?;
        if speed.change_pitch == on {
            return Ok(());
        }
        self.apply(
            self.revision(),
            &[Request::SetChangePitch {
                segment_id: segment_id.clone(),
                on,
            }],
        )?;
        Ok(())
    }
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use super::speed_presets;
    use crate::tests::{Roots, Temp, fixture};

    fn video(duration: i64) -> crate::Probed {
        crate::Probed::Video {
            meta: cutlass_model::MetaType::Video,
            width: 16,
            height: 16,
            duration,
            has_audio: false,
        }
    }

    #[test]
    fn a_video_takes_a_preset_a_shaped_curve_and_back_to_constant() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), video(4_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let speed = host.speed(&clip).unwrap();
        assert!(speed.curve.is_empty() && speed.preset.is_empty());
        assert_eq!(speed.speed, 1.0);
        assert!(speed.takes_curve && !speed.change_pitch);
        assert_eq!(speed.length, Micros(4_000_000));

        let presets = speed_presets();
        assert_eq!(presets.len(), 6);
        assert_eq!(presets[0].id, "montage");
        host.set_speed_preset(&clip, "bullet").unwrap();
        let speed = host.speed(&clip).unwrap();
        assert_eq!(speed.preset, "bullet");
        assert_ne!(speed.length, Micros(4_000_000));

        // A curve twice as fast all the way halves the clip.
        let fast = [(0.0, 2.0), (0.5, 2.0), (1.0, 2.0)];
        assert_eq!(host.speed_length(&clip, &fast).unwrap(), Micros(2_000_000));
        host.set_speed_curve(&clip, &fast).unwrap();
        let speed = host.speed(&clip).unwrap();
        assert!(speed.preset.is_empty());
        assert_eq!(speed.curve.len(), 3);
        assert_eq!(speed.length, Micros(2_000_000));

        // Undo steps back one change at a time.
        host.undo().unwrap();
        assert_eq!(host.speed(&clip).unwrap().preset, "bullet");

        host.set_speed_curve(&clip, &[]).unwrap();
        let speed = host.speed(&clip).unwrap();
        assert!(speed.curve.is_empty());
        assert_eq!(speed.length, Micros(4_000_000));
    }

    #[test]
    fn a_bad_curve_or_preset_leaves_the_draft() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), video(4_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let revision = host.revision();
        assert!(host.set_speed_preset(&clip, "warp").is_err());
        assert!(host.set_speed_curve(&clip, &[(0.0, 1.0)]).is_err());
        assert!(
            host.set_speed_curve(&clip, &[(0.2, 1.0), (1.0, 1.0)])
                .is_err()
        );
        assert!(
            host.set_speed_curve(&clip, &[(0.0, 1.0), (0.6, 1.0), (0.4, 1.0), (1.0, 1.0)])
                .is_err()
        );
        assert!(
            host.set_speed_curve(&clip, &[(0.0, 0.0), (1.0, 1.0)])
                .is_err()
        );
        let missing = cutlass_session::SegmentId::new("missing");
        assert!(
            host.set_speed_curve(&missing, &[(0.0, 1.0), (1.0, 1.0)])
                .is_err()
        );
        assert!(host.speed(&missing).is_none());
        assert_eq!(host.revision(), revision);
    }

    #[test]
    fn the_pitch_follows_once_and_undoes() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), video(2_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        host.set_change_pitch(&clip, true).unwrap();
        assert!(host.speed(&clip).unwrap().change_pitch);
        let revision = host.revision();
        // The same value again is no step.
        host.set_change_pitch(&clip, true).unwrap();
        assert_eq!(host.revision(), revision);
        host.undo().unwrap();
        assert!(!host.speed(&clip).unwrap().change_pitch);
    }
}
