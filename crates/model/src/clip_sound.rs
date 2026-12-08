//! A clip's own sound settings past its volume and fades: the loudness it
//! was normalized to, a side that fills both ears, and a changed voice.
//! The app's own; the reference editor does not read them.
//!
//! Each is stored on the segment and played the same by playback and
//! export. None changes the file.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// `cutlass_normalize` on a segment: the clip was brought to `target`
/// LUFS by a gain of `gain_db`, found by measuring its sound once.
///
/// The gain is kept, not measured again as the clip plays, so playback and
/// export hear the same gain and the user can see it. It goes on top of
/// the clip's volume, its keys and its fades; a clip at volume 1 plays at
/// the target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Normalize {
    /// The integrated loudness asked for, in LUFS.
    pub target: f64,
    /// The gain that brings the clip there, in dB.
    pub gain_db: f64,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Normalize {
    /// The loudness targets offered, in LUFS: online video, podcasts, and
    /// broadcast (EBU R128), as the project's mastering offers them.
    pub const TARGETS: [f64; 3] = [-14.0, -16.0, -23.0];
    /// The target a new normalize takes.
    pub const DEFAULT_TARGET: f64 = -14.0;
    /// The quietest and loudest targets taken, in LUFS.
    pub const TARGET_RANGE: (f64, f64) = (-40.0, -5.0);
    /// The most a normalize lifts or cuts a clip, in dB: a clip almost
    /// silent is not raised into a roar of its noise.
    pub const MAX_GAIN_DB: f64 = 30.0;

    #[must_use]
    pub fn new(target: f64, gain_db: f64) -> Self {
        Self {
            target,
            gain_db,
            rest: Map::new(),
        }
    }

    /// Whether the target and gain are values a clip may store.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let (low, high) = Self::TARGET_RANGE;
        self.target.is_finite()
            && (low..=high).contains(&self.target)
            && self.gain_db.is_finite()
            && self.gain_db.abs() <= Self::MAX_GAIN_DB
    }

    /// The gain as a multiplier; 1 for a value a clip may not store.
    #[must_use]
    pub fn linear(&self) -> f64 {
        if self.is_valid() {
            10_f64.powf(self.gain_db / 20.0)
        } else {
            1.0
        }
    }
}

/// `cutlass_fill_channel` on a segment: the side whose sound plays in both
/// ears.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FillChannel {
    Left,
    Right,
}

/// `cutlass_voice` on a segment: a voice filter or character from the
/// audio crate's lists, by id, and how much of it.
///
/// An id this build does not know is kept and plays the sound as it is,
/// so a newer project still opens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceChange {
    pub id: String,
    /// 0 to 1: 1 is the voice as designed, 0 the sound as it is.
    #[serde(default = "full")]
    pub amount: f64,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

fn full() -> f64 {
    1.0
}

impl VoiceChange {
    #[must_use]
    pub fn new(id: impl Into<String>, amount: f64) -> Self {
        Self {
            id: id.into(),
            amount,
            rest: Map::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{FillChannel, Normalize, VoiceChange};
    use crate::{Segment, TimeRange};

    #[test]
    fn a_clips_sound_settings_round_trip_with_keys_this_build_does_not_know() {
        let mut segment = Segment::new("a", "m", TimeRange::new(0, 1_000_000));
        let bare = serde_json::to_value(&segment).unwrap();
        for key in ["cutlass_normalize", "cutlass_fill_channel", "cutlass_voice"] {
            assert!(bare.get(key).is_none(), "{key} written when unset");
        }
        segment.normalize = Some(Normalize::new(-14.0, 6.5));
        segment.fill_channel = Some(FillChannel::Right);
        segment.voice = Some(VoiceChange::new("deep", 0.5));
        let mut value = serde_json::to_value(&segment).unwrap();
        assert_eq!(
            value["cutlass_normalize"],
            json!({ "target": -14.0, "gain_db": 6.5 })
        );
        assert_eq!(value["cutlass_fill_channel"], json!("right"));
        assert_eq!(
            value["cutlass_voice"],
            json!({ "id": "deep", "amount": 0.5 })
        );
        value["cutlass_normalize"]["later"] = json!(1);
        value["cutlass_voice"]["formant"] = json!(2);
        let back: Segment = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&back).unwrap(), value);
        assert_eq!(back.voice.as_ref().map(|voice| voice.amount), Some(0.5));
    }

    #[test]
    fn a_voice_with_no_amount_is_whole_and_an_unknown_one_still_reads() {
        let voice: VoiceChange = serde_json::from_value(json!({ "id": "sing" })).unwrap();
        assert_eq!(voice.amount, 1.0);
        assert_eq!(voice.id, "sing");
    }

    #[test]
    fn a_normalize_past_its_bounds_is_no_gain() {
        assert!((Normalize::new(-14.0, 6.0).linear() - 1.995).abs() < 1.0e-3);
        for bad in [
            Normalize::new(-14.0, f64::NAN),
            Normalize::new(-14.0, 31.0),
            Normalize::new(0.0, 1.0),
            Normalize::new(f64::INFINITY, 1.0),
        ] {
            assert!(!bad.is_valid());
            assert_eq!(bad.linear(), 1.0);
        }
    }
}
