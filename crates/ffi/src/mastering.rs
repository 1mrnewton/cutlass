//! The project's mastering on a phone: its limiter ceiling and loudness
//! target, which export carries and playback follows, as on the desktop's
//! Export dialog. The gain a target takes is measured by the shared
//! [`cutlass_export::PlayGain`].

use cutlass_export::{GainMeasure, SoundMeasure};
use cutlass_model::TimeRange;
use cutlass_session::Request;

use crate::{FfiError, PhoneHost};

/// The project's limiter ceiling, in dBTP, and loudness target, in LUFS;
/// `None` for no limiter or the mix's own loudness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhoneMastering {
    pub ceiling: Option<f32>,
    pub loudness: Option<f32>,
}

impl PhoneHost {
    /// The project's limiter ceiling and loudness target.
    #[must_use]
    pub fn mastering(&self) -> PhoneMastering {
        let mastering = &self.draft().mastering;
        PhoneMastering {
            ceiling: mastering.ceiling,
            loudness: mastering.loudness,
        }
    }

    /// Store how the project's sound is mastered, as one undo step; the
    /// same values are no step. Out of range is refused.
    pub fn set_mastering(&mut self, mastering: PhoneMastering) -> Result<(), FfiError> {
        if self.mastering() == mastering {
            return Ok(());
        }
        self.apply(
            self.revision(),
            &[Request::SetMastering {
                ceiling: mastering.ceiling,
                loudness: mastering.loudness,
            }],
        )?;
        Ok(())
    }

    /// Measure the whole cut's mix, 48 kHz stereo, before the file clips
    /// it at full scale: mastered as `mastering` says (no limiter and no
    /// target reads it as it sums), with the gain a target took. Slow: it
    /// reads every clip's sound. Nothing is written.
    pub fn measure_mix(&self, mastering: PhoneMastering) -> Result<SoundMeasure, FfiError> {
        let draft = self.draft();
        let audio = cutlass_export::AudioExport {
            ceiling: mastering.ceiling,
            loudness: mastering.loudness,
            ..cutlass_export::MOVIE_SOUND
        };
        cutlass_export::measure_mix(
            draft,
            TimeRange::new(0, draft.duration.0),
            audio,
            self.preview.readers(),
            Some(self.project.root()),
        )
        .map_err(|error| FfiError::Refused {
            reason: format!("the mix could not be measured: {error}"),
        })
    }

    /// The gain, in dB, playback plays the project's loudness target at:
    /// 0 with none, else the last whole-mix measurement, a new one started
    /// off the editor's thread when the draft changed since.
    pub(crate) fn play_gain_db(&mut self) -> f64 {
        let draft = self.commands.session().draft();
        let revision = self.commands.revision();
        let root = self.project.root();
        let readers = self.preview.readers();
        self.play_gain
            .gain(revision, draft.mastering.loudness.is_some(), || {
                Some(GainMeasure {
                    revision,
                    draft: draft.clone(),
                    range: TimeRange::new(0, draft.duration.0),
                    readers: readers.clone(),
                    root: Some(root.to_path_buf()),
                })
            })
    }

    /// Whether a loudness measurement for playback is under way.
    #[must_use]
    pub fn measuring_loudness(&self) -> bool {
        self.play_gain.measuring()
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use super::*;
    use crate::tests::{Roots, Temp, tone};

    fn loud_project(temp: &Temp) -> PhoneHost {
        let roots = Roots::new(temp);
        let mut host = roots.create();
        let file = temp.path.join("tone.wav");
        tone(&file, 3);
        let material = host.import(&file).unwrap();
        host.append(&material).unwrap();
        host
    }

    #[test]
    fn mastering_is_one_undo_step_and_out_of_range_is_refused() {
        let temp = Temp::new();
        let mut host = loud_project(&temp);
        assert_eq!(
            host.mastering(),
            PhoneMastering {
                ceiling: Some(-1.0),
                loudness: None
            }
        );
        let target = PhoneMastering {
            ceiling: Some(-2.0),
            loudness: Some(-16.0),
        };
        host.set_mastering(target).unwrap();
        assert_eq!(host.mastering(), target);
        let revision = host.revision();
        host.set_mastering(target).unwrap();
        assert_eq!(host.revision(), revision, "the same values are no step");
        assert!(
            host.set_mastering(PhoneMastering {
                ceiling: None,
                loudness: Some(-60.0),
            })
            .is_err()
        );
        assert_eq!(host.mastering(), target);
        host.undo().unwrap();
        assert_eq!(host.mastering().loudness, None);
    }

    #[test]
    fn a_target_brings_the_measured_mix_to_it_and_playback_takes_the_same_gain() {
        let temp = Temp::new();
        let mut host = loud_project(&temp);
        let raw = host
            .measure_mix(PhoneMastering {
                ceiling: None,
                loudness: None,
            })
            .unwrap();
        let own = raw.levels.integrated.unwrap();
        assert!(own > -10.0, "{own}");
        assert_eq!(raw.gain_db, 0.0);
        assert_eq!(host.play_gain_db(), 0.0, "no target plays at unity");

        let target = PhoneMastering {
            ceiling: Some(-1.0),
            loudness: Some(-23.0),
        };
        host.set_mastering(target).unwrap();
        let mastered = host.measure_mix(target).unwrap();
        let heard = mastered.levels.integrated.unwrap();
        assert!((heard + 23.0).abs() < 0.3, "{heard}");
        assert!(mastered.gain_db < -10.0, "{}", mastered.gain_db);

        let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut gain = host.play_gain_db();
        while (host.measuring_loudness() || gain == 0.0) && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(5));
            gain = host.play_gain_db();
        }
        assert_eq!(gain, mastered.gain_db);
        host.seek(Micros(0));
    }

    #[test]
    fn an_export_carries_the_target_loudness() {
        let temp = Temp::new();
        let mut host = loud_project(&temp);
        let target = PhoneMastering {
            ceiling: Some(-1.0),
            loudness: Some(-16.0),
        };
        host.set_mastering(target).unwrap();
        let movie = temp.path.join("loud.mp4");
        if host.export(&movie, 720, &mut |_, _| true).is_err() {
            // No GPU to draw the picture on this machine.
            return;
        }
        // The file, read back as a clip of a new project, measures at the
        // target as it sums.
        let mut read = PhoneHost::create(
            &temp.path.join("check"),
            "D",
            &temp.path.join("bundle"),
            &temp.path.join("cache"),
            0,
        )
        .unwrap();
        let material = read.import(&movie).unwrap();
        read.append(&material).unwrap();
        let measured = read
            .measure_mix(PhoneMastering {
                ceiling: None,
                loudness: None,
            })
            .unwrap();
        let heard = measured.levels.integrated.unwrap();
        println!("exported at {heard:.2} LUFS");
        assert!((heard + 16.0).abs() < 0.5, "{heard}");
    }
}
