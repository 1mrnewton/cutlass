//! Reduce noise, Enhance voice and Isolate voice, as eval sees them: what
//! a clip's cleaned sound is made from, and which file a clip's sound is
//! read from.
//!
//! [`voice_ask`] names the sound a job makes: the stretch of the clip's
//! file its timeline plays, and how it is cleaned. The job writes it where
//! `cutlass_store::sound_file` says. Once it is there, [`crate::Heard`]
//! reads the clip's sound from it, in preview and export alike; until then
//! the clip plays its own file. Nothing here runs a model or writes the
//! draft.

use std::path::{Path, PathBuf};

use cutlass_engine::media_path;
use cutlass_model::{CleanVoice, Draft, MaterialRef, Segment, SegmentId, TimeRange};
use cutlass_store::{SoundKey, SoundKind, find_sound};

use crate::nested::{Missing, heard_clips, missing};

/// The model and method cleaned sounds are made with: DeepFilterNet3 at
/// its v0.5.6 release on Cutlass's own engine, then for Enhance voice
/// Cutlass's own filters and compressor. A sound made by another is not
/// used.
pub const VOICE_MODEL: &str = "deepfilternet3-v0.5.6+cutlass-polish-1";

/// How a clip's sound is cleaned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VoiceClean {
    /// Reduce noise and Enhance voice as the clip asks, Enhance voice at
    /// a whole intensity from 0 to 100 or off.
    Clean {
        reduce_noise: bool,
        enhance: Option<u8>,
    },
    /// Only the voice, for Isolate voice.
    Voice,
    /// Everything but the voice, for Isolate voice's Keep remaining audio.
    Rest,
}

impl VoiceClean {
    /// What clip `voice` asks for, or `None` when both tools are off.
    #[must_use]
    pub fn of(voice: &CleanVoice) -> Option<Self> {
        // `intensity` holds it to 0..=100, so a whole number in it is found.
        let enhance = voice
            .intensity()
            .and_then(|value| (0_u8..=100).find(|whole| f64::from(*whole) >= value.round()));
        (voice.reduce_noise || enhance.is_some()).then_some(Self::Clean {
            reduce_noise: voice.reduce_noise,
            enhance,
        })
    }

    /// The cleaning, written out for the sound's name.
    #[must_use]
    pub fn name(&self) -> String {
        match self {
            Self::Clean {
                reduce_noise,
                enhance,
            } => {
                let mut parts = Vec::new();
                if *reduce_noise {
                    parts.push("noise".to_owned());
                }
                if let Some(intensity) = enhance {
                    parts.push(format!("enhance {intensity}"));
                }
                parts.join(" ")
            }
            Self::Voice => "voice".to_owned(),
            Self::Rest => "rest".to_owned(),
        }
    }

    /// The folder the sound goes in.
    #[must_use]
    pub const fn kind(&self) -> SoundKind {
        match self {
            Self::Clean { .. } => SoundKind::Cleaned,
            Self::Voice | Self::Rest => SoundKind::Separated,
        }
    }
}

/// Why a clip's sound could not be cleaned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceAskError(pub String);

impl std::fmt::Display for VoiceAskError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for VoiceAskError {}

/// What a cleaned sound is made from: a stretch of one file, and how.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceAsk {
    /// The file the clip's sound is read from.
    pub source: PathBuf,
    /// The stretch the clip plays, in the file's own time.
    pub range: TimeRange,
    /// How it is cleaned.
    pub clean: VoiceClean,
}

impl VoiceAsk {
    /// The name its sound is kept under.
    #[must_use]
    pub fn key(&self) -> SoundKey {
        SoundKey {
            source: self.source.clone(),
            clean: self.clean.name(),
            model: VOICE_MODEL.to_owned(),
        }
    }

    /// Whether its sound is already in the project at `root`.
    #[must_use]
    pub fn made(&self, root: &Path) -> bool {
        find_sound(root, self.clean.kind(), &self.key(), &self.range).is_some()
    }
}

/// What cleaning clip `segment_id` as its own Reduce noise and Enhance
/// voice say makes. A clip with both off is refused.
pub fn voice_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
) -> Result<VoiceAsk, VoiceAskError> {
    let segment = top_segment(draft, segment_id)?;
    let clean = segment
        .clean_voice
        .as_ref()
        .and_then(VoiceClean::of)
        .ok_or_else(|| VoiceAskError("Reduce noise and Enhance voice are off".into()))?;
    sound_ask(draft, root, segment, clean)
}

/// What pulling the voice, or with [`VoiceClean::Rest`] everything else,
/// out of clip `segment_id` makes.
pub fn isolate_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment_id: &SegmentId,
    clean: VoiceClean,
) -> Result<VoiceAsk, VoiceAskError> {
    sound_ask(draft, root, top_segment(draft, segment_id)?, clean)
}

fn top_segment<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Result<&'a Segment, VoiceAskError> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .ok_or_else(|| VoiceAskError("the clip is not on the timeline".into()))
}

/// The ask for `segment` in `draft`, cleaned as `clean` says.
pub(crate) fn sound_ask(
    draft: &Draft,
    root: Option<&Path>,
    segment: &Segment,
    clean: VoiceClean,
) -> Result<VoiceAsk, VoiceAskError> {
    let refuse = |reason: &str| Err(VoiceAskError(reason.into()));
    match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Audio(_)) => {}
        Some(MaterialRef::Video(video)) if !video.is_endless() && !video.has_sound_separated => {}
        _ => return refuse("the clip has no sound of its own"),
    }
    let Some(stored) = media_path(draft, segment).filter(|stored| !stored.is_empty()) else {
        return refuse("the clip has no file");
    };
    let Some(source) = crate::heard::media_file(root, stored) else {
        return refuse("the clip's file is not in the project folder");
    };
    let Some(range) = segment
        .source_range
        .clone()
        .filter(|range| range.start.0 >= 0 && range.duration.0 > 0)
    else {
        return refuse("the clip plays none of its file");
    };
    Ok(VoiceAsk {
        source,
        range,
        clean,
    })
}

/// The cleaned sounds the clips of `draft` and of its compound clips play
/// that the project at `root` lacks. With `range` only those heard there.
/// A clip whose sound cannot be asked for is left out and logged; one whose
/// file cannot be read is passed over.
#[must_use]
pub fn missing_voices(
    draft: &Draft,
    root: &Path,
    range: Option<&TimeRange>,
) -> Vec<Missing<VoiceAsk>> {
    missing(heard_clips(draft, range), |draft, segment| {
        segment.clean_voice.as_ref().filter(|voice| voice.any())?;
        let ask = voice_ask(draft, Some(root), &segment.id)
            .inspect_err(|error| cutlass_logger::warn!("{}: {error}", segment.id))
            .ok()?;
        (ask.source.is_file() && !ask.made(root)).then_some(ask)
    })
}

/// The cleaned sound `segment` plays in place of its file `source`, and
/// the stretch of the file it covers, when the clip asks for one and it
/// is in the project at `root`.
pub(crate) fn cleaned_sound(
    root: Option<&Path>,
    source: &Path,
    segment: &Segment,
) -> Option<(PathBuf, TimeRange)> {
    let root = root?;
    let clean = segment.clean_voice.as_ref().and_then(VoiceClean::of)?;
    let range = segment
        .source_range
        .clone()
        .filter(|range| range.start.0 >= 0 && range.duration.0 > 0)?;
    let key = SoundKey {
        source: source.to_path_buf(),
        clean: clean.name(),
        model: VOICE_MODEL.to_owned(),
    };
    find_sound(root, clean.kind(), &key, &range)
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use cutlass_container::{Demux, OpenError};
    use cutlass_engine::{ClipPcm, ClockKind, ReaderFactory};
    use cutlass_model::{MaterialAudio, MaterialId, Micros, Track, TrackAttribute, TrackType};
    use cutlass_store::sound_file;

    use super::*;
    use crate::nested::grouped;
    use crate::{ClipAsk, Heard, MixWindow, Snapshot, audio_slice};

    fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        let file = File::open(path).map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?;
        let length = file
            .metadata()
            .map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?
            .len();
        Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
    }

    fn readers() -> ReaderFactory {
        let mut readers = ReaderFactory::new();
        readers.register_container(cutlass_riff::probe, open_wav);
        cutlass_pcm::register_decoders(readers.decoders_mut());
        readers
    }

    /// A mono 16-bit WAV at 48 kHz.
    fn write_wav(path: &Path, samples: &[i16]) {
        let payload: Vec<u8> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
        let data = u32::try_from(payload.len()).unwrap();
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        for field in [16_u32, 0x0001_0001, 48_000, 96_000, 0x0010_0002] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).unwrap();
    }

    struct Project(PathBuf);

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A project with `talk.wav`, sample `i` of it `i`, and a draft
    /// playing 50 ms of it from 1 ms in, with `voice`.
    fn project(name: &str, voice: Option<CleanVoice>) -> (Project, Draft) {
        let root =
            std::env::temp_dir().join(format!("cutlass-eval-voice-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let samples: Vec<i16> = (0..4_800).collect();
        write_wav(&root.join("talk.wav"), &samples);
        let mut draft = Draft::empty("draft");
        draft.duration = Micros(50_000);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("talk"),
            path: "talk.wav".to_owned(),
            duration: Micros(100_000),
            ..MaterialAudio::default()
        });
        let mut track = Track::main("sound");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("clip", "talk", TimeRange::new(0, 50_000));
        segment.source_range = Some(TimeRange::new(1_000, 50_000));
        segment.clean_voice = voice;
        track.segments.push(segment);
        draft.tracks = vec![track];
        (Project(root), draft)
    }

    fn noise() -> Option<CleanVoice> {
        Some(CleanVoice {
            reduce_noise: true,
            ..CleanVoice::default()
        })
    }

    /// Writes the cleaned sound `draft`'s clip asks for: sample `j` of it
    /// is `-(48 + j)`, the file's own sample there turned over.
    fn make_cleaned(root: &Path, draft: &Draft) {
        let ask = voice_ask(draft, Some(root), &SegmentId::new("clip")).unwrap();
        assert!(!ask.made(root));
        let path = sound_file(root, ask.clean.kind(), &ask.key(), &ask.range).unwrap();
        let samples: Vec<i16> = (0..2_400).map(|j| -(48 + j)).collect();
        write_wav(&path, &samples);
        assert!(ask.made(root));
    }

    fn heard(draft: &Draft, root: &Path, time: i64, frames: u32) -> Vec<f32> {
        let readers = readers();
        let pcm = Heard::new()
            .clip(ClipAsk {
                readers: &readers,
                draft,
                revision: 1,
                segment: &SegmentId::new("clip"),
                time: Micros(time),
                frames,
                rate: 48_000,
                root: Some(root),
            })
            .unwrap();
        let ClipPcm::Ready(pcm) = pcm else {
            panic!("not ready");
        };
        if let Some(samples) = pcm.as_i16() {
            return samples.iter().map(|x| f32::from(*x)).collect();
        }
        pcm.as_f32()
            .unwrap()
            .iter()
            .map(|x| (x * 32_768.0).round())
            .collect()
    }

    #[test]
    fn a_clip_plays_its_cleaned_sound_once_made_and_its_file_otherwise() {
        let (root, mut draft) = project("plays", noise());
        // Not made yet: the file.
        assert_eq!(heard(&draft, &root.0, 0, 4), vec![48.0, 49.0, 50.0, 51.0]);
        make_cleaned(&root.0, &draft);
        assert_eq!(
            heard(&draft, &root.0, 0, 4),
            vec![-48.0, -49.0, -50.0, -51.0]
        );
        assert_eq!(heard(&draft, &root.0, 10_000, 2), vec![-528.0, -529.0]);
        // Trimmed inside the stretch, it still plays the same sound.
        draft.tracks[0].segments[0].source_range = Some(TimeRange::new(2_000, 10_000));
        draft.tracks[0].segments[0].target = TimeRange::new(0, 10_000);
        assert_eq!(heard(&draft, &root.0, 0, 2), vec![-96.0, -97.0]);
        // Backward, from the stretch's end.
        draft.tracks[0].segments[0].reverse = true;
        assert_eq!(heard(&draft, &root.0, 0, 2), vec![-575.0, -574.0]);
        draft.tracks[0].segments[0].reverse = false;
        // Another intensity has none, so the file plays.
        draft.tracks[0].segments[0].clean_voice = Some(CleanVoice {
            enhance: Some(40.0),
            ..CleanVoice::default()
        });
        assert_eq!(heard(&draft, &root.0, 0, 2), vec![96.0, 97.0]);
        // Off: the file.
        draft.tracks[0].segments[0].clean_voice = None;
        assert_eq!(heard(&draft, &root.0, 0, 2), vec![96.0, 97.0]);
    }

    #[test]
    fn playback_and_export_hear_the_same_cleaned_sound() {
        let (root, draft) = project("parity", noise());
        make_cleaned(&root.0, &draft);
        let readers = readers();
        let mix = |clock| {
            let mut heard = Heard::new();
            audio_slice(
                &Snapshot::new(&draft),
                Micros(0),
                MixWindow {
                    rate: 48_000,
                    limiter: 0,
                    frames: 960,
                },
                clock,
                |segment, time, frames, rate| {
                    heard.clip(ClipAsk {
                        readers: &readers,
                        draft: &draft,
                        revision: 1,
                        segment,
                        time,
                        frames,
                        rate,
                        root: Some(&root.0),
                    })
                },
            )
            .unwrap()
        };
        let playback = mix(ClockKind::Playback);
        let export = mix(ClockKind::Export);
        assert_eq!(playback.contributed, 1);
        assert_eq!(playback.pcm, export.pcm);
        let first = playback.pcm.as_f32().unwrap()[0];
        assert!((first * 32_768.0 + 48.0).abs() < 0.5, "{first}");
    }

    #[test]
    fn a_clip_with_no_sound_or_no_tools_is_refused() {
        let (root, mut draft) = project("refused", None);
        let id = SegmentId::new("clip");
        assert!(voice_ask(&draft, Some(&root.0), &id).is_err());
        let voice = isolate_ask(&draft, Some(&root.0), &id, VoiceClean::Voice).unwrap();
        assert_eq!(voice.range, TimeRange::new(1_000, 50_000));
        assert_eq!(voice.key().clean, "voice");
        assert!(
            isolate_ask(
                &draft,
                Some(&root.0),
                &SegmentId::new("none"),
                VoiceClean::Voice
            )
            .is_err()
        );
        draft.materials.audios[0].path = "../outside.wav".to_owned();
        assert!(isolate_ask(&draft, Some(&root.0), &id, VoiceClean::Voice).is_err());
    }

    #[test]
    fn a_cleaning_is_named_by_its_tools_and_whole_intensity() {
        let voice = |reduce_noise, enhance| CleanVoice {
            reduce_noise,
            enhance,
            ..CleanVoice::default()
        };
        let name = |voice: &CleanVoice| VoiceClean::of(voice).map(|clean| clean.name());
        assert_eq!(name(&voice(false, None)), None);
        assert_eq!(name(&voice(true, None)).as_deref(), Some("noise"));
        assert_eq!(
            name(&voice(false, Some(74.6))).as_deref(),
            Some("enhance 75")
        );
        assert_eq!(
            name(&voice(true, Some(140.0))).as_deref(),
            Some("noise enhance 100")
        );
        assert_eq!(name(&voice(false, Some(f64::NAN))), None);
        assert_eq!(VoiceClean::Voice.kind(), SoundKind::Separated);
        assert_eq!(VoiceClean::Rest.name(), "rest");
    }

    #[test]
    fn a_sound_missing_inside_groups_is_found_and_once_made_plays_there() {
        let (root, inner) = project("grouped", noise());
        let ask = voice_ask(&inner, Some(&root.0), &SegmentId::new("clip")).unwrap();
        let draft = grouped(grouped(inner.clone(), "one"), "two");
        let missing = missing_voices(&draft, &root.0, None);
        assert_eq!(missing.len(), 1);
        assert_eq!(
            (missing[0].segment_id.as_str(), &missing[0].ask),
            ("clip", &ask)
        );
        // On a muted row nothing hears it.
        let whole = TimeRange::new(0, 5_000_000);
        assert_eq!(missing_voices(&draft, &root.0, Some(&whole)).len(), 1);
        let mut muted = draft.clone();
        muted.tracks[0].attribute = TrackAttribute(TrackAttribute::MUTE);
        assert!(missing_voices(&muted, &root.0, Some(&whole)).is_empty());
        assert_eq!(heard(&draft, &root.0, 0, 2), vec![48.0, 49.0]);
        make_cleaned(&root.0, &inner);
        assert!(missing_voices(&draft, &root.0, None).is_empty());
        assert_eq!(heard(&draft, &root.0, 0, 2), vec![-48.0, -49.0]);
    }
}
