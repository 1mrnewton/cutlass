//! Text to speech on the phone: a text or caption clip said by a voice on
//! the device, placed as sound under it.
//!
//! The work is split in three, as hearing captions is, so the editor is
//! never held while the model speaks: [`PhoneHost::speech_lines`] reads
//! what to say on the editor's thread, [`make_speech`] says it on any
//! thread, and [`PhoneHost::land_speech`] places the sound back on the
//! editor's thread as one undo step. The model, its voices, its download
//! and the job itself are `cutlass-voice`'s, and where the sound lands is
//! `cutlass-editor`'s, the same as the desktop's.

use std::path::{Path, PathBuf};

use cutlass_editor::{SpeechLine, SpokenFile, speech_lines, speech_requests};
use cutlass_probe::Probed;
use cutlass_session::{Micros, SegmentId};
use cutlass_storage::Home;
use cutlass_voice::{Accent, VoiceError, catalog};

pub use cutlass_voice::{
    FASTEST as SPEECH_FASTEST, SLOWEST as SPEECH_SLOWEST, Slot as VoiceSlot, Stage as VoiceStage,
    Work as VoiceWork,
};

use crate::{FfiError, PhoneHost, media};

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

/// One of the voices, as the phone's picker shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneVoice {
    pub id: String,
    pub name: String,
    /// "American" or "British".
    pub accent: String,
    /// "Female" or "Male".
    pub kind: String,
    /// Its own file is on this phone; otherwise it downloads, half a
    /// megabyte, when it is first used.
    pub ready: bool,
}

/// Every voice, the default first.
#[must_use]
pub fn voices(home: &Home) -> Vec<PhoneVoice> {
    let dir = catalog::folder(&home.models());
    catalog::VOICES
        .iter()
        .map(|voice| PhoneVoice {
            id: voice.id.to_owned(),
            name: voice.name.to_owned(),
            accent: match voice.accent {
                Accent::American => "American",
                Accent::British => "British",
            }
            .to_owned(),
            kind: voice.kind.to_owned(),
            ready: catalog::voice_present(&dir, voice.id),
        })
        .collect()
}

/// The voice model is on this phone. A voice's own file may still be
/// fetched when it is first used.
#[must_use]
pub fn voice_model_ready(home: &Home) -> bool {
    catalog::present(&catalog::folder(&home.models()))
}

/// The bytes the first download brings for voice `voice` (the model and
/// that voice only), and what to ask the user before it starts.
#[must_use]
pub fn voice_model_question(home: &Home, voice: &str) -> (u64, String) {
    let dir = catalog::folder(&home.models());
    (
        catalog::missing_bytes(&dir, voice),
        catalog::question(&dir, voice),
    )
}

/// Download the voice model and voice `voice` into the phone's `Models`
/// folder: each file checked against its pinned checksum. `cancelled` and
/// `fraction` are as [`catalog::download`]'s; a stopped download keeps its
/// pieces for the next one.
///
/// # Errors
///
/// [`FfiError::Refused`] with why it stopped or failed.
pub fn download_voice_model(
    home: &Home,
    voice: &str,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<(), FfiError> {
    catalog::download(&home.models(), voice, cancelled, fraction).map_err(refused)
}

fn failed(error: VoiceError) -> FfiError {
    match error {
        VoiceError::Cancelled => refused("stopped"),
        other => refused(format!("the speech was not made: {other}")),
    }
}

/// Say each of `lines` in voice `voice` at `speed` into the phone's cache
/// and answer the sound files in their order. Slow: run it off the
/// editor's thread. The model loads into `slot` and stays there for the
/// next call; empty the slot to give its memory back.
///
/// # Errors
///
/// [`FfiError::Refused`] when the model is not on the phone, when it was
/// stopped, or with why the speech was not made.
pub fn make_speech(
    home: &Home,
    slot: &VoiceSlot,
    lines: &[SpeechLine],
    voice: &str,
    speed: f32,
    work: &VoiceWork<'_>,
) -> Result<Vec<PathBuf>, FfiError> {
    let texts: Vec<String> = lines.iter().map(|line| line.text.clone()).collect();
    cutlass_voice::make(
        slot,
        &catalog::folder(&home.models()),
        &speech_cache(home),
        &texts,
        voice,
        speed,
        work,
    )
    .map_err(failed)
}

/// A few words said in voice `voice` at `speed`, as a sound file in the
/// phone's cache for the picker to play. As [`make_speech`].
///
/// # Errors
///
/// As [`make_speech`].
pub fn voice_sample(
    home: &Home,
    slot: &VoiceSlot,
    voice: &str,
    speed: f32,
    work: &VoiceWork<'_>,
) -> Result<PathBuf, FfiError> {
    let line = SpeechLine {
        start: Micros(0),
        text: cutlass_voice::sample_text(voice),
    };
    make_speech(home, slot, &[line], voice, speed, work)?
        .into_iter()
        .next()
        .ok_or_else(|| refused("the sample was not made"))
}

/// Where made speech is kept between uses, as on the desktop.
fn speech_cache(home: &Home) -> PathBuf {
    home.cache().join("Speech")
}

impl PhoneHost {
    /// What clip `segment_id` would say: one line for a text clip, one per
    /// caption on a caption's list. Empty for other clips and for clips
    /// with no words.
    #[must_use]
    pub fn speech_lines(&self, segment_id: &SegmentId) -> Vec<SpeechLine> {
        speech_lines(self.draft(), segment_id)
    }

    /// Copy the sound `files` made for `lines` into the project and place
    /// each from its line's start on a free audio row: one undo step.
    /// Returns how many landed.
    ///
    /// # Errors
    ///
    /// [`FfiError::Refused`] with why; the draft is unchanged and no copy
    /// is left behind.
    pub fn land_speech(
        &mut self,
        lines: &[SpeechLine],
        files: &[PathBuf],
    ) -> Result<usize, FfiError> {
        if lines.len() != files.len() || lines.is_empty() {
            return Err(refused("there is no speech to place"));
        }
        let mut copies = Vec::with_capacity(files.len());
        let landed = self.land_copies(lines, files, &mut copies);
        if landed.is_err() {
            for copy in copies {
                let _ = std::fs::remove_file(copy);
            }
        }
        landed
    }

    fn land_copies(
        &mut self,
        lines: &[SpeechLine],
        files: &[PathBuf],
        copies: &mut Vec<PathBuf>,
    ) -> Result<usize, FfiError> {
        let mut spoken = Vec::with_capacity(files.len());
        for file in files {
            let duration = sound_length(file)?;
            let (stored, copy) = media::copy_in(self.root(), file)?;
            copies.push(copy);
            spoken.push(SpokenFile {
                stored,
                duration: Micros(duration),
            });
        }
        let starts: Vec<Micros> = lines.iter().map(|line| line.start).collect();
        let mut fresh = media::fresh_ids(self.draft());
        let requests = speech_requests(self.draft(), &starts, spoken, &mut fresh);
        self.apply(self.revision(), &requests)?;
        Ok(files.len())
    }
}

/// How long the sound file at `path` plays, in microseconds.
fn sound_length(path: &Path) -> Result<i64, FfiError> {
    let probed = cutlass_probe::probe(path).map_err(|error| refused(error.to_string()))?;
    media::check(&probed)?;
    match probed {
        Probed::Audio { duration } => Ok(duration),
        Probed::Video { .. } => Err(refused("the speech file did not read as sound")),
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialRef, TrackType};

    use super::*;
    use crate::tests::{Roots, Temp, tone};

    fn title(host: &mut PhoneHost, text: &str) -> SegmentId {
        host.add_text(text, "", Micros(1_000_000)).unwrap()
    }

    fn sounds(host: &PhoneHost) -> Vec<(i64, i64, String)> {
        let draft = host.draft();
        let mut out = Vec::new();
        for track in draft.tracks.iter().filter(|t| t.kind == TrackType::Audio) {
            for segment in &track.segments {
                let Some(MaterialRef::Audio(audio)) =
                    draft.materials.get(segment.material_id.as_str())
                else {
                    panic!("speech plays an audio material");
                };
                out.push((
                    segment.target.start.0,
                    segment.target.duration.0,
                    audio.path.clone(),
                ));
            }
        }
        out
    }

    #[test]
    fn made_speech_lands_under_the_text_clip_in_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = title(&mut host, "Hello  from\nAccra.");
        let lines = host.speech_lines(&clip);
        assert_eq!(
            lines,
            [SpeechLine {
                start: Micros(1_000_000),
                text: "Hello from Accra.".to_owned()
            }]
        );
        // The model's stand-in: two seconds of tone where its file goes.
        let made = temp.path.join("af_heart-0123.wav");
        tone(&made, 2);
        let revision = host.revision();
        assert_eq!(
            host.land_speech(&lines, std::slice::from_ref(&made))
                .unwrap(),
            1
        );
        assert_eq!(host.revision(), revision + 1);
        let placed = sounds(&host);
        assert_eq!(placed.len(), 1);
        assert_eq!((placed[0].0, placed[0].1), (1_000_000, 2_000_000));
        assert_eq!(placed[0].2, "Resources/af_heart-0123.wav");
        assert!(host.root().join(&placed[0].2).is_file());
        // The cache's file stays for the next time the line is said.
        assert!(made.is_file());
        host.undo().unwrap();
        assert!(sounds(&host).is_empty());
        assert!(host.draft().materials.audios.is_empty());
    }

    #[test]
    fn speech_that_cannot_land_leaves_the_draft_and_no_copy() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = title(&mut host, "Hello.");
        let lines = host.speech_lines(&clip);
        let good = temp.path.join("good.wav");
        tone(&good, 1);
        let bad = temp.path.join("bad.wav");
        std::fs::write(&bad, b"not a sound").unwrap();
        let revision = host.revision();
        let two = [lines[0].clone(), lines[0].clone()];
        assert!(host.land_speech(&two, &[good.clone(), bad]).is_err());
        // A file for one line only, and no lines at all.
        assert!(host.land_speech(&two, std::slice::from_ref(&good)).is_err());
        assert!(host.land_speech(&[], &[]).is_err());
        assert_eq!(host.revision(), revision);
        assert!(sounds(&host).is_empty());
        let resources = host.root().join("Resources");
        let left = std::fs::read_dir(&resources)
            .map(|entries| entries.count())
            .unwrap_or(0);
        assert_eq!(left, 0, "a copy was left in {}", resources.display());
        // A clip that is not words says nothing.
        assert!(host.speech_lines(&SegmentId::new("nowhere")).is_empty());
    }

    #[test]
    fn the_first_download_is_the_model_and_the_picked_voice_only() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        assert!(!voice_model_ready(&home));
        let listed = voices(&home);
        assert_eq!(listed.len(), catalog::VOICES.len());
        assert_eq!(listed[0].id, "af_heart");
        assert!(listed.iter().all(|voice| !voice.ready));
        assert!(listed.iter().any(|voice| voice.accent == "British"));
        let (bytes, question) = voice_model_question(&home, "bm_george");
        assert!(bytes < catalog::bytes() && bytes > 300_000_000);
        assert!(question.contains("George") && question.contains("335 MB"));
        // No model: said plainly, and nothing is loaded.
        let slot = VoiceSlot::default();
        let work = VoiceWork {
            cancelled: &|| false,
            stage: &|_| {},
            fraction: &|_| {},
        };
        assert!(matches!(
            voice_sample(&home, &slot, "bm_george", 1.0, &work),
            Err(FfiError::Refused { reason }) if reason.contains("is not on this device")
        ));
        let stopped = VoiceWork {
            cancelled: &|| true,
            ..work
        };
        assert!(matches!(
            voice_sample(&home, &slot, "bm_george", 1.0, &stopped),
            Err(FfiError::Refused { reason }) if reason == "stopped"
        ));
        assert!(slot.lock().unwrap().is_none());
    }

    /// With the model beside the checkout: the whole path a phone takes,
    /// from a text clip to sound under it.
    #[test]
    fn a_text_clip_is_said_by_the_model_and_placed() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(catalog::FOLDER);
        if !catalog::present(&source) || !catalog::voice_present(&source, "af_heart") {
            return;
        }
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        // The model as a download leaves it, without copying 327 MB.
        let dir = catalog::folder(&home.models());
        std::fs::create_dir_all(&dir).unwrap();
        for file in catalog::files_for("af_heart") {
            let real = std::fs::canonicalize(source.join(file.file)).unwrap();
            std::fs::hard_link(&real, dir.join(file.file))
                .or_else(|_| std::fs::copy(&real, dir.join(file.file)).map(drop))
                .unwrap();
        }
        assert!(voice_model_ready(&home));
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = title(&mut host, "Hello from Accra.");
        let lines = host.speech_lines(&clip);
        let slot = VoiceSlot::default();
        let work = VoiceWork {
            cancelled: &|| false,
            stage: &|_| {},
            fraction: &|_| {},
        };
        let files = make_speech(&home, &slot, &lines, "af_heart", 1.0, &work).unwrap();
        assert!(files[0].starts_with(home.cache().join("Speech")));
        host.land_speech(&lines, &files).unwrap();
        let placed = sounds(&host);
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].0, 1_000_000);
        assert!(placed[0].1 > 500_000, "{} us of speech", placed[0].1);
    }
}
