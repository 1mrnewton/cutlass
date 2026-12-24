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
}

/// Every voice, the default first.
#[must_use]
pub fn voices() -> Vec<PhoneVoice> {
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
        })
        .collect()
}

/// How Text to speech stands on this phone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneVoiceModel {
    /// Why this phone cannot run Text to speech, in words to show; empty
    /// when it can. When it is set nothing is offered: no download, no
    /// speech.
    pub refusal: String,
    /// The voice model and every voice are on this phone.
    pub ready: bool,
    /// Bytes the download brings.
    pub bytes: u64,
    /// What to ask the user before the download starts.
    pub question: String,
}

/// Why a phone whose system reports `memory` bytes in all is not given
/// Text to speech ([`cutlass_voice::memory`]).
fn fits(memory: u64) -> Result<(), FfiError> {
    cutlass_voice::memory::phone_refusal(memory).map_or(Ok(()), |why| Err(refused(why)))
}

/// How Text to speech stands on a phone whose system reports `memory`
/// bytes of memory in all: refused when that is too little, else whether
/// the model is here, and its download's size and question.
#[must_use]
pub fn voice_model(home: &Home, memory: u64) -> PhoneVoiceModel {
    PhoneVoiceModel {
        refusal: cutlass_voice::memory::phone_refusal(memory)
            .unwrap_or_default()
            .to_owned(),
        ready: catalog::present(&catalog::folder(&home.models())),
        bytes: catalog::bytes(),
        question: catalog::question(),
    }
}

/// Download the voice model with every voice into the phone's `Models`
/// folder: each file checked against its pinned checksum. `cancelled` and
/// `fraction` are as [`catalog::download`]'s; a stopped download keeps its
/// pieces for the next one.
///
/// # Errors
///
/// [`FfiError::Refused`] when the phone's `memory` is too little, with
/// nothing downloaded, or with why it stopped or failed.
pub fn download_voice_model(
    home: &Home,
    memory: u64,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<(), FfiError> {
    fits(memory)?;
    crate::home::measure_free_room();
    catalog::download(&home.models(), cancelled, fraction).map_err(refused)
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
/// next call; empty the slot to give its memory back. A phone build says
/// one sentence a pass ([`cutlass_voice::Pieces`]).
///
/// # Errors
///
/// [`FfiError::Refused`] when the phone's `memory` is too little, when
/// the model is not on the phone, when it was stopped, or with why the
/// speech was not made.
pub fn make_speech(
    home: &Home,
    memory: u64,
    slot: &VoiceSlot,
    lines: &[SpeechLine],
    voice: &str,
    speed: f32,
    work: &VoiceWork<'_>,
) -> Result<Vec<PathBuf>, FfiError> {
    fits(memory)?;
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
    memory: u64,
    slot: &VoiceSlot,
    voice: &str,
    speed: f32,
    work: &VoiceWork<'_>,
) -> Result<PathBuf, FfiError> {
    let line = SpeechLine {
        start: Micros(0),
        text: cutlass_voice::sample_text(voice),
    };
    make_speech(home, memory, slot, &[line], voice, speed, work)?
        .into_iter()
        .next()
        .ok_or_else(|| refused("the sample was not made"))
}

/// The voice and speed Text to speech used last, as the settings file in
/// the Cutlass folder keeps them, the desktop's `voice` settings: the
/// first voice at its own pace until one is picked. A voice this build
/// does not have is the first, and a speed out of range is held.
#[must_use]
pub fn voice_choice(home: &Home) -> (String, f32) {
    let kept = cutlass_settings::load(&home.settings_file())
        .map(|loaded| loaded.settings.voice)
        .unwrap_or_default();
    let speed = if kept.speed.is_finite() {
        kept.speed.clamp(SPEECH_SLOWEST, SPEECH_FASTEST)
    } else {
        1.0
    };
    (catalog::voice(&kept.voice).id.to_owned(), speed)
}

/// Keep `voice` and `speed` as the Text to speech choice in the Cutlass
/// folder's settings file. The file's other settings stay.
///
/// # Errors
///
/// [`FfiError::Refused`] for a voice not in the catalog, a speed that is
/// not a number, or a settings file that cannot be written.
pub fn set_voice_choice(home: &Home, voice: &str, speed: f32) -> Result<(), FfiError> {
    if !catalog::VOICES.iter().any(|entry| entry.id == voice) {
        return Err(refused(format!("there is no voice {voice}")));
    }
    if !speed.is_finite() {
        return Err(refused("the speed is not a number"));
    }
    let path = home.settings_file();
    let (generation, mut settings) = match cutlass_settings::load(&path) {
        Ok(loaded) => (loaded.generation, loaded.settings),
        Err(cutlass_settings::SettingsError::Missing { .. }) => {
            (0, cutlass_settings::Settings::default())
        }
        Err(error) => return Err(refused(format!("the settings do not read: {error}"))),
    };
    voice.clone_into(&mut settings.voice.voice);
    settings.voice.speed = speed.clamp(SPEECH_SLOWEST, SPEECH_FASTEST);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| refused(format!("the settings were not saved: {error}")))?;
    }
    cutlass_settings::save(&path, generation, &settings)
        .map(drop)
        .map_err(|error| refused(format!("the settings were not saved: {error}")))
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
            let (stored, copy) = media::copy_in(self.root(), file, &self.taken_names())?;
            copies.push(copy);
            spoken.push(SpokenFile {
                stored,
                duration: Micros(duration),
            });
        }
        let starts: Vec<Micros> = lines.iter().map(|line| line.start).collect();
        let mut fresh = media::fresh_ids(self.draft());
        let stored: Vec<String> = spoken.iter().map(|file| file.stored.clone()).collect();
        let stored: Vec<&str> = stored.iter().map(String::as_str).collect();
        let mut requests = speech_requests(self.draft(), &starts, spoken, &mut fresh);
        media::mark_copies(&mut requests, &stored);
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

    /// A phone with enough memory, and one sold with 4 GB.
    const ROOMY: u64 = 8_000_000_000;
    const SMALL: u64 = 3_800_000_000;

    fn quiet<'a>() -> VoiceWork<'a> {
        VoiceWork {
            cancelled: &|| false,
            stage: &|_| {},
            fraction: &|_| {},
        }
    }

    #[test]
    fn the_download_is_asked_with_its_size_and_brings_every_voice() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        let listed = voices();
        assert_eq!(listed.len(), catalog::VOICES.len());
        assert_eq!(listed[0].id, "af_heart");
        assert!(listed.iter().any(|voice| voice.accent == "British"));
        let model = voice_model(&home, ROOMY);
        assert!(model.refusal.is_empty() && !model.ready);
        assert_eq!(model.bytes, catalog::bytes());
        assert!(model.question.contains("342 MB") && model.question.contains("15 English voices"));
        // No model: said plainly, and nothing is loaded.
        let slot = VoiceSlot::default();
        assert!(matches!(
            voice_sample(&home, ROOMY, &slot, "bm_george", 1.0, &quiet()),
            Err(FfiError::Refused { reason }) if reason.contains("is not on this device")
        ));
        let stopped = VoiceWork {
            cancelled: &|| true,
            ..quiet()
        };
        assert!(matches!(
            voice_sample(&home, ROOMY, &slot, "bm_george", 1.0, &stopped),
            Err(FfiError::Refused { reason }) if reason == "stopped"
        ));
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn a_phone_with_too_little_memory_is_told_so_and_offered_nothing() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        let model = voice_model(&home, SMALL);
        assert!(
            model.refusal.contains("does not have enough memory"),
            "{}",
            model.refusal
        );
        let told = |result: Result<(), FfiError>| {
            matches!(
                result,
                Err(FfiError::Refused { reason }) if reason.contains("does not have enough memory")
            )
        };
        // The download is refused before any address is asked or file made.
        assert!(told(download_voice_model(&home, SMALL, &|| false, &|_| {})));
        assert!(!catalog::folder(&home.models()).exists());
        let slot = VoiceSlot::default();
        let line = SpeechLine {
            start: Micros(0),
            text: "Hello.".to_owned(),
        };
        assert!(told(
            make_speech(&home, SMALL, &slot, &[line], "", 1.0, &quiet()).map(drop)
        ));
        assert!(told(
            voice_sample(&home, SMALL, &slot, "", 1.0, &quiet()).map(drop)
        ));
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn the_voice_and_speed_are_kept_in_the_settings_file_beside_its_other_settings() {
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        assert_eq!(voice_choice(&home), ("af_heart".to_owned(), 1.0));
        let settings = cutlass_settings::Settings {
            step_cap: 7,
            ..cutlass_settings::Settings::default()
        };
        cutlass_settings::save(&home.settings_file(), 0, &settings).unwrap();
        set_voice_choice(&home, "bm_george", 1.3).unwrap();
        assert_eq!(voice_choice(&home), ("bm_george".to_owned(), 1.3));
        let kept = cutlass_settings::load(&home.settings_file())
            .unwrap()
            .settings;
        assert_eq!(kept.step_cap, 7);
        assert_eq!(kept.voice.voice, "bm_george");
        // A speed out of range is held; a voice or speed that is not one is refused.
        set_voice_choice(&home, "bf_emma", 9.0).unwrap();
        assert_eq!(voice_choice(&home), ("bf_emma".to_owned(), SPEECH_FASTEST));
        assert!(set_voice_choice(&home, "zz_nobody", 1.0).is_err());
        assert!(set_voice_choice(&home, "bf_emma", f32::NAN).is_err());
        assert_eq!(voice_choice(&home), ("bf_emma".to_owned(), SPEECH_FASTEST));
    }

    /// With the model beside the checkout: the whole path a phone takes,
    /// from a text clip to sound under it.
    #[test]
    fn a_text_clip_is_said_by_the_model_and_placed() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(catalog::FOLDER);
        if !catalog::present(&source) {
            return;
        }
        let temp = Temp::new();
        let home = Home::open(temp.path.join("Cutlass")).unwrap();
        // The model as a download leaves it, without copying 327 MB.
        let dir = catalog::folder(&home.models());
        std::fs::create_dir_all(&dir).unwrap();
        for file in catalog::files() {
            let real = std::fs::canonicalize(source.join(file.file)).unwrap();
            std::fs::hard_link(&real, dir.join(file.file))
                .or_else(|_| std::fs::copy(&real, dir.join(file.file)).map(drop))
                .unwrap();
        }
        assert!(voice_model(&home, ROOMY).ready);
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let clip = title(&mut host, "Hello from Accra.");
        let lines = host.speech_lines(&clip);
        let slot = VoiceSlot::default();
        let files = make_speech(&home, ROOMY, &slot, &lines, "af_heart", 1.0, &quiet()).unwrap();
        assert!(files[0].starts_with(home.cache().join("Speech")));
        host.land_speech(&lines, &files).unwrap();
        let placed = sounds(&host);
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].0, 1_000_000);
        assert!(placed[0].1 > 500_000, "{} us of speech", placed[0].1);
    }
}
