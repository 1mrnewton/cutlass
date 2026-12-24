//! Text to speech on the phones, as on the desktop: a text or caption
//! clip said by a voice on the device and placed as sound under it.
//!
//! Nothing of the voice model ships in the app. The first use downloads
//! it with every voice after [`VoiceModel::question`]. A phone with too
//! little memory is told so instead ([`VoiceModel::refusal`]) and is
//! offered nothing: the apps pass the memory the system reports into
//! every call, and Rust holds the rule. The model is loaded once for the
//! process and let go by [`release_voice`] and after [`Editor::speak`],
//! since it holds about a gigabyte. The voice and speed picked last are
//! kept in the Cutlass folder's settings, as on the desktop.

use std::sync::Arc;

use cutlass_ffi::{Home, SegmentId, VoiceSlot, VoiceWork};

use crate::{Editor, EditorError, open_home, settings_home};

/// The voice model between calls, for every project in the process.
static VOICE: VoiceSlot = VoiceSlot::new(None);

/// A voice as the picker shows it.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct VoiceCard {
    pub id: String,
    pub name: String,
    /// "American" or "British".
    pub accent: String,
    /// "Female" or "Male".
    pub kind: String,
}

/// How Text to speech stands on this phone.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Record)]
pub struct VoiceModel {
    /// Why this phone cannot run Text to speech, to show in place of the
    /// picker; empty when it can. When it is set, offer nothing.
    pub refusal: String,
    /// The voice model and its voices are on this phone: nothing to ask.
    pub ready: bool,
    /// Bytes the download brings.
    pub bytes: u64,
    /// What to ask before it starts.
    pub question: String,
}

/// The voice and speed Text to speech used last.
#[derive(Clone, Debug, PartialEq, uniffi::Record)]
pub struct VoiceChoice {
    pub voice: String,
    /// 1 is the voice's own pace.
    pub speed: f32,
}

/// The speeds the picker offers; 1 is the voice's own pace.
#[derive(Clone, Copy, Debug, PartialEq, uniffi::Record)]
pub struct SpeechSpeeds {
    pub slowest: f32,
    pub fastest: f32,
}

/// A step of getting the voice model or making speech.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum VoiceStage {
    /// The model's first download.
    Downloading,
    Loading,
    Speaking,
}

/// Hears a voice download or a speech job. `stage` names the step, and
/// while speaking, the line being said (from 1) of how many. `fraction`
/// is how far the download or the speech is, 0 to 1. `stopped` is asked
/// often; true stops the job, and a stopped download goes on from what
/// came in next time.
#[uniffi::export(with_foreign)]
pub trait VoiceProgress: Send + Sync {
    fn stage(&self, stage: VoiceStage, line: u32, lines: u32);
    fn fraction(&self, done: f32);
    fn stopped(&self) -> bool;
}

/// Every voice, the default first.
#[uniffi::export]
#[must_use]
pub fn voices() -> Vec<VoiceCard> {
    cutlass_ffi::voices()
        .into_iter()
        .map(|voice| VoiceCard {
            id: voice.id,
            name: voice.name,
            accent: voice.accent,
            kind: voice.kind,
        })
        .collect()
}

/// The speeds speech can be made at.
#[uniffi::export]
#[must_use]
pub fn speech_speeds() -> SpeechSpeeds {
    SpeechSpeeds {
        slowest: cutlass_ffi::SPEECH_SLOWEST,
        fastest: cutlass_ffi::SPEECH_FASTEST,
    }
}

/// How Text to speech stands on this phone, whose system reports
/// `memory` bytes of memory in all, with the Cutlass folder at `root`.
#[uniffi::export]
#[must_use]
pub fn voice_model(root: String, memory: u64) -> VoiceModel {
    let Ok(home) = Home::at(root) else {
        return VoiceModel {
            refusal: String::new(),
            ready: false,
            bytes: 0,
            question: String::new(),
        };
    };
    let model = cutlass_ffi::voice_model(&home, memory);
    VoiceModel {
        refusal: model.refusal,
        ready: model.ready,
        bytes: model.bytes,
        question: model.question,
    }
}

/// The voice and speed the settings in `root` keep: the first voice at
/// its own pace until one is picked.
#[uniffi::export]
#[must_use]
pub fn voice_choice(root: String) -> VoiceChoice {
    let (voice, speed) = Home::at(root).map_or_else(
        |_| (String::new(), 1.0),
        |home| cutlass_ffi::voice_choice(&home),
    );
    VoiceChoice { voice, speed }
}

/// Keep `choice` in the settings in `root`.
#[uniffi::export]
pub fn set_voice_choice(root: String, choice: VoiceChoice) -> Result<(), EditorError> {
    let home = settings_home(&root)?;
    cutlass_ffi::set_voice_choice(&home, &choice.voice, choice.speed)?;
    Ok(())
}

/// Download the voice model with every voice into the Cutlass folder at
/// `root`, each file checked against its pinned checksum. `memory` is as
/// [`voice_model`]'s; a phone with too little is refused. Slow; call it
/// off the main thread, after the user said yes to
/// [`VoiceModel::question`]. Stopped, it keeps what came in.
#[uniffi::export]
pub fn download_voice_model(
    root: String,
    memory: u64,
    progress: Arc<dyn VoiceProgress>,
) -> Result<(), EditorError> {
    let home = open_home(&root)?;
    progress.stage(VoiceStage::Downloading, 0, 0);
    cutlass_ffi::download_voice_model(&home, memory, &|| progress.stopped(), &|done| {
        progress.fraction(done);
    })?;
    Ok(())
}

/// Run `job` with the callbacks `progress` hears.
fn working<T>(progress: &Arc<dyn VoiceProgress>, job: impl FnOnce(&VoiceWork<'_>) -> T) -> T {
    job(&VoiceWork {
        cancelled: &|| progress.stopped(),
        stage: &|stage| match stage {
            cutlass_ffi::VoiceStage::Loading => progress.stage(VoiceStage::Loading, 0, 0),
            cutlass_ffi::VoiceStage::Speaking { index, count } => progress.stage(
                VoiceStage::Speaking,
                u32::try_from(index + 1).unwrap_or(u32::MAX),
                u32::try_from(count).unwrap_or(u32::MAX),
            ),
        },
        fraction: &|done| progress.fraction(done),
    })
}

/// Say a few words in `voice` at `speed` and answer the sound file, a WAV
/// in the cache of the Cutlass folder at `root`, for the picker to play.
/// `memory` is as [`voice_model`]'s.
/// Slow the first time; call it off the main thread. The model stays
/// loaded for the next call until [`release_voice`].
#[uniffi::export]
pub fn voice_sample(
    root: String,
    memory: u64,
    voice: String,
    speed: f32,
    progress: Arc<dyn VoiceProgress>,
) -> Result<String, EditorError> {
    let home = open_home(&root)?;
    let file = working(&progress, |work| {
        cutlass_ffi::voice_sample(&home, memory, &VOICE, &voice, speed, work)
    })?;
    Ok(file.to_string_lossy().into_owned())
}

/// Let the voice model go, giving its memory back: when the picker
/// closes, and when the system asks for memory. A job that is speaking
/// keeps it until it is done.
#[uniffi::export]
pub fn release_voice() {
    if let Ok(mut slot) = VOICE.try_lock() {
        *slot = None;
    }
}

#[uniffi::export]
impl Editor {
    /// How many lines Text to speech would say for clip `clip_id`: one
    /// for a text clip with words, one per caption with words on a
    /// caption's list, none for any other clip.
    pub fn speech_line_count(&self, clip_id: String) -> Result<u32, EditorError> {
        let segment = SegmentId::new(clip_id);
        let count = self.run(move |host| host.speech_lines(&segment).len())?;
        Ok(u32::try_from(count).unwrap_or(u32::MAX))
    }

    /// Say clip `clip_id`'s words in `voice` at `speed` and place the
    /// sound under them on free audio rows: one undo step. A caption says
    /// every caption on its list, each from its own start. Returns how
    /// many lines landed. `memory` is as [`voice_model`]'s. Slow: call it
    /// off the main thread. The editor is free while the model speaks,
    /// and the model is let go afterwards.
    pub fn speak(
        &self,
        clip_id: String,
        memory: u64,
        voice: String,
        speed: f32,
        progress: Arc<dyn VoiceProgress>,
    ) -> Result<u32, EditorError> {
        let segment = SegmentId::new(clip_id);
        let lines = self.run(move |host| host.speech_lines(&segment))?;
        if lines.is_empty() {
            return Err(EditorError::Failed {
                message: "pick a text or caption clip with words to say".to_owned(),
            });
        }
        let files = working(&progress, |work| {
            cutlass_ffi::make_speech(&self.home, memory, &VOICE, &lines, &voice, speed, work)
        });
        release_voice();
        let files = files?;
        let landed = self.run(move |host| host.land_speech(&lines, &files))??;
        Ok(u32::try_from(landed).unwrap_or(u32::MAX))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::LaneKind;

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("cutlass-voice-ffi-{}-{n}", std::process::id()));
            std::fs::create_dir_all(path.join("bundle")).unwrap();
            Self(path)
        }

        fn root(&self) -> String {
            self.0.join("Cutlass").display().to_string()
        }

        fn open(&self) -> Arc<Editor> {
            Editor::open(
                self.root(),
                self.0.join("bundle").display().to_string(),
                self.0
                    .join("Cutlass/Projects/project")
                    .display()
                    .to_string(),
            )
            .unwrap()
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Default)]
    struct Heard(Mutex<Vec<(VoiceStage, u32, u32)>>);

    impl VoiceProgress for Heard {
        fn stage(&self, stage: VoiceStage, line: u32, lines: u32) {
            self.0.lock().unwrap().push((stage, line, lines));
        }

        fn fraction(&self, _done: f32) {}

        fn stopped(&self) -> bool {
            false
        }
    }

    fn sounds(editor: &Editor) -> Vec<(i64, i64)> {
        editor
            .lanes()
            .unwrap()
            .iter()
            .filter(|lane| lane.kind == LaneKind::Audio)
            .flat_map(|lane| &lane.clips)
            .map(|clip| (clip.start_us, clip.duration_us))
            .collect()
    }

    /// A phone with enough memory, and one sold with 4 GB.
    const ROOMY: u64 = 8_000_000_000;
    const SMALL: u64 = 3_800_000_000;

    #[test]
    fn without_the_model_the_phone_is_asked_and_nothing_is_said() {
        let temp = Temp::new();
        let editor = temp.open();
        let listed = voices();
        assert_eq!(listed.len(), 15);
        let asked = voice_model(temp.root(), ROOMY);
        assert!(asked.refusal.is_empty() && !asked.ready);
        assert!(asked.bytes > 340_000_000 && asked.bytes < 345_000_000);
        assert!(asked.question.contains("342 MB"));
        let speeds = speech_speeds();
        assert!(speeds.slowest < 1.0 && speeds.fastest > 1.0);

        let text = editor
            .add_text("Hello from Accra.".to_owned(), String::new(), 500_000)
            .unwrap();
        assert_eq!(editor.speech_line_count(text.clone()).unwrap(), 1);
        assert_eq!(editor.speech_line_count("nowhere".to_owned()).unwrap(), 0);
        let heard = Arc::new(Heard::default());
        let refused = editor
            .speak(text, ROOMY, "af_heart".to_owned(), 1.0, heard.clone())
            .unwrap_err();
        assert!(
            refused.to_string().contains("is not on this device"),
            "{refused}"
        );
        assert!(
            editor
                .speak("nowhere".to_owned(), ROOMY, String::new(), 1.0, heard)
                .is_err()
        );
        assert!(sounds(&editor).is_empty());
        assert!(
            voice_sample(
                temp.root(),
                ROOMY,
                "af_heart".to_owned(),
                1.0,
                Arc::new(Heard::default())
            )
            .is_err()
        );
    }

    #[test]
    fn a_small_phone_is_refused_at_every_door_and_the_choice_is_kept() {
        let temp = Temp::new();
        let editor = temp.open();
        let model = voice_model(temp.root(), SMALL);
        assert!(model.refusal.contains("does not have enough memory"));
        let heard = Arc::new(Heard::default());
        let no = |error: EditorError| error.to_string().contains("does not have enough memory");
        assert!(no(
            download_voice_model(temp.root(), SMALL, heard.clone()).unwrap_err()
        ));
        assert!(no(voice_sample(
            temp.root(),
            SMALL,
            String::new(),
            1.0,
            heard.clone()
        )
        .unwrap_err()));
        let text = editor
            .add_text("Hello.".to_owned(), String::new(), 0)
            .unwrap();
        assert!(no(editor
            .speak(text, SMALL, String::new(), 1.0, heard)
            .unwrap_err()));
        assert!(sounds(&editor).is_empty());

        let first = voice_choice(temp.root());
        assert_eq!((first.voice.as_str(), first.speed), ("af_heart", 1.0));
        set_voice_choice(
            temp.root(),
            VoiceChoice {
                voice: "bf_emma".to_owned(),
                speed: 1.2,
            },
        )
        .unwrap();
        let kept = voice_choice(temp.root());
        assert_eq!((kept.voice.as_str(), kept.speed), ("bf_emma", 1.2));
        assert!(
            set_voice_choice(
                temp.root(),
                VoiceChoice {
                    voice: "zz".to_owned(),
                    speed: 1.0
                }
            )
            .is_err()
        );
    }

    /// With the model beside the checkout: a text clip is said and its
    /// sound lands under it, as the phone's Make does it.
    #[test]
    fn a_text_clip_is_said_and_lands_under_it() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/kokoro-82m");
        if !source.join("kokoro-v1_0.pth").is_file() {
            return;
        }
        let files: Vec<_> = std::fs::read_dir(&source)
            .unwrap()
            .filter_map(|entry| Some(entry.ok()?.file_name()))
            .collect();
        let temp = Temp::new();
        let editor = temp.open();
        let models = Home::at(temp.root()).unwrap().models().join("kokoro-82m");
        std::fs::create_dir_all(&models).unwrap();
        for file in files {
            let real = std::fs::canonicalize(source.join(&file)).unwrap();
            std::fs::hard_link(&real, models.join(&file))
                .or_else(|_| std::fs::copy(&real, models.join(&file)).map(drop))
                .unwrap();
        }
        assert!(voice_model(temp.root(), ROOMY).ready);

        let text = editor
            .add_text("Hello from Accra.".to_owned(), String::new(), 500_000)
            .unwrap();
        let heard = Arc::new(Heard::default());
        let landed = editor
            .speak(text, ROOMY, "af_heart".to_owned(), 1.0, heard.clone())
            .unwrap();
        assert_eq!(landed, 1);
        assert_eq!(
            *heard.0.lock().unwrap(),
            [(VoiceStage::Loading, 0, 0), (VoiceStage::Speaking, 1, 1)]
        );
        let placed = sounds(&editor);
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].0, 500_000);
        assert!(placed[0].1 > 500_000, "{} us of speech", placed[0].1);
        // The model was let go after the job.
        assert!(VOICE.lock().unwrap().is_none());
        editor.undo().unwrap();
        assert!(sounds(&editor).is_empty());
    }
}
