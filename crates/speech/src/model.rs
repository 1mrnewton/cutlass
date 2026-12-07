//! The speech models a device can use: the catalogue ([`MODELS`]), each
//! one's download, the file Cutlass packs from Parakeet's, and loading.
//!
//! Every model comes from its Hugging Face page at a fixed revision, each
//! file checked against the SHA-256 that page publishes. The user is asked
//! first ([`SpeechModel::question`]), and a stopped download keeps its
//! pieces and the next one continues from them. Each model has its own
//! folder in `Models`, named by its id.
//!
//! Parakeet's download is the model as NVIDIA publishes it, in 32-bit
//! floats. Cutlass runs it in bytes, so it writes its own file from the
//! download (0.65 GB) and loads from that. Once that file has loaded, the
//! files only an older build reads are removed from Cutlass's own folder:
//! the download, a finished download's leftover pieces, and the checkpoint
//! older builds copied into the temp folder. An older build then offers
//! the download again instead of loading; nothing else is lost. A copy
//! anywhere else, such as a checkout's `local-files`, is never touched.
//!
//! Whisper is read as OpenAI publishes it, in 16-bit floats, and made into
//! bytes as it loads.

use std::path::{Path, PathBuf};

use cutlass_download::{ModelFile, fetch_model};
use cutlass_transcription::{
    ModelError, ParakeetUnified, Pcm, Precision, RecognizeError, Recognizer, Utterance, Whisper,
};

use crate::languages::WHISPER_LANGUAGES;

/// Parakeet's one file, as NVIDIA publishes it.
pub const SPEECH: ModelFile = ModelFile {
    folder: "parakeet-unified-en-0.6b",
    file: "parakeet-unified-en-0.6b.nemo",
    url: "https://huggingface.co/nvidia/parakeet-unified-en-0.6b/resolve/\
          fe53cd885760c96b6a5f51a0bfd362cb4584a98b/parakeet-unified-en-0.6b.nemo",
    sha256: "ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b",
    bytes: 2_474_055_680,
};

/// Whisper's folder, and its files' revision on Hugging Face.
const WHISPER_FOLDER: &str = "whisper-large-v3-turbo";
macro_rules! whisper_url {
    ($file:literal) => {
        concat!(
            "https://huggingface.co/openai/whisper-large-v3-turbo/resolve/",
            "41f01f3fe87f28c78e2fbf8b568835947dd65ed9/",
            $file
        )
    };
}

/// The files Whisper loads: its weights, its tokens, and the settings
/// that name its suppressed tokens and the heads that time words.
const WHISPER_FILES: &[ModelFile] = &[
    ModelFile {
        folder: WHISPER_FOLDER,
        file: "tokenizer.json",
        url: whisper_url!("tokenizer.json"),
        sha256: "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
        bytes: 2_710_337,
    },
    ModelFile {
        folder: WHISPER_FOLDER,
        file: "generation_config.json",
        url: whisper_url!("generation_config.json"),
        sha256: "cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c",
        bytes: 3_772,
    },
    ModelFile {
        folder: WHISPER_FOLDER,
        file: "model.safetensors",
        url: whisper_url!("model.safetensors"),
        sha256: "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
        bytes: 1_617_824_864,
    },
];

/// Which recognizer a catalogue entry loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Parakeet,
    Whisper,
}

/// A speech model in the catalogue.
#[derive(Clone, Copy, Debug)]
pub struct SpeechModel {
    /// Its id in settings, in caption records and over MCP, and its folder
    /// in `Models`.
    pub id: &'static str,
    /// Its name for the user.
    pub name: &'static str,
    /// Its name where there is little room, such as a choice in a row.
    pub short: &'static str,
    /// What it is good at, in a few words for the picker.
    pub note: &'static str,
    /// Its license, by name.
    pub license: &'static str,
    /// The languages it hears, by code and name; the first is the one it
    /// hears when no other is asked for. More than one means the user may
    /// pick one, or leave it to the model to tell.
    pub languages: &'static [(&'static str, &'static str)],
    pub kind: Kind,
    files: &'static [ModelFile],
}

/// Entries are the same when their ids are.
impl PartialEq for SpeechModel {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for SpeechModel {}

/// Parakeet: English, fast, the default.
pub const PARAKEET: SpeechModel = SpeechModel {
    id: SPEECH.folder,
    name: "Parakeet (English)",
    short: "Parakeet",
    note: "English only. The fastest.",
    license: "NVIDIA Open Model License",
    languages: &[("en", "English")],
    kind: Kind::Parakeet,
    files: &[SPEECH],
};

/// Whisper large-v3-turbo: about a hundred languages.
pub const WHISPER: SpeechModel = SpeechModel {
    id: WHISPER_FOLDER,
    name: "Whisper large-v3-turbo",
    short: "Whisper",
    note: "About a hundred languages.",
    license: "MIT License",
    languages: WHISPER_LANGUAGES,
    kind: Kind::Whisper,
    files: WHISPER_FILES,
};

/// Every speech model, the default first.
pub const MODELS: &[SpeechModel] = &[PARAKEET, WHISPER];

/// The catalogue entry with `id`.
#[must_use]
pub fn find(id: &str) -> Option<&'static SpeechModel> {
    MODELS.iter().find(|model| model.id == id)
}

/// The entry with `id`, or the default when there is none: a setting
/// written by a newer build, or never written.
#[must_use]
pub fn chosen(id: &str) -> &'static SpeechModel {
    find(id).unwrap_or(&PARAKEET)
}

/// The model a choice of `model` (an id, empty for the default) and
/// `language` (a code, empty for the model to tell) picks, and the
/// language it is to hear: `None` for the model's own choice, and for a
/// language the model does not hear. A choice saved by a newer build
/// falls back to the default.
#[must_use]
pub fn choice(model: &str, language: &str) -> (&'static SpeechModel, Option<String>) {
    let model = chosen(model);
    let language =
        Some(language.to_owned()).filter(|code| model.multilingual() && model.hears(code));
    (model, language)
}

/// What the user is asked before Parakeet downloads.
pub const QUESTION: &str = "Transcripts and the assistant's hearing need the \
    speech model, NVIDIA Parakeet (2.5 GB, from Hugging Face, under the NVIDIA Open Model \
    License). Download it?";

impl SpeechModel {
    /// Bytes to download.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    /// What the user is asked before the download starts.
    #[must_use]
    pub fn question(&self) -> String {
        match self.kind {
            Kind::Parakeet => QUESTION.to_owned(),
            Kind::Whisper => format!(
                "Transcripts in this language need the speech model {} ({:.1} GB, from \
                 Hugging Face, under the {}). Download it?",
                self.name,
                self.bytes() as f64 / 1e9,
                self.license
            ),
        }
    }

    /// Whether more than one language can be asked for.
    #[must_use]
    pub fn multilingual(&self) -> bool {
        self.languages.len() > 1
    }

    /// Whether this model hears language `code`.
    #[must_use]
    pub fn hears(&self, code: &str) -> bool {
        self.languages.iter().any(|(known, _)| *known == code)
    }

    /// The model's folder inside a `Models` folder.
    #[must_use]
    pub fn folder(&self, models: &Path) -> PathBuf {
        models.join(self.id)
    }

    /// Whether `dir` holds the model, as downloaded or, for Parakeet, as
    /// packed.
    #[must_use]
    pub fn present(&self, dir: &Path) -> bool {
        match self.kind {
            Kind::Parakeet => dir.join(SPEECH.file).is_file() || ParakeetUnified::packed(dir),
            Kind::Whisper => self.files.iter().all(|file| dir.join(file.file).is_file()),
        }
    }

    /// Download the model into `models`, and pack Parakeet's so the first
    /// transcript does not wait for that. `cancelled` and `fraction` are
    /// as [`fetch_model`]'s, `fraction` over every file; `packing` is
    /// called once the download is in.
    ///
    /// # Errors
    ///
    /// Why the download stopped or failed, in words for the user.
    pub fn download(
        &self,
        models: &Path,
        cancelled: &dyn Fn() -> bool,
        fraction: &dyn Fn(f32),
        packing: &dyn Fn(),
    ) -> Result<(), String> {
        let total = self.bytes().max(1) as f32;
        let mut done = 0;
        for file in self.files {
            let before = done as f32;
            fetch_model(file, models, cancelled, &|part| {
                fraction((before + part * file.bytes as f32) / total);
            })?;
            done += file.bytes;
        }
        if self.kind == Kind::Parakeet {
            packing();
            // A load writes the packed file, checks it, and clears the
            // download.
            return load_parakeet(&self.folder(models), true)
                .map(drop)
                .map_err(|_| "the speech model could not be prepared".to_owned());
        }
        Ok(())
    }

    /// Load the model from `dir`. The encoder runs on the GPU where
    /// [`GPU_FIRST`] says it may and it passes its check, and on the CPU
    /// otherwise; [`Speech::engine`] says which. `owned` says `dir` is
    /// Cutlass's own folder in `Models`, where Parakeet's files that only
    /// older builds read are cleared.
    ///
    /// # Errors
    ///
    /// Why the model did not load.
    pub fn load(&self, dir: &Path, owned: bool) -> Result<Speech, ModelError> {
        match self.kind {
            Kind::Parakeet => load_parakeet(dir, owned).map(Speech::Parakeet),
            Kind::Whisper => {
                let gpu = if GPU_FIRST {
                    Whisper::on_gpu(dir).ok()
                } else {
                    None
                };
                gpu.map_or_else(|| Whisper::load(dir, Precision::Bytes), Ok)
                    .map(Speech::Whisper)
            }
        }
    }
}

/// A loaded speech model.
pub enum Speech {
    Parakeet(ParakeetUnified),
    Whisper(Whisper),
}

impl Speech {
    /// The catalogue entry it was loaded from.
    #[must_use]
    pub fn model(&self) -> &'static SpeechModel {
        match self {
            Self::Parakeet(_) => &PARAKEET,
            Self::Whisper(_) => &WHISPER,
        }
    }

    /// Where its encoder runs, for a log.
    #[must_use]
    pub fn engine(&self) -> &str {
        match self {
            Self::Parakeet(model) => model.engine(),
            Self::Whisper(model) => model.engine(),
        }
    }

    /// The code of the language the last clip was heard in: the only one
    /// a one-language model hears, else the one it was told or detected.
    /// `None` when a many-language model has heard no speech yet.
    #[must_use]
    pub fn heard_language(&self) -> Option<String> {
        match self {
            Self::Parakeet(_) => PARAKEET
                .languages
                .first()
                .map(|(code, _)| (*code).to_owned()),
            Self::Whisper(model) => model.heard_language(),
        }
    }

    /// The model it is and the language it last heard in, for a caption
    /// to record, so Re-run captions hears with the same.
    #[must_use]
    pub fn heard_by(&self) -> cutlass_session::HeardBy {
        cutlass_session::HeardBy {
            model: self.model().id.to_owned(),
            language: self.heard_language().unwrap_or_default(),
        }
    }

    /// Hear `language` by its code, or with `None` the model's own choice:
    /// the only language it hears, or the one it tells in the first 30 s.
    /// A code it does not hear changes nothing and answers `false`.
    pub fn set_language(&mut self, language: Option<&str>) -> bool {
        match self {
            Self::Parakeet(_) => language.is_none_or(|code| PARAKEET.hears(code)),
            Self::Whisper(model) => model.set_language(language),
        }
    }
}

impl Recognizer for Speech {
    fn sample_rate(&self) -> u32 {
        match self {
            Self::Parakeet(model) => model.sample_rate(),
            Self::Whisper(model) => model.sample_rate(),
        }
    }

    fn recognize(&self, pcm: &Pcm) -> Result<Vec<Utterance>, RecognizeError> {
        match self {
            Self::Parakeet(model) => model.recognize(pcm),
            Self::Whisper(model) => model.recognize(pcm),
        }
    }
}

/// Whether Parakeet is in `dir`, as downloaded or as packed.
#[must_use]
pub fn has_model(dir: &Path) -> bool {
    PARAKEET.present(dir)
}

/// Parakeet's folder inside a `Models` folder.
#[must_use]
pub fn folder(models: &Path) -> PathBuf {
    PARAKEET.folder(models)
}

/// Download Parakeet into `models` and pack it: [`SpeechModel::download`].
///
/// # Errors
///
/// Why the download stopped or failed, in words for the user.
pub fn download(
    models: &Path,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
    packing: &dyn Fn(),
) -> Result<(), String> {
    PARAKEET.download(models, cancelled, fraction, packing)
}

/// The files in a Parakeet folder that only an older build reads, once the
/// packed file is there.
fn superseded(dir: &Path) -> [PathBuf; 3] {
    [
        dir.join(SPEECH.file),
        dir.join(format!("{}.partial", SPEECH.file)),
        dir.join(format!("{}.partial.pieces", SPEECH.file)),
    ]
}

/// Whether the encoder tries the GPU before the CPU. On Apple's devices it
/// does, through Metal, once the shaders pass their check; when that fails
/// the CPU loads instead. Measured 30 Nov 2026 on 30 s of speech with
/// Parakeet, the same words: the M5 Pro encodes in 0.20 s against the
/// CPU's 0.40 s in bytes, the iPhone 16 Pro Max in 0.68 s against 0.83 to
/// 0.92 s; Whisper on 60 s of speech on the M5 Pro took 3.4 s in all
/// against 7.0 s on the CPU. Older iPhones are not measured. Elsewhere the
/// path is not yet measured on real devices, and a Vulkan or Direct3D
/// driver that aborts would take the editor with it.
const GPU_FIRST: bool = cfg!(target_vendor = "apple");

/// Load Parakeet from `dir`, writing the packed file first when only the
/// download is there.
///
/// # Errors
///
/// Why it did not load.
pub fn load(dir: &Path, owned: bool) -> Result<ParakeetUnified, ModelError> {
    load_parakeet(dir, owned)
}

fn load_parakeet(dir: &Path, owned: bool) -> Result<ParakeetUnified, ModelError> {
    let download = dir.join(SPEECH.file);
    if !ParakeetUnified::packed(dir) && download.is_file() {
        // A packed file that cannot be written (a full disk) is not a
        // model that cannot load: the download still does.
        let _ = ParakeetUnified::pack(dir);
    }
    if ParakeetUnified::packed(dir) {
        let gpu = if GPU_FIRST {
            ParakeetUnified::from_packed_on_gpu(dir).ok()
        } else {
            None
        };
        match gpu.map_or_else(|| ParakeetUnified::from_packed(dir), Ok) {
            Ok(model) => {
                if owned {
                    for file in superseded(dir) {
                        let _ = std::fs::remove_file(file);
                    }
                    // Written by builds before 29 Nov 2026, which copied
                    // the checkpoint out of the download to read it.
                    let _ = std::fs::remove_file(
                        std::env::temp_dir().join("cutlass-parakeet-unified-en-0.6b.ckpt"),
                    );
                }
                return Ok(model);
            }
            // A packed file this build does not read, such as one from a
            // version with another format. Without it the download makes a
            // new one, or the model is offered for download again.
            Err(_) => {
                let _ = std::fs::remove_file(dir.join(ParakeetUnified::PACKED));
            }
        }
    }
    ParakeetUnified::cpu(dir)
}

#[cfg(test)]
mod tests {
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cutlass-speech-model-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_catalogue_names_each_model_once_and_falls_back_to_parakeet() {
        use super::{MODELS, PARAKEET, WHISPER, chosen, find};

        for (at, model) in MODELS.iter().enumerate() {
            assert!(MODELS.iter().skip(at + 1).all(|other| other.id != model.id));
            assert!(model.files.iter().all(|file| file.folder == model.id));
            assert!(model.files.iter().all(|file| file.url.ends_with(file.file)));
            assert_eq!(find(model.id), Some(model));
        }
        assert_eq!(chosen("a model from a newer build"), &PARAKEET);
        assert_eq!(super::choice("", ""), (&PARAKEET, None));
        assert_eq!(super::choice(PARAKEET.id, "fr"), (&PARAKEET, None));
        assert_eq!(super::choice(WHISPER.id, ""), (&WHISPER, None));
        assert_eq!(super::choice(WHISPER.id, "xx"), (&WHISPER, None));
        assert_eq!(
            super::choice(WHISPER.id, "fr"),
            (&WHISPER, Some("fr".to_owned()))
        );
        assert!(!PARAKEET.multilingual() && PARAKEET.hears("en"));
        assert!(WHISPER.multilingual() && WHISPER.hears("yue") && !WHISPER.hears("xx"));
        assert_eq!(WHISPER.languages.len(), 100);
        assert_eq!(WHISPER.bytes(), 1_620_538_973);
        assert!(WHISPER.question().contains("1.6 GB"));
    }

    #[test]
    fn whisper_is_present_only_with_every_file() {
        let dir = scratch("whisper");
        let files = super::WHISPER.files;
        for file in &files[..files.len() - 1] {
            std::fs::write(dir.join(file.file), b"{}").unwrap();
            assert!(!super::WHISPER.present(&dir));
        }
        std::fs::write(dir.join(files[files.len() - 1].file), b"").unwrap();
        assert!(super::WHISPER.present(&dir));
        // Present, and not a model: it does not load.
        assert!(super::WHISPER.load(&dir, true).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Whisper in the checkout's `local-files` loads through the catalogue,
    /// on the Mac's GPU, and takes a language. Skipped without it.
    #[test]
    fn whisper_loads_through_the_catalogue() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(super::WHISPER.id);
        if !super::WHISPER.present(&dir) {
            cutlass_transcription::weights_missing("whisper-large-v3-turbo");
            return;
        }
        let mut speech = super::WHISPER.load(&dir, false).unwrap();
        assert_eq!(speech.model(), &super::WHISPER);
        if cfg!(target_os = "macos") {
            assert_ne!(speech.engine(), "cpu");
        }
        assert!(speech.set_language(Some("fr")));
        assert!(!speech.set_language(Some("xx")));
        assert!(speech.set_language(None));
    }

    #[test]
    fn a_packed_file_that_does_not_load_is_removed_so_the_model_is_offered_again() {
        use cutlass_transcription::ParakeetUnified;

        let dir = scratch("bad");
        assert!(!super::has_model(&dir));
        assert!(super::load(&dir, true).is_err());
        std::fs::write(dir.join(ParakeetUnified::PACKED), b"an older format").unwrap();
        assert!(super::has_model(&dir));
        assert!(super::load(&dir, true).is_err());
        assert!(!super::has_model(&dir));
        // A download that is not a model does not load either, and is
        // left for the downloader's checksum to judge.
        std::fs::write(dir.join(super::SPEECH.file), b"not an archive").unwrap();
        assert!(super::load(&dir, true).is_err());
        // A download that did not load is not removed.
        assert!(dir.join(super::SPEECH.file).is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// With the real model: the first load writes the packed file and, in
    /// a folder Cutlass owns, removes what only older builds read; in any
    /// other folder it removes nothing. The packed file alone then loads.
    #[test]
    fn the_first_load_packs_and_an_owned_folder_then_drops_the_old_files() {
        use cutlass_transcription::ParakeetUnified;

        let real = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(super::SPEECH.folder)
            .join(super::SPEECH.file);
        let dir = scratch("real");
        // A second name for the same file, so nothing is copied.
        if !real.is_file() || std::fs::hard_link(&real, dir.join(super::SPEECH.file)).is_err() {
            cutlass_transcription::weights_missing("the speech model");
            eprintln!("skipped: the speech model is missing or on another volume");
            std::fs::remove_dir_all(dir).unwrap();
            return;
        }
        let old = super::superseded(&dir);
        for leftover in &old[1..] {
            std::fs::write(leftover, b"pieces of an earlier download").unwrap();
        }
        // Not Cutlass's folder: everything stays.
        drop(super::load(&dir, false).unwrap());
        assert!(ParakeetUnified::packed(&dir));
        assert!(old.iter().all(|file| file.is_file()));
        // Cutlass's folder: the old files go. The download here is a
        // second name, so only that name is removed.
        drop(super::load(&dir, true).unwrap());
        assert!(old.iter().all(|file| !file.exists()));
        assert!(real.is_file());
        assert!(super::has_model(&dir));
        drop(super::load(&dir, true).unwrap());
        // Another file in the folder is not the model's to remove.
        std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
        drop(super::load(&dir, true).unwrap());
        assert!(dir.join("notes.txt").is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The model in the checkout's `local-files` loads on the Mac's GPU
    /// through `load`, its packed file left alone. Skipped without it.
    #[test]
    fn on_a_mac_the_model_loads_on_metal() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(super::SPEECH.folder);
        if !cutlass_transcription::ParakeetUnified::packed(&dir) {
            return;
        }
        let model = super::load(&dir, false).unwrap();
        if cfg!(target_os = "macos") {
            assert!(model.engine().contains("Metal"), "{}", model.engine());
        } else {
            assert_eq!(model.engine(), "CPU");
        }
    }
}
