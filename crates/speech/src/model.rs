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

use cutlass_download::{ModelFile, fetch_model, one_at_a_time, room_for};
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

/// Whisper's encoder compiled for Core ML is on Cutlass's own server
/// (`assets.cutlass.sh`, 7 Dec 2026): on Apple's devices it downloads with
/// Whisper ([`SpeechModel::download`]), and a device that already has
/// Whisper is offered it once ([`SpeechModel::speedup`]).
pub const WHISPER_COREML_HOSTED: bool = true;

/// The file in Whisper's `coreml` folder that says the user turned the
/// faster encoder down, so it is not offered again.
const NOT_WANTED: &str = "not-wanted";

/// The address of a Core ML encoder file on Cutlass's server: Cutlass made
/// these files, so its server is their author's address too.
macro_rules! coreml_url {
    ($folder:literal, $sha:literal, $file:literal) => {
        concat!(
            "https://assets.cutlass.sh/models/whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc",
            $folder,
            "/",
            $sha,
            "/",
            $file
        )
    };
}

/// Whisper's encoder as `tools/whisper-coreml` converts and compiles it
/// from the weights above (coremltools 9.0, its default `--layout ane`, 7 Dec
/// 2026): the five files of
/// `coreml/WhisperEncoder.mlmodelc` beside Whisper's own, 1.27 GB, each with
/// the MIT License beside it on the server.
pub const WHISPER_COREML_FILES: &[ModelFile] = &[
    ModelFile {
        folder: "whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc/analytics",
        file: "coremldata.bin",
        url: coreml_url!(
            "/analytics",
            "9b39fbaeed1f8f8eceb1a8adddf013952833b28f0e931a744b01a15041f05854",
            "coremldata.bin"
        ),
        sha256: "9b39fbaeed1f8f8eceb1a8adddf013952833b28f0e931a744b01a15041f05854",
        bytes: 243,
    },
    ModelFile {
        folder: "whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc",
        file: "coremldata.bin",
        url: coreml_url!(
            "",
            "d3037e95f6184863fdab2d22a9f741f3e916059e68a516b3bf7759289a2249bb",
            "coremldata.bin"
        ),
        sha256: "d3037e95f6184863fdab2d22a9f741f3e916059e68a516b3bf7759289a2249bb",
        bytes: 516,
    },
    ModelFile {
        folder: "whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc",
        file: "metadata.json",
        url: coreml_url!(
            "",
            "201fab20e3befe338aec1f76be52303f24a13f2abdd5f1d975b11b6c55fa9cc1",
            "metadata.json"
        ),
        sha256: "201fab20e3befe338aec1f76be52303f24a13f2abdd5f1d975b11b6c55fa9cc1",
        bytes: 2_220,
    },
    ModelFile {
        folder: "whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc",
        file: "model.mil",
        url: coreml_url!(
            "",
            "7d33b82c780a03ce6cd3245eb35cee0e84aa27b97c594dec1acbbdf3085d420c",
            "model.mil"
        ),
        sha256: "7d33b82c780a03ce6cd3245eb35cee0e84aa27b97c594dec1acbbdf3085d420c",
        bytes: 3_695_134,
    },
    ModelFile {
        folder: "whisper-large-v3-turbo/coreml/WhisperEncoder.mlmodelc/weights",
        file: "weight.bin",
        url: coreml_url!(
            "/weights",
            "4e8bcac548d96346230de78ee0333a58b1c40fee18b92bdb01ca184aaa8e6b13",
            "weight.bin"
        ),
        sha256: "4e8bcac548d96346230de78ee0333a58b1c40fee18b92bdb01ca184aaa8e6b13",
        bytes: 1_273_974_400,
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
        self.files
            .iter()
            .chain(self.extra_files())
            .map(|file| file.bytes)
            .sum()
    }

    /// The files that download with the model on this device beyond its
    /// own: Whisper's Core ML encoder on Apple's devices, once hosted.
    #[must_use]
    pub fn extra_files(&self) -> &'static [ModelFile] {
        if self.kind == Kind::Whisper && cfg!(target_vendor = "apple") && WHISPER_COREML_HOSTED {
            WHISPER_COREML_FILES
        } else {
            &[]
        }
    }

    /// When the model in `dir` (its folder in `Models`) is here but its
    /// faster encoder is not, and the user has not turned it down: the
    /// bytes still to download. `None` otherwise, and on devices where
    /// there is no faster encoder.
    #[must_use]
    pub fn speedup(&self, dir: &Path) -> Option<u64> {
        let extra = self.extra_files();
        if extra.is_empty() || !self.present(dir) || speedup_declined(dir) {
            return None;
        }
        let missing: u64 = extra
            .iter()
            .filter(|file| !in_model_folder(file, dir))
            .map(|file| file.bytes)
            .sum();
        (missing > 0).then_some(missing)
    }

    /// What the user is asked before the faster encoder downloads, for
    /// `bytes` still to come ([`Self::speedup`]).
    #[must_use]
    pub fn speedup_question(&self, bytes: u64) -> String {
        format!(
            "{} hears speech several times faster on this device's Neural Engine. That \
             needs one more download ({:.1} GB, from Cutlass's own server, under the MIT \
             License). Download it?",
            self.name,
            bytes as f64 / 1e9
        )
    }

    /// The user turned the faster encoder down for the model in `dir`: it
    /// is not offered again. Whisper's own download still brings it.
    pub fn decline_speedup(&self, dir: &Path) {
        let folder = crate::fast::folder(dir);
        let written = std::fs::create_dir_all(&folder)
            .and_then(|()| std::fs::write(folder.join(NOT_WANTED), b""));
        if let Err(error) = written {
            cutlass_logger::warn!("the faster encoder's refusal was not kept: {error}");
        }
    }

    /// What the user is asked before the download starts.
    #[must_use]
    pub fn question(&self) -> String {
        match self.kind {
            Kind::Parakeet => QUESTION.to_owned(),
            Kind::Whisper if !self.extra_files().is_empty() => format!(
                "Transcripts in this language need the speech model {} ({:.1} GB, from \
                 Hugging Face, under the {}; that includes a faster encoder for this \
                 device's Neural Engine). Download it?",
                self.name,
                self.bytes() as f64 / 1e9,
                self.license
            ),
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
        let dir = self.folder(models);
        one_at_a_time(&dir, cancelled, fraction, |fraction| {
            self.download_rest(models, cancelled, fraction, packing)
        })
    }

    /// [`Self::download`], once no other project is at it.
    fn download_rest(
        &self,
        models: &Path,
        cancelled: &dyn Fn() -> bool,
        fraction: &dyn Fn(f32),
        packing: &dyn Fn(),
    ) -> Result<(), String> {
        // Packed by the one waited for, which then cleared its download.
        if self.kind == Kind::Parakeet && ParakeetUnified::packed(&self.folder(models)) {
            return Ok(());
        }
        // A file already in place came in whole and checked: only the rest
        // download, so a device that has Whisper fetches just its encoder.
        let wanted: Vec<&ModelFile> = self
            .files
            .iter()
            .chain(self.extra_files())
            .filter(|file| !in_place(file, models))
            .collect();
        // All of them or none: asked file by file, Whisper's first 1.6 GB
        // came in before its last file was refused.
        room_for(wanted.iter().copied(), models)?;
        let total = wanted.iter().map(|file| file.bytes).sum::<u64>().max(1) as f32;
        let mut done = 0;
        for file in wanted {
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

    /// Load the model from `dir`. Whisper's encoder runs on Core ML on
    /// Apple's devices when the compiled encoder is in `dir/coreml` and its
    /// rows have matched ours on this device ([`crate::fast`]). Otherwise
    /// the encoder runs on the GPU where [`GPU_FIRST`] says it may and it
    /// passes its check, and on the CPU otherwise; [`Speech::engine`] says
    /// which. `owned` says `dir` is
    /// Cutlass's own folder in `Models`, where Parakeet's files that only
    /// older builds read are cleared.
    ///
    /// # Errors
    ///
    /// Why the model did not load.
    pub fn load(&self, dir: &Path, owned: bool) -> Result<Speech, ModelError> {
        self.load_telling(dir, owned, &|| {})
    }

    /// [`Self::load`], calling `first_time` before work this device does
    /// only on a model's first launch: on Apple's devices, Core ML
    /// compiling Whisper's encoder for the Neural Engine and the check of
    /// its rows against ours ([`crate::fast`]), 15 to 50 s, which Core ML
    /// did again on the next load in the same process. A shell can say why
    /// the load takes long. Loads in later launches, and every load
    /// elsewhere, never call it.
    ///
    /// # Errors
    ///
    /// Why the model did not load.
    pub fn load_telling(
        &self,
        dir: &Path,
        owned: bool,
        first_time: &dyn Fn(),
    ) -> Result<Speech, ModelError> {
        #[cfg(not(target_vendor = "apple"))]
        let _ = first_time;
        match self.kind {
            Kind::Parakeet => {
                load_parakeet(dir, owned).map(|model| Speech::Parakeet(Box::new(model)))
            }
            Kind::Whisper => {
                #[cfg(target_vendor = "apple")]
                if let Some(model) = whisper_on_core_ml(dir, owned, first_time) {
                    return Ok(Speech::Whisper(Box::new(model)));
                }
                let gpu = if GPU_FIRST {
                    Whisper::on_gpu(dir).ok()
                } else {
                    None
                };
                gpu.map_or_else(|| Whisper::load(dir, Precision::Bytes), Ok)
                    .map(|model| Speech::Whisper(Box::new(model)))
            }
        }
    }
}

/// A loaded speech model.
pub enum Speech {
    Parakeet(Box<ParakeetUnified>),
    Whisper(Box<Whisper>),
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
        self.recognize_until(pcm, &|| false)
    }

    fn recognize_until(
        &self,
        pcm: &Pcm,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<Utterance>, RecognizeError> {
        match self {
            Self::Parakeet(model) => model.recognize_until(pcm, stop),
            Self::Whisper(model) => {
                let started = std::time::Instant::now();
                let mut stages = cutlass_transcription::WhisperStages::default();
                let heard = model.recognize_timed(pcm, &mut stages, stop);
                if heard == Err(RecognizeError::Stopped) {
                    return heard;
                }
                cutlass_logger::info!(
                    "Whisper on {} heard {:.1} s in {:.2} s: mel {:.2}, encoder {:.2} over {} windows, decoder {:.2}, word times {:.2}",
                    model.engine(),
                    pcm.samples.len() as f32 / pcm.sample_rate.max(1) as f32,
                    started.elapsed().as_secs_f32(),
                    stages.mel.as_secs_f32(),
                    stages.encoder.as_secs_f32(),
                    stages.windows,
                    stages.decoder.as_secs_f32(),
                    stages.words.as_secs_f32()
                );
                heard
            }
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

/// The Core ML compute units Whisper's encoder asks for on this device, by
/// [`cutlass_platform_apple::ComputeUnits::name`]; `CUTLASS_COREML_UNITS`
/// (`ane`, `gpu`, `all`, `cpu`, or `off` for our own encoder) overrides it,
/// for the benches.
#[cfg(target_vendor = "apple")]
fn core_ml_units() -> Option<cutlass_platform_apple::ComputeUnits> {
    use cutlass_platform_apple::ComputeUnits;
    match std::env::var("CUTLASS_COREML_UNITS") {
        Ok(name) => ComputeUnits::named(&name),
        Err(_) => Some(DEFAULT_UNITS),
    }
}

/// The default compute units for Whisper's encoder on Core ML: the CPU and
/// the Neural Engine. Measured 7 Dec 2026 on 60 s of English with the
/// shipped model, encoder per 30 s window in a recognition: the iPhone 16
/// Pro Max 0.55 s (our Metal encoder 3.7 s; Core ML's CPU 2.1 s; its GPU
/// gave rows that are not finite and failed the check); the M5 Pro 0.37 s
/// (its GPU 0.45 s, our Metal encoder 0.81 s), and the least memory on
/// both.
#[cfg(target_vendor = "apple")]
const DEFAULT_UNITS: cutlass_platform_apple::ComputeUnits =
    cutlass_platform_apple::ComputeUnits::CpuAndNeuralEngine;

/// Whether `file` is in `models` whole: a download is renamed into place
/// only once its checksum matched, so its size is enough.
fn in_place(file: &ModelFile, models: &Path) -> bool {
    std::fs::metadata(models.join(file.folder).join(file.file))
        .is_ok_and(|found| found.is_file() && found.len() == file.bytes)
}

/// Whether the user turned the faster encoder down for Whisper in `dir`.
fn speedup_declined(dir: &Path) -> bool {
    crate::fast::folder(dir).join(NOT_WANTED).is_file()
}

/// Whether the Core ML encoder in Whisper's folder `dir` is complete: a
/// download still coming in leaves files missing, and Core ML is not asked
/// to load it.
#[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
fn core_ml_complete(dir: &Path) -> bool {
    WHISPER_COREML_FILES
        .iter()
        .all(|file| in_model_folder(file, dir))
}

/// Whether `file`, one of Whisper's extra files, is whole in Whisper's
/// folder `dir`, whatever that folder is named.
fn in_model_folder(file: &ModelFile, dir: &Path) -> bool {
    let inside = file
        .folder
        .strip_prefix(WHISPER.id)
        .unwrap_or(file.folder)
        .trim_start_matches('/');
    std::fs::metadata(dir.join(inside).join(file.file))
        .is_ok_and(|found| found.is_file() && found.len() == file.bytes)
}

/// Whisper with its encoder on Core ML, when the compiled encoder is in
/// `dir`'s [`crate::fast::FOLDER`] and its rows have matched ours on this
/// device ([`crate::fast::trusted`], remembered when `owned`). `None`
/// sends the caller to our own encoder. `first_time` is called before a
/// load whose check has not been recorded for this case or ran in this
/// process ([`crate::fast::first_time`]): a load that compiles the encoder
/// for this device.
#[cfg(target_vendor = "apple")]
fn whisper_on_core_ml(dir: &Path, owned: bool, first_time: &dyn Fn()) -> Option<Whisper> {
    use crate::fast;

    let path = fast::folder(dir).join(fast::MODEL);
    if !path.is_dir() || !core_ml_complete(dir) {
        return None;
    }
    let units = core_ml_units()?;
    let case = fast::Record {
        fingerprint: fast::fingerprint(&path)?,
        system: cutlass_platform_apple::os_version(),
        units: units.name().to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        verdict: fast::Verdict::Pending,
        relative: 0.0,
    };
    if fast::read_record(dir)
        .is_some_and(|found| found.same_case(&case) && found.verdict != fast::Verdict::Passed)
    {
        return None;
    }
    if fast::first_time(dir, &case) {
        first_time();
    }
    let started = std::time::Instant::now();
    let encoder = crate::coreml::CoreMlEncoder::load(&path, units).ok()?;
    cutlass_logger::info!(
        "Whisper's Core ML encoder loaded for {} in {:.2} s",
        units.name(),
        started.elapsed().as_secs_f32()
    );
    let trusted = fast::trusted(dir, &case, owned, || {
        let started = std::time::Instant::now();
        let probe = Whisper::mel_windows(&Whisper::probe_samples(), 1);
        let found = Whisper::check_fast_encoder(dir, &encoder, &probe).ok();
        cutlass_logger::info!(
            "Whisper's Core ML encoder checked in {:.2} s: {found:?}",
            started.elapsed().as_secs_f32()
        );
        found
    });
    if !trusted {
        return None;
    }
    Whisper::with_fast_encoder(dir, Box::new(encoder)).ok()
}

/// Load Parakeet from `dir`, writing the packed file first when only the
/// download is there.
///
/// # Errors
///
/// Why it did not load.
pub fn load(dir: &Path, owned: bool) -> Result<ParakeetUnified, ModelError> {
    load_parakeet(dir, owned)
}

/// The room packing Parakeet takes while it runs: its packed file of
/// 650 MB twice, gathered beside the download and then copied under its
/// name, and some over. The download goes only once the packed file loads.
const PACK_ROOM: u64 = 1_400_000_000;

/// Whether Parakeet may be packed in `dir` now. Without the room for it the
/// model loads from its download, and a later load packs it. Tried all the
/// same, packing filled what was left of the disk, failed unseen, and did
/// so again on every load.
fn room_to_pack(dir: &Path) -> bool {
    cutlass_download::room_to_work(dir, PACK_ROOM)
}

fn load_parakeet(dir: &Path, owned: bool) -> Result<ParakeetUnified, ModelError> {
    let download = dir.join(SPEECH.file);
    if !ParakeetUnified::packed(dir) && download.is_file() && room_to_pack(dir) {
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

    /// The free room the tests' own folders have, by a mark in their names;
    /// every other folder hears `None`. One for all the tests, as only the
    /// first that is set counts.
    fn room(folder: &std::path::Path) -> Option<u64> {
        let name = folder.to_string_lossy();
        [
            ("whisper-room", 3_500_000_000),
            ("pack-short", 1_399_999_999),
            ("pack-fits", 1_400_000_000),
        ]
        .into_iter()
        .find_map(|(mark, free)| name.contains(mark).then_some(free))
    }

    /// Parakeet is packed only where the packed file fits twice over, as
    /// packing writes it: with 3.5 to 3.8 GB free the 2.47 GB download was
    /// let in, and packing then ran the disk out on that load and on every
    /// later one.
    #[test]
    fn parakeet_is_packed_only_with_the_room_packing_takes() {
        cutlass_download::measure_room_with(room);
        assert!(!super::room_to_pack(&scratch("pack-short")));
        assert!(super::room_to_pack(&scratch("pack-fits")));
        // Where no one can tell, it is tried as before.
        assert!(super::room_to_pack(&scratch("pack-unmeasured")));
        // The packed file as it is in the catalogue's mirror of the model,
        // gathered and then copied.
        const { assert!(super::PACK_ROOM >= 2 * 650_400_636) };
        for name in ["pack-short", "pack-fits", "pack-unmeasured"] {
            let _ = std::fs::remove_dir_all(scratch(name));
        }
    }

    /// With the real model and too little room, a load leaves the folder as
    /// it was and still gives the model, from its download. Skipped
    /// without the model in the checkout's `local-files`.
    #[test]
    #[ignore = "loads the 2.47 GB model from its archive"]
    fn a_load_without_the_room_to_pack_writes_nothing_and_still_loads() {
        cutlass_download::measure_room_with(room);
        let real = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files")
            .join(super::SPEECH.folder)
            .join(super::SPEECH.file);
        let dir = scratch("pack-short-real");
        if !real.is_file() || std::fs::hard_link(&real, dir.join(super::SPEECH.file)).is_err() {
            eprintln!("skipped: the speech model is missing or on another volume");
            std::fs::remove_dir_all(dir).unwrap();
            return;
        }
        drop(super::load(&dir, true).unwrap());
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(left, [std::ffi::OsString::from(super::SPEECH.file)]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// 2.9 GB do not fit with room to spare, so it is refused before a byte
    /// is asked for. Asked file by file, its 1.6 GB of weights passed and
    /// came in, and its last file, the 1.27 GB Core ML weights, was refused.
    #[cfg(target_vendor = "apple")]
    #[test]
    fn whisper_is_refused_before_its_first_file_when_all_of_it_does_not_fit() {
        const MARK: &str = "whisper-room";
        cutlass_download::measure_room_with(room);
        let models = scratch(MARK);
        if !super::WHISPER_COREML_HOSTED {
            return;
        }
        assert_eq!(super::WHISPER.bytes(), 2_898_211_486);
        // Were a file let in, stopping at once keeps the test off the net.
        let none = |part: f32| assert!(part <= 0.0, "{part} came in");
        let said = super::WHISPER
            .download(&models, &|| true, &none, &|| {})
            .unwrap_err();
        assert_eq!(
            said,
            "there is not enough free space: the download needs 3.89 GB and 3.50 GB is free"
        );
        let left: Vec<_> = std::fs::read_dir(&models).unwrap().collect();
        assert!(left.is_empty(), "{left:?}");

        let _ = std::fs::remove_dir_all(&models);
    }

    /// Another project is fetching Parakeet: this one waits, and does not
    /// fetch it again once it is packed and its download cleared.
    #[test]
    fn a_model_on_its_way_for_another_project_is_waited_for() {
        let models = scratch("turn");
        let model = &super::PARAKEET;
        let dir = model.folder(&models);
        std::fs::create_dir_all(&dir).unwrap();
        let (waiting, seen) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let second = super::one_at_a_time(&dir, &|| false, &|_| {}, |fraction| {
                fraction(0.25);
                let models = &models;
                let second = scope.spawn(move || {
                    let from = std::time::Instant::now();
                    let late = || from.elapsed() > std::time::Duration::from_secs(20);
                    let heard = |part| {
                        let _ = waiting.send(part);
                    };
                    model.download(models, &late, &heard, &|| {})
                });
                assert_eq!(seen.recv().unwrap(), 0.25);
                std::fs::write(dir.join(super::ParakeetUnified::PACKED), b"in").unwrap();
                Ok(second)
            })
            .unwrap();
            second.join().unwrap().unwrap();
        });
        assert!(!dir.join(super::SPEECH.file).exists());
        let _ = std::fs::remove_dir_all(&models);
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
        // On Apple's devices Whisper's download brings its Core ML encoder.
        if cfg!(target_vendor = "apple") {
            assert_eq!(WHISPER.bytes(), 1_620_538_973 + 1_277_672_513);
            assert!(WHISPER.question().contains("2.9 GB"));
            assert!(WHISPER.question().contains("Neural Engine"));
        } else {
            assert_eq!(WHISPER.bytes(), 1_620_538_973);
            assert!(WHISPER.question().contains("1.6 GB"));
        }
        assert!(PARAKEET.extra_files().is_empty());
    }

    /// The Core ML files sit in Whisper's folder where the loader looks,
    /// pinned, each at its address on Cutlass's server.
    #[test]
    fn the_core_ml_encoder_files_are_pinned_and_hosted() {
        use super::{WHISPER, WHISPER_COREML_FILES, WHISPER_COREML_HOSTED};

        let model = format!(
            "{}/{}/{}",
            WHISPER.id,
            crate::fast::FOLDER,
            crate::fast::MODEL
        );
        const { assert!(WHISPER_COREML_HOSTED) };
        for file in WHISPER_COREML_FILES {
            assert!(file.folder.starts_with(&model), "{}", file.folder);
            assert_eq!(file.sha256.len(), 64);
            assert!(file.bytes > 0);
            assert_eq!(
                file.url,
                file.mirrored("https://assets.cutlass.sh/models"),
                "{}",
                file.file
            );
        }
        let total: u64 = WHISPER_COREML_FILES.iter().map(|file| file.bytes).sum();
        assert_eq!(total, 1_277_672_513);
        // Not part of what Whisper's download fetches.
        assert!(WHISPER.files.iter().all(|file| file.folder == WHISPER.id));
    }

    /// A device with Whisper is offered its faster encoder for the files
    /// still missing, once: turned down, it is not offered again. Where
    /// there is no faster encoder nothing is offered.
    #[test]
    fn whisper_offers_its_faster_encoder_for_what_is_missing_until_turned_down() {
        use super::{WHISPER, WHISPER_COREML_FILES};

        let dir = scratch("speedup").join(WHISPER.id);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            WHISPER.speedup(&dir),
            None,
            "no Whisper, nothing to speed up"
        );
        for file in WHISPER.files {
            std::fs::write(dir.join(file.file), b"").unwrap();
        }
        if !cfg!(target_vendor = "apple") {
            assert_eq!(WHISPER.speedup(&dir), None);
            std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
            return;
        }
        let total: u64 = WHISPER_COREML_FILES.iter().map(|file| file.bytes).sum();
        assert_eq!(WHISPER.speedup(&dir), Some(total));
        // The small files in place, whole: only the weights are still to come.
        let models = dir.parent().unwrap();
        for file in &WHISPER_COREML_FILES[..WHISPER_COREML_FILES.len() - 1] {
            let folder = models.join(file.folder);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join(file.file), vec![0; file.bytes as usize]).unwrap();
        }
        let weights = WHISPER_COREML_FILES.last().unwrap();
        assert_eq!(WHISPER.speedup(&dir), Some(weights.bytes));
        assert!(WHISPER.speedup_question(weights.bytes).contains("1.3 GB"));
        assert!(
            !super::core_ml_complete(&dir),
            "Core ML waits for every file"
        );
        WHISPER.decline_speedup(&dir);
        assert_eq!(WHISPER.speedup(&dir), None);
        assert_eq!(super::PARAKEET.speedup(&dir), None);
        std::fs::remove_dir_all(models).unwrap();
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

    /// Every file under `from` given a second name under `to`, so the
    /// real model is not copied.
    #[cfg(target_vendor = "apple")]
    fn link_tree(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for entry in std::fs::read_dir(from)? {
            let entry = entry?;
            let target = to.join(entry.file_name());
            if entry.file_type()?.is_dir() {
                link_tree(&entry.path(), &target)?;
            } else {
                std::fs::hard_link(entry.path(), target)?;
            }
        }
        Ok(())
    }

    /// With Whisper and its compiled Core ML encoder in the checkout's
    /// `local-files`: the first load in a folder Cutlass owns checks the
    /// encoder against ours and records it, the words come out as on our
    /// encoder, and a recorded failure sends the next load to our encoder.
    #[cfg(target_vendor = "apple")]
    #[test]
    fn whisper_runs_its_encoder_on_core_ml_once_it_is_checked() {
        use cutlass_model::TimeRange;
        use cutlass_transcription::{FileSource, PcmSource, Recognizer};

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        let real = root.join(super::WHISPER.id);
        let wav = root.join("GOOGLE IS BACK! (Gemini 3.8 Flash).wav");
        if !super::WHISPER.present(&real)
            || !crate::fast::folder(&real).join(crate::fast::MODEL).is_dir()
            || !wav.is_file()
        {
            cutlass_transcription::weights_missing("Whisper's Core ML encoder");
            return;
        }
        let dir = scratch("coreml");
        if link_tree(&real, &dir).is_err() {
            eprintln!("skipped: the model is on another volume");
            std::fs::remove_dir_all(dir).unwrap();
            return;
        }
        let _ = std::fs::remove_file(crate::fast::folder(&dir).join("checked.txt"));
        let firsts = std::cell::Cell::new(0);
        let speech = super::WHISPER
            .load_telling(&dir, true, &|| firsts.set(firsts.get() + 1))
            .unwrap();
        assert!(
            speech.engine().starts_with("coreml-"),
            "{}",
            speech.engine()
        );
        assert_eq!(firsts.get(), 1, "the first load says it is the first");
        drop(
            super::WHISPER
                .load_telling(&dir, true, &|| firsts.set(firsts.get() + 1))
                .unwrap(),
        );
        assert_eq!(
            firsts.get(),
            2,
            "a later load in the process that compiled it says so too"
        );
        let record = crate::fast::read_record(&dir).unwrap();
        assert_eq!(record.verdict, crate::fast::Verdict::Passed);
        assert!(record.relative <= crate::fast::LIMIT);
        let pcm = FileSource::new(&wav)
            .read(&TimeRange::new(0, 12_000_000))
            .unwrap();
        let pcm = cutlass_transcription::fit(pcm, 16_000).unwrap();
        let heard = speech.recognize(&pcm).unwrap();
        let words: Vec<&str> = heard[0].words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(
            words[..8],
            [
                "Google", "is", "back.", "They", "just", "dropped", "Gemini", "3.8"
            ]
        );
        drop(speech);
        // A failure on record: our encoder, and the record stays.
        crate::fast::write_record(
            &dir,
            &crate::fast::Record {
                verdict: crate::fast::Verdict::Failed,
                ..record.clone()
            },
        );
        let speech = super::WHISPER.load(&dir, true).unwrap();
        assert!(
            !speech.engine().starts_with("coreml-"),
            "{}",
            speech.engine()
        );
        assert_eq!(
            crate::fast::read_record(&dir).unwrap().verdict,
            crate::fast::Verdict::Failed
        );
        std::fs::remove_dir_all(dir).unwrap();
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
