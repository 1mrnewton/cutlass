//! The AI tools' models a device downloads: each one's folder in `Models`,
//! where it comes from, and getting it.
//!
//! Every file comes from its authors' own release at a fixed revision and
//! is checked against a pinned SHA-256 by `cutlass-download`, as the speech
//! model is. A stopped download keeps its pieces and the next one goes on
//! from them. All are under licences the core may ship (BSD, MIT,
//! Apache-2.0).

use std::path::{Path, PathBuf};

use cutlass_download::{ModelFile, fetch_model, one_at_a_time, room_for};

use crate::tools::{Device, listed};
use cutlass_audio::clean::{
    Denoiser, VOICE_ARCHIVE, VOICE_ARCHIVED, VOICE_ARCHIVED_LIMIT, VOICE_WEIGHTS,
};
use cutlass_vision::{
    BEATS_WEIGHTS, DENOISE_WEIGHTS, DEPTH_WEIGHTS, ENHANCE_WEIGHTS, INTERPOLATE_ARCHIVE,
    INTERPOLATE_WEIGHTS,
};

/// A model one of the AI tools loads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AiModel {
    /// Real-ESRGAN's realesr-general-x4v3 (BSD-3-Clause): Enhance quality.
    Enhance,
    /// FastDVDnet (MIT): Reduce image noise.
    Denoise,
    /// RIFE v4.26 (MIT): Optical flow.
    Interpolate,
    /// Depth Anything V2 Small (Apache-2.0): Relight and Auto reframe.
    Depth,
    /// Beat This!'s small model (MIT): Auto beats.
    Beats,
    /// DeepFilterNet3 (MIT or Apache-2.0): Reduce noise, Enhance voice and
    /// Isolate voice.
    Voice,
}

const ENHANCE: ModelFile = ModelFile {
    folder: "enhance",
    file: ENHANCE_WEIGHTS,
    url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/\
          realesr-general-x4v3.pth",
    sha256: "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    bytes: 4_885_111,
};

const DENOISE: ModelFile = ModelFile {
    folder: "denoise",
    file: DENOISE_WEIGHTS,
    url: "https://raw.githubusercontent.com/m-tassano/fastdvdnet/\
          c8fdf6182a0340e89dd18f5df25b47337cbede6f/model_clipped_noise.pth",
    sha256: "8118974ac7defaa5037f73caf87e0cb53efcfa49ae77d55c05ab187f59e55949",
    bytes: 9_971_551,
};

/// RIFE's author publishes v4.26 as an archive; the weights are taken out
/// of it once it is in ([`cutlass_vision::prepare_interpolate`]).
const INTERPOLATE: ModelFile = ModelFile {
    folder: "interpolate",
    file: INTERPOLATE_ARCHIVE,
    url: "https://huggingface.co/hzwer/RIFE/resolve/\
          01fdc7e97404120c243c3ea7b427046e5dc7643e/RIFEv4.26_0921.zip",
    sha256: "1fa9b9cda3d9b8c3e301359e2595960902f97bf926c08598b0e9957a3f3f760e",
    bytes: 22_869_906,
};

/// The `model.safetensors` published for `transformers`, saved under the
/// name the vision crate reads.
const DEPTH: ModelFile = ModelFile {
    folder: "relight",
    file: DEPTH_WEIGHTS,
    url: "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/\
          5426e4f0f36572d16453bbda7a8389317b1bef99/model.safetensors",
    sha256: "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
    bytes: 99_173_660,
};

const BEATS: ModelFile = ModelFile {
    folder: "beats",
    file: BEATS_WEIGHTS,
    url: "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/small0.ckpt",
    sha256: "6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b",
    bytes: 8_451_101,
};

/// DeepFilterNet's author ships DeepFilterNet3 in the repository at the
/// v0.5.6 release; the checkpoint is taken out of the archive once it is
/// in ([`prepare_voice`]).
const VOICE: ModelFile = ModelFile {
    folder: "voice",
    file: VOICE_ARCHIVE,
    url: "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/\
          978576aa8400552a4ce9730838c635aa30db5e61/models/DeepFilterNet3.zip",
    sha256: "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2",
    bytes: 7_986_207,
};

/// DeepFilterNet3, for the licenses screen.
pub const VOICE_CREDIT: cutlass_vision::ModelCredit = cutlass_vision::ModelCredit {
    name: "DeepFilterNet3",
    author: "Hendrik Schröter",
    license: "MIT license (DeepFilterNet is MIT or Apache-2.0)",
    link: "https://github.com/Rikorose/DeepFilterNet",
    text: include_str!("models/deepfilternet-LICENSE.txt"),
};

impl AiModel {
    /// Every model, in the order the tools list them.
    pub const ALL: [Self; 6] = [
        Self::Enhance,
        Self::Denoise,
        Self::Interpolate,
        Self::Depth,
        Self::Beats,
        Self::Voice,
    ];

    /// The file downloaded for it.
    #[must_use]
    pub const fn download(self) -> ModelFile {
        match self {
            Self::Enhance => ENHANCE,
            Self::Denoise => DENOISE,
            Self::Interpolate => INTERPOLATE,
            Self::Depth => DEPTH,
            Self::Beats => BEATS,
            Self::Voice => VOICE,
        }
    }

    /// Its folder inside `Models`.
    #[must_use]
    pub const fn folder(self) -> &'static str {
        self.download().folder
    }

    /// The file it loads from its folder.
    #[must_use]
    pub const fn weights(self) -> &'static str {
        match self {
            Self::Enhance => ENHANCE_WEIGHTS,
            Self::Denoise => DENOISE_WEIGHTS,
            Self::Interpolate => INTERPOLATE_WEIGHTS,
            Self::Depth => DEPTH_WEIGHTS,
            Self::Beats => BEATS_WEIGHTS,
            Self::Voice => VOICE_WEIGHTS,
        }
    }

    /// The tools that use it on the desktop, as the user knows them.
    #[must_use]
    pub fn tools(self) -> String {
        self.tools_on(Device::Desktop)
    }

    /// The tools that use it on `device`, as the user knows them: a phone
    /// names only the tools it has.
    #[must_use]
    pub fn tools_on(self, device: Device) -> String {
        let names: Vec<&str> = device
            .tools()
            .iter()
            .filter(|tool| tool.model() == Some(self))
            .map(|tool| tool.name())
            .collect();
        listed(&names)
    }

    /// Its folder in the `Models` folder `models`.
    #[must_use]
    pub fn dir(self, models: &Path) -> PathBuf {
        models.join(self.folder())
    }

    /// Whether it is in the `Models` folder `models`, ready to load.
    #[must_use]
    pub fn ready(self, models: &Path) -> bool {
        self.dir(models).join(self.weights()).is_file()
    }

    /// What to ask on `device` before it downloads.
    #[must_use]
    pub fn question(self, device: Device) -> String {
        let megabytes = self.download().bytes.div_ceil(1_000_000);
        format!(
            "{} needs a model of {megabytes} MB. Download it now? It is kept on this device.",
            self.tools_on(device)
        )
    }

    /// Download it into the `Models` folder `models` and make it ready.
    /// `cancelled` is asked about ten times a second, and stops the
    /// download when it says yes, keeping what came in; `fraction` hears
    /// how much is in, 0 to 1. Slow: call it off the interface's thread.
    ///
    /// # Errors
    ///
    /// Why it stopped or failed.
    pub fn fetch(
        self,
        models: &Path,
        cancelled: &dyn Fn() -> bool,
        fraction: &dyn Fn(f32),
    ) -> Result<(), String> {
        one_at_a_time(&self.dir(models), cancelled, fraction, |fraction| {
            if self.ready(models) {
                return Ok(());
            }
            // With room to spare: the archives are unpacked beside themselves.
            room_for([&self.download()], models)?;
            let file = fetch_model(&self.download(), models, cancelled, fraction)?;
            if self == Self::Interpolate {
                cutlass_vision::prepare_interpolate(&file, &self.dir(models))
                    .map_err(|error| error.to_string())?;
            }
            if self == Self::Voice {
                prepare_voice(&file, &self.dir(models))?;
            }
            if self.ready(models) {
                Ok(())
            } else {
                Err(format!("the {} model did not land", self.tools()))
            }
        })
    }
}

/// Take DeepFilterNet3's checkpoint out of the author's archive at `zip`
/// into `folder` as the file the voice tools load, once it builds the
/// model, then remove the archive.
///
/// # Errors
///
/// Why the archive did not give the model.
pub fn prepare_voice(zip: &Path, folder: &Path) -> Result<(), String> {
    let refused = |message: String| format!("{}: {message}", zip.display());
    let bytes = std::fs::read(zip).map_err(|error| refused(error.to_string()))?;
    let checkpoint = cutlass_vision::zip_entry(&bytes, VOICE_ARCHIVED, VOICE_ARCHIVED_LIMIT)
        .ok_or_else(|| refused("no readable checkpoint inside".to_owned()))?;
    drop(bytes);
    let prepared = Denoiser::prepare(&checkpoint).map_err(|error| refused(error.to_string()))?;
    drop(checkpoint);
    let part = folder.join(format!("{VOICE_WEIGHTS}.part"));
    std::fs::write(&part, &prepared).map_err(|error| refused(error.to_string()))?;
    std::fs::rename(&part, folder.join(VOICE_WEIGHTS)).map_err(|error| {
        let _ = std::fs::remove_file(&part);
        refused(error.to_string())
    })?;
    let _ = std::fs::remove_file(zip);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Another project is fetching the model: this one waits for it and
    /// asks no server for anything.
    #[test]
    fn a_model_on_its_way_for_another_project_is_waited_for() {
        let models = std::env::temp_dir().join(format!("cutlass-ai-turn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        let model = AiModel::Enhance;
        std::fs::create_dir_all(model.dir(&models)).unwrap();
        let (waiting, seen) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let second = one_at_a_time(&model.dir(&models), &|| false, &|_| {}, |fraction| {
                fraction(0.25);
                let models = &models;
                let second = scope.spawn(move || {
                    let from = std::time::Instant::now();
                    let late = || from.elapsed() > std::time::Duration::from_secs(20);
                    model.fetch(models, &late, &|part| {
                        let _ = waiting.send(part);
                    })
                });
                assert_eq!(seen.recv().unwrap(), 0.25);
                std::fs::write(model.dir(models).join(model.weights()), b"in").unwrap();
                Ok(second)
            })
            .unwrap();
            second.join().unwrap().unwrap();
        });
        let kept = std::fs::read(model.dir(&models).join(model.weights())).unwrap();
        assert_eq!(kept, b"in");
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn each_model_has_its_own_folder_and_a_pinned_https_download() {
        let mut folders: Vec<&str> = AiModel::ALL.iter().map(|model| model.folder()).collect();
        folders.sort_unstable();
        folders.dedup();
        assert_eq!(folders.len(), AiModel::ALL.len());
        for model in AiModel::ALL {
            let download = model.download();
            assert!(download.url.starts_with("https://"), "{model:?}");
            assert!(!download.url.contains(' '), "{model:?}");
            assert_eq!(download.sha256.len(), 64, "{model:?}");
            assert!(download.bytes > 1_000_000, "{model:?}");
            // Only the archives are saved under another name than they load.
            assert_eq!(
                download.file == model.weights(),
                !matches!(model, AiModel::Interpolate | AiModel::Voice),
                "{model:?}"
            );
        }
        // The desktop's debug builds and tests find them under these names.
        assert_eq!(AiModel::Depth.folder(), "relight");
        assert_eq!(AiModel::Beats.folder(), "beats");
    }

    #[test]
    fn a_model_is_ready_only_once_its_weights_are_in_its_folder() {
        let models = std::env::temp_dir().join(format!("cutlass-ai-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        assert!(!AiModel::Enhance.ready(&models));
        let dir = AiModel::Enhance.dir(&models);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("realesr-general-x4v3.pth.partial"), b"half").unwrap();
        assert!(!AiModel::Enhance.ready(&models));
        std::fs::write(dir.join(ENHANCE_WEIGHTS), b"weights").unwrap();
        assert!(AiModel::Enhance.ready(&models));
        // A ready model is not fetched again: nothing is asked of the web.
        assert!(AiModel::Enhance.fetch(&models, &|| true, &|_| {}).is_ok());
        assert!(!AiModel::Interpolate.ready(&models));
        std::fs::remove_dir_all(&models).unwrap();
    }

    #[test]
    fn the_question_names_the_tool_and_its_size() {
        assert_eq!(
            AiModel::Depth.question(Device::Desktop),
            "Relight and Auto reframe needs a model of 100 MB. Download it now? \
             It is kept on this device."
        );
        assert_eq!(
            AiModel::Depth.question(Device::Phone),
            "Auto reframe needs a model of 100 MB. Download it now? \
             It is kept on this device."
        );
        assert!(
            AiModel::Enhance
                .question(Device::Desktop)
                .contains("Enhance quality needs a model of 5 MB")
        );
        // Every model is named by some tool on the desktop.
        for model in AiModel::ALL {
            assert!(!model.tools().is_empty(), "{model:?}");
        }
    }

    /// Downloads the voice model as the app does, from the mirror or else
    /// its author, and checks it loads: run with `cargo test -p cutlass-ai
    /// fetches_the_voice_model -- --ignored`.
    #[test]
    #[ignore = "downloads 8 MB"]
    fn fetches_the_voice_model() {
        let models = std::env::temp_dir().join(format!("cutlass-ai-voice-{}", std::process::id()));
        AiModel::Voice.fetch(&models, &|| false, &|_| {}).unwrap();
        assert!(AiModel::Voice.ready(&models));
        // The archive goes once the checkpoint is out of it.
        assert!(!AiModel::Voice.dir(&models).join(VOICE_ARCHIVE).exists());
        Denoiser::load(&AiModel::Voice.dir(&models)).unwrap();
        std::fs::remove_dir_all(&models).unwrap();
    }

    #[test]
    fn the_voice_credit_carries_the_authors_notice() {
        assert!(
            VOICE_CREDIT
                .text
                .contains("Copyright (c) 2021 Hendrik Schröter")
        );
        assert!(
            VOICE_CREDIT
                .text
                .contains("978576aa8400552a4ce9730838c635aa30db5e61")
        );
    }

    #[test]
    fn a_voice_archive_without_the_checkpoint_is_refused() {
        let dir = std::env::temp_dir().join(format!("cutlass-ai-voice-zip-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let zip = dir.join(VOICE_ARCHIVE);
        std::fs::write(&zip, b"PK not a zip").unwrap();
        assert!(prepare_voice(&zip, &dir).is_err());
        assert!(!dir.join(VOICE_WEIGHTS).exists());
        assert!(prepare_voice(&dir.join("gone.zip"), &dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Downloads every model from its source and checks it loads: run with
    /// `cargo test -p cutlass-ai fetches_every_model -- --ignored`.
    #[test]
    #[ignore = "downloads about 153 MB"]
    fn fetches_every_model() {
        let models = std::env::temp_dir().join(format!("cutlass-ai-fetch-{}", std::process::id()));
        for model in AiModel::ALL {
            model.fetch(&models, &|| false, &|_| {}).unwrap();
            assert!(model.ready(&models), "{model:?}");
        }
        let cpu = cutlass_vision::Compute::Cpu;
        cutlass_vision::Interpolator::load(&AiModel::Interpolate.dir(&models), cpu).unwrap();
        cutlass_vision::Enhancer::load(&AiModel::Enhance.dir(&models), cpu).unwrap();
        cutlass_vision::Denoiser::load(&AiModel::Denoise.dir(&models), cpu).unwrap();
        cutlass_vision::DepthModel::load(&AiModel::Depth.dir(&models), cpu).unwrap();
        cutlass_vision::BeatModel::load(&AiModel::Beats.dir(&models), cpu).unwrap();
        Denoiser::load(&AiModel::Voice.dir(&models)).unwrap();
        std::fs::remove_dir_all(&models).unwrap();
    }
}
