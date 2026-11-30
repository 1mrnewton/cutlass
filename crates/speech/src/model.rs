//! The speech model on a device: its download, the file Cutlass packs
//! from it, and loading.
//!
//! The model is NVIDIA's Parakeet, from its Hugging Face page at a fixed
//! revision, checked against the SHA-256 that page publishes. The user is
//! asked first ([`QUESTION`]): it is 2.5 GB under the NVIDIA Open Model
//! License. A stopped download keeps its pieces and the next one continues
//! from them.
//!
//! The download is the model as NVIDIA publishes it, in 32-bit floats.
//! Cutlass runs it in bytes, so it writes its own file from the download
//! (0.65 GB) and loads from that. Once that file has loaded, the files
//! only an older build reads are removed from Cutlass's own folder: the
//! download, a finished download's leftover pieces, and the checkpoint
//! older builds copied into the temp folder. An older build then offers the
//! download again instead of loading; nothing else is lost. A copy anywhere
//! else, such as a checkout's `local-files`, is never touched.

use std::path::{Path, PathBuf};

use cutlass_download::{ModelFile, fetch_model};
use cutlass_transcription::{ModelError, ParakeetUnified};

/// The speech model the transcript and `speech.start` use.
pub const SPEECH: ModelFile = ModelFile {
    folder: "parakeet-unified-en-0.6b",
    file: "parakeet-unified-en-0.6b.nemo",
    url: "https://huggingface.co/nvidia/parakeet-unified-en-0.6b/resolve/\
          fe53cd885760c96b6a5f51a0bfd362cb4584a98b/parakeet-unified-en-0.6b.nemo",
    sha256: "ec23ed9150c8fde49072c3e2d61678ab903dbcef389d658db833420cbc1da35b",
    bytes: 2_474_055_680,
};

/// What the user is asked before the download starts.
pub const QUESTION: &str = "Transcripts and the assistant's hearing need the \
    speech model, NVIDIA Parakeet (2.5 GB, from Hugging Face, under the NVIDIA Open Model \
    License). Download it?";

/// Whether `dir` holds the speech model, as downloaded or as packed.
#[must_use]
pub fn has_model(dir: &Path) -> bool {
    dir.join(SPEECH.file).is_file() || ParakeetUnified::packed(dir)
}

/// The speech model's folder inside a `Models` folder.
#[must_use]
pub fn folder(models: &Path) -> PathBuf {
    models.join(SPEECH.folder)
}

/// Download the model into `models` and pack it, so the first transcript
/// does not wait for that. `cancelled` and `fraction` are as
/// [`fetch_model`]'s; `packing` is called once the download is in.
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
    fetch_model(&SPEECH, models, cancelled, fraction)?;
    packing();
    // A load writes the packed file, checks it, and clears the download.
    load(&folder(models), true)
        .map(drop)
        .map_err(|_| "the speech model could not be prepared".to_owned())
}

/// The files in a speech model folder that only an older build reads,
/// once the packed file is there.
fn superseded(dir: &Path) -> [PathBuf; 3] {
    [
        dir.join(SPEECH.file),
        dir.join(format!("{}.partial", SPEECH.file)),
        dir.join(format!("{}.partial.pieces", SPEECH.file)),
    ]
}

/// Whether the encoder tries the GPU before the CPU. On Apple's devices it
/// does, through Metal, once [`ParakeetUnified::from_packed_on_gpu`]'s
/// check of the shaders passes; when that fails the CPU loads instead.
/// Measured 30 Nov 2026 on 30 s of speech, the same words: the M5 Pro
/// encodes in 0.20 s against the CPU's 0.40 s in bytes, the iPhone 16 Pro
/// Max in 0.68 s against 0.83 to 0.92 s. Older iPhones are not measured.
/// Elsewhere the path is not yet measured on real devices, and a Vulkan or
/// Direct3D driver that aborts would take the editor with it.
const GPU_FIRST: bool = cfg!(target_vendor = "apple");

/// Load the speech model from `dir`, writing the packed file first when
/// only the download is there. The encoder runs on the GPU where
/// [`GPU_FIRST`] says it may and it passes its check, and on the CPU
/// otherwise; [`ParakeetUnified::engine`] says which. `owned` says `dir` is Cutlass's own folder
/// in `Models`: there the files only older builds read are removed once
/// the packed file has loaded, and the checkpoint older builds copied
/// into the temp folder with them.
pub fn load(dir: &Path, owned: bool) -> Result<ParakeetUnified, ModelError> {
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
