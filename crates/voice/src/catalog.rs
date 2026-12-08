//! The voice model's files, where they come from, and its voices.
//!
//! Everything downloads into one folder in `Models`, [`FOLDER`]: Kokoro-82M
//! and its voices (hexgrad, Apache-2.0), CMUdict (BSD-2-Clause style) and
//! the g2p_en spelling network (Apache-2.0). Each file is pinned by
//! revision and checksum and asked of Cutlass's mirror first
//! ([`cutlass_download::fetch_model`]).

use std::path::{Path, PathBuf};

use cutlass_download::{ModelFile, fetch_model};

use crate::Accent;

/// The folder in `Models`, and the id over MCP and in settings.
pub const FOLDER: &str = "kokoro-82m";

/// Hugging Face's address of a file in Kokoro-82M at revision f3ff357.
macro_rules! kokoro_url {
    ($file:expr) => {
        concat!(
            "https://huggingface.co/hexgrad/Kokoro-82M/resolve/\
             f3ff3571791e39611d31c381e3a41a3af07b4987/",
            $file
        )
    };
}

/// The acoustic model and vocoder.
pub const MODEL: ModelFile = ModelFile {
    folder: FOLDER,
    file: "kokoro-v1_0.pth",
    url: kokoro_url!("kokoro-v1_0.pth"),
    sha256: "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4",
    bytes: 327_212_226,
};

/// CMUdict at commit 7479086.
pub const DICTIONARY: ModelFile = ModelFile {
    folder: FOLDER,
    file: "cmudict.dict",
    url: "https://raw.githubusercontent.com/cmusphinx/cmudict/\
          74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict",
    sha256: "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    bytes: 3_618_488,
};

/// g2p_en's spelling network at commit c6439c2.
pub const SPELLING: ModelFile = ModelFile {
    folder: FOLDER,
    file: "checkpoint20.npz",
    url: "https://raw.githubusercontent.com/Kyubyong/g2p/\
          c6439c274c42b9724a7fee1dc07ca6a4c68a0538/g2p_en/checkpoint20.npz",
    sha256: "b8af35e4596d8dd5836dfd3fe9b2ba4f97b9c311efe8879544cbcfcbd566d8c6",
    bytes: 3_342_298,
};

/// One of Kokoro's voices.
#[derive(Clone, Copy, Debug)]
pub struct VoiceEntry {
    /// Its file name without `.pt`, and its id in settings and over MCP.
    pub id: &'static str,
    /// Its name for the user.
    pub name: &'static str,
    pub accent: Accent,
    /// "Female" or "Male", as Kokoro's own list says.
    pub kind: &'static str,
    pub file: ModelFile,
}

macro_rules! voice {
    ($id:literal, $name:literal, $accent:ident, $kind:literal, $sha:literal, $bytes:literal) => {
        VoiceEntry {
            id: $id,
            name: $name,
            accent: Accent::$accent,
            kind: $kind,
            file: ModelFile {
                folder: FOLDER,
                file: concat!($id, ".pt"),
                url: kokoro_url!(concat!("voices/", $id, ".pt")),
                sha256: $sha,
                bytes: $bytes,
            },
        }
    };
}

/// The English voices graded C or better in Kokoro's VOICES.md, the
/// default first.
pub const VOICES: &[VoiceEntry] = &[
    voice!(
        "af_heart",
        "Heart",
        American,
        "Female",
        "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff",
        523_425
    ),
    voice!(
        "af_bella",
        "Bella",
        American,
        "Female",
        "8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6",
        523_425
    ),
    voice!(
        "af_nicole",
        "Nicole",
        American,
        "Female",
        "c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da",
        523_430
    ),
    voice!(
        "af_aoede",
        "Aoede",
        American,
        "Female",
        "c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4",
        523_425
    ),
    voice!(
        "af_kore",
        "Kore",
        American,
        "Female",
        "8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d",
        523_420
    ),
    voice!(
        "af_sarah",
        "Sarah",
        American,
        "Female",
        "49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9",
        523_425
    ),
    voice!(
        "af_alloy",
        "Alloy",
        American,
        "Female",
        "6d877149dd8b348fbad12e5845b7e43d975390e9f3b68a811d1d86168bef5aa3",
        523_425
    ),
    voice!(
        "af_nova",
        "Nova",
        American,
        "Female",
        "e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2",
        523_420
    ),
    voice!(
        "am_fenrir",
        "Fenrir",
        American,
        "Male",
        "98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a",
        523_430
    ),
    voice!(
        "am_michael",
        "Michael",
        American,
        "Male",
        "9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37",
        523_435
    ),
    voice!(
        "am_puck",
        "Puck",
        American,
        "Male",
        "dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223",
        523_420
    ),
    voice!(
        "bf_emma",
        "Emma",
        British,
        "Female",
        "d0a423deabf4a52b4f49318c51742c54e21bb89bbbe9a12141e7758ddb5da701",
        523_420
    ),
    voice!(
        "bf_isabella",
        "Isabella",
        British,
        "Female",
        "cdd4c37003805104d1d08fb1e05855c8fb2c68de24ca6e71f264a30aaa59eefd",
        523_440
    ),
    voice!(
        "bm_george",
        "George",
        British,
        "Male",
        "f1bc812213dc59774769e5c80004b13eeb79bd78130b11b2d7f934542dab811b",
        523_430
    ),
    voice!(
        "bm_fable",
        "Fable",
        British,
        "Male",
        "d44935f3135257a9064df99f007fc1342ff1aa767552b4a4fa4c3b2e6e59079c",
        523_425
    ),
];

/// The voice with `id`, or the default for an id this build does not
/// have (one saved by a newer build).
#[must_use]
pub fn voice(id: &str) -> &'static VoiceEntry {
    VOICES
        .iter()
        .find(|voice| voice.id == id)
        .unwrap_or(&VOICES[0])
}

/// What every voice needs: the model, the dictionary and the spelling
/// network.
pub const SHARED: [&ModelFile; 3] = [&MODEL, &DICTIONARY, &SPELLING];

/// Every file of the voice model, all its voices included.
pub fn files() -> impl Iterator<Item = &'static ModelFile> {
    SHARED
        .into_iter()
        .chain(VOICES.iter().map(|voice| &voice.file))
}

/// Bytes of the model with every voice.
#[must_use]
pub fn bytes() -> u64 {
    files().map(|file| file.bytes).sum()
}

/// The files speaking in voice `id` needs: the shared ones and that
/// voice's own. The other voices are not asked for until they are picked.
pub fn files_for(id: &str) -> impl Iterator<Item = &'static ModelFile> {
    SHARED.into_iter().chain([&voice(id).file])
}

/// Bytes a download for voice `id` still has to bring into `dir` (the
/// model's folder): nothing when it can speak already.
#[must_use]
pub fn missing_bytes(dir: &Path, id: &str) -> u64 {
    files_for(id)
        .filter(|file| !dir.join(file.file).is_file())
        .map(|file| file.bytes)
        .sum()
}

/// What the user is asked before the model downloads to speak in voice
/// `id`, with the size of what `dir` still lacks.
#[must_use]
pub fn question(dir: &Path, id: &str) -> String {
    format!(
        "Text to speech needs the voice model Kokoro-82M ({:.0} MB with the voice {}, from \
         Hugging Face and GitHub, under the Apache License 2.0, with the CMU Pronouncing \
         Dictionary under its BSD-style license). Each other voice is half a megabyte and \
         downloads when it is first used. It runs on this device. Download it?",
        missing_bytes(dir, id) as f64 / 1e6,
        voice(id).name
    )
}

/// The model's folder inside a `Models` folder.
#[must_use]
pub fn folder(models: &Path) -> PathBuf {
    models.join(FOLDER)
}

/// Whether `dir` (the model's folder) holds what every voice needs. A
/// voice's own file is asked of [`voice_present`].
#[must_use]
pub fn present(dir: &Path) -> bool {
    SHARED.iter().all(|file| dir.join(file.file).is_file())
}

/// Whether `dir` holds voice `id`'s own file.
#[must_use]
pub fn voice_present(dir: &Path, id: &str) -> bool {
    dir.join(voice(id).file.file).is_file()
}

/// Download into `models` what speaking in voice `id` lacks: the shared
/// files the first time, and that voice. `cancelled` and `fraction` are as
/// [`fetch_model`]'s, `fraction` over every file fetched.
///
/// # Errors
///
/// Why the download stopped or failed, in words for the user.
pub fn download(
    models: &Path,
    id: &str,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<(), String> {
    let dir = folder(models);
    let wanted: Vec<&ModelFile> = files_for(id)
        .filter(|file| !dir.join(file.file).is_file())
        .collect();
    let total = wanted.iter().map(|file| file.bytes).sum::<u64>().max(1) as f32;
    let mut done = 0;
    for file in wanted {
        let before = done as f32;
        fetch_model(file, models, cancelled, &|part| {
            fraction((before + part * file.bytes as f32) / total);
        })?;
        done += file.bytes;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_file_is_pinned_and_in_one_folder() {
        let mut names = std::collections::HashSet::new();
        for file in files() {
            assert_eq!(file.folder, FOLDER);
            assert_eq!(file.sha256.len(), 64, "{}", file.file);
            assert!(file.bytes > 0);
            assert!(file.url.starts_with("https://"));
            assert!(
                file.url
                    .contains("f3ff3571791e39611d31c381e3a41a3af07b4987")
                    || file
                        .url
                        .contains("74790861f652b15e4ac49015a90074ad62a27690")
                    || file
                        .url
                        .contains("c6439c274c42b9724a7fee1dc07ca6a4c68a0538"),
                "{} is not pinned",
                file.url
            );
            assert!(names.insert(file.file), "{} twice", file.file);
        }
        assert_eq!(
            voice("af_heart").file.url,
            kokoro_url!("voices/af_heart.pt")
        );
    }

    #[test]
    fn an_unknown_voice_is_the_default() {
        assert_eq!(voice("zz_nobody").id, "af_heart");
        assert_eq!(voice("bm_george").accent, Accent::British);
    }

    #[test]
    fn a_voice_asks_for_the_shared_files_and_its_own_only() {
        let models =
            std::env::temp_dir().join(format!("cutlass-voice-catalog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        let dir = folder(&models);
        std::fs::create_dir_all(&dir).unwrap();
        let shared: u64 = SHARED.iter().map(|file| file.bytes).sum();
        let emma = voice("bf_emma").file.bytes;
        // Nothing here: the shared files and one voice, not all fifteen.
        assert!(!present(&dir) && !voice_present(&dir, "bf_emma"));
        assert_eq!(missing_bytes(&dir, "bf_emma"), shared + emma);
        assert!(missing_bytes(&dir, "bf_emma") < bytes());
        let asked = question(&dir, "bf_emma");
        assert!(
            asked.contains("335 MB") && asked.contains("Emma"),
            "{asked}"
        );
        assert_eq!(files_for("bf_emma").count(), 4);
        // The shared files in: another voice is its own file alone.
        for file in SHARED {
            std::fs::write(dir.join(file.file), b"x").unwrap();
        }
        assert!(present(&dir));
        assert_eq!(missing_bytes(&dir, "bf_emma"), emma);
        std::fs::write(dir.join("bf_emma.pt"), b"x").unwrap();
        assert!(voice_present(&dir, "bf_emma") && !voice_present(&dir, "af_heart"));
        assert_eq!(missing_bytes(&dir, "bf_emma"), 0);
        // Nothing to fetch: the download asks no address.
        assert_eq!(download(&models, "bf_emma", &|| false, &|_| {}), Ok(()));
        std::fs::remove_dir_all(&models).unwrap();
    }
}
