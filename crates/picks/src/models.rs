//! The model files picking needs, each from its authors' own release,
//! pinned to a revision and its SHA-256, and where each lands in the
//! `Models` folder: one folder a model.
//!
//! - Auto removal: BiRefNet_lite (MIT).
//! - Custom removal's and AI remove's follower: SAM 2.1 tiny (Apache-2.0).
//! - AI remove's fill: big-lama (Apache-2.0).
//! - Click-to-select: MobileSAM (Apache-2.0).
//! - Tracking's detectors: YuNet (MIT), MediaPipe's person and palm
//!   detectors (Apache-2.0), from OpenCV Zoo; its box finder: NanoTrack V3
//!   (Apache-2.0).

use std::path::Path;

use cutlass_download::ModelFile;
use cutlass_vision::Part;

/// The folder in `Models` holding Auto removal's model.
pub const AUTO_FOLDER: &str = "matting";
/// The folder holding Custom removal's and AI remove's follower.
pub const FOLLOW_FOLDER: &str = "follow";
/// The folder holding AI remove's fill model.
pub const INPAINT_FOLDER: &str = "inpaint";
/// The folder holding the click-to-select model.
pub const SELECT_FOLDER: &str = "mobile-sam";
/// The folder holding the face, body and hand detectors.
pub const DETECT_FOLDER: &str = "detect";
/// The folder holding the box tracker.
pub const TRACK_FOLDER: &str = "track";

/// Auto removal's model as BiRefNet_lite's authors publish it (MIT),
/// loaded as it comes.
pub const AUTO_DOWNLOAD: ModelFile = ModelFile {
    folder: AUTO_FOLDER,
    file: cutlass_vision::MATTING_WEIGHTS,
    url: "https://huggingface.co/ZhengPeng7/BiRefNet_lite/resolve/\
          aa62cd87eafb9cc43056d08ef3615a14628b831d/model.safetensors",
    sha256: "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815",
    bytes: 177_634_392,
};

/// The folder holding the phones' portrait matting model.
pub const PORTRAIT_FOLDER: &str = "portrait";

/// Portrait matting, MODNet, as its ONNX export is published (Apache-2.0),
/// loaded as it comes: the phones' Auto removal, light enough to run on
/// every frame there.
///
/// The authors' repository (github.com/ZHKKKe/MODNet) releases its code
/// and models under Apache-2.0 and keeps its weights in a Google Drive
/// folder linked from `pretrained/README.md`; this file is byte for byte
/// that folder's `modnet_photographic_portrait_matting.onnx` (the same
/// SHA-256, checked 7 Dec 2026), fetched from a pinned mirror that does
/// not need Drive's download page.
pub const PORTRAIT_DOWNLOAD: ModelFile = ModelFile {
    folder: PORTRAIT_FOLDER,
    file: cutlass_vision::PORTRAIT_WEIGHTS,
    url: "https://huggingface.co/Xenova/modnet/resolve/\
          fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx",
    sha256: "07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9",
    bytes: 25_888_640,
};

/// The folder holding the person finder, as the desktop's packages lay it
/// out beside the app.
pub const PEOPLE_FOLDER: &str = "humanseg";

/// The person finder, PP-HumanSeg v2 Lite (Apache-2.0), that Remove BG
/// cuts a clip of only people with.
///
/// PaddleSeg publishes it only for Paddle, as a pickle of numpy arrays in
/// a zip checked by SHA-256 in `tools/vision-models/scripts/fetch_humanseg.sh`,
/// which lays those arrays out as safetensors: the file the desktop's
/// packages carry. Cutlass's own mirror is the only host of that file, so it
/// is both addresses here.
pub const PEOPLE_DOWNLOAD: ModelFile = ModelFile {
    folder: PEOPLE_FOLDER,
    file: cutlass_vision::HUMANSEG_WEIGHTS,
    url: "https://assets.cutlass.sh/models/humanseg/\
          06f0392bd96939d06cb233e01aa72d7e47319c7d4d46facfdd4579be4b378260/\
          pphumanseg-lite.safetensors",
    sha256: "06f0392bd96939d06cb233e01aa72d7e47319c7d4d46facfdd4579be4b378260",
    bytes: 12_168_832,
};

/// The follower as Meta publishes it (Apache-2.0); it lands under its
/// published name and [`install`] renames it to
/// [`cutlass_vision::FOLLOW_WEIGHTS`] once the model has read it.
pub const FOLLOW_DOWNLOAD: ModelFile = ModelFile {
    folder: FOLLOW_FOLDER,
    file: "model.safetensors",
    url: "https://huggingface.co/facebook/sam2.1-hiera-tiny/resolve/\
          de431c4043854a71d8101e17995dfe596bf101a5/model.safetensors",
    sha256: "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
    bytes: 155_908_064,
};

/// big-lama as its authors publish it (Samsung AI Center, Apache-2.0),
/// the zip of the checkpoint from the Hugging Face copy at a pinned
/// commit. [`install`] takes the generator out of it into
/// [`cutlass_vision::INPAINT_WEIGHTS`], and the zip goes.
pub const INPAINT_DOWNLOAD: ModelFile = ModelFile {
    folder: INPAINT_FOLDER,
    file: cutlass_vision::INPAINT_SOURCE,
    url: "https://huggingface.co/smartywu/big-lama/resolve/\
          05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9/big-lama.zip",
    sha256: "f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6",
    bytes: 381_428_720,
};

/// MobileSAM's checkpoint as its authors publish it (Apache-2.0), loaded
/// as it comes.
pub const SELECT_DOWNLOAD: ModelFile = ModelFile {
    folder: SELECT_FOLDER,
    file: cutlass_vision::MOBILE_SAM_WEIGHTS,
    url: "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/\
          f706ad9c4eb7f219c00d9050e46328518ffb65d2/weights/mobile_sam.pt",
    sha256: "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f",
    bytes: 40_728_226,
};

/// OpenCV Zoo at a pinned commit; its ONNX files are stored as large files,
/// served from this host.
macro_rules! zoo {
    ($model:literal, $file:expr) => {
        concat!(
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/\
             48b10fa505aeb51fbd127fc60a5c660040e823b7/models/",
            $model,
            "/",
            $file
        )
    };
}

/// YuNet, the face detector (MIT).
pub const FACE_DOWNLOAD: ModelFile = ModelFile {
    folder: DETECT_FOLDER,
    file: cutlass_vision::FACE_WEIGHTS,
    url: zoo!("face_detection_yunet", "face_detection_yunet_2023mar.onnx"),
    sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    bytes: 232_589,
};

/// MediaPipe's person detector (Apache-2.0).
pub const BODY_DOWNLOAD: ModelFile = ModelFile {
    folder: DETECT_FOLDER,
    file: cutlass_vision::BODY_WEIGHTS,
    url: zoo!(
        "person_detection_mediapipe",
        "person_detection_mediapipe_2023mar.onnx"
    ),
    sha256: "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f",
    bytes: 11_990_159,
};

/// MediaPipe's palm detector (Apache-2.0).
pub const HAND_DOWNLOAD: ModelFile = ModelFile {
    folder: DETECT_FOLDER,
    file: cutlass_vision::HAND_WEIGHTS,
    url: zoo!(
        "palm_detection_mediapipe",
        "palm_detection_mediapipe_2023feb.onnx"
    ),
    sha256: "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
    bytes: 3_905_734,
};

/// NanoTrack V3 in SiamTrackers at a pinned commit.
macro_rules! nanotrack {
    ($file:expr) => {
        concat!(
            "https://raw.githubusercontent.com/HonglinChu/SiamTrackers/\
             248663fde6bf7c40190cf10ee396d5662919ecd3/NanoTrack/models/nanotrackv3/",
            $file
        )
    };
}

/// NanoTrack V3's two halves (Apache-2.0), carried unchanged.
pub const TRACK_DOWNLOADS: [ModelFile; 2] = [
    ModelFile {
        folder: TRACK_FOLDER,
        file: cutlass_vision::TRACK_BACKBONE,
        url: nanotrack!("nanotrack_backbone.onnx"),
        sha256: "50be1320abf9384fd3479ea829f95e244cf3f3838190c5ab60c750fb8c1ce828",
        bytes: 1_431_635,
    },
    ModelFile {
        folder: TRACK_FOLDER,
        file: cutlass_vision::TRACK_HEAD,
        url: nanotrack!("nanotrack_head.onnx"),
        sha256: "75357903be3f4817c965af16cb5a11fd32b1467f597a408405a98635ac63f61d",
        bytes: 1_183_740,
    },
];

/// A model picking uses, as one choice to download or check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PickModel {
    /// Remove BG's Auto removal.
    Auto,
    /// Portrait matting, which the phones' Auto removal used before it was
    /// routed: kept for the bench.
    Portrait,
    /// The person finder Remove BG cuts a clip of only people with.
    People,
    /// The follower Custom removal and AI remove carry picks with.
    Follow,
    /// AI remove's fill.
    Inpaint,
    /// Click-to-select on one frame.
    Select,
    /// A face, a body or a hand for a track to start from.
    Detect(Part),
    /// The box finder that steers tracking.
    Track,
}

impl PickModel {
    /// The files to fetch for it.
    #[must_use]
    pub fn downloads(self) -> &'static [ModelFile] {
        match self {
            Self::Auto => std::slice::from_ref(&AUTO_DOWNLOAD),
            Self::Portrait => std::slice::from_ref(&PORTRAIT_DOWNLOAD),
            Self::People => std::slice::from_ref(&PEOPLE_DOWNLOAD),
            Self::Follow => std::slice::from_ref(&FOLLOW_DOWNLOAD),
            Self::Inpaint => std::slice::from_ref(&INPAINT_DOWNLOAD),
            Self::Select => std::slice::from_ref(&SELECT_DOWNLOAD),
            Self::Detect(Part::Face) => std::slice::from_ref(&FACE_DOWNLOAD),
            Self::Detect(Part::Body) => std::slice::from_ref(&BODY_DOWNLOAD),
            Self::Detect(Part::Hand) => std::slice::from_ref(&HAND_DOWNLOAD),
            Self::Track => &TRACK_DOWNLOADS,
        }
    }

    /// Its folder in `Models`.
    #[must_use]
    pub fn folder(self) -> &'static str {
        match self {
            Self::Auto => AUTO_FOLDER,
            Self::Portrait => PORTRAIT_FOLDER,
            Self::People => PEOPLE_FOLDER,
            Self::Follow => FOLLOW_FOLDER,
            Self::Inpaint => INPAINT_FOLDER,
            Self::Select => SELECT_FOLDER,
            Self::Detect(_) => DETECT_FOLDER,
            Self::Track => TRACK_FOLDER,
        }
    }

    /// The files the model loads, once installed.
    #[must_use]
    pub fn loads(self) -> &'static [&'static str] {
        match self {
            Self::Auto => &[cutlass_vision::MATTING_WEIGHTS],
            Self::Portrait => &[cutlass_vision::PORTRAIT_WEIGHTS],
            Self::People => &[cutlass_vision::HUMANSEG_WEIGHTS],
            Self::Follow => &[cutlass_vision::FOLLOW_WEIGHTS],
            Self::Inpaint => &[cutlass_vision::INPAINT_WEIGHTS],
            Self::Select => &[cutlass_vision::MOBILE_SAM_WEIGHTS],
            Self::Detect(Part::Face) => &[cutlass_vision::FACE_WEIGHTS],
            Self::Detect(Part::Body) => &[cutlass_vision::BODY_WEIGHTS],
            Self::Detect(Part::Hand) => &[cutlass_vision::HAND_WEIGHTS],
            Self::Track => &[cutlass_vision::TRACK_BACKBONE, cutlass_vision::TRACK_HEAD],
        }
    }

    /// Whether it is ready in `dir`, its own folder.
    #[must_use]
    pub fn ready_in(self, dir: &Path) -> bool {
        self.loads().iter().all(|file| dir.join(file).is_file())
    }

    /// Whether it is ready in the `models` folder.
    #[must_use]
    pub fn ready(self, models: &Path) -> bool {
        self.ready_in(&models.join(self.folder()))
    }

    /// The bytes still to download into `models`.
    #[must_use]
    pub fn bytes_to_fetch(self, models: &Path) -> u64 {
        if self.ready(models) {
            return 0;
        }
        self.downloads().iter().map(|file| file.bytes).sum()
    }

    /// What to call it in a question: the model, its size, its source and
    /// its licence.
    #[must_use]
    pub fn described(self) -> &'static str {
        match self {
            Self::Auto => "BiRefNet_lite to find the subject (178 MB, from Hugging Face, MIT)",
            Self::Portrait => "MODNet to find the people (26 MB, from Hugging Face, Apache-2.0)",
            Self::People => {
                "PP-HumanSeg to find people quickly (12 MB, from Cutlass's mirror, Apache-2.0)"
            }
            Self::Follow => {
                "SAM 2.1 tiny to follow it through the clip (156 MB, from Hugging Face, Apache-2.0)"
            }
            Self::Inpaint => "LaMa to fill where it was (381 MB, from Hugging Face, Apache-2.0)",
            Self::Select => "MobileSAM to select by a tap (41 MB, from GitHub, Apache-2.0)",
            Self::Detect(Part::Face) => "YuNet to find faces (0.2 MB, from OpenCV Zoo, MIT)",
            Self::Detect(Part::Body) => {
                "MediaPipe's person detector (12 MB, from OpenCV Zoo, Apache-2.0)"
            }
            Self::Detect(Part::Hand) => {
                "MediaPipe's palm detector (4 MB, from OpenCV Zoo, Apache-2.0)"
            }
            Self::Track => "NanoTrack to steer tracking (2.6 MB, from GitHub, Apache-2.0)",
        }
    }
}

/// What to ask before `models` that are not in the `models` folder
/// download, for `feature`; `None` when all are there.
#[must_use]
pub fn question(feature: &str, needed: &[PickModel], models: &Path) -> Option<String> {
    let missing: Vec<&str> = needed
        .iter()
        .filter(|model| !model.ready(models))
        .map(|model| model.described())
        .collect();
    if missing.is_empty() {
        return None;
    }
    Some(format!(
        "{feature} needs {}, downloaded into Cutlass's Models folder.",
        missing.join(" and ")
    ))
}

/// Auto removal's weights as earlier versions converted them, dropped once
/// the published file is in.
const AUTO_CONVERTED: &str = "birefnet_lite.bpk";
/// The follower's weights as earlier versions converted them.
const FOLLOW_CONVERTED: &str = "sam2.1_hiera_tiny.bpk";
/// The fill model Cutlass used before LaMa.
const OLD_INPAINT_WEIGHTS: &str = "migan_512_places2.pt";

/// Make the downloaded `published` file of `model` the one it loads, in
/// `folder`. The follower is read through once and renamed, so a file
/// that does not read is never taken for the model; LaMa's generator is
/// taken out of its authors' zip. Files earlier versions converted go.
///
/// # Errors
///
/// Why the file is not one the model can load.
pub fn install(model: &ModelFile, published: &Path, folder: &Path) -> Result<(), String> {
    match model.folder {
        AUTO_FOLDER => {
            let _ = std::fs::remove_file(folder.join(AUTO_CONVERTED));
        }
        FOLLOW_FOLDER => {
            cutlass_vision::check_follow_weights(published).map_err(|error| error.to_string())?;
            std::fs::rename(published, folder.join(cutlass_vision::FOLLOW_WEIGHTS))
                .map_err(|error| error.to_string())?;
            let _ = std::fs::remove_file(folder.join(FOLLOW_CONVERTED));
        }
        INPAINT_FOLDER => {
            cutlass_vision::prepare_inpaint(published, folder)
                .map_err(|error| error.to_string())?;
            let _ = std::fs::remove_file(folder.join(OLD_INPAINT_WEIGHTS));
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_download_lands_as_a_file_its_model_loads_or_is_installed_into_one() {
        for model in [
            PickModel::Auto,
            PickModel::Follow,
            PickModel::Inpaint,
            PickModel::Select,
            PickModel::Detect(Part::Face),
            PickModel::Detect(Part::Body),
            PickModel::Detect(Part::Hand),
            PickModel::Track,
        ] {
            for file in model.downloads() {
                assert_eq!(file.folder, model.folder());
                assert_eq!(file.sha256.len(), 64, "{}", file.url);
                assert!(file.url.starts_with("https://"), "{}", file.url);
                assert!(!file.url.contains(char::is_whitespace), "{}", file.url);
                assert!(file.bytes > 0);
            }
            // The follower and the fill are installed under the name
            // they load; the rest load what they download.
            if !matches!(model, PickModel::Follow | PickModel::Inpaint) {
                let fetched: Vec<_> = model.downloads().iter().map(|f| f.file).collect();
                assert_eq!(fetched, model.loads());
            }
        }
        assert!(TRACK_DOWNLOADS[0].url.ends_with("nanotrack_backbone.onnx"));
        assert!(TRACK_DOWNLOADS[1].url.ends_with("nanotrack_head.onnx"));
    }

    #[test]
    fn a_model_is_ready_only_with_every_file_it_loads_and_the_question_names_the_missing() {
        let models =
            std::env::temp_dir().join(format!("cutlass-picks-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        assert!(!PickModel::Track.ready(&models));
        assert_eq!(
            PickModel::Track.bytes_to_fetch(&models),
            1_431_635 + 1_183_740
        );
        let dir = models.join(TRACK_FOLDER);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(cutlass_vision::TRACK_BACKBONE), b"x").unwrap();
        assert!(!PickModel::Track.ready(&models));
        std::fs::write(dir.join(cutlass_vision::TRACK_HEAD), b"x").unwrap();
        assert!(PickModel::Track.ready(&models));
        assert_eq!(PickModel::Track.bytes_to_fetch(&models), 0);

        let asked = question(
            "AI remove",
            &[PickModel::Follow, PickModel::Inpaint, PickModel::Track],
            &models,
        )
        .unwrap();
        assert!(asked.starts_with("AI remove needs SAM 2.1 tiny"), "{asked}");
        assert!(asked.contains(" and LaMa"), "{asked}");
        assert!(!asked.contains("NanoTrack"), "{asked}");
        assert_eq!(question("Tracking", &[PickModel::Track], &models), None);
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn a_follower_that_does_not_read_is_not_installed() {
        let dir =
            std::env::temp_dir().join(format!("cutlass-picks-install-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let published = dir.join("model.safetensors");
        std::fs::write(&published, b"not weights").unwrap();
        assert!(install(&FOLLOW_DOWNLOAD, &published, &dir).is_err());
        assert!(!dir.join(cutlass_vision::FOLLOW_WEIGHTS).exists());
        // Another model's file stays as it landed.
        assert!(install(&SELECT_DOWNLOAD, &published, &dir).is_ok());
        assert!(published.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
