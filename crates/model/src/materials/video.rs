use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::id::MaterialId;
use crate::time::Micros;

fn one() -> f64 {
    1.0
}

fn is_zero(value: &i64) -> bool {
    *value == 0
}

fn free_crop() -> String {
    "free".to_owned()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialVideo {
    #[serde(default)]
    pub id: MaterialId,
    #[serde(default, rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub width: i32,
    #[serde(default)]
    pub height: i32,
    #[serde(default)]
    pub duration: Micros,
    #[serde(default)]
    pub has_audio: bool,
    /// The file was read and has no sound track. `has_audio` off does not
    /// say so: it is off too where nobody looked. Cutlass's own key; absent
    /// from the file while it is off.
    #[serde(
        default,
        rename = "cutlass_no_sound",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub no_sound: bool,
    /// The clip's own sound was taken off it, as Extract audio does. The
    /// clip is then silent and shows no wave, whether or not the clip that
    /// sound went to is still on the timeline.
    #[serde(default)]
    pub has_sound_separated: bool,
    #[serde(default = "free_crop")]
    pub crop_ratio: String,
    #[serde(default = "one")]
    pub crop_scale: f64,
    /// Eight coordinates. Absent and `Default` are zero, not a full-frame quad.
    #[serde(default)]
    pub crop: Crop,
    #[serde(default)]
    pub reverse_path: String,
    #[serde(default)]
    pub reverse_intensifies_path: String,
    /// Held source frame. Absent and null stay unset.
    #[serde(default)]
    pub freeze: Option<FreezeInfo>,
    /// Steadying. Absent and null are off.
    #[serde(default)]
    pub stable: Option<VideoStable>,
    /// Algorithms run over the clip's frames, such as Enhance quality.
    /// Absent and null are none.
    #[serde(default)]
    pub video_algorithm: Option<VideoAlgorithm>,
    /// The phone photo library's own id for the item this file was copied
    /// from, so the phone's media browser can mark what a project already
    /// uses. Cutlass's own key; empty when the file came from anywhere
    /// else, and absent from the file then.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub library_id: String,
    /// When that library item was last changed there, as the library said
    /// before the file was copied, in milliseconds since 1970. Only an item
    /// still of that date looks as this file does. Cutlass's own key; 0
    /// when unknown, and absent from the file then.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub library_modified: i64,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// The reference editor's `video_algorithm` block: a list of algorithms,
/// each named by its `type`.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct VideoAlgorithm {
    #[serde(default)]
    pub algorithms: Vec<Algorithm>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// One algorithm over a clip's frames. The reference editor stores only
/// its `type`; the level is Cutlass's own key. The result is found by the
/// clip's file and level in the project folder, not stored here.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Algorithm {
    #[serde(default, rename = "type")]
    pub kind: String,
    /// For Enhance quality, [`Algorithm::HD`] or [`Algorithm::UHD`]; for
    /// Reduce image noise, [`Algorithm::WEAK`] or [`Algorithm::STRONG`];
    /// for Optical flow, the frames a second it fills the clip to, such as
    /// [`Algorithm::FRAME_RATES`]. 0 or below is off.
    #[serde(default)]
    pub level: i64,
    /// For Relight, the light's preset id, which `cutlass-effects` names.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
    /// For Relight, how strongly the light replaces the clip's own, 0 to
    /// 1. Absent is 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    /// For Relight's Custom light, its color as `#rrggbb`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub color: String,
    /// For Relight's Custom light, where it comes from in degrees: 0 from
    /// the right, 90 from above, 180 from the left. Absent is 135.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub angle: Option<f64>,
    /// For Auto reframe, the shape it reframes to, one of
    /// [`Reframe::RATIOS`].
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ratio: String,
    /// For Auto reframe, how still the frame holds: [`Reframe::FLEXIBLE`],
    /// [`Reframe::DEFAULT`] or [`Reframe::STABLE`]. Absent is the default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stability: Option<i64>,
    /// For Motion blur, the share of the sharp frame mixed back in, 0 to
    /// 1. Absent is 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<f64>,
    /// For Motion blur, where the blur reaches: [`MotionBlur::BOTH`],
    /// [`MotionBlur::FORWARD`] or [`MotionBlur::BACKWARD`]. Absent is both.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<i64>,
    /// For Auto reframe, how fast the frame may follow:
    /// [`Reframe::FAST`], [`Reframe::DEFAULT`] or [`Reframe::SLOW`].
    /// Absent is the default. For Motion blur, how many frames are made
    /// across each blur, one of [`MotionBlur::TIMES`]; absent is once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speed: Option<i64>,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

/// A clip's Motion blur: how long the blur is, how much of the sharp frame
/// is mixed back in, which way it reaches and how finely it is made.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionBlur {
    /// The blur's length as a share of a frame's time, 0 to 1.
    pub blur: f64,
    /// The share of the sharp frame mixed back in, 0 to 1.
    pub blend: f64,
    pub direction: i64,
    /// One of [`MotionBlur::TIMES`]: more makes a smoother blur.
    pub times: i64,
}

impl MotionBlur {
    /// The blur reaches before and after each frame.
    pub const BOTH: i64 = 0;
    /// The blur trails after each frame.
    pub const FORWARD: i64 = 1;
    /// The blur leads before each frame.
    pub const BACKWARD: i64 = 2;
    /// The speeds offered: Once, Twice, 4 times and 6 times.
    pub const TIMES: [i64; 4] = [1, 2, 4, 6];
}

/// A clip's Auto reframe: the shape it is cut to around its subject, how
/// still that cut holds and how fast it follows.
#[derive(Clone, Debug, PartialEq)]
pub struct Reframe {
    /// One of [`Reframe::RATIOS`].
    pub ratio: String,
    pub stability: i64,
    pub speed: i64,
}

impl Reframe {
    /// The project's own shape.
    pub const ORIGINAL: &'static str = "original";
    /// The shapes offered, wide then tall, the project's first.
    pub const RATIOS: [&'static str; 10] = [
        Self::ORIGINAL,
        "16:9",
        "4:3",
        "2.35:1",
        "2:1",
        "1.85:1",
        "9:16",
        "3:4",
        "5.8-inch",
        "1:1",
    ];
    /// Image stabilization: follows closely.
    pub const FLEXIBLE: i64 = 1;
    /// The middle setting of both choices.
    pub const DEFAULT: i64 = 2;
    /// Image stabilization: holds still longest.
    pub const STABLE: i64 = 3;
    /// Camera moving speed: quickest.
    pub const FAST: i64 = 1;
    /// Camera moving speed: slowest.
    pub const SLOW: i64 = 3;

    /// Width over height of `ratio` for a project `canvas` wide and high,
    /// or `None` when it is not one offered or the canvas has no size.
    #[must_use]
    pub fn aspect_of(ratio: &str, canvas: (u32, u32)) -> Option<f64> {
        let fraction = |w: f64, h: f64| Some(w / h);
        match ratio {
            Self::ORIGINAL => {
                (canvas.0 > 0 && canvas.1 > 0).then(|| f64::from(canvas.0) / f64::from(canvas.1))
            }
            "16:9" => fraction(16.0, 9.0),
            "4:3" => fraction(4.0, 3.0),
            "2.35:1" => fraction(2.35, 1.0),
            "2:1" => fraction(2.0, 1.0),
            "1.85:1" => fraction(1.85, 1.0),
            "9:16" => fraction(9.0, 16.0),
            "3:4" => fraction(3.0, 4.0),
            // A 5.8-inch phone's screen, 1125 by 2436.
            "5.8-inch" => fraction(1125.0, 2436.0),
            "1:1" => fraction(1.0, 1.0),
            _ => None,
        }
    }

    /// Width over height of this clip's shape in a project `canvas`.
    #[must_use]
    pub fn aspect(&self, canvas: (u32, u32)) -> Option<f64> {
        Self::aspect_of(&self.ratio, canvas)
    }
}

/// A clip's Relight: a preset light, or the Custom one, at a strength.
#[derive(Clone, Debug, PartialEq)]
pub struct Relight {
    pub preset: String,
    /// 0 to 1.
    pub strength: f64,
    /// The Custom light's color as `#rrggbb`, empty for the preset's own.
    pub color: String,
    /// The Custom light's direction in degrees.
    pub angle: f64,
}

impl Relight {
    /// The preset id of the light set by hand.
    pub const CUSTOM: &'static str = "custom";
    /// A Custom light's direction when none is stored: from the upper left.
    pub const DEFAULT_ANGLE: f64 = 135.0;
}

impl Algorithm {
    /// The reference editor's name for Enhance quality.
    pub const QUALITY_ENHANCE: &'static str = "QualityEnhance";
    /// Enhanced to 1080 on the short side.
    pub const HD: i64 = 1;
    /// Enhanced to 2160 on the short side.
    pub const UHD: i64 = 2;
    /// The reference editor's name for Reduce image noise.
    pub const NOISE_REDUCTION: &'static str = "NoiseReduction";
    /// Light noise taken out.
    pub const WEAK: i64 = 1;
    /// Heavy noise taken out.
    pub const STRONG: i64 = 2;
    /// The reference editor's name for Remove flicker, which evens out a
    /// clip's brightness from frame to frame.
    pub const DEFLICKER: &'static str = "Deflicker";
    /// Remove flicker on: Cutlass has the one level.
    pub const DEFLICKER_ON: i64 = 1;
    /// The reference editor's name for Optical flow, which fills a slowed
    /// clip with frames made between its own.
    pub const COMPLEMENT_FRAME: &'static str = "ComplementFrame";
    /// The frame rates Optical flow offers.
    pub const FRAME_RATES: [i64; 3] = [30, 50, 60];
    /// Cutlass's name for Relight, which lights a clip again from the depth
    /// of its frames.
    pub const RELIGHT: &'static str = "Relight";
    /// Cutlass's name for Auto reframe, which cuts a clip to a shape that
    /// follows its subject.
    pub const AUTO_REFRAME: &'static str = "AutoReframe";
    /// Cutlass's name for Motion blur, which blurs each frame along how
    /// things move through it.
    pub const MOTION_BLUR: &'static str = "MotionBlur";

    /// Whether the algorithm runs.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.level > 0
    }
}

impl MaterialVideo {
    /// The clip's Enhance quality, when it has one that is on.
    #[must_use]
    pub fn enhance(&self) -> Option<&Algorithm> {
        self.algorithm(Algorithm::QUALITY_ENHANCE)
    }

    /// The clip's Reduce image noise, when it has one that is on.
    #[must_use]
    pub fn denoise(&self) -> Option<&Algorithm> {
        self.algorithm(Algorithm::NOISE_REDUCTION)
    }

    /// The clip's Remove flicker, when it has one that is on.
    #[must_use]
    pub fn deflicker(&self) -> Option<&Algorithm> {
        self.algorithm(Algorithm::DEFLICKER)
    }

    /// The clip's Optical flow, when it has one that is on.
    #[must_use]
    pub fn interpolate(&self) -> Option<&Algorithm> {
        self.algorithm(Algorithm::COMPLEMENT_FRAME)
    }

    /// The clip's Relight, when it has one that is on with a preset.
    #[must_use]
    pub fn relight(&self) -> Option<Relight> {
        let algorithm = self
            .algorithm(Algorithm::RELIGHT)
            .filter(|algorithm| !algorithm.preset.is_empty())?;
        let strength = algorithm
            .strength
            .filter(|strength| strength.is_finite())
            .map_or(1.0, |strength| strength.clamp(0.0, 1.0));
        let angle = algorithm
            .angle
            .filter(|angle| angle.is_finite())
            .unwrap_or(Relight::DEFAULT_ANGLE);
        Some(Relight {
            preset: algorithm.preset.clone(),
            strength,
            color: algorithm.color.clone(),
            angle,
        })
    }

    /// The clip's Auto reframe, when it has one that is on with a shape.
    /// A setting out of range reads as the default.
    #[must_use]
    pub fn reframe(&self) -> Option<Reframe> {
        let algorithm = self
            .algorithm(Algorithm::AUTO_REFRAME)
            .filter(|algorithm| Reframe::RATIOS.contains(&algorithm.ratio.as_str()))?;
        let setting = |value: Option<i64>| {
            value
                .filter(|value| (Reframe::FLEXIBLE..=Reframe::STABLE).contains(value))
                .unwrap_or(Reframe::DEFAULT)
        };
        Some(Reframe {
            ratio: algorithm.ratio.clone(),
            stability: setting(algorithm.stability),
            speed: setting(algorithm.speed),
        })
    }

    /// The clip's Motion blur, when it has one that is on. A setting out of
    /// range reads as its default.
    #[must_use]
    pub fn motion_blur(&self) -> Option<MotionBlur> {
        let algorithm = self.algorithm(Algorithm::MOTION_BLUR)?;
        let share = |value: Option<f64>, absent: f64| {
            value
                .filter(|value| value.is_finite())
                .map_or(absent, |value| value.clamp(0.0, 1.0))
        };
        Some(MotionBlur {
            blur: share(algorithm.strength, 1.0),
            blend: share(algorithm.blend, 0.0),
            direction: algorithm
                .direction
                .filter(|direction| (MotionBlur::BOTH..=MotionBlur::BACKWARD).contains(direction))
                .unwrap_or(MotionBlur::BOTH),
            times: algorithm
                .speed
                .filter(|times| MotionBlur::TIMES.contains(times))
                .unwrap_or(1),
        })
    }

    /// The clip's algorithm named `kind`, when it has one that is on.
    #[must_use]
    pub fn algorithm(&self, kind: &str) -> Option<&Algorithm> {
        self.video_algorithm
            .as_ref()?
            .algorithms
            .iter()
            .find(|algorithm| algorithm.kind == kind && algorithm.is_on())
    }
}

/// How a clip is steadied: the reference editor's `stable` block, a level
/// and the file of corrections.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct VideoStable {
    /// 1 cuts least, 2 is the recommended level, 3 is the most stable.
    /// 0 or below is off.
    #[serde(default, rename = "stable_level")]
    pub level: i64,
    /// The measured camera path in the project folder, once there is one.
    #[serde(default)]
    pub matrix_path: String,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl VideoStable {
    /// Least cut away.
    pub const MINIMUM_CUT: i64 = 1;
    pub const RECOMMENDED: i64 = 2;
    pub const MOST_STABLE: i64 = 3;

    /// Whether the clip is steadied.
    #[must_use]
    pub fn is_on(&self) -> bool {
        self.level > 0
    }
}

/// A crop quad. Each corner is an `x` and a `y`. Zero is the empty value.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Crop {
    #[serde(default)]
    pub upper_left_x: f64,
    #[serde(default)]
    pub upper_left_y: f64,
    #[serde(default)]
    pub upper_right_x: f64,
    #[serde(default)]
    pub upper_right_y: f64,
    #[serde(default)]
    pub lower_left_x: f64,
    #[serde(default)]
    pub lower_left_y: f64,
    #[serde(default)]
    pub lower_right_x: f64,
    #[serde(default)]
    pub lower_right_y: f64,
}

impl Crop {
    /// The crop of a `media` picture that has `shape`'s shape and is as
    /// large as fits, at `at` along the room it has to move (0 is the left
    /// or top edge, 1 the other). A picture cropped so is drawn filling a
    /// box of that shape. `None` when a size is not above zero.
    #[must_use]
    pub fn window(shape: (f64, f64), media: (f64, f64), at: (f64, f64)) -> Option<Self> {
        let sizes = [shape.0, shape.1, media.0, media.1];
        if sizes.iter().any(|size| !size.is_finite() || *size <= 0.0) {
            return None;
        }
        let (want, have) = (shape.0 / shape.1, media.0 / media.1);
        let (across, down) = if have > want {
            (want / have, 1.0)
        } else {
            (1.0, have / want)
        };
        let left = (1.0 - across) * at.0.clamp(0.0, 1.0);
        let top = (1.0 - down) * at.1.clamp(0.0, 1.0);
        let (right, bottom) = (left + across, top + down);
        Some(Self {
            upper_left_x: left,
            upper_left_y: top,
            upper_right_x: right,
            upper_right_y: top,
            lower_left_x: left,
            lower_left_y: bottom,
            lower_right_x: right,
            lower_right_y: bottom,
        })
    }
}

/// The source frame a freeze holds across the segment's target range.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct FreezeInfo {
    #[serde(default)]
    pub source_material_id: String,
    #[serde(default)]
    pub source_material_path: String,
    #[serde(default)]
    pub reverse_material_path: String,
    #[serde(default)]
    pub timestamp: Micros,
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl MaterialVideo {
    /// Resource-mapping fallback for `duration`. An absent key stays zero.
    pub const MAPPING_DURATION: Micros = Micros(3_000_000);

    pub fn new(id: impl Into<MaterialId>) -> Self {
        Self {
            id: id.into(),
            ..Self::default()
        }
    }

    /// Keep whether the file has a sound track, as read from it. Set the
    /// kind first: a still has none, and that is not worth a word.
    pub fn note_sound(&mut self, has: bool) {
        self.has_audio = has;
        self.no_sound = !has && !self.is_still();
    }

    /// The material is one still picture: a photo, or an image such as a
    /// PNG or WebP. A still plays as long as its clip does. A GIF moves,
    /// so it is not one.
    #[must_use]
    pub fn is_still(&self) -> bool {
        self.kind == crate::MetaType::Photo.as_str() || self.kind == crate::MetaType::Image.as_str()
    }

    /// The `kind` a 3D model's material is written with. What tells is its
    /// file, see [`Self::is_model`].
    pub const MODEL: &str = "model";

    /// The material is a 3D model: its file is a `.glb`, in either case.
    /// Its file decides and not its kind, as for a Lottie, so a model
    /// reads the same whoever wrote the draft.
    #[must_use]
    pub fn is_model(&self) -> bool {
        std::path::Path::new(&self.path)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("glb"))
    }

    /// The material has no length of its own, so its clip can be any
    /// length and has no stretch of media to slip or run out of: a still,
    /// or a 3D model, whose animation starts over or holds.
    #[must_use]
    pub fn is_endless(&self) -> bool {
        self.is_still() || self.is_model()
    }

    /// The material is filmed footage or a moving picture, whose frames a
    /// tool can read from its file: not a photo and not a 3D model. An
    /// `image` counts, as it always has for these tools.
    #[must_use]
    pub fn has_frames(&self) -> bool {
        self.kind != crate::MetaType::Photo.as_str() && !self.is_model()
    }
}

impl Default for MaterialVideo {
    fn default() -> Self {
        Self {
            id: MaterialId::default(),
            kind: String::new(),
            path: String::new(),
            width: 0,
            height: 0,
            duration: Micros(0),
            has_audio: false,
            no_sound: false,
            has_sound_separated: false,
            crop_ratio: free_crop(),
            crop_scale: 1.0,
            crop: Crop::default(),
            reverse_path: String::new(),
            reverse_intensifies_path: String::new(),
            freeze: None,
            stable: None,
            video_algorithm: None,
            library_id: String::new(),
            library_modified: 0,
            rest: Map::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_keeps_the_shape_as_large_as_fits_where_it_is_asked() {
        // A 720x900 picture in a 9:16 box keeps its full height and the
        // middle 0.703 of its width.
        let crop = Crop::window((1080.0, 1920.0), (720.0, 900.0), (0.5, 0.5)).unwrap();
        let across = crop.upper_right_x - crop.upper_left_x;
        assert!((across - 0.703_125).abs() < 1e-12, "{across}");
        assert!((crop.upper_left_x - 0.148_437_5).abs() < 1e-12);
        assert_eq!((crop.upper_left_y, crop.lower_left_y), (0.0, 1.0));
        // A tall picture in a wide box keeps its full width, from the top.
        let crop = Crop::window((16.0, 9.0), (9.0, 16.0), (0.0, 0.0)).unwrap();
        assert_eq!((crop.upper_left_x, crop.upper_right_x), (0.0, 1.0));
        assert_eq!(crop.upper_left_y, 0.0);
        let down = crop.lower_left_y - crop.upper_left_y;
        assert!((down - (9.0 / 16.0) * (9.0 / 16.0)).abs() < 1e-12, "{down}");
        // The same shape keeps it all; no size, or a size that is not a
        // number, has no window.
        let all = Crop::window((2.0, 1.0), (200.0, 100.0), (0.5, 0.5)).unwrap();
        assert_eq!((all.upper_left_x, all.lower_right_x), (0.0, 1.0));
        assert_eq!((all.upper_left_y, all.lower_right_y), (0.0, 1.0));
        assert_eq!(Crop::window((0.0, 1.0), (1.0, 1.0), (0.5, 0.5)), None);
        assert_eq!(Crop::window((1.0, 1.0), (f64::NAN, 1.0), (0.5, 0.5)), None);
    }

    #[test]
    fn the_library_id_round_trips_and_is_left_out_when_empty() {
        let mut video = MaterialVideo::new("m");
        let plain = serde_json::to_value(&video).unwrap();
        assert!(plain.get("library_id").is_none());
        assert!(plain.get("library_modified").is_none());
        video.library_id = "ABC/L0/001".to_owned();
        video.library_modified = 1_700_000_000_123;
        let text = serde_json::to_string(&video).unwrap();
        let back: MaterialVideo = serde_json::from_str(&text).unwrap();
        assert_eq!(back.library_id, "ABC/L0/001");
        assert_eq!(back.library_modified, 1_700_000_000_123);
        assert!(back.rest.get("library_id").is_none());
        assert!(back.rest.get("library_modified").is_none());
    }

    #[test]
    fn a_photo_and_an_image_are_stills_and_a_video_and_a_gif_are_not() {
        let kind = |kind: &str| MaterialVideo {
            kind: kind.to_owned(),
            ..MaterialVideo::new("m")
        };
        assert!(kind("photo").is_still() && kind("image").is_still());
        assert!(!kind("video").is_still() && !kind("gif").is_still() && !kind("").is_still());
    }

    #[test]
    fn a_model_is_told_by_its_file_and_has_no_length_of_its_own() {
        let video = |kind: &str, path: &str| MaterialVideo {
            kind: kind.to_owned(),
            path: path.to_owned(),
            ..MaterialVideo::new("m")
        };
        for kind in [MaterialVideo::MODEL, "video", "photo", ""] {
            for path in ["media/car.glb", "/a b/CAR.GLB"] {
                let model = video(kind, path);
                assert!(model.is_model() && model.is_endless() && !model.has_frames());
            }
        }
        for path in ["car.gltf", "glb", ".glb", "car.glb.mp4", ""] {
            assert!(!video(MaterialVideo::MODEL, path).is_model(), "{path}");
        }
        assert!(video("photo", "a.png").is_endless() && !video("photo", "a.png").has_frames());
        assert!(video("image", "a.png").is_endless() && video("image", "a.png").has_frames());
        assert!(!video("video", "a.mp4").is_endless() && video("video", "a.mp4").has_frames());
    }

    #[test]
    fn construction_matches_a_missing_object_and_not_the_mapping_duration() {
        let video = MaterialVideo::default();
        let parsed: MaterialVideo = serde_json::from_str("{}").unwrap();
        assert_eq!(video, parsed);
        assert_eq!(video.crop_ratio, "free");
        assert_eq!(video.crop_scale, 1.0);
        assert_eq!(video.crop, Crop::default());
        assert_eq!(video.crop.upper_left_x, 0.0);
        assert_eq!(video.duration, Micros(0));
        assert_ne!(video.duration, MaterialVideo::MAPPING_DURATION);
        assert_eq!(MaterialVideo::new("clip").id.as_str(), "clip");
        assert_eq!(MaterialVideo::new("clip").duration, Micros(0));
        assert!(video.freeze.is_none());
        let cleared: MaterialVideo = serde_json::from_str(r#"{"freeze":null}"#).unwrap();
        assert!(cleared.freeze.is_none());
        let held: MaterialVideo = serde_json::from_str(
            r#"{"freeze":{"source_material_id":"src","source_material_path":"clip","reverse_material_path":"","timestamp":1500}}"#,
        )
        .unwrap();
        let freeze = held.freeze.unwrap();
        assert_eq!(freeze.source_material_id, "src");
        assert_eq!(freeze.timestamp, Micros(1500));
    }

    #[test]
    fn motion_blur_reads_its_settings_and_a_wrong_one_reads_as_its_default() {
        let video: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"MotionBlur","level":1,"strength":0.5,"blend":0.25,"direction":2,"speed":4}]}}"#,
        )
        .unwrap();
        assert_eq!(
            video.motion_blur(),
            Some(MotionBlur {
                blur: 0.5,
                blend: 0.25,
                direction: MotionBlur::BACKWARD,
                times: 4
            })
        );
        let odd: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"MotionBlur","level":1,"strength":7,"direction":5,"speed":3}]}}"#,
        )
        .unwrap();
        assert_eq!(
            odd.motion_blur(),
            Some(MotionBlur {
                blur: 1.0,
                blend: 0.0,
                direction: MotionBlur::BOTH,
                times: 1
            })
        );
        let off: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"MotionBlur","level":0}]}}"#,
        )
        .unwrap();
        assert!(off.motion_blur().is_none());
    }

    #[test]
    fn auto_reframe_reads_its_shape_and_settings_and_a_wrong_one_reads_as_off_or_default() {
        let video: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"AutoReframe","level":1,"ratio":"9:16","stability":3,"speed":9}]}}"#,
        )
        .unwrap();
        let reframe = video.reframe().unwrap();
        assert_eq!(
            (reframe.ratio.as_str(), reframe.stability, reframe.speed),
            ("9:16", Reframe::STABLE, Reframe::DEFAULT)
        );
        assert_eq!(reframe.aspect((1920, 1080)), Some(9.0 / 16.0));
        let back = serde_json::to_value(&video).unwrap();
        assert_eq!(back["video_algorithm"]["algorithms"][0]["ratio"], "9:16");
        let odd: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"AutoReframe","level":1,"ratio":"7:5"}]}}"#,
        )
        .unwrap();
        assert!(odd.reframe().is_none());
        for ratio in Reframe::RATIOS {
            let aspect = Reframe::aspect_of(ratio, (1080, 1920)).unwrap();
            assert!(aspect.is_finite() && aspect > 0.0, "{ratio}");
        }
        assert_eq!(
            Reframe::aspect_of(Reframe::ORIGINAL, (1080, 1920)),
            Some(0.5625)
        );
        assert_eq!(Reframe::aspect_of(Reframe::ORIGINAL, (0, 1920)), None);
        // Nothing new is written for an algorithm that is not Auto reframe.
        let plain = serde_json::to_value(Algorithm::default()).unwrap();
        assert!(plain.get("ratio").is_none() && plain.get("speed").is_none());
    }

    #[test]
    fn a_stable_block_reads_and_writes_its_level_and_keeps_unknown_keys() {
        let video: MaterialVideo = serde_json::from_str(
            r#"{"stable":{"stable_level":2,"matrix_path":"Resources/video_stable/a.json","time_range":{"start":0,"duration":5}}}"#,
        )
        .unwrap();
        let stable = video.stable.clone().unwrap();
        assert_eq!(stable.level, VideoStable::RECOMMENDED);
        assert!(stable.is_on());
        assert_eq!(stable.matrix_path, "Resources/video_stable/a.json");
        assert!(stable.rest.contains_key("time_range"));
        let back: MaterialVideo =
            serde_json::from_str(&serde_json::to_string(&video).unwrap()).unwrap();
        assert_eq!(back, video);
        let off: MaterialVideo = serde_json::from_str(r#"{"stable":{"stable_level":0}}"#).unwrap();
        assert!(!off.stable.unwrap().is_on());
        let null: MaterialVideo = serde_json::from_str(r#"{"stable":null}"#).unwrap();
        assert!(null.stable.is_none());
    }

    #[test]
    fn an_enhance_reads_its_level_and_keeps_unknown_keys() {
        let video: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"Deflicker","level":1},{"type":"QualityEnhance","level":2,"model_id":"x"}],"gameplay":null}}"#,
        )
        .unwrap();
        let enhance = video.enhance().unwrap();
        assert_eq!(enhance.level, Algorithm::UHD);
        assert!(enhance.rest.contains_key("model_id"));
        assert!(
            video
                .video_algorithm
                .as_ref()
                .unwrap()
                .rest
                .contains_key("gameplay")
        );
        let back: MaterialVideo =
            serde_json::from_str(&serde_json::to_string(&video).unwrap()).unwrap();
        assert_eq!(back, video);
        // The reference editor's own block, with only a type, is off.
        let theirs: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"QualityEnhance"}]}}"#,
        )
        .unwrap();
        assert!(theirs.enhance().is_none());
        for none in [
            "{}",
            r#"{"video_algorithm":null}"#,
            r#"{"video_algorithm":{}}"#,
        ] {
            let video: MaterialVideo = serde_json::from_str(none).unwrap();
            assert!(video.enhance().is_none(), "{none}");
        }
    }

    #[test]
    fn a_noise_reduction_reads_apart_from_an_enhance() {
        let video: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"QualityEnhance","level":1},{"type":"NoiseReduction","level":2}]}}"#,
        )
        .unwrap();
        assert_eq!(video.denoise().unwrap().level, Algorithm::STRONG);
        assert_eq!(video.enhance().unwrap().level, Algorithm::HD);
        let only: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"NoiseReduction","level":0},{"type":"QualityEnhance","level":1}]}}"#,
        )
        .unwrap();
        assert!(only.denoise().is_none());
        assert!(only.algorithm("Deflicker").is_none());
    }

    #[test]
    fn a_relight_reads_its_preset_strength_and_light_and_others_stay_bare() {
        let video: MaterialVideo = serde_json::from_str(
            r##"{"video_algorithm":{"algorithms":[{"type":"Relight","level":1,"preset":"custom","strength":0.4,"color":"#ff8800","angle":30},{"type":"QualityEnhance","level":1}]}}"##,
        )
        .unwrap();
        assert_eq!(
            video.relight(),
            Some(Relight {
                preset: "custom".into(),
                strength: 0.4,
                color: "#ff8800".into(),
                angle: 30.0,
            })
        );
        let back = serde_json::to_string(&video).unwrap();
        assert!(back.contains(r#""strength":0.4"#), "{back}");
        // Fields Relight does not use are not written for the others.
        assert!(
            back.contains(r#"{"type":"QualityEnhance","level":1}"#),
            "{back}"
        );
        let bare: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"Relight","level":1,"preset":"warm","strength":7}]}}"#,
        )
        .unwrap();
        let relight = bare.relight().unwrap();
        assert_eq!(
            (relight.strength, relight.angle),
            (1.0, Relight::DEFAULT_ANGLE)
        );
        for off in [
            r#"{"video_algorithm":{"algorithms":[{"type":"Relight","level":0,"preset":"warm"}]}}"#,
            r#"{"video_algorithm":{"algorithms":[{"type":"Relight","level":1}]}}"#,
        ] {
            let video: MaterialVideo = serde_json::from_str(off).unwrap();
            assert!(video.relight().is_none(), "{off}");
        }
    }

    #[test]
    fn an_optical_flow_reads_its_frame_rate_and_keeps_its_sub_type() {
        let video: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"ComplementFrame","level":60,"complement_frame_type":"optical_flow"}]}}"#,
        )
        .unwrap();
        let flow = video.interpolate().unwrap();
        assert_eq!(flow.level, 60);
        assert!(flow.rest.contains_key("complement_frame_type"));
        assert!(video.enhance().is_none() && video.denoise().is_none());
        let theirs: MaterialVideo = serde_json::from_str(
            r#"{"video_algorithm":{"algorithms":[{"type":"ComplementFrame"}]}}"#,
        )
        .unwrap();
        assert!(theirs.interpolate().is_none());
    }
}
