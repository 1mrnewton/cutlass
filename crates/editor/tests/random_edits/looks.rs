//! Random edits of how clips look and sound, and of the canvas.

use cutlass_editor::{EffectPlace, effect_requests};
use cutlass_effects::{Mask, MaskMode, MaskShape, Matting, Removal, Selection};
use cutlass_model::{
    CAMERA_PRESETS, CanvasPattern, Clip as Pose, Cover, Crop, FillChannel, FollowWith,
    GradientStop, LockWith, Normalize, SegmentId, ShapeGradient, ShapeKind, ShapePoint, StrokeCap,
    StrokeJoin, TrackMode, TrackPath, TrackSample, TrackType, UniformScale, VoiceChange,
};
use cutlass_session::{
    CANVAS_SHAPES, CanvasFit, ClipAttributes, FitFocus, FocusOn, GradePart, Request, TrackedMask,
};

use crate::world::{Clip, World};

const DRAWN: [TrackType; 3] = [TrackType::Video, TrackType::Sticker, TrackType::Text];
const TEXT: [TrackType; 1] = [TrackType::Text];
const VIDEO: [TrackType; 1] = [TrackType::Video];
const PLAYS: [TrackType; 2] = [TrackType::Video, TrackType::Audio];
const LAYERS: [TrackType; 3] = [TrackType::Effect, TrackType::Filter, TrackType::Adjust];

/// One edit of a look.
pub fn edit(world: &mut World<'_>) -> Vec<Request> {
    match world.rng.below(100) {
        0..=17 => vec![crate::cuts::keys(world)],
        18..=31 => vec![pose(world)],
        32..=43 => vec![sound(world)],
        44..=55 => vec![text(world)],
        56..=62 => vec![shape(world)],
        63..=72 => effect(world),
        73..=80 => vec![mask(world)],
        81..=85 => vec![follow(world)],
        86..=92 => vec![camera(world)],
        _ => vec![canvas(world)],
    }
}

/// A new shape, effect, filter, adjustment or camera.
pub fn add(world: &mut World<'_>, start: cutlass_model::Micros) -> Vec<Request> {
    let segment_id = world.new_clip();
    let material_id = world.new_material();
    let duration = world.length();
    match world.rng.below(6) {
        0 => vec![Request::AddShape {
            track_id: world.lane(&TrackType::Sticker),
            segment_id,
            material_id,
            start,
            duration,
            kind: world.rng.one(&ShapeKind::ALL),
        }],
        1 => {
            let count = world.rng.below(5);
            vec![Request::DrawShape {
                track_id: world.lane(&TrackType::Sticker),
                segment_id,
                material_id,
                start,
                duration,
                points: (0..count).map(|_| point(world)).collect(),
                closed: world.rng.flip(),
            }]
        }
        2 => {
            let recipe = world.rng.pick(cutlass_effects::bundled()).unwrap();
            let effect_id = if world.rng.chance(5) {
                "nothing".to_owned()
            } else {
                recipe.effect_id()
            };
            let on = world.rng.flip().then(|| world.clip_of(&DRAWN).id);
            effect_requests(
                world.draft,
                &effect_id,
                &EffectPlace {
                    track_id: world.lane(&TrackType::Effect),
                    segment_id,
                    material_id,
                    start,
                    duration,
                    on,
                },
            )
        }
        3 => vec![Request::AddFilter {
            track_id: world.lane(&TrackType::Filter),
            segment_id,
            material_id,
            start,
            duration,
            filter_id: world
                .rng
                .pick(cutlass_effects::looks())
                .unwrap()
                .effect_id(),
        }],
        4 => vec![Request::AddAdjustment {
            track_id: world.lane(&TrackType::Adjust),
            segment_id,
            material_id,
            start,
            duration,
        }],
        _ => vec![Request::AddCamera {
            track_id: world.lane(&TrackType::Camera),
            segment_id,
            material_id,
            start,
            duration,
            lens: world.rng.number(10.0, 200.0),
            preset: world
                .rng
                .flip()
                .then(|| world.rng.pick(CAMERA_PRESETS).unwrap().id.to_owned()),
        }],
    }
}

fn point(world: &mut World<'_>) -> ShapePoint {
    let mut two = || [world.rng.number(-1.0, 1.0), world.rng.number(-1.0, 1.0)];
    ShapePoint {
        at: two(),
        handle_in: two(),
        handle_out: two(),
        round: 0.0,
    }
}

fn pose(world: &mut World<'_>) -> Request {
    let segment_id = world.clip_of(&DRAWN).id;
    match world.rng.below(19) {
        0 => Request::SetMirror {
            segment_id,
            horizontal: world.rng.flip(),
        },
        1 => Request::SetVerticalFlip {
            segment_id,
            vertical: world.rng.flip(),
        },
        2 => Request::SetRotation {
            segment_id,
            degrees: world.rng.number(-360.0, 360.0),
        },
        3 => Request::SetPivot {
            segment_id,
            x: world.rng.number(-1.0, 1.0),
            y: world.rng.number(-1.0, 1.0),
        },
        4 => Request::SetPosition {
            segment_id,
            x: world.rng.number(-1.0, 1.0),
            y: world.rng.number(-1.0, 1.0),
        },
        5 => Request::SetScale {
            segment_id,
            scale: world.rng.number(0.0, 4.0),
        },
        6 => Request::SetUniformScale {
            segment_id,
            on: world.rng.flip(),
        },
        7 => Request::SetScaleAxes {
            segment_id,
            x: world.rng.number(0.0, 4.0),
            y: world.rng.number(0.0, 4.0),
        },
        8 => Request::SetOpacity {
            segment_id,
            opacity: world.rng.number(0.0, 1.0),
        },
        9 => Request::SetMoveBlur {
            segment_id,
            frames: world.rng.number(0.0, 4.0),
        },
        10 => Request::SetClipEdge {
            segment_id,
            corners: world.rng.flip().then(|| world.rng.number(0.0, 1.0)),
            border_width: world.rng.flip().then(|| world.rng.number(0.0, 1.0)),
            border_color: world.rng.flip().then(|| world.color()),
        },
        11 => Request::SetFrameless {
            segment_id,
            on: world.rng.flip(),
        },
        12 => {
            let side = world.rng.number(0.0, 0.4);
            Request::SetCrop {
                segment_id,
                crop: Crop {
                    upper_left_x: side,
                    upper_left_y: 0.0,
                    upper_right_x: 1.0,
                    upper_right_y: 0.0,
                    lower_left_x: side,
                    lower_left_y: 1.0,
                    lower_right_x: 1.0,
                    lower_right_y: 1.0,
                },
            }
        }
        13 => Request::SetFit {
            segment_id,
            fit: world.rng.one(&[CanvasFit::Fill, CanvasFit::Fit]),
            focus: world.rng.one(&[
                None,
                Some(FitFocus::At([0.2, 0.9])),
                Some(FitFocus::At([f64::NAN, 2.0])),
                Some(FitFocus::Found(FocusOn::Faces)),
            ]),
        },
        14 => {
            let to = world.several(3);
            Request::PasteAttributes {
                segment_ids: to,
                attributes: Box::new(ClipAttributes {
                    clip: world.rng.flip().then(|| {
                        let mut pose = Pose {
                            alpha: world.rng.number(0.0, 1.0),
                            ..Pose::default()
                        };
                        pose.transform.x = world.rng.number(-1.0, 1.0);
                        pose
                    }),
                    uniform_scale: world.rng.flip().then(|| UniformScale {
                        value: world.rng.number(0.1, 3.0),
                        ..UniformScale::default()
                    }),
                    volume: world.rng.flip().then(|| world.rng.number(0.0, 2.0)),
                }),
            }
        }
        15 => Request::SetActive {
            segment_id,
            active: world.rng.flip(),
        },
        16 => Request::SetBlend {
            segment_id,
            material_id: world.new_material(),
            mode: world
                .rng
                .one(&[
                    "blend-multiply",
                    "blend-screen",
                    "blend-difference",
                    "",
                    "other",
                ])
                .to_owned(),
        },
        17 => Request::SetBlendOn {
            segment_id,
            on: world.rng.flip(),
        },
        _ => Request::SetReframe {
            segment_id,
            ratio: world.rng.one(&["9:16", "1:1", "", "x"]).to_owned(),
            stability: world.rng.between(-1, 4),
            speed: world.rng.between(-1, 4),
        },
    }
}

fn sound(world: &mut World<'_>) -> Request {
    let clip = world.clip_of(&PLAYS);
    let segment_id = clip.id;
    match world.rng.below(14) {
        0 | 1 => Request::SetVolume {
            segment_id,
            volume: world.rng.number(0.0, 4.0),
        },
        2..=4 => Request::SetFade {
            segment_id,
            fade_id: world.new_material(),
            fade_in: world.rng.time(0, 3_000_000),
            fade_out: world.rng.time(0, 3_000_000),
        },
        5 => Request::SetNormalize {
            segment_id,
            normalize: world.rng.chance(80).then(|| {
                Normalize::new(world.rng.number(-30.0, -5.0), world.rng.number(-10.0, 10.0))
            }),
        },
        6 => Request::SetFillChannel {
            segment_id,
            side: world
                .rng
                .one(&[None, Some(FillChannel::Left), Some(FillChannel::Right)]),
        },
        7 => Request::SetVoice {
            segment_id,
            voice: world.rng.chance(80).then(|| {
                VoiceChange::new(
                    world.rng.one(&["robot", "deep", "chipmunk", "nobody"]),
                    world.rng.number(0.0, 1.0),
                )
            }),
        },
        8 => Request::SetCleanVoice {
            segment_id,
            reduce_noise: world.rng.flip(),
            enhance: world.rng.flip().then(|| world.rng.number(0.0, 100.0)),
        },
        9 => Request::SetStable {
            segment_id,
            level: world.rng.between(-1, 4),
        },
        10 => Request::SetEnhance {
            segment_id,
            level: world.rng.between(-1, 3),
        },
        11 => Request::SetDenoise {
            segment_id,
            level: world.rng.between(-1, 3),
        },
        12 => Request::SetInterpolate {
            segment_id,
            fps: world.rng.one(&[0, -1, 30, 60, i64::MAX]),
        },
        _ => Request::SetMotionBlur {
            segment_id,
            on: world.rng.flip(),
            blur: world.rng.number(0.0, 1.0),
            blend: world.rng.number(0.0, 1.0),
            direction: world.rng.between(-1, 3),
            times: world.rng.between(-1, 4),
        },
    }
}

fn text(world: &mut World<'_>) -> Request {
    let segment_id = world.clip_of(&TEXT).id;
    let face = world.rng.one(&["Inter-Regular", ""]).to_owned();
    match world.rng.below(20) {
        0 => Request::SetTextContent {
            segment_id,
            content: world
                .rng
                .one(&["Longer words", "", "a", "é\n\n👍🏽"])
                .to_owned(),
        },
        1 => Request::SetTextSize {
            segment_id,
            size: world.rng.number(1.0, 200.0),
            face,
        },
        2 => Request::SetTextColor {
            segment_id,
            color: world.color(),
            face,
        },
        3 => Request::SetTextAlign {
            segment_id,
            alignment: world.rng.one(&[0, 1, 2, -1, 9]),
            face,
            line_width: world.rng.number(0.0, 1.0),
        },
        4 => Request::SetTextPattern {
            segment_id,
            bold: world.rng.flip(),
            italic: world.rng.flip(),
            underline: world.rng.flip(),
            face,
        },
        5 => Request::SetTextSlant {
            segment_id,
            degrees: world.rng.number(-45.0, 45.0),
        },
        6 => Request::SetTextRangePattern {
            segment_id,
            start: world.rng.one(&[0, 1, 3, usize::MAX]),
            end: world.rng.one(&[0, 1, 4, 9, usize::MAX]),
            bold: Some(world.rng.flip()),
            italic: None,
            underline: Some(world.rng.flip()),
            face,
        },
        7 => Request::SetTextRangeColor {
            segment_id,
            start: world.rng.one(&[0, 1, 3, usize::MAX]),
            end: world.rng.one(&[0, 1, 4, 9, usize::MAX]),
            color: world.color(),
            face,
        },
        8 => Request::SetLetterSpacing {
            segment_id,
            spacing: world.rng.number(-1.0, 1.0),
            face,
        },
        9 => Request::SetLineSpacing {
            segment_id,
            spacing: world.rng.number(-1.0, 1.0),
            face,
        },
        10 => Request::SetTextOutline {
            segment_id,
            color: world.color(),
            width: world.rng.number(0.0, 1.0),
        },
        11 => Request::SetTextShadow {
            segment_id,
            color: world.color(),
            distance: world.rng.number(0.0, 20.0),
            angle: world.rng.number(-180.0, 180.0),
            blur: world.rng.number(0.0, 1.0),
        },
        12 => Request::SetTextCurve {
            segment_id,
            on: world.rng.flip(),
            degrees: world.rng.number(-360.0, 360.0),
        },
        13 => Request::SetTextGradient {
            segment_id,
            stops: (0..world.rng.below(4))
                .map(|_| {
                    let color = world.color();
                    GradientStop::new(&color, world.rng.number(0.0, 1.0))
                })
                .collect(),
            angle: world.rng.number(0.0, 360.0),
            radial: world.rng.flip(),
        },
        14 => Request::SetTextTyping {
            segment_id,
            on: world.rng.flip(),
            rate: world.rng.number(1.0, 60.0),
            duration: world.rng.time(0, 3_000_000).0,
            delay: world.rng.time(0, 3_000_000).0,
            caret: world.rng.flip(),
            caret_color: world.color(),
            caret_width: world.rng.flip().then(|| world.rng.number(0.0, 1.0)),
            caret_blink: world.rng.number(0.0, 5.0),
        },
        15 => Request::SetTextGlow {
            segment_id,
            glow_id: world.new_material(),
            color: world.color(),
            strength: world.rng.number(0.0, 1.0),
            range: world.rng.number(0.0, 1.0),
            rays: world.rng.flip().then(|| world.rng.flip()),
            lean: None,
            even: None,
        },
        16 => Request::SetTextBackground {
            segment_id,
            color: world.color(),
            alpha: world.rng.number(0.0, 1.0),
            round: world.rng.number(0.0, 1.0),
        },
        17 => Request::SetCaptionStyle {
            segment_id,
            style: world
                .rng
                .pick(&cutlass_captions::CAPTION_STYLES)
                .map(|style| style.key.to_owned())
                .unwrap_or_default(),
        },
        18 => Request::SetCaptionKeyword {
            segment_id,
            word: world.rng.below(6),
            on: world.rng.flip(),
        },
        _ => Request::SetCaptionStagger {
            segment_id,
            millis: world.rng.time(0, 500).0,
        },
    }
}

fn shape(world: &mut World<'_>) -> Request {
    let segment_id = world.clip_of(&[TrackType::Sticker]).id;
    match world.rng.below(11) {
        0 => Request::SetShapeSize {
            segment_id,
            width: world.rng.number(1.0, 900.0),
            height: world.rng.number(1.0, 900.0),
        },
        1 => Request::SetShapeFill {
            segment_id,
            color: world.color(),
            opacity: world.rng.number(0.0, 1.0),
        },
        2 => Request::SetShapeGradient {
            segment_id,
            gradient: world.rng.flip().then(|| ShapeGradient {
                radial: world.rng.flip(),
                end: world.color(),
                angle: world.rng.number(0.0, 360.0),
                stops: Vec::new(),
                rest: serde_json::Map::new(),
            }),
        },
        3 => Request::SetShapeStroke {
            segment_id,
            color: world.color(),
            width: world.rng.number(0.0, 40.0),
            opacity: world.rng.number(0.0, 1.0),
            style: world.rng.one(&[0, 1, 2, -1, 99]),
        },
        4 => Request::SetShapeStrokeEnds {
            segment_id,
            cap: StrokeCap::Round,
            join: StrokeJoin::Round,
        },
        5 => Request::SetShapeCorners {
            segment_id,
            radius: (0..world.rng.below(6))
                .map(|_| world.rng.number(0.0, 1.0))
                .collect(),
        },
        6 => Request::SetShapeShadow {
            segment_id,
            color: world.color(),
            distance: world.rng.number(0.0, 100.0),
            angle: world.rng.number(-180.0, 180.0),
            opacity: world.rng.number(0.0, 1.0),
        },
        7 => Request::SetShapeSoftness {
            segment_id,
            softness: world.rng.number(0.0, 100.0),
        },
        8 => Request::SetShapeGlow {
            segment_id,
            color: world.color(),
            radius: world.rng.number(0.0, 100.0),
            opacity: world.rng.number(0.0, 1.0),
        },
        9 => Request::SetShapeGlass {
            segment_id,
            edge: world.rng.number(0.0, 1.0),
            bend: world.rng.number(0.0, 1.0),
            shine: world.rng.number(0.0, 1.0),
            split: world.rng.number(0.0, 1.0),
            light: world.rng.number(-180.0, 180.0),
        },
        _ => Request::SetShapeTrim {
            segment_id,
            start: world.rng.number(0.0, 1.0),
            end: world.rng.number(0.0, 1.0),
            offset: world.rng.number(0.0, 1.0),
        },
    }
}

fn effect(world: &mut World<'_>) -> Vec<Request> {
    let clip = if world.rng.chance(40) {
        world.clip_of(&LAYERS)
    } else {
        world.clip_of(&DRAWN)
    };
    let segment_id = clip.id;
    let material_id = world.new_material();
    vec![match world.rng.below(16) {
        0 | 1 => Request::BindEffect {
            segment_id: world.clip_of(&LAYERS).id,
            clip: world.rng.chance(80).then(|| world.clip_of(&DRAWN).id),
        },
        2 => Request::EffectOnMainVideo {
            segment_id: world.clip_of(&LAYERS).id,
        },
        3 => Request::SetHsl {
            segment_id,
            material_id,
            color: world.rng.one(&[0, 1, 7, 8, 255]),
            hue: world.rng.number(-1.0, 1.0),
            saturation: world.rng.number(-1.0, 1.0),
            lightness: world.rng.number(-1.0, 1.0),
        },
        4 => Request::SetCurve {
            segment_id,
            material_id,
            channel: world.rng.one(&["rgb", "red", "green", "x"]).to_owned(),
            points: (0..world.rng.below(5))
                .map(|_| [world.rng.number(0.0, 1.0), world.rng.number(0.0, 1.0)])
                .collect(),
        },
        5 => Request::SetWheel {
            segment_id,
            material_id,
            wheel: world.rng.one(&["lift", "gamma", "gain", "x"]).to_owned(),
            x: world.rng.number(-1.0, 1.0),
            y: world.rng.number(-1.0, 1.0),
            luma: world.rng.number(-1.0, 1.0),
        },
        6 => {
            let to = world.several(3);
            let ids = to.len() * 4;
            Request::ApplyGrade {
                from: segment_id,
                to,
                material_ids: (0..ids).map(|_| world.new_material()).collect(),
            }
        }
        7 => {
            let parts: Vec<GradePart> = cutlass_session::grade_parts(world.draft, &segment_id);
            let to = world.several(3);
            let ids = to.len() * parts.len();
            Request::SetGrade {
                to,
                parts,
                material_ids: (0..ids).map(|_| world.new_material()).collect(),
            }
        }
        8 => Request::SetLut {
            segment_id,
            material_id,
            name: "Warm".to_owned(),
            cube: world.rng.flip().then(|| {
                "LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n".to_owned()
            }),
            strength: world.rng.number(0.0, 1.0),
        },
        9 => Request::SetChroma {
            segment_id,
            material_id,
            color: world.color(),
            strength: world.rng.number(0.0, 1.0),
            shadow: world.rng.number(0.0, 1.0),
            feather: world.rng.number(0.0, 1.0),
            clean_up: world.rng.number(0.0, 1.0),
        },
        10 | 11 => Request::SetAdjust {
            segment_id,
            material_id,
            key: world
                .rng
                .one(&["brightness", "contrast", "fade", "particle", "x"])
                .to_owned(),
            value: world.rng.number(-1.0, 1.0),
        },
        12 => Request::SetSkin {
            segment_id,
            material_id,
            key: world.rng.one(&["skin_smooth", "skin_even", "x"]).to_owned(),
            value: world.rng.number(0.0, 1.0),
        },
        13 => Request::SetEffectStrength {
            segment_id,
            material_id,
            value: world.rng.number(0.0, 1.0),
        },
        14 => Request::SetEffectControl {
            segment_id,
            material_id,
            control: world.rng.one(&["speed", "soft", "size", "x"]).to_owned(),
            value: world.rng.number(0.0, 1.0),
        },
        _ => Request::SetRelight {
            segment_id,
            preset: world
                .rng
                .pick(&cutlass_effects::RELIGHT_PRESETS)
                .unwrap()
                .id
                .to_owned(),
            strength: world.rng.number(0.0, 1.0),
            color: world.color(),
            angle: world.rng.number(-180.0, 180.0),
        },
    }]
}

fn new_mask(world: &mut World<'_>) -> Mask {
    let mut mask = Mask::new(world.rng.one(&MaskShape::ALL));
    #[allow(clippy::cast_possible_truncation)]
    if world.rng.flip() {
        mask.x = world.rng.number(-1.0, 1.0) as f32;
        mask.feather = world.rng.number(0.0, 1.0) as f32;
        mask.mode = world.rng.one(&MaskMode::ALL);
    }
    mask
}

fn mask(world: &mut World<'_>) -> Request {
    let segment_id = world.clip_of(&DRAWN).id;
    let material_id = world.new_material();
    let color = world.rng.chance(30);
    match world.rng.below(12) {
        0..=2 => Request::AddMask {
            segment_id,
            material_id,
            mask: new_mask(world),
            art: None,
            color,
        },
        3 => Request::SetMask {
            segment_id,
            material_id,
            mask: world.rng.flip().then(|| new_mask(world)),
            art: None,
        },
        4 => Request::EditMask {
            segment_id,
            index: world.rng.below(3),
            material_id,
            mask: new_mask(world),
            art: None,
            color,
        },
        5 => Request::RemoveMask {
            segment_id,
            index: world.rng.below(3),
            color,
        },
        6 => Request::MoveMask {
            segment_id,
            from: world.rng.below(3),
            to: world.rng.below(3),
            color,
        },
        7 => Request::SetColorMask {
            segment_id,
            material_id,
            mask: world.rng.flip().then(|| new_mask(world)),
        },
        8 => Request::SetMatting {
            segment_id,
            material_id,
            matting: world.rng.flip().then(Matting::auto),
        },
        9 => Request::SetSelection {
            segment_id,
            material_id,
            selection: world
                .rng
                .flip()
                .then(|| {
                    let frame = world.rng.time(0, 3_000_000);
                    Selection::from_alpha(2, 2, &[0, 1, 1, 0], frame)
                })
                .flatten(),
        },
        10 => Request::SetRemoval {
            segment_id,
            material_id,
            removal: world.rng.flip().then(Removal::default),
        },
        _ => Request::SetTextCurveFit {
            segment_id,
            fit: world.rng.flip(),
            radius: world.rng.number(0.0, 2.0),
        },
    }
}

/// A square that drifts and turns over the span of `clip`.
fn path(world: &mut World<'_>, clip: &Clip) -> TrackPath {
    let count = i64::try_from(world.rng.below(5) + 1).unwrap();
    let from = clip.span.start.0;
    let step = (clip.span.duration.0 / count).max(1);
    let samples = (0..count)
        .map(|at| {
            let x = at as f64 * 0.05;
            TrackSample {
                time: cutlass_model::Micros(from + at * step),
                corners: [
                    (x - 0.2, 0.2),
                    (x + 0.2, 0.2 + x),
                    (x + 0.2, -0.2),
                    (x - 0.2, -0.2),
                ],
            }
        })
        .collect();
    TrackPath {
        mode: TrackMode::Object,
        samples,
    }
}

/// Up to two clips to follow `clip`, mostly ones on screen with it.
fn beside(world: &mut World<'_>, clip: &Clip) -> Vec<SegmentId> {
    let with: Vec<SegmentId> = world
        .clips
        .iter()
        .filter(|other| {
            other.id != clip.id
                && DRAWN.contains(&other.kind)
                && other.span.start < clip.span.end()
                && clip.span.start < other.span.end()
        })
        .map(|other| other.id.clone())
        .collect();
    if with.is_empty() || world.rng.chance(10) {
        return world.several(2);
    }
    let mut picked: Vec<SegmentId> = Vec::new();
    for _ in 0..=world.rng.below(2) {
        if let Some(id) = world.rng.pick(&with)
            && !picked.contains(id)
        {
            picked.push(id.clone());
        }
    }
    picked
}

fn follow(world: &mut World<'_>) -> Request {
    let clip = world.clip_of(&VIDEO);
    let path = path(world, &clip);
    match world.rng.below(6) {
        0..=2 => Request::Track {
            target: clip.id.clone(),
            followers: beside(world, &clip),
            tracking_id: world.new_material(),
            anchor: clip.span.start,
            masks: world
                .rng
                .chance(20)
                .then(|| TrackedMask {
                    segment_id: world.clip_of(&VIDEO).id,
                    path: path.clone(),
                    index: 0,
                    color: world.rng.flip(),
                })
                .into_iter()
                .collect(),
            path,
            with: FollowWith::default(),
        },
        3 => Request::LockObject {
            segment_id: clip.id.clone(),
            lock_id: world.new_material(),
            anchor: clip.span.start,
            path,
            picture: (1920.0, world.rng.number(1.0, 1080.0)),
            with: LockWith {
                fit: world.rng.flip(),
                keep_size: world.rng.flip(),
                blur: world.rng.flip(),
            },
            canvas_id: world.new_material(),
        },
        4 => Request::Unlock {
            segment_id: clip.id,
        },
        _ => Request::Untrack {
            segment_id: world.clip_of(&DRAWN).id,
        },
    }
}

fn camera(world: &mut World<'_>) -> Request {
    let camera = world.clip_of(&[TrackType::Camera]).id;
    let segment_id = world.clip_of(&DRAWN).id;
    match world.rng.below(10) {
        0 | 1 => Request::SetSpace {
            segment_id,
            on: world.rng.chance(70),
            z: world.rng.number(-2.0, 2.0),
            rotation_x: world.rng.number(-90.0, 90.0),
            rotation_y: world.rng.number(-90.0, 90.0),
        },
        2 => Request::SetCameraPreset {
            segment_id: camera,
            preset: world
                .rng
                .flip()
                .then(|| world.rng.pick(CAMERA_PRESETS).unwrap().id.to_owned()),
        },
        3 => Request::SetCameraLens {
            segment_id: camera,
            lens: world.rng.number(10.0, 200.0),
        },
        4 => Request::SetCameraFocus {
            segment_id: camera,
            depth: world.rng.number(-2.0, 2.0),
            blur: world.rng.number(0.0, 1.0),
        },
        5 => Request::SetCameraBlades {
            segment_id: camera,
            blades: world.rng.one(&[0, 1, 5, 9, 255]),
        },
        6 => Request::SetPivotDepth {
            segment_id,
            depth: world.rng.number(-1.0, 1.0),
        },
        7 => Request::SetThickness {
            segment_id,
            thickness: world.rng.number(0.0, 1.0),
            edge: world.color(),
        },
        8 => Request::SetBend {
            segment_id,
            bend: world.rng.number(-180.0, 180.0),
            wave: world.rng.number(0.0, 1.0),
            wave_length: world.rng.number(0.0, 1.0),
            wave_phase: world.rng.number(0.0, 360.0),
        },
        _ => Request::SetOwnCamera {
            segment_id,
            lens: world.rng.number(10.0, 200.0),
        },
    }
}

fn canvas(world: &mut World<'_>) -> Request {
    let segment_id = world.clip_of(&VIDEO).id;
    let canvas_id = world.new_material();
    match world.rng.below(12) {
        0 => Request::SetCanvasBackground {
            color: world.color(),
        },
        1 => {
            let shape = world.rng.one(&CANVAS_SHAPES);
            Request::SetCanvasSize {
                width: if world.rng.chance(10) { 0 } else { shape.width },
                height: shape.height,
                ratio: shape.ratio.to_owned(),
            }
        }
        2 => Request::SetLetterbox {
            segment_id,
            color: world.color(),
            canvas_id,
        },
        3 => Request::SetLetterboxBlur {
            segment_id,
            blur: world.rng.flip().then(|| world.rng.number(0.0, 1.0)),
            canvas_id,
        },
        4 => Request::SetLetterboxPattern {
            segment_id,
            pattern: world.rng.flip().then(CanvasPattern::default),
            canvas_id,
        },
        5 => Request::SetFrameRate {
            fps: world
                .rng
                .one(&[24.0, 25.0, 30.0, 50.0, 60.0, 0.0, 31.7, f64::NAN]),
            drop_frame: world.rng.flip(),
        },
        6 => Request::SetDropFrame {
            on: world.rng.flip(),
        },
        7 => Request::SetColorSpace {
            space: world.rng.one(&[0, 1, 2, -1, i32::MAX]),
        },
        8 => Request::SetMastering {
            ceiling: world
                .rng
                .one(&[None, Some(-1.0), Some(f32::NAN), Some(9.0)]),
            loudness: world.rng.one(&[None, Some(-14.0), Some(f32::INFINITY)]),
        },
        9 => Request::SetProjectName {
            name: world.rng.one(&["Film", "", "a/b"]).to_owned(),
        },
        10 => Request::SetCover {
            cover: world.rng.flip().then(|| Cover::Frame {
                time: world.moment(),
            }),
        },
        _ => Request::SetTextBubble {
            segment_id: world.clip_of(&TEXT).id,
            bubble: world.rng.one(&["speech", "", "x"]).to_owned(),
        },
    }
}
