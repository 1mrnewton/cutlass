//! Random edits of the settings that few clips have: a title's face, a
//! caption's template, a corrected colour, a mask's points.

use cutlass_model::{FreezeInfo, TextInk, TrackType};
use cutlass_session::Request;

use crate::world::World;

const TEXT: [TrackType; 1] = [TrackType::Text];
const PLAYS: [TrackType; 1] = [TrackType::Video];
const EFFECTS: [TrackType; 1] = [TrackType::Effect];

fn one(world: &mut World<'_>, of: &[&str]) -> String {
    world.rng.pick(of).copied().unwrap_or_default().to_owned()
}

/// One edit of a setting few clips have.
pub fn edit(world: &mut World<'_>) -> Request {
    let which = world.rng.below(18);
    let kinds: &[TrackType] = match which {
        0..=9 => &TEXT,
        10 => &EFFECTS,
        _ => &PLAYS,
    };
    let clip = world.clip_of(kinds);
    let segment_id = clip.id.clone();
    match which {
        0 => Request::FitText {
            segment_id,
            left: world.rng.number(-500.0, 1500.0),
            top: world.rng.number(-500.0, 1500.0),
            width: world.rng.number(0.0, 2000.0),
            height: world.rng.number(0.0, 2000.0),
            stretch: world.rng.flip(),
            measured: world.rng.chance(90).then(|| {
                Box::new(TextInk {
                    size: [220.0, 120.0],
                    ink: [-100.0, -30.0, 100.0, 20.0],
                    baselines: vec![20.0],
                })
            }),
        },
        1 => Request::SetLineWidth {
            segment_id,
            width: world.rng.number(0.0, 1.0),
            face: one(world, &["", "Inter-Regular"]),
        },
        2 => Request::SetTextFont {
            segment_id,
            face: one(world, &["", "Inter-Regular", "Nobody-Has-This", "../up"]),
        },
        3 => Request::SetTextFontAxes {
            segment_id,
            axes: one(world, &["", "wght=650,wdth=80", "wght", "wght=NaN"]),
        },
        4 => Request::SetTextFontFeatures {
            segment_id,
            features: one(world, &["", "tnum=1,liga=0", "liga=2", "=="]),
        },
        5 => Request::SetTextShadowOpacity {
            segment_id,
            opacity: world.rng.number(0.0, 1.0),
        },
        6 => Request::SetTextBackgroundBox {
            segment_id,
            lines: world.rng.flip(),
            width: world.rng.number(0.0, 1.0),
            height: world.rng.number(0.0, 1.0),
            offset_x: world.rng.number(-1.0, 1.0),
            offset_y: world.rng.number(-1.0, 1.0),
        },
        7 => Request::SetCaptionTemplate {
            segment_id,
            resource_id: one(world, &["", "pop", "nothing"]),
            name: one(world, &["", "Pop"]),
        },
        8 => Request::SetCaptionAccent {
            segment_id,
            color: one(world, &["", "#ff8800", "red"]),
        },
        9 => Request::SetHideBack {
            segment_id,
            hide: world.rng.flip(),
        },
        10 => Request::SetEffectFit {
            segment_id,
            material_id: world.new_material(),
            fit: world.rng.flip(),
        },
        11 => Request::SetDeflicker {
            segment_id,
            level: i64::try_from(world.rng.below(5)).unwrap() - 1,
        },
        12 => Request::SetFreeze {
            segment_id,
            freeze: world.rng.flip().then(|| FreezeInfo {
                timestamp: world.rng.time(0, 3_000_000),
                ..FreezeInfo::default()
            }),
        },
        13 => Request::SetShapeFrost {
            segment_id: world.clip_of(&[TrackType::Sticker]).id,
            frost: world.rng.number(0.0, 1.0),
        },
        14 => Request::SetLutSkin {
            segment_id,
            material_id: world.new_material(),
            protect: world.rng.flip(),
        },
        15 => Request::SetColorCorrection {
            segment_id,
            material_id: world.new_material(),
            measured: world
                .rng
                .chance(70)
                .then(|| [("temperature".to_owned(), world.rng.number(-1.0, 1.0))].into()),
            intensity: world.rng.number(0.0, 1.0),
        },
        16 => {
            let count = world.rng.below(6);
            Request::KeyMaskPoints {
                segment_id,
                index: world.rng.below(2),
                offset: world.rng.time(0, clip.span.duration.0.max(1)),
                points: (0..count)
                    .map(|_| [world.rng.number(-1.0, 1.0), world.rng.number(-1.0, 1.0)])
                    .collect(),
            }
        }
        _ => crate::cuts::mark(world),
    }
}
