//! Random edits of the timeline: where clips are, how long, and in what.

use cutlass_editor::{
    ClipMove, FreezeImage, MediaPlace, MovePlan, NewLane, close_gap, copy_clips, freeze_requests,
    link_requests, media_requests, move_requests, paste_requests, ripple_delete,
    template_clip_requests, template_inside_requests, transition_everywhere, transition_offers,
    transition_on_cut,
};
use cutlass_model::{
    AnimType, CommonKeyframe, CommonKeyframeGroup, Draft, FreezeInfo, GRAPH_PRESETS, MaterialAudio,
    MaterialTransition, MaterialVideo, MatteMode, Micros, POSE_KEYS, Segment, SegmentId, SlotFit,
    SlotTakes, SpeedPoint, TemplateMark, TemplateRules, TimeRange, TrackId, TrackType, VOLUME_KEY,
    WordColumns,
};
use cutlass_session::{
    Arrange, HeardBy, ImportedMedium, ReplaceScope, Request, SubtitleCue, TranslatedLine, TrimEdge,
    new_lane_index,
};

use crate::world::{Clip, World};

const PICTURES: [TrackType; 3] = [TrackType::Video, TrackType::Sticker, TrackType::Text];
const PLAYS: [TrackType; 2] = [TrackType::Video, TrackType::Audio];

/// One edit of the timeline: a request, or the list a gesture makes.
pub fn edit(world: &mut World<'_>) -> Vec<Request> {
    // An empty timeline has nothing to cut, so it is filled first.
    let few = world.clips.len() < 4;
    let many = world.clips.len() > 40;
    match world.rng.below(100) {
        _ if few && world.rng.chance(60) => add(world),
        _ if many && world.rng.chance(50) => take(world),
        0..=11 => add(world),
        12..=17 => take(world),
        18..=29 => vec![split(world)],
        30..=41 => vec![trim(world)],
        42..=52 => shift(world),
        53..=59 => vec![speed(world)],
        60..=65 => tie(world),
        66..=71 => nest(world),
        72..=76 => transition(world),
        77..=84 => lanes(world),
        85..=89 => marks(world),
        90..=94 => captions(world),
        _ => media(world),
    }
}

fn add(world: &mut World<'_>) -> Vec<Request> {
    let start = world.moment();
    match world.rng.below(8) {
        0..=2 => {
            let material = world.library();
            let sound = world
                .draft
                .materials
                .audios
                .iter()
                .any(|audio| audio.id == material);
            let kind = if sound {
                TrackType::Audio
            } else {
                TrackType::Video
            };
            let duration = world
                .draft
                .materials
                .videos
                .iter()
                .map(|video| (&video.id, video.duration))
                .chain(
                    world
                        .draft
                        .materials
                        .audios
                        .iter()
                        .map(|audio| (&audio.id, audio.duration)),
                )
                .find(|(id, _)| **id == material)
                .map_or(Micros(1_000_000), |(_, duration)| duration);
            let new_lane = world.rng.chance(30).then_some(kind.clone());
            let place = MediaPlace {
                track_id: if new_lane.is_some() {
                    TrackId::new(world.fresh("lane"))
                } else {
                    world.lane(&kind)
                },
                segment_id: world.new_clip(),
                material_id: material.as_str().to_owned(),
                start,
                duration,
                new_lane,
            };
            let linkage = world.rng.flip();
            media_requests(world.draft, &place, linkage)
        }
        3 => vec![place(world, start)],
        4 => vec![Request::AddText {
            track_id: world.lane(&TrackType::Text),
            segment_id: world.new_clip(),
            material_id: world.new_material(),
            start,
            duration: world.length(),
            content: world
                .rng
                .one(&["Hello", "", "two\nlines", "👩‍👩‍👧 é"])
                .to_owned(),
            face: "Inter-Regular".to_owned(),
        }],
        5 => vec![Request::AddColor {
            track_id: world.lane(&TrackType::Video),
            segment_id: world.new_clip(),
            material_id: world.new_material(),
            start,
            duration: world.length(),
            color: world.color(),
        }],
        6 => crate::looks::add(world, start),
        _ => {
            let segments = [world.clip().id, world.clip().id];
            let copies = copy_clips(world.draft, &segments);
            // Cut as often as copied: gone before the paste.
            let mut cut = cutlass_session::Session::open(world.draft.clone());
            let mut taken = Vec::new();
            if world.rng.flip() {
                for segment_id in segments {
                    let remove = Request::Remove { segment_id };
                    if cut
                        .apply(cut.revision(), std::slice::from_ref(&remove))
                        .is_ok()
                    {
                        taken.push(remove);
                    }
                }
            }
            let made = &mut *world.made;
            let mut fresh = |prefix: &str| {
                *made += 1;
                format!("{prefix}-{made}")
            };
            copies
                .and_then(|copies| paste_requests(cut.draft(), &copies, start, &mut fresh))
                .map_or_else(
                    |_| Vec::new(),
                    |(requests, _)| {
                        taken.extend(requests);
                        taken
                    },
                )
        }
    }
}

/// A bare clip as a tool may send it: any material, any stretch of it.
fn place(world: &mut World<'_>, start: Micros) -> Request {
    let material = world.library();
    let length = world.length();
    let mut segment = Segment::new(
        world.new_clip(),
        material,
        TimeRange::new(start.0, length.0),
    );
    if world.rng.chance(80) {
        let from = world.rng.time(0, 3_000_000);
        // The length it plays at its speed. Another is stored as sent, and
        // `Session::short_source` is what a host asks about it.
        segment.source_range = Some(TimeRange::new(from.0, length.0));
    } else if world.rng.chance(10) {
        segment.speed = world.rng.number(0.1, 4.0);
    }
    if world.rng.chance(10) {
        segment.volume = world.rng.number(0.0, 2.0);
    }
    if world.rng.chance(5) {
        segment.clip.scale.x = world.rng.number(0.1, 2.0);
    }
    let track_id = if world.rng.flip() {
        world.any_lane()
    } else {
        world.lane(&TrackType::Video)
    };
    Request::Place {
        track_id,
        segment: Box::new(segment),
    }
}

fn take(world: &mut World<'_>) -> Vec<Request> {
    match world.rng.below(5) {
        0 | 1 => vec![Request::Remove {
            segment_id: world.clip().id,
        }],
        2 => {
            let linkage = cutlass_model::LinkageSettings::default();
            ripple_delete(world.draft, linkage, &world.several(4))
        }
        3 => {
            let lane = world.any_lane();
            let at = world.moment();
            let linkage = cutlass_model::LinkageSettings::default();
            close_gap(world.draft, linkage, &lane, at)
        }
        _ => world
            .several(4)
            .into_iter()
            .map(|segment_id| Request::Remove { segment_id })
            .collect(),
    }
}

fn split(world: &mut World<'_>) -> Request {
    let clip = world.clip();
    Request::Split {
        at: world.inside(&clip),
        segment_id: clip.id,
        right_id: world.new_clip(),
    }
}

fn trim(world: &mut World<'_>) -> Request {
    let clip = world.clip();
    if world.rng.chance(15) {
        return Request::Slip {
            segment_id: clip.id,
            source_start: world.rng.time(0, 5_000_000),
        };
    }
    let edge = if world.rng.flip() {
        TrimEdge::Start
    } else {
        TrimEdge::End
    };
    let time = if world.rng.flip() {
        world.inside(&clip)
    } else {
        let from = clip.span.start.0.saturating_sub(2_000_000);
        world
            .rng
            .time(from, clip.span.end().0.saturating_add(2_000_000))
    };
    Request::Trim {
        segment_id: clip.id,
        edge,
        time,
    }
}

fn shift(world: &mut World<'_>) -> Vec<Request> {
    let clip = world.clip();
    let start = world.moment();
    match world.rng.below(6) {
        0 | 1 => vec![Request::Move {
            segment_id: clip.id,
            track_id: clip.track,
            start,
        }],
        2 => vec![Request::Move {
            segment_id: clip.id,
            track_id: world.any_lane(),
            start,
        }],
        3 => {
            let moves = MovePlan::NewLane {
                lane: NewLane {
                    index: new_lane_index(&world.draft.tracks, &clip.kind),
                    kind: clip.kind.clone(),
                },
                start,
                duration: clip.span.duration,
                snap_line: None,
            }
            .into_moves(&clip.id, TrackId::new(world.fresh("lane")));
            move_requests(world.draft, &moves)
        }
        4 => {
            // Several clips dragged together by one amount.
            let by = world.rng.between(-2_000_000, 2_000_000);
            let ids = world.several(4);
            let moves: Vec<ClipMove> = world
                .clips
                .iter()
                .filter(|clip| ids.contains(&clip.id))
                .map(|clip| ClipMove {
                    segment_id: clip.id.clone(),
                    track_id: clip.track.clone(),
                    start: Micros(clip.span.start.0 + by),
                    duration: clip.span.duration,
                    snap_line: None,
                    new_lane: None,
                })
                .collect();
            move_requests(world.draft, &moves)
        }
        _ => vec![Request::Arrange {
            segment_id: clip.id,
            step: world.rng.one(&[
                Arrange::Forward,
                Arrange::Backward,
                Arrange::Front,
                Arrange::Back,
                Arrange::To(1),
                Arrange::To(u32::MAX),
            ]),
        }],
    }
}

fn speed(world: &mut World<'_>) -> Request {
    let segment_id = world.clip_of(&PLAYS).id;
    match world.rng.below(8) {
        0..=3 => Request::SetConstantSpeed {
            segment_id,
            speed: world.rng.number(0.1, 8.0),
        },
        4 | 5 => {
            let count = world.rng.below(5) + 1;
            let points = (0..count)
                .map(|at| {
                    let x = at as f64 / (count - 1).max(1) as f64;
                    let x = if world.rng.chance(4) {
                        world.rng.number(0.0, 1.0)
                    } else {
                        x
                    };
                    SpeedPoint::new(x, world.rng.number(0.1, 8.0))
                })
                .collect();
            Request::SetCurveSpeed {
                segment_id,
                speed_id: world.new_material(),
                points,
                ease: world.rng.flip(),
            }
        }
        6 => Request::SetReverse {
            segment_id,
            reverse: world.rng.flip(),
            path: world.rng.one(&["", "/nowhere/back.mp4"]).to_owned(),
        },
        _ => Request::SetChangePitch {
            segment_id,
            on: world.rng.flip(),
        },
    }
}

fn tie(world: &mut World<'_>) -> Vec<Request> {
    match world.rng.below(7) {
        0 | 1 => vec![Request::Link {
            owner: world.clip().id,
            dependent: world.clip().id,
        }],
        2 => link_requests(world.draft, &world.clip().id).unwrap_or_default(),
        3 => vec![Request::Unlink {
            segment_id: world.clip().id,
        }],
        4 | 5 => vec![Request::SetGroup {
            segment_ids: world.several(4),
            group_id: world.rng.one(&["group-a", "group-b", ""]).to_owned(),
        }],
        _ => {
            let source_id = if world.rng.chance(20) {
                None
            } else {
                Some(world.clip_of(&PICTURES).id)
            };
            vec![Request::SetMatte {
                segment_id: world.clip_of(&PICTURES).id,
                source_id,
                mode: world.rng.one(&[MatteMode::Alpha, MatteMode::Luma]),
                invert: world.rng.flip(),
            }]
        }
    }
}

/// What is inside one of the compounds of the draft.
fn compound(world: &mut World<'_>) -> Option<(Clip, Draft)> {
    let nests: Vec<(Clip, Draft)> = world
        .clips
        .iter()
        .filter_map(|clip| {
            let nest = world
                .draft
                .materials
                .drafts
                .iter()
                .find(|nest| nest.id == clip.material)?;
            Some((clip.clone(), nest.draft.as_deref()?.clone()))
        })
        .collect();
    world.rng.pick(&nests).cloned()
}

fn nest(world: &mut World<'_>) -> Vec<Request> {
    match world.rng.below(8) {
        0..=2 => vec![Request::CreateCompound {
            segment_ids: world.several(5),
            segment_id: world.new_clip(),
            material_id: world.new_material(),
        }],
        3 | 4 => {
            let segment_id = match compound(world) {
                Some((clip, _)) => clip.id,
                None => world.clip().id,
            };
            vec![Request::Ungroup { segment_id }]
        }
        5 => {
            // An edit made inside, as the app puts it back.
            let Some((clip, inside)) = compound(world) else {
                return Vec::new();
            };
            let mut session = cutlass_session::Session::open(inside);
            let changes = {
                let inside = session.draft().clone();
                edit(&mut World::new(world.rng, &inside, world.made))
            };
            if session.apply(0, &changes).is_err() {
                return Vec::new();
            }
            vec![Request::SetInside {
                material_id: clip.material,
                inside: Box::new(session.draft().clone()),
            }]
        }
        6 => {
            let mut inside = world.draft.clone();
            inside.materials.drafts.clear();
            for track in &mut inside.tracks {
                let materials = &inside.materials;
                track
                    .segments
                    .retain(|clip| materials.get(clip.material_id.as_str()).is_some());
            }
            inside.relationships.clear();
            for clip in inside
                .tracks
                .iter_mut()
                .flat_map(|track| &mut track.segments)
            {
                clip.matte = None;
            }
            let place = MediaPlace {
                track_id: world.lane(&TrackType::Video),
                segment_id: world.new_clip(),
                material_id: world.fresh("mat"),
                start: world.moment(),
                duration: Micros(1),
                new_lane: None,
            };
            let linkage = world.rng.flip();
            template_clip_requests(
                world.draft,
                "Template",
                inside,
                TemplateRules::default(),
                &place,
                linkage,
            )
        }
        _ => {
            let Some((clip, inside)) = compound(world) else {
                return Vec::new();
            };
            let changes = {
                let mut inner = World::new(world.rng, &inside, world.made);
                match inner.rng.below(3) {
                    0 => vec![mark(&mut inner)],
                    _ => crate::looks::edit(&mut inner),
                }
            };
            template_inside_requests(world.draft, &clip.id, &changes).unwrap_or_default()
        }
    }
}

pub fn mark(world: &mut World<'_>) -> Request {
    let clip = world.clip();
    let mark = match world.rng.below(4) {
        0 => None,
        1 => Some(TemplateMark::Text),
        2 => Some(TemplateMark::Music),
        _ => Some(TemplateMark::Slot {
            takes: world
                .rng
                .one(&[SlotTakes::Either, SlotTakes::Video, SlotTakes::Photo]),
            filled: world.rng.flip(),
            group: world.rng.one(&[0, 1, 2]),
            fit: world.rng.one(&[SlotFit::Fill, SlotFit::Fit]),
            muted: world.rng.flip(),
            cover: None,
            shape: world.rng.one(&[None, Some([1080, 1920])]),
        }),
    };
    Request::SetTemplateMark {
        segment_id: clip.id,
        mark,
    }
}

fn transition(world: &mut World<'_>) -> Vec<Request> {
    let clip = world.clip_of(&[TrackType::Video]);
    match world.rng.below(6) {
        0..=2 => {
            let offer = world.rng.one(&transition_offers());
            let id = world.new_material();
            transition_on_cut(world.draft, offer, &clip.id, id)
                .map_or_else(|_| Vec::new(), |request| vec![request])
        }
        3 => {
            let made = &mut *world.made;
            transition_everywhere(world.draft, &clip.id, &mut |prefix| {
                *made += 1;
                format!("{prefix}-{made}")
            })
        }
        4 => vec![Request::SetTransition {
            segment_id: clip.id,
            transition: Box::new(MaterialTransition {
                id: world.new_material(),
                kind: "transition".to_owned(),
                name: "Any".to_owned(),
                effect_id: "nothing".to_owned(),
                duration: world.rng.time(0, 3_000_000),
                is_overlap: world.rng.flip(),
                ..MaterialTransition::default()
            }),
        }],
        _ => vec![Request::RemoveTransition {
            segment_id: clip.id,
        }],
    }
}

fn lanes(world: &mut World<'_>) -> Vec<Request> {
    let kind = world
        .rng
        .pick(&[
            TrackType::Video,
            TrackType::Audio,
            TrackType::Text,
            TrackType::Sticker,
            TrackType::Effect,
            TrackType::Filter,
            TrackType::Adjust,
            TrackType::Camera,
            TrackType::None,
        ])
        .unwrap()
        .clone();
    let track_id = world.any_lane();
    vec![match world.rng.below(8) {
        0 => Request::InsertTrack {
            track_id: TrackId::new(world.fresh("lane")),
            kind,
        },
        1 => Request::InsertTrackAt {
            track_id: TrackId::new(world.fresh("lane")),
            index: if world.rng.chance(5) {
                usize::MAX
            } else {
                world.rng.below(world.draft.tracks.len() + 2)
            },
            kind,
        },
        2 => Request::RemoveTrack { track_id },
        3 => Request::RenameTrack {
            track_id,
            name: "Lane".to_owned(),
        },
        // Mostly off, or a run soon has nothing it may change.
        4 | 5 => Request::SetTrackAttribute {
            track_id,
            bit: world.rng.one(&[1, 2, 4, 4, 8, 0, -1, i32::MAX]),
            on: world.rng.chance(35),
        },
        6 => Request::SetMagnet {
            on: world.rng.flip(),
        },
        _ => Request::SetFreeLayer {
            on: world.rng.flip(),
        },
    }]
}

fn marks(world: &mut World<'_>) -> Vec<Request> {
    let clip = world.clip_of(&PLAYS);
    let at = world.inside(&clip);
    let on = world.rng.chance(70).then(|| clip.id.clone());
    vec![match world.rng.below(5) {
        0 | 1 => Request::AddTimeMark {
            segment_id: on,
            at,
            color: world.color(),
            material_id: world.new_material(),
        },
        2 => Request::RemoveTimeMark {
            segment_id: on,
            start: at,
        },
        3 => Request::AddBeat {
            segment_id: clip.id,
            source: world.rng.time(0, 6_000_000),
            material_id: world.new_material(),
        },
        _ => Request::RemoveBeat {
            segment_id: clip.id,
            source: world.rng.time(0, 6_000_000),
        },
    }]
}

fn words(world: &mut World<'_>, length: i64) -> WordColumns {
    let count = world.rng.below(5);
    let mut columns = WordColumns::default();
    let mut at = 0;
    for index in 0..count {
        let end = at + length.max(1) / 5;
        columns.start_time.push(at);
        columns.end_time.push(end);
        columns.text.push(format!("word{index}"));
        at = end;
    }
    if world.rng.chance(4) {
        columns.start_time.push(world.rng.time(0, 9_000_000).0);
    }
    columns
}

fn cue(world: &mut World<'_>) -> SubtitleCue {
    let length = world.length();
    SubtitleCue {
        segment_id: world.new_clip(),
        material_id: world.new_material(),
        target: TimeRange::new(world.moment().0, length.0),
        words: words(world, length.0 / 1_000),
    }
}

fn captions(world: &mut World<'_>) -> Vec<Request> {
    let clip = world.clip_of(&PLAYS);
    let like = world.clip_of(&[TrackType::Text]).id;
    let face = "Inter-Regular".to_owned();
    vec![match world.rng.below(7) {
        0 | 1 => {
            let span = world.rng.flip().then(|| {
                let from = world.inside(&clip);
                Box::new(TimeRange::new(from.0, world.length().0))
            });
            Request::AddCaption {
                track_id: world.lane(&TrackType::Text),
                segment_id: world.new_clip(),
                material_id: world.new_material(),
                words: words(world, clip.span.duration.0 / 1_000),
                source_id: clip.id,
                span,
                face,
                heard: world.rng.flip().then(|| {
                    Box::new(HeardBy {
                        model: "small".to_owned(),
                        language: "en".to_owned(),
                    })
                }),
            }
        }
        2 => {
            let count = world.rng.below(4);
            Request::AddSubtitles {
                track_id: world.lane(&TrackType::Text),
                cues: (0..count).map(|_| cue(world)).collect(),
                face,
            }
        }
        3 => Request::InsertCaption {
            like,
            cue: cue(world),
        },
        4 => Request::TranslateCaptions {
            track_id: if world.rng.chance(5) {
                world.lane(&TrackType::Text)
            } else {
                TrackId::new(world.fresh("lane"))
            },
            name: "French".to_owned(),
            language: "fr".to_owned(),
            lines: (0..world.rng.below(4))
                .map(|_| TranslatedLine {
                    like: world.clip_of(&[TrackType::Text]).id,
                    segment_id: world.new_clip(),
                    material_id: world.new_material(),
                    text: "Bonjour".to_owned(),
                })
                .collect(),
        },
        5 => {
            let count = world.rng.below(3) + 1;
            Request::RecaptionClip {
                source_id: clip.id,
                like,
                lines: (0..count).map(|_| cue(world)).collect(),
                face,
                heard: None,
            }
        }
        _ => Request::SetWords {
            material_id: world.clip_of(&[TrackType::Text]).material,
            words: words(world, 3_000),
        },
    }]
}

fn media(world: &mut World<'_>) -> Vec<Request> {
    let clip = world.clip_of(&[TrackType::Video]);
    vec![match world.rng.below(9) {
        0 => {
            let id = world.new_material();
            Request::Import {
                medium: if world.rng.flip() {
                    let mut video = MaterialVideo::new(id);
                    video.kind = "video".to_owned();
                    video.path = "/nowhere/new.mp4".to_owned();
                    video.width = 640;
                    video.height = 360;
                    video.has_audio = true;
                    video.duration = world.rng.time(1, 20_000_000);
                    ImportedMedium::Video(Box::new(video))
                } else {
                    ImportedMedium::Audio(Box::new(MaterialAudio {
                        id,
                        path: "/nowhere/new.wav".to_owned(),
                        duration: world.rng.time(1, 20_000_000),
                        ..MaterialAudio::default()
                    }))
                },
            }
        }
        1 => Request::ReplaceMedia {
            segment_id: clip.id,
            material_id: world.library(),
            keep: cutlass_session::ReplaceKeep::default(),
        },
        2 => Request::ReplaceMediaEverywhere {
            segment_id: clip.id,
            material_id: world.library(),
            scope: world.rng.one(&[ReplaceScope::Group, ReplaceScope::Project]),
        },
        3 => Request::LinkMedia {
            material_id: world.library(),
            path: "/nowhere/found.mp4".to_owned(),
            width: world.rng.one(&[0, -1, 640, i32::MAX]),
            height: 480,
            duration: world.rng.time(0, 20_000_000),
        },
        4 | 5 => Request::ExtractAudio {
            source_id: clip.id,
            track_id: world.lane(&TrackType::Audio),
            segment_id: world.new_clip(),
            material_id: world.new_material(),
        },
        6 => Request::RecoverAudio {
            segment_id: clip.id,
        },
        7 => {
            let at = world.inside(&clip);
            let length = world.length();
            let made = &mut *world.made;
            return freeze_requests(
                world.draft,
                &clip.id,
                at,
                FreezeInfo::default(),
                Some(FreezeImage {
                    path: "/nowhere/still.png".to_owned(),
                    width: 1920,
                    height: 1080,
                }),
                length,
                &mut |prefix| {
                    *made += 1;
                    format!("{prefix}-{made}")
                },
            )
            .unwrap_or_default();
        }
        _ => Request::Lift {
            start: world.inside(&clip),
            end: world.inside(&clip),
            segment_id: clip.id,
            lift_id: world.new_clip(),
            track_id: world.lane(&TrackType::Video),
            mask: None,
            art: None,
        },
    }]
}

fn key_names(world: &mut World<'_>) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for _ in 0..world.rng.below(4) {
        let name = if world.rng.chance(20) {
            VOLUME_KEY
        } else if world.rng.chance(3) {
            "KFTypeNothing"
        } else {
            world.rng.one(&POSE_KEYS)
        };
        if !names.iter().any(|other| other == name) {
            names.push(name.to_owned());
        }
    }
    names
}

/// One edit of a clip's keys, or of its animations.
pub fn keys(world: &mut World<'_>) -> Request {
    let clip = world.clip();
    let segment_id: SegmentId = clip.id.clone();
    let offset = world.offset(&clip);
    match world.rng.below(12) {
        0..=2 => Request::AddKeyframe {
            segment_id,
            offset,
            properties: key_names(world),
        },
        3 | 4 => Request::KeyValues {
            segment_id,
            offset,
            values: key_names(world)
                .into_iter()
                .map(|name| (name, world.rng.number(-1.0, 1.0)))
                .collect(),
        },
        5 => Request::UnkeyValues {
            segment_id,
            offset,
            properties: key_names(world),
        },
        6 => Request::RemoveKeyframe { segment_id, offset },
        7 => Request::SetKeyframeGraph {
            segment_id,
            offset,
            graph: world
                .rng
                .chance(80)
                .then(|| world.rng.pick(GRAPH_PRESETS).unwrap().name.to_owned()),
            properties: key_names(world),
        },
        8 | 9 => {
            let kind =
                world
                    .rng
                    .one(&[AnimType::In, AnimType::Out, AnimType::Loop, AnimType::Group]);
            let (title, spaced) = (world.rng.flip(), world.rng.flip());
            let choices = cutlass_editor::animation_choices(kind, title, spaced);
            let animation = world
                .rng
                .pick(&choices)
                .map(|preset| preset.resource_id.to_owned())
                .filter(|_| world.rng.chance(85));
            Request::SetAnimation {
                segment_id,
                kind,
                animation,
                duration: world.length(),
            }
        }
        10 => Request::KeyPose {
            segment_id,
            offset,
            x: world.rng.flip().then(|| world.rng.number(-1.0, 1.0)),
            y: world.rng.flip().then(|| world.rng.number(-1.0, 1.0)),
            scale: world.rng.flip().then(|| world.rng.number(0.1, 3.0)),
            rotation: world.rng.flip().then(|| world.rng.number(-180.0, 180.0)),
            key: world.rng.flip(),
        },
        _ => {
            let groups = key_names(world)
                .into_iter()
                .map(|name| {
                    let mut group = CommonKeyframeGroup {
                        property_type: name,
                        ..CommonKeyframeGroup::default()
                    };
                    for index in 0..world.rng.below(4) {
                        group.keyframe_list.push(CommonKeyframe {
                            id: format!("key-{index}"),
                            time_offset: world.offset(&clip),
                            values: vec![world.rng.number(-1.0, 1.0)],
                            ..CommonKeyframe::default()
                        });
                    }
                    group
                })
                .collect();
            Request::SetKeyframes {
                segment_id,
                keyframes: groups,
            }
        }
    }
}
