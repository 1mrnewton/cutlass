//! Put a project template on the timeline and fill its slots with the
//! person's own media.
//!
//! A template lands as one closed clip that plays the template's draft
//! inside. It is never opened: what a person may change is what the
//! author marked, and each change is made to the draft inside and stored
//! back on the clip as one undo step.
//!
//! A fill is one list of requests, so it lands as one undo step: each
//! picked file is imported, played in its slot in place of the sample,
//! and sized so it covers what the sample covered. The slot keeps its
//! place, length, speed, effects, animations and transitions. Editable
//! texts take new words and the music may be swapped too. Every shell
//! fills a template through here.

use std::fmt;

use cutlass_model::{
    Crop, Draft, MaterialAudio, MaterialId, MaterialRef, MaterialVideo, Medium, Micros, Segment,
    SegmentId, SlotFit, TemplateMark, TemplateRules, TemplateSlot, template_clip,
    template_group_mates, template_length, template_material, template_slots,
};
use cutlass_session::{ImportedMedium, Request, Session};

use crate::media_place::{MediaPlace, media_requests};

/// A template card's id starts with this, then the template's folder, so
/// a drop can tell a template from a file.
pub const TEMPLATE_CARD_PREFIX: &str = "template:";

/// The requests that put a template on the timeline as one closed clip,
/// as one undo step. `inside` is the template's draft with its files
/// already in the project; `place` says where the clip goes, and its
/// material id is the new template material's. The clip plays the whole
/// template, whatever length `place` gives. Empty when the template plays
/// nothing.
#[must_use]
pub fn template_clip_requests(
    draft: &Draft,
    name: &str,
    inside: Draft,
    rules: TemplateRules,
    place: &MediaPlace,
    linkage: bool,
) -> Vec<Request> {
    let material = template_material(
        MaterialId::new(place.material_id.as_str()),
        name,
        inside,
        rules,
    );
    let Some(length) = material.draft.as_deref().map(template_length) else {
        return Vec::new();
    };
    if length.0 <= 0 {
        return Vec::new();
    }
    let place = MediaPlace {
        duration: length,
        ..place.clone()
    };
    let mut requests = vec![Request::Import {
        medium: ImportedMedium::Template(Box::new(material)),
    }];
    requests.extend(media_requests(draft, &place, linkage));
    requests
}

/// The one request that makes `changes` to the draft inside the template
/// clip `segment_id` of `draft`. Nothing is built when the clip is not a
/// template or the inside refuses a change. Empty when `changes` is.
pub fn template_inside_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    changes: &[Request],
) -> Result<Vec<Request>, FillError> {
    let (material, inside) =
        template_clip(draft, segment_id).ok_or_else(|| FillError::NotMarked {
            segment_id: segment_id.clone(),
        })?;
    if changes.is_empty() {
        return Ok(Vec::new());
    }
    let mut session = Session::open(inside.clone());
    session
        .apply(session.revision(), changes)
        .map_err(|error| FillError::Refused {
            reason: error.to_string(),
        })?;
    Ok(vec![Request::SetInside {
        material_id: material.id.clone(),
        inside: Box::new(session.draft().clone()),
    }])
}

/// The one request that fills the template clip `segment_id` of `draft`
/// with `fill`: the picks go in the slots, texts and music marked inside
/// it. A picked material whose id the inside already uses is refused.
pub fn template_clip_fill_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    fill: &TemplateFill,
) -> Result<Vec<Request>, FillError> {
    let (_, inside) = template_clip(draft, segment_id).ok_or_else(|| FillError::NotMarked {
        segment_id: segment_id.clone(),
    })?;
    let changes = template_fill_requests(inside, fill)?;
    template_inside_requests(draft, segment_id, &changes)
}

/// What a person picked to fill a template.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TemplateFill {
    /// A photo or video for a slot, keyed by the slot's clip. The
    /// material is not on the draft yet: the fill imports it. Its id must
    /// be fresh.
    pub media: Vec<(SegmentId, MaterialVideo)>,
    /// Each pick fills only the slot it names, so slots of one group may
    /// play different media. Otherwise a pick fills its whole group. One
    /// material may then be named for several slots.
    pub apart: bool,
    /// New words for an editable text.
    pub texts: Vec<(SegmentId, String)>,
    /// A sound in place of the marked music. Its id must be fresh.
    pub music: Option<MaterialAudio>,
}

/// Why a pick does not fit its template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FillError {
    /// The clip is not a slot, an editable text, or the music of this draft.
    NotMarked { segment_id: SegmentId },
    /// The slot takes only a video and got a photo, or the other way round.
    Takes { segment_id: SegmentId },
    /// The video is shorter than the part of it the slot plays.
    TooShort {
        segment_id: SegmentId,
        needs: Micros,
        has: Micros,
    },
    /// The same slot or text was picked twice.
    Twice { segment_id: SegmentId },
    /// The draft inside the template refused the change.
    Refused { reason: String },
}

impl fmt::Display for FillError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotMarked { .. } => formatter.write_str("that clip is not part of the template"),
            Self::Takes { .. } => formatter.write_str("that slot takes another kind of media"),
            Self::TooShort { needs, has, .. } => write!(
                formatter,
                "that video is {:.1} s; the slot needs {:.1} s",
                seconds(*has),
                seconds(*needs)
            ),
            Self::Twice { .. } => formatter.write_str("that slot was picked twice"),
            Self::Refused { reason } => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for FillError {}

#[allow(clippy::cast_precision_loss)]
fn seconds(time: Micros) -> f64 {
    time.0 as f64 / 1_000_000.0
}

/// Whether `material` can go in the slot `segment_id` of `draft`, and in
/// every slot of its group. The fill screen greys out what this refuses.
pub fn fits_slot(
    draft: &Draft,
    segment_id: &SegmentId,
    material: &MaterialVideo,
) -> Result<(), FillError> {
    let slots = template_slots(draft);
    let slot = slots
        .iter()
        .find(|slot| &slot.segment_id == segment_id)
        .ok_or_else(|| FillError::NotMarked {
            segment_id: segment_id.clone(),
        })?;
    slots
        .iter()
        .filter(|other| {
            other.segment_id == slot.segment_id || (slot.group > 0 && other.group == slot.group)
        })
        .try_for_each(|slot| takes(slot, material))
}

/// Whether `material` can go in the slot `segment_id` of `draft` alone,
/// whatever the rest of its group takes.
pub fn fits_slot_alone(
    draft: &Draft,
    segment_id: &SegmentId,
    material: &MaterialVideo,
) -> Result<(), FillError> {
    template_slots(draft)
        .iter()
        .find(|slot| &slot.segment_id == segment_id)
        .ok_or_else(|| FillError::NotMarked {
            segment_id: segment_id.clone(),
        })
        .and_then(|slot| takes(slot, material))
}

fn takes(slot: &TemplateSlot, material: &MaterialVideo) -> Result<(), FillError> {
    let medium = Medium::of(material);
    if !slot.takes.accepts(medium) {
        return Err(FillError::Takes {
            segment_id: slot.segment_id.clone(),
        });
    }
    if medium == Medium::Video && material.duration < slot.needs {
        return Err(FillError::TooShort {
            segment_id: slot.segment_id.clone(),
            needs: slot.needs,
            has: material.duration,
        });
    }
    Ok(())
}

/// The requests that fill `draft` with `fill`, as one undo step. Nothing
/// is built when any pick does not fit. A pick fills its slot and every
/// slot of its group, or its slot alone when the fill is apart. A slot left out keeps its sample; a filled one is
/// marked as filled, and plays silent when the author left it so.
pub fn template_fill_requests(
    draft: &Draft,
    fill: &TemplateFill,
) -> Result<Vec<Request>, FillError> {
    let mut requests = Vec::new();
    let mut seen: Vec<SegmentId> = Vec::new();
    // Each material once, with every slot it fills.
    let mut picks: Vec<(&MaterialVideo, Vec<SegmentId>)> = Vec::new();
    for (segment_id, material) in &fill.media {
        first_time(&mut seen, segment_id)?;
        let mut targets = vec![segment_id.clone()];
        if fill.apart {
            fits_slot_alone(draft, segment_id, material)?;
        } else {
            for mate in template_group_mates(draft, segment_id) {
                first_time(&mut seen, &mate)?;
                targets.push(mate);
            }
            fits_slot(draft, segment_id, material)?;
        }
        match picks.iter_mut().find(|(known, _)| known.id == material.id) {
            Some((_, slots)) => slots.append(&mut targets),
            None => picks.push((material, targets)),
        }
    }
    for (material, targets) in picks {
        let mut material = material.clone();
        if Medium::of(&material) != Medium::Video {
            // A still or a sticker plays for as long as any slot it fills.
            let longest = targets
                .iter()
                .filter_map(|id| locate(draft, id))
                .map(|segment| segment.target.duration.max(plays_of(segment)))
                .max()
                .unwrap_or_default();
            material.duration = material.duration.max(longest);
        }
        requests.push(Request::Import {
            medium: ImportedMedium::Video(Box::new(material.clone())),
        });
        for target in &targets {
            requests.extend(slot_fill_requests(draft, target, &material));
        }
    }
    for (segment_id, words) in &fill.texts {
        first_time(&mut seen, segment_id)?;
        if mark_of(draft, segment_id) != Some(TemplateMark::Text) {
            return Err(FillError::NotMarked {
                segment_id: segment_id.clone(),
            });
        }
        requests.push(Request::SetTextContent {
            segment_id: segment_id.clone(),
            content: words.clone(),
        });
    }
    if let Some(music) = &fill.music {
        let segment_id =
            cutlass_model::template_music(draft).ok_or_else(|| FillError::NotMarked {
                segment_id: SegmentId::default(),
            })?;
        requests.push(Request::Import {
            medium: ImportedMedium::Audio(Box::new(music.clone())),
        });
        requests.push(Request::ReplaceMedia {
            segment_id,
            material_id: music.id.clone(),
            keep: cutlass_session::ReplaceKeep::Nothing,
        });
    }
    Ok(requests)
}

/// How much of its media `segment` plays: its source range, else its
/// length.
fn plays_of(segment: &Segment) -> Micros {
    segment
        .source_range
        .as_ref()
        .map_or(segment.target.duration, |range| range.duration)
}

/// The requests that put `material`, already in the library, in the slot
/// `segment_id`: the swap, the sample's AI remove taken off, the framing
/// that keeps the slot's box, the
/// filled mark with the box's shape kept, and silence when the author
/// left the slot silent.
fn slot_fill_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    material: &MaterialVideo,
) -> Vec<Request> {
    let Some(segment) = locate(draft, segment_id) else {
        return Vec::new();
    };
    let Some(TemplateMark::Slot {
        fit, muted, shape, ..
    }) = segment.template_mark
    else {
        return Vec::new();
    };
    let mut requests = vec![Request::ReplaceMedia {
        segment_id: segment_id.clone(),
        material_id: material.id.clone(),
        // The place is framed for the new media below, not as the sample was.
        keep: cutlass_session::ReplaceKeep::Nothing,
    }];
    // What AI remove took out of the sample was picked on the sample.
    requests.extend(crate::replaced::replaced_media_requests(draft, segment_id));
    let current = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => Some(shown_size(video)),
        _ => None,
    };
    let shape = shape.or_else(|| current.map(|(width, height)| [round(width), round(height)]));
    if let (Some(shape), Some(current)) = (shape, current) {
        let canvas = canvas_of(draft);
        let shape = (f64::from(shape[0]), f64::from(shape[1]));
        let new = (f64::from(material.width), f64::from(material.height));
        let factor = |size: (f64, f64)| match fit {
            SlotFit::Fill => Some(1.0),
            SlotFit::Fit => fit_factor(canvas, shape, size),
        };
        if let (Some(was), Some(now)) = (factor(current), factor(new)) {
            let change = now / was;
            if (change - 1.0).abs() > 1e-9 && change.is_finite() && change > 0.0 {
                requests.push(Request::SetScaleAxes {
                    segment_id: segment_id.clone(),
                    x: segment.clip.scale.x * change,
                    y: segment.clip.scale.y * change,
                });
            }
        }
        if fit == SlotFit::Fill
            && let Some(crop) = Crop::window(shape, new, (0.5, 0.5))
        {
            requests.push(Request::SetCrop {
                segment_id: segment_id.clone(),
                crop,
            });
        }
    }
    let mark = segment
        .template_mark
        .map(|mark| match mark.with_filled(true) {
            TemplateMark::Slot {
                takes,
                filled,
                group,
                fit,
                muted,
                cover,
                ..
            } => TemplateMark::Slot {
                takes,
                filled,
                group,
                fit,
                muted,
                cover,
                shape,
            },
            other => other,
        });
    requests.push(Request::SetTemplateMark {
        segment_id: segment_id.clone(),
        mark,
    });
    if muted && Medium::of(material) == Medium::Video {
        requests.push(Request::SetVolume {
            segment_id: segment_id.clone(),
            volume: 0.0,
        });
    }
    requests
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn round(value: f64) -> u32 {
    value.round().clamp(1.0, f64::from(u32::MAX)) as u32
}

fn canvas_of(draft: &Draft) -> (f64, f64) {
    (
        f64::from(draft.canvas_config.width),
        f64::from(draft.canvas_config.height),
    )
}

fn locate<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
}

/// The size `video` shows at: its picture, or the part its crop keeps.
fn shown_size(video: &MaterialVideo) -> (f64, f64) {
    let (width, height) = (f64::from(video.width), f64::from(video.height));
    let crop = &video.crop;
    let across = crop.upper_right_x - crop.upper_left_x;
    let down = crop.lower_left_y - crop.upper_left_y;
    if across > 0.0 && down > 0.0 && across.is_finite() && down.is_finite() {
        (width * across, height * down)
    } else {
        (width, height)
    }
}

/// How a filled slot's media sits in its box: where its crop is along
/// the room it has to move, 0 to 1 across and down, and whether it has
/// room each way. `None` for a slot that is not filled, shows all of its
/// media, or whose box is not known.
#[must_use]
pub fn slot_framing(draft: &Draft, segment_id: &SegmentId) -> Option<SlotFraming> {
    let segment = locate(draft, segment_id)?;
    let Some(TemplateMark::Slot {
        filled: true,
        fit: SlotFit::Fill,
        shape: Some(_),
        ..
    }) = segment.template_mark
    else {
        return None;
    };
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    let crop = &video.crop;
    let across = crop.upper_right_x - crop.upper_left_x;
    let down = crop.lower_left_y - crop.upper_left_y;
    let along = |start: f64, size: f64| {
        let room = 1.0 - size;
        if room > 1e-6 {
            (start / room).clamp(0.0, 1.0)
        } else {
            0.5
        }
    };
    if !(across > 0.0 && down > 0.0) {
        return Some(SlotFraming {
            at: (0.5, 0.5),
            room: (false, false),
        });
    }
    Some(SlotFraming {
        at: (
            along(crop.upper_left_x, across),
            along(crop.upper_left_y, down),
        ),
        room: (across < 1.0 - 1e-6, down < 1.0 - 1e-6),
    })
}

/// Where a filled slot's crop sits, as [`slot_framing`] reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlotFraming {
    /// 0 to 1 along the room across and down.
    pub at: (f64, f64),
    /// Whether the media is wider (across) or taller (down) than its box.
    pub room: (bool, bool),
}

/// The request that moves the part of a filled slot's media its box
/// shows to `at`, 0 to 1 along the room across and down. `None` for a
/// slot [`slot_framing`] gives nothing for.
#[must_use]
pub fn slot_framing_request(
    draft: &Draft,
    segment_id: &SegmentId,
    at: (f64, f64),
) -> Option<Request> {
    slot_framing(draft, segment_id)?;
    let segment = locate(draft, segment_id)?;
    let Some(TemplateMark::Slot {
        shape: Some(shape), ..
    }) = segment.template_mark
    else {
        return None;
    };
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    let crop = Crop::window(
        (f64::from(shape[0]), f64::from(shape[1])),
        (f64::from(video.width), f64::from(video.height)),
        at,
    )?;
    Some(Request::SetCrop {
        segment_id: segment_id.clone(),
        crop,
    })
}

/// The requests that turn the sound of the slot `segment_id`, and the
/// rest of its group, on or off.
#[must_use]
pub fn slot_sound_requests(draft: &Draft, segment_id: &SegmentId, on: bool) -> Vec<Request> {
    std::iter::once(segment_id.clone())
        .chain(template_group_mates(draft, segment_id))
        .filter(|id| locate(draft, id).is_some())
        .map(|segment_id| Request::SetVolume {
            segment_id,
            volume: if on { 1.0 } else { 0.0 },
        })
        .collect()
}

fn first_time(seen: &mut Vec<SegmentId>, segment_id: &SegmentId) -> Result<(), FillError> {
    if seen.contains(segment_id) {
        return Err(FillError::Twice {
            segment_id: segment_id.clone(),
        });
    }
    seen.push(segment_id.clone());
    Ok(())
}

fn mark_of(draft: &Draft, segment_id: &SegmentId) -> Option<TemplateMark> {
    locate(draft, segment_id).and_then(|segment| segment.template_mark)
}

/// How much bigger a `new` picture must be drawn than a picture of
/// `shape`'s shape, both fitted inside `canvas`, to fit inside that
/// picture's box.
fn fit_factor(canvas: (f64, f64), shape: (f64, f64), new: (f64, f64)) -> Option<f64> {
    let sizes = [canvas.0, canvas.1, shape.0, shape.1, new.0, new.1];
    if sizes.iter().any(|size| !size.is_finite() || *size <= 0.0) {
        return None;
    }
    let fit = |(width, height): (f64, f64)| (canvas.0 / width).min(canvas.1 / height);
    let (old_fit, new_fit) = (fit(shape), fit(new));
    let factor =
        ((shape.0 * old_fit) / (new.0 * new_fit)).min((shape.1 * old_fit) / (new.1 * new_fit));
    factor.is_finite().then_some(factor)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Crop, Draft, MaterialAudio, MaterialRef, MaterialText, MaterialVideo, MetaType, Micros,
        Segment, SegmentId, SlotFit, SlotTakes, TemplateMark, TimeRange,
    };
    use cutlass_session::{Request, Session};

    use super::{
        FillError, TemplateFill, fit_factor, fits_slot, slot_framing, slot_framing_request,
        template_clip_fill_requests, template_clip_requests, template_fill_requests,
        template_inside_requests,
    };
    use crate::MediaPlace;

    /// The file the clip `segment_id` plays: its slot crop is made on a
    /// copy of the imported material, so the clip's id is not the import's.
    fn file_of<'a>(draft: &'a Draft, segment_id: &str) -> &'a str {
        match draft
            .materials
            .get(segment(draft, segment_id).material_id.as_str())
        {
            Some(MaterialRef::Video(video)) => &video.path,
            _ => "",
        }
    }

    fn video(id: &str, kind: MetaType, size: (i32, i32), length: i64) -> MaterialVideo {
        let mut material = MaterialVideo::new(id);
        material.kind = kind.as_str().to_owned();
        material.width = size.0;
        material.height = size.1;
        material.duration = Micros(length);
        material.path = format!("Resources/{id}.mp4");
        material
    }

    /// A 1080 by 1920 template: a 9:16 video slot at 2x speed playing
    /// 4 s of its sample, a photo-only slot, an editable title and music.
    fn template() -> Draft {
        let mut draft = Draft::empty("T");
        draft.canvas_config.width = 1080;
        draft.canvas_config.height = 1920;
        draft.materials.videos.extend([
            video("sample", MetaType::Video, (1080, 1920), 10_000_000),
            video("still", MetaType::Photo, (1080, 1920), 0),
        ]);
        draft.materials.texts.push(MaterialText::new("words"));
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            duration: Micros(10_000_000),
            ..MaterialAudio::default()
        });
        let mut first = Segment::new("one", "sample", TimeRange::new(0, 2_000_000));
        first.speed = 2.0;
        first.source_range = Some(TimeRange::new(0, 4_000_000));
        first.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
        let mut second = Segment::new("two", "still", TimeRange::new(2_000_000, 2_000_000));
        second.source_range = Some(TimeRange::new(0, 2_000_000));
        second.template_mark = Some(TemplateMark::slot(SlotTakes::Photo));
        draft.tracks[0].segments.extend([first, second]);
        let mut title = Segment::new("title", "words", TimeRange::new(0, 4_000_000));
        title.template_mark = Some(TemplateMark::Text);
        let mut music = Segment::new("music", "song", TimeRange::new(0, 4_000_000));
        music.source_range = Some(TimeRange::new(0, 4_000_000));
        music.template_mark = Some(TemplateMark::Music);
        let mut text_track = cutlass_model::Track::main("text");
        text_track.kind = cutlass_model::TrackType::Text;
        text_track.flag = cutlass_model::TrackFlag::None;
        text_track.segments.push(title);
        let mut sound = cutlass_model::Track::main("sound");
        sound.kind = cutlass_model::TrackType::Audio;
        sound.segments.push(music);
        draft.tracks.extend([text_track, sound]);
        draft
    }

    fn segment<'a>(draft: &'a Draft, id: &str) -> &'a Segment {
        draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id)
            .unwrap()
    }

    #[test]
    fn a_fill_lands_as_one_undo_step_and_keeps_each_slot() {
        let draft = template();
        let fill = TemplateFill {
            media: vec![
                (
                    SegmentId::new("one"),
                    video("mine", MetaType::Video, (1080, 1920), 6_000_000),
                ),
                (
                    SegmentId::new("two"),
                    video("photo", MetaType::Photo, (1080, 1920), 0),
                ),
            ],
            texts: vec![(SegmentId::new("title"), "Our trip".to_owned())],
            music: Some(MaterialAudio {
                id: "my-song".into(),
                duration: Micros(30_000_000),
                ..MaterialAudio::default()
            }),
            apart: false,
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        let mut session = Session::open(draft.clone());
        session.apply(0, &requests).unwrap();
        let filled = session.draft();
        let one = segment(filled, "one");
        assert_eq!(file_of(filled, "one"), "Resources/mine.mp4");
        assert_eq!(one.target, TimeRange::new(0, 2_000_000));
        assert_eq!(one.speed, 2.0);
        assert_eq!(file_of(filled, "two"), "Resources/photo.mp4");
        assert_eq!(segment(filled, "music").material_id.as_str(), "my-song");
        session.undo().unwrap();
        assert_eq!(session.draft(), &draft);
    }

    /// What AI remove took out of a place's sample was picked on the
    /// sample: it does not take the same spot out of what fills the place.
    #[test]
    fn a_filled_place_loses_the_ai_remove_of_its_sample() {
        use cutlass_effects::{Pick, PickClick, Removal, segment_removal};

        let mut session = Session::open(template());
        let removal = Removal {
            picks: vec![Pick {
                frame: Micros(0),
                clicks: vec![PickClick {
                    x: 0.5,
                    y: 0.5,
                    keep: true,
                }],
                brushes: Vec::new(),
            }],
            ..Removal::default()
        };
        let put = |id: &str| Request::SetRemoval {
            segment_id: SegmentId::new(id),
            material_id: format!("removal-{id}").into(),
            removal: Some(removal.clone()),
        };
        session.apply(0, &[put("one"), put("two")]).unwrap();
        let draft = session.draft().clone();
        let removes =
            |draft: &Draft, id: &str| segment_removal(draft, segment(draft, id)).is_some();
        assert!(removes(&draft, "one") && removes(&draft, "two"));

        // A photo in the photo place; the other place keeps its sample.
        let fill = TemplateFill {
            media: vec![(
                SegmentId::new("two"),
                video("photo", MetaType::Photo, (1080, 1920), 0),
            )],
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        session.apply(session.revision(), &requests).unwrap();
        assert!(!removes(session.draft(), "two"));
        assert!(removes(session.draft(), "one"));
        session.undo().unwrap();
        assert_eq!(session.draft(), &draft);

        // A video in the place that takes either.
        let fill = TemplateFill {
            media: vec![(
                SegmentId::new("one"),
                video("mine", MetaType::Video, (1080, 1920), 6_000_000),
            )],
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        session.apply(session.revision(), &requests).unwrap();
        assert!(!removes(session.draft(), "one"));
        assert!(removes(session.draft(), "two"));
    }

    #[test]
    fn a_short_video_or_the_wrong_kind_is_refused_before_anything_is_built() {
        let draft = template();
        let short = video("short", MetaType::Video, (1080, 1920), 3_000_000);
        assert_eq!(
            fits_slot(&draft, &SegmentId::new("one"), &short),
            Err(FillError::TooShort {
                segment_id: SegmentId::new("one"),
                needs: Micros(4_000_000),
                has: Micros(3_000_000),
            })
        );
        let clip = video("clip", MetaType::Video, (1080, 1920), 9_000_000);
        assert_eq!(
            fits_slot(&draft, &SegmentId::new("two"), &clip),
            Err(FillError::Takes {
                segment_id: SegmentId::new("two")
            })
        );
        // A PNG still reads as an image and fills a photo-only slot.
        let png = video("png", MetaType::Image, (16, 16), 3_000_000);
        assert_eq!(fits_slot(&draft, &SegmentId::new("two"), &png), Ok(()));
        // A photo is always long enough.
        let photo = video("p", MetaType::Photo, (100, 100), 0);
        assert_eq!(fits_slot(&draft, &SegmentId::new("one"), &photo), Ok(()));
        let fill = TemplateFill {
            media: vec![
                (SegmentId::new("one"), photo),
                (SegmentId::new("two"), clip),
            ],
            ..TemplateFill::default()
        };
        assert!(matches!(
            template_fill_requests(&draft, &fill),
            Err(FillError::Takes { .. })
        ));
    }

    #[test]
    fn a_clip_that_is_not_marked_or_is_picked_twice_is_refused() {
        let draft = template();
        let photo = video("p", MetaType::Photo, (1080, 1920), 0);
        for (id, error) in [
            ("title", "not marked"),
            ("music", "not marked"),
            ("gone", "not marked"),
        ] {
            assert!(
                matches!(
                    fits_slot(&draft, &SegmentId::new(id), &photo),
                    Err(FillError::NotMarked { .. })
                ),
                "{id} {error}"
            );
        }
        let twice = TemplateFill {
            media: vec![
                (SegmentId::new("two"), photo.clone()),
                (SegmentId::new("two"), photo),
            ],
            ..TemplateFill::default()
        };
        assert!(matches!(
            template_fill_requests(&draft, &twice),
            Err(FillError::Twice { .. })
        ));
        let words = TemplateFill {
            texts: vec![(SegmentId::new("one"), "no".to_owned())],
            ..TemplateFill::default()
        };
        assert!(matches!(
            template_fill_requests(&draft, &words),
            Err(FillError::NotMarked { .. })
        ));
    }

    #[test]
    fn a_wide_photo_in_a_tall_slot_is_cropped_to_fill_it_and_can_be_moved() {
        let draft = template();
        let fill = TemplateFill {
            media: vec![(
                SegmentId::new("two"),
                video("wide", MetaType::Photo, (1920, 1080), 0),
            )],
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        assert!(
            !requests
                .iter()
                .any(|request| matches!(request, Request::SetScaleAxes { .. })),
            "a crop of the slot's shape needs no new scale"
        );
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        let filled = session.draft();
        let Some(MaterialRef::Video(card)) = filled.materials.get("wide") else {
            panic!("no wide photo");
        };
        // The library's card stays as imported; the slot's clip has the crop.
        assert_eq!(card.crop, Crop::default());
        let clip = segment(filled, "two").material_id.as_str();
        let Some(MaterialRef::Video(wide)) = filled.materials.get(clip) else {
            panic!("no crop of the wide photo");
        };
        // 9:16 out of 16:9: the middle 0.316 of the width, all the height.
        let across = (1080.0 / 1920.0) / (1920.0 / 1080.0);
        assert!((wide.crop.upper_right_x - wide.crop.upper_left_x - across).abs() < 1e-9);
        assert!((wide.crop.upper_left_x - (1.0 - across) / 2.0).abs() < 1e-9);
        assert_eq!(wide.crop.lower_left_y, 1.0);
        let framing = slot_framing(filled, &SegmentId::new("two")).unwrap();
        assert_eq!(framing.room, (true, false));
        assert!((framing.at.0 - 0.5).abs() < 1e-9);
        // Moved to the left edge.
        let moved = slot_framing_request(filled, &SegmentId::new("two"), (0.0, 0.5)).unwrap();
        session.apply(session.revision(), &[moved]).unwrap();
        let framing = slot_framing(session.draft(), &SegmentId::new("two")).unwrap();
        assert!(framing.at.0.abs() < 1e-9);
        // The box's shape is kept on the mark.
        let slots = cutlass_model::template_slots(session.draft());
        assert_eq!(slots[1].shape, Some([1080, 1920]));
        assert!(slots[1].filled);
    }

    #[test]
    fn a_fit_slot_shows_all_of_a_wide_photo_inside_its_box() {
        let mut draft = template();
        if let Some(Some(TemplateMark::Slot { fit, .. })) = draft
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
            .find(|segment| segment.id.as_str() == "two")
            .map(|segment| segment.template_mark.as_mut())
        {
            *fit = SlotFit::Fit;
        }
        let fill = |name: &str, size: (i32, i32)| TemplateFill {
            media: vec![(SegmentId::new("two"), video(name, MetaType::Photo, size, 0))],
            ..TemplateFill::default()
        };
        let mut session = Session::open(draft.clone());
        let requests = template_fill_requests(&draft, &fill("wide", (1920, 1080))).unwrap();
        session.apply(0, &requests).unwrap();
        // Fitted inside 1080x1920 a 16:9 photo already fits the tall box.
        assert!((segment(session.draft(), "two").clip.scale.x - 1.0).abs() < 1e-9);
        assert!(slot_framing(session.draft(), &SegmentId::new("two")).is_none());
        // A second fill sits in the same box: a square photo is as wide.
        let again = template_fill_requests(session.draft(), &fill("square", (500, 500))).unwrap();
        session.apply(session.revision(), &again).unwrap();
        assert!((segment(session.draft(), "two").clip.scale.x - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_places_new_media_is_not_cropped_or_frozen_as_its_sample_was() {
        for fit in [SlotFit::Fit, SlotFit::Fill] {
            let mut draft = template();
            draft.tracks[0].segments[0].template_mark = Some(TemplateMark::Slot {
                takes: SlotTakes::Either,
                filled: false,
                group: 0,
                fit,
                muted: false,
                cover: None,
                shape: None,
            });
            let sample = &mut draft.materials.videos[0];
            sample.crop = Crop::window((1.0, 1.0), (1080.0, 1920.0), (0.5, 0.0)).unwrap();
            sample.stable = Some(cutlass_model::VideoStable {
                level: 2,
                ..Default::default()
            });
            let square = video("mine", MetaType::Video, (1000, 1000), 6_000_000);
            let fill = TemplateFill {
                media: vec![(SegmentId::new("one"), square)],
                ..TemplateFill::default()
            };
            let requests = template_fill_requests(&draft, &fill).unwrap();
            let mut session = Session::open(draft);
            session.apply(0, &requests).unwrap();
            let filled = session.draft();
            let id = segment(filled, "one").material_id.as_str();
            let Some(MaterialRef::Video(shown)) = filled.materials.get(id) else {
                panic!("no media");
            };
            // As square as the place, so all of it shows.
            let whole = [
                Crop::default(),
                Crop::window((1.0, 1.0), (1.0, 1.0), (0.5, 0.5)).unwrap(),
            ];
            assert!(whole.contains(&shown.crop), "{fit:?}: {:?}", shown.crop);
            assert_eq!(shown.stable, None);
        }
    }

    #[test]
    fn a_group_takes_one_pick_in_every_slot_and_a_silent_slot_stays_silent() {
        let mut draft = template();
        let mut copy = segment(&draft, "one").clone();
        copy.id = SegmentId::new("one-again");
        copy.target = TimeRange::new(4_000_000, 2_000_000);
        draft.tracks[0].segments.push(copy);
        for segment in draft
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
        {
            if let Some(TemplateMark::Slot { group, muted, .. }) = segment.template_mark.as_mut()
                && segment.id.as_str().starts_with("one")
            {
                *group = 1;
                *muted = true;
            }
        }
        assert_eq!(cutlass_model::template_unfilled(&draft), 2);
        let fill = TemplateFill {
            media: vec![(
                SegmentId::new("one"),
                video("mine", MetaType::Video, (1080, 1920), 6_000_000),
            )],
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        let mut session = Session::open(draft.clone());
        session.apply(0, &requests).unwrap();
        let filled = session.draft();
        for id in ["one", "one-again"] {
            // Each slot plays the picked file; a crop of its own may give
            // it its own copy of the library item.
            let Some(MaterialRef::Video(played)) = filled
                .materials
                .get(segment(filled, id).material_id.as_str())
            else {
                panic!("{id} plays nothing");
            };
            assert_eq!(played.path, "Resources/mine.mp4", "{id}");
            assert_eq!(segment(filled, id).volume, 0.0, "{id}");
        }
        assert_eq!(cutlass_model::template_unfilled(filled), 1);
        // Its sound comes back for the whole group.
        let on = super::slot_sound_requests(filled, &SegmentId::new("one-again"), true);
        assert_eq!(on.len(), 2);
        session.apply(session.revision(), &on).unwrap();
        assert_eq!(segment(session.draft(), "one").volume, 1.0);
        // Picking a slot and its mate in one fill is picking twice.
        let twice = TemplateFill {
            media: vec![
                (
                    SegmentId::new("one"),
                    video("a", MetaType::Video, (1, 1), 9_000_000),
                ),
                (
                    SegmentId::new("one-again"),
                    video("b", MetaType::Video, (1, 1), 9_000_000),
                ),
            ],
            ..TemplateFill::default()
        };
        assert!(matches!(
            template_fill_requests(&draft, &twice),
            Err(FillError::Twice { .. })
        ));
    }

    #[test]
    fn an_apart_fill_gives_slots_of_one_group_their_own_media() {
        let mut draft = template();
        for (at, id) in [(4_000_000, "one-b"), (6_000_000, "one-c")] {
            let mut copy = segment(&draft, "one").clone();
            copy.id = SegmentId::new(id);
            copy.target = TimeRange::new(at, 2_000_000);
            draft.tracks[0].segments.push(copy);
        }
        for segment in &mut draft.tracks[0].segments {
            if let Some(TemplateMark::Slot { group, .. }) = segment.template_mark.as_mut()
                && segment.id.as_str().starts_with("one")
            {
                *group = 1;
            }
        }
        let mine = video("mine", MetaType::Video, (1080, 1920), 6_000_000);
        let other = video("other", MetaType::Video, (1080, 1920), 6_000_000);
        let fill = TemplateFill {
            media: vec![
                (SegmentId::new("one"), mine.clone()),
                (SegmentId::new("one-b"), other),
                (SegmentId::new("one-c"), mine),
            ],
            apart: true,
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        let imports = requests
            .iter()
            .filter(|request| matches!(request, Request::Import { .. }))
            .count();
        assert_eq!(imports, 2, "one file in two slots comes in once");
        let mut session = Session::open(draft.clone());
        session.apply(0, &requests).unwrap();
        let plays = |id: &str| {
            let material = &segment(session.draft(), id).material_id;
            match session.draft().materials.get(material.as_str()) {
                Some(MaterialRef::Video(video)) => video.path.clone(),
                _ => String::new(),
            }
        };
        assert_eq!(plays("one"), "Resources/mine.mp4");
        assert_eq!(plays("one-b"), "Resources/other.mp4");
        assert_eq!(plays("one-c"), "Resources/mine.mp4");

        // A slot left out keeps its sample, and its group is not done.
        let part = TemplateFill {
            media: vec![(
                SegmentId::new("one"),
                video("mine", MetaType::Video, (1080, 1920), 6_000_000),
            )],
            apart: true,
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &part).unwrap();
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        assert_eq!(
            segment(session.draft(), "one-b").material_id.as_str(),
            "sample"
        );
        assert_eq!(cutlass_model::template_unfilled(session.draft()), 2);
    }

    #[test]
    fn a_sticker_slot_takes_a_sticker_or_a_picture_and_no_video() {
        let mut draft = template();
        draft
            .materials
            .videos
            .push(video("star", MetaType::Sticker, (512, 512), 3_000_000));
        let mut row = cutlass_model::Track::main("stickers");
        row.kind = cutlass_model::TrackType::Sticker;
        row.flag = cutlass_model::TrackFlag::None;
        let mut sticker = Segment::new("badge", "star", TimeRange::new(0, 4_000_000));
        sticker.source_range = Some(TimeRange::new(0, 4_000_000));
        sticker.template_mark = Some(TemplateMark::slot(SlotTakes::Sticker));
        row.segments.push(sticker);
        draft.tracks.push(row);
        let badge = SegmentId::new("badge");
        let heart = video("heart", MetaType::Sticker, (512, 512), 2_000_000);
        assert_eq!(fits_slot(&draft, &badge, &heart), Ok(()));
        let logo = video("logo", MetaType::Photo, (800, 400), 0);
        assert_eq!(fits_slot(&draft, &badge, &logo), Ok(()));
        let clip = video("clip", MetaType::Video, (512, 512), 9_000_000);
        assert!(matches!(
            fits_slot(&draft, &badge, &clip),
            Err(FillError::Takes { .. })
        ));
        let fill = TemplateFill {
            media: vec![(badge.clone(), heart)],
            ..TemplateFill::default()
        };
        let requests = template_fill_requests(&draft, &fill).unwrap();
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        assert_eq!(file_of(session.draft(), "badge"), "Resources/heart.mp4");
        // A sticker plays as long as the slot plays it.
        let clip = segment(session.draft(), "badge").material_id.as_str();
        let Some(MaterialRef::Video(heart)) = session.draft().materials.get(clip) else {
            panic!("no heart");
        };
        assert_eq!(heart.duration, Micros(4_000_000));
    }

    #[test]
    fn the_fit_factor_is_one_for_the_same_shape_and_none_for_no_size() {
        let canvas = (1080.0, 1920.0);
        assert_eq!(
            fit_factor(canvas, (540.0, 960.0), (1080.0, 1920.0)),
            Some(1.0)
        );
        assert_eq!(fit_factor(canvas, (0.0, 960.0), (1080.0, 1920.0)), None);
        assert_eq!(fit_factor(canvas, (1080.0, 1920.0), (f64::NAN, 1.0)), None);
        // A tall picture in a square box shrinks to the box's height.
        let tall = fit_factor(canvas, (1000.0, 1000.0), (1080.0, 1920.0)).unwrap();
        assert!((tall - 1080.0 / 1920.0).abs() < 1e-9);
    }

    /// A project with the template placed at the start of the main row.
    fn placed() -> (Session, SegmentId) {
        let mut session = Session::open(Draft::empty("project-1"));
        let place = MediaPlace {
            track_id: "main".into(),
            segment_id: SegmentId::new("clip"),
            material_id: "tpl".to_owned(),
            start: Micros(0),
            duration: Micros(0),
            new_lane: None,
        };
        let requests = template_clip_requests(
            session.draft(),
            "Trip",
            template(),
            cutlass_model::TemplateRules::default(),
            &place,
            true,
        );
        session.apply(0, &requests).unwrap();
        (session, SegmentId::new("clip"))
    }

    #[test]
    fn a_template_lands_as_one_closed_clip_and_undoes_in_one_step() {
        let (mut session, clip) = placed();
        let draft = session.draft();
        let clips: Vec<_> = draft.tracks.iter().flat_map(|t| &t.segments).collect();
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].target, TimeRange::new(0, 4_000_000));
        let (material, inside) = cutlass_model::template_clip(draft, &clip).unwrap();
        assert_eq!(material.name, "Trip");
        assert_eq!(cutlass_model::template_unfilled(inside), 2);
        assert_eq!(
            session
                .apply(
                    session.revision(),
                    &[Request::Ungroup {
                        segment_id: clip.clone()
                    }]
                )
                .unwrap_err(),
            cutlass_session::EditError::ClosedTemplate
        );
        session.undo().unwrap();
        assert_eq!(session.draft(), &Draft::empty("project-1"));
        // A template that plays nothing places nothing.
        let place = MediaPlace {
            track_id: "main".into(),
            segment_id: SegmentId::new("x"),
            material_id: "none".to_owned(),
            start: Micros(0),
            duration: Micros(0),
            new_lane: None,
        };
        assert!(
            template_clip_requests(
                session.draft(),
                "Empty",
                Draft::empty("e"),
                cutlass_model::TemplateRules::default(),
                &place,
                true,
            )
            .is_empty()
        );
    }

    #[test]
    fn a_fill_goes_inside_the_template_clip_as_one_undo_step() {
        let (mut session, clip) = placed();
        let before = session.draft().clone();
        let fill = TemplateFill {
            media: vec![(
                SegmentId::new("tpl.two"),
                video("photo", MetaType::Photo, (1080, 1920), 0),
            )],
            texts: vec![(SegmentId::new("tpl.title"), "Our trip".to_owned())],
            music: None,
            apart: false,
        };
        let requests = template_clip_fill_requests(session.draft(), &clip, &fill).unwrap();
        assert_eq!(requests.len(), 1);
        session.apply(session.revision(), &requests).unwrap();
        let draft = session.draft();
        // The project's own library and timeline hold nothing new.
        assert!(draft.materials.videos.is_empty());
        assert_eq!(draft.tracks.iter().flat_map(|t| &t.segments).count(), 1);
        let (_, inside) = cutlass_model::template_clip(draft, &clip).unwrap();
        assert_eq!(file_of(inside, "tpl.two"), "Resources/photo.mp4");
        assert_eq!(cutlass_model::template_unfilled(inside), 1);
        let slots = cutlass_model::template_slots(inside);
        assert!(!slots[0].filled && slots[1].filled);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_fill_of_another_clip_or_a_refused_change_builds_nothing() {
        let (session, clip) = placed();
        let fill = TemplateFill {
            texts: vec![(SegmentId::new("tpl.title"), "Hi".to_owned())],
            ..TemplateFill::default()
        };
        assert!(matches!(
            template_clip_fill_requests(session.draft(), &SegmentId::new("nope"), &fill),
            Err(FillError::NotMarked { .. })
        ));
        // An id from before the template was placed is not a slot inside it.
        let stale = TemplateFill {
            texts: vec![(SegmentId::new("title"), "Hi".to_owned())],
            ..TemplateFill::default()
        };
        assert!(matches!(
            template_clip_fill_requests(session.draft(), &clip, &stale),
            Err(FillError::NotMarked { .. })
        ));
        let refused = template_inside_requests(
            session.draft(),
            &clip,
            &[Request::SetVolume {
                segment_id: SegmentId::new("gone"),
                volume: 0.5,
            }],
        );
        assert!(matches!(refused, Err(FillError::Refused { .. })));
        assert_eq!(
            template_inside_requests(session.draft(), &clip, &[]),
            Ok(Vec::new())
        );
    }
}
