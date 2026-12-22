//! A template clip as every screen shows it: its places to fill, each with
//! the frame that stands for it, its editable texts, its music and the
//! badge the timeline gives it.

use std::path::PathBuf;

use cutlass_model::{
    Draft, MaterialRef, Medium, Micros, Segment, SegmentId, TemplateSlot, template_clip,
    template_music, template_places, template_slots, template_texts, template_unfilled,
};

use crate::{SlotFraming, slot_framing};

/// One editable text of a template, with its words now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateText {
    pub segment_id: SegmentId,
    pub words: String,
}

/// One place of a template clip a person fills: a slot, or a group of
/// slots filled together, shown as its first slot.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotView {
    pub slot: TemplateSlot,
    /// How many slots this place fills: 1, or its group's size.
    pub slots: usize,
    /// The media in the slot: the sample, or what the person put there.
    pub file: Option<PathBuf>,
    /// The material in the slot, for its thumbnail.
    pub material_id: String,
    /// The time in its file of the frame that stands for it: the cover
    /// the author chose while it holds its sample, else the first it plays.
    pub poster_at: Micros,
    /// Where its crop sits, for a filled slot that fills its box.
    pub framing: Option<SlotFraming>,
    /// Whether its video plays its sound; `None` for a still or sticker.
    pub sound: Option<bool>,
}

/// A template clip on the timeline, as a screen shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct TemplateClip {
    pub segment_id: SegmentId,
    pub name: String,
    pub slots: Vec<SlotView>,
    /// How many slots still hold their sample.
    pub unfilled: usize,
    pub texts: Vec<TemplateText>,
    /// The music the person may swap, with its volume, if one is marked.
    pub music: Option<(SegmentId, f64)>,
    /// Whether its author lets people add and remove its clips.
    pub flexible: bool,
}

fn locate<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == id)
}

fn words_of(draft: &Draft, segment_id: &SegmentId) -> String {
    locate(draft, segment_id)
        .and_then(
            |segment| match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => {
                    Some(text.words().unwrap_or_default().into_owned())
                }
                _ => None,
            },
        )
        .unwrap_or_default()
}

/// Clip `segment_id` as a template, or `None` for any other clip. `file`
/// gives a stored media path's file on this machine.
#[must_use]
pub fn template_view(
    draft: &Draft,
    segment_id: &SegmentId,
    file: &dyn Fn(&str) -> Option<PathBuf>,
) -> Option<TemplateClip> {
    let (material, inside) = template_clip(draft, segment_id)?;
    let slots = template_places(&template_slots(inside))
        .into_iter()
        .filter_map(|place| {
            let count = place.len();
            slot_view(inside, place.into_iter().next()?, count, file)
        })
        .collect();
    let texts = template_texts(inside)
        .into_iter()
        .map(|segment_id| TemplateText {
            words: words_of(inside, &segment_id),
            segment_id,
        })
        .collect();
    let music = template_music(inside).map(|segment_id| {
        let volume = locate(inside, &segment_id).map_or(1.0, |segment| segment.volume);
        (segment_id, volume)
    });
    Some(TemplateClip {
        segment_id: segment_id.clone(),
        name: material.name.clone(),
        slots,
        unfilled: template_unfilled(inside),
        texts,
        music,
        flexible: material.template_rules.flexible,
    })
}

/// Every slot of template clip `segment_id` on its own, in the order a
/// person fills them, each as a place of one. Empty for any other clip.
#[must_use]
pub fn template_slot_views(
    draft: &Draft,
    segment_id: &SegmentId,
    file: &dyn Fn(&str) -> Option<PathBuf>,
) -> Vec<SlotView> {
    let Some((_, inside)) = template_clip(draft, segment_id) else {
        return Vec::new();
    };
    template_slots(inside)
        .into_iter()
        .filter_map(|slot| slot_view(inside, slot, 1, file))
        .collect()
}

fn slot_view(
    inside: &Draft,
    slot: TemplateSlot,
    slots: usize,
    file: &dyn Fn(&str) -> Option<PathBuf>,
) -> Option<SlotView> {
    let segment = locate(inside, &slot.segment_id)?;
    let material_id = segment.material_id.as_str().to_owned();
    let video = match inside.materials.get(&material_id) {
        Some(MaterialRef::Video(video)) => Some(video),
        _ => None,
    };
    let source = segment
        .source_range
        .as_ref()
        .map_or(0, |range| range.start.0);
    #[allow(clippy::cast_possible_truncation)]
    let cover = (slot.cover.0 as f64 * segment.speed.max(0.0)) as i64;
    let poster_at = if video.is_some_and(|video| Medium::of(video) != Medium::Video) {
        Micros(0)
    } else if slot.filled {
        Micros(source)
    } else {
        Micros(source + cover)
    };
    Some(SlotView {
        framing: slot_framing(inside, &slot.segment_id),
        slots,
        file: video.and_then(|video| file(video.path.as_str())),
        material_id,
        poster_at,
        sound: video
            .filter(|video| Medium::of(video) == Medium::Video)
            .map(|_| segment.volume > 0.0),
        slot,
    })
}

/// What clip `segment_id` says on the timeline when it is a template: how
/// many of its clips are still to be replaced.
#[must_use]
pub fn template_badge(draft: &Draft, segment_id: &SegmentId) -> Option<String> {
    let (_, inside) = template_clip(draft, segment_id)?;
    let slots = template_slots(inside).len();
    Some(match template_unfilled(inside) {
        0 if slots == 0 => "Template".to_owned(),
        0 => "All clips replaced".to_owned(),
        1 => "1 clip to be replaced".to_owned(),
        left => format!("{left} clips to be replaced"),
    })
}
