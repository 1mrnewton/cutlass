//! A transition package on the outgoing segment.
//!
//! The cut is that segment's target end. The two target ranges still only
//! touch. `is_overlap` false keeps the window on the outgoing side. `is_overlap`
//! true splits it, with the outgoing half rounded toward zero. Playback
//! shortens a side that would run past either segment. It does not move the
//! ranges. A duration of 0, a negative duration, a gap, or a missing incoming
//! segment is a hard cut.
//!
//! Before the cut, the incoming picture holds its first frame. After the
//! cut, the outgoing picture holds its last frame. A built-in
//! transition (`cutlass_effects::TransitionKind`), or the fade package as a
//! dissolve, mixes those two pictures. A missing package, an unreadable
//! package, or any other package stays the hard cut: the segment that covers the time, alone.
//! A text segment on the side that does not cover the time also stays a hard
//! cut. The draft is not written.

use std::collections::HashMap;

use cutlass_compositor::{Device, crossfade};
use cutlass_effects::{
    PackageKind, PackageStore, Transition, TransitionKind, entry, load_transition, mix_transition,
};
use cutlass_model::{
    Draft, MaterialRef, MaterialTransition, Micros, Segment, TimeRange, TrackAttribute,
};
use cutlass_picture::CpuBytes;

use crate::EvalError;
use crate::gpu::GpuLayer;
use crate::media::{video_card, video_picture, video_side};
use crate::nest::{NestPass, picture_at, side_at};

pub(crate) struct Cut {
    outgoing_track: usize,
    outgoing_segment: usize,
    incoming_track: usize,
    incoming_segment: usize,
    cover_track: usize,
    cover_segment: usize,
    outgoing_time: Micros,
    incoming_time: Micros,
    numer: u64,
    denom: u64,
}

impl Cut {
    pub(crate) fn cover(&self) -> (usize, usize) {
        (self.cover_track, self.cover_segment)
    }

    pub(crate) fn partner(&self) -> (usize, usize, Micros) {
        if self.covers_outgoing() {
            (
                self.incoming_track,
                self.incoming_segment,
                self.incoming_time,
            )
        } else {
            (
                self.outgoing_track,
                self.outgoing_segment,
                self.outgoing_time,
            )
        }
    }

    /// The clip that covers the time is the outgoing one, so the time is
    /// before the cut.
    pub(crate) fn covers_outgoing(&self) -> bool {
        self.cover_segment == self.outgoing_segment
    }
}

pub(crate) struct Prepared {
    cuts: Vec<Cut>,
    sides: HashMap<(usize, usize), Side>,
    edges: HashMap<(usize, usize), crate::EdgeField>,
}

/// One clip of a transition over the whole canvas.
#[derive(Clone)]
pub(crate) enum Side {
    /// Its picture, for a frame composed on the CPU.
    Cpu(CpuBytes),
    /// What draws it, for a frame drawn on the GPU. No pixel is read: a
    /// decoded picture is converted and placed there, as it is outside a
    /// transition.
    Gpu(Vec<GpuLayer>),
}

impl Prepared {
    pub(crate) fn cuts(&self) -> &[Cut] {
        &self.cuts
    }

    pub(crate) fn side(&self, track: usize, segment: usize) -> Option<&Side> {
        self.sides.get(&(track, segment))
    }

    /// The round corners and border of a side that does not cover the
    /// time, when it has some.
    pub(crate) fn edge(&self, track: usize, segment: usize) -> Option<crate::EdgeField> {
        self.edges.get(&(track, segment)).copied()
    }
}

/// The side of each cut that does not cover `time`, which no layer of the
/// frame draws, and a compound clip that covers it when the GPU does not
/// place that compound (`unplaced`, by track and segment).
pub(crate) fn prepare<D: Device>(
    draft: &Draft,
    store: &dyn PackageStore,
    time: Micros,
    unplaced: &[(usize, usize)],
    pass: &mut NestPass<'_, D>,
) -> Result<Prepared, EvalError<D::Error>> {
    let mut cuts = cuts_at(draft, time);
    cuts.retain(|cut| is_fade(store, draft, cut));
    let mut sides = HashMap::new();
    let mut edges = HashMap::new();
    for cut in &cuts {
        let (track, segment, when) = cut.partner();
        let Some(partner) = draft
            .tracks
            .get(track)
            .and_then(|item| item.segments.get(segment))
        else {
            continue;
        };
        let canvas = (pass.width, pass.height);
        if let Some(look) = crate::edge::look(draft, partner, when)
            && let Some(card) = match draft.materials.get(partner.material_id.as_str()) {
                Some(MaterialRef::Video(_)) => {
                    video_card(draft, partner, pass.media, canvas, when, pass.clips)
                }
                _ => crate::nest::card_at(draft, partner, when, canvas),
            }
            && let Some(edge) = crate::EdgeField::of(look, card, canvas)
        {
            edges.insert((track, segment), edge);
        }
        let side = match draft.materials.get(partner.material_id.as_str()) {
            Some(MaterialRef::Video(video)) if video.is_model() => {
                if !pass.gpu {
                    return Err(EvalError::Model(partner.id.clone()));
                }
                crate::model3d::placed_model(draft, partner, when, canvas, pass.clips)
                    .map(|placed| Side::Gpu(placed.gpu()))
            }
            Some(MaterialRef::Video(_)) if pass.gpu => {
                video_side(draft, partner, pass.media, canvas, when, pass.clips).map(Side::Gpu)
            }
            Some(MaterialRef::Video(_)) => video_picture(
                draft, partner, pass.media, canvas.0, canvas.1, when, pass.clips,
            )
            .map(Side::Cpu),
            Some(MaterialRef::Draft(_)) if pass.gpu => {
                side_at(draft, partner, when, pass)?.map(Side::Gpu)
            }
            Some(MaterialRef::Draft(_)) => picture_at(draft, partner, when, pass)?.map(Side::Cpu),
            _ => None,
        };
        if let Some(side) = side {
            sides.insert((track, segment), side);
        }
        let cover = cut.cover();
        if unplaced.contains(&cover)
            && let Some(covering) = draft
                .tracks
                .get(cover.0)
                .and_then(|item| item.segments.get(cover.1))
            && let Some(layers) = side_at(draft, covering, time, pass)?
        {
            sides.insert(cover, Side::Gpu(layers));
        }
    }
    Ok(Prepared { cuts, sides, edges })
}

/// One moment of the transition on a cut: what it draws and how far along
/// it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Moment {
    pub(crate) kind: TransitionKind,
    numer: u64,
    denom: u64,
}

impl Moment {
    /// How far along, 0 to 1.
    pub(crate) fn t(self) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        let t = (self.numer as f64 / self.denom as f64) as f32;
        t
    }

    /// The mixed picture on the CPU.
    pub(crate) fn mix(
        self,
        outgoing: &[u8],
        incoming: &[u8],
        width: u32,
        height: u32,
    ) -> Option<CpuBytes> {
        let rgba = match self.kind {
            TransitionKind::Dissolve => crossfade(outgoing, incoming, self.numer, self.denom)?,
            kind => mix_transition(kind, outgoing, incoming, width, height, self.t())?,
        };
        CpuBytes::new(width, height, rgba).ok()
    }
}

/// The moment of a cut's transition, or nothing when it names no
/// transition Cutlass draws.
pub(crate) fn moment(store: &dyn PackageStore, draft: &Draft, cut: &Cut) -> Option<Moment> {
    Some(Moment {
        kind: kind_of(store, draft, cut)?,
        numer: cut.numer,
        denom: cut.denom,
    })
}

/// The transition on a cut: a built-in one by its material, or the fade
/// package as a dissolve.
fn kind_of(store: &dyn PackageStore, draft: &Draft, cut: &Cut) -> Option<TransitionKind> {
    let transition = transition_on(draft, cut.outgoing_track, cut.outgoing_segment)?;
    if let Some(kind) = TransitionKind::of(transition) {
        return Some(kind);
    }
    let package = load_transition(store, transition).ok()?;
    (entry(package.id()).map(|row| row.kind) == Some(PackageKind::Transition(Transition::Fade)))
        .then_some(TransitionKind::Dissolve)
}

fn is_fade(store: &dyn PackageStore, draft: &Draft, cut: &Cut) -> bool {
    kind_of(store, draft, cut).is_some()
}

fn cuts_at(draft: &Draft, time: Micros) -> Vec<Cut> {
    if draft.materials.transitions.is_empty() {
        return Vec::new();
    }
    let mut cuts = Vec::new();
    for (track_index, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        let Some(cover) = track.segments.iter().position(|segment| {
            segment.visible && covers(segment.target.start.0, segment.target.duration.0, time.0)
        }) else {
            continue;
        };
        if let Some(cut) = cut_for(draft, track_index, cover, time.0) {
            cuts.push(cut);
        }
    }
    cuts
}

fn cut_for(draft: &Draft, track_index: usize, cover: usize, time: i64) -> Option<Cut> {
    let track = draft.tracks.get(track_index)?;
    let segment = track.segments.get(cover)?;
    if let Some(window) = window_from(draft, track_index, cover)
        && time >= window.start
        && time < window.end
        && time < window.cut
    {
        return window.at(track_index, time);
    }
    let previous = track.segments.iter().position(|other| {
        other.id != segment.id
            && other.visible
            && other.target.start.0.checked_add(other.target.duration.0)
                == Some(segment.target.start.0)
    })?;
    let window = window_from(draft, track_index, previous)?;
    if time >= window.start && time < window.end && time >= window.cut {
        return window.at(track_index, time);
    }
    None
}

/// When segment `place` of track `track` is first drawn: where the
/// transition into it starts, or else its own start.
pub(crate) fn first_drawn(draft: &Draft, track: usize, place: usize) -> Option<Micros> {
    let segments = &draft.tracks.get(track)?.segments;
    let start = segments.get(place)?.target.start;
    let into = segments
        .iter()
        .position(|other| {
            other.target.start.0.checked_add(other.target.duration.0) == Some(start.0)
        })
        .and_then(|previous| window_from(draft, track, previous))
        .filter(|window| window.incoming == place);
    Some(into.map_or(start, |window| Micros(window.start)))
}

/// When segment `place` of track `track` is drawn: its own time, and what
/// the transitions into it and out of it show of it past its ends.
pub(crate) fn drawn_span(draft: &Draft, track: usize, place: usize) -> Option<TimeRange> {
    let start = first_drawn(draft, track, place)?;
    let end = drawn_until(draft, track, place)?;
    Some(TimeRange::new(start.0, end.0.checked_sub(start.0)?))
}

/// Where segment `place` of track `track` stops being drawn: the end of the
/// transition out of it, or else its own end.
pub(crate) fn drawn_until(draft: &Draft, track: usize, place: usize) -> Option<Micros> {
    let target = &draft.tracks.get(track)?.segments.get(place)?.target;
    let end = target.start.0.checked_add(target.duration.0)?;
    let out = window_from(draft, track, place).map_or(end, |window| window.end);
    Some(Micros(out.max(end)))
}

struct Window {
    outgoing: usize,
    incoming: usize,
    cut: i64,
    start: i64,
    end: i64,
}

impl Window {
    fn at(self, track: usize, time: i64) -> Option<Cut> {
        let numer = u64::try_from(time.checked_sub(self.start)?).ok()?;
        let denom = u64::try_from(self.end.checked_sub(self.start)?).ok()?;
        if denom == 0 || numer >= denom {
            return None;
        }
        let outgoing_time = if time < self.cut {
            time
        } else {
            self.cut.checked_sub(1)?
        };
        // Before the cut the incoming clip holds its first frame, as the
        // outgoing one holds its last after it, so the picture runs on
        // across the cut instead of jumping back by the window's length.
        let incoming_time = time.max(self.cut);
        let cover = if time < self.cut {
            self.outgoing
        } else {
            self.incoming
        };
        Some(Cut {
            outgoing_track: track,
            outgoing_segment: self.outgoing,
            incoming_track: track,
            incoming_segment: self.incoming,
            cover_track: track,
            cover_segment: cover,
            outgoing_time: Micros(outgoing_time),
            incoming_time: Micros(incoming_time),
            numer,
            denom,
        })
    }
}

fn window_from(draft: &Draft, track_index: usize, outgoing_index: usize) -> Option<Window> {
    let track = draft.tracks.get(track_index)?;
    let outgoing = track.segments.get(outgoing_index)?;
    if !outgoing.visible {
        return None;
    }
    let transition = transition_on(draft, track_index, outgoing_index)?;
    let (left, right) = cutlass_model::blend_extents(transition.duration, transition.is_overlap)?;
    let out_len = outgoing.target.duration.0;
    if out_len <= 0 {
        return None;
    }
    let cut = outgoing.target.start.0.checked_add(out_len)?;
    let incoming = track.segments.iter().position(|other| {
        other.id != outgoing.id && other.visible && other.target.start.0 == cut
    })?;
    let in_len = track.segments.get(incoming)?.target.duration.0;
    if in_len <= 0 {
        return None;
    }
    let left = left.0.min(out_len).min(in_len);
    let right = right.0.min(in_len);
    if left == 0 && right == 0 {
        return None;
    }
    let start = cut.checked_sub(left)?;
    let end = cut.checked_add(right)?;
    if start >= end {
        return None;
    }
    Some(Window {
        outgoing: outgoing_index,
        incoming,
        cut,
        start,
        end,
    })
}

fn transition_on(
    draft: &Draft,
    track_index: usize,
    segment_index: usize,
) -> Option<&MaterialTransition> {
    let segment = draft.tracks.get(track_index)?.segments.get(segment_index)?;
    first_transition(draft, segment)
}

/// Whether a transition leads out of `segment`.
pub(crate) fn has_transition(draft: &Draft, segment: &Segment) -> bool {
    first_transition(draft, segment).is_some()
}

fn first_transition<'a>(draft: &'a Draft, segment: &Segment) -> Option<&'a MaterialTransition> {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Transition(transition)) => Some(transition),
            _ => None,
        })
}

fn covers(start: i64, duration: i64, time: i64) -> bool {
    if duration <= 0 {
        return false;
    }
    let Some(end) = start.checked_add(duration) else {
        return false;
    };
    time >= start && time < end
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use cutlass_codec::CodecId;
    use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
    use cutlass_decode::{CodecError, CodecParams, Decoder};
    use cutlass_effects::{PackageError, PackageStore, package::Located};
    use cutlass_engine::{DisplayQuarter, ReaderFactory};
    use cutlass_model::{
        Draft, MaterialColorConfig, MaterialDraft, MaterialTransition, MaterialVideo, Micros,
        Segment, TimeRange,
    };
    use cutlass_png::PngDecoder;
    use cutlass_renderer_software::SoftwareDevice;
    use cutlass_still::{StillDemux, StillProbe, still_limits};
    use cutlass_storage::ResourceId;

    use super::cuts_at;
    use crate::frame::{Snapshot, frame};
    use crate::media::OpenClips;

    fn two_colors(incoming_start: i64, incoming_len: i64, duration: i64, overlap: bool) -> Draft {
        let mut draft = Draft::empty("draft");
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "out".into(),
            is_color_clip: true,
            solid_color: "0xFFFF0000".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "in".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        let mut outgoing = Segment::new("out", "out", TimeRange::new(0, 100));
        outgoing.extra_material_refs.push("blend".into());
        draft.tracks[0].segments.push(outgoing);
        draft.tracks[0].segments.push(Segment::new(
            "in",
            "in",
            TimeRange::new(incoming_start, incoming_len),
        ));
        draft.materials.transitions.push(MaterialTransition {
            id: "blend".into(),
            effect_id: "transition-fade".to_owned(),
            duration: Micros(duration),
            is_overlap: overlap,
            ..MaterialTransition::default()
        });
        draft
    }

    #[test]
    fn a_non_overlap_window_ends_at_the_cut() {
        let draft = two_colors(100, 100, 10, false);
        let cut = &cuts_at(&draft, Micros(95))[0];
        assert_eq!(cut.numer, 5);
        assert_eq!(cut.denom, 10);
        assert_eq!(cut.outgoing_time, Micros(95));
        // The incoming clip holds its first frame until the cut.
        assert_eq!(cut.incoming_time, Micros(100));
        assert_eq!(cut.cover_segment, 0);
        assert!(cuts_at(&draft, Micros(89)).is_empty());
        assert!(cuts_at(&draft, Micros(100)).is_empty());
        assert!(cuts_at(&two_colors(100, 100, 0, false), Micros(95)).is_empty());
        assert!(cuts_at(&two_colors(100, 100, -1, true), Micros(95)).is_empty());
        assert!(cuts_at(&two_colors(110, 100, 10, false), Micros(95)).is_empty());
    }

    #[test]
    fn overlap_holds_each_side_at_the_cut_so_neither_jumps() {
        let draft = two_colors(100, 100, 10, true);
        let before = &cuts_at(&draft, Micros(99))[0];
        assert_eq!(before.outgoing_time, Micros(99));
        assert_eq!(before.incoming_time, Micros(100));
        assert_eq!((before.numer, before.denom), (4, 10));
        let after = &cuts_at(&draft, Micros(100))[0];
        assert_eq!(after.outgoing_time, Micros(99));
        assert_eq!(after.incoming_time, Micros(100));
        assert_eq!(after.cover_segment, 1);
        assert_eq!((after.numer, after.denom), (5, 10));
        assert!(cuts_at(&draft, Micros(105)).is_empty());
    }

    #[test]
    fn a_short_incoming_clip_shortens_the_window() {
        let draft = two_colors(100, 30, 50, false);
        let early = &cuts_at(&draft, Micros(70))[0];
        assert_eq!(early.incoming_time, Micros(100));
        assert_eq!(early.denom, 30);
        let late = &cuts_at(&draft, Micros(99))[0];
        assert_eq!(late.incoming_time, Micros(100));
        assert!(cuts_at(&draft, Micros(69)).is_empty());
    }

    #[test]
    fn a_built_in_transition_mixes_with_no_package_store() {
        let mut draft = palette(100, 100, 10, false);
        draft.materials.transitions[0].effect_id = "cutlass-dip-white".to_owned();
        assert_eq!(pixels(&draft, None, 95), [255, 255, 255, 255]);
        assert_eq!(pixels(&draft, None, 89), [255, 0, 0, 255]);
        // A dip stored before the catalog had ids is known by its name.
        draft.materials.transitions[0].effect_id = String::new();
        draft.materials.transitions[0].name = "Dip".to_owned();
        assert_eq!(pixels(&draft, None, 95), [0, 0, 0, 255]);
        draft.materials.transitions[0].name = "Dissolve".to_owned();
        let middle = pixels(&draft, None, 95);
        assert!(middle[0] > 100 && middle[2] > 100, "{middle:?}");
    }

    #[test]
    fn long_dips_and_dissolves_are_halfway_at_their_middle() {
        // Ten-second clips, a 3.1 s dip on the outgoing side of the cut.
        let mut draft = palette(100, 100, 31, false);
        for segment in &mut draft.tracks[0].segments {
            segment.target.start.0 *= 100_000;
            segment.target.duration.0 *= 100_000;
        }
        draft.materials.transitions[0].duration.0 *= 100_000;
        draft.materials.transitions[0].effect_id = "cutlass-dip".to_owned();
        assert_eq!(pixels(&draft, None, 8_450_000), [0, 0, 0, 255]);
        assert_eq!(pixels(&draft, None, 6_850_000), [255, 0, 0, 255]);
        let late = pixels(&draft, None, 9_999_999);
        assert!(late[2] > 250 && late[0] < 5, "{late:?}");
        assert_eq!(pixels(&draft, None, 10_000_000), [0, 0, 255, 255]);
        // A 5 s dissolve across the cut is half of each at the cut.
        draft.materials.transitions[0].effect_id = "cutlass-dissolve".to_owned();
        draft.materials.transitions[0].duration.0 = 5_000_000;
        draft.materials.transitions[0].is_overlap = true;
        let middle = pixels(&draft, None, 10_000_000);
        assert!(
            middle[0].abs_diff(128) <= 2 && middle[2].abs_diff(127) <= 2,
            "{middle:?}"
        );
        assert_eq!(pixels(&draft, None, 7_400_000), [255, 0, 0, 255]);
    }

    #[test]
    fn each_side_of_a_transition_keeps_its_own_mask() {
        // A red clip dissolving into a blue one cut to a circle.
        let mut draft = two_colors(100, 100, 10, true);
        draft.canvas_config.width = 32;
        draft.canvas_config.height = 32;
        draft.materials.transitions[0].effect_id = "cutlass-dissolve".to_owned();
        let mask = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
        draft
            .materials
            .common_mask
            .push(cutlass_model::RawMaterial {
                id: "round".into(),
                kind: cutlass_effects::MASK.to_owned(),
                fields: mask.to_fields(),
            });
        draft.tracks[0].segments[1]
            .extra_material_refs
            .push("round".into());
        let at = |time: i64, x: usize, y: usize| -> [u8; 4] {
            let mut device = SoftwareDevice::new();
            let rgba = frame(
                &Snapshot::new(&draft),
                Micros(time),
                &mut device,
                &ReaderFactory::new(),
                &mut OpenClips::new(),
                0,
            )
            .expect("frame")
            .rgba;
            let i = (y * 32 + x) * 4;
            [rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]]
        };
        // Before the cut (the red clip covers the time) and after it (the
        // blue one does): blue only inside its circle, and red, unmasked,
        // in the corner too.
        for time in [98, 101] {
            let (corner, middle) = (at(time, 0, 0), at(time, 16, 16));
            assert_eq!(corner[2], 0, "no blue past its mask at {time}: {corner:?}");
            assert!(
                corner[0] > 40,
                "the red clip is not cut by the blue's mask at {time}: {corner:?}"
            );
            assert!(
                middle[0] > 40 && middle[2] > 40,
                "both inside at {time}: {middle:?}"
            );
        }
        // On the GPU: the two sides arrive cut, and no mask is run over
        // the mix (the covering clip's would cut the other side).
        for time in [98, 101] {
            let layers = crate::frame::layers_in(
                &Snapshot::new(&draft),
                Micros(time),
                &mut SoftwareDevice::new(),
                &ReaderFactory::new(),
                &mut OpenClips::new(),
                0,
                None,
            )
            .expect("layers");
            let cuts = |layers: &crate::FrameLayers| {
                layers
                    .layers
                    .iter()
                    .filter(|layer| matches!(layer.source, crate::GpuSource::Cut(_)))
                    .count()
            };
            assert_eq!(cuts(&layers), 0, "no mask over the mix at {time}");
            let [layer] = &layers.layers[..] else {
                panic!("the mix alone at {time}: {:?}", layers.layers);
            };
            let crate::GpuSource::Transition {
                outgoing, incoming, ..
            } = &layer.source
            else {
                panic!("a transition at {time}: {layer:?}");
            };
            assert_eq!(cuts(outgoing), 0, "the red side is whole at {time}");
            assert_eq!(cuts(incoming), 1, "the blue side is cut at {time}");
        }
    }

    /// Two grey clips of a second each with a 0.8 s dissolve across their
    /// cut, and the clip at `graded` darkened by its Brightness slider.
    fn one_graded(graded: usize) -> Draft {
        let mut draft = palette(100, 100, 80, true);
        for segment in &mut draft.tracks[0].segments {
            segment.target.start.0 *= 10_000;
            segment.target.duration.0 *= 10_000;
        }
        draft.materials.transitions[0].duration.0 *= 10_000;
        draft.materials.transitions[0].effect_id = "cutlass-dissolve".to_owned();
        for color in &mut draft.materials.material_colors {
            color.solid_color = "0xFFC8C8C8".to_owned();
        }
        let brightness = cutlass_effects::AdjustKey::Brightness.keyframe();
        let segment = &mut draft.tracks[0].segments[graded];
        let start = segment.target.start;
        cutlass_model::put_key(segment, brightness, start, -1.0);
        draft
    }

    #[test]
    fn a_grade_stays_on_its_own_side_of_a_transition() {
        const PLAIN: u8 = 200;
        for graded in [0, 1] {
            let draft = one_graded(graded);
            let red = |time: i64| pixels(&draft, None, time)[0];
            // Away from the transition each clip has its own look.
            let dark = red(if graded == 0 { 100_000 } else { 1_900_000 });
            assert!(dark < PLAIN - 40, "the grade darkens: {dark}");
            assert_eq!(red(if graded == 0 { 1_900_000 } else { 100_000 }), PLAIN);
            // Through it the picture goes from one look to the other, a
            // step at a time, on both sides of the cut: the covering
            // clip's grade is not run over the other clip, and the other
            // clip's is not left out.
            let through: Vec<u8> = [
                650_000, 750_000, 850_000, 950_000, 999_999, 1_000_000, 1_050_000, 1_150_000,
                1_250_000, 1_350_000,
            ]
            .into_iter()
            .map(red)
            .collect();
            let (low, high) = (dark, PLAIN);
            assert!(
                through.iter().all(|value| *value > low && *value < high),
                "clip {graded} graded, between the two looks: {through:?} ({low}..{high})"
            );
            let rising = through.windows(2).all(|pair| pair[0] <= pair[1]);
            let falling = through.windows(2).all(|pair| pair[0] >= pair[1]);
            assert!(
                if graded == 0 { rising } else { falling },
                "clip {graded} graded, one way all through: {through:?}"
            );
            let step = through
                .windows(2)
                .map(|pair| pair[0].abs_diff(pair[1]))
                .max()
                .unwrap_or(0);
            assert!(
                step <= 12,
                "clip {graded} graded, no jump at the cut: {through:?}"
            );
            // Half of each at the cut.
            let middle = (u16::from(dark) + u16::from(PLAIN)) / 2;
            assert!(
                u16::from(red(1_000_000)).abs_diff(middle) <= 3,
                "clip {graded} graded: {through:?}"
            );
            // On the GPU the grade is a pass over its own side, and none
            // is run over the mix.
            for time in [800_000, 1_200_000] {
                let layers = crate::frame::layers_in(
                    &Snapshot::new(&draft),
                    Micros(time),
                    &mut SoftwareDevice::new(),
                    &ReaderFactory::new(),
                    &mut OpenClips::new(),
                    0,
                    None,
                )
                .expect("layers");
                let grades = |layers: &crate::FrameLayers| {
                    layers
                        .layers
                        .iter()
                        .filter(|layer| matches!(layer.source, crate::GpuSource::Colour { .. }))
                        .count()
                };
                let [layer] = &layers.layers[..] else {
                    panic!("the mix alone at {time}: {:?}", layers.layers);
                };
                let crate::GpuSource::Transition {
                    outgoing, incoming, ..
                } = &layer.source
                else {
                    panic!("a transition at {time}: {layer:?}");
                };
                assert_eq!(
                    (grades(outgoing), grades(incoming)),
                    if graded == 0 { (1, 0) } else { (0, 1) },
                    "clip {graded} graded, at {time}"
                );
            }
        }
    }

    #[test]
    fn an_ungraded_transition_is_built_as_before() {
        // Neither side has colour work: each is its picture and nothing
        // else, so the common case costs no extra pass.
        let mut draft = one_graded(0);
        draft.tracks[0].segments[0].common_keyframes.clear();
        draft.keyframe_graph_list.clear();
        for time in [800_000, 1_200_000] {
            let layers = crate::frame::layers_in(
                &Snapshot::new(&draft),
                Micros(time),
                &mut SoftwareDevice::new(),
                &ReaderFactory::new(),
                &mut OpenClips::new(),
                0,
                None,
            )
            .expect("layers");
            let [layer] = &layers.layers[..] else {
                panic!("the mix alone at {time}: {:?}", layers.layers);
            };
            let crate::GpuSource::Transition {
                outgoing, incoming, ..
            } = &layer.source
            else {
                panic!("a transition at {time}: {layer:?}");
            };
            assert_eq!((outgoing.layers.len(), incoming.layers.len()), (1, 1));
            assert_eq!(pixels(&draft, None, time)[0], 200);
        }
    }

    /// The colour of a side drawn from one colour clip, in a compound or
    /// not.
    fn colour(side: &crate::FrameLayers) -> Vec<u8> {
        side.layers
            .iter()
            .find_map(|layer| match &layer.source {
                crate::GpuSource::Rgba(picture) => Some(picture.rgba()[..4].to_vec()),
                crate::GpuSource::Nested(child) => Some(colour(child)),
                _ => None,
            })
            .expect("a colour")
    }

    #[test]
    fn a_missing_package_stays_a_hard_cut_and_a_fade_mixes() {
        let draft = palette(100, 100, 10, false);
        let before = draft.clone();
        assert_eq!(pixels(&draft, None, 95), [255, 0, 0, 255]);
        assert_eq!(pixels(&draft, None, 100), [0, 0, 255, 255]);
        assert_eq!(pixels(&draft, None, 89), [255, 0, 0, 255]);
        assert_eq!(draft, before);

        let mut hostile = palette(100, 100, 10, false);
        hostile.materials.transitions[0].effect_id = "../secret".to_owned();
        assert_eq!(pixels(&hostile, None, 95), [255, 0, 0, 255]);

        let store = publish("transition-fade");
        assert_eq!(pixels(&draft, Some(&store), 95), [128, 0, 128, 255]);
        assert_eq!(pixels(&draft, Some(&store), 100), [0, 0, 255, 255]);
        assert_eq!(draft, before);

        let overlap = palette(100, 100, 10, true);
        assert_eq!(pixels(&overlap, None, 100), [0, 0, 255, 255]);
        assert_eq!(pixels(&overlap, Some(&store), 100), [128, 0, 128, 255]);
        // 25.5 and 229.5, each within half a step.
        assert_eq!(pixels(&overlap, Some(&store), 104), [26, 0, 229, 255]);
        assert_eq!(pixels(&overlap, Some(&store), 105), [0, 0, 255, 255]);

        let gap = palette(110, 100, 10, false);
        assert_eq!(pixels(&gap, Some(&store), 95), [255, 0, 0, 255]);
        assert_eq!(
            pixels(&palette(100, 100, 0, false), Some(&store), 95),
            [255, 0, 0, 255]
        );
        assert_eq!(
            pixels(&palette(100, 100, -1, true), Some(&store), 95),
            [255, 0, 0, 255]
        );

        let mut other = palette(100, 100, 10, false);
        other.materials.transitions[0].effect_id = "other-pack".to_owned();
        let other_store = publish("other-pack");
        assert_eq!(pixels(&other, Some(&other_store), 95), [255, 0, 0, 255]);
    }

    #[test]
    fn a_fade_mixes_the_nested_picture() {
        let mut child = Draft::empty("child");
        child.canvas_config.width = 1;
        child.canvas_config.height = 1;
        child.materials.material_colors.push(MaterialColorConfig {
            id: "blue".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        child.tracks[0]
            .segments
            .push(Segment::new("blue", "blue", TimeRange::new(0, 100)));
        let mut draft = palette(100, 100, 10, false);
        draft.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut incoming = Segment::new("nest", "nest", TimeRange::new(100, 100));
        incoming.source_range = Some(TimeRange::new(0, 100));
        draft.tracks[0].segments[1] = incoming;
        let store = publish("transition-fade");
        assert_eq!(pixels(&draft, None, 95), [255, 0, 0, 255]);
        assert_eq!(pixels(&draft, Some(&store), 95), [128, 0, 128, 255]);
    }

    #[test]
    fn two_compound_clips_mix_on_the_gpu_on_either_side_of_the_cut() {
        // Two scenes, each a compound of one colour, joined by a dissolve.
        let scene = |id: &str, color: &str| {
            let mut child = Draft::empty(id);
            child.canvas_config.width = 4;
            child.canvas_config.height = 4;
            child.materials.material_colors.push(MaterialColorConfig {
                id: "ground".into(),
                is_color_clip: true,
                solid_color: color.to_owned(),
                ..MaterialColorConfig::default()
            });
            child.tracks[0]
                .segments
                .push(Segment::new("ground", "ground", TimeRange::new(0, 100)));
            MaterialDraft {
                id: id.into(),
                draft: Some(Box::new(child)),
                ..MaterialDraft::default()
            }
        };
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 4;
        draft.canvas_config.height = 4;
        draft.materials.drafts.push(scene("red", "0xFFFF0000"));
        draft.materials.drafts.push(scene("blue", "0xFF0000FF"));
        for (id, start) in [("red", 0), ("blue", 100)] {
            let mut segment = Segment::new(id, id, TimeRange::new(start, 100));
            segment.source_range = Some(TimeRange::new(0, 100));
            draft.tracks[0].segments.push(segment);
        }
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push("blend".into());
        draft.materials.transitions.push(MaterialTransition {
            id: "blend".into(),
            effect_id: "cutlass-dissolve".to_owned(),
            duration: Micros(10),
            is_overlap: true,
            ..MaterialTransition::default()
        });
        for time in [98, 101] {
            let layers = crate::frame::layers_in(
                &Snapshot::new(&draft),
                Micros(time),
                &mut SoftwareDevice::new(),
                &ReaderFactory::new(),
                &mut OpenClips::new(),
                0,
                None,
            )
            .expect("layers");
            let (outgoing, incoming) = layers
                .layers
                .iter()
                .find_map(|layer| match &layer.source {
                    crate::GpuSource::Transition {
                        outgoing, incoming, ..
                    } => Some((colour(outgoing), colour(incoming))),
                    _ => None,
                })
                .unwrap_or_else(|| panic!("no transition at {time}: {:?}", layers.layers));
            assert_eq!(outgoing, [255, 0, 0, 255], "the red scene at {time}");
            assert_eq!(incoming, [0, 0, 255, 255], "the blue scene at {time}");
        }
    }

    #[test]
    fn a_fade_mixes_a_still_with_the_incoming_color() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../engine/fixtures/pattern.png");
        assert_mixed_still(&path);
        let local = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/04-motion-graphics.png");
        if local.is_file() {
            assert_mixed_still(&local);
        }
    }

    fn assert_mixed_still(path: &Path) {
        let media = stills();
        let (width, height) = oriented(&media, path);
        let alone = Draft::empty("draft");
        let mut alone = alone;
        alone.canvas_config.width = i32::try_from(width).expect("width");
        alone.canvas_config.height = i32::try_from(height).expect("height");
        let mut video = MaterialVideo::new("still");
        video.path = path.display().to_string();
        alone.materials.videos.push(video);
        let mut segment = Segment::new("still", "still", TimeRange::new(0, 100));
        segment.source_range = Some(TimeRange::new(0, 100));
        alone.tracks[0].segments.push(segment);
        let still = draw(&alone, &media, None, 0);

        let mut draft = alone.clone();
        draft.materials.material_colors.push(MaterialColorConfig {
            id: "blue".into(),
            is_color_clip: true,
            solid_color: "0xFF0000FF".to_owned(),
            ..MaterialColorConfig::default()
        });
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push("blend".into());
        draft.tracks[0]
            .segments
            .push(Segment::new("in", "blue", TimeRange::new(100, 100)));
        draft.materials.transitions.push(MaterialTransition {
            id: "blend".into(),
            effect_id: "transition-fade".to_owned(),
            duration: Micros(10),
            ..MaterialTransition::default()
        });
        let before = draft.clone();
        assert_eq!(draw(&draft, &media, None, 95), still);
        let store = publish("transition-fade");
        assert_eq!(draw(&draft, &media, Some(&store), 95), mixed(&still));
        assert_eq!(draft, before);
    }

    #[test]
    fn a_built_in_transition_reaches_the_gpu_as_its_two_pictures() {
        let mut draft = two_colors(100, 100, 40, true);
        draft.canvas_config.width = 8;
        draft.canvas_config.height = 4;
        draft.materials.transitions[0].effect_id =
            cutlass_effects::TransitionKind::WipeLeft.effect_id();
        let media = ReaderFactory::new();
        let mut device = SoftwareDevice::new();
        let frame_layers = crate::frame::layers_in(
            &Snapshot::new(&draft),
            Micros(90),
            &mut device,
            &media,
            &mut OpenClips::new(),
            0,
            None,
        )
        .expect("layers");
        let moments: Vec<_> = frame_layers
            .layers
            .iter()
            .filter_map(|layer| match &layer.source {
                crate::GpuSource::Transition {
                    kind,
                    t,
                    outgoing,
                    incoming,
                } => Some((*kind, *t, colour(outgoing), colour(incoming))),
                _ => None,
            })
            .collect();
        assert_eq!(moments.len(), 1, "{moments:?}");
        let (kind, t, outgoing, incoming) = &moments[0];
        assert_eq!(*kind, cutlass_effects::TransitionKind::WipeLeft);
        assert!((t - 0.25).abs() < 1e-6, "{t}");
        assert_eq!(outgoing, &[255, 0, 0, 255]);
        assert_eq!(incoming, &[0, 0, 255, 255]);
        // The CPU frame mixes the same moment.
        let cpu = draw(&draft, &media, None, 90);
        let expected = cutlass_effects::mix_transition(
            cutlass_effects::TransitionKind::WipeLeft,
            &[255, 0, 0, 255].repeat(32),
            &[0, 0, 255, 255].repeat(32),
            8,
            4,
            0.25,
        )
        .expect("mix");
        assert_eq!(cpu, expected);
    }

    fn mixed(still: &[u8]) -> Vec<u8> {
        let blue = [0_u8, 0, 255, 255];
        still
            .chunks(4)
            .flat_map(|pixel| {
                (0..4).map(|channel| {
                    // Halfway, rounded to the nearest, as the dissolve rounds.
                    let value = u16::from(pixel[channel]) * 5 + u16::from(blue[channel]) * 5;
                    u8::try_from((value + 5) / 10).expect("byte")
                })
            })
            .collect()
    }

    fn draw(draft: &Draft, media: &ReaderFactory, store: Option<&Store>, time: i64) -> Vec<u8> {
        let mut device = SoftwareDevice::new();
        let mut clips = OpenClips::new();
        match store {
            Some(store) => frame(
                &Snapshot::with_packages(draft, store),
                Micros(time),
                &mut device,
                media,
                &mut clips,
                0,
            ),
            None => frame(
                &Snapshot::new(draft),
                Micros(time),
                &mut device,
                media,
                &mut clips,
                0,
            ),
        }
        .expect("frame")
        .rgba
    }

    fn oriented(media: &ReaderFactory, path: &Path) -> (u32, u32) {
        let info = media.probe(path).expect("probe");
        let width = info.width.expect("width");
        let height = info.height.expect("height");
        match info.display {
            DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (height, width),
            DisplayQuarter::Zero | DisplayQuarter::Half => (width, height),
        }
    }

    fn stills() -> ReaderFactory {
        let mut factory = ReaderFactory::new();
        factory.register_container(probe_still, open_still);
        factory.decoders_mut().register(CodecId::Png, open_png);
        factory
    }

    fn probe_still(header: &[u8]) -> ProbeResult {
        StillProbe.probe(header)
    }

    fn open_still(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        let file = File::open(path).map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?;
        let len = file
            .metadata()
            .map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?
            .len();
        Ok(Box::new(StillDemux::open(Input::random(
            file,
            len,
            still_limits(),
        ))?))
    }

    fn open_png(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
        Ok(Box::new(PngDecoder::open(params)?))
    }

    fn palette(incoming_start: i64, incoming_len: i64, duration: i64, overlap: bool) -> Draft {
        let mut draft = two_colors(incoming_start, incoming_len, duration, overlap);
        draft.canvas_config.width = 1;
        draft.canvas_config.height = 1;
        draft
    }

    fn pixels(draft: &Draft, store: Option<&Store>, time: i64) -> Vec<u8> {
        let mut device = SoftwareDevice::new();
        let media = ReaderFactory::new();
        let mut clips = OpenClips::new();
        let rgba = match store {
            Some(store) => frame(
                &Snapshot::with_packages(draft, store),
                Micros(time),
                &mut device,
                &media,
                &mut clips,
                0,
            ),
            None => frame(
                &Snapshot::new(draft),
                Micros(time),
                &mut device,
                &media,
                &mut clips,
                0,
            ),
        }
        .expect("frame")
        .rgba;
        assert_eq!(rgba.len(), 4);
        rgba
    }

    struct Store {
        files: BTreeMap<String, Located>,
        _temp: Temp,
    }

    struct Temp {
        path: PathBuf,
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn publish(id: &str) -> Store {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cutlass-eval-transition-{id}-{}-{n}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temp");
        let file = path.join(id);
        let bytes = b"fade";
        fs::write(&file, bytes).expect("package");
        let mut files = BTreeMap::new();
        files.insert(
            id.to_owned(),
            Located {
                path: file,
                size: u64::try_from(bytes.len()).expect("size"),
                checksum_hex: None,
            },
        );
        Store {
            files,
            _temp: Temp { path },
        }
    }

    impl PackageStore for Store {
        fn locate(&self, id: &ResourceId) -> Result<Located, PackageError> {
            self.files
                .get(id.as_str())
                .cloned()
                .ok_or_else(|| PackageError::Missing {
                    id: id.as_str().to_owned(),
                })
        }
    }
}
