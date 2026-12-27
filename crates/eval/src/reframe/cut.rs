//! The draft as Auto reframe cuts it: each reframed clip with its window at
//! a time as its own crop.
//!
//! A clip's masks, colour masks and cut-out are measured over what shows of
//! it, which they read from its stored crop. A reframed clip is drawn
//! through its window instead, so whatever measures one reads this draft.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cutlass_effects::{COLOR_MASK, MASK, SELECTION};
use cutlass_model::{
    Crop, Draft, DraftId, MaterialId, MaterialRef, Micros, Segment, SegmentId, TrackAttribute,
};

use super::{Reframed, window_at};
use crate::media::OpenClips;

/// A copy of a draft, kept for its revision, whose reframed clips have
/// their windows as crops. The copy is made only when a clip needs it.
#[derive(Default)]
pub(crate) struct Cut {
    kept: Option<(DraftId, u64, Draft)>,
}

impl Cut {
    /// `draft` at `revision` with each clip of `windows` cut to its window:
    /// `draft` itself when there are none.
    pub(crate) fn of<'a>(
        &'a mut self,
        draft: &'a Draft,
        revision: u64,
        windows: Vec<(SegmentId, Crop)>,
    ) -> &'a Draft {
        if windows.is_empty() {
            self.kept = None;
            return draft;
        }
        let kept = self
            .kept
            .take()
            .filter(|(id, at, _)| (id, *at) == (&draft.id, revision));
        let (_, _, copy) = self
            .kept
            .insert(kept.unwrap_or_else(|| (draft.id.clone(), revision, draft.clone())));
        for (clip, window) in windows {
            cut_to(copy, &clip, window);
        }
        copy
    }
}

/// Give `clip` a video of its own in `draft`, cropped to `window`.
fn cut_to(draft: &mut Draft, clip: &SegmentId, window: Crop) {
    let Some(segment) = draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
        .find(|segment| &segment.id == clip)
    else {
        return;
    };
    let own = MaterialId::new(format!("{}:window", clip.as_str()));
    let videos = &mut draft.materials.videos;
    if segment.material_id != own {
        let Some(video) = videos.iter().find(|video| video.id == segment.material_id) else {
            return;
        };
        let mut video = video.clone();
        video.id = own.clone();
        videos.push(video);
        segment.material_id = own.clone();
    }
    if let Some(video) = videos.iter_mut().find(|video| video.id == own) {
        video.crop = window;
    }
}

/// Whether any clip of `draft` can be reframed.
fn reframes_any(draft: &Draft) -> bool {
    draft
        .materials
        .videos
        .iter()
        .any(|video| video.reframe().is_some())
}

/// Whether something of `segment`'s own is measured over what shows of it.
fn measured(draft: &Draft, segment: &Segment) -> bool {
    segment.move_blur > 0.0
        || segment.extra_material_refs.iter().any(|id| {
            matches!(
                draft.materials.get(id.as_str()),
                Some(MaterialRef::Other(raw))
                    if [MASK, COLOR_MASK, SELECTION].contains(&raw.kind.as_str())
            )
        })
}

/// The window of each reframed clip drawn at `time` that has something
/// measured over it. A clip of `partners`, drawn at another time by a
/// transition, has its window then.
pub(crate) fn windows_at(
    clips: &mut OpenClips,
    draft: &Draft,
    time: Micros,
    partners: &[(usize, usize, Micros)],
    canvas: (u32, u32),
) -> Vec<(SegmentId, Crop)> {
    if !reframes_any(draft) {
        return Vec::new();
    }
    let mut windows = Vec::new();
    for (row, track) in draft.tracks.iter().enumerate() {
        if track.attribute.contains(TrackAttribute::HIDE) {
            continue;
        }
        for (place, segment) in track.segments.iter().enumerate() {
            let at = partners
                .iter()
                .find(|partner| (partner.0, partner.1) == (row, place))
                .map_or(time, |partner| partner.2);
            let target = &segment.target;
            let drawn = at != time || (target.start.0..target.end().0).contains(&time.0);
            if drawn
                && measured(draft, segment)
                && let Some(window) = super::crop_at(clips, draft, segment, at, canvas)
            {
                windows.push((segment.id.clone(), window));
            }
        }
    }
    windows
}

/// The open draft as Auto reframe cuts it, for a host that shows a clip's
/// masks and cut-out over the preview or takes a click on it.
#[derive(Default)]
pub struct CutDraft {
    root: Option<PathBuf>,
    plans: HashMap<SegmentId, Arc<Reframed>>,
    cut: Cut,
}

impl CutDraft {
    /// `draft` at `revision` with clip `clip` cropped to the window it is
    /// drawn through at `time`: `draft` itself when the clip is not
    /// reframed or has no track in project folder `root` yet.
    pub fn at<'a>(
        &'a mut self,
        draft: &'a Draft,
        revision: u64,
        root: Option<&Path>,
        clip: &SegmentId,
        time: Micros,
    ) -> &'a Draft {
        if self.root.as_deref() != root {
            *self = Self {
                root: root.map(Path::to_path_buf),
                ..Self::default()
            };
        }
        // A track may have landed since.
        self.plans.retain(|_, plan| !plan.middles.is_empty());
        let window = root.filter(|_| reframes_any(draft)).and_then(|root| {
            let canvas = (
                u32::try_from(draft.canvas_config.width).ok()?,
                u32::try_from(draft.canvas_config.height).ok()?,
            );
            let segment = draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| &segment.id == clip)?;
            window_at(&mut self.plans, root, draft, segment, time, canvas)
        });
        let windows = window.map(|window| (clip.clone(), window));
        self.cut.of(draft, revision, windows.into_iter().collect())
    }
}
