//! Reusable titles keep the actual clip, separate from the style shelf.
//! Insertion uses the clipboard planner so overlap, graph ownership and
//! undo follow the same rules as a pasted title.

use std::collections::HashMap;
use std::sync::Arc;

use cutlass_model::{
    Draft, KeyframeGraph, MaterialId, Materials, Micros, Segment, SegmentId, TimeMarkItem, TrackId,
    TrackType,
};
use cutlass_session::Request;
use serde::{Deserialize, Serialize};

use crate::{ClipboardMiss, CopiedClip, copy_clips, free_row, paste_requests};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TitleClip {
    version: u32,
    segment: Segment,
    materials: Materials,
    graphs: Vec<KeyframeGraph>,
    marks: Vec<(Micros, String)>,
}

impl TitleClip {
    pub fn capture(draft: &Draft, id: &SegmentId) -> Result<Self, ClipboardMiss> {
        let mut clip = copy_clips(draft, std::slice::from_ref(id))?
            .pop()
            .ok_or(ClipboardMiss::Empty)?;
        clip.segment.group_id.clear();
        clip.segment.target.start = Micros(0);
        let result = Self {
            version: 1,
            segment: clip.segment,
            materials: Arc::unwrap_or_clone(clip.materials),
            graphs: clip.graphs,
            marks: clip.marks.into_iter().map(|m| (m.start, m.color)).collect(),
        };
        result.validate()?;
        Ok(result)
    }

    fn validate(&self) -> Result<(), ClipboardMiss> {
        if self.version != 1
            || self.duration().0 <= 0
            || !self
                .materials
                .texts
                .iter()
                .any(|t| t.id == self.segment.material_id)
            || self
                .segment
                .common_keyframes
                .iter()
                .flat_map(|g| &g.keyframe_list)
                .any(|k| !k.graph_id.is_empty() && !self.graphs.iter().any(|g| g.id == k.graph_id))
        {
            return Err(ClipboardMiss::Empty);
        }
        Ok(())
    }

    #[must_use]
    pub fn duration(&self) -> Micros {
        self.segment.target.duration
    }

    #[must_use]
    pub fn key_count(&self) -> usize {
        self.segment
            .common_keyframes
            .iter()
            .map(|g| g.keyframe_list.len())
            .sum()
    }

    /// Scale from the stored times on each insertion. Never accumulate
    /// rounding errors by stretching an already stretched copy.
    fn fit(&mut self, duration: Micros) -> Result<(), ClipboardMiss> {
        let original = self.duration();
        if duration == original {
            return Ok(());
        }
        if duration.0 <= 0 {
            return Err(ClipboardMiss::Empty);
        }
        let scale = |t: Micros| {
            let product = i128::from(t.0) * i128::from(duration.0);
            let divisor = i128::from(original.0);
            let scaled = (product + product.signum() * (divisor / 2)) / divisor;
            i64::try_from(scaled)
                .map(Micros)
                .map_err(|_| ClipboardMiss::Empty)
        };
        for group in &mut self.segment.common_keyframes {
            let mut offsets = HashMap::new();
            for k in &mut group.keyframe_list {
                let offset = scale(k.time_offset)?;
                if offsets
                    .insert(offset.0, k.time_offset)
                    .is_some_and(|prev| prev != k.time_offset)
                {
                    return Err(ClipboardMiss::Empty);
                }
                k.time_offset = offset;
            }
        }
        for animation in self
            .materials
            .material_animations
            .iter_mut()
            .flat_map(|m| &mut m.animations)
        {
            animation.start = scale(animation.start)?;
            animation.duration = animation.duration.map(scale).transpose()?;
        }
        for (time, _) in &mut self.marks {
            *time = scale(*time)?;
        }
        self.segment.target.duration = duration;
        Ok(())
    }

    pub fn insert(
        &self,
        draft: &Draft,
        at: Micros,
        duration: Micros,
        fresh: &mut dyn FnMut(&str) -> String,
    ) -> Result<(Vec<Request>, SegmentId), ClipboardMiss> {
        self.place(
            draft,
            at,
            duration,
            free_row(draft, TrackType::Text, at, duration),
            fresh,
        )
    }

    /// Use the destination selected by the same gesture as the drop preview.
    /// An absent row always opens a new text lane.
    pub fn place(
        &self,
        draft: &Draft,
        at: Micros,
        duration: Micros,
        row: Option<TrackId>,
        fresh: &mut dyn FnMut(&str) -> String,
    ) -> Result<(Vec<Request>, SegmentId), ClipboardMiss> {
        self.validate()?;
        if let Some(id) = &row
            && !draft.tracks.iter().any(|t| {
                &t.id == id
                    && t.kind == TrackType::Text
                    && !t.attribute.contains(cutlass_model::TrackAttribute::LOCK)
            })
        {
            return Err(ClipboardMiss::Empty);
        }
        let mut clip = self.clone();
        clip.fit(duration)?;
        // A library item has no home row or shared material in the destination.
        let mut refs = HashMap::new();
        for id in clip
            .segment
            .extra_material_refs
            .iter_mut()
            .chain([&mut clip.segment.material_id])
        {
            if let Some(new) = refs.get(id) {
                *id = MaterialId::clone(new);
                continue;
            }
            let mut new = MaterialId::new(fresh("material"));
            if clip.materials.get(new.as_str()).is_some() {
                new = MaterialId::new(format!("{}-{}", new.as_str(), fresh("material")));
            }
            if !clip.materials.copy_as(id.as_str(), &new) {
                return Err(ClipboardMiss::Empty);
            }
            refs.insert(id.clone(), new.clone());
            *id = new;
        }
        clip.materials
            .retain(|id| refs.values().any(|new| new.as_str() == id));
        for group in &mut clip.segment.common_keyframes {
            if let Some(id) = refs.get(&group.material_id) {
                group.material_id = id.clone();
            }
            for key in &mut group.keyframe_list {
                if !key.id.is_empty() {
                    key.id = fresh("key");
                }
            }
        }
        let copy = CopiedClip {
            track_id: row.unwrap_or_else(|| TrackId::new(fresh("track"))),
            kind: TrackType::Text,
            above: None,
            below: None,
            offset: Micros(0),
            segment: clip.segment,
            materials: Arc::new(clip.materials),
            graphs: clip.graphs,
            beats: Vec::new(),
            marks: clip
                .marks
                .into_iter()
                .map(|(t, c)| TimeMarkItem::point(t, c))
                .collect(),
        };
        let (requests, mut ids) = paste_requests(draft, &[copy], at, fresh)?;
        Ok((requests, ids.pop().ok_or(ClipboardMiss::Empty)?))
    }
}
