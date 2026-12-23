//! The project a run starts from, and what the next edit may name in it.

use cutlass_model::{
    Draft, MaterialAudio, MaterialId, MaterialVideo, MetaType, Micros, SegmentId, TimeRange, Track,
    TrackId, TrackType,
};

use crate::rng::Rng;

/// A new project with three movies, a photo, a sticker and two sounds in
/// its library, and nothing on the timeline.
pub fn start() -> Draft {
    let mut draft = Draft::empty("random");
    draft.name = "Random".to_owned();
    let mut video = |id: &str, kind: MetaType, seconds: i64, sound: bool| {
        let mut video = MaterialVideo::new(id);
        video.kind = kind.as_str().to_owned();
        video.path = format!("/nowhere/{id}.mp4");
        video.width = 1920;
        video.height = 1080;
        video.duration = Micros(seconds * 1_000_000);
        video.has_audio = sound;
        draft.materials.videos.push(video);
    };
    video("long", MetaType::Video, 60, true);
    video("short", MetaType::Video, 3, true);
    video("silent", MetaType::Video, 7, false);
    video("photo", MetaType::Photo, 3, false);
    video("sticker", MetaType::Sticker, 3, false);
    for (id, seconds) in [("song", 90), ("click", 1)] {
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new(id),
            path: format!("/nowhere/{id}.wav"),
            duration: Micros(seconds * 1_000_000),
            ..MaterialAudio::default()
        });
    }
    draft
}

/// A clip as the generator needs to know it.
#[derive(Clone)]
pub struct Clip {
    pub id: SegmentId,
    pub track: TrackId,
    pub kind: TrackType,
    pub span: TimeRange,
    pub material: MaterialId,
}

pub struct World<'a> {
    pub rng: &'a mut Rng,
    pub draft: &'a Draft,
    pub clips: Vec<Clip>,
    pub made: &'a mut u64,
}

impl<'a> World<'a> {
    pub fn new(rng: &'a mut Rng, draft: &'a Draft, made: &'a mut u64) -> Self {
        let clips = draft
            .tracks
            .iter()
            .flat_map(|track| {
                track.segments.iter().map(|segment| Clip {
                    id: segment.id.clone(),
                    track: track.id.clone(),
                    kind: track.kind.clone(),
                    span: segment.target.clone(),
                    material: segment.material_id.clone(),
                })
            })
            .collect();
        Self {
            rng,
            draft,
            clips,
            made,
        }
    }

    /// A new id, and now and then one already used.
    pub fn fresh(&mut self, prefix: &str) -> String {
        if self.rng.chance(2)
            && let Some(clip) = self.rng.pick(&self.clips)
        {
            return if prefix == "mat" {
                clip.material.as_str().to_owned()
            } else {
                clip.id.as_str().to_owned()
            };
        }
        *self.made += 1;
        format!("{prefix}-{}", self.made)
    }

    pub fn new_clip(&mut self) -> SegmentId {
        SegmentId::new(self.fresh("clip"))
    }

    pub fn new_material(&mut self) -> MaterialId {
        MaterialId::new(self.fresh("mat"))
    }

    /// Any clip, or one that is not there.
    pub fn clip(&mut self) -> Clip {
        self.clip_of(&[])
    }

    /// A clip on a lane of one of `kinds` when there is one, mostly.
    pub fn clip_of(&mut self, kinds: &[TrackType]) -> Clip {
        if !self.rng.chance(4) {
            let fits: Vec<Clip> = self
                .clips
                .iter()
                .filter(|clip| kinds.contains(&clip.kind))
                .cloned()
                .collect();
            if let Some(clip) = self.rng.pick(&fits) {
                return clip.clone();
            }
        }
        self.rng.pick(&self.clips).cloned().unwrap_or_else(|| Clip {
            id: SegmentId::new("nobody"),
            track: TrackId::new("nowhere"),
            kind: TrackType::Video,
            span: TimeRange::new(0, 1_000_000),
            material: MaterialId::new("nothing"),
        })
    }

    /// From none to `most` clips, each once unless luck is bad.
    pub fn several(&mut self, most: usize) -> Vec<SegmentId> {
        let count = self.rng.below(most + 1);
        let mut ids: Vec<SegmentId> = Vec::new();
        for _ in 0..count {
            let id = self.clip().id;
            if !ids.contains(&id) || self.rng.chance(3) {
                ids.push(id);
            }
        }
        ids
    }

    /// A lane of `kind`: one that is there, or the id of a new one.
    pub fn lane(&mut self, kind: &TrackType) -> TrackId {
        let same: Vec<&Track> = self
            .draft
            .tracks
            .iter()
            .filter(|track| track.kind == *kind)
            .collect();
        if self.rng.chance(80)
            && let Some(track) = self.rng.pick(&same)
        {
            return track.id.clone();
        }
        if self.rng.chance(10)
            && let Some(track) = self.rng.pick(&self.draft.tracks)
        {
            return track.id.clone();
        }
        TrackId::new(self.fresh("lane"))
    }

    pub fn any_lane(&mut self) -> TrackId {
        self.rng
            .pick(&self.draft.tracks)
            .map_or_else(|| TrackId::new("nowhere"), |track| track.id.clone())
    }

    /// The end of the last clip, at least a second.
    pub fn end(&self) -> i64 {
        self.draft.duration.0.max(1_000_000)
    }

    /// A time a person would aim at: a clip's edge, or anywhere up to a
    /// little past the end.
    pub fn moment(&mut self) -> Micros {
        if self.rng.chance(35)
            && let Some(clip) = self.rng.pick(&self.clips)
        {
            return if self.rng.flip() {
                clip.span.start
            } else {
                clip.span.end()
            };
        }
        let end = self.end().saturating_add(3_000_000);
        self.rng.time(0, end)
    }

    /// A time inside `clip`, on the timeline.
    pub fn inside(&mut self, clip: &Clip) -> Micros {
        self.rng.time(clip.span.start.0, clip.span.end().0)
    }

    /// A time from the start of `clip`.
    pub fn offset(&mut self, clip: &Clip) -> Micros {
        // On a key it has, as often as not.
        let keys: Vec<Micros> = self
            .draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == clip.id)
            .map(cutlass_model::key_offsets)
            .unwrap_or_default();
        if self.rng.flip()
            && let Some(key) = self.rng.pick(&keys)
        {
            return *key;
        }
        self.rng.time(0, clip.span.duration.0)
    }

    pub fn length(&mut self) -> Micros {
        self.rng.time(1, 6_000_000)
    }

    pub fn color(&mut self) -> String {
        self.rng
            .one(&[
                "#ffffff", "#000000", "#ff8800", "#12ab9f", "", "red", "#ggg",
            ])
            .to_owned()
    }

    pub fn library(&mut self) -> MaterialId {
        let videos: Vec<&MaterialId> = self
            .draft
            .materials
            .videos
            .iter()
            .map(|video| &video.id)
            .collect();
        let audios: Vec<&MaterialId> = self
            .draft
            .materials
            .audios
            .iter()
            .map(|audio| &audio.id)
            .collect();
        let from = if self.rng.chance(70) { videos } else { audios };
        self.rng
            .pick(&from)
            .map_or_else(|| MaterialId::new("nothing"), |id| (*id).clone())
    }
}
