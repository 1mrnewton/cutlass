//! Replace a clip's media and keep its edits: its place on the timeline,
//! speed, look, keys and effects stay; only the file it plays changes.

use cutlass_model::{
    Draft, FreezeInfo, MaterialAudio, MaterialId, MaterialRef, MaterialVideo, Micros, SegmentId,
    TimeRange, VideoStable,
};

use super::locate;
use super::{EditError, ensure_unlocked};
use crate::request::{ReplaceKeep, ReplaceScope};

/// Whether a material is a picture, and how long it plays; no length for a
/// still or a 3D model. `None` for a material that plays no file.
pub(super) fn medium(draft: &Draft, material_id: &MaterialId) -> Option<(bool, Option<Micros>)> {
    match draft.materials.get(material_id.as_str())? {
        MaterialRef::Video(video) if video.is_endless() => Some((true, None)),
        MaterialRef::Video(video) => Some((true, Some(video.duration))),
        MaterialRef::Audio(audio) => Some((false, Some(audio.duration))),
        _ => None,
    }
}

/// Point `segment_id` at `material_id`. A picture takes a picture and a
/// sound a sound. The new media must be as long as the part the clip
/// plays; the clip keeps its source start when the new media reaches that
/// far, and starts at the beginning otherwise. A 3D model reaches any
/// moment, so one in another's place starts where that one did. What the
/// clip's own copy of the old media was cropped, frozen, steadied and
/// enhanced to carries over as far as `keep` says.
pub fn replace_media(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    keep: ReplaceKeep,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &draft.tracks[track_index].segments[segment_index];
    let (was_picture, _) = medium(draft, &segment.material_id).ok_or(EditError::MissingMaterial)?;
    let (picture, length) = medium(draft, material_id).ok_or(EditError::MissingMaterial)?;
    if picture != was_picture {
        return Err(EditError::LaneKind);
    }
    if let Some(MaterialRef::Video(video)) = draft.materials.get(material_id.as_str()) {
        super::model3d::may_fill(segment, video)?;
    }
    let source = match (segment.source_range.clone(), length) {
        (Some(range), Some(length)) => {
            if range.duration.0 > length.0 {
                return Err(EditError::SourceBounds);
            }
            // A 3D model's clip may start before 0, and a file has nothing there.
            let start = if range.start.0 >= 0 && range.end().0 <= length.0 {
                range.start.0
            } else {
                0
            };
            Some(TimeRange::new(start, range.duration.0))
        }
        (Some(range), None)
            if super::model3d::is_model(draft, segment.material_id.as_str())
                && super::model3d::is_model(draft, material_id.as_str()) =>
        {
            Some(range)
        }
        (Some(range), None) => Some(TimeRange::new(0, range.duration.0)),
        (None, _) => None,
    };
    let edited = File::of(draft, &segment.material_id)
        .filter(|_| keep != ReplaceKeep::Nothing)
        .zip(File::of(draft, material_id))
        .and_then(|(old, new)| new.edited_as(&old, keep == ReplaceKeep::All))
        .map(|edited| {
            // The held frame moves with the clip's start, and is the first
            // one when the new media ends before it.
            let (was, now) = (&segment.source_range, &source);
            let moved = was
                .as_ref()
                .zip(now.as_ref())
                .map_or(0, |(was, now)| was.start.0 - now.start.0);
            let own = format!("{}:{}", segment_id.as_str(), material_id.as_str());
            edited.holding(moved, length).named(MaterialId::new(own))
        });
    let stored = match edited {
        Some(edited) => edited.store(draft),
        None => material_id.clone(),
    };
    if super::model3d::is_model(draft, material_id.as_str()) {
        super::model3d::leave_film(draft, segment_id);
    }
    let mut segment = draft.tracks[track_index].segments[segment_index].clone();
    segment.material_id = stored;
    segment.source_range = source;
    super::model3d::stand(draft, &mut segment);
    draft.tracks[track_index].segments[segment_index] = segment;
    Ok(())
}

/// A file on its own: a picture's or a sound's material as it was
/// imported.
#[derive(Clone)]
enum File {
    Picture(Box<MaterialVideo>),
    Sound(Box<MaterialAudio>),
}

impl File {
    fn of(draft: &Draft, material_id: &MaterialId) -> Option<Self> {
        match draft.materials.get(material_id.as_str())? {
            MaterialRef::Video(video) => Some(Self::Picture(Box::new(video.clone()))),
            MaterialRef::Audio(audio) => Some(Self::Sound(Box::new(audio.clone()))),
            _ => None,
        }
    }

    fn id(&self) -> &MaterialId {
        match self {
            Self::Picture(video) => &video.id,
            Self::Sound(audio) => &audio.id,
        }
    }

    /// Whether `self` and `other` are one file: a clip's own copy of a
    /// material has another id and the same path.
    fn same(&self, other: &Self) -> bool {
        let paths = match (self, other) {
            (Self::Picture(left), Self::Picture(right)) => (&left.path, &right.path),
            (Self::Sound(left), Self::Sound(right)) => (&left.path, &right.path),
            _ => return false,
        };
        self.id() == other.id() || (!paths.0.is_empty() && paths.0 == paths.1)
    }

    /// Whether it is a 3D model.
    fn is_model(&self) -> bool {
        matches!(self, Self::Picture(video) if video.is_model())
    }

    /// How long it plays; `None` for a still or a 3D model.
    fn length(&self) -> Option<Micros> {
        match self {
            Self::Picture(video) if video.is_endless() => None,
            Self::Picture(video) => Some(video.duration),
            Self::Sound(audio) => Some(audio.duration),
        }
    }

    /// `self` with what a clip's own copy `old` was cut to and frozen at,
    /// and, when `measured`, its steadying, reframing and enhancing, which
    /// the host is to work out again for this file. The crop is the one that
    /// shows the shape the old one showed, which on media of another shape
    /// is not the old crop's own fractions. What was worked out from the
    /// old file, such as its reversed copy, is not carried. `None` when
    /// `old` was changed in no such way.
    fn edited_as(&self, old: &Self, measured: bool) -> Option<Self> {
        let (Self::Picture(new), Self::Picture(old)) = (self, old) else {
            return None;
        };
        let size = |video: &MaterialVideo| (f64::from(video.width), f64::from(video.height));
        let mut made = new.clone();
        // A 3D model has no picture to crop, and its moments are not those
        // of a film, so nothing carries over between the two.
        if new.is_model() != old.is_model() {
            return None;
        }
        made.crop_ratio.clone_from(&old.crop_ratio);
        made.crop_scale = old.crop_scale;
        made.crop = super::crop::refit(old.crop, size(old), size(new));
        made.has_sound_separated = old.has_sound_separated;
        // A still is one frame already, and its range starts at 0. Nor is
        // there anything in it to steady, follow or fill in.
        if !new.is_still() {
            if measured {
                made.stable = old.stable.clone().map(|stable| VideoStable {
                    matrix_path: String::new(),
                    ..stable
                });
                made.video_algorithm.clone_from(&old.video_algorithm);
            }
            made.freeze = old.freeze.clone().map(|freeze| FreezeInfo {
                source_material_id: new.id.as_str().to_owned(),
                source_material_path: new.path.clone(),
                reverse_material_path: String::new(),
                ..freeze
            });
        }
        (made != *new).then_some(Self::Picture(made))
    }

    /// `self` with its held frame `moved` earlier, as the clip's start was,
    /// or the first frame when media `length` long has none there.
    fn holding(mut self, moved: i64, length: Option<Micros>) -> Self {
        if let Self::Picture(video) = &mut self
            && let Some(freeze) = &mut video.freeze
        {
            let held = freeze.timestamp.0.saturating_sub(moved);
            let inside = held >= 0 && length.is_none_or(|length| held < length.0);
            freeze.timestamp = Micros(if inside { held } else { 0 });
        }
        self
    }

    fn named(mut self, id: MaterialId) -> Self {
        match &mut self {
            Self::Picture(video) => video.id = id,
            Self::Sound(audio) => audio.id = id,
        }
        self
    }

    /// Store it in `draft`, under its own id or the next free one after
    /// it, and answer that id. One stored before is used again.
    fn store(self, draft: &mut Draft) -> MaterialId {
        let base = self.id().clone();
        let mut file = self;
        let mut n = 2;
        while let Some(taken) = draft.materials.get(file.id().as_str()) {
            let kept = match (&taken, &file) {
                (MaterialRef::Video(one), File::Picture(other)) => *one == other.as_ref(),
                (MaterialRef::Audio(one), File::Sound(other)) => *one == other.as_ref(),
                _ => false,
            };
            if kept {
                return file.id().clone();
            }
            file = file.named(MaterialId::new(format!("{}:{n}", base.as_str())));
            n += 1;
        }
        let id = file.id().clone();
        match file {
            Self::Picture(video) => draft.materials.videos.push(*video),
            Self::Sound(audio) => draft.materials.audios.push(*audio),
        }
        id
    }
}

/// The compound clips' drafts of `draft`. A closed template is not one.
fn insides(draft: &Draft) -> impl Iterator<Item = &Draft> {
    draft
        .materials
        .drafts
        .iter()
        .filter(|material| !material.template)
        .filter_map(|material| material.draft.as_deref())
}

/// The file the clip `segment_id` plays, on the timeline or inside a
/// compound clip.
fn file_played(draft: &Draft, segment_id: &SegmentId) -> Option<File> {
    if let Ok((track, index)) = locate(draft, segment_id) {
        return File::of(draft, &draft.tracks[track].segments[index].material_id);
    }
    insides(draft).find_map(|inside| file_played(inside, segment_id))
}

/// Play `material_id` in place of the file `segment_id` plays, in every
/// clip of `scope` that plays it, inside compound clips too. Each keeps
/// its place on the timeline and in the media, so no cut moves; the new
/// media must reach as far as each of them does.
pub fn replace_everywhere(
    draft: &mut Draft,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    scope: ReplaceScope,
) -> Result<(), EditError> {
    let new = File::of(draft, material_id).ok_or(EditError::MissingMaterial)?;
    let group = match scope {
        ReplaceScope::Project => None,
        ReplaceScope::Group => {
            let (track, index) = locate(draft, segment_id)?;
            let group = draft.tracks[track].segments[index].group_id.clone();
            if group.is_empty() {
                return Err(EditError::NoGroup {
                    clip: segment_id.clone(),
                });
            }
            Some(group)
        }
    };
    let old = match file_played(draft, segment_id) {
        Some(old) => old,
        None => {
            locate(draft, segment_id)?;
            return Err(EditError::MissingMaterial);
        }
    };
    if matches!(old, File::Picture(_)) != matches!(new, File::Picture(_)) {
        return Err(EditError::LaneKind);
    }
    swap(draft, &old, &new, group.as_deref())
}

/// Swap `old` for `new` in the clips of `draft`, only those of `group`
/// when one is named, and in the compounds those clips show.
fn swap(draft: &mut Draft, old: &File, new: &File, group: Option<&str>) -> Result<(), EditError> {
    let mut opened: Vec<MaterialId> = Vec::new();
    for track_index in 0..draft.tracks.len() {
        for index in 0..draft.tracks[track_index].segments.len() {
            let track = &draft.tracks[track_index];
            let segment = &track.segments[index];
            if group.is_some_and(|group| segment.group_id != group) {
                continue;
            }
            let Some(file) = File::of(draft, &segment.material_id) else {
                opened.push(segment.material_id.clone());
                continue;
            };
            if !file.same(old) {
                continue;
            }
            ensure_unlocked(track.attribute)?;
            if let File::Picture(video) = new {
                super::model3d::may_fill(segment, video)?;
            }
            let clip = segment.id.clone();
            let edited = new.edited_as(&file, true);
            let held = match &edited {
                Some(File::Picture(video)) => video.freeze.as_ref().map(|freeze| freeze.timestamp),
                _ => None,
            };
            let mut source = segment.source_range.clone();
            if let Some(length) = new.length() {
                // A 3D model's clip may start before 0, and a file has nothing
                // there.
                if let Some(range) = &mut source {
                    range.start = Micros(range.start.0.max(0));
                }
                let reach = held.or_else(|| source.as_ref().map(TimeRange::end));
                if let Some(reach) = reach.filter(|reach| reach.0 > length.0) {
                    return Err(EditError::ShortMedia {
                        clip,
                        reach,
                        length,
                    });
                }
            } else if let Some(range) = &mut source
                && !(new.is_model() && old.is_model())
            {
                range.start = Micros(0);
            }
            let stored = match edited {
                Some(edited) => {
                    let own = format!("{}:{}", clip.as_str(), new.id().as_str());
                    edited.named(MaterialId::new(own))
                }
                None => new.clone(),
            }
            .store(draft);
            if new.is_model() {
                super::model3d::leave_film(draft, &clip);
            }
            let mut segment = draft.tracks[track_index].segments[index].clone();
            segment.material_id = stored;
            segment.source_range = source;
            super::model3d::stand(draft, &mut segment);
            draft.tracks[track_index].segments[index] = segment;
        }
    }
    for material in &mut draft.materials.drafts {
        if material.template || (group.is_some() && !opened.contains(&material.id)) {
            continue;
        }
        if let Some(inside) = material.draft.as_deref_mut() {
            swap(inside, old, new, None)?;
        }
    }
    Ok(())
}

/// Point material `material_id` at the file stored at `path`, `width` by
/// `height` and `duration` long, as Link to media does for a file that
/// has moved. Every clip of the material then plays the new file where it
/// played the old one, so the file must reach as far as the furthest of
/// them does. A still has no length to reach. Other materials stay.
pub fn link_media(
    draft: &mut Draft,
    material_id: &MaterialId,
    path: &str,
    (width, height): (i32, i32),
    duration: Micros,
) -> Result<(), EditError> {
    if path.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    let (_, length) = medium(draft, material_id).ok_or(EditError::MissingMaterial)?;
    if length.is_some() {
        if duration.0 <= 0 {
            return Err(EditError::SourceBounds);
        }
        let reach = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .filter(|segment| &segment.material_id == material_id)
            .filter_map(|segment| segment.source_range.as_ref())
            .map(|range| range.end().0)
            .max()
            .unwrap_or(0);
        if reach > duration.0 {
            return Err(EditError::SourceBounds);
        }
    }
    if let Some(video) = draft
        .materials
        .videos
        .iter_mut()
        .find(|video| &video.id == material_id)
    {
        super::model3d::may_link(video, path)?;
        path.clone_into(&mut video.path);
        video.width = width;
        video.height = height;
        if length.is_some() {
            video.duration = duration;
        }
        // Another file is no longer what the photo library item was.
        video.library_modified = 0;
        // A reversed copy was made from the file that is gone.
        video.reverse_path.clear();
        video.reverse_intensifies_path.clear();
        // Nobody has said yet whether the new file has sound.
        video.no_sound = false;
    } else if let Some(audio) = draft
        .materials
        .audios
        .iter_mut()
        .find(|audio| &audio.id == material_id)
    {
        path.clone_into(&mut audio.path);
        audio.duration = duration;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, FreezeInfo, MaterialAudio, MaterialVideo, Micros, Segment, TimeRange, TrackAttribute,
    };

    use crate::edit::EditError;
    use crate::request::{ImportedMedium, ReplaceKeep, ReplaceScope, Request};
    use crate::session::Session;

    fn video(id: &str, kind: &str, length: i64) -> Request {
        let mut material = MaterialVideo::new(id);
        material.kind = kind.to_owned();
        material.duration = Micros(length);
        Request::Import {
            medium: ImportedMedium::Video(Box::new(material)),
        }
    }

    fn replace(material: &str) -> Request {
        Request::ReplaceMedia {
            segment_id: "a".into(),
            material_id: material.into(),
            keep: ReplaceKeep::All,
        }
    }

    fn session() -> Session {
        let mut draft = Draft::empty("D");
        let mut material = MaterialVideo::new("old");
        material.kind = "video".to_owned();
        material.duration = Micros(10_000_000);
        draft.materials.videos.push(material);
        let mut segment = Segment::new("a", "old", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(3_000_000, 2_000_000));
        segment.speed = 2.0;
        segment.volume = 0.5;
        draft.tracks[0].segments.push(segment);
        Session::open(draft)
    }

    #[test]
    fn a_replaced_clip_keeps_its_place_speed_and_source_start_in_one_step() {
        let mut session = session();
        session
            .apply(0, &[video("new", "video", 8_000_000), replace("new")])
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.material_id.as_str(), "new");
        assert_eq!(segment.target, TimeRange::new(0, 1_000_000));
        assert_eq!(
            segment.source_range,
            Some(TimeRange::new(3_000_000, 2_000_000))
        );
        assert_eq!((segment.speed, segment.volume), (2.0, 0.5));
        session.undo().unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].material_id.as_str(),
            "old"
        );
        assert!(session.draft().materials.videos.len() == 1);
    }

    /// Three copies of one file at their own times, one cropped, one inside
    /// a compound, and a clip of another file.
    fn copies() -> Session {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = false;
        for (id, path) in [("old", "old.mp4"), ("other", "other.mp4")] {
            let mut material = MaterialVideo::new(id);
            material.kind = "video".to_owned();
            material.path = path.to_owned();
            material.duration = Micros(10_000_000);
            draft.materials.videos.push(material);
        }
        let places = [("a", "old"), ("b", "old"), ("c", "old"), ("d", "other")];
        for (at, (id, material)) in (0_i64..).zip(places) {
            let mut segment = Segment::new(id, material, TimeRange::new(at * 1_000_000, 1_000_000));
            segment.source_range = Some(TimeRange::new(at * 500_000, 1_000_000));
            draft.tracks[0].segments.push(segment);
        }
        let mut session = Session::open(draft);
        let crop = cutlass_model::Crop {
            upper_right_x: 0.5,
            lower_right_x: 0.5,
            lower_left_y: 1.0,
            lower_right_y: 1.0,
            ..cutlass_model::Crop::default()
        };
        let requests = [
            Request::SetCrop {
                segment_id: "b".into(),
                crop,
            },
            Request::SetGroup {
                segment_ids: vec!["a".into(), "b".into()],
                group_id: "shot".to_owned(),
            },
            Request::CreateCompound {
                segment_ids: vec!["c".into()],
                segment_id: "nest".into(),
                material_id: "nest-m".into(),
            },
            video("new", "video", 8_000_000),
            video("short", "video", 1_400_000),
        ];
        session.apply(0, &requests).unwrap();
        session
    }

    fn everywhere(id: &str, material: &str, scope: ReplaceScope) -> Request {
        Request::ReplaceMediaEverywhere {
            segment_id: id.into(),
            material_id: material.into(),
            scope,
        }
    }

    /// `session` with clip `a` cropped, frozen at `held`, steadied, reframed
    /// and enhanced, and the media `new`, `short` and `png` imported.
    fn worked(held: i64) -> Session {
        let mut session = session();
        let crop = cutlass_model::Crop::window((1.0, 1.0), (2.0, 1.0), (0.0, 0.0)).unwrap();
        let segment_id: cutlass_model::SegmentId = "a".into();
        let requests = [
            Request::SetCrop {
                segment_id: segment_id.clone(),
                crop,
            },
            Request::SetFreeze {
                segment_id: segment_id.clone(),
                freeze: Some(FreezeInfo {
                    timestamp: Micros(held),
                    ..FreezeInfo::default()
                }),
            },
            Request::SetStable {
                segment_id: segment_id.clone(),
                level: 2,
            },
            Request::SetReframe {
                segment_id: segment_id.clone(),
                ratio: "9:16".to_owned(),
                stability: 2,
                speed: 2,
            },
            Request::SetEnhance {
                segment_id,
                level: 1,
            },
            video("new", "video", 8_000_000),
            video("middling", "video", 4_500_000),
            video("short", "video", 2_500_000),
            video("png", "photo", 3_000_000),
        ];
        session.apply(0, &requests).unwrap();
        session
    }

    fn shown(draft: &Draft) -> &MaterialVideo {
        let id = plays(draft, "a").0;
        let mut videos = draft.materials.videos.iter();
        videos.find(|video| video.id.as_str() == id).unwrap()
    }

    #[test]
    fn a_replaced_clip_keeps_its_crop_freeze_steadying_and_enhancing() {
        let mut session = worked(3_400_000);
        let before = session.draft().clone();
        let old = shown(&before).clone();
        assert!(old.stable.is_some() && old.reframe().is_some() && old.enhance().is_some());
        session.apply(1, &[replace("new")]).unwrap();
        let new = shown(session.draft());
        assert_eq!(new.duration, Micros(8_000_000), "it is the new media");
        assert_eq!(new.crop, old.crop);
        assert_eq!(new.stable, old.stable);
        assert_eq!(new.video_algorithm, old.video_algorithm);
        let freeze = new.freeze.as_ref().unwrap();
        assert_eq!(freeze.timestamp, Micros(3_400_000));
        assert_eq!(freeze.source_material_id, "new");
        // The library's own stays as it was imported.
        let library = session.draft().materials.videos.iter();
        let library: Vec<_> = library.filter(|video| video.id.as_str() == "new").collect();
        assert_eq!(library.len(), 1);
        assert_eq!(library[0].crop, cutlass_model::Crop::default());
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    /// A 720 by 1280 project whose clips `a` and `b` play one wide
    /// 1280 by 720 file, with media of other shapes in the library.
    fn tall_project() -> Session {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = false;
        draft.canvas_config.width = 720;
        draft.canvas_config.height = 1280;
        let sizes = [
            ("wide", 1280, 720),
            ("tall", 720, 1280),
            ("squarer", 1440, 1080),
            ("larger", 2560, 1440),
        ];
        for (id, width, height) in sizes {
            let mut material = MaterialVideo::new(id);
            material.kind = "video".to_owned();
            material.path = format!("{id}.mp4");
            material.duration = Micros(10_000_000);
            (material.width, material.height) = (width, height);
            draft.materials.videos.push(material);
        }
        for (at, id) in [(0, "a"), (1_000_000, "b")] {
            let mut segment = Segment::new(id, "wide", TimeRange::new(at, 1_000_000));
            segment.source_range = Some(TimeRange::new(0, 1_000_000));
            draft.tracks[0].segments.push(segment);
        }
        Session::open(draft)
    }

    fn fill(id: &str, focus: Option<[f64; 2]>) -> Request {
        Request::SetFit {
            segment_id: id.into(),
            fit: crate::request::CanvasFit::Fill,
            focus: focus.map(crate::request::FitFocus::At),
        }
    }

    /// The left, top, right and bottom of the crop clip `id` is drawn with.
    fn crop_of(draft: &Draft, id: &str) -> [f64; 4] {
        let material = plays_id(draft, id);
        let mut videos = draft.materials.videos.iter();
        let crop = videos.find(|video| video.id == material).unwrap().crop;
        [
            crop.upper_left_x,
            crop.upper_left_y,
            crop.lower_right_x,
            crop.lower_right_y,
        ]
    }

    fn plays_id(draft: &Draft, id: &str) -> cutlass_model::MaterialId {
        let mut segments = draft.tracks[0].segments.iter();
        let segment = segments.find(|segment| segment.id.as_str() == id).unwrap();
        segment.material_id.clone()
    }

    fn close(got: [f64; 4], want: [f64; 4]) {
        for (got_edge, want_edge) in got.iter().zip(want) {
            assert!(
                (got_edge - want_edge).abs() < 1e-9,
                "{got:?} is not {want:?}"
            );
        }
    }

    #[test]
    fn a_clip_that_filled_the_canvas_fills_it_with_media_of_another_shape() {
        for (media, focus) in [
            ("tall", None),
            ("squarer", None),
            ("squarer", Some([0.1, 0.5])),
            ("squarer", Some([0.7, 0.5])),
        ] {
            let replace = Request::ReplaceMedia {
                segment_id: "a".into(),
                material_id: media.into(),
                keep: ReplaceKeep::All,
            };
            // Filled as wide footage, then replaced.
            let mut session = tall_project();
            session.apply(0, &[fill("a", focus)]).unwrap();
            let wide = crop_of(session.draft(), "a");
            assert!(wide[2] - wide[0] < 0.32, "a third of its width: {wide:?}");
            session.apply(1, &[replace]).unwrap();
            let replaced = crop_of(session.draft(), "a");
            // Replaced plain, then filled about the point the old fill had
            // in its middle: the same framing.
            let middle = [f64::midpoint(wide[0], wide[2]), 0.5];
            let mut filled = tall_project();
            let plain = Request::ReplaceMedia {
                segment_id: "a".into(),
                material_id: media.into(),
                keep: ReplaceKeep::Nothing,
            };
            filled.apply(0, &[plain, fill("a", Some(middle))]).unwrap();
            let want = crop_of(filled.draft(), "a");
            close(replaced, want);
            // What shows has the canvas's shape, 720 by 1280, so no bars.
            let video = session.draft().materials.videos.iter();
            let video = video.filter(|video| video.path == format!("{media}.mp4"));
            let (width, height) = video
                .map(|video| (video.width, video.height))
                .next()
                .unwrap();
            let shape = (replaced[2] - replaced[0]) * f64::from(width)
                / ((replaced[3] - replaced[1]) * f64::from(height));
            assert!((shape - 720.0 / 1280.0).abs() < 1e-9, "{media}: {shape}");
            if media == "tall" {
                close(replaced, [0.0, 0.0, 1.0, 1.0]);
            }
            // The same swap in every clip frames each the same way.
            let mut session = tall_project();
            session.apply(0, &[fill("a", focus)]).unwrap();
            let everywhere = everywhere("a", media, ReplaceScope::Project);
            session.apply(1, &[everywhere]).unwrap();
            close(crop_of(session.draft(), "a"), want);
            assert_eq!(plays_id(session.draft(), "b").as_str(), media);
        }
    }

    #[test]
    fn media_of_the_same_shape_takes_the_crop_as_it_is_and_a_closer_crop_stays_as_close() {
        let replace = |media: &str| Request::ReplaceMedia {
            segment_id: "a".into(),
            material_id: media.into(),
            keep: ReplaceKeep::All,
        };
        // The same shape at another size: the very same fractions.
        let mut session = tall_project();
        session.apply(0, &[fill("a", Some([0.3, 0.5]))]).unwrap();
        let before = crop_of(session.draft(), "a");
        session.apply(1, &[replace("larger")]).unwrap();
        assert_eq!(crop_of(session.draft(), "a"), before);

        // The middle half of the wide picture, each way: a wide window
        // half as large as the tall picture has room for, in its middle.
        let mut session = tall_project();
        let half = cutlass_model::Crop {
            upper_left_x: 0.3,
            upper_left_y: 0.25,
            upper_right_x: 0.8,
            upper_right_y: 0.25,
            lower_left_x: 0.3,
            lower_left_y: 0.75,
            lower_right_x: 0.8,
            lower_right_y: 0.75,
        };
        let crop = Request::SetCrop {
            segment_id: "a".into(),
            crop: half,
        };
        session.apply(0, &[crop]).unwrap();
        session.apply(1, &[replace("tall")]).unwrap();
        let down = 0.5 * (720.0 / 1280.0) / (1280.0 / 720.0);
        close(
            crop_of(session.draft(), "a"),
            [0.3, 0.5 - down / 2.0, 0.8, 0.5 + down / 2.0],
        );
        // One undo step brings the old media and its crop back.
        session.undo().unwrap();
        assert_eq!(crop_of(session.draft(), "a"), [0.3, 0.25, 0.8, 0.75]);
    }

    #[test]
    fn a_held_frame_moves_with_a_start_the_new_media_does_not_reach() {
        let cases = [
            ("short", 3_400_000, 400_000),
            ("middling", 3_400_000, 400_000),
            ("short", 5_000_000, 2_000_000),
        ];
        for (media, held, now) in cases {
            let mut session = worked(held);
            session.apply(1, &[replace(media)]).unwrap();
            assert_eq!(plays(session.draft(), "a").1.start, Micros(0));
            let freeze = shown(session.draft()).freeze.as_ref().unwrap();
            assert_eq!(freeze.timestamp, Micros(now), "{media}");
        }
    }

    #[test]
    fn a_still_in_its_place_keeps_the_crop_alone() {
        let mut session = worked(3_400_000);
        let old = shown(session.draft()).clone();
        session.apply(1, &[replace("png")]).unwrap();
        let new = shown(session.draft());
        assert!(new.is_still());
        assert_eq!(new.crop, old.crop);
        assert_eq!(
            (&new.freeze, &new.stable, &new.video_algorithm),
            (&None, &None, &None)
        );
    }

    #[test]
    fn a_plain_replace_takes_the_media_as_it_is() {
        let mut session = worked(3_400_000);
        let plain = Request::ReplaceMedia {
            segment_id: "a".into(),
            material_id: "new".into(),
            keep: ReplaceKeep::Nothing,
        };
        session.apply(1, &[plain]).unwrap();
        assert_eq!(plays(session.draft(), "a").0, "new");
    }

    #[test]
    fn a_host_that_measures_only_when_asked_keeps_the_crop_and_freeze_alone() {
        let mut session = worked(3_400_000);
        let old = shown(session.draft()).clone();
        assert!(old.stable.is_some() && old.reframe().is_some() && old.enhance().is_some());
        let framing = Request::ReplaceMedia {
            segment_id: "a".into(),
            material_id: "new".into(),
            keep: ReplaceKeep::Framing,
        };
        session.apply(1, &[framing]).unwrap();
        let new = shown(session.draft());
        assert_eq!(new.duration, Micros(8_000_000), "it is the new media");
        assert_eq!(new.crop, old.crop);
        assert_eq!(new.freeze.as_ref().unwrap().timestamp, Micros(3_400_000));
        // Nothing says the new file is steadied, reframed or enhanced: no
        // camera path, subject or enhanced copy of it was ever made.
        assert_eq!((&new.stable, &new.video_algorithm), (&None, &None));
        assert!(new.reframe().is_none() && new.enhance().is_none());
        // It is what a request names: all is what one says by default.
        let said = |keep: &str| -> Request {
            let keep = if keep.is_empty() {
                String::new()
            } else {
                format!(r#","keep":"{keep}""#)
            };
            serde_json::from_str(&format!(
                r#"{{"op":"replace_media","segment_id":"a","material_id":"new"{keep}}}"#
            ))
            .unwrap()
        };
        let keeps = [
            ("", ReplaceKeep::All),
            ("all", ReplaceKeep::All),
            ("framing", ReplaceKeep::Framing),
            ("nothing", ReplaceKeep::Nothing),
        ];
        for (word, keep) in keeps {
            let wanted = Request::ReplaceMedia {
                segment_id: "a".into(),
                material_id: "new".into(),
                keep,
            };
            assert_eq!(said(word), wanted, "{word}");
        }
    }

    #[test]
    fn every_copy_keeps_its_steadying_and_enhancing() {
        let mut session = copies();
        let steady = Request::SetStable {
            segment_id: "b".into(),
            level: 3,
        };
        let enhance = Request::SetEnhance {
            segment_id: "b".into(),
            level: 1,
        };
        session.apply(1, &[steady, enhance]).unwrap();
        session
            .apply(2, &[everywhere("a", "new", ReplaceScope::Project)])
            .unwrap();
        let id = plays(session.draft(), "b").0;
        let mut videos = session.draft().materials.videos.iter();
        let video = videos.find(|video| video.id.as_str() == id).unwrap();
        assert_eq!(video.stable.as_ref().map(|stable| stable.level), Some(3));
        assert!(video.enhance().is_some());
        assert_eq!(plays(session.draft(), "a").0, "new");
    }

    /// The path-or-id of what clip `id` of `draft` plays, and from where.
    fn plays(draft: &Draft, id: &str) -> (String, TimeRange) {
        let segment = draft.tracks[0]
            .segments
            .iter()
            .find(|segment| segment.id.as_str() == id)
            .unwrap();
        (
            segment.material_id.as_str().to_owned(),
            segment.source_range.clone().unwrap(),
        )
    }

    #[test]
    fn footage_is_swapped_in_every_copy_and_no_cut_moves() {
        let mut session = copies();
        let before = session.draft().clone();
        session
            .apply(1, &[everywhere("a", "new", ReplaceScope::Project)])
            .unwrap();
        let draft = session.draft();
        let at = |start: i64| TimeRange::new(start, 1_000_000);
        assert_eq!(plays(draft, "a"), ("new".to_owned(), at(0)));
        assert_eq!(plays(draft, "b"), ("b:new".to_owned(), at(500_000)));
        assert_eq!(plays(draft, "d"), ("other".to_owned(), at(1_500_000)));
        let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
        assert_eq!(plays(inside, "c"), ("new".to_owned(), at(1_000_000)));
        assert!(inside.materials.get("new").is_some());
        // The cropped copy keeps its crop.
        let crop_of = |draft: &Draft, id: &str| {
            let find = draft.materials.videos.iter().find(|v| v.id.as_str() == id);
            find.unwrap().crop
        };
        let was = plays(&before, "b").0;
        assert_eq!(crop_of(draft, "b:new"), crop_of(&before, &was));
        let times = |draft: &Draft| -> Vec<TimeRange> {
            let row = draft.tracks[0].segments.iter();
            row.map(|segment| segment.target.clone()).collect()
        };
        assert_eq!(times(draft), times(&before));
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
        // A clip inside the compound names the file just as well.
        session
            .apply(3, &[everywhere("c", "new", ReplaceScope::Project)])
            .unwrap();
        assert_eq!(plays(session.draft(), "a").0, "new");
    }

    #[test]
    fn a_frozen_copy_stays_frozen_on_a_video_and_not_on_a_still() {
        let mut session = copies();
        let freeze = Request::SetFreeze {
            segment_id: "a".into(),
            freeze: Some(FreezeInfo {
                timestamp: Micros(700_000),
                ..FreezeInfo::default()
            }),
        };
        session.apply(1, &[freeze]).unwrap();
        for (revision, material, held) in [(2, "new", Some(Micros(700_000))), (3, "png", None)] {
            let png = video("png", "image", 3_000_000);
            let swap = everywhere("a", material, ReplaceScope::Project);
            let requests = if material == "png" {
                vec![png, swap]
            } else {
                vec![swap]
            };
            session.apply(revision, &requests).unwrap();
            let id = plays(session.draft(), "a").0;
            let videos = &session.draft().materials.videos;
            let shown = videos.iter().find(|video| video.id.as_str() == id).unwrap();
            let kept = shown.freeze.as_ref().map(|freeze| freeze.timestamp);
            assert_eq!(kept, held, "{material}");
        }
    }

    #[test]
    fn a_group_scope_stays_in_the_group() {
        let mut session = copies();
        session
            .apply(1, &[everywhere("b", "new", ReplaceScope::Group)])
            .unwrap();
        let draft = session.draft();
        assert_eq!(plays(draft, "a").0, "new");
        assert_eq!(plays(draft, "b").0, "b:new");
        let inside = draft.materials.drafts[0].draft.as_deref().unwrap();
        assert_eq!(plays(inside, "c").0, "old");
        let error = session.apply(2, &[everywhere("d", "new", ReplaceScope::Group)]);
        assert_eq!(error.unwrap_err(), EditError::NoGroup { clip: "d".into() });
    }

    #[test]
    fn media_too_short_for_one_copy_changes_none() {
        let mut session = copies();
        let before = session.draft().clone();
        let error = session.apply(1, &[everywhere("a", "short", ReplaceScope::Project)]);
        assert_eq!(
            error.unwrap_err(),
            EditError::ShortMedia {
                clip: "b".into(),
                reach: Micros(1_500_000),
                length: Micros(1_400_000),
            }
        );
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn an_image_still_is_as_long_as_it_needs_to_be() {
        let mut session = session();
        // A PNG reads as an image, with the short mapping length stored.
        session
            .apply(0, &[video("png", "image", 3_000_000), replace("png")])
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.material_id.as_str(), "png");
        assert_eq!(segment.source_range, Some(TimeRange::new(0, 2_000_000)));
    }

    #[test]
    fn shorter_media_starts_at_its_beginning_and_too_short_media_is_refused() {
        let mut session = session();
        session
            .apply(0, &[video("short", "video", 4_000_000), replace("short")])
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].source_range,
            Some(TimeRange::new(0, 2_000_000))
        );
        let refused = session.apply(1, &[video("tiny", "video", 1_000_000), replace("tiny")]);
        assert_eq!(refused.unwrap_err(), EditError::SourceBounds);
        // A photo is as long as it needs to be.
        session
            .apply(1, &[video("still", "photo", 0), replace("still")])
            .unwrap();
        assert_eq!(
            session.draft().tracks[0].segments[0].source_range,
            Some(TimeRange::new(0, 2_000_000))
        );
    }

    #[test]
    fn a_picture_takes_no_sound_and_a_locked_track_is_refused() {
        let mut session = session();
        let sound = Request::Import {
            medium: ImportedMedium::Audio(Box::new(MaterialAudio {
                id: "tone".into(),
                kind: "music".to_owned(),
                duration: Micros(9_000_000),
                ..MaterialAudio::default()
            })),
        };
        assert_eq!(
            session.apply(0, &[sound, replace("tone")]).unwrap_err(),
            EditError::LaneKind
        );
        assert_eq!(
            session.apply(0, &[replace("missing")]).unwrap_err(),
            EditError::MissingMaterial
        );
        let mut draft = session.draft().clone();
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        let mut locked = Session::open(draft);
        assert_eq!(
            locked
                .apply(0, &[video("new", "video", 8_000_000), replace("new")])
                .unwrap_err(),
            EditError::LockedTrack
        );
    }

    #[test]
    fn a_material_linked_to_another_file_is_no_longer_the_library_items() {
        let mut draft = session().draft().clone();
        draft.materials.videos[0].library_id = "item".to_owned();
        draft.materials.videos[0].library_modified = 1_000;
        let mut session = Session::open(draft);
        let link = Request::LinkMedia {
            material_id: "old".into(),
            path: "Resources/moved.mp4".to_owned(),
            width: 1280,
            height: 720,
            duration: Micros(5_000_000),
        };
        session.apply(0, &[link]).unwrap();
        assert_eq!(session.draft().materials.videos[0].library_modified, 0);
    }

    #[test]
    fn a_material_is_linked_to_a_file_that_reaches_as_far_as_its_clips() {
        let mut session = session();
        let link = |path: &str, length: i64| Request::LinkMedia {
            material_id: "old".into(),
            path: path.to_owned(),
            width: 1280,
            height: 720,
            duration: Micros(length),
        };
        let before = session.draft().clone();
        // The clip plays up to five seconds in: a file that long will do.
        session
            .apply(0, &[link("Resources/moved.mp4", 5_000_000)])
            .unwrap();
        let draft = session.draft();
        let video = &draft.materials.videos[0];
        assert_eq!(video.path, "Resources/moved.mp4");
        assert_eq!((video.width, video.height), (1280, 720));
        assert_eq!(video.duration, Micros(5_000_000));
        // The clip is as it was: only the file under it changed.
        assert_eq!(draft.tracks[0].segments, before.tracks[0].segments);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);

        // A shorter file, no path, and a material that is not there.
        for (request, error) in [
            (link("short.mp4", 4_999_999), EditError::SourceBounds),
            (link("empty.mp4", 0), EditError::SourceBounds),
            (link("", 9_000_000), EditError::MissingMaterial),
            (
                Request::LinkMedia {
                    material_id: "nowhere".into(),
                    path: "a.mp4".to_owned(),
                    width: 1,
                    height: 1,
                    duration: Micros(9_000_000),
                },
                EditError::MissingMaterial,
            ),
        ] {
            assert_eq!(session.apply(2, &[request]).unwrap_err(), error);
            assert_eq!(session.draft(), &before);
        }

        // A still has no length, and a sound takes the new length.
        let mut draft = before.clone();
        draft.materials.videos[0].kind = "photo".to_owned();
        draft.materials.videos[0].reverse_path = "back.mp4".to_owned();
        draft.materials.audios.push(MaterialAudio {
            id: "tone".into(),
            duration: Micros(1_000_000),
            ..MaterialAudio::default()
        });
        let mut stills = Session::open(draft);
        stills
            .apply(
                0,
                &[
                    link("still.png", 0),
                    Request::LinkMedia {
                        material_id: "tone".into(),
                        path: "tone.m4a".to_owned(),
                        width: 0,
                        height: 0,
                        duration: Micros(2_000_000),
                    },
                ],
            )
            .unwrap();
        let materials = &stills.draft().materials;
        assert_eq!(materials.videos[0].path, "still.png");
        assert_eq!(materials.videos[0].duration, Micros(10_000_000));
        assert_eq!(materials.videos[0].reverse_path, "");
        assert_eq!(materials.audios[0].path, "tone.m4a");
        assert_eq!(materials.audios[0].duration, Micros(2_000_000));
    }
}
