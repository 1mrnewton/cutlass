//! A cut multi-camera clip taken apart into plain clips: each cut becomes
//! the piece of the camera it showed, and the sound kept under them goes on
//! a row of its own in as few clips as it takes.
//!
//! The clips play what the cuts played, so anything that cannot be carried
//! over exactly is refused with the reason, and nothing changes.

use std::collections::{BTreeMap, HashMap, HashSet};

use cutlass_model::{
    CommonKeyframeGroup, Crop, Draft, MaterialAudio, MaterialAudioFade, MaterialDraft, MaterialId,
    MaterialRef, Materials, Micros, Segment, SegmentId, TimeRange, Track, TrackAttribute, TrackId,
    TrackType, VOLUME_KEY,
};

use super::multicam::{cameras, clip_copies, find_cut, hand_all_on};
use super::nest::{end, ensure_apart};
use super::speed::curve_points;
use super::{EditError, ensure_unlocked, locate, seconds};

/// Times that differ by no more than this are one time, rounded twice.
const ROUNDED: i64 = 2;
/// Two pictures whose shapes differ by less than this share fill the same
/// box, such as 854 by 480 beside 1920 by 1080.
const SAME_SHAPE: f64 = 1e-3;

/// Why a multi-camera clip was not made plain clips.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FlattenError {
    /// The clip plays on a speed curve.
    Curve { clip: SegmentId },
    /// The clip plays backwards.
    Backward { clip: SegmentId },
    /// The cut and the angle's clip both change its pitch another way.
    Pitch { cut: SegmentId, clip: SegmentId },
    /// The cut and the angle's clip each have a look of their own.
    TwoLooks { cut: SegmentId, clip: SegmentId },
    /// The cut and the angle's clip both have volume keys, or both fade.
    TwoVolumes { cut: SegmentId, clip: SegmentId },
    /// A row inside is no angle's.
    ExtraRow { row: String },
    /// The inside's canvas has another shape than the project's, or a
    /// colour, and the angle's picture does not cover it.
    Canvas { clip: SegmentId },
    /// The look of the cut is laid on a picture of another shape than the
    /// inside's canvas.
    Shape { cut: SegmentId, clip: SegmentId },
    /// An animation, an effect or a matte runs over the whole of the clip,
    /// which would be several clips or a part.
    Whole { clip: SegmentId },
    /// A fade of the clip would be cut through.
    Fade { clip: SegmentId },
    /// The angle has a gap at `at`, which the magnetic main row would close.
    Gap { at: Micros },
    /// The transition at `at` would not play over the same two pictures for
    /// the same time.
    Transition { at: Micros },
    /// None of the cuts shows anything.
    Nothing,
    /// The sound kept is that of a compound clip with pictures.
    CompoundSound { clip: SegmentId },
    /// No row was named for the sound.
    NoSoundRow,
    /// The sound's row is muted and the clip's is not, or the other way.
    Muted { row: TrackId },
}

impl From<FlattenError> for EditError {
    fn from(error: FlattenError) -> Self {
        Self::Flatten(error)
    }
}

impl std::fmt::Display for FlattenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Curve { clip } => write!(
                f,
                "clip \"{clip}\" plays on a speed curve, which cannot be shared out between plain clips; give it a steady speed first"
            ),
            Self::Backward { clip } => write!(
                f,
                "clip \"{clip}\" plays backwards; turn that off first, and reverse the plain clips after"
            ),
            Self::Pitch { cut, clip } => write!(
                f,
                "\"{cut}\" and the angle's clip \"{clip}\" both change the speed, one with the pitch and one without; make them the same"
            ),
            Self::TwoLooks { cut, clip } => write!(
                f,
                "\"{cut}\" and the angle's clip \"{clip}\" each have a look of their own, such as a position, a crop or an effect, and one clip can not hold both; clear one of them"
            ),
            Self::TwoVolumes { cut, clip } => write!(
                f,
                "\"{cut}\" and the angle's clip \"{clip}\" both have volume keys, or both fade; clear one of them"
            ),
            Self::ExtraRow { row } => write!(
                f,
                "there is a row inside, \"{row}\", that is not one of the angles; open the clip and take it out, or use ungroup"
            ),
            Self::Canvas { clip } => write!(
                f,
                "the cameras are on a canvas of another shape or colour than the project's, and the angle's clip \"{clip}\" does not cover it, so it would be drawn another size"
            ),
            Self::Shape { cut, clip } => write!(
                f,
                "\"{cut}\" has a crop, mask, effect or other look laid over the whole canvas, and the angle's clip \"{clip}\" has another shape, so it would not look the same; clear it first"
            ),
            Self::Whole { clip } => write!(
                f,
                "an animation, effect or matte runs over the whole of clip \"{clip}\", which would become several clips or a part of it; take it off first"
            ),
            Self::Fade { clip } => write!(
                f,
                "a fade of clip \"{clip}\" would be cut through; take the fade off first"
            ),
            Self::Gap { at } => write!(
                f,
                "the angle shown has nothing at {} ({} s), and the main track would close the gap and move what comes after; show another angle there, or turn the main track magnet off",
                at.0,
                seconds(*at)
            ),
            Self::Transition { at } => write!(
                f,
                "the transition at {} ({} s) would not play the same between plain clips; take it off first, or show an angle that has footage all through it",
                at.0,
                seconds(*at)
            ),
            Self::Nothing => f.write_str("none of the cuts shows any footage"),
            Self::CompoundSound { clip } => write!(
                f,
                "the sound kept is that of \"{clip}\", a compound clip with pictures, which cannot go on a sound track; keep another angle's sound, or let the sound follow the picture"
            ),
            Self::NoSoundRow => f.write_str(
                "the sound kept under the cuts needs a track; name one in sound_track_id",
            ),
            Self::Muted { row } => write!(
                f,
                "track \"{row}\" is muted and the clip's own is not, or the other way around, so the sound would change"
            ),
        }
    }
}

/// One cut of the run, and how it plays its inside.
struct Cut {
    clip: Segment,
    speed: f64,
    /// The inside time it starts at, and ends at.
    from: i64,
    to: i64,
}

impl Cut {
    fn of(draft: &Draft, clip: &Segment) -> Result<Self, EditError> {
        let speed = steady_speed(draft, clip)?;
        if clip.plays_backward(&draft.materials) {
            return Err(FlattenError::Backward {
                clip: clip.id.clone(),
            }
            .into());
        }
        let from = clip.source_range.as_ref().map_or(0, |s| s.start.0);
        Ok(Self {
            speed,
            from,
            to: from.saturating_add(scaled(clip.target.duration.0, speed)),
            clip: clip.clone(),
        })
    }

    fn start(&self) -> i64 {
        self.clip.target.start.0
    }

    fn end(&self) -> i64 {
        end(&self.clip.target)
    }

    /// When the inside time `time` plays on the timeline.
    fn plays(&self, time: i64) -> i64 {
        let at = self
            .start()
            .saturating_add(scaled(time.saturating_sub(self.from), 1.0 / self.speed));
        if at.saturating_sub(self.start()).saturating_abs() <= ROUNDED {
            self.start()
        } else if at.saturating_sub(self.end()).saturating_abs() <= ROUNDED {
            self.end()
        } else {
            at
        }
    }

    /// The parts of `row` it plays, in time order.
    fn spans<'a>(&self, row: &'a Track) -> Vec<Span<'a>> {
        let mut spans: Vec<Span<'a>> = row
            .segments
            .iter()
            .filter_map(|child| {
                let (from, to) = (
                    child.target.start.0.max(self.from),
                    end(&child.target).min(self.to),
                );
                let (start, end) = (self.plays(from), self.plays(to));
                (from < to && start < end).then_some(Span {
                    child,
                    from,
                    start,
                    end,
                })
            })
            .collect();
        spans.sort_by_key(|span| span.start);
        spans
    }
}

/// The part of the angle's clip `child` one cut plays: from the inside time
/// `from`, over `start` to `end` on the timeline.
#[derive(Clone, Copy)]
struct Span<'a> {
    child: &'a Segment,
    from: i64,
    start: i64,
    end: i64,
}

impl Span<'_> {
    fn target(&self) -> TimeRange {
        TimeRange::new(self.start, self.end - self.start)
    }

    /// What it plays of the child's media, at `speed` times the child's own
    /// `own`.
    fn source(&self, speed: f64, own: f64) -> Option<TimeRange> {
        let source = self.child.source_range.as_ref()?;
        let start = source.start.0.saturating_add(scaled(
            self.from.saturating_sub(self.child.target.start.0),
            own,
        ));
        // Never past what the child played, by a rounded microsecond.
        let length = scaled(self.end - self.start, speed * own)
            .min(end(source).saturating_sub(start))
            .max(1);
        Some(TimeRange::new(start, length))
    }

    /// Whether it is all of the child, at the child's speed.
    fn is_whole(&self, cut: &Cut) -> bool {
        (cut.speed - 1.0).abs() <= 1e-9
            && self.from == self.child.target.start.0
            && self.end - self.start == self.child.target.duration.0
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn scaled(micros: i64, by: f64) -> i64 {
    (micros as f64 * by).round() as i64
}

/// The one speed `segment` plays at, or a refusal when it has a curve.
fn steady_speed(draft: &Draft, segment: &Segment) -> Result<f64, EditError> {
    let kept =
        segment
            .extra_material_refs
            .iter()
            .find_map(|id| match draft.materials.get(id.as_str()) {
                Some(MaterialRef::Speed(speed)) => Some(speed),
                _ => None,
            });
    let speed = kept.map_or(segment.speed, |kept| kept.speed);
    if curve_points(draft, segment).is_some() || !speed.is_finite() || speed <= 0.0 {
        return Err(FlattenError::Curve {
            clip: segment.id.clone(),
        }
        .into());
    }
    Ok(speed)
}

/// What a material a clip points at does to it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    /// Nothing drawn or heard, or carried over by itself.
    Aside,
    /// The same change to every frame.
    Still,
    /// A change that runs over the clip's length.
    Whole,
}

fn part(materials: &Materials, id: &MaterialId) -> Part {
    let has = |pool: &[cutlass_model::RawMaterial]| pool.iter().any(|item| &item.id == id);
    match materials.get(id.as_str()) {
        None | Some(MaterialRef::Speed(_) | MaterialRef::Fade(_) | MaterialRef::Transition(_)) => {
            Part::Aside
        }
        Some(MaterialRef::Animations(row)) if row.animations.is_empty() => Part::Aside,
        Some(MaterialRef::Canvas(canvas)) => {
            let blank = canvas.color.is_empty()
                && canvas.image.is_empty()
                && canvas.album_image.is_empty()
                && canvas.pattern.is_none()
                && canvas.blur == 0.0;
            if blank { Part::Aside } else { Part::Still }
        }
        Some(MaterialRef::Effect(_) | MaterialRef::Hsl(_) | MaterialRef::Color(_)) => Part::Still,
        Some(MaterialRef::Other(_)) => {
            if [
                &materials.beats,
                &materials.time_marks,
                &materials.placeholder_infos,
                &materials.sound_channel_mappings,
                &materials.vocal_separations,
                &materials.loudnesses,
                &materials.audio_track_indexes,
            ]
            .into_iter()
            .any(|pool| has(pool))
            {
                Part::Aside
            } else if [
                &materials.common_mask,
                &materials.chromas,
                &materials.color_curves,
                &materials.hsl_curves,
                &materials.primary_color_wheels,
                &materials.log_color_wheels,
                &materials.realtime_denoises,
                &materials.manual_deformations,
                &materials.manual_beautys,
                &materials.green_screens,
                &materials.video_shadows,
                &materials.video_strokes,
                &materials.video_radius,
            ]
            .into_iter()
            .any(|pool| has(pool))
            {
                Part::Still
            } else {
                Part::Whole
            }
        }
        Some(_) => Part::Whole,
    }
}

pub(super) fn is_volume(group: &CommonKeyframeGroup) -> bool {
    [VOLUME_KEY, "volume"].contains(&group.property_type.as_str())
}

/// What sets a clip's picture apart from its plain footage.
struct Look {
    /// The materials that change it.
    refs: Vec<MaterialId>,
    /// One of them runs over the clip's length.
    whole: bool,
    /// It has a backdrop, which shows where the clip has no footage too.
    backdrop: bool,
    /// A crop, an edge, an effect: it depends on the picture's own shape.
    shaped: bool,
    /// A place, a size, a turn, an opacity, or keys of any.
    posed: bool,
}

impl Look {
    fn of(draft: &Draft, segment: &Segment, crop: Option<Crop>) -> Self {
        let refs: Vec<MaterialId> = segment
            .extra_material_refs
            .iter()
            .filter(|id| part(&draft.materials, id) != Part::Aside)
            .cloned()
            .collect();
        let bare = Segment::new("", "", TimeRange::new(0, 1));
        let mut pose = segment.clip.clone();
        pose.rest.clear();
        Self {
            whole: (refs.iter()).any(|id| part(&draft.materials, id) == Part::Whole),
            backdrop: refs.iter().any(|id| {
                matches!(
                    draft.materials.get(id.as_str()),
                    Some(MaterialRef::Canvas(_))
                )
            }),
            shaped: !refs.is_empty()
                || crop.is_some()
                || segment.edge.is_some()
                || segment.matte.is_some()
                || segment.move_blur != 0.0,
            posed: pose != bare.clip
                || (segment.uniform_scale.on && segment.uniform_scale.value != 1.0)
                || segment
                    .common_keyframes
                    .iter()
                    .any(|group| !is_volume(group))
                || !segment.keyframe_refs.is_empty(),
            refs,
        }
    }

    fn any(&self) -> bool {
        self.shaped || self.posed
    }
}

/// A crop that takes something off, or `None`.
fn real_crop(crop: Crop) -> Option<Crop> {
    let whole = Crop {
        upper_right_x: 1.0,
        lower_left_y: 1.0,
        lower_right_x: 1.0,
        lower_right_y: 1.0,
        ..Crop::default()
    };
    (crop != Crop::default() && crop != whole).then_some(crop)
}

/// Whether a picture of `a`'s shape fills a box of `b`'s.
fn same_shape(a: (i32, i32), b: (i32, i32)) -> bool {
    if a == b {
        return true;
    }
    let shape = |(width, height): (i32, i32)| {
        (width > 0 && height > 0).then(|| f64::from(width) / f64::from(height))
    };
    match (shape(a), shape(b)) {
        (Some(a), Some(b)) => (a / b - 1.0).abs() < SAME_SHAPE,
        _ => false,
    }
}

fn canvas_size(draft: &Draft) -> (i32, i32) {
    (draft.canvas_config.width, draft.canvas_config.height)
}

/// Whether the plain clip `child` covers the whole of its draft's canvas.
fn covers_canvas(inside: &Draft, child: &Segment) -> bool {
    let size = match inside.materials.get(child.material_id.as_str()) {
        Some(MaterialRef::Color(_)) => return true,
        Some(MaterialRef::Video(video)) => (video.width, video.height),
        Some(MaterialRef::Draft(nest)) => match nest.draft.as_deref() {
            Some(nest) => canvas_size(nest),
            None => return false,
        },
        _ => return false,
    };
    size.0 > 0 && size.1 > 0 && same_shape(size, canvas_size(inside))
}

/// The cuts that touch the clip at `index` on `row`, on either side of it,
/// and play the same multi-camera clip.
fn run_of(row: &Track, index: usize, copies: &HashSet<MaterialId>) -> (usize, usize) {
    let clips = &row.segments;
    let meets = |left: usize| {
        copies.contains(&clips[left].material_id)
            && copies.contains(&clips[left + 1].material_id)
            && end(&clips[left].target) == clips[left + 1].target.start.0
    };
    let (mut first, mut last) = (index, index);
    while first > 0 && meets(first - 1) {
        first -= 1;
    }
    while last + 1 < clips.len() && meets(last) {
        last += 1;
    }
    (first, last)
}

/// Make the cut multi-camera clip `segment_id`, with every cut it touches,
/// plain clips on its row. The kept sound goes on the sound row
/// `sound_track_id`, made when it is not there; with the sound following
/// the picture each clip keeps its own. The clips are named from `prefix`.
pub fn flatten_multicam(
    draft: &mut Draft,
    segment_id: &SegmentId,
    sound_track_id: &TrackId,
    prefix: &str,
) -> Result<(), EditError> {
    let (host, _) = find_cut(draft, segment_id)?;
    draft.tracks[host]
        .segments
        .sort_by_key(|segment| segment.target.start.0);
    let (_, index) = locate(draft, segment_id)?;
    let row = &draft.tracks[host];
    let (material, _, _) = cameras(draft, &row.segments[index])?;
    let copies: HashSet<MaterialId> = clip_copies(draft, material).into_iter().collect();
    let (first, last) = run_of(row, index, &copies);
    let run = row.segments[first..=last].to_vec();
    let played: HashSet<&MaterialId> = run.iter().map(|cut| &cut.material_id).collect();
    let clips: HashMap<MaterialId, MaterialDraft> = draft
        .materials
        .drafts
        .iter()
        .filter(|material| played.contains(&material.id))
        .map(|material| (material.id.clone(), material.clone()))
        .collect();
    let used = Used::of(draft);
    let mut blends = blends(&draft.materials, row);
    let mut maker = Maker::new(draft, segment_id, prefix)?;
    let mut pictures: Vec<Segment> = Vec::with_capacity(run.len());
    let mut pieces_of: HashMap<SegmentId, Vec<(i64, SegmentId)>> = HashMap::new();
    let mut sounds: Vec<Sound<'_>> = Vec::new();
    for clip in &run {
        let cut = Cut::of(draft, clip)?;
        let Some((material, inside)) = clips
            .get(&clip.material_id)
            .and_then(|material| Some((material, material.draft.as_deref()?)))
        else {
            return Err(EditError::MissingMaterial);
        };
        let Some(multicam) = &material.multicam else {
            return Err(EditError::MissingMaterial);
        };
        ensure_only_angles(material, inside)?;
        let row_of = |angle: Option<&cutlass_model::Angle>| {
            angle.and_then(|angle| inside.tracks.iter().find(|row| row.id == angle.track))
        };
        let shown = row_of(multicam.shown(inside, clip.angle.as_deref()));
        let spans = shown.map(|row| cut.spans(row)).unwrap_or_default();
        let whole = matches!(&spans[..], [one] if one.start == cut.start() && one.end == cut.end());
        if !whole && used.drawn_on.contains(&clip.id) {
            return Err(FlattenError::Whole {
                clip: clip.id.clone(),
            }
            .into());
        }
        let place = Place {
            cut: &cut,
            material,
            inside,
            follow: multicam.follow,
            whole,
            covered: spans.first().is_some_and(|span| span.start == cut.start())
                && spans.last().is_some_and(|span| span.end == cut.end())
                && spans.windows(2).all(|pair| pair[0].end == pair[1].start),
            drawn_on: used.drawn_on.contains(&clip.id),
        };
        let made = pictures.len();
        for span in &spans {
            pictures.push(maker.picture(draft, &place, span)?);
        }
        if let Some(row) = shown {
            carry_inner_blends(
                draft,
                &mut maker,
                &place,
                row,
                &spans,
                &mut pictures[made..],
                &mut blends,
            )?;
        }
        // The transition out of the cut leads out of its last piece.
        if let Some(last) = pictures[made..].last_mut() {
            last.extra_material_refs
                .extend(transition_of(&draft.materials, clip).cloned());
        }
        share_out(draft, clip, &mut pictures[made..])?;
        if used.named.contains(&clip.id) {
            let pieces = pictures[made..].iter();
            pieces_of.insert(
                clip.id.clone(),
                pieces
                    .map(|piece| (piece.target.start.0, piece.id.clone()))
                    .collect(),
            );
        }
        if !multicam.follow
            && let Some(row) = row_of(multicam.kept_sound(inside))
        {
            for span in cut.spans(row) {
                if sounds_out(inside, span.child)? {
                    Sound::join(&mut sounds, Sound::of(draft, material, inside, &cut, span)?);
                }
            }
        }
    }
    if pictures.is_empty() {
        return Err(FlattenError::Nothing.into());
    }
    let all: Vec<(i64, SegmentId)> = pictures
        .iter()
        .map(|piece| (piece.target.start.0, piece.id.clone()))
        .collect();
    draft.tracks[host].segments.splice(first..=last, pictures);
    ensure_apart(&draft.tracks[host])?;
    ensure_in_place(draft, host)?;
    ensure_blends(
        &blends,
        &self::blends(&draft.materials, &draft.tracks[host]),
    )?;
    // All at once: a project can have thousands of captions linked to
    // hundreds of cuts.
    hand_all_on(draft, |cut| {
        let pieces = pieces_of.get(cut)?;
        Some(if pieces.is_empty() { &all } else { pieces })
    });
    let clips = sounds
        .iter()
        .map(|sound| maker.sound(draft, sound))
        .collect::<Result<Vec<_>, _>>()?;
    let muted = draft.tracks[host].attribute.is_muted();
    lay_sounds(draft, sound_track_id, clips, muted)
}

/// Refuse an inside with clips on a row no angle names: they play over
/// every angle, and a plain clip has no place for them.
fn ensure_only_angles(material: &MaterialDraft, inside: &Draft) -> Result<(), EditError> {
    let named: HashSet<&TrackId> = material
        .multicam
        .iter()
        .flat_map(|multicam| &multicam.angles)
        .map(|angle| &angle.track)
        .collect();
    match inside
        .tracks
        .iter()
        .find(|row| !row.segments.is_empty() && !named.contains(&row.id))
    {
        Some(row) => Err(FlattenError::ExtraRow {
            row: if row.name.is_empty() {
                row.id.to_string()
            } else {
                row.name.clone()
            },
        }
        .into()),
        None => Ok(()),
    }
}

/// The clips other clips name.
struct Used {
    /// By a link, a bound effect or a matte.
    named: HashSet<SegmentId>,
    /// By a bound effect or a matte, which take the clip's whole picture.
    drawn_on: HashSet<SegmentId>,
}

impl Used {
    fn of(draft: &Draft) -> Self {
        let clips = || draft.tracks.iter().flat_map(|track| &track.segments);
        let drawn_on: HashSet<SegmentId> = clips()
            .filter_map(Segment::bound_clip)
            .chain(clips().filter_map(|clip| Some(clip.matte.as_ref()?.source.clone())))
            .collect();
        let mut named = drawn_on.clone();
        for pair in draft.relationships.iter().flat_map(|r| &r.id_to_id) {
            named.insert(pair.owner.clone());
            named.insert(pair.dependent.clone());
        }
        Self { named, drawn_on }
    }
}

/// What each transition on `row` blends: when, and for how long on each
/// side of its cut. One that meets no clip has none.
type Blends = BTreeMap<i64, (MaterialId, i64, i64)>;

fn transition_of<'a>(materials: &Materials, clip: &'a Segment) -> Option<&'a MaterialId> {
    clip.extra_material_refs
        .iter()
        .find(|id| matches!(materials.get(id.as_str()), Some(MaterialRef::Transition(_))))
}

fn blends(materials: &Materials, row: &Track) -> Blends {
    let mut blends = Blends::new();
    if materials.transitions.is_empty() {
        return blends;
    }
    let starts: HashMap<i64, &Segment> = row
        .segments
        .iter()
        .filter(|clip| clip.visible)
        .map(|clip| (clip.target.start.0, clip))
        .collect();
    for clip in row.segments.iter().filter(|clip| clip.visible) {
        let Some(id) = transition_of(materials, clip) else {
            continue;
        };
        let Some(MaterialRef::Transition(blend)) = materials.get(id.as_str()) else {
            continue;
        };
        let cut = end(&clip.target);
        let (Some(next), Some((before, after))) = (
            starts.get(&cut),
            cutlass_model::blend_extents(blend.duration, blend.is_overlap),
        ) else {
            continue;
        };
        let length = next.target.duration.0;
        let sides = (
            before.0.min(clip.target.duration.0).min(length),
            after.0.min(length),
        );
        blends.insert(cut, (id.clone(), sides.0, sides.1));
    }
    blends
}

/// Carry the transitions between the angle's own clips on `row` to
/// `pieces`, the plain clips of `spans`, and add them to `blends` as they
/// should then play. One the cut plays a part of, or at another speed, or
/// under a look of the cut's, would not play the same and is refused.
fn carry_inner_blends(
    draft: &mut Draft,
    maker: &mut Maker,
    place: &Place<'_>,
    row: &Track,
    spans: &[Span<'_>],
    pieces: &mut [Segment],
    blends: &mut Blends,
) -> Result<(), EditError> {
    let (cut, inside) = (place.cut, place.inside);
    for (at, (id, before, after)) in self::blends(&inside.materials, row) {
        let (from, to) = (at - before, at + after);
        if from >= to || to <= cut.from || from >= cut.to {
            continue;
        }
        let refused = || {
            EditError::from(FlattenError::Transition {
                at: Micros(cut.plays(at)),
            })
        };
        let crop = real_crop(place.material.crop).filter(|_| !cut.clip.frameless);
        let plain = !Look::of(draft, &cut.clip, crop).any() && !place.drawn_on;
        let whole = cut.from <= from && to <= cut.to && (cut.speed - 1.0).abs() <= 1e-9;
        let piece = spans
            .iter()
            .position(|span| end(&span.child.target) == at && span.end == cut.plays(at));
        let (true, true, Some(piece)) = (plain, whole, piece) else {
            return Err(refused());
        };
        let out = maker.bring(draft, &place.material.id, inside, &id)?;
        pieces[piece].extra_material_refs.push(out.clone());
        blends.insert(cut.plays(at), (out, before, after));
    }
    Ok(())
}

/// Refuse when a transition of `before` plays another way in `after`.
fn ensure_blends(before: &Blends, after: &Blends) -> Result<(), EditError> {
    match before
        .iter()
        .find(|(at, blend)| after.get(at) != Some(blend))
    {
        Some((at, _)) => Err(FlattenError::Transition { at: Micros(*at) }.into()),
        None => Ok(()),
    }
}

/// Refuse a gap the packed main row would close.
fn ensure_in_place(draft: &Draft, host: usize) -> Result<(), EditError> {
    let row = &draft.tracks[host];
    if !super::magnet::packs(draft.config.maintrack_adsorb, row) {
        return Ok(());
    }
    let mut at = 0;
    for clip in &row.segments {
        if clip.target.start.0 != at {
            return Err(FlattenError::Gap { at: Micros(at) }.into());
        }
        at = end(&clip.target);
    }
    Ok(())
}

/// Give each of `pieces`, in time order, the markers of `cut` that fall on
/// it. One where the angle had no footage stays with the piece before it.
fn share_out(draft: &mut Draft, cut: &Segment, pieces: &mut [Segment]) -> Result<(), EditError> {
    let Some(marks) = cutlass_model::segment_time_mark(&draft.materials, cut) else {
        return Ok(());
    };
    let mut shares: BTreeMap<usize, Vec<cutlass_model::TimeMarkItem>> = BTreeMap::new();
    for mut mark in cutlass_model::time_mark_items(marks) {
        let at = cut.target.start.0.saturating_add(mark.start.0);
        let after = pieces.partition_point(|piece| piece.target.start.0 <= at);
        let Some(piece) = after.checked_sub(1).and_then(|place| pieces.get(place)) else {
            continue;
        };
        mark.start = Micros(at - piece.target.start.0);
        shares.entry(after - 1).or_default().push(mark);
    }
    for (place, marks) in shares {
        let id = MaterialId::new(format!("{}:time-mark", pieces[place].id));
        if draft.materials.get(id.as_str()).is_some() {
            return Err(EditError::duplicate_material(id.as_str()));
        }
        let Some(first) = marks.first() else {
            continue;
        };
        let mut material = cutlass_model::new_time_mark(id.clone(), first.clone());
        cutlass_model::set_time_mark_items(&mut material, &marks);
        draft.materials.time_marks.push(material);
        pieces[place].extra_material_refs.push(id);
    }
    Ok(())
}

/// Whether the angle's clip `child` has sound to take, or a refusal when it
/// has and it cannot be taken.
fn sounds_out(inside: &Draft, child: &Segment) -> Result<bool, EditError> {
    if !child.visible {
        return Ok(false);
    }
    Ok(match inside.materials.get(child.material_id.as_str()) {
        Some(MaterialRef::Audio(_)) => true,
        Some(MaterialRef::Video(video)) => {
            !video.is_still()
                && !video.has_sound_separated
                && !video.no_sound
                && (video.has_audio || video.kind == "video")
                && !super::extract::sound_path(video, child).0.is_empty()
                && !super::extract::sound_is_separate(inside, child)
        }
        Some(MaterialRef::Draft(nest)) => {
            let rows = || {
                nest.draft
                    .iter()
                    .flat_map(|nest| &nest.tracks)
                    .filter(|row| !row.segments.is_empty())
            };
            if rows().any(|row| row.kind != TrackType::Audio) {
                return Err(FlattenError::CompoundSound {
                    clip: child.id.clone(),
                }
                .into());
            }
            rows().next().is_some()
        }
        _ => false,
    })
}

/// The volume, fades and other sound settings a plain clip needs to sound
/// as an angle's clip does through its cut.
struct Heard {
    volume: f64,
    keys: Vec<CommonKeyframeGroup>,
    fade: Option<MaterialAudioFade>,
    normalize: Option<cutlass_model::Normalize>,
    fill: Option<cutlass_model::FillChannel>,
    tone: bool,
}

pub(super) fn fade_of(draft: &Draft, segment: &Segment) -> Option<MaterialAudioFade> {
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Fade(fade)) => Some(fade.clone()),
            _ => None,
        })
        .filter(|fade| fade.fade_in_duration.0 > 0 || fade.fade_out_duration.0 > 0)
}

pub(super) fn volume_keys(segment: &Segment) -> Vec<CommonKeyframeGroup> {
    segment
        .common_keyframes
        .iter()
        .filter(|group| is_volume(group) && !group.keyframe_list.is_empty())
        .cloned()
        .collect()
}

/// Move the keys `by`, after playing them `slow` times as long, and take
/// their values `gain` times. Handles are measured from their key.
fn retime(keys: &mut [CommonKeyframeGroup], slow: f64, by: i64, gain: f64) {
    for key in keys.iter_mut().flat_map(|group| &mut group.keyframe_list) {
        key.time_offset = Micros(scaled(key.time_offset.0, slow).saturating_add(by));
        for value in &mut key.values {
            *value *= gain;
        }
        for handle in [&mut key.left_control, &mut key.right_control] {
            handle.x *= slow;
            handle.y *= gain;
        }
    }
}

/// `fade`, of a clip over `owner`, as a clip over `span` of it plays it.
fn part_of_fade(
    mut fade: MaterialAudioFade,
    owner: (i64, i64),
    span: (i64, i64),
    clip: &SegmentId,
) -> Result<Option<MaterialAudioFade>, EditError> {
    let (into, out) = (fade.fade_in_duration.0, fade.fade_out_duration.0);
    let (late, early) = (
        span.0.saturating_sub(owner.0),
        owner.1.saturating_sub(span.1),
    );
    if late.saturating_abs() <= ROUNDED && early.saturating_abs() <= ROUNDED {
        return Ok(Some(fade));
    }
    let length = span.1 - span.0;
    // Each side either keeps its whole ramp or has none of it.
    let side = |cut: i64, ramp: i64| {
        if cut.abs() <= ROUNDED {
            (ramp <= length).then_some(ramp)
        } else {
            (cut >= ramp - ROUNDED).then_some(0)
        }
    };
    let fits = into.saturating_add(out) <= owner.1 - owner.0;
    let (Some(into), Some(out)) = (side(late, into), side(early, out)) else {
        return Err(FlattenError::Fade { clip: clip.clone() }.into());
    };
    if !fits {
        return Err(FlattenError::Fade { clip: clip.clone() }.into());
    }
    fade.fade_in_duration = Micros(into);
    fade.fade_out_duration = Micros(out);
    Ok((into > 0 || out > 0).then_some(fade))
}

/// The fade `span` of an angle's clip has through `cut`. It fades the
/// picture as it does the sound.
fn faded(
    draft: &Draft,
    inside: &Draft,
    cut: &Cut,
    span: &Span<'_>,
) -> Result<Option<MaterialAudioFade>, EditError> {
    let child = span.child;
    let spanned = (span.start, span.end);
    match (fade_of(draft, &cut.clip), fade_of(inside, child)) {
        (Some(_), Some(_)) => Err(FlattenError::TwoVolumes {
            cut: cut.clip.id.clone(),
            clip: child.id.clone(),
        }
        .into()),
        (Some(fade), None) => part_of_fade(fade, (cut.start(), cut.end()), spanned, &cut.clip.id),
        (None, Some(mut fade)) => {
            let slow = 1.0 / cut.speed;
            fade.fade_in_duration = Micros(scaled(fade.fade_in_duration.0, slow));
            fade.fade_out_duration = Micros(scaled(fade.fade_out_duration.0, slow));
            let start = span
                .start
                .saturating_add(scaled(child.target.start.0.saturating_sub(span.from), slow));
            let owner = (start, start + scaled(child.target.duration.0, slow));
            part_of_fade(fade, owner, spanned, &child.id)
        }
        (None, None) => Ok(None),
    }
}

/// How `span` of an angle's clip sounds through `cut`.
fn heard(draft: &Draft, inside: &Draft, cut: &Cut, span: &Span<'_>) -> Result<Heard, EditError> {
    let child = span.child;
    let two = || FlattenError::TwoVolumes {
        cut: cut.clip.id.clone(),
        clip: child.id.clone(),
    };
    let own = steady_speed(inside, child)?;
    // A gain can only be kept once, so the cut's is part of the volume.
    let (normalize, gain) = match (&child.normalize, &cut.clip.normalize) {
        (Some(own), Some(cut)) => (Some(own.clone()), cut.linear()),
        (own, cut) => (own.clone().or_else(|| cut.clone()), 1.0),
    };
    let (mut outer, mut inner) = (volume_keys(&cut.clip), volume_keys(child));
    if !outer.is_empty() && !inner.is_empty() {
        return Err(two().into());
    }
    let slow = 1.0 / cut.speed;
    retime(
        &mut outer,
        1.0,
        cut.start() - span.start,
        child.volume * gain,
    );
    let since = scaled(child.target.start.0.saturating_sub(span.from), slow);
    retime(&mut inner, slow, since, cut.clip.volume * gain);
    outer.append(&mut inner);
    let plain = |speed: f64| (speed - 1.0).abs() <= 1e-9;
    let tone = if plain(own) {
        cut.clip.is_tone_modify
    } else if plain(cut.speed) || cut.clip.is_tone_modify == child.is_tone_modify {
        child.is_tone_modify
    } else {
        return Err(FlattenError::Pitch {
            cut: cut.clip.id.clone(),
            clip: child.id.clone(),
        }
        .into());
    };
    Ok(Heard {
        volume: child.volume * cut.clip.volume * gain,
        keys: outer,
        fade: faded(draft, inside, cut, span)?,
        normalize,
        fill: child.fill_channel.or(cut.clip.fill_channel),
        tone,
    })
}

/// A clip of the kept sound, as long as it plays on in one piece.
struct Sound<'a> {
    material: &'a MaterialDraft,
    inside: &'a Draft,
    cut: Cut,
    span: Span<'a>,
    /// The cut's volume keys, by when they are on the timeline.
    keys: Vec<CommonKeyframeGroup>,
    fades: bool,
}

impl<'a> Sound<'a> {
    fn of(
        draft: &Draft,
        material: &'a MaterialDraft,
        inside: &'a Draft,
        cut: &Cut,
        span: Span<'a>,
    ) -> Result<Self, EditError> {
        if span.child.plays_backward(&inside.materials) {
            return Err(FlattenError::Backward {
                clip: span.child.id.clone(),
            }
            .into());
        }
        let mut keys = volume_keys(&cut.clip);
        retime(&mut keys, 1.0, cut.start(), 1.0);
        Ok(Self {
            material,
            inside,
            cut: Cut {
                clip: cut.clip.clone(),
                ..*cut
            },
            span,
            keys,
            fades: fade_of(draft, &cut.clip).is_some(),
        })
    }

    /// Add `next` to `sounds`: to the end of the last one when it plays on
    /// from there and sounds the same.
    fn join(sounds: &mut Vec<Self>, next: Self) {
        if let Some(last) = sounds.last_mut()
            && last.plays_on(&next)
        {
            last.span.end = next.span.end;
            return;
        }
        sounds.push(next);
    }

    fn plays_on(&self, next: &Self) -> bool {
        let (a, b) = (&self.cut.clip, &next.cut.clip);
        // From the first cut on, so what each one rounded does not add up.
        let since = scaled(next.span.start - self.span.start, self.cut.speed);
        self.span.end == next.span.start
            && (self.span.from + since - next.span.from).abs() <= ROUNDED
            && self.cut.speed == next.cut.speed
            && !self.fades
            && !next.fades
            && self.keys == next.keys
            && a.volume == b.volume
            && a.is_tone_modify == b.is_tone_modify
            && a.normalize == b.normalize
            && a.fill_channel == b.fill_channel
            && a.visible == b.visible
            && (self.span.child == next.span.child)
            && (self.material.id == next.material.id
                || self.inside.materials == next.inside.materials)
    }
}

/// Where a picture comes from, and what else its cut asks for.
struct Place<'a> {
    cut: &'a Cut,
    material: &'a MaterialDraft,
    inside: &'a Draft,
    follow: bool,
    /// One piece is all of the cut.
    whole: bool,
    /// The pieces cover all of the cut.
    covered: bool,
    /// An effect is bound to the cut, or it is another clip's matte.
    drawn_on: bool,
}

/// Makes the plain clips, with an id for each and the materials they need
/// brought out.
struct Maker {
    prefix: String,
    taken: HashSet<SegmentId>,
    pictures: usize,
    sounds: usize,
    /// Each material brought out, by the clip it was in and its id there.
    brought: HashMap<(MaterialId, MaterialId), MaterialId>,
    /// The copies made of one, silent, cropped or both.
    copies: Vec<(MaterialId, bool, Option<Crop>, MaterialId)>,
}

impl Maker {
    fn new(draft: &Draft, segment_id: &SegmentId, prefix: &str) -> Result<Self, EditError> {
        let taken: HashSet<SegmentId> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .map(|segment| segment.id.clone())
            .collect();
        let mut named = prefix.trim().to_owned();
        if named.is_empty() {
            named = format!("{segment_id}-flat");
            let mut n = 2;
            while taken
                .iter()
                .any(|id| id.as_str().starts_with(&format!("{named}-")))
            {
                named = format!("{segment_id}-flat{n}");
                n += 1;
            }
        }
        Ok(Self {
            prefix: named,
            taken,
            pictures: 0,
            sounds: 0,
            brought: HashMap::new(),
            copies: Vec::new(),
        })
    }

    fn name(&mut self, id: String) -> Result<SegmentId, EditError> {
        let id = SegmentId::new(id);
        if self.taken.insert(id.clone()) {
            return Ok(id);
        }
        Err(EditError::duplicate_segment(id.as_str()))
    }

    /// An id from `base` that no material has.
    fn free(&self, draft: &Draft, base: &MaterialId) -> MaterialId {
        let mut id = MaterialId::new(format!("{}-{base}", self.prefix));
        let mut n = 2;
        while draft.materials.get(id.as_str()).is_some() {
            id = MaterialId::new(format!("{}-{base}-{n}", self.prefix));
            n += 1;
        }
        id
    }

    /// The material `id` of `inside` brought out to `draft`: the same one
    /// when it is there already, and under another name when its id is
    /// another material's.
    fn bring(
        &mut self,
        draft: &mut Draft,
        from: &MaterialId,
        inside: &Draft,
        id: &MaterialId,
    ) -> Result<MaterialId, EditError> {
        let key = (from.clone(), id.clone());
        if let Some(out) = self.brought.get(&key) {
            return Ok(out.clone());
        }
        let mut one = inside.materials.only(id.as_str());
        let out = if draft.materials.get(id.as_str()).is_none() {
            draft.materials.absorb(one);
            id.clone()
        } else if super::nest::one_material(&draft.materials, id.as_str())
            == serde_json::to_value(&one).ok()
        {
            id.clone()
        } else {
            let new = self.free(draft, id);
            if !one.copy_as(id.as_str(), &new) {
                return Err(EditError::duplicate_material(new.as_str()));
            }
            one.remove(id.as_str());
            draft.materials.absorb(one);
            new
        };
        self.brought.insert(key, out.clone());
        Ok(out)
    }

    /// The video or compound `id` of `draft` with no sound of its own, with
    /// `crop`, or both: a copy, so the one in the library stays as it is.
    fn copy(
        &mut self,
        draft: &mut Draft,
        id: MaterialId,
        silent: bool,
        crop: Option<Crop>,
    ) -> Result<MaterialId, EditError> {
        let video = draft.materials.videos.iter().find(|video| video.id == id);
        // Only a video says its sound was taken off it.
        let silent = silent && video.is_some_and(|v| !v.is_still() && !v.has_sound_separated);
        if !silent && crop.is_none() {
            return Ok(id);
        }
        if let Some((.., copy)) = self
            .copies
            .iter()
            .find(|(of, quiet, cut, _)| of == &id && *quiet == silent && *cut == crop)
        {
            return Ok(copy.clone());
        }
        let copy = self.free(draft, &id);
        if !draft.materials.copy_as(id.as_str(), &copy) {
            return Err(EditError::duplicate_material(copy.as_str()));
        }
        if let Some(video) = draft.materials.videos.iter_mut().find(|v| v.id == copy) {
            video.has_sound_separated |= silent;
            if let Some(crop) = crop {
                video.crop = crop;
            }
        } else if let Some(nest) = draft.materials.drafts.iter_mut().find(|n| n.id == copy)
            && let Some(crop) = crop
        {
            nest.crop = crop;
        }
        self.copies.push((id, silent, crop, copy.clone()));
        Ok(copy)
    }

    /// Bring out what `clip`, a clip of `inside`, points at besides its
    /// media, and the curves its keys ease along.
    fn bring_refs(
        &mut self,
        draft: &mut Draft,
        from: &MaterialId,
        inside: &Draft,
        clip: &mut Segment,
    ) -> Result<(), EditError> {
        for id in &mut clip.extra_material_refs {
            let out = self.bring(draft, from, inside, id)?;
            for group in &mut clip.common_keyframes {
                if &group.material_id == id {
                    group.material_id = out.clone();
                }
            }
            *id = out;
        }
        for key in (clip.common_keyframes.iter_mut()).flat_map(|group| &mut group.keyframe_list) {
            let Some(graph) = inside
                .keyframe_graph_list
                .iter()
                .find(|graph| !key.graph_id.is_empty() && graph.id == key.graph_id)
            else {
                continue;
            };
            let mut graph = graph.clone();
            let mut n = 1;
            loop {
                match (draft.keyframe_graph_list.iter()).find(|other| other.id == graph.id) {
                    None => draft.keyframe_graph_list.push(graph.clone()),
                    Some(same) if same == &graph => {}
                    Some(_) => {
                        graph.id = format!("{}-{}-{n}", self.prefix, key.graph_id);
                        n += 1;
                        continue;
                    }
                }
                break;
            }
            key.graph_id = graph.id;
        }
        Ok(())
    }

    /// The plain clip that shows `span` as its cut does.
    fn picture(
        &mut self,
        draft: &mut Draft,
        place: &Place<'_>,
        span: &Span<'_>,
    ) -> Result<Segment, EditError> {
        let (cut, inside, child) = (place.cut, place.inside, span.child);
        let own = steady_speed(inside, child)?;
        if child.plays_backward(&inside.materials) {
            return Err(FlattenError::Backward {
                clip: child.id.clone(),
            }
            .into());
        }
        let (outer, inner) = looks(draft, place, span)?;
        self.pictures += 1;
        let id = self.name(format!("{}-{}", self.prefix, self.pictures))?;
        let slow = 1.0 / cut.speed;
        let mut clip = if outer.any() || place.drawn_on {
            let mut clip = cut.clip.clone();
            clip.extra_material_refs = outer.refs;
            clip.common_keyframes.retain(|group| !is_volume(group));
            retime(
                &mut clip.common_keyframes,
                1.0,
                cut.start() - span.start,
                1.0,
            );
            clip.reverse = child.reverse;
            clip.voice.clone_from(&child.voice);
            clip.clean_voice.clone_from(&child.clean_voice);
            clip.angle.clone_from(&child.angle);
            clip.frameless = child.frameless;
            clip
        } else {
            let mut clip = child.clone();
            clip.extra_material_refs = inner.refs;
            clip.common_keyframes.retain(|group| !is_volume(group));
            let since = scaled(child.target.start.0.saturating_sub(span.from), slow);
            retime(&mut clip.common_keyframes, slow, since, 1.0);
            self.bring_refs(draft, &place.material.id, inside, &mut clip)?;
            clip.group_id.clone_from(&cut.clip.group_id);
            clip.render_index = cut.clip.render_index;
            clip.track_render_index = cut.clip.track_render_index;
            clip.template_mark.clone_from(&cut.clip.template_mark);
            clip
        };
        clip.id = id;
        clip.target = span.target();
        clip.source_range = span.source(cut.speed, own);
        clip.speed = cut.speed * own;
        clip.visible = cut.clip.visible && child.visible;
        let media = self.bring(draft, &place.material.id, inside, &child.material_id)?;
        let crop = real_crop(place.material.crop).filter(|_| !cut.clip.frameless);
        clip.material_id = self.copy(draft, media, !place.follow, crop)?;
        if !place.follow {
            // The sound is on a row of its own. A compound clip has no word
            // for that but its volume.
            clip.normalize = None;
            clip.fill_channel = None;
            clip.voice = None;
            clip.clean_voice = None;
            if matches!(
                draft.materials.get(clip.material_id.as_str()),
                Some(MaterialRef::Draft(_))
            ) {
                clip.volume = 0.0;
            }
            let fade = faded(draft, inside, cut, span)?;
            set_fade(draft, &mut clip, fade)?;
            return Ok(clip);
        }
        let sound = heard(draft, inside, cut, span)?;
        set_sound(draft, &mut clip, sound)?;
        Ok(clip)
    }

    /// The plain clip that plays `sound`.
    fn sound(&mut self, draft: &mut Draft, sound: &Sound<'_>) -> Result<Segment, EditError> {
        let (inside, span) = (sound.inside, &sound.span);
        let child = span.child;
        let own = steady_speed(inside, child)?;
        self.sounds += 1;
        let id = self.name(format!("{}-sound-{}", self.prefix, self.sounds))?;
        let media = self.bring(draft, &sound.material.id, inside, &child.material_id)?;
        let mut clip = Segment::new(id, media, span.target());
        clip.source_range = span.source(sound.cut.speed, own);
        clip.speed = sound.cut.speed * own;
        clip.reverse = child.reverse;
        clip.visible = sound.cut.clip.visible;
        clip.angle.clone_from(&child.angle);
        clip.voice.clone_from(&child.voice);
        clip.clean_voice.clone_from(&child.clean_voice);
        clip.extra_material_refs = super::beat::beat_ids(&inside.materials, child);
        if let Some(MaterialRef::Video(video)) = draft.materials.get(clip.material_id.as_str()) {
            let (path, reverse) = super::extract::sound_path(video, child);
            clip.reverse = reverse;
            clip.material_id = sound_of(draft, video.id.clone(), path, video.duration);
        }
        self.bring_refs(draft, &sound.material.id, inside, &mut clip)?;
        let heard = heard(draft, inside, &sound.cut, span)?;
        set_sound(draft, &mut clip, heard)?;
        Ok(clip)
    }
}

/// The looks of `span`'s cut and of its own clip, once it is found that a
/// plain clip can show them.
fn looks(draft: &Draft, place: &Place<'_>, span: &Span<'_>) -> Result<(Look, Look), EditError> {
    let (cut, inside, child) = (place.cut, place.inside, span.child);
    let grouped = cut.clip.frameless;
    let crop = real_crop(place.material.crop).filter(|_| !grouped);
    let outer = Look::of(draft, &cut.clip, crop);
    let cropped = match inside.materials.get(child.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => real_crop(video.crop),
        Some(MaterialRef::Draft(nest)) => real_crop(nest.crop),
        _ => None,
    };
    let reframed = matches!(
        inside.materials.get(child.material_id.as_str()),
        Some(MaterialRef::Video(video)) if video.reframe().is_some()
    );
    let mut inner = Look::of(inside, child, cropped);
    inner.shaped |= reframed || child.frameless;
    if (outer.any() || place.drawn_on) && inner.any() {
        return Err(FlattenError::TwoLooks {
            cut: cut.clip.id.clone(),
            clip: child.id.clone(),
        }
        .into());
    }
    let whole = |clip: &SegmentId| EditError::from(FlattenError::Whole { clip: clip.clone() });
    if (outer.whole && !place.whole) || (outer.backdrop && !place.covered) {
        return Err(whole(&cut.clip.id));
    }
    if (inner.whole && !span.is_whole(cut)) || child.matte.is_some() {
        return Err(whole(&child.id));
    }
    let covers = !inner.any() && covers_canvas(inside, child);
    // A group's clips are laid straight on the project's canvas.
    let same_canvas = grouped
        || (same_shape(canvas_size(draft), canvas_size(inside))
            && inside
                .canvas_config
                .background
                .as_ref()
                .is_none_or(String::is_empty));
    if !covers && !same_canvas {
        return Err(FlattenError::Canvas {
            clip: child.id.clone(),
        }
        .into());
    }
    if (outer.shaped || place.drawn_on) && !covers {
        return Err(FlattenError::Shape {
            cut: cut.clip.id.clone(),
            clip: child.id.clone(),
        }
        .into());
    }
    Ok((outer, inner))
}

/// Make `clip` sound as `sound` says.
fn set_sound(draft: &mut Draft, clip: &mut Segment, sound: Heard) -> Result<(), EditError> {
    clip.volume = sound.volume;
    if sound.volume > 0.0 {
        clip.last_nonzero_volume = sound.volume;
    }
    clip.common_keyframes.extend(sound.keys);
    clip.normalize = sound.normalize;
    clip.fill_channel = sound.fill;
    clip.is_tone_modify = sound.tone;
    set_fade(draft, clip, sound.fade)
}

/// Give `clip` a fade of its own, when there is one.
fn set_fade(
    draft: &mut Draft,
    clip: &mut Segment,
    fade: Option<MaterialAudioFade>,
) -> Result<(), EditError> {
    let Some(mut fade) = fade else {
        return Ok(());
    };
    fade.id = MaterialId::new(format!("{}:fade", clip.id));
    if draft.materials.get(fade.id.as_str()).is_some() {
        return Err(EditError::duplicate_material(fade.id.as_str()));
    }
    clip.extra_material_refs.push(fade.id.clone());
    draft.materials.audio_fades.push(fade);
    Ok(())
}

/// The sound of the file at `path` as a sound of its own, the one there is
/// already when a clip was given one before.
fn sound_of(draft: &mut Draft, video: MaterialId, path: String, duration: Micros) -> MaterialId {
    const KIND: &str = "extract_music";
    if let Some(audio) = (draft.materials.audios.iter())
        .find(|audio| audio.kind == KIND && audio.path == path && audio.duration == duration)
    {
        return audio.id.clone();
    }
    let mut id = MaterialId::new(format!("{video}-sound"));
    let mut n = 2;
    while draft.materials.get(id.as_str()).is_some() {
        id = MaterialId::new(format!("{video}-sound-{n}"));
        n += 1;
    }
    draft.materials.audios.push(MaterialAudio {
        id: id.clone(),
        kind: KIND.to_owned(),
        path,
        duration,
        video_id: MaterialId::default(),
        rest: serde_json::Map::new(),
    });
    id
}

/// Put `clips` on the sound row `id`, made when it is not there. It is
/// silent when the pictures' row, which the sound came from, is `muted`.
fn lay_sounds(
    draft: &mut Draft,
    id: &TrackId,
    clips: Vec<Segment>,
    muted: bool,
) -> Result<(), EditError> {
    if clips.is_empty() {
        return Ok(());
    }
    if id.is_empty() {
        return Err(FlattenError::NoSoundRow.into());
    }
    let found = draft.tracks.iter().any(|track| &track.id == id);
    if !found {
        super::track::insert_track(draft, id, &TrackType::Audio)?;
    }
    let Some(row) = draft.tracks.iter_mut().find(|track| &track.id == id) else {
        return Err(EditError::TrackKind);
    };
    if row.kind != TrackType::Audio {
        return Err(EditError::TrackKind);
    }
    ensure_unlocked(row.attribute)?;
    if !found {
        row.attribute = row.attribute.with(TrackAttribute::MUTE, muted);
    } else if row.attribute.is_muted() != muted {
        return Err(FlattenError::Muted { row: id.clone() }.into());
    }
    row.segments.extend(clips);
    row.segments.sort_by_key(|segment| segment.target.start.0);
    ensure_apart(row)
}
