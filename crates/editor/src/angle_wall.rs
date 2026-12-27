//! The wall of angles: every camera of a multi-camera clip side by side, to
//! pick from while it plays.
//!
//! The wall is itself a small draft. Each cell is a compound clip whose
//! inside is one angle's row on a canvas of the cell's size, so an angle
//! looks in its cell as it would on the program, turned and cropped alike,
//! and nothing of it spills into the next cell. The wall runs on the inside's
//! clock and does not say which angle is live, so switching the angle, or
//! cutting the clip, leaves the wall as it was. A picture path draws it like
//! any other draft.

use std::collections::HashSet;

use cutlass_model::{
    AngleRow, Draft, DraftId, MaterialDraft, MaterialId, MaterialRef, Micros, Multicam, Point,
    Segment, SegmentId, TimeRange, Track, TrackAttribute, TrackId,
};

use crate::act::frame_margin;

/// The angles on one page: one for each of the keys 1 to 9.
pub const WALL_PAGE: usize = 9;
/// The most the wall is drawn at, in pixels.
const WALL_WIDTH: f64 = 1280.0;
const WALL_HEIGHT: f64 = 720.0;
/// A cell is no narrower or wider than this for its height.
const NARROWEST: f64 = 0.25;
const WIDEST: f64 = 4.0;

/// One page of angles, laid out.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleWall {
    /// What to draw, on the clock inside the multi-camera clip. It has no
    /// sound and none of the clips' effects.
    pub draft: Draft,
    /// The angles on this page, left to right and top to bottom.
    pub cells: Vec<WallCell>,
    pub columns: usize,
    pub rows: usize,
    /// This page, from 0, of [`Self::pages`].
    pub page: usize,
    pub pages: usize,
}

/// One angle of the wall.
#[derive(Clone, Debug, PartialEq)]
pub struct WallCell {
    /// The angle's id.
    pub angle: String,
    pub name: String,
    /// The number on the cell, and the key that shows it. `None` for an
    /// angle that is only sound.
    pub key: Option<usize>,
    /// It can be shown. A sound recorder cannot.
    pub picture: bool,
    /// It can be heard.
    pub sound: bool,
    /// When the angle has something on screen, as starts and ends inside.
    spans: Vec<(i64, i64)>,
}

impl WallCell {
    /// Whether the angle's camera was running at `time` inside.
    #[must_use]
    pub fn shows_at(&self, time: Micros) -> bool {
        self.picture
            && self
                .spans
                .iter()
                .any(|&(start, end)| (start..end).contains(&time.0))
    }
}

/// The columns and rows `count` cells are laid out in.
fn grid(count: usize) -> (usize, usize) {
    match count {
        0 | 1 => (1, 1),
        2 => (2, 1),
        3 | 4 => (2, 2),
        5 | 6 => (3, 2),
        _ => (3, 3),
    }
}

/// The angles in the wall's order: those with a picture, then those that are
/// only sound. One whose clips are gone is left out.
fn in_order<'a>(multicam: &'a Multicam, inside: &'a Draft) -> Vec<AngleRow<'a>> {
    let mut rows: Vec<AngleRow<'a>> = multicam
        .rows_played(inside)
        .into_iter()
        .filter(|row| !row.angle.id.is_empty() && (row.picture || row.sound))
        .collect();
    rows.sort_by_key(|row| !row.picture);
    rows
}

/// The page of the wall of `material` that has `angle` on it, else the first.
#[must_use]
pub fn wall_page(material: &MaterialDraft, angle: &str) -> usize {
    let (Some(multicam), Some(inside)) = (&material.multicam, material.draft.as_deref()) else {
        return 0;
    };
    in_order(multicam, inside)
        .iter()
        .position(|row| row.angle.id == angle)
        .map_or(0, |place| place / WALL_PAGE)
}

/// Page `page` of the wall of the multi-camera clip `material`, or its last
/// page when it has fewer. `None` when it is not a multi-camera clip or none
/// of its angles is left.
#[must_use]
pub fn angle_wall(material: &MaterialDraft, page: usize) -> Option<AngleWall> {
    let (multicam, inside) = (material.multicam.as_ref()?, material.draft.as_deref()?);
    let angles = in_order(multicam, inside);
    let pages = angles.len().div_ceil(WALL_PAGE);
    let page = page.min(pages.checked_sub(1)?);
    let shown: Vec<&AngleRow<'_>> = angles
        .iter()
        .skip(page * WALL_PAGE)
        .take(WALL_PAGE)
        .collect();
    let (columns, rows) = grid(shown.len());
    let (width, height) = cell_size(inside, columns, rows);
    let length = angles
        .iter()
        .flat_map(|row| &row.row.segments)
        .map(|clip| clip.target.end().0)
        .max()?
        .max(1);

    let mut draft = Draft::empty("cutlass-angle-wall");
    draft.fps = inside.fps;
    draft.duration = Micros(length);
    draft.canvas_config.width = width * whole(columns);
    draft.canvas_config.height = height * whole(rows);
    draft.tracks.clear();
    let mut cells = Vec::with_capacity(shown.len());
    for (place, row) in shown.into_iter().enumerate() {
        cells.push(WallCell {
            angle: row.angle.id.clone(),
            name: row.angle.name.clone(),
            key: row.picture.then_some(place + 1),
            picture: row.picture,
            sound: row.sound,
            spans: row
                .row
                .segments
                .iter()
                .filter(|clip| clip.visible)
                .map(|clip| (clip.target.start.0, clip.target.end().0))
                .collect(),
        });
        if !row.picture {
            continue;
        }
        let mut cell = cell_draft(inside, row.row, place, length);
        cell.canvas_config.width = width;
        cell.canvas_config.height = height;
        let id = format!("cell-{place}");
        draft.materials.drafts.push(MaterialDraft::compound(
            MaterialId::new(&id),
            &row.angle.name,
            cell,
        ));
        let mut clip = Segment::new(
            SegmentId::new(&id),
            MaterialId::new(&id),
            TimeRange::new(0, length),
        );
        clip.source_range = Some(TimeRange::new(0, length));
        // At scale 1 a cell fills the wall one way, which has as many cells
        // across as the smaller side of the grid.
        let scale = 1.0 / f64::from(whole(columns.min(rows)));
        clip.uniform_scale.value = scale;
        clip.clip.scale = Point::new(scale, scale);
        // Half a canvas to a unit, up being positive.
        let middle =
            |at: usize, of: usize| (2.0 * f64::from(whole(at)) + 1.0) / f64::from(whole(of)) - 1.0;
        clip.clip.transform = Point::new(
            middle(place % columns, columns),
            -middle(place / columns, rows),
        );
        let mut track = Track::main(TrackId::new(&id));
        track.segments.push(clip);
        draft.tracks.push(track);
    }
    Some(AngleWall {
        draft,
        cells,
        columns,
        rows,
        page,
        pages,
    })
}

/// A count of cells, which is at most [`WALL_PAGE`].
fn whole(count: usize) -> i32 {
    i32::try_from(count).unwrap_or(1)
}

/// The size of one cell in pixels: shaped like the program, and as large as
/// the wall has room for.
fn cell_size(inside: &Draft, columns: usize, rows: usize) -> (i32, i32) {
    let canvas = &inside.canvas_config;
    let shape = if canvas.width > 0 && canvas.height > 0 {
        f64::from(canvas.width) / f64::from(canvas.height)
    } else {
        WALL_WIDTH / WALL_HEIGHT
    }
    .clamp(NARROWEST, WIDEST);
    let across = WALL_WIDTH / f64::from(whole(columns));
    let height = (WALL_HEIGHT / f64::from(whole(rows))).min(across / shape);
    #[allow(clippy::cast_possible_truncation)]
    let even = |pixels: f64| ((pixels / 2.0).floor() as i32 * 2).max(2);
    (even((height * shape).min(across)), even(height))
}

/// The inside of cell `place`: the pictures of `row`, placed, turned and
/// cropped as they are, at their own speeds, with nothing else on them.
fn cell_draft(inside: &Draft, row: &Track, place: usize, length: i64) -> Draft {
    let mut cell = Draft::empty(DraftId::new(format!("cutlass-angle-cell-{place}")));
    cell.fps = inside.fps;
    cell.duration = Micros(length);
    let mut track = Track::main(row.id.clone());
    track.attribute = track.attribute.with(TrackAttribute::MUTE, true);
    let mut taken: HashSet<MaterialId> = HashSet::new();
    for clip in &row.segments {
        let Some(footage) = inside.materials.get(clip.material_id.as_str()) else {
            continue;
        };
        let new = !taken.contains(&clip.material_id);
        match footage {
            MaterialRef::Video(video) if new => cell.materials.videos.push(video.clone()),
            MaterialRef::Draft(compound) if new => cell.materials.drafts.push(compound.clone()),
            MaterialRef::Video(_) | MaterialRef::Draft(_) => {}
            _ => continue,
        }
        taken.insert(clip.material_id.clone());
        let mut plain = Segment::new(
            clip.id.clone(),
            clip.material_id.clone(),
            clip.target.clone(),
        );
        plain.source_range.clone_from(&clip.source_range);
        plain.speed = clip.speed;
        plain.reverse = clip.reverse;
        plain.visible = clip.visible;
        plain.clip = clip.clip.clone();
        plain.uniform_scale = clip.uniform_scale.clone();
        plain.common_keyframes.clone_from(&clip.common_keyframes);
        plain.angle.clone_from(&clip.angle);
        for id in &clip.extra_material_refs {
            if let Some(MaterialRef::Speed(speed)) = inside.materials.get(id.as_str()) {
                if taken.insert(id.clone()) {
                    cell.materials.speeds.push(speed.clone());
                }
                plain.extra_material_refs.push(id.clone());
            }
        }
        track.segments.push(plain);
    }
    cell.tracks = vec![track];
    cell
}

/// The cut of a multi-camera clip the viewer shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FollowedCut {
    pub segment_id: SegmentId,
    /// The time to show of it on the timeline: the one asked for, or the
    /// nearest the cut has.
    pub time: Micros,
    /// The cut plays at the time asked for, so it can be switched there.
    pub playing: bool,
}

fn is_cut(draft: &Draft, clip: &Segment) -> bool {
    matches!(
        draft.materials.get(clip.material_id.as_str()),
        Some(MaterialRef::Draft(material)) if material.multicam.is_some()
    )
}

/// Whether `draft` has a multi-camera clip on its timeline.
#[must_use]
pub fn has_multicam(draft: &Draft) -> bool {
    let cameras: HashSet<&str> = draft
        .materials
        .drafts
        .iter()
        .filter(|material| material.multicam.is_some())
        .map(|material| material.id.as_str())
        .collect();
    !cameras.is_empty()
        && draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .any(|clip| cameras.contains(clip.material_id.as_str()))
}

/// The cut of a multi-camera clip to show at `time`: of the picked clip when
/// it plays there, else the topmost one that does, else the picked cut, held
/// at the end nearest to `time`.
#[must_use]
pub fn followed_cut(draft: &Draft, selection: &[SegmentId], time: Micros) -> Option<FollowedCut> {
    let picked = selection.iter().rev().find_map(|id| {
        draft.tracks.iter().find_map(|row| {
            let clip = row.segments.iter().find(|clip| &clip.id == id)?;
            is_cut(draft, clip).then_some((row, clip))
        })
    });
    // The first row is the top one.
    let mut top = None;
    for row in &draft.tracks {
        let on = row
            .segments
            .iter()
            .find(|clip| (clip.target.start.0..clip.target.end().0).contains(&time.0));
        let Some(clip) = on.filter(|clip| is_cut(draft, clip)) else {
            continue;
        };
        let same = picked.is_some_and(|(picked_row, picked)| {
            picked_row.id == row.id && picked.material_id == clip.material_id
        });
        if same {
            top = Some(clip);
            break;
        }
        if top.is_none() && !row.attribute.contains(TrackAttribute::HIDE) {
            top = Some(clip);
        }
    }
    if let Some(clip) = top {
        return Some(FollowedCut {
            segment_id: clip.id.clone(),
            time,
            playing: true,
        });
    }
    let (_, clip) = picked?;
    let last = clip.target.end().0.saturating_sub(1);
    Some(FollowedCut {
        segment_id: clip.id.clone(),
        time: Micros(time.0.min(last).max(clip.target.start.0)),
        playing: false,
    })
}

/// Where a switch made while the frame that starts at `frame` is on screen
/// cuts `clip`: there, or at the clip's first moment when less than a frame
/// would be left before it.
#[must_use]
pub fn switch_time(draft: &Draft, clip: &Segment, frame: Micros) -> Micros {
    let start = clip.target.start;
    if frame.0 < start.0.saturating_add(frame_margin(draft).0) {
        start
    } else {
        frame
    }
}

#[cfg(test)]
mod tests;
