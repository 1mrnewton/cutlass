//! Faces followed through a clip, for Retouch.
//!
//! A detector looks for faces in samples of the clip a few times a second
//! ([`Seen`]); [`link_faces`] follows each face from sample to sample by
//! how much its box overlaps the box it had, or, for a fast move, by how
//! near its middle is. A face missed for a few samples between two finds
//! is filled in on the straight line between them, a face found in one
//! sample only is dropped as a false find, and each face's box and points
//! are smoothed over its neighbours so the touch-ups placed by them do not
//! shake. [`FaceTrack::at`] gives the faces between two samples, each
//! moved on the straight line between them; a face that comes or goes
//! between two samples fades in or out over that time instead of popping.
//!
//! Everything is in unit coordinates of the upright frame: 0 to 1, x
//! right, y down. Pure arithmetic; no model, no file.

/// The most faces kept a sample: the largest.
pub const MAX_FACES: usize = 8;

/// How many samples in a row a face may be missed and still be the same
/// face when it is found again.
const GAP: usize = 3;

/// Boxes overlapping at least this much are the same face.
const SAME_OVERLAP: f32 = 0.3;

/// Or, for a fast move, middles nearer than this share of the box's width.
const SAME_REACH: f32 = 0.5;

/// A face a detector found in one sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    /// How sure the detector is, 0 to 1.
    pub score: f32,
    /// The eye on the frame's left, the one on its right, the tip of the
    /// nose, then the mouth corners, left then right.
    pub points: [(f32, f32); 5],
}

/// A face in one sample, and which face it is through the clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub id: u32,
    pub seen: Seen,
}

/// A face between samples, and how much of it is there: below 1 while it
/// comes into or leaves the clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceAt {
    pub face: Face,
    pub weight: f32,
}

/// The faces in each sample of a clip, in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FaceTrack {
    pub samples: Vec<Vec<Face>>,
}

impl Seen {
    fn width(&self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    fn area(&self) -> f32 {
        self.width() * (self.y1 - self.y0).max(0.0)
    }

    fn middle(&self) -> (f32, f32) {
        ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)
    }

    fn overlap(&self, other: &Self) -> f32 {
        let w = (self.x1.min(other.x1) - self.x0.max(other.x0)).max(0.0);
        let h = (self.y1.min(other.y1) - self.y0.max(other.y0)).max(0.0);
        let shared = w * h;
        let union = self.area() + other.area() - shared;
        if union > 0.0 { shared / union } else { 0.0 }
    }

    /// How alike two finds are, 0 for not the same face: their overlap,
    /// or for boxes that do not overlap enough, a little for middles near
    /// each other.
    fn likeness(&self, other: &Self) -> f32 {
        let overlap = self.overlap(other);
        if overlap >= SAME_OVERLAP {
            return 1.0 + overlap;
        }
        let (a, b) = (self.middle(), other.middle());
        let reach = SAME_REACH * self.width().max(other.width());
        let apart = (a.0 - b.0).hypot(a.1 - b.1);
        if reach > 0.0 && apart < reach {
            1.0 - apart / reach
        } else {
            0.0
        }
    }

    /// The find `share` of the way from this one to `other`.
    #[must_use]
    pub fn toward(&self, other: &Self, share: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * share;
        let mut points = self.points;
        for (point, to) in points.iter_mut().zip(other.points) {
            *point = (mix(point.0, to.0), mix(point.1, to.1));
        }
        Self {
            x0: mix(self.x0, other.x0),
            y0: mix(self.y0, other.y0),
            x1: mix(self.x1, other.x1),
            y1: mix(self.y1, other.y1),
            score: mix(self.score, other.score),
            points,
        }
    }

    /// Whether every value is a number inside the frame and the box has
    /// room.
    #[must_use]
    pub fn is_sound(&self) -> bool {
        let unit = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
        [self.x0, self.y0, self.x1, self.y1, self.score]
            .into_iter()
            .chain(self.points.iter().flat_map(|&(x, y)| [x, y]))
            .all(unit)
            && self.x1 > self.x0
            && self.y1 > self.y0
    }
}

/// One face being followed while linking.
struct Run {
    /// The sample it starts at, and its find in each sample from there;
    /// `None` where it was missed.
    start: usize,
    finds: Vec<Option<Seen>>,
}

impl Run {
    fn last(&self) -> Option<(usize, &Seen)> {
        self.finds
            .iter()
            .enumerate()
            .rev()
            .find_map(|(k, find)| find.as_ref().map(|find| (self.start + k, find)))
    }

    fn found(&self) -> usize {
        self.finds.iter().filter(|find| find.is_some()).count()
    }
}

/// Follow the faces found in each sample through the clip. Unsound finds
/// are dropped first, and only the [`MAX_FACES`] largest of a sample are
/// kept.
#[must_use]
pub fn link_faces(seen: &[Vec<Seen>]) -> FaceTrack {
    let mut runs: Vec<Run> = Vec::new();
    for (k, finds) in seen.iter().enumerate() {
        let mut finds: Vec<Seen> = finds.iter().copied().filter(Seen::is_sound).collect();
        finds.sort_by(|a, b| b.area().total_cmp(&a.area()));
        finds.truncate(MAX_FACES);
        // The runs still open, and every pair's likeness, best first.
        let open: Vec<usize> = (0..runs.len())
            .filter(|&r| runs[r].last().is_some_and(|(at, _)| k - at <= GAP + 1))
            .collect();
        let mut pairs = Vec::new();
        for &r in &open {
            if let Some((_, last)) = runs[r].last() {
                for (f, find) in finds.iter().enumerate() {
                    let likeness = last.likeness(find);
                    if likeness > 0.0 {
                        pairs.push((likeness, r, f));
                    }
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut taken_run = vec![false; runs.len()];
        let mut taken_find = vec![false; finds.len()];
        for (_, r, f) in pairs {
            if taken_run[r] || taken_find[f] {
                continue;
            }
            taken_run[r] = true;
            taken_find[f] = true;
            let run = &mut runs[r];
            let missing = k - run.start - run.finds.len();
            run.finds.extend(std::iter::repeat_n(None, missing));
            run.finds.push(Some(finds[f]));
        }
        for (f, find) in finds.into_iter().enumerate() {
            if !taken_find[f] {
                runs.push(Run {
                    start: k,
                    finds: vec![Some(find)],
                });
            }
        }
    }
    // A face found once in a clip of several samples is a false find.
    if seen.len() > 1 {
        runs.retain(|run| run.found() > 1);
    }
    let mut samples: Vec<Vec<Face>> = vec![Vec::new(); seen.len()];
    for (id, run) in runs.iter().enumerate() {
        let filled = fill(&run.finds);
        let smooth = smoothed(&filled);
        let id = u32::try_from(id).unwrap_or(u32::MAX);
        for (k, seen) in smooth.into_iter().enumerate() {
            samples[run.start + k].push(Face { id, seen });
        }
    }
    FaceTrack { samples }
}

/// `finds` with each gap filled on the straight line between the finds
/// around it. The first and last are finds.
fn fill(finds: &[Option<Seen>]) -> Vec<Seen> {
    let mut out = Vec::with_capacity(finds.len());
    let mut before: Option<(usize, Seen)> = None;
    for (k, find) in finds.iter().enumerate() {
        if let Some(find) = find {
            if let Some((at, from)) = before {
                for gap in at + 1..k {
                    #[allow(clippy::cast_precision_loss)]
                    let share = (gap - at) as f32 / (k - at) as f32;
                    out.push(from.toward(find, share));
                }
            }
            out.push(*find);
            before = Some((k, *find));
        }
    }
    out
}

/// Each find the mean of itself twice and its two neighbours; the ends as
/// they are.
fn smoothed(finds: &[Seen]) -> Vec<Seen> {
    let mut out = finds.to_vec();
    for k in 1..finds.len().saturating_sub(1) {
        let around = finds[k - 1].toward(&finds[k + 1], 0.5);
        out[k] = finds[k].toward(&around, 0.5);
    }
    out
}

impl FaceTrack {
    /// The faces at `place`, a sample number that may fall between two:
    /// each face in both samples moved on the straight line between them,
    /// one in only the earlier fading out toward the later and one in only
    /// the later fading in. A place before the first sample or past the
    /// last is that sample; one that is not a number is the first.
    #[must_use]
    pub fn at(&self, place: f64) -> Vec<FaceAt> {
        let Some(last) = self.samples.len().checked_sub(1) else {
            return Vec::new();
        };
        #[allow(clippy::cast_precision_loss)]
        let place = if place.is_finite() {
            place.clamp(0.0, last as f64)
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let below = place.floor() as usize;
        let above = (below + 1).min(last);
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let share = (place - below as f64) as f32;
        let (early, late) = (&self.samples[below], &self.samples[above]);
        let mut faces = Vec::with_capacity(early.len().max(late.len()));
        for face in early {
            match late.iter().find(|other| other.id == face.id) {
                Some(other) => faces.push(FaceAt {
                    face: Face {
                        id: face.id,
                        seen: face.seen.toward(&other.seen, share),
                    },
                    weight: 1.0,
                }),
                None => faces.push(FaceAt {
                    face: *face,
                    weight: 1.0 - share,
                }),
            }
        }
        for face in late {
            if !early.iter().any(|other| other.id == face.id) {
                faces.push(FaceAt {
                    face: *face,
                    weight: share,
                });
            }
        }
        faces.retain(|face| face.weight > 0.0);
        faces
    }

    /// Whether no sample has a face.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.iter().all(Vec::is_empty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(x: f32, y: f32, side: f32) -> Seen {
        Seen {
            x0: x,
            y0: y,
            x1: x + side,
            y1: y + side,
            score: 0.9,
            points: [(x + side / 2.0, y + side / 2.0); 5],
        }
    }

    #[test]
    fn a_face_is_followed_and_a_missed_sample_is_filled_between() {
        let samples = vec![
            vec![seen(0.1, 0.1, 0.2)],
            vec![seen(0.12, 0.1, 0.2)],
            vec![],
            vec![seen(0.16, 0.1, 0.2)],
            vec![seen(0.18, 0.1, 0.2)],
        ];
        let track = link_faces(&samples);
        assert!(track.samples.iter().all(|faces| faces.len() == 1));
        let ids: Vec<u32> = track.samples.iter().map(|faces| faces[0].id).collect();
        assert!(ids.iter().all(|id| *id == ids[0]));
        // Filled on the line between, then smoothed: still on the line.
        assert!((track.samples[2][0].seen.x0 - 0.14).abs() < 1e-5);
    }

    #[test]
    fn two_faces_keep_their_own_ids_and_a_one_sample_find_is_dropped() {
        let samples = vec![
            vec![seen(0.1, 0.1, 0.2), seen(0.6, 0.1, 0.2)],
            vec![
                seen(0.62, 0.1, 0.2),
                seen(0.11, 0.1, 0.2),
                seen(0.4, 0.7, 0.1),
            ],
            vec![seen(0.12, 0.1, 0.2), seen(0.64, 0.1, 0.2)],
        ];
        let track = link_faces(&samples);
        for faces in &track.samples {
            assert_eq!(faces.len(), 2, "{faces:?}");
        }
        let left = |k: usize| {
            track.samples[k]
                .iter()
                .find(|face| face.seen.x0 < 0.3)
                .unwrap()
                .id
        };
        assert_eq!(left(0), left(1));
        assert_eq!(left(1), left(2));
    }

    #[test]
    fn a_fast_move_is_the_same_face_and_a_long_absence_is_a_new_one() {
        // Moved most of a box's width: no overlap, but its middle is near.
        let fast = link_faces(&[
            vec![seen(0.1, 0.1, 0.2)],
            vec![seen(0.18, 0.1, 0.2)],
            vec![seen(0.26, 0.1, 0.2)],
        ]);
        assert_eq!(fast.samples[0][0].id, fast.samples[2][0].id);
        let mut samples = vec![vec![seen(0.1, 0.1, 0.2)], vec![seen(0.1, 0.1, 0.2)]];
        samples.extend(std::iter::repeat_n(Vec::new(), GAP + 1));
        samples.push(vec![seen(0.1, 0.1, 0.2)]);
        samples.push(vec![seen(0.1, 0.1, 0.2)]);
        let back = link_faces(&samples);
        assert_ne!(back.samples[0][0].id, back.samples[GAP + 3][0].id);
        assert!(back.samples[3].is_empty());
    }

    #[test]
    fn between_samples_a_face_moves_and_one_that_leaves_fades() {
        let track = FaceTrack {
            samples: vec![
                vec![
                    Face {
                        id: 0,
                        seen: seen(0.1, 0.1, 0.2),
                    },
                    Face {
                        id: 1,
                        seen: seen(0.6, 0.1, 0.2),
                    },
                ],
                vec![Face {
                    id: 0,
                    seen: seen(0.2, 0.1, 0.2),
                }],
            ],
        };
        let faces = track.at(0.25);
        assert_eq!(faces.len(), 2);
        assert!((faces[0].face.seen.x0 - 0.125).abs() < 1e-6);
        assert_eq!(faces[0].weight, 1.0);
        assert!((faces[1].weight - 0.75).abs() < 1e-6);
        assert_eq!(track.at(1.0).len(), 1);
        assert_eq!(track.at(f64::NAN).len(), 2);
        assert_eq!(track.at(99.0).len(), 1);
        assert!(FaceTrack::default().at(0.0).is_empty());
    }

    #[test]
    fn unsound_finds_are_dropped_and_a_crowd_keeps_the_largest() {
        let mut bad = seen(0.1, 0.1, 0.2);
        bad.x1 = f32::NAN;
        let mut outside = seen(0.1, 0.1, 0.2);
        outside.points[2] = (1.5, 0.2);
        let crowd: Vec<Seen> = (0..12)
            .map(|k| seen(0.08 * k as f32, 0.0, 0.01 + 0.001 * k as f32))
            .collect();
        let track = link_faces(&[vec![bad, outside], crowd.clone(), crowd]);
        assert!(track.samples[0].is_empty());
        assert_eq!(track.samples[1].len(), MAX_FACES);
        let smallest = track.samples[1]
            .iter()
            .map(|face| face.seen.width())
            .fold(1.0, f32::min);
        assert!(smallest > 0.0139, "{smallest}");
    }

    #[test]
    fn a_single_sample_keeps_its_faces() {
        let track = link_faces(&[vec![seen(0.1, 0.1, 0.2)]]);
        assert_eq!(track.samples[0].len(), 1);
        assert!(!track.is_empty());
        assert!(link_faces(&[]).is_empty());
    }
}
