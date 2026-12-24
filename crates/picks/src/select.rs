//! Click-to-select on one frame of a clip, and finding a face, a body or a
//! hand on it: the frame is decoded upright as RGB, MobileSAM reads it
//! once and then turns each new set of taps into a mask at once, and a
//! detector gives boxes. What is found is given back in the clip's own
//! picture (-1 to 1, y up), and from there on the canvas.

use std::path::{Path, PathBuf};

use cutlass_effects::Selection;
use cutlass_engine::{DecodedFrame, DisplayQuarter, ReaderFactory};
use cutlass_model::{Draft, Micros, Segment, TimeRange};
use cutlass_picture::Picture;
use cutlass_vision::{Click, Compute, Detector, Found, Image, Mask, MobileSam, Part, Selector};

use crate::Refused;

/// One frame of one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameKey {
    pub path: PathBuf,
    /// The source time of the frame.
    pub source: Micros,
}

/// A tap in a clip's own picture (-1 to 1, y up) that keeps what is under
/// it or takes it out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipClick {
    pub clip: (f64, f64),
    pub keep: bool,
}

/// The selection model and the frame it last read, so a new tap on the
/// same frame only runs the small decoder.
pub struct SelectModel {
    sam: MobileSam,
    read: Option<FrameKey>,
    size: (u32, u32),
    /// The frame read, as RGB, for snapping a mask to its edges.
    rgb: Vec<u8>,
}

impl SelectModel {
    /// Load MobileSAM from `dir`, on `compute`. Slow: a job does it.
    ///
    /// # Errors
    ///
    /// [`Refused`] when its weights are missing or do not load.
    pub fn load(dir: &Path, compute: Compute) -> Result<Self, Refused> {
        let sam = MobileSam::load(dir, compute).map_err(|error| {
            cutlass_logger::error!("selection model: {error}");
            Refused::new("the selection model could not be loaded")
        })?;
        Ok(Self {
            sam,
            read: None,
            size: (0, 0),
            rgb: Vec::new(),
        })
    }

    /// Whether the model holds `key`'s frame, so a tap there is quick.
    #[must_use]
    pub fn holds(&self, key: &FrameKey) -> bool {
        self.read.as_ref() == Some(key)
    }

    /// Read `key`'s frame unless the model already holds it.
    ///
    /// # Errors
    ///
    /// [`Refused`] when the frame cannot be read or the model fails.
    pub fn encode(&mut self, readers: &ReaderFactory, key: &FrameKey) -> Result<(), Refused> {
        if self.holds(key) {
            return Ok(());
        }
        let (width, height, rgb) = frame_rgb(readers, key)?;
        self.read = None;
        self.sam
            .encode(&Image {
                width,
                height,
                rgb: &rgb,
            })
            .map_err(|error| {
                cutlass_logger::error!("select object: {error:?}");
                Refused::new("the object could not be found")
            })?;
        self.read = Some(key.clone());
        self.size = (width, height);
        self.rgb = rgb;
        Ok(())
    }

    /// The mask for `clicks` on `key`'s frame, read first if need be.
    ///
    /// # Errors
    ///
    /// [`Refused`] when the frame cannot be read or the model fails.
    pub fn mask(
        &mut self,
        readers: &ReaderFactory,
        key: &FrameKey,
        clicks: &[ClipClick],
    ) -> Result<Mask, Refused> {
        self.encode(readers, key)?;
        let (width, height) = self.size;
        let clicks = source_clicks(clicks, width, height);
        self.sam.select(&clicks).map_err(|error| {
            cutlass_logger::error!("select object: {error:?}");
            Refused::new("the object could not be found")
        })
    }

    /// The selection `clicks` make on `key`'s frame, to store on its clip.
    ///
    /// # Errors
    ///
    /// [`Refused`] when the frame cannot be read or the model fails.
    pub fn select(
        &mut self,
        readers: &ReaderFactory,
        key: &FrameKey,
        clicks: &[ClipClick],
    ) -> Result<Selection, Refused> {
        let mask = self.mask(readers, key, clicks)?;
        Selection::from_alpha(mask.width, mask.height, &mask.alpha, key.source)
            .ok_or_else(|| Refused::new("the object could not be found"))
    }

    /// The selection that `clicks` and the box `area` (two opposite
    /// corners in the clip's own picture, -1 to 1, y up) make on `key`'s
    /// frame; a box alone is enough.
    ///
    /// # Errors
    ///
    /// [`Refused`] when the frame cannot be read, there is no tap and no
    /// box, or nothing is found.
    pub fn select_in(
        &mut self,
        readers: &ReaderFactory,
        key: &FrameKey,
        clicks: &[ClipClick],
        area: Option<ClipBox>,
        snap: bool,
    ) -> Result<Selection, Refused> {
        self.encode(readers, key)?;
        let (width, height) = self.size;
        let taps = source_clicks(clicks, width, height);
        let area = area.map(|(low, high)| {
            let corners = source_clicks(
                &[
                    ClipClick {
                        clip: low,
                        keep: true,
                    },
                    ClipClick {
                        clip: high,
                        keep: true,
                    },
                ],
                width,
                height,
            );
            [corners[0].x, corners[0].y, corners[1].x, corners[1].y]
        });
        let mut mask = self.sam.select_in(&taps, area).map_err(|error| {
            cutlass_logger::error!("select object: {error:?}");
            Refused::new("the object could not be found; tap on it or draw a box around it")
        })?;
        if snap {
            mask.alpha = snap_to_edges(&mask.alpha, &self.rgb, width, height);
        }
        Selection::from_alpha(mask.width, mask.height, &mask.alpha, key.source)
            .filter(|selection| selection.selected() > 0)
            .ok_or_else(|| Refused::new("nothing was found there"))
    }

    /// The box around the object `clicks` land on, in the clip's own
    /// picture: the low corner (left, top) then the high one.
    ///
    /// # Errors
    ///
    /// [`Refused`] when nothing is found there.
    pub fn bounds(
        &mut self,
        readers: &ReaderFactory,
        key: &FrameKey,
        clicks: &[ClipClick],
    ) -> Result<ClipBox, Refused> {
        let mask = self.mask(readers, key, clicks)?;
        mask_bounds(&mask)
            .ok_or_else(|| Refused::new("nothing was found there; drag a box instead"))
    }
}

/// `alpha` (0 or 255 a pixel) moved onto the object's own edge. SAM
/// draws its mask at 256 by 256 and stretches it, so the edge wanders off
/// the object by about a cell and takes a rim of the background along, or
/// leaves a bit of the object out.
///
/// The edge moves in from the background or out from the object, a pixel
/// at a time and a cell at most, over pixels that are nearer in colour to
/// the side it takes them to: the object's colour near it, read from well
/// inside the mask, or the background's, read from well outside. So it
/// never opens a hole inside the mask. It stays where the model drew it
/// where the two sides are too alike to tell apart, for how much each
/// varies on its own (a white dress before a pale lake), over a pixel
/// like neither of them (the lace on that dress), and where either side
/// is missing nearby.
#[must_use]
pub fn snap_to_edges(alpha: &[u8], rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let n = w * h;
    if alpha.len() != n || rgb.len() != n * 3 || n == 0 {
        return alpha.to_vec();
    }
    let drawn: Vec<bool> = alpha.iter().map(|a| *a > 127).collect();
    // A cell of SAM's mask stretched to the frame, and one and a half.
    let cell = w.max(h).div_ceil(256).clamp(3, 43);
    let band = (w.max(h) * 3 / 512).clamp(3, 64);
    let reach = band * 3;
    let mut scratch = Vec::new();
    // Inside: no unselected pixel within the band; outside: no selected one.
    let near = |selected: bool, scratch: &mut Vec<f32>| -> Vec<bool> {
        let mut other: Vec<f32> = drawn
            .iter()
            .map(|on| if *on == selected { 0.0 } else { 1.0 })
            .collect();
        box_mean(&mut other, w, h, band, scratch);
        other.iter().map(|share| *share < 1e-6).collect()
    };
    let inside = near(true, &mut scratch);
    let outside = near(false, &mut scratch);
    // Each side's share of the pixels around, its mean colour there, and
    // the mean of its squared length, which gives how much it varies.
    let side_mean = |sure: &[bool], scratch: &mut Vec<f32>| -> [Vec<f32>; 5] {
        let plane = |value: &dyn Fn(usize) -> f32, scratch: &mut Vec<f32>| -> Vec<f32> {
            let mut values: Vec<f32> = (0..n)
                .map(|k| if sure[k] { value(k) } else { 0.0 })
                .collect();
            box_mean(&mut values, w, h, reach, scratch);
            values
        };
        let channel = |k: usize, c: usize| f32::from(rgb[k * 3 + c]);
        [
            plane(&|_| 1.0, scratch),
            plane(&|k| channel(k, 0), scratch),
            plane(&|k| channel(k, 1), scratch),
            plane(&|k| channel(k, 2), scratch),
            plane(
                &|k| (0..3).map(|c| channel(k, c).powi(2)).sum::<f32>(),
                scratch,
            ),
        ]
    };
    let object = side_mean(&inside, &mut scratch);
    let ground = side_mean(&outside, &mut scratch);
    // The side each pixel by the edge belongs to by its colour; the drawn
    // one where colour cannot tell.
    let voted: Vec<bool> = (0..n)
        .map(|k| {
            if inside[k] || outside[k] || object[0][k] < 1e-3 || ground[0][k] < 1e-3 {
                return drawn[k];
            }
            let mean = |side: &[Vec<f32>; 5]| -> [f32; 3] {
                std::array::from_fn(|c| side[c + 1][k] / side[0][k])
            };
            let (on, off) = (mean(&object), mean(&ground));
            let varies = |side: &[Vec<f32>; 5], mean: &[f32; 3]| {
                (side[4][k] / side[0][k] - squared(mean, &[0.0; 3])).max(0.0)
            };
            let apart = squared(&on, &off);
            let spread = varies(&object, &on) + varies(&ground, &off);
            if apart < SNAP_CONTRAST * SNAP_CONTRAST || apart < spread * SNAP_SPREAD {
                return drawn[k];
            }
            let pixel = std::array::from_fn(|c| f32::from(rgb[k * 3 + c]));
            let (to_object, to_ground) = (squared(&pixel, &on), squared(&pixel, &off));
            if to_object.min(to_ground) > apart {
                return drawn[k];
            }
            to_object < to_ground
        })
        .collect();
    let mut moved = drawn.clone();
    for selected in [true, false] {
        spread_edge(&mut moved, &drawn, &voted, selected, (w, h), cell);
    }
    // A pixel moved alone, against most of those around it, goes back.
    let mut share: Vec<f32> = moved.iter().map(|on| f32::from(u8::from(*on))).collect();
    box_mean(&mut share, w, h, (cell / 4).max(1), &mut scratch);
    for k in 0..n {
        if moved[k] != drawn[k] && (share[k] > 0.5) != moved[k] {
            moved[k] = drawn[k];
        }
    }
    fill_new_holes(&mut moved, &drawn, &outside, (w, h));
    moved
        .into_iter()
        .map(|on| if on { 255 } else { 0 })
        .collect()
}

/// The least distance in colour, in levels, between the object and its
/// background for an edge to be found between them.
const SNAP_CONTRAST: f32 = 28.0;

/// How many times the two sides' own variances the squared distance
/// between them must be.
const SNAP_SPREAD: f32 = 2.0;

/// The squared distance between two colours.
fn squared(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// The pixels left, right, above and below `k`.
fn beside(k: usize, (w, h): (usize, usize)) -> impl Iterator<Item = usize> {
    let (x, y) = (k % w, k / w);
    [
        (x > 0).then(|| k - 1),
        (x + 1 < w).then(|| k + 1),
        (y > 0).then(|| k - w),
        (y + 1 < h).then(|| k + w),
    ]
    .into_iter()
    .flatten()
}

/// Grow what `drawn` has as `selected` over the pixels beside it `voted`
/// the same, `steps` pixels at most, in `mask`.
fn spread_edge(
    mask: &mut [bool],
    drawn: &[bool],
    voted: &[bool],
    selected: bool,
    size: (usize, usize),
    steps: usize,
) {
    let free = |mask: &[bool], k: usize| {
        mask[k] != selected && drawn[k] != selected && voted[k] == selected
    };
    let mut edge: Vec<usize> = (0..mask.len())
        .filter(|&k| free(mask, k) && beside(k, size).any(|by| drawn[by] == selected))
        .collect();
    for _ in 0..steps {
        if edge.is_empty() {
            return;
        }
        for &k in &edge {
            mask[k] = selected;
        }
        let mut next: Vec<usize> = edge
            .iter()
            .flat_map(|&k| beside(k, size))
            .filter(|&k| free(mask, k))
            .collect();
        next.sort_unstable();
        next.dedup();
        edge = next;
    }
}

/// Fill the holes in `mask` that `drawn` has none of: unselected pixels
/// closed in by selected ones, unless some were a hole as drawn or lie
/// well outside the object, where the background really shows.
fn fill_new_holes(mask: &mut [bool], drawn: &[bool], outside: &[bool], size: (usize, usize)) {
    let holes = |mask: &[bool]| -> Vec<bool> {
        let (w, h) = size;
        let mut hole: Vec<bool> = mask.iter().map(|on| !on).collect();
        let mut open: Vec<usize> = (0..w)
            .flat_map(|x| [x, (h - 1) * w + x])
            .chain((0..h).flat_map(|y| [y * w, y * w + w - 1]))
            .collect();
        while let Some(k) = open.pop() {
            if std::mem::replace(&mut hole[k], false) {
                open.extend(beside(k, size).filter(|&by| hole[by]));
            }
        }
        hole
    };
    let was = holes(drawn);
    let mut left = holes(mask);
    let (mut hole, mut open) = (Vec::new(), Vec::new());
    for start in 0..mask.len() {
        if !left[start] {
            continue;
        }
        hole.clear();
        open.push(start);
        while let Some(k) = open.pop() {
            if std::mem::replace(&mut left[k], false) {
                hole.push(k);
                open.extend(beside(k, size).filter(|&by| left[by]));
            }
        }
        if !hole.iter().any(|&k| was[k] || outside[k]) {
            for &k in &hole {
                mask[k] = true;
            }
        }
    }
}

/// Each value the mean of the `2 * radius + 1` square around it, the
/// frame's edge repeated past it, row then column.
fn box_mean(values: &mut [f32], width: usize, height: usize, radius: usize, line: &mut Vec<f32>) {
    let pass = |line: &mut Vec<f32>,
                get: &dyn Fn(usize) -> f32,
                len: usize,
                out: &mut dyn FnMut(usize, f32)| {
        line.clear();
        line.extend((0..len).map(get));
        let count = (2 * radius + 1) as f32;
        let at = |i: isize| line[i.clamp(0, len as isize - 1) as usize];
        let mut sum: f32 = (-(radius as isize)..=radius as isize).map(at).sum();
        for i in 0..len {
            out(i, sum / count);
            let i = i as isize;
            sum += at(i + radius as isize + 1) - at(i - radius as isize);
        }
    };
    for y in 0..height {
        let row: Vec<f32> = values[y * width..(y + 1) * width].to_vec();
        pass(line, &|x| row[x], width, &mut |x, v| {
            values[y * width + x] = v
        });
    }
    for x in 0..width {
        let column: Vec<f32> = (0..height).map(|y| values[y * width + x]).collect();
        pass(line, &|y| column[y], height, &mut |y, v| {
            values[y * width + x] = v
        });
    }
}

/// `clicks` in the pixels of a `width` by `height` frame.
#[must_use]
pub fn source_clicks(clicks: &[ClipClick], width: u32, height: u32) -> Vec<Click> {
    #[allow(clippy::cast_precision_loss)]
    let (w, h) = (width as f32, height as f32);
    clicks
        .iter()
        .map(|click| {
            let (u, v) = click.clip;
            #[allow(clippy::cast_possible_truncation)]
            let (x, y) = (((u as f32) + 1.0) * 0.5 * w, (1.0 - (v as f32)) * 0.5 * h);
            Click {
                x: x.clamp(0.0, w),
                y: y.clamp(0.0, h),
                keep: click.keep,
            }
        })
        .collect()
}

/// The selected pixels' bounds in the picture's own -1 to 1, y up, as the
/// low corner (left, top) then the high one (right, bottom).
#[must_use]
pub fn mask_bounds(mask: &Mask) -> Option<ClipBox> {
    alpha_bounds(mask.width, mask.height, &mask.alpha)
}

/// [`mask_bounds`] of `alpha`, a byte a pixel of a `width` by `height`
/// picture, nonzero selected.
#[must_use]
pub fn alpha_bounds(width: u32, height: u32, alpha: &[u8]) -> Option<ClipBox> {
    let (w, h) = (width as usize, height as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (i, &a) in alpha.iter().enumerate().take(w * h) {
        if a != 0 {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    if x0 == usize::MAX {
        return None;
    }
    #[allow(clippy::cast_precision_loss)]
    let to = |x: usize, y: usize| {
        (
            x as f64 / w as f64 * 2.0 - 1.0,
            1.0 - y as f64 / h as f64 * 2.0,
        )
    };
    Some((to(x0, y0), to(x1, y1)))
}

/// Find every `part` on `key`'s frame: boxes in the frame's pixels, surest
/// first, and the frame's width and height.
///
/// # Errors
///
/// [`Refused`] when the frame cannot be read or the detector fails.
pub fn find_parts(
    detector: &Detector,
    readers: &ReaderFactory,
    key: &FrameKey,
) -> Result<(Vec<Found>, u32, u32), Refused> {
    let name = part_name(detector.part());
    let (width, height, rgb) = frame_rgb(readers, key)?;
    let found = detector
        .find(&Image {
            width,
            height,
            rgb: &rgb,
        })
        .map_err(|error| {
            cutlass_logger::error!("find the {name}: {error:?}");
            Refused::new(format!("the {name} could not be found"))
        })?;
    Ok((found, width, height))
}

/// A box in a picture, as fractions of it from the top left: left, top,
/// right, bottom.
pub type FaceBox = [f64; 4];

/// The frames of a video [`face_focus`] looks at.
const FOCUS_LOOKS: i64 = 5;

/// Where a crop that shows `window` of the picture (fractions of its width
/// and height) should have its middle to keep the faces of a clip in view,
/// as fractions from the top left. `find` answers with a frame's faces;
/// `None` for one that cannot be read. A few frames spread over `range` are
/// looked at, or its first for a `still`, until `until`, though always one.
/// `None` when no face was found.
pub fn face_focus(
    range: &TimeRange,
    still: bool,
    window: (f64, f64),
    until: std::time::Instant,
    find: &mut dyn FnMut(Micros) -> Option<Vec<FaceBox>>,
) -> Option<(f64, f64)> {
    let looks = if still { 1 } else { FOCUS_LOOKS };
    let mut seen = Vec::new();
    // The middle first, so a look cut short has the likeliest frame.
    for n in [2, 0, 4, 1, 3].into_iter().take(looks as usize) {
        if n != 2 && std::time::Instant::now() >= until {
            break;
        }
        let into = if still {
            0
        } else {
            range.duration.0.max(0) / (2 * FOCUS_LOOKS) * (2 * n + 1)
        };
        seen.extend(find(Micros(range.start.0.saturating_add(into))));
    }
    focus_of(&seen, window)
}

/// The middle of the faces of `frames` when a `window` can hold them all,
/// else of the largest of each. A face under a quarter of the largest's
/// area is a passer-by and does not count.
fn focus_of(frames: &[Vec<FaceBox>], window: (f64, f64)) -> Option<(f64, f64)> {
    let area = |face: &FaceBox| (face[2] - face[0]).max(0.0) * (face[3] - face[1]).max(0.0);
    let faces = || frames.iter().flatten();
    let largest = faces().map(area).fold(0.0, f64::max);
    if largest <= 0.0 {
        return None;
    }
    let around = |faces: &mut dyn Iterator<Item = &FaceBox>| {
        faces.fold([1.0_f64, 1.0, 0.0, 0.0], |all, face| {
            [
                all[0].min(face[0]),
                all[1].min(face[1]),
                all[2].max(face[2]),
                all[3].max(face[3]),
            ]
        })
    };
    let middle = |face: [f64; 4]| ((face[0] + face[2]) / 2.0, (face[1] + face[3]) / 2.0);
    let all = around(&mut faces().filter(|face| area(face) >= largest / 4.0));
    if all[2] - all[0] <= window.0 && all[3] - all[1] <= window.1 {
        return Some(middle(all));
    }
    let mut first: Vec<(f64, f64)> = frames
        .iter()
        .filter_map(|frame| frame.iter().max_by(|a, b| area(a).total_cmp(&area(b))))
        .filter(|face| area(face) >= largest / 4.0)
        .map(|face| middle(*face))
        .collect();
    let mut along = |axis: fn(&(f64, f64)) -> f64| {
        first.sort_by(|a, b| axis(a).total_cmp(&axis(b)));
        first.get(first.len() / 2).map(axis)
    };
    Some((along(|at| at.0)?, along(|at| at.1)?))
}

/// What to call `part` in a sentence.
#[must_use]
pub fn part_name(part: Part) -> &'static str {
    match part {
        Part::Face => "face",
        Part::Body => "body",
        Part::Hand => "hand",
    }
}

/// A box in a clip's own picture (-1 to 1, y up): its low corner (left,
/// top) then its high one (right, bottom).
pub type ClipBox = ((f64, f64), (f64, f64));

/// A box on the canvas: its top left and bottom right, in canvas pixels.
pub type CanvasBox = ((f64, f64), (f64, f64));

/// A found box in a `width` by `height` frame, as a box on the canvas
/// around where that frame is drawn.
#[must_use]
pub fn canvas_box(
    back: &impl Fn((f64, f64)) -> (f64, f64),
    found: &Found,
    width: u32,
    height: u32,
) -> CanvasBox {
    let (w, h) = (f64::from(width.max(1)), f64::from(height.max(1)));
    let clip = |x: f32, y: f32| (f64::from(x) / w * 2.0 - 1.0, 1.0 - f64::from(y) / h * 2.0);
    let corners = [
        clip(found.x0, found.y0),
        clip(found.x1, found.y0),
        clip(found.x1, found.y1),
        clip(found.x0, found.y1),
    ]
    .map(back);
    bounds_of(corners)
}

/// The box on the canvas around a box in the clip's own picture, given by
/// its low and high corners.
#[must_use]
pub fn canvas_box_of_clip(
    back: &impl Fn((f64, f64)) -> (f64, f64),
    (low, high): ClipBox,
) -> CanvasBox {
    bounds_of([low, (high.0, low.1), high, (low.0, high.1)].map(back))
}

fn bounds_of(corners: [(f64, f64); 4]) -> CanvasBox {
    let min = |v: [f64; 4]| v.into_iter().fold(f64::INFINITY, f64::min);
    let max = |v: [f64; 4]| v.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let (xs, ys) = (corners.map(|p| p.0), corners.map(|p| p.1));
    ((min(xs), min(ys)), (max(xs), max(ys)))
}

/// Of `boxes`, surest first, the one whose middle is nearest `hint`, or the
/// surest with no hint.
#[must_use]
pub fn nearest(boxes: &[CanvasBox], hint: Option<(f64, f64)>) -> Option<CanvasBox> {
    let Some((hx, hy)) = hint else {
        return boxes.first().copied();
    };
    boxes.iter().copied().min_by(|a, b| {
        let distance = |((x0, y0), (x1, y1)): CanvasBox| {
            ((x0 + x1) / 2.0 - hx).powi(2) + ((y0 + y1) / 2.0 - hy).powi(2)
        };
        distance(*a).total_cmp(&distance(*b))
    })
}

/// The map from `segment`'s own picture (-1 to 1, y up) to canvas pixels
/// at `time`: the inverse of [`cutlass_eval::clip_point`], which is affine.
#[must_use]
pub fn canvas_of_clip(
    draft: &Draft,
    segment: &Segment,
    time: Micros,
    canvas: (u32, u32),
) -> Option<impl Fn((f64, f64)) -> (f64, f64) + Send + use<>> {
    let at = |x, y| cutlass_eval::clip_point(draft, segment, time, canvas, x, y);
    let o = at(0.0, 0.0)?;
    let ex = at(1.0, 0.0)?;
    let ey = at(0.0, 1.0)?;
    // clip = o + x * a + y * b, with a and b the columns.
    let (a, b) = ((ex.0 - o.0, ex.1 - o.1), (ey.0 - o.0, ey.1 - o.1));
    let det = a.0 * b.1 - b.0 * a.1;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    Some(move |(u, v): (f64, f64)| {
        let (du, dv) = (u - o.0, v - o.1);
        ((du * b.1 - b.0 * dv) / det, (a.0 * dv - du * a.1) / det)
    })
}

/// The picture of `key` as RGB, upright as the file asks it to be shown.
///
/// # Errors
///
/// [`Refused`] when the frame cannot be read.
pub fn frame_rgb(readers: &ReaderFactory, key: &FrameKey) -> Result<(u32, u32, Vec<u8>), Refused> {
    let unreadable = || Refused::new("the clip's frame could not be read");
    let mut media = readers.open(&key.path).map_err(|_| unreadable())?;
    let display = media.info().display;
    let length = media
        .info()
        .duration
        .map_or(i64::MAX / 2, |end| end.0.max(1));
    let held = media
        .decode_at(key.source, &TimeRange::new(0, length))
        .map_err(|_| unreadable())?;
    let frame: &DecodedFrame = &held.frame;
    let Ok(Picture::Cpu(picture)) = cutlass_engine::decoded_picture(frame) else {
        return Err(unreadable());
    };
    let (width, height) = (picture.width(), picture.height());
    Ok(upright(width, height, picture.rgba(), display))
}

/// RGBA `width` by `height` as RGB, turned by `display`.
#[must_use]
pub fn upright(
    width: u32,
    height: u32,
    rgba: &[u8],
    display: DisplayQuarter,
) -> (u32, u32, Vec<u8>) {
    let (w, h) = (width as usize, height as usize);
    let (out_w, out_h) = match display {
        DisplayQuarter::Clockwise90 | DisplayQuarter::Clockwise270 => (h, w),
        DisplayQuarter::Zero | DisplayQuarter::Half => (w, h),
    };
    let mut rgb = vec![0; out_w * out_h * 3];
    for y in 0..h {
        for x in 0..w {
            let (ox, oy) = match display {
                DisplayQuarter::Zero => (x, y),
                DisplayQuarter::Clockwise90 => (h - 1 - y, x),
                DisplayQuarter::Half => (w - 1 - x, h - 1 - y),
                DisplayQuarter::Clockwise270 => (y, w - 1 - x),
            };
            let from = (y * w + x) * 4;
            let to = (oy * out_w + ox) * 3;
            if let (Some(source), Some(target)) =
                (rgba.get(from..from + 3), rgb.get_mut(to..to + 3))
            {
                target.copy_from_slice(source);
            }
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    (out_w as u32, out_h as u32, rgb)
}

#[cfg(test)]
mod tests {
    use cutlass_model::MaterialVideo;

    use super::*;

    #[test]
    fn a_loose_mask_snaps_to_the_object_edge() {
        let (w, h) = (120_u32, 100_u32);
        let mut rgb = vec![200_u8; (w * h * 3) as usize];
        let mut loose = vec![0_u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let at = (y * w + x) as usize;
                if (40..80).contains(&x) && (30..70).contains(&y) {
                    rgb[at * 3..at * 3 + 3].copy_from_slice(&[30, 40, 160]);
                }
                // The model's mask: the square and a rim of 3 around it.
                if (37..83).contains(&x) && (27..73).contains(&y) {
                    loose[at] = 255;
                }
            }
        }
        let snapped = snap_to_edges(&loose, &rgb, w, h);
        let wrong = |mask: &[u8]| {
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .filter(|&(x, y)| {
                    let inside = (40..80).contains(&x) && (30..70).contains(&y);
                    (mask[(y * w + x) as usize] > 0) != inside
                })
                .count()
        };
        assert!(wrong(&loose) > 400);
        assert!(wrong(&snapped) < 60, "{} pixels off", wrong(&snapped));
        // A frame of one colour has no edge to snap to: the mask stays.
        let flat = vec![90_u8; (w * h * 3) as usize];
        assert!(wrong(&snap_to_edges(&loose, &flat, w, h)) > 400);
    }

    /// The unselected pixels of `mask` that the frame's border does not
    /// reach.
    fn holes(mask: &[u8], w: usize, h: usize) -> usize {
        let mut free: Vec<bool> = mask.iter().map(|a| *a == 0).collect();
        let mut open: Vec<usize> = (0..w * h)
            .filter(|k| k % w == 0 || k % w == w - 1 || k / w == 0 || k / w == h - 1)
            .collect();
        while let Some(k) = open.pop() {
            if std::mem::replace(&mut free[k], false) {
                open.extend(beside(k, (w, h)));
            }
        }
        free.iter().filter(|free| **free).count()
    }

    #[test]
    fn a_pale_object_on_a_pale_ground_is_not_bitten() {
        // A white dress with darker lace all over it, before a pale lake
        // that is nearer the lace than the white is.
        let (w, h) = (300_usize, 300_usize);
        let dress = |x: usize, y: usize| (80..220).contains(&x) && (60..260).contains(&y);
        let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729) % 13) as u8;
        let mut rgb = vec![0; w * h * 3];
        let mut loose = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                let level = if !dress(x, y) {
                    206 + noise(x, y)
                } else if (x / 4 + y / 3) % 3 == 0 {
                    188 + noise(x, y)
                } else {
                    240 + noise(x, y)
                };
                let k = y * w + x;
                rgb[k * 3..k * 3 + 3].copy_from_slice(&[level, level, level]);
                loose[k] = if dress(x, y) { 255 } else { 0 };
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let snapped = snap_to_edges(&loose, &rgb, w as u32, h as u32);
        assert_eq!(holes(&snapped, w, h), 0);
        let moved = snapped.iter().zip(&loose).filter(|(a, b)| a != b).count();
        assert!(moved < 70, "{moved} pixels moved along an edge of 680");
    }

    #[test]
    fn detail_by_a_clear_edge_opens_no_hole_and_the_edge_moves_a_little_only() {
        // A bright square with spots of the ground's own colour just inside
        // its edge, and a mask that leaves a wide strip of ground on.
        let (w, h) = (200_usize, 200_usize);
        let square = |x: usize, y: usize| (50..150).contains(&x) && (50..150).contains(&y);
        let mut rgb = vec![40; w * h * 3];
        let mut loose = vec![0; w * h];
        for y in 0..h {
            for x in 0..w {
                let k = y * w + x;
                let spot = (51..53).contains(&x) && y % 8 < 2;
                if square(x, y) && !spot {
                    rgb[k * 3..k * 3 + 3].copy_from_slice(&[230, 230, 230]);
                }
                if square(x, y) || ((150..170).contains(&x) && (50..150).contains(&y)) {
                    loose[k] = 255;
                }
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let snapped = snap_to_edges(&loose, &rgb, w as u32, h as u32);
        assert_eq!(holes(&snapped, w, h), 0);
        for y in 60..140 {
            let row = &snapped[y * w..(y + 1) * w];
            assert!(row[53..150].iter().all(|a| *a == 255), "row {y}");
            // The strip gives way by a cell of the model's mask at most.
            assert!(row[160] == 255, "row {y} moved over 10 pixels");
        }
    }

    #[test]
    fn a_fill_keeps_the_faces_or_the_main_one_in_view() {
        let soon = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let range = TimeRange::new(1_000_000, 10_000_000);
        let wide = (1.0, 0.316);
        let look = |window, still, until, face: &dyn Fn(i64) -> Vec<FaceBox>| {
            let mut asked = Vec::new();
            let focus = face_focus(&range, still, window, until, &mut |at| {
                asked.push(at.0);
                Some(face(at.0))
            });
            (focus, asked)
        };
        let near = |focus: Option<(f64, f64)>, (x, y): (f64, f64)| {
            focus.is_some_and(|at| (at.0 - x).abs() < 1e-9 && (at.1 - y).abs() < 1e-9)
        };
        // A portrait's face in the top third, and a passer-by far below.
        let (focus, mut asked) = look(wide, false, soon, &|_| {
            vec![[0.3, 0.1, 0.7, 0.3], [0.1, 0.8, 0.15, 0.83]]
        });
        assert!(near(focus, (0.5, 0.2)), "{focus:?}");
        asked.sort_unstable();
        assert_eq!(
            asked,
            [2_000_000, 4_000_000, 6_000_000, 8_000_000, 10_000_000],
            "only the part the clip plays"
        );
        // Two people a window holds are both kept; too far apart, one is.
        let pair = |gap: f64| vec![[0.1, 0.2, 0.3, 0.4], [gap, 0.2, gap + 0.21, 0.4]];
        let (focus, _) = look((0.6, 1.0), true, soon, &|_| pair(0.45));
        assert!(near(focus, (0.38, 0.3)), "{focus:?}");
        let (focus, asked) = look((0.3, 1.0), true, soon, &|_| pair(0.7));
        assert!(near(focus, (0.805, 0.3)), "{focus:?}");
        assert_eq!(asked, [1_000_000]);
        // Out of time it still looks once, and no face is no focus.
        let late = std::time::Instant::now();
        let (focus, asked) = look(wide, false, late, &|_| Vec::new());
        assert_eq!((focus, asked.len()), (None, 1));
    }

    #[test]
    fn a_mask_is_boxed_in_the_pictures_own_terms() {
        // A 4 by 2 frame with its right top pixel and the one under it set.
        let mut alpha = vec![0; 8];
        alpha[3] = 255;
        alpha[7] = 255;
        let mask = Mask {
            width: 4,
            height: 2,
            alpha,
            score: 1.0,
        };
        assert_eq!(mask_bounds(&mask), Some(((0.5, 1.0), (1.0, -1.0))));
        let empty = Mask {
            alpha: vec![0; 8],
            ..mask
        };
        assert_eq!(mask_bounds(&empty), None);
    }

    #[test]
    fn the_canvas_of_a_clip_point_is_where_that_point_is_drawn() {
        let mut draft = Draft::empty("draft");
        draft.canvas_config.width = 1920;
        draft.canvas_config.height = 1080;
        draft.materials.videos.push(MaterialVideo {
            id: "m".into(),
            width: 1920,
            height: 1080,
            ..MaterialVideo::default()
        });
        let mut segment = Segment::new("v", "m", TimeRange::new(0, 1_000_000));
        segment.clip.transform.x = 0.25;
        segment.clip.transform.y = -0.1;
        segment.clip.rotation = 20.0;
        segment.uniform_scale.value = 0.5;
        draft.tracks[0].segments.push(segment.clone());
        let canvas = (1920, 1080);
        let back = canvas_of_clip(&draft, &segment, Micros(0), canvas).expect("a map");
        for point in [(0.0, 0.0), (1.0, 1.0), (-1.0, 0.5), (0.3, -0.7)] {
            let (x, y) = back(point);
            let again =
                cutlass_eval::clip_point(&draft, &segment, Micros(0), canvas, x, y).unwrap();
            assert!(
                (again.0 - point.0).abs() < 1e-9 && (again.1 - point.1).abs() < 1e-9,
                "{point:?} -> ({x}, {y}) -> {again:?}"
            );
        }
    }

    #[test]
    fn of_several_found_the_one_nearest_the_follower_is_boxed() {
        let boxes = [((0.0, 0.0), (10.0, 10.0)), ((100.0, 100.0), (120.0, 120.0))];
        assert_eq!(nearest(&boxes, None), Some(boxes[0]));
        assert_eq!(nearest(&boxes, Some((105.0, 90.0))), Some(boxes[1]));
        assert_eq!(nearest(&[], Some((1.0, 1.0))), None);
        // A frame drawn as it is: its pixels are canvas pixels.
        let same = |(u, v): (f64, f64)| ((u + 1.0) * 960.0, (1.0 - v) * 540.0);
        let found = Found {
            x0: 100.0,
            y0: 50.0,
            x1: 300.0,
            y1: 250.0,
            score: 0.9,
        };
        let ((x0, y0), (x1, y1)) = canvas_box(&same, &found, 1920, 1080);
        for (got, want) in [(x0, 100.0), (y0, 50.0), (x1, 300.0), (y1, 250.0)] {
            assert!((got - want).abs() < 1e-9, "{got} for {want}");
        }
        let ((x0, y0), (x1, y1)) = canvas_box_of_clip(&same, ((-1.0, 1.0), (0.0, 0.0)));
        assert_eq!((x0, y0, x1, y1), (0.0, 0.0, 960.0, 540.0));
    }

    #[test]
    fn taps_are_read_in_the_frames_pixels_and_kept_inside_it() {
        let clicks = source_clicks(
            &[
                ClipClick {
                    clip: (0.0, 0.0),
                    keep: true,
                },
                ClipClick {
                    clip: (-2.0, 1.0),
                    keep: false,
                },
            ],
            200,
            100,
        );
        assert_eq!(
            (clicks[0].x, clicks[0].y, clicks[0].keep),
            (100.0, 50.0, true)
        );
        assert_eq!(
            (clicks[1].x, clicks[1].y, clicks[1].keep),
            (0.0, 0.0, false)
        );
    }

    #[test]
    fn a_quarter_turned_frame_is_read_upright() {
        // Two pixels side by side, red then green.
        let rgba = [255, 0, 0, 255, 0, 255, 0, 255];
        assert_eq!(
            upright(2, 1, &rgba, DisplayQuarter::Zero),
            (2, 1, vec![255, 0, 0, 0, 255, 0])
        );
        // Turned clockwise, red is on top.
        assert_eq!(
            upright(2, 1, &rgba, DisplayQuarter::Clockwise90),
            (1, 2, vec![255, 0, 0, 0, 255, 0])
        );
        assert_eq!(
            upright(2, 1, &rgba, DisplayQuarter::Half),
            (2, 1, vec![0, 255, 0, 255, 0, 0])
        );
        assert_eq!(
            upright(2, 1, &rgba, DisplayQuarter::Clockwise270),
            (1, 2, vec![0, 255, 0, 255, 0, 0])
        );
    }
}
