//! NanoTrack V3 (HonglinChu/SiamTrackers, Apache-2.0, about 541 thousand
//! weights), a learned box tracker, on `cutlass-ml`, read from its two ONNX
//! files as its authors publish them.
//!
//! The backbone is a MobileNetV3-small cut after its 96-channel stage: a
//! 3×3 stem at stride 2, then nine inverted residual blocks (a 1×1 out, a
//! depthwise 3×3 or 5×5, a squeeze-and-excite on most, a 1×1 back, added
//! to what came in when the shape stays). It reads a crop as blue, green
//! and red from 0 to 255, unscaled: a 127 square template gives an 8×8
//! map, a 255 square search window a 16×16 one, 96 channels each.
//!
//! The head matches the template's map against the search window's twice
//! over, once for the box and once for the score. Per pixel: each of the
//! template's 64 cells is a 96-value kernel, and every search pixel's dot
//! product with each gives a 64-channel map, weighed by a channel attention
//! and narrowed to 15×15 by a depthwise 2×2. Depthwise: the template's
//! middle 4×4 is a 96-channel filter run over the search map with one pixel
//! of padding, also 15×15. The two are put side by side, brought back to
//! 96 channels, and run through six depthwise 3×3 and 1×1 pairs to two
//! scores (target, not target) and four distances (left, top, right,
//! bottom, through `exp`) at each of 15×15 cells 16 pixels apart.
//!
//! [`BoxTracker`] is the authors' tracker around the network: the crops
//! cut with context, the scale and aspect penalty, the cosine window and
//! the smoothed size.
//!
//! Maps are kept channels last. The files' convolutions are taken in their
//! order and checked against the shape each step expects; the two whose
//! filters come from the template are built from it.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use cutlass_ml::{Conv2d, Linear, MlError, Node, Onnx, Precision, Size, Window};

use crate::convs::Convs;
use crate::{ModelCredit, VisionError};

/// The two files, in the folder passed to [`NanoTrack::load`].
pub const TRACK_BACKBONE: &str = "nanotrack_backbone.onnx";
pub const TRACK_HEAD: &str = "nanotrack_head.onnx";

/// NanoTrack V3, which the packages carry for tracking.
pub const NANOTRACK_CREDIT: ModelCredit = ModelCredit {
    name: "NanoTrack V3",
    author: "Honglin Chu",
    license: "Apache License 2.0",
    link: "https://github.com/HonglinChu/SiamTrackers",
    text: include_str!("nanotrack/LICENSE.txt"),
};

/// The template's and the search window's sides.
pub const EXEMPLAR: usize = 127;
pub const INSTANCE: usize = 255;
/// The head's map side, and the search-window pixels between its cells.
pub const OUTPUT: usize = 15;
const STRIDE: f64 = 16.0;
/// The backbone's channels, and the per-pixel match's.
const CHANNELS: usize = 96;
const CELLS: usize = 64;
/// The template map's side, and the middle the depthwise match keeps.
const TEMPLATE_SIDE: usize = 8;
const MIDDLE: std::ops::Range<usize> = 2..6;

/// The tracker's settings, from the authors' `configv3.yaml`.
const CONTEXT: f64 = 0.5;
const PENALTY_K: f64 = 0.138;
const WINDOW_INFLUENCE: f64 = 0.455;
const LR: f64 = 0.348;

fn hard_sigmoid(x: f32) -> f32 {
    (x / 6.0 + 0.5).clamp(0.0, 1.0)
}

fn hard_swish(values: &mut [f32]) {
    for value in values {
        *value *= hard_sigmoid(*value);
    }
}

fn relu(values: &mut [f32]) {
    for value in values {
        *value = value.max(0.0);
    }
}

fn relu6(values: &mut [f32]) {
    for value in values {
        *value = value.clamp(0.0, 6.0);
    }
}

/// Each channel's mean over the map.
fn mean_pool(map: &[f32], size: Size) -> Vec<f32> {
    let mut sums = vec![0.0; size.channels];
    for pixel in map.chunks_exact(size.channels) {
        for (sum, value) in sums.iter_mut().zip(pixel) {
            *sum += value;
        }
    }
    let pixels = (size.height * size.width) as f32;
    sums.iter().map(|sum| sum / pixels).collect()
}

/// Multiplies each pixel's channels by `weights`.
fn scale_channels(map: &mut [f32], weights: &[f32]) {
    for pixel in map.chunks_exact_mut(weights.len()) {
        for (value, weight) in pixel.iter_mut().zip(weights) {
            *value *= weight;
        }
    }
}

/// The backbone's squeeze-and-excite: a mean, two fully connected layers
/// with a ReLU between, a hard sigmoid.
struct Squeeze {
    down: Linear,
    up: Linear,
}

impl Squeeze {
    fn forward(&self, map: &mut [f32], size: Size) -> Result<(), MlError> {
        let mut middle = self.down.forward(&mean_pool(map, size), 1)?;
        relu(&mut middle);
        let mut weights = self.up.forward(&middle, 1)?;
        for weight in &mut weights {
            *weight = hard_sigmoid(*weight);
        }
        scale_channels(map, &weights);
        Ok(())
    }
}

/// The file's fully connected layers, taken in order.
struct Gemms<'a> {
    onnx: &'a Onnx,
    nodes: std::vec::IntoIter<&'a Node>,
}

impl Gemms<'_> {
    fn next(&mut self, inputs: usize, outputs: usize) -> Result<Linear, MlError> {
        let node = self.nodes.next().ok_or(MlError::File)?;
        let (Some(weight), Some(bias)) = (node.inputs.get(1), node.inputs.get(2)) else {
            return Err(MlError::File);
        };
        if node.ints_or("transB", &[0]) != [1] {
            return Err(MlError::File);
        }
        let weight = self.onnx.weight(weight, &[outputs, inputs])?;
        let bias = self.onnx.weight(bias, &[outputs])?.to_vec();
        Linear::new(weight, Some(bias), outputs, inputs, Precision::Float)
    }

    fn squeeze(&mut self, channels: usize, middle: usize) -> Result<Squeeze, MlError> {
        Ok(Squeeze {
            down: self.next(channels, middle)?,
            up: self.next(middle, channels)?,
        })
    }
}

/// A block's expanded channels (none on the first), out channels, side,
/// squeeze's middle, and whether it uses hard swish.
type Spec = (Option<usize>, usize, usize, Option<usize>, bool);

/// An inverted residual block.
struct Block {
    expand: Option<Conv2d>,
    depth: Conv2d,
    squeeze: Option<Squeeze>,
    project: Conv2d,
    /// Hard swish, applied after the squeeze; otherwise ReLU, before it.
    swish: bool,
    residual: bool,
}

impl Block {
    fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        let act = |map: &mut [f32]| {
            if self.swish {
                hard_swish(map);
            } else {
                relu(map);
            }
        };
        let (mut map, mut at) = match &self.expand {
            Some(expand) => expand.forward(input, size)?,
            None => (input.to_vec(), size),
        };
        if self.expand.is_some() {
            act(&mut map);
        }
        (map, at) = self.depth.forward(&map, at)?;
        if !self.swish {
            act(&mut map);
        }
        if let Some(squeeze) = &self.squeeze {
            squeeze.forward(&mut map, at)?;
        }
        if self.swish {
            act(&mut map);
        }
        let (mut out, out_size) = self.project.forward(&map, at)?;
        if self.residual {
            for (value, from) in out.iter_mut().zip(input) {
                *value += from;
            }
        }
        Ok((out, out_size))
    }
}

struct Backbone {
    stem: Conv2d,
    blocks: Vec<Block>,
}

impl Backbone {
    fn from_onnx(onnx: &Onnx) -> Result<Self, MlError> {
        let convs: Vec<&Node> = onnx.ops("Conv").collect();
        let gemms: Vec<&Node> = onnx.ops("Gemm").collect();
        if convs.len() != 27 || gemms.len() != 14 {
            return Err(MlError::File);
        }
        let mut convs = Convs::new(onnx, convs);
        let mut gemms = Gemms {
            onnx,
            nodes: gemms.into_iter(),
        };
        let stem = convs.next(3, 16, 3)?;
        // Expanded channels (none on the first), out, side, squeeze's
        // middle, hard swish.
        let specs: [Spec; 9] = [
            (None, 16, 3, Some(8), false),
            (Some(72), 24, 3, None, false),
            (Some(88), 24, 3, None, false),
            (Some(96), 40, 5, Some(24), true),
            (Some(240), 40, 5, Some(64), true),
            (Some(240), 40, 5, Some(64), true),
            (Some(120), 48, 5, Some(32), true),
            (Some(144), 48, 5, Some(40), true),
            (Some(288), 96, 5, Some(72), true),
        ];
        let mut blocks = Vec::with_capacity(specs.len());
        let mut channels = 16;
        for (index, (expanded, out, side, middle, swish)) in specs.into_iter().enumerate() {
            let expand = expanded.map(|e| convs.next(channels, e, 1)).transpose()?;
            let wide = expanded.unwrap_or(channels);
            let depth = convs.next(wide, wide, side)?;
            let squeeze = middle.map(|m| gemms.squeeze(wide, m)).transpose()?;
            let project = convs.next(wide, out, 1)?;
            // The blocks that halve the map: the first, second and fourth.
            let halves = matches!(index, 0 | 1 | 3);
            blocks.push(Block {
                expand,
                depth,
                squeeze,
                project,
                swish,
                residual: !halves && channels == out,
            });
            channels = out;
        }
        Ok(Self { stem, blocks })
    }

    /// A crop's map: `side` square, blue, green and red from 0 to 255.
    fn forward(&self, crop: &[f32], side: usize) -> Result<(Vec<f32>, Size), MlError> {
        let (mut map, mut size) = self.stem.forward(crop, Size::new(side, side, 3))?;
        hard_swish(&mut map);
        for block in &self.blocks {
            (map, size) = block.forward(&map, size)?;
        }
        Ok((map, size))
    }
}

/// The per-pixel match's fixed layers.
struct Pixelwise {
    kernel: Conv2d,
    search: Conv2d,
    attend_down: Conv2d,
    attend_up: Conv2d,
    depth: Conv2d,
    point: Conv2d,
}

impl Pixelwise {
    fn read(convs: &mut Convs<'_>) -> Result<Self, MlError> {
        Ok(Self {
            kernel: convs.next(CHANNELS, CHANNELS, 1)?,
            search: convs.next(CHANNELS, CHANNELS, 1)?,
            attend_down: convs.next(CELLS, CELLS, 1)?,
            attend_up: convs.next(CELLS, CELLS, 1)?,
            depth: convs.next(CELLS, CELLS, 2)?,
            point: convs.next(CELLS, CELLS, 1)?,
        })
    }

    /// Each of the template's cells as a kernel: 64 outputs of 96 inputs.
    fn prepare(&self, template: &[f32], size: Size) -> Result<Linear, MlError> {
        let (kernels, _) = self.kernel.forward(template, size)?;
        Linear::new(&kernels, None, CELLS, CHANNELS, Precision::Float)
    }

    fn forward(&self, kernels: &Linear, search: &[f32], size: Size) -> Result<Vec<f32>, MlError> {
        let (search, size) = self.search.forward(search, size)?;
        let mut map = kernels.forward(&search, size.height * size.width)?;
        let size = Size::new(size.height, size.width, CELLS);
        // Channel attention: mean, 1×1, ReLU, 1×1, sigmoid.
        let one = Size::new(1, 1, CELLS);
        let (mut middle, _) = self.attend_down.forward(&mean_pool(&map, size), one)?;
        relu(&mut middle);
        let (mut weights, _) = self.attend_up.forward(&middle, one)?;
        for weight in &mut weights {
            *weight = cutlass_ml::sigmoid(*weight);
        }
        scale_channels(&mut map, &weights);
        let (mut map, size) = self.depth.forward(&map, size)?;
        relu6(&mut map);
        Ok(self.point.forward(&map, size)?.0)
    }
}

/// The depthwise match's fixed layers.
struct Depthwise {
    kernel: Conv2d,
    search: Conv2d,
}

impl Depthwise {
    fn read(convs: &mut Convs<'_>) -> Result<Self, MlError> {
        Ok(Self {
            kernel: convs.next(CHANNELS, CHANNELS, 1)?,
            search: convs.next(CHANNELS, CHANNELS, 1)?,
        })
    }

    /// The template's middle 4×4 as a depthwise filter.
    fn prepare(&self, template: &[f32]) -> Result<Conv2d, MlError> {
        let side = MIDDLE.len();
        let mut middle = Vec::with_capacity(side * side * CHANNELS);
        for y in MIDDLE {
            let row = (y * TEMPLATE_SIDE + MIDDLE.start) * CHANNELS;
            middle.extend_from_slice(&template[row..row + side * CHANNELS]);
        }
        let (filter, _) = self
            .kernel
            .forward(&middle, Size::new(side, side, CHANNELS))?;
        // Channels last to the file's channel, row, column.
        let mut weight = vec![0.0; filter.len()];
        for (tap, pixel) in filter.as_chunks::<CHANNELS>().0.iter().enumerate() {
            for (channel, value) in pixel.iter().enumerate() {
                weight[channel * side * side + tap] = *value;
            }
        }
        Conv2d::new(
            &weight,
            None,
            CHANNELS,
            CHANNELS,
            CHANNELS,
            Window {
                height: side,
                width: side,
                stride: 1,
                pads: [1; 4],
            },
            Precision::Float,
        )
    }

    fn forward(&self, filter: &Conv2d, search: &[f32], size: Size) -> Result<Vec<f32>, MlError> {
        let (search, size) = self.search.forward(search, size)?;
        Ok(filter.forward(&search, size)?.0)
    }
}

/// Six depthwise 3×3 (then ReLU6) and 1×1 pairs, then the outputs' 1×1.
struct Tower {
    pairs: Vec<(Conv2d, Conv2d)>,
    out: Conv2d,
}

impl Tower {
    fn read(convs: &mut Convs<'_>, outputs: usize) -> Result<Self, MlError> {
        let mut pairs = Vec::with_capacity(6);
        for _ in 0..6 {
            pairs.push((
                convs.next(CHANNELS, CHANNELS, 3)?,
                convs.next(CHANNELS, CHANNELS, 1)?,
            ));
        }
        Ok(Self {
            pairs,
            out: convs.next(CHANNELS, outputs, 1)?,
        })
    }

    fn forward(&self, mut map: Vec<f32>, mut size: Size) -> Result<Vec<f32>, MlError> {
        for (depth, point) in &self.pairs {
            (map, size) = depth.forward(&map, size)?;
            relu6(&mut map);
            (map, size) = point.forward(&map, size)?;
        }
        Ok(self.out.forward(&map, size)?.0)
    }
}

struct Head {
    pixel_box: Pixelwise,
    pixel_score: Pixelwise,
    depth_box: Depthwise,
    depth_score: Depthwise,
    down_box: Conv2d,
    down_score: Conv2d,
    scores: Tower,
    boxes: Tower,
}

impl Head {
    fn from_onnx(onnx: &Onnx) -> Result<Self, MlError> {
        // Leave out the two convolutions whose filter another node makes.
        let made: HashSet<&str> = onnx
            .ops("Reshape")
            .flat_map(|node| node.outputs.iter().map(String::as_str))
            .collect();
        let convs: Vec<&Node> = onnx
            .ops("Conv")
            .filter(|node| {
                node.inputs
                    .get(1)
                    .is_some_and(|w| !made.contains(w.as_str()))
            })
            .collect();
        if convs.len() != 44 || onnx.ops("Conv").count() != 46 {
            return Err(MlError::File);
        }
        let mut convs = Convs::new(onnx, convs);
        Ok(Self {
            pixel_box: Pixelwise::read(&mut convs)?,
            pixel_score: Pixelwise::read(&mut convs)?,
            depth_box: Depthwise::read(&mut convs)?,
            depth_score: Depthwise::read(&mut convs)?,
            down_box: convs.next(CELLS + CHANNELS, CHANNELS, 1)?,
            down_score: convs.next(CELLS + CHANNELS, CHANNELS, 1)?,
            scores: Tower::read(&mut convs, 2)?,
            boxes: Tower::read(&mut convs, 4)?,
        })
    }
}

/// What the head keeps of a template.
pub struct Template {
    pixel_box: Linear,
    pixel_score: Linear,
    depth_box: Conv2d,
    depth_score: Conv2d,
}

/// The head's answer: at each of 15×15 cells, two scores (not target,
/// target) before the softmax and four distances in search-window pixels
/// (left, top, right, bottom), channels last.
pub struct Answer {
    pub scores: Vec<f32>,
    pub distances: Vec<f32>,
}

pub struct NanoTrack {
    backbone: Backbone,
    head: Head,
}

impl NanoTrack {
    /// Reads [`TRACK_BACKBONE`] and [`TRACK_HEAD`] from `folder`.
    ///
    /// # Errors
    ///
    /// [`VisionError::Weights`] when a file is missing or not NanoTrack V3.
    pub fn load(folder: &Path) -> Result<Self, VisionError> {
        let read = |name: &str| -> Result<Onnx, VisionError> {
            let path = folder.join(name);
            let failed = |message: String| VisionError::Weights {
                path: path.clone(),
                message,
            };
            let bytes = std::fs::read(&path).map_err(|e| failed(e.to_string()))?;
            Onnx::parse(&bytes).map_err(|e| failed(e.to_string()))
        };
        let failed = |name: &str, error: MlError| VisionError::Weights {
            path: folder.join(name),
            message: format!("not NanoTrack V3's graph: {error}"),
        };
        let backbone =
            Backbone::from_onnx(&read(TRACK_BACKBONE)?).map_err(|e| failed(TRACK_BACKBONE, e))?;
        let head = Head::from_onnx(&read(TRACK_HEAD)?).map_err(|e| failed(TRACK_HEAD, e))?;
        Ok(Self { backbone, head })
    }

    /// The backbone's map of a `side` square crop, blue, green and red
    /// from 0 to 255, channels last.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the crop is not that size.
    pub fn features(&self, crop: &[f32], side: usize) -> Result<(Vec<f32>, Size), MlError> {
        self.backbone.forward(crop, side)
    }

    /// Readies the head for a template's 8×8 map.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the map is not 8×8×96.
    pub fn template(&self, map: &[f32], size: Size) -> Result<Template, MlError> {
        if size != Size::new(TEMPLATE_SIDE, TEMPLATE_SIDE, CHANNELS) {
            return Err(MlError::Shape);
        }
        let head = &self.head;
        Ok(Template {
            pixel_box: head.pixel_box.prepare(map, size)?,
            pixel_score: head.pixel_score.prepare(map, size)?,
            depth_box: head.depth_box.prepare(map)?,
            depth_score: head.depth_score.prepare(map)?,
        })
    }

    /// The head's answer for a search window's 16×16 map.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the map is not 16×16×96.
    pub fn answer(&self, template: &Template, map: &[f32], size: Size) -> Result<Answer, MlError> {
        if size != Size::new(16, 16, CHANNELS) {
            return Err(MlError::Shape);
        }
        let head = &self.head;
        let branch = |pixel: &Pixelwise,
                      kernels: &Linear,
                      depth: &Depthwise,
                      filter: &Conv2d,
                      down: &Conv2d|
         -> Result<(Vec<f32>, Size), MlError> {
            let pixels = pixel.forward(kernels, map, size)?;
            let depths = depth.forward(filter, map, size)?;
            let mut both = Vec::with_capacity(OUTPUT * OUTPUT * (CELLS + CHANNELS));
            for (p, d) in pixels
                .as_chunks::<CELLS>()
                .0
                .iter()
                .zip(depths.as_chunks::<CHANNELS>().0)
            {
                both.extend_from_slice(p);
                both.extend_from_slice(d);
            }
            down.forward(&both, Size::new(OUTPUT, OUTPUT, CELLS + CHANNELS))
        };
        let (boxes, at) = branch(
            &head.pixel_box,
            &template.pixel_box,
            &head.depth_box,
            &template.depth_box,
            &head.down_box,
        )?;
        let (scores, _) = branch(
            &head.pixel_score,
            &template.pixel_score,
            &head.depth_score,
            &template.depth_score,
            &head.down_score,
        )?;
        let scores = head.scores.forward(scores, at)?;
        let mut distances = head.boxes.forward(boxes, at)?;
        for value in &mut distances {
            *value = cutlass_ml::exp(*value);
        }
        Ok(Answer { scores, distances })
    }
}

/// A frame for [`BoxTracker`]: red, green and blue bytes, rows top to
/// bottom.
pub struct Frame<'a> {
    pub width: usize,
    pub height: usize,
    pub rgb: &'a [u8],
}

/// A box in frame pixels: left, top, width, height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Boxed {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// Follows a box from frame to frame, as the authors' `NanoTracker` does.
pub struct BoxTracker {
    net: Arc<NanoTrack>,
    template: Template,
    centre: (f64, f64),
    size: (f64, f64),
    /// The first frame's mean colour, blue, green, red, as whole levels.
    average: [f32; 3],
    window: Vec<f64>,
}

impl BoxTracker {
    /// Starts on `frame` with the target at `target`.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the frame's pixels do not fill it or the box
    /// is empty.
    pub fn start(net: Arc<NanoTrack>, frame: &Frame<'_>, target: Boxed) -> Result<Self, MlError> {
        if frame.rgb.len() != frame.width * frame.height * 3
            || frame.width == 0
            || frame.height == 0
            || !(target.width > 0.0 && target.height > 0.0)
        {
            return Err(MlError::Shape);
        }
        let mut sums = [0.0f64; 3];
        for pixel in frame.rgb.as_chunks::<3>().0 {
            for (sum, value) in sums.iter_mut().zip(pixel) {
                *sum += f64::from(*value);
            }
        }
        let pixels = (frame.width * frame.height) as f64;
        // Blue, green, red, cut to whole levels as the authors' uint8 pad is.
        let average = [2, 1, 0].map(|c| (sums[c] / pixels).trunc() as f32);
        let centre = (
            target.x + (target.width - 1.0) / 2.0,
            target.y + (target.height - 1.0) / 2.0,
        );
        let size = (target.width, target.height);
        let side = context_side(size).round();
        let crop = subwindow(frame, centre, EXEMPLAR, side, average);
        let (map, at) = net.features(&crop, EXEMPLAR)?;
        let template = net.template(&map, at)?;
        let hanning: Vec<f64> = (0..OUTPUT)
            .map(|i| {
                0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (OUTPUT - 1) as f64).cos()
            })
            .collect();
        let window = (0..OUTPUT * OUTPUT)
            .map(|i| hanning[i / OUTPUT] * hanning[i % OUTPUT])
            .collect();
        Ok(Self {
            net,
            template,
            centre,
            size,
            average,
            window,
        })
    }

    /// Follows the target into `frame`: its box, and how sure the network
    /// is, 0 to 1.
    ///
    /// # Errors
    ///
    /// [`MlError::Shape`] when the frame's pixels do not fill it.
    pub fn step(&mut self, frame: &Frame<'_>) -> Result<(Boxed, f64), MlError> {
        if frame.rgb.len() != frame.width * frame.height * 3 {
            return Err(MlError::Shape);
        }
        let side_z = context_side(self.size);
        let scale = EXEMPLAR as f64 / side_z;
        let side_x = (side_z * INSTANCE as f64 / EXEMPLAR as f64).round();
        let crop = subwindow(frame, self.centre, INSTANCE, side_x, self.average);
        let (map, at) = self.net.features(&crop, INSTANCE)?;
        let answer = self.net.answer(&self.template, &map, at)?;

        let target_size = size_of(self.size.0 * scale, self.size.1 * scale);
        let ratio = self.size.0 / self.size.1;
        let origin = -((OUTPUT / 2) as f64) * STRIDE;
        let mut best = (f64::NEG_INFINITY, 0, 0.0, 0.0, [0.0; 4]);
        for cell in 0..OUTPUT * OUTPUT {
            let s = &answer.scores[cell * 2..cell * 2 + 2];
            let score = 1.0 / (1.0 + f64::from(s[0] - s[1]).exp());
            let d = &answer.distances[cell * 4..cell * 4 + 4];
            let px = origin + STRIDE * (cell % OUTPUT) as f64;
            let py = origin + STRIDE * (cell / OUTPUT) as f64;
            let (x1, y1) = (px - f64::from(d[0]), py - f64::from(d[1]));
            let (x2, y2) = (px + f64::from(d[2]), py + f64::from(d[3]));
            let found = [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1];
            let change = |r: f64| r.max(1.0 / r);
            let s_c = change(size_of(found[2], found[3]) / target_size);
            let r_c = change(ratio / (found[2] / found[3]));
            let penalty = (-(r_c * s_c - 1.0) * PENALTY_K).exp();
            let pscore =
                penalty * score * (1.0 - WINDOW_INFLUENCE) + self.window[cell] * WINDOW_INFLUENCE;
            if pscore > best.0 {
                best = (pscore, cell, penalty, score, found);
            }
        }
        let (_, _, penalty, score, found) = best;
        let lr = penalty * score * LR;
        let (w, h) = (frame.width as f64, frame.height as f64);
        let cx = (found[0] / scale + self.centre.0).clamp(0.0, w);
        let cy = (found[1] / scale + self.centre.1).clamp(0.0, h);
        let width = (self.size.0 * (1.0 - lr) + found[2] / scale * lr).clamp(10.0, w);
        let height = (self.size.1 * (1.0 - lr) + found[3] / scale * lr).clamp(10.0, h);
        self.centre = (cx, cy);
        self.size = (width, height);
        Ok((
            Boxed {
                x: cx - width / 2.0,
                y: cy - height / 2.0,
                width,
                height,
            },
            score,
        ))
    }
}

/// NanoTrack as the tracking job's [`cutlass_eval::BoxFinder`]: boxes in
/// unit coordinates of the frame.
pub struct NanoFinder {
    net: Arc<NanoTrack>,
    tracker: Option<BoxTracker>,
}

impl NanoFinder {
    #[must_use]
    pub fn new(net: Arc<NanoTrack>) -> Self {
        Self { net, tracker: None }
    }
}

fn frame_of(frame: &cutlass_eval::RgbFrame) -> Frame<'_> {
    Frame {
        width: frame.width,
        height: frame.height,
        rgb: &frame.rgb,
    }
}

impl cutlass_eval::BoxFinder for NanoFinder {
    fn start(
        &mut self,
        frame: &cutlass_eval::RgbFrame,
        target: cutlass_eval::Guide,
    ) -> Result<(), String> {
        let (w, h) = (frame.width as f64, frame.height as f64);
        let target = Boxed {
            x: target.left * w,
            y: target.top * h,
            width: (target.right - target.left) * w,
            height: (target.bottom - target.top) * h,
        };
        let tracker = BoxTracker::start(Arc::clone(&self.net), &frame_of(frame), target)
            .map_err(|error| error.to_string())?;
        self.tracker = Some(tracker);
        Ok(())
    }

    fn step(&mut self, frame: &cutlass_eval::RgbFrame) -> Result<cutlass_eval::Guide, String> {
        let tracker = self.tracker.as_mut().ok_or("not started")?;
        let (found, score) = tracker
            .step(&frame_of(frame))
            .map_err(|error| error.to_string())?;
        let (w, h) = (frame.width as f64, frame.height as f64);
        Ok(cutlass_eval::Guide {
            left: found.x / w,
            top: found.y / h,
            right: (found.x + found.width) / w,
            bottom: (found.y + found.height) / h,
            confidence: score as f32,
        })
    }
}

/// The template's side in frame pixels: the box with half its perimeter's
/// worth of context.
fn context_side((w, h): (f64, f64)) -> f64 {
    let extra = CONTEXT * (w + h);
    ((w + extra) * (h + extra)).sqrt()
}

fn size_of(w: f64, h: f64) -> f64 {
    let pad = (w + h) * 0.5;
    ((w + pad) * (h + pad)).sqrt()
}

/// A `side` square of the frame around `centre`, the parts past its edges
/// filled with `average`, scaled to `out` square as OpenCV's bilinear
/// resize does, as blue, green and red floats, channels last.
fn subwindow(
    frame: &Frame<'_>,
    centre: (f64, f64),
    out: usize,
    side: f64,
    average: [f32; 3],
) -> Vec<f32> {
    let half = (side + 1.0) / 2.0;
    let left = (centre.0 - half + 0.5).floor();
    let top = (centre.1 - half + 0.5).floor();
    let side_px = side.max(1.0) as usize;
    let pixel = |x: i64, y: i64| -> [f32; 3] {
        let (fx, fy) = (left as i64 + x, top as i64 + y);
        if fx < 0 || fy < 0 || fx >= frame.width as i64 || fy >= frame.height as i64 {
            return average;
        }
        let at = (fy as usize * frame.width + fx as usize) * 3;
        let rgb = &frame.rgb[at..at + 3];
        [f32::from(rgb[2]), f32::from(rgb[1]), f32::from(rgb[0])]
    };
    let mut crop = Vec::with_capacity(out * out * 3);
    if side_px == out {
        for y in 0..out as i64 {
            for x in 0..out as i64 {
                crop.extend_from_slice(&pixel(x, y));
            }
        }
        return crop;
    }
    // OpenCV's INTER_LINEAR: centres line up, edges clamp.
    let scale = side_px as f64 / out as f64;
    let last = side_px as i64 - 1;
    let taps = |o: usize| -> (i64, i64, f32) {
        let s = ((o as f64 + 0.5) * scale - 0.5).max(0.0);
        let i = s.floor() as i64;
        let f = (s - i as f64) as f32;
        (i.min(last), (i + 1).min(last), f)
    };
    for oy in 0..out {
        let (y0, y1, fy) = taps(oy);
        for ox in 0..out {
            let (x0, x1, fx) = taps(ox);
            let (a, b, c, d) = (pixel(x0, y0), pixel(x1, y0), pixel(x0, y1), pixel(x1, y1));
            for k in 0..3 {
                let top = a[k] + (b[k] - a[k]) * fx;
                let bottom = c[k] + (d[k] - c[k]) * fx;
                crop.push(top + (bottom - top) * fy);
            }
        }
    }
    crop
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_credit_carries_the_notice_and_the_whole_apache_license() {
        let text = NANOTRACK_CREDIT.text;
        assert!(
            text.starts_with("nanotrack_backbone.onnx and nanotrack_head.onnx hold NanoTrack V3")
        );
        assert!(text.contains("Version 2.0, January 2004"));
        assert!(text.contains("END OF TERMS AND CONDITIONS"));
        assert!(text.contains("GOT-10k"));
    }

    use std::path::PathBuf;

    use safetensors::SafeTensors;

    use super::*;

    fn models() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/track")
    }

    fn floats(tensors: &SafeTensors<'_>, name: &str) -> Vec<f32> {
        tensors
            .tensor(name)
            .unwrap_or_else(|_| panic!("{name}"))
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    fn worst(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0.0, f32::max)
    }

    /// Against onnxruntime on the crops `fetch_track.sh` cuts.
    #[test]
    fn nanotrack_gives_what_onnxruntime_gives() {
        let reference = models().join("reference_track.safetensors");
        if !models().join(TRACK_HEAD).is_file() || !reference.is_file() {
            assert!(
                std::env::var_os("CUTLASS_REQUIRE_TRACK_MODELS").is_none(),
                "the tracker's files or the reference are missing"
            );
            return;
        }
        let net = NanoTrack::load(&models()).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();

        let (zf, z_size) = net.features(&floats(&tensors, "z"), EXEMPLAR).unwrap();
        assert_eq!(z_size, Size::new(8, 8, 96));
        let error = worst(&zf, &floats(&tensors, "zf"));
        assert!(error < 1e-3, "template map: {error}");
        let (xf, x_size) = net.features(&floats(&tensors, "x"), INSTANCE).unwrap();
        assert_eq!(x_size, Size::new(16, 16, 96));
        let error = worst(&xf, &floats(&tensors, "xf"));
        assert!(error < 1e-3, "search map: {error}");

        // The head on onnxruntime's own maps, so its error is its own.
        let template = net
            .template(&floats(&tensors, "zf"), Size::new(8, 8, 96))
            .unwrap();
        let answer = net
            .answer(&template, &floats(&tensors, "xf"), Size::new(16, 16, 96))
            .unwrap();
        let error = worst(&answer.scores, &floats(&tensors, "cls"));
        assert!(error < 1e-3, "scores: {error}");
        let error = worst(&answer.distances, &floats(&tensors, "loc"));
        assert!(error < 1e-3, "distances: {error}");
    }
}
