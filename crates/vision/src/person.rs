//! MediaPipe's person detector (2023mar, Apache-2.0), on `cutlass-ml`,
//! read from its ONNX file as OpenCV Zoo publishes it.
//!
//! The network is a MobileNetV2 column: a stem, then blocks that widen a
//! map with a 1×1, filter it with a depthwise 3×3 or 5×5, and narrow it
//! with a 1×1, added to what came in when the size is kept. Its clipped
//! ReLUs (0 to 6) are read from the file. Two steps back up each resize
//! the map bilinearly, take a 1×1 and a ReLU, add a lateral branch from
//! the way down (a depthwise 3×3, a 1×1 and a ReLU), and run two residual
//! blocks. Each of the 28×28, 14×14 and 7×7 maps has a box head and a
//! score head: its channels spread over 2×2 squares (`DepthToSpace`),
//! padded by one, then a depthwise 3×3 at stride 2 and a 1×1.
//!
//! Maps are kept channels last, so the file's transposes to channels last
//! are already done. Its convolutions and clips are taken in its order and
//! checked against the shape each step expects. `DepthToSpace` has no
//! mode in the file, so it is ONNX's default, `DCR`.

use std::path::Path;

use cutlass_ml::{
    Conv2d, MlError, Node, Onnx, Size, clip, depth_to_space, pad, relu, resize_bilinear,
};

use crate::VisionError;
use crate::convs::Convs;

/// The side of the square it reads.
pub(crate) const SIDE: usize = 224;
/// Values per anchor in the box output.
pub(crate) const BOX: usize = 12;

/// The file's clips' bounds, taken in order.
struct Clips<'a> {
    onnx: &'a Onnx,
    nodes: std::vec::IntoIter<&'a Node>,
}

impl Clips<'_> {
    fn next(&mut self) -> Result<(f32, f32), MlError> {
        let node = self.nodes.next().ok_or(MlError::File)?;
        let bound = |index: usize| -> Result<f32, MlError> {
            let name = node.inputs.get(index).ok_or(MlError::File)?;
            self.onnx
                .weight(name, &[])?
                .first()
                .copied()
                .ok_or(MlError::File)
        };
        Ok((bound(1)?, bound(2)?))
    }
}

/// A convolution then a clip.
struct Clipped {
    conv: Conv2d,
    bounds: (f32, f32),
}

impl Clipped {
    fn read(
        convs: &mut Convs<'_>,
        clips: &mut Clips<'_>,
        inputs: usize,
        outputs: usize,
        side: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            conv: convs.next(inputs, outputs, side)?,
            bounds: clips.next()?,
        })
    }

    fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        let (mut out, size) = self.conv.forward(input, size)?;
        clip(&mut out, self.bounds.0, self.bounds.1);
        Ok((out, size))
    }
}

/// A widening 1×1 (absent in the first block), a depthwise filter, and a
/// narrowing 1×1 (absent in the last), added to the input when its size
/// is kept.
struct Inverted {
    widen: Option<Clipped>,
    depth: Clipped,
    narrow: Option<Conv2d>,
}

impl Inverted {
    fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        let (mut map, mut out) = match &self.widen {
            Some(widen) => widen.forward(input, size)?,
            None => (input.to_vec(), size),
        };
        (map, out) = self.depth.forward(&map, out)?;
        if let Some(narrow) = &self.narrow {
            (map, out) = narrow.forward(&map, out)?;
        }
        if out == size {
            for (sum, value) in map.iter_mut().zip(input) {
                *sum += value;
            }
        }
        Ok((map, out))
    }
}

/// A depthwise 3×3 and a 1×1.
struct Pair {
    depth: Conv2d,
    point: Conv2d,
}

impl Pair {
    fn read(convs: &mut Convs<'_>, inputs: usize, outputs: usize) -> Result<Self, MlError> {
        Ok(Self {
            depth: convs.next(inputs, inputs, 3)?,
            point: convs.next(inputs, outputs, 1)?,
        })
    }

    fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        let (mid, size) = self.depth.forward(input, size)?;
        self.point.forward(&mid, size)
    }
}

/// A step back up: the coarse map resized, a 1×1 and a ReLU, added to the
/// lateral branch's map, then two residual blocks with a ReLU after each.
struct Up {
    point: Conv2d,
    lateral: Pair,
    blocks: [Pair; 2],
}

impl Up {
    fn read(
        convs: &mut Convs<'_>,
        coarse: usize,
        lateral: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            point: convs.next(coarse, outputs, 1)?,
            lateral: Pair::read(convs, lateral, outputs)?,
            blocks: [
                Pair::read(convs, outputs, outputs)?,
                Pair::read(convs, outputs, outputs)?,
            ],
        })
    }

    fn forward(
        &self,
        coarse: &[f32],
        size: Size,
        lateral: &(Vec<f32>, Size),
    ) -> Result<(Vec<f32>, Size), MlError> {
        let (lateral, lateral_size) = lateral;
        let (up, up_size) = resize_bilinear(coarse, size, lateral_size.height, lateral_size.width)?;
        let (mut map, mut size) = self.point.forward(&up, up_size)?;
        relu(&mut map);
        let (mut side, side_size) = self.lateral.forward(lateral, *lateral_size)?;
        relu(&mut side);
        if side_size != size {
            return Err(MlError::Shape);
        }
        for (sum, value) in map.iter_mut().zip(&side) {
            *sum += value;
        }
        for block in &self.blocks {
            let (mut out, out_size) = block.forward(&map, size)?;
            for (sum, value) in out.iter_mut().zip(&map) {
                *sum += value;
            }
            relu(&mut out);
            (map, size) = (out, out_size);
        }
        Ok((map, size))
    }
}

/// A map's box and score heads, each a depthwise 3×3 at stride 2 and a
/// 1×1 on the map's channels spread over 2×2 squares and padded by one.
struct Heads {
    boxes: Pair,
    scores: Pair,
}

impl Heads {
    fn read(convs: &mut Convs<'_>, channels: usize, anchors: usize) -> Result<Self, MlError> {
        let spread = channels / 4;
        Ok(Self {
            boxes: Pair::read(convs, spread, anchors * BOX)?,
            scores: Pair::read(convs, spread, anchors)?,
        })
    }

    fn forward(&self, map: &[f32], size: Size) -> Result<(Vec<f32>, Vec<f32>), MlError> {
        let (spread, spread_size) = depth_to_space(map, size, 2)?;
        let (padded, padded_size) = pad(&spread, spread_size, [1; 4])?;
        Ok((
            self.boxes.forward(&padded, padded_size)?.0,
            self.scores.forward(&padded, padded_size)?.0,
        ))
    }
}

pub(crate) struct People {
    stem: Clipped,
    /// The column, at 112, 56, 28, 14 and 7.
    blocks: Vec<Inverted>,
    /// Up to 14 then to 28.
    up: [Up; 2],
    /// At 7 (six anchors a cell), 14 and 28 (two each).
    heads: [Heads; 3],
}

/// The column's blocks after the first: input, widened and output
/// channels, and the depthwise window's side. Strides are the file's.
const COLUMN: [(usize, usize, usize, usize); 14] = [
    (16, 64, 24, 3),
    (24, 144, 24, 3),
    (24, 144, 40, 5),
    (40, 240, 40, 5),
    (40, 240, 80, 3),
    (80, 480, 80, 3),
    (80, 480, 80, 3),
    (80, 480, 112, 5),
    (112, 672, 112, 5),
    (112, 672, 112, 5),
    (112, 672, 192, 5),
    (192, 1152, 192, 5),
    (192, 1152, 192, 5),
    (192, 1152, 192, 5),
];
/// The blocks whose outputs the way up adds: 28×28 (40 channels) and
/// 14×14 (112), counting the first block as 0.
const LATERAL: [usize; 2] = [4, 10];
/// The last block's widened channels.
const TOP: usize = 1152;

impl People {
    /// Reads `person_detection_mediapipe_2023mar.onnx`.
    pub(crate) fn load(path: &Path) -> Result<Self, VisionError> {
        let failed = |message: String| VisionError::Weights {
            path: path.to_path_buf(),
            message,
        };
        let bytes = std::fs::read(path).map_err(|error| failed(error.to_string()))?;
        let onnx = Onnx::parse(&bytes).map_err(|error| failed(error.to_string()))?;
        Self::from_onnx(&onnx)
            .map_err(|error| failed(format!("not the person detector's graph: {error}")))
    }

    fn from_onnx(onnx: &Onnx) -> Result<Self, MlError> {
        let convs: Vec<&Node> = onnx.ops("Conv").collect();
        let clips: Vec<&Node> = onnx.ops("Clip").collect();
        if convs.len() != 73 || clips.len() != 32 {
            return Err(MlError::File);
        }
        let mut convs = Convs::new(onnx, convs);
        let mut clips = Clips {
            onnx,
            nodes: clips.into_iter(),
        };
        let stem = Clipped::read(&mut convs, &mut clips, 3, 24, 3)?;
        let mut blocks = Vec::with_capacity(COLUMN.len() + 2);
        blocks.push(Inverted {
            widen: None,
            depth: Clipped::read(&mut convs, &mut clips, 24, 24, 3)?,
            narrow: Some(convs.next(24, 16, 1)?),
        });
        for (inputs, wide, outputs, side) in COLUMN {
            blocks.push(Inverted {
                widen: Some(Clipped::read(&mut convs, &mut clips, inputs, wide, 1)?),
                depth: Clipped::read(&mut convs, &mut clips, wide, wide, side)?,
                narrow: Some(convs.next(wide, outputs, 1)?),
            });
        }
        blocks.push(Inverted {
            widen: Some(Clipped::read(&mut convs, &mut clips, 192, TOP, 1)?),
            depth: Clipped::read(&mut convs, &mut clips, TOP, TOP, 3)?,
            narrow: None,
        });
        // The file runs each map's heads before the next step up.
        let at7 = Heads::read(&mut convs, TOP, 6)?;
        let up14 = Up::read(&mut convs, TOP, 112, 192)?;
        let at14 = Heads::read(&mut convs, 192, 2)?;
        let up28 = Up::read(&mut convs, 192, 40, 96)?;
        let at28 = Heads::read(&mut convs, 96, 2)?;
        Ok(Self {
            stem,
            blocks,
            up: [up14, up28],
            heads: [at28, at14, at7],
        })
    }

    /// The scores (one an anchor, before the sigmoid) and boxes (`BOX`
    /// values an anchor) for a `SIDE` square of red, green and blue, -1 to
    /// 1, channels last: the 28×28 map's 1568 anchors, then the 14×14
    /// map's 392, then the 7×7 map's 294.
    pub(crate) fn forward(&self, input: &[f32]) -> Result<(Vec<f32>, Vec<f32>), MlError> {
        let (mut map, mut size) = self.stem.forward(input, Size::new(SIDE, SIDE, 3))?;
        let mut kept = Vec::with_capacity(2);
        for (index, block) in self.blocks.iter().enumerate() {
            (map, size) = block.forward(&map, size)?;
            if LATERAL.contains(&index) {
                kept.push((map.clone(), size));
            }
        }
        let [at28, at14] = kept.as_slice() else {
            return Err(MlError::Shape);
        };
        let [up14, up28] = &self.up;
        let (map14, size14) = up14.forward(&map, size, at14)?;
        let (map28, size28) = up28.forward(&map14, size14, at28)?;
        let (mut scores, mut boxes) = (Vec::new(), Vec::new());
        for (heads, (map, size)) in
            self.heads
                .iter()
                .zip([(&map28, size28), (&map14, size14), (&map, size)])
        {
            let (more_boxes, more_scores) = heads.forward(map, size)?;
            boxes.extend(more_boxes);
            scores.extend(more_scores);
        }
        Ok((scores, boxes))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use safetensors::SafeTensors;

    use super::*;

    fn models() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/detect")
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

    /// The outputs are what onnxruntime gives on the reference frames'
    /// exact inputs, from `fetch_detect.sh`.
    #[test]
    fn the_person_detector_gives_what_onnxruntime_gives() {
        let onnx = models().join(crate::BODY_WEIGHTS);
        let reference = models().join("reference_detect.safetensors");
        if !onnx.is_file() || !reference.is_file() {
            assert!(
                std::env::var_os("CUTLASS_REQUIRE_DETECT_MODELS").is_none(),
                "the person detector's file or the reference is missing"
            );
            return;
        }
        let net = People::load(&onnx).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let mut frames = 0;
        while tensors.tensor(&format!("{frames}.person.input")).is_ok() {
            // The reference is channels first.
            let planes = floats(&tensors, &format!("{frames}.person.input"));
            let plane = SIDE * SIDE;
            let input: Vec<f32> = (0..3 * plane)
                .map(|i| planes[(i % 3) * plane + i / 3])
                .collect();
            let (scores, boxes) = net.forward(&input).unwrap();
            for (got, name) in [(scores, "scores_out"), (boxes, "boxes_out")] {
                let want = floats(&tensors, &format!("{frames}.person.{name}"));
                assert_eq!(got.len(), want.len(), "{name}");
                // Scores far below zero run to the hundred thousands;
                // compare as a share of the larger size, at least 1.
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
                    .fold(0.0, f32::max);
                assert!(worst < 1e-3, "frame {frames} {name}: {worst}");
            }
            frames += 1;
        }
        assert!(frames >= 4);
    }
}
