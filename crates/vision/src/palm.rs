//! MediaPipe's palm detector (2023feb, Apache-2.0), on `cutlass-ml`, read
//! from its ONNX file as OpenCV Zoo publishes it.
//!
//! The network is a stem (a 5×5 convolution at stride 2) then a column of
//! residual blocks, each a depthwise 5×5 and a 1×1 added to what came in,
//! then a parametric ReLU. A block that halves the map takes the max-pooled
//! input as what it adds to, its extra channels zero. Two steps back up
//! each double the map with a bilinear resize, a 1×1 and a parametric ReLU,
//! add the map of that size from the way down, and run two more blocks;
//! the 12×12 and 24×24 maps each have a box head and a score head.
//!
//! The file reads a 192 square channels last, as these maps are kept, so
//! its transposes in and out are already done. Its convolutions and
//! parametric ReLUs are taken in its order and checked against the shape
//! each step expects.

use std::path::Path;

use cutlass_ml::{Conv2d, MlError, Node, Onnx, Size, Window, max_pool, prelu, resize_bilinear};

use crate::VisionError;
use crate::convs::Convs;

/// The side of the square it reads.
pub(crate) const SIDE: usize = 192;
/// Values per anchor in the box output.
pub(crate) const BOX: usize = 18;

/// The file's parametric ReLU slopes, taken in order.
struct Slopes<'a> {
    onnx: &'a Onnx,
    nodes: std::vec::IntoIter<&'a Node>,
}

impl Slopes<'_> {
    /// The next slopes, one for each of `channels`.
    fn next(&mut self, channels: usize) -> Result<Vec<f32>, MlError> {
        let node = self.nodes.next().ok_or(MlError::File)?;
        let name = node.inputs.get(1).ok_or(MlError::File)?;
        Ok(self.onnx.weight(name, &[1, channels, 1, 1])?.to_vec())
    }
}

/// A depthwise 5×5 then a 1×1, added to the input (max-pooled when the
/// block halves the map), then a parametric ReLU.
struct Block {
    depth: Conv2d,
    point: Conv2d,
    slopes: Vec<f32>,
    halves: bool,
}

impl Block {
    fn read(
        convs: &mut Convs<'_>,
        slopes: &mut Slopes<'_>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            depth: convs.next(inputs, inputs, 5)?,
            point: convs.next(inputs, outputs, 1)?,
            slopes: slopes.next(outputs)?,
            halves: inputs != outputs,
        })
    }

    /// A block that halves the map whatever its channels.
    fn halving(
        convs: &mut Convs<'_>,
        slopes: &mut Slopes<'_>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            halves: true,
            ..Self::read(convs, slopes, inputs, outputs)?
        })
    }

    fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        let (mid, mid_size) = self.depth.forward(input, size)?;
        let (mut out, out_size) = self.point.forward(&mid, mid_size)?;
        let pooled;
        let (skip, skip_size) = if self.halves {
            pooled = max_pool(input, size, Window::square(2, 2, 0))?;
            (pooled.0.as_slice(), pooled.1)
        } else {
            (input, size)
        };
        add_into(&mut out, out_size, skip, skip_size)?;
        prelu(&mut out, out_size, &self.slopes)?;
        Ok((out, out_size))
    }
}

/// Adds `skip` to the first channels of each of `out`'s pixels: the
/// file pads the skip's channels with zeros at the end.
fn add_into(out: &mut [f32], size: Size, skip: &[f32], skip_size: Size) -> Result<(), MlError> {
    if skip_size.height != size.height
        || skip_size.width != size.width
        || skip_size.channels > size.channels
        || skip_size.channels == 0
    {
        return Err(MlError::Shape);
    }
    for (pixel, from) in out
        .chunks_mut(size.channels)
        .zip(skip.chunks(skip_size.channels))
    {
        for (sum, value) in pixel.iter_mut().zip(from) {
            *sum += value;
        }
    }
    Ok(())
}

/// A doubling: a bilinear resize, a 1×1 and a parametric ReLU, added to
/// the way down's map of that size, then two blocks.
struct Up {
    point: Conv2d,
    slopes: Vec<f32>,
    blocks: [Block; 2],
}

impl Up {
    fn read(
        convs: &mut Convs<'_>,
        slopes: &mut Slopes<'_>,
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, MlError> {
        Ok(Self {
            point: convs.next(inputs, outputs, 1)?,
            slopes: slopes.next(outputs)?,
            blocks: [
                Block::read(convs, slopes, outputs, outputs)?,
                Block::read(convs, slopes, outputs, outputs)?,
            ],
        })
    }

    fn forward(
        &self,
        coarse: &[f32],
        size: Size,
        fine: &(Vec<f32>, Size),
    ) -> Result<(Vec<f32>, Size), MlError> {
        let (fine, fine_size) = fine;
        let (up, up_size) = resize_bilinear(coarse, size, fine_size.height, fine_size.width)?;
        let (mut map, mut size) = self.point.forward(&up, up_size)?;
        prelu(&mut map, size, &self.slopes)?;
        add_into(&mut map, size, fine, *fine_size)?;
        for block in &self.blocks {
            (map, size) = block.forward(&map, size)?;
        }
        Ok((map, size))
    }
}

/// A map's box and score heads.
struct Heads {
    boxes: Conv2d,
    scores: Conv2d,
}

impl Heads {
    fn read(convs: &mut Convs<'_>, inputs: usize, anchors: usize) -> Result<Self, MlError> {
        Ok(Self {
            boxes: convs.next(inputs, anchors * BOX, 1)?,
            scores: convs.next(inputs, anchors, 1)?,
        })
    }
}

pub(crate) struct Palm {
    stem: Conv2d,
    stem_slopes: Vec<f32>,
    /// Three blocks at 96, then four stages that each halve the map and
    /// run three more: to 48, 24, 12 and 6.
    stages: Vec<Vec<Block>>,
    /// Up to 12 then to 24.
    up: [Up; 2],
    /// At 12 (six anchors a cell) and 24 (two).
    coarse: Heads,
    fine: Heads,
}

impl Palm {
    /// Reads `palm_detection_mediapipe_2023feb.onnx`.
    pub(crate) fn load(path: &Path) -> Result<Self, VisionError> {
        let failed = |message: String| VisionError::Weights {
            path: path.to_path_buf(),
            message,
        };
        let bytes = std::fs::read(path).map_err(|error| failed(error.to_string()))?;
        let onnx = Onnx::parse(&bytes).map_err(|error| failed(error.to_string()))?;
        Self::from_onnx(&onnx)
            .map_err(|error| failed(format!("not the palm detector's graph: {error}")))
    }

    fn from_onnx(onnx: &Onnx) -> Result<Self, MlError> {
        let convs: Vec<&Node> = onnx.ops("Conv").collect();
        let relus: Vec<&Node> = onnx.ops("PRelu").collect();
        if convs.len() != 53 || relus.len() != 26 {
            return Err(MlError::File);
        }
        let mut convs = Convs::new(onnx, convs);
        let mut slopes = Slopes {
            onnx,
            nodes: relus.into_iter(),
        };
        let stem = convs.next(3, 32, 5)?;
        let stem_slopes = slopes.next(32)?;
        let mut stages = Vec::with_capacity(5);
        let mut channels = 32;
        for (index, next) in [32, 64, 128, 256, 256].into_iter().enumerate() {
            let mut stage = Vec::with_capacity(4);
            if index > 0 {
                stage.push(Block::halving(&mut convs, &mut slopes, channels, next)?);
            }
            for _ in 0..3 {
                stage.push(Block::read(&mut convs, &mut slopes, next, next)?);
            }
            stages.push(stage);
            channels = next;
        }
        // The file runs the 12×12 heads before the second doubling.
        let up12 = Up::read(&mut convs, &mut slopes, 256, 256)?;
        let coarse = Heads::read(&mut convs, 256, 6)?;
        let up24 = Up::read(&mut convs, &mut slopes, 256, 128)?;
        let fine = Heads::read(&mut convs, 128, 2)?;
        Ok(Self {
            stem,
            stem_slopes,
            stages,
            up: [up12, up24],
            coarse,
            fine,
        })
    }

    /// The boxes (`BOX` values an anchor) and scores (one an anchor, before
    /// the sigmoid) for a `SIDE` square of red, green and blue, 0 to 1,
    /// channels last: the 24×24 map's 1152 anchors, then the 12×12 map's
    /// 864.
    pub(crate) fn forward(&self, input: &[f32]) -> Result<(Vec<f32>, Vec<f32>), MlError> {
        let (mut map, mut size) = self.stem.forward(input, Size::new(SIDE, SIDE, 3))?;
        prelu(&mut map, size, &self.stem_slopes)?;
        // The maps the way up adds to: 24×24 and 12×12.
        let mut kept = Vec::with_capacity(2);
        for (index, stage) in self.stages.iter().enumerate() {
            for block in stage {
                (map, size) = block.forward(&map, size)?;
            }
            if index == 2 || index == 3 {
                kept.push((map.clone(), size));
            }
        }
        let [at24, at12] = kept.as_slice() else {
            return Err(MlError::Shape);
        };
        let [up12, up24] = &self.up;
        let (map12, size12) = up12.forward(&map, size, at12)?;
        let (map24, size24) = up24.forward(&map12, size12, at24)?;
        let heads = |heads: &Heads, map: &[f32], size: Size| -> Result<_, MlError> {
            Ok((
                heads.boxes.forward(map, size)?.0,
                heads.scores.forward(map, size)?.0,
            ))
        };
        let (mut boxes, mut scores) = heads(&self.fine, &map24, size24)?;
        let (coarse_boxes, coarse_scores) = heads(&self.coarse, &map12, size12)?;
        boxes.extend(coarse_boxes);
        scores.extend(coarse_scores);
        Ok((boxes, scores))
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
    fn the_palm_detector_gives_what_onnxruntime_gives() {
        let onnx = models().join(crate::HAND_WEIGHTS);
        let reference = models().join("reference_detect.safetensors");
        if !onnx.is_file() || !reference.is_file() {
            assert!(
                std::env::var_os("CUTLASS_REQUIRE_DETECT_MODELS").is_none(),
                "the palm detector's file or the reference is missing"
            );
            return;
        }
        let net = Palm::load(&onnx).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let mut frames = 0;
        while tensors.tensor(&format!("{frames}.palm.input")).is_ok() {
            let input = floats(&tensors, &format!("{frames}.palm.input"));
            let (boxes, scores) = net.forward(&input).unwrap();
            for (got, name) in [(boxes, "boxes_out"), (scores, "scores_out")] {
                let want = floats(&tensors, &format!("{frames}.palm.{name}"));
                assert_eq!(got.len(), want.len(), "{name}");
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(worst < 1e-3, "frame {frames} {name}: {worst}");
            }
            frames += 1;
        }
        assert!(frames >= 4);
    }
}
