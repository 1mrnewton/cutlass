//! YuNet, OpenCV Zoo's face detector (2023mar, MIT), on `cutlass-ml`,
//! read from its ONNX file as OpenCV Zoo publishes it.
//!
//! The network is a column of blocks, each a 1×1 convolution then a 3×3
//! depthwise one and a ReLU, with 2×2 max pools between; a neck that
//! doubles the stride-32 map and adds it to the stride-16 one, then again
//! to stride 8; and four heads per stride, each a 1×1 then a 3×3. The
//! file's convolutions are taken in its order and checked against the
//! shape each step expects. Maps are kept channels last, so the file's
//! transposes to channels last are already done.
//!
//! The landmark heads give five points a face: its eyes, the tip of its
//! nose and the corners of its mouth, which Retouch places its touch-ups
//! by.

use std::path::Path;

use cutlass_ml::{Conv2d, MlError, Node, Onnx, Size, Window, max_pool, relu, upsample};

use crate::VisionError;
use crate::convs::Convs;

/// The side of the square it reads.
pub(crate) const SIDE: usize = 640;
/// Map channels after the stem.
const WIDTH: usize = 64;

/// A 1×1 convolution then a depthwise 3×3 and a ReLU.
struct Block {
    point: Conv2d,
    depth: Conv2d,
}

impl Block {
    fn forward(&self, input: &[f32], size: Size) -> Result<(Vec<f32>, Size), MlError> {
        let (mid, size) = self.point.forward(input, size)?;
        let (mut out, size) = self.depth.forward(&mid, size)?;
        relu(&mut out);
        Ok((out, size))
    }
}

/// A head: a 1×1 convolution then a 3×3 one, nothing between.
struct Head {
    point: Conv2d,
    spread: Conv2d,
}

impl Head {
    fn forward(&self, input: &[f32], size: Size) -> Result<Vec<f32>, MlError> {
        let (mid, size) = self.point.forward(input, size)?;
        Ok(self.spread.forward(&mid, size)?.0)
    }
}

/// One stride's class and object scores, 0 to 1, and its box values, by
/// cell in rows.
pub(crate) type Stride = (Vec<f32>, Vec<f32>, Vec<f32>);

/// One stride's landmark values, ten a cell (five points, across then
/// down), by cell in rows.
pub(crate) type Points = Vec<f32>;

pub(crate) struct YuNet {
    stem: Conv2d,
    /// Blocks before each pool, and after the last: 1, then 4 at stride
    /// 4, 2 at 8, 2 at 16 and 2 at 32.
    stages: [Vec<Block>; 5],
    /// The neck's blocks at strides 32, 16 and 8.
    neck: [Block; 3],
    /// Class, object, box and landmark heads, each for strides 8, 16 and
    /// 32.
    class: [Head; 3],
    object: [Head; 3],
    boxes: [Head; 3],
    points: [Head; 3],
}

impl Convs<'_> {
    fn block(&mut self, inputs: usize, outputs: usize) -> Result<Block, MlError> {
        Ok(Block {
            point: self.next(inputs, outputs, 1)?,
            depth: self.next(outputs, outputs, 3)?,
        })
    }

    fn heads(&mut self, outputs: usize) -> Result<[Head; 3], MlError> {
        let mut head = || -> Result<Head, MlError> {
            Ok(Head {
                point: self.next(WIDTH, outputs, 1)?,
                spread: self.next(outputs, outputs, 3)?,
            })
        };
        Ok([head()?, head()?, head()?])
    }
}

impl YuNet {
    /// Reads `face_detection_yunet_2023mar.onnx`.
    pub(crate) fn load(path: &Path) -> Result<Self, VisionError> {
        let failed = |message: String| VisionError::Weights {
            path: path.to_path_buf(),
            message,
        };
        let bytes = std::fs::read(path).map_err(|error| failed(error.to_string()))?;
        let onnx = Onnx::parse(&bytes).map_err(|error| failed(error.to_string()))?;
        Self::from_onnx(&onnx).map_err(|error| failed(format!("not YuNet's graph: {error}")))
    }

    fn from_onnx(onnx: &Onnx) -> Result<Self, MlError> {
        let nodes: Vec<&Node> = onnx.ops("Conv").collect();
        if nodes.len() != 53 {
            return Err(MlError::File);
        }
        let mut convs = Convs::new(onnx, nodes);
        let stem = convs.next(3, 16, 3)?;
        let stages = [
            vec![convs.block(16, 16)?],
            vec![
                convs.block(16, 16)?,
                convs.block(16, 32)?,
                convs.block(32, 32)?,
                convs.block(32, WIDTH)?,
            ],
            vec![convs.block(WIDTH, WIDTH)?, convs.block(WIDTH, WIDTH)?],
            vec![convs.block(WIDTH, WIDTH)?, convs.block(WIDTH, WIDTH)?],
            vec![convs.block(WIDTH, WIDTH)?, convs.block(WIDTH, WIDTH)?],
        ];
        let neck = [
            convs.block(WIDTH, WIDTH)?,
            convs.block(WIDTH, WIDTH)?,
            convs.block(WIDTH, WIDTH)?,
        ];
        // The file's heads run from stride 8 to 32 for class, box, object
        // and landmarks in turn.
        let class = convs.heads(1)?;
        let boxes = convs.heads(4)?;
        let object = convs.heads(1)?;
        let points = convs.heads(10)?;
        Ok(Self {
            stem,
            stages,
            neck,
            class,
            object,
            boxes,
            points,
        })
    }

    /// The heads for a `SIDE` square given channels first (blue, green,
    /// red planes of 0 to 255), for strides 8, 16 and 32.
    pub(crate) fn forward(&self, planes: &[f32]) -> Result<[Stride; 3], MlError> {
        Ok(self.forward_all(planes, false)?.0)
    }

    /// [`Self::forward`] and each stride's landmark values.
    pub(crate) fn forward_points(
        &self,
        planes: &[f32],
    ) -> Result<([Stride; 3], [Points; 3]), MlError> {
        self.forward_all(planes, true)
    }

    /// The heads, and the landmark heads only `with_points`; empty
    /// otherwise.
    fn forward_all(
        &self,
        planes: &[f32],
        with_points: bool,
    ) -> Result<([Stride; 3], [Points; 3]), MlError> {
        let plane = SIDE * SIDE;
        if planes.len() != 3 * plane {
            return Err(MlError::Shape);
        }
        let mut input = vec![0.0; 3 * plane];
        for (i, pixel) in input.chunks_mut(3).enumerate() {
            for (c, value) in pixel.iter_mut().enumerate() {
                *value = planes[c * plane + i];
            }
        }
        let (mut map, mut size) = self.stem.forward(&input, Size::new(SIDE, SIDE, 3))?;
        relu(&mut map);
        let pool = Window::square(2, 2, 0);
        // The maps the neck adds to: strides 8 and 16.
        let mut kept = Vec::new();
        for (index, stage) in self.stages.iter().enumerate() {
            if index > 0 {
                (map, size) = max_pool(&map, size, pool)?;
            }
            for block in stage {
                (map, size) = block.forward(&map, size)?;
            }
            if index == 2 || index == 3 {
                kept.push((map.clone(), size));
            }
        }
        let [at32, at16, at8] = &self.neck;
        let (p32, s32) = at32.forward(&map, size)?;
        let (p16, s16) = Self::merge(at16, &p32, s32, kept.get(1))?;
        let (p8, s8) = Self::merge(at8, &p16, s16, kept.first())?;
        let mut strides = Vec::with_capacity(3);
        let mut points: [Points; 3] = Default::default();
        for (index, (map, size)) in [(&p8, s8), (&p16, s16), (&p32, s32)]
            .into_iter()
            .enumerate()
        {
            let mut class = self.class[index].forward(map, size)?;
            let mut object = self.object[index].forward(map, size)?;
            for value in class.iter_mut().chain(object.iter_mut()) {
                *value = cutlass_ml::sigmoid(*value);
            }
            strides.push((class, object, self.boxes[index].forward(map, size)?));
            if with_points {
                points[index] = self.points[index].forward(map, size)?;
            }
        }
        let strides = <[Stride; 3]>::try_from(strides).map_err(|_| MlError::Shape)?;
        Ok((strides, points))
    }

    /// `coarse` doubled, added to `fine`, through `block`.
    fn merge(
        block: &Block,
        coarse: &[f32],
        size: Size,
        fine: Option<&(Vec<f32>, Size)>,
    ) -> Result<(Vec<f32>, Size), MlError> {
        let (mut up, up_size) = upsample(coarse, size, 2)?;
        let Some((fine, fine_size)) = fine.filter(|(_, fine_size)| *fine_size == up_size) else {
            return Err(MlError::Shape);
        };
        for (sum, value) in up.iter_mut().zip(fine) {
            *sum += value;
        }
        block.forward(&up, *fine_size)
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

    /// The heads give what onnxruntime gives on the reference frames'
    /// exact inputs, from `fetch_detect.sh`.
    #[test]
    fn yunet_gives_what_onnxruntime_gives() {
        let onnx = models().join(crate::FACE_WEIGHTS);
        let reference = models().join("reference_detect.safetensors");
        if !onnx.is_file() || !reference.is_file() {
            assert!(
                std::env::var_os("CUTLASS_REQUIRE_DETECT_MODELS").is_none(),
                "the YuNet file or the reference is missing"
            );
            return;
        }
        let net = YuNet::load(&onnx).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let tensors = SafeTensors::deserialize(&bytes).unwrap();
        let mut frames = 0;
        while let Ok(input) = tensors.tensor(&format!("{frames}.face.input")) {
            let input: Vec<f32> = input
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let (heads, points) = net.forward_points(&input).unwrap();
            for (((class, object, boxes), kps), stride) in
                heads.iter().zip(&points).zip([8, 16, 32])
            {
                for (got, name) in [
                    (class, "cls"),
                    (object, "obj"),
                    (boxes, "bbox"),
                    (kps, "kps"),
                ] {
                    let want = floats(&tensors, &format!("{frames}.face.{name}_{stride}"));
                    assert_eq!(got.len(), want.len(), "{name}_{stride}");
                    let worst = got
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(worst < 1e-3, "frame {frames} {name}_{stride}: {worst}");
                }
            }
            frames += 1;
        }
        assert!(frames >= 4);
    }
}
