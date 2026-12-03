//! An ONNX file's convolutions, taken in the file's order, each checked
//! against the shape the network written by hand expects there.

use cutlass_ml::{Conv2d, MlError, Node, Onnx, Precision, Window};

/// The file's convolutions, taken in order.
pub(crate) struct Convs<'a> {
    onnx: &'a Onnx,
    nodes: std::vec::IntoIter<&'a Node>,
}

impl<'a> Convs<'a> {
    pub(crate) fn new(onnx: &'a Onnx, nodes: Vec<&'a Node>) -> Self {
        Self {
            onnx,
            nodes: nodes.into_iter(),
        }
    }

    /// The next convolution, which must take `inputs` channels to
    /// `outputs` through a `side` window.
    pub(crate) fn next(
        &mut self,
        inputs: usize,
        outputs: usize,
        side: usize,
    ) -> Result<Conv2d, MlError> {
        let node = self.nodes.next().ok_or(MlError::File)?;
        let groups = usize::try_from(node.ints_or("group", &[1]).first().copied().unwrap_or(1))
            .map_err(|_| MlError::File)?;
        let whole = |values: Vec<i64>| -> Result<Vec<usize>, MlError> {
            values
                .into_iter()
                .map(|v| usize::try_from(v).map_err(|_| MlError::File))
                .collect()
        };
        let kernel = whole(node.ints_or("kernel_shape", &[]))?;
        let strides = whole(node.ints_or("strides", &[1, 1]))?;
        let pads = whole(node.ints_or("pads", &[0; 4]))?;
        let dilations = whole(node.ints_or("dilations", &[1, 1]))?;
        let (Some(stride), Ok(pads)) = (strides.first(), <[usize; 4]>::try_from(pads)) else {
            return Err(MlError::File);
        };
        if kernel != [side, side] || strides.iter().any(|s| s != stride) || dilations != [1, 1] {
            return Err(MlError::File);
        }
        let per_group = inputs / groups.max(1);
        let (Some(weight), bias) = (node.inputs.get(1), node.inputs.get(2)) else {
            return Err(MlError::File);
        };
        let weight = self
            .onnx
            .weight(weight, &[outputs, per_group, side, side])?;
        let bias = bias
            .map(|name| self.onnx.weight(name, &[outputs]).map(<[f32]>::to_vec))
            .transpose()?;
        Conv2d::new(
            weight,
            bias,
            inputs,
            outputs,
            groups,
            Window {
                height: side,
                width: side,
                stride: *stride,
                pads,
            },
            Precision::Float,
        )
    }
}
