//! An ONNX file read for what a hand-written model needs from it: the
//! nodes in order, with their inputs and whole-number attributes, and the
//! float weights by name.
//!
//! ONNX is a protocol buffer (`onnx.proto`, `ModelProto`). Only the fields
//! named below are read; every other field is stepped over by its wire
//! type, so a file from a newer writer still reads. Weights are 32-bit
//! floats, in `raw_data` (little-endian) or `float_data`; a weight of any
//! other type is kept with no values, and asking for it is an error.

use std::collections::HashMap;

use crate::MlError;

/// `ModelProto.graph`.
const MODEL_GRAPH: u64 = 7;
/// `GraphProto.node` and `GraphProto.initializer`.
const GRAPH_NODE: u64 = 1;
const GRAPH_INITIALIZER: u64 = 5;
/// `NodeProto` fields.
const NODE_INPUT: u64 = 1;
const NODE_OUTPUT: u64 = 2;
const NODE_OP_TYPE: u64 = 4;
const NODE_ATTRIBUTE: u64 = 5;
/// `AttributeProto` fields.
const ATTRIBUTE_NAME: u64 = 1;
const ATTRIBUTE_INT: u64 = 3;
const ATTRIBUTE_INTS: u64 = 8;
/// `TensorProto` fields.
const TENSOR_DIMS: u64 = 1;
const TENSOR_DATA_TYPE: u64 = 2;
const TENSOR_FLOAT_DATA: u64 = 4;
const TENSOR_NAME: u64 = 8;
const TENSOR_RAW_DATA: u64 = 9;
/// `TensorProto.DataType.FLOAT`.
const FLOAT: u64 = 1;

/// One operation of the graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Node {
    /// Such as `Conv`.
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// Whole-number attributes, a single one as a list of one.
    pub ints: HashMap<String, Vec<i64>>,
}

impl Node {
    /// Attribute `name`, or `default` when the node does not set it.
    #[must_use]
    pub fn ints_or(&self, name: &str, default: &[i64]) -> Vec<i64> {
        self.ints
            .get(name)
            .cloned()
            .unwrap_or_else(|| default.to_vec())
    }
}

/// A stored weight.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weight {
    pub dims: Vec<usize>,
    /// Empty for a weight that is not 32-bit floats.
    pub values: Vec<f32>,
    float: bool,
}

/// A model file's graph and weights.
#[derive(Clone, Debug, Default)]
pub struct Onnx {
    pub nodes: Vec<Node>,
    weights: HashMap<String, Weight>,
}

impl Onnx {
    /// Reads a model from the bytes of an `.onnx` file.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when the bytes are not a protocol buffer with a
    /// graph, or a weight's values do not fill its shape.
    pub fn parse(bytes: &[u8]) -> Result<Self, MlError> {
        let mut model = Self::default();
        let mut graphs = 0;
        for field in Fields::new(bytes) {
            let (number, value) = field?;
            if number == MODEL_GRAPH {
                model.graph(value.bytes()?)?;
                graphs += 1;
            }
        }
        if graphs == 0 {
            return Err(MlError::File);
        }
        Ok(model)
    }

    fn graph(&mut self, bytes: &[u8]) -> Result<(), MlError> {
        for field in Fields::new(bytes) {
            match field? {
                (GRAPH_NODE, value) => self.nodes.push(node(value.bytes()?)?),
                (GRAPH_INITIALIZER, value) => {
                    let (name, weight) = tensor(value.bytes()?)?;
                    self.weights.insert(name, weight);
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The float weight `name`, which must have the shape `dims`.
    ///
    /// # Errors
    ///
    /// [`MlError::File`] when there is no such float weight, and
    /// [`MlError::Shape`] when its shape is another.
    pub fn weight(&self, name: &str, dims: &[usize]) -> Result<&[f32], MlError> {
        let weight = self
            .weights
            .get(name)
            .filter(|weight| weight.float)
            .ok_or(MlError::File)?;
        if weight.dims != dims {
            return Err(MlError::Shape);
        }
        Ok(&weight.values)
    }

    /// The nodes doing `op`, in the graph's order.
    pub fn ops<'a>(&'a self, op: &'a str) -> impl Iterator<Item = &'a Node> + 'a {
        self.nodes.iter().filter(move |node| node.op == op)
    }
}

fn node(bytes: &[u8]) -> Result<Node, MlError> {
    let mut node = Node::default();
    for field in Fields::new(bytes) {
        match field? {
            (NODE_INPUT, value) => node.inputs.push(value.text()?),
            (NODE_OUTPUT, value) => node.outputs.push(value.text()?),
            (NODE_OP_TYPE, value) => node.op = value.text()?,
            (NODE_ATTRIBUTE, value) => {
                let (name, ints) = attribute(value.bytes()?)?;
                if !ints.is_empty() {
                    node.ints.insert(name, ints);
                }
            }
            _ => {}
        }
    }
    Ok(node)
}

fn attribute(bytes: &[u8]) -> Result<(String, Vec<i64>), MlError> {
    let mut name = String::new();
    let mut ints = Vec::new();
    for field in Fields::new(bytes) {
        match field? {
            (ATTRIBUTE_NAME, value) => name = value.text()?,
            (ATTRIBUTE_INT, Value::Varint(v)) => ints.push(signed(v)),
            (ATTRIBUTE_INTS, Value::Varint(v)) => ints.push(signed(v)),
            // A packed list.
            (ATTRIBUTE_INTS, Value::Bytes(packed)) => {
                let mut at = 0;
                while at < packed.len() {
                    ints.push(signed(varint(packed, &mut at)?));
                }
            }
            _ => {}
        }
    }
    Ok((name, ints))
}

fn tensor(bytes: &[u8]) -> Result<(String, Weight), MlError> {
    let mut name = String::new();
    let mut dims = Vec::new();
    let mut kind = 0;
    let mut raw: &[u8] = &[];
    let mut floats = Vec::new();
    for field in Fields::new(bytes) {
        match field? {
            (TENSOR_NAME, value) => name = value.text()?,
            (TENSOR_DATA_TYPE, Value::Varint(v)) => kind = v,
            (TENSOR_DIMS, Value::Varint(v)) => dims.push(size(v)?),
            (TENSOR_DIMS, Value::Bytes(packed)) => {
                let mut at = 0;
                while at < packed.len() {
                    dims.push(size(varint(packed, &mut at)?)?);
                }
            }
            (TENSOR_RAW_DATA, value) => raw = value.bytes()?,
            (TENSOR_FLOAT_DATA, Value::Fixed32(bits)) => floats.push(f32::from_bits(bits)),
            (TENSOR_FLOAT_DATA, Value::Bytes(packed)) => {
                let (words, rest) = packed.as_chunks::<4>();
                if !rest.is_empty() {
                    return Err(MlError::File);
                }
                floats.extend(words.iter().map(|word| f32::from_le_bytes(*word)));
            }
            _ => {}
        }
    }
    let float = kind == FLOAT;
    let mut values = Vec::new();
    if float {
        values = if raw.is_empty() {
            floats
        } else {
            let (words, rest) = raw.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(MlError::File);
            }
            words.iter().map(|word| f32::from_le_bytes(*word)).collect()
        };
        let count = dims
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))
            .ok_or(MlError::File)?;
        if values.len() != count {
            return Err(MlError::File);
        }
    }
    Ok((
        name,
        Weight {
            dims,
            values,
            float,
        },
    ))
}

/// A field's value by its wire type.
#[derive(Clone, Copy, Debug)]
enum Value<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32(u32),
}

impl<'a> Value<'a> {
    fn bytes(self) -> Result<&'a [u8], MlError> {
        match self {
            Self::Bytes(bytes) => Ok(bytes),
            _ => Err(MlError::File),
        }
    }

    fn text(self) -> Result<String, MlError> {
        std::str::from_utf8(self.bytes()?)
            .map(str::to_owned)
            .map_err(|_| MlError::File)
    }
}

/// The fields of one message, in the order written.
struct Fields<'a> {
    bytes: &'a [u8],
    at: usize,
    failed: bool,
}

impl<'a> Fields<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            failed: false,
        }
    }

    fn read(&mut self) -> Result<(u64, Value<'a>), MlError> {
        let key = varint(self.bytes, &mut self.at)?;
        let value = match key & 7 {
            0 => Value::Varint(varint(self.bytes, &mut self.at)?),
            1 => {
                self.take(8)?;
                Value::Fixed64
            }
            2 => {
                let length = size(varint(self.bytes, &mut self.at)?)?;
                Value::Bytes(self.take(length)?)
            }
            5 => Value::Fixed32(u32::from_le_bytes(
                self.take(4)?.try_into().map_err(|_| MlError::File)?,
            )),
            _ => return Err(MlError::File),
        };
        Ok((key >> 3, value))
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], MlError> {
        let end = self.at.checked_add(length).ok_or(MlError::File)?;
        let taken = self.bytes.get(self.at..end).ok_or(MlError::File)?;
        self.at = end;
        Ok(taken)
    }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Value<'a>), MlError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed || self.at >= self.bytes.len() {
            return None;
        }
        let read = self.read();
        self.failed = read.is_err();
        Some(read)
    }
}

fn varint(bytes: &[u8], at: &mut usize) -> Result<u64, MlError> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at).ok_or(MlError::File)?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err(MlError::File)
}

/// A varint read as the `int64` it holds.
const fn signed(value: u64) -> i64 {
    i64::from_ne_bytes(value.to_ne_bytes())
}

fn size(value: u64) -> Result<usize, MlError> {
    usize::try_from(value).map_err(|_| MlError::File)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field's key and a length-delimited value.
    fn message(number: u64, body: &[u8]) -> Vec<u8> {
        let mut out = encode(number << 3 | 2);
        out.extend(encode(body.len() as u64));
        out.extend_from_slice(body);
        out
    }

    fn varint_field(number: u64, value: u64) -> Vec<u8> {
        let mut out = encode(number << 3);
        out.extend(encode(value));
        out
    }

    fn encode(mut value: u64) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return out;
            }
            out.push(byte | 0x80);
        }
    }

    #[test]
    fn a_graph_gives_its_nodes_and_weights() {
        let raw: Vec<u8> = [1.5f32, -2.0, 0.25, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut weight = varint_field(TENSOR_DIMS, 2);
        weight.extend(varint_field(TENSOR_DIMS, 2));
        weight.extend(varint_field(TENSOR_DATA_TYPE, FLOAT));
        weight.extend(message(TENSOR_NAME, b"w"));
        weight.extend(message(TENSOR_RAW_DATA, &raw));
        let mut strides = message(ATTRIBUTE_NAME, b"strides");
        // Packed: 2, 2.
        strides.extend(message(ATTRIBUTE_INTS, &[2, 2]));
        let mut group = message(ATTRIBUTE_NAME, b"group");
        group.extend(varint_field(ATTRIBUTE_INT, 1));
        let mut node = message(NODE_INPUT, b"x");
        node.extend(message(NODE_INPUT, b"w"));
        node.extend(message(NODE_OUTPUT, b"y"));
        node.extend(message(NODE_OP_TYPE, b"Conv"));
        node.extend(message(NODE_ATTRIBUTE, &strides));
        node.extend(message(NODE_ATTRIBUTE, &group));
        // A field this reader does not know, a 64-bit one, is stepped over.
        let mut graph = vec![(9 << 3) | 1];
        graph.extend([0; 8]);
        graph.extend(message(GRAPH_NODE, &node));
        graph.extend(message(GRAPH_INITIALIZER, &weight));
        let file = message(MODEL_GRAPH, &graph);

        let onnx = Onnx::parse(&file).unwrap();
        let conv = onnx.ops("Conv").next().unwrap();
        assert_eq!(conv.inputs, ["x", "w"]);
        assert_eq!(conv.outputs, ["y"]);
        assert_eq!(conv.ints_or("strides", &[1, 1]), [2, 2]);
        assert_eq!(conv.ints_or("group", &[9]), [1]);
        assert_eq!(conv.ints_or("pads", &[0; 4]), [0; 4]);
        assert_eq!(onnx.weight("w", &[2, 2]).unwrap(), [1.5, -2.0, 0.25, 4.0]);
        assert_eq!(onnx.weight("w", &[4]), Err(MlError::Shape));
        assert_eq!(onnx.weight("v", &[4]).unwrap_err(), MlError::File);
    }

    #[test]
    fn a_cut_file_is_refused() {
        let file = message(MODEL_GRAPH, &message(GRAPH_NODE, b"\x22\x04Co"));
        assert_eq!(Onnx::parse(&file).unwrap_err(), MlError::File);
        assert_eq!(Onnx::parse(&file[..3]).unwrap_err(), MlError::File);
        assert_eq!(Onnx::parse(&[]).unwrap_err(), MlError::File);
    }
}
