//! Reads tensors out of a PyTorch checkpoint, which is what a `.nemo`
//! archive carries its weights in.
//!
//! The checkpoint is a zip file with every entry stored uncompressed.
//! `data.pkl` is a Python pickle of a dictionary from tensor names to
//! tensors, and each tensor points at a storage: a file `data/<key>` of
//! little-endian values. This reads the zip's directory, runs the pickle,
//! and then reads one tensor at a time from the file, so a model's weights
//! are never all in memory twice.
//!
//! A pickle is a program, and a checkpoint is a file from the network. So
//! the machine here knows only the instructions a tensor dictionary needs
//! and builds only the four things one holds: `OrderedDict`, a storage, a
//! tensor, and plain values. Any other instruction, any other callable,
//! a compressed or 64-bit zip, or a tensor that reaches outside its
//! storage is an error. Nothing from the file is ever executed, and the
//! work a pickle can ask for is bounded.
//!
//! The zip's checksums are not verified: that would read the whole file
//! on every load. A damaged value is a wrong weight, not an out-of-bounds
//! read.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::rc::Rc;

use crate::ModelError;
use crate::conformer::Tensors;

/// The largest pickle this reads. The 0.6B checkpoint's is 170 KB.
const MAX_PICKLE: u64 = 16 * 1024 * 1024;
/// The largest zip directory this reads. The 0.6B checkpoint's is 80 KB.
const MAX_DIRECTORY: u64 = 16 * 1024 * 1024;
/// The values a pickle may copy while it runs, so a small file cannot ask
/// for unbounded work.
const MAX_WORK: usize = 64 * 1024 * 1024;
/// The storage type of 32-bit floats.
const FLOATS: &str = "torch FloatStorage";

/// One file inside the zip.
#[derive(Clone, Copy)]
struct Entry {
    /// Where its local header starts, from the start of the zip.
    header: u64,
    size: u64,
}

/// One tensor of the dictionary.
struct TensorInfo {
    storage: String,
    kind: String,
    /// Values in the whole storage.
    stored: u64,
    /// Values before this tensor's first in the storage.
    offset: u64,
    shape: Vec<usize>,
    contiguous: bool,
}

/// An open checkpoint.
pub(crate) struct Checkpoint {
    file: File,
    /// Where the zip starts in `file` and how long it is: a `.nemo` is a
    /// tar with the checkpoint inside it.
    base: u64,
    size: u64,
    entries: HashMap<String, Entry>,
    /// The folder inside the zip, ending in a slash.
    prefix: String,
    tensors: HashMap<String, TensorInfo>,
}

fn bad<T>() -> Result<T, ModelError> {
    Err(ModelError::Weights)
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u64, ModelError> {
    match bytes.get(at..at + 2) {
        Some([a, b]) => Ok(u64::from(u16::from_le_bytes([*a, *b]))),
        _ => bad(),
    }
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u64, ModelError> {
    match bytes.get(at..at + 4) {
        Some([a, b, c, d]) => Ok(u64::from(u32::from_le_bytes([*a, *b, *c, *d]))),
        _ => bad(),
    }
}

impl Checkpoint {
    /// Opens the zip that is `size` bytes of `file` from `base`.
    pub(crate) fn open(file: File, base: u64, size: u64) -> Result<Self, ModelError> {
        let mut checkpoint = Self {
            file,
            base,
            size,
            entries: HashMap::new(),
            prefix: String::new(),
            tensors: HashMap::new(),
        };
        checkpoint.read_directory()?;
        let pickle = checkpoint
            .entries
            .keys()
            .find(|name| *name == "data.pkl" || name.ends_with("/data.pkl"))
            .cloned()
            .ok_or(ModelError::Weights)?;
        checkpoint.prefix = pickle
            .strip_suffix("data.pkl")
            .unwrap_or_default()
            .to_owned();
        if let Some(order) =
            checkpoint.entry_bytes(&format!("{}byteorder", checkpoint.prefix), 16)?
            && order != b"little"
        {
            return bad();
        }
        let program = checkpoint
            .entry_bytes(&pickle, MAX_PICKLE)?
            .ok_or(ModelError::Weights)?;
        checkpoint.tensors = tensors_of(&program)?;
        Ok(checkpoint)
    }

    /// `length` bytes at `at`, counted from the start of the zip.
    fn bytes(&self, at: u64, length: u64) -> Result<Vec<u8>, ModelError> {
        let end = at.checked_add(length).ok_or(ModelError::Weights)?;
        if end > self.size {
            return bad();
        }
        let place = self.base.checked_add(at).ok_or(ModelError::Weights)?;
        let mut out = vec![0; usize::try_from(length).map_err(|_| ModelError::Weights)?];
        let mut file = &self.file;
        file.seek(SeekFrom::Start(place))
            .and_then(|_| file.read_exact(&mut out))
            .map_err(|_| ModelError::Weights)?;
        Ok(out)
    }

    /// Reads the zip's central directory into `entries`.
    fn read_directory(&mut self) -> Result<(), ModelError> {
        // The end record is 22 bytes and may be followed by a comment of
        // up to 65,535.
        let tail_size = self.size.min(22 + 65_535);
        let tail = self.bytes(self.size - tail_size, tail_size)?;
        let end = tail
            .windows(4)
            .rposition(|window| window == b"PK\x05\x06")
            .ok_or(ModelError::Weights)?;
        // The whole record and its comment are there.
        let comment = u16_at(&tail, end + 20)? as usize;
        if end + 22 + comment > tail.len() {
            return bad();
        }
        let count = u16_at(&tail, end + 10)?;
        let length = u32_at(&tail, end + 12)?;
        let start = u32_at(&tail, end + 16)?;
        // All ones in a field means the real value is in a 64-bit record.
        if count == 0xFFFF || length == 0xFFFF_FFFF || start == 0xFFFF_FFFF {
            return bad();
        }
        if length > MAX_DIRECTORY {
            return bad();
        }
        let directory = self.bytes(start, length)?;
        let mut at = 0usize;
        for _ in 0..count {
            if directory.get(at..at + 4) != Some(b"PK\x01\x02") {
                return bad();
            }
            let method = u16_at(&directory, at + 10)?;
            let packed = u32_at(&directory, at + 20)?;
            let size = u32_at(&directory, at + 24)?;
            let name_length = u16_at(&directory, at + 28)? as usize;
            let extra_length = u16_at(&directory, at + 30)? as usize;
            let comment_length = u16_at(&directory, at + 32)? as usize;
            let header = u32_at(&directory, at + 42)?;
            let name = directory
                .get(at + 46..at + 46 + name_length)
                .ok_or(ModelError::Weights)?;
            let name = std::str::from_utf8(name).map_err(|_| ModelError::Weights)?;
            if method != 0 || packed != size || size == 0xFFFF_FFFF || header == 0xFFFF_FFFF {
                return bad();
            }
            self.entries.insert(name.to_owned(), Entry { header, size });
            at += 46 + name_length + extra_length + comment_length;
        }
        Ok(())
    }

    /// Where an entry's bytes start, from the start of the zip.
    fn data_start(&self, entry: Entry) -> Result<u64, ModelError> {
        let header = self.bytes(entry.header, 30)?;
        if header.get(..4) != Some(b"PK\x03\x04") {
            return bad();
        }
        let start = entry.header + 30 + u16_at(&header, 26)? + u16_at(&header, 28)?;
        match start.checked_add(entry.size) {
            Some(end) if end <= self.size => Ok(start),
            _ => bad(),
        }
    }

    /// The whole of a small entry, `None` when the zip has no such entry.
    fn entry_bytes(&self, name: &str, limit: u64) -> Result<Option<Vec<u8>>, ModelError> {
        let Some(entry) = self.entries.get(name).copied() else {
            return Ok(None);
        };
        if entry.size > limit {
            return bad();
        }
        self.bytes(self.data_start(entry)?, entry.size).map(Some)
    }
}

impl Tensors for Checkpoint {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ModelError> {
        let info = self.tensors.get(name).ok_or(ModelError::Weights)?;
        if info.kind != FLOATS || info.shape != shape || !info.contiguous {
            return Err(ModelError::Shape);
        }
        let mut count = 1u64;
        for side in shape {
            count = u64::try_from(*side)
                .ok()
                .and_then(|side| count.checked_mul(side))
                .ok_or(ModelError::Shape)?;
        }
        let entry = self
            .entries
            .get(&format!("{}data/{}", self.prefix, info.storage))
            .copied()
            .ok_or(ModelError::Weights)?;
        // The tensor lies inside what the pickle says the storage holds,
        // and that lies inside the entry the zip really has.
        let last = info.offset.checked_add(count).ok_or(ModelError::Weights)?;
        if last > info.stored
            || info
                .stored
                .checked_mul(4)
                .is_none_or(|bytes| bytes > entry.size)
        {
            return bad();
        }
        let bytes = self.bytes(self.data_start(entry)? + info.offset * 4, count * 4)?;
        let (values, _) = bytes.as_chunks::<4>();
        Ok(values
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect())
    }
}

/// What the pickle machine holds.
#[derive(Clone)]
enum Value {
    /// `None`, a float, or anything else a tensor dictionary carries and
    /// this reader has no use for.
    Other,
    Int(i64),
    Text(String),
    /// A callable or class, as `module name`.
    Global(String),
    Tuple(Vec<Rc<Value>>),
    Dict(Vec<(Rc<Value>, Rc<Value>)>),
    Storage {
        kind: String,
        key: String,
        stored: u64,
    },
    Tensor(Rc<TensorValue>),
}

struct TensorValue {
    kind: String,
    key: String,
    stored: u64,
    offset: u64,
    shape: Vec<usize>,
    stride: Vec<usize>,
}

/// The pickle machine: a stack, the marks on it, and the memo.
struct Machine<'a> {
    program: &'a [u8],
    at: usize,
    stack: Vec<Rc<Value>>,
    marks: Vec<usize>,
    memo: HashMap<u32, Rc<Value>>,
    work: usize,
}

impl Machine<'_> {
    fn take(&mut self, length: usize) -> Result<&[u8], ModelError> {
        let end = self.at.checked_add(length).ok_or(ModelError::Weights)?;
        let bytes = self.program.get(self.at..end).ok_or(ModelError::Weights)?;
        self.at = end;
        Ok(bytes)
    }

    fn byte(&mut self) -> Result<u8, ModelError> {
        Ok(self.take(1)?.first().copied().unwrap_or_default())
    }

    fn number(&mut self, length: usize) -> Result<u32, ModelError> {
        let mut bytes = [0u8; 4];
        for (out, byte) in bytes.iter_mut().zip(self.take(length)?) {
            *out = *byte;
        }
        Ok(u32::from_le_bytes(bytes))
    }

    /// A line of text ending in a newline, as `GLOBAL` writes its names.
    fn line(&mut self) -> Result<String, ModelError> {
        let rest = self.program.get(self.at..).ok_or(ModelError::Weights)?;
        let length = rest
            .iter()
            .position(|byte| *byte == b'\n')
            .ok_or(ModelError::Weights)?;
        let text = std::str::from_utf8(self.take(length)?)
            .map_err(|_| ModelError::Weights)?
            .to_owned();
        self.at += 1;
        Ok(text)
    }

    fn spend(&mut self, values: usize) -> Result<(), ModelError> {
        self.work = self.work.checked_sub(values).ok_or(ModelError::Weights)?;
        Ok(())
    }

    fn push(&mut self, value: Value) {
        self.stack.push(Rc::new(value));
    }

    fn pop(&mut self) -> Result<Rc<Value>, ModelError> {
        // A value below the newest mark belongs to an unfinished tuple.
        if self
            .marks
            .last()
            .is_some_and(|mark| *mark >= self.stack.len())
        {
            return bad();
        }
        self.stack.pop().ok_or(ModelError::Weights)
    }

    /// The values above the newest mark, and the mark gone.
    fn pop_mark(&mut self) -> Result<Vec<Rc<Value>>, ModelError> {
        let mark = self.marks.pop().ok_or(ModelError::Weights)?;
        if mark > self.stack.len() {
            return bad();
        }
        Ok(self.stack.split_off(mark))
    }

    /// Adds pairs to the dictionary on top of the stack.
    fn set_items(&mut self, items: Vec<Rc<Value>>) -> Result<(), ModelError> {
        if !items.len().is_multiple_of(2) {
            return bad();
        }
        let mut top = self.pop()?;
        // A dictionary the memo also holds is copied before it changes,
        // and the memo keeps the earlier copy. Python would change the one
        // dictionary both see; a tensor dictionary never reads a
        // dictionary back from the memo, so the copy is never looked at.
        if Rc::strong_count(&top) > 1
            && let Value::Dict(pairs) = &*top
        {
            self.spend(pairs.len())?;
        }
        let Value::Dict(pairs) = Rc::make_mut(&mut top) else {
            return bad();
        };
        let mut items = items.into_iter();
        while let (Some(key), Some(value)) = (items.next(), items.next()) {
            pairs.push((key, value));
        }
        self.stack.push(top);
        Ok(())
    }

    /// Calls the one of the two callables this reader knows.
    fn reduce(&mut self) -> Result<(), ModelError> {
        let arguments = self.pop()?;
        let callable = self.pop()?;
        let (Value::Global(name), Value::Tuple(arguments)) = (&*callable, &*arguments) else {
            return bad();
        };
        match name.as_str() {
            "collections OrderedDict" if arguments.is_empty() => self.push(Value::Dict(Vec::new())),
            "torch._utils _rebuild_tensor_v2" => {
                let [storage, offset, shape, stride, ..] = arguments.as_slice() else {
                    return bad();
                };
                let (Value::Storage { kind, key, stored }, Value::Int(offset)) =
                    (&**storage, &**offset)
                else {
                    return bad();
                };
                let tensor = TensorValue {
                    kind: kind.clone(),
                    key: key.clone(),
                    stored: *stored,
                    offset: u64::try_from(*offset).map_err(|_| ModelError::Weights)?,
                    shape: sides(shape)?,
                    stride: sides(stride)?,
                };
                self.push(Value::Tensor(Rc::new(tensor)));
            }
            _ => return bad(),
        }
        Ok(())
    }

    /// Turns `('storage', type, key, location, count)` into a storage.
    fn persistent(&mut self) -> Result<(), ModelError> {
        let id = self.pop()?;
        let Value::Tuple(parts) = &*id else {
            return bad();
        };
        let [tag, kind, key, _, stored] = parts.as_slice() else {
            return bad();
        };
        let (Value::Text(tag), Value::Global(kind), Value::Text(key), Value::Int(stored)) =
            (&**tag, &**kind, &**key, &**stored)
        else {
            return bad();
        };
        // The key becomes a file name inside the zip: digits only.
        if tag != "storage" || key.is_empty() || !key.bytes().all(|byte| byte.is_ascii_digit()) {
            return bad();
        }
        self.push(Value::Storage {
            kind: kind.clone(),
            key: key.clone(),
            stored: u64::try_from(*stored).map_err(|_| ModelError::Weights)?,
        });
        Ok(())
    }

    /// Runs to `STOP` and answers the value left on top.
    fn run(&mut self) -> Result<Rc<Value>, ModelError> {
        loop {
            self.spend(1)?;
            match self.byte()? {
                // PROTO
                0x80 => {
                    if self.byte()? > 5 {
                        return bad();
                    }
                }
                // STOP
                b'.' => return self.pop(),
                // MARK
                b'(' => self.marks.push(self.stack.len()),
                // NONE, NEWTRUE, NEWFALSE
                b'N' | 0x88 | 0x89 => self.push(Value::Other),
                // BINFLOAT
                b'G' => {
                    self.take(8)?;
                    self.push(Value::Other);
                }
                // BININT1, BININT2
                b'K' => {
                    let value = self.number(1)?;
                    self.push(Value::Int(i64::from(value)));
                }
                b'M' => {
                    let value = self.number(2)?;
                    self.push(Value::Int(i64::from(value)));
                }
                // BININT: signed
                b'J' => {
                    let value = self.number(4)?;
                    self.push(Value::Int(i64::from(value.cast_signed())));
                }
                // LONG1: a signed little-endian number of up to 8 bytes
                0x8a => {
                    let length = usize::from(self.byte()?);
                    if length > 8 {
                        return bad();
                    }
                    let bytes = self.take(length)?;
                    let negative = bytes.last().is_some_and(|byte| byte & 0x80 != 0);
                    let mut wide = [if negative { 0xFF } else { 0 }; 8];
                    for (out, byte) in wide.iter_mut().zip(bytes) {
                        *out = *byte;
                    }
                    self.push(Value::Int(i64::from_le_bytes(wide)));
                }
                // BINUNICODE, SHORT_BINUNICODE
                op @ (b'X' | 0x8c) => {
                    let length = if op == b'X' {
                        self.number(4)?
                    } else {
                        self.number(1)?
                    };
                    let bytes = self.take(length as usize)?;
                    let text = std::str::from_utf8(bytes).map_err(|_| ModelError::Weights)?;
                    let text = text.to_owned();
                    self.push(Value::Text(text));
                }
                // GLOBAL: two lines, the module and the name
                b'c' => {
                    let module = self.line()?;
                    let name = self.line()?;
                    self.push(Value::Global(format!("{module} {name}")));
                }
                // EMPTY_DICT
                b'}' => self.push(Value::Dict(Vec::new())),
                // EMPTY_TUPLE, EMPTY_LIST: a list is only ever empty here
                b')' | b']' => self.push(Value::Tuple(Vec::new())),
                // TUPLE
                b't' => {
                    let items = self.pop_mark()?;
                    self.push(Value::Tuple(items));
                }
                // TUPLE1, TUPLE2, TUPLE3
                op @ 0x85..=0x87 => {
                    let mut items = Vec::new();
                    for _ in 0x84..op {
                        items.push(self.pop()?);
                    }
                    items.reverse();
                    self.push(Value::Tuple(items));
                }
                // BINPUT, LONG_BINPUT
                op @ (b'q' | b'r') => {
                    let index = self.number(if op == b'q' { 1 } else { 4 })?;
                    let top = self.stack.last().ok_or(ModelError::Weights)?;
                    self.memo.insert(index, Rc::clone(top));
                }
                // BINGET, LONG_BINGET
                op @ (b'h' | b'j') => {
                    let index = self.number(if op == b'h' { 1 } else { 4 })?;
                    let value = self.memo.get(&index).ok_or(ModelError::Weights)?;
                    self.stack.push(Rc::clone(value));
                }
                // SETITEM
                b's' => {
                    let value = self.pop()?;
                    let key = self.pop()?;
                    self.set_items(vec![key, value])?;
                }
                // SETITEMS
                b'u' => {
                    let items = self.pop_mark()?;
                    self.set_items(items)?;
                }
                // REDUCE
                b'R' => self.reduce()?,
                // BINPERSID
                b'Q' => self.persistent()?,
                // BUILD: the state would set attributes on the object
                // below it; a tensor dictionary's is its metadata, which
                // this reader drops.
                b'b' => {
                    self.pop()?;
                    if self.stack.is_empty() {
                        return bad();
                    }
                }
                _ => return bad(),
            }
        }
    }
}

/// A tuple of sizes.
fn sides(value: &Value) -> Result<Vec<usize>, ModelError> {
    let Value::Tuple(items) = value else {
        return bad();
    };
    items
        .iter()
        .map(|item| match &**item {
            Value::Int(side) => usize::try_from(*side).map_err(|_| ModelError::Weights),
            _ => bad(),
        })
        .collect()
}

/// Runs the pickle and lists the tensors of the dictionary it builds.
fn tensors_of(program: &[u8]) -> Result<HashMap<String, TensorInfo>, ModelError> {
    let mut machine = Machine {
        program,
        at: 0,
        stack: Vec::new(),
        marks: Vec::new(),
        memo: HashMap::new(),
        work: MAX_WORK,
    };
    let top = machine.run()?;
    let Value::Dict(pairs) = &*top else {
        return bad();
    };
    let mut tensors = HashMap::new();
    for (key, value) in pairs {
        let (Value::Text(name), Value::Tensor(tensor)) = (&**key, &**value) else {
            continue;
        };
        // Row-major with no gaps: each stride is the product of the sides
        // after it.
        let mut step = 1usize;
        let mut contiguous = tensor.shape.len() == tensor.stride.len();
        for (side, stride) in tensor.shape.iter().zip(&tensor.stride).rev() {
            contiguous &= *stride == step;
            step = step.checked_mul(*side).ok_or(ModelError::Weights)?;
        }
        tensors.insert(
            name.clone(),
            TensorInfo {
                storage: tensor.key.clone(),
                kind: tensor.kind.clone(),
                stored: tensor.stored,
                offset: tensor.offset,
                shape: tensor.shape.clone(),
                contiguous,
            },
        );
    }
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    /// A tensor to write: name, storage key, values the pickle says the
    /// storage holds, offset, shape, stride.
    type Spec<'a> = (&'a str, &'a str, u32, u32, &'a [u32], &'a [u32]);

    fn text(out: &mut Vec<u8>, text: &str) {
        out.push(b'X');
        out.extend((text.len() as u32).to_le_bytes());
        out.extend(text.as_bytes());
    }

    fn int(out: &mut Vec<u8>, value: u32) {
        out.push(b'J');
        out.extend(value.to_le_bytes());
    }

    fn tuple(out: &mut Vec<u8>, values: &[u32]) {
        out.push(b'(');
        for value in values {
            int(out, *value);
        }
        out.push(b't');
    }

    const DICT: &[u8] = b"ccollections\nOrderedDict\n)R";

    /// The pickle `torch.save` writes for a dictionary of these tensors.
    fn pickle(specs: &[Spec<'_>]) -> Vec<u8> {
        let mut out = vec![0x80, 2];
        out.extend(DICT);
        // The dictionary goes into the memo, as torch's does.
        out.extend([b'q', 0, b'(']);
        for (name, key, stored, offset, shape, stride) in specs {
            text(&mut out, name);
            out.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
            text(&mut out, "storage");
            out.extend(b"ctorch\nFloatStorage\n");
            text(&mut out, key);
            text(&mut out, "cpu");
            int(&mut out, *stored);
            out.extend(b"tQ");
            int(&mut out, *offset);
            tuple(&mut out, shape);
            tuple(&mut out, stride);
            out.push(0x89);
            out.extend(DICT);
            out.extend(b"tR");
        }
        out.push(b'u');
        // The metadata torch adds at the end.
        out.extend(b"}");
        text(&mut out, "_metadata");
        out.extend(DICT);
        out.extend(b"sb.");
        out
    }

    /// A zip of these entries, each with `method` as its compression.
    fn zip(entries: &[(&str, Vec<u8>)], method: u16) -> Vec<u8> {
        let mut out = Vec::new();
        let mut directory = Vec::new();
        for (name, bytes) in entries {
            let start = out.len() as u32;
            let mut shared = Vec::new();
            shared.extend([0u8; 2]);
            shared.extend(method.to_le_bytes());
            shared.extend([0u8; 8]);
            shared.extend((bytes.len() as u32).to_le_bytes());
            shared.extend((bytes.len() as u32).to_le_bytes());
            shared.extend((name.len() as u16).to_le_bytes());
            out.extend(b"PK\x03\x04\x14\x00");
            out.extend(&shared);
            // Three bytes of extra field, as torch pads its entries.
            out.extend([3, 0]);
            out.extend(name.as_bytes());
            out.extend([0u8; 3]);
            out.extend(bytes);
            directory.extend(b"PK\x01\x02\x14\x00\x14\x00");
            directory.extend(&shared);
            directory.extend([0u8; 12]);
            directory.extend(start.to_le_bytes());
            directory.extend(name.as_bytes());
        }
        let start = out.len() as u32;
        out.extend(&directory);
        out.extend(b"PK\x05\x06\x00\x00\x00\x00");
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((directory.len() as u32).to_le_bytes());
        out.extend(start.to_le_bytes());
        out.extend([0u8; 2]);
        out
    }

    fn floats(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    /// A checkpoint with storage `0` holding 0..12 and storage `1` holding
    /// 100 and 101.
    fn archive(program: Vec<u8>) -> Vec<u8> {
        let ramp: Vec<f32> = (0..12u8).map(f32::from).collect();
        zip(
            &[
                ("model/data.pkl", program),
                ("model/byteorder", b"little".to_vec()),
                ("model/data/0", floats(&ramp)),
                ("model/data/1", floats(&[100.0, 101.0])),
            ],
            0,
        )
    }

    /// Opens `bytes` as a checkpoint lying `base` bytes into a file.
    fn open(name: &str, bytes: &[u8], base: usize) -> Result<Checkpoint, ModelError> {
        let path = std::env::temp_dir().join(format!(
            "cutlass-checkpoint-{}-{name}.bin",
            std::process::id()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(&vec![0xAB; base]).unwrap();
        file.write_all(bytes).unwrap();
        file.write_all(b"what follows in the tar").unwrap();
        drop(file);
        let file = File::open(&path).unwrap();
        let opened = Checkpoint::open(file, base as u64, bytes.len() as u64);
        std::fs::remove_file(&path).ok();
        opened
    }

    fn usual() -> Vec<u8> {
        pickle(&[
            ("whole", "0", 12, 0, &[3, 4], &[4, 1]),
            ("tail", "0", 12, 8, &[4], &[1]),
            ("pair", "1", 2, 0, &[2], &[1]),
            ("turned", "0", 12, 0, &[4, 3], &[1, 4]),
        ])
    }

    #[test]
    fn tensors_come_back_as_written() {
        for base in [0, 517] {
            let checkpoint = open("round", &archive(usual()), base).unwrap();
            let ramp: Vec<f32> = (0..12u8).map(f32::from).collect();
            assert_eq!(checkpoint.get("whole", &[3, 4]).unwrap(), ramp);
            assert_eq!(checkpoint.get("tail", &[4]).unwrap(), ramp[8..]);
            assert_eq!(checkpoint.get("pair", &[2]).unwrap(), [100.0, 101.0]);
        }
    }

    #[test]
    fn a_wrong_shape_or_a_view_is_a_shape_error() {
        let checkpoint = open("shape", &archive(usual()), 0).unwrap();
        assert_eq!(
            checkpoint.get("whole", &[4, 3]).err(),
            Some(ModelError::Shape)
        );
        assert_eq!(
            checkpoint.get("whole", &[12]).err(),
            Some(ModelError::Shape)
        );
        // `turned` is a transposed view: its values are not in order.
        assert_eq!(
            checkpoint.get("turned", &[4, 3]).err(),
            Some(ModelError::Shape)
        );
        assert_eq!(
            checkpoint.get("absent", &[1]).err(),
            Some(ModelError::Weights)
        );
    }

    #[test]
    fn a_tensor_may_not_reach_outside_its_storage() {
        // Past what the pickle says the storage holds.
        let program = pickle(&[("far", "0", 12, 10, &[4], &[1])]);
        let checkpoint = open("far", &archive(program), 0).unwrap();
        assert_eq!(checkpoint.get("far", &[4]).err(), Some(ModelError::Weights));
        // The pickle says the storage holds more than the zip entry does,
        // which would read into the next entry.
        let program = pickle(&[("wide", "0", 14, 10, &[4], &[1])]);
        let checkpoint = open("wide", &archive(program), 0).unwrap();
        assert_eq!(
            checkpoint.get("wide", &[4]).err(),
            Some(ModelError::Weights)
        );
        // A storage the zip does not have.
        let program = pickle(&[("lost", "7", 4, 0, &[4], &[1])]);
        let checkpoint = open("lost", &archive(program), 0).unwrap();
        assert_eq!(
            checkpoint.get("lost", &[4]).err(),
            Some(ModelError::Weights)
        );
        // A huge offset must not wrap round.
        let program = pickle(&[("wrap", "0", 12, 0x7FFF_FFFF, &[4], &[1])]);
        let checkpoint = open("wrap", &archive(program), 0).unwrap();
        assert_eq!(
            checkpoint.get("wrap", &[4]).err(),
            Some(ModelError::Weights)
        );
    }

    #[test]
    fn a_storage_key_cannot_name_another_file() {
        for key in ["../byteorder", "0/../1", "", "a"] {
            let program = pickle(&[("escape", key, 1, 0, &[1], &[1])]);
            assert!(open("key", &archive(program), 0).is_err(), "{key}");
        }
    }

    #[test]
    fn a_cut_or_damaged_zip_is_refused() {
        let whole = archive(usual());
        // Every shorter file fails: no end record, or a directory that
        // points past the end.
        for keep in [0, 10, 21, whole.len() / 2, whole.len() - 1] {
            assert!(open("cut", &whole[..keep], 0).is_err(), "{keep}");
        }
        let end = whole.len() - 22;
        let mut damaged = whole.clone();
        damaged[end] = b'Q';
        assert!(open("signature", &damaged, 0).is_err());
        // A directory said to start past the end of the file.
        let mut damaged = whole.clone();
        damaged[end + 16..end + 20].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        assert!(open("start", &damaged, 0).is_err());
        // More entries than the directory has.
        let mut damaged = whole.clone();
        damaged[end + 10] = 9;
        assert!(open("count", &damaged, 0).is_err());
        // The 64-bit marker.
        let mut damaged = whole;
        damaged[end + 16..end + 20].copy_from_slice(&[0xFF; 4]);
        assert!(open("zip64", &damaged, 0).is_err());
    }

    #[test]
    fn a_compressed_or_big_endian_checkpoint_is_refused() {
        let packed = zip(&[("model/data.pkl", usual())], 8);
        assert!(open("packed", &packed, 0).is_err());
        let big = zip(
            &[
                ("model/data.pkl", usual()),
                ("model/byteorder", b"big".to_vec()),
            ],
            0,
        );
        assert!(open("big", &big, 0).is_err());
        let empty = zip(&[("model/byteorder", b"little".to_vec())], 0);
        assert!(open("empty", &empty, 0).is_err());
    }

    #[test]
    fn a_local_header_that_points_past_the_end_is_refused() {
        let mut bytes = archive(usual());
        // The first entry is the pickle: stretch its local name length.
        bytes[26..28].copy_from_slice(&0xFFFFu16.to_le_bytes());
        assert!(open("local", &bytes, 0).is_err());
    }

    /// Runs a bare pickle.
    fn run(program: &[u8]) -> Result<HashMap<String, TensorInfo>, ModelError> {
        tensors_of(program)
    }

    #[test]
    fn only_the_known_instructions_and_callables_run() {
        assert!(run(&usual()).is_ok());
        // `os.system("true")`, the classic.
        assert!(run(b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00true\x85R.").is_err());
        // The same callable looked up the protocol 4 way.
        assert!(run(b"\x80\x04\x8c\x02os\x8c\x06system\x93.").is_err());
        // INST, OBJ and NEWOBJ build objects of any class.
        assert!(run(b"\x80\x02(ios\nsystem\n.").is_err());
        assert!(run(b"\x80\x02(cos\nsystem\no.").is_err());
        assert!(run(b"\x80\x02cos\nsystem\n)\x81.").is_err());
        // A known callable with arguments it does not take.
        assert!(run(b"\x80\x02ccollections\nOrderedDict\nK\x01\x85R.").is_err());
        assert!(run(b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n)R.").is_err());
        // A protocol from the future.
        assert!(run(b"\x80\x09}.").is_err());
    }

    #[test]
    fn a_malformed_pickle_is_an_error_not_a_panic() {
        // An empty program, no STOP, an empty stack, a mark with no
        // tuple, a memo slot never written, a cut string, a cut name.
        let cases: [&[u8]; 9] = [
            b"",
            b"\x80\x02}",
            b"\x80\x02.",
            b"\x80\x02t.",
            b"\x80\x02h\x07.",
            b"\x80\x02j\xff\xff\xff\xff.",
            b"\x80\x02X\xff\xff\xff\x7fab.",
            b"\x80\x02cos",
            b"\x80\x02}(K\x01u.",
        ];
        for case in cases {
            assert!(run(case).is_err(), "{case:?}");
        }
        // Values under a mark cannot be taken by an instruction that
        // wants one value.
        assert!(run(b"\x80\x02}(.").is_err());
        // Something other than a dictionary on top.
        assert!(run(b"\x80\x02K\x01.").is_err());
        // Every prefix of a good pickle fails cleanly.
        let good = usual();
        for keep in 0..good.len() {
            assert!(run(&good[..keep]).is_err(), "{keep}");
        }
    }

    #[test]
    fn a_pickle_cannot_ask_for_more_work_than_allowed() {
        let good = usual();
        let mut machine = Machine {
            program: &good,
            at: 0,
            stack: Vec::new(),
            marks: Vec::new(),
            memo: HashMap::new(),
            work: 40,
        };
        assert!(machine.run().is_err());
    }

    #[test]
    fn numbers_keep_their_sign() {
        // A negative offset and a negative size are refused, whichever
        // way the number is written.
        for number in [&b"J\xff\xff\xff\xff"[..], b"\x8a\x01\xff"] {
            let mut program = b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n((".to_vec();
            text(&mut program, "storage");
            program.extend(b"ctorch\nFloatStorage\n");
            text(&mut program, "0");
            text(&mut program, "cpu");
            program.extend(b"K\x04tQ");
            program.extend(number);
            program.extend(b"K\x04\x85K\x01\x85tR.");
            assert!(run(&program).is_err());
        }
    }
}
