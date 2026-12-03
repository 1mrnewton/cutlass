//! A pickle read for the tensors in it, with nothing run.
//!
//! The instructions `torch.save` writes (protocols 2 to 5) are stepped
//! through on a stack, as Python's `pickle` does, except that a class or
//! function is only ever a name. `collections.OrderedDict` becomes a
//! dictionary; `torch._utils._rebuild_tensor_v2` (and `_rebuild_tensor`)
//! a tensor view of a storage that a persistent id names; the parameter
//! rebuilders hand back the tensor they wrap. Every other call or class
//! makes an opaque object, so a checkpoint's hyper-parameters and other
//! Python objects read without being understood.
//!
//! Values live in one list and refer to each other by index, so the memo
//! hands out the same dictionary that later instructions fill, and a
//! copy never costs more than an index.

use std::collections::HashMap;

use super::{Dtype, Reader};
use crate::MlError;

/// How deep [`Pickle::tensors`] follows nested containers.
const DEPTH: usize = 64;

/// A value on the stack: a plain one, or an index into the items.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Item(usize),
}

/// A value that holds more than a number.
#[derive(Debug)]
enum Item {
    Str(String),
    Bytes,
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Set,
    /// A class or function, as `module.name`.
    Global(String),
    Storage(Storage),
    Tensor(Tensor),
    /// Anything else Python would have built.
    Object,
}

/// A storage a persistent id names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Storage {
    pub dtype: Dtype,
    pub key: String,
    /// Elements into the stored one, for a legacy view of a storage.
    pub base: usize,
}

/// A tensor: a view of a storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Tensor {
    pub storage: Storage,
    /// In elements.
    pub offset: usize,
    pub shape: Vec<usize>,
    /// In elements.
    pub stride: Vec<usize>,
}

/// One pickle's values and the one it ended with.
#[derive(Debug)]
pub(super) struct Pickle {
    items: Vec<Item>,
    root: Value,
}

/// Steps through one pickle, from the reader's place to its stop.
pub(super) fn load(reader: &mut Reader<'_>) -> Result<Pickle, MlError> {
    let mut machine = Machine::default();
    loop {
        if machine.step(reader)? {
            let root = machine.pop()?;
            return Ok(Pickle {
                items: machine.items,
                root,
            });
        }
    }
}

#[derive(Default)]
struct Machine {
    items: Vec<Item>,
    stack: Vec<Value>,
    /// Where each open mark left the stack.
    marks: Vec<usize>,
    memo: HashMap<u64, Value>,
}

impl Machine {
    /// Runs one instruction; true at the stop.
    fn step(&mut self, r: &mut Reader<'_>) -> Result<bool, MlError> {
        let op = r.u8()?;
        match op {
            b'.' => return Ok(true),
            // PROTO and FRAME: the version and a length, not needed.
            0x80 => {
                r.u8()?;
            }
            0x95 => {
                r.u64()?;
            }
            b'(' => self.marks.push(self.stack.len()),
            b'0' => {
                self.pop()?;
            }
            b'1' => {
                self.pop_mark()?;
            }
            b'2' => {
                let top = *self.stack.last().ok_or(MlError::File)?;
                self.stack.push(top);
            }
            b'J' => self
                .stack
                .push(Value::Int(i32::from_le_bytes(r.array()?).into())),
            b'K' => self.stack.push(Value::Int(r.u8()?.into())),
            b'M' => self.stack.push(Value::Int(r.u16()?.into())),
            0x8a => {
                let count = usize::from(r.u8()?);
                self.long(r.take(count)?);
            }
            0x8b => {
                let count = Reader::length(r.u32()?.into())?;
                self.long(r.take(count)?);
            }
            b'G' => self
                .stack
                .push(Value::Float(f64::from_be_bytes(r.array()?))),
            b'N' => self.stack.push(Value::None),
            0x88 => self.stack.push(Value::Bool(true)),
            0x89 => self.stack.push(Value::Bool(false)),
            b'X' | b'T' => {
                let count = Reader::length(r.u32()?.into())?;
                self.text(r.take(count)?);
            }
            0x8c | b'U' => {
                let count = usize::from(r.u8()?);
                self.text(r.take(count)?);
            }
            0x8d => {
                let count = Reader::length(r.u64()?)?;
                self.text(r.take(count)?);
            }
            b'B' | b'C' | 0x8e | 0x96 => {
                let count = match op {
                    b'B' => Reader::length(r.u32()?.into())?,
                    b'C' => usize::from(r.u8()?),
                    _ => Reader::length(r.u64()?)?,
                };
                r.take(count)?;
                self.push(Item::Bytes);
            }
            b')' => self.push(Item::Tuple(Vec::new())),
            b't' => {
                let values = self.pop_mark()?;
                self.push(Item::Tuple(values));
            }
            0x85..=0x87 => {
                let count = usize::from(op - 0x84);
                let at = self.stack.len().checked_sub(count).ok_or(MlError::File)?;
                let values = self.stack.split_off(at);
                self.push(Item::Tuple(values));
            }
            b']' => self.push(Item::List(Vec::new())),
            b'l' => {
                let values = self.pop_mark()?;
                self.push(Item::List(values));
            }
            b'a' => {
                let value = self.pop()?;
                if let Some(Item::List(list)) = self.top_item()? {
                    list.push(value);
                }
            }
            b'e' => {
                let values = self.pop_mark()?;
                if let Some(Item::List(list)) = self.top_item()? {
                    list.extend(values);
                }
            }
            b'}' => self.push(Item::Dict(Vec::new())),
            b'd' => {
                let values = self.pop_mark()?;
                self.push(Item::Dict(pairs(&values)));
            }
            b's' => {
                let value = self.pop()?;
                let key = self.pop()?;
                if let Some(Item::Dict(dict)) = self.top_item()? {
                    dict.push((key, value));
                }
            }
            b'u' => {
                let values = self.pop_mark()?;
                if let Some(Item::Dict(dict)) = self.top_item()? {
                    dict.extend(pairs(&values));
                }
            }
            0x8f => self.push(Item::Set),
            0x90 => {
                self.pop_mark()?;
                self.top_item()?;
            }
            0x91 => {
                self.pop_mark()?;
                self.push(Item::Set);
            }
            b'c' => {
                let module = line(r)?;
                let name = line(r)?;
                self.push(Item::Global(format!("{module}.{name}")));
            }
            0x93 => {
                let name = self.pop()?;
                let module = self.pop()?;
                let global = match (self.text_of(module), self.text_of(name)) {
                    (Some(module), Some(name)) => format!("{module}.{name}"),
                    _ => return Err(MlError::File),
                };
                self.push(Item::Global(global));
            }
            b'R' => {
                let arguments = self.pop()?;
                let function = self.pop()?;
                let value = self.reduce(function, arguments);
                self.stack.push(value);
            }
            b'b' => {
                self.pop()?;
                self.top_item()?;
            }
            0x81 | 0x92 => {
                if op == 0x92 {
                    self.pop()?;
                }
                self.pop()?;
                let class = self.pop()?;
                match self.text_of(class) {
                    Some("collections.OrderedDict" | "builtins.dict") => {
                        self.push(Item::Dict(Vec::new()));
                    }
                    _ => self.push(Item::Object),
                }
            }
            b'Q' => {
                let id = self.pop()?;
                let item = self.persistent(id);
                self.push(item);
            }
            b'P' => {
                line(r)?;
                self.push(Item::Object);
            }
            b'p' => {
                let key = number(&line(r)?)?;
                self.memoize(key)?;
            }
            b'q' => self.memoize(r.u8()?.into())?,
            b'r' => self.memoize(r.u32()?.into())?,
            0x94 => self.memoize(self.memo.len() as u64)?,
            b'g' => {
                let key = number(&line(r)?)?;
                self.fetch(key)?;
            }
            b'h' => self.fetch(r.u8()?.into())?,
            b'j' => self.fetch(r.u32()?.into())?,
            _ => return Err(MlError::File),
        }
        Ok(false)
    }

    fn push(&mut self, item: Item) {
        let value = self.make(item);
        self.stack.push(value);
    }

    fn make(&mut self, item: Item) -> Value {
        self.items.push(item);
        Value::Item(self.items.len() - 1)
    }

    fn pop(&mut self) -> Result<Value, MlError> {
        self.stack.pop().ok_or(MlError::File)
    }

    /// Everything above the last mark, which is closed.
    fn pop_mark(&mut self) -> Result<Vec<Value>, MlError> {
        let at = self.marks.pop().ok_or(MlError::File)?;
        if at > self.stack.len() {
            return Err(MlError::File);
        }
        Ok(self.stack.split_off(at))
    }

    /// The item at the top of the stack, if it is one; an empty stack is
    /// an error.
    fn top_item(&mut self) -> Result<Option<&mut Item>, MlError> {
        match self.stack.last().ok_or(MlError::File)? {
            Value::Item(index) => Ok(self.items.get_mut(*index)),
            _ => Ok(None),
        }
    }

    fn memoize(&mut self, key: u64) -> Result<(), MlError> {
        let top = *self.stack.last().ok_or(MlError::File)?;
        self.memo.insert(key, top);
        Ok(())
    }

    fn fetch(&mut self, key: u64) -> Result<(), MlError> {
        let value = *self.memo.get(&key).ok_or(MlError::File)?;
        self.stack.push(value);
        Ok(())
    }

    /// A little-endian two's-complement integer; one too long for `i64`
    /// is opaque.
    fn long(&mut self, bytes: &[u8]) {
        if bytes.len() > 8 {
            self.push(Item::Object);
            return;
        }
        let fill = if bytes.last().is_some_and(|b| b & 0x80 != 0) {
            0xff
        } else {
            0
        };
        let mut full = [fill; 8];
        full.iter_mut()
            .zip(bytes)
            .for_each(|(to, from)| *to = *from);
        self.stack.push(Value::Int(i64::from_le_bytes(full)));
    }

    fn text(&mut self, bytes: &[u8]) {
        self.push(Item::Str(String::from_utf8_lossy(bytes).into_owned()));
    }

    /// A string's or a global's text.
    fn text_of(&self, value: Value) -> Option<&str> {
        match item(&self.items, value)? {
            Item::Str(text) | Item::Global(text) => Some(text),
            _ => None,
        }
    }

    /// What calling `function` with `arguments` makes.
    fn reduce(&mut self, function: Value, arguments: Value) -> Value {
        let arguments = match item(&self.items, arguments) {
            Some(Item::Tuple(values)) => values.clone(),
            _ => Vec::new(),
        };
        let name = self.text_of(function).unwrap_or_default();
        let made = match name {
            "collections.OrderedDict" | "builtins.dict" => Item::Dict(Vec::new()),
            "torch._utils._rebuild_tensor" | "torch._utils._rebuild_tensor_v2" => {
                match self.tensor(&arguments) {
                    Some(tensor) => Item::Tensor(tensor),
                    None => Item::Object,
                }
            }
            "torch._utils._rebuild_parameter"
            | "torch._utils._rebuild_parameter_with_state"
            | "torch.Size" => match arguments.first() {
                Some(&value) => return value,
                None => Item::Object,
            },
            _ => Item::Object,
        };
        self.make(made)
    }

    /// `(storage, offset, size, stride, ...)`.
    fn tensor(&self, arguments: &[Value]) -> Option<Tensor> {
        let Some(Item::Storage(storage)) = item(&self.items, *arguments.first()?) else {
            return None;
        };
        Some(Tensor {
            storage: storage.clone(),
            offset: unsigned(*arguments.get(1)?)?,
            shape: self.sizes(*arguments.get(2)?)?,
            stride: self.sizes(*arguments.get(3)?)?,
        })
    }

    fn sizes(&self, value: Value) -> Option<Vec<usize>> {
        match item(&self.items, value)? {
            Item::Tuple(values) | Item::List(values) => {
                values.iter().map(|&value| unsigned(value)).collect()
            }
            _ => None,
        }
    }

    /// `('storage', class or dtype, key, location, count[, view])`.
    fn persistent(&self, id: Value) -> Item {
        let Some(Item::Tuple(parts)) = item(&self.items, id) else {
            return Item::Object;
        };
        let text = |at: usize| parts.get(at).and_then(|&value| self.text_of(value));
        let (Some("storage"), Some(class), Some(key)) = (text(0), text(1), text(2)) else {
            return Item::Object;
        };
        let Some(dtype) = Dtype::torch(class) else {
            return Item::Object;
        };
        // A legacy view: (view key, offset, size).
        let base = match parts.get(5).and_then(|&view| item(&self.items, view)) {
            Some(Item::Tuple(view)) => view.get(1).and_then(|&value| unsigned(value)),
            _ => Some(0),
        };
        match base {
            Some(base) => Item::Storage(Storage {
                dtype,
                key: key.to_owned(),
                base,
            }),
            None => Item::Object,
        }
    }
}

impl Pickle {
    /// Every tensor reachable from the root, named by the keys and list
    /// places that lead to it, joined with dots.
    pub(super) fn tensors(&self) -> Result<Vec<(String, &Tensor)>, MlError> {
        let mut found = Vec::new();
        // Each item once, and a little over for a tensor kept in two
        // places; a pickle whose containers share each other many times
        // over is refused before the walk can grow without end.
        let mut budget = self.items.len().saturating_mul(4).saturating_add(64);
        self.walk(self.root, String::new(), 0, &mut budget, &mut found)?;
        Ok(found)
    }

    fn walk<'a>(
        &'a self,
        value: Value,
        name: String,
        depth: usize,
        budget: &mut usize,
        found: &mut Vec<(String, &'a Tensor)>,
    ) -> Result<(), MlError> {
        *budget = budget.checked_sub(1).ok_or(MlError::File)?;
        if depth > DEPTH {
            return Ok(());
        }
        let join = |key: String| {
            if name.is_empty() {
                key
            } else {
                format!("{name}.{key}")
            }
        };
        match item(&self.items, value) {
            Some(Item::Tensor(tensor)) => found.push((name, tensor)),
            Some(Item::Dict(pairs)) => {
                for &(key, value) in pairs {
                    let key = match key {
                        Value::Int(number) => number.to_string(),
                        _ => match item(&self.items, key) {
                            Some(Item::Str(text)) => text.clone(),
                            _ => continue,
                        },
                    };
                    self.walk(value, join(key), depth + 1, budget, found)?;
                }
            }
            Some(Item::List(values) | Item::Tuple(values)) => {
                for (index, &value) in values.iter().enumerate() {
                    self.walk(value, join(index.to_string()), depth + 1, budget, found)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Every storage a persistent id named.
    pub(super) fn storages(&self) -> impl Iterator<Item = &Storage> {
        self.items.iter().filter_map(|item| match item {
            Item::Storage(storage) => Some(storage),
            _ => None,
        })
    }

    /// The value at `key` when the root is a dictionary with string keys.
    pub(super) fn lookup(&self, key: &str) -> Option<Value> {
        let Some(Item::Dict(pairs)) = item(&self.items, self.root) else {
            return None;
        };
        pairs
            .iter()
            .find_map(|&(name, value)| match item(&self.items, name) {
                Some(Item::Str(text)) if text == key => Some(value),
                _ => None,
            })
    }

    /// The root as a list of strings.
    pub(super) fn strings(&self) -> Result<Vec<String>, MlError> {
        let Some(Item::List(values)) = item(&self.items, self.root) else {
            return Err(MlError::File);
        };
        values
            .iter()
            .map(|&value| match item(&self.items, value) {
                Some(Item::Str(text)) => Ok(text.clone()),
                _ => Err(MlError::File),
            })
            .collect()
    }
}

fn item(items: &[Item], value: Value) -> Option<&Item> {
    match value {
        Value::Item(index) => items.get(index),
        _ => None,
    }
}

fn unsigned(value: Value) -> Option<usize> {
    match value {
        Value::Int(number) => usize::try_from(number).ok(),
        _ => None,
    }
}

/// Keys and values in turn; an odd one left over is dropped.
fn pairs(values: &[Value]) -> Vec<(Value, Value)> {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[key, value]| (key, value))
        .collect()
}

/// Text up to the next newline, which is passed.
fn line(r: &mut Reader<'_>) -> Result<String, MlError> {
    let rest = r.bytes.get(r.at..).ok_or(MlError::File)?;
    let end = rest.iter().position(|&b| b == b'\n').ok_or(MlError::File)?;
    let text = String::from_utf8_lossy(r.take(end)?).into_owned();
    r.take(1)?;
    Ok(text)
}

fn number(text: &str) -> Result<u64, MlError> {
    text.trim().parse().map_err(|_| MlError::File)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(bytes: &[u8]) -> Result<Pickle, MlError> {
        load(&mut Reader::new(bytes))
    }

    #[test]
    fn a_list_holding_itself_is_walked_without_end() {
        // PROTO 2, EMPTY_LIST, BINPUT 0, BINGET 0, APPEND, STOP.
        let pickle = run(&[0x80, 2, b']', b'q', 0, b'h', 0, b'a', b'.']).unwrap();
        assert!(pickle.tensors().unwrap().is_empty());
    }

    #[test]
    fn containers_shared_many_times_over_are_refused() {
        // A list of the list before it, twice, forty times: 2^40 paths.
        let mut bytes = vec![0x80, 2, b']'];
        for key in 0..40_u8 {
            bytes.extend([b'q', key, b'(', b'h', key, b'h', key, b'l']);
        }
        bytes.push(b'.');
        assert_eq!(run(&bytes).unwrap().tensors().err(), Some(MlError::File));
    }

    #[test]
    fn broken_instructions_are_refused() {
        // Unknown opcode, stop with nothing, append with nothing, a get
        // with no put, a mark never closed by a tuple, cut short.
        for bytes in [
            &[0x80, 2, 0xff][..],
            b".",
            b"a.",
            &[b'h', 3, b'.'],
            b"t.",
            &[b'X', 9, 0, 0, 0, b'a'],
            b"ca",
        ] {
            assert!(run(bytes).is_err(), "{bytes:?}");
        }
    }

    #[test]
    fn integers_read_signed() {
        let pickle = run(&[0x8a, 2, 0xff, 0x7f, b'.']).unwrap();
        assert_eq!(pickle.root, Value::Int(0x7fff));
        let pickle = run(&[0x8a, 1, 0xfe, b'.']).unwrap();
        assert_eq!(pickle.root, Value::Int(-2));
        let pickle = run(&[b'J', 0xff, 0xff, 0xff, 0xff, b'.']).unwrap();
        assert_eq!(pickle.root, Value::Int(-1));
    }
}
