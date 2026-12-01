//! A safetensors file: an 8-byte little-endian header length, a JSON
//! header naming each tensor's dtype, shape and byte range, then the
//! bytes. The JSON reader here reads that header and nothing grander.

use std::collections::BTreeMap;

use super::{Dtype, Reader, Stored, Weights, contiguous, values};
use crate::MlError;

/// How deep the header's arrays and objects may nest.
const DEPTH: usize = 16;

/// `weights` as a safetensors file: every tensor as 32-bit floats, in
/// name order.
pub(super) fn write(weights: &Weights) -> Vec<u8> {
    let mut header = String::from("{");
    let mut at = 0_usize;
    for (i, (name, stored)) in weights.tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let end = at + stored.values.len() * 4;
        let shape: Vec<String> = stored.shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            "{}:{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{at},{end}]}}",
            quoted(name),
            shape.join(",")
        ));
        at = end;
    }
    header.push('}');
    // The data starts on a multiple of eight, as the format asks.
    while (header.len() + 8) % 8 != 0 {
        header.push(' ');
    }
    let mut out = Vec::with_capacity(8 + header.len() + at);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for stored in weights.tensors.values() {
        for v in &stored.values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// `text` as a JSON string.
fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub(super) fn read(bytes: &[u8]) -> Result<Weights, MlError> {
    let mut r = Reader::new(bytes);
    let length = Reader::length(r.u64()?)?;
    let header = std::str::from_utf8(r.take(length)?).map_err(|_| MlError::File)?;
    let data = bytes.get(r.at..).ok_or(MlError::File)?;
    let mut parser = Parser {
        text: header.as_bytes(),
        at: 0,
    };
    let Json::Object(entries) = parser.value(0)? else {
        return Err(MlError::File);
    };
    parser.space();
    if parser.at != parser.text.len() {
        return Err(MlError::File);
    }
    let mut tensors = BTreeMap::new();
    for (name, entry) in &entries {
        if name == "__metadata__" {
            continue;
        }
        let dtype = match entry.field("dtype") {
            Some(Json::String(dtype)) => dtype.as_str(),
            _ => return Err(MlError::File),
        };
        let shape = entry.field("shape").ok_or(MlError::File)?.sizes()?;
        let range = entry.field("data_offsets").ok_or(MlError::File)?.sizes()?;
        let &[start, end] = range.as_slice() else {
            return Err(MlError::File);
        };
        let bytes = data.get(start..end).ok_or(MlError::File)?;
        let dtype = match dtype {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            "F64" => Dtype::F64,
            // Integers, bools and the 8-bit floats are not read.
            _ => continue,
        };
        let count = shape.iter().try_fold(1_usize, |n, &dim| n.checked_mul(dim));
        if count.and_then(|n| n.checked_mul(dtype.size())) != Some(bytes.len()) {
            return Err(MlError::File);
        }
        let values = values(dtype, bytes, 0, &shape, &contiguous(&shape))?;
        tensors.insert(name.clone(), Stored { shape, values });
    }
    Ok(Weights { tensors })
}

enum Json {
    Null,
    Bool,
    /// The number as written, read when it is used.
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    fn field(&self, name: &str) -> Option<&Json> {
        match self {
            Self::Object(entries) => entries.iter().find(|(key, _)| key == name).map(|(_, v)| v),
            _ => None,
        }
    }

    /// An array of whole numbers.
    fn sizes(&self) -> Result<Vec<usize>, MlError> {
        let Self::Array(items) = self else {
            return Err(MlError::File);
        };
        items
            .iter()
            .map(|item| match item {
                Self::Number(text) => text.parse().map_err(|_| MlError::File),
                _ => Err(MlError::File),
            })
            .collect()
    }
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn next(&mut self) -> Result<u8, MlError> {
        let byte = self.peek().ok_or(MlError::File)?;
        self.at += 1;
        Ok(byte)
    }

    fn space(&mut self) {
        while self.peek().is_some_and(|b| b.is_ascii_whitespace()) {
            self.at += 1;
        }
    }

    fn expect(&mut self, word: &[u8]) -> Result<(), MlError> {
        if self.text.get(self.at..self.at + word.len()) != Some(word) {
            return Err(MlError::File);
        }
        self.at += word.len();
        Ok(())
    }

    fn value(&mut self, depth: usize) -> Result<Json, MlError> {
        if depth > DEPTH {
            return Err(MlError::File);
        }
        self.space();
        match self.peek().ok_or(MlError::File)? {
            b'{' => {
                self.at += 1;
                let mut entries = Vec::new();
                self.space();
                if self.peek() == Some(b'}') {
                    self.at += 1;
                    return Ok(Json::Object(entries));
                }
                loop {
                    self.space();
                    let key = self.string()?;
                    self.space();
                    self.expect(b":")?;
                    entries.push((key, self.value(depth + 1)?));
                    self.space();
                    match self.next()? {
                        b',' => {}
                        b'}' => return Ok(Json::Object(entries)),
                        _ => return Err(MlError::File),
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    match self.next()? {
                        b',' => {}
                        b']' => return Ok(Json::Array(items)),
                        _ => return Err(MlError::File),
                    }
                }
            }
            b'"' => Ok(Json::String(self.string()?)),
            b't' => self.expect(b"true").map(|()| Json::Bool),
            b'f' => self.expect(b"false").map(|()| Json::Bool),
            b'n' => self.expect(b"null").map(|()| Json::Null),
            b'-' | b'0'..=b'9' => {
                let start = self.at;
                while self
                    .peek()
                    .is_some_and(|b| matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'))
                {
                    self.at += 1;
                }
                let text = self.text.get(start..self.at).ok_or(MlError::File)?;
                Ok(Json::Number(String::from_utf8_lossy(text).into_owned()))
            }
            _ => Err(MlError::File),
        }
    }

    fn string(&mut self) -> Result<String, MlError> {
        self.expect(b"\"")?;
        let mut out = Vec::new();
        loop {
            match self.next()? {
                b'"' => return String::from_utf8(out).map_err(|_| MlError::File),
                b'\\' => {
                    let escaped = match self.next()? {
                        b'u' => {
                            let mut code = self.hex()?;
                            // A pair of surrogates is one character.
                            if (0xd800..0xdc00).contains(&code) {
                                self.expect(b"\\u")?;
                                let low = self.hex()?;
                                if !(0xdc00..0xe000).contains(&low) {
                                    return Err(MlError::File);
                                }
                                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                            }
                            char::from_u32(code).ok_or(MlError::File)?
                        }
                        b'n' => '\n',
                        b't' => '\t',
                        b'r' => '\r',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        other @ (b'"' | b'\\' | b'/') => char::from(other),
                        _ => return Err(MlError::File),
                    };
                    let mut buffer = [0; 4];
                    out.extend_from_slice(escaped.encode_utf8(&mut buffer).as_bytes());
                }
                byte => out.push(byte),
            }
        }
    }

    fn hex(&mut self) -> Result<u32, MlError> {
        let digits = self.text.get(self.at..self.at + 4).ok_or(MlError::File)?;
        let digits = std::str::from_utf8(digits).map_err(|_| MlError::File)?;
        let code = u32::from_str_radix(digits, 16).map_err(|_| MlError::File)?;
        self.at += 4;
        Ok(code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn escaped_names_and_metadata_read() {
        let header = r#" { "__metadata__" : {"k": [1, -2.5e3, true, null]},
            "aé😀\"\n" : {"dtype":"F32","shape":[],"data_offsets":[0,4]} } "#;
        let weights = read(&file(header, &1.5_f32.to_le_bytes())).unwrap();
        assert_eq!(weights.get("a\u{e9}\u{1f600}\"\n", &[]).unwrap(), [1.5]);
    }

    #[test]
    fn what_is_written_reads_back() {
        let header = r#"{"b.x":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},
            "a\"\n":{"dtype":"F32","shape":[],"data_offsets":[8,12]}}"#;
        let data: Vec<u8> = [1.5_f32, -2.0, 7.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let weights = read(&file(header, &data)).unwrap();
        let written = write(&weights);
        assert_eq!(u64::from_le_bytes(written[..8].try_into().unwrap()) % 8, 0);
        assert_eq!(read(&written).unwrap(), weights);
    }

    #[test]
    fn a_wrong_header_is_refused() {
        let data = [0_u8; 8];
        for header in [
            r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#,
            r#"{"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}"#,
            r#"{"a":{"shape":[2],"data_offsets":[0,8]}}"#,
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}"#,
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}} x"#,
            r#"[]"#,
            r#""\ud800""#,
            &"[".repeat(100),
        ] {
            assert!(read(&file(header, &data)).is_err(), "{header}");
        }
        assert!(read(&[1, 0, 0]).is_err());
        assert!(read(&file("{}", &[])).unwrap().is_empty());
    }
}
