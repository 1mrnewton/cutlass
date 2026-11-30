//! Whisper's tokens: byte-level BPE, of which only the way back from ids
//! to bytes is needed, plus the special tokens past the text ones.
//!
//! `tokenizer.json` keeps each text token as GPT-2's printable stand-ins
//! for bytes; [`stand_ins`] turns them back.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::ModelError;

/// The end of the text, and the first special token.
pub(crate) const END: u32 = 50_257;
/// The start of a transcript.
pub(crate) const START: u32 = 50_258;
/// The first language token, English.
pub(crate) const FIRST_LANGUAGE: u32 = 50_259;
/// Translate into English.
pub(crate) const TRANSLATE: u32 = 50_359;
/// Write down what is said.
pub(crate) const TRANSCRIBE: u32 = 50_360;
/// The start of a language-model prompt.
pub(crate) const START_LM: u32 = 50_361;
/// The start of earlier text given as a prompt.
pub(crate) const START_PREVIOUS: u32 = 50_362;
/// No one speaks.
pub(crate) const NO_SPEECH: u32 = 50_363;
/// Text with no times.
pub(crate) const NO_TIMES: u32 = 50_364;
/// `<|0.00|>`; each token on is 20 ms more, up to `<|30.00|>`.
pub(crate) const FIRST_TIME: u32 = 50_365;
/// Every token.
pub(crate) const VOCABULARY: usize = 51_866;

pub(crate) struct Tokens {
    /// Each text token's bytes.
    bytes: Vec<Vec<u8>>,
    /// The special tokens by their text, such as `<|en|>`.
    special: HashMap<String, u32>,
}

/// GPT-2's map from a byte to the character standing in for it: the
/// printable bytes stand for themselves, the rest for 256 on.
fn stand_ins() -> HashMap<char, u8> {
    let printable =
        |byte: u8| (b'!'..=b'~').contains(&byte) || (0xa1..=0xac).contains(&byte) || byte >= 0xae;
    let mut next = 256u32;
    (0..=255u8)
        .filter_map(|byte| {
            let code = if printable(byte) {
                u32::from(byte)
            } else {
                next += 1;
                next - 1
            };
            char::from_u32(code).map(|stand_in| (stand_in, byte))
        })
        .collect()
}

impl Tokens {
    pub(crate) fn load(path: &Path) -> Result<Self, ModelError> {
        let text = std::fs::read(path).map_err(|_| ModelError::Weights)?;
        let json: Value = serde_json::from_slice(&text).map_err(|_| ModelError::Weights)?;
        let vocab = json
            .pointer("/model/vocab")
            .and_then(Value::as_object)
            .ok_or(ModelError::Weights)?;
        let map = stand_ins();
        let mut bytes = vec![Vec::new(); END as usize];
        for (piece, id) in vocab {
            let id = id
                .as_u64()
                .and_then(|id| usize::try_from(id).ok())
                .ok_or(ModelError::Weights)?;
            let Some(slot) = bytes.get_mut(id) else {
                continue;
            };
            *slot = piece
                .chars()
                .map(|c| map.get(&c).copied().ok_or(ModelError::Weights))
                .collect::<Result<_, _>>()?;
        }
        let special = json
            .get("added_tokens")
            .and_then(Value::as_array)
            .ok_or(ModelError::Weights)?
            .iter()
            .filter_map(|token| {
                let id = token.get("id")?.as_u64()?;
                let content = token.get("content")?.as_str()?;
                Some((content.to_owned(), u32::try_from(id).ok()?))
            })
            .collect::<HashMap<_, _>>();
        if special.get("<|endoftext|>") != Some(&END)
            || special.get("<|startoftranscript|>") != Some(&START)
            || special.get("<|0.00|>") != Some(&FIRST_TIME)
            || special.get("<|notimestamps|>") != Some(&NO_TIMES)
        {
            return Err(ModelError::Weights);
        }
        Ok(Self { bytes, special })
    }

    /// The bytes of text token `id`; nothing for a special one.
    pub(crate) fn bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], Vec::as_slice)
    }

    /// The text of `ids`, special tokens left out.
    pub(crate) fn text(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|id| self.bytes(*id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Whether language token `id` is one written without spaces between
    /// words, whose words OpenAI splits by character: Chinese, Japanese,
    /// Thai, Lao, Burmese and Cantonese.
    pub(crate) fn unspaced(&self, id: u32) -> bool {
        ["zh", "ja", "th", "lo", "my", "yue"]
            .iter()
            .any(|code| self.language(code) == Some(id))
    }

    /// The code of language token `id`, such as `en`.
    pub(crate) fn code(&self, id: u32) -> Option<&str> {
        if !(FIRST_LANGUAGE..TRANSLATE).contains(&id) {
            return None;
        }
        self.special
            .iter()
            .find(|(_, token)| **token == id)
            .and_then(|(text, _)| text.strip_prefix("<|")?.strip_suffix("|>"))
    }

    /// The token of a language code such as `en`.
    pub(crate) fn language(&self, code: &str) -> Option<u32> {
        self.special
            .get(&format!("<|{code}|>"))
            .copied()
            .filter(|id| (FIRST_LANGUAGE..TRANSLATE).contains(id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_byte_has_one_stand_in() {
        let map = stand_ins();
        assert_eq!(map.len(), 256);
        assert_eq!(map.get(&'Ġ'), Some(&b' '));
        assert_eq!(map.get(&'Ċ'), Some(&b'\n'));
        assert_eq!(map.get(&'a'), Some(&b'a'));
        assert_eq!(map.get(&'Ã'), Some(&0xc3));
    }
}
