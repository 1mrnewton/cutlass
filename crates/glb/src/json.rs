//! Reading typed fields out of the scene description. A field that is not
//! there is `None`; a field of the wrong type is refused by name.

use serde_json::Value;

use crate::GlbError;
use crate::limits::{Cap, Limits};

/// Parses `text` once a pass over its marks has shown that what it would
/// become is within the limits.
pub(crate) fn parse(text: &[u8], limits: &Limits) -> Result<Value, GlbError> {
    Cap::JsonBytes.hold(text.len(), limits.json_bytes)?;
    parse_any_length(text, limits)
}

/// As [`parse`], for text that may be long because files are written into
/// it.
pub(crate) fn parse_any_length(text: &[u8], limits: &Limits) -> Result<Value, GlbError> {
    hold_values(text, limits)?;
    let root: Value =
        serde_json::from_slice(text).map_err(|error| GlbError::Json(error.to_string()))?;
    if !root.is_object() {
        return Err(GlbError::Damaged("its scene description is empty"));
    }
    Ok(root)
}

/// Refuses what [`parse`] would for its size.
pub(crate) fn hold(text: &[u8], limits: &Limits) -> Result<(), GlbError> {
    Cap::JsonBytes.hold(text.len(), limits.json_bytes)?;
    hold_values(text, limits)
}

fn hold_values(text: &[u8], limits: &Limits) -> Result<(), GlbError> {
    let (values, objects) = count(text);
    Cap::JsonValues.hold(values, limits.json_values)?;
    Cap::JsonValues.hold(objects, limits.json_objects)?;
    Ok(())
}

/// At least as many values and objects as `text` holds: every value but the
/// first comes after an opening mark, a comma or a colon.
fn count(text: &[u8]) -> (usize, usize) {
    let (mut values, mut objects) = (1, 0);
    let (mut quoted, mut escaped) = (false, false);
    for byte in text {
        if quoted {
            match byte {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => quoted = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => quoted = true,
            b'{' => {
                objects += 1;
                values += 1;
            }
            b'[' | b',' | b':' => values += 1,
            _ => {}
        }
    }
    (values, objects)
}

/// The list under `key`, empty when there is none.
pub(crate) fn list<'a>(value: &'a Value, key: &'static str) -> Result<&'a [Value], GlbError> {
    match value.get(key) {
        None => Ok(&[]),
        Some(Value::Array(items)) => Ok(items),
        Some(_) => Err(GlbError::Field(key)),
    }
}

/// The whole number under `key`.
pub(crate) fn whole(value: &Value, key: &'static str) -> Result<Option<usize>, GlbError> {
    value
        .get(key)
        .map(|found| as_whole(found).ok_or(GlbError::Field(key)))
        .transpose()
}

/// `value` as a whole number. Some exporters write `3.0` for 3.
pub(crate) fn as_whole(value: &Value) -> Option<usize> {
    const EXACT: f64 = 9_007_199_254_740_992.0;
    let whole = value.as_u64().or_else(|| {
        let number = value.as_f64()?;
        ((0.0..EXACT).contains(&number) && number.fract() == 0.0).then_some(number as u64)
    })?;
    usize::try_from(whole).ok()
}

/// The list of whole numbers under `key`, empty when there is none.
pub(crate) fn wholes(value: &Value, key: &'static str) -> Result<Vec<usize>, GlbError> {
    list(value, key)?
        .iter()
        .map(|item| as_whole(item).ok_or(GlbError::Field(key)))
        .collect()
}

/// The number under `key`, finite as an `f32`.
pub(crate) fn number(value: &Value, key: &'static str) -> Result<Option<f32>, GlbError> {
    value
        .get(key)
        .map(|found| as_number(found).ok_or(GlbError::Field(key)))
        .transpose()
}

pub(crate) fn as_number(value: &Value) -> Option<f32> {
    let number = value.as_f64()? as f32;
    number.is_finite().then_some(number)
}

/// The `N` numbers under `key`.
pub(crate) fn numbers<const N: usize>(
    value: &Value,
    key: &'static str,
) -> Result<Option<[f32; N]>, GlbError> {
    let Some(found) = value.get(key) else {
        return Ok(None);
    };
    let items = found
        .as_array()
        .filter(|items| items.len() == N)
        .ok_or(GlbError::Field(key))?;
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = as_number(item).ok_or(GlbError::Field(key))?;
    }
    Ok(Some(out))
}

/// The switch under `key`, off when there is none.
pub(crate) fn switch(value: &Value, key: &'static str) -> Result<bool, GlbError> {
    match value.get(key) {
        None => Ok(false),
        Some(found) => found.as_bool().ok_or(GlbError::Field(key)),
    }
}

/// The text under `key`.
pub(crate) fn text<'a>(value: &'a Value, key: &'static str) -> Result<Option<&'a str>, GlbError> {
    value
        .get(key)
        .map(|found| found.as_str().ok_or(GlbError::Field(key)))
        .transpose()
}

/// What `value` holds for the extension `name`.
pub(crate) fn extension<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value.get("extensions")?.get(name)
}

/// `text` as it may be shown: printable characters, no more than `most`.
pub(crate) fn shown(text: &str, most: usize) -> String {
    text.chars()
        .filter(|letter| !letter.is_control())
        .take(most)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_is_never_less_than_the_values_and_skips_text() {
        assert_eq!(count(b"{}"), (2, 1));
        assert_eq!(count(br#"{"a":[1,2,{"b":3}]}"#), (8, 2));
        assert_eq!(count(br#"["{[,:\"{[,:"]"#), (2, 0));
    }

    #[test]
    fn whole_numbers_may_be_written_with_a_point_but_not_a_fraction() {
        let value: Value = serde_json::from_str(
            r#"{"a":3.0,"b":3.5,"c":-1,"d":1e300,"e":18446744073709551615,"f":"3"}"#,
        )
        .unwrap();
        assert_eq!(whole(&value, "a"), Ok(Some(3)));
        for bad in ["b", "c", "d", "f"] {
            assert_eq!(whole(&value, bad), Err(GlbError::Field(bad)));
        }
        assert_eq!(whole(&value, "e"), Ok(Some(usize::MAX)));
        assert_eq!(whole(&value, "missing"), Ok(None));
    }

    #[test]
    fn a_number_past_an_f32_is_refused() {
        let value: Value = serde_json::from_str(r#"{"a":1e39,"b":[1,2],"c":[1,"x",3]}"#).unwrap();
        assert_eq!(number(&value, "a"), Err(GlbError::Field("a")));
        assert_eq!(numbers::<3>(&value, "b"), Err(GlbError::Field("b")));
        assert_eq!(numbers::<3>(&value, "c"), Err(GlbError::Field("c")));
        assert_eq!(numbers::<2>(&value, "b"), Ok(Some([1.0, 2.0])));
    }
}
