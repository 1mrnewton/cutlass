//! A change from one value written as JSON to another: what a saved undo
//! step holds in place of a whole draft.
//!
//! Objects change by key. An array whose elements are all objects with a
//! string `id`, none twice, changes by id, with the ids' new order when
//! they are not the same ids in the same order; any other array changes
//! element by element when its length stays, and is taken whole when not.
//! A value of any other kind is taken whole. A step that changes one clip
//! of a large draft is then a few hundred bytes.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// How to turn one value into another.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Patch {
    /// Take this value.
    Set(Value),
    /// Change these keys of an object, adding those it lacks, and take out
    /// those named in `remove`.
    Object {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        change: Vec<(String, Patch)>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        remove: Vec<String>,
    },
    /// Change the elements of an array with these ids, adding those it
    /// lacks, then, when `order` is there, put them in that order, leaving
    /// out the ids it does not name.
    Ids {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        change: Vec<(String, Patch)>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        order: Option<Vec<String>>,
    },
    /// Change the elements of an array at these places.
    Places { change: Vec<(usize, Patch)> },
}

/// Why a patch did not fit the value it was put on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    /// An object or array patch met a value of another kind.
    Kind,
    /// A key, id or place the patch changes is not in the value.
    Missing(String),
    /// An array changed by id has an element with no id, or one twice.
    NoIds,
}

impl std::fmt::Display for PatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kind => write!(f, "the change is for a value of another kind"),
            Self::Missing(name) => write!(f, "the change names {name}, which is not there"),
            Self::NoIds => write!(f, "the list it changes by id has no ids, or one twice"),
        }
    }
}

impl std::error::Error for PatchError {}

impl Patch {
    /// A patch that changes nothing.
    #[cfg(test)]
    #[must_use]
    pub fn none() -> Self {
        Self::Object {
            change: Vec::new(),
            remove: Vec::new(),
        }
    }
}

/// The patch that turns `from` into `to`; `None` when they are equal.
#[must_use]
pub fn diff(from: &Value, to: &Value) -> Option<Patch> {
    if from == to {
        return None;
    }
    Some(match (from, to) {
        (Value::Object(from), Value::Object(to)) => {
            let change = to
                .iter()
                .filter_map(|(key, value)| match from.get(key) {
                    Some(old) => diff(old, value).map(|patch| (key.clone(), patch)),
                    None => Some((key.clone(), Patch::Set(value.clone()))),
                })
                .collect();
            let remove = from
                .keys()
                .filter(|key| !to.contains_key(*key))
                .cloned()
                .collect();
            Patch::Object { change, remove }
        }
        (Value::Array(from), Value::Array(to)) => match (ids(from), ids(to)) {
            (Some(from_ids), Some(to_ids)) => {
                let old: BTreeMap<&str, &Value> =
                    from_ids.iter().copied().zip(from.iter()).collect();
                let change = to_ids
                    .iter()
                    .zip(to)
                    .filter_map(|(id, value)| match old.get(id) {
                        Some(before) => diff(before, value).map(|patch| ((*id).to_owned(), patch)),
                        None => Some(((*id).to_owned(), Patch::Set(value.clone()))),
                    })
                    .collect();
                let order = (from_ids != to_ids)
                    .then(|| to_ids.iter().map(|id| (*id).to_owned()).collect());
                Patch::Ids { change, order }
            }
            _ if from.len() == to.len() => Patch::Places {
                change: from
                    .iter()
                    .zip(to)
                    .enumerate()
                    .filter_map(|(place, (old, new))| diff(old, new).map(|patch| (place, patch)))
                    .collect(),
            },
            _ => Patch::Set(Value::Array(to.clone())),
        },
        _ => Patch::Set(to.clone()),
    })
}

/// The ids of `items` when every one is an object with a string `id` and
/// no id comes twice.
fn ids(items: &[Value]) -> Option<Vec<&str>> {
    let ids: Vec<&str> = items
        .iter()
        .map(|item| item.get("id").and_then(Value::as_str))
        .collect::<Option<_>>()?;
    let unique: BTreeSet<&str> = ids.iter().copied().collect();
    (unique.len() == ids.len()).then_some(ids)
}

/// Put `patch` on `value`. On an error `value` may be partly changed.
pub fn apply(value: &mut Value, patch: &Patch) -> Result<(), PatchError> {
    match patch {
        Patch::Set(new) => {
            *value = new.clone();
            Ok(())
        }
        Patch::Object { change, remove } => {
            let Value::Object(object) = value else {
                return Err(PatchError::Kind);
            };
            for (key, patch) in change {
                match (object.get_mut(key), patch) {
                    (Some(old), patch) => apply(old, patch)?,
                    (None, Patch::Set(new)) => {
                        object.insert(key.clone(), new.clone());
                    }
                    (None, _) => return Err(PatchError::Missing(key.clone())),
                }
            }
            for key in remove {
                object.remove(key);
            }
            Ok(())
        }
        Patch::Ids { change, order } => {
            let Value::Array(items) = value else {
                return Err(PatchError::Kind);
            };
            let mut ids: Vec<String> = Vec::with_capacity(items.len());
            let mut pool: Map<String, Value> = Map::new();
            for item in items.drain(..) {
                let id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or(PatchError::NoIds)?
                    .to_owned();
                if pool.insert(id.clone(), item).is_some() {
                    return Err(PatchError::NoIds);
                }
                ids.push(id);
            }
            for (id, patch) in change {
                match (pool.get_mut(id), patch) {
                    (Some(old), patch) => apply(old, patch)?,
                    (None, Patch::Set(new)) => {
                        pool.insert(id.clone(), new.clone());
                    }
                    (None, _) => return Err(PatchError::Missing(id.clone())),
                }
            }
            let order = order.as_ref().unwrap_or(&ids);
            for id in order {
                let item = pool
                    .remove(id)
                    .ok_or_else(|| PatchError::Missing(id.clone()))?;
                items.push(item);
            }
            Ok(())
        }
        Patch::Places { change } => {
            let Value::Array(items) = value else {
                return Err(PatchError::Kind);
            };
            for (place, patch) in change {
                let item = items
                    .get_mut(*place)
                    .ok_or_else(|| PatchError::Missing(place.to_string()))?;
                apply(item, patch)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// `diff` then `apply` gives `to` back, and nothing when they match.
    fn round_trip(from: Value, to: Value) -> Patch {
        let patch = diff(&from, &to).unwrap_or_else(Patch::none);
        let mut value = from;
        apply(&mut value, &patch).unwrap();
        assert_eq!(value, to);
        patch
    }

    #[test]
    fn an_object_changes_by_key_and_keeps_what_did_not_change_out_of_the_patch() {
        let patch = round_trip(
            json!({"a": 1, "b": {"c": 2, "d": 3}, "gone": true}),
            json!({"a": 1, "b": {"c": 5, "d": 3}, "new": [1]}),
        );
        let text = serde_json::to_string(&patch).unwrap();
        assert!(!text.contains("\"d\""), "{text}");
        assert!(text.contains("gone"), "{text}");
        assert_eq!(diff(&json!({"a": 1}), &json!({"a": 1})), None);
    }

    #[test]
    fn a_list_with_ids_changes_by_id_and_keeps_its_new_order() {
        let from = json!([{"id": "a", "x": 1}, {"id": "b", "x": 2}, {"id": "c", "x": 3}]);
        // One changed: only its id and the change are kept.
        let patch = round_trip(
            from.clone(),
            json!([{"id": "a", "x": 1}, {"id": "b", "x": 9}, {"id": "c", "x": 3}]),
        );
        assert_eq!(
            patch,
            Patch::Ids {
                change: vec![(
                    "b".to_owned(),
                    Patch::Object {
                        change: vec![("x".to_owned(), Patch::Set(json!(9)))],
                        remove: Vec::new(),
                    }
                )],
                order: None,
            }
        );
        // One put in the middle, one taken out, two swapped.
        round_trip(
            from.clone(),
            json!([{"id": "c", "x": 3}, {"id": "n", "x": 0}, {"id": "a", "x": 1}]),
        );
        round_trip(from, json!([]));
        round_trip(json!([]), json!([{"id": "a"}]));
    }

    #[test]
    fn other_lists_change_by_place_or_whole_and_other_values_whole() {
        round_trip(json!([1, 2, 3]), json!([1, 5, 3]));
        assert_eq!(
            diff(&json!([1, 2, 3]), &json!([1, 2])),
            Some(Patch::Set(json!([1, 2])))
        );
        // Ids twice: by place.
        round_trip(
            json!([{"id": "a"}, {"id": "a"}]),
            json!([{"id": "a"}, {"id": "b"}]),
        );
        round_trip(json!({"a": [1]}), json!({"a": "now a word"}));
        round_trip(json!(1.5), json!(null));
    }

    #[test]
    fn a_patch_that_does_not_fit_says_why() {
        let patch = diff(&json!({"a": {"b": 1}}), &json!({"a": {"b": 2}})).unwrap();
        assert_eq!(
            apply(&mut json!({}), &patch),
            Err(PatchError::Missing("a".to_owned()))
        );
        assert_eq!(apply(&mut json!([1]), &patch), Err(PatchError::Kind));
        let by_id = diff(&json!([{"id": "a", "x": 1}]), &json!([{"id": "a", "x": 2}])).unwrap();
        assert_eq!(
            apply(&mut json!([{"x": 1}]), &by_id),
            Err(PatchError::NoIds)
        );
        assert_eq!(
            apply(&mut json!([{"id": "z", "x": 1}]), &by_id),
            Err(PatchError::Missing("a".to_owned()))
        );
        let by_place = diff(&json!([1, 2]), &json!([1, 3])).unwrap();
        assert_eq!(
            apply(&mut json!([]), &by_place),
            Err(PatchError::Missing("1".to_owned()))
        );
    }

    #[test]
    fn a_patch_is_written_and_read_back_as_json() {
        let patch = diff(
            &json!({"tracks": [{"id": "a", "s": [1, 2]}], "n": 1}),
            &json!({"tracks": [{"id": "b"}, {"id": "a", "s": [1, 3]}]}),
        )
        .unwrap();
        let text = serde_json::to_string(&patch).unwrap();
        assert_eq!(serde_json::from_str::<Patch>(&text).unwrap(), patch);
    }
}
