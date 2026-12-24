//! A change from one value written as JSON to another: what a saved undo
//! step holds in place of a whole draft.
//!
//! A patch is a flat list of changes, each at a path from the top. Objects
//! change by key. A list whose elements are all objects with a string
//! `id`, none twice, changes by id, and takes the ids' new order when they
//! are not the same ids in the same order; any other list changes element
//! by element when its length stays, and is taken whole when not. A value
//! of any other kind is taken whole. A step that changes one clip of a
//! large draft is then a few hundred bytes, and however deep the draft
//! nests, a patch is only a few levels deeper than the values it sets.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One step of a path: a key of an object, the element of a list with this
/// `id`, or the element at this place.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Part {
    Key(String),
    Place(usize),
    Id { id: String },
}

/// One change, at the end of its path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    /// Take this value. A key the object lacks is added, and an id the
    /// list lacks goes on its end.
    Set { at: Vec<Part>, to: Value },
    /// Take this key out of its object.
    Remove { at: Vec<Part> },
    /// Put the list's elements in the order of these ids, leaving out the
    /// ones it does not name.
    Order { at: Vec<Part>, ids: Vec<String> },
}

/// How to turn one value into another: its changes, in order.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Patch(pub Vec<Op>);

/// Why a patch did not fit the value it was put on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PatchError {
    /// A path goes through, or a change meets, a value of another kind.
    Kind,
    /// A key, id or place a path names is not there.
    Missing(String),
}

impl std::fmt::Display for PatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kind => write!(f, "the change is for a value of another kind"),
            Self::Missing(name) => write!(f, "the change names {name}, which is not there"),
        }
    }
}

impl std::error::Error for PatchError {}

/// The patch that turns `from` into `to`; `None` when they are equal.
#[must_use]
pub fn diff(from: &Value, to: &Value) -> Option<Patch> {
    let mut ops = Vec::new();
    changes(from, to, &mut Vec::new(), &mut ops);
    (!ops.is_empty()).then_some(Patch(ops))
}

/// Add to `ops` what turns `from` into `to`, both at the path `at`.
pub(crate) fn changes(from: &Value, to: &Value, at: &mut Vec<Part>, ops: &mut Vec<Op>) {
    if from == to {
        return;
    }
    match (from, to) {
        (Value::Object(from), Value::Object(to)) => {
            for (key, value) in to {
                at.push(Part::Key(key.clone()));
                match from.get(key) {
                    Some(old) => changes(old, value, at, ops),
                    None => ops.push(Op::Set {
                        at: at.clone(),
                        to: value.clone(),
                    }),
                }
                at.pop();
            }
            for key in from.keys().filter(|key| !to.contains_key(*key)) {
                at.push(Part::Key(key.clone()));
                ops.push(Op::Remove { at: at.clone() });
                at.pop();
            }
        }
        (Value::Array(from), Value::Array(to)) => match (ids(from), ids(to)) {
            (Some(from_ids), Some(to_ids)) => {
                for (id, value) in to_ids.iter().zip(to) {
                    at.push(Part::Id {
                        id: (*id).to_owned(),
                    });
                    match from_ids.iter().position(|old| old == id) {
                        Some(place) => changes(&from[place], value, at, ops),
                        None => ops.push(Op::Set {
                            at: at.clone(),
                            to: value.clone(),
                        }),
                    }
                    at.pop();
                }
                if from_ids != to_ids {
                    ops.push(Op::Order {
                        at: at.clone(),
                        ids: to_ids.iter().map(|id| (*id).to_owned()).collect(),
                    });
                }
            }
            _ if from.len() == to.len() => {
                for (place, (old, new)) in from.iter().zip(to).enumerate() {
                    at.push(Part::Place(place));
                    changes(old, new, at, ops);
                    at.pop();
                }
            }
            _ => ops.push(Op::Set {
                at: at.clone(),
                to: Value::Array(to.clone()),
            }),
        },
        _ => ops.push(Op::Set {
            at: at.clone(),
            to: to.clone(),
        }),
    }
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
    for op in &patch.0 {
        let at = match op {
            Op::Set { at, .. } | Op::Remove { at } | Op::Order { at, .. } => at,
        };
        match (op, at.split_last()) {
            (Op::Set { to, .. }, None) => to.clone_into(value),
            (Op::Set { to, .. }, Some((last, path))) => set(walk(value, path)?, last, to)?,
            (Op::Remove { .. }, Some((Part::Key(key), path))) => {
                let Value::Object(object) = walk(value, path)? else {
                    return Err(PatchError::Kind);
                };
                object.remove(key);
            }
            (Op::Remove { .. }, _) => return Err(PatchError::Kind),
            (Op::Order { ids, .. }, _) => order(walk(value, at)?, ids)?,
        }
    }
    Ok(())
}

/// The element of `items` whose `id` is `id`.
fn by_id<'a>(items: &'a mut [Value], id: &str) -> Option<&'a mut Value> {
    items
        .iter_mut()
        .find(|item| item.get("id").and_then(Value::as_str) == Some(id))
}

/// The value at `path` under `value`.
fn walk<'a>(mut value: &'a mut Value, path: &[Part]) -> Result<&'a mut Value, PatchError> {
    for part in path {
        value = match (value, part) {
            (Value::Object(object), Part::Key(key)) => object
                .get_mut(key)
                .ok_or_else(|| PatchError::Missing(key.clone()))?,
            (Value::Array(items), Part::Place(place)) => items
                .get_mut(*place)
                .ok_or_else(|| PatchError::Missing(place.to_string()))?,
            (Value::Array(items), Part::Id { id }) => {
                by_id(items, id).ok_or_else(|| PatchError::Missing(id.clone()))?
            }
            _ => return Err(PatchError::Kind),
        };
    }
    Ok(value)
}

/// Set `part` of `parent` to `to`, adding a key or id that is not there.
fn set(parent: &mut Value, part: &Part, to: &Value) -> Result<(), PatchError> {
    match (parent, part) {
        (Value::Object(object), Part::Key(key)) => {
            object.insert(key.clone(), to.clone());
        }
        (Value::Array(items), Part::Place(place)) => {
            to.clone_into(
                items
                    .get_mut(*place)
                    .ok_or_else(|| PatchError::Missing(place.to_string()))?,
            );
        }
        (Value::Array(items), Part::Id { id }) => match by_id(items, id) {
            Some(item) => to.clone_into(item),
            None => items.push(to.clone()),
        },
        _ => return Err(PatchError::Kind),
    }
    Ok(())
}

/// Put the elements of the list `value` in the order of `ids`, leaving out
/// the ones not named.
fn order(value: &mut Value, ids: &[String]) -> Result<(), PatchError> {
    let Value::Array(items) = value else {
        return Err(PatchError::Kind);
    };
    let mut pool = std::mem::take(items);
    for id in ids {
        let place = pool
            .iter()
            .position(|item| item.get("id").and_then(Value::as_str) == Some(id))
            .ok_or_else(|| PatchError::Missing(id.clone()))?;
        items.push(pool.swap_remove(place));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// `diff` then `apply` gives `to` back, and nothing when they match.
    fn round_trip(from: Value, to: Value) -> Patch {
        let patch = diff(&from, &to).unwrap_or_default();
        let mut value = from;
        apply(&mut value, &patch).unwrap();
        assert_eq!(value, to);
        patch
    }

    fn key(name: &str) -> Part {
        Part::Key(name.to_owned())
    }

    #[test]
    fn an_object_changes_by_key_and_keeps_what_did_not_change_out_of_the_patch() {
        let patch = round_trip(
            json!({"a": 1, "b": {"c": 2, "d": 3}, "gone": true}),
            json!({"a": 1, "b": {"c": 5, "d": 3}, "new": [1]}),
        );
        assert_eq!(
            patch.0,
            [
                Op::Set {
                    at: vec![key("b"), key("c")],
                    to: json!(5)
                },
                Op::Set {
                    at: vec![key("new")],
                    to: json!([1])
                },
                Op::Remove {
                    at: vec![key("gone")]
                },
            ]
        );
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
            patch.0,
            [Op::Set {
                at: vec![Part::Id { id: "b".to_owned() }, key("x")],
                to: json!(9)
            }]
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
        let patch = round_trip(json!([1, 2, 3]), json!([1, 5, 3]));
        assert_eq!(
            patch.0,
            [Op::Set {
                at: vec![Part::Place(1)],
                to: json!(5)
            }]
        );
        let whole = round_trip(json!([1, 2, 3]), json!([1, 2]));
        assert_eq!(
            whole.0,
            [Op::Set {
                at: Vec::new(),
                to: json!([1, 2])
            }]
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
            apply(&mut json!([{"id": "z", "x": 1}]), &by_id),
            Err(PatchError::Missing("a".to_owned()))
        );
        let ordered = diff(&json!([{"id": "a"}, {"id": "b"}]), &json!([{"id": "b"}])).unwrap();
        assert_eq!(
            apply(&mut json!([{"id": "a"}]), &ordered),
            Err(PatchError::Missing("b".to_owned()))
        );
        let by_place = diff(&json!([1, 2]), &json!([1, 3])).unwrap();
        assert_eq!(
            apply(&mut json!([]), &by_place),
            Err(PatchError::Missing("1".to_owned()))
        );
    }

    #[test]
    fn a_patch_is_written_and_read_back_as_json_and_stays_shallow() {
        let patch = diff(
            &json!({"tracks": [{"id": "a", "s": [1, 2]}], "n": 1}),
            &json!({"tracks": [{"id": "b"}, {"id": "a", "s": [1, 3]}]}),
        )
        .unwrap();
        let text = serde_json::to_string(&patch).unwrap();
        assert_eq!(serde_json::from_str::<Patch>(&text).unwrap(), patch);
        // A change two hundred levels down is a path, not two hundred
        // levels of patch: serde_json reads no deeper than 128.
        let deep = |leaf: i64| (0..200).fold(json!(leaf), |inside, _| json!({ "in": inside }));
        let patch = diff(&deep(1), &deep(2)).unwrap();
        let text = serde_json::to_string(&patch).unwrap();
        assert_eq!(serde_json::from_str::<Patch>(&text).unwrap(), patch);
    }
}
