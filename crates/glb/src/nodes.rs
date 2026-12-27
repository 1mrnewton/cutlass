//! The node tree, put in an order where every node follows its parent.

use serde_json::Value;

use crate::document::Document;
use crate::limits::{Cap, Limits};
use crate::math::IDENTITY;
use crate::{GlbError, Local, json};

/// One node as the file describes it, its numbers for the mesh and the
/// skin still the file's.
pub(crate) struct Raw<'a> {
    pub(crate) parent: Option<usize>,
    pub(crate) local: Local,
    pub(crate) mesh: Option<usize>,
    pub(crate) skin: Option<usize>,
    pub(crate) weights: Option<&'a Value>,
    /// In the scene that is shown.
    pub(crate) shown: bool,
}

pub(crate) struct Tree<'a> {
    pub(crate) nodes: Vec<Raw<'a>>,
    /// Where each node of the file went.
    pub(crate) places: Vec<usize>,
}

pub(crate) fn read<'a>(document: &'a Document<'_>, limits: &Limits) -> Result<Tree<'a>, GlbError> {
    let items = json::list(&document.root, "nodes")?;
    Cap::Nodes.hold(items.len(), limits.nodes)?;
    let mut parents: Vec<Option<usize>> = vec![None; items.len()];
    let mut children = Vec::with_capacity(items.len());
    for (at, item) in items.iter().enumerate() {
        let below = json::wholes(item, "children")?;
        for child in &below {
            let parent = parents.get_mut(*child).ok_or(GlbError::Field("children"))?;
            if parent.replace(at).is_some() {
                return Err(GlbError::Damaged("a node has two parents"));
            }
        }
        children.push(below);
    }
    let roots = scene_roots(document)?;
    let mut shown = vec![roots.is_none(); items.len()];
    for root in roots.iter().flatten() {
        *shown.get_mut(*root).ok_or(GlbError::Field("nodes"))? = true;
    }

    // Down from every node with no parent, children in the file's order.
    let mut places = vec![usize::MAX; items.len()];
    let mut nodes: Vec<Raw<'a>> = Vec::with_capacity(items.len());
    let mut waiting: Vec<(usize, usize)> = (0..items.len())
        .rev()
        .filter(|at| parents[*at].is_none())
        .map(|at| (at, 1))
        .collect();
    while let Some((at, depth)) = waiting.pop() {
        Cap::Depth.hold(depth, limits.depth)?;
        places[at] = nodes.len();
        let item = &items[at];
        let parent = parents[at].map(|parent| places[parent]);
        let above = parent.is_some_and(|parent| nodes[parent].shown);
        nodes.push(Raw {
            parent,
            local: local(item)?,
            mesh: json::whole(item, "mesh")?,
            skin: json::whole(item, "skin")?,
            weights: item.get("weights"),
            shown: above || shown[at],
        });
        waiting.extend(children[at].iter().rev().map(|child| (*child, depth + 1)));
    }
    // Every node has one parent at most, so one that was not reached is on
    // a ring or hangs from one.
    if nodes.len() < items.len() {
        return Err(GlbError::Damaged("its nodes go round in a circle"));
    }
    Ok(Tree { nodes, places })
}

/// The top nodes of the scene to show, or `None` for the whole file when it
/// has no scenes.
fn scene_roots(document: &Document<'_>) -> Result<Option<Vec<usize>>, GlbError> {
    let named = json::whole(&document.root, "scene")?;
    if named.is_none() && json::list(&document.root, "scenes")?.is_empty() {
        return Ok(None);
    }
    let scene = document.item("scenes", named.unwrap_or(0))?;
    json::wholes(scene, "nodes").map(Some)
}

fn local(node: &Value) -> Result<Local, GlbError> {
    if let Some(matrix) = json::numbers::<16>(node, "matrix")? {
        let last = [matrix[3], matrix[7], matrix[11], matrix[15]];
        if last != [0.0, 0.0, 0.0, 1.0] {
            return Err(GlbError::Field("matrix"));
        }
        // The one matrix many exporters write everywhere can move.
        if matrix != IDENTITY {
            return Ok(Local::Matrix(matrix));
        }
    }
    Ok(Local::Parts {
        translation: json::numbers(node, "translation")?.unwrap_or([0.0; 3]),
        rotation: json::numbers(node, "rotation")?.unwrap_or([0.0, 0.0, 0.0, 1.0]),
        scale: json::numbers(node, "scale")?.unwrap_or([1.0; 3]),
    })
}
