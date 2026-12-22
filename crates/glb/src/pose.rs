//! Where everything stands before any animation plays, and the box around
//! it.

use crate::math::{Mat4, multiply, transform};
use crate::model::Parts;
use crate::{Bounds, GlbError, Node, Primitive, Skin};

/// From each node's space to the model's. Parents come first in `nodes`.
fn globals(nodes: &[Node]) -> Vec<Mat4> {
    let mut out: Vec<Mat4> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let local = node.local.matrix();
        out.push(match node.parent {
            Some(parent) => multiply(&out[parent], &local),
            None => local,
        });
    }
    out
}

pub(crate) fn rest_bounds(parts: &Parts) -> Result<Bounds, GlbError> {
    let globals = globals(&parts.nodes);
    let mut bounds = Bounds {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };
    let mut finite = true;
    for at in &parts.draws {
        let node = &parts.nodes[*at];
        let Some(mesh) = node.mesh else { continue };
        let joints = node
            .skin
            .map(|skin| joint_matrices(&parts.skins[skin], &globals));
        for primitive in &parts.meshes[mesh].primitives {
            each_point(
                primitive,
                &node.weights,
                &globals[*at],
                joints.as_deref(),
                |point| {
                    finite &= point.iter().all(|part| part.is_finite());
                    for (side, part) in point.into_iter().enumerate() {
                        bounds.min[side] = bounds.min[side].min(part);
                        bounds.max[side] = bounds.max[side].max(part);
                    }
                },
            );
        }
    }
    let sides = [0, 1, 2].map(|side| bounds.max[side] - bounds.min[side]);
    if !finite || !sides.iter().all(|side| side.is_finite()) {
        return Err(GlbError::Damaged("its parts are too far away to place"));
    }
    if sides.iter().all(|side| *side <= 0.0) {
        return Err(GlbError::Nothing);
    }
    Ok(bounds)
}

/// From the mesh's space to the model's, through each joint.
fn joint_matrices(skin: &Skin, globals: &[Mat4]) -> Vec<Mat4> {
    skin.joints
        .iter()
        .zip(&skin.inverse_binds)
        .map(|(joint, bind)| multiply(&globals[*joint], bind))
        .collect()
}

/// Every vertex in the model's space: morphed, then moved by its joints or
/// by its node.
fn each_point(
    primitive: &Primitive,
    weights: &[f32],
    global: &Mat4,
    joints: Option<&[Mat4]>,
    mut place: impl FnMut([f32; 3]),
) {
    let morphs: Vec<_> = primitive
        .morphs
        .iter()
        .zip(weights)
        .filter(|(_, weight)| **weight != 0.0)
        .filter_map(|(morph, weight)| Some((morph.positions.as_ref()?, *weight)))
        .collect();
    let skinned = joints.zip(primitive.influences.as_ref());
    for (vertex, position) in primitive.positions.iter().enumerate() {
        let mut point = *position;
        for (deltas, weight) in &morphs {
            for (part, delta) in point.iter_mut().zip(deltas[vertex]) {
                *part += delta * weight;
            }
        }
        place(match skinned {
            Some((matrices, influences)) => {
                let mut sum = [0.0; 3];
                let pulls = influences.joints[vertex]
                    .iter()
                    .zip(influences.weights[vertex]);
                for (joint, weight) in pulls.filter(|(_, weight)| *weight > 0.0) {
                    let moved = transform(&matrices[usize::from(*joint)], point);
                    for (part, by) in sum.iter_mut().zip(moved) {
                        *part += by * weight;
                    }
                }
                sum
            }
            None => transform(global, point),
        });
    }
}
