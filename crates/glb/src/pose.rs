//! Where everything stands at a moment of an animation, or before any plays.

use std::ops::Range;

use crate::math::{Mat4, multiply, transform};
use crate::model::Parts;
use crate::{Animation, Bounds, GlbError, Local, Model, Node, Primitive, Skin, Target};

/// Which animation moves a model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Play {
    /// The file's first one. A model with none stands still.
    #[default]
    First,
    /// The one with this number; the first when there is no such one.
    Number(usize),
    /// None: the model as the file describes it.
    Still,
}

/// A model at a moment. Every number in it is finite.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    /// From each node's space to the model's, in columns; one for each of
    /// [`Model::nodes`].
    pub nodes: Vec<[f32; 16]>,
    /// One for each of [`Model::draws`].
    pub draws: Vec<PosedDraw>,
    /// How much of each morph target shows, of all draws end to end.
    pub weights: Vec<f32>,
    /// From the mesh's space to the model's through each joint, in columns,
    /// of all skins end to end. Draws with one skin share its joints.
    pub joints: Vec<[f32; 16]>,
    /// A box that holds all of the model. It is [`Model::bounds`] when
    /// nothing plays. Else it is worked out from the boxes around the
    /// parts, not from each vertex, and may be larger than it needs to be.
    /// It has no size when an animation shrinks the model to nothing.
    pub bounds: Bounds,
}

/// What one mesh in a [`Pose`] uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PosedDraw {
    /// Its part of [`Pose::weights`].
    pub weights: Range<usize>,
    /// Its part of [`Pose::joints`]; empty with no skin. A primitive with
    /// [`crate::Influences`] is then placed by these and not by its node.
    pub joints: Range<usize>,
}

impl Animation {
    /// The moment to show at `seconds` after the start: gone round when
    /// `looped`, else held at either end.
    fn moment(&self, seconds: f64, looped: bool) -> f64 {
        let length = f64::from(self.seconds);
        if length <= 0.0 || !seconds.is_finite() {
            0.0
        } else if looped {
            seconds.rem_euclid(length)
        } else {
            seconds.clamp(0.0, length)
        }
    }
}

impl Model {
    /// The animation `play` names, if the model has any.
    #[must_use]
    pub fn animation(&self, play: Play) -> Option<&Animation> {
        match play {
            Play::Still => None,
            Play::First => self.animations.first(),
            Play::Number(at) => self.animations.get(at).or(self.animations.first()),
        }
    }

    /// The model `seconds` after the animation's start. Past its end, and
    /// before its start, the animation goes round when `looped`; else it
    /// holds its last or first moment. A looped animation is at its start
    /// again when it reaches its end.
    ///
    /// The work is in the nodes, joints and keys, not in the vertices, so it
    /// may be done for every frame. A moment that throws parts too far away
    /// to be counted shows the model still.
    #[must_use]
    pub fn pose(&self, seconds: f64, play: Play, looped: bool) -> Pose {
        self.animation(play)
            .filter(|animation| !animation.channels.is_empty())
            .and_then(|animation| self.moved(animation, animation.moment(seconds, looped)))
            .unwrap_or_else(|| self.still())
    }

    fn still(&self) -> Pose {
        let stand = Stand::of(
            &self.nodes,
            self.nodes.iter().map(|node| node.local),
            &self.skins,
        );
        let (draws, weights) = self.draws();
        stand.pose(draws, weights, self.bounds)
    }

    /// What each draw uses, and the weights the file gives them.
    fn draws(&self) -> (Vec<PosedDraw>, Vec<f32>) {
        let starts = starts(&self.skins);
        let mut weights = Vec::new();
        let draws = self
            .draws
            .iter()
            .map(|node| {
                let node = &self.nodes[*node];
                let first = weights.len();
                weights.extend_from_slice(&node.weights);
                PosedDraw {
                    weights: first..weights.len(),
                    joints: node.skin.map_or(0..0, |skin| {
                        starts[skin]..starts[skin] + self.skins[skin].joints.len()
                    }),
                }
            })
            .collect();
        (draws, weights)
    }

    /// `None` when a number in it is not finite.
    fn moved(&self, animation: &Animation, seconds: f64) -> Option<Pose> {
        let mut locals: Vec<Local> = self.nodes.iter().map(|node| node.local).collect();
        let (draws, mut weights) = self.draws();
        for channel in &animation.channels {
            let turn = channel.target == Target::Rotation;
            let values = animation.tracks[channel.track].sample(seconds, turn);
            if channel.target == Target::Weights {
                // Draws are in the order of the nodes.
                if let Ok(draw) = self.draws.binary_search(&channel.node) {
                    let slots = &mut weights[draws[draw].weights.clone()];
                    slots
                        .iter_mut()
                        .zip(values)
                        .for_each(|(slot, value)| *slot = value);
                }
                continue;
            }
            let Local::Parts {
                translation,
                rotation,
                scale,
            } = &mut locals[channel.node]
            else {
                continue;
            };
            let slots = match channel.target {
                Target::Translation => translation.as_mut_slice(),
                Target::Rotation => rotation,
                Target::Scale | Target::Weights => scale,
            };
            slots
                .iter_mut()
                .zip(values)
                .for_each(|(slot, value)| *slot = value);
        }
        let stand = Stand::of(&self.nodes, locals.into_iter(), &self.skins);
        let mut bounds = Bounds::EMPTY;
        let mut finite = stand.is_finite() && weights.iter().all(|weight| weight.is_finite());
        for (node, draw) in self.draws.iter().zip(&draws) {
            let Some(mesh) = self.nodes[*node].mesh else {
                continue;
            };
            self.reach[mesh].corners(
                &weights[draw.weights.clone()],
                &stand.nodes[*node],
                &stand.joints[draw.joints.clone()],
                |corner| {
                    finite &= corner.iter().all(|part| part.is_finite());
                    bounds.add(corner);
                },
            );
        }
        (finite && bounds.is_real()).then(|| stand.pose(draws, weights, bounds))
    }
}

/// Where each skin's joints start in a list of all of them.
fn starts(skins: &[Skin]) -> Vec<usize> {
    let mut next = 0;
    skins
        .iter()
        .map(|skin| {
            let start = next;
            next += skin.joints.len();
            start
        })
        .collect()
}

/// The matrices of a pose.
struct Stand {
    nodes: Vec<Mat4>,
    joints: Vec<Mat4>,
}

impl Stand {
    /// `locals` has one for each node. Parents come first in `nodes`.
    fn of(nodes: &[Node], locals: impl Iterator<Item = Local>, skins: &[Skin]) -> Self {
        let mut globals: Vec<Mat4> = Vec::with_capacity(nodes.len());
        for (node, local) in nodes.iter().zip(locals) {
            let local = local.matrix();
            globals.push(match node.parent {
                Some(parent) => multiply(&globals[parent], &local),
                None => local,
            });
        }
        let joints = skins
            .iter()
            .flat_map(|skin| skin.joints.iter().zip(&skin.inverse_binds))
            .map(|(joint, bind)| multiply(&globals[*joint], bind))
            .collect();
        Self {
            nodes: globals,
            joints,
        }
    }

    fn is_finite(&self) -> bool {
        let mut parts = self.nodes.iter().chain(&self.joints).flatten();
        parts.all(|part| part.is_finite())
    }

    fn pose(self, draws: Vec<PosedDraw>, weights: Vec<f32>, bounds: Bounds) -> Pose {
        Pose {
            nodes: self.nodes,
            draws,
            weights,
            joints: self.joints,
            bounds,
        }
    }
}

/// The box around the model as the file describes it, from every vertex.
pub(crate) fn rest_bounds(parts: &Parts) -> Result<Bounds, GlbError> {
    let locals = parts.nodes.iter().map(|node| node.local);
    let stand = Stand::of(&parts.nodes, locals, &parts.skins);
    let starts = starts(&parts.skins);
    let mut bounds = Bounds::EMPTY;
    let mut finite = stand.is_finite();
    for at in &parts.draws {
        let node = &parts.nodes[*at];
        let Some(mesh) = node.mesh else { continue };
        let joints = node.skin.map(|skin| &stand.joints[starts[skin]..]);
        for primitive in &parts.meshes[mesh].primitives {
            each_point(
                primitive,
                &node.weights,
                &stand.nodes[*at],
                joints,
                |point| {
                    finite &= point.iter().all(|part| part.is_finite());
                    bounds.add(point);
                },
            );
        }
    }
    if !finite || !bounds.is_real() {
        return Err(GlbError::Damaged("its parts are too far away to place"));
    }
    if bounds.min == bounds.max {
        return Err(GlbError::Nothing);
    }
    Ok(bounds)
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
