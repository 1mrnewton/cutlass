//! How far a mesh reaches, worked out once when it is read, so that the box
//! around any pose follows without a look at the vertices.

use crate::math::{Mat4, transform};
use crate::{Bounds, Mesh};

impl Bounds {
    pub(crate) const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    pub(crate) fn add(&mut self, point: [f32; 3]) {
        for (side, part) in point.into_iter().enumerate() {
            self.min[side] = self.min[side].min(part);
            self.max[side] = self.max[side].max(part);
        }
    }

    /// Whether it holds something and its size is a number.
    pub(crate) fn is_real(&self) -> bool {
        (0..3).all(|side| {
            let size = self.max[side] - self.min[side];
            size >= 0.0 && size.is_finite()
        })
    }
}

/// Boxes around the vertices of one mesh, in its own space.
#[derive(Clone, Debug)]
pub(crate) struct Reach {
    all: Bounds,
    /// Only the parts no joint moves.
    stiff: Bounds,
    /// Around what each joint pulls at, for the joints that do.
    joints: Vec<(u16, Bounds)>,
    /// Around what each morph target adds.
    morphs: Vec<Bounds>,
    /// Around the mesh with each morph target fully on.
    morphed: Vec<Bounds>,
}

/// One for each mesh.
pub(crate) fn measure(meshes: &[Mesh]) -> Vec<Reach> {
    // Where each joint's box is in the mesh's list. Kept from mesh to mesh,
    // since a file may have many meshes and large joint numbers.
    let mut places: Vec<Option<usize>> = Vec::new();
    meshes
        .iter()
        .map(|mesh| {
            let reach = Reach::of(mesh, &mut places);
            for (joint, _) in &reach.joints {
                places[usize::from(*joint)] = None;
            }
            reach
        })
        .collect()
}

impl Reach {
    fn of(mesh: &Mesh, places: &mut Vec<Option<usize>>) -> Self {
        let targets = mesh
            .primitives
            .first()
            .map_or(0, |primitive| primitive.morphs.len());
        let mut out = Self {
            all: Bounds::EMPTY,
            stiff: Bounds::EMPTY,
            joints: Vec::new(),
            morphs: vec![Bounds::EMPTY; targets],
            morphed: vec![Bounds::EMPTY; targets],
        };
        for primitive in &mesh.primitives {
            for position in &primitive.positions {
                out.all.add(*position);
            }
            let boxes = out.morphs.iter_mut().zip(&mut out.morphed);
            for ((adds, ends), morph) in boxes.zip(&primitive.morphs) {
                for (at, position) in primitive.positions.iter().enumerate() {
                    let delta = morph.positions.as_ref().map_or([0.0; 3], |list| list[at]);
                    adds.add(delta);
                    ends.add([0, 1, 2].map(|side| position[side] + delta[side]));
                }
            }
            let Some(influences) = &primitive.influences else {
                for position in &primitive.positions {
                    out.stiff.add(*position);
                }
                continue;
            };
            let pulls = influences.joints.iter().zip(&influences.weights);
            for (position, (joints, weights)) in primitive.positions.iter().zip(pulls) {
                for (joint, _) in joints.iter().zip(weights).filter(|(_, by)| **by > 0.0) {
                    let at = usize::from(*joint);
                    if places.len() <= at {
                        places.resize(at + 1, None);
                    }
                    let place = *places[at].get_or_insert_with(|| {
                        out.joints.push((*joint, Bounds::EMPTY));
                        out.joints.len() - 1
                    });
                    out.joints[place].1.add(*position);
                }
            }
        }
        out
    }

    /// Calls `corner` with points, in the model's space, whose box holds
    /// every vertex: a vertex lies between the places its joints would each
    /// move it to.
    pub(crate) fn corners(
        &self,
        weights: &[f32],
        global: &Mat4,
        joints: &[Mat4],
        mut corner: impl FnMut([f32; 3]),
    ) {
        // The most the morph targets add, each way.
        let (mut low, mut high) = ([0.0; 3], [0.0; 3]);
        for (morph, weight) in self.morphs.iter().zip(weights) {
            if *weight == 0.0 {
                continue;
            }
            for side in 0..3 {
                let (one, other) = (morph.min[side] * weight, morph.max[side] * weight);
                low[side] += one.min(other);
                high[side] += one.max(other);
            }
        }
        let grown = |bounds: &Bounds| Bounds {
            min: [0, 1, 2].map(|side| bounds.min[side] + low[side]),
            max: [0, 1, 2].map(|side| bounds.max[side] + high[side]),
        };
        let mut around = |bounds: Bounds, matrix: &Mat4| {
            if bounds.min[0] > bounds.max[0] {
                return;
            }
            for at in 0..8 {
                let point = [0, 1, 2].map(|side| {
                    if at >> side & 1 == 0 {
                        bounds.min[side]
                    } else {
                        bounds.max[side]
                    }
                });
                corner(transform(matrix, point));
            }
        };
        if joints.is_empty() {
            around(self.morphed(weights, grown(&self.all)), global);
            return;
        }
        around(grown(&self.stiff), global);
        for (joint, bounds) in &self.joints {
            around(grown(bounds), &joints[usize::from(*joint)]);
        }
    }

    /// `grown`, the box when each part of the mesh may be moved the most any
    /// is, cut to a second box that holds it too: what the morph targets
    /// make is a mix of the mesh and of the mesh with each one fully on.
    /// That one fits closely when one target is on at a time.
    fn morphed(&self, weights: &[f32], grown: Bounds) -> Bounds {
        if weights.iter().all(|weight| *weight == 0.0) {
            return grown;
        }
        let rest = 1.0 - weights.iter().sum::<f32>();
        let (mut min, mut max) = ([0.0; 3], [0.0; 3]);
        let ends = self.morphed.iter().zip(weights.iter().copied());
        for (bounds, share) in ends.chain([(&self.all, rest)]) {
            for side in 0..3 {
                let (one, other) = (bounds.min[side] * share, bounds.max[side] * share);
                min[side] += one.min(other);
                max[side] += one.max(other);
            }
        }
        let low = [0, 1, 2].map(|side| grown.min[side].max(min[side]));
        let high = [0, 1, 2].map(|side| grown.max[side].min(max[side]));
        // Rounding may put the sides of a flat one past each other.
        Bounds {
            min: [0, 1, 2].map(|side| low[side].min(high[side])),
            max: [0, 1, 2].map(|side| low[side].max(high[side])),
        }
    }
}
