//! Tangents for a mesh that has a normal map but no tangents, after the
//! method normal maps are baked for (Morten Mikkelsen's, 2008), so a baked
//! map reads as it was meant to. Written from the method, not from its
//! code:
//!
//! - Vertices alike in place, normal and texture coordinates count as one,
//!   however the file numbers them.
//! - Around such a vertex, faces that share an edge and are mapped the same
//!   way round form a group; a mirrored seam parts two groups.
//! - A group's tangent is the average of its faces' directions of rising u,
//!   laid flat on the vertex's normal, each weighted by its corner's angle.

use std::collections::HashMap;

use crate::math::{cross, dot, narrow, square_to, sub, unit, wide};

pub(crate) struct Tangents {
    /// For the vertices there were, then for the copies.
    pub(crate) tangents: Vec<[f32; 4]>,
    /// The vertex each added one is a copy of.
    pub(crate) copies: Vec<u32>,
}

const NONE: u32 = u32::MAX;

struct Face {
    /// The welded vertices.
    corners: [u32; 3],
    /// The direction of rising u; zero when the mapping gives none.
    along: [f64; 3],
    /// Whether the mapping keeps the way round.
    keeps: bool,
    /// The mapping has no area, so either way round will do.
    any: bool,
    /// No area at all: takes no part.
    dead: bool,
    /// The face over the edge from each corner to the next.
    beside: [u32; 3],
    groups: [u32; 3],
}

struct Group {
    vertex: u32,
    keeps: bool,
    sum: [f64; 3],
}

/// Works out a tangent for each vertex. A vertex that needs two is copied,
/// and `corners` then names the copy.
pub(crate) fn tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    corners: &mut [u32],
) -> Tangents {
    let welded = weld(positions, normals, uvs);
    let mut faces: Vec<Face> = corners
        .as_chunks::<3>()
        .0
        .iter()
        .map(|triangle| {
            face(
                triangle.map(|corner| corner as usize),
                &welded,
                positions,
                uvs,
            )
        })
        .collect();
    find_neighbours(&mut faces);
    let mut groups = find_groups(&mut faces);
    for face in &faces {
        add_face(face, &mut groups, positions, normals);
    }
    let made: Vec<[f32; 4]> = groups
        .iter()
        .map(|group| {
            let normal = wide(normals[group.vertex as usize]);
            let [x, y, z] = narrow(unit(group.sum).unwrap_or_else(|| square_to(normal)));
            // Texture rows run down while the map's green points up, so a
            // mapping that keeps the way round has its bitangent turned.
            [x, y, z, if group.keeps { -1.0 } else { 1.0 }]
        })
        .collect();
    give(&faces, &made, normals, corners)
}

/// For each vertex, the first one alike in everything.
fn weld(positions: &[[f32; 3]], normals: &[[f32; 3]], uvs: &[[f32; 2]]) -> Vec<u32> {
    let mut seen = HashMap::with_capacity(positions.len());
    let mut out = Vec::with_capacity(positions.len());
    // Adding zero makes -0 and 0 the same bits.
    let bits = |value: f32| (value + 0.0).to_bits();
    for (vertex, ((position, normal), uv)) in (0_u32..).zip(positions.iter().zip(normals).zip(uvs))
    {
        let key = (position.map(bits), normal.map(bits), uv.map(bits));
        out.push(*seen.entry(key).or_insert(vertex));
    }
    out
}

fn face(corners: [usize; 3], welded: &[u32], positions: &[[f32; 3]], uvs: &[[f32; 2]]) -> Face {
    let [a, b, c] = corners.map(|corner| wide(positions[corner]));
    let [s, t, u] = corners.map(|corner| uvs[corner].map(f64::from));
    let (across, down) = (sub(b, a), sub(c, a));
    let (first, second) = ([t[0] - s[0], t[1] - s[1]], [u[0] - s[0], u[1] - s[1]]);
    let area = first[0] * second[1] - first[1] * second[0];
    let keeps = area > 0.0;
    let turn = if keeps { 1.0 } else { -1.0 };
    let along = unit([0, 1, 2].map(|at| turn * (second[1] * across[at] - first[1] * down[at])));
    let up = unit([0, 1, 2].map(|at| first[0] * down[at] - second[0] * across[at]));
    Face {
        corners: corners.map(|corner| welded[corner]),
        along: along.unwrap_or([0.0; 3]),
        keeps,
        any: area == 0.0 || along.is_none() || up.is_none(),
        dead: a == b || b == c || c == a,
        beside: [NONE; 3],
        groups: [NONE; 3],
    }
}

/// Pairs the faces on the two sides of each edge.
fn find_neighbours(faces: &mut [Face]) {
    struct Edge {
        ends: [u32; 2],
        turned: bool,
        face: u32,
        corner: u8,
    }
    let mut edges = Vec::with_capacity(faces.len() * 3);
    for (number, face) in (0_u32..).zip(faces.iter()) {
        if face.dead {
            continue;
        }
        for corner in 0_u8..3 {
            let from = face.corners[usize::from(corner)];
            let to = face.corners[usize::from((corner + 1) % 3)];
            edges.push(Edge {
                ends: [from.min(to), from.max(to)],
                turned: from > to,
                face: number,
                corner,
            });
        }
    }
    edges.sort_unstable_by_key(|edge| (edge.ends, edge.turned, edge.face, edge.corner));
    // More than two faces may meet at an edge: the first one way pairs with
    // the first the other way, and so on.
    for same in edges.chunk_by(|left, right| left.ends == right.ends) {
        let (one, other) = same.split_at(same.partition_point(|edge| !edge.turned));
        for (left, right) in one.iter().zip(other) {
            faces[left.face as usize].beside[usize::from(left.corner)] = right.face;
            faces[right.face as usize].beside[usize::from(right.corner)] = left.face;
        }
    }
}

/// Spreads a group from every corner that has none, over the edges that
/// meet at its vertex.
fn find_groups(faces: &mut [Face]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    let mut waiting = Vec::new();
    for start in 0..faces.len() {
        for corner in 0..3 {
            let face = &faces[start];
            if face.dead || face.any || face.groups[corner] != NONE {
                continue;
            }
            let (vertex, keeps) = (face.corners[corner], face.keeps);
            let number = groups.len() as u32;
            groups.push(Group {
                vertex,
                keeps,
                sum: [0.0; 3],
            });
            waiting.push(start as u32);
            while let Some(next) = waiting.pop() {
                let Some(face) = faces.get_mut(next as usize) else {
                    continue;
                };
                let Some(at) = face.corners.iter().position(|corner| *corner == vertex) else {
                    continue;
                };
                if face.groups[at] != NONE {
                    continue;
                }
                // The first group to reach a face with no mapping of its
                // own settles which way round it counts as.
                if face.any && face.groups == [NONE; 3] {
                    face.keeps = keeps;
                }
                if face.keeps != keeps {
                    continue;
                }
                face.groups[at] = number;
                waiting.push(face.beside[at]);
                waiting.push(face.beside[(at + 2) % 3]);
            }
        }
    }
    groups
}

fn add_face(face: &Face, groups: &mut [Group], positions: &[[f32; 3]], normals: &[[f32; 3]]) {
    if face.any || face.dead {
        return;
    }
    for corner in 0..3 {
        let Some(group) = groups.get_mut(face.groups[corner] as usize) else {
            continue;
        };
        let normal = wide(normals[face.corners[corner] as usize]);
        let flat = |vector: [f64; 3]| {
            let height = dot(vector, normal);
            unit([0, 1, 2].map(|at| vector[at] - normal[at] * height))
        };
        let place = |corner: usize| wide(positions[face.corners[corner % 3] as usize]);
        let here = place(corner);
        let (Some(along), Some(next), Some(last)) = (
            flat(face.along),
            flat(sub(place(corner + 1), here)),
            flat(sub(place(corner + 2), here)),
        ) else {
            continue;
        };
        let angle = dot(cross(next, last), cross(next, last))
            .sqrt()
            .atan2(dot(next, last));
        group.sum = [0, 1, 2].map(|at| group.sum[at] + along[at] * angle);
    }
}

/// Hands each corner its group's tangent, copying a vertex when two groups
/// want it.
fn give(faces: &[Face], made: &[[f32; 4]], normals: &[[f32; 3]], corners: &mut [u32]) -> Tangents {
    let mut owners = vec![NONE; normals.len()];
    let mut out: Vec<[f32; 4]> = vec![[0.0; 4]; normals.len()];
    let mut copies = Vec::new();
    let mut copied: HashMap<(u32, u32), u32> = HashMap::new();
    let groups = faces.iter().flat_map(|face| face.groups);
    for (corner, group) in corners.iter_mut().zip(groups) {
        let Some(tangent) = made.get(group as usize) else {
            continue;
        };
        let vertex = *corner as usize;
        if owners[vertex] == NONE {
            owners[vertex] = group;
            out[vertex] = *tangent;
        } else if owners[vertex] != group && out[vertex] != *tangent {
            *corner = *copied.entry((*corner, group)).or_insert_with(|| {
                copies.push(vertex as u32);
                out.push(*tangent);
                (out.len() - 1) as u32
            });
        }
    }
    // What no group reached has no mapping to follow.
    for (tangent, normal) in out.iter_mut().zip(normals) {
        if tangent[3] == 0.0 {
            let [x, y, z] = narrow(square_to(wide(*normal)));
            *tangent = [x, y, z, 1.0];
        }
    }
    Tangents {
        tangents: out,
        copies,
    }
}
