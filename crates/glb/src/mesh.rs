//! Meshes: triangles gathered from the file's accessors, only the vertices
//! they use, with normals and tangents worked out where the file has none.

use serde_json::Value;

use crate::accessor::{Accessor, Component};
use crate::document::{DRACO, Document};
use crate::limits::{Cap, Limits};
use crate::material::Materials;
use crate::math::{cross, narrow, square_to, sub, unit, wide};
use crate::{Compression, GlbError, Influences, Mesh, Morph, Primitive, json, tangent};

const TRIANGLE_LIST: usize = 4;
const TRIANGLE_STRIP: usize = 5;
const TRIANGLE_FAN: usize = 6;

/// What the meshes read so far have used of the limits.
pub(crate) struct Meshes<'a> {
    document: &'a Document<'a>,
    limits: &'a Limits,
    pub(crate) triangles: usize,
    pub(crate) draws: usize,
    vertices: usize,
    morph_vertices: usize,
}

/// A mesh, and what each showing of it costs.
pub(crate) struct Loaded {
    pub(crate) mesh: Mesh,
    /// What the file says to show when a node says nothing.
    pub(crate) weights: Vec<f32>,
    pub(crate) triangles: usize,
}

impl<'a> Meshes<'a> {
    pub(crate) fn new(document: &'a Document<'a>, limits: &'a Limits) -> Self {
        Self {
            document,
            limits,
            triangles: 0,
            draws: 0,
            vertices: 0,
            morph_vertices: 0,
        }
    }

    /// Counts one showing of a mesh already read.
    pub(crate) fn show_again(&mut self, loaded: &Loaded) -> Result<(), GlbError> {
        let limits = self.limits;
        Cap::Draws.spend(&mut self.draws, loaded.mesh.primitives.len(), limits.draws)?;
        Cap::Triangles.spend(&mut self.triangles, loaded.triangles, limits.triangles)
    }

    /// Reads the file's mesh `index` and counts its first showing.
    pub(crate) fn read(
        &mut self,
        index: usize,
        materials: &mut Materials<'_>,
    ) -> Result<Loaded, GlbError> {
        let item = self.document.item("meshes", index)?;
        let before = self.triangles;
        let mut primitives: Vec<Primitive> = Vec::new();
        for part in json::list(item, "primitives")? {
            let Some(primitive) = self.primitive(part, materials)? else {
                continue;
            };
            if primitives
                .first()
                .is_some_and(|first| first.morphs.len() != primitive.morphs.len())
            {
                return Err(GlbError::Damaged(
                    "parts of a mesh have different morph targets",
                ));
            }
            Cap::Draws.spend(&mut self.draws, 1, self.limits.draws)?;
            primitives.push(primitive);
        }
        let targets = primitives.first().map_or(0, |first| first.morphs.len());
        Ok(Loaded {
            mesh: Mesh { primitives },
            weights: weights(item.get("weights"), targets)?,
            triangles: self.triangles - before,
        })
    }

    /// One primitive, or `None` when it holds no triangles.
    fn primitive(
        &mut self,
        item: &Value,
        materials: &mut Materials<'_>,
    ) -> Result<Option<Primitive>, GlbError> {
        let mode = json::whole(item, "mode")?.unwrap_or(TRIANGLE_LIST);
        // Points and lines.
        if mode < TRIANGLE_LIST {
            return Ok(None);
        }
        if mode > TRIANGLE_FAN {
            return Err(GlbError::Field("mode"));
        }
        let source = Source {
            document: self.document,
            attributes: item
                .get("attributes")
                .ok_or(GlbError::Field("attributes"))?,
            draco: json::extension(item, DRACO).is_some(),
        };
        let Some(places) = source.attribute("POSITION", &[3], None)? else {
            return Ok(None);
        };
        if !places.has_base() {
            return Err(GlbError::Damaged("a mesh has no bytes for its positions"));
        }
        let indices = source.indices(item)?;
        let corners = indices.map_or(places.count, |indices| indices.count);
        let count = match mode {
            TRIANGLE_LIST => corners / 3,
            _ => corners.saturating_sub(2),
        };
        if count == 0 {
            return Ok(None);
        }
        Cap::Triangles.spend(&mut self.triangles, count, self.limits.triangles)?;
        let mut corners = triangles(mode, count, indices.as_ref(), places.count)?;
        if corners.is_empty() {
            return Ok(None);
        }

        let targets = json::list(item, "targets")?;
        Cap::MorphTargets.hold(targets.len(), self.limits.morph_targets)?;
        let material = materials.place(json::whole(item, "material")?)?;
        let total = Some(places.count);
        let normals = source.attribute("NORMAL", &[3], total)?;
        let mut used = compact(&mut corners, places.count);
        if normals.is_none() {
            // A flat face shares no vertex with its neighbours.
            Cap::Vertices.hold(
                self.vertices.saturating_add(corners.len()),
                self.limits.vertices,
            )?;
            used = corners
                .iter()
                .map(|corner| used[*corner as usize])
                .collect();
            for (corner, at) in corners.iter_mut().zip(0..) {
                *corner = at;
            }
        }
        Cap::Vertices.hold(
            self.vertices.saturating_add(used.len()),
            self.limits.vertices,
        )?;

        let positions = gather::<3>(&places, &used)?;
        let normals_given = normals.is_some();
        let normals = match normals {
            Some(normals) => unit_normals(gather::<3>(&normals, &used)?, &positions, &corners),
            None => flat_normals(&positions, &corners),
        };
        let uv = |name| -> Result<Option<Vec<[f32; 2]>>, GlbError> {
            source
                .attribute(name, &[2], total)?
                .map(|uvs| gather(&uvs, &used))
                .transpose()
        };
        let mut primitive = Primitive {
            material,
            positions,
            normals,
            tangents: None,
            uvs: [uv("TEXCOORD_0")?, uv("TEXCOORD_1")?],
            colors: source
                .attribute("COLOR_0", &[3, 4], total)?
                .map(|colors| gather_colors(&colors, &used))
                .transpose()?,
            influences: source.influences(&used, total)?,
            indices: corners,
            morphs: Vec::new(),
        };

        // Tangents are for a normal map only.
        let map = materials.list[material].normal_texture;
        let map = map.and_then(|map| Some((map.transform, primitive.uvs[map.uv].as_ref()?)));
        let mut tangents_given = false;
        if let Some((transform, uvs)) = map {
            let given = source.attribute("TANGENT", &[4], total)?;
            if let Some(given) = given.filter(|_| normals_given) {
                tangents_given = true;
                primitive.tangents = Some(unit_tangents(
                    gather::<4>(&given, &used)?,
                    &primitive.normals,
                ));
            } else {
                let uvs: Vec<_> = uvs.iter().map(|uv| transform.apply(*uv)).collect();
                let made = tangent::tangents(
                    &primitive.positions,
                    &primitive.normals,
                    &uvs,
                    &mut primitive.indices,
                );
                Cap::Vertices.hold(
                    self.vertices.saturating_add(made.tangents.len()),
                    self.limits.vertices,
                )?;
                split(&mut primitive, &mut used, &made.copies);
                primitive.tangents = Some(made.tangents);
            }
        }
        self.vertices += used.len();

        Cap::MorphVertices.spend(
            &mut self.morph_vertices,
            targets.len().saturating_mul(used.len()),
            self.limits.morph_vertices,
        )?;
        for target in targets {
            let target = Source {
                attributes: target,
                ..source
            };
            let read = |name| -> Result<Option<Vec<[f32; 3]>>, GlbError> {
                target
                    .attribute(name, &[3], total)?
                    .filter(Accessor::has_bytes)
                    .map(|deltas| gather(&deltas, &used))
                    .transpose()
            };
            let positions = read("POSITION")?;
            let normals = if normals_given {
                read("NORMAL")?
            } else {
                positions
                    .as_ref()
                    .map(|moved| flat_normal_deltas(&primitive, moved))
            };
            let tangents = if tangents_given {
                read("TANGENT")?
            } else {
                None
            };
            primitive.morphs.push(Morph {
                positions,
                normals,
                tangents,
            });
        }
        Ok(Some(primitive))
    }
}

/// Where one primitive's attributes come from.
#[derive(Clone, Copy)]
struct Source<'a> {
    document: &'a Document<'a>,
    attributes: &'a Value,
    /// A Draco copy of the geometry is there too. When the plain one is
    /// there as well, that is the one read.
    draco: bool,
}

impl<'a> Source<'a> {
    fn open(&self, index: usize) -> Result<Accessor<'a>, GlbError> {
        let accessor = Accessor::open(self.document, index)?;
        if self.draco && !accessor.has_bytes() {
            return Err(GlbError::Compressed(Compression::Draco));
        }
        Ok(accessor)
    }

    /// The attribute `name`, with an element of one of `widths` for each of
    /// `count` vertices.
    fn attribute(
        &self,
        name: &'static str,
        widths: &[usize],
        count: Option<usize>,
    ) -> Result<Option<Accessor<'a>>, GlbError> {
        let Some(index) = json::whole(self.attributes, name)? else {
            return Ok(None);
        };
        let accessor = self.open(index)?;
        if !widths.contains(&accessor.width)
            || accessor.component == Component::U32
            || count.is_some_and(|count| count != accessor.count)
        {
            return Err(GlbError::Field(name));
        }
        Ok(Some(accessor))
    }

    fn indices(&self, item: &Value) -> Result<Option<Accessor<'a>>, GlbError> {
        let Some(index) = json::whole(item, "indices")? else {
            return Ok(None);
        };
        let accessor = self.open(index)?;
        let whole = matches!(
            accessor.component,
            Component::U8 | Component::U16 | Component::U32
        );
        if accessor.width != 1 || !whole || !accessor.has_base() {
            return Err(GlbError::Field("indices"));
        }
        Ok(Some(accessor))
    }

    /// Up to eight joints a vertex, the strongest first when there are more
    /// than four.
    fn influences(
        &self,
        used: &[u32],
        count: Option<usize>,
    ) -> Result<Option<Influences>, GlbError> {
        let mut sets = Vec::new();
        for (joints, weights) in [("JOINTS_0", "WEIGHTS_0"), ("JOINTS_1", "WEIGHTS_1")] {
            let joints = self.attribute(joints, &[4], count)?;
            let weights = self.attribute(weights, &[4], count)?;
            match (joints, weights) {
                (Some(joints), Some(weights)) => {
                    if !matches!(joints.component, Component::U8 | Component::U16) {
                        return Err(GlbError::Field("JOINTS_0"));
                    }
                    sets.push((joints, weights));
                }
                (None, None) => {}
                _ => return Err(GlbError::Damaged("a mesh has joints without weights")),
            }
        }
        if sets.is_empty() {
            return Ok(None);
        }
        let each = sets.len() * 4;
        let mut out = Influences {
            each,
            joints: Vec::with_capacity(used.len() * each),
            weights: Vec::with_capacity(used.len() * each),
        };
        for vertex in used {
            let mut pulls = [(0.0_f32, 0_u16); 8];
            for ((joints, weights), slots) in sets.iter().zip(pulls.as_chunks_mut::<4>().0) {
                let joints = joints.wholes::<4>(*vertex as usize);
                let weights = weights.numbers::<4>(*vertex as usize)?;
                for ((slot, joint), weight) in slots.iter_mut().zip(joints).zip(weights) {
                    *slot = (weight.max(0.0), u16::try_from(joint).unwrap_or(u16::MAX));
                }
            }
            if sets.len() > 1 {
                pulls.sort_by(|left, right| right.0.total_cmp(&left.0));
            }
            let sum: f64 = pulls.iter().map(|(weight, _)| f64::from(*weight)).sum();
            if sum <= 0.0 {
                // Nothing pulls at it: it goes with its first joint.
                pulls[0].0 = 1.0;
            }
            for (weight, joint) in pulls.into_iter().take(each) {
                let weight = (f64::from(weight) / if sum > 0.0 { sum } else { 1.0 }) as f32;
                out.weights.push(weight);
                out.joints.push(if weight > 0.0 { joint } else { 0 });
            }
        }
        let past_four = |weights: &[f32; 8]| weights[4..].iter().any(|weight| *weight > 0.0);
        if each == 8 && !out.weights.as_chunks::<8>().0.iter().any(past_four) {
            let mut at = 0..;
            out.joints
                .retain(|_| at.next().is_some_and(|at| at % 8 < 4));
            let mut at = 0..;
            out.weights
                .retain(|_| at.next().is_some_and(|at| at % 8 < 4));
            out.each = 4;
        }
        Ok(Some(out))
    }
}

/// `count` weights: those in the file, zeros past its list.
pub(crate) fn weights(list: Option<&Value>, count: usize) -> Result<Vec<f32>, GlbError> {
    let mut out = vec![0.0; count];
    if let Some(list) = list {
        let list = list.as_array().ok_or(GlbError::Field("weights"))?;
        for (slot, value) in out.iter_mut().zip(list) {
            *slot = json::as_number(value).ok_or(GlbError::Field("weights"))?;
        }
    }
    Ok(out)
}

/// Three vertices for each triangle. One that names a vertex twice has no
/// area and is left out.
fn triangles(
    mode: usize,
    count: usize,
    indices: Option<&Accessor<'_>>,
    vertices: usize,
) -> Result<Vec<u32>, GlbError> {
    let mut out = Vec::with_capacity(count * 3);
    for at in 0..count {
        let corners = match mode {
            TRIANGLE_LIST => [at * 3, at * 3 + 1, at * 3 + 2],
            TRIANGLE_STRIP => [at, at + 1 + at % 2, at + 2 - at % 2],
            _ => [at + 1, at + 2, 0],
        };
        let corners = corners.map(|corner| match indices {
            Some(indices) => indices.wholes::<1>(corner)[0],
            // Below the triangle limit, or at worst refused just below.
            None => u32::try_from(corner).unwrap_or(u32::MAX),
        });
        if corners.iter().any(|corner| *corner as usize >= vertices) {
            return Err(GlbError::Damaged(
                "a triangle names a vertex that is not there",
            ));
        }
        let [a, b, c] = corners;
        if a != b && b != c && c != a {
            out.extend(corners);
        }
    }
    Ok(out)
}

/// Numbers the vertices in `corners` from zero, leaving out those no
/// triangle uses, and returns the old number of each. Takes time by the
/// corners, not by `vertices`: many small parts may share one large list.
fn compact(corners: &mut [u32], vertices: usize) -> Vec<u32> {
    let mut used: Vec<u32>;
    if vertices / 4 <= corners.len() {
        let mut places = vec![u32::MAX; vertices];
        for corner in corners.iter() {
            places[*corner as usize] = 0;
        }
        used = Vec::with_capacity(vertices.min(corners.len()));
        for (vertex, place) in (0..).zip(&mut places) {
            if *place == 0 {
                *place = used.len() as u32;
                used.push(vertex);
            }
        }
        for corner in corners {
            *corner = places[*corner as usize];
        }
    } else {
        used = corners.to_vec();
        used.sort_unstable();
        used.dedup();
        for corner in corners {
            *corner = used.partition_point(|vertex| vertex < corner) as u32;
        }
    }
    used
}

fn gather<const N: usize>(
    accessor: &Accessor<'_>,
    used: &[u32],
) -> Result<Vec<[f32; N]>, GlbError> {
    let mut out = Vec::with_capacity(used.len());
    for vertex in used {
        out.push(accessor.numbers(*vertex as usize)?);
    }
    Ok(out)
}

fn gather_colors(accessor: &Accessor<'_>, used: &[u32]) -> Result<Vec<[f32; 4]>, GlbError> {
    let mut colors = gather::<4>(accessor, used)?;
    for color in &mut colors {
        if accessor.width == 3 {
            color[3] = 1.0;
        }
        *color = color.map(|part| part.max(0.0));
        color[3] = color[3].min(1.0);
    }
    Ok(colors)
}

/// Copies vertices so that tangents that differ have one each.
fn split(primitive: &mut Primitive, used: &mut Vec<u32>, copies: &[u32]) {
    fn grow<T: Copy>(list: &mut Vec<T>, copies: &[u32]) {
        list.reserve_exact(copies.len());
        for vertex in copies {
            let value = list[*vertex as usize];
            list.push(value);
        }
    }
    grow(used, copies);
    grow(&mut primitive.positions, copies);
    grow(&mut primitive.normals, copies);
    for uvs in primitive.uvs.iter_mut().flatten() {
        grow(uvs, copies);
    }
    if let Some(colors) = &mut primitive.colors {
        grow(colors, copies);
    }
    if let Some(influences) = &mut primitive.influences {
        let each = influences.each;
        let own = |vertex: &u32| {
            let from = *vertex as usize * each;
            from..from + each
        };
        for vertex in copies {
            influences.joints.extend_from_within(own(vertex));
            influences.weights.extend_from_within(own(vertex));
        }
    }
}

/// The way a triangle faces, as long as twice its area.
fn face([a, b, c]: [[f32; 3]; 3]) -> [f64; 3] {
    let [a, b, c] = [wide(a), wide(b), wide(c)];
    cross(sub(b, a), sub(c, a))
}

/// What moving flat faces by `moved` adds to their normals.
fn flat_normal_deltas(primitive: &Primitive, moved: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let there: Vec<[f32; 3]> = primitive
        .positions
        .iter()
        .zip(moved)
        .map(|(from, by)| [0, 1, 2].map(|at| from[at] + by[at]))
        .collect();
    flat_normals(&there, &primitive.indices)
        .into_iter()
        .zip(&primitive.normals)
        .map(|(after, before)| [0, 1, 2].map(|at| after[at] - before[at]))
        .collect()
}

/// The normal of the one triangle each vertex is in. A triangle with no
/// area faces +z.
fn flat_normals(positions: &[[f32; 3]], corners: &[u32]) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0, 0.0, 1.0]; positions.len()];
    for triangle in corners.as_chunks::<3>().0 {
        if let Some(normal) = unit(face(triangle.map(|corner| positions[corner as usize]))) {
            for corner in triangle {
                out[*corner as usize] = narrow(normal);
            }
        }
    }
    out
}

/// The file's normals at length one. A vertex with none gets the average
/// of the faces around it.
fn unit_normals(
    mut normals: Vec<[f32; 3]>,
    positions: &[[f32; 3]],
    corners: &[u32],
) -> Vec<[f32; 3]> {
    let mut missing = false;
    for normal in &mut normals {
        match unit(wide(*normal)) {
            Some(found) => *normal = narrow(found),
            None => {
                *normal = [0.0; 3];
                missing = true;
            }
        }
    }
    if missing {
        let mut sums = vec![[0.0_f64; 3]; normals.len()];
        for triangle in corners.as_chunks::<3>().0 {
            let normal = face(triangle.map(|corner| positions[corner as usize]));
            for corner in triangle {
                let sum = &mut sums[*corner as usize];
                *sum = [0, 1, 2].map(|at| sum[at] + normal[at]);
            }
        }
        for (normal, sum) in normals.iter_mut().zip(sums) {
            if *normal == [0.0; 3] {
                *normal = narrow(unit(sum).unwrap_or([0.0, 0.0, 1.0]));
            }
        }
    }
    normals
}

/// The file's tangents at length one, their side exactly 1 or -1.
fn unit_tangents(mut tangents: Vec<[f32; 4]>, normals: &[[f32; 3]]) -> Vec<[f32; 4]> {
    for (tangent, normal) in tangents.iter_mut().zip(normals) {
        let [x, y, z, side] = *tangent;
        let [x, y, z] = narrow(unit(wide([x, y, z])).unwrap_or_else(|| square_to(wide(*normal))));
        *tangent = [x, y, z, if side < 0.0 { -1.0 } else { 1.0 }];
    }
    tangents
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_ways_of_leaving_out_vertices_agree() {
        let corners = [9, 2, 5, 5, 2, 7];
        let mut few = corners;
        let mut many = corners;
        assert_eq!(compact(&mut few, 10), [2, 5, 7, 9]);
        assert_eq!(compact(&mut many, 1_000_000_000), [2, 5, 7, 9]);
        assert_eq!(few, [3, 0, 1, 1, 0, 2]);
        assert_eq!(few, many);
    }
}
