//! From bytes to a model: the scene first, then only what it shows.

use std::collections::HashMap;

use crate::accessor::{Accessor, Component};
use crate::document::Document;
use crate::limits::{Cap, Limits};
use crate::material::Materials;
use crate::math::IDENTITY;
use crate::mesh::{Loaded, Meshes, weights};
use crate::model::Parts;
use crate::{GlbError, Model, Node, Skin, animation, image, json, nodes, pose};

pub(crate) fn load(bytes: &[u8], limits: &Limits) -> Result<Model, GlbError> {
    let document = Document::open(bytes, limits)?;
    let tree = nodes::read(&document, limits)?;
    let mut materials = Materials::new(&document, limits);
    let mut meshes = Meshes::new(&document, limits);
    let mut loaded: Vec<Loaded> = Vec::new();
    // Where each mesh and skin of the file went. A mesh of points and lines
    // goes nowhere.
    let mut mesh_places: HashMap<usize, Option<usize>> = HashMap::new();
    let mut skin_places: HashMap<usize, usize> = HashMap::new();
    let mut skins: Vec<Skin> = Vec::new();
    let mut nodes = Vec::with_capacity(tree.nodes.len());
    let mut draws = Vec::new();
    let mut joints = 0;
    for raw in &tree.nodes {
        let mut node = Node {
            parent: raw.parent,
            local: raw.local,
            mesh: None,
            skin: None,
            weights: Vec::new(),
        };
        if let Some(index) = raw.mesh.filter(|_| raw.shown) {
            node.mesh = match mesh_places.get(&index) {
                Some(place) => {
                    if let Some(place) = place {
                        meshes.show_again(&loaded[*place])?;
                    }
                    *place
                }
                None => {
                    let found = meshes.read(index, &mut materials)?;
                    let place = if found.mesh.primitives.is_empty() {
                        None
                    } else {
                        loaded.push(found);
                        Some(loaded.len() - 1)
                    };
                    mesh_places.insert(index, place);
                    place
                }
            };
        }
        if let Some(mesh) = node.mesh {
            let mesh = &loaded[mesh];
            node.weights = match raw.weights {
                Some(own) => weights(Some(own), mesh.weights.len())?,
                None => mesh.weights.clone(),
            };
            let bends = mesh
                .mesh
                .primitives
                .iter()
                .any(|part| part.influences.is_some());
            if let Some(index) = raw.skin.filter(|_| bends) {
                let place = match skin_places.get(&index) {
                    Some(place) => *place,
                    None => {
                        skins.push(skin(&document, index, &tree.places, limits)?);
                        skin_places.insert(index, skins.len() - 1);
                        skins.len() - 1
                    }
                };
                Cap::JointsDrawn.spend(
                    &mut joints,
                    skins[place].joints.len(),
                    limits.joints_drawn,
                )?;
                node.skin = Some(place);
            }
            draws.push(nodes.len());
        }
        nodes.push(node);
    }
    if draws.is_empty() {
        return Err(GlbError::Nothing);
    }
    check_joints(&nodes, &draws, &loaded, &skins)?;
    let animations = animation::read(&document, &nodes, &tree.places, limits)?;
    let parts = Parts {
        nodes,
        draws,
        meshes: loaded.into_iter().map(|loaded| loaded.mesh).collect(),
        materials: std::mem::take(&mut materials.list),
        textures: std::mem::take(&mut materials.textures),
        images: Vec::new(),
        skins,
        animations,
    };
    // Cheap next to decoding, and the last thing that can refuse a scene.
    let bounds = pose::rest_bounds(&parts)?;
    let images = image::read(&document, &materials.images, limits)?;
    Ok(Model::new(Parts { images, ..parts }, bounds))
}

fn skin(
    document: &Document<'_>,
    index: usize,
    places: &[usize],
    limits: &Limits,
) -> Result<Skin, GlbError> {
    let item = document.item("skins", index)?;
    let joints = json::wholes(item, "joints")?;
    Cap::Joints.hold(joints.len(), limits.joints)?;
    if joints.is_empty() {
        return Err(GlbError::Field("joints"));
    }
    let joints: Vec<usize> = joints
        .into_iter()
        .map(|joint| places.get(joint).copied().ok_or(GlbError::Field("joints")))
        .collect::<Result<_, _>>()?;
    let inverse_binds = match json::whole(item, "inverseBindMatrices")? {
        Some(index) => {
            let binds = Accessor::open(document, index)?;
            if binds.width != 16 || binds.component != Component::F32 || binds.count < joints.len()
            {
                return Err(GlbError::Field("inverseBindMatrices"));
            }
            (0..joints.len())
                .map(|joint| binds.numbers::<16>(joint))
                .collect::<Result<_, _>>()?
        }
        None => vec![IDENTITY; joints.len()],
    };
    Ok(Skin {
        joints,
        inverse_binds,
    })
}

/// Refuses a mesh that names a joint its skin does not have. Each pair is
/// looked at once, however many nodes show it.
fn check_joints(
    nodes: &[Node],
    draws: &[usize],
    loaded: &[Loaded],
    skins: &[Skin],
) -> Result<(), GlbError> {
    let mut most: HashMap<usize, usize> = HashMap::new();
    for node in draws.iter().map(|node| &nodes[*node]) {
        let (Some(mesh), Some(skin)) = (node.mesh, node.skin) else {
            continue;
        };
        let most = *most.entry(mesh).or_insert_with(|| {
            let parts = loaded[mesh].mesh.primitives.iter();
            parts
                .filter_map(|part| part.influences.as_ref())
                .flat_map(|influences| influences.joints.iter().flatten())
                .max()
                .map_or(0, |most| usize::from(*most))
        });
        if most >= skins[skin].joints.len() {
            return Err(GlbError::Damaged("a mesh names a joint that is not there"));
        }
    }
    Ok(())
}
