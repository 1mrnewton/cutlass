//! Materials and the textures they use, taken from the file as meshes ask
//! for them, so what nothing draws is neither read nor counted.

use std::collections::HashMap;

use serde_json::Value;

use crate::document::{BASIS, Document, EMISSIVE, TRANSFORM, UNLIT, WEBP};
use crate::limits::{Cap, Limits};
use crate::{
    AlphaMode, Filter, GlbError, Material, Sampler, Texture, TextureUse, UvTransform, Wrap, json,
};

/// An image a texture asked for.
pub(crate) struct Wanted {
    /// Its number in the file.
    pub(crate) image: usize,
    /// Some material reads it as colour.
    pub(crate) color: bool,
}

pub(crate) struct Materials<'a> {
    document: &'a Document<'a>,
    most_images: usize,
    pub(crate) list: Vec<Material>,
    pub(crate) textures: Vec<Texture>,
    pub(crate) images: Vec<Wanted>,
    /// Where each material, texture and image of the file went. No number
    /// is the plain material the format gives a primitive that names none.
    places: HashMap<Option<usize>, usize>,
    texture_places: HashMap<usize, usize>,
    image_places: HashMap<usize, usize>,
}

impl<'a> Materials<'a> {
    pub(crate) fn new(document: &'a Document<'a>, limits: &Limits) -> Self {
        Self {
            document,
            most_images: limits.images,
            list: Vec::new(),
            textures: Vec::new(),
            images: Vec::new(),
            places: HashMap::new(),
            texture_places: HashMap::new(),
            image_places: HashMap::new(),
        }
    }

    /// The place in `list` of the file's material `index`.
    pub(crate) fn place(&mut self, index: Option<usize>) -> Result<usize, GlbError> {
        if let Some(place) = self.places.get(&index) {
            return Ok(*place);
        }
        let material = match index {
            Some(index) => self.read(self.document.item("materials", index)?)?,
            None => Material::default(),
        };
        self.list.push(material);
        self.places.insert(index, self.list.len() - 1);
        Ok(self.list.len() - 1)
    }

    fn read(&mut self, item: &Value) -> Result<Material, GlbError> {
        let plain = Material::default();
        let share = |value: f32| value.clamp(0.0, 1.0);
        let mut material = Material {
            double_sided: json::switch(item, "doubleSided")?,
            unlit: json::extension(item, UNLIT).is_some(),
            alpha: match json::text(item, "alphaMode")? {
                None | Some("OPAQUE") => AlphaMode::Opaque,
                Some("MASK") => AlphaMode::Mask(
                    json::number(item, "alphaCutoff")?.map_or(0.5, |cutoff| cutoff.max(0.0)),
                ),
                Some("BLEND") => AlphaMode::Blend,
                Some(_) => return Err(GlbError::Field("alphaMode")),
            },
            ..plain
        };
        if let Some(surface) = item.get("pbrMetallicRoughness") {
            if let Some(color) = json::numbers::<4>(surface, "baseColorFactor")? {
                material.base_color = color.map(share);
            }
            if let Some(metallic) = json::number(surface, "metallicFactor")? {
                material.metallic = share(metallic);
            }
            if let Some(roughness) = json::number(surface, "roughnessFactor")? {
                material.roughness = share(roughness);
            }
            material.base_color_texture = self.texture(surface, "baseColorTexture", true)?;
            material.metallic_roughness_texture =
                self.texture(surface, "metallicRoughnessTexture", false)?;
        }
        material.normal_texture = self.texture(item, "normalTexture", false)?;
        if let Some(normal) = item.get("normalTexture") {
            material.normal_scale = json::number(normal, "scale")?.unwrap_or(1.0);
        }
        material.occlusion_texture = self.texture(item, "occlusionTexture", false)?;
        if let Some(occlusion) = item.get("occlusionTexture") {
            material.occlusion_strength =
                share(json::number(occlusion, "strength")?.unwrap_or(1.0));
        }
        material.emissive_texture = self.texture(item, "emissiveTexture", true)?;
        if let Some(emissive) = json::numbers::<3>(item, "emissiveFactor")? {
            let strength = match json::extension(item, EMISSIVE) {
                Some(extension) => json::number(extension, "emissiveStrength")?
                    .map_or(1.0, |strength| strength.max(0.0)),
                None => 1.0,
            };
            material.emissive = emissive.map(|part| share(part) * strength);
        }
        Ok(material)
    }

    fn texture(
        &mut self,
        owner: &Value,
        key: &'static str,
        color: bool,
    ) -> Result<Option<TextureUse>, GlbError> {
        let Some(info) = owner.get(key) else {
            return Ok(None);
        };
        let index = json::whole(info, "index")?.ok_or(GlbError::Field(key))?;
        let mut uv = json::whole(info, "texCoord")?.unwrap_or(0);
        let mut transform = UvTransform::default();
        if let Some(moved) = json::extension(info, TRANSFORM) {
            transform = UvTransform {
                offset: json::numbers(moved, "offset")?.unwrap_or([0.0; 2]),
                rotation: json::number(moved, "rotation")?.unwrap_or(0.0),
                scale: json::numbers(moved, "scale")?.unwrap_or([1.0; 2]),
            };
            uv = json::whole(moved, "texCoord")?.unwrap_or(uv);
        }
        if uv > 1 {
            return Err(GlbError::Texture(
                "it uses a third set of coordinates".to_owned(),
            ));
        }
        let texture = self.texture_place(index)?;
        if color && let Some(texture) = self.textures.get(texture) {
            self.images[texture.image].color = true;
        }
        Ok(Some(TextureUse {
            texture,
            uv,
            transform,
        }))
    }

    fn texture_place(&mut self, index: usize) -> Result<usize, GlbError> {
        if let Some(place) = self.texture_places.get(&index) {
            return Ok(*place);
        }
        let item = self.document.item("textures", index)?;
        let webp = json::extension(item, WEBP)
            .map(|webp| json::whole(webp, "source"))
            .transpose()?
            .flatten();
        let source = match webp {
            Some(source) => source,
            None => match json::whole(item, "source")? {
                Some(source) => source,
                None if json::extension(item, BASIS).is_some() => {
                    return Err(GlbError::BasisTextures);
                }
                None => return Err(GlbError::Texture("it names no picture".to_owned())),
            },
        };
        let sampler = match json::whole(item, "sampler")? {
            Some(sampler) => sampler_of(self.document.item("samplers", sampler)?)?,
            None => Sampler::default(),
        };
        let image = match self.image_places.get(&source) {
            Some(place) => *place,
            None => {
                Cap::Images.hold(self.images.len() + 1, self.most_images)?;
                self.images.push(Wanted {
                    image: source,
                    color: false,
                });
                self.image_places.insert(source, self.images.len() - 1);
                self.images.len() - 1
            }
        };
        self.textures.push(Texture { image, sampler });
        self.texture_places.insert(index, self.textures.len() - 1);
        Ok(self.textures.len() - 1)
    }
}

fn sampler_of(item: &Value) -> Result<Sampler, GlbError> {
    let plain = Sampler::default();
    let wrap = |key| -> Result<Wrap, GlbError> {
        match json::whole(item, key)? {
            None | Some(10497) => Ok(Wrap::Repeat),
            Some(33071) => Ok(Wrap::Clamp),
            Some(33648) => Ok(Wrap::Mirror),
            Some(_) => Err(GlbError::Field(key)),
        }
    };
    let (min, mip) = match json::whole(item, "minFilter")? {
        None => (plain.min, plain.mip),
        Some(9728) => (Filter::Nearest, None),
        Some(9729) => (Filter::Linear, None),
        Some(9984) => (Filter::Nearest, Some(Filter::Nearest)),
        Some(9985) => (Filter::Linear, Some(Filter::Nearest)),
        Some(9986) => (Filter::Nearest, Some(Filter::Linear)),
        Some(9987) => (Filter::Linear, Some(Filter::Linear)),
        Some(_) => return Err(GlbError::Field("minFilter")),
    };
    Ok(Sampler {
        mag: match json::whole(item, "magFilter")? {
            None | Some(9729) => Filter::Linear,
            Some(9728) => Filter::Nearest,
            Some(_) => return Err(GlbError::Field("magFilter")),
        },
        min,
        mip,
        wrap_u: wrap("wrapS")?,
        wrap_v: wrap("wrapT")?,
    })
}
