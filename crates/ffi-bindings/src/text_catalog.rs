//! The text panel's Effects and Bubble pages and preset looks for the
//! phones.

use cutlass_ffi::SegmentId;

use crate::{Editor, EditorError, Frame};

/// A catalog page of the text panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum TextCatalog {
    /// Looks that set the outline, shadow and glow together.
    Effects,
    /// A shaped box behind the letters.
    Bubbles,
}

impl From<TextCatalog> for cutlass_ffi::TextCatalog {
    fn from(catalog: TextCatalog) -> Self {
        match catalog {
            TextCatalog::Effects => Self::Effects,
            TextCatalog::Bubbles => Self::Bubbles,
        }
    }
}

/// One tile on a catalog page.
#[derive(Clone, Debug, uniffi::Record)]
pub struct CatalogItem {
    pub id: String,
    pub name: String,
    pub categories: Vec<String>,
}

/// A preset look: its letters' color and, each empty when off, its
/// outline, box and shadow.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TextPresetLook {
    pub name: String,
    pub color: String,
    pub outline: String,
    pub plate: String,
    pub shadow: String,
}

/// `catalog`'s tiles in order after None, those in `category` (any, when
/// empty) whose name or category every word of `query` starts.
#[uniffi::export]
#[must_use]
pub fn text_catalog(catalog: TextCatalog, query: String, category: String) -> Vec<CatalogItem> {
    cutlass_ffi::text_catalog(catalog.into(), &query, &category)
        .into_iter()
        .map(|item| CatalogItem {
            id: item.id,
            name: item.name,
            categories: item.categories,
        })
        .collect()
}

/// `catalog`'s categories, in its order.
#[uniffi::export]
#[must_use]
pub fn text_catalog_categories(catalog: TextCatalog) -> Vec<String> {
    cutlass_ffi::text_catalog_categories(catalog.into())
}

/// The preset looks, in order; the first, None, is white letters with
/// every part off.
#[uniffi::export]
#[must_use]
pub fn text_preset_looks() -> Vec<TextPresetLook> {
    cutlass_ffi::text_presets()
        .into_iter()
        .map(look_of)
        .collect()
}

fn look_of(preset: cutlass_ffi::PhoneTextPreset) -> TextPresetLook {
    TextPresetLook {
        name: preset.name,
        color: preset.color,
        outline: preset.outline,
        plate: preset.plate,
        shadow: preset.shadow,
    }
}

#[uniffi::export]
impl Editor {
    /// The looks saved with "Save as preset", oldest first, kept in the
    /// Cutlass folder for every project.
    pub fn saved_looks(&self) -> Result<Vec<TextPresetLook>, EditorError> {
        self.run(|host| host.saved_looks().into_iter().map(look_of).collect())
    }

    /// Keep the title's look as a preset and return its name.
    pub fn save_look(&self, clip_id: String) -> Result<String, EditorError> {
        self.run(move |host| host.save_look(&SegmentId::new(clip_id)))?
            .map_err(EditorError::from)
    }

    /// Take saved look `index` off the shelf.
    pub fn forget_look(&self, index: u32) -> Result<(), EditorError> {
        self.run(move |host| host.forget_look(index as usize))?
            .map_err(EditorError::from)
    }

    /// Give the title saved look `index`. One undo step.
    pub fn set_saved_look(&self, clip_id: String, index: u32) -> Result<(), EditorError> {
        self.edit(move |host| host.set_saved_look(&SegmentId::new(clip_id), index as usize))
    }

    /// The tile of `catalog` the title wears: "none" for no effect, empty
    /// for a look no tile is, nil for a clip that is not a title.
    pub fn worn_text_catalog(
        &self,
        clip_id: String,
        catalog: TextCatalog,
    ) -> Result<Option<String>, EditorError> {
        self.run(move |host| host.worn_text_catalog(&SegmentId::new(clip_id), catalog.into()))
    }

    /// Give the title the tile `id` of `catalog`, or take every effect off
    /// with "none". One undo step.
    pub fn set_text_catalog(
        &self,
        clip_id: String,
        catalog: TextCatalog,
        id: String,
    ) -> Result<(), EditorError> {
        self.edit(move |host| host.set_text_catalog(&SegmentId::new(clip_id), catalog.into(), &id))
    }

    /// Give the title preset look `index` of `text_preset_looks`. One undo
    /// step.
    pub fn set_text_preset(&self, clip_id: String, index: u32) -> Result<(), EditorError> {
        self.edit(move |host| host.set_text_preset(&SegmentId::new(clip_id), index as usize))
    }

    /// The picture on the tile `id` of `catalog`: a short text in its look.
    pub fn text_catalog_tile(
        &self,
        catalog: TextCatalog,
        id: String,
    ) -> Result<Frame, EditorError> {
        let picture = self
            .run(move |host| host.text_catalog_tile(catalog.into(), &id))?
            .map_err(EditorError::from)?;
        Ok(Frame {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        })
    }
}
