//! The text panel's catalogs for a phone: the Effects and Bubble pages,
//! each filed by category and found by a search, with a picture for each
//! tile, and the preset looks on the Styles page.
//!
//! What each look sets, how a page files and finds them, and the tile's
//! picture are `cutlass-editor`'s, as the desktop's are.

use std::path::PathBuf;

use cutlass_editor::{
    BUBBLE_CATEGORIES, BUBBLE_LOOKS, CatalogTile, EFFECT_CATEGORIES, FreshIds, LookShelf,
    NO_TEXT_EFFECT, SavedLook, TEXT_EFFECTS, TEXT_PRESETS, bubble_look_of, bubble_look_requests,
    catalog_shows, look_glow_request, look_line_width, look_requests, preset_requests,
    text_effect_of, text_effect_requests, text_look, tile_session,
};
use cutlass_model::MaterialId;
use cutlass_playback::FrameCache;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::SegmentId;

use crate::{FfiError, PhoneHost, Picture, clip};

/// A catalog page of the text panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextCatalog {
    /// Looks that set the outline, shadow and glow together.
    Effects,
    /// A shaped box behind the letters.
    Bubbles,
}

/// One tile on a catalog page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneCatalogItem {
    pub id: String,
    pub name: String,
    pub categories: Vec<String>,
}

/// A preset look on the Styles page: its letters' color and, each empty
/// when off, its outline, box and shadow, for the shell to paint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneTextPreset {
    pub name: String,
    pub color: String,
    pub outline: String,
    pub plate: String,
    pub shadow: String,
}

/// `catalog`'s tiles in order after None, those in `category` (any, when
/// empty) whose name or category every word of `query` starts.
#[must_use]
pub fn text_catalog(catalog: TextCatalog, query: &str, category: &str) -> Vec<PhoneCatalogItem> {
    let item = |id: &str, name: &str, categories: &[&str]| PhoneCatalogItem {
        id: id.to_owned(),
        name: name.to_owned(),
        categories: categories.iter().map(|&group| group.to_owned()).collect(),
    };
    match catalog {
        TextCatalog::Effects => TEXT_EFFECTS
            .iter()
            .filter(|effect| catalog_shows(effect.name, effect.categories, query, category))
            .map(|effect| item(effect.id, effect.name, effect.categories))
            .collect(),
        TextCatalog::Bubbles => BUBBLE_LOOKS
            .iter()
            .filter(|look| catalog_shows(look.name, look.categories, query, category))
            .map(|look| item(look.id, look.name, look.categories))
            .collect(),
    }
}

/// `catalog`'s categories, in its order.
#[must_use]
pub fn text_catalog_categories(catalog: TextCatalog) -> Vec<String> {
    let groups = match catalog {
        TextCatalog::Effects => EFFECT_CATEGORIES,
        TextCatalog::Bubbles => BUBBLE_CATEGORIES,
    };
    groups.iter().map(|&group| group.to_owned()).collect()
}

/// The preset looks, in order; the first, None, is white letters with
/// every part off.
#[must_use]
pub fn text_presets() -> Vec<PhoneTextPreset> {
    TEXT_PRESETS
        .iter()
        .map(|preset| PhoneTextPreset {
            name: preset.name.to_owned(),
            color: preset.color.to_owned(),
            outline: preset.outline.to_owned(),
            plate: preset.plate.to_owned(),
            shadow: preset.shadow.to_owned(),
        })
        .collect()
}

fn tile_of(look: &SavedLook) -> PhoneTextPreset {
    let on = |color: &str, width: f64| {
        if width > 0.0 {
            color.to_owned()
        } else {
            String::new()
        }
    };
    PhoneTextPreset {
        name: look.name.clone(),
        color: look.color.clone(),
        outline: on(&look.outline_color, look.outline_width),
        plate: on(&look.background_color, look.background_alpha),
        shadow: look.shadow_color.clone(),
    }
}

fn refused(reason: impl Into<String>) -> FfiError {
    FfiError::Refused {
        reason: reason.into(),
    }
}

impl PhoneHost {
    /// The tile of `catalog` the title `segment_id` wears: `"none"` for no
    /// effect, empty for a look no tile is, or `None` for a clip that is
    /// not a title.
    #[must_use]
    pub fn worn_text_catalog(
        &self,
        segment_id: &SegmentId,
        catalog: TextCatalog,
    ) -> Option<String> {
        let draft = self.draft();
        let (segment, _) = clip::locate(draft, segment_id)?;
        let look = text_look(draft, segment)?;
        Some(
            match catalog {
                TextCatalog::Effects => text_effect_of(&look).map(|effect| effect.id),
                TextCatalog::Bubbles => bubble_look_of(&look).map(|bubble| bubble.id),
            }
            .unwrap_or_default()
            .to_owned(),
        )
    }

    /// Give the title the tile `id` of `catalog`, or take every effect off
    /// with `"none"`, as one undo step.
    pub fn set_text_catalog(
        &mut self,
        segment_id: &SegmentId,
        catalog: TextCatalog,
        id: &str,
    ) -> Result<(), FfiError> {
        self.title_to_style(segment_id)?;
        let face = self.faces.name().to_owned();
        let requests = match catalog {
            TextCatalog::Effects => {
                let effect = std::iter::once(&NO_TEXT_EFFECT)
                    .chain(TEXT_EFFECTS)
                    .find(|effect| effect.id == id)
                    .ok_or_else(|| refused(format!("no text effect is called {id}")))?;
                let glow = MaterialId::new(FreshIds::new(self.draft(), 0).make("glow"));
                text_effect_requests(effect, segment_id, glow, &face)
            }
            TextCatalog::Bubbles => {
                let look = BUBBLE_LOOKS
                    .iter()
                    .find(|look| look.id == id)
                    .ok_or_else(|| refused(format!("no bubble is called {id}")))?;
                bubble_look_requests(look, segment_id, &face)
            }
        };
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Give the title the whole preset look `index` of [`text_presets`]
    /// as one undo step.
    pub fn set_text_preset(
        &mut self,
        segment_id: &SegmentId,
        index: usize,
    ) -> Result<(), FfiError> {
        self.title_to_style(segment_id)?;
        let preset = TEXT_PRESETS
            .get(index)
            .ok_or_else(|| refused("no such preset"))?;
        let face = self.faces.name().to_owned();
        let requests = preset_requests(segment_id, preset, &face);
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Read and save the looks kept with "Save as preset" at `file` from
    /// now on: the Cutlass folder's, which every shell shares.
    pub fn keep_looks_file(&mut self, file: PathBuf) {
        self.looks = LookShelf::open(file);
    }

    /// The looks saved with "Save as preset", oldest first, as tiles.
    #[must_use]
    pub fn saved_looks(&self) -> Vec<PhoneTextPreset> {
        self.looks.looks().iter().map(tile_of).collect()
    }

    /// Keep the title's look on the shelf, for every project, and return
    /// its name.
    pub fn save_look(&mut self, segment_id: &SegmentId) -> Result<String, FfiError> {
        self.title_to_style(segment_id)?;
        let draft = self.commands.draft();
        self.looks.keep(draft, segment_id).map_err(refused)
    }

    /// Take saved look `index` off the shelf.
    pub fn forget_look(&mut self, index: usize) -> Result<(), FfiError> {
        self.looks.forget(index).map_err(refused)
    }

    /// Give the title saved look `index` as one undo step.
    pub fn set_saved_look(&mut self, segment_id: &SegmentId, index: usize) -> Result<(), FfiError> {
        self.title_to_style(segment_id)?;
        let look = self
            .looks
            .looks()
            .get(index)
            .cloned()
            .ok_or_else(|| refused("no such preset"))?;
        let face = self.faces.name().to_owned();
        let draft = self.draft();
        let mut requests = look_requests(segment_id, &look, &face, look_line_width(draft, &look));
        let glow = MaterialId::new(FreshIds::new(draft, 0).make("glow"));
        requests.extend(look_glow_request(segment_id, &look, glow));
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// The picture on the tile `id` of `catalog`: a short text in its look.
    pub fn text_catalog_tile(&self, catalog: TextCatalog, id: &str) -> Result<Picture, FfiError> {
        let tile = match catalog {
            TextCatalog::Effects => TEXT_EFFECTS
                .iter()
                .find(|effect| effect.id == id)
                .map(CatalogTile::Effect),
            TextCatalog::Bubbles => BUBBLE_LOOKS
                .iter()
                .find(|look| look.id == id)
                .map(CatalogTile::Bubble),
        }
        .ok_or_else(|| refused(format!("no tile is called {id}")))?;
        let (session, time) = tile_session(tile, self.faces.name());
        let mut device = SoftwareDevice::new();
        let picture = FrameCache::new()
            .frame(
                &session,
                &mut device,
                time,
                self.preview.readers(),
                None,
                &self.faces,
            )
            .map_err(|error| FfiError::Frame {
                reason: error.to_string(),
            })?;
        Ok(Picture {
            width: picture.width,
            height: picture.height,
            rgba: picture.rgba,
        })
    }

    fn title_to_style(&self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let draft = self.draft();
        let (segment, _) =
            clip::locate(draft, segment_id).ok_or_else(|| refused("that clip is gone"))?;
        text_look(draft, segment).ok_or_else(|| refused("only a title takes a text look"))?;
        clip::unlocked(draft, segment_id)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use cutlass_session::Micros;

    use super::*;
    use crate::tests::{Roots, Temp};

    #[test]
    fn a_title_wears_an_effect_then_a_bubble_each_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let title = host.add_text("Hi", "", Micros(0)).unwrap();
        assert_eq!(
            host.worn_text_catalog(&title, TextCatalog::Effects)
                .as_deref(),
            Some("none")
        );
        let effects = text_catalog(TextCatalog::Effects, "", "");
        assert_eq!(effects.len(), TEXT_EFFECTS.len());
        let outline = &effects[0];
        let tile = host
            .text_catalog_tile(TextCatalog::Effects, &outline.id)
            .unwrap();
        assert_eq!((tile.width, tile.height), (160, 160));
        assert!(tile.rgba.chunks(4).any(|pixel| pixel[3] > 0));
        host.set_text_catalog(&title, TextCatalog::Effects, &outline.id)
            .unwrap();
        assert_eq!(
            host.worn_text_catalog(&title, TextCatalog::Effects),
            Some(outline.id.clone())
        );

        let bubble = &text_catalog(TextCatalog::Bubbles, "", "")[0];
        host.set_text_catalog(&title, TextCatalog::Bubbles, &bubble.id)
            .unwrap();
        assert_eq!(
            host.worn_text_catalog(&title, TextCatalog::Bubbles),
            Some(bubble.id.clone())
        );
        host.undo().unwrap();
        assert_eq!(
            host.worn_text_catalog(&title, TextCatalog::Bubbles)
                .as_deref(),
            Some("")
        );
        assert!(
            host.set_text_catalog(&title, TextCatalog::Bubbles, "nope")
                .is_err()
        );
    }

    #[test]
    fn a_page_files_and_finds_its_tiles() {
        let categories = text_catalog_categories(TextCatalog::Bubbles);
        assert!(!categories.is_empty());
        let filed = text_catalog(TextCatalog::Bubbles, "", &categories[0]);
        assert!(!filed.is_empty());
        assert!(
            filed
                .iter()
                .all(|item| item.categories.contains(&categories[0]))
        );
        assert!(text_catalog(TextCatalog::Effects, "zzzz", "").is_empty());
        assert_eq!(text_presets()[0].name, "None");
    }

    #[test]
    fn a_preset_look_is_one_step_and_a_picture_is_not_styled() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let title = host.add_text("Hi", "", Micros(0)).unwrap();
        let revision = host.revision();
        host.set_text_preset(&title, 10).unwrap();
        assert_eq!(host.revision(), revision + 1);
        assert!(host.set_text_preset(&title, 99).is_err());
        let picture = host
            .import_probed(
                &crate::tests::fixture("pattern.png"),
                crate::tests::still(1_000_000),
            )
            .unwrap();
        let clip = host.append(&picture).unwrap();
        assert!(
            host.worn_text_catalog(&clip, TextCatalog::Effects)
                .is_none()
        );
        assert!(
            host.set_text_catalog(&clip, TextCatalog::Effects, "none")
                .is_err()
        );
    }
    #[test]
    fn a_saved_look_is_kept_for_every_project_and_given_in_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let file = temp.path.join("Presets").join("text.json");
        let mut host = roots.create();
        host.keep_looks_file(file.clone());
        assert!(host.saved_looks().is_empty());
        let title = host.add_text("Hi", "", Micros(0)).unwrap();
        host.set_text_preset(&title, 10).unwrap();
        assert_eq!(host.save_look(&title).unwrap(), "Preset 1");
        let tile = &host.saved_looks()[0];
        assert_eq!(tile.name, "Preset 1");

        let other = host.add_text("Yo", "", Micros(0)).unwrap();
        let elsewhere = Temp::new();
        let mut again = Roots::new(&elsewhere).create();
        again.keep_looks_file(file);
        assert_eq!(again.saved_looks().len(), 1);
        let revision = host.revision();
        host.set_saved_look(&other, 0).unwrap();
        assert_eq!(host.revision(), revision + 1);
        assert!(host.set_saved_look(&other, 3).is_err());
        host.forget_look(0).unwrap();
        assert!(host.saved_looks().is_empty());
    }
}
