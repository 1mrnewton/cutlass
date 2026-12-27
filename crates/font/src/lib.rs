//! Reads a TrueType or OpenType font, including one face of a collection.
//!
//! The file yields a glyph id, an advance width, an outline, horizontal
//! kerning pairs, and a bitmap strike when the file has one. A strike stored
//! as PNG, JPEG or TIFF pictures is handed back still encoded, and a glyph of layered
//! color (`COLR`) as the paints that fill its outlines. Glyph 0 is the
//! missing glyph. A variable face, of TrueType outlines or of `CFF2`, is
//! read at any
//! setting of its axes ([`Font::set_variations`]), and one instance of it
//! can be written out as a face of its own ([`pin_instance`]) that opens
//! already set. The layout tables (`GDEF`, `GSUB`, `GPOS`) are read
//! for a shaper to ask; shaping, atlases, and meshes are not part of this
//! crate.

#![forbid(unsafe_code)]

#[cfg(test)]
mod cff2_tests;
#[cfg(test)]
mod cid_tests;
mod collection;
mod colr;
#[cfg(test)]
mod colr_tests;
mod coverage;
mod faces;
#[cfg(test)]
mod fixture;
#[cfg(test)]
mod fixture_cff2;
#[cfg(test)]
mod fixture_color;
#[cfg(test)]
mod fixture_colr;
#[cfg(test)]
mod fixture_fonts;
#[cfg(test)]
mod fixture_kern;
#[cfg(test)]
mod fixture_var;
mod gpos;
mod gsub;
mod gvar;
#[cfg(test)]
mod instance_tests;
mod kern;
mod layout;
#[cfg(test)]
mod layout_tests;
mod line;
pub mod morx;
mod otf;
#[cfg(test)]
mod outline_tests;
mod passes;
mod strike;
mod ttf;
#[cfg(test)]
mod var_oracle_tests;
mod variants;
mod vary;
#[cfg(test)]
mod vary_tests;

pub use colr::{
    Affine, ClipBox, Color, ColorGlyph, ColorLine, ColorStop, CompositeMode, Extend, Paint,
};
pub use coverage::{CharacterMap, MAX_CHARACTER_MAP, load_character_map};
pub use faces::{
    FaceEntry, InstanceEntry, MAX_COLLECTION_FACES, list_faces, load_face, load_instance,
    pin_instance, single_face,
};
pub use gpos::{Adjust, Anchor, Cursive, Joins, MarkAttach, PairAdjust, Positioning, SingleAdjust};
pub use gsub::{Ligature, Ligatures, Sequences, Single, Substitution};
pub use layout::{
    ClassDef, Coverage, Gdef, GlyphClass, Language, LayoutTable, Lookup, LookupFlags, ReverseChain,
    SequenceContext, SequenceRule, Tag, U16s,
};
pub use line::LineMetrics;
pub use passes::{
    AttachStep, KERN_CLASS_DELETED, KERN_CLASS_END, KERN_CLASS_OTHER, KernAttach, KernMachine,
    KernPairs, KernPass, KernStep,
};
pub use strike::{BitmapGlyph, BitmapPixels};
pub use variants::Variant;
pub use vary::{Axis, Instance};

use std::cmp::Ordering;

use std::error::Error;
use std::fmt;
use vary::Variation;

/// Advance width of one character, in font design units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Advance {
    pub character: char,
    pub glyph_id: u16,
    pub units: u16,
}

/// A closed contour in font design units.
///
/// The contour starts at `(x, y)`. Each segment ends at its own point, and
/// the last segment returns to the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Contour {
    pub x: f32,
    pub y: f32,
    pub segments: Vec<Segment>,
}

/// One edge of a contour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Segment {
    Line {
        x: f32,
        y: f32,
    },
    Quad {
        cx: f32,
        cy: f32,
        x: f32,
        y: f32,
    },
    Cubic {
        c1x: f32,
        c1y: f32,
        c2x: f32,
        c2y: f32,
        x: f32,
        y: f32,
    },
}

/// The outlines of one glyph.
#[derive(Clone, Debug, PartialEq)]
pub struct Outline {
    pub contours: Vec<Contour>,
}

/// Why a font file could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontError {
    /// The file ends before a header or a table that it declares.
    Truncated,
    /// The table directory is empty, or a required table has no bytes.
    EmptyTable,
    /// A table required to map characters or draw glyphs is absent.
    MissingTable,
    /// A table is present, but its fields disagree with the file.
    BadTable,
    /// The character is not in the font's character map.
    MissingGlyph { character: char },
    /// The glyph id is not in this font.
    UnknownGlyph,
    /// `index` is past the last face in the collection.
    CollectionIndex { index: u32, count: u32 },
    /// The bytes are a collection. Open one face with [`read_collection`].
    Collection,
    /// The outline format or encoding is not one this reader accepts.
    Unsupported,
}

impl fmt::Display for FontError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => formatter.write_str("font file is truncated"),
            Self::EmptyTable => formatter.write_str("font table is empty"),
            Self::MissingTable => formatter.write_str("font is missing a required table"),
            Self::BadTable => formatter.write_str("font table is inconsistent"),
            Self::MissingGlyph { character } => {
                write!(formatter, "font has no glyph for {character:?}")
            }
            Self::UnknownGlyph => formatter.write_str("glyph is not in the font"),
            Self::CollectionIndex { index, count } => {
                write!(formatter, "font collection has no face {index} of {count}")
            }
            Self::Collection => formatter.write_str("font file is a collection"),
            Self::Unsupported => formatter.write_str("font outline or encoding is unsupported"),
        }
    }
}

impl Error for FontError {}

/// Which outline tables a face carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontKind {
    /// TrueType outlines in `glyf`.
    TrueType,
    /// Compact Font Format outlines in `CFF `.
    OpenType,
}

/// One face read from a `.ttf`, `.otf`, or `.ttc` file.
#[derive(Clone)]
pub struct Font<'a> {
    kind: FontKind,
    units_per_em: u16,
    line: LineMetrics,
    num_glyphs: u16,
    hmtx: Hmtx<'a>,
    cmap: Cmap<'a>,
    coding: Coding,
    kern: kern::Kerning,
    /// The passes of a `kern` table that is more than pairs, and of `kerx`.
    kern_passes: Vec<KernPass<'a>>,
    kerx: Vec<KernPass<'a>>,
    gdef: Option<Gdef<'a>>,
    gsub: Option<LayoutTable<'a>>,
    gpos: Option<LayoutTable<'a>>,
    morx: Option<morx::Morx<'a>>,
    outlines: Outlines<'a>,
    strikes: strike::Strikes<'a>,
    variants: Option<variants::Variants<'a>>,
    fingerprint: u64,
    colr: Option<colr::Colr<'a>>,
    /// What the face varies along, and where along it the face is set.
    variation: Option<Variation<'a>>,
}

/// Read one TrueType or OpenType face.
///
/// A collection (`ttcf`) is refused here. Use [`read_collection`] and a face index.
pub fn read(bytes: &[u8]) -> Result<Font<'_>, FontError> {
    if bytes.len() >= 4 && &bytes[..4] == b"ttcf" {
        return Err(FontError::Collection);
    }
    let directory = Directory::parse(bytes, 0)?;
    Font::from_directory(directory)
}

/// Read face `index` from a TrueType or OpenType collection.
pub fn read_collection(bytes: &[u8], index: u32) -> Result<Font<'_>, FontError> {
    let offset = collection::face_offset(bytes, index)?;
    let directory = Directory::parse(bytes, offset)?;
    Font::from_directory(directory)
}

impl fmt::Debug for Font<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Font")
            .field("kind", &self.kind)
            .field("units_per_em", &self.units_per_em)
            .field("glyph_count", &self.num_glyphs)
            .finish()
    }
}

impl<'a> Font<'a> {
    /// What kind each glyph is, when the face says.
    #[must_use]
    pub fn gdef(&self) -> Option<&Gdef<'a>> {
        self.gdef.as_ref()
    }

    /// The face's substitutions, when it has any.
    #[must_use]
    pub fn gsub(&self) -> Option<&LayoutTable<'a>> {
        self.gsub.as_ref()
    }

    /// The substitutions of a face made for Apple's layout engine, when
    /// it has them.
    #[must_use]
    pub fn morx(&self) -> Option<&morx::Morx<'a>> {
        self.morx.as_ref()
    }

    /// The face's positioning, when it has any.
    #[must_use]
    pub fn gpos(&self) -> Option<&LayoutTable<'a>> {
        self.gpos.as_ref()
    }

    /// A number that tells this face from another: the same for the same
    /// font data wherever it is in memory, and different, in practice,
    /// for any other. What was made from a face can be kept under it.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }

    /// Whether the face has kerning pairs in a `kern` table.
    #[must_use]
    pub fn has_kern_table(&self) -> bool {
        !self.kern.is_empty()
    }

    #[must_use]
    pub fn kind(&self) -> FontKind {
        self.kind
    }

    #[must_use]
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// How far the face's lines reach from their baseline.
    #[must_use]
    pub fn line_metrics(&self) -> LineMetrics {
        self.line
    }

    #[must_use]
    pub fn glyph_count(&self) -> u16 {
        self.num_glyphs
    }

    /// Advance width of each character, in font design units.
    ///
    /// A character with no glyph fails the whole string. The file is left unread
    /// past that character, and nothing is substituted. [`Self::glyph_id`] reports
    /// that miss without failing the rest of a run.
    pub fn advances(&self, text: &str) -> Result<Vec<Advance>, FontError> {
        let mut advances = Vec::new();
        for character in text.chars() {
            let Some(glyph_id) = self.glyph_id(character)? else {
                return Err(FontError::MissingGlyph { character });
            };
            let units = self.advance(glyph_id)?;
            advances.push(Advance {
                character,
                glyph_id,
                units,
            });
        }
        Ok(advances)
    }

    /// Glyph id for one character.
    ///
    /// `Ok(None)` means the character map has no glyph. The missing glyph is
    /// still [`Self::missing_glyph`]. A map entry past the face's glyph count
    /// is a bad table.
    pub fn glyph_id(&self, character: char) -> Result<Option<u16>, FontError> {
        let found = coded_glyph(&self.cmap, self.coding, u32::from(character))?;
        let Some(glyph_id) = found else {
            return Ok(None);
        };
        if glyph_id >= self.num_glyphs {
            return Err(FontError::BadTable);
        }
        Ok(Some(glyph_id))
    }

    /// What the face draws for `character` with the variation selector
    /// `selector` after it. A glyph past the face's glyph count is a bad
    /// table.
    pub fn variant(&self, character: char, selector: char) -> Result<Variant, FontError> {
        let Some(variants) = &self.variants else {
            return Ok(Variant::Unlisted);
        };
        let variant = variants.variant(u32::from(character), u32::from(selector))?;
        if let Variant::Glyph(glyph) = variant
            && glyph >= self.num_glyphs
        {
            return Err(FontError::BadTable);
        }
        Ok(variant)
    }

    /// Glyph 0. OpenType requires this to be the face's missing glyph.
    #[must_use]
    pub fn missing_glyph(&self) -> u16 {
        debug_assert!(self.num_glyphs > 0);
        0
    }

    /// Outline of [`Self::missing_glyph`], in font design units.
    pub fn missing_outline(&self) -> Result<Outline, FontError> {
        self.outline(self.missing_glyph())
    }

    /// Advance width of one glyph, in font design units.
    pub fn advance(&self, glyph_id: u16) -> Result<u16, FontError> {
        if glyph_id >= self.num_glyphs {
            return Err(FontError::UnknownGlyph);
        }
        let plain = self.hmtx.advance(glyph_id)?;
        let Some(variation) = self.variation.as_ref().filter(|variation| variation.set) else {
            return Ok(plain);
        };
        // A face set away from its default says how each advance changes,
        // or else moves the glyph's edges with its points.
        let varied = match (&variation.hvar, &self.outlines) {
            (Some(hvar), _) => {
                f32::from(plain)
                    + vary::nearest(hvar.advance_delta(glyph_id, &variation.hvar_weights)?)
            }
            (None, Outlines::TrueType(source)) if variation.gvar.is_some() => {
                ttf::advance(source, glyph_id, &self.reading())?
            }
            _ => return Ok(plain),
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = varied.clamp(0.0, f32::from(u16::MAX)) as u16;
        Ok(whole)
    }

    /// What a TrueType glyph of this face is read with.
    fn reading(&self) -> ttf::Reading<'_, 'a> {
        let moves = self
            .variation
            .as_ref()
            .filter(|variation| variation.set)
            .and_then(|variation| {
                Some(ttf::Moves {
                    gvar: variation.gvar.as_ref()?,
                    places: &variation.places,
                    weights: &variation.gvar_weights,
                })
            });
        ttf::Reading {
            num_glyphs: self.num_glyphs,
            hmtx: &self.hmtx,
            moves,
        }
    }

    /// `true` when this face has TrueType, CFF or `CFF2` outlines.
    ///
    /// A face whose `CFF2` table does not read still opens, and returns
    /// `false`. Sampling its outlines is [`FontError::Unsupported`].
    #[must_use]
    pub fn has_outlines(&self) -> bool {
        match &self.outlines {
            Outlines::TrueType(_) => true,
            Outlines::OpenType(source) => otf::has_outlines(source),
            Outlines::Pictures => false,
        }
    }

    /// `true` when the face has a `CBLC`/`CBDT`, `EBLC`/`EBDT`, or `sbix` strike.
    #[must_use]
    pub fn has_bitmap_strike(&self) -> bool {
        self.strikes.is_some()
    }

    /// `true` when the face has a color strike: `CBLC`/`CBDT` or `sbix`.
    #[must_use]
    pub fn has_color_strike(&self) -> bool {
        self.strikes.has_color()
    }

    /// Bitmap for one glyph, when this face has a strike and this glyph has pixels.
    ///
    /// `Ok(None)` means the face has no strike, or this glyph has no bitmap in it.
    /// The largest strike that holds the glyph answers, a color strike before a
    /// gray one. A color strike is premultiplied RGBA or a PNG, JPEG or TIFF
    /// picture that is still encoded. A gray or mono strike is coverage.
    pub fn bitmap(&self, glyph_id: u16) -> Result<Option<BitmapGlyph>, FontError> {
        self.strikes.glyph(glyph_id, self.num_glyphs)
    }

    /// `true` when the face has a `COLR` table of layered color glyphs.
    #[must_use]
    pub fn has_color_layers(&self) -> bool {
        self.colr.is_some()
    }

    /// The paints of one glyph, when the face draws it in layered color.
    ///
    /// `Ok(None)` means the face has no `COLR` table, or the table has no
    /// entry for this glyph. The caller fills the outlines the paints name.
    pub fn color_glyph(&self, glyph_id: u16) -> Result<Option<ColorGlyph>, FontError> {
        if glyph_id >= self.num_glyphs {
            return Err(FontError::UnknownGlyph);
        }
        match &self.colr {
            Some(colr) => colr.glyph(glyph_id, self.num_glyphs),
            None => Ok(None),
        }
    }

    /// Color bitmap for one glyph, from the largest color strike whose picture
    /// is at most `max_edge` pixels wide and high.
    ///
    /// `Ok(None)` means the face has no color strike, or none holds this glyph.
    /// When every strike's picture is larger than `max_edge`, the smallest is
    /// returned; the caller compares its size and refuses it.
    pub fn color_bitmap(
        &self,
        glyph_id: u16,
        max_edge: u32,
    ) -> Result<Option<BitmapGlyph>, FontError> {
        self.strikes
            .color_glyph(glyph_id, self.num_glyphs, max_edge)
    }

    /// The passes of a `kern` table made for Apple's layout engine that
    /// is more than a list of pairs, in the order they apply. A face
    /// with these has no pairs in [`Self::kerning`].
    #[must_use]
    pub fn kern_passes(&self) -> &[KernPass<'a>] {
        &self.kern_passes
    }

    /// The passes of the face's `kerx` table.
    #[must_use]
    pub fn kerx_passes(&self) -> &[KernPass<'a>] {
        &self.kerx
    }

    /// Horizontal kerning for a glyph pair, in font design units.
    ///
    /// The value is added to the advance of `left` before `right` is placed.
    /// A face with no `kern` table, and a pair the table does not store, is 0.
    #[must_use]
    pub fn kerning(&self, left: u16, right: u16) -> i16 {
        self.kern.get(left, right)
    }

    /// Outline of one glyph, in font design units.
    pub fn outline(&self, glyph_id: u16) -> Result<Outline, FontError> {
        if glyph_id >= self.num_glyphs {
            return Err(FontError::UnknownGlyph);
        }
        match &self.outlines {
            Outlines::TrueType(source) => ttf::outline(source, glyph_id, &self.reading()),
            Outlines::OpenType(source) => {
                // The blends of a `CFF2` glyph are weighted by where the
                // face is set; at its default they are their defaults.
                let places = self
                    .variation
                    .as_ref()
                    .filter(|variation| variation.set)
                    .map_or(&[][..], |variation| &variation.places);
                otf::outline(source, glyph_id, places)
            }
            Outlines::Pictures => Err(FontError::Unsupported),
        }
    }

    /// Where point `number` of a TrueType glyph's outline is, in font
    /// design units from the glyph's origin: Apple's tables may set one
    /// glyph on another by a numbered point of each. `None` for a glyph
    /// without that point, and in a face whose outlines have no numbered
    /// points.
    #[must_use]
    pub fn point(&self, glyph_id: u16, number: u16) -> Option<(i32, i32)> {
        if glyph_id >= self.num_glyphs {
            return None;
        }
        let Outlines::TrueType(source) = &self.outlines else {
            return None;
        };
        let (x, y) = ttf::point(source, glyph_id, number, &self.reading()).ok()??;
        #[allow(clippy::cast_possible_truncation)]
        let whole = |value: f32| value.is_finite().then(|| value.round() as i32);
        Some((whole(x)?, whole(y)?))
    }

    /// Whether the face is a variable one: a design that varies along
    /// axes such as weight and width.
    #[must_use]
    pub fn is_variable(&self) -> bool {
        self.variation.is_some()
    }

    /// The axes a variable face varies along, in the face's order; none
    /// for a face that does not vary.
    #[must_use]
    pub fn axes(&self) -> Vec<Axis> {
        self.variation
            .as_ref()
            .map_or_else(Vec::new, Variation::axes)
    }

    /// The instances a variable face names, such as Bold: each a value
    /// for every axis, to hand to [`Self::set_variations`] with the tags
    /// of [`Self::axes`].
    #[must_use]
    pub fn instances(&self) -> Vec<Instance> {
        self.variation
            .as_ref()
            .map_or_else(Vec::new, Variation::instances)
    }

    /// Where along each axis the face is set, in the face's order: 0 at
    /// the default, 16,384 at an axis's far end and -16,384 at its near
    /// one, after the face's own bending of each axis. Empty for a face
    /// that does not vary.
    #[must_use]
    pub fn variations(&self) -> &[i16] {
        self.variation
            .as_ref()
            .map_or(&[], |variation| &variation.places)
    }

    /// Each axis's tag and the value the face is set to along it, in the
    /// axis's own units and the face's order: what [`Self::varied`] would
    /// be given to set another face the same. Empty for a face that does
    /// not vary.
    #[must_use]
    pub fn settings(&self) -> Vec<(Tag, f32)> {
        self.variation
            .as_ref()
            .map_or_else(Vec::new, Variation::settings)
    }

    /// Set a variable face to `settings`: an axis's tag and a value in
    /// the axis's own units, such as `(*b"wght", 700.0)`. A value past an
    /// axis's ends is taken as the end, an axis not named goes to its
    /// default, a tag the face has no axis for is passed over, and of two
    /// settings of one axis the later counts. Outlines, advances, the
    /// values of the positioning table, and the features that depend on
    /// the setting all follow, and [`Self::fingerprint`] becomes another
    /// number for every other setting. A face that does not vary is left
    /// as it is.
    pub fn set_variations(&mut self, settings: &[(Tag, f32)]) -> Result<(), FontError> {
        let Some(variation) = &mut self.variation else {
            return Ok(());
        };
        self.fingerprint = variation.set(settings)?;
        let places = &variation.places;
        if let Some(table) = &mut self.gsub {
            table.vary(places, None);
        }
        if let Some(table) = &mut self.gpos {
            table.vary(places, variation.layout_deltas());
        }
        Ok(())
    }

    /// This face set to `settings`, as [`Self::set_variations`] sets it.
    pub fn varied(&self, settings: &[(Tag, f32)]) -> Result<Font<'a>, FontError> {
        let mut face = self.clone();
        face.set_variations(settings)?;
        Ok(face)
    }

    fn from_directory(directory: Directory<'a>) -> Result<Font<'a>, FontError> {
        let head = parse_head(directory.table(b"head")?)?;
        let num_glyphs = parse_maxp(directory.table(b"maxp")?)?;
        let metrics = parse_hhea(directory.table(b"hhea")?, num_glyphs)?;
        let hmtx = Hmtx::parse(directory.table(b"hmtx")?, metrics, num_glyphs)?;
        let (cmap, coding) = parse_cmap(directory.table(b"cmap")?)?;
        let variants = variants::Variants::find(directory.table(b"cmap")?)?;
        // A kern table in a form this reader cannot apply, such as Apple's
        // version 1 tables, leaves the face without kerning. A torn one is
        // still an error.
        let kern = match directory.table(b"kern").and_then(kern::parse) {
            Ok(kerning) => kerning,
            Err(FontError::MissingTable | FontError::Unsupported) => kern::Kerning::empty(),
            Err(error) => return Err(error),
        };
        // A version 1 table with state machines, classes or moves across
        // the line is applied pass by pass and not as one list of pairs.
        // Passes that do not read are no kerning.
        let kern_passes = match directory.table(b"kern") {
            Ok(table) if passes::has_passes(table) => {
                passes::kern_passes(table).unwrap_or_default()
            }
            _ => Vec::new(),
        };
        let kern = if kern_passes.is_empty() {
            kern
        } else {
            kern::Kerning::empty()
        };
        let kerx = directory
            .table(b"kerx")
            .ok()
            .and_then(|table| passes::kerx_passes(table, directory.table(b"ankr").ok()).ok())
            .unwrap_or_default();
        // A layout table that is absent or empty is no table; a torn one
        // is still an error.
        let optional = |tag: &[u8; 4]| match directory.table(tag) {
            Ok([]) => Ok(None),
            Ok(table) => Ok(Some(table)),
            Err(FontError::MissingTable) => Ok(None),
            Err(error) => Err(error),
        };
        let gdef = optional(b"GDEF")?.map(Gdef::read).transpose()?;
        let gsub = optional(b"GSUB")?
            .map(|table| LayoutTable::read(table, 7))
            .transpose()?;
        let gpos = optional(b"GPOS")?
            .map(|table| LayoutTable::read(table, 9))
            .transpose()?;
        // A `morx` table of a version this reader does not know is no
        // table: the face then shapes without it.
        let morx = match optional(b"morx")?.map(morx::Morx::read).transpose() {
            Ok(morx) => morx,
            Err(FontError::Unsupported) => None,
            Err(error) => return Err(error),
        };
        let outlines = match directory.kind {
            // An emoji face of pictures alone carries neither outline table.
            FontKind::TrueType
                if directory.table(b"glyf") == Err(FontError::MissingTable)
                    && directory.table(b"loca") == Err(FontError::MissingTable) =>
            {
                Outlines::Pictures
            }
            FontKind::TrueType => {
                Outlines::TrueType(ttf::source(&directory, head.loca, num_glyphs)?)
            }
            FontKind::OpenType => Outlines::OpenType(otf::source(&directory)?),
        };
        let strikes = strike::Strikes::parse(&directory)?;
        let fingerprint = directory.fingerprint();
        let colr = colr::Colr::parse(&directory)?;
        let variation = Variation::read(&directory, fingerprint);
        let mut font = Font {
            kind: directory.kind,
            units_per_em: head.units_per_em,
            line: LineMetrics::read(&directory)?,
            num_glyphs,
            hmtx,
            cmap,
            coding,
            kern,
            kern_passes,
            kerx,
            gdef,
            gsub,
            gpos,
            morx,
            outlines,
            strikes,
            variants,
            fingerprint,
            colr,
            variation,
        };
        // A face written as one instance of a variable face says where
        // its axes are set, and is opened set there. A table for that
        // which does not read is no setting, and a face that cannot be
        // set stays at its default.
        if let Ok(pin) = directory.table(b"Cpin") {
            let settings = faces::pinned(pin);
            if !settings.is_empty() {
                let _unset = font.set_variations(&settings);
            }
        }
        Ok(font)
    }
}

#[derive(Clone)]
enum Outlines<'a> {
    TrueType(ttf::Source<'a>),
    OpenType(otf::Source<'a>),
    /// A TrueType face with no `glyf` and no `loca`: its glyphs are the
    /// pictures of a strike.
    Pictures,
}

impl fmt::Debug for Outlines<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TrueType(_) => formatter.write_str("TrueType"),
            Self::OpenType(_) => formatter.write_str("OpenType"),
            Self::Pictures => formatter.write_str("Pictures"),
        }
    }
}

struct Head {
    units_per_em: u16,
    loca: i16,
}

fn parse_head(table: &[u8]) -> Result<Head, FontError> {
    if table.len() < 54 {
        return Err(short(table));
    }
    if u32_at(table, 12)? != 0x5F0F_3CF5 {
        return Err(FontError::BadTable);
    }
    let units_per_em = u16_at(table, 18)?;
    if !(16..=16_384).contains(&units_per_em) {
        return Err(FontError::BadTable);
    }
    let loca = i16_at(table, 50)?;
    if loca != 0 && loca != 1 {
        return Err(FontError::BadTable);
    }
    let format = i16_at(table, 52)?;
    if format != 0 {
        return Err(FontError::Unsupported);
    }
    Ok(Head { units_per_em, loca })
}

fn parse_maxp(table: &[u8]) -> Result<u16, FontError> {
    if table.len() < 6 {
        return Err(short(table));
    }
    let version = u32_at(table, 0)?;
    if version != 0x0001_0000 && version != 0x0000_5000 {
        return Err(FontError::Unsupported);
    }
    let glyphs = u16_at(table, 4)?;
    if glyphs == 0 {
        return Err(FontError::EmptyTable);
    }
    Ok(glyphs)
}

fn parse_hhea(table: &[u8], num_glyphs: u16) -> Result<u16, FontError> {
    if table.len() < 36 {
        return Err(short(table));
    }
    let metrics = u16_at(table, 34)?;
    if metrics == 0 {
        return Err(FontError::EmptyTable);
    }
    if metrics > num_glyphs {
        return Err(FontError::BadTable);
    }
    Ok(metrics)
}

#[derive(Clone)]
struct Hmtx<'a> {
    data: &'a [u8],
    metrics: u16,
}

impl<'a> Hmtx<'a> {
    fn parse(table: &'a [u8], metrics: u16, num_glyphs: u16) -> Result<Self, FontError> {
        let long = usize::from(metrics)
            .checked_mul(4)
            .ok_or(FontError::BadTable)?;
        let bearings = usize::from(num_glyphs - metrics)
            .checked_mul(2)
            .ok_or(FontError::BadTable)?;
        let need = long.checked_add(bearings).ok_or(FontError::BadTable)?;
        if table.len() < need {
            return Err(short(table));
        }
        Ok(Self {
            data: table,
            metrics,
        })
    }

    /// How far from its origin the left edge of `glyph`'s ink is, as the
    /// table gives it: beside the advance for the glyphs that have their
    /// own, and in the list after those for the rest.
    fn bearing(&self, glyph: u16) -> Option<i16> {
        let offset = if glyph < self.metrics {
            usize::from(glyph) * 4 + 2
        } else {
            usize::from(self.metrics) * 4 + usize::from(glyph - self.metrics) * 2
        };
        i16_at(self.data, offset).ok()
    }

    fn advance(&self, glyph: u16) -> Result<u16, FontError> {
        if self.metrics == 0 {
            return Err(FontError::EmptyTable);
        }
        let index = if glyph < self.metrics {
            glyph
        } else {
            self.metrics - 1
        };
        let offset = usize::from(index)
            .checked_mul(4)
            .ok_or(FontError::BadTable)?;
        u16_at(self.data, offset)
    }
}

#[derive(Clone)]
enum Cmap<'a> {
    /// Format 0: a glyph for each of 256 byte codes.
    Bytes(&'a [u8]),
    Format4(Format4<'a>),
    Format6(Format6<'a>),
    Groups(Groups<'a>),
}

impl Cmap<'_> {
    fn glyph(&self, codepoint: u32) -> Result<Option<u16>, FontError> {
        match self {
            Self::Bytes(glyphs) => Ok(usize::try_from(codepoint)
                .ok()
                .and_then(|code| glyphs.get(code))
                .and_then(|glyph| mapped(u16::from(*glyph)))),
            Self::Format4(table) => table.glyph(codepoint),
            Self::Format6(table) => table.glyph(codepoint),
            Self::Groups(table) => table.glyph(codepoint),
        }
    }
}

#[derive(Clone)]
struct Format4<'a> {
    data: &'a [u8],
    seg_count: usize,
    end_at: usize,
    start_at: usize,
    delta_at: usize,
    range_at: usize,
}

#[derive(Clone)]
struct Format6<'a> {
    glyphs: &'a [u8],
    first: u16,
}

#[derive(Clone)]
struct Groups<'a> {
    data: &'a [u8],
    count: usize,
    /// Format 13 stores one glyph id for the whole group. Format 12 adds the offset.
    constant: bool,
}

/// What the codes of a face's character map are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coding {
    /// Unicode characters.
    Unicode,
    /// A symbol face's: its pictures are at U+F020 to U+F0FF, and are
    /// also drawn for the keys that type them.
    Symbols,
    /// The bytes of the Mac's Roman character set, which an old face may
    /// have as its only map.
    Roman,
}

/// The characters of the Mac's Roman set from byte 0x80 on, in byte order.
/// Below that the set is ASCII.
const ROMAN_HIGH: &str = "\u{C4}\u{C5}\u{C7}\u{C9}\u{D1}\u{D6}\u{DC}\u{E1}\u{E0}\u{E2}\u{E4}\u{E3}\u{E5}\u{E7}\u{E9}\u{E8}\
\u{EA}\u{EB}\u{ED}\u{EC}\u{EE}\u{EF}\u{F1}\u{F3}\u{F2}\u{F4}\u{F6}\u{F5}\u{FA}\u{F9}\u{FB}\u{FC}\
\u{2020}\u{B0}\u{A2}\u{A3}\u{A7}\u{2022}\u{B6}\u{DF}\u{AE}\u{A9}\u{2122}\u{B4}\u{A8}\u{2260}\u{C6}\u{D8}\
\u{221E}\u{B1}\u{2264}\u{2265}\u{A5}\u{B5}\u{2202}\u{2211}\u{220F}\u{3C0}\u{222B}\u{AA}\u{BA}\u{3A9}\u{E6}\u{F8}\
\u{BF}\u{A1}\u{AC}\u{221A}\u{192}\u{2248}\u{2206}\u{AB}\u{BB}\u{2026}\u{A0}\u{C0}\u{C3}\u{D5}\u{152}\u{153}\
\u{2013}\u{2014}\u{201C}\u{201D}\u{2018}\u{2019}\u{F7}\u{25CA}\u{FF}\u{178}\u{2044}\u{20AC}\u{2039}\u{203A}\u{FB01}\u{FB02}\
\u{2021}\u{B7}\u{201A}\u{201E}\u{2030}\u{C2}\u{CA}\u{C1}\u{CB}\u{C8}\u{CD}\u{CE}\u{CF}\u{CC}\u{D3}\u{D4}\
\u{F8FF}\u{D2}\u{DA}\u{DB}\u{D9}\u{131}\u{2C6}\u{2DC}\u{AF}\u{2D8}\u{2D9}\u{2DA}\u{B8}\u{2DD}\u{2DB}\u{2C7}";

/// The glyph `map` has for the character `code`, its codes being what
/// `coding` says they are.
fn coded_glyph(map: &Cmap<'_>, coding: Coding, code: u32) -> Result<Option<u16>, FontError> {
    Ok(match coding {
        Coding::Unicode => map.glyph(code)?,
        Coding::Symbols => match map.glyph(code)? {
            // A symbol face draws the key that types each picture.
            None if (0x20..=0xFF).contains(&code) => map.glyph(0xF000 + code)?,
            found => found,
        },
        Coding::Roman => match roman_byte(code) {
            Some(byte) => map.glyph(byte)?,
            None => None,
        },
    })
}

/// The byte of `code` in the Mac's Roman set, when it has one.
fn roman_byte(code: u32) -> Option<u32> {
    if code < 0x80 {
        return Some(code);
    }
    let character = char::from_u32(code)?;
    let place = ROMAN_HIGH.chars().position(|other| other == character)?;
    u32::try_from(place).ok().map(|place| place + 0x80)
}

/// The character map of a face, and what its codes are. A symbol face's
/// map is taken ahead of any other the face has, as other shapers take
/// it; then the best map of Unicode characters; and the Mac's Roman map
/// when it is all there is.
fn parse_cmap(table: &[u8]) -> Result<(Cmap<'_>, Coding), FontError> {
    if table.len() < 4 {
        return Err(short(table));
    }
    if u16_at(table, 0)? != 0 {
        return Err(FontError::Unsupported);
    }
    let records = usize::from(u16_at(table, 2)?);
    if records == 0 {
        return Err(FontError::EmptyTable);
    }
    let record_bytes = records.checked_mul(8).ok_or(FontError::BadTable)?;
    let header = bytes_at(table, 4, record_bytes)?;
    let mut chosen: Option<(u8, usize, Coding)> = None;
    for index in 0..records {
        let at = index * 8;
        let platform = u16_at(header, at)?;
        let encoding = u16_at(header, at + 2)?;
        let (coding, rank) = match (platform, encoding) {
            (3, 0) => (Coding::Symbols, 32),
            (1, 0) => (Coding::Roman, 0),
            _ if unicode_cmap(platform, encoding) => (Coding::Unicode, 8),
            _ => continue,
        };
        let offset = usize::try_from(u32_at(header, at + 4)?).map_err(|_| FontError::BadTable)?;
        let format = u16_at(table.get(offset..).ok_or(FontError::Truncated)?, 0)?;
        let Some(score) = cmap_score(format) else {
            continue;
        };
        let score = score + rank;
        if chosen.as_ref().is_some_and(|(best, _, _)| *best >= score) {
            continue;
        }
        chosen = Some((score, offset, coding));
    }
    let Some((_, offset, coding)) = chosen else {
        return Err(FontError::Unsupported);
    };
    let subtable = table.get(offset..).ok_or(FontError::Truncated)?;
    if subtable.len() < 2 {
        return Err(FontError::Truncated);
    }
    let map = match u16_at(subtable, 0)? {
        0 => Cmap::Bytes(bytes_at(subtable, 6, 256)?),
        4 => Cmap::Format4(parse_format4(subtable)?),
        6 => Cmap::Format6(parse_format6(subtable)?),
        12 => Cmap::Groups(parse_groups(subtable, false)?),
        13 => Cmap::Groups(parse_groups(subtable, true)?),
        _ => return Err(FontError::Unsupported),
    };
    Ok((map, coding))
}

fn unicode_cmap(platform: u16, encoding: u16) -> bool {
    matches!(
        (platform, encoding),
        (0, 0 | 1 | 2 | 3 | 4 | 6) | (3, 1 | 10)
    )
}

fn cmap_score(format: u16) -> Option<u8> {
    match format {
        12 => Some(5),
        13 => Some(4),
        4 => Some(3),
        0 => Some(1),
        6 => Some(1),
        _ => None,
    }
}

fn parse_format4(subtable: &[u8]) -> Result<Format4<'_>, FontError> {
    if subtable.len() < 14 {
        return Err(FontError::Truncated);
    }
    let length = usize::from(u16_at(subtable, 2)?);
    let data = bytes_at(subtable, 0, length)?;
    let seg_count_x2 = u16_at(data, 6)?;
    if !seg_count_x2.is_multiple_of(2) {
        return Err(FontError::BadTable);
    }
    let seg_count = usize::from(seg_count_x2 / 2);
    if seg_count == 0 {
        return Err(FontError::EmptyTable);
    }
    let covered = seg_count
        .checked_mul(8)
        .and_then(|arrays| arrays.checked_add(16))
        .ok_or(FontError::BadTable)?;
    if data.len() < covered {
        return Err(FontError::Truncated);
    }
    let end_at = 14;
    let start_at = end_at + seg_count * 2 + 2;
    let delta_at = start_at + seg_count * 2;
    let range_at = delta_at + seg_count * 2;
    let mut previous_end = 0u16;
    for index in 0..seg_count {
        let end = u16_at(data, end_at + index * 2)?;
        if index > 0 && end < previous_end {
            return Err(FontError::BadTable);
        }
        let start = u16_at(data, start_at + index * 2)?;
        if start > end {
            return Err(FontError::BadTable);
        }
        previous_end = end;
    }
    Ok(Format4 {
        data,
        seg_count,
        end_at,
        start_at,
        delta_at,
        range_at,
    })
}

impl Format4<'_> {
    fn glyph(&self, codepoint: u32) -> Result<Option<u16>, FontError> {
        let Ok(code) = u16::try_from(codepoint) else {
            return Ok(None);
        };
        let Some(index) = self.segment(code)? else {
            return Ok(None);
        };
        let start = u16_at(self.data, self.start_at + index * 2)?;
        if code < start {
            return Ok(None);
        }
        let delta = i16_at(self.data, self.delta_at + index * 2)?;
        let range = u16_at(self.data, self.range_at + index * 2)?;
        if range == 0 {
            return Ok(mapped(add_delta(code, delta)));
        }
        let slot = self.range_at + index * 2;
        let within = usize::from(code - start)
            .checked_mul(2)
            .ok_or(FontError::BadTable)?;
        let glyph_at = slot
            .checked_add(usize::from(range))
            .and_then(|at| at.checked_add(within))
            .ok_or(FontError::BadTable)?;
        let glyph = u16_at(self.data, glyph_at)?;
        if glyph == 0 {
            return Ok(None);
        }
        Ok(mapped(add_delta(glyph, delta)))
    }

    fn segment(&self, code: u16) -> Result<Option<usize>, FontError> {
        let mut low = 0;
        let mut high = self.seg_count;
        while low < high {
            let mid = low + (high - low) / 2;
            let end = u16_at(self.data, self.end_at + mid * 2)?;
            if end < code {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        if low == self.seg_count {
            Ok(None)
        } else {
            Ok(Some(low))
        }
    }
}

fn parse_format6(subtable: &[u8]) -> Result<Format6<'_>, FontError> {
    if subtable.len() < 10 {
        return Err(FontError::Truncated);
    }
    let length = usize::from(u16_at(subtable, 2)?);
    let data = bytes_at(subtable, 0, length)?;
    let first = u16_at(data, 6)?;
    let count = usize::from(u16_at(data, 8)?);
    if count == 0 {
        return Err(FontError::EmptyTable);
    }
    let glyphs = bytes_at(data, 10, count.checked_mul(2).ok_or(FontError::BadTable)?)?;
    Ok(Format6 { glyphs, first })
}

impl Format6<'_> {
    fn glyph(&self, codepoint: u32) -> Result<Option<u16>, FontError> {
        let Ok(code) = u16::try_from(codepoint) else {
            return Ok(None);
        };
        let count = self.glyphs.len() / 2;
        let Some(index) = usize::from(code).checked_sub(usize::from(self.first)) else {
            return Ok(None);
        };
        if index >= count {
            return Ok(None);
        }
        Ok(mapped(u16_at(self.glyphs, index * 2)?))
    }
}

fn parse_groups(subtable: &[u8], constant: bool) -> Result<Groups<'_>, FontError> {
    if subtable.len() < 16 {
        return Err(FontError::Truncated);
    }
    let length = usize::try_from(u32_at(subtable, 4)?).map_err(|_| FontError::BadTable)?;
    let data = bytes_at(subtable, 0, length)?;
    let count = usize::try_from(u32_at(data, 12)?).map_err(|_| FontError::BadTable)?;
    if count == 0 {
        return Err(FontError::EmptyTable);
    }
    let bytes = count.checked_mul(12).ok_or(FontError::BadTable)?;
    let groups = bytes_at(data, 16, bytes)?;
    let mut previous_end = 0u32;
    for index in 0..count {
        let start = u32_at(groups, index * 12)?;
        let end = u32_at(groups, index * 12 + 4)?;
        if start > end || (index > 0 && start <= previous_end) {
            return Err(FontError::BadTable);
        }
        previous_end = end;
    }
    Ok(Groups {
        data: groups,
        count,
        constant,
    })
}

impl Groups<'_> {
    fn glyph(&self, codepoint: u32) -> Result<Option<u16>, FontError> {
        let mut low = 0;
        let mut high = self.count;
        while low < high {
            let mid = low + (high - low) / 2;
            let at = mid * 12;
            let start = u32_at(self.data, at)?;
            if codepoint < start {
                high = mid;
                continue;
            }
            let end = u32_at(self.data, at + 4)?;
            if codepoint > end {
                low = mid + 1;
                continue;
            }
            let start_glyph = u32_at(self.data, at + 8)?;
            let glyph = if self.constant {
                start_glyph
            } else {
                start_glyph
                    .checked_add(codepoint - start)
                    .ok_or(FontError::BadTable)?
            };
            let Ok(glyph) = u16::try_from(glyph) else {
                return Err(FontError::BadTable);
            };
            return Ok(mapped(glyph));
        }
        Ok(None)
    }
}

fn mapped(glyph: u16) -> Option<u16> {
    if glyph == 0 { None } else { Some(glyph) }
}

fn add_delta(value: u16, delta: i16) -> u16 {
    let sum = i32::from(value) + i32::from(delta);
    let wrapped = sum.rem_euclid(65_536);
    u16::try_from(wrapped).unwrap_or(0)
}

struct Table {
    tag: [u8; 4],
    offset: u32,
    length: u32,
}

pub(crate) struct Directory<'a> {
    data: &'a [u8],
    kind: FontKind,
    tables: Vec<Table>,
    /// Where the table records start in `data`.
    records_at: usize,
}

impl<'a> Directory<'a> {
    fn parse(bytes: &'a [u8], at: usize) -> Result<Self, FontError> {
        let header = bytes.get(at..).ok_or(FontError::Truncated)?;
        if header.len() < 12 {
            return Err(FontError::Truncated);
        }
        let version = u32_at(header, 0)?;
        let kind = match version {
            0x0001_0000 | 0x7472_7565 => FontKind::TrueType,
            0x4F54_544F => FontKind::OpenType,
            _ => return Err(FontError::Unsupported),
        };
        let count = usize::from(u16_at(header, 4)?);
        if count == 0 {
            return Err(FontError::EmptyTable);
        }
        // A face carries a few dozen tables. A larger count is refused before
        // the directory is allocated.
        if count > 256 {
            return Err(FontError::BadTable);
        }
        let records = bytes_at(header, 12, count * 16)?;
        let mut tables = Vec::with_capacity(count);
        let mut previous: Option<[u8; 4]> = None;
        for index in 0..count {
            let at = index * 16;
            let mut tag = [0; 4];
            tag.copy_from_slice(&records[at..at + 4]);
            if previous.is_some_and(|prior| prior >= tag) {
                return Err(FontError::BadTable);
            }
            previous = Some(tag);
            let offset = u32_at(records, at + 8)?;
            let length = u32_at(records, at + 12)?;
            let end = offset.checked_add(length).ok_or(FontError::BadTable)?;
            if usize::try_from(end).map_err(|_| FontError::BadTable)? > bytes.len() {
                return Err(FontError::Truncated);
            }
            tables.push(Table {
                tag,
                offset,
                length,
            });
        }
        Ok(Self {
            data: bytes,
            kind,
            tables,
            records_at: at + 12,
        })
    }

    pub(crate) fn kind(&self) -> FontKind {
        self.kind
    }

    /// A hash of what the face holds: each table's name, checksum and
    /// length, and the start and end of its bytes. Where a table sits in
    /// the file is left out, so a face copied out of a collection has the
    /// fingerprint of the face inside it.
    fn fingerprint(&self) -> u64 {
        /// Bytes hashed from each end of a table.
        const EDGE: usize = 512;
        // FNV-1a, 64 bits.
        let mut hash = 0xCBF2_9CE4_8422_2325_u64;
        let mut mix = |bytes: &[u8]| {
            for byte in bytes {
                hash ^= u64::from(*byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        for (slot, table) in self.tables.iter().enumerate() {
            mix(&table.tag);
            mix(&table.length.to_be_bytes());
            // The checksum is the four bytes after the tag in the record.
            let record = self.records_at + slot * 16;
            if let Some(checksum) = self.data.get(record + 4..record + 8) {
                mix(checksum);
            }
            let (Ok(start), Ok(length)) =
                (usize::try_from(table.offset), usize::try_from(table.length))
            else {
                continue;
            };
            let Some(bytes) = start
                .checked_add(length)
                .and_then(|end| self.data.get(start..end))
            else {
                continue;
            };
            if bytes.len() <= 2 * EDGE {
                mix(bytes);
            } else {
                mix(&bytes[..EDGE]);
                mix(&bytes[bytes.len() - EDGE..]);
            }
        }
        hash
    }

    pub(crate) fn table(&self, tag: &[u8; 4]) -> Result<&'a [u8], FontError> {
        let mut low = 0;
        let mut high = self.tables.len();
        while low < high {
            let mid = low + (high - low) / 2;
            match self.tables[mid].tag.cmp(tag) {
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid,
                Ordering::Equal => {
                    let record = &self.tables[mid];
                    let offset = usize::try_from(record.offset).map_err(|_| FontError::BadTable)?;
                    let length = usize::try_from(record.length).map_err(|_| FontError::BadTable)?;
                    return bytes_at(self.data, offset, length);
                }
            }
        }
        Err(FontError::MissingTable)
    }
}

pub(crate) fn bytes_at(data: &[u8], offset: usize, len: usize) -> Result<&[u8], FontError> {
    let end = offset.checked_add(len).ok_or(FontError::BadTable)?;
    data.get(offset..end).ok_or(FontError::Truncated)
}

pub(crate) fn u16_at(data: &[u8], offset: usize) -> Result<u16, FontError> {
    let bytes = bytes_at(data, offset, 2)?;
    Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn i16_at(data: &[u8], offset: usize) -> Result<i16, FontError> {
    let bytes = bytes_at(data, offset, 2)?;
    Ok(i16::from_be_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn u32_at(data: &[u8], offset: usize) -> Result<u32, FontError> {
    let bytes = bytes_at(data, offset, 4)?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn short(table: &[u8]) -> FontError {
    if table.is_empty() {
        FontError::EmptyTable
    } else {
        FontError::Truncated
    }
}

#[cfg(test)]
mod tests {
    use super::{FontError, FontKind, Segment, read, read_collection, u16_at, u32_at};

    const SAMPLE_TTF: &[u8] = include_bytes!("../fixtures/sample.ttf");
    const SAMPLE_OTF: &[u8] = include_bytes!("../fixtures/sample.otf");
    const SAMPLE_TTC: &[u8] = include_bytes!("../fixtures/sample.ttc");
    const NO_OUTLINE: &[u8] = include_bytes!("../fixtures/no-outline.otf");

    #[test]
    fn advances_for_a_string_come_from_the_fixture() {
        let font = read(SAMPLE_TTF).expect("fixture");
        assert_eq!(font.kind(), FontKind::TrueType);
        assert_eq!(font.units_per_em(), 1000);
        assert_eq!(font.glyph_count(), 10);
        let advances = font.advances("AB").expect("advances");
        assert_eq!(advances.len(), 2);
        assert_eq!(advances[0].character, 'A');
        assert_eq!(advances[0].glyph_id, 2);
        assert_eq!(advances[0].units, 600);
        assert_eq!(advances[1].character, 'B');
        assert_eq!(advances[1].glyph_id, 3);
        assert_eq!(advances[1].units, 700);
        let spaced = font.advances("A B").expect("space");
        assert_eq!(
            spaced.iter().map(|item| item.units).collect::<Vec<_>>(),
            vec![600, 250, 700]
        );
        assert!(font.advances("").expect("empty").is_empty());
    }

    #[test]
    fn a_long_run_returns_one_advance_per_character() {
        let font = read(SAMPLE_TTF).expect("fixture");
        let text = "A".repeat(4_096);
        let advances = font.advances(&text).expect("advances");
        assert_eq!(advances.len(), 4_096);
        assert!(
            advances
                .iter()
                .all(|item| item.units == 600 && item.glyph_id == 2)
        );
    }

    #[test]
    fn a_missing_character_has_no_glyph_id_and_the_font_still_has_glyph_zero() {
        let font = read(SAMPLE_TTF).expect("fixture");
        assert!(font.has_outlines());
        assert_eq!(font.glyph_id('A').expect("map"), Some(2));
        assert_eq!(font.glyph_id('Z').expect("map"), None);
        assert_eq!(font.glyph_id('😀').expect("map"), None);
        assert_eq!(font.missing_glyph(), 0);
        assert_eq!(font.advance(0).expect("notdef"), 500);
        assert_eq!(font.advance(2).expect("A"), 600);
        assert_eq!(font.advance(10), Err(FontError::UnknownGlyph));
        let missing = font.missing_outline().expect("notdef outline");
        assert_eq!(missing, font.outline(0).expect("glyph 0"));
        assert!(missing.contours.is_empty());
        assert_eq!(font.kerning(2, 2), 0);
        assert_eq!(
            font.advances("Z"),
            Err(FontError::MissingGlyph { character: 'Z' })
        );
    }

    #[test]
    fn kerning_pairs_come_from_the_file() {
        let font = read(SAMPLE_TTF).expect("fixture");
        let pair = [0, 2, 0, 3, 0xff, 0xb0];
        assert!(
            SAMPLE_TTF.windows(pair.len()).any(|window| window == pair),
            "the fixture stores the pair"
        );
        assert_eq!(font.kerning(2, 3), -80);
        assert_eq!(font.kerning(3, 2), 40);
        assert_eq!(font.kerning(2, 2), 0);
        assert_eq!(font.advance(2).expect("A"), 600);
        assert_eq!(font.advance(3).expect("B"), 700);

        let mut shifted = SAMPLE_TTF.to_vec();
        let at = shifted
            .windows(pair.len())
            .position(|window| window == pair)
            .expect("pair");
        shifted[at + 4] = 0;
        shifted[at + 5] = 10;
        let changed = read(&shifted).expect("edited pair");
        assert_eq!(changed.kerning(2, 3), 10);

        let mut hostile = SAMPLE_TTF.to_vec();
        let kern_at = table_offset(&hostile, b"kern");
        hostile[kern_at + 10] = 0x01;
        hostile[kern_at + 11] = 0xF4;
        assert!(matches!(read(&hostile), Err(FontError::Truncated)));

        // Apple's version 1 kern table: the face reads, without kerning.
        let mut apple = SAMPLE_TTF.to_vec();
        apple[kern_at..kern_at + 4].copy_from_slice(&[0, 1, 0, 0]);
        let unkerned = read(&apple).expect("face without kerning");
        assert_eq!(unkerned.kerning(2, 3), 0);
        assert_eq!(unkerned.advance(3).expect("B"), 700);

        let otf = read(SAMPLE_OTF).expect("otf");
        assert_eq!(otf.kerning(2, 3), -80);
        assert_eq!(otf.kerning(3, 2), 40);
        let collection = read_collection(SAMPLE_TTC, 0).expect("face");
        assert_eq!(collection.kerning(2, 3), 0);
    }

    fn table_offset(bytes: &[u8], tag: &[u8; 4]) -> usize {
        let count = usize::from(u16::from_be_bytes([bytes[4], bytes[5]]));
        for index in 0..count {
            let at = 12 + index * 16;
            if &bytes[at..at + 4] == tag {
                return usize::try_from(u32::from_be_bytes([
                    bytes[at + 8],
                    bytes[at + 9],
                    bytes[at + 10],
                    bytes[at + 11],
                ]))
                .expect("offset");
            }
        }
        panic!("missing {tag:?}");
    }

    #[test]
    fn a_fingerprint_tells_faces_apart_and_knows_a_copy() {
        let sample = read(SAMPLE_TTF).expect("ttf").fingerprint();
        // The same data elsewhere in memory is the same face.
        let moved = SAMPLE_TTF.to_vec();
        assert_eq!(sample, read(&moved).expect("copy").fingerprint());
        assert_ne!(sample, read(SAMPLE_OTF).expect("otf").fingerprint());
        // The two faces of a collection differ, and a face copied out of
        // it is the face inside it.
        let first = read_collection(SAMPLE_TTC, 0).expect("first").fingerprint();
        let second = read_collection(SAMPLE_TTC, 1)
            .expect("second")
            .fingerprint();
        assert_ne!(first, second);
        let copied = crate::single_face(SAMPLE_TTC, 1).expect("copied");
        assert_eq!(read(&copied).expect("face").fingerprint(), second);
        // One changed byte inside a table changes it.
        let mut edited = SAMPLE_TTF.to_vec();
        let at = table_offset(&edited, b"hmtx");
        edited[at + 1] ^= 1;
        assert_ne!(read(&edited).expect("edited").fingerprint(), sample);
    }

    #[test]
    fn a_face_of_pictures_alone_opens_without_its_outline_tables() {
        let bytes = crate::fixture_color::pictures_only();
        let font = read(&bytes).expect("pictures");
        assert_eq!(font.kind(), FontKind::TrueType);
        assert!(!font.has_outlines());
        assert!(font.has_color_strike());
        assert_eq!(font.outline(1), Err(FontError::Unsupported));
        let picture = font.color_bitmap(1, 256).expect("strike").expect("picture");
        assert_eq!((picture.width, picture.height), (2, 2));
        // One outline table without the other is still a broken face.
        let mut half = crate::fixture_color::cbdt();
        let at = (0..usize::from(u16::from_be_bytes([half[4], half[5]])))
            .map(|record| 12 + record * 16)
            .find(|at| &half[*at..*at + 4] == b"loca")
            .expect("loca");
        half[at..at + 4].copy_from_slice(b"lock");
        assert_eq!(read(&half).err(), Some(FontError::MissingTable));
    }

    #[test]
    fn a_face_without_outlines_still_opens() {
        let font = read(NO_OUTLINE).expect("cff2");
        assert_eq!(font.kind(), FontKind::OpenType);
        assert!(!font.has_outlines());
        assert_eq!(font.glyph_count(), 1);
        assert_eq!(font.advance(font.missing_glyph()).expect("advance"), 500);
        assert_eq!(font.glyph_id('A').expect("map"), None);
        assert_eq!(font.missing_outline(), Err(FontError::Unsupported));
        assert_eq!(font.outline(0), Err(FontError::Unsupported));
    }

    #[test]
    fn a_missing_glyph_is_an_error() {
        let font = read(SAMPLE_TTF).expect("fixture");
        assert_eq!(
            font.advances("Z"),
            Err(FontError::MissingGlyph { character: 'Z' })
        );
        assert_eq!(
            font.advances("C"),
            Err(FontError::MissingGlyph { character: 'C' })
        );
        assert_eq!(
            font.advances("AB!"),
            Err(FontError::MissingGlyph { character: '!' })
        );
        assert_eq!(
            font.advances("😀"),
            Err(FontError::MissingGlyph { character: '😀' })
        );
    }

    #[test]
    fn an_empty_table_directory_is_an_error() {
        let mut bytes = vec![0, 1, 0, 0];
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        assert_eq!(read(&bytes).expect_err("empty"), FontError::EmptyTable);
    }

    #[test]
    fn a_required_table_with_no_bytes_is_empty() {
        let bytes = directory_with_head(0, &[]);
        assert_eq!(read(&bytes).expect_err("empty"), FontError::EmptyTable);
    }

    #[test]
    fn a_truncated_file_is_an_error() {
        assert_eq!(
            read(&[0, 1, 0, 0]).expect_err("short"),
            FontError::Truncated
        );
        assert_eq!(read(&[]).expect_err("empty"), FontError::Truncated);
        let mut short = vec![0, 1, 0, 0, 0, 1, 0, 16, 0, 0, 0, 0];
        short.extend_from_slice(b"head");
        assert_eq!(read(&short).expect_err("record"), FontError::Truncated);
        let past_end = directory_with_head(54, &[]);
        assert_eq!(read(&past_end).expect_err("length"), FontError::Truncated);
    }

    #[test]
    fn a_table_offset_that_wraps_is_rejected() {
        let mut bytes = directory_with_head(1, &[0; 32]);
        let length_at = 12 + 12;
        bytes[length_at..length_at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        let offset_at = 12 + 8;
        bytes[offset_at..offset_at + 4].copy_from_slice(&1u32.to_be_bytes());
        assert_eq!(read(&bytes).expect_err("wrap"), FontError::BadTable);
    }

    #[test]
    fn too_many_tables_are_rejected_without_allocating_them() {
        let mut bytes = vec![0, 1, 0, 0];
        bytes.extend_from_slice(&10_000u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        assert_eq!(read(&bytes).expect_err("wrap"), FontError::BadTable);
    }

    #[test]
    fn format4_uses_the_glyph_id_array_and_wraps_the_delta() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&4u16.to_be_bytes());
        bytes.extend_from_slice(&36u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&4u16.to_be_bytes());
        bytes.extend_from_slice(&4u16.to_be_bytes());
        bytes.extend_from_slice(&1u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0x0042u16.to_be_bytes());
        bytes.extend_from_slice(&0xffffu16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&0x0041u16.to_be_bytes());
        bytes.extend_from_slice(&0xffffu16.to_be_bytes());
        bytes.extend_from_slice(&0i16.to_be_bytes());
        bytes.extend_from_slice(&1i16.to_be_bytes());
        bytes.extend_from_slice(&4u16.to_be_bytes());
        bytes.extend_from_slice(&0u16.to_be_bytes());
        bytes.extend_from_slice(&2u16.to_be_bytes());
        bytes.extend_from_slice(&3u16.to_be_bytes());
        let table = super::parse_format4(&bytes).expect("format 4");
        assert_eq!(table.glyph(u32::from('A')).expect("A"), Some(2));
        assert_eq!(table.glyph(u32::from('B')).expect("B"), Some(3));
        assert_eq!(table.glyph(u32::from('C')).expect("C"), None);
        assert_eq!(table.glyph(0x40).expect("hole"), None);

        let mut delta = Vec::new();
        delta.extend_from_slice(&4u16.to_be_bytes());
        delta.extend_from_slice(&32u16.to_be_bytes());
        delta.extend_from_slice(&0u16.to_be_bytes());
        delta.extend_from_slice(&4u16.to_be_bytes());
        delta.extend_from_slice(&4u16.to_be_bytes());
        delta.extend_from_slice(&1u16.to_be_bytes());
        delta.extend_from_slice(&0u16.to_be_bytes());
        delta.extend_from_slice(&65u16.to_be_bytes());
        delta.extend_from_slice(&0xffffu16.to_be_bytes());
        delta.extend_from_slice(&0u16.to_be_bytes());
        delta.extend_from_slice(&65u16.to_be_bytes());
        delta.extend_from_slice(&0xffffu16.to_be_bytes());
        delta.extend_from_slice(&(-64i16).to_be_bytes());
        delta.extend_from_slice(&1i16.to_be_bytes());
        delta.extend_from_slice(&0u16.to_be_bytes());
        delta.extend_from_slice(&0u16.to_be_bytes());
        let table = super::parse_format4(&delta).expect("delta");
        assert_eq!(table.glyph(65).expect("delta"), Some(1));
        assert_eq!(table.glyph(0xffff).expect("missing"), None);
    }

    #[test]
    fn the_last_horizontal_metric_covers_later_glyphs() {
        let data = [0x01, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let hmtx = super::Hmtx::parse(&data, 1, 3).expect("hmtx");
        assert_eq!(hmtx.advance(0).expect("first"), 400);
        assert_eq!(hmtx.advance(2).expect("shared"), 400);
        assert!(matches!(
            super::Hmtx::parse(&[], 1, 1),
            Err(FontError::EmptyTable)
        ));
    }

    #[test]
    fn truetype_outlines_keep_lines_quads_and_components() {
        let font = read(SAMPLE_TTF).expect("fixture");
        let letter = font.outline(2).expect("A");
        assert_eq!(letter.contours.len(), 1);
        assert_eq!(letter.contours[0].x, 100.0);
        assert_eq!(letter.contours[0].y, 0.0);
        assert_eq!(
            letter.contours[0].segments,
            vec![
                Segment::Line { x: 500.0, y: 0.0 },
                Segment::Line { x: 500.0, y: 800.0 },
                Segment::Line { x: 100.0, y: 800.0 },
                Segment::Line { x: 100.0, y: 0.0 },
            ]
        );
        assert!(font.outline(1).expect("space").contours.is_empty());

        let curve = font.outline(6).expect("quad");
        assert_eq!(
            curve.contours[0].segments,
            vec![
                Segment::Quad {
                    cx: 100.0,
                    cy: 200.0,
                    x: 200.0,
                    y: 0.0,
                },
                Segment::Line { x: 0.0, y: 0.0 },
            ]
        );

        let bow = font.outline(7).expect("bow");
        assert_eq!(
            bow.contours[0].segments,
            vec![
                Segment::Quad {
                    cx: 0.0,
                    cy: 100.0,
                    x: 50.0,
                    y: 100.0,
                },
                Segment::Quad {
                    cx: 100.0,
                    cy: 100.0,
                    x: 100.0,
                    y: 0.0,
                },
                Segment::Line { x: 0.0, y: 0.0 },
            ]
        );

        let wave = font.outline(8).expect("wave");
        assert_eq!(wave.contours[0].x, 0.0);
        assert_eq!(wave.contours[0].y, 50.0);
        assert_eq!(
            wave.contours[0].segments,
            vec![
                Segment::Quad {
                    cx: 0.0,
                    cy: 100.0,
                    x: 50.0,
                    y: 100.0,
                },
                Segment::Quad {
                    cx: 100.0,
                    cy: 100.0,
                    x: 100.0,
                    y: 50.0,
                },
                Segment::Quad {
                    cx: 100.0,
                    cy: 0.0,
                    x: 50.0,
                    y: 0.0,
                },
                Segment::Quad {
                    cx: 0.0,
                    cy: 0.0,
                    x: 0.0,
                    y: 50.0,
                },
            ]
        );

        let shifted = font.outline(4).expect("component");
        assert_eq!(shifted.contours[0].x, 110.0);
        assert_eq!(shifted.contours[0].y, 20.0);
        assert_eq!(
            shifted.contours[0].segments[0],
            Segment::Line { x: 510.0, y: 20.0 }
        );

        let half = font.outline(5).expect("scaled");
        assert_eq!(half.contours[0].x, 50.0);
        assert_eq!(half.contours[0].y, 0.0);
        assert_eq!(
            half.contours[0].segments[1],
            Segment::Line { x: 250.0, y: 400.0 }
        );
        let matched = font.outline(9).expect("matched component");
        assert_eq!(matched.contours.len(), 2);
        assert_eq!(matched.contours[1].x, -300.0);
        assert_eq!(matched.contours[1].y, 0.0);
        assert_eq!(font.outline(10), Err(FontError::UnknownGlyph));
    }

    #[test]
    fn opentype_advances_and_cubic_outlines_come_from_the_fixture() {
        let font = read(SAMPLE_OTF).expect("fixture");
        assert_eq!(font.kind(), FontKind::OpenType);
        let advances = font.advances("AB").expect("advances");
        assert_eq!(advances[0].units, 640);
        assert_eq!(advances[0].glyph_id, 2);
        assert_eq!(advances[1].units, 740);
        assert_eq!(advances[1].glyph_id, 3);
        assert_eq!(
            font.advances("Q"),
            Err(FontError::MissingGlyph { character: 'Q' })
        );
        let letter = font.outline(2).expect("A");
        assert_eq!(letter.contours.len(), 1);
        assert_eq!(letter.contours[0].x, 100.0);
        assert_eq!(letter.contours[0].y, 0.0);
        assert_eq!(
            letter.contours[0].segments,
            vec![
                Segment::Line { x: 500.0, y: 0.0 },
                Segment::Line { x: 500.0, y: 800.0 },
                Segment::Line { x: 100.0, y: 800.0 },
                Segment::Line { x: 100.0, y: 0.0 },
            ]
        );
        assert!(font.outline(1).expect("space").contours.is_empty());
    }

    #[test]
    fn a_collection_index_resolves_one_face() {
        assert_eq!(
            read(SAMPLE_TTC).expect_err("collection"),
            FontError::Collection
        );
        let first = read_collection(SAMPLE_TTC, 0).expect("face 0");
        let second = read_collection(SAMPLE_TTC, 1).expect("face 1");
        assert_eq!(first.advances("A").expect("A")[0].units, 600);
        assert_eq!(second.advances("A").expect("A")[0].units, 800);
        assert_eq!(second.advances("B").expect("B")[0].units, 900);
        assert_eq!(
            read_collection(SAMPLE_TTC, 2).expect_err("index"),
            FontError::CollectionIndex { index: 2, count: 2 }
        );
        assert_eq!(
            read_collection(SAMPLE_TTF, 0).expect_err("not a collection"),
            FontError::BadTable
        );
        assert_eq!(
            read_collection(b"ttcf", 0).expect_err("short"),
            FontError::Truncated
        );
    }

    fn directory_with_head(length: u32, body: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0, 1, 0, 0, 0, 1, 0, 16, 0, 0, 0, 0];
        bytes.extend_from_slice(b"head");
        bytes.extend_from_slice(&0u32.to_be_bytes());
        let offset = u32::try_from(bytes.len() + 8).expect("offset");
        bytes.extend_from_slice(&offset.to_be_bytes());
        bytes.extend_from_slice(&length.to_be_bytes());
        bytes.extend_from_slice(body);
        let _ = (u16_at(&bytes, 0), u32_at(&bytes, 0));
        bytes
    }
}
