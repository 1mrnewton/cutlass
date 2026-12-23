//! Text runs: glyph positions, line layout, and a picture sampled from a
//! glyph atlas.
//!
//! A title's outline, shadow, and background are drawn with its letters.
//! Rich-text commands are not implemented here. [`paint_glyphs`] draws
//! glyphs a caption sampler has already placed.

#![forbid(unsafe_code)]

mod atlas;
mod bidi;
mod cache;
mod curve;
mod even;
mod faces;
mod gradient;
mod layout;
mod linebreak;
mod mesh;
mod outline;
mod paint;
mod richtext;
mod script;
mod shape;
mod shaper;
mod source;
mod streak;
mod style;
mod unicode;

pub use atlas::{Atlas, AtlasRoute, GlyphImage, paint_bytes, route};
pub use bidi::{
    cluster_length, has_right_to_left, is_attached, is_right_to_left, line_order, line_orders,
    mirrored, of_right_to_left_script,
};
pub use cache::TextCache;
pub use faces::{FaceSource, MAX_FALLBACK_FACES, NoFaces, StyledFace};
pub use layout::{
    Alignment, Layout, Line, PlacedGlyph, layout, layout_cached, layout_text, layout_with,
};
pub use linebreak::{LINE_BREAK_WORDS, WordLists};
pub use mesh::{GlyphRecord, TextMesh, build, build_text};
pub use outline::{TextOutlines, text_outlines};
pub use paint::{DrawnGlyph, paint_glyphs};
pub use script::script_tag;
pub use shape::{MAX_CHARS, Paragraph, Shaped, ShapedGlyph, shape, shape_text};
pub use source::{Caret, GlyphLook, TextSource, text_caret, text_fill};
pub use streak::{Streak, streaked};
pub use unicode::unicode_version;

use std::error::Error;
use std::fmt;

use cutlass_font::FontError;

/// Why a text run could not be shaped or drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextError {
    /// The font file could not be read, or a glyph id is not in the face.
    Font(FontError),
    /// The material is marked as rich text and its content does not read as
    /// rich text.
    RichTextCommands,
    /// Typesetting is not the horizontal run this pass lays out.
    Typesetting,
    /// Alignment is not left, center, or right.
    Alignment,
    /// Size, spacing, or width is not a usable number.
    Measure,
    /// The string, the pen, the atlas cell, or the picture is past a limit.
    Limit,
    /// The face has no outlines and no bitmap strike.
    MissingStrike,
    /// `text_color` is not empty and not a 6- or 8-digit hex color.
    Color,
}

impl fmt::Display for TextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Font(error) => write!(formatter, "{error}"),
            Self::RichTextCommands => formatter.write_str("rich text content does not read"),
            Self::Typesetting => formatter.write_str("vertical text is not laid out"),
            Self::Alignment => formatter.write_str("text alignment is not left, center, or right"),
            Self::Measure => formatter.write_str("text size, spacing, or width is not usable"),
            Self::Limit => formatter.write_str("text is past the limit"),
            Self::MissingStrike => formatter.write_str("font has no bitmap strike"),
            Self::Color => formatter.write_str("text color is not a hex color"),
        }
    }
}

impl Error for TextError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Font(error) => Some(error),
            Self::RichTextCommands
            | Self::Typesetting
            | Self::Alignment
            | Self::Measure
            | Self::Limit
            | Self::MissingStrike
            | Self::Color => None,
        }
    }
}
