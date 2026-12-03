//! AI remove: something taken out of a video clip and filled with what
//! should be behind it, on every frame.
//!
//! A clip's removal is a `removal` record in the draft's `common_mask`
//! pool that the clip lists among its extra materials, as Remove BG's
//! matting is. It holds only settings:
//!
//! - `picks` say what to remove, exactly as Custom removal's picks say
//!   what to keep: clicks and brush strokes on frames of the clip's file,
//!   in unit coordinates, followed through the clip by the same model.
//! - `grow` widens the hole by up to [`GROW_REACH`] of the short side, so
//!   the object's soft edge and shadow go with it, 0 to 1.
//!
//! The filled frames are made once by a job and kept in the project
//! folder, where eval finds them by the clip's file, stretch and these
//! settings, and the clip draws from them in preview and export alike.
//! Until they are there the clip draws its own file.

use cutlass_model::{Draft, MaterialRef, Segment};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::matting::{MAX_PICKS, Pick, fnv1a, min_filter};

/// The material `type` of a clip's removal.
pub const REMOVAL: &str = "removal";

/// The most the hole grows, as a share of the picture's short side.
pub const GROW_REACH: f64 = 0.03;

/// The grow a new removal starts with: about 16 pixels at 1080p, enough
/// that stray hair and a soft edge left by the follower do not seed the
/// fill.
pub const DEFAULT_GROW: f64 = 0.5;

fn default_grow() -> f64 {
    DEFAULT_GROW
}

/// One clip's AI remove settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Removal {
    /// What to remove, in source time order.
    #[serde(default)]
    pub picks: Vec<Pick>,
    /// How far the hole grows, 0 to 1.
    #[serde(default = "default_grow")]
    pub grow: f64,
}

impl Default for Removal {
    fn default() -> Self {
        Self {
            picks: Vec::new(),
            grow: DEFAULT_GROW,
        }
    }
}

impl Removal {
    /// Every value in range and every pick whole, in time order.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        (0.0..=1.0).contains(&self.grow)
            && self.picks.len() <= MAX_PICKS
            && self.picks.iter().all(Pick::is_valid)
            && self
                .picks
                .windows(2)
                .all(|pair| pair[0].frame < pair[1].frame)
    }

    /// Whether anything is picked to remove yet.
    #[must_use]
    pub fn ready(&self) -> bool {
        !self.picks.is_empty()
    }

    /// The settings as the record's fields.
    #[must_use]
    pub fn to_fields(&self) -> Map<String, Value> {
        match serde_json::to_value(self) {
            Ok(Value::Object(fields)) => fields,
            _ => Map::new(),
        }
    }

    /// Settings read from a record's fields, when they are whole and valid.
    #[must_use]
    pub fn from_fields(fields: &Map<String, Value>) -> Option<Self> {
        let removal: Self = serde_json::from_value(Value::Object(fields.clone())).ok()?;
        removal.is_valid().then_some(removal)
    }

    /// What the picks are worth to the hole they make: the same picks make
    /// the same hole, whatever it is grown by.
    #[must_use]
    pub fn picks_key(&self) -> String {
        let text = serde_json::to_string(&self.picks).unwrap_or_default();
        format!("{:016x}", fnv1a(text.as_bytes()))
    }

    /// What the settings are worth to the filled frames: the picks and the
    /// grow.
    #[must_use]
    pub fn key(&self) -> String {
        format!("{}-{:016x}", self.picks_key(), self.grow.to_bits())
    }

    /// The grow in pixels for a picture of `width` by `height`.
    #[must_use]
    pub fn grow_pixels(&self, width: u32, height: u32) -> usize {
        let pixels = self.grow * GROW_REACH * f64::from(width.min(height));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pixels = pixels.max(0.0).round() as usize;
        pixels
    }
}

/// The removal `segment` lists, when it has a whole one.
#[must_use]
pub fn segment_removal(draft: &Draft, segment: &Segment) -> Option<Removal> {
    segment.extra_material_refs.iter().find_map(|id| {
        let Some(MaterialRef::Other(raw)) = draft.materials.get(id.as_str()) else {
            return None;
        };
        (raw.kind == REMOVAL).then(|| Removal::from_fields(&raw.fields))?
    })
}

/// `hole`, a byte a pixel at `width` by `height`, grown by `r` pixels along
/// each axis: a square dilation, in time that does not grow with `r`.
pub fn grow_hole(hole: &mut [u8], width: usize, height: usize, r: usize) {
    if r == 0 || width == 0 || height == 0 || hole.len() != width * height {
        return;
    }
    for value in hole.iter_mut() {
        *value = 255 - *value;
    }
    min_filter(hole, width, height, r);
    for value in hole.iter_mut() {
        *value = 255 - *value;
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::Micros;

    use super::*;
    use crate::matting::PickClick;

    fn picked() -> Removal {
        Removal {
            picks: vec![Pick {
                frame: Micros(40_000),
                clicks: vec![PickClick {
                    x: 0.5,
                    y: 0.25,
                    keep: true,
                }],
                brushes: Vec::new(),
            }],
            grow: 0.5,
        }
    }

    #[test]
    fn settings_go_through_the_record() {
        let removal = picked();
        assert!(removal.is_valid() && removal.ready());
        assert_eq!(Removal::from_fields(&removal.to_fields()), Some(removal));
        let mut fields = picked().to_fields();
        fields.remove("grow");
        assert_eq!(Removal::from_fields(&fields).unwrap().grow, DEFAULT_GROW);
        assert!(!Removal::default().ready());
    }

    #[test]
    fn a_grow_out_of_range_or_picks_out_of_order_are_refused() {
        let mut removal = picked();
        removal.grow = 1.5;
        assert!(!removal.is_valid());
        let mut removal = picked();
        let mut later = removal.picks[0].clone();
        later.frame = Micros(0);
        removal.picks.push(later);
        assert!(!removal.is_valid());
    }

    #[test]
    fn the_key_follows_the_picks_and_the_grow() {
        let a = picked();
        let mut b = picked();
        b.grow = 0.25;
        assert_eq!(a.picks_key(), b.picks_key());
        assert_ne!(a.key(), b.key());
        let mut c = picked();
        c.picks[0].clicks[0].x = 0.75;
        assert_ne!(a.picks_key(), c.picks_key());
    }

    #[test]
    fn the_grow_is_a_share_of_the_short_side() {
        let removal = Removal {
            grow: 1.0,
            ..Removal::default()
        };
        assert_eq!(removal.grow_pixels(1920, 1080), 32);
        assert_eq!(Removal::default().grow_pixels(1920, 1080), 16);
    }

    #[test]
    fn a_hole_grows_by_a_square() {
        let (w, h) = (9, 7);
        let mut hole = vec![0u8; w * h];
        hole[3 * w + 4] = 255;
        grow_hole(&mut hole, w, h, 2);
        for y in 0..h {
            for x in 0..w {
                let inside = (2..=6).contains(&x) && (1..=5).contains(&y);
                assert_eq!(hole[y * w + x], if inside { 255 } else { 0 }, "{x},{y}");
            }
        }
    }
}
