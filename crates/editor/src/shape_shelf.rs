//! The shapes the sticker shelf offers, as library cards.

use cutlass_model::ShapeKind;

/// A shape card's id starts with this, then the shape's name.
pub const SHAPE_CARD_PREFIX: &str = "shape:";
/// The pen's card, after the shapes: a click picks up the pen to draw a
/// shape on the preview rather than placing one.
pub const PEN_CARD: &str = "pen";
/// The freehand card, after the pen: a click picks up a brush, and each
/// drag on the preview becomes a smooth line.
pub const DRAW_CARD: &str = "draw";

/// The shapes in shelf order, as `(card id, kind)`.
#[must_use]
pub fn shape_cards() -> Vec<(String, ShapeKind)> {
    ShapeKind::ALL
        .into_iter()
        .map(|kind| (format!("{SHAPE_CARD_PREFIX}{}", kind.name()), kind))
        .collect()
}

/// The shape a card id names.
#[must_use]
pub fn shape_of_card(card_id: &str) -> Option<ShapeKind> {
    ShapeKind::from_name(card_id.strip_prefix(SHAPE_CARD_PREFIX)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_card_names_its_shape() {
        let cards = shape_cards();
        assert_eq!(cards.len(), ShapeKind::ALL.len());
        for (id, kind) in cards {
            assert_eq!(shape_of_card(&id), Some(kind));
        }
        assert_eq!(shape_of_card("shape:Hexagon"), None);
        assert_eq!(shape_of_card("effect:Rectangle"), None);
    }
}
