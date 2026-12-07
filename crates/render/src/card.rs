//! An effect card's picture: a recipe drawn over the scene its card shows,
//! as the desktop's shelf, the phone's picker and the preview videos draw
//! it. A body effect lights the person the scene holds.

use cutlass_effects::Recipe;
use cutlass_model::Micros;

use crate::{Canvas, Layer, Placement, RenderError, Renderer, Rgba};

/// A card's scene: opaque RGBA, and the person cut from it as premultiplied
/// RGBA at the same size when the scene has one.
#[derive(Clone, Copy, Debug)]
pub struct CardScene<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
    pub subject: Option<&'a [u8]>,
}

/// Draw `recipe` at its own `time` over `scene` on `canvas`, the scene's
/// size.
///
/// # Errors
/// When the GPU refuses the draw.
pub fn draw_effect_card(
    renderer: &Renderer,
    canvas: &Canvas,
    recipe: &Recipe,
    scene: CardScene<'_>,
    time: Micros,
) -> Result<(), RenderError> {
    let steps = recipe.steps_at(time);
    let place = Placement::canvas(scene.width, scene.height);
    let picture = |bytes| Rgba {
        width: scene.width,
        height: scene.height,
        bytes,
    };
    let effect = match scene.subject {
        Some(subject) if recipe.reads_subject() => Layer::BodyEffect {
            steps: &steps,
            subject: vec![Layer::Rgba(picture(subject), place)],
            mask: None,
        },
        _ => Layer::Effect(&steps, None),
    };
    renderer.draw(canvas, &[Layer::Rgba(picture(scene.rgba), place), effect])
}

/// The middle `side` by `side` square of `width` by `height` RGBA, as the
/// phone's square tiles show a scene; `None` when the picture is smaller.
#[must_use]
pub fn middle_square(width: u32, height: u32, rgba: &[u8], side: u32) -> Option<Vec<u8>> {
    if width < side || height < side || rgba.len() != (width * height * 4) as usize {
        return None;
    }
    let (left, top) = ((width - side) / 2, (height - side) / 2);
    let mut square = Vec::with_capacity((side * side * 4) as usize);
    for y in top..top + side {
        let start = ((y * width + left) * 4) as usize;
        square.extend_from_slice(&rgba[start..start + (side * 4) as usize]);
    }
    Some(square)
}

#[cfg(test)]
mod tests {
    use super::middle_square;

    #[test]
    fn the_middle_square_is_cut_from_the_centre() {
        // 4 by 2, each pixel's red its column.
        let rgba: Vec<u8> = (0..2)
            .flat_map(|_| (0..4u8).flat_map(|x| [x, 0, 0, 255]))
            .collect();
        let square = middle_square(4, 2, &rgba, 2).unwrap();
        assert_eq!(square, [1, 0, 0, 255, 2, 0, 0, 255, 1, 0, 0, 255, 2, 0, 0, 255]);
        assert_eq!(middle_square(4, 2, &rgba, 3), None);
    }
}
