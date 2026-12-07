//! An effect card's picture: a recipe drawn over the scene its card shows,
//! as the desktop's shelf, the phone's picker and the preview videos draw
//! it. A body effect lights the person the scene holds.

use cutlass_effects::{Recipe, TransitionKind};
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

/// Draw `kind` at `t` (0 to 1) from the picture `from` to `to`, both
/// `width` by `height` opaque RGBA, on `canvas`, their size.
///
/// # Errors
/// When the GPU refuses the draw.
pub fn draw_transition_card(
    renderer: &Renderer,
    canvas: &Canvas,
    kind: TransitionKind,
    (width, height): (u32, u32),
    from: &[u8],
    to: &[u8],
    t: f32,
) -> Result<(), RenderError> {
    let picture = |bytes| Rgba {
        width,
        height,
        bytes,
    };
    renderer.draw(
        canvas,
        &[Layer::Transition {
            kind,
            t,
            outgoing: picture(from),
            incoming: picture(to),
        }],
    )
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
    use cutlass_model::Micros;

    use super::{CardScene, draw_effect_card, middle_square};
    use crate::Renderer;

    #[test]
    fn cards_drawn_from_two_threads_at_once_do_not_share_a_frames_textures() {
        let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
            return;
        };
        let blurs: Vec<_> = cutlass_effects::bundled()
            .iter()
            .filter(|recipe| {
                ["background-blur", "blur-flash", "blur-out"].contains(&recipe.id.as_str())
            })
            .collect();
        assert_eq!(blurs.len(), 3);
        let rgba = vec![128u8; 64 * 64 * 4];
        let scene = CardScene {
            width: 64,
            height: 64,
            rgba: &rgba,
            subject: None,
        };
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let canvas = renderer.canvas(64, 64).unwrap();
                    for step in 0..60 {
                        for recipe in &blurs {
                            let time = Micros(step * 50_000);
                            draw_effect_card(&renderer, &canvas, recipe, scene, time).unwrap();
                        }
                        renderer.read(&canvas).unwrap();
                    }
                });
            }
        });
    }

    #[test]
    fn reading_many_canvases_at_once_gives_what_reading_each_gives() {
        let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
            return;
        };
        let canvases: Vec<_> = (0..3).map(|_| renderer.canvas(70, 40).unwrap()).collect();
        for (shade, canvas) in canvases.iter().enumerate() {
            let rgba = vec![40 + 60 * shade as u8; 70 * 40 * 4]
                .chunks(4)
                .flat_map(|pixel| [pixel[0], 20, 200, 255])
                .collect::<Vec<_>>();
            let scene = CardScene {
                width: 70,
                height: 40,
                rgba: &rgba,
                subject: None,
            };
            let recipe = &cutlass_effects::bundled()[shade];
            draw_effect_card(&renderer, canvas, recipe, scene, Micros(300_000)).unwrap();
        }
        let each: Vec<_> = canvases
            .iter()
            .map(|canvas| renderer.read(canvas).unwrap())
            .collect();
        let all = renderer
            .read_all(&canvases.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(all, each);
        assert_eq!(all[0].len(), 70 * 40 * 4);
        assert!(renderer.read_all(&[]).unwrap().is_empty());
    }

    #[test]
    fn the_middle_square_is_cut_from_the_centre() {
        // 4 by 2, each pixel's red its column.
        let rgba: Vec<u8> = (0..2)
            .flat_map(|_| (0..4u8).flat_map(|x| [x, 0, 0, 255]))
            .collect();
        let square = middle_square(4, 2, &rgba, 2).unwrap();
        assert_eq!(
            square,
            [1, 0, 0, 255, 2, 0, 0, 255, 1, 0, 0, 255, 2, 0, 0, 255]
        );
        assert_eq!(middle_square(4, 2, &rgba, 3), None);
    }
}
