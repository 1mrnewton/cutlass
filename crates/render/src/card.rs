//! An effect card's picture: a recipe drawn over the scene its card shows,
//! as the desktop's shelf and the phone's picker tiles draw it. A body effect lights the person the scene holds.

use cutlass_effects::{Recipe, TransitionKind};
use cutlass_model::Micros;

use crate::{Batch, Canvas, Layer, Pixels, Placement, RenderError};

/// A card's scene: opaque RGBA, and the person cut from it as premultiplied
/// RGBA at the same size when the scene has one. Either may be bytes or a
/// picture kept on the GPU, which a card drawn again and again should use.
#[derive(Clone, Copy, Debug)]
pub struct CardScene<'a> {
    pub picture: Pixels<'a>,
    pub subject: Option<Pixels<'a>>,
}

/// The layer that shows `pixels` over the whole of a canvas their size.
fn whole(pixels: Pixels<'_>) -> Layer<'_> {
    let (width, height) = pixels.size();
    let place = Placement::canvas(width, height);
    match pixels {
        Pixels::Bytes(rgba) => Layer::Rgba(rgba, place),
        Pixels::Kept(picture) => Layer::Picture(picture, place),
    }
}

/// Draw `recipe` at its own `time` over `scene` on `canvas`, the scene's
/// size, as part of `batch`.
///
/// # Errors
/// When the GPU refuses the draw.
pub fn draw_effect_card(
    batch: &mut Batch<'_>,
    canvas: &Canvas,
    recipe: &Recipe,
    scene: CardScene<'_>,
    time: Micros,
) -> Result<(), RenderError> {
    let steps = recipe.steps_at(time);
    let effect = match scene.subject {
        Some(subject) if recipe.reads_subject() => Layer::BodyEffect {
            steps: &steps,
            subject: vec![whole(subject)],
            mask: None,
        },
        _ => Layer::Effect(&steps, None),
    };
    batch.draw(canvas, &[whole(scene.picture), effect])
}

/// Draw `kind` at `t` (0 to 1) from the picture `from` to `to`, both opaque
/// and the size of `canvas`, as part of `batch`.
///
/// # Errors
/// When the GPU refuses the draw.
pub fn draw_transition_card(
    batch: &mut Batch<'_>,
    canvas: &Canvas,
    kind: TransitionKind,
    from: Pixels<'_>,
    to: Pixels<'_>,
    t: f32,
) -> Result<(), RenderError> {
    batch.draw(
        canvas,
        &[Layer::Transition {
            kind,
            t,
            outgoing: from,
            incoming: to,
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

    use super::{CardScene, draw_effect_card, draw_transition_card, middle_square};
    use crate::{Pixels, Renderer, Rgba};

    fn rgba(width: u32, height: u32, bytes: &[u8]) -> Pixels<'_> {
        Pixels::Bytes(Rgba {
            width,
            height,
            bytes,
        })
    }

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
            picture: Pixels::Bytes(Rgba {
                width: 64,
                height: 64,
                bytes: &rgba,
            }),
            subject: None,
        };
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    let canvas = renderer.canvas(64, 64).unwrap();
                    for step in 0..60 {
                        for recipe in &blurs {
                            let time = Micros(step * 50_000);
                            renderer
                                .batch(|batch| {
                                    draw_effect_card(batch, &canvas, recipe, scene, time)
                                })
                                .unwrap();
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
            let bytes = vec![40 + 60 * shade as u8; 70 * 40 * 4]
                .chunks(4)
                .flat_map(|pixel| [pixel[0], 20, 200, 255])
                .collect::<Vec<_>>();
            let scene = CardScene {
                picture: rgba(70, 40, &bytes),
                subject: None,
            };
            let recipe = &cutlass_effects::bundled()[shade];
            renderer
                .batch(|batch| draw_effect_card(batch, canvas, recipe, scene, Micros(300_000)))
                .unwrap();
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
    fn cards_batched_over_kept_pictures_match_cards_drawn_alone_from_bytes() {
        let Some(renderer) = Renderer::for_test().expect("a GPU is required") else {
            return;
        };
        let (width, height) = (48, 32);
        let scene: Vec<u8> = (0..width * height)
            .flat_map(|i| [(i % 251) as u8, (i * 7 % 253) as u8, 90, 255])
            .collect();
        let other: Vec<u8> = scene.iter().map(|byte| 255 - byte).collect();
        // A person in the middle, premultiplied.
        let subject: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let (x, y) = (i % width, i / width);
                if (16..32).contains(&x) && (8..24).contains(&y) {
                    [200, 120, 60, 255]
                } else {
                    [0, 0, 0, 0]
                }
            })
            .collect();
        let kept = |bytes: &[u8]| {
            renderer
                .picture(&Rgba {
                    width,
                    height,
                    bytes,
                })
                .unwrap()
        };
        let (kept_scene, kept_other, kept_subject) = (kept(&scene), kept(&other), kept(&subject));
        let body = cutlass_effects::bundled()
            .iter()
            .find(|recipe| recipe.reads_subject())
            .unwrap();
        let recipes = [
            &cutlass_effects::bundled()[0],
            &cutlass_effects::bundled()[5],
            body,
        ];
        let kind = cutlass_effects::TransitionKind::Dissolve;
        let time = Micros(400_000);

        let alone: Vec<Vec<u8>> = recipes
            .iter()
            .map(|recipe| {
                let canvas = renderer.canvas(width, height).unwrap();
                let card = CardScene {
                    picture: rgba(width, height, &scene),
                    subject: Some(rgba(width, height, &subject)),
                };
                renderer
                    .batch(|batch| draw_effect_card(batch, &canvas, recipe, card, time))
                    .unwrap();
                renderer.read(&canvas).unwrap()
            })
            .chain(std::iter::once({
                let canvas = renderer.canvas(width, height).unwrap();
                let (from, to) = (rgba(width, height, &scene), rgba(width, height, &other));
                renderer
                    .batch(|batch| draw_transition_card(batch, &canvas, kind, from, to, 0.4))
                    .unwrap();
                renderer.read(&canvas).unwrap()
            }))
            .collect();

        let canvases: Vec<_> = (0..4)
            .map(|_| renderer.canvas(width, height).unwrap())
            .collect();
        renderer
            .batch(|batch| {
                for (recipe, canvas) in recipes.iter().zip(&canvases) {
                    let card = CardScene {
                        picture: Pixels::Kept(&kept_scene),
                        subject: Some(Pixels::Kept(&kept_subject)),
                    };
                    draw_effect_card(batch, canvas, recipe, card, time)?;
                }
                let (from, to) = (Pixels::Kept(&kept_scene), Pixels::Kept(&kept_other));
                draw_transition_card(batch, &canvases[3], kind, from, to, 0.4)
            })
            .unwrap();
        let together = renderer
            .read_all(&canvases.iter().collect::<Vec<_>>())
            .unwrap();
        for (index, (together, alone)) in together.iter().zip(&alone).enumerate() {
            assert!(together == alone, "card {index} differs");
        }
    }

    #[test]
    fn every_effect_reads_and_writes_in_place_as_it_draws_through_copies() {
        let Some(mut renderer) = Renderer::for_test().expect("a GPU is required") else {
            return;
        };
        let (width, height) = (40, 24);
        let scene: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                [
                    (i * 13 % 256) as u8,
                    (i * 7 % 251) as u8,
                    (i % 97) as u8,
                    255,
                ]
            })
            .collect();
        let rgba = Rgba {
            width,
            height,
            bytes: &scene,
        };
        let kept = renderer.picture(&rgba).unwrap();
        let place = crate::Placement::canvas(width, height);
        let canvas = renderer.canvas(width, height).unwrap();
        let draw_all = |renderer: &Renderer| -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            for recipe in cutlass_effects::bundled() {
                for time in [0, 400_000, 1_300_000] {
                    let steps = recipe.steps_at(Micros(time));
                    let lists = [
                        vec![
                            crate::Layer::Picture(&kept, place),
                            crate::Layer::Effect(&steps, None),
                        ],
                        vec![
                            crate::Layer::Rgba(rgba, place),
                            crate::Layer::Effect(&steps, None),
                        ],
                        // Not the last layer: its result is painted under
                        // what follows.
                        vec![
                            crate::Layer::Picture(&kept, place),
                            crate::Layer::Effect(&steps, None),
                            crate::Layer::Effect(&[], None),
                        ],
                    ];
                    for layers in lists {
                        renderer.draw(&canvas, &layers).unwrap();
                        out.push(renderer.read(&canvas).unwrap());
                    }
                }
            }
            out
        };
        let direct = draw_all(&renderer);
        renderer.set_shortcuts(false);
        let copied = draw_all(&renderer);
        let recipes = cutlass_effects::bundled();
        for (index, (direct, copied)) in direct.iter().zip(&copied).enumerate() {
            assert!(
                direct == copied,
                "{} at moment {} (list {}) differs",
                recipes[index / 9].id,
                index % 9 / 3,
                index % 3
            );
        }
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
