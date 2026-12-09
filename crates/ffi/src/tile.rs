//! The phone pickers' tiles, drawn live on the GPU: an effect playing over
//! the middle square of its scene, or a transition crossing between its
//! two scenes, as the desktop's cards draw them. Nothing is shipped as a
//! video, so a tile never drifts from what its effect does.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, PoisonError};

use cutlass_effects::{
    TransitionKind, preview_scene, preview_subject, preview_time, transition_preview_t,
    transition_scenes,
};
use cutlass_model::Micros;
use cutlass_render::{
    Batch, Canvas, CardScene, Picture, Pixels, Renderer, Rgba, draw_effect_card,
    draw_transition_card, middle_square,
};

/// How many tiles go to the GPU in one list of commands. One list for
/// every tile spends the least on the CPU, but the GPU starts only once
/// all are written; a few at a time lets it start on the first while the
/// next are written.
pub(crate) const CHUNK: usize = 4;

/// A tile's side in pixels, about a picker tile at 3x.
pub const TILE_SIDE: u32 = 192;

/// A scene cut to the tile's square, and its person when it has one, both
/// kept on the GPU so a tile playing never uploads them again.
struct Square {
    picture: Picture,
    subject: Option<Picture>,
}

/// The square of the scene `name`, cut and uploaded once to `renderer`, the
/// process's one GPU, and kept.
fn square(renderer: &Renderer, name: &str) -> Option<&'static Square> {
    static SQUARES: OnceLock<Mutex<HashMap<String, Option<&'static Square>>>> = OnceLock::new();
    let mut squares = SQUARES
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    *squares.entry(name.to_owned()).or_insert_with(|| {
        let scene = preview_scene(name)?;
        let keep = |bytes: &[u8]| {
            let square = middle_square(scene.width, scene.height, bytes, TILE_SIDE)?;
            renderer
                .picture(&Rgba {
                    width: TILE_SIDE,
                    height: TILE_SIDE,
                    bytes: &square,
                })
                .ok()
        };
        let picture = keep(&scene.rgba)?;
        let subject = preview_subject(name).and_then(keep);
        Some(&*Box::leak(Box::new(Square { picture, subject })))
    })
}

/// What a tile draws.
enum Tile {
    Effect(&'static cutlass_effects::Recipe, &'static Square),
    Transition(TransitionKind, &'static Square, &'static Square),
}

/// The tile of `id`: an effect id the effects picker lists, or a card id
/// the transitions picker lists.
fn tile(renderer: &Renderer, id: &str) -> Option<Tile> {
    if let Some(recipe) = cutlass_effects::recipe(id) {
        return Some(Tile::Effect(
            recipe,
            square(renderer, recipe.preview_scene())?,
        ));
    }
    let kind = cutlass_editor::transition_of_card(id)?.kind;
    let (from, to) = transition_scenes(kind);
    Some(Tile::Transition(
        kind,
        square(renderer, from)?,
        square(renderer, to)?,
    ))
}

/// The canvases tiles are drawn on, one each for the tiles of one call,
/// kept between calls. Held while a call draws, so calls draw one after
/// another.
static CANVASES: Mutex<Vec<Canvas>> = Mutex::new(Vec::new());

fn draw(batch: &mut Batch<'_>, canvas: &Canvas, tile: &Tile, elapsed: Micros) -> bool {
    let drawn = match tile {
        Tile::Effect(recipe, square) => {
            let scene = CardScene {
                picture: Pixels::Kept(&square.picture),
                subject: square.subject.as_ref().map(Pixels::Kept),
            };
            draw_effect_card(batch, canvas, recipe, scene, preview_time(elapsed))
        }
        Tile::Transition(kind, from, to) => draw_transition_card(
            batch,
            canvas,
            *kind,
            Pixels::Kept(&from.picture),
            Pixels::Kept(&to.picture),
            transition_preview_t(elapsed),
        ),
    };
    drawn.is_ok()
}

/// Each tile of `ids` as it shows after playing for `elapsed`: opaque RGBA,
/// [`TILE_SIDE`] square, top row first; empty for an id with no picture
/// (one of your own effects) or when there is no GPU. All are drawn before
/// any is read, so the GPU waits once. It waits for the GPU: call it off
/// the main thread.
#[must_use]
pub fn draw_tiles(ids: &[String], elapsed: Micros) -> Vec<Vec<u8>> {
    let Ok(renderer) = crate::gpu::renderer() else {
        return vec![Vec::new(); ids.len()];
    };
    let mut canvases = CANVASES.lock().unwrap_or_else(PoisonError::into_inner);
    while canvases.len() < ids.len() {
        match renderer.canvas(TILE_SIDE, TILE_SIDE) {
            Ok(canvas) => canvases.push(canvas),
            Err(_) => return vec![Vec::new(); ids.len()],
        }
    }
    let mut drawn = Vec::with_capacity(ids.len());
    for (ids, canvases) in ids.chunks(CHUNK).zip(canvases.chunks(CHUNK)) {
        let chunk: Vec<bool> = renderer
            .batch(|batch| {
                Ok(ids
                    .iter()
                    .zip(canvases)
                    .map(|(id, canvas)| {
                        tile(&renderer, id).is_some_and(|tile| draw(batch, canvas, &tile, elapsed))
                    })
                    .collect())
            })
            .unwrap_or_default();
        drawn.extend(chunk);
    }
    let shown: Vec<&Canvas> = drawn
        .iter()
        .zip(canvases.iter())
        .filter_map(|(drawn, canvas)| drawn.then_some(canvas))
        .collect();
    let mut read = renderer.read_all(&shown).unwrap_or_default().into_iter();
    drawn
        .iter()
        .map(|drawn| {
            if *drawn {
                read.next().unwrap_or_default()
            } else {
                Vec::new()
            }
        })
        .collect()
}

/// Draw every shipped effect and transition tile once and throw the
/// pictures away, so the GPU has built what each needs before a picker
/// opens: the first time after an install that takes seconds on a phone,
/// later the system's own shader cache makes it quick. It waits for the
/// GPU: call it on a thread of its own.
pub fn warm_tiles() {
    let Ok(renderer) = crate::gpu::renderer() else {
        return;
    };
    let Ok(canvas) = renderer.canvas(TILE_SIDE, TILE_SIDE) else {
        return;
    };
    let effects = cutlass_effects::bundled()
        .iter()
        .map(|recipe| recipe.effect_id());
    let transitions = cutlass_editor::transition_offers()
        .into_iter()
        .map(cutlass_editor::TransitionOffer::card_id);
    for id in effects.chain(transitions) {
        let drawn = tile(&renderer, &id).is_some_and(|tile| {
            renderer
                .batch(|batch| Ok(draw(batch, &canvas, &tile, Micros(0))))
                .unwrap_or(false)
        });
        if drawn {
            // Reading waits for the GPU, so the warming never runs ahead of
            // what a picker asks for.
            let _ = renderer.read(&canvas);
        }
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::Micros;

    use super::{TILE_SIDE, draw_tiles, tile};

    #[test]
    fn every_shipped_effect_and_transition_has_a_tile() {
        let Ok(renderer) = crate::gpu::renderer() else {
            return;
        };
        for recipe in cutlass_effects::bundled() {
            assert!(
                tile(&renderer, &recipe.effect_id()).is_some(),
                "{}",
                recipe.id
            );
        }
        for offer in cutlass_editor::transition_offers() {
            assert!(tile(&renderer, &offer.card_id()).is_some(), "{}", offer.id);
        }
        assert!(tile(&renderer, "my-own").is_none());
    }

    #[test]
    fn tiles_are_drawn_square_and_an_unknown_one_is_empty() {
        if cutlass_render::Renderer::for_test()
            .ok()
            .flatten()
            .is_none()
        {
            return;
        }
        let effect = cutlass_effects::bundled()[0].effect_id();
        let transition = cutlass_editor::transition_offers()[0].card_id();
        let tiles = draw_tiles(&[effect, "nothing".to_owned(), transition], Micros(500_000));
        assert_eq!(tiles[0].len(), (TILE_SIDE * TILE_SIDE * 4) as usize);
        assert!(tiles[1].is_empty());
        assert_eq!(tiles[2].len(), (TILE_SIDE * TILE_SIDE * 4) as usize);
    }
}
