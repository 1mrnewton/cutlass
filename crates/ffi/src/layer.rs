//! Stickers, shapes and freehand drawing for the phone: the shelves, and
//! the requests that put one at the playhead on the first sticker row with
//! room, else on a new one.

use cutlass_editor::{
    FreshIds, STICKER_LENGTH, StickerFile, StickerPlace, free_row, shape_cards, shape_of_card,
    sticker_length, sticker_requests,
};
use cutlass_model::{Draft, MaterialId, Micros, SegmentId, TrackId, TrackType};
use cutlass_session::Request;

use crate::error::FfiError;
use crate::preview::Picture;

/// A sticker the shelf shows. `id` is what [`crate::PhoneHost::add_sticker`]
/// takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneSticker {
    pub id: String,
    pub name: String,
    /// It plays round as an animation.
    pub animated: bool,
}

/// Every sticker on the shelf, in shelf order: the drawn ones, then
/// those of each downloaded set.
#[must_use]
pub fn phone_stickers() -> Vec<PhoneSticker> {
    phone_stickers_in("", "")
}

/// The stickers of set `set` (every set, when empty) whose name or
/// tags hold `query`, in shelf order.
#[must_use]
pub fn phone_stickers_in(query: &str, set: &str) -> Vec<PhoneSticker> {
    cutlass_stickers::search_in(query, set)
        .into_iter()
        .map(|sticker| PhoneSticker {
            id: sticker.id.to_owned(),
            name: sticker.name.to_owned(),
            animated: sticker.animated(),
        })
        .collect()
}

/// The sets on the shelf (drawn, then downloaded), in shelf order: the sticker shelf's categories.
#[must_use]
pub fn sticker_sets() -> Vec<String> {
    cutlass_stickers::sets()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// A sticker of your own on the shelf's Yours: `file_name` is its id in
/// the Cutlass folder's stickers, `path` the file a shell may draw its tile
/// from, and a Lottie one's tile comes from [`own_sticker_poster`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneOwnSticker {
    pub file_name: String,
    pub name: String,
    pub path: String,
    pub lottie: bool,
}

/// The stickers of your own in `folder`, by name.
#[must_use]
pub fn phone_own_stickers(folder: &std::path::Path) -> Vec<PhoneOwnSticker> {
    cutlass_stickers::own_stickers(folder)
        .into_iter()
        .map(|sticker| PhoneOwnSticker {
            file_name: sticker.file_name(),
            name: sticker.name.clone(),
            path: sticker.path.display().to_string(),
            lottie: sticker.is_lottie(),
        })
        .collect()
}

/// Keep the file at `source` as your own sticker in `folder`, for every
/// project, and give its name. A file that does not read is refused.
pub fn import_own_sticker(
    folder: &std::path::Path,
    source: &std::path::Path,
) -> Result<String, FfiError> {
    cutlass_stickers::import_own(folder, source)
        .map(|sticker| sticker.name)
        .map_err(|reason| FfiError::Refused { reason })
}

/// Delete your own sticker `file_name` from `folder`. Projects it is
/// placed in keep their copy.
pub fn remove_own_sticker(folder: &std::path::Path, file_name: &str) -> Result<(), FfiError> {
    cutlass_stickers::remove_own(folder, file_name).map_err(|reason| FfiError::Refused { reason })
}

/// Your own Lottie sticker `file_name` in `folder`, `side` pixels square.
#[must_use]
pub fn own_sticker_poster(folder: &std::path::Path, file_name: &str, side: u32) -> Option<Picture> {
    let side = side.clamp(1, 512);
    let rgba = cutlass_stickers::own_sticker(folder, file_name)?
        .lottie_rgba(side)
        .ok()?;
    Some(Picture {
        width: side,
        height: side,
        rgba,
    })
}

/// Sticker `id` `side` pixels square for its shelf tile; an animation
/// shows its middle frame.
#[must_use]
pub fn sticker_poster(id: &str, side: u32) -> Option<Picture> {
    let side = side.clamp(1, 512);
    let rgba = cutlass_stickers::sticker(id)?.rgba(side).ok()?;
    Some(Picture {
        width: side,
        height: side,
        rgba,
    })
}

/// A shape the shelf shows. `id` is what [`crate::PhoneHost::add_shape`]
/// takes; `name` is the shape's own, such as `Circle`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneShape {
    pub id: String,
    pub name: String,
}

/// Every shape, in shelf order.
#[must_use]
pub fn phone_shapes() -> Vec<PhoneShape> {
    shape_cards()
        .into_iter()
        .map(|(id, kind)| PhoneShape {
            id,
            name: kind.name().to_owned(),
        })
        .collect()
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

/// The first sticker row free from `start` for `length`, or a new one.
fn sticker_row(
    draft: &Draft,
    ids: &mut FreshIds<'_>,
    start: Micros,
    length: Micros,
) -> (TrackId, bool) {
    free_row(draft, TrackType::Sticker, start, length).map_or_else(
        || (TrackId::new(ids.make("track")), true),
        |row| (row, false),
    )
}

/// The requests that place sticker `id` at `at` and its clip's id. Its
/// file is written into the project at `project` the first time.
pub(crate) fn sticker_at_requests(
    draft: &Draft,
    project: &std::path::Path,
    id: &str,
    at: Micros,
    linkage: bool,
) -> Result<(Vec<Request>, SegmentId), FfiError> {
    let sticker =
        cutlass_stickers::sticker(id).ok_or_else(|| refused("that sticker is not in the app"))?;
    let stored = sticker
        .write_into(project)
        .map_err(|reason| FfiError::Refused { reason })?;
    let size = sticker
        .size()
        .map_err(|reason| FfiError::Refused { reason })?;
    placed_sticker(draft, &stored, size, sticker.seconds(), at, linkage)
}

/// The requests that place your own sticker `file_name` from `folder` at
/// `at`, its file copied into the project first, and its clip's id.
pub(crate) fn own_sticker_at_requests(
    draft: &Draft,
    project: &std::path::Path,
    folder: &std::path::Path,
    file_name: &str,
    at: Micros,
    linkage: bool,
) -> Result<(Vec<Request>, SegmentId), FfiError> {
    let sticker = cutlass_stickers::own_sticker(folder, file_name)
        .ok_or_else(|| refused("that sticker is not in Yours"))?;
    // Read first, so one that is refused leaves no copy in the project.
    let size = sticker
        .size()
        .map_err(|reason| FfiError::Refused { reason })?;
    let stored = sticker
        .write_into(project)
        .map_err(|reason| FfiError::Refused { reason })?;
    placed_sticker(draft, &stored, size, sticker.seconds(), at, linkage)
}

fn placed_sticker(
    draft: &Draft,
    stored: &str,
    (width, height): (u32, u32),
    seconds: Option<f64>,
    at: Micros,
    linkage: bool,
) -> Result<(Vec<Request>, SegmentId), FfiError> {
    let start = Micros(at.0.max(0));
    let length = sticker_length(seconds);
    let mut ids = FreshIds::new(draft, 0);
    let (track_id, new_lane) = sticker_row(draft, &mut ids, start, length);
    let place = StickerPlace {
        track_id,
        new_lane,
        segment_id: SegmentId::new(ids.make("seg")),
        material_id: MaterialId::new(ids.make("mat")),
        start,
        length,
    };
    let file = StickerFile {
        stored,
        width,
        height,
    };
    Ok((
        sticker_requests(draft, file, &place, linkage),
        place.segment_id,
    ))
}

/// The request that places shape `card_id` at `at`, and its clip's id.
pub(crate) fn shape_at_request(
    draft: &Draft,
    card_id: &str,
    at: Micros,
) -> Result<(Vec<Request>, SegmentId), FfiError> {
    let kind = shape_of_card(card_id).ok_or_else(|| refused("that shape is not on the shelf"))?;
    let start = Micros(at.0.max(0));
    let mut ids = FreshIds::new(draft, 0);
    // A shape opens its sticker row itself when the row is new.
    let (track_id, _) = sticker_row(draft, &mut ids, start, STICKER_LENGTH);
    let segment_id = SegmentId::new(ids.make("seg"));
    let requests = vec![Request::AddShape {
        track_id,
        segment_id: segment_id.clone(),
        material_id: MaterialId::new(ids.make("shape")),
        start,
        duration: STICKER_LENGTH,
        kind,
    }];
    Ok((requests, segment_id))
}

/// The requests that place a freehand stroke through `trace`, canvas
/// pixels from the top left, y down, at `at` in `color` and `width`, and
/// its clip's id, as the desktop places one.
pub(crate) fn stroke_request(
    draft: &Draft,
    trace: &[[f64; 2]],
    at: Micros,
    color: &str,
    width: f64,
) -> Result<(Vec<Request>, SegmentId), FfiError> {
    let mut ids = FreshIds::new(draft, 0);
    cutlass_editor::stroke_requests(draft, trace, at, color, width, &mut |prefix| {
        ids.make(prefix)
    })
    .ok_or_else(|| refused("the stroke is too short"))
}
