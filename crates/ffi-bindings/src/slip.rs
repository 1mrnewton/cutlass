//! Slip and move blur for the phones: slide a clip's media under it, and
//! smear a picture along its own movement.

use cutlass_ffi::{Micros, SegmentId};

use crate::{Editor, EditorError, Tile};

/// Where a slip would leave a clip's media, and its filmstrip then.
#[derive(Clone, Debug, uniffi::Record)]
pub struct SlipLook {
    /// The first source frame the clip would play.
    pub start_us: i64,
    /// How much source the clip shows.
    pub length_us: i64,
    /// How long the media runs; 0 when the file does not say.
    pub media_us: i64,
    /// The tiles, in points from the clip's left edge; empty for a sound.
    pub tiles: Vec<Tile>,
}

/// The most move blur a clip takes, in frames of its own travel.
#[uniffi::export]
#[must_use]
pub fn max_move_blur() -> f64 {
    cutlass_ffi::MAX_MOVE_BLUR
}

#[uniffi::export]
impl Editor {
    /// Whether the clip has a stretch of video or sound to slip.
    pub fn can_slip(&self, clip_id: String) -> Result<bool, EditorError> {
        self.run(move |host| host.can_slip(&SegmentId::new(clip_id)))
    }

    /// Where moving the clip's media `moved_us` of timeline to the right
    /// would leave it, and its filmstrip tiles from `from_us` to `to_us`
    /// then. Nothing is recorded.
    pub fn slip_look(
        &self,
        clip_id: String,
        moved_us: i64,
        from_us: i64,
        to_us: i64,
        pixel_size: f64,
        height: f64,
    ) -> Result<SlipLook, EditorError> {
        let (slip, film) = self.run(move |host| {
            host.slip_film(
                &SegmentId::new(clip_id),
                Micros(moved_us),
                Micros(from_us),
                Micros(to_us),
                pixel_size,
                height,
            )
        })??;
        Ok(SlipLook {
            start_us: slip.start.0,
            length_us: slip.length.0,
            media_us: slip.media.0,
            tiles: film.map_or_else(Vec::new, |film| {
                film.tiles
                    .into_iter()
                    .map(|tile| Tile {
                        left: tile.left,
                        width: tile.width,
                        key: tile.key,
                        ready: tile.ready,
                    })
                    .collect()
            }),
        })
    }

    /// Move the clip's media `moved_us` of timeline to the right, its
    /// linked sound with it, as one undo step. Returns its first source
    /// frame now.
    pub fn slip(&self, clip_id: String, moved_us: i64) -> Result<i64, EditorError> {
        self.run(move |host| host.slip(&SegmentId::new(clip_id), Micros(moved_us)))?
            .map(|start| start.0)
            .map_err(EditorError::from)
    }

    /// Frames of its own travel that smear the picture, 0 for none; nil
    /// for a clip with no picture that moves.
    pub fn move_blur(&self, clip_id: String) -> Result<Option<f64>, EditorError> {
        self.run(move |host| host.move_blur(&SegmentId::new(clip_id)))
    }

    /// Smear the picture along its movement by `frames`, 0 up to
    /// `max_move_blur`. One undo step.
    pub fn set_move_blur(&self, clip_id: String, frames: f64) -> Result<(), EditorError> {
        self.edit(move |host| host.set_move_blur(&SegmentId::new(clip_id), frames))
    }
}
