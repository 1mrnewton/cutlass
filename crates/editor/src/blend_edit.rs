//! A picture's blend as every screen shows and sets it: the mode it keeps,
//! whether its Blend switch is on, and the request that changes the mode.

use cutlass_effects::BlendMode;
use cutlass_model::{Draft, MaterialId, SegmentId};
use cutlass_session::Request;

/// The blend mode clip `segment_id` keeps (normal when it has none) and
/// whether its Blend switch is on. `None` when there is no such clip.
#[must_use]
pub fn clip_blend(draft: &Draft, segment_id: &SegmentId) -> Option<(BlendMode, bool)> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    let mode = cutlass_effects::stored_blend(draft, segment).unwrap_or(BlendMode::SourceOver);
    Some((mode, !segment.blend_off))
}

/// The request that mixes clip `segment_id` with the picture below by
/// `mode`; normal takes the blend off. `fresh` names the blend's new
/// material, and is only asked for when one is made.
#[must_use]
pub fn blend_request(
    segment_id: &SegmentId,
    mode: BlendMode,
    fresh: impl FnOnce() -> MaterialId,
) -> Request {
    let material_id = if mode == BlendMode::SourceOver {
        MaterialId::new("")
    } else {
        fresh()
    };
    Request::SetBlend {
        segment_id: segment_id.clone(),
        material_id,
        mode: mode.package_id().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use cutlass_effects::BlendMode;
    use cutlass_model::{Draft, MaterialId, Micros, SegmentId, TrackId};
    use cutlass_session::{Request, Session};

    use crate::{blend_request, clip_blend};

    #[test]
    fn a_picture_is_blended_switched_off_and_made_normal_again() {
        let mut session = Session::open(Draft::empty("D"));
        let clip = SegmentId::new("seg-text");
        session
            .apply(
                session.revision(),
                &[Request::AddText {
                    track_id: TrackId::new("track-text"),
                    segment_id: clip.clone(),
                    material_id: MaterialId::new("mat-text"),
                    start: Micros(0),
                    duration: Micros(1_000_000),
                    content: "Hi".to_owned(),
                    face: "Arial.ttf".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(
            clip_blend(session.draft(), &clip),
            Some((BlendMode::SourceOver, true))
        );

        let request = blend_request(&clip, BlendMode::Screen, || MaterialId::new("mix-1"));
        session.apply(session.revision(), &[request]).unwrap();
        assert_eq!(
            clip_blend(session.draft(), &clip),
            Some((BlendMode::Screen, true))
        );

        session
            .apply(
                session.revision(),
                &[Request::SetBlendOn {
                    segment_id: clip.clone(),
                    on: false,
                }],
            )
            .unwrap();
        assert_eq!(
            clip_blend(session.draft(), &clip),
            Some((BlendMode::Screen, false))
        );

        let normal = blend_request(&clip, BlendMode::SourceOver, || unreachable!());
        session.apply(session.revision(), &[normal]).unwrap();
        assert_eq!(
            clip_blend(session.draft(), &clip),
            Some((BlendMode::SourceOver, false))
        );
        assert_eq!(clip_blend(session.draft(), &SegmentId::new("gone")), None);
    }
}
