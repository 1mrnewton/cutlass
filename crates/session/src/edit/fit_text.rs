use cutlass_model::{Draft, ROTATION_KEYS, SegmentId, TextInk};
use cutlass_model::{POSITION_KEYS, SCALE_KEYS, key_offsets_where, text_fit};

use super::{EditError, ensure_unlocked, locate};

/// Size and place a title so its ink fills `area`: left, top, width and
/// height in canvas pixels. Stretched, uniform scale goes off; in its own
/// shape, the switch stays and both axes take one scale.
pub fn fit_text(
    draft: &mut Draft,
    segment_id: &SegmentId,
    area: [f64; 4],
    stretch: bool,
    measured: Option<&TextInk>,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &draft.tracks[track_index].segments[segment_index];
    let material_id = segment.material_id.as_str();
    if !(draft.materials.texts.iter()).any(|text| text.id.as_str() == material_id) {
        return Err(EditError::NotText);
    }
    let keyed = |property: &str| {
        POSITION_KEYS.contains(&property)
            || SCALE_KEYS.contains(&property)
            || ROTATION_KEYS.contains(&property)
    };
    if !key_offsets_where(segment, keyed).is_empty() {
        return Err(EditError::TextFit(
            "the clip's position, scale or rotation is keyed, so no one size fits it: fit it before it is keyed",
        ));
    }
    if segment.clip.rotation.rem_euclid(360.0) != 0.0 {
        return Err(EditError::TextFit(
            "the clip is turned: fit it with set_rotation 0, then turn it",
        ));
    }
    let Some(measured) = measured else {
        return Err(EditError::TextFit(
            "its letters could not be measured: it is a caption, has nothing to see, or its font is missing",
        ));
    };
    let Some([scale, place]) = text_fit(draft, &segment.clip, measured, area, stretch) else {
        return Err(EditError::TextFit(
            "the box has no size: width and height must be above 0",
        ));
    };
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    if stretch {
        segment.uniform_scale.on = false;
    }
    if segment.uniform_scale.on {
        segment.uniform_scale.value = scale[0];
    }
    (segment.clip.scale.x, segment.clip.scale.y) = (scale[0], scale[1]);
    (segment.clip.transform.x, segment.clip.transform.y) = (place[0], place[1]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Micros, SegmentId, TextInk};

    use crate::{EditError, Request, Session};

    fn ink() -> TextInk {
        TextInk {
            size: [220.0, 120.0],
            ink: [-100.0, -30.0, 100.0, 20.0],
            baselines: vec![20.0],
        }
    }

    fn fit(stretch: bool, height: f64, measured: Option<TextInk>) -> Request {
        Request::FitText {
            segment_id: SegmentId::new("t"),
            left: 0.0,
            top: 0.0,
            width: 1920.0,
            height,
            stretch,
            measured: measured.map(Box::new),
        }
    }

    fn titled() -> Session {
        let mut session = Session::open(Draft::empty("d"));
        let title: Request = serde_json::from_str(
            r#"{"op":"add_text","track_id":"x","segment_id":"t","material_id":"m","start":0,"duration":1000000,"content":"Hi","face":"A.ttf"}"#,
        )
        .unwrap();
        session.apply(0, &[title]).unwrap();
        session
    }

    #[test]
    fn a_title_is_fitted_in_its_shape_or_stretched_and_undone_as_one() {
        let mut session = titled();
        let before = session.draft().clone();
        let [width, height] = [before.canvas_config.width, before.canvas_config.height];
        assert_eq!([width, height], [1920, 1080]);
        let clip = |session: &Session| {
            session
                .draft()
                .tracks
                .iter()
                .find_map(|track| track.segments.first())
                .unwrap()
                .clone()
        };
        session
            .apply(1, &[fit(false, 1080.0, Some(ink()))])
            .unwrap();
        let kept = clip(&session);
        assert!(kept.uniform_scale.on);
        assert!((kept.uniform_scale.value - 9.6).abs() < 1e-9);
        session.apply(2, &[fit(true, 1080.0, Some(ink()))]).unwrap();
        let stretched = clip(&session);
        assert!(!stretched.uniform_scale.on);
        assert!((stretched.clip.scale.x - 9.6).abs() < 1e-9);
        assert!((stretched.clip.scale.y - 21.6).abs() < 1e-9);
        let boxed =
            cutlass_model::text_box(session.draft(), &stretched, Micros(0), &ink()).unwrap();
        for (edge, wanted) in boxed.ink.iter().zip([0.0, 0.0, 1920.0, 1080.0]) {
            assert!((edge - wanted).abs() < 1e-6, "{:?}", boxed.ink);
        }
        session.undo().unwrap();
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_title_that_cannot_be_fitted_says_why() {
        let refused = |session: &mut Session, request: Request| {
            let revision = session.revision();
            match session.apply(revision, &[request]) {
                Err(EditError::TextFit(why)) => why,
                other => panic!("{other:?}"),
            }
        };
        let mut session = titled();
        assert!(refused(&mut session, fit(false, 9.0, None)).contains("measured"));
        assert!(refused(&mut session, fit(false, 0.0, Some(ink()))).contains("above 0"));
        let turn = Request::SetRotation {
            segment_id: SegmentId::new("t"),
            degrees: 30.0,
        };
        session.apply(1, &[turn]).unwrap();
        assert!(refused(&mut session, fit(false, 9.0, Some(ink()))).contains("turned"));
    }
}
