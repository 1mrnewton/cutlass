use cutlass_model::{Crop, Draft, MaterialRef, MaterialVideo, SegmentId};

use super::locate;
use super::{EditError, ensure_unlocked};
use crate::request::{CanvasFit, FitFocus};

/// Frame the clip on the canvas: crop its media to the canvas's shape about
/// the middle to fill it, or take the crop off to fit it. A picture is
/// drawn fitted to the canvas, so the crop alone decides whether it covers
/// it; its scale and keys stay, and count from that framing. A fill is
/// about `focus` where it names a point.
pub fn set_fit(
    draft: &mut Draft,
    segment_id: &SegmentId,
    fit: CanvasFit,
    focus: Option<FitFocus>,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let material_id = &draft.tracks[track_index].segments[segment_index].material_id;
    let media = match draft.materials.get(material_id.as_str()) {
        Some(MaterialRef::Video(video)) => (f64::from(video.width), f64::from(video.height)),
        Some(MaterialRef::Draft(compound)) => {
            compound.draft.as_deref().map_or((0.0, 0.0), |inside| {
                (
                    f64::from(inside.canvas_config.width),
                    f64::from(inside.canvas_config.height),
                )
            })
        }
        Some(_) => return Err(EditError::NotVideo),
        None => return Err(EditError::MissingMaterial),
    };
    let canvas = (
        f64::from(draft.canvas_config.width),
        f64::from(draft.canvas_config.height),
    );
    let crop = match fit {
        CanvasFit::Fill => {
            let point = match focus {
                Some(FitFocus::At([x, y])) => (x, y),
                Some(FitFocus::Found(_)) | None => (0.5, 0.5),
            };
            about(canvas, media, point).ok_or(EditError::NoSize)?
        }
        CanvasFit::Fit if media.0 > 0.0 && media.1 > 0.0 => Crop::default(),
        CanvasFit::Fit => return Err(EditError::NoSize),
    };
    set_crop(draft, segment_id, crop)
}

/// The largest crop of a `media` picture with `canvas`'s shape whose middle
/// is as near `point` (fractions from the top left) as the edges let.
fn about(canvas: (f64, f64), media: (f64, f64), point: (f64, f64)) -> Option<Crop> {
    let first = Crop::window(canvas, media, (0.0, 0.0))?;
    let along = |size: f64, middle: f64| {
        let room = 1.0 - size;
        if room > 1e-9 && middle.is_finite() && (middle - 0.5).abs() > 1e-9 {
            (middle - size / 2.0) / room
        } else {
            0.5
        }
    };
    let at = (
        along(first.upper_right_x, point.0),
        along(first.lower_left_y, point.1),
    );
    Crop::window(canvas, media, at)
}

/// `crop`, made on a picture `old` wide and high, for a picture `new` wide
/// and high put in its place.
///
/// A picture of the same shape takes the crop as it is. One of another
/// shape takes a window of the shape the crop showed, so the clip covers
/// what it covered, a canvas it filled for one: as much of the largest such
/// window as the crop was of its own, about the same middle as the edges
/// let. The crop's own fractions on another shape would show another shape,
/// a strip of a tall picture where a wide one filled the canvas. No crop,
/// one that is not an upright box, and a picture with no size stay as they
/// are.
pub(super) fn refit(crop: Crop, old: (f64, f64), new: (f64, f64)) -> Crop {
    let sized = [old.0, old.1, new.0, new.1]
        .iter()
        .all(|size| size.is_finite() && *size > 0.0);
    if !sized || crop == Crop::default() || (old.0 * new.1 - old.1 * new.0).abs() < 0.5 {
        return crop;
    }
    let near = |one: f64, other: f64| (one - other).abs() <= 1e-9;
    let upright = near(crop.upper_left_x, crop.lower_left_x)
        && near(crop.upper_right_x, crop.lower_right_x)
        && near(crop.upper_left_y, crop.upper_right_y)
        && near(crop.lower_left_y, crop.lower_right_y);
    let (left, top) = (crop.upper_left_x, crop.upper_left_y);
    let (across, down) = (crop.upper_right_x - left, crop.lower_left_y - top);
    if !upright || across <= 1e-9 || down <= 1e-9 {
        return crop;
    }
    let shown = (across * old.0, down * old.1);
    let middle = (left + across / 2.0, top + down / 2.0);
    let (Some(most_old), Some(most_new)) = (
        Crop::window(shown, old, (0.0, 0.0)),
        Crop::window(shown, new, (0.0, 0.0)),
    ) else {
        return crop;
    };
    // How much of the largest window of its shape the crop was.
    let part = (across / most_old.upper_right_x)
        .min(down / most_old.lower_left_y)
        .clamp(0.0, 1.0);
    if part > 1.0 - 1e-9 {
        // All of it: the fill of that shape, as Fill frames it.
        return about(shown, new, middle).unwrap_or(crop);
    }
    let (across, down) = (most_new.upper_right_x * part, most_new.lower_left_y * part);
    let left = (middle.0 - across / 2.0).clamp(0.0, 1.0 - across);
    let top = (middle.1 - down / 2.0).clamp(0.0, 1.0 - down);
    Crop {
        upper_left_x: left,
        upper_left_y: top,
        upper_right_x: left + across,
        upper_right_y: top,
        lower_left_x: left,
        lower_left_y: top + down,
        lower_right_x: left + across,
        lower_right_y: top + down,
    }
}

/// Store the crop quad. Ratio and scale stay as they were. A corner that
/// is not a number is refused: it would be written as null, and the project
/// would not open again.
pub fn set_crop(draft: &mut Draft, segment_id: &SegmentId, crop: Crop) -> Result<(), EditError> {
    let corners = [
        crop.upper_left_x,
        crop.upper_left_y,
        crop.upper_right_x,
        crop.upper_right_y,
        crop.lower_left_x,
        crop.lower_left_y,
        crop.lower_right_x,
        crop.lower_right_y,
    ];
    if corners.iter().any(|corner| !corner.is_finite()) {
        return Err(EditError::Position);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let material_id = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    let material_id = super::own::own(draft, track_index, segment_index, &material_id)?;
    if material_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if let Some(video) = draft
        .materials
        .videos
        .iter_mut()
        .find(|video| video.id == material_id)
    {
        let ratio = video.crop_ratio.clone();
        let scale = video.crop_scale;
        video.crop = crop;
        video.crop_ratio = ratio;
        video.crop_scale = scale;
        return Ok(());
    }
    if let Some(compound) = draft
        .materials
        .drafts
        .iter_mut()
        .find(|compound| compound.id == material_id)
    {
        // The file keeps no crop for a compound's whole picture.
        let whole = Crop {
            upper_right_x: 1.0,
            lower_left_y: 1.0,
            lower_right_x: 1.0,
            lower_right_y: 1.0,
            ..Crop::default()
        };
        compound.crop = if crop == whole { Crop::default() } else { crop };
        return Ok(());
    }
    if draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    draft.materials.videos.push(MaterialVideo {
        id: material_id,
        crop,
        ..MaterialVideo::default()
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Crop, Draft, MaterialAudio, MaterialDraft, MaterialId, MaterialVideo, Segment, TimeRange,
        Track, TrackAttribute, TrackId, TrackType,
    };

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    fn middle() -> Crop {
        Crop {
            upper_left_x: 0.25,
            upper_left_y: 0.25,
            upper_right_x: 0.75,
            upper_right_y: 0.25,
            lower_left_x: 0.25,
            lower_left_y: 0.75,
            lower_right_x: 0.75,
            lower_right_y: 0.75,
        }
    }

    #[test]
    fn a_crop_stays_on_the_video_and_on_a_compound() {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("picture");
        video.crop_ratio = "16:9".to_owned();
        video.crop_scale = 2.0;
        draft.materials.videos.push(video);
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("nest"),
            ..MaterialDraft::default()
        });
        let mut compound = Track::main("compound");
        compound.kind = TrackType::Composition;
        compound.segments.push(Segment::new(
            "compound",
            "nest",
            TimeRange::new(0, 1_000_000),
        ));
        draft.tracks.push(compound);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        let mut session = Session::open(draft);

        session
            .apply(
                0,
                &[Request::SetCrop {
                    segment_id: "picture".into(),
                    crop: middle(),
                }],
            )
            .unwrap();
        let video = &session.draft().materials.videos[0];
        assert_eq!(video.crop, middle());
        assert_eq!(video.crop_ratio, "16:9");
        assert_eq!(video.crop_scale, 2.0);
        assert_eq!(
            session.draft().tracks[0].segments[0].target,
            TimeRange::new(0, 1_000_000)
        );

        session
            .apply(
                1,
                &[Request::SetCrop {
                    segment_id: "compound".into(),
                    crop: middle(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().materials.drafts[0].crop, middle());
        assert_eq!(session.draft().materials.videos.len(), 1);

        let error = session
            .apply(
                2,
                &[Request::SetCrop {
                    segment_id: "tone".into(),
                    crop: middle(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::duplicate_material("tone"));
        assert!(
            session
                .draft()
                .materials
                .videos
                .iter()
                .all(|video| video.id.as_str() != "tone")
        );

        session
            .apply(
                2,
                &[Request::SetTrackAttribute {
                    track_id: TrackId::new("main"),
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let error = session
            .apply(
                3,
                &[Request::SetCrop {
                    segment_id: "picture".into(),
                    crop: Crop::default(),
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft().materials.videos[0].crop, middle());

        let before = session.draft().clone();
        let error = session
            .apply(
                3,
                &[
                    Request::SetCrop {
                        segment_id: "compound".into(),
                        crop: Crop::default(),
                    },
                    Request::SetCrop {
                        segment_id: "missing".into(),
                        crop: middle(),
                    },
                ],
            )
            .unwrap_err();
        assert_eq!(error, EditError::MissingSegment);
        assert_eq!(session.draft(), &before);
    }

    /// A 9:16 canvas with three clips of one 720x900 picture, a compound of
    /// a 1920x1080 draft, and a sound.
    fn framing() -> Session {
        let mut draft = Draft::empty("D");
        draft.canvas_config.width = 1080;
        draft.canvas_config.height = 1920;
        draft.tracks[0].id = TrackId::new("main");
        draft.config.maintrack_adsorb = false;
        let mut video = MaterialVideo::new("blond");
        video.width = 720;
        video.height = 900;
        draft.materials.videos.push(video);
        for (index, id) in ["a", "b"].into_iter().enumerate() {
            let start = i64::try_from(index).unwrap() * 1_000_000;
            draft.tracks[0].segments.push(Segment::new(
                id,
                "blond",
                TimeRange::new(start, 1_000_000),
            ));
        }
        draft.materials.videos.push(MaterialVideo::new("sizeless"));
        draft.tracks[0].segments.push(Segment::new(
            "c",
            "sizeless",
            TimeRange::new(2_000_000, 1_000_000),
        ));
        let mut inside = Draft::empty("inside");
        inside.canvas_config.width = 1920;
        inside.canvas_config.height = 1080;
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("nest"),
            draft: Some(Box::new(inside)),
            ..MaterialDraft::default()
        });
        let mut compound = Track::main("compound");
        compound.kind = TrackType::Composition;
        compound
            .segments
            .push(Segment::new("nested", "nest", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(compound);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("tone"),
            ..MaterialAudio::default()
        });
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("tone", "tone", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        Session::open(draft)
    }

    fn crop_of(session: &Session, segment_id: &str) -> Crop {
        let draft = session.draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == segment_id)
            .unwrap();
        match draft.materials.get(segment.material_id.as_str()) {
            Some(cutlass_model::MaterialRef::Video(video)) => video.crop,
            Some(cutlass_model::MaterialRef::Draft(compound)) => compound.crop,
            _ => panic!("no picture"),
        }
    }

    #[test]
    fn a_fill_is_about_its_focus_as_far_as_the_edges_let() {
        use crate::request::{CanvasFit, FitFocus, FocusOn};
        // A 9:16 portrait on a 16:9 canvas shows under a third of its height.
        let filled = |focus: Option<FitFocus>| {
            let mut draft = Draft::empty("D");
            draft.canvas_config.width = 1920;
            draft.canvas_config.height = 1080;
            let mut video = MaterialVideo::new("tall");
            (video.width, video.height) = (1080, 1920);
            draft.materials.videos.push(video);
            draft.tracks[0]
                .segments
                .push(Segment::new("a", "tall", TimeRange::new(0, 1_000_000)));
            let mut session = Session::open(draft);
            let segment_id = "a".into();
            let fit = CanvasFit::Fill;
            session
                .apply(
                    0,
                    &[Request::SetFit {
                        segment_id,
                        fit,
                        focus,
                    }],
                )
                .unwrap();
            let crop = session.draft().materials.videos[0].crop;
            assert!(crop.upper_left_x.abs() < 1e-9 && (crop.upper_right_x - 1.0).abs() < 1e-9);
            (crop.upper_left_y, crop.lower_left_y)
        };
        let shown = 0.316_406_25;
        let near = |(top, bottom): (f64, f64), middle: f64| {
            (top - (middle - shown / 2.0)).abs() < 1e-9
                && (bottom - (middle + shown / 2.0)).abs() < 1e-9
        };
        assert!(near(filled(Some(FitFocus::At([0.5, 0.25]))), 0.25));
        assert!(near(filled(Some(FitFocus::At([0.5, 0.02]))), shown / 2.0));
        assert!(near(filled(None), 0.5));
        assert_eq!(filled(None), filled(Some(FitFocus::At([0.2, 0.5]))));
        assert_eq!(filled(None), filled(Some(FitFocus::Found(FocusOn::Faces))));
        for (json, focus) in [
            (r#","focus":"faces""#, Some(FitFocus::Found(FocusOn::Faces))),
            (r#","focus":[0.5,0.25]"#, Some(FitFocus::At([0.5, 0.25]))),
            ("", None),
        ] {
            let json = format!(r#"{{"op":"set_fit","segment_id":"a","fit":"fill"{json}}}"#);
            let asked: Request = serde_json::from_str(&json).unwrap();
            assert!(matches!(asked, Request::SetFit { focus: read, .. } if read == focus));
        }
    }

    fn fit(segment_id: &str, fit: crate::request::CanvasFit) -> Request {
        Request::SetFit {
            segment_id: segment_id.into(),
            fit,
            focus: None,
        }
    }

    #[test]
    fn fill_crops_to_the_canvas_shape_and_fit_takes_it_off_on_that_clip_alone() {
        use crate::request::CanvasFit;
        let mut session = framing();
        session.apply(0, &[fit("a", CanvasFit::Fill)]).unwrap();
        // The middle 0.703 of the 720x900 picture's width is 9:16.
        let crop = crop_of(&session, "a");
        let across = crop.upper_right_x - crop.upper_left_x;
        let down = crop.lower_left_y - crop.upper_left_y;
        assert!((across * 720.0 / (down * 900.0) - 1080.0 / 1920.0).abs() < 1e-12);
        assert!((crop.upper_left_x - (1.0 - across) / 2.0).abs() < 1e-12);
        // The other clip of the same picture keeps its own framing.
        assert_eq!(crop_of(&session, "b"), Crop::default());
        // A compound fills by its own canvas's shape.
        session.apply(1, &[fit("nested", CanvasFit::Fill)]).unwrap();
        let crop = crop_of(&session, "nested");
        let across = crop.upper_right_x - crop.upper_left_x;
        assert!((across * 1920.0 / 1080.0 - 1080.0 / 1920.0).abs() < 1e-12);
        // Fit takes the crop off; undo brings the fill back in one step.
        session.apply(2, &[fit("a", CanvasFit::Fit)]).unwrap();
        assert_eq!(crop_of(&session, "a"), Crop::default());
        session.undo().unwrap();
        assert_ne!(crop_of(&session, "a"), Crop::default());
    }

    #[test]
    fn framing_a_clip_with_no_size_or_no_picture_is_refused_and_changes_nothing() {
        use crate::request::CanvasFit;
        let mut session = framing();
        let before = session.draft().clone();
        for (segment_id, refusal) in [
            ("c", EditError::NoSize),
            ("tone", EditError::NotVideo),
            ("ghost", EditError::MissingSegment),
        ] {
            for how in [CanvasFit::Fill, CanvasFit::Fit] {
                let error = session
                    .apply(0, &[fit("a", CanvasFit::Fill), fit(segment_id, how)])
                    .unwrap_err();
                assert_eq!(error, refusal, "{segment_id} {how:?}");
                assert_eq!(session.draft(), &before);
            }
        }
        // The request is read from the agent's words.
        let parsed: Request =
            serde_json::from_str(r#"{"op":"set_fit","segment_id":"a","fit":"fill"}"#).unwrap();
        assert_eq!(parsed, fit("a", CanvasFit::Fill));
        assert!(
            serde_json::from_str::<Request>(r#"{"op":"set_fit","segment_id":"a","fit":"cover"}"#)
                .is_err()
        );
    }
}
