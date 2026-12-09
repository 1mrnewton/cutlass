use cutlass_model::{Cover, Draft, Mastering};

/// Store the project name. Surrounding whitespace is dropped.
///
/// An empty name stays empty. The canvas, the frame rate, and the color
/// space stay.
pub fn set_project_name(draft: &mut Draft, name: &str) {
    draft.name = name.trim().to_owned();
}

/// Store the project's cover, or take it away. Nothing else changes.
pub fn set_cover(draft: &mut Draft, cover: Option<Cover>) {
    draft.cover = cover;
}

/// Store how the project's sound is mastered. A ceiling or target out of
/// range is refused and nothing changes; keys a later build stored stay.
pub fn set_mastering(
    draft: &mut Draft,
    ceiling: Option<f32>,
    loudness: Option<f32>,
) -> Result<(), super::EditError> {
    let mastering = Mastering {
        ceiling,
        loudness,
        rest: draft.mastering.rest.clone(),
    };
    if !mastering.in_range() {
        return Err(super::EditError::Mastering);
    }
    draft.mastering = mastering;
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Cover, Draft, Micros};

    use crate::request::Request;
    use crate::session::Session;

    #[test]
    fn a_project_name_is_stored_and_the_frame_stays() {
        let mut session = Session::open(Draft::empty("D"));
        let width = session.draft().canvas_config.width;
        let space = session.draft().color_space;
        let fps = session.draft().fps;
        session
            .apply(
                0,
                &[Request::SetProjectName {
                    name: "  Cut  ".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().name, "Cut");
        assert_eq!(session.draft().canvas_config.width, width);
        assert_eq!(session.draft().color_space, space);
        assert_eq!(session.draft().fps, fps);

        session
            .apply(
                1,
                &[Request::SetProjectName {
                    name: " \n ".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().name, "");
        session.undo().unwrap();
        assert_eq!(session.draft().name, "Cut");
        assert_eq!(session.draft().canvas_config.width, width);
    }

    #[test]
    fn a_cover_is_stored_taken_away_and_undone() {
        let mut session = Session::open(Draft::empty("D"));
        let frame = Cover::Frame {
            time: Micros(2_000_000),
        };
        session
            .apply(
                0,
                &[Request::SetCover {
                    cover: Some(frame.clone()),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().cover, Some(frame.clone()));
        session
            .apply(1, &[Request::SetCover { cover: None }])
            .unwrap();
        assert_eq!(session.draft().cover, None);
        session.undo().unwrap();
        assert_eq!(session.draft().cover, Some(frame));
    }

    #[test]
    fn mastering_is_stored_undone_and_refused_out_of_range() {
        use cutlass_model::Mastering;

        use crate::edit::EditError;

        let mut session = Session::open(Draft::empty("D"));
        assert_eq!(session.draft().mastering, Mastering::default());
        session
            .apply(
                0,
                &[Request::SetMastering {
                    ceiling: Some(-2.0),
                    loudness: Some(-14.0),
                }],
            )
            .unwrap();
        assert_eq!(session.draft().mastering.ceiling, Some(-2.0));
        assert_eq!(session.draft().mastering.loudness, Some(-14.0));
        // The limiter off.
        session
            .apply(
                1,
                &[Request::SetMastering {
                    ceiling: None,
                    loudness: None,
                }],
            )
            .unwrap();
        assert_eq!(session.draft().mastering.ceiling, None);
        session.undo().unwrap();
        assert_eq!(session.draft().mastering.ceiling, Some(-2.0));
        let before = session.draft().clone();
        for (ceiling, loudness) in [
            (Some(0.5), None),
            (Some(-25.0), None),
            (Some(f32::NAN), None),
            (None, Some(-4.0)),
            (None, Some(-41.0)),
            (None, Some(f32::INFINITY)),
        ] {
            let error = session
                .apply(3, &[Request::SetMastering { ceiling, loudness }])
                .unwrap_err();
            assert_eq!(error, EditError::Mastering, "{ceiling:?} {loudness:?}");
        }
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn set_mastering_reads_from_json_with_the_default_ceiling() {
        let request: Request =
            serde_json::from_str(r#"{"op":"set_mastering","loudness":-14}"#).unwrap();
        assert_eq!(
            request,
            Request::SetMastering {
                ceiling: Some(-1.0),
                loudness: Some(-14.0)
            }
        );
        let off: Request =
            serde_json::from_str(r#"{"op":"set_mastering","ceiling":null}"#).unwrap();
        assert_eq!(
            off,
            Request::SetMastering {
                ceiling: None,
                loudness: None
            }
        );
    }
}
