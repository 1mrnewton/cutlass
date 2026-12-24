//! Failures the phone shells can match.
//!
//! A session failure stays the session's error. A folder, playhead, or cache
//! failure stays that crate's error. A path that leaves the project folder is
//! its own case, so the shell does not have to read a filesystem error to
//! learn that the sandbox refused it.

use std::fmt;

use cutlass_playback::PlayheadError;
use cutlass_session::EditError;
use cutlass_storage::StorageError;
use cutlass_store::StoreError;

/// Why a phone call did not change the open project, the playhead, or the cache.
#[derive(Debug)]
pub enum FfiError {
    /// The project folder could not be read or written.
    Store(StoreError),
    /// The session refused the revision, the request, or the history call.
    Edit(EditError),
    /// The playhead refused the call. The draft was not rewritten.
    Playhead(PlayheadError),
    /// The bundle or the cache has no published file for this id.
    Storage(StorageError),
    /// `name` is not inside the open project folder.
    PathEscapes {
        /// The path the phone asked for.
        name: String,
    },
    /// The call was refused before it reached the session: a file that
    /// cannot be imported, a library item with nothing to place, or a split
    /// too close to an edge. The draft is unchanged.
    Refused {
        /// Why, for the phone to show.
        reason: String,
    },
    /// The picture at that time could not be drawn.
    Frame {
        /// Why, for the phone to show.
        reason: String,
    },
}

impl fmt::Display for FfiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(error) => write!(formatter, "{error}"),
            Self::Edit(error) => write!(formatter, "{}", edit_cause(error)),
            Self::Playhead(error) => write!(formatter, "{error}"),
            Self::Storage(error) => write!(formatter, "{error}"),
            Self::PathEscapes { name } => {
                write!(formatter, "path {name} leaves the project folder")
            }
            Self::Refused { reason } | Self::Frame { reason } => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for FfiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Store(error) => Some(error),
            Self::Playhead(error) => Some(error),
            Self::Storage(error) => Some(error),
            Self::Edit(_)
            | Self::PathEscapes { .. }
            | Self::Refused { .. }
            | Self::Frame { .. } => None,
        }
    }
}

impl From<StoreError> for FfiError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

impl From<EditError> for FfiError {
    fn from(error: EditError) -> Self {
        Self::Edit(error)
    }
}

impl From<PlayheadError> for FfiError {
    fn from(error: PlayheadError) -> Self {
        Self::Playhead(error)
    }
}

impl From<StorageError> for FfiError {
    fn from(error: StorageError) -> Self {
        Self::Storage(error)
    }
}

fn edit_cause(error: &EditError) -> String {
    match error {
        EditError::RevisionMismatch { expected, actual } => {
            format!("revision {expected} is not the open revision {actual}")
        }
        EditError::MissingTrack { .. } => "the track is not on the draft".to_owned(),
        EditError::MissingSegment => "the segment is not on the draft".to_owned(),
        EditError::DuplicateSegment { .. } => {
            "the segment id is empty or already on the draft".to_owned()
        }
        EditError::LockedTrack => "the track is locked".to_owned(),
        EditError::Overlap { .. } => "segments on one track overlap".to_owned(),
        EditError::Speed(error) => format!("the speed mapping was refused: {error:?}"),
        EditError::WordShape => "the word columns do not match".to_owned(),
        EditError::Range(error) => format!("the time range was refused: {error:?}"),
        EditError::EmptyUndo => "there is nothing to undo".to_owned(),
        EditError::EmptyRedo => "there is nothing to redo".to_owned(),
        EditError::HistoryOpen => "a history transaction is already open".to_owned(),
        EditError::HistoryClosed => "no history transaction is open".to_owned(),
        EditError::UnknownAttribute => {
            "the track attribute is not mute, hide, lock, solo, or muted-by-solo".to_owned()
        }
        EditError::MissingMaterial => "the material is not on the draft".to_owned(),
        EditError::BeforeZero => "a clip cannot start before the timeline does".to_owned(),
        EditError::LaneKind => "that lane holds another kind of clip".to_owned(),
        EditError::SourceBounds => {
            "the clip cannot reach past the start or end of its media".to_owned()
        }
        EditError::DuplicateMaterial { .. } => "the material id is already in a pool".to_owned(),
        EditError::TransitionWindow => "the split falls inside a transition window".to_owned(),
        EditError::AlreadyLinked => "the segment is already linked".to_owned(),
        EditError::NotLinked => "the clip is not linked".to_owned(),
        EditError::TrackKind => "the track could not be added".to_owned(),
        EditError::TrackUsed { row, .. } => format!("that id is already a row's ({row})"),
        EditError::SolidColor => "pick a colour".to_owned(),
        EditError::RowKind { wants, .. } => format!("that clip goes on a {wants} row"),
        EditError::LaneIndex => "that kind of lane cannot go at that place".to_owned(),
        EditError::MainTrack => "the main track cannot be removed".to_owned(),
        EditError::DuplicateMark => "a marker is already there".to_owned(),
        EditError::DuplicateBeat => "a beat is already there".to_owned(),
        EditError::NotAudio => "a beat belongs on audio".to_owned(),
        EditError::NotVideo => "an extract belongs on video".to_owned(),
        EditError::NoSize => "the media has no size to frame it by".to_owned(),
        EditError::NoSound => "the clip has no sound".to_owned(),
        EditError::CleanVoiceIntensity => "Enhance voice's intensity is from 0 to 100".to_owned(),
        EditError::AlreadyExtracted => "the sound is already on its own clip".to_owned(),
        EditError::SoundNotSeparate => "the clip still has its sound".to_owned(),
        EditError::TemplateMark => "that template mark does not fit this clip".to_owned(),
        EditError::CompoundDepth => "compound clips nest at most 16 deep".to_owned(),
        EditError::ClosedTemplate => "a template stays one clip".to_owned(),
        EditError::Angle => "the rotation is not a finite number of degrees".to_owned(),
        EditError::Space => "the depth or a tilt is not a finite number".to_owned(),
        EditError::Solid => "the thickness, bend or wave is not one a card can take".to_owned(),
        EditError::EdgeColor => "the edge colour is not written #rrggbb".to_owned(),
        EditError::Lens => "the lens is not a finite length above 0 mm".to_owned(),
        EditError::Focus => {
            "the focus is not a finite depth, or the blur is not from 0 to 1".to_owned()
        }
        EditError::Blades => "the iris is not round (0) or 3 to 9 blades".to_owned(),
        EditError::CameraPreset => "that camera move is not in this version".to_owned(),
        EditError::Pivot => {
            "the pivot is not a finite number, or is too far from the picture".to_owned()
        }
        EditError::Position => "the position is not a finite number".to_owned(),
        EditError::Scale => "the scale must be greater than zero".to_owned(),
        EditError::Fade => "a fade cannot be negative".to_owned(),
        EditError::Volume => "the volume must be zero or more".to_owned(),
        EditError::Normalize => {
            "the loudness target is outside -40 to -5 LUFS, or the gain is past 30 dB".to_owned()
        }
        EditError::Voice => {
            "that voice is not one the app offers, or its amount is outside 0 to 1".to_owned()
        }
        EditError::SoundTarget => "a title, sticker, effect or filter has no sound".to_owned(),
        EditError::VoiceTarget => {
            "change a compound clip's voice on the clips inside it".to_owned()
        }
        EditError::Opacity => "the opacity must be from zero to one".to_owned(),
        EditError::MoveBlur => "the move blur must be from zero to four frames".to_owned(),
        EditError::ClipEdge => {
            "corners go from 0 to 8192 and a border from 0 to 256 pixels".to_owned()
        }
        EditError::ClipEdgeTarget => {
            "corners and a border belong on a video, photo or compound clip".to_owned()
        }
        EditError::MoveBlurTarget => "a sound or an effect has no picture to blur".to_owned(),
        EditError::KeyTime { .. } => "a keyframe must be on its clip".to_owned(),
        EditError::KeysUnread => "a keyframe on this clip is not a number".to_owned(),
        EditError::Matte => {
            "a matte must be another picture clip on this timeline, on a clip with a picture"
                .to_owned()
        }
        EditError::Frameless => "only a compound clip can be drawn frameless".to_owned(),
        EditError::NoKey => "no keyframe is there".to_owned(),
        EditError::FirstKey { .. } => {
            "a curve eases toward a keyframe, so it needs one before it".to_owned()
        }
        EditError::KeyName { .. } => "that setting cannot be keyed".to_owned(),
        EditError::KeyRange { range, .. } => format!("that keyframe takes {range}"),
        EditError::Graph { .. } => "that curve is not one the app offers".to_owned(),
        EditError::Animation | EditError::AnimationUnknown => {
            "that animation is not one the app offers".to_owned()
        }
        EditError::AnimationSide => "that animation is for the other side of the clip".to_owned(),
        EditError::AnimationText => "that animation belongs on text".to_owned(),
        EditError::NotText => "a text style belongs on text".to_owned(),
        EditError::OwnLens => {
            "a clip's own camera takes a lens of 10 to 200 mm, or 0 for none".to_owned()
        }
        EditError::TextFit(why) | EditError::Model(why) => (*why).to_owned(),
        EditError::NotShape => "a shape style belongs on a shape".to_owned(),
        EditError::ShapeStyle => {
            "that shape size, stroke, trim, corner, shadow, softness, frost or glass is out of range"
                .to_owned()
        }
        EditError::TextSize => "the text size must be greater than zero and at most 512".to_owned(),
        EditError::TextColor => "the text color is not a hex color".to_owned(),
        EditError::TextAlign => "text alignment is not left, center, or right".to_owned(),
        EditError::Relight => "that light is not one Relight offers".to_owned(),
        EditError::Reframe => "that shape or setting is not one Auto reframe offers".to_owned(),
        EditError::MotionBlur => "that blur is not one Motion blur offers".to_owned(),
        EditError::FlowRate => {
            "Optical flow fills a clip to 30, 50 or 60 frames a second".to_owned()
        }
        EditError::TextRange => "those letters are not in the text".to_owned(),
        EditError::LetterSpacing => "letter spacing must be from -1 to 4".to_owned(),
        EditError::LineSpacing => "line spacing must be greater than -1 and at most 4".to_owned(),
        EditError::LineWidth => "the line width must be from zero through 8192".to_owned(),
        EditError::TextFont => "the face is not a file name".to_owned(),
        EditError::TextFontAxes => "the face's axes are not written as tags and numbers".to_owned(),
        EditError::TextFontFeatures => {
            "the font features are not written as tags with 1 or 0".to_owned()
        }
        EditError::TextGradient => {
            "a gradient takes 2 to 8 stops, each #rrggbb at 0 to 1, and an angle".to_owned()
        }
        EditError::TextStyle => "that outline, shadow, or background is out of range".to_owned(),
        EditError::FreeLayer => {
            "arranging needs a picture clip and Free layer on in the project settings".to_owned()
        }
        EditError::TextEmpty => "type something to add text".to_owned(),
        EditError::UnknownEffect => "that effect is not in this version".to_owned(),
        EditError::Lut => "that file is not a 3D .cube table".to_owned(),
        EditError::Mask => "a mask number is out of its range".to_owned(),
        EditError::MaskArt => "that drawing does not fit the mask".to_owned(),
        EditError::MaskList => {
            "there is no mask at that place on the clip, or it already has eight masks".to_owned()
        }
        EditError::Track => "the track or its followers do not fit the clip".to_owned(),
        EditError::Compound => "that is not a compound clip played at its own speed".to_owned(),
        EditError::InsideProtocol => {
            "the draft inside names a format this version does not read".to_owned()
        }
        EditError::NotEffect => "a strength belongs on an effect, filter, or adjustment".to_owned(),
        EditError::EffectTarget => "an effect goes on a picture clip".to_owned(),
        EditError::MaskTarget { wants, .. } => format!("a mask goes on a {wants} clip"),
        EditError::EffectStrength => "the strength must be from zero to one".to_owned(),
        EditError::UnknownControl { .. } => "the effect has no such control".to_owned(),
        EditError::ControlRange { range, .. } => format!("that control takes {range}"),
        EditError::EffectFit => "this effect has no animation to fit to its clip".to_owned(),
        EditError::RecipeStrength => {
            "this effect's strength is set by its own controls, such as intensity".to_owned()
        }
        EditError::CanvasColor => "the canvas color is not a hex color".to_owned(),
        EditError::CanvasSize => "the canvas side must be from 1 to 7680".to_owned(),
        EditError::CanvasRatio => "the canvas ratio is not a project ratio".to_owned(),
        EditError::Letterbox => "a letterbox belongs on a picture".to_owned(),
        EditError::LetterboxBlur => "the blur is not a fraction from 0 through 1".to_owned(),
        EditError::LetterboxPattern => "the background design has a color or setting it cannot use".to_owned(),
        EditError::FrameRate => "the frame rate is not a project rate".to_owned(),
        EditError::ColorSpace => "the color space is not a project color space".to_owned(),
        EditError::Mastering => {
            "the ceiling is -24 to 0 dBTP and the loudness target -40 to -5 LUFS".to_owned()
        }
        EditError::ShortSource { .. } => {
            "the clip's source range is shorter than the clip".to_owned()
        }
        EditError::FreezeRange { .. } => {
            "the held frame is outside the part of the media the clip plays".to_owned()
        }
        EditError::ShortMedia { .. } => "the new media is too short for a clip".to_owned(),
        EditError::NoGroup { .. } => "the clip is in no group".to_owned(),
        EditError::TooLong => "a clip would end past 24 hours".to_owned(),
        EditError::NothingToSlip => "that clip has no media to slip".to_owned(),
        EditError::Multicam(why) => why.to_string(),
        EditError::Flatten(why) => why.to_string(),
        EditError::Roll(why) => why.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    #[test]
    fn a_session_error_keeps_its_cause() {
        let error = FfiError::from(EditError::RevisionMismatch {
            expected: 0,
            actual: 2,
        });
        assert!(matches!(
            error,
            FfiError::Edit(EditError::RevisionMismatch {
                expected: 0,
                actual: 2
            })
        ));
        assert_eq!(error.to_string(), "revision 0 is not the open revision 2");
        assert!(error.source().is_none());
    }

    #[test]
    fn extract_audio_names_why_it_was_refused() {
        assert_eq!(
            FfiError::from(EditError::NotVideo).to_string(),
            "an extract belongs on video"
        );
        assert_eq!(
            FfiError::from(EditError::NoSound).to_string(),
            "the clip has no sound"
        );
        assert_eq!(
            FfiError::from(EditError::AlreadyExtracted).to_string(),
            "the sound is already on its own clip"
        );
        assert_eq!(
            FfiError::from(EditError::SoundNotSeparate).to_string(),
            "the clip still has its sound"
        );
        assert_eq!(
            FfiError::from(EditError::Position).to_string(),
            "the position is not a finite number"
        );
        assert_eq!(
            FfiError::from(EditError::Scale).to_string(),
            "the scale must be greater than zero"
        );
        assert_eq!(
            FfiError::from(EditError::Fade).to_string(),
            "a fade cannot be negative"
        );
        assert_eq!(
            FfiError::from(EditError::Opacity).to_string(),
            "the opacity must be from zero to one"
        );
        assert_eq!(
            FfiError::from(EditError::MoveBlur).to_string(),
            "the move blur must be from zero to four frames"
        );
        assert_eq!(
            FfiError::from(EditError::MoveBlurTarget).to_string(),
            "a sound or an effect has no picture to blur"
        );
        assert_eq!(
            FfiError::from(EditError::Matte).to_string(),
            "a matte must be another picture clip on this timeline, on a clip with a picture"
        );
        assert_eq!(
            FfiError::from(EditError::Frameless).to_string(),
            "only a compound clip can be drawn frameless"
        );
        assert_eq!(
            FfiError::from(EditError::NotText).to_string(),
            "a text style belongs on text"
        );
        assert_eq!(
            FfiError::from(EditError::TextSize).to_string(),
            "the text size must be greater than zero and at most 512"
        );
        assert_eq!(
            FfiError::from(EditError::TextColor).to_string(),
            "the text color is not a hex color"
        );
        assert_eq!(
            FfiError::from(EditError::TextAlign).to_string(),
            "text alignment is not left, center, or right"
        );
        assert_eq!(
            FfiError::from(EditError::LetterSpacing).to_string(),
            "letter spacing must be from -1 to 4"
        );
        assert_eq!(
            FfiError::from(EditError::LineSpacing).to_string(),
            "line spacing must be greater than -1 and at most 4"
        );
        assert_eq!(
            FfiError::from(EditError::LineWidth).to_string(),
            "the line width must be from zero through 8192"
        );
        assert_eq!(
            FfiError::from(EditError::TextFont).to_string(),
            "the face is not a file name"
        );
        assert_eq!(
            FfiError::from(EditError::CanvasColor).to_string(),
            "the canvas color is not a hex color"
        );
        assert_eq!(
            FfiError::from(EditError::CanvasSize).to_string(),
            "the canvas side must be from 1 to 7680"
        );
        assert_eq!(
            FfiError::from(EditError::CanvasRatio).to_string(),
            "the canvas ratio is not a project ratio"
        );
        assert_eq!(
            FfiError::from(EditError::Letterbox).to_string(),
            "a letterbox belongs on a picture"
        );
        assert_eq!(
            FfiError::from(EditError::FrameRate).to_string(),
            "the frame rate is not a project rate"
        );
        assert_eq!(
            FfiError::from(EditError::ColorSpace).to_string(),
            "the color space is not a project color space"
        );
    }

    #[test]
    fn a_track_that_cannot_be_added_names_the_cause() {
        let error = FfiError::from(EditError::TrackKind);
        assert_eq!(error.to_string(), "the track could not be added");
    }

    #[test]
    fn a_path_escape_names_the_path() {
        let error = FfiError::PathEscapes {
            name: "../secret".to_owned(),
        };
        assert_eq!(
            error.to_string(),
            "path ../secret leaves the project folder"
        );
    }
}
