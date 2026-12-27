//! The canvas ratios and backgrounds the phone offers.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use cutlass_model::{CanvasPattern, Draft, MaterialId, MaterialRef, SegmentId};
use cutlass_session::{CANVAS_SHAPES, Request, canvas_for};

use crate::FfiError;
use crate::media::fresh;

/// The swatches the background picker shows, as `#RRGGBB`.
pub const BACKGROUND_COLORS: [&str; 12] = [
    "#000000", "#FFFFFF", "#808080", "#E5484D", "#F76B15", "#FFC53D", "#46A758", "#12A594",
    "#0090FF", "#6E56CF", "#D6409F", "#8D6E63",
];

/// The blur strengths the background picker shows, weakest first, as a
/// fraction of the canvas's short side.
pub const BACKGROUND_BLURS: [f64; 4] = [0.02, 0.05, 0.1, 0.2];

/// What fills the canvas around the pictures on the main lane.
#[derive(Clone, Debug, PartialEq)]
pub enum PhoneBackground {
    /// Nothing: the canvas is clear and shows black.
    None,
    /// The project color, `#RRGGBB`.
    Color(String),
    /// Every main picture over a blurred copy of itself.
    Blur(f64),
    /// Every main picture over the drawn background of this name, one of
    /// [`background_designs`].
    Pattern(String),
}

/// A drawn background the picker offers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackgroundDesign {
    /// What [`PhoneBackground::Pattern`] takes, and the tile's label.
    pub name: String,
    /// The picker section it sits in, such as Gradients or Holiday.
    pub group: String,
}

/// Every drawn background, in picker order.
pub fn background_designs() -> Vec<BackgroundDesign> {
    cutlass_backgrounds::presets()
        .iter()
        .map(|preset| BackgroundDesign {
            name: preset.name.clone(),
            group: preset.group.clone(),
        })
        .collect()
}

/// The drawn background `name` as opaque RGBA, `width` by `height`, for
/// its picker tile. `None` for a name the app does not ship.
pub fn background_design_poster(name: &str, width: u32, height: u32) -> Option<Vec<u8>> {
    let preset = cutlass_backgrounds::presets()
        .iter()
        .find(|preset| preset.name == name)?;
    Some(cutlass_backgrounds::draw(&preset.pattern, width, height))
}

/// One ratio in the picker and the frame it gives this project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneRatio {
    /// What the draft stores, such as `original` or `9:16`.
    pub ratio: String,
    pub label: String,
    pub width: i32,
    pub height: i32,
    /// The canvas has this ratio now.
    pub chosen: bool,
}

/// Original first, then every named shape, each sized for `draft`. The
/// chosen one is the canvas as it is: an Original canvas keeps the size it
/// took from the first picture even after that picture is replaced or
/// moved, and the phone draws its boxes on that canvas.
pub fn phone_ratios(draft: &Draft) -> Vec<PhoneRatio> {
    let config = &draft.canvas_config;
    let chosen = config.ratio.as_str();
    std::iter::once("original")
        .chain(CANVAS_SHAPES.iter().map(|shape| shape.ratio))
        .filter_map(|ratio| canvas_for(draft, ratio).ok())
        .map(|shape| {
            let chosen = shape.ratio == chosen;
            let (width, height) = if chosen && config.width > 0 && config.height > 0 {
                (config.width, config.height)
            } else {
                (shape.width, shape.height)
            };
            PhoneRatio {
                ratio: shape.ratio.to_owned(),
                label: if shape.ratio == "original" {
                    "Original".to_owned()
                } else {
                    shape.ratio.to_owned()
                },
                width,
                height,
                chosen,
            }
        })
        .collect()
}

/// The ratios a new project can start in: the editor's own list, sized for
/// a project with nothing in it, none of them chosen yet.
pub fn new_project_ratios() -> Vec<PhoneRatio> {
    phone_ratios(&Draft::empty("new"))
        .into_iter()
        .map(|ratio| PhoneRatio {
            chosen: false,
            ..ratio
        })
        .collect()
}

/// Write a new empty project under `root` whose canvas has `ratio`, one of
/// [`new_project_ratios`], and return its folder.
pub fn create_project_in(root: &Path, ratio: &str) -> Result<PathBuf, FfiError> {
    let shape = canvas_for(&Draft::empty("new"), ratio)?;
    Ok(cutlass_store::create_project_sized(
        root,
        shape.width,
        shape.height,
        shape.ratio,
    )?)
}

/// The background the panel shows as chosen: a blur when every main
/// picture has the same one, else the project color.
pub fn phone_background(draft: &Draft) -> PhoneBackground {
    let blurs: Vec<Option<f64>> = main_pictures(draft)
        .iter()
        .map(|segment_id| blur_of(draft, segment_id))
        .collect();
    if let Some(Some(first)) = blurs.first()
        && blurs.iter().all(|blur| *blur == Some(*first))
    {
        return PhoneBackground::Blur(*first);
    }
    let patterns: Vec<Option<String>> = main_pictures(draft)
        .iter()
        .map(|segment_id| pattern_of(draft, segment_id))
        .collect();
    if let Some(Some(first)) = patterns.first()
        && patterns.iter().all(|name| name.as_ref() == Some(first))
    {
        return PhoneBackground::Pattern(first.clone());
    }
    match draft.canvas_config.background.as_deref() {
        Some(color) if !color.is_empty() => PhoneBackground::Color(color.to_owned()),
        _ => PhoneBackground::None,
    }
}

/// The requests that give the canvas `background`, as one step.
///
/// A color is the project color, and the main pictures lose their own
/// backdrops so it shows. A blur or a drawn background goes on every main
/// picture; with none there, or a name the app does not ship, it is
/// refused.
pub(crate) fn background_requests(
    draft: &Draft,
    background: &PhoneBackground,
    taken: &HashSet<String>,
) -> Option<Vec<Request>> {
    let pictures = main_pictures(draft);
    match background {
        PhoneBackground::Blur(blur) => {
            if pictures.is_empty() {
                return None;
            }
            let mut taken = taken.clone();
            Some(
                pictures
                    .into_iter()
                    .map(|segment_id| {
                        let canvas_id = fresh(&taken, "canvas");
                        taken.insert(canvas_id.clone());
                        Request::SetLetterboxBlur {
                            segment_id,
                            blur: Some(*blur),
                            canvas_id: MaterialId::new(canvas_id),
                        }
                    })
                    .collect(),
            )
        }
        PhoneBackground::Pattern(name) => {
            let preset = cutlass_backgrounds::presets()
                .iter()
                .find(|preset| preset.name == *name)?;
            if pictures.is_empty() {
                return None;
            }
            let mut taken = taken.clone();
            Some(
                pictures
                    .into_iter()
                    .map(|segment_id| {
                        let canvas_id = fresh(&taken, "canvas");
                        taken.insert(canvas_id.clone());
                        Request::SetLetterboxPattern {
                            segment_id,
                            pattern: Some(preset.pattern.clone()),
                            canvas_id: MaterialId::new(canvas_id),
                        }
                    })
                    .collect(),
            )
        }
        PhoneBackground::None | PhoneBackground::Color(_) => {
            let color = match background {
                PhoneBackground::Color(color) => color.clone(),
                _ => String::new(),
            };
            let mut requests = vec![Request::SetCanvasBackground { color }];
            requests.extend(
                pictures
                    .into_iter()
                    .map(|segment_id| Request::SetLetterboxBlur {
                        segment_id,
                        blur: None,
                        canvas_id: MaterialId::new(""),
                    }),
            );
            Some(requests)
        }
    }
}

/// The request that puts what is behind every main picture of `draft`
/// behind the picture `segment_id` as well, once it is on the main lane: a
/// blur or a drawn background sits on each clip, where a color is the
/// project's. `None` when they have neither, or not all the same. A drawn
/// background is copied as stored, so the new clip matches the others
/// though the app's own list has changed.
///
/// A file made elsewhere can hold a blur no request takes. One above 1 is
/// drawn as 1, so the new clip gets 1 and looks the same; one below 0 is
/// drawn as no blur at all, so the new clip gets none.
pub(crate) fn same_background(
    draft: &Draft,
    segment_id: &SegmentId,
    taken: &HashSet<String>,
) -> Option<Request> {
    let segment_id = segment_id.clone();
    let canvas_id = MaterialId::new(fresh(taken, "canvas"));
    match phone_background(draft) {
        PhoneBackground::Blur(blur) if blur.is_finite() && blur >= 0.0 => {
            Some(Request::SetLetterboxBlur {
                segment_id,
                blur: Some(blur.min(1.0)),
                canvas_id,
            })
        }
        PhoneBackground::Blur(_) => None,
        PhoneBackground::Pattern(_) => {
            let drawn = drawn_behind(draft, main_pictures(draft).last()?)?;
            Some(Request::SetLetterboxPattern {
                segment_id,
                pattern: Some(drawn.clone()),
                canvas_id,
            })
        }
        PhoneBackground::None | PhoneBackground::Color(_) => None,
    }
}

/// The segments on the main lane that show a picture with bars round it,
/// which a 3D model has not.
fn main_pictures(draft: &Draft) -> Vec<SegmentId> {
    let Some(main) = draft.main_track() else {
        return Vec::new();
    };
    main.segments
        .iter()
        .filter(|segment| {
            matches!(
                draft.materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Video(_) | MaterialRef::Draft(_))
            ) && !cutlass_eval::shows_model(draft, segment)
        })
        .map(|segment| segment.id.clone())
        .collect()
}

/// The name of the drawn background behind a segment's picture, if its
/// canvas is one.
fn pattern_of(draft: &Draft, segment_id: &SegmentId) -> Option<String> {
    drawn_behind(draft, segment_id).map(|pattern| pattern.name.clone())
}

/// The drawn background behind a segment's picture, if its canvas is one.
fn drawn_behind<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a CanvasPattern> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *segment_id)?;
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Canvas(canvas)) if canvas.kind == "canvas_pattern" => {
                canvas.pattern.as_ref()
            }
            _ => None,
        })
}

/// The blur behind a segment's picture, if its canvas is a blur.
fn blur_of(draft: &Draft, segment_id: &SegmentId) -> Option<f64> {
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| segment.id == *segment_id)?;
    segment
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Canvas(canvas)) if canvas.kind == "canvas_blur" => Some(canvas.blur),
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use cutlass_model::Draft;

    use super::phone_ratios;

    #[test]
    fn original_leads_and_the_stored_ratio_is_chosen() {
        let mut draft = Draft::empty("D");
        let ratios = phone_ratios(&draft);
        assert_eq!(ratios.len(), 14);
        assert_eq!(ratios[0].label, "Original");
        assert!(ratios[0].chosen);
        assert_eq!(ratios.iter().filter(|ratio| ratio.chosen).count(), 1);

        // As choosing 9:16 stores it.
        draft.canvas_config.ratio = "9:16".to_owned();
        draft.canvas_config.width = 1_080;
        draft.canvas_config.height = 1_920;
        let chosen: Vec<_> = phone_ratios(&draft)
            .into_iter()
            .filter(|ratio| ratio.chosen)
            .map(|ratio| (ratio.ratio, ratio.width, ratio.height))
            .collect();
        assert_eq!(chosen, [("9:16".to_owned(), 1_080, 1_920)]);
    }

    #[test]
    fn the_chosen_ratio_is_the_canvas_the_project_has() {
        // An Original canvas set by a wide clip stays wide when a square
        // picture leads later; only choosing Original again re-fits it.
        let mut draft = Draft::empty("D");
        draft.canvas_config.ratio = "original".to_owned();
        draft.canvas_config.width = 1_440;
        draft.canvas_config.height = 1_080;
        let original = &phone_ratios(&draft)[0];
        assert!(original.chosen);
        assert_eq!((original.width, original.height), (1_440, 1_080));

        draft.canvas_config.ratio = "9:16".to_owned();
        let original = &phone_ratios(&draft)[0];
        assert!(!original.chosen);
        assert_eq!((original.width, original.height), (1_920, 1_080));
    }
}
