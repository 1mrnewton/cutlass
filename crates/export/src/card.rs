//! The picture on a project's card in the projects list: the timeline's
//! first frame as the compositor draws it, kept as [`THUMBNAIL_FILE`] in the
//! project folder. It is apart from the cover the user picks, which only the
//! Cover box and exported files show. Every screen draws it here, so the
//! desktop and a phone show the same card for the same project.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use cutlass_engine::Thumb;
use cutlass_model::{Draft, Micros, THUMBNAIL_FILE};

use crate::ExportError;
use crate::cover::picture_jpeg;
use crate::movie::{MovieSources, part_path};
use crate::run::small_rgba;
use crate::still::write_synced;

/// The most rows a card's picture keeps: twice a card's height, and some.
pub const CARD_ROWS: u32 = 360;

/// How many frames a template's moving preview has, and how many rows each
/// keeps.
const PREVIEW_FRAMES: u32 = 8;
const PREVIEW_ROWS: u32 = 180;

/// The card picture's file in `project`, whether or not it is there.
#[must_use]
pub fn card_file(project: &Path) -> PathBuf {
    project.join(THUMBNAIL_FILE)
}

/// Whether `project`'s card picture is missing or older than its last save,
/// so it should be drawn again. A folder with no draft has none to draw.
#[must_use]
pub fn card_is_stale(project: &Path) -> bool {
    let Some(saved) = cutlass_store::saved_at(project) else {
        return false;
    };
    modified(&card_file(project)).is_none_or(|drawn| drawn < saved)
}

/// Draw the first frame of the project at `project` and write it as its
/// card picture. A timeline with nothing at its start draws black there, as
/// the compositor does; a timeline with nothing on it at all is black too.
/// A template's card is drawn at the cover time its author picked, and its
/// moving preview is drawn after it. `sources` carries everything but the
/// draft and the folder, which are read from `project`. A template that
/// plays a file outside its own folder is refused before any is opened.
pub fn write_card(
    project: &Path,
    readers: &cutlass_eval::ReaderFactory,
    encoders: &cutlass_encode::EncodeFactory,
    fonts: &dyn cutlass_eval::Fonts,
    renderer: Option<&cutlass_render::Renderer>,
) -> Result<(), ExportError> {
    let file = card_file(project);
    let draft = cutlass_store::Folder::read(project)
        .map_err(|error| ExportError::Io(error.to_string()))?
        .draft;
    let template = cutlass_store::listed_template(project);
    // A card is drawn before anyone picks the template, so nothing it says
    // about files elsewhere on this computer or the network is followed.
    if template.is_some() && !cutlass_store::plays_only_own_files(&draft) {
        return Err(ExportError::Io(
            "the template names a file outside its own folder".to_owned(),
        ));
    }
    // A template plays all its clips, whatever length its file kept.
    let length = template
        .as_ref()
        .map_or(draft.duration, |template| template.duration);
    if length.0 <= 0 {
        let picture = black(&draft).ok_or(ExportError::Canvas)?;
        return write_replaced(&file, &picture_jpeg(&picture)?);
    }
    let sources = MovieSources {
        draft: &draft,
        root: Some(project),
        readers,
        fonts,
        renderer,
        encoders,
    };
    let at = template
        .as_ref()
        .map_or(Micros(0), |template| template.cover);
    let picture = frame(&sources, at, CARD_ROWS)?;
    write_replaced(&file, &picture_jpeg(&picture)?)?;
    if template.is_some() {
        write_preview(project, &sources, length)?;
    }
    Ok(())
}

/// The frames of `template`'s moving preview, in order, when it has been
/// drawn.
#[must_use]
pub fn template_preview(template: &Path) -> Vec<PathBuf> {
    let folder = template.join(cutlass_store::TEMPLATE_PREVIEW_DIR);
    (0..PREVIEW_FRAMES)
        .map(|index| folder.join(preview_name(index)))
        .take_while(|file| file.is_file())
        .collect()
}

/// Draw [`PREVIEW_FRAMES`] frames spread across a template, each in the
/// middle of its share of the length, into its preview folder. The new
/// frames are written beside the old ones and take their place at once.
fn write_preview(
    template: &Path,
    sources: &MovieSources<'_>,
    duration: Micros,
) -> Result<(), ExportError> {
    let folder = template.join(cutlass_store::TEMPLATE_PREVIEW_DIR);
    let drawing = template.join(format!("{}.part", cutlass_store::TEMPLATE_PREVIEW_DIR));
    let io = |error: std::io::Error| ExportError::Io(error.to_string());
    if drawing.exists() {
        fs::remove_dir_all(&drawing).map_err(io)?;
    }
    fs::create_dir_all(&drawing).map_err(io)?;
    for index in 0..PREVIEW_FRAMES {
        let at = Micros(duration.0 * (2 * i64::from(index) + 1) / (2 * i64::from(PREVIEW_FRAMES)));
        let picture = frame(sources, at, PREVIEW_ROWS)?;
        fs::write(drawing.join(preview_name(index)), picture_jpeg(&picture)?).map_err(io)?;
    }
    if folder.exists() {
        fs::remove_dir_all(&folder).map_err(io)?;
    }
    fs::rename(&drawing, &folder).map_err(io)
}

/// The file name of preview frame `index`.
fn preview_name(index: u32) -> String {
    format!("{index:02}.jpg")
}

/// The frame at `at`, on black, at most `rows` rows.
pub(crate) fn frame(
    sources: &MovieSources<'_>,
    at: Micros,
    rows: u32,
) -> Result<Thumb, ExportError> {
    let (width, height, rgba) = small_rgba(sources, at, rows)?;
    on_black(width, height, rgba, rows)
        .ok_or_else(|| ExportError::Picture("the frame is empty".to_owned()))
}

/// A black picture in the canvas's shape, at most [`CARD_ROWS`] rows.
fn black(draft: &Draft) -> Option<Thumb> {
    let width = u64::try_from(draft.canvas_config.width).ok()?;
    let height = u64::try_from(draft.canvas_config.height).ok()?;
    if width == 0 || height == 0 {
        return None;
    }
    let rows = height.min(u64::from(CARD_ROWS));
    let columns = (width * rows).div_ceil(height).max(1);
    Some(Thumb {
        width: u32::try_from(columns).ok()?,
        height: u32::try_from(rows).ok()?,
        rgba: [0, 0, 0, 255].repeat(usize::try_from(columns * rows).ok()?),
    })
}

/// A straight-alpha still laid on black, as a JPEG picture is, and shrunk
/// to at most `rows` rows.
#[must_use]
pub fn on_black(width: u32, height: u32, mut rgba: Vec<u8>, rows: u32) -> Option<Thumb> {
    for pixel in rgba.as_chunks_mut::<4>().0 {
        let alpha = u32::from(pixel[3]);
        for channel in &mut pixel[..3] {
            *channel = (u32::from(*channel) * alpha / 255) as u8;
        }
        pixel[3] = 255;
    }
    shrink(width, height, &rgba, rows)
}

/// `rgba`, `width` by `height`, averaged down to `rows` rows with its
/// shape kept. A picture no taller is copied.
#[must_use]
pub fn shrink(width: u32, height: u32, rgba: &[u8], rows: u32) -> Option<Thumb> {
    if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
        return None;
    }
    if height <= rows {
        return Some(Thumb {
            width,
            height,
            rgba: rgba.to_vec(),
        });
    }
    let out_h = rows.max(1);
    let out_w = u32::try_from(
        (u64::from(width) * u64::from(out_h) + u64::from(height) / 2) / u64::from(height),
    )
    .ok()?
    .max(1);
    let mut out = Vec::with_capacity(out_w as usize * out_h as usize * 4);
    for y in 0..out_h {
        let y0 = (u64::from(y) * u64::from(height) / u64::from(out_h)) as usize;
        let y1 = ((u64::from(y + 1) * u64::from(height) / u64::from(out_h)) as usize).max(y0 + 1);
        for x in 0..out_w {
            let x0 = (u64::from(x) * u64::from(width) / u64::from(out_w)) as usize;
            let x1 =
                ((u64::from(x + 1) * u64::from(width) / u64::from(out_w)) as usize).max(x0 + 1);
            let mut sum = [0_u32; 4];
            for row in y0..y1 {
                let line = row * width as usize * 4;
                for column in x0..x1 {
                    let at = line + column * 4;
                    for (channel, total) in sum.iter_mut().enumerate() {
                        *total += u32::from(rgba[at + channel]);
                    }
                }
            }
            let count = ((y1 - y0) * (x1 - x0)) as u32;
            for total in sum {
                out.push(((total + count / 2) / count) as u8);
            }
        }
    }
    Some(Thumb {
        width: out_w,
        height: out_h,
        rgba: out,
    })
}

/// `bytes` written beside `path` under a hidden part name and moved into
/// place once whole, so a card never shows half a picture.
fn write_replaced(path: &Path, bytes: &[u8]) -> Result<(), ExportError> {
    let part = part_path(path).ok_or(ExportError::Path)?;
    let written = write_synced(&part, bytes).and_then(|()| fs::rename(&part, path));
    if let Err(error) = written {
        let _ = fs::remove_file(&part);
        return Err(ExportError::Io(error.to_string()));
    }
    Ok(())
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
}

#[cfg(test)]
mod tests {
    use cutlass_glb::testing::cube;
    use cutlass_model::{Draft, MaterialVideo, Micros, Segment, SegmentId, TimeRange};
    use cutlass_session::{Request, Session};

    use super::shrink;

    #[test]
    fn a_shrink_averages_and_keeps_the_shape() {
        // 4 by 4: the left half 0, the right half 200.
        let rgba: Vec<u8> = (0..4)
            .flat_map(|_| (0..4).flat_map(|x| if x < 2 { [0; 4] } else { [200; 4] }))
            .collect();
        let small = shrink(4, 4, &rgba, 2).unwrap();
        assert_eq!((small.width, small.height), (2, 2));
        assert_eq!(&small.rgba[..8], &[0, 0, 0, 0, 200, 200, 200, 200]);
        // No taller than asked: copied.
        assert_eq!(shrink(4, 4, &rgba, 8).unwrap().rgba, rgba);
        assert!(shrink(4, 4, &rgba[..8], 2).is_none());
    }

    /// A project whose model is in a compound in a compound has the model on
    /// its card, drawn from the files in the project's own folder.
    #[test]
    fn a_projects_card_shows_a_model_two_compounds_down() {
        let Some(renderer) = cutlass_render::Renderer::for_test().expect("a GPU is required")
        else {
            eprintln!("skipped: no GPU");
            return;
        };
        let project =
            std::env::temp_dir().join(format!("cutlass-model-card-{}", std::process::id()));
        std::fs::create_dir_all(&project).unwrap();
        let white = serde_json::json!({"pbrMetallicRoughness": {"metallicFactor": 0.0}});
        std::fs::write(project.join("cube.glb"), cube(white).bytes()).unwrap();
        let mut draft = Draft::empty("draft");
        (draft.canvas_config.width, draft.canvas_config.height) = (320, 180);
        draft.duration = Micros(1_000_000);
        draft.materials.videos.push(MaterialVideo {
            id: "cube".into(),
            kind: MaterialVideo::MODEL.to_owned(),
            path: "cube.glb".to_owned(),
            width: 180,
            height: 180,
            duration: Micros(1_000_000),
            ..MaterialVideo::default()
        });
        let mut segment = Segment::new("cube", "cube", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(0, 1_000_000));
        segment.clip.space.on = true;
        draft.tracks[0].segments.push(segment);
        let mut session = Session::open(draft);
        for (inside, id) in [("cube", "inner"), ("inner", "outer")] {
            let compound = Request::CreateCompound {
                segment_ids: vec![SegmentId::new(inside)],
                segment_id: id.into(),
                material_id: format!("{id}-draft").into(),
            };
            session.apply(session.revision(), &[compound]).unwrap();
        }
        assert_eq!(session.draft().tracks[0].segments[0].id.as_str(), "outer");
        cutlass_store::Folder::new(session.draft().clone())
            .save(&project)
            .unwrap();
        let drawn = super::write_card(
            &project,
            &cutlass_eval::ReaderFactory::new(),
            &cutlass_encode::EncodeFactory::default(),
            &cutlass_eval::NoFonts,
            Some(&renderer),
        );
        let card = image::open(super::card_file(&project)).map(|card| card.to_rgb8());
        std::fs::remove_dir_all(&project).unwrap();
        drawn.unwrap();
        let card = card.unwrap();
        let (width, height) = card.dimensions();
        let middle = card.get_pixel(width / 2, height / 2).0;
        assert!(middle.iter().all(|part| *part > 100), "{middle:?}");
        let corner = card.get_pixel(3, 3).0;
        assert!(corner.iter().all(|part| *part < 20), "{corner:?}");
    }
}
