use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cutlass_model::{COVER_FILE, Draft, THUMBNAIL_FILE};
use cutlass_store::Folder;

use crate::shell::Shell;
use crate::shell::tests::{Temp, movie_project, shell};

/// Ask for `project`'s card picture until nothing is being drawn.
fn settled(desktop: &mut Shell, project: &Path) -> Option<PathBuf> {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let (file, pending) = desktop.project_thumbnail(project);
        if !pending {
            return file;
        }
        assert!(Instant::now() < until, "the card picture was not drawn");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The picture's size and its middle pixel.
fn read(file: &Path) -> ((u32, u32), [u8; 3]) {
    let picture = image::open(file).unwrap().to_rgb8();
    let middle = picture
        .get_pixel(picture.width() / 2, picture.height() / 2)
        .0;
    (picture.dimensions(), middle)
}

fn near(got: [u8; 3], want: [u8; 3]) -> bool {
    got.iter()
        .zip(want)
        .all(|(got, want)| got.abs_diff(want) <= 8)
}

/// The colour of the background picture a test puts behind a clip.
const WALL: [u8; 3] = [200, 30, 30];

/// The picture's pixel near its top left corner.
fn corner(file: &Path) -> [u8; 3] {
    image::open(file).unwrap().to_rgb8().get_pixel(2, 2).0
}

/// Save the project at `dir` again with its colour clip in `color`.
fn recolor(dir: &Path, color: &str) {
    let mut folder = Folder::read(dir).unwrap();
    folder.draft.materials.material_colors[0].solid_color = color.to_owned();
    // A save in the same instant as the last could keep its file time.
    std::thread::sleep(Duration::from_millis(20));
    folder.save(dir).unwrap();
}

#[test]
fn a_projects_card_shows_its_first_frame_drawn_again_after_each_save() {
    let temp = Temp::new();
    movie_project(&temp.path);
    // A picked cover of another colour is not what the card shows.
    std::fs::write(temp.path.join(COVER_FILE), b"not the card").unwrap();
    let mut desktop = shell();

    let file = settled(&mut desktop, &temp.path).expect("a card picture");
    assert_eq!(file, temp.path.join(THUMBNAIL_FILE));
    let (size, middle) = read(&file);
    assert_eq!(size, (64, 32));
    assert!(near(middle, [0x33, 0x66, 0x99]), "{middle:?}");
    let drawn = std::fs::metadata(&file).unwrap().modified().unwrap();

    // Not saved since: not drawn again.
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(settled(&mut desktop, &temp.path), Some(file.clone()));
    assert_eq!(std::fs::metadata(&file).unwrap().modified().unwrap(), drawn);

    // Saved with a red clip: the card follows.
    recolor(&temp.path, "0xFFCC2211");
    settled(&mut desktop, &temp.path);
    let (_, middle) = read(&file);
    assert!(near(middle, [0xCC, 0x22, 0x11]), "{middle:?}");
}

#[test]
fn a_project_with_an_empty_timeline_has_a_black_card_picture() {
    let temp = Temp::new();
    let mut draft = Draft::empty("draft");
    draft.canvas_config.width = 64;
    draft.canvas_config.height = 32;
    Folder::new(draft).save(&temp.path).unwrap();
    let mut desktop = shell();
    let file = settled(&mut desktop, &temp.path).expect("a card picture");
    let (size, middle) = read(&file);
    assert_eq!(size, (64, 32));
    assert!(near(middle, [0, 0, 0]), "{middle:?}");
}

#[test]
fn a_timeline_that_starts_with_a_gap_has_a_black_card_picture() {
    let temp = Temp::new();
    movie_project(&temp.path);
    // Move both clips a second later: nothing is at the start.
    let mut folder = Folder::read(&temp.path).unwrap();
    for segment in &mut folder.draft.tracks[0].segments {
        segment.target.start.0 += 1_000_000;
    }
    folder.draft.duration = cutlass_model::Micros(3_000_000);
    folder.save(&temp.path).unwrap();
    let mut desktop = shell();
    let file = settled(&mut desktop, &temp.path).expect("a card picture");
    let (size, middle) = read(&file);
    assert_eq!(size, (64, 32));
    assert!(near(middle, [0, 0, 0]), "{middle:?}");
}

#[test]
fn a_templates_card_is_drawn_at_its_cover_and_plays_a_preview_across_it() {
    let temp = Temp::new();
    let project = temp.path.join("Projects").join("Two colours");
    movie_project(&project);
    // The second clip is red.
    let mut folder = Folder::read(&project).unwrap();
    let mut red = folder.draft.materials.material_colors[0].clone();
    red.id = "red".into();
    red.solid_color = "0xFFCC2211".to_owned();
    folder.draft.materials.material_colors.push(red);
    folder.draft.tracks[0].segments[1].material_id = "red".into();
    // The first clip is a photo slot.
    let pattern =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    let mut photo = cutlass_model::MaterialVideo::new("photo");
    photo.kind = "photo".to_owned();
    photo.path = pattern.display().to_string();
    photo.width = 64;
    photo.height = 32;
    photo.duration = cutlass_model::Micros(10_800_000_000);
    folder.draft.materials.videos.push(photo);
    let first = &mut folder.draft.tracks[0].segments[0];
    first.material_id = "photo".into();
    first.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
    first.template_mark = Some(cutlass_model::TemplateMark::slot(
        cutlass_model::SlotTakes::Either,
    ));
    folder.save(&project).unwrap();
    let mut desktop = shell();
    desktop.open_folder(&project).unwrap();
    let template = desktop
        .save_as_template_with(
            &temp.path.join("Templates"),
            &cutlass_store::TemplateSave {
                name: "Colours".to_owned(),
                cover: cutlass_model::Micros(1_500_000),
                ..cutlass_store::TemplateSave::default()
            },
        )
        .unwrap();
    assert!(Shell::template_preview(&template).is_empty());

    let file = settled(&mut desktop, &template).expect("a card picture");
    // The cover is at 1.5 s, in the red clip.
    let (_, middle) = read(&file);
    assert!(near(middle, [0xCC, 0x22, 0x11]), "{middle:?}");
    // Eight frames across it: the first half the photo, the second red.
    let frames = Shell::template_preview(&template);
    assert_eq!(frames.len(), 8);
    for (index, frame) in frames.iter().enumerate() {
        let (size, middle) = read(frame);
        assert_eq!(size, (64, 32));
        let red = near(middle, [0xCC, 0x22, 0x11]);
        assert_eq!(red, index >= 4, "frame {index}: {middle:?}");
    }
    // A project has no preview.
    assert!(Shell::template_preview(&project).is_empty());
}

/// The assistant's `set_reverse` with a file stores that file's full path,
/// outside the project. Saved as a template, the file comes along.
#[test]
fn a_template_saved_with_a_backward_file_and_a_background_elsewhere_gets_its_card() {
    let temp = Temp::new();
    let project = temp.path.join("Projects").join("Backward");
    movie_project(&project);
    let pattern =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    let elsewhere = temp.path.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    for name in ["forward.png", "backward.png"] {
        std::fs::copy(&pattern, elsewhere.join(name)).unwrap();
    }
    // The background is one colour, so it is known where it shows.
    image::RgbImage::from_pixel(64, 32, image::Rgb(WALL))
        .save(elsewhere.join("wall.png"))
        .unwrap();
    let mut folder = Folder::read(&project).unwrap();
    let mut photo = cutlass_model::MaterialVideo::new("photo");
    photo.kind = "photo".to_owned();
    photo.path = elsewhere.join("forward.png").display().to_string();
    photo.reverse_path = elsewhere.join("backward.png").display().to_string();
    photo.width = 64;
    photo.height = 32;
    photo.duration = cutlass_model::Micros(10_800_000_000);
    folder.draft.materials.videos.push(photo);
    let wall = cutlass_model::MaterialCanvas {
        id: "wall".into(),
        kind: "canvas_image".to_owned(),
        image: elsewhere.join("wall.png").display().to_string(),
        ..Default::default()
    };
    folder.draft.materials.canvases.push(wall);
    let first = &mut folder.draft.tracks[0].segments[0];
    first.material_id = "photo".into();
    first.reverse = true;
    first.extra_material_refs.push("wall".into());
    first.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
    // The clip is half the canvas, so the background shows around it.
    first.clip.scale = cutlass_model::Point {
        x: 0.5,
        y: 0.5,
        ..Default::default()
    };
    first.template_mark = Some(cutlass_model::TemplateMark::slot(
        cutlass_model::SlotTakes::Either,
    ));
    folder.save(&project).unwrap();
    let mut desktop = shell();
    // In the project the background is drawn from where it was put.
    let drawn = settled(&mut desktop, &project).expect("the project's card");
    assert!(near(corner(&drawn), WALL), "{:?}", corner(&drawn));
    desktop.open_folder(&project).unwrap();
    let template = desktop
        .save_as_template_with(
            &temp.path.join("Templates"),
            &cutlass_store::TemplateSave {
                name: "Backward".to_owned(),
                ..cutlass_store::TemplateSave::default()
            },
        )
        .unwrap();
    // Only the template's own copies are left to draw from.
    std::fs::remove_dir_all(&elsewhere).unwrap();
    let saved = Folder::read(&template).unwrap().draft;
    assert!(cutlass_store::plays_only_own_files(&saved));
    assert_eq!(
        saved.materials.videos[0].reverse_path,
        "Resources/backward.png"
    );
    assert!(template.join("Resources/backward.png").is_file());
    assert!(template.join("Resources/wall.png").is_file());

    assert_eq!(saved.materials.canvases[0].image, "Resources/wall.png");

    // The background is in the template's card and in every preview frame
    // of its clip, the first half; the second clip fills the canvas.
    let file = settled(&mut desktop, &template).expect("a card picture");
    assert_eq!(read(&file).0, (64, 32));
    assert!(near(corner(&file), WALL), "{:?}", corner(&file));
    let preview = Shell::template_preview(&template);
    assert_eq!(preview.len(), 8);
    for (index, frame) in preview.iter().enumerate() {
        let got = corner(frame);
        assert_eq!(near(got, WALL), index < 4, "frame {index}: {got:?}");
    }
    // And in a project made from the template, from its own copy.
    let used = cutlass_store::use_template(&template, &temp.path.join("Used")).unwrap();
    assert!(used.join("Resources/backward.png").is_file());
    std::fs::remove_dir_all(&template).unwrap();
    // The template is one closed clip there, and the background is in it.
    let made = Folder::read(&used).unwrap().draft;
    let inside = made.materials.drafts[0].draft.as_ref().unwrap();
    assert_eq!(inside.materials.canvases[0].image, "Resources/wall.png");
    assert!(used.join("Resources/wall.png").is_file());
    let card = settled(&mut desktop, &used).expect("the made project's card");
    assert!(near(corner(&card), WALL), "{:?}", corner(&card));
}

/// A template that got into the folder some other way than a bundle, or
/// before bundles were checked, is still someone else's file.
#[test]
fn a_template_naming_a_file_elsewhere_gets_no_card_from_it() {
    let temp = Temp::new();
    movie_project(&temp.path);
    std::fs::write(
        temp.path.join(cutlass_store::TEMPLATE_FILE),
        br#"{"format_version":1,"name":"Found"}"#,
    )
    .unwrap();
    assert!(cutlass_store::listed_template(&temp.path).is_some());
    let pattern =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    let resources = temp.path.join("Resources");
    std::fs::create_dir_all(&resources).unwrap();
    std::fs::copy(&pattern, resources.join("pattern.png")).unwrap();
    let place = |stored: &str| {
        let mut folder = Folder::read(&temp.path).unwrap();
        let mut photo = cutlass_model::MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        photo.path = stored.to_owned();
        photo.width = 64;
        photo.height = 32;
        photo.duration = cutlass_model::Micros(10_800_000_000);
        folder.draft.materials.videos = vec![photo];
        let first = &mut folder.draft.tracks[0].segments[0];
        first.material_id = "photo".into();
        first.source_range = Some(cutlass_model::TimeRange::new(0, 1_000_000));
        std::thread::sleep(Duration::from_millis(20));
        folder.save(&temp.path).unwrap();
    };
    let mut desktop = shell();

    place(&pattern.display().to_string());
    assert_eq!(settled(&mut desktop, &temp.path), None);
    assert!(Shell::template_preview(&temp.path).is_empty());

    // The same picture in the template's own folder is drawn.
    place("Resources/pattern.png");
    assert!(settled(&mut desktop, &temp.path).is_some());
}
