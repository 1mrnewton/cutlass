use std::time::{Duration, Instant};

use cutlass_model::{COVER_FILE, Cover, Micros};

use crate::shell::model3d::tests::{open, window_gpu};
use crate::shell::tests::{Temp, land_job, movie_project, shell};

/// The movie project's colour, 0x336699, give or take what JPEG and
/// averaging move it.
fn is_project_blue(pixel: &[u8]) -> bool {
    let near = |got: u8, want: u8| got.abs_diff(want) <= 6;
    near(pixel[0], 0x33) && near(pixel[1], 0x66) && near(pixel[2], 0x99)
}

fn jpeg_size(bytes: &[u8]) -> (u32, u32) {
    let info = cutlass_jpeg::read_jpeg_info(bytes).unwrap();
    (info.width, info.height)
}

#[test]
fn a_frame_cover_is_drawn_stored_and_followed_by_undo_and_redo() {
    let temp = Temp::new();
    movie_project(&temp.path);
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    assert_eq!(desktop.cover(), None);
    assert_eq!(desktop.cover_file(), None);

    desktop.set_cover_frame(Micros(1_500_000)).unwrap();
    assert_eq!(desktop.job().map(|job| job.label), Some("Cover".to_owned()));
    // The cover is set only once its picture is written.
    assert_eq!(desktop.cover(), None);
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), "Cover saved");
    let frame = Cover::Frame {
        time: Micros(1_500_000),
    };
    assert_eq!(desktop.cover(), Some(&frame));
    let file = temp.path.join(COVER_FILE);
    assert_eq!(desktop.cover_file(), Some(file.clone()));
    assert_eq!(jpeg_size(&std::fs::read(&file).unwrap()), (64, 32));
    let drawn = desktop.cover_version();

    // Undo takes the cover and its file away; redo draws it again.
    desktop.undo().unwrap();
    assert_eq!(desktop.cover(), None);
    assert!(!file.exists());
    assert_ne!(desktop.cover_version(), drawn);
    desktop.redo().unwrap();
    assert_eq!(desktop.cover(), Some(&frame));
    land_job(&mut desktop);
    assert_eq!(jpeg_size(&std::fs::read(&file).unwrap()), (64, 32));

    // A time past the end draws the last picture.
    desktop.set_cover_frame(Micros(60_000_000)).unwrap();
    land_job(&mut desktop);
    assert_eq!(
        desktop.cover(),
        Some(&Cover::Frame {
            time: Micros(1_999_999)
        })
    );
}

#[test]
fn a_picture_from_disk_is_cut_to_the_canvas_shape_from_its_middle() {
    let temp = Temp::new();
    movie_project(&temp.path);
    // 100 by 100: red rows above and below a blue band through the middle.
    let mut picture = image::RgbaImage::new(100, 100);
    for (_, y, pixel) in picture.enumerate_pixels_mut() {
        *pixel = if (25..75).contains(&y) {
            image::Rgba([0x33, 0x66, 0x99, 255])
        } else {
            image::Rgba([255, 0, 0, 255])
        };
    }
    let png = temp.path.join("poster.png");
    picture.save(&png).unwrap();
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();

    // The canvas is 2:1, so the middle 100 by 50 is kept: all blue.
    let preview = desktop.cover_image_preview(&png, 1080).unwrap();
    assert_eq!((preview.width, preview.height), (100, 50));
    assert!(
        preview
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| is_project_blue(pixel))
    );

    desktop.set_cover_image(&png).unwrap();
    land_job(&mut desktop);
    assert_eq!(
        desktop.cover(),
        Some(&Cover::Image {
            path: png.display().to_string()
        })
    );
    let bytes = std::fs::read(temp.path.join(COVER_FILE)).unwrap();
    assert_eq!(jpeg_size(&bytes), (100, 50));

    let missing = desktop.set_cover_image(&temp.path.join("gone.png"));
    if missing.is_ok() {
        land_job(&mut desktop);
    }
    // A picture that does not open leaves the cover as it was.
    assert_eq!(
        desktop.cover(),
        Some(&Cover::Image {
            path: png.display().to_string()
        })
    );
}

#[test]
fn the_dialog_strip_draws_the_whole_timeline_on_its_own_thread() {
    let temp = Temp::new();
    movie_project(&temp.path);
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let (cells, _, _) = desktop.cover_strip(4, 8);
        assert_eq!(cells.len(), 4);
        if cells.iter().all(Option::is_some) {
            for cell in cells.iter().flatten() {
                assert_eq!((cell.width, cell.height), (16, 8));
                assert!(
                    cell.rgba
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|pixel| is_project_blue(pixel))
                );
            }
            break;
        }
        assert!(Instant::now() < until, "the strip was not drawn");
        std::thread::sleep(Duration::from_millis(10));
    }
    let (_, version, _) = desktop.cover_strip(4, 8);
    assert_eq!(version, 4);
    desktop.forget_cover_strip();
}

#[test]
fn the_dialog_frame_is_drawn_on_its_own_thread_and_the_playhead_stays() {
    let temp = Temp::new();
    movie_project(&temp.path);
    let mut desktop = shell();
    desktop.open_folder(&temp.path).unwrap();
    desktop.seek(Micros(250_000));
    let until = Instant::now() + Duration::from_secs(60);
    // Ask for several times in a row, as a drag does; the newest is drawn.
    for time in [100_000, 900_000, 1_500_000] {
        let _ = desktop.cover_frame(Micros(time));
    }
    loop {
        let (picture, version, pending) = desktop.cover_frame(Micros(1_500_000));
        if let Some(picture) = picture
            && !pending
        {
            // The canvas size, as the cover file would be, on black.
            assert_eq!((picture.width, picture.height), (64, 32));
            assert!(
                picture
                    .rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|pixel| is_project_blue(pixel) && pixel[3] == 255)
            );
            assert!(version > 0);
            break;
        }
        assert!(Instant::now() < until, "the frame was not drawn");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(desktop.playhead(), Micros(250_000));
    // A time past the end draws the last picture rather than nothing.
    let until = Instant::now() + Duration::from_secs(60);
    while desktop.cover_frame(Micros(60_000_000)).2 {
        assert!(Instant::now() < until, "the last frame was not drawn");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(desktop.cover_frame(Micros(60_000_000)).0.is_some());
    desktop.forget_cover_strip();
    assert_eq!(desktop.playhead(), Micros(250_000));
}

/// Ask for the strip until no more of it comes.
fn whole_strip(desktop: &mut crate::shell::Shell) -> Vec<Option<cutlass_engine::Thumb>> {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let (cells, _, drawing) = desktop.cover_strip(8, 16);
        if !drawing {
            return cells.to_vec();
        }
        assert!(Instant::now() < until, "the strip never ended");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn the_dialog_strip_ends_where_a_cell_cannot_be_drawn() {
    let temp = Temp::new();
    // No GPU, and a 3D model over the second half.
    let mut desktop = open(&temp);
    let cells = whole_strip(&mut desktop);
    let drawn: Vec<bool> = cells.iter().map(Option::is_some).collect();
    assert_eq!(drawn, [true, true, true, true, false, false, false, false]);
}

#[test]
fn the_dialog_strip_shows_a_3d_model() {
    let Some(state) = window_gpu() else { return };
    let temp = Temp::new();
    let mut desktop = open(&temp);
    desktop.attach_gpu(&state);
    let cells: Vec<_> = whole_strip(&mut desktop)
        .into_iter()
        .map(|cell| cell.expect("drawn").rgba)
        .collect();
    assert_eq!(cells.len(), 8);
    assert!(cells[4..].iter().all(|cell| *cell == cells[4]));
    assert_ne!(cells[3], cells[4]);
    // As the dialog's frame of the same moment.
    let until = Instant::now() + Duration::from_secs(60);
    let time = Micros(150_000);
    while desktop.cover_frame(time).2 {
        assert!(Instant::now() < until, "the frame was not drawn");
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(desktop.cover_frame(time).0.unwrap().rgba, cells[5]);
}
