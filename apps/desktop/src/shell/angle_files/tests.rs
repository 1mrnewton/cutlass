use std::path::Path;

use cutlass_model::Micros;

use super::FileTrouble;
use crate::shell::Shell;
use crate::shell::angle_viewer::tests::{drawn_files, viewing};
use crate::shell::tests::{Temp, land_job};

/// The trouble of each cell once every file has been read.
fn cells(desktop: &mut Shell) -> Vec<Option<FileTrouble>> {
    let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
    loop {
        let wall = desktop.angle_wall().unwrap();
        if !desktop.angle_files_pending() {
            // What was read since the wall was asked for.
            let wall = desktop.angle_wall().unwrap_or(wall);
            return wall.cells.iter().map(|cell| cell.trouble).collect();
        }
        assert!(std::time::Instant::now() < end, "the files were never read");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// As if a second went by.
fn later(desktop: &Shell) {
    let mut files = desktop.angle_files.0.borrow_mut();
    for known in files.known.values_mut() {
        known.seen -= super::HOLDS;
    }
}

fn photo(file: &Path) {
    image::RgbaImage::from_pixel(32, 18, image::Rgba([9, 9, 9, 255]))
        .save(file)
        .unwrap();
}

#[test]
fn a_file_that_is_gone_broken_or_back_is_told_apart() {
    const MISSING: Option<FileTrouble> = Some(FileTrouble::Missing);
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 3);
    let file = |name: &str| temp.path.join(name);
    std::fs::remove_file(file("cam-1.png")).unwrap();
    std::fs::write(file("cam-2.png"), b"not a picture at all").unwrap();
    std::fs::remove_file(file("mic-1.wav")).unwrap();
    let broken = Some(FileTrouble::Unreadable);
    assert_eq!(cells(&mut desktop), [None, MISSING, broken, None, MISSING]);
    // The panel says it of the same angles, and a switch says what to do.
    desktop.select(Some("cut".into()));
    let view = desktop.multicam().unwrap();
    let said: Vec<_> = view.angles.iter().map(|angle| angle.trouble).collect();
    assert_eq!(said, [None, MISSING, broken, None, MISSING]);
    desktop.set_angle("cam-1").unwrap();
    assert!(desktop.notice().contains("Camera 2 is missing"));
    assert!(desktop.notice().contains("Link to media"));
    desktop.seek(Micros(3_000_000));
    desktop.show_angle("cam-2").unwrap();
    assert!(desktop.notice().contains("Camera 3 cannot be read"));
    assert!(desktop.notice().contains("choose Replace clip"));
    desktop.set_notice("");
    desktop.show_angle("cam-0").unwrap();
    assert_eq!(desktop.notice(), "");

    // Put back, it plays again, and the wall is drawn again with it.
    let drawn = drawn_files(&desktop);
    photo(&file("cam-1.png"));
    later(&desktop);
    assert_eq!(cells(&mut desktop), [None, None, broken, None, MISSING]);
    let wall = desktop.angle_wall();
    assert!(wall.is_some());
    assert_ne!(drawn_files(&desktop), drawn);
}

#[test]
fn a_missing_camera_is_linked_inside_the_clip_and_shows_again() {
    let temp = Temp::new();
    let mut desktop = viewing(&temp, 2);
    let moved = temp.path.join("moved.png");
    std::fs::rename(temp.path.join("cam-1.png"), &moved).unwrap();
    let missing = Some(FileTrouble::Missing);
    assert_eq!(cells(&mut desktop), [None, missing, None, None]);
    // As the words say: open the clip, pick the camera's clip, link it.
    desktop.select(Some("cut".into()));
    desktop.open_compound().unwrap();
    desktop.select(Some("in-cam-1".into()));
    assert!(desktop.link_media_enabled());
    desktop.start_link(&moved).unwrap();
    land_job(&mut desktop);
    desktop.close_compound().unwrap();
    assert_eq!(cells(&mut desktop), [None; 4]);
}
