//! A whole multi-camera edit of real files through the calls the window
//! makes, from the import to the movie: lined up, cut live while it plays,
//! changed, saved, reopened, undone across the reopen, flattened, exported.
//!
//! ```sh
//! CUTLASS_CAMERAS=wide.mp4:close.mp4:stopA.mp4:stopB.mp4:recorder.wav \
//! CUTLASS_CAMERAS_OUT=/a/new/folder \
//!   cargo test --release -p cutlass --lib a_real_edit -- --ignored --nocapture
//! ```
//!
//! The first file is the reference and films all through; files named
//! `stop...` are one camera, stopped and started. The project, the movies
//! and what each should show go in `CUTLASS_CAMERAS_OUT`, to be compared
//! with the cameras' own files.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use cutlass_model::{Draft, MaterialRef, Micros, Segment, TimeRange, TrackType};
use cutlass_session::{Request, TrimEdge};
use cutlass_store::Folder;

use super::{AngleView, SECOND, drag, span, view};
use crate::shell::ExportRequest;
use crate::shell::Shell;
use crate::shell::angle_viewer::tests::gpu;
use crate::shell::multicam::cameras as inside_of;
use cutlass_settings::Settings;

/// The window paints 60 times a second.
const PAINT: Duration = Duration::from_micros(16_667);

fn stem(path: &Path) -> String {
    path.file_stem().unwrap().to_string_lossy().into_owned()
}

fn wait(desktop: &mut Shell) {
    let end = Instant::now() + Duration::from_secs(3_600);
    while desktop.poll_job() {
        assert!(Instant::now() < end, "a job did not finish");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(desktop.job().is_none());
    println!("  {}", desktop.notice());
}

/// The cuts of the multi-camera clip, in time order.
fn cuts(desktop: &Shell) -> Vec<Segment> {
    let draft = desktop.draft().unwrap();
    let mut cuts: Vec<Segment> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| inside_of(draft, segment).is_some())
        .cloned()
        .collect();
    cuts.sort_by_key(|cut| cut.target.start);
    cuts
}

/// What a movie of the timeline should show: a line for each cut, then one
/// for each angle's clips by when they play inside.
fn write_plan(desktop: &Shell, path: &Path) {
    let mut plan = String::new();
    let draft = desktop.draft().unwrap();
    for cut in cuts(desktop) {
        let source = cut.source_range.clone().unwrap();
        let (_, multicam, inside) = inside_of(draft, &cut).unwrap();
        let shown = multicam.shown(inside, cut.angle.as_deref()).unwrap();
        writeln!(
            plan,
            "cut {} {} {} {} {} {}",
            cut.target.start.0,
            cut.target.duration.0,
            source.start.0,
            source.duration.0,
            cut.reverse,
            shown.id
        )
        .unwrap();
    }
    let first = cuts(desktop).remove(0);
    let (_, multicam, inside) = inside_of(draft, &first).unwrap();
    for angle in &multicam.angles {
        let row = inside.tracks.iter().find(|row| row.id == angle.track);
        for clip in &row.unwrap().segments {
            let file = match inside.materials.get(clip.material_id.as_str()) {
                Some(MaterialRef::Video(video)) => video.path.clone(),
                Some(MaterialRef::Audio(audio)) => audio.path.clone(),
                _ => panic!("no file"),
            };
            writeln!(
                plan,
                "clip {} {} {} {} {}",
                angle.id,
                clip.target.start.0,
                clip.target.duration.0,
                clip.source_range.as_ref().map_or(0, |s| s.start.0),
                stem(Path::new(&file)),
            )
            .unwrap();
        }
    }
    std::fs::write(path, plan).unwrap();
}

/// Export the timeline as a movie at 30 frames a second, with its plan.
fn export(desktop: &mut Shell, out: &Path, name: &str) {
    if !cuts(desktop).is_empty() {
        write_plan(desktop, &out.join(format!("{name}.txt")));
    }
    let began = Instant::now();
    desktop
        .export(ExportRequest {
            path: out.join(format!("{name}.mp4")),
            frame_rate: Some(cutlass_model::FrameRate::FPS_30),
            ..ExportRequest::default()
        })
        .unwrap();
    wait(desktop);
    assert!(desktop.exported().is_some());
    println!("  {name} took {:.0} s", began.elapsed().as_secs_f64());
}

/// Keep the preview's own picture at `time`, to compare with the movie.
fn look(desktop: &mut Shell, out: &Path, name: &str, time: i64) {
    desktop.seek(Micros(time));
    let path = out.join(format!("{name}-{time}.png"));
    desktop.preview_texture().unwrap().expect("a picture");
    while desktop.preview_pending() {
        std::thread::sleep(Duration::from_millis(5));
        desktop.preview_texture().unwrap();
    }
    let rgba = desktop.gpu.as_ref().unwrap().read().unwrap();
    let (width, height) = (1920, 1080);
    image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8).unwrap();
}

/// Play from `from`, pressing each key at its time, as a person would.
fn take(desktop: &mut Shell, from: i64, presses: &[(i64, usize)], to: i64) {
    desktop.seek(Micros(from));
    desktop.play();
    let mut last = Instant::now();
    let mut presses = presses.iter().peekable();
    let (mut paints, mut late) = (0, 0);
    while desktop.playing() && desktop.playhead().0 < to {
        let now = Instant::now();
        desktop.advance(i64::try_from((now - last).as_micros()).unwrap());
        last = now;
        if let Some((_, key)) = presses.next_if(|(at, _)| desktop.playhead().0 >= *at) {
            desktop.show_angle_key(*key).unwrap();
        }
        desktop.preview_texture().unwrap();
        desktop.angle_wall();
        paints += 1;
        late += u32::from(desktop.preview_late);
        std::thread::sleep(PAINT.saturating_sub(now.elapsed()));
    }
    assert!(presses.next().is_none(), "the take stopped early");
    desktop.pause();
    assert!(!desktop.playing());
    println!("  {paints} paints, {late} late");
}

/// Take back every step and make each again: both ends are as they were.
fn undo_and_redo(desktop: &mut Shell, first: &Draft, steps: usize) {
    let last = desktop.draft().unwrap().clone();
    let mut undone = 0;
    while desktop.draft().unwrap() != first && desktop.undo().is_ok() {
        undone += 1;
    }
    assert!(desktop.draft().unwrap() == first, "undo left something");
    assert_eq!(undone, steps, "one step for each edit");
    for _ in 0..steps {
        desktop.redo().unwrap();
    }
    assert!(desktop.draft().unwrap() == &last, "redo made another edit");
}

#[test]
#[ignore = "edits the movies CUTLASS_CAMERAS names, for minutes"]
fn a_real_edit_from_the_import_to_the_movie() {
    let (Some(files), Some(out)) = (
        std::env::var_os("CUTLASS_CAMERAS"),
        std::env::var_os("CUTLASS_CAMERAS_OUT"),
    ) else {
        eprintln!("skipped: CUTLASS_CAMERAS and CUTLASS_CAMERAS_OUT are not set");
        return;
    };
    let Some(state) = gpu() else { return };
    let files: Vec<PathBuf> = std::env::split_paths(&files).collect();
    let out = PathBuf::from(out);
    let project = out.join("project");
    std::fs::create_dir_all(&project).unwrap();
    let mut empty = Draft::empty("edit");
    empty.canvas_config.width = 1920;
    empty.canvas_config.height = 1080;
    empty.fps = 30.0;
    Folder::new(empty).save(&project).unwrap();
    let mut settings = Settings::default();
    settings.import.link = true;
    let fresh = |settings: &Settings| {
        let (decoders, encoders) = crate::register_codecs();
        Shell::new(decoders, encoders, settings.clone())
    };
    let mut desktop = fresh(&settings);
    desktop.open_folder(&project).unwrap();
    desktop.attach_gpu(&state);

    println!("import");
    for file in &files {
        desktop.import_file(file).unwrap();
    }
    let library: Vec<(String, Micros, bool)> = {
        let materials = &desktop.draft().unwrap().materials;
        let videos = materials.videos.iter();
        let sounds = materials.audios.iter();
        videos
            .map(|video| (video.id.to_string(), video.duration, true))
            .chain(sounds.map(|sound| (sound.id.to_string(), sound.duration, false)))
            .collect()
    };
    assert_eq!(library.len(), files.len());

    // Dropped in one after the other, as Add to timeline leaves them.
    println!("one row");
    let imported = desktop.draft().unwrap().clone();
    let ids: Vec<String> = library.iter().map(|(id, ..)| id.clone()).collect();
    desktop.add_media(&ids).unwrap();
    desktop.select_all().unwrap();
    desktop.start_multicam().unwrap();
    wait(&mut desktop);
    write_plan(&desktop, &out.join("one-row.txt"));
    desktop.undo().unwrap();
    desktop.undo().unwrap();
    assert!(desktop.draft().unwrap() == &imported);

    // Each camera on a row of its own.
    println!("rows");
    let mut stopped = 0;
    for (index, (id, long, picture)) in library.iter().enumerate() {
        let stops = stem(&files[index]).starts_with("stop");
        let row = if stops {
            "stops".to_owned()
        } else {
            format!("row-{index}")
        };
        if !stops || stopped == 0 {
            let kind = if *picture {
                TrackType::Video
            } else {
                TrackType::Audio
            };
            desktop
                .apply(Request::InsertTrack {
                    track_id: row.as_str().into(),
                    kind,
                })
                .unwrap();
        }
        let start = if stops { stopped } else { 0 };
        if stops {
            stopped = start + long.0 + SECOND;
        }
        let mut clip = Segment::new(
            format!("clip-{index}"),
            id.as_str(),
            TimeRange::new(start, long.0),
        );
        clip.source_range = Some(TimeRange::new(0, long.0));
        desktop
            .apply(Request::Place {
                track_id: row.as_str().into(),
                segment: Box::new(clip),
            })
            .unwrap();
    }
    desktop.select_all().unwrap();
    let before = desktop.draft().unwrap().clone();
    desktop.start_multicam().unwrap();
    wait(&mut desktop);
    let made = view(&desktop);
    for angle in &made.angles {
        println!(
            "  {} {} starts {} us; {}",
            angle.name, angle.file, angle.starts.0, angle.how
        );
    }
    let keys = made.pictures().count();
    let kept = made.sound.clone().unwrap();

    println!("live");
    desktop.toggle_angle_viewer().unwrap();
    // The first camera, then every other for a few seconds each.
    let start = 14 * SECOND;
    let presses: Vec<(i64, usize)> = (0..keys * 2)
        .map(|n| {
            (
                start + i64::try_from(n).unwrap() * 3 * SECOND,
                (n + 1) % keys + 1,
            )
        })
        .collect();
    let end = start + i64::try_from(presses.len()).unwrap() * 3 * SECOND + SECOND;
    take(&mut desktop, start - 2 * SECOND, &presses, end);
    let live = cuts(&desktop);
    println!("  {} cuts", live.len());
    assert!(live.len() >= presses.len());
    // More by hand, while paused. The first is shown already: no step.
    for (n, at) in [(1, 72), (3, 80), (5, 88), (2, 96), (1, 104)] {
        desktop.seek(Micros(at * SECOND));
        desktop.show_angle_key(n).unwrap();
    }

    println!("angle, roll, sound");
    let row = cuts(&desktop);
    let last = row.len() - 1;
    desktop.select(Some(row[last - 1].id.clone()));
    let shown = view(&desktop).shown;
    let other = made.pictures().find(|angle| angle.id != shown).unwrap();
    desktop.set_angle(&other.id).unwrap();
    let (left, right) = (row[2].id.clone(), row[3].id.clone());
    let at = row[3].target.start.0 + 800_000;
    #[allow(clippy::cast_precision_loss)]
    drag(&mut desktop, &left, TrimEdge::End, at as f64 / 1.0e6, false).unwrap();
    assert!((span(&desktop, &right).0 - at).abs() < 40_000);
    desktop.select(Some(row[0].id.clone()));
    desktop.set_multicam_sound(None, true).unwrap();
    export(&mut desktop, &out, "follow");
    desktop.set_multicam_sound(Some(&kept), false).unwrap();
    export(&mut desktop, &out, "cut");
    for pair in cuts(&desktop).windows(2).skip(1).step_by(3) {
        let at = pair[1].target.start.0;
        look(&mut desktop, &out, "cut", at - 20_000);
        look(&mut desktop, &out, "cut", at + 20_000);
    }

    println!("slide, speed, reverse");
    // The camera nothing matched, put 3 s later by hand; then the kept
    // sound earlier, before the clip's start, which moves the inside.
    desktop.select(Some(row[0].id.clone()));
    let guess = made.angles.iter().find(|angle| angle.guess).unwrap();
    desktop.slide_angle(&guess.id, Micros(3 * SECOND)).unwrap();
    desktop.slide_angle(&kept, Micros(-SECOND)).unwrap();
    desktop.select(Some(row[4].id.clone()));
    desktop.set_speed(2.0).unwrap();
    desktop.select(Some(row[6].id.clone()));
    assert!(desktop.reverse_enabled(), "a cut can play backwards");
    desktop.toggle_reverse().unwrap();
    export(&mut desktop, &out, "changed");
    let steps = 1 + 1 + 4 + 1 + 1 + 2 + 2 + 2;
    undo_and_redo(&mut desktop, &before, steps);

    println!("save and reopen");
    let edited = desktop.draft().unwrap().clone();
    desktop.save().unwrap();
    desktop.close_project().unwrap();
    drop(desktop);
    let mut desktop = fresh(&settings);
    desktop.open_folder(&project).unwrap();
    desktop.attach_gpu(&state);
    assert!(desktop.draft().unwrap() == &edited, "it opened otherwise");
    undo_and_redo(&mut desktop, &before, steps);
    export(&mut desktop, &out, "reopened");

    println!("flatten");
    for _ in 0..4 {
        desktop.undo().unwrap();
    }
    // The recorder began first, so the clip opens with nothing to see.
    let first = cuts(&desktop).remove(0);
    let camera = view_of(&desktop, &first).starts.0 + first.target.start.0;
    desktop
        .apply(Request::Trim {
            segment_id: first.id.clone(),
            edge: TrimEdge::Start,
            time: Micros(camera.max(first.target.start.0)),
        })
        .unwrap();
    export(&mut desktop, &out, "trimmed");
    desktop.select(Some(first.id));
    desktop.flatten_multicam().unwrap();
    println!("  {}", desktop.notice());
    assert!(cuts(&desktop).is_empty());
    export(&mut desktop, &out, "flat");
    desktop.undo().unwrap();
    desktop.save().unwrap();
}

/// The angle `cut` shows, as the inspector has it.
fn view_of(desktop: &Shell, cut: &Segment) -> AngleView {
    let draft = desktop.draft().unwrap();
    let (_, multicam, inside) = inside_of(draft, cut).unwrap();
    let shown = multicam.shown(inside, cut.angle.as_deref()).unwrap();
    crate::shell::multicam::angle_view(draft, cut, multicam, inside, shown)
}
