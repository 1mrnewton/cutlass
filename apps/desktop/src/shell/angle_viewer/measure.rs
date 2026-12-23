//! Real cameras played with the viewer open, to see that the program
//! picture does not pay for it.
//!
//! ```sh
//! CUTLASS_WALL=on CUTLASS_WALL_FILES=a.mp4:b.mp4:c.mp4:d.mp4 \
//!   cargo test --release -p cutlass --lib measure -- --ignored --nocapture
//! ```
//!
//! `CUTLASS_WALL` is `on` or `off`. `CUTLASS_WALL_PROXIES` names a folder to
//! keep proxies in and play them from; without it the files are played.
//! `CUTLASS_WALL_PICTURE` keeps the last picture of the wall as a PNG.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cutlass_model::{Angle, MaterialDraft, MaterialVideo, Multicam, Segment, TimeRange, Track};
use cutlass_store::Folder;

use super::*;
use crate::shell::proxy::Proxies;
use crate::shell::tests::{Temp, shell};

/// The window paints 60 times a second.
const PAINT: Duration = Duration::from_micros(16_667);
/// A paint longer than a frame of 30 a second is late whatever it shows.
const LATE: Duration = Duration::from_micros(33_333);
const PACE: i64 = 1_500_000;
const LENGTH: i64 = 23_000_000;

fn cameras_of(files: &[PathBuf]) -> Draft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 1920;
    inside.canvas_config.height = 1080;
    inside.duration = Micros(LENGTH);
    inside.tracks.clear();
    let mut angles = Vec::new();
    let span = || TimeRange::new(0, LENGTH);
    let readers = crate::readers::readers_with(crate::register_codecs().0);
    for (index, file) in files.iter().enumerate() {
        let info = readers.probe(file).unwrap();
        let id = format!("cam-{index}");
        let mut video = MaterialVideo::new(id.clone());
        video.kind = "video".to_owned();
        video.path = file.display().to_string();
        video.width = info.width.unwrap().try_into().unwrap();
        video.height = info.height.unwrap().try_into().unwrap();
        video.duration = Micros(LENGTH);
        inside.materials.videos.push(video);
        let mut row = Track::main(id.as_str());
        let mut clip = Segment::new(format!("in-{index}"), id.as_str(), span());
        clip.source_range = Some(span());
        row.segments.push(clip);
        inside.tracks.push(row);
        angles.push(Angle {
            name: format!("Camera {}", index + 1),
            track: id.as_str().into(),
            id,
            ..Angle::default()
        });
    }
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside);
    material.multicam = Some(Multicam {
        angles,
        ..Multicam::default()
    });
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = 1920;
    draft.canvas_config.height = 1080;
    draft.materials.drafts.push(material);
    let mut cut = Segment::new("cut", "cams", span());
    cut.source_range = Some(span());
    cut.angle = Some("cam-0".to_owned());
    draft.tracks[0].segments.push(cut);
    draft.duration = Micros(LENGTH);
    draft
}

/// The most memory this process has resident while `on`, in megabytes.
fn watch_memory(on: Arc<AtomicBool>, most: Arc<AtomicU64>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while on.load(Ordering::Relaxed) {
            let read = std::process::Command::new("ps")
                .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                .output();
            if let Ok(read) = read
                && let Ok(kilobytes) = String::from_utf8_lossy(&read.stdout).trim().parse::<u64>()
            {
                most.fetch_max(kilobytes / 1024, Ordering::Relaxed);
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    })
}

#[test]
#[ignore = "plays the movies CUTLASS_WALL_FILES names in real time"]
fn the_program_picture_keeps_up_with_the_viewer_open() {
    let Some(files) = std::env::var_os("CUTLASS_WALL_FILES") else {
        eprintln!("skipped: CUTLASS_WALL_FILES names no movies");
        return;
    };
    let files: Vec<PathBuf> = std::env::split_paths(&files).collect();
    let on = std::env::var("CUTLASS_WALL").is_ok_and(|on| on == "on");
    let Some(state) = tests::gpu() else {
        return;
    };
    let temp = Temp::new();
    Folder::new(cameras_of(&files)).save(&temp.path).unwrap();
    let mut desktop = shell();
    let proxies = std::env::var_os("CUTLASS_WALL_PROXIES");
    if let Some(folder) = &proxies {
        desktop.proxies = Proxies::new(PathBuf::from(folder));
    }
    desktop.open_folder(&temp.path).unwrap();
    desktop.set_project_proxies(proxies.is_some()).unwrap();
    desktop.attach_gpu(&state);
    let end = Instant::now() + Duration::from_secs(1_800);
    while proxies.is_some() && desktop.proxied().len() < files.len() {
        assert!(Instant::now() < end, "the proxies were never made");
        desktop.poll_proxies();
        std::thread::sleep(Duration::from_millis(50));
    }
    if on {
        desktop.toggle_angle_viewer().unwrap();
    }
    desktop.preview_texture().unwrap().expect("first frame");
    desktop.angle_wall();
    while desktop.angle_viewer_pending() {
        std::thread::sleep(Duration::from_millis(5));
        desktop.angle_wall();
    }
    desktop.angles.put_up.clear();

    let watching = Arc::new(AtomicBool::new(true));
    let memory = Arc::new(AtomicU64::new(0));
    let watcher = watch_memory(Arc::clone(&watching), Arc::clone(&memory));
    desktop.play();
    let started = Instant::now();
    let mut last = started;
    let (mut paints, mut stale, mut long, mut switches) = (0_u32, 0_u32, 0_u32, 0_i64);
    let (mut worst, mut wall_worst) = (Duration::ZERO, Duration::ZERO);
    let mut asked: Option<Instant> = None;
    let mut arrivals = Vec::new();
    let mut behind = Vec::new();
    let mut rates = [0_u32; 3];
    while desktop.playing() && desktop.playhead.0 < LENGTH - 100_000 {
        let now = Instant::now();
        desktop.advance(i64::try_from((now - last).as_micros()).unwrap());
        last = now;
        if desktop.playhead.0 / PACE > switches {
            switches += 1;
            let next = usize::try_from(switches).unwrap() % files.len();
            asked = Some(Instant::now());
            desktop.show_angle(&format!("cam-{next}")).unwrap();
        }
        desktop.preview_texture().unwrap();
        let program = now.elapsed();
        if on {
            desktop.angle_wall();
            wall_worst = wall_worst.max(now.elapsed() - program);
            if let Some(shown) = desktop.angles.put_up.last() {
                behind.push(desktop.playhead.0 - shown.0);
            }
            rates[match desktop.angles.pace.rate() {
                30 => 0,
                15 => 1,
                _ => 2,
            }] += 1;
        }
        // The window's own drawing would wait for the GPU here.
        let _ = state
            .device
            .poll(eframe::wgpu::PollType::wait_indefinitely());
        let took = now.elapsed();
        paints += 1;
        worst = worst.max(took);
        long += u32::from(took > LATE);
        // A picture waited for after a switch is counted by itself.
        stale += u32::from(desktop.preview_late);
        if !desktop.preview_pending()
            && let Some(from) = asked.take()
        {
            arrivals.push(from.elapsed());
        }
        std::thread::sleep(PAINT.saturating_sub(took));
    }
    let seconds = started.elapsed().as_secs_f64();
    watching.store(false, Ordering::Relaxed);
    watcher.join().unwrap();
    arrivals.sort_unstable();
    behind.sort_unstable();
    let millis = |time: Option<&Duration>| time.map_or(0.0, |time| time.as_secs_f64() * 1e3);
    let wall = desktop.angles.put_up.len();
    println!(
        "wall {} proxies {}: {paints} paints in {seconds:.1} s, {stale} with a late program picture, \
         {long} longer than 33 ms, longest {:.1} ms (viewer's part {:.1} ms); wall {:.1} pictures a second, \
         {} ms behind in the middle, {} at most, paced at 30/15/8 for {rates:?} paints; \
         {} switches, picture after {:.0} ms in the middle, {:.0} at most; {} MB resident",
        if on { "on" } else { "off" },
        if proxies.is_some() { "on" } else { "off" },
        millis(Some(&worst)),
        millis(Some(&wall_worst)),
        wall as f64 / seconds,
        behind.get(behind.len() / 2).map_or(0, |time| time / 1_000),
        behind.last().map_or(0, |time| time / 1_000),
        arrivals.len(),
        millis(arrivals.get(arrivals.len() / 2)),
        millis(arrivals.last()),
        memory.load(Ordering::Relaxed),
    );
    if on && let Some(path) = std::env::var_os("CUTLASS_WALL_PICTURE") {
        let (rgba, width) = desktop.gpu.as_ref().unwrap().read_wall().unwrap();
        let height = u32::try_from(rgba.len()).unwrap() / 4 / width;
        image::save_buffer(path, &rgba, width, height, image::ColorType::Rgba8).unwrap();
    }
    desktop.undo().unwrap();
    assert_eq!(tests::cuts(&desktop).len(), 1, "one take, one step");
}
