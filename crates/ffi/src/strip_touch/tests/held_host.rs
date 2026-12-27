//! What the strip shows, against where the editor then puts the clip.

use std::sync::Arc;

use cutlass_model::Draft;

use super::super::held::LEAST_WIDTH;
use super::*;
use crate::tests::{Roots, Temp, fixture, still};
use crate::{Drag, PhoneHost, Spot};

const ZOOM: f64 = FIRST_PIXEL_SIZE;
const SECOND: i64 = 1_000_000;

struct Film {
    main: [SegmentId; 3],
    overlays: [SegmentId; 3],
    texts: [SegmentId; 2],
}

/// Main of three clips cut out of longer media; two rows of overlays, one
/// of them with a clip further on; and two titles on a row.
fn film(host: &mut PhoneHost) -> Film {
    let source = fixture("pattern.png");
    let part = |host: &mut PhoneHost, length: i64| {
        let media = host.import_probed(&source, still(length)).unwrap();
        host.append(&media).unwrap()
    };
    let main = [4, 3, 5].map(|seconds| part(host, seconds * SECOND));
    // Leave media past both ends of every main clip.
    for id in &main {
        let (start, end) = span_of(host.draft(), id);
        trim(host, id, false, end - 600_000);
        trim(host, id, true, start + 400_000);
    }
    let picture = host.import_probed(&source, still(2 * SECOND)).unwrap();
    let mut over = |at: i64| host.add_overlay(&picture, Micros(at)).unwrap();
    let overlays = [over(SECOND), over(1_500_000), over(6 * SECOND)];
    let texts = [
        host.add_text("Hi", "", Micros(0)).unwrap(),
        host.add_text("Yo", "", Micros(5 * SECOND)).unwrap(),
    ];
    Film {
        main,
        overlays,
        texts,
    }
}

fn trim(host: &mut PhoneHost, id: &SegmentId, start: bool, time: i64) {
    let drag = Drag {
        row: 0,
        time: Micros(time),
        snap: Micros(0),
        playhead: Micros(0),
    };
    host.trim(id, start, drag).unwrap();
}

fn span_of(draft: &Draft, id: &SegmentId) -> (i64, i64) {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == id)
        .map(|segment| (segment.target.start.0, segment.target.end().0))
        .unwrap()
}

/// The time `points` from `rest` stands for, to the microsecond.
fn at(rest: i64, points: f64, zoom: f64) -> i64 {
    rest + (points / zoom).round() as i64
}

/// What one drag did, for the tests to count.
#[derive(Default)]
struct Done {
    line: bool,
    opened: bool,
    /// The editor put the clip somewhere other than under the finger.
    held_back: bool,
    recorded: bool,
}

struct Phone<'a> {
    host: &'a mut PhoneHost,
    strip: StripTouch,
    focus: Option<RowGroup>,
    zoom: f64,
}

impl Phone<'_> {
    /// Drag `id` as a phone does, record what the strip says to, check the
    /// last look against the draft, read it back, and undo it.
    fn drag(&mut self, id: &SegmentId, grab: Grab, dx: f64, dy: f64, playhead: Micros) -> Done {
        let what = format!(
            "{id:?} {grab:?} by {dx}, {dy} at {} {playhead:?}",
            self.zoom
        );
        let before = self.host.draft().clone();
        let revision = self.host.revision();
        let rest = span_of(&before, id);
        let lanes = self.host.lanes();
        let main = lanes.iter().find(|lane| lane.main).unwrap().clone();

        let begun = self.strip.begin(id, grab, playhead).expect(&what);
        let snap = self.host.drag_snap(id, grab.edge(), begun.snap).unwrap();
        self.strip
            .give_snap(begun.look.drag, Arc::new(snap), playhead)
            .unwrap();
        let look = self.strip.drag(dx, dy, 200.0, playhead).unwrap();
        assert_eq!(self.host.revision(), revision, "{what}: a look records");

        let mut done = Done {
            line: look.line.is_some(),
            ..Done::default()
        };
        match (self.strip.drop_held(dx, dy, playhead), &look.place) {
            (
                Dropped::Move {
                    clip,
                    spot,
                    start,
                    snap,
                },
                HeldPlace::Move { x, opens_y, .. },
            ) => {
                assert_eq!(&clip, id);
                let drag = Drag {
                    row: u32::try_from(spot.row).unwrap(),
                    time: start,
                    snap,
                    playhead,
                };
                let spot = if spot.between {
                    Spot::Between
                } else {
                    Spot::On
                };
                let landing = self.host.move_landing(id, drag, spot).unwrap().unwrap();
                let line = landing
                    .opens
                    .then(|| self.strip.gap_y(id, usize::try_from(landing.row).unwrap()));
                assert_eq!(*opens_y, line, "{what}");
                done.opened = landing.opens;

                let landed = self.host.move_clip(id, drag, spot).unwrap();
                assert_eq!(at(rest.0, *x, self.zoom), landed.0, "{what}");
                let now = span_of(self.host.draft(), id);
                assert_eq!(now, (landed.0, landed.0 + rest.1 - rest.0), "{what}");
                done.held_back = landed != start;
            }
            (
                Dropped::Trim {
                    clip,
                    start_edge,
                    time,
                    snap,
                },
                HeldPlace::Trim {
                    cut,
                    width,
                    push,
                    lead,
                    edge,
                    ..
                },
            ) => {
                assert_eq!((&clip, Some(start_edge)), (id, grab.edge()));
                let drag = Drag {
                    row: 0,
                    time,
                    snap,
                    playhead,
                };
                let landed = self.host.trim(id, start_edge, drag).unwrap();
                assert_eq!(*edge, landed, "{what}");
                done.held_back = landed != time;
                let now = span_of(self.host.draft(), id);
                let length = now.1 - now.0;
                // A clip too short to draw is drawn at its least width.
                if *width > LEAST_WIDTH {
                    assert_eq!(at(0, *width, self.zoom), length, "{what}");
                    let gone = at(0, *cut, self.zoom);
                    assert_eq!(
                        gone + length,
                        if start_edge { rest.1 - rest.0 } else { length }
                    );
                    // Main packs behind it by as much as the strip said.
                    let after = self
                        .host
                        .lanes()
                        .into_iter()
                        .find(|lane| lane.main)
                        .unwrap();
                    for (old, new) in main.clips.iter().zip(&after.clips) {
                        if !start_edge && old.start.0 >= rest.1 {
                            assert_eq!(at(old.start.0, *push, self.zoom), new.start.0, "{what}");
                        }
                    }
                }
                let first = main.clips.first().is_some_and(|clip| &clip.id == id);
                let wanted = if first { cut.min(0.0) } else { 0.0 };
                assert!((lead - wanted).abs() < 1e-6, "{what}: {look:?}");
            }
            // Back where it was, so there is nothing to wait for or undo.
            (Dropped::Nothing, place) => {
                match place {
                    HeldPlace::Move { x, opens_y, .. } => {
                        assert_eq!((*x, *opens_y), (0.0, None), "{what}");
                    }
                    HeldPlace::Trim { cut, edge, .. } => {
                        let resting = if grab == Grab::TrimStart {
                            rest.0
                        } else {
                            rest.1
                        };
                        assert_eq!((*cut, edge.0), (0.0, resting), "{what}");
                    }
                    HeldPlace::Reorder { .. } => panic!("{what}: {place:?}"),
                }
                assert_eq!(self.strip.look(playhead), None, "{what}");
                return done;
            }
            (dropped, place) => panic!("{what}: {dropped:?} after {place:?}"),
        }
        assert_ne!(
            self.host.draft(),
            &before,
            "{what}: an undo step for nothing"
        );

        // Read back: at its new place and no longer held.
        self.strip.set_lanes(self.host.lanes(), self.focus);
        assert!(self.strip.landed(begun.look.drag), "{what}");
        assert_eq!(self.strip.look(playhead), None);

        done.recorded = self.host.revision() != revision;
        if done.recorded {
            self.host.undo().unwrap();
            self.strip.set_lanes(self.host.lanes(), self.focus);
        }
        assert_eq!(self.host.draft(), &before, "{what}: one undo");
        done
    }
}

const PLAYHEADS: [Micros; 2] = [Micros(0), Micros(2_345_678)];

#[test]
fn a_moved_clip_lands_where_the_last_look_had_it() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let film = film(&mut host);
    let (mut lines, mut opened, mut free, mut held_back) = (0, 0, 0, 0);
    // One row for each kind, then each kind's own rows.
    for focus in [
        None,
        Some(RowGroup::Overlays),
        Some(RowGroup::TextAndStickers),
    ] {
        let mut strip = StripTouch::new();
        strip.set_view(390.0, 400.0, ZOOM);
        strip.set_lanes(host.lanes(), focus);
        let mut phone = Phone {
            host: &mut host,
            strip,
            focus,
            zoom: ZOOM,
        };
        let clips = match focus {
            Some(RowGroup::Overlays) => film.overlays.to_vec(),
            Some(_) => film.texts.to_vec(),
            None => [&film.overlays[..], &film.texts[..]].concat(),
        };
        for id in &clips {
            for playhead in PLAYHEADS {
                for dx in [-900.0, -61.3, -7.0, 0.0, 33.3, 118.0, 299.5, 2_000.0] {
                    // On its row, each gap, other rows, over main, below all.
                    for dy in [-200.0, -48.0, -24.0, 0.0, 24.0, 48.0, 72.0, 400.0] {
                        let done = phone.drag(id, Grab::Move, dx, dy, playhead);
                        lines += usize::from(done.line);
                        opened += usize::from(done.opened);
                        free += usize::from(!done.line && !done.opened);
                        held_back += usize::from(done.held_back);
                    }
                }
            }
        }
    }
    let all = [lines, opened, free, held_back];
    assert!(all.iter().all(|count| *count > 20), "{all:?}");
}

#[test]
fn a_trimmed_edge_lands_where_the_last_look_had_it() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let film = film(&mut host);
    let clips = [&film.main[..], &film.overlays[..], &film.texts[..]].concat();
    let (mut lines, mut held_back) = (0, 0);
    for zoom in [ZOOM / 4.0, ZOOM, ZOOM * 20.0] {
        let mut strip = StripTouch::new();
        strip.set_view(390.0, 400.0, zoom);
        strip.set_lanes(host.lanes(), None);
        let mut phone = Phone {
            host: &mut host,
            strip,
            focus: None,
            zoom,
        };
        for id in &clips {
            for grab in [Grab::TrimStart, Grab::TrimEnd] {
                for playhead in PLAYHEADS {
                    for seconds in [-20.0, -1.07, -0.31, -0.002, 0.0, 0.05, 0.43, 1.0, 20.0] {
                        let dx = seconds * SECOND as f64 * zoom;
                        let done = phone.drag(id, grab, dx, 0.0, playhead);
                        lines += usize::from(done.line);
                        held_back += usize::from(done.held_back);
                    }
                }
            }
        }
    }
    assert!(lines > 20 && held_back > 50, "{lines} {held_back}");
}

/// A grip pulled past the other one used to save a clip of a microsecond,
/// which shows nothing on the strip or in the film.
#[test]
fn a_grip_dragged_past_the_other_leaves_a_clip_of_one_frame() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let film = film(&mut host);
    let frame = cutlass_editor::frame_margin(host.draft()).0;
    assert!(frame > 1);
    let playhead = Micros(30 * SECOND);
    for id in [&film.main[1], &film.overlays[2], &film.texts[1]] {
        for (grab, dx) in [(Grab::TrimStart, 900.0), (Grab::TrimEnd, -900.0)] {
            let before = host.draft().clone();
            let mut strip = StripTouch::new();
            strip.set_view(390.0, 400.0, ZOOM);
            strip.set_lanes(host.lanes(), None);
            let begun = strip.begin(id, grab, playhead).unwrap();
            let snap = host.drag_snap(id, grab.edge(), begun.snap).unwrap();
            strip.give_snap(begun.look.drag, Arc::new(snap), playhead);
            strip.drag(dx, 0.0, 200.0, playhead).unwrap();
            let Dropped::Trim {
                start_edge,
                time,
                snap,
                ..
            } = strip.drop_held(dx, 0.0, playhead)
            else {
                panic!("{id:?} {grab:?} is a trim")
            };
            let drag = Drag {
                row: 0,
                time,
                snap,
                playhead,
            };
            host.trim(id, start_edge, drag).unwrap();
            let (start, end) = span_of(host.draft(), id);
            assert_eq!(end - start, frame, "{id:?} {grab:?}");
            host.undo().unwrap();
            assert_eq!(host.draft().tracks, before.tracks, "{id:?} {grab:?}");
        }
    }
}

/// Both ends of every main clip have media past them: 0.4 seconds before
/// and 0.6 after.
#[test]
fn a_trim_past_the_medias_end_stops_there_at_both_edges() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let film = film(&mut host);
    let mut strip = StripTouch::new();
    strip.set_view(390.0, 400.0, ZOOM);
    strip.set_lanes(host.lanes(), None);
    for (index, id) in film.main.iter().enumerate() {
        for (grab, dx, past) in [
            (Grab::TrimStart, -300.0, 400_000.0),
            (Grab::TrimEnd, 300.0, 600_000.0),
        ] {
            let begun = strip.begin(id, grab, Micros(0)).unwrap();
            let snap = host.drag_snap(id, grab.edge(), begun.snap).unwrap();
            strip.give_snap(begun.look.drag, Arc::new(snap), Micros(0));
            let look = strip.drag(dx, 0.0, 200.0, Micros(0)).unwrap();
            assert_eq!(look.line, None, "the media stopped it, not a target");
            let HeldPlace::Trim {
                cut, push, lead, ..
            } = look.place
            else {
                panic!("{look:?}")
            };
            let past = past * ZOOM;
            let near = |ours: f64, wanted: f64| {
                assert!((ours - wanted).abs() < 1e-3, "{grab:?}: {look:?}");
            };
            match grab {
                Grab::TrimStart => {
                    near(cut, -past);
                    near(push, 0.0);
                    near(lead, if index == 0 { -past } else { 0.0 });
                }
                _ => {
                    near(cut, 0.0);
                    near(push, past);
                    near(lead, 0.0);
                }
            }
            strip.cancel();
        }
    }
}

/// An hour at 0.006 points a microsecond is 21.6 million points wide.
#[test]
fn a_long_clip_zoomed_all_the_way_in_lands_where_it_was_shown() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let source = fixture("pattern.png");
    let hour = 3_600 * SECOND;
    let media = host.import_probed(&source, still(hour)).unwrap();
    let main = host.append(&media).unwrap();
    let over = host.add_overlay(&media, Micros(0)).unwrap();
    let zoom = 0.006;
    let mut strip = StripTouch::new();
    strip.set_view(390.0, 400.0, zoom);
    strip.set_lanes(host.lanes(), None);
    let mut phone = Phone {
        host: &mut host,
        strip,
        focus: None,
        zoom,
    };
    let playhead = Micros(hour / 2);
    for dx in [-333.3, -0.4, 0.7, 41.9, 5_000.1] {
        phone.drag(&main, Grab::TrimEnd, dx, 0.0, playhead);
        phone.drag(&main, Grab::TrimStart, dx, 0.0, playhead);
        phone.drag(&over, Grab::Move, dx, 0.0, playhead);
    }
}

#[test]
fn a_cancelled_drag_leaves_the_project_as_it_was() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let film = film(&mut host);
    let before = host.draft().clone();
    let revision = host.revision();
    let mut strip = StripTouch::new();
    let rows = strip.set_lanes(host.lanes(), None);
    for (id, grab) in [
        (&film.overlays[0], Grab::Move),
        (&film.main[1], Grab::TrimEnd),
    ] {
        let begun = strip.begin(id, grab, Micros(0)).unwrap();
        let snap = host.drag_snap(id, grab.edge(), begun.snap).unwrap();
        strip.give_snap(begun.look.drag, Arc::new(snap), Micros(0));
        strip.drag(90.0, 48.0, 200.0, Micros(0)).unwrap();
        strip.cancel();
        assert_eq!(strip.drop_held(90.0, 48.0, Micros(0)), Dropped::Nothing);
    }
    assert_eq!((host.draft(), host.revision()), (&before, revision));
    assert_eq!(strip.set_focus(None), rows);
}
