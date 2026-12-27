//! The projects the asks are made on, built from session requests so each
//! is a draft the session itself made, and what the stand-in machine knows
//! about them: its files and the words spoken in them.

use cutlass_session::{Draft, Request, Session};

use crate::host::{File, Host};

/// A project a case starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Project {
    /// A 20-second holiday cut: three clips on main (beach `seg-1` 0 to 6 s,
    /// market `seg-2` 6 to 14 s, sunset `seg-3` 14 to 20 s), music `seg-4`
    /// under all of it, the title `seg-5` "Summer trip" over the first
    /// 3 s, and an unplaced logo picture `mat-4` in the library.
    Trip,
    /// [`Project::Trip`] just after the user removed the sunset clip, with
    /// that removal on the undo stack.
    TripAfterRemove,
    /// A 20-second talking clip `seg-1` with pauses between its sentences.
    Talk,
    /// A new project: the main track and nothing on it.
    Empty,
}

const TRIP: &str = r#"[
    {"op":"import","medium":{"video":{"id":"mat-1","type":"video","path":"/Users/ama/Movies/trip/beach.mp4","width":1920,"height":1080,"duration":12000000,"has_audio":true}}},
    {"op":"import","medium":{"video":{"id":"mat-2","type":"video","path":"/Users/ama/Movies/trip/market.mp4","width":1920,"height":1080,"duration":20000000,"has_audio":true}}},
    {"op":"import","medium":{"video":{"id":"mat-3","type":"video","path":"/Users/ama/Movies/trip/sunset.mp4","width":1920,"height":1080,"duration":9000000,"has_audio":true}}},
    {"op":"import","medium":{"video":{"id":"mat-4","type":"photo","path":"/Users/ama/Pictures/logo.png","width":512,"height":512,"duration":10800000000,"has_audio":false}}},
    {"op":"import","medium":{"audio":{"id":"mat-5","type":"music","path":"/Users/ama/Music/highlife.m4a","duration":60000000}}},
    {"op":"place","track_id":"main","segment":{"id":"seg-1","material_id":"mat-1","target_timerange":{"start":0,"duration":6000000},"source_timerange":{"start":0,"duration":6000000}}},
    {"op":"place","track_id":"main","segment":{"id":"seg-2","material_id":"mat-2","target_timerange":{"start":6000000,"duration":8000000},"source_timerange":{"start":2000000,"duration":8000000}}},
    {"op":"place","track_id":"main","segment":{"id":"seg-3","material_id":"mat-3","target_timerange":{"start":14000000,"duration":6000000},"source_timerange":{"start":0,"duration":6000000}}},
    {"op":"insert_track","track_id":"audio-1","kind":"audio"},
    {"op":"place","track_id":"audio-1","segment":{"id":"seg-4","material_id":"mat-5","target_timerange":{"start":0,"duration":20000000},"source_timerange":{"start":0,"duration":20000000}}},
    {"op":"add_text","track_id":"text-1","segment_id":"seg-5","material_id":"mat-6","start":0,"duration":3000000,"content":"Summer trip","face":"Inter[opsz,wght].ttf"}
]"#;

const TALK: &str = r#"[
    {"op":"import","medium":{"video":{"id":"mat-1","type":"video","path":"/Users/kofi/Movies/jollof.mp4","width":1920,"height":1080,"duration":20000000,"has_audio":true}}},
    {"op":"place","track_id":"main","segment":{"id":"seg-1","material_id":"mat-1","target_timerange":{"start":0,"duration":20000000},"source_timerange":{"start":0,"duration":20000000}}}
]"#;

/// The words spoken in [`Project::Talk`], one a line as a speech poll
/// answers them: `<start_us> <end_us> <word>` on the timeline clock.
///
/// Between the sentences: 2.0 s after "channel", 0.4 s after "rice",
/// 3.5 s after the first "it", 0.8 s after "clear".
pub const TALK_WORDS: &str = "\
500000 800000 Hi
800000 1300000 everyone
1300000 1700000 welcome
1700000 2000000 back
2000000 2200000 to
2200000 2400000 the
2400000 3000000 channel
5000000 5500000 today
5500000 5700000 we
5700000 5900000 are
5900000 6400000 making
6400000 7000000 jollof
7000000 7600000 rice
8000000 8300000 the
8300000 8500000 way
8500000 8700000 my
8700000 9800000 grandmother
9800000 10100000 made
10100000 10400000 it
13900000 14300000 first
14300000 14700000 wash
14700000 14900000 the
14900000 15300000 rice
15300000 15700000 until
15700000 15900000 the
15900000 16400000 water
16400000 16800000 runs
16800000 17500000 clear
18300000 18600000 then
18600000 18800000 set
18800000 19000000 it
19000000 19600000 aside";

/// What a full path starts with on this system, before its first `/`: the
/// drive on Windows, and nothing elsewhere.
#[cfg(windows)]
macro_rules! drive {
    () => {
        "C:"
    };
}

#[cfg(not(windows))]
macro_rules! drive {
    () => {
        ""
    };
}

pub(crate) use drive;

/// A clip the user can name that is not in the project yet. Its path goes
/// through the assistant's tools, which take full paths only, and one that
/// names no drive is not full on Windows.
pub const DANCE: &str = concat!(drive!(), "/Users/ama/Movies/trip/dance.mp4");

/// The edit undo can take back in [`Project::TripAfterRemove`].
const REMOVE_SUNSET: &str = r#"[{"op":"remove","segment_id":"seg-3"}]"#;

impl Project {
    /// The open session, at revision 0 for a fresh open, with the history
    /// the user made in it.
    #[must_use]
    pub fn session(self) -> Session {
        match self {
            Self::Trip => opened(TRIP),
            Self::Talk => opened(TALK),
            Self::Empty => Session::open(Draft::empty("bench")),
            Self::TripAfterRemove => {
                let mut session = opened(TRIP);
                apply(&mut session, REMOVE_SUNSET);
                session
            }
        }
    }

    /// The machine this project is edited on.
    #[must_use]
    pub fn host(self) -> Host {
        match self {
            Self::Talk => Host::new(
                vec![File::video("/Users/kofi/Movies/jollof.mp4", 20, 1920, 1080)],
                TALK_WORDS,
            ),
            Self::Trip | Self::TripAfterRemove | Self::Empty => Host::new(
                vec![
                    File::video("/Users/ama/Movies/trip/beach.mp4", 12, 1920, 1080),
                    File::video("/Users/ama/Movies/trip/market.mp4", 20, 1920, 1080),
                    File::video("/Users/ama/Movies/trip/sunset.mp4", 9, 1920, 1080),
                    File::video(DANCE, 10, 1920, 1080),
                ],
                "",
            ),
        }
    }
}

/// The requests in `json`. These are this file's own; one that does not
/// read leaves a project the cases' tests catch.
fn requests(json: &str) -> Vec<Request> {
    serde_json::from_str(json).unwrap_or_default()
}

/// Apply each request in `json` as its own undo step.
fn apply(session: &mut Session, json: &str) {
    for request in &requests(json) {
        let revision = session.revision();
        // A refused request leaves a project the cases' tests catch: their
        // reference edits no longer pass.
        let _ = session.apply(revision, std::slice::from_ref(request));
    }
}

/// The draft `json` builds, opened fresh with no history.
fn opened(json: &str) -> Session {
    let mut session = Session::open(Draft::empty("bench"));
    apply(&mut session, json);
    Session::open(session.draft().clone())
}

#[cfg(test)]
mod tests {
    use cutlass_session::Session;

    use super::{Project, TALK_WORDS, requests};

    fn has(session: &Session, id: &str) -> bool {
        session
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .any(|segment| segment.id.as_str() == id)
    }

    #[test]
    fn every_project_builds_from_requests_the_session_takes() {
        for json in [super::TRIP, super::TALK, super::REMOVE_SUNSET] {
            assert!(!requests(json).is_empty(), "{json}");
        }
        let trip = Project::Trip.session();
        assert_eq!(trip.revision(), 0);
        assert!(!trip.can_undo());
        assert_eq!(trip.draft().duration.0, 20_000_000);
        for id in ["seg-1", "seg-2", "seg-3", "seg-4", "seg-5"] {
            assert!(has(&trip, id), "{id} is not in the trip");
        }
        assert_eq!(Project::Talk.session().draft().duration.0, 20_000_000);
        assert!(
            Project::Empty
                .session()
                .draft()
                .tracks
                .iter()
                .all(|track| track.segments.is_empty())
        );
    }

    #[test]
    fn the_removal_can_be_undone() {
        let mut session = Project::TripAfterRemove.session();
        assert!(!has(&session, "seg-3"));
        assert!(session.can_undo());
        session.undo().unwrap();
        assert!(has(&session, "seg-3"));
    }

    #[test]
    fn the_spoken_words_are_in_order_and_inside_the_clip() {
        let mut last_end = 0;
        for line in TALK_WORDS.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(parts.len(), 3, "{line}");
            let start: i64 = parts[0].parse().unwrap();
            let end: i64 = parts[1].parse().unwrap();
            assert!(
                start >= last_end && end > start && end <= 20_000_000,
                "{line}"
            );
            last_end = end;
        }
        assert_eq!(TALK_WORDS.lines().count(), 32);
    }
}
