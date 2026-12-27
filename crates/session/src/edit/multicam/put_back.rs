//! An angle's clips put back on its row after the inside of its
//! multi-camera clip was edited as any draft.
//!
//! The rows inside are the angles. A clip dragged off its angle's row would
//! play over every cut, and leave the angle with nothing to show. It keeps
//! its new time, which is what moving it can mean here.

use std::collections::HashSet;

use cutlass_model::{Draft, Multicam, SegmentId, TimeRange, Track, TrackFlag, TrackId};

/// Put each clip that was on an angle's row in `old`, and is on a row of no
/// angle in `inside`, back on the row of its angle where there is room. A
/// row that went when its last clip was dragged off comes back. A clip on
/// another angle's row was given to that angle and stays.
pub(super) fn put_back(old: &Draft, inside: &mut Draft, multicam: &mut Multicam) {
    let named: HashSet<TrackId> = multicam
        .angles
        .iter()
        .map(|angle| angle.track.clone())
        .collect();
    let mut taken = named;
    let mut emptied: HashSet<TrackId> = HashSet::new();
    for angle in &mut multicam.angles {
        let Some(was) = old.tracks.iter().find(|row| row.id == angle.track) else {
            continue;
        };
        let own: HashSet<&SegmentId> = was.segments.iter().map(|clip| &clip.id).collect();
        let strays = |row: &Track| {
            !taken.contains(&row.id) && row.segments.iter().any(|clip| own.contains(&clip.id))
        };
        let Some(first) = inside.tracks.iter().position(strays) else {
            continue;
        };
        if inside.tracks.iter().all(|row| row.id != angle.track) {
            let row = &mut inside.tracks[first];
            if row.segments.iter().all(|clip| own.contains(&clip.id)) {
                // The new row holds nothing else, so it is the angle's now.
                angle.track = row.id.clone();
                row.name.clone_from(&was.name);
                row.is_default_name = was.is_default_name;
            } else {
                let mut row = super::without_clips(was);
                if row.is_main() && inside.tracks.iter().any(Track::is_main) {
                    row.flag = TrackFlag::SubVideo;
                }
                inside.tracks.insert(first, row);
            }
        }
        taken.insert(angle.track.clone());
        let mut lifted = Vec::new();
        let Some(home) = inside.tracks.iter().find(|row| row.id == angle.track) else {
            continue;
        };
        let mut filled: Vec<TimeRange> = home.segments.iter().map(|c| c.target.clone()).collect();
        for row in &mut inside.tracks {
            if taken.contains(&row.id) {
                continue;
            }
            let held = !row.segments.is_empty();
            row.segments.retain(|clip| {
                let room = own.contains(&clip.id)
                    && filled.iter().all(|other| {
                        clip.target.end() <= other.start || other.end() <= clip.target.start
                    });
                if room {
                    filled.push(clip.target.clone());
                    lifted.push(clip.clone());
                }
                !room
            });
            if held && row.segments.is_empty() {
                emptied.insert(row.id.clone());
            }
        }
        if let Some(home) = inside.tracks.iter_mut().find(|row| row.id == angle.track) {
            home.segments.append(&mut lifted);
            home.segments.sort_by_key(|clip| clip.target.start.0);
        }
    }
    // As any edit does with a lane it empties.
    inside
        .tracks
        .retain(|row| row.is_main() || !emptied.contains(&row.id));
}
