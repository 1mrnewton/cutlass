//! Which cameras of a multi-camera clip have no sound track, asked of their
//! files. A project keeps that of the media it takes in, but one that took
//! it in before then says nothing, and a camera with no sound could be made
//! the one heard. So the files are read when that is about to be settled.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use cutlass_model::{Draft, MaterialRef, SegmentId};
use cutlass_session::Request;

use crate::draft::DraftTools;
use crate::tools::Media;

/// How long one `draft.apply` may read files. Those left over stay as they
/// were, not known to be silent.
const WITHIN: Duration = Duration::from_secs(20);

/// The clip whose sound `request` settles, and the one angle it asks to
/// hear, or `None` when the session is to choose among them all.
fn settles(request: &Request) -> Option<(&SegmentId, Option<&str>)> {
    match request {
        Request::CreateMulticam {
            segment_id, sound, ..
        } => Some((segment_id, sound.as_deref())),
        // With no angle named, the one there was goes on being heard.
        Request::SetMulticamSound {
            segment_id,
            angle: Some(angle),
            ..
        } => Some((segment_id, Some(angle))),
        _ => None,
    }
}

/// The files the clip `id` of `draft` would be heard from, as they are
/// stored: those of `angle`, or of every angle for `None`. Files the project
/// already says have no sound are left out.
fn files(draft: &Draft, id: &SegmentId, angle: Option<&str>, found: &mut HashSet<String>) {
    let clip = draft
        .tracks
        .iter()
        .flat_map(|row| &row.segments)
        .find(|clip| &clip.id == id);
    let Some(MaterialRef::Draft(material)) =
        clip.and_then(|clip| draft.materials.get(clip.material_id.as_str()))
    else {
        return;
    };
    let (Some(multicam), Some(inside)) = (&material.multicam, material.draft.as_deref()) else {
        return;
    };
    let rows: HashSet<&str> = multicam
        .angles
        .iter()
        .filter(|known| angle.is_none_or(|angle| known.id == angle))
        .map(|known| known.track.as_str())
        .collect();
    let clips = inside.tracks.iter();
    for clip in clips
        .filter(|row| rows.contains(row.id.as_str()))
        .flat_map(|row| &row.segments)
    {
        if let Some(MaterialRef::Video(video)) = inside.materials.get(clip.material_id.as_str())
            && video.kind == "video"
            && !video.no_sound
            && !video.has_sound_separated
            && !video.path.is_empty()
        {
            found.insert(video.path.clone());
        }
    }
}

/// Read the files `requests` would have a multi-camera clip heard from, and
/// tell the project of those with no sound track, so the session refuses
/// one that is asked for and does not choose one by itself.
pub(crate) fn note_silent_cameras(
    media: &mut impl Media,
    draft: &mut DraftTools,
    expected: u64,
    requests: &[Request],
) {
    if expected != draft.session().revision() || !requests.iter().any(|r| settles(r).is_some()) {
        return;
    }
    let mut asked = HashSet::new();
    let mut trial = draft.session().clone();
    let mut done = 0;
    for (index, request) in requests.iter().enumerate() {
        let Some((id, angle)) = settles(request) else {
            continue;
        };
        // The clip as the requests so far leave it. A title that is still to
        // be measured has no say in that.
        let before: Vec<Request> = requests[done..=index]
            .iter()
            .filter(|request| !matches!(request, Request::FitText { .. }))
            .cloned()
            .collect();
        // A combo that will not do is refused when it is applied.
        if trial.apply(trial.revision(), &before).is_err() {
            break;
        }
        done = index + 1;
        files(trial.draft(), id, angle, &mut asked);
    }
    let until = Instant::now() + WITHIN;
    let silent: HashSet<String> = asked
        .into_iter()
        .take_while(|_| Instant::now() < until)
        .filter(|file| media.has_sound(file) == Some(false))
        .collect();
    if !silent.is_empty() {
        draft.note_silent(&silent);
    }
}
