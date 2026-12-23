//! Isolate voice on the timeline: the requests that put a clip's voice,
//! and with Keep remaining audio everything else, on clips of their own
//! under it, as one undo step.
//!
//! The sounds are made first, apart from the draft, as files that start
//! where the clip's stretch of its file starts and last as long. Each new
//! clip plays its whole file at the clip's place, speed, direction and
//! volume, on a free sound row or a new one, linked to the clip so they
//! move together. The clip itself is turned down to silence, so the voice
//! is not heard twice; undo brings it back. Volume keys play over a clip's
//! stored volume, so a clip with them gives them to the new clips, each
//! value at its time with its easing, and keeps none.
//!
//! What shaped the clip's sound shapes the new clips': its Normalize gain,
//! Fill channel and fades go to both, and its Voice changer to the voice
//! alone, since a changed voice is not what the rest of the sound is.

use std::ffi::OsStr;
use std::path::Path;

use cutlass_model::{
    CommonKeyframe, CommonKeyframeGroup, Draft, MaterialAudio, MaterialId, MaterialRef, Micros,
    Segment, SegmentId, TimeRange, TrackAttribute, TrackId, TrackType, VOLUME_KEY, put_key,
    segment_speed_curve,
};
use cutlass_session::{ImportedMedium, Request};

/// The sounds Isolate voice made for a clip: where each is stored, as the
/// material's path says it, how long they last, and the clip's name, which
/// names them "<name> voice" and "<name> rest".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolatedSounds {
    pub name: String,
    pub voice: String,
    pub rest: Option<String>,
    pub duration: Micros,
}

impl IsolatedSounds {
    /// The sounds at `voice` and `rest`, made from the file `source` for
    /// clip `source_id`, as the project at `root` stores them: a sound
    /// inside the project is named from the project's folder, so the
    /// project moves with its sounds. They are named for the clip: its
    /// sound's own name, or its file's without the extension.
    #[must_use]
    pub fn for_clip(
        draft: &Draft,
        root: &Path,
        source_id: &SegmentId,
        source: &Path,
        voice: &Path,
        rest: Option<&Path>,
        duration: Micros,
    ) -> Self {
        let clip_name = clip(draft, source_id)
            .map(|segment| clip_name(draft, segment))
            .unwrap_or_default();
        let name = match Path::new(&clip_name).file_stem() {
            Some(stem) if source.file_name() == Some(OsStr::new(&clip_name)) => {
                stem.to_string_lossy().into_owned()
            }
            _ => clip_name,
        };
        Self {
            name,
            voice: stored_path(root, voice),
            rest: rest.map(|rest| stored_path(root, rest)),
            duration,
        }
    }
}

/// What the user knows a clip with a sound of its own as: a sound's name,
/// else its file's, else the clip's id.
fn clip_name(draft: &Draft, segment: &Segment) -> String {
    let file = |path: &str| {
        Path::new(path)
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
    };
    let named = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => file(&video.path),
        Some(MaterialRef::Audio(audio)) => audio
            .name()
            .map(str::to_owned)
            .or_else(|| file(&audio.path)),
        _ => None,
    };
    named.unwrap_or_else(|| segment.id.as_str().to_owned())
}

/// `path` as a material stores it: inside the project `root`, from the
/// project's folder; anywhere else, whole.
fn stored_path(root: &Path, path: &Path) -> String {
    let inside = root
        .canonicalize()
        .ok()
        .zip(path.canonicalize().ok())
        .and_then(|(root, path)| {
            path.strip_prefix(&root).ok().map(|inside| {
                inside
                    .components()
                    .map(|part| part.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/")
            })
        });
    inside.unwrap_or_else(|| path.to_string_lossy().into_owned())
}

/// Why a clip's voice cannot be put on a clip of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsolateRefusal(pub &'static str);

impl std::fmt::Display for IsolateRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for IsolateRefusal {}

/// Whether clip `source_id` can be isolated: on the timeline, playing a
/// stretch of its file at one speed. A speed curve is refused, since the
/// new clips would not follow it.
///
/// # Errors
///
/// Why not, for the user.
pub fn isolable(draft: &Draft, source_id: &SegmentId) -> Result<(), IsolateRefusal> {
    let source = clip(draft, source_id)?;
    if source
        .source_range
        .as_ref()
        .is_none_or(|range| range.duration.0 <= 0)
    {
        return Err(IsolateRefusal("the clip plays none of its file"));
    }
    if segment_speed_curve(&draft.materials.speeds, source).is_some() {
        return Err(IsolateRefusal(
            "Isolate voice takes a clip at one speed; take its speed curve off first",
        ));
    }
    Ok(())
}

fn clip<'a>(draft: &'a Draft, source_id: &SegmentId) -> Result<&'a Segment, IsolateRefusal> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == source_id)
        .ok_or(IsolateRefusal("the clip is not on the timeline"))
}

/// The requests that put `sounds` on clips under clip `source_id`, as one
/// undo step. `fresh` makes an unused id from a prefix.
///
/// # Errors
///
/// Why the clip cannot be isolated ([`isolable`]).
pub fn isolate_requests(
    draft: &Draft,
    source_id: &SegmentId,
    sounds: &IsolatedSounds,
    fresh: &mut dyn FnMut(&str) -> String,
) -> Result<Vec<Request>, IsolateRefusal> {
    isolable(draft, source_id)?;
    let source = clip(draft, source_id)?;
    let files = std::iter::once((&sounds.voice, "voice"))
        .chain(sounds.rest.iter().map(|rest| (rest, "rest")));
    let fades = fades(draft, source);
    let mut requests = Vec::new();
    let mut taken: Vec<TrackId> = Vec::new();
    for (path, part) in files {
        let material_id = MaterialId::new(fresh("voice"));
        let mut material = MaterialAudio {
            id: material_id.clone(),
            path: path.clone(),
            duration: sounds.duration,
            ..MaterialAudio::default()
        };
        material.set_name(format!("{} {part}", sounds.name).trim());
        requests.push(Request::Import {
            medium: ImportedMedium::Audio(Box::new(material)),
        });
        let track_id = match free_row(draft, &source.target, &taken) {
            Some(track_id) => track_id,
            None => {
                let track_id = TrackId::new(fresh("sound"));
                requests.push(Request::InsertTrack {
                    track_id: track_id.clone(),
                    kind: TrackType::Audio,
                });
                track_id
            }
        };
        taken.push(track_id.clone());
        let segment_id = SegmentId::new(fresh("voice"));
        let mut segment = Segment::new(segment_id.clone(), material_id, source.target.clone());
        segment.source_range = Some(TimeRange::new(0, sounds.duration.0));
        segment.speed = source.speed;
        segment.volume = source.volume;
        segment.last_nonzero_volume = source.last_nonzero_volume;
        segment.is_tone_modify = source.is_tone_modify;
        segment.reverse = source.reverse;
        segment.normalize = source.normalize.clone();
        segment.fill_channel = source.fill_channel;
        if part == "voice" {
            segment.voice = source.voice.clone();
        }
        for (key, value) in volume_keys(source) {
            put_key(&mut segment, VOLUME_KEY, key.time_offset, value);
            ease_as(&mut segment, key);
        }
        requests.push(Request::Place {
            track_id,
            segment: Box::new(segment),
        });
        if let Some((fade_in, fade_out)) = fades {
            requests.push(Request::SetFade {
                segment_id: segment_id.clone(),
                fade_id: MaterialId::new(fresh("fade")),
                fade_in,
                fade_out,
            });
        }
        requests.push(Request::Link {
            owner: source_id.clone(),
            dependent: segment_id,
        });
    }
    requests.extend(silence_requests(source));
    Ok(requests)
}

/// The requests that turn a clip's own sound off.
pub(crate) fn silence_requests(source: &Segment) -> Vec<Request> {
    let mut requests = Vec::new();
    // A volume key plays in place of the stored volume, so the clip would
    // still be heard: the keys go, then the volume.
    if keys_volume(source) {
        requests.push(Request::SetKeyframes {
            segment_id: source.id.clone(),
            keyframes: source
                .common_keyframes
                .iter()
                .filter(|group| !is_volume(group))
                .cloned()
                .collect(),
        });
    }
    requests.push(Request::SetVolume {
        segment_id: source.id.clone(),
        volume: 0.0,
    });
    requests
}

/// Whether `group` keys a clip's volume, under either name the mix reads.
fn is_volume(group: &CommonKeyframeGroup) -> bool {
    group.property_type == VOLUME_KEY || group.property_type == "volume"
}

/// Whether a clip's volume is keyed.
pub(crate) fn keys_volume(source: &Segment) -> bool {
    source.common_keyframes.iter().any(is_volume)
}

/// `source`'s volume keys, each with its value.
fn volume_keys(source: &Segment) -> Vec<(&CommonKeyframe, f64)> {
    source
        .common_keyframes
        .iter()
        .filter(|group| is_volume(group))
        .flat_map(|group| &group.keyframe_list)
        .filter_map(|key| Some((key, key.values.first().copied()?)))
        .collect()
}

/// Give `segment`'s volume key at `key`'s time `key`'s easing: its curve
/// and both handles.
fn ease_as(segment: &mut Segment, key: &CommonKeyframe) {
    let put = segment
        .common_keyframes
        .iter_mut()
        .filter(|group| group.property_type == VOLUME_KEY)
        .flat_map(|group| &mut group.keyframe_list)
        .find(|put| put.time_offset == key.time_offset);
    if let Some(put) = put {
        put.curve_type.clone_from(&key.curve_type);
        put.graph_id.clone_from(&key.graph_id);
        put.left_control = key.left_control.clone();
        put.right_control = key.right_control.clone();
    }
}

/// `source`'s fade in and out, when it has either.
fn fades(draft: &Draft, source: &Segment) -> Option<(Micros, Micros)> {
    source
        .extra_material_refs
        .iter()
        .find_map(|id| match draft.materials.get(id.as_str()) {
            Some(MaterialRef::Fade(fade)) => Some((fade.fade_in_duration, fade.fade_out_duration)),
            _ => None,
        })
        .filter(|(fade_in, fade_out)| fade_in.0 > 0 || fade_out.0 > 0)
}

/// The first unlocked sound row free over `target` that is not `taken`.
fn free_row(draft: &Draft, target: &TimeRange, taken: &[TrackId]) -> Option<TrackId> {
    draft
        .tracks
        .iter()
        .find(|track| {
            track.kind == TrackType::Audio
                && !taken.contains(&track.id)
                && !track.attribute.contains(TrackAttribute::LOCK)
                && track
                    .segments
                    .iter()
                    .all(|other| other.target.overlaps(target).ok() == Some(false))
        })
        .map(|track| track.id.clone())
}

#[cfg(test)]
mod tests;
