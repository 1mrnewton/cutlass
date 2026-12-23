//! Whether two revisions of a draft sound the same.
//!
//! Every step of a drag is a revision, and most change only the picture: a
//! colour, a size, a place. The mix playing goes on through those as it
//! was. This may call two drafts that sound the same different, which only
//! mixes the rest of the stream from the new one; it must never call two
//! that sound different the same.

use cutlass_model::{
    Clip, Crop, Draft, MaterialVideo, Materials, Segment, Track, UniformScale, VOLUME_KEY,
};

/// `a` and `b` differ, if at all, only in what the mix does not read.
pub(crate) fn same_sound(a: &Draft, b: &Draft) -> bool {
    a.id == b.id
        && a.relationships == b.relationships
        && a.keyframe_graph_list == b.keyframe_graph_list
        && same_materials(&a.materials, &b.materials)
        && all_same(&a.tracks, &b.tracks, same_track)
}

fn all_same<T>(a: &[T], b: &[T], same: impl Fn(&T, &T) -> bool) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
}

/// The materials the mix reads: files, speeds, fades and compounds. The
/// lists of sound settings no build plays yet are compared too, so one
/// that comes to play is not missed here.
fn same_materials(a: &Materials, b: &Materials) -> bool {
    all_same(&a.videos, &b.videos, same_video)
        && a.audios == b.audios
        && a.speeds == b.speeds
        && a.audio_fades == b.audio_fades
        && a.drafts == b.drafts
        && a.audio_effects == b.audio_effects
        && a.realtime_denoises == b.realtime_denoises
        && a.audio_pannings == b.audio_pannings
        && a.audio_pitch_shifts == b.audio_pitch_shifts
        && a.audio_balances == b.audio_balances
        && a.sound_channel_mappings == b.sound_channel_mappings
}

fn same_video(a: &MaterialVideo, b: &MaterialVideo) -> bool {
    a == b || heard_video(a) == heard_video(b)
}

/// `video` with its crop and its picture work left out.
fn heard_video(video: &MaterialVideo) -> MaterialVideo {
    MaterialVideo {
        crop_ratio: String::new(),
        crop_scale: 1.0,
        crop: Crop::default(),
        stable: None,
        video_algorithm: None,
        ..video.clone()
    }
}

fn same_track(a: &Track, b: &Track) -> bool {
    a.id == b.id
        && a.kind == b.kind
        && a.attribute == b.attribute
        && all_same(&a.segments, &b.segments, same_segment)
}

fn same_segment(a: &Segment, b: &Segment) -> bool {
    a == b || heard_segment(a) == heard_segment(b)
}

/// `segment` with how its picture is placed, coloured and cut left out.
fn heard_segment(segment: &Segment) -> Segment {
    let mut heard = segment.clone();
    heard.clip = Clip::default();
    heard.uniform_scale = UniformScale::default();
    heard
        .common_keyframes
        .retain(|group| matches!(group.property_type.as_str(), VOLUME_KEY | "volume"));
    heard.render_index = 0;
    heard.track_render_index = 0;
    heard.hdr_settings = None;
    heard.blend_off = false;
    heard.move_blur = 0.0;
    heard.matte = None;
    heard.edge = None;
    heard
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        CommonKeyframeGroup, MaterialAudio, MaterialAudioFade, Micros, TimeRange, TrackAttribute,
        TrackType,
    };

    use super::*;

    /// A video clip and a sound under it.
    fn draft() -> Draft {
        let mut draft = Draft::empty("d");
        let mut video = MaterialVideo::new("v");
        video.path = "a.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.materials.audios.push(MaterialAudio {
            id: "s".into(),
            path: "a.wav".to_owned(),
            ..MaterialAudio::default()
        });
        for (row, material) in ["v", "s"].into_iter().enumerate() {
            let mut clip = Segment::new(material, material, TimeRange::new(0, 1_000_000));
            clip.source_range = Some(TimeRange::new(0, 1_000_000));
            if row > 0 {
                let mut track = Track::main("sound");
                track.kind = TrackType::Audio;
                draft.tracks.push(track);
            }
            draft.tracks[row].segments.push(clip);
        }
        draft
    }

    fn keyed(property: &str) -> CommonKeyframeGroup {
        CommonKeyframeGroup {
            property_type: property.to_owned(),
            ..CommonKeyframeGroup::default()
        }
    }

    type Edit = (&'static str, fn(&mut Draft));

    #[test]
    fn a_picture_edit_sounds_the_same() {
        let edits: [Edit; 9] = [
            ("nothing", |_| {}),
            ("opacity", |d| d.tracks[0].segments[0].clip.alpha = 0.4),
            ("place", |d| {
                d.tracks[0].segments[0].clip.transform.x = 0.3;
            }),
            ("size", |d| {
                d.tracks[0].segments[0].uniform_scale.value = 1.7;
            }),
            ("a size key", |d| {
                d.tracks[0].segments[0]
                    .common_keyframes
                    .push(keyed("KFTypeScaleX"));
            }),
            ("move blur", |d| d.tracks[0].segments[0].move_blur = 0.5),
            ("crop", |d| d.materials.videos[0].crop_scale = 1.4),
            ("canvas", |d| d.canvas_config.width += 2),
            ("name", |d| d.name = "other".to_owned()),
        ];
        for (name, edit) in edits {
            let mut edited = draft();
            edit(&mut edited);
            assert!(same_sound(&draft(), &edited), "{name}");
        }
    }

    #[test]
    fn an_edit_that_can_be_heard_does_not() {
        let edits: [Edit; 16] = [
            ("volume", |d| d.tracks[1].segments[0].volume = 0.4),
            ("a volume key", |d| {
                d.tracks[1].segments[0]
                    .common_keyframes
                    .push(keyed(VOLUME_KEY));
            }),
            ("mute", |d| {
                d.tracks[1].attribute = TrackAttribute(TrackAttribute::MUTE)
            }),
            ("a clip off", |d| d.tracks[0].segments[0].visible = false),
            ("a move", |d| {
                d.tracks[1].segments[0].target.start = Micros(500);
            }),
            ("a trim", |d| {
                d.tracks[1].segments[0].source_range = Some(TimeRange::new(9, 1_000_000));
            }),
            ("speed", |d| d.tracks[1].segments[0].speed = 2.0),
            ("reverse", |d| d.tracks[0].segments[0].reverse = true),
            ("pitch", |d| {
                d.tracks[1].segments[0].is_tone_modify = true;
            }),
            ("one side", |d| {
                d.tracks[1].segments[0].fill_channel = Some(cutlass_model::FillChannel::Left);
            }),
            ("a fade", |d| {
                d.materials.audio_fades.push(MaterialAudioFade::default());
            }),
            ("a file", |d| {
                d.materials.audios[0].path = "b.wav".to_owned();
            }),
            ("a video file", |d| {
                d.materials.videos[0].path = "b.mp4".to_owned();
            }),
            ("sound taken off", |d| {
                d.materials.videos[0].has_sound_separated = true;
            }),
            ("a clip gone", |d| d.tracks[1].segments.clear()),
            ("a row gone", |d| {
                d.tracks.pop();
            }),
        ];
        for (name, edit) in edits {
            let mut edited = draft();
            edit(&mut edited);
            assert!(!same_sound(&draft(), &edited), "{name}");
        }
    }
}
