//! Colour clips: a picture of one colour on a picture row. Flat, one
//! fills the canvas whatever its transform; put in 3D it is a card the
//! canvas's size that the camera sees.

use cutlass_model::{
    Draft, MaterialColorConfig, MaterialId, Segment, SegmentId, TimeRange, TrackId, TrackType,
};

use super::{EditError, ensure_unlocked};

/// Put a new clip of `color` (`#RRGGBB`) over `target` on picture row
/// `track_id`, a video row made when it is missing.
pub fn add_color(
    draft: &mut Draft,
    track_id: &TrackId,
    segment_id: &SegmentId,
    material_id: &MaterialId,
    target: TimeRange,
    color: &str,
) -> Result<(), EditError> {
    let packed = packed(color).ok_or(EditError::SolidColor)?;
    if material_id.is_empty() || draft.materials.get(material_id.as_str()).is_some() {
        return Err(EditError::duplicate_material(material_id.as_str()));
    }
    if let Some(track) = draft.tracks.iter().find(|track| &track.id == track_id) {
        if !matches!(track.kind, TrackType::Video) {
            return Err(super::track::wrong_row(&track.kind, &TrackType::Video));
        }
        ensure_unlocked(track.attribute)?;
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Video)?;
    }
    let segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    super::place::place(draft, track_id, segment)?;
    draft.materials.material_colors.push(MaterialColorConfig {
        id: material_id.clone(),
        kind: "color".to_owned(),
        is_color_clip: true,
        solid_color: packed,
        ..MaterialColorConfig::default()
    });
    Ok(())
}

/// `#RRGGBB` as the opaque `0xFFRRGGBB` a colour clip stores.
fn packed(color: &str) -> Option<String> {
    let body = color.trim().strip_prefix('#')?;
    (body.len() == 6 && body.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then(|| format!("0xFF{}", body.to_ascii_uppercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn add(
        draft: &mut Draft,
        track: &str,
        segment: &str,
        material: &str,
        color: &str,
    ) -> Result<(), EditError> {
        add_color(
            draft,
            &TrackId::new(track),
            &SegmentId::new(segment),
            &MaterialId::new(material),
            TimeRange::new(0, 2_000_000),
            color,
        )
    }

    #[test]
    fn a_colour_clip_is_placed_on_a_picture_row_and_stored_opaque() {
        let mut draft = Draft::empty("d");
        let main = draft.tracks[0].id.as_str().to_owned();
        add(&mut draft, &main, "c", "c-m", "#2a5fb0").unwrap();
        let color = &draft.materials.material_colors[0];
        assert!(color.is_color_clip && !color.is_gradient);
        assert_eq!(color.solid_color, "0xFF2A5FB0");
        assert_eq!(draft.tracks[0].segments[0].material_id.as_str(), "c-m");
        // A missing row is made as a picture row.
        add(&mut draft, "back", "d", "d-m", "#000000").unwrap();
        let back = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "back")
            .unwrap();
        assert_eq!(back.kind, TrackType::Video);
    }

    #[test]
    fn a_bad_colour_clip_changes_nothing() {
        let mut draft = Draft::empty("d");
        let main = draft.tracks[0].id.as_str().to_owned();
        for color in ["2a5fb0", "#2a5fb", "#2a5fb0ff", "#zz5fb0", ""] {
            assert_eq!(
                add(&mut draft, &main, "c", "c-m", color),
                Err(EditError::SolidColor),
                "{color}"
            );
        }
        super::super::track::insert_track(&mut draft, &TrackId::new("words"), &TrackType::Text)
            .unwrap();
        assert_eq!(
            add(&mut draft, "words", "c", "c-m", "#ffffff"),
            Err(EditError::RowKind {
                row: "text",
                wants: "video"
            })
        );
        add(&mut draft, &main, "c", "c-m", "#ffffff").unwrap();
        assert_eq!(
            add(&mut draft, &main, "e", "c-m", "#ffffff"),
            Err(EditError::duplicate_material("c-m"))
        );
        assert_eq!(draft.materials.material_colors.len(), 1);
    }
}
