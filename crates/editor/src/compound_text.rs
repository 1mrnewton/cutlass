//! The words of the titles inside a compound clip, which its Text tab
//! shows and changes without opening the clip, as the reference editor's
//! does.

use cutlass_model::{Draft, MaterialDraft, MaterialRef, Segment, SegmentId};
use cutlass_session::{Request, Session};

/// One title inside a compound clip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompoundText {
    /// The title's clip in the compound's inside draft.
    pub segment_id: SegmentId,
    pub words: String,
}

/// The compound clip `segment_id` of `draft` and the draft it plays. A
/// template clip is not one: it has a panel of its own.
fn compound<'a>(
    draft: &'a Draft,
    segment_id: &SegmentId,
) -> Option<(&'a MaterialDraft, &'a Draft)> {
    let segment: &Segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    match draft.materials.get(segment.material_id.as_str())? {
        MaterialRef::Draft(material) if !material.template => {
            Some((material, material.draft.as_deref()?))
        }
        _ => None,
    }
}

/// The titles inside the compound clip `segment_id`, earliest first and,
/// at one time, top row first. Empty for any other clip, a compound with
/// no titles, and a template clip.
#[must_use]
pub fn compound_texts(draft: &Draft, segment_id: &SegmentId) -> Vec<CompoundText> {
    let Some((_, inside)) = compound(draft, segment_id) else {
        return Vec::new();
    };
    let mut texts: Vec<(i64, usize, CompoundText)> = Vec::new();
    for (row, track) in inside.tracks.iter().enumerate() {
        for segment in &track.segments {
            if let Some(MaterialRef::Text(text)) =
                inside.materials.get(segment.material_id.as_str())
            {
                texts.push((
                    segment.target.start.0,
                    row,
                    CompoundText {
                        segment_id: segment.id.clone(),
                        words: text.words().unwrap_or_default().into_owned(),
                    },
                ));
            }
        }
    }
    texts.sort_by_key(|(start, row, _)| (*start, *row));
    texts.into_iter().map(|(_, _, text)| text).collect()
}

/// The one request that sets the words of the title `text` inside the
/// compound clip `segment_id` to `words`, as one undo step. `None` when
/// the clip is not a compound, the title is not inside it, the words are
/// unchanged, or the inside refuses them.
#[must_use]
pub fn compound_text_request(
    draft: &Draft,
    segment_id: &SegmentId,
    text: &SegmentId,
    words: &str,
) -> Option<Request> {
    let now = compound_texts(draft, segment_id);
    let current = now.iter().find(|item| &item.segment_id == text)?;
    if current.words == words {
        return None;
    }
    let (material, inside) = compound(draft, segment_id)?;
    let mut session = Session::open(inside.clone());
    session
        .apply(
            session.revision(),
            &[Request::SetTextContent {
                segment_id: text.clone(),
                content: words.to_owned(),
            }],
        )
        .ok()?;
    Some(Request::SetInside {
        material_id: material.id.clone(),
        inside: Box::new(session.draft().clone()),
    })
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialText, TimeRange, Track, TrackType};

    use super::*;

    /// A compound clip "nest" whose inside has two titles on two rows, the
    /// lower row's starting first, and a video.
    fn draft() -> Draft {
        let mut inside = Draft::empty("inside");
        for (id, words) in [("late", "Second"), ("early", "First")] {
            let mut text = MaterialText::new(id);
            text.set_words(words);
            inside.materials.texts.push(text);
        }
        let mut upper = Track::main("upper");
        upper.kind = TrackType::Text;
        upper.segments.push(Segment::new(
            "t-late",
            "late",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        let mut lower = Track::main("lower");
        lower.kind = TrackType::Text;
        lower.segments.push(Segment::new(
            "t-early",
            "early",
            TimeRange::new(0, 1_000_000),
        ));
        inside.tracks.insert(0, lower);
        inside.tracks.insert(0, upper);
        let mut draft = Draft::empty("D");
        draft.materials.drafts.push(MaterialDraft::compound(
            "nest-m".into(),
            "Compound clip",
            inside,
        ));
        let mut nest = Segment::new("nest", "nest-m", TimeRange::new(0, 2_000_000));
        nest.source_range = Some(TimeRange::new(0, 2_000_000));
        draft.tracks[0].segments.push(nest);
        draft
    }

    #[test]
    fn a_compound_lists_its_titles_earliest_first() {
        let draft = draft();
        let texts = compound_texts(&draft, &SegmentId::new("nest"));
        let listed: Vec<(&str, &str)> = texts
            .iter()
            .map(|text| (text.segment_id.as_str(), text.words.as_str()))
            .collect();
        assert_eq!(listed, [("t-early", "First"), ("t-late", "Second")]);
        assert!(compound_texts(&draft, &SegmentId::new("gone")).is_empty());
    }

    #[test]
    fn new_words_go_inside_the_compound_as_one_request() {
        let draft = draft();
        let nest = SegmentId::new("nest");
        let text = SegmentId::new("t-late");
        assert_eq!(compound_text_request(&draft, &nest, &text, "Second"), None);
        assert_eq!(
            compound_text_request(&draft, &nest, &SegmentId::new("gone"), "x"),
            None
        );
        let request = compound_text_request(&draft, &nest, &text, "Changed").unwrap();
        let mut session = Session::open(draft);
        session.apply(0, &[request]).unwrap();
        let texts = compound_texts(session.draft(), &nest);
        assert_eq!(texts[1].words, "Changed");
        assert_eq!(texts[0].words, "First");
        session.undo().unwrap();
        assert_eq!(compound_texts(session.draft(), &nest)[1].words, "Second");
    }

    #[test]
    fn a_template_clip_has_no_compound_texts() {
        let mut draft = draft();
        draft.materials.drafts[0].template = true;
        assert!(compound_texts(&draft, &SegmentId::new("nest")).is_empty());
    }
}
