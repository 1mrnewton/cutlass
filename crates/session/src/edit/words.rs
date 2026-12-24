use std::collections::{BTreeMap, HashSet};

use cutlass_model::{
    Draft, Kept, MaterialId, MaterialRef, MaterialText, Segment, SegmentId, TimeRange, TrackFlag,
    TrackId, TrackType, WordColumns,
};

use super::EditError;
use crate::request::{HeardBy, SubtitleCue, TranslatedLine};

/// Join word text with single spaces. Empty pieces are skipped.
fn caption_text(words: &[String]) -> String {
    let mut text = String::new();
    let mut broken = false;
    for word in words {
        if word.is_empty() {
            continue;
        }
        // A line or page break marker breaks the line instead of a space.
        if word.trim_matches('\n').is_empty() {
            broken = !text.is_empty();
            continue;
        }
        if broken {
            text.push('\n');
        } else if !text.is_empty() {
            text.push(' ');
        }
        broken = false;
        text.push_str(word);
    }
    text
}

pub fn set_words(
    draft: &mut Draft,
    material_id: &MaterialId,
    words: WordColumns,
) -> Result<(), EditError> {
    check_words(&words)?;
    let text = draft
        .materials
        .texts
        .iter_mut()
        .find(|text| &text.id == material_id)
        .ok_or(EditError::MissingMaterial)?;
    say(text, words);
    Ok(())
}

/// Refuse word columns of different lengths, and a word that ends before
/// it starts.
fn check_words(words: &WordColumns) -> Result<(), EditError> {
    if words.start_time.len() != words.end_time.len() || words.start_time.len() != words.text.len()
    {
        return Err(EditError::WordShape);
    }
    for (start, end) in words.start_time.iter().zip(&words.end_time) {
        if *start < 0 || *end < *start {
            return Err(EditError::WordShape);
        }
    }
    Ok(())
}

/// Make `text` say `words`, which [`check_words`] passed.
fn say(text: &mut MaterialText, words: WordColumns) {
    let content = caption_text(&words.text);
    // A marked word stays marked where its start now falls.
    let marked_at: Vec<i64> = text
        .caption_keywords
        .iter()
        .filter_map(|word| text.words.start_time.get(*word).copied())
        .collect();
    let mut keywords: Vec<usize> = marked_at
        .iter()
        .filter_map(|at| {
            (0..words.text.len()).find(|index| {
                words.start_time[*index] <= *at
                    && *at < words.end_time[*index].max(words.start_time[*index] + 1)
                    && words.text[*index] != "\n"
            })
        })
        .collect();
    keywords.sort_unstable();
    keywords.dedup();
    text.caption_keywords = keywords;
    text.words = words.clone();
    text.current_words = words;
    text.content.clone_from(&content);
    text.base_content = content;
}

/// Material kind of a caption: a text clip that came from speech.
pub const CAPTION_KIND: &str = "subtitle";

/// Where a new caption sits: low on the canvas, in fractions of half its
/// height (up is positive), with room below for a second line. Captions
/// copied from another keep that one's place.
pub const CAPTION_Y: f64 = -0.75;

/// True when every clip on the lane is a caption, or the lane is empty.
fn holds_only_captions(draft: &Draft, track_index: usize) -> bool {
    draft.tracks[track_index].segments.iter().all(|segment| {
        matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Text(text)) if text.kind == CAPTION_KIND
        )
    })
}

/// Where a new caption goes and what it is set in: the fields of
/// `Request::AddCaption` other than its words.
#[derive(Clone, Copy)]
pub struct NewCaption<'a> {
    pub source_id: &'a SegmentId,
    pub track_id: &'a TrackId,
    pub segment_id: &'a SegmentId,
    pub material_id: &'a MaterialId,
    pub span: Option<&'a TimeRange>,
    pub face: &'a str,
    pub heard: Option<&'a HeardBy>,
}

/// Records on `text` the model and language that heard its words; what
/// `heard` leaves out clears what `text` had, as its words are new.
fn record_heard(text: &mut MaterialText, heard: Option<&HeardBy>) {
    let heard = heard.cloned().unwrap_or_default();
    text.speech_model = heard.model;
    text.language = if heard.language.is_empty() {
        Kept::Absent
    } else {
        Kept::Set(heard.language)
    };
}

/// Place one caption on `track_id` for the source clip and store `words`.
///
/// A missing track is added as a text lane flagged as subtitles. An unflagged
/// text lane that holds only captions takes that flag too. The material kind
/// is `subtitle`, so the clip stays a caption after its words are cleared.
/// The caption keeps the source clip's timeline range. A link is recorded
/// when the source can own one.
pub fn add_caption(
    draft: &mut Draft,
    caption: &NewCaption<'_>,
    words: WordColumns,
) -> Result<(), EditError> {
    let NewCaption {
        source_id,
        track_id,
        segment_id,
        material_id,
        span,
        face,
        heard,
    } = *caption;
    if words.text.is_empty() {
        return Err(EditError::WordShape);
    }
    let face = super::text::caption_face(face)?;
    let (source_track, source_index) = super::locate(draft, source_id)?;
    super::ensure_unlocked(draft.tracks[source_track].attribute)?;
    let whole = &draft.tracks[source_track].segments[source_index].target;
    let target = match span {
        None => whole.clone(),
        // A line of the transcript sits inside the clip it was heard from.
        Some(span)
            if span.duration.0 > 0
                && span.start.0 >= whole.start.0
                && span.end() <= whole.end() =>
        {
            TimeRange::new(span.start.0, span.duration.0)
        }
        Some(_) => return Err(EditError::SourceBounds),
    };
    if draft.tracks.iter().any(|track| {
        track
            .segments
            .iter()
            .any(|segment| &segment.id == segment_id)
    }) {
        return Err(EditError::duplicate_segment(segment_id.as_str()));
    }
    super::ensure_new_material(draft, material_id)?;
    if let Some(index) = draft.tracks.iter().position(|track| &track.id == track_id) {
        let track = &draft.tracks[index];
        if !matches!(track.kind, TrackType::Text | TrackType::TextToVideoText) {
            return Err(EditError::TrackKind);
        }
        super::ensure_unlocked(track.attribute)?;
        if track.flag == TrackFlag::None && holds_only_captions(draft, index) {
            draft.tracks[index].flag = TrackFlag::TextSubtitle;
        }
    } else {
        super::track::insert_track(draft, track_id, &TrackType::Text)?;
        if let Some(track) = draft.tracks.iter_mut().find(|track| &track.id == track_id) {
            track.flag = TrackFlag::TextSubtitle;
        }
    }
    let mut text = MaterialText::new(material_id.clone());
    text.kind = CAPTION_KIND.to_owned();
    text.font_size = super::text::NEW_TEXT_SIZE;
    text.font_path = face;
    record_heard(&mut text, heard);
    draft.materials.texts.push(text);
    let mut segment = Segment::new(segment_id.clone(), material_id.clone(), target);
    segment.render_index = TrackType::Text.render_floor().unwrap_or(0);
    segment.clip.transform.y = CAPTION_Y;
    super::place::place(draft, track_id, segment)?;
    set_words(draft, material_id, words)?;
    match super::linkage::link(draft, source_id, segment_id) {
        Ok(()) | Err(EditError::AlreadyLinked) => Ok(()),
        Err(error) => Err(error),
    }
}

/// Place `cues` as captions on a new subtitle lane `track_id`.
///
/// Each cue becomes a `subtitle` text clip at its target with its words.
/// An existing lane, no cues, a cue with no words, and cues that overlap are
/// refused; the session drops the partly changed draft.
pub fn add_subtitles(
    draft: &mut Draft,
    track_id: &TrackId,
    cues: &[SubtitleCue],
    face: &str,
) -> Result<(), EditError> {
    if cues.is_empty() || cues.iter().any(|cue| cue.words.text.is_empty()) {
        return Err(EditError::WordShape);
    }
    let face = super::text::caption_face(face)?;
    if draft.tracks.iter().any(|track| &track.id == track_id) {
        return Err(EditError::TrackKind);
    }
    super::track::insert_track(draft, track_id, &TrackType::Text)?;
    if let Some(track) = draft.tracks.iter_mut().find(|track| &track.id == track_id) {
        track.flag = TrackFlag::TextSubtitle;
    }
    // A file may bring thousands, so each cue is held against sets and its
    // two neighbours in time, not against every clip and caption so far.
    let mut materials: HashSet<String> = draft
        .materials
        .by_id()
        .into_keys()
        .map(str::to_owned)
        .collect();
    let mut segments: HashSet<SegmentId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|segment| segment.id.clone())
        .collect();
    let mut placed: BTreeMap<i64, Segment> = BTreeMap::new();
    for cue in cues {
        if !cue.material_id.as_str().is_empty()
            && !materials.insert(cue.material_id.as_str().to_owned())
        {
            return Err(EditError::duplicate_material(cue.material_id.as_str()));
        }
        if cue.target.duration.0 <= 0 {
            return Err(EditError::Range(
                cutlass_model::RangeError::NonPositiveDuration,
            ));
        }
        if !segments.insert(cue.segment_id.clone()) {
            return Err(EditError::duplicate_segment(cue.segment_id.as_str()));
        }
        let start = cue.target.start.0;
        if start < 0 {
            return Err(EditError::BeforeZero);
        }
        // Nothing placed overlaps, so only the clip that starts at or
        // before this one and the next one after it can meet it.
        let before = placed.range(..=start).next_back();
        let after = placed.range(start..).next();
        for (_, existing) in before.into_iter().chain(after) {
            if cue
                .target
                .overlaps(&existing.target)
                .map_err(EditError::Range)?
            {
                return Err(super::overlap(&cue.target, existing));
            }
        }
        check_words(&cue.words)?;
        let mut text = MaterialText::new(cue.material_id.clone());
        text.kind = CAPTION_KIND.to_owned();
        text.font_size = super::text::NEW_TEXT_SIZE;
        text.font_path.clone_from(&face);
        say(&mut text, cue.words.clone());
        draft.materials.texts.push(text);
        let mut segment = Segment::new(
            cue.segment_id.clone(),
            cue.material_id.clone(),
            cue.target.clone(),
        );
        segment.render_index = TrackType::Text.render_floor().unwrap_or(0);
        segment.clip.transform.y = CAPTION_Y;
        placed.insert(start, segment);
    }
    if let Some(track) = draft.tracks.iter_mut().find(|track| &track.id == track_id) {
        track.segments = placed.into_values().collect();
    }
    Ok(())
}

/// Place `cue` on the lane of caption `like`, with `like`'s text look and
/// canvas place. See [`crate::Request::InsertCaption`].
pub fn insert_caption(
    draft: &mut Draft,
    like: &SegmentId,
    cue: &SubtitleCue,
) -> Result<(), EditError> {
    if cue.words.text.is_empty() {
        return Err(EditError::WordShape);
    }
    let (track_index, segment_index) = super::locate(draft, like)?;
    let track = &draft.tracks[track_index];
    if !matches!(track.kind, TrackType::Text | TrackType::TextToVideoText) {
        return Err(EditError::TrackKind);
    }
    super::ensure_unlocked(track.attribute)?;
    let track_id = track.id.clone();
    let model = &track.segments[segment_index];
    let Some(MaterialRef::Text(look)) = draft.materials.get(model.material_id.as_str()) else {
        return Err(EditError::TrackKind);
    };
    super::ensure_new_material(draft, &cue.material_id)?;
    let mut text = look.clone();
    text.id = cue.material_id.clone();
    text.caption_keywords.clear();
    let mut segment = Segment::new(
        cue.segment_id.clone(),
        cue.material_id.clone(),
        cue.target.clone(),
    );
    segment.clip = model.clip.clone();
    segment.uniform_scale = model.uniform_scale.clone();
    segment.render_index = model.render_index;
    draft.materials.texts.push(text);
    super::place::place(draft, &track_id, segment)?;
    set_words(draft, &cue.material_id, cue.words.clone())
}

/// The most characters one translated caption line may hold.
pub const MAX_TRANSLATED_LINE: usize = 2_000;

/// Words saying `text`, spread over `length_ms` by their letters. A line
/// break in `text` becomes a `"\n"` word at the time it falls, so the
/// caption breaks its line there.
#[must_use]
pub fn words_over(text: &str, length_ms: i64) -> WordColumns {
    let lines: Vec<Vec<&str>> = text
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .filter(|line| !line.is_empty())
        .collect();
    let letters: i64 = lines
        .iter()
        .flatten()
        .map(|word| i64::try_from(word.chars().count()).unwrap_or(i64::MAX))
        .fold(0, i64::saturating_add)
        .max(1);
    let at = |done: i64| {
        let scaled = i128::from(length_ms.max(0)) * i128::from(done) / i128::from(letters);
        i64::try_from(scaled).unwrap_or(length_ms)
    };
    let mut words = WordColumns::default();
    let mut done = 0_i64;
    for (index, line) in lines.iter().enumerate() {
        if index > 0 {
            words.start_time.push(at(done));
            words.end_time.push(at(done));
            words.text.push("\n".to_owned());
        }
        for word in line {
            words.start_time.push(at(done));
            done = done.saturating_add(i64::try_from(word.chars().count()).unwrap_or(i64::MAX));
            words.end_time.push(at(done));
            words.text.push((*word).to_owned());
        }
    }
    words
}

/// The clip `segment_id` is linked to and follows, if any.
fn owner_of(draft: &Draft, segment_id: &SegmentId) -> Option<SegmentId> {
    draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .find(|pair| &pair.dependent == segment_id)
        .map(|pair| pair.owner.clone())
}

/// Place `lines` on a new subtitle lane `track_id` named `name`, each
/// looking like, timed like and linked like the caption it translates. See
/// [`crate::Request::TranslateCaptions`].
pub fn translate_captions(
    draft: &mut Draft,
    track_id: &TrackId,
    name: &str,
    language: &str,
    lines: &[TranslatedLine],
) -> Result<(), EditError> {
    if lines.is_empty()
        || lines.iter().any(|line| {
            line.text.trim().is_empty() || line.text.chars().count() > MAX_TRANSLATED_LINE
        })
    {
        return Err(EditError::WordShape);
    }
    if draft.tracks.iter().any(|track| &track.id == track_id) {
        return Err(EditError::TrackKind);
    }
    // Every caption is read before the lane opens, so a missing one
    // leaves nothing half made.
    let mut planned = Vec::with_capacity(lines.len());
    for line in lines {
        let (track_index, segment_index) = super::locate(draft, &line.like)?;
        let track = &draft.tracks[track_index];
        let model = &track.segments[segment_index];
        let Some(MaterialRef::Text(look)) = draft.materials.get(model.material_id.as_str()) else {
            return Err(EditError::TrackKind);
        };
        let caption = matches!(
            track.flag,
            TrackFlag::TextSubtitle
                | TrackFlag::TextLyric
                | TrackFlag::VideoSubtitle
                | TrackFlag::AudioSubtitle
                | TrackFlag::AiScriptSubtitle
        ) || matches!(look.kind.as_str(), CAPTION_KIND | "lyrics");
        if !caption {
            return Err(EditError::TrackKind);
        }
        super::ensure_new_material(draft, &line.material_id)?;
        let mut text = look.clone();
        text.id = line.material_id.clone();
        text.caption_keywords.clear();
        record_heard(&mut text, None);
        let mut segment = Segment::new(
            line.segment_id.clone(),
            line.material_id.clone(),
            model.target.clone(),
        );
        segment.clip = model.clip.clone();
        segment.uniform_scale = model.uniform_scale.clone();
        segment.render_index = model.render_index;
        let length_ms = model.target.duration.0 / 1_000;
        planned.push((text, segment, owner_of(draft, &line.like), length_ms));
    }
    // The new lane sits right after the captions it translates, where a
    // text lane may go there; elsewhere where a new text lane opens.
    let beside = lines
        .first()
        .and_then(|line| super::locate(draft, &line.like).ok())
        .map(|(track_index, _)| track_index + 1)
        .filter(|index| super::track::lane_fits(&draft.tracks, &TrackType::Text, *index));
    match beside {
        Some(index) => super::track::insert_track_at(draft, track_id, &TrackType::Text, index)?,
        None => super::track::insert_track(draft, track_id, &TrackType::Text)?,
    }
    let language = if language.trim().is_empty() {
        name
    } else {
        language
    };
    if let Some(track) = draft.tracks.iter_mut().find(|track| &track.id == track_id) {
        track.flag = TrackFlag::TextSubtitle;
        language.trim().clone_into(&mut track.translated_to);
    }
    super::track::rename_track(draft, track_id, name)?;
    for ((text, segment, owner, length_ms), line) in planned.into_iter().zip(lines) {
        let material_id = text.id.clone();
        let segment_id = segment.id.clone();
        // Two lines with one material id: the second finds the first.
        super::ensure_new_material(draft, &material_id)?;
        draft.materials.texts.push(text);
        super::place::place(draft, track_id, segment)?;
        set_words(draft, &material_id, words_over(&line.text, length_ms))?;
        if let Some(owner) = owner {
            super::linkage::link(draft, &owner, &segment_id)?;
        }
    }
    Ok(())
}

/// Replace the captions linked to `source_id` on `like`'s lane with
/// `lines`, each looking like `like` and linked to `source_id`.
pub fn recaption_clip(
    draft: &mut Draft,
    source_id: &SegmentId,
    like: &SegmentId,
    lines: &[SubtitleCue],
    face: &str,
    heard: Option<&HeardBy>,
) -> Result<(), EditError> {
    if lines.is_empty() || lines.iter().any(|line| line.words.text.is_empty()) {
        return Err(EditError::WordShape);
    }
    let face = super::text::caption_face(face)?;
    let (track_index, segment_index) = super::locate(draft, like)?;
    let track = &draft.tracks[track_index];
    if !matches!(track.kind, TrackType::Text | TrackType::TextToVideoText) {
        return Err(EditError::TrackKind);
    }
    super::ensure_unlocked(track.attribute)?;
    let track_id = track.id.clone();
    let model = track.segments[segment_index].clone();
    let Some(MaterialRef::Text(look)) = draft.materials.get(model.material_id.as_str()) else {
        return Err(EditError::TrackKind);
    };
    let look = look.clone();
    let linked: Vec<SegmentId> = draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .filter(|pair| &pair.owner == source_id)
        .map(|pair| pair.dependent.clone())
        .filter(|id| track.segments.iter().any(|segment| &segment.id == id))
        .collect();
    if !linked.contains(like) {
        return Err(EditError::MissingSegment);
    }
    for id in &linked {
        super::linkage::remove(draft, id)?;
    }
    for line in lines {
        super::ensure_new_material(draft, &line.material_id)?;
        let mut text = look.clone();
        text.id = line.material_id.clone();
        text.caption_keywords.clear();
        if text.font_path.is_empty() {
            text.font_path.clone_from(&face);
        }
        record_heard(&mut text, heard);
        let mut segment = Segment::new(
            line.segment_id.clone(),
            line.material_id.clone(),
            line.target.clone(),
        );
        segment.clip = model.clip.clone();
        segment.uniform_scale = model.uniform_scale.clone();
        segment.render_index = model.render_index;
        draft.materials.texts.push(text);
        super::place::place(draft, &track_id, segment)?;
        set_words(draft, &line.material_id, line.words.clone())?;
        super::linkage::link(draft, source_id, &line.segment_id)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::MaterialText;

    use super::*;
    use crate::Request;

    fn draft_with_text() -> (Draft, MaterialId) {
        let mut draft = Draft::empty("D");
        let id = MaterialId::new("caption");
        draft.materials.texts.push(MaterialText::new(id.clone()));
        (draft, id)
    }

    fn columns(start: i64, end: i64, text: &str) -> WordColumns {
        WordColumns {
            start_time: vec![start],
            end_time: vec![end],
            text: vec![text.to_owned()],
            rest: Default::default(),
        }
    }

    #[test]
    fn a_marked_word_stays_marked_when_words_are_joined_or_split() {
        let (mut draft, id) = draft_with_text();
        let three = WordColumns {
            start_time: vec![0, 100, 200],
            end_time: vec![100, 200, 300],
            text: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
            rest: Default::default(),
        };
        set_words(&mut draft, &id, three).unwrap();
        draft.materials.texts[0].caption_keywords = vec![2];
        // Joining the first two moves the third word to index 1.
        let joined = WordColumns {
            start_time: vec![0, 200],
            end_time: vec![200, 300],
            text: vec!["a b".to_owned(), "c".to_owned()],
            rest: Default::default(),
        };
        set_words(&mut draft, &id, joined).unwrap();
        assert_eq!(draft.materials.texts[0].caption_keywords, [1]);
        // A word whose time is gone loses its mark.
        set_words(&mut draft, &id, columns(0, 100, "a")).unwrap();
        assert!(draft.materials.texts[0].caption_keywords.is_empty());
    }

    #[test]
    fn recognized_words_fill_both_clocks_and_the_string() {
        let (mut draft, id) = draft_with_text();
        set_words(&mut draft, &id, columns(0, 400, "hello")).unwrap();
        let text = &draft.materials.texts[0];
        assert_eq!(text.words.text, ["hello"]);
        assert_eq!(text.current_words.start_time, [0]);
        assert_eq!(text.current_words.end_time, [400]);
        assert_eq!(text.content, "hello");
        assert_eq!(text.base_content, "hello");
    }

    #[test]
    fn a_missing_text_material_is_refused() {
        let mut draft = Draft::empty("D");
        let error =
            set_words(&mut draft, &MaterialId::new("gone"), columns(0, 1, "x")).unwrap_err();
        assert_eq!(error, EditError::MissingMaterial);
        assert!(draft.materials.texts.is_empty());
    }

    #[test]
    fn a_word_that_ends_before_it_starts_is_refused() {
        let (mut draft, id) = draft_with_text();
        let error = set_words(&mut draft, &id, columns(20, 10, "x")).unwrap_err();
        assert_eq!(error, EditError::WordShape);
        assert!(draft.materials.texts[0].content.is_empty());
    }

    #[test]
    fn columns_of_different_lengths_are_refused() {
        let (mut draft, id) = draft_with_text();
        let words = WordColumns {
            start_time: vec![0, 10],
            end_time: vec![10],
            text: vec!["a".to_owned()],
            rest: Default::default(),
        };
        let error = set_words(&mut draft, &id, words).unwrap_err();
        assert_eq!(error, EditError::WordShape);
        assert!(draft.materials.texts[0].words.text.is_empty());
    }

    #[test]
    fn a_caption_lines_up_with_the_clip_and_keeps_its_words() {
        use cutlass_model::{Segment, TrackAttribute, TrackId};

        use crate::request::Request;
        use crate::session::Session;

        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(1_000_000, 2_000_000),
        ));
        let mut session = Session::open(draft);
        let words = WordColumns {
            start_time: vec![0, 400],
            end_time: vec![400, 900],
            text: vec!["hello".to_owned(), "there".to_owned()],
            rest: Default::default(),
        };
        session
            .apply(
                0,
                &[Request::AddCaption {
                    source_id: "picture".into(),
                    track_id: "captions".into(),
                    segment_id: "line".into(),
                    material_id: "caption".into(),
                    words: words.clone(),
                    span: None,
                    face: "sample.ttf".to_owned(),
                    heard: Some(Box::new(HeardBy {
                        model: "whisper-large-v3-turbo".to_owned(),
                        language: "fr".to_owned(),
                    })),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let track = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "captions")
            .expect("track");
        assert_eq!(track.kind, TrackType::Text);
        assert_eq!(track.flag, TrackFlag::TextSubtitle);
        let source = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "main")
            .expect("main")
            .segments[0]
            .target
            .clone();
        assert_eq!(source, TimeRange::new(0, 2_000_000));
        assert_eq!(track.segments[0].target, source);
        assert_eq!(track.segments[0].render_index, 14_000);
        assert_eq!(track.segments[0].clip.transform.y, CAPTION_Y);
        let text = &draft.materials.texts[0];
        assert_eq!(text.kind, CAPTION_KIND);
        assert_eq!(text.content, "hello there");
        assert_eq!(text.words, words);
        assert_eq!(text.current_words, words);
        assert_eq!(text.speech_model, "whisper-large-v3-turbo");
        assert_eq!(text.language.get().map(String::as_str), Some("fr"));
        let pair = &draft
            .relationships
            .iter()
            .find(|item| item.kind == "linkage")
            .expect("link")
            .id_to_id[0];
        assert_eq!(pair.owner.as_str(), "picture");
        assert_eq!(pair.dependent.as_str(), "line");

        session.undo().unwrap();
        assert!(session.draft().materials.texts.is_empty());
        assert!(
            session
                .draft()
                .tracks
                .iter()
                .all(|track| track.id.as_str() != "captions")
        );
        session.redo().unwrap();

        session
            .apply(
                3,
                &[Request::SetTrackAttribute {
                    track_id: TrackId::new("main"),
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        let error = session
            .apply(
                4,
                &[Request::AddCaption {
                    source_id: "picture".into(),
                    track_id: "captions".into(),
                    segment_id: "other".into(),
                    material_id: "other".into(),
                    words,
                    span: None,
                    face: "sample.ttf".to_owned(),
                    heard: None,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::LockedTrack);
        assert_eq!(session.draft().materials.texts.len(), 1);
        assert_eq!(
            session
                .draft()
                .tracks
                .iter()
                .find(|track| track.id.as_str() == "captions")
                .expect("track")
                .segments
                .len(),
            1
        );

        let before = session.draft().clone();
        let error = session
            .apply(
                4,
                &[Request::AddCaption {
                    source_id: "picture".into(),
                    track_id: "captions".into(),
                    segment_id: "empty".into(),
                    material_id: "empty".into(),
                    words: WordColumns::default(),
                    span: None,
                    face: "sample.ttf".to_owned(),
                    heard: None,
                }],
            )
            .unwrap_err();
        assert_eq!(error, EditError::WordShape);
        assert_eq!(session.draft(), &before);
    }

    fn caption_on(draft: &mut Draft, track: &str, id: &str) -> Result<(), EditError> {
        add_caption(
            draft,
            &NewCaption {
                source_id: &SegmentId::new("picture"),
                track_id: &TrackId::new(track),
                segment_id: &SegmentId::new(id),
                material_id: &MaterialId::new(id),
                span: None,
                face: "sample.ttf",
                heard: None,
            },
            columns(0, 400, "hi"),
        )
    }

    fn draft_with_picture() -> Draft {
        let mut draft = Draft::empty("D");
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 2_000_000),
        ));
        draft
    }

    #[test]
    fn a_caption_stays_a_caption_when_its_words_are_cleared() {
        let mut draft = draft_with_picture();
        caption_on(&mut draft, "captions", "line").unwrap();
        set_words(&mut draft, &MaterialId::new("line"), WordColumns::default()).unwrap();
        let text = &draft.materials.texts[0];
        assert!(text.words.text.is_empty());
        assert_eq!(text.kind, CAPTION_KIND);
        // A size of 0 draws nothing: a caption starts at a new title's size.
        assert_eq!(text.font_size, super::super::text::NEW_TEXT_SIZE);
        let track = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "captions")
            .expect("track");
        assert_eq!(track.flag, TrackFlag::TextSubtitle);
    }

    #[test]
    fn a_text_lane_takes_the_subtitle_flag_only_when_it_holds_only_captions() {
        let mut draft = draft_with_picture();
        text_lane(&mut draft, "empty");
        caption_on(&mut draft, "empty", "first").unwrap();
        assert_eq!(flag(&draft, "empty"), TrackFlag::TextSubtitle);

        text_lane(&mut draft, "titles");
        let mut title = MaterialText::new("title");
        title.kind = "text".to_owned();
        draft.materials.texts.push(title);
        let lane = draft
            .tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "titles")
            .expect("lane");
        lane.segments.push(Segment::new(
            "title",
            "title",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        caption_on(&mut draft, "titles", "second").unwrap();
        assert_eq!(flag(&draft, "titles"), TrackFlag::None);

        text_lane(&mut draft, "lyrics");
        draft
            .tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "lyrics")
            .expect("lane")
            .flag = TrackFlag::TextLyric;
        caption_on(&mut draft, "lyrics", "third").unwrap();
        assert_eq!(flag(&draft, "lyrics"), TrackFlag::TextLyric);
    }

    fn text_lane(draft: &mut Draft, id: &str) {
        super::super::track::insert_track(draft, &TrackId::new(id), &TrackType::Text).unwrap();
    }

    fn flag(draft: &Draft, id: &str) -> TrackFlag {
        draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == id)
            .expect("lane")
            .flag
    }

    fn cue(id: &str, start: i64, duration: i64, text: &str) -> SubtitleCue {
        SubtitleCue {
            segment_id: SegmentId::new(id),
            material_id: MaterialId::new(id),
            target: TimeRange::new(start, duration),
            words: columns(0, duration / 1_000, text),
        }
    }

    #[test]
    fn subtitle_cues_land_as_captions_on_a_new_subtitle_lane_in_one_step() {
        use crate::request::Request;
        use crate::session::Session;

        let mut session = Session::open(Draft::empty("D"));
        let before = session.draft().clone();
        let cues = vec![
            cue("one", 0, 1_000_000, "hello"),
            cue("two", 1_500_000, 500_000, "there"),
        ];
        session
            .apply(
                0,
                &[Request::AddSubtitles {
                    track_id: TrackId::new("subs"),
                    cues: cues.clone(),
                    face: "sample.ttf".to_owned(),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let lane = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "subs")
            .expect("lane");
        assert_eq!(lane.kind, TrackType::Text);
        assert_eq!(lane.flag, TrackFlag::TextSubtitle);
        assert_eq!(lane.segments.len(), 2);
        assert_eq!(lane.segments[1].target, cues[1].target);
        assert_eq!(lane.segments[1].render_index, 14_000);
        // Captions sit low, clear of titles in the middle.
        assert!(
            lane.segments
                .iter()
                .all(|segment| segment.clip.transform.y == CAPTION_Y)
        );
        let two = draft
            .materials
            .texts
            .iter()
            .find(|text| text.id.as_str() == "two")
            .expect("two");
        assert_eq!(two.kind, CAPTION_KIND);
        assert_eq!(two.font_size, super::super::text::NEW_TEXT_SIZE);
        assert_eq!(two.content, "there");
        assert_eq!(two.words, cues[1].words);
        assert_eq!(two.current_words, cues[1].words);

        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_file_of_thousands_of_cues_is_added_in_one_pass() {
        let count = 20_000_i64;
        // Out of order: every second cue, then the ones between.
        let cues: Vec<SubtitleCue> = (0..count)
            .step_by(2)
            .chain((1..count).step_by(2))
            .map(|index| {
                let start = index * 1_000_000;
                cue(&format!("cue-{index}"), start, 1_000_000, "some words")
            })
            .collect();
        let mut draft = Draft::empty("D");
        let started = std::time::Instant::now();
        add_subtitles(&mut draft, &TrackId::new("subs"), &cues, "sample.ttf").unwrap();
        assert!(started.elapsed() < std::time::Duration::from_secs(15));
        let lane = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "subs")
            .unwrap();
        assert_eq!(lane.segments.len(), cues.len());
        assert!(
            lane.segments
                .windows(2)
                .all(|pair| pair[0].target.end() == pair[1].target.start)
        );
    }

    #[test]
    fn overlapping_empty_or_clashing_subtitles_leave_the_draft() {
        use crate::request::Request;
        use crate::session::Session;

        let mut session = Session::open(Draft::empty("D"));
        let before = session.draft().clone();
        let refused = |session: &mut Session, track: &str, cues: Vec<SubtitleCue>| {
            session
                .apply(
                    0,
                    &[Request::AddSubtitles {
                        track_id: TrackId::new(track),
                        cues,
                        face: "sample.ttf".to_owned(),
                    }],
                )
                .unwrap_err()
        };
        let overlap = vec![
            cue("one", 0, 1_000_000, "a"),
            cue("two", 500_000, 1_000_000, "b"),
        ];
        assert_eq!(
            refused(&mut session, "subs", overlap),
            EditError::Overlap {
                clip: "one".into(),
                by: cutlass_model::Micros(500_000),
            }
        );
        assert_eq!(
            refused(&mut session, "subs", Vec::new()),
            EditError::WordShape
        );
        let mut silent = cue("one", 0, 1_000_000, "a");
        silent.words = WordColumns::default();
        assert_eq!(
            refused(&mut session, "subs", vec![silent]),
            EditError::WordShape
        );
        let twice = vec![
            cue("one", 0, 100_000, "a"),
            cue("one", 200_000, 100_000, "b"),
        ];
        assert_eq!(
            refused(&mut session, "subs", twice),
            EditError::duplicate_material("one")
        );
        let main = session.draft().tracks[0].id.as_str().to_owned();
        assert_eq!(
            refused(&mut session, &main, vec![cue("one", 0, 100_000, "a")]),
            EditError::TrackKind
        );
        assert_eq!(session.draft(), &before);
    }

    /// Every cue placed by a look through the whole project, as one new
    /// caption is.
    fn placed_one_by_one(draft: &mut Draft, cues: &[SubtitleCue]) -> Result<(), EditError> {
        let lane = TrackId::new("subs");
        super::super::track::insert_track(draft, &lane, &TrackType::Text)?;
        for track in draft.tracks.iter_mut().filter(|track| track.id == lane) {
            track.flag = TrackFlag::TextSubtitle;
        }
        for cue in cues {
            if draft.materials.get(cue.material_id.as_str()).is_some() {
                return Err(EditError::duplicate_material(cue.material_id.as_str()));
            }
            let mut text = MaterialText::new(cue.material_id.clone());
            text.kind = CAPTION_KIND.to_owned();
            text.font_size = super::super::text::NEW_TEXT_SIZE;
            text.font_path = "sample.ttf".to_owned();
            draft.materials.texts.push(text);
            let mut segment = Segment::new(
                cue.segment_id.clone(),
                cue.material_id.clone(),
                cue.target.clone(),
            );
            segment.render_index = TrackType::Text.render_floor().unwrap_or(0);
            segment.clip.transform.y = CAPTION_Y;
            super::super::place::place(draft, &lane, segment)?;
            set_words(draft, &cue.material_id, cue.words.clone())?;
        }
        Ok(())
    }

    #[test]
    fn subtitles_land_and_are_refused_as_if_placed_one_by_one() {
        let mut held = Draft::empty("D");
        held.materials.texts.push(MaterialText::new("held"));
        held.tracks[0]
            .segments
            .push(Segment::new("clip", "held", TimeRange::new(0, 1_000_000)));
        let good: Vec<SubtitleCue> = [3, 1, 4, 0, 2]
            .into_iter()
            .map(|at| cue(&format!("c{at}"), at * 1_000_000, 1_000_000, "a word"))
            .collect();
        let mut files = vec![good.clone()];
        let mut bad = |change: &dyn Fn(&mut SubtitleCue)| {
            for index in 0..good.len() {
                let mut cues = good.clone();
                change(&mut cues[index]);
                files.push(cues);
            }
        };
        bad(&|cue| cue.material_id = MaterialId::new("held"));
        bad(&|cue| cue.material_id = MaterialId::new("c3"));
        bad(&|cue| cue.segment_id = SegmentId::new("clip"));
        bad(&|cue| cue.segment_id = SegmentId::new("c1"));
        bad(&|cue| cue.target.duration.0 = 0);
        bad(&|cue| cue.target.duration.0 = 1_000_001);
        bad(&|cue| cue.target.duration.0 = 5_000_000);
        bad(&|cue| cue.target.start.0 -= 1);
        bad(&|cue| cue.target.start.0 = 2_500_000);
        bad(&|cue| cue.target.start.0 = 90_000_000);
        bad(&|cue| cue.words.end_time[0] = -1);
        bad(&|cue| cue.words.text.push("more".to_owned()));
        let (mut landed, mut refused) = (0, 0);
        for cues in files {
            let (mut draft, mut expected) = (held.clone(), held.clone());
            let result = add_subtitles(&mut draft, &TrackId::new("subs"), &cues, "sample.ttf");
            assert_eq!(result, placed_one_by_one(&mut expected, &cues), "{cues:?}");
            if result.is_ok() {
                assert_eq!(draft, expected);
                landed += 1;
            } else {
                refused += 1;
            }
        }
        assert!(landed > 5 && refused > 30, "{landed} {refused}");
    }

    /// The most cues a subtitle file may bring. With a look through the
    /// project for each, this takes many times the bound in a debug build.
    #[test]
    fn the_longest_subtitle_file_lands_at_once() {
        let cues: Vec<SubtitleCue> = (0..20_000)
            .map(|at| cue(&format!("c{at}"), at * 1_000_000, 900_000, "word"))
            .collect();
        let quickest = (0..3)
            .map(|_| {
                let mut draft = Draft::empty("D");
                let started = std::time::Instant::now();
                add_subtitles(&mut draft, &TrackId::new("subs"), &cues, "sample.ttf").unwrap();
                let took = started.elapsed();
                assert_eq!(draft.materials.texts.len(), 20_000);
                took
            })
            .min()
            .unwrap();
        assert!(quickest < std::time::Duration::from_secs(2), "{quickest:?}");
    }

    #[test]
    fn an_inserted_caption_looks_like_its_neighbour_and_takes_its_words() {
        use crate::request::Request;
        use crate::session::Session;

        let mut session = Session::open(Draft::empty("D"));
        session
            .apply(
                0,
                &[Request::AddSubtitles {
                    track_id: TrackId::new("subs"),
                    cues: vec![
                        cue("one", 0, 1_000_000, "hello"),
                        cue("three", 3_000_000, 1_000_000, "bye"),
                    ],
                    face: "sample.ttf".to_owned(),
                }],
            )
            .unwrap();
        let mut draft = session.draft().clone();
        let one = draft
            .materials
            .texts
            .iter_mut()
            .find(|t| t.id.as_str() == "one")
            .unwrap();
        one.font_size = 42.0;
        one.caption_keywords = vec![0];
        draft
            .tracks
            .iter_mut()
            .find(|t| t.id.as_str() == "subs")
            .unwrap()
            .segments[0]
            .clip
            .transform
            .y = -0.8;
        let mut session = Session::open(draft);
        let before = session.draft().clone();
        session
            .apply(
                0,
                &[Request::InsertCaption {
                    like: SegmentId::new("one"),
                    cue: cue("two", 1_000_000, 2_000_000, "middle words"),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let lane = draft
            .tracks
            .iter()
            .find(|t| t.id.as_str() == "subs")
            .unwrap();
        let ids: Vec<_> = lane.segments.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["one", "two", "three"]);
        assert_eq!(lane.segments[1].clip.transform.y, -0.8);
        let two = draft
            .materials
            .texts
            .iter()
            .find(|t| t.id.as_str() == "two")
            .unwrap();
        assert_eq!(two.font_size, 42.0);
        assert_eq!(two.kind, CAPTION_KIND);
        assert_eq!(two.content, "middle words");
        assert!(two.caption_keywords.is_empty());

        // No room, an unknown neighbour, or no words leave the draft.
        let mut session = Session::open(before.clone());
        for (like, cue) in [
            ("one", cue("x", 500_000, 1_000_000, "x")),
            ("nobody", cue("x", 1_000_000, 500_000, "x")),
            (
                "one",
                SubtitleCue {
                    words: WordColumns::default(),
                    ..cue("x", 1_000_000, 500_000, "x")
                },
            ),
            ("one", cue("three", 1_000_000, 500_000, "x")),
        ] {
            assert!(
                session
                    .apply(
                        0,
                        &[Request::InsertCaption {
                            like: SegmentId::new(like),
                            cue
                        }]
                    )
                    .is_err()
            );
            assert_eq!(session.draft(), &before);
        }
    }

    fn line(id: &str, start: i64, length: i64, word: &str) -> Request {
        Request::AddCaption {
            source_id: "picture".into(),
            track_id: "captions".into(),
            segment_id: id.into(),
            material_id: id.into(),
            words: columns(0, 300, word),
            span: Some(Box::new(TimeRange::new(start, length))),
            face: "sample.ttf".to_owned(),
            heard: None,
        }
    }

    fn lane(draft: &Draft) -> Vec<(String, TimeRange)> {
        draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "captions")
            .map(|track| {
                track
                    .segments
                    .iter()
                    .map(|segment| (segment.id.as_str().to_owned(), segment.target.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn owners(draft: &Draft) -> Vec<(String, String)> {
        draft
            .relationships
            .iter()
            .flat_map(|relationship| &relationship.id_to_id)
            .map(|pair| {
                (
                    pair.owner.as_str().to_owned(),
                    pair.dependent.as_str().to_owned(),
                )
            })
            .collect()
    }

    #[test]
    fn a_transcript_lands_as_a_caption_per_line_and_is_recaptioned_in_one_step() {
        use crate::Session;
        let mut session = Session::open(draft_with_picture());
        session
            .apply(
                0,
                &[
                    line("one", 0, 1_200_000, "one"),
                    line("two", 1_200_000, 800_000, "two"),
                ],
            )
            .unwrap();
        assert_eq!(
            lane(session.draft()),
            [
                ("one".to_owned(), TimeRange::new(0, 1_200_000)),
                ("two".to_owned(), TimeRange::new(1_200_000, 800_000)),
            ]
        );
        assert_eq!(owners(session.draft()).len(), 2);
        session.undo().unwrap();
        assert!(lane(session.draft()).is_empty());

        // A line outside the clip it was heard from is refused.
        let revision = session.revision();
        assert_eq!(
            session.apply(revision, &[line("late", 1_500_000, 1_000_000, "late")]),
            Err(EditError::SourceBounds)
        );
        assert_eq!(
            session.apply(revision, &[line("none", 0, 0, "none")]),
            Err(EditError::SourceBounds)
        );

        session
            .apply(
                revision,
                &[
                    line("one", 0, 1_200_000, "one"),
                    line("two", 1_200_000, 800_000, "two"),
                ],
            )
            .unwrap();
        let mut look = session.draft().clone();
        look.materials
            .texts
            .iter_mut()
            .find(|text| text.id.as_str() == "two")
            .map(|text| {
                text.caption_style = "pop".to_owned();
                text.speech_model = "parakeet-unified-en-0.6b".to_owned();
                text.language = Kept::Set("en".to_owned());
            })
            .unwrap();
        let mut session = Session::open(look);
        let cue = |id: &str, start: i64, length: i64| SubtitleCue {
            segment_id: id.into(),
            material_id: id.into(),
            target: TimeRange::new(start, length),
            words: columns(0, 200, id),
        };
        session
            .apply(
                0,
                &[Request::RecaptionClip {
                    source_id: "picture".into(),
                    like: "two".into(),
                    lines: vec![
                        cue("a", 0, 500_000),
                        cue("b", 500_000, 700_000),
                        cue("c", 1_200_000, 800_000),
                    ],
                    face: "sample.ttf".to_owned(),
                    heard: Some(Box::new(HeardBy {
                        model: "whisper-large-v3-turbo".to_owned(),
                        language: "de".to_owned(),
                    })),
                }],
            )
            .unwrap();
        let draft = session.draft();
        // The new lines were heard by the model the re-run used, not the
        // one `like` was.
        assert!(draft.materials.texts.iter().all(|text| {
            text.speech_model == "whisper-large-v3-turbo"
                && text.language.get().map(String::as_str) == Some("de")
        }));
        assert_eq!(
            lane(draft)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        assert_eq!(owners(draft).len(), 3);
        assert!(owners(draft).iter().all(|(owner, _)| owner == "picture"));
        assert!(
            draft
                .materials
                .texts
                .iter()
                .all(|text| text.caption_style == "pop")
        );
        assert_eq!(draft.materials.texts.len(), 3);
        session.undo().unwrap();
        assert_eq!(
            lane(session.draft())
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>(),
            ["one", "two"]
        );

        let before = session.draft().clone();
        let revision = session.revision();
        let refused = [
            Request::RecaptionClip {
                source_id: "picture".into(),
                like: "two".into(),
                lines: Vec::new(),
                face: String::new(),
                heard: None,
            },
            Request::RecaptionClip {
                source_id: "other".into(),
                like: "two".into(),
                lines: vec![cue("a", 0, 500_000)],
                face: String::new(),
                heard: None,
            },
        ];
        assert_eq!(
            session.apply(revision, &refused[..1]),
            Err(EditError::WordShape)
        );
        assert_eq!(
            session.apply(revision, &refused[1..]),
            Err(EditError::MissingSegment)
        );
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_new_caption_is_set_in_the_face_its_request_names() {
        use crate::Session;
        let mut session = Session::open(draft_with_picture());
        let mut caption = line("one", 0, 1_000_000, "one");
        if let Request::AddCaption { face, .. } = &mut caption {
            "  Body.ttf ".clone_into(face);
        }
        session.apply(0, &[caption]).unwrap();
        assert_eq!(session.draft().materials.texts[0].font_path, "Body.ttf");

        // Subtitles take the face too.
        let cue = |id: &str, start: i64| SubtitleCue {
            segment_id: id.into(),
            material_id: id.into(),
            target: TimeRange::new(start, 500_000),
            words: columns(0, 200, id),
        };
        session
            .apply(
                1,
                &[Request::AddSubtitles {
                    track_id: TrackId::new("subs"),
                    cues: vec![cue("s1", 0), cue("s2", 600_000)],
                    face: "Subs.ttf".to_owned(),
                }],
            )
            .unwrap();
        let faces = |session: &Session| -> Vec<(String, String)> {
            session
                .draft()
                .materials
                .texts
                .iter()
                .map(|text| (text.id.as_str().to_owned(), text.font_path.clone()))
                .collect()
        };
        assert!(faces(&session).contains(&("s2".to_owned(), "Subs.ttf".to_owned())));

        // A re-run line takes the request's face only when its look has none.
        let mut bare = session.draft().clone();
        bare.materials.texts[0].font_path.clear();
        let mut session = Session::open(bare);
        session
            .apply(
                0,
                &[Request::RecaptionClip {
                    source_id: "picture".into(),
                    like: "one".into(),
                    lines: vec![cue("r1", 0)],
                    face: "Body.ttf".to_owned(),
                    heard: None,
                }],
            )
            .unwrap();
        assert!(faces(&session).contains(&("r1".to_owned(), "Body.ttf".to_owned())));

        // A face that is not a file name is refused; no face leaves none.
        let revision = session.revision();
        let mut odd = line("odd", 0, 300_000, "odd");
        if let Request::AddCaption { face, .. } = &mut odd {
            "../x.ttf".clone_into(face);
        }
        assert_eq!(session.apply(revision, &[odd]), Err(EditError::TextFont));
        let mut none = line("none", 1_500_000, 300_000, "none");
        if let Request::AddCaption { face, .. } = &mut none {
            face.clear();
        }
        session.apply(revision, &[none]).unwrap();
        assert!(faces(&session).contains(&("none".to_owned(), String::new())));
    }

    fn translated(like: &str, id: &str, text: &str) -> TranslatedLine {
        TranslatedLine {
            like: like.into(),
            segment_id: id.into(),
            material_id: id.into(),
            text: text.to_owned(),
        }
    }

    fn translate(track: &str, lines: Vec<TranslatedLine>) -> Request {
        Request::TranslateCaptions {
            track_id: track.into(),
            name: "French".to_owned(),
            language: String::new(),
            lines,
        }
    }

    #[test]
    fn a_translation_lands_on_a_new_named_lane_timed_styled_and_linked_like_its_captions() {
        use crate::Session;
        let mut session = Session::open(draft_with_picture());
        session
            .apply(
                0,
                &[
                    line("one", 0, 1_200_000, "one"),
                    line("two", 1_200_000, 800_000, "two"),
                ],
            )
            .unwrap();
        let mut look = session.draft().clone();
        for text in &mut look.materials.texts {
            text.caption_style = "pop".to_owned();
            text.font_size = 42.0;
            text.caption_keywords = vec![0];
            text.speech_model = "parakeet-unified-en-0.6b".to_owned();
            text.language = Kept::Set("en".to_owned());
        }
        look.tracks
            .iter_mut()
            .find(|track| track.id.as_str() == "captions")
            .unwrap()
            .segments[1]
            .clip
            .transform
            .y = -0.6;
        let mut session = Session::open(look);
        let before = session.draft().clone();
        session
            .apply(
                0,
                &[translate(
                    "captions-fr",
                    vec![
                        translated("one", "un", "un deux"),
                        translated("two", "deux", "trois\nquatre"),
                    ],
                )],
            )
            .unwrap();
        let draft = session.draft();
        // The captions it came from are as they were.
        for id in ["one", "two"] {
            let was = before.materials.get(id);
            assert_eq!(draft.materials.get(id), was, "{id}");
        }
        assert_eq!(lane(draft), lane(&before));
        let lane = draft
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "captions-fr")
            .unwrap();
        assert_eq!(lane.name, "French");
        assert_eq!(lane.translated_to, "French");
        assert!(!lane.is_default_name);
        assert_eq!(lane.flag, TrackFlag::TextSubtitle);
        let times: Vec<_> = lane.segments.iter().map(|s| s.target.clone()).collect();
        assert_eq!(
            times,
            [
                TimeRange::new(0, 1_200_000),
                TimeRange::new(1_200_000, 800_000)
            ]
        );
        assert_eq!(lane.segments[1].clip.transform.y, -0.6);
        let text = |id: &str| match draft.materials.get(id) {
            Some(MaterialRef::Text(text)) => text.clone(),
            _ => panic!("no text {id}"),
        };
        let un = text("un");
        assert_eq!(un.content, "un deux");
        assert_eq!(un.caption_style, "pop");
        assert_eq!(un.font_size, 42.0);
        assert!(un.caption_keywords.is_empty());
        // The words are new, so nothing records hearing them.
        assert!(un.speech_model.is_empty());
        assert_eq!(un.language, Kept::Absent);
        assert_eq!(un.words.start_time, [0, 400]);
        assert_eq!(un.words.end_time, [400, 1_200]);
        let deux = text("deux");
        assert_eq!(deux.content, "trois\nquatre");
        assert_eq!(deux.words.text, ["trois", "\n", "quatre"]);
        // They follow the clip the captions follow.
        let owned = owners(draft);
        for id in ["un", "deux"] {
            assert!(
                owned.contains(&("picture".to_owned(), id.to_owned())),
                "{owned:?}"
            );
        }
        // One undo takes the whole translation off.
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_bad_translation_leaves_the_draft() {
        use crate::Session;
        let mut session = Session::open(draft_with_picture());
        session
            .apply(
                0,
                &[
                    line("one", 0, 1_200_000, "one"),
                    line("two", 1_200_000, 800_000, "two"),
                ],
            )
            .unwrap();
        let before = session.draft().clone();
        let revision = session.revision();
        let long = "a".repeat(MAX_TRANSLATED_LINE + 1);
        for (request, error) in [
            (translate("fr", Vec::new()), EditError::WordShape),
            (
                translate("fr", vec![translated("one", "un", "  ")]),
                EditError::WordShape,
            ),
            (
                translate("fr", vec![translated("one", "un", &long)]),
                EditError::WordShape,
            ),
            // An existing lane, a clip that is not a caption, and one that is not there.
            (
                translate("captions", vec![translated("one", "un", "un")]),
                EditError::TrackKind,
            ),
            (
                translate("fr", vec![translated("picture", "un", "un")]),
                EditError::TrackKind,
            ),
            (
                translate("fr", vec![translated("gone", "un", "un")]),
                EditError::MissingSegment,
            ),
            // An id the draft holds, and two lines over one caption.
            (
                translate("fr", vec![translated("one", "two", "un")]),
                EditError::duplicate_material("two"),
            ),
        ] {
            assert_eq!(session.apply(revision, &[request]), Err(error));
            assert_eq!(session.draft(), &before);
        }
        // Two lines over one caption overlap on the new lane.
        assert!(
            session
                .apply(
                    revision,
                    &[translate(
                        "fr",
                        vec![
                            translated("one", "un", "un"),
                            translated("one", "deux", "deux")
                        ],
                    )],
                )
                .is_err()
        );
        assert_eq!(session.draft(), &before);
        // A later line with the first line's id is refused too.
        assert_eq!(
            session.apply(
                revision,
                &[translate(
                    "fr",
                    vec![
                        translated("one", "un", "un"),
                        translated("two", "un", "deux")
                    ],
                )],
            ),
            Err(EditError::duplicate_material("un"))
        );
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn words_over_spreads_by_letters_and_breaks_lines() {
        let words = words_over("ab cd\n\nefgh", 800);
        assert_eq!(words.text, ["ab", "cd", "\n", "efgh"]);
        assert_eq!(words.start_time, [0, 200, 400, 400]);
        assert_eq!(words.end_time, [200, 400, 400, 800]);
        assert!(words_over("  ", 500).text.is_empty());
        assert_eq!(words_over("x", -5).end_time, [0]);
    }

    #[test]
    fn a_translation_lane_opens_right_after_the_captions_it_translates() {
        use crate::Session;
        let subtitles = Request::AddSubtitles {
            track_id: "subs".into(),
            cues: vec![cue("one", 0, 1_000_000, "hello")],
            face: "sample.ttf".to_owned(),
        };
        let other = Request::InsertTrack {
            track_id: "titles".into(),
            kind: TrackType::Text,
        };
        let order = |draft: &Draft| -> Vec<String> {
            draft
                .tracks
                .iter()
                .map(|track| track.id.as_str().to_owned())
                .collect()
        };
        let translation = translate("fr", vec![translated("one", "un", "un")]);
        // The first lane is the top row. The captions are the top lane.
        let mut session = Session::open(Draft::empty("D"));
        session
            .apply(0, &[other.clone(), subtitles.clone()])
            .unwrap();
        let main = order(session.draft())[2].clone();
        assert_eq!(order(session.draft()), ["subs", "titles", main.as_str()]);
        let revision = session.revision();
        session
            .apply(revision, std::slice::from_ref(&translation))
            .unwrap();
        assert_eq!(
            order(session.draft()),
            ["subs", "fr", "titles", main.as_str()]
        );
        // The captions are the lowest text lane, just over the main track.
        let mut session = Session::open(Draft::empty("D"));
        session
            .apply(0, &[subtitles.clone(), other.clone()])
            .unwrap();
        assert_eq!(order(session.draft()), ["titles", "subs", main.as_str()]);
        let revision = session.revision();
        session
            .apply(revision, std::slice::from_ref(&translation))
            .unwrap();
        assert_eq!(
            order(session.draft()),
            ["titles", "subs", "fr", main.as_str()]
        );
        // The captions are the bottom lane of all.
        let mut draft = session.draft().clone();
        draft
            .tracks
            .retain(|track| track.id.as_str() == "titles" || track.id.as_str() == "subs");
        draft
            .materials
            .texts
            .retain(|text| text.id.as_str() != "un");
        let mut session = Session::open(draft);
        assert_eq!(order(session.draft()), ["titles", "subs"]);
        session
            .apply(0, std::slice::from_ref(&translation))
            .unwrap();
        assert_eq!(order(session.draft()), ["titles", "subs", "fr"]);
        let lane = &session.draft().tracks[2];
        assert_eq!(lane.translated_to, "French");
        // A language of its own wins over the name.
        let mut session = Session::open(Draft::empty("D"));
        session.apply(0, &[subtitles]).unwrap();
        let revision = session.revision();
        session
            .apply(
                revision,
                &[Request::TranslateCaptions {
                    track_id: "fr".into(),
                    name: "Sous-titres".to_owned(),
                    language: " French ".to_owned(),
                    lines: vec![translated("one", "un", "un")],
                }],
            )
            .unwrap();
        let lane = session
            .draft()
            .tracks
            .iter()
            .find(|t| t.id.as_str() == "fr")
            .unwrap();
        assert_eq!(
            (lane.name.as_str(), lane.translated_to.as_str()),
            ("Sous-titres", "French")
        );
    }
}
