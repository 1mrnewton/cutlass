//! Transitions on the phone: the shelf, the
//! cuts between touching clips on the main row, and the requests that put
//! a blend on one, make it longer or shorter, copy it to every cut, or
//! take it off.

use std::collections::HashMap;

use cutlass_editor::{
    FreshIds, LaneBlends, TransitionMiss, TransitionOffer, blend_of, offer_of,
    transition_categories, transition_everywhere, transition_length_request, transition_limits,
    transition_of_card, transition_offers, transition_on_cut,
};
use cutlass_model::{Draft, MaterialId, Micros, SegmentId};
use cutlass_session::Request;

use crate::error::FfiError;

/// A transition the shelf shows. `id` is what
/// [`crate::PhoneHost::set_transition`] takes, and [`crate::draw_tiles`]
/// draws its playing tile from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneTransition {
    pub id: String,
    pub name: String,
    pub category: String,
}

/// Every transition the app ships, in shelf order.
#[must_use]
pub fn phone_transitions() -> Vec<PhoneTransition> {
    transition_offers()
        .iter()
        .map(|offer| PhoneTransition {
            id: offer.card_id(),
            name: offer.name.to_owned(),
            category: offer.category.to_owned(),
        })
        .collect()
}

/// The shelf's categories that hold a transition, in shelf order.
#[must_use]
pub fn phone_transition_categories() -> Vec<String> {
    transition_categories()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// A cut between two touching clips on the main row, and its blend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneCut {
    /// The clip before the cut, which names its blend.
    pub outgoing_id: SegmentId,
    pub at: Micros,
    /// The shelf card of its blend; none for a plain cut or a blend the
    /// shelf does not offer.
    pub transition: Option<String>,
    /// The blend's name; empty for a plain cut.
    pub name: String,
    /// How long the blend lasts and the range it can be set to; zero for
    /// a plain cut.
    pub duration: Micros,
    pub shortest: Micros,
    pub longest: Micros,
}

/// Every cut on the main row, earliest first.
#[must_use]
pub fn phone_cuts(draft: &Draft) -> Vec<PhoneCut> {
    let Some(main) = draft.tracks.iter().find(|track| track.is_main()) else {
        return Vec::new();
    };
    let mut ordered: Vec<_> = main
        .segments
        .iter()
        .filter(|segment| segment.target.duration.0 > 0)
        .collect();
    ordered.sort_by_key(|segment| segment.target.start.0);
    let blends = LaneBlends::new(draft, main);
    // The shelf is built for each offer asked of it, so each kind of blend
    // asks once.
    let mut cards: HashMap<&str, Option<String>> = HashMap::new();
    ordered
        .windows(2)
        .filter(|pair| pair[1].target.start == pair[0].target.end())
        .map(|pair| {
            let outgoing = pair[0];
            let blend = blends.blend(outgoing);
            let (shortest, longest) = blends.limits(outgoing).unwrap_or((Micros(0), Micros(0)));
            PhoneCut {
                outgoing_id: outgoing.id.clone(),
                at: outgoing.target.end(),
                transition: blend.and_then(|blend| {
                    cards
                        .entry(&blend.effect_id)
                        .or_insert_with(|| offer_of(blend).map(TransitionOffer::card_id))
                        .clone()
                }),
                name: blend.map(|blend| blend.name.clone()).unwrap_or_default(),
                duration: blend.map_or(Micros(0), |blend| blend.duration),
                shortest,
                longest,
            }
        })
        .collect()
}

fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

fn missed(miss: TransitionMiss) -> FfiError {
    refused(match miss {
        TransitionMiss::Locked => "the main row is locked",
        TransitionMiss::TooShort => "the clips are too short for a transition",
        TransitionMiss::NotMain => "a transition goes between clips on the main row",
        TransitionMiss::BadScale | TransitionMiss::OffLanes | TransitionMiss::NoCut => {
            "no clip touches that one on the main row"
        }
    })
}

/// The request that puts transition `card_id` on the cut after
/// `outgoing_id`, fitted to the clips.
pub(crate) fn set_request(
    draft: &Draft,
    outgoing_id: &SegmentId,
    card_id: &str,
) -> Result<Request, FfiError> {
    let offer =
        transition_of_card(card_id).ok_or_else(|| refused("that transition is not in the app"))?;
    let material_id = MaterialId::new(FreshIds::new(draft, 0).make("transition"));
    transition_on_cut(draft, offer, outgoing_id, material_id).map_err(missed)
}

/// The request that makes the blend after `outgoing_id` last `duration`,
/// held to its range; none when it lasts that long already.
pub(crate) fn length_request(
    draft: &Draft,
    outgoing_id: &SegmentId,
    duration: Micros,
) -> Result<Option<Request>, FfiError> {
    if transition_limits(draft, outgoing_id).is_none() {
        return Err(refused("that cut has no transition"));
    }
    Ok(transition_length_request(draft, outgoing_id, duration))
}

/// The requests that copy the blend after `outgoing_id` to every other
/// cut of its row.
pub(crate) fn everywhere_requests(
    draft: &Draft,
    outgoing_id: &SegmentId,
) -> Result<Vec<Request>, FfiError> {
    if transition_limits(draft, outgoing_id).is_none() {
        return Err(refused("that cut has no transition"));
    }
    let mut ids = FreshIds::new(draft, 0);
    Ok(transition_everywhere(draft, outgoing_id, &mut |stem| {
        ids.make(stem)
    }))
}

/// The request that takes the blend off the cut after `outgoing_id`.
pub(crate) fn remove_request(draft: &Draft, outgoing_id: &SegmentId) -> Result<Request, FfiError> {
    let has = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == outgoing_id)
        .and_then(|segment| blend_of(draft, segment))
        .is_some();
    if !has {
        return Err(refused("that cut has no transition"));
    }
    Ok(Request::RemoveTransition {
        segment_id: outgoing_id.clone(),
    })
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use cutlass_model::{MaterialText, MaterialTransition, Segment, TimeRange, Track, TrackType};

    use super::*;
    use crate::timeline::phone_lanes;

    /// `count` touching clips of 2 s on main, each blended into the next
    /// for half a second across the cut, and twice as many captions.
    fn long(count: i64) -> Draft {
        let effect_id = transition_offers()[0].kind.effect_id();
        let mut draft = Draft::empty("D");
        for index in 0..count {
            let blend = MaterialId::new(format!("blend{index}"));
            draft.materials.transitions.push(MaterialTransition {
                id: blend.clone(),
                name: format!("Blend {index}"),
                effect_id: effect_id.clone(),
                duration: Micros(500_000),
                is_overlap: true,
                ..MaterialTransition::default()
            });
            let mut clip = Segment::new(
                format!("clip{index}"),
                "media",
                TimeRange::new(index * 2_000_000, 2_000_000),
            );
            clip.extra_material_refs.push(blend);
            draft.tracks[0].segments.push(clip);
        }
        let mut captions = Track::main("captions");
        captions.kind = TrackType::Text;
        for index in 0..count * 2 {
            draft.materials.texts.push(MaterialText {
                id: MaterialId::new(format!("text{index}")),
                content: format!("word {index}"),
                ..MaterialText::default()
            });
            captions.segments.push(Segment::new(
                format!("caption{index}"),
                format!("text{index}"),
                TimeRange::new(index * 1_000_000, 900_000),
            ));
        }
        draft.tracks.push(captions);
        draft
    }

    #[test]
    fn each_cut_has_the_blend_and_range_a_search_for_it_finds() {
        let mut draft = long(6);
        // A plain cut, a gap, and a clip with no length on a cut.
        draft.tracks[0].segments[1].extra_material_refs.clear();
        draft.tracks[0].segments[5].target.start = Micros(10_500_000);
        draft.tracks[0]
            .segments
            .push(Segment::new("empty", "media", TimeRange::new(4_000_000, 0)));
        let cuts = phone_cuts(&draft);
        let ids: Vec<_> = cuts.iter().map(|cut| cut.outgoing_id.as_str()).collect();
        assert_eq!(ids, ["clip0", "clip1", "clip2", "clip3"]);
        for cut in &cuts {
            let clip = draft.tracks[0]
                .segments
                .iter()
                .find(|clip| clip.id == cut.outgoing_id)
                .unwrap();
            let blend = blend_of(&draft, clip);
            assert_eq!(cut.name, blend.map_or("", |blend| &blend.name));
            assert_eq!(
                cut.transition,
                blend.and_then(offer_of).map(TransitionOffer::card_id)
            );
            assert_eq!(
                (cut.shortest, cut.longest),
                transition_limits(&draft, &cut.outgoing_id).unwrap_or_default()
            );
        }
        // Nothing comes into the first clip, and nothing leaves the second:
        // 2 s of room on both sides of a blend that crosses the cut.
        assert_eq!(cuts[0].longest, Micros(4_000_000));
        assert_eq!(cuts[1].name, "");
        assert_eq!(cuts[1].longest, Micros(0));
        // A quarter of a second of the next clip is in its own blend.
        assert_eq!(cuts[2].longest, Micros(3_500_000));
    }

    /// The rows and cuts are read again after every edit, so their cost may
    /// grow with the project and not with its square. Looked up one by one,
    /// this project takes many times the bound in a debug build.
    #[test]
    fn the_rows_and_cuts_of_a_very_long_project_are_read_at_once() {
        let draft = long(8_000);
        let quickest = (0..3)
            .map(|_| {
                let started = Instant::now();
                assert_eq!(phone_cuts(&draft).len(), 7_999);
                assert_eq!(phone_lanes(&draft)[1].clips.len(), 16_000);
                started.elapsed()
            })
            .min()
            .unwrap();
        assert!(quickest < Duration::from_secs(2), "{quickest:?}");
    }
}
