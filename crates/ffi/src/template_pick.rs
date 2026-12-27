//! What a person has picked for a template's places, before a project is
//! made from it.
//!
//! The phones draw the places and the library; which place a tap fills,
//! what linked places do and what does not fit are decided here, so iPhone
//! and Android agree. An item is named by the phone library's own id.

use std::path::{Path, PathBuf};

use cutlass_editor::{TemplateFill, fits_slot_alone};
use cutlass_model::{
    Medium, Micros, SegmentId, SlotTakes, TemplateSlot, template_clip, template_slots,
};
use cutlass_store::StoreError;

use crate::template::{Read, refused};
use crate::{FfiError, PhoneHost};

/// A photo or video tapped in the library.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickItem {
    pub id: String,
    pub video: bool,
    /// How long a video is, or `None` when the phone cannot say.
    pub length: Option<Micros>,
}

/// One place of a template while it is being picked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickPlace {
    pub takes: SlotTakes,
    /// How much of a video it plays; one shorter than this does not fit.
    pub needs: Micros,
    /// Linked places share a number, from 0; `None` for a place alone.
    pub link: Option<usize>,
    /// What is in it.
    pub item: Option<PickItem>,
}

/// What tapping an item did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlaceTap {
    /// It went in this many places: more than one when they are linked.
    Filled(usize),
    /// It went in one place, and places linked to it hold something else.
    /// [`TemplatePick::replace_linked`] gives them this item too.
    AskLinked,
    /// Every place is filled and none is chosen, so nothing changed.
    Full,
    /// It does not fit the place, and why.
    Refused(String),
}

/// A template's places with the picks made so far.
#[derive(Clone, Debug, Default)]
pub struct TemplatePick {
    places: Vec<PickPlace>,
    /// The place the next tap fills; `None` once all are filled.
    current: Option<usize>,
    /// The place whose linked places were asked about.
    asked: Option<usize>,
    /// The picks and the chosen place before linked places were filled.
    before: Option<(Vec<Option<PickItem>>, Option<usize>)>,
}

impl TemplatePick {
    /// Nothing picked yet for `slots`, in fill order.
    #[must_use]
    pub fn new(slots: &[TemplateSlot]) -> Self {
        let places: Vec<PickPlace> = slots
            .iter()
            .zip(links(slots))
            .map(|(slot, link)| PickPlace {
                takes: slot.takes,
                needs: slot.needs,
                link,
                item: None,
            })
            .collect();
        Self {
            current: (!places.is_empty()).then_some(0),
            places,
            ..Self::default()
        }
    }

    /// Nothing picked yet for the template in folder `template`.
    pub fn of_template(template: &Path) -> Result<Self, StoreError> {
        let folder = cutlass_store::Folder::read(template)?;
        Ok(Self::new(&template_slots(&folder.draft)))
    }

    /// The places, in fill order.
    #[must_use]
    pub fn places(&self) -> &[PickPlace] {
        &self.places
    }

    /// The place the next tap fills, from 0.
    #[must_use]
    pub const fn current(&self) -> Option<usize> {
        self.current
    }

    /// Put the next tap in place `at`, filled or not.
    pub fn choose(&mut self, at: usize) {
        if at < self.places.len() {
            self.current = Some(at);
        }
    }

    /// Put `item` in the chosen place, and in the empty places linked to
    /// it that it fits, then choose the next empty place. When a linked
    /// place holds something else, only the chosen one changes.
    pub fn tap(&mut self, item: &PickItem) -> PlaceTap {
        let Some(at) = self.current else {
            return PlaceTap::Full;
        };
        if let Err(reason) = fits(&self.places[at], item) {
            return PlaceTap::Refused(reason);
        }
        let before = self.snapshot();
        self.before = None;
        self.places[at].item = Some(item.clone());
        let linked = self.linked(at);
        let differs = |place: &usize| {
            self.places[*place]
                .item
                .as_ref()
                .is_some_and(|held| held.id != item.id)
        };
        if linked.iter().any(differs) {
            self.asked = Some(at);
            self.advance(at);
            return PlaceTap::AskLinked;
        }
        self.asked = None;
        let empty: Vec<usize> = linked
            .into_iter()
            .filter(|place| self.places[*place].item.is_none())
            .collect();
        let filled = 1 + self.put(&empty, item);
        if filled > 1 {
            self.before = Some(before);
        }
        self.advance(at);
        PlaceTap::Filled(filled)
    }

    /// [`Self::tap`] for an item picked where the places are not shown, as
    /// in the system's picker: it goes in the first empty place that takes
    /// it, and is refused when none does.
    pub fn put_where_it_fits(&mut self, item: &PickItem) -> PlaceTap {
        let place = self
            .places
            .iter()
            .position(|place| place.item.is_none() && fits(place, item).is_ok());
        if place.is_some() {
            self.current = place;
        }
        self.tap(item)
    }

    /// How many items fill every place, linked places sharing one.
    #[must_use]
    pub fn separate(&self) -> usize {
        let mut links: Vec<usize> = self.places.iter().filter_map(|place| place.link).collect();
        links.sort_unstable();
        links.dedup();
        let alone = self.places.iter().filter(|place| place.link.is_none());
        links.len() + alone.count()
    }

    /// Give the places linked to the last one filled its item too, after
    /// [`PlaceTap::AskLinked`]. Returns how many took it.
    pub fn replace_linked(&mut self) -> usize {
        let Some(at) = self.asked.take() else {
            return 0;
        };
        let Some(item) = self.places[at].item.clone() else {
            return 0;
        };
        let before = self.snapshot();
        let count = self.put(&self.linked(at), &item);
        if count > 0 {
            self.before = Some(before);
        }
        self.advance(at);
        count
    }

    /// Take back the last fill of linked places. Whether there was one.
    pub fn undo(&mut self) -> bool {
        let Some((items, current)) = self.before.take() else {
            return false;
        };
        for (place, item) in self.places.iter_mut().zip(items) {
            place.item = item;
        }
        self.current = current;
        true
    }

    /// Empty place `at` and choose it. Places linked to it keep theirs.
    pub fn take_out(&mut self, at: usize) {
        let Some(place) = self.places.get_mut(at) else {
            return;
        };
        place.item = None;
        self.current = Some(at);
        self.before = None;
        self.asked = None;
    }

    /// In how many places the item `id` is.
    #[must_use]
    pub fn count(&self, id: &str) -> usize {
        self.places
            .iter()
            .filter(|place| place.item.as_ref().is_some_and(|item| item.id == id))
            .count()
    }

    /// Whether the chosen place takes a photo, or a video of `length`.
    /// With none chosen, everything does.
    #[must_use]
    pub fn takes(&self, video: bool, length: Option<Micros>) -> bool {
        self.current
            .is_none_or(|at| check(&self.places[at], video, length).is_ok())
    }

    fn snapshot(&self) -> (Vec<Option<PickItem>>, Option<usize>) {
        let items = self.places.iter().map(|place| place.item.clone());
        (items.collect(), self.current)
    }

    fn linked(&self, at: usize) -> Vec<usize> {
        let link = self.places[at].link;
        (0..self.places.len())
            .filter(|other| *other != at && link.is_some() && self.places[*other].link == link)
            .collect()
    }

    /// Put `item` in those of `places` it fits; how many took it.
    fn put(&mut self, places: &[usize], item: &PickItem) -> usize {
        let mut count = 0;
        for at in places {
            if fits(&self.places[*at], item).is_ok() {
                self.places[*at].item = Some(item.clone());
                count += 1;
            }
        }
        count
    }

    fn advance(&mut self, from: usize) {
        let count = self.places.len();
        self.current = (1..=count)
            .map(|step| (from + step) % count)
            .find(|at| self.places[*at].item.is_none());
    }
}

/// The number, from 0, each slot shares with those linked to it; `None`
/// for a slot alone.
pub(crate) fn links(slots: &[TemplateSlot]) -> Vec<Option<usize>> {
    let mut groups: Vec<u32> = Vec::new();
    for slot in slots {
        let linked = slots.iter().filter(|other| other.group == slot.group);
        if slot.group > 0 && !groups.contains(&slot.group) && linked.count() > 1 {
            groups.push(slot.group);
        }
    }
    slots
        .iter()
        .map(|slot| groups.iter().position(|group| *group == slot.group))
        .collect()
}

fn fits(place: &PickPlace, item: &PickItem) -> Result<(), String> {
    check(place, item.video, item.length)
}

fn check(place: &PickPlace, video: bool, length: Option<Micros>) -> Result<(), String> {
    let medium = if video { Medium::Video } else { Medium::Photo };
    if !place.takes.accepts(medium) {
        let wants = if video { "a photo" } else { "a video" };
        return Err(format!("This clip takes {wants}"));
    }
    match length {
        Some(length) if video && length < place.needs => Err(format!(
            "This clip needs a video of at least {}",
            place_length(place.needs)
        )),
        _ => Ok(()),
    }
}

/// How long a place plays, as its tile says it, such as `3.9s`. Rounded
/// up, so a video of the length shown always fits.
#[must_use]
pub fn place_length(length: Micros) -> String {
    let tenths = length.0.max(0).saturating_add(99_999) / 100_000;
    format!("{}.{}s", tenths / 10, tenths % 10)
}

impl PhoneHost {
    /// Put each photo or video in its place of template clip `clip`, and in
    /// no other, as one undo step. A place is its number from 0 in fill
    /// order, as in [`TemplatePick::places`]: a template's clips take new
    /// ids in the project made from it, and keep their order. A file named for several slots is
    /// copied in once. One that cannot be read or does not fit leaves its
    /// slot with the sample; the reasons are returned.
    pub fn fill_template_places(
        &mut self,
        clip: &SegmentId,
        picks: &[(usize, PathBuf)],
    ) -> Result<Vec<String>, FfiError> {
        let (_, inside) =
            template_clip(self.draft(), clip).ok_or_else(|| refused("that is not a template"))?;
        let inside = inside.clone();
        let slots = template_slots(&inside);
        let picks: Vec<(&SegmentId, &PathBuf)> = picks
            .iter()
            .filter_map(|(place, file)| Some((&slots.get(*place)?.segment_id, file)))
            .collect();
        let mut reasons = Vec::new();
        self.fill_template(clip, |host, copied| {
            let mut media = Vec::new();
            let mut files: Vec<&Path> = Vec::new();
            let mut read = Vec::new();
            for (_, file) in &picks {
                if !files.contains(&file.as_path()) {
                    files.push(file);
                }
            }
            for file in files {
                let had = copied.len();
                let material = match host.read_into(clip, file, copied, &read) {
                    Ok(Read::Picture(material)) => {
                        read.push(material.id.clone());
                        Some(material)
                    }
                    Ok(Read::Sound(_)) => {
                        reasons.push("a slot takes a photo or a video".to_owned());
                        None
                    }
                    Err(error) => {
                        reasons.push(error.to_string());
                        None
                    }
                };
                let mut used = false;
                for (slot, _) in picks.iter().filter(|(_, named)| named.as_path() == file) {
                    let Some(material) = &material else { break };
                    match fits_slot_alone(&inside, slot, material) {
                        Ok(()) => {
                            media.push(((*slot).clone(), (**material).clone()));
                            used = true;
                        }
                        Err(error) => reasons.push(error.to_string()),
                    }
                }
                if !used {
                    for left in copied.drain(had..) {
                        let _ = std::fs::remove_file(left);
                    }
                }
            }
            Ok(TemplateFill {
                media,
                apart: true,
                ..TemplateFill::default()
            })
        })?;
        Ok(reasons)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Roots, Temp, fixture, still};

    fn place(id: &str, needs: i64, group: u32) -> TemplateSlot {
        TemplateSlot {
            segment_id: SegmentId::new(id),
            takes: SlotTakes::Either,
            group,
            fit: cutlass_model::SlotFit::default(),
            muted: false,
            cover: Micros(0),
            shape: None,
            start: Micros(0),
            length: Micros(needs),
            needs: Micros(needs),
            sample: Medium::Video,
            filled: false,
        }
    }

    fn video(id: &str, seconds: i64) -> PickItem {
        PickItem {
            id: id.to_owned(),
            video: true,
            length: Some(Micros(seconds * 1_000_000)),
        }
    }

    /// Places 1, 2 and 4 are linked; 3 is alone; 5 has a group of its own,
    /// which links it to nothing.
    fn pick() -> TemplatePick {
        TemplatePick::new(&[
            place("1", 1_000_000, 7),
            place("2", 1_000_000, 7),
            place("3", 3_900_000, 0),
            place("4", 1_000_000, 7),
            place("5", 1_000_000, 9),
        ])
    }

    fn held(pick: &TemplatePick) -> Vec<&str> {
        pick.places()
            .iter()
            .map(|place| place.item.as_ref().map_or("", |item| item.id.as_str()))
            .collect()
    }

    #[test]
    fn a_tap_fills_the_linked_places_and_moves_to_the_next_empty_one() {
        let mut pick = pick();
        let links: Vec<Option<usize>> = pick.places().iter().map(|place| place.link).collect();
        assert_eq!(links, [Some(0), Some(0), None, Some(0), None]);
        assert_eq!(pick.tap(&video("a", 60)), PlaceTap::Filled(3));
        assert_eq!(held(&pick), ["a", "a", "", "a", ""]);
        assert_eq!(pick.count("a"), 3);
        assert_eq!(pick.current(), Some(2));
        assert!(pick.undo());
        assert_eq!(held(&pick), ["", "", "", "", ""]);
        assert_eq!(pick.current(), Some(0));
        assert!(!pick.undo());
    }

    #[test]
    fn a_linked_place_can_differ_or_take_the_others_with_it() {
        let mut pick = pick();
        pick.tap(&video("a", 60));
        pick.take_out(1);
        assert_eq!(held(&pick), ["a", "", "", "a", ""]);
        assert_eq!(pick.tap(&video("b", 60)), PlaceTap::AskLinked);
        // Not replacing the others is doing nothing more.
        assert_eq!(held(&pick), ["a", "b", "", "a", ""]);
        assert_eq!(pick.current(), Some(2));
        assert_eq!(pick.replace_linked(), 2);
        assert_eq!(held(&pick), ["b", "b", "", "b", ""]);
        assert_eq!(pick.replace_linked(), 0);
        assert!(pick.undo());
        assert_eq!(held(&pick), ["a", "b", "", "a", ""]);
        // The same item again asks nothing.
        pick.take_out(1);
        assert_eq!(pick.tap(&video("a", 60)), PlaceTap::Filled(1));
    }

    #[test]
    fn a_short_video_or_the_wrong_kind_is_refused_and_a_full_list_stays() {
        let mut pick = pick();
        pick.choose(2);
        assert!(!pick.takes(true, Some(Micros(3_000_000))));
        assert!(pick.takes(false, None) && pick.takes(true, None));
        assert_eq!(
            pick.tap(&video("short", 3)),
            PlaceTap::Refused("This clip needs a video of at least 3.9s".to_owned())
        );
        let mut photos = TemplateSlot {
            takes: SlotTakes::Photo,
            ..place("p", 1, 0)
        };
        let mut only = TemplatePick::new(std::slice::from_ref(&photos));
        assert_eq!(
            only.tap(&video("a", 9)),
            PlaceTap::Refused("This clip takes a photo".to_owned())
        );
        photos.takes = SlotTakes::Either;
        let mut only = TemplatePick::new(&[photos]);
        assert_eq!(only.tap(&video("a", 9)), PlaceTap::Filled(1));
        assert_eq!(only.current(), None);
        assert_eq!(only.tap(&video("b", 9)), PlaceTap::Full);
        // Choosing a filled place swaps what is in it.
        only.choose(0);
        assert_eq!(only.tap(&video("b", 9)), PlaceTap::Filled(1));
        assert_eq!(held(&only), ["b"]);
        assert_eq!(TemplatePick::new(&[]).current(), None);
    }

    #[test]
    fn items_picked_out_of_sight_go_where_they_fit_and_as_many_as_fit_are_asked_for() {
        assert_eq!(pick().separate(), 3);
        assert_eq!(TemplatePick::new(&[]).separate(), 0);
        let mut all = pick();
        for id in ["a", "b", "c"] {
            assert!(matches!(
                all.put_where_it_fits(&video(id, 60)),
                PlaceTap::Filled(_)
            ));
        }
        assert_eq!(held(&all), ["a", "a", "b", "a", "c"]);
        assert_eq!(all.put_where_it_fits(&video("d", 60)), PlaceTap::Full);

        let only = |id: &str, takes| TemplateSlot {
            takes,
            ..place(id, 1_000_000, 0)
        };
        let slots = [
            only("1", SlotTakes::Video),
            only("2", SlotTakes::Photo),
            only("3", SlotTakes::Video),
        ];
        let photo = |id: &str| PickItem {
            id: id.to_owned(),
            video: false,
            length: None,
        };
        let mut mixed = TemplatePick::new(&slots);
        assert_eq!(mixed.put_where_it_fits(&photo("p")), PlaceTap::Filled(1));
        assert_eq!(held(&mixed), ["", "p", ""]);
        let wrong = PlaceTap::Refused("This clip takes a video".to_owned());
        assert_eq!(mixed.put_where_it_fits(&photo("q")), wrong);
        assert_eq!(held(&mixed), ["", "p", ""]);
        // The others go in order.
        assert_eq!(mixed.put_where_it_fits(&video("a", 9)), PlaceTap::Filled(1));
        assert_eq!(mixed.put_where_it_fits(&video("b", 9)), PlaceTap::Filled(1));
        assert_eq!(held(&mixed), ["a", "p", "b"]);
    }

    #[test]
    fn a_linked_place_the_video_is_too_short_for_stays_empty() {
        let mut pick = TemplatePick::new(&[place("1", 1_000_000, 1), place("2", 9_000_000, 1)]);
        assert_eq!(pick.tap(&video("a", 5)), PlaceTap::Filled(1));
        assert_eq!(held(&pick), ["a", ""]);
        assert_eq!(pick.current(), Some(1));
    }

    #[test]
    fn a_length_rounds_up() {
        assert_eq!(place_length(Micros(3_900_000)), "3.9s");
        assert_eq!(place_length(Micros(3_910_000)), "4.0s");
        assert_eq!(place_length(Micros(0)), "0.0s");
    }

    #[test]
    fn picks_fill_a_used_template_in_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        for _ in 0..3 {
            let id = host
                .import_probed(&fixture("pattern.png"), still(2_000_000))
                .unwrap();
            host.append(&id).unwrap();
        }
        let clips: Vec<SegmentId> = host.draft().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        for clip in &clips {
            host.set_template_mark(clip, crate::PhoneTemplateMark::Slot)
                .unwrap();
        }
        host.save().unwrap();
        drop(host);
        let template = crate::save_as_template(
            &temp.path.join("project"),
            &temp.path.join("templates"),
            "Mine",
            "",
        )
        .unwrap();
        let pick = TemplatePick::of_template(&template).unwrap();
        assert_eq!(pick.places().len(), 3);
        let used = crate::use_template(&template, &temp.path.join("projects")).unwrap();
        let mut host = PhoneHost::open(
            &used,
            &temp.path.join("bundle"),
            &temp.path.join("cache"),
            0,
        )
        .unwrap();
        let clip = SegmentId::new("template-clip-1");
        let files = || std::fs::read_dir(used.join("Resources")).unwrap().count();
        let had = files();
        let picks = [
            (0, fixture("pattern.jpg")),
            (1, fixture("unknown.bin")),
            (2, fixture("pattern.jpg")),
        ];
        let reasons = host.fill_template_places(&clip, &picks).unwrap();
        assert_eq!(reasons.len(), 1, "{reasons:?}");
        assert_eq!(files(), had + 1, "one file in two places is copied once");
        let view = host.template_view(&clip).unwrap();
        let filled: Vec<bool> = view.slots.iter().map(|place| place.slot.filled).collect();
        assert_eq!(filled, [true, false, true]);
        host.undo().unwrap();
        assert_eq!(host.template_view(&clip).unwrap().unfilled, 3);
        assert!(
            host.fill_template_places(&SegmentId::new("nope"), &picks)
                .is_err()
        );
    }
}
