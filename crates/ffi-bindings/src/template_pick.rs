//! The picks for a template's places, for the phones to hold while the
//! library is open.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use cutlass_ffi::{Micros, SegmentId};

use crate::template::{SlotKind, kind};
use crate::{Editor, EditorError, FfiError, inside, open_home};

/// One place of a template while it is being picked for.
#[derive(Clone, Debug, uniffi::Record)]
pub struct PickPlace {
    pub takes: SlotKind,
    /// The seconds it needs, as its tile says them, such as `3.9s`.
    pub length: String,
    /// Linked places share a number, from 0; nil for a place alone.
    pub link: Option<u32>,
    /// The item in it.
    pub item: Option<String>,
}

/// What tapping an item did.
#[derive(Clone, Debug, PartialEq, Eq, uniffi::Enum)]
pub enum PlaceTap {
    /// It went in this many places: more than one when they are linked.
    Filled { places: u32 },
    /// It went in one place, and places linked to it hold something else:
    /// ask, then `replaceLinked` gives them this item too.
    AskLinked,
    /// Every place is filled and none is chosen, so nothing changed.
    Full,
    /// It does not fit the place, and why.
    Refused { reason: String },
}

/// The file picked for one place.
#[derive(Clone, Debug, uniffi::Record)]
pub struct PlaceFile {
    /// The place's number, from 0, in the order `places` gives them.
    pub place: u32,
    pub path: String,
}

/// A template's places with the picks made so far.
#[derive(uniffi::Object)]
pub struct TemplatePick {
    pick: Mutex<cutlass_ffi::TemplatePick>,
}

impl From<cutlass_ffi::PlaceTap> for PlaceTap {
    fn from(tap: cutlass_ffi::PlaceTap) -> Self {
        match tap {
            cutlass_ffi::PlaceTap::Filled(places) => Self::Filled {
                places: count(places),
            },
            cutlass_ffi::PlaceTap::AskLinked => Self::AskLinked,
            cutlass_ffi::PlaceTap::Full => Self::Full,
            cutlass_ffi::PlaceTap::Refused(reason) => Self::Refused { reason },
        }
    }
}

fn item(id: String, video: bool, length_us: Option<i64>) -> cutlass_ffi::PickItem {
    cutlass_ffi::PickItem {
        id,
        video,
        length: length_us.map(Micros),
    }
}

fn count(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

impl TemplatePick {
    fn with<T>(&self, run: impl FnOnce(&mut cutlass_ffi::TemplatePick) -> T) -> T {
        run(&mut self.pick.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[uniffi::export]
impl TemplatePick {
    /// Nothing picked yet for template `template` in the Cutlass folder at
    /// `root`.
    #[uniffi::constructor]
    pub fn new(root: String, template: String) -> Result<Arc<Self>, EditorError> {
        let home = open_home(&root)?;
        let template = PathBuf::from(template);
        inside(&home.templates(), &template, "template")?;
        let pick = cutlass_ffi::TemplatePick::of_template(&template)
            .map_err(|error| EditorError::from(FfiError::from(error)))?;
        Ok(Arc::new(Self {
            pick: Mutex::new(pick),
        }))
    }

    /// The places, in fill order.
    #[must_use]
    pub fn places(&self) -> Vec<PickPlace> {
        self.with(|pick| {
            pick.places()
                .iter()
                .map(|place| PickPlace {
                    takes: kind(place.takes),
                    length: cutlass_ffi::place_length(place.needs),
                    link: place.link.map(count),
                    item: place.item.as_ref().map(|item| item.id.clone()),
                })
                .collect()
        })
    }

    /// The place the next tap fills, from 0; nil once all are filled.
    #[must_use]
    pub fn current(&self) -> Option<u32> {
        self.with(|pick| pick.current().map(count))
    }

    /// Put the next tap in place `at`, filled or not.
    pub fn choose(&self, at: u32) {
        self.with(|pick| pick.choose(at as usize));
    }

    /// Put the item `id` in the chosen place and the empty places linked
    /// to it. `length_us` is a video's length, nil when it is not known.
    pub fn tap(&self, id: String, video: bool, length_us: Option<i64>) -> PlaceTap {
        let item = item(id, video, length_us);
        self.with(|pick| pick.tap(&item)).into()
    }

    /// `tap` for an item picked where the places are not shown: it goes in
    /// the first empty place that takes it.
    pub fn put_where_it_fits(&self, id: String, video: bool, length_us: Option<i64>) -> PlaceTap {
        let item = item(id, video, length_us);
        self.with(|pick| pick.put_where_it_fits(&item)).into()
    }

    /// How many items fill every place, linked places sharing one.
    #[must_use]
    pub fn separate(&self) -> u32 {
        count(self.with(|pick| pick.separate()))
    }

    /// Give the places linked to the last one filled its item too.
    pub fn replace_linked(&self) {
        self.with(cutlass_ffi::TemplatePick::replace_linked);
    }

    /// Take back the last fill of linked places.
    pub fn undo(&self) {
        self.with(cutlass_ffi::TemplatePick::undo);
    }

    /// Empty place `at` and choose it.
    pub fn take_out(&self, at: u32) {
        self.with(|pick| pick.take_out(at as usize));
    }

    /// In how many places the item `id` is.
    #[must_use]
    pub fn count(&self, id: String) -> u32 {
        count(self.with(|pick| pick.count(&id)))
    }

    /// Whether the chosen place takes a photo, or a video of this length.
    #[must_use]
    pub fn takes(&self, video: bool, length_us: Option<i64>) -> bool {
        self.with(|pick| pick.takes(video, length_us.map(Micros)))
    }
}

#[uniffi::export]
impl Editor {
    /// Put each file in its place of the template clip, and in no other,
    /// as one undo step. A file that cannot be read or does not fit leaves
    /// its place with the sample; the reasons are returned.
    pub fn fill_template_places(
        &self,
        clip_id: String,
        files: Vec<PlaceFile>,
    ) -> Result<Vec<String>, EditorError> {
        let picks: Vec<(usize, PathBuf)> = files
            .into_iter()
            .map(|file| (file.place as usize, PathBuf::from(file.path)))
            .collect();
        self.run(move |host| host.fill_template_places(&SegmentId::new(clip_id), &picks))?
            .map_err(EditorError::from)
    }
}
