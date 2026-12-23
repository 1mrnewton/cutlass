//! Making a template from the open project: which clips a person fills,
//! which of them are linked, which texts and which sound they may change,
//! and saving it. The phones draw the lists; what a tap does to the marks
//! is decided here, so iPhone and Android agree.

use std::path::{Path, PathBuf};

use cutlass_model::{
    Draft, MaterialRef, MaterialVideo, Medium, Micros, Segment, SegmentId, SlotFit, SlotTakes,
    TemplateMark, TrackAttribute, template_slots,
};
use cutlass_session::Request;
use cutlass_store::TemplateSave;

use crate::template::refused;
use crate::{FfiError, PhoneHost, clip, template_pick};

/// A photo or video clip of the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MakeClip {
    pub clip: SegmentId,
    /// The person using the template puts their own media here.
    pub replaceable: bool,
    /// Linked clips share a number, from 0; `None` for a clip alone.
    pub link: Option<usize>,
    /// The other clips linked to it, by their place from 0.
    pub linked: Vec<usize>,
    pub start: Micros,
    pub length: Micros,
}

/// A text clip of the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MakeText {
    pub clip: SegmentId,
    pub words: String,
    /// The person using the template may change its words.
    pub editable: bool,
    /// The middle of it, where an animation does not hide it.
    pub middle: Micros,
}

/// A sound clip of the project.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MakeSound {
    pub clip: SegmentId,
    pub name: String,
    /// The person using the template may swap it: one sound at most.
    pub swappable: bool,
    pub start: Micros,
    pub length: Micros,
}

/// What of the open project a template can let a person change. Each list
/// is by start time, then by row.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PhoneTemplateMaking {
    pub clips: Vec<MakeClip>,
    pub texts: Vec<MakeText>,
    pub sounds: Vec<MakeSound>,
}

/// The clips of `draft` with their rows, by start time and then by row.
fn in_order(draft: &Draft) -> Vec<&Segment> {
    let mut found: Vec<(usize, &Segment)> = draft
        .tracks
        .iter()
        .enumerate()
        .flat_map(|(row, track)| track.segments.iter().map(move |segment| (row, segment)))
        .collect();
    found.sort_by_key(|(row, segment)| (segment.target.start.0, *row));
    found.into_iter().map(|(_, segment)| segment).collect()
}

/// The photo and video clips a template can ask for. A sticker or a 3D
/// model is part of the design, unless it was marked already.
fn pictures(draft: &Draft) -> Vec<(&Segment, &MaterialVideo)> {
    in_order(draft)
        .into_iter()
        .filter_map(|segment| {
            let MaterialRef::Video(video) = draft.materials.get(segment.material_id.as_str())?
            else {
                return None;
            };
            let marked = matches!(segment.template_mark, Some(TemplateMark::Slot { .. }));
            let made = matches!(Medium::of(video), Medium::Sticker | Medium::Model);
            (marked || !made).then_some((segment, video))
        })
        .collect()
}

const fn group_of(segment: &Segment) -> Option<u32> {
    match segment.template_mark {
        Some(TemplateMark::Slot { group, .. }) => Some(group),
        _ => None,
    }
}

/// Whether two clips show the same thing: the same photo, or parts of one
/// video that have some of it in common. Two scenes cut from one long
/// video do not.
fn alike(one: (&Segment, &MaterialVideo), other: (&Segment, &MaterialVideo)) -> bool {
    if one.1.path != other.1.path {
        return false;
    }
    if Medium::of(one.1) != Medium::Video {
        return true;
    }
    match (&one.0.source_range, &other.0.source_range) {
        (Some(one), Some(other)) => {
            one.start.0 < other.start.0.saturating_add(other.duration.0)
                && other.start.0 < one.start.0.saturating_add(one.duration.0)
        }
        _ => true,
    }
}

/// The groups of the replaceable clips while they are changed: `None` for
/// a clip that is not replaceable, 0 for one that is, on its own.
struct Groups<'a> {
    clips: Vec<(&'a Segment, &'a MaterialVideo)>,
    groups: Vec<Option<u32>>,
}

impl<'a> Groups<'a> {
    fn of(draft: &'a Draft) -> Self {
        let clips = pictures(draft);
        let groups = clips.iter().map(|(segment, _)| group_of(segment)).collect();
        Self { clips, groups }
    }

    fn at(&self, clip: &SegmentId) -> Result<usize, FfiError> {
        self.clips
            .iter()
            .position(|(segment, _)| &segment.id == clip)
            .ok_or_else(|| refused("that is not a photo or video of the project"))
    }

    fn fresh(&self) -> u32 {
        let used = self.groups.iter().flatten().max();
        used.map_or(1, |group| group.saturating_add(1))
    }

    /// Make clip `at` replaceable, linked to a replaceable clip that shows
    /// the same thing: whoever uses the template then picks once for both.
    fn turn_on(&mut self, at: usize) {
        if self.groups[at].is_some() {
            return;
        }
        let like = (0..self.clips.len()).find(|other| {
            *other != at
                && self.groups[*other].is_some()
                && alike(self.clips[at], self.clips[*other])
        });
        let group = match like {
            None => 0,
            Some(other) => match self.groups[other] {
                Some(group) if group > 0 => group,
                _ => {
                    let group = self.fresh();
                    self.groups[other] = Some(group);
                    group
                }
            },
        };
        self.groups[at] = Some(group);
    }

    /// The edits that bring the project's marks to these groups. A group
    /// with one clip left is no group.
    fn requests(mut self) -> Vec<Request> {
        for at in 0..self.groups.len() {
            let alone = self.groups[at].is_some_and(|group| {
                let mates = self.groups.iter().filter(|other| **other == Some(group));
                group > 0 && mates.count() == 1
            });
            if alone {
                self.groups[at] = Some(0);
            }
        }
        self.clips
            .iter()
            .zip(&self.groups)
            .filter(|((segment, _), group)| group_of(segment) != **group)
            .map(|((segment, video), group)| Request::SetTemplateMark {
                segment_id: segment.id.clone(),
                mark: group.map(|group| in_group(segment.template_mark, video, group)),
            })
            .collect()
    }
}

/// The mark of a replaceable clip in `group`, keeping the rest of `mark`
/// when it was one already.
fn in_group(mark: Option<TemplateMark>, video: &MaterialVideo, group: u32) -> TemplateMark {
    match mark {
        Some(TemplateMark::Slot {
            takes,
            filled,
            fit,
            muted,
            cover,
            shape,
            ..
        }) => TemplateMark::Slot {
            takes,
            filled,
            group,
            fit,
            muted,
            cover,
            shape,
        },
        _ => TemplateMark::Slot {
            takes: SlotTakes::default_for(Medium::of(video)),
            filled: false,
            group,
            fit: SlotFit::default(),
            muted: false,
            cover: None,
            shape: None,
        },
    }
}

impl PhoneHost {
    /// What of the open project a template can let a person change.
    #[must_use]
    pub fn template_making(&self) -> PhoneTemplateMaking {
        let draft = self.draft();
        let slots = template_slots(draft);
        let links = template_pick::links(&slots);
        let link_of = |clip: &SegmentId| {
            let at = slots.iter().position(|slot| &slot.segment_id == clip)?;
            links[at]
        };
        let mut making = PhoneTemplateMaking::default();
        let clips = pictures(draft);
        let shared: Vec<Option<usize>> = clips
            .iter()
            .map(|(segment, _)| link_of(&segment.id))
            .collect();
        for (at, (segment, _)) in clips.iter().enumerate() {
            let link = shared[at];
            making.clips.push(MakeClip {
                clip: segment.id.clone(),
                replaceable: group_of(segment).is_some(),
                link,
                linked: (0..clips.len())
                    .filter(|other| *other != at && link.is_some() && shared[*other] == link)
                    .collect(),
                start: segment.target.start,
                length: segment.target.duration,
            });
        }
        for segment in in_order(draft) {
            match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => making.texts.push(MakeText {
                    clip: segment.id.clone(),
                    words: text.words().unwrap_or_default().into_owned(),
                    editable: segment.template_mark == Some(TemplateMark::Text),
                    middle: Micros(segment.target.start.0 + segment.target.duration.0 / 2),
                }),
                Some(MaterialRef::Audio(audio)) => making.sounds.push(MakeSound {
                    clip: segment.id.clone(),
                    name: audio.name().map_or_else(
                        || {
                            Path::new(&audio.path)
                                .file_stem()
                                .map(|name| name.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        },
                        str::to_owned,
                    ),
                    swappable: segment.template_mark == Some(TemplateMark::Music),
                    start: segment.target.start,
                    length: segment.target.duration,
                }),
                _ => {}
            }
        }
        making
    }

    /// The picture of photo or video clip `clip` as it starts, no more
    /// than `side` pixels on its long side.
    #[must_use]
    pub fn making_poster(&self, clip: &SegmentId, side: u32) -> Option<crate::preview::Picture> {
        let (segment, _) = clip::locate(self.draft(), clip)?;
        let MaterialRef::Video(video) = self.draft().materials.get(segment.material_id.as_str())?
        else {
            return None;
        };
        let at = match (&segment.source_range, Medium::of(video)) {
            (Some(range), Medium::Video) => range.start,
            _ => Micros(0),
        };
        let file = self.media_file(&video.path).ok()?;
        let (width, height, rgba) =
            cutlass_eval::media_poster(self.preview.readers(), &file, at, side)?;
        Some(crate::preview::Picture {
            width,
            height,
            rgba,
        })
    }

    /// Let the person using the template replace clip `clip`, or not. A
    /// clip turned on is linked to one that is on already and shows the
    /// same thing. One undo step.
    pub fn set_replaceable(&mut self, clip: &SegmentId, on: bool) -> Result<(), FfiError> {
        let mut groups = Groups::of(self.draft());
        let at = groups.at(clip)?;
        if on {
            groups.turn_on(at);
        } else {
            groups.groups[at] = None;
        }
        self.regroup(groups.requests())
    }

    /// [`Self::set_replaceable`] for every clip on a row that is not
    /// locked. One undo step.
    pub fn set_all_replaceable(&mut self, on: bool) -> Result<(), FfiError> {
        let draft = self.draft();
        let mut groups = Groups::of(draft);
        let locked: Vec<bool> = groups
            .clips
            .iter()
            .map(|(segment, _)| {
                clip::locate(draft, &segment.id)
                    .is_some_and(|(_, track)| track.attribute.contains(TrackAttribute::LOCK))
            })
            .collect();
        for (at, _) in locked.iter().enumerate().filter(|(_, locked)| !**locked) {
            if on {
                groups.turn_on(at);
            } else {
                groups.groups[at] = None;
            }
        }
        self.regroup(groups.requests())
    }

    /// Link `clips`, so one photo or video fills them all, and make those
    /// that are not replaceable so. Each leaves the clips it was linked to
    /// before. One undo step.
    pub fn link_replaceable(&mut self, clips: &[SegmentId]) -> Result<(), FfiError> {
        let mut groups = Groups::of(self.draft());
        let mut places = clips
            .iter()
            .map(|clip| groups.at(clip))
            .collect::<Result<Vec<_>, _>>()?;
        places.sort_unstable();
        places.dedup();
        if places.len() < 2 {
            return Err(refused("pick two clips or more to link"));
        }
        let group = groups.fresh();
        for at in places {
            groups.groups[at] = Some(group);
        }
        self.regroup(groups.requests())
    }

    /// Take each of `clips` out of the clips it is linked to. They stay
    /// replaceable. One undo step.
    pub fn unlink_replaceable(&mut self, clips: &[SegmentId]) -> Result<(), FfiError> {
        let mut groups = Groups::of(self.draft());
        for clip in clips {
            let at = groups.at(clip)?;
            if groups.groups[at].is_some() {
                groups.groups[at] = Some(0);
            }
        }
        self.regroup(groups.requests())
    }

    fn regroup(&mut self, requests: Vec<Request>) -> Result<(), FfiError> {
        if requests.is_empty() {
            return Ok(());
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Save the open project, then save it as a template under `root` as
    /// `save` says, and return the template's folder.
    pub fn save_template(&mut self, root: &Path, save: &TemplateSave) -> Result<PathBuf, FfiError> {
        self.pause();
        self.save()?;
        self.settle()?;
        Ok(cutlass_store::save_as_template_with(
            self.root(),
            root,
            save,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Micros, SegmentId, TemplateRules, template_slots};
    use cutlass_session::Request;
    use cutlass_store::TemplateSave;

    use crate::tests::{Roots, Temp, fixture, still};
    use crate::{PhoneHost, PhoneTemplateMark, Probed};

    fn ids(host: &PhoneHost) -> Vec<SegmentId> {
        let making = host.template_making();
        making.clips.into_iter().map(|clip| clip.clip).collect()
    }

    fn on(host: &PhoneHost) -> Vec<bool> {
        let making = host.template_making();
        making.clips.iter().map(|clip| clip.replaceable).collect()
    }

    fn links(host: &PhoneHost) -> Vec<Option<usize>> {
        let making = host.template_making();
        making.clips.iter().map(|clip| clip.link).collect()
    }

    /// A project of photo A, photo B, photo A again and photo C.
    fn photos(temp: &Temp) -> PhoneHost {
        let mut host = Roots::new(temp).create();
        let mut add = |file: &str| {
            host.import_probed(&fixture(file), still(1_000_000))
                .unwrap()
        };
        let [a, b, c] = ["pattern.png", "pattern.jpg", "pattern.png"].map(&mut add);
        for id in [&a, &b, &a, &c] {
            host.append(id).unwrap();
        }
        host
    }

    #[test]
    fn a_clip_used_twice_is_linked_only_once_both_are_replaceable() {
        let temp = Temp::new();
        let mut host = photos(&temp);
        let clips = ids(&host);
        assert_eq!(on(&host), [false; 4]);

        // One of the two alone: the other stays part of the design.
        host.set_replaceable(&clips[0], true).unwrap();
        assert_eq!(on(&host), [true, false, false, false]);
        assert_eq!(links(&host), [None; 4]);

        host.set_replaceable(&clips[1], true).unwrap();
        host.set_replaceable(&clips[2], true).unwrap();
        assert_eq!(links(&host), [Some(0), None, Some(0), None]);
        assert_eq!(host.template_making().clips[0].linked, [2]);

        // Taking one off leaves the other on its own, in one undo step.
        host.set_replaceable(&clips[0], false).unwrap();
        assert_eq!(on(&host), [false, true, true, false]);
        assert_eq!(links(&host), [None; 4]);
        assert!(template_slots(host.draft()).iter().all(|s| s.group == 0));
        host.undo().unwrap();
        assert_eq!(links(&host), [Some(0), None, Some(0), None]);
    }

    #[test]
    fn clips_are_linked_and_unlinked_by_hand() {
        let temp = Temp::new();
        let mut host = photos(&temp);
        let clips = ids(&host);
        host.set_all_replaceable(true).unwrap();
        assert_eq!(on(&host), [true; 4]);
        assert_eq!(links(&host), [Some(0), None, Some(0), None]);

        // The first leaves the third for the second.
        host.link_replaceable(&[clips[1].clone(), clips[0].clone()])
            .unwrap();
        assert_eq!(links(&host), [Some(0), Some(0), None, None]);
        host.link_replaceable(&[clips[2].clone(), clips[3].clone()])
            .unwrap();
        assert_eq!(links(&host), [Some(0), Some(0), Some(1), Some(1)]);
        host.unlink_replaceable(&clips[1..2]).unwrap();
        assert_eq!(on(&host), [true; 4]);
        assert_eq!(links(&host), [None, None, Some(0), Some(0)]);
        host.unlink_replaceable(&clips[1..]).unwrap();
        assert_eq!(links(&host), [None; 4]);

        // Linking marks a clip that was not replaceable.
        host.set_all_replaceable(false).unwrap();
        assert_eq!(on(&host), [false; 4]);
        host.link_replaceable(&[clips[0].clone(), clips[3].clone()])
            .unwrap();
        assert_eq!(on(&host), [true, false, false, true]);

        let same = [clips[0].clone(), clips[0].clone()];
        assert!(host.link_replaceable(&same).is_err());
        assert!(host.set_replaceable(&SegmentId::new("gone"), true).is_err());
        let before = host.revision();
        host.set_replaceable(&clips[0], true).unwrap();
        assert_eq!(host.revision(), before, "already on: nothing to undo");
    }

    #[test]
    fn scenes_cut_from_one_video_are_linked_only_when_they_share_a_part() {
        let temp = Temp::new();
        let mut host = Roots::new(&temp).create();
        let video = Probed::Video {
            meta: cutlass_model::MetaType::Video,
            width: 16,
            height: 16,
            duration: 4_000_000,
            has_audio: true,
        };
        let id = host.import_probed(&fixture("pattern.png"), video).unwrap();
        host.append(&id).unwrap();
        host.append(&id).unwrap();
        // The first is cut in two scenes; the second plays all of it.
        let first = ids(&host)[0].clone();
        host.apply(
            host.revision(),
            &[Request::Split {
                segment_id: first,
                at: Micros(2_000_000),
                right_id: SegmentId::new("right"),
            }],
        )
        .unwrap();
        let clips = ids(&host);
        assert_eq!(clips.len(), 3);
        host.set_replaceable(&clips[0], true).unwrap();
        host.set_replaceable(&clips[1], true).unwrap();
        assert_eq!(links(&host), [None; 3]);
        host.set_replaceable(&clips[2], true).unwrap();
        assert_eq!(links(&host), [Some(0), None, Some(0)]);
        assert!(host.making_poster(&SegmentId::new("gone"), 8).is_none());
    }

    #[test]
    fn a_project_is_saved_with_its_marks_its_cover_and_its_rules() {
        let temp = Temp::new();
        let mut host = photos(&temp);
        let templates = temp.path.join("templates");
        let save = TemplateSave {
            name: "Trip".to_owned(),
            rules: TemplateRules {
                flexible: true,
                ..TemplateRules::default()
            },
            sound: Some(false),
            cover: Micros(1_500_000),
            ..TemplateSave::default()
        };
        assert!(host.save_template(&templates, &save).is_err(), "no clips");
        assert!(crate::list_templates(&templates).is_empty());

        let text = host.add_text("Hello", "", Micros(0)).unwrap();
        host.set_template_mark(&text, PhoneTemplateMark::Text)
            .unwrap();
        host.set_all_replaceable(true).unwrap();
        let making = host.template_making();
        assert_eq!(making.texts.len(), 1);
        assert_eq!(making.texts[0].words, "Hello");
        assert!(making.texts[0].editable && making.sounds.is_empty());
        let poster = host.making_poster(&making.clips[0].clip, 8).unwrap();
        assert_eq!(poster.width.max(poster.height), 8);

        // Nothing was saved by hand: the template holds what is on screen.
        let folder = host.save_template(&templates, &save).unwrap();
        let listed = crate::listed_template(&folder).unwrap();
        assert_eq!(listed.name, "Trip");
        assert_eq!((listed.slots, listed.clips), (3, 4));
        assert_eq!(listed.cover, Micros(1_500_000));
        assert_eq!(listed.summary.texts, 1);
    }
}
