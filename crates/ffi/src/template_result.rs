//! A used template on a phone's result screen: each clip on its own, its
//! words and its music, and the edits made to one clip there. Linked clips
//! are shown apart, unlike in the editor's template panel, so one of them
//! can be trimmed, turned down or replaced without the others.

use std::path::{Path, PathBuf};

use cutlass_editor::{MAX_VOLUME, slip_window};
use cutlass_model::{
    Draft, MaterialRef, Micros, Segment, SegmentId, SlotTakes, TemplateSlot, template_clip,
    template_music, template_slots, template_texts,
};
use cutlass_session::Request;

use crate::template::refused;
use crate::{FfiError, PhoneHost, template_pick};

/// The part of its video a clip plays, which can slide along the video.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultTrim {
    pub start: Micros,
    pub length: Micros,
    /// How long the whole video is.
    pub media: Micros,
}

/// One clip of the template.
#[derive(Clone, Debug, PartialEq)]
pub struct ResultClip {
    pub slot: SegmentId,
    pub takes: SlotTakes,
    /// The person's own media is in it, not the sample.
    pub filled: bool,
    /// Linked clips share a number, from 0; `None` for a clip alone.
    pub link: Option<usize>,
    /// The other clips linked to it, by their place from 0.
    pub linked: Vec<usize>,
    /// A clip linked to it holds the person's own media, so replacing this
    /// one must ask about them. Otherwise they are filled with it.
    pub asks: bool,
    /// Where it starts in the project.
    pub start: Micros,
    pub length: Micros,
    /// How much of a video it plays; one shorter than this does not fit.
    pub needs: Micros,
    pub file: Option<PathBuf>,
    /// How loud its video plays; `None` for a still.
    pub volume: Option<f64>,
    /// `None` for a still, or a video with nothing more to show.
    pub trim: Option<ResultTrim>,
}

/// One text of the template a person may change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneTemplateWords {
    pub text: SegmentId,
    pub words: String,
    /// The middle of it in the project, where an animation that brings it
    /// in or out does not hide it.
    pub middle: Micros,
}

/// The music of the template a person may swap.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneTemplateMusic {
    pub name: String,
    pub volume: f64,
}

/// A template clip as the result screen shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct PhoneTemplateResult {
    /// In fill order, the order [`crate::TemplatePick::places`] has.
    pub clips: Vec<ResultClip>,
    pub texts: Vec<PhoneTemplateWords>,
    pub music: Option<PhoneTemplateMusic>,
    /// Clips may be added and taken out.
    pub flexible: bool,
}

fn locate<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == id)
}

/// Where `inside`, a time in the draft template clip `clip` plays, is in
/// the project.
fn in_project(clip: &Segment, inside: Micros) -> Micros {
    let from = clip.source_range.as_ref().map_or(0, |range| range.start.0);
    let speed = if clip.speed.is_finite() && clip.speed > 0.0 {
        clip.speed
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let after = ((inside.0 - from) as f64 / speed).round() as i64;
    Micros(clip.target.start.0.saturating_add(after.max(0)))
}

fn file_name(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn trim_of(inside: &Draft, slot: &SegmentId) -> Option<ResultTrim> {
    let window = slip_window(inside, slot)?;
    let known = window.latest.0 != i64::MAX;
    (known && window.latest.0 > 0).then(|| ResultTrim {
        start: window.from,
        length: window.length,
        media: Micros(window.latest.0 + window.length.0),
    })
}

fn own_slot(inside: &Draft, slot: &SegmentId) -> Result<TemplateSlot, FfiError> {
    template_slots(inside)
        .into_iter()
        .find(|own| &own.segment_id == slot)
        .ok_or_else(|| refused("that is not a clip of the template"))
}

impl PhoneHost {
    /// Template clip `clip` as the result screen shows it, or `None` for
    /// any other clip.
    #[must_use]
    pub fn template_result(&self, clip: &SegmentId) -> Option<PhoneTemplateResult> {
        let (material, inside) = template_clip(self.draft(), clip)?;
        let outer = locate(self.draft(), clip)?;
        let views = self.template_slot_views(clip);
        let slots: Vec<TemplateSlot> = views.iter().map(|view| view.slot.clone()).collect();
        let links = template_pick::links(&slots);
        let clips = views
            .into_iter()
            .enumerate()
            .map(|(at, view)| {
                let link = links[at];
                let linked: Vec<usize> = (0..slots.len())
                    .filter(|other| *other != at && link.is_some() && links[*other] == link)
                    .collect();
                let volume = view.sound.and_then(|_| {
                    locate(inside, &view.slot.segment_id).map(|segment| segment.volume)
                });
                ResultClip {
                    asks: linked.iter().any(|other| slots[*other].filled),
                    link,
                    linked,
                    start: in_project(outer, view.slot.start),
                    trim: trim_of(inside, &view.slot.segment_id),
                    volume,
                    file: view.file,
                    takes: view.slot.takes,
                    filled: view.slot.filled,
                    length: view.slot.length,
                    needs: view.slot.needs,
                    slot: view.slot.segment_id,
                }
            })
            .collect();
        let texts = template_texts(inside)
            .into_iter()
            .filter_map(|text| {
                let segment = locate(inside, &text)?;
                let words = match inside.materials.get(segment.material_id.as_str()) {
                    Some(MaterialRef::Text(text)) => text.words().unwrap_or_default().into_owned(),
                    _ => String::new(),
                };
                Some(PhoneTemplateWords {
                    middle: in_project(
                        outer,
                        Micros(segment.target.start.0 + segment.target.duration.0 / 2),
                    ),
                    words,
                    text,
                })
            })
            .collect();
        let music = template_music(inside).and_then(|music| {
            let segment = locate(inside, &music)?;
            let name = match inside.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Audio(audio)) => audio
                    .name()
                    .map_or_else(|| file_name(&audio.path), str::to_owned),
                _ => String::new(),
            };
            Some(PhoneTemplateMusic {
                name,
                volume: segment.volume,
            })
        });
        Some(PhoneTemplateResult {
            clips,
            texts,
            music,
            flexible: material.template_rules.flexible,
        })
    }

    /// The person went on from the template to the timeline: the project
    /// opens there from now on. Not an undo step.
    pub fn set_on_timeline(&mut self) -> Result<(), FfiError> {
        self.project.set_on_timeline();
        self.save()
    }

    /// How loud the video in clip `slot` of template clip `clip` plays: 1
    /// is as it was recorded. Clips linked to it keep theirs. One undo step.
    pub fn set_result_volume(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        volume: f64,
    ) -> Result<(), FfiError> {
        let (_, inside) =
            template_clip(self.draft(), clip).ok_or_else(|| refused("that is not a template"))?;
        let slot = own_slot(inside, slot)?;
        if !volume.is_finite() {
            return Err(refused("that is not a volume"));
        }
        self.inside_edit(
            clip,
            &[Request::SetVolume {
                segment_id: slot.segment_id,
                volume: volume.clamp(0.0, MAX_VOLUME),
            }],
        )
    }

    /// Play the video in clip `slot` of template clip `clip` from `start`,
    /// held so the clip stays inside its video. The clip keeps its place
    /// and length, and clips linked to it keep their part. One undo step;
    /// the same start records nothing.
    pub fn trim_result(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        start: Micros,
    ) -> Result<(), FfiError> {
        let (_, inside) =
            template_clip(self.draft(), clip).ok_or_else(|| refused("that is not a template"))?;
        let slot = own_slot(inside, slot)?;
        let trim = trim_of(inside, &slot.segment_id)
            .ok_or_else(|| refused("that clip has no more video to show"))?;
        let latest = trim.media.0 - trim.length.0;
        let start = Micros(start.0.clamp(0, latest.max(0)));
        if start == trim.start {
            return Ok(());
        }
        self.inside_edit(
            clip,
            &[Request::Slip {
                segment_id: slot.segment_id,
                source_start: start,
            }],
        )
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Micros, SegmentId, TemplateMark};
    use cutlass_session::Request;

    use super::ResultTrim;
    use crate::tests::{Roots, Temp, fixture};
    use crate::{PhoneHost, Probed};

    /// A project made from a template of three 4 s videos cut to 1 s each,
    /// the first and last linked.
    fn used(temp: &Temp) -> PhoneHost {
        let roots = Roots::new(temp);
        let mut host = roots.create();
        for _ in 0..3 {
            let video = Probed::Video {
                meta: cutlass_model::MetaType::Video,
                width: 16,
                height: 16,
                duration: 4_000_000,
                has_audio: true,
            };
            let id = host.import_probed(&fixture("pattern.png"), video).unwrap();
            host.append(&id).unwrap();
        }
        let clips: Vec<SegmentId> = host.draft().tracks[0]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect();
        for (at, clip) in clips.iter().enumerate().rev() {
            let end = host.draft().tracks[0].segments[at].target.start.0 + 1_000_000;
            host.apply(
                host.revision(),
                &[
                    Request::Trim {
                        segment_id: clip.clone(),
                        edge: cutlass_session::TrimEdge::End,
                        time: Micros(end),
                    },
                    Request::SetTemplateMark {
                        segment_id: clip.clone(),
                        mark: Some(TemplateMark::Slot {
                            takes: cutlass_model::SlotTakes::Either,
                            filled: false,
                            group: u32::from(at != 1),
                            fit: cutlass_model::SlotFit::Fill,
                            muted: false,
                            cover: None,
                            shape: None,
                        }),
                    },
                ],
            )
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
        let used = crate::use_template(&template, &temp.path.join("projects")).unwrap();
        let (bundle, cache) = (temp.path.join("bundle"), temp.path.join("cache"));
        PhoneHost::open(&used, &bundle, &cache, 0).unwrap()
    }

    #[test]
    fn linked_clips_are_shown_apart_and_ask_once_one_is_filled() {
        let temp = Temp::new();
        let mut host = used(&temp);
        let clip = SegmentId::new("template-clip-1");
        let result = host.template_result(&clip).unwrap();
        assert_eq!(result.clips.len(), 3);
        assert_eq!(result.clips[0].linked, [2]);
        assert_eq!(result.clips[0].link, Some(0));
        assert!(result.clips[1].linked.is_empty() && result.clips[1].link.is_none());
        assert!(!result.clips[0].asks);
        assert!(
            result
                .clips
                .windows(2)
                .all(|two| two[0].start < two[1].start)
        );
        assert!(result.music.is_none() && result.texts.is_empty());

        let reasons = host
            .fill_template_places(&clip, &[(2, fixture("pattern.jpg"))])
            .unwrap();
        assert!(reasons.is_empty(), "{reasons:?}");
        let result = host.template_result(&clip).unwrap();
        assert!(result.clips[0].asks && !result.clips[0].filled);
        assert!(!result.clips[2].asks && result.clips[2].filled);
        // A photo has no sound to turn down and no video to slide.
        assert_eq!(result.clips[2].volume, None);
        assert_eq!(result.clips[2].trim, None);
        let slot = result.clips[2].slot.clone();
        assert!(host.trim_result(&clip, &slot, Micros(0)).is_err());
        assert!(host.template_poster(&clip, &slot, 8).is_some());
        assert!(host.template_result(&SegmentId::new("nope")).is_none());
    }

    #[test]
    fn a_clip_can_be_replaced_again_and_again() {
        let temp = Temp::new();
        let mut host = used(&temp);
        let clip = SegmentId::new("template-clip-1");
        let file = |host: &PhoneHost, at: usize| {
            let result = host.template_result(&clip).unwrap();
            result.clips[at].file.clone().unwrap()
        };
        let photos = [(0, fixture("pattern.jpg")), (1, fixture("pattern.png"))];
        for picks in [&photos[..], &photos[..1], &photos[..], &photos[1..]] {
            let before = [file(&host, 0), file(&host, 1)];
            assert!(host.fill_template_places(&clip, picks).unwrap().is_empty());
            for (at, _) in picks {
                assert_ne!(file(&host, *at), before[*at]);
            }
        }
        let slot = host.template_result(&clip).unwrap().clips[0].slot.clone();
        for _ in 0..2 {
            host.fill_template_slot(&clip, &slot, &fixture("pattern.jpg"))
                .unwrap();
        }
    }

    #[test]
    fn one_clip_is_trimmed_and_turned_down_without_those_linked_to_it() {
        let temp = Temp::new();
        let mut host = used(&temp);
        let clip = SegmentId::new("template-clip-1");
        let before = host.template_result(&clip).unwrap();
        let slot = before.clips[0].slot.clone();
        assert_eq!(
            before.clips[0].trim,
            Some(ResultTrim {
                start: Micros(0),
                length: Micros(1_000_000),
                media: Micros(4_000_000),
            })
        );
        host.trim_result(&clip, &slot, Micros(9_000_000)).unwrap();
        host.set_result_volume(&clip, &slot, 0.5).unwrap();
        let after = host.template_result(&clip).unwrap();
        assert_eq!(after.clips[0].trim.unwrap().start, Micros(3_000_000));
        assert_eq!(after.clips[0].volume, Some(0.5));
        assert_eq!(after.clips[0].start, before.clips[0].start);
        assert_eq!(after.clips[0].length, before.clips[0].length);
        assert_eq!(after.clips[1..], before.clips[1..]);

        // The same start again is no undo step.
        host.trim_result(&clip, &slot, Micros(3_000_000)).unwrap();
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.template_result(&clip).unwrap(), before);
        let gone = SegmentId::new("gone");
        assert!(host.set_result_volume(&clip, &gone, 1.0).is_err());
        assert!(host.set_result_volume(&clip, &slot, f64::NAN).is_err());
        assert!(host.trim_result(&gone, &slot, Micros(0)).is_err());
    }

    #[test]
    fn a_project_opens_as_its_template_until_its_timeline_is_opened() {
        let temp = Temp::new();
        let mut host = used(&temp);
        let projects = temp.path.join("projects");
        let as_template = || crate::list_projects(&projects)[0].as_template;
        assert!(as_template());
        // Its own clips do not make it a timeline.
        let clip = SegmentId::new("template-clip-1");
        host.fill_template_places(&clip, &[(0, fixture("pattern.jpg"))])
            .unwrap();
        host.save().unwrap();
        assert!(as_template());

        host.set_on_timeline().unwrap();
        assert!(!as_template());
        // Later saves, and a copy of the project, keep it.
        host.set_linkage_enabled(false).unwrap();
        assert!(!as_template());
        let root = host.root().to_path_buf();
        drop(host);
        crate::duplicate_project(&root).unwrap();
        let listed = crate::list_projects(&projects);
        assert_eq!(listed.len(), 2);
        assert!(listed.iter().all(|project| !project.as_template));
    }

    #[test]
    fn a_project_with_more_than_its_template_opens_on_the_timeline() {
        let temp = Temp::new();
        let mut host = used(&temp);
        let photo = Probed::Video {
            meta: cutlass_model::MetaType::Photo,
            width: 16,
            height: 16,
            duration: 3_000_000,
            has_audio: false,
        };
        let photo = host.import_probed(&fixture("pattern.png"), photo).unwrap();
        host.append(&photo).unwrap();
        host.save().unwrap();
        assert!(!crate::list_projects(&temp.path.join("projects"))[0].as_template);
        // Nor does a project that was never made from one.
        assert!(!crate::list_projects(&temp.path)[0].as_template);
    }

    /// Every file under `folder` with its bytes, by path.
    fn files(folder: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut found = Vec::new();
        for entry in std::fs::read_dir(folder).unwrap().flatten() {
            if entry.path().is_dir() {
                found.extend(files(&entry.path()));
            } else {
                found.push((entry.path(), std::fs::read(entry.path()).unwrap()));
            }
        }
        found.sort();
        found
    }

    #[test]
    fn looking_at_a_template_plays_it_and_leaves_its_folder_alone() {
        let temp = Temp::new();
        drop(used(&temp));
        let template = temp.path.join("templates").join("Mine");
        let (bundle, cache) = (temp.path.join("bundle"), temp.path.join("cache"));
        let listed = &crate::list_templates(&temp.path.join("templates"))[0];
        assert_eq!((listed.slots, listed.clips), (2, 3), "linked clips count");

        // Also without the files an ordinary open would write back.
        for part in ["", "project.json", "Timelines"] {
            let gone = template.join(part);
            if gone.is_file() {
                std::fs::remove_file(gone).unwrap();
            } else if !part.is_empty() {
                std::fs::remove_dir_all(gone).unwrap();
            }
            let before = files(&template);
            let mut host = PhoneHost::look_at_template(&template, &bundle, &cache, 0).unwrap();
            assert_eq!(host.draft().tracks[0].segments.len(), 3);
            assert_eq!(host.draft().duration, listed.duration);
            host.frame(Micros(500_000)).unwrap();
            assert!(host.save().is_err());
            assert!(host.save_soon().is_err());
            drop(host);
            assert_eq!(files(&template), before, "{part}");
        }
    }

    #[test]
    fn a_project_is_not_looked_at_as_a_template() {
        let temp = Temp::new();
        drop(used(&temp));
        let (bundle, cache) = (temp.path.join("bundle"), temp.path.join("cache"));
        let project = temp.path.join("project");
        assert!(PhoneHost::look_at_template(&project, &bundle, &cache, 0).is_err());
    }
}
