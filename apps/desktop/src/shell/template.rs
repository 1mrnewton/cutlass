//! Project templates on the desktop: marking clips, saving the open
//! project as a template, and using one.
//!
//! A template in use is one closed clip. It is never opened like a
//! compound clip: its slots, texts and music are reached through the
//! clip, and each change is stored back on it as one undo step.

use std::path::{Path, PathBuf};

use cutlass_editor::{
    Append, AppendLane, DropGesture, DropOutcome, MediaPlace, Pointer, SlotFraming,
    TEMPLATE_CARD_PREFIX, TemplateFill, append_placement, drop_gesture, slot_framing,
    slot_framing_request, slot_sound_requests, template_add_place_requests,
    template_clip_fill_requests, template_clip_requests, template_inside_requests,
    template_remove_place_requests,
};
use cutlass_model::{
    Draft, MaterialAudio, MaterialRef, MaterialVideo, Medium, Micros, SegmentId, TemplateMark,
    TemplateSlot, TrackId, TrackType, template_clip, template_music, template_places,
    template_slots, template_texts, template_unfilled,
};
use cutlass_session::{ImportedMedium, Request};
use cutlass_store::ListedTemplate;

use super::{Shell, ShellError, locate, place_in_project, probe};

/// One editable text of a template, with its words now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateText {
    pub segment_id: SegmentId,
    pub words: String,
}

/// One place of a template clip a person fills: a slot, or a group of
/// slots filled together, shown as its first slot.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotView {
    pub slot: TemplateSlot,
    /// How many slots this place fills: 1, or its group's size.
    pub slots: usize,
    /// The media in the slot: the sample, or what the person put there.
    pub file: Option<PathBuf>,
    /// The material in the slot, for its thumbnail.
    pub material_id: String,
    /// The time in its file of the frame that stands for it: the cover
    /// the author chose while it holds its sample, else its first frame.
    pub poster_at: Micros,
    /// Where its crop sits, for a filled slot that fills its box.
    pub framing: Option<SlotFraming>,
    /// Whether its video plays its sound; `None` for a still or sticker.
    pub sound: Option<bool>,
}

/// A template clip on the timeline, as the window shows it.
#[derive(Clone, Debug, PartialEq)]
pub struct TemplateClip {
    pub segment_id: SegmentId,
    pub name: String,
    pub slots: Vec<SlotView>,
    /// How many slots still hold their sample.
    pub unfilled: usize,
    pub texts: Vec<TemplateText>,
    /// The music the person may swap, with its volume, if one is marked.
    pub music: Option<(SegmentId, f64)>,
    /// Whether its author lets people add and remove its clips.
    pub flexible: bool,
}

/// A file the window should ask the person for: media for the slot
/// `slot` of the template clip `clip`, or a sound for its music.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateAsk {
    pub clip: SegmentId,
    pub slot: Option<SegmentId>,
}

/// The template folder a shelf card names.
fn card_folder(card_id: &str) -> Result<PathBuf, ShellError> {
    card_id
        .strip_prefix(TEMPLATE_CARD_PREFIX)
        .filter(|folder| !folder.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| ShellError::Unavailable("that is not a template".to_owned()))
}

/// The shelf card for the template at `folder`.
#[must_use]
pub fn template_card_id(folder: &Path) -> String {
    format!("{TEMPLATE_CARD_PREFIX}{}", folder.to_string_lossy())
}

/// How long the template a shelf card names plays.
pub(super) fn card_length(card_id: &str) -> Option<Micros> {
    let folder = card_folder(card_id).ok()?;
    cutlass_store::listed_template(&folder).map(|listed| listed.duration)
}

fn words_of(draft: &Draft, segment_id: &SegmentId) -> String {
    locate(draft, segment_id)
        .and_then(
            |(segment, _)| match draft.materials.get(segment.material_id.as_str()) {
                Some(MaterialRef::Text(text)) => {
                    Some(text.words().unwrap_or_default().into_owned())
                }
                _ => None,
            },
        )
        .unwrap_or_default()
}

impl Shell {
    /// The selected clip's template mark.
    #[must_use]
    pub fn template_mark(&self) -> Option<TemplateMark> {
        self.selected_segment()?.template_mark
    }

    /// Mark the selected clip as a template slot, editable text or the
    /// music, or take its mark off. One undo step.
    pub fn set_template_mark(&mut self, mark: Option<TemplateMark>) -> Result<(), ShellError> {
        let Some(segment_id) = self.selected().cloned() else {
            return Err(if self.session.is_none() {
                ShellError::NoProject
            } else {
                ShellError::Unavailable("nothing is selected".to_owned())
            });
        };
        self.refuse_locked(&segment_id)?;
        self.apply(Request::SetTemplateMark { segment_id, mark })
    }

    /// Make the frame under the playhead the selected slot's cover. One
    /// undo step.
    pub fn set_slot_cover_here(&mut self) -> Result<(), ShellError> {
        let segment = self
            .selected_segment()
            .ok_or_else(|| ShellError::Unavailable("nothing is selected".to_owned()))?;
        let Some(mark @ TemplateMark::Slot { .. }) = segment.template_mark else {
            return Err(ShellError::Unavailable(
                "the clip is not a template slot".to_owned(),
            ));
        };
        let (start, length) = (segment.target.start.0, segment.target.duration.0);
        let at = self.playhead.0 - start;
        if !(0..length).contains(&at) {
            return Err(ShellError::Unavailable(
                "move the playhead onto the clip".to_owned(),
            ));
        }
        let TemplateMark::Slot {
            takes,
            filled,
            group,
            fit,
            muted,
            shape,
            ..
        } = mark
        else {
            return Ok(());
        };
        self.set_template_mark(Some(TemplateMark::Slot {
            takes,
            filled,
            group,
            fit,
            muted,
            cover: Some(Micros(at)),
            shape,
        }))
    }

    /// The open project's own slots: what saving it as a template offers.
    #[must_use]
    pub fn template_slots(&self) -> Vec<TemplateSlot> {
        self.draft().map(template_slots).unwrap_or_default()
    }

    /// The templates the user saved, newest first.
    #[must_use]
    pub fn list_templates(root: &Path) -> Vec<ListedTemplate> {
        cutlass_store::list_templates(root)
    }

    /// Save the open project, then save it as a template named `name`
    /// under `category` in `root`, and return the template's folder.
    pub fn save_as_template(
        &mut self,
        root: &Path,
        name: &str,
        category: &str,
    ) -> Result<PathBuf, ShellError> {
        self.save_as_template_with(
            root,
            &cutlass_store::TemplateSave {
                name: name.to_owned(),
                category: category.to_owned(),
                ..cutlass_store::TemplateSave::default()
            },
        )
    }

    /// What the open project asks for as a template.
    #[must_use]
    pub fn template_summary(&self) -> cutlass_store::TemplateSummary {
        self.draft()
            .map(cutlass_store::TemplateSummary::of)
            .unwrap_or_default()
    }

    /// Save the open project, then save it as a template in `root` as
    /// `save` says, and return the template's folder.
    pub fn save_as_template_with(
        &mut self,
        root: &Path,
        save: &cutlass_store::TemplateSave,
    ) -> Result<PathBuf, ShellError> {
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        self.save()?;
        let template = cutlass_store::save_as_template_with(&project, root, save)
            .map_err(ShellError::Store)?;
        cutlass_logger::info!("saved a template at {}", template.display());
        Ok(template)
    }

    /// Start a new project under `projects` that holds only the template
    /// at `template`, as one clip, and open it with that clip picked.
    pub fn use_template(&mut self, template: &Path, projects: &Path) -> Result<(), ShellError> {
        let project = cutlass_store::use_template(template, projects).map_err(ShellError::Store)?;
        self.open_folder(&project)?;
        let clip = self.draft().and_then(|draft| {
            draft
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .map(|segment| segment.id.clone())
                .find(|id| template_clip(draft, id).is_some())
        });
        self.select(clip);
        Ok(())
    }

    /// Delete the template at `template`.
    pub fn delete_template(template: &Path) -> Result<(), ShellError> {
        cutlass_store::delete_template(template).map_err(ShellError::Store)
    }

    /// Write the template at `template` to `file` as one package file that
    /// another person can install.
    pub fn export_template(template: &Path, file: &Path) -> Result<(), ShellError> {
        cutlass_store::export_template(template, file).map_err(ShellError::Store)?;
        cutlass_logger::info!("exported a template to {}", file.display());
        Ok(())
    }

    /// Install each template package in `files` into `root`, and say how
    /// many landed. The first that fails stops the rest.
    pub fn install_templates(&mut self, files: &[PathBuf], root: &Path) -> Result<(), ShellError> {
        let mut names = Vec::new();
        for file in files {
            let folder = cutlass_store::install_bundle(file, root).map_err(ShellError::Store)?;
            cutlass_logger::info!("installed a template at {}", folder.display());
            names.push(
                cutlass_store::listed_template(&folder)
                    .map_or_else(|| "template".to_owned(), |listed| listed.name),
            );
        }
        match names.as_slice() {
            [] => {}
            [name] => self.set_notice(format!("Added the template {name}")),
            many => self.set_notice(format!("Added {} templates", many.len())),
        }
        Ok(())
    }

    /// Add the template a shelf card names at the end of the main row, as
    /// one clip, and pick it.
    pub fn add_template(&mut self, card_id: &str) -> Result<(), ShellError> {
        let folder = card_folder(card_id)?;
        let (track_id, start, lane) = {
            let Append { lane, start } = append_placement(self.session_draft()?, TrackType::Video);
            match lane {
                AppendLane::Track(track_id) => (track_id, start, None),
                AppendLane::New(kind) => (TrackId::new(self.fresh("track")), start, Some(kind)),
            }
        };
        self.place_template(&folder, track_id, start, lane)?;
        self.seek(start);
        Ok(())
    }

    /// Place the template a shelf card names where it was dropped.
    pub fn drop_template(&mut self, card_id: &str, x: f64, y: f64) -> Result<(), ShellError> {
        let folder = card_folder(card_id)?;
        let duration = card_length(card_id)
            .filter(|length| length.0 > 0)
            .ok_or_else(|| ShellError::Unavailable("the template is gone".to_owned()))?;
        let x = self.time_zero_x(x);
        let outcome = {
            let gesture = DropGesture {
                kind: TrackType::Video,
                duration,
                pointer: Pointer { x, y },
                scale: self.scale(),
                playhead: self.playhead,
                snap_threshold: self.snap_threshold(),
            };
            drop_gesture(self.session_draft()?, &gesture)
                .map_err(|_| ShellError::Unavailable("the drag could not be read".to_owned()))?
        };
        let (track_id, start, lane) = match outcome {
            DropOutcome::Miss => {
                return Err(ShellError::Unavailable(
                    "the drag missed the lanes".to_owned(),
                ));
            }
            DropOutcome::Place { track_id, start } => (track_id, start, None),
            DropOutcome::NewLane { kind, start } => {
                (TrackId::new(self.fresh("track")), start, Some(kind))
            }
        };
        self.place_template(&folder, track_id, start, lane)
    }

    /// Put the template at `folder` on `track_id` at `start` as one closed
    /// clip, opening the lane first when `lane` names its kind. Its files
    /// are copied into the project first, and taken back out if the clip
    /// does not land.
    pub(super) fn place_template(
        &mut self,
        folder: &Path,
        track_id: TrackId,
        start: Micros,
        lane: Option<TrackType>,
    ) -> Result<(), ShellError> {
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        let first_clip = self
            .session_draft()?
            .tracks
            .iter()
            .all(|track| track.segments.is_empty());
        let inside = cutlass_store::template_inside(folder, &project).map_err(ShellError::Store)?;
        let place = MediaPlace {
            track_id,
            segment_id: SegmentId::new(self.fresh("seg")),
            material_id: self.fresh("template"),
            start,
            duration: Micros(0),
            new_lane: lane,
        };
        let placed = (|| {
            let requests = template_clip_requests(
                self.session_draft()?,
                &inside.name,
                inside.draft,
                inside.rules,
                &place,
                self.linkage_enabled(),
            );
            if requests.is_empty() {
                return Err(ShellError::Unavailable(
                    "the template plays nothing".to_owned(),
                ));
            }
            self.apply_requests(&requests)
        })();
        if let Err(error) = placed {
            for file in inside.copied {
                let _ = std::fs::remove_file(file);
            }
            return Err(error);
        }
        self.reveal = Some(place.segment_id.clone());
        self.select(Some(place.segment_id));
        if first_clip {
            let _ = self.zoom_fit();
        }
        Ok(())
    }

    /// The clip `segment_id` as a template, or `None` for any other clip.
    #[must_use]
    pub fn template_clip(&self, segment_id: &SegmentId) -> Option<TemplateClip> {
        let draft = self.draft()?;
        let (material, inside) = template_clip(draft, segment_id)?;
        let slots = template_places(&template_slots(inside))
            .into_iter()
            .filter_map(|place| {
                let count = place.len();
                let slot = place.into_iter().next()?;
                let (segment, _) = locate(inside, &slot.segment_id)?;
                let material_id = segment.material_id.as_str().to_owned();
                let video = match inside.materials.get(&material_id) {
                    Some(MaterialRef::Video(video)) => Some(video),
                    _ => None,
                };
                let file = video.and_then(|video| self.media_file(Some(video.path.as_str())));
                let source = segment
                    .source_range
                    .as_ref()
                    .map_or(0, |range| range.start.0);
                #[allow(clippy::cast_possible_truncation)]
                let cover = (slot.cover.0 as f64 * segment.speed.max(0.0)) as i64;
                let poster_at = if slot.filled
                    || video.is_some_and(|video| Medium::of(video) != Medium::Video)
                {
                    Micros(0)
                } else {
                    Micros(source + cover)
                };
                let sound = video
                    .filter(|video| Medium::of(video) == Medium::Video)
                    .map(|_| segment.volume > 0.0);
                Some(SlotView {
                    framing: slot_framing(inside, &slot.segment_id),
                    slot,
                    slots: count,
                    file,
                    material_id,
                    poster_at,
                    sound,
                })
            })
            .collect();
        let texts = template_texts(inside)
            .into_iter()
            .map(|segment_id| TemplateText {
                words: words_of(inside, &segment_id),
                segment_id,
            })
            .collect();
        let music = template_music(inside).map(|segment_id| {
            let volume = locate(inside, &segment_id).map_or(1.0, |(segment, _)| segment.volume);
            (segment_id, volume)
        });
        Some(TemplateClip {
            segment_id: segment_id.clone(),
            name: material.name.clone(),
            slots,
            unfilled: template_unfilled(inside),
            texts,
            music,
            flexible: material.template_rules.flexible,
        })
    }

    /// What the clip `segment_id` says on the timeline when it is a
    /// template: how many of its clips are still to be replaced.
    #[must_use]
    pub fn template_badge(&self, segment_id: &SegmentId) -> Option<String> {
        let (_, inside) = template_clip(self.draft()?, segment_id)?;
        let slots = template_slots(inside).len();
        Some(match template_unfilled(inside) {
            0 if slots == 0 => "Template".to_owned(),
            0 => "All clips replaced".to_owned(),
            1 => "1 clip to be replaced".to_owned(),
            left => format!("{left} clips to be replaced"),
        })
    }

    /// Whether the slot strip shows over the template clip `segment_id`:
    /// while it alone is picked, until the person hides it. Picking the
    /// clip again brings a hidden strip back.
    pub fn template_strip_shown(&mut self, segment_id: &SegmentId) -> bool {
        let alone = self.selection.len() == 1 && self.selected() == Some(segment_id);
        if !alone {
            if self.template_strip_hidden.as_ref() == Some(segment_id) {
                self.template_strip_hidden = None;
            }
            return false;
        }
        self.template_strip_hidden.as_ref() != Some(segment_id)
    }

    /// Hide the slot strip of the template clip `segment_id`.
    pub fn hide_template_strip(&mut self, segment_id: &SegmentId) {
        self.template_strip_hidden = Some(segment_id.clone());
    }

    /// Show the slot strip of the picked template clip again.
    pub fn show_template_strip(&mut self) {
        self.template_strip_hidden = None;
    }

    /// Have the window ask for a file for a template clip.
    pub fn ask_template_file(&mut self, ask: TemplateAsk) {
        self.template_ask = Some(ask);
    }

    /// The file the window should ask for, once.
    pub fn take_template_ask(&mut self) -> Option<TemplateAsk> {
        self.template_ask.take()
    }

    /// The selected clip as a template.
    #[must_use]
    pub fn selected_template(&self) -> Option<TemplateClip> {
        self.template_clip(self.selected()?)
    }

    /// Put the file at `path` in the slot `slot` of the template clip
    /// `clip`. The file is read and copied into the project first; the
    /// fill is one undo step. A file that does not fit the slot is refused
    /// before anything changes, and its copy is taken back out.
    pub fn fill_template_slot(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        path: &Path,
    ) -> Result<(), ShellError> {
        self.fill_template(clip, |shell, project, copied| {
            match shell.read_into(project, path, copied)? {
                Read::Picture(material) => Ok(TemplateFill {
                    media: vec![(slot.clone(), *material)],
                    ..TemplateFill::default()
                }),
                Read::Sound(_) => Err(ShellError::Unavailable(
                    "a slot takes a photo or a video".to_owned(),
                )),
            }
        })
    }

    /// Put the shelf sticker `sticker_id` in the slot `slot` of the
    /// template clip `clip`: its file is written into the project first.
    /// One undo step.
    pub fn fill_template_slot_sticker(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        sticker_id: &str,
    ) -> Result<(), ShellError> {
        let sticker = cutlass_stickers::sticker(sticker_id).ok_or_else(|| {
            ShellError::Unavailable("that sticker is not on the shelf".to_owned())
        })?;
        self.fill_template(clip, |shell, project, copied| {
            let file = project.join(format!("Resources/{}", sticker.file_name()));
            let fresh = !file.is_file();
            let stored = sticker
                .write_into(project)
                .map_err(ShellError::Unavailable)?;
            if fresh {
                copied.push(file);
            }
            let (width, height) = sticker.size().map_err(ShellError::Unavailable)?;
            let mut material = MaterialVideo::new(shell.fresh("sticker"));
            material.kind = cutlass_model::MetaType::Sticker.as_str().to_owned();
            material.path = stored;
            material.width = i32::try_from(width).unwrap_or(0);
            material.height = i32::try_from(height).unwrap_or(0);
            material.duration = cutlass_editor::sticker_length(sticker.seconds())
                .max(MaterialVideo::MAPPING_DURATION);
            Ok(TemplateFill {
                media: vec![(slot.clone(), material)],
                ..TemplateFill::default()
            })
        })
    }

    /// Move the part of the filled slot `slot`'s media its box shows, 0 to
    /// 1 across and down the room it has. One undo step.
    pub fn set_slot_framing(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        at: (f64, f64),
    ) -> Result<(), ShellError> {
        self.refuse_locked(clip)?;
        let (_, inside) = template_clip(self.session_draft()?, clip)
            .ok_or_else(|| ShellError::Unavailable("that is not a template".to_owned()))?;
        let request = slot_framing_request(inside, slot, at).ok_or_else(|| {
            ShellError::Unavailable("that slot's media fits its box already".to_owned())
        })?;
        let requests = template_inside_requests(self.session_draft()?, clip, &[request])
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.apply_requests(&requests)
    }

    /// Add one more clip after the slot `after` of the template clip
    /// `clip`, waiting to be filled, when its author allows it. One undo
    /// step.
    pub fn add_template_place(
        &mut self,
        clip: &SegmentId,
        after: &SegmentId,
    ) -> Result<(), ShellError> {
        self.refuse_locked(clip)?;
        let (_, inside) = template_clip(self.session_draft()?, clip)
            .ok_or_else(|| ShellError::Unavailable("that is not a template".to_owned()))?;
        let taken = |id: &str| {
            inside
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .any(|segment| segment.id.as_str() == id)
        };
        let fresh = (1..)
            .map(|n| format!("{}.added-{n}", after.as_str()))
            .find(|id| !taken(id))
            .unwrap_or_default();
        let requests = template_add_place_requests(self.session_draft()?, clip, after, &fresh)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.apply_requests(&requests)
    }

    /// Take the place of the slot `slot` out of the template clip `clip`,
    /// when its author allows it and another place is left. One undo step.
    pub fn remove_template_place(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
    ) -> Result<(), ShellError> {
        self.refuse_locked(clip)?;
        let requests = template_remove_place_requests(self.session_draft()?, clip, slot)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.apply_requests(&requests)
    }

    /// Turn the sound of the slot `slot`, and the rest of its group, on
    /// or off. One undo step.
    pub fn set_slot_sound(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        on: bool,
    ) -> Result<(), ShellError> {
        self.refuse_locked(clip)?;
        let (_, inside) = template_clip(self.session_draft()?, clip)
            .ok_or_else(|| ShellError::Unavailable("that is not a template".to_owned()))?;
        let changes = slot_sound_requests(inside, slot, on);
        let requests = template_inside_requests(self.session_draft()?, clip, &changes)
            .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.apply_requests(&requests)
    }

    /// Play the sound at `path` in place of the music of the template
    /// clip `clip`. One undo step.
    pub fn set_template_music(&mut self, clip: &SegmentId, path: &Path) -> Result<(), ShellError> {
        self.fill_template(clip, |shell, project, copied| {
            match shell.read_into(project, path, copied)? {
                Read::Sound(material) => Ok(TemplateFill {
                    music: Some(*material),
                    ..TemplateFill::default()
                }),
                Read::Picture(_) => Err(ShellError::Unavailable(
                    "the music takes a sound file".to_owned(),
                )),
            }
        })
    }

    /// Give the editable text `text` of the template clip `clip` new
    /// words. One undo step; the same words change nothing.
    pub fn set_template_text(
        &mut self,
        clip: &SegmentId,
        text: &SegmentId,
        words: &str,
    ) -> Result<(), ShellError> {
        let same = self.template_clip(clip).is_some_and(|template| {
            template
                .texts
                .iter()
                .any(|item| &item.segment_id == text && item.words == words)
        });
        if same {
            return Ok(());
        }
        self.fill_template(clip, |_, _, _| {
            Ok(TemplateFill {
                texts: vec![(text.clone(), words.to_owned())],
                ..TemplateFill::default()
            })
        })
    }

    /// Set how loud the music of the template clip `clip` plays: 1 is as
    /// the author left the file. One undo step.
    pub fn set_template_music_volume(
        &mut self,
        clip: &SegmentId,
        volume: f64,
    ) -> Result<(), ShellError> {
        self.refuse_locked(clip)?;
        let music = self
            .template_clip(clip)
            .and_then(|template| template.music)
            .ok_or_else(|| ShellError::Unavailable("the template has no music".to_owned()))?;
        let requests = template_inside_requests(
            self.session_draft()?,
            clip,
            &[Request::SetVolume {
                segment_id: music.0,
                volume,
            }],
        )
        .map_err(|error| ShellError::Unavailable(error.to_string()))?;
        self.apply_requests(&requests)
    }

    /// Build a fill with `build`, which may copy files into the project,
    /// and store it on the template clip `clip` as one undo step. On any
    /// failure the copied files are taken back out.
    fn fill_template(
        &mut self,
        clip: &SegmentId,
        build: impl FnOnce(&mut Self, &Path, &mut Vec<PathBuf>) -> Result<TemplateFill, ShellError>,
    ) -> Result<(), ShellError> {
        let project = self.path.clone().ok_or(ShellError::NoProject)?;
        self.refuse_locked(clip)?;
        let mut copied: Vec<PathBuf> = Vec::new();
        let filled = (|| {
            let fill = build(self, &project, &mut copied)?;
            let mut requests = template_clip_fill_requests(self.session_draft()?, clip, &fill)
                .map_err(|error| ShellError::Unavailable(error.to_string()))?;
            if requests.is_empty() {
                return Ok(());
            }
            self.follow_freezes(clip, &mut requests, &mut copied)?;
            let changed = self.changed_slots(clip, &requests);
            self.apply_requests(&requests)?;
            if let Err(error) = self.follow_template_tracks(clip, &changed) {
                cutlass_logger::warn!("template tracks did not follow: {error}");
            }
            Ok(())
        })();
        if filled.is_err() {
            for file in copied {
                let _ = std::fs::remove_file(file);
            }
        }
        filled
    }

    /// The slots of the template clip `clip` whose media `requests`
    /// change.
    fn changed_slots(&self, clip: &SegmentId, requests: &[Request]) -> Vec<SegmentId> {
        let Ok(draft) = self.session_draft() else {
            return Vec::new();
        };
        let Some((_, old)) = template_clip(draft, clip) else {
            return Vec::new();
        };
        let Some(Request::SetInside { inside, .. }) = requests
            .iter()
            .rev()
            .find(|request| matches!(request, Request::SetInside { .. }))
        else {
            return Vec::new();
        };
        template_slots(old)
            .into_iter()
            .filter(|slot| {
                let was = locate(old, &slot.segment_id).map(|(segment, _)| &segment.material_id);
                let now = locate(inside, &slot.segment_id).map(|(segment, _)| &segment.material_id);
                was != now
            })
            .map(|slot| slot.segment_id)
            .collect()
    }

    /// When the template clip `clip` lets freeze frames follow new media,
    /// draw each freeze frame inside it that was taken from a slot's old
    /// media again from the slot's new media, at the same time, in the
    /// draft `requests` store on the clip. A frame past the new media's end
    /// is taken from its last moment; a photo gives itself.
    fn follow_freezes(
        &self,
        clip: &SegmentId,
        requests: &mut [Request],
        copied: &mut Vec<PathBuf>,
    ) -> Result<(), ShellError> {
        let Some((material, old)) = template_clip(self.session_draft()?, clip) else {
            return Ok(());
        };
        if !material.template_rules.freezes_follow {
            return Ok(());
        }
        let Some(Request::SetInside { inside, .. }) = requests
            .iter_mut()
            .rev()
            .find(|request| matches!(request, Request::SetInside { .. }))
        else {
            return Ok(());
        };
        // Each slot whose media changed: its old material and its new one.
        let swapped: Vec<(String, MaterialVideo)> = template_slots(old)
            .into_iter()
            .filter_map(|slot| {
                let (was, _) = locate(old, &slot.segment_id)?;
                let (now, _) = locate(inside, &slot.segment_id)?;
                if was.material_id == now.material_id {
                    return None;
                }
                let Some(MaterialRef::Video(video)) =
                    inside.materials.get(now.material_id.as_str())
                else {
                    return None;
                };
                Some((was.material_id.as_str().to_owned(), video.clone()))
            })
            .collect();
        if swapped.is_empty() {
            return Ok(());
        }
        for still in &mut inside.materials.videos {
            let Some(freeze) = still.freeze.as_ref() else {
                continue;
            };
            let Some((_, source)) = swapped
                .iter()
                .find(|(was, _)| *was == freeze.source_material_id)
            else {
                continue;
            };
            let timestamp = if Medium::of(source) == Medium::Video {
                Micros(freeze.timestamp.0.clamp(0, (source.duration.0 - 1).max(0)))
            } else {
                Micros(0)
            };
            let follows = cutlass_model::FreezeInfo {
                source_material_id: source.id.as_str().to_owned(),
                source_material_path: source.path.clone(),
                reverse_material_path: String::new(),
                timestamp,
                rest: freeze.rest.clone(),
            };
            let name = SegmentId::new(still.id.as_str());
            let (image, file) = self.save_freeze_image(&name, &follows)?;
            copied.push(file);
            still.path = image.path;
            still.width = image.width;
            still.height = image.height;
            still.freeze = Some(follows);
        }
        Ok(())
    }

    /// Read the file at `path`, place it in `project`, and build its
    /// library record without adding it yet.
    fn read_into(
        &mut self,
        project: &Path,
        path: &Path,
        copied: &mut Vec<PathBuf>,
    ) -> Result<Read, ShellError> {
        let link = self.settings.import.link;
        let probed = probe::probe(path).map_err(|error| ShellError::Probe(error.to_string()))?;
        let (stored, copy) = place_in_project(project, path, None, link)?;
        copied.extend(copy);
        Ok(match self.medium_request(probed, stored) {
            Request::Import {
                medium: ImportedMedium::Video(material),
            } => Read::Picture(material),
            Request::Import {
                medium: ImportedMedium::Audio(material),
            } => Read::Sound(material),
            _ => {
                return Err(ShellError::Unavailable(
                    "the file is not a picture or a sound".to_owned(),
                ));
            }
        })
    }
}

enum Read {
    Picture(Box<MaterialVideo>),
    Sound(Box<MaterialAudio>),
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use cutlass_model::{
        Draft, MaterialText, MaterialVideo, MetaType, Micros, Segment, SegmentId, SlotTakes,
        TemplateMark, TimeRange, Track, TrackFlag, TrackType,
    };
    use cutlass_store::Folder;

    use super::template_card_id;
    use crate::shell::tests::{Temp, shell};
    use crate::shell::{Shell, locate};
    use cutlass_model::template_clip;

    fn pattern() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png")
    }

    /// A project at `path` with a photo slot `a`, a video-only slot `b`
    /// and an editable title `t`.
    fn template_project(path: &Path) {
        template_project_with(path, |_| {});
    }

    /// [`template_project`] with `edit` made to its draft first.
    fn template_project_with(path: &Path, edit: impl FnOnce(&mut Draft)) {
        let mut draft = Draft::empty("draft");
        draft.name = "Trip".to_owned();
        for (id, kind) in [("p", MetaType::Photo), ("v", MetaType::Video)] {
            let mut material = MaterialVideo::new(id);
            material.kind = kind.as_str().to_owned();
            material.width = 16;
            material.height = 16;
            material.duration = Micros(10_000_000);
            draft.materials.videos.push(material);
        }
        draft.materials.texts.push(MaterialText::new("words"));
        let mut photo = Segment::new("a", "p", TimeRange::new(0, 1_000_000));
        photo.source_range = Some(TimeRange::new(0, 1_000_000));
        photo.template_mark = Some(TemplateMark::slot(SlotTakes::Photo));
        let mut video = Segment::new("b", "v", TimeRange::new(1_000_000, 1_000_000));
        video.source_range = Some(TimeRange::new(0, 1_000_000));
        video.template_mark = Some(TemplateMark::slot(SlotTakes::Video));
        draft.tracks[0].segments.extend([photo, video]);
        let mut title = Segment::new("t", "words", TimeRange::new(0, 2_000_000));
        title.template_mark = Some(TemplateMark::Text);
        let mut row = Track::main("text");
        row.kind = TrackType::Text;
        row.flag = TrackFlag::None;
        row.segments.push(title);
        draft.tracks.push(row);
        edit(&mut draft);
        Folder::new(draft).save(path).unwrap();
    }

    /// A shell on a new project made from the template of
    /// [`template_project`], and the template clip's id.
    fn used(temp: &Temp) -> (Shell, SegmentId, PathBuf) {
        used_with(temp, |_| {})
    }

    /// [`used`] on [`template_project_with`] `edit`.
    fn used_with(temp: &Temp, edit: impl FnOnce(&mut Draft)) -> (Shell, SegmentId, PathBuf) {
        let project = temp.path.join("Projects").join("Trip");
        template_project_with(&project, edit);
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        let templates = temp.path.join("Templates");
        let template = desktop
            .save_as_template(&templates, "Beach day", "Travel")
            .unwrap();
        desktop
            .use_template(&template, &temp.path.join("Projects"))
            .unwrap();
        let clip = desktop.selected().cloned().unwrap();
        (desktop, clip, template)
    }

    #[test]
    fn a_clip_is_marked_and_unmarked_from_the_inspector() {
        let temp = Temp::new();
        template_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("a")));
        assert!(matches!(
            desktop.template_mark(),
            Some(TemplateMark::Slot { .. })
        ));
        desktop.set_template_mark(None).unwrap();
        assert_eq!(desktop.template_mark(), None);
        assert_eq!(desktop.template_slots().len(), 1);
        desktop.select(None);
        assert!(desktop.set_template_mark(None).is_err());
    }

    #[test]
    fn a_used_template_opens_as_one_closed_clip_with_its_strip_up() {
        let temp = Temp::new();
        let (mut desktop, clip, template) = used(&temp);
        let draft = desktop.draft().unwrap();
        assert_eq!(draft.name, "Beach day");
        assert_eq!(draft.tracks.iter().flat_map(|t| &t.segments).count(), 1);
        // The project's own timeline has no slots: they are in the clip.
        assert!(desktop.template_slots().is_empty());
        let shown = desktop.template_clip(&clip).unwrap();
        assert_eq!(shown.name, "Beach day");
        assert_eq!(shown.slots.len(), 2);
        assert_eq!(shown.unfilled, 2);
        assert_eq!(shown.texts.len(), 1);
        assert_eq!(
            desktop.template_badge(&clip).as_deref(),
            Some("2 clips to be replaced")
        );
        // It is not a compound clip: it is never opened or ungrouped.
        assert!(!desktop.compound_selected());
        assert!(desktop.open_compound().is_err());
        assert!(desktop.ungroup_compound().is_err());
        assert_eq!(desktop.compound_depth(), 0);
        // The strip is up while the clip is picked, until it is hidden;
        // picking the clip again brings it back.
        assert!(desktop.template_strip_shown(&clip));
        desktop.hide_template_strip(&clip);
        assert!(!desktop.template_strip_shown(&clip));
        desktop.select(None);
        assert!(!desktop.template_strip_shown(&clip));
        desktop.select(Some(clip.clone()));
        assert!(desktop.template_strip_shown(&clip));
        Shell::delete_template(&template).unwrap();
        assert!(Shell::list_templates(&temp.path.join("Templates")).is_empty());
        // The project keeps playing its own copy.
        assert!(desktop.template_clip(&clip).is_some());
    }

    #[test]
    fn an_exported_template_installs_on_another_machine_and_is_used() {
        let temp = Temp::new();
        let (mut desktop, _, template) = used(&temp);
        let package = temp.path.join("Beach day.cutlassb");
        Shell::export_template(&template, &package).unwrap();
        assert!(cutlass_store::is_bundle(&package));
        // Another person's templates folder.
        let theirs = temp.path.join("Elsewhere").join("Templates");
        desktop
            .install_templates(std::slice::from_ref(&package), &theirs)
            .unwrap();
        assert_eq!(desktop.notice(), "Added the template Beach day");
        let listed = Shell::list_templates(&theirs);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Beach day");
        assert_eq!(listed[0].slots, 2);
        // Installing it again keeps both.
        desktop
            .install_templates(&[package.clone(), package], &theirs)
            .unwrap();
        assert_eq!(desktop.notice(), "Added 2 templates");
        assert_eq!(Shell::list_templates(&theirs).len(), 3);
        // It starts a project like any template.
        desktop
            .use_template(
                &listed[0].path,
                &temp.path.join("Elsewhere").join("Projects"),
            )
            .unwrap();
        let clip = desktop.selected().cloned().unwrap();
        assert_eq!(desktop.template_clip(&clip).unwrap().unfilled, 2);
        // A file that is not a package is refused and adds nothing.
        let junk = temp.path.join("junk.cutlassb");
        std::fs::write(&junk, b"not a package").unwrap();
        assert!(desktop.install_templates(&[junk], &theirs).is_err());
        assert_eq!(Shell::list_templates(&theirs).len(), 3);
    }

    #[test]
    fn a_flexible_template_takes_one_more_clip_and_gives_one_back() {
        let temp = Temp::new();
        let project = temp.path.join("Projects").join("Trip");
        template_project(&project);
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        let templates = temp.path.join("Templates");
        let template = desktop
            .save_as_template_with(
                &templates,
                &cutlass_store::TemplateSave {
                    name: "Open".to_owned(),
                    rules: cutlass_model::TemplateRules {
                        flexible: true,
                        ..cutlass_model::TemplateRules::default()
                    },
                    ..cutlass_store::TemplateSave::default()
                },
            )
            .unwrap();
        desktop
            .use_template(&template, &temp.path.join("Projects"))
            .unwrap();
        let clip = desktop.selected().cloned().unwrap();
        let shown = desktop.template_clip(&clip).unwrap();
        assert!(shown.flexible);
        let first = shown.slots[0].slot.segment_id.clone();
        let length = |desktop: &Shell| {
            desktop.draft().unwrap().tracks[0].segments[0]
                .target
                .duration
        };
        assert_eq!(length(&desktop), Micros(2_000_000));
        desktop.add_template_place(&clip, &first).unwrap();
        desktop.add_template_place(&clip, &first).unwrap();
        let shown = desktop.template_clip(&clip).unwrap();
        assert_eq!(shown.slots.len(), 4);
        assert_eq!(shown.unfilled, 4);
        assert_eq!(length(&desktop), Micros(4_000_000));
        let added = shown.slots[1].slot.segment_id.clone();
        assert!(added.as_str().contains(".added-"), "{added:?}");
        // It fills like any slot.
        desktop
            .fill_template_slot(&clip, &added, &pattern())
            .unwrap();
        assert_eq!(desktop.template_clip(&clip).unwrap().unfilled, 3);
        desktop.remove_template_place(&clip, &added).unwrap();
        assert_eq!(desktop.template_clip(&clip).unwrap().slots.len(), 3);
        assert_eq!(length(&desktop), Micros(3_000_000));
        desktop.undo().unwrap();
        assert_eq!(desktop.template_clip(&clip).unwrap().slots.len(), 4);
    }

    #[test]
    fn a_template_that_keeps_its_clips_refuses_more() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used(&temp);
        let shown = desktop.template_clip(&clip).unwrap();
        assert!(!shown.flexible);
        let first = shown.slots[0].slot.segment_id.clone();
        assert!(desktop.add_template_place(&clip, &first).is_err());
        assert!(desktop.remove_template_place(&clip, &first).is_err());
    }

    /// A template whose photo slot `a` has a freeze frame taken from it on
    /// a row above, and the shell using it.
    fn with_a_freeze(temp: &Temp, follow: bool) -> (Shell, SegmentId) {
        let project = temp.path.join("Projects").join("Trip");
        template_project_with(&project, |draft| {
            draft.materials.videos[0].path = pattern().display().to_string();
            let mut still = MaterialVideo::new("still");
            still.kind = MetaType::Photo.as_str().to_owned();
            still.path = pattern().display().to_string();
            still.width = 16;
            still.height = 16;
            still.duration = Micros(10_800_000_000);
            still.freeze = Some(cutlass_model::FreezeInfo {
                source_material_id: "p".to_owned(),
                source_material_path: pattern().display().to_string(),
                timestamp: Micros(0),
                ..cutlass_model::FreezeInfo::default()
            });
            draft.materials.videos.push(still);
            let mut row = Track::main("above");
            row.flag = TrackFlag::None;
            let mut frozen = Segment::new("f", "still", TimeRange::new(1_000_000, 1_000_000));
            frozen.source_range = Some(TimeRange::new(0, 1_000_000));
            row.segments.push(frozen);
            draft.tracks.push(row);
        });
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        let template = desktop
            .save_as_template_with(
                &temp.path.join("Templates"),
                &cutlass_store::TemplateSave {
                    name: "Frozen".to_owned(),
                    rules: cutlass_model::TemplateRules {
                        freezes_follow: follow,
                        ..cutlass_model::TemplateRules::default()
                    },
                    ..cutlass_store::TemplateSave::default()
                },
            )
            .unwrap();
        desktop
            .use_template(&template, &temp.path.join("Projects"))
            .unwrap();
        let clip = desktop.selected().cloned().unwrap();
        (desktop, clip)
    }

    /// The freeze still inside the template clip `clip`.
    fn freeze_still(desktop: &Shell, clip: &SegmentId) -> MaterialVideo {
        let (_, inside) = template_clip(desktop.draft().unwrap(), clip).unwrap();
        inside
            .materials
            .videos
            .iter()
            .find(|video| video.freeze.is_some())
            .cloned()
            .unwrap()
    }

    #[test]
    fn a_freeze_frame_follows_the_media_its_slot_is_filled_with() {
        let temp = Temp::new();
        let (mut desktop, clip) = with_a_freeze(&temp, true);
        let before = freeze_still(&desktop, &clip);
        let slot = desktop.template_clip(&clip).unwrap().slots[0]
            .slot
            .segment_id
            .clone();
        let other = temp.path.join("other.png");
        std::fs::copy(pattern(), &other).unwrap();
        desktop.fill_template_slot(&clip, &slot, &other).unwrap();
        let after = freeze_still(&desktop, &clip);
        let freeze = after.freeze.as_ref().unwrap();
        let (_, inside) = template_clip(desktop.draft().unwrap(), &clip).unwrap();
        let (filled, _) = locate(inside, &slot).unwrap();
        assert_eq!(freeze.source_material_id, filled.material_id.as_str());
        assert_ne!(after.path, before.path);
        let project = desktop.path.clone().unwrap();
        assert!(project.join(&after.path).is_file(), "{}", after.path);
        // One undo step takes the fill and the new frame back together.
        desktop.undo().unwrap();
        assert_eq!(freeze_still(&desktop, &clip).path, before.path);
    }

    #[test]
    fn a_freeze_frame_stays_when_the_author_keeps_it() {
        let temp = Temp::new();
        let (mut desktop, clip) = with_a_freeze(&temp, false);
        let before = freeze_still(&desktop, &clip);
        let slot = desktop.template_clip(&clip).unwrap().slots[0]
            .slot
            .segment_id
            .clone();
        desktop
            .fill_template_slot(&clip, &slot, &pattern())
            .unwrap();
        assert_eq!(freeze_still(&desktop, &clip), before);
    }

    /// A one-second 64 × 64 GIF of a white square on black whose middle
    /// goes from `from` to `to` pixels across, at ten frames a second.
    fn sliding_square(file: &Path, from: f64, to: f64) {
        use cutlass_encode::{CodecId, CodecParams, CpuFrame, FrameInput, FrameTime, PixelFormat};
        let mut encoder =
            cutlass_gif::GifEncoder::open(&CodecParams::video(CodecId::Gif, 64, 64)).unwrap();
        let mut packets = Vec::new();
        for n in 0..10_i64 {
            #[allow(clippy::cast_precision_loss)]
            let middle = from + (to - from) * n as f64 / 9.0;
            let mut bytes = Vec::with_capacity(64 * 64 * 4);
            for y in 0..64_i32 {
                for x in 0..64_i32 {
                    let inside = (f64::from(x) - middle).abs() < 8.0 && (y - 32).abs() < 8;
                    let value = if inside { 255 } else { 0 };
                    bytes.extend([value, value, value, 255]);
                }
            }
            let time = FrameTime::new(n, 1, 10).unwrap();
            let frame = CpuFrame::new(64, 64, PixelFormat::Rgba8, bytes, time).unwrap();
            packets.extend(
                cutlass_encode::Encoder::push_frame(&mut encoder, &FrameInput::Cpu(frame)).unwrap(),
            );
        }
        packets.extend(cutlass_encode::Encoder::drain(&mut encoder).unwrap());
        let bytes: Vec<u8> = packets.into_iter().flat_map(|packet| packet.data).collect();
        std::fs::write(file, bytes).unwrap();
    }

    #[test]
    fn a_tracked_title_follows_the_video_its_slot_is_filled_with() {
        let temp = Temp::new();
        let old = temp.path.join("old.gif");
        sliding_square(&old, 32.0, 32.0);
        let project = temp.path.join("Projects").join("Trip");
        template_project_with(&project, |draft| {
            draft.canvas_config.width = 64;
            draft.canvas_config.height = 64;
            let video = &mut draft.materials.videos[1];
            video.path = old.display().to_string();
            video.kind = "gif".to_owned();
            video.width = 64;
            video.height = 64;
            video.duration = Micros(1_000_000);
        });
        let mut desktop = shell();
        desktop.open_folder(&project).unwrap();
        // The title follows a box held still in the middle of slot b.
        let held = cutlass_model::TrackPath {
            mode: cutlass_model::TrackMode::Object,
            samples: (0..10)
                .map(|i| cutlass_model::TrackSample {
                    time: Micros(1_000_000 + i * 100_000),
                    corners: [(-0.4, 0.4), (0.4, 0.4), (0.4, -0.4), (-0.4, -0.4)],
                })
                .collect(),
        };
        desktop
            .apply(cutlass_session::Request::Track {
                with: Default::default(),
                target: SegmentId::new("b"),
                followers: vec![SegmentId::new("t")],
                tracking_id: cutlass_model::MaterialId::new("held"),
                anchor: Micros(1_000_000),
                path: held,
                masks: Vec::new(),
            })
            .unwrap();
        let template = desktop
            .save_as_template(&temp.path.join("Templates"), "Tracked", "")
            .unwrap();
        desktop
            .use_template(&template, &temp.path.join("Projects"))
            .unwrap();
        let clip = desktop.selected().cloned().unwrap();
        let slot = desktop.template_clip(&clip).unwrap().slots[1]
            .slot
            .segment_id
            .clone();
        // The new video's square starts in the middle and slides right.
        let new = temp.path.join("new.gif");
        sliding_square(&new, 32.0, 50.0);
        desktop.fill_template_slot(&clip, &slot, &new).unwrap();
        assert!(desktop.job().is_some(), "the track runs again");
        crate::shell::tests::land_job(&mut desktop);
        let (_, inside) = template_clip(desktop.draft().unwrap(), &clip).unwrap();
        let record = inside
            .materials
            .video_trackings
            .iter()
            .find(|record| record.id.as_str().contains(".follows-"))
            .unwrap_or_else(|| panic!("no new track: {}", desktop.notice()));
        let title = inside
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str().ends_with(".t"))
            .unwrap();
        assert!(title.extra_material_refs.contains(&record.id));
        // The new path moves right with the square.
        let path = record
            .fields
            .get("path")
            .and_then(|v| v.as_array())
            .unwrap();
        let x = |row: &serde_json::Value| row.as_array().unwrap()[1].as_f64().unwrap();
        let (first, last) = (x(path.first().unwrap()), x(path.last().unwrap()));
        assert!(last - first > 0.3, "{first} to {last}");
    }

    #[test]
    fn a_picked_photo_fills_its_slot_inside_the_clip_in_one_undo_step() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used(&temp);
        let project = desktop.path.clone().unwrap();
        let slots = desktop.template_clip(&clip).unwrap().slots;
        let photo_slot = slots[0].slot.segment_id.clone();
        desktop
            .fill_template_slot(&clip, &photo_slot, &pattern())
            .unwrap();
        let shown = desktop.template_clip(&clip).unwrap();
        assert!(shown.slots[0].slot.filled);
        assert_eq!(
            shown.slots[0].file.as_deref().and_then(Path::file_name),
            Some(std::ffi::OsStr::new("pattern.png"))
        );
        assert_eq!(shown.unfilled, 1);
        assert_eq!(
            desktop.template_badge(&clip).as_deref(),
            Some("1 clip to be replaced")
        );
        assert!(project.join("Resources/pattern.png").is_file());
        // The project's library and timeline hold nothing new.
        let draft = desktop.draft().unwrap();
        assert!(draft.materials.videos.is_empty());
        assert_eq!(draft.tracks.iter().flat_map(|t| &t.segments).count(), 1);
        desktop.undo().unwrap();
        assert_eq!(desktop.template_clip(&clip).unwrap().unfilled, 2);
    }

    #[test]
    fn a_photo_in_a_video_slot_is_refused_and_its_copy_taken_back_out() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used(&temp);
        let project = desktop.path.clone().unwrap();
        let before = desktop.draft().unwrap().clone();
        let video_slot = desktop.template_clip(&clip).unwrap().slots[1]
            .slot
            .segment_id
            .clone();
        assert!(
            desktop
                .fill_template_slot(&clip, &video_slot, &pattern())
                .is_err()
        );
        assert_eq!(desktop.draft().unwrap(), &before);
        let left =
            std::fs::read_dir(project.join("Resources")).map_or(0, |entries| entries.count());
        assert_eq!(left, 0, "no copied file is left behind");
        // A clip that is not a template takes no fill.
        assert!(
            desktop
                .fill_template_slot(&SegmentId::new("nope"), &video_slot, &pattern())
                .is_err()
        );
    }

    #[test]
    fn an_editable_text_takes_new_words_inside_the_clip() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used(&temp);
        let text = desktop.template_clip(&clip).unwrap().texts[0]
            .segment_id
            .clone();
        desktop.set_template_text(&clip, &text, "Our trip").unwrap();
        assert_eq!(
            desktop.template_clip(&clip).unwrap().texts[0].words,
            "Our trip"
        );
        // The same words change nothing, so there is nothing more to undo.
        let revision = desktop.draft().unwrap().clone();
        desktop.set_template_text(&clip, &text, "Our trip").unwrap();
        assert_eq!(desktop.draft().unwrap(), &revision);
        desktop.undo().unwrap();
        assert_ne!(
            desktop.template_clip(&clip).unwrap().texts[0].words,
            "Our trip"
        );
        // No music is marked, so there is none to turn down.
        assert!(desktop.set_template_music_volume(&clip, 0.5).is_err());
    }

    #[test]
    fn a_template_card_adds_one_clip_to_an_open_project() {
        let temp = Temp::new();
        let (mut desktop, first, template) = used(&temp);
        let card = template_card_id(&template);
        desktop.add_template(&card).unwrap();
        let draft = desktop.draft().unwrap();
        let clips: Vec<_> = draft.tracks.iter().flat_map(|t| &t.segments).collect();
        assert_eq!(clips.len(), 2);
        let second = desktop.selected().cloned().unwrap();
        assert_ne!(second, first);
        assert_eq!(clips[1].id, second);
        assert_eq!(clips[1].target, TimeRange::new(2_000_000, 2_000_000));
        // Each clip keeps its own slots: their ids never meet.
        let (a, b) = (
            desktop.template_clip(&first).unwrap(),
            desktop.template_clip(&second).unwrap(),
        );
        assert_ne!(a.slots[0].slot.segment_id, b.slots[0].slot.segment_id);
        desktop.undo().unwrap();
        assert!(desktop.template_clip(&second).is_none());
        assert!(desktop.add_template("template:").is_err());
        assert!(desktop.add_template("template:/nowhere/at/all").is_err());
    }

    fn slot_mark<'a>(draft: &'a mut Draft, id: &str) -> &'a mut TemplateMark {
        draft
            .tracks
            .iter_mut()
            .flat_map(|track| &mut track.segments)
            .find(|segment| segment.id.as_str() == id)
            .and_then(|segment| segment.template_mark.as_mut())
            .unwrap()
    }

    #[test]
    fn a_sticker_slot_takes_a_shelf_sticker() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used_with(&temp, |draft| {
            let mut star = MaterialVideo::new("s");
            star.kind = MetaType::Sticker.as_str().to_owned();
            star.width = 512;
            star.height = 512;
            draft.materials.videos.push(star);
            let mut row = Track::main("stickers");
            row.kind = TrackType::Sticker;
            row.flag = TrackFlag::None;
            let mut badge = Segment::new("badge", "s", TimeRange::new(0, 2_000_000));
            badge.template_mark = Some(TemplateMark::slot(SlotTakes::Sticker));
            row.segments.push(badge);
            draft.tracks.push(row);
        });
        let project = desktop.path.clone().unwrap();
        let shown = desktop.template_clip(&clip).unwrap();
        let badge = shown
            .slots
            .iter()
            .find(|place| place.slot.takes == SlotTakes::Sticker)
            .unwrap()
            .slot
            .segment_id
            .clone();
        assert!(
            desktop
                .fill_template_slot_sticker(&clip, &badge, "no-such-sticker")
                .is_err()
        );
        desktop
            .fill_template_slot_sticker(&clip, &badge, "heart")
            .unwrap();
        assert!(project.join("Resources/sticker-heart.png").is_file());
        let shown = desktop.template_clip(&clip).unwrap();
        let place = shown
            .slots
            .iter()
            .find(|place| place.slot.segment_id == badge)
            .unwrap();
        assert!(place.slot.filled);
        assert_eq!(place.sound, None, "a sticker has no sound switch");
        // A video does not go in a sticker slot.
        desktop.undo().unwrap();
        assert!(
            !desktop
                .template_clip(&clip)
                .unwrap()
                .slots
                .iter()
                .any(|p| p.slot.segment_id == badge && p.slot.filled)
        );
    }

    #[test]
    fn a_group_fills_together_and_shows_as_one_place() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used_with(&temp, |draft| {
            let mut again = draft.tracks[0].segments[0].clone();
            again.id = SegmentId::new("a2");
            again.target = TimeRange::new(2_000_000, 1_000_000);
            draft.tracks[0].segments.push(again);
            for id in ["a", "a2"] {
                if let TemplateMark::Slot { group, .. } = slot_mark(draft, id) {
                    *group = 1;
                }
            }
        });
        let shown = desktop.template_clip(&clip).unwrap();
        assert_eq!(shown.slots.len(), 2, "the group is one place");
        assert_eq!(shown.slots[0].slots, 2);
        assert_eq!(shown.unfilled, 2);
        let first = shown.slots[0].slot.segment_id.clone();
        desktop
            .fill_template_slot(&clip, &first, &pattern())
            .unwrap();
        let shown = desktop.template_clip(&clip).unwrap();
        assert_eq!(shown.unfilled, 1);
        let (_, inside) = template_clip(desktop.draft().unwrap(), &clip).unwrap();
        let filled = cutlass_model::template_slots(inside)
            .iter()
            .filter(|slot| slot.filled)
            .count();
        assert_eq!(filled, 2, "both clips of the group are filled");
    }

    #[test]
    fn a_filled_slot_moves_its_framing_and_turns_its_sound() {
        let temp = Temp::new();
        let (mut desktop, clip, _) = used_with(&temp, |draft| {
            // A tall sample: a square photo is wider than its box.
            draft.materials.videos[0].height = 32;
        });
        let photo = desktop.template_clip(&clip).unwrap().slots[0]
            .slot
            .segment_id
            .clone();
        assert!(desktop.set_slot_framing(&clip, &photo, (0.0, 0.5)).is_err());
        desktop
            .fill_template_slot(&clip, &photo, &pattern())
            .unwrap();
        let place = desktop.template_clip(&clip).unwrap().slots[0].clone();
        let framing = place.framing.unwrap();
        assert_eq!(framing.room, (true, false));
        assert!((framing.at.0 - 0.5).abs() < 1e-9);
        desktop.set_slot_framing(&clip, &photo, (0.0, 0.5)).unwrap();
        let framing = desktop.template_clip(&clip).unwrap().slots[0]
            .framing
            .unwrap();
        assert!(framing.at.0.abs() < 1e-9);
        desktop.undo().unwrap();
        let framing = desktop.template_clip(&clip).unwrap().slots[0]
            .framing
            .unwrap();
        assert!((framing.at.0 - 0.5).abs() < 1e-9);
        // The video slot's sample plays its sound until it is turned off.
        let video = desktop.template_clip(&clip).unwrap().slots[1].clone();
        assert_eq!(video.sound, Some(true));
        desktop
            .set_slot_sound(&clip, &video.slot.segment_id, false)
            .unwrap();
        assert_eq!(
            desktop.template_clip(&clip).unwrap().slots[1].sound,
            Some(false)
        );
    }

    #[test]
    fn a_slot_cover_is_the_frame_under_the_playhead() {
        let temp = Temp::new();
        template_project(&temp.path);
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.select(Some(SegmentId::new("b")));
        desktop.seek(Micros(1_400_000));
        desktop.set_slot_cover_here().unwrap();
        assert!(matches!(
            desktop.template_mark(),
            Some(TemplateMark::Slot {
                cover: Some(Micros(400_000)),
                ..
            })
        ));
        desktop.seek(Micros(5_000_000));
        assert!(desktop.set_slot_cover_here().is_err());
        desktop.select(Some(SegmentId::new("t")));
        assert!(desktop.set_slot_cover_here().is_err());
    }
}
