//! Template clips on a phone: the clip as the editor crate shows it, and
//! the edits that fill its slots, change its words and music, and add or
//! take out its places. Each edit is built by the editor crate as on the
//! desktop and is one undo step; a file copied in for a refused fill is
//! taken back out.

use std::path::{Path, PathBuf};

use cutlass_editor::{
    MAX_VOLUME, TemplateClip, TemplateFill, slot_framing_request, slot_sound_requests,
    template_add_place_requests, template_clip_fill_requests, template_inside_requests,
    template_remove_place_requests,
};
use cutlass_model::{MaterialId, MaterialVideo, SegmentId, TemplateMark, template_clip};
use cutlass_probe::Probed;
use cutlass_session::{ImportedMedium, Request};

use crate::{FfiError, PhoneHost, clip, media};

/// How a clip of a project is marked for its template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhoneTemplateMark {
    /// Not marked: it stays as the author left it.
    None,
    /// A photo or video the person fills with their own.
    Slot,
    /// A text whose words the person may change.
    Text,
    /// The sound the person may swap for their own.
    Music,
}

pub(crate) fn refused(reason: &str) -> FfiError {
    FfiError::Refused {
        reason: reason.to_owned(),
    }
}

pub(crate) enum Read {
    Picture(Box<MaterialVideo>),
    Sound(Box<cutlass_model::MaterialAudio>),
}

impl PhoneHost {
    /// Clip `segment_id` as a template, or `None` for any other clip.
    #[must_use]
    pub fn template_view(&self, segment_id: &SegmentId) -> Option<TemplateClip> {
        cutlass_editor::template_view(self.draft(), segment_id, &|stored| {
            self.media_file(stored).ok()
        })
    }

    /// Every slot of template clip `clip` on its own, in fill order.
    pub(crate) fn template_slot_views(&self, clip: &SegmentId) -> Vec<cutlass_editor::SlotView> {
        cutlass_editor::template_slot_views(self.draft(), clip, &|stored| {
            self.media_file(stored).ok()
        })
    }

    /// The picture of place `slot` of template clip `clip`: the frame
    /// that stands for it, no more than `side` pixels on its long side.
    #[must_use]
    pub fn template_poster(
        &self,
        clip: &SegmentId,
        slot: &SegmentId,
        side: u32,
    ) -> Option<crate::preview::Picture> {
        let places = self.template_slot_views(clip);
        let place = places.iter().find(|place| &place.slot.segment_id == slot)?;
        let file = place.file.as_ref()?;
        let (width, height, rgba) =
            cutlass_eval::media_poster(self.preview.readers(), file, place.poster_at, side)?;
        Some(crate::preview::Picture {
            width,
            height,
            rgba,
        })
    }

    /// What clip `segment_id` says on the timeline when it is a template.
    #[must_use]
    pub fn template_badge(&self, segment_id: &SegmentId) -> Option<String> {
        cutlass_editor::template_badge(self.draft(), segment_id)
    }

    /// How clip `segment_id` is marked for its project's template.
    #[must_use]
    pub fn template_mark(&self, segment_id: &SegmentId) -> PhoneTemplateMark {
        let mark =
            clip::locate(self.draft(), segment_id).and_then(|(segment, _)| segment.template_mark);
        match mark {
            None => PhoneTemplateMark::None,
            Some(TemplateMark::Slot { .. }) => PhoneTemplateMark::Slot,
            Some(TemplateMark::Text) => PhoneTemplateMark::Text,
            Some(TemplateMark::Music) => PhoneTemplateMark::Music,
        }
    }

    /// Mark clip `segment_id` for its project's template, or take its mark
    /// off. A slot keeps the rest of its mark when it was one already. One
    /// undo step.
    pub fn set_template_mark(
        &mut self,
        segment_id: &SegmentId,
        mark: PhoneTemplateMark,
    ) -> Result<(), FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        let mark = match mark {
            PhoneTemplateMark::None => None,
            PhoneTemplateMark::Slot => Some(match segment.template_mark {
                Some(slot @ TemplateMark::Slot { .. }) => slot,
                _ => TemplateMark::Slot {
                    takes: cutlass_model::SlotTakes::default(),
                    filled: false,
                    group: 0,
                    fit: cutlass_model::SlotFit::default(),
                    muted: false,
                    cover: None,
                    shape: None,
                },
            }),
            PhoneTemplateMark::Text => Some(TemplateMark::Text),
            PhoneTemplateMark::Music => Some(TemplateMark::Music),
        };
        if segment.template_mark == mark {
            return Ok(());
        }
        self.apply(
            self.revision(),
            &[Request::SetTemplateMark {
                segment_id: segment_id.clone(),
                mark,
            }],
        )?;
        Ok(())
    }

    /// Put the photo or video at `source` in slot `slot` of template clip
    /// `clip`. One undo step.
    pub fn fill_template_slot(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        source: &Path,
    ) -> Result<(), FfiError> {
        self.fill_template(clip, |host, copied| {
            match host.read_into(clip, source, copied, &[])? {
                Read::Picture(material) => Ok(TemplateFill {
                    media: vec![(slot.clone(), *material)],
                    ..TemplateFill::default()
                }),
                Read::Sound(_) => Err(refused("a slot takes a photo or a video")),
            }
        })
    }

    /// Play the sound at `source` in place of template clip `clip`'s
    /// music. One undo step.
    pub fn set_template_music(&mut self, clip: &SegmentId, source: &Path) -> Result<(), FfiError> {
        self.fill_template(clip, |host, copied| {
            match host.read_into(clip, source, copied, &[])? {
                Read::Sound(material) => Ok(TemplateFill {
                    music: Some(*material),
                    ..TemplateFill::default()
                }),
                Read::Picture(_) => Err(refused("the music takes a sound file")),
            }
        })
    }

    /// Give editable text `text` of template clip `clip` new words. One
    /// undo step; the same words change nothing.
    pub fn set_template_text(
        &mut self,
        clip: &SegmentId,
        text: &SegmentId,
        words: &str,
    ) -> Result<(), FfiError> {
        let same = self.template_view(clip).is_some_and(|template| {
            template
                .texts
                .iter()
                .any(|item| &item.segment_id == text && item.words == words)
        });
        if same {
            return Ok(());
        }
        self.fill_template(clip, |_, _| {
            Ok(TemplateFill {
                texts: vec![(text.clone(), words.to_owned())],
                ..TemplateFill::default()
            })
        })
    }

    /// How loud template clip `clip`'s music plays: 1 is as the author
    /// left it. One undo step.
    pub fn set_template_music_volume(
        &mut self,
        clip: &SegmentId,
        volume: f64,
    ) -> Result<(), FfiError> {
        let music = self
            .template_view(clip)
            .and_then(|template| template.music)
            .ok_or_else(|| refused("the template has no music"))?;
        if !volume.is_finite() {
            return Err(refused("that is not a volume"));
        }
        self.inside_edit(
            clip,
            &[Request::SetVolume {
                segment_id: music.0,
                volume: volume.clamp(0.0, MAX_VOLUME),
            }],
        )
    }

    /// Turn slot `slot`'s sound, and its group's, on or off. One undo step.
    pub fn set_slot_sound(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        on: bool,
    ) -> Result<(), FfiError> {
        let (_, inside) =
            template_clip(self.draft(), clip).ok_or_else(|| refused("that is not a template"))?;
        let changes = slot_sound_requests(inside, slot, on);
        self.inside_edit(clip, &changes)
    }

    /// Move the part of filled slot `slot`'s media its box shows, 0 to 1
    /// across and down. One undo step.
    pub fn set_slot_framing(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
        at: (f64, f64),
    ) -> Result<(), FfiError> {
        let (_, inside) =
            template_clip(self.draft(), clip).ok_or_else(|| refused("that is not a template"))?;
        let request = slot_framing_request(inside, slot, at)
            .ok_or_else(|| refused("that slot's media fits its box already"))?;
        self.inside_edit(clip, &[request])
    }

    /// Add one more place after slot `after`, waiting to be filled, when
    /// the author allows it. One undo step.
    pub fn add_template_place(
        &mut self,
        clip: &SegmentId,
        after: &SegmentId,
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), clip)?;
        let (_, inside) =
            template_clip(self.draft(), clip).ok_or_else(|| refused("that is not a template"))?;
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
        let requests = template_add_place_requests(self.draft(), clip, after, &fresh)
            .map_err(|error| refused(&error.to_string()))?;
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Take slot `slot`'s place out, when the author allows it and another
    /// place is left. One undo step.
    pub fn remove_template_place(
        &mut self,
        clip: &SegmentId,
        slot: &SegmentId,
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), clip)?;
        let requests = template_remove_place_requests(self.draft(), clip, slot)
            .map_err(|error| refused(&error.to_string()))?;
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    pub(crate) fn inside_edit(
        &mut self,
        clip: &SegmentId,
        changes: &[Request],
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), clip)?;
        let requests = template_inside_requests(self.draft(), clip, changes)
            .map_err(|error| refused(&error.to_string()))?;
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Build a fill with `build`, which may copy files in, draw again the
    /// freeze frames that follow it, and store it as one undo step. On any
    /// failure the copied files are taken back out.
    pub(crate) fn fill_template(
        &mut self,
        clip: &SegmentId,
        build: impl FnOnce(&mut Self, &mut Vec<PathBuf>) -> Result<TemplateFill, FfiError>,
    ) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), clip)?;
        let mut copied = Vec::new();
        let filled = (|| {
            let fill = build(self, &mut copied)?;
            let mut requests = template_clip_fill_requests(self.draft(), clip, &fill)
                .map_err(|error| refused(&error.to_string()))?;
            if requests.is_empty() {
                return Ok(());
            }
            for follow in cutlass_editor::template_freeze_follows(self.draft(), clip, &requests) {
                let (image, file) = self.draw_freeze(&follow)?;
                copied.push(file);
                let stored = image.path.clone();
                cutlass_editor::follow_freeze(&mut requests, follow, image);
                media::mark_copies(&mut requests, &[&stored]);
            }
            self.apply(self.revision(), &requests)?;
            Ok(())
        })();
        if filled.is_err() {
            for file in copied {
                let _ = std::fs::remove_file(file);
            }
        }
        filled
    }

    fn draw_freeze(
        &self,
        follow: &cutlass_editor::FreezeFollow,
    ) -> Result<(cutlass_editor::FreezeImage, PathBuf), FfiError> {
        let source = self.media_file(&follow.freeze.source_material_path)?;
        let image = cutlass_eval::freeze_image(
            self.preview.readers(),
            &crate::export::encoders(),
            &source,
            follow.freeze.timestamp,
        )
        .ok_or_else(|| refused("the clip's frame could not be read"))?;
        let name = format!(
            "freeze-{}-{}.png",
            follow.still,
            follow.freeze.timestamp.0 / 1000
        );
        let (stored, written) =
            media::write_in(self.root(), &name, &image.png, &self.taken_names())?;
        let size = |side: u32| i32::try_from(side).unwrap_or(i32::MAX);
        Ok((
            cutlass_editor::FreezeImage {
                path: stored,
                width: size(image.width),
                height: size(image.height),
            },
            written,
        ))
    }

    /// Probe `source`, copy it into the project and build its library
    /// record without adding it. Its id is new to the project, to what
    /// template clip `clip` holds, and to `more`, records built earlier in
    /// the same fill.
    pub(crate) fn read_into(
        &mut self,
        clip: &SegmentId,
        source: &Path,
        copied: &mut Vec<PathBuf>,
        more: &[MaterialId],
    ) -> Result<Read, FfiError> {
        let probed: Probed =
            cutlass_probe::probe(source).map_err(|error| refused(&error.to_string()))?;
        media::check(&probed)?;
        let mut taken = media::ids(self.draft());
        if let Some((_, inside)) = template_clip(self.draft(), clip) {
            taken.extend(media::ids(inside));
        }
        taken.extend(more.iter().map(|id| id.as_str().to_owned()));
        let id = media::fresh(&taken, "mat");
        let (stored, copy) = media::copy_in(self.root(), source, &self.taken_names())?;
        copied.push(copy);
        Ok(match media::imported(&id, stored, probed) {
            ImportedMedium::Video(material) => Read::Picture(material),
            ImportedMedium::Audio(material) => Read::Sound(material),
            _ => return Err(refused("the file is not a picture or a sound")),
        })
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::SegmentId;

    use crate::tests::{Roots, Temp, fixture, still};
    use crate::{PhoneHost, PhoneTemplateMark};

    #[test]
    fn a_marked_project_saved_and_used_fills_its_slot_in_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let clip = host.draft().tracks[0].segments[0].id.clone();
        assert_eq!(host.template_mark(&clip), PhoneTemplateMark::None);
        host.set_template_mark(&clip, PhoneTemplateMark::Slot)
            .unwrap();
        assert_eq!(host.template_mark(&clip), PhoneTemplateMark::Slot);
        host.save().unwrap();
        drop(host);

        let templates = temp.path.join("templates");
        let template =
            crate::save_as_template(&temp.path.join("project"), &templates, "Mine", "Own").unwrap();
        let used = crate::use_template(&template, &temp.path.join("projects")).unwrap();
        let bundle = temp.path.join("bundle");
        let cache = temp.path.join("cache");
        let mut host = PhoneHost::open(&used, &bundle, &cache, 0).unwrap();
        let clip = SegmentId::new("template-clip-1");
        let view = host.template_view(&clip).unwrap();
        assert_eq!(view.name, "Mine");
        let name = host.lanes()[0].clips[0].name.clone();
        assert_eq!(name, "Mine · 1 clip to be replaced");
        assert_eq!(host.clip_bar(&clip), Some(crate::Bar::TemplateClip));
        assert_eq!(view.slots.len(), 1);
        assert_eq!(view.unfilled, 1);
        assert!(
            view.slots[0]
                .file
                .as_ref()
                .is_some_and(|file| file.is_file())
        );
        assert_eq!(
            host.template_badge(&clip).as_deref(),
            Some("1 clip to be replaced")
        );

        let slot = view.slots[0].slot.segment_id.clone();
        let poster = host.template_poster(&clip, &slot, 8).unwrap();
        assert_eq!(poster.width.max(poster.height), 8);
        assert_eq!(
            poster.rgba.len(),
            (poster.width * poster.height * 4) as usize
        );
        host.fill_template_slot(&clip, &slot, &fixture("pattern.jpg"))
            .unwrap();
        let view = host.template_view(&clip).unwrap();
        assert_eq!(view.unfilled, 0);
        assert!(view.slots[0].slot.filled);
        assert_eq!(
            host.template_badge(&clip).as_deref(),
            Some("All clips replaced")
        );
        host.undo().unwrap();
        assert_eq!(host.template_view(&clip).unwrap().unfilled, 1);

        assert!(
            host.fill_template_slot(&clip, &slot, &fixture("unknown.bin"))
                .is_err()
        );
        assert!(host.template_view(&SegmentId::new("nope")).is_none());
    }

    #[test]
    fn the_music_goes_as_loud_as_a_clip() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        for probed in [
            still(2_000_000),
            crate::Probed::Audio {
                duration: 2_000_000,
            },
        ] {
            let id = host.import_probed(&fixture("pattern.png"), probed).unwrap();
            host.append(&id).unwrap();
        }
        let marks: Vec<_> = host
            .draft()
            .tracks
            .iter()
            .map(|track| {
                let mark = if track.is_main() {
                    PhoneTemplateMark::Slot
                } else {
                    PhoneTemplateMark::Music
                };
                (track.segments[0].id.clone(), mark)
            })
            .collect();
        for (clip, mark) in marks {
            host.set_template_mark(&clip, mark).unwrap();
        }
        host.save().unwrap();
        drop(host);
        let templates = temp.path.join("templates");
        let template =
            crate::save_as_template(&temp.path.join("project"), &templates, "Mine", "").unwrap();
        let used = crate::use_template(&template, &temp.path.join("projects")).unwrap();
        let (bundle, cache) = (temp.path.join("bundle"), temp.path.join("cache"));
        let mut host = PhoneHost::open(&used, &bundle, &cache, 0).unwrap();
        let clip = SegmentId::new("template-clip-1");
        let loud = |host: &PhoneHost| host.template_result(&clip).unwrap().music.unwrap().volume;
        for (asked, kept) in [(7.5, 7.5), (99.0, cutlass_editor::MAX_VOLUME), (-1.0, 0.0)] {
            host.set_template_music_volume(&clip, asked).unwrap();
            assert_eq!(loud(&host), kept);
        }
        assert!(host.set_template_music_volume(&clip, f64::NAN).is_err());
        assert_eq!(loud(&host), 0.0);
    }
}
