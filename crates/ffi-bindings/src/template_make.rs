//! Making a template from the open project, for the phones: its clips,
//! texts and sounds, what a tap does to them, and saving it.

use cutlass_ffi::{Micros, SegmentId, TemplateRules, TemplateSave};

use crate::{Editor, EditorError};

/// A photo or video clip of the project.
#[derive(Clone, Debug, uniffi::Record)]
pub struct MakeClip {
    pub clip_id: String,
    /// The person using the template puts their own media here.
    pub replaceable: bool,
    /// Linked clips share a number, from 0; nil for a clip alone.
    pub link: Option<u32>,
    /// The other clips linked to it, by their place from 0.
    pub linked: Vec<u32>,
    pub start_us: i64,
    /// The seconds it plays, as its tile says them, such as `3.9s`.
    pub length: String,
}

/// A text clip of the project.
#[derive(Clone, Debug, uniffi::Record)]
pub struct MakeText {
    pub clip_id: String,
    pub words: String,
    /// The person using the template may change its words.
    pub editable: bool,
    /// The middle of it, where it shows in full.
    pub middle_us: i64,
}

/// A sound clip of the project.
#[derive(Clone, Debug, uniffi::Record)]
pub struct MakeSound {
    pub clip_id: String,
    pub name: String,
    /// The person using the template may swap it: one sound at most.
    pub swappable: bool,
    pub start_us: i64,
    /// The seconds it plays, such as `3.9s`.
    pub length: String,
}

/// What of the open project a template can let a person change.
#[derive(Clone, Debug, uniffi::Record)]
pub struct TemplateMaking {
    pub clips: Vec<MakeClip>,
    pub texts: Vec<MakeText>,
    pub sounds: Vec<MakeSound>,
}

fn number(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

#[uniffi::export]
impl Editor {
    /// What of the open project a template can let a person change.
    pub fn template_making(&self) -> Result<TemplateMaking, EditorError> {
        self.run(|host| {
            let making = host.template_making();
            TemplateMaking {
                clips: making
                    .clips
                    .into_iter()
                    .map(|clip| MakeClip {
                        clip_id: clip.clip.as_str().to_owned(),
                        replaceable: clip.replaceable,
                        link: clip.link.map(number),
                        linked: clip.linked.into_iter().map(number).collect(),
                        start_us: clip.start.0,
                        length: cutlass_ffi::place_length(clip.length),
                    })
                    .collect(),
                texts: making
                    .texts
                    .into_iter()
                    .map(|text| MakeText {
                        clip_id: text.clip.as_str().to_owned(),
                        words: text.words,
                        editable: text.editable,
                        middle_us: text.middle.0,
                    })
                    .collect(),
                sounds: making
                    .sounds
                    .into_iter()
                    .map(|sound| MakeSound {
                        clip_id: sound.clip.as_str().to_owned(),
                        name: sound.name,
                        swappable: sound.swappable,
                        start_us: sound.start.0,
                        length: cutlass_ffi::place_length(sound.length),
                    })
                    .collect(),
            }
        })
    }

    /// The picture of photo or video clip `clip_id` as it starts, `side`
    /// pixels on its long side; nil when its file cannot be read.
    pub fn making_poster(
        &self,
        clip_id: String,
        side: u32,
    ) -> Result<Option<crate::Frame>, EditorError> {
        self.run(move |host| {
            host.making_poster(&SegmentId::new(clip_id), side)
                .map(|picture| crate::Frame {
                    width: picture.width,
                    height: picture.height,
                    rgba: picture.rgba,
                })
        })
    }

    /// Let the person using the template replace the clip, or not. A clip
    /// that shows the same thing as a replaceable one is linked to it.
    pub fn set_replaceable(&self, clip_id: String, on: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_replaceable(&SegmentId::new(clip_id), on))
    }

    /// [`Self::set_replaceable`] for every clip, as one undo step.
    pub fn set_all_replaceable(&self, on: bool) -> Result<(), EditorError> {
        self.edit(move |host| host.set_all_replaceable(on))
    }

    /// Link the clips, so one photo or video fills them all.
    pub fn link_replaceable(&self, clip_ids: Vec<String>) -> Result<(), EditorError> {
        let clips: Vec<SegmentId> = clip_ids.into_iter().map(SegmentId::new).collect();
        self.edit(move |host| host.link_replaceable(&clips))
    }

    /// Take each of the clips out of the clips it is linked to.
    pub fn unlink_replaceable(&self, clip_ids: Vec<String>) -> Result<(), EditorError> {
        let clips: Vec<SegmentId> = clip_ids.into_iter().map(SegmentId::new).collect();
        self.edit(move |host| host.unlink_replaceable(&clips))
    }

    /// Save the open project, then save it as a template named `name`, its
    /// card drawn at `cover_us`, and return the template's folder.
    /// `sound` lets the videos put in it play their own sound, and
    /// `flexible` lets clips be added and taken out. A project with no
    /// replaceable clip is refused.
    pub fn save_template(
        &self,
        name: String,
        cover_us: i64,
        sound: bool,
        flexible: bool,
    ) -> Result<String, EditorError> {
        let root = self.home.templates();
        self.run(move |host| {
            let save = TemplateSave {
                name,
                category: "Mine".to_owned(),
                rules: TemplateRules {
                    flexible,
                    ..TemplateRules::default()
                },
                sound: Some(sound),
                cover: Micros(cover_us),
            };
            host.save_template(&root, &save)
        })?
        .map(|folder| folder.display().to_string())
        .map_err(EditorError::from)
    }
}
