//! The phone's tool bars: which tools each bar holds, in order, and which of
//! them work yet.
//!
//! Every shell draws the same bars from this list and maps a tool to its own
//! icon. A tool that does not work yet still shows, so the layout is final,
//! and says so when tapped. A tool that opens another bar names it.

use cutlass_model::TrackType;

/// A tool bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bar {
    /// Nothing selected.
    Root,
    /// A clip on the main row.
    MainClip,
    /// A picture clip on any other row.
    OverlayClip,
    /// A sound clip.
    AudioClip,
    /// A text clip.
    TextClip,
    /// A filter layer.
    FilterClip,
    /// An adjustment layer.
    AdjustClip,
    /// Any other clip: an effect.
    OtherClip,
    /// A sticker.
    StickerClip,
    /// A shape or a pen drawing on a sticker row.
    ShapeClip,
    /// A template: one closed clip whose places the person fills.
    TemplateClip,
    /// A compound clip: clips put together to play as one.
    CompoundClip,
    /// A caption: a title on a caption lane, with its list and presets.
    CaptionClip,
    /// Clips picked with Multi-select, acted on together.
    Picked,
    Audio,
    Text,
    Effects,
    Overlay,
    /// The tools that shape the sound of the clip picked: one tool on its
    /// bar opens them, so six do not crowd it.
    Sound,
}

/// One tool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolId {
    Edit,
    Audio,
    Text,
    Effects,
    Overlay,
    Captions,
    Filters,
    Adjust,
    Stickers,
    AspectRatio,
    Background,
    Split,
    Volume,
    Speed,
    Animations,
    Delete,
    Duplicate,
    Replace,
    Crop,
    Mirror,
    Rotate,
    Reverse,
    Freeze,
    ExtractAudio,
    Fade,
    Opacity,
    Beats,
    Unlink,
    Splice,
    AddOverlay,
    ImportSound,
    Record,
    AddText,
    EditText,
    Draw,
    VideoEffects,
    ShapeStyle,
    Mask,
    /// Place, size and turn by number.
    Basic,
    /// Up or down among the clips it overlaps.
    Layers,
    /// Pick more clips to act on together.
    MultiSelect,
    /// Leave Multi-select with nothing picked.
    DeselectAll,
    /// An effect clip's own sliders and Save as preset.
    EffectSettings,
    /// What an effect clip runs over: every video, the main video or one
    /// overlay.
    EffectTarget,
    /// Key a colour out of a picture.
    ChromaKey,
    /// Steady a shaky video.
    Stabilize,
    /// Take the background off: automatically, or what taps and strokes keep.
    RemoveBg,
    /// Take an object out of a video and fill where it was.
    AiRemove,
    /// Touch up the skin of the faces in a video or a photo.
    Retouch,
    /// Follow a face, body, hand or picked region of the video underneath.
    Tracking,
    /// Remove flicker from a video.
    Deflicker,
    /// Cut a video to another shape around its subject.
    AutoReframe,
    /// Mark a sound's beats.
    AutoBeats,
    Template,
    TemplateMark,
    Compound,
    OpenCompound,
    Ungroup,
    /// Every caption on the lane as a list to edit, add to and search.
    CaptionList,
    /// Looks that style a caption, or every main caption, at once.
    CaptionPresets,
    /// Say a text clip's words, or every caption on a caption's list, in
    /// a voice made on the device, as sound under them.
    TextToSpeech,
    /// Slide a clip's media under it: same place, same length.
    Slip,
    /// Draw a compound clip's clips straight onto the canvas.
    Frameless,
    /// Open the tools that shape a clip's sound.
    Sound,
    /// Bring a clip's sound to one loudness.
    Normalize,
    /// Play one side of a clip's sound in both ears.
    FillChannel,
    /// Make a clip's sound another voice.
    VoiceChanger,
    /// Take hum, hiss and the room out of a clip's sound.
    ReduceNoise,
    /// Make the voice in a clip's sound fuller and clearer.
    EnhanceVoice,
    /// Put the voice in a clip's sound on a clip of its own.
    IsolateVoice,
}

/// A tool as a bar shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tool {
    pub id: ToolId,
    pub label: &'static str,
    /// It works on the phone today.
    pub ready: bool,
    /// The bar it opens instead of acting.
    pub opens: Option<Bar>,
}

const fn ready(id: ToolId, label: &'static str) -> Tool {
    Tool {
        id,
        label,
        ready: true,
        opens: None,
    }
}

const fn opens(id: ToolId, label: &'static str, bar: Bar) -> Tool {
    Tool {
        id,
        label,
        ready: true,
        opens: Some(bar),
    }
}

use ToolId as T;

const ROOT: &[Tool] = &[
    ready(T::Edit, "Edit"),
    opens(T::Audio, "Audio", Bar::Audio),
    opens(T::Text, "Text", Bar::Text),
    opens(T::Effects, "Effects", Bar::Effects),
    opens(T::Overlay, "Overlay", Bar::Overlay),
    ready(T::Captions, "Captions"),
    ready(T::Filters, "Filters"),
    ready(T::Adjust, "Adjust"),
    ready(T::Stickers, "Stickers"),
    ready(T::AspectRatio, "Ratio"),
    ready(T::Background, "Background"),
];

const MAIN_CLIP: &[Tool] = &[
    ready(T::Split, "Split"),
    ready(T::Volume, "Volume"),
    ready(T::Speed, "Speed"),
    ready(T::Slip, "Slip"),
    ready(T::Animations, "Animations"),
    ready(T::Basic, "Basic"),
    ready(T::Effects, "Effects"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::Crop, "Crop"),
    ready(T::Mask, "Mask"),
    ready(T::ChromaKey, "Chroma key"),
    ready(T::RemoveBg, "Remove BG"),
    ready(T::AiRemove, "AI remove"),
    ready(T::Retouch, "Retouch"),
    ready(T::Mirror, "Mirror"),
    ready(T::Rotate, "Rotate"),
    ready(T::Opacity, "Opacity"),
    ready(T::Fade, "Fade"),
    opens(T::Sound, "Sound", Bar::Sound),
    ready(T::Reverse, "Reverse"),
    ready(T::Stabilize, "Stabilize"),
    ready(T::Deflicker, "Remove flicker"),
    ready(T::AutoReframe, "Auto reframe"),
    ready(T::Freeze, "Freeze"),
    ready(T::ExtractAudio, "Extract audio"),
    ready(T::Filters, "Filters"),
    ready(T::Adjust, "Adjust"),
    ready(T::Replace, "Replace"),
    ready(T::Unlink, "Link"),
    ready(T::MultiSelect, "Multi-select"),
    ready(T::TemplateMark, "Template mark"),
];

const OVERLAY_CLIP: &[Tool] = &[
    ready(T::Split, "Split"),
    ready(T::Volume, "Volume"),
    ready(T::Speed, "Speed"),
    ready(T::Slip, "Slip"),
    ready(T::Splice, "To main"),
    ready(T::Animations, "Animations"),
    ready(T::Basic, "Basic"),
    ready(T::Layers, "Layers"),
    ready(T::Tracking, "Tracking"),
    ready(T::Effects, "Effects"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::Crop, "Crop"),
    ready(T::Mask, "Mask"),
    ready(T::ChromaKey, "Chroma key"),
    ready(T::RemoveBg, "Remove BG"),
    ready(T::AiRemove, "AI remove"),
    ready(T::Retouch, "Retouch"),
    ready(T::Mirror, "Mirror"),
    ready(T::Rotate, "Rotate"),
    ready(T::Opacity, "Opacity"),
    ready(T::Fade, "Fade"),
    opens(T::Sound, "Sound", Bar::Sound),
    ready(T::Reverse, "Reverse"),
    ready(T::Stabilize, "Stabilize"),
    ready(T::Deflicker, "Remove flicker"),
    ready(T::AutoReframe, "Auto reframe"),
    ready(T::Freeze, "Freeze"),
    ready(T::Filters, "Filters"),
    ready(T::Adjust, "Adjust"),
    ready(T::Replace, "Replace"),
    ready(T::Unlink, "Link"),
    ready(T::MultiSelect, "Multi-select"),
    ready(T::TemplateMark, "Template mark"),
];

const AUDIO_CLIP: &[Tool] = &[
    ready(T::Split, "Split"),
    ready(T::Volume, "Volume"),
    ready(T::Speed, "Speed"),
    ready(T::Slip, "Slip"),
    ready(T::Fade, "Fade"),
    opens(T::Sound, "Sound", Bar::Sound),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::Beats, "Beats"),
    ready(T::AutoBeats, "Auto beats"),
    ready(T::Reverse, "Reverse"),
    ready(T::Replace, "Replace"),
    ready(T::Unlink, "Link"),
    ready(T::MultiSelect, "Multi-select"),
    ready(T::TemplateMark, "Template mark"),
];

const TEXT_CLIP: &[Tool] = &[
    ready(T::EditText, "Edit"),
    ready(T::Split, "Split"),
    ready(T::TextToSpeech, "Text to speech"),
    ready(T::Animations, "Animations"),
    ready(T::Basic, "Basic"),
    ready(T::Layers, "Layers"),
    ready(T::Tracking, "Tracking"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::Unlink, "Link"),
    ready(T::MultiSelect, "Multi-select"),
    ready(T::TemplateMark, "Template mark"),
];

const CAPTION_CLIP: &[Tool] = &[
    ready(T::EditText, "Edit"),
    ready(T::CaptionList, "Captions"),
    ready(T::CaptionPresets, "Presets"),
    ready(T::TextToSpeech, "Text to speech"),
    ready(T::Split, "Split"),
    ready(T::Animations, "Animations"),
    ready(T::Basic, "Basic"),
    ready(T::Layers, "Layers"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const FILTER_CLIP: &[Tool] = &[
    ready(T::Filters, "Filter"),
    ready(T::Split, "Split"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const ADJUST_CLIP: &[Tool] = &[
    ready(T::Adjust, "Adjust"),
    ready(T::Split, "Split"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const OTHER_CLIP: &[Tool] = &[
    ready(T::EffectSettings, "Settings"),
    ready(T::EffectTarget, "Applies to"),
    ready(T::Split, "Split"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const STICKER_CLIP: &[Tool] = &[
    ready(T::Split, "Split"),
    ready(T::Animations, "Animations"),
    ready(T::Basic, "Basic"),
    ready(T::Layers, "Layers"),
    ready(T::Tracking, "Tracking"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::Unlink, "Link"),
    ready(T::MultiSelect, "Multi-select"),
];

const TEMPLATE_CLIP: &[Tool] = &[
    ready(T::Template, "Template"),
    ready(T::Split, "Split"),
    ready(T::Volume, "Volume"),
    ready(T::Speed, "Speed"),
    ready(T::Animations, "Animations"),
    ready(T::Effects, "Effects"),
    ready(T::Filters, "Filters"),
    ready(T::Adjust, "Adjust"),
    ready(T::Opacity, "Opacity"),
    ready(T::Fade, "Fade"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const COMPOUND_CLIP: &[Tool] = &[
    ready(T::OpenCompound, "Edit inside"),
    ready(T::Ungroup, "Ungroup"),
    ready(T::Frameless, "Frameless"),
    ready(T::Split, "Split"),
    ready(T::Volume, "Volume"),
    ready(T::Speed, "Speed"),
    ready(T::Animations, "Animations"),
    ready(T::Basic, "Basic"),
    ready(T::Effects, "Effects"),
    ready(T::Filters, "Filters"),
    ready(T::Adjust, "Adjust"),
    ready(T::Opacity, "Opacity"),
    ready(T::Fade, "Fade"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const SHAPE_CLIP: &[Tool] = &[
    ready(T::ShapeStyle, "Style"),
    ready(T::Split, "Split"),
    ready(T::Basic, "Basic"),
    ready(T::Layers, "Layers"),
    ready(T::Tracking, "Tracking"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::MultiSelect, "Multi-select"),
];

const PICKED: &[Tool] = &[
    ready(T::DeselectAll, "Deselect all"),
    ready(T::Delete, "Delete"),
    ready(T::Duplicate, "Duplicate"),
    ready(T::Compound, "Compound clip"),
];

const AUDIO: &[Tool] = &[
    ready(T::ImportSound, "Sounds"),
    ready(T::ExtractAudio, "Extract"),
];

const TEXT: &[Tool] = &[
    ready(T::AddText, "Add text"),
    ready(T::Captions, "Captions"),
    ready(T::Stickers, "Stickers"),
    ready(T::Draw, "Draw"),
];

const EFFECTS: &[Tool] = &[ready(T::VideoEffects, "Video effects")];

const OVERLAY: &[Tool] = &[ready(T::AddOverlay, "Add overlay")];

const SOUND: &[Tool] = &[
    ready(T::Normalize, "Normalize"),
    ready(T::VoiceChanger, "Voice changer"),
    ready(T::EnhanceVoice, "Enhance voice"),
    ready(T::ReduceNoise, "Reduce noise"),
    ready(T::IsolateVoice, "Isolate voice"),
    ready(T::FillChannel, "Fill channel"),
];

/// The tools on `bar`, in order.
#[must_use]
pub fn tools(bar: Bar) -> &'static [Tool] {
    match bar {
        Bar::Root => ROOT,
        Bar::MainClip => MAIN_CLIP,
        Bar::OverlayClip => OVERLAY_CLIP,
        Bar::AudioClip => AUDIO_CLIP,
        Bar::TextClip => TEXT_CLIP,
        Bar::FilterClip => FILTER_CLIP,
        Bar::AdjustClip => ADJUST_CLIP,
        Bar::OtherClip => OTHER_CLIP,
        Bar::StickerClip => STICKER_CLIP,
        Bar::ShapeClip => SHAPE_CLIP,
        Bar::TemplateClip => TEMPLATE_CLIP,
        Bar::CompoundClip => COMPOUND_CLIP,
        Bar::CaptionClip => CAPTION_CLIP,
        Bar::Picked => PICKED,
        Bar::Audio => AUDIO,
        Bar::Text => TEXT,
        Bar::Effects => EFFECTS,
        Bar::Overlay => OVERLAY,
        Bar::Sound => SOUND,
    }
}

/// The bar for a clip selected on a row of `kind`. A shape on a sticker
/// row takes [`Bar::ShapeClip`] instead; the row alone cannot say so.
#[must_use]
pub fn clip_bar(kind: TrackType, main: bool) -> Bar {
    match kind {
        TrackType::Video if main => Bar::MainClip,
        TrackType::Video => Bar::OverlayClip,
        TrackType::Audio => Bar::AudioClip,
        TrackType::Text => Bar::TextClip,
        TrackType::Filter => Bar::FilterClip,
        TrackType::Adjust => Bar::AdjustClip,
        TrackType::Sticker => Bar::StickerClip,
        _ => Bar::OtherClip,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    const BARS: [Bar; 19] = [
        Bar::Root,
        Bar::MainClip,
        Bar::OverlayClip,
        Bar::AudioClip,
        Bar::TextClip,
        Bar::FilterClip,
        Bar::AdjustClip,
        Bar::OtherClip,
        Bar::StickerClip,
        Bar::ShapeClip,
        Bar::TemplateClip,
        Bar::CompoundClip,
        Bar::CaptionClip,
        Bar::Picked,
        Bar::Audio,
        Bar::Text,
        Bar::Effects,
        Bar::Overlay,
        Bar::Sound,
    ];

    #[test]
    fn text_and_caption_clips_offer_text_to_speech_and_sound_clips_do_not() {
        let has = |bar| tools(bar).iter().any(|tool| tool.id == T::TextToSpeech);
        assert!(has(Bar::TextClip) && has(Bar::CaptionClip));
        for bar in BARS {
            if !matches!(bar, Bar::TextClip | Bar::CaptionClip) {
                assert!(!has(bar), "{bar:?}");
            }
        }
    }

    #[test]
    fn every_bar_has_tools_once_each_with_a_label() {
        for bar in BARS {
            let list = tools(bar);
            assert!(!list.is_empty(), "{bar:?}");
            let ids: HashSet<_> = list.iter().map(|tool| tool.id).collect();
            assert_eq!(ids.len(), list.len(), "{bar:?} repeats a tool");
            assert!(list.iter().all(|tool| !tool.label.trim().is_empty()));
        }
    }

    #[test]
    fn a_tool_that_opens_a_bar_opens_a_bar_with_no_way_back_to_itself() {
        for bar in BARS {
            for tool in tools(bar) {
                if let Some(next) = tool.opens {
                    assert!(tool.ready, "{:?} opens a bar but is not ready", tool.id);
                    assert_ne!(next, bar);
                    assert!(tools(next).iter().all(|inner| inner.opens.is_none()));
                }
            }
        }
    }

    #[test]
    fn every_clip_bar_can_delete_and_split() {
        for bar in [
            Bar::MainClip,
            Bar::OverlayClip,
            Bar::AudioClip,
            Bar::TextClip,
            Bar::FilterClip,
            Bar::AdjustClip,
            Bar::OtherClip,
            Bar::ShapeClip,
            Bar::TemplateClip,
            Bar::CompoundClip,
            Bar::CaptionClip,
        ] {
            for id in [ToolId::Split, ToolId::Delete] {
                assert!(
                    tools(bar).iter().any(|tool| tool.id == id && tool.ready),
                    "{bar:?} lacks {id:?}"
                );
            }
        }
    }

    #[test]
    fn clips_with_media_slip_and_compounds_go_frameless() {
        let has = |bar: Bar, id: ToolId| tools(bar).iter().any(|tool| tool.id == id && tool.ready);
        for bar in [Bar::MainClip, Bar::OverlayClip, Bar::AudioClip] {
            assert!(has(bar, ToolId::Slip), "{bar:?} lacks Slip");
        }
        for bar in [
            Bar::TextClip,
            Bar::StickerClip,
            Bar::CompoundClip,
            Bar::TemplateClip,
        ] {
            assert!(!has(bar, ToolId::Slip), "{bar:?} has no media to slip");
        }
        assert!(has(Bar::CompoundClip, ToolId::Frameless));
        assert!(!has(Bar::MainClip, ToolId::Frameless));
        // Retouch is for a video or a photo, on the main row or over it.
        for bar in [Bar::MainClip, Bar::OverlayClip] {
            assert!(has(bar, ToolId::Retouch), "{bar:?} lacks Retouch");
        }
        for bar in [
            Bar::AudioClip,
            Bar::TextClip,
            Bar::StickerClip,
            Bar::AdjustClip,
        ] {
            assert!(!has(bar, ToolId::Retouch), "{bar:?} has no face");
        }
        // The Basic page holds Move blur, so every picture bar opens it.
        for bar in [
            Bar::MainClip,
            Bar::OverlayClip,
            Bar::CompoundClip,
            Bar::TextClip,
        ] {
            assert!(has(bar, ToolId::Basic), "{bar:?} lacks Basic");
        }
    }

    #[test]
    fn a_video_on_main_or_over_it_freezes_a_frame() {
        let has = |bar: Bar, id: ToolId| tools(bar).iter().any(|tool| tool.id == id && tool.ready);
        for bar in [Bar::MainClip, Bar::OverlayClip] {
            assert!(has(bar, ToolId::Freeze), "{bar:?} lacks Freeze");
        }
        for bar in [
            Bar::AudioClip,
            Bar::TextClip,
            Bar::StickerClip,
            Bar::AdjustClip,
        ] {
            assert!(!has(bar, ToolId::Freeze), "{bar:?} has no frame to hold");
        }
    }

    #[test]
    fn a_clip_with_a_sound_of_its_own_opens_the_sound_tools_from_one_tool() {
        let sound = [
            ToolId::Normalize,
            ToolId::VoiceChanger,
            ToolId::EnhanceVoice,
            ToolId::ReduceNoise,
            ToolId::IsolateVoice,
            ToolId::FillChannel,
        ];
        let ids = |bar: Bar| tools(bar).iter().map(|tool| tool.id).collect::<Vec<_>>();
        assert_eq!(ids(Bar::Sound), sound);
        assert!(tools(Bar::Sound).iter().all(|tool| tool.ready));
        for bar in [Bar::MainClip, Bar::OverlayClip, Bar::AudioClip] {
            let list = tools(bar);
            // One tool, next to Fade, and none of the six beside it.
            let at = list.iter().position(|tool| tool.id == ToolId::Sound);
            let fade = list.iter().position(|tool| tool.id == ToolId::Fade);
            assert!(at.is_some(), "{bar:?} lacks Sound");
            assert_eq!(at, fade.map(|fade| fade + 1), "{bar:?}");
            assert_eq!(at.and_then(|at| list[at].opens), Some(Bar::Sound));
            assert!(list.iter().all(|tool| !sound.contains(&tool.id)), "{bar:?}");
        }
        // A compound's sound is changed on the clips inside it, and text
        // has none.
        for bar in [Bar::CompoundClip, Bar::TextClip, Bar::StickerClip] {
            assert!(!ids(bar).contains(&ToolId::Sound), "{bar:?} has Sound");
        }
    }

    #[test]
    fn a_row_picks_its_clip_bar() {
        assert_eq!(clip_bar(TrackType::Video, true), Bar::MainClip);
        assert_eq!(clip_bar(TrackType::Video, false), Bar::OverlayClip);
        assert_eq!(clip_bar(TrackType::Audio, false), Bar::AudioClip);
        assert_eq!(clip_bar(TrackType::Text, false), Bar::TextClip);
        assert_eq!(clip_bar(TrackType::Filter, false), Bar::FilterClip);
        assert_eq!(clip_bar(TrackType::Adjust, false), Bar::AdjustClip);
        assert_eq!(clip_bar(TrackType::Effect, false), Bar::OtherClip);
    }
}
