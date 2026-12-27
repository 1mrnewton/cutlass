//! The calls SwiftUI and Compose make.
//!
//! Desktop does not use this crate. A phone shell opens one project folder,
//! applies the same session requests the desktop applies, and looks up a
//! bundled or cached file. Playback here is the playhead and the audio
//! output. Seeking a picture needs a device the shell constructs; this crate
//! does not construct one.

#![forbid(unsafe_code)]

mod about;
mod ai;
mod animate;
mod blend;
mod cache;
mod canvas;
mod captions;
mod card;
mod chroma;
mod clean_voice;
mod clip;
mod clip_sound;
mod codecs;
mod compound;
mod content;
mod cover;
mod effect;
mod error;
mod export;
mod gpu;
mod grade;
mod home;
mod host;
mod keys;
mod language;
mod layer;
mod leftover;
mod library_pick;
mod library_reuse;
mod link;
mod look;
mod mask;
mod mastering;
mod media;
mod missing;
mod move_blur;
mod picks;
mod place;
mod player;
mod preview;
mod preview_bench;
mod project;
mod project_list;
mod retouch;
mod screen;
mod shape;
mod slip;
mod speech;
mod speed;
mod stable;
mod stage;
mod strip;
mod strip_touch;
mod template;
mod template_make;
mod template_pick;
mod template_result;
mod text;
mod text_catalog;
mod tile;
mod timeline;
pub mod timing;
mod track;
mod transition;
mod undo;
mod voice;
mod writer;

pub use about::{PHONE_LICENSE, PhoneNotice, notice_text, phone_notices};
pub use ai::{
    Flicker, MADE_ELSEWHERE, PhoneAiJob, ai_compute, ai_model_ready, download_ai_model,
    set_ai_device,
};
pub use animate::{
    AnimationSide, PhoneAnimation, PhoneAnimationPreset, PhoneAnimations, animation_choices,
    animation_presets,
};
pub use blend::{PhoneBlend, blend_modes};
pub use cache::ResourceCache;
pub use canvas::{
    BACKGROUND_BLURS, BACKGROUND_COLORS, BackgroundDesign, PhoneBackground, PhoneRatio,
    background_design_poster, background_designs, create_project_in, new_project_ratios,
    phone_background, phone_ratios,
};
pub use card::project_card;
pub use chroma::PhoneChroma;
pub use clean_voice::{PhoneCleanVoice, PhoneSweepJob, PhoneVoiceJob, UNCLEANED};
pub use clip::{CROP_RATIOS, PhoneClipState, clip_state, clockwise_quarter, crop_for};
pub use clip_sound::PhoneNormalizeJob;
pub use codecs::{decoders, readers};
pub use compound::PhoneCompoundText;
pub use content::{
    content_library, download_sticker_set, load_sticker_sets, offered_sticker_sets,
    refresh_sticker_index, remove_sticker_set,
};
pub use cover::PhoneCover;
pub use cutlass_ai::bench::time_model as time_ai_model;
pub use cutlass_ai::{AiModel, AiTool, Device as AiDevice, Job as AiJobProgress};
pub use cutlass_audio::{VOICE_CHARACTERS, VOICE_FILTERS, VoicePreset};
pub use cutlass_content::{Library as ContentLibrary, OfferedSet};
pub use cutlass_download::Http;
pub use cutlass_editor::ClipSound;
pub use cutlass_editor::RowGroup;
pub use cutlass_editor::SpeechLine;
pub use cutlass_editor::{
    Bar, CAPTION_PRESETS, CaptionRow, EVEN_CURVE, LetterCase, PRESET_CATEGORIES, Tool, ToolId,
    add_curve_point, clock, curve_height, curve_line, curve_point_near, curve_speed_of_height,
    drag_curve_point, fling_start, fling_step, remove_curve_point, speed_at, speed_position, tools,
    volume_at, volume_position,
};
pub use cutlass_effects::MattingMode;
pub use cutlass_effects::{bundled_look, look_poster};
pub use cutlass_export::{LIMITER_CEILINGS, LOUDNESS_TARGETS, video_bitrate};
pub use cutlass_logger::InitError as LogError;
pub use cutlass_model::{CleanVoice, FillChannel, Normalize, VoiceChange};
pub use cutlass_model::{EffectTarget, TrackType};
pub use cutlass_model::{FrameRate, Reframe};
pub use cutlass_model::{PatternChange, SlotTakes, TemplateRules};
pub use cutlass_picks::bench::{Bench as PickBench, profile_auto, time_pick_model};
pub use cutlass_picks::select::SelectModel;
pub use cutlass_playback::AudioHost;
pub use cutlass_probe::{ProbeError, Probed};
pub use cutlass_session::HeardBy;
pub use cutlass_session::{Arrange, Micros, SegmentId, TrackId};
pub use cutlass_speech::model::Speech;
pub use cutlass_storage::Home;
pub use cutlass_store::{
    ListedProject, ListedTemplate, TemplateSave, clear_stopped_copies, create_project,
    delete_template, duplicate_project, list_templates, listed_template, rename_project,
    save_as_template, use_template,
};
pub use cutlass_vision::{Compute, Part};
pub use effect::{
    AimClip, EffectAims, NEW_EFFECT_LENGTH, PhoneEffect, PhoneEffectControl,
    phone_effect_categories, phone_effects, phone_effects_in,
};
pub use error::FfiError;
pub use export::{
    PHONE_EXPORT_RATES, PHONE_EXPORT_SIDES, PhoneExport, PhoneExportOptions, PhoneQuality, encoders,
};
pub use gpu::{guard_gpu_pipelines, wait_for_gpu, warm_up_gpu};
pub use grade::{
    CURVE_SAMPLES, PhoneCurve, PhoneGrade, PhoneWheel, curve_shape, grade_add_point,
    grade_curve_points, grade_move_point, grade_remove_point, hsl_colors,
};
pub use home::{Glow, edited_label, project_glow};
pub use host::Commands;
pub use keys::{PhoneGraph, PhoneKeys, graphs};
pub use language::{PhoneLanguage, TextArg, TextValue, languages, set_language, text, texts};
pub use layer::{
    PhoneOwnSticker, PhoneShape, PhoneSticker, import_own_sticker, own_sticker_poster,
    phone_own_stickers, phone_shapes, phone_stickers, phone_stickers_in, remove_own_sticker,
    sticker_poster, sticker_sets,
};
pub use library_pick::{ClipPart, LibraryPick, LibraryTap, media_length};
pub use look::{
    PhoneAdjust, PhoneClipFilter, PhoneFilter, adjust_sliders, clip_filter, phone_filters,
};
pub use mask::{PhoneBrush, PhoneMask, PhoneMaskHandles, PhoneMaskShape, mask_shapes};
pub use mastering::PhoneMastering;
pub use move_blur::MAX_MOVE_BLUR;
pub use picks::{
    FOLLOW_LIMIT_MS, PhoneMattesDue, PhoneMatting, PhonePickFeature, PhonePickFor, PhonePickJob,
    PhonePickRow, PhoneRemoval, PhoneSelecting, PhoneStroke, PhoneTap, UNCUT, UNFILLED,
    UNFILLED_VIDEO, check_follow, custom_on_video, download_pick_models, follow_ms,
    load_select_model, pick_models_question, pick_models_ready, set_bench_auto_side,
};
pub use place::{LARGEST_SCALE, PhoneLayerCard, PhonePlace, PlaceChange, SMALLEST_SCALE};
pub use player::PhonePlayer;
pub use preview::{Picture, Preview};
pub use preview_bench::bench_live_previews;
pub use project::{Project, delete_project};
pub use project_list::list_projects;
pub use retouch::{NO_FACE, PhoneFaces, PhoneFacesJob, PhoneRetouch, face_detector_ready};
#[cfg(target_vendor = "apple")]
pub use screen::LayerScreen;
pub use screen::Screen;
#[cfg(target_os = "android")]
pub use screen::WindowScreen;
#[cfg(any(target_vendor = "apple", target_os = "android"))]
pub use screen::{View, ViewScreen};
pub use shape::{PhoneShapeStyle, SHAPE_STYLE_RANGES, ShapeStyleChange, ShapeStyleRanges};
pub use slip::PhoneSlip;
pub use speech::{
    DEFAULT_SPEECH_MODEL, PhoneHearing, PhoneSpeechModel, SPEECH_MODEL_QUESTION,
    decline_speech_speedup, download_speech_model, download_speech_model_of, load_speech,
    load_speech_model, set_speech_choice, speech_choice, speech_model_ready, speech_models,
};
pub use speed::{PhoneSpeed, PhoneSpeedPreset, speed_presets};
pub use stable::PhoneSteadying;
pub use stage::PhoneStage;
pub use strip::{PhoneFilm, PhoneTick, PhoneTile, PhoneWave, Strip, ruler};
pub use strip_touch::{
    DropSpot, Dropped, Grab, HeldLook, HeldPlace, HeldStart, StripAdd, StripLine, StripRow,
    StripRows, StripTouch, Tick,
};
pub use template::PhoneTemplateMark;
pub use template_make::{MakeClip, MakeSound, MakeText, PhoneTemplateMaking};
pub use template_pick::{PickItem, PickPlace, PlaceTap, TemplatePick, place_length};
pub use template_result::{
    PhoneTemplateMusic, PhoneTemplateResult, PhoneTemplateWords, ResultClip, ResultTrim,
};
pub use text::{
    NEW_TEXT_LENGTH, PhoneFont, PhoneFontAxis, PhonePattern, PhoneText, PhoneTextStyle,
    TEXT_COLORS, TEXT_STYLE_RANGES, TextStyleChange, TextStyleRanges,
};
pub use text_catalog::{
    PhoneCatalogItem, PhoneTextPreset, TextCatalog, text_catalog, text_catalog_categories,
    text_presets,
};
pub use tile::{TILE_SIDE, draw_tiles, warm_tiles};
pub use timeline::{Drag, DragSnap, Landing, PhoneClip, PhoneLane, SnapLook, Spot, phone_lanes};
pub use track::{PhoneFinding, PhoneFollowing, PhoneTrackStart, PhoneTracking, load_detector};
pub use transition::{
    PhoneCut, PhoneTransition, phone_cuts, phone_transition_categories, phone_transitions,
};
pub use undo::CLEAR_UNDO_QUESTION;
pub use voice::{
    PhoneVoice, PhoneVoiceModel, SPEECH_FASTEST, SPEECH_SLOWEST, VoiceSlot, VoiceStage, VoiceWork,
    download_voice_model, make_speech, set_voice_choice, voice_choice, voice_model, voice_sample,
    voices,
};
pub use writer::Settling;
pub use writer::settle_all as settle_saves;
#[cfg(feature = "test-support")]
pub use writer::{HeldSaves, hold_saves};

use std::path::{Path, PathBuf};

use cutlass_playback::{FaceTable, Program};
use cutlass_session::{Draft, LinkageSettings, Request, Session};
use cutlass_store::RepairNote;

/// Open the process log in `directory` and record panics in it.
///
/// A phone shell calls this once at start. The public build writes the file
/// and does not write stderr.
pub fn start_log(directory: &Path) -> Result<PathBuf, LogError> {
    let opened = cutlass_logger::init(directory);
    cutlass_logger::install_panic_hook();
    opened
}

/// `faces` with the title families that ship with the program listed
/// among them, so a phone has the same set a desktop has.
fn shipped_faces(faces: FaceTable) -> FaceTable {
    let shipped: Vec<(&str, &'static [u8])> = cutlass_fonts::files().collect();
    // New text starts in a common face of the phone's own when it has
    // one, and in the plainest shipped face when it has none.
    let mut first: Vec<&str> = cutlass_playback::PREFERRED_FACES.to_vec();
    first.extend(shipped.first().map(|(name, _)| *name));
    // The signs no face of the phone's draws are looked for last in the
    // symbol faces that ship with the program.
    let symbols: Vec<(&str, &'static [u8])> = cutlass_fonts::symbol_files().collect();
    faces
        .with_bundled(&shipped)
        .with_built_in(&symbols)
        .preferring(&first)
}

/// Give the calling thread the interface's priority.
///
/// A shell runs each [`PhoneHost`] on one thread and its interface waits for
/// the answers, so that thread must not rank below the interface. Apple
/// platforms raise it to the main thread's class; elsewhere nothing changes.
pub fn serve_the_interface() {
    #[cfg(target_vendor = "apple")]
    if !cutlass_platform_apple::run_at_interface_priority() {
        cutlass_logger::warn!("the host thread kept its priority");
    }
}

/// The open project, its session, the playhead, and the resource cache.
///
/// Save writes the session draft into the project folder, and the undo
/// history beside it, so a new open takes Undo and Redo back. A new open
/// starts the revision at zero again.
pub struct PhoneHost {
    project: Project,
    commands: Commands,
    player: PhonePlayer,
    /// The timeline is sliding under a finger or a fling: pictures do not
    /// wait for decoding, as in play. See [`Self::set_moving`].
    moving: bool,
    cache: ResourceCache,
    preview: Preview,
    strip: Strip,
    faces: FaceTable,
    /// The preview gesture in flight.
    live: Option<stage::Live>,
    /// The mask drag in flight.
    mask_live: Option<mask::LiveMask>,
    /// The title being typed into, and the revision of its last change.
    typing: Option<(SegmentId, u64)>,
    /// The title a slider is restyling, and the revision of its last change.
    styling: Option<(SegmentId, u64)>,
    /// The text looks saved with "Save as preset".
    looks: cutlass_editor::LookShelf,
    /// Where the effects saved with "Save as preset" are kept.
    effects_folder: Option<PathBuf>,
    /// The compound clips opened to edit inside, outermost first.
    outer: Vec<compound::Outer>,
    /// A caption's look and place changes reach every caption on its lane.
    all_captions: bool,
    /// How many times a compound clip was opened.
    visits: u64,
    /// The gain playback plays the project's loudness target at.
    play_gain: cutlass_export::PlayGain,
    /// The cleaned sounds whose sweep failed or was stopped, which the
    /// next sweep leaves until an export asks again.
    voices_held: std::collections::HashSet<String>,
    /// Paths in `Resources` the phone was given to write to, by
    /// [`Self::library_destination`], and has not brought in yet. Clear undo
    /// history leaves them, and a file there is the phone's own new one,
    /// brought in with no copy.
    awaited: std::collections::HashSet<PathBuf>,
    /// Paths of media and of cover pictures whose files Clear undo history
    /// removed while this project was open. The strip keeps a file's pictures and
    /// waveform by its path until the project closes, so no new media is
    /// given one of these names before then.
    retired: std::collections::HashSet<PathBuf>,
    /// When each photo library item asked about was last changed there, by
    /// its library id: see [`Self::library_file`].
    library_dates: std::collections::HashMap<String, i64>,
}

impl PhoneHost {
    /// Create an empty project and open the bundle and the cache beside it.
    ///
    /// `bundle` must already be a directory. The cache directory is created.
    /// Linkage comes from the project file: a new folder has no biz config and
    /// no pairs, so the master switch is off.
    pub fn create(
        project: &Path,
        draft_id: &str,
        bundle: &Path,
        cache: &Path,
        limit: u64,
    ) -> Result<Self, FfiError> {
        Self::from_project(Project::create(project, draft_id)?, bundle, cache, limit)
    }

    /// Open a project folder that is already on disk.
    pub fn open(project: &Path, bundle: &Path, cache: &Path, limit: u64) -> Result<Self, FfiError> {
        Self::from_project(Project::open(project)?, bundle, cache, limit)
    }

    /// Open the template at `template` to play it before it is used. Its
    /// folder is not written, and a save is refused.
    pub fn look_at_template(
        template: &Path,
        bundle: &Path,
        cache: &Path,
        limit: u64,
    ) -> Result<Self, FfiError> {
        if listed_template(template).is_none() {
            return Err(FfiError::Refused {
                reason: "this folder holds no template this version can read".to_owned(),
            });
        }
        Self::from_project(Project::look_at(template)?, bundle, cache, limit)
    }

    fn from_project(
        project: Project,
        bundle: &Path,
        cache: &Path,
        limit: u64,
    ) -> Result<Self, FfiError> {
        let mut commands = Commands::open(project.draft().clone(), project.stored_linkage());
        // Undo and Redo carry on from where they were when it was saved.
        commands.read_back_history(project.root(), project.main_timeline_id());
        let thumbnails = cache.join(cutlass_storage::THUMBNAILS);
        let cache = ResourceCache::open(bundle, cache, limit)?;
        Ok(Self {
            project,
            commands,
            player: PhonePlayer::new(),
            moving: false,
            cache,
            preview: Preview::new(),
            strip: Strip::kept_in(thumbnails),
            faces: shipped_faces(FaceTable::default()),
            live: None,
            mask_live: None,
            typing: None,
            styling: None,
            looks: cutlass_editor::LookShelf::default(),
            effects_folder: None,
            outer: Vec::new(),
            all_captions: true,
            visits: 0,
            play_gain: cutlass_export::PlayGain::default(),
            voices_held: std::collections::HashSet::new(),
            awaited: std::collections::HashSet::new(),
            retired: std::collections::HashSet::new(),
            library_dates: std::collections::HashMap::new(),
        })
    }

    /// The session draft. This is the cut `apply` changes.
    #[must_use]
    pub fn draft(&self) -> &Draft {
        self.commands.draft()
    }

    /// The revision the next apply must name.
    #[must_use]
    pub fn revision(&self) -> u64 {
        self.commands.revision()
    }

    /// Linkage loaded from the project when this host was opened.
    #[must_use]
    pub fn linkage(&self) -> LinkageSettings {
        self.commands.linkage()
    }

    /// Canonical project root.
    #[must_use]
    pub fn root(&self) -> &Path {
        self.project.root()
    }

    /// Repair notes from open. The draft was not changed to clear them.
    #[must_use]
    pub fn report(&self) -> &[RepairNote] {
        self.project.report()
    }

    /// Write the session draft into the project folder.
    pub fn save(&mut self) -> Result<(), FfiError> {
        self.project.set_draft(self.root_draft()?);
        self.project.save(&self.root_history())
    }

    /// [`Self::save`] without waiting for the disk: the folder is written on
    /// its own thread, so an edit does not stall the screen. Answers an
    /// earlier such save that failed. Closing the host waits for the write.
    pub fn save_soon(&mut self) -> Result<(), FfiError> {
        self.project.set_draft(self.root_draft()?);
        self.project.save_soon(self.root_history())
    }

    /// Wait until every save is on the disk.
    pub fn settle(&self) -> Result<(), FfiError> {
        self.project.settle()
    }

    /// The wait [`Self::settle`] does, for a caller that must not hold the
    /// host while the disk is slow.
    #[must_use]
    pub fn settling(&self) -> Settling {
        self.project.settling()
    }

    /// A path inside the project folder. A path that leaves it is refused.
    pub fn resolve(&self, relative: &Path) -> Result<PathBuf, FfiError> {
        self.project.resolve(relative)
    }

    /// One combo. A failed request leaves the draft and the revision unchanged.
    pub fn apply(&mut self, expected: u64, requests: &[Request]) -> Result<u64, FfiError> {
        self.commands.apply(expected, requests)
    }

    /// Restore the draft from before the last apply. The revision advances.
    pub fn undo(&mut self) -> Result<u64, FfiError> {
        let cover = self.draft().cover.clone();
        let revision = self.commands.undo()?;
        self.follow_cover(cover);
        Ok(revision)
    }

    /// Reapply the draft that undo removed. The revision advances again.
    pub fn redo(&mut self) -> Result<u64, FfiError> {
        let cover = self.draft().cover.clone();
        let revision = self.commands.redo()?;
        self.follow_cover(cover);
        Ok(revision)
    }

    /// Snapshot the open draft.
    pub fn begin(&mut self) -> Result<(), FfiError> {
        self.commands.begin()
    }

    /// Open a recording, or mark the transaction `begin` already opened.
    pub fn record(&mut self) -> Result<(), FfiError> {
        self.commands.record()
    }

    /// Close the transaction.
    pub fn commit(&mut self) -> Result<(), FfiError> {
        self.commands.commit()
    }

    /// Fold the open draft into the last recorded step.
    pub fn amend(&mut self) -> Result<(), FfiError> {
        self.commands.amend()
    }

    /// Put the open draft back where it was at begin or record.
    pub fn rollback(&mut self) -> Result<(), FfiError> {
        self.commands.rollback()
    }

    /// Whether record has marked the open transaction.
    #[must_use]
    pub fn is_recording(&self) -> bool {
        self.commands.is_recording()
    }

    /// The session playback borrows. Applying a request does not move the playhead.
    #[must_use]
    pub fn session(&self) -> &Session {
        self.commands.session()
    }

    /// Open this device's audio output. Until then sound goes to the
    /// software buffer, as in tests.
    pub fn open_audio(&mut self, host: AudioHost) {
        self.player.open_output(host);
    }

    /// Play from the playhead with sound. An empty cut does not play.
    pub fn play(&mut self) -> Result<(), FfiError> {
        let end = self.draft().duration;
        let gain_db = self.play_gain_db();
        let program = program(&self.commands, &self.project, &self.preview, gain_db);
        self.player.play(program, end)?;
        self.strip.set_paused(self.player.is_playing());
        Ok(())
    }

    pub fn pause(&mut self) {
        self.player.pause();
        self.strip.set_paused(false);
    }

    /// While `moving`, the timeline slides under a finger or a fling and
    /// [`Self::present`] shows a clip's last decoded picture instead of
    /// waiting for the one asked for, as in play: a far jump decodes for
    /// hundreds of milliseconds, and everything else the editor is asked
    /// (the strip's ruler and filmstrips) waited behind it. Set it false
    /// when the motion ends and present again for the exact picture.
    pub fn set_moving(&mut self, moving: bool) {
        self.moving = moving;
    }

    /// Move the playhead, held inside the cut. Playing goes on from there.
    pub fn seek(&mut self, time: Micros) {
        let end = self.draft().duration;
        let gain_db = self.play_gain_db();
        let program = program(&self.commands, &self.project, &self.preview, gain_db);
        self.player.seek(program, time, end);
    }

    /// Move a playing playhead by `elapsed` microseconds with the heard
    /// sound, and return it. Play stops at the end of the cut, and the
    /// strip's pictures and waveforms are read again, as after
    /// [`Self::pause`]. An edit made while playing is heard from the
    /// playhead on.
    pub fn tick(&mut self, elapsed: i64) -> Micros {
        let was = self.player.is_playing();
        let end = self.draft().duration;
        let gain_db = self.play_gain_db();
        let program = program(&self.commands, &self.project, &self.preview, gain_db);
        let playhead = self.player.tick(program, elapsed, end);
        if was && !self.player.is_playing() {
            self.strip.set_paused(false);
        }
        playhead
    }

    /// The playhead, in microseconds.
    #[must_use]
    pub fn playhead(&self) -> Micros {
        self.player.playhead()
    }

    #[must_use]
    pub fn is_playing(&self) -> bool {
        self.player.is_playing()
    }

    /// Probe a file the phone picked, copy it into the project, and add it to
    /// the library.
    ///
    /// Returns the new material id. A refused probe or a failed request
    /// leaves the draft unchanged and removes the copy.
    pub fn import(&mut self, source: &Path) -> Result<String, FfiError> {
        let probed = media::probe(source)?;
        self.import_probed(source, probed)
    }

    /// [`Self::import`] for an item of the phone's photo library: the
    /// material remembers `library_id`, the library's own id for it, so
    /// the media browser can mark it as used.
    pub fn import_from_library(
        &mut self,
        source: &Path,
        library_id: &str,
    ) -> Result<String, FfiError> {
        let probed = media::probe(source)?;
        self.import_probed_from(source, probed, library_id)
    }

    /// Where the phone may write a library item called `name` straight
    /// into the project, for [`Self::import_in_place`]: a free path in the
    /// project's `Resources` folder. Nothing is written, and nothing else
    /// is given the same path meanwhile: two videos picked one after the
    /// other often share a name. A file the phone puts there can also be
    /// handed to [`Self::replace_file`], [`Self::import_sound_of`] and the
    /// template fills, which then use it where it lies. When one of those
    /// refuses it, the phone removes it.
    pub fn library_destination(&mut self, name: &str) -> Result<PathBuf, FfiError> {
        let (_, path) = media::reserve_in(self.root(), name, &self.taken_names())?;
        self.awaited.insert(path.clone());
        Ok(path)
    }

    /// Bring the file at `source` into the project's `Resources` folder: by
    /// copy, or as it lies when the phone put it at a path from
    /// [`Self::library_destination`]. Every call to the phone's editor waits
    /// behind this one, so a large video must not be copied here. Returns
    /// the stored relative path and the file.
    pub(crate) fn bring_in(&mut self, source: &Path) -> Result<(String, PathBuf), FfiError> {
        if self.awaited.remove(source)
            && let Some(stored) = media::stored_in(self.root(), source)
        {
            return Ok((stored, source.to_owned()));
        }
        media::copy_in(self.root(), source, &self.taken_names())
    }

    /// Import a library item the phone wrote at `file`, a path from
    /// [`Self::library_destination`], without copying it: a large video is
    /// then written once, not twice. The material keeps `library_id`. A
    /// file anywhere but directly in the project's `Resources` folder is
    /// refused and left alone; a refused file in that folder is removed, as
    /// an import leaves no copy behind, unless the project already has it:
    /// a path from [`Self::library_file`] is brought in again this way.
    pub fn import_in_place(&mut self, file: &Path, library_id: &str) -> Result<String, FfiError> {
        let stored = media::stored_in(self.root(), file).ok_or_else(|| FfiError::Refused {
            reason: "the file is not in the project's Resources folder".to_owned(),
        })?;
        let kept = self.names_file(&stored);
        let result = self.import_placed(file, stored, library_id);
        self.awaited.remove(file);
        if result.is_err() && !kept {
            let _ = std::fs::remove_file(file);
        }
        result
    }

    /// The paths in `Resources` no new file may take though none is
    /// there: those the phone is still writing to, and those of files
    /// removed while the project is open.
    pub(crate) fn taken_names(&self) -> std::collections::HashSet<PathBuf> {
        self.awaited.union(&self.retired).cloned().collect()
    }

    fn import_placed(
        &mut self,
        file: &Path,
        stored: String,
        library_id: &str,
    ) -> Result<String, FfiError> {
        let probed = media::probe(file)?;
        media::check(&probed)?;
        let id = media::fresh(&media::ids(self.draft()), "mat");
        let request = Request::Import {
            medium: self.library_medium(media::imported(&id, stored, probed), library_id),
        };
        self.apply(self.revision(), &[request])?;
        Ok(id)
    }

    fn import_probed(&mut self, source: &Path, probed: Probed) -> Result<String, FfiError> {
        self.import_probed_from(source, probed, "")
    }

    pub(crate) fn import_probed_from(
        &mut self,
        source: &Path,
        probed: Probed,
        library_id: &str,
    ) -> Result<String, FfiError> {
        media::check(&probed)?;
        let id = media::fresh(&media::ids(self.draft()), "mat");
        let (stored, copy) = self.bring_in(source)?;
        let request = Request::Import {
            medium: self.library_medium(media::imported(&id, stored, probed), library_id),
        };
        if let Err(error) = self.apply(self.revision(), &[request]) {
            let _ = std::fs::remove_file(copy);
            return Err(error);
        }
        Ok(id)
    }

    /// Play the file at `source` in `segment_id` in place of its media,
    /// keeping the clip's place and edits, as one undo step. A picture
    /// takes a photo or video and a sound a sound; the file must be as
    /// long as the part the clip plays. A refusal leaves no copy behind.
    pub fn replace_file(&mut self, segment_id: &SegmentId, source: &Path) -> Result<(), FfiError> {
        self.replace_file_from(segment_id, source, "")
    }

    /// [`Self::replace_file`] with an item of the phone's photo library,
    /// remembering its `library_id` as [`Self::import_from_library`] does.
    pub fn replace_file_from(
        &mut self,
        segment_id: &SegmentId,
        source: &Path,
        library_id: &str,
    ) -> Result<(), FfiError> {
        let (_, track) = clip::unlocked(self.draft(), segment_id)?;
        let wants_picture = matches!(track.kind, TrackType::Video);
        if !wants_picture && track.kind != TrackType::Audio {
            return Err(FfiError::Refused {
                reason: "only a photo, video or sound clip can be replaced".to_owned(),
            });
        }
        let probed = media::probe(source)?;
        media::check(&probed)?;
        if matches!(probed, Probed::Video { .. }) != wants_picture {
            return Err(FfiError::Refused {
                reason: if wants_picture {
                    "a picture clip takes a photo or a video".to_owned()
                } else {
                    "a sound clip takes a sound".to_owned()
                },
            });
        }
        let id = media::fresh(&media::ids(self.draft()), "mat");
        let (stored, copy) = self.bring_in(source)?;
        let mut requests = vec![
            Request::Import {
                medium: self.library_medium(media::imported(&id, stored, probed), library_id),
            },
            Request::ReplaceMedia {
                segment_id: segment_id.clone(),
                material_id: cutlass_model::MaterialId::new(id),
                // A phone measures a camera path, a subject or an enhanced
                // copy only when the user turns one on, so those settings
                // do not pass to a file they were never worked out for.
                keep: cutlass_session::ReplaceKeep::Framing,
            },
        ];
        // AI remove's picks were made on the old picture: left on, they
        // would take the same spot out of the new one, and a video put in
        // a photo's place could never be exported from a phone.
        requests.extend(cutlass_editor::replaced_media_requests(
            self.draft(),
            segment_id,
        ));
        if let Err(error) = self.apply(self.revision(), &requests) {
            let _ = std::fs::remove_file(copy);
            return Err(error);
        }
        Ok(())
    }

    /// Bring in the sound of the video at `source` as a sound in the
    /// library, without its picture. Returns the new material id, for
    /// [`Self::append`]. A photo or a video with no sound is refused.
    pub fn import_sound_of(&mut self, source: &Path) -> Result<String, FfiError> {
        let probed = media::probe(source)?;
        let duration = match probed {
            Probed::Video { meta, duration, .. } if meta != cutlass_model::MetaType::Photo => {
                duration
            }
            _ => {
                return Err(FfiError::Refused {
                    reason: "pick a video to take its sound".to_owned(),
                });
            }
        };
        if !self
            .preview
            .readers()
            .carries_sound(source)
            .unwrap_or(false)
        {
            return Err(FfiError::Refused {
                reason: "the video has no sound".to_owned(),
            });
        }
        let id = media::fresh(&media::ids(self.draft()), "mat");
        let (stored, copy) = self.bring_in(source)?;
        let mut medium = media::imported(&id, stored, Probed::Audio { duration });
        if let cutlass_session::ImportedMedium::Audio(audio) = &mut medium {
            cutlass_model::MetaType::ExtractMusic
                .as_str()
                .clone_into(&mut audio.kind);
        }
        if let Err(error) = self.apply(self.revision(), &[Request::Import { medium }]) {
            let _ = std::fs::remove_file(copy);
            return Err(error);
        }
        Ok(id)
    }

    /// Add the whole of `material_id` at the end of its lane, as one undo step.
    /// A picture goes on main; a sound opens an audio lane when there is none.
    pub fn append(&mut self, material_id: &str) -> Result<SegmentId, FfiError> {
        self.append_part(material_id, None)
    }

    /// Add `part` of a library item, or all of it for `None`, at the end of
    /// its lane, as one undo step. A part reaching past the file is cut to it.
    pub fn append_part(
        &mut self,
        material_id: &str,
        part: Option<ClipPart>,
    ) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) = media::append_requests(self.draft(), material_id, part, true)?;
        let Err(error) = self.apply(self.revision(), &requests) else {
            return Ok(segment_id);
        };
        // The others' background is copied as the file holds it, and a file
        // from elsewhere can hold one no request takes (seven colors, say).
        // The clip then comes in without it rather than not at all.
        let (plain, segment_id) = media::append_requests(self.draft(), material_id, part, false)?;
        if plain.len() == requests.len() {
            return Err(error);
        }
        self.apply(self.revision(), &plain)?;
        Ok(segment_id)
    }

    /// The canvas ratios a picker offers, Original first, each with the
    /// frame it gives this project.
    pub fn ratios(&self) -> Vec<PhoneRatio> {
        phone_ratios(self.draft())
    }

    /// Give the canvas `ratio`, as one undo step. A canvas that already
    /// has that ratio and frame is not a step.
    pub fn set_ratio(&mut self, ratio: &str) -> Result<(), FfiError> {
        let request = cutlass_session::ratio_request(self.draft(), ratio)?;
        let canvas = &self.draft().canvas_config;
        if let Request::SetCanvasSize {
            width,
            height,
            ratio,
        } = &request
            && (canvas.width, canvas.height, canvas.ratio.as_str()) == (*width, *height, ratio)
        {
            return Ok(());
        }
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// What fills the canvas around the main pictures.
    pub fn background(&self) -> PhoneBackground {
        phone_background(self.draft())
    }

    /// Fill the canvas around the main pictures, as one undo step. A blur
    /// or a drawn background needs a picture on the main lane.
    pub fn set_background(&mut self, background: &PhoneBackground) -> Result<(), FfiError> {
        if *background == self.background() {
            return Ok(());
        }
        let taken = media::ids(self.draft());
        let requests =
            canvas::background_requests(self.draft(), background, &taken).ok_or_else(|| {
                FfiError::Refused {
                    reason: match background {
                        PhoneBackground::Pattern(_) => "add a clip to put a background behind",
                        _ => "add a clip to blur behind",
                    }
                    .to_owned(),
                }
            })?;
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// The box of the picture clip `segment_id` on the canvas at `time`,
    /// where its keyframes put it. A clip that is not a picture has none.
    /// While a preview gesture moves it, the box the last step put it in,
    /// with the guides it snapped to.
    #[must_use]
    pub fn stage(&self, segment_id: &SegmentId, time: Micros) -> Option<PhoneStage> {
        if let Some(live) = &self.live
            && live.gesture.segment_id() == segment_id
            && let Some(moved) = &live.moved
        {
            return Some(moved.clone());
        }
        let stage = cutlass_editor::stage_box(self.draft(), segment_id, time, &self.sizes())?;
        let canvas = cutlass_editor::canvas_size(self.draft());
        Some(PhoneStage::new(
            self.draft(),
            canvas,
            &stage,
            Default::default(),
        ))
    }

    /// The topmost picture clip under the canvas point `(x, y)` at `time`.
    #[must_use]
    pub fn stage_pick(&self, time: Micros, x: f64, y: f64) -> Option<SegmentId> {
        cutlass_editor::stage_pick(self.draft(), time, (x, y), &self.sizes())
    }

    /// Start moving the picture clip `segment_id` on the preview at `time`.
    /// A clip with keyframes keys its new pose there. A gesture still open
    /// is ended first.
    pub fn stage_begin(&mut self, segment_id: &SegmentId, time: Micros) -> Result<(), FfiError> {
        let gesture = cutlass_editor::stage_gesture(self.draft(), segment_id, time, &self.sizes())
            .ok_or_else(|| FfiError::Refused {
                reason: "only an unlocked picture or title moves on the preview".to_owned(),
            })?;
        self.live = Some(stage::Live {
            gesture,
            applied: None,
            moved: None,
        });
        Ok(())
    }

    /// Place the clip `(shift_x, shift_y)` canvas pixels from where the
    /// gesture started, `pinch` times its size, and turned `turn` degrees
    /// clockwise. The first change is an undo step and later ones join it.
    pub fn stage_move(
        &mut self,
        shift_x: f64,
        shift_y: f64,
        pinch: f64,
        turn: f64,
    ) -> Result<PhoneStage, FfiError> {
        let live = self.live.as_ref().ok_or_else(|| FfiError::Refused {
            reason: "no preview gesture is open".to_owned(),
        })?;
        let step = live.gesture.step(shift_x, shift_y, pinch, turn);
        let canvas = cutlass_editor::canvas_size(self.draft());
        let stage = PhoneStage::new(self.draft(), canvas, &step.stage, step.guides);
        let revision = self.revision();
        let joins = match live.applied {
            Some((_, pose)) if pose == step.pose => None,
            Some((applied, _)) => Some(applied == revision),
            None if live.gesture.start() == step.pose => None,
            None => Some(false),
        };
        let requests = joins.map(|_| live.gesture.requests(step.pose));
        if let Some(live) = self.live.as_mut() {
            live.moved = Some(stage.clone());
        }
        let (Some(joins), Some(requests)) = (joins, requests) else {
            return Ok(stage);
        };
        let requests = self.every_caption(&requests);
        let revision = if joins {
            self.commands.fold(revision, &requests)?
        } else {
            self.apply(revision, &requests)?
        };
        if let Some(live) = self.live.as_mut() {
            live.applied = Some((revision, step.pose));
        }
        Ok(stage)
    }

    /// End the preview gesture. A gesture that changed nothing leaves no step.
    pub fn stage_end(&mut self) {
        self.live = None;
    }

    /// The keyframes of the picture or title clip `segment_id`, and the one
    /// within a frame of `time`. Other clips have none to show.
    #[must_use]
    pub fn keyframes(&self, segment_id: &SegmentId, time: Micros) -> Option<PhoneKeys> {
        cutlass_editor::clip_keys(self.draft(), segment_id, time, &self.sizes())
    }

    /// Ease the span of the clip's keyframes that `time` is in along the
    /// Graphs panel curve `graph`, or make it straight with `None`. One undo
    /// step.
    pub fn ease_keyframes(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
        graph: Option<String>,
    ) -> Result<(), FfiError> {
        let keys = self
            .keyframes(segment_id, time)
            .ok_or_else(|| FfiError::Refused {
                reason: "only a picture or title takes keyframes".to_owned(),
            })?;
        let request = keys
            .ease(segment_id, graph)
            .ok_or_else(|| FfiError::Refused {
                reason: "move the playhead between two keyframes to ease them".to_owned(),
            })?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Remove the keyframe within a frame of `time` on the clip, or key the
    /// clip's pose and opacity at `time`. One undo step.
    pub fn toggle_keyframe(
        &mut self,
        segment_id: &SegmentId,
        time: Micros,
    ) -> Result<(), FfiError> {
        let keys = self
            .keyframes(segment_id, time)
            .ok_or_else(|| FfiError::Refused {
                reason: "only a picture or title takes keyframes".to_owned(),
            })?;
        let request = keys
            .toggle(segment_id, time)
            .ok_or_else(|| FfiError::Refused {
                reason: "move the playhead onto the clip to key it".to_owned(),
            })?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// The picture or title clip's in and out animations.
    #[must_use]
    pub fn animations(&self, segment_id: &SegmentId) -> Option<PhoneAnimations> {
        cutlass_editor::clip_animations(self.draft(), segment_id, &self.sizes())
    }

    /// Give the clip the in (`enter`) or out animation `resource_id`,
    /// `duration` long, or clear that side with `None`. One undo step.
    pub fn set_animation(
        &mut self,
        segment_id: &SegmentId,
        enter: bool,
        resource_id: Option<String>,
        duration: Micros,
    ) -> Result<(), FfiError> {
        let side = if enter {
            AnimationSide::In
        } else {
            AnimationSide::Out
        };
        self.set_animation_on(segment_id, side, resource_id, duration)
    }

    /// Give the clip `side`'s animation `resource_id`, `duration` long (a
    /// loop's is one round), or clear that side with `None`. One undo step.
    /// A loop goes on a title only.
    pub fn set_animation_on(
        &mut self,
        segment_id: &SegmentId,
        side: AnimationSide,
        resource_id: Option<String>,
        duration: Micros,
    ) -> Result<(), FfiError> {
        let Some(animations) = self.animations(segment_id) else {
            return Err(FfiError::Refused {
                reason: "only a picture or title takes animations".to_owned(),
            });
        };
        if side == AnimationSide::Loop && !animations.title {
            return Err(FfiError::Refused {
                reason: "a loop goes on a title".to_owned(),
            });
        }
        let kind = side.kind();
        self.apply(
            self.revision(),
            &[Request::SetAnimation {
                segment_id: segment_id.clone(),
                kind,
                animation: resource_id,
                duration,
            }],
        )?;
        Ok(())
    }

    fn sizes(&self) -> stage::Sizes<'_> {
        stage::Sizes {
            draft: self.draft(),
            fonts: &self.faces,
        }
    }

    /// The composited picture at `time`, reading media from the project folder.
    ///
    /// Paused, it waits for every clip's picture. Playing, it does not: a
    /// clip still decoding shows its picture before, the late one is
    /// dropped, and the next tick asks for the newest time. Ask again after
    /// [`Self::pause`] while [`Self::frame_pending`] is true.
    ///
    /// A clip covers its start up to its end, so the cut's end itself shows
    /// the last included microsecond, as the desktop does: play stopped
    /// there, or a playhead held there, shows the last picture, not black.
    pub fn frame(&mut self, time: Micros) -> Result<Picture, FfiError> {
        let time = self.shown_time(time);
        let session = self.commands.session();
        let root = self.project.root();
        if self.player.is_playing() {
            let picture = self.preview.playing_frame(session, root, &self.faces, time);
            self.preview.preroll(session, root, time);
            picture
        } else {
            self.preview.frame(session, root, &self.faces, time)
        }
    }

    /// The picture at `time`, as [`Self::frame`] draws it, shown on the
    /// view attached with [`Self::attach_screen`] instead of read back.
    /// Returns the size the canvas was drawn at, no larger than the view.
    pub fn present(&mut self, time: Micros) -> Result<(u32, u32), FfiError> {
        let time = self.shown_time(time);
        let session = self.commands.session();
        let root = self.project.root();
        let playing = self.player.is_playing();
        let patient = !playing && !self.moving;
        let size = self
            .preview
            .present(session, root, &self.faces, time, patient);
        if playing {
            self.preview.preroll(session, root, time);
        }
        size
    }

    /// Show the live picture on `screen` from now on, in place of any view
    /// attached before; `None` detaches it.
    pub fn attach_screen(&mut self, screen: Option<Box<dyn Screen>>) {
        self.preview.set_screen(screen);
    }

    /// The attached view was laid out at `width` by `height` pixels.
    pub fn resize_screen(&mut self, width: u32, height: u32) {
        self.preview.resize_screen(width, height);
    }

    /// `time`, with the cut's end held to its last microsecond.
    fn shown_time(&self, time: Micros) -> Micros {
        let end = self.draft().duration.0;
        if end > 0 && time.0 == end {
            Micros(end - 1)
        } else {
            time
        }
    }

    /// Draw pictures no larger than `width` by `height` pixels, the box
    /// the shell shows them in; zero draws the whole canvas.
    pub fn show_preview_at(&mut self, width: u32, height: u32) {
        self.preview.show_at(width, height);
    }

    /// Give back the memory the project does without while the app is out
    /// of sight: the preview's open clips and pictures, and the filmstrips'.
    /// Nothing else changes, and what is asked for next is read again. While
    /// playing it does nothing.
    pub fn release_memory(&mut self) {
        if self.is_playing() {
            return;
        }
        self.preview.release_memory();
        self.strip.release_memory();
    }

    /// Whether the last picture showed a clip at an earlier time than asked
    /// for, because play did not wait for it.
    #[must_use]
    pub fn frame_pending(&self) -> bool {
        self.preview.pending()
    }

    /// Write the whole cut to `destination` as an MP4 at `short_side`, one
    /// of [`PHONE_EXPORT_SIDES`]. Play stops first. `progress` hears the
    /// frames done and the frames in all, and stops the export by returning
    /// false; nothing is left at `destination` then.
    pub fn export(
        &mut self,
        destination: &Path,
        short_side: u32,
        progress: &mut dyn FnMut(u64, u64) -> bool,
    ) -> Result<PhoneExport, FfiError> {
        self.export_with(destination, PhoneExportOptions::sized(short_side), progress)
    }

    /// Write the whole cut to `destination` as `options` asks: its size,
    /// frame rate and quality. Otherwise as [`Self::export`]. Refused while
    /// a clip's file is missing, or something the clip plays from is still
    /// to be made.
    pub fn export_with(
        &mut self,
        destination: &Path,
        options: PhoneExportOptions,
        progress: &mut dyn FnMut(u64, u64) -> bool,
    ) -> Result<PhoneExport, FfiError> {
        self.pause();
        // The whole project is the movie, not an inside open for editing.
        self.close_all_compounds()?;
        self.refuse_missing()?;
        self.refuse_uncleaned()?;
        self.refuse_uncut()?;
        self.refuse_unfilled()?;
        // The export opens every clip again at full size, and no picture is
        // drawn until it is done, so the preview's own copies only add to
        // the most memory it takes.
        self.preview.close_clips();
        let draft = self.commands.draft();
        let readers = self.preview.readers().clone();
        let root = self.project.root().to_path_buf();
        let renderer = self.preview.renderer()?;
        export::export_movie(
            &export::Sources {
                draft,
                root: &root,
                readers: &readers,
                fonts: &self.faces,
                renderer: Some(renderer),
            },
            destination,
            options,
            progress,
        )
    }

    /// Look for faces in `folders` and the folders below them, replacing any
    /// found before. Only each file's first bytes are read now.
    pub fn set_font_folders(&mut self, folders: &[PathBuf]) {
        self.faces = shipped_faces(FaceTable::scan(folders));
    }

    /// The faces whose names have every word of `query`, in the order
    /// [`Self::fonts`] gives them; all of them for no words. Case does
    /// not matter.
    #[must_use]
    pub fn fonts_matching(&self, query: &str) -> Vec<PhoneFont> {
        let faces = self.faces.labelled();
        text::fonts(
            cutlass_playback::matching_faces(&faces, query)
                .into_iter()
                .cloned()
                .collect(),
        )
    }

    /// Which of bold, italic and underline every letter of `segment_id`
    /// from `start` up to `end` has, the two counting characters of its
    /// words. `None` when it is not a text clip or has no such letters.
    #[must_use]
    pub fn text_range_pattern(
        &self,
        segment_id: &SegmentId,
        start: usize,
        end: usize,
    ) -> Option<PhonePattern> {
        cutlass_session::text_range_pattern(self.draft(), segment_id, (start, end))
            .ok()
            .map(|pattern| PhonePattern {
                bold: pattern.bold,
                italic: pattern.italic,
                underline: pattern.underline,
            })
    }

    /// Turn bold, italic or underline on or off for the letters of
    /// `segment_id` from `start` up to `end`; a part that is `None` stays
    /// as it is. One undo step.
    pub fn set_text_range_pattern(
        &mut self,
        segment_id: &SegmentId,
        range: (usize, usize),
        change: PatternChange,
    ) -> Result<(), FfiError> {
        let face = self.faces.name().to_owned();
        self.apply(
            self.revision(),
            &[Request::SetTextRangePattern {
                segment_id: segment_id.clone(),
                start: range.0,
                end: range.1,
                bold: change.bold,
                italic: change.italic,
                underline: change.underline,
                face,
            }],
        )?;
        Ok(())
    }

    /// The axes the face of `segment_id` varies along, each with where
    /// the clip has it; none for a face that does not vary.
    #[must_use]
    pub fn text_font_axes(&self, segment_id: &SegmentId) -> Vec<PhoneFontAxis> {
        text::material_of(self.draft(), segment_id)
            .map(|material| self.faces.font_axes(material))
            .unwrap_or_default()
            .into_iter()
            .map(|axis| PhoneFontAxis {
                tag: String::from_utf8_lossy(&axis.tag).into_owned(),
                name: axis.name,
                min: f64::from(axis.min),
                default: f64::from(axis.default),
                max: f64::from(axis.max),
                value: f64::from(axis.value),
            })
            .collect()
    }

    /// Move the face of `segment_id` to `value` along the axis `tag`,
    /// the other axes staying where they are. Changes made while `live`
    /// join one undo step, as a slider's do.
    pub fn set_text_font_axis(
        &mut self,
        segment_id: &SegmentId,
        tag: &str,
        value: f64,
        live: bool,
    ) -> Result<(), FfiError> {
        let refused = |reason: String| FfiError::Refused { reason };
        let tag = <[u8; 4]>::try_from(tag.as_bytes())
            .map_err(|_| refused("an axis is named by four letters".to_owned()))?;
        let moved = text::material_of(self.draft(), segment_id)
            .ok_or(cutlass_playback::AxisError::NoAxes)
            .and_then(|material| self.faces.moved_font_axis(material, tag, value))
            .map_err(|error| refused(error.to_string()))?;
        match moved {
            Some(axes) => self.restyle(
                segment_id,
                &[Request::SetTextFontAxes {
                    segment_id: segment_id.clone(),
                    axes,
                }],
                live,
            ),
            None => Ok(()),
        }
    }

    /// The faces text can be set in, by file name.
    #[must_use]
    pub fn fonts(&self) -> Vec<PhoneFont> {
        text::fonts(self.faces.labelled())
    }

    /// Add `content` at `at` in `face`, or in the first face (a common one
    /// when found) when `face` is empty, as one undo step. Returns the new
    /// clip's id.
    pub fn add_text(
        &mut self,
        content: &str,
        face: &str,
        at: Micros,
    ) -> Result<SegmentId, FfiError> {
        let face = if face.is_empty() {
            self.faces.name()
        } else {
            face
        };
        if face.is_empty() {
            return Err(FfiError::Refused {
                reason: "no fonts were found".to_owned(),
            });
        }
        let (request, segment_id) = text::add_request(self.draft(), content, face, at);
        self.apply(self.revision(), &[request])?;
        Ok(segment_id)
    }

    /// Type into a title as the words change. With no `segment_id`, the
    /// first words that are not blank add one at `at` in `face`, as
    /// [`Self::add_text`] does. The first change is an undo step and the
    /// rest of the typing joins it. Blank words change nothing. Returns the
    /// clip, or `None` when nothing has been added yet.
    pub fn type_text(
        &mut self,
        segment_id: Option<&SegmentId>,
        content: &str,
        face: &str,
        at: Micros,
    ) -> Result<Option<SegmentId>, FfiError> {
        if content.trim().is_empty() {
            return Ok(segment_id.cloned());
        }
        let Some(segment_id) = segment_id else {
            let added = self.add_text(content, face, at)?;
            self.typing = Some((added.clone(), self.revision()));
            return Ok(Some(added));
        };
        if self
            .text(segment_id)
            .is_some_and(|text| text.content == content)
        {
            return Ok(Some(segment_id.clone()));
        }
        let requests = [Request::SetTextContent {
            segment_id: segment_id.clone(),
            content: content.to_owned(),
        }];
        let revision = self.revision();
        let joins = self
            .typing
            .as_ref()
            .is_some_and(|(typed, at)| typed == segment_id && *at == revision);
        let revision = if joins {
            self.commands.fold(revision, &requests)?
        } else {
            self.apply(revision, &requests)?
        };
        self.typing = Some((segment_id.clone(), revision));
        Ok(Some(segment_id.clone()))
    }

    /// Add the bundled effect `effect_id` at `at` over the main video
    /// alone, so overlays stay over it, as one undo step. Returns the new
    /// clip's id.
    pub fn add_effect(&mut self, effect_id: &str, at: Micros) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) = effect::add_requests(self.draft(), effect_id, at);
        self.apply(self.revision(), &requests)?;
        Ok(segment_id)
    }

    /// Run effect `effect_id` over the picture clip `clip` alone, for its
    /// span and linked to it, as one undo step. Returns the effect clip.
    pub fn add_clip_effect(
        &mut self,
        clip: &SegmentId,
        effect_id: &str,
    ) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) = look::clip_effect_requests(self.draft(), clip, effect_id)?;
        self.apply(self.revision(), &requests)?;
        Ok(segment_id)
    }

    /// Give the picture clip `clip` the filter `filter_id` over its span,
    /// swapping out the one it kept, or take its filter off with an empty
    /// id; a filter layer swaps in place. One undo step. Returns the new
    /// filter layer, if one was placed.
    pub fn set_clip_filter(
        &mut self,
        clip: &SegmentId,
        filter_id: &str,
    ) -> Result<Option<SegmentId>, FfiError> {
        let (requests, placed) = look::clip_filter_requests(self.draft(), clip, filter_id)?;
        if requests.is_empty() {
            return Ok(None);
        }
        self.apply(self.revision(), &requests)?;
        Ok(placed)
    }

    /// Put the filter layer `filter_id` at `at`, over every picture below
    /// it, as one undo step. Returns the layer.
    pub fn add_filter(&mut self, filter_id: &str, at: Micros) -> Result<SegmentId, FfiError> {
        let (request, segment_id) = look::filter_at_request(self.draft(), filter_id, at)?;
        self.apply(self.revision(), &[request])?;
        Ok(segment_id)
    }

    /// Set how strongly the filter, effect or adjustment `segment_id`
    /// works, 0 to 1, as one undo step.
    pub fn set_strength(&mut self, segment_id: &SegmentId, value: f64) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        if !(0.0..=1.0).contains(&value) {
            return Err(FfiError::Refused {
                reason: "strength runs from 0 to 1".to_owned(),
            });
        }
        let material_id = cutlass_model::MaterialId::new(
            cutlass_editor::FreshIds::new(self.draft(), 0).make("filter"),
        );
        self.apply(
            self.revision(),
            &[Request::SetEffectStrength {
                segment_id: segment_id.clone(),
                material_id,
                value,
            }],
        )?;
        Ok(())
    }

    /// Put an adjustment layer at `at`, its sliders at zero, as one undo
    /// step. Returns the layer.
    pub fn add_adjustment(&mut self, at: Micros) -> Result<SegmentId, FfiError> {
        let (request, segment_id) = look::adjustment_request(self.draft(), at);
        self.apply(self.revision(), &[request])?;
        Ok(segment_id)
    }

    /// Put sticker `id` at `at` on the first sticker row with room, else
    /// on a new one, as one undo step: an animation lasts whole rounds.
    /// Its file is written into the project the first time.
    pub fn add_sticker(&mut self, id: &str, at: Micros) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) =
            layer::sticker_at_requests(self.draft(), self.root(), id, at, self.linkage().enabled)?;
        self.apply(self.revision(), &requests)?;
        Ok(segment_id)
    }

    /// Put your own sticker `file_name` from `folder`, the Cutlass
    /// folder's stickers, at `at` as [`Self::add_sticker`] does a shipped
    /// one.
    pub fn add_own_sticker(
        &mut self,
        folder: &Path,
        file_name: &str,
        at: Micros,
    ) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) = layer::own_sticker_at_requests(
            self.draft(),
            self.root(),
            folder,
            file_name,
            at,
            self.linkage().enabled,
        )?;
        self.apply(self.revision(), &requests)?;
        Ok(segment_id)
    }

    /// Put shape `card_id` at `at` on the first sticker row with room,
    /// else on a new one, as one undo step.
    pub fn add_shape(&mut self, card_id: &str, at: Micros) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) = layer::shape_at_request(self.draft(), card_id, at)?;
        self.apply(self.revision(), &requests)?;
        Ok(segment_id)
    }

    /// Put a freehand stroke through `trace`, canvas pixels from the top
    /// left, y down, at `at` as a smooth line on a sticker row, `color`
    /// (`#RRGGBB`) and `width` canvas pixels wide: one undo step. A stroke
    /// that goes nowhere is refused.
    pub fn draw_stroke(
        &mut self,
        trace: &[[f64; 2]],
        at: Micros,
        color: &str,
        width: f64,
    ) -> Result<SegmentId, FfiError> {
        let (requests, segment_id) = layer::stroke_request(self.draft(), trace, at, color, width)?;
        self.apply(self.revision(), &requests)?;
        Ok(segment_id)
    }

    /// How `segment_id` looks, or `None` when it is not a shape.
    #[must_use]
    pub fn shape_style(&self, segment_id: &SegmentId) -> Option<PhoneShapeStyle> {
        shape::style_of(self.draft(), segment_id)
    }

    /// Change how shape `segment_id` looks. Changes made while `live` join
    /// one undo step, as for [`Self::style_text`].
    pub fn style_shape(
        &mut self,
        segment_id: &SegmentId,
        change: ShapeStyleChange,
        live: bool,
    ) -> Result<(), FfiError> {
        let requests = [shape::style_request(segment_id, change)];
        self.restyle(segment_id, &requests, live)
    }

    /// The cuts between touching clips on the main row, with their blends.
    #[must_use]
    pub fn cuts(&self) -> Vec<PhoneCut> {
        phone_cuts(self.draft())
    }

    /// Put transition `card_id` on the cut after `outgoing_id`, fitted to
    /// the clips; a blend already there is swapped. One undo step.
    pub fn set_transition(
        &mut self,
        outgoing_id: &SegmentId,
        card_id: &str,
    ) -> Result<(), FfiError> {
        let request = transition::set_request(self.draft(), outgoing_id, card_id)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Make the blend after `outgoing_id` last `duration`, held to its
    /// range. One undo step; nothing when it lasts that long already.
    pub fn set_transition_length(
        &mut self,
        outgoing_id: &SegmentId,
        duration: Micros,
    ) -> Result<(), FfiError> {
        if let Some(request) = transition::length_request(self.draft(), outgoing_id, duration)? {
            self.apply(self.revision(), &[request])?;
        }
        Ok(())
    }

    /// Copy the blend after `outgoing_id` to every other cut of the main
    /// row, each fitted to its clips, as one undo step.
    pub fn transition_everywhere(&mut self, outgoing_id: &SegmentId) -> Result<(), FfiError> {
        let requests = transition::everywhere_requests(self.draft(), outgoing_id)?;
        if !requests.is_empty() {
            self.apply(self.revision(), &requests)?;
        }
        Ok(())
    }

    /// Take the blend off the cut after `outgoing_id`. One undo step.
    pub fn remove_transition(&mut self, outgoing_id: &SegmentId) -> Result<(), FfiError> {
        let request = transition::remove_request(self.draft(), outgoing_id)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Set the adjust slider `key` of the picture clip or adjustment layer
    /// `segment_id` to `value`, as one undo step.
    pub fn set_adjust(
        &mut self,
        segment_id: &SegmentId,
        key: &str,
        value: f64,
    ) -> Result<(), FfiError> {
        let request = look::adjust_request(self.draft(), segment_id, key, value)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Every adjust slider of `segment_id`, or `None` for a clip that has
    /// none.
    #[must_use]
    pub fn adjust_sliders(&self, segment_id: &SegmentId) -> Option<Vec<PhoneAdjust>> {
        adjust_sliders(self.draft(), segment_id)
    }

    /// The filter `clip` keeps, or a filter layer's own.
    #[must_use]
    pub fn clip_filter(&self, clip: &SegmentId) -> Option<PhoneClipFilter> {
        clip_filter(self.draft(), clip)
    }

    /// Bring in the subtitle file `file_name` (SRT or LRC, by its
    /// extension), whose text the phone read, as captions on a new subtitle
    /// lane: one undo step. A file that does not read is refused with why.
    pub fn import_subtitles(&mut self, file_name: &str, text: &str) -> Result<(), FfiError> {
        let refused = |reason: String| FfiError::Refused { reason };
        let format = cutlass_editor::SubtitleFormat::of_file(file_name)
            .ok_or_else(|| refused(format!("{file_name} is not a subtitle file")))?;
        let mut fresh = media::fresh_ids(self.draft());
        // Captions are set in the first face, as a new title is.
        let face = self.faces.name().to_owned();
        let request = cutlass_editor::subtitle_request(text, format, &face, &mut fresh)
            .map_err(|miss| refused(miss.to_string()))?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// [`Self::import_subtitles`] with the picked file at `path`, read
    /// here in whichever of the usual ways its letters are stored. One over
    /// 8 MB is refused unread.
    pub fn import_subtitle_file(&mut self, path: &Path) -> Result<(), FfiError> {
        const LARGEST: u64 = 8 * 1024 * 1024;
        let refused = |reason: String| FfiError::Refused { reason };
        let unread = |error: std::io::Error| refused(format!("the file did not read: {error}"));
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if std::fs::metadata(path).map_err(unread)?.len() > LARGEST {
            return Err(refused(format!("{name} is larger than 8 MB")));
        }
        let bytes = std::fs::read(path).map_err(unread)?;
        self.import_subtitles(&name, &cutlass_editor::subtitle_text(&bytes))
    }

    /// Change what `segment_id` says, as one undo step. Blank words are
    /// refused; delete the clip instead.
    pub fn set_text(&mut self, segment_id: &SegmentId, content: &str) -> Result<(), FfiError> {
        if content.trim().is_empty() {
            return Err(cutlass_session::EditError::TextEmpty.into());
        }
        self.apply(
            self.revision(),
            &[Request::SetTextContent {
                segment_id: segment_id.clone(),
                content: content.to_owned(),
            }],
        )?;
        Ok(())
    }

    /// Set `segment_id` in `face`, as one undo step.
    pub fn set_text_font(&mut self, segment_id: &SegmentId, face: &str) -> Result<(), FfiError> {
        let requests = self.every_caption(&[Request::SetTextFont {
            segment_id: segment_id.clone(),
            face: face.to_owned(),
        }]);
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Change how `segment_id` looks. Changes made while `live` join one
    /// undo step, so a slider drag is one step; its last change passes
    /// `live` false, and so does a single tap.
    pub fn style_text(
        &mut self,
        segment_id: &SegmentId,
        change: TextStyleChange,
        live: bool,
    ) -> Result<(), FfiError> {
        let requests = [text::style_request(self.draft(), segment_id, change)];
        self.restyle(segment_id, &requests, live)
    }

    /// Apply a style change to `segment_id`, joining the last one while a
    /// slider on the same clip is still moving.
    fn restyle(
        &mut self,
        segment_id: &SegmentId,
        requests: &[Request],
        live: bool,
    ) -> Result<(), FfiError> {
        let requests = &self.every_caption(requests);
        let revision = self.revision();
        let joins = self
            .styling
            .as_ref()
            .is_some_and(|(styled, at)| styled == segment_id && *at == revision);
        let revision = if joins {
            self.commands.fold(revision, requests)?
        } else {
            self.apply(revision, requests)?
        };
        self.styling = live.then(|| (segment_id.clone(), revision));
        Ok(())
    }

    /// What `segment_id` says, or `None` when it is not a text clip.
    #[must_use]
    pub fn text(&self, segment_id: &SegmentId) -> Option<PhoneText> {
        text::text_of(self.draft(), segment_id)
    }

    /// The rows to draw, top first.
    #[must_use]
    pub fn lanes(&self) -> Vec<PhoneLane> {
        phone_lanes(self.draft())
    }

    /// The tool bar for `segment_id` while it is selected, or `None` for an
    /// id no row holds.
    #[must_use]
    pub fn clip_bar(&self, segment_id: &SegmentId) -> Option<Bar> {
        self.lanes().into_iter().find_map(|lane| {
            lane.clips
                .iter()
                .any(|clip| &clip.id == segment_id)
                .then(|| {
                    if self.shape_style(segment_id).is_some() {
                        Bar::ShapeClip
                    } else if cutlass_model::template_clip(self.draft(), segment_id).is_some() {
                        Bar::TemplateClip
                    } else if !self.caption_rows(segment_id).is_empty() {
                        Bar::CaptionClip
                    } else if self.is_compound(segment_id) {
                        Bar::CompoundClip
                    } else {
                        cutlass_editor::clip_bar(lane.kind, lane.main)
                    }
                })
        })
    }

    /// Cut `segment_id` at `at`. Returns the right piece's id.
    pub fn split(&mut self, segment_id: &SegmentId, at: Micros) -> Result<SegmentId, FfiError> {
        let (request, right_id) = timeline::split_request(self.draft(), segment_id, at)?;
        self.apply(self.revision(), &[request])?;
        Ok(right_id)
    }

    /// Move `segment_id` to the row, or the gap, and the start in `drag`, as
    /// one undo step. A row the move opens is part of that step. Returns
    /// where it starts once the session placed it: snapped, and packed when
    /// the row is magnetic.
    pub fn move_clip(
        &mut self,
        segment_id: &SegmentId,
        drag: Drag,
        spot: Spot,
    ) -> Result<Micros, FfiError> {
        let (requests, asked) = timeline::move_requests(self.draft(), segment_id, drag, spot)?;
        if requests.is_empty() {
            return Ok(asked);
        }
        self.apply(self.revision(), &requests)?;
        Ok(self
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == segment_id)
            .map_or(asked, |segment| segment.target.start))
    }

    /// Where `segment_id` would land if let go at `drag`: a row, or a new
    /// row opened in a gap. `None` when it would miss the rows. Nothing is
    /// written. What a held clip's own answers are checked against.
    #[cfg(test)]
    pub(crate) fn move_landing(
        &self,
        segment_id: &SegmentId,
        drag: Drag,
        spot: Spot,
    ) -> Result<Option<Landing>, FfiError> {
        timeline::landing(self.draft(), segment_id, drag, spot)
    }

    /// Snapping for a drag of `segment_id` that starts now: the whole clip
    /// when `edge` is `None`, else its start or end edge. Nothing is recorded.
    pub fn drag_snap(
        &self,
        segment_id: &SegmentId,
        edge: Option<bool>,
        snap: Micros,
    ) -> Result<DragSnap, FfiError> {
        DragSnap::new(self.draft(), segment_id, edge, snap)
    }

    /// Drag the start or end edge of `segment_id` to `drag.time`, as one undo
    /// step. Returns where the edge landed.
    pub fn trim(
        &mut self,
        segment_id: &SegmentId,
        start: bool,
        drag: Drag,
    ) -> Result<Micros, FfiError> {
        let (request, time) = timeline::trim_request(self.draft(), segment_id, start, drag)?;
        self.apply(self.revision(), &[request])?;
        Ok(time)
    }

    /// Set the linear gain of `segment_id`, as one undo step. A negative or
    /// unfinite gain is refused.
    pub fn set_volume(&mut self, segment_id: &SegmentId, volume: f64) -> Result<(), FfiError> {
        self.apply(
            self.revision(),
            &[Request::SetVolume {
                segment_id: segment_id.clone(),
                volume,
            }],
        )?;
        Ok(())
    }

    /// Play `segment_id` at a constant `speed`, as one undo step. Its length
    /// follows the speed, and a magnetic row packs behind it.
    pub fn set_speed(&mut self, segment_id: &SegmentId, speed: f64) -> Result<(), FfiError> {
        self.apply(
            self.revision(),
            &[Request::SetConstantSpeed {
                segment_id: segment_id.clone(),
                speed,
            }],
        )?;
        Ok(())
    }

    /// Put `segment_id` at `place` in the main row's order, counted from
    /// zero without it, as one undo step. Linkage follows as for any move. A
    /// clip that is not on main is refused.
    pub fn reorder(&mut self, segment_id: &SegmentId, place: u32) -> Result<(), FfiError> {
        let refused = || FfiError::Refused {
            reason: "only a main clip changes places".to_owned(),
        };
        let track = self
            .draft()
            .tracks
            .iter()
            .find(|track| track.is_main())
            .ok_or_else(refused)?;
        let start =
            cutlass_editor::reorder_start(track, segment_id, place as usize).ok_or_else(refused)?;
        let request = Request::Move {
            segment_id: segment_id.clone(),
            track_id: track.id.clone(),
            start,
        };
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Ruler ticks from `from` through `to` at `pixel_size` points per
    /// microsecond.
    #[must_use]
    pub fn ruler(&self, pixel_size: f64, from: Micros, to: Micros) -> Vec<PhoneTick> {
        ruler(self.ruler_rate(), pixel_size, from, to)
    }

    /// The rate [`Self::ruler`] counts frames at, for [`ruler`].
    #[must_use]
    pub fn ruler_rate(&self) -> FrameRate {
        strip::ruler_rate(self.draft())
    }

    /// `pixel_size` times `factor`, held inside what the cut and a row
    /// `lane_width` points wide allow.
    #[must_use]
    pub fn zoom(&self, pixel_size: f64, factor: f64, lane_width: f64) -> f64 {
        strip::zoom(self.draft(), pixel_size, factor, lane_width)
    }

    /// Filmstrip tiles for the picture clips that meet `from` to `to`.
    pub fn film(
        &mut self,
        from: Micros,
        to: Micros,
        pixel_size: f64,
        height: f64,
    ) -> Vec<PhoneFilm> {
        let draft = self.commands.draft();
        self.strip.film(
            draft,
            self.project.root(),
            self.preview.readers(),
            from,
            to,
            pixel_size,
            height,
        )
    }

    /// Where dragging the start or end edge of `segment_id` to `drag.time`
    /// would land it, held by the media's length, and the clip's filmstrip
    /// tiles over `from` to `to` as that trim would leave it, from the
    /// clip's left edge then. Nothing is recorded. No tiles when the clip
    /// shows no pictures there.
    #[allow(clippy::too_many_arguments)]
    pub fn trim_film(
        &mut self,
        segment_id: &SegmentId,
        start: bool,
        drag: Drag,
        from: Micros,
        to: Micros,
        pixel_size: f64,
        height: f64,
    ) -> Result<(Micros, Option<PhoneFilm>), FfiError> {
        let (request, edge) = timeline::trim_request(self.draft(), segment_id, start, drag)?;
        let draft = self.commands.session().preview(&[request])?;
        let film = self.strip.film_of(
            &draft,
            self.project.root(),
            self.preview.readers(),
            segment_id,
            from,
            to,
            pixel_size,
            height,
        );
        Ok((edge, film))
    }

    /// The waveforms of the clips with sound that meet `from` to `to`.
    pub fn waves(&mut self, from: Micros, to: Micros, pixel_size: f64) -> Vec<PhoneWave> {
        let draft = self.commands.draft();
        self.strip.waves(
            draft,
            self.project.root(),
            self.preview.readers(),
            from,
            to,
            pixel_size,
        )
    }

    /// The picture of a tile [`Self::film`] named, once stored.
    #[must_use]
    pub fn thumb(&self, key: &str) -> Option<Picture> {
        self.strip.thumb(key)
    }

    /// The pictures of the tiles named in `keys` that are stored, each with
    /// its name, in one call.
    #[must_use]
    pub fn thumbs(&self, keys: &[String]) -> Vec<(String, Picture)> {
        self.strip.thumbs(keys)
    }

    /// Remove one clip. Its dependents go with it when linkage follow is on.
    pub fn remove(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        self.apply(
            self.revision(),
            &[Request::Remove {
                segment_id: segment_id.clone(),
            }],
        )?;
        Ok(())
    }

    /// How `segment_id` stands at `time`, for its clip tools. `None` when
    /// no row holds it.
    #[must_use]
    pub fn clip_state(&self, segment_id: &SegmentId, time: Micros) -> Option<PhoneClipState> {
        clip_state(self.draft(), segment_id, time)
    }

    fn picture_clip(&self, segment_id: &SegmentId, what: &str) -> Result<(), FfiError> {
        let (segment, track) = clip::unlocked(self.draft(), segment_id)?;
        if cutlass_editor::can_turn(self.draft(), segment, &track.kind) {
            Ok(())
        } else {
            Err(FfiError::Refused {
                reason: format!("{what} belongs on a picture"),
            })
        }
    }

    /// Flip the picture left to right, or back, as one undo step.
    pub fn toggle_mirror(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        self.picture_clip(segment_id, "a mirror")?;
        let horizontal = !clip::locate(self.draft(), segment_id)
            .is_some_and(|(segment, _)| segment.clip.flip.horizontal);
        self.apply(
            self.revision(),
            &[Request::SetMirror {
                segment_id: segment_id.clone(),
                horizontal,
            }],
        )?;
        Ok(())
    }

    /// Turn the picture a quarter turn clockwise, as one undo step. Four
    /// turns bring it upright.
    pub fn turn(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        self.picture_clip(segment_id, "a turn")?;
        let degrees = clip::locate(self.draft(), segment_id)
            .map_or(0.0, |(segment, _)| clockwise_quarter(segment.clip.rotation));
        self.apply(
            self.revision(),
            &[Request::SetRotation {
                segment_id: segment_id.clone(),
                degrees,
            }],
        )?;
        Ok(())
    }

    /// Play a picture or a sound backward through its own file, or forward
    /// again, as one undo step.
    pub fn toggle_reverse(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        let plays = matches!(
            self.draft().materials.get(segment.material_id.as_str()),
            Some(cutlass_model::MaterialRef::Video(_) | cutlass_model::MaterialRef::Audio(_))
        );
        if !plays {
            return Err(FfiError::Refused {
                reason: "reverse belongs on a picture or a sound".to_owned(),
            });
        }
        let reverse = !segment.reverse;
        self.apply(
            self.revision(),
            &[Request::SetReverse {
                segment_id: segment_id.clone(),
                reverse,
                path: String::new(),
            }],
        )?;
        Ok(())
    }

    /// Crop the video to its middle at `ratio`, one of [`CROP_RATIOS`], or
    /// show its whole frame for an empty ratio, as one undo step.
    pub fn set_crop(&mut self, segment_id: &SegmentId, ratio: &str) -> Result<(), FfiError> {
        let request = clip::crop_request(self.draft(), segment_id, ratio)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Make the picture `opacity` solid, from 0 clear to 1, as one undo step.
    pub fn set_opacity(&mut self, segment_id: &SegmentId, opacity: f64) -> Result<(), FfiError> {
        self.picture_clip(segment_id, "an opacity")?;
        if !(0.0..=1.0).contains(&opacity) {
            return Err(FfiError::Refused {
                reason: "opacity runs from 0 to 1".to_owned(),
            });
        }
        self.apply(
            self.revision(),
            &[Request::SetOpacity {
                segment_id: segment_id.clone(),
                opacity,
            }],
        )?;
        Ok(())
    }

    /// Fade a picture or a sound in over `fade_in` and out over `fade_out`,
    /// as one undo step.
    pub fn set_fade(
        &mut self,
        segment_id: &SegmentId,
        fade_in: Micros,
        fade_out: Micros,
    ) -> Result<(), FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        if fade_in.0 < 0 || fade_out.0 < 0 {
            return Err(FfiError::Refused {
                reason: "a fade cannot be shorter than nothing".to_owned(),
            });
        }
        if fade_in.0.saturating_add(fade_out.0) > segment.target.duration.0 {
            return Err(FfiError::Refused {
                reason: "the fades are longer than the clip".to_owned(),
            });
        }
        if clip::fades(self.draft(), segment) == (fade_in.0, fade_out.0) {
            return Ok(());
        }
        let fade_id = cutlass_model::MaterialId::new(
            cutlass_editor::FreshIds::new(self.draft(), 0).make("fade"),
        );
        self.apply(
            self.revision(),
            &[Request::SetFade {
                segment_id: segment_id.clone(),
                fade_id,
                fade_in,
                fade_out,
            }],
        )?;
        Ok(())
    }

    /// Put a copy of the clip right after it, as one undo step, and return
    /// the copy. On main the clips after it move along; elsewhere the copy
    /// goes on the first clear row of its kind, as a paste does.
    pub fn duplicate(&mut self, segment_id: &SegmentId) -> Result<SegmentId, FfiError> {
        let draft = self.draft();
        let (segment, track) = clip::unlocked(draft, segment_id)?;
        let at = segment.target.end();
        let copies =
            cutlass_editor::copy_clips(draft, std::slice::from_ref(segment_id)).map_err(|_| {
                FfiError::Refused {
                    reason: "the clip cannot be copied".to_owned(),
                }
            })?;
        let mut ids = cutlass_editor::FreshIds::new(draft, 0);
        let (requests, copy) = if track.is_main() {
            let mut placed = copies
                .first()
                .map(|copy| copy.segment.clone())
                .ok_or_else(|| FfiError::Refused {
                    reason: "the clip cannot be copied".to_owned(),
                })?;
            let id = SegmentId::new(ids.make("seg"));
            placed.id = id.clone();
            placed.target.start = at;
            let request = Request::Place {
                track_id: track.id.clone(),
                segment: Box::new(placed),
            };
            (vec![request], id)
        } else {
            let mut fresh = |prefix: &str| ids.make(prefix);
            let (requests, pasted) = cutlass_editor::paste_requests(draft, &copies, at, &mut fresh)
                .map_err(|_| FfiError::Refused {
                    reason: "the clip cannot be copied".to_owned(),
                })?;
            let copy = pasted.into_iter().next().ok_or_else(|| FfiError::Refused {
                reason: "the clip cannot be copied".to_owned(),
            })?;
            (requests, copy)
        };
        self.apply(self.revision(), &requests)?;
        Ok(copy)
    }

    /// Remove the clips picked with Multi-select as one undo step. A clip
    /// already gone is passed over; a locked one refuses them all.
    pub fn remove_clips(&mut self, segment_ids: &[SegmentId]) -> Result<(), FfiError> {
        let draft = self.draft();
        for id in segment_ids {
            if clip::locate(draft, id).is_some() {
                clip::unlocked(draft, id)?;
            }
        }
        let requests = cutlass_editor::delete_clips(draft, segment_ids);
        if requests.is_empty() {
            return Err(FfiError::Refused {
                reason: "nothing is picked".to_owned(),
            });
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Copy the clips picked with Multi-select to just after the last of
    /// them ends, keeping the gaps between them, as one undo step, as a
    /// paste there does. Returns the copies.
    pub fn duplicate_clips(
        &mut self,
        segment_ids: &[SegmentId],
    ) -> Result<Vec<SegmentId>, FfiError> {
        let draft = self.draft();
        let refused = || FfiError::Refused {
            reason: "the clips cannot be copied".to_owned(),
        };
        let mut end = None;
        for id in segment_ids {
            let (segment, _) = clip::unlocked(draft, id)?;
            let stop = segment.target.end();
            end = Some(end.map_or(stop, |at: Micros| at.max(stop)));
        }
        let at = end.ok_or_else(refused)?;
        let copies = cutlass_editor::copy_clips(draft, segment_ids).map_err(|_| refused())?;
        let mut ids = cutlass_editor::FreshIds::new(draft, 0);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let (requests, pasted) = cutlass_editor::paste_requests(draft, &copies, at, &mut fresh)
            .map_err(|_| refused())?;
        self.apply(self.revision(), &requests)?;
        Ok(pasted)
    }

    /// Hold the frame of the video under `at` as a still for three seconds
    /// there, splitting the clip around it, as one undo step. The still is
    /// saved as a picture in the project and its clip returned. A 3D
    /// model's still is the model held at that moment, with no picture.
    pub fn freeze(&mut self, segment_id: &SegmentId, at: Micros) -> Result<SegmentId, FfiError> {
        let refused = |reason: &str| FfiError::Refused {
            reason: reason.to_owned(),
        };
        clip::unlocked(self.draft(), segment_id)?;
        let point = cutlass_eval::freeze_point(self.draft(), segment_id, at).map_err(|miss| {
            refused(match miss {
                cutlass_eval::FreezeMiss::UnknownSegment => "the clip is not on the timeline",
                cutlass_eval::FreezeMiss::NotVideo => "a freeze belongs on video",
                cutlass_eval::FreezeMiss::NoFrame => "the clip has no frame to hold",
                cutlass_eval::FreezeMiss::Outside => "move the playhead onto the clip",
                cutlass_eval::FreezeMiss::AlreadyHeld => "the clip is already a still",
            })
        })?;
        let model = clip::locate(self.draft(), segment_id)
            .is_some_and(|(segment, _)| cutlass_eval::shows_model(self.draft(), segment));
        let (stored, written) = if model {
            (None, None)
        } else {
            let (stored, written) = self.freeze_picture(segment_id, &point.freeze)?;
            (Some(stored), Some(written))
        };
        let copy = stored.as_ref().map(|image| image.path.clone());
        let remove = || {
            if let Some(written) = &written {
                let _ = std::fs::remove_file(written);
            }
        };
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let requests = cutlass_editor::freeze_requests(
            self.draft(),
            segment_id,
            point.at,
            point.freeze,
            stored,
            cutlass_eval::FREEZE_DURATION,
            &mut fresh,
        );
        let Some(mut requests) = requests else {
            remove();
            return Err(refused("the clip is not on the timeline"));
        };
        media::mark_copies(&mut requests, copy.as_deref().as_slice());
        let still = requests.iter().rev().find_map(|request| match request {
            Request::Place { segment, .. } => Some(segment.id.clone()),
            _ => None,
        });
        if let Err(error) = self.apply(self.revision(), &requests) {
            remove();
            return Err(error);
        }
        still.ok_or_else(|| refused("the still was not placed"))
    }

    /// Save the frame `freeze` holds of clip `segment_id` in the project:
    /// the picture as the draft stores it, and the file written.
    fn freeze_picture(
        &self,
        segment_id: &SegmentId,
        freeze: &cutlass_model::FreezeInfo,
    ) -> Result<(cutlass_editor::FreezeImage, PathBuf), FfiError> {
        let source = self.media_file(&freeze.source_material_path)?;
        let image = cutlass_eval::freeze_image(
            self.preview.readers(),
            &encoders(),
            &source,
            freeze.timestamp,
        )
        .ok_or_else(|| FfiError::Refused {
            reason: "the clip's frame could not be read".to_owned(),
        })?;
        let name = format!(
            "freeze-{}-{}.png",
            segment_id.as_str(),
            freeze.timestamp.0 / 1000
        );
        let (path, written) = media::write_in(self.root(), &name, &image.png, &self.taken_names())?;
        let size = |side: u32| i32::try_from(side).unwrap_or(i32::MAX);
        let image = cutlass_editor::FreezeImage {
            path,
            width: size(image.width),
            height: size(image.height),
        };
        Ok((image, written))
    }

    /// The file a stored media path names: inside the project when it is
    /// relative, as it is when absolute.
    pub(crate) fn media_file(&self, stored: &str) -> Result<PathBuf, FfiError> {
        if stored.is_empty() {
            return Err(FfiError::Refused {
                reason: "the clip has no file".to_owned(),
            });
        }
        let path = Path::new(stored);
        if path.is_absolute() {
            Ok(path.to_path_buf())
        } else {
            self.resolve(path)
        }
    }

    /// Put the video's sound on a clip of its own on a sound row, lined up
    /// with it, as one undo step. A video with no sound is refused.
    pub fn extract_audio(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let (segment, _) = clip::unlocked(self.draft(), segment_id)?;
        let Some(cutlass_model::MaterialRef::Video(video)) =
            self.draft().materials.get(segment.material_id.as_str())
        else {
            return Err(FfiError::Refused {
                reason: "an extract belongs on video".to_owned(),
            });
        };
        let path = if segment.reverse && !video.reverse_path.is_empty() {
            video.reverse_path.clone()
        } else {
            video.path.clone()
        };
        let file = self.media_file(&path)?;
        let heard = self.preview.readers().carries_sound(&file).unwrap_or(false);
        if !heard {
            return Err(FfiError::Refused {
                reason: "the clip has no sound".to_owned(),
            });
        }
        self.place_extracted(segment_id)
    }

    fn place_extracted(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let request = cutlass_editor::extract_request(self.draft(), segment_id, &mut fresh)
            .ok_or_else(|| FfiError::Refused {
                reason: "the clip is not on the timeline".to_owned(),
            })?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Give a video whose sound was extracted its own sound back, as one
    /// undo step. The extracted clip goes when it is still linked to it.
    pub fn recover_audio(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        clip::unlocked(self.draft(), segment_id)?;
        self.apply(
            self.revision(),
            &[Request::RecoverAudio {
                segment_id: segment_id.clone(),
            }],
        )?;
        Ok(())
    }

    /// Mark a beat at `time` on a sound clip, or take off the beat already
    /// there, as one undo step.
    pub fn toggle_beat(&mut self, segment_id: &SegmentId, time: Micros) -> Result<(), FfiError> {
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let mut fresh = |prefix: &str| ids.make(prefix);
        let request = clip::beat_request(self.draft(), segment_id, time, &mut fresh)?;
        self.apply(self.revision(), &[request])?;
        Ok(())
    }

    /// Move a picture from another row onto main, where its start puts it
    /// in the order, as one undo step.
    pub fn to_main(&mut self, segment_id: &SegmentId) -> Result<(), FfiError> {
        let state = self
            .clip_state(segment_id, Micros(0))
            .ok_or_else(|| FfiError::Refused {
                reason: "the clip is not on the timeline".to_owned(),
            })?;
        if !state.can_splice {
            return Err(FfiError::Refused {
                reason: "only a picture on another row moves to main".to_owned(),
            });
        }
        clip::unlocked(self.draft(), segment_id)?;
        let start = clip::locate(self.draft(), segment_id)
            .map_or(Micros(0), |(segment, _)| segment.target.start);
        let track_id = clip::main_row(self.draft())?;
        self.apply(
            self.revision(),
            &[Request::Move {
                segment_id: segment_id.clone(),
                track_id,
                start,
            }],
        )?;
        Ok(())
    }

    /// Put the whole of the picture `material_id` at `at` on a row above
    /// main, a new one when none is clear, as one undo step. Returns the
    /// new clip.
    pub fn add_overlay(&mut self, material_id: &str, at: Micros) -> Result<SegmentId, FfiError> {
        self.add_overlay_part(material_id, at, None)
    }

    /// Put `part` of a library picture, or all of it for `None`, at `at` on
    /// a row above main, as one undo step.
    pub fn add_overlay_part(
        &mut self,
        material_id: &str,
        at: Micros,
        part: Option<ClipPart>,
    ) -> Result<SegmentId, FfiError> {
        let (kind, whole) =
            cutlass_editor::material_span(self.draft(), material_id).ok_or_else(|| {
                FfiError::Refused {
                    reason: "the media is not in the library".to_owned(),
                }
            })?;
        let part = media::part_within(part, whole);
        let duration = part.length();
        if kind != TrackType::Video {
            return Err(FfiError::Refused {
                reason: "an overlay is a photo or a video".to_owned(),
            });
        }
        let at = Micros(at.0.max(0));
        let mut ids = cutlass_editor::FreshIds::new(self.draft(), 0);
        let (track_id, new_lane) = match clip::overlay_row(self.draft(), at, duration) {
            Some(track_id) => (track_id, None),
            None => (TrackId::new(ids.make("track")), Some(TrackType::Video)),
        };
        let place = cutlass_editor::MediaPlace {
            track_id,
            segment_id: SegmentId::new(ids.make("seg")),
            material_id: material_id.to_owned(),
            start: at,
            duration,
            new_lane,
        };
        let mut requests =
            cutlass_editor::media_requests(self.draft(), &place, self.linkage().enabled);
        media::play_from(&mut requests, &place.segment_id, part.start);
        self.apply(self.revision(), &requests)?;
        Ok(place.segment_id)
    }

    /// Whether clips on other rows move and go with the main clip they sit on.
    #[must_use]
    pub fn linkage_enabled(&self) -> bool {
        self.commands.linkage().enabled
    }

    /// Turn linkage on or off and keep the switch with the project. This
    /// is not an undo step.
    pub fn set_linkage_enabled(&mut self, on: bool) -> Result<(), FfiError> {
        let mut settings = self.commands.linkage();
        settings.enabled = on;
        self.commands.set_linkage(settings);
        self.project.set_linkage(settings);
        self.save()
    }

    /// Mute or unmute every clip on a row, as one undo step.
    pub fn set_row_muted(&mut self, track_id: &TrackId, on: bool) -> Result<(), FfiError> {
        self.apply(
            self.revision(),
            &[Request::SetTrackAttribute {
                track_id: track_id.clone(),
                bit: cutlass_model::TrackAttribute::MUTE,
                on,
            }],
        )?;
        Ok(())
    }

    /// Turn the rows `track_ids` off or on from their icons, as one undo
    /// step: each by the bits its kind uses (see
    /// [`cutlass_editor::off_bits`]). A row with no icon is refused.
    pub fn set_rows_off(&mut self, track_ids: &[TrackId], off: bool) -> Result<(), FfiError> {
        let lanes = self.lanes();
        let mut requests = Vec::new();
        for track_id in track_ids {
            let bits = lanes
                .iter()
                .find(|lane| &lane.track_id == track_id)
                .map_or(&[][..], |lane| cutlass_editor::off_bits(lane.group));
            if bits.is_empty() {
                return Err(FfiError::Refused {
                    reason: "that row cannot be turned off".to_owned(),
                });
            }
            requests.extend(bits.iter().map(|bit| Request::SetTrackAttribute {
                track_id: track_id.clone(),
                bit: *bit,
                on: off,
            }));
        }
        if requests.is_empty() {
            return Ok(());
        }
        self.apply(self.revision(), &requests)?;
        Ok(())
    }

    /// Published path for a bundled or cached id. A missing id is an error.
    /// This does not start a transfer.
    pub fn resource(&self, id: &str) -> Result<PathBuf, FfiError> {
        self.cache.resolve(id)
    }
}

/// What playback hears: the session draft, read from the project folder,
/// mastered as the desktop masters it: under the project's limiter, and at
/// its loudness target by `gain_db` (see [`PhoneHost::play_gain_db`]).
fn program<'a>(
    commands: &'a Commands,
    project: &'a Project,
    preview: &'a Preview,
    gain_db: f64,
) -> Program<'a> {
    Program {
        draft: commands.session().draft(),
        revision: commands.revision(),
        root: Some(project.root()),
        readers: preview.readers(),
        gain_db,
    }
}

/// This crate's folder, for test fixtures: `CUTLASS_FFI_DIR` when the
/// tests run on a phone with the fixtures pushed there, else where the
/// crate was built.
#[cfg(test)]
pub(crate) fn crate_dir() -> PathBuf {
    std::env::var_os("CUTLASS_FFI_DIR")
        .map_or_else(|| env!("CARGO_MANIFEST_DIR").into(), PathBuf::from)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use cutlass_session::{EditError, Micros, Request, TrackAttribute, TrackId};
    use cutlass_storage::StorageError;

    use super::PhoneHost;

    /// The few stickers of each published set the stickers crate keeps for
    /// tests, read in as a phone reads its downloaded sets.
    /// The catalog is the process's, so the answer holds it for the test
    /// that reads it: a test that changes it changes it back before it lets
    /// go.
    pub(crate) fn read_test_sticker_sets() -> std::sync::MutexGuard<'static, ()> {
        static CATALOG: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let held = CATALOG
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../stickers/testdata/sets");
        let problems = cutlass_stickers::load_sets(&sets);
        assert!(problems.is_empty(), "{problems:?}");
        held
    }
    use crate::{
        AnimationSide, FfiError, PhoneAnimation, animation_choices, animation_presets, start_log,
    };

    pub(crate) struct Temp {
        pub(crate) path: PathBuf,
    }

    impl Temp {
        pub(crate) fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("cutlass-ffi-host-{}-{n}", std::process::id()));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// A clip takes what is linked to it along, so one picked before its
    /// title was gone with it when the title's own turn came.
    #[test]
    fn a_clip_picked_before_what_is_linked_to_it_goes_with_it() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        fs::create_dir_all(roots.project()).unwrap();
        let path = crate::create_project(roots.project()).unwrap();
        let mut host = PhoneHost::open(&path, &roots.bundle, &roots.cache, 0).unwrap();
        assert!(host.linkage_enabled());
        let photo = host.import(&fixture("pattern.png")).unwrap();
        host.append(&photo).unwrap();
        host.append(&photo).unwrap();
        let over = host.add_overlay(&photo, Micros(0)).unwrap();
        host.trim(&over, false, drag(0, 1_000_000)).unwrap();
        let main = host.draft().main_track().unwrap().segments[0].id.clone();
        let before = host.draft().clone();
        for picked in [[main.clone(), over.clone()], [over, main]] {
            host.remove_clips(&picked).unwrap();
            let left = |draft: &cutlass_session::Draft| -> usize {
                draft.tracks.iter().map(|track| track.segments.len()).sum()
            };
            assert_eq!(left(host.draft()), 1);
            host.undo().unwrap();
            assert_eq!(host.draft(), &before);
        }
    }

    #[test]
    fn picked_titles_go_together_and_copy_together_each_one_step() {
        use crate::clip;
        use cutlass_session::SegmentId;
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let a = host.add_text("A", "", Micros(0)).unwrap();
        let b = host.add_text("B", "", Micros(500_000)).unwrap();
        let revision = host.revision();
        let copies = host.duplicate_clips(&[a.clone(), b.clone()]).unwrap();
        assert_eq!(copies.len(), 2);
        assert_eq!(host.revision(), revision + 1);
        let ends = |host: &PhoneHost, id: &SegmentId| {
            let (segment, _) = clip::locate(host.draft(), id).unwrap();
            (segment.target.start, segment.target.end())
        };
        let last = ends(&host, &a).1.max(ends(&host, &b).1);
        assert!(copies.iter().all(|copy| ends(&host, copy).0 >= last));

        host.remove_clips(&[a.clone(), b.clone(), SegmentId::new("gone")])
            .unwrap();
        assert_eq!(host.revision(), revision + 2);
        assert!(clip::locate(host.draft(), &a).is_none());
        assert!(clip::locate(host.draft(), &b).is_none());
        assert!(host.remove_clips(&[a]).is_err());
        host.undo().unwrap();
        assert!(clip::locate(host.draft(), &b).is_some());
    }

    #[test]
    fn your_own_sticker_is_kept_placed_and_deleted() {
        use crate::{
            import_own_sticker, phone_own_stickers, phone_stickers, phone_stickers_in,
            remove_own_sticker, sticker_sets,
        };
        let _catalog = read_test_sticker_sets();
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let folder = temp.path.join("Stickers");
        assert!(phone_own_stickers(&folder).is_empty());
        let name = import_own_sticker(&folder, &fixture("pattern.png")).unwrap();
        assert_eq!(name, "pattern");
        let own = phone_own_stickers(&folder);
        assert_eq!(own.len(), 1);
        assert!(!own[0].lottie);
        let clip = host
            .add_own_sticker(&folder, &own[0].file_name, Micros(0))
            .unwrap();
        assert_eq!(host.clip_bar(&clip), Some(crate::Bar::StickerClip));
        let named = host
            .lanes()
            .into_iter()
            .flat_map(|lane| lane.clips)
            .find(|placed| placed.id == clip)
            .map(|placed| placed.name);
        assert_eq!(named.as_deref(), Some("pattern"));
        remove_own_sticker(&folder, &own[0].file_name).unwrap();
        assert!(phone_own_stickers(&folder).is_empty());
        assert!(
            host.add_own_sticker(&folder, "pattern.png", Micros(0))
                .is_err()
        );
        assert!(!sticker_sets().is_empty());
        assert!(phone_stickers_in("", &sticker_sets()[0]).len() < phone_stickers().len());
    }

    #[test]
    fn start_log_writes_the_file() {
        let temp = Temp::new();
        let log = start_log(&temp.path).unwrap();
        let text = fs::read_to_string(&log).unwrap();
        assert!(text.contains("log file"), "{text}");
        assert!(text.contains("INFO"), "{text}");
        assert_eq!(log, temp.path.join("cutlass.log"));
    }

    pub(crate) struct Roots<'a> {
        temp: &'a Temp,
        project: PathBuf,
        bundle: PathBuf,
        cache: PathBuf,
    }

    impl Roots<'_> {
        pub(crate) fn new(temp: &Temp) -> Roots<'_> {
            let project = temp.path.join("project");
            let bundle = temp.path.join("bundle");
            let cache = temp.path.join("cache");
            fs::create_dir(&bundle).unwrap();
            Roots {
                temp,
                project,
                bundle,
                cache,
            }
        }

        pub(crate) fn project(&self) -> &Path {
            &self.project
        }

        pub(crate) fn create(&self) -> PhoneHost {
            PhoneHost::create(&self.project, "D", &self.bundle, &self.cache, 0).unwrap()
        }

        pub(crate) fn open(&self) -> PhoneHost {
            PhoneHost::open(&self.project, &self.bundle, &self.cache, 0).unwrap()
        }
    }

    fn mute(host: &PhoneHost, on: bool) -> Request {
        Request::SetTrackAttribute {
            track_id: host.draft().tracks[0].id.clone(),
            bit: TrackAttribute::MUTE,
            on,
        }
    }

    #[test]
    fn an_empty_project_opens() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let host = roots.create();
        assert_eq!(host.draft().id.as_str(), "D");
        assert_eq!(host.draft().tracks.len(), 1);
        assert!(host.draft().tracks[0].is_main());
        assert_eq!(host.draft().duration.0, 0);
        assert_eq!(host.revision(), 0);
        assert!(!host.linkage().enabled);
        assert!(host.report().is_empty());
        assert!(host.root().join("draft_info.json").is_file());
        assert!(!host.is_playing());
        assert_eq!(host.playhead().0, 0);
    }

    #[test]
    fn apply_one_request_and_save_keeps_the_mute() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let revision = host.apply(0, &[mute(&host, true)]).unwrap();
        assert_eq!(revision, 1);
        assert!(
            host.draft().tracks[0]
                .attribute
                .contains(TrackAttribute::MUTE)
        );
        host.save().unwrap();
        let opened = roots.open();
        assert!(
            opened.draft().tracks[0]
                .attribute
                .contains(TrackAttribute::MUTE)
        );
        assert_eq!(opened.revision(), 0);
    }

    #[test]
    fn a_text_row_turned_off_is_hidden_in_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let text = host.add_text("Hi", "", Micros(0)).unwrap();
        let row = host
            .lanes()
            .into_iter()
            .find(|lane| lane.clips.iter().any(|clip| clip.id == text))
            .unwrap();
        assert!(!row.off);
        host.set_rows_off(std::slice::from_ref(&row.track_id), true)
            .unwrap();
        let track = |host: &PhoneHost| {
            host.draft()
                .tracks
                .iter()
                .find(|track| track.id == row.track_id)
                .unwrap()
                .attribute
        };
        assert!(track(&host).contains(TrackAttribute::HIDE));
        assert!(
            !track(&host).contains(TrackAttribute::MUTE),
            "text has nothing to mute"
        );
        assert!(
            host.lanes()
                .iter()
                .any(|lane| lane.track_id == row.track_id && lane.off)
        );
        host.undo().unwrap();
        assert!(!track(&host).contains(TrackAttribute::HIDE));
        let main = host.lanes().into_iter().find(|lane| lane.main).unwrap();
        assert!(matches!(
            host.set_rows_off(&[main.track_id], true),
            Err(FfiError::Refused { .. })
        ));
    }

    #[test]
    fn what_is_added_after_its_row_is_turned_off_is_on_a_row_that_is_on() {
        type Add = fn(&mut PhoneHost, Micros) -> cutlass_session::SegmentId;
        let adds: [(&str, Add); 5] = [
            ("text", |host, at| host.add_text("Hi", "", at).unwrap()),
            ("effect", |host, at| {
                let id = crate::phone_effects().remove(0).id;
                host.add_effect(&id, at).unwrap()
            }),
            ("sticker", |host, at| {
                let id = crate::phone_stickers().remove(0).id;
                host.add_sticker(&id, at).unwrap()
            }),
            ("filter", |host, at| {
                let id = crate::phone_filters().remove(0).id;
                host.add_filter(&id, at).unwrap()
            }),
            ("adjustment", |host, at| host.add_adjustment(at).unwrap()),
        ];
        for (what, add) in adds {
            let temp = Temp::new();
            let roots = Roots::new(&temp);
            let mut host = roots.create();
            let row = |host: &PhoneHost, clip: &cutlass_session::SegmentId| {
                host.lanes()
                    .into_iter()
                    .find(|lane| lane.clips.iter().any(|own| own.id == *clip))
                    .map(|lane| (lane.track_id, lane.off))
                    .unwrap()
            };
            let first = add(&mut host, Micros(0));
            let (off, _) = row(&host, &first);
            host.set_rows_off(std::slice::from_ref(&off), true).unwrap();
            // Its time is free on the row that is off.
            let second = add(&mut host, Micros(60_000_000));
            let (on, is_off) = row(&host, &second);
            assert!(on != off && !is_off, "{what}");
            assert_eq!(row(&host, &first), (off.clone(), true), "{what}");
            // The next one shares the new row, and one undo takes one away.
            let third = add(&mut host, Micros(120_000_000));
            assert_eq!(row(&host, &third), (on, false), "{what}");
            host.undo().unwrap();
            host.undo().unwrap();
            assert!(!host.lanes().iter().any(|lane| {
                lane.clips
                    .iter()
                    .any(|own| own.id == second || own.id == third)
            }));
        }
    }

    #[test]
    fn a_failed_request_leaves_the_draft_and_the_file() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let before = host.draft().clone();
        let on_disk = fs::read(host.root().join("draft_info.json")).unwrap();
        let error = host
            .apply(
                0,
                &[
                    mute(&host, true),
                    Request::SetTrackAttribute {
                        track_id: TrackId::new("missing"),
                        bit: TrackAttribute::HIDE,
                        on: true,
                    },
                ],
            )
            .unwrap_err();
        assert!(matches!(
            error,
            FfiError::Edit(EditError::MissingTrack { .. })
        ));
        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), 0);
        host.save().unwrap();
        assert_eq!(
            fs::read(host.root().join("draft_info.json")).unwrap(),
            on_disk
        );
    }

    #[test]
    fn undo_restores_the_draft() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.apply(0, &[mute(&host, true)]).unwrap();
        let revision = host.undo().unwrap();
        assert_eq!(revision, 2);
        assert_eq!(host.draft().tracks[0].attribute.0, 0);
        assert!(matches!(
            host.undo().unwrap_err(),
            FfiError::Edit(EditError::EmptyUndo)
        ));
    }

    #[test]
    fn a_path_that_leaves_the_project_is_refused() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let host = roots.create();
        let secret = roots.temp.path.join("secret");
        fs::write(&secret, b"known-secret").unwrap();
        let error = host.resolve(Path::new("../secret")).unwrap_err();
        assert!(matches!(
            &error,
            FfiError::PathEscapes { name } if name == "../secret"
        ));
        assert_eq!(fs::read(&secret).unwrap(), b"known-secret");
        let inside = host.resolve(Path::new("draft_info.json")).unwrap();
        assert!(inside.starts_with(host.root()));
        assert!(inside.is_file());
    }

    #[test]
    fn a_missing_storage_id_is_an_error() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let host = roots.create();
        let error = host.resource("glow").unwrap_err();
        assert!(matches!(
            &error,
            FfiError::Storage(StorageError::Missing { .. })
        ));
        assert!(error.to_string().contains("glow"), "{error}");
        assert!(
            fs::read_dir(roots.cache.join("incoming"))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn play_does_not_rewrite_the_draft() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let before = host.draft().clone();
        host.play().unwrap();
        assert!(!host.is_playing());
        assert_eq!(host.playhead().0, 0);
        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), 0);
    }

    #[test]
    fn the_phone_can_name_the_draft_and_the_clock() {
        let draft = cutlass_store::Draft::empty("D");
        assert_eq!(draft.id.as_str(), "D");
        let linkage = cutlass_session::linkage_from_biz(None, draft.id.as_str(), false);
        assert!(!linkage.enabled);
        assert_eq!(Micros(5).0, 5);
    }

    pub(crate) fn fixture(name: &str) -> PathBuf {
        crate::crate_dir().join("../engine/fixtures").join(name)
    }

    pub(crate) fn still(duration: i64) -> crate::Probed {
        crate::Probed::Video {
            meta: cutlass_model::MetaType::Photo,
            width: 16,
            height: 16,
            duration,
            has_audio: false,
        }
    }

    #[test]
    fn an_imported_still_is_copied_in_and_appends_to_the_end_of_main() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let source = fixture("pattern.png");
        let first = host.import_probed(&source, still(2_000_000)).unwrap();
        let second = host.import_probed(&source, still(1_000_000)).unwrap();
        assert_ne!(first, second);
        let videos = &host.draft().materials.videos;
        assert_eq!(videos[0].path, "Resources/pattern.png");
        assert_eq!(videos[1].path, "Resources/pattern 2.png");
        assert_eq!(videos[0].kind, "photo");
        assert!(host.root().join("Resources/pattern 2.png").is_file());

        host.append(&first).unwrap();
        let segment = host.append(&second).unwrap();
        let main = &host.draft().tracks[0];
        assert_eq!(main.segments.len(), 2);
        assert_eq!(main.segments[1].id, segment);
        assert_eq!(
            main.segments[1].target,
            cutlass_model::TimeRange::new(2_000_000, 1_000_000)
        );
        let revision = host.revision();
        host.undo().unwrap();
        assert_eq!(host.draft().tracks[0].segments.len(), 1);
        assert!(host.revision() > revision);
    }

    #[test]
    fn the_first_picture_sizes_an_original_canvas_and_a_ratio_is_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let tall = crate::Probed::Video {
            meta: cutlass_model::MetaType::Photo,
            width: 1_080,
            height: 1_920,
            duration: 1_000_000,
            has_audio: false,
        };
        let first = host.import_probed(&fixture("pattern.png"), tall).unwrap();
        host.append(&first).unwrap();
        let canvas = |host: &PhoneHost| {
            let canvas = &host.draft().canvas_config;
            (canvas.width, canvas.height, canvas.ratio.clone())
        };
        assert_eq!(canvas(&host), (1_080, 1_920, "original".to_owned()));
        let second = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        host.append(&second).unwrap();
        assert_eq!(canvas(&host), (1_080, 1_920, "original".to_owned()));

        host.set_ratio("16:9").unwrap();
        assert_eq!(canvas(&host), (1_920, 1_080, "16:9".to_owned()));
        let revision = host.revision();
        host.set_ratio("16:9").unwrap();
        assert_eq!(host.revision(), revision);
        assert!(
            host.ratios()
                .iter()
                .any(|ratio| ratio.chosen && ratio.ratio == "16:9")
        );
        assert!(host.set_ratio("custom").is_err());

        host.set_ratio("original").unwrap();
        assert_eq!(canvas(&host), (1_080, 1_920, "original".to_owned()));
        host.undo().unwrap();
        assert_eq!(canvas(&host), (1_920, 1_080, "16:9".to_owned()));
    }

    #[test]
    fn a_preview_gesture_moves_a_picture_as_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let stage = host.stage(&clip, Micros(0)).unwrap();
        let middle = (stage.canvas_width / 2.0, stage.canvas_height / 2.0);
        assert_eq!(
            host.stage_pick(Micros(0), middle.0, middle.1),
            Some(clip.clone())
        );
        assert_eq!(host.stage_pick(Micros(0), -1.0, -1.0), None);
        assert!(host.stage_move(1.0, 1.0, 1.0, 0.0).is_err());

        let steps = host.revision();
        host.stage_begin(&clip, Micros(0)).unwrap();
        host.stage_move(0.0, 0.0, 1.0, 0.0).unwrap();
        assert_eq!(host.revision(), steps);
        host.stage_move(100.0, 0.0, 1.0, 0.0).unwrap();
        let moved = host.stage_move(200.0, 0.0, 0.5, 30.0).unwrap();
        // While the gesture is open the box read is the one the last step
        // gave, guides and all, for a shell that does not wait for it.
        assert_eq!(host.stage(&clip, Micros(0)).as_ref(), Some(&moved));
        host.stage_end();
        assert!(host.revision() > steps);
        assert_eq!(
            host.stage(&clip, Micros(0)).unwrap().center_x,
            moved.center_x
        );
        assert!((moved.center_x - middle.0 - 200.0).abs() < 1e-6);
        assert!((moved.turn - 30.0).abs() < 1e-6);
        let segment = &host.draft().tracks[0].segments[0];
        assert!((segment.uniform_scale.value - 0.5).abs() < 1e-9);

        host.undo().unwrap();
        let back = host.stage(&clip, Micros(0)).unwrap();
        assert_eq!((back.center_x, back.turn), (middle.0, 0.0));
    }

    #[test]
    fn the_keyframe_button_keys_a_clip_and_a_drag_keys_it_again_later() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let none = host.keyframes(&clip, Micros(0)).unwrap();
        assert!(none.times.is_empty() && none.here.is_none());

        host.toggle_keyframe(&clip, Micros(100_000)).unwrap();
        let keyed = host.keyframes(&clip, Micros(110_000)).unwrap();
        assert_eq!(keyed.times, [Micros(100_000)]);
        assert_eq!(keyed.here, Some(Micros(100_000)));
        assert_eq!(host.keyframes(&clip, Micros(500_000)).unwrap().here, None);

        let middle = host.stage(&clip, Micros(500_000)).unwrap().center_x;
        host.stage_begin(&clip, Micros(500_000)).unwrap();
        host.stage_move(200.0, 0.0, 1.0, 0.0).unwrap();
        host.stage_end();
        let keyed = host.keyframes(&clip, Micros(500_000)).unwrap();
        assert_eq!(keyed.times, [Micros(100_000), Micros(500_000)]);
        let halfway = host.stage(&clip, Micros(300_000)).unwrap().center_x;
        assert!((halfway - middle - 100.0).abs() < 1e-6, "{halfway}");

        host.toggle_keyframe(&clip, Micros(495_000)).unwrap();
        assert_eq!(
            host.keyframes(&clip, Micros(0)).unwrap().times,
            [Micros(100_000)]
        );
        assert!(host.toggle_keyframe(&clip, Micros(2_000_000)).is_err());
        host.undo().unwrap();
        assert_eq!(host.keyframes(&clip, Micros(0)).unwrap().times.len(), 2);
    }

    #[test]
    fn a_picture_takes_an_in_and_an_out_animation_from_the_presets() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let none = host.animations(&clip).unwrap();
        assert_eq!(
            (none.enter, none.leave, none.length),
            (None, None, Micros(1_000_000))
        );

        let presets = animation_presets();
        let zoom = presets
            .iter()
            .find(|preset| !preset.enter && preset.name == "Zoom Out")
            .unwrap();
        host.set_animation(
            &clip,
            false,
            Some(zoom.resource_id.clone()),
            Micros(5_000_000),
        )
        .unwrap();
        let set = host.animations(&clip).unwrap();
        assert_eq!(
            set.leave,
            Some(PhoneAnimation {
                resource_id: zoom.resource_id.clone(),
                duration: Micros(1_000_000),
            })
        );
        assert!(
            host.set_animation(&clip, true, Some(zoom.resource_id.clone()), Micros(1))
                .is_err()
        );
        host.set_animation(&clip, false, None, Micros(0)).unwrap();
        assert_eq!(host.animations(&clip).unwrap().leave, None);
        host.undo().unwrap();
        assert!(host.animations(&clip).unwrap().leave.is_some());
    }

    #[test]
    fn a_title_alone_takes_a_loop_and_letter_animations() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(2_000_000))
            .unwrap();
        let picture = host.append(&id).unwrap();
        assert!(!host.animations(&picture).unwrap().title);
        assert!(animation_choices(AnimationSide::Loop, false).is_empty());
        let pulse = animation_choices(AnimationSide::Loop, true)
            .into_iter()
            .next()
            .unwrap();
        assert!(
            host.set_animation_on(
                &picture,
                AnimationSide::Loop,
                Some(pulse.resource_id.clone()),
                pulse.duration
            )
            .is_err()
        );
        assert!(
            animation_choices(AnimationSide::In, true).len()
                > animation_choices(AnimationSide::In, false).len()
        );

        let title = host.add_text("Hi", "", Micros(0)).unwrap();
        assert!(host.animations(&title).unwrap().title);
        host.set_animation_on(
            &title,
            AnimationSide::Loop,
            Some(pulse.resource_id.clone()),
            pulse.duration,
        )
        .unwrap();
        let looped = host.animations(&title).unwrap().looped.unwrap();
        assert_eq!(looped.resource_id, pulse.resource_id);
        host.set_animation_on(&title, AnimationSide::Loop, None, Micros(0))
            .unwrap();
        assert!(host.animations(&title).unwrap().looped.is_none());
    }

    #[test]
    fn a_graph_eases_the_span_the_playhead_is_in() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        host.toggle_keyframe(&clip, Micros(0)).unwrap();
        let start = host.stage(&clip, Micros(0)).unwrap().center_x;
        host.stage_begin(&clip, Micros(800_000)).unwrap();
        host.stage_move(400.0, 0.0, 1.0, 0.0).unwrap();
        host.stage_end();

        let keys = host.keyframes(&clip, Micros(0)).unwrap();
        assert_eq!(
            (keys.span, keys.graph.as_deref()),
            (Some(Micros(800_000)), None)
        );
        assert_eq!(host.keyframes(&clip, Micros(800_000)).unwrap().span, None);
        assert!(host.ease_keyframes(&clip, Micros(900_000), None).is_err());

        let straight = host.stage(&clip, Micros(400_000)).unwrap().center_x;
        assert!((straight - start - 200.0).abs() < 1e-6, "{straight}");
        host.ease_keyframes(&clip, Micros(400_000), Some("Ease In".to_owned()))
            .unwrap();
        let keys = host.keyframes(&clip, Micros(400_000)).unwrap();
        assert_eq!(keys.graph.as_deref(), Some("Ease In"));
        let eased = host.stage(&clip, Micros(400_000)).unwrap().center_x;
        assert!(eased < straight - 50.0, "{eased} {straight}");
        host.undo().unwrap();
        assert_eq!(host.keyframes(&clip, Micros(400_000)).unwrap().graph, None);

        let graphs = crate::graphs();
        assert_eq!(graphs.len(), 27);
        assert_eq!(graphs[26].name, "Hold");
        assert_eq!(graphs[0].name, "Linear");
        for graph in &graphs {
            let (first, last) = (graph.points[0], graph.points[graph.points.len() - 1]);
            assert_eq!(first, (0.0, 0.0), "{}", graph.name);
            assert!((last.0 - 1.0).abs() < 1e-9 && (last.1 - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn a_drawn_background_goes_behind_every_main_picture_and_draws() {
        use crate::{PhoneBackground, background_design_poster, background_designs};

        let designs = background_designs();
        assert!(designs.len() > 40);
        let name = designs[0].name.clone();
        let tile = background_design_poster(&name, 8, 6).unwrap();
        assert_eq!(tile.len(), 8 * 6 * 4);
        assert!(background_design_poster("no such design", 8, 6).is_none());

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let pattern = PhoneBackground::Pattern(name.clone());
        assert!(host.set_background(&pattern).is_err());
        for _ in 0..2 {
            let id = host
                .import_probed(&fixture("pattern.png"), still(1_000_000))
                .unwrap();
            host.append(&id).unwrap();
        }
        assert!(
            host.set_background(&PhoneBackground::Pattern("no such design".to_owned()))
                .is_err()
        );
        host.set_background(&pattern).unwrap();
        assert_eq!(host.background(), pattern);
        let canvases = &host.draft().materials.canvases;
        assert_eq!(canvases.len(), 2);
        assert!(canvases.iter().all(|canvas| {
            canvas.kind == "canvas_pattern"
                && canvas
                    .pattern
                    .as_ref()
                    .is_some_and(|stored| stored.name == name)
        }));

        host.set_background(&PhoneBackground::Blur(0.05)).unwrap();
        assert_eq!(host.background(), PhoneBackground::Blur(0.05));
        assert!(
            host.draft()
                .materials
                .canvases
                .iter()
                .all(|canvas| canvas.pattern.is_none())
        );
        host.undo().unwrap();
        assert_eq!(host.background(), pattern);
        host.set_background(&PhoneBackground::None).unwrap();
        assert!(host.draft().materials.canvases.is_empty());
    }

    #[test]
    fn a_picture_added_later_has_the_background_the_others_have() {
        use crate::{PhoneBackground, background_designs};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let first = host.append(&id).unwrap();
        let design = PhoneBackground::Pattern(background_designs()[0].name.clone());
        for background in [design.clone(), PhoneBackground::Blur(0.05)] {
            host.set_background(&background).unwrap();
            let before = host.draft().clone();
            let added = host.append(&id).unwrap();
            assert_eq!(host.background(), background);
            // Behind the new clip as behind the first, each its own.
            let canvas = |clip: &cutlass_session::SegmentId| {
                let main = host.draft().main_track().unwrap();
                let segment = main.segments.iter().find(|own| own.id == *clip).unwrap();
                let mut canvases = host.draft().materials.canvases.iter();
                canvases
                    .find(|canvas| segment.extra_material_refs.contains(&canvas.id))
                    .unwrap()
                    .clone()
            };
            let (one, two) = (canvas(&first), canvas(&added));
            assert_ne!(one.id, two.id);
            assert_eq!((&one.kind, one.blur), (&two.kind, two.blur));
            assert_eq!(one.pattern, two.pattern);
            // One step, the clip and what is behind it.
            host.undo().unwrap();
            assert_eq!(host.draft(), &before);
        }

        // An overlay and a sound have nothing behind them, and a color is
        // the project's, not the clip's.
        host.add_overlay(&id, Micros(0)).unwrap();
        assert_eq!(host.draft().materials.canvases.len(), 1);
        host.undo().unwrap();
        host.set_background(&PhoneBackground::Color("#E5484D".to_owned()))
            .unwrap();
        host.append(&id).unwrap();
        assert!(host.draft().materials.canvases.is_empty());

        // Clips that differ are left as they are: there is none to follow.
        host.set_background(&design).unwrap();
        let revision = host.revision();
        host.apply(
            revision,
            &[Request::SetLetterboxBlur {
                segment_id: first.clone(),
                blur: None,
                canvas_id: cutlass_model::MaterialId::new(""),
            }],
        )
        .unwrap();
        host.append(&id).unwrap();
        assert_eq!(host.draft().materials.canvases.len(), 1);
    }

    /// A project made elsewhere can hold a background no request takes: a
    /// blur out of range, a design of seven colors. Copying it behind an
    /// added clip must not keep the clip out.
    #[test]
    fn a_picture_is_added_though_the_others_background_is_one_no_request_takes() {
        use crate::{PhoneBackground, background_designs};

        fn canvases(value: &mut serde_json::Value, change: &dyn Fn(&mut serde_json::Value)) {
            match value {
                serde_json::Value::Object(map) => {
                    let kind = map.get("type").and_then(|kind| kind.as_str());
                    if matches!(kind, Some("canvas_blur" | "canvas_pattern")) {
                        change(value);
                    } else {
                        map.values_mut().for_each(|inner| canvases(inner, change));
                    }
                }
                serde_json::Value::Array(list) => {
                    list.iter_mut().for_each(|inner| canvases(inner, change));
                }
                _ => {}
            }
        }
        let design = PhoneBackground::Pattern(background_designs()[0].name.clone());
        let blur = PhoneBackground::Blur(0.05);
        type Change = fn(&mut serde_json::Value);
        // What the file is given, and the blur behind the added clip, if any.
        let cases: [(&PhoneBackground, Change, Option<f64>); 4] = [
            (&blur, |canvas| canvas["blur"] = 1.5.into(), Some(1.0)),
            (&blur, |canvas| canvas["blur"] = (-0.5).into(), None),
            (
                &design,
                |canvas| canvas["pattern"]["colors"] = vec!["#102030"; 7].into(),
                None,
            ),
            (
                &design,
                |canvas| canvas["pattern"]["colors"] = vec!["#FFF"].into(),
                None,
            ),
        ];
        for (index, (background, change, behind)) in cases.into_iter().enumerate() {
            let temp = Temp::new();
            let roots = Roots::new(&temp);
            let mut host = roots.create();
            let id = host
                .import_probed(&fixture("pattern.png"), still(1_000_000))
                .unwrap();
            host.append(&id).unwrap();
            host.append(&id).unwrap();
            host.set_background(background).unwrap();
            host.save().unwrap();
            let written = host.draft().materials.canvases.clone();
            drop(host);
            let file = roots.project.join("draft_info.json");
            let mut draft: serde_json::Value =
                serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
            canvases(&mut draft, &change);
            fs::write(&file, serde_json::to_vec(&draft).unwrap()).unwrap();

            let mut host = roots.open();
            // The file's own value is read as it is, and still chosen.
            assert_ne!(host.background(), PhoneBackground::None, "case {index}");
            assert_ne!(host.draft().materials.canvases, written, "case {index}");
            let before = host.draft().clone();
            let added = host
                .append(&id)
                .unwrap_or_else(|error| panic!("case {index}: the clip was kept out: {error}"));
            let main = host.draft().main_track().unwrap();
            assert_eq!(main.segments.len(), 3, "case {index}");
            let segment = main.segments.iter().find(|own| own.id == added).unwrap();
            let canvas = host
                .draft()
                .materials
                .canvases
                .iter()
                .find(|canvas| segment.extra_material_refs.contains(&canvas.id));
            assert_eq!(
                canvas.map(|canvas| (canvas.kind.as_str(), canvas.blur)),
                behind.map(|blur| ("canvas_blur", blur)),
                "case {index}"
            );
            // Still one step, and the clips that were there are untouched.
            host.undo().unwrap();
            assert_eq!(host.draft(), &before, "case {index}");
        }
    }

    #[test]
    fn a_blur_goes_behind_every_main_picture_and_a_color_takes_its_place() {
        use crate::PhoneBackground;

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        assert!(host.set_background(&PhoneBackground::Blur(0.05)).is_err());
        for _ in 0..2 {
            let id = host
                .import_probed(&fixture("pattern.png"), still(1_000_000))
                .unwrap();
            host.append(&id).unwrap();
        }
        assert_eq!(host.background(), PhoneBackground::None);

        host.set_background(&PhoneBackground::Blur(0.05)).unwrap();
        assert_eq!(host.background(), PhoneBackground::Blur(0.05));
        let canvases = &host.draft().materials.canvases;
        assert_eq!(canvases.len(), 2);
        assert_ne!(canvases[0].id, canvases[1].id);
        let revision = host.revision();
        host.set_background(&PhoneBackground::Blur(0.05)).unwrap();
        assert_eq!(host.revision(), revision);

        host.set_background(&PhoneBackground::Color("#E5484D".to_owned()))
            .unwrap();
        assert_eq!(
            host.background(),
            PhoneBackground::Color("#E5484D".to_owned())
        );
        assert!(host.draft().materials.canvases.is_empty());
        host.undo().unwrap();
        assert_eq!(host.background(), PhoneBackground::Blur(0.05));

        host.set_background(&PhoneBackground::None).unwrap();
        assert_eq!(host.background(), PhoneBackground::None);
        assert_eq!(host.draft().canvas_config.background, None);
    }

    #[test]
    fn play_ticks_through_the_cut_and_stops_at_its_end_without_writing_the_draft() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(100_000))
            .unwrap();
        host.append(&id).unwrap();
        let before = host.draft().clone();
        let revision = host.revision();

        host.play().unwrap();
        assert!(host.is_playing());
        assert_eq!(host.tick(40_000).0, 40_000);
        host.pause();
        assert_eq!(host.tick(40_000).0, 40_000, "a paused playhead holds");
        host.seek(Micros(90_000));
        host.play().unwrap();
        assert_eq!(host.tick(40_000).0, 100_000);
        assert!(!host.is_playing(), "play stops at the end of the cut");
        host.play().unwrap();
        assert_eq!(host.playhead().0, 0, "play from the end starts over");
        host.seek(Micros(5_000_000));
        assert_eq!(host.playhead().0, 100_000, "a seek stays inside the cut");

        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), revision);
    }

    fn drag(row: u32, time: i64) -> crate::Drag {
        crate::Drag {
            row,
            time: Micros(time),
            snap: Micros(0),
            playhead: Micros(0),
        }
    }

    fn two_stills(
        host: &mut PhoneHost,
    ) -> (cutlass_session::SegmentId, cutlass_session::SegmentId) {
        let source = fixture("pattern.png");
        let first = host.import_probed(&source, still(2_000_000)).unwrap();
        let second = host.import_probed(&source, still(1_000_000)).unwrap();
        (host.append(&first).unwrap(), host.append(&second).unwrap())
    }

    #[test]
    fn a_transition_goes_on_a_cut_swaps_grows_spreads_and_comes_off() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, second) = two_stills(&mut host);
        let source = fixture("pattern.png");
        let third = host.import_probed(&source, still(1_000_000)).unwrap();
        let third = host.append(&third).unwrap();

        let shelf = crate::phone_transitions();
        assert!(shelf.len() > 20);
        assert!(shelf.iter().all(|item| !item.name.is_empty()));
        assert!(!crate::phone_transition_categories().is_empty());

        let cuts = host.cuts();
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[0].outgoing_id, first);
        assert_eq!(cuts[0].at, Micros(2_000_000));
        assert_eq!(cuts[0].transition, None);
        assert_eq!(cuts[0].duration, Micros(0));

        let before = host.draft().clone();
        host.set_transition(&first, &shelf[0].id).unwrap();
        let cut = &host.cuts()[0];
        assert_eq!(cut.transition.as_deref(), Some(shelf[0].id.as_str()));
        assert_eq!(cut.name, shelf[0].name);
        assert!(cut.shortest.0 > 0 && cut.longest >= cut.duration);
        // Swapping keeps one blend on the cut.
        host.set_transition(&first, &shelf[3].id).unwrap();
        assert_eq!(host.draft().materials.transitions.len(), 1);
        assert_eq!(host.cuts()[0].name, shelf[3].name);

        host.set_transition_length(&first, Micros(800_000)).unwrap();
        assert_eq!(host.cuts()[0].duration, Micros(800_000));
        host.transition_everywhere(&first).unwrap();
        assert_eq!(host.cuts()[1].name, shelf[3].name);
        assert_eq!(host.draft().materials.transitions.len(), 2);

        host.remove_transition(&second).unwrap();
        assert_eq!(host.cuts()[1].transition, None);
        assert!(host.remove_transition(&second).is_err());
        assert!(host.set_transition(&third, &shelf[0].id).is_err());
        assert!(host.set_transition(&first, "transition:nope").is_err());
        assert!(host.set_transition_length(&second, Micros(1)).is_err());

        for _ in 0..5 {
            host.undo().unwrap();
        }
        assert_eq!(host.draft(), &before);
    }

    #[test]
    fn a_dragged_edge_trims_the_clip_as_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (_, second) = two_stills(&mut host);
        let landed = host.trim(&second, false, drag(0, 2_500_000)).unwrap();
        assert_eq!(landed.0, 2_500_000);
        let main = &host.draft().tracks[0];
        assert_eq!(
            main.segments[1].target,
            cutlass_model::TimeRange::new(2_000_000, 500_000)
        );
        host.undo().unwrap();
        assert_eq!(
            host.draft().tracks[0].segments[1].target,
            cutlass_model::TimeRange::new(2_000_000, 1_000_000)
        );
        let past = host.trim(&second, true, drag(0, 9_000_000)).unwrap();
        assert!(past.0 < 3_000_000, "the start edge stays before the end");
    }

    #[test]
    fn volume_and_speed_reach_the_rows_and_a_bad_value_changes_nothing() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, second) = two_stills(&mut host);
        host.set_volume(&first, 0.5).unwrap();
        let clip = &host.lanes()[0].clips[0];
        assert_eq!(clip.volume, 0.5);
        host.undo().unwrap();
        assert_eq!(host.lanes()[0].clips[0].volume, 1.0);

        let before = host.draft().clone();
        let revision = host.revision();
        for volume in [-1.0, f64::NAN] {
            assert!(host.set_volume(&first, volume).is_err());
        }
        for speed in [0.0, -2.0, f64::NAN] {
            assert!(host.set_speed(&first, speed).is_err());
        }
        assert!(
            host.set_volume(&cutlass_session::SegmentId::new("nope"), 0.5)
                .is_err()
        );
        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), revision);

        host.set_speed(&first, 2.0).unwrap();
        let clips = &host.lanes()[0].clips;
        assert_eq!(clips[0].speed, 2.0);
        assert_eq!(clips[0].duration.0, 1_000_000);
        // The magnet packs the next clip against the shorter one.
        assert_eq!(clips[1].id, second);
        assert_eq!(clips[1].start.0, 1_000_000);
    }

    /// `count` photos on main and three rows of `count` overlays of 2.5 s,
    /// one every 4 s, made by hand in a new project of a phone. Drops the
    /// first photo near the start, in the middle, near the end and last.
    fn drop_the_first_of(count: i64) {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        fs::create_dir_all(roots.project()).unwrap();
        let path = crate::create_project(roots.project()).unwrap();
        let mut host = PhoneHost::open(&path, &roots.bundle, &roots.cache, 0).unwrap();
        assert!(host.linkage_enabled());
        let photo = host.import(&fixture("pattern.png")).unwrap();
        for _ in 0..count {
            host.append(&photo).unwrap();
        }
        for n in 0..count * 3 {
            let at = (n % count) * 4_000_000 + (n / count) * 300_000;
            let id = host.add_overlay(&photo, Micros(at)).unwrap();
            host.trim(&id, false, drag(0, at + 2_500_000)).unwrap();
        }
        let before = host.draft().clone();
        let row = before.main_track().unwrap();
        let first = row.segments[0].id.clone();
        let last = u32::try_from(count).unwrap() - 1;
        for place in [1, last / 2, last - 1, last] {
            let began = std::time::Instant::now();
            host.reorder(&first, place)
                .unwrap_or_else(|error| panic!("to {place}: {error}"));
            println!(
                "to {place}: {:?}, {} rows",
                began.elapsed(),
                host.draft().tracks.len()
            );
            let main = host.draft().main_track().unwrap();
            assert_eq!(cutlass_editor::place_of(main, &first), Some(place as usize));
            let clips = |draft: &cutlass_session::Draft| -> usize {
                draft.tracks.iter().map(|track| track.segments.len()).sum()
            };
            assert_eq!(clips(host.draft()), clips(&before));
            host.undo().unwrap();
            assert_eq!(host.draft(), &before);
        }
    }

    #[test]
    fn the_first_main_clip_drops_anywhere_under_many_overlays() {
        drop_the_first_of(20);
    }

    #[test]
    #[ignore = "makes a thousand clips one by one; for a release build"]
    fn the_first_main_clip_drops_anywhere_in_a_project_of_a_thousand_clips() {
        drop_the_first_of(250);
    }

    #[test]
    fn a_main_clip_changes_places_as_one_undo_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, second) = two_stills(&mut host);
        host.reorder(&first, 1).unwrap();
        let order: Vec<_> = host.lanes()[0]
            .clips
            .iter()
            .map(|clip| clip.id.clone())
            .collect();
        assert_eq!(order, [second.clone(), first.clone()]);
        assert_eq!(host.lanes()[0].clips[0].start.0, 0);
        host.undo().unwrap();
        let order: Vec<_> = host.lanes()[0]
            .clips
            .iter()
            .map(|clip| clip.id.clone())
            .collect();
        assert_eq!(order, [first, second]);

        let before = host.draft().clone();
        let error = host
            .reorder(&cutlass_session::SegmentId::new("nope"), 0)
            .unwrap_err();
        assert!(matches!(error, FfiError::Refused { .. }), "{error:?}");
        assert_eq!(host.draft(), &before);
    }

    /// A folder holding the repo's sample face as `Sample.ttf`.
    fn font_folder(temp: &Temp) -> PathBuf {
        let folder = temp.path.join("fonts");
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("Sample.ttf"),
            include_bytes!("../../font/fixtures/sample.ttf"),
        )
        .unwrap();
        folder
    }

    #[test]
    fn text_goes_on_a_free_text_row_in_a_found_face_and_draws() {
        use crate::{Bar, NEW_TEXT_LENGTH, PhoneFont, PhoneText, SegmentId};

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let plain = host.frame(Micros(500_000)).unwrap();

        // Before any folder is looked in, the families that ship with the
        // program are there, the plainest first.
        let shipped = host.fonts();
        assert_eq!(
            shipped.first(),
            Some(&PhoneFont {
                name: "Inter[opsz,wght].ttf".to_owned(),
                label: "Inter Regular".to_owned(),
            })
        );
        assert!(shipped.len() > 100, "{} faces", shipped.len());
        // A folder's faces are listed among them, by label.
        host.set_font_folders(&[font_folder(&temp)]);
        let fonts = host.fonts();
        assert_eq!(fonts.len(), shipped.len() + 1);
        assert!(fonts.contains(&PhoneFont {
            name: "Sample.ttf".to_owned(),
            label: "Sample".to_owned(),
        }));
        // The search leaves the faces with every word typed.
        let found = |query: &str| -> Vec<String> {
            host.fonts_matching(query)
                .into_iter()
                .map(|font| font.label)
                .collect()
        };
        assert_eq!(found("sample"), ["Sample"]);
        assert_eq!(found("black poppins"), ["Poppins Black"]);
        assert_eq!(found("").len(), fonts.len());
        assert!(found("no such face").is_empty());
        // New text starts in the plainest shipped face when the phone
        // has none of the common ones.
        let first = host.add_text("A", "", Micros(0)).unwrap();
        let PhoneText { content, face, .. } = host.text(&first).unwrap();
        assert_eq!(
            (content.as_str(), face.as_str()),
            ("A", "Inter[opsz,wght].ttf")
        );
        assert!(host.frame(Micros(500_000)).unwrap() != plain);

        // Room after the first clip: same row. Overlapping it: a new row.
        let after = host.add_text("Later", "", NEW_TEXT_LENGTH).unwrap();
        let over = host
            .add_text("Over", "Sample.ttf", Micros(1_000_000))
            .unwrap();
        let row_of = |host: &PhoneHost, id: &SegmentId| {
            host.lanes()
                .into_iter()
                .position(|lane| lane.clips.iter().any(|clip| &clip.id == id))
                .unwrap()
        };
        assert_eq!(row_of(&host, &first), row_of(&host, &after));
        assert_ne!(row_of(&host, &first), row_of(&host, &over));
        assert_eq!(host.clip_bar(&first), Some(Bar::TextClip));

        host.set_text(&first, "Hello").unwrap();
        assert_eq!(host.text(&first).unwrap().content, "Hello");
        host.undo().unwrap();
        assert_eq!(host.text(&first).unwrap().content, "A");
    }

    #[test]
    fn a_slider_drag_restyles_a_title_in_one_step() {
        use crate::TextStyleChange;

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        host.set_font_folders(&[font_folder(&temp)]);
        let title = host.add_text("A", "", Micros(0)).unwrap();
        let outline = |width: f64| TextStyleChange::Outline {
            color: "#000000".to_owned(),
            width,
        };
        for (width, live) in [(0.02, true), (0.05, true), (0.08, false)] {
            host.style_text(&title, outline(width), live).unwrap();
        }
        let style = host.text(&title).unwrap().style;
        assert_eq!(
            (style.outline_color.as_str(), style.outline_width),
            ("#000000", 0.08)
        );
        // A tap after the drag is its own step.
        host.style_text(&title, TextStyleChange::Color("#FF0000".to_owned()), false)
            .unwrap();
        let shadow = TextStyleChange::Shadow {
            color: "#000000".to_owned(),
            distance: 10.0,
            blur: 0.3,
        };
        host.style_text(&title, shadow, false).unwrap();
        assert_eq!(host.text(&title).unwrap().style.shadow_color, "#000000");
        assert_eq!(host.draft().materials.texts[0].shadow_angle, -45.0);
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.text(&title).unwrap().style.outline_width, 0.08);
        host.undo().unwrap();
        assert!(host.text(&title).unwrap().style.outline_color.is_empty());
    }

    #[test]
    fn a_glow_goes_on_a_title_and_a_drag_of_it_is_one_step() {
        use crate::TextStyleChange;

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        host.set_font_folders(&[font_folder(&temp)]);
        let title = host.add_text("A", "", Micros(0)).unwrap();
        let glow = |color: &str, strength: f64| TextStyleChange::Glow {
            color: color.to_owned(),
            strength,
            range: 0.5,
        };
        host.style_text(&title, glow("#FFCC00", 0.6), false)
            .unwrap();
        for (strength, live) in [(0.7, true), (0.8, true), (0.9, false)] {
            host.style_text(&title, glow("#FFCC00", strength), live)
                .unwrap();
        }
        let style = host.text(&title).unwrap().style;
        assert_eq!(
            (
                style.glow_color.as_str(),
                style.glow_strength,
                style.glow_range
            ),
            ("#FFCC00", 0.9, 0.5)
        );
        assert_eq!(host.draft().materials.effects.len(), 1);
        host.undo().unwrap();
        assert_eq!(host.text(&title).unwrap().style.glow_strength, 0.6);
        host.style_text(&title, glow("", 0.6), false).unwrap();
        assert!(host.text(&title).unwrap().style.glow_color.is_empty());
        assert!(host.draft().materials.effects.is_empty());
    }

    #[test]
    fn a_title_aligns_takes_bold_italic_underline_and_spaces_its_letters_and_lines() {
        use crate::TextStyleChange;

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        host.set_font_folders(&[font_folder(&temp)]);
        let title = host.add_text("A\nB", "", Micros(0)).unwrap();
        let before = host.text(&title).unwrap().style;
        assert_eq!(before.alignment, 0);
        assert!(!before.bold && !before.italic && !before.underline);

        host.style_text(&title, TextStyleChange::Align(2), false)
            .unwrap();
        let pattern = TextStyleChange::Pattern {
            bold: true,
            italic: false,
            underline: true,
        };
        host.style_text(&title, pattern, false).unwrap();
        for (spacing, live) in [(0.1, true), (0.3, false)] {
            host.style_text(&title, TextStyleChange::LetterSpacing(spacing), live)
                .unwrap();
        }
        host.style_text(&title, TextStyleChange::LineSpacing(0.5), false)
            .unwrap();
        let style = host.text(&title).unwrap().style;
        assert_eq!(style.alignment, 2);
        assert!(style.bold && !style.italic && style.underline);
        assert_eq!((style.letter_spacing, style.line_spacing), (0.3, 0.5));
        // A gap that closes the lines is refused.
        assert!(
            host.style_text(&title, TextStyleChange::LineSpacing(-1.0), false)
                .is_err()
        );
        assert!(
            host.style_text(&title, TextStyleChange::Align(9), false)
                .is_err()
        );
        for _ in 0..4 {
            host.undo().unwrap();
        }
        assert_eq!(host.text(&title).unwrap().style, before);
    }

    #[test]
    fn typing_adds_a_title_as_one_step_and_it_moves_on_the_preview() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        host.set_font_folders(&[font_folder(&temp)]);
        let steps = host.revision();
        assert_eq!(host.type_text(None, " ", "", Micros(0)).unwrap(), None);
        assert_eq!(host.revision(), steps);

        let title = host.type_text(None, "A", "", Micros(0)).unwrap().unwrap();
        for words in ["AA", "AAA", "AAA"] {
            let typed = host.type_text(Some(&title), words, "", Micros(0)).unwrap();
            assert_eq!(typed.as_ref(), Some(&title));
        }
        host.type_text(Some(&title), "", "", Micros(0)).unwrap();
        assert_eq!(host.text(&title).unwrap().content, "AAA");

        let stage = host.stage(&title, Micros(0)).unwrap();
        assert!(stage.text);
        // The test canvas is 16 pixels: the title runs past it, not shrunk.
        assert!(
            stage.width > stage.canvas_width && stage.height > 0.0,
            "{stage:?}"
        );
        let middle = (stage.canvas_width / 2.0, stage.canvas_height / 2.0);
        assert_eq!(
            host.stage_pick(Micros(0), middle.0, middle.1),
            Some(title.clone())
        );
        let picture = host.draft().main_track().unwrap().segments[0].id.clone();
        assert!(!host.stage(&picture, Micros(0)).unwrap().text);

        host.stage_begin(&title, Micros(0)).unwrap();
        host.stage_move(100.0, 0.0, 2.0, 0.0).unwrap();
        host.stage_end();
        let moved = host.stage(&title, Micros(0)).unwrap();
        assert!((moved.width - stage.width * 2.0).abs() < 1e-6, "{moved:?}");
        assert_eq!(moved.turn, 0.0);
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.text(&title), None);
    }

    #[test]
    fn a_picked_subtitle_file_is_read_however_its_letters_are_stored() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let before = host.draft().clone();
        let srt = "1\n00:00:00,000 --> 00:00:01,000\nCafé déjà vu\n";
        let latin: Vec<u8> = srt.chars().map(|c| u8::try_from(c).unwrap()).collect();
        let wide: Vec<u8> = std::iter::once(0xfeff)
            .chain(srt.encode_utf16())
            .flat_map(u16::to_le_bytes)
            .collect();
        for (name, bytes) in [
            ("a.srt", srt.as_bytes()),
            ("b.srt", &latin),
            ("c.SRT", &wide),
        ] {
            let file = temp.path.join(name);
            fs::write(&file, bytes).unwrap();
            host.import_subtitle_file(&file).unwrap();
            let words: Vec<_> = host
                .draft()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .filter_map(|caption| host.text(&caption.id))
                .map(|text| text.content)
                .collect();
            assert_eq!(words, ["Café déjà vu"], "{name}");
            host.undo().unwrap();
            assert_eq!(host.draft(), &before);
        }

        let large = temp.path.join("large.srt");
        let file = fs::File::create(&large).unwrap();
        file.set_len(8 * 1024 * 1024 + 1).unwrap();
        for (file, why) in [
            (large, "8 MB"),
            (temp.path.join("gone.srt"), "did not read"),
            (temp.path.clone(), "did not read"),
        ] {
            let error = host.import_subtitle_file(&file).unwrap_err();
            let FfiError::Refused { reason } = error else {
                panic!("not refused");
            };
            assert!(reason.contains(why), "{reason}");
        }
        assert_eq!(host.draft(), &before);
    }

    #[test]
    fn a_subtitle_file_lands_as_captions_and_a_bad_one_is_refused() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let before = host.draft().clone();
        let error = host.import_subtitles("talk.txt", "").unwrap_err();
        assert!(matches!(error, FfiError::Refused { .. }), "{error:?}");
        let error = host.import_subtitles("talk.srt", "1\nhello\n").unwrap_err();
        let FfiError::Refused { reason } = error else {
            panic!("not refused");
        };
        assert!(reason.contains("line 2"), "{reason}");
        assert_eq!(host.draft(), &before);

        let srt =
            "1\n00:00:00,000 --> 00:00:01,000\nHello\n\n2\n00:00:01,000 --> 00:00:02,000\nagain\n";
        host.import_subtitles("talk.SRT", srt).unwrap();
        host.import_subtitles("song.lrc", "[00:00.50]la\n").unwrap();
        let lanes: Vec<_> = host
            .draft()
            .tracks
            .iter()
            .filter(|track| track.flag == cutlass_model::TrackFlag::TextSubtitle)
            .map(|track| track.segments.len())
            .collect();
        assert_eq!(lanes.len(), 2);
        assert!(lanes.contains(&2) && lanes.contains(&1));
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.draft(), &before);
    }

    #[test]
    fn an_effect_goes_on_an_effect_row_changes_the_picture_and_undoes() {
        use crate::NEW_EFFECT_LENGTH;

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let plain = host.frame(Micros(500_000)).unwrap();
        let flash_time = host.frame(Micros(80_000)).unwrap();
        let before = host.draft().clone();

        assert!(host.add_effect("recipe/none", Micros(0)).is_err());
        assert!(host.add_effect("shake", Micros(0)).is_err());
        assert_eq!(host.draft(), &before);

        let first = host.add_effect("recipe/white-flash", Micros(0)).unwrap();
        assert_ne!(host.frame(Micros(80_000)).unwrap(), flash_time);
        let after = host
            .add_effect("recipe/vignette", NEW_EFFECT_LENGTH)
            .unwrap();
        let over = host.add_effect("recipe/vhs", Micros(1_000_000)).unwrap();
        let row_of = |host: &PhoneHost, id: &crate::SegmentId| {
            host.lanes()
                .into_iter()
                .position(|lane| lane.clips.iter().any(|clip| &clip.id == id))
                .unwrap()
        };
        assert_eq!(row_of(&host, &first), row_of(&host, &after));
        assert_ne!(row_of(&host, &first), row_of(&host, &over));
        let names: Vec<String> = host
            .lanes()
            .into_iter()
            .flat_map(|lane| lane.clips)
            .filter(|clip| clip.id == first)
            .map(|clip| clip.name)
            .collect();
        assert_eq!(names, ["White Flash"]);

        host.undo().unwrap();
        host.undo().unwrap();
        host.undo().unwrap();
        assert_eq!(host.draft(), &before);
        assert_eq!(host.frame(Micros(500_000)).unwrap(), plain);
    }

    #[test]
    fn a_phone_styles_a_stretch_of_letters_and_moves_a_face_along_its_axes() {
        use crate::{PhonePattern, SegmentId};
        use cutlass_model::PatternChange;

        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let id = host
            .add_text("Hello world", "Inter[opsz,wght].ttf", Micros(0))
            .unwrap();
        // The first word is made bold, and only it.
        let plain = PhonePattern::default();
        assert_eq!(host.text_range_pattern(&id, 0, 11), Some(plain));
        let bold = PatternChange {
            bold: Some(true),
            ..PatternChange::default()
        };
        host.set_text_range_pattern(&id, (0, 5), bold).unwrap();
        assert_eq!(
            host.text_range_pattern(&id, 0, 5),
            Some(PhonePattern {
                bold: true,
                ..plain
            })
        );
        assert_eq!(host.text_range_pattern(&id, 6, 11), Some(plain));
        host.undo().unwrap();
        assert_eq!(host.text_range_pattern(&id, 0, 5), Some(plain));
        // A stretch that is none, and a clip that is no text.
        assert!(host.set_text_range_pattern(&id, (5, 5), bold).is_err());
        let missing = SegmentId::new("missing");
        assert!(host.text_range_pattern(&missing, 0, 1).is_none());
        assert!(host.set_text_range_pattern(&missing, (0, 1), bold).is_err());

        // Inter varies in optical size and in weight.
        let axes = host.text_font_axes(&id);
        let tags: Vec<&str> = axes.iter().map(|axis| axis.tag.as_str()).collect();
        assert_eq!(tags, ["opsz", "wght"]);
        let weight = &axes[1];
        assert_eq!(
            (weight.min, weight.default, weight.max, weight.value),
            (100.0, 400.0, 900.0, 400.0)
        );
        // A slider's moves are one undo step; the last one ends it.
        let before = host.frame(Micros(500_000)).unwrap();
        host.set_text_font_axis(&id, "wght", 600.0, true).unwrap();
        host.set_text_font_axis(&id, "wght", 800.0, true).unwrap();
        host.set_text_font_axis(&id, "wght", 900.0, false).unwrap();
        assert_eq!(host.text_font_axes(&id)[1].value, 900.0);
        assert!(host.frame(Micros(500_000)).unwrap() != before);
        host.undo().unwrap();
        assert_eq!(host.text_font_axes(&id)[1].value, 400.0);
        // An axis the face lacks, a tag that is no tag, a value that is
        // no number, and a face that does not vary.
        assert!(host.set_text_font_axis(&id, "slnt", -8.0, false).is_err());
        assert!(
            host.set_text_font_axis(&id, "weight", 700.0, false)
                .is_err()
        );
        assert!(
            host.set_text_font_axis(&id, "wght", f64::NAN, false)
                .is_err()
        );
        host.set_text_font(&id, "Anton-Regular.ttf").unwrap();
        assert!(host.text_font_axes(&id).is_empty());
        assert!(host.set_text_font_axis(&id, "wght", 700.0, false).is_err());
        assert!(host.text_font_axes(&missing).is_empty());
    }

    #[test]
    fn text_without_words_a_face_or_a_text_clip_changes_nothing() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (still, _) = two_stills(&mut host);
        let before = host.draft().clone();
        host.set_font_folders(&[font_folder(&temp)]);
        assert!(host.add_text("   ", "", Micros(0)).is_err());
        assert!(host.add_text("Hi", "../Sample.ttf", Micros(0)).is_err());
        assert_eq!(host.draft(), &before);
        assert_eq!(host.text(&still), None);

        let id = host.add_text("Hi", "", Micros(0)).unwrap();
        let added = host.draft().clone();
        assert!(host.set_text(&id, " ").is_err());
        assert!(host.set_text_font(&id, "a/b.ttf").is_err());
        assert_eq!(host.draft(), &added);
        host.set_text_font(&id, "Other.ttf").unwrap();
        assert_eq!(host.text(&id).unwrap().face, "Other.ttf");
    }

    #[test]
    fn a_selected_clip_gets_the_bar_of_its_row() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        use crate::{Bar, SegmentId, ToolId, tools};

        assert_eq!(host.clip_bar(&first), Some(Bar::MainClip));
        assert_eq!(host.clip_bar(&SegmentId::new("nope")), None);
        assert!(
            tools(Bar::MainClip)
                .iter()
                .any(|tool| tool.id == ToolId::Split)
        );
    }

    #[test]
    fn the_ruler_labels_seconds_and_zoom_stays_inside_the_cut() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        // 50 points a second.
        let size = 0.000_05;
        let ticks = host.ruler(size, Micros(0), Micros(2_000_000));
        assert_eq!(ticks[0].time, Micros(0));
        assert_eq!(ticks[0].label.as_deref(), Some("00:00"));
        assert!(ticks.iter().any(|tick| !tick.major));
        // At 50 points a second a label sits on each second.
        let labels: Vec<_> = ticks.iter().filter_map(|tick| tick.label.clone()).collect();
        assert_eq!(labels, ["00:00", "00:01", "00:02"]);
        // So do 40 and 75, the ends of the usual zoom.
        for points in [40.0, 75.0] {
            let ticks = host.ruler(points / 1e6, Micros(0), Micros(1_000_000));
            let labels: Vec<_> = ticks.iter().filter_map(|tick| tick.label.clone()).collect();
            assert_eq!(labels, ["00:00", "00:01"], "{points}");
        }
        assert!(host.ruler(-1.0, Micros(0), Micros(1)).is_empty());

        let wider = host.zoom(size, 2.0, 400.0);
        assert_eq!(wider, size * 2.0);
        // Far out stops at a quarter of the row for the whole cut.
        let out = host.zoom(size, 1e-9, 400.0);
        assert!(out > 0.0 && out < size);
        assert_eq!(host.zoom(size, f64::NAN, 400.0), size);
        assert_eq!(host.zoom(size, -2.0, 400.0), size);
    }

    /// A mono 16-bit wave file: `seconds` of a loud tone.
    pub(crate) fn tone(path: &Path, seconds: u32) {
        let frames = 48_000 * seconds;
        let mut bytes = Vec::new();
        let data = frames * 2;
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&48_000_u32.to_le_bytes());
        bytes.extend_from_slice(&96_000_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        for frame in 0..frames {
            let sample = if frame / 50 % 2 == 0 {
                24_000_i16
            } else {
                -24_000
            };
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn stickers_shapes_and_strokes_go_on_a_sticker_row_at_the_playhead() {
        let _catalog = read_test_sticker_sets();
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let stickers = crate::phone_stickers();
        assert!(stickers.iter().any(|sticker| sticker.animated));
        let still = stickers.iter().find(|sticker| !sticker.animated).unwrap();
        let poster = crate::sticker_poster(&still.id, 64).unwrap();
        assert_eq!(poster.rgba.len(), 64 * 64 * 4);
        assert!(crate::sticker_poster("nope", 64).is_none());

        let row_of = |host: &PhoneHost, id: &cutlass_session::SegmentId| {
            crate::clip::locate(host.draft(), id)
                .unwrap()
                .1
                .kind
                .clone()
        };
        let placed = host.add_sticker(&still.id, Micros(500_000)).unwrap();
        assert_eq!(row_of(&host, &placed), crate::TrackType::Sticker);
        let (segment, _) = crate::clip::locate(host.draft(), &placed).unwrap();
        assert_eq!(segment.target.start, Micros(500_000));
        assert!(
            host.root()
                .join("Resources")
                .join(format!("sticker-{}.png", still.id))
                .is_file()
        );
        let again = host.add_sticker(&still.id, Micros(500_000)).unwrap();
        assert_ne!(
            crate::clip::locate(host.draft(), &again).unwrap().1.id,
            crate::clip::locate(host.draft(), &placed).unwrap().1.id
        );
        assert!(host.add_sticker("nope", Micros(0)).is_err());

        let shapes = crate::phone_shapes();
        assert_eq!(shapes.len(), 7);
        let shape = host.add_shape(&shapes[1].id, Micros(0)).unwrap();
        assert_eq!(row_of(&host, &shape), crate::TrackType::Sticker);
        assert!(host.add_shape("shape:Hexagon", Micros(0)).is_err());

        let trace: Vec<[f64; 2]> = (0..40)
            .map(|i| [100.0 + f64::from(i) * 10.0, 200.0 + f64::from(i % 10) * 8.0])
            .collect();
        let stroke = host
            .draw_stroke(&trace, Micros(0), "#ff3b30", 12.0)
            .unwrap();
        assert_eq!(row_of(&host, &stroke), crate::TrackType::Sticker);
        // A sticker shows its own name and a shape its kind, not a file
        // or an id.
        let name_of = |host: &PhoneHost, id: &cutlass_session::SegmentId| {
            host.lanes()
                .into_iter()
                .flat_map(|lane| lane.clips)
                .find(|clip| &clip.id == id)
                .unwrap()
                .name
        };
        assert_eq!(name_of(&host, &placed), still.name);
        assert_eq!(name_of(&host, &shape), shapes[1].name);
        let revision = host.revision();
        assert!(
            host.draw_stroke(&[[5.0, 5.0]], Micros(0), "#ff3b30", 12.0)
                .is_err()
        );
        assert_eq!(host.revision(), revision);
        host.undo().unwrap();
        assert!(crate::clip::locate(host.draft(), &stroke).is_none());
    }

    #[test]
    fn a_shape_takes_a_fill_outline_corners_and_shadow_and_a_pen_line_its_color() {
        use crate::{Bar, ShapeStyleChange};
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let shapes = crate::phone_shapes();
        let square = host.add_shape(&shapes[0].id, Micros(0)).unwrap();
        assert_eq!(host.clip_bar(&square), Some(Bar::ShapeClip));
        let style = host.shape_style(&square).unwrap();
        assert!(!style.line);
        assert_eq!(style.fill, crate::SHAPE_STYLE_RANGES.fill_start);
        assert!(style.stroke_width.abs() < f64::EPSILON);
        assert!(style.corners_max > 0.0);

        let fill = |opacity: f64| ShapeStyleChange::Fill {
            color: "#ff0000".to_owned(),
            opacity,
        };
        let before = host.revision();
        host.style_shape(&square, fill(0.8), true).unwrap();
        host.style_shape(&square, fill(0.5), false).unwrap();
        let style = host.shape_style(&square).unwrap();
        assert_eq!(style.fill, "#ff0000");
        assert!((style.fill_opacity - 0.5).abs() < 1e-9);
        // The slider's drag is one undo step.
        host.undo().unwrap();
        assert_eq!(
            host.shape_style(&square).unwrap().fill,
            crate::SHAPE_STYLE_RANGES.fill_start
        );
        assert!(host.revision() > before);
        host.redo().unwrap();

        host.style_shape(
            &square,
            ShapeStyleChange::Stroke {
                color: "#00ff00".to_owned(),
                width: 6.0,
                opacity: 1.0,
                style: 1,
            },
            false,
        )
        .unwrap();
        host.style_shape(&square, ShapeStyleChange::Corners(40.0), false)
            .unwrap();
        let (distance, angle, opacity) = crate::SHAPE_STYLE_RANGES.shadow_start;
        host.style_shape(
            &square,
            ShapeStyleChange::Shadow {
                color: "#000000".to_owned(),
                distance,
                angle,
                opacity,
            },
            false,
        )
        .unwrap();
        let style = host.shape_style(&square).unwrap();
        assert_eq!(style.stroke, "#00ff00");
        assert!((style.stroke_width - 6.0).abs() < 1e-9);
        assert_eq!(style.stroke_style, 1);
        assert!((style.corners - 40.0).abs() < 1e-9);
        assert!((style.shadow_opacity - opacity).abs() < 1e-9);
        assert!(
            host.style_shape(&square, ShapeStyleChange::Corners(f64::NAN), false)
                .is_err()
        );

        let trace: Vec<[f64; 2]> = (0..30)
            .map(|i| [100.0 + f64::from(i) * 12.0, 300.0 + f64::from(i % 6) * 9.0])
            .collect();
        let pen = host
            .draw_stroke(&trace, Micros(0), "#ff3b30", 12.0)
            .unwrap();
        let style = host.shape_style(&pen).unwrap();
        assert!(style.line);
        assert_eq!(style.stroke, "#ff3b30");
        assert!((style.stroke_width - 12.0).abs() < 1e-9);

        let still = host
            .lanes()
            .into_iter()
            .find(|lane| lane.main)
            .unwrap()
            .clips[0]
            .id
            .clone();
        assert!(host.shape_style(&still).is_none());
        assert!(host.style_shape(&still, fill(1.0), false).is_err());
    }

    #[test]
    fn the_sound_of_a_video_comes_in_alone_and_a_sound_or_photo_is_refused() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let sound = temp.path.join("tone.wav");
        tone(&sound, 1);
        assert!(host.import_sound_of(&sound).is_err());
        assert!(host.import_sound_of(&fixture("pattern.png")).is_err());
        let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files");
        // A movie with only a picture, and one with sound (AAC).
        let silent = local.join("16929689_1920_1080_30fps.mp4");
        let heard = local.join("7688387224072670472.mp4");
        if !silent.is_file() || !heard.is_file() {
            return;
        }
        assert!(matches!(
            host.import_sound_of(&silent),
            Err(FfiError::Refused { reason }) if reason == "the video has no sound"
        ));
        let material = host.import_sound_of(&heard).unwrap();
        let clip = host.append(&material).unwrap();
        assert_eq!(
            crate::clip::locate(host.draft(), &clip).unwrap().1.kind,
            crate::TrackType::Audio
        );
    }

    #[test]
    fn replace_swaps_a_clips_file_in_one_step_and_refuses_the_wrong_kind() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let material = |host: &PhoneHost| {
            crate::clip::locate(host.draft(), &first)
                .unwrap()
                .0
                .material_id
                .clone()
        };
        let stored = |host: &PhoneHost| {
            fs::read_dir(host.root().join("Resources")).map_or(0, |entries| entries.count())
        };
        let before = material(&host);
        let span = crate::clip::locate(host.draft(), &first)
            .unwrap()
            .0
            .target
            .clone();
        host.replace_file(&first, &fixture("pattern.png")).unwrap();
        assert_ne!(material(&host), before);
        assert_eq!(
            crate::clip::locate(host.draft(), &first).unwrap().0.target,
            span
        );
        host.undo().unwrap();
        assert_eq!(material(&host), before);

        let sound = temp.path.join("tone.wav");
        tone(&sound, 1);
        let files = stored(&host);
        let revision = host.revision();
        assert!(host.replace_file(&first, &sound).is_err());
        assert_eq!(host.revision(), revision);
        assert_eq!(stored(&host), files);
    }

    #[test]
    fn a_sound_clip_draws_its_waveform_and_a_still_has_none() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (still_clip, _) = two_stills(&mut host);
        let file = temp.path.join("tone.wav");
        tone(&file, 1);
        let material = host.import(&file).unwrap();
        let sound = host.append(&material).unwrap();
        let size = 100.0 / 1e6;
        let ready = |waves: &[crate::PhoneWave]| {
            waves
                .iter()
                .find(|wave| wave.id == sound)
                .is_some_and(|wave| wave.ready)
        };
        let mut waves = host.waves(Micros(0), Micros(3_000_000), size);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready(&waves) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            waves = host.waves(Micros(0), Micros(3_000_000), size);
        }
        let wave = waves.iter().find(|wave| wave.id == sound).expect("a wave");
        assert!(wave.ready && !wave.under_picture && !wave.muted);
        assert_eq!(wave.first, 0);
        // A second of sound at 100 points a second.
        assert_eq!(wave.levels.len(), 100);
        assert!(wave.levels.iter().all(|level| (0.6..=1.0).contains(level)));
        assert!(waves.iter().all(|wave| wave.id != still_clip));
        // Half volume draws half as tall.
        host.set_volume(&sound, 0.5).unwrap();
        let half = host.waves(Micros(0), Micros(3_000_000), size);
        let half = half.iter().find(|wave| wave.id == sound).unwrap();
        assert!((half.levels[10] - wave.levels[10] / 2.0).abs() < 0.01);
        // Nothing past the cut, and a bad size draws nothing.
        assert!(
            host.waves(Micros(9_000_000), Micros(10_000_000), size)
                .is_empty()
        );
        assert!(host.waves(Micros(0), Micros(1), f64::NAN).is_empty());
    }

    /// The phone asks again only while a clip says it is not ready, so a
    /// sound has to say so before any of it is read, and a cut of more
    /// files than were once kept at a time has to come to rest.
    #[test]
    fn many_sounds_say_they_are_on_their_way_and_all_come() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let file = temp.path.join("tone.wav");
        tone(&file, 1);
        let count = 80;
        for _ in 0..count {
            let material = host.import(&file).unwrap();
            host.append(&material).unwrap();
        }
        let end = Micros(count * 1_000_000);
        let size = 4.0 / 1e6;
        let mut waves = host.waves(Micros(0), end, size);
        assert_eq!(waves.len(), 80);
        assert!(
            waves
                .iter()
                .all(|wave| !wave.ready && wave.levels.is_empty())
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while waves.iter().any(|wave| !wave.ready) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            waves = host.waves(Micros(0), end, size);
        }
        assert!(
            waves
                .iter()
                .all(|wave| wave.ready && wave.levels.len() == 4)
        );
        assert_eq!(waves.len(), 80);
    }

    /// Two seconds of IMA ADPCM sound in an AIFF-C file: it has a length,
    /// and nothing here decodes it.
    fn undecodable_sound(path: &Path) {
        let blocks = 250_u32;
        let mut comm = Vec::new();
        comm.extend_from_slice(&1_u16.to_be_bytes());
        // Sample frames, 64 to a block.
        comm.extend_from_slice(&(blocks * 64).to_be_bytes());
        comm.extend_from_slice(&16_u16.to_be_bytes());
        // 8000 Hz as an 80-bit float.
        comm.extend_from_slice(&[0x40, 0x0B, 0xFA, 0, 0, 0, 0, 0, 0, 0]);
        comm.extend_from_slice(b"ima4\0\0");
        let mut body = b"AIFCFVER".to_vec();
        body.extend_from_slice(&4_u32.to_be_bytes());
        body.extend_from_slice(&0xA280_5140_u32.to_be_bytes());
        body.extend_from_slice(b"COMM");
        body.extend_from_slice(&(comm.len() as u32).to_be_bytes());
        body.extend_from_slice(&comm);
        body.extend_from_slice(b"SSND");
        body.extend_from_slice(&(8 + blocks * 34).to_be_bytes());
        body.extend_from_slice(&[0; 8]);
        body.extend(std::iter::repeat_n(0_u8, blocks as usize * 34));
        let mut bytes = b"FORM".to_vec();
        bytes.extend_from_slice(&(body.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&body);
        fs::write(path, bytes).unwrap();
    }

    /// A sound or picture that came in and then does not read is not on its
    /// way: its clip has to say it is settled, or the phone reads the strip
    /// four times a second for as long as it is in view.
    #[test]
    fn media_that_does_not_read_is_settled_with_no_waveform_or_tile() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        // A sound with a length that no decoder here takes.
        let file = temp.path.join("adpcm.aifc");
        undecodable_sound(&file);
        let material = host.import(&file).unwrap();
        let unknown = host.append(&material).unwrap();
        // A sound and a picture spoiled after they came in.
        let file = temp.path.join("tone.wav");
        tone(&file, 1);
        let material = host.import(&file).unwrap();
        let spoiled = host.append(&material).unwrap();
        let (picture, _) = two_stills(&mut host);
        let mut spoiled_files = 0;
        for entry in fs::read_dir(host.root().join("Resources")).unwrap() {
            let path = entry.unwrap().path();
            if path
                .extension()
                .is_some_and(|kind| kind == "wav" || kind == "png")
            {
                fs::write(&path, b"not media any more").unwrap();
                spoiled_files += 1;
            }
        }
        assert!(spoiled_files >= 2, "{spoiled_files} files were spoiled");
        // A good sound beside them still draws.
        let file = temp.path.join("good.wav");
        tone(&file, 1);
        let material = host.import(&file).unwrap();
        let good = host.append(&material).unwrap();

        let end = Micros(10_000_000);
        let size = 100.0 / 1e6;
        let mut waves = host.waves(Micros(0), end, size);
        let mut film = host.film(Micros(0), end, size, 52.0);
        assert!(film.iter().any(|film| film.id == picture));
        let resting = |waves: &[crate::PhoneWave], film: &[crate::PhoneFilm]| {
            waves.iter().all(|wave| wave.ready)
                && film
                    .iter()
                    .flat_map(|film| &film.tiles)
                    .all(|tile| tile.ready)
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !resting(&waves, &film) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            waves = host.waves(Micros(0), end, size);
            film = host.film(Micros(0), end, size, 52.0);
        }
        let unsettled: Vec<_> = waves.iter().filter(|wave| !wave.ready).collect();
        assert!(unsettled.is_empty(), "still asked for: {unsettled:?}");
        assert!(
            film.iter()
                .flat_map(|film| &film.tiles)
                .all(|tile| tile.ready),
            "a tile is still asked for"
        );
        for id in [&unknown, &spoiled] {
            let wave = waves.iter().find(|wave| &wave.id == id).expect("a wave");
            assert!(wave.levels.is_empty());
        }
        let wave = waves.iter().find(|wave| wave.id == good).expect("a wave");
        assert_eq!(wave.levels.len(), 100);
        // The spoiled picture's tiles have no picture to hand over.
        let keys: Vec<String> = film
            .iter()
            .filter(|film| film.id == picture)
            .flat_map(|film| &film.tiles)
            .map(|tile| tile.key.clone())
            .collect();
        assert!(!keys.is_empty() && host.thumbs(&keys).is_empty());
    }

    /// A 16-bit 5.1 wave file (WAVEFORMATEXTENSIBLE, mask 0x3F): `seconds`
    /// of a loud tone on the center channel and silence on the other five.
    fn surround_tone(path: &Path, seconds: u32) {
        let frames = 48_000 * seconds;
        let data = frames * 12;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(60 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&40_u32.to_le_bytes());
        bytes.extend_from_slice(&0xFFFE_u16.to_le_bytes());
        bytes.extend_from_slice(&6_u16.to_le_bytes());
        bytes.extend_from_slice(&48_000_u32.to_le_bytes());
        bytes.extend_from_slice(&(48_000_u32 * 12).to_le_bytes());
        bytes.extend_from_slice(&12_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(&22_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(&0x3F_u32.to_le_bytes());
        // KSDATAFORMAT_SUBTYPE_PCM.
        bytes.extend_from_slice(&[
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38,
            0x9B, 0x71,
        ]);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        for frame in 0..frames {
            let center = if frame / 50 % 2 == 0 {
                24_000_i16
            } else {
                -24_000
            };
            // FL, FR, FC, LFE, BL, BR.
            for sample in [0, 0, center, 0, 0, 0] {
                bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
        fs::write(path, bytes).unwrap();
    }

    /// A 5.1 file used to open as nothing past stereo. It now imports, its
    /// waveform draws from every channel, and the mix folds its center onto
    /// both sides of the exported stereo sound.
    #[test]
    fn a_surround_wave_imports_draws_and_exports_folded_to_stereo() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let file = temp.path.join("surround.wav");
        surround_tone(&file, 1);
        let material = host.import(&file).unwrap();
        let sound = host.append(&material).unwrap();
        let size = 100.0 / 1e6;
        let ready = |waves: &[crate::PhoneWave]| {
            waves
                .iter()
                .find(|wave| wave.id == sound)
                .is_some_and(|wave| wave.ready)
        };
        let mut waves = host.waves(Micros(0), Micros(3_000_000), size);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !ready(&waves) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            waves = host.waves(Micros(0), Micros(3_000_000), size);
        }
        let wave = waves.iter().find(|wave| wave.id == sound).expect("a wave");
        assert!(wave.ready);
        assert_eq!(wave.levels.len(), 100);
        assert!(wave.levels.iter().all(|level| (0.6..=1.0).contains(level)));

        let out = temp.path.join("cut.mp4");
        host.export(&out, 720, &mut |_, _| true).unwrap();
        let mut media = crate::readers().open(&out).unwrap();
        let heard = media.audio_from(Micros(250_000), 4_800).unwrap();
        assert_eq!(heard.layout.len(), 2);
        let samples = heard.as_f32().unwrap();
        let peak = |side: usize| {
            samples
                .iter()
                .skip(side)
                .step_by(2)
                .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
        };
        // The center at -3 dB: 0.73 x 0.707, give or take the AAC encode.
        for side in [0, 1] {
            assert!(
                (0.4..0.7).contains(&peak(side)),
                "side {side}: {}",
                peak(side)
            );
        }
    }

    #[test]
    fn the_cut_exports_as_an_mp4_with_picture_and_sound() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (_, _) = two_stills(&mut host);
        let file = temp.path.join("tone.wav");
        tone(&file, 3);
        let material = host.import(&file).unwrap();
        host.append(&material).unwrap();
        let out = temp.path.join("cut.mp4");
        let mut seen = Vec::new();
        let made = host
            .export(&out, 720, &mut |done, total| {
                seen.push((done, total));
                true
            })
            .unwrap();
        assert_eq!(made.path, out);
        // Three seconds of pictures at the draft's 30 a second.
        assert_eq!(made.frames, 90);
        assert_eq!(seen.last(), Some(&(90, 90)));
        assert_eq!(made.width.min(made.height), 720);
        assert!(!temp.path.join(".cut.mp4.part").exists());
        // The phone's own readers open what it wrote.
        let cutlass_probe::Probed::Video {
            width,
            height,
            duration,
            ..
        } = cutlass_probe::probe(&out).unwrap()
        else {
            panic!("a movie");
        };
        assert_eq!(
            (width, height),
            (
                i32::try_from(made.width).unwrap(),
                i32::try_from(made.height).unwrap()
            )
        );
        assert!((2_900_000..=3_100_000).contains(&duration), "{duration}");
        // The tone sounds to the movie's end: an encoder that kept its last
        // frames cut 30 ms off it.
        let mut media = crate::readers().open(&out).unwrap();
        let heard = media.audio_from(Micros(2_990_000), 480).unwrap();
        let last = heard.as_f32().unwrap();
        assert_eq!(last.len(), 960, "the sound ends before the picture");
        for part in last.chunks(last.len() / 4) {
            let peak = part.iter().fold(0.0_f32, |peak, at| peak.max(at.abs()));
            assert!(peak > 0.2, "{peak} in the last 10 ms");
        }
        let imported = host.import(&out).unwrap();
        assert!(
            host.draft()
                .materials
                .videos
                .iter()
                .any(|video| video.id.as_str() == imported)
        );
    }

    /// The preview's open photos stayed under an export that opens them all
    /// again: 384 MB more at the peak for twenty photos of 12 MP.
    #[test]
    fn an_export_starts_with_the_previews_clips_closed() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let before = host.frame(Micros(500_000)).unwrap();
        assert!(host.preview.open_clips() > 0, "the preview opened a photo");
        let out = temp.path.join("cut.mp4");
        host.export(&out, 720, &mut |_, _| true).unwrap();
        assert_eq!(host.preview.open_clips(), 0, "held under the export");
        // The preview opens what it needs again and draws the same picture.
        host.frame(Micros(1_800_000)).unwrap();
        assert!(host.preview.open_clips() > 0);
        assert_eq!(host.frame(Micros(500_000)).unwrap(), before);
    }

    #[test]
    fn a_stopped_or_refused_export_leaves_no_file() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let out = temp.path.join("cut.mp4");
        assert!(
            host.export(&out, 720, &mut |_, _| true).is_err(),
            "nothing to export"
        );
        two_stills(&mut host);
        assert!(
            host.export(&out, 999, &mut |_, _| true).is_err(),
            "not a size"
        );
        let stopped = host.export(&out, 720, &mut |done, _| done < 5).unwrap_err();
        assert_eq!(stopped.to_string(), "export was stopped");
        assert!(!out.exists());
        assert!(!temp.path.join(".cut.mp4.part").exists());
    }

    #[test]
    fn a_still_filmstrip_fills_from_the_worker() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let size = 0.000_05;
        let mut films = host.film(Micros(0), Micros(3_000_000), size, 40.0);
        assert_eq!(films.len(), 2);
        assert_eq!(films[0].id, first);
        assert!(!films[0].tiles.is_empty());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !films[0].tiles[0].ready && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
            films = host.film(Micros(0), Micros(3_000_000), size, 40.0);
        }
        let picture = host.thumb(&films[0].tiles[0].key).expect("stored");
        assert!(picture.width > 0 && picture.height > 0);
        assert_eq!(
            picture.rgba.len(),
            (picture.width * picture.height * 4) as usize
        );
        assert!(host.thumb("not a tile").is_none());
        // Nothing meets a window past the cut, and a bad size draws nothing.
        assert!(
            host.film(Micros(9_000_000), Micros(10_000_000), size, 40.0)
                .is_empty()
        );
        assert!(host.film(Micros(0), Micros(1), 0.0, 40.0).is_empty());
    }

    #[test]
    fn play_that_reaches_the_end_lets_the_strip_read_again() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        for (name, picture) in [("one.wav", "pattern.png"), ("two.wav", "pattern.jpg")] {
            let sound = temp.path.join(name);
            tone(&sound, 1);
            for id in [
                host.import_probed(&fixture(picture), still(1_000_000)),
                host.import(&sound),
            ] {
                host.append(&id.unwrap()).unwrap();
            }
        }
        // The tiles and the waveforms of the clips that meet `from` to `to`.
        let missing = |host: &mut PhoneHost, from: i64, to: i64| {
            let (from, to, size) = (Micros(from), Micros(to), 0.000_05);
            let tiles = host.film(from, to, size, 40.0);
            let waves = host.waves(from, to, size);
            assert!(!tiles.is_empty() && !waves.is_empty());
            tiles
                .iter()
                .flat_map(|film| &film.tiles)
                .filter(|tile| !tile.ready)
                .count()
                + waves.iter().filter(|wave| !wave.ready).count()
        };
        let settled = |host: &mut PhoneHost, from: i64, to: i64, wait: u64| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(wait);
            while missing(host, from, to) > 0 {
                if std::time::Instant::now() > deadline {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            true
        };
        assert!(settled(&mut host, 0, 900_000, 10_000));

        // Playing, what comes into sight waits.
        host.play().unwrap();
        host.tick(40_000);
        assert!(!settled(&mut host, 0, 2_000_000, 300));
        // The end, with no pause.
        while host.is_playing() {
            host.tick(500_000);
        }
        assert!(settled(&mut host, 0, 2_000_000, 10_000));
    }

    #[test]
    fn a_project_out_of_sight_gives_its_clips_and_pictures_back() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let before = host.frame(Micros(500_000)).unwrap();
        assert!(host.preview.open_clips() > 0);
        let stored = |host: &mut PhoneHost| {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            loop {
                let films = host.film(Micros(0), Micros(3_000_000), 0.000_05, 40.0);
                let tile = films[0].tiles[0].clone();
                if tile.ready || std::time::Instant::now() > deadline {
                    let picture = host.thumb(&tile.key).expect("stored");
                    return (tile.key, picture);
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        };
        let (key, tile) = stored(&mut host);

        // Playing, the clips are in use.
        host.play().unwrap();
        host.release_memory();
        assert!(host.preview.open_clips() > 0);
        host.pause();

        host.release_memory();
        assert_eq!(host.preview.open_clips(), 0);
        assert!(host.thumb(&key).is_none());
        // Back in sight, the same picture, and the tile from the kept
        // thumbnails, as when the project is opened again.
        assert_eq!(host.frame(Micros(500_000)).unwrap(), before);
        let (again, picture) = stored(&mut host);
        assert_eq!(again, key);
        assert_eq!((picture.width, picture.height), (tile.width, tile.height));
    }

    fn span(host: &PhoneHost, id: &cutlass_session::SegmentId) -> (i64, i64) {
        host.draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == id)
            .map(|segment| (segment.target.start.0, segment.target.end().0))
            .unwrap()
    }

    #[test]
    fn a_trim_snap_shows_the_line_and_lands_where_the_trim_does() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let (start, end) = span(&host, &first);
        let playhead = Micros(end - 1_000_000);
        let snap = Micros(100_000);
        let looks = host.drag_snap(&first, Some(false), snap).unwrap();
        let revision = host.revision();
        // Near the playhead the edge sits on it, and the line shows there.
        let near = looks.at(Micros(playhead.0 + 60_000), playhead);
        assert_eq!(
            near,
            crate::timeline::SnapLook {
                time: playhead,
                line: Some(playhead)
            }
        );
        // Out of reach of everything it follows the finger with no line.
        let free = Micros(start + (end - start) / 3);
        assert_eq!(
            looks.at(free, playhead),
            crate::timeline::SnapLook {
                time: free,
                line: None
            }
        );
        assert_eq!(host.revision(), revision, "a look records nothing");
        let drag = crate::timeline::Drag {
            row: 0,
            time: Micros(playhead.0 + 60_000),
            snap,
            playhead,
        };
        assert_eq!(host.trim(&first, false, drag).unwrap(), near.time);
    }

    #[test]
    fn a_move_snap_pulls_the_nearer_edge_to_the_playhead() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let (start, end) = span(&host, &first);
        let length = end - start;
        let looks = host.drag_snap(&first, None, Micros(100_000)).unwrap();
        let playhead = Micros(50_000_000);
        // The start lines up with the playhead.
        let look = looks.at(Micros(playhead.0 - 40_000), playhead);
        assert_eq!(
            look,
            crate::timeline::SnapLook {
                time: playhead,
                line: Some(playhead)
            }
        );
        // The end lines up with it: the start sits a length before.
        let look = looks.at(Micros(playhead.0 - length + 30_000), playhead);
        assert_eq!(
            look,
            crate::timeline::SnapLook {
                time: Micros(playhead.0 - length),
                line: Some(playhead)
            }
        );
        // A drag before zero starts at zero, which is a target too.
        assert_eq!(looks.at(Micros(-5_000_000), playhead).time, Micros(0));
        assert!(
            host.drag_snap(
                &cutlass_session::SegmentId::new("none".to_owned()),
                None,
                Micros(0)
            )
            .is_err()
        );
    }

    #[test]
    fn a_trim_film_shows_the_dragged_length_and_records_nothing() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let size = 0.000_05;
        let films = host.film(Micros(0), Micros(30_000_000), size, 40.0);
        let width =
            |tiles: &[crate::strip::PhoneTile]| tiles.last().map_or(0.0, |t| t.left + t.width);
        let shown = width(&films[0].tiles);
        let end = host
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id == first)
            .map(|segment| segment.target.start.0 + segment.target.duration.0)
            .unwrap();
        let before = host.draft().clone();
        let revision = host.revision();
        let drag = crate::timeline::Drag {
            row: 0,
            time: Micros(end - 1_000_000),
            snap: Micros(0),
            playhead: Micros(0),
        };
        let (edge, shorter) = host
            .trim_film(
                &first,
                false,
                drag,
                Micros(0),
                Micros(30_000_000),
                size,
                40.0,
            )
            .unwrap();
        let shorter = shorter.expect("a still shows tiles");
        assert_eq!(edge, Micros(end - 1_000_000));
        assert_eq!(shorter.id, first);
        assert!(
            (width(&shorter.tiles) - (shown - 1_000_000.0 * size)).abs() < 1.0,
            "tiles stop at the dragged end: {} then {}",
            shown,
            width(&shorter.tiles)
        );
        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), revision);
        // The names the full read handed out still name pictures.
        assert!(host.strip.keys.contains_key(&films[1].tiles[0].key));
        // Past the still's length the edge stops where the media does.
        let drag = crate::timeline::Drag {
            time: Micros(end + 5_000_000),
            ..drag
        };
        let (edge, _) = host
            .trim_film(
                &first,
                false,
                drag,
                Micros(0),
                Micros(30_000_000),
                size,
                40.0,
            )
            .unwrap();
        assert_eq!(edge, Micros(end));
    }

    #[test]
    fn every_ready_movie_tile_hands_back_its_own_picture() {
        let movie = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is not in ../local-files");
            return;
        }
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host.import(&movie).unwrap();
        host.append(&id).unwrap();
        let size = 0.000_1;
        // A few tiles first, so later tiles have a nearby picture to wait on.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut films = host.film(Micros(0), Micros(1_000_000), size, 40.0);
        while !films[0].tiles.iter().all(|tile| tile.ready) && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(20));
            films = host.film(Micros(0), Micros(1_000_000), size, 40.0);
        }
        films = host.film(Micros(0), Micros(10_000_000), size, 40.0);
        while !films[0].tiles.iter().all(|tile| tile.ready) && std::time::Instant::now() < deadline
        {
            for tile in films[0].tiles.iter().filter(|tile| tile.ready) {
                assert!(host.thumb(&tile.key).is_some(), "ready but empty");
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
            films = host.film(Micros(0), Micros(10_000_000), size, 40.0);
        }
        assert!(films[0].tiles.iter().all(|tile| tile.ready));
        for tile in &films[0].tiles {
            assert!(host.thumb(&tile.key).is_some());
        }
    }

    #[test]
    fn a_dragged_clip_moves_and_a_drop_off_the_rows_is_refused() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, second) = two_stills(&mut host);
        let before = host.draft().clone();
        let revision = host.revision();
        let error = host
            .move_clip(&second, drag(7, 0), crate::Spot::On)
            .unwrap_err();
        assert!(matches!(error, FfiError::Refused { .. }), "{error:?}");
        let error = host
            .move_clip(
                &cutlass_session::SegmentId::new("nope"),
                drag(0, 0),
                crate::Spot::On,
            )
            .unwrap_err();
        assert!(matches!(error, FfiError::Refused { .. }), "{error:?}");
        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), revision);

        let start = host
            .move_clip(&first, drag(0, 4_000_000), crate::Spot::On)
            .unwrap();
        let main = &host.draft().tracks[0];
        let moved = main
            .segments
            .iter()
            .find(|segment| segment.id == first)
            .unwrap();
        assert_eq!(moved.target.start, start);
        assert!(host.revision() > revision);
    }

    /// Rows top first: text, the later overlay, the first overlay, main.
    fn text_over_two_overlays(
        host: &mut PhoneHost,
    ) -> (
        cutlass_session::SegmentId,
        cutlass_session::SegmentId,
        cutlass_session::SegmentId,
    ) {
        let source = fixture("pattern.png");
        let main = host.import_probed(&source, still(4_000_000)).unwrap();
        host.append(&main).unwrap();
        let picture = host.import_probed(&source, still(1_000_000)).unwrap();
        let low = host.add_overlay(&picture, Micros(0)).unwrap();
        let high = host.add_overlay(&picture, Micros(0)).unwrap();
        let text = host.add_text("Hi", "", Micros(0)).unwrap();
        (text, high, low)
    }

    fn rows(host: &PhoneHost) -> Vec<Vec<cutlass_session::SegmentId>> {
        host.lanes()
            .into_iter()
            .map(|lane| lane.clips.into_iter().map(|clip| clip.id).collect())
            .collect()
    }

    #[test]
    fn a_text_dropped_between_two_overlays_opens_its_row_there_in_one_step() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (text, high, low) = text_over_two_overlays(&mut host);
        let before = rows(&host);
        assert_eq!(before.len(), 4);
        assert_eq!(before[0], vec![text.clone()]);
        assert_eq!(before[1], vec![high.clone()]);
        assert_eq!(before[2], vec![low.clone()]);
        let revision = host.revision();

        let between = drag(2, 1_000_000);
        let landing = host
            .move_landing(&text, between, crate::Spot::Between)
            .unwrap();
        assert_eq!(
            landing,
            Some(crate::Landing {
                row: 2,
                opens: true
            })
        );
        assert_eq!(host.revision(), revision, "a landing writes nothing");

        let start = host
            .move_clip(&text, between, crate::Spot::Between)
            .unwrap();
        assert_eq!(start, Micros(1_000_000));
        let after = rows(&host);
        assert_eq!(after.len(), 4, "the text's old row goes: {after:?}");
        assert_eq!(after[0], vec![high]);
        assert_eq!(after[1], vec![text]);
        assert_eq!(after[2], vec![low]);

        host.undo().unwrap();
        assert_eq!(rows(&host), before);
    }

    #[test]
    fn a_text_dropped_on_a_taken_row_of_its_kind_opens_a_row_of_its_own() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (text, _, _) = text_over_two_overlays(&mut host);
        let other = host.add_text("Yo", "", Micros(3_000_000)).unwrap();
        // Both texts share the top row; the first one is dropped on that row
        // over the second, which leaves no room there or above.
        let before = rows(&host);
        assert_eq!(before[0], vec![text.clone(), other.clone()]);

        let over = drag(0, 3_000_000);
        let landing = host.move_landing(&text, over, crate::Spot::On).unwrap();
        assert_eq!(
            landing,
            Some(crate::Landing {
                row: 0,
                opens: true
            })
        );
        host.move_clip(&text, over, crate::Spot::On).unwrap();
        let after = rows(&host);
        assert_eq!(after.len(), before.len() + 1);
        assert_eq!(after[0], vec![text]);
        assert_eq!(after[1], vec![other]);
    }

    #[test]
    fn a_text_dropped_on_an_overlay_row_stays_with_the_texts_and_a_miss_says_so() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (text, _, _) = text_over_two_overlays(&mut host);
        let landing = host
            .move_landing(&text, drag(2, 0), crate::Spot::On)
            .unwrap();
        assert_eq!(
            landing,
            Some(crate::Landing {
                row: 0,
                opens: false
            })
        );
        assert_eq!(
            host.move_landing(&text, drag(9, 0), crate::Spot::On)
                .unwrap(),
            None
        );
        // A text may not sit under main, so one held in the gap under main
        // lands on the nearest row instead.
        let landing = host
            .move_landing(&text, drag(4, 0), crate::Spot::Between)
            .unwrap();
        assert!(
            matches!(landing, Some(crate::Landing { opens: false, .. })),
            "{landing:?}"
        );
    }

    #[test]
    fn a_held_clip_lands_where_the_editor_says_it_would() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        text_over_two_overlays(&mut host);
        host.add_text("Yo", "", Micros(3_000_000)).unwrap();
        let clips: Vec<_> = rows(&host).into_iter().flatten().collect();
        assert_eq!(clips.len(), 5);
        let (mut opened, mut on_row, mut missed) = (0, 0, 0);
        for clip in &clips {
            let held = host.drag_snap(clip, None, Micros(100_000)).unwrap();
            // The last rows are under them all, and just off them.
            for row in 0..7 {
                for time in [-1_000_000, 0, 950_000, 1_000_000, 3_000_000, 9_000_000] {
                    for (snap, playhead) in [(100_000, 1_040_000), (0, 0), (-1, 0)] {
                        for spot in [crate::Spot::On, crate::Spot::Between] {
                            let drag = crate::timeline::Drag {
                                row,
                                time: Micros(time),
                                snap: Micros(snap),
                                playhead: Micros(playhead),
                            };
                            let landing = held.landing(drag, spot).unwrap();
                            assert_eq!(
                                landing,
                                host.move_landing(clip, drag, spot).unwrap(),
                                "{clip:?} {drag:?} {spot:?}"
                            );
                            match landing {
                                None => missed += 1,
                                Some(landing) if landing.opens => opened += 1,
                                Some(_) => on_row += 1,
                            }
                        }
                    }
                }
            }
        }
        assert!(opened > 0 && on_row > 0 && missed > 0);
    }

    #[test]
    fn a_picked_file_is_probed_here_and_a_file_that_is_not_media_is_refused() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host.import(&fixture("pattern.jpg")).unwrap();
        let material = &host.draft().materials.videos[0];
        assert_eq!(material.id.as_str(), id);
        assert_eq!(material.kind, "photo");
        assert_eq!((material.width, material.height), (16, 16));
        assert_eq!(
            material.duration,
            cutlass_model::MaterialVideo::MAPPING_DURATION
        );

        let before = host.draft().clone();
        let text = temp.path.join("notes.mp4");
        fs::write(&text, b"not media").unwrap();
        let error = host.import(&text).unwrap_err();
        assert!(
            error.to_string().contains("not a media container"),
            "{error}"
        );
        let empty = temp.path.join("empty.jpg");
        fs::write(&empty, b"").unwrap();
        assert!(host.import(&empty).is_err());
        assert!(host.import(&temp.path).is_err());
        assert_eq!(host.draft(), &before);
        assert!(!host.root().join("Resources/notes.mp4").exists());
    }

    #[test]
    fn a_sound_appends_to_a_new_audio_lane() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(
                &fixture("pattern.png"),
                crate::Probed::Audio { duration: 500_000 },
            )
            .unwrap();
        host.append(&id).unwrap();
        let draft = host.draft();
        assert_eq!(draft.tracks.len(), 2);
        let sound = draft
            .tracks
            .iter()
            .find(|track| track.kind == cutlass_model::TrackType::Audio)
            .unwrap();
        assert_eq!(sound.segments[0].target.start.0, 0);
    }

    /// A libvorbis file in Ogg imports through the probe as half a second
    /// of sound, as ffprobe reads it.
    #[test]
    fn an_ogg_vorbis_file_imports_as_a_sound() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let file = crate::crate_dir().join("../containers/ogg/tests/fixtures/stereo_44100_q4.ogg");
        let material = host.import(&file).unwrap();
        let audio = host
            .draft()
            .materials
            .audios
            .iter()
            .find(|audio| audio.id.as_str() == material)
            .expect("the sound is in the library");
        assert_eq!(audio.duration, Micros(500_000));
        assert!(
            audio.path.ends_with("stereo_44100_q4.ogg"),
            "{}",
            audio.path
        );
    }

    #[test]
    fn a_refused_import_leaves_the_draft_and_writes_no_copy() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let before = host.draft().clone();
        let error = host
            .import_probed(&fixture("pattern.png"), still(0))
            .unwrap_err();
        assert_eq!(error.to_string(), "the media has no duration");
        let flat = crate::Probed::Video {
            meta: cutlass_model::MetaType::Video,
            width: 0,
            height: 9,
            duration: 1,
            has_audio: false,
        };
        let error = host
            .import_probed(&fixture("pattern.png"), flat)
            .unwrap_err();
        assert_eq!(error.to_string(), "the picture has no size");
        let missing = temp.path.join("missing.mov");
        let error = host.import_probed(&missing, still(1_000)).unwrap_err();
        assert!(matches!(error, FfiError::Refused { .. }));
        let resources = host.root().join("Resources");
        assert!(!resources.exists() || fs::read_dir(&resources).unwrap().next().is_none());
        let error = host.append("nothing").unwrap_err();
        assert_eq!(error.to_string(), "the media is not in the library");
        assert_eq!(host.draft(), &before);
        assert_eq!(host.revision(), 0);
    }

    /// Play opened each clip on the frame that first drew it, so the
    /// picture froze where every transition began.
    #[test]
    fn play_opens_the_next_clip_a_second_before_it_is_drawn() {
        use std::sync::atomic::{AtomicU32, Ordering};

        static OPENS: AtomicU32 = AtomicU32::new(0);
        fn open(
            path: &Path,
        ) -> Result<Box<dyn cutlass_container::Demux>, cutlass_container::OpenError> {
            OPENS.fetch_add(1, Ordering::SeqCst);
            let source = |error: std::io::Error| cutlass_container::OpenError::Source {
                message: error.to_string(),
            };
            let file = fs::File::open(path).map_err(source)?;
            let len = file.metadata().map_err(source)?.len();
            Ok(Box::new(cutlass_still::StillDemux::open(
                cutlass_container::Input::random(file, len, cutlass_still::still_limits()),
            )?))
        }
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let mut readers = cutlass_eval::ReaderFactory::new();
        readers.register_container(cutlass_still::probe, open);
        *readers.decoders_mut() = crate::codecs::decoders();
        host.preview = crate::preview::Preview::with_readers(readers);
        let id = host
            .import_probed(&fixture("pattern.png"), still(3_000_000))
            .unwrap();
        host.append(&id).unwrap();
        host.append(&id).unwrap();

        // The next clip starts at 3 s. Only the first is open while play is
        // more than a second away.
        host.frame(Micros(1_000_000)).unwrap();
        host.play().unwrap();
        host.frame(Micros(1_100_000)).unwrap();
        let first = OPENS.load(Ordering::SeqCst);
        assert!(first > 0);
        host.frame(Micros(1_900_000)).unwrap();
        assert_eq!(OPENS.load(Ordering::SeqCst), first);
        host.frame(Micros(2_100_000)).unwrap();
        assert!(OPENS.load(Ordering::SeqCst) > first, "opened ahead of 3 s");
    }

    #[test]
    fn looking_through_a_project_closes_the_clips_left_behind() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        for _ in 0..12 {
            host.append(&id).unwrap();
        }
        let middle = |clip: i64| Micros(clip * 1_000_000 + 500_000);
        let there: Vec<_> = (0..12)
            .map(|clip| {
                let picture = host.frame(middle(clip)).unwrap();
                let open = host.preview.open_clips();
                assert!((1..=4).contains(&open), "{open} open at clip {clip}");
                picture
            })
            .collect();
        // Back again, the clips closed on the way show the same pictures.
        for clip in (0..12).rev() {
            assert_eq!(host.frame(middle(clip)).unwrap(), there[clip as usize]);
            assert!(host.preview.open_clips() <= 4);
        }
    }

    #[test]
    fn the_view_shows_the_picture_the_frame_reads_back_without_reading_it_back() {
        use crate::screen::kept::Kept;
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.apply(
            0,
            &[Request::SetCanvasSize {
                width: 16,
                height: 16,
                ratio: "1:1".to_owned(),
            }],
        )
        .unwrap();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        host.append(&id).unwrap();
        // Nothing attached: nothing to show on.
        assert!(matches!(
            host.present(Micros(500_000)),
            Err(FfiError::Frame { .. })
        ));
        let (screen, shown) = Kept::new(16, 16);
        host.attach_screen(Some(Box::new(screen)));
        assert_eq!(host.present(Micros(500_000)).unwrap(), (16, 16));
        assert_eq!(host.preview.reads(), 0);
        assert_eq!(shown.lock().unwrap().len(), 1);
        // The view shows what the read-back path reads, pixel for pixel.
        let read = host.frame(Micros(500_000)).unwrap();
        assert_eq!(host.preview.reads(), 1);
        assert_eq!(shown.lock().unwrap()[0], read.rgba);

        // The same ask on the same view is not drawn again; an edit is.
        assert_eq!(host.present(Micros(500_000)).unwrap(), (16, 16));
        assert_eq!(shown.lock().unwrap().len(), 1);
        host.apply(
            host.revision(),
            &[Request::SetCanvasSize {
                width: 32,
                height: 16,
                ratio: "2:1".to_owned(),
            }],
        )
        .unwrap();
        assert_eq!(host.present(Micros(500_000)).unwrap(), (16, 8));
        assert_eq!(shown.lock().unwrap().len(), 2);
        // Fitted to the view, centred, the rest clear.
        let wide = shown.lock().unwrap()[1].clone();
        let row = |y: usize| &wide[y * 16 * 4..(y + 1) * 16 * 4];
        assert!(row(0).iter().all(|byte| *byte == 0), "the bar above");
        assert!(row(15).iter().all(|byte| *byte == 0), "the bar below");
        assert!(row(8).iter().any(|byte| *byte != 0), "the picture");

        // A larger view draws the canvas whole, never grown past it.
        host.resize_screen(64, 64);
        assert_eq!(host.present(Micros(500_000)).unwrap(), (32, 16));
        assert_eq!(shown.lock().unwrap().len(), 3);
        assert!(matches!(
            host.present(Micros(-1)),
            Err(FfiError::Frame { .. })
        ));

        // A view of no size shows nothing, and detached, nothing is drawn.
        host.resize_screen(0, 0);
        assert!(host.present(Micros(500_000)).is_err());
        host.attach_screen(None);
        assert!(host.present(Micros(500_000)).is_err());
        assert_eq!(shown.lock().unwrap().len(), 3);
        assert_eq!(host.preview.reads(), 1);
    }

    /// Play steps sixty times a second, and each step was drawn and shown,
    /// though a 30 fps movie changes on every other one and a photo never.
    #[test]
    fn steps_that_come_to_the_same_picture_are_drawn_once_and_the_rest_as_before() {
        use crate::screen::kept::Kept;
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut maker = roots.create();
        let (_, mirrored) = two_stills(&mut maker);
        maker.toggle_mirror(&mirrored).unwrap();
        let movie = temp.path.join("made.mp4");
        maker.export(&movie, 720, &mut |_, _| true).unwrap();

        let mut host = roots.create();
        let id = host.import(&movie).unwrap();
        let clip = host.append(&id).unwrap();
        let (screen, shown) = Kept::new(64, 64);
        let missed = std::sync::Arc::clone(&screen.missed);
        host.attach_screen(Some(Box::new(screen)));
        let count = || shown.lock().unwrap().len();
        let step = |index: i64| Micros(index * 1_000_000 / 60);

        // A second across the cut to the mirrored half, two steps a frame.
        let mut seen = Vec::new();
        for index in 90..150 {
            host.present(step(index)).unwrap();
            assert!(!host.frame_pending());
            seen.push(shown.lock().unwrap().last().cloned().unwrap());
        }
        let drawn = count();
        assert!((2..=31).contains(&drawn), "{drawn} of 60 steps were drawn");
        assert_ne!(seen.first(), seen.last(), "the mirrored half came");
        // The view showed at every step what drawing that step shows.
        for (index, seen) in (90..150).zip(&seen) {
            host.preview.forget_the_view();
            host.present(step(index)).unwrap();
            assert_eq!(shown.lock().unwrap().last(), Some(seen), "step {index}");
        }
        assert_eq!(count(), drawn + 60);

        // A picture the view lost is drawn on it again, once.
        host.present(step(150)).unwrap();
        let before = count();
        missed.store(true, Ordering::SeqCst);
        host.present(step(150)).unwrap();
        host.present(step(150)).unwrap();
        assert_eq!(count(), before + 1);

        // What moves between the project's frames still moves on each step.
        let presets = animation_presets();
        let zoom = presets
            .iter()
            .find(|preset| preset.enter && preset.name == "Zoom In")
            .unwrap();
        let zoom = zoom.resource_id.clone();
        host.set_animation(&clip, true, Some(zoom), Micros(1_000_000))
            .unwrap();
        let before = count();
        for index in 10..20 {
            host.present(step(index)).unwrap();
        }
        assert_eq!(count(), before + 10);
    }

    #[test]
    fn a_photo_that_plays_is_drawn_once_and_a_detached_view_is_drawn_on_again() {
        use crate::screen::kept::Kept;
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        two_stills(&mut host);
        let (screen, shown) = Kept::new(16, 16);
        host.attach_screen(Some(Box::new(screen)));
        host.present(Micros(0)).unwrap();
        host.play().unwrap();
        for index in 1..60 {
            host.present(Micros(index * 16_667)).unwrap();
        }
        assert!(host.is_playing());
        assert_eq!(shown.lock().unwrap().len(), 1);
        // Another view has nothing on it yet, and neither has one laid out
        // anew.
        let (screen, other) = Kept::new(16, 16);
        host.attach_screen(Some(Box::new(screen)));
        host.present(Micros(1_100_000)).unwrap();
        assert_eq!(other.lock().unwrap().len(), 1);
        host.resize_screen(32, 32);
        host.present(Micros(1_100_000)).unwrap();
        assert_eq!(other.lock().unwrap().len(), 2);
    }

    #[test]
    fn the_frame_shows_the_imported_picture_no_larger_than_its_box_and_a_negative_time_is_refused()
    {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.apply(
            0,
            &[Request::SetCanvasSize {
                width: 16,
                height: 16,
                ratio: "1:1".to_owned(),
            }],
        )
        .unwrap();
        let empty = host.frame(Micros(0)).unwrap();
        assert_eq!((empty.width, empty.height), (16, 16));
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let shown = host.frame(Micros(500_000)).unwrap();
        assert_eq!((shown.width, shown.height), (16, 16));
        assert_eq!(shown.rgba.len(), 16 * 16 * 4);
        assert_ne!(shown.rgba, empty.rgba);
        // The cut's end shows its last picture; past it, the canvas alone.
        let end = host.draft().duration;
        assert_eq!(host.frame(end).unwrap().rgba, shown.rgba);
        assert_eq!(host.frame(Micros(end.0 + 1)).unwrap().rgba, empty.rgba);
        assert!(matches!(
            host.frame(Micros(-1)),
            Err(FfiError::Frame { .. })
        ));

        // A smaller box draws the picture shrunk, keeping its shape; a box
        // larger than the canvas draws it whole.
        host.apply(
            host.revision(),
            &[Request::SetCanvasSize {
                width: 32,
                height: 16,
                ratio: "2:1".to_owned(),
            }],
        )
        .unwrap();
        host.show_preview_at(8, 8);
        let small = host.frame(Micros(500_000)).unwrap();
        assert_eq!((small.width, small.height), (8, 4));
        assert_eq!(small.rgba.len(), 8 * 4 * 4);
        host.show_preview_at(100, 100);
        let whole = host.frame(Micros(500_000)).unwrap();
        assert_eq!((whole.width, whole.height), (32, 16));
    }

    #[test]
    fn a_truncated_picture_draws_the_canvas_without_a_panic() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.apply(
            0,
            &[Request::SetCanvasSize {
                width: 16,
                height: 16,
                ratio: "1:1".to_owned(),
            }],
        )
        .unwrap();
        let empty = host.frame(Micros(0)).unwrap();
        let id = host
            .import_probed(&fixture("truncated.jpg"), still(1_000_000))
            .unwrap();
        host.append(&id).unwrap();
        let shown = host.frame(Micros(0)).unwrap();
        assert_eq!(shown, empty);
    }

    #[test]
    fn rows_list_the_clips_and_split_keeps_a_frame_each_side() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let left = host.append(&id).unwrap();
        let lanes = host.lanes();
        assert_eq!(lanes.len(), 1);
        assert!(lanes[0].main);
        assert_eq!(lanes[0].clips[0].name, "pattern.png");
        assert_eq!(lanes[0].clips[0].duration.0, 1_000_000);

        let before = host.draft().clone();
        let edge = host.split(&left, Micros(10)).unwrap_err();
        assert_eq!(edge.to_string(), "split is not available there");
        let missing = host
            .split(&cutlass_session::SegmentId::new("nope"), Micros(500_000))
            .unwrap_err();
        assert_eq!(missing.to_string(), "the clip is not on the timeline");
        assert_eq!(host.draft(), &before);

        let right = host.split(&left, Micros(400_000)).unwrap();
        let clips = &host.lanes()[0].clips;
        assert_eq!(clips.len(), 2);
        assert_eq!(clips[0].duration.0, 400_000);
        assert_eq!(clips[1].id, right);
        assert_eq!(clips[1].start.0, 400_000);

        host.remove(&right).unwrap();
        assert_eq!(host.lanes()[0].clips.len(), 1);
        assert!(host.remove(&right).is_err());
        assert_eq!(host.lanes()[0].clips.len(), 1);
    }

    #[test]
    fn an_edit_redraws_the_picture_at_the_same_time() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.apply(
            0,
            &[Request::SetCanvasSize {
                width: 16,
                height: 16,
                ratio: "1:1".to_owned(),
            }],
        )
        .unwrap();
        let png = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let jpeg = host
            .import_probed(&fixture("pattern.jpg"), still(1_000_000))
            .unwrap();
        let first = host.append(&png).unwrap();
        host.append(&jpeg).unwrap();
        let at = Micros(500_000);
        let before = host.frame(at).unwrap();
        let second = host.frame(Micros(1_500_000)).unwrap();
        assert_ne!(before, second);

        host.remove(&first).unwrap();
        assert_eq!(host.frame(at).unwrap(), second);
        host.undo().unwrap();
        assert_eq!(host.frame(at).unwrap(), before);
    }

    #[test]
    fn a_split_and_a_ripple_delete_redraw_a_movie_at_the_cut() {
        let movie = crate::crate_dir().join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is not in ../local-files");
            return;
        }
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host.import(&movie).unwrap();
        let material = &host.draft().materials.videos[0];
        assert_eq!((material.width, material.height), (1920, 1080));
        assert!((10_000_000..10_500_000).contains(&material.duration.0));
        let left = host.append(&id).unwrap();
        let at = Micros(3_000_000);
        let whole = host.frame(at).unwrap();
        host.split(&left, at).unwrap();
        let cut = host.frame(at).unwrap();
        assert_eq!(cut, whole);
        let later = host.frame(Micros(6_000_000)).unwrap();
        assert_ne!(cut, later);

        host.remove(&left).unwrap();
        assert_eq!(host.frame(at).unwrap(), later);
        host.undo().unwrap();
        assert_eq!(host.frame(at).unwrap(), cut);
        host.redo().unwrap();
        assert_eq!(host.frame(at).unwrap(), later);
    }

    #[test]
    fn a_clip_keeps_one_filter_that_swaps_takes_a_strength_and_comes_off() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let filters = crate::phone_filters();
        assert!(filters.len() > 1);
        assert!(host.clip_filter(&first).is_none());

        let layer = host
            .set_clip_filter(&first, &filters[0].id)
            .unwrap()
            .expect("placed");
        let kept = host.clip_filter(&first).unwrap();
        assert_eq!(kept.segment_id, layer);
        let name = |host: &PhoneHost, id: &cutlass_session::SegmentId| {
            host.lanes()
                .into_iter()
                .flat_map(|lane| lane.clips)
                .find(|clip| &clip.id == id)
                .unwrap()
                .name
        };
        assert_eq!(name(&host, &layer), filters[0].name);
        assert_eq!(kept.filter_id, filters[0].id);
        assert_eq!(kept.strength, 1.0);
        let span = |host: &PhoneHost, id: &cutlass_session::SegmentId| {
            let (segment, _) = crate::clip::locate(host.draft(), id).unwrap();
            (segment.target.start, segment.target.duration)
        };
        assert_eq!(span(&host, &layer), span(&host, &first));

        let swapped = host
            .set_clip_filter(&first, &filters[1].id)
            .unwrap()
            .expect("placed");
        let layers = |host: &PhoneHost| {
            host.draft()
                .tracks
                .iter()
                .filter(|track| track.kind == cutlass_model::TrackType::Filter)
                .map(|track| track.segments.len())
                .sum::<usize>()
        };
        assert_eq!(layers(&host), 1);
        assert_eq!(host.clip_filter(&first).unwrap().filter_id, filters[1].id);

        host.set_strength(&swapped, 0.4).unwrap();
        assert_eq!(host.clip_filter(&first).unwrap().strength, 0.4);
        assert!(host.set_strength(&swapped, 1.5).is_err());

        assert_eq!(host.set_clip_filter(&first, "").unwrap(), None);
        assert!(host.clip_filter(&first).is_none());
        assert_eq!(layers(&host), 0);
        host.undo().unwrap();
        assert_eq!(host.clip_filter(&first).unwrap().strength, 0.4);

        assert!(host.set_clip_filter(&first, "look/nope").is_err());
        let at = host.add_filter(&filters[0].id, Micros(0)).unwrap();
        assert_eq!(host.clip_filter(&at).unwrap().filter_id, filters[0].id);
    }

    #[test]
    fn adjust_sliders_sit_on_a_picture_or_an_adjustment_layer() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let sliders = host.adjust_sliders(&first).unwrap();
        assert_eq!(sliders.len(), 17);
        assert!(sliders.iter().all(|slider| slider.value == 0.0));

        host.set_adjust(&first, "contrast", -0.25).unwrap();
        let value = |host: &PhoneHost, id: &cutlass_session::SegmentId, key: &str| {
            host.adjust_sliders(id)
                .unwrap()
                .into_iter()
                .find(|slider| slider.key == key)
                .unwrap()
                .value
        };
        assert!((value(&host, &first, "contrast") + 0.25).abs() < 1e-6);
        let revision = host.revision();
        assert!(host.set_adjust(&first, "contrast", -2.0).is_err());
        assert!(host.set_adjust(&first, "grain", -0.5).is_err());
        assert!(host.set_adjust(&first, "nope", 0.5).is_err());
        assert_eq!(host.revision(), revision);

        let layer = host.add_adjustment(Micros(0)).unwrap();
        let named = host
            .lanes()
            .into_iter()
            .flat_map(|lane| lane.clips)
            .find(|clip| clip.id == layer)
            .unwrap()
            .name;
        assert_eq!(named, "Adjustment");
        host.set_adjust(&layer, "temperature", 0.5).unwrap();
        assert!((value(&host, &layer, "temperature") - 0.5).abs() < 1e-6);
        host.undo().unwrap();
        assert_eq!(value(&host, &layer, "temperature"), 0.0);
    }

    #[test]
    fn an_effect_on_a_clip_runs_over_it_alone_for_its_span() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, second) = two_stills(&mut host);
        let effect = &crate::phone_effects()[0];
        let placed = host.add_clip_effect(&first, &effect.id).unwrap();
        let on = cutlass_editor::effects_on(host.draft(), &first);
        assert_eq!(on.len(), 1);
        assert_eq!(on[0].segment_id, placed);
        assert!(cutlass_editor::effects_on(host.draft(), &second).is_empty());
        assert!(host.add_clip_effect(&first, "recipe/nope").is_err());
    }

    #[test]
    fn play_drops_a_late_picture_and_pause_draws_the_one_asked_for() {
        // A real H.264 movie: two seconds of the pattern, then one mirrored.
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut maker = roots.create();
        let (_, second) = two_stills(&mut maker);
        maker.toggle_mirror(&second).unwrap();
        let movie = temp.path.join("made.mp4");
        maker.export(&movie, 720, &mut |_, _| true).unwrap();

        let mut early = 0;
        for _ in 0..3 {
            let mut host = roots.create();
            let id = host.import(&movie).unwrap();
            host.append(&id).unwrap();
            let start = host.frame(Micros(0)).unwrap();
            assert!(!host.frame_pending());
            let at = Micros(2_500_000);

            host.play().unwrap();
            assert!(host.is_playing());
            let playing = host.frame(at).unwrap();
            let pending = host.frame_pending();
            host.pause();

            let asked = host.frame(at).unwrap();
            assert!(!host.frame_pending());
            assert_ne!(asked, start, "the mirrored half draws");
            if pending {
                // Play showed the picture the clip had, not a late one.
                early += 1;
                assert_eq!(playing, start);
            } else {
                assert_eq!(playing, asked);
            }
            // The paused picture is the one asked for, and stays it.
            assert_eq!(host.frame(at).unwrap(), asked);
        }
        // A jump across a long run of pictures does not decode in the
        // moment between asking and looking.
        assert!(early > 0, "play waited for every picture");
    }

    #[test]
    fn a_reversed_movie_draws_from_its_first_frame() {
        let movie = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            eprintln!("skipped: the movie is not in ../local-files");
            return;
        }
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host.import(&movie).unwrap();
        let clip = host.append(&id).unwrap();
        // The last pictures display after the last one decodes; a reversed
        // clip starts on them.
        let lit = |picture: &crate::Picture| picture.rgba.chunks(4).filter(|p| p[0] > 16).count();
        let last = host.frame(Micros(10_200_000)).unwrap();
        assert!(lit(&last) > 0);
        host.toggle_reverse(&clip).unwrap();
        assert!(lit(&host.frame(Micros(0)).unwrap()) > 0);
    }

    fn movie(duration: i64) -> crate::Probed {
        crate::Probed::Video {
            meta: cutlass_model::MetaType::Video,
            width: 16,
            height: 16,
            duration,
            has_audio: false,
        }
    }

    #[test]
    fn mirror_turn_crop_and_opacity_change_a_picture_one_step_each() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let state = host.clip_state(&first, Micros(0)).unwrap();
        assert!(state.picture && state.can_crop && state.on_main);
        assert!(!state.mirrored && state.crop.is_empty() && state.opacity == 1.0);

        host.toggle_mirror(&first).unwrap();
        host.turn(&first).unwrap();
        host.set_crop(&first, "9:16").unwrap();
        host.set_opacity(&first, 0.25).unwrap();
        let state = host.clip_state(&first, Micros(0)).unwrap();
        assert!(state.mirrored);
        assert_eq!(state.rotation, 270.0);
        assert_eq!(state.crop, "9:16");
        assert_eq!(state.opacity, 0.25);

        // Four steps, four undos.
        for _ in 0..4 {
            host.undo().unwrap();
        }
        let state = host.clip_state(&first, Micros(0)).unwrap();
        assert!(!state.mirrored && state.rotation == 0.0 && state.crop.is_empty());
        assert_eq!(state.opacity, 1.0);

        let revision = host.revision();
        assert!(host.set_opacity(&first, 1.5).is_err());
        assert!(host.set_crop(&first, "wide").is_err());
        assert_eq!(host.revision(), revision);
    }

    #[test]
    fn a_mirrored_or_turned_picture_still_draws() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        host.apply(
            0,
            &[Request::SetCanvasSize {
                width: 16,
                height: 16,
                ratio: "1:1".to_owned(),
            }],
        )
        .unwrap();
        let empty = host.frame(Micros(0)).unwrap();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        let clip = host.append(&id).unwrap();
        let plain = host.frame(Micros(500_000)).unwrap();
        host.toggle_mirror(&clip).unwrap();
        let mirrored = host.frame(Micros(500_000)).unwrap();
        assert_ne!(mirrored, empty);
        assert_ne!(mirrored, plain);
        host.undo().unwrap();
        host.turn(&clip).unwrap();
        let turned = host.frame(Micros(500_000)).unwrap();
        assert_ne!(turned, empty);

        let movie = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../local-files/16929689_1920_1080_30fps.mp4");
        if !movie.is_file() {
            return;
        }
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let id = host.import(&movie).unwrap();
        let clip = host.append(&id).unwrap();
        let lit = |picture: &crate::Picture| picture.rgba.chunks(4).filter(|p| p[0] > 16).count();
        let plain = host.frame(Micros(0)).unwrap();
        host.toggle_mirror(&clip).unwrap();
        let mirrored = host.frame(Micros(0)).unwrap();
        eprintln!("plain lit {} mirrored lit {}", lit(&plain), lit(&mirrored));
        assert!(lit(&mirrored) > lit(&plain) / 2);
    }

    #[test]
    fn a_fade_and_a_reverse_land_on_the_clip_and_too_long_a_fade_is_refused() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        host.set_fade(&first, Micros(500_000), Micros(250_000))
            .unwrap();
        let state = host.clip_state(&first, Micros(0)).unwrap();
        assert_eq!((state.fade_in.0, state.fade_out.0), (500_000, 250_000));
        // The same fades again are not a step.
        let revision = host.revision();
        host.set_fade(&first, Micros(500_000), Micros(250_000))
            .unwrap();
        assert_eq!(host.revision(), revision);
        assert!(
            host.set_fade(&first, Micros(1_500_000), Micros(1_000_000))
                .is_err()
        );
        assert!(host.set_fade(&first, Micros(-1), Micros(0)).is_err());

        host.toggle_reverse(&first).unwrap();
        assert!(host.clip_state(&first, Micros(0)).unwrap().reversed);
        host.toggle_reverse(&first).unwrap();
        assert!(!host.clip_state(&first, Micros(0)).unwrap().reversed);
    }

    #[test]
    fn a_duplicate_on_main_goes_right_after_and_the_rest_move_along() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, second) = two_stills(&mut host);
        let copy = host.duplicate(&first).unwrap();
        let main = &host.draft().tracks[0];
        let order: Vec<_> = main.segments.iter().map(|segment| &segment.id).collect();
        assert_eq!(order, [&first, &copy, &second]);
        assert_eq!(main.segments[1].target.start.0, 2_000_000);
        assert_eq!(main.segments[2].target.start.0, 4_000_000);
        assert_eq!(main.segments[1].material_id, main.segments[0].material_id);
        host.undo().unwrap();
        assert_eq!(host.draft().tracks[0].segments.len(), 2);
    }

    /// The source time each half second of `clip` plays.
    fn played(host: &PhoneHost, clip: &cutlass_model::SegmentId) -> Vec<(i64, i64)> {
        let draft = host.draft();
        let segment = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == clip)
            .unwrap();
        let map = cutlass_engine::placement_of(draft, segment).unwrap();
        (0..segment.target.duration.0)
            .step_by(500_000)
            .map(|offset| {
                let time = Micros(segment.target.start.0 + offset);
                (time.0, cutlass_engine::map_timeline(&map, time).unwrap().0)
            })
            .collect()
    }

    #[test]
    fn a_copy_of_a_reversed_clip_keeps_its_frames_through_a_trim_and_a_split() {
        let drag = |time: i64| crate::Drag {
            row: 0,
            time: Micros(time),
            snap: Micros(0),
            playhead: Micros(0),
        };
        for reverse in [false, true] {
            let temp = Temp::new();
            let roots = Roots::new(&temp);
            let mut host = roots.create();
            let id = host
                .import_probed(&fixture("pattern.png"), movie(10_000_000))
                .unwrap();
            let clip = host.append(&id).unwrap();
            if reverse {
                host.toggle_reverse(&clip).unwrap();
            }
            host.trim(&clip, true, drag(2_000_000)).unwrap();
            host.trim(&clip, false, drag(4_000_000)).unwrap();
            let original = played(&host, &clip);
            let first = if reverse { 7_999_999 } else { 2_000_000 };
            assert_eq!(original[0].1, first, "reverse {reverse}");

            // The copy plays what the clip does, four seconds later.
            let copy = host.duplicate(&clip).unwrap();
            let copied = played(&host, &copy);
            let moved: Vec<_> = original
                .iter()
                .map(|(time, source)| (time + 4_000_000, *source))
                .collect();
            assert_eq!(copied, moved, "reverse {reverse}");

            // A cut changes no frame on either side of it.
            let right = host.split(&copy, Micros(5_000_000)).unwrap();
            let mut pieces = played(&host, &copy);
            pieces.extend(played(&host, &right));
            assert_eq!(pieces, copied, "reverse {reverse}");
            host.undo().unwrap();

            // An edge dragged in takes its own frames off and no others.
            host.trim(&copy, false, drag(7_000_000)).unwrap();
            assert_eq!(played(&host, &copy), copied[..6], "reverse {reverse}");
            host.undo().unwrap();
            host.trim(&copy, true, drag(5_000_000)).unwrap();
            // The magnet closes the gap the trim left.
            let sources: Vec<_> = played(&host, &copy).iter().map(|at| at.1).collect();
            let kept: Vec<_> = copied[2..].iter().map(|at| at.1).collect();
            assert_eq!(sources, kept, "reverse {reverse}");
            assert_eq!(played(&host, &clip), original, "reverse {reverse}");
        }
    }

    #[test]
    fn an_overlay_goes_above_main_and_moves_to_main_as_one_step_each() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let (first, _) = two_stills(&mut host);
        let source = fixture("pattern.png");
        let picture = host.import_probed(&source, still(1_000_000)).unwrap();
        let over = host.add_overlay(&picture, Micros(500_000)).unwrap();
        let lanes = host.lanes();
        assert_eq!(lanes.len(), 2);
        assert!(!lanes[0].main && lanes[1].main);
        assert_eq!(lanes[0].clips[0].id, over);
        assert_eq!(lanes[0].clips[0].start.0, 500_000);
        assert!(host.clip_state(&over, Micros(0)).unwrap().can_splice);
        assert!(!host.clip_state(&first, Micros(0)).unwrap().can_splice);

        // A second overlay at the same time needs a row of its own.
        let again = host.add_overlay(&picture, Micros(500_000)).unwrap();
        assert_eq!(host.lanes().len(), 3);

        host.to_main(&over).unwrap();
        let main = host.lanes().into_iter().find(|lane| lane.main).unwrap();
        assert!(main.clips.iter().any(|clip| clip.id == over));
        assert!(host.to_main(&first).is_err());

        let sound = host
            .import_probed(&source, crate::Probed::Audio { duration: 500_000 })
            .unwrap();
        assert!(host.add_overlay(&sound, Micros(0)).is_err());
        host.remove(&again).unwrap();
    }

    #[test]
    fn linkage_and_a_muted_row_are_kept_with_the_project() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        assert!(!host.linkage_enabled());
        host.set_linkage_enabled(true).unwrap();
        assert!(host.linkage_enabled());
        let main = host.lanes()[0].track_id.clone();
        host.set_row_muted(&main, true).unwrap();
        assert!(host.lanes()[0].muted);
        host.save().unwrap();
        let opened = roots.open();
        assert!(opened.linkage_enabled());
        assert!(opened.lanes()[0].muted);
    }

    #[test]
    fn a_beat_goes_on_a_sound_at_the_playhead_and_a_second_tap_takes_it_off() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let wave = temp.path.join("tone.wav");
        tone(&wave, 2);
        let sound = host.import(&wave).unwrap();
        let clip = host.append(&sound).unwrap();
        let state = host.clip_state(&clip, Micros(500_000)).unwrap();
        assert!(state.can_beat && !state.beat_here && !state.picture);

        host.toggle_beat(&clip, Micros(500_000)).unwrap();
        assert!(host.clip_state(&clip, Micros(500_000)).unwrap().beat_here);
        let lane = host.lanes().into_iter().find(|lane| !lane.main).unwrap();
        assert_eq!(lane.clips[0].beats, [Micros(500_000)]);

        host.toggle_beat(&clip, Micros(500_000)).unwrap();
        assert!(!host.clip_state(&clip, Micros(500_000)).unwrap().beat_here);
        assert!(host.toggle_beat(&clip, Micros(9_000_000)).is_err());

        let (picture, _) = two_stills(&mut host);
        assert!(host.toggle_beat(&picture, Micros(0)).is_err());
    }

    #[test]
    fn a_synced_model_freezes_as_a_model_held_at_that_moment() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        // What the file holds is not read by a freeze.
        let source = temp.path.join("car.glb");
        fs::write(&source, b"glTF").unwrap();
        let id = host.import_probed(&source, movie(4_000_000)).unwrap();
        let clip = host.append(&id).unwrap();
        assert!(host.draft().tracks[0].segments[0].clip.space.on);
        let still = host.freeze(&clip, Micros(1_000_000)).unwrap();
        let draft = host.draft();
        assert_eq!(draft.tracks[0].segments[1].id, still);
        let material = &draft.tracks[0].segments[1].material_id;
        let held = draft.materials.videos.iter().find(|v| v.id == *material);
        let held = held.unwrap();
        assert!(held.is_model());
        assert_eq!(held.freeze.as_ref().unwrap().timestamp, Micros(1_000_000));
        let state = host.clip_state(&still, Micros(1_000_000)).unwrap();
        assert!(!state.can_freeze);
    }

    #[test]
    fn a_video_freezes_a_frame_into_a_still_and_a_still_does_not() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let source = fixture("pattern.png");
        let id = host.import_probed(&source, movie(4_000_000)).unwrap();
        let clip = host.append(&id).unwrap();
        assert!(host.clip_state(&clip, Micros(0)).unwrap().can_freeze);
        let still = host.freeze(&clip, Micros(2_000_000)).unwrap();
        let main = &host.draft().tracks[0];
        assert_eq!(main.segments.len(), 3);
        assert_eq!(main.segments[1].id, still);
        assert_eq!(main.segments[1].target.start.0, 2_000_000);
        assert_eq!(
            main.segments[1].target.duration,
            cutlass_eval::FREEZE_DURATION
        );
        let stored = host
            .draft()
            .materials
            .videos
            .iter()
            .find(|video| video.id == main.segments[1].material_id)
            .unwrap()
            .path
            .clone();
        assert!(stored.starts_with("Resources/freeze-"), "{stored}");
        assert!(host.root().join(&stored).is_file());
        assert!(
            !host
                .clip_state(&still, Micros(2_000_000))
                .unwrap()
                .can_freeze
        );
        assert!(host.freeze(&still, Micros(2_500_000)).is_err());

        let (photo, _) = two_stills(&mut host);
        assert!(host.freeze(&photo, Micros(0)).is_err());

        // A PNG the phone probes for itself is an image, not a photo, and
        // is as much a still.
        let image = host.import(&fixture("pattern.png")).unwrap();
        let image = host.append(&image).unwrap();
        let start = host.draft().tracks[0]
            .segments
            .iter()
            .find(|segment| segment.id == image)
            .unwrap()
            .target
            .start;
        let state = host.clip_state(&image, start).unwrap();
        assert!(!state.can_freeze && !state.can_extract);
        assert!(host.freeze(&image, start).is_err());
        assert!(host.extract_audio(&image).is_err());
    }

    #[test]
    fn an_extract_needs_sound_and_places_it_on_a_sound_row_and_recovers() {
        let temp = Temp::new();
        let roots = Roots::new(&temp);
        let mut host = roots.create();
        let source = fixture("pattern.png");
        let id = host.import_probed(&source, movie(2_000_000)).unwrap();
        let clip = host.append(&id).unwrap();
        let revision = host.revision();
        assert!(host.extract_audio(&clip).is_err());
        assert_eq!(host.revision(), revision);

        host.place_extracted(&clip).unwrap();
        let state = host.clip_state(&clip, Micros(0)).unwrap();
        assert!(state.extracted && !state.can_extract);
        let sound = host
            .lanes()
            .into_iter()
            .find(|lane| lane.kind == cutlass_model::TrackType::Audio)
            .unwrap();
        assert_eq!(sound.clips[0].start.0, 0);
        assert_eq!(sound.clips[0].duration.0, 2_000_000);

        host.recover_audio(&clip).unwrap();
        assert!(!host.clip_state(&clip, Micros(0)).unwrap().extracted);
    }
}
