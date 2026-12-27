//! 3D models the shell cannot draw: only a GPU draws one, so an export that
//! would show one on a machine without is refused before it starts, and the
//! preview says why a model is not in its picture.
//!
//! And the selected model's own settings: how it is lit, which of its
//! file's animations it plays, and its shadow. Each change is one request
//! and one undo step.

use std::path::PathBuf;
use std::sync::Arc;

use cutlass_eval::{ModelClip, ModelMotion};
use cutlass_model::{Draft, ModelAnimation, ModelLook, SegmentId, TimeRange};
use cutlass_session::Request;

use super::{Shell, ShellError, Unmade};

/// How many models a message names before it counts the rest.
const NAMED: usize = 3;

/// Why a file that is not there is not shown.
const MISSING: &str = "the file is missing";

/// The models `clips` of `draft` by their files' names, each once: the
/// first few and a count of the rest.
fn names(clips: &[ModelClip]) -> (usize, String) {
    let mut names: Vec<String> = Vec::new();
    for clip in clips {
        let name = clip.name();
        if !names.contains(&name) {
            names.push(name);
        }
    }
    let count = names.len();
    if count > NAMED {
        names.truncate(NAMED);
        names.push(format!("{} more", count - NAMED));
    }
    let text = match names.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
        _ => names.concat(),
    };
    (count, text)
}

/// "the 3D model car.glb is" or "the 3D models car.glb and van.glb are".
fn are(clips: &[ModelClip]) -> String {
    match names(clips) {
        (1, name) => format!("the 3D model {name} is"),
        (_, names) => format!("the 3D models {names} are"),
    }
}

/// The 3D models a job draws ahead for the preview to play, each by its name
/// and its file, which is `None` when there is none.
pub(super) struct DrawnAhead(Vec<(String, Option<PathBuf>)>);

impl DrawnAhead {
    /// Read each model that nobody has read yet, before anything is drawn.
    /// What is drawn ahead is kept by the project alone, so one drawn without
    /// a model would go on playing once its file is put right.
    pub(super) fn read(&self) -> Result<(), ShellError> {
        self.each(|file| cutlass_eval::read_model_motions(file).err())
    }

    /// Whether all of them are still there once it is drawn.
    pub(super) fn check(&self) -> Result<(), ShellError> {
        self.each(cutlass_eval::model_problem)
    }

    fn each(&self, problem: impl Fn(&std::path::Path) -> Option<String>) -> Result<(), ShellError> {
        for (name, file) in &self.0 {
            let found = match file {
                Some(file) => problem(file),
                None => Some(MISSING.to_owned()),
            };
            if let Some(found) = found {
                return Err(ShellError::Unavailable(format!(
                    "{name} cannot be shown: {found}"
                )));
            }
        }
        Ok(())
    }
}

impl Shell {
    /// The 3D models a job that draws `range` of `draft` ahead needs.
    /// Refused when there is no GPU to draw them on.
    pub(super) fn models_ahead(
        &self,
        draft: &Draft,
        range: &TimeRange,
    ) -> Result<DrawnAhead, ShellError> {
        self.refuse_undrawn_models(draft, &[range])?;
        let mut models: Vec<(String, Option<PathBuf>)> = Vec::new();
        for clip in cutlass_eval::model_clips(draft, range) {
            let model = (clip.name(), self.media_file(Some(&clip.path)));
            if !models.contains(&model) {
                models.push(model);
            }
        }
        Ok(DrawnAhead(models))
    }

    /// The picture of `draft`, which shows a 3D model, at the start of `at`:
    /// premultiplied RGBA, as the CPU's pictures are.
    pub(super) fn drawn_with_models(
        &self,
        draft: &Draft,
        at: &TimeRange,
    ) -> Result<Vec<u8>, ShellError> {
        self.refuse_undrawn_models(draft, &[at])?;
        let sources = cutlass_export::MovieSources {
            draft,
            root: self.path.as_deref(),
            readers: &self.readers,
            fonts: &*self.face,
            renderer: self.export_renderer(),
            encoders: &self.encoders,
        };
        let (_, _, mut rgba) =
            cutlass_export::still_picture(&sources, at.start).map_err(super::export_failure)?;
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let alpha = u16::from(pixel[3]);
            for channel in &mut pixel[..3] {
                *channel = u8::try_from(u16::from(*channel) * alpha / 255).unwrap_or(u8::MAX);
            }
        }
        Ok(rgba)
    }

    /// Refuse to draw `ranges` of `draft` when they show a 3D model and
    /// there is no GPU to draw it on. Models outside them do not matter.
    pub(super) fn refuse_undrawn_models(
        &self,
        draft: &Draft,
        ranges: &[&TimeRange],
    ) -> Result<(), ShellError> {
        if self.export_renderer().is_some() {
            return Ok(());
        }
        let mut clips: Vec<ModelClip> = Vec::new();
        for range in ranges {
            for clip in cutlass_eval::model_clips(draft, range) {
                if !clips.contains(&clip) {
                    clips.push(clip);
                }
            }
        }
        if clips.is_empty() {
            return Ok(());
        }
        Err(ShellError::Unavailable(format!(
            "{} drawn on a graphics processor (GPU), and none could be used on this machine: {}",
            are(&clips),
            self.no_gpu_reason()
        )))
    }

    /// Name in `unmade` the 3D models that `pictures` of `draft`, drawn
    /// already, were drawn without, and why: a file that is gone or was
    /// refused. A model that did draw is in none of them.
    pub(super) fn name_undrawn_models(
        &self,
        draft: &Draft,
        pictures: &[&TimeRange],
        unmade: &mut Unmade,
    ) {
        for clip in pictures
            .iter()
            .flat_map(|range| cutlass_eval::model_clips(draft, range))
        {
            if let Some(problem) = self.why_undrawn(&clip) {
                unmade.add_model(&clip, &problem);
            }
        }
    }

    /// Why the file of `clip` does not show, when it is missing or was
    /// refused.
    fn why_undrawn(&self, clip: &ModelClip) -> Option<String> {
        match self.media_file(Some(&clip.path)) {
            Some(file) => cutlass_eval::model_problem(&file),
            None => Some(MISSING.to_owned()),
        }
    }

    /// Why a 3D model at the playhead is not in the preview, when one is
    /// not: there is no GPU to draw it, or its file is missing or was
    /// refused. A file still being read is [`Self::model_loading`]'s.
    #[must_use]
    pub fn model_notice(&self) -> Option<String> {
        let draft = self.draft()?;
        let at = TimeRange::new(self.sample_time().0, 1);
        let clips = cutlass_eval::model_clips(draft, &at);
        if clips.is_empty() {
            return None;
        }
        if self.gpu.is_none() {
            // A model faded out stops nothing.
            self.preview_error.as_ref()?;
            return Some(format!(
                "The preview cannot be drawn: {} drawn on a graphics processor (GPU), and this \
                 window has none.",
                are(&clips)
            ));
        }
        clips.iter().find_map(|clip| {
            let problem = self.why_undrawn(clip)?;
            Some(format!("{} is not shown: {problem}", clip.name()))
        })
    }

    /// That a 3D model at the playhead is still being read or sent to the
    /// GPU, or the GPU made ready for the first one, while the preview waits for it.
    #[must_use]
    pub fn model_loading(&self) -> Option<String> {
        let draft = self.draft()?;
        let at = TimeRange::new(self.sample_time().0, 1);
        let held = self.gpu.as_ref().is_some_and(|gpu| gpu.models_held());
        let mut reading = cutlass_eval::model_clips(draft, &at);
        reading.retain(|clip| {
            self.media_file(Some(&clip.path)).is_some_and(|file| {
                cutlass_eval::model_reading(&file)
                    || self.model_coming(&file)
                    || held && cutlass_eval::model_problem(&file).is_none()
            })
        });
        (!reading.is_empty()).then(|| format!("Loading {}\u{2026}", names(&reading).1))
    }

    /// Whether the model in `file` is read and on its way to the GPU.
    fn model_coming(&self, file: &std::path::Path) -> bool {
        let Some(gpu) = self.gpu.as_ref() else {
            return false;
        };
        cutlass_eval::held_model(file).is_some_and(|model| gpu.model_coming(&model))
    }

    /// How the selected clip lights and plays its 3D model; `None` for a
    /// clip that shows none.
    #[must_use]
    pub fn model_look(&self) -> Option<ModelLook> {
        let draft = self.draft()?;
        let segment = self.selected_segment()?;
        cutlass_eval::shows_model(draft, segment).then(|| segment.model.clone().unwrap_or_default())
    }

    /// The animations in the selected model's file, in its order: none for
    /// a file with none, and `None` while it is being read, which this
    /// starts when nobody has.
    #[must_use]
    pub fn model_motions(&self) -> Option<Arc<[ModelMotion]>> {
        let draft = self.draft()?;
        self.model_look()?;
        let stored = cutlass_eval::model_path(draft, self.selected()?)?;
        cutlass_eval::model_motions(&self.media_file(Some(&stored))?)
    }

    /// Why speed and direction change nothing in the selected model's
    /// picture, when they do not: they move its file's animation, and none
    /// plays. `None` for any other clip, and while its file is being read.
    #[must_use]
    pub fn model_stands_still(&self) -> Option<&'static str> {
        let look = self.model_look()?;
        if self
            .selected_video()
            .is_some_and(|video| video.freeze.is_some())
        {
            return Some("This frozen model holds one moment, so it has no speed.");
        }
        if look.animation == ModelAnimation::Still {
            return Some("The model's animation is set to None, so it has no speed.");
        }
        if self.model_problem().is_some() {
            return None;
        }
        self.model_motions()
            .is_some_and(|motions| motions.is_empty())
            .then_some("This model has no animation, so it has no speed.")
    }

    /// Why the selected model's file does not show, when it is missing or
    /// was refused.
    #[must_use]
    pub fn model_problem(&self) -> Option<String> {
        let draft = self.draft()?;
        self.model_look()?;
        let stored = cutlass_eval::model_path(draft, self.selected()?)?;
        match self.media_file(Some(&stored)) {
            Some(file) => cutlass_eval::model_problem(&file),
            None => Some(MISSING.to_owned()),
        }
    }

    /// Give the selected model `wanted`'s light, animation and shadow. What
    /// is the same already is not asked for, so putting a setting back on
    /// what it is makes no undo step.
    pub fn set_model_look(&mut self, wanted: &ModelLook) -> Result<(), ShellError> {
        let segment_id = self
            .selected()
            .cloned()
            .ok_or_else(|| ShellError::Unavailable("nothing is selected".to_owned()))?;
        self.refuse_locked(&segment_id)?;
        let now = self.model_look().ok_or_else(|| {
            ShellError::Unavailable("only a 3D model has these settings".to_owned())
        })?;
        let request = model_request(segment_id, &now, wanted);
        request.map_or(Ok(()), |request| self.apply(request))
    }
}

/// The request that takes the model clip `segment_id` from `now` to
/// `wanted`, naming only what changes; `None` when nothing does.
fn model_request(segment_id: SegmentId, now: &ModelLook, wanted: &ModelLook) -> Option<Request> {
    // The first one by its number is the first one.
    let played = |animation| match animation {
        ModelAnimation::First => serde_json::Value::from(0),
        ModelAnimation::Number(number) => number.into(),
        ModelAnimation::Still => "none".into(),
    };
    let animation = Some(played(wanted.animation)).filter(|it| *it != played(now.animation));
    let light = (now.light != wanted.light).then(|| wanted.light.clone());
    let number = |now: f64, wanted: f64| (now != wanted).then_some(wanted);
    let light_angle = number(now.light_angle, wanted.light_angle);
    let light_height = number(now.light_height, wanted.light_height);
    let repeats = (now.repeats != wanted.repeats).then_some(wanted.repeats);
    let shadow = (now.shadow != wanted.shadow).then_some(wanted.shadow);
    let changes = light.is_some()
        || light_angle.is_some()
        || light_height.is_some()
        || animation.is_some()
        || repeats.is_some()
        || shadow.is_some();
    changes.then_some(Request::SetModel {
        segment_id,
        light,
        light_angle,
        light_height,
        animation,
        repeats,
        shadow,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use std::path::Path;

    use cutlass_decode::CodecId;
    use cutlass_glb::testing::triangle;
    use cutlass_model::{Draft, MaterialRef, MaterialVideo, Micros, Segment, SegmentId, TimeRange};
    use cutlass_store::Folder;

    use crate::shell::offscreen::tests::{absent, vignette_draft};
    use crate::shell::tests::{Temp, land_job, shell};
    use crate::shell::{ExportRequest, ExportSpan, Shell};

    /// A fifth of a second of grey, with the model `car.glb` in its second
    /// half on a row of its own.
    fn draft() -> Draft {
        let mut draft = vignette_draft();
        draft.tracks.remove(0);
        draft.config.maintrack_adsorb = false;
        draft.materials.videos.push(MaterialVideo {
            id: "car".into(),
            kind: MaterialVideo::MODEL.to_owned(),
            path: "car.glb".to_owned(),
            width: 16,
            height: 16,
            duration: Micros(1_000_000),
            ..MaterialVideo::default()
        });
        let mut car = Segment::new("car", "car", TimeRange::new(100_000, 100_000));
        car.source_range = Some(TimeRange::new(0, 100_000));
        car.clip.space.on = true;
        let mut row = cutlass_model::Track::main("models");
        row.flag = cutlass_model::TrackFlag::default();
        row.segments.push(car);
        // Over the grey.
        draft.tracks.insert(0, row);
        draft
    }

    pub(crate) fn open(temp: &Temp) -> Shell {
        Folder::new(draft()).save(&temp.path).unwrap();
        std::fs::write(temp.path.join("car.glb"), triangle().bytes()).unwrap();
        let mut desktop = shell();
        desktop.open_folder(&temp.path).unwrap();
        desktop.draw_exports_offscreen(absent);
        desktop
    }

    fn film(path: &Path, codec: CodecId, span: ExportSpan) -> ExportRequest {
        ExportRequest {
            path: path.to_path_buf(),
            short_side: 480,
            codec,
            span,
            ..ExportRequest::default()
        }
    }

    #[test]
    fn with_no_gpu_a_film_of_a_model_is_refused_before_it_starts() {
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.seek(Micros(150_000));
        let movie = temp.path.join("out.mp4");
        let still = temp.path.join("out.png");
        let saved = temp.path.join("saved.png");
        let refusals = [
            desktop.export(film(&movie, CodecId::H264, ExportSpan::Whole)),
            desktop.export(film(&still, CodecId::Png, ExportSpan::Whole)),
            desktop.export_still(&saved),
            desktop.look(None, None).map(|_| ()),
        ];
        for refused in refusals {
            let why = refused.unwrap_err().to_string();
            assert!(
                why.contains("the 3D model car.glb") && why.contains("none here"),
                "{why}"
            );
        }
        for path in [&movie, &still, &saved] {
            assert!(!path.exists());
        }

        // The part before it, and the sound alone, show no model.
        desktop.select(Some(SegmentId::new("grey")));
        desktop.seek(Micros(0));
        desktop
            .export(film(&still, CodecId::Png, ExportSpan::Whole))
            .unwrap();
        assert!(still.is_file());
        desktop.look(None, None).unwrap();
        let sound = ExportRequest {
            picture: false,
            ..film(&temp.path.join("out.m4a"), CodecId::H264, ExportSpan::Whole)
        };
        desktop.export(sound).unwrap();
        land_job(&mut desktop);
    }

    #[test]
    fn a_film_of_the_part_with_no_model_is_written_with_no_gpu() {
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.seek(Micros(100_000));
        desktop.mark_out();
        let movie = temp.path.join("early.mp4");
        desktop
            .export(film(&movie, CodecId::H264, ExportSpan::Marked))
            .unwrap();
        land_job(&mut desktop);
        assert!(movie.is_file(), "{}", desktop.notice());
    }

    #[test]
    fn a_window_with_no_gpu_says_why_the_preview_is_empty() {
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.seek(Micros(0));
        desktop.preview_bytes().unwrap();
        assert_eq!(desktop.model_notice(), None);
        desktop.seek(Micros(150_000));
        let error = desktop.preview_bytes().unwrap_err();
        desktop.note_preview(Some(&error));
        let notice = desktop.model_notice().unwrap();
        assert!(
            notice.contains("car.glb") && notice.contains("GPU"),
            "{notice}"
        );
    }

    #[test]
    fn freezing_a_model_holds_its_moment_and_writes_no_picture() {
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.select(Some(SegmentId::new("car")));
        assert!(desktop.freeze_enabled());
        desktop.seek(Micros(150_000));
        desktop.freeze_frame().unwrap();
        let draft = desktop.draft().unwrap();
        let id = desktop.selected().unwrap();
        let still = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == id)
            .unwrap();
        let Some(MaterialRef::Video(held)) = draft.materials.get(still.material_id.as_str()) else {
            panic!("the still is no picture");
        };
        assert!(held.is_model() && held.path == "car.glb");
        assert_eq!(held.freeze.as_ref().unwrap().timestamp, Micros(50_000));
        let written =
            std::fs::read_dir(temp.path.join("Resources")).map_or(0, |files| files.count());
        assert_eq!(written, 0);
        // The still is a model already held.
        assert!(!desktop.freeze_enabled());
        desktop.undo().unwrap();
        assert!(!desktop.can_undo());
    }

    #[test]
    fn footage_tools_leave_a_model_alone() {
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.select(Some(SegmentId::new("car")));
        assert!(desktop.skin().is_none() && desktop.card_edge().is_none());
        assert!(desktop.poster("car").is_none());
        assert!(!desktop.selection_mix().sound);
        assert!(desktop.matting_segment().is_err());
        assert!(!desktop.link_media_enabled());
        std::fs::remove_file(temp.path.join("car.glb")).unwrap();
        // Gone, it is found again as any other missing file is.
        assert!(desktop.link_media_enabled());
    }

    #[test]
    fn the_models_of_a_message_are_named_once_and_then_counted() {
        let mut clips = Vec::new();
        for n in 0..5 {
            for copy in ["a", "b"] {
                clips.push(cutlass_eval::ModelClip {
                    id: SegmentId::new(format!("m{n}{copy}")),
                    path: format!("Resources/m{n}.glb"),
                });
            }
        }
        assert_eq!(super::are(&clips[..2]), "the 3D model m0.glb is");
        assert_eq!(
            super::are(&clips[..4]),
            "the 3D models m0.glb and m1.glb are"
        );
        assert_eq!(
            super::are(&clips),
            "the 3D models m0.glb, m1.glb, m2.glb and 2 more are"
        );
    }

    /// A device as the window's; `None` on a machine with no GPU, which is a
    /// failure where [`cutlass_render::REQUIRE_GPU`] is set.
    pub(crate) fn window_gpu() -> Option<eframe::egui_wgpu::RenderState> {
        let required = std::env::var_os(cutlass_render::REQUIRE_GPU).is_some();
        gpu_on(eframe::wgpu::Backends::all(), required)
    }

    fn gpu_on(
        backends: eframe::wgpu::Backends,
        required: bool,
    ) -> Option<eframe::egui_wgpu::RenderState> {
        let mut descriptor = eframe::wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = eframe::wgpu::Instance::new(descriptor);
        match pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) {
            Ok(state) => Some(state),
            Err(error) if required => panic!("a GPU is required: {error}"),
            Err(_) => {
                eprintln!("skipped: no GPU");
                None
            }
        }
    }

    #[test]
    fn with_no_gpu_the_tests_of_the_window_are_skipped() {
        assert!(gpu_on(eframe::wgpu::Backends::empty(), false).is_none());
    }

    /// They passed without running where CI says there is a GPU.
    #[test]
    #[should_panic(expected = "a GPU is required")]
    fn with_no_gpu_the_tests_of_the_window_fail_where_one_is_required() {
        gpu_on(eframe::wgpu::Backends::empty(), true);
    }

    /// The model's file by its full name, as the preview asks for it.
    fn car(temp: &Temp) -> std::path::PathBuf {
        temp.path.join("car.glb").canonicalize().unwrap()
    }

    /// Draw the preview as the window does until it has all it waits for.
    fn settle(desktop: &mut Shell) {
        for _ in 0..12_000 {
            desktop.preview_texture().unwrap().expect("a frame");
            if !desktop.preview_pending() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("the preview never settled");
    }

    /// Compiling the shaders takes a second or more after an update, which
    /// the window would stand still for.
    #[test]
    fn the_window_draws_the_rest_while_the_gpu_is_made_ready_for_models() {
        let Some(state) = window_gpu() else { return };
        let temp = Temp::new();
        let mut desktop = open(&temp);
        // Held, so the file is not what the preview waits for.
        let _model = cutlass_eval::read_model(&car(&temp)).unwrap();
        desktop.attach_gpu(&state);
        desktop.seek(Micros(150_000));
        desktop.preview_texture().unwrap().expect("a frame");
        assert!(desktop.preview_pending());
        assert_eq!(
            desktop.model_loading().as_deref(),
            Some("Loading car.glb\u{2026}")
        );
        let without = desktop.gpu.as_ref().unwrap().read().unwrap();
        settle(&mut desktop);
        assert_eq!(desktop.model_loading(), None);
        let with = desktop.gpu.as_ref().unwrap().read().unwrap();
        assert!(without != with, "the model is drawn");
    }

    /// Packing a large model for the GPU takes many frames' time.
    #[test]
    fn a_model_that_is_read_is_sent_to_the_gpu_off_the_windows_thread() {
        let Some(state) = window_gpu() else { return };
        let temp = Temp::new();
        let mut desktop = open(&temp);
        let _model = cutlass_eval::read_model(&car(&temp)).unwrap();
        desktop.attach_gpu(&state);
        // Read, and the shaders built: only the model itself is missing.
        desktop.gpu.as_ref().unwrap().renderer().warm_models();
        desktop.seek(Micros(150_000));
        desktop.preview_texture().unwrap().expect("a frame");
        assert!(desktop.preview_pending());
        let without = desktop.gpu.as_ref().unwrap().read().unwrap();
        settle(&mut desktop);
        assert_eq!(desktop.model_loading(), None);
        let with = desktop.gpu.as_ref().unwrap().read().unwrap();
        assert!(without != with, "the model is drawn");
    }

    #[test]
    fn closing_a_project_lets_its_models_go() {
        let Some(state) = window_gpu() else { return };
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.attach_gpu(&state);
        desktop.seek(Micros(150_000));
        settle(&mut desktop);
        let file = car(&temp);
        let bytes = |desktop: &Shell| {
            let renderer = desktop.gpu.as_ref().unwrap().renderer();
            (renderer.model_bytes(), renderer.texture_bytes())
        };
        assert!(cutlass_eval::held_model(&file).is_some());
        let (model, pictures) = bytes(&desktop);
        assert!(model > 0 && pictures > 0);
        desktop.close_project().unwrap();
        // No frame is drawn at the projects.
        assert!(cutlass_eval::held_model(&file).is_none());
        assert_eq!(bytes(&desktop), (0, 0));
        // Opened again it is all there.
        desktop.open_folder(&temp.path).unwrap();
        desktop.seek(Micros(150_000));
        settle(&mut desktop);
        assert!(bytes(&desktop).0 > 0);
    }

    #[test]
    fn a_model_whose_file_cannot_be_read_is_named_and_the_rest_is_drawn() {
        let Some(state) = window_gpu() else { return };
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.seek(Micros(150_000));
        // Its file reads, so it is drawn and nothing is said.
        desktop.attach_gpu(&state);
        settle(&mut desktop);
        assert_eq!(desktop.model_notice(), None);
        drop(desktop);

        // A file that is no model is named with what is wrong with it.
        let file = temp.path.join("car.glb");
        std::fs::write(&file, b"not a model at all").unwrap();
        let mut broken = shell();
        broken.open_folder(&temp.path).unwrap();
        broken.attach_gpu(&state);
        broken.seek(Micros(150_000));
        settle(&mut broken);
        let notice = broken.model_notice().unwrap();
        assert!(notice.starts_with("car.glb is not shown: "), "{notice}");
        std::fs::remove_file(&file).unwrap();
        assert_eq!(
            broken.model_notice().unwrap(),
            "car.glb is not shown: the file is missing"
        );
        // The rest of the frame is still drawn.
        broken.seek(Micros(160_000));
        settle(&mut broken);
    }

    /// The person is told what is wrong with the file, and exports it again
    /// over the bad one.
    #[test]
    fn a_models_file_put_right_is_drawn_with_no_edit_and_no_seek() {
        let Some(state) = window_gpu() else { return };
        let temp = Temp::new();
        let file = temp.path.join("car.glb");
        let mut desktop = open(&temp);
        std::fs::write(&file, b"not a model at all").unwrap();
        desktop.attach_gpu(&state);
        desktop.seek(Micros(150_000));
        settle(&mut desktop);
        assert!(desktop.model_notice().is_some());
        let without = desktop.gpu.as_ref().unwrap().read().unwrap();
        // Nothing changed, so nothing is drawn again.
        desktop.preview_texture().unwrap().expect("a frame");
        assert!(!desktop.preview_pending());

        std::fs::write(&file, triangle().bytes()).unwrap();
        settle(&mut desktop);
        assert_eq!(desktop.model_notice(), None);
        assert_eq!(desktop.model_loading(), None);
        let with = desktop.gpu.as_ref().unwrap().read().unwrap();
        assert!(without != with, "the model is drawn");
    }

    /// `car` in a compound clip of its own, which is selected.
    fn boxed(desktop: &mut Shell) {
        desktop.select(Some(SegmentId::new("car")));
        desktop.create_compound().unwrap();
        assert!(desktop.compound_selected());
        desktop.seek(Micros(150_000));
    }

    #[test]
    fn a_compound_with_a_model_is_measured_on_the_gpu() {
        let Some(state) = window_gpu() else { return };
        let temp = Temp::new();
        let mut desktop = open(&temp);
        boxed(&mut desktop);
        let id = desktop.selected().cloned().unwrap();
        // None to draw it on: the reason names the file, not the clip.
        for refused in [desktop.auto_adjust(), desktop.toggle_color_correction()] {
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("the 3D model car.glb is drawn on"), "{why}");
        }
        desktop.attach_gpu(&state);
        let alone = desktop.drawn_alone(&id).unwrap();
        let pixels = alone.as_chunks::<4>().0;
        assert_eq!(pixels.len(), 256);
        // The model by itself, premultiplied, with nothing behind it.
        assert!(pixels.iter().any(|pixel| pixel[3] == 255));
        assert!(pixels.contains(&[0; 4]));
        assert!(
            pixels
                .iter()
                .all(|pixel| pixel[..3].iter().all(|channel| *channel <= pixel[3]))
        );
        desktop.auto_adjust().unwrap();
        desktop.toggle_color_correction().unwrap();
        assert!(desktop.inspection().unwrap().correction.is_some());
    }

    /// What is drawn ahead is found again by the project alone, so one drawn
    /// without its model would play on when the file is back.
    #[test]
    fn nothing_is_drawn_ahead_without_its_model() {
        let Some(state) = window_gpu() else { return };
        type Ahead = fn(&mut Shell) -> Result<(), crate::shell::ShellError>;
        let render: Ahead = |desktop| desktop.render_selected(false);
        let whole: Ahead = Shell::precompile_selected;
        for (ahead, done) in [(render, "Rendered"), (whole, "Pre-processed")] {
            let temp = Temp::new();
            let renders = temp.path.join("renders");
            let file = temp.path.join("car.glb");
            let mut desktop = open(&temp);
            desktop.set_renders_folder(renders.clone());
            desktop.attach_gpu(&state);
            boxed(&mut desktop);
            let kept = || std::fs::read_dir(&renders).map_or(0, Iterator::count);
            for (bytes, why) in [
                (None, "car.glb cannot be shown: the file is missing"),
                (
                    Some(b"not a model"),
                    "car.glb cannot be shown: this is not a GLB file",
                ),
            ] {
                match bytes {
                    None => std::fs::remove_file(&file).unwrap(),
                    Some(bytes) => std::fs::write(&file, bytes).unwrap(),
                }
                ahead(&mut desktop).unwrap();
                land_job(&mut desktop);
                assert!(desktop.notice().contains(why), "{}", desktop.notice());
                assert_eq!(kept(), 0);
            }
            std::fs::write(&file, triangle().bytes()).unwrap();
            ahead(&mut desktop).unwrap();
            land_job(&mut desktop);
            assert_eq!(desktop.notice(), done);
            assert_eq!(kept(), 1);
        }
    }

    /// A file that goes while the frames are drawn.
    #[test]
    fn what_was_drawn_as_its_model_went_is_not_kept() {
        let temp = Temp::new();
        let file = temp.path.join("car.glb");
        std::fs::write(&file, triangle().bytes()).unwrap();
        let models = super::DrawnAhead(vec![("car.glb".to_owned(), Some(file.clone()))]);
        models.read().unwrap();
        models.check().unwrap();
        std::fs::remove_file(&file).unwrap();
        assert!(models.check().is_err() && models.read().is_err());
    }
}
