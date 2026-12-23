//! The angle viewer: every camera of a multi-camera clip side by side, left
//! of the program picture, and switching between them while it plays.
//!
//! The wall is `cutlass_editor::angle_wall`'s draft, drawn by a thread of
//! its own through [`AngleFrames`] and shown from one texture. The window
//! never waits for it, and when the program picture is late the wall is
//! drawn less often.
//!
//! A switch cuts the clip on the frame under the playhead. The switches of
//! one unbroken stretch of playing are one undo step, as they are one take;
//! pausing, seeking or any other edit ends it.

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use cutlass_editor::{AngleWall, FollowedCut};
use cutlass_eval::FrameLayers;
use cutlass_model::{Draft, MaterialRef, Micros, Multicam, SegmentId};
use cutlass_playback::{AngleFrames, WallAsk, WallPace, WallPicture, WallScene, inside_at};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_session::Request;

use super::angle_files::FileTrouble;
use super::multicam::cameras;
use super::{PREROLL, Shell, ShellError, locate};

/// The program picture painted further apart than this while playing, in
/// microseconds, is late: three frames of a 60 Hz screen.
const SLOW_PAINT: i64 = 50_000;

/// The viewer as the window draws it.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleWallView {
    /// Left to right and top to bottom.
    pub cells: Vec<AngleCell>,
    pub columns: usize,
    pub rows: usize,
    /// The page shown, from 0, of `pages`.
    pub page: usize,
    pub pages: usize,
    /// The size of the wall's picture.
    pub size: [f32; 2],
    /// The picture, once there is one of this wall.
    pub texture: Option<egui::TextureId>,
    /// The clip is under the playhead, so it can be switched.
    pub playing: bool,
}

/// One camera of the viewer.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleCell {
    pub id: String,
    pub name: String,
    /// The number on it, whose key shows it. `None` for a sound recorder.
    pub key: Option<usize>,
    /// The program shows it.
    pub live: bool,
    /// The program sounds like it.
    pub heard: bool,
    /// The camera was running at this moment.
    pub running: bool,
    /// What keeps the file it plays at this moment from playing.
    pub trouble: Option<FileTrouble>,
}

/// What the wall on show was made from.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Made {
    draft: String,
    revision: u64,
    material: String,
    page: usize,
    files: u64,
}

/// A page of the viewer.
struct Page {
    made: Made,
    wall: AngleWall,
    scene: Arc<WallScene>,
}

/// The picture on the wall's canvas.
struct Hung {
    scene: Arc<WallScene>,
    layers: FrameLayers,
    texture: egui::TextureId,
}

/// The viewer's state between frames.
pub(crate) struct AngleViewer {
    open: bool,
    /// The clip whose angles are shown, by its material, and the page of
    /// them.
    material: Option<String>,
    page_at: usize,
    page: Option<Page>,
    frames: Option<AngleFrames>,
    /// Another number when the files are to be opened again.
    files: u64,
    /// The scene and time last asked of the thread.
    asked: Option<(Arc<WallScene>, Micros)>,
    hung: Option<Hung>,
    clock: Instant,
    /// How often to draw while playing, and while the playhead is moved by
    /// hand, when no picture can be late.
    pace: WallPace,
    still_pace: WallPace,
    /// When the program picture was last painted, while playing.
    painted: Option<i64>,
    /// A picture is on the way or still to be asked for.
    pending: bool,
    /// The thread's last failure, so it is logged once.
    trouble: Option<String>,
    /// The revision the last switch of this take left. A switch at that
    /// revision joins its undo step.
    take: Option<u64>,
    /// Whether the draft of a revision has a multi-camera clip.
    has: Cell<Option<(u64, bool)>>,
    /// The time of each picture put up, for tests.
    #[cfg(test)]
    put_up: Vec<Micros>,
}

impl Default for AngleViewer {
    fn default() -> Self {
        Self {
            open: false,
            material: None,
            page_at: 0,
            page: None,
            frames: None,
            files: 0,
            asked: None,
            hung: None,
            clock: Instant::now(),
            pace: WallPace::default(),
            still_pace: WallPace::default(),
            painted: None,
            pending: false,
            trouble: None,
            take: None,
            has: Cell::new(None),
            #[cfg(test)]
            put_up: Vec::new(),
        }
    }
}

impl AngleViewer {
    /// Close the viewer and its files.
    pub(super) fn close(&mut self) {
        self.open = false;
        self.rest();
    }

    /// Let go of the files and pictures. An open viewer starts over with
    /// what there is to show next.
    pub(super) fn rest(&mut self) {
        *self = Self {
            open: self.open,
            files: self.files,
            // The canvas is one, so the next picture takes it over.
            ..Self::default()
        };
    }

    /// Read the cameras' files again: they changed, or have proxies now.
    pub(super) fn reload(&mut self) {
        self.files = self.files.wrapping_add(1);
    }

    /// The next switch is a new undo step.
    pub(super) fn end_take(&mut self) {
        self.take = None;
    }

    fn now(&self) -> i64 {
        i64::try_from(self.clock.elapsed().as_micros()).unwrap_or(i64::MAX)
    }

    /// Note how the program picture is keeping up.
    fn program_painted(&mut self, playing: bool, late: bool) {
        if !playing {
            self.painted = None;
            return;
        }
        let now = self.now();
        let slow = self
            .painted
            .is_some_and(|last| now.saturating_sub(last) > SLOW_PAINT);
        self.pace.preview_painted(Micros(now), late || slow);
        self.painted = Some(now);
    }

    /// Ask for the picture of `time`, when it is another one and its turn.
    fn ask(&mut self, scene: &Arc<WallScene>, time: Micros, backwards: bool, playing: bool) {
        let known = self
            .asked
            .as_ref()
            .is_some_and(|(asked, at)| Arc::ptr_eq(asked, scene) && *at == time);
        self.pending = !known;
        if known {
            return;
        }
        let now = Micros(self.now());
        let pace = if playing {
            &mut self.pace
        } else {
            &mut self.still_pace
        };
        if !pace.due(now) {
            return;
        }
        if self
            .frames
            .as_ref()
            .is_none_or(|frames| !frames.is_running())
        {
            match AngleFrames::start(SoftwareDevice::new()) {
                Ok(frames) => self.frames = Some(frames),
                Err(error) => {
                    self.say(&format!("no thread: {error}"));
                    return;
                }
            }
        }
        let Some(frames) = &self.frames else {
            return;
        };
        let horizon = match (playing, backwards) {
            (false, _) => 0,
            (true, false) => PREROLL.0,
            (true, true) => -PREROLL.0,
        };
        frames.ask(WallAsk {
            scene: Arc::clone(scene),
            time,
            horizon: Micros(horizon),
        });
        self.asked = Some((Arc::clone(scene), time));
        self.pending = false;
    }

    fn say(&mut self, trouble: &str) {
        if self.trouble.as_deref() != Some(trouble) {
            cutlass_logger::warn!("the angle viewer has no picture: {trouble}");
            self.trouble = Some(trouble.to_owned());
        }
    }

    /// Put the newest picture the thread made on the canvas.
    fn hang(&mut self, gpu: &mut crate::gpu::Preview) {
        let Some(WallPicture {
            scene,
            layers,
            #[cfg(test)]
            time,
            ..
        }) = self.frames.as_ref().and_then(AngleFrames::take)
        else {
            return;
        };
        #[cfg(test)]
        self.put_up.push(time);
        let layers = match layers {
            Ok(layers) => layers,
            Err(error) => {
                self.say(&error);
                return;
            }
        };
        if let Some(hung) = &mut self.hung
            && hung.layers == layers
        {
            hung.scene = scene;
            return;
        }
        match gpu.wall_frame(&layers) {
            Ok(texture) => {
                self.trouble = None;
                self.hung = Some(Hung {
                    scene,
                    layers,
                    texture,
                });
            }
            Err(error) => {
                self.hung = None;
                self.say(&error.to_string());
            }
        }
    }

    /// The canvas, when its picture is of the cameras `scene` has, in the
    /// same places.
    fn texture(&self, scene: &WallScene) -> Option<egui::TextureId> {
        let hung = self.hung.as_ref()?;
        let size = |scene: &WallScene| {
            let canvas = &scene.draft.canvas_config;
            (canvas.width, canvas.height)
        };
        (hung.scene.angles == scene.angles && size(&hung.scene) == size(scene))
            .then_some(hung.texture)
    }
}

/// The movies of the cameras on `wall`.
fn movies(wall: &Draft) -> HashSet<String> {
    let mut found = HashSet::new();
    let mut drafts = vec![wall];
    while let Some(draft) = drafts.pop() {
        let videos = draft.materials.videos.iter();
        found.extend(videos.map(|video| video.id.to_string()));
        let inner = draft.materials.drafts.iter();
        drafts.extend(inner.filter_map(|inner| inner.draft.as_deref()));
    }
    found
}

impl Shell {
    /// Whether the timeline has a multi-camera clip to open the viewer for.
    #[must_use]
    pub fn has_multicam(&self) -> bool {
        let Some(session) = self.session.as_ref() else {
            return false;
        };
        let revision = session.revision();
        match self.angles.has.get() {
            Some((known, has)) if known == revision => has,
            _ => {
                let has = cutlass_editor::has_multicam(session.draft());
                self.angles.has.set(Some((revision, has)));
                has
            }
        }
    }

    /// Whether the viewer is up. An open one gives its room back while the
    /// timeline has no multi-camera clip.
    #[must_use]
    pub fn angle_viewer_showing(&self) -> bool {
        self.angles.open && self.has_multicam()
    }

    /// Open the viewer, or close it.
    pub fn toggle_angle_viewer(&mut self) -> Result<(), ShellError> {
        if self.angles.open {
            self.angles.close();
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.drop_wall();
            }
            return Ok(());
        }
        if !self.has_multicam() {
            return Err(ShellError::Unavailable(
                "there is no multi-camera clip on the timeline".to_owned(),
            ));
        }
        self.angles.open = true;
        Ok(())
    }

    /// Show another page of angles, from 0.
    pub fn set_angle_page(&mut self, page: usize) {
        self.angles.page_at = page;
    }

    /// The viewer needs another frame soon: a picture is on the way.
    #[must_use]
    pub fn angle_viewer_pending(&self) -> bool {
        self.angle_viewer_showing()
            && (self.angles.pending
                || self.angle_files.pending()
                || self
                    .angles
                    .frames
                    .as_ref()
                    .is_some_and(AngleFrames::is_busy))
    }

    fn followed(&self) -> Option<FollowedCut> {
        cutlass_editor::followed_cut(self.draft()?, self.selection(), self.sample_time())
    }

    /// The viewer now, with the newest picture of it there is. Call it once
    /// a frame, after the program picture. `None` while it is closed, or
    /// when no multi-camera clip is picked or under the playhead.
    pub fn angle_wall(&mut self) -> Option<AngleWallView> {
        if !self.angle_viewer_showing() {
            return None;
        }
        self.angles.program_painted(self.playing, self.preview_late);
        self.angles.pending = false;
        if self.angle_files.healed() {
            self.angles.reload();
        }
        let cut = self.followed()?;
        self.turn_to(&cut);
        let page = self.angles.page.as_ref()?;
        let scene = Arc::clone(&page.scene);
        let draft = self.session.as_ref()?.draft();
        let (clip, _) = locate(draft, &cut.segment_id)?;
        let inside = inside_at(draft, clip, cut.time);
        let (_, multicam, within) = cameras(draft, clip)?;
        let live = multicam.shown(within, clip.angle.as_deref());
        let heard = multicam.heard(within, clip.angle.as_deref());
        let is = |angle: Option<&cutlass_model::Angle>, id: &str| {
            angle.is_some_and(|angle| angle.id == id)
        };
        let cells = page
            .wall
            .cells
            .iter()
            .map(|cell| AngleCell {
                id: cell.angle.clone(),
                name: cell.name.clone(),
                key: cell.key,
                live: is(live, &cell.angle),
                heard: is(heard, &cell.angle),
                running: inside.is_some_and(|(time, _)| cell.shows_at(time)),
                trouble: inside
                    .and_then(|(time, _)| self.trouble_at(multicam, within, &cell.angle, time)),
            })
            .collect();
        let canvas = &page.wall.draft.canvas_config;
        let mut view = AngleWallView {
            cells,
            columns: page.wall.columns,
            rows: page.wall.rows,
            page: page.wall.page,
            pages: page.wall.pages,
            #[allow(clippy::cast_precision_loss)]
            size: [canvas.width as f32, canvas.height as f32],
            texture: None,
            playing: cut.playing,
        };
        if let Some(gpu) = self.gpu.as_mut() {
            // The reversed shuttle runs the inside the other way as well.
            let backwards = self.playing && self.shuttle < 0;
            if let Some((time, reversed)) = inside
                && !scene.draft.tracks.is_empty()
            {
                self.angles
                    .ask(&scene, time, reversed != backwards, self.playing);
            }
            self.angles.hang(gpu);
            view.texture = self.angles.texture(&scene);
        }
        Some(view)
    }

    /// Lay out the angles of `cut`'s clip, unless that is what is on show.
    fn turn_to(&mut self, cut: &FollowedCut) {
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let draft = session.draft();
        let Some((clip, _)) = locate(draft, &cut.segment_id) else {
            return;
        };
        let Some(MaterialRef::Draft(material)) = draft.materials.get(clip.material_id.as_str())
        else {
            return;
        };
        let viewer = &mut self.angles;
        let new_clip = viewer.material.as_deref() != Some(material.id.as_str());
        if new_clip {
            // The page the live angle is on.
            let live = clip.angle.as_deref().unwrap_or_default();
            viewer.page_at = cutlass_editor::wall_page(material, live);
            viewer.material = Some(material.id.to_string());
        }
        let made = Made {
            draft: draft.id.to_string(),
            revision: session.revision(),
            material: material.id.to_string(),
            page: viewer.page_at,
            files: viewer.files,
        };
        if viewer.page.as_ref().is_some_and(|page| page.made == made) {
            return;
        }
        let Some(wall) = cutlass_editor::angle_wall(material, viewer.page_at) else {
            viewer.page = None;
            return;
        };
        viewer.page_at = wall.page;
        // Most edits, a switch among them, leave the wall as it was, and
        // its pictures too.
        if let Some(page) = &mut viewer.page
            && page.made.files == made.files
            && page.made.draft == made.draft
            && page.wall.draft == wall.draft
        {
            page.wall = wall;
            page.made = made;
            return;
        }
        let scene = Arc::new(WallScene {
            draft: wall.draft.clone(),
            angles: wall.cells.iter().map(|cell| cell.angle.clone()).collect(),
            root: self.path.clone(),
            readers: self.proxies.preview(&self.readers).clone(),
            files: viewer.files,
            fonts: self.face.clone(),
        });
        let first = movies(&wall.draft);
        viewer.page = Some(Page { made, wall, scene });
        if new_clip {
            self.proxies_first(&first);
        }
    }

    /// What keeps the clip the angle `id` plays at `time` inside from
    /// playing. `None` when it was not running.
    fn trouble_at(
        &self,
        multicam: &Multicam,
        inside: &Draft,
        id: &str,
        time: Micros,
    ) -> Option<FileTrouble> {
        let track = &multicam.angle(id)?.track;
        let row = inside.tracks.iter().find(|row| &row.id == track)?;
        let clip = row
            .segments
            .iter()
            .find(|clip| clip.target.start <= time && time < clip.target.end())?;
        self.clip_trouble(inside, clip)
    }

    /// Say that the angle `id`, just shown in the cut `segment_id`, has a
    /// file that does not play here.
    fn warn_of_file(&mut self, segment_id: &SegmentId, id: &str) {
        let time = self.sample_time();
        let words = self.draft().and_then(|draft| {
            let (clip, _) = locate(draft, segment_id)?;
            let (_, multicam, inside) = cameras(draft, clip)?;
            let (time, _) = inside_at(draft, clip, time)?;
            let trouble = self.trouble_at(multicam, inside, id, time)?;
            Some(trouble.help(&multicam.angle(id)?.name))
        });
        if let Some(words) = words {
            self.set_notice(words);
        }
    }

    /// The cut under the playhead, to be switched.
    fn switched_cut(&self) -> Result<SegmentId, ShellError> {
        let cut = self.followed().filter(|cut| cut.playing).ok_or_else(|| {
            ShellError::Unavailable("move the playhead onto the multi-camera clip".to_owned())
        })?;
        self.refuse_locked(&cut.segment_id)?;
        Ok(cut.segment_id)
    }

    /// Why the number of an angle shows none of them: the numbers are the
    /// ones on the viewer's cells, and it is closed.
    fn no_numbers(&self) -> ShellError {
        let keys = cutlass_settings::keys_words(
            self.settings().keys_for("angle_viewer"),
            cfg!(target_os = "macos"),
        );
        let with = if keys.is_empty() {
            String::new()
        } else {
            format!(" ({keys})")
        };
        ShellError::Unavailable(format!(
            "open the angle viewer{with} to show an angle by its number"
        ))
    }

    /// Show the angle with the number `key` on the page of the viewer. The
    /// keys show nothing while it is closed, and say what to open.
    pub fn show_angle_key(&mut self, key: usize) -> Result<(), ShellError> {
        let none = || {
            Err(ShellError::Unavailable(format!(
                "angle {key} is not available"
            )))
        };
        // With no multi-camera clip a number key is any stray key.
        if !self.has_multicam() {
            return none();
        }
        if !self.angle_viewer_showing() {
            return Err(self.no_numbers());
        }
        // The page of the clip under the playhead now, which may be another
        // one than was last drawn.
        if let Some(cut) = self.followed() {
            self.turn_to(&cut);
        }
        let angle = self.angles.page.as_ref().and_then(|page| {
            let mut cells = page.wall.cells.iter();
            cells.find(|cell| cell.key == Some(key))
        });
        match angle.map(|cell| cell.angle.clone()) {
            Some(angle) => self.show_angle(&angle),
            None => none(),
        }
    }

    /// Show `angle` from the frame under the playhead to the end of the cut
    /// there. While playing, the switches since playing began or the last
    /// other edit are one undo step.
    pub fn show_angle(&mut self, angle: &str) -> Result<(), ShellError> {
        let segment_id = self.switched_cut()?;
        let frame = self.frame_floor(self.sample_time());
        let draft = self.session_draft()?;
        let Some((clip, _)) = locate(draft, &segment_id) else {
            return Err(ShellError::NoProject);
        };
        let shown = cameras(draft, clip)
            .and_then(|(_, multicam, inside)| multicam.shown(inside, clip.angle.as_deref()));
        if shown.is_some_and(|shown| shown.id == angle) {
            return Ok(());
        }
        let at = cutlass_editor::switch_time(draft, clip, frame);
        let cuts = at != clip.target.start;
        let right_id = SegmentId::new(self.fresh("cut"));
        let request = Request::SwitchAngle {
            segment_id: segment_id.clone(),
            at,
            angle: angle.to_owned(),
            right_id: right_id.clone(),
        };
        let session = self.session.as_mut().ok_or(ShellError::NoProject)?;
        let revision = session.revision();
        if self.playing && self.angles.take == Some(revision) {
            let next = session
                .fold(revision, std::slice::from_ref(&request))
                .map_err(ShellError::Edit)?;
            cutlass_logger::info!("angle {angle} at {} us: joined revision {next}", at.0);
            self.held_edit = None;
        } else {
            self.apply(request)?;
        }
        let playing = self.playing;
        self.angles.take = self
            .session
            .as_ref()
            .filter(|_| playing)
            .map(cutlass_session::Session::revision);
        self.warn_of_file(if cuts { &right_id } else { &segment_id }, angle);
        // The picked cut goes on being the one under the playhead, so the
        // inspector says what is on screen.
        if cuts && self.selection() == [segment_id] {
            self.select(Some(right_id));
        }
        Ok(())
    }

    /// Hear `angle` under every cut of the clip under the playhead. One
    /// undo step.
    pub fn hear_angle(&mut self, angle: &str) -> Result<(), ShellError> {
        let segment_id = self.switched_cut()?;
        let draft = self.session_draft()?;
        let kept = locate(draft, &segment_id)
            .and_then(|(clip, _)| cameras(draft, clip))
            .is_some_and(|(_, multicam, inside)| {
                let kept = multicam.kept_sound(inside);
                !multicam.follow && kept.is_some_and(|kept| kept.id == angle)
            });
        if kept {
            return Ok(());
        }
        self.ensure_heard(&segment_id, angle)?;
        self.apply(Request::SetMulticamSound {
            segment_id,
            angle: Some(angle.to_owned()),
            follow: false,
        })
    }
}

#[cfg(test)]
mod measure;
#[cfg(test)]
pub(crate) mod tests;
