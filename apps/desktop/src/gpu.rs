//! Draw eval's frame layers with the wgpu compositor.
//!
//! Preview draws on the device eframe opened and shows the canvas as an
//! egui native texture, so a frame never comes back to the CPU.

use std::sync::Arc;
use std::thread::JoinHandle;

use cutlass_effects::{PreviewScene, TransitionKind};
use cutlass_eval::FrameLayers;
use cutlass_model::Micros;
use cutlass_render::{
    Canvas, CardScene, Pixels, Recipe, RenderError, Renderer, Rgba, draw_effect_card,
    draw_transition_card,
};
use eframe::{egui_wgpu, wgpu};
use egui::mutex::RwLock;

/// A renderer that samples this platform's decoded surfaces in place.
pub(crate) fn platform_renderer(device: wgpu::Device, queue: wgpu::Queue) -> Renderer {
    #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
    let mut renderer = Renderer::new(device, queue);
    #[cfg(target_os = "macos")]
    renderer.set_surface_import(Arc::new(cutlass_platform_apple::import_surface));
    renderer
}

/// What the preview canvas last showed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Drawn {
    pub(crate) draft: String,
    pub(crate) revision: u64,
    pub(crate) time: i64,
    /// The preview quality it was drawn at.
    pub(crate) quality: cutlass_settings::PreviewQuality,
}

/// The preview canvas on eframe's device, shown in egui as a native texture.
pub(crate) struct Preview {
    renderer: Arc<Renderer>,
    /// The thread that builds what draws 3D models, once one is asked for.
    warming: Option<JoinHandle<()>>,
    /// Whether the last frame drawn had to leave its models out for that.
    models_held: bool,
    egui: Arc<RwLock<egui_wgpu::Renderer>>,
    canvas: Option<(Canvas, egui::TextureId)>,
    drawn: Option<Drawn>,
    /// The draft whose picture is on the canvas.
    draft: Option<String>,
    /// The layers on the canvas. Their pictures are shared with the clip
    /// caches, so a frame that brings the same ones is not drawn again.
    frame: Option<FrameLayers>,
    /// The effect card playing under the pointer, shown in egui as is.
    effect_live: Option<(Canvas, egui::TextureId)>,
    /// Where a card's still is drawn before it is read back.
    effect_still: Option<Canvas>,
    /// The wall of angles, shown in egui as is.
    wall: Option<(Canvas, egui::TextureId)>,
}

impl Preview {
    pub(crate) fn new(state: &egui_wgpu::RenderState) -> Self {
        Self {
            renderer: Arc::new(platform_renderer(state.device.clone(), state.queue.clone())),
            warming: None,
            models_held: false,
            egui: Arc::clone(&state.renderer),
            canvas: None,
            drawn: None,
            draft: None,
            frame: None,
            effect_live: None,
            effect_still: None,
            wall: None,
        }
    }

    /// Whether a frame may not have its 3D models yet. The first time it is
    /// asked, a thread of its own starts to build what draws them: built by
    /// the first frame with one, it would hold the window still for as long
    /// as the shaders take to compile.
    pub(crate) fn hold_models(&mut self) -> bool {
        self.models_held = !self.renderer.models_ready()
            && match &self.warming {
                // It died: the frame says why as it draws.
                Some(thread) => !thread.is_finished(),
                None => {
                    let renderer = Arc::clone(&self.renderer);
                    let started = std::thread::Builder::new()
                        .name("cutlass-gpu-models".to_owned())
                        .spawn(move || renderer.warm_models());
                    self.warming = started.ok();
                    self.warming.is_some()
                }
            };
        self.models_held
    }

    /// Whether the last frame drawn left its 3D models out, as what draws
    /// them is still being built.
    pub(crate) fn models_held(&self) -> bool {
        self.models_held
    }

    /// Which models a frame may have: those the GPU has. The others are sent
    /// to it meanwhile, off the window's thread.
    pub(crate) fn model_gate(&self) -> cutlass_eval::ModelGate {
        let renderer = Arc::clone(&self.renderer);
        Arc::new(move |model| renderer.model_ready(model))
    }

    /// Whether `model` is on its way to the GPU.
    pub(crate) fn model_coming(&self, model: &Arc<cutlass_glb::Model>) -> bool {
        self.renderer.model_coming(model)
    }

    /// Hold nothing of the last frame, as no frame follows it: neither its
    /// layers nor what the GPU keeps between frames.
    pub(crate) fn rest(&mut self) {
        self.drawn = None;
        self.frame = None;
        self.renderer.rest();
    }

    /// Draw `frame` on the canvas the wall of angles is shown from.
    pub(crate) fn wall_frame(
        &mut self,
        frame: &FrameLayers,
    ) -> Result<egui::TextureId, RenderError> {
        let size = (frame.width, frame.height);
        let (canvas, id) = live_card(&self.renderer, &self.egui, &mut self.wall, size)?;
        self.renderer.draw_frame(canvas, frame)?;
        Ok(id)
    }

    /// Let the wall's canvas go.
    pub(crate) fn drop_wall(&mut self) {
        if let Some((_, id)) = self.wall.take() {
            self.egui.write().free_texture(&id);
        }
    }

    /// The wall's canvas as premultiplied RGBA and its width, for tests.
    #[cfg(test)]
    pub(crate) fn read_wall(&self) -> Option<(Vec<u8>, u32)> {
        let (canvas, _) = self.wall.as_ref()?;
        Some((self.renderer.read(canvas).ok()?, canvas.size().0))
    }

    /// Draw `recipe` at `time` over `scene` on the card canvas egui shows.
    pub(crate) fn effect_frame(
        &mut self,
        recipe: &Recipe,
        scene: &PreviewScene,
        time: Micros,
    ) -> Result<(egui::TextureId, [u32; 2]), RenderError> {
        let size = (scene.width, scene.height);
        let (canvas, id) = live_card(&self.renderer, &self.egui, &mut self.effect_live, size)?;
        draw_effect(&self.renderer, canvas, recipe, scene, time)?;
        Ok((id, [size.0, size.1]))
    }

    /// Draw `kind` at `t` from `from` to `to` on the card canvas egui shows.
    pub(crate) fn transition_frame(
        &mut self,
        kind: TransitionKind,
        from: &PreviewScene,
        to: &PreviewScene,
        t: f32,
    ) -> Result<(egui::TextureId, [u32; 2]), RenderError> {
        let size = (from.width, from.height);
        let (canvas, id) = live_card(&self.renderer, &self.egui, &mut self.effect_live, size)?;
        draw_transition(&self.renderer, canvas, kind, from, to, t)?;
        Ok((id, [size.0, size.1]))
    }

    /// `kind` halfway from `from` to `to`, as straight RGBA.
    pub(crate) fn transition_still(
        &mut self,
        kind: TransitionKind,
        from: &PreviewScene,
        to: &PreviewScene,
    ) -> Result<Vec<u8>, RenderError> {
        let canvas = still_card(
            &self.renderer,
            &mut self.effect_still,
            (from.width, from.height),
        )?;
        draw_transition(&self.renderer, canvas, kind, from, to, 0.5)?;
        // Both scenes are opaque, so what shows is opaque too.
        self.renderer.read(canvas)
    }

    /// `recipe` at its poster moment over `scene`, as straight RGBA.
    pub(crate) fn effect_still(
        &mut self,
        recipe: &Recipe,
        scene: &PreviewScene,
    ) -> Result<Vec<u8>, RenderError> {
        let canvas = still_card(
            &self.renderer,
            &mut self.effect_still,
            (scene.width, scene.height),
        )?;
        draw_effect(&self.renderer, canvas, recipe, scene, recipe.poster_time())?;
        // The scene is opaque, so premultiplied is the same as straight.
        self.renderer.read(canvas)
    }

    /// The compositor on eframe's device, which export draws through too.
    pub(crate) fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// The texture and size when `key` is what the canvas already shows.
    pub(crate) fn shown(&self, key: &Drawn) -> Option<(egui::TextureId, [u32; 2])> {
        if self.drawn.as_ref() != Some(key) {
            return None;
        }
        let (canvas, id) = self.canvas.as_ref()?;
        let (width, height) = canvas.size();
        Some((*id, [width, height]))
    }

    /// The texture and size of what the canvas shows now, whatever its key.
    pub(crate) fn current(&self) -> Option<(egui::TextureId, [u32; 2])> {
        let (canvas, id) = self.canvas.as_ref()?;
        let (width, height) = canvas.size();
        Some((*id, [width, height]))
    }

    /// [`Self::current`] when it is a picture of `draft`.
    pub(crate) fn current_of(&self, draft: &str) -> Option<(egui::TextureId, [u32; 2])> {
        (self.draft.as_deref() == Some(draft))
            .then(|| self.current())
            .flatten()
    }

    /// Draw the next frame even when its key matches, because what is on
    /// the canvas is not the picture that key asks for yet.
    pub(crate) fn forget(&mut self) {
        self.drawn = None;
    }

    /// Whether a frame's key is held as drawn, for tests.
    #[cfg(test)]
    pub(crate) fn holds_a_frame(&self) -> bool {
        self.drawn.is_some()
    }

    /// The canvas as premultiplied RGBA, for tests.
    #[cfg(test)]
    pub(crate) fn read(&self) -> Option<Vec<u8>> {
        let (canvas, _) = self.canvas.as_ref()?;
        self.renderer.read(canvas).ok()
    }

    /// Draw `frame` and remember it as `key`. A frame equal to the one on
    /// the canvas is not drawn again: a repaint between two source pictures
    /// only takes the new key. Below full quality the canvas is that part
    /// of the frame's size each way, and the frame is shrunk onto it.
    pub(crate) fn show(
        &mut self,
        frame: FrameLayers,
        key: Drawn,
    ) -> Result<(egui::TextureId, [u32; 2]), RenderError> {
        let size = cutlass_render::preview_size((frame.width, frame.height), key.quality.scale());
        let resized = self
            .canvas
            .as_ref()
            .is_none_or(|(canvas, _)| canvas.size() != size);
        if resized {
            let canvas = self.renderer.canvas(size.0, size.1)?;
            let mut egui = self.egui.write();
            let id = match self.canvas.take() {
                Some((_, id)) => {
                    egui.update_egui_texture_from_wgpu_texture(
                        self.renderer.device(),
                        canvas.view(),
                        wgpu::FilterMode::Linear,
                        id,
                    );
                    id
                }
                None => egui.register_native_texture(
                    self.renderer.device(),
                    canvas.view(),
                    wgpu::FilterMode::Linear,
                ),
            };
            self.canvas = Some((canvas, id));
            self.draft = None;
            self.frame = None;
        }
        self.drawn = None;
        let Some((canvas, id)) = self.canvas.as_ref() else {
            return Err(RenderError::Size {
                width: size.0,
                height: size.1,
            });
        };
        if self.frame.as_ref() != Some(&frame) {
            self.frame = None;
            self.renderer.draw_frame_scaled(canvas, &frame)?;
            self.frame = Some(frame);
        }
        self.draft = Some(key.draft.clone());
        self.drawn = Some(key);
        Ok((*id, [size.0, size.1]))
    }
}

/// `recipe` at `time` over the whole of `scene`.
/// The card canvas egui shows, `size`, made or resized as needed.
fn live_card<'a>(
    renderer: &Renderer,
    egui: &RwLock<egui_wgpu::Renderer>,
    slot: &'a mut Option<(Canvas, egui::TextureId)>,
    size: (u32, u32),
) -> Result<(&'a Canvas, egui::TextureId), RenderError> {
    if slot
        .as_ref()
        .is_none_or(|(canvas, _)| canvas.size() != size)
    {
        let canvas = renderer.canvas(size.0, size.1)?;
        let mut egui = egui.write();
        let id = match slot.take() {
            Some((_, id)) => {
                egui.update_egui_texture_from_wgpu_texture(
                    renderer.device(),
                    canvas.view(),
                    wgpu::FilterMode::Linear,
                    id,
                );
                id
            }
            None => egui.register_native_texture(
                renderer.device(),
                canvas.view(),
                wgpu::FilterMode::Linear,
            ),
        };
        *slot = Some((canvas, id));
    }
    let Some((canvas, id)) = slot.as_ref() else {
        return Err(RenderError::Size {
            width: size.0,
            height: size.1,
        });
    };
    Ok((canvas, *id))
}

/// The canvas a card's still is drawn on before it is read back.
fn still_card<'a>(
    renderer: &Renderer,
    slot: &'a mut Option<Canvas>,
    size: (u32, u32),
) -> Result<&'a Canvas, RenderError> {
    if slot.as_ref().is_none_or(|canvas| canvas.size() != size) {
        *slot = Some(renderer.canvas(size.0, size.1)?);
    }
    slot.as_ref().ok_or(RenderError::Size {
        width: size.0,
        height: size.1,
    })
}

/// `kind` at `t` from one card scene to another, both the canvas's size.
fn draw_transition(
    renderer: &Renderer,
    canvas: &Canvas,
    kind: TransitionKind,
    from: &PreviewScene,
    to: &PreviewScene,
    t: f32,
) -> Result<(), RenderError> {
    let (from, to) = (scene_pixels(from), scene_pixels(to));
    renderer.batch(|batch| draw_transition_card(batch, canvas, kind, from, to, t))
}

fn draw_effect(
    renderer: &Renderer,
    canvas: &Canvas,
    recipe: &Recipe,
    scene: &PreviewScene,
    time: Micros,
) -> Result<(), RenderError> {
    let subject = cutlass_effects::preview_subject(recipe.preview_scene()).map(|bytes| {
        Pixels::Bytes(Rgba {
            width: scene.width,
            height: scene.height,
            bytes,
        })
    });
    let card = CardScene {
        picture: scene_pixels(scene),
        subject,
    };
    renderer.batch(|batch| draw_effect_card(batch, canvas, recipe, card, time))
}

/// A card scene's picture, uploaded with the draw.
fn scene_pixels(scene: &PreviewScene) -> Pixels<'_> {
    Pixels::Bytes(Rgba {
        width: scene.width,
        height: scene.height,
        bytes: &scene.rgba,
    })
}
