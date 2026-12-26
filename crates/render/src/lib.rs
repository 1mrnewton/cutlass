//! The wgpu compositor.
//!
//! [`Renderer`] draws layers into an RGBA canvas texture, back to front,
//! with premultiplied "over": `out = src + dst * (1 - src.a)`. A layer is a
//! texture and a mapping from canvas pixels to that texture's pixels. Video
//! arrives as 4:2:0 planes and is converted in the shader, so the CPU never
//! touches a decoded picture's pixels.
//!
//! The result matches `cutlass-renderer-software` and the CPU placement in
//! `cutlass-eval` to within rounding: texels are fetched, not filtered, and
//! each stage of the CPU path floors to a whole pixel before the next.
//!
//! [`Renderer::draw_frame`] draws eval's frame layers, so the desktop and
//! the phones draw a frame the same way.
//!
//! The desktop preview shares the device eframe already opened, so the canvas can be
//! shown without a copy. Export and the tests open their own device with
//! [`Renderer::headless`] and read the canvas back.

#![forbid(unsafe_code)]

mod adapters;
mod ahead;
mod blur;
mod body;
mod card;
mod clock;
mod colour;
mod cross;
mod cut;
mod drawn;
mod edge;
mod effect;
mod frame;
mod glass;
mod guard;
mod keep;
mod layer;
mod mix;
mod model;
mod model_bend;
mod model_ground;
mod model_room;
mod model_store;
mod nv12;
mod on_use;
mod package;
mod picture;
mod pool;
mod relight;
mod retouch;
mod show;
mod stack;
mod target;
mod transition;
mod vector;

pub use adapters::{adapters_held, hold_adapters};
pub use card::{CardScene, draw_effect_card, draw_transition_card, middle_square};
pub use clock::GpuClock;
pub use cut::Selected;
pub use cutlass_decode::Surface;
pub use cutlass_effects::{Block, Recipe, Step};
pub use cutlass_gpu::{Affine, Placement, Projective};
pub use guard::{guard_pipelines, pipelines_turned_off};
pub use layer::{Layer, Plane, PlaneSource, Planes, Rgba};
pub use model::largest_model_buffer;
pub use picture::{Picture, Pixels};
pub use relight::Relit;
pub use show::fitted_rect;
pub use target::Canvas;
pub use wgpu;

use std::fmt;

/// Draws that go to the GPU together, from [`Renderer::batch`].
pub struct Batch<'r> {
    renderer: &'r Renderer,
    encoder: wgpu::CommandEncoder,
}

impl Batch<'_> {
    /// Clear `canvas` and draw `layers` into it, as [`Renderer::draw`] does.
    ///
    /// # Errors
    /// When a layer's picture or size is refused.
    pub fn draw(&mut self, canvas: &Canvas, layers: &[Layer<'_>]) -> Result<(), RenderError> {
        let size = canvas.size();
        self.renderer.pool.begin();
        self.renderer
            .draw_into(&mut self.encoder, canvas.view(), size, layers, size)
    }
}

/// Set in CI so a test that needs a GPU fails instead of skipping.
pub const REQUIRE_GPU: &str = "CUTLASS_REQUIRE_GPU";

/// The canvas pixel format. Bytes are premultiplied RGBA.
pub const CANVAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Why the renderer could not start or finish a frame.
#[derive(Debug)]
pub enum RenderError {
    /// No adapter or device is available.
    NoDevice(String),
    /// A canvas or layer edge is zero or past the device's limit.
    Size { width: u32, height: u32 },
    /// Layer bytes do not match the size they claim.
    Bytes { expected: usize, actual: usize },
    /// The canvas could not be read back.
    Readback(String),
    /// This device cannot draw 3D models, or not this one.
    Model(String),
    /// The GPU refused part of a frame, as when its memory is full.
    Refused(String),
}

impl fmt::Display for RenderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDevice(reason) => write!(formatter, "no GPU device: {reason}"),
            Self::Size { width, height } => {
                write!(formatter, "{width}x{height} is not a size the GPU can draw")
            }
            Self::Bytes { expected, actual } => {
                write!(formatter, "layer has {actual} bytes, expected {expected}")
            }
            Self::Readback(reason) => write!(formatter, "could not read the canvas: {reason}"),
            Self::Model(reason) => write!(formatter, "could not draw the 3D model: {reason}"),
            Self::Refused(reason) => write!(formatter, "the GPU refused the frame: {reason}"),
        }
    }
}

impl std::error::Error for RenderError {}

/// The graphics systems to open a device on: `chosen` when `WGPU_BACKEND`
/// names some, else only Direct3D 12 on Windows, as the window does, since
/// Vulkan crashed some Intel drivers, and any elsewhere.
fn backends(chosen: Option<wgpu::Backends>) -> wgpu::Backends {
    match chosen {
        Some(chosen) => chosen,
        None if cfg!(target_os = "windows") => wgpu::Backends::DX12,
        None => wgpu::Backends::all(),
    }
}

/// Pipelines and a sampler on one device.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layers: on_use::OnUse<layer::Pipelines>,
    blurs: on_use::OnUse<blur::Blurs>,
    effects: on_use::OnUse<effect::Effects>,
    colours: on_use::OnUse<colour::Colours>,
    cuts: on_use::OnUse<cut::Cuts>,
    edges: on_use::OnUse<edge::Edges>,
    relights: on_use::OnUse<relight::Relights>,
    retouches: on_use::OnUse<retouch::Retouches>,
    packages: on_use::OnUse<package::Packages>,
    keep: on_use::OnUse<keep::Keep>,
    glass: on_use::OnUse<glass::Glass>,
    cross: on_use::OnUse<cross::Cross>,
    mix: on_use::OnUse<mix::Mix>,
    transition: on_use::OnUse<transition::Transition>,
    vector: on_use::OnUse<vector::Vector>,
    /// The mesh pass, or why this device cannot run it.
    model: on_use::OnUse<Result<model::Meshes, String>>,
    /// The buffers and textures of the models drawn lately.
    models: model_store::Store,
    /// Held while a thread sends a model to the GPU ahead of its frame.
    sending: std::sync::Mutex<()>,
    show: on_use::OnUse<show::Show>,
    /// The pass that reads a canvas back as NV12. An export goes without
    /// it, by RGBA.
    nv12: on_use::OnUse<nv12::Nv12>,
    import: Option<SurfaceImport>,
    pool: std::sync::Arc<pool::Pool>,
    /// The instance and adapter [`Renderer::headless`] opened the device on.
    opened: Option<(wgpu::Instance, wgpu::Adapter)>,
    /// Held while work goes to the GPU, and while a view is set up: wgpu
    /// refuses to set a view up when work arrives from another thread
    /// while it waits for the GPU to go idle.
    submitting: std::sync::Mutex<()>,
    /// Held while a frame draws: its working textures come from the pool
    /// and go back when it ends, so a frame drawn on another thread at the
    /// same time would be handed the same ones.
    framing: std::sync::Mutex<()>,
    /// Whether an effect over a lone plain picture reads it in place, and a
    /// last effect writes straight into the canvas, instead of copying in
    /// and out. Off only in tests, to check both draw the same.
    shortcuts: bool,
    /// Where a draw that must not wait asks for what is not built, once
    /// [`Renderer::build_ahead`] started the thread that builds it.
    asks: std::sync::Arc<std::sync::OnceLock<std::sync::mpsc::Sender<effect::Wanted>>>,
}

/// Imports a platform surface on `device` as two textures the layer shader
/// samples in place: luma as [`wgpu::TextureFormat::R8Unorm`] and chroma as
/// [`wgpu::TextureFormat::Rg8Unorm`], Cb in red and Cr in green, at half
/// size. `None` when the surface is not one this import knows; the renderer
/// then draws the bytes the surface copies out.
pub type SurfaceImport =
    std::sync::Arc<dyn Fn(&wgpu::Device, &Surface) -> Option<[wgpu::Texture; 2]> + Send + Sync>;

impl Renderer {
    /// A renderer on a device someone else opened, such as eframe's. Each
    /// pipeline group is built the first time a frame needs it, so this
    /// returns at once; [`Self::warm`] builds the rest ahead of use.
    #[must_use]
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let pool = std::sync::Arc::new(pool::Pool::new());
        let asks = std::sync::Arc::new(std::sync::OnceLock::new());
        let layers = {
            let device = device.clone();
            on_use::OnUse::new("layers", move || layer::Pipelines::new(&device))
        };
        let blurs = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("blurs", move || {
                blur::Blurs::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let effects = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            let asks = std::sync::Arc::clone(&asks);
            on_use::OnUse::guarded("effects", move || {
                effect::Effects::new(
                    &device,
                    std::sync::Arc::clone(&pool),
                    std::sync::Arc::clone(&asks),
                )
            })
        };
        let colours = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("colours", move || {
                colour::Colours::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let cuts = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("cuts", move || {
                cut::Cuts::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let edges = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("edges", move || {
                edge::Edges::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let relights = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("relights", move || {
                relight::Relights::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let retouches = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("retouches", move || {
                retouch::Retouches::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let packages = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("packages", move || {
                package::Packages::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let keep = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("keep", move || {
                keep::Keep::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let glass = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("glass", move || {
                glass::Glass::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let cross = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("cross", move || {
                cross::Cross::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let mix = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("mix", move || {
                mix::Mix::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let transition = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("transition", move || {
                transition::Transition::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let vector = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("vector", move || {
                vector::Vector::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let model = {
            let (device, pool) = (device.clone(), std::sync::Arc::clone(&pool));
            on_use::OnUse::guarded("model", move || {
                model::Meshes::new(&device, std::sync::Arc::clone(&pool))
            })
        };
        let show = {
            let device = device.clone();
            on_use::OnUse::new("show", move || show::Show::new(&device))
        };
        let nv12 = {
            let device = device.clone();
            on_use::OnUse::guarded("nv12", move || nv12::Nv12::new(&device))
        };
        Self {
            device,
            queue,
            layers,
            blurs,
            effects,
            colours,
            cuts,
            edges,
            relights,
            retouches,
            packages,
            keep,
            glass,
            cross,
            mix,
            transition,
            vector,
            model,
            models: model_store::Store::new(model_store::MAX_BYTES),
            sending: std::sync::Mutex::new(()),
            show,
            nv12,
            import: None,
            pool,
            opened: None,
            submitting: std::sync::Mutex::new(()),
            framing: std::sync::Mutex::new(()),
            shortcuts: true,
            asks,
        }
    }

    /// Build every pipeline group not built yet, the ones a plain picture
    /// needs first. Slow on some phones, so call it off the thread that
    /// draws; a frame that needs a group while it builds waits for that
    /// group only.
    pub fn warm(&self) {
        for group in 0..Self::GROUPS {
            self.build_group(group);
        }
    }

    /// How many pipeline groups there are.
    pub(crate) const GROUPS: usize = 17;

    /// Build one pipeline group, numbered in the order they are wanted.
    pub(crate) fn build_group(&self, group: usize) {
        match group {
            0 => drop(self.layers.ready()),
            1 => drop(self.colours.ready()),
            2 => drop(self.effects.ready()),
            3 => drop(self.cross.ready()),
            4 => drop(self.transition.ready()),
            5 => drop(self.mix.ready()),
            6 => drop(self.cuts.ready()),
            7 => drop(self.edges.ready()),
            8 => drop(self.keep.ready()),
            9 => drop(self.blurs.ready()),
            10 => drop(self.vector.ready()),
            11 => drop(self.glass.ready()),
            12 => drop(self.relights.ready()),
            13 => drop(self.retouches.ready()),
            14 => drop(self.packages.ready()),
            15 => drop(self.model.ready()),
            _ => drop(self.show.ready()),
        }
    }

    /// Whether a frame with a 3D model draws without building the pipelines
    /// for it first, which takes a second or two when the system has not
    /// kept them from before.
    #[must_use]
    pub fn models_ready(&self) -> bool {
        self.model.settled()
    }

    /// Build what draws 3D models, off the thread that draws, as
    /// [`Self::warm`] does for everything.
    pub fn warm_models(&self) {
        let _ = self.model.ready();
    }

    /// Each pipeline group built so far and how long its build took.
    #[must_use]
    pub fn pipeline_times(&self) -> Vec<(&'static str, std::time::Duration)> {
        [
            (self.layers.name(), self.layers.took()),
            (self.blurs.name(), self.blurs.took()),
            (self.effects.name(), self.effects.took()),
            (self.colours.name(), self.colours.took()),
            (self.cuts.name(), self.cuts.took()),
            (self.edges.name(), self.edges.took()),
            (self.relights.name(), self.relights.took()),
            (self.retouches.name(), self.retouches.took()),
            (self.packages.name(), self.packages.took()),
            (self.keep.name(), self.keep.took()),
            (self.glass.name(), self.glass.took()),
            (self.cross.name(), self.cross.took()),
            (self.mix.name(), self.mix.took()),
            (self.transition.name(), self.transition.took()),
            (self.vector.name(), self.vector.took()),
            (self.model.name(), self.model.took()),
            (self.show.name(), self.show.took()),
        ]
        .into_iter()
        .filter_map(|(name, took)| took.map(|took| (name, took)))
        .collect()
    }

    /// Sample platform surfaces in place through `import` from now on.
    pub fn set_surface_import(&mut self, import: SurfaceImport) {
        self.import = Some(import);
    }

    /// A renderer on its own device, for export and tests.
    pub fn headless() -> Result<Self, RenderError> {
        let backends = backends(wgpu::Backends::from_env());
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        adapters::hold_listed(&instance, backends);
        let adapter =
            pollster::block_on(
                instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::from_env()
                        .unwrap_or(wgpu::PowerPreference::HighPerformance),
                    ..wgpu::RequestAdapterOptions::default()
                }),
            )
            .map_err(|error| RenderError::NoDevice(error.to_string()))?;
        able(
            adapter.get_downlevel_capabilities().flags,
            &adapter.limits(),
        )?;
        // Ask for what this adapter has, not wgpu's desktop defaults: the iOS
        // simulator, for one, falls short of them and its device would not open.
        // GPU timestamps when the adapter has them, for the benches' clock.
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cutlass-render"),
            required_limits: adapter.limits(),
            required_features: adapter.features() & clock::FEATURES,
            ..wgpu::DeviceDescriptor::default()
        }))
        .map_err(|error| RenderError::NoDevice(error.to_string()))?;
        let mut renderer = Self::new(device, queue);
        renderer.opened = Some((instance, adapter));
        Ok(renderer)
    }

    /// Turn the effect shortcuts off or on, to check they draw the same.
    #[cfg(test)]
    pub(crate) fn set_shortcuts(&mut self, on: bool) {
        self.shortcuts = on;
    }

    /// A headless renderer for a test. `Ok(None)` means this machine has no
    /// GPU and the test may skip; with [`REQUIRE_GPU`] set that is an error.
    pub fn for_test() -> Result<Option<Self>, RenderError> {
        match Self::headless() {
            Ok(renderer) => Ok(Some(renderer)),
            Err(error) if std::env::var_os(REQUIRE_GPU).is_some() => Err(error),
            Err(_) => Ok(None),
        }
    }

    #[must_use]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    #[must_use]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The instance [`Self::headless`] opened the device on, which a
    /// window's surface is made on so this device can draw to it. `None`
    /// on a device someone else opened.
    #[must_use]
    pub fn instance(&self) -> Option<&wgpu::Instance> {
        self.opened.as_ref().map(|(instance, _)| instance)
    }

    /// The adapter [`Self::headless`] opened the device on, which says
    /// what a surface made on [`Self::instance`] takes.
    #[must_use]
    pub fn adapter(&self) -> Option<&wgpu::Adapter> {
        self.opened.as_ref().map(|(_, adapter)| adapter)
    }

    /// A canvas of `width` by `height` pixels.
    pub fn canvas(&self, width: u32, height: u32) -> Result<Canvas, RenderError> {
        Canvas::new(&self.device, width, height)
    }

    /// Clear `canvas` to transparent and draw `layers` back to front.
    pub fn draw(&self, canvas: &Canvas, layers: &[Layer<'_>]) -> Result<(), RenderError> {
        self.batch(|batch| batch.draw(canvas, layers))
    }

    /// Clear `canvas` and draw `layers`, laid out for a `full` sized
    /// canvas, scaled to fit it: a preview drawn at a lower quality, or an
    /// export larger than the project, whose pictures then show the detail
    /// the project's canvas has no pixels for. A `full` of the canvas's own
    /// size is [`Self::draw`].
    pub fn draw_scaled(
        &self,
        canvas: &Canvas,
        layers: &[Layer<'_>],
        full: (u32, u32),
    ) -> Result<(), RenderError> {
        let _frame = self.frame();
        self.watched(|| {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("cutlass-render scaled frame"),
                });
            self.pool.begin();
            self.draw_into(&mut encoder, canvas.view(), canvas.size(), layers, full)?;
            self.submit(encoder.finish());
            self.end_frame();
            Ok(())
        })
    }

    /// After a frame's commands are sent: its working textures go back, and
    /// what was kept of models that are gone is let go.
    fn end_frame(&self) {
        self.pool.recycle();
        self.models.sweep();
    }

    /// Clear `target` and draw `layers` into it. A nested layer is drawn
    /// into its own texture first, on the same encoder.
    fn draw_into(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
        layers: &[Layer<'_>],
        full: (u32, u32),
    ) -> Result<(), RenderError> {
        let (device, queue) = (&self.device, &self.queue);
        // Each layer is placed on the `full` canvas; the target may be
        // another size, so its pixel centres map back by the ratio.
        let scale = (
            f64::from(size.0) / f64::from(full.0.max(1)),
            f64::from(size.1) / f64::from(full.1.max(1)),
        );
        let fit = |placement: Placement| shrunk(placement, scale);
        let mut bound = Vec::with_capacity(layers.len());
        for layer in layers {
            match layer {
                Layer::Rgba(rgba, placement) => {
                    let view = self.pool.once(rgba.bytes, (rgba.width, rgba.height), || {
                        layer::Pipelines::upload_rgba(&self.pool, device, queue, rgba)
                            .map(|uploaded| uploaded.views[0].clone())
                    })?;
                    let uploaded = layer::Uploaded {
                        views: [view.clone(), view.clone(), view],
                        size: (rgba.width, rgba.height),
                        yuv: false,
                        tone: cutlass_gpu::YuvTone::NONE,
                        layout: cutlass_gpu::YuvLayout::YUV420,
                        interleaved: false,
                    };
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        fit(*placement),
                    ));
                }
                Layer::Picture(picture, placement) => {
                    let uploaded = layer::Pipelines::upload_pixels(
                        &self.pool,
                        device,
                        queue,
                        &Pixels::Kept(picture),
                    )?;
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        fit(*placement),
                    ));
                }
                Layer::Yuv(planes, placement) => {
                    let uploaded = layer::Pipelines::upload_planes(
                        &self.pool,
                        device,
                        queue,
                        planes,
                        self.import.as_ref(),
                    )?;
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        fit(*placement),
                    ));
                }
                Layer::YuvOverBlur {
                    planes,
                    placement,
                    cover,
                    radius,
                } => {
                    let uploaded = layer::Pipelines::upload_planes(
                        &self.pool,
                        device,
                        queue,
                        planes,
                        self.import.as_ref(),
                    )?;
                    // The blur reaches as far across the smaller canvas.
                    let radius = scaled_radius(*radius, scale.0.min(scale.1));
                    let backdrop = self.blurred(encoder, &uploaded, fit(*cover), radius, size);
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &backdrop,
                        Placement::canvas(size.0, size.1),
                    ));
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        fit(*placement),
                    ));
                }
                Layer::Nested {
                    layers,
                    size: inner,
                    placement,
                    blur,
                } => {
                    let limit = device.limits().max_texture_dimension_2d;
                    if inner.0 == 0 || inner.1 == 0 || inner.0 > limit || inner.1 > limit {
                        return Err(RenderError::Size {
                            width: inner.0,
                            height: inner.1,
                        });
                    }
                    // A compound's own canvas is drawn whole, then shrunk;
                    // on a larger target it is drawn larger too, as far as
                    // the target has pixels to show it with.
                    let drawn = grown(*inner, size, scale, limit);
                    let view = blur::scratch(&self.pool, device, drawn);
                    self.draw_into(encoder, &view, drawn, layers, *inner)?;
                    let times = (
                        f64::from(drawn.0) / f64::from(inner.0),
                        f64::from(drawn.1) / f64::from(inner.1),
                    );
                    let fit = |placement: Placement| fit(placement.denser(times));
                    let uploaded = layer::Uploaded {
                        views: [view.clone(), view.clone(), view],
                        size: drawn,
                        yuv: false,
                        tone: cutlass_gpu::YuvTone::NONE,
                        layout: cutlass_gpu::YuvLayout::YUV420,
                        interleaved: false,
                    };
                    if let Some((cover, radius)) = blur {
                        let radius = scaled_radius(*radius, scale.0.min(scale.1));
                        let backdrop = self.blurred(encoder, &uploaded, fit(*cover), radius, size);
                        bound.push(self.layers.bind(
                            &self.pool,
                            device,
                            queue,
                            &backdrop,
                            Placement::canvas(size.0, size.1),
                        ));
                    }
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        fit(*placement),
                    ));
                }
                Layer::Blend { .. } | Layer::Erase(_) | Layer::Matte { .. } => {
                    let (code, inner) = match layer {
                        Layer::Blend {
                            mode,
                            layers: inner,
                        } => (mode.code(), inner),
                        Layer::Erase(inner) => (mix::ERASE, inner),
                        Layer::Matte {
                            layers: inner,
                            luma,
                            invert,
                        } => (mix::matte(*luma, *invert), inner),
                        _ => continue,
                    };
                    // The clip alone, what is below it, then the two mixed;
                    // the mix is the bottom layer from here on.
                    let top = blur::scratch(&self.pool, device, size);
                    self.draw_into(encoder, &top, size, inner, full)?;
                    let below = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &below, &bound);
                    let mixed = blur::scratch(&self.pool, device, size);
                    let Some(mix) = self.mix.ready() else {
                        // Turned off: a blended clip is drawn plainly over
                        // what is below; an erase or matte is left out.
                        if matches!(layer, Layer::Blend { .. }) {
                            bound.push(self.layers.bind(
                                &self.pool,
                                device,
                                queue,
                                &canvas_picture(top, size),
                                Placement::canvas(size.0, size.1),
                            ));
                        }
                        continue;
                    };
                    mix.run(device, queue, encoder, &top, &below, &mixed, code);
                    let uploaded = layer::Uploaded {
                        views: [mixed.clone(), mixed.clone(), mixed],
                        size,
                        yuv: false,
                        tone: cutlass_gpu::YuvTone::NONE,
                        layout: cutlass_gpu::YuvLayout::YUV420,
                        interleaved: false,
                    };
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Transition {
                    kind,
                    t,
                    outgoing,
                    incoming,
                } => {
                    let (outgoing, incoming, size) = self.two_sides(outgoing, incoming, full)?;
                    let mixed = self.blended(encoder, (*kind, *t), outgoing, incoming, size);
                    let placement = fit(Placement::canvas(size.0, size.1));
                    bound.push(
                        self.layers
                            .bind(&self.pool, device, queue, &mixed, placement),
                    );
                }
                Layer::ClipTransition {
                    kind,
                    t,
                    outgoing,
                    incoming,
                } => {
                    // Each side whole on its own canvas, as a compound is,
                    // then the mix is shrunk. On a larger target the sides
                    // are the target's size, as sharp as before the cut.
                    let larger = size.0 > full.0 && size.1 > full.1;
                    let whole = if larger { size } else { full };
                    let mut side = |layers: &[Layer<'_>]| {
                        let view = blur::scratch(&self.pool, device, whole);
                        self.draw_into(encoder, &view, whole, layers, full)?;
                        Ok::<_, RenderError>(canvas_picture(view, whole))
                    };
                    let (outgoing, incoming) = (side(outgoing)?, side(incoming)?);
                    let mixed = self.blended(encoder, (*kind, *t), outgoing, incoming, whole);
                    let placement = Placement::canvas(whole.0, whole.1);
                    let placement = if larger { placement } else { fit(placement) };
                    bound.push(
                        self.layers
                            .bind(&self.pool, device, queue, &mixed, placement),
                    );
                }
                Layer::Crossing {
                    crossing,
                    outgoing,
                    incoming,
                } => {
                    let (outgoing, incoming, size) =
                        self.two_sides(&(*outgoing).into(), &(*incoming).into(), full)?;
                    let canvas = Placement::canvas(size.0, size.1);
                    let uploaded = self.crossed(encoder, &outgoing, &incoming, crossing, size);
                    bound.push(
                        self.layers
                            .bind(&self.pool, device, queue, &uploaded, fit(canvas)),
                    );
                }
                Layer::Vector { scene, placement } => {
                    let inner = (scene.width, scene.height);
                    let limit = device.limits().max_texture_dimension_2d;
                    if inner.0 == 0 || inner.1 == 0 || inner.0 > limit || inner.1 > limit {
                        return Err(RenderError::Size {
                            width: inner.0,
                            height: inner.1,
                        });
                    }
                    let Some(vector) = self.vector.ready() else {
                        continue;
                    };
                    let view = blur::scratch(&self.pool, device, inner);
                    vector.draw(device, queue, encoder, scene, &view)?;
                    let uploaded = layer::Uploaded {
                        views: [view.clone(), view.clone(), view],
                        size: inner,
                        yuv: false,
                        tone: cutlass_gpu::YuvTone::NONE,
                        layout: cutlass_gpu::YuvLayout::YUV420,
                        interleaved: false,
                    };
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        fit(*placement),
                    ));
                }
                Layer::Model { frame, opacity } => {
                    let meshes = match self.model.ready() {
                        Some(Ok(meshes)) => meshes,
                        Some(Err(reason)) => return Err(RenderError::Model(reason.clone())),
                        None => {
                            return Err(RenderError::Model(
                                "drawing 3D models stopped the app before, so it is turned off"
                                    .to_owned(),
                            ));
                        }
                    };
                    let kept = self
                        .models
                        .of(&frame.model, || meshes.upload(device, queue, &frame.model))?;
                    if let Some(copies) = kept.take_copies() {
                        model::watched(device, || self.submit(copies)).map_err(|reason| {
                            self.models.refuse(&frame.model, reason.clone());
                            RenderError::Model(reason)
                        })?;
                    }
                    let room = meshes.rooms.of(
                        device,
                        &|commands| self.submit(commands),
                        frame.light.room,
                    )?;
                    let view = blur::scratch(&self.pool, device, size);
                    meshes.draw(device, queue, encoder, frame, (&kept, &room), (&view, size))?;
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(view, size),
                        Placement {
                            opacity: *opacity,
                            ..Placement::canvas(size.0, size.1)
                        },
                    ));
                }
                Layer::Colour { colour, seed, mask } => {
                    let Some(colours) = self.colours.ready() else {
                        continue;
                    };
                    if colour.is_identity() {
                        continue;
                    }
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let before = mask.map(|_| {
                        let before = blur::scratch(&self.pool, device, size);
                        Self::paint(&self.layers, encoder, &before, &bound);
                        before
                    });
                    let mut result =
                        colours.run(device, queue, encoder, &first, size, colour, *seed);
                    if let (Some(mask), Some(before)) = (mask, before) {
                        let kept = blur::scratch(&self.pool, device, size);
                        let mask = scaled_mask(mask, scale);
                        // Turned off: the masked change is left out.
                        result = match self.keep.ready() {
                            Some(keep) => {
                                keep.run(device, queue, encoder, &before, &result, &kept, &mask)?;
                                kept
                            }
                            None => before,
                        };
                    }
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(result, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Cut(mask) => {
                    let Some(cuts) = self.cuts.ready() else {
                        continue;
                    };
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let kept = blur::scratch(&self.pool, device, size);
                    let mask = scaled_mask(mask, scale);
                    cuts.mask(device, queue, encoder, &first, &kept, &mask)?;
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(kept, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Select(selected) => {
                    let Some(cuts) = self.cuts.ready() else {
                        continue;
                    };
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let kept = blur::scratch(&self.pool, device, size);
                    let frame = scaled_frame(selected.frame, scale);
                    cuts.select(
                        device,
                        queue,
                        encoder,
                        &first,
                        &kept,
                        &Selected { frame, ..*selected },
                    )?;
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(kept, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Edge(field) => {
                    let Some(edges) = self.edges.ready() else {
                        continue;
                    };
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let card = blur::scratch(&self.pool, device, size);
                    edges.draw(device, queue, encoder, &first, &card, &field.scaled(scale));
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(card, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Defocus(field) => {
                    // The blur reaches as far across the smaller canvas.
                    let Some(blurs) = self.blurs.ready() else {
                        continue;
                    };
                    let field = field.scaled(scale);
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let second = blur::scratch(&self.pool, device, size);
                    blurs.defocus(device, queue, encoder, &first, &second, size, field);
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(second, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::MoveBlur(field) => {
                    // Each map read in the smaller canvas's pixels.
                    let Some(blurs) = self.blurs.ready() else {
                        continue;
                    };
                    let field = field.scaled(scale);
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let second = blur::scratch(&self.pool, device, size);
                    blurs.move_blur(device, queue, encoder, (&first, &second), size, &field);
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(second, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Package(pass) => {
                    let Some(packages) = self.packages.ready() else {
                        continue;
                    };
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let painted = blur::scratch(&self.pool, device, size);
                    packages.run(device, queue, encoder, &first, &painted, pass, scale);
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(painted, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Relight(relit) => {
                    let Some(relights) = self.relights.ready() else {
                        continue;
                    };
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let lit = blur::scratch(&self.pool, device, size);
                    relights.run(device, queue, encoder, &first, &lit, size, relit)?;
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(lit, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Retouch(retouch) => {
                    let Some(retouches) = self.retouches.ready() else {
                        continue;
                    };
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let touched = blur::scratch(&self.pool, device, size);
                    retouches.run(device, queue, encoder, &first, &touched, size, retouch);
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(touched, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::BodyEffect {
                    steps,
                    subject,
                    mask,
                } => {
                    let Some(effects) = self.effects.ready() else {
                        continue;
                    };
                    if steps.is_empty() {
                        continue;
                    }
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let before = mask.map(|_| first.clone());
                    // The subject on a canvas of its own, placed as the
                    // clip is on this one.
                    let held = blur::scratch(&self.pool, device, size);
                    self.draw_into(encoder, &held, size, subject, full)?;
                    let mut result =
                        effects.run_with(device, queue, encoder, &first, size, steps, Some(&held));
                    // A masked body effect shows only inside its shape.
                    if let (Some(mask), Some(before)) = (mask, before) {
                        let kept = blur::scratch(&self.pool, device, size);
                        let mask = scaled_mask(mask, scale);
                        // Turned off: the masked change is left out.
                        result = match self.keep.ready() {
                            Some(keep) => {
                                keep.run(device, queue, encoder, &before, &result, &kept, &mask)?;
                                kept
                            }
                            None => before,
                        };
                    }
                    let uploaded = layer::Uploaded {
                        views: [result.clone(), result.clone(), result],
                        size,
                        yuv: false,
                        tone: cutlass_gpu::YuvTone::NONE,
                        layout: cutlass_gpu::YuvLayout::YUV420,
                        interleaved: false,
                    };
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Glass { steps, glass } => {
                    let Some(pass) = self.glass.ready() else {
                        continue;
                    };
                    // What is drawn so far, frosted when the glass is,
                    // read bent inside the shape; as it was outside.
                    let first = blur::scratch(&self.pool, device, size);
                    Self::paint(&self.layers, encoder, &first, &bound);
                    let after = match self.effects.ready() {
                        Some(effects) if !steps.is_empty() => {
                            effects.run(device, queue, encoder, &first, size, steps)
                        }
                        _ => first.clone(),
                    };
                    let kept = blur::scratch(&self.pool, device, size);
                    let frame = scaled_frame(glass.frame, scale);
                    let drawn =
                        pass.run(device, queue, encoder, &first, &after, &kept, glass, frame)?;
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &canvas_picture(if drawn { kept } else { first }, size),
                        Placement::canvas(size.0, size.1),
                    ));
                }
                Layer::Effect(steps, mask) => {
                    let Some(effects) = self.effects.ready() else {
                        continue;
                    };
                    if steps.is_empty() {
                        continue;
                    }
                    // What is drawn so far becomes one picture the steps
                    // run over, and that result is the bottom layer again.
                    // The steps leave their input as it was, so a masked
                    // effect keeps it as the picture outside the mask.
                    // A lone plain picture the canvas's size is read in
                    // place: copying it first would change nothing.
                    let sole = match bound.as_slice() {
                        [only] if self.shortcuts => only
                            .plain
                            .as_ref()
                            .filter(|(_, at)| *at == size)
                            .map(|(view, _)| view.clone()),
                        _ => None,
                    };
                    let first = sole.unwrap_or_else(|| {
                        let first = blur::scratch(&self.pool, device, size);
                        Self::paint(&self.layers, encoder, &first, &bound);
                        first
                    });
                    // The last layer, unmasked, writes the canvas itself:
                    // painting its result there would only copy it.
                    let last = std::ptr::eq(layer, &layers[layers.len() - 1]);
                    if self.shortcuts && last && mask.is_none() {
                        effects.run_into(device, queue, encoder, &first, size, steps, target);
                        return Ok(());
                    }
                    let before = mask.map(|_| first.clone());
                    let mut result = effects.run(device, queue, encoder, &first, size, steps);
                    // A masked effect shows only inside its shape.
                    if let (Some(mask), Some(before)) = (mask, before) {
                        let kept = blur::scratch(&self.pool, device, size);
                        let mask = scaled_mask(mask, scale);
                        // Turned off: the masked change is left out.
                        result = match self.keep.ready() {
                            Some(keep) => {
                                keep.run(device, queue, encoder, &before, &result, &kept, &mask)?;
                                kept
                            }
                            None => before,
                        };
                    }
                    let uploaded = layer::Uploaded {
                        views: [result.clone(), result.clone(), result],
                        size,
                        yuv: false,
                        tone: cutlass_gpu::YuvTone::NONE,
                        layout: cutlass_gpu::YuvLayout::YUV420,
                        interleaved: false,
                    };
                    bound.clear();
                    bound.push(self.layers.bind(
                        &self.pool,
                        device,
                        queue,
                        &uploaded,
                        Placement::canvas(size.0, size.1),
                    ));
                }
            }
        }
        Self::paint(&self.layers, encoder, target, &bound);
        Ok(())
    }

    /// The two pictures of a transition, uploaded, and their size. Both
    /// are full-size pictures: they are mixed at their own size, then
    /// shrunk onto the canvas.
    fn two_sides(
        &self,
        outgoing: &Pixels<'_>,
        incoming: &Pixels<'_>,
        full: (u32, u32),
    ) -> Result<(layer::Uploaded, layer::Uploaded, (u32, u32)), RenderError> {
        let whole = outgoing.size();
        for side in [outgoing, incoming] {
            if side.size() != whole || whole != full {
                return Err(RenderError::Size {
                    width: side.size().0,
                    height: side.size().1,
                });
            }
        }
        let outgoing =
            layer::Pipelines::upload_pixels(&self.pool, &self.device, &self.queue, outgoing)?;
        let incoming =
            layer::Pipelines::upload_pixels(&self.pool, &self.device, &self.queue, incoming)?;
        Ok((outgoing, incoming, whole))
    }

    /// Moment `t` of a built-in transition as a picture the size of its two
    /// sides.
    fn blended(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        (kind, t): (cutlass_effects::TransitionKind, f32),
        mut outgoing: layer::Uploaded,
        mut incoming: layer::Uploaded,
        size: (u32, u32),
    ) -> layer::Uploaded {
        let (device, queue) = (&self.device, &self.queue);
        if let Some(recipe) = kind.recipe() {
            return self.crossed(encoder, &outgoing, &incoming, &recipe.at(t), size);
        }
        let canvas = Placement::canvas(size.0, size.1);
        let radius = cutlass_effects::transition_blur_radius(size.0, size.1, t);
        if kind == cutlass_effects::TransitionKind::Blur && radius > 0 {
            outgoing = self.blurred(encoder, &outgoing, canvas, radius, size);
            incoming = self.blurred(encoder, &incoming, canvas, radius, size);
        }
        let Some(transition) = self.transition.ready() else {
            // Turned off: a plain cut halfway through.
            return if t < 0.5 { outgoing } else { incoming };
        };
        let mixed = blur::scratch(&self.pool, device, size);
        transition.run(
            device,
            queue,
            encoder,
            &outgoing.views[0],
            &incoming.views[0],
            &mixed,
            (kind, t, size),
        );
        canvas_picture(mixed, size)
    }

    /// One moment of a transition recipe as a picture: each side through
    /// its own steps, then the swap.
    fn crossed(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        outgoing: &layer::Uploaded,
        incoming: &layer::Uploaded,
        crossing: &cutlass_effects::Crossing,
        size: (u32, u32),
    ) -> layer::Uploaded {
        let (device, queue) = (&self.device, &self.queue);
        let canvas = Placement::canvas(size.0, size.1);
        let (Some(effects), Some(cross)) = (self.effects.ready(), self.cross.ready()) else {
            // Turned off: a plain cut to the incoming side.
            let shown = blur::scratch(&self.pool, device, size);
            let bound = [self
                .layers
                .bind(&self.pool, device, queue, incoming, canvas)];
            Self::paint(&self.layers, encoder, &shown, &bound);
            return canvas_picture(shown, size);
        };
        let mut sides = Vec::with_capacity(2);
        for (side, steps) in [
            (outgoing, &crossing.outgoing),
            (incoming, &crossing.incoming),
        ] {
            let first = blur::scratch(&self.pool, device, size);
            let bound = [self.layers.bind(&self.pool, device, queue, side, canvas)];
            Self::paint(&self.layers, encoder, &first, &bound);
            sides.push(effects.run(device, queue, encoder, &first, size, steps));
        }
        let mixed = blur::scratch(&self.pool, device, size);
        cross.run(
            device, queue, encoder, &sides[0], &sides[1], &mixed, crossing, size,
        );
        layer::Uploaded {
            views: [mixed.clone(), mixed.clone(), mixed],
            size,
            yuv: false,
            tone: cutlass_gpu::YuvTone::NONE,
            layout: cutlass_gpu::YuvLayout::YUV420,
            interleaved: false,
        }
    }

    /// Clear `target` and draw `bound` into it in one pass.
    fn paint(
        layers: &layer::Pipelines,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        bound: &[layer::Bound],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cutlass-render layers"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for layer in bound {
            layers.draw(&mut pass, layer);
        }
    }

    /// Draw `uploaded` through `cover` into a canvas-sized texture and blur
    /// it, ahead of the frame's own pass.
    fn blurred(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        uploaded: &layer::Uploaded,
        cover: Placement,
        radius: u32,
        size: (u32, u32),
    ) -> layer::Uploaded {
        let (device, queue) = (&self.device, &self.queue);
        let first = blur::scratch(&self.pool, device, size);
        let second = blur::scratch(&self.pool, device, size);
        let covered = self.layers.bind(&self.pool, device, queue, uploaded, cover);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cutlass-render cover"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &first,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.layers.draw(&mut pass, &covered);
        }
        // Turned off: the backdrop is drawn sharp.
        if let Some(blurs) = self.blurs.ready() {
            blurs.run(device, queue, encoder, &first, &second, size, radius);
        }
        layer::Uploaded {
            views: [first.clone(), first.clone(), first],
            size,
            yuv: false,
            tone: cutlass_gpu::YuvTone::NONE,
            layout: cutlass_gpu::YuvLayout::YUV420,
            interleaved: false,
        }
    }

    /// The canvas as premultiplied RGBA bytes, row by row with no padding.
    pub fn read(&self, canvas: &Canvas) -> Result<Vec<u8>, RenderError> {
        let mut bytes = Vec::new();
        self.read_into(canvas, &mut bytes)?;
        Ok(bytes)
    }

    /// `canvas` as [`Renderer::read`] gives it, in `bytes`, in place of
    /// what that held. A caller that reads picture after picture hands the
    /// same `bytes` back, and no block the size of a picture is taken from
    /// the system for each one.
    ///
    /// # Errors
    /// When the GPU refuses or fails the copy or the buffer cannot be
    /// mapped; `bytes` then holds nothing of use.
    pub fn read_into(&self, canvas: &Canvas, bytes: &mut Vec<u8>) -> Result<(), RenderError> {
        self.watched(|| canvas.read_into(&self.device, &|commands| self.submit(commands), bytes))
    }

    /// Whether [`Renderer::read_nv12_into`] reads a canvas of `width` by
    /// `height`: both are even, as the chroma of NV12 needs, a picture
    /// half as tall again is one this device draws, and the pass is built.
    /// Asking builds it, the first time.
    #[must_use]
    pub fn reads_nv12(&self, width: u32, height: u32) -> bool {
        nv12::drawn_size(&self.device, width, height).is_some() && self.nv12.ready().is_some()
    }

    /// `canvas` as NV12 in `bytes`, in place of what that held: its rows
    /// with one byte of luma a pixel, then half as many rows of Cb and Cr
    /// by turns, a pair for every 2 by 2 block, with no padding. Every
    /// byte is the one the CPU gives converting the RGBA of
    /// [`Renderer::read`] (BT.709 in limited range, the alpha left out),
    /// but the picture is converted on the GPU and what is copied off it
    /// is three eighths as long.
    ///
    /// # Errors
    /// When [`Renderer::reads_nv12`] is false of the canvas's size, the
    /// GPU refuses or fails the pass or the copy, or the buffer cannot be
    /// mapped; `bytes` then holds nothing of use.
    pub fn read_nv12_into(&self, canvas: &Canvas, bytes: &mut Vec<u8>) -> Result<(), RenderError> {
        let Some(pass) = self.nv12.ready() else {
            return Err(RenderError::Readback(
                "the NV12 pass is turned off".to_owned(),
            ));
        };
        self.watched(|| {
            canvas.read_nv12_into(&self.device, pass, &|commands| self.submit(commands), bytes)
        })
    }

    /// Every one of `canvases` as [`Renderer::read`] gives it, copied in one
    /// pass and read after a single wait for the GPU.
    ///
    /// # Errors
    /// When the GPU fails a copy or a buffer cannot be mapped.
    pub fn read_all(&self, canvases: &[&Canvas]) -> Result<Vec<Vec<u8>>, RenderError> {
        self.watched(|| target::read_all(&self.device, &|commands| self.submit(commands), canvases))
    }

    /// Run `work` and give what the GPU refused in it as an error. Nobody
    /// would hear of it otherwise: wgpu hands it to the device's handler,
    /// which ends the program or logs it, and an export would go on with a
    /// broken picture. So it is with an effect whose shader the driver
    /// refused when it was built, which a draw that waits is drawn without.
    pub(crate) fn watched<T>(
        &self,
        work: impl FnOnce() -> Result<T, RenderError>,
    ) -> Result<T, RenderError> {
        let scopes = [
            wgpu::ErrorFilter::Validation,
            wgpu::ErrorFilter::OutOfMemory,
            wgpu::ErrorFilter::Internal,
        ]
        .map(|filter| self.device.push_error_scope(filter));
        let before = ahead::refusals();
        let done = work();
        let mut refused = None;
        for scope in scopes.into_iter().rev() {
            refused = pollster::block_on(scope.pop()).or(refused);
        }
        match refused {
            Some(error) => Err(RenderError::Refused(error.to_string())),
            None => match ahead::refused_since(before) {
                Some(reason) => Err(RenderError::Refused(reason)),
                None => done,
            },
        }
    }

    /// Hold the frame lock: one frame draws at a time.
    fn frame(&self) -> std::sync::MutexGuard<'_, ()> {
        self.framing
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Send `commands` to the GPU, never while a view is being set up.
    pub(crate) fn submit(&self, commands: wgpu::CommandBuffer) {
        let _held = self
            .submitting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.queue.submit([commands]);
    }

    /// Set `surface` up as `config` says, for this renderer's device to
    /// draw into. Work this renderer sends from other threads waits
    /// meanwhile: wgpu refuses the set-up, as a validation error, when work
    /// arrives while it waits for the GPU to go idle.
    pub fn configure(&self, surface: &wgpu::Surface<'_>, config: &wgpu::SurfaceConfiguration) {
        let _held = self
            .submitting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        surface.configure(&self.device, config);
    }

    /// Whether a frame with `model` draws without sending the model to the
    /// GPU first, which for a large one takes many frames' time: packing
    /// its points alone is a tenth of a second. If not, it is sent now on a
    /// thread of its own, and this says so once it is there. Also `true`
    /// for a model the GPU refused, since the frame says why.
    ///
    /// Ask before each frame that draws the model, or will soon: what was
    /// asked for is kept until that frame.
    #[must_use]
    pub fn model_ready(
        self: &std::sync::Arc<Self>,
        model: &std::sync::Arc<cutlass_glb::Model>,
    ) -> bool {
        if self.model.settled() && !matches!(self.model.ready(), Some(Ok(_))) {
            return true;
        }
        let ready = match self.models.stand(model) {
            model_store::Stand::Ready => return true,
            model_store::Stand::Coming => return false,
            model_store::Stand::Wanted(ready) => ready,
        };
        let mut sending = Sending {
            renderer: std::sync::Arc::clone(self),
            model: Some(std::sync::Arc::clone(model)),
            kept: None,
        };
        let started = std::thread::Builder::new()
            .name("cutlass-gpu-model".to_owned())
            .spawn(move || sending.send());
        // With no thread the frame sends it itself.
        ready || started.is_err()
    }

    /// Whether [`Self::model_ready`] is having `model` sent to the GPU.
    #[must_use]
    pub fn model_coming(&self, model: &std::sync::Arc<cutlass_glb::Model>) -> bool {
        self.models.coming(model)
    }

    /// Give back what is kept from one frame to the next, and what is kept
    /// of 3D models nobody holds any more: for when no frame follows, as
    /// when a project is closed. The next frame makes what it needs again.
    pub fn rest(&self) {
        let _frame = self.frame();
        self.pool.clear();
        self.models.let_go();
    }

    /// Bytes of the working textures kept from the last frame for the
    /// next: the pictures its layers, effects and blurs drew into.
    /// Canvases are the caller's and are not counted.
    #[must_use]
    pub fn texture_bytes(&self) -> u64 {
        self.pool.texture_bytes()
    }

    /// Bytes of the buffers and textures kept for the 3D models drawn
    /// lately. A model's go at the end of the first frame drawn after the
    /// last [`std::sync::Arc`] of it is dropped, or at [`Self::rest`].
    #[must_use]
    pub fn model_bytes(&self) -> u64 {
        self.models.bytes()
    }
}

/// One model on its way to the GPU. Dropped, however its thread ends, it
/// says what came of that.
struct Sending {
    renderer: std::sync::Arc<Renderer>,
    model: Option<std::sync::Arc<cutlass_glb::Model>>,
    kept: Option<Result<model_store::Kept, RenderError>>,
}

impl Sending {
    fn send(&mut self) {
        let Renderer { device, queue, .. } = &*self.renderer;
        // That there are no pipelines is for the frame to say.
        if let (Some(Ok(meshes)), Some(model)) = (self.renderer.model.ready(), &self.model) {
            // One at a time: each takes as much memory again as it goes.
            let _turn = self.renderer.sending.lock();
            self.kept = Some(meshes.upload(device, queue, model));
        }
    }
}

impl Drop for Sending {
    fn drop(&mut self) {
        if let Some(model) = self.model.take() {
            self.renderer.models.arrived(model, self.kept.take());
        }
    }
}

/// `placement`, laid out on a full-size canvas, for a canvas `scale` times
/// that size each way: a target pixel centre at `p` is the canvas point
/// `p / scale`.
fn shrunk(placement: Placement, scale: (f64, f64)) -> Placement {
    if scale == (1.0, 1.0) {
        return placement;
    }
    Placement {
        to_picture: placement.to_picture.for_canvas_scale(scale),
        ..placement
    }
}

/// `masks`, laid out on a full-size canvas, for a canvas `scale` times
/// that size each way: a target pixel centre at `p` is the canvas point
/// `p / scale`.
fn scaled_mask(
    masks: &cutlass_effects::CanvasMasks,
    scale: (f64, f64),
) -> cutlass_effects::CanvasMasks {
    cutlass_effects::CanvasMasks {
        frame: scaled_frame(masks.frame, scale),
        masks: masks.masks.clone(),
        aspect: masks.aspect,
    }
}

/// `frame`, from full-size canvas pixels to a layer's own frame, from the
/// pixels of a canvas `scale` times that size each way.
fn scaled_frame(
    frame: cutlass_effects::MaskFrame,
    scale: (f64, f64),
) -> cutlass_effects::MaskFrame {
    let (sx, sy) = scale;
    if sx == 1.0 && sy == 1.0 {
        return frame;
    }
    #[allow(clippy::cast_possible_truncation)]
    cutlass_effects::scaled_frame(frame, sx as f32, sy as f32)
}

/// A canvas-sized texture as a picture the layer pass draws.
fn canvas_picture(view: wgpu::TextureView, size: (u32, u32)) -> layer::Uploaded {
    layer::Uploaded {
        views: [view.clone(), view.clone(), view],
        size,
        yuv: false,
        tone: cutlass_gpu::YuvTone::NONE,
        layout: cutlass_gpu::YuvLayout::YUV420,
        interleaved: false,
    }
}

/// The size a canvas `inner` is drawn at on a target `size` that is `scale`
/// times its own full canvas, on a GPU whose textures reach `limit`.
fn grown(inner: (u32, u32), size: (u32, u32), scale: (f64, f64), limit: u32) -> (u32, u32) {
    let shown = (f64::from(size.0), f64::from(size.1));
    let times = cutlass_gpu::grown_by(scale.0.min(scale.1), shown, inner);
    if times <= 1.0 {
        return inner;
    }
    let most = f64::from(limit) / f64::from(inner.0.max(inner.1));
    preview_size(inner, times.min(most))
}

/// A blur `radius` in full-canvas pixels on a canvas `scale` times the size.
fn scaled_radius(radius: u32, scale: f64) -> u32 {
    if radius == 0 || scale == 1.0 {
        return radius;
    }
    ((f64::from(radius) * scale).round() as u32).max(1)
}

/// A `size` canvas drawn at `scale` of its size, at least a pixel each way.
#[must_use]
pub fn preview_size(size: (u32, u32), scale: f64) -> (u32, u32) {
    let side = |value: u32| ((f64::from(value) * scale).round() as u32).max(1);
    (side(size.0), side(size.1))
}

/// Whether an adapter runs what the renderer draws with. The blur, among
/// others, is a compute pass writing a storage texture; OpenGL ES 3.0, which
/// some Android emulators give, has neither, and wgpu would refuse the first
/// pipeline with a panic rather than an error.
fn able(flags: wgpu::DownlevelFlags, limits: &wgpu::Limits) -> Result<(), RenderError> {
    if !flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        || limits.max_storage_textures_per_shader_stage == 0
    {
        return Err(RenderError::NoDevice(
            "the GPU runs no compute shaders".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Affine, Layer, Placement, Planes, Projective, Renderer, Rgba};

    #[test]
    fn a_gpu_without_compute_is_refused_before_a_pipeline_is_made() {
        let full = wgpu::DownlevelFlags::all();
        assert!(super::able(full, &wgpu::Limits::default()).is_ok());
        let no_compute = full - wgpu::DownlevelFlags::COMPUTE_SHADERS;
        assert!(super::able(no_compute, &wgpu::Limits::default()).is_err());
        let gles3 = wgpu::Limits::downlevel_webgl2_defaults();
        assert!(super::able(full, &gles3).is_err(), "no storage textures");
    }

    fn renderer() -> Option<Renderer> {
        let renderer = Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    fn close(got: &[u8], expected: &[u8], tolerance: u8) {
        assert_eq!(got.len(), expected.len());
        for (index, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!(a.abs_diff(*b) <= tolerance, "byte {index}: {a} vs {b}");
        }
    }

    #[test]
    fn a_canvas_sized_layer_comes_back_unchanged() {
        let Some(renderer) = renderer() else { return };
        let bytes: Vec<u8> = (0..3 * 2 * 4).map(|value| (value * 10) as u8).collect();
        let premultiplied: Vec<u8> = bytes
            .chunks(4)
            .flat_map(|px| [px[0].min(px[3]), px[1].min(px[3]), px[2].min(px[3]), px[3]])
            .collect();
        let canvas = renderer.canvas(3, 2).unwrap();
        let layer = Rgba {
            width: 3,
            height: 2,
            bytes: &premultiplied,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, Placement::canvas(3, 2))])
            .unwrap();
        assert_eq!(renderer.read(&canvas).unwrap(), premultiplied);
    }

    #[test]
    fn a_canvas_is_read_into_the_memory_it_is_handed() {
        let Some(renderer) = renderer() else { return };
        // A row of 70 pixels is padded in the buffer it is read back
        // through, and one of 64 is not.
        for width in [70_u32, 64] {
            let height = 3;
            let len = (width * height * 4) as usize;
            let pixels: Vec<u8> = (0..len)
                .map(|at| if at % 4 == 3 { 255 } else { (at % 251) as u8 })
                .collect();
            let canvas = renderer.canvas(width, height).unwrap();
            let layer = Rgba {
                width,
                height,
                bytes: &pixels,
            };
            renderer
                .draw(
                    &canvas,
                    &[Layer::Rgba(layer, Placement::canvas(width, height))],
                )
                .unwrap();
            let read = renderer.read(&canvas).unwrap();
            assert!(read == pixels, "{width} wide");

            // Memory that held a longer picture is used again.
            let mut bytes = vec![7_u8; len + 100];
            let (memory, capacity) = (bytes.as_ptr(), bytes.capacity());
            renderer.read_into(&canvas, &mut bytes).unwrap();
            assert!(bytes == read, "the picture, and nothing of the one before");
            assert_eq!((bytes.as_ptr(), bytes.capacity()), (memory, capacity));

            // Too little is made enough.
            let mut small = vec![7_u8; 5];
            renderer.read_into(&canvas, &mut small).unwrap();
            assert!(small == read);
        }
    }

    /// A `width` by `height` picture for the NV12 tests: one grey, the
    /// corners of the colour cube in stripes, or noise, premultiplied.
    fn nv12_picture(width: u32, height: u32, kind: u32) -> Vec<u8> {
        let mut state = 0x9E37_79B9_u32 ^ (width * 31 + height * 17 + kind);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as u8
        };
        (0..width * height)
            .flat_map(|at| match kind {
                // Black, white and the greys that round each way.
                0..=3 => [[0, 0, 0, 255], [255; 4], [127, 127, 127, 255], [128; 4]][kind as usize],
                // The corners of the colour cube, where chroma is at its
                // ends, a column each.
                4 => {
                    let corner = at % width % 8;
                    let of = |bit: u32| if corner & bit == 0 { 0 } else { 255 };
                    [of(1), of(2), of(4), 255]
                }
                _ => {
                    let alpha = if kind == 5 { 255 } else { next() };
                    [
                        next().min(alpha),
                        next().min(alpha),
                        next().min(alpha),
                        alpha,
                    ]
                }
            })
            .collect()
    }

    #[test]
    fn a_canvas_read_as_nv12_is_the_cpu_conversion_of_its_rgba() {
        let Some(renderer) = renderer() else { return };
        // A row of 256 bytes is not padded in the buffer it is read back
        // through and the others are; 130 and 258 are an odd count of
        // chroma pairs.
        for (width, height) in [(2_u32, 2_u32), (6, 4), (256, 6), (130, 74), (258, 38)] {
            assert!(renderer.reads_nv12(width, height));
            let canvas = renderer.canvas(width, height).unwrap();
            for kind in 0..8 {
                let pixels = nv12_picture(width, height, kind);
                let layer = Rgba {
                    width,
                    height,
                    bytes: &pixels,
                };
                renderer
                    .draw(
                        &canvas,
                        &[Layer::Rgba(layer, Placement::canvas(width, height))],
                    )
                    .unwrap();
                let rgba = renderer.read(&canvas).unwrap();
                assert!(rgba == pixels, "{width} by {height}, picture {kind}");
                let converted = cutlass_color::nv12::from_rgba(width, height, &rgba).unwrap();
                // The picture before is in the memory handed over, and
                // nothing of it is left.
                let mut nv12 = vec![7_u8; converted.len() + 100];
                let (memory, capacity) = (nv12.as_ptr(), nv12.capacity());
                renderer.read_nv12_into(&canvas, &mut nv12).unwrap();
                let differ = nv12.iter().zip(&converted).filter(|(a, b)| a != b).count();
                assert!(
                    nv12.len() == converted.len() && differ == 0,
                    "{width} by {height}, picture {kind}: {differ} bytes differ, {} long for {}",
                    nv12.len(),
                    converted.len()
                );
                assert_eq!((nv12.as_ptr(), nv12.capacity()), (memory, capacity));
            }
            // The canvas reads as RGBA as before, after it was read as NV12.
            let last = nv12_picture(width, height, 7);
            assert!(renderer.read(&canvas).unwrap() == last);
        }
    }

    #[test]
    fn a_canvas_with_an_odd_edge_or_too_tall_is_not_read_as_nv12() {
        let Some(renderer) = renderer() else { return };
        let limit = renderer.device().limits().max_texture_dimension_2d;
        // Half as tall again as the tallest even canvas the device draws
        // is past its textures.
        let tall = limit - limit % 2;
        for (width, height) in [(3_u32, 2_u32), (2, 3), (5, 5), (2, tall)] {
            assert!(!renderer.reads_nv12(width, height), "{width} by {height}");
        }
        assert!(renderer.reads_nv12(2, tall / 3 * 2 - tall / 3 * 2 % 2));
        let canvas = renderer.canvas(3, 2).unwrap();
        renderer.draw(&canvas, &[]).unwrap();
        let mut bytes = Vec::new();
        assert!(matches!(
            renderer.read_nv12_into(&canvas, &mut bytes),
            Err(crate::RenderError::Size {
                width: 3,
                height: 2
            })
        ));
        // The canvas still reads as RGBA.
        assert_eq!(renderer.read(&canvas).unwrap().len(), 3 * 2 * 4);
    }

    /// Two YUV layers and one RGBA layer over a 4x2 canvas.
    fn three_layers<'a>(rgba: &'a [u8], yuv: &'a [u8]) -> Vec<Layer<'a>> {
        let planes = Planes::packed(4, 2, yuv).unwrap();
        vec![
            Layer::Yuv(planes, Placement::canvas(4, 2)),
            Layer::Yuv(planes, Placement::canvas(4, 2)),
            Layer::Rgba(
                Rgba {
                    width: 4,
                    height: 2,
                    bytes: rgba,
                },
                Placement::canvas(4, 2),
            ),
        ]
    }

    /// Playing the same layers creates no texture, buffer or bind group
    /// after the first frame, and each frame still shows its own pixels.
    #[test]
    fn a_frame_like_the_last_creates_nothing_and_shows_its_own_pixels() {
        let Some(renderer) = renderer() else { return };
        let canvas = renderer.canvas(4, 2).unwrap();
        let yuv = [16u8; 4 * 2 + 2 * 2];
        let red: Vec<u8> = [255, 0, 0, 255].repeat(8);
        let blue: Vec<u8> = [0, 0, 255, 255].repeat(8);
        renderer.draw(&canvas, &three_layers(&red, &yuv)).unwrap();
        assert_eq!(renderer.read(&canvas).unwrap(), red);
        let first = renderer.pool.created();
        assert!(first > 0);
        for (frame, colour) in [&blue, &red, &blue].into_iter().enumerate() {
            renderer.draw(&canvas, &three_layers(colour, &yuv)).unwrap();
            assert_eq!(renderer.read(&canvas).unwrap(), *colour, "frame {frame}");
            assert_eq!(renderer.pool.created(), first, "frame {frame} created");
        }
        // Another size needs its own texture; the one before is not taken.
        let small = [0u8, 255, 0, 255];
        let one = renderer.canvas(1, 1).unwrap();
        let layer = Rgba {
            width: 1,
            height: 1,
            bytes: &small,
        };
        renderer
            .draw(&one, &[Layer::Rgba(layer, Placement::canvas(1, 1))])
            .unwrap();
        assert_eq!(renderer.read(&one).unwrap(), small);
        assert!(renderer.pool.created() > first);
    }

    /// A picture drawn in two places of a frame, one of them in a compound,
    /// is uploaded once; another of the same size is not taken for it.
    #[test]
    fn a_picture_drawn_twice_in_a_frame_is_uploaded_once() {
        let Some(renderer) = renderer() else { return };
        let canvas = renderer.canvas(4, 4).unwrap();
        let fill = |pixel: [u8; 4]| pixel.repeat(64 * 64);
        let (red, blue) = (fill([255, 0, 0, 255]), fill([0, 0, 255, 255]));
        fn picture(bytes: &[u8]) -> Layer<'_> {
            let picture = Rgba {
                width: 64,
                height: 64,
                bytes,
            };
            Layer::Rgba(picture, Placement::canvas(4, 4))
        }
        fn nested(bytes: &[u8]) -> Layer<'_> {
            Layer::Nested {
                layers: vec![picture(bytes)],
                size: (4, 4),
                placement: Placement::canvas(4, 4),
                blur: None,
            }
        }
        let drawn = |layers: &[Layer<'_>]| {
            renderer.draw(&canvas, layers).unwrap();
            (
                renderer.texture_bytes(),
                renderer.read(&canvas).unwrap()[..4].to_vec(),
            )
        };
        let (same, top) = drawn(&[picture(&red), nested(&red)]);
        assert_eq!(top, [255, 0, 0, 255]);
        let (other, top) = drawn(&[picture(&red), nested(&blue)]);
        assert_eq!(top, [0, 0, 255, 255]);
        assert_eq!(other - same, 64 * 64 * 4);
        // The next frame takes no picture for one of the last frame's.
        let mut reused = red;
        drawn(&[picture(&reused)]);
        reused.copy_from_slice(&fill([0, 255, 0, 255]));
        assert_eq!(drawn(&[picture(&reused)]).1, [0, 255, 0, 255]);
    }

    /// The working textures a frame used are counted, kept at that, and
    /// let go when a frame no longer needs them.
    #[test]
    fn texture_bytes_count_the_last_frames_textures() {
        let Some(renderer) = renderer() else { return };
        assert_eq!(renderer.texture_bytes(), 0);
        let (width, height) = (8u32, 4u32);
        let canvas = renderer.canvas(width, height).unwrap();
        let red: Vec<u8> = [255, 0, 0, 255].repeat((width * height) as usize);
        let picture = Rgba {
            width,
            height,
            bytes: &red,
        };
        let plain = [Layer::Rgba(picture, Placement::canvas(width, height))];
        renderer.draw(&canvas, &plain).unwrap();
        let alone = renderer.texture_bytes();
        // The picture's own upload, at least.
        assert!(alone >= u64::from(width * height * 4), "{alone}");

        let invert = [cutlass_effects::Step::new(
            cutlass_effects::Block::Invert,
            [0.0; cutlass_effects::MAX_VALUES],
        )];
        let with_effect = [
            Layer::Rgba(picture, Placement::canvas(width, height)),
            Layer::Effect(&invert, None),
        ];
        renderer.draw(&canvas, &with_effect).unwrap();
        let effect = renderer.texture_bytes();
        // Two working pictures for the effect's steps.
        assert!(
            effect >= alone + 2 * u64::from(width * height * 4),
            "{effect} vs {alone}"
        );
        renderer.draw(&canvas, &with_effect).unwrap();
        assert_eq!(renderer.texture_bytes(), effect, "a frame like the last");
        renderer.draw(&canvas, &plain).unwrap();
        assert_eq!(renderer.texture_bytes(), alone, "the effect's are let go");
    }

    /// A noisy picture drawn 1.25 times its size, as fog often is: its
    /// noise must not swell and fade every five canvas pixels, as
    /// bilinear weights make it, and each pixel is the cubic B-spline of
    /// the sixteen around it.
    #[test]
    fn an_enlarged_noisy_picture_keeps_its_noise_even() {
        let Some(renderer) = renderer() else { return };
        let (side, canvas_side) = (64_u32, 80_u32);
        let mut seed = 7_u32;
        let grey: Vec<u8> = (0..side * side)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (64 + (seed >> 24) / 2) as u8
            })
            .collect();
        let bytes: Vec<u8> = grey.iter().flat_map(|&g| [g, g, g, 255]).collect();
        let canvas = renderer.canvas(canvas_side, canvas_side).unwrap();
        let placement = Placement {
            to_picture: Affine([0.8, 0.0, 0.0, 0.0, 0.8, 0.0]).into(),
            picture: (side, side),
            to_oriented: Affine::IDENTITY,
            oriented: (side, side),
            to_texture: Affine::IDENTITY,
            opacity: 1.0,
        };
        let layer = Rgba {
            width: side,
            height: side,
            bytes: &bytes,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, placement)])
            .unwrap();
        let drawn = renderer.read(&canvas).unwrap();
        let at = |x: u32, y: u32| f64::from(drawn[4 * (y * canvas_side + x) as usize]);
        // The spread of the noise in each column of the five-pixel repeat.
        let mut spread = [0.0_f64; 5];
        for (phase, slot) in spread.iter_mut().enumerate() {
            let values: Vec<f64> = (4..canvas_side - 4)
                .flat_map(|y| {
                    (4..canvas_side - 4)
                        .filter(move |x| *x as usize % 5 == phase)
                        .map(move |x| (x, y))
                })
                .map(|(x, y)| at(x, y))
                .collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            *slot = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        }
        let (low, high) = spread.iter().fold((f64::MAX, 0.0_f64), |(low, high), v| {
            (low.min(*v), high.max(*v))
        });
        assert!(low / high > 0.8, "the noise swells and fades: {spread:?}");
        // A few pixels against the B-spline worked out here.
        let weights = |f: f64| {
            let (f2, f3) = (f * f, f * f * f);
            [
                (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0,
                (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0,
                (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0,
                f3 / 6.0,
            ]
        };
        for (x, y) in [(20_u32, 33_u32), (41, 17), (57, 58)] {
            let (u, v) = (
                (f64::from(x) + 0.5) * 0.8 - 0.5,
                (f64::from(y) + 0.5) * 0.8 - 0.5,
            );
            let (bx, by) = (u.floor(), v.floor());
            let (wx, wy) = (weights(u - bx), weights(v - by));
            let mut expected = 0.0;
            for (j, wj) in wy.iter().enumerate() {
                for (i, wi) in wx.iter().enumerate() {
                    let (sx, sy) = (bx as i64 - 1 + i as i64, by as i64 - 1 + j as i64);
                    expected += f64::from(grey[(sy * i64::from(side) + sx) as usize]) * wi * wj;
                }
            }
            assert!(
                (at(x, y) - expected).abs() <= 1.0,
                "({x}, {y}): {} vs {expected}",
                at(x, y)
            );
        }
    }

    /// A card turned 60 degrees about its middle column, seen from 80
    /// pixels away, as a projective canvas-to-picture map.
    fn turned_card(side: f64) -> Projective {
        let (cos, sin, f, cx) = (0.5_f64, 3.0_f64.sqrt() / 2.0, 80.0, side / 2.0);
        Projective([
            f - cx * sin,
            0.0,
            cx * f * cos + cx * cx * sin - cx * f,
            0.0,
            f * cos,
            0.0,
            -sin,
            0.0,
            f * cos + cx * sin,
        ])
    }

    /// A card seen at an angle is drawn where the projective map puts it:
    /// each canvas pixel is the picture at that pixel's divided point. A
    /// gradient picture is linear, which bilinear and B-spline reads both
    /// reproduce, so the expected pixel is the gradient at that point.
    #[test]
    fn a_card_seen_at_an_angle_is_read_through_the_divide() {
        let Some(renderer) = renderer() else { return };
        let side = 64_u32;
        let bytes: Vec<u8> = (0..side * side)
            .flat_map(|i| {
                let (x, y) = (i % side, i / side);
                [(x * 4) as u8, (y * 4) as u8, 128, 255]
            })
            .collect();
        let map = turned_card(f64::from(side));
        let placement = Placement {
            to_picture: map,
            picture: (side, side),
            to_oriented: Affine::IDENTITY,
            oriented: (side, side),
            to_texture: Affine::IDENTITY,
            opacity: 1.0,
        };
        let canvas = renderer.canvas(side, side).unwrap();
        let layer = Rgba {
            width: side,
            height: side,
            bytes: &bytes,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, placement)])
            .unwrap();
        let drawn = renderer.read(&canvas).unwrap();
        let (mut inside, mut clear) = (0, 0);
        for y in 0..side {
            for x in 0..side {
                let at = 4 * (y * side + x) as usize;
                let got = &drawn[at..at + 4];
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                let point = map.apply(px, py);
                let Some((u, v)) = point.filter(|&(u, v)| {
                    (0.0..f64::from(side)).contains(&u) && (0.0..f64::from(side)).contains(&v)
                }) else {
                    assert_eq!(got, [0, 0, 0, 0], "{x} {y} is off the card");
                    clear += 1;
                    continue;
                };
                // Pixel centres hold 4 i; the edge pixel repeats past them.
                let last = f64::from(side - 1);
                let red = 4.0 * (u - 0.5).clamp(0.0, last);
                let green = 4.0 * (v - 0.5).clamp(0.0, last);
                let near = |value: u8, expected: f64| (f64::from(value) - expected).abs() <= 1.5;
                assert!(
                    near(got[0], red) && near(got[1], green),
                    "{x} {y}: {got:?} vs {red} {green}"
                );
                assert_eq!((got[2], got[3]), (128, 255), "{x} {y}");
                inside += 1;
            }
        }
        // The near half is drawn wider than the far half, and some of the
        // canvas is past the card.
        assert!(inside > 1_000 && clear > 300, "{inside} {clear}");
    }

    /// A point at or behind the camera's plane has no picture point, even
    /// where the divided point lands on the picture: the map that is the
    /// identity with every row negated draws nothing.
    #[test]
    fn nothing_behind_the_camera_is_drawn() {
        let Some(renderer) = renderer() else { return };
        let bytes = vec![255_u8; 8 * 8 * 4];
        let placement = Placement {
            to_picture: Projective([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]),
            ..Placement::canvas(8, 8)
        };
        let canvas = renderer.canvas(8, 8).unwrap();
        let layer = Rgba {
            width: 8,
            height: 8,
            bytes: &bytes,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, placement)])
            .unwrap();
        assert!(
            renderer
                .read(&canvas)
                .unwrap()
                .iter()
                .all(|&byte| byte == 0)
        );
    }

    /// Drawn to a canvas half the size, a card at an angle covers the same
    /// share of it.
    #[test]
    fn a_card_at_an_angle_shrinks_with_the_canvas() {
        let Some(renderer) = renderer() else { return };
        let side = 64_u32;
        let bytes = vec![255_u8; (side * side * 4) as usize];
        let placement = Placement {
            to_picture: turned_card(f64::from(side)),
            ..Placement::canvas(side, side)
        };
        let small = super::shrunk(placement, (0.5, 0.5));
        let canvas = renderer.canvas(side / 2, side / 2).unwrap();
        let layer = Rgba {
            width: side,
            height: side,
            bytes: &bytes,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, small)])
            .unwrap();
        let drawn = renderer.read(&canvas).unwrap();
        for y in 0..side / 2 {
            for x in 0..side / 2 {
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                let on = placement
                    .to_picture
                    .apply(px * 2.0, py * 2.0)
                    .is_some_and(|(u, v)| (0.0..64.0).contains(&u) && (0.0..64.0).contains(&v));
                let alpha = drawn[4 * (y * side / 2 + x) as usize + 3];
                assert_eq!(alpha == 255, on, "{x} {y}: {alpha}");
            }
        }
    }

    /// `map` read from a canvas moved `dx` pixels to the right.
    fn moved(map: Projective, dx: f64) -> Projective {
        let [a, b, c, d, e, f, g, h, i] = map.0;
        Projective([a, b, c - a * dx, d, e, f - d * dx, g, h, i - g * dx])
    }

    /// How much a one-pixel checkerboard, drawn smaller than its size by
    /// `map` and moved a quarter canvas pixel at a time, strays from grey
    /// and flickers: the mean over the canvas pixels whose whole read lies
    /// well inside the picture and is shrunk at least 1.5 times, of the
    /// distance from mid grey and of the spread over the frames.
    fn shimmer(renderer: &Renderer, map: Projective, canvas_side: u32) -> (f64, f64, usize) {
        let side = 256_u32;
        let bytes: Vec<u8> = (0..side * side)
            .flat_map(|i| {
                let on = (i % side + i / side).is_multiple_of(2);
                let value = if on { 255 } else { 0 };
                [value, value, value, 255]
            })
            .collect();
        let canvas = renderer.canvas(canvas_side, canvas_side).unwrap();
        let frames = 8;
        let mut drawn = Vec::new();
        for frame in 0..frames {
            let placement = Placement {
                to_picture: moved(map, f64::from(frame) * 0.25),
                picture: (side, side),
                to_oriented: Affine::IDENTITY,
                oriented: (side, side),
                to_texture: Affine::IDENTITY,
                opacity: 1.0,
            };
            let layer = Rgba {
                width: side,
                height: side,
                bytes: &bytes,
            };
            renderer
                .draw(&canvas, &[Layer::Rgba(layer, placement)])
                .unwrap();
            drawn.push(renderer.read(&canvas).unwrap());
        }
        let (mut bias, mut flicker, mut counted) = (0.0, 0.0, 0);
        for y in 0..canvas_side {
            for x in 0..canvas_side {
                let (px, py) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
                let inside = (0..frames).all(|frame| {
                    let map = moved(map, f64::from(frame) * 0.25);
                    [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
                        .iter()
                        .all(|(ox, oy)| {
                            map.apply(px + ox, py + oy).is_some_and(|(u, v)| {
                                (8.0..f64::from(side) - 8.0).contains(&u)
                                    && (8.0..f64::from(side) - 8.0).contains(&v)
                            })
                        })
                });
                if !inside || map.step(px, py).is_none_or(|step| step < 1.5) {
                    continue;
                }
                let values: Vec<f64> = drawn
                    .iter()
                    .map(|frame| f64::from(frame[4 * (y * canvas_side + x) as usize]))
                    .collect();
                let (low, high) = values
                    .iter()
                    .fold((f64::MAX, 0.0_f64), |(l, h), v| (l.min(*v), h.max(*v)));
                bias += values.iter().map(|v| (v - 127.5).abs()).sum::<f64>() / values.len() as f64;
                flicker += high - low;
                counted += 1;
            }
        }
        let n = counted.max(1) as f64;
        (bias / n, flicker / n, counted)
    }

    /// A fine checkerboard drawn smaller than its size reads as the grey it
    /// averages to and holds still as it moves, flat or seen at an angle,
    /// instead of breaking into moving stripes.
    #[test]
    fn a_shrunk_checkerboard_reads_grey_and_holds_still() {
        let Some(renderer) = renderer() else { return };
        // Flat, 3.3 times smaller.
        let flat = Projective::from(Affine([3.3, 0.0, 0.0, 0.0, 3.3, 0.0]));
        let (bias, flicker, counted) = shimmer(&renderer, flat, 72);
        eprintln!("flat: bias {bias:.1} flicker {flicker:.1} over {counted}");
        // Turned 60 degrees and 2.67 times smaller: from about 2 times
        // smaller at its near edge to far more at its far edge.
        let tilted = turned_card(256.0).for_canvas_scale((0.375, 0.375));
        let (tbias, tflicker, tcounted) = shimmer(&renderer, tilted, 96);
        eprintln!("tilted: bias {tbias:.1} flicker {tflicker:.1} over {tcounted}");
        assert!(counted > 1_000 && tcounted > 1_000, "{counted} {tcounted}");
        // One read per canvas pixel gave 32 and 109 flat, 33 and 127 at
        // the angle: stripes that crawled.
        assert!(bias < 4.0 && flicker < 10.0, "flat: {bias} {flicker}");
        assert!(
            tbias < 12.0 && tflicker < 30.0,
            "tilted: {tbias} {tflicker}"
        );
    }

    #[test]
    fn layers_blend_with_premultiplied_over() {
        let Some(renderer) = renderer() else { return };
        let below = [200, 100, 50, 255];
        let above = [60, 0, 30, 128];
        let canvas = renderer.canvas(1, 1).unwrap();
        let layer = |bytes| {
            Layer::Rgba(
                Rgba {
                    width: 1,
                    height: 1,
                    bytes,
                },
                Placement::canvas(1, 1),
            )
        };
        renderer
            .draw(&canvas, &[layer(&below[..]), layer(&above[..])])
            .unwrap();
        let expected: Vec<u8> = below
            .iter()
            .zip(above)
            .map(|(d, s)| (u32::from(s) + u32::from(*d) * (255 - 128) / 255) as u8)
            .collect();
        close(&renderer.read(&canvas).unwrap(), &expected, 1);
    }

    #[test]
    fn video_range_bt709_red_comes_back_red() {
        let Some(renderer) = renderer() else { return };
        // Limited-range BT.709 red: Y 63, Cb 102, Cr 240.
        let mut bytes = vec![63; 4];
        bytes.push(102);
        bytes.push(240);
        let planes = Planes::packed(2, 2, &bytes).unwrap();
        let canvas = renderer.canvas(2, 2).unwrap();
        renderer
            .draw(&canvas, &[Layer::Yuv(planes, Placement::canvas(2, 2))])
            .unwrap();
        for pixel in renderer.read(&canvas).unwrap().chunks(4) {
            assert!(pixel[0] > 250 && pixel[1] < 6 && pixel[2] < 6, "{pixel:?}");
            assert_eq!(pixel[3], 255);
        }
    }

    /// What the CPU conversion makes of one Y′CbCr sample: the range
    /// expanded, then the matrix with the weights `kr` and `kb`.
    fn cpu_rgb(codes: [u8; 3], weights: (f64, f64), full: bool) -> [u8; 3] {
        cpu_rgb_wide(codes.map(u16::from), weights, full, 8)
    }

    /// [`cpu_rgb`] of samples `bits` wide.
    fn cpu_rgb_wide(codes: [u16; 3], (kr, kb): (f64, f64), full: bool, bits: u8) -> [u8; 3] {
        let [y, cb, cr] = codes.map(f64::from);
        let shift = f64::from(1_u32 << (bits - 8));
        let top = f64::from((1_u32 << bits) - 1);
        let (y, cb, cr) = if full {
            (
                y / top,
                (cb - 128.0 * shift) / top,
                (cr - 128.0 * shift) / top,
            )
        } else {
            (
                (y - 16.0 * shift) / (219.0 * shift),
                (cb - 128.0 * shift) / (224.0 * shift),
                (cr - 128.0 * shift) / (224.0 * shift),
            )
        };
        let kg = 1.0 - kr - kb;
        [
            y + 2.0 * (1.0 - kr) * cr,
            y - 2.0 * kb * (1.0 - kb) / kg * cb - 2.0 * kr * (1.0 - kr) / kg * cr,
            y + 2.0 * (1.0 - kb) * cb,
        ]
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
    }

    #[test]
    fn a_yuv_layer_is_read_with_the_matrix_and_range_of_its_stream() {
        use cutlass_gpu::{YuvMatrix, YuvTone};
        let Some(renderer) = renderer() else { return };
        // Saturated and muted samples, the same bytes read each way.
        let samples: [[u8; 3]; 6] = [
            [63, 102, 240],
            [81, 90, 240],
            [54, 99, 255],
            [126, 128, 128],
            [200, 60, 170],
            [35, 212, 114],
        ];
        for matrix in [YuvMatrix::Bt709, YuvMatrix::Bt601, YuvMatrix::Bt2020] {
            for full in [false, true] {
                let tone = YuvTone {
                    matrix,
                    full_range: full,
                    ..YuvTone::NONE
                };
                for sample in samples {
                    let mut bytes = vec![sample[0]; 4];
                    bytes.push(sample[1]);
                    bytes.push(sample[2]);
                    let planes = Planes::packed(2, 2, &bytes).unwrap().with_tone(tone);
                    let canvas = renderer.canvas(2, 2).unwrap();
                    renderer
                        .draw(&canvas, &[Layer::Yuv(planes, Placement::canvas(2, 2))])
                        .unwrap();
                    let want = cpu_rgb(sample, matrix.weights(), full);
                    for pixel in renderer.read(&canvas).unwrap().chunks(4) {
                        close(&pixel[..3], &want, 1);
                        assert_eq!(pixel[3], 255);
                    }
                }
            }
        }
        // The matrices and the ranges do differ on these bytes.
        assert_ne!(
            cpu_rgb(samples[4], YuvMatrix::Bt709.weights(), false),
            cpu_rgb(samples[4], YuvMatrix::Bt601.weights(), false)
        );
        assert_ne!(
            cpu_rgb(samples[4], YuvMatrix::Bt709.weights(), false),
            cpu_rgb(samples[4], YuvMatrix::Bt709.weights(), true)
        );
    }

    /// Every depth and chroma layout the decoders write, against what the
    /// CPU conversion works out for each sample.
    #[test]
    fn a_wide_or_fuller_chroma_layer_is_converted_as_the_cpu_does() {
        use cutlass_gpu::{YuvLayout, YuvTone};
        let Some(renderer) = renderer() else { return };
        let (width, height) = (8_u32, 4_u32);
        for bits in [8_u8, 10, 12] {
            for (half_width, half_height) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let layout = YuvLayout {
                    half_width,
                    half_height,
                    bits,
                };
                let (cw, ch) = layout.chroma(width, height);
                // Codes over the whole range, each chroma sample its own.
                let top = (1_u32 << bits) - 1;
                let plane = |count: u32, seed: u32| -> Vec<u16> {
                    (0..count)
                        .map(|at| ((at * 7_919 + seed) * 613 % (top + 1)) as u16)
                        .collect()
                };
                let planes = [
                    plane(width * height, 3),
                    plane(cw * ch, 101),
                    plane(cw * ch, 577),
                ];
                let mut bytes = Vec::new();
                for sample in planes.iter().flatten() {
                    let pair = sample.to_le_bytes();
                    bytes.extend_from_slice(&pair[..layout.sample_bytes() as usize]);
                }
                for full in [false, true] {
                    let tone = YuvTone {
                        full_range: full,
                        ..YuvTone::NONE
                    };
                    let drawn = Planes::planar(width, height, &bytes, layout)
                        .unwrap()
                        .with_tone(tone);
                    let canvas = renderer.canvas(width, height).unwrap();
                    renderer
                        .draw(
                            &canvas,
                            &[Layer::Yuv(drawn, Placement::canvas(width, height))],
                        )
                        .unwrap();
                    let mut want = Vec::new();
                    for y in 0..height {
                        for x in 0..width {
                            let cx = if half_width { x / 2 } else { x };
                            let cy = if half_height { y / 2 } else { y };
                            let codes = [
                                planes[0][(y * width + x) as usize],
                                planes[1][(cy * cw + cx) as usize],
                                planes[2][(cy * cw + cx) as usize],
                            ];
                            want.extend(cpu_rgb_wide(codes, tone.matrix.weights(), full, bits));
                            want.push(255);
                        }
                    }
                    close(&renderer.read(&canvas).unwrap(), &want, 1);
                }
            }
        }
        // Bytes that do not fill the layout are refused.
        assert!(
            Planes::planar(
                8,
                4,
                &[0; 48],
                YuvLayout {
                    bits: 10,
                    ..YuvLayout::YUV420
                }
            )
            .is_err()
        );
    }

    #[test]
    fn a_quarter_turn_and_half_opacity_land_where_the_maps_say() {
        let Some(renderer) = renderer() else { return };
        // A 2x1 texture, red then green, turned clockwise into 1x2.
        let bytes = [255, 0, 0, 255, 0, 255, 0, 255];
        let placement = Placement {
            to_picture: Affine::IDENTITY.into(),
            picture: (1, 2),
            to_oriented: Affine::IDENTITY,
            oriented: (1, 2),
            // Clockwise90: stored = (y, stored_h - x).
            to_texture: Affine([0.0, 1.0, 0.0, -1.0, 0.0, 1.0]),
            opacity: 0.5,
        };
        let canvas = renderer.canvas(1, 2).unwrap();
        let layer = Rgba {
            width: 2,
            height: 1,
            bytes: &bytes,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, placement)])
            .unwrap();
        close(
            &renderer.read(&canvas).unwrap(),
            &[128, 0, 0, 128, 0, 128, 0, 128],
            1,
        );
    }
}
