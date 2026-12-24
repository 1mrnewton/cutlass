//! One layer: a source texture, where it lands on the canvas, and how much.
//!
//! A canvas pixel center goes through three maps, each floored to a whole
//! pixel and moved to that pixel's center before the next, as the CPU path
//! does:
//!
//! 1. canvas to the placed picture (fit, transform, flip). Outside the
//!    picture is transparent.
//! 2. picture to the oriented source (crop). Outside it is transparent.
//! 3. oriented source to the stored texture (a quarter turn).
//!
//! Texels are fetched, not filtered. RGBA sources are premultiplied. A
//! Y′CbCr source, of any chroma layout at 8, 10 or 12 bits, is converted
//! with the range and matrix of its [`YuvTone`] and then the rest of it,
//! the conversion the CPU path applies, and has an alpha of one. Opacity
//! scales the premultiplied color.

use cutlass_decode::Surface;
use cutlass_effects::Step;
use cutlass_gpu::{Affine, Placement, Projective, ToneCurve, YuvLayout, YuvMatrix, YuvTone};

use crate::pool::{Bind, Pool, TextureKey};
use crate::{CANVAS_FORMAT, RenderError};

/// Premultiplied RGBA bytes, row by row with no padding.
#[derive(Clone, Copy, Debug)]
pub struct Rgba<'a> {
    pub width: u32,
    pub height: u32,
    pub bytes: &'a [u8],
}

/// One plane, row by row with no padding.
#[derive(Clone, Copy, Debug)]
pub struct Plane<'a> {
    pub width: u32,
    pub height: u32,
    pub bytes: &'a [u8],
}

/// Where one Y′CbCr picture's samples are.
#[derive(Clone, Copy, Debug)]
pub enum PlaneSource<'a> {
    /// Y, U, and V planes stored as `layout` says.
    Packed {
        y: Plane<'a>,
        u: Plane<'a>,
        v: Plane<'a>,
        layout: YuvLayout,
    },
    /// A platform GPU buffer of `width` by `height`. The renderer's
    /// [`SurfaceImport`](crate::SurfaceImport) samples it in place; without
    /// one, the bytes it copies out are drawn.
    Surface {
        surface: &'a Surface,
        width: u32,
        height: u32,
    },
}

/// One Y′CbCr picture. `tone` names its range and matrix and what follows
/// the matrix.
#[derive(Clone, Copy, Debug)]
pub struct Planes<'a> {
    pub source: PlaneSource<'a>,
    pub tone: YuvTone,
}

impl<'a> Planes<'a> {
    /// Split packed Y, then U, then V, as the decoders write 4:2:0.
    pub fn packed(width: u32, height: u32, bytes: &'a [u8]) -> Result<Self, RenderError> {
        let (cw, ch) = (width / 2, height / 2);
        let luma = width as usize * height as usize;
        let chroma = cw as usize * ch as usize;
        if bytes.len() != luma + 2 * chroma || cw == 0 || ch == 0 {
            return Err(RenderError::Bytes {
                expected: luma + 2 * chroma,
                actual: bytes.len(),
            });
        }
        let (y, rest) = bytes.split_at(luma);
        let (u, v) = rest.split_at(chroma);
        let plane = |width, height, bytes| Plane {
            width,
            height,
            bytes,
        };
        Ok(Self {
            source: PlaneSource::Packed {
                y: plane(width, height, y),
                u: plane(cw, ch, u),
                v: plane(cw, ch, v),
                layout: YuvLayout::YUV420,
            },
            tone: YuvTone::NONE,
        })
    }

    /// Split packed Y, then U, then V stored as `layout` says, as the
    /// decoders write every other chroma layout and depth.
    pub fn planar(
        width: u32,
        height: u32,
        bytes: &'a [u8],
        layout: YuvLayout,
    ) -> Result<Self, RenderError> {
        let (cw, ch) = layout.chroma(width, height);
        let size = |width: u32, height: u32| {
            width as usize * height as usize * layout.sample_bytes() as usize
        };
        let (luma, chroma) = (size(width, height), size(cw, ch));
        if bytes.len() != luma + 2 * chroma || chroma == 0 {
            return Err(RenderError::Bytes {
                expected: luma + 2 * chroma,
                actual: bytes.len(),
            });
        }
        let (y, rest) = bytes.split_at(luma);
        let (u, v) = rest.split_at(chroma);
        let plane = |width, height, bytes| Plane {
            width,
            height,
            bytes,
        };
        Ok(Self {
            source: PlaneSource::Packed {
                y: plane(width, height, y),
                u: plane(cw, ch, u),
                v: plane(cw, ch, v),
                layout,
            },
            tone: YuvTone::NONE,
        })
    }

    /// A platform surface of `width` by `height`.
    #[must_use]
    pub fn surface(surface: &'a Surface, width: u32, height: u32) -> Self {
        Self {
            source: PlaneSource::Surface {
                surface,
                width,
                height,
            },
            tone: YuvTone::NONE,
        }
    }

    /// The same planes read with the range, matrix and transfer step of
    /// `tone`.
    #[must_use]
    pub fn with_tone(self, tone: YuvTone) -> Self {
        Self { tone, ..self }
    }
}

/// What one layer draws.
#[derive(Clone, Debug)]
pub enum Layer<'a> {
    Rgba(Rgba<'a>, Placement),
    /// A picture kept on the GPU, placed as [`Self::Rgba`] is.
    Picture(&'a crate::Picture, Placement),
    Yuv(Planes<'a>, Placement),
    /// A 4:2:0 picture over a blurred copy of itself that covers the canvas.
    /// `cover` maps canvas pixels to the picture for the copy; `radius` is the
    /// box blur's half width in canvas pixels. The copy is not faded.
    YuvOverBlur {
        planes: Planes<'a>,
        placement: Placement,
        cover: Placement,
        radius: u32,
    },
    /// Layers drawn onto their own `size` canvas first, then that canvas
    /// placed like a picture, as a compound clip is. `blur`, when set, is
    /// the `cover` placement and radius of a blurred copy of that canvas
    /// drawn under it, as [`Layer::YuvOverBlur`] draws one.
    Nested {
        layers: Vec<Layer<'a>>,
        size: (u32, u32),
        placement: Placement,
        blur: Option<(Placement, u32)>,
    },
    /// An effect over everything drawn before it in the same list.
    Effect(&'a [Step], Option<&'a cutlass_effects::CanvasMasks>),
    /// A glass shape over everything drawn before it in the same list:
    /// that picture, through `steps` (its frost) when there are any, bent
    /// through the shape's edge inside its outline.
    Glass {
        steps: &'a [Step],
        glass: &'a cutlass_eval::GlassPass,
    },
    /// A body effect over everything drawn before it in the same list: its
    /// steps read `subject`, layers drawn on a canvas the size of this one
    /// whose alpha is the subject of the clip the effect is bound to,
    /// shown only inside `mask` when it has one.
    BodyEffect {
        steps: &'a [Step],
        subject: Vec<Layer<'a>>,
        mask: Option<&'a cutlass_effects::CanvasMasks>,
    },
    /// Colour work (a chroma key, grades, adjust sliders, a LUT) over
    /// everything drawn before it in the same list, shown only inside
    /// `mask` when it has one. `seed` moves the grain.
    Colour {
        colour: &'a cutlass_effects::Colour,
        seed: u32,
        mask: Option<&'a cutlass_effects::CanvasMasks>,
    },
    /// Everything drawn before it in the same list, kept as much as the
    /// masks keep: a clip's own masks.
    Cut(&'a cutlass_effects::CanvasMasks),
    /// Everything drawn before it in the same list, kept only where a
    /// clip's selection is.
    Select(crate::Selected<'a>),
    /// Everything drawn before it in the same list, cut to a clip's round
    /// corners with its border over it, for the full canvas.
    Edge(cutlass_eval::EdgeField),
    /// Everything drawn before it in the same list, softened as a clip off
    /// the camera's focus is: each pixel the mean of a disc as wide as the
    /// field says there, for the full canvas.
    Defocus(cutlass_eval::DefocusField),
    /// Everything drawn before it in the same list, smeared along the path
    /// each point takes while the shutter is open: a clip's move blur.
    MoveBlur(&'a cutlass_eval::MoveBlurField),
    /// Everything drawn before it in the same list, lit again from a depth
    /// picture stretched to the canvas. It reads the canvas at the size it
    /// is drawn, so it belongs on a [`Layer::Nested`] canvas, which is
    /// drawn whole.
    Relight(crate::Relit<'a>),
    /// Everything drawn before it in the same list, its faces' skin
    /// touched up. Like [`Layer::Relight`] it reads the canvas at the size
    /// it is drawn, so it belongs on a [`Layer::Nested`] canvas.
    Retouch(&'a cutlass_effects::Retouch),
    /// Everything drawn before it in the same list, painted by an effect
    /// package's stand-in. A blend package's own pass is only its fade;
    /// [`Layer::Blend`] mixes.
    Package(&'a cutlass_effects::PackagePass),
    /// `layers` drawn on a canvas the size of this one, then mixed by
    /// `mode` with everything drawn before it in the same list.
    Blend {
        mode: cutlass_effects::BlendMode,
        layers: Vec<Layer<'a>>,
    },
    /// `layers` drawn on a canvas the size of this one, then taken away
    /// from everything drawn before it in the same list where they cover
    /// it.
    Erase(Vec<Layer<'a>>),
    /// `layers`, a track matte, drawn on a canvas the size of this one;
    /// everything drawn before it in the same list is kept only as much
    /// as the matte keeps: by its coverage, or its brightness with
    /// `luma`; `invert` keeps the rest instead.
    Matte {
        layers: Vec<Layer<'a>>,
        luma: bool,
        invert: bool,
    },
    /// Moment `t` of a built-in transition from `outgoing` to `incoming`,
    /// both the size of the canvas, drawn as a picture over the whole
    /// canvas.
    Transition {
        kind: cutlass_effects::TransitionKind,
        t: f32,
        outgoing: crate::Pixels<'a>,
        incoming: crate::Pixels<'a>,
    },
    /// [`Self::Transition`] between two clips still to be drawn: each side
    /// is layers drawn on a canvas the size of this one.
    ClipTransition {
        kind: cutlass_effects::TransitionKind,
        t: f32,
        outgoing: Vec<Layer<'a>>,
        incoming: Vec<Layer<'a>>,
    },
    /// One moment of a transition recipe from `outgoing` to `incoming`,
    /// both the size of the canvas: each picture through its own steps,
    /// then the swap. A [`Self::Transition`] whose kind is a recipe draws
    /// the same; this one takes a recipe that has no kind yet, such as one
    /// being made.
    Crossing {
        crossing: &'a cutlass_effects::Crossing,
        outgoing: Rgba<'a>,
        incoming: Rgba<'a>,
    },
    /// A Lottie frame drawn from its edges onto its own canvas, then that
    /// canvas placed like a picture.
    Vector {
        scene: &'a cutlass_lottie::Scene,
        placement: Placement,
    },
    /// A 3D model drawn as its camera sees it on a canvas the size of this
    /// one, then laid over it. Refused with [`RenderError::Model`] on a
    /// device that cannot draw one.
    Model {
        frame: &'a cutlass_eval::ModelFrame,
        opacity: f64,
    },
}

/// A layer's textures once uploaded: three views (the same one three times
/// for RGBA), the source size, and whether it is Y′CbCr.
pub(crate) struct Uploaded {
    pub(crate) views: [wgpu::TextureView; 3],
    pub(crate) size: (u32, u32),
    pub(crate) yuv: bool,
    /// How a Y′CbCr picture's textures are stored. Interleaved ones are
    /// read as [`YuvLayout::YUV420`].
    pub(crate) layout: YuvLayout,
    pub(crate) tone: YuvTone,
    /// Chroma is one two-channel texture, Cb in red and Cr in green.
    pub(crate) interleaved: bool,
}

const SHADER: &str = include_str!("../shaders/layer.wgsl");

/// Bytes in [`SHADER`]'s `Params`.
const PARAMS: u64 = 14 * 16;

pub(crate) struct Pipelines {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
}

pub(crate) struct Bound {
    group: wgpu::BindGroup,
    /// The picture itself and its size when the layer draws it as it is,
    /// texel for texel over a canvas its size: an RGBA picture at full
    /// opacity with nothing moved. Painting such a layer alone only copies.
    pub(crate) plain: Option<(wgpu::TextureView, (u32, u32))>,
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render layer"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render layer"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(PARAMS),
                    },
                    count: None,
                },
                texture(1),
                texture(2),
                texture(3),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render layer"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cutlass-render layer"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: CANVAS_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: over,
                        alpha: over,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, layout }
    }

    /// Upload an RGBA picture into a texture from `pool`.
    pub(crate) fn upload_rgba(
        pool: &Pool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: &Rgba<'_>,
    ) -> Result<Uploaded, RenderError> {
        let view = upload(
            pool,
            device,
            queue,
            Plane {
                width: rgba.width,
                height: rgba.height,
                bytes: rgba.bytes,
            },
            wgpu::TextureFormat::Rgba8Unorm,
            4,
        )?;
        Ok(Uploaded {
            views: [view.clone(), view.clone(), view],
            size: (rgba.width, rgba.height),
            yuv: false,
            layout: YuvLayout::YUV420,
            tone: YuvTone::NONE,
            interleaved: false,
        })
    }

    /// A picture drawn as a layer: kept ones as they are, bytes uploaded.
    pub(crate) fn upload_pixels(
        pool: &Pool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pixels: &crate::Pixels<'_>,
    ) -> Result<Uploaded, RenderError> {
        match pixels {
            crate::Pixels::Bytes(rgba) => Self::upload_rgba(pool, device, queue, rgba),
            crate::Pixels::Kept(picture) => Ok(Uploaded {
                views: [
                    picture.view.clone(),
                    picture.view.clone(),
                    picture.view.clone(),
                ],
                size: picture.size(),
                yuv: false,
                layout: YuvLayout::YUV420,
                tone: YuvTone::NONE,
                interleaved: false,
            }),
        }
    }

    /// Upload the three planes of a Y′CbCr picture, or import its surface
    /// through `import`. A surface that does not import is copied out and
    /// uploaded.
    pub(crate) fn upload_planes(
        pool: &Pool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &Planes<'_>,
        import: Option<&crate::SurfaceImport>,
    ) -> Result<Uploaded, RenderError> {
        let (y, u, v, layout) = match planes.source {
            PlaneSource::Packed { y, u, v, layout } => (y, u, v, layout),
            PlaneSource::Surface {
                surface,
                width,
                height,
            } => {
                if let Some([luma, chroma]) = import.and_then(|import| import(device, surface)) {
                    let view = |texture: &wgpu::Texture| {
                        texture.create_view(&wgpu::TextureViewDescriptor::default())
                    };
                    let chroma = view(&chroma);
                    return Ok(Uploaded {
                        views: [view(&luma), chroma.clone(), chroma],
                        size: (width, height),
                        yuv: true,
                        layout: YuvLayout::YUV420,
                        tone: planes.tone,
                        interleaved: true,
                    });
                }
                let bytes = surface.yuv420p().map_err(|_| RenderError::Bytes {
                    expected: width as usize * height as usize * 3 / 2,
                    actual: 0,
                })?;
                let packed = Planes::packed(width, height, &bytes)?.with_tone(planes.tone);
                return Self::upload_planes(pool, device, queue, &packed, None);
            }
        };
        // A wide sample's low byte is in red and its high one in green: a
        // 16-bit format would need a feature not every GPU has.
        let texel = layout.sample_bytes();
        let format = if texel == 2 {
            wgpu::TextureFormat::Rg8Unorm
        } else {
            wgpu::TextureFormat::R8Unorm
        };
        let plane = |plane: &Plane<'_>| upload(pool, device, queue, *plane, format, texel);
        Ok(Uploaded {
            views: [plane(&y)?, plane(&u)?, plane(&v)?],
            size: (y.width, y.height),
            yuv: true,
            layout,
            tone: planes.tone,
            interleaved: false,
        })
    }

    /// Bind uploaded textures with a placement.
    pub(crate) fn bind(
        &self,
        pool: &Pool,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uploaded: &Uploaded,
        placement: Placement,
    ) -> Bound {
        let size = uploaded.size;
        let kind = match (uploaded.yuv, uploaded.interleaved) {
            (false, _) => 0.0,
            (true, false) => 1.0,
            (true, true) => 2.0,
        };
        let row = |affine: Affine, index: usize| {
            let a = affine.0;
            [
                a[index * 3] as f32,
                a[index * 3 + 1] as f32,
                a[index * 3 + 2] as f32,
                0.0,
            ]
        };
        let projective_row = |map: Projective, index: usize| {
            let m = map.0;
            [
                m[index * 3] as f32,
                m[index * 3 + 1] as f32,
                m[index * 3 + 2] as f32,
                0.0,
            ]
        };
        let tone = uploaded.tone;
        let curve = |curve| match curve {
            ToneCurve::Rec709 => 0.0,
            ToneCurve::Hlg => 1.0,
            ToneCurve::Pq => 2.0,
        };
        let adapt = tone.adapt.unwrap_or([[0.0; 3]; 3]);
        let has_adapt = if tone.adapt.is_some() { 1.0 } else { 0.0 };
        let adapt_row = |index: usize, flag: f32| {
            let r = adapt[index];
            [r[0] as f32, r[1] as f32, r[2] as f32, flag]
        };
        let layout = uploaded.layout;
        let per_chroma = |halved: bool| if halved { 2.0 } else { 1.0 };
        let codes = f32::from(1_u16 << layout.bits.clamp(8, 12));
        let values: [[f32; 4]; 14] = [
            projective_row(placement.to_picture, 0),
            projective_row(placement.to_picture, 1),
            row(placement.to_oriented, 0),
            row(placement.to_oriented, 1),
            row(placement.to_texture, 0),
            row(placement.to_texture, 1),
            [
                placement.picture.0 as f32,
                placement.picture.1 as f32,
                placement.oriented.0 as f32,
                placement.oriented.1 as f32,
            ],
            [
                size.0 as f32,
                size.1 as f32,
                placement.opacity.clamp(0.0, 1.0) as f32,
                kind,
            ],
            [
                curve(tone.source),
                curve(tone.dest),
                tone.nits as f32,
                if uploaded.yuv && !tone.is_none() {
                    1.0
                } else {
                    0.0
                },
            ],
            adapt_row(0, has_adapt),
            adapt_row(
                1,
                match tone.matrix {
                    YuvMatrix::Bt709 => 0.0,
                    YuvMatrix::Bt601 => 1.0,
                    YuvMatrix::Bt2020 => 2.0,
                },
            ),
            adapt_row(2, if tone.full_range { 1.0 } else { 0.0 }),
            projective_row(placement.to_picture, 2),
            [
                per_chroma(layout.half_width),
                per_chroma(layout.half_height),
                codes / 256.0,
                codes - 1.0,
            ],
        ];
        let mut bytes = Vec::with_capacity(PARAMS as usize);
        for value in values.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let buffer = pool.uniform(device, queue, "cutlass-render params", PARAMS, &bytes);
        let [t0, t1, t2] = &uploaded.views;
        let group = pool.group(
            device,
            "cutlass-render layer",
            &self.layout,
            &[
                (0, Bind::Buffer(&buffer)),
                (1, Bind::View(t0)),
                (2, Bind::View(t1)),
                (3, Bind::View(t2)),
            ],
        );
        let plain = (!uploaded.yuv && placement == Placement::canvas(size.0, size.1))
            .then(|| (uploaded.views[0].clone(), size));
        Bound { group, plain }
    }

    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, layer: &Bound) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &layer.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn upload(
    pool: &Pool,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pixels: Plane<'_>,
    format: wgpu::TextureFormat,
    texel: u32,
) -> Result<wgpu::TextureView, RenderError> {
    let Plane {
        width,
        height,
        bytes,
    } = pixels;
    check(device, width, height, bytes.len(), texel)?;
    let (texture, view) = pool.texture(
        device,
        "cutlass-render layer",
        TextureKey {
            size: (width, height),
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            samples: 1,
        },
    );
    write(queue, &texture, width, height, bytes, texel);
    Ok(view)
}

/// Refuse a picture of no size, past the GPU's limit, or whose `len` bytes
/// do not fill `width` by `height` at `texel` bytes each.
pub(crate) fn check(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    len: usize,
    texel: u32,
) -> Result<(), RenderError> {
    let limit = device.limits().max_texture_dimension_2d;
    if width == 0 || height == 0 || width > limit || height > limit {
        return Err(RenderError::Size { width, height });
    }
    let expected = width as usize * height as usize * texel as usize;
    if len != expected {
        return Err(RenderError::Bytes {
            expected,
            actual: len,
        });
    }
    Ok(())
}

/// Copy `bytes`, `width` by `height` at `texel` bytes each, into `texture`.
pub(crate) fn write(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    bytes: &[u8],
    texel: u32,
) {
    write_rows(queue, texture, 0, (width, height), bytes, texel);
}

/// [`write`] from the row `top` down.
pub(crate) fn write_rows(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    top: u32,
    (width, height): (u32, u32),
    bytes: &[u8],
    texel: u32,
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x: 0, y: top, z: 0 },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * texel),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}
