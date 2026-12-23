//! The glass pass: a glass shape bends the picture under it through its
//! rounded edge and lights its rim, inside its outline only. The shape's
//! field, from `cutlass_eval`, says how far in from the outline each point
//! is and which way is inward; the shader does the rest.

use cutlass_eval::GlassPass;

use crate::CANVAS_FORMAT;
use crate::pool::{Bind, TextureKey};

const SHADER: &str = include_str!("../shaders/glass.wgsl");

/// Floats in the shader's `Glass` block.
const FLOATS: usize = 36;
const BYTES: u64 = (FLOATS * 4) as u64;

pub(crate) struct Glass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    pool: std::sync::Arc<crate::pool::Pool>,
}

impl Glass {
    pub(crate) fn new(device: &wgpu::Device, pool: std::sync::Arc<crate::pool::Pool>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render glass"),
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
            label: Some("cutlass-render glass"),
            entries: &[
                texture(0),
                texture(1),
                texture(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(BYTES),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render glass"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cutlass-render glass"),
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
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            layout,
            pool,
        }
    }

    /// Write `before` bent through `glass` (reading `after`, its frosted
    /// copy, inside the shape) into `to`. `frame` is the glass's frame for
    /// this canvas. Nothing is written, and false returned, when the frame
    /// cannot be turned back, as for a shape squashed flat; a field larger
    /// than the device's textures is refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        before: &wgpu::TextureView,
        after: &wgpu::TextureView,
        to: &wgpu::TextureView,
        glass: &GlassPass,
        frame: cutlass_effects::MaskFrame,
    ) -> Result<bool, crate::RenderError> {
        let Some(bytes) = uniform(glass, frame) else {
            return Ok(false);
        };
        let field = self.field(device, queue, glass)?;
        let buffer = self
            .pool
            .uniform(device, queue, "cutlass-render glass params", BYTES, &bytes);
        let group = self.pool.group(
            device,
            "cutlass-render glass",
            &self.layout,
            &[
                (0, Bind::View(before)),
                (1, Bind::View(after)),
                (2, Bind::View(&field)),
                (3, Bind::Buffer(&buffer)),
            ],
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cutlass-render glass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: to,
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
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        Ok(true)
    }

    /// `glass`'s field as a texture from the pool.
    fn field(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        glass: &GlassPass,
    ) -> Result<wgpu::TextureView, crate::RenderError> {
        let (width, height) = (glass.field.width, glass.field.height);
        let limit = device.limits().max_texture_dimension_2d;
        if width == 0 || height == 0 || width > limit || height > limit {
            return Err(crate::RenderError::Size { width, height });
        }
        let expected = width as usize * height as usize * 4;
        if glass.field.texels.len() != expected {
            return Err(crate::RenderError::Bytes {
                expected,
                actual: glass.field.texels.len(),
            });
        }
        let (texture, view) = self.pool.texture(
            device,
            "cutlass-render glass field",
            TextureKey {
                size: (width, height),
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                samples: 1,
            },
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &glass.field.texels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(view)
    }
}

/// The shader's `Glass` block for `glass` seen through `frame`, as bytes.
/// `None` when the frame has no inverse.
fn uniform(glass: &GlassPass, frame: cutlass_effects::MaskFrame) -> Option<Vec<u8>> {
    let back = inverse(frame)?;
    let [a, b, c, d, e, f, g, h, i] = frame;
    let [ia, ib, ic, id, ie, iff, ig, ih, ii] = back;
    let most = glass.half[0].min(glass.half[1]).max(1e-3);
    let light = glass.light.to_radians();
    #[allow(clippy::cast_precision_loss)]
    let floats: [f32; FLOATS] = [
        a,
        b,
        c,
        0.0,
        d,
        e,
        f,
        0.0,
        g,
        h,
        i,
        0.0,
        ia,
        ib,
        ic,
        0.0,
        id,
        ie,
        iff,
        0.0,
        ig,
        ih,
        ii,
        0.0,
        glass.field.width as f32,
        glass.field.height as f32,
        glass.field.reach,
        most,
        glass.half[0].max(1e-3),
        glass.half[1].max(1e-3),
        glass.edge.clamp(0.0, 1.0),
        glass.bend.clamp(0.0, 1.0),
        glass.shine.clamp(0.0, 1.0),
        glass.split.clamp(0.0, 1.0),
        // Toward the light, on a canvas whose rows run down.
        light.cos(),
        -light.sin(),
    ];
    Some(
        floats
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}

/// The inverse of the 3 by 3 map `m`, rows first, or `None` when it has
/// none.
fn inverse(m: [f32; 9]) -> Option<[f32; 9]> {
    let m = m.map(f64::from);
    let [a, b, c, d, e, f, g, h, i] = m;
    let co = [
        e * i - f * h,
        c * h - b * i,
        b * f - c * e,
        f * g - d * i,
        a * i - c * g,
        c * d - a * f,
        d * h - e * g,
        b * g - a * h,
        a * e - b * d,
    ];
    let det = a * co[0] + b * co[3] + c * co[6];
    if !(det.is_finite() && det.abs() > 1e-12) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    Some(co.map(|value| (value / det) as f32))
}

#[cfg(test)]
mod tests {
    use super::inverse;

    #[test]
    fn a_frame_turns_back_to_canvas_pixels() {
        // A shape 100 by 50 at (200, 100), turned a little, as a frame from
        // canvas pixels to its box.
        let (s, c) = 0.3_f32.sin_cos();
        let frame = [
            c / 50.0,
            s / 50.0,
            -(c * 200.0 + s * 100.0) / 50.0,
            s / 25.0,
            -c / 25.0,
            -(s * 200.0 - c * 100.0) / 25.0,
            0.0,
            0.0,
            1.0,
        ];
        let back = inverse(frame).unwrap();
        for (x, y) in [(200.0, 100.0), (240.0, 80.0), (10.0, 300.0)] {
            let (u, v) = cutlass_effects::frame_point(frame, x, y).unwrap();
            let (bx, by) = cutlass_effects::frame_point(back, u, v).unwrap();
            assert!(
                (bx - x).abs() < 1e-2 && (by - y).abs() < 1e-2,
                "({x}, {y}) -> ({bx}, {by})"
            );
        }
        assert_eq!(inverse([0.0; 9]), None);
        assert_eq!(inverse([1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0]), None);
    }
}
