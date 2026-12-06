//! A canvas drawn onto a texture of another format and size, such as the
//! next picture of a window's surface, without reading it back.

use std::sync::Mutex;

use crate::{Canvas, RenderError, Renderer};

const SHADER: &str = r"
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var picture_sampler: sampler;

struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// One triangle that covers the viewport; uv runs top to bottom.
@vertex
fn vs(@builtin(vertex_index) index: u32) -> Out {
    let uv = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    var out: Out;
    out.position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs(input: Out) -> @location(0) vec4<f32> {
    return textureSample(picture, picture_sampler, input.uv);
}
";

/// The shader, its layout and sampler, and a pipeline for each target
/// format asked for so far.
pub(crate) struct Show {
    shader: wgpu::ShaderModule,
    group: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    sampler: wgpu::Sampler,
    pipelines: Mutex<Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>>,
}

impl Show {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render show"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cutlass-render show"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cutlass-render show"),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cutlass-render show"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        Self {
            shader,
            group,
            layout,
            sampler,
            pipelines: Mutex::new(Vec::new()),
        }
    }

    /// The pipeline that writes `format`, built the first time it is asked.
    fn pipeline(&self, device: &wgpu::Device, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        let mut pipelines = self
            .pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, pipeline)) = pipelines.iter().find(|(made, _)| *made == format) {
            return pipeline.clone();
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cutlass-render show"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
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
        pipelines.push((format, pipeline.clone()));
        pipeline
    }
}

/// Where a `canvas` sized picture lands inside a `target`: fitted keeping
/// its shape, centred, in whole pixels, at least one each way.
#[must_use]
pub fn fitted_rect(canvas: (u32, u32), target: (u32, u32)) -> (u32, u32, u32, u32) {
    let scale = (f64::from(target.0) / f64::from(canvas.0.max(1)))
        .min(f64::from(target.1) / f64::from(canvas.1.max(1)));
    let side =
        |value: u32, most: u32| ((f64::from(value) * scale).round() as u32).clamp(1, most.max(1));
    let (width, height) = (side(canvas.0, target.0), side(canvas.1, target.1));
    (
        (target.0.saturating_sub(width)) / 2,
        (target.1.saturating_sub(height)) / 2,
        width,
        height,
    )
}

impl Renderer {
    /// Draw `canvas` onto `target`, a texture of `format` and `size` pixels
    /// such as a window's next picture: fitted inside it keeping its shape
    /// and centred, the rest cleared to transparent. Nothing is read back;
    /// the work is submitted and this returns.
    pub fn show(
        &self,
        canvas: &Canvas,
        target: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        size: (u32, u32),
    ) -> Result<(), RenderError> {
        if size.0 == 0 || size.1 == 0 {
            return Err(RenderError::Size {
                width: size.0,
                height: size.1,
            });
        }
        let show = self.show.get();
        let pipeline = show.pipeline(&self.device, format);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cutlass-render show"),
            layout: &show.group,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(canvas.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&show.sampler),
                },
            ],
        });
        let (x, y, width, height) = fitted_rect(canvas.size(), size);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cutlass-render show"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("cutlass-render show"),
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
            #[allow(clippy::cast_precision_loss)]
            pass.set_viewport(x as f32, y as f32, width as f32, height as f32, 0.0, 1.0);
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::fitted_rect;
    use crate::{Layer, Placement, Renderer, Rgba};

    #[test]
    fn a_picture_fits_inside_its_target_centred_and_keeps_its_shape() {
        assert_eq!(fitted_rect((16, 9), (1600, 900)), (0, 0, 1600, 900));
        // Wider target: bars left and right.
        assert_eq!(fitted_rect((4, 2), (8, 2)), (2, 0, 4, 2));
        // Taller target: bars above and below, shrunk.
        assert_eq!(fitted_rect((1920, 1080), (390, 844)), (0, 312, 390, 219));
        // Grown to fill a larger target.
        assert_eq!(fitted_rect((4, 2), (8, 8)), (0, 2, 8, 4));
        // Never less than a pixel, never past the target.
        assert_eq!(fitted_rect((10_000, 1), (100, 100)), (0, 49, 100, 1));
    }

    fn renderer() -> Option<Renderer> {
        let renderer = Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    /// A 4x2 canvas, one colour a pixel.
    fn drawn(renderer: &Renderer) -> (crate::Canvas, Vec<u8>) {
        let bytes: Vec<u8> = (0..8u8)
            .flat_map(|index| [index * 30, 255 - index * 30, index * 7, 255])
            .collect();
        let canvas = renderer.canvas(4, 2).unwrap();
        let layer = Rgba {
            width: 4,
            height: 2,
            bytes: &bytes,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, Placement::canvas(4, 2))])
            .unwrap();
        (canvas, bytes)
    }

    /// The bytes of a `format` texture `size` large, read back.
    fn read_texture(renderer: &Renderer, texture: &wgpu::Texture, size: (u32, u32)) -> Vec<u8> {
        let (device, queue) = (renderer.device(), renderer.queue());
        let padded = (size.0 * 4).div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(padded * size.1),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(size.1),
                },
            },
            wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = buffer.slice(..).get_mapped_range().unwrap();
        mapped
            .chunks(padded as usize)
            .flat_map(|row| row[..size.0 as usize * 4].to_vec())
            .collect()
    }

    fn target(renderer: &Renderer, format: wgpu::TextureFormat, size: (u32, u32)) -> wgpu::Texture {
        renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    #[test]
    fn a_canvas_shown_at_its_own_size_lands_pixel_for_pixel_between_clear_bars() {
        let Some(renderer) = renderer() else { return };
        let (canvas, bytes) = drawn(&renderer);
        let format = wgpu::TextureFormat::Bgra8Unorm;
        let texture = target(&renderer, format, (4, 4));
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.show(&canvas, &view, format, (4, 4)).unwrap();
        let got = read_texture(&renderer, &texture, (4, 4));
        let clear = [0u8; 16];
        assert_eq!(&got[..16], &clear, "the bar above");
        assert_eq!(&got[48..], &clear, "the bar below");
        // The target keeps blue first; the colours are the canvas's own.
        let bgra: Vec<u8> = bytes
            .chunks(4)
            .flat_map(|px| [px[2], px[1], px[0], px[3]])
            .collect();
        assert_eq!(&got[16..48], &bgra[..]);
    }

    #[test]
    fn a_small_canvas_grows_to_fill_its_target_without_a_read_back() {
        let Some(renderer) = renderer() else { return };
        let canvas = renderer.canvas(2, 1).unwrap();
        let green = [0u8, 200, 0, 255].repeat(2);
        let layer = Rgba {
            width: 2,
            height: 1,
            bytes: &green,
        };
        renderer
            .draw(&canvas, &[Layer::Rgba(layer, Placement::canvas(2, 1))])
            .unwrap();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let texture = target(&renderer, format, (8, 6));
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.show(&canvas, &view, format, (8, 6)).unwrap();
        let got = read_texture(&renderer, &texture, (8, 6));
        for (row, line) in got.chunks(8 * 4).enumerate() {
            let expected: &[u8] = if (1..5).contains(&row) {
                &[0, 200, 0, 255]
            } else {
                &[0, 0, 0, 0]
            };
            for pixel in line.chunks(4) {
                assert_eq!(pixel, expected, "row {row}");
            }
        }
        assert!(renderer.show(&canvas, &view, format, (0, 6)).is_err());
    }
}
