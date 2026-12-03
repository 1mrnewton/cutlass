//! The cut passes: a clip's masks or selection keep part of the picture
//! drawn so far and clear the rest, as `cutlass_effects::apply_masks` and
//! `Selection::apply` multiply it on the CPU.
//!
//! The masks are `cutlass_effects`'s WGSL `mask_stack`: each shape, or a
//! drawn mask's picture from the atlas, joined by its mode. A selection is
//! its one-byte-a-pixel picture, read bilinearly at the clip point each
//! canvas pixel shows, as the CPU reads it.

use crate::pool::Bind;
use crate::stack::{STACK_BYTES, alpha_view, atlas_view, stack_bytes};
use cutlass_effects::{CanvasMasks, MASK_WGSL, STACK_WGSL};

use crate::CANVAS_FORMAT;

const SHADER: &str = include_str!("../shaders/cut.wgsl");

/// Bytes in the selection's uniform block.
const PARAMS: u64 = 80;

/// The mask stack's pass: the picture, the drawn masks' atlas, and the
/// stack.
const STACK_SHADER: &str = include_str!("../shaders/cut_stack.wgsl");

/// A selection placed on the canvas: its pixels, one byte each and nonzero
/// selected, and `frame`, which takes a canvas pixel centre to the clip
/// point it shows (-1 to 1 across the clip, y up), as a
/// [`cutlass_effects::MaskFrame`].
#[derive(Clone, Copy, Debug)]
pub struct Selected<'a> {
    pub width: u32,
    pub height: u32,
    pub alpha: &'a [u8],
    pub invert: bool,
    pub frame: cutlass_effects::MaskFrame,
}

pub(crate) struct Cuts {
    mask: wgpu::RenderPipeline,
    mask_layout: wgpu::BindGroupLayout,
    select: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    pool: std::sync::Arc<crate::pool::Pool>,
}

impl Cuts {
    pub(crate) fn new(device: &wgpu::Device, pool: std::sync::Arc<crate::pool::Pool>) -> Self {
        let source = format!("{SHADER}\n{MASK_WGSL}");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render cut"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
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
        let layout_with = |bytes: u64| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cutlass-render cut"),
                entries: &[
                    texture(0),
                    texture(1),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(bytes),
                        },
                        count: None,
                    },
                ],
            })
        };
        let layout = layout_with(PARAMS);
        let mask_layout = layout_with(STACK_BYTES);
        let stack_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cutlass-render cut stack"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{STACK_SHADER}\n{MASK_WGSL}\n{STACK_WGSL}").into(),
            ),
        });
        let pipeline = |module: &wgpu::ShaderModule,
                        layout: &wgpu::BindGroupLayout,
                        entry: &str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cutlass-render cut"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cutlass-render cut"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(entry),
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
            })
        };
        Self {
            pool,
            mask: pipeline(&stack_module, &mask_layout, "fs_stack"),
            select: pipeline(&module, &layout, "fs_select"),
            mask_layout,
            layout,
        }
    }

    /// `from` kept as much as `masks` keep, into `to`. Drawn masks whose
    /// pictures are larger than the device's textures are refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mask(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::TextureView,
        to: &wgpu::TextureView,
        masks: &CanvasMasks,
    ) -> Result<(), crate::RenderError> {
        let atlas = atlas_view(&self.pool, device, queue, masks)?;
        let uniform = stack_bytes(masks);
        self.draw(
            device,
            queue,
            encoder,
            (&self.mask, &self.mask_layout, STACK_BYTES),
            from,
            &atlas,
            to,
            &uniform,
        );
        Ok(())
    }

    /// `from` kept only where `selected` is, into `to`. A selection larger
    /// than the device's textures is refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        from: &wgpu::TextureView,
        to: &wgpu::TextureView,
        selected: &Selected<'_>,
    ) -> Result<(), crate::RenderError> {
        let (width, height) = (selected.width, selected.height);
        let view = alpha_view(&self.pool, device, queue, width, height, selected.alpha)?;
        let [a, b, c, d, e, f, g, h, i] = selected.frame;
        #[allow(clippy::cast_precision_loss)]
        let values = [
            a,
            b,
            c,
            d,
            e,
            f,
            0.0,
            if selected.invert { 1.0 } else { 0.0 },
            width as f32,
            height as f32,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            g,
            h,
            i,
            0.0,
        ];
        let uniform: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        self.draw(
            device,
            queue,
            encoder,
            (&self.select, &self.layout, PARAMS),
            from,
            &view,
            to,
            &uniform,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (pipeline, layout, bytes): (&wgpu::RenderPipeline, &wgpu::BindGroupLayout, u64),
        from: &wgpu::TextureView,
        selection: &wgpu::TextureView,
        to: &wgpu::TextureView,
        uniform: &[u8],
    ) {
        let buffer = self
            .pool
            .uniform(device, queue, "cutlass-render cut params", bytes, uniform);
        let group = self.pool.group(
            device,
            "cutlass-render cut",
            layout,
            &[
                (0, Bind::View(from)),
                (1, Bind::View(selection)),
                (2, Bind::Buffer(&buffer)),
            ],
        );
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cutlass-render cut"),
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests;
