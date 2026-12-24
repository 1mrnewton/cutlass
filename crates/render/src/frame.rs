//! Eval's frame layers as render layers, so every shell draws a frame the
//! same way.

use cutlass_eval::{FrameLayers, GpuSource, YuvSamples};

use crate::{Canvas, Layer, Planes, RenderError, Renderer, Rgba};

impl Renderer {
    /// Clear `canvas` and draw `frame`, which must be the canvas's size.
    pub fn draw_frame(&self, canvas: &Canvas, frame: &FrameLayers) -> Result<(), RenderError> {
        if canvas.size() != (frame.width, frame.height) {
            return Err(RenderError::Size {
                width: frame.width,
                height: frame.height,
            });
        }
        self.draw(canvas, &layers_of(frame)?)
    }

    /// Clear `canvas` and draw `frame` scaled to fit it: the preview at a
    /// lower quality, or an export larger than the project, every layer
    /// laid out as on the full canvas and sampled once per canvas pixel.
    pub fn draw_frame_scaled(
        &self,
        canvas: &Canvas,
        frame: &FrameLayers,
    ) -> Result<(), RenderError> {
        self.draw_scaled(canvas, &layers_of(frame)?, (frame.width, frame.height))
    }
}

/// The render layers for `frame`, a compound's child frame included.
fn layers_of(frame: &FrameLayers) -> Result<Vec<Layer<'_>>, RenderError> {
    let mut layers = Vec::with_capacity(frame.layers.len());
    for layer in &frame.layers {
        layers.push(match &layer.source {
            GpuSource::Yuv {
                width,
                height,
                samples,
                tone,
            } => {
                let planes = match samples {
                    YuvSamples::Bytes(bytes) => Planes::packed(*width, *height, bytes)?,
                    YuvSamples::Planar { bytes, layout } => {
                        Planes::planar(*width, *height, bytes, *layout)?
                    }
                    YuvSamples::Surface(surface) => Planes::surface(surface, *width, *height),
                }
                .with_tone(*tone);
                match layer.backdrop {
                    Some(backdrop) => Layer::YuvOverBlur {
                        planes,
                        placement: layer.placement,
                        cover: backdrop.cover,
                        radius: backdrop.radius,
                    },
                    None => Layer::Yuv(planes, layer.placement),
                }
            }
            GpuSource::Rgba(picture) => Layer::Rgba(
                Rgba {
                    width: picture.width(),
                    height: picture.height(),
                    bytes: picture.rgba(),
                },
                layer.placement,
            ),
            GpuSource::Nested(child) => Layer::Nested {
                layers: layers_of(child)?,
                size: (child.width, child.height),
                placement: layer.placement,
                blur: layer
                    .backdrop
                    .map(|backdrop| (backdrop.cover, backdrop.radius)),
            },
            GpuSource::Effect(steps, mask) => Layer::Effect(steps, mask.as_ref()),
            GpuSource::Glass { steps, glass } => Layer::Glass { steps, glass },
            GpuSource::BodyEffect {
                steps,
                subject,
                mask,
            } => {
                if (subject.width, subject.height) != (frame.width, frame.height) {
                    return Err(RenderError::Size {
                        width: subject.width,
                        height: subject.height,
                    });
                }
                Layer::BodyEffect {
                    steps,
                    subject: layers_of(subject)?,
                    mask: mask.as_ref(),
                }
            }
            GpuSource::Colour { colour, seed, mask } => Layer::Colour {
                colour,
                seed: *seed,
                mask: mask.as_ref(),
            },
            GpuSource::Cut(mask) => Layer::Cut(mask),
            GpuSource::Select(cut) => Layer::Select(crate::Selected {
                width: cut.width,
                height: cut.height,
                alpha: &cut.alpha,
                invert: cut.invert,
                frame: cut.frame,
            }),
            GpuSource::Package(pass) => Layer::Package(pass),
            GpuSource::Edge(field) => Layer::Edge(*field),
            GpuSource::Defocus(field) => Layer::Defocus(*field),
            GpuSource::MoveBlur(field) => Layer::MoveBlur(field),
            GpuSource::Relight { depth, lighting } => Layer::Relight(crate::Relit {
                depth: Rgba {
                    width: depth.width(),
                    height: depth.height(),
                    bytes: depth.rgba(),
                },
                lighting,
            }),
            GpuSource::Retouch(retouch) => Layer::Retouch(retouch),
            GpuSource::Vector(scene) => Layer::Vector {
                scene,
                placement: layer.placement,
            },
            GpuSource::Model(model) => {
                if model.view.canvas != (frame.width, frame.height) {
                    return Err(RenderError::Size {
                        width: model.view.canvas.0,
                        height: model.view.canvas.1,
                    });
                }
                Layer::Model {
                    frame: model,
                    opacity: layer.placement.opacity,
                }
            }
            GpuSource::Blend { mode, layers } => {
                if (layers.width, layers.height) != (frame.width, frame.height) {
                    return Err(RenderError::Size {
                        width: layers.width,
                        height: layers.height,
                    });
                }
                Layer::Blend {
                    mode: *mode,
                    layers: layers_of(layers)?,
                }
            }
            GpuSource::Erase(layers) => {
                if (layers.width, layers.height) != (frame.width, frame.height) {
                    return Err(RenderError::Size {
                        width: layers.width,
                        height: layers.height,
                    });
                }
                Layer::Erase(layers_of(layers)?)
            }
            GpuSource::Matte {
                layers,
                mode,
                invert,
            } => {
                if (layers.width, layers.height) != (frame.width, frame.height) {
                    return Err(RenderError::Size {
                        width: layers.width,
                        height: layers.height,
                    });
                }
                Layer::Matte {
                    layers: layers_of(layers)?,
                    luma: *mode == cutlass_eval::MatteMode::Luma,
                    invert: *invert,
                }
            }
            GpuSource::Transition {
                kind,
                t,
                outgoing,
                incoming,
            } => {
                for side in [outgoing, incoming] {
                    if (side.width, side.height) != (frame.width, frame.height) {
                        return Err(RenderError::Size {
                            width: side.width,
                            height: side.height,
                        });
                    }
                }
                Layer::ClipTransition {
                    kind: *kind,
                    t: *t,
                    outgoing: layers_of(outgoing)?,
                    incoming: layers_of(incoming)?,
                }
            }
        });
    }
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use cutlass_eval::{FrameLayers, GpuLayer, GpuSource};
    use cutlass_gpu::Placement;
    use cutlass_picture::CpuBytes;

    use crate::{RenderError, Renderer};

    fn renderer() -> Option<Renderer> {
        let renderer = Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    /// Four opaque pixels a row, in two rows: red, green, blue, white, then
    /// the same backwards.
    fn pixels() -> Vec<u8> {
        let row = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 255],
        ];
        let mut bytes: Vec<u8> = row.iter().flatten().copied().collect();
        bytes.extend(row.iter().rev().flatten());
        bytes
    }

    fn picture_layer(width: u32, height: u32, rgba: Vec<u8>) -> GpuLayer {
        GpuLayer {
            source: GpuSource::Rgba(CpuBytes::new(width, height, rgba).expect("bytes")),
            placement: Placement::canvas(width, height),
            backdrop: None,
        }
    }

    #[test]
    fn an_erase_takes_away_what_its_layers_cover() {
        let Some(renderer) = renderer() else {
            return;
        };
        // Clear on the left half, opaque on the right, half clear in the
        // last column.
        let mut cover = Vec::new();
        for _ in 0..2 {
            cover.extend([[0, 0, 0, 0], [0, 0, 0, 0], [9, 9, 9, 255], [4, 4, 4, 128]]);
        }
        let frame = FrameLayers {
            width: 4,
            height: 2,
            layers: vec![
                picture_layer(4, 2, pixels()),
                GpuLayer {
                    source: GpuSource::Erase(Box::new(FrameLayers {
                        width: 4,
                        height: 2,
                        layers: vec![picture_layer(4, 2, cover.concat())],
                    })),
                    placement: Placement::canvas(4, 2),
                    backdrop: None,
                },
            ],
        };
        let canvas = renderer.canvas(4, 2).expect("canvas");
        renderer.draw_frame(&canvas, &frame).expect("draw");
        let drawn = renderer.read(&canvas).expect("read");
        let at = |x: usize, y: usize| &drawn[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
        let before = pixels();
        for y in 0..2 {
            assert_eq!(at(0, y), &before[y * 16..y * 16 + 4], "left stays");
            assert_eq!(at(2, y), [0, 0, 0, 0], "covered is gone");
            assert!(at(3, y)[3].abs_diff(127) <= 1, "half covered is half gone");
        }
    }

    #[test]
    fn a_frame_of_layers_draws_pixel_for_pixel() {
        let Some(renderer) = renderer() else {
            return;
        };
        let frame = FrameLayers {
            width: 4,
            height: 2,
            layers: vec![picture_layer(4, 2, pixels())],
        };
        let canvas = renderer.canvas(4, 2).expect("canvas");
        renderer.draw_frame(&canvas, &frame).expect("draw");
        assert_eq!(renderer.read(&canvas).expect("read"), pixels());
    }

    #[test]
    fn a_frame_shrunk_to_half_keeps_its_layout() {
        let Some(renderer) = renderer() else {
            return;
        };
        // Red on the left half of an 8 by 4 frame, blue on the right.
        let rgba: Vec<u8> = (0..8 * 4)
            .flat_map(|index| {
                if index % 8 < 4 {
                    [255, 0, 0, 255]
                } else {
                    [0, 0, 255, 255]
                }
            })
            .collect();
        let frame = FrameLayers {
            width: 8,
            height: 4,
            layers: vec![picture_layer(8, 4, rgba)],
        };
        let (width, height) = crate::preview_size((8, 4), 0.5);
        assert_eq!((width, height), (4, 2));
        let canvas = renderer.canvas(width, height).expect("canvas");
        renderer.draw_frame_scaled(&canvas, &frame).expect("draw");
        let got = renderer.read(&canvas).expect("read");
        for (index, pixel) in got.chunks(4).enumerate() {
            let expected = if index % 4 < 2 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(pixel, expected, "pixel {index}");
        }
    }

    #[test]
    fn a_compound_child_draws_on_its_own_canvas_first() {
        let Some(renderer) = renderer() else {
            return;
        };
        let child = FrameLayers {
            width: 4,
            height: 2,
            layers: vec![picture_layer(4, 2, pixels())],
        };
        let frame = FrameLayers {
            width: 4,
            height: 2,
            layers: vec![GpuLayer {
                source: GpuSource::Nested(Box::new(child)),
                placement: Placement::canvas(4, 2),
                backdrop: None,
            }],
        };
        let canvas = renderer.canvas(4, 2).expect("canvas");
        renderer.draw_frame(&canvas, &frame).expect("draw");
        assert_eq!(renderer.read(&canvas).expect("read"), pixels());
    }

    #[test]
    fn an_effect_layer_runs_over_the_layers_before_it() {
        let Some(renderer) = renderer() else {
            return;
        };
        let invert = cutlass_effects::Step::new(cutlass_effects::Block::Invert, {
            let mut values = [0.0; cutlass_effects::MAX_VALUES];
            values[0] = 1.0;
            values
        });
        let frame = FrameLayers {
            width: 4,
            height: 2,
            layers: vec![
                picture_layer(4, 2, pixels()),
                GpuLayer {
                    source: GpuSource::Effect(vec![invert], None),
                    placement: Placement::canvas(4, 2),
                    backdrop: None,
                },
            ],
        };
        let canvas = renderer.canvas(4, 2).expect("canvas");
        renderer.draw_frame(&canvas, &frame).expect("draw");
        let expected: Vec<u8> = pixels()
            .chunks(4)
            .flat_map(|pixel| [255 - pixel[0], 255 - pixel[1], 255 - pixel[2], pixel[3]])
            .collect();
        assert_eq!(renderer.read(&canvas).expect("read"), expected);
    }

    #[test]
    fn a_masked_effect_shows_only_inside_its_shape_as_the_cpu_draws_it() {
        let Some(renderer) = renderer() else {
            return;
        };
        let (width, height) = (48u32, 32u32);
        let invert = cutlass_effects::Step::new(cutlass_effects::Block::Invert, {
            let mut values = [0.0; cutlass_effects::MAX_VALUES];
            values[0] = 1.0;
            values
        });
        let grey: Vec<u8> = [200, 200, 200, 255].repeat((width * height) as usize);
        // Canvas pixels to the frame a full-canvas layer has: -1 to 1 across,
        // 1 at the top to -1 at the bottom.
        let frame = cutlass_effects::flat_frame([
            2.0 / width as f32,
            0.0,
            -1.0,
            0.0,
            -2.0 / height as f32,
            1.0,
        ]);
        for (index, shape) in cutlass_effects::MaskShape::ALL.into_iter().enumerate() {
            let mask = cutlass_effects::CanvasMask {
                mask: cutlass_effects::Mask {
                    rotation: 20.0,
                    feather: 0.3,
                    round: 0.4,
                    invert: index % 2 == 1,
                    ..cutlass_effects::Mask::new(shape)
                },
                frame,
                aspect: width as f32 / height as f32,
            };
            let layers = FrameLayers {
                width,
                height,
                layers: vec![
                    picture_layer(width, height, grey.clone()),
                    GpuLayer {
                        source: GpuSource::Effect(vec![invert], Some(mask.into())),
                        placement: Placement::canvas(width, height),
                        backdrop: None,
                    },
                ],
            };
            let canvas = renderer.canvas(width, height).expect("canvas");
            renderer.draw_frame(&canvas, &layers).expect("draw");
            let drawn = renderer.read(&canvas).expect("read");
            let mut inside = 0;
            for (at, pixel) in drawn.chunks(4).enumerate() {
                let x = (at as u32 % width) as f32 + 0.5;
                let y = (at as u32 / width) as f32 + 0.5;
                let keep = mask.coverage_at(x, y);
                let expected = 200.0 + (55.0 - 200.0) * keep;
                assert!(
                    (f32::from(pixel[0]) - expected).abs() <= 3.0,
                    "{shape:?} at ({x}, {y}): {} against {expected}",
                    pixel[0]
                );
                assert_eq!(pixel[3], 255);
                inside += usize::from(keep > 0.5);
            }
            assert!(inside > 0 && inside < drawn.len() / 4, "{shape:?} splits");
        }
    }

    /// A 100 by 100 glass square in the middle of a 200 by 200 canvas over
    /// `backdrop`, with `look` as (bend, shine, split), lit from the upper
    /// left; what the canvas shows.
    fn through_glass(renderer: &Renderer, backdrop: &[u8], look: (f32, f32, f32)) -> Vec<u8> {
        let shape = cutlass_model::MaterialShape::preset(
            "pane".into(),
            cutlass_model::ShapeKind::Rectangle,
            100.0,
            100.0,
        );
        let glass = cutlass_eval::GlassPass {
            field: cutlass_eval::glass_field(&shape).expect("a field"),
            // Canvas pixels to the square's box: -1 to 1 across, y up.
            frame: cutlass_effects::flat_frame([0.02, 0.0, -2.0, 0.0, -0.02, 2.0]),
            half: [50.0, 50.0],
            edge: 0.4,
            bend: look.0,
            shine: look.1,
            split: look.2,
            light: 135.0,
        };
        let frame = FrameLayers {
            width: 200,
            height: 200,
            layers: vec![
                picture_layer(200, 200, backdrop.to_vec()),
                GpuLayer {
                    source: GpuSource::Glass {
                        steps: Vec::new(),
                        glass: Box::new(glass),
                    },
                    placement: Placement::canvas(200, 200),
                    backdrop: None,
                },
            ],
        };
        let canvas = renderer.canvas(200, 200).expect("canvas");
        renderer.draw_frame(&canvas, &frame).expect("draw");
        renderer.read(&canvas).expect("read")
    }

    #[test]
    fn glass_bends_only_near_its_edge_and_lights_the_rim_facing_the_light() {
        let Some(renderer) = renderer() else {
            return;
        };
        let at = |x: usize, y: usize| (y * 200 + x) * 4;
        // Upright stripes 6 pixels wide, black and white.
        let stripes: Vec<u8> = (0..200 * 200)
            .flat_map(|index| {
                let value = if (index % 200) / 6 % 2 == 0 { 0 } else { 255 };
                [value, value, value, 255]
            })
            .collect();
        // Glass that does nothing leaves the picture as it was.
        let none = through_glass(&renderer, &stripes, (0.0, 0.0, 0.0));
        let off = none
            .iter()
            .zip(&stripes)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(off <= 2, "nothing changed, but {off}");

        let bent = through_glass(&renderer, &stripes, (1.0, 0.0, 0.0));
        let differs = |x: usize, y: usize| bent[at(x, y)].abs_diff(stripes[at(x, y)]) > 40;
        // Outside the square, and in its flat middle, the stripes are where
        // they were.
        for x in (0..48).chain(152..200) {
            assert!(!differs(x, 100), "outside, at {x}");
        }
        for x in 80..120 {
            assert!(!differs(x, 100), "flat middle, at {x}");
        }
        // On the curved rim they are read from further in.
        let moved = (51..65).filter(|&x| differs(x, 100)).count();
        assert!(moved >= 4, "only {moved} of the rim's pixels moved");

        // Shine on a grey picture: the rim lights, the top edge (facing
        // the light at the upper left) more than the bottom one, and the
        // middle stays grey.
        let grey: Vec<u8> = [120, 120, 120, 255].repeat(200 * 200);
        let lit = through_glass(&renderer, &grey, (0.0, 1.0, 0.0));
        let top = lit[at(100, 50)];
        let bottom = lit[at(100, 149)];
        assert!(top > 200, "the lit rim is bright, not {top}");
        assert!(
            bottom > 120 && bottom < top,
            "the far rim {bottom} is dimmer than {top}"
        );
        assert!(
            lit[at(100, 100)].abs_diff(120) <= 2,
            "the middle is {}",
            lit[at(100, 100)]
        );
        assert!(lit[at(20, 20)].abs_diff(120) <= 1);
    }

    #[test]
    fn a_frame_and_a_canvas_of_different_sizes_draw_nothing() {
        let Some(renderer) = renderer() else {
            return;
        };
        let canvas = renderer.canvas(4, 2).expect("canvas");
        let blank = renderer.read(&canvas).expect("read");
        let frame = FrameLayers {
            width: 2,
            height: 4,
            layers: vec![picture_layer(2, 4, pixels())],
        };
        assert!(matches!(
            renderer.draw_frame(&canvas, &frame),
            Err(RenderError::Size {
                width: 2,
                height: 4
            })
        ));
        assert_eq!(renderer.read(&canvas).expect("read"), blank);
    }
}
