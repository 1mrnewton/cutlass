use cutlass_effects::{
    ArtPicture, CanvasMask, CanvasMasks, DrawnMask, Mask, MaskMode, MaskShape, Selection,
    apply_drawn,
};
use cutlass_gpu::Placement;
use cutlass_model::Micros;

use crate::{Layer, RenderError, Renderer, Rgba, Selected};

fn renderer() -> Option<Renderer> {
    let renderer = Renderer::for_test().expect("a GPU is required");
    if renderer.is_none() {
        eprintln!("skipped: no GPU");
    }
    renderer
}

const SIZE: (u32, u32) = (40, 28);
/// The shape of a clip that fills it.
const ASPECT: f32 = 40.0 / 28.0;

/// Canvas pixels to the frame of a clip that fills the canvas: -1 to 1
/// across, 1 at the top to -1 at the bottom.
fn full_frame(size: (u32, u32)) -> cutlass_effects::MaskFrame {
    cutlass_effects::flat_frame([
        2.0 / size.0 as f32,
        0.0,
        -1.0,
        0.0,
        -2.0 / size.1 as f32,
        1.0,
    ])
}

/// A clip that fills the canvas, half of it half clear.
fn scene() -> Vec<u8> {
    (0..SIZE.0 * SIZE.1)
        .flat_map(|index| {
            let x = index % SIZE.0;
            if x.is_multiple_of(2) {
                [200, 120, 40, 255]
            } else {
                [60, 50, 100, 128]
            }
        })
        .collect()
}

fn draw(renderer: &Renderer, layer: Layer<'_>) -> Result<Vec<u8>, RenderError> {
    let canvas = renderer.canvas(SIZE.0, SIZE.1)?;
    let bytes = scene();
    let picture = Rgba {
        width: SIZE.0,
        height: SIZE.1,
        bytes: &bytes,
    };
    renderer.draw(
        &canvas,
        &[
            Layer::Rgba(picture, Placement::canvas(SIZE.0, SIZE.1)),
            layer,
        ],
    )?;
    renderer.read(&canvas)
}

fn within(label: &str, got: &[u8], expected: &[u8]) {
    assert_eq!(got.len(), expected.len());
    for (index, (a, b)) in got.iter().zip(expected).enumerate() {
        assert!(
            a.abs_diff(*b) <= 1,
            "{label}: byte {index} is {a}, the CPU has {b}"
        );
    }
}

fn to_clip(frame: cutlass_effects::MaskFrame) -> impl Fn(f32, f32) -> Option<(f32, f32)> {
    move |x, y| cutlass_effects::frame_point(frame, x, y)
}

#[test]
fn a_clip_mask_cuts_as_the_cpu_does() {
    let Some(renderer) = renderer() else { return };
    let frame = full_frame(SIZE);
    for (index, shape) in MaskShape::ALL.into_iter().enumerate() {
        let mask = Mask {
            rotation: 15.0,
            feather: 0.3,
            round: 0.5,
            invert: index % 2 == 0,
            ..Mask::new(shape)
        };
        let mut expected = scene();
        mask.apply(ASPECT, &mut expected, SIZE.0, to_clip(frame));
        assert_ne!(expected, scene(), "{shape:?} cuts something");
        let masks = CanvasMask {
            mask,
            frame,
            aspect: ASPECT,
        }
        .into();
        let got = draw(&renderer, Layer::Cut(&masks)).expect("draw");
        within(&format!("{shape:?}"), &got, &expected);
    }
}

/// Canvas pixels to the frame of a clip seen at an angle: the full frame
/// over a divisor that grows across the canvas by `slope` a pixel, so the
/// clip's frame is squeezed toward one side, and with a negative slope is
/// behind the camera past where the divisor reaches 0.
fn tilted_frame(slope: f32) -> cutlass_effects::MaskFrame {
    let [a, b, c, d, e, f, ..] = full_frame(SIZE);
    // ((a x + c) / w, (e y + f) / w) with w = 1 + slope x: multiply the
    // rows through so the point stays the flat one at x = 0.
    [a, b, c, d, e, f, slope, 0.0, 1.0]
}

/// Through a frame that divides, masks and selections cut on the GPU as on
/// the CPU, and keep nothing behind the camera.
#[test]
fn a_mask_and_a_selection_on_a_clip_at_an_angle_cut_as_the_cpu_does() {
    let Some(renderer) = renderer() else { return };
    for slope in [0.02_f32, -0.03] {
        let frame = tilted_frame(slope);
        for (index, shape) in [MaskShape::Circle, MaskShape::Rectangle]
            .into_iter()
            .enumerate()
        {
            let mask = Mask {
                rotation: 10.0,
                feather: 0.2,
                invert: index == 1,
                ..Mask::new(shape)
            };
            let mut expected = scene();
            mask.apply(ASPECT, &mut expected, SIZE.0, to_clip(frame));
            let masks = CanvasMask {
                mask,
                frame,
                aspect: ASPECT,
            }
            .into();
            let got = draw(&renderer, Layer::Cut(&masks)).expect("draw");
            within(&format!("{shape:?} at {slope}"), &got, &expected);
            if slope < 0.0 {
                // Past x = 33 the divisor is 0 or less: nothing is kept.
                for y in 0..SIZE.1 as usize {
                    for x in 34..SIZE.0 as usize {
                        let at = (y * SIZE.0 as usize + x) * 4;
                        assert_eq!(&got[at..at + 4], &[0, 0, 0, 0], "{x} {y}");
                    }
                }
            }
        }
        let (w, h) = (6u32, 6u32);
        let alpha: Vec<u8> = (0..w * h)
            .map(|i| if i % 5 < 3 { 255 } else { 0 })
            .collect();
        for invert in [false, true] {
            let selection = Selection {
                invert,
                ..Selection::from_alpha(w, h, &alpha, Micros(0)).expect("selection")
            };
            let mut expected = scene();
            selection.apply(&mut expected, SIZE.0, to_clip(frame));
            let decoded = selection.alpha().expect("alpha");
            let got = draw(
                &renderer,
                Layer::Select(Selected {
                    width: w,
                    height: h,
                    alpha: &decoded,
                    invert,
                    frame,
                }),
            )
            .expect("draw");
            within(&format!("selection {invert} at {slope}"), &got, &expected);
        }
    }
}

#[test]
fn a_selection_cuts_as_the_cpu_does_at_any_size() {
    let Some(renderer) = renderer() else { return };
    // A diagonal object on a frame of another size than the canvas, so
    // its edge is read between pixels.
    let (w, h) = (17u32, 9u32);
    let alpha: Vec<u8> = (0..w * h)
        .map(|index| {
            let (x, y) = (index % w, index / w);
            if x + y > 8 && x < 14 { 255 } else { 0 }
        })
        .collect();
    let frame = full_frame(SIZE);
    for invert in [false, true] {
        let selection = Selection {
            invert,
            ..Selection::from_alpha(w, h, &alpha, Micros(0)).expect("selection")
        };
        let mut expected = scene();
        selection.apply(&mut expected, SIZE.0, to_clip(frame));
        let decoded = selection.alpha().expect("alpha");
        let got = draw(
            &renderer,
            Layer::Select(Selected {
                width: w,
                height: h,
                alpha: &decoded,
                invert,
                frame,
            }),
        )
        .expect("draw");
        within(&format!("invert {invert}"), &got, &expected);
    }
}

#[test]
fn a_selection_off_the_clip_clears_it() {
    let Some(renderer) = renderer() else { return };
    // The clip sits far to the right of the canvas.
    let mut frame = full_frame(SIZE);
    frame[2] -= 5.0;
    let alpha = [255u8; 4];
    let got = draw(
        &renderer,
        Layer::Select(Selected {
            width: 2,
            height: 2,
            alpha: &alpha,
            invert: false,
            frame,
        }),
    )
    .expect("draw");
    assert!(got.iter().all(|byte| *byte == 0));
}

#[test]
fn a_selection_whose_bytes_do_not_match_its_size_is_refused() {
    let Some(renderer) = renderer() else { return };
    let alpha = [255u8; 3];
    let result = draw(
        &renderer,
        Layer::Select(Selected {
            width: 2,
            height: 2,
            alpha: &alpha,
            invert: false,
            frame: full_frame(SIZE),
        }),
    );
    assert!(matches!(
        result,
        Err(RenderError::Bytes {
            expected: 4,
            actual: 3
        })
    ));
    let empty = draw(
        &renderer,
        Layer::Select(Selected {
            width: 0,
            height: 2,
            alpha: &[],
            invert: false,
            frame: full_frame(SIZE),
        }),
    );
    assert!(matches!(empty, Err(RenderError::Size { .. })));
}

#[test]
fn a_cut_on_a_shrunk_canvas_lands_where_it_does_on_the_full_one() {
    let Some(renderer) = renderer() else { return };
    // Keep the left half of the clip only.
    let mask = CanvasMask {
        mask: Mask {
            rotation: 90.0,
            ..Mask::new(MaskShape::Linear)
        },
        frame: full_frame(SIZE),
        aspect: ASPECT,
    }
    .into();
    let half = crate::preview_size(SIZE, 0.5);
    let canvas = renderer.canvas(half.0, half.1).expect("canvas");
    let bytes = scene();
    let picture = Rgba {
        width: SIZE.0,
        height: SIZE.1,
        bytes: &bytes,
    };
    renderer
        .draw_scaled(
            &canvas,
            &[
                Layer::Rgba(picture, Placement::canvas(SIZE.0, SIZE.1)),
                Layer::Cut(&mask),
            ],
            SIZE,
        )
        .expect("draw");
    let got = renderer.read(&canvas).expect("read");
    let full = draw(&renderer, Layer::Cut(&mask)).expect("draw");
    for row in 0..half.1 {
        for column in [1, half.0 - 2] {
            let small = got[((row * half.0 + column) * 4 + 3) as usize];
            let big = full[(((row * 2) * SIZE.0 + column * 2) * 4 + 3) as usize];
            assert_eq!(small == 0, big == 0, "row {row} column {column}");
        }
    }
    // One side is kept and the other cleared.
    assert_ne!(got[3] > 0, got[((half.0 - 1) * 4 + 3) as usize] > 0);
}

/// A soft round blot, `side` pixels square, reaching `reach` past its box.
fn blot(side: u32, reach: f32) -> ArtPicture {
    let alpha: Vec<u8> = (0..side * side)
        .map(|index| {
            let (x, y) = ((index % side) as f32, (index / side) as f32);
            let middle = side as f32 / 2.0;
            let far = ((x - middle).powi(2) + (y - middle * 0.8).powi(2)).sqrt() / middle;
            ((1.0 - far).clamp(0.0, 1.0) * 255.0) as u8
        })
        .collect();
    ArtPicture {
        width: side,
        height: side,
        alpha: alpha.into(),
        reach,
    }
}

/// Shapes and drawn pictures in each mode, as stacks of one to four.
fn stacks() -> Vec<Vec<DrawnMask>> {
    let circle = DrawnMask::shape(Mask {
        x: -0.3,
        feather: 0.2,
        ..Mask::new(MaskShape::Circle)
    });
    let star = |mode| {
        DrawnMask::shape(Mask {
            x: 0.25,
            y: 0.1,
            rotation: 12.0,
            mode,
            ..Mask::new(MaskShape::Star)
        })
    };
    let drawn = |mode, invert| DrawnMask {
        mask: Mask {
            x: 0.1,
            width: 0.6,
            height: 0.7,
            rotation: -20.0,
            mode,
            invert,
            ..Mask::new(MaskShape::Pen)
        },
        art: Some(blot(23, 1.25)),
    };
    let rectangle = DrawnMask::shape(Mask {
        width: 0.8,
        height: 0.3,
        round: 0.5,
        mode: MaskMode::Intersect,
        ..Mask::new(MaskShape::Rectangle)
    });
    vec![
        vec![drawn(MaskMode::Add, false)],
        vec![circle.clone(), star(MaskMode::Add)],
        vec![circle.clone(), star(MaskMode::Subtract)],
        vec![circle.clone(), star(MaskMode::Intersect)],
        vec![star(MaskMode::Subtract), drawn(MaskMode::Add, true)],
        vec![
            circle.clone(),
            drawn(MaskMode::Add, false),
            star(MaskMode::Subtract),
            rectangle,
        ],
        // A drawn mask with no picture yet keeps nothing.
        vec![circle, DrawnMask::shape(Mask::new(MaskShape::Brush))],
    ]
}

#[test]
fn a_stack_of_masks_cuts_as_the_cpu_does() {
    let Some(renderer) = renderer() else { return };
    let frame = full_frame(SIZE);
    for (index, masks) in stacks().into_iter().enumerate() {
        let mut expected = scene();
        apply_drawn(&masks, ASPECT, &mut expected, SIZE.0, to_clip(frame));
        assert_ne!(expected, scene(), "stack {index} cuts something");
        let stack = CanvasMasks {
            masks,
            frame,
            aspect: ASPECT,
        };
        let got = draw(&renderer, Layer::Cut(&stack)).expect("draw");
        within(&format!("stack {index}"), &got, &expected);
    }
}

#[test]
fn a_drawn_mask_larger_than_the_device_is_refused() {
    let Some(renderer) = renderer() else { return };
    let side = 1 << 17;
    let stack = CanvasMasks {
        masks: vec![DrawnMask {
            mask: Mask::new(MaskShape::Pen),
            art: Some(ArtPicture {
                width: side,
                height: 1,
                alpha: vec![255; side as usize].into(),
                reach: 1.0,
            }),
        }],
        frame: full_frame(SIZE),
        aspect: ASPECT,
    };
    let result = draw(&renderer, Layer::Cut(&stack));
    assert!(
        matches!(result, Err(RenderError::Size { .. })),
        "{result:?}"
    );
}
