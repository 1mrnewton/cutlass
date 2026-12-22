//! Body effects: blocks that read the subject of the clip their effect is
//! bound to, the person or thing its matte keeps.
//!
//! The subject is a picture the size of the canvas whose alpha is how much
//! of each pixel the matte keeps, placed as the clip is. A draw with no
//! subject binds a blank picture one pixel wide, and every block here then
//! leaves the picture as it is. The blocks find the subject's edge by
//! looking round each pixel in rings ([`BODY`]'s `subject_near`), so a soft
//! matte gives a soft distance and nothing is kept between frames.
//!
//! The clip's own frame is marked in the subject too, faintly: its alpha
//! there is at least [`cutlass_effects::SUBJECT_FRAME`]. Outside the frame
//! nothing is lit, so a person the frame's edge cuts through gets no line
//! along that edge.

/// The subject's binding and the body blocks, after the effect module's
/// own WGSL and the drawn blocks' helpers it uses.
pub(crate) const BODY: &str = concat!(
    include_str!("../shaders/effects/body.wgsl"),
    "\n",
    include_str!("../shaders/effects/body/waves.wgsl"),
    "\n",
    include_str!("../shaders/effects/body/middle.wgsl"),
    "\n",
    include_str!("../shaders/effects/body/trace.wgsl"),
    "\n",
    include_str!("../shaders/effects/body/dust.wgsl"),
    "\n",
);

#[cfg(test)]
mod tests {
    use cutlass_effects::{Block, MAX_VALUES, Step};
    use cutlass_gpu::Placement;

    use crate::{Layer, Renderer, Rgba};

    const SIDE: u32 = 64;
    const GREY: u8 = 40;

    fn renderer() -> Option<Renderer> {
        let renderer = Renderer::for_test().expect("a GPU is required");
        if renderer.is_none() {
            eprintln!("skipped: no GPU");
        }
        renderer
    }

    fn step(block: Block, set: &[(usize, f32)]) -> Step {
        let mut values = [0.0; MAX_VALUES];
        for (slot, param) in values.iter_mut().zip(block.params()) {
            *slot = param.default;
        }
        for (index, value) in set {
            values[*index] = *value;
        }
        Step::new(block, values)
    }

    /// A `SIDE` square of one opaque grey, or clear.
    fn flat(alpha: u8) -> Vec<u8> {
        let level = if alpha == 0 { 0 } else { GREY };
        [level, level, level, alpha].repeat((SIDE * SIDE) as usize)
    }

    /// A white disc of `radius` pixels in the middle, clear round it.
    fn disc(radius: f32) -> Vec<u8> {
        let mut bytes = vec![0_u8; (SIDE * SIDE * 4) as usize];
        let middle = SIDE as f32 / 2.0;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let d =
                    ((x as f32 + 0.5 - middle).powi(2) + (y as f32 + 0.5 - middle).powi(2)).sqrt();
                let a = (radius - d + 0.5).clamp(0.0, 1.0);
                let at = ((y * SIDE + x) * 4) as usize;
                let v = (a * 255.0).round() as u8;
                bytes[at..at + 4].copy_from_slice(&[v, v, v, v]);
            }
        }
        bytes
    }

    fn picture(bytes: &[u8]) -> Layer<'_> {
        Layer::Rgba(
            Rgba {
                width: SIDE,
                height: SIDE,
                bytes,
            },
            Placement::canvas(SIDE, SIDE),
        )
    }

    /// The whole canvas marked faintly as the clip's frame.
    fn frame() -> Layer<'static> {
        static OPAQUE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
        let bytes = OPAQUE.get_or_init(|| [0, 0, 0, 255].repeat((SIDE * SIDE) as usize));
        Layer::Rgba(
            Rgba {
                width: SIDE,
                height: SIDE,
                bytes,
            },
            Placement {
                opacity: f64::from(cutlass_effects::SUBJECT_FRAME),
                ..Placement::canvas(SIDE, SIDE)
            },
        )
    }

    /// `under` with `steps` run over it, reading `subject` when there is
    /// one.
    fn draw(renderer: &Renderer, under: &[u8], subject: Option<&[u8]>, steps: &[Step]) -> Vec<u8> {
        let canvas = renderer.canvas(SIDE, SIDE).expect("canvas");
        let effect = match subject {
            Some(subject) => Layer::BodyEffect {
                steps,
                subject: vec![frame(), picture(subject)],
                mask: None,
            },
            None => Layer::Effect(steps, None),
        };
        renderer
            .draw(&canvas, &[picture(under), effect])
            .expect("draw");
        renderer.read(&canvas).expect("read")
    }

    fn at(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
        let i = ((y * SIDE + x) * 4) as usize;
        [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
    }

    fn body_steps() -> Vec<Step> {
        vec![
            step(Block::SubjectOutline, &[]),
            step(Block::SubjectAura, &[]),
            step(Block::SubjectFlames, &[]),
            step(Block::SubjectSparks, &[(3, 2.0)]),
            step(Block::SubjectEcho, &[]),
            step(Block::SubjectWaves, &[(3, 1.0)]),
            step(Block::SubjectTrace, &[(1, 1.4)]),
            step(Block::SubjectDust, &[(0, 0.5)]),
        ]
    }

    #[test]
    fn body_blocks_with_no_subject_leave_the_picture_alone() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        for one in body_steps() {
            let got = draw(&renderer, &grey, None, &[one]);
            assert!(
                got.iter().zip(&grey).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{:?} drew without a subject",
                one.block
            );
            // A subject that keeps nothing is no subject either.
            let got = draw(&renderer, &grey, Some(&flat(0)), &[one]);
            assert!(
                got.iter().zip(&grey).all(|(a, b)| a.abs_diff(*b) <= 1),
                "{:?} drew round an empty subject",
                one.block
            );
        }
    }

    #[test]
    fn an_outline_lights_a_ring_just_outside_the_subject() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let subject = disc(16.0);
        // A 3 pixel line, no glow, no gap.
        let outline = step(Block::SubjectOutline, &[(1, 3.0 / 64.0), (2, 0.0)]);
        let got = draw(&renderer, &grey, Some(&subject), &[outline]);
        let middle = SIDE / 2;
        // Inside the subject and far from it, the picture as it was.
        assert!(at(&got, middle, middle)[0].abs_diff(GREY) <= 1);
        assert!(at(&got, 2, 2)[0].abs_diff(GREY) <= 1);
        // Just outside the edge, on all four sides, the line's light.
        for (x, y) in [
            (middle + 17, middle),
            (middle - 18, middle),
            (middle, middle + 17),
            (middle, middle - 18),
        ] {
            let lit = at(&got, x, y);
            assert!(lit[1] > 150 && lit[2] > 150, "({x},{y}) {lit:?}");
        }
    }

    #[test]
    fn an_outline_shows_on_a_clear_picture() {
        let Some(renderer) = renderer() else { return };
        let clear = flat(0);
        let outline = step(Block::SubjectOutline, &[(1, 3.0 / 64.0), (2, 0.0)]);
        let got = draw(&renderer, &clear, Some(&disc(16.0)), &[outline]);
        let lit = at(&got, SIDE / 2 + 17, SIDE / 2);
        assert!(lit[3] > 150, "the line brings its own alpha: {lit:?}");
        assert_eq!(at(&got, 2, 2)[3], 0);
    }

    #[test]
    fn an_aura_fades_out_from_the_subject() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let aura = step(Block::SubjectAura, &[(1, 0.25), (3, 0.0)]);
        let got = draw(&renderer, &grey, Some(&disc(12.0)), &[aura]);
        let middle = SIDE / 2;
        let near = at(&got, middle + 14, middle)[0];
        let farther = at(&got, middle + 22, middle)[0];
        assert!(near > farther && farther >= GREY, "{near} {farther}");
        assert!(near > GREY + 30, "{near}");
        assert!(at(&got, middle, middle)[0].abs_diff(GREY) <= 1);
    }

    #[test]
    fn flames_rise_off_the_top_of_the_subject_not_below_it() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let flames = step(Block::SubjectFlames, &[(1, 0.3), (2, 1.5)]);
        let got = draw(&renderer, &grey, Some(&disc(12.0)), &[flames]);
        let middle = SIDE / 2;
        let above: u32 = (middle - 18..middle - 12)
            .map(|y| u32::from(at(&got, middle, y)[0]))
            .sum();
        let below: u32 = (middle + 13..middle + 19)
            .map(|y| u32::from(at(&got, middle, y)[0]))
            .sum();
        assert!(above > below + 60, "above {above}, below {below}");
        assert!(
            below <= u32::from(GREY) * 6 + 6,
            "nothing burns under it: {below}"
        );
    }

    #[test]
    fn waves_curl_off_the_edge_in_their_colour_and_climb() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        // Pure green strands.
        let waves = |time: f32, height: f32| {
            let set = [(1, height), (3, time), (5, 65_280.0)];
            let steps = [step(Block::SubjectWaves, &set)];
            draw(&renderer, &grey, Some(&disc(12.0)), &steps)
        };
        let got = waves(1.0, 0.1);
        let middle = SIDE / 2;
        assert!(at(&got, middle, middle)[1].abs_diff(GREY) <= 1);
        assert!(at(&got, 2, 2)[1].abs_diff(GREY) <= 1);
        let mut lit = 0;
        let mut above = 0;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let pixel = at(&got, x, y);
                if pixel[1] > GREY + 60 {
                    lit += 1;
                    above += u32::from(y < middle);
                    assert!(pixel[1] > pixel[0] + 40, "green: {pixel:?}");
                }
            }
        }
        assert!(lit > 60, "{lit} lit");
        assert!(above * 2 > lit, "{above} of {lit} above the middle");
        assert_eq!(got, waves(1.0, 0.1));
        assert_ne!(got, waves(1.2, 0.1));
    }

    /// A disc of 8 pixels away from the middle of a wide picture, and what
    /// the trace draws round it: the light goes by the disc's own middle.
    #[test]
    fn a_trace_runs_clockwise_round_the_subject_wherever_it_is() {
        let Some(renderer) = renderer() else { return };
        let (width, height) = (128_u32, 64_u32);
        let (cx, cy) = (96_u32, 28_u32);
        let mut subject = vec![0_u8; (width * height * 4) as usize];
        for y in 0..height {
            for x in 0..width {
                let far = (x as f32 - cx as f32).hypot(y as f32 - cy as f32);
                let at = ((y * width + x) * 4) as usize;
                // Off the disc, the frame's faint mark.
                let alpha = if far <= 8.0 { 255 } else { 2 };
                subject[at + 3] = alpha;
            }
        }
        let black = [0, 0, 0, 255].repeat((width * height) as usize);
        let whole = |bytes| {
            let picture = Rgba {
                width,
                height,
                bytes,
            };
            Layer::Rgba(picture, Placement::canvas(width, height))
        };
        // The light at each side of the disc: bottom, left, top, right.
        let sides = |time: f32, laps: f32| {
            let steps = [step(
                Block::SubjectTrace,
                &[(1, time), (2, 0.2), (3, laps), (4, 0.05), (5, 0.0)],
            )];
            let canvas = renderer.canvas(width, height).expect("canvas");
            let effect = Layer::BodyEffect {
                steps: &steps,
                subject: vec![whole(&subject)],
                mask: None,
            };
            renderer
                .draw(&canvas, &[whole(&black), effect])
                .expect("draw");
            let got = renderer.read(&canvas).expect("read");
            [(cx, cy + 10), (cx - 10, cy), (cx, cy - 10), (cx + 10, cy)]
                .map(|(x, y)| got[((y * width + x) * 4) as usize + 2])
        };
        for (time, lit) in [(1.05, 0), (1.3, 1), (1.55, 2), (1.8, 3)] {
            let sides = sides(time, 0.0);
            for (side, level) in sides.iter().enumerate() {
                assert_eq!(*level > 90, side == lit, "{time}: {sides:?}");
            }
        }
        // Not yet set off, and gone out after its one lap.
        assert_eq!(sides(0.0, 0.0), [0; 4]);
        assert!(sides(0.8, 1.0)[3] > 90);
        assert_eq!(sides(1.3, 1.0), [0; 4]);
    }

    #[test]
    fn a_subject_turns_to_dust_and_leaves_nothing_of_itself() {
        let Some(renderer) = renderer() else { return };
        // A white disc on grey, and the same disc cut out.
        let cut = disc(12.0);
        let mut uncut = flat(255);
        for (pixel, cover) in uncut
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(cut.as_chunks::<4>().0)
        {
            if cover[3] > 128 {
                pixel[..3].fill(255);
            }
        }
        let alone: Vec<u8> = cut
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|cover| [if cover[3] > 128 { 255 } else { 0 }; 4])
            .collect();
        let dust = |under: &[u8], progress: f32, set: &[(usize, f32)]| {
            let mut values = vec![(0, progress)];
            values.extend_from_slice(set);
            let steps = [step(Block::SubjectDust, &values)];
            draw(&renderer, under, Some(&cut), &steps)
        };
        let middle = SIDE / 2;
        // Dust goes up by default, so the top is taken first.
        let half = dust(&uncut, 0.4, &[(3, 0.0)]);
        assert!(at(&half, middle, middle + 9)[1] > 250);
        let whole = (0..SIDE * SIDE)
            .filter(|i| at(&half, i % SIDE, i / SIDE)[1] > 250)
            .count();
        assert!((40..400).contains(&whole), "{whole} still white");
        // Gone: the grey round it covers the hole of a clip that is not
        // cut out, and a cut out one is clear, not black.
        for pixel in dust(&uncut, 1.0, &[]).as_chunks::<4>().0 {
            assert!(pixel[1].abs_diff(GREY) <= 3 && pixel[3] == 255, "{pixel:?}");
        }
        assert!(dust(&alone, 1.0, &[]).iter().all(|byte| *byte <= 2));
        assert_eq!(at(&dust(&uncut, 1.0, &[(5, 0.0)]), middle, middle)[3], 0);
        // Reversed it ends whole, and the same moment is the same dust.
        assert_eq!(dust(&uncut, 1.0, &[(1, 1.0)]), dust(&uncut, 0.0, &[]));
        assert_eq!(half, dust(&uncut, 0.4, &[(3, 0.0)]));
        assert_ne!(half, dust(&uncut, 0.4, &[(3, 0.0), (6, 2.0)]));
    }

    #[test]
    fn a_blend_by_the_subject_keeps_the_original_only_on_it() {
        let Some(renderer) = renderer() else { return };
        let grey = flat(255);
        let invert = step(Block::Invert, &[]);
        let mut on_subject = step(Block::Blend, &[(0, 5.0), (1, 1.0)]);
        on_subject.with = Some(0);
        let got = draw(&renderer, &grey, Some(&disc(16.0)), &[invert, on_subject]);
        let middle = SIDE / 2;
        assert!(
            at(&got, middle, middle)[0].abs_diff(GREY) <= 2,
            "the subject as it was"
        );
        assert!(at(&got, 2, 2)[0] > 200, "the rest inverted");
        let mut off_subject = on_subject;
        off_subject.values[0] = 6.0;
        let got = draw(&renderer, &grey, Some(&disc(16.0)), &[invert, off_subject]);
        assert!(at(&got, middle, middle)[0] > 200, "the subject inverted");
        assert!(at(&got, 2, 2)[0].abs_diff(GREY) <= 2, "the rest as it was");
        // With no subject the kept picture shows everywhere.
        let got = draw(&renderer, &grey, None, &[invert, on_subject]);
        assert!(at(&got, 2, 2)[0].abs_diff(GREY) <= 2);
        assert!(at(&got, middle, middle)[0].abs_diff(GREY) <= 2);
    }

    #[test]
    fn nothing_is_lit_outside_the_clips_frame() {
        let Some(renderer) = renderer() else { return };
        assert_eq!(cutlass_effects::SUBJECT_FRAME, 2.0 / 255.0);
        assert!(super::BODY.contains("const SUBJECT_FRAME: f32 = 2.0 / 255.0;"));
        // The clip's frame is the middle half across; the subject fills
        // its lower part, cut by the frame's sides and the canvas bottom.
        let inside = |x: u32| (16..48).contains(&x);
        let mut subject = vec![0_u8; (SIDE * SIDE * 4) as usize];
        for y in 0..SIDE {
            for x in 0..SIDE {
                let a = if !inside(x) {
                    0
                } else if y >= 32 {
                    255
                } else {
                    2
                };
                let at = ((y * SIDE + x) * 4) as usize;
                subject[at..at + 4].copy_from_slice(&[0, 0, 0, a]);
            }
        }
        let grey = flat(255);
        let canvas = renderer.canvas(SIDE, SIDE).expect("canvas");
        let steps = [step(Block::SubjectOutline, &[(1, 0.05)])];
        renderer
            .draw(
                &canvas,
                &[
                    picture(&grey),
                    Layer::BodyEffect {
                        steps: &steps,
                        subject: vec![picture(&subject)],
                        mask: None,
                    },
                ],
            )
            .expect("draw");
        let got = renderer.read(&canvas).expect("read");
        // Above the subject, inside the frame, the line shows.
        assert!(at(&got, 32, 29)[2] > GREY + 60, "{:?}", at(&got, 32, 29));
        // Beside it, past the frame's edge, nothing is lit.
        for x in [12, 14, 49, 51] {
            assert_eq!(at(&got, x, 48), at(&grey, x, 48), "x {x}");
        }
    }

    #[test]
    fn steps_that_read_a_subject_say_so() {
        assert!(cutlass_effects::steps_read_subject(&body_steps()[..1]));
        let mut blend = step(Block::Blend, &[(0, 5.0)]);
        assert!(cutlass_effects::steps_read_subject(&[blend]));
        blend.values[0] = 4.0;
        assert!(!cutlass_effects::steps_read_subject(&[
            blend,
            step(Block::Invert, &[])
        ]));
    }
}
