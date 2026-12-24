//! An effect card's picture: the effect over its scene, a still on the
//! card and playing while the pointer rests on it. A transition card's
//! picture is the same, from one scene to another.

use cutlass_effects::{PreviewScene, preview_scene};
use cutlass_model::Micros;

use super::Shell;

/// The recipe and scene an effect card shows.
fn card_effect(card_id: &str) -> Option<(&'static cutlass_effects::Recipe, &'static PreviewScene)> {
    let effect_id = cutlass_editor::effect_of_card(card_id)?;
    let recipe = cutlass_effects::recipe(&effect_id)?;
    Some((recipe, preview_scene(recipe.preview_scene())?))
}

impl Shell {
    /// The still on an effect card, as straight RGBA, and its size. Without
    /// a GPU it is the scene alone. `None` while its shaders are built.
    #[must_use]
    pub fn effect_still(&mut self, card_id: &str) -> Option<(Vec<u8>, [u32; 2])> {
        let (recipe, scene) = card_effect(card_id)?;
        let size = [scene.width, scene.height];
        let drawn = self.gpu.as_mut().map(|gpu| gpu.effect_still(recipe, scene));
        let still = match drawn {
            Some(Ok(Some(still))) => still,
            Some(Ok(None)) => return None,
            Some(Err(_)) | None => scene.rgba.clone(),
        };
        Some((still, size))
    }

    /// The effect card playing for `elapsed`, drawn on the GPU and shown in
    /// egui as is; none without a GPU.
    pub fn effect_frame(
        &mut self,
        card_id: &str,
        elapsed: Micros,
    ) -> Option<(egui::TextureId, [u32; 2])> {
        let (recipe, scene) = card_effect(card_id)?;
        let time = cutlass_effects::preview_time(elapsed);
        self.gpu
            .as_mut()?
            .effect_frame(recipe, scene, time)
            .ok()
            .flatten()
    }
}

/// The transition and the two scenes a transition card plays between.
fn card_transition(
    card_id: &str,
) -> Option<(
    cutlass_effects::TransitionKind,
    &'static PreviewScene,
    &'static PreviewScene,
)> {
    let kind = cutlass_editor::transition_of_card(card_id)?.kind;
    let (from, to) = cutlass_effects::transition_scenes(kind);
    Some((kind, preview_scene(from)?, preview_scene(to)?))
}

impl Shell {
    /// The still on a transition card, halfway between its scenes, as
    /// straight RGBA, and its size. Without a GPU it is the first scene.
    /// `None` while its shaders are built.
    #[must_use]
    pub fn transition_still(&mut self, card_id: &str) -> Option<(Vec<u8>, [u32; 2])> {
        let (kind, from, to) = card_transition(card_id)?;
        let size = [from.width, from.height];
        let drawn = self
            .gpu
            .as_mut()
            .map(|gpu| gpu.transition_still(kind, from, to));
        let still = match drawn {
            Some(Ok(Some(still))) => still,
            Some(Ok(None)) => return None,
            Some(Err(_)) | None => from.rgba.clone(),
        };
        Some((still, size))
    }

    /// The transition card playing for `elapsed`, a loop of the first scene
    /// held, the transition and the second held; none without a GPU.
    pub fn transition_frame(
        &mut self,
        card_id: &str,
        elapsed: Micros,
    ) -> Option<(egui::TextureId, [u32; 2])> {
        let (kind, from, to) = card_transition(card_id)?;
        let t = cutlass_effects::transition_preview_t(elapsed);
        self.gpu
            .as_mut()?
            .transition_frame(kind, from, to, t)
            .ok()
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::Micros;

    use crate::shell::tests::shell;

    #[test]
    fn an_effect_card_shows_its_effect_over_its_scene() {
        let mut desktop = shell();
        let card = format!("{}recipe/black-white", cutlass_editor::EFFECT_CARD_PREFIX);
        // Without a GPU the card shows the scene alone, and nothing plays.
        let (plain, size) = desktop.effect_still(&card).unwrap();
        assert_eq!(size, [288, 192]);
        assert!(desktop.effect_frame(&card, Micros(0)).is_none());
        assert!(desktop.effect_still("effect:recipe/none").is_none());

        let instance = crate::window::test_instance();
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        desktop.attach_gpu(&state);
        let (grey, _) = desktop.effect_still(&card).unwrap();
        assert_ne!(grey, plain);
        assert!(
            grey.chunks(4)
                .all(|pixel| pixel[0].abs_diff(pixel[1]) <= 2 && pixel[1].abs_diff(pixel[2]) <= 2),
            "black and white has no colour left"
        );
        let (_, frame) = desktop.effect_frame(&card, Micros(400_000)).unwrap();
        assert_eq!(frame, [288, 192]);
    }

    #[test]
    fn a_body_effect_card_lights_the_person_in_its_scene() {
        let mut desktop = shell();
        let instance = crate::window::test_instance();
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        desktop.attach_gpu(&state);
        let scene = cutlass_effects::preview_scene("dancer").unwrap();
        let card = format!("{}recipe/neon-outline", cutlass_editor::EFFECT_CARD_PREFIX);
        let (lit, _) = desktop.effect_still(&card).unwrap();
        let changed = |x: usize, y: usize| {
            let at = (y * 288 + x) * 4;
            lit[at..at + 3] != scene.rgba[at..at + 3]
        };
        // The outline runs round the dancer, and the top-left corner, far
        // from her, is as it was.
        let lit_share = (0..192)
            .flat_map(|y| (0..288).map(move |x| (x, y)))
            .filter(|(x, y)| changed(*x, *y))
            .count();
        assert!(lit_share > 300, "{lit_share} pixels lit");
        assert!(!changed(2, 2));
        // Every body card differs from its plain scene.
        for recipe in cutlass_effects::bundled() {
            if !recipe.reads_subject() {
                continue;
            }
            let card = format!(
                "{}{}",
                cutlass_editor::EFFECT_CARD_PREFIX,
                recipe.effect_id()
            );
            let (drawn, _) = desktop.effect_still(&card).unwrap();
            let plain = &cutlass_effects::preview_scene(recipe.preview_scene())
                .unwrap()
                .rgba;
            assert_ne!(&drawn, plain, "{}", recipe.id);
        }
    }

    #[test]
    fn a_transition_card_shows_its_scenes_crossing() {
        let mut desktop = shell();
        let card = super::super::transition_offers()
            .iter()
            .find(|offer| offer.id == "circle-open")
            .unwrap()
            .card_id();
        let (plain, size) = desktop.transition_still(&card).unwrap();
        assert_eq!(size, [288, 192]);
        assert!(desktop.transition_frame(&card, Micros(0)).is_none());
        assert!(desktop.transition_still("transition:none").is_none());

        let instance = crate::window::test_instance();
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        desktop.attach_gpu(&state);
        let (half, _) = desktop.transition_still(&card).unwrap();
        // Halfway, the middle shows the second scene and the corner the first.
        let at = |x: usize, y: usize| &half[(y * 288 + x) * 4..(y * 288 + x) * 4 + 3];
        let was = |x: usize, y: usize| &plain[(y * 288 + x) * 4..(y * 288 + x) * 4 + 3];
        assert_ne!(at(144, 96), was(144, 96));
        assert_eq!(at(1, 1), was(1, 1));
        let (_, frame) = desktop.transition_frame(&card, Micros(800_000)).unwrap();
        assert_eq!(frame, [288, 192]);
    }

    /// In the window a card has no picture until its shaders are built, and
    /// then the one a job that waits for them draws.
    #[test]
    fn a_window_that_does_not_wait_gets_the_same_cards_a_little_later() {
        let instance = crate::window::test_instance();
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let (mut waits, mut window) = (shell(), shell());
        waits.attach_gpu(&state);
        window.attach_gpu(&state);
        window.draw_without_waiting(&state, || {});
        let cards: Vec<String> = super::super::transition_offers()
            .iter()
            // The first two are built ahead, maybe before they are looked at.
            // The last is built only once a draw has gone without it.
            .filter(|offer| ["circle-open", "dissolve", "wipe-blur"].contains(&offer.id))
            .map(|offer| offer.card_id())
            .collect();
        assert_eq!(cards.len(), 3);
        let mut waited = 0;
        for card in cards {
            let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
            let still = loop {
                if let Some(still) = window.transition_still(&card) {
                    break still;
                }
                waited += 1;
                assert!(std::time::Instant::now() < until, "{card} is never drawn");
                std::thread::sleep(std::time::Duration::from_millis(5));
            };
            assert_eq!(Some(still), waits.transition_still(&card), "{card}");
        }
        assert!(waited > 0, "nothing was left out");
    }

    /// A pipeline no driver has seen: `round` is written into its shader.
    fn new_pipeline(device: &eframe::wgpu::Device, round: u32) -> eframe::wgpu::RenderPipeline {
        use eframe::wgpu;
        let source = format!(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{ \
             return vec4<f32>(f32(i) * {round}.0, 0.0, 0.0, 1.0); }} \
             @fragment fn fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {{ \
             return vec4<f32>(sin(at.x * {round}.5), cos(at.y), 0.0, 1.0); }}"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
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
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    }

    /// A window closed soon after it opens closes while a shader is still
    /// being built. On a PC that lists its NVIDIA card twice the driver hung
    /// there, until the adapters were held open: see
    /// `cutlass_render::hold_adapters`.
    #[test]
    fn a_window_closes_while_a_shader_is_still_being_built() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        let instance = crate::window::test_instance();
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut window = shell();
        window.attach_gpu(&state);
        assert_eq!(cutlass_render::adapters_held(), cfg!(target_os = "windows"));

        // One shader after another on the window's device, as its own thread
        // builds them, on a few threads so that one is always in the driver.
        let stop = Arc::new(AtomicBool::new(false));
        let built = Arc::new(AtomicUsize::new(0));
        let builders: Vec<_> = (0..4_u32)
            .map(|builder| {
                let (stop, built, device) = (stop.clone(), built.clone(), state.device.clone());
                std::thread::spawn(move || {
                    let mut round = builder * 1_000_000;
                    while !stop.load(Ordering::Relaxed) {
                        round += 1;
                        let _pipeline = new_pipeline(&device, round);
                        built.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();
        let until = Instant::now() + Duration::from_secs(60);
        while built.load(Ordering::Relaxed) < builders.len() {
            assert!(Instant::now() < until, "no shader was built");
            std::thread::sleep(Duration::from_millis(5));
        }

        // The window goes, and then what eframe opened for it, adapters and
        // all. On a thread of its own, so a close that hangs fails the test
        // instead of holding it.
        drop(window);
        let (closed, wait) = std::sync::mpsc::channel();
        let closer = std::thread::spawn(move || {
            drop(state);
            let _ = closed.send(());
        });
        let ended = wait.recv_timeout(Duration::from_secs(60)).is_ok();
        stop.store(true, Ordering::Relaxed);
        assert!(ended, "the graphics state never finished closing");
        closer.join().unwrap();
        for builder in builders {
            builder.join().unwrap();
        }
    }

    /// How long the window is held while the Transitions tab fills in,
    /// waiting for each shader, as it did up to 0.9.1. Run each of these
    /// two by name, in a process of its own: a second device in the same
    /// one finds the shaders compiled.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn how_long_transitions_hold_a_window_that_waits() {
        time_the_transitions_tab(true);
    }

    #[test]
    #[ignore = "a measurement, not a check"]
    fn how_long_transitions_hold_a_window_that_does_not() {
        time_the_transitions_tab(false);
    }

    fn time_the_transitions_tab(waits: bool) {
        /// Tiles tried in one frame, as the panel does.
        const A_FRAME: usize = 12;
        // The window's own graphics system: Vulkan's shaders build in a
        // tenth of the time Direct3D's take.
        let mut on = eframe::wgpu::InstanceDescriptor::new_without_display_handle();
        if cfg!(target_os = "windows") {
            on.backends = eframe::wgpu::Backends::DX12;
        }
        let instance = eframe::wgpu::Instance::new(on);
        let Ok(state) = pollster::block_on(eframe::egui_wgpu::RenderState::create(
            &eframe::egui_wgpu::WgpuConfiguration::default(),
            &instance,
            None,
            eframe::egui_wgpu::RendererOptions::default(),
        )) else {
            eprintln!("skipped: no GPU");
            return;
        };
        let mut desktop = shell();
        desktop.attach_gpu(&state);
        if !waits {
            desktop.draw_without_waiting(&state, || {});
        }
        let mut left: Vec<String> = super::super::transition_offers()
            .iter()
            .map(|offer| offer.card_id())
            .collect();
        let tiles = left.len();
        let mut held = Vec::new();
        let started = std::time::Instant::now();
        while !left.is_empty() && started.elapsed().as_secs() < 300 {
            let frame = std::time::Instant::now();
            let mut tried = 0;
            left.retain(|card| {
                if tried == A_FRAME {
                    return true;
                }
                tried += 1;
                desktop.transition_still(card).is_none()
            });
            held.push(frame.elapsed());
            std::thread::sleep(std::time::Duration::from_millis(8));
        }
        let took = started.elapsed();
        held.sort_unstable();
        let slow = held.iter().filter(|held| held.as_millis() > 100).count();
        eprintln!(
            "{:?} on {:?}, waits {waits}: window held {:?} at worst, over 100 ms {slow} times, \
             {} of {tiles} tiles in {took:?}",
            state.adapter.get_info().name,
            state.adapter.get_info().backend,
            held.last(),
            tiles - left.len(),
        );
    }
}
