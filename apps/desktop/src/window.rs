//! The eframe window. The renderer here is the widget pass.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::shell::Shell;
use crate::tokens;
use crate::view::{ViewState, show};

/// eframe's wgpu setup, with the backend this platform should draw on.
///
/// On Windows that is Direct3D 12 alone. Left to choose, wgpu takes Vulkan
/// first, and some Intel drivers (igvk64.dll 31.0.101.2141) crash inside
/// their own code while the window's device opens. Direct3D 12 is also what
/// Media Foundation decodes on. `WGPU_BACKEND` still picks another.
fn wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup};
    let mut options = WgpuConfiguration::default();
    if let WgpuSetup::CreateNew(create) = &mut options.wgpu_setup {
        create.instance_descriptor.backends = backends(
            eframe::wgpu::Backends::from_env(),
            create.instance_descriptor.backends,
        );
    }
    options
}

/// `chosen` when `WGPU_BACKEND` names backends, else this platform's own.
fn backends(
    chosen: Option<eframe::wgpu::Backends>,
    default: eframe::wgpu::Backends,
) -> eframe::wgpu::Backends {
    match chosen {
        Some(chosen) => chosen,
        None if cfg!(target_os = "windows") => eframe::wgpu::Backends::DX12,
        None => default,
    }
}

/// A graphics instance for a test, on the backend the window draws on: on
/// Windows the Vulkan driver the window avoids ends the tests too.
#[cfg(test)]
pub(crate) fn test_instance() -> eframe::wgpu::Instance {
    let mut on = eframe::wgpu::InstanceDescriptor::new_without_display_handle();
    on.backends = backends(eframe::wgpu::Backends::from_env(), on.backends);
    eframe::wgpu::Instance::new(on)
}

/// Open the window on the projects, or on what the command line names.
pub fn run() -> eframe::Result {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Cutlass")
        .with_inner_size([1280.0, 800.0])
        .with_min_inner_size([tokens::MIN_WINDOW_WIDTH, tokens::MIN_WINDOW_HEIGHT])
        // eframe takes one transparency setting from the main window for
        // every window it opens. Menus need it for their rounded corners and
        // shadow; the main window still looks solid, since the view paints
        // its whole area each frame.
        .with_transparent(true);
    match icon(ICON) {
        Some(icon) => viewport = viewport.with_icon(icon),
        None => cutlass_logger::error!("the window icon did not decode"),
    }
    #[cfg(target_os = "macos")]
    {
        viewport = viewport
            .with_fullsize_content_view(true)
            .with_titlebar_shown(false)
            .with_title_shown(false);
    }
    #[cfg(not(target_os = "macos"))]
    {
        viewport = viewport.with_decorations(false);
    }
    // Finder sends a bundled app its documents as an Apple Event; listen
    // before the event loop so the ones that launch the app arrive too.
    #[cfg(target_os = "macos")]
    cutlass_platform_apple::listen_for_opened_files();
    eframe::run_native(
        "Cutlass",
        eframe::NativeOptions {
            viewport,
            wgpu_options: wgpu_options(),
            ..Default::default()
        },
        Box::new(move |creation| {
            let file = Shell::settings_path();
            let loaded = crate::load_settings_file(&file);
            let (decoders, encoders) = crate::register_codecs_with(&loaded.settings.hardware);
            let mut shell = Shell::new(decoders, encoders, loaded.settings);
            shell.keep_settings_file(file, loaded.generation);
            shell.keep_presets_file(Shell::home().text_presets_file());
            shell.keep_grades_file(Shell::home().colour_presets_file());
            shell.keep_stickers_folder(Shell::home().stickers());
            shell.keep_content_folder(Shell::home().content());
            shell.refresh_content();
            shell.keep_effects_folder(Shell::home().effect_presets());
            shell.keep_notes_file(Shell::home().assistant_notes_file());
            // At most once a day, and never with the switch off.
            shell.check_updates_at_launch();
            // A project folder or files named on the command line, as a
            // file association passes them.
            let named = crate::cli::named_files(std::env::args_os().skip(1));
            if let Err(error) = shell.drop_files(&named) {
                shell.notice_error(&error);
            }
            let lost = Arc::new(LostGraphics::default());
            if let Some(state) = creation.wgpu_render_state.as_ref() {
                shell.attach_gpu(state);
                let ctx = creation.egui_ctx.clone();
                shell.draw_without_waiting(state, move || ctx.request_repaint());
                if let Some(gone) = shell.graphics_lost_flag() {
                    tell_at_a_panic(gone, Arc::clone(&lost));
                }
            }
            shell.open_preview_audio(cutlass_playback::AudioHost::current());
            let ctx = creation.egui_ctx.clone();
            shell.start_thumbnails(move || ctx.request_repaint());
            let ctx = creation.egui_ctx.clone();
            shell.start_waveforms(move || ctx.request_repaint());
            // Other hosts, such as `cutlass mcp`, reach the open project here.
            let ctx = creation.egui_ctx.clone();
            shell.listen(Arc::new(move || ctx.request_repaint()));
            #[cfg(target_os = "macos")]
            {
                let ctx = creation.egui_ctx.clone();
                cutlass_platform_apple::wake_on_opened_files(move || ctx.request_repaint());
            }
            // Before the first frame, so no frame is laid out without them.
            crate::view::install_fonts(&creation.egui_ctx);
            Ok(Box::new(DesktopWindow {
                shell,
                view: ViewState::new(),
                last_time: None,
                lost,
                #[cfg(target_os = "macos")]
                menu_bar: None,
            }))
        }),
    )
}

/// The app icon. macOS draws it as given, so its file is the rounded tile
/// with the margin the Dock expects; elsewhere it is the full square.
#[cfg(target_os = "macos")]
const ICON: &[u8] = include_bytes!("../icons/macos.png");
#[cfg(not(target_os = "macos"))]
const ICON: &[u8] = include_bytes!("../icons/square.png");

/// Decode an 8-bit RGBA PNG into the window's icon.
fn icon(png: &[u8]) -> Option<egui::IconData> {
    use cutlass_decode::{BitDepth, CodecId, CodecParams, ColorType, Decoder, Packet};

    let mut decoder =
        cutlass_png::PngDecoder::open(&CodecParams::video(CodecId::Png, 1, 1)).ok()?;
    let picture = decoder
        .decode_picture(&Packet::video(png.to_vec(), 0, 1, 1, true))
        .ok()?;
    let image = &picture.first()?.image;
    if image.color != ColorType::Rgba || image.depth != BitDepth::Eight {
        return None;
    }
    let rgba = image
        .samples
        .iter()
        .map(|&sample| u8::try_from(sample).ok())
        .collect::<Option<Vec<u8>>>()?;
    Some(egui::IconData {
        rgba,
        width: image.width,
        height: image.height,
    })
}

/// Move the playhead and the level meter by the time since the previous
/// frame.
///
/// The clock is sampled before the widgets run, so the frame that starts
/// playback does not add the idle gap from before the click. `show` asks
/// for the next frame once playback is running.
pub(crate) fn advance_if_playing(shell: &mut Shell, last_time: &mut Option<f64>, now: f64) {
    if let Some(last) = *last_time {
        let elapsed = ((now - last) * 1_000_000.0).round();
        if elapsed.is_finite() && elapsed > 0.0 {
            if shell.playing() {
                shell.advance(elapsed as i64);
            }
            // The meter moves after the playhead, so it reads the frame heard now.
            shell.update_meter(elapsed as i64);
        }
    }
    *last_time = Some(now);
}

/// What the window and the panic hook both know of a lost graphics device.
/// The hook can reach nothing of the window's.
#[derive(Default)]
struct LostGraphics {
    /// Whether the message was shown. It is shown once, by whichever of
    /// the two finds the device gone first.
    told: AtomicBool,
    /// Whether the project had an edit not yet on disk when the window
    /// last drew: the hook cannot ask the project, or save it.
    unsaved: AtomicBool,
}

/// What became of the project's latest edits when the device was lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Work {
    Saved,
    NotSaved,
    /// Edits were waiting for the next autosave and nothing could save
    /// them.
    MaybeNotSaved,
}

/// The message for a lost graphics device.
fn lost_graphics_message(work: Work) -> String {
    let work = match work {
        Work::Saved => "Your project is saved.",
        Work::NotSaved => "Your latest changes could not be saved.",
        Work::MaybeNotSaved => "Changes from the last moment may not be saved.",
    };
    format!(
        "The graphics driver stopped and restarted, so Cutlass can no longer draw. \
         {work} Open Cutlass again to go on. If this keeps happening, update the \
         graphics driver."
    )
}

/// Say that the graphics device is lost in a system message, as the window
/// can show none. Returns once the message is closed.
fn tell_of_lost_graphics(work: Work) {
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("Cutlass has to close")
        .set_description(lost_graphics_message(work))
        .show();
}

/// Whether a panic on this thread is the one to tell of lost graphics at:
/// the device is `gone`, the thread is the window's, and nothing has told
/// yet. Telling is then this caller's, and nobody else's.
fn tells_at_a_panic(gone: &AtomicBool, on_window_thread: bool, lost: &LostGraphics) -> bool {
    on_window_thread && gone.load(Ordering::Relaxed) && !lost.told.swap(true, Ordering::Relaxed)
}

/// Show the lost-graphics message when the window's thread panics with the
/// device `gone` and nothing has told of it. Call on the window's thread.
///
/// egui's painter panics when it cannot upload a frame's shapes, which is
/// how a lost device shows when the painter is the first to find it: the
/// window was idle, the driver reset, and the next repaint's upload met
/// it. That is between two frames of the window's, so nothing of the
/// window's can run, and the project cannot be saved from here. Without
/// this the program ends there with no word. An idle window's project is
/// on disk already: [`Shell::autosave`] writes each edit soon after it
/// lands.
fn tell_at_a_panic(gone: Arc<AtomicBool>, lost: Arc<LostGraphics>) {
    let window_thread = std::thread::current().id();
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // The log's record first: the message waits for a click.
        previous(info);
        if tells_at_a_panic(&gone, std::thread::current().id() == window_thread, &lost) {
            tell_of_lost_graphics(if lost.unsaved.load(Ordering::Relaxed) {
                Work::MaybeNotSaved
            } else {
                Work::Saved
            });
        }
    }));
}

struct DesktopWindow {
    shell: Shell,
    view: ViewState,
    last_time: Option<f64>,
    /// What is known of a lost graphics device, shared with the panic hook.
    lost: Arc<LostGraphics>,
    /// The system menu bar, kept for as long as the window is up.
    #[cfg(target_os = "macos")]
    menu_bar: Option<crate::menubar::Native>,
}

impl DesktopWindow {
    /// Whether the graphics device is gone. The first call that finds it
    /// so saves, says so and asks the window to close.
    ///
    /// From then on [`eframe::App::ui`] draws nothing. egui's painter
    /// panics when the device refuses the upload of a frame's shapes, as a
    /// lost device does, and with no shapes it uploads nothing. So the
    /// window closes the way it always does, and what runs at exit runs.
    fn graphics_gone(&mut self, ctx: &egui::Context) -> bool {
        if !self.shell.graphics_lost() {
            return false;
        }
        if !self.lost.told.swap(true, Ordering::Relaxed) {
            self.close_without_graphics(ctx);
        }
        true
    }

    /// The graphics driver reset and took everything the window draws with
    /// it: save, say so in a system message, as the window can show none,
    /// and close. Opening Cutlass again starts on the driver as it is now.
    fn close_without_graphics(&mut self, ctx: &egui::Context) {
        let saved = !self.shell.unsaved() || self.shell.save().is_ok();
        tell_of_lost_graphics(if saved { Work::Saved } else { Work::NotSaved });
        // Past the close button's way back to the projects.
        self.view.quitting = true;
        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
    }
}

impl eframe::App for DesktopWindow {
    /// Clear to nothing: the view paints the whole main window, and a menu's
    /// window shows only its panel and shadow.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0; 4]
    }

    /// Runs before every pass, the window shown or not, so the close
    /// button is caught even while the window is minimised.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        crate::view::close_to_projects(&mut self.shell, &mut self.view, ctx);
        self.graphics_gone(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        if self.graphics_gone(ui.ctx()) {
            return;
        }
        let now = ui.input(|input| input.time);
        advance_if_playing(&mut self.shell, &mut self.last_time, now);
        // Documents Finder opened with the app: a project folder opens and
        // files import, as when they are dropped on the window.
        #[cfg(target_os = "macos")]
        {
            let opened = cutlass_platform_apple::take_opened_files();
            if !opened.is_empty() {
                cutlass_logger::info!("finder opened {} item(s)", opened.len());
                if let Err(error) = self.shell.drop_files(&opened) {
                    self.shell.notice_error(&error);
                }
            }
        }
        // Put up on the first frame, once the system's own launch menu is.
        #[cfg(target_os = "macos")]
        if self.menu_bar.is_none() {
            let ctx = ui.ctx().clone();
            self.menu_bar = crate::menubar::Native::install(move || ctx.request_repaint());
            if self.menu_bar.is_none() {
                cutlass_logger::warn!("the system menu bar could not be built");
            }
        }
        #[cfg(target_os = "macos")]
        {
            self.view.system_menus = self.menu_bar.is_some();
        }
        #[cfg(target_os = "macos")]
        if let Some(bar) = self.menu_bar.as_mut() {
            let settings = self.shell.settings();
            bar.show_keys(|action| settings.keys_for(action));
            for id in bar.take() {
                crate::view::menu_chosen(
                    &mut self.shell,
                    &mut self.view,
                    ui.ctx(),
                    Some(frame),
                    &id,
                );
            }
        }
        show(&mut self.shell, ui, &mut self.view, Some(frame));
        // A draw of this pass may be the first to find the device gone,
        // the preview's as a rule. The pass has laid out shapes by now,
        // and the painter must get none: egui runs the pass again, which
        // draws nothing, and paints that one.
        if self.graphics_gone(ui.ctx()) {
            ui.ctx()
                .request_discard("the graphics device was lost in this pass");
            return;
        }
        if let Some(wait) = self.shell.autosave() {
            ui.ctx().request_repaint_after(wait);
        }
        self.lost
            .unsaved
            .store(self.shell.unsaved(), Ordering::Relaxed);
    }

    fn on_exit(&mut self) {
        if self.shell.unsaved()
            && let Err(error) = self.shell.save()
        {
            cutlass_logger::error!("save on quit: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::icon;

    #[test]
    fn both_icons_decode_square_and_opaque_in_the_middle() {
        for (png, side) in [
            (&include_bytes!("../icons/macos.png")[..], 512),
            (&include_bytes!("../icons/square.png")[..], 256),
        ] {
            let icon = icon(png).expect("icon");
            assert_eq!((icon.width, icon.height), (side, side));
            assert_eq!(icon.rgba.len(), (side * side * 4) as usize);
            let middle = ((side / 2 * side + side / 2) * 4 + 3) as usize;
            assert_eq!(icon.rgba[middle], 255);
        }
    }

    #[test]
    fn a_file_that_is_not_a_png_gives_no_icon() {
        assert!(icon(b"not a png").is_none());
    }

    /// The meshes egui's painter would upload for a pass's `output`.
    fn uploaded(ctx: &egui::Context, output: egui::FullOutput) -> usize {
        let egui::FullOutput {
            shapes,
            pixels_per_point,
            mut textures_delta,
            ..
        } = output;
        textures_delta.clear();
        ctx.tessellate(shapes, pixels_per_point).len()
    }

    /// What the window relies on once its graphics are gone: a pass that
    /// draws nothing leaves egui's painter nothing to upload, and the
    /// upload is where the painter panics on a lost device.
    #[test]
    fn a_pass_that_draws_nothing_gives_the_painter_nothing_to_upload() {
        let ctx = egui::Context::default();
        let drawn = ctx.run_ui(egui::RawInput::default(), |ui| {
            ui.label("a frame of the window");
        });
        assert!(uploaded(&ctx, drawn) > 0);
        let empty = ctx.run_ui(egui::RawInput::default(), |_| {});
        assert_eq!(uploaded(&ctx, empty), 0);
    }

    /// A pass that finds the device gone after it has drawn is run again,
    /// and only the second, which draws nothing, reaches the painter. The
    /// close it asked for still goes through.
    #[test]
    fn a_pass_dropped_for_lost_graphics_uploads_nothing_and_still_closes() {
        let ctx = egui::Context::default();
        let mut passes = 0;
        let output = ctx.run_ui(egui::RawInput::default(), |ui| {
            passes += 1;
            if passes == 1 {
                ui.label("drawn before the device was found gone");
                ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                ui.ctx()
                    .request_discard("the graphics device was lost in this pass");
            }
        });
        assert_eq!(passes, 2);
        let asked = &output.viewport_output[&egui::ViewportId::ROOT].commands;
        assert!(asked.contains(&egui::ViewportCommand::Close));
        assert_eq!(uploaded(&ctx, output), 0);
    }

    #[test]
    fn a_panic_tells_of_lost_graphics_once_and_only_on_the_windows_thread() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use super::{LostGraphics, tells_at_a_panic};

        let lost = LostGraphics::default();
        let working = AtomicBool::new(false);
        let gone = AtomicBool::new(true);
        // Any other panic is not about the graphics.
        assert!(!tells_at_a_panic(&working, true, &lost));
        // Another thread's is left to the window, which saves first.
        assert!(!tells_at_a_panic(&gone, false, &lost));
        assert!(!lost.told.load(Ordering::Relaxed));
        assert!(tells_at_a_panic(&gone, true, &lost));
        assert!(!tells_at_a_panic(&gone, true, &lost));
        // Nor after the window has told of it itself.
        let told = LostGraphics::default();
        told.told.store(true, Ordering::Relaxed);
        assert!(!tells_at_a_panic(&gone, true, &told));
    }

    #[test]
    fn the_lost_graphics_message_says_what_became_of_the_work() {
        use super::{Work, lost_graphics_message};

        assert!(lost_graphics_message(Work::Saved).contains("Your project is saved."));
        assert!(lost_graphics_message(Work::NotSaved).contains("could not be saved"));
        assert!(lost_graphics_message(Work::MaybeNotSaved).contains("may not be saved"));
    }

    #[test]
    fn windows_draws_on_direct3d_12_unless_wgpu_backend_says_otherwise() {
        use eframe::wgpu::Backends;
        let default = Backends::PRIMARY | Backends::GL;
        let own = if cfg!(target_os = "windows") {
            Backends::DX12
        } else {
            default
        };
        assert_eq!(super::backends(None, default), own);
        assert_eq!(
            super::backends(Some(Backends::VULKAN), default),
            Backends::VULKAN
        );
    }
}
