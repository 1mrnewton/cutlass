#![forbid(unsafe_code)]
// A console program started from the Start menu gets a console window beside
// its own, and closing that one ends the editor. Development builds stay on
// the terminal they are run from.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::ExitCode;

use cutlass::cli::Command;

fn main() -> ExitCode {
    // Before anything opens the GPU. Refused, the usual search stays.
    #[cfg(windows)]
    let _ = cutlass_platform_windows::keep_libraries_to_the_system();
    let command = cutlass::cli::parse(std::env::args_os().skip(1));
    #[cfg(windows)]
    if matches!(
        command,
        Command::Help | Command::Version | Command::Unknown(_) | Command::New(_)
    ) {
        cutlass_platform_windows::use_parent_console();
    }
    match &command {
        // Answered on the terminal: no log, no window, no project.
        Command::Help => return say(&cutlass::cli::usage()),
        Command::Version => return say(&cutlass::cli::version()),
        Command::Unknown(option) => {
            let _ = std::io::Write::write_all(
                &mut std::io::stderr(),
                format!("cutlass: no option {option}\n\n{}", cutlass::cli::usage()).as_bytes(),
            );
            return ExitCode::from(2);
        }
        Command::Sandbox => {
            // One agent script, from `sandbox.run`: no log, no window, no
            // project, only stdin and stdout.
            return match cutlass::sandbox::serve() {
                Ok(()) => ExitCode::SUCCESS,
                Err(_) => ExitCode::FAILURE,
            };
        }
        Command::GpuCheck => {
            // Started by the editor, which reads the answer: no log, no
            // window. A driver that aborts ends only this process.
            return match cutlass::gpu_trust::serve() {
                Ok(said) => say(&format!("{said}\n")),
                Err(error) => {
                    let _ = std::io::Write::write_all(
                        &mut std::io::stderr(),
                        format!("{error}\n").as_bytes(),
                    );
                    ExitCode::FAILURE
                }
            };
        }
        Command::Window | Command::Mcp(_) | Command::New(_) => {}
    }
    let _opened = cutlass::boot(None);
    if !matches!(command, Command::New(_)) {
        cutlass::gpu_trust::start_check();
        cutlass::gpu_trust::forget_old_kernels();
        cutlass::shell::find_subjects_live();
    }
    // A lock file names its holder, so a process refused the project can
    // say which one has it.
    cutlass_store::name_holder(match command {
        Command::Mcp(_) => "cutlass mcp",
        _ => "the Cutlass window",
    });
    let opened = match command {
        Command::Mcp(path) => {
            let served = cutlass::mcp::run(path.as_deref());
            cutlass::gpu_trust::stop_check();
            return match served {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => fail("cutlass mcp", &error),
            };
        }
        // `cutlass new <folder>`: write an empty project under the folder and
        // print where it went, for scripts and the CI smoke test.
        Command::New(None) => {
            return fail(
                "cutlass new",
                "name the folder: cutlass new /path/to/folder",
            );
        }
        Command::New(Some(root)) => {
            return match cutlass::shell::Shell::create_project(&root) {
                Ok(folder) => say(&format!("{}\n", folder.display())),
                Err(error) => fail("cutlass new", &error.to_string()),
            };
        }
        _ => cutlass::window::run(),
    };
    cutlass::gpu_trust::stop_check();
    if let Err(error) = opened {
        cutlass::report_error(&error.to_string());
    }
    ExitCode::SUCCESS
}

/// Write `text` on stdout and give the passing status.
fn say(text: &str) -> ExitCode {
    let _ = std::io::Write::write_all(&mut std::io::stdout(), text.as_bytes());
    ExitCode::SUCCESS
}

/// Log `error`, say it on stderr, and give the failing status.
fn fail(command: &str, error: &str) -> ExitCode {
    cutlass::report_error(error);
    let _ = std::io::Write::write_all(
        &mut std::io::stderr(),
        format!("{command}: {error}\n").as_bytes(),
    );
    ExitCode::FAILURE
}
