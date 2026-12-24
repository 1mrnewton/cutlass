//! Updates: the daily look at the release feed, the offer the window shows,
//! and the download and install that end in a restart.
//!
//! With the switch off in Settings nothing asks the feed. The package lands
//! in the Cutlass cache's `Updates` folder and counts only when its SHA-256
//! matches the release's `.sha256`.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{SystemTime, UNIX_EPOCH};

use cutlass_download::{Http, Transport};
use cutlass_update::{Installed, Offer, Platform, Relaunch, UpdateError, Version};

use super::{Shell, ShellError};
use crate::jobs::Progress;

/// The version this build is.
pub const RUNNING_VERSION: &str = env!("CARGO_PKG_VERSION");

type Checked = Result<Option<Offer>, UpdateError>;

/// What the shell keeps about updates.
pub(crate) struct Updates {
    /// Where the feed is read. A test points it at a loopback server.
    feed: String,
    /// A check running, and whether the user asked for it.
    checking: Option<(mpsc::Receiver<Checked>, bool)>,
    offer: Option<Offer>,
    restart: Option<Relaunch>,
    /// Where an install goes, in place of the running app's own. Tests set it.
    installed: Option<Installed>,
}

impl Default for Updates {
    fn default() -> Self {
        Self {
            // Tests never reach GitHub: nothing listens on port 9.
            feed: if cfg!(test) {
                "http://127.0.0.1:9/feed"
            } else {
                cutlass_update::FEED_URL
            }
            .to_owned(),
            checking: None,
            offer: None,
            restart: None,
            installed: None,
        }
    }
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// Download `offer` into `folder` and install it over `installed`, reporting
/// to `progress`. The command to run once this process quits comes back. A
/// place that cannot be written to is refused before anything is fetched.
pub(crate) fn fetch_and_install<T: Transport>(
    transport: T,
    offer: &Offer,
    installed: &Installed,
    folder: &Path,
    progress: &Progress,
) -> Result<Relaunch, UpdateError> {
    installed.check_place()?;
    progress.stage(&format!("Downloading Cutlass {}", offer.version));
    let package = cutlass_update::download(
        transport,
        offer,
        folder,
        &mut |share| progress.fraction(share),
        &|| progress.cancelled(),
    )?;
    progress.stage("Installing the update");
    let relaunch =
        cutlass_update::install(installed, &package, &offer.version, std::process::id())?;
    // The Windows installer runs after the app quits; the others are in place.
    if !matches!(installed, Installed::Folder(_)) {
        let _ = std::fs::remove_file(&package);
    }
    Ok(relaunch)
}

impl Shell {
    /// At launch: say when the update this start came from did not install,
    /// as its file in the updates folder `folder` tells.
    pub fn say_failed_install(&mut self, folder: &Path) {
        let failed = Version::parse(RUNNING_VERSION)
            .and_then(|running| cutlass_update::take_failed_install(folder, &running));
        if let Some(version) = failed {
            self.notice_error(&format!(
                "Cutlass {version} did not install. Close any other Cutlass and try again."
            ));
        }
    }

    /// At launch: look for an update when the switch is on and a day has
    /// passed since the last look.
    pub fn check_updates_at_launch(&mut self) {
        let updates = &self.settings.updates;
        if updates.check && cutlass_update::due(updates.last_check, now()) {
            self.start_update_check(false);
        }
    }

    /// The Check for updates command. With the switch off nothing is asked.
    pub fn check_for_updates(&mut self) {
        if !self.settings.updates.check {
            self.set_notice("Updates are off. Turn on Check for updates in Settings.");
            return;
        }
        if self.updates.checking.is_none() {
            self.start_update_check(true);
        }
    }

    fn start_update_check(&mut self, asked: bool) {
        let (Some(platform), Some(running)) =
            (Platform::current(), Version::parse(RUNNING_VERSION))
        else {
            if asked {
                self.set_notice("Cutlass does not update itself on this system");
            }
            return;
        };
        let started = now();
        self.update_settings(|settings| settings.updates.last_check = started);
        let feed = self.updates.feed.clone();
        let (send, receive) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("update check".to_owned())
            .spawn(move || {
                let _ = send.send(cutlass_update::check(
                    &Http::new(),
                    &feed,
                    &running,
                    platform,
                ));
            });
        match spawned {
            Ok(_) => {
                cutlass_logger::info!(
                    "update check started ({}), running {RUNNING_VERSION}",
                    if asked { "asked" } else { "daily" }
                );
                self.updates.checking = Some((receive, asked));
            }
            Err(error) => cutlass_logger::warn!("update check: {error}"),
        }
    }

    /// Take a finished check: an offer for the window, or a notice when the
    /// user asked. True while one still runs.
    pub fn poll_update_check(&mut self) -> bool {
        let Some((receive, asked)) = self.updates.checking.as_ref() else {
            return false;
        };
        let asked = *asked;
        let result = match receive.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return true,
            Ok(result) => result,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(UpdateError::Network("the update check stopped".to_owned()))
            }
        };
        self.updates.checking = None;
        match result {
            Ok(Some(offer)) => {
                cutlass_logger::info!("update: Cutlass {} is available", offer.version);
                self.updates.offer = Some(offer);
            }
            Ok(None) => {
                cutlass_logger::info!("update: {RUNNING_VERSION} is the latest version");
                if asked {
                    self.set_notice(format!("Cutlass {RUNNING_VERSION} is the latest version"));
                }
            }
            Err(error) => {
                cutlass_logger::warn!("update check: {error}");
                if asked {
                    self.set_notice(format!("Could not check for updates: {error}"));
                }
            }
        }
        false
    }

    /// The release the window offers, until the user answers.
    #[must_use]
    pub fn update_offer(&self) -> Option<&Offer> {
        self.updates.offer.as_ref()
    }

    /// Show `offer` as if a check had found it.
    #[cfg(test)]
    pub(crate) fn offer_update(&mut self, offer: Offer) {
        self.updates.offer = Some(offer);
    }

    /// The user said later.
    pub fn decline_update(&mut self) {
        if let Some(offer) = self.updates.offer.take() {
            cutlass_logger::info!("update: Cutlass {} declined for now", offer.version);
        }
    }

    /// Download the offered release as a job and install it. Once it lands,
    /// [`Self::take_restart`] has the command that starts the new version.
    pub fn install_update(&mut self) -> Result<(), ShellError> {
        let Some(offer) = self.updates.offer.clone() else {
            return Ok(());
        };
        // Refused while another job runs, the offer stays to be taken up
        // once that ends: the next look at the feed is a day away.
        self.refuse_busy()?;
        self.updates.offer = None;
        let installed = match self.updates.installed.clone() {
            Some(installed) => installed,
            None => Platform::current()
                .ok_or_else(|| UpdateError::NotInstalled("no package for this system".to_owned()))
                .and_then(Installed::current)
                .map_err(|error| ShellError::Unavailable(error.to_string()))?,
        };
        self.start_install(offer, installed, Shell::home().updates())
    }

    /// [`Self::install_update`] over `installed`, downloading into
    /// `folder`. It lands whatever project is open by then: on Windows
    /// nothing is installed until the restart its landing asks for.
    fn start_install(
        &mut self,
        offer: Offer,
        installed: Installed,
        folder: PathBuf,
    ) -> Result<(), ShellError> {
        let label = format!("Update to Cutlass {}", offer.version);
        self.start_app_job(&label, move |progress| {
            let result = fetch_and_install(Http::new(), &offer, &installed, &folder, progress);
            Box::new(move |shell: &mut Shell| match result {
                Ok(relaunch) => {
                    shell.updates.restart = Some(relaunch);
                    Ok(())
                }
                Err(error) => Err(ShellError::Unavailable(format!(
                    "the update did not install: {error}"
                ))),
            })
        })
    }

    /// The command that starts the new version once this one quits, once an
    /// update is in place. The window starts it and closes.
    pub fn take_restart(&mut self) -> Option<Relaunch> {
        self.updates.restart.take()
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use cutlass_settings::Settings;
    use cutlass_update::{Platform, Version};

    use super::RUNNING_VERSION;
    use crate::shell::Shell;

    type Routes = Vec<(String, Vec<u8>)>;

    /// A loopback server whose routes `make` builds from its own address,
    /// answering ranges; it counts the requests.
    fn serve(make: impl FnOnce(&str) -> Routes) -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let routes = Arc::new(make(&base));
        let count = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&count);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let routes = Arc::clone(&routes);
                let counted = Arc::clone(&counted);
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut stream = stream;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            return;
                        }
                        counted.fetch_add(1, Ordering::SeqCst);
                        let path = line.split_whitespace().nth(1).unwrap_or("").to_owned();
                        let mut range = None;
                        loop {
                            let mut header = String::new();
                            if reader.read_line(&mut header).unwrap_or(0) == 0 {
                                return;
                            }
                            let header = header.trim_end().to_ascii_lowercase();
                            if header.is_empty() {
                                break;
                            }
                            if let Some(value) = header.strip_prefix("range: bytes=") {
                                let (start, end) = value.split_once('-').unwrap();
                                range = Some((
                                    start.parse::<usize>().unwrap(),
                                    end.parse::<usize>().unwrap() + 1,
                                ));
                            }
                        }
                        let body = routes
                            .iter()
                            .find(|(route, _)| *route == path)
                            .map(|(_, body)| body.clone())
                            .unwrap_or_default();
                        let (head, bytes) = match range {
                            Some((start, end)) => {
                                let end = end.min(body.len());
                                let head = format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\
                                     Content-Range: bytes {start}-{}/{}\r\n\r\n",
                                    end - start,
                                    end - 1,
                                    body.len()
                                );
                                (head, body[start..end].to_vec())
                            }
                            None => (
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                                    body.len()
                                ),
                                body,
                            ),
                        };
                        if stream.write_all(head.as_bytes()).is_err()
                            || stream.write_all(&bytes).is_err()
                        {
                            return;
                        }
                    }
                });
            }
        });
        (base, count)
    }

    /// `/feed` for release `tag`, its package for this platform, and the
    /// package's `.sha256`.
    fn release(base: &str, tag: &str, package: &[u8]) -> Routes {
        let name = Platform::current().unwrap().asset_name();
        let json = format!(
            r#"{{"tag_name":"{tag}","body":"Faster export\n- Fixes","assets":[
                {{"name":"{name}","size":{},"browser_download_url":"{base}/{name}"}},
                {{"name":"{name}.sha256","size":64,"browser_download_url":"{base}/{name}.sha256"}}]}}"#,
            package.len()
        );
        vec![
            ("/feed".to_owned(), json.into_bytes()),
            (format!("/{name}"), package.to_vec()),
            (
                format!("/{name}.sha256"),
                format!("{}  {name}\n", cutlass_download::Checksum::of(package)).into_bytes(),
            ),
        ]
    }

    fn new_shell(settings: Settings) -> Shell {
        let (decoders, encoders) = crate::register_codecs();
        Shell::new(decoders, encoders, settings)
    }

    fn wait(shell: &mut Shell) {
        let began = Instant::now();
        while shell.poll_update_check() {
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "the check never ended"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// A port nothing listens on, so a stray check fails instead of leaving
    /// the machine.
    fn nowhere(shell: &mut Shell) {
        "http://127.0.0.1:9/feed".clone_into(&mut shell.updates.feed);
    }

    #[test]
    fn with_the_switch_off_nothing_is_asked() {
        let mut settings = Settings::default();
        settings.updates.check = false;
        let mut shell = new_shell(settings);
        let (base, count) = serve(|base| release(base, "v99.0.0", b"package"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_updates_at_launch();
        assert!(!shell.poll_update_check());
        shell.check_for_updates();
        assert!(!shell.poll_update_check());
        assert!(shell.notice().contains("Settings"), "{}", shell.notice());
        assert_eq!(shell.settings().updates.last_check, 0);
        assert!(shell.update_offer().is_none());
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(count.load(Ordering::SeqCst), 0, "the feed was asked");
    }

    #[test]
    fn an_update_that_did_not_install_is_said_at_the_next_start() {
        let dir =
            std::env::temp_dir().join(format!("cutlass-desktop-failed-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("99.0.0")).unwrap();
        let mut shell = new_shell(Settings::default());
        shell.say_failed_install(&dir);
        assert!(shell.notice().is_empty(), "{}", shell.notice());
        std::fs::write(dir.join("99.0.0/not-installed.txt"), "2").unwrap();
        shell.say_failed_install(&dir);
        assert!(
            shell.notice().contains("99.0.0 did not install"),
            "{}",
            shell.notice()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn launch_looks_at_most_once_a_day() {
        let mut settings = Settings::default();
        settings.updates.last_check = super::now() - 60;
        let mut shell = new_shell(settings);
        nowhere(&mut shell);
        shell.check_updates_at_launch();
        assert!(!shell.poll_update_check(), "it looked a minute ago");

        let mut settings = Settings::default();
        settings.updates.last_check = super::now() - 2 * 24 * 60 * 60;
        let mut shell = new_shell(settings);
        nowhere(&mut shell);
        shell.check_updates_at_launch();
        assert!(shell.settings().updates.last_check >= super::now() - 5);
        wait(&mut shell);
        // A check nobody asked for fails quietly.
        assert!(shell.notice().is_empty(), "{}", shell.notice());
        assert!(shell.update_offer().is_none());
    }

    #[test]
    fn a_newer_release_is_offered_and_the_latest_says_so() {
        crate::test_log::path();
        let mut shell = new_shell(Settings::default());
        let (base, _) = serve(|base| release(base, "v99.0.0", b"package"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_for_updates();
        wait(&mut shell);
        let offer = shell.update_offer().unwrap();
        assert_eq!(offer.version, Version::parse("99.0.0").unwrap());
        assert_eq!(offer.notes_head(4), ["Faster export", "- Fixes"]);
        shell.decline_update();
        assert!(shell.update_offer().is_none());

        let (base, _) = serve(|base| release(base, &format!("v{RUNNING_VERSION}"), b"x"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_for_updates();
        wait(&mut shell);
        assert!(shell.update_offer().is_none());
        assert!(
            shell.notice().contains("is the latest version"),
            "{}",
            shell.notice()
        );

        nowhere(&mut shell);
        shell.check_for_updates();
        wait(&mut shell);
        assert!(
            shell.notice().starts_with("Could not check for updates"),
            "{}",
            shell.notice()
        );
        let log = crate::test_log::text();
        let has = |level: &str, words: &str| {
            log.lines()
                .any(|line| line.contains(&format!(" {level} ")) && line.contains(words))
        };
        assert!(has("INFO", "update check started (asked)"), "{log}");
        assert!(has("INFO", "update: Cutlass 99.0.0 is available"), "{log}");
        assert!(
            has("INFO", "update: Cutlass 99.0.0 declined for now"),
            "{log}"
        );
        assert!(has("INFO", "is the latest version"), "{log}");
        assert!(has("WARN", "update check: "), "{log}");
    }

    #[test]
    fn a_bare_binary_does_not_download_an_update() {
        let mut shell = new_shell(Settings::default());
        let (base, count) = serve(|base| release(base, "v99.0.0", b"package"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_for_updates();
        wait(&mut shell);
        assert!(shell.update_offer().is_some());
        let asked = count.load(Ordering::SeqCst);
        // The test binary is not an installed app.
        let error = shell.install_update().unwrap_err().to_string();
        assert!(error.contains("updates need"), "{error}");
        assert!(shell.job().is_none());
        assert_eq!(
            count.load(Ordering::SeqCst),
            asked,
            "the package was fetched"
        );
        assert!(shell.take_restart().is_none());
    }

    #[test]
    fn an_update_refused_while_a_job_runs_is_still_offered() {
        let mut shell = new_shell(Settings::default());
        let (base, _) = serve(|base| release(base, "v99.0.0", b"package"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_for_updates();
        wait(&mut shell);
        let (go, gate) = std::sync::mpsc::channel::<()>();
        shell
            .start_job("Import", move |_| {
                let _ = gate.recv();
                Box::new(|_: &mut Shell| Ok(()))
            })
            .unwrap();
        let error = shell.install_update().unwrap_err().to_string();
        assert_eq!(error, "Import is still running");
        assert!(shell.update_offer().is_some());
        go.send(()).unwrap();
        crate::shell::tests::land_job(&mut shell);
    }

    /// The restart is asked for though a project was opened while the
    /// package came down: on Windows only the restart installs it.
    #[cfg(unix)]
    #[test]
    fn an_update_lands_in_whatever_project_is_open_by_then() {
        use cutlass_update::Installed;

        let temp = crate::shell::tests::Temp::new();
        let project = temp.path.join("project");
        cutlass_store::Folder::new(cutlass_model::Draft::empty("draft"))
            .save(&project)
            .unwrap();
        let image = temp.path.join("Cutlass.AppImage");
        std::fs::write(&image, b"old").unwrap();
        let mut shell = new_shell(Settings::default());
        let (base, _) = serve(|base| release(base, "v99.0.0", b"package"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_for_updates();
        wait(&mut shell);
        let offer = shell.update_offer().unwrap().clone();
        shell
            .start_install(
                offer,
                Installed::AppImage(image.clone()),
                temp.path.join("Updates"),
            )
            .unwrap();
        shell.open_folder(&project).unwrap();
        crate::shell::tests::land_job(&mut shell);
        assert_eq!(std::fs::read(&image).unwrap(), b"package");
        assert_eq!(shell.notice(), "");
        assert!(shell.take_restart().is_some(), "the restart was dropped");
    }

    #[cfg(unix)]
    #[test]
    fn an_app_that_cannot_be_replaced_is_told_so_before_the_download() {
        use std::os::unix::fs::PermissionsExt;

        use cutlass_update::Installed;

        let temp = crate::shell::tests::Temp::new();
        let place = temp.path.join("place");
        std::fs::create_dir(&place).unwrap();
        let image = place.join("Cutlass.AppImage");
        std::fs::write(&image, b"old").unwrap();
        let mut shell = new_shell(Settings::default());
        let (base, count) = serve(|base| release(base, "v99.0.0", b"package"));
        shell.updates.feed = format!("{base}/feed");
        shell.check_for_updates();
        wait(&mut shell);
        let offer = shell.update_offer().unwrap().clone();
        let asked = count.load(Ordering::SeqCst);
        let mode = |mode| std::fs::set_permissions(&place, PermissionsExt::from_mode(mode));
        mode(0o555).unwrap();
        // The superuser may write anywhere, so there is nothing to refuse.
        let refused = std::fs::write(place.join("trial"), b"x").is_err();
        if refused {
            shell
                .start_install(
                    offer,
                    Installed::AppImage(image.clone()),
                    temp.path.join("Updates"),
                )
                .unwrap();
            crate::shell::tests::land_job(&mut shell);
        }
        mode(0o755).unwrap();
        if refused {
            let said = format!("{:?}", shell.failed_job());
            assert!(said.contains("Move it to a folder of your own"), "{said}");
            assert_eq!(count.load(Ordering::SeqCst), asked, "something was fetched");
            assert!(!temp.path.join("Updates").exists());
            assert_eq!(std::fs::read(&image).unwrap(), b"old");
        }
    }

    #[cfg(unix)]
    #[test]
    fn the_job_downloads_checks_and_puts_the_package_in_place() {
        use super::fetch_and_install;
        use cutlass_update::Installed;

        use crate::jobs::Progress;

        let dir =
            std::env::temp_dir().join(format!("cutlass-desktop-update-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("Cutlass.AppImage");
        std::fs::write(&image, b"old").unwrap();
        let package: Vec<u8> = (0..1_500_000u32).map(|index| (index % 249) as u8).collect();
        let (base, _) = serve(|base| release(base, "v99.0.0", &package));
        let running = Version::parse("0.0.1").unwrap();
        let platform = Platform::current().unwrap();
        let offer = cutlass_update::check(
            &cutlass_download::Http::new(),
            &format!("{base}/feed"),
            &running,
            platform,
        )
        .unwrap()
        .unwrap();
        let progress = Progress::default();
        let relaunch = fetch_and_install(
            cutlass_download::Http::new(),
            &offer,
            &Installed::AppImage(image.clone()),
            &dir.join("Updates"),
            &progress,
        )
        .unwrap();
        assert_eq!(std::fs::read(&image).unwrap(), package);
        assert_eq!(relaunch.args.last().unwrap(), image.as_os_str());
        assert!(
            !dir.join("Updates/99.0.0")
                .join(&offer.package.name)
                .exists(),
            "the installed package is removed"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
