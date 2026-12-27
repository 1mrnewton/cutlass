//! Putting a checked package in place of the running app, and starting the
//! new one once this process has quit.
//!
//! macOS swaps the `.app` bundle from the DMG. Windows runs the installer
//! silently into the same folder after this process exits. Linux renames
//! the new AppImage over `$APPIMAGE`.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::fetch::io;
use crate::{Platform, UpdateError, Version};

/// The code requirement a new `Cutlass.app` must meet before it replaces the
/// one installed: signed with a Developer ID Application certificate of the
/// team that releases Cutlass. The release's own checksum says nothing of who
/// made the package, and a signature alone says only that someone did.
pub const MAC_SIGNER: &str = "anchor apple generic \
    and certificate 1[field.1.2.840.113635.100.6.2.6] exists \
    and certificate leaf[field.1.2.840.113635.100.6.1.13] exists \
    and certificate leaf[subject.OU] = \"FR82ZG29F6\"";

/// Where the running app was installed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Installed {
    /// The `.app` bundle on macOS.
    Bundle(PathBuf),
    /// The folder the Windows installer wrote, with `uninstall.exe`.
    Folder(PathBuf),
    /// The AppImage file on Linux.
    AppImage(PathBuf),
}

impl Installed {
    /// The running app's install, from its executable and `$APPIMAGE`.
    pub fn current(platform: Platform) -> Result<Self, UpdateError> {
        let exe = std::env::current_exe()
            .map_err(|error| UpdateError::NotInstalled(format!("this app's path: {error}")))?;
        // Links are followed to the real bundle. On Windows the path is left as
        // it is: a canonical one starts with `\\?\`, which the installer and
        // PowerShell are handed and which many programs do not take.
        let exe = if cfg!(windows) {
            exe
        } else {
            exe.canonicalize().unwrap_or(exe)
        };
        let appimage = std::env::var_os("APPIMAGE");
        Self::detect(platform, &exe, appimage.as_deref())
    }

    /// The install `exe` runs from. A binary outside a bundle, an installer
    /// folder or an AppImage is refused: only the packaged app updates.
    pub fn detect(
        platform: Platform,
        exe: &Path,
        appimage: Option<&OsStr>,
    ) -> Result<Self, UpdateError> {
        match platform {
            Platform::MacOs { .. } => {
                let bundle = exe
                    .parent()
                    .filter(|dir| dir.file_name() == Some(OsStr::new("MacOS")))
                    .and_then(Path::parent)
                    .filter(|dir| dir.file_name() == Some(OsStr::new("Contents")))
                    .and_then(Path::parent)
                    .filter(|dir| dir.extension() == Some(OsStr::new("app")))
                    .filter(|dir| dir.join("Contents").join("Info.plist").is_file());
                bundle
                    .map(|dir| Self::Bundle(dir.to_path_buf()))
                    .ok_or_else(|| {
                        UpdateError::NotInstalled(
                            "updates need Cutlass.app; this copy runs outside an app bundle"
                                .to_owned(),
                        )
                    })
            }
            Platform::Windows { .. } => exe
                .parent()
                .filter(|dir| dir.join("uninstall.exe").is_file())
                .map(|dir| Self::Folder(dir.to_path_buf()))
                .ok_or_else(|| {
                    UpdateError::NotInstalled(
                        "updates need Cutlass installed by its installer".to_owned(),
                    )
                }),
            Platform::Linux { .. } => appimage
                .map(PathBuf::from)
                .filter(|path| path.is_absolute() && path.is_file())
                .map(Self::AppImage)
                .ok_or_else(|| {
                    UpdateError::NotInstalled("updates need the Cutlass AppImage".to_owned())
                }),
        }
    }

    /// Whether a new version can be put beside this one, asked before a
    /// package is downloaded: an app opened from its disk image, or in a
    /// folder this account may not change, is refused with what to do. It
    /// makes a folder there and takes it away, as only that tells. The
    /// Windows installer writes only once the app has quit, and is not asked.
    pub fn check_place(&self) -> Result<(), UpdateError> {
        let (app, home) = match self {
            Self::Bundle(bundle) if bundle.parent() == Some(Path::new("/Applications")) => {
                (bundle, "the Applications folder in your home folder")
            }
            Self::Bundle(bundle) => (bundle, "Applications"),
            Self::AppImage(appimage) => (appimage, "a folder of your own"),
            Self::Folder(_) => return Ok(()),
        };
        let trial = beside(app, "check")?;
        // One a crash left would be in the way.
        let _ = fs::remove_dir(&trial);
        match fs::create_dir(&trial) {
            Ok(()) => {
                let _ = fs::remove_dir(&trial);
                Ok(())
            }
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::ReadOnlyFilesystem | ErrorKind::PermissionDenied
                ) =>
            {
                let folder = app.parent().unwrap_or(app).display();
                Err(UpdateError::NotInstalled(format!(
                    "this copy of Cutlass is in {folder}, which cannot be changed. Move it to \
                     {home}, open it from there and check for updates again"
                )))
            }
            Err(error) => Err(io(&trial, &error)),
        }
    }
}

/// A command run after this process exits: it waits for `pid`, then starts
/// the app (on Windows, installs first). [`Relaunch::spawn`] starts it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relaunch {
    pub program: OsString,
    pub args: Vec<OsString>,
}

/// The POSIX wait: `$1` is the pid, the rest the command. It gives up
/// waiting after two minutes.
const WAIT_THEN_RUN: &str = "pid=$1; shift; i=0; \
    while kill -0 \"$pid\" 2>/dev/null && [ $i -lt 600 ]; do sleep 0.2; i=$((i+1)); done; \
    exec \"$@\"";

impl Relaunch {
    /// `command` once process `pid` is gone, through `/bin/sh`.
    #[must_use]
    pub fn after(pid: u32, command: &[&OsStr]) -> Self {
        let mut args: Vec<OsString> = vec![
            "-c".into(),
            WAIT_THEN_RUN.into(),
            "cutlass-relaunch".into(),
            pid.to_string().into(),
        ];
        args.extend(command.iter().map(|part| part.to_os_string()));
        Self {
            program: "/bin/sh".into(),
            args,
        }
    }

    /// Windows: wait for `pid`, run `installer` silently into `folder`, then
    /// start `folder\cutlass.exe`, through PowerShell. An installer that
    /// ends with anything but 0, or does not start, leaves the
    /// [`NOT_INSTALLED`] file beside it, and the version still there starts:
    /// a silent install shows nothing itself.
    #[must_use]
    pub fn windows_installer(pid: u32, installer: &Path, folder: &Path) -> Self {
        let folder_text = single_quoted(folder);
        // Without a process to ask, `ExitCode` is empty, which is not 0.
        let script = format!(
            "Wait-Process -Id {pid} -Timeout 120 -ErrorAction SilentlyContinue; \
             $done = Start-Process -Wait -PassThru -FilePath '{}' \
             -ArgumentList '/S','/D={folder_text}'; \
             if ($done.ExitCode -ne 0) {{ \
             Set-Content -LiteralPath '{}' -Value $done.ExitCode }}; \
             Start-Process -FilePath '{folder_text}\\cutlass.exe'",
            single_quoted(installer),
            single_quoted(&installer.with_file_name(NOT_INSTALLED)),
        );
        Self {
            program: "powershell.exe".into(),
            args: [
                "-NoProfile",
                "-NonInteractive",
                "-WindowStyle",
                "Hidden",
                "-Command",
                &script,
            ]
            .iter()
            .map(OsString::from)
            .collect(),
        }
    }

    /// Start the command on its own, detached from this process, so it
    /// outlives it.
    pub fn spawn(&self) -> std::io::Result<()> {
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // A hidden console, not none: PowerShell can end before it runs
            // its script when it is started with no console at all.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            command.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
        }
        command.spawn().map(drop)
    }
}

/// The file a failed Windows install leaves in its version's folder of the
/// updates folder, holding the installer's exit code: 1 when it was
/// cancelled and 2 when it gave up
/// (<https://nsis.sourceforge.io/Docs/AppendixD.html>).
const NOT_INSTALLED: &str = "not-installed.txt";

/// The newer version whose install into this app failed, from the updates
/// folder `folder`. It is said once: the file that tells it is removed.
#[must_use]
pub fn take_failed_install(folder: &Path, running: &Version) -> Option<Version> {
    let mut failed = None;
    for entry in fs::read_dir(folder).ok()?.flatten() {
        let mark = entry.path().join(NOT_INSTALLED);
        if !mark.is_file() || fs::remove_file(&mark).is_err() {
            continue;
        }
        let version = entry.file_name().to_str().and_then(Version::parse);
        failed = failed.max(version.filter(|version| version > running));
    }
    failed
}

/// `path` as it is written between single quotes in a PowerShell script.
/// PowerShell takes the curly single quotes for straight ones, so each of
/// them ends the text too unless it is doubled.
fn single_quoted(path: &Path) -> String {
    let mut text = String::new();
    for letter in path.display().to_string().chars() {
        if matches!(
            letter,
            '\'' | '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}'
        ) {
            text.push(letter);
        }
        text.push(letter);
    }
    text
}

/// Install `package` (checked already) over `installed`, as `version`, and
/// say what to run once process `pid` has quit. On macOS the new app must be
/// signed by [`MAC_SIGNER`].
pub fn install(
    installed: &Installed,
    package: &Path,
    version: &Version,
    pid: u32,
) -> Result<Relaunch, UpdateError> {
    install_signed(installed, package, version, pid, MAC_SIGNER)
}

/// [`install`], with `signer` as the code requirement a new macOS app must
/// meet.
pub fn install_signed(
    installed: &Installed,
    package: &Path,
    version: &Version,
    pid: u32,
    signer: &str,
) -> Result<Relaunch, UpdateError> {
    if !package.is_file() {
        return Err(UpdateError::Install(format!(
            "{} is not there",
            package.display()
        )));
    }
    match installed {
        Installed::Bundle(bundle) => {
            swap_bundle(package, bundle, version, signer)?;
            Ok(Relaunch::after(
                pid,
                &[
                    OsStr::new("/usr/bin/open"),
                    OsStr::new("-n"),
                    bundle.as_os_str(),
                ],
            ))
        }
        Installed::Folder(folder) => Ok(Relaunch::windows_installer(pid, package, folder)),
        Installed::AppImage(appimage) => {
            replace_appimage(package, appimage)?;
            Ok(Relaunch::after(pid, &[appimage.as_os_str()]))
        }
    }
}

/// `<parent>/.<name>.<suffix>` beside `path`.
fn beside(path: &Path, suffix: &str) -> Result<PathBuf, UpdateError> {
    let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
        return Err(UpdateError::Install(format!(
            "{} has no folder",
            path.display()
        )));
    };
    let mut hidden = OsString::from(".");
    hidden.push(name);
    hidden.push(".");
    hidden.push(suffix);
    Ok(parent.join(hidden))
}

/// Run a tool and fail with what it said.
fn run(program: &str, args: &[&OsStr]) -> Result<String, UpdateError> {
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| UpdateError::Install(format!("{program}: {error}")))?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
    } else {
        Err(UpdateError::Install(format!(
            "{program} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )))
    }
}

/// One key of a bundle's Info.plist.
fn plist_value(bundle: &Path, key: &str) -> Result<String, UpdateError> {
    let plist = bundle.join("Contents").join("Info.plist");
    run(
        "/usr/bin/plutil",
        &[
            OsStr::new("-extract"),
            OsStr::new(key),
            OsStr::new("raw"),
            OsStr::new("-o"),
            OsStr::new("-"),
            plist.as_os_str(),
        ],
    )
}

/// Detaches the DMG when dropped, whatever happened in between.
struct Mounted(PathBuf);

impl Drop for Mounted {
    fn drop(&mut self) {
        let point = self.0.as_os_str();
        if run(
            "/usr/bin/hdiutil",
            &[OsStr::new("detach"), OsStr::new("-quiet"), point],
        )
        .is_err()
        {
            let _ = run(
                "/usr/bin/hdiutil",
                &[
                    OsStr::new("detach"),
                    OsStr::new("-force"),
                    OsStr::new("-quiet"),
                    point,
                ],
            );
        }
        let _ = fs::remove_dir(&self.0);
    }
}

/// Mount `dmg`, copy its `Cutlass.app` beside `bundle`, check that `signer`
/// signed it, its version and its identifier, and swap it in: the old bundle
/// is renamed aside, the new one renamed in, the old one removed.
fn swap_bundle(
    dmg: &Path,
    bundle: &Path,
    version: &Version,
    signer: &str,
) -> Result<(), UpdateError> {
    let point = std::env::temp_dir().join(format!(
        "cutlass-update-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos())
    ));
    fs::create_dir_all(&point).map_err(|error| io(&point, &error))?;
    run(
        "/usr/bin/hdiutil",
        &[
            OsStr::new("attach"),
            OsStr::new("-nobrowse"),
            OsStr::new("-readonly"),
            OsStr::new("-noautoopen"),
            OsStr::new("-quiet"),
            OsStr::new("-mountpoint"),
            point.as_os_str(),
            dmg.as_os_str(),
        ],
    )
    .inspect_err(|_| {
        let _ = fs::remove_dir(&point);
    })?;
    let mounted = Mounted(point);
    let source = mounted.0.join("Cutlass.app");
    if !source.join("Contents").join("Info.plist").is_file() {
        return Err(UpdateError::Install(
            "the DMG holds no Cutlass.app".to_owned(),
        ));
    }
    let staged = beside(bundle, "update")?;
    let old = beside(bundle, "old")?;
    for leftover in [&staged, &old] {
        if leftover.exists() {
            fs::remove_dir_all(leftover).map_err(|error| io(leftover, &error))?;
        }
    }
    let checked = (|| {
        run("/usr/bin/ditto", &[source.as_os_str(), staged.as_os_str()])?;
        run(
            "/usr/bin/codesign",
            &[
                OsStr::new("--verify"),
                OsStr::new("--strict"),
                OsStr::new(&format!("-R={signer}")),
                staged.as_os_str(),
            ],
        )?;
        let found = plist_value(&staged, "CFBundleShortVersionString")?;
        if Version::parse(&found).as_ref() != Some(version) {
            return Err(UpdateError::Install(format!(
                "the package holds version {found}, not {version}"
            )));
        }
        let ours = plist_value(bundle, "CFBundleIdentifier")?;
        let theirs = plist_value(&staged, "CFBundleIdentifier")?;
        if ours != theirs {
            return Err(UpdateError::Install(format!(
                "the package is {theirs}, not {ours}"
            )));
        }
        Ok(())
    })();
    drop(mounted);
    if let Err(error) = checked {
        let _ = fs::remove_dir_all(&staged);
        return Err(error);
    }
    fs::rename(bundle, &old).map_err(|error| {
        let _ = fs::remove_dir_all(&staged);
        io(bundle, &error)
    })?;
    if let Err(error) = fs::rename(&staged, bundle) {
        let _ = fs::rename(&old, bundle);
        let _ = fs::remove_dir_all(&staged);
        return Err(io(bundle, &error));
    }
    let _ = fs::remove_dir_all(&old);
    Ok(())
}

/// Copy `package` beside `appimage`, make it executable, and rename it over
/// `appimage`.
fn replace_appimage(package: &Path, appimage: &Path) -> Result<(), UpdateError> {
    let staged = beside(appimage, "update")?;
    let finish = || -> Result<(), UpdateError> {
        // The whole of it is on the disk before it takes the app's place, so
        // a power cut leaves the old app or the new one, never half of one.
        let copied = (|| {
            let mut from = fs::File::open(package)?;
            let mut to = cutlass_files::create_fresh(&staged)?;
            std::io::copy(&mut from, &mut to)?;
            to.sync_all()
        })();
        copied.map_err(|error| io(&staged, &error))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&staged, fs::Permissions::from_mode(0o755))
                .map_err(|error| io(&staged, &error))?;
        }
        fs::rename(&staged, appimage).map_err(|error| io(appimage, &error))?;
        cutlass_files::sync_parent(appimage);
        Ok(())
    };
    finish().inspect_err(|_| {
        let _ = fs::remove_file(&staged);
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::fs;
    use std::path::{Path, PathBuf};

    use super::{Installed, NOT_INSTALLED, Relaunch, take_failed_install};
    use crate::{Platform, UpdateError, Version};

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("cutlass-update-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, b"x").unwrap();
    }

    #[test]
    fn only_a_bundle_counts_on_macos() {
        let dir = scratch("bundle");
        let app = dir.join("Cutlass.app");
        let exe = app.join("Contents/MacOS/cutlass");
        touch(&exe);
        assert!(
            matches!(
                Installed::detect(Platform::MacOs { arch: "aarch64" }, &exe, None),
                Err(UpdateError::NotInstalled(_))
            ),
            "no Info.plist yet"
        );
        touch(&app.join("Contents/Info.plist"));
        assert_eq!(
            Installed::detect(Platform::MacOs { arch: "aarch64" }, &exe, None).unwrap(),
            Installed::Bundle(app.clone())
        );
        let bare = dir.join("target/debug/cutlass");
        touch(&bare);
        let refused =
            Installed::detect(Platform::MacOs { arch: "aarch64" }, &bare, None).unwrap_err();
        assert!(refused.to_string().contains("Cutlass.app"), "{refused}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_the_installer_folder_counts_on_windows() {
        let dir = scratch("folder");
        let exe = dir.join("Cutlass/cutlass.exe");
        touch(&exe);
        assert!(Installed::detect(Platform::Windows { arch: "x86_64" }, &exe, None).is_err());
        touch(&dir.join("Cutlass/uninstall.exe"));
        assert_eq!(
            Installed::detect(Platform::Windows { arch: "x86_64" }, &exe, None).unwrap(),
            Installed::Folder(dir.join("Cutlass"))
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_an_appimage_counts_on_linux() {
        let dir = scratch("appimage");
        let image = dir.join("Cutlass-x86_64.AppImage");
        let linux = Platform::Linux { arch: "x86_64" };
        let exe = Path::new("/tmp/.mount_x/usr/bin/cutlass");
        assert!(Installed::detect(linux, exe, None).is_err());
        assert!(
            Installed::detect(linux, exe, Some(image.as_os_str())).is_err(),
            "missing"
        );
        touch(&image);
        assert!(Installed::detect(linux, exe, Some(OsStr::new("relative.AppImage"))).is_err());
        assert_eq!(
            Installed::detect(linux, exe, Some(image.as_os_str())).unwrap(),
            Installed::AppImage(image.clone())
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_that_cannot_be_changed_is_refused_with_what_to_do() {
        use std::os::unix::fs::PermissionsExt;

        let dir = scratch("place");
        let image = dir.join("Cutlass.AppImage");
        let app = dir.join("Cutlass.app");
        touch(&image);
        touch(&app.join("Contents/Info.plist"));
        let places = [Installed::AppImage(image), Installed::Bundle(app)];
        for place in &places {
            assert_eq!(place.check_place(), Ok(()));
        }
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2, "nothing is left");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
        // The superuser may write anywhere, and is let through.
        if fs::write(dir.join("trial"), b"x").is_err() {
            for (place, home) in places.iter().zip(["a folder of your own", "Applications"]) {
                let error = place.check_place().unwrap_err();
                assert!(matches!(error, UpdateError::NotInstalled(_)), "{error}");
                let said = error.to_string();
                assert!(said.contains(&dir.display().to_string()), "{said}");
                assert!(said.contains(&format!("Move it to {home}")), "{said}");
            }
        }
        // The installer runs after the app quits, and is left to say so itself.
        assert_eq!(Installed::Folder(dir.clone()).check_place(), Ok(()));
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn an_appimage_is_replaced_whole_and_made_executable() {
        use std::os::unix::fs::PermissionsExt;

        use super::{beside, install};
        use crate::Version;

        let dir = scratch("replace");
        let image = dir.join("Cutlass.AppImage");
        fs::write(&image, b"old").unwrap();
        let package = dir.join("download/Cutlass-x86_64.AppImage");
        touch(&package);
        fs::write(&package, b"new image").unwrap();
        let version = Version::parse("0.2.0").unwrap();
        // A link left at the name the new image is staged at is not followed.
        let mine = dir.join("mine");
        fs::write(&mine, b"mine").unwrap();
        std::os::unix::fs::symlink(&mine, beside(&image, "update").unwrap()).unwrap();
        let relaunch =
            install(&Installed::AppImage(image.clone()), &package, &version, 42).unwrap();
        assert_eq!(fs::read(&image).unwrap(), b"new image");
        assert_eq!(fs::read(&mine).unwrap(), b"mine");
        assert_eq!(
            fs::metadata(&image).unwrap().permissions().mode() & 0o777,
            0o755
        );
        assert!(!beside(&image, "update").unwrap().exists());
        assert_eq!(relaunch.program, "/bin/sh");
        assert_eq!(relaunch.args[3], "42");
        assert_eq!(relaunch.args[4], image.as_os_str());
        let missing = install(
            &Installed::AppImage(image.clone()),
            &dir.join("nothing"),
            &version,
            42,
        );
        assert!(matches!(missing, Err(UpdateError::Install(_))));
        assert_eq!(fs::read(&image).unwrap(), b"new image");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn windows_installs_silently_into_its_folder_after_the_app_quits() {
        let folder = Path::new(r"C:\Users\O'Neil Ama\AppData\Local\Programs\Cutlass");
        let installer = Path::new(
            r"C:\Users\O'Neil Ama\AppData\Roaming\Cutlass\Cache\Updates\0.2.0\Cutlass-x86_64-setup.exe",
        );
        let relaunch = Relaunch::windows_installer(4321, installer, folder);
        assert_eq!(relaunch.program, "powershell.exe");
        let script = relaunch.args.last().unwrap().to_str().unwrap();
        assert!(script.starts_with("Wait-Process -Id 4321 "), "{script}");
        assert!(
            script.contains(r"-FilePath 'C:\Users\O''Neil Ama\AppData\Roaming"),
            "{script}"
        );
        assert!(
            script.contains(
                r"-ArgumentList '/S','/D=C:\Users\O''Neil Ama\AppData\Local\Programs\Cutlass'"
            ),
            "{script}"
        );
        // The install waits; the relaunch comes after it.
        let waits = script.find("Start-Process -Wait -PassThru").unwrap();
        let starts = script.rfind("Start-Process -FilePath").unwrap();
        assert!(waits < starts);
        assert!(
            script[starts..].contains(r"Cutlass\cutlass.exe'"),
            "{script}"
        );
        // Between them, how the installer ended.
        let ended = script.find("if ($done.ExitCode -ne 0) { ").unwrap();
        assert!(waits < ended && ended < starts, "{script}");
        assert!(script[ended..starts].contains("not-installed.txt' -Value"));
    }

    #[test]
    fn an_install_that_failed_is_said_once() {
        let dir = scratch("failed-install");
        let running = Version::parse("0.9.1").unwrap();
        assert_eq!(take_failed_install(&dir.join("none"), &running), None);
        for version in ["0.9.1", "0.10.0", "not a version"] {
            fs::create_dir_all(dir.join(version)).unwrap();
        }
        assert_eq!(take_failed_install(&dir, &running), None);
        for version in ["0.9.1", "0.10.0", "not a version"] {
            fs::write(dir.join(version).join(NOT_INSTALLED), "2").unwrap();
        }
        // The version that runs did install, whatever an older file says.
        assert_eq!(
            take_failed_install(&dir, &running),
            Version::parse("0.10.0")
        );
        assert_eq!(take_failed_install(&dir, &running), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_curly_quote_in_a_folder_name_does_not_end_the_text_in_the_script() {
        let relaunch = Relaunch::windows_installer(
            1,
            Path::new("C:\\setup.exe"),
            Path::new("C:\\Ama\u{2019}s; calc \u{2018}\u{201a}\u{201b}"),
        );
        let script = relaunch.args.last().unwrap().to_str().unwrap();
        let written =
            "Ama\u{2019}\u{2019}s; calc \u{2018}\u{2018}\u{201a}\u{201a}\u{201b}\u{201b}'";
        assert!(script.contains(written), "{script}");
    }

    #[cfg(unix)]
    #[test]
    fn the_relaunch_waits_for_the_app_to_quit() {
        use std::time::{Duration, Instant};

        let dir = scratch("relaunch");
        let mark = dir.join("started");
        let mut app = std::process::Command::new("/bin/sleep")
            .arg("1")
            .spawn()
            .unwrap();
        let began = Instant::now();
        Relaunch::after(app.id(), &[OsStr::new("/usr/bin/touch"), mark.as_os_str()])
            .spawn()
            .unwrap();
        std::thread::sleep(Duration::from_millis(400));
        assert!(!mark.exists(), "it ran while the app was up");
        app.wait().unwrap();
        while !mark.exists() && began.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(mark.exists(), "it never ran");
        assert!(began.elapsed() >= Duration::from_millis(900));
        fs::remove_dir_all(&dir).unwrap();
    }
}
