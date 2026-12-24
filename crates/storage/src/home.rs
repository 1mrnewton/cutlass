//! The one folder everything Cutlass writes lives under.
//!
//! A shell names the root and nothing else. The projects, the templates, the cache, the
//! downloads, the proxies, the models, the logs, and the settings file are
//! laid out here, the same on every platform. Bundled resources are not under
//! the root: they ship read-only inside the app package.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::StorageError;

const PROJECTS: &str = "Projects";
const TEMPLATES: &str = "Templates";
const CACHE: &str = "Cache";
/// Filmstrip thumbnails kept between runs, inside the cache.
pub const THUMBNAILS: &str = "Thumbnails";
const RENDERS: &str = "Renders";
const UPDATES: &str = "Updates";
const DOWNLOADS: &str = "Downloads";
const PROXIES: &str = "Proxies";
const MODELS: &str = "Models";
const LOGS: &str = "Logs";
const SETTINGS: &str = "settings.json";
const PRESETS: &str = "Presets";
const TEXT_PRESETS: &str = "text.json";
const COLOUR_PRESETS: &str = "colour.json";
const EFFECT_PRESETS: &str = "Effects";
const FONTS: &str = "Fonts";
const STICKERS: &str = "Stickers";
const CONTENT: &str = "Content";
const ASSISTANT: &str = "Assistant";
const NOTES: &str = "notes.md";

/// The Cutlass root and the folders under it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Home {
    root: PathBuf,
}

impl Home {
    /// Name the layout under `root` without touching the disk.
    ///
    /// The root must be absolute, so the folders do not move with the
    /// working directory.
    pub fn at(root: impl Into<PathBuf>) -> Result<Self, StorageError> {
        let root = root.into();
        if !root.is_absolute() {
            return Err(StorageError::NotAbsolute { path: root });
        }
        Ok(Self { root })
    }

    /// Name the layout under `root` and create every folder in it.
    ///
    /// The settings file is not written. A root that is a file, or a folder
    /// under it that is a file, is refused.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, StorageError> {
        let home = Self::at(root)?;
        for folder in home.folders() {
            fs::create_dir_all(&folder).map_err(|error| {
                if folder.exists() && !folder.is_dir() {
                    StorageError::NotADirectory {
                        path: folder.clone(),
                    }
                } else {
                    StorageError::Io {
                        path: folder.clone(),
                        message: error.to_string(),
                    }
                }
            })?;
        }
        Ok(home)
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// One folder per project.
    #[must_use]
    pub fn projects(&self) -> PathBuf {
        self.root.join(PROJECTS)
    }

    /// One folder per project template the user saved. A template is a
    /// project folder with some clips marked; the bundled ones ship
    /// read-only inside the app package instead.
    #[must_use]
    pub fn templates(&self) -> PathBuf {
        self.root.join(TEMPLATES)
    }

    /// Previews, thumbnails, and the index. Eviction may empty it.
    #[must_use]
    pub fn cache(&self) -> PathBuf {
        self.root.join(CACHE)
    }

    /// Filmstrip thumbnails kept between runs, inside the cache, so a
    /// project opened again shows its filmstrips without decoding them.
    #[must_use]
    pub fn thumbnails(&self) -> PathBuf {
        self.cache().join(THUMBNAILS)
    }

    /// Marks of GPU pipeline builds under way, kept across launches so a
    /// build that kills the process is not tried forever (under the cache,
    /// so clearing it tries every one again).
    #[must_use]
    pub fn gpu_checks(&self) -> PathBuf {
        self.cache().join("GPU")
    }

    /// Timeline stretches drawn ahead for the preview, inside the cache.
    #[must_use]
    pub fn renders(&self) -> PathBuf {
        self.cache().join(RENDERS)
    }

    /// Downloaded app updates, inside the cache, until one is installed.
    #[must_use]
    pub fn updates(&self) -> PathBuf {
        self.cache().join(UPDATES)
    }

    /// Stock footage and packages the user kept. Never evicted.
    #[must_use]
    pub fn downloads(&self) -> PathBuf {
        self.root.join(DOWNLOADS)
    }

    /// Smaller copies of source media for editing.
    #[must_use]
    pub fn proxies(&self) -> PathBuf {
        self.root.join(PROXIES)
    }

    /// Speech and other model weights.
    #[must_use]
    pub fn models(&self) -> PathBuf {
        self.root.join(MODELS)
    }

    #[must_use]
    pub fn logs(&self) -> PathBuf {
        self.root.join(LOGS)
    }

    #[must_use]
    pub fn settings_file(&self) -> PathBuf {
        self.root.join(SETTINGS)
    }

    /// The notes the assistant is given at the start of each turn while
    /// Memory is on. Its folder is made when the notes are first written.
    #[must_use]
    pub fn assistant_notes_file(&self) -> PathBuf {
        self.root.join(ASSISTANT).join(NOTES)
    }

    /// Where the assistant keeps its conversation about the project at
    /// `project`, named by the folder's path so it stays the same across
    /// builds. Its folder is made when the first turn is kept.
    #[must_use]
    pub fn assistant_chat_file(&self, project: &Path) -> PathBuf {
        let hash = project
            .to_string_lossy()
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            });
        self.root
            .join(ASSISTANT)
            .join("chats")
            .join(format!("{hash:016x}.json"))
    }

    /// The cloud model's keys, by provider, apart from the settings. Its
    /// folder is made when the first key is kept.
    #[must_use]
    pub fn assistant_keys_file(&self) -> PathBuf {
        self.root.join(ASSISTANT).join("keys.json")
    }

    /// The looks saved with a text's "Save as preset". Its folder is made
    /// when the first look is saved.
    #[must_use]
    pub fn text_presets_file(&self) -> PathBuf {
        self.root.join(PRESETS).join(TEXT_PRESETS)
    }

    /// The colour work saved with the Adjust tab's "Save as preset". Its
    /// folder is made when the first preset is saved.
    #[must_use]
    pub fn colour_presets_file(&self) -> PathBuf {
        self.root.join(PRESETS).join(COLOUR_PRESETS)
    }

    /// The effects saved with a clip's "Save as preset", one recipe file
    /// each. Its folder is made when the first is saved.
    #[must_use]
    pub fn effect_presets(&self) -> PathBuf {
        self.root.join(PRESETS).join(EFFECT_PRESETS)
    }

    /// Font files the person adds for their titles, beside the system's.
    /// The folder is not made here; one that is missing holds no fonts.
    #[must_use]
    pub fn fonts(&self) -> PathBuf {
        self.root.join(FONTS)
    }

    /// What was downloaded from Cutlass's content: the last index that
    /// checked, and each sticker set.
    #[must_use]
    pub fn content(&self) -> PathBuf {
        self.root.join(CONTENT)
    }

    /// The stickers the person imports for every project, one file each.
    /// The folder is made when the first is imported.
    #[must_use]
    pub fn stickers(&self) -> PathBuf {
        self.root.join(STICKERS)
    }

    fn folders(&self) -> [PathBuf; 6] {
        [
            self.projects(),
            self.cache(),
            self.downloads(),
            self.proxies(),
            self.models(),
            self.logs(),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Host {
    Mac,
    Windows,
    Other,
}

const fn current_host() -> Host {
    if cfg!(target_os = "macos") {
        Host::Mac
    } else if cfg!(target_os = "windows") {
        Host::Windows
    } else {
        Host::Other
    }
}

/// The desktop's private root when the user has not chosen one.
///
/// macOS: `~/Library/Application Support/Cutlass`. Windows:
/// `%APPDATA%\Cutlass`. Elsewhere: `$XDG_DATA_HOME/cutlass`, else
/// `~/.local/share/cutlass`. A relative `$XDG_DATA_HOME` counts as unset, as
/// its specification says, and with no `$HOME` the system is asked for the
/// user's home folder. With none of these, a folder of this user's in the
/// temporary directory, which other users can also write in, so the folder
/// is one they cannot have made. A phone passes its app container to
/// [`Home::open`] instead.
#[must_use]
pub fn desktop_home() -> Home {
    let root = root_from(
        current_host(),
        variable("HOME")
            .filter(|home| home.is_absolute())
            .or_else(env::home_dir)
            .as_deref(),
        variable("APPDATA").as_deref(),
        variable("XDG_DATA_HOME").as_deref(),
    )
    .unwrap_or_else(|| {
        static LAST: OnceLock<PathBuf> = OnceLock::new();
        LAST.get_or_init(|| {
            let temp = env::temp_dir();
            own_folder(&std::path::absolute(&temp).unwrap_or(temp))
        })
        .clone()
    });
    Home { root }
}

/// A `cutlass` folder in `temp` that is this user's and closed to others:
/// the first of a few names that is, made when it is not there.
fn own_folder(temp: &Path) -> PathBuf {
    let probe = temp.join(format!("cutlass-{}", std::process::id()));
    (1..100)
        .map(|number| match number {
            1 => temp.join("cutlass"),
            _ => temp.join(format!("cutlass-{number}")),
        })
        .find(|folder| is_own(folder, &probe))
        .unwrap_or(probe)
}

/// Whether `folder` could be made for this user only, or was made so before.
/// `probe` is a folder made and removed to learn who this user is.
#[cfg(unix)]
fn is_own(folder: &Path, probe: &Path) -> bool {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};
    let make = |path: &Path| fs::DirBuilder::new().mode(0o700).create(path);
    if make(folder).is_ok() {
        return true;
    }
    let Ok(there) = folder.symlink_metadata() else {
        return false;
    };
    let _ = make(probe);
    let user = probe.symlink_metadata().map(|made| made.uid());
    let _ = fs::remove_dir(probe);
    there.is_dir() && there.mode() & 0o022 == 0 && user.is_ok_and(|user| user == there.uid())
}

/// The temporary directory is each user's own on Windows.
#[cfg(not(unix))]
fn is_own(_: &Path, _: &Path) -> bool {
    true
}

fn root_from(
    host: Host,
    home: Option<&Path>,
    app_data: Option<&Path>,
    xdg_data: Option<&Path>,
) -> Option<PathBuf> {
    let root = match host {
        Host::Mac => home?
            .join("Library")
            .join("Application Support")
            .join("Cutlass"),
        Host::Windows => match app_data {
            Some(app_data) => app_data.join("Cutlass"),
            None => home?.join("AppData").join("Roaming").join("Cutlass"),
        },
        Host::Other => match xdg_data.filter(|xdg| xdg.is_absolute()) {
            Some(xdg) => xdg.join("cutlass"),
            None => home?.join(".local").join("share").join("cutlass"),
        },
    };
    root.is_absolute().then_some(root)
}

fn variable(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|value: &OsString| !value.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    #[cfg(unix)]
    use super::own_folder;
    use super::{Home, Host, desktop_home, root_from};
    use crate::StorageError;

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("cutlass-home-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// `path`, which starts at the root, as a full path on this system: one
    /// names its drive on Windows, where `/data` is not full.
    fn full(path: &str) -> PathBuf {
        if cfg!(windows) {
            PathBuf::from(format!("C:{path}"))
        } else {
            PathBuf::from(path)
        }
    }

    #[test]
    fn every_folder_is_under_the_one_root() {
        let root = full("/data/cutlass");
        let home = Home::at(&root).unwrap();
        assert_eq!(home.root(), root);
        assert_eq!(home.projects(), root.join("Projects"));
        assert_eq!(home.cache(), root.join("Cache"));
        assert_eq!(home.renders(), root.join("Cache").join("Renders"));
        assert_eq!(home.updates(), root.join("Cache").join("Updates"));
        assert_eq!(home.downloads(), root.join("Downloads"));
        assert_eq!(home.proxies(), root.join("Proxies"));
        assert_eq!(home.models(), root.join("Models"));
        assert_eq!(home.logs(), root.join("Logs"));
        assert_eq!(home.settings_file(), root.join("settings.json"));
        assert_eq!(
            home.text_presets_file(),
            root.join("Presets").join("text.json")
        );
        assert_eq!(
            home.colour_presets_file(),
            root.join("Presets").join("colour.json")
        );
        assert_eq!(home.effect_presets(), root.join("Presets").join("Effects"));
        assert_eq!(home.fonts(), root.join("Fonts"));
        assert_eq!(home.stickers(), root.join("Stickers"));
        assert_eq!(home.content(), root.join("Content"));
        assert_eq!(home.templates(), root.join("Templates"));
    }

    #[test]
    fn naming_the_layout_does_not_create_it() {
        let temp = Temp::new();
        Home::at(&temp.0).unwrap();
        assert!(!temp.0.exists());
    }

    #[test]
    fn open_creates_every_folder_and_opens_again() {
        let temp = Temp::new();
        let home = Home::open(&temp.0).unwrap();
        for folder in home.folders() {
            assert!(folder.is_dir(), "{}", folder.display());
        }
        assert!(!home.settings_file().exists());
        fs::write(home.projects().join("kept"), b"x").unwrap();
        let again = Home::open(&temp.0).unwrap();
        assert_eq!(again, home);
        assert!(again.projects().join("kept").exists());
    }

    #[test]
    fn a_relative_root_is_refused() {
        let Err(error) = Home::at("Cutlass") else {
            panic!("a relative root opened");
        };
        assert!(matches!(error, StorageError::NotAbsolute { .. }));
        assert!(Home::open("").is_err());
    }

    #[test]
    fn a_relative_data_folder_counts_as_unset() {
        let home = std::env::temp_dir();
        assert_eq!(
            root_from(Host::Other, Some(&home), None, Some(Path::new("data"))),
            Some(home.join(".local").join("share").join("cutlass"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_last_folder_is_never_one_another_user_could_have_made() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let temp = Temp::new();
        fs::create_dir_all(&temp.0).unwrap();
        let elsewhere = temp.0.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        symlink(&elsewhere, temp.0.join("cutlass")).unwrap();
        let open = temp.0.join("cutlass-2");
        fs::create_dir(&open).unwrap();
        fs::set_permissions(&open, fs::Permissions::from_mode(0o777)).unwrap();
        let own = own_folder(&temp.0);
        assert_eq!(own, temp.0.join("cutlass-3"));
        let mode = fs::metadata(&own).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        // The next start finds the same one.
        assert_eq!(own_folder(&temp.0), own);
        assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 4);
    }

    #[test]
    fn a_root_or_a_folder_that_is_a_file_is_refused() {
        let temp = Temp::new();
        fs::create_dir_all(&temp.0).unwrap();
        let file = temp.0.join("root");
        fs::write(&file, b"x").unwrap();
        assert!(Home::open(&file).is_err());

        let root = temp.0.join("home");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("Cache"), b"x").unwrap();
        let Err(error) = Home::open(&root) else {
            panic!("a file named Cache opened");
        };
        assert!(matches!(error, StorageError::NotADirectory { .. }));
    }

    #[test]
    fn removing_the_root_and_opening_again_starts_empty() {
        let temp = Temp::new();
        let home = Home::open(&temp.0).unwrap();
        fs::write(home.cache().join("old"), b"x").unwrap();
        fs::remove_dir_all(&temp.0).unwrap();
        let home = Home::open(&temp.0).unwrap();
        assert!(home.cache().is_dir());
        assert!(!home.cache().join("old").exists());
    }

    #[test]
    fn each_desktop_has_its_private_root() {
        let home = full("/Users/someone");
        let home = home.as_path();
        assert_eq!(
            root_from(Host::Mac, Some(home), None, None).unwrap(),
            home.join("Library/Application Support/Cutlass")
        );
        assert_eq!(root_from(Host::Mac, None, None, None), None);
        let roaming = full("/roaming");
        let roaming = roaming.as_path();
        assert_eq!(
            root_from(Host::Windows, Some(home), Some(roaming), None).unwrap(),
            roaming.join("Cutlass")
        );
        assert_eq!(
            root_from(Host::Windows, Some(home), None, None).unwrap(),
            home.join("AppData/Roaming/Cutlass")
        );
        let xdg = full("/xdg/data");
        let xdg = xdg.as_path();
        assert_eq!(
            root_from(Host::Other, Some(home), None, Some(xdg)).unwrap(),
            xdg.join("cutlass")
        );
        assert_eq!(
            root_from(Host::Other, Some(home), None, None).unwrap(),
            home.join(".local/share/cutlass")
        );
    }

    #[test]
    fn a_relative_variable_does_not_become_a_root() {
        assert_eq!(
            root_from(Host::Other, None, None, Some(Path::new("data"))),
            None
        );
        assert_eq!(
            root_from(Host::Mac, Some(Path::new("someone")), None, None),
            None
        );
    }

    #[test]
    fn this_desktop_root_is_absolute_and_is_not_created() {
        let home = desktop_home();
        assert!(home.root().is_absolute(), "{}", home.root().display());
        assert!(home.root().ends_with("Cutlass") || home.root().ends_with("cutlass"));
    }
}
