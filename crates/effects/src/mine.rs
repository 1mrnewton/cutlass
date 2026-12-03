//! The user's own effects: recipes saved with "Save as preset", one file
//! each in the presets folder under the Cutlass root, and the ones a project
//! carries with it.
//!
//! A saved effect is a recipe like any the app ships, and runs through the
//! same blocks; nothing in it is code. Its id starts with `my-`, so it never
//! takes the place of one the app ships. The files are read as untrusted:
//! regular files only, links not followed, none larger than a recipe may
//! be, and each must hold the id it is named after.
//!
//! Every recipe seen while the app runs is held until it quits, so an effect
//! removed from the shelf still renders in the projects that use it. Each
//! effect material of a saved preset carries its recipe
//! ([`cutlass_model::MaterialVideoEffect::cutlass_recipe`]), and
//! [`register_draft`] holds those when a project opens, so the project
//! renders on a machine that never saved that preset.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{PoisonError, RwLock};

use cutlass_model::{Draft, MaterialVideoEffect};

use crate::recipe::{MAX_RECIPE_BYTES, RECIPE_PREFIX, Recipe, RecipeError, bundled_recipe};

/// What the id of every user effect starts with.
pub const MINE_PREFIX: &str = "my-";

const EXTENSION: &str = "json";

/// At most this many files of the folder are read.
pub const MAX_MINE_FILES: usize = 256;

/// Why a saved effect was not read or written.
#[derive(Clone, Debug, PartialEq)]
pub enum MineError {
    Recipe(RecipeError),
    /// Not a regular file: a folder or a link.
    NotAFile,
    /// The file's name is not the id it holds.
    FileName,
    /// The id does not start with [`MINE_PREFIX`].
    NotMine,
    /// The folder holds more files than are read.
    TooMany,
    Io(String),
}

impl std::fmt::Display for MineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Recipe(error) => write!(f, "{error}"),
            Self::NotAFile => f.write_str("not a regular file"),
            Self::FileName => f.write_str("the file is not named after the id it holds"),
            Self::NotMine => write!(f, "a saved effect's id starts with {MINE_PREFIX}"),
            Self::TooMany => write!(f, "only the first {MAX_MINE_FILES} files are read"),
            Self::Io(error) => f.write_str(error),
        }
    }
}

impl std::error::Error for MineError {}

impl From<RecipeError> for MineError {
    fn from(error: RecipeError) -> Self {
        Self::Recipe(error)
    }
}

/// A file of the folder left out, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    pub file: String,
    pub error: MineError,
}

/// The user effects known while the app runs.
struct Registry {
    /// Every one seen, from the folder or a project, never dropped.
    held: Vec<&'static Recipe>,
    /// The ones the folder holds now, by name: the shelf's.
    shelf: Vec<&'static Recipe>,
}

static REGISTRY: RwLock<Registry> = RwLock::new(Registry {
    held: Vec::new(),
    shelf: Vec::new(),
});
/// How many are held, so a draft with none never takes the lock.
static HELD: AtomicUsize = AtomicUsize::new(0);
static GENERATION: AtomicU64 = AtomicU64::new(0);

fn read_registry<T>(read: impl FnOnce(&Registry) -> T) -> T {
    read(&REGISTRY.read().unwrap_or_else(PoisonError::into_inner))
}

/// Hold `recipe`, or the one already held under its id.
fn hold(registry: &mut Registry, recipe: Recipe) -> &'static Recipe {
    if let Some(held) = registry.held.iter().find(|held| held.id == recipe.id) {
        return held;
    }
    let held: &'static Recipe = Box::leak(Box::new(recipe));
    registry.held.push(held);
    HELD.store(registry.held.len(), Ordering::Release);
    held
}

/// A number that changes each time the shelf's own effects do, so a shell
/// that keeps their cards draws them again.
#[must_use]
pub fn mine_generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// The recipe stored under `effect_id`, such as `recipe/shake`: one the app
/// ships, or a user effect held now.
#[must_use]
pub fn recipe(effect_id: &str) -> Option<&'static Recipe> {
    if let Some(recipe) = bundled_recipe(effect_id) {
        return Some(recipe);
    }
    if HELD.load(Ordering::Acquire) == 0 {
        return None;
    }
    let id = effect_id.strip_prefix(RECIPE_PREFIX)?;
    read_registry(|registry| registry.held.iter().copied().find(|held| held.id == id))
}

/// Whether `effect_id` names a user effect rather than one the app ships.
#[must_use]
pub fn is_mine(effect_id: &str) -> bool {
    effect_id
        .strip_prefix(RECIPE_PREFIX)
        .is_some_and(|id| id.starts_with(MINE_PREFIX))
}

/// The user effects on the shelf, in name order.
#[must_use]
pub fn mine() -> Vec<&'static Recipe> {
    if HELD.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    read_registry(|registry| registry.shelf.clone())
}

/// Hold `recipe` while the app runs, as a project's effect does, without
/// putting it on the shelf. One that is not a user effect is refused.
pub fn hold_mine(recipe: Recipe) -> Result<&'static Recipe, MineError> {
    if !recipe.id.starts_with(MINE_PREFIX) {
        return Err(MineError::NotMine);
    }
    let mut registry = REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
    Ok(hold(&mut registry, recipe))
}

/// The recipe a project's effect material carries, when it carries a
/// user effect's.
fn carried(effect: &MaterialVideoEffect) -> Option<Recipe> {
    let value = effect.cutlass_recipe.as_ref()?;
    let bytes = serde_json::to_vec(value).ok()?;
    let recipe = Recipe::read(&bytes).ok()?;
    (recipe.id.starts_with(MINE_PREFIX)
        && Some(recipe.effect_id()) == Some(effect.effect_id.clone()))
    .then_some(recipe)
}

/// The recipe `effect` runs: one the app ships or a user effect held now,
/// else the one it carries, held from now on.
#[must_use]
pub fn material_recipe(effect: &MaterialVideoEffect) -> Option<&'static Recipe> {
    recipe(&effect.effect_id).or_else(|| hold_mine(carried(effect)?).ok())
}

/// Hold every user effect `draft` and its compound clips carry, so each
/// renders by its id alone.
pub fn register_draft(draft: &Draft) {
    for effect in &draft.materials.video_effects {
        if effect.cutlass_recipe.is_some() && recipe(&effect.effect_id).is_none() {
            let _ = material_recipe(effect);
        }
    }
    for nested in &draft.materials.drafts {
        if let Some(child) = nested.draft.as_deref() {
            register_draft(child);
        }
    }
}

/// Carry `effect`'s recipe in it when it is a user effect, so its project
/// renders elsewhere.
pub fn carry_recipe(effect: &mut MaterialVideoEffect) {
    if !is_mine(&effect.effect_id) {
        return;
    }
    if let Some(recipe) = recipe(&effect.effect_id)
        && let Ok(json) = recipe.to_json()
    {
        effect.cutlass_recipe = serde_json::from_str(&json).ok();
    }
}

/// The bytes of a regular file no larger than a recipe may be. A link is
/// not followed, and a larger file is not read.
fn read_file(path: &Path) -> Result<Vec<u8>, MineError> {
    let io = |error: std::io::Error| MineError::Io(error.to_string());
    let meta = fs::symlink_metadata(path).map_err(io)?;
    if !meta.file_type().is_file() {
        return Err(MineError::NotAFile);
    }
    let limit = MAX_RECIPE_BYTES as u64;
    if meta.len() > limit {
        return Err(RecipeError::TooLarge.into());
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(io)?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > limit {
        return Err(RecipeError::TooLarge.into());
    }
    Ok(bytes)
}

/// What `folder` holds: the user effects, by name, and the files left out.
/// A folder that is not there holds none.
#[must_use]
pub fn read_mine(folder: &Path) -> (Vec<Recipe>, Vec<Refused>) {
    let Ok(entries) = fs::read_dir(folder) else {
        return (Vec::new(), Vec::new());
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| {
            !name.starts_with('.')
                && Path::new(name)
                    .extension()
                    .is_some_and(|extension| extension == EXTENSION)
        })
        .collect();
    names.sort();
    let mut recipes = Vec::new();
    let mut refused = Vec::new();
    for (place, name) in names.into_iter().enumerate() {
        let read = if place < MAX_MINE_FILES {
            read_file(&folder.join(&name)).and_then(|bytes| {
                let recipe = Recipe::read(&bytes)?;
                if !recipe.id.starts_with(MINE_PREFIX) {
                    return Err(MineError::NotMine);
                }
                if name.strip_suffix(".json") != Some(recipe.id.as_str()) {
                    return Err(MineError::FileName);
                }
                Ok(recipe)
            })
        } else {
            Err(MineError::TooMany)
        };
        match read {
            Ok(recipe) => recipes.push(recipe),
            Err(error) => refused.push(Refused { file: name, error }),
        }
    }
    recipes.sort_by_key(|recipe| recipe.name.to_lowercase());
    (recipes, refused)
}

/// Read `folder` and make what it holds the shelf's user effects. A file
/// that has gone takes its card with it; its recipe is still held for the
/// projects that use it. Returns the files left out.
pub fn load_mine(folder: &Path) -> Vec<Refused> {
    let (recipes, refused) = read_mine(folder);
    let mut registry = REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
    let shelf: Vec<&'static Recipe> = recipes
        .into_iter()
        .map(|recipe| hold(&mut registry, recipe))
        .collect();
    let same = shelf.len() == registry.shelf.len()
        && shelf
            .iter()
            .zip(&registry.shelf)
            .all(|(a, b)| std::ptr::eq(*a, *b));
    registry.shelf = shelf;
    if !same {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
    refused
}

/// Save `recipe` in `folder` as `<id>.json`, whole or not at all, and put
/// it on the shelf. A recipe that would not read back, or is not a user
/// effect, is refused and nothing is written.
pub fn save_mine(folder: &Path, recipe: &Recipe) -> Result<PathBuf, MineError> {
    if !recipe.id.starts_with(MINE_PREFIX) {
        return Err(MineError::NotMine);
    }
    let json = recipe.to_json()?;
    let io = |error: std::io::Error| MineError::Io(error.to_string());
    fs::create_dir_all(folder).map_err(io)?;
    let path = folder.join(format!("{}.{EXTENSION}", recipe.id));
    let partial = folder.join(format!(".{}.{EXTENSION}.partial", recipe.id));
    fs::write(&partial, json).map_err(io)?;
    fs::rename(&partial, &path).map_err(|error| {
        let _ = fs::remove_file(&partial);
        io(error)
    })?;
    load_mine(folder);
    Ok(path)
}

/// Take the user effect `effect_id` off the shelf by removing its file from
/// `folder`. The projects that use it still render it: they carry it.
pub fn remove_mine(folder: &Path, effect_id: &str) -> Result<(), MineError> {
    if !is_mine(effect_id) {
        return Err(MineError::NotMine);
    }
    let id = effect_id.strip_prefix(RECIPE_PREFIX).unwrap_or(effect_id);
    let path = folder.join(format!("{id}.{EXTENSION}"));
    let meta = fs::symlink_metadata(&path).map_err(|error| MineError::Io(error.to_string()))?;
    if !meta.file_type().is_file() {
        return Err(MineError::NotAFile);
    }
    fs::remove_file(&path).map_err(|error| MineError::Io(error.to_string()))?;
    load_mine(folder);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use cutlass_model::{Draft, MaterialVideoEffect};

    use super::{
        MineError, carry_recipe, is_mine, material_recipe, mine, read_mine, recipe, register_draft,
        remove_mine, save_mine,
    };
    use crate::merge::merge_stack;
    use crate::recipe::{Recipe, bundled_recipe};

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("cutlass-mine-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            Self(path)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn preset(name: &str) -> Recipe {
        let tunnel = bundled_recipe("recipe/tunnel").expect("tunnel");
        let turbulence = bundled_recipe("recipe/turbulence").expect("turbulence");
        merge_stack(
            name,
            &[
                (tunnel, tunnel.default_controls()),
                (turbulence, turbulence.default_controls()),
            ],
        )
        .expect("merges")
    }

    #[test]
    fn a_saved_effect_is_on_the_shelf_and_runs_by_its_id_until_removed() {
        let folder = Temp::new("save");
        let saved = preset("Spin Melt");
        let path = save_mine(&folder.0, &saved).expect("saves");
        assert!(path.ends_with(format!("{}.json", saved.id)));
        let effect_id = saved.effect_id();
        assert!(is_mine(&effect_id));
        assert_eq!(recipe(&effect_id).map(|r| &r.passes), Some(&saved.passes));
        assert!(mine().iter().any(|held| held.id == saved.id));

        remove_mine(&folder.0, &effect_id).expect("removes");
        assert!(!mine().iter().any(|held| held.id == saved.id));
        // Still held: a project using it renders.
        assert!(recipe(&effect_id).is_some());
        assert!(remove_mine(&folder.0, "recipe/shake").is_err());
    }

    #[test]
    fn a_folder_refuses_what_is_not_a_user_effect_named_after_its_id() {
        let folder = Temp::new("refuse");
        fs::create_dir_all(&folder.0).expect("folder");
        let saved = preset("Kept One");
        fs::write(
            folder.0.join(format!("{}.json", saved.id)),
            saved.to_json().expect("json"),
        )
        .expect("write");
        fs::write(
            folder.0.join("wrong-name.json"),
            saved.to_json().expect("json"),
        )
        .expect("write");
        let shake = bundled_recipe("recipe/shake").expect("shake");
        fs::write(folder.0.join("shake.json"), shake.to_json().expect("json")).expect("write");
        fs::write(folder.0.join("broken.json"), "{").expect("write");
        fs::write(folder.0.join("notes.txt"), "not a recipe").expect("write");
        let (recipes, refused) = read_mine(&folder.0);
        assert_eq!(recipes.len(), 1);
        assert_eq!(recipes[0].id, saved.id);
        let why: Vec<_> = refused
            .iter()
            .map(|r| (r.file.as_str(), &r.error))
            .collect();
        assert_eq!(why.len(), 3, "{why:?}");
        assert!(why.contains(&("shake.json", &MineError::NotMine)));
        assert!(why.contains(&("wrong-name.json", &MineError::FileName)));
        assert!(read_mine(&folder.0.join("missing")).0.is_empty());
    }

    #[test]
    fn a_project_carries_its_user_effects_to_where_they_were_never_saved() {
        let carried = preset("Travelling Look");
        let effect_id = carried.effect_id();
        // Held only by the project, as on another machine.
        let mut effect = MaterialVideoEffect {
            effect_id: effect_id.clone(),
            ..MaterialVideoEffect::default()
        };
        effect.cutlass_recipe = serde_json::from_str(&carried.to_json().expect("json")).ok();
        assert!(recipe(&effect_id).is_none(), "not held before the project");
        let mut draft = Draft::empty("carried");
        draft.materials.video_effects.push(effect.clone());
        register_draft(&draft);
        assert_eq!(recipe(&effect_id).map(|r| &r.passes), Some(&carried.passes));
        assert!(material_recipe(&effect).is_some());

        // A carried recipe under another id is not believed.
        let mut lying = effect;
        lying.effect_id = "recipe/my-other-000000".to_owned();
        assert!(material_recipe(&lying).is_none());

        // Carrying fills it in from the held recipe.
        let mut fresh = MaterialVideoEffect {
            effect_id: effect_id.clone(),
            ..MaterialVideoEffect::default()
        };
        carry_recipe(&mut fresh);
        assert!(fresh.cutlass_recipe.is_some());
        let mut shipped = MaterialVideoEffect {
            effect_id: "recipe/shake".to_owned(),
            ..MaterialVideoEffect::default()
        };
        carry_recipe(&mut shipped);
        assert!(shipped.cutlass_recipe.is_none());
    }
}
