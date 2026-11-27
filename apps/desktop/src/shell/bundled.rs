//! The models the app's package carries, beside its program, as
//! `scripts/bundled_models.py` lays them out: one folder a model, as the
//! `Models` folder holds them. The Mac app keeps them in
//! `Contents/Resources/models`, the AppImage in `usr/share/cutlass/models`,
//! and the Windows install in `models` next to `cutlass.exe`.

use std::path::{Path, PathBuf};

/// The bundled models folder for the program at `program`.
fn models_beside(program: &Path) -> Option<PathBuf> {
    let dir = program.parent()?;
    Some(if cfg!(target_os = "macos") {
        dir.parent()?.join("Resources").join("models")
    } else if cfg!(windows) {
        dir.join("models")
    } else {
        dir.parent()?.join("share").join("cutlass").join("models")
    })
}

/// The package's folder for the model `folder`, when the running program
/// came in a package that carries it.
pub(super) fn bundled_folder(folder: &str) -> Option<PathBuf> {
    let program = std::env::current_exe().ok()?;
    let dir = models_beside(&program)?.join(folder);
    dir.is_dir().then_some(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_models_sit_where_each_package_puts_them() {
        if cfg!(target_os = "macos") {
            assert_eq!(
                models_beside(Path::new(
                    "/Applications/Cutlass.app/Contents/MacOS/cutlass"
                )),
                Some(PathBuf::from(
                    "/Applications/Cutlass.app/Contents/Resources/models"
                ))
            );
        } else if cfg!(windows) {
            assert_eq!(
                models_beside(Path::new(r"C:\Cutlass\cutlass.exe")),
                Some(PathBuf::from(r"C:\Cutlass\models"))
            );
        } else {
            assert_eq!(
                models_beside(Path::new("/tmp/.mount_Cut/usr/bin/cutlass")),
                Some(PathBuf::from("/tmp/.mount_Cut/usr/share/cutlass/models"))
            );
        }
    }
}
