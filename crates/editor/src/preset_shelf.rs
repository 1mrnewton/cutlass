//! A shelf of the user's own presets of one kind, and the file they are
//! kept in.
//!
//! Another Cutlass may keep or forget a preset in the same file at any
//! time. So the file is read again before each change made here, and the
//! change is that one preset: none another kept since is written over, and
//! none it forgot comes back.

use std::path::PathBuf;

/// A preset a [`PresetShelf`] keeps: how a file of them is read and
/// written. Two are one preset when every part is the same, the name too.
pub(crate) trait Preset: Clone + PartialEq {
    /// The presets in a saved file. A file that does not read, or a preset
    /// in it that does not, is left out.
    fn read(bytes: &[u8]) -> Vec<Self>;

    /// `presets` as a saved file.
    fn write(presets: &[Self]) -> Vec<u8>;
}

/// The presets of one kind, oldest first, and the file they are kept in.
#[derive(Clone, Debug)]
pub(crate) struct PresetShelf<T> {
    file: Option<PathBuf>,
    /// The presets as the file held them when it was last read or written
    /// here.
    kept: Vec<T>,
    /// The file was there and did not read, so `kept` is not what it
    /// holds.
    unread: bool,
}

/// A shelf with no file, which keeps its presets while it lasts.
impl<T> Default for PresetShelf<T> {
    fn default() -> Self {
        Self {
            file: None,
            kept: Vec::new(),
            unread: false,
        }
    }
}

impl<T: Preset> PresetShelf<T> {
    /// The presets in `file`, kept there from now on. A file that is not
    /// there yet holds none. One that is there and cannot be read shows
    /// none either. Whatever it shows, the file is read again before
    /// anything is written to it.
    pub(crate) fn open(file: PathBuf) -> Self {
        let read = crate::read_preset_file(&file);
        Self {
            unread: read.is_err(),
            kept: read
                .ok()
                .flatten()
                .map(|bytes| T::read(&bytes))
                .unwrap_or_default(),
            file: Some(file),
        }
    }

    /// Whether the file was there and could not be read, so the shelf
    /// shows no presets though the file may hold some.
    pub(crate) fn unread(&self) -> bool {
        self.unread
    }

    /// The presets, oldest first: what the file held when it was last read
    /// or written here.
    pub(crate) fn kept(&self) -> &[T] {
        &self.kept
    }

    /// Before a change: put on the shelf what the file holds now, as
    /// another Cutlass may have kept or forgotten presets since it was
    /// read. `Err` when it does not read, so that nothing is written over
    /// it.
    fn read_again(&mut self) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let bytes = crate::read_preset_file(file).map_err(|error| {
            format!(
                "the presets were not saved: the file they are kept in could not be read: {error}"
            )
        })?;
        self.kept = bytes.map(|bytes| T::read(&bytes)).unwrap_or_default();
        self.unread = false;
        Ok(())
    }

    /// Keep the preset `named` makes with the presets the file holds now,
    /// and return its name. `named` is handed that name, which is after
    /// how many the file holds, and says why when there is nothing to
    /// keep. `Err` too when the file was not read or not written.
    pub(crate) fn keep(
        &mut self,
        named: impl FnOnce(&str) -> Result<T, String>,
    ) -> Result<String, String> {
        self.read_again()?;
        let name = format!("Preset {}", self.kept.len() + 1);
        let mut presets = self.kept.clone();
        presets.push(named(&name)?);
        self.write(&presets)?;
        Ok(name)
    }

    /// Forget preset `index` of the presets shown. It is taken from what
    /// the file holds now, so the presets another Cutlass kept since stay.
    /// One another has forgotten already is gone, which is all that was
    /// asked.
    pub(crate) fn forget(&mut self, index: usize) -> Result<(), String> {
        let shown = self.kept.get(index).cloned();
        self.read_again()?;
        let Some(shown) = shown else {
            return Err("no such preset".to_owned());
        };
        // It is in its old place, or moved by what another forgot. A
        // preset of its name with other parts is another preset.
        let at = if self.kept.get(index) == Some(&shown) {
            Some(index)
        } else {
            self.kept.iter().position(|preset| *preset == shown)
        };
        let Some(at) = at else {
            return Ok(());
        };
        let mut presets = self.kept.clone();
        presets.remove(at);
        self.write(&presets)
    }

    /// Put `presets` in the file, and then on the shelf as the file holds
    /// them. A change that was not written is not on the shelf either.
    fn write(&mut self, presets: &[T]) -> Result<(), String> {
        let bytes = T::write(presets);
        if let Some(file) = &self.file {
            crate::write_preset_file(file, &bytes)
                .map_err(|error| format!("the presets were not saved: {error}"))?;
        }
        self.kept = T::read(&bytes);
        Ok(())
    }
}
