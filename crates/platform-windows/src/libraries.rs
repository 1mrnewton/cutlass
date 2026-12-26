//! Where this process looks for a DLL asked for by its name alone.
//!
//! Windows ends its usual search with the current folder and the folders on
//! `PATH`:
//! <https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order>.
//! The GPU library asks for `dxcompiler.dll` by name, which Windows does not
//! have and Cutlass does not carry, so the search always got that far, and
//! the current folder is whatever project or download Cutlass was opened
//! from. A file of that name there would have run inside the editor.

#![allow(unsafe_code)]

/// `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`: the program's own folder, System32,
/// and folders the program adds itself.
const DEFAULT_DIRS: u32 = 0x1000;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetDefaultDllDirectories(flags: u32) -> i32;
}

/// Leave the current folder and `PATH` out of every later search for a DLL
/// asked for by name, for as long as the process runs. Call it first thing.
/// Whether Windows took it; when it does not, the usual search stays and
/// everything still loads.
///
/// <https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-setdefaultdlldirectories>
/// A driver that names its libraries by full path is found as before.
pub fn keep_libraries_to_the_system() -> bool {
    // SAFETY: SetDefaultDllDirectories takes one plain value and changes
    // only where later loads look. Every Windows this program starts on has
    // it (Windows 8 and later).
    unsafe { SetDefaultDllDirectories(DEFAULT_DIRS) != 0 }
}

#[cfg(test)]
mod tests {
    #[test]
    fn windows_takes_the_shorter_search() {
        assert!(super::keep_libraries_to_the_system());
    }
}
