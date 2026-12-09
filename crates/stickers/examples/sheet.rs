//! Write every sticker's file into the folder named first on the command
//! line, the sets in the folder named second (a Cutlass folder's
//! `Content/Sticker sets`, or the website's `content/stickers`) included.

fn main() {
    let mut args = std::env::args_os().skip(1).map(std::path::PathBuf::from);
    let Some(folder) = args.next() else {
        return;
    };
    if let Some(sets) = args.next() {
        // A set that does not read is left out of the sheet.
        let _ = cutlass_stickers::load_sets(&sets);
    }
    for sticker in cutlass_stickers::stickers() {
        if let Ok(bytes) = sticker.bytes() {
            let _ = std::fs::write(folder.join(sticker.file_name()), bytes);
        }
    }
}
