//! A template as one file to share: `.cutlassb`.
//!
//! The file is an uncompressed tar archive (ustar). Its first member is
//! `bundle.json`, which says what the bundle holds and which format it
//! is; every other member sits under `template/` and is a file of the
//! template's folder. Media is already compressed, so the archive is not.
//!
//! Unpacking trusts nothing in the file: only regular files and folders
//! are taken, each name must be a plain relative path under `template/`
//! with no `..`, and the whole folder is unpacked aside and checked to be
//! a template before it is moved into place, so a bad bundle leaves
//! nothing behind.

use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};

use crate::StoreError;
use crate::projects::claim_folder;
use crate::templates::{TEMPLATE_FILE, listed_template, new_folder};

/// A shared template's file extension.
pub const BUNDLE_EXTENSION: &str = "cutlassb";

/// Bumped only when the bundle's layout changes.
pub const BUNDLE_FORMAT_VERSION: u32 = 1;

const MANIFEST: &str = "bundle.json";
const FOLDER: &str = "template/";
const BLOCK: usize = 512;

/// What `bundle.json` says.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleInfo {
    pub format_version: u32,
    /// What the bundle holds; `template` is the one kind.
    pub kind: String,
    pub name: String,
}

/// Write the template at `template` as one bundle file at `file`. The
/// file is written aside and moved into place, so a failure leaves no
/// half file. The bundle holds what the template plays and no more: media
/// no clip uses, with its material and its library row, and the files in
/// `Resources` no draft names stay out of it. The template's own folder
/// is not changed.
pub fn export_template(template: &Path, file: &Path) -> Result<(), StoreError> {
    export_template_at(template, file, SystemTime::now())
}

/// [`export_template`] at the time `now`, by which a sharing copy left
/// behind is told from one in use.
fn export_template_at(template: &Path, file: &Path, now: SystemTime) -> Result<(), StoreError> {
    let listed = listed_template(template).ok_or_else(|| StoreError::Io {
        path: template.to_path_buf(),
        message: "the folder is not a template".to_owned(),
    })?;
    // A link is refused before anything is written.
    collect(template, template, &mut Vec::new())?;
    // What goes out is a copy with only what the template plays: a
    // template saved before that was kept to, or one made by hand, may
    // hold media its clips do not use, and the pictures made from footage.
    let root = template.parent().ok_or_else(|| StoreError::Io {
        path: template.to_path_buf(),
        message: "the template has no folder above it".to_owned(),
    })?;
    sweep_left_behind(root, now);
    let (_, shared) = claim_folder(root, |index| {
        format!("{SHARING}{}-{index}", std::process::id())
    })?;
    let aside = file.with_extension(format!("{BUNDLE_EXTENSION}.part"));
    let written = (|| {
        crate::projects::copy_tree(template, &shared)?;
        crate::unplayed::shared_only(&shared)?;
        let mut members: Vec<(String, PathBuf)> = Vec::new();
        collect(&shared, &shared, &mut members)?;
        members.sort();
        let mut out = cutlass_files::create_fresh(&aside).map_err(|error| io(&aside, &error))?;
        let info = BundleInfo {
            format_version: BUNDLE_FORMAT_VERSION,
            kind: "template".to_owned(),
            name: listed.name,
        };
        let manifest = serde_json::to_vec_pretty(&info).map_err(|error| StoreError::Json {
            path: file.to_path_buf(),
            message: error.to_string(),
        })?;
        write_member(
            &mut out,
            MANIFEST,
            &mut manifest.as_slice(),
            manifest.len() as u64,
        )
        .map_err(|error| io(&aside, &error))?;
        for (name, path) in &members {
            let size = fs::metadata(path).map_err(|error| io(path, &error))?.len();
            let mut source = fs::File::open(path).map_err(|error| io(path, &error))?;
            write_member(&mut out, &format!("{FOLDER}{name}"), &mut source, size)
                .map_err(|error| io(path, &error))?;
        }
        out.write_all(&[0; BLOCK * 2])
            .map_err(|error| io(&aside, &error))?;
        out.sync_all().map_err(|error| io(&aside, &error))?;
        fs::rename(&aside, file).map_err(|error| io(file, &error))
    })();
    let _ = fs::remove_dir_all(&shared);
    if written.is_err() {
        let _ = fs::remove_file(&aside);
    }
    written
}

/// How the copy a template is shared from is named, beside the templates.
const SHARING: &str = ".sharing-";

/// How old a sharing copy is before it is taken for one left behind.
const LEFT_BEHIND: Duration = Duration::from_secs(24 * 60 * 60);

/// Remove the sharing copies under `root` that an export stopped part way
/// left behind: the app was closed or the computer went off before the
/// copy was removed. One changed within the last day at `now` may belong
/// to an export still running, here or in another window, and stays.
fn sweep_left_behind(root: &Path, now: SystemTime) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let ours = entry.file_name().to_string_lossy().starts_with(SHARING)
            && entry.file_type().is_ok_and(|kind| kind.is_dir());
        let old = entry
            .metadata()
            .and_then(|metadata| metadata.modified())
            .ok()
            .and_then(|changed| now.duration_since(changed).ok())
            .is_some_and(|age| age > LEFT_BEHIND);
        if ours && old {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

/// Unpack the bundle at `file` into `root` as a new template folder, and
/// return the folder. A bundle that is not a template, names a path
/// outside its folder, holds a link, or is cut short is refused, and
/// nothing is left under `root`.
pub fn install_bundle(file: &Path, root: &Path) -> Result<PathBuf, StoreError> {
    let refused = |message: &str| StoreError::Io {
        path: file.to_path_buf(),
        message: message.to_owned(),
    };
    fs::create_dir_all(root).map_err(|error| io(root, &error))?;
    let (_, aside) = claim_folder(root, |index| {
        format!(".installing-{}-{index}", std::process::id())
    })?;
    let unpacked = (|| {
        let mut input = fs::File::open(file).map_err(|error| io(file, &error))?;
        let mut info: Option<BundleInfo> = None;
        let mut first = true;
        loop {
            let mut header = [0_u8; BLOCK];
            read_full(&mut input, &mut header).map_err(|_| refused("the bundle is cut short"))?;
            if header.iter().all(|byte| *byte == 0) {
                break;
            }
            let member = parse_header(&header).ok_or_else(|| refused("the bundle is damaged"))?;
            let padded = member.size.div_ceil(BLOCK as u64) * BLOCK as u64;
            if first {
                if member.name != MANIFEST || member.size > 64 * 1024 {
                    return Err(refused("the bundle does not start with bundle.json"));
                }
                let mut bytes = vec![0_u8; usize::try_from(padded).unwrap_or(0)];
                read_full(&mut input, &mut bytes)
                    .map_err(|_| refused("the bundle is cut short"))?;
                bytes.truncate(usize::try_from(member.size).unwrap_or(0));
                let read: BundleInfo = serde_json::from_slice(&bytes)
                    .map_err(|_| refused("the bundle's bundle.json does not read"))?;
                if read.kind != "template" {
                    return Err(refused("the bundle does not hold a template"));
                }
                if read.format_version > BUNDLE_FORMAT_VERSION {
                    return Err(refused("the bundle is newer than this build"));
                }
                info = Some(read);
                first = false;
                continue;
            }
            let relative = member
                .name
                .strip_prefix(FOLDER)
                .and_then(safe_relative)
                .ok_or_else(|| refused("the bundle names a file outside its template"))?;
            if cfg!(windows) && !portable_path(&relative) {
                return Err(refused(
                    "the template holds a file whose name Windows does not allow",
                ));
            }
            let target = aside.join(&relative);
            match member.kind {
                Kind::Folder => {
                    fs::create_dir_all(&target).map_err(|error| io(&target, &error))?;
                    skip(&mut input, padded).map_err(|_| refused("the bundle is cut short"))?;
                }
                Kind::File => {
                    if let Some(parent) = target.parent() {
                        fs::create_dir_all(parent).map_err(|error| io(parent, &error))?;
                    }
                    let mut out = fs::File::create(&target).map_err(|error| io(&target, &error))?;
                    let copied = std::io::copy(&mut (&mut input).take(member.size), &mut out)
                        .map_err(|error| io(&target, &error))?;
                    if copied != member.size {
                        return Err(refused("the bundle is cut short"));
                    }
                    skip(&mut input, padded - member.size)
                        .map_err(|_| refused("the bundle is cut short"))?;
                }
            }
        }
        let info = info.ok_or_else(|| refused("the bundle is empty"))?;
        let listed = listed_template(&aside)
            .ok_or_else(|| refused("the bundle's folder is not a template"))?;
        // The draft inside is as untrusted as the member names: a file it
        // plays is one of the bundle's own, never one of this computer's.
        crate::templates::names_only_own_files(&aside)
            .map_err(|_| refused("the bundle's template names a file outside its folder"))?;
        let name = if listed.name.trim().is_empty() {
            info.name
        } else {
            listed.name
        };
        let target = new_folder(root, &name)?;
        if let Err(error) = move_into(&aside, &target) {
            let _ = fs::remove_dir_all(&target);
            return Err(error);
        }
        Ok(target)
    })();
    if unpacked.is_err() {
        let _ = fs::remove_dir_all(&aside);
    }
    unpacked
}

/// Move everything in `from` into the claimed, empty folder `to`, and
/// remove `from`. A folder cannot be renamed onto one that exists on every
/// system. The template file goes last, so the gallery never lists a
/// template that is still arriving.
fn move_into(from: &Path, to: &Path) -> Result<(), StoreError> {
    let mut names = Vec::new();
    for entry in fs::read_dir(from).map_err(|error| io(from, &error))? {
        names.push(entry.map_err(|error| io(from, &error))?.file_name());
    }
    names.sort_by_key(|name| name == TEMPLATE_FILE);
    for name in names {
        let target = to.join(&name);
        fs::rename(from.join(&name), &target).map_err(|error| io(&target, &error))?;
    }
    fs::remove_dir(from).map_err(|error| io(from, &error))
}

/// Whether `path` names a shared template file by its extension.
#[must_use]
pub fn is_bundle(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case(BUNDLE_EXTENSION))
}

/// Every regular file under `folder`, as its path relative to `base` with
/// `/` between parts, but an undo history. A link is refused, so a bundle
/// never carries a file from elsewhere.
fn collect(base: &Path, folder: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), StoreError> {
    let entries = fs::read_dir(folder).map_err(|error| io(folder, &error))?;
    for entry in entries {
        let entry = entry.map_err(|error| io(folder, &error))?;
        let path = entry.path();
        let kind = entry.file_type().map_err(|error| io(&path, &error))?;
        if kind.is_symlink() {
            return Err(StoreError::Io {
                path,
                message: "a template holds a link; it cannot be shared".to_owned(),
            });
        }
        if kind.is_dir() {
            collect(base, &path, out)?;
        } else if kind.is_file() && entry.file_name() != crate::history::HISTORY_FILE {
            let relative = path.strip_prefix(base).unwrap_or(&path);
            let name = relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((name, path));
        }
    }
    Ok(())
}

/// `name` as a relative path of plain parts, or `None`.
fn safe_relative(name: &str) -> Option<PathBuf> {
    let name = name.trim_end_matches('/');
    if name.is_empty() || name.contains('\\') || name.contains('\0') {
        return None;
    }
    let path = Path::new(name);
    path.components()
        .all(|part| matches!(part, Component::Normal(_)))
        .then(|| path.to_path_buf())
}

/// Whether every part of `path` is a name Windows takes as that file: a
/// template from a Mac may hold others, and one made to do harm may hide a
/// file in another's stream or write to a device.
fn portable_path(path: &Path) -> bool {
    path.components().all(|part| {
        part.as_os_str()
            .to_str()
            .is_some_and(crate::names::portable)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    File,
    Folder,
}

struct Member {
    name: String,
    size: u64,
    kind: Kind,
}

/// One ustar header's name, size and kind. A link, device or any other
/// kind is refused, as is a header whose checksum does not add up.
fn parse_header(header: &[u8; BLOCK]) -> Option<Member> {
    let stored = octal(&header[148..156])?;
    let sum: u64 = header
        .iter()
        .enumerate()
        .map(|(at, byte)| {
            if (148..156).contains(&at) {
                u64::from(b' ')
            } else {
                u64::from(*byte)
            }
        })
        .sum();
    if sum != stored {
        return None;
    }
    let text = |bytes: &[u8]| {
        let end = bytes
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(bytes.len());
        std::str::from_utf8(&bytes[..end]).ok().map(str::to_owned)
    };
    let mut name = text(&header[0..100])?;
    if &header[257..262] == b"ustar" {
        let prefix = text(&header[345..500])?;
        if !prefix.is_empty() {
            name = format!("{prefix}/{name}");
        }
    }
    let kind = match header[156] {
        b'0' | 0 => Kind::File,
        b'5' => Kind::Folder,
        _ => return None,
    };
    Some(Member {
        name,
        size: octal(&header[124..136])?,
        kind,
    })
}

fn octal(field: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(field).ok()?;
    let digits = text.trim_matches(|c: char| c == '\0' || c == ' ');
    if digits.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(digits, 8).ok()
}

/// Write one regular file member: its header, `size` bytes from `data`,
/// and the padding to a whole block.
fn write_member(
    out: &mut impl Write,
    name: &str,
    data: &mut impl Read,
    size: u64,
) -> std::io::Result<()> {
    let mut header = [0_u8; BLOCK];
    let (prefix, rest) = split_name(name).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("the file name {name} is too long to share"),
        )
    })?;
    header[..rest.len()].copy_from_slice(rest.as_bytes());
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    let size_field = format!("{size:011o}\0");
    if size_field.len() != 12 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "a file is too large to share",
        ));
    }
    header[124..136].copy_from_slice(size_field.as_bytes());
    header[136..148].copy_from_slice(b"00000000000\0");
    header[156] = b'0';
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    header[345..345 + prefix.len()].copy_from_slice(prefix.as_bytes());
    header[148..156].copy_from_slice(b"        ");
    let sum: u64 = header.iter().map(|byte| u64::from(*byte)).sum();
    header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());
    out.write_all(&header)?;
    let copied = std::io::copy(&mut data.take(size), out)?;
    if copied != size {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "a file changed while it was shared",
        ));
    }
    let pad = (BLOCK as u64 - size % BLOCK as u64) % BLOCK as u64;
    out.write_all(&vec![0_u8; usize::try_from(pad).unwrap_or(0)])
}

/// `name` split into a ustar prefix (up to 155 bytes) and name (up to
/// 100), at a `/`.
fn split_name(name: &str) -> Option<(&str, &str)> {
    if name.len() <= 100 {
        return Some(("", name));
    }
    name.match_indices('/')
        .map(|(at, _)| (&name[..at], &name[at + 1..]))
        .find(|(prefix, rest)| prefix.len() <= 155 && rest.len() <= 100 && !rest.is_empty())
}

fn read_full(input: &mut impl Read, buffer: &mut [u8]) -> std::io::Result<()> {
    input.read_exact(buffer)
}

fn skip(input: &mut impl Read, count: u64) -> std::io::Result<()> {
    let skipped = std::io::copy(&mut input.take(count), &mut std::io::sink())?;
    if skipped == count {
        Ok(())
    } else {
        Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof))
    }
}

fn io(path: &Path, error: &std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    use cutlass_model::{
        Draft, MaterialVideo, MetaType, Segment, SlotTakes, TemplateMark, TimeRange,
    };

    use super::{BLOCK, collect, export_template, install_bundle, is_bundle, write_member};
    use crate::templates::{list_templates, save_as_template};
    use crate::{Folder, StoreError};

    struct Temp {
        path: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "cutlass-bundle-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn template(temp: &Temp) -> PathBuf {
        let project = temp.path.join("Trip");
        fs::create_dir_all(project.join("Resources")).unwrap();
        fs::write(project.join("Resources/beach.mp4"), vec![7_u8; 1300]).unwrap();
        let mut draft = Draft::empty("trip");
        let mut video = MaterialVideo::new("v");
        video.kind = MetaType::Video.as_str().to_owned();
        video.path = "Resources/beach.mp4".to_owned();
        draft.materials.videos.push(video);
        let mut segment = Segment::new("a", "v", TimeRange::new(0, 2_000_000));
        segment.template_mark = Some(TemplateMark::slot(SlotTakes::Either));
        draft.tracks[0].segments.push(segment);
        Folder::new(draft).save(&project).unwrap();
        save_as_template(
            &project,
            &temp.path.join("Templates"),
            "Beach day",
            "Travel",
        )
        .unwrap()
    }

    #[test]
    fn a_template_goes_out_as_one_file_and_comes_back_whole() {
        let temp = Temp::new();
        let made = template(&temp);
        let file = temp.path.join("Beach day.cutlassb");
        assert!(is_bundle(&file) && !is_bundle(&temp.path.join("a.zip")));
        export_template(&made, &file).unwrap();
        let other = temp.path.join("Elsewhere");
        let installed = install_bundle(&file, &other).unwrap();
        assert_eq!(installed, other.join("Beach day"));
        assert_eq!(
            fs::read(installed.join("Resources/beach.mp4")).unwrap(),
            vec![7_u8; 1300]
        );
        let listed = list_templates(&other);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Beach day");
        assert_eq!(listed[0].category, "Travel");
        // Installed again, it takes a free name beside the first.
        let again = install_bundle(&file, &other).unwrap();
        assert_eq!(again, other.join("Beach day 2"));
        // Nothing is left aside.
        let names: Vec<String> = fs::read_dir(&other)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(names.iter().all(|name| !name.starts_with('.')), "{names:?}");
    }

    #[test]
    fn a_sharing_copy_left_behind_is_removed_once_it_is_a_day_old() {
        let temp = Temp::new();
        let made = template(&temp);
        let root = made.parent().unwrap();
        // As an export stopped part way leaves it, and a folder of the
        // user's that only looks alike.
        let left = root.join(".sharing-4242-0");
        fs::create_dir_all(left.join("Resources")).unwrap();
        fs::write(left.join("Resources/beach.mp4"), b"sample").unwrap();
        fs::write(root.join(".sharing-notes.txt"), b"mine").unwrap();
        let now = SystemTime::now();
        super::sweep_left_behind(root, now + Duration::from_secs(60 * 60));
        assert!(left.is_dir(), "an export may still be running");
        super::sweep_left_behind(root, now + Duration::from_secs(25 * 60 * 60));
        assert!(!left.exists());
        assert!(root.join(".sharing-notes.txt").is_file());
        assert!(made.is_dir());
        // An export clears what it finds and leaves none of its own.
        fs::create_dir_all(&left).unwrap();
        export_template(&made, &temp.path.join("Beach day.cutlassb")).unwrap();
        let hidden: Vec<String> = fs::read_dir(root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".sharing-") && name != ".sharing-notes.txt")
            .collect();
        assert_eq!(hidden, [".sharing-4242-0"], "a fresh copy is not swept");
        // A day on, the export itself removes it.
        let later = now + Duration::from_secs(25 * 60 * 60);
        super::export_template_at(&made, &temp.path.join("Later.cutlassb"), later).unwrap();
        assert!(!left.exists(), "an export sweeps what was left behind");
        assert!(made.is_dir());
    }

    /// A template that was saved whole and damaged since, by a sync or by
    /// hand: an attachment file and a second timeline that do not parse, so
    /// nothing can check what they say before they are shared.
    #[test]
    fn a_bundle_carries_nothing_of_a_damaged_file() {
        let temp = Temp::new();
        let made = template(&temp);
        let mut folder = Folder::read(&made).unwrap();
        folder.timelines.insert("B".to_owned(), Draft::empty("B"));
        folder.save(&made).unwrap();
        let damaged = [
            "common_attachment/notes.json",
            "Timelines/B/draft_info.json",
            "timeline_layout.json",
        ];
        fs::create_dir_all(made.join("common_attachment")).unwrap();
        for file in damaged {
            fs::write(made.join(file), "{\"from\": \"/Users/someone").unwrap();
        }
        let file = temp.path.join("out.cutlassb");
        export_template(&made, &file).unwrap();
        let bundle = fs::read(&file).unwrap();
        let needle = b"/Users/someone";
        assert!(
            !bundle.windows(needle.len()).any(|part| part == needle),
            "a damaged file went out in the bundle"
        );
        // The template's own folder is not changed.
        for file in damaged {
            assert!(
                fs::read(made.join(file)).unwrap().ends_with(needle),
                "{file}"
            );
        }
    }

    #[test]
    fn a_bundle_holds_only_what_the_template_plays() {
        use cutlass_model::{BinPath, VirtualStore};

        let temp = Temp::new();
        let made = template(&temp);
        // A template as one saved before unplayed media was left out, or
        // edited by hand: a file no clip uses, with its hidden library
        // row, and a copy made from footage.
        fs::write(made.join("Resources/private-deleted.mp4"), b"DELETED-BYTES").unwrap();
        fs::create_dir_all(made.join("Resources/video_removed")).unwrap();
        fs::write(
            made.join("Resources/video_removed/00ff-0-100.mp4"),
            b"MADE-FROM-FOOTAGE",
        )
        .unwrap();
        fs::write(made.join("Resources/left-behind.mov"), b"NO-MATERIAL").unwrap();
        let mut folder = Folder::read(&made).unwrap();
        let mut video = MaterialVideo::new("gone");
        video.path = "Resources/private-deleted.mp4".to_owned();
        folder.draft.materials.videos.push(video);
        let mut store = VirtualStore::default();
        store.paths.push(BinPath {
            id: "gone".to_owned(),
            path: "Resources/private-deleted.mp4".to_owned(),
            is_hidden: true,
            ..BinPath::default()
        });
        folder.virtual_store = Some(store);
        folder.save(&made).unwrap();
        let before: Vec<PathBuf> = {
            let mut names: Vec<PathBuf> = fs::read_dir(made.join("Resources"))
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect();
            names.sort();
            names
        };

        let file = temp.path.join("Beach day.cutlassb");
        export_template(&made, &file).unwrap();
        let bytes = fs::read(&file).unwrap();
        for needle in [
            "DELETED-BYTES",
            "MADE-FROM-FOOTAGE",
            "NO-MATERIAL",
            "private-deleted",
            "video_removed",
            "left-behind",
        ] {
            assert!(
                !bytes
                    .windows(needle.len())
                    .any(|part| part == needle.as_bytes()),
                "{needle} is in the bundle"
            );
        }
        // What it plays came through, and it installs as a template.
        let installed = install_bundle(&file, &temp.path.join("Elsewhere")).unwrap();
        assert_eq!(
            fs::read(installed.join("Resources/beach.mp4")).unwrap(),
            vec![7_u8; 1300]
        );
        assert_eq!(list_templates(&temp.path.join("Elsewhere")).len(), 1);
        // The template itself is as it was, and no copy is left beside it.
        let after: Vec<PathBuf> = {
            let mut names: Vec<PathBuf> = fs::read_dir(made.join("Resources"))
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect();
            names.sort();
            names
        };
        assert_eq!(after, before);
        assert_eq!(
            fs::read(made.join("Resources/private-deleted.mp4")).unwrap(),
            b"DELETED-BYTES"
        );
        let beside: Vec<String> = fs::read_dir(temp.path.join("Templates"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(beside, ["Beach day"]);
    }

    /// A bundle of `bundle.json` and then `members`, each a name and its
    /// bytes.
    fn bundle(path: &Path, manifest: &str, members: &[(&str, &[u8])]) {
        let mut out = Vec::new();
        write_member(
            &mut out,
            "bundle.json",
            &mut manifest.as_bytes(),
            manifest.len() as u64,
        )
        .unwrap();
        for (name, bytes) in members {
            write_member(&mut out, name, &mut &bytes[..], bytes.len() as u64).unwrap();
        }
        out.extend([0_u8; BLOCK * 2]);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn a_hostile_or_broken_bundle_is_refused_and_leaves_nothing() {
        let temp = Temp::new();
        let root = temp.path.join("Templates");
        let good = r#"{"format_version":1,"kind":"template","name":"X"}"#;
        // A case's name, its `bundle.json`, and its members.
        type Case<'a> = (&'a str, String, Vec<(&'a str, &'a [u8])>);
        let cases: Vec<Case<'_>> = vec![
            (
                "climbs",
                good.to_owned(),
                vec![("template/../../evil.txt", b"x")],
            ),
            ("absolute", good.to_owned(), vec![("/etc/evil.txt", b"x")]),
            (
                "outside",
                good.to_owned(),
                vec![("elsewhere/file.txt", b"x")],
            ),
            (
                "not a template",
                good.to_owned(),
                vec![("template/readme.txt", b"x")],
            ),
            (
                "another kind",
                r#"{"format_version":1,"kind":"preset","name":"X"}"#.to_owned(),
                vec![],
            ),
            (
                "newer",
                r#"{"format_version":99,"kind":"template","name":"X"}"#.to_owned(),
                vec![],
            ),
        ];
        for (what, manifest, members) in cases {
            let file = temp.path.join(format!("{what}.cutlassb"));
            bundle(&file, &manifest, &members);
            assert!(install_bundle(&file, &root).is_err(), "{what}");
        }
        assert!(!temp.path.join("evil.txt").exists());
        // Cut short, and not a tar file at all.
        let made = template(&temp);
        let whole = temp.path.join("whole.cutlassb");
        export_template(&made, &whole).unwrap();
        let bytes = fs::read(&whole).unwrap();
        let short = temp.path.join("short.cutlassb");
        fs::write(&short, &bytes[..bytes.len() / 2]).unwrap();
        let elsewhere = temp.path.join("Elsewhere");
        assert!(install_bundle(&short, &elsewhere).is_err());
        let junk = temp.path.join("junk.cutlassb");
        fs::write(&junk, vec![1_u8; 2000]).unwrap();
        assert!(install_bundle(&junk, &elsewhere).is_err());
        let left = fs::read_dir(&elsewhere).map_or(0, Iterator::count);
        assert_eq!(left, 0, "nothing is left behind");
        let left = fs::read_dir(&root)
            .unwrap()
            .filter(|entry| {
                entry
                    .as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with('.')
            })
            .count();
        assert_eq!(left, 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_left_beside_the_shared_file_is_not_written_through() {
        let temp = Temp::new();
        let made = template(&temp);
        let mine = temp.path.join("mine");
        fs::write(&mine, b"mine").unwrap();
        let file = temp.path.join("Shared.cutlassb");
        std::os::unix::fs::symlink(&mine, temp.path.join("Shared.cutlassb.part")).unwrap();
        export_template(&made, &file).unwrap();
        assert_eq!(fs::read(&mine).unwrap(), b"mine");
        assert!(file.is_file());
    }

    #[test]
    fn a_bundle_whose_draft_names_a_file_outside_it_is_refused() {
        let temp = Temp::new();
        let private = temp.path.join("private");
        fs::create_dir_all(&private).unwrap();
        fs::write(private.join("diary.mov"), b"PRIVATE").unwrap();
        let absolute = private.join("diary.mov").to_string_lossy().into_owned();
        let made = template(&temp);
        let good = r#"{"format_version":1,"kind":"template","name":"X"}"#;
        for (at, path) in [
            "../../private/diary.mov",
            absolute.as_str(),
            // Another system's absolute paths, refused on this one too.
            r"\\203.0.113.9\share\a.mp4",
            "//203.0.113.9/share/a.mp4",
            r"C:\private\diary.mov",
        ]
        .into_iter()
        .enumerate()
        {
            // The template as someone else could pack it by hand: one more
            // video material, on no clip, whose file is not the bundle's.
            let hostile = temp.path.join(format!("hostile-{at}"));
            fs::create_dir_all(&hostile).unwrap();
            crate::projects::copy_tree(&made, &hostile).unwrap();
            let mut folder = Folder::read(&hostile).unwrap();
            let mut video = MaterialVideo::new("hidden");
            video.kind = MetaType::Video.as_str().to_owned();
            video.path = path.to_owned();
            folder.draft.materials.videos.push(video);
            folder.save(&hostile).unwrap();
            let mut files = Vec::new();
            collect(&hostile, &hostile, &mut files).unwrap();
            let bytes: Vec<(String, Vec<u8>)> = files
                .iter()
                .map(|(name, file)| (format!("template/{name}"), fs::read(file).unwrap()))
                .collect();
            let members: Vec<(&str, &[u8])> = bytes
                .iter()
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
                .collect();
            let file = temp.path.join(format!("hostile-{at}.cutlassb"));
            bundle(&file, good, &members);
            let root = temp.path.join(format!("Installed-{at}"));
            let refused = install_bundle(&file, &root);
            assert!(
                matches!(&refused, Err(StoreError::Io { message, .. }) if message.contains("outside")),
                "{path}: {refused:?}"
            );
            assert_eq!(fs::read_dir(&root).unwrap().count(), 0, "{path}");
            // The same bundle without that material installs.
            let mut files = Vec::new();
            collect(&made, &made, &mut files).unwrap();
            let bytes: Vec<(String, Vec<u8>)> = files
                .iter()
                .map(|(name, file)| (format!("template/{name}"), fs::read(file).unwrap()))
                .collect();
            let members: Vec<(&str, &[u8])> = bytes
                .iter()
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
                .collect();
            bundle(&file, good, &members);
            assert!(install_bundle(&file, &root).is_ok(), "{path}");
        }
    }

    #[test]
    fn a_folder_that_is_not_a_template_is_not_exported() {
        let temp = Temp::new();
        let file = temp.path.join("x.cutlassb");
        assert!(export_template(&temp.path, &file).is_err());
        assert!(!file.exists());
    }

    #[test]
    fn a_path_windows_reads_another_way_is_told_apart() {
        for path in ["Resources/clip.mp4", "draft.json", "Resources/a b/.temp"] {
            assert!(super::portable_path(Path::new(path)), "{path}");
        }
        for path in ["Resources/a:b.mp4", "NUL", "Resources/con.mp4", "a./clip"] {
            assert!(!super::portable_path(Path::new(path)), "{path}");
        }
    }

    #[test]
    fn a_long_name_uses_the_prefix() {
        let long = format!("template/{}/{}", "a".repeat(120), "b".repeat(90));
        let (prefix, rest) = super::split_name(&long).unwrap();
        assert_eq!(format!("{prefix}/{rest}"), long);
        assert!(super::split_name(&"c".repeat(300)).is_none());
    }
}
