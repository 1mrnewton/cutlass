//! A model file from the web into a `Models` folder: fetched as a partial
//! beside its final name and renamed once its checksum matches.
//!
//! Each file is asked of Cutlass's own mirror first
//! (`assets.cutlass.sh/models/<folder>/<sha256>/<file>`, the same bytes the
//! authors publish, with their licence beside them), then of the author's
//! own address. The checksum decides either way, so a mirror that is down,
//! missing a file or serving other bytes only costs the time it took.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{
    Checksum, DownloadError, Downloader, Fetcher, Http, Job, Priority, Progress as Fetched,
};

/// Where Cutlass's own copies of model files live.
pub const MIRROR: &str = "https://assets.cutlass.sh/models";

/// One model file and where it comes from.
#[derive(Clone, Copy, Debug)]
pub struct ModelFile {
    /// The folder inside `Models`.
    pub folder: &'static str,
    pub file: &'static str,
    /// The author's own address for the file, asked after the mirror.
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

impl ModelFile {
    /// The file's address under a mirror at `base`: by folder, checksum and
    /// name, so a changed file is always a new address.
    pub fn mirrored(&self, base: &str) -> String {
        format!(
            "{}/{}/{}/{}",
            base.trim_end_matches('/'),
            self.folder,
            self.sha256,
            self.file
        )
    }
}

/// Why one address did not give the file.
enum Missed {
    /// The user stopped it: ask nothing else.
    Stopped(String),
    /// The address failed: the next one may not.
    Failed(String),
}

/// Fetch `model` into `models/<folder>/<file>`: written beside it as
/// `.partial` and renamed once every byte is in and the checksum matches.
///
/// `cancelled` is asked about ten times a second; when it says yes the
/// download pauses, keeping its pieces for the next one, and this answers
/// an error. `fraction` hears how much is in, 0 to 1.
pub fn fetch_model(
    model: &ModelFile,
    models: &Path,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<PathBuf, String> {
    let folder = models.join(model.folder);
    std::fs::create_dir_all(&folder).map_err(|error| crate::room::unmade(&error))?;
    if let Some(why) = no_room(model, Some(MIRROR), &folder, crate::room::free_in(&folder)) {
        return Err(why);
    }
    fetch_model_from(model, Some(MIRROR), models, cancelled, fraction)
}

/// Whether what is still missing of `files`, all the files of one model or
/// one tool, fits on the disk of `models` with room to spare. Ask it once,
/// before the first of them is fetched: [`fetch_model`] then asks only that
/// each file fits. `Ok` where no shell gave the means to tell
/// ([`crate::measure_room_with`]).
///
/// # Errors
///
/// What the download needs and what is free, in words for the user.
pub fn room_for<'a>(
    files: impl IntoIterator<Item = &'a ModelFile>,
    models: &Path,
) -> Result<(), String> {
    // A folder that is there is what a shell can measure the disk of.
    std::fs::create_dir_all(models).map_err(|error| crate::room::unmade(&error))?;
    no_room_for(files, Some(MIRROR), models, crate::room::free_in(models)).map_or(Ok(()), Err)
}

/// Why the rest of `files` does not fit in `models` with `free` bytes left
/// on its disk; `None` when it does, or nobody can tell. The room to spare
/// is asked once, for all of them. `mirror` is the one their download asks
/// first, as [`fetch_model_from`] takes it.
fn no_room_for<'a>(
    files: impl IntoIterator<Item = &'a ModelFile>,
    mirror: Option<&str>,
    models: &Path,
    free: Option<u64>,
) -> Option<String> {
    let free = free?;
    let missing = files
        .into_iter()
        .map(|file| missing_of(file, mirror, &models.join(file.folder)))
        .fold(0_u64, u64::saturating_add);
    crate::room::refusal(missing, free)
}

/// Why the rest of `model` cannot be written in `folder` with `free` bytes
/// left on its disk; `None` when it can, or nobody can tell.
fn no_room(
    model: &ModelFile,
    mirror: Option<&str>,
    folder: &Path,
    free: Option<u64>,
) -> Option<String> {
    crate::room::refusal_of_file(missing_of(model, mirror, folder), free?)
}

/// The bytes of `model` still to come into `folder`: all but the pieces a
/// stopped download left there, where its download takes them up. That is
/// decided by the first address it asks, the mirror's when there is one:
/// pieces the released app left carry only the address they came from, and
/// counted as none, a download with 0.17 GB to go was refused for 2.47 GB.
fn missing_of(model: &ModelFile, mirror: Option<&str>, folder: &Path) -> u64 {
    let first = mirror.map_or_else(|| model.url.to_owned(), |base| model.mirrored(base));
    let kept = Checksum::parse(model.sha256).map_or(0, |checksum| {
        crate::fetch::bytes_kept(&partial_of(model, folder), &first, checksum)
    });
    model.bytes.saturating_sub(kept)
}

/// Where `model` is written in its `folder` until it is whole.
fn partial_of(model: &ModelFile, folder: &Path) -> PathBuf {
    folder.join(format!("{}.partial", model.file))
}

/// [`fetch_model`] with the mirror at `mirror`, or none.
fn fetch_model_from(
    model: &ModelFile,
    mirror: Option<&str>,
    models: &Path,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<PathBuf, String> {
    let mirrored = mirror.map(|base| model.mirrored(base));
    let mut last = String::new();
    for url in mirrored.as_deref().into_iter().chain([model.url]) {
        match fetch_from(model, url, models, cancelled, fraction) {
            Ok(path) => return Ok(path),
            Err(Missed::Stopped(message)) => return Err(message),
            Err(Missed::Failed(message)) => last = message,
        }
    }
    Err(last)
}

/// One try at `model` from `url`.
fn fetch_from(
    model: &ModelFile,
    url: &str,
    models: &Path,
    cancelled: &dyn Fn() -> bool,
    fraction: &dyn Fn(f32),
) -> Result<PathBuf, Missed> {
    let failed = |error: String| Missed::Failed(error);
    let folder = models.join(model.folder);
    std::fs::create_dir_all(&folder).map_err(|error| failed(crate::room::unmade(&error)))?;
    let target = folder.join(model.file);
    let partial = partial_of(model, &folder);
    let checksum = Checksum::parse(model.sha256).map_err(|error| failed(error.to_string()))?;
    let mut fetcher = Fetcher::new(Http::new());
    let id = fetcher
        .start(&Job {
            url: url.to_owned(),
            destination: partial.clone(),
            checksum: Some(checksum),
            bytes: (model.bytes > 0).then_some(model.bytes),
            priority: Priority::Visible,
        })
        .map_err(|error| failed(error.to_string()))?;
    loop {
        if cancelled() {
            // The pieces stay; the next download continues from them.
            let _ = fetcher.pause(id);
            return Err(Missed::Stopped("the download was stopped".to_owned()));
        }
        match fetcher.progress(id) {
            Ok(Fetched::Partial { bytes_written }) => {
                if model.bytes > 0 {
                    fraction(bytes_written as f32 / model.bytes as f32);
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Ok(Fetched::Finished { .. }) => break,
            Ok(Fetched::Paused { .. } | Fetched::Cancelled { .. }) => {
                return Err(Missed::Stopped("the download stopped".to_owned()));
            }
            Err(DownloadError::Full) => {
                // The pieces are what filled the disk, and nothing else in
                // the app takes them away. Another address needs as much.
                let _ = fetcher.discard(id);
                return Err(Missed::Stopped(crate::room::FULL.to_owned()));
            }
            Err(DownloadError::Failed { message }) => return Err(failed(message)),
            Err(error) => return Err(failed(error.to_string())),
        }
    }
    std::fs::rename(&partial, &target).map_err(|error| failed(error.to_string()))?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use super::{ModelFile, fetch_model_from};

    /// A one-file server that answers ranges, as Hugging Face's does.
    fn serve(body: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.nemo", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let body = body.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut stream = stream;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            return;
                        }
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
                        let (start, end) = range.unwrap_or((0, body.len()));
                        let end = end.min(body.len());
                        let head = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\
                             Content-Range: bytes {start}-{}/{}\r\n\r\n",
                            end - start,
                            end - 1,
                            body.len()
                        );
                        if stream.write_all(head.as_bytes()).is_err()
                            || stream.write_all(&body[start..end]).is_err()
                        {
                            return;
                        }
                    }
                });
            }
        });
        url
    }

    #[test]
    fn a_model_lands_in_its_folder_only_when_its_checksum_matches() {
        let body: Vec<u8> = (0..3_000_000u32).map(|index| (index % 253) as u8).collect();
        let url: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let sha: &'static str = Box::leak(crate::Checksum::of(&body).to_hex().into_boxed_str());
        let models = std::env::temp_dir().join(format!("cutlass-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        let model = ModelFile {
            folder: "test-model",
            file: "model.nemo",
            url,
            sha256: sha,
            bytes: body.len() as u64,
        };
        let path = fetch_model_from(&model, None, &models, &|| false, &|_| {}).unwrap();
        assert_eq!(path, models.join("test-model").join("model.nemo"));
        assert_eq!(std::fs::read(&path).unwrap(), body);
        assert!(
            !models
                .join("test-model")
                .join("model.nemo.partial")
                .exists()
        );

        let wrong = ModelFile {
            file: "wrong.nemo",
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            ..model
        };
        let error = fetch_model_from(&wrong, None, &models, &|| false, &|_| {}).unwrap_err();
        assert!(error.contains("checksum"), "{error}");
        assert!(!models.join("test-model").join("wrong.nemo").exists());
        let _ = std::fs::remove_dir_all(&models);
    }

    /// The pieces a stopped download left count as room already taken.
    #[test]
    fn a_model_that_does_not_fit_is_refused_by_what_is_still_missing() {
        let body = body();
        let url = "https://example.test/model.nemo";
        let model = model_of(&body, url);
        let models = scratch("room");
        let folder = models.join(model.folder);
        std::fs::create_dir_all(&folder).unwrap();
        let bytes = model.bytes;
        let no_room = |model: &ModelFile, free| super::no_room_for([model], None, &models, free);
        assert!(no_room(&model, Some(bytes * 2 - 1)).is_some());
        assert_eq!(no_room(&model, Some(bytes * 2)), None);
        assert_eq!(no_room(&model, None), None);
        // Once the model was let in, the file asks only for its own size.
        assert!(super::no_room(&model, None, &folder, Some(bytes - 1)).is_some());
        assert_eq!(super::no_room(&model, None, &folder, Some(bytes)), None);
        assert_eq!(super::no_room(&model, None, &folder, None), None);

        // Two of its three pieces are in.
        let partial = std::fs::File::create(super::partial_of(&model, &folder)).unwrap();
        partial.set_len(bytes).unwrap();
        let map = format!(
            "cutlass pieces 1\n{url}\n{bytes}\n1000000\n110\n{}\n",
            model.sha256
        );
        std::fs::write(folder.join("model.nemo.partial.pieces"), map).unwrap();
        assert!(no_room(&model, Some(999_999)).is_some());
        assert_eq!(no_room(&model, Some(1_000_000)), None);
        assert!(super::no_room(&model, None, &folder, Some(499_999)).is_some());
        assert_eq!(super::no_room(&model, None, &folder, Some(500_000)), None);
        // Pieces of another file are none of this one's.
        let other = ModelFile {
            sha256: "0000000000000000000000000000000000000000000000000000000000000000",
            ..model
        };
        assert!(no_room(&other, Some(1_000_000)).is_some());
        let _ = std::fs::remove_dir_all(&models);
    }

    /// What 0.9.1 left of a download that was stopped or filled the disk:
    /// the partial, and a map of five lines that ends at its marks, with no
    /// checksum. The download takes those pieces up, so the room asked for
    /// is that of the rest alone. Parakeet with 2.3 of its 2.47 GB in and
    /// 1 GB free was refused for 3.47 GB, and its pieces stayed for good.
    #[test]
    fn pieces_the_released_app_left_count_as_the_download_takes_them_up() {
        let body = body();
        let bytes = body.len() as u64;
        // The mirror has the file's last piece only: the first two can
        // come from nowhere but the disk.
        let mut served = body.clone();
        served[..2_000_000].fill(0);
        let mirror = serve(served);
        let base = mirror.trim_end_matches("/model.nemo");
        let model = model_of(&body, nowhere());
        let models = scratch("released");
        let folder = models.join(model.folder);
        std::fs::create_dir_all(&folder).unwrap();
        let partial = super::partial_of(&model, &folder);
        let mut kept = body.clone();
        kept[2_000_000..].fill(0);
        std::fs::write(&partial, &kept).unwrap();
        let map_path = folder.join("model.nemo.partial.pieces");
        let old_map = |url: &str| format!("cutlass pieces 1\n{url}\n{bytes}\n1000000\n110\n");
        let from_mirror = old_map(&model.mirrored(base));
        assert_eq!(from_mirror.lines().count(), 5);
        std::fs::write(&map_path, &from_mirror).unwrap();

        // Half a megabyte is missing: it and as much again is asked.
        let room = |mirror, free| super::no_room_for([&model], mirror, &models, Some(free));
        assert!(room(Some(base), 999_999).is_some());
        assert_eq!(room(Some(base), 1_000_000), None);
        assert!(super::no_room(&model, Some(base), &folder, Some(499_999)).is_some());
        assert_eq!(
            super::no_room(&model, Some(base), &folder, Some(500_000)),
            None
        );
        // A download that asks another address first starts afresh, so
        // there the pieces count for nothing.
        assert!(room(None, bytes * 2 - 1).is_some());
        assert!(room(Some("http://127.0.0.1:1/other"), bytes * 2 - 1).is_some());
        // Nor do pieces 0.9.1 took from the author when the mirror is asked
        // first, as it is.
        std::fs::write(&map_path, old_map(model.url)).unwrap();
        assert!(room(Some(base), bytes * 2 - 1).is_some());
        assert_eq!(room(None, 1_000_000), None);

        // And the download does take them up: it ends whole.
        std::fs::write(&map_path, &from_mirror).unwrap();
        let path = fetch_model_from(&model, Some(base), &models, &|| false, &|_| {}).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let _ = std::fs::remove_dir_all(&models);
    }

    /// Whisper on an iPhone, by the sizes in the catalogue: 2.9 GB in eight
    /// files, the largest first but for two small ones and last.
    const WHISPER_SIZES: [u64; 8] = [
        2_710_337,
        3_772,
        1_617_824_864,
        243,
        516,
        2_220,
        3_695_134,
        1_273_974_400,
    ];

    fn whisper_like() -> Vec<ModelFile> {
        const NAMES: [&str; 8] = ["a", "b", "c", "d", "e", "f", "g", "h"];
        WHISPER_SIZES
            .iter()
            .zip(NAMES)
            .map(|(&bytes, file)| ModelFile {
                folder: "test-whisper",
                file,
                url: "https://example.test/file",
                sha256: "0000000000000000000000000000000000000000000000000000000000000000",
                bytes,
            })
            .collect()
    }

    /// With 3.5 GB free each file passed a check of its own until the last,
    /// which was refused after 1.6 GB had come in.
    #[test]
    fn a_model_of_several_files_is_refused_before_its_first_when_all_do_not_fit() {
        let files = whisper_like();
        let models = scratch("several");
        let all: u64 = WHISPER_SIZES.iter().sum();
        assert_eq!(all, 2_898_211_486);
        assert_eq!(
            super::no_room_for(&files, None, &models, Some(3_500_000_000)).as_deref(),
            Some("there is not enough free space: the download needs 3.89 GB and 3.50 GB is free")
        );
        // From what the largest file alone needs up to all of them and the
        // room to spare, nothing is let in.
        for free in [2_617_824_864, 2_898_211_486, all + 999_999_999] {
            assert!(super::no_room_for(&files, None, &models, Some(free)).is_some());
        }
        assert_eq!(
            super::no_room_for(&files, None, &models, Some(all + 1_000_000_000)),
            None
        );
        assert_eq!(super::no_room_for(&files, None, &models, None), None);
        // The files already in place are not the caller's to pass: with only
        // the last still wanted, it and its room to spare are what is asked.
        let last = &files[7..];
        assert!(super::no_room_for(last, None, &models, Some(2_273_974_399)).is_some());
        assert_eq!(
            super::no_room_for(last, None, &models, Some(2_273_974_400)),
            None
        );
    }

    /// A model let in with just enough room keeps coming in: each later
    /// file is asked only for its own bytes, not for the room to spare again.
    #[test]
    fn a_model_let_in_is_not_refused_at_a_later_file_for_room_to_spare() {
        let files = whisper_like();
        let models = scratch("later");
        let all: u64 = WHISPER_SIZES.iter().sum();
        let mut free = all + 1_000_000_000;
        assert_eq!(super::no_room_for(&files, None, &models, Some(free)), None);
        for file in &files {
            // Even were half of the room to spare taken by something else.
            let folder = models.join(file.folder);
            assert_eq!(
                super::no_room(file, None, &folder, Some(free - 500_000_000)),
                None,
                "{} with {free} free",
                file.file
            );
            free -= file.bytes;
        }
        assert_eq!(free, 1_000_000_000);
    }

    /// Through the whole path, with a shell's free room: the first file of
    /// a model that fits comes in, and the second is still let in when less
    /// than twice its size is left.
    #[test]
    fn the_free_room_a_shell_reports_decides_once_for_the_model_and_then_by_file() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static FREE: AtomicU64 = AtomicU64::new(0);
        const MARK: &str = "cutlass-models-shell-room";
        // Only this test's folder is measured; every other test hears None.
        crate::measure_room_with(|folder| {
            folder
                .to_string_lossy()
                .contains(MARK)
                .then(|| FREE.load(Ordering::SeqCst))
        });
        let body = body();
        let bytes = body.len() as u64;
        let url: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let first = model_of(&body, url);
        let second = ModelFile {
            file: "second.nemo",
            ..first
        };
        let models = scratch("shell-room");
        assert!(models.to_string_lossy().contains(MARK));

        // One byte short of both files and as much again.
        FREE.store(bytes * 4 - 1, Ordering::SeqCst);
        let refused = super::room_for([&first, &second], &models).unwrap_err();
        assert!(refused.contains("not enough free space"), "{refused}");
        assert!(!models.join(first.folder).exists());

        FREE.store(bytes * 4, Ordering::SeqCst);
        assert_eq!(super::room_for([&first, &second], &models), Ok(()));
        // Each file is fetched from the test's own server, with no mirror.
        let fetch = |model: &ModelFile| {
            let folder = models.join(model.folder);
            std::fs::create_dir_all(&folder).unwrap();
            match super::no_room(model, None, &folder, crate::room::free_in(&folder)) {
                Some(why) => Err(why),
                None => fetch_model_from(model, None, &models, &|| false, &|_| {}),
            }
        };
        fetch(&first).unwrap();
        // The first is in, and something else took most of what was spare.
        FREE.store(bytes + 1, Ordering::SeqCst);
        fetch(&second).unwrap();
        // A file that cannot be written at all is still refused.
        let third = ModelFile {
            file: "third.nemo",
            ..first
        };
        FREE.store(bytes - 1, Ordering::SeqCst);
        let refused = fetch(&third).unwrap_err();
        assert!(refused.contains("not enough free space"), "{refused}");
        assert!(
            !models
                .join(third.folder)
                .join("third.nemo.partial")
                .exists()
        );
        let _ = std::fs::remove_dir_all(&models);
    }

    /// A folder on a small disk that is too full for the model, named by
    /// `CUTLASS_SMALL_DISK` (`hdiutil create -size 20m -fs APFS ...`).
    #[test]
    #[ignore = "needs a small disk"]
    fn a_disk_that_fills_gets_its_room_back() {
        let Some(disk) = std::env::var_os("CUTLASS_SMALL_DISK") else {
            return;
        };
        let models = std::path::PathBuf::from(disk).join("models");
        let body: Vec<u8> = (0..60_000_000_u32).map(|at| (at % 249) as u8).collect();
        let url: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let model = model_of(&body, url);
        let error = fetch_model_from(&model, None, &models, &|| false, &|_| {}).unwrap_err();
        assert_eq!(error, crate::room::FULL);
        let left: Vec<_> = std::fs::read_dir(models.join(model.folder))
            .unwrap()
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    /// The same small disk with no room left at all: the folder or the
    /// file cannot even be made, and that is said in plain words too.
    #[test]
    #[ignore = "needs a small disk"]
    fn a_disk_already_full_is_named_plainly() {
        let Some(disk) = std::env::var_os("CUTLASS_SMALL_DISK") else {
            return;
        };
        let disk = std::path::PathBuf::from(disk);
        let models = disk.join("models-full");
        let body = body();
        let url: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let model = model_of(&body, url);
        for made in [false, true] {
            // Once with the model's folder still to make, once with it there.
            let _ = std::fs::remove_dir_all(&models);
            if made {
                std::fs::create_dir_all(models.join(model.folder)).unwrap();
            }
            let fill = disk.join("fill");
            let mut filled = std::fs::File::create(&fill).unwrap();
            let block = vec![0x5a_u8; 4096];
            while filled.write_all(&block).is_ok() {}
            while filled.write_all(&block[..1]).is_ok() {}
            let error = fetch_model_from(&model, None, &models, &|| false, &|_| {}).unwrap_err();
            drop(filled);
            std::fs::remove_file(&fill).unwrap();
            assert!(
                error == crate::room::FULL || error == crate::room::NONE_LEFT,
                "{error}"
            );
            let left: Vec<_> = std::fs::read_dir(models.join(model.folder))
                .map(|files| files.collect())
                .unwrap_or_default();
            assert!(left.is_empty(), "{left:?}");
        }
        let _ = std::fs::remove_dir_all(&models);
    }

    /// An address nothing answers.
    fn nowhere() -> &'static str {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model.nemo", listener.local_addr().unwrap());
        drop(listener);
        Box::leak(url.into_boxed_str())
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let models =
            std::env::temp_dir().join(format!("cutlass-models-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        models
    }

    fn body() -> Vec<u8> {
        (0..2_500_000u32).map(|index| (index % 251) as u8).collect()
    }

    fn model_of(body: &[u8], url: &'static str) -> ModelFile {
        ModelFile {
            folder: "test-model",
            file: "model.nemo",
            url,
            sha256: Box::leak(crate::Checksum::of(body).to_hex().into_boxed_str()),
            bytes: body.len() as u64,
        }
    }

    #[test]
    fn the_mirror_address_is_folder_checksum_and_file() {
        let model = ModelFile {
            folder: "beats",
            file: "small0.ckpt",
            url: "https://example.test/small0.ckpt",
            sha256: "6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b",
            bytes: 1,
        };
        assert_eq!(
            model.mirrored(super::MIRROR),
            "https://assets.cutlass.sh/models/beats/\
             6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b/small0.ckpt"
        );
        assert_eq!(
            model.mirrored("http://a/b/"),
            format!("http://a/b/beats/{}/small0.ckpt", model.sha256)
        );
    }

    #[test]
    fn the_mirror_is_asked_first() {
        let body = body();
        let mirror = serve(body.clone());
        // The author's address answers nothing, so only the mirror can give it.
        let model = model_of(&body, nowhere());
        let models = scratch("mirror-first");
        let base = mirror.trim_end_matches("/model.nemo");
        let path = fetch_model_from(&model, Some(base), &models, &|| false, &|_| {}).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn the_author_is_asked_when_the_mirror_is_down() {
        let body = body();
        let author: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let model = model_of(&body, author);
        let models = scratch("mirror-down");
        let base = nowhere().trim_end_matches("/model.nemo");
        let path = fetch_model_from(&model, Some(base), &models, &|| false, &|_| {}).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn other_bytes_on_the_mirror_fall_back_to_the_author() {
        let body = body();
        let mut other = body.clone();
        other[1000] ^= 0xff;
        let mirror = serve(other);
        let author: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let model = model_of(&body, author);
        let models = scratch("mirror-wrong");
        let base = mirror.trim_end_matches("/model.nemo");
        let path = fetch_model_from(&model, Some(base), &models, &|| false, &|_| {}).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), body);
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn a_longer_file_on_the_mirror_is_refused_for_its_size() {
        let body = body();
        let mut longer = body.clone();
        longer.extend_from_slice(&body);
        let mirror = serve(longer);
        let model = model_of(&body, Box::leak(mirror.into_boxed_str()));
        let models = scratch("mirror-longer");
        let error = fetch_model_from(&model, None, &models, &|| false, &|_| {}).unwrap_err();
        assert!(error.contains("not the file's 2500000"), "{error}");
        let _ = std::fs::remove_dir_all(&models);
    }

    #[test]
    fn a_stopped_download_asks_no_other_address() {
        let body = body();
        let author: &'static str = Box::leak(serve(body.clone()).into_boxed_str());
        let model = model_of(&body, author);
        let models = scratch("stopped");
        let base = nowhere().trim_end_matches("/model.nemo");
        let error = fetch_model_from(&model, Some(base), &models, &|| true, &|_| {}).unwrap_err();
        assert!(error.contains("stopped"), "{error}");
        assert!(!models.join("test-model").join("model.nemo").exists());
        let _ = std::fs::remove_dir_all(&models);
    }
}
