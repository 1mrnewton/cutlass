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
    fetch_model_from(model, Some(MIRROR), models, cancelled, fraction)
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
    std::fs::create_dir_all(&folder).map_err(|error| failed(error.to_string()))?;
    let target = folder.join(model.file);
    let partial = folder.join(format!("{}.partial", model.file));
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
