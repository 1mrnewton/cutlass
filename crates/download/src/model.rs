//! A model file from the web into a `Models` folder: fetched as a partial
//! beside its final name and renamed once its checksum matches.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{
    Checksum, DownloadError, Downloader, Fetcher, Http, Job, Priority, Progress as Fetched,
};

/// One model file and where it comes from.
#[derive(Clone, Copy, Debug)]
pub struct ModelFile {
    /// The folder inside `Models`.
    pub folder: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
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
    std::fs::create_dir_all(&folder).map_err(|error| error.to_string())?;
    let target = folder.join(model.file);
    let partial = folder.join(format!("{}.partial", model.file));
    let checksum = Checksum::parse(model.sha256).map_err(|error| error.to_string())?;
    let mut fetcher = Fetcher::new(Http::new());
    let id = fetcher
        .start(&Job {
            url: model.url.to_owned(),
            destination: partial.clone(),
            checksum: Some(checksum),
            priority: Priority::Visible,
        })
        .map_err(|error| error.to_string())?;
    loop {
        if cancelled() {
            // The pieces stay; the next download continues from them.
            let _ = fetcher.pause(id);
            return Err("the download was stopped".to_owned());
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
                return Err("the download stopped".to_owned());
            }
            Err(DownloadError::Failed { message }) => return Err(message),
            Err(error) => return Err(error.to_string()),
        }
    }
    std::fs::rename(&partial, &target).map_err(|error| error.to_string())?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use super::{ModelFile, fetch_model};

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
        let path = fetch_model(&model, &models, &|| false, &|_| {}).unwrap();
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
        let error = fetch_model(&wrong, &models, &|| false, &|_| {}).unwrap_err();
        assert!(error.contains("checksum"), "{error}");
        assert!(!models.join("test-model").join("wrong.nemo").exists());
        let _ = std::fs::remove_dir_all(&models);
    }
}
