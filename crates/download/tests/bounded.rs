//! A server that says or sends more than the file it was asked for.

#![cfg(test)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use cutlass_download::{
    Checksum, DownloadError, Downloader, Fetcher, Head, Job, Priority, Progress, Transport,
    piece_map_path,
};

const CHUNK: usize = 16 * 1024;
/// How much a flood sends when nothing stops it.
const FLOOD: usize = 32 * 1024 * 1024;

#[derive(Clone, Default)]
struct Asked {
    gets: Arc<AtomicUsize>,
    taken: Arc<AtomicU64>,
}

/// Says `head`, and answers every request with a flood, or with `body`.
struct Server {
    head: Head,
    body: Option<Vec<u8>>,
    asked: Asked,
}

impl Transport for Server {
    fn head(&self, _url: &str) -> Result<Head, String> {
        Ok(self.head)
    }

    fn get(
        &self,
        _url: &str,
        range: Option<(u64, u64)>,
        sink: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(), String> {
        self.asked.gets.fetch_add(1, Ordering::SeqCst);
        let flood = vec![7; if self.body.is_some() { 0 } else { FLOOD }];
        let bytes = match (&self.body, range) {
            (Some(body), Some((start, end))) => &body[start as usize..end as usize],
            (Some(body), None) => body,
            (None, _) => &flood,
        };
        for chunk in bytes.chunks(CHUNK) {
            self.asked
                .taken
                .fetch_add(chunk.len() as u64, Ordering::SeqCst);
            if !sink(chunk) {
                break;
            }
        }
        Ok(())
    }
}

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("cutlass-bounded-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Fetch a file whose checksum is `file`'s, known to be `bytes` long.
fn fetch(
    server: Server,
    temp: &Temp,
    file: &[u8],
    bytes: Option<u64>,
) -> Result<Progress, DownloadError> {
    let mut fetcher = Fetcher::with(server, 2, 100_000);
    let id = fetcher.start(&Job {
        url: "http://host/file.bin".to_owned(),
        destination: temp.0.join("file.bin"),
        checksum: Some(Checksum::of(file)),
        bytes,
        priority: Priority::Visible,
    })?;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match fetcher.progress(id)? {
            Progress::Partial { .. } if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(2));
            }
            other => return Ok(other),
        }
    }
}

#[test]
fn a_file_said_to_be_another_length_is_refused_before_it_takes_any_disk() {
    let file = vec![7; 250_000];
    for ranges in [true, false] {
        for length in [FLOOD as u64, u64::MAX, 249_999] {
            let temp = Temp::new("length");
            let asked = Asked::default();
            let server = Server {
                head: Head {
                    length: Some(length),
                    ranges,
                },
                body: None,
                asked: asked.clone(),
            };
            let error = fetch(server, &temp, &file, Some(250_000)).unwrap_err();
            assert!(
                error.to_string().contains("not the file's 250000"),
                "{error}"
            );
            assert_eq!(asked.gets.load(Ordering::SeqCst), 0);
            assert_eq!(std::fs::read_dir(&temp.0).unwrap().count(), 0);
        }
    }
}

#[test]
fn a_file_that_never_ends_stops_at_its_size() {
    let temp = Temp::new("endless");
    let asked = Asked::default();
    let server = Server {
        head: Head {
            length: None,
            ranges: false,
        },
        body: None,
        asked: asked.clone(),
    };
    let error = fetch(server, &temp, &[7; 250_000], Some(250_000)).unwrap_err();
    assert!(
        error.to_string().contains("more than the 250000"),
        "{error}"
    );
    assert!(asked.taken.load(Ordering::SeqCst) <= (250_000 + CHUNK) as u64);
    let left = std::fs::metadata(temp.0.join("file.bin")).map_or(0, |meta| meta.len());
    assert!(left <= 250_000, "{left}");
}

#[test]
fn a_piece_that_never_ends_stops_at_the_piece_whether_or_not_the_size_is_known() {
    for bytes in [None, Some(250_000)] {
        let temp = Temp::new("piece");
        let asked = Asked::default();
        let server = Server {
            head: Head {
                length: Some(250_000),
                ranges: true,
            },
            body: None,
            asked: asked.clone(),
        };
        let error = fetch(server, &temp, &[7; 250_000], bytes).unwrap_err();
        assert!(error.to_string().contains("more than the"), "{error}");
        // Never more than a piece and the chunk that went over it, held once
        // for each request.
        let gets = asked.gets.load(Ordering::SeqCst) as u64;
        assert!(asked.taken.load(Ordering::SeqCst) <= gets * (100_000 + CHUNK) as u64);
    }
}

#[test]
fn a_partial_longer_than_its_file_is_dropped_and_the_file_fetched() {
    let file: Vec<u8> = (0..250_000u32).map(|index| (index % 251) as u8).collect();
    let temp = Temp::new("longer");
    let partial = temp.0.join("file.bin");
    std::fs::write(&partial, vec![0; 400_000]).unwrap();
    std::fs::write(
        piece_map_path(&partial),
        "cutlass pieces 1\nhttp://host/file.bin\n400000\n100000\n1100\n",
    )
    .unwrap();
    let server = Server {
        head: Head {
            length: Some(250_000),
            ranges: true,
        },
        body: Some(file.clone()),
        asked: Asked::default(),
    };
    let done = fetch(server, &temp, &file, Some(250_000)).unwrap();
    assert_eq!(
        done,
        Progress::Finished {
            bytes_written: 250_000
        }
    );
    assert_eq!(std::fs::read(&partial).unwrap(), file);
}
