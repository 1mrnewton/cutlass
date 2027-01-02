//! The real downloader against a small HTTP server on the loopback.

#![cfg(test)]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use cutlass_download::{
    Checksum, DownloadError, Downloader, Fetcher, Http, Job, JobId, Priority, Progress,
    piece_map_path,
};

/// A server for one file, under any name. It counts the bytes it sends, can
/// refuse ranges, can break any request that starts at or past `break_from`,
/// and can answer its next `whole_first` ranges with the whole file.
struct Server {
    url: String,
    served: Arc<AtomicU64>,
    requests: Arc<AtomicUsize>,
    break_from: Arc<AtomicU64>,
    most_live: Arc<AtomicUsize>,
    whole_first: Arc<AtomicUsize>,
    asked: Arc<Mutex<Asked>>,
}

impl Server {
    /// The address of the file under another name.
    fn named(&self, name: &str) -> String {
        self.url.replace("file.bin", name)
    }

    fn asked(&self) -> std::sync::MutexGuard<'_, Asked> {
        self.asked.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The most a server was asked at one moment, and the files in the order
/// they were first asked for.
#[derive(Default)]
struct Asked {
    /// The requests not answered yet, by the file they ask for.
    open: HashMap<String, usize>,
    most_requests: usize,
    most_files: usize,
    order: Vec<String>,
    /// The first pieces asked for are answered only once this many requests
    /// are open together: a busy machine may start a client's connections
    /// one after another, each done before the next.
    gather: usize,
}

/// One request, from when it was read until its answer is about to go out.
struct Open {
    asked: Arc<Mutex<Asked>>,
    file: String,
}

impl Open {
    fn new(asked: &Arc<Mutex<Asked>>, file: &str) -> Self {
        let mut now = asked.lock().unwrap_or_else(PoisonError::into_inner);
        if !now.order.iter().any(|seen| seen == file) {
            now.order.push(file.to_owned());
        }
        *now.open.entry(file.to_owned()).or_default() += 1;
        now.most_files = now.most_files.max(now.open.len());
        now.most_requests = now.most_requests.max(now.open.values().sum());
        Self {
            asked: Arc::clone(asked),
            file: file.to_owned(),
        }
    }

    /// Wait until `gather` requests were open together, ten seconds at most,
    /// after which nothing waits for them again.
    fn gathered(&self) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut now = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
            if now.most_requests >= now.gather {
                return;
            }
            if Instant::now() > deadline {
                now.gather = 0;
                return;
            }
            drop(now);
            thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        let mut now = self.asked.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(left) = now.open.get_mut(&self.file) {
            *left -= 1;
            if *left == 0 {
                now.open.remove(&self.file);
            }
        }
    }
}

fn serve(body: Vec<u8>, ranges: bool) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}/file.bin", listener.local_addr().expect("addr"));
    let body = Arc::new(body);
    let served = Arc::new(AtomicU64::new(0));
    let requests = Arc::new(AtomicUsize::new(0));
    let break_from = Arc::new(AtomicU64::new(u64::MAX));
    let whole_first = Arc::new(AtomicUsize::new(0));
    let live = Arc::new(AtomicUsize::new(0));
    let most_live = Arc::new(AtomicUsize::new(0));
    let asked = Arc::new(Mutex::new(Asked::default()));
    let server = Server {
        url,
        served: Arc::clone(&served),
        requests: Arc::clone(&requests),
        break_from: Arc::clone(&break_from),
        most_live: Arc::clone(&most_live),
        whole_first: Arc::clone(&whole_first),
        asked: Arc::clone(&asked),
    };
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let body = Arc::clone(&body);
            let served = Arc::clone(&served);
            let requests = Arc::clone(&requests);
            let break_from = Arc::clone(&break_from);
            let live = Arc::clone(&live);
            let most_live = Arc::clone(&most_live);
            let whole_first = Arc::clone(&whole_first);
            let asked = Arc::clone(&asked);
            thread::spawn(move || {
                let now = live.fetch_add(1, Ordering::SeqCst) + 1;
                most_live.fetch_max(now, Ordering::SeqCst);
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                let mut stream = stream;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    let mut range = None;
                    loop {
                        let mut header = String::new();
                        if reader.read_line(&mut header).unwrap_or(0) == 0 {
                            break;
                        }
                        let header = header.trim_end();
                        if header.is_empty() {
                            break;
                        }
                        if let Some(value) = header
                            .strip_prefix("Range: bytes=")
                            .or_else(|| header.strip_prefix("range: bytes="))
                        {
                            let (start, end) = value.split_once('-').expect("range");
                            range = Some((
                                start.parse::<u64>().expect("start"),
                                end.parse::<u64>().expect("end") + 1,
                            ));
                        }
                    }
                    requests.fetch_add(1, Ordering::SeqCst);
                    let file = line.split_whitespace().nth(1).unwrap_or_default();
                    let open = Open::new(&asked, file);
                    // The one-byte probe comes alone, before any piece.
                    if range.is_some_and(|(start, end)| end - start > 1) {
                        open.gathered();
                    }
                    // Time for one connection too many to show.
                    thread::sleep(Duration::from_millis(5));
                    let total = body.len() as u64;
                    let ignored = range.is_some()
                        && whole_first
                            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                                left.checked_sub(1)
                            })
                            .is_ok();
                    let (status, start, end) = match range {
                        Some((start, end)) if ranges && !ignored => (206, start, end.min(total)),
                        _ => (200, 0, total),
                    };
                    if start > 0 && start >= break_from.load(Ordering::SeqCst) {
                        break;
                    }
                    let mut head = format!(
                        "HTTP/1.1 {status} {}\r\nContent-Length: {}\r\n",
                        if status == 206 {
                            "Partial Content"
                        } else {
                            "OK"
                        },
                        end - start
                    );
                    if ranges {
                        head.push_str("Accept-Ranges: bytes\r\n");
                    }
                    if status == 206 {
                        head.push_str(&format!(
                            "Content-Range: bytes {start}-{}/{total}\r\n",
                            end - 1
                        ));
                    }
                    head.push_str("\r\n");
                    let slice = &body[start as usize..end as usize];
                    // Counted until its answer goes out and no longer: the
                    // client asks for nothing more on this connection before
                    // it has the answer, so the count is never over what the
                    // client has open.
                    drop(open);
                    if stream.write_all(head.as_bytes()).is_err()
                        || stream.write_all(slice).is_err()
                    {
                        break;
                    }
                    served.fetch_add(slice.len() as u64, Ordering::SeqCst);
                }
                live.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    server
}

fn body(length: usize) -> Vec<u8> {
    (0..length).map(|index| (index * 31 % 251) as u8).collect()
}

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("cutlass-download-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp");
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn wait<D: Downloader>(downloader: &mut D, id: JobId) -> Result<Progress, DownloadError> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match downloader.progress(id)? {
            Progress::Partial { .. } if Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(5));
            }
            other => return Ok(other),
        }
    }
}

fn job(url: &str, destination: &Path, checksum: Option<Checksum>) -> Job {
    Job {
        url: url.to_owned(),
        destination: destination.to_path_buf(),
        checksum,
        bytes: None,
        priority: Priority::Visible,
    }
}

#[test]
fn a_file_comes_in_pieces_over_several_connections_and_its_checksum_is_checked() {
    let bytes = body(100_000);
    let server = serve(bytes.clone(), true);
    server.asked().gather = 4;
    let temp = Temp::new("pieces");
    let destination = temp.0.join("incoming").join("file.bin");
    let mut fetcher = Fetcher::with(Http::new(), 4, 8_000);
    let id = fetcher
        .start(&job(&server.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    assert_eq!(
        wait(&mut fetcher, id).expect("progress"),
        Progress::Finished {
            bytes_written: 100_000
        }
    );
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    assert!(!piece_map_path(&destination).exists(), "the map is gone");
    // The one-byte probe and thirteen pieces.
    assert_eq!(server.requests.load(Ordering::SeqCst), 14);
    assert!(
        server.most_live.load(Ordering::SeqCst) > 1,
        "only one connection was used"
    );
}

#[test]
fn a_new_fetcher_takes_up_a_broken_transfer_and_fetches_only_the_missing_pieces() {
    let bytes = body(50_000);
    let server = serve(bytes.clone(), true);
    // Pieces from 30 000 on break, and stay broken through every retry.
    server.break_from.store(30_000, Ordering::SeqCst);
    let temp = Temp::new("resume");
    let destination = temp.0.join("file.bin");
    let checksum = Some(Checksum::of(&bytes));
    {
        // One connection, so the pieces before the break all come in.
        let mut fetcher = Fetcher::with(Http::new(), 1, 10_000);
        let id = fetcher
            .start(&job(&server.url, &destination, checksum))
            .expect("start");
        let error = wait(&mut fetcher, id).expect_err("broken");
        assert!(matches!(error, DownloadError::Failed { .. }), "{error}");
    }
    let map = std::fs::read_to_string(piece_map_path(&destination)).expect("map kept");
    assert!(map.contains("\n11100\n"), "{map}");
    let before = server.served.load(Ordering::SeqCst);
    // As after a restart: a fresh fetcher, the server mended.
    server.break_from.store(u64::MAX, Ordering::SeqCst);
    let mut fetcher = Fetcher::with(Http::new(), 2, 10_000);
    let id = fetcher
        .start(&job(&server.url, &destination, checksum))
        .expect("start");
    assert_eq!(
        wait(&mut fetcher, id).expect("progress"),
        Progress::Finished {
            bytes_written: 50_000
        }
    );
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    assert_eq!(
        server.served.load(Ordering::SeqCst) - before,
        20_000,
        "only the two missing pieces came again"
    );
}

#[test]
fn a_wrong_checksum_fails_and_deletes_the_file() {
    let bytes = body(20_000);
    let server = serve(bytes, true);
    let temp = Temp::new("checksum");
    let destination = temp.0.join("file.bin");
    let mut fetcher = Fetcher::with(Http::new(), 3, 4_000);
    let id = fetcher
        .start(&job(
            &server.url,
            &destination,
            Some(Checksum::of(b"something else")),
        ))
        .expect("start");
    let error = wait(&mut fetcher, id).expect_err("mismatch");
    assert!(error.to_string().contains("checksum"), "{error}");
    assert!(!destination.exists());
}

#[test]
fn a_server_without_ranges_sends_the_whole_file_on_one_connection() {
    let bytes = body(30_000);
    let server = serve(bytes.clone(), false);
    let temp = Temp::new("whole");
    let destination = temp.0.join("file.bin");
    let mut fetcher = Fetcher::with(Http::new(), 4, 4_000);
    let id = fetcher
        .start(&job(&server.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    assert_eq!(
        wait(&mut fetcher, id).expect("progress"),
        Progress::Finished {
            bytes_written: 30_000
        }
    );
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    assert!(!piece_map_path(&destination).exists());
}

/// As the server of Whisper's faster encoder does for a file its cache has
/// not seen: the first range is answered with the whole file.
#[test]
fn a_first_range_answered_with_the_whole_file_still_leaves_pieces_to_go_on_from() {
    let bytes = body(50_000);
    let server = serve(bytes.clone(), true);
    server.whole_first.store(1, Ordering::SeqCst);
    let temp = Temp::new("first-whole");
    let destination = temp.0.join("file.bin");
    broken(&server, 30_000, &destination, &bytes);
    let map = std::fs::read_to_string(piece_map_path(&destination)).expect("map kept");
    assert!(map.contains("\n11100\n"), "{map}");
    let before = server.served.load(Ordering::SeqCst);
    let mut fetcher = Fetcher::with(Http::new(), 1, 10_000);
    let id = fetcher
        .start(&job(&server.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    wait(&mut fetcher, id).expect("finished");
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    assert_eq!(server.served.load(Ordering::SeqCst) - before, 20_000);
}

#[test]
fn a_server_that_says_it_serves_ranges_and_does_not_is_asked_twice_and_no_more() {
    let bytes = body(30_000);
    let server = serve(bytes.clone(), true);
    server.whole_first.store(usize::MAX, Ordering::SeqCst);
    let temp = Temp::new("never-ranges");
    let destination = temp.0.join("file.bin");
    let mut fetcher = Fetcher::with(Http::new(), 4, 4_000);
    let id = fetcher
        .start(&job(&server.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    wait(&mut fetcher, id).expect("finished");
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    // Two probes, then the whole file.
    assert_eq!(server.requests.load(Ordering::SeqCst), 3);
}

#[test]
fn pause_keeps_the_partial_resume_finishes_and_discard_deletes() {
    let bytes = body(200_000);
    let server = serve(bytes.clone(), true);
    let temp = Temp::new("pause");
    let destination = temp.0.join("file.bin");
    let mut fetcher = Fetcher::with(Http::new(), 1, 2_000);
    let id = fetcher
        .start(&job(&server.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    thread::sleep(Duration::from_millis(30));
    fetcher.pause(id).expect("pause");
    let Progress::Paused { bytes_written } = fetcher.progress(id).expect("progress") else {
        panic!("not paused");
    };
    assert!(bytes_written < 200_000, "{bytes_written}");
    let served = server.served.load(Ordering::SeqCst);
    thread::sleep(Duration::from_millis(30));
    assert_eq!(
        server.served.load(Ordering::SeqCst),
        served,
        "still fetching"
    );
    assert!(destination.exists() && piece_map_path(&destination).exists());
    fetcher.resume(id).expect("resume");
    assert_eq!(
        wait(&mut fetcher, id).expect("progress"),
        Progress::Finished {
            bytes_written: 200_000
        }
    );
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    fetcher.discard(id).expect("discard");
    assert!(!destination.exists());
    assert!(matches!(
        fetcher.progress(id),
        Err(DownloadError::UnknownJob { .. })
    ));
}

/// Fetch `bytes` from `server` on one connection until it breaks at
/// `break_from`, leaving the pieces before that.
fn broken(server: &Server, break_from: u64, destination: &Path, bytes: &[u8]) {
    server.break_from.store(break_from, Ordering::SeqCst);
    let mut fetcher = Fetcher::with(Http::new(), 1, 10_000);
    let id = fetcher
        .start(&job(&server.url, destination, Some(Checksum::of(bytes))))
        .expect("start");
    wait(&mut fetcher, id).expect_err("broken");
    server.break_from.store(u64::MAX, Ordering::SeqCst);
}

#[test]
fn another_address_of_the_same_file_goes_on_from_the_pieces_there() {
    let bytes = body(50_000);
    let (mirror, author) = (serve(bytes.clone(), true), serve(bytes.clone(), true));
    let temp = Temp::new("two-addresses");
    let destination = temp.0.join("file.bin");
    broken(&mirror, 20_000, &destination, &bytes);
    broken(&author, 40_000, &destination, &bytes);
    // The mirror again, as after a restart: only the last piece is missing.
    let before = mirror.served.load(Ordering::SeqCst);
    let mut fetcher = Fetcher::with(Http::new(), 1, 10_000);
    let id = fetcher
        .start(&job(&mirror.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    wait(&mut fetcher, id).expect("finished");
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
    assert!(!piece_map_path(&destination).exists());
    // Each address was asked for one byte first, then its own pieces.
    assert_eq!(author.served.load(Ordering::SeqCst), 20_001);
    assert_eq!(mirror.served.load(Ordering::SeqCst) - before, 10_001);
}

#[test]
fn wrong_pieces_from_another_address_are_dropped_and_the_file_fetched_again() {
    let bytes = body(50_000);
    let mut other = bytes.clone();
    other[5] ^= 0xff;
    let (mirror, author) = (serve(other, true), serve(bytes.clone(), true));
    let temp = Temp::new("wrong-pieces");
    let destination = temp.0.join("file.bin");
    broken(&mirror, 20_000, &destination, &bytes);
    let mut fetcher = Fetcher::with(Http::new(), 2, 10_000);
    let id = fetcher
        .start(&job(&author.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    wait(&mut fetcher, id).expect("finished");
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
}

#[test]
fn pieces_of_another_file_are_not_taken_up() {
    let (old, new) = (body(50_000), vec![7; 50_000]);
    let (first, second) = (serve(old.clone(), true), serve(new.clone(), true));
    let temp = Temp::new("another-file");
    let destination = temp.0.join("file.bin");
    broken(&first, 20_000, &destination, &old);
    let mut fetcher = Fetcher::with(Http::new(), 1, 10_000);
    let id = fetcher
        .start(&job(&second.url, &destination, Some(Checksum::of(&new))))
        .expect("start");
    wait(&mut fetcher, id).expect("finished");
    assert_eq!(std::fs::read(&destination).expect("read"), new);
    // Every piece came from the second address, after its one-byte probe.
    assert_eq!(second.served.load(Ordering::SeqCst), 50_001);
}

#[test]
fn a_whole_file_nobody_took_is_checked_and_not_fetched_again() {
    let bytes = body(50_000);
    let server = serve(bytes.clone(), true);
    let temp = Temp::new("whole-untaken");
    let destination = temp.0.join("file.bin");
    std::fs::write(&destination, &bytes).expect("write");
    let mut fetcher = Fetcher::with(Http::new(), 1, 10_000);
    let id = fetcher
        .start(&job(&server.url, &destination, Some(Checksum::of(&bytes))))
        .expect("start");
    assert_eq!(
        wait(&mut fetcher, id).expect("finished"),
        Progress::Finished {
            bytes_written: 50_000
        }
    );
    assert_eq!(server.served.load(Ordering::SeqCst), 1, "only the probe");
}

/// Start the file of `server` under `name` into `temp`.
fn start_named(
    fetcher: &mut Fetcher<Http>,
    server: &Server,
    temp: &Temp,
    name: &str,
    priority: Priority,
    bytes: &[u8],
) -> (JobId, PathBuf) {
    let destination = temp.0.join(name);
    let asked = Job {
        priority,
        ..job(&server.named(name), &destination, Some(Checksum::of(bytes)))
    };
    (fetcher.start(&asked).expect("start"), destination)
}

/// Wait until `met` says yes.
fn until(what: &str, mut met: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !met() {
        assert!(Instant::now() < deadline, "{what}");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn two_files_are_fetched_at_once_and_the_rest_wait_their_turn() {
    let bytes = body(100_000);
    let server = serve(bytes.clone(), true);
    server.asked().gather = 4;
    let temp = Temp::new("at-once");
    let mut fetcher = Fetcher::with(Http::new(), 2, 5_000);
    let files: Vec<_> = (0..6)
        .map(|index| {
            let name = format!("file-{index}.bin");
            start_named(
                &mut fetcher,
                &server,
                &temp,
                &name,
                Priority::Visible,
                &bytes,
            )
        })
        .collect();
    for (id, destination) in &files {
        assert_eq!(
            wait(&mut fetcher, *id).expect("progress"),
            Progress::Finished {
                bytes_written: 100_000
            }
        );
        assert_eq!(std::fs::read(destination).expect("read"), bytes);
    }
    let asked = server.asked();
    assert_eq!(asked.order.len(), 6);
    assert_eq!(asked.most_files, 2, "files at once");
    // Two files, each on its two connections.
    assert_eq!(asked.most_requests, 4, "requests at once");
}

#[test]
fn a_file_is_asked_on_no_more_connections_than_it_is_given_and_on_half_in_the_background() {
    for (priority, connections) in [(Priority::Visible, 4), (Priority::Background, 2)] {
        let bytes = body(100_000);
        let server = serve(bytes.clone(), true);
        server.asked().gather = connections;
        let temp = Temp::new("connections");
        let mut fetcher = Fetcher::with(Http::new(), 4, 2_000);
        let (id, destination) =
            start_named(&mut fetcher, &server, &temp, "file.bin", priority, &bytes);
        wait(&mut fetcher, id).expect("finished");
        assert_eq!(std::fs::read(&destination).expect("read"), bytes);
        assert_eq!(server.asked().most_requests, connections, "{priority:?}");
    }
}

#[test]
fn a_row_on_screen_takes_the_next_turn_before_a_file_nothing_shows() {
    let bytes = body(100_000);
    let server = serve(bytes.clone(), true);
    let temp = Temp::new("turns");
    let mut fetcher = Fetcher::with(Http::new(), 1, 2_000).at_once(1);
    let files = [
        ("first.bin", Priority::Visible),
        ("behind.bin", Priority::Background),
        ("shown.bin", Priority::Visible),
    ]
    .map(|(name, priority)| start_named(&mut fetcher, &server, &temp, name, priority, &bytes));
    for (id, destination) in &files {
        wait(&mut fetcher, *id).expect("finished");
        assert_eq!(std::fs::read(destination).expect("read"), bytes);
    }
    let asked = server.asked();
    assert_eq!(asked.order, ["/first.bin", "/shown.bin", "/behind.bin"]);
    assert_eq!(asked.most_files, 1, "files at once");
    assert_eq!(asked.most_requests, 1, "requests at once");
}

#[test]
fn a_paused_file_keeps_its_partial_and_gives_its_turn_to_the_one_that_waits() {
    let bytes = body(200_000);
    let server = serve(bytes.clone(), true);
    let temp = Temp::new("pause-turn");
    let mut fetcher = Fetcher::with(Http::new(), 1, 2_000).at_once(1);
    let visible = Priority::Visible;
    let (first, first_at) = start_named(&mut fetcher, &server, &temp, "first.bin", visible, &bytes);
    let (second, second_at) =
        start_named(&mut fetcher, &server, &temp, "second.bin", visible, &bytes);
    until("the first never started", || {
        matches!(
            fetcher.progress(first),
            Ok(Progress::Partial { bytes_written }) if bytes_written > 0
        )
    });
    // The one that waits has asked for nothing and written nothing.
    assert_eq!(
        fetcher.progress(second).expect("progress"),
        Progress::Partial { bytes_written: 0 }
    );
    assert_eq!(server.asked().order, ["/first.bin"]);
    assert!(!second_at.exists());

    fetcher.pause(first).expect("pause");
    let Progress::Paused { bytes_written } = fetcher.progress(first).expect("progress") else {
        panic!("not paused");
    };
    assert!((1..200_000).contains(&bytes_written), "{bytes_written}");
    assert!(first_at.exists() && piece_map_path(&first_at).exists());
    // Its turn went to the second, which ends while the first stays paused.
    assert_eq!(
        wait(&mut fetcher, second).expect("progress"),
        Progress::Finished {
            bytes_written: 200_000
        }
    );
    assert_eq!(
        fetcher.progress(first).expect("progress"),
        Progress::Paused { bytes_written }
    );

    let before = server.served.load(Ordering::SeqCst);
    fetcher.resume(first).expect("resume");
    assert_eq!(
        wait(&mut fetcher, first).expect("progress"),
        Progress::Finished {
            bytes_written: 200_000
        }
    );
    for destination in [&first_at, &second_at] {
        assert_eq!(std::fs::read(destination).expect("read"), bytes);
    }
    assert_eq!(
        server.served.load(Ordering::SeqCst) - before,
        200_000 - bytes_written,
        "only what the partial lacked came again"
    );
    assert_eq!(server.asked().most_files, 1, "files at once");
}

#[test]
fn a_file_paused_while_it_waits_is_passed_over_until_it_is_resumed() {
    let bytes = body(50_000);
    let server = serve(bytes.clone(), true);
    let temp = Temp::new("pause-waiting");
    let mut fetcher = Fetcher::with(Http::new(), 1, 2_000).at_once(1);
    let [(first, _), (second, second_at), (third, _)] = ["first.bin", "second.bin", "third.bin"]
        .map(|name| {
            start_named(
                &mut fetcher,
                &server,
                &temp,
                name,
                Priority::Visible,
                &bytes,
            )
        });
    fetcher.pause(second).expect("pause");
    for id in [first, third] {
        wait(&mut fetcher, id).expect("finished");
    }
    assert_eq!(
        fetcher.progress(second).expect("progress"),
        Progress::Paused { bytes_written: 0 }
    );
    assert_eq!(server.asked().order, ["/first.bin", "/third.bin"]);
    assert!(!second_at.exists());

    fetcher.resume(second).expect("resume");
    wait(&mut fetcher, second).expect("finished");
    assert_eq!(std::fs::read(&second_at).expect("read"), bytes);
    assert_eq!(server.asked().most_files, 1, "files at once");
}

/// A server that has another length than the file's, and one that breaks
/// off in the middle of it: each is an error, and neither keeps the turn.
#[test]
fn a_file_that_fails_gives_its_turn_to_the_next() {
    let bytes = body(50_000);
    let (server, cut) = (serve(bytes.clone(), true), serve(bytes.clone(), true));
    cut.break_from.store(20_000, Ordering::SeqCst);
    let temp = Temp::new("fail-turn");
    let checksum = Some(Checksum::of(&bytes));
    let mut fetcher = Fetcher::with(Http::new(), 1, 10_000).at_once(1);
    let another_length = fetcher
        .start(&Job {
            bytes: Some(49_999),
            ..job(
                &server.named("length.bin"),
                &temp.0.join("length.bin"),
                checksum,
            )
        })
        .expect("start");
    let cut_short = fetcher
        .start(&job(&cut.url, &temp.0.join("cut.bin"), checksum))
        .expect("start");
    let (good, good_at) = start_named(
        &mut fetcher,
        &server,
        &temp,
        "good.bin",
        Priority::Visible,
        &bytes,
    );
    let error = wait(&mut fetcher, another_length).expect_err("another length");
    assert!(
        error.to_string().contains("not the file's 49999"),
        "{error}"
    );
    let error = wait(&mut fetcher, cut_short).expect_err("cut short");
    assert!(matches!(error, DownloadError::Failed { .. }), "{error}");
    assert_eq!(
        wait(&mut fetcher, good).expect("progress"),
        Progress::Finished {
            bytes_written: 50_000
        }
    );
    assert_eq!(std::fs::read(&good_at).expect("read"), bytes);
    assert_eq!(server.asked().order, ["/length.bin", "/good.bin"]);
    assert_eq!(server.asked().most_files, 1, "files at once");
}
