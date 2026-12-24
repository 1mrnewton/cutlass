//! A line that is gone for a second in the middle of a file.
//!
//! Twice: against a server on the loopback that shuts its port, and against
//! a transport that refuses at once. macOS, iOS and Linux refuse a closed
//! port on the loopback at once. Windows takes two seconds to, which is
//! longer than the port is shut, so there the first test passes even with
//! no wait between the tries and only the second one tells.

#![cfg(test)]

use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use cutlass_download::{
    Checksum, DownloadError, Downloader, Fetcher, Head, Http, Job, JobId, Priority, Progress,
    Transport, piece_map_path,
};

const SERVING: usize = 0;
const SHUT: usize = 1;
const BACK: usize = 2;

/// What the threads of a [`serve`]d file share.
struct Line {
    body: Vec<u8>,
    /// The bytes sent so far.
    served: AtomicU64,
    /// The first request to come once this many bytes are out shuts the
    /// port instead of being answered.
    shut_after: u64,
    /// [`SERVING`], then [`SHUT`], then [`BACK`].
    phase: AtomicUsize,
    /// How many bytes were out when the port shut.
    shut_at: AtomicU64,
    /// How long nothing listened on the port, in milliseconds.
    shut_ms: AtomicU64,
    /// The requests answered since the port opened again.
    answered_after: AtomicUsize,
    /// Every connection taken before the port shut, to close them with it.
    live: Mutex<Vec<TcpStream>>,
}

struct Server {
    url: String,
    line: Arc<Line>,
}

/// A server for one file that goes away once, in the middle of it: every
/// connection is closed and nothing listens on the port for `shut_for`.
/// Then it serves again, on the same port.
fn serve(body: Vec<u8>, shut_after: u64, shut_for: Duration) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let address = listener.local_addr().expect("addr");
    let line = Arc::new(Line {
        body,
        served: AtomicU64::new(0),
        shut_after,
        phase: AtomicUsize::new(SERVING),
        shut_at: AtomicU64::new(u64::MAX),
        shut_ms: AtomicU64::new(0),
        answered_after: AtomicUsize::new(0),
        live: Mutex::new(Vec::new()),
    });
    let server = Server {
        url: format!("http://{address}/file.bin"),
        line: Arc::clone(&line),
    };
    thread::spawn(move || {
        take_until_shut(&listener, &line);
        drop(listener);
        let closed = Instant::now();
        let live = std::mem::take(&mut *line.live.lock().unwrap_or_else(PoisonError::into_inner));
        for stream in live {
            let _ = stream.shutdown(Shutdown::Both);
        }
        thread::sleep(shut_for);
        let listener = open_again(address);
        let shut_ms = u64::try_from(closed.elapsed().as_millis()).unwrap_or(u64::MAX);
        line.shut_ms.store(shut_ms, Ordering::SeqCst);
        line.phase.store(BACK, Ordering::SeqCst);
        for stream in listener.incoming().flatten() {
            let line = Arc::clone(&line);
            thread::spawn(move || answer(stream, &line));
        }
    });
    server
}

/// Take connections until a request shuts the port. The listener is asked
/// without waiting, so that it can be dropped the moment that happens.
fn take_until_shut(listener: &TcpListener, line: &Arc<Line>) {
    listener.set_nonblocking(true).expect("nonblocking");
    while line.phase.load(Ordering::SeqCst) == SERVING {
        match listener.accept() {
            Ok((stream, _)) => {
                // On Windows a connection starts out as its listener is.
                if stream.set_nonblocking(false).is_err() {
                    continue;
                }
                if let Ok(kept) = stream.try_clone() {
                    line.live
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(kept);
                }
                let line = Arc::clone(line);
                thread::spawn(move || answer(stream, &line));
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(_) => {}
        }
    }
}

/// Listen on `address` again. The connections just closed may hold the port
/// for a moment more.
fn open_again(address: SocketAddr) -> TcpListener {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match TcpListener::bind(address) {
            Ok(listener) => return listener,
            Err(error) if Instant::now() >= deadline => panic!("{address}: {error}"),
            Err(_) => thread::sleep(Duration::from_millis(5)),
        }
    }
}

/// The range one request asks for, or `None` once the connection is closed.
fn asked(reader: &mut impl BufRead) -> Option<(u64, u64)> {
    let mut line = String::new();
    if reader.read_line(&mut line).unwrap_or(0) == 0 {
        return None;
    }
    let mut range = None;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).unwrap_or(0) == 0 {
            return None;
        }
        let header = header.trim_end().to_ascii_lowercase();
        if header.is_empty() {
            return range;
        }
        if let Some(value) = header.strip_prefix("range: bytes=") {
            let (start, end) = value.split_once('-').expect("range");
            range = Some((
                start.parse::<u64>().expect("start"),
                end.parse::<u64>().expect("end") + 1,
            ));
        }
    }
}

/// Answer the ranges asked on one connection, until the port shuts.
fn answer(stream: TcpStream, line: &Line) {
    let Ok(read) = stream.try_clone() else { return };
    let mut reader = BufReader::new(read);
    let mut stream = stream;
    while let Some((start, end)) = asked(&mut reader) {
        let served = line.served.load(Ordering::SeqCst);
        if served >= line.shut_after
            && line
                .phase
                .compare_exchange(SERVING, SHUT, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            line.shut_at.store(served, Ordering::SeqCst);
        }
        if line.phase.load(Ordering::SeqCst) == SHUT {
            return;
        }
        // Give the other connections time to overlap.
        thread::sleep(Duration::from_millis(5));
        if line.phase.load(Ordering::SeqCst) == SHUT {
            return;
        }
        let total = line.body.len() as u64;
        let end = end.min(total);
        let head = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\n\
             Accept-Ranges: bytes\r\nContent-Range: bytes {start}-{}/{total}\r\n\r\n",
            end - start,
            end - 1
        );
        let slice = &line.body[start as usize..end as usize];
        if stream.write_all(head.as_bytes()).is_err() || stream.write_all(slice).is_err() {
            return;
        }
        line.served.fetch_add(slice.len() as u64, Ordering::SeqCst);
        if line.phase.load(Ordering::SeqCst) == BACK {
            line.answered_after.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// What a test hears of a [`Gone`] line, and tells it.
#[derive(Clone, Default)]
struct Told {
    /// How many requests were refused.
    refused: Arc<AtomicUsize>,
    /// Set by the test: the line is there again.
    back: Arc<AtomicBool>,
}

/// A file behind a line that goes once `shut_after` bytes are out, for
/// `shut_for` or until the test says it is back: every request is then
/// refused at once, in the words of a closed port.
struct Gone {
    body: Vec<u8>,
    shut_after: u64,
    shut_for: Option<Duration>,
    out: AtomicU64,
    /// When the line went, once it has.
    since: Mutex<Option<Instant>>,
    told: Told,
}

impl Gone {
    fn new(body: &[u8], shut_after: u64, shut_for: Option<Duration>) -> (Self, Told) {
        let told = Told::default();
        let line = Self {
            body: body.to_vec(),
            shut_after,
            shut_for,
            out: AtomicU64::new(0),
            since: Mutex::new(None),
            told: told.clone(),
        };
        (line, told)
    }
}

impl Transport for Gone {
    fn head(&self, _url: &str) -> Result<Head, String> {
        Ok(Head {
            length: Some(self.body.len() as u64),
            ranges: true,
        })
    }

    fn get(
        &self,
        url: &str,
        range: Option<(u64, u64)>,
        sink: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(), String> {
        let gone = {
            let mut since = self.since.lock().unwrap_or_else(PoisonError::into_inner);
            if since.is_none() && self.out.load(Ordering::SeqCst) >= self.shut_after {
                *since = Some(Instant::now());
            }
            since.is_some_and(|since| {
                !self.told.back.load(Ordering::SeqCst)
                    && self.shut_for.is_none_or(|long| since.elapsed() < long)
            })
        };
        if gone {
            self.told.refused.fetch_add(1, Ordering::SeqCst);
            return Err(format!("{url}: io: Connection refused"));
        }
        let (start, end) = range.unwrap_or((0, self.body.len() as u64));
        let bytes = &self.body[start as usize..end as usize];
        self.out.fetch_add(bytes.len() as u64, Ordering::SeqCst);
        sink(bytes);
        Ok(())
    }
}

fn body(length: usize) -> Vec<u8> {
    (0..length).map(|index| (index * 31 % 251) as u8).collect()
}

struct Temp(PathBuf);

impl Temp {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("cutlass-outage-{name}-{}", std::process::id()));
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

/// Start `url` into `temp` over four connections, in pieces of 20 000 bytes.
fn start<T: Transport>(transport: T, url: &str, temp: &Temp, bytes: &[u8]) -> (Fetcher<T>, JobId) {
    let mut fetcher = Fetcher::with(transport, 4, 20_000);
    let id = fetcher
        .start(&Job {
            url: url.to_owned(),
            destination: temp.0.join("file.bin"),
            checksum: Some(Checksum::of(bytes)),
            bytes: Some(bytes.len() as u64),
            priority: Priority::Visible,
        })
        .expect("start");
    (fetcher, id)
}

/// How the transfer ends when nobody touches it.
fn left_alone<D: Downloader>(downloader: &mut D, id: JobId) -> Result<Progress, DownloadError> {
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

#[test]
fn a_port_shut_for_a_second_in_the_middle_of_a_file_does_not_end_the_download() {
    let bytes = body(1_000_000);
    let server = serve(bytes.clone(), 400_000, Duration::from_secs(1));
    let temp = Temp::new("port");
    let (mut fetcher, id) = start(Http::new(), &server.url, &temp, &bytes);
    let ended = left_alone(&mut fetcher, id);
    // The port did shut, with part of the file in and part still to come.
    let shut_at = server.line.shut_at.load(Ordering::SeqCst);
    assert!(
        (400_000..1_000_000).contains(&shut_at),
        "the port shut at {shut_at} bytes"
    );
    assert_eq!(
        ended.expect("the download gave up"),
        Progress::Finished {
            bytes_written: 1_000_000
        }
    );
    let shut_ms = server.line.shut_ms.load(Ordering::SeqCst);
    assert!(shut_ms >= 1_000, "the port was shut for {shut_ms} ms");
    assert!(
        server.line.answered_after.load(Ordering::SeqCst) > 0,
        "nothing was asked once the port was open again"
    );
    assert_eq!(std::fs::read(temp.0.join("file.bin")).expect("read"), bytes);
}

#[test]
fn a_line_that_refuses_at_once_for_a_second_does_not_end_the_download() {
    let bytes = body(1_000_000);
    let (line, told) = Gone::new(&bytes, 400_000, Some(Duration::from_secs(1)));
    let temp = Temp::new("refused");
    let (mut fetcher, id) = start(line, "http://host/file.bin", &temp, &bytes);
    let ended = left_alone(&mut fetcher, id);
    assert!(
        told.refused.load(Ordering::SeqCst) > 0,
        "the line was never gone"
    );
    assert_eq!(
        ended.expect("the download gave up"),
        Progress::Finished {
            bytes_written: 1_000_000
        }
    );
    assert_eq!(std::fs::read(temp.0.join("file.bin")).expect("read"), bytes);
}

#[test]
fn a_pause_is_not_held_up_by_the_wait_between_tries_and_keeps_the_partial() {
    let bytes = body(1_000_000);
    let (line, told) = Gone::new(&bytes, 400_000, None);
    let temp = Temp::new("pause");
    let destination = temp.0.join("file.bin");
    let (mut fetcher, id) = start(line, "http://host/file.bin", &temp, &bytes);
    // Three tries on each of the four connections: all four are now in the
    // wait before the fourth, which is a second long.
    let deadline = Instant::now() + Duration::from_secs(30);
    while told.refused.load(Ordering::SeqCst) < 12 {
        assert!(Instant::now() < deadline, "the line never went");
        assert!(
            matches!(fetcher.progress(id), Ok(Progress::Partial { .. })),
            "the download gave up or ended"
        );
        thread::sleep(Duration::from_millis(1));
    }
    let asked = Instant::now();
    fetcher.pause(id).expect("pause");
    let took = asked.elapsed();
    assert!(took < Duration::from_millis(500), "the pause took {took:?}");
    let Progress::Paused { bytes_written } = fetcher.progress(id).expect("progress") else {
        panic!("not paused");
    };
    assert!(
        (400_000..1_000_000).contains(&bytes_written),
        "{bytes_written}"
    );
    assert!(destination.exists() && piece_map_path(&destination).exists());
    assert_eq!(
        told.refused.load(Ordering::SeqCst),
        12,
        "tried while paused"
    );

    told.back.store(true, Ordering::SeqCst);
    fetcher.resume(id).expect("resume");
    assert_eq!(
        left_alone(&mut fetcher, id).expect("progress"),
        Progress::Finished {
            bytes_written: 1_000_000
        }
    );
    assert_eq!(std::fs::read(&destination).expect("read"), bytes);
}
