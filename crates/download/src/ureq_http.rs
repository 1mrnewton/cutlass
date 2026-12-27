//! `Http`: the [`Transport`] over `ureq`.

use std::io::Read;
use std::time::Duration;

use crate::{Head, Transport};

/// HTTP and HTTPS over `ureq`; rustls checks certificates against the
/// Mozilla roots `ureq` carries.
pub struct Http {
    agent: ureq::Agent,
}

/// How long a server may send nothing before a download gives up on it.
const SILENCE: Duration = Duration::from_secs(30);

impl Http {
    /// A client that gives up on a server that sends nothing for 30
    /// seconds. A body may take as long as it needs while bytes keep
    /// coming, so a slow line still finishes its file.
    #[must_use]
    pub fn new() -> Self {
        Self::quiet_for(SILENCE)
    }

    /// A client that gives up after `silence` with no bytes, with no limit
    /// on the whole body: the limit `ureq` calls `timeout_recv_body` is a
    /// budget for the whole body, which a slow line cannot meet.
    fn quiet_for(silence: Duration) -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_per_read(Some(silence))
            .timeout_recv_body(None)
            .timeout_recv_response(Some(silence))
            .http_status_as_error(false)
            .build();
        Self {
            agent: config.into(),
        }
    }
}

/// What a POST answered: the status, the headers in lower case, and the
/// body as text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Posted {
    /// The HTTP status.
    pub status: u16,
    /// Each header's name, in lower case, and its value.
    pub headers: Vec<(String, String)>,
    /// The body, read to the end.
    pub body: String,
}

impl Posted {
    /// The first header named `name`, which is matched in lower case.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        let name = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| value.as_str())
    }
}

impl Http {
    /// A client that waits up to `reply` for an answer and its body, for a
    /// server that thinks before it answers, such as a language model.
    #[must_use]
    pub fn patient(reply: Duration) -> Self {
        let config = ureq::Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_recv_body(Some(reply))
            .timeout_recv_response(Some(reply))
            .http_status_as_error(false)
            .build();
        Self {
            agent: config.into(),
        }
    }

    /// POST `body` to `url` with `headers`. Any status is an answer; only a
    /// failure to reach the server or to read its body is an error. The
    /// error names the site alone and never a header or the rest of the
    /// address, as any of them may carry a key.
    pub fn post(&self, url: &str, headers: &[(&str, &str)], body: &str) -> Result<Posted, String> {
        let mut request = self.agent.post(url);
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let mut response = request
            .send(body)
            .map_err(|error| format!("{}: {error}", site(url)))?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                Some((
                    name.as_str().to_ascii_lowercase(),
                    value.to_str().ok()?.to_owned(),
                ))
            })
            .collect();
        let body = response
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_string()
            .map_err(|error| format!("{}: {error}", site(url)))?;
        Ok(Posted {
            status,
            headers,
            body,
        })
    }
}

impl Default for Http {
    fn default() -> Self {
        Self::new()
    }
}

/// `url`'s scheme and host, without a user name, path or query.
fn site(url: &str) -> String {
    let (scheme, rest) = url.split_once("://").unwrap_or(("", url));
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = authority.rsplit('@').next().unwrap_or_default();
    if scheme.is_empty() {
        host.to_owned()
    } else {
        format!("{scheme}://{host}")
    }
}

/// `bytes 0-0/1234` → 1234.
fn total_from_content_range(value: &str) -> Option<u64> {
    value.rsplit_once('/')?.1.trim().parse().ok()
}

/// `bytes 100-199/1234` → 100.
fn start_from_content_range(value: &str) -> Option<u64> {
    let span = value.trim().strip_prefix("bytes")?.trim();
    span.split_once('-')?.0.trim().parse().ok()
}

/// What one probe told, and whether the server says it serves ranges though
/// it answered this one with the whole file.
struct Probe {
    head: Head,
    claims_ranges: bool,
}

impl Http {
    /// Ask for the first byte of `url`. A one-byte range rather than HEAD:
    /// some hosts answer HEAD differently from GET, and the range answer
    /// shows both things.
    fn probe(&self, url: &str) -> Result<Probe, String> {
        let response = self
            .agent
            .get(url)
            .header("Range", "bytes=0-0")
            .call()
            .map_err(|error| format!("{url}: {error}"))?;
        let status = response.status().as_u16();
        let header = |name: &str| {
            response
                .headers()
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        match status {
            206 => Ok(Probe {
                head: Head {
                    length: header("content-range")
                        .as_deref()
                        .and_then(total_from_content_range),
                    ranges: true,
                },
                claims_ranges: true,
            }),
            200 => Ok(Probe {
                head: Head {
                    length: header("content-length").and_then(|value| value.trim().parse().ok()),
                    ranges: false,
                },
                claims_ranges: header("accept-ranges")
                    .is_some_and(|value| value.trim().eq_ignore_ascii_case("bytes")),
            }),
            _ => Err(format!("{url}: the server answered {status}")),
        }
    }
}

impl Transport for Http {
    /// A cache in front of a server may answer the first range asked of a
    /// file it has not seen with the whole file, and the next ones as asked
    /// (Cutlass's own does, seen 24 Dec 2026). A server that says it serves
    /// ranges is so asked once more, as without them nothing is kept of a
    /// download that stops.
    fn head(&self, url: &str) -> Result<Head, String> {
        let first = self.probe(url)?;
        if first.head.ranges || !first.claims_ranges {
            return Ok(first.head);
        }
        Ok(self.probe(url)?.head)
    }

    fn get(
        &self,
        url: &str,
        range: Option<(u64, u64)>,
        sink: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(), String> {
        let mut request = self.agent.get(url);
        if let Some((start, end)) = range {
            if end <= start {
                return Ok(());
            }
            request = request.header("Range", format!("bytes={start}-{}", end - 1));
        }
        let mut response = request.call().map_err(|error| format!("{url}: {error}"))?;
        let status = response.status().as_u16();
        let expected = if range.is_some() { 206 } else { 200 };
        if status != expected {
            return Err(format!("{url}: the server answered {status}"));
        }
        if let Some((start, _)) = range {
            let served = response
                .headers()
                .get("content-range")
                .and_then(|value| value.to_str().ok())
                .and_then(start_from_content_range);
            if served != Some(start) {
                return Err(format!("{url}: the server sent a different range"));
            }
        }
        let mut reader = response.body_mut().with_config().limit(u64::MAX).reader();
        let mut buffer = vec![0u8; 64 * 1024];
        loop {
            let read = reader
                .read(&mut buffer)
                .map_err(|error| format!("{url}: {error}"))?;
            if read == 0 {
                return Ok(());
            }
            if !sink(&buffer[..read]) {
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    use super::{Http, site, start_from_content_range, total_from_content_range};
    use crate::Transport;

    #[test]
    fn content_range_gives_the_start_and_the_total() {
        assert_eq!(total_from_content_range("bytes 0-0/1234"), Some(1234));
        assert_eq!(total_from_content_range("bytes 0-0/*"), None);
        assert_eq!(start_from_content_range("bytes 100-199/1234"), Some(100));
        assert_eq!(start_from_content_range("items 1-2/3"), None);
    }

    #[test]
    fn a_failed_post_names_the_site_and_no_key() {
        assert_eq!(
            site("https://me:pw@a.example:8/x/KEY?k=KEY#KEY"),
            "https://a.example:8"
        );
        assert_eq!(site("https://a.example?k=KEY"), "https://a.example");
        // Port 1 on this machine refuses the connection.
        let error = Http::new()
            .post(
                "http://127.0.0.1:1/KEY/mcp?api_key=KEY",
                &[("X-Key", "KEY")],
                "{}",
            )
            .unwrap_err();
        assert!(error.starts_with("http://127.0.0.1:1: "), "{error}");
        assert!(!error.contains("KEY"), "{error}");
    }

    /// A loopback server that answers one GET with `parts`, waiting `gap`
    /// before each part after the first.
    fn slow_server(parts: Vec<Vec<u8>>, gap: Duration) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let address = listener.local_addr().expect("address");
        thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut request = [0u8; 2048];
            let _ = stream.read(&mut request);
            let length: usize = parts.iter().map(Vec::len).sum();
            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n");
            let _ = stream.write_all(head.as_bytes());
            for (index, part) in parts.iter().enumerate() {
                if index > 0 {
                    thread::sleep(gap);
                }
                if stream
                    .write_all(part)
                    .and_then(|()| stream.flush())
                    .is_err()
                {
                    return;
                }
            }
        });
        format!("http://{address}/file")
    }

    #[test]
    fn a_slow_body_finishes_while_bytes_keep_coming() {
        // Eight parts 250 ms apart take 1.75 s, far over the 600 ms of
        // silence allowed, but no gap is near it.
        let parts: Vec<Vec<u8>> = (0..8u8).map(|part| vec![part; 100]).collect();
        let url = slow_server(parts.clone(), Duration::from_millis(250));
        let mut got = Vec::new();
        let result = Http::quiet_for(Duration::from_millis(600)).get(&url, None, &mut |chunk| {
            got.extend_from_slice(chunk);
            true
        });
        assert_eq!(result, Ok(()));
        assert_eq!(got, parts.concat());
    }

    #[test]
    fn a_server_that_goes_silent_is_given_up_on() {
        let parts = vec![vec![1u8; 100], vec![2u8; 100]];
        let url = slow_server(parts, Duration::from_secs(5));
        let mut got = Vec::new();
        let result = Http::quiet_for(Duration::from_millis(300)).get(&url, None, &mut |chunk| {
            got.extend_from_slice(chunk);
            true
        });
        let error = result.expect_err("a silent server is an error");
        assert!(error.contains("timeout"), "{error}");
        assert_eq!(got, vec![1u8; 100], "what came before the silence");
    }
}
