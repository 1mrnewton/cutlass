//! How many files this process may hold open.
//!
//! macOS starts an app with a soft limit of 256 open files, and most
//! Linux systems with 1024. A timeline holds its clips' files open while
//! it draws them, and a project of compound clips, sound files and proxies
//! can need more than that at once; a file that then does not open is a
//! clip left out. The hard limit is far higher, and a process may raise
//! its own soft limit up to it, so Cutlass asks for more at start.

/// The open files asked for. macOS refuses a soft limit over 10240.
#[cfg(unix)]
const WANTED: u64 = 8192;

/// Raise the soft limit on open files to [`WANTED`], or to the hard limit
/// when that is lower, and return the limit before and after. `None`
/// when it is already that high, or the system refused; the limit is
/// then as it was.
#[cfg(unix)]
pub fn raise() -> Option<(u64, u64)> {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};

    let limit = getrlimit(Resource::Nofile);
    // No soft limit at all is more than enough.
    let soft = limit.current?;
    let wanted = limit.maximum.map_or(WANTED, |hard| hard.min(WANTED));
    if soft >= wanted {
        return None;
    }
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: Some(wanted),
            maximum: limit.maximum,
        },
    )
    .ok()?;
    Some((soft, wanted))
}

/// Windows has no such limit on the files a process opens.
#[cfg(not(unix))]
pub fn raise() -> Option<(u64, u64)> {
    None
}
