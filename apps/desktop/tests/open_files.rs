//! The limit on open files, in a process of its own: lowering it here
//! would starve the tests beside it anywhere else.

#![cfg(all(test, unix))]

use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};

#[test]
fn a_start_with_few_open_files_allowed_is_given_more() {
    let before = getrlimit(Resource::Nofile);
    // As launchd starts an app on macOS.
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: Some(256),
            maximum: before.maximum,
        },
    )
    .expect("a process may lower its own soft limit");
    let hard = before.maximum.unwrap_or(u64::MAX);
    if hard <= 256 {
        // Nothing to raise it to on this machine.
        assert_eq!(cutlass::open_files::raise(), None);
        return;
    }
    let wanted = hard.min(8192);
    assert_eq!(cutlass::open_files::raise(), Some((256, wanted)));
    let after = getrlimit(Resource::Nofile);
    assert_eq!(after.current, Some(wanted));
    assert_eq!(
        after.maximum, before.maximum,
        "the hard limit is not touched"
    );
    // More than 256 files now open at once.
    let held: Vec<std::fs::File> = (0..300)
        .map(|_| std::fs::File::open(env!("CARGO_MANIFEST_DIR")).expect("one more file"))
        .collect();
    assert_eq!(held.len(), 300);
    // Asked again, there is nothing more to do.
    assert_eq!(cutlass::open_files::raise(), None);
}
