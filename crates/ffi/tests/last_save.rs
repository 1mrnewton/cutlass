//! The last save of a project has no save after it to answer its failure,
//! so the log must have it. A process of its own: the log is one for all.

use std::fs;

use cutlass_ffi::{PhoneHost, start_log};
use cutlass_model::Micros;

#[test]
fn a_last_save_that_fails_is_in_the_log_and_is_answered_when_settled() {
    let temp = std::env::temp_dir().join(format!("cutlass-last-save-{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp);
    let (project, bundle, cache) = (
        temp.join("project"),
        temp.join("bundle"),
        temp.join("cache"),
    );
    fs::create_dir_all(&bundle).unwrap();
    let log = start_log(&temp.join("logs")).unwrap();
    let mut host = PhoneHost::create(&project, "D", &bundle, &cache, 0).unwrap();
    host.add_adjustment(Micros(0)).unwrap();
    host.save_soon().unwrap();
    host.settle().unwrap();
    assert!(!fs::read_to_string(&log).unwrap().contains("save: "));

    // A file where the folder was cannot be written into, as a full disk
    // cannot be written to.
    let aside = temp.join("aside");
    fs::rename(&project, &aside).unwrap();
    fs::write(&project, b"in the way").unwrap();
    host.add_adjustment(Micros(0)).unwrap();
    host.save_soon().unwrap();
    let error = host.settle().unwrap_err().to_string();
    assert!(host.settle().is_ok(), "a failure is told once");
    let count = |log: &str| log.matches("save: ").count();
    let logged = fs::read_to_string(&log).unwrap();
    assert!(count(&logged) == 1 && logged.contains(&error), "{logged}");

    // Let go of without settling, it is in the log all the same.
    host.add_adjustment(Micros(0)).unwrap();
    host.save_soon().unwrap();
    drop(host);
    assert_eq!(count(&fs::read_to_string(&log).unwrap()), 2);
    let _ = fs::remove_dir_all(&temp);
}
