//! One URL into a partial file.
//!
//! `storage` calls this crate. The bytes stay partial until `storage`
//! publishes them. Pause and cancel keep the partial. Discard deletes it.
//! A finished file is published only after the checksum matches, and that
//! publish is `storage`'s step, not this one.

#![forbid(unsafe_code)]

mod bounded;
mod checksum;
mod control;
mod fetch;
mod http;
mod job;
#[cfg(feature = "http")]
mod model;
mod queue;
mod room;
mod turn;
#[cfg(feature = "http")]
mod ureq_http;

pub use checksum::{Checksum, ChecksumError, hash_file};
pub use control::{DownloadError, Downloader, Progress};
pub use fetch::{Fetcher, piece_map_path};
pub use http::{Head, Transport};
pub use job::{Job, JobId, Priority};
#[cfg(feature = "http")]
pub use model::{ModelFile, fetch_model, room_for};
pub use room::{measure_room_with, room_to_work};
pub use turn::{at_work_in, one_at_a_time};
#[cfg(feature = "http")]
pub use ureq_http::{Http, Posted};
