//! Whether a download fits on the disk.
//!
//! Only model downloads ask, and they need the `http` feature.
#![cfg_attr(not(feature = "http"), allow(dead_code))]

use std::path::Path;
use std::sync::OnceLock;

/// The bytes free for the user's files on the disk that holds a folder.
type FreeRoom = fn(&Path) -> Option<u64>;

static FREE_ROOM: OnceLock<FreeRoom> = OnceLock::new();

/// The most to leave free beside a download, for the projects saved after
/// it and for a model that is unpacked beside its archive.
const SPARE: u64 = 1_000_000_000;

/// Have model downloads ask `free` how much room there is before they
/// start. Without it none is refused. Only the first call counts.
pub fn measure_room_with(free: FreeRoom) {
    let _ = FREE_ROOM.set(free);
}

/// The bytes free on the disk of `folder`, when a shell gave the means to
/// tell.
pub(crate) fn free_in(folder: &Path) -> Option<u64> {
    FREE_ROOM.get().and_then(|free| free(folder))
}

/// Whether `bytes` more can be written on the disk of `folder`: work that
/// a model's folder needs for a while, such as packing it. Yes where no
/// shell gave the means to tell ([`measure_room_with`]).
#[must_use]
pub fn room_to_work(folder: &Path, bytes: u64) -> bool {
    free_in(folder).is_none_or(|free| free >= bytes)
}

/// Why `missing` more bytes should not be fetched onto a disk with `free`
/// bytes left; `None` when they fit. A download leaves as much again free as
/// it takes, or [`SPARE`] when it is larger than that. Asked once for all
/// of a model's files together, before the first: asked of each file, a
/// model of several was let in and then refused part way.
pub(crate) fn refusal(missing: u64, free: u64) -> Option<String> {
    short(missing, missing.saturating_add(missing.min(SPARE)), free)
}

/// Why one file with `missing` bytes to come cannot be written at all with
/// `free` bytes left; `None` when it can. No room to spare is asked here:
/// the model's files were asked about together before the first of them.
pub(crate) fn refusal_of_file(missing: u64, free: u64) -> Option<String> {
    short(missing, missing, free)
}

fn short(missing: u64, needed: u64, free: u64) -> Option<String> {
    (missing > 0 && free < needed).then(|| {
        format!(
            "there is not enough free space: the download needs {} and {} is free",
            size(needed.div_ceil(1_000_000)),
            size(free / 1_000_000)
        )
    })
}

/// What a folder or file that could not be made says: plainly, when the
/// disk was already full.
pub(crate) fn unmade(error: &std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::StorageFull {
        NONE_LEFT.to_owned()
    } else {
        error.to_string()
    }
}

/// What a download that found the disk full before it began says.
pub(crate) const NONE_LEFT: &str = "the device has no free space left";

/// What a download that met a full disk says.
pub(crate) const FULL: &str =
    "the device ran out of free space, so what had been downloaded was removed";

fn size(megabytes: u64) -> String {
    if megabytes < 1000 {
        format!("{megabytes} MB")
    } else {
        // Hundredths, so what is needed and what is free read apart.
        format!("{}.{:02} GB", megabytes / 1000, megabytes % 1000 / 10)
    }
}

#[cfg(test)]
mod tests {
    use super::{refusal, refusal_of_file, unmade};

    #[test]
    fn a_download_needs_its_own_size_and_some_to_spare() {
        // Parakeet, on a phone with 2.3 GB left.
        assert_eq!(
            refusal(2_474_055_680, 2_300_000_000).as_deref(),
            Some("there is not enough free space: the download needs 3.47 GB and 2.30 GB is free")
        );
        assert!(refusal(2_474_055_680, 3_474_055_679).is_some());
        assert_eq!(refusal(2_474_055_680, 3_474_055_680), None);
        assert!(refusal(10_000_000, 19_999_999).is_some());
        assert_eq!(refusal(10_000_000, 20_000_000), None);
        // Nothing is left to fetch.
        assert_eq!(refusal(0, 0), None);
        assert!(refusal(u64::MAX, u64::MAX - 1).is_some());
    }

    #[test]
    fn a_file_of_a_model_already_let_in_needs_only_its_own_size() {
        // Whisper's Core ML weights, after its 1.6 GB of other files came
        // in on a phone that had the room for all of them.
        assert_eq!(refusal_of_file(1_273_974_400, 2_273_974_399), None);
        assert_eq!(refusal_of_file(1_273_974_400, 1_273_974_400), None);
        assert_eq!(
            refusal_of_file(1_273_974_400, 1_273_974_399).as_deref(),
            Some("there is not enough free space: the download needs 1.27 GB and 1.27 GB is free")
        );
        assert_eq!(refusal_of_file(0, 0), None);
    }

    #[test]
    fn a_full_disk_is_named_plainly_and_other_failures_keep_their_words() {
        let full = std::io::Error::from(std::io::ErrorKind::StorageFull);
        assert_eq!(unmade(&full), "the device has no free space left");
        let denied = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        assert_eq!(unmade(&denied), denied.to_string());
    }
}
