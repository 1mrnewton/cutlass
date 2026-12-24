//! Whether a download fits on the disk.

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

/// Why `missing` more bytes should not be fetched onto a disk with `free`
/// bytes left; `None` when they fit. A download leaves as much again free as
/// it takes, or [`SPARE`] when it is larger than that.
pub(crate) fn refusal(missing: u64, free: u64) -> Option<String> {
    let needed = missing.saturating_add(missing.min(SPARE));
    (missing > 0 && free < needed).then(|| {
        format!(
            "there is not enough free space: the download needs {} and {} is free",
            size(needed.div_ceil(1_000_000)),
            size(free / 1_000_000)
        )
    })
}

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
    use super::refusal;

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
}
