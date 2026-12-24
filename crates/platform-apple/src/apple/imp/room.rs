//! The free space on a disk, as the system counts it for the user's files.

use std::path::Path;

use objc2::rc::autoreleasepool;
use objc2_foundation::{
    NSArray, NSNumber, NSURL, NSURLVolumeAvailableCapacityForImportantUsageKey,
    NSURLVolumeAvailableCapacityKey,
};

/// The bytes free for something the user asked for on the disk that holds
/// `folder`, which must exist: with what the system would clear to make
/// room, such as other apps' caches, which a plain count leaves out. `None`
/// when the system does not say.
#[must_use]
pub fn free_room(folder: &Path) -> Option<u64> {
    autoreleasepool(|_| {
        let url = NSURL::from_directory_path(folder)?;
        // SAFETY: both are Foundation's constant strings, never written.
        let (wanted, plain) = unsafe {
            (
                NSURLVolumeAvailableCapacityForImportantUsageKey,
                NSURLVolumeAvailableCapacityKey,
            )
        };
        let values = url
            .resourceValuesForKeys_error(&NSArray::from_slice(&[wanted, plain]))
            .ok()?;
        // A disk that is not the system's own answers 0 for the first.
        [wanted, plain]
            .iter()
            .filter_map(|key| values.objectForKey(key))
            .filter_map(|value| value.downcast::<NSNumber>().ok())
            .filter_map(|value| u64::try_from(value.longLongValue()).ok())
            .max()
    })
}

#[cfg(test)]
mod tests {
    use super::free_room;

    #[test]
    fn the_disk_says_how_much_is_free_and_a_missing_folder_does_not() {
        let free = free_room(&std::env::temp_dir()).expect("a count");
        assert!(free > 0);
        assert_eq!(free_room(std::path::Path::new("/no/such/folder")), None);
    }
}
