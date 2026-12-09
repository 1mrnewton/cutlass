//! Whether a phone has the memory Text to speech takes.
//!
//! Loaded, the voice model holds about 1.1 GB, and saying one sentence
//! takes a few hundred megabytes more (measured on a Mac, 8 Dec 2026). A
//! phone with less than 6 GB of memory is closed by the system before
//! that, so the tool says so there instead of offering the download.

/// The least memory, in bytes, a phone's system must report. Phones sold
/// with 6 GB report a little under it, since some is kept from the
/// system, and phones sold with 4 GB report under 4 GB; so the line is
/// drawn between them, at 5 GB.
pub const PHONE_MEMORY: u64 = 5 * 1024 * 1024 * 1024;

/// What a phone with too little memory is told.
pub const TOO_LITTLE: &str = "This phone does not have enough memory for Text to speech. It \
                              needs a phone with 6 GB of memory or more.";

/// Whether a phone whose system reports `total` bytes of memory can run
/// the voice model.
#[must_use]
pub const fn phone_fits(total: u64) -> bool {
    total >= PHONE_MEMORY
}

/// Why a phone with `total` bytes of memory is not offered Text to
/// speech, or `None` when it has enough.
#[must_use]
pub const fn phone_refusal(total: u64) -> Option<&'static str> {
    if phone_fits(total) {
        None
    } else {
        Some(TOO_LITTLE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    #[test]
    fn phones_under_six_gigabytes_are_told_plainly_and_the_rest_are_not() {
        // What phones sold with 3, 4, 6, 8 and 12 GB report, about.
        for (total, fits) in [
            (2_900_000_000, false),
            (3_800_000_000, false),
            (4 * 1024 * 1024 * 1024, false),
            (5_600_000_000, true),
            (6 * GB, true),
            (7_500_000_000, true),
            (12 * GB, true),
        ] {
            assert_eq!(phone_fits(total), fits, "{total}");
            assert_eq!(phone_refusal(total).is_none(), fits, "{total}");
        }
        assert!(!phone_fits(0));
        assert!(!phone_fits(PHONE_MEMORY - 1) && phone_fits(PHONE_MEMORY));
        let told = phone_refusal(0).unwrap();
        assert!(told.contains("not have enough memory") && told.contains("6 GB"));
    }
}
