//! How much memory the phone has, as its kernel reports it.

/// The phone's memory in bytes: `MemTotal` in `/proc/meminfo`, the number
/// `ActivityManager` gives an app as `totalMem`. `None` where there is no
/// such file, as off Android on a Mac.
#[must_use]
pub fn total_memory() -> Option<u64> {
    total_in(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

/// `MemTotal` out of `meminfo`, in bytes. The kernel writes it in kB, which
/// are 1024 bytes each.
fn total_in(meminfo: &str) -> Option<u64> {
    let line = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?;
    let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024).filter(|bytes| *bytes > 0)
}

#[cfg(test)]
mod tests {
    use super::total_in;

    #[test]
    fn the_total_is_read_in_bytes_and_anything_else_is_nothing() {
        let phone = "MemTotal:        2531992 kB\nMemFree:          120000 kB\n";
        assert_eq!(total_in(phone), Some(2_531_992 * 1024));
        for odd in [
            "",
            "MemFree: 12 kB",
            "MemTotal:",
            "MemTotal: many kB",
            "MemTotal: -1 kB",
            "MemTotal: 0 kB",
            "MemTotal: 12",
            "MemTotal: 18446744073709551615 kB",
        ] {
            assert_eq!(total_in(odd), None, "{odd:?}");
        }
    }

    #[cfg(target_os = "android")]
    #[test]
    fn a_phone_says_how_much_memory_it_has() {
        let total = super::total_memory().expect("a phone has /proc/meminfo");
        assert!(total > 512 << 20, "{total}");
    }
}
