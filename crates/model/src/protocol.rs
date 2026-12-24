//! The protocol a draft is written in.
//!
//! A draft's `new_version` names it as `major.minor.patch`. The store
//! orders its upgrade tasks by it and refuses one newer than this build;
//! an edit that puts a whole draft inside another checks it the same way,
//! so nothing is saved that the next open would refuse.

use std::fmt;

/// `major.minor.patch`, compared as those three numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Protocol {
    major: u32,
    minor: u32,
    patch: u32,
}

/// Why a `new_version` is not a protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    Empty,
    Invalid,
}

impl Protocol {
    /// The protocol this build reads and writes.
    pub const BUILD: Self = Self {
        major: 189,
        minor: 0,
        patch: 0,
    };

    pub fn parse(text: &str) -> Result<Self, ProtocolError> {
        if text.is_empty() {
            return Err(ProtocolError::Empty);
        }
        let parts: Vec<&str> = text.split('.').collect();
        let [major, minor, patch] = parts.as_slice() else {
            return Err(ProtocolError::Invalid);
        };
        Ok(Self {
            major: numeric(major)?,
            minor: numeric(minor)?,
            patch: numeric(patch)?,
        })
    }
}

impl fmt::Display for Protocol {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn numeric(part: &str) -> Result<u32, ProtocolError> {
    if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(ProtocolError::Invalid);
    }
    part.parse().map_err(|_| ProtocolError::Invalid)
}

#[cfg(test)]
mod tests {
    use super::{Protocol, ProtocolError};
    use crate::Draft;

    #[test]
    fn a_new_draft_is_written_in_this_builds_protocol() {
        assert_eq!(Protocol::BUILD.to_string(), "189.0.0");
        assert_eq!(
            Protocol::parse(&Draft::empty("D").new_version),
            Ok(Protocol::BUILD)
        );
    }

    #[test]
    fn three_numbers_read_and_anything_else_does_not() {
        let read = |text: &str| Protocol::parse(text).ok();
        assert!(read("75.0.0") < read("189.0.0"));
        assert!(read("9.200.0") < read("10.0.0"));
        assert!(read("189.0.1") > Some(Protocol::BUILD));
        assert_eq!(Protocol::parse(""), Err(ProtocolError::Empty));
        for text in [
            "189",
            "189.0",
            "189.0.0.0",
            "189.0.0-beta",
            "a.b.c",
            "1..2",
            "-1.0.0",
            " 189.0.0",
            "99999999999.0.0",
        ] {
            assert_eq!(Protocol::parse(text), Err(ProtocolError::Invalid), "{text}");
        }
    }
}
