//! A server held to the file's own size: the checksum is looked at only once
//! every byte is in, which is too late for a disk or a memory already full.

use std::sync::Arc;

use crate::{Head, Transport};

/// `transport`, refusing a file that is not `bytes` long, when that is
/// known, and an answer longer than what was asked for.
pub(crate) struct Bounded<T> {
    transport: Arc<T>,
    bytes: Option<u64>,
}

impl<T> Bounded<T> {
    pub(crate) fn new(transport: Arc<T>, bytes: Option<u64>) -> Self {
        Self { transport, bytes }
    }
}

impl<T: Transport> Transport for Bounded<T> {
    fn head(&self, url: &str) -> Result<Head, String> {
        let head = self.transport.head(url)?;
        match (head.length, self.bytes) {
            (Some(length), Some(bytes)) if length != bytes => Err(format!(
                "{url}: the server has {length} bytes, not the file's {bytes}"
            )),
            _ => Ok(head),
        }
    }

    fn get(
        &self,
        url: &str,
        range: Option<(u64, u64)>,
        sink: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(), String> {
        let limit = match range {
            Some((start, end)) => Some(end.saturating_sub(start)),
            None => self.bytes,
        };
        let Some(limit) = limit else {
            return self.transport.get(url, range, sink);
        };
        let mut left = limit;
        let mut over = false;
        self.transport.get(url, range, &mut |chunk| {
            let Some(rest) = left.checked_sub(chunk.len() as u64) else {
                over = true;
                return false;
            };
            left = rest;
            sink(chunk)
        })?;
        if over {
            return Err(format!(
                "{url}: the server sent more than the {limit} bytes asked for"
            ));
        }
        Ok(())
    }
}
