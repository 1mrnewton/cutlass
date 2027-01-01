//! Platform encoder initialization can take hundreds of milliseconds.
//! Check each codec once per desktop view. Actual exports still open
//! their encoder with the requested size, format and quality.

use cutlass_decode::CodecId;
use std::sync::{Arc, OnceLock};

pub(super) const PICTURE: [CodecId; 9] = [
    CodecId::H264,
    CodecId::Hevc,
    CodecId::Av1,
    CodecId::Mpeg4,
    CodecId::Vp8,
    CodecId::Vp9,
    CodecId::Mpeg2,
    CodecId::Prores,
    CodecId::Mjpeg,
];

pub(super) struct Availability(Arc<[OnceLock<bool>; PICTURE.len()]>);

impl Availability {
    pub(super) fn start(
        ctx: egui::Context,
        probe: impl Fn(CodecId) -> bool + Send + 'static,
    ) -> Self {
        let cache = Self(Arc::new(std::array::from_fn(|_| OnceLock::new())));
        let results = Arc::clone(&cache.0);
        // Open one encoder at a time so probes never compete with one
        // another for a limited number of hardware sessions.
        let task = std::thread::Builder::new().spawn(move || {
            for (cell, codec) in results.iter().zip(PICTURE) {
                if Arc::strong_count(&results) == 1 {
                    break;
                }
                let _ = cell.set(probe(codec));
                ctx.request_repaint();
            }
        });
        if task.is_err() {
            // Keep choices usable if the worker cannot start. The real
            // export reports unsupported parameters before writing.
            for cell in cache.0.iter() {
                let _ = cell.set(true);
            }
        }
        cache
    }

    pub(super) fn get(&self, codec: CodecId) -> Option<bool> {
        let index = PICTURE.iter().position(|&id| id == codec)?;
        self.0[index].get().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_codec_checks_never_block_paint_or_repeat_on_repaint() {
        let (send, receive) = std::sync::mpsc::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let cache = Availability::start(egui::Context::default(), move |codec| {
            send.send(codec).unwrap();
            if codec == CodecId::H264 {
                wait.recv().unwrap();
            }
            codec == CodecId::H264
        });
        assert_eq!(cache.get(CodecId::H264), None);
        release.send(()).unwrap();
        assert_eq!(receive.iter().collect::<Vec<_>>(), PICTURE);
        for _ in 0..10 {
            assert_eq!(cache.get(CodecId::H264), Some(true));
            assert_eq!(cache.get(CodecId::Hevc), Some(false));
        }
    }
}
