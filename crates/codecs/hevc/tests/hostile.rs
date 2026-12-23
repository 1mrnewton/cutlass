//! Streams that hung the decoder's row threads. Each must come back from
//! every call, whatever it answers.
//!
//! `wavefront-slices.hevc` is one 64x320 picture of FFmpeg's `testsrc2` from
//! libx265 with 16x16 CTBs, wavefronts and four slices, and
//! `wavefront-broken-row.hevc` one of 416x240 with one slice and one bit of
//! its data flipped. `far-long-term.hevc` was built by hand, its slice
//! data random bytes.

// Test-only code, so the helpers may unwrap and panic like the tests.
#[cfg(test)]
mod hostile {
    use std::sync::mpsc;
    use std::time::Duration;

    use cutlass_decode::{CodecError, CodecId, CodecParams, Packet};
    use cutlass_hevc::HevcDecoder;

    const WAVEFRONT: &[u8] = include_bytes!("fixtures/wavefront-slices.hevc");
    const WIDTH: usize = 64;

    /// The NAL units of an Annex B stream, each with its start code.
    fn nals(data: &[u8]) -> Vec<Vec<u8>> {
        let starts: Vec<usize> = (0..data.len())
            .filter(|&i| data[i..].starts_with(&[0, 0, 1]))
            .collect();
        starts
            .iter()
            .enumerate()
            .map(|(n, &start)| {
                let end = starts.get(n + 1).copied().unwrap_or(data.len());
                [&[0], &data[start..end]].concat()
            })
            .collect()
    }

    fn is_slice(nal: &[u8]) -> bool {
        (nal[4] >> 1) & 0x3f < 32
    }

    /// Every picture's samples and every error of `packets`, decoded with
    /// `threads`, or with `split` pictures at once and threads for rows.
    fn decode(
        packets: &[Vec<u8>],
        threads: usize,
        split: Option<(usize, usize)>,
    ) -> (Vec<Vec<u8>>, Vec<CodecError>) {
        let params = CodecParams::video(CodecId::Hevc, 0, 0);
        let mut decoder = HevcDecoder::open_with_threads(&params, threads).expect("open");
        if let Some((frames, rows)) = split {
            decoder.set_threads(frames, rows);
        }
        let (mut pictures, mut errors) = (Vec::new(), Vec::new());
        for (n, data) in packets.iter().enumerate() {
            match decoder.push_pictures(&Packet::video(data.clone(), n as i64, 1, 30, n == 0)) {
                Ok(out) => pictures.extend(out),
                Err(error) => errors.push(error),
            }
        }
        loop {
            match decoder.drain_pictures() {
                Ok(out) if out.is_empty() => break,
                Ok(out) => pictures.extend(out),
                Err(error) => errors.push(error),
            }
        }
        let bytes = |p: cutlass_hevc::HevcPicture| p.picture.into_cpu().expect("samples");
        (pictures.into_iter().map(bytes).collect(), errors)
    }

    /// `work`'s answer; a failure when it has none after a minute, as a
    /// decoder whose threads wait for each other never answers.
    fn in_time<T: Send + 'static>(what: &str, work: impl FnOnce() -> T + Send + 'static) -> T {
        let (done, wait) = mpsc::channel();
        std::thread::spawn(move || done.send(work()));
        match wait.recv_timeout(Duration::from_secs(60)) {
            Ok(answer) => answer,
            Err(_) => panic!("{what}: the decoder never came back"),
        }
    }

    #[test]
    fn a_lost_slice_of_a_wavefront_picture_leaves_the_others() {
        let units = nals(WAVEFRONT);
        let slices: Vec<usize> = (0..units.len()).filter(|&n| is_slice(&units[n])).collect();
        assert_eq!(slices.len(), 4);
        let (whole, errors) = decode(&[WAVEFRONT.to_vec()], 1, None);
        assert_eq!((whole.len(), errors), (1, Vec::new()));
        // Each slice is five CTB rows: 80 lines. The luma lines next to a
        // lost slice may differ, as deblocking has nothing to filter there.
        let lines = |picture: &[u8], slice: usize| -> Vec<u8> {
            picture[(slice * 80 + 8) * WIDTH..(slice * 80 + 72) * WIDTH].to_vec()
        };
        for (lost, &at) in slices.iter().enumerate().skip(1) {
            let mut data = units.clone();
            data.remove(at);
            let data = data.concat();
            for (threads, split) in [(1, None), (16, None), (1, Some((1, 2))), (1, Some((2, 4)))] {
                let packet = data.clone();
                let what = format!("slice {lost}, {threads} threads, {split:?}");
                let (pictures, errors) = in_time(&what, move || decode(&[packet], threads, split));
                assert_eq!((pictures.len(), errors), (1, Vec::new()), "{what}");
                for slice in (0..4).filter(|&s| s != lost) {
                    assert!(
                        lines(&pictures[0], slice) == lines(&whole[0], slice),
                        "{what}: slice {slice}"
                    );
                }
            }
        }
    }

    #[test]
    fn rows_after_a_broken_wavefront_row_do_not_block_the_filters() {
        // The rows take turns with few buffers, so a row that took one too
        // early blocked the filters only when the threads met: within 120
        // decodes in every run seen.
        let packet = include_bytes!("fixtures/wavefront-broken-row.hevc").to_vec();
        in_time("broken row", move || {
            for _ in 0..1000 {
                let (pictures, errors) = decode(std::slice::from_ref(&packet), 1, Some((1, 4)));
                assert!(pictures.is_empty());
                assert!(
                    matches!(errors[..], [CodecError::Malformed { .. }]),
                    "{errors:?}"
                );
            }
        });
    }

    #[test]
    fn slices_out_of_order_are_malformed() {
        let mut units = nals(WAVEFRONT);
        let last = units.len() - 1;
        units.swap(last - 1, last);
        let data = units.concat();
        for split in [None, Some((1, 2))] {
            let packet = data.clone();
            let (pictures, errors) = in_time("swapped", move || decode(&[packet], 1, split));
            assert!(pictures.is_empty(), "{split:?}");
            assert!(
                matches!(errors[..], [CodecError::Malformed { .. }]),
                "{split:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn a_long_term_picture_further_off_than_32_bits_does_not_overflow() {
        // Each picture is its own packet, with the parameter sets again.
        let mut packets: Vec<Vec<u8>> = Vec::new();
        for nal in nals(include_bytes!("fixtures/far-long-term.hevc")) {
            if (nal[4] >> 1) & 0x3f == 33 {
                packets.push(Vec::new());
            }
            packets
                .last_mut()
                .expect("a parameter set first")
                .extend(nal);
        }
        assert_eq!(packets.len(), 7);
        let (_, errors) = decode(&packets, 2, None);
        // What a panic in a picture's job is reported as.
        for error in errors {
            assert!(
                !matches!(error, CodecError::Malformed { what, .. } if what == "picture decode stopped"),
                "{error:?}"
            );
        }
    }
}
