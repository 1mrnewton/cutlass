//! Where recordings sit against a first one, by their sound, and how long
//! finding out took.
//!
//! ```text
//! cargo run --release -p cutlass-speech --example match_sound -- \
//!     REFERENCE OTHER...
//! ```
//!
//! It opens MP4, MOV and M4A with AAC or PCM, and WAV. Each line is the
//! other file, then its start after the reference in milliseconds, the
//! drift, the overlap, the confidence and the time to match, or why there
//! is no match. Run it under `/usr/bin/time -l` for the peak memory.

#![allow(clippy::print_stdout)]

use std::fs::File;
use std::path::Path;
use std::time::Instant;

use cutlass_audio::{Recording, match_sound};
use cutlass_codec::ContainerId;
use cutlass_container::{Demux, OpenError, ProbeResult};
use cutlass_engine::ReaderFactory;
use cutlass_model::TimeRange;
use cutlass_speech::{MediaSource, hear_recording};

fn main() -> Result<(), String> {
    let mut files = std::env::args().skip(1);
    let reference = files.next().ok_or("give a reference and other files")?;
    let mut readers = ReaderFactory::new();
    readers.register_container(probe_isobmff, open_isobmff);
    readers.register_container(cutlass_riff::probe, open_wav);
    cutlass_aac::register_decoders(readers.decoders_mut());
    cutlass_pcm::register_decoders(readers.decoders_mut());

    let lead = hear(&readers, &reference)?;
    for other in files {
        let heard = hear(&readers, &other)?;
        let started = Instant::now();
        let found = match_sound(&lead, &heard, &|| false);
        let took = started.elapsed().as_secs_f64();
        let name = Path::new(&other).file_name().unwrap_or_default().display();
        match found {
            Ok(found) => println!(
                "{name}\t{:.3} ms\t{:.1} ppm\t{:.1} s shared\t{:.2} sure\t{took:.3} s",
                found.lag as f64 / 1_000.0,
                found.drift_ppm,
                found.overlap as f64 / 1.0e6,
                found.confidence,
            ),
            Err(why) => println!("{name}\t{why}\t{took:.3} s"),
        }
    }
    Ok(())
}

fn hear(readers: &ReaderFactory, path: &str) -> Result<Recording, String> {
    let started = Instant::now();
    let info = readers
        .probe(Path::new(path))
        .map_err(|error| format!("{path}: {error:?}"))?;
    let length = info.duration.map_or(0, |length| length.0);
    let heard = hear_recording(
        &mut MediaSource::new(readers, path),
        &TimeRange::new(0, length),
        &|| false,
    )
    .ok_or_else(|| format!("{path}: its sound cannot be read"))?;
    println!(
        "heard {:.1} s of {path} in {:.3} s",
        heard.micros() as f64 / 1.0e6,
        started.elapsed().as_secs_f64()
    );
    Ok(heard)
}

fn probe_isobmff(header: &[u8]) -> ProbeResult {
    if header.get(4..8) == Some(b"ftyp") {
        ProbeResult::Accept {
            family: ContainerId::Isobmff,
            examined: 8,
        }
    } else {
        ProbeResult::Refuse { examined: 8 }
    }
}

fn source(error: &std::io::Error) -> OpenError {
    OpenError::Source {
        message: error.to_string(),
    }
}

fn open_isobmff(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| source(&error))?;
    Ok(Box::new(cutlass_isobmff::IsoBmffFile::open(file)?))
}

fn open_wav(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| source(&error))?;
    let length = file.metadata().map_err(|error| source(&error))?.len();
    Ok(Box::new(cutlass_riff::WavDemux::open(file, length)?))
}
