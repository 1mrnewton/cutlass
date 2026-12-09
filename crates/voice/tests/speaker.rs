//! Whole text said by the real model, when its files are beside the
//! repository in `local-files/kokoro-82m`. Without them the test says so
//! and passes. With `CUTLASS_VOICE_SAMPLE` set to a folder, the speech is
//! also written there as WAV files to listen to.

use std::path::{Path, PathBuf};
use std::time::Instant;

use cutlass_voice::{RATE, Speaker, VoiceError, catalog, wav};

fn folder() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/kokoro-82m");
    catalog::present(&dir).then_some(dir)
}

#[test]
fn text_becomes_speech_the_same_way_twice() {
    let Some(dir) = folder() else {
        return;
    };
    let mut speaker = Speaker::load(&dir).unwrap();
    let text = "Welcome to Cutlass. On the 3rd of May, 2026, Dr. Smith cut 12 clips in 45 \
                minutes; the timeline held, and the export took $0 and no cloud at all.";
    for voice in ["af_heart", "bm_george"] {
        let started = Instant::now();
        let samples = speaker.say(text, voice, 1.0, &|| false, &|_| {}).unwrap();
        let took = started.elapsed().as_secs_f64();
        let seconds = samples.len() as f64 / f64::from(RATE);
        println!(
            "{voice}: {seconds:.2} s of speech in {took:.2} s (real-time factor {:.3})",
            took / seconds
        );
        // About 30 words: some 8 to 14 seconds at a normal pace.
        assert!((7.0..16.0).contains(&seconds), "{seconds}");
        let peak = samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((0.05..1.0).contains(&peak), "{peak}");
        let again = speaker.say(text, voice, 1.0, &|| false, &|_| {}).unwrap();
        assert_eq!(samples, again);
        if let Ok(out) = std::env::var("CUTLASS_VOICE_SAMPLE") {
            wav::write(
                &Path::new(&out).join(format!("{voice}.wav")),
                &samples,
                RATE,
            )
            .unwrap();
        }
    }
    let faster = speaker
        .say("Faster now, please.", "af_heart", 1.5, &|| false, &|_| {})
        .unwrap();
    let normal = speaker
        .say("Faster now, please.", "af_heart", 1.0, &|| false, &|_| {})
        .unwrap();
    assert!(
        faster.len() < normal.len() * 4 / 5,
        "{} {}",
        faster.len(),
        normal.len()
    );
    assert_eq!(
        speaker.say("  ", "af_heart", 1.0, &|| false, &|_| {}),
        Err(VoiceError::Empty)
    );
    assert_eq!(
        speaker.say(text, "af_heart", 1.0, &|| true, &|_| {}),
        Err(VoiceError::Cancelled)
    );
}
