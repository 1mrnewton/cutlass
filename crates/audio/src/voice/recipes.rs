//! What each voice is made of. `a` is the amount, 0 to 1: at 1 the voice
//! is as designed, and every step moves toward leaving the sound alone as
//! it falls.

use super::stages::{
    Biquad, Bleep, Compressor, Crush, Drive, Echo, Glitch, Pan, Pitch, Reverb, Ring, Shape, Stage,
    Tremolo, Vibrato, Whisper,
};

fn pitch(semitones: f64, rate: f64) -> Stage {
    Stage::Pitch(Pitch::new(semitones, rate))
}

fn filter(shape: Shape, hz: f64, rate: f64) -> Stage {
    Stage::Filter(Biquad::new(shape, hz, 0.707, rate))
}

fn filter_q(shape: Shape, hz: f64, q: f64, rate: f64) -> Stage {
    Stage::Filter(Biquad::new(shape, hz, q, rate))
}

/// A corner that slides from `open` (no effect) to `at` as `a` rises,
/// evenly in pitch.
fn slide(open: f64, at: f64, a: f64) -> f64 {
    open * (at / open).powf(a)
}

fn compress(threshold_db: f64, ratio: f64, makeup_db: f64, a: f64, rate: f64) -> Stage {
    Stage::Compressor(Compressor::new(
        threshold_db * a,
        1.0 + (ratio - 1.0) * a,
        makeup_db * a,
        rate,
    ))
}

fn room(seconds: f64, damp: f64, pre_ms: f64, mix: f64, a: f64, rate: f64) -> Stage {
    Stage::Reverb(Reverb::new(seconds, damp, pre_ms, mix * a, rate))
}

fn gain_db(db: f64) -> Stage {
    Stage::Gain(10_f64.powf(db / 20.0))
}

/// The steps of the voice `id` at amount `a`, or `None` for an id this
/// build does not know.
pub(super) fn recipe(id: &str, a: f64, rate: f64) -> Option<Vec<Stage>> {
    let open = rate * 0.45;
    let stages = match id {
        // Filters.
        "deep" => vec![pitch(-4.0 * a, rate)],
        "high" => vec![pitch(4.0 * a, rate)],
        "echo" => vec![Stage::Echo(Echo::new(0.3, 0.45, 0.55 * a, rate))],
        "bass_boost" => vec![
            gain_db(-3.0 * a),
            filter(Shape::LowShelf(10.0 * a), 140.0, rate),
            Stage::Drive(Drive::new(1.2, a)),
        ],
        "full_voice" => vec![
            filter(Shape::LowShelf(4.0 * a), 220.0, rate),
            filter_q(Shape::Peak(2.0 * a), 3_000.0, 1.0, rate),
            compress(-20.0, 3.0, 6.0, a, rate),
        ],
        "studio" => vec![
            filter(Shape::Highpass, slide(10.0, 80.0, a), rate),
            filter_q(Shape::Peak(-2.0 * a), 350.0, 1.2, rate),
            filter_q(Shape::Peak(3.0 * a), 4_000.0, 0.9, rate),
            compress(-22.0, 3.5, 7.0, a, rate),
            room(0.35, 0.5, 5.0, 0.12, a, rate),
        ],
        "radio" => vec![
            filter(Shape::Highpass, slide(10.0, 500.0, a), rate),
            filter(Shape::Lowpass, slide(open, 4_500.0, a), rate),
            compress(-24.0, 6.0, 9.0, a, rate),
            Stage::Drive(Drive::new(2.0, 0.6 * a)),
        ],
        "phone" => vec![
            filter_q(Shape::Highpass, slide(10.0, 340.0, a), 1.0, rate),
            filter_q(Shape::Lowpass, slide(open, 3_400.0, a), 1.0, rate),
            filter_q(Shape::Peak(4.0 * a), 1_800.0, 1.4, rate),
            Stage::Drive(Drive::new(2.5, 0.5 * a)),
            Stage::Crush(Crush::new(16 - (6.0 * a) as u32, 1)),
        ],
        "megaphone" => vec![
            filter_q(Shape::Highpass, slide(10.0, 600.0, a), 1.0, rate),
            filter_q(Shape::Lowpass, slide(open, 3_000.0, a), 1.0, rate),
            filter_q(Shape::Peak(8.0 * a), 1_500.0, 2.0, rate),
            Stage::Drive(Drive::new(5.0, a)),
            gain_db(-4.0 * a),
            room(0.25, 0.3, 0.0, 0.1, a, rate),
        ],
        "hall" => vec![room(1.8, 0.35, 20.0, 0.45, a, rate)],
        "church" => vec![room(3.4, 0.25, 35.0, 0.6, a, rate)],
        "underwater" => vec![
            filter_q(Shape::Lowpass, slide(open, 450.0, a), 1.5, rate),
            Stage::Vibrato(Vibrato::new(1.3, 4.0 * a, rate)),
            room(1.0, 0.7, 10.0, 0.35, a, rate),
        ],
        "whisper" => vec![
            Stage::Whisper(Whisper::new(a, rate)),
            filter(Shape::Highpass, slide(10.0, 250.0, a), rate),
        ],
        "robot" => vec![
            Stage::Ring(Ring::new(60.0, 0.7 * a, rate)),
            Stage::Echo(Echo::new(0.012, 0.6, 0.6 * a, rate)),
            Stage::Crush(Crush::new(16 - (6.0 * a) as u32, 1)),
        ],
        "glitch" => vec![Stage::Glitch(Glitch::new(a, rate))],
        "low_battery" => vec![
            pitch(-2.0 * a, rate),
            Stage::Vibrato(Vibrato::new(0.7, 6.0 * a, rate)),
            filter(Shape::Lowpass, slide(open, 3_000.0, a), rate),
            Stage::Tremolo(Tremolo::new(2.2, 0.5 * a, rate)),
            Stage::Crush(Crush::new(16 - (7.0 * a) as u32, 1 + (2.0 * a) as u64)),
        ],
        "left_ear" => vec![Stage::Pan(Pan::new(1.0, 1.0 - a))],
        "right_ear" => vec![Stage::Pan(Pan::new(1.0 - a, 1.0))],
        "no_bass" => vec![filter_q(Shape::Highpass, slide(10.0, 320.0, a), 0.9, rate)],
        "crisp" => vec![
            filter(Shape::Highpass, slide(10.0, 100.0, a), rate),
            filter(Shape::HighShelf(7.0 * a), 5_000.0, rate),
            filter_q(Shape::Peak(2.0 * a), 2_500.0, 1.0, rate),
        ],
        "bleep" => vec![Stage::Bleep(Bleep::new(a, rate))],
        // Characters.
        "chipmunk" => vec![
            pitch(8.0 * a, rate),
            filter(Shape::Highpass, slide(10.0, 180.0, a), rate),
        ],
        "giant" => vec![
            pitch(-7.0 * a, rate),
            gain_db(-3.0 * a),
            filter(Shape::LowShelf(4.0 * a), 160.0, rate),
            room(1.2, 0.5, 15.0, 0.25, a, rate),
        ],
        "elf" => vec![
            pitch(5.0 * a, rate),
            filter(Shape::HighShelf(4.0 * a), 6_000.0, rate),
            room(1.4, 0.2, 10.0, 0.2, a, rate),
        ],
        "robot_character" => vec![
            pitch(-2.0 * a, rate),
            Stage::Echo(Echo::new(0.008, 0.7, 0.5 * a, rate)),
            gain_db(-3.0 * a),
            Stage::Ring(Ring::new(90.0, 0.5 * a, rate)),
            filter(Shape::Lowpass, slide(open, 5_000.0, a), rate),
        ],
        "alien" => vec![
            pitch(3.0 * a, rate),
            Stage::Vibrato(Vibrato::new(5.5, 1.2 * a, rate)),
            Stage::Ring(Ring::new(420.0, 0.45 * a, rate)),
            room(0.8, 0.3, 0.0, 0.2, a, rate),
        ],
        "monster" => vec![
            pitch(-9.0 * a, rate),
            filter(Shape::LowShelf(6.0 * a), 120.0, rate),
            Stage::Drive(Drive::new(3.0, 0.7 * a)),
            gain_db(-5.0 * a),
            room(0.9, 0.5, 10.0, 0.2, a, rate),
        ],
        "announcer" => vec![
            filter(Shape::Highpass, slide(10.0, 70.0, a), rate),
            filter(Shape::LowShelf(3.0 * a), 180.0, rate),
            filter_q(Shape::Peak(4.0 * a), 3_500.0, 0.9, rate),
            compress(-24.0, 5.0, 9.0, a, rate),
            room(0.9, 0.4, 25.0, 0.15, a, rate),
        ],
        "narrator" => vec![
            pitch(-1.5 * a, rate),
            filter(Shape::LowShelf(3.0 * a), 200.0, rate),
            filter_q(Shape::Peak(-2.0 * a), 2_500.0, 1.0, rate),
            compress(-20.0, 3.0, 5.0, a, rate),
        ],
        "child" => vec![
            pitch(5.0 * a, rate),
            filter(Shape::Highpass, slide(10.0, 220.0, a), rate),
            filter(Shape::HighShelf(2.0 * a), 4_000.0, rate),
        ],
        "elder" => vec![
            pitch(-a, rate),
            Stage::Vibrato(Vibrato::new(6.0, 0.6 * a, rate)),
            Stage::Tremolo(Tremolo::new(6.0, 0.25 * a, rate)),
            filter(Shape::Lowpass, slide(open, 6_000.0, a), rate),
        ],
        "villain" => vec![
            pitch(-5.0 * a, rate),
            Stage::Drive(Drive::new(2.0, 0.5 * a)),
            filter(Shape::LowShelf(3.0 * a), 150.0, rate),
            room(2.2, 0.4, 30.0, 0.3, a, rate),
        ],
        "ghost" => vec![
            pitch(2.0 * a, rate),
            Stage::Whisper(Whisper::new(0.5 * a, rate)),
            Stage::Vibrato(Vibrato::new(0.9, 3.0 * a, rate)),
            room(3.8, 0.3, 40.0, 0.7, a, rate),
        ],
        "doll" => vec![
            pitch(6.0 * a, rate),
            filter_q(Shape::Highpass, slide(10.0, 700.0, a), 0.9, rate),
            filter_q(Shape::Peak(5.0 * a), 2_800.0, 1.5, rate),
            compress(-22.0, 4.0, 6.0, a, rate),
        ],
        "kitten" => vec![
            pitch(10.0 * a, rate),
            filter(Shape::Highpass, slide(10.0, 400.0, a), rate),
        ],
        _ => return None,
    };
    Some(stages)
}
