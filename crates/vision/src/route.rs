//! Remove BG's routing: which model cuts a clip out.
//!
//! Auto removal's own model, BiRefNet_lite, finds any subject, and takes
//! about 170 ms a 1080p frame on an M5 Pro and 860 ms on an iPhone 16 Pro
//! Max. PP-HumanSeg finds people in 8 and 17. Most clips cut out are of
//! people, so a clip whose subject is only people is cut by the person
//! finder ([`People`]) and every other by the subject model.
//!
//! The person finder cannot be asked alone: with no person in the frame
//! it still keeps what looks most like one, a flock of sheep or the
//! bystanders behind a helicopter, and is as sure of it. So [`route_clip`]
//! reads a few frames across the stretch with both and asks whether they
//! keep the same pixels ([`route_of`]). Any frame where they differ sends
//! the clip to the subject model: slower, never wrong in kind. One route
//! is taken for the whole clip, so its edge does not change partway.

use cutlass_eval::{MatteAsk, ReaderFactory};

use crate::matte_job::{open_frames, read_rgb};
use crate::{EnhanceJobError, HumanSeg, Image, Matte, Matter, VisionError};

/// The person finder's mattes, as Remove BG keeps them: its soft edge made
/// firmer ([`steepen`]).
pub const PEOPLE_MODEL: &str = cutlass_eval::MATTE_PEOPLE_MODEL;

/// Below this share kept, a matte is taken as soft background and cut.
const FIRM_LOW: f32 = 0.3;
/// Above this share kept, a matte is taken as kept whole.
const FIRM_HIGH: f32 = 0.7;

/// How much the two models must agree on a frame, as the share of the
/// pixels either keeps that both keep, for it to be a frame of people.
/// On 20 portraits from half-body to full-length it was 0.89 to 0.99; on
/// a heron the person finder also kept, 0.75; on a woman holding a card,
/// 0.86.
pub const AGREE: f64 = 0.85;

/// The least share of a frame a model must keep for the frame to have a
/// subject at all.
const SOME: f64 = 0.005;

/// The most frames read to route a clip, on a computer.
pub const ROUTE_SAMPLES: usize = 8;

/// One frame read to route a clip for every this many microseconds of it.
const SAMPLE_EVERY: i64 = 2_000_000;

/// The model that cuts a clip out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Only people: the person finder.
    People,
    /// Anything else, or not sure: the subject model.
    Subject,
}

/// PP-HumanSeg as Remove BG cuts with it: its matte's soft ramp made
/// steeper, so the grey haze it leaves beside hair goes. On 20 portraits
/// at 720 a side this took its difference from BiRefNet_lite from 0.0187
/// to 0.0133 a pixel (a guided filter against the frame made it 0.0210).
pub struct People {
    finder: HumanSeg,
}

impl People {
    #[must_use]
    pub fn new(finder: HumanSeg) -> Self {
        Self { finder }
    }
}

impl Matter for People {
    fn id(&self) -> &str {
        PEOPLE_MODEL
    }

    fn matte(&mut self, image: &Image<'_>) -> Result<Matte, VisionError> {
        let mut matte = self.finder.matte(image)?;
        steepen(&mut matte.alpha);
        Ok(matte)
    }
}

/// Make a soft matte firmer: what is kept below [`FIRM_LOW`] goes, above
/// [`FIRM_HIGH`] stays whole, and the ramp between is stretched over the
/// whole range.
pub fn steepen(alpha: &mut [u8]) {
    let low = FIRM_LOW * 255.0;
    let span = (FIRM_HIGH - FIRM_LOW) * 255.0;
    for value in alpha {
        let firm = ((f32::from(*value) - low) / span).clamp(0.0, 1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            *value = (firm * 255.0).round() as u8;
        }
    }
}

/// What one frame says: people, something else, or nothing either model
/// keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Says {
    People,
    Other,
    Nothing,
}

/// What a frame says from the person finder's matte and the subject
/// model's, both the frame's size.
fn says(people: &[u8], subject: &[u8]) -> Says {
    let half = 128;
    let (mut either, mut both, mut kept_people, mut kept_subject) = (0_usize, 0, 0, 0);
    for (p, s) in people.iter().zip(subject) {
        let (p, s) = (*p >= half, *s >= half);
        kept_people += usize::from(p);
        kept_subject += usize::from(s);
        either += usize::from(p || s);
        both += usize::from(p && s);
    }
    #[allow(clippy::cast_precision_loss)]
    let share = |kept: usize| kept as f64 / people.len().max(1) as f64;
    if share(kept_people) < SOME && share(kept_subject) < SOME {
        return Says::Nothing;
    }
    if share(kept_subject) < SOME {
        // The person finder keeps something the subject model sees no
        // subject in: a flock, a crowd far off. Not sure: the subject model.
        return Says::Other;
    }
    #[allow(clippy::cast_precision_loss)]
    let agree = both as f64 / either as f64;
    if agree >= AGREE {
        Says::People
    } else {
        Says::Other
    }
}

/// The route for a clip from each sampled frame's two mattes, the person
/// finder's first: people when at least one frame is of people and none is
/// of anything else.
#[must_use]
pub fn route_of(samples: &[(Vec<u8>, Vec<u8>)]) -> Route {
    let mut people = false;
    for (by_people, by_subject) in samples {
        match says(by_people, by_subject) {
            Says::Other => return Route::Subject,
            Says::People => people = true,
            Says::Nothing => {}
        }
    }
    if people {
        Route::People
    } else {
        Route::Subject
    }
}

/// Which of `count` frames, at `times` (microseconds), to read to route a
/// clip: the first, the last and about one every two seconds between, at
/// most `most`, spread evenly.
#[must_use]
pub fn sample_frames(times: &[i64], most: usize) -> Vec<usize> {
    let count = times.len();
    if count == 0 || most == 0 {
        return Vec::new();
    }
    let span = times[count - 1].saturating_sub(times[0]).max(0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let wanted = ((span / SAMPLE_EVERY) as usize + 1).max(2);
    let n = wanted.min(most).min(count);
    if n == 1 {
        return vec![0];
    }
    let mut picked: Vec<usize> = (0..n).map(|i| i * (count - 1) / (n - 1)).collect();
    picked.dedup();
    picked
}

/// The route for `ask`'s clip: up to `most` of its frames read by the
/// person finder (`people`) and the subject model (`subject`), compared
/// with [`route_of`]. `progress` hears the share read and stops it by
/// answering `false`.
///
/// # Errors
///
/// Why a frame could not be read or matted, or that it was stopped.
pub fn route_clip(
    readers: &ReaderFactory,
    people: &mut dyn Matter,
    subject: &mut dyn Matter,
    ask: &MatteAsk,
    most: usize,
    progress: &mut dyn FnMut(f32) -> bool,
) -> Result<Route, EnhanceJobError> {
    let (mut frames, stretch) = open_frames(readers, ask)?;
    let times: Vec<i64> = stretch.times.iter().map(|time| time.0).collect();
    let picked = sample_frames(&times, most);
    let mut samples = Vec::with_capacity(picked.len());
    #[allow(clippy::cast_precision_loss)]
    let total = picked.len().max(1) as f32;
    for (done, k) in picked.into_iter().enumerate() {
        let (rgb, width, height) = read_rgb(&mut frames, k)?;
        let image = Image {
            width,
            height,
            rgb: &rgb,
        };
        let by_people = people.matte(&image).map_err(EnhanceJobError::Vision)?;
        let by_subject = subject.matte(&image).map_err(EnhanceJobError::Vision)?;
        samples.push((by_people.alpha, by_subject.alpha));
        #[allow(clippy::cast_precision_loss)]
        if !progress((done + 1) as f32 / total) {
            return Err(EnhanceJobError::Stopped);
        }
        // One frame that is not people settles it.
        if says_other(&samples) {
            return Ok(Route::Subject);
        }
    }
    Ok(route_of(&samples))
}

/// Whether some frame of `samples` is of something other than people.
fn says_other(samples: &[(Vec<u8>, Vec<u8>)]) -> bool {
    samples
        .iter()
        .any(|(by_people, by_subject)| says(by_people, by_subject) == Says::Other)
}

#[cfg(test)]
mod tests;
