//! Fill channel: a sound heard in one ear played in both.

use cutlass_codec::access::{ChannelLayout, Pcm};

use crate::Error;
use crate::buffer::{Built, Input};

/// The side whose sound fills both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ear {
    Left,
    Right,
}

/// `pcm` with the `from` channel copied into both sides, sample for
/// sample, in its own format. Only a stereo buffer changes: a mono one is
/// already in both ears, and a wider one is folded to stereo first by the
/// caller.
///
/// # Errors
///
/// The buffer errors of a bad `pcm`.
pub fn fill_channel(pcm: &Pcm, from: Ear) -> Result<Pcm, Error> {
    let input = Input::open(pcm)?;
    if pcm.layout != ChannelLayout::stereo() {
        return Ok(pcm.clone());
    }
    let side = match from {
        Ear::Left => 0,
        Ear::Right => 1,
    };
    let mut out = Built::new(input.format, pcm.samples, 2)?;
    for frame in 0..input.frames {
        out.push_copied(&input, frame, side);
        out.push_copied(&input, frame, side);
    }
    out.pack(pcm.rate, pcm.layout.clone())
}

#[cfg(test)]
mod tests {
    use cutlass_codec::access::{ChannelLayout, Pcm};

    use super::{Ear, fill_channel};

    #[test]
    fn one_side_plays_in_both_and_mono_or_surround_stays() {
        let stereo =
            Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![0.5, 0.0, -0.25, 0.0]).unwrap();
        let left = fill_channel(&stereo, Ear::Left).unwrap();
        assert_eq!(left.as_f32(), Some(&[0.5, 0.5, -0.25, -0.25][..]));
        let right = fill_channel(&stereo, Ear::Right).unwrap();
        assert_eq!(right.as_f32(), Some(&[0.0, 0.0, 0.0, 0.0][..]));
        assert_eq!(right.layout, ChannelLayout::stereo());

        let whole =
            Pcm::from_i16(8_000, ChannelLayout::stereo(), vec![7, -3, i16::MIN, 1]).unwrap();
        let filled = fill_channel(&whole, Ear::Right).unwrap();
        assert_eq!(filled.as_i16(), Some(&[-3, -3, 1, 1][..]));

        let mono = Pcm::from_f32(48_000, ChannelLayout::mono(), vec![0.1, 0.2]).unwrap();
        assert_eq!(fill_channel(&mono, Ear::Left).unwrap(), mono);
        let empty = Pcm::from_f32(48_000, ChannelLayout::stereo(), Vec::new()).unwrap();
        assert_eq!(fill_channel(&empty, Ear::Left).unwrap().samples, 0);
        let bad = Pcm::from_f32(48_000, ChannelLayout::stereo(), vec![f32::NAN, 0.0]).unwrap();
        assert_eq!(fill_channel(&bad, Ear::Left), Err(crate::Error::NonFinite));
    }
}
