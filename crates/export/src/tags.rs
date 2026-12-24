//! What a movie says about its own colour.
//!
//! Every frame export encodes is composed as BT.709 at standard dynamic
//! range, whatever the draft's `color_space`: the engine converts each
//! source to that first, and the canvas is 8-bit RGBA. The encoders turn it
//! into limited-range Y′CbCr with the BT.709 matrix. A file that does not
//! say so leaves a player to guess, and some guess BT.601.

use cutlass_codec::access::{ColorPrimaries, ColorRange, MatrixCoefficients, Transfer};
use cutlass_codec::{CodecId, StreamColor};
use cutlass_encode::CodecParams;

/// Whether `codec` codes the canvas as limited-range BT.709 Y′CbCr.
///
/// A JPEG frame is full-range BT.601, which its own format fixes, and GIF
/// and WebP pictures are RGB. Those are left untagged.
fn is_bt709(codec: CodecId) -> bool {
    use CodecId::{Av1, H264, Hevc, Mpeg2, Mpeg4, Prores, Vp8, Vp9};
    matches!(
        codec,
        H264 | Hevc | Av1 | Vp8 | Vp9 | Prores | Mpeg2 | Mpeg4
    )
}

/// Ask the encoder `params` opens to name the canvas's colour in its
/// bitstream.
pub(crate) fn tag_encoder(params: &mut CodecParams) {
    if is_bt709(params.codec) {
        params.primaries = ColorPrimaries::Bt709;
        params.transfer = Transfer::Bt709;
        params.matrix = MatrixCoefficients::Bt709;
        params.range = ColorRange::Limited;
    }
}

/// The colour the container states for a track of `codec`.
pub(crate) fn track_color(codec: CodecId) -> StreamColor {
    if !is_bt709(codec) {
        return StreamColor::default();
    }
    StreamColor {
        primaries: Some(ColorPrimaries::Bt709.cicp()),
        transfer: Some(Transfer::Bt709.cicp()),
        matrix: Some(MatrixCoefficients::Bt709.cicp()),
        range: ColorRange::Limited,
        ..StreamColor::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_track_and_the_encoder_state_the_same_colour() {
        for codec in [CodecId::H264, CodecId::Hevc, CodecId::Prores, CodecId::Vp8] {
            let mut params = CodecParams::video(codec, 16, 16);
            tag_encoder(&mut params);
            let color = track_color(codec);
            assert_eq!(color.primaries, Some(params.primaries.cicp()));
            assert_eq!(color.transfer, Some(params.transfer.cicp()));
            assert_eq!(color.matrix, Some(params.matrix.cicp()));
            assert_eq!(color.range, params.range);
            assert_eq!(params.range, ColorRange::Limited);
        }
    }

    #[test]
    fn pictures_that_are_not_bt709_are_not_tagged() {
        for codec in [CodecId::Mjpeg, CodecId::Gif, CodecId::Webp] {
            let mut params = CodecParams::video(codec, 16, 16);
            tag_encoder(&mut params);
            assert_eq!(params, CodecParams::video(codec, 16, 16));
            assert!(track_color(codec).is_empty());
        }
    }
}
