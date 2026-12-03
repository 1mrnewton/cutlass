use super::*;

/// An 8-bit 4:2:0 picture, every luma sample `y` and chroma `cb`, `cr`.
fn yuv(width: usize, height: usize, y: u8, cb: u8, cr: u8) -> Vec<u8> {
    let chroma = width.div_ceil(2) * height.div_ceil(2);
    let mut bytes = vec![y; width * height];
    bytes.extend(std::iter::repeat_n(cb, chroma));
    bytes.extend(std::iter::repeat_n(cr, chroma));
    bytes
}

#[test]
fn a_frame_is_shrunk_a_whole_number_of_times_to_at_least_the_read_side() {
    assert_eq!(step(255), 1);
    assert_eq!(step(511), 1);
    assert_eq!(step(720), 2);
    assert_eq!(step(1080), 4);
    assert_eq!(step(2160), 8);
    let (w, h, rgb) = from_yuv420(
        (1920, 1080),
        &yuv(1920, 1080, 16, 128, 128),
        Matrix::Bt709,
        false,
    )
    .unwrap();
    assert_eq!((w, h), (480, 270));
    assert_eq!(rgb.len(), 480 * 270 * 3);
    let (w, h, _) = from_yuv420(
        (720, 1280),
        &yuv(720, 1280, 16, 128, 128),
        Matrix::Bt709,
        false,
    )
    .unwrap();
    assert_eq!((w, h), (360, 640));
}

#[test]
fn studio_and_full_swing_greys_and_a_red_come_out_as_rgb() {
    let read = |y, cb, cr, full| {
        from_yuv420((4, 4), &yuv(4, 4, y, cb, cr), Matrix::Bt709, full)
            .unwrap()
            .2[..3]
            .to_vec()
    };
    assert_eq!(read(16, 128, 128, false), [0, 0, 0]);
    assert_eq!(read(235, 128, 128, false), [255, 255, 255]);
    assert_eq!(read(255, 128, 128, true), [255, 255, 255]);
    assert_eq!(read(128, 128, 128, true), [128, 128, 128]);
    // BT.709 studio-swing pure red, to within the 8-bit rounding of its
    // samples.
    let red = read(63, 102, 240, false);
    assert!(red[0] == 255 && red[1] <= 1 && red[2] <= 1, "{red:?}");
    // Too few bytes for the size is refused.
    assert!(from_yuv420((4, 4), &[0; 20], Matrix::Bt709, false).is_none());
}

#[test]
fn an_rgba_picture_drops_its_alpha_and_is_shrunk_the_same() {
    let rgba: Vec<u8> = (0..600 * 300)
        .flat_map(|i| [(i % 600 / 3) as u8, 7, 9, 128])
        .collect();
    let picture = CpuBytes::new(600, 300, rgba).unwrap();
    let (w, h, rgb) = from_rgba(&picture).unwrap();
    assert_eq!((w, h), (600, 300));
    assert_eq!(&rgb[..6], &[0, 7, 9, 0, 7, 9]);
    let big = CpuBytes::new(1100, 600, vec![255; 1100 * 600 * 4]).unwrap();
    assert_eq!(from_rgba(&big).unwrap().0, 550);
}
