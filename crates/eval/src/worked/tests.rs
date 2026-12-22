use cutlass_effects::Matting;

use super::*;

fn photo(side: u32) -> CpuBytes {
    CpuBytes::new(side, side, vec![9; (side * side * 4) as usize]).unwrap()
}

fn cut(photo: &CpuBytes, matte: u8, feather: f64) -> Work {
    let grey = CpuBytes::new(1, 1, vec![matte; 4]).unwrap();
    let matting = Matting {
        feather,
        ..Matting::auto()
    };
    Work {
        photo: photo.clone(),
        retouch: None,
        light: None,
        cut: Some((DecodedFrame::Still(grey), matting)),
    }
}

/// Whether `work` had to be made.
fn made(kept: &WorkedPhotos, work: Work, side: u32) -> bool {
    let mut made = false;
    kept.picture(work, || {
        made = true;
        Some(photo(side))
    })
    .unwrap();
    made
}

#[test]
fn a_picture_is_made_again_only_when_something_it_is_made_from_changes() {
    let kept = WorkedPhotos::default();
    let own = photo(4);
    assert!(made(&kept, cut(&own, 1, 0.0), 4));
    // The same matte read again, in other bytes.
    assert!(!made(&kept, cut(&own, 1, 0.0), 4));
    assert!(made(&kept, cut(&own, 2, 0.0), 4), "another matte");
    assert!(made(&kept, cut(&own, 2, 0.5), 4), "another edge");
    assert!(made(&kept, cut(&photo(4), 2, 0.5), 4), "another photo");
    // The clip and its subject are kept side by side, and no more.
    assert_eq!(kept.len(), 3);
    assert!(!made(&kept, cut(&own, 2, 0.0), 4));
    assert!(!made(&kept, cut(&own, 2, 0.5), 4));
    assert!(made(&kept, cut(&own, 1, 0.0), 4), "the third went");
}

#[test]
fn a_picture_the_last_revision_did_not_draw_goes() {
    let kept = WorkedPhotos::default();
    let (one, two) = (photo(4), photo(4));
    made(&kept, cut(&one, 1, 0.0), 4);
    made(&kept, cut(&two, 1, 0.0), 4);
    kept.next_revision();
    assert!(!made(&kept, cut(&one, 1, 0.0), 4));
    kept.next_revision();
    assert_eq!(kept.len(), 1);
    assert!(!made(&kept, cut(&one, 1, 0.0), 4));
}

#[test]
fn the_pictures_kept_stay_within_their_memory() {
    let kept = WorkedPhotos::default();
    // 16 MB each: seven and their mattes fit in 128 MB.
    let photos: Vec<CpuBytes> = (0..10).map(|_| photo(1)).collect();
    for own in &photos {
        made(&kept, cut(own, 1, 0.0), 2048);
    }
    assert_eq!(kept.len(), 7);
    assert!(!made(&kept, cut(&photos[9], 1, 0.0), 2048));
    assert!(
        made(&kept, cut(&photos[0], 1, 0.0), 2048),
        "the oldest went"
    );
}
