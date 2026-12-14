use super::*;

/// A 10 by 10 matte keeping the pixels `keep` says, at full strength.
fn matte(keep: impl Fn(usize, usize) -> bool) -> Vec<u8> {
    (0..10)
        .flat_map(|y| (0..10).map(move |x| (x, y)))
        .map(|(x, y)| if keep(x, y) { 255 } else { 0 })
        .collect()
}

fn person() -> Vec<u8> {
    matte(|x, y| (3..7).contains(&x) && y >= 2)
}

#[test]
fn a_frame_both_models_cut_alike_is_people() {
    assert_eq!(route_of(&[(person(), person())]), Route::People);
}

#[test]
fn a_subject_the_person_finder_misses_goes_to_the_subject_model() {
    // The subject model keeps a car beside the person as well.
    let car = matte(|x, y| (3..10).contains(&x) && y >= 2);
    assert_eq!(route_of(&[(person(), car)]), Route::Subject);
}

#[test]
fn what_only_the_person_finder_keeps_is_not_taken_for_people() {
    // A flock the subject model sees no subject in.
    let nothing = matte(|_, _| false);
    assert_eq!(route_of(&[(person(), nothing)]), Route::Subject);
}

#[test]
fn one_frame_of_something_else_sends_the_whole_clip_to_the_subject_model() {
    let dog = matte(|x, y| x < 3 && y >= 6);
    let samples = vec![(person(), person()), (person(), dog), (person(), person())];
    assert_eq!(route_of(&samples), Route::Subject);
}

#[test]
fn empty_frames_say_nothing_and_a_clip_of_only_them_takes_the_subject_model() {
    let nothing = matte(|_, _| false);
    assert_eq!(
        route_of(&[(nothing.clone(), nothing.clone())]),
        Route::Subject
    );
    assert_eq!(
        route_of(&[(nothing.clone(), nothing), (person(), person())]),
        Route::People
    );
    assert_eq!(route_of(&[]), Route::Subject);
}

#[test]
fn steepening_cuts_the_haze_and_keeps_the_body() {
    let mut alpha = vec![0, 40, 76, 90, 128, 166, 179, 220, 255];
    steepen(&mut alpha);
    assert_eq!(alpha[..3], [0, 0, 0]);
    assert!(alpha[3] > 0 && alpha[3] < 128);
    assert!((126..=130).contains(&alpha[4]));
    assert!(alpha[5] > 128 && alpha[5] < 255);
    assert_eq!(alpha[6..], [255, 255, 255]);
}

#[test]
fn samples_cover_the_clip_about_every_two_seconds_up_to_a_limit() {
    let at = |seconds: f64, count: usize| -> Vec<i64> {
        (0..count)
            .map(|k| (seconds * 1e6 * k as f64 / (count - 1).max(1) as f64) as i64)
            .collect()
    };
    assert_eq!(sample_frames(&[], 8), Vec::<usize>::new());
    assert_eq!(sample_frames(&[0], 8), vec![0]);
    // A one-second clip: its first and last frames.
    assert_eq!(sample_frames(&at(1.0, 30), 8), vec![0, 29]);
    // Six seconds: first, last and two between.
    assert_eq!(sample_frames(&at(6.0, 181), 8), vec![0, 60, 120, 180]);
    // A minute is capped and spread evenly.
    let long = sample_frames(&at(60.0, 1801), 8);
    assert_eq!(long.len(), 8);
    assert_eq!((long[0], long[7]), (0, 1800));
    // A phone's three.
    assert_eq!(sample_frames(&at(60.0, 1801), 3), vec![0, 900, 1800]);
}
