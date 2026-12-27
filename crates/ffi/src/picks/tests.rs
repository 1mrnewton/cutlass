use std::path::Path;

use cutlass_effects::MattingMode;
use cutlass_storage::Home;

use super::*;
use crate::tests::{Roots, Temp, fixture, still};

fn home(temp: &Temp) -> Home {
    Home::at(temp.path.join("home")).unwrap()
}

#[test]
fn a_photo_takes_remove_bg_and_a_text_does_not() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    let state = host.matting_of(&photo).unwrap();
    assert_eq!(state.mode, None);
    assert!(!state.made);
    // On a phone AI remove is for photos.
    let removal = host.removal_of(&photo).unwrap();
    assert!(!removal.on && !removal.made);
    assert!(host.matting_of(&SegmentId::new("gone")).is_none());

    // No model on this phone: Auto removal is refused and nothing changes.
    let before = host.revision();
    assert!(host.set_auto_removal(&home, &photo, true).is_err());
    assert_eq!(host.revision(), before);
    // An edge needs Remove BG first.
    assert!(host.set_matting_edge(&photo, 0.5, 0.5).is_err());
    // Turning off what is off changes nothing.
    assert!(
        host.set_auto_removal(&home, &photo, false)
            .unwrap()
            .is_none()
    );
    assert_eq!(host.revision(), before);
}

#[test]
fn with_its_model_here_auto_removal_lands_in_one_step_and_asks_for_its_matte() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    // A stand-in file: the job is only made here, not run.
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    // A photo is cut by the desktop's model, never the person finder.
    let dir = home.models().join(PickModel::People.folder());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(cutlass_vision::HUMANSEG_WEIGHTS), b"x").unwrap();
    assert!(host.set_auto_removal(&home, &photo, true).is_err());
    assert!(host.matting_of(&photo).unwrap().mode.is_none());
    assert!(!pick_models_ready(
        &home,
        PhonePickFeature::AutoRemovalPhoto
    ));
    let dir = home.models().join(PickModel::Auto.folder());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(cutlass_vision::MATTING_WEIGHTS), b"x").unwrap();
    assert!(pick_models_ready(&home, PhonePickFeature::AutoRemovalPhoto));
    let job = host.set_auto_removal(&home, &photo, true).unwrap();
    assert!(job.is_some_and(|job| !job.removes()));
    let state = host.matting_of(&photo).unwrap();
    assert_eq!(state.mode, Some(MattingMode::Auto));
    assert!(!state.made);
    host.set_matting_edge(&photo, 2.0, 0.25).unwrap();
    let state = host.matting_of(&photo).unwrap();
    assert_eq!((state.feather, state.clean_up), (1.0, 0.25));
    // A model that does not load fails with a reason and makes nothing.
    let job = host.matte_job(&home, &photo).unwrap().unwrap();
    let error = job
        .run(Compute::Cpu, &mut || {}, &mut |_| true)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("background could not be removed"),
        "{error}"
    );
    host.undo().unwrap();
    host.undo().unwrap();
    assert_eq!(host.matting_of(&photo).unwrap().mode, None);
}

#[test]
fn taps_and_strokes_become_one_pick_and_take_the_selection_off() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    let models = home.models();
    for model in [PickModel::Follow, PickModel::Inpaint] {
        let dir = models.join(model.folder());
        std::fs::create_dir_all(&dir).unwrap();
        for file in model.loads() {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }
    let id = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    let canvas = cutlass_editor::canvas_size(host.draft());
    let middle = PhoneTap {
        x: canvas.0 / 2.0,
        y: canvas.1 / 2.0,
        keep: true,
    };
    // A tap off the clip is refused.
    let off = PhoneTap {
        x: -10_000.0,
        y: 0.0,
        keep: true,
    };
    assert!(
        host.add_pick(&home, &photo, Micros(0), PhonePickFor::Keep, &[off], &[])
            .is_err()
    );
    assert!(
        host.add_pick(&home, &photo, Micros(0), PhonePickFor::Keep, &[], &[])
            .is_err()
    );
    let stroke = PhoneStroke {
        points: vec![
            (canvas.0 / 4.0, canvas.1 / 4.0),
            (canvas.0 / 2.0, canvas.1 / 2.0),
        ],
        size: 0.5,
        keep: true,
        smart: false,
    };
    let job = host
        .add_pick(
            &home,
            &photo,
            Micros(0),
            PhonePickFor::Keep,
            &[middle],
            std::slice::from_ref(&stroke),
        )
        .unwrap();
    assert!(job.is_some());
    let state = host.matting_of(&photo).unwrap();
    assert_eq!(state.mode, Some(MattingMode::Custom));
    assert_eq!(state.picks.len(), 1);
    assert_eq!((state.picks[0].taps, state.picks[0].strokes), (1, 1));

    // AI remove on the photo lands its pick and asks for the fill.
    let job = host
        .add_pick(
            &home,
            &photo,
            Micros(0),
            PhonePickFor::Remove,
            &[middle],
            &[],
        )
        .unwrap();
    assert!(job.is_some_and(|job| job.removes()));
    let removal = host.removal_of(&photo).unwrap();
    assert!(removal.on && !removal.made);
    assert_eq!(removal.picks.len(), 1);
    // The pick comes off, and Custom removal with it.
    let frame = state.picks[0].frame;
    assert!(
        host.remove_pick(&home, &photo, PhonePickFor::Keep, Micros(999))
            .is_err()
    );
    assert!(
        host.remove_pick(&home, &photo, PhonePickFor::Keep, frame)
            .unwrap()
            .is_none()
    );
    assert_eq!(host.matting_of(&photo).unwrap().mode, None);
    host.undo().unwrap();
    host.clear_matting(&home, &photo).unwrap();
    assert_eq!(host.matting_of(&photo).unwrap().mode, None);
}

#[test]
fn a_fresh_mask_material_never_takes_an_id_one_already_has() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let photo = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&photo).unwrap();
    let removal = Removal::default();
    host.apply(
        host.revision(),
        &[Request::SetRemoval {
            segment_id: photo,
            material_id: MaterialId::new("removal-1"),
            removal: Some(removal),
        }],
    )
    .unwrap();
    assert!(host.draft().materials.get("removal-1").is_some());
    assert_eq!(host.fresh_material("removal").as_str(), "removal-2");
}

#[test]
fn on_a_phone_ai_remove_takes_a_photo_and_not_a_video() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    let photo = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&photo).unwrap();
    let movie = host
        .import_probed(
            &fixture("pattern.png"),
            crate::Probed::Video {
                meta: cutlass_model::MetaType::Video,
                width: 16,
                height: 16,
                duration: 2_000_000,
                has_audio: false,
            },
        )
        .unwrap();
    let movie = host.append(&movie).unwrap();
    let can = |clip: &SegmentId| {
        clip::clip_state(host.draft(), clip, Micros(0))
            .unwrap()
            .can_ai_remove
    };
    assert!(can(&photo));
    assert!(!can(&movie));
    assert!(host.removal_of(&movie).is_none());
    let canvas = cutlass_editor::canvas_size(host.draft());
    let middle = PhoneTap {
        x: canvas.0 / 2.0,
        y: canvas.1 / 2.0,
        keep: true,
    };
    let before = host.revision();
    let Err(FfiError::Refused { reason }) = host.add_pick(
        &home,
        &movie,
        Micros(2_500_000),
        PhonePickFor::Remove,
        &[middle],
        &[],
    ) else {
        panic!("AI remove took a video");
    };
    assert!(reason.contains("photos"), "{reason}");
    assert_eq!(host.revision(), before);
}

#[test]
fn a_feature_lists_its_missing_models_and_is_ready_once_they_are_in() {
    let temp = Temp::new();
    let home = home(&temp);
    assert!(!pick_models_ready(&home, PhonePickFeature::Tracking));
    let asked = pick_models_question(&home, PhonePickFeature::AiRemove).unwrap();
    assert!(asked.starts_with("AI remove needs MobileSAM"), "{asked}");
    let models = home.models();
    for model in PhonePickFeature::Tracking.models() {
        let dir = models.join(model.folder());
        std::fs::create_dir_all(&dir).unwrap();
        for file in model.loads() {
            std::fs::write(dir.join(file), b"x").unwrap();
        }
    }
    assert!(pick_models_ready(&home, PhonePickFeature::Tracking));
    assert_eq!(
        pick_models_question(&home, PhonePickFeature::Tracking),
        None
    );
    assert!(
        load_select_model(&home, Compute::Cpu).is_err(),
        "a stand-in file does not load"
    );
}

/// Tap-to-select on a real frame, with MobileSAM from `local-files`: the
/// first tap reads the frame and later taps only decode.
#[test]
#[ignore = "loads MobileSAM and reads a real movie"]
fn a_tap_selects_the_object_under_it_on_a_real_frame() {
    let movie = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../local-files/16929689_1920_1080_30fps.mp4");
    let weights = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/models/vision");
    if !movie.is_file() || !weights.join(cutlass_vision::MOBILE_SAM_WEIGHTS).is_file() {
        return;
    }
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let material = host.import(&movie).unwrap();
    let clip = host.append(&material).unwrap();
    let canvas = cutlass_editor::canvas_size(host.draft());
    let tap = PhoneTap {
        x: canvas.0 / 2.0,
        y: canvas.1 / 2.0,
        keep: true,
    };
    let selecting = host.selecting(&clip, Micros(500_000), &[tap]).unwrap();
    let mut model = SelectModel::load(&weights, Compute::Cpu).unwrap();
    let first = std::time::Instant::now();
    let selection = selecting.select(&mut model).unwrap();
    let first = first.elapsed();
    let again = std::time::Instant::now();
    selecting.select(&mut model).unwrap();
    let again = again.elapsed();
    assert!(
        again < first,
        "a second tap on the frame only decodes: {again:?} {first:?}"
    );
    host.land_selection(&selecting, selection).unwrap();
    assert!(cutlass_effects::segment_has_selection(
        host.draft(),
        cutlass_picks::placed(host.draft(), &clip).unwrap().0
    ));
}

/// Custom removal on a video is offered until this phone's follower is
/// timed, then only if it follows a frame within the limit; a photo is
/// always offered it.
#[test]
fn custom_removal_on_a_video_waits_on_how_fast_this_phone_follows() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    let dir = home.models().join(PickModel::Follow.folder());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(cutlass_vision::FOLLOW_WEIGHTS), b"x").unwrap();
    let photo = host
        .import_probed(&fixture("pattern.png"), still(2_000_000))
        .unwrap();
    let photo = host.append(&photo).unwrap();
    let movie = host
        .import_probed(
            &fixture("pattern.png"),
            crate::Probed::Video {
                meta: cutlass_model::MetaType::Video,
                width: 16,
                height: 16,
                duration: 2_000_000,
                has_audio: false,
            },
        )
        .unwrap();
    let movie = host.append(&movie).unwrap();
    assert!(host.matting_of(&photo).unwrap().photo);
    assert!(!host.matting_of(&movie).unwrap().photo);
    assert_eq!(follow_ms(&home), None);
    assert!(custom_on_video(&home));
    let canvas = cutlass_editor::canvas_size(host.draft());
    let middle = PhoneTap {
        x: canvas.0 / 2.0,
        y: canvas.1 / 2.0,
        keep: true,
    };
    let pick = |host: &mut PhoneHost, clip: &SegmentId, at: i64| {
        host.add_pick(&home, clip, Micros(at), PhonePickFor::Keep, &[middle], &[])
    };
    // Too slow: refused on the video, not on the photo.
    std::fs::create_dir_all(home.gpu_checks()).unwrap();
    std::fs::write(follow_record(&home.gpu_checks()), "1436.1").unwrap();
    assert_eq!(follow_ms(&home), Some(1436.1));
    assert!(!custom_on_video(&home));
    let before = host.revision();
    assert!(pick(&mut host, &movie, 2_500_000).is_err());
    assert_eq!(host.revision(), before);
    assert!(pick(&mut host, &photo, 0).unwrap().is_some());
    // Quick enough: the video takes it too.
    std::fs::write(follow_record(&home.gpu_checks()), "280.0").unwrap();
    assert!(custom_on_video(&home));
    assert!(pick(&mut host, &movie, 2_500_000).unwrap().is_some());
}

#[test]
fn a_phone_video_needs_the_person_finder_and_the_subject_model() {
    let temp = Temp::new();
    let home = home(&temp);
    assert!(!pick_models_ready(&home, PhonePickFeature::AutoRemoval));
    for (model, file) in [
        (PickModel::People, cutlass_vision::HUMANSEG_WEIGHTS),
        (PickModel::Auto, cutlass_vision::MATTING_WEIGHTS),
    ] {
        let dir = home.models().join(model.folder());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(file), b"x").unwrap();
    }
    assert!(pick_models_ready(&home, PhonePickFeature::AutoRemoval));
    assert!(PHONE_AUTO.contains(&PickModel::People));
    assert!(!PHONE_AUTO_PHOTO.contains(&PickModel::People));
}

#[test]
fn an_export_waits_for_the_matte_of_a_clip_inside_a_compound() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    let id = host
        .import_probed(&fixture("pattern.png"), still(200_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    let dir = home.models().join(PickModel::Auto.folder());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(cutlass_vision::MATTING_WEIGHTS), b"x").unwrap();
    // The job is asked for and never run, as when it is stopped.
    host.set_auto_removal(&home, &photo, true).unwrap().unwrap();
    let ask = cutlass_eval::matte_ask(host.draft(), Some(host.root()), &photo).unwrap();
    host.create_compound(std::slice::from_ref(&photo)).unwrap();
    let out = temp.path.join("cut.mp4");
    let refused = host.export(&out, 480, &mut |_, _| true).unwrap_err();
    assert_eq!(refused.to_string(), UNCUT);
    assert!(!out.exists());

    let file = cutlass_store::matte_file(host.root(), &ask.key(), &ask.range).unwrap();
    std::fs::copy(fixture("pattern.png"), file).unwrap();
    host.refuse_uncut().unwrap();
}

#[test]
fn a_used_template_keeps_its_matte_and_an_export_makes_the_one_new_media_needs() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    let id = host
        .import_probed(&fixture("pattern.png"), still(200_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    let dir = home.models().join(PickModel::Auto.folder());
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(cutlass_vision::MATTING_WEIGHTS), b"x").unwrap();
    host.set_auto_removal(&home, &photo, true).unwrap().unwrap();
    // The author's matte, written by hand: the stand-in model cuts nothing.
    let ask = cutlass_eval::matte_ask(host.draft(), Some(host.root()), &photo).unwrap();
    let file = cutlass_store::matte_file(host.root(), &ask.key(), &ask.range).unwrap();
    std::fs::copy(fixture("pattern.png"), file).unwrap();
    host.set_template_mark(&photo, crate::PhoneTemplateMark::Slot)
        .unwrap();
    host.refuse_uncut().unwrap();
    host.save().unwrap();
    drop(host);
    let template = crate::save_as_template(
        &temp.path.join("project"),
        &temp.path.join("templates"),
        "Cut out",
        "",
    )
    .unwrap();
    let used = crate::use_template(&template, &temp.path.join("projects")).unwrap();
    let mut host = PhoneHost::open(
        &used,
        &temp.path.join("bundle"),
        &temp.path.join("cache"),
        0,
    )
    .unwrap();

    // Nothing filled: the template's own matte came with it, so its clip
    // is cut and the project can be exported.
    assert_eq!(
        host.mattes_due(&home, true).unwrap(),
        PhoneMattesDue::default()
    );
    assert!(host.sweeping_mattes(&home, true).unwrap().is_empty());
    host.refuse_uncut().unwrap();

    // New media in the cut-out place has no matte, and the clip inside
    // the template has no Remove BG panel: the export makes it.
    let clip = SegmentId::new("template-clip-1");
    let reasons = host
        .fill_template_places(&clip, &[(0, fixture("pattern.jpg"))])
        .unwrap();
    assert!(reasons.is_empty(), "{reasons:?}");
    assert_eq!(host.refuse_uncut().unwrap_err().to_string(), UNCUT);
    let due = host.mattes_due(&home, true).unwrap();
    assert_eq!((due.count, due.needs.as_slice()), (1, [].as_slice()));
    let jobs = host.sweeping_mattes(&home, true).unwrap();
    assert_eq!(jobs.len(), 1);
    assert!(!jobs[0].made() && !jobs[0].removes());
    // The stand-in model does not load: a reason, and nothing made.
    let error = jobs[0]
        .run(Compute::Cpu, &mut || {}, &mut |_| true)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("background could not be removed"),
        "{error}"
    );
    assert_eq!(host.mattes_due(&home, true).unwrap().count, 1);
    // Once its matte is in the project the export goes through.
    let Making::Matte(ask) = &jobs[0].making else {
        panic!("a matte job");
    };
    assert!(ask.source.ends_with("pattern.jpg"), "{:?}", ask.source);
    let file = cutlass_store::matte_file(host.root(), &ask.key(), &ask.range).unwrap();
    std::fs::copy(fixture("pattern.png"), &file).unwrap();
    assert!(jobs[0].made());
    assert_eq!(
        host.mattes_due(&home, true).unwrap(),
        PhoneMattesDue::default()
    );
    host.refuse_uncut().unwrap();

    // A phone without the model is told which to download, not left stuck.
    std::fs::remove_file(&file).unwrap();
    let bare = Home::at(temp.path.join("bare")).unwrap();
    let due = host.mattes_due(&bare, true).unwrap();
    assert_eq!(due.needs, [PhonePickFeature::AutoRemovalPhoto]);
    assert!(host.sweeping_mattes(&bare, true).is_err());
}

/// AI remove of whatever is in the middle of the picture.
fn middle_out() -> Removal {
    Removal {
        picks: vec![Pick {
            frame: Micros(0),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Removal::default()
    }
}

/// Stand-ins for the models a fill needs: enough to be offered, not to run.
fn put_fill_models(home: &Home) {
    for (model, file) in [
        (PickModel::Follow, cutlass_vision::FOLLOW_WEIGHTS),
        (PickModel::Inpaint, cutlass_vision::INPAINT_WEIGHTS),
    ] {
        let dir = home.models().join(model.folder());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(file), b"x").unwrap();
    }
}

#[test]
fn an_export_never_writes_back_what_ai_remove_took_out() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    put_fill_models(&home);
    let id = host
        .import_probed(&fixture("pattern.png"), still(200_000))
        .unwrap();
    let photo = host.append(&id).unwrap();
    // The job is asked for and never run, as when it is stopped.
    let job = host
        .put_removal(&home, &photo, Some(middle_out()), Vec::new())
        .unwrap()
        .unwrap();
    assert!(job.removes() && !job.made());
    let out = temp.path.join("back.mp4");
    let refused = host.export(&out, 720, &mut |_, _| true).unwrap_err();
    assert_eq!(refused.to_string(), UNFILLED);
    assert!(!out.exists());

    // Inside a compound clip it is found too, and the export can make it.
    host.create_compound(std::slice::from_ref(&photo)).unwrap();
    let refused = host.export(&out, 720, &mut |_, _| true).unwrap_err();
    assert_eq!(refused.to_string(), UNFILLED);
    let due = host.mattes_due(&home, true).unwrap();
    assert_eq!((due.count, due.needs.as_slice()), (1, [].as_slice()));
    let jobs = host.sweeping_mattes(&home, true).unwrap();
    assert!(jobs.len() == 1 && jobs[0].removes() && !jobs[0].made());
    // A phone without the models is told which to download.
    let bare = Home::at(temp.path.join("bare")).unwrap();
    let due = host.mattes_due(&bare, true).unwrap();
    assert_eq!(due.needs, [PhonePickFeature::AiRemove]);
    assert!(host.sweeping_mattes(&bare, true).is_err());

    // Once it is filled the export goes through.
    let Making::Removed(ask) = &jobs[0].making else {
        panic!("a fill job");
    };
    let file = cutlass_store::removed_file(host.root(), &ask.key(), &ask.range).unwrap();
    std::fs::copy(fixture("pattern.png"), file).unwrap();
    assert!(jobs[0].made());
    assert_eq!(
        host.mattes_due(&home, true).unwrap(),
        PhoneMattesDue::default()
    );
    host.export(&out, 720, &mut |_, _| true).unwrap();
    assert!(out.exists());
}

#[test]
fn a_video_ai_remove_has_not_filled_is_refused_and_not_begun_on_a_phone() {
    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    put_fill_models(&home);
    let id = host
        .import_probed(&fixture("pattern.png"), still(200_000))
        .unwrap();
    let clip = host.append(&id).unwrap();
    // As the desktop stores it on a video.
    host.put_removal(&home, &clip, Some(middle_out()), Vec::new())
        .unwrap();
    let mut draft = host.draft().clone();
    "video".clone_into(&mut draft.materials.videos[0].kind);
    host.save().unwrap();
    let mut project = cutlass_store::open(host.root()).unwrap().folder;
    let root = host.root().to_path_buf();
    drop(host);
    project.draft = draft;
    project.save(&root).unwrap();
    let mut host = roots.open();
    assert_eq!(
        host.mattes_due(&home, true).unwrap(),
        PhoneMattesDue::default()
    );
    let out = temp.path.join("video.mp4");
    let refused = host.export(&out, 720, &mut |_, _| true).unwrap_err();
    assert_eq!(refused.to_string(), UNFILLED_VIDEO);

    // One hidden is not in the movie, so it does not hold it up; nor does
    // a removal with nothing picked.
    let main = host.draft().main_track().unwrap().id.clone();
    let hide = |on| Request::SetTrackAttribute {
        track_id: main.clone(),
        bit: cutlass_model::TrackAttribute::HIDE,
        on,
    };
    host.apply(host.revision(), &[hide(true)]).unwrap();
    host.refuse_unfilled().unwrap();
    host.apply(host.revision(), &[hide(false)]).unwrap();
    assert!(host.refuse_unfilled().is_err());
    host.put_removal(&home, &clip, Some(Removal::default()), Vec::new())
        .unwrap();
    host.refuse_unfilled().unwrap();

    // A phone can take it off the video, though it shows no AI remove for
    // one, and the movie is then written.
    host.put_removal(&home, &clip, Some(middle_out()), Vec::new())
        .unwrap();
    assert!(host.removal_of(&clip).is_none());
    assert!(host.refuse_unfilled().is_err());
    let before = host.revision();
    host.clear_removal(&home, &clip).unwrap();
    assert!(host.draft().materials.common_mask.is_empty());
    host.export(&out, 720, &mut |_, _| true).unwrap();
    assert!(out.exists());
    // Off already, it is not a step.
    let cleared = host.revision();
    assert!(cleared > before);
    host.clear_removal(&home, &clip).unwrap();
    assert_eq!(host.revision(), cleared);
}

/// AI remove's picks name a spot of the picture they were made on. With
/// another photo in the clip they would take that spot out of it unasked,
/// and with a video, which a phone does not fill, the export was refused
/// for good with no AI remove on screen to turn off.
#[test]
fn other_media_put_in_a_clips_place_takes_its_ai_remove_off() {
    // A one second movie, made by another project.
    let elsewhere = Temp::new();
    let movie = elsewhere.path.join("movie.mp4");
    {
        let roots = Roots::new(&elsewhere);
        let mut host = roots.create();
        let id = host
            .import_probed(&fixture("pattern.png"), still(1_000_000))
            .unwrap();
        host.append(&id).unwrap();
        host.export(&movie, 720, &mut |_, _| true).unwrap();
    }

    let temp = Temp::new();
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let home = home(&temp);
    put_fill_models(&home);
    let id = host
        .import_probed(&fixture("pattern.png"), still(400_000))
        .unwrap();
    let clip = host.append(&id).unwrap();
    for (other, photo) in [(fixture("pattern.jpg"), true), (movie, false)] {
        host.put_removal(&home, &clip, Some(middle_out()), Vec::new())
            .unwrap();
        assert!(host.removal_of(&clip).unwrap().on);
        assert_eq!(host.mattes_due(&home, true).unwrap().count, 1);
        let before = host.draft().clone();

        host.replace_file(&clip, &other).unwrap();
        let draft = host.draft();
        let (segment, _) = cutlass_picks::placed(draft, &clip).unwrap();
        assert_eq!(clip::shows_photo(draft, segment), photo);
        assert!(segment_removal(draft, segment).is_none());
        assert!(draft.materials.common_mask.is_empty());
        // Nothing is filled at the old spot before an export, and nothing
        // holds the export up.
        assert_eq!(
            host.mattes_due(&home, true).unwrap(),
            PhoneMattesDue::default()
        );
        assert!(host.sweeping_mattes(&home, true).unwrap().is_empty());
        let out = temp.path.join("replaced.mp4");
        host.export(&out, 720, &mut |_, _| true).unwrap();
        assert!(out.exists());
        std::fs::remove_file(&out).unwrap();

        // One step: an undo gives back the photo with what was picked on it.
        host.undo().unwrap();
        assert_eq!(host.draft(), &before);
    }
}

#[test]
fn a_made_file_the_shell_refuses_at_the_end_is_removed_and_the_job_stopped() {
    let folder = std::env::temp_dir().join(format!("cutlass-ffi-kept-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("matte.mp4");
    let made = || -> Result<PathBuf, Option<String>> {
        std::fs::write(&file, b"a matte").unwrap();
        Ok(file.clone())
    };

    // Asked once, at the whole of the work, and kept on a yes.
    let mut asked = Vec::new();
    let kept = kept_if_allowed(made(), &mut |done| {
        asked.push(done);
        true
    });
    assert_eq!(kept, Ok(file.clone()));
    assert_eq!(asked, [1.0]);
    assert!(file.is_file());

    // A no: the file goes, and the job is stopped rather than failed.
    let refused = kept_if_allowed(made(), &mut |_| false);
    assert_eq!(refused, Err(None));
    assert!(!file.exists(), "a refused matte was kept");

    // A job that failed or was stopped is not asked.
    let mut asked = 0;
    let failed = kept_if_allowed(Err(Some("no model".to_owned())), &mut |_| {
        asked += 1;
        true
    });
    assert_eq!(failed, Err(Some("no model".to_owned())));
    let stopped = kept_if_allowed::<String>(Err(None), &mut |_| {
        asked += 1;
        true
    });
    assert_eq!(stopped, Err(None));
    assert_eq!(asked, 0);
    let _ = std::fs::remove_dir_all(&folder);
}

/// Another project is fetching the face finder: this one waits for it and
/// asks no server for anything.
#[test]
fn a_model_on_its_way_for_another_project_is_waited_for() {
    let temp = Temp::new();
    let home = home(&temp);
    let model = PickModel::Detect(cutlass_vision::Part::Face);
    let dir = home.models().join(model.folder());
    std::fs::create_dir_all(&dir).unwrap();
    let (waiting, seen) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let second = cutlass_download::one_at_a_time(&dir, &|| false, &|_| {}, |fraction| {
            fraction(0.25);
            let home = &home;
            let second = scope.spawn(move || {
                let from = std::time::Instant::now();
                let late = || from.elapsed() > std::time::Duration::from_secs(20);
                download_pick_models(home, PhonePickFeature::Retouch, &late, &|part| {
                    let _ = waiting.send(part);
                })
            });
            assert_eq!(seen.recv().unwrap(), 0.25);
            for file in model.loads() {
                std::fs::write(dir.join(file), b"in").unwrap();
            }
            Ok(second)
        })
        .unwrap();
        second.join().unwrap().unwrap();
    });
    for file in model.loads() {
        assert_eq!(std::fs::read(dir.join(file)).unwrap(), b"in");
    }
}

/// A home on a small disk, named by `CUTLASS_SMALL_DISK` (one of 20 MB:
/// `hdiutil create -size 20m -fs APFS -volname small small.dmg`): every
/// kind of model is refused before a byte of it is asked for.
#[cfg(target_vendor = "apple")]
#[test]
#[ignore = "needs a small disk"]
fn a_model_too_large_for_the_phone_is_refused_before_it_downloads() {
    let Some(disk) = std::env::var_os("CUTLASS_SMALL_DISK") else {
        return;
    };
    let home = Home::at(Path::new(&disk).join("home")).unwrap();
    let go = || false;
    let none = |part: f32| assert!(part <= 0.0, "{part} came in");
    let refusals = [
        crate::download_speech_model_of(
            &home,
            cutlass_speech::model::PARAKEET.id,
            &go,
            &none,
            &|| {},
        ),
        crate::download_speech_model_of(
            &home,
            cutlass_speech::model::WHISPER.id,
            &go,
            &none,
            &|| {},
        ),
        crate::download_ai_model(&home, cutlass_ai::AiModel::Depth, &go, &none),
        crate::download_voice_model(&home, u64::MAX, &go, &none),
        download_pick_models(&home, PhonePickFeature::AutoRemoval, &go, &none),
    ];
    for refusal in refusals {
        let said = refusal.unwrap_err().to_string();
        assert!(said.contains("not enough free space"), "{said}");
    }
}

/// AI remove on a phone with 800 MB free and none of its models: the 578
/// MB of all three do not fit with as much again to spare, so it is refused
/// before a byte is asked for. Asked model by model, the first two (197 MB)
/// came in and the third was refused.
#[cfg(target_vendor = "apple")]
#[test]
fn a_tool_whose_models_do_not_all_fit_is_refused_before_its_first() {
    let temp = Temp::new();
    let home = Home::at(temp.path.join(crate::home::ROOM_800_MB).join("home")).unwrap();
    let feature = PhonePickFeature::AiRemove;
    let all: u64 = feature
        .models()
        .iter()
        .flat_map(|model| model.downloads())
        .map(|file| file.bytes)
        .sum();
    assert_eq!(all, 578_065_010);
    // Were a model let in, stopping at once keeps the test off the net.
    let none = |part: f32| assert!(part <= 0.0, "{part} came in");
    let said = download_pick_models(&home, feature, &|| true, &none)
        .unwrap_err()
        .to_string();
    assert!(
        said.contains(
            "there is not enough free space: the download needs 1.15 GB and 800 MB is free"
        ),
        "{said}"
    );
    for model in feature.models() {
        assert!(!home.models().join(model.folder()).exists());
    }
}

/// Another project has AI remove's fill in hand, its 381 MB download in and
/// being unpacked, on a phone with 500 MB free: this one waits for it. Its
/// room was asked for again, all 381 MB as missing with as much to spare,
/// and this project was refused for space.
#[cfg(target_vendor = "apple")]
#[test]
fn a_model_another_project_has_in_hand_is_waited_for_and_not_asked_room_for() {
    let temp = Temp::new();
    let home = Home::at(temp.path.join(crate::home::ROOM_500_MB).join("home")).unwrap();
    let models = home.models();
    for model in [PickModel::Select, PickModel::Follow] {
        let dir = models.join(model.folder());
        std::fs::create_dir_all(&dir).unwrap();
        for file in model.loads() {
            std::fs::write(dir.join(file), b"in").unwrap();
        }
    }
    let model = PickModel::Inpaint;
    assert_eq!(model.bytes_to_fetch(&models), 381_428_720);
    let dir = models.join(model.folder());
    std::fs::create_dir_all(&dir).unwrap();
    let (waiting, seen) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let second = cutlass_download::one_at_a_time(&dir, &|| false, &|_| {}, |fraction| {
            fraction(0.25);
            let home = &home;
            let second = scope.spawn(move || {
                let from = std::time::Instant::now();
                let late = || from.elapsed() > std::time::Duration::from_secs(20);
                download_pick_models(home, PhonePickFeature::AiRemove, &late, &|part| {
                    let _ = waiting.send(part);
                })
            });
            // It waits, hearing how far the first is, or says why not.
            if seen.recv().is_ok() {
                for file in model.loads() {
                    std::fs::write(dir.join(file), b"in").unwrap();
                }
            }
            Ok(second)
        })
        .unwrap();
        second.join().unwrap().unwrap();
    });
    // Once nobody has it in hand, its room is asked for as before.
    for file in model.loads() {
        std::fs::remove_file(dir.join(file)).unwrap();
    }
    let none = |part: f32| assert!(part <= 0.0, "{part} came in");
    let said = download_pick_models(&home, PhonePickFeature::AiRemove, &|| true, &none)
        .unwrap_err()
        .to_string();
    assert!(said.contains("not enough free space"), "{said}");
}
