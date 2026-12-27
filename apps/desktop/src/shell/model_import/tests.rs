use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use cutlass_decode::CodecId;
use cutlass_engine::Thumb;
use cutlass_glb::testing::{Glb, cube, triangle};
use cutlass_model::{
    Draft, MaterialRef, MaterialVideo, Micros, ModelAnimation, ModelLook, Segment, SegmentId,
    TimeRange,
};
use cutlass_render::Renderer;
use cutlass_session::Request;
use cutlass_store::Folder;
use serde_json::json;

use crate::shell::offscreen::tests::absent;
use crate::shell::tests::{Temp, land_job, movie_project, shell};
use crate::shell::{ExportRequest, ExportSpan, OpenRenderer, Shell};

/// A red cube that moves for two seconds.
fn robot() -> Glb {
    let mut glb = cube(json!({"pbrMetallicRoughness": {
        "baseColorFactor": [0.8, 0.02, 0.02, 1.0], "metallicFactor": 0.0}}));
    let times = glb.floats(&[[0.0], [2.0]]);
    glb.json["accessors"][times]["min"] = json!([0.0]);
    glb.json["accessors"][times]["max"] = json!([2.0]);
    let places = glb.floats(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
    glb.push(
        "animations",
        json!({
            "name": "Slide",
            "samplers": [{"input": times, "output": places}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
        }),
    );
    glb
}

/// Where the files of a test come from.
fn outside(temp: &Temp, name: &str, bytes: &[u8]) -> PathBuf {
    let path = temp.path.join("outside").join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, bytes).unwrap();
    path
}

/// `glb` as a `.gltf` with its files beside it, in a folder of its own.
fn gltf(temp: &Temp, folder: &str, glb: &Glb) -> PathBuf {
    let (text, files) = glb.apart();
    for (name, bytes) in files {
        outside(temp, &format!("{folder}/{name}"), &bytes);
    }
    outside(temp, &format!("{folder}/robot.gltf"), &text)
}

/// An empty project, open.
fn open(temp: &Temp) -> Shell {
    let project = temp.path.join("Projects/one");
    let mut draft = Draft::empty("draft");
    draft.name = "One".to_owned();
    draft.config.maintrack_adsorb = false;
    Folder::new(draft).save(&project).unwrap();
    let mut desktop = shell();
    desktop.open_folder(&project).unwrap();
    desktop
}

/// The files copied into the open project.
fn copies(desktop: &Shell) -> Vec<String> {
    let folder = desktop.project_folder().unwrap().join("Resources");
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .into_iter()
        .flatten()
        .flatten()
        .map(|file| file.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn videos(desktop: &Shell) -> &[MaterialVideo] {
    &desktop.draft().unwrap().materials.videos
}

fn clips(draft: &Draft) -> Vec<&Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .collect()
}

/// The file the clip at `index` plays, in full.
fn file_of(desktop: &Shell, index: usize) -> PathBuf {
    let draft = desktop.draft().unwrap();
    let clip = clips(draft)[index];
    let Some(MaterialRef::Video(video)) = draft.materials.get(clip.material_id.as_str()) else {
        panic!("the clip has no picture");
    };
    assert!(video.is_model());
    desktop
        .project_folder()
        .unwrap()
        .join(&video.path)
        .canonicalize()
        .unwrap()
}

/// Import `path` and put it on the timeline; the clip is picked.
fn place(desktop: &mut Shell, path: &Path) {
    desktop.start_import(path).unwrap();
    land_job(desktop);
    let id = videos(desktop).last().unwrap().id.as_str().to_owned();
    desktop.add_media(&[id]).unwrap();
}

/// A look with nothing left as it starts, on the picked clip.
fn restyle(desktop: &mut Shell) -> ModelLook {
    let segment_id = desktop.selected().cloned().unwrap();
    desktop
        .apply(Request::SetModel {
            segment_id,
            light: Some("hard".to_owned()),
            light_angle: Some(-40.0),
            light_height: Some(25.0),
            animation: Some(json!("none")),
            repeats: Some(false),
            shadow: Some(true),
        })
        .unwrap();
    let look = ModelLook {
        light: "hard".to_owned(),
        light_angle: -40.0,
        light_height: 25.0,
        animation: ModelAnimation::from_value(&json!("none")).unwrap(),
        repeats: false,
        shadow: true,
        ..ModelLook::default()
    };
    let draft = desktop.draft().unwrap();
    assert!(
        clips(draft)
            .iter()
            .any(|clip| clip.model.as_ref() == Some(&look))
    );
    look
}

#[test]
fn a_dropped_model_and_a_picked_one_are_library_items_that_stand_in_3d() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    let source = outside(&temp, "robot.glb", &robot().bytes());
    type Bring = fn(&mut Shell, &Path);
    let ways: [Bring; 2] = [
        |desktop, path| desktop.drop_files(&[path.to_path_buf()]).unwrap(),
        |desktop, path| desktop.start_import(path).unwrap(),
    ];
    for bring in ways {
        bring(&mut desktop, &source);
        assert!(
            desktop.job().is_some(),
            "it is read off the window's thread"
        );
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Imported robot.glb");
        let [model] = videos(&desktop) else {
            panic!("one item");
        };
        assert_eq!(model.kind, MaterialVideo::MODEL);
        assert!(model.is_model() && !model.has_audio);
        assert_eq!((model.width, model.height), (1000, 1000));
        // The two second animation twice over.
        assert_eq!(model.duration, Micros(4_000_000));
        let id = model.id.as_str().to_owned();

        desktop.add_media(&[id]).unwrap();
        let draft = desktop.draft().unwrap();
        let clip = clips(draft)[0];
        assert!(clip.clip.space.on);
        assert_eq!(clip.target, TimeRange::new(0, 4_000_000));
        // One step for the clip and one for the item.
        desktop.undo().unwrap();
        assert!(clips(desktop.draft().unwrap()).is_empty());
        assert_eq!(videos(&desktop).len(), 1);
        desktop.undo().unwrap();
        assert!(videos(&desktop).is_empty());
        assert!(!desktop.can_undo());
    }
}

#[test]
fn a_gltf_becomes_one_file_that_outlives_its_folder_linked_or_not() {
    for link in [false, true] {
        let temp = Temp::new();
        let mut desktop = open(&temp);
        desktop.update_settings(|settings| settings.import.link = link);
        let source = gltf(&temp, "robot", &robot());
        desktop.start_import(&source).unwrap();
        land_job(&mut desktop);
        assert_eq!(desktop.notice(), "Imported robot.gltf");
        // A second one keeps its own file.
        place(&mut desktop, &source);
        assert_eq!(copies(&desktop), ["robot-2.glb", "robot.glb"]);
        assert_eq!(videos(&desktop)[0].path, "Resources/robot.glb");
        assert_eq!(videos(&desktop)[1].path, "Resources/robot-2.glb");
        std::fs::remove_dir_all(temp.path.join("outside")).unwrap();
        let model = cutlass_eval::read_model(&file_of(&desktop, 0)).unwrap();
        assert_eq!(model.animations[0].name, "Slide");
        assert_eq!(model.triangles_drawn(), 12);
    }
}

/// Puts a model's files outside the project and names the one to bring in.
type Bring = fn(&Temp) -> PathBuf;

/// Its library picture and the preview want the model after the import, and
/// reading a large one takes seconds.
#[test]
fn an_imported_model_is_held_for_its_picture_and_the_preview() {
    let ways: [(&str, Bring); 3] = [
        ("glb", |temp| outside(temp, "robot.glb", &robot().bytes())),
        ("other name", |temp| {
            outside(temp, "robot.bin", &robot().bytes())
        }),
        ("gltf", |temp| gltf(temp, "robot", &robot())),
    ];
    for (kind, bring) in ways {
        for link in [false, true] {
            let temp = Temp::new();
            let mut desktop = open(&temp);
            desktop.update_settings(|settings| settings.import.link = link);
            let source = bring(&temp);
            place(&mut desktop, &source);
            let file = file_of(&desktop, 0);
            let held = cutlass_eval::held_model(&file).map(|model| model.id());
            assert!(held.is_some(), "{kind}, linked {link}");
            // A model read again is another one, by its number.
            let read = cutlass_eval::read_model(&file).unwrap().id();
            assert_eq!(Some(read), held, "{kind}, linked {link}");
            desktop.close_project().unwrap();
            assert!(cutlass_eval::held_model(&file).is_none(), "{kind}");
        }
    }
}

/// All of a `.gltf`'s files picked and dragged in at once, in the order the
/// file browser gives them.
#[test]
fn a_gltf_dropped_with_its_own_files_is_one_model_and_no_error() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    let mut glb = robot();
    let skin = cutlass_glb::testing::png(1, 1, &[200, 10, 10, 255]).unwrap();
    glb.texture(&skin);
    let (text, files) = glb.apart();
    let text = String::from_utf8(text).unwrap();
    let text = text.replace("textures/image%200", "skin.png");
    let bin = outside(&temp, "robot/scene.bin", &files[0].1);
    // Not one of its files, so a photo of its own.
    let photo = outside(&temp, "robot/photo.png", &skin);
    let source = outside(&temp, "robot/robot.gltf", text.as_bytes());
    let texture = outside(&temp, "robot/skin.png", &skin);
    let dropped = [bin.clone(), source.clone(), texture.clone(), photo];
    desktop.drop_files(&dropped).unwrap();
    let mut said = Vec::new();
    while desktop.job().is_some() {
        desktop.poll_job();
        if said.last().is_none_or(|last| last != desktop.notice()) {
            said.push(desktop.notice().to_owned());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    said.retain(|notice| !notice.is_empty());
    assert_eq!(said, ["Imported robot.gltf", "Imported photo.png"]);
    let [model, photo] = videos(&desktop) else {
        panic!("{:?}", videos(&desktop));
    };
    assert!(model.is_model() && !photo.is_model());

    // With one of them gone, what is said is about the model.
    std::fs::remove_file(bin).unwrap();
    desktop.drop_files(&[texture, source]).unwrap();
    land_job(&mut desktop);
    assert!(
        desktop.notice().contains("scene.bin"),
        "{}",
        desktop.notice()
    );
    assert_eq!(videos(&desktop).len(), 2);
}

#[test]
fn a_model_by_another_name_is_kept_as_a_glb_and_a_linked_one_stays_where_it_is() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    desktop.update_settings(|settings| settings.import.link = true);
    let whole = outside(&temp, "whole.glb", &robot().bytes());
    let unnamed = outside(&temp, "download.bin", &robot().bytes());
    for path in [&whole, &unnamed] {
        desktop.start_import(path).unwrap();
        land_job(&mut desktop);
    }
    assert_eq!(copies(&desktop), ["download.glb"]);
    // A linked file is stored by its plain path, without the Windows prefix.
    let whole = crate::plain_path::full_path(&whole).unwrap();
    assert_eq!(videos(&desktop)[0].path, whole.to_string_lossy());
    assert_eq!(videos(&desktop)[1].path, "Resources/download.glb");
    assert!(videos(&desktop).iter().all(MaterialVideo::is_model));
}

#[test]
fn a_file_that_is_no_good_model_leaves_nothing_and_says_what_is_wrong() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    let before = desktop.draft().unwrap().clone();
    let whole = robot().bytes();
    let mut packed = triangle();
    packed.json["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]);
    let cut = &whole[..whole.len() / 2];
    // Packs, and then has nothing to draw.
    let mut nothing = Glb::new();
    nothing.root(json!({"name": "nothing"}));
    let mut wrong = vec![
        (outside(&temp, "cut.glb", cut), parse_error(cut)),
        (
            outside(&temp, "draco.glb", &packed.bytes()),
            parse_error(&packed.bytes()),
        ),
        (
            gltf(&temp, "nothing", &nothing),
            parse_error(&nothing.bytes()),
        ),
        (
            outside(&temp, "photo.glb", b"\x89PNG\r\n\x1a\n"),
            "this is not a GLB file".to_owned(),
        ),
        (
            outside(&temp, "robot.fbx", b"Kaydara FBX Binary  \0"),
            "export it as GLB".to_owned(),
        ),
    ];
    let alone = gltf(&temp, "alone", &robot());
    std::fs::remove_file(alone.with_file_name("scene.bin")).unwrap();
    wrong.push((
        alone.clone(),
        cutlass_glb::pack(&alone).unwrap_err().to_string(),
    ));
    for link in [false, true] {
        desktop.update_settings(|settings| settings.import.link = link);
        for (path, reason) in &wrong {
            desktop.start_import(path).unwrap();
            land_job(&mut desktop);
            assert!(
                desktop.notice().contains(reason),
                "{}: {} has no {reason}",
                path.display(),
                desktop.notice()
            );
            assert_eq!(desktop.draft().unwrap(), &before);
            assert_eq!(copies(&desktop), [""; 0]);
            assert!(!desktop.can_undo());
        }
    }
}

fn parse_error(bytes: &[u8]) -> String {
    cutlass_glb::Model::parse(bytes).unwrap_err().to_string()
}

#[test]
fn an_import_that_is_stopped_leaves_no_packed_file() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    let source = gltf(&temp, "robot", &robot());
    desktop.start_import(&source).unwrap();
    desktop.cancel_job();
    land_job(&mut desktop);
    assert_eq!(copies(&desktop), [""; 0]);
    assert!(videos(&desktop).is_empty());
}

#[test]
fn a_movie_becomes_a_model_and_a_movie_again() {
    let temp = Temp::new();
    let film = temp.path.join("film");
    movie_project(&film);
    let mut maker = shell();
    maker.open_folder(&film).unwrap();
    let movie = outside(&temp, "movie.mp4", b"");
    maker
        .export(ExportRequest {
            path: movie.clone(),
            short_side: 480,
            codec: CodecId::H264,
            span: ExportSpan::Whole,
            replace: true,
            ..ExportRequest::default()
        })
        .unwrap();
    land_job(&mut maker);

    let mut desktop = open(&temp);
    place(&mut desktop, &movie);
    let id = desktop.selected().cloned().unwrap();
    let filmed = desktop.draft().unwrap().clone();
    let target = clips(&filmed)[0].target.clone();
    assert!(!clips(&filmed)[0].clip.space.on);

    let source = gltf(&temp, "robot", &robot());
    desktop.start_replace(&source).unwrap();
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), "Replaced with robot.gltf");
    let modelled = desktop.draft().unwrap().clone();
    let clip = clips(&modelled)[0];
    assert!(clip.clip.space.on && clip.target == target && clip.id == id);
    assert!(file_of(&desktop, 0).ends_with("Resources/robot.glb"));

    desktop.start_replace(&movie).unwrap();
    land_job(&mut desktop);
    assert_eq!(desktop.notice(), "Replaced with movie.mp4");
    let draft = desktop.draft().unwrap();
    let clip = clips(draft)[0];
    assert!(clip.model.is_none() && clip.target == target);
    let Some(MaterialRef::Video(video)) = draft.materials.get(clip.material_id.as_str()) else {
        panic!("the clip has no picture");
    };
    assert_eq!(video.kind, "video");
    // Each was one step.
    desktop.undo().unwrap();
    assert_eq!(desktop.draft().unwrap(), &modelled);
    desktop.undo().unwrap();
    assert_eq!(desktop.draft().unwrap(), &filmed);

    // One that is no good changes nothing and leaves no copy.
    let kept = copies(&desktop);
    let bad = outside(&temp, "bad.glb", b"glTF");
    desktop.start_replace(&bad).unwrap();
    land_job(&mut desktop);
    assert_eq!(desktop.draft().unwrap(), &filmed);
    assert_eq!(copies(&desktop), kept);
}

#[test]
fn a_model_that_went_missing_is_linked_again_and_keeps_its_look() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    desktop.update_settings(|settings| settings.import.link = true);
    let source = outside(&temp, "robot.glb", &robot().bytes());
    place(&mut desktop, &source);
    let look = restyle(&mut desktop);
    assert!(!desktop.link_media_enabled());
    std::fs::rename(&source, source.with_file_name("moved.glb")).unwrap();
    assert!(desktop.link_media_enabled());
    let before = desktop.draft().unwrap().clone();

    let photo =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    desktop.start_link(&photo).unwrap();
    land_job(&mut desktop);
    assert!(
        desktop.notice().contains("not the kind of file"),
        "{}",
        desktop.notice()
    );
    assert_eq!(desktop.draft().unwrap(), &before);

    for path in [
        source.with_file_name("moved.glb"),
        gltf(&temp, "again", &robot()),
    ] {
        desktop.start_link(&path).unwrap();
        land_job(&mut desktop);
        assert!(!desktop.link_media_enabled(), "{}", desktop.notice());
        assert!(file_of(&desktop, 0).is_file());
        assert_eq!(
            clips(desktop.draft().unwrap())[0].model.as_ref(),
            Some(&look)
        );
        desktop.undo().unwrap();
        assert_eq!(desktop.draft().unwrap(), &before);
    }
}

#[test]
fn a_model_never_stands_in_for_a_photo_that_went_missing() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    desktop.update_settings(|settings| settings.import.link = true);
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    let photo = outside(&temp, "photo.png", &std::fs::read(fixture).unwrap());
    place(&mut desktop, &photo);
    std::fs::remove_file(photo).unwrap();
    let before = desktop.draft().unwrap().clone();
    desktop.start_link(&gltf(&temp, "robot", &robot())).unwrap();
    land_job(&mut desktop);
    assert_eq!(desktop.draft().unwrap(), &before);
    assert!(desktop.notice().contains("not the kind of file"));
    assert_eq!(copies(&desktop), [""; 0]);
}

#[test]
fn a_look_is_kept_by_a_copy_a_save_and_a_copy_of_the_project() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    place(&mut desktop, &gltf(&temp, "robot", &robot()));
    std::fs::remove_dir_all(temp.path.join("outside")).unwrap();
    let look = restyle(&mut desktop);
    desktop.copy_selected().unwrap();
    desktop.seek(Micros(6_000_000));
    desktop.paste().unwrap();
    let kept = |desktop: &Shell| {
        let draft = desktop.draft().unwrap();
        let clips = clips(draft);
        assert_eq!(clips.len(), 2);
        for (index, clip) in clips.iter().enumerate() {
            assert_eq!(clip.model.as_ref(), Some(&look));
            assert!(clip.clip.space.on);
            assert!(cutlass_eval::read_model(&file_of(desktop, index)).is_ok());
        }
    };
    kept(&desktop);
    desktop.save().unwrap();
    let project = desktop.project_folder().unwrap().to_path_buf();
    let copy = cutlass_store::duplicate_project(&project).unwrap();
    drop(desktop);

    let mut again = shell();
    again.open_folder(&project).unwrap();
    kept(&again);
    again.open_folder(&copy).unwrap();
    kept(&again);
    // The copy has a file of its own.
    assert!(file_of(&again, 0).starts_with(copy.canonicalize().unwrap()));
}

#[test]
fn a_template_with_a_model_in_it_is_saved_sent_and_used() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    place(&mut desktop, &gltf(&temp, "robot", &robot()));
    let model = desktop.selected().cloned().unwrap();
    let look = restyle(&mut desktop);
    let photo =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/engine/fixtures/pattern.png");
    place(&mut desktop, &photo);
    let slot = desktop.selected().cloned().unwrap();
    let mark = cutlass_model::TemplateMark::slot(cutlass_model::SlotTakes::Photo);
    desktop.set_template_mark(Some(mark)).unwrap();
    // The model itself is part of the look, not a place to fill.
    desktop.select(Some(model));
    assert!(desktop.set_template_mark(Some(mark)).is_err());

    let (mine, theirs) = (temp.path.join("Mine"), temp.path.join("Theirs"));
    let template = desktop.save_as_template(&mine, "Spin", "Toys").unwrap();
    let package = temp.path.join("Spin.cutlassb");
    Shell::export_template(&template, &package).unwrap();
    std::fs::remove_dir_all(temp.path.join("Projects")).unwrap();
    std::fs::remove_dir_all(&mine).unwrap();
    std::fs::remove_dir_all(temp.path.join("outside")).unwrap();

    let mut other = shell();
    other.install_templates(&[package], &theirs).unwrap();
    let listed = Shell::list_templates(&theirs);
    let projects = temp.path.join("Elsewhere");
    other.use_template(&listed[0].path, &projects).unwrap();
    let used = other.selected().cloned().unwrap();
    let (_, inside) = cutlass_model::template_clip(other.draft().unwrap(), &used).unwrap();
    let clip = *clips(inside)
        .iter()
        .find(|clip| clip.model.is_some())
        .unwrap();
    assert_eq!(clip.model.as_ref(), Some(&look));
    let stored = cutlass_eval::model_path(inside, &clip.id).unwrap();
    let file = other.project_folder().unwrap().join(stored);
    assert_eq!(
        cutlass_eval::read_model(&file).unwrap().triangles_drawn(),
        12
    );

    // Nor is one taken for the photo.
    let before = other.draft().unwrap().clone();
    let robot = outside(&temp, "robot.glb", &robot().bytes());
    let refused = other
        .fill_template_slot(&used, &slot, &robot)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("3D model"), "{refused}");
    assert_eq!(other.draft().unwrap(), &before);
}

/// Start `desktop`'s thumbnails, kept in `folder`, and say when one is done.
fn thumbnails(desktop: &mut Shell, folder: &Path, open: OpenRenderer) -> Receiver<()> {
    let (sender, receiver) = channel();
    desktop.start_thumbnails_drawing(Some(folder.to_path_buf()), open, move || {
        let _ = sender.send(());
    });
    receiver
}

/// The picture of the first item once the worker has answered for it.
fn poster(desktop: &mut Shell, done: &Receiver<()>) -> Option<Thumb> {
    let id = videos(desktop)[0].id.as_str().to_owned();
    let (_, thumb) = desktop.poster(&id).expect("a model has a poster");
    assert!(thumb.is_none(), "it is not drawn on the window's thread");
    desktop.send_timeline_asks();
    done.recv_timeout(Duration::from_secs(120)).unwrap();
    let (_, thumb) = desktop.poster(&id).unwrap();
    thumb.map(|thumb| (*thumb).clone())
}

#[test]
fn a_models_thumbnail_is_drawn_once_for_its_card_and_clip_and_kept() {
    if Renderer::for_test().expect("a GPU is required").is_none() {
        eprintln!("skipped: no GPU");
        return;
    }
    let temp = Temp::new();
    let cache = temp.path.join("cache");
    let mut desktop = open(&temp);
    place(&mut desktop, &outside(&temp, "robot.glb", &robot().bytes()));
    desktop.save().unwrap();
    let clip = desktop.selected().cloned().unwrap();
    let done = thumbnails(&mut desktop, &cache, Renderer::headless);
    let thumb = poster(&mut desktop, &done).expect("a picture");
    assert_eq!((thumb.width, thumb.height), (240, 160));
    assert!(
        thumb
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 255)
    );
    let red = |thumb: &Thumb| {
        thumb
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[0] > 90 && pixel[1] < pixel[0] / 2)
            .count()
    };
    // The red cube is there, in the middle, with room round it.
    let all = (thumb.width * thumb.height) as usize;
    assert!(
        (all / 10..all * 6 / 10).contains(&red(&thumb)),
        "{} of {all}",
        red(&thumb)
    );
    let middle = (80 * 240 + 120) * 4;
    assert!(thumb.rgba[middle] > 90 && thumb.rgba[middle + 1] < 90);

    // Every tile of the clip has the same picture, with nothing asked for.
    let cells = desktop.film(&clip, 400.0, 40.0, 0.0..400.0);
    assert!(cells.len() > 1);
    for cell in &cells {
        assert_eq!(cell.thumb.as_deref(), Some(&thumb));
        assert!(!cell.waiting);
    }
    let project = desktop.project_folder().unwrap().to_path_buf();
    drop(desktop);

    // Opened again where nothing can draw, it comes from the cache.
    let mut again = shell();
    again.open_folder(&project).unwrap();
    let done = thumbnails(&mut again, &cache, || panic!("it is not drawn again"));
    let kept = poster(&mut again, &done).expect("the kept picture");
    assert_eq!((kept.width, kept.height), (240, 160));
    assert!(red(&kept).abs_diff(red(&thumb)) < all / 50);
}

#[test]
fn with_no_gpu_a_model_has_no_thumbnail_and_its_clip_stays_plain() {
    let temp = Temp::new();
    let mut desktop = open(&temp);
    place(&mut desktop, &outside(&temp, "robot.glb", &robot().bytes()));
    let clip: SegmentId = desktop.selected().cloned().unwrap();
    let cache = temp.path.join("cache");
    let done = thumbnails(&mut desktop, &cache, absent);
    assert!(poster(&mut desktop, &done).is_none());
    let cells = desktop.film(&clip, 400.0, 40.0, 0.0..400.0);
    assert!(cells.iter().all(|cell| cell.thumb.is_none()));
    // Nothing empty is kept for a machine that can draw it.
    let kept = std::fs::read_dir(&cache).map_or(0, |files| files.count());
    assert_eq!(kept, 0);
}
