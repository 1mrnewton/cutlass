//! The sticker catalog: where each sticker comes from and its license.
//!
//! Cutlass's drawn stickers ([`DRAWN`]) are made here from signed distance
//! shapes, as a die-cut sticker: the colored shape, a white edge round it,
//! and a soft shadow under both. Every other sticker comes from a set the
//! user downloaded into the Cutlass folder ([`load_sets`]): Cutlass's own
//! animated pictures (animated WebP), Noto Emoji pictures (PNG) and Noto
//! Animated Emoji (Lottie). None ships inside the app. Any app writes a
//! sticker's file into the project and places it like a picture, so a
//! sticker moves, keys and animates like any other clip, an animated one
//! plays round for as long as its clip lasts, and a project keeps working
//! when its set is removed. [`credits`] names each open set read, for the
//! app's licenses screen.

#![forbid(unsafe_code)]

use cutlass_model::{Search, Words};

mod bundled;
mod draw;
mod own;
mod sets;

pub use own::{
    MAX_OWN_BYTES, OWN_EXTENSIONS, OwnSticker, import_own, own_name_of_stored, own_sticker,
    own_stickers, remove_own,
};
pub use sets::load_sets;

/// The edge of a drawn sticker, in pixels.
pub const STICKER_SIDE: u32 = 512;

/// What a sticker's file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Drawn here, written as a PNG.
    Drawn,
    /// A PNG picture from a set.
    Picture,
    /// A Lottie animation from a set, written as `.json`.
    Animation,
    /// An animated picture from a set, written as an animated `.webp`.
    AnimatedPicture,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Art {
    Drawn(draw::Shape),
    Png(&'static [u8]),
    Lottie(&'static [u8]),
    Webp(&'static [u8]),
}

/// One sticker in the catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sticker {
    /// Stable id, kept in a project's file name.
    pub id: &'static str,
    /// The name the shelf shows.
    pub name: &'static str,
    /// Words the shelf's search also matches.
    pub tags: &'static str,
    /// The set it belongs to; an open set has its line in [`credits`].
    pub set: &'static str,
    /// Where the sticker comes from: for an open set, the file's address.
    pub source: &'static str,
    /// The license it is used under.
    pub license: &'static str,
    art: Art,
}

/// One open set's credit, for the licenses screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Credit {
    pub set: &'static str,
    pub author: &'static str,
    /// The license's SPDX id.
    pub license: &'static str,
    /// The set's home.
    pub link: &'static str,
    /// The license text, word for word.
    pub text: &'static str,
}

const OWN: &str = "Cutlass";
const OWN_LICENSE: &str = "Drawn by Cutlass; free to use in anything you make";

/// The open sets read from the Cutlass folder, with their credit, in shelf
/// order.
#[must_use]
pub fn credits() -> Vec<&'static Credit> {
    sets::loaded_credits()
}

const fn own(
    id: &'static str,
    name: &'static str,
    tags: &'static str,
    shape: draw::Shape,
) -> Sticker {
    Sticker {
        id,
        name,
        tags,
        set: OWN,
        source: OWN,
        license: OWN_LICENSE,
        art: Art::Drawn(shape),
    }
}

/// The drawn stickers, in shelf order; they need no download.
pub const DRAWN: &[Sticker] = &[
    own(
        "heart",
        "Heart",
        "love like valentine romance wedding",
        draw::Shape::Heart,
    ),
    own(
        "star",
        "Star",
        "favourite favorite gold rating review",
        draw::Shape::Star,
    ),
    own(
        "sparkle",
        "Sparkle",
        "shine magic new glitter twinkle",
        draw::Shape::Sparkle,
    ),
    own(
        "arrow",
        "Arrow",
        "point look here direction pointer",
        draw::Shape::Arrow,
    ),
    own(
        "burst",
        "Burst",
        "wow pop boom explosion comic sale",
        draw::Shape::Burst,
    ),
    own(
        "check",
        "Check",
        "tick yes done correct right ok",
        draw::Shape::Check,
    ),
    own(
        "smile",
        "Smile",
        "happy face emoji smiley laugh",
        draw::Shape::Smile,
    ),
    own(
        "bolt",
        "Bolt",
        "lightning flash energy electric power thunder",
        draw::Shape::Bolt,
    ),
];

/// Every sticker the shelf offers, in shelf order: the drawn ones, then
/// each set read from the Cutlass folder.
#[must_use]
pub fn stickers() -> Vec<&'static Sticker> {
    DRAWN.iter().chain(sets::loaded_stickers()).collect()
}

/// The sticker with `id`.
#[must_use]
pub fn sticker(id: &str) -> Option<&'static Sticker> {
    stickers().into_iter().find(|sticker| sticker.id == id)
}

/// The sticker a project keeps under `file_name`, as
/// [`Sticker::file_name`] names it.
#[must_use]
pub fn sticker_of_file(file_name: &str) -> Option<&'static Sticker> {
    stickers()
        .into_iter()
        .find(|sticker| sticker.file_name() == file_name)
}

/// The stickers every word of `query` finds by name or tags, as
/// [`Search`] matches words, the closest first. An empty query is every
/// sticker, in shelf order.
#[must_use]
pub fn search(query: &str) -> Vec<&'static Sticker> {
    let search = Search::new(query);
    search.pick(stickers(), |search, sticker| {
        search.rank(sticker.name, &[&Words::new(sticker.tags)], &[])
    })
}

/// The sets the catalog holds, in its order: the shelf's categories.
#[must_use]
pub fn sets() -> Vec<&'static str> {
    let mut sets: Vec<&'static str> = Vec::new();
    for sticker in stickers() {
        if !sets.contains(&sticker.set) {
            sets.push(sticker.set);
        }
    }
    sets
}

/// The stickers of `set` (every set, when empty) that `query` finds, as
/// [`search`] finds them.
#[must_use]
pub fn search_in(query: &str, set: &str) -> Vec<&'static Sticker> {
    search(query)
        .into_iter()
        .filter(|sticker| set.is_empty() || sticker.set == set)
        .collect()
}

impl Sticker {
    /// What the sticker's file is.
    #[must_use]
    pub fn kind(&self) -> Kind {
        match self.art {
            Art::Drawn(_) => Kind::Drawn,
            Art::Png(_) => Kind::Picture,
            Art::Lottie(_) => Kind::Animation,
            Art::Webp(_) => Kind::AnimatedPicture,
        }
    }

    /// The sticker plays round: a Lottie animation or an animated picture.
    #[must_use]
    pub fn animated(&self) -> bool {
        matches!(self.kind(), Kind::Animation | Kind::AnimatedPicture)
    }

    /// The file name a project keeps this sticker under: `.json` for a
    /// Lottie animation, `.webp` for an animated picture, `.png` for the
    /// rest.
    #[must_use]
    pub fn file_name(&self) -> String {
        let extension = match self.art {
            Art::Lottie(_) => "json",
            Art::Webp(_) => "webp",
            Art::Drawn(_) | Art::Png(_) => "png",
        };
        format!("sticker-{}.{extension}", self.id)
    }

    /// The file a project keeps: a drawn sticker as a PNG [`STICKER_SIDE`]
    /// pixels square, one from a set as published.
    pub fn bytes(&self) -> Result<Vec<u8>, String> {
        match self.art {
            Art::Drawn(shape) => drawn_png(shape),
            Art::Png(bytes) | Art::Lottie(bytes) | Art::Webp(bytes) => Ok(bytes.to_vec()),
        }
    }

    /// Write the sticker's file into the project at `project`, unless it
    /// is there already, and return where it is kept, relative to the
    /// project: `Resources/` and [`Self::file_name`].
    pub fn write_into(&self, project: &std::path::Path) -> Result<String, String> {
        let stored = format!("Resources/{}", self.file_name());
        if !project.join(&stored).is_file() {
            let bytes = self.bytes()?;
            cutlass_files::folder_inside(project, "Resources")
                .and_then(|folder| {
                    cutlass_files::replace_here(&folder.join(self.file_name()), &bytes)
                })
                .map_err(|error| error.to_string())?;
        }
        Ok(stored)
    }

    /// The picture's width and height, in its own pixels.
    pub fn size(&self) -> Result<(u32, u32), String> {
        match self.art {
            Art::Drawn(_) => Ok((STICKER_SIDE, STICKER_SIDE)),
            Art::Png(png) => bundled::png_size(png),
            Art::Lottie(json) => {
                let animation = bundled::animation(json)?;
                let edge = |value: f64| value.round().clamp(1.0, f64::from(u32::MAX)) as u32;
                Ok((edge(animation.width()), edge(animation.height())))
            }
            Art::Webp(webp) => bundled::webp_size(webp),
        }
    }

    /// One play-through of an animation, in seconds. `None` for a still
    /// or an animation that does not read. Each file is read once, the
    /// first time it is asked for, so the shelf can ask every frame.
    #[must_use]
    pub fn seconds(&self) -> Option<f64> {
        match self.art {
            Art::Drawn(_) | Art::Png(_) => None,
            Art::Webp(webp) => sets::seconds_of(self.id, || bundled::webp_seconds(webp).ok()),
            Art::Lottie(json) => sets::seconds_of(self.id, || {
                bundled::animation(json)
                    .ok()
                    .map(|animation| animation.duration())
            }),
        }
    }

    /// The sticker `side` pixels square for the shelf, straight RGBA: a
    /// Lottie animation shows its still pose, an animated picture its
    /// first frame.
    pub fn rgba(&self, side: u32) -> Result<Vec<u8>, String> {
        match self.art {
            Art::Drawn(shape) => Ok(draw::rgba(shape, side)),
            Art::Png(png) => {
                let (width, height, rgba) = bundled::png_rgba(png)?;
                if width != height {
                    return Err("the sticker is not square".to_owned());
                }
                Ok(bundled::resample(&rgba, width, side))
            }
            Art::Lottie(json) => bundled::lottie_poster(json, side),
            Art::Webp(webp) => {
                let (width, height, rgba) = bundled::webp_first_rgba(webp)?;
                if width != height {
                    return Err("the sticker is not square".to_owned());
                }
                Ok(bundled::resample(&rgba, width, side))
            }
        }
    }
}

/// A drawn sticker as a PNG file, [`STICKER_SIDE`] pixels square.
fn drawn_png(shape: draw::Shape) -> Result<Vec<u8>, String> {
    use cutlass_encode::{
        CodecId, CodecParams, CpuFrame, Encoder, FrameInput, FrameTime, PixelFormat,
    };

    let side = STICKER_SIDE;
    let mut encoder = cutlass_png::PngEncoder::open(&CodecParams::video(CodecId::Png, side, side))
        .map_err(|error| error.to_string())?;
    let time = FrameTime::new(0, 1, 1).map_err(|error| error.to_string())?;
    let frame = CpuFrame::new(
        side,
        side,
        PixelFormat::Rgba8,
        draw::rgba(shape, side),
        time,
    )
    .map_err(|error| error.to_string())?;
    let packets = encoder
        .push_frame(&FrameInput::Cpu(frame))
        .map_err(|error| error.to_string())?;
    Ok(packets.into_iter().flat_map(|packet| packet.data).collect())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Once;

    use super::*;

    /// The sets the tests read: `CUTLASS_STICKER_SETS` when it names a
    /// folder (the website's `content/stickers`, to check every published
    /// sticker), else the few in `testdata/sets`.
    fn folder() -> PathBuf {
        std::env::var_os("CUTLASS_STICKER_SETS")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/sets"))
    }

    fn whole() -> bool {
        std::env::var_os("CUTLASS_STICKER_SETS").is_some()
    }

    fn ready() {
        static READ: Once = Once::new();
        READ.call_once(|| {
            let problems = load_sets(&folder());
            assert!(problems.is_empty(), "{problems:?}");
        });
    }

    #[cfg(unix)]
    #[test]
    fn a_sticker_is_not_written_through_a_link_in_the_project() {
        use std::os::unix::fs::symlink;
        ready();
        let folder = std::env::temp_dir().join(format!("cutlass-sticker-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let (project, home) = (folder.join("project"), folder.join("home"));
        std::fs::create_dir_all(project.join("Resources")).unwrap();
        std::fs::create_dir_all(&home).unwrap();
        let sticker = &stickers()[0];
        let file = project.join("Resources").join(sticker.file_name());
        // A link at nothing yet, where the sticker goes.
        symlink(home.join("startup"), &file).unwrap();
        sticker.write_into(&project).unwrap();
        assert!(!home.join("startup").exists());
        assert!(!file.is_symlink() && file.is_file());
        // The whole folder a link out of the project.
        std::fs::remove_dir_all(project.join("Resources")).unwrap();
        symlink(&home, project.join("Resources")).unwrap();
        assert!(sticker.write_into(&project).is_err());
        assert_eq!(std::fs::read_dir(&home).unwrap().count(), 0);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_kept_file_names_its_sticker_and_another_file_none() {
        ready();
        for item in stickers() {
            assert_eq!(sticker_of_file(&item.file_name()), Some(item));
        }
        assert_eq!(sticker_of_file("holiday.png"), None);
        assert_eq!(sticker_of_file("sticker-heart.json"), None);
    }

    #[test]
    fn every_sticker_has_an_id_a_source_and_a_license() {
        ready();
        let all = stickers();
        let mut ids: Vec<_> = all.iter().map(|sticker| sticker.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), all.len());
        let credits = credits();
        for item in &all {
            assert!(!item.source.is_empty() && !item.license.is_empty());
            assert_eq!(sticker(item.id), Some(*item));
            let extension = match item.kind() {
                Kind::Animation => ".json",
                Kind::AnimatedPicture => ".webp",
                Kind::Drawn | Kind::Picture => ".png",
            };
            assert!(item.file_name().ends_with(extension), "{}", item.id);
            assert!(
                item.set == OWN || credits.iter().any(|credit| credit.set == item.set),
                "{} has no credit",
                item.id
            );
        }
        assert_eq!(sticker("gone"), None);
    }

    #[test]
    fn the_drawn_stickers_need_no_set() {
        assert_eq!(DRAWN.len(), 8);
        assert!(DRAWN.iter().all(|item| item.kind() == Kind::Drawn));
        assert!(DRAWN.iter().all(|item| item.set == OWN));
    }

    #[test]
    fn the_sets_read_keep_their_source_and_license() {
        ready();
        let all = stickers();
        let of = |kind| all.iter().filter(move |item| item.kind() == kind);
        if whole() {
            assert_eq!(of(Kind::Picture).count(), 30);
            assert_eq!(of(Kind::Animation).count(), 16);
            assert_eq!(of(Kind::AnimatedPicture).count(), 10);
        } else {
            assert_eq!(of(Kind::Picture).count(), 1);
            assert_eq!(of(Kind::Animation).count(), 2);
            assert_eq!(of(Kind::AnimatedPicture).count(), 1);
        }
        for item in of(Kind::AnimatedPicture) {
            assert_eq!(item.set, OWN);
            assert_eq!(
                item.license,
                "Made for Cutlass; free to use in anything you make"
            );
            assert!(item.animated());
        }
        for item in of(Kind::Picture) {
            let code = item.id.strip_prefix("noto-").unwrap();
            assert_eq!(item.set, "Noto Emoji");
            assert_eq!(item.license, "Apache-2.0");
            assert!(
                item.source.starts_with(
                    "https://raw.githubusercontent.com/googlefonts/noto-emoji/41e31b11"
                )
            );
            assert!(
                item.source
                    .ends_with(&format!("/png/512/emoji_u{code}.png"))
            );
        }
        for item in of(Kind::Animation) {
            let code = item.id.strip_prefix("noto-anim-").unwrap();
            assert_eq!(item.set, "Noto Animated Emoji");
            assert_eq!(item.license, "CC-BY-4.0");
            assert_eq!(
                item.source,
                format!("https://fonts.gstatic.com/s/e/notoemoji/latest/{code}/lottie.json")
            );
        }
    }

    #[test]
    fn every_credit_carries_its_license_text() {
        ready();
        let credits = credits();
        assert_eq!(credits.len(), 2);
        let by = credits[0];
        assert_eq!(by.set, "Noto Animated Emoji");
        assert!(by.text.contains("Attribution 4.0 International"));
        let apache = credits[1];
        assert_eq!(apache.set, "Noto Emoji");
        assert!(apache.text.contains("Apache License"));
        assert!(apache.text.contains("Version 2.0"));
        for credit in credits {
            assert!(credit.link.starts_with("https://"));
            assert!(!credit.author.is_empty());
        }
    }

    #[test]
    fn search_matches_names_and_tags() {
        ready();
        assert_eq!(search("").len(), stickers().len());
        assert_eq!(search("HEART")[0].id, "heart");
        assert_eq!(search("wow")[0].id, "burst");
        assert!(search("nothing like this").is_empty());
        // Every word typed counts, in any order, and none inside another.
        assert_eq!(search("boom wow")[0].id, "burst");
        assert!(search("oom").iter().all(|item| item.id != "burst"));
        let fire: Vec<_> = search("fire").iter().map(|item| item.id).collect();
        // The one named just "Fire" comes before those with more to their name.
        assert_eq!(fire, ["noto-1f525", "cutlass-anim-fire", "noto-anim-1f525"]);
        assert!(search("animated").iter().all(|item| item.animated()));
        if whole() {
            assert_eq!(search("Animated").len(), 26);
            assert_eq!(search("rocket").len(), 2);
        }
    }

    #[test]
    fn the_png_is_a_square_picture() {
        let png = DRAWN[0].bytes().unwrap();
        assert_eq!(&png[1..4], b"PNG");
        assert_eq!(DRAWN[0].size(), Ok((STICKER_SIDE, STICKER_SIDE)));
        assert_eq!(bundled::png_size(&png), Ok((STICKER_SIDE, STICKER_SIDE)));
        assert_eq!(DRAWN[0].seconds(), None);
    }

    #[test]
    fn every_picture_is_a_square_png_that_draws() {
        ready();
        for item in stickers()
            .into_iter()
            .filter(|item| item.kind() == Kind::Picture)
        {
            let bytes = item.bytes().unwrap();
            assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "{}", item.id);
            assert_eq!(item.size(), Ok((512, 512)), "{}", item.id);
            assert_eq!(item.seconds(), None);
            let poster = item.rgba(32).unwrap();
            assert_eq!(poster.len(), 32 * 32 * 4);
            let seen = poster
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[3] > 200)
                .count();
            assert!(seen > 32 * 32 / 8, "{} is nearly clear: {seen}", item.id);
            // Its corner is clear, as an emoji's is.
            assert_eq!(poster[3], 0, "{}", item.id);
        }
    }

    #[test]
    fn every_animation_reads_draws_and_moves() {
        ready();
        for item in stickers()
            .into_iter()
            .filter(|item| item.kind() == Kind::Animation)
        {
            let bytes = item.bytes().unwrap();
            let animation = cutlass_lottie::Animation::parse(&bytes).unwrap();
            let seconds = item.seconds().unwrap();
            assert!((0.3..=5.0).contains(&seconds), "{} {seconds}", item.id);
            let (width, height) = item.size().unwrap();
            assert!(width >= 512 && width == height, "{}", item.id);
            let poster = item.rgba(48).unwrap();
            let seen = poster
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[3] > 200)
                .count();
            assert!(seen > 48 * 48 / 10, "{} is nearly clear: {seen}", item.id);
            // Two moments a quarter of a round apart are not the same picture.
            let at = |share: f64| {
                let frame = animation.frame_at(seconds * share);
                bundled::frame_rgba(&animation, frame, 48).unwrap()
            };
            assert_ne!(at(0.25), at(0.5), "{} does not move", item.id);
        }
    }

    #[test]
    fn every_animated_picture_reads_draws_and_moves() {
        use cutlass_decode::{CodecId, CodecParams, Decoder, Packet};

        ready();
        for item in stickers()
            .into_iter()
            .filter(|item| item.kind() == Kind::AnimatedPicture)
        {
            let bytes = item.bytes().unwrap();
            assert_eq!(&bytes[8..12], b"WEBP", "{}", item.id);
            let seconds = item.seconds().unwrap();
            assert!((0.5..=5.0).contains(&seconds), "{} {seconds}", item.id);
            assert_eq!(item.size(), Ok((512, 512)), "{}", item.id);
            let poster = item.rgba(48).unwrap();
            let seen = poster
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[3] > 200)
                .count();
            assert!(seen > 48 * 48 / 10, "{} is nearly clear: {seen}", item.id);
            assert_eq!(poster[3], 0, "{} has no clear corner", item.id);
            let mut decoder =
                cutlass_webp::WebpDecoder::open(&CodecParams::video(CodecId::Webp, 0, 0)).unwrap();
            let frames = decoder
                .decode_picture(&Packet::video(bytes, 0, 0, 0, true))
                .unwrap();
            let length: i64 = frames.iter().map(|frame| frame.duration).sum();
            assert_eq!(length, (seconds * 1000.0).round() as i64, "{}", item.id);
            let middle = frames.len() / 2;
            assert_ne!(
                frames[0].image.samples, frames[middle].image.samples,
                "{} does not move",
                item.id
            );
        }
    }

    #[test]
    fn the_shelf_files_its_stickers_by_set_and_finds_them() {
        ready();
        let sets = sets();
        assert_eq!(sets, ["Cutlass", "Noto Animated Emoji", "Noto Emoji"]);
        for set in &sets {
            let filed = search_in("", set);
            assert!(!filed.is_empty(), "{set}");
            assert!(filed.iter().all(|sticker| sticker.set == *set));
        }
        assert_eq!(search_in("", "").len(), stickers().len());
        assert!(
            search_in("heart", "Cutlass")
                .iter()
                .any(|s| s.id == "heart")
        );
        assert!(search_in("zzzz", "").is_empty());
    }

    /// A scratch folder of sets, read apart from the shared catalog the
    /// other tests read.
    fn scratch(name: &str) -> PathBuf {
        let folder = std::env::temp_dir().join(format!(
            "cutlass-sticker-sets-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn a_set_that_does_not_read_is_left_out_and_said() {
        let folder = scratch("bad");
        std::fs::create_dir_all(folder.join("broken")).unwrap();
        std::fs::write(folder.join("broken/set.json"), "{").unwrap();
        // Named for another set than its folder.
        std::fs::create_dir_all(folder.join("other")).unwrap();
        std::fs::write(
            folder.join("other/set.json"),
            r#"{"format":1,"id":"else","name":"E","author":"A","license":"MIT","link":"https://e","stickers":[]}"#,
        )
        .unwrap();
        // A sticker whose file leaves the folder, one of the wrong kind, and
        // one whose id is a drawn sticker's.
        std::fs::create_dir_all(folder.join("odd")).unwrap();
        std::fs::write(folder.join("odd/a.png"), b"x").unwrap();
        std::fs::write(
            folder.join("odd/set.json"),
            r#"{"format":1,"id":"odd","name":"Odd","author":"A","license":"MIT","link":"https://o","stickers":[
                {"id":"odd-1","name":"One","kind":"picture","file":"../a.png"},
                {"id":"odd-2","name":"Two","kind":"animation","file":"a.png"},
                {"id":"heart","name":"Heart","kind":"picture","file":"a.png"}]}"#,
        )
        .unwrap();
        // A half-installed set beside them is not read.
        std::fs::create_dir_all(folder.join(".noto-1.partial")).unwrap();
        let (read, problems) = sets::read_folder(&folder);
        assert!(read.is_empty());
        assert_eq!(problems.len(), 5, "{problems:?}");
        let _ = std::fs::remove_dir_all(&folder);
    }
}
