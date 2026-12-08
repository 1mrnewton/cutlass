use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use cutlass_download::{Checksum, Head, Transport};
use cutlass_session::Micros;
use ring::signature::{Ed25519KeyPair, KeyPair};

use super::*;
use crate::tests::{Roots, Temp, read_test_sticker_sets};

const BASE: &str = "https://content.test";

/// Files by URL; a URL it does not hold answers as the network would
/// when it is away.
#[derive(Default)]
struct Server(Mutex<HashMap<String, Vec<u8>>>);

impl Server {
    fn put(&self, path: &str, bytes: &[u8]) {
        self.0
            .lock()
            .unwrap()
            .insert(format!("{BASE}/{path}"), bytes.to_vec());
    }
}

impl Transport for Server {
    fn head(&self, url: &str) -> Result<Head, String> {
        let files = self.0.lock().unwrap();
        let file = files.get(url).ok_or("offline")?;
        Ok(Head {
            length: Some(file.len() as u64),
            ranges: true,
        })
    }

    fn get(
        &self,
        url: &str,
        _range: Option<(u64, u64)>,
        sink: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<(), String> {
        let bytes = self.0.lock().unwrap().get(url).cloned().ok_or("offline")?;
        for chunk in bytes.chunks(4096) {
            if !sink(chunk) {
                break;
            }
        }
        Ok(())
    }
}

fn signer() -> Ed25519KeyPair {
    let rng = ring::rand::SystemRandom::new();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
    Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap()
}

fn signed(signer: &Ed25519KeyPair, json: &str) -> Vec<u8> {
    let hex: String = signer
        .sign(json.as_bytes())
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{hex}\n{json}").into_bytes()
}

fn test_sets() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../stickers/testdata/sets")
}

/// Publish set `zz-extra` (one animated sticker, `zz-extra-fire`) on
/// `server` with a signed index naming it.
fn publish_extra(server: &Server, signer: &Ed25519KeyPair) {
    let fire = fs::read(test_sets().join("cutlass/fire.webp")).unwrap();
    let sha = |bytes: &[u8]| Checksum::of(bytes).to_hex();
    let manifest = format!(
        r#"{{"format":1,"id":"zz-extra","name":"Extra","version":"1","author":"Someone","license":"CC0-1.0","link":"https://example.test","stickers":[{{"id":"zz-extra-fire","name":"Extra fire","tags":"flame","kind":"animated-picture","file":"fire.webp"}}],"files":[{{"path":"fire.webp","sha256":"{}","bytes":{}}}]}}"#,
        sha(&fire),
        fire.len()
    );
    server.put("stickers/zz-extra/1/fire.webp", &fire);
    server.put("stickers/zz-extra/1/set.json", manifest.as_bytes());
    let index = format!(
        r#"{{"format":1,"published":"2026-12-08","sticker_sets":[{{"id":"zz-extra","name":"Extra","version":"1","author":"Someone","license":"CC0-1.0","stickers":1,"bytes":{},"manifest":{{"path":"stickers/zz-extra/1/set.json","sha256":"{}","bytes":{}}}}}]}}"#,
        fire.len(),
        sha(manifest.as_bytes()),
        manifest.len()
    );
    server.put(cutlass_content::INDEX_PATH, &signed(signer, &index));
}

/// A content folder holding the test sets, as if they were downloaded.
fn content_with_test_sets(temp: &Temp) -> std::path::PathBuf {
    let content = temp.path.join("Content");
    for set in ["cutlass", "noto-emoji", "noto-emoji-animation"] {
        let to = content.join(cutlass_content::STICKER_SETS).join(set);
        fs::create_dir_all(&to).unwrap();
        for entry in fs::read_dir(test_sets().join(set)).unwrap() {
            let entry = entry.unwrap();
            fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
    content
}

fn is_on_shelf(id: &str) -> bool {
    crate::phone_stickers()
        .iter()
        .any(|sticker| sticker.id == id)
}

#[test]
fn a_downloaded_set_is_on_the_shelf_places_as_a_sticker_and_goes_when_removed() {
    // The catalog is the process's: hold it while it holds the extra set.
    let catalog = read_test_sticker_sets();
    let temp = Temp::new();
    let signer = signer();
    let key: [u8; 32] = signer.public_key().as_ref().try_into().unwrap();
    let library = Library::from(BASE, key, content_with_test_sets(&temp));
    let server = Server::default();

    // No index yet: the folder's sets, known by id; nothing to download.
    let offered = offered_sticker_sets(&library);
    assert_eq!(offered.len(), 3);
    assert!(
        offered
            .iter()
            .all(|set| set.installed.is_some() && !set.update)
    );
    assert!(matches!(
        download_sticker_set(&library, &server, "zz-extra", &|| false, &|_| {}),
        Err(FfiError::Refused { .. })
    ));
    // Offline: refused, and nothing changes.
    assert!(refresh_sticker_index(&library, &server).is_err());
    assert_eq!(offered_sticker_sets(&library).len(), 3);

    publish_extra(&server, &signer);
    refresh_sticker_index(&library, &server).unwrap();
    let offered = offered_sticker_sets(&library);
    assert_eq!(offered[0].id, "zz-extra");
    assert_eq!(offered[0].name, "Extra");
    assert_eq!(offered[0].author, "Someone");
    assert_eq!(offered[0].license, "CC0-1.0");
    assert_eq!(offered[0].stickers, 1);
    assert_eq!(offered[0].installed, None);
    assert_eq!(offered.len(), 4);

    // A set not offered, and a stopped download, leave nothing.
    assert!(download_sticker_set(&library, &server, "nope", &|| false, &|_| {}).is_err());
    assert!(!download_sticker_set(&library, &server, "zz-extra", &|| true, &|_| {}).unwrap());
    assert_eq!(offered_sticker_sets(&library)[0].installed, None);
    assert!(!is_on_shelf("zz-extra-fire"));

    let heard = Mutex::new(Vec::new());
    let landed = download_sticker_set(&library, &server, "zz-extra", &|| false, &|done| {
        heard.lock().unwrap().push(done);
    })
    .unwrap();
    assert!(landed);
    assert_eq!(heard.lock().unwrap().last(), Some(&1.0));
    assert_eq!(
        offered_sticker_sets(&library)[0].installed.as_deref(),
        Some("1")
    );
    let shelf = crate::phone_stickers_in("", "Extra");
    assert_eq!(shelf.len(), 1);
    assert_eq!(shelf[0].id, "zz-extra-fire");
    assert!(shelf[0].animated);
    assert!(crate::sticker_poster("zz-extra-fire", 64).is_some());

    // It places as a drawn sticker does, lasting whole rounds.
    let roots = Roots::new(&temp);
    let mut host = roots.create();
    let placed = host.add_sticker("zz-extra-fire", Micros(0)).unwrap();
    let (segment, track) = crate::clip::locate(host.draft(), &placed).unwrap();
    assert_eq!(track.kind, crate::TrackType::Sticker);
    let seconds = cutlass_stickers::sticker("zz-extra-fire")
        .unwrap()
        .seconds();
    assert!(seconds.is_some());
    assert_eq!(
        segment.target.duration,
        cutlass_editor::sticker_length(seconds)
    );

    // Offline again: the kept index still lists it.
    let offline = Server::default();
    assert!(refresh_sticker_index(&library, &offline).is_err());
    assert_eq!(offered_sticker_sets(&library).len(), 4);

    // Removed: off the shelf, offered again, and the project keeps its copy.
    remove_sticker_set(&library, "zz-extra").unwrap();
    assert!(!is_on_shelf("zz-extra-fire"));
    assert_eq!(offered_sticker_sets(&library)[0].installed, None);
    assert!(host.add_sticker("zz-extra-fire", Micros(0)).is_err());
    assert!(crate::clip::locate(host.draft(), &placed).is_some());
    assert!(
        roots
            .project()
            .join("Resources/sticker-zz-extra-fire.webp")
            .is_file()
    );
    drop(catalog);
}

#[test]
fn a_set_id_that_is_not_a_plain_name_is_refused() {
    let temp = Temp::new();
    let library = Library::from(BASE, [0; 32], temp.path.join("Content"));
    fs::create_dir_all(temp.path.join("Content/keep")).unwrap();
    assert!(remove_sticker_set(&library, "../keep").is_err());
    assert!(remove_sticker_set(&library, "").is_err());
    assert!(temp.path.join("Content/keep").is_dir());
}

#[test]
fn the_library_is_the_cutlass_folders_content() {
    let temp = Temp::new();
    let home = Home::at(temp.path.clone()).unwrap();
    assert_eq!(
        content_library(&home).sticker_sets(),
        temp.path.join("Content").join("Sticker sets")
    );
}

/// The real index and the smallest set it offers, over the network:
/// `cargo test -p cutlass-ffi live_sticker_sets -- --ignored`.
#[test]
#[ignore = "needs the network and assets.cutlass.sh"]
fn live_sticker_sets_list_download_and_come_off() {
    let catalog = read_test_sticker_sets();
    let temp = Temp::new();
    let library = Library::new(temp.path.join("Content"));
    let http = crate::Http::new();
    refresh_sticker_index(&library, &http).unwrap();
    let offered = offered_sticker_sets(&library);
    assert!(!offered.is_empty());
    let smallest = offered.iter().min_by_key(|set| set.bytes).unwrap();
    assert!(download_sticker_set(&library, &http, &smallest.id, &|| false, &|_| {}).unwrap());
    let on_shelf = crate::phone_stickers_in("", &smallest.name);
    assert_eq!(on_shelf.len(), smallest.stickers as usize);
    remove_sticker_set(&library, &smallest.id).unwrap();
    assert!(crate::phone_stickers_in("", &smallest.name).is_empty());
    // Leave the catalog as the other tests read it.
    cutlass_stickers::load_sets(&test_sets());
    drop(catalog);
}
