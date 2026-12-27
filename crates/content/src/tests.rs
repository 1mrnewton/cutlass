use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use cutlass_download::{Checksum, Head, Transport};
use ring::signature::{Ed25519KeyPair, KeyPair};

use super::*;

const BASE: &str = "https://content.test";

/// Files by URL, and every URL asked for.
#[derive(Default)]
struct Files {
    files: Mutex<HashMap<String, Vec<u8>>>,
    asked: Mutex<Vec<String>>,
}

impl Files {
    fn put(&self, path: &str, bytes: &[u8]) {
        self.files
            .lock()
            .unwrap()
            .insert(format!("{BASE}/{path}"), bytes.to_vec());
    }

    fn take(&self, path: &str) {
        self.files.lock().unwrap().remove(&format!("{BASE}/{path}"));
    }
}

impl Transport for Files {
    fn head(&self, url: &str) -> Result<Head, String> {
        let files = self.files.lock().unwrap();
        let file = files.get(url).ok_or("404")?;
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
        self.asked.lock().unwrap().push(url.to_owned());
        let bytes = self.files.lock().unwrap().get(url).cloned().ok_or("404")?;
        for chunk in bytes.chunks(7) {
            if !sink(chunk) {
                break;
            }
        }
        Ok(())
    }
}

struct Signer(Ed25519KeyPair);

impl Signer {
    fn new() -> Self {
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        Self(Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap())
    }

    fn key(&self) -> [u8; 32] {
        self.0.public_key().as_ref().try_into().unwrap()
    }

    fn signed(&self, json: &str) -> Vec<u8> {
        let signature = self.0.sign(json.as_bytes());
        let hex: String = signature
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        format!("{hex}\n{json}").into_bytes()
    }
}

fn sha(bytes: &[u8]) -> String {
    Checksum::of(bytes).to_hex()
}

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("cutlass-content-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    root
}

/// A set `id` at `version` holding `files`, published on `server`; its
/// index entry back.
fn publish_set(server: &Files, id: &str, version: &str, files: &[(&str, &[u8])]) -> String {
    let listed: Vec<String> = files
        .iter()
        .map(|(name, bytes)| {
            server.put(&format!("stickers/{id}/{version}/{name}"), bytes);
            format!(
                r#"{{"path":"{name}","sha256":"{}","bytes":{}}}"#,
                sha(bytes),
                bytes.len()
            )
        })
        .collect();
    let manifest = format!(
        r#"{{"format":1,"id":"{id}","name":"{id}","version":"{version}","stickers":[],"files":[{}]}}"#,
        listed.join(",")
    );
    server.put(
        &format!("stickers/{id}/{version}/set.json"),
        manifest.as_bytes(),
    );
    let total: usize = files.iter().map(|(_, bytes)| bytes.len()).sum();
    format!(
        r#"{{"id":"{id}","name":"{id}","version":"{version}","author":"A","license":"MIT","stickers":{},"bytes":{total},"manifest":{{"path":"stickers/{id}/{version}/set.json","sha256":"{}","bytes":{}}}}}"#,
        files.len(),
        sha(manifest.as_bytes()),
        manifest.len()
    )
}

fn index_json(sets: &[String]) -> String {
    index_published("2026-12-07", sets)
}

fn index_published(at: &str, sets: &[String]) -> String {
    format!(
        r#"{{"format":1,"published":"{at}","sticker_sets":[{}]}}"#,
        sets.join(",")
    )
}

#[test]
fn an_index_is_taken_only_with_its_own_signature() {
    let signer = Signer::new();
    let json = index_json(&[]);
    let signed = signer.signed(&json);
    assert_eq!(
        read_signed(&signed, &signer.key())
            .unwrap()
            .sticker_sets
            .len(),
        0
    );

    // Another key's signature.
    let other = Signer::new();
    assert!(matches!(
        read_signed(&other.signed(&json), &signer.key()),
        Err(ContentError::Untrusted(_))
    ));
    // The same signature over other bytes.
    let mut changed = signed.clone();
    let last = changed.len() - 2;
    changed[last] = b' ';
    assert!(matches!(
        read_signed(&changed, &signer.key()),
        Err(ContentError::Untrusted(_))
    ));
    // No signature line, or not hex.
    assert!(read_signed(json.as_bytes(), &signer.key()).is_err());
    assert!(read_signed(format!("zz\n{json}").as_bytes(), &signer.key()).is_err());
}

#[test]
fn a_later_index_format_is_refused() {
    let signer = Signer::new();
    let signed = signer.signed(r#"{"format":2,"published":"x","sticker_sets":[]}"#);
    assert!(matches!(
        read_signed(&signed, &signer.key()),
        Err(ContentError::Bad(_))
    ));
}

#[test]
fn the_shipped_key_is_the_publishers() {
    // The key the publish script signs with, as raw Ed25519.
    let hex: String = PUBLIC_KEY
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(
        hex,
        "e6fc5b14aa54c5873e4b1d8008e8010bc3051fec81091fcf0034b3e8eb5f665a"
    );
}

#[test]
fn a_fetched_index_is_kept_and_read_back_without_the_network() {
    let signer = Signer::new();
    let server = Files::default();
    let entry = publish_set(&server, "noto", "1", &[("a.png", b"pixels")]);
    server.put(INDEX_PATH, &signer.signed(&index_json(&[entry])));
    let root = scratch("refresh");
    let library = Library::from(BASE, signer.key(), root.clone());
    assert_eq!(library.cached(), None);

    let index = library.refresh(&server).unwrap();
    assert_eq!(index.sticker_set("noto").unwrap().stickers, 1);
    assert_eq!(library.cached(), Some(index.clone()));

    // A bad index on the server leaves the kept one as it was.
    server.put(INDEX_PATH, &Signer::new().signed(&index_json(&[])));
    assert!(library.refresh(&server).is_err());
    assert_eq!(library.cached(), Some(index));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn an_older_index_served_again_does_not_replace_the_kept_one() {
    let signer = Signer::new();
    let server = Files::default();
    let old = publish_set(&server, "noto", "1", &[("a.png", b"withdrawn")]);
    let new = publish_set(&server, "noto", "2", &[("a.png", b"pixels")]);
    let serve = |at: &str, set: &String| {
        let json = index_published(at, std::slice::from_ref(set));
        server.put(INDEX_PATH, &signer.signed(&json));
    };
    let version = |index: Index| index.sticker_sets[0].version.clone();
    let root = scratch("replay");
    let library = Library::from(BASE, signer.key(), root.clone());

    serve("2026-12-08T09:00:00.000Z", &new);
    assert_eq!(version(library.refresh(&server).unwrap()), "2");
    // An hour older, and signed by the publisher all the same.
    serve("2026-12-08T08:00:00.000Z", &old);
    assert_eq!(version(library.refresh(&server).unwrap()), "2");
    assert_eq!(version(library.cached().unwrap()), "2");

    // A later one is taken, though it offers an earlier version: the
    // publisher may take a version back.
    serve("2026-12-08T10:00:00.000Z", &old);
    assert_eq!(version(library.refresh(&server).unwrap()), "1");
    assert_eq!(version(library.cached().unwrap()), "1");

    // A kept file that no longer checks holds nothing back.
    fs::write(root.join(INDEX_PATH), b"damaged").unwrap();
    serve("2026-12-08T08:00:00.000Z", &new);
    assert_eq!(version(library.refresh(&server).unwrap()), "2");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_set_installs_whole_and_lists_as_installed() {
    let signer = Signer::new();
    let server = Files::default();
    let entry = publish_set(
        &server,
        "noto",
        "1",
        &[("a.png", b"pixels"), ("LICENSE", b"Apache")],
    );
    server.put(INDEX_PATH, &signer.signed(&index_json(&[entry])));
    let root = scratch("install");
    let library = Library::from(BASE, signer.key(), root.clone());
    let index = library.refresh(&server).unwrap();
    let heard = Mutex::new(Vec::new());
    let folder = library
        .install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|part| {
            heard.lock().unwrap().push(part);
        })
        .unwrap();
    assert_eq!(folder, root.join(STICKER_SETS).join("noto"));
    assert_eq!(fs::read(folder.join("a.png")).unwrap(), b"pixels");
    assert_eq!(fs::read(folder.join("LICENSE")).unwrap(), b"Apache");
    assert!(folder.join("set.json").is_file());
    assert_eq!(heard.lock().unwrap().last(), Some(&1.0));
    assert_eq!(
        library.installed(),
        vec![Installed {
            id: "noto".to_owned(),
            version: "1".to_owned()
        }]
    );
    // Nothing is left aside.
    let names: Vec<_> = fs::read_dir(root.join(STICKER_SETS))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, vec![std::ffi::OsString::from("noto")]);

    library.remove_sticker_set("noto").unwrap();
    assert!(library.installed().is_empty());
    library.remove_sticker_set("noto").unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_file_that_does_not_match_leaves_nothing_and_keeps_the_old_set() {
    let signer = Signer::new();
    let server = Files::default();
    let first = publish_set(&server, "noto", "1", &[("a.png", b"one")]);
    server.put(INDEX_PATH, &signer.signed(&index_json(&[first])));
    let root = scratch("mismatch");
    let library = Library::from(BASE, signer.key(), root.clone());
    let index = library.refresh(&server).unwrap();
    library
        .install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|_| {})
        .unwrap();

    // Version 2's file is swapped after it was listed.
    let second = publish_set(&server, "noto", "2", &[("a.png", b"two")]);
    server.put("stickers/noto/2/a.png", b"tw0");
    server.put(INDEX_PATH, &signer.signed(&index_json(&[second])));
    let index = library.refresh(&server).unwrap();
    let error = library
        .install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|_| {})
        .unwrap_err();
    assert!(matches!(error, ContentError::Untrusted(_)), "{error}");
    let folder = root.join(STICKER_SETS).join("noto");
    assert_eq!(fs::read(folder.join("a.png")).unwrap(), b"one");
    assert_eq!(library.installed()[0].version, "1");
    assert_eq!(fs::read_dir(root.join(STICKER_SETS)).unwrap().count(), 1);

    // Put right, version 2 replaces version 1.
    server.put("stickers/noto/2/a.png", b"two");
    library
        .install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|_| {})
        .unwrap();
    assert_eq!(fs::read(folder.join("a.png")).unwrap(), b"two");
    assert_eq!(library.installed()[0].version, "2");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_changed_set_list_or_a_missing_file_is_refused() {
    let signer = Signer::new();
    let server = Files::default();
    let entry = publish_set(&server, "noto", "1", &[("a.png", b"one")]);
    server.put(INDEX_PATH, &signer.signed(&index_json(&[entry])));
    let root = scratch("refused");
    let library = Library::from(BASE, signer.key(), root.clone());
    let index = library.refresh(&server).unwrap();

    server.take("stickers/noto/1/a.png");
    assert!(matches!(
        library.install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|_| {}),
        Err(ContentError::Fetch(_))
    ));
    server.put("stickers/noto/1/set.json", br#"{"format":1}"#);
    assert!(matches!(
        library.install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|_| {}),
        Err(ContentError::Untrusted(_))
    ));
    assert!(library.installed().is_empty());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_file_name_that_leaves_the_folder_is_refused() {
    let signer = Signer::new();
    let server = Files::default();
    let entry = publish_set(&server, "noto", "1", &[("../escape", b"x")]);
    server.put(INDEX_PATH, &signer.signed(&index_json(&[entry])));
    let root = scratch("escape");
    let library = Library::from(BASE, signer.key(), root.clone());
    let index = library.refresh(&server).unwrap();
    assert!(matches!(
        library.install_sticker_set(&server, &index.sticker_sets[0], &|| false, &|_| {}),
        Err(ContentError::Bad(_))
    ));
    assert!(!root.join("escape").exists());
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_stopped_install_leaves_nothing() {
    let signer = Signer::new();
    let server = Files::default();
    let entry = publish_set(&server, "noto", "1", &[("a.png", b"one")]);
    server.put(INDEX_PATH, &signer.signed(&index_json(&[entry])));
    let root = scratch("stopped");
    let library = Library::from(BASE, signer.key(), root.clone());
    let index = library.refresh(&server).unwrap();
    assert_eq!(
        library.install_sticker_set(&server, &index.sticker_sets[0], &|| true, &|_| {}),
        Err(ContentError::Stopped)
    );
    assert!(library.installed().is_empty());
    assert_eq!(fs::read_dir(root.join(STICKER_SETS)).unwrap().count(), 0);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn the_offered_sets_follow_the_index_then_the_folder() {
    let signer = Signer::new();
    let server = Files::default();
    let a = publish_set(&server, "a", "2", &[("a.png", b"a")]);
    let b = publish_set(&server, "b", "1", &[("b.png", b"b")]);
    server.put(INDEX_PATH, &signer.signed(&index_json(&[a, b])));
    let root = scratch("offered");
    let library = Library::from(BASE, signer.key(), root.clone());
    let index = library.refresh(&server).unwrap();
    let installed = [
        Installed {
            id: "a".to_owned(),
            version: "1".to_owned(),
        },
        Installed {
            id: "gone".to_owned(),
            version: "3".to_owned(),
        },
    ];

    let sets = offered_sets(Some(&index), &installed);
    let ids: Vec<&str> = sets.iter().map(|set| set.id.as_str()).collect();
    assert_eq!(ids, ["a", "b", "gone"]);
    assert_eq!(sets[0].installed.as_deref(), Some("1"));
    assert!(sets[0].update);
    assert_eq!(
        (sets[1].installed.as_deref(), sets[1].update),
        (None, false)
    );
    assert_eq!(sets[1].stickers, 1);
    assert_eq!((sets[2].name.as_str(), sets[2].update), ("gone", false));

    // No index yet: only the folder's, none with an update.
    let sets = offered_sets(None, &installed);
    assert_eq!(sets.len(), 2);
    assert!(
        sets.iter()
            .all(|set| !set.update && set.installed.is_some())
    );
    assert!(offered_sets(None, &[]).is_empty());
    let _ = fs::remove_dir_all(&root);
}
