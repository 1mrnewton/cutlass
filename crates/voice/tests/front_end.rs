//! The English front end on the real dictionary and network, when they
//! are beside the repository in `local-files/kokoro-82m` (CMUdict's
//! `cmudict.dict` and g2p_en's `checkpoint20.npz`). Without them the test
//! says so and passes.

use std::path::{Path, PathBuf};

use cutlass_ml::weights::Weights;
use cutlass_voice::text::g2p::G2p;
use cutlass_voice::text::lexicon::{Lexicon, arpabet};
use cutlass_voice::{Accent, Phonemizer};

fn folder() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../local-files/kokoro-82m");
    (dir.join("cmudict.dict").is_file() && dir.join("checkpoint20.npz").is_file()).then_some(dir)
}

#[test]
fn the_network_spells_as_g2p_en_does() {
    let Some(dir) = folder() else {
        return;
    };
    let g2p = G2p::new(&Weights::read(&dir.join("checkpoint20.npz")).unwrap()).unwrap();
    // From g2p_en's own predict (c6439c2) on the same file, in numpy.
    for (word, want) in [
        ("activationist", "AE2 K T IH0 V EY1 SH AH0 N IH0 S T"),
        ("kokoro", "K OW0 K AO1 R OW0"),
        ("cutlass", "K AH1 T L AH0 S"),
        ("zorbulent", "Z AO1 R B AH0 L AH0 N T"),
        ("timeline", "T AY1 M L AY2 N"),
        ("flibbertigibbet", "F L IH1 B ER0 T IH0 JH AH0 T"),
    ] {
        assert_eq!(g2p.predict(word).unwrap(), arpabet(want).unwrap(), "{word}");
    }
    assert!(g2p.predict("").unwrap().is_empty());
}

#[test]
fn a_sentence_reads_through_the_whole_front_end() {
    let Some(dir) = folder() else {
        return;
    };
    let lexicon = Lexicon::parse(&std::fs::read_to_string(dir.join("cmudict.dict")).unwrap());
    assert!(lexicon.len() > 120_000);
    let g2p = G2p::new(&Weights::read(&dir.join("checkpoint20.npz")).unwrap()).unwrap();
    let mut us = Phonemizer::new(lexicon, Some(g2p), Accent::American);
    assert_eq!(
        us.phonemes("Dr. Smith paid $3.50 for the zorbulent widget."),
        "dˈɑktəɹ smˈɪθ pˈAd θɹˈi dˈɑləɹz ənd fˈɪfti sˈɛnts fɔɹ ðə zˈɔɹbələnt wˈɪʤɪt."
    );
    us.set_accent(Accent::British);
    assert_eq!(us.phonemes("The car is near."), "ðə kˈɑː ɪz nˈɪə.");
}
