//! What a timeline store keeps in memory, inside a limit.
//!
//! The timeline names everything it shows, most wanted first, each time it
//! draws. What it shows is never pushed out by something else it shows:
//! when it all does not fit, the most wanted part that does is kept and the
//! rest is left out, and stays out while the same things are shown. Without
//! that a worker filling the store would read what it dropped again and
//! again.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::Hash;

pub(crate) struct Kept<K, V> {
    /// Each value with its bytes.
    stored: HashMap<K, (V, usize)>,
    /// The stored keys, oldest first.
    order: VecDeque<K>,
    bytes: usize,
    max_count: usize,
    max_bytes: usize,
    /// What the timeline shows, most wanted first.
    view: Vec<K>,
    /// The bytes of what was dropped though it is shown.
    dropped: HashMap<K, usize>,
    /// What is shown and has no room beside what is wanted more.
    out: HashSet<K>,
}

impl<K: Clone + Eq + Hash, V> Kept<K, V> {
    pub(crate) fn new(max_count: usize, max_bytes: usize) -> Self {
        Self {
            stored: HashMap::new(),
            order: VecDeque::new(),
            bytes: 0,
            max_count,
            max_bytes,
            view: Vec::new(),
            dropped: HashMap::new(),
            out: HashSet::new(),
        }
    }

    pub(crate) fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.stored.get(key).map(|(value, _)| value)
    }

    /// The timeline shows `view` now, most wanted first.
    pub(crate) fn look(&mut self, view: Vec<K>) {
        self.view = view;
        if !self.dropped.is_empty() {
            let shown: HashSet<&K> = self.view.iter().collect();
            self.dropped.retain(|key, _| shown.contains(key));
        }
        self.fit();
    }

    /// Whether `key` is shown and left out for want of room.
    pub(crate) fn left_out<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.out.contains(key)
    }

    /// Store `value`, `bytes` large, as the newest, and answer the keys
    /// dropped to make room: the oldest not shown, then what is left out,
    /// which may be this one.
    pub(crate) fn store(&mut self, key: K, value: V, bytes: usize) -> Vec<K> {
        self.dropped.remove(&key);
        self.bytes = self.bytes.saturating_add(bytes);
        if let Some((_, old)) = self.stored.insert(key.clone(), (value, bytes)) {
            self.bytes = self.bytes.saturating_sub(old);
            self.order.retain(|kept| kept != &key);
        }
        self.order.push_back(key);
        let mut gone = Vec::new();
        if !self.over() {
            return gone;
        }
        self.fit();
        let fits: HashSet<&K> = self
            .view
            .iter()
            .filter(|key| !self.out.contains(*key))
            .collect();
        while self.over() {
            // What fits is within the limits, so something else is stored.
            let Some(oldest) = self
                .order
                .iter()
                .position(|key| !fits.contains(&key))
                .and_then(|at| self.order.remove(at))
            else {
                break;
            };
            if let Some((_, bytes)) = self.stored.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(bytes);
                if self.out.contains(&oldest) {
                    self.dropped.insert(oldest.clone(), bytes);
                }
            }
            gone.push(oldest);
        }
        gone
    }

    fn over(&self) -> bool {
        self.stored.len() > self.max_count || self.bytes > self.max_bytes
    }

    /// Find what of the view is left out: from the first that does not fit
    /// beside those before it on. One whose size is not known yet counts as
    /// nothing, so the view settles as its sizes become known.
    fn fit(&mut self) {
        self.out.clear();
        if self.dropped.is_empty() && !self.over() && self.view.len() <= self.max_count {
            return;
        }
        let mut seen = HashSet::new();
        let (mut count, mut bytes, mut full) = (0_usize, 0_usize, false);
        for key in &self.view {
            if !seen.insert(key) {
                continue;
            }
            let size = match self.stored.get(key) {
                Some((_, size)) => *size,
                None => self.dropped.get(key).copied().unwrap_or(0),
            };
            // One too large for the store alone does not shut out the rest.
            if size > self.max_bytes {
                self.out.insert(key.clone());
                continue;
            }
            let with = bytes.saturating_add(size);
            full = full || count >= self.max_count || with > self.max_bytes;
            if full {
                self.out.insert(key.clone());
            } else {
                count += 1;
                bytes = with;
            }
        }
    }
}

#[cfg(test)]
impl<K: Clone + Eq + Hash, V> Kept<K, V> {
    /// The stored keys, oldest first.
    pub(crate) fn keys(&self) -> Vec<K> {
        self.order.iter().cloned().collect()
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Store what of the view is neither stored nor left out, until nothing
    /// is, as a worker does. Answers what was read, in order.
    fn fill(kept: &mut Kept<u32, ()>, view: &[u32], size: impl Fn(u32) -> usize) -> Vec<u32> {
        let mut read = Vec::new();
        // Shown again and again, as a timeline that waits for more is.
        loop {
            kept.look(view.to_vec());
            let missing: Vec<u32> = view
                .iter()
                .copied()
                .filter(|key| kept.get(key).is_none() && !kept.left_out(key))
                .collect();
            if missing.is_empty() {
                return read;
            }
            for key in missing {
                if !kept.left_out(&key) && kept.get(&key).is_none() {
                    read.push(key);
                    kept.store(key, (), size(key));
                }
            }
            assert!(read.len() < 1000, "it reads without end");
        }
    }

    #[test]
    fn a_view_larger_than_the_store_settles_on_the_most_wanted_part() {
        let mut kept = Kept::new(100, 100);
        // Forty of 7 bytes: fourteen fit, and one more is read to know.
        let view: Vec<u32> = (0..40).collect();
        let read = fill(&mut kept, &view, |_| 7);
        assert_eq!(read, (0..15).collect::<Vec<_>>());
        assert_eq!(kept.keys(), (0..14).collect::<Vec<_>>());
        assert!((14..40).all(|key| kept.left_out(&key)));
        // The same view reads nothing more.
        assert!(fill(&mut kept, &view, |_| 7).is_empty());
        // The other way round, the other end is kept, reading only that.
        let turned: Vec<u32> = (0..40).rev().collect();
        let read = fill(&mut kept, &turned, |_| 7);
        assert!(read.len() <= 16, "{read:?}");
        assert!((26..40).all(|key| kept.get(&key).is_some()));
        assert!(kept.bytes() <= 100);
    }

    #[test]
    fn sizes_of_every_kind_settle_and_one_too_large_shuts_nothing_out() {
        let mut kept = Kept::new(100, 100);
        let size = |key: u32| match key {
            0 => 500,
            key => (key as usize * 37) % 23,
        };
        let view: Vec<u32> = (0..60).collect();
        let read = fill(&mut kept, &view, size);
        let mut once = read.clone();
        once.sort_unstable();
        once.dedup();
        assert_eq!(once.len(), read.len(), "each is read once: {read:?}");
        assert!(kept.left_out(&0));
        assert!(kept.get(&1).is_some() && kept.bytes() <= 100);
    }

    #[test]
    fn the_count_is_held_too_and_a_key_named_twice_counts_once() {
        let mut kept = Kept::new(3, 100);
        let read = fill(&mut kept, &[1, 1, 2, 3, 4], |_| 0);
        assert_eq!(read, [1, 2, 3]);
        assert!(kept.left_out(&4) && !kept.left_out(&3));
    }

    #[test]
    fn what_is_not_shown_goes_first_the_oldest_of_it() {
        let mut kept = Kept::new(3, 100);
        kept.look(vec![1]);
        for key in [1, 2, 3] {
            assert!(kept.store(key, (), 10).is_empty());
        }
        // Stored again, it is the newest, and its bytes count once.
        assert!(kept.store(2, (), 20).is_empty());
        assert_eq!((kept.keys(), kept.bytes()), (vec![1, 3, 2], 40));
        assert_eq!(kept.store(4, (), 10), [3]);
        assert_eq!(kept.store(5, (), 85), [2, 4]);
        assert_eq!(kept.keys(), [1, 5]);
    }
}
