//! A pipeline group built the first time a frame needs it.
//!
//! Building a pipeline compiles its shaders, which takes seconds a group on
//! some phones. A renderer that built every group up front kept the first
//! picture waiting for effects the project may never use. Each group is
//! built on first use instead, and [`OnUse::took`] says how long it took.

use std::ops::Deref;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

type Build<T> = Box<dyn Fn() -> T + Send + Sync>;

/// A value built once, by the first caller that needs it. Callers that ask
/// while it builds wait for that one build.
pub(crate) struct OnUse<T> {
    name: &'static str,
    value: OnceLock<T>,
    took: OnceLock<Duration>,
    build: Build<T>,
    /// For a group a frame can draw without: whether it may be built,
    /// decided once by [`crate::guard`].
    guarded: Option<OnceLock<bool>>,
}

impl<T> OnUse<T> {
    pub(crate) fn new(name: &'static str, build: impl Fn() -> T + Send + Sync + 'static) -> Self {
        Self {
            name,
            value: OnceLock::new(),
            took: OnceLock::new(),
            build: Box::new(build),
            guarded: None,
        }
    }

    /// A group a frame can draw without, built under [`crate::guard`]: when
    /// its build killed the process twice in a row it is never built, and
    /// [`Self::ready`] gives `None`.
    pub(crate) fn guarded(
        name: &'static str,
        build: impl Fn() -> T + Send + Sync + 'static,
    ) -> Self {
        Self {
            guarded: Some(OnceLock::new()),
            ..Self::new(name, build)
        }
    }

    /// The value, built now if nothing has, or `None` for a guarded group
    /// that is turned off.
    pub(crate) fn ready(&self) -> Option<&T> {
        if let Some(value) = self.value.get() {
            return Some(value);
        }
        let Some(decided) = &self.guarded else {
            return Some(self.get());
        };
        if crate::ahead::must_not_wait() && decided.get() != Some(&false) {
            // The thread that builds ahead has it on its list.
            crate::ahead::leave_out();
            return None;
        }
        let allowed = *decided.get_or_init(|| crate::guard::Guard::new(self.name).allows());
        if !allowed {
            return None;
        }
        let value = self.get();
        crate::guard::Guard::new(self.name).built();
        Some(value)
    }

    /// Whether [`Self::ready`] answers without building anything.
    pub(crate) fn settled(&self) -> bool {
        let off = |decided: &OnceLock<bool>| decided.get() == Some(&false);
        self.value.get().is_some() || self.guarded.as_ref().is_some_and(off)
    }

    /// The value, built now if nothing has built it.
    pub(crate) fn get(&self) -> &T {
        self.value.get_or_init(|| {
            let started = Instant::now();
            let value = (self.build)();
            let _ = self.took.set(started.elapsed());
            value
        })
    }

    pub(crate) fn name(&self) -> &'static str {
        self.name
    }

    /// How long the build took, once it has run.
    pub(crate) fn took(&self) -> Option<Duration> {
        self.took.get().copied()
    }
}

impl<T> Deref for OnUse<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.get()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::*;

    #[test]
    fn nothing_is_built_until_it_is_used_and_then_only_once() {
        let builds = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&builds);
        let group = OnUse::new("group", move || {
            counted.fetch_add(1, Ordering::SeqCst);
            7_u32
        });
        assert_eq!(builds.load(Ordering::SeqCst), 0);
        assert_eq!(group.took(), None);
        assert!(!group.settled());
        assert_eq!(*group, 7);
        assert!(group.settled());
        assert_eq!(*group.get(), 7);
        assert_eq!(builds.load(Ordering::SeqCst), 1);
        assert!(group.took().is_some());
        assert_eq!(group.name(), "group");
    }

    #[test]
    fn callers_on_many_threads_share_one_build() {
        let builds = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&builds);
        let group = Arc::new(OnUse::new("group", move || {
            counted.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(20));
            vec![1_u8, 2, 3]
        }));
        let callers: Vec<_> = (0..8)
            .map(|_| {
                let group = Arc::clone(&group);
                thread::spawn(move || group.len())
            })
            .collect();
        for caller in callers {
            assert_eq!(caller.join().expect("caller"), 3);
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }
}
