//! What is found out for good. Threads are at work at the same time, and what one
//! finds out the others needn't. But who asks for something twice is to be told the
//! same twice: where things go round, that is what it is for now, and together with
//! what another thread finds out meanwhile it would come to what it never is. So a
//! thread at work is told what was known as it set to work, and what it finds out
//! itself.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// How much was found out so far.
static FOUND: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// How much was as this thread set to work. (While it isn't at work it is told
    /// of all there is.)
    static SINCE: Cell<u64> = const { Cell::new(u64::MAX) };
    /// What it found out itself since then.
    static MINE: RefCell<HashSet<u64>> = RefCell::new(HashSet::new());
}

/// This thread sets to work.
pub(super) fn begin() {
    SINCE.set(FOUND.load(Ordering::Acquire));
}

/// It is done.
pub(super) fn end() {
    SINCE.set(u64::MAX);
    MINE.with_borrow_mut(HashSet::clear);
}

/// Something found out for good.
#[derive(Debug)]
pub(crate) struct Found<T> {
    is: T,
    /// The how-manieth that was. (0: nobody asked yet since others can see it.)
    nth: AtomicU64,
}

impl<T> Found<T> {
    pub fn new(is: T) -> Found<T> {
        Found {
            is,
            nth: AtomicU64::new(0),
        }
    }

    fn nth(&self) -> u64 {
        let n = self.nth.load(Ordering::Acquire);
        if n > 0 {
            return n;
        }
        let n = FOUND.fetch_add(1, Ordering::AcqRel) + 1;
        let first = self.nth.compare_exchange(0, n, Ordering::AcqRel, Ordering::Acquire);
        first.err().unwrap_or(n)
    }

    /// What it is, for a thread that found it out itself: to be asked as soon as
    /// others can see it.
    pub fn mine(&self) -> &T {
        let nth = self.nth();
        if nth > SINCE.get() {
            MINE.with_borrow_mut(|mine| mine.insert(nth));
        }
        &self.is
    }

    /// What it is, if this thread is told of it.
    pub fn told(&self) -> Option<&T> {
        let since = SINCE.get();
        let told = since == u64::MAX || {
            let nth = self.nth();
            nth <= since || MINE.with_borrow(|mine| mine.contains(&nth))
        };
        told.then_some(&self.is)
    }
}

impl<T: Clone> Clone for Found<T> {
    fn clone(&self) -> Self {
        Found {
            is: self.is.clone(),
            nth: AtomicU64::new(self.nth()),
        }
    }
}

/// Something that is found out once.
#[derive(Debug, Clone)]
pub struct Known<T>(OnceLock<Found<T>>);

impl<T> Default for Known<T> {
    fn default() -> Self {
        Known(OnceLock::new())
    }
}

impl<T: Clone> Known<T> {
    pub fn get(&self) -> Option<T> {
        self.0.get()?.told().cloned()
    }

    /// Keeps that, unless another thread found it out first: what is kept.
    pub fn set(&self, is: T) -> T {
        let is = self.0.get_or_init(|| Found::new(is)).mine().clone();
        super::ring::learnt();
        is
    }

    /// What it is, worked out by `work`, and kept as soon as that holds for good.
    /// (Working it out may ask for it: what waits for itself goes round and stops
    /// elsewhere, and what that gives counts only there.)
    pub fn or(&self, work: impl FnOnce() -> T) -> T {
        self.get().unwrap_or_else(|| match super::lasting(work) {
            (is, true) => self.set(is),
            (is, false) => is,
        })
    }
}

/// Something that is found out further and further.
#[derive(Debug)]
pub(crate) struct Further<T>(RwLock<Option<Found<T>>>);

impl<T> Default for Further<T> {
    fn default() -> Self {
        Further(RwLock::new(None))
    }
}

impl<T> Further<T> {
    /// What `of` it says, as far as this thread is told.
    pub fn with<R>(&self, of: impl FnOnce(&T) -> Option<R>) -> Option<R> {
        let kept = self.0.read().unwrap_or_else(|e| e.into_inner());
        of(kept.as_ref()?.told()?)
    }

    /// Keeps that, unless another thread came as far.
    pub fn put(&self, is: T, far: impl Fn(&T) -> f64) {
        let mut kept = self.0.write().unwrap_or_else(|e| e.into_inner());
        if kept.as_ref().is_none_or(|kept| far(&kept.is) < far(&is)) {
            *kept = Some(Found::new(is));
        }
        kept.as_ref().map(Found::mine);
        super::ring::learnt();
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Motion, Shared};
    use super::*;
    use std::sync::{Arc, Mutex};

    type Link = Arc<OnceLock<Arc<Shared>>>;

    /// Two numbers that wait for each other, by what asks for them; and what is
    /// known for good of one of them.
    #[derive(Default)]
    struct Two {
        one: Link,
        other: Link,
        kept: Known<f64>,
        /// What the one was told, by the first who asked for it.
        told: Mutex<Vec<f64>>,
    }

    struct One(Arc<Two>);
    struct Other(Arc<Two>);

    impl Motion for One {
        fn at(&self, t: f64) -> Vec<f64> {
            let two = &*self.0;
            let ask = || {
                let other = two.other.get().unwrap().at(t)[0];
                [other, two.kept.or(|| two.other.get().unwrap().at(t)[0])]
            };
            let before = ask();
            // (Another thread finds out all of it meanwhile.)
            let first = std::mem::replace(&mut *two.told.lock().unwrap(), vec![0.0]).is_empty();
            if first {
                let all = || (two.other.get().unwrap().at(t), two.one.get().unwrap().at(t));
                std::thread::scope(|s| drop(s.spawn(all).join()));
                *two.told.lock().unwrap() = [before, ask()].concat();
            }
            vec![before[0]]
        }

        fn rest(&self, _: f64) -> Vec<f64> {
            vec![100.0]
        }
    }

    impl Motion for Other {
        fn at(&self, t: f64) -> Vec<f64> {
            vec![1.0 + self.0.one.get().unwrap().at(t)[0]]
        }

        fn rest(&self, _: f64) -> Vec<f64> {
            vec![200.0]
        }
    }

    #[test]
    fn who_asks_twice_is_told_the_same_twice() {
        let two = Arc::new(Two::default());
        two.one.set(Shared::new(One(two.clone()))).ok();
        two.other.set(Shared::new(Other(two.clone()))).ok();
        let one = two.one.get().unwrap();
        let is = one.at(0.0);
        // As the first asked, the other waited for it.
        assert_eq!(*two.told.lock().unwrap(), [101.0; 4]);
        // What is known for good is what the first to find it out did: the other
        // thread, that asked for the other one first.
        let other = two.other.get().unwrap();
        assert_eq!((is[0], one.at(0.0)[0]), (201.0, 201.0));
        assert_eq!((two.kept.get(), other.at(0.0)[0]), (Some(201.0), 201.0));
    }

    #[test]
    fn what_is_found_out_further_is_kept() {
        let far = Further::default();
        assert_eq!(far.with(|n: &f64| Some(*n)), None);
        for (n, is) in [(2.0, 2.0), (1.0, 2.0), (3.0, 3.0)] {
            far.put(n, |n| *n);
            assert_eq!(far.with(|n| Some(*n)), Some(is));
        }
    }
}
