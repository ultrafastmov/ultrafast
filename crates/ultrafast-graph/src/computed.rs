//! Params the engine works out: a camera, a rig or a walk is computed once
//! per moment from a few keys, and every layer it moves reads its own
//! numbers from that. Never written in documents: expansion makes them.

use crate::Vals;
use crate::rig::Rig;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Something computed from time, whole: many numbers at once.
pub trait Motion: Send + Sync {
    /// Everything it moves, at time `t` (seconds, on the clock of the nodes
    /// that read it).
    fn at(&self, t: f64) -> Vec<f64>;

    /// What it is when it would wait for itself: worked out without what
    /// other motions say.
    fn rest(&self, _t: f64) -> Vec<f64> {
        Vec::new()
    }

    /// What messages call it.
    fn name(&self) -> &str {
        ""
    }

    /// The figure it moves, when it is one.
    fn rig(&self) -> Option<&Rig> {
        None
    }
}

thread_local! {
    /// The motions being worked out, outermost first: which, its moment, and
    /// its name.
    static BUSY: RefCell<Vec<(*const Shared, u64, Arc<str>)>> = const { RefCell::new(Vec::new()) };
    /// How many were when each [`probe`] began.
    static PROBES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    /// The outermost of them that was asked again: what was worked out since
    /// holds only for now.
    static ROUND: Cell<usize> = const { Cell::new(NOT_ROUND) };
}

const NOT_ROUND: usize = usize::MAX;

/// Works out `f`, and whether that came back to what is being worked out
/// already (then it can't be had, and what it gave means nothing).
pub fn probe<T>(f: impl FnOnce() -> T) -> (T, bool) {
    struct Began;
    impl Drop for Began {
        fn drop(&mut self) {
            PROBES.with_borrow_mut(|p| p.pop());
        }
    }
    let depth = BUSY.with_borrow(Vec::len);
    PROBES.with_borrow_mut(|p| p.push(depth));
    let began = Began;
    let before = ROUND.replace(NOT_ROUND);
    let v = f();
    let round = ROUND.replace(before);
    drop(began);
    (v, round < depth)
}

thread_local! {
    /// How often a number that isn't known yet was asked for.
    static GUESSES: Cell<u64> = const { Cell::new(0) };
}

/// Notes that a number which isn't known yet was asked for: whatever is being
/// worked out from it now is not kept.
pub fn guessed() {
    GUESSES.set(GUESSES.get() + 1);
}

/// Takes the last one off again, however its work ends.
struct Busy;

impl Drop for Busy {
    fn drop(&mut self) {
        BUSY.with_borrow_mut(|b| b.pop());
    }
}

/// Moments kept: the samples of a motion-blurred frame, and a little more.
const KEPT: usize = 48;

/// A [`Motion`], computed once per moment.
pub struct Shared {
    motion: Box<dyn Motion>,
    name: Arc<str>,
    kept: Mutex<VecDeque<(u64, Arc<Vec<f64>>)>>,
    /// The motions it was found to wait for itself through.
    ring: Mutex<Option<Vec<String>>>,
}

impl Shared {
    pub fn new(motion: impl Motion + 'static) -> Arc<Self> {
        Arc::new(Shared {
            name: motion.name().into(),
            motion: Box::new(motion),
            kept: Mutex::new(VecDeque::new()),
            ring: Mutex::new(None),
        })
    }

    pub fn at(&self, t: f64) -> Arc<Vec<f64>> {
        let key = t.to_bits();
        // (The lock is not held while it is worked out: that may ask other
        // motions, and those this one.)
        let kept = || self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = kept().iter().rev().find(|(k, _)| *k == key) {
            return v.clone();
        }
        let me = std::ptr::from_ref(self);
        let started = BUSY.with_borrow(|b| b.iter().position(|(m, k, _)| (*m, *k) == (me, key)));
        if let Some(from) = started {
            ROUND.set(ROUND.get().min(from));
            // (A probe finds that out, and does without.)
            if !PROBES.with_borrow(|p| p.iter().any(|d| *d > from)) {
                self.goes_round(from);
            }
            return Arc::new(self.motion.rest(t));
        }
        let mine = BUSY.with_borrow_mut(|b| {
            b.push((me, key, self.name.clone()));
            b.len() - 1
        });
        let before = ROUND.replace(NOT_ROUND);
        let busy = Busy;
        let guesses = GUESSES.get();
        let v = Arc::new(self.motion.at(t));
        drop(busy);
        let round = ROUND.get();
        if round < mine {
            // It waited for what waits for it: next time it may not.
            ROUND.set(round.min(before));
            return v;
        }
        ROUND.set(before);
        if GUESSES.get() != guesses {
            return v;
        }
        let mut kept = kept();
        if kept.len() >= KEPT {
            kept.pop_front();
        }
        kept.push_back((key, v.clone()));
        v
    }

    /// Notes the ring it is in: what is being worked out since `from`.
    fn goes_round(&self, from: usize) {
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if ring.is_none() {
            let names = BUSY.with_borrow(|b| b[from..].iter().map(|x| x.2.to_string()).collect::<Vec<_>>());
            *ring = Some(names.into_iter().filter(|n| !n.is_empty()).collect());
        }
    }

    /// The motions it waited for itself through, if it ever did.
    pub fn ring(&self) -> Option<Vec<String>> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The figure it moves, when it is one.
    pub fn rig(&self) -> Option<&Rig> {
        self.motion.rig()
    }
}

/// A param that is `len` numbers of a [`Shared`] motion, from `from` on.
#[derive(Clone)]
pub struct Computed {
    pub of: Arc<Shared>,
    pub from: usize,
    pub len: usize,
}

impl Computed {
    pub fn eval(&self, t: f64) -> Vals {
        let all = self.of.at(t);
        Vals::from_fn(self.len, |i| all.get(self.from + i).copied().unwrap_or(0.0))
    }
}

impl std::fmt::Debug for Computed {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "computed {:p}[{}..+{}]", Arc::as_ptr(&self.of), self.from, self.len)
    }
}

impl PartialEq for Computed {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.of, &o.of) && self.from == o.from && self.len == o.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Param;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_ring_stops_and_is_named() {
        use std::sync::OnceLock;
        struct Follows {
            name: &'static str,
            other: Arc<OnceLock<Arc<Shared>>>,
        }
        impl Motion for Follows {
            fn at(&self, t: f64) -> Vec<f64> {
                vec![1.0 + self.other.get().map_or(0.0, |o| o.at(t)[0])]
            }
            fn rest(&self, _: f64) -> Vec<f64> {
                vec![100.0]
            }
            fn name(&self) -> &str {
                self.name
            }
        }
        let (to_hand, to_cup) = (Arc::new(OnceLock::new()), Arc::new(OnceLock::new()));
        let follows = |name, other: &Arc<OnceLock<Arc<Shared>>>| {
            Shared::new(Follows {
                name,
                other: other.clone(),
            })
        };
        let cup = follows("cup.handle", &to_hand);
        let hand = follows("man.hand", &to_cup);
        // One way it is just asked.
        to_hand.set(hand.clone()).ok();
        assert_eq!(cup.at(0.0)[0], 2.0);
        assert_eq!(cup.ring(), None);
        // Both ways, it stops where it began.
        to_cup.set(cup.clone()).ok();
        assert_eq!(cup.at(1.0)[0], 102.0);
        assert_eq!(cup.ring().unwrap(), ["cup.handle", "man.hand"]);
        assert_eq!(hand.ring(), None);
        // What was worked out before stays.
        assert_eq!(cup.at(0.0)[0], 2.0);
    }

    #[test]
    fn what_rests_on_a_guess_is_worked_out_again() {
        use std::sync::OnceLock;
        struct Later(Arc<OnceLock<f64>>);
        impl Motion for Later {
            fn at(&self, _: f64) -> Vec<f64> {
                let known = self.0.get();
                if known.is_none() {
                    guessed();
                }
                vec![known.copied().unwrap_or(0.0)]
            }
        }
        struct Twice(Arc<Shared>);
        impl Motion for Twice {
            fn at(&self, t: f64) -> Vec<f64> {
                vec![2.0 * self.0.at(t)[0]]
            }
        }
        let number = Arc::new(OnceLock::new());
        let later = Shared::new(Later(number.clone()));
        let twice = Shared::new(Twice(later.clone()));
        assert_eq!((later.at(0.0)[0], twice.at(0.0)[0]), (0.0, 0.0));
        number.set(21.0).unwrap();
        assert_eq!((later.at(0.0)[0], twice.at(0.0)[0]), (21.0, 42.0));
    }

    #[test]
    fn a_moment_is_worked_out_once() {
        struct Count(Arc<AtomicUsize>);
        impl Motion for Count {
            fn at(&self, t: f64) -> Vec<f64> {
                self.0.fetch_add(1, Ordering::Relaxed);
                vec![t, 2.0 * t, 3.0 * t]
            }
        }
        let n = Arc::new(AtomicUsize::new(0));
        let of = Shared::new(Count(n.clone()));
        let p = |from, len| {
            Param::Computed(Computed {
                of: of.clone(),
                from,
                len,
            })
        };
        assert_eq!(p(0, 2).eval(2.0).unwrap(), vec![2.0, 4.0]);
        assert_eq!(p(2, 1).eval_vals(2.0).unwrap().to_vec(), vec![6.0]);
        assert_eq!(n.load(Ordering::Relaxed), 1);
        p(1, 1).eval(3.0);
        assert_eq!(n.load(Ordering::Relaxed), 2);
        assert!(p(0, 1).is_animated());
        assert_eq!(p(0, 1), p(0, 1));
        assert_ne!(p(0, 1), p(1, 1));
        // (It writes as something readable, and never reads back as one.)
        let written = serde_json::to_string(&p(0, 1)).unwrap();
        assert!(!matches!(
            serde_json::from_str::<Param>(&written),
            Ok(Param::Computed(_))
        ));
    }
}
