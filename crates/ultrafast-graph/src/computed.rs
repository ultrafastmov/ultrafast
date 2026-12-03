//! Params the engine works out: a camera, a rig or a walk is computed once
//! per moment from a few keys, and every layer it moves reads its own
//! numbers from that. Never written in documents: expansion makes them.

use crate::Vals;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Something computed from time, whole: many numbers at once.
pub trait Motion: Send + Sync {
    /// Everything it moves, at time `t` (seconds, on the clock of the nodes
    /// that read it).
    fn at(&self, t: f64) -> Vec<f64>;
}

/// Moments kept: the samples of a motion-blurred frame, and a little more.
const KEPT: usize = 48;

/// A [`Motion`], computed once per moment.
pub struct Shared {
    motion: Box<dyn Motion>,
    kept: Mutex<VecDeque<(u64, Arc<Vec<f64>>)>>,
}

impl Shared {
    pub fn new(motion: impl Motion + 'static) -> Arc<Self> {
        Arc::new(Shared {
            motion: Box::new(motion),
            kept: Mutex::new(VecDeque::new()),
        })
    }

    pub fn at(&self, t: f64) -> Arc<Vec<f64>> {
        let key = t.to_bits();
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = kept.iter().rev().find(|(k, _)| *k == key) {
            return v.clone();
        }
        let v = Arc::new(self.motion.at(t));
        if kept.len() >= KEPT {
            kept.pop_front();
        }
        kept.push_back((key, v.clone()));
        v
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

    /// [`Computed::eval`] into `out`, as many values as fit: how many there
    /// are.
    pub fn eval_to(&self, t: f64, out: &mut [f64]) -> usize {
        let all = self.of.at(t);
        for (i, v) in out.iter_mut().take(self.len).enumerate() {
            *v = all.get(self.from + i).copied().unwrap_or(0.0);
        }
        self.len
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
