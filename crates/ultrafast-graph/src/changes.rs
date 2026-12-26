//! When something changes: between those times it is the same, to the last bit,
//! and what was worked out from it needn't be again.

use crate::computed::Shared;
use crate::{Key, Node, Param, Timing};
use std::sync::Arc;

/// Times are taken to be this much (seconds) nearer to one another than they
/// are: clocks in others round.
const NEAR: f64 = 1e-6;

/// The times, on a clock, at which something may be another than just before.
#[derive(Clone, Default)]
pub struct Changes {
    /// From when to when (seconds), both of them too: in order, and apart.
    spans: Vec<(f64, f64)>,
    /// And whenever one of these is another, read so many seconds later.
    with: Vec<(Arc<Shared>, f64)>,
}

impl std::fmt::Debug for Changes {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "at {:?} and with {} more", self.spans, self.with.len())
    }
}

impl Changes {
    /// All the time, for all that is known.
    pub fn always() -> Changes {
        Changes::from(f64::NEG_INFINITY, f64::INFINITY)
    }

    fn from(from: f64, to: f64) -> Changes {
        Changes {
            spans: vec![(from, to)],
            with: Vec::new(),
        }
    }

    pub fn is_always(&self) -> bool {
        self.spans.first() == Some(&(f64::NEG_INFINITY, f64::INFINITY))
    }

    /// Whether it is the same at any time, for sure.
    pub fn is_never(&self) -> bool {
        self.spans.is_empty() && self.with.is_empty()
    }

    /// Those of all of these.
    pub fn of(all: impl IntoIterator<Item = Changes>) -> Changes {
        let mut out = Changes::default();
        for c in all {
            if c.is_always() {
                return c;
            }
            out.spans.extend(c.spans);
            for (m, later) in c.with {
                if !out.with.iter().any(|(n, l)| Arc::ptr_eq(n, &m) && *l == later) {
                    out.with.push((m, later));
                }
            }
        }
        out.spans.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        out.spans.dedup_by(|b, a| {
            let one = b.0 <= a.1 + NEAR;
            if one {
                a.1 = a.1.max(b.1);
            }
            one
        });
        out
    }

    /// The same, `by` seconds later.
    fn later(mut self, by: f64) -> Changes {
        self.spans.iter_mut().for_each(|s| *s = (s.0 + by, s.1 + by));
        self.with.iter_mut().for_each(|w| w.1 += by);
        self
    }

    /// Whether there are none from `from` to `to`.
    pub fn none(&self, from: f64, to: f64) -> bool {
        let next = self.spans.partition_point(|s| s.1 < from - NEAR);
        self.spans.get(next).is_none_or(|s| s.0 > to + NEAR)
            && self.with.iter().all(|(m, later)| m.holds(from - later, to - later))
    }
}

impl Param {
    /// When its value changes.
    pub fn changes(&self) -> Changes {
        match self {
            Param::Number(_) | Param::Vector(_) | Param::Text(_) | Param::Bool(_) => Changes::default(),
            Param::Animated {
                keys,
                repeat,
                interp,
                space,
            } => {
                let same = |w: &[Key]| w[0].v == w[1].v;
                // (By a curve or by ratio, what is between two that are the same is so but
                // for the last bits.)
                let straight = interp.is_none() && space.is_none();
                let goes = keys.windows(2).filter(|w| !(straight && same(w)));
                let once = Changes::of(goes.map(|w| Changes::from(w[0].t, w[1].t)));
                match (repeat, once.spans.first(), keys.first()) {
                    (Some(_), Some(_), Some(first)) => Changes::from(first.t, f64::INFINITY),
                    _ => once,
                }
            }
            Param::Expr { expr } => expr.changes(),
            Param::Computed(c) => Changes {
                spans: Vec::new(),
                with: vec![(c.of.clone(), 0.0)],
            },
            Param::Outside(o) => o.param.changes().later(o.ahead),
            Param::Wiggle { .. } | Param::Oscillate { .. } | Param::Audio { .. } => Changes::always(),
        }
    }
}

impl Node {
    /// When any param of it, or of its items, changes.
    pub fn changes(&self) -> Changes {
        let items = self.items.iter().flat_map(|i| i.params.values());
        let all = self.params.values().chain(items);
        Changes::of(all.filter(|p| p.is_animated()).map(Param::changes))
    }
}

/// What the innermost of some clocks does while some time goes by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Meanwhile {
    /// It is outside a window of theirs.
    Off,
    /// It goes from the one to the other of these times of its own.
    Goes(f64, f64),
    /// It comes into a window or leaves one, or starts again.
    Turns,
}

impl Meanwhile {
    /// What the clock of `chain` (outermost first) does from `from` to `to`.
    pub fn of(chain: &[Timing], from: f64, to: f64) -> Meanwhile {
        let (mut from, mut to) = (from, to);
        for t in chain {
            let passes = |at: Option<f64>| at.is_some_and(|at| (from - NEAR..=to + NEAR).contains(&at));
            if passes(t.in_point) || passes(t.out_point) {
                return Meanwhile::Turns;
            }
            if !t.contains(from) {
                return Meanwhile::Off;
            }
            let mut on = [from, to].map(|v| (v - t.offset) * t.speed);
            if on[0] > on[1] {
                on.reverse();
            }
            if let Some(d) = t.loop_duration.filter(|d| *d > 0.0) {
                let turn = ((on[0] - NEAR) / d).floor();
                if turn != ((on[1] + NEAR) / d).floor() {
                    return Meanwhile::Turns;
                }
                on = on.map(|v| v.rem_euclid(d));
            }
            [from, to] = on;
        }
        Meanwhile::Goes(from, to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::computed::{Computed, Motion};
    use crate::{resolve_chain, resolve_chain_at};

    fn param(json: &str) -> Param {
        serde_json::from_str(json).unwrap()
    }

    /// Where `p` says nothing changes, it is the same to the last bit; and it says so
    /// of as much of the first 10 s as `still` says, in tenths of a second.
    fn holds(json: &str, still: usize) {
        let p = param(json);
        let c = p.changes();
        let mut n = 0;
        for k in 0..100 {
            let at = |s: usize| f64::from(k) / 10.0 + s as f64 / 100.0;
            if !c.none(at(0), at(10)) {
                continue;
            }
            n += 1;
            let bits = |t: f64| p.eval(t).map(|v| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert!((1..=10).all(|s| bits(at(0)) == bits(at(s))), "{json} at {}", at(0));
        }
        assert_eq!(n, still, "{json}: {c:?}");
    }

    #[test]
    fn a_value_changes_only_where_it_says_so() {
        holds("3", 100);
        holds(r#"[1, 2]"#, 100);
        // Before the first key, after the last, and between two that are the same.
        holds(r#"{"keys": [[2.05, 1], [4.05, 5]]}"#, 79);
        holds(
            r#"{"keys": [[2.05, 1], [4.05, 5, "out_back"], [6.05, 5], [7.05, [1]]]}"#,
            68,
        );
        holds(r#"{"keys": [[2.05, 1], [4.05, 1]]}"#, 100);
        holds(r#"{"keys": [[2.05, 1], [4.05, 2], [6.05, 2]], "interp": "smooth"}"#, 59);
        holds(r#"{"keys": [[2.05, 1], [4.05, 2], [6.05, 2]], "space": "log"}"#, 59);
        holds(r#"{"keys": [[2.05, 1], [4.05, 2]], "repeat": "cycle"}"#, 20);
        holds(r#"{"keys": [[2.05, 1], [4.05, 1]], "repeat": "pingpong"}"#, 100);
        // An expression, with its time and without.
        holds(r#"{"expr": "1 + sin(t)"}"#, 0);
        holds(r#"{"expr": "0.45 + 0 * t"}"#, 100);
        holds(r#"{"expr": ["0.45 + t * 0", "3 * 2"]}"#, 100);
        holds(r#"{"expr": "2 - 0 * sin(t * 3 + 1) * (4 + t)"}"#, 100);
        holds(r#"{"expr": "0.45 + 0 * wiggle(2, 3)"}"#, 0);
        holds(r#"{"expr": "1 + 0 / t"}"#, 0);
        holds(r#"{"expr": "1 + 0 * ln(t)"}"#, 0);
        holds(r#"{"wiggle": {"frequency": 1, "amplitude": 2}}"#, 0);
    }

    #[test]
    fn a_value_goes_by_what_it_was_given() {
        let keyed = param(r#"{"keys": [[2, 1], [4, 5]]}"#);
        let given = [("open".to_string(), keyed)].into();
        let Param::Expr { expr } = param(r#"{"expr": "10 + 3 * $open"}"#) else {
            unreachable!()
        };
        let c = expr.with_settings(&given).unwrap().changes();
        assert!(c.none(0.0, 1.9) && c.none(4.1, 9.0));
        assert!(!c.none(1.9, 2.1) && !c.none(3.0, 3.1) && !c.none(1.0, 9.0));
        // (Nothing of it: that is no more.)
        let Param::Expr { expr } = param(r#"{"expr": "10 + 3 * $open + t"}"#) else {
            unreachable!()
        };
        assert!(expr.with_settings(&given).unwrap().changes().is_always());
    }

    #[test]
    fn what_is_worked_out_changes_with_what_it_is_worked_out_from() {
        /// In steps of half a second.
        struct Steps;
        impl Motion for Steps {
            fn at(&self, t: f64) -> Vec<f64> {
                vec![(self.moment(t) / 2.0).floor()]
            }
            fn moment(&self, t: f64) -> f64 {
                (t * 2.0).round() / 2.0
            }
            fn lasts(&self) -> Option<f64> {
                Some(0.5)
            }
        }
        struct Unknown;
        impl Motion for Unknown {
            fn at(&self, _: f64) -> Vec<f64> {
                vec![1.0]
            }
        }
        let of = |m: Arc<Shared>| Param::Computed(Computed { of: m, from: 0, len: 1 }).changes();
        // It is another from 1.75 s, 3.75 s... on.
        let c = of(Shared::new(Steps));
        assert!(c.none(0.0, 0.1) && c.none(1.0, 1.7) && c.none(1.76, 3.0));
        assert!(!c.none(1.7, 1.8) && !c.none(1.0, 2.0) && !c.none(3.5, 4.0));
        assert!(!of(Shared::new(Unknown)).none(0.0, 0.0));
    }

    #[test]
    fn a_clock_says_when_it_turns() {
        let shot = Timing {
            in_point: Some(2.0),
            out_point: Some(6.0),
            offset: 2.0,
            ..Default::default()
        };
        let back = Timing {
            speed: -2.0,
            loop_duration: Some(3.0),
            ..Default::default()
        };
        let chain = [shot, back];
        assert_eq!(Meanwhile::of(&chain, 0.0, 1.9), Meanwhile::Off);
        assert_eq!(Meanwhile::of(&chain, 1.9, 2.1), Meanwhile::Turns);
        assert_eq!(Meanwhile::of(&chain, 5.9, 6.0), Meanwhile::Turns);
        // (1.5 s of the shot are 3 of that clock.)
        assert_eq!(Meanwhile::of(&chain, 3.4, 3.6), Meanwhile::Turns);
        for k in 0..800 {
            let (a, b) = (f64::from(k) / 100.0, f64::from(k + 7) / 100.0);
            let on = |t: f64| resolve_chain(&chain, t);
            match Meanwhile::of(&chain, a, b) {
                Meanwhile::Off => assert!((0..=7).all(|s| on(a + f64::from(s) / 100.0).is_none())),
                Meanwhile::Goes(from, to) => {
                    let ends = [on(a).unwrap(), on(b).unwrap()];
                    assert!((ends[1] - from).abs() < 1e-9 && (ends[0] - to).abs() < 1e-9, "{a}");
                    let mid = resolve_chain_at(&chain, (a + b) / 2.0, a).unwrap();
                    assert!(from < mid && mid < to, "{a}");
                }
                Meanwhile::Turns => {}
            }
        }
    }
}
