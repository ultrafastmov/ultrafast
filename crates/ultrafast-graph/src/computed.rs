//! Params the engine works out: a camera, a rig or a walk is computed once
//! per moment from a few keys, and every layer it moves reads its own
//! numbers from that. Never written in documents: expansion makes them.

mod found;
mod ring;

use found::Found;
pub(crate) use found::Further;
pub use found::Known;
use ring::Told;
pub(crate) use ring::{Ask, Once, alone, arm_step, aside, learnt, put_aside, same};

use crate::Vals;
use crate::rig::Rig;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Something computed from time, whole: many numbers at once.
pub trait Motion: Send + Sync {
    /// Everything it moves, at time `t` (seconds, on the clock of the nodes
    /// that read it).
    fn at(&self, t: f64) -> Vec<f64>;

    /// The moment it is worked out at for `t`, when it is the same for a while.
    fn moment(&self, t: f64) -> f64 {
        t
    }

    /// How long (seconds) such a while is, when all of them are as long.
    fn lasts(&self) -> Option<f64> {
        None
    }

    /// Whether it is the same all the way from `from` to `to`, for sure.
    fn holds(&self, _from: f64, _to: f64) -> bool {
        false
    }

    /// What it is when it would wait for itself: worked out without what
    /// other motions say.
    fn rest(&self, _t: f64) -> Vec<f64> {
        Vec::new()
    }

    /// Its `k`th number at `t` as far as nothing but the time tells it, when it does:
    /// the others may wait for who asks.
    fn alone(&self, _k: usize, _t: f64) -> Option<f64> {
        None
    }

    /// Whether it is what gives way in a ring: the rest of the ring is worked
    /// out with it, and it with the rest as it is without it.
    fn gives_way(&self) -> bool {
        false
    }

    /// What messages call it.
    fn name(&self) -> &str {
        ""
    }

    /// The figure it moves, when it is one.
    fn rig(&self) -> Option<&Rig> {
        None
    }

    /// The same on a clock `by` seconds ahead, that of copies the `instances`
    /// node `of` shows: what an instance they are in gave is read on that
    /// instance's. None when it was given nothing that changes.
    fn ahead(&self, _of: &str, _by: f64) -> Option<Arc<Shared>> {
        None
    }
}

/// A motion being worked out, at a moment.
struct Working {
    of: *const Shared,
    key: u64,
    name: Arc<str>,
    gives_way: bool,
}

/// Where `(of, key)` is being worked out, if it is. What gives way is worked
/// out as if nothing else were, whoever asks for it.
fn working(busy: &[Working], of: *const Shared, key: u64) -> Option<usize> {
    let from = busy.iter().rposition(|w| w.gives_way).unwrap_or(0);
    let seen = |(i, w): (usize, &Working)| (w.of, w.key) == (of, key) && (w.gives_way || i >= from);
    (0..busy.len()).find(|i| seen((*i, &busy[*i])))
}

thread_local! {
    /// The motions being worked out, outermost first.
    static BUSY: RefCell<Vec<Working>> = const { RefCell::new(Vec::new()) };
    /// Who wants to know whether something goes round, outermost first.
    static PROBES: RefCell<Vec<Probe>> = const { RefCell::new(Vec::new()) };
    /// Those of them that were asked again: what was worked out since the
    /// outermost of those holds only for now.
    static ROUND: Cell<Round> = const { Cell::new(Round::NONE) };
}

/// See [`probe`].
struct Probe {
    /// How many motions were being worked out when it began.
    from: usize,
    /// It can do nothing with what does ([`whole`]).
    whole: bool,
    /// That does, or it is worked out for one of which that is known.
    void: bool,
}

/// Whether what is being worked out is for nothing: it goes round, for one that
/// can do nothing with that, or too often.
pub(crate) fn is_void() -> bool {
    ring::too_often() || PROBES.with_borrow(|p| p.last().is_some_and(|p| p.void))
}

/// Notes that what is being worked out waits for the `from`th of what is.
fn goes_to(from: usize) {
    ROUND.set(ROUND.get().or(Round::to(from)));
    PROBES.with_borrow_mut(|p| {
        if let Some(p) = p.last_mut() {
            p.void |= p.whole && from < p.from;
        }
    });
}

/// Some of the motions being worked out.
#[derive(Debug, Clone, Copy)]
struct Round {
    /// The outermost.
    first: usize,
    /// Each of them, a bit each (of the first so many).
    all: u64,
}

impl Round {
    const NONE: Round = Round {
        first: usize::MAX,
        all: 0,
    };

    fn to(k: usize) -> Round {
        Round {
            first: k,
            all: ring::bit(k),
        }
    }

    fn or(self, o: Round) -> Round {
        Round {
            first: self.first.min(o.first),
            all: self.all | o.all,
        }
    }

    /// Those of them that are before the `k`th.
    fn before(self, k: usize) -> Round {
        match self.first < k {
            true => Round {
                first: self.first,
                all: self.all & ring::bit(k).wrapping_sub(1),
            },
            false => Round::NONE,
        }
    }
}

/// Works out `f`, and whether that came back to what is being worked out
/// already (then it can't be had, and what it gave means nothing).
pub fn probe<T>(f: impl FnOnce() -> T) -> (T, bool) {
    probed(f, false)
}

/// The same for who can do nothing with what goes round: then the rest of it
/// isn't worked out.
pub fn whole<T>(f: impl FnOnce() -> T) -> Option<T> {
    if is_void() {
        return None;
    }
    let (v, round) = probed(f, true);
    (!round).then_some(v)
}

fn probed<T>(f: impl FnOnce() -> T, whole: bool) -> (T, bool) {
    struct Began;
    impl Drop for Began {
        fn drop(&mut self) {
            PROBES.with_borrow_mut(|p| p.pop());
        }
    }
    let (from, void) = (BUSY.with_borrow(Vec::len), is_void());
    PROBES.with_borrow_mut(|p| p.push(Probe { from, whole, void }));
    let began = Began;
    let before = ROUND.replace(Round::NONE);
    let v = f();
    let round = ROUND.replace(before);
    drop(began);
    (v, void || round.first < from || ring::too_often())
}

/// Works out `f`, and whether that holds for good: all it asked for is known,
/// and none of it is being worked out already.
pub fn lasting<T>(f: impl FnOnce() -> T) -> (T, bool) {
    let depth = BUSY.with_borrow(Vec::len);
    let (v, known, round) = waiting(f);
    (v, known && round.first >= depth && !is_void())
}

/// Works out `f`, whether every number that asked for is known, and for which of the
/// motions being worked out that waited.
fn waiting<T>(f: impl FnOnce() -> T) -> (T, bool, Round) {
    let before = ROUND.replace(Round::NONE);
    let (v, known) = settled(f);
    let round = ROUND.get();
    // (Who asks for this is told so too.)
    ROUND.set(round.or(before));
    (v, known, round)
}

/// What was worked out while nothing from before counts, by which motion and
/// when: its numbers, and what is beside them.
#[derive(Default)]
struct Fresh {
    kept: HashMap<(usize, u64), Arc<Vec<f64>>>,
    beside: HashMap<(usize, u64), Option<f64>>,
}

thread_local! {
    /// What is kept while nothing from before counts (see [`afresh`]).
    static FRESH: RefCell<Option<Fresh>> = const { RefCell::new(None) };
}

/// Works out `f` as if nothing had been worked out before, and keeps nothing
/// of it: for what holds only while something is tried.
pub fn afresh<T>(f: impl FnOnce() -> T) -> T {
    struct Ends(Option<Fresh>);
    impl Drop for Ends {
        fn drop(&mut self) {
            FRESH.set(self.0.take());
        }
    }
    let _ends = Ends(FRESH.replace(Some(Fresh::default())));
    let _nothing = ring::Nothing::known();
    f()
}

thread_local! {
    /// How often a number that isn't known yet was asked for.
    static GUESSES: Cell<u64> = const { Cell::new(0) };
}

/// Notes that a number which isn't known yet was asked for: whatever is being
/// worked out from it now is not kept.
pub fn guessed() {
    GUESSES.set(GUESSES.get() + 1);
    ring::begin();
}

/// Works out `f`, and whether every number that asked for is known.
pub fn settled<T>(f: impl FnOnce() -> T) -> (T, bool) {
    let before = GUESSES.get();
    let v = f();
    (v, GUESSES.get() == before)
}

/// Takes the last one off again, however its work ends.
struct Busy;

impl Drop for Busy {
    fn drop(&mut self) {
        let last = BUSY.with_borrow_mut(|b| {
            b.pop();
            b.is_empty()
        });
        if last {
            ring::end();
            found::end();
        }
    }
}

/// Moments kept: the samples of a motion-blurred frame, and a little more, for
/// each of eight that draw at once.
const KEPT: usize = 192;
/// In so many parts, so that who asks for one moment seldom waits for who asks
/// for another.
const PARTS: usize = 8;

/// Something about the last few moments it was asked for.
pub(crate) struct Moments<T>([Mutex<Part<T>>; PARTS]);

/// By moment (the bits of its time), the last one that was found out last.
type Part<T> = VecDeque<(u64, Found<T>)>;

impl<T: Clone> Moments<T> {
    pub(crate) fn new() -> Self {
        Moments(std::array::from_fn(|_| Mutex::new(VecDeque::new())))
    }

    /// The part the moment `key` is in.
    fn part(&self, key: u64) -> std::sync::MutexGuard<'_, Part<T>> {
        let k = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - PARTS.ilog2());
        self.0[k as usize].lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn get(&self, key: u64) -> Option<T> {
        let part = self.part(key);
        part.iter().rev().find(|(k, _)| *k == key)?.1.told().cloned()
    }

    /// Keeps that, unless another thread found it out first: what is kept.
    pub(crate) fn put(&self, key: u64, v: T) -> T {
        let mut part = self.part(key);
        let is = part.iter().position(|(k, _)| *k == key).unwrap_or_else(|| {
            if part.len() >= KEPT / PARTS {
                part.pop_front();
            }
            part.push_back((key, Found::new(v)));
            part.len() - 1
        });
        part[is].1.mine().clone()
    }
}

/// A [`Motion`], computed once per moment.
pub struct Shared {
    motion: Box<dyn Motion>,
    name: Arc<str>,
    kept: Moments<Arc<Vec<f64>>>,
    /// And what [`Shared::beside`] keeps.
    beside: Moments<f64>,
    /// The motions it was found to wait for itself through.
    ring: Mutex<Option<Vec<String>>>,
    /// It took more than it may ([`ring::too_often`]).
    long: AtomicBool,
    /// What [`Shared::holds`] was last asked, and what it said.
    held: Mutex<Option<([u64; 2], bool)>>,
}

impl Shared {
    pub fn new(motion: impl Motion + 'static) -> Arc<Self> {
        Arc::new(Shared {
            name: motion.name().into(),
            motion: Box::new(motion),
            kept: Moments::new(),
            beside: Moments::new(),
            ring: Mutex::new(None),
            long: AtomicBool::new(false),
            held: Mutex::new(None),
        })
    }

    pub fn at(&self, t: f64) -> Arc<Vec<f64>> {
        let t = self.motion.moment(t);
        let key = t.to_bits();
        let me = std::ptr::from_ref(self);
        let who = (me as usize, key);
        // (No lock is held while it is worked out: that may ask other motions,
        // and those this one.)
        let known = self.known(key);
        if is_void() {
            return known.unwrap_or_else(|| Arc::new(self.motion.rest(t)));
        }
        ring::asked(Ask::Known(who), || known.clone().map_or(Told::No, Told::Numbers));
        if let Some(v) = known {
            return v;
        }
        let gives_way = self.motion.gives_way();
        let busy = BUSY.with_borrow(|b| working(b, me, key));
        if busy.is_some() {
            ring::begin();
        }
        ring::asked_now(match gives_way {
            true => Ask::GivesWay(who),
            false => Ask::Busy(who),
        });
        if let Some(from) = busy {
            goes_to(from);
            // (A probe finds that out, and does without.)
            if !PROBES.with_borrow(|p| p.iter().any(|p| p.from > from)) {
                self.goes_round(from);
            }
            return Arc::new(self.motion.rest(t));
        }
        if let Some(was) = ring::before(who) {
            return was;
        }
        let mine = BUSY.with_borrow_mut(|b| {
            if b.is_empty() {
                found::begin();
                ring::may(self.long.load(Ordering::Relaxed));
            }
            b.push(Working {
                of: me,
                key,
                name: self.name.clone(),
                gives_way,
            });
            b.len() - 1
        });
        let busy = Busy;
        let guesses = GUESSES.get();
        let before = ROUND.replace(Round::NONE);
        let noting = ring::Noting::of(who, gives_way);
        let mut v = Arc::new(self.motion.at(t));
        let noted = noting.done();
        let too_often = ring::too_often();
        if too_often {
            self.long.store(true, Ordering::Relaxed);
            self.waited(ring::waited);
        }
        drop(busy);
        let guessed = GUESSES.get() != guesses;
        let round = ROUND.get().before(mine);
        ROUND.set(round.or(before));
        // (What waited for what waits for it, or isn't known yet, may come out
        // otherwise next time.)
        // (What was asked for is what it came to all the same: else that would be asked
        // for again and again.)
        let lasts = round.first >= mine && !guessed && (!too_often || mine == 0);
        let afresh = FRESH.with_borrow(Option::is_some);
        if lasts {
            match afresh {
                true => ring::put_afresh(Ask::Known(who), &Told::Numbers(v.clone())),
                false => v = self.kept.put(key, v),
            }
            ring::knows(Ask::Known(who), || Told::Numbers(v.clone()));
        }
        if let Some(noted) = noted.filter(|_| (afresh || !lasts) && !too_often) {
            ring::remember(who, noted, &v, lasts, round, guessed);
        }
        v
    }

    /// What it was found to be at a moment.
    fn known(&self, key: u64) -> Option<Arc<Vec<f64>>> {
        let me = std::ptr::from_ref(self) as usize;
        let fresh = FRESH.with_borrow(|f| f.as_ref().map(|f| f.kept.get(&(me, key)).cloned()));
        fresh.unwrap_or_else(|| self.kept.get(key))
    }

    /// A number that goes with what it is at `t`, worked out once (none: it
    /// depends on who asks).
    pub fn beside(&self, t: f64, work: impl FnOnce() -> Option<f64>) -> Option<f64> {
        let key = t.to_bits();
        let me = (std::ptr::from_ref(self) as usize, key);
        if let Some(v) = self.beside.get(key) {
            return Some(v);
        }
        let afresh = FRESH.with_borrow(Option::is_some);
        if afresh {
            let known = FRESH.with_borrow(|f| f.as_ref()?.beside.get(&me).copied());
            ring::asked(Ask::Beside(me), || known.map_or(Told::No, Told::Beside));
            if let Some(v) = known {
                return v;
            }
        }
        if is_void() {
            return None;
        }
        let guesses = GUESSES.get();
        let v = work();
        if is_void() {
            return None;
        }
        if afresh {
            ring::put_afresh(Ask::Beside(me), &Told::Beside(v));
            ring::knows(Ask::Beside(me), || Told::Beside(v));
        } else if let Some(v) = v.filter(|_| GUESSES.get() == guesses) {
            let v = self.beside.put(key, v);
            learnt();
            return Some(v);
        }
        v
    }

    /// Notes the ring it is in: what is being worked out since `from`.
    fn goes_round(&self, from: usize) {
        self.waited(|| {
            let names = BUSY.with_borrow(|b| b[from..].iter().map(|w| w.name.to_string()).collect::<Vec<_>>());
            names.into_iter().filter(|n| !n.is_empty()).collect()
        });
    }

    /// Notes what it waited for itself through, unless that is known.
    fn waited(&self, names: impl FnOnce() -> Vec<String>) {
        if self.motion.gives_way() {
            return;
        }
        let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if ring.is_none() {
            *ring = Some(names());
        }
    }

    /// The motions it waited for itself through, if it ever did.
    pub fn ring(&self) -> Option<Vec<String>> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether it is the same all the way from `from` to `to`, as far as that is
    /// known. (All that it moves asks so, one after the other.)
    pub(crate) fn holds(&self, from: f64, to: f64) -> bool {
        /// So many moments are looked at, one by one, at most.
        const LOOKED_AT: f64 = 8.0;
        let asked = [from, to].map(f64::to_bits);
        let last = *self.held.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, held)) = last.filter(|(of, _)| *of == asked) {
            return held;
        }
        // (In steps of half a moment none is left out.)
        let steps = self.motion.lasts().map(|l| ((to - from) / (l / 2.0)).ceil());
        let held = self.motion.holds(from, to)
            || steps.is_some_and(|n| {
                let first = self.at(from);
                let at = |k: u32| from + (to - from) * f64::from(k) / n.max(1.0);
                n <= LOOKED_AT && (1..=n as u32).all(|k| self.at(at(k)) == first)
            });
        *self.held.lock().unwrap_or_else(|e| e.into_inner()) = Some((asked, held));
        held
    }

    /// The figure it moves, when it is one.
    pub fn rig(&self) -> Option<&Rig> {
        self.motion.rig()
    }

    /// See [`Motion::ahead`].
    pub(crate) fn ahead(&self, of: &str, by: f64) -> Option<Arc<Shared>> {
        self.motion.ahead(of, by)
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
    /// The first of its numbers, by the time alone where that tells it.
    pub fn first(&self, t: f64) -> f64 {
        let motion = &self.of.motion;
        let alone = motion.alone(self.from, motion.moment(t));
        alone.unwrap_or_else(|| self.of.at(t).get(self.from).copied().unwrap_or(0.0))
    }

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

    /// What is worked out within a ring counts for who asked just then; asked for
    /// by itself, it holds for good.
    #[test]
    fn what_a_ring_cuts_short_does_not_last() {
        use std::sync::{Mutex, OnceLock};
        type Link = Arc<OnceLock<Arc<Shared>>>;
        /// Follows another, and notes whether where that was holds.
        struct Follows(Link, Arc<Mutex<Vec<bool>>>);
        impl Motion for Follows {
            fn at(&self, t: f64) -> Vec<f64> {
                let (v, holds) = lasting(|| self.0.get().map_or(0.0, |o| o.at(t)[0]));
                self.1.lock().unwrap().push(holds);
                vec![1.0 + v]
            }
            fn rest(&self, _: f64) -> Vec<f64> {
                vec![100.0]
            }
        }
        let notes = || Arc::new(Mutex::new(Vec::new()));
        let ((hand, cup), (by_hand, by_cup)) = ((Link::default(), Link::default()), (notes(), notes()));
        let a = Shared::new(Follows(cup.clone(), by_hand.clone()));
        let b = Shared::new(Follows(hand.clone(), by_cup.clone()));
        // One follows the other, which follows nothing: both hold.
        cup.set(b.clone()).ok();
        assert_eq!(a.at(0.0)[0], 2.0);
        assert_eq!(
            (by_hand.lock().unwrap().clone(), by_cup.lock().unwrap().clone()),
            (vec![true], vec![true])
        );
        // Each the other: the one within was cut short; the one that was asked
        // has what it asked for itself.
        hand.set(a.clone()).ok();
        assert_eq!(a.at(1.0)[0], 102.0);
        assert!(!by_cup.lock().unwrap()[1]);
        // And what asked for something in no ring isn't told of one before.
        assert!(lasting(|| ()).1);
    }

    /// Eyes on a mug, the mug in a hand, the hand at the mouth, the mouth turned
    /// by the eyes: by whoever is asked first, all but the eyes is exact.
    #[test]
    fn what_gives_way_is_where_a_ring_is_cut() {
        use std::sync::OnceLock;
        struct Link {
            name: &'static str,
            of: Arc<OnceLock<Arc<Shared>>>,
            times: f64,
            gives_way: bool,
        }
        impl Motion for Link {
            fn at(&self, t: f64) -> Vec<f64> {
                vec![1.0 + self.times * self.of.get().map_or(0.0, |o| o.at(t)[0])]
            }
            fn rest(&self, _: f64) -> Vec<f64> {
                vec![0.0]
            }
            fn gives_way(&self) -> bool {
                self.gives_way
            }
            fn name(&self) -> &str {
                self.name
            }
        }
        let cells: Vec<Arc<OnceLock<Arc<Shared>>>> = (0..3).map(|_| Arc::new(OnceLock::new())).collect();
        let link = |name, of: usize, times, gives_way| {
            Shared::new(Link {
                name,
                of: cells[of].clone(),
                times,
                gives_way,
            })
        };
        // eyes -> mug -> hand -> eyes
        let (eyes, mug, hand) = (
            link("eyes", 1, 0.1, true),
            link("mug", 2, 1.0, false),
            link("hand", 0, 1.0, false),
        );
        for (c, m) in cells.iter().zip([&eyes, &mug, &hand]) {
            c.set(m.clone()).ok();
        }
        // Without the eyes the hand is 1 and the mug 2: the eyes are 1.2. With
        // them, the hand is 2.2 and the mug 3.2.
        let of = |m: &Arc<Shared>, t: f64| m.at(t)[0];
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
        for (t, order) in [
            (1.0, [&eyes, &mug, &hand]),
            (2.0, [&hand, &mug, &eyes]),
            (3.0, [&mug, &hand, &eyes]),
        ] {
            order.iter().for_each(|m| {
                of(m, t);
            });
            close(of(&eyes, t), 1.2);
            close(of(&hand, t), 2.2);
            close(of(&mug, t), 3.2);
        }
        assert!([&eyes, &mug, &hand].iter().all(|m| m.ring().is_none()));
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
