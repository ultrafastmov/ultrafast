//! What a motion comes to in a ring holds only for who asks (see
//! [`super::Shared::at`]): a thing in both hands of a figure is where one hand
//! is, that is where its body leans to, and that is as far as the other hand
//! needs, for where the thing is. Each of them asks for the others more than
//! once and for more than one moment, and each time the whole ring is behind
//! that: worked out anew every time, it takes for ever. So while something goes
//! round, all that a motion asks is noted with what it was told, and what came of
//! it is remembered with that. Where it would be told the same again, the same
//! comes of it. (And where it is told something else every time, as each of many
//! moments waits for all others in every order of those, that ends: see [`too_often`].)

use super::{BUSY, FRESH, PROBES, Round, goes_to, working};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::Arc;

/// So much is remembered at most, asks and numbers, and then all forgotten.
const MOST: usize = 1 << 20;

/// So often is one motion worked out for a moment, at most, for one that is asked
/// for: 50 times is much for a film that makes sense. And so often for one that took
/// more before.
const TIMES: [u32; 2] = [300, 20];

/// A motion, or what tells a figure's arm where to reach, at a moment.
pub(crate) type Who = (usize, u64);

/// Something that is asked while a motion is worked out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Ask {
    /// What is known of a motion at a moment.
    Known(Who),
    /// What is known beside that ([`super::Shared::beside`]).
    Beside(Who),
    /// Whether it is being worked out already.
    Busy(Who),
    /// The same of one that gives way.
    GivesWay(Who),
    /// Whether what an arm reaches for is being asked where it is already.
    Reached(Who),
    /// Which figure is put aside just now ([`Aside`]).
    Aside,
    /// Whether the late bones of a figure are being worked out already.
    Late(usize),
    /// Whether that way round of a hand of a figure's is.
    Way(usize, crate::rig::WayOf),
}

/// What it was told.
#[derive(Debug, Clone)]
pub(crate) enum Told {
    No,
    Yes,
    Numbers(Arc<Vec<f64>>),
    Beside(Option<f64>),
    /// It is being worked out: that goes round. `void`: for one that can do nothing
    /// with that ([`super::whole`]). `hidden`: for one that wants to know
    /// ([`super::probe`]), and nobody else is told.
    Round {
        void: bool,
        hidden: bool,
    },
    Aside(Option<Aside>),
}

/// Whose figure is put a little aside, when, and how far.
pub(crate) type Aside = (usize, f64, f64);

impl Told {
    /// Whether what came of `self` comes of `now` as well.
    fn holds(&self, now: &Told) -> bool {
        match (self, now) {
            (Told::No, Told::No) | (Told::Yes, Told::Yes) => true,
            (Told::Numbers(a), Told::Numbers(b)) => {
                let same = |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits();
                Arc::ptr_eq(a, b) || a.len() == b.len() && a.iter().zip(&**b).all(same)
            }
            (Told::Beside(a), Told::Beside(b)) => a.map(f64::to_bits) == b.map(f64::to_bits),
            (Told::Yes, Told::Round { .. }) => true,
            // (Whoever was told of it already needn't be again.)
            (Told::Round { void, hidden }, Told::Round { void: v, hidden: h }) => v == void && (*h || !hidden),
            (Told::Aside(a), Told::Aside(b)) => {
                let bits = |a: &Option<Aside>| a.map(|a| (a.0, a.1.to_bits(), a.2.to_bits()));
                bits(a) == bits(b)
            }
            _ => false,
        }
    }
}

/// What was asked, each by its number.
#[derive(Default)]
struct Asked {
    /// All of it, in turn, and what was told the first time.
    first: Vec<(u32, Told)>,
    /// What came to be known meanwhile.
    learnt: Vec<(u32, Told)>,
}

/// What a motion asked so far, or what works something out for one.
struct Note {
    asked: Asked,
    /// By number: whether that was asked before, and told no more than yes.
    seen: Vec<[bool; 2]>,
    /// Which of the motions being worked out that is.
    of: usize,
}

impl Note {
    fn new() -> Note {
        Note {
            asked: Asked::default(),
            seen: Vec::new(),
            of: BUSY.with_borrow(Vec::len).saturating_sub(1),
        }
    }

    /// What was asked so before; from now on that was.
    fn sees(&mut self, k: u32) -> &mut [bool; 2] {
        let k = k as usize;
        if self.seen.len() <= k {
            self.seen.resize(k + 1, [false; 2]);
        }
        &mut self.seen[k]
    }

    fn first(&mut self, k: u32, told: &Told) {
        // (Where it wants to know that itself, it does whoever asks for it; what it
        // asks outright, too, counts by itself.)
        let yes = match told {
            Told::Yes => true,
            Told::Round { .. } => PROBES.with_borrow(|p| p.last().is_some_and(|p| p.from > self.of)),
            _ => false,
        };
        let seen = self.sees(k);
        if seen[0] || yes && seen[1] {
            return;
        }
        seen[usize::from(yes)] = true;
        self.asked.first.push((k, if yes { Told::Yes } else { told.clone() }));
    }
}

/// What came of a motion.
struct Came {
    asked: Asked,
    numbers: Arc<Vec<f64>>,
    /// It is known from then on, as long as nothing from before counts.
    kept: bool,
    /// The motions that wait for it and that it waited for.
    round: Vec<Who>,
    /// It asked for a number that isn't known yet.
    guessed: bool,
}

/// What is asked while something goes round, and what came of that.
#[derive(Default)]
struct Ring {
    numbers: HashMap<Ask, u32>,
    asks: Vec<Ask>,
    /// What is known here, by number, as far as that was asked.
    known: Vec<Option<Told>>,
    /// All else isn't: nothing from before counts.
    afresh: bool,
    /// Of the motions being worked out, outermost first, and of what holds only
    /// for some of what they ask.
    notes: Vec<Note>,
    /// What came of each, and whether that was as if nothing from before counted.
    came: HashMap<(Who, bool), Vec<Came>>,
    /// How much that is, in all.
    many: usize,
    /// How often each was worked out, per step of the outermost arm window.
    times: HashMap<(Who, usize), u32>,
    /// [`LEARNT`] since when.
    since: u64,
}

impl Ring {
    fn number(&mut self, ask: Ask) -> u32 {
        *self.numbers.entry(ask).or_insert_with(|| {
            self.asks.push(ask);
            self.asks.len() as u32 - 1
        })
    }

    fn know(&mut self, k: u32, told: &Told) {
        let k = k as usize;
        if self.known.len() <= k {
            self.known.resize(k + 1, None);
        }
        self.known[k] = Some(told.clone());
    }

    /// Whether it would be told the same now.
    fn holds(&self, (k, was): &(u32, Told)) -> bool {
        match self.asks[*k as usize] {
            Ask::Known(_) | Ask::Beside(_) => match self.known.get(*k as usize) {
                Some(Some(now)) => was.holds(now),
                _ => self.afresh && matches!(was, Told::No),
            },
            ask => was.holds(&now(ask)),
        }
    }

    /// Notes what is known now, as long as nothing from before counts or for good.
    fn learnt(&mut self, k: u32, told: Told) {
        self.know(k, &told);
        if let Some(note) = self.notes.last_mut() {
            note.asked.learnt.push((k, told));
        }
    }

    /// Takes the notes from the `of`th on away: who comes before asked for that,
    /// too, but for what is not `out` there.
    fn ends(&mut self, of: usize, out: impl Fn(Ask) -> bool) -> Option<Asked> {
        let note = self.notes.drain(of..).next()?;
        if let Some(who) = self.notes.last_mut() {
            let out = |k: &u32| out(self.asks[*k as usize]);
            let first = note.asked.first.iter().filter(|(k, _)| out(k));
            first.for_each(|(k, told)| who.first(*k, told));
            let learnt = note.asked.learnt.iter().filter(|(k, _)| out(k));
            who.asked.learnt.extend(learnt.cloned());
        }
        Some(note.asked)
    }
}

/// Something that is being worked out, and that can't wait for itself.
struct Under {
    /// None: from here on nothing is reached for yet ([`alone`]).
    way: Option<Ask>,
    /// It was asked for again.
    again: bool,
}

thread_local! {
    /// While something goes round.
    static RING: RefCell<Option<Ring>> = const { RefCell::new(None) };
    /// Another number as soon as more is known for good.
    static LEARNT: Cell<u64> = const { Cell::new(0) };
    static UNDER: RefCell<Vec<Under>> = const { RefCell::new(Vec::new()) };
    static ASIDE: Cell<Option<Aside>> = const { Cell::new(None) };
    /// How often one may be worked out ([`TIMES`]). None: one was too often.
    static MAY: Cell<Option<u32>> = const { Cell::new(Some(TIMES[0])) };
    static STEP: Cell<usize> = const { Cell::new(0) };
    /// What waited for each other then.
    static WAITED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    /// Nothing that came of a motion is used again.
    static FORGETS: Cell<bool> = const { Cell::new(false) };
}

/// Whether two moments are one. (A moment that is taken to another clock and
/// back may not be the same to the last bit.)
pub(crate) fn same(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-7
}

/// Where among what is being worked out that is.
fn under(all: &[Under], ask: Ask) -> Option<usize> {
    let Ask::Reached((of, t)) = ask else {
        return all.iter().position(|u| u.way == Some(ask));
    };
    let from = all.iter().rposition(|u| u.way.is_none()).map_or(0, |k| k + 1);
    let is =
        |u: &Under| matches!(u.way, Some(Ask::Reached(b)) if b.0 == of && same(f64::from_bits(b.1), f64::from_bits(t)));
    all[from..].iter().position(is).map(|k| from + k)
}

/// What is told now, of all but what is known.
fn now(ask: Ask) -> Told {
    match ask {
        Ask::Known(_) | Ask::Beside(_) => Told::No,
        Ask::Busy(who) | Ask::GivesWay(who) => match BUSY.with_borrow(|busy| working(busy, who.0 as *const _, who.1)) {
            Some(from) => PROBES.with_borrow(|p| Told::Round {
                void: p.last().is_some_and(|p| p.whole && from < p.from),
                hidden: p.iter().any(|p| from < p.from),
            }),
            None => Told::No,
        },
        Ask::Aside => Told::Aside(ASIDE.get()),
        ask => match UNDER.with_borrow(|all| under(all, ask)) {
            Some(_) => Told::Yes,
            None => Told::No,
        },
    }
}

/// Notes that something goes round, or isn't known yet: from here on what is
/// asked is noted, until all is worked out.
pub(super) fn begin() {
    if BUSY.with_borrow(|b| !b.is_empty()) {
        RING.with_borrow_mut(|ring| {
            ring.get_or_insert_default();
        });
    }
}

/// All is worked out.
pub(super) fn end() {
    RING.set(None);
    may(false);
}

/// Something sets off to be worked out. `long`: something that took too long before.
pub(super) fn may(long: bool) {
    MAY.set(Some(TIMES[usize::from(long)]));
}

/// Whether some motion was worked out too often. What isn't known by then is told as it
/// is by itself, and nothing of that is kept but what was asked for at first.
pub(super) fn too_often() -> bool {
    MAY.get().is_none()
}

/// What waited for each other when that was so: by name, what waits for itself first.
pub(super) fn waited() -> Vec<String> {
    WAITED.with_borrow(Vec::clone)
}

/// Each step of a smoothed arm can ask for the same grip at the end of a hold.
/// Count these independent solves separately, even when none of the steps are
/// cached yet. Repeated windows and nested arms still share the same limits.
pub(crate) fn arm_step<T>(index: usize, work: impl FnOnce() -> T) -> T {
    if STEP.get() != 0 {
        return work();
    }
    struct Step;
    impl Drop for Step {
        fn drop(&mut self) {
            STEP.set(0);
        }
    }
    let _step = Step;
    STEP.set(index + 1);
    work()
}

/// Notes that `me` is worked out once more.
fn once_more(ring: &mut Ring, me: Who) {
    #[cfg(test)]
    if FORGETS.get() {
        return;
    }
    let times = ring.times.entry((me, STEP.get())).or_default();
    *times += 1;
    if MAY.get().is_none_or(|most| *times <= most) {
        return;
    }
    MAY.set(None);
    let names = BUSY.with_borrow(|b| b.iter().map(|w| w.name.to_string()).collect::<Vec<_>>());
    let again = |k: &usize| !names[*k].is_empty() && names[..*k].contains(&names[*k]);
    let again: Vec<String> = (0..names.len()).filter(again).map(|k| names[k].clone()).collect();
    let all = || names.into_iter().filter(|n| !n.is_empty()).collect();
    WAITED.set(if again.is_empty() { all() } else { again });
}

/// Notes what was asked, and what was `told`.
pub(super) fn asked(ask: Ask, told: impl FnOnce() -> Told) {
    RING.with_borrow_mut(|ring| {
        let Some(ring) = ring else { return };
        let (k, told) = (ring.number(ask), told());
        if matches!(ask, Ask::Known(_) | Ask::Beside(_)) {
            ring.know(k, &told);
        }
        if let Some(note) = ring.notes.last_mut() {
            note.first(k, &told);
        }
    });
}

/// Notes that something was asked that isn't about what is known.
pub(super) fn asked_now(ask: Ask) {
    asked(ask, || now(ask));
}

/// Notes that something is known now, as long as nothing from before counts or
/// for good.
pub(super) fn knows(ask: Ask, told: impl FnOnce() -> Told) {
    RING.with_borrow_mut(|ring| {
        if let Some(ring) = ring {
            let k = ring.number(ask);
            ring.learnt(k, told());
        }
    });
}

/// Notes that something is known for good that wasn't, and that isn't noted
/// otherwise.
pub(crate) fn learnt() {
    LEARNT.set(LEARNT.get() + 1);
}

/// While this is there, some of what is asked is told otherwise than without it:
/// that doesn't count for who asked for all of it.
struct Within {
    note: Option<usize>,
    out: fn(Ask) -> bool,
}

impl Within {
    fn new(out: fn(Ask) -> bool) -> Within {
        let note = RING.with_borrow_mut(|ring| {
            let notes = &mut ring.as_mut()?.notes;
            notes.push(Note::new());
            Some(notes.len() - 1)
        });
        Within { note, out }
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        if let Some(of) = self.note {
            RING.with_borrow_mut(|ring| ring.as_mut().and_then(|ring| ring.ends(of, self.out)));
        }
    }
}

/// While this is there, nothing from before is known.
pub(super) struct Nothing(Option<(Vec<Option<Told>>, bool)>, #[expect(dead_code)] Within);

impl Nothing {
    pub fn known() -> Nothing {
        let within = Within::new(|ask| !matches!(ask, Ask::Known(_) | Ask::Beside(_)));
        let was = RING.with_borrow_mut(|ring| {
            let ring = ring.as_mut()?;
            Some((
                std::mem::take(&mut ring.known),
                std::mem::replace(&mut ring.afresh, true),
            ))
        });
        Nothing(was, within)
    }
}

impl Drop for Nothing {
    fn drop(&mut self) {
        RING.with_borrow_mut(|ring| {
            if let Some(ring) = ring {
                (ring.known, ring.afresh) = self.0.take().unwrap_or_default();
            }
        });
    }
}

/// While this is there, what is asked is noted for one motion.
pub(super) struct Noting {
    note: Option<usize>,
    gives_way: bool,
    learnt: u64,
}

impl Noting {
    /// `gives_way`: nothing else that waits for it is found from in there.
    pub fn of(me: Who, gives_way: bool) -> Noting {
        let note = RING.with_borrow_mut(|ring| {
            let ring = ring.as_mut()?;
            once_more(ring, me);
            let mut note = Note::new();
            // (What it asks itself is its own affair.)
            for own in [
                Ask::Known(me),
                if gives_way { Ask::GivesWay(me) } else { Ask::Busy(me) },
            ] {
                note.sees(ring.number(own))[0] = true;
            }
            ring.notes.push(note);
            Some(ring.notes.len() - 1)
        });
        Noting {
            note,
            gives_way,
            learnt: LEARNT.get(),
        }
    }

    /// It is worked out: what it asked, if that says all.
    pub fn done(mut self) -> Option<Noted> {
        let (of, gives_way) = (self.note.take()?, self.gives_way);
        let out = move |ask: Ask| !(gives_way && matches!(ask, Ask::Busy(_)));
        let asked = RING.with_borrow_mut(|ring| ring.as_mut()?.ends(of, out))?;
        // (What found something out for good is told otherwise next time.)
        (self.learnt == LEARNT.get()).then_some(Noted(asked))
    }
}

impl Drop for Noting {
    fn drop(&mut self) {
        if let Some(of) = self.note {
            RING.with_borrow_mut(|ring| ring.as_mut().map(|ring| ring.notes.truncate(of)));
        }
    }
}

/// What a motion asked.
pub(super) struct Noted(Asked);

/// What came of motion `me` before, if it would be told the same now. What it
/// asked, and found out, is noted as it was then.
pub(super) fn before(me: Who) -> Option<Arc<Vec<f64>>> {
    #[cfg(test)]
    if FORGETS.get() {
        return None;
    }
    let (numbers, round, again, guessed) = RING.with_borrow_mut(|ring| {
        let ring = ring.as_mut()?;
        if ring.since != LEARNT.get() {
            return None;
        }
        let afresh = FRESH.with_borrow(Option::is_some);
        let all = ring.came.get(&(me, afresh))?;
        let was = all
            .iter()
            .rev()
            .find(|was| was.asked.first.iter().all(|a| ring.holds(a)))?;
        let again = was.asked.first.iter().filter(|(_, told)| matches!(told, Told::Yes));
        let again: Vec<Ask> = again.map(|(k, _)| ring.asks[*k as usize]).collect();
        let came = (was.numbers.clone(), was.round.clone(), again, was.guessed);
        let (mut learnt, kept) = (was.asked.learnt.clone(), was.kept);
        if let Some(note) = ring.notes.last_mut() {
            was.asked.first.iter().for_each(|(k, told)| note.first(*k, told));
        }
        if kept {
            let k = ring.number(Ask::Known(me));
            learnt.push((k, Told::Numbers(came.0.clone())));
        }
        for (k, told) in learnt {
            put_afresh(ring.asks[k as usize], &told);
            ring.learnt(k, told);
        }
        Some(came)
    })?;
    BUSY.with_borrow(|busy| {
        let round = round.iter().filter_map(|who| working(busy, who.0 as *const _, who.1));
        round.for_each(goes_to);
    });
    UNDER.with_borrow_mut(|all| {
        for ask in again {
            if let Some(k) = under(all, ask) {
                all[k].again = true;
            }
        }
    });
    if guessed {
        super::guessed();
    }
    Some(numbers)
}

/// Remembers what came of `me`, and what it asked. `kept`: it is known from then
/// on, as long as nothing from before counts.
pub(super) fn remember(me: Who, noted: Noted, numbers: &Arc<Vec<f64>>, kept: bool, round: Round, guessed: bool) {
    let round = BUSY.with_borrow(|busy| {
        // (So deep down, what it waited for isn't told apart.)
        let bits = (busy.len() <= u64::BITS as usize).then(|| (0..busy.len()).filter(|k| round.all & bit(*k) != 0))?;
        Some(bits.map(|k| (busy[k].of as usize, busy[k].key)).collect())
    });
    let Some(round) = round else { return };
    RING.with_borrow_mut(|ring| {
        let Some(ring) = ring else { return };
        if ring.many >= MOST || ring.since != LEARNT.get() {
            ring.came.clear();
            (ring.many, ring.since) = (0, LEARNT.get());
        }
        ring.many += 1 + noted.0.first.len() + noted.0.learnt.len() + numbers.len();
        let afresh = FRESH.with_borrow(Option::is_some);
        ring.came.entry((me, afresh)).or_default().push(Came {
            asked: noted.0,
            numbers: numbers.clone(),
            kept,
            round,
            guessed,
        });
    });
}

/// Keeps something for as long as nothing from before counts.
pub(super) fn put_afresh(ask: Ask, told: &Told) {
    FRESH.with_borrow_mut(|f| {
        if let Some(f) = f {
            match (ask, told) {
                (Ask::Known(who), Told::Numbers(v)) => drop(f.kept.insert(who, v.clone())),
                (Ask::Beside(who), Told::Beside(v)) => drop(f.beside.insert(who, *v)),
                _ => {}
            }
        }
    });
}

/// The bit of the `k`th, if it has one.
pub(super) fn bit(k: usize) -> u64 {
    1u64.checked_shl(k as u32).unwrap_or(0)
}

/// While this is there, something is being worked out that can't wait for itself.
pub(crate) struct Once(usize);

impl Once {
    /// None: it is being worked out already, and now asked for again.
    pub fn start(way: Ask) -> Option<Once> {
        let is = UNDER.with_borrow_mut(|all| under(all, way).map(|k| all[k].again = true).is_some());
        asked(way, || if is { Told::Yes } else { Told::No });
        (!is).then(|| Once::put(Some(way)))
    }

    fn put(way: Option<Ask>) -> Once {
        UNDER.with_borrow_mut(|all| {
            all.push(Under { way, again: false });
            Once(all.len() - 1)
        })
    }

    /// Whether it was asked for again.
    pub fn again(&self) -> bool {
        UNDER.with_borrow(|all| all[self.0].again)
    }
}

impl Drop for Once {
    fn drop(&mut self) {
        UNDER.with_borrow_mut(|all| all.truncate(self.0));
    }
}

/// Works out `f` as if nothing were reached for yet, and nothing put aside.
pub(crate) fn alone<T>(f: impl FnOnce() -> T) -> T {
    let _within = Within::new(|ask| !matches!(ask, Ask::Reached(_)));
    let _alone = Once::put(None);
    aside(None, f)
}

/// Works out `f` with a figure put aside, or none.
pub(crate) fn aside<T>(to: Option<Aside>, f: impl FnOnce() -> T) -> T {
    struct Back(Option<Aside>);
    impl Drop for Back {
        fn drop(&mut self) {
            ASIDE.set(self.0);
        }
    }
    let _within = Within::new(|ask| ask != Ask::Aside);
    let _back = Back(ASIDE.replace(to));
    f()
}

/// Which figure is put aside just now.
pub(crate) fn put_aside() -> Option<Aside> {
    let is = ASIDE.get();
    asked(Ask::Aside, || Told::Aside(is));
    is
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn independent_arm_steps_count_separately_but_nested_steps_do_not() {
        let mut ring = Ring::default();
        let mut ask = || once_more(&mut ring, (1, 0));
        for i in 0..2 {
            arm_step(i, || {
                for _ in 0..TIMES[0] {
                    ask();
                }
            });
        }
        ask();
        assert!(!too_often());
        arm_step(0, || arm_step(2, ask));
        let stopped = too_often();
        end();
        assert!(stopped);
    }

    /// How one number asks for another.
    #[derive(Debug, Clone)]
    enum How {
        Plainly,
        Probed,
        Whole,
        Afresh,
        Beside,
        Reached,
        Late,
        Alone,
        Aside,
        /// Kept for good when that holds.
        Kept(Arc<OnceLock<f64>>),
    }

    type All = Arc<OnceLock<Vec<Arc<Shared>>>>;

    /// A number that is worked out from others: how it asks, for which, how much
    /// earlier, and how much that counts.
    struct Sum {
        of: Vec<(How, usize, f64, f64)>,
        all: All,
        name: String,
        gives_way: bool,
        guesses: bool,
        /// How often one of them was worked out.
        times: Arc<AtomicUsize>,
    }

    /// So often at most.
    const MANY: usize = 20_000;

    impl Motion for Sum {
        fn at(&self, t: f64) -> Vec<f64> {
            let mut sum = put_aside().map_or(1.0, |a| 1.0 + a.2);
            if self.times.fetch_add(1, Ordering::Relaxed) >= MANY {
                return vec![sum];
            }
            if self.guesses {
                guessed();
            }
            for (how, k, before, much) in &self.of {
                let (of, t) = (&self.all.get().unwrap()[*k], (t - before).max(0.0));
                let at = || of.at(t)[0];
                let once = |way: Ask| match Once::start(way) {
                    Some(once) => at() + if once.again() { 0.5 } else { 0.0 },
                    None => 7.0,
                };
                sum += much
                    * match how {
                        How::Plainly => at(),
                        How::Probed => {
                            let (v, round) = probe(at);
                            v + if round { 0.25 } else { 0.0 }
                        }
                        How::Whole => whole(at).unwrap_or(3.0),
                        How::Afresh => afresh(at),
                        How::Beside => of.beside(t, || whole(|| afresh(at))).unwrap_or(5.0),
                        How::Reached => once(Ask::Reached((*k, t.to_bits()))),
                        How::Late => once(Ask::Late(*k)),
                        How::Alone => alone(at),
                        How::Aside => aside(Some((*k, t, 1.0)), at),
                        How::Kept(cell) => cell.get().copied().unwrap_or_else(|| {
                            let (v, lasts) = lasting(at);
                            if lasts {
                                cell.set(v).ok();
                                learnt();
                            }
                            v
                        }),
                    };
            }
            vec![sum]
        }

        fn rest(&self, _: f64) -> Vec<f64> {
            vec![100.0]
        }

        fn gives_way(&self) -> bool {
            self.gives_way
        }

        fn name(&self) -> &str {
            &self.name
        }
    }

    /// Numbers that ask for each other, each by which it asks, for which, how much
    /// earlier and how much that counts; and how often one was worked out so far.
    fn sums(of: Vec<Vec<(How, usize, f64, f64)>>) -> (Vec<Arc<Shared>>, Arc<AtomicUsize>) {
        let (all, times) = (All::default(), Arc::new(AtomicUsize::new(0)));
        let sum = |(k, of): (usize, Vec<_>)| {
            Shared::new(Sum {
                of,
                all: all.clone(),
                name: format!("n{k}"),
                gives_way: false,
                guesses: false,
                times: times.clone(),
            })
        };
        let list: Vec<Arc<Shared>> = of.into_iter().enumerate().map(sum).collect();
        all.set(list.clone()).ok();
        (list, times)
    }

    /// Each of thirty asks for all others, at the same moment: in every order of them
    /// that would never end. It does, says so, and is quick from then on; and who has
    /// nothing to do with them is what it is.
    #[test]
    fn what_waits_for_too_many_others_ends() {
        let ask = |k: usize| (How::Plainly, k, 0.0, 0.01);
        let mut of: Vec<Vec<_>> = (0..30)
            .map(|k| (0..30).filter(|o| *o != k).map(ask).collect())
            .collect();
        of.push(vec![(How::Plainly, 31, 0.0, 1.0)]);
        of.push(vec![]);
        let (all, times) = sums(of);
        let is = all[0].at(1.0);
        assert!(is[0].is_finite());
        let first = times.swap(0, Ordering::Relaxed);
        assert!((1000..MANY).contains(&first), "{first} times");
        assert_eq!(all[0].at(1.0), is);
        assert_eq!(times.load(Ordering::Relaxed), 0);
        let named = all[0].ring().unwrap();
        assert!(named.len() > 1 && named.iter().all(|n| n.starts_with('n')), "{named:?}");
        assert!(all[0].at(2.0)[0].is_finite());
        let then = times.swap(0, Ordering::Relaxed);
        assert!(then * 5 < first, "{then} times, {first} before");
        assert_eq!((all[30].at(1.0)[0], all[30].ring()), (2.0, None));
    }

    /// Each of forty asks the next one twice, and the last the first: worked out
    /// anew for each who asks, that would never end.
    #[test]
    fn a_ring_is_worked_out_once_for_who_asks_the_same() {
        let next = |k: usize, how: fn() -> How| (how(), (k + 1) % 40, 0.0, 0.5);
        for (first, second) in [
            ((|| How::Plainly) as fn() -> How, (|| How::Plainly) as fn() -> How),
            (|| How::Probed, || How::Plainly),
            (|| How::Reached, || How::Reached),
        ] {
            let (all, times) = sums((0..40).map(|k| vec![next(k, first), next(k, second)]).collect());
            assert!(all[0].at(1.0)[0] > 40.0);
            let n = times.load(Ordering::Relaxed);
            assert!(n <= 4 * 40, "{n} times");
        }
    }

    /// Three that ask for each other: each is something else for the one that waits
    /// for it, and what it was for one isn't told another.
    #[test]
    fn what_came_of_a_ring_counts_only_for_who_asks_the_same() {
        let ask = |k: usize, much: f64| (How::Plainly, k, 0.0, much);
        let (all, _) = sums(vec![
            vec![ask(1, 1.0), ask(2, 1.0)],
            vec![ask(0, 0.1), ask(2, 0.1)],
            vec![ask(0, 0.1), ask(1, 0.1)],
        ]);
        // As the first asks, the second waits for it (100) and asks the third, that
        // waits for both: 21. So 1 + 10 + 2.1; and the third the same.
        assert!((all[0].at(1.0)[0] - (1.0 + 2.0 * 13.1)).abs() < 1e-9);
    }

    /// Who can do nothing with what goes round isn't told the rest of it, and that
    /// leaves nothing behind.
    #[test]
    fn what_goes_round_for_nothing_ends_at_once() {
        // The first asks whether it can have the second, that asks for the first and
        // then for the third.
        let ask = |how: How, k: usize| (how, k, 0.0, 1.0);
        let cell = Arc::new(OnceLock::new());
        let (all, times) = sums(vec![
            vec![ask(How::Whole, 1)],
            vec![
                ask(How::Plainly, 0),
                ask(How::Plainly, 2),
                ask(How::Beside, 2),
                ask(How::Kept(cell.clone()), 2),
            ],
            vec![],
        ]);
        assert_eq!(all[0].at(1.0)[0], 4.0);
        assert_eq!(times.load(Ordering::Relaxed), 2);
        assert_eq!((cell.get(), all[2].beside(1.0, || None)), (None, None));
        // By itself the second has the first, that can't have it, and all else.
        assert_eq!(all[1].at(1.0)[0], 1.0 + 4.0 + 1.0 + 1.0 + 1.0);
        assert_eq!(cell.get(), Some(&1.0));
    }

    /// Numbers that ask for each other in every way, at random: nobody is told
    /// anything else than when nothing that came of one is used again.
    #[test]
    fn what_is_used_again_is_what_would_come_of_it_again() {
        struct Dice(u64);
        impl Dice {
            /// One of so many.
            fn of(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 20) as usize % n
            }
        }
        /// What they all are, asked in some order; whether each goes round, and by
        /// what; how often one was worked out.
        type Told = (Vec<(u64, Option<Vec<String>>)>, usize);
        let told = |seed: u64, forgets: bool| -> Told {
            let dice = &mut Dice(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let (all, times) = (All::default(), Arc::new(AtomicUsize::new(0)));
            let many = 2 + dice.of(6);
            let list: Vec<Arc<Shared>> = (0..many)
                .map(|k| {
                    let of = (0..1 + dice.of(3)).map(|_| {
                        let how = match dice.of(14) {
                            0 => How::Probed,
                            1 => How::Whole,
                            2 => How::Afresh,
                            3 => How::Beside,
                            4 => How::Reached,
                            5 => How::Late,
                            6 => How::Alone,
                            7 => How::Aside,
                            8 => How::Kept(Arc::default()),
                            _ => How::Plainly,
                        };
                        let before = if dice.of(4) == 0 { 1.0 } else { 0.0 };
                        (how, dice.of(many), before, 0.1 + 0.07 * dice.of(10) as f64)
                    });
                    Shared::new(Sum {
                        of: of.collect(),
                        all: all.clone(),
                        name: format!("n{k}"),
                        gives_way: dice.of(6) == 0,
                        guesses: dice.of(12) == 0,
                        times: times.clone(),
                    })
                })
                .collect();
            all.set(list.clone()).ok();
            FORGETS.set(forgets);
            let told = (0..12).map(|_| {
                let of = &list[dice.of(many)];
                (of.at(dice.of(3) as f64)[0].to_bits(), of.ring())
            });
            let told = told.collect();
            FORGETS.set(false);
            (told, times.load(Ordering::Relaxed))
        };
        let (mut same, mut less) = (0, 0);
        for seed in 1..4000 {
            let (was, often) = told(seed, true);
            // (Some never end so, or as good as.)
            if often < MANY {
                let (is, times) = told(seed, false);
                assert_eq!(is, was, "{seed}");
                assert!(times <= often, "{seed}: {times} times, not {often}");
                same += 1;
                less += usize::from(times < often);
            }
        }
        assert!(same > 3000 && less > 500, "{same} of them, {less} less often");
    }
}
