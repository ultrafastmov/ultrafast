//! Which bones are arms, legs and spine, and how a body gives way so that a
//! hand gets where it reaches: it leans, and bends its knees when that isn't
//! enough.

use super::*;
use crate::computed;
use std::cell::{Cell, RefCell};

/// What a figure is told at a moment, before its arms and legs are solved.
#[derive(Debug, Clone)]
pub(super) struct Body {
    /// Each joint's turn (radians) and move.
    pub turn: Vec<f64>,
    pub shift: Vec<P>,
    /// The move of the whole of it.
    pub whole: P,
    /// Where what it does puts the end of an arm or leg, by its top.
    pub ends: Vec<Option<End>>,
    /// Where an arm with nothing to do rests, by its top.
    pub rests: Vec<Option<End>>,
    /// Which way what it does points an arm, by its top.
    pub aims: Vec<Option<Aim>>,
    /// How it bends for what it does.
    pub bends: Bend,
    /// How far its trunk is tipped forward of how it is posed (radians).
    pub tipped: f64,
    /// What it looks at, and how much each.
    pub looks: Vec<(P, f64)>,
    /// How wide its eyes are, and how open its mouth.
    pub eyes: f64,
    pub mouth: f64,
    /// 0..1, how much something other than its legs holds it up.
    pub held_up: f64,
    /// How long each bone looks, of its length (a leg that points toward us).
    pub short: Vec<f64>,
}

/// How a body bends to get down or out to something.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Bend {
    /// 0..1, leaning forward; below 0, back.
    pub lean: f64,
    /// 0..1, how far its knees let it down.
    pub down: f64,
}

impl Bend {
    /// Leaning forward, `knees` (0..1) of it its knees' too.
    pub fn fold(much: f64, knees: f64) -> Bend {
        Bend {
            lean: much,
            down: knees * much.max(0.0).powi(2),
        }
    }

    /// 0..1, how much it bends at all.
    pub fn much(self) -> f64 {
        self.lean.abs().max(self.down.sqrt())
    }

    /// 0..1, how much of it is its knees'.
    pub fn stoops(self) -> f64 {
        match self.down > 0.0 {
            true => self.down / self.lean.max(self.down.sqrt()),
            false => 0.0,
        }
    }

    /// The one of two that is more, as far down as either. Pulled forward by
    /// one and back by the other it gives way to both: nothing it does comes
    /// in a step as the one gets to be more than the other.
    pub fn or(self, o: Bend) -> Bend {
        let lean = match self.lean * o.lean < 0.0 {
            true => self.lean + o.lean,
            false if o.lean.abs() > self.lean.abs() => o.lean,
            false => self.lean,
        };
        Bend {
            lean,
            down: self.down.max(o.down),
        }
    }

    pub fn times(self, k: f64) -> Bend {
        Bend {
            lean: self.lean * k,
            down: self.down * k * k,
        }
    }
}

/// Where an arm or leg ends.
#[derive(Debug, Clone, Copy)]
pub(super) struct End {
    /// Own px.
    pub to: P,
    /// 0..1, from where it is posed, or steps.
    pub much: f64,
    /// The turn of the hand or foot, as drawn.
    pub pitch: Option<f64>,
}

/// Which way an arm points: turns from how it was drawn, with what holds it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Aim {
    pub upper: f64,
    pub lower: f64,
    pub hand: f64,
    pub much: f64,
}

/// Which bones are what.
#[derive(Debug, Clone, Default)]
pub(super) struct Parts {
    /// From the hips up to what holds the arms, and how much of a lean each
    /// takes.
    pub spine: Vec<(usize, f64)>,
    pub head: Option<usize>,
    /// The tops of the near and the far arm.
    pub arms: [Option<usize>; 2],
    /// The tops of the legs.
    pub legs: Vec<usize>,
    /// Where the legs turn, at rest.
    pub hip: P,
    /// The lengths of a leg and an arm.
    pub leg: f64,
    pub arm: f64,
    /// How high above the ground a leg's end is.
    pub ankle: f64,
}

/// How far it can lean forward and back (radians), and bend its knees (of a
/// leg's length), and how far its hips go back as it does.
const FORWARD: f64 = 1.36;
const BACK: f64 = 0.24;
const DOWN: f64 = 0.58;
const BEHIND: f64 = 0.16;
/// How much of a lean its hips take.
const HIPS: f64 = 0.3;

thread_local! {
    /// What arms reach for that is being asked where it is, so that the body
    /// knows how far to lean: which, when, and whether that asked where this
    /// body is.
    static ASKED: RefCell<Vec<(usize, f64, bool)>> = const { RefCell::new(Vec::new()) };
    /// A figure that is put a little aside, to see what goes along with it:
    /// whose arm reaches so, when, and how far.
    static ASIDE: Cell<Option<(usize, f64, f64)>> = const { Cell::new(None) };
}

/// While this is there, a figure is aside.
struct Tried(Option<(usize, f64, f64)>);

impl Tried {
    fn aside(key: usize, t: f64, by: f64) -> Tried {
        Tried(ASIDE.replace(Some((key, t, by))))
    }
}

impl Drop for Tried {
    fn drop(&mut self) {
        ASIDE.set(self.0);
    }
}

/// Works out `f` by itself: as if nothing reached for anything yet, and nothing
/// were tried.
pub(super) fn alone<T>(f: impl FnOnce() -> T) -> T {
    struct Back(Vec<(usize, f64, bool)>, Option<(usize, f64, f64)>);
    impl Drop for Back {
        fn drop(&mut self) {
            ASKED.set(std::mem::take(&mut self.0));
            ASIDE.set(self.1);
        }
    }
    let _back = Back(ASKED.take(), ASIDE.take());
    f()
}

/// What tells numbers that are worked out from others.
fn key(of: &std::sync::Arc<computed::Shared>) -> usize {
    std::sync::Arc::as_ptr(of) as usize
}

/// Whether two moments are one. (A moment that is taken to another clock and
/// back may not be the same to the last bit.)
fn same(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-7
}

impl Parts {
    pub fn of(bones: &[Bone], child: &[Option<usize>], lower: impl Fn(usize) -> Option<(usize, P)>) -> Parts {
        let legs: Vec<usize> = (0..bones.len()).filter(|b| bones[*b].leg.is_some()).collect();
        let of_leg = |b: usize| {
            let mut on = Some(b);
            while let Some(k) = on {
                if bones[k].leg.is_some() {
                    return true;
                }
                on = bones[k].parent;
            }
            false
        };
        let is_arm = |b: usize| {
            let bone = &bones[b];
            let told = bone.arm.is_some() || bone.bend.is_some() || bone.reach.is_some();
            (told || bone.id.starts_with("arm")) && child[b].is_some() && !of_leg(b)
        };
        // (`arm_near_fore` is an arm's name too: the topmost counts.)
        let under_arm = |b: usize| {
            let mut on = bones[b].parent;
            while let Some(k) = on {
                if is_arm(k) {
                    return true;
                }
                on = bones[k].parent;
            }
            false
        };
        let tops: Vec<usize> = (0..bones.len()).filter(|b| is_arm(*b) && !under_arm(*b)).collect();
        let far = |b: usize| {
            let id = bones[b].id.as_str();
            let named = |part: &str, end: char| id.contains(part) || id.ends_with(end);
            match bones[b].arm {
                Some(far) => Some(far),
                None if named("far", 'f') => Some(true),
                None if named("near", 'n') => Some(false),
                None => None,
            }
        };
        let mut arms = [None; 2];
        for &b in &tops {
            if let Some(far) = far(b) {
                arms[far as usize].get_or_insert(b);
            }
        }
        // Of the others the one drawn last is the nearer one.
        for &b in tops.iter().rev().filter(|b| far(**b).is_none()) {
            if let Some(side) = arms.iter_mut().find(|s| s.is_none()) {
                *side = Some(b);
            }
        }
        let head = (0..bones.len()).find(|b| bones[*b].looks == Looks::Head);
        let hip = match legs.len() {
            0 => [0.0; 2],
            n => {
                let all = legs.iter().fold([0.0; 2], |a, b| add(a, bones[*b].pivot));
                [all[0] / n as f64, all[1] / n as f64]
            }
        };
        let hips = legs.first().and_then(|b| bones[*b].parent);
        let mut spine = Vec::new();
        let mut on = arms.iter().flatten().next().and_then(|b| bones[*b].parent);
        while let Some(k) = on {
            on = bones[k].parent;
            spine.push((k, 1.0));
        }
        spine.reverse();
        // Hips tip a little, what is over them more.
        let over = spine.iter().filter(|s| Some(s.0) != hips).count();
        for s in &mut spine {
            s.1 = match (Some(s.0) == hips, over) {
                (true, 0) => 1.0,
                (true, _) => HIPS,
                (false, n) => (1.0 - if hips.is_some() { HIPS } else { 0.0 }) / n as f64,
            };
        }
        let long = |b: usize| {
            let (low, end) = lower(b)?;
            let joint = bones[low].pivot;
            Some((length(sub(joint, bones[b].pivot)) + length(sub(end, joint)), end))
        };
        let leg = legs.first().and_then(|b| long(*b));
        let arm = arms.iter().flatten().next().and_then(|b| long(*b));
        Parts {
            spine,
            head,
            arms,
            hip,
            leg: leg.map_or(0.0, |l| l.0),
            ankle: leg.map_or(0.0, |l| (-l.1[1]).max(0.0)),
            arm: arm.map_or(0.0, |a| a.0),
            legs,
        }
    }
}

impl Body {
    pub fn new(bones: usize) -> Body {
        Body {
            turn: vec![0.0; bones],
            shift: vec![[0.0; 2]; bones],
            whole: [0.0; 2],
            ends: vec![None; bones],
            rests: vec![None; bones],
            aims: vec![None; bones],
            bends: Bend::default(),
            tipped: 0.0,
            looks: Vec::new(),
            eyes: 0.0,
            mouth: 0.0,
            held_up: 0.0,
            short: vec![1.0; bones],
        }
    }

    /// Puts an end there, as much as it counts.
    pub fn put(&mut self, b: usize, end: End) {
        if end.much <= 0.0 {
            return;
        }
        self.ends[b] = Some(match self.ends[b] {
            // The later one takes over, as much as it counts.
            Some(was) if end.much < 1.0 => {
                let much = was.much * (1.0 - end.much) + end.much;
                let of = end.much / much;
                End {
                    to: mid(was.to, end.to, of),
                    much,
                    pitch: match (was.pitch, end.pitch) {
                        (Some(a), Some(b)) => Some(mixed(a, b, of)),
                        (a, b) => b.or(a),
                    },
                }
            }
            _ => end,
        });
    }

    pub fn look(&mut self, at: P, much: f64) {
        if much > 0.0 {
            self.looks.push((at, much));
        }
    }
}

/// The least of 0..1 that is enough (where `off` is no more than 0), or where
/// it is nearest to that.
fn enough(off: impl Fn(f64) -> f64) -> f64 {
    const STEPS: usize = 24;
    let at = |k: usize| k as f64 / STEPS as f64;
    let (mut best, mut least) = (0, f64::INFINITY);
    for k in 0..=STEPS {
        let o = off(at(k));
        if o < least - 1e-9 {
            (best, least) = (k, o);
        }
        if o <= 0.0 {
            break;
        }
    }
    // (It may be so between two steps only.)
    let (from, mut to) = (at(best.saturating_sub(1)), at((best + 1).min(STEPS)));
    if least > 0.0 {
        let mut a = from;
        for _ in 0..18 {
            let (p, q) = (a + (to - a) / 3.0, to - (to - a) / 3.0);
            match off(p) <= off(q) {
                true => to = q,
                false => a = p,
            }
        }
        to = (a + to) / 2.0;
        if off(to) > 0.0 {
            return to;
        }
    } else {
        to = at(best);
    }
    let mut out = from;
    for _ in 0..18 {
        let m = (out + to) / 2.0;
        match off(m) <= 0.0 {
            true => to = m,
            false => out = m,
        }
    }
    to
}

pub(super) fn mid(a: P, b: P, u: f64) -> P {
    [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]
}

impl Rig {
    /// A joint's place and turn, with the body bent by `lean` (radians) and
    /// moved by `by`.
    pub(super) fn joint(&self, b: usize, body: &Body, lean: f64, by: P) -> (P, f64) {
        let bone = &self.bones[b];
        let spine = self.parts.spine.iter().find(|s| s.0 == b);
        let turn = body.turn[b] + spine.map_or(0.0, |s| s.1 * lean);
        let (at, base) = match bone.parent {
            None => (add(add(bone.pivot, body.whole), by), 0.0),
            Some(p) => {
                let (at, t) = self.joint(p, body, lean, by);
                let mut d = sub(bone.pivot, self.bones[p].pivot);
                if self.deep.is_some() {
                    d[1] *= body.short[p];
                }
                (add(at, turned(d, t)), t)
            }
        };
        (add(at, body.shift[b]), base * (1.0 - bone.hang) + turn)
    }

    /// How far its legs can let it down: their length, when they hold it up.
    fn legs_under(&self, body: &Body) -> f64 {
        match self.parts.legs.len() {
            2 => self.parts.leg * (1.0 - body.held_up),
            _ => 0.0,
        }
    }

    /// How far it leans (radians) and where its hips go when it is bent so.
    pub(super) fn bent(&self, bend: Bend, body: &Body) -> (f64, P) {
        let Bend { lean, down } = bend;
        let legs = self.legs_under(body);
        // Its hips go back as it leans, more so with its knees bent.
        let back = match lean > 0.0 {
            true => 0.4 * lean + 0.6 * (down / lean).min(lean),
            false => 0.0,
        };
        let most = if lean < 0.0 { BACK } else { FORWARD };
        (most * lean, [-BEHIND * back * legs, DOWN * down * legs])
    }

    /// How it must bend for the arm `a` to get to `to` (own px) with the
    /// point it brings there (what it does: its palm), stretched no more than
    /// `most` of its length; as near as it can.
    pub(super) fn bend(&self, a: usize, to: P, body: &Body, t: f64, most: f64, does: bool) -> Bend {
        let none = Bend::default();
        let of = match does {
            true => self.grasps(a, &body.turn, t),
            false => self.brings(a, &body.turn, t),
        };
        let Some((low, end)) = of else {
            return none;
        };
        // (A hand kept level brings its wrist beside it.)
        let level = self.level(a, t).and_then(|(hand, turn, w)| {
            let (_, q) = self.brought_on(a, t, does).filter(|on| on.0 == hand)?;
            let joint = self.bones[hand].pivot;
            let there = sub(to, turned(sub(q, joint), turn));
            Some((mid(end, joint, w), mid(to, there, w)))
        });
        let (end, to) = level.unwrap_or((end, to));
        let Some(&(torso, _)) = self.parts.spine.first() else {
            return none;
        };
        let elbow = self.bones[low].pivot;
        let long = length(sub(elbow, self.bones[a].pivot)) + length(sub(end, elbow));
        let hip = self.joint(torso, body, 0.0, [0.0; 2]).0;
        let d = sub(to, hip);
        // Its knees bend for what is below its hips.
        let leg = self.parts.leg.max(1.0);
        let knees = smooth(d[1] / (0.65 * leg));
        // It gets down to what is beside or behind its legs as it stands:
        // leaning would take its shoulder away from that at first.
        let ahead = smooth((d[0] + (0.3 + 0.45 * knees) * long) / (0.6 * long.max(1e-9)));
        let upright = (1.0 - ahead) * self.legs_under(body) / leg;
        let squat = knees.max(smooth(d[1] / (0.3 * leg)));
        let of = |much: f64| {
            if much < 0.0 {
                return Bend::fold(much, 0.0);
            }
            let Bend { lean, down } = Bend::fold(much, knees);
            Bend {
                lean: lean * (1.0 - upright),
                down: down * (1.0 - upright) + squat * much * upright,
            }
        };
        // (A shoulder that goes along is there with the rest of it.)
        let from = |lean: f64, by: P| {
            let d = sub(to, self.joint(a, body, lean, by).0);
            sub(d, self.supple.along(d, long))
        };
        let off = |u: f64| {
            let (lean, by) = self.bent(of(u), body);
            length(from(lean, by)) / long.max(1e-9)
        };
        // As far as is easy for an arm at first, then only as far as it must:
        // the more it leans, the more of its length its arm gives, all it may
        // by a small lean already. One lean that is enough for both, so a place
        // that comes nearer never needs more of it; and it starts and ends
        // without a jolt.
        // (One that gets longer does so first, and bends its body little by
        // little.)
        const EASY: f64 = 0.88;
        let first = !does && self.supple.first();
        let (easy, most, all) = match first {
            true => (1.0, 0.97 + self.supple.longer, 0.3),
            false => (EASY.min(most), most, 0.1),
        };
        let gives = |x: f64| {
            let u = (x / all).clamp(0.0, 1.0);
            easy + (most - easy).max(0.0) * u * (2.0 - u)
        };
        let forth = |dir: f64| {
            let x = enough(|x| off(dir * x) - gives(x));
            x * smooth(x / 0.03)
        };
        // Toward it: ahead or below, unless it is well behind.
        let beyond = |x: f64, band: f64| smooth(x / (band * long.max(1e-9)) + 0.5);
        let back = beyond(-0.35 * long - d[0], 0.2) * beyond(0.5 * long - d[1], 0.8);
        // (Up to what is high it doesn't lean: that takes it no nearer.)
        let high = from(0.0, [0.0; 2]);
        let high = if first {
            smooth((-high[1] / length(high).max(1e-9) - 0.5) / 0.4)
        } else {
            0.0
        };
        let ahead = if back < 1.0 {
            of(forth(1.0) * (1.0 - high))
        } else {
            none
        };
        let behind = if back > 0.0 { forth(-1.0) } else { 0.0 };
        Bend {
            lean: ahead.lean * (1.0 - back) - behind * back,
            down: ahead.down * (1.0 - back),
        }
    }

    /// The numbers arm `a` is told by, when they are worked out.
    fn told_by(&self, a: usize) -> Option<&std::sync::Arc<computed::Shared>> {
        fn of(p: &Param) -> Option<&std::sync::Arc<computed::Shared>> {
            match p {
                Param::Computed(c) => Some(&c.of),
                _ => None,
            }
        }
        let (p, mix) = self.bones[a].reach.as_ref()?;
        of(p).or(mix.as_ref().and_then(of))
    }

    /// How far this figure is aside at `t`, while that is tried.
    pub(super) fn aside(&self, t: f64) -> f64 {
        let mine = |k: usize| {
            let arms = self.parts.arms.iter().flatten();
            arms.filter_map(|a| self.told_by(*a)).any(|of| key(of) == k)
        };
        match ASIDE.get() {
            Some((k, when, by)) if same(when, t) && mine(k) => by,
            _ => 0.0,
        }
    }

    /// How much (0..1) of a place at `t` is on this figure itself, and goes
    /// along with it: something an arm reaches, whose top is `arm`.
    pub fn goes_along(&self, arm: usize, t: f64, place: impl Fn() -> Option<P>) -> f64 {
        let Some(k) = self.told_by(arm).map(key) else {
            return 0.0;
        };
        let at = |by: f64| {
            let _tried = Tried::aside(k, t, by);
            let (v, _) = computed::probe(|| computed::afresh(&place));
            v.map(|to| to[0])
        };
        let goes = at(0.0).zip(at(1.0)).map_or(1.0, |(a, b)| b - a);
        goes.clamp(0.0, 1.0)
    }

    /// What arm `a` is told to reach (own px), and how much the body is to
    /// lean for it: as much as that counts, but not for what is on the body
    /// itself and goes along. (A hand on its way to its own mouth needs less
    /// and less of it.)
    fn reaches(&self, a: usize, t: f64) -> Option<(P, f64)> {
        let (p, mix) = self.bones[a].reach.as_ref()?;
        let place = || {
            let p = p.eval(t)?;
            Some([*p.first()?, *p.get(1)?])
        };
        // (A hold says how much its body leans for it, too.)
        let told = || {
            let w = mix.as_ref().and_then(|m| m.eval(t));
            let w = |k: usize| w.as_ref().and_then(|w| w.get(k).copied()).unwrap_or(1.0);
            let much = w(0).clamp(0.0, 1.0) * w(1).clamp(0.0, 1.0);
            (much > 0.0).then(place).flatten().map(|to| (to, much))
        };
        let Some(by) = self.told_by(a) else {
            let (to, much) = told()?;
            return Some((self.inward(to, t), much));
        };
        let k = key(by);
        let asked = ASKED.with_borrow_mut(|all| {
            let was = all.iter_mut().find(|x| x.0 == k && same(x.1, t));
            was.map(|x| x.2 = true).is_some()
        });
        if asked {
            return None;
        }
        ASKED.with_borrow_mut(|all| all.push((k, t, false)));
        let along = by.beside(t, || {
            // (What is known asks for nothing, and another thread may find it
            // out meanwhile: whether it would ask is found out afresh.)
            let (_, round) = computed::probe(|| computed::afresh(told));
            let own = ASKED.with_borrow(|all| all.last().is_some_and(|x| x.2));
            match (round, own) {
                (true, _) => None,
                (false, false) => Some(0.0),
                // (While something is tried, it doesn't lean at all.)
                (false, true) if ASIDE.get().is_some() => Some(1.0),
                (false, true) => Some(self.goes_along(a, t, place)),
            }
        });
        let (got, round) = computed::probe(told);
        ASKED.with_borrow_mut(|all| all.pop());
        let leans = 1.0 - along.filter(|_| !round)?;
        let (to, much) = got.filter(|_| leans > 0.0)?;
        Some((self.inward(to, t), much * leans))
    }

    /// Leans, and bends its knees, for what its hands reach and for what it
    /// does: how much. Its neck and arms give way.
    pub(super) fn lean(&self, t: f64, body: &mut Body, reach: bool) -> Bend {
        let much = self.num("lean", t, 1.0).clamp(0.0, 1.0);
        let mut bend = body.bends;
        if reach && much > 0.0 {
            for a in self.parts.arms.iter().flatten() {
                if let Some((to, w)) = self.reaches(*a, t) {
                    bend = bend.or(self.bend(*a, to, body, t, 0.97, false).times(w * much));
                }
            }
        }
        if bend == Bend::default() {
            return bend;
        }
        let (lean, by) = self.bent(bend, body);
        body.whole = add(body.whole, by);
        body.tipped += lean;
        for &(b, much) in &self.parts.spine {
            body.turn[b] += lean * much;
        }
        if let Some(h) = self.parts.head {
            body.turn[h] -= 0.5 * lean;
        }
        // Arms with nothing to do hang down.
        for &a in self.parts.arms.iter().flatten() {
            body.turn[a] -= 0.8 * lean;
        }
        bend
    }
}
