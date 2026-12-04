//! Which bones are arms, legs and spine, and how a body gives way so that a
//! hand gets where it reaches: it leans, and bends its knees when that isn't
//! enough.

use super::*;
use crate::computed;
use std::cell::RefCell;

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
}

/// How a body bends to get down or out to something.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Bend {
    /// 0..1, leaning forward; below 0, back.
    pub much: f64,
    /// 0..1, how much of it is its knees' too.
    pub knees: f64,
}

impl Bend {
    /// The one of two that is more, as far down as either.
    pub fn or(self, o: Bend) -> Bend {
        let much = if o.much.abs() > self.much.abs() { o.much } else { self.much };
        let down = |b: Bend| b.knees * b.much * b.much;
        let most = down(self).max(down(o));
        Bend {
            much,
            knees: if much == 0.0 { self.knees } else { (most / (much * much)).min(1.0) },
        }
    }

    pub fn times(self, k: f64) -> Bend {
        Bend {
            much: self.much * k,
            ..self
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
    static ASKED: RefCell<Vec<(usize, u64, bool)>> = const { RefCell::new(Vec::new()) };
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
                (add(at, turned(sub(bone.pivot, self.bones[p].pivot), t)), t)
            }
        };
        (add(at, body.shift[b]), base * (1.0 - bone.hang) + turn)
    }

    /// How far it leans (radians) and where its hips go when it is bent so.
    pub(super) fn bent(&self, bend: Bend, body: &Body) -> (f64, P) {
        let u = bend.much;
        if u < 0.0 {
            return (BACK * u, [0.0; 2]);
        }
        let legs = match self.parts.legs.len() {
            2 => self.parts.leg * (1.0 - body.held_up),
            _ => 0.0,
        };
        let back = BEHIND * (0.4 + 0.6 * bend.knees);
        (FORWARD * u, [-back * legs * u, DOWN * bend.knees * legs * u * u])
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
        let Some(&(torso, _)) = self.parts.spine.first() else {
            return none;
        };
        let elbow = self.bones[low].pivot;
        let long = length(sub(elbow, self.bones[a].pivot)) + length(sub(end, elbow));
        let hip = self.joint(torso, body, 0.0, [0.0; 2]).0;
        let d = sub(to, hip);
        // Its knees bend for what is below its hips.
        let knees = smooth(d[1] / (0.65 * self.parts.leg.max(1.0)));
        let of = |much: f64| Bend { much, knees };
        let off = |u: f64| {
            let (lean, by) = self.bent(of(u), body);
            length(sub(to, self.joint(a, body, lean, by).0)) / long.max(1e-9)
        };
        // As far as is easy for an arm at first, then only as far as it must.
        const EASY: f64 = 0.88;
        let forth = |dir: f64| {
            let need = |stretch: f64| enough(|x| off(dir * x) - stretch);
            match need(EASY.min(most)) {
                easy if easy > 0.0 => easy + (need(most) - easy) * smooth(easy / 0.4),
                _ => 0.0,
            }
        };
        // Toward it: ahead or below, unless it is well behind.
        let beyond = |x: f64| smooth(x / (0.2 * long.max(1e-9)) + 0.5);
        let back = beyond(-0.35 * long - d[0]) * beyond(0.5 * long - d[1]);
        let ahead = if back < 1.0 { forth(1.0) } else { 0.0 };
        let behind = if back > 0.0 { forth(-1.0) } else { 0.0 };
        of(ahead * (1.0 - back) - behind * back)
    }

    /// What arm `a` is told to reach (own px) and how much, when that doesn't
    /// itself depend on where this body is.
    fn reaches(&self, a: usize, t: f64) -> Option<(P, f64)> {
        let (p, mix) = self.bones[a].reach.as_ref()?;
        let of = |p: &Param| match p {
            Param::Computed(c) => Some(std::sync::Arc::as_ptr(&c.of) as usize),
            _ => None,
        };
        let key = of(p).or(mix.as_ref().and_then(of));
        if let Some(k) = key {
            let bits = t.to_bits();
            let asked = ASKED.with_borrow_mut(|all| {
                let was = all.iter_mut().find(|x| (x.0, x.1) == (k, bits));
                was.map(|x| x.2 = true).is_some()
            });
            if asked {
                return None;
            }
            ASKED.with_borrow_mut(|all| all.push((k, bits, false)));
        }
        let (got, round) = computed::probe(|| {
            let w = mix.as_ref().and_then(|m| m.eval(t)).map_or(1.0, |v| v[0]);
            let w = w.clamp(0.0, 1.0);
            if w <= 0.0 {
                return None;
            }
            let v = p.eval(t)?;
            Some((self.inward([*v.first()?, *v.get(1)?], t), w))
        });
        let own = key.is_some() && ASKED.with_borrow_mut(|all| all.pop().is_some_and(|x| x.2));
        got.filter(|_| !own && !round)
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
        if bend.much == 0.0 {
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
