//! Where a figure goes by itself: it walks or runs to a place, to a thing or
//! to somebody, by the moment it is to be there or as fast as it usually goes,
//! and faces the way it goes. How near it goes follows from what is there: onto
//! a doorstep, before a seat, beside a thing, to where a hand gets to a point.
//!
//! All of that is the same whatever moment is asked for: it is worked out once,
//! by itself.

use super::acts::{Act, Does};
use super::*;
use crate::computed;

/// How it goes to what it goes to.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) enum Stands {
    /// Right there.
    #[default]
    There,
    /// To where a hand gets to it.
    Near,
    /// Beside it: how wide that is is told.
    Beside,
    /// The same, as far as one stands from somebody.
    With,
    /// Before a seat, its back to it.
    Seat,
}

impl Stands {
    pub const NAMES: &'static [(&'static str, Stands)] = &[
        ("there", Stands::There),
        ("near", Stands::Near),
        ("beside", Stands::Beside),
        ("with", Stands::With),
        ("seat", Stands::Seat),
    ];
}

/// Which way it turns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Turns {
    Left,
    Right,
    Around,
}

impl Turns {
    pub const NAMES: &'static [(&'static str, Turns)] = &[
        ("left", Turns::Left),
        ("right", Turns::Right),
        ("around", Turns::Around),
    ];
}

/// What a line says of where it goes, and what is told of what is there.
#[derive(Debug, Clone, Default)]
pub(super) struct Going {
    /// When it sets off, when it is there, and how long it takes.
    pub from: Option<f64>,
    pub at: Option<f64>,
    pub long: Option<f64>,
    pub stands: Stands,
    /// The two sides of what it goes to, and the ground there.
    pub sides: [Option<Param>; 2],
    pub ground: Option<Param>,
    /// The back of a seat, and a place on it before that.
    pub back: Option<Param>,
    pub front: Option<Param>,
    /// Which way it turns, when that is all.
    pub turns: Option<Turns>,
    /// How big it is there, for one that comes nearer or goes away.
    pub scale: Option<Param>,
}

/// Of how high its hips are: how far from a point its hand gets to it stops,
/// how far from a thing it stands beside, and from somebody, the highest step
/// it goes up as it goes (from more than that it keeps away), over how much of
/// its way that is, and how much nearer or further ground may be for it to go
/// there.
const NEAR: f64 = 0.5;
const BESIDE: f64 = 0.35;
const WITH: f64 = 0.7;
const STEP: f64 = 0.5;
const RISES: f64 = 0.35;
/// Of the same: how high one step of a stair is, how far it is at least from
/// what is ahead of it to what it stands before, and how high a seat is that
/// says nothing of the ground under it.
const TREAD: f64 = 0.2;
const ROOM: f64 = 0.05;
const SEAT: f64 = 0.5;
const LEVEL: (f64, f64) = (0.12, 0.5);
/// Of a thigh: how far before a seat it stands to sit down on it, and before
/// one that is higher than that much of its legs.
const AHEAD: (f64, f64) = (0.9, 0.5);
const HIGH: f64 = 0.75;
/// Of how high its hips are: how far a seat's back is behind it at least, for
/// that to say which way who sits there faces.
const BACK: f64 = 0.08;

/// One way it goes.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Way {
    /// The place of the act among those of its figure.
    pub act: usize,
    pub gait: Gait,
    /// When it sets off, and is there.
    pub from: f64,
    pub at: f64,
    /// The ground it goes along, from and to.
    pub a: P,
    pub b: P,
    /// How high above that it is at both ends (on a step), and over how much of
    /// the way (0..1) it gets down from there and up.
    up: [f64; 2],
    rises: [f64; 2],
    /// How many steps of a stair that is, for its feet.
    treads: [f64; 2],
    /// Seconds it takes to get going, and to stop.
    eases: [f64; 2],
}

/// How many numbers of a [`Ways`] say a way.
const PER_WAY: usize = 16;

/// Seconds it takes to go `long` px at `pace` px a second, and those it takes
/// to get going and to stop.
pub(super) fn takes(long: f64, pace: f64, [a, b]: [f64; 2]) -> f64 {
    let least = 0.5 * pace * (a + b);
    match long >= least {
        true => long / pace.max(1e-6) + 0.5 * (a + b),
        // (It never gets going as fast.)
        false => (a + b) * (long / least.max(1e-9)).sqrt(),
    }
}

/// The seconds one who goes from `from` to `at` has for that, and those it gets
/// going and stops in, no more than it has time for.
fn eased([from, at]: [f64; 2], [a, b]: [f64; 2]) -> (f64, [f64; 2]) {
    let all = (at - from).max(1e-6);
    let less = (0.8 * all / (a + b).max(1e-9)).min(1.0);
    (all, [a * less, b * less])
}

/// How far along such a way one is at `t`, 0..1.
pub(super) fn part(when: [f64; 2], eases: [f64; 2], t: f64) -> f64 {
    let (all, [a, b]) = eased(when, eases);
    let t = (t - when[0]).clamp(0.0, all);
    let v = 1.0 / (all - 0.5 * (a + b));
    match t {
        t if t < a => 0.5 * v * t * t / a,
        t if t > all - b => 1.0 - 0.5 * v * (all - t).powi(2) / b,
        t => v * (t - 0.5 * a),
    }
}

impl Way {
    /// The seconds it gets going and stops in, no more than it has time for.
    fn eased(&self) -> (f64, [f64; 2]) {
        eased([self.from, self.at], self.eases)
    }

    /// How far along it is at `t`, 0..1.
    fn part(&self, t: f64) -> f64 {
        part([self.from, self.at], self.eases, t)
    }

    /// When it is that far along.
    fn when(&self, u: f64) -> f64 {
        let (all, [a, b]) = self.eased();
        let v = 1.0 / (all - 0.5 * (a + b));
        let t = match u {
            u if u < 0.5 * v * a => (2.0 * u.max(0.0) * a / v).sqrt(),
            u if u > 1.0 - 0.5 * v * b => all - (2.0 * (1.0 - u).max(0.0) * b / v).sqrt(),
            u => u / v + 0.5 * a,
        };
        self.from + t
    }

    /// Where that is. A foot of its comes down on a step or on the ground, not
    /// between them.
    fn place(&self, u: f64, foot: bool) -> P {
        let p = [
            self.a[0] + (self.b[0] - self.a[0]) * u,
            self.a[1] + (self.b[1] - self.a[1]) * u,
        ];
        let down = 1.0 - smooth(u / self.rises[0].max(1e-9));
        let up = smooth((u - 1.0 + self.rises[1]) / self.rises[1].max(1e-9));
        let high = |k: usize, much: f64| {
            let n = self.treads[k].max(1.0);
            self.up[k] * if foot { (much * n).round() / n } else { much }
        };
        [p[0], p[1] - high(0, down) - high(1, up)]
    }

    /// Px of the scene it goes.
    pub fn long(&self) -> f64 {
        length(sub(self.b, self.a)).max(self.up[0]).max(self.up[1])
    }

    fn write(&self, out: &mut Vec<f64>) {
        let gait = Gait::NAMES.iter().position(|g| g.1 == self.gait).unwrap_or(0);
        out.extend([self.act as f64, gait as f64, self.from, self.at]);
        out.extend([self.a, self.b, self.up, self.rises, self.treads, self.eases].concat());
    }

    fn read(v: &[f64]) -> Way {
        let two = |k: usize| [v[k], v[k + 1]];
        Way {
            act: v[0] as usize,
            gait: Gait::NAMES[v[1] as usize].1,
            from: v[2],
            at: v[3],
            a: two(4),
            b: two(6),
            up: two(8),
            rises: two(10),
            treads: two(12),
            eases: two(14),
        }
    }
}

/// A way it goes, for notes on that.
pub(super) struct Went {
    pub act: usize,
    pub gait: Gait,
    pub from: f64,
    pub at: f64,
    /// How far that is, own px, and px of the scene.
    pub long: f64,
    pub px: f64,
    pub eases: [f64; 2],
}

impl Went {
    /// Own px a second it goes at the most.
    fn pace(&self) -> f64 {
        let (all, [a, b]) = eased([self.from, self.at], self.eases);
        self.long / (all - 0.5 * (a + b))
    }
}

/// Where a figure goes by itself, from beginning to end, and which way it
/// faces.
#[derive(Default)]
pub(super) struct Trip {
    /// The numbers it was made from.
    of: Vec<f64>,
    pub ways: Vec<Way>,
    /// Of each way, the own px it had gone before, and those it had after equal
    /// parts of it (more than one, when its scale changes).
    gone: Vec<(f64, Vec<f64>)>,
    /// When it turns, and to which side it faces from then on (-1: left).
    turns: Vec<(f64, f64)>,
    /// When what has it low ends, as it sets off: by the place of the act.
    ends: Vec<(usize, f64)>,
    /// How far from what it is on it stands before it goes anywhere, when that
    /// is all that is known.
    start: Option<P>,
    /// Every step it takes.
    pub steps: Known<Arc<gait::Plan>>,
}

/// The piece of `px` (what comes up to each of equal parts of 1) that `x` is
/// in, and how far through it.
fn among(px: &[f64], x: f64) -> f64 {
    let k = px.partition_point(|p| *p < x).min(px.len() - 1);
    let (a, b) = (if k == 0 { 0.0 } else { px[k - 1] }, px[k]);
    let u = if b > a { (x - a) / (b - a) } else { 1.0 };
    (k as f64 + u.clamp(0.0, 1.0)) / px.len() as f64
}

impl Trip {
    /// What the numbers of [`Ways`] say, of a figure as large as `scale`.
    fn of(v: &[f64], scale: Option<&Param>) -> Trip {
        let count = |k: usize| v.get(k).map_or(0, |n| *n as usize);
        let (ways, turns, ends, starts) = (count(0), count(1), count(2), count(3));
        let mut at = 4;
        let mut next = |n: usize| {
            at += n;
            v.get(at - n..at).unwrap_or_default()
        };
        let ways: Vec<Way> = (0..ways).map(|_| Way::read(next(PER_WAY))).collect();
        let mut pairs = |n: usize| -> Vec<(f64, f64)> { (0..n).map(|_| next(2)).map(|p| (p[0], p[1])).collect() };
        let (turns, ends, start) = (pairs(turns), pairs(ends), pairs(starts));
        let mut all = 0.0;
        let gone = ways.iter().map(|w| {
            let pieces = if scale.is_some_and(Param::is_animated) { 240 } else { 1 };
            let before = all;
            let mut so_far = 0.0;
            let px = (0..pieces).map(|k| {
                let u = (k as f64 + 0.5) / pieces as f64;
                let s = gait::number(scale, w.when(u), 1.0).abs().max(1e-6);
                so_far += w.long() / pieces as f64 / s;
                so_far
            });
            let px: Vec<f64> = px.collect();
            all += so_far;
            (before, px)
        });
        Trip {
            of: v.to_vec(),
            gone: gone.collect(),
            ways,
            turns,
            ends: ends.into_iter().map(|e| (e.0 as usize, e.1)).collect(),
            start: start.first().map(|p| [p.0, p.1]),
            steps: Known::default(),
        }
    }

    /// The way it is on at `t`, or was on last.
    fn on(&self, t: f64) -> Option<usize> {
        self.ways.partition_point(|w| w.from <= t).checked_sub(1)
    }

    /// Where it is at `t`; none until it sets off.
    pub fn at(&self, t: f64) -> Option<P> {
        let w = &self.ways[self.on(t)?];
        Some(w.place(w.part(t), false))
    }

    /// Own px it has gone at `t`.
    pub fn gone(&self, t: f64) -> f64 {
        let Some(i) = self.on(t) else { return 0.0 };
        let (before, px) = &self.gone[i];
        let at = self.ways[i].part(t) * px.len() as f64;
        let k = (at.floor() as usize).min(px.len() - 1);
        let from = if k == 0 { 0.0 } else { px[k - 1] };
        before + from + (px[k] - from) * (at - k as f64)
    }

    /// Where a foot comes down when it has gone so far.
    pub fn foot(&self, gone: f64) -> P {
        let i = self.gone.partition_point(|g| g.0 <= gone).max(1) - 1;
        match (self.ways.get(i), self.gone.get(i)) {
            (Some(w), Some((before, px))) => w.place(among(px, gone - before), true),
            _ => [0.0; 2],
        }
    }

    /// The side it faces at `t`, once anything has turned it.
    pub fn side(&self, t: f64) -> Option<f64> {
        self.turns.iter().rev().find(|w| w.0 <= t).map(|w| w.1)
    }

    /// When the act at that place ends, for it to set off.
    pub fn ends(&self, act: usize) -> Option<f64> {
        self.ends.iter().find(|e| e.0 == act).map(|e| e.1)
    }

    /// When it first sets off and is there at last.
    pub fn span(&self) -> Option<(f64, f64)> {
        Some((self.ways.first()?.from, self.ways.last()?.at))
    }

    /// Its gait from each moment on.
    pub fn gaits(&self) -> Vec<(f64, Gait)> {
        let mut out: Vec<(f64, Gait)> = Vec::new();
        for w in &self.ways {
            if out.last().is_none_or(|g| g.1 != w.gait) {
                out.push((if out.is_empty() { f64::NEG_INFINITY } else { w.from }, w.gait));
            }
        }
        out
    }
}

/// What the ways a figure goes are worked out from.
pub(super) struct Ways {
    /// All it does, by when.
    acts: Vec<Act>,
    /// What it is at to begin with: a doorstep, or what it sits or lies on.
    begins: Option<Act>,
    position: Option<Param>,
    travel: Option<Param>,
    scale: Option<Param>,
    flip: Option<Param>,
    /// How high its hips are, and how far ahead of where it stands; how long
    /// its thighs are: own px.
    tall: f64,
    hip: f64,
    thigh: f64,
    /// Its legs' length, metres, and whether it has two.
    metres: f64,
    two: bool,
    /// How far what is ahead of it goes, own px.
    ahead: f64,
    /// Seconds a frame takes, on its clock (0: it isn't known).
    frame: f64,
}

/// What it goes to: the ground there, how high above that it ends up, and
/// which way it faces if it is there already.
struct Goal {
    at: P,
    up: f64,
    side: Option<f64>,
}

/// How long it takes to get going at its usual pace, and to stop.
pub(super) fn eases(gait: Gait) -> [f64; 2] {
    match gait {
        Gait::Run => [0.5, 0.6],
        Gait::Trot | Gait::Gallop => [0.6, 0.8],
        _ => [0.35, 0.45],
    }
}

fn place(p: Option<&Param>, t: f64) -> Option<P> {
    let v = p?.eval(t)?;
    let p = [*v.first()?, *v.get(1)?];
    p.iter().all(|x| x.is_finite()).then_some(p)
}

fn sign(x: f64) -> f64 {
    if x < 0.0 { -1.0 } else { 1.0 }
}

impl Ways {
    /// The ways of `rig`; none when it goes nowhere by itself and nothing
    /// turns it.
    pub fn of(rig: &Rig) -> Option<Arc<computed::Shared>> {
        let free = !rig.params.contains_key("flip");
        let turns = |a: &Act| a.does == Does::Turn || (free && a.going.back.is_some());
        if !rig.goes() && !rig.acts.iter().any(turns) {
            return None;
        }
        let param = |k: &str| rig.params.get(k).cloned();
        let position = super::things::POSITION;
        let begins = match param(position) {
            // (With no place of its own it gets up from where it sits.)
            None => rig.acts.first().filter(|a| a.way.is_some() && a.at <= 0.0).cloned(),
            Some(at) => {
                let told = rig.params.contains_key(&format!("{}{position}", super::things::STANDS));
                let there = BTreeMap::from([("do".into(), Param::Text("walk".into())), ("to".into(), at)]);
                told.then(|| Act::of(position, &there, &rig.params).ok()).flatten()
            }
        };
        let ways = Ways {
            begins: begins.filter(|a| a.to.is_some()),
            acts: rig.acts.clone(),
            position: param("position"),
            travel: param("travel"),
            scale: param("scale"),
            flip: param("flip"),
            tall: rig.tall(),
            hip: rig.parts.hip[0],
            thigh: rig.thigh(),
            metres: rig.metres().1,
            two: rig.legs <= 2,
            ahead: number(&rig.params, super::things::AHEAD).unwrap_or(0.0).max(0.0),
            frame: number(&rig.params, super::things::BEFORE).unwrap_or(0.0) / super::things::HALF,
        };
        Some(computed::Shared::new(ways))
    }

    /// Px of the scene to one of its own.
    fn size(&self, t: f64) -> f64 {
        gait::number(self.scale.as_ref(), t, 1.0).abs().max(1e-6)
    }

    fn faces(&self, t: f64) -> f64 {
        flipped(self.flip.as_ref(), t)
    }

    /// What it is on at `t` until it goes anywhere (a seat, a bed, the ground),
    /// and where it stands once it is up from there.
    fn gets_up(&self, t: f64) -> Option<(P, P)> {
        let a = self.begins.as_ref()?;
        let seat = a.going.stands == Stands::Seat || a.way == Some(super::low::Way::Seat);
        if a.way.is_none() && !seat {
            return None;
        }
        let on = place(a.to.as_ref(), t)?;
        let ground = place(a.going.ground.as_ref(), t).map(|p| p[1]);
        if !seat {
            return Some((on, [on[0], ground.unwrap_or(on[1])]));
        }
        let level = ground.unwrap_or(on[1] + SEAT * self.tall * self.size(t));
        let back = self.seated(a, t).filter(|_| self.flip.is_none());
        let faces = back.unwrap_or(self.faces(t));
        Some((on, [on[0] + faces * self.before(a, on[1], level, t), level]))
    }

    /// How far before a seat it stands, px of the scene.
    fn before(&self, a: &Act, seat: f64, level: f64, t: f64) -> f64 {
        let size = self.size(t);
        let high = (level - seat) / (self.tall * size);
        let ahead = if high > HIGH { AHEAD.1 } else { AHEAD.0 } * self.thigh - self.hip;
        a.apart.unwrap_or(ahead) * size
    }

    /// Where it stands at `t` before it goes anywhere: the ground, and how high
    /// above that it is.
    fn starts(&self, t: f64) -> (P, f64) {
        if let Some((_, at)) = self.gets_up(t) {
            return (at, 0.0);
        }
        let at = place(self.position.as_ref(), t).unwrap_or([0.0; 2]);
        let gone = gait::number(self.travel.as_ref(), t, 0.0);
        // (On a step.)
        let ground = self.begins.as_ref().and_then(|a| place(a.going.ground.as_ref(), t));
        let up = ground.map_or(0.0, |p| p[1] - at[1]);
        let up = if up > STEP * self.tall * self.size(t) {
            0.0
        } else {
            up.max(0.0)
        };
        ([at[0] + self.faces(t) * gone, at[1] + up], up)
    }

    /// Px of the scene it goes in a second when nothing hurries it.
    fn pace(&self, gait: Gait, t: f64) -> f64 {
        gait.usual(self.two) * self.tall / (self.metres / gait::G).sqrt() * self.size(t)
    }

    /// A frame's own time: it turns between two of them.
    fn framed(&self, t: f64) -> f64 {
        match self.frame > 0.0 && t.is_finite() {
            true => (t / self.frame + 1e-3).floor() * self.frame,
            false => t,
        }
    }

    /// The side who sits on that seat faces, when it has a back.
    fn seated(&self, a: &Act, t: f64) -> Option<f64> {
        let back = place(a.going.back.as_ref(), t)?;
        let seat = place(a.going.front.as_ref().or(a.to.as_ref()), t)?;
        let off = seat[0] - back[0];
        (off.abs() > BACK * self.tall * self.size(t)).then(|| sign(off))
    }

    /// Where it goes to, from `from`, where that is at `t`.
    fn goal(&self, a: &Act, from: P, t: f64) -> Option<Goal> {
        let told = a.to.as_ref()?.eval(t)?;
        let to = [*told.first()?, told.get(1).copied().unwrap_or(from[1])];
        let own = self.tall * self.size(t);
        let g = &a.going;
        let apart = a.apart.map(|p| p * self.size(t));
        let ground = place(g.ground.as_ref(), t).map(|p| p[1]);
        // (Its own ground, unless that there is a little nearer or further.)
        let level = ground.filter(|y| (LEVEL.0..LEVEL.1).contains(&((y - from[1]).abs() / own)));
        let level = level.unwrap_or(from[1]);
        // (What is ahead of it, a nose, a skirt, doesn't go into what is there.)
        let clear = |much: f64| (much * own).max((self.ahead + ROOM * self.tall) * self.size(t));
        let near = |to: f64, gap: f64, y: f64| {
            let off = to - from[0];
            let way = sign(off);
            let x = if off.abs() > gap { to - way * gap } else { from[0] };
            Goal {
                at: [x, y],
                up: 0.0,
                side: Some(way),
            }
        };
        Some(match g.stands {
            Stands::There => {
                let up = ground.map_or(0.0, |y| y - to[1]);
                if up > STEP * own {
                    // (No step, that: it is somewhere on a wall.)
                    return Some(near(to[0], apart.unwrap_or(clear(NEAR)), ground.unwrap_or(from[1])));
                }
                match apart {
                    Some(gap) => near(to[0], gap, ground.unwrap_or(to[1])),
                    None => Goal {
                        at: [to[0], to[1] + up.max(0.0)],
                        up: up.max(0.0),
                        side: None,
                    },
                }
            }
            Stands::Near => near(to[0], apart.unwrap_or(clear(NEAR)), level),
            Stands::Beside | Stands::With => {
                let side = |k: usize| place(g.sides[k].as_ref(), t).map_or(to[0], |p| p[0]);
                let (l, r) = (side(0).min(side(1)), side(0).max(side(1)));
                let edge = if from[0] < 0.5 * (l + r) { l } else { r };
                let within = from[0] > l && from[0] < r;
                let gap = if g.stands == Stands::With { WITH } else { BESIDE };
                let gap = apart.unwrap_or(clear(gap));
                Goal {
                    at: [if within { from[0] } else { near(edge, gap, level).at[0] }, level],
                    up: 0.0,
                    side: (!within).then(|| sign(edge - from[0])),
                }
            }
            Stands::Seat => {
                let faces = self.seated(a, t).unwrap_or(sign(to[0] - from[0]));
                Goal {
                    at: [to[0] + faces * self.before(a, to[1], level, t), level],
                    up: 0.0,
                    side: Some(faces),
                }
            }
        })
    }

    fn work(&self) -> Vec<f64> {
        let mut ways: Vec<Way> = Vec::new();
        let mut turns: Vec<(f64, f64)> = Vec::new();
        let mut ends: Vec<(f64, f64)> = Vec::new();
        // When it is done with what comes before, and what has it low then.
        let mut free = f64::NEG_INFINITY;
        let mut low: Option<(usize, &Act)> = None;
        for (k, a) in self.acts.iter().enumerate() {
            // Where it stands: the ground, and how high above that.
            let stands = |t: f64| match ways.last() {
                Some(w) => (w.b, w.up[1]),
                None => self.starts(t),
            };
            let faces = |turns: &[(f64, f64)], t: f64| turns.last().map_or_else(|| self.faces(t), |w| w.1);
            if a.way.is_some() {
                let begins = a.at - a.before;
                // (A `flip` it is told counts until something turns it.)
                let told = self.flip.is_some() && turns.is_empty();
                if let Some(side) = self.seated(a, a.at.max(0.0)).filter(|_| !told) {
                    turns.push((self.framed(begins), side));
                }
                low = Some((k, a));
                continue;
            }
            let g = &a.going;
            let gait = match a.does {
                Does::Go(gait) => gait,
                Does::Turn => {
                    let at = g.at.unwrap_or(free);
                    let when = at.max(0.0);
                    let side = match g.turns {
                        Some(Turns::Left) => Some(-1.0),
                        Some(Turns::Right) => Some(1.0),
                        Some(Turns::Around) => Some(-faces(&turns, when)),
                        None => {
                            let to = a.to.as_ref().and_then(|p| p.eval(when));
                            to.and_then(|v| Some(sign(v.first()? - stands(when).0[0])))
                        }
                    };
                    turns.extend(side.map(|s| (self.framed(at), s)));
                    continue;
                }
                _ => continue,
            };
            // It gets up first.
            let mut gets_up = None;
            if let Some((k, a)) = low.take() {
                free = free.max(match a.until.is_finite() {
                    true => a.until + a.after,
                    false => {
                        gets_up = Some((k, a.after));
                        a.at.max(0.0) + a.after
                    }
                });
            }
            let first = eases(gait);
            let far = |from: f64, at: f64| {
                let (here, up) = stands(from);
                let to = self.goal(a, here, at);
                to.map_or(0.0, |g| length(sub(g.at, here)).max(up).max(g.up))
            };
            let takes = |from: f64, at: f64| takes(far(from, at), self.pace(gait, from), first);
            // As long as it takes from there: where what it goes to is then may
            // be another place.
            let natural = |from: f64| {
                let there = (0..4).fold(from, |at, _| from + takes(from, at));
                (from, there)
            };
            // (Nobody says that it is under way as it is first seen.)
            let soon = free.max(0.0);
            let (from, at) = match (g.from, g.at, g.long) {
                (Some(from), Some(at), _) => (from, at),
                (None, Some(at), Some(long)) => (at - long, at),
                (Some(from), None, Some(long)) => (from.max(free), from.max(free) + long),
                (None, None, Some(long)) => (soon, soon + long),
                (None, Some(at), None) => {
                    let from = (0..4).fold(at, |from, _| (at - takes(from, at)).max(soon));
                    (from, at)
                }
                (Some(from), None, None) => natural(from.max(free)),
                (None, None, None) => natural(soon),
            };
            let from = from.max(free);
            let (from, at) = if at > from + 0.02 { (from, at) } else { natural(from) };
            if let Some((k, after)) = gets_up {
                ends.push((k as f64, from - after));
            }
            let (here, up) = stands(from);
            let Some(to) = self.goal(a, here, at) else { continue };
            let size = self.tall * self.size(from);
            let long = length(sub(to.at, here)).max(up).max(to.up);
            free = at.max(from);
            let off = to.at[0] - here[0];
            if long < 0.02 * size {
                // (It is there already.)
                free = from;
                turns.extend(to.side.map(|s| (self.framed(from), s)));
                continue;
            }
            if off.abs() > 0.05 * long {
                turns.push((self.framed(from), sign(off)));
            }
            let rises = |up: f64| ((RISES * size).max(1.5 * up) / long).min(0.5);
            ways.push(Way {
                act: k,
                gait,
                from,
                at,
                a: here,
                b: to.at,
                up: [up, to.up],
                rises: [rises(up), rises(to.up)],
                treads: [up, to.up].map(|up| (up / (TREAD * size)).round()),
                eases: first,
            });
        }
        // Where one way goes straight on from another it doesn't stop.
        for k in 1..ways.len() {
            let (a, b) = (&ways[k - 1], &ways[k]);
            let (u, v) = (sub(a.b, a.a), sub(b.b, b.a));
            let straight = u[0] * v[0] + u[1] * v[1] > 0.7 * length(u) * length(v);
            if straight && b.from - a.at < 1e-6 {
                (ways[k - 1].eases[1], ways[k].eases[0]) = (0.0, 0.0);
            }
        }
        // (A `flip` that changes later turns it again.)
        if let (Some(first), Some(Param::Animated { keys, repeat: None, .. })) = (turns.first().copied(), &self.flip) {
            let mut was = self.faces(first.0.max(keys.first().map_or(0.0, |k| k.t)));
            for k in keys.iter().filter(|k| k.t > first.0) {
                let now = if k.v.first().is_some_and(|v| *v > 0.5) {
                    -1.0
                } else {
                    1.0
                };
                if now != was {
                    turns.push((k.t, now));
                }
                was = now;
            }
        }
        turns.sort_by(|a, b| a.0.total_cmp(&b.0));
        let start = self.gets_up(ways.first().map_or(0.0, |w| w.from));
        let start = start.map(|(on, at)| (at[0] - on[0], at[1] - on[1]));
        let start: Vec<(f64, f64)> = start.into_iter().collect();
        let mut out = [ways.len(), turns.len(), ends.len(), start.len()]
            .map(|n| n as f64)
            .to_vec();
        ways.iter().for_each(|w| w.write(&mut out));
        out.extend(turns.iter().chain(&ends).chain(&start).flat_map(|p| [p.0, p.1]));
        out
    }
}

impl Motion for Ways {
    fn at(&self, _: f64) -> Vec<f64> {
        crate::computed::alone(|| self.work())
    }

    /// (Asked for on the way to its own numbers: somebody goes to somebody who
    /// comes to them. As far as they know, those stay where they are.)
    fn rest(&self, _: f64) -> Vec<f64> {
        Vec::new()
    }

    /// Whoever asks, it is worked out by itself.
    fn gives_way(&self) -> bool {
        true
    }
}

impl Rig {
    /// Whether it goes anywhere by itself.
    pub fn goes(&self) -> bool {
        self.acts.iter().any(|a| matches!(a.does, Does::Go(_)))
    }

    /// From when to when it goes somewhere by itself.
    pub fn under_way(&self) -> Vec<(f64, f64)> {
        self.its_ways().iter().map(|w| (w.from, w.at)).collect()
    }

    /// The ways it goes by itself.
    fn its_ways(&self) -> Vec<Went> {
        if self.deep.is_some() {
            return self.near_ways();
        }
        let of = |w: &Way| Went {
            act: w.act,
            gait: w.gait,
            from: w.from,
            at: w.at,
            // (Speeds are those of its size as it sets off.)
            long: w.long() / self.num("scale", w.from, 1.0).abs().max(1e-6),
            px: w.long(),
            eases: w.eases,
        };
        let trip = self.trip().filter(|_| self.goes());
        trip.map_or_else(Vec::new, |trip| trip.ways.iter().map(of).collect())
    }

    /// Where it goes by itself, and which way it faces for that; none when
    /// nothing it does says so.
    pub(super) fn trip(&self) -> Option<Arc<Trip>> {
        let ways = self.ways.as_ref().filter(|_| self.deep.is_none())?;
        if let Some(known) = self.trip.get() {
            return Some(known);
        }
        let ((v, round), known) = computed::settled(|| computed::probe(|| ways.at(0.0)));
        let scale = self.params.get("scale");
        // (Until all is known it changes; then it is that for good.)
        let last = self.guess.read().ok().and_then(|g| g.clone()).filter(|g| g.of == *v);
        let trip = last.unwrap_or_else(|| {
            let trip = Arc::new(Trip::of(&v, scale));
            if let Some(mut g) = self.guess.write().ok().filter(|_| !computed::is_void()) {
                *g = Some(trip.clone());
                computed::learnt();
            }
            trip
        });
        if known && !round && !v.is_empty() {
            return Some(self.trip.set(trip));
        }
        Some(trip)
    }

    /// Where it stands at `t`, before it goes anywhere, by what it sits or lies
    /// on then: when no other place is told.
    pub(super) fn starts(&self, trip: &Trip, t: f64) -> Option<P> {
        let off = trip.start?;
        let first = || self.acts.first()?.to.as_ref();
        let on = self.params.get(super::things::POSITION).or_else(first);
        Some(add(place(on, t)?, off))
    }

    /// When something it does ends: when that says, or when it goes somewhere.
    pub(super) fn ends(&self, a: &Act) -> f64 {
        if let Some(end) = self.leaves(a) {
            return end;
        }
        if a.until.is_finite() || a.way.is_none() || !self.goes() {
            return a.until;
        }
        let act = self.acts.iter().position(|o| o.name == a.name);
        let trip = self.trip();
        act.and_then(|k| trip?.ends(k)).unwrap_or(a.until)
    }

    /// What looks wrong with the ways it goes, at moments it is seen.
    pub(super) fn way_notes(&self, seen: &[f64]) -> Vec<String> {
        let mut out = if self.deep.is_some() {
            self.near_notes(seen)
        } else {
            Vec::new()
        };
        let (two, tall) = (self.legs <= 2, self.metres());
        let shown = |from: f64, until: f64| seen.iter().any(|t| (from..=until).contains(t));
        for w in self.its_ways().iter().filter(|w| shown(w.from, w.at)) {
            let a = &self.acts[w.act];
            let (to, what) = (a.toward(), w.gait.goes());
            // (Speeds over √(g × leg), as `Gait` has them.)
            let unit = self.tall() / (tall.1 / gait::G).sqrt();
            let v = w.pace() / unit;
            let mps = v * (gait::G * tall.1).sqrt();
            let needs = takes(w.long, w.gait.usual(two) * unit, eases(w.gait));
            let (least, most) = w.gait.range(two);
            let (from, at, long) = (w.from, w.at, w.px);
            if v > most {
                let runs = match (w.gait, two) {
                    (Gait::Walk, true) => ", or let it run (`do: run`)",
                    (Gait::Walk, false) => ", or let it trot (`do: trot`)",
                    (Gait::Trot, _) => ", or let it gallop (`do: gallop`)",
                    _ => "",
                };
                out.push(format!(
                    "it {what} {to} from {from:.1} to {at:.1} s, {mps:.1} m/s (taken as {} m tall), faster than anything {what}: {long:.0} px takes it about {needs:.1} s. Let it be there later (`at`) or set off sooner{runs}",
                    tall.0
                ));
            } else if v < least {
                out.push(format!(
                    "it {what} {to} from {from:.1} to {at:.1} s, only {mps:.2} m/s (taken as {} m tall), too slowly to look like it: {long:.0} px takes it about {needs:.1} s. Say only when it is to be there (`at`), and it sets off in time for that",
                    tall.0
                ));
            }
            let g = &a.going;
            if let Some(told) = g.at.filter(|t| w.at > t + 0.05) {
                out.push(format!(
                    "it is to be {to} at {told:.1} s, but is there only at {at:.1} s: it sets off at {from:.1} s, once it is done with what it does before"
                ));
            } else if let Some(told) = g.from.filter(|t| from > t + 0.05) {
                out.push(format!(
                    "it is to set off {to} at {told:.1} s, but does so only at {from:.1} s, once it is done with what it does before"
                ));
            }
            // What has it low while it still goes.
            let next = self.acts[w.act + 1..].iter().find(|o| o.way.is_some());
            if let Some(o) = next.filter(|o| o.at - o.before < at - 0.1 && o.at > from) {
                out.push(format!(
                    "`{}` begins at {:.1} s, while it still {what} {to} (until {at:.1} s): let it be there first, {:.1} s before that `at` or sooner",
                    o.label(),
                    o.at - o.before,
                    o.before
                ));
            }
        }
        out
    }

    /// Of one that goes somewhere by itself: where a foot is, from where it is
    /// drawn (own px). It is where it came down in the scene, however the
    /// figure turns and whatever it climbs.
    pub(super) fn treads(&self, trip: &Trip, f: &gait::Foot, t: f64) -> P {
        let (from, to, on) = f.steps;
        let foot = super::body::mid(trip.foot(from), trip.foot(to), on);
        let at = trip.at(t).unwrap_or_else(|| trip.foot(0.0));
        let (d, (_, s)) = (sub(foot, at), self.root(t));
        let of = |d: f64, s: f64| if s == 0.0 { 0.0 } else { d / s };
        // (Its legs only bend and stretch so far.)
        let tall = self.tall();
        [of(d[0], s[0]), of(d[1], s[1]).clamp(-0.5 * tall, 0.35 * tall)]
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{close, person, spot};
    use super::super::*;

    /// A figure at (100, 400) that does `acts`.
    fn does(params: &str, acts: &str) -> Rig {
        let mut n = person(&format!(r#""position":[100,400]{params}"#));
        let items: Vec<Item> = serde_json::from_str(&format!("[{acts}]")).unwrap();
        n.items.extend(items);
        let (r, bad) = Rig::of(&n);
        assert!(bad.is_empty(), "{bad:?}");
        r.unwrap()
    }

    fn at(r: &Rig, t: f64) -> P {
        r.root(t).0
    }

    /// Which way it faces.
    fn faces(r: &Rig, t: f64) -> f64 {
        r.root(t).1[0].signum()
    }

    #[test]
    fn it_is_there_when_it_says_or_as_soon_as_it_walks_there() {
        // By a moment: it sets off in time for that.
        let r = does("", r#"{"do":"walk","to":[500,400],"at":6}"#);
        let w = &r.trip().unwrap().ways[0];
        assert!((2.7..3.3).contains(&w.from) && w.at == 6.0, "{w:?}");
        close(at(&r, w.from), [100.0, 400.0], 1e-9);
        close(at(&r, 6.0), [500.0, 400.0], 1e-9);
        // From one: it takes as long, and one after the other needs neither.
        let r = does("", r#"{"do":"walk","to":[500,400],"from":1},{"do":"walk","to":200}"#);
        let trip = r.trip().unwrap();
        let (a, b) = (&trip.ways[0], &trip.ways[1]);
        assert!(
            (a.at - 1.0 - (6.0 - w.from)).abs() < 1e-9 && b.from == a.at,
            "{a:?} {b:?}"
        );
        close(at(&r, b.at), [200.0, 400.0], 1e-9);
        // It faces the way it goes, and stands so.
        assert_eq!(
            [0.0, 2.0, b.from + 0.1, 20.0].map(|t| faces(&r, t)),
            [1.0, 1.0, -1.0, -1.0]
        );
        // From when to when, or how long: that counts.
        for told in [r#""from":1,"at":3"#, r#""before":2,"at":3"#, r#""from":1,"before":2"#] {
            let r = does("", &format!(r#"{{"do":"walk","to":[500,400],{told}}}"#));
            let w = &r.trip().unwrap().ways[0];
            assert_eq!((w.from, w.at), (1.0, 3.0), "{told}");
            close(at(&r, 1.0), [100.0, 400.0], 1e-9);
            close(at(&r, 3.0), [500.0, 400.0], 1e-9);
        }
        // With no time for it, it hurries, and says so.
        let r = does("", r#"{"do":"walk","to":[500,400],"at":1}"#);
        close(at(&r, 0.0), [100.0, 400.0], 1e-9);
        let notes = r.way_notes(&[0.0, 0.5, 1.0]);
        assert!(
            notes.len() == 1 && notes[0].contains("faster than anything walks"),
            "{notes:?}"
        );
        // Before anything is shown it may be under way.
        let r = does("", r#"{"do":"walk","to":[500,400],"at":1,"before":3}"#);
        assert!((200.0..400.0).contains(&at(&r, 0.0)[0]), "{:?}", at(&r, 0.0));
    }

    #[test]
    fn its_feet_stay_where_they_come_down_wherever_it_goes() {
        for acts in [
            r#"{"do":"walk","to":[700,400],"at":4}"#,
            // Up a little, down again, and back.
            r#"{"do":"walk","to":[500,340]},{"do":"walk","to":[800,430]},{"do":"walk","to":[300,400]}"#,
            // From a walk to a run, and on without a stop.
            r#"{"do":"walk","to":[500,400]},{"do":"run","to":[1700,400]},{"do":"walk","to":[2100,400]}"#,
        ] {
            for params in [
                "",
                r#","scale":1.3"#,
                r#","flip":true,"scale":{"keys":[[0,1],[6,0.7]]}"#,
            ] {
                let r = does(params, acts);
                let b = r.bone("thigh_f").unwrap();
                let mut held: Option<P> = None;
                let (mut most, mut down) = (0.0f64, 0);
                for k in 0..(9.0 * 240.0) as usize {
                    let t = k as f64 / 240.0;
                    let p = spot(&r, "shin_f", [0.0, 0.0], t);
                    match (r.foot(b, t).1, held) {
                        (true, Some(h)) => {
                            most = most.max(length(sub(p, h)));
                            down += 1;
                        }
                        (true, None) => held = Some(p),
                        (false, _) => held = None,
                    }
                }
                assert!(most < 0.6 && down > 240, "{acts} {params}: slid {most} px");
            }
        }
    }

    #[test]
    fn it_stands_where_it_got_to_however_fast_it_came() {
        for by in [0.05, 0.2, 0.5, 1.5] {
            let r = does("", &format!(r#"{{"do":"walk","to":[700,400],"at":{by}}}"#));
            for t in [by + 1.5, by + 4.0] {
                close(spot(&r, "torso", [0.0, -100.0], t), [700.0, 300.0], 1.0);
                close(spot(&r, "foot_n", [0.0, 0.0], t), [700.0, 400.0], 1.0);
                close(spot(&r, "shin_f", [0.0, 0.0], t), [700.0, 400.0], 1.0);
            }
        }
    }

    #[test]
    fn it_goes_straight_on_without_a_stop_and_nothing_jumps() {
        let r = does("", r#"{"do":"walk","to":[500,400]},{"do":"run","to":[1700,400]}"#);
        let trip = r.trip().unwrap();
        let on = trip.ways[1].from;
        let v = |t: f64| (at(&r, t + 0.01)[0] - at(&r, t - 0.01)[0]) / 0.02;
        assert!(
            v(on - 0.05) > 120.0 && v(on + 0.05) > 250.0,
            "{} {}",
            v(on - 0.05),
            v(on + 0.05)
        );
        // Every point of it goes on smoothly from frame to frame.
        let of = |t: f64| ["head", "fore", "foot_n", "shin_f"].map(|b| spot(&r, b, [0.0, 0.0], t));
        let mut was = of(on - 0.6);
        for k in 1..=(1.2 * 60.0) as usize {
            let now = of(on - 0.6 + k as f64 / 60.0);
            for (a, b) in was.iter().zip(&now) {
                assert!(length(sub(*a, *b)) < 24.0, "{k}: {a:?} {b:?}");
            }
            was = now;
        }
    }

    #[test]
    fn it_turns_when_it_is_told_and_stays_turned() {
        let r = does(
            "",
            r#"{"do":"turn","to":"left","at":1},{"do":"turn","to":"around","at":2},{"do":"turn","to":[0,0],"at":3}"#,
        );
        assert_eq!(
            [0.5, 1.0, 1.5, 2.5, 3.5].map(|t| faces(&r, t)),
            [1.0, -1.0, -1.0, 1.0, -1.0]
        );
        // From the start, whatever it is drawn as.
        let r = does(r#","flip":true"#, r#"{"do":"turn","to":"right"}"#);
        assert_eq!(faces(&r, 0.0), 1.0);
        // A later `flip` turns it back.
        let flip = r#","flip":{"keys":[[0,0,"hold"],[4,1]]}"#;
        let r = does(flip, r#"{"do":"walk","to":[300,400],"from":1,"at":3}"#);
        assert_eq!([0.0, 2.0, 3.5, 4.5].map(|t| faces(&r, t)), [1.0, 1.0, 1.0, -1.0]);
    }

    #[test]
    fn it_gets_up_before_it_goes() {
        let sits = r#"{"do":"sit","to":[80,350]}"#;
        let r = does("", &format!(r#"{sits},{{"do":"walk","to":[600,400],"at":6}}"#));
        let (trip, hip) = (r.trip().unwrap(), |t: f64| spot(&r, "hips", [0.0, -100.0], t)[1]);
        let from = trip.ways[0].from;
        assert!(hip(from - 1.0) > 330.0, "it sits: {}", hip(from - 1.0));
        assert!((hip(from) - 300.0).abs() < 1.0, "it stands: {}", hip(from));
        // As soon as it can, when there is no time for it.
        let r = does("", &format!(r#"{sits},{{"do":"walk","to":[600,400],"at":2}}"#));
        assert!((r.trip().unwrap().ways[0].from - 0.9).abs() < 1e-9);
        // Told when it gets up, it waits for that.
        let sits = r#"{"do":"sit","to":[80,350],"until":3}"#;
        let r = does("", &format!(r#"{sits},{{"do":"walk","to":[600,400],"from":1}}"#));
        assert!((r.trip().unwrap().ways[0].from - 3.9).abs() < 1e-9);
        assert!(r.way_notes(&[4.0])[0].contains("only at 3.9 s"));
    }

    #[test]
    fn two_ways_to_say_where_it_is_are_one_too_many() {
        let mut n = person(r#""gait":"walk","travel":{"keys":[[0,0],[2,300]]}"#);
        n.items
            .push(serde_json::from_str(r#"{"do":"walk","to":[500,0],"at":2}"#).unwrap());
        assert!(Rig::of(&n).1.iter().any(|w| w.error && w.why.contains("`travel`")));
        let mut n = person("");
        n.items.push(serde_json::from_str(r#"{"do":"walk","at":2}"#).unwrap());
        assert!(Rig::of(&n).1.iter().any(|w| w.error && w.why.contains("say where")));
    }
}
