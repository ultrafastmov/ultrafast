//! How a figure steps as it travels. It goes as fast as its `travel` says, or
//! as it needs to get where it goes by itself (see `trip`); how quickly it steps, how long its steps are, how long each foot stays
//! down and how high it lifts follow from that speed and the length of its
//! legs, as they do for people and animals. (Legs swing alike when speeds are
//! taken over √(g × leg): a child's quicker steps and a horse's slower ones
//! come from the same rule.) Each foot is put down where the body will be over
//! it and stays there until it lifts; a figure that stops brings its feet in
//! under it, and one that is under way before anything is shown is shown
//! walking.
//!
//! All of that is worked out once, from how far it has gone at each moment of
//! a grid, into when and where each foot comes down; any moment is read from that.
//! Nothing is kept from one frame to the next, so frames can be drawn in any
//! order.

use super::{Gait, Leg, smooth};
use crate::Param;

/// Seconds between the moments how far it has gone is read at.
const DT: f64 = 1.0 / 240.0;
pub(super) const G: f64 = 9.81;
/// Seconds before and after it goes anywhere that are worked out too: to walk
/// in from before, and to stop.
const BEFORE: f64 = 3.0;
const AFTER: f64 = 3.0;
/// Of a `travel` that never ends (an expression), the seconds worked out at
/// first.
const FIRST: f64 = 60.0;
/// Speed (over √(g × leg)) below which it stands.
const STILL: f64 = 0.012;
/// The stride it is in where it starts, and how much of a stride its first
/// steps take.
const START: f64 = 0.1;
const FIRST_SWING: f64 = 0.35;
/// Px a sample may jump (over its leg) before that is a jump, not a step: a
/// `travel` that starts over.
const JUMP: f64 = 0.12;
/// How long a foot is down as it stops: both feet are, between its steps.
const SETTLED: f64 = 0.75;
/// The most strides it takes to get its feet under it once it stops.
const SETTLING: f64 = 3.0;
/// How far into its time down a foot the body is over it: a little before
/// the middle, so that the foot it comes down on isn't too far ahead.
const OVER: f64 = 0.38;
/// Seconds either side of where it goes from one gait to another as it goes on
/// that it has some of both.
const BETWEEN: f64 = 0.16;

/// How far it has gone, by time.
pub(super) struct Gone<'a> {
    /// Own px the way it goes.
    pub at: &'a dyn Fn(f64) -> f64,
    /// When it first and last goes anywhere, when that is known.
    pub span: Option<(f64, f64)>,
    /// Whether a `travel` says it: that may be under way where it begins,
    /// before anything is shown, and may start over.
    pub by_travel: bool,
}

/// What the plan is worked out from.
pub(super) struct Told<'a> {
    /// Its gait from each moment on; the first from the start.
    pub gaits: Vec<(f64, Gait)>,
    /// Whether it has two legs, or four.
    pub two: bool,
    /// Its legs.
    pub legs: Vec<Option<Leg>>,
    /// Own px each foot is drawn ahead of where it steps from as it walks:
    /// two feet drawn apart step in one line, and stand as drawn again.
    pub ahead: Vec<f64>,
    /// Its legs' length: own px, and metres.
    pub leg: f64,
    pub metres: f64,
    pub gone: Gone<'a>,
    /// Own px a stride takes, when it is told.
    pub stride: Option<&'a Param>,
}

/// One time a foot is down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Step {
    /// When it comes down and when it lifts again (infinite: it stays).
    pub down: f64,
    pub up: f64,
    /// Where, own px along the way it goes.
    pub at: f64,
    /// How much of how far its foot is drawn `ahead` that takes out: 1 as it
    /// goes, 0 where it stands as drawn.
    pub lined: f64,
}

/// Where a foot is at a moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Foot {
    /// Own px from where it is at rest, along the way it goes.
    pub x: f64,
    /// How far up it is, 0..1 of how high it lifts on this step, and that
    /// (own px).
    pub arc: f64,
    pub lift: f64,
    pub down: bool,
    /// How much it is on its heel, and on its toes, 0..1.
    pub heel: f64,
    pub toes: f64,
    /// How far through its step in the air it is, 0..1.
    pub swing: f64,
    /// How much it steps in one line with the other feet (0: as drawn).
    pub lined: f64,
    /// When it next comes down, while it is in the air (infinite when it
    /// doesn't).
    pub lands: f64,
    /// The places it steps between, own px along the way it goes, and how far
    /// it is from the one to the other (0..1).
    pub steps: (f64, f64, f64),
}

/// A time a leg comes down, as the plan is worked out: when in its strides
/// (infinite: where it stands at first), the moment of the grid it does, its
/// share of a stride down at that speed, and when it lifted again.
#[derive(Debug, Clone, Copy)]
struct Down {
    at: f64,
    k: usize,
    duty: f64,
    up: Option<f64>,
}

impl Down {
    const FIRST: Down = Down {
        at: f64::NEG_INFINITY,
        k: 0,
        duty: 1.0,
        up: None,
    };
}

/// Every step a figure takes.
pub(super) struct Plan {
    /// The first moment of the grid.
    from: f64,
    /// Own px it has gone at each moment of the grid (jumps taken out), and
    /// how fast it goes (own px a second, smoothed).
    went: Vec<f64>,
    speed: Vec<f64>,
    /// Strides it has made.
    phase: Vec<f64>,
    /// When it jumped, and by how much.
    jumps: Vec<(f64, f64)>,
    /// Each leg's steps, in order.
    pub legs: Vec<Vec<Step>>,
    /// Where it has to be worked out again: the end of what it knows, when it
    /// never stops.
    pub until: f64,
    gaits: Vec<(f64, Gait)>,
    two: bool,
    leg: f64,
    metres: f64,
}

/// When in its strides a leg that comes down at `l` first lifts.
fn first_lift(l: f64) -> f64 {
    (first_landing(l) - FIRST_SWING).max(START + 0.03)
}

/// When it first comes down.
fn first_landing(l: f64) -> f64 {
    l + (START - l).floor() + 1.0
}

/// The first and last key of a param that changes and stops changing.
pub(super) fn keyed(p: &Param) -> Option<(f64, f64)> {
    match p {
        Param::Animated { keys, repeat: None, .. } if keys.len() > 1 => Some((keys[0].t, keys[keys.len() - 1].t)),
        _ => None,
    }
}

pub(super) fn number(p: Option<&Param>, t: f64, or: f64) -> f64 {
    p.and_then(|p| p.eval(t)).and_then(|v| v.first().copied()).unwrap_or(or)
}

impl Gait {
    /// Strides a second, over √(g / leg), at a speed over √(g × leg).
    pub(super) fn rate(self, two: bool, v: f64) -> f64 {
        let v = v.max(0.0);
        match (self, two) {
            // People: 1.8 steps a second at 1.3 m/s, never much under one.
            (Gait::Walk, true) => (0.016 + 0.1335 * v).sqrt(),
            (Gait::Walk, false) => (0.06 + 0.06 * v).sqrt(),
            (Gait::Run, _) => 0.386 + 0.0495 * v,
            (Gait::Trot, _) => 0.3 + 0.1 * v,
            (Gait::Gallop, _) => 0.42 + 0.075 * v,
            _ => 0.0,
        }
    }

    /// The share of a stride a foot is down.
    pub(super) fn duty(self, two: bool, v: f64) -> f64 {
        match (self, two) {
            (Gait::Walk, true) => (0.75 - 0.3 * v).clamp(0.55, 0.75),
            (Gait::Walk, false) => (0.75 - 0.2 * v).clamp(0.6, 0.75),
            (Gait::Run, _) => (0.42 - 0.04 * v).clamp(0.28, 0.42),
            (Gait::Trot, _) => (0.55 - 0.06 * v).clamp(0.4, 0.55),
            (Gait::Gallop, _) => 0.3,
            _ => 1.0,
        }
    }

    /// The speed it usually goes at (over √(g × leg)): its swing, lean and
    /// bob are as much as they usually are there.
    pub(super) fn usual(self, two: bool) -> f64 {
        match (self, two) {
            (Gait::Walk, true) => 0.44,
            (Gait::Walk, false) => 0.5,
            (Gait::Run | Gait::Trot, _) => 1.1,
            (Gait::Gallop, _) => 2.5,
            _ => 1.0,
        }
    }

    /// The speeds (over √(g × leg)) it looks like itself between.
    pub(super) fn range(self, two: bool) -> (f64, f64) {
        match (self, two) {
            // People walk 0.3 to 2.2 m/s, run from 1.8.
            (Gait::Walk, true) => (0.1, 0.75),
            (Gait::Walk, false) => (0.1, 0.8),
            (Gait::Run, _) => (0.6, 3.5),
            (Gait::Trot, _) => (0.5, 2.2),
            (Gait::Gallop, _) => (1.4, 5.5),
            _ => (0.0, f64::INFINITY),
        }
    }

    /// The longest stride (over a leg) its legs take: going faster, it steps
    /// quicker.
    fn longest(self, two: bool) -> f64 {
        match (self, two) {
            (Gait::Walk, true) => 1.9,
            (Gait::Walk, false) => 2.0,
            (Gait::Run, _) => 3.2,
            (Gait::Trot, _) => 2.6,
            (Gait::Gallop, _) => 4.0,
            _ => f64::INFINITY,
        }
    }

    /// How high a foot lifts for a stride of `s` (both over a leg): as much
    /// as it goes, between the least and the most.
    fn lift(self, two: bool, s: f64) -> f64 {
        let (k, least, most) = match (self, two) {
            (Gait::Walk, true) => (0.085, 0.02, 0.13),
            (Gait::Walk, false) => (0.09, 0.03, 0.15),
            (Gait::Run, _) => (0.14, 0.06, 0.36),
            (Gait::Trot, _) => (0.12, 0.05, 0.24),
            (Gait::Gallop, _) => (0.12, 0.08, 0.36),
            _ => (0.0, 0.0, 0.0),
        };
        (k * s).clamp(least, most)
    }
}

/// The gait at `t`, of one from each moment on.
fn gait_at(gaits: &[(f64, Gait)], t: f64) -> Gait {
    let k = gaits.partition_point(|g| g.0 <= t).max(1) - 1;
    gaits.get(k).map_or(Gait::Idle, |g| g.1)
}

impl Plan {
    /// The steps `told` asks for, known at least until `until` when it never
    /// stops going.
    pub fn new(told: &Told, until: f64) -> Plan {
        let leg = told.leg.max(1.0);
        let metres = told.metres.max(0.05);
        let x = told.gone.at;
        let gait = |t: f64| gait_at(&told.gaits, t);
        let keys = told.gone.span;
        let (lo, hi) = match keys {
            Some((a, b)) => (a - BEFORE, b + AFTER),
            None => (-BEFORE, until.max(FIRST) + AFTER),
        };
        let vhat = |v: f64| v.abs() / leg * (metres / G).sqrt();
        // Under way where its keys begin, before anything is shown (a shot
        // starts at 0): it walks in from before at that speed.
        let walks_in = keys.filter(|k| told.gone.by_travel && k.0 <= 1e-9).and_then(|(a, _)| {
            let v = (x(a + 0.02) - x(a)) / 0.02;
            (vhat(v) > 0.05).then_some((a, v))
        });
        let n = ((hi - lo) / DT).ceil() as usize + 1;
        let at = |k: usize| lo + k as f64 * DT;
        let raw: Vec<f64> = (0..n)
            .map(|k| match walks_in {
                Some((a, v)) if at(k) < a => x(a) + v * (at(k) - a),
                _ => x(at(k)),
            })
            .collect();
        // Jumps taken out: one that starts over goes on stepping.
        let mut went = Vec::with_capacity(n);
        let mut jumps = Vec::new();
        let mut off = 0.0;
        for k in 0..n {
            if k > 0 {
                let d = raw[k] - raw[k - 1];
                if told.gone.by_travel && d.abs() > JUMP * leg {
                    off += d;
                    jumps.push((at(k) - 0.5 * DT, d));
                }
            }
            went.push(raw[k] - off);
        }
        let speed = smoothed(&went);
        let rate = |v: f64, t: f64| match told.stride {
            Some(p) => v.abs() / number(Some(p), t, 1.0).max(1.0),
            None => {
                let g = gait(t);
                (g.rate(told.two, vhat(v)) * (G / metres).sqrt()).max(v.abs() / (g.longest(told.two) * leg))
            }
        };
        let slowest = |t: f64| gait(t).rate(told.two, 0.0) * (G / metres).sqrt();
        let usual = |t: f64| gait(t).rate(told.two, gait(t).usual(told.two)) * (G / metres).sqrt();
        let duty = |v: f64, t: f64| match vhat(v) > STILL {
            true => gait(t).duty(told.two, vhat(v)),
            false => SETTLED.max(gait(t).duty(told.two, 0.0)),
        };
        // When in a stride a leg comes down.
        let lands = |leg: &Option<Leg>, t: f64| leg.map_or(0.0, |l| gait(t).lands(l));
        // How far through its strides it is. While it stands it doesn't
        // step, but once it stops it goes on until its feet are under it.
        let mut phase = Vec::with_capacity(n);
        let mut p = START;
        let (mut moved, mut stop, mut lately) = (false, None::<f64>, 0.0f64);
        // Where in its strides it set off from standing.
        let mut off = None::<f64>;
        // Each leg's times down, from where it stands at first.
        let mut downs: Vec<Vec<Down>> = vec![vec![Down::FIRST]; told.legs.len()];
        for k in 0..n {
            if k > 0 {
                let v = speed[k];
                let r = if vhat(v) > STILL {
                    if stop.is_some() || !moved {
                        off = Some(p);
                    }
                    (moved, stop) = (true, None);
                    // Slowing down it takes shorter steps, not slower ones;
                    // setting off it steps out at once.
                    let r = match told.stride {
                        Some(_) => rate(v, at(k)),
                        None => {
                            let r = rate(v, at(k)).max(0.8 * lately);
                            match off.is_some_and(|o| p - o < 1.0) {
                                true => r.max(1.4 * slowest(at(k))),
                                false => r,
                            }
                        }
                    };
                    lately = r.max(lately * (1.0 - DT / 1.0));
                    r
                } else if !moved {
                    0.0
                } else {
                    let since = *stop.get_or_insert(p);
                    let under = |d: &Vec<Down>| match d.last() {
                        Some(d) if d.up.is_some() => false,
                        Some(d) if d.at.is_finite() => d.at + OVER * d.duty >= since - 1e-9,
                        // (A foot that hasn't stepped is where it started.)
                        _ => (went[k] - went[0]).abs() < 0.01 * leg,
                    };
                    let done = downs.iter().all(under) || p - since > SETTLING;
                    // (The last steps are quick ones.)
                    if done {
                        0.0
                    } else {
                        (0.9 * lately).max(0.9 * usual(at(k)))
                    }
                };
                let was = p;
                p += r * DT;
                // A foot lifts once it has been down as long as it is at this
                // speed, and comes down at its time in the stride.
                for (j, leg) in told.legs.iter().enumerate() {
                    let Some(d) = downs[j].last_mut() else { continue };
                    let l = lands(leg, at(k));
                    match d.up {
                        None => {
                            let over = |p: f64, v: f64| match d.at.is_finite() {
                                true => p - d.at - duty(v, at(k)),
                                false => p - first_lift(l),
                            };
                            let (a, b) = (over(was, speed[k - 1]), over(p, v));
                            if b >= 0.0 {
                                let f = if a < 0.0 { a / (a - b) } else { 1.0 };
                                d.up = Some(at(k - 1) + f * DT);
                            }
                        }
                        Some(_) => {
                            let next = match d.at.is_finite() {
                                // (In another gait its legs follow one another
                                // another way: this step is longer or shorter.)
                                true if told.gaits.len() > 1 => {
                                    let next = d.at + 0.5 + (l - d.at + 0.5).rem_euclid(1.0);
                                    if next < d.at + d.duty + 0.2 { next + 1.0 } else { next }
                                }
                                true => d.at + 1.0,
                                false => first_landing(l),
                            };
                            if p >= next {
                                let duty = duty(v, at(k));
                                downs[j].push(Down {
                                    at: next,
                                    k,
                                    duty,
                                    up: None,
                                });
                            }
                        }
                    }
                }
            }
            phase.push(p);
        }
        let mut plan = Plan {
            from: lo,
            went,
            speed,
            phase,
            jumps,
            legs: Vec::new(),
            until: match keys {
                Some(_) => f64::INFINITY,
                None => hi - AFTER,
            },
            gaits: told.gaits.clone(),
            two: told.two,
            leg,
            metres,
        };
        plan.legs = (downs.iter().enumerate())
            .map(|(j, d)| plan.steps(d, told.ahead.get(j).copied().unwrap_or(0.0)))
            .collect();
        plan
    }

    /// Where and when a leg is down, from the times it came down; drawn
    /// `ahead` own px of where it steps from.
    fn steps(&self, downs: &[Down], ahead: f64) -> Vec<Step> {
        let end = self.from + (self.phase.len() - 1) as f64 * DT;
        // The first moment from `k` on at which it stands still.
        let still = |k: usize| {
            let k = (k..self.speed.len()).find(|k| self.vhat(self.speed[*k]) <= STILL);
            k.map_or(f64::INFINITY, |k| self.from + k as f64 * DT)
        };
        let mut out: Vec<Step> = downs
            .iter()
            .map(|d| {
                let up = d.up.unwrap_or(f64::INFINITY);
                if !d.at.is_finite() {
                    let at = self.went.first().copied().unwrap_or(0.0);
                    return Step {
                        down: f64::NEG_INFINITY,
                        up,
                        at,
                        lined: 0.0,
                    };
                }
                let down = self.time_at(d.at).unwrap_or(end);
                // Where the body will be over it, or where it stops before
                // that.
                let mid = self.time_at(d.at + OVER * d.duty).unwrap_or(end);
                let going = self.vhat(self.speed[d.k]) > STILL;
                let lined = if going { 1.0 } else { 0.0 };
                let at = self.went_at(mid.min(still(d.k))) - ahead * lined;
                Step { down, up, at, lined }
            })
            .collect();
        // (In the air where what it knows ends.)
        if out.last().is_some_and(|s| s.up.is_finite()) {
            let at = *self.went.last().unwrap_or(&0.0);
            out.push(Step {
                down: f64::INFINITY,
                up: f64::INFINITY,
                at,
                lined: out.last().map_or(0.0, |s| s.lined),
            });
        }
        out
    }

    fn vhat(&self, v: f64) -> f64 {
        v.abs() / self.leg * (self.metres / G).sqrt()
    }

    /// The first moment it is that far through its strides.
    fn time_at(&self, p: f64) -> Option<f64> {
        let k = self.phase.partition_point(|x| *x < p);
        if k >= self.phase.len() {
            return None;
        }
        if k == 0 {
            return Some(self.from);
        }
        let (a, b) = (self.phase[k - 1], self.phase[k]);
        let f = if b > a { (p - a) / (b - a) } else { 1.0 };
        Some(self.from + (k as f64 - 1.0 + f) * DT)
    }

    /// A value of the grid at `t`, from those either side.
    fn read(&self, of: &[f64], t: f64) -> f64 {
        let f = ((t - self.from) / DT).clamp(0.0, (of.len() - 1) as f64);
        let k = (f.floor() as usize).min(of.len().saturating_sub(2));
        let u = f - k as f64;
        match of.get(k + 1) {
            Some(b) => of[k] + (b - of[k]) * u,
            None => of[k],
        }
    }

    fn went_at(&self, t: f64) -> f64 {
        self.read(&self.went, t)
    }

    /// How fast it goes at `t`, own px a second (back: below 0), smoothed.
    pub fn speed(&self, t: f64) -> f64 {
        self.read(&self.speed, t)
    }

    /// How fast it speeds up, own px a second each second.
    pub fn speeding(&self, t: f64) -> f64 {
        (self.speed(t + 0.05) - self.speed(t - 0.05)) / 0.1
    }

    /// The same speed over √(g × leg).
    pub fn froude(&self, t: f64) -> f64 {
        self.vhat(self.speed(t))
    }

    /// How it goes at `t`.
    pub fn gait(&self, t: f64) -> Gait {
        gait_at(&self.gaits, t)
    }

    /// What `of` says of the gait it is in at `t`: about where it goes from
    /// one to another, some of both.
    pub fn by(&self, t: f64, of: impl Fn(Gait) -> f64) -> f64 {
        let next = self.gaits.partition_point(|g| g.0 <= t - BETWEEN).max(1);
        let was = self.gaits.get(next - 1).map_or(Gait::Idle, |g| g.1);
        let Some(to) = self.gaits.get(next).filter(|g| g.0 < t + BETWEEN) else {
            return of(was);
        };
        let (a, b) = (of(was), of(to.1));
        a + (b - a) * smooth(0.5 + 0.5 * (t - to.0) / BETWEEN)
    }

    /// How much it goes, 0..1: 1 at its usual speed and over.
    pub fn vigor(&self, t: f64) -> f64 {
        self.froude(t) / self.by(t, |g| g.usual(self.two))
    }

    /// Strides it has made by `t`.
    pub fn phase(&self, t: f64) -> f64 {
        self.read(&self.phase, t)
    }

    /// Own px a stride takes at the speed it goes at `t`.
    pub fn stride(&self, t: f64) -> f64 {
        let v = self.speed(t).abs();
        let f = (self.phase(t + 0.05) - self.phase(t - 0.05)) / 0.1;
        match f > 1e-6 {
            true => v / f,
            false => 0.0,
        }
    }

    /// Own px it has jumped by `t` (a `travel` that starts over).
    pub fn jumped(&self, t: f64) -> f64 {
        self.jumps.iter().take_while(|j| j.0 <= t).map(|j| j.1).sum()
    }

    /// Where leg `j` is at `t`, its body `went` own px along its way.
    pub fn foot(&self, j: usize, t: f64, went: f64) -> Foot {
        let Some(steps) = self.legs.get(j) else {
            return Foot {
                x: 0.0,
                arc: 0.0,
                lift: 0.0,
                down: true,
                heel: 0.0,
                toes: 0.0,
                swing: 0.0,
                lined: 0.0,
                lands: f64::INFINITY,
                steps: (went, went, 0.0),
            };
        };
        let i = steps.partition_point(|s| s.down <= t).saturating_sub(1);
        let s = steps[i];
        if t < s.up {
            // Down: it comes down on its heel, rolls, and goes up on its toes.
            let long = match (s.down.is_finite(), s.up.is_finite()) {
                (true, true) => s.up - s.down,
                _ => 0.6,
            };
            let heel = match s.down.is_finite() {
                true => 1.0 - smooth((t - s.down) / (0.16 * long)),
                false => 0.0,
            };
            // (A runner is on its toes for longer.)
            let part = if self.gait(t) == Gait::Run { 0.6 } else { 0.34 };
            let toes = match s.up.is_finite() {
                true => smooth(1.0 - (s.up - t) / (part * long)).powf(1.2),
                false => 0.0,
            };
            return Foot {
                x: s.at - went,
                arc: 0.0,
                lift: 0.0,
                down: true,
                heel,
                toes,
                swing: 0.0,
                lined: s.lined,
                lands: f64::INFINITY,
                steps: (s.at, s.at, 0.0),
            };
        }
        let Some(next) = steps.get(i + 1).filter(|n| n.down.is_finite()) else {
            return Foot {
                x: s.at - went,
                arc: 0.0,
                lift: 0.0,
                down: true,
                heel: 0.0,
                toes: 0.0,
                swing: 0.0,
                lined: s.lined,
                lands: f64::INFINITY,
                steps: (s.at, s.at, 0.0),
            };
        };
        let v = ((t - s.up) / (next.down - s.up).max(1e-9)).clamp(0.0, 1.0);
        let on = smooth(v.powf(1.1));
        let x = s.at + (next.at - s.at) * on;
        let lift = self.gait(s.up).lift(self.two, (next.at - s.at).abs() / self.leg) * self.leg;
        Foot {
            x: x - went,
            arc: (std::f64::consts::PI * v.powf(0.8)).sin().max(0.0).powf(1.2),
            lift,
            down: false,
            heel: smooth((v - 0.55) / 0.4),
            // (Its toes come up soon after it lifts: a foot left pointing
            // down as it swings reads as pointing back.)
            toes: 1.0 - smooth(v / 0.25),
            swing: v,
            lined: s.lined + (next.lined - s.lined) * on,
            lands: next.down,
            steps: (s.at, next.at, on),
        }
    }

    /// When the last foot to lift lifted, and when the next comes down: while
    /// no foot is down.
    pub fn flight(&self, t: f64) -> Option<(f64, f64)> {
        let (mut since, mut until) = (f64::NEG_INFINITY, f64::INFINITY);
        for steps in &self.legs {
            let i = steps.partition_point(|s| s.down <= t).saturating_sub(1);
            let s = steps[i];
            if t < s.up {
                return None;
            }
            since = since.max(s.up);
            until = until.min(steps.get(i + 1).map_or(f64::INFINITY, |n| n.down));
        }
        (since.is_finite() && until.is_finite()).then_some((since, until))
    }

    /// When a foot last came down at or before `t`, when that one lifts, and
    /// when one next comes down.
    pub fn landings(&self, t: f64) -> (f64, f64, f64) {
        let (mut before, mut up, mut after) = (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY);
        for steps in &self.legs {
            let i = steps.partition_point(|s| s.down <= t);
            if let Some(s) = steps[..i].last().filter(|s| s.down > before) {
                (before, up) = (s.down, s.up);
            }
            if let Some(n) = steps.get(i) {
                after = after.min(n.down);
            }
        }
        (before, up, after)
    }

    /// Metres a second, of a speed in its own px a second.
    pub fn metres(&self, v: f64) -> f64 {
        v / self.leg * self.metres
    }

    /// Its leg's length, metres.
    pub fn leg_metres(&self) -> f64 {
        self.metres
    }
}

/// How fast `went` goes, smoothed over about a tenth of a second.
fn smoothed(went: &[f64]) -> Vec<f64> {
    let n = went.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let raw: Vec<f64> = (0..n)
        .map(|k| {
            let (a, b) = (k.saturating_sub(1), (k + 1).min(n - 1));
            (went[b] - went[a]) / ((b - a) as f64 * DT)
        })
        .collect();
    let boxed = |v: &[f64], h: usize| -> Vec<f64> {
        let mut sum = vec![0.0; n + 1];
        for k in 0..n {
            sum[k + 1] = sum[k] + v[k];
        }
        (0..n)
            .map(|k| {
                let (a, b) = (k.saturating_sub(h), (k + h + 1).min(n));
                (sum[b] - sum[a]) / (b - a) as f64
            })
            .collect()
    };
    let h = (0.06 / DT) as usize;
    boxed(&boxed(&raw, h), h)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{close, person, spot};
    use super::super::{P, PER_BONE, ROOT, Rig, sub};
    use crate::computed::Motion;

    /// Own px a second of a figure 100 px of leg that goes `v` m/s (taken as
    /// 1.7 m tall).
    fn px(v: f64) -> f64 {
        v / (1.7 * 0.47) * 100.0
    }

    fn walker(params: &str) -> Rig {
        let (r, bad) = Rig::of(&person(params));
        assert!(bad.is_empty(), "{bad:?}");
        r.unwrap()
    }

    /// At a steady `v` m/s from long before: what it says, and travel keys.
    fn steady(gait: &str, v: f64, more: &str) -> Rig {
        walker(&format!(
            r#""gait":"{gait}","travel":{{"keys":[[0,0,"linear"],[20,{}]]}}{more}"#,
            px(v) * 20.0
        ))
    }

    /// The same, one with a foot on either leg.
    fn footed(gait: &str, v: f64) -> Rig {
        let mut n = person(&format!(
            r#""gait":"{gait}","travel":{{"keys":[[0,0,"linear"],[20,{}]]}}"#,
            px(v) * 20.0
        ));
        let foot = r#"{"id":"foot_f","parent":"shin_f","pivot":[0,0],"source":"a"}"#;
        n.items.push(serde_json::from_str(foot).unwrap());
        Rig::of(&n).0.unwrap()
    }

    /// When each leg (near 0, far 1) comes down, from `from` to `to`.
    fn landings(r: &Rig, from: f64, to: f64) -> Vec<(f64, usize)> {
        let legs = [r.bone("thigh_n").unwrap(), r.bone("thigh_f").unwrap()];
        let (mut out, mut was) = (Vec::new(), [true; 2]);
        for k in 0..((to - from) * 240.0) as usize {
            let t = from + k as f64 / 240.0;
            for (i, &b) in legs.iter().enumerate() {
                let down = r.foot(b, t).1;
                if down && !was[i] {
                    out.push((t, i));
                }
                was[i] = down;
            }
        }
        out
    }

    fn cadence(r: &Rig) -> f64 {
        landings(r, 4.0, 10.0).len() as f64 / 6.0
    }

    #[test]
    fn it_steps_as_fast_as_it_goes_as_people_do() {
        // About 1.4 steps a second slowly, 2 at a usual pace, a little more
        // fast: the steps get longer, the cadence less than the speed.
        let mut last = (0.0, 0.0);
        for (v, least, most) in [(0.5, 1.2, 1.6), (1.3, 1.75, 2.15), (1.9, 2.1, 2.7)] {
            let c = cadence(&steady("walk", v, ""));
            assert!((least..most).contains(&c), "{v} m/s: {c} steps a second");
            let step = v / c;
            assert!(c > last.0 && step > last.1, "{v} m/s: {c} {step}");
            last = (c, step);
        }
        // A stride it is told is its stride.
        let told = steady("walk", 1.3, r#","stride":50"#);
        let c = cadence(&told);
        assert!((c - 2.0 * px(1.3) / 50.0).abs() < 0.3, "{c}");
        // A run steps quicker, with time in the air.
        let run = steady("run", 3.5, "");
        let c = cadence(&run);
        assert!((2.5..3.3).contains(&c), "{c}");
        let legs = [run.bone("thigh_n").unwrap(), run.bone("thigh_f").unwrap()];
        let flies = (0..480).any(|k| legs.iter().all(|b| !run.foot(*b, 4.0 + k as f64 / 240.0).1));
        assert!(flies);
    }

    #[test]
    fn feet_stay_where_they_come_down_however_it_goes() {
        for (gait, keys) in [
            (
                "walk",
                r#"[[0.5,0,"in_out_sine"],[2.5,300,"in_out_sine"],[3.2,300,"in_out_sine"],[5,620,"out_sine"],[5.6,700]]"#,
            ),
            (
                "walk",
                r#"[[0,0,"linear"],[1,90,"linear"],[1.5,260,"out_cubic"],[3,330]]"#,
            ),
            ("run", r#"[[0.5,0,"in_out_sine"],[3,1300,"out_sine"],[4,1500]]"#),
        ] {
            let r = walker(&format!(
                r#""gait":"{gait}","scale":1.3,"position":[100,400],"travel":{{"keys":{keys}}}"#
            ));
            let b = r.bone("thigh_f").unwrap();
            let mut held: Option<[f64; 2]> = None;
            let (mut most, mut down) = (0.0f64, 0);
            for k in 0..(7.0 * 240.0) as usize {
                let t = k as f64 / 240.0;
                let p = spot(&r, "shin_f", [0.0, 0.0], t);
                match (r.foot(b, t).1, held) {
                    (true, None) => held = Some(p),
                    (true, Some(h)) => {
                        most = most.max((p[0] - h[0]).hypot(p[1] - h[1]));
                        down += 1;
                    }
                    (false, _) => held = None,
                }
            }
            assert!(most < 0.5, "{gait} {keys}: slid {most} px");
            assert!(down > 240, "{gait} {keys}");
        }
    }

    #[test]
    fn it_finishes_its_step_and_stands_with_its_feet_under_it_wherever_it_stops() {
        for far in [250.0, 280.0, 310.0, 345.0] {
            let r = walker(&format!(
                r#""gait":"walk","position":[0,0],"travel":{{"keys":[[0,0,"linear"],[1.6,{},"out_sine"],[2.1,{far}]]}}"#,
                far - 40.0
            ));
            // Nothing drops or jumps from one frame to the next: a foot comes
            // down as gently as it went up, and goes no faster than a step.
            let feet = |t: f64| [spot(&r, "shin_f", [0.0, 0.0], t), spot(&r, "shin_n", [0.0, 0.0], t)];
            let mut was = feet(0.0);
            for k in 1..=(5.0 * 60.0) as usize {
                let now = feet(k as f64 / 60.0);
                for i in 0..2 {
                    let (dx, dy) = ((now[i][0] - was[i][0]).abs(), (now[i][1] - was[i][1]).abs());
                    let at = k as f64 / 60.0;
                    assert!(dy < 5.0 && dx < 20.0, "{far}: foot {i} moves {dx} {dy} px at {at} s");
                }
                was = now;
            }
            // Then it stands, its feet where they are drawn.
            for t in [4.0, 5.0] {
                for (foot, at) in feet(t).iter().zip([[far, 0.0], [far, 0.0]]) {
                    close(*foot, at, 0.5);
                }
            }
        }
    }

    #[test]
    fn already_walking_where_a_shot_begins_it_is_shown_walking() {
        let feet = |r: &Rig, t: f64| sub(spot(r, "shin_n", [0.0, 0.0], t), spot(r, "shin_f", [0.0, 0.0], t))[0].abs();
        let under_way = walker(r#""gait":"walk","travel":{"keys":[[0,0,"linear"],[4,640]]}"#);
        assert!((0..30).any(|k| feet(&under_way, k as f64 / 60.0) > 20.0));
        // Setting off later, it does so from standing.
        let sets_off = walker(r#""gait":"walk","travel":{"keys":[[1,0,"linear"],[5,640]]}"#);
        assert!(feet(&sets_off, 1.0) < 1.0);
        assert!(feet(&sets_off, 2.0) > 10.0);
    }

    #[test]
    fn a_leg_that_pushes_off_swings_on_without_a_jolt() {
        for (gait, v, most) in [("walk", 1.3, 5.0), ("run", 3.1, 8.0)] {
            let r = footed(gait, v);
            let thigh = |k: i32| turn(&r, "thigh_n", 4.0 + k as f64 / 60.0);
            let jolt = |k: i32| (thigh(k + 1) - 2.0 * thigh(k) + thigh(k - 1)).abs();
            let worst = (0..150).map(jolt).fold(0.0, f64::max);
            assert!(worst < most, "{gait}: {worst} degrees");
        }
    }

    #[test]
    fn a_runner_s_foot_goes_along_with_its_shin() {
        let r = footed("run", 3.1);
        let way = |bone: &str, a: P, b: P, t: f64| {
            let d = sub(spot(&r, bone, b, t), spot(&r, bone, a, t));
            d[1].atan2(d[0]).to_degrees()
        };
        // The more its shin is back as it swings, the more its toes point
        // down; and it comes to that, and level again, over some frames.
        let (mut back, mut was) = (0.0f64, None);
        for k in 0..150 {
            let t = 4.0 + k as f64 / 60.0;
            let shin = way("shin_n", [0.0, -50.0], [0.0, 0.0], t) - 90.0;
            let foot = way("foot_n", [0.0, 0.0], [10.0, 0.0], t);
            back = back.max(shin);
            assert!(shin < 60.0 || foot > shin - 20.0, "{foot} {shin} at {t}");
            assert!(
                was.is_none_or(|w: f64| (foot - w).abs() < 15.0),
                "{was:?} {foot} at {t}"
            );
            was = Some(foot);
        }
        assert!(back > 70.0, "{back}");
    }

    #[test]
    fn a_runner_bounces_as_it_steps() {
        let r = footed("run", 3.1);
        let hips = |t: f64| spot(&r, "hips", [0.0, -100.0], t)[1];
        // It is lowest over its foot, highest off the ground, once a step,
        // and never turns from down to up at once.
        let steps = landings(&r, 4.0, 6.0);
        for (a, b) in steps.iter().zip(&steps[1..]) {
            let at = |u: f64| hips(a.0 + (b.0 - a.0) * u);
            assert!(
                at(0.35) > at(0.0) + 1.5 && at(0.35) > at(0.86) + 3.0,
                "{} {} {}",
                at(0.0),
                at(0.35),
                at(0.86)
            );
        }
        for k in 0..120 {
            let t = 4.0 + k as f64 / 60.0;
            let turns = hips(t + 1.0 / 60.0) - 2.0 * hips(t) + hips(t - 1.0 / 60.0);
            assert!(turns.abs() < 0.8, "{turns} at {t}");
        }
    }

    /// The near arm's turn (degrees, + is back) and the bones' places.
    fn turn(r: &Rig, bone: &str, t: f64) -> f64 {
        r.at(t)[ROOT + PER_BONE * r.bone(bone).unwrap() + 2]
    }

    #[test]
    fn arms_swing_against_the_legs_more_as_it_goes_faster_and_not_when_busy() {
        let swing = |r: &Rig| {
            let near = landings(r, 4.0, 8.0).into_iter().filter(|l| l.1 == 0).map(|l| l.0);
            near.map(|t| turn(r, "arm", t)).fold(f64::MAX, f64::min)
        };
        // The near leg forward, the near arm is back: whichever way its
        // swing is written.
        let fast = steady("walk", 1.3, "");
        assert!(swing(&fast) > 8.0, "{}", swing(&fast));
        let mut n = person(&format!(
            r#""gait":"walk","travel":{{"keys":[[0,0,"linear"],[20,{}]]}}"#,
            px(1.3) * 20.0
        ));
        n.items[3].params.insert("swing".into(), crate::Param::Number(-20.0));
        let written = Rig::of(&n).0.unwrap();
        assert!(
            (swing(&written) - swing(&fast)).abs() < 1e-6,
            "{} {}",
            swing(&written),
            swing(&fast)
        );
        let slow = steady("walk", 0.5, "");
        assert!(swing(&slow) < 0.5 * swing(&fast), "{} {}", swing(&slow), swing(&fast));
        // An arm that holds something, or is posed to, doesn't swing.
        for busy in [r#","holds_arm":1"#, r#","turn_fore":-70"#] {
            let r = steady("walk", 1.3, busy);
            let all: Vec<f64> = (0..240).map(|k| turn(&r, "arm", 4.0 + k as f64 / 120.0)).collect();
            let (lo, hi) = all
                .iter()
                .fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
            assert!(hi - lo < 1.0, "{busy}: {lo} {hi}");
        }
        // Standing, nothing swings.
        let still = walker(r#""gait":"walk","travel":5"#);
        assert!(turn(&still, "arm", 1.0).abs() < 1e-9);
        // A pose to stand in has its arm forward a little, its elbow bent:
        // walking, the arm swings from hanging, not from there; standing, it
        // is posed.
        let stand = |more: &str| {
            let mut n = person(&format!(r#""pose_easy":1{more}"#));
            let pose = r#"{"pose":"easy","arm":-12,"fore":-25}"#;
            n.items.push(serde_json::from_str(pose).unwrap());
            Rig::of(&n).0.unwrap()
        };
        let walks = stand(&format!(
            r#","gait":"walk","travel":{{"keys":[[0,0,"linear"],[20,{}]]}}"#,
            px(1.3) * 20.0
        ));
        let mean = (0..240)
            .map(|k| turn(&walks, "arm", 4.0 + k as f64 / 120.0))
            .sum::<f64>()
            / 240.0;
        assert!(mean.abs() < 3.0, "{mean}");
        assert!((turn(&stand(""), "arm", 1.0) + 12.0).abs() < 1e-9);
    }

    #[test]
    fn its_body_rises_and_falls_with_each_step_and_leans_into_its_pace() {
        let hips = |r: &Rig, t: f64| spot(r, "hips", [0.0, -100.0], t)[1];
        let range = |r: &Rig| {
            let all: Vec<f64> = (0..480).map(|k| hips(r, 4.0 + k as f64 / 120.0)).collect();
            all.iter().fold(f64::MIN, |a, b| a.max(*b)) - all.iter().fold(f64::MAX, |a, b| a.min(*b))
        };
        // (Its far leg given a foot, as figures have.)
        let footed = |v: f64| {
            let mut n = person(&format!(
                r#""gait":"walk","travel":{{"keys":[[0,0,"linear"],[20,{}]]}}"#,
                px(v) * 20.0
            ));
            let foot = r#"{"id":"foot_f","parent":"shin_f","pivot":[0,0],"source":"a"}"#;
            n.items.insert(10, serde_json::from_str(foot).unwrap());
            Rig::of(&n).0.unwrap()
        };
        let (fast, slow) = (footed(1.3), footed(0.5));
        assert!((1.5..9.0).contains(&range(&fast)), "{}", range(&fast));
        assert!(range(&slow) < range(&fast), "{} {}", range(&slow), range(&fast));
        // Lowest as a foot comes down: twice a stride.
        let lows = landings(&fast, 4.0, 8.0).len();
        let ys: Vec<f64> = (0..=240).map(|k| hips(&fast, 4.0 + k as f64 / 60.0)).collect();
        // (A dip is the lowest for a tenth of a second either side.)
        let dips = (6..ys.len() - 6)
            .filter(|k| ys[k - 6..=k + 6].iter().all(|y| *y <= ys[*k]) && ys[*k] - ys[k - 6].min(ys[k + 6]) > 0.5)
            .count();
        assert!(dips.abs_diff(lows) <= 1, "{dips} {lows}");
        // It leans forward as it walks, a little (forward is clockwise).
        let lean = turn(&fast, "torso", 5.0);
        assert!((1.0..6.0).contains(&lean), "{lean}");
        assert!(turn(&walker(r#""gait":"walk""#), "torso", 5.0).abs() < 1e-9);
    }

    #[test]
    fn four_legs_step_in_turn_and_stay_where_they_come_down() {
        let n: crate::Node = serde_json::from_str(
            r#"{"op":"rig","params":{"gait":"walk","travel":{"keys":[[0,0,"linear"],[8,1600]]}},"items":[
            {"id":"body","pivot":[0,-60]},
            {"id":"fore_n","parent":"body","pivot":[40,-60],"leg":"near_fore"},{"id":"fore_n2","parent":"fore_n","pivot":[40,-30],"tip":[40,0]},
            {"id":"fore_f","parent":"body","pivot":[40,-60],"leg":"far_fore"},{"id":"fore_f2","parent":"fore_f","pivot":[40,-30],"tip":[40,0]},
            {"id":"hind_n","parent":"body","pivot":[-40,-60],"leg":"near_hind"},{"id":"hind_n2","parent":"hind_n","pivot":[-40,-30],"tip":[-40,0]},
            {"id":"hind_f","parent":"body","pivot":[-40,-60],"leg":"far_hind"},{"id":"hind_f2","parent":"hind_f","pivot":[-40,-30],"tip":[-40,0]}]}"#,
        )
        .unwrap();
        let r = Rig::of(&n).0.unwrap();
        for (top, low) in [("fore_n", "fore_n2"), ("hind_f", "hind_f2")] {
            let b = r.bone(top).unwrap();
            let end = r.end(r.bone(low).unwrap());
            let (mut held, mut most, mut steps) = (None, 0.0f64, 0);
            for k in 0..(6.0 * 240.0) as usize {
                let t = 1.0 + k as f64 / 240.0;
                let p = spot(&r, low, end, t);
                match (r.foot(b, t).1, held) {
                    (true, None) => {
                        held = Some(p);
                        steps += 1;
                    }
                    (true, Some(h)) => most = most.max(sub(p, h)[0].abs()),
                    (false, _) => held = None,
                }
            }
            assert!(most < 0.5, "{top}: {most}");
            // A few strides a second at most.
            assert!((4..14).contains(&steps), "{top}: {steps}");
        }
    }

    #[test]
    fn what_looks_wrong_with_a_walk_is_said() {
        let seen: Vec<f64> = (0..180).map(|k| k as f64 / 60.0).collect();
        let notes = |params: &str| walker(params).walk_notes(&seen);
        let fine = notes(&format!(
            r#""gait":"walk","travel":{{"keys":[[0,0,"linear"],[3.4,{}]]}}"#,
            px(1.2) * 3.4
        ));
        assert!(fine.is_empty(), "{fine:?}");
        let said = |params: String, part: &str| {
            let n = notes(&params);
            assert!(n.iter().any(|m| m.contains(part)), "{params}: {n:?}");
        };
        let at = |v: f64, more: &str| {
            format!(
                r#""gait":"walk","travel":{{"keys":[[0,0,"linear"],[3.4,{}]]}}{more}"#,
                px(v) * 3.4
            )
        };
        said(at(0.4, r#","stride":12"#), "leave `stride` out");
        said(at(0.07, ""), "too slowly");
        said(at(3.0, ""), "`gait: run`");
        said(
            format!(
                r#""gait":"walk","travel":{{"keys":[[0,0,"linear"],[3.4,{}]]}}"#,
                -px(1.2) * 3.4
            ),
            "backwards",
        );
        said(
            format!("{},{}", at(1.2, ""), r#""position":{"keys":[[0,[0,0]],[3,[300,0]]]}"#),
            "feet slide",
        );
        said(
            format!(
                r#""gait":"walk","travel":{{"keys":[[1,0,"linear"],[3.4,{}]]}}"#,
                px(1.2) * 2.4
            ),
            "sets off at full speed at 1.0 s",
        );
    }

    /// Where the hips of `r` are, every 60th of a second from `from` to `to`.
    fn hips_by_frame(r: &Rig, from: f64, to: f64) -> Vec<f64> {
        let n = ((to - from) * 60.0) as usize;
        (0..=n)
            .map(|k| spot(r, "hips", [0.0, -100.0], from + k as f64 / 60.0)[1])
            .collect()
    }

    /// How far it sinks as each leg comes down (near 0, far 1): from the
    /// highest it was in the step before to the lowest just after.
    fn dips(r: &Rig, from: f64, to: f64) -> [Vec<f64>; 2] {
        let ys = hips_by_frame(r, from, to);
        let at = |t: f64| (((t - from) * 60.0).round().max(0.0) as usize).min(ys.len() - 1);
        let lands = landings(r, from, to);
        let mut out = [Vec::new(), Vec::new()];
        for w in lands.windows(2) {
            let ((was, _), (t, leg)) = (w[0], w[1]);
            let high = ys[at(was)..=at(t)].iter().fold(f64::MAX, |a, b| a.min(*b));
            let low = ys[at(t - 0.1)..=at(t + 0.15)].iter().fold(f64::MIN, |a, b| a.max(*b));
            out[leg].push(low - high);
        }
        out
    }

    /// The most its hips' speed changes from one frame to the next (px a
    /// frame, each frame): a jolt, where a body that goes smoothly changes
    /// little.
    fn worst_jolt(r: &Rig, from: f64, to: f64) -> f64 {
        let ys = hips_by_frame(r, from, to);
        ys.windows(3)
            .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn legs_drawn_apart_step_alike_and_a_landing_never_drops_the_body_at_once() {
        // Hips drawn 20 px apart, as figures turned a little toward us are:
        // stepping its feet in one line must not make one leg reach further.
        let apart = |gait: &str, v: f64| {
            let n: crate::Node = serde_json::from_str(&format!(
                r#"{{"op":"rig","params":{{"gait":"{gait}","travel":{{"keys":[[0,0,"linear"],[20,{}]]}}}},"items":[
                {{"id":"hips","pivot":[0,-100],"source":"a"}},
                {{"id":"torso","parent":"hips","pivot":[0,-100],"source":"a"}},
                {{"id":"thigh_n","parent":"hips","pivot":[10,-100],"leg":"near","source":"a"}},
                {{"id":"shin_n","parent":"thigh_n","pivot":[11,-50],"source":"a"}},
                {{"id":"foot_n","parent":"shin_n","pivot":[12,0],"source":"a"}},
                {{"id":"thigh_f","parent":"hips","pivot":[-10,-100],"leg":"far","source":"a"}},
                {{"id":"shin_f","parent":"thigh_f","pivot":[-9,-50],"source":"a"}},
                {{"id":"foot_f","parent":"shin_f","pivot":[-8,0],"source":"a"}}]}}"#,
                px(v) * 20.0
            ))
            .unwrap();
            Rig::of(&n).0.unwrap()
        };
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        for (gait, v) in [("walk", 1.45), ("walk", 0.8), ("run", 3.5)] {
            let r = apart(gait, v);
            let [near, far] = dips(&r, 4.0, 8.0);
            assert!(near.len() >= 2 && far.len() >= 2, "{gait} {v}: {near:?} {far:?}");
            let (near, far) = (mean(&near), mean(&far));
            assert!(
                (near - far).abs() <= 0.15 * near.max(far) + 0.3,
                "{gait} {v}: near {near:.2} far {far:.2}"
            );
            // (Its leg is 100 px. A run's landings are harder.)
            let most = if gait == "run" { 4.5 } else { 1.0 };
            let jolt = worst_jolt(&r, 4.0, 8.0);
            assert!(
                jolt <= most,
                "{gait} {v}: its speed changes {jolt:.2} px a frame at once"
            );
        }
    }

    #[test]
    fn four_legs_come_down_without_jolting_the_body() {
        // Its far legs drawn further forward than its near ones, as animals
        // turned a little toward us are; hooves, as they have.
        let beast = |gait: &str, v: f64| {
            let n: crate::Node = serde_json::from_str(&format!(
                r#"{{"op":"rig","params":{{"gait":"{gait}","tall":1.5,"travel":{{"keys":[[0,0,"linear"],[20,{}]]}}}},"items":[
                {{"id":"hips","pivot":[0,-100]}},
                {{"id":"fore_n","parent":"hips","pivot":[60,-100],"leg":"near_fore"}},{{"id":"fore_n2","parent":"fore_n","pivot":[60,-50]}},
                {{"id":"fore_n3","parent":"fore_n2","pivot":[60,0]}},
                {{"id":"fore_f","parent":"hips","pivot":[55,-100],"leg":"far_fore"}},{{"id":"fore_f2","parent":"fore_f","pivot":[62,-50]}},
                {{"id":"fore_f3","parent":"fore_f2","pivot":[70,0]}},
                {{"id":"hind_n","parent":"hips","pivot":[-60,-100],"leg":"near_hind"}},{{"id":"hind_n2","parent":"hind_n","pivot":[-60,-50]}},
                {{"id":"hind_n3","parent":"hind_n2","pivot":[-60,0]}},
                {{"id":"hind_f","parent":"hips","pivot":[-65,-100],"leg":"far_hind"}},{{"id":"hind_f2","parent":"hind_f","pivot":[-58,-50]}},
                {{"id":"hind_f3","parent":"hind_f2","pivot":[-50,0]}}]}}"#,
                px(v) * 20.0
            ))
            .unwrap();
            Rig::of(&n).0.unwrap()
        };
        for (gait, v, most) in [("walk", 1.5, 3.5), ("trot", 3.5, 6.0)] {
            let r = beast(gait, v);
            let jolt = worst_jolt(&r, 4.0, 8.0);
            assert!(jolt <= most, "{gait}: its speed changes {jolt:.2} px a frame at once");
            // Nor does a hoof jump as it lifts (its speed changing by more
            // than its usual swing does).
            for hoof in ["fore_n3", "fore_f3", "hind_n3", "hind_f3"] {
                let b = r.bone(hoof).unwrap();
                let at = |k: usize| spot(&r, hoof, r.pivot(b), 4.0 + k as f64 / 60.0);
                let ps: Vec<[f64; 2]> = (0..240).map(at).collect();
                let worst = (ps.windows(3))
                    .map(|w| {
                        let a = [w[2][0] - 2.0 * w[1][0] + w[0][0], w[2][1] - 2.0 * w[1][1] + w[0][1]];
                        a[0].hypot(a[1])
                    })
                    .fold(0.0, f64::max);
                assert!(worst < 7.0, "{gait}: {hoof} jolts {worst:.2} px a frame");
            }
        }
    }
}
