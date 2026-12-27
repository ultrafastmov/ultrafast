//! A figure off its feet, or low on them: it sits (on a seat, or on the ground
//! with its legs crossed, under it or out before it), kneels, squats, lies.
//! One after another, each goes on from how the last has it.

use super::acts::{Act, By::Both, By::Out, Does, Stand, bump, keyed, soft, step};
use super::body::{Body, End, mid};
use super::view::Spread;
use super::*;
use std::f64::consts::{FRAC_PI_2, TAU};

/// Radians below level its thighs slope, at most, to put its feet on the
/// ground from a seat: from one higher than that its feet hang.
const PERCH: f64 = 0.6;
/// Radians the toes of a foot that hangs are lower than its heel: the far
/// one's more, so that they aren't one.
const DROOPS: [f64; 2] = [0.46, 0.3];
/// How far such a leg swings (`dangle`), radians, how fast, and how much
/// later the near one does.
const DANGLES: [f64; 3] = [0.35, 3.6, 2.9];
/// Of a thigh's length: how high a knee is that stands on the ground.
const KNEE: f64 = 0.2;
/// The same of an ankle whose foot lies on its top, or its side.
const FOOT: f64 = 0.19;
/// How much of the way the foot of a stick goes as somebody walks with it its
/// hand goes with that, and how far off the ground it is swung ahead, and
/// carried by who runs (of how tall they are).
const HAND_GOES: f64 = 0.45;
const STICK_UP: f64 = 0.03;
const CARRIED_UP: f64 = 0.05;

/// Of a leg's length: how far its hips are from what it sits on, where its
/// art doesn't say.
pub(super) const RUMP: f64 = 0.13;

/// How it is low.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Way {
    /// On a seat.
    Seat,
    /// On the ground, its legs crossed, folded under it, or out before it.
    Crossed,
    Heels,
    Ahead,
    /// On its knees, or on one.
    Knees,
    Knee,
    /// On its feet, as low as it gets.
    Squat,
    /// On its back, or its front.
    Back,
    Front,
}

impl Way {
    /// The way `does` has it, by the word for `how`; none for what leaves it
    /// on its feet.
    pub fn of(does: Does, how: Option<&str>) -> Result<Option<Way>, String> {
        let names: &[(&str, Way)] = match does {
            Does::Sit => &[
                ("chair", Way::Seat),
                ("floor", Way::Crossed),
                ("heels", Way::Heels),
                ("out", Way::Ahead),
            ],
            Does::Kneel => &[("both", Way::Knees), ("one", Way::Knee)],
            Does::Squat => &[("", Way::Squat)],
            Does::Lie => &[("back", Way::Back), ("front", Way::Front)],
            _ => return Ok(None),
        };
        match how {
            Some(how) if names.len() > 1 => named(names, "`how`", how).map(Some),
            _ => Ok(Some(names[0].1)),
        }
    }

    /// Seconds it takes to get there, and up again.
    pub fn takes(self) -> (f64, f64) {
        match self {
            Way::Seat | Way::Knees => (0.9, 0.9),
            Way::Crossed | Way::Ahead => (1.3, 1.3),
            Way::Heels => (1.2, 1.2),
            Way::Knee => (0.8, 0.8),
            Way::Squat => (0.7, 0.7),
            Way::Back | Way::Front => (2.0, 2.0),
        }
    }

    /// Whether it lies, all of it turned.
    pub fn lies(self) -> bool {
        matches!(self, Way::Back | Way::Front)
    }

    /// How much of its lean as it sits down, or gets up, it leans.
    fn leans(self) -> f64 {
        match self {
            Way::Seat | Way::Back => 1.0,
            Way::Crossed | Way::Ahead => 1.15,
            Way::Heels | Way::Squat => 0.5,
            Way::Knees | Way::Knee => 0.3,
            Way::Front => 0.0,
        }
    }

    /// When a leg (the far one is 0) goes to where it is then, and back, as
    /// parts of the way there and back: from, and how long.
    fn steps(self, k: usize, first: f64) -> [(f64, f64); 2] {
        let k = k as f64;
        match self {
            // One foot, then the other; and back before it gets up.
            Way::Seat => [(0.5 + 0.15 * k, 0.32), (0.5 * (0.15 * k), 0.26)],
            // (Crossed as it goes down, not once it is there.)
            Way::Crossed => [(0.2 + 0.12 * k, 0.5), (0.24 + 0.08 * (1.0 - k), 0.5)],
            Way::Ahead => [(0.5 + 0.1 * k, 0.4), (0.08 * k, 0.42)],
            Way::Heels => [(0.05 + 0.2 * k, 0.5), (0.25 + 0.2 * k, 0.5)],
            Way::Knees => [(0.05 + 0.3 * k, 0.6), (0.05 + 0.3 * (1.0 - k), 0.6)],
            Way::Knee => [(0.25 - 0.15 * k, 0.6), (0.1 + 0.2 * k, 0.6)],
            Way::Squat => [(0.0, 0.5), (0.4, 0.5)],
            Way::Back => [(first + 0.08 * k, 0.9 - first), (0.3 + 0.08 * k, 0.3)],
            // (By way of its knees.)
            Way::Front => [(0.02 + 0.15 * k, 0.32), (0.44 + 0.16 * (1.0 - k), 0.36)],
        }
    }
}

/// How low it is.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Low {
    /// Its hips' way from where they are as it stands, own px.
    pub by: P,
    /// 0..1: how much something other than its feet holds it up, and how much
    /// that is the ground, no seat.
    pub held: f64,
    pub down: f64,
    /// 0..1, for cloth: how much it is sat on, how much lies over its legs,
    /// and how much of that goes with shins that are behind it.
    pub sits: f64,
    pub laps: f64,
    pub kneels: f64,
    /// 0..1: how much its hands rest on its legs.
    pub rests: f64,
    /// Degrees its trunk leans forward.
    pub lean: f64,
    /// Radians it lies back (below 0: on its front).
    pub lies: f64,
    /// The height of what it is on, own px (below 0: above where it stands).
    pub ground: f64,
    /// One that comes toward us (see `view`): how far to the side it goes, and
    /// how its legs do, the far one's and the near one's.
    pub aside: f64,
    pub spread: [Spread; 2],
}

/// How far it got from one way to be low to another, each part of it.
#[derive(Clone, Copy)]
struct Gone {
    across: f64,
    down: f64,
    lies: f64,
    rests: f64,
}

impl Gone {
    /// All of it as far.
    fn all(w: f64) -> Gone {
        Gone {
            across: w,
            down: w,
            lies: w,
            rests: w,
        }
    }
}

impl Low {
    fn to(self, o: Low, w: Gone) -> Low {
        let of = |a: f64, b: f64, w: f64| a + (b - a) * w;
        Low {
            by: [of(self.by[0], o.by[0], w.across), of(self.by[1], o.by[1], w.down)],
            held: of(self.held, o.held, w.down),
            down: of(self.down, o.down, w.down),
            sits: of(self.sits, o.sits, w.down),
            laps: of(self.laps, o.laps, w.down),
            kneels: of(self.kneels, o.kneels, w.down),
            rests: of(self.rests, o.rests, w.rests),
            lean: of(self.lean, o.lean, w.down),
            lies: of(self.lies, o.lies, w.lies),
            ground: of(self.ground, o.ground, w.down),
            aside: of(self.aside, o.aside, w.across),
            spread: std::array::from_fn(|k| self.spread[k].to(o.spread[k], w.down)),
        }
    }
}

/// Where a leg is as it is low: its end (as it is upright), whether that is
/// away from where it stands (0..1), its foot's turn, and how long its bones
/// look.
struct Folded {
    to: P,
    moves: f64,
    pitch: f64,
    short: [f64; 2],
}

/// How far to the side a bone of length `long` ends that goes `down` so far.
fn side_of(long: f64, down: f64) -> f64 {
    (long * long - down * down).max(0.0).sqrt()
}

impl Rig {
    /// The things it does that have it low, in turn.
    fn lows(&self) -> impl Iterator<Item = (&Act, Way)> {
        self.acts.iter().filter_map(|a| Some((a, a.way?)))
    }

    /// Whether it lies at all.
    pub fn lies(&self) -> bool {
        self.lows().any(|(_, way)| way.lies())
    }

    /// Whether it ever gets lower than it stands.
    pub(super) fn gets_down(&self) -> bool {
        self.lows().next().is_some()
    }

    /// Whether bone `b` is cloth that hangs, but over no leg (a coat's tails,
    /// a cape), on a figure that gets so low that it lies on the ground: on a
    /// seat, or as it crouches, only what goes far down as it stands; as it
    /// bows, what all but gets there from its shoulders.
    pub(super) fn tail(&self, b: usize) -> bool {
        let bone = &self.bones[b];
        let cloth = bone.hang > 0.0 && bone.hang < 1.0 && bone.drape <= 0.0 && self.deep.is_none();
        let Some(tip) = bone.tip.filter(|_| cloth) else {
            return false;
        };
        let ends = |high: f64| tip[1] > -high * self.parts.leg;
        let low = self.lows().any(|(_, way)| way != Way::Seat);
        let shoulders = bone.pivot[1] < self.parts.hip[1] - 0.2 * self.parts.leg;
        (low || ends(0.7) && self.ever_sits() || ends(0.12) && shoulders) && !self.skirt(b)
    }

    /// How low it is at `t`.
    pub(super) fn low(&self, t: f64) -> Low {
        if let Some(deep) = &self.deep {
            return deep.rig.low(t);
        }
        self.lows()
            .fold(Low::default(), |was, (a, way)| self.lowers(a, way, t, was))
    }

    /// How far all of it is turned as it lies (radians, as it faces right),
    /// and about which point of it.
    pub(super) fn lying(&self, t: f64) -> Option<(f64, P)> {
        if !self.lies() {
            return None;
        }
        let low = self.low(t);
        (low.lies != 0.0).then(|| (-low.lies, add(self.parts.hip, low.by)))
    }

    /// How much of the way down to its bed it sits down first: all of it that
    /// it doesn't lie, unless it is down already.
    fn first(way: Way, was: Low) -> f64 {
        match way {
            Way::Back => 0.45 * (1.0 - was.held),
            _ => 0.0,
        }
    }

    /// How low `a` has it at `t`, from how it was without.
    fn lowers(&self, a: &Act, way: Way, t: f64, was: Low) -> Low {
        let (there, back) = a.on_its_way(t, self.ends(a));
        if there <= 0.0 {
            return was;
        }
        let first = Rig::first(way, was);
        let sat = if first > 0.0 { (there / first).min(1.0) } else { there };
        let lies = match way {
            Way::Back => soft((there - 0.9 * first) / (1.0 - 0.9 * first)),
            Way::Front => soft((there - 0.15) / 0.85),
            _ => soft(there / 0.6),
        };
        let gets = Gone {
            across: smooth(sat / 0.85),
            down: soft((sat - 0.06) / 0.94),
            lies,
            rests: match way {
                Way::Seat => smooth((there - 0.45) / 0.5),
                _ => smooth((there - 0.5) / 0.5),
            },
        };
        let goal = self.goal(a, way, t);
        let mut now = was.to(goal, gets);
        // (On its front by way of its knees.)
        let knees = (way == Way::Front).then(|| self.on_knees(&goal));
        if let Some(knees) = knees.filter(|_| was.held < 1.0) {
            let (a, b) = (there / 0.5, (there - 0.4) / 0.6);
            let gets = Gone {
                across: smooth(a / 0.85),
                down: soft((a - 0.06) / 0.94),
                lies: 0.0,
                rests: 0.0,
            };
            let on = Gone {
                across: soft(b / 0.9),
                down: soft(b),
                lies: soft(b),
                rests: 0.0,
            };
            now = was.to(knees, gets).to(goal, on).to(now, Gone::all(was.held));
        }
        // (To turn over it gets on its knees.)
        let front = |low: &Low| (-low.lies / FRAC_PI_2).clamp(0.0, 1.0);
        let over = (front(&goal) * (1.0 - was.kneels) - front(&was) * (1.0 - goal.kneels)).abs();
        // (And off the ground a little to fold its legs another way.)
        let over = over.max(0.4 * (goal.kneels - was.kneels).abs()) * was.held;
        if over > 0.0 {
            let half = 0.5 * self.parts.leg.max(1e-9);
            let high = |low: &Low| (low.ground - self.parts.hip[1] - low.by[1]) / half;
            let lies = (1.0 - high(&was).min(high(&goal))).clamp(0.0, 1.0);
            now.by[1] -= 0.9 * half * over * lies * bump(there);
        }
        if back <= 0.0 {
            return now;
        }
        // (From its bed it sits up first, or gets on its knees.)
        let up = if way.lies() {
            ((back - 0.4) / 0.6).max(0.0)
        } else {
            back
        };
        if let Some(knees) = knees {
            now = now.to(knees, Gone::all(soft(back / 0.5)));
        }
        let gone = Gone {
            across: smooth((up - 0.2) / 0.7),
            down: soft((up - 0.16) / 0.84),
            lies: if knees.is_some() { 0.0 } else { soft(back / 0.55) },
            // (Its hands leave its legs before they fold under it.)
            rests: match way {
                Way::Seat => smooth((back - 0.3) / 0.35),
                _ => smooth(back / 0.4),
            },
        };
        now.to(Low::default(), gone)
    }

    /// How low it is on its knees, about to lie on its front as `goal` has it
    /// (its knees stay where they are, its hips go on ahead of them).
    fn on_knees(&self, goal: &Low) -> Low {
        let thigh = self.thigh();
        Low {
            by: [
                goal.by[0] - 0.9 * thigh,
                goal.ground - (0.97 + KNEE) * thigh - self.parts.hip[1],
            ],
            kneels: 1.0,
            lean: 14.0,
            lies: 0.0,
            ..*goal
        }
    }

    /// How long its thighs are.
    pub(super) fn thigh(&self) -> f64 {
        let leg = self.parts.legs.first();
        leg.and_then(|b| self.leg_bones(*b)).map_or(1.0, |l| l.0)
    }

    /// How low `a` has it, once it is there.
    fn goal(&self, a: &Act, way: Way, t: f64) -> Low {
        let p = &self.parts;
        let (thigh, shin) = p.legs.first().and_then(|b| self.leg_bones(*b)).unwrap_or((1.0, 1.0));
        let rump = self.rump();
        let to = a.to.as_ref().and_then(|s| self.upright_at(s, t));
        let to = to.map(|p| if way == Way::Seat { self.behind_it(p) } else { p });
        let on = to.map_or(0.0, |p| p[1]);
        let turn = a.turn.as_ref().and_then(|p| p.eval(t)).and_then(|v| v.first().copied());
        // (The back of a seat that is seen from the front says nothing of how
        // far who leans on it does.)
        let turn = turn.filter(|a| !self.is_deep() || a.abs() < 45.0).unwrap_or(0.0);
        // (Where no place is said it stays about where it stands.)
        let x = |back: f64| to.map_or(p.hip[0] - back * thigh, |p| p[0]);
        let ground = if way == Way::Seat { self.under_a_seat(a, t) } else { on };
        let hips = match way {
            // (No seat said: one as high as its knees, right behind it.)
            Way::Seat => {
                let on = to.unwrap_or([p.hip[0] - 0.9 * thigh, -(shin + p.ankle) + rump]);
                // (What is thicker than usual gives a little on a seat, not on
                // the ground.)
                let room = if self.is_deep() {
                    rump
                } else {
                    (ground - on[1]).max(0.0)
                };
                [on[0], on[1] - rump + (0.5 * (rump - RUMP * p.leg)).clamp(0.0, room)]
            }
            Way::Crossed => [x(0.35), on - rump],
            Way::Ahead => [x(0.45), on - rump],
            Way::Heels => [x(0.0), on - rump - 0.18 * thigh],
            Way::Knees => [x(0.0), on - (0.995 + KNEE) * thigh],
            Way::Knee => [x(0.0), on - (0.985 + KNEE) * thigh],
            Way::Squat => {
                let feet = to.map_or(0.0, |p| p[0]) + self.feet_middle();
                [feet - 0.42 * thigh, on - (0.42 * thigh).max(rump + 0.1 * thigh)]
            }
            // (On the back of its hips, or their corner.)
            Way::Back | Way::Front => {
                let flat = turn.to_radians();
                let back = if way == Way::Back { 0.5 } else { -0.9 };
                [x(back), on - self.depth() * flat.cos() - rump * flat.sin().abs()]
            }
        };
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let seated = matches!(way, Way::Seat | Way::Crossed | Way::Ahead);
        Low {
            by: sub(hips, p.hip),
            held: 1.0,
            down: flag(way != Way::Seat),
            sits: flag(seated),
            laps: 1.0,
            kneels: flag(matches!(way, Way::Heels | Way::Knees)),
            rests: flag(seated || matches!(way, Way::Heels | Way::Squat | Way::Knee)),
            lean: match way {
                Way::Crossed => 5.0 + turn,
                Way::Squat => 20.0 + turn,
                Way::Knee => 3.0 + turn,
                Way::Back | Way::Front => 0.0,
                _ => turn,
            },
            lies: match way {
                Way::Back => FRAC_PI_2 - turn.to_radians(),
                Way::Front => turn.to_radians() - FRAC_PI_2,
                _ => 0.0,
            },
            ground,
            aside: self
                .is_deep()
                .then(|| self.aside_at(a.to.as_ref()?, t))
                .flatten()
                .unwrap_or(0.0),
            spread: self.spreads(way),
        }
    }

    /// The height its feet go to as it sits on a seat, own px: the ground it
    /// stands on. When that was out of its legs' reach as it sat down (nobody
    /// said where it stands, or the seat is on another floor) it is what the
    /// seat stands on, or, below a seat that says nothing of that, as far down
    /// as its shins go. (And no higher than the seat has its feet: a stool
    /// nearer to us than where it stands.)
    fn under_a_seat(&self, a: &Act, t: f64) -> f64 {
        let sat = if a.at.is_finite() { a.at } else { 0.0 };
        let high = |p: &Option<Param>, t: f64| self.upright_at(p.as_ref()?, t).map(|p| self.behind_it(p)[1]);
        let Some(seat) = high(&a.to, sat) else { return 0.0 };
        let leg = self.parts.legs.first().and_then(|b| self.leg_bones(*b));
        let (thigh, shin) = leg.unwrap_or((1.0, 1.0));
        let ankle = self.parts.ankle;
        let long = thigh + shin + ankle;
        let near = |p: &&Option<Param>| high(p, sat).is_some_and(|y| y > seat && y < seat + long);
        let feet = a.feet.iter().filter(near).filter_map(|p| high(p, t));
        let stands = high(&a.going.ground, sat).filter(|y| *y > seat);
        // (Seen from the front, one right on the ground is up to that much
        // below where it stands: that is before the seat.)
        let level = self.behind_it([0.0; 2])[1].max(0.0);
        let ground = match stands.and_then(|_| high(&a.going.ground, t)) {
            _ if (-long..=level).contains(&seat) => 0.0,
            Some(y) => y,
            None if seat > level => high(&a.to, t).map_or(0.0, |y| y + shin + ankle),
            None => 0.0,
        };
        feet.fold(ground, f64::max)
    }

    /// Halfway between where its feet stand, from where it does.
    fn feet_middle(&self) -> f64 {
        let legs = &self.parts.legs;
        let ends = legs.iter().filter_map(|b| Some(self.lower(*b)?.1[0]));
        ends.sum::<f64>() / legs.len().max(1) as f64
    }

    /// A place of the scene in the figure's own space, as that is while it
    /// doesn't lie.
    fn upright_at(&self, p: &Param, t: f64) -> Option<P> {
        let v = p.eval(t)?;
        let p = self.upright([*v.first()?, *v.get(1)?], t);
        // (One that comes toward us goes there with all of it.)
        Some(if self.is_deep() { [0.0, p[1]] } else { p })
    }

    /// How far its hips are from what it sits on.
    pub(super) fn rump(&self) -> f64 {
        let hips = self.parts.legs.first().and_then(|b| self.bones[*b].parent);
        let told = hips.and_then(|b| self.bones[b].tip);
        told.map_or(RUMP * self.parts.leg, |tip| tip[1] - self.parts.hip[1])
    }

    /// How far its back is from the middle of its trunk.
    fn depth(&self) -> f64 {
        let trunk = self.parts.spine.last();
        let told = trunk.and_then(|s| self.bones[s.0].tip);
        told.map_or(0.2 * self.parts.leg, |tip| (tip[0] - self.parts.hip[0]).abs())
    }

    /// Where a hand with nothing to do is as it lies (own px), and how much:
    /// flat on its belly, beside it, or, on its front, before its shoulders.
    pub(super) fn lies_with(&self, side: usize, arm: usize, body: &Body, low: &Low, t: f64) -> Option<End> {
        let much = (low.lies.abs() / FRAC_PI_2).min(1.0);
        let shoulder = self.joint(arm, body, 0.0, [0.0; 2]).0;
        let hips = add(self.parts.hip, low.by);
        let long = self.parts.arm;
        let to = match (low.lies > 0.0, side) {
            (true, 0) => [hips[0] + 0.85 * self.depth(), hips[1] - 0.24 * self.parts.leg],
            // (All but straight: an elbow that bends goes into the ground. Its
            // wrist a little up from that: a wide sleeve does.)
            (true, _) => {
                let hand = self.grasps(arm, &body.turn, t).map_or(0.0, |(fore, palm)| {
                    let elbow = self.bones[fore].pivot;
                    length(sub(elbow, self.bones[arm].pivot)) + length(sub(palm, elbow))
                });
                let (hand, up) = (0.995 * hand.max(long), 0.16 * long);
                [shoulder[0] + up, shoulder[1] + (hand * hand - up * up).sqrt()]
            }
            // Its elbow and forearm on the ground before it.
            (false, _) => {
                let up = add(hips, turned(sub(shoulder, hips), -low.lies));
                let (over, on) = (0.12 * long, low.ground - 0.12 * long);
                let (upper, fore) = self.leg_bones(arm).unwrap_or((0.5 * long, 0.5 * long));
                // (Its elbow under its shoulder, as it props itself up.)
                let high = self.depth() - (self.bones[arm].pivot[0] - self.parts.hip[0]) - over;
                let elbow = side_of(upper, high) * smooth(1.0 - 3.0 * (1.0 - much));
                let ahead = elbow + fore + 0.03 * long;
                add(hips, turned(sub([up[0] + ahead, on], hips), low.lies))
            }
        };
        let pitch = (low.lies > 0.0 && side == 0).then_some(0.0);
        (much > 0.0).then_some(End { to, much, pitch })
    }

    /// How the hand of an arm that rests on the belly of what lies is turned
    /// there, as `level` says it.
    pub(super) fn laid(&self, arm: usize, body: &Body, t: f64) -> Option<(usize, f64, f64)> {
        let on = body.rests[arm]?;
        let turn = on.pitch?;
        let hand = self.child[self.child[arm]?]?;
        let (lies, _) = self.lying(t)?;
        Some((hand, turn, on.much * smooth(lies.abs() / FRAC_PI_2)))
    }

    /// Where a hand rests that would on its leg (at `on`): where what it sits
    /// on has a place for it, if it gets there.
    pub(super) fn armrest(&self, side: usize, arm: usize, on: P, body: &Body, t: f64) -> P {
        let shoulder = self.joint(arm, body, 0.0, [0.0; 2]).0;
        self.lows().fold(on, |to, (a, _)| {
            let (there, back) = a.on_its_way(t, self.ends(a));
            let place = self.armrest_of(a, side, arm, t).and_then(|p| p.eval(t));
            let here = match place.as_deref() {
                Some([x, y, ..]) => {
                    let mut p = self.inward([*x, *y], t);
                    if let Some(seat) = self.faces_back(a, t) {
                        p[0] = p[0].max(2.0 * seat - p[0]);
                    }
                    let off = length(sub(p, shoulder)) / self.parts.arm.max(1e-9);
                    mid(on, p, 1.0 - smooth((off - 0.98) / 0.1))
                }
                _ => on,
            };
            mid(to, here, smooth(there) * (1.0 - smooth(back)))
        })
    }

    /// Where (x, own px) the middle of the seat it sits on is, when that has its
    /// places for feet (or for both hands) behind it: they are for who faces
    /// the other way, and for this one as far ahead.
    fn faces_back(&self, a: &Act, t: f64) -> Option<f64> {
        let seat = self.upright_at(a.to.as_ref().filter(|_| !self.is_deep())?, t)?[0];
        let ahead = |of: &[Option<Param>; 2]| {
            let all = of.iter().flatten().filter_map(|p| self.upright_at(p, t));
            all.map(|p| p[0] - seat).reduce(|a, b| a + b)
        };
        let back = match ahead(&a.feet) {
            Some(x) => x < 0.0,
            None => a.hands.iter().all(Option::is_some) && ahead(&a.hands).is_some_and(|x| x < 0.0),
        };
        back.then_some(seat)
    }

    /// Where a hand with nothing to do is, and how much, as it rests at `on`:
    /// the same, or on the ground, where it would hang into that as its body
    /// gets low.
    pub(super) fn off_the_ground(
        &self,
        arm: usize,
        on: Option<(P, f64)>,
        body: &Body,
        low: &Low,
        t: f64,
    ) -> Option<(P, f64)> {
        if low.down <= 0.0 {
            return on;
        }
        let long = self.parts.arm;
        let hips = add(self.parts.hip, low.by);
        let hangs = self.hangs_at(arm, body, t)?;
        let (to, much) = on.unwrap_or((hangs, 0.0));
        let mut at = add(hips, turned(sub(mid(hangs, to, much), hips), -low.lies));
        let (up, near) = (self.under_its_hands(low) - 0.06 * long - at[1], 0.12 * long);
        at[1] -= 0.5 * ((up * up + near * near).sqrt() - up);
        let at = add(hips, turned(sub(at, hips), low.lies));
        let down = smooth(low.down / 0.4);
        Some((mid(to, at, down), much + (1.0 - much) * down))
    }

    /// 0..1, how much the way of a hand goes into the ground: down there, and lower
    /// than it begins and ends. `from`: its shoulder; `way`: where it is, 0..1 of
    /// the way.
    pub(super) fn digs(&self, from: P, way: impl Fn(f64) -> P, t: f64) -> f64 {
        let low = self.low(t);
        let hips = add(self.parts.hip, low.by);
        let down = |p: P| match low.lies == 0.0 {
            true => p[1],
            false => add(hips, turned(sub(p, hips), -low.lies))[1],
        };
        let long = self.parts.arm.max(1e-9);
        let ground = low.ground - 0.1 * long;
        // (Who only bends down is up again by when its hand would be that low.)
        let lower = smooth(low.by[1] / (0.3 * self.parts.leg.max(1e-9)));
        if lower == 0.0 || down(from) + 1.5 * long < ground {
            return 0.0;
        }
        let ends = [0.0, 1.0].map(|w| down(way(w)));
        let lowest = (1..8)
            .map(|k| down(way(f64::from(k) / 8.0)))
            .fold(f64::NEG_INFINITY, f64::max);
        lower * smooth((lowest - ends[0].max(ends[1]).max(ground)) / (0.3 * long))
    }

    /// Where the hand of an arm is, as that is posed: before anything brings
    /// it somewhere.
    pub(super) fn hangs_at(&self, arm: usize, body: &Body, t: f64) -> Option<P> {
        let (fore, palm) = self.grasps(arm, &body.turn, t)?;
        let (joint, turn) = self.joint(fore, body, 0.0, [0.0; 2]);
        let mut d = sub(palm, self.bones[fore].pivot);
        // (One that points toward us looks shorter.)
        if self.slope != 0.0 {
            d[1] *= body.short[fore];
        }
        Some(add(joint, turned(d, turn)))
    }

    /// The height of the ground its hands are over, own px: seen from the
    /// front, further back as it sits, that is higher in the picture.
    fn under_its_hands(&self, low: &Low) -> f64 {
        low.ground + self.slope * low.by[0]
    }

    /// A hand with something long hanging from it (a garland; a grown-up's bag,
    /// a child's hand) is as high as that is: its elbow bends just so far that
    /// the end of that is on the ground, not in it. It goes no higher than its
    /// shoulder: what is longer still trails.
    pub(super) fn lifts(&self, t: f64, body: &mut Body) {
        for (side, arm) in self.parts.arms.iter().enumerate() {
            let has = self.hangs[side].as_ref().and_then(|p| p.eval(t));
            match (arm, has.as_deref()) {
                (Some(arm), Some([_, long, _, walks])) if *long > 0.0 && *walks > 0.0 => {
                    self.sets_down(side, *arm, *long, t, body);
                }
                (Some(arm), Some([down, long, beyond, _])) if *long > 0.0 => {
                    self.lowered(side, *arm, [*down, *long, *beyond], t, body);
                }
                (Some(arm), Some([long, ..])) if *long > 0.0 => self.lifted(side, *arm, *long, t, body),
                _ => {}
            }
        }
    }

    /// Where the hand of an arm is with nothing else to do, and how much that
    /// counts: none when that brings what it has somewhere, or lies.
    fn at_rest(&self, side: usize, arm: usize, low: &Low, t: f64, body: &Body) -> Option<(P, f64)> {
        let had = self.held[side].as_ref().and_then(|p| p.eval(t)?.first().copied());
        let free = had.unwrap_or(1.0).clamp(0.0, 1.0)
            * (1.0 - body.aims[arm].map_or(0.0, |a| a.much))
            * (1.0 - smooth(low.lies.abs() / 0.5));
        let hand = self.hangs_at(arm, body, t).filter(|_| free > 0.0)?;
        Some((body.rests[arm].map_or(hand, |e| mid(hand, e.to, e.much)), free))
    }

    /// Brings that hand to `to`, `much` of the way from where it rests.
    fn rests_at(&self, arm: usize, to: P, much: f64, body: &mut Body) {
        let was = body.rests[arm];
        let rests = was.map_or(0.0, |e| e.much);
        let all = much + (1.0 - much) * rests;
        let from = was.map_or(to, |e| e.to);
        body.rests[arm] = Some(End {
            to: mid(from, to, much / all),
            much: all,
            pitch: was.and_then(|e| e.pitch),
        });
    }

    /// A stick slips through the hand that has it to stand on the ground, but
    /// not out of it: the hand goes down with the end of one it has by that (a
    /// spade), however its arm is posed.
    fn lowered(&self, side: usize, arm: usize, [down, long, beyond]: [f64; 3], t: f64, body: &mut Body) {
        let low = self.low(t);
        let Some((hand, free)) = self.at_rest(side, arm, &low, t, body) else {
            return;
        };
        let gap = self.under_its_hands(&low) - hand[1] - down;
        let by = used::slips(gap, down, long) - beyond * (down / long).max(0.0);
        if by > 0.0 {
            self.rests_at(arm, [hand[0], hand[1] + by], free, body);
        }
    }

    /// How it walks with a stick in the hand of that side: how far ahead of its
    /// hand the foot of that is, and how far off the ground (own px). It goes
    /// with the foot of the other side: it is set down with that, stays there
    /// as the body goes past, and is lifted and swung ahead with it. Its hand
    /// goes some of the way.
    pub fn strides(&self, side: usize, t: f64) -> Option<[f64; 2]> {
        let [x, up] = self.steps_with(side, t)?;
        Some([(1.0 - HAND_GOES) * x, up])
    }

    /// Degrees that stick leans, about: over its foot, from a hand at the height of
    /// its waist.
    pub fn leans_with(&self, side: usize, t: f64) -> f64 {
        let x = self.strides(side, t).map_or(0.0, |[x, _]| x);
        -x.atan2(0.55 * self.tall()).to_degrees()
    }

    /// The same of how far that foot is ahead of where it is as it stands.
    fn steps_with(&self, side: usize, t: f64) -> Option<[f64; 2]> {
        if self.slope != 0.0 || self.is_deep() || self.legs > 2 {
            return None;
        }
        let other = if side == 0 { Leg::Far } else { Leg::Near };
        let leg = (self.parts.legs.iter()).position(|b| self.bones[*b].leg == Some(other))?;
        let plan = self.plan(t)?;
        let foot = plan.foot(leg, t, self.went(t, &plan));
        // (Who runs carries it.)
        let walks = plan.by(t, |g| if g == Gait::Walk { 1.0 } else { 0.0 });
        let runs = plan.by(t, |g| if g == Gait::Run { 1.0 } else { 0.0 }) * smooth(plan.vigor(t) / 0.3);
        let up = self.tall() * (STICK_UP * foot.arc * walks + CARRIED_UP * runs);
        Some([foot.x * walks, up])
    }

    /// A stick it walks with is in its hand where that has it by its grip, or a
    /// little over its elbow, and takes the hand along as it is set down and
    /// swung ahead ([`Rig::strides`]).
    fn sets_down(&self, side: usize, arm: usize, long: f64, t: f64, body: &mut Body) {
        let low = self.low(t);
        let Some((hand, free)) = self.at_rest(side, arm, &low, t, body) else {
            return;
        };
        let [x, up] = self.steps_with(side, t).unwrap_or_default();
        let ground = self.under_its_hands(&low);
        let shoulder = self.joint(arm, body, 0.0, [0.0; 2]).0;
        let high = long.min(ground - shoulder[1] - 0.4 * self.parts.arm).max(0.0);
        let aside = (1.0 - HAND_GOES) * x;
        let to = [
            hand[0] + HAND_GOES * x,
            ground - up - (high * high - aside * aside).max(0.0).sqrt(),
        ];
        self.rests_at(arm, to, free * (1.0 - smooth(low.down / 0.3)), body);
    }

    fn lifted(&self, side: usize, arm: usize, long: f64, t: f64, body: &mut Body) {
        let low = self.low(t);
        // Where it is without that.
        let Some((hand, free)) = self.at_rest(side, arm, &low, t, body) else {
            return;
        };
        let ground = self.under_its_hands(&low);
        let (up, own) = (ground - hand[1] - long, self.parts.arm.max(1e-9));
        let much = free * (1.0 - smooth(up / (0.1 * own)));
        if much <= 0.0 {
            return;
        }
        // (Its forearm goes ahead as it comes up, more slowly at first, as far
        // as one held out at the height of its shoulder.)
        let shoulder = self.joint(arm, body, 0.0, [0.0; 2]).0;
        let high = (hand[1] - shoulder[1]).max(0.0);
        let by = (-up).clamp(0.0, high);
        let s = by / high.max(1e-9);
        let most = 0.72 * own;
        let ahead = most * s / (s + 0.08) * (s * (2.0 - s)).sqrt();
        // (Toward us, or away, that is up.)
        let ahead = if self.slope == 0.0 { ahead } else { 0.0 };
        let there = smooth((hand[0] - shoulder[0]) / most);
        let to = [hand[0] + ahead * (1.0 - there), hand[1] - by];
        // (As much as it is there, from where it rests.)
        self.rests_at(arm, to, much, body);
    }

    /// Where a leg is once it is low, by its place among them: 0 is the far
    /// one, its top at `hip`. `place`: where what it sits on has one for its
    /// foot. `turn`: how each joint is posed.
    fn leg_low(
        &self,
        way: Way,
        (b, k): (usize, usize),
        low: &Low,
        stand: Stand,
        place: Option<P>,
        (turn, dangles): (&[f64], f64),
    ) -> Folded {
        let (thigh, shin) = self.leg_bones(b).unwrap_or((1.0, 1.0));
        let top = turned(sub(self.bones[b].pivot, self.parts.hip), -low.lies);
        let hip = add(add(self.parts.hip, low.by), top);
        let far = k == 0;
        let on = low.ground;
        let (high, ankle) = (on - hip[1], self.parts.ankle);
        if self.is_deep()
            && let Some((to, pitch, short)) = self.folds_toward_us(way, far, on, hip)
        {
            return Folded {
                to,
                moves: 1.0,
                pitch,
                short,
            };
        }
        // A leg folded on the ground: its knee so high, its end behind that.
        let folded = |knee: f64, end: f64, short: [f64; 2], pitch: f64| {
            let (thigh, shin) = (thigh * short[0], shin * short[1]);
            let x = hip[0] + side_of(thigh, high - knee) - side_of(shin, knee - end);
            Folded {
                to: [x, on - end],
                moves: 1.0,
                pitch: pitch.to_radians(),
                short,
            }
        };
        let straight = |much: f64, end: f64, pitch: f64| {
            let long = much.abs() * (thigh + shin);
            Folded {
                to: [hip[0] + much.signum() * side_of(long, high - end), on - end],
                moves: 1.0,
                pitch: pitch.to_radians(),
                short: [1.0; 2],
            }
        };
        // (On its heel.)
        let heel = (1.4 * ankle).max(0.1 * thigh);
        match way {
            Way::Seat => {
                let stand = Stand {
                    to: [stand.to[0], stand.to[1] + on],
                    ..stand
                };
                let (to, moves, knee) = self.footing(b, hip, stand);
                // (One that hangs swings as its lower bones are turned.)
                let low = self.child[b];
                let of = |b: Option<usize>| b.filter(|_| knee.is_some()).map_or(0.0, |b| turn[b]);
                let foot = of(low.and_then(|l| self.child[l]));
                let swings = of(low) + knee.map_or(0.0, |_| dangles);
                let to = knee.map_or(to, |knee| add(knee, turned(sub(to, knee), swings)));
                let to = mid(stand.to, to, moves);
                // (If it gets there, or all but: a foot halfway to it is in the
                // air.)
                let rest = place.map(|p| [p[0], p[1] - ankle]);
                let gets = rest.map_or(0.0, |p| {
                    1.0 - smooth((length(sub(p, hip)) / (thigh + shin) - 1.05) / 0.04)
                });
                // (Off the ground as far as its toes have room there.)
                let toe = self.sole(b).map_or(0.0, |s| s.0).max(1e-9);
                let room = ((stand.to[1] - to[1]) / toe).clamp(0.0, 1.0);
                let droops = (0.9 * room).asin().min(DROOPS[k.min(1)]);
                Folded {
                    to: mid(to, rest.unwrap_or(to), gets),
                    moves: moves.max(gets),
                    pitch: (droops + swings + foot) * (1.0 - gets),
                    short: [1.0; 2],
                }
            }
            Way::Crossed if far => folded(0.44 * thigh, ankle.max(0.12 * thigh), [0.88, 0.62], 6.0),
            Way::Crossed => folded(0.36 * thigh, FOOT * thigh, [0.92, 0.7], 165.0),
            Way::Heels | Way::Knees => folded(KNEE * thigh, FOOT * thigh, [1.0; 2], 172.0),
            Way::Knee if far => folded(KNEE * thigh, (0.5 * thigh).min(0.6 * shin), [1.0; 2], 72.0),
            Way::Knee => Folded {
                to: [hip[0] + 0.97 * side_of(thigh, high - shin - ankle), on - ankle],
                moves: 1.0,
                pitch: 0.0,
                short: [1.0; 2],
            },
            Way::Squat => Folded {
                to: [stand.to[0] + place.map_or(0.0, |p| p[0]), stand.to[1] + on],
                moves: 1.0,
                pitch: stand.pitch,
                // (Its knees go to the side.)
                short: if self.is_deep() { [0.925, 0.96] } else { [1.0; 2] },
            },
            Way::Ahead => straight(if far { 0.965 } else { 0.985 }, heel, if far { -60.0 } else { -68.0 }),
            Way::Back => straight(if far { 0.985 } else { 0.992 }, heel, if far { -58.0 } else { -66.0 }),
            // (Its knees on the ground, behind it as far as it is low.)
            Way::Front => {
                let flat = (low.lies.abs() / FRAC_PI_2).min(1.0);
                let leg = folded(KNEE * thigh, FOOT * thigh, [1.0; 2], 172.0 - 20.0 * flat);
                let behind = 2.0 * side_of(thigh, high - KNEE * thigh);
                Folded {
                    to: [leg.to[0] - behind, leg.to[1]],
                    ..leg
                }
            }
        }
    }

    /// How high a leg's end is at least, with its foot turned by `a`: its toes
    /// or its heel don't go into the ground.
    fn toes(&self, b: usize, a: f64) -> f64 {
        let ankle = self.parts.ankle;
        let (toe, heel) = self.sole(b).unwrap_or((0.0, 0.0));
        let (sin, cos) = a.sin_cos();
        (0.8 * toe * sin).max(-heel * sin) + ankle * cos
    }

    /// Where a leg's end is on its way from one way it is low to another: its
    /// knee and hip turn from how the one has them to how the other does (its
    /// end may pass its hip on a straight line), and it stays off the ground.
    fn folds(&self, b: usize, from: (&Low, &Folded), to: (&Low, &Folded), now: &Low, x: f64) -> P {
        let (thigh, shin) = self.leg_bones(b).unwrap_or((1.0, 1.0));
        let bend = self.bones[b].bend.unwrap_or(1.0);
        let top = |low: &Low| {
            let of = sub(self.bones[b].pivot, self.parts.hip);
            add(add(self.parts.hip, low.by), turned(of, -low.lies))
        };
        let of = |(low, leg): (&Low, &Folded)| {
            let [a, b] = leg.short;
            let (_, upper, lower) = two_bones(top(low), leg.to, thigh * a, shin * b, bend);
            // (Legs go down, ahead or behind: never round over the head.)
            let upper = (upper + 2.0).rem_euclid(TAU) - 2.0;
            let fold = (bend * (lower - upper) + 1.0).rem_euclid(TAU) - 1.0;
            [upper, fold, thigh * a, shin * b, low.ground - leg.to[1]]
        };
        let (a, b) = (of(from), of(to));
        let [upper, fold, thigh, shin, high] = std::array::from_fn(|k| a[k] + (b[k] - a[k]) * x);
        let lower = upper + bend * fold;
        let end = [
            thigh * upper.cos() + shin * lower.cos(),
            thigh * upper.sin() + shin * lower.sin(),
        ];
        let end = add(top(now), end);
        [end[0], end[1].min(now.ground - high)]
    }

    /// Where a leg's end is once it sits on a seat with the leg's top at
    /// `hip`, how far that is from where it stands, and, where it hangs, its
    /// knee.
    fn footing(&self, b: usize, hip: P, stand: Stand) -> (P, f64, Option<P>) {
        let (thigh, shin) = self.leg_bones(b).unwrap_or((1.0, 1.0));
        // Under its knee; on a low seat, further out.
        let high = stand.to[1] - hip[1];
        // On a seat so high that its thighs would slope down more than this
        // to get its feet to the ground, they stay on the seat and its feet
        // hang under its knees: it doesn't stand in a tall stool.
        let (cos, sin) = (PERCH.cos(), PERCH.sin());
        if high > shin + thigh * sin {
            let knee = add(hip, [thigh * cos, thigh * sin]);
            return (add(knee, [0.04 * shin, shin]), 1.0, Some(knee));
        }
        let out = (thigh * thigh - (high - shin) * (high - shin)).max(0.0).sqrt();
        let low = (1.0 - high / shin).clamp(0.0, 1.0);
        // (With its hips all but on the ground no nearer to them than this; and
        // where its knees would be up before its chest, they are further down.)
        let least = thigh * if self.is_deep() { 1.0 + 0.5 * low * low } else { 1.0 };
        let out = (out + 0.04 * shin + 0.42 * shin * low).max(least);
        let to = [hip[0] + out, stand.to[1]];
        // Feet that are about there stay.
        let far = (to[0] - stand.to[0]).abs() / self.parts.leg.max(1.0);
        (to, smooth((far - 0.1) / 0.12), None)
    }

    /// Has the body as low at `t` as what it does until `a` has it, which is
    /// the next of that: `was` is how the last left it. Its legs too.
    pub(super) fn gets_low(&self, a: &Act, t: f64, was: Low, body: &mut Body, stands: &[Option<Stand>]) -> Low {
        let Some(way) = a.way else { return was };
        let (there, back) = a.on_its_way(t, self.ends(a));
        if there <= 0.0 {
            return was;
        }
        let now = self.lowers(a, way, t, was);
        let first = Rig::first(way, was);
        // It gives a little as it lands.
        let sat = if first > 0.0 {
            a.at - (1.0 - first) * a.before
        } else {
            a.at
        };
        let land = (t - sat) / 0.32;
        let give = match a.at.is_finite() && !matches!(way, Way::Squat | Way::Front) {
            true => 0.02 * self.parts.leg * bump(land) * (1.0 - land.clamp(0.0, 1.0)) * (1.0 - was.held),
            false => 0.0,
        };
        body.whole = add(body.whole, [now.by[0] - was.by[0], now.by[1] - was.by[1] + give]);
        body.held_up = (body.held_up + now.held - was.held).clamp(0.0, 1.0);
        // It leans forward to sit down, and before it gets up.
        let mut lean = now.lean - was.lean;
        let much = way.leans();
        if a.at.is_finite() && much > 0.0 {
            let b = sat - (a.at - a.before);
            let s = sat - b;
            let down = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.56 * b, 30.0, Both),
                    (sat, 9.0, Out),
                    (sat + 0.28, -3.0, Both),
                    (sat + 0.7, 0.0, Both),
                ],
            );
            lean += down * much * (1.0 - was.held);
        }
        let until = self.ends(a);
        if until.is_finite() {
            let late = if way.lies() { 0.4 * a.after } else { 0.0 };
            let (s, b) = (until + late, a.after - late);
            let up = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.36 * b, 36.0, Both),
                    (s + 0.74 * b, 16.0, Both),
                    (s + b, 0.0, Both),
                ],
            );
            lean += up * much;
        }
        self.leans(body, lean, 0.6, 0.75);
        // Its legs, once it is there: the whole of it as low as `a` has it.
        // (On its front, with its knees where they are on the way there.)
        let goal = match way {
            Way::Front => now,
            _ => self.goal(a, way, t),
        };
        let squats = a.to.as_ref().filter(|_| way == Way::Squat);
        for (k, &b) in self.parts.legs.iter().enumerate() {
            let Some(stand) = stands[b] else { continue };
            // (The far one first.)
            let k = match self.bones[b].leg {
                Some(Leg::Far) => 0,
                Some(Leg::Near) => 1,
                _ => k,
            };
            let rest = a.feet[1 - k.min(1)].as_ref();
            let place = rest.or(squats).and_then(|p| self.upright_at(p, t));
            let faces = rest.and_then(|_| self.faces_back(a, t));
            let place = place.map(|p| faces.map_or(p, |seat| [2.0 * seat - p[0], p[1]]));
            let [much, fast, later] = DANGLES;
            let dangles = self.num("dangle", t, 0.0) * much * (fast * t + later * k as f64).sin();
            let leg = self.leg_low(way, (b, k), &goal, stand, place, (&body.turn, dangles));
            let [(goes, long), (comes, short)] = way.steps(k, first);
            // (Down already, its legs go as its hips do.)
            let (goes, long) = (
                goes + (0.15 + 0.1 * k as f64 - goes) * was.held,
                long + (0.6 - long) * was.held,
            );
            let (out, high) = step((there - goes) / long);
            let (home, high2) = step((back - comes) / short);
            let bones = [b, self.child[b].unwrap_or(b)];
            let last = body.ends[b];
            let from = Folded {
                to: last.map_or(stand.to, |e| e.to),
                moves: 0.0,
                pitch: last.and_then(|e| e.pitch).unwrap_or(stand.pitch),
                short: bones.map(|b| body.short[b]),
            };
            // (Down already, it slides them, and folds them on the way.)
            let moves = leg.moves * (1.0 - was.held);
            let up = 0.06 * self.parts.leg * (moves * high + leg.moves * high2);
            let mut to = mid(from.to, leg.to, out);
            if was.held > 0.0 && last.is_some() {
                to = mid(to, self.folds(b, (&was, &from), (&goal, &leg), &now, out), was.held);
            }
            let of = |a: f64, b: f64, w: f64| a + (b - a) * w;
            let pitch = match way {
                // (On its way to a seat a foot is flat.)
                Way::Seat if last.is_none() => leg.pitch * out * (1.0 - home),
                _ => of(of(from.pitch, leg.pitch, out), stand.pitch, home),
            };
            // (From the ground, only as it stands: its feet go in no floor.)
            let left = if way == Way::Seat { 0.15 } else { 0.03 };
            let much = smooth(there / 0.12).max(last.map_or(0.0, |e| e.much));
            let much = much * (1.0 - smooth((back - 1.0 + left) / left));
            let mut to = sub(mid(to, stand.to, home), [0.0, up]);
            if way != Way::Seat {
                let high = now.ground - self.parts.hip[1] - now.by[1];
                to[1] = to[1].min(now.ground - self.toes(b, pitch).min(0.6 * high));
            }
            body.ends[b] = (much > 0.0).then_some(End {
                to,
                much,
                pitch: Some(pitch),
            });
            for (k, bone) in bones.into_iter().enumerate() {
                body.short[bone] = of(of(from.short[k], leg.short[k], out), 1.0, home);
            }
        }
        now
    }

    /// All that has it low at `t`, on a body that does nothing else.
    pub(super) fn all_low(&self, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        self.lows()
            .fold(Low::default(), |was, (a, _)| self.gets_low(a, t, was, body, stands));
    }
}

#[cfg(test)]
mod tests {
    use super::super::acts::tests::{does, feet, flows, jumps, near};
    use super::super::tests::{close, person, spot};
    use super::*;

    /// All ways to be low but on a seat.
    const LOW: [&str; 8] = [
        r#""do":"sit","how":"floor""#,
        r#""do":"sit","how":"heels""#,
        r#""do":"sit","how":"out""#,
        r#""do":"kneel""#,
        r#""do":"kneel","how":"one""#,
        r#""do":"squat""#,
        r#""do":"lie""#,
        r#""do":"lie","how":"front""#,
    ];

    fn hip(r: &Rig, t: f64) -> P {
        spot(r, "hips", [0.0, -100.0], t)
    }

    fn knee(r: &Rig, t: f64) -> P {
        spot(r, "shin_n", [0.0, -50.0], t)
    }

    #[test]
    fn it_gets_down_on_the_ground_and_up_again() {
        for (k, act) in LOW.iter().enumerate() {
            for gait in ["none", "idle"] {
                let r = does(
                    &format!(r#""gait":"{gait}","position":[500,800]"#),
                    &format!(r#"{{{act},"at":3,"until":5}}"#),
                );
                close(hip(&r, 0.5), [500.0, 700.0], 0.2);
                close(hip(&r, 7.5), [500.0, 700.0], 0.2);
                for t in [3.0, 4.0, 4.9] {
                    let low = hip(&r, t)[1];
                    // On its knees it is as high as a thigh.
                    let high = if act.contains("kneel") {
                        740.0..745.0
                    } else {
                        760.0..792.0
                    };
                    assert!(high.contains(&low), "{act}: {low}");
                }
                // Nothing of it is ever in the ground, no knee, no foot, no
                // hand.
                for t in (0..80).map(|k| 0.1 * k as f64) {
                    let all = feet(&r, t).into_iter().chain([knee(&r, t), near(&r, t)]);
                    for (k, p) in all.enumerate() {
                        assert!(p[1] < 801.0, "{act} at {t}, {k}: {p:?}");
                    }
                }
                for t in [0.9, 7.2] {
                    for foot in feet(&r, t) {
                        close(foot, [500.0, 800.0], 0.4);
                    }
                }
                flows(&r, 0.6, 7.6, 2.8);
                assert_eq!(jumps(&r, 0.6, 7.6), Vec::new(), "{act} {k}");
            }
        }
    }

    /// From the start it is so, and nothing of it settles.
    #[test]
    fn low_from_the_start_it_is_still() {
        for act in LOW {
            let r = does("", &format!("{{{act}}}"));
            let (a, b) = (r.at(0.0), r.at(3.0));
            let off = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(off < 1e-9, "{act}: {off}");
        }
    }

    #[test]
    fn it_lies_with_its_head_behind_it_and_reaches_and_looks_from_there() {
        for (flip, s) in [(false, 1.0), (true, -1.0)] {
            let r = does(
                &format!(
                    r#""flip":{flip},"position":[500,800],"reach_arm":[{},700]"#,
                    500.0 - s * 40.0
                ),
                r#"{"do":"lie","to":[520,740]}"#,
            );
            let head = spot(&r, "head", [0.0, -170.0], 1.0);
            close(head, [520.0 - s * 70.0, 720.0], 0.5);
            let [far, near_foot] = feet(&r, 1.0);
            for foot in [far, near_foot] {
                assert!(
                    s * (foot[0] - 520.0) > 96.0 && (730.0..740.0).contains(&foot[1]),
                    "{foot:?}"
                );
            }
            close(near(&r, 1.0), [500.0 - s * 40.0, 700.0], 0.5);
        }
        // Its back up from flat, its legs still are.
        let r = does("", r#"{"do":"lie","turn":40}"#);
        let head = sub(spot(&r, "head", [0.0, -170.0], 1.0), hip(&r, 1.0));
        close(
            head,
            [-70.0 * 50f64.to_radians().sin(), -70.0 * 50f64.to_radians().cos()],
            0.5,
        );
        assert!(feet(&r, 1.0)[1][1] > -8.0);
        // On its front, the head is where it faces, and its knees where it
        // got on them.
        let r = does("", r#"{"do":"lie","how":"front"}"#);
        let head = spot(&r, "head", [0.0, -170.0], 1.0);
        close(head, [115.0, -20.0], 0.5);
        assert!(knee(&r, 1.0)[0].abs() < 5.0 && knee(&r, 1.0)[1] < -5.0);
        assert!(feet(&r, 1.0).iter().all(|f| (-56.0..-48.0).contains(&f[0])));
    }

    /// On its back the far arm lies along it, all but straight however long
    /// its hand is, its wrist a little up from the ground, and the near hand
    /// turns to be flat on the belly.
    #[test]
    fn on_its_back_no_elbow_is_in_the_ground_and_a_hand_is_flat_on_the_belly() {
        for long in [6.0, 18.0] {
            let tip = -90.0 + long;
            let hand = |id: &str, on: &str| {
                format!(r#"{{"id":"{id}","parent":"{on}","pivot":[0,-90],"tip":[0,{tip}],"source":"a"}}"#)
            };
            let hands = [hand("hand_n", "fore"), hand("hand_f", "fore_f")].join(",");
            let r = does("", &format!(r#"{hands},{{"do":"lie"}}"#));
            let shoulder = spot(&r, "arm_f", [0.0, -150.0], 1.0);
            let elbow = spot(&r, "fore_f", [0.0, -120.0], 1.0);
            let palm = spot(&r, "hand_f", [0.0, tip], 1.0);
            let level = (shoulder[1] + palm[1]) / 2.0;
            assert!((elbow[1] - level).abs() < 5.0, "{shoulder:?} {elbow:?} {palm:?}");
            assert!(
                elbow[1] < shoulder[1] && palm[1] < elbow[1],
                "{shoulder:?} {elbow:?} {palm:?}"
            );
            assert!(palm[0] - shoulder[0] > 0.97 * (60.0 + long), "{palm:?}");
            // (As flat as a wrist lets it: along the body, toward its feet.)
            let way = sub(
                spot(&r, "hand_n", [0.0, -80.0], 1.0),
                spot(&r, "hand_n", [0.0, -90.0], 1.0),
            );
            assert!(way[0] > 6.0, "{way:?}");
        }
    }

    /// One low thing after another, it doesn't get up in between: the last
    /// needs no end.
    #[test]
    fn it_goes_from_one_low_way_to_the_next() {
        for a in LOW {
            for b in LOW.into_iter().chain([r#""do":"sit","to":[-24,-50]"#]) {
                let r = does("", &format!(r#"{{{a}}},{{{b},"at":3}}"#));
                let only = does("", &format!("{{{b}}}"));
                let off = |t: f64| {
                    let (x, y) = (r.at(t), only.at(t));
                    x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
                };
                assert!(off(6.0) < 1e-6, "{a}, {b}: {}", off(6.0));
                let highest = (0..60).map(|k| hip(&r, 0.1 * k as f64)[1]).fold(f64::MAX, f64::min);
                assert!(highest > -85.0, "{a}, {b}: it got up to {highest}");
                assert_eq!(jumps(&r, 0.2, 5.0), Vec::new(), "{a}, {b}");
            }
        }
    }

    /// Hands and feet go where a seat has places for them, if they get there.
    #[test]
    fn it_rests_its_hands_and_feet_where_a_seat_has_places() {
        let sits = |places: &str, more: &str| {
            let params = format!(r#""do_to_s":[-30,-60]{places}"#);
            does(
                &params,
                &format!(r#"{{"id":"s","do":"sit","to":"x.seat","at":2,"until":4}}{more}"#),
            )
        };
        let places = r#","do_to_s/hand_near":[8,-92],"do_to_s/hand_far":[90,-92],
            "do_to_s/foot_near":[22,-20],"do_to_s/foot_far":[120,-20]"#;
        let (r, plain) = (sits(places, ""), sits("", ""));
        for t in [2.8, 3.9] {
            close(near(&r, t), [8.0, -92.0], 0.5);
            let [far, near_foot] = feet(&r, t);
            close(near_foot, [22.0, -20.0], 0.5);
            // (Too far: as without.)
            close(far, feet(&plain, t)[0], 1e-9);
            assert!(spot(&r, "fore_f", [0.0, -90.0], t)[0] < 20.0);
        }
        for t in [0.5, 5.5] {
            close(near(&r, t), near(&plain, t), 1e-9);
        }
        flows(&r, 0.6, 5.6, 2.8);
        assert_eq!(jumps(&r, 0.6, 5.6), Vec::new());
        // A bench has them for who faces the other way, too: there they are as
        // far ahead of it.
        let back = r#","do_to_s/hand_near":[-68,-92],"do_to_s/foot_near":[-82,-20],"do_to_s/foot_far":[-90,-20]"#;
        let (back, ahead) = (sits(back, ""), sits(places, ""));
        close(near(&back, 3.0), near(&ahead, 3.0), 0.5);
        close(feet(&back, 3.0)[1], [22.0, -20.0], 0.5);
        // (Behind who sits there, with its feet ahead: the tiller of a boat.)
        let tiller = r#","do_to_s/hand_near":[-50,-80],"do_to_s/foot_near":[22,-20]"#;
        close(near(&sits(tiller, ""), 3.0), [-50.0, -80.0], 0.5);
        // What stands nearer to us than it does has its feet lower, and there
        // is the ground for its skirts.
        let nearer = r#","do_to_s/foot_near":[22,30],"do_to_s/foot_far":[30,24]"#;
        let ground = |more: &str| sits(more, "").low(3.0).ground;
        assert_eq!([ground(nearer), ground(places), ground("")], [30.0, 0.0, 0.0]);
        // One a little too far for its leg is as near as that gets.
        let top = hip(&plain, 3.0);
        for (far, gets) in [(0.99, true), (1.04, true), (1.12, false)] {
            let at = add(top, [96.0 * far, 28.0 * far]);
            let r = sits(&format!(r#","do_to_s/foot_near":[{},{}]"#, at[0], at[1]), "");
            let foot = feet(&r, 3.0)[1];
            match gets {
                true => close(foot, at, 100.0 * (far - 0.985_f64).max(0.005)),
                false => close(foot, feet(&plain, 3.0)[1], 1e-9),
            }
        }
        // A hand that has something to do does that.
        let more = r#",{"do":"put_down","to":[40,-70],"at":3}"#;
        let (busy, plain) = (sits(places, more), sits("", more));
        close(near(&busy, 3.0), near(&plain, 3.0), 1.0);
    }

    /// Whoever is low takes things from the ground by them and puts them there: their
    /// hands go there and home over the ground, neither fast nor with elbows that leap,
    /// and one with nothing to do stays where it rests. So it is with an arm that is
    /// posed to hold what it takes or puts down, too, as that begins or ends while its
    /// hand is on its way.
    #[test]
    fn hands_of_who_is_low_go_over_the_ground() {
        let chair = r#""do":"sit","to":[-48,-50]"#;
        let low = LOW.into_iter().filter(|act| !act.contains("lie")).chain([chair]);
        let does_what = |act| ["pick_up", "put_down"].map(|what| (act, what));
        let places = [35, 65, 95].into_iter().flat_map(|x| [[x, 0], [x, -30]]);
        let all: Vec<_> = low.flat_map(does_what).collect();
        for ([x, y], (act, what)) in places.flat_map(|p| all.iter().map(move |a| (p, *a))) {
            // How far an elbow, a hand (px) and a forearm (degrees) go at most from one
            // picture to the next. (The free hand of who sits on the ground slides along a
            // leg as it leans over that.)
            let slides = act.contains("floor") || act.contains("heels");
            let most = if slides { [9.5, 11.5, 12.0] } else { [5.5, 5.2, 9.0] };
            for holds in [false, true] {
                let (from, to, was, is) = match what {
                    "pick_up" => (1.35, 1.65, 0, 1),
                    _ => (2.35, 2.65, 1, 0),
                };
                let turns = |deg: i32| format!(r#"{{"keys":[[{from},{}],[{to},{}]]}}"#, deg * was, deg * is);
                let posed = match holds {
                    true => format!(r#","turn_arm":{},"turn_fore":{}"#, turns(-20), turns(-70)),
                    false => String::new(),
                };
                let r = does(
                    &format!(r#""stretch":1.15,"rise":1,"elbows":"loose"{posed}"#),
                    &format!(r#"{{{act}}},{{"do":"{what}","at":2,"to":[{x},{y}]}}"#),
                );
                let arms = [["arm", "fore"], ["arm_f", "fore_f"]].map(|a| a.map(|id| r.bone(id).unwrap()));
                // (Where an elbow and a hand are from their shoulder, how low that hand
                // is, how its forearm is turned, and how long that is drawn.)
                let seen = |t: f64| {
                    let all = r.at(t);
                    arms.map(|arm| {
                        let [upper, fore] = arm.map(|k| &all[ROOT + PER_BONE * k..][..PER_BONE]);
                        let elbow = [fore[0] - upper[0], fore[1] - upper[1]];
                        let hand = add(elbow, turned([0.0, 30.0 * fore[4]], fore[2].to_radians()));
                        (elbow, hand, upper[1] + hand[1], fore[2].to_radians(), fore[4])
                    })
                };
                // (Bent down as far as it goes, how it holds a thing has its hand a little
                // in the ground.)
                let deep = if holds { 8.0 } else { 5.0 };
                let mut was = seen(1.0);
                for k in 61..240 {
                    let t = f64::from(k) / 60.0;
                    let now = seen(t);
                    for (a, b) in was.iter().zip(&now) {
                        let [elbow, hand] = [length(sub(a.0, b.0)), length(sub(a.1, b.1))];
                        let turns = toward(a.3, b.3).abs().to_degrees() * a.4.min(b.4).min(1.0);
                        assert!(
                            elbow < most[0] && hand < most[1] && turns < most[2] && b.2 < deep,
                            "{act} {what} {x},{y} {holds} at {t}: elbow {elbow}, hand {hand}, {turns} deg, low {}",
                            b.2
                        );
                    }
                    was = now;
                }
            }
        }
    }

    /// Who only bends down is up again by when its hand would be in the ground.
    #[test]
    fn a_way_through_the_ground_counts_for_who_is_low() {
        let takes = r#"{"do":"pick_up","at":2,"to":[60,0]}"#;
        let ways = [0.0, 40.0].map(|deep| move |w: f64| [40.0 + 20.0 * w, deep * (FRAC_PI_2 * 2.0 * w).sin()]);
        for (first, digs) in [("", 0.0), (r#"{"do":"squat"},"#, 1.0), (r#"{"do":"kneel"},"#, 1.0)] {
            let r = does("", &format!("{first}{takes}"));
            assert_eq!(ways.map(|way| r.digs([20.0, -50.0], way, 2.0)), [0.0, digs], "{first}");
        }
    }

    #[test]
    fn a_stick_slides_up_through_the_hand_of_who_sits_down() {
        let stick = |more: &str| {
            format!(r#"{{"id":"stick","parent":"fore","pivot":[0,-90],"tip":[0,0],"source":"a","stands":true{more}}}"#)
        };
        for (more, chair) in [("", true), (r#","hang":1"#, true), ("", false), (r#","hang":1"#, false)] {
            let act = if chair { r#""to":[-48,-50]"# } else { r#""how":"floor""# };
            let r = does("", &format!(r#"{},{{"do":"sit",{act},"at":3}}"#, stick(more)));
            let foot = |t: f64| spot(&r, "stick", [0.0; 2], t);
            // As drawn while it stands.
            close(foot(0.5), [0.0; 2], 0.5);
            for t in (0..60).map(|k| 0.1 * k as f64) {
                assert!(foot(t)[1] < 0.6, "{more} at {t}: {:?}", foot(t));
            }
            // With its hand that low one that hangs stands on the ground, and
            // is still in the hand.
            let (f, held) = (foot(5.0), near(&r, 5.0));
            if !more.is_empty() && !chair {
                assert!(f[1] > -0.6 && (f[0] - held[0]).abs() < 0.5, "{f:?} {held:?}");
            }
        }
    }

    /// As it sits, its far arm is the straighter one: the elbow of that doesn't
    /// stand out behind its back.
    #[test]
    fn its_far_elbow_stays_by_it_as_it_sits() {
        for how in ["floor", "heels"] {
            let r = does("", &format!(r#"{{"do":"sit","how":"{how}"}}"#));
            let elbow = |id: &str| spot(&r, id, [0.0, -120.0], 1.0)[0] - spot(&r, "arm", [0.0, -150.0], 1.0)[0];
            let (near, far) = (elbow("fore"), elbow("fore_f"));
            assert!(far > 0.0 && far > near, "{how}: {near} {far}");
        }
        // Nor as it leans over for something: that hand slides along its leg.
        for act in [
            r#""do":"sit","to":[-48,-50]"#,
            r#""do":"sit","how":"heels""#,
            r#""do":"sit","how":"out""#,
        ] {
            let r = does(
                r#""stretch":1.15,"rise":1,"elbows":"loose""#,
                &format!(r#"{{{act}}},{{"do":"put_down","at":2,"to":[65,0]}}"#),
            );
            // (How far it is behind the line from its hips to its shoulder.)
            let behind = |t: f64| {
                let parts = [("hips", -100.0), ("arm_f", -150.0), ("fore_f", -120.0)];
                let [hips, shoulder, elbow] = parts.map(|(id, y)| spot(&r, id, [0.0, y], t));
                let (back, arm) = (sub(shoulder, hips), sub(elbow, shoulder));
                (arm[0] * back[1] - arm[1] * back[0]) / length(back)
            };
            let most = (60..180)
                .map(|k| behind(f64::from(k) / 60.0))
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(most < behind(1.0) + 1.0, "{act}: {} {most}", behind(1.0));
        }
    }

    #[test]
    fn a_stick_that_ends_a_little_above_the_ground_stands_on_it() {
        let stick = |foot: f64, more: &str| {
            let r = does(
                "",
                &format!(
                    r#"{{"id":"stick","parent":"fore","pivot":[0,-90],"tip":[0,{foot}],"source":"a","stands":true}}{more}"#
                ),
            );
            spot(&r, "stick", [0.0, foot], 1.0)
        };
        close(stick(-20.0, ""), [0.0; 2], 0.6);
        close(stick(20.0, ""), [0.0; 2], 0.6);
        // (A flag, not one to stand on.)
        close(stick(-60.0, ""), [0.0, -60.0], 0.6);
    }

    #[test]
    fn a_sword_turns_up_behind_who_sits_on_the_ground() {
        let sword = r#"{"id":"sword","parent":"torso","pivot":[5,-110],"tip":[-30,-40],"hang":1,"source":"a"}"#;
        let r = does("", &format!(r#"{sword},{{"do":"sit","how":"floor","at":3}}"#));
        let end = |t: f64| spot(&r, "sword", [-30.0, -40.0], t);
        close(end(0.5), [-30.0, -40.0], 0.5);
        for t in (0..60).map(|k| 0.1 * k as f64) {
            assert!(end(t)[1] < 0.6, "at {t}: {:?}", end(t));
        }
        // Its end on the ground, further behind than it hung.
        let hilt = spot(&r, "sword", [5.0, -110.0], 5.0);
        assert!(
            end(5.0)[1] > -0.6 && end(5.0)[0] < hilt[0] - 60.0,
            "{hilt:?} {:?}",
            end(5.0)
        );
    }

    /// The hips' `tip` says how far under them it sits, all of it on the
    /// ground; a seat gives a little.
    #[test]
    fn it_sits_as_high_as_it_is_thick() {
        let high = |act: &str, tip: &str| {
            let mut n = person("");
            n.items
                .extend(serde_json::from_str::<Vec<Item>>(&format!("[{act}]")).unwrap());
            if !tip.is_empty() {
                let more = serde_json::from_str(tip).unwrap();
                n.items[0].params.insert("tip".into(), more);
            }
            let (rig, bad) = Rig::of(&n);
            assert!(bad.is_empty(), "{bad:?}");
            hip(&rig.unwrap(), 5.0)[1]
        };
        let (seat, floor) = (r#"{"do":"sit","to":[-48,-50]}"#, r#"{"do":"sit","how":"floor"}"#);
        for (act, thin, thick) in [(seat, -63.0, -68.0), (floor, -13.0, -23.0)] {
            assert!((high(act, "") - thin).abs() < 0.5, "{act}: {}", high(act, ""));
            let got = high(act, "[0,-77]");
            assert!((got - thick).abs() < 0.5, "{act}: {got}");
        }
    }

    #[test]
    fn cloth_moved_out_of_the_picture_meets_no_ground() {
        let skirt = r#"{"id":"skirt","parent":"hips","pivot":[0,-100],"tip":[0,-20],"drape":1,"source":"a"}"#;
        let cape = r#"{"id":"cape","parent":"torso","pivot":[0,-155],"tip":[0,-5],"hang":0.7,"source":"a"}"#;
        let floor = |cloth: &str, more: &str| {
            let r = does(more, &format!(r#"{cloth},{{"do":"sit","how":"floor","at":1}}"#));
            assert_eq!(r.draped().count(), 1);
            r.at(3.0)[ROOT + PER_BONE * r.bones().count()..][12]
        };
        for (cloth, put_away) in [(skirt, r#""move_skirt":[0,3000]"#), (cape, r#""move_cape":[0,3000]"#)] {
            assert!(floor(cloth, "").abs() < 200.0, "{}", floor(cloth, ""));
            assert_eq!(floor(cloth, put_away), 1e6);
        }
    }

    #[test]
    fn cloth_behind_a_low_figure_lies_on_the_ground() {
        let cape = r#"{"id":"cape","parent":"torso","pivot":[0,-155],"tip":[0,-5],"hang":0.7,"source":"a"}"#;
        let drape = |acts: &str, t: f64| {
            let r = does("", &format!("{cape},{acts}"));
            assert_eq!(r.draped().count(), 1);
            r.at(t)[ROOT + PER_BONE * r.bones().count()..][..PER_DRAPE].to_vec()
        };
        let act = r#"{"do":"sit","how":"floor","at":3}"#;
        // Standing it is as drawn; on the ground it goes down that far, and
        // then along it, behind.
        assert_eq!(drape(act, 0.5)[7], 0.0);
        let d = drape(act, 4.0);
        assert!((d[13], d[7]) == (1.0, 1.0) && (40.0..80.0).contains(&d[2]), "{d:?}");
        assert!((d[4] + FRAC_PI_2).abs() < 0.2, "{d:?}");
        // On a chair too.
        let chair = r#"{"do":"sit","to":[-48,-50],"at":3}"#;
        assert_eq!(drape(chair, 0.5)[7], 0.0);
        let d = drape(chair, 5.0);
        assert!((d[13], d[7]) == (1.0, 1.0) && (90.0..120.0).contains(&d[2]), "{d:?}");
        // There a short one hangs as it is drawn, but not on a low one.
        let short = cape.replace("-5]", "-50]");
        for (high, lies) in [(50, 0.0..0.01), (12, 0.9..1.01)] {
            let r = does("", &format!(r#"{short},{{"do":"sit","to":[-48,-{high}],"at":3}}"#));
            let d = &r.at(5.0)[ROOT + PER_BONE * r.bones().count()..][..PER_DRAPE];
            assert!(lies.contains(&d[7]), "{high}: {d:?}");
        }
        // One that ends above the knees is no tail at all.
        let shorter = cape.replace("-5]", "-75]");
        assert_eq!(does("", &format!("{shorter},{chair}")).draped().count(), 0);
    }

    /// Cloth over the legs falls straight down from the knees where the feet are
    /// drawn back under them, and goes with shins that it kneels on.
    #[test]
    fn cloth_falls_from_the_knees_over_feet_that_are_drawn_back() {
        let lap = r#"{"id":"lap","parent":"hips","pivot":[0,-105],"tip":[0,-30],"drape":1,"source":"a"}"#;
        let back = |params: &str, act: &str| {
            let r = does(params, &format!("{lap},{act}"));
            let shin = spot(&r, "foot_n", [0.0, 0.0], 5.0)[0] - spot(&r, "shin_n", [0.0, -50.0], 5.0)[0];
            (shin, r.at(5.0)[ROOT + PER_BONE * r.bones().count()..][6])
        };
        let sits = |x: f64| {
            let places = format!(r#""do_to_s":[-48,-60],"do_to_s/foot_near":[{x},0],"do_to_s/foot_far":[{x},0]"#);
            back(&places, r#"{"id":"s","do":"sit","to":"x.seat","at":1}"#)
        };
        let (shin, falls) = sits(-25.0);
        assert!(shin < -15.0 && falls.abs() < 0.02, "{shin} {falls}");
        let (shin, falls) = sits(20.0);
        assert!(shin > 15.0 && falls > 0.2, "{shin} {falls}");
        let (shin, falls) = back("", r#"{"do":"sit","how":"heels","at":1}"#);
        assert!(shin < -15.0 && falls < -0.5, "{shin} {falls}");
    }
}
