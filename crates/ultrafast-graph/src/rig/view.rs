//! A figure seen from the front, or from behind. It is drawn as it looks from
//! there. What it does is worked out on the same figure seen from the side,
//! for which forward is toward us (or away from us): its deep one, that sits,
//! kneels, stoops and steps as any figure does. This shows how that looks from
//! here: what is nearer to us is lower in the picture, a trunk that leans and
//! a thigh that points at us look shorter, a skirt goes with the knees. Only
//! what goes to the side is known here alone: how far apart its knees are,
//! where its hands are, and its elbows.

use super::acts::Does;
use super::arms::{self, Bent};
use super::body::{Bend, Body, End, mid};
use super::low::{Low, Way};
use super::*;
use crate::computed::{self, Computed, Shared};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// How a figure is seen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum View {
    Side,
    Front,
    Behind,
}

impl View {
    pub const NAMES: &'static [(&'static str, View)] =
        &[("side", View::Side), ("front", View::Front), ("behind", View::Behind)];

    /// How much lower in the picture what is ahead of it is, of how far ahead.
    pub fn slope(self) -> f64 {
        match self {
            View::Side => 0.0,
            View::Front => SLOPE,
            View::Behind => -SLOPE,
        }
    }
}

/// How much higher in the picture ground is that is further from us, of how
/// much further: we look down on it a little.
const SLOPE: f64 = 0.28;
/// The same of the trunk of a figure that leans away from us: with all of that
/// a bow would hardly show.
const AWAY: f64 = 0.16;
/// The least a bone looks, of its length.
const LEAST: f64 = 0.05;

/// Params of the figure from the side: own px it has come toward us (or gone
/// away) by where its place in the picture is, and how much of its way is to
/// the side.
pub(super) const COMES: &str = "comes";
const SIDEWAYS: &str = "comes_sideways";

/// Of a thigh's length: how far behind where it stands a seat is.
const BEHIND: f64 = 0.9;
/// Of an arm's length: how far before it a thing is that it takes, and how far
/// to the side its shoulders are.
pub(super) const BEFORE: f64 = 0.35;
const SHOULDERS: f64 = 0.37;
/// Of a leg's length, how far its hips go to the side of the foot it stands
/// on; how much nearer to one line its feet come down; and, of how far a knee
/// comes forward as it gives, how far it goes out.
const SWAY: f64 = 0.02;
const LINED: f64 = 0.4;
const GIVES: f64 = 0.22;
/// Degrees its arms swing at a brisk walk.
const SWINGS: f64 = 24.0;
/// An arm's length in hundredths of who it was measured on, and where an elbow
/// hangs best in those, out and down from its shoulder.
const ARM: f64 = 29.8;
const HANGS: P = [2.6, 14.2];

/// How far a leg goes out to its side (own px): its knee, its end; and how far
/// the toes of its foot are turned out there (radians).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Spread {
    pub knee: f64,
    pub end: f64,
    pub foot: f64,
}

impl Spread {
    pub fn to(self, o: Spread, w: f64) -> Spread {
        let of = |a: f64, b: f64| a + (b - a) * w;
        Spread {
            knee: of(self.knee, o.knee),
            end: of(self.end, o.end),
            foot: of(self.foot, o.foot),
        }
    }
}

/// What a figure seen so sits or lies on, for where it stands before that.
#[derive(Debug, Clone)]
pub(super) struct Begins {
    pub on: Option<Param>,
    /// The ground under that.
    pub under: Option<Param>,
    pub seat: bool,
    /// Own px it stands before a seat, as that looks, and how high one is that
    /// says nothing of the ground under it.
    pub ahead: f64,
    pub low: f64,
}

impl Begins {
    /// Where it stands at `t`, `size` big.
    pub fn at(&self, t: f64, size: f64) -> Option<P> {
        let place = |p: &Option<Param>| {
            let v = p.as_ref()?.eval(t)?;
            Some([*v.first()?, *v.get(1)?])
        };
        let (on, under) = (place(&self.on)?, place(&self.under).map(|p| p[1]));
        Some(match self.seat {
            true => [on[0], under.unwrap_or(on[1] + size * self.low) + size * self.ahead],
            false => [on[0], under.unwrap_or(on[1])],
        })
    }
}

/// Why a figure that is seen so doesn't do something.
pub(super) fn cannot(does: Does) -> Option<String> {
    let why = match does {
        Does::Turn => {
            "seen from the front or from behind it doesn't turn round: show the one that is drawn from the side then"
        }
        Does::Lie => {
            "seen from the front or from behind it doesn't lie down: show the one that is drawn from the side for that"
        }
        _ => return None,
    };
    let name = Does::NAMES.iter().find(|n| n.1 == does).map_or("", |n| n.0);
    Some(format!("`do: {name}`: {why}"))
}

/// A figure from the side that another is seen by.
pub(super) struct Deep {
    pub rig: Rig,
    /// Which bone of that each of these is.
    of: Vec<Option<usize>>,
    /// The bone that each of the others goes with, as long as that looks: a
    /// collar with the trunk, a sock with the foot.
    with: Vec<Option<usize>>,
}

impl Deep {
    /// That of `rig`, which `n` says; else what is wrong with it.
    pub fn of(rig: &Rig, n: &Node) -> Result<Deep, Vec<Wrong>> {
        if rig.parts.legs.len() != 2 {
            let why = "`view`: who is seen from the front or from behind has two legs: say which `leg` a bone is the top of (near, far)";
            return Err(vec![wrong("", why, true)]);
        }
        let (deep, bad) = Rig::made(&rig.its_side(n), rig.slope);
        let Some(deep) = deep else {
            return Err(bad.into_iter().filter(|w| w.error).collect());
        };
        let of: Vec<Option<usize>> = (rig.bones.iter())
            .map(|b| deep.bone(&b.id).filter(|_| b.slot.is_none()))
            .collect();
        let hips = rig.bones[rig.parts.legs[0]].parent;
        let limb = |b: usize| {
            let arm = |a: &usize| [Some(*a), rig.child[*a], rig.last(*a)].contains(&Some(b));
            rig.parts.arms.iter().flatten().any(arm)
        };
        let mut with: Vec<Option<usize>> = vec![None; of.len()];
        for &b in &rig.order {
            let bone = &rig.bones[b];
            let Some(p) = bone.parent.filter(|_| of[b].is_none() && bone.slot.is_none()) else {
                continue;
            };
            let stiff = bone.hang <= 0.0 && bone.drape <= 0.0;
            let own = of[p].is_some() && Some(p) != hips && Some(p) != rig.parts.head && !limb(p);
            with[b] = if own { Some(p) } else { with[p] }.filter(|_| stiff);
        }
        Ok(Deep { rig: deep, of, with })
    }
}

impl Deep {
    /// `sees`: with what it looks at.
    fn here(&self, t: f64, reach: bool, sees: bool) -> Here<'_> {
        let (body, _, bent) = self.rig.trunk(t, reach, sees);
        let how = How {
            ends: true,
            ..Default::default()
        };
        Here {
            deep: self,
            placed: self.rig.place(t, &body, how),
            body,
            bent,
            low: self.rig.low(t),
        }
    }
}

/// The figure from the side at a moment.
struct Here<'a> {
    deep: &'a Deep,
    body: Body,
    placed: Vec<Placed>,
    bent: Bend,
    low: Low,
}

impl Here<'_> {
    /// Where bone `b` of the one that is seen is on it.
    fn at(&self, b: usize) -> Option<&Placed> {
        self.placed.get(self.deep.of[b]?)
    }
}

/// How far ahead a foot of the figure from the side is.
fn foot_at(here: &Here, foot: usize) -> f64 {
    here.at(foot).map_or(0.0, |p| p.at[0])
}

/// How long a bone drawn from its joint to `own` looks, of its length, and how
/// far it is turned, to get from there to `to`. (It is drawn shorter along
/// itself: how far it goes aside of that stays.)
pub(super) fn look(own: P, to: P) -> (f64, f64) {
    look_least(own, to, LEAST)
}

fn look_least(own: P, to: P, least: f64) -> (f64, f64) {
    if own[1].abs() < 1e-9 {
        return (1.0, toward(angle(own), angle(to)));
    }
    let y = (to[0] * to[0] + to[1] * to[1] - own[0] * own[0]).max((least * own[1]).powi(2));
    let y = y.sqrt() * own[1].signum();
    (y / own[1], toward(angle([own[0], y]), angle(to)))
}

/// The same for a bone of an arm that something brings there, `much` of it
/// (0..1), and how far its start goes aside: one that looks short is drawn to
/// the side of that, under the end of the bone it is on, or it could not end
/// nearer to its joint than it goes aside of itself.
pub(super) fn look_aside(own: P, to: P, much: f64) -> (f64, f64, P) {
    let looks = (length(to) / length(own).max(1e-9)).min(1.0);
    let needs = (1.0 - 0.8 * length(to) / own[0].abs().max(1e-9)) / (1.0 - looks).max(1e-9);
    let much = (smooth((0.6 - looks) / 0.4) * smooth(much / 0.3)).max(needs.clamp(0.0, 1.0));
    let side = own[0] * (1.0 - much * (1.0 - looks));
    let (long, turn) = look_least([side, own[1]], to, LEAST * (1.0 - 0.8 * much));
    (long, turn, turned([side - own[0], 0.0], turn))
}

impl Rig {
    /// Whether it is the one from the side of a figure seen from the front or
    /// from behind: x of it is toward us, or away.
    pub(super) fn is_deep(&self) -> bool {
        self.slope != 0.0 && self.deep.is_none()
    }

    /// How low in the picture a place of the one from the side looks.
    fn seen_at(&self, p: P) -> f64 {
        p[1] + self.slope * p[0]
    }

    /// Whether a bone is the sole of a foot, which shows where we see that.
    pub(super) fn is_sole(&self, b: usize) -> bool {
        let of = self.bones[b].raised.filter(|_| self.deep.is_some());
        of.is_some_and(|foot| self.parts.legs.iter().any(|l| self.last(*l) == Some(foot)))
    }

    /// Whether, seen from behind, what it does has each hand before its body.
    pub(super) fn before_its_body(&self, t: f64, reach: bool, placed: &[Placed]) -> [bool; 2] {
        let mut out = [false; 2];
        let asks = |b: &Bone| matches!(b.shows, Some(Shows::Ahead | Shows::Aside));
        if self.slope >= 0.0 || self.deep.is_none() || !self.bones.iter().any(asks) {
            return out;
        }
        let body = self.told(t, reach, None);
        for (side, arm) in self.parts.arms.iter().enumerate() {
            let Some((arm, (low, _))) = arm.and_then(|a| Some((a, self.lower(a)?))) else {
                continue;
            };
            let much = [body.rests[arm], body.ends[arm]].map(|e| e.map_or(0.0, |e| e.much));
            // (Where its palm is.)
            let (hand, bone) = self.child[low].map_or((low, &self.bones[low]), |h| (h, &self.bones[h]));
            let is = &placed[hand];
            let palm = bone.tip.map_or([0.0; 2], |tip| sub(tip, bone.pivot));
            let palm = add(is.at, turned([palm[0] * is.scale[0], palm[1] * is.scale[1]], is.turn));
            let middle = self.parts.hip[0] + body.whole[0];
            let off = |p: P| (p[0] - middle) * self.out(arm);
            out[side] = much[0].max(much[1]) > 0.3 && off(palm) < 0.85 * off(placed[arm].at);
        }
        out
    }

    /// The side of the picture an arm or a leg is on: 1 right, -1 left.
    pub(super) fn out(&self, b: usize) -> f64 {
        if self.bones[b].pivot[0] < self.parts.hip[0] {
            -1.0
        } else {
            1.0
        }
    }

    /// The node that says the same figure from the side: its trunk, its head,
    /// its arms and legs, all in one line; what it does; the poses that lean.
    fn its_side(&self, n: &Node) -> Node {
        let p = &self.parts;
        let mut keeps = vec![false; self.bones.len()];
        let arms: Vec<usize> = p.arms.iter().flatten().copied().collect();
        for &top in p.legs.iter().chain(&arms) {
            let mut on = Some(top);
            while let Some(b) = on {
                keeps[b] = true;
                on = self.bones[b].parent;
            }
            for b in self.child[top].into_iter().chain(self.last(top)) {
                keeps[b] = true;
            }
        }
        if let Some(head) = p.head {
            keeps[head] = true;
        }
        let number = Param::Number;
        let says = |s: &str| Param::Text(s.to_string());
        let mut items = Vec::new();
        for (b, bone) in self.bones.iter().enumerate().filter(|(b, _)| keeps[*b]) {
            let mut params = BTreeMap::new();
            let mut holds = bone.parent;
            while let Some(k) = holds.filter(|k| !keeps[*k]) {
                holds = self.bones[k].parent;
            }
            if let Some(k) = holds {
                params.insert("parent".to_string(), says(&self.bones[k].id));
            }
            // (An arm hangs straight down, as long as it is.)
            let arm = arms
                .iter()
                .find(|a| [Some(**a), self.child[**a], self.last(**a)].contains(&Some(b)));
            let high = |of: P| match arm {
                Some(&a) => {
                    let (low, wrist) = self.lower(a).unwrap_or((a, of));
                    let joints = [self.bones[a].pivot, self.bones[low].pivot, wrist];
                    let mut down = joints[0][1];
                    for (k, joint) in joints.into_iter().enumerate() {
                        if length(sub(of, joint)) < 1e-9 {
                            return down;
                        }
                        let next = joints.get(k + 1).copied().unwrap_or(of);
                        down += length(sub(next, joint));
                    }
                    down
                }
                None => of[1],
            };
            params.insert("pivot".into(), Param::Vector(vec![0.0, high(bone.pivot)]));
            if let Some(tip) = bone.tip {
                params.insert("tip".into(), Param::Vector(vec![0.0, high(tip)]));
            }
            if let Some((name, _)) = Leg::NAMES.iter().find(|l| Some(l.1) == bone.leg) {
                params.insert("leg".into(), says(name));
            }
            if let Some(side) = p.arms.iter().position(|a| *a == Some(b)) {
                params.insert("arm".into(), says(["near", "far"][side]));
                let swings = if bone.swing == 0.0 { SWINGS } else { bone.swing };
                params.insert("swing".into(), number(swings));
            }
            if let Some(toe) = bone.toe {
                params.insert("toe".into(), number(toe));
            }
            params.insert("breath".into(), number(0.0));
            params.insert("looks".into(), says(if p.head == Some(b) { "head" } else { "no" }));
            items.push(Item {
                id: Some(bone.id.clone()),
                params,
                ..Default::default()
            });
        }
        // What only the one that is seen has: its bones' own turns, its face,
        // its poses, how its hands are kept.
        let own = [
            "view",
            "look",
            "look_amount",
            "breathe",
            "blink",
            "talk",
            "mouth",
            "layer",
            "elbow_near",
            "elbow_far",
            "wrist_near",
            "wrist_far",
        ];
        let reaches = |k: &str| {
            let of = |p: &str| {
                k.strip_prefix(p)
                    .is_some_and(|b| arms.iter().any(|a| self.bones[*a].id == b))
            };
            of("reach_mix_") || of("reach_")
        };
        let mine = |k: &str| {
            let begins = OF_BONES.iter().chain(&[LEVEL, self::super::HANGS, OF_POSES]);
            own.contains(&k) || !reaches(k) && begins.into_iter().any(|p| k.starts_with(p))
        };
        let given = n.params.iter().filter(|(k, _)| !mine(k));
        let mut params: BTreeMap<String, Param> = given.map(|(k, v)| (k.clone(), v.clone())).collect();
        for (k, pose) in self.poses.iter().enumerate() {
            if let (Some(leans), Some(weight)) = (&pose.leans, &pose.weight) {
                let name = format!("leans{k}");
                params.insert(format!("{OF_POSES}{name}"), weight.clone());
                items.push(Item {
                    params: [("pose".into(), Param::Text(name)), ("leans".into(), leans.clone())].into(),
                    ..Default::default()
                });
            }
        }
        // (Where it goes is in its place and its size: see `nears`.)
        let goes = |i: &Item| {
            let does = text(&i.params, "do").and_then(|s| Does::NAMES.iter().find(|n| n.0 == s));
            does.is_some_and(|n| matches!(n.1, Does::Go(_)))
        };
        for (k, i) in n.items.iter().enumerate().filter(|(_, i)| is_act(i) && !goes(i)) {
            items.push(Item {
                id: Some(i.name(k)),
                params: i.params.clone(),
                ..Default::default()
            });
        }
        // (Its feet keep to the ground, whatever its trunk does.)
        if matches!(self.gait, Gait::None) {
            params.insert("gait".into(), says("idle"));
        }
        let steps = !matches!(self.gait, Gait::None | Gait::Idle);
        if steps && !n.params.get("travel").is_some_and(Param::is_animated) {
            let usual = self.gait.usual(true) * self.tall() / (self.metres().1 / gait::G).sqrt();
            let comes = Shared::new(Comes {
                position: n.params.get("position").cloned(),
                scale: n.params.get("scale").cloned(),
                slope: self.slope,
                leg: self.tall(),
                usual,
                gone: Default::default(),
            });
            for (from, name) in [COMES, SIDEWAYS].into_iter().enumerate() {
                let of = comes.clone();
                params.insert(name.into(), Param::Computed(Computed { of, from, len: 1 }));
            }
        }
        Node {
            op: n.op.clone(),
            params,
            items,
            ..Default::default()
        }
    }

    // -- where things are, for the one from the side ---------------------------

    /// A seat, or the ground under one: behind it, so that this is where it
    /// looks to be.
    pub(super) fn behind_it(&self, p: P) -> P {
        if !self.is_deep() {
            return p;
        }
        let back = BEHIND * self.thigh();
        [-back, p[1] + self.slope * back]
    }

    /// How far to the side a place is.
    pub(super) fn aside_at(&self, p: &Param, t: f64) -> Option<f64> {
        let v = p.eval(t)?;
        Some(self.upright([*v.first()?, *v.get(1)?], t)[0])
    }

    /// A thing it takes, leaves or reaches: right before it, or as far ahead
    /// on the ground as that looks; one that is far to its side is as far away.
    pub(super) fn ahead_of_it(&self, p: P) -> P {
        let near = BEFORE * self.parts.arm;
        let high = p[1] - self.slope * near;
        let ahead = match high > 0.0 && self.slope > 0.0 {
            true => p[1] / self.slope,
            false => near,
        };
        let wide = 0.8 * (p[0].abs() - SHOULDERS * self.parts.arm).max(0.0);
        [ahead.hypot(wide), high.min(0.0)]
    }

    /// Where it stands who begins on a seat or on the ground and is told no
    /// place: right before that.
    pub(super) fn before_its_seat(&self, t: f64) -> Option<P> {
        if let Some(deep) = &self.deep {
            return deep.rig.before_its_seat(t);
        }
        if !self.is_deep() || self.params.contains_key("position") {
            return None;
        }
        let begins = self
            .begins()
            .filter(|_| self.acts.first().is_some_and(|a| a.at <= 0.0))?;
        begins.at(t, self.num("scale", t, 1.0))
    }

    /// What it sits or lies on first, or could, by its legs.
    pub(super) fn begins(&self) -> Option<Begins> {
        let a = self.acts.first().filter(|a| a.way.is_some());
        let (thigh, shin) = self.leg_bones(*self.parts.legs.first()?)?;
        Some(Begins {
            on: a.and_then(|a| a.to.clone()),
            under: a.and_then(|a| a.going.ground.clone()),
            seat: a.is_none_or(|a| a.way == Some(Way::Seat)),
            ahead: self.slope * BEHIND * thigh,
            low: shin + self.parts.ankle,
        })
    }

    /// How its legs go to the side as it is low so: the far one, the near one.
    pub(super) fn spreads(&self, way: Way) -> [Spread; 2] {
        if !self.is_deep() {
            return Default::default();
        }
        let thigh = self.thigh();
        let of = |[knee, end, foot]: [f64; 3]| Spread {
            knee: knee * thigh,
            end: end * thigh,
            foot,
        };
        let (far, near) = match way {
            Way::Seat => ([0.12, 0.04, 0.0], [0.12, 0.04, 0.0]),
            Way::Squat => ([0.38, 0.1, 0.0], [0.38, 0.1, 0.0]),
            Way::Knees => ([0.02, 0.0, 0.0], [0.02, 0.0, 0.0]),
            Way::Knee => ([0.02, 0.0, 0.0], [0.1, 0.05, 0.0]),
            Way::Heels => ([0.1, 0.0, 0.0], [0.1, 0.0, 0.0]),
            Way::Ahead => ([0.08, 0.1, 0.3], [0.08, 0.1, 0.3]),
            // (Its feet under its other leg.)
            Way::Crossed => ([0.8, -0.62, -1.25], [0.8, -0.7, -1.25]),
            Way::Back | Way::Front => return Default::default(),
        };
        [of(far), of(near)]
    }

    /// Where a leg that is folded to the side ends, and its foot's turn, and
    /// how long its bones look from the side, its top at `hip` and `on` the
    /// height of the ground: none for one that is as it is from the side.
    pub(super) fn folds_toward_us(&self, way: Way, far: bool, on: f64, hip: P) -> Option<(P, f64, [f64; 2])> {
        if way != Way::Crossed {
            return None;
        }
        let leg = *self.parts.legs.first()?;
        let (thigh, shin) = self.leg_bones(leg)?;
        let (ahead, high) = if far { (0.6, 0.13) } else { (0.76, 0.17) };
        let knee = [hip[0] + 0.42 * thigh, on - 0.24 * thigh];
        let to = [hip[0] + ahead * thigh, on - high * thigh];
        let long = [length(sub(knee, hip)) / thigh, length(sub(to, knee)) / shin];
        Some((to, 0.9, long))
    }

    // -- as it looks from here ----------------------------------------------

    /// Whether it does nothing at `t` that shows from the front: it stands.
    fn stands_still(&self, t: f64, reach: bool) -> bool {
        let steps = !matches!(self.gait, Gait::None | Gait::Idle);
        self.acts.is_empty() && !steps && self.weights(t).is_empty() && !(reach && self.reaches_out())
    }

    /// A body at `t` as it looks from here. `hands`: with where what it does has its
    /// hands and what it looks at, as far as the bones asked for go by that.
    pub(super) fn seen(&self, deep: &Deep, t: f64, reach: bool, hands: Option<Option<&[bool]>>) -> Body {
        let mut body = self.posed(t);
        for b in (0..self.bones.len()).filter(|b| self.is_sole(*b)) {
            body.short[b] = 0.0;
        }
        let side = &deep.rig;
        if side.stands_still(t, reach) {
            return body;
        }
        let sees = hands.is_some_and(|only| self.sees(only));
        let here = deep.here(t, reach, sees);
        (body.eyes, body.mouth) = (here.body.eyes, here.body.mouth);
        body.held_up = here.body.held_up;
        // All of it goes with its hips.
        let hips = self.bones[self.parts.legs[0]].parent;
        let mut root = hips;
        while let Some(p) = root.and_then(|b| self.bones[b].parent) {
            root = Some(p);
        }
        let lower = match root.and_then(|b| Some((self.bones[b].pivot, here.at(b)?.at))) {
            Some((was, now)) => self.seen_at(now) - was[1],
            None => self.seen_at(here.body.whole),
        };
        let steps = side.plan(t).map(|p| (smooth(p.vigor(t) / 0.3), p.phase(t)));
        let (going, phase) = steps.unwrap_or((0.0, 0.0));
        // (Over the foot it stands on.)
        let near = self.parts.legs.iter().find(|b| self.bones[**b].leg == Some(Leg::Near));
        let near = near.map_or(1.0, |b| self.out(*b));
        let sways = SWAY * self.parts.leg * going * near * ((phase - 0.05) * TAU).sin();
        let aside = here.low.aside + self.climbs_aside(t);
        body.whole = add(body.whole, [aside + sways, lower]);
        // Its trunk as far as it leans.
        let tips = if self.slope > 0.0 { self.slope } else { -AWAY };
        for &(b, _) in self.parts.spine.iter().filter(|s| Some(s.0) != hips) {
            if let Some(p) = here.at(b) {
                let (sin, cos) = p.turn.sin_cos();
                body.short[b] *= (cos - tips * sin).max(0.2);
            }
        }
        self.leans_seen(&here, &mut body);
        self.legs_seen(&here, t, [aside, sways, going], &mut body);
        for (b, with) in deep.with.iter().enumerate() {
            if let Some(w) = with.filter(|_| !self.is_sole(b)) {
                body.short[b] *= body.short[w];
            }
        }
        self.cloth_seen(&here, &mut body);
        for side in 0..2 {
            if let Some(arm) = self.parts.arms[side] {
                self.arm_seen(&here, arm, aside, t, &mut body);
            }
        }
        if let Some(only) = hands {
            let takes = |a: &&Act| matches!(a.does, Does::PickUp | Does::PutDown) && a.goes();
            for a in self.acts.iter().filter(takes).filter(|_| sees) {
                self.glances(a, t, &mut body);
            }
            self.hands_seen(&here, t, &mut body, only);
        }
        body
    }

    /// How far to the side it goes to what it climbs.
    fn climbs_aside(&self, t: f64) -> f64 {
        let climbs = self.acts.iter().filter(|a| a.does == Does::Climb);
        climbs.fold(0.0, |was, a| {
            let there = smooth(a.on_its_way(t, f64::INFINITY).0);
            let to = a.to.as_ref().and_then(|p| self.aside_at(p, t));
            was + (to.unwrap_or(was) - was) * there
        })
    }

    /// Its shoulders and its head as its trunk leans: those go down with it, over
    /// a chest that looks shorter; its head goes down before that.
    fn leans_seen(&self, here: &Here, body: &mut Body) {
        for &arm in self.parts.arms.iter().flatten() {
            let looks = self.bones[arm].parent.map_or(1.0, |p| body.short[p]);
            body.shift[arm][1] += 0.05 * self.parts.arm * (1.0 - looks).max(0.0);
        }
        if let Some((head, tipped)) = self.parts.head.and_then(|h| Some((h, here.at(h)?.turn))) {
            let (sin, cos) = tipped.sin_cos();
            let long = 0.34 * self.parts.arm;
            body.shift[head][1] += long * (1.0 - cos + self.slope * sin);
        }
    }

    /// Its legs: each bone from where its joint looks to be to where the next
    /// does.
    fn legs_seen(&self, here: &Here, t: f64, [aside, sways, going]: [f64; 3], body: &mut Body) {
        let middle = self.parts.hip[0];
        let sideways = here.deep.rig.num(SIDEWAYS, t, 0.0) * going;
        for &b in &self.parts.legs {
            let Some((low, end)) = self.lower(b) else { continue };
            let (Some(hip), Some(knee)) = (here.at(b), here.at(low)) else {
                continue;
            };
            let (top, bend, out) = (self.bones[b].pivot, self.bones[low].pivot, self.out(b));
            let spread = here.low.spread[usize::from(self.bones[b].leg != Some(Leg::Far))];
            let foot = add(knee.at, turned([0.0, (end[1] - bend[1]) * knee.scale[1]], knee.turn));
            // (A knee that gives goes out a little.)
            let line = sub(foot, hip.at);
            let off = sub(knee.at, hip.at);
            let gives = (off[0] * line[1] - off[1] * line[0]) / length(line).max(1e-9);
            let gives = GIVES * gives.max(0.0) * (1.0 - here.low.held);
            // (Feet that go step nearer to one line, and to the side as far as
            // all of it goes there.)
            let steps = (foot[0] - hip.at[0]) * sideways;
            let lined = |x: f64, much: f64| middle + (x - middle) * (1.0 - much * going);
            let at = [
                add(add(top, body.whole), body.shift[b]),
                [
                    aside + 0.5 * sways + lined(bend[0], 0.5 * LINED) + out * (spread.knee + gives) + 0.5 * steps,
                    self.seen_at(knee.at),
                ],
                [
                    aside + lined(end[0], LINED) + out * spread.end + steps,
                    self.seen_at(foot),
                ],
            ];
            let (upper, a) = look(sub(bend, top), sub(at[1], at[0]));
            let (lower, c) = look(sub(end, bend), sub(at[2], at[1]));
            body.turn[b] += a;
            body.short[b] *= upper;
            body.turn[low] += c - a;
            body.short[low] *= lower;
            if let Some((foot, turn)) = self.child[low].and_then(|f| Some((f, here.at(f)?.turn))) {
                body.turn[foot] -= c + out * spread.foot;
                // (From behind, one before its body is hidden by that.)
                let near = self.slope > 0.0 || foot_at(here, foot) - hip.at[0] < 0.2 * self.parts.leg;
                self.foot_seen(b, (foot, out * spread.foot), turn, near, body);
            }
        }
    }

    /// How long the foot of leg `b` looks, of how it is drawn, turned so far
    /// (radians, its toes down), and its sole, where we see that: a bone with
    /// `raised` naming the foot, drawn down from its ankle, heel first.
    /// `out`: how far it is turned to its side as it stands. `near`: nothing
    /// hides that.
    fn foot_seen(&self, b: usize, (foot, out): (usize, f64), turn: f64, near: bool, body: &mut Body) {
        let Some((toe, heel)) = self.sole(b) else { return };
        let ankle = self.parts.ankle;
        // How far below its ankle its toes and its heel are in the picture.
        let ends = |a: f64| [toe, -heel].map(|x| self.seen_at(turned([x, ankle], a)));
        let drawn = ends(0.0).into_iter().fold(1e-6, f64::max);
        let [toes, heels] = ends(turn);
        // (As its heel goes up its toes stay where they are drawn.)
        let is = &self.bones[foot];
        let long = is.tip.map_or(drawn, |tip| (tip[1] - is.pivot[1]).max(1e-6));
        body.short[foot] *= (1.0 + (toes.max(heels) - drawn) / long).clamp(0.3, 2.0);
        let (sin, cos) = turn.sin_cos();
        let shows = near && -self.slope.signum() * sin > self.slope.abs() * cos;
        for (s, bone) in self.bones.iter().enumerate() {
            let Some(tip) = bone.tip.filter(|_| bone.raised == Some(foot)) else {
                continue;
            };
            let long = (tip[1] - bone.pivot[1]).max(1e-6);
            body.short[s] = if shows { (toes - heels) / long } else { 0.0 };
            body.shift[s][1] = heels;
            // (Its toes go to its side, whether they are up or down.)
            body.turn[s] = if toes < heels { 2.0 * out } else { 0.0 };
        }
    }

    /// What hangs from it or lies on its shoulders (a cape, a cloak) goes no
    /// further than the ground.
    fn cloth_seen(&self, here: &Here, body: &mut Body) {
        let Some(hips) = here.at(self.parts.legs[0]) else {
            return;
        };
        let ground = here.low.ground + self.slope * hips.at[0];
        for (b, bone) in self.bones.iter().enumerate() {
            let own = here.deep.of[b].is_some() || bone.slot.is_some() || bone.source.is_none();
            let own = own || bone.drape > 0.0 || bone.raised.is_some() || self.on_arm(b).is_some();
            let Some(tip) = bone.tip.filter(|tip| !own && tip[1] > bone.pivot[1]) else {
                continue;
            };
            let long = (tip[1] - bone.pivot[1]) * body.short[b];
            let room = ground - self.joint(b, body, 0.0, [0.0; 2]).0[1];
            if long > room.max(1e-6) {
                body.short[b] *= (room / long).max(0.1);
            }
        }
    }

    /// The numbers of each bone that is cloth over its legs (see `Lap` of the
    /// outlines): where its knees look to be, how much lower what is between
    /// them is, and the ground there.
    pub(super) fn laps(&self, deep: &Deep, t: f64, reach: bool, placed: &[Placed]) -> Vec<f64> {
        let cloths: Vec<usize> = self.draped().collect();
        let still = || vec![0.0; PER_DRAPE * cloths.len()];
        if cloths.is_empty() || deep.rig.stands_still(t, reach) {
            return still();
        }
        let (here, slope) = (deep.here(t, reach, true), self.slope);
        // Its legs, the one on the left of the picture first: how it is drawn
        // (hip, knee), where those are in the picture, and how far ahead they
        // and its foot are.
        let mut legs = Vec::new();
        for &b in &self.parts.legs {
            let Some((low, _)) = self.lower(b) else { return still() };
            let (Some(hip), Some(knee)) = (here.at(b), here.at(low)) else {
                return still();
            };
            let shin = self.leg_bones(b).map_or(1.0, |l| l.1) * knee.scale[1];
            let foot = add(knee.at, turned([0.0, shin], knee.turn));
            let drawn = [self.bones[b].pivot, self.bones[low].pivot];
            legs.push((drawn, [placed[b].at, placed[low].at], [hip.at[0], knee.at[0], foot[0]]));
        }
        legs.sort_by(|a, b| a.0[0][0].total_cmp(&b.0[0][0]));
        let of = |f: &dyn Fn(usize) -> f64| 0.5 * (f(0) + f(1));
        let [hip, knee] = [0, 1].map(|j| [0, 1].map(|x| of(&|k| legs[k].0[j][x])));
        let thigh = (knee[1] - hip[1]).max(1e-6);
        let wide = |j: usize| (0.5 * (legs[1].0[j][0] - legs[0].0[j][0])).max(0.05 * thigh);
        let (laps, sits) = (here.low.laps.max(smooth(here.bent.down / 0.25)), here.low.sits);
        let faces = slope > 0.0;
        // How far its knees are to the side of its hips, and ahead of them.
        let aside = |k: usize| {
            let [hip, knee] = legs[k].1;
            (knee[0] - hip[0]).abs()
        };
        let ahead = |k: usize| (legs[k].2[1] - legs[k].2[0]).max(0.0);
        // What is between them is as far ahead as they are from its hips.
        let far = of(&|k| ahead(k).hypot(aside(k)));
        // How long what is past its knees looks: it lies along shins that come
        // toward us.
        let comes = |k: usize| slope.signum() * (legs[k].2[2] - legs[k].2[1]) / thigh;
        let lies = smooth((comes(0).max(comes(1)) - 0.3) / 0.5);
        let falls = 1.0 + (slope.abs() - 1.0) * lies;
        let on = here.low.ground;
        let under = |k: usize, of: usize| on + slope * legs[k].2[of];
        let stands = of(&|k| under(k, 1)).max(of(&|k| under(k, 2)) * lies + on * (1.0 - lies));
        let between = match faces {
            true => on + slope * (of(&|k| legs[k].2[0]) + far).max(0.0),
            // (From behind, what hangs down a seat ends where the rest does.)
            false => of(&|k| under(k, 0)) * here.low.down + stands * (1.0 - here.low.down),
        };
        let ground = [stands, between];
        let half = 0.27 * thigh;
        let mut out = Vec::with_capacity(PER_DRAPE * cloths.len());
        // How long its trunk looks.
        let trunk = self.parts.arms.iter().flatten().find_map(|a| self.bones[*a].parent);
        let trunk = trunk.map_or(1.0, |b| placed[b].scale[1]);
        for b in cloths {
            let (bone, at) = (&self.bones[b], &placed[b]);
            // A place in the px the cloth is drawn in.
            let into = |p: P| {
                let d = turned(sub(p, at.at), -at.turn);
                add(bone.pivot, [d[0] / at.scale[0].max(1e-6), d[1] / at.scale[1].max(1e-6)])
            };
            let are = [0, 1].map(|k| into(legs[k].1[1]));
            let mut knees = are;
            let hips = of(&|k| into(legs[k].1[0])[1]);
            let mut bulge = match faces {
                true => {
                    // (Over knees that are up it hangs down before them.)
                    let least = hips + 0.32 * thigh;
                    for knee in &mut knees {
                        let over = least - knee[1];
                        knee[1] += laps * 0.5 * (over + over.hypot(0.1 * thigh));
                    }
                    slope * (far - of(&ahead)) * laps
                }
                // (From behind it goes no further than what it sits on; a thigh
                // that lies to the side is beside that.)
                false => {
                    let seat = hips + self.rump();
                    for (k, at) in knees.iter_mut().enumerate() {
                        let out = smooth((aside(k) / thigh - 0.15) / 0.35) * sits;
                        // (A leg that goes away from us leaves it hanging.)
                        let away = smooth(ahead(k) / (0.5 * thigh)) * (1.0 - out);
                        let drawn = legs[k].0[1][0];
                        at[0] += (0.6 * drawn + 0.4 * at[0] - at[0]) * away;
                        at[1] += (hips + thigh - at[1]) * away;
                        at[1] += (seat - at[1]) * sits * (1.0 - out);
                    }
                    (seat - 0.5 * (knees[0][1] + knees[1][1])) * sits
                }
            };
            // (What goes on past its knees goes over them where they are, and
            // only what is between them hangs so far down. From behind that is
            // so of knees that are out.)
            let ends = bone.tip.map_or(0.0, |tip| (tip[1] - hip[1]) / thigh);
            let over = smooth((ends - 1.2) / 0.2);
            for (k, (knee, is)) in knees.iter_mut().zip(are).enumerate() {
                let out = if faces {
                    1.0
                } else {
                    smooth((aside(k) / thigh - 0.18) / 0.14)
                };
                let to = mid(*knee, is, over * out);
                bulge += 0.5 * (knee[1] - to[1]);
                *knee = to;
            }
            let [low, between] = ground.map(|y| into([at.at[0], y])[1]);
            out.extend([
                hip[0],
                hips,
                -thigh,
                wide(0),
                wide(1),
                knees[0][0],
                knees[0][1],
                knees[1][0],
                knees[1][1],
                bulge,
                falls,
                low,
                between,
                if bone.drape > 0.0 { bone.drape.min(1.0) } else { 0.0 },
                half,
                (1.0 - trunk / at.scale[1].max(1e-6)).clamp(0.0, 1.0),
            ]);
        }
        out
    }

    /// 0..1, how much poses have an arm, how it stands aside.
    fn arm_taken(&self, arm: usize, t: f64) -> f64 {
        let low = self.child[arm];
        let has = |p: &Pose| !p.rest && p.angles.iter().any(|(b, _)| *b == arm || Some(*b) == low);
        let weights = self.weights(t);
        let all = weights.iter().filter(|(k, _)| has(&self.poses[*k]));
        all.map(|(_, w)| w.abs()).sum::<f64>().min(1.0)
    }

    /// An arm as it swings toward us and away, or as what it does points it:
    /// as much as no pose has it.
    fn arm_seen(&self, here: &Here, arm: usize, aside: f64, t: f64, body: &mut Body) {
        let Some((fore, wrist)) = self.lower(arm) else { return };
        let (Some(upper), Some(lower)) = (here.at(arm), here.at(fore)) else {
            return;
        };
        let aims = here.deep.of[arm]
            .and_then(|b| here.body.aims[b])
            .map_or(0.0, |a| a.much);
        let much = (1.0 - self.arm_taken(arm, t)).max(aims);
        let base = self.bones[arm]
            .parent
            .map_or(0.0, |p| self.joint(p, body, 0.0, [0.0; 2]).1);
        let joints = [self.bones[arm].pivot, self.bones[fore].pivot, wrist];
        let posed = [body.turn[arm], body.turn[arm] + body.turn[fore]];
        let bones = [(arm, upper.turn), (fore, lower.turn)];
        let mut held = 0.0;
        for (k, (b, swings)) in bones.into_iter().enumerate() {
            let own = sub(joints[k + 1], joints[k]);
            let as_posed = turned([own[0], own[1] * body.short[b]], base + posed[k]);
            let (sin, cos) = swings.sin_cos();
            let swung = [as_posed[0], as_posed[1] * cos - self.slope * sin * length(as_posed)];
            let (long, turn) = look(own, mid(as_posed, swung, much));
            body.short[b] = long;
            body.turn[b] = turn - base - held;
            held = turn - base;
        }
        // (It holds on to what it climbs.)
        if let Some(end) = here.deep.of[arm].and_then(|b| here.body.ends[b]) {
            let x = aside + 0.7 * self.bones[arm].pivot[0];
            body.ends[arm] = Some(End {
                to: [x, self.seen_at(end.to)],
                much: end.much,
                pitch: None,
            });
        }
    }

    // -- its hands ----------------------------------------------------------

    /// Hands with nothing to do rest on its legs as it sits, or on what it
    /// sits on; and where they are by what it does.
    fn hands_seen(&self, here: &Here, t: f64, body: &mut Body, only: Option<&[bool]>) {
        let sits = smooth((here.bent.stoops() - 0.4) / 0.35).max(here.low.rests);
        // (Bent down far they hang.)
        let folded = smooth((here.body.tipped.to_degrees() - 48.0) / 24.0);
        for (side, arm) in self.parts.arms.iter().enumerate() {
            let Some(arm) = arm.filter(|a| only.is_none_or(|o| o[*a])) else {
                continue;
            };
            let free = 1.0 - self.arm_taken(arm, t).max(folded).max(self.fetches(side, t));
            let on = self.on_its_leg(arm, here, body).filter(|_| sits > 0.0);
            let on = on.map(|(on, much)| {
                let to = self.armrest(side, arm, on, body, t);
                // (Where it sits on something with a place for them, all of it.)
                let rests = smooth(length(sub(to, on)) / (0.1 * self.parts.arm.max(1e-9)));
                (to, sits * much.max(rests))
            });
            if let Some((to, much)) = self.off_the_ground(arm, on, body, &here.low, t)
                && much * free > 0.0
            {
                body.rests[arm] = Some(End {
                    to,
                    much: much * free,
                    pitch: None,
                });
            }
            self.carries(side, arm, t, body);
        }
    }

    /// Where a hand rests on the leg on its side with an easy bend, and how
    /// much it does: on a thigh that goes down it hangs beside that.
    fn on_its_leg(&self, arm: usize, here: &Here, body: &Body) -> Option<(P, f64)> {
        let out = self.out(arm);
        let leg = *self.parts.legs.iter().find(|l| self.out(**l) == out)?;
        let (low, _) = self.lower(leg)?;
        let (hip, knee, shoulder) = (here.at(leg)?.at, here.at(low)?.at, here.at(arm)?.at);
        let x = |b: usize| self.joint(b, body, 0.0, [0.0; 2]).0[0];
        let (from, to, top) = (x(leg), x(low), x(arm));
        let over = 0.35 * self.rump();
        // A place on it: across the picture, ahead, down.
        let on = |s: f64| {
            let [ahead, down] = mid(hip, knee, s);
            [from + (to - from) * s, ahead, down - over]
        };
        let (fore, wrist) = self.lower(arm)?;
        let palm = self.child[fore].and_then(|h| self.bones[h].tip);
        let long = self.parts.arm + palm.map_or(0.0, |p| length(sub(p, wrist)));
        const EASY: f64 = 0.8;
        const STEPS: usize = 14;
        let (mut sum, mut all) = (0.0, 0.0);
        for k in 0..=STEPS {
            let s = 0.35 + 0.65 * k as f64 / STEPS as f64;
            let [x, ahead, down] = on(s);
            let far = [x - top, ahead - shoulder[0], down - shoulder[1]];
            let far = far.iter().map(|d| d * d).sum::<f64>().sqrt() / long.max(1e-9);
            // (Where all of it is near, toward the knee.)
            let w = (-((far - EASY) / 0.1).powi(2) - ((s - 0.9) / 0.3).powi(2)).exp();
            sum += w * s;
            all += w;
        }
        let [x, ahead, down] = on(sum / all);
        // (Its arm lies over a knee that is up, and it hangs from there.)
        let up = smooth((hip[1] - knee[1]) / (0.45 * length(sub(knee, hip))));
        let middle = self.parts.hip[0] + body.whole[0];
        let inward = middle + 0.4 * (to - middle);
        let hangs = [inward, knee[0] + 0.1 * long, knee[1] + 0.25 * long];
        let [x, ahead, down] = std::array::from_fn(|k| [x, ahead, down][k] + (hangs[k] - [x, ahead, down][k]) * up);
        let flat = (knee[0] - hip[0]).hypot(to - from) / length(sub(knee, hip)).hypot(to - from).max(1e-9);
        Some(([x, self.seen_at([ahead, down])], smooth((flat - 0.2) / 0.4).max(up)))
    }

    /// The place what it sits on has for a hand: that on its side.
    pub(super) fn armrest_of<'a>(&self, a: &'a acts::Act, side: usize, arm: usize, t: f64) -> Option<&'a Param> {
        if self.deep.is_none() {
            return a.hands[side].as_ref();
        }
        let (out, middle) = (self.out(arm), self.low(t).aside);
        let off = |p: &Param| Some(out * (self.aside_at(p, t)? - middle));
        let there = a.hands.iter().flatten().filter_map(|p| Some((p, off(p)?)));
        there
            .filter(|(_, x)| *x > 0.0)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(p, _)| p)
    }

    /// The way from its near hand to its far one, on what both hold.
    pub(super) fn beside_it(&self) -> f64 {
        match (&self.deep, self.parts.arms[0]) {
            (Some(_), Some(near)) => -self.out(near),
            _ if self.slope != 0.0 => 0.0,
            _ => 1.0,
        }
    }

    /// Where a hand carries something, from its shoulder: before its body, both
    /// hands `apart` in the middle of that.
    pub(super) fn carries_before_it(&self, arm: usize, both: bool, apart: f64) -> P {
        let long = self.parts.arm;
        match both {
            true => [self.parts.hip[0] - self.bones[arm].pivot[0] - 0.5 * apart, 0.55 * long],
            // (Seen from behind, at its side: its body would hide it.)
            false if self.slope < 0.0 => [self.out(arm) * 0.2 * long, 0.62 * long],
            false => [-self.out(arm) * BEFORE * long, 0.52 * long],
        }
    }

    /// How far round from straight ahead (right) the way up and back is that an
    /// arm never passes.
    pub(super) fn over_its_shoulder(&self, arm: usize) -> f64 {
        match self.deep.is_some() && self.out(arm) < 0.0 {
            true => 0.25 * PI,
            false => 0.75 * PI,
        }
    }

    /// The two bones of an arm whose shoulder is at `from` and whose hand goes
    /// to `to`, as they look: its elbow hangs beside its body, as near to that
    /// as its bones get, each shorter as it points toward us. `upper` and
    /// `lower` as [`arms::Supple::bent`] has them; `further`: how much further round
    /// its hand its elbow is all the same.
    pub(super) fn hung(
        &self,
        arm: usize,
        [from, to]: [P; 2],
        upper: P,
        lower: [P; 2],
        bend: f64,
        further: f64,
    ) -> Bent {
        let d = sub(to, from);
        let whole = add(lower[0], lower[1]);
        let (elbow, a) = self.hangs(arm, d, [length(upper), length(whole)]);
        let elbow = match further == 0.0 {
            true => elbow,
            false => within(add(d, turned(sub(elbow, d), further)), [0.0; 2], a),
        };
        let fore = sub(d, elbow);
        let (upper_looks, u) = arms::drawn(upper, [0.0; 2], length(elbow));
        let (lower_looks, l) = arms::drawn(lower[0], lower[1], length(fore));
        // (An elbow gets as near to its shoulder as this: see `look_aside`.)
        let near = (length(elbow) / length(u).max(1e-9)).min(1.0);
        let u = [u[0] * near, u[1] * near];
        let mut way = if length(d) > 1e-9 { angle(d) } else { FRAC_PI_2 };
        let (mut top, mut bottom) = (way + toward(way, angle(elbow)), angle(fore));
        // (A hand on the end of it may be longer than all of it looks.)
        let off = (length(u) - length(elbow)).abs().max((length(l) - length(fore)).abs());
        if off > 1e-6 {
            let bends = if (top - way).sin() < 0.0 { 1.0 } else { -1.0 };
            (way, top, bottom) = two_bones(from, to, length(u), length(l), bends);
        }
        Bent {
            way,
            top,
            bottom,
            side: (bottom - top).sin().signum() * bend.signum(),
            looks: [upper_looks, lower_looks],
            ends: [u, l],
            hand: 1.0,
            other: 0.0,
        }
    }

    /// Where the elbow of an arm hangs, from its shoulder, whose hand is at `d` from
    /// there, and how long its upper bone is then. `long`: that of both, at rest.
    pub(super) fn hangs(&self, arm: usize, d: P, [a, b]: [f64; 2]) -> (P, f64) {
        let more = arms::gives(length(d), a + b, 1.0 + self.supple.longer);
        let (a, b) = (a * more, b * more);
        let (out, size) = (self.out(arm), (a + b) / ARM);
        (hangs([out * HANGS[0] * size, HANGS[1] * size], d, [a, b], out), a)
    }

    // -- as it comes nearer ---------------------------------------------------

    /// What looks wrong with how it comes toward us or goes away, at moments it
    /// is seen (see [`Rig::walk_notes`]).
    pub(super) fn comes_notes(&self, deep: &Deep, seen: &[f64]) -> Vec<String> {
        let side = &deep.rig;
        let mut out = Vec::new();
        let moves = self.params.get("position").is_some_and(Param::is_animated);
        let (Some(&last), true) = (seen.last(), moves && side.params.contains_key(COMES)) else {
            return out;
        };
        let Some(plan) = side.plan(last) else { return out };
        let going: Vec<f64> = seen.iter().copied().filter(|t| plan.froude(*t) > 0.012).collect();
        if going.len() < 3 {
            return out;
        }
        let half = |mut of: Vec<f64>| {
            of.sort_by(f64::total_cmp);
            of[of.len() / 2]
        };
        let what = self.gait.goes();
        let v = half(going.iter().map(|t| plan.froude(*t)).collect());
        let aside = half(going.iter().map(|t| side.num(SIDEWAYS, *t, 0.0).abs()).collect());
        if aside > 0.7 {
            out.push(format!(
                "it {what} to the side while it is seen from the front or from behind: show the one that is drawn from the side for that (`do: walk`)"
            ));
            return out;
        }
        if half(going.iter().map(|t| plan.speed(*t)).collect()) < 0.0 {
            let (way, other) = match self.slope > 0.0 {
                true => ("up the picture, away from us, while it faces us", "from behind"),
                false => ("down the picture, toward us, with its back to us", "from the front"),
            };
            out.push(format!(
                "it {what} backwards: its `position` goes {way}. Show the one that is drawn {other}"
            ));
            return out;
        }
        let (least, most) = self.gait.range(true);
        let (at, metres) = (going[going.len() / 2], plan.leg_metres());
        let size = self.num("scale", at, 1.0).abs();
        let px = |v: f64| v / (metres / gait::G).sqrt() * self.tall() * size * self.slope.abs();
        let told = |more: &str| {
            format!(
                "it {what} {:.1} m/s (taken as {} m tall), {more}: its `position` goes {:.0} px a second up or down the picture where about {:.0} look natural at that `scale`",
                v * (gait::G * metres).sqrt(),
                self.metres().0,
                px(v),
                px(self.gait.usual(true))
            )
        };
        if v > 1.2 * most {
            out.push(told(if self.gait == Gait::Walk {
                "faster than anybody walks (`gait: run`, or more time)"
            } else {
                "too fast"
            }));
        } else if v < 0.7 * least {
            out.push(told("too slowly to look like it"));
        }
        out
    }
}

/// The place nearest to `p` that is no further from `of` than `most`.
fn within(p: P, of: P, most: f64) -> P {
    let d = sub(p, of);
    let far = length(d);
    if far <= most {
        p
    } else {
        add(of, [d[0] * most / far, d[1] * most / far])
    }
}

/// Where an elbow is, from its shoulder: at `best`, or as near to that as its
/// bones get, `long`, whose hand is at `to`; neither looks like nothing.
/// `out`: its side.
fn hangs(best: P, to: P, [a, b]: [f64; 2], out: f64) -> P {
    let near = |p: P, of: P, most: f64| length(sub(p, of)) <= most * (1.0 + 1e-9);
    let (one, other) = (within(best, [0.0; 2], a), within(best, to, b));
    let at = if near(one, to, b) {
        one
    } else if near(other, [0.0; 2], a) {
        other
    } else {
        // Where both are as long as they are.
        let far = length(to).max(1e-9);
        let along = ((a * a - b * b + far * far) / (2.0 * far)).clamp(-a, a);
        let off = (a * a - along * along).max(0.0).sqrt();
        let (x, y) = (to[0] / far, to[1] / far);
        let at = |off: f64| [x * along - y * off, y * along + x * off];
        let (p, q) = (at(off), at(-off));
        if length(sub(p, best)) <= length(sub(q, best)) {
            p
        } else {
            q
        }
    };
    // (A hand where its elbow would be has that up and out.)
    let fore = sub(at, to);
    let least = 0.45 * b;
    if length(fore) >= least {
        return at;
    }
    let much = 1.0 - length(fore) / least;
    let way = add(fore, [0.6 * out * least * much, -0.8 * least * much]);
    let far = length(way).max(1e-9);
    within(add(to, [way[0] * least / far, way[1] * least / far]), [0.0; 2], a)
}

/// How far a figure that is seen from the front, or from behind, has come
/// toward us or gone away: own px, by where its `position` is at each size, for
/// feet that stay where they stand in the picture; and how much of its way is
/// to the side, -1..1. One whose place doesn't change walks where it is.
struct Comes {
    position: Option<Param>,
    scale: Option<Param>,
    slope: f64,
    /// The length of its legs, and how fast it usually goes: own px (a second).
    leg: f64,
    usual: f64,
    /// Own px gone at each moment of a grid.
    gone: Further<Vec<f64>>,
}

/// Seconds between those moments, and when they begin.
const GRID: f64 = 1.0 / 120.0;
const FIRST: f64 = -0.5;

impl Comes {
    /// Own px it goes between two moments: to the side, and ahead.
    fn between(&self, a: f64, b: f64) -> P {
        let at = |t: f64| {
            let v = self.position.as_ref().and_then(|p| p.eval(t)).unwrap_or_default();
            [v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0)]
        };
        let size = gait::number(self.scale.as_ref(), 0.5 * (a + b), 1.0).abs().max(1e-6);
        let d = sub(at(b), at(a));
        [d[0] / size, d[1] / size / self.slope]
    }

    fn gone(&self, t: f64) -> f64 {
        let at = ((t - FIRST) / GRID).max(0.0);
        let k = at.floor() as usize;
        let read = |all: &Vec<f64>| {
            let (a, b) = (*all.get(k)?, *all.get(k + 1)?);
            Some(a + (b - a) * (at - k as f64))
        };
        if let Some(v) = self.gone.with(read) {
            return v;
        }
        // (Not held while it is worked out: what that asks for may ask. A few
        // seconds at a time.)
        let mut all = self.gone.with(|all| Some(all.clone())).unwrap_or_default();
        let more = (k + 2).next_multiple_of(512);
        let ((_, round), known) = computed::settled(|| computed::probe(|| self.further(&mut all, more)));
        let gone = read(&all).unwrap_or(0.0);
        if known && !round {
            self.gone.put(all, |all| all.len() as f64);
        }
        gone
    }

    /// Works out more of those: `len` in all.
    fn further(&self, all: &mut Vec<f64>, len: usize) {
        if all.is_empty() {
            all.push(0.0);
        }
        while all.len() < len {
            let from = FIRST + (all.len() - 1) as f64 * GRID;
            let d = self.between(from, from + GRID);
            // (Put somewhere else at once, it doesn't step there.)
            let far = match length(d) {
                far if far > 0.25 * self.leg => 0.0,
                far if d[1] < -0.3 * d[0].abs() => -far,
                far => far,
            };
            let last = all[all.len() - 1];
            all.push(last + far);
        }
    }
}

impl Motion for Comes {
    fn at(&self, t: f64) -> Vec<f64> {
        if !self.position.as_ref().is_some_and(Param::is_animated) {
            return vec![self.usual * t, 0.0];
        }
        let d = self.between(t - 0.15, t + 0.15);
        let far = length(d);
        let aside = if far > 1e-6 { d[0] / far * d[1].signum() } else { 0.0 };
        vec![self.gone(t), aside]
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::{close, spot};
    use super::super::*;
    use super::SLOPE;

    /// A figure drawn from the front, 100 px of leg tall and 200 in all, at
    /// (500, 800), that does `acts`.
    pub fn facing(params: &str, acts: &str) -> (Option<Rig>, Vec<Wrong>) {
        let mut items = String::from(
            r#"{"id":"hips","pivot":[0,-100],"source":"a"},
            {"id":"torso","parent":"hips","pivot":[0,-100],"tip":[0,-150],"source":"a"},
            {"id":"head","parent":"torso","pivot":[0,-157],"source":"a","looks":"head"},"#,
        );
        for (side, name, x) in [("near", "l", -1.0), ("far", "r", 1.0)] {
            let at = |by: f64, y: f64| format!("[{},{y}]", x * by);
            let (arm, fore, hand) = (at(18.0, -150.0), at(20.0, -122.0), at(21.0, -95.0));
            let (leg, shin, foot) = (at(10.0, -100.0), at(10.0, -52.0), at(10.0, -5.0));
            items += &format!(
                r#"{{"id":"arm_{name}","parent":"torso","pivot":{arm},"arm":"{side}","source":"a"}},
                {{"id":"fore_{name}","parent":"arm_{name}","pivot":{fore},"source":"a"}},
                {{"id":"hand_{name}","parent":"fore_{name}","pivot":{hand},"tip":{},"source":"a"}},
                {{"id":"leg_{name}","parent":"hips","pivot":{leg},"leg":"{side}","source":"a"}},
                {{"id":"shin_{name}","parent":"leg_{name}","pivot":{shin},"source":"a"}},
                {{"id":"foot_{name}","parent":"shin_{name}","pivot":{foot},"tip":{},"source":"a"}},"#,
                at(21.0, -87.0),
                at(10.0, 3.0),
            );
        }
        items += r#"{"id":"skirt","parent":"hips","pivot":[0,-100],"tip":[0,-50],"drape":1,"source":"a"},
            {"pose":"bow","leans":40}"#;
        if !acts.is_empty() {
            items += &format!(",{acts}");
        }
        let place = if params.contains("position") {
            ""
        } else {
            r#""position":[500,800],"#
        };
        let view = if params.contains("view") {
            ""
        } else {
            r#""view":"front","#
        };
        let params = params.trim_start_matches(',');
        let all = format!("{place}{view}{params}");
        let all = all.trim_end_matches(',');
        Rig::of(&serde_json::from_str(&format!(r#"{{"op":"rig","params":{{{all}}},"items":[{items}]}}"#)).unwrap())
    }

    /// The same, one with nothing wrong.
    pub fn front(params: &str, acts: &str) -> Rig {
        let (r, bad) = facing(params, acts);
        assert!(bad.is_empty(), "{:?}", bad.iter().map(|w| &w.why).collect::<Vec<_>>());
        r.unwrap()
    }

    const JOINTS: [(&str, P); 9] = [
        ("hips", [0.0, -100.0]),
        ("head", [0.0, -157.0]),
        ("hand_l", [-21.0, -87.0]),
        ("hand_r", [21.0, -87.0]),
        ("leg_l", [-10.0, -100.0]),
        ("shin_l", [-10.0, -52.0]),
        ("foot_l", [-10.0, -5.0]),
        ("shin_r", [10.0, -52.0]),
        ("foot_r", [10.0, -5.0]),
    ];

    /// Where all of those are at `t`.
    fn all(r: &Rig, t: f64) -> [P; 9] {
        JOINTS.map(|(b, p)| spot(r, b, p, t))
    }

    #[test]
    fn it_stands_as_it_is_drawn() {
        for view in ["front", "behind"] {
            let r = front(&format!(r#""view":"{view}""#), "");
            assert!(r.deep.is_some() && !r.moves(), "{view}");
            for ((_, p), at) in JOINTS.iter().zip(all(&r, 0.0)) {
                close(at, [500.0 + p[0], 800.0 + p[1]], 1e-9);
            }
        }
        // From the side it is any figure.
        assert!(front(r#""view":"side""#, "").deep.is_none());
        let (side, bad) = facing(r#""view":"above""#, "");
        assert!(bad[0].error && bad[0].why.contains("front"), "{:?}", bad[0].why);
        assert!(side.unwrap().deep.is_none());
    }

    #[test]
    fn it_sits_on_a_seat_with_its_feet_before_it() {
        let r = front("", r#"{"do":"sit","to":[500,755]}"#);
        let [hips, head, hand, _, _, knee, foot, other, far] = all(&r, 2.0);
        // Its hips are on that, it is upright, its shins come down before it.
        assert!(
            (hips[1] - 745.0).abs() < 12.0 && (hips[0] - 500.0).abs() < 1e-6,
            "{hips:?}"
        );
        assert!((hips[1] - head[1] - 57.0).abs() < 4.0, "{hips:?} {head:?}");
        assert!(knee[1] > hips[1] && knee[1] < hips[1] + 0.6 * 48.0, "{knee:?}");
        assert!((foot[1] - 795.0).abs() < 6.0 && foot[1] > knee[1] + 30.0, "{foot:?}");
        // Its knees are out a little, both as far; a hand is on its thigh.
        assert!(
            knee[0] < 489.0 && (knee[0] + other[0] - 1000.0).abs() < 1e-6,
            "{knee:?} {other:?}"
        );
        assert!((foot[1] - far[1]).abs() < 1e-6);
        assert!(
            hand[1] < knee[1] + 8.0 && hand[1] > hips[1] - 12.0,
            "{hand:?} {hips:?} {knee:?}"
        );
        // From behind its thighs go up the picture, away from us.
        let r = front(r#""view":"behind""#, r#"{"do":"sit","to":[500,768]}"#);
        let [hips, _, _, _, _, knee, ..] = all(&r, 2.0);
        assert!(
            (hips[1] - 758.0).abs() < 12.0 && knee[1] < hips[1] - 5.0,
            "{hips:?} {knee:?}"
        );
    }

    #[test]
    fn it_sits_on_a_low_seat_from_far_away() {
        // It came from the side, to a bench, a cushion and a mat.
        for (from, view) in [(1200, "front"), (-200, "front"), (500, "front"), (1200, "behind")] {
            for high in [45, 30, 18, 10, 4, 0] {
                let r = front(
                    &format!(r#""view":"{view}","position":[{from},800]"#),
                    &format!(r#"{{"do":"sit","to":[500,{}],"at":1}}"#, 800 - high),
                );
                let [hips, _, hand, other, _, knee, foot, _, far] = all(&r, 3.0);
                let of = format!("from {from}, {view}, {high} high: {hips:?} {knee:?} {foot:?} {hand:?} {other:?}");
                assert!((hips[0] - 500.0).abs() < 1e-6, "{of}");
                // Its hands are together before it, off the ground.
                for hand in [hand, other] {
                    assert!((hand[0] - 500.0).abs() < 30.0 && hand[1] < 806.0, "{of}");
                }
                assert!((hand[0] + other[0] - 1000.0).abs() < 1e-6, "{of}");
                if view == "behind" {
                    continue;
                }
                // Its feet are before what it sits on, its knees over them, no
                // higher than its belly.
                assert!(
                    (790.0..818.0).contains(&foot[1]) && (foot[1] - far[1]).abs() < 1e-6,
                    "{of}"
                );
                assert!(foot[1] > hips[1] + 8.0 && foot[1] - knee[1] > 28.0, "{of}");
                assert!(knee[1] > hips[1] - 45.0, "{of}");
            }
        }
    }

    #[test]
    fn it_stands_before_its_seat_when_no_place_is_said() {
        let of = |params: &str| {
            let mut n: Node = serde_json::from_str(r#"{"op":"rig","params":{},"items":[]}"#).unwrap();
            let r = front(params, r#"{"do":"sit","to":[500,755]}"#);
            n.items.clear();
            r.root(0.0).0
        };
        let at = of(r#""position":[500,800]"#);
        close(at, [500.0, 800.0], 1e-9);
        let mut n: Node = serde_json::from_str(
            r#"{"op":"rig","params":{"view":"front"},"items":[
            {"id":"hips","pivot":[0,-100],"source":"a"},
            {"id":"leg_l","parent":"hips","pivot":[-10,-100],"leg":"near","source":"a"},
            {"id":"shin_l","parent":"leg_l","pivot":[-10,-52],"tip":[-10,-5],"source":"a"},
            {"id":"leg_r","parent":"hips","pivot":[10,-100],"leg":"far","source":"a"},
            {"id":"shin_r","parent":"leg_r","pivot":[10,-52],"tip":[10,-5],"source":"a"},
            {"do":"sit","to":[300,750]}]}"#,
        )
        .unwrap();
        let r = Rig::of(&n).0.unwrap();
        // (A seat as high as its shins, and it is that far before it.)
        let at = r.root(0.0).0;
        close(at, [300.0, 750.0 + 52.0 + SLOPE * 0.9 * 48.0], 1.0);
        n.params.insert("position".into(), Param::Vector(vec![300.0, 800.0]));
        close(Rig::of(&n).0.unwrap().root(0.0).0, [300.0, 800.0], 1e-9);
    }

    #[test]
    fn it_kneels_squats_and_sits_on_the_ground() {
        let low = |acts: &str| front("", acts);
        for (acts, most) in [
            (r#"{"do":"kneel"}"#, 60.0),
            (r#"{"do":"squat"}"#, 45.0),
            (r#"{"do":"sit","how":"heels"}"#, 35.0),
            (r#"{"do":"sit","how":"floor"}"#, 20.0),
            (r#"{"do":"sit","how":"out"}"#, 20.0),
        ] {
            let r = low(acts);
            let [hips, head, _, _, _, knee, foot, other, _] = all(&r, 2.0);
            let high = 800.0 - hips[1];
            assert!(high < most + 12.0 && high > 0.0, "{acts}: its hips are {high} high");
            assert!(head[1] < hips[1] - 35.0, "{acts}: {head:?} {hips:?}");
            for p in [knee, foot, other] {
                assert!(p[1] < 845.0, "{acts}: {p:?}");
            }
            assert!((knee[0] + other[0] - 1000.0).abs() < 12.0, "{acts}: {knee:?} {other:?}");
        }
        // Cross-legged its knees are far out.
        let r = low(r#"{"do":"sit","how":"floor"}"#);
        assert!(all(&r, 2.0)[5][0] < 470.0);
        // On one knee, that one is on the ground, the other up.
        let r = low(r#"{"do":"kneel","how":"one"}"#);
        let [.., knee, _, other, _] = all(&r, 2.0);
        assert!((knee[1] - other[1]).abs() > 15.0, "{knee:?} {other:?}");
    }

    #[test]
    fn a_bow_brings_its_head_down_over_a_shorter_chest() {
        let bows = |view: &str| front(&format!(r#""view":"{view}","pose_bow":1"#), "");
        let stands = front("", "");
        for (view, least) in [("front", 18.0), ("behind", 3.0)] {
            let r = bows(view);
            let (was, is) = (all(&stands, 0.0), all(&r, 0.0));
            assert!(is[1][1] > was[1][1] + least, "{view}: {:?} {:?}", is[1], was[1]);
            assert!((is[0][1] - was[0][1]).abs() < 12.0 && (is[1][0] - 500.0).abs() < 1e-6);
            // Its feet stay.
            close(is[6], was[6], 1.0);
        }
    }

    #[test]
    fn a_hand_goes_straight_to_what_it_takes() {
        // On the ground before it, and up again with that.
        let r = front("", r#"{"do":"pick_up","to":[485,800],"at":2,"arm":"near"}"#);
        let palm = |t: f64| spot(&r, "hand_l", [-21.0, -87.0], t);
        close(palm(0.0), [479.0, 713.0], 1.0);
        close(palm(2.0), [485.0, 800.0], 2.0);
        assert!(palm(4.0)[1] < 760.0, "{:?}", palm(4.0));
        // Nothing of the way swings out to its side.
        for k in 0..60 {
            let x = palm(1.0 + k as f64 / 60.0)[0];
            assert!((470.0..500.0).contains(&x), "{k}: {x}");
        }
        // Its other hand stays on its own side.
        for k in 0..40 {
            assert!(spot(&r, "hand_r", [21.0, -87.0], k as f64 / 10.0)[0] > 505.0);
        }
    }

    /// How a bone is turned, degrees, and how long it looks.
    fn turned_so(r: &Rig, id: &str, t: f64) -> (f64, f64) {
        let k = r.bones().position(|b| b.0 == id).unwrap();
        let b = r.at(t)[ROOT + PER_BONE * k..][..PER_BONE].to_vec();
        (b[2], b[4])
    }

    #[test]
    fn a_hand_turns_the_short_way_as_it_takes_and_leaves_something() {
        for (view, arm, x) in [
            ("front", "l", -1.0),
            ("front", "r", 1.0),
            ("behind", "l", 1.0),
            ("behind", "r", -1.0),
        ] {
            let side = if arm == "l" { "near" } else { "far" };
            // On a table, on the ground, and up beside its head; the hand on it
            // turned any way.
            for ([px, py], turn) in [[30.0, 690.0], [26.0, 795.0], [40.0, 610.0]]
                .into_iter()
                .flat_map(|p| (-5..=6).map(move |k| (p, 30 * k)))
            {
                let r = front(
                    &format!(
                        r#""view":"{view}","level_arm_{arm}":{{"keys":[[1.5,[{turn},0]],[1.9,[{turn},1]],[2.15,[{turn},1]],[2.55,[{turn},0]]]}}"#
                    ),
                    &format!(
                        r#"{{"do":"pick_up","to":[{},{py}],"at":2,"arm":"{side}"}}"#,
                        500.0 + x * px
                    ),
                );
                let of = |t: f64| turned_so(&r, &format!("hand_{arm}"), t).0.to_radians();
                let fore = |t: f64| turned_so(&r, &format!("fore_{arm}"), t);
                // (None is held turned back along its forearm.)
                if toward(fore(2.0).0.to_radians(), f64::from(turn).to_radians()).abs() > 1.55 {
                    continue;
                }
                let (fps, mut went) = (120.0, [0.0; 2]);
                let mut last = of(0.8);
                for k in 0..(2.4 * fps) as usize {
                    let t = 0.8 + (k + 1) as f64 / fps;
                    let now = of(t);
                    let by = toward(last, now).to_degrees();
                    // (A forearm that points to us goes to its other side at once.)
                    let most = if fore(t).1 < 0.4 { 35.0 } else { 14.0 };
                    assert!(by.abs() < most, "{view} {arm} {px} {py} {turn}: {by} at {t}");
                    went[usize::from(t > 2.1)] += by;
                    last = now;
                }
                for by in went {
                    assert!(by.abs() < 215.0, "{view} {arm} {px} {py} {turn}: all of {by}");
                }
            }
        }
    }

    #[test]
    fn an_arm_goes_straight_to_where_it_is_told() {
        // Up, across its chest, over its head, toward us.
        for to in [
            [470.0, 600.0],
            [530.0, 660.0],
            [500.0, 590.0],
            [482.0, 655.0],
            [440.0, 700.0],
        ] {
            let r = front(
                &format!(
                    r#""reach_arm_l":[{},{}],"reach_mix_arm_l":{{"keys":[[1,0,"linear"],[2,1]]}},"lean":0"#,
                    to[0], to[1]
                ),
                "",
            );
            // (Its wrist: nothing says where its palm is.)
            let hand = |t: f64| spot(&r, "hand_l", [-21.0, -95.0], t);
            let (from, goal) = (hand(1.0), hand(2.0));
            close(goal, to, 1.5);
            let way = sub(goal, from);
            let mut last = [hand(0.98), hand(1.0)];
            for k in 1..=60 {
                let p = hand(1.0 + k as f64 / 60.0);
                let d = sub(p, from);
                let off = (d[0] * way[1] - d[1] * way[0]).abs() / length(way);
                assert!(off < 9.0, "{to:?}: {off} beside its way at {k}");
                // (At one pace, but for a hand that turns on its wrist.)
                let jolt = length(sub(add(p, last[0]), [2.0 * last[1][0], 2.0 * last[1][1]]));
                assert!(k == 1 || jolt < 2.5, "{to:?}: {jolt} at {k}");
                last = [last[1], p];
            }
        }
    }

    /// A sleeve drawn once for a forearm we see along, and once for one that
    /// points to us; a cuff on it is as long as it looks.
    #[test]
    fn a_bone_shows_only_while_it_points_to_us() {
        let more = r#"{"id":"short","parent":"fore_l","pivot":[-20,-122],"source":"a","shows":"short"},
            {"id":"long","parent":"fore_l","pivot":[-20,-122],"source":"a","shows":"long"}"#;
        let shown = |to: Option<P>| {
            let to = to.map_or(String::new(), |[x, y]| format!(r#""reach_arm_l":[{x},{y}],"lean":0"#));
            let r = front(&to, more);
            let looks = turned_so(&r, "fore_l", 0.0).1;
            // (On its joint, it is as long as that looks.)
            for id in ["short", "long"] {
                close(
                    spot(&r, id, [-21.0, -95.0], 0.0),
                    spot(&r, "fore_l", [-21.0, -95.0], 0.0),
                    1e-9,
                );
            }
            let all = r.at(0.0);
            (looks, all[all.len() - 4..].to_vec())
        };
        let (looks, long) = shown(None);
        assert!(
            (looks - 1.0).abs() < 1e-9 && long == [0.0, 0.0, 1.0, 1.0],
            "{looks} {long:?}"
        );
        let (looks, short) = shown(Some([478.0, 672.0]));
        assert!(
            looks < 0.45 && short[..2] == [1.0, looks] && short[2..] == [0.0, 0.0],
            "{looks} {short:?}"
        );
        // A word there is none of is said.
        let (_, bad) = facing(
            "",
            r#"{"id":"cuff","parent":"fore_l","pivot":[-20,-122],"source":"a","shows":"tall"}"#,
        );
        assert!(bad[0].error && bad[0].why.contains("ahead"), "{:?}", bad[0].why);
    }

    /// A shawl on both shoulders lies over an elbow whose forearm hangs, and
    /// under one that comes up before it.
    #[test]
    fn a_shawl_is_over_a_forearm_that_hangs() {
        let more = r#"{"id":"half_l","parent":"torso","pivot":[0,-150],"source":"a","covers":"arm_l"},
            {"id":"half_r","parent":"torso","pivot":[0,-150],"source":"a","covers":"arm_r"}"#;
        let shown = |params: &str| {
            let all = front(params, more).at(0.0);
            all[all.len() - 4..].to_vec()
        };
        assert_eq!(shown(""), [1.0; 4]);
        // The one at the breast is before it, the other goes on hanging.
        let breast = shown(r#""reach_arm_l":[495,675],"lean":0"#);
        assert_eq!(breast, [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn it_doesnt_turn_round_or_lie_down() {
        for does in [r#"{"do":"turn","to":"left"}"#, r#"{"do":"lie"}"#] {
            let (stands, bad) = facing("", does);
            assert_eq!(all(&stands.unwrap(), 2.0), all(&front("", ""), 2.0), "{does}");
            assert!(
                bad[0].error && bad[0].why.contains("drawn from the side"),
                "{:?}",
                bad[0].why
            );
        }
    }

    #[test]
    fn a_skirt_goes_with_its_knees() {
        let numbers = |r: &Rig, t: f64| {
            let all = r.at(t);
            let from = ROOT + PER_BONE * r.bones.len();
            all[from..from + PER_DRAPE].to_vec()
        };
        // Nothing changes while it stands.
        assert!(numbers(&front("", ""), 0.0).iter().all(|v| *v == 0.0));
        // As it sits its knees are near its hips, in the px of the skirt, and
        // what is past them hangs on.
        let v = numbers(&front("", r#"{"do":"sit","to":[500,755]}"#), 2.0);
        let [hip, left, right] = [v[1], v[6], v[8]];
        assert!((v[2] + 48.0).abs() < 1e-6 && (left - right).abs() < 1e-6, "{v:?}");
        assert!(left > hip && left - hip < 0.7 * 48.0, "{v:?}");
        assert!(v[5] < -10.0 && v[7] > 10.0 && (v[10] - 1.0).abs() < 0.1, "{v:?}");
        // From behind it ends all along at the ground its feet are on; what
        // sits on the ground is nearer to us than those.
        let behind = |sits: &str| {
            let v = numbers(&front(r#""view":"behind""#, sits), 2.0);
            v[12] - v[11]
        };
        assert!(behind(r#"{"do":"sit"}"#).abs() < 1e-6);
        assert!(behind(r#"{"do":"sit","how":"floor"}"#) > 3.0);
    }
}
