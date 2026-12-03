//! What a figure does: it sits down, picks things up and puts them down,
//! throws, starts back, climbs. A line says which, and the moment that counts
//! (it touches the seat, has the thing, lets go of it, leaves the ground); the
//! body gets there by then, and back.

use super::body::{Aim, Bend, Body, End, mid};
use super::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Does {
    Sit,
    Crouch,
    PickUp,
    PutDown,
    Throw,
    Startle,
    Climb,
}

impl Does {
    pub const NAMES: &'static [(&'static str, Does)] = &[
        ("sit", Does::Sit),
        ("crouch", Does::Crouch),
        ("pick_up", Does::PickUp),
        ("put_down", Does::PutDown),
        ("throw", Does::Throw),
        ("startle", Does::Startle),
        ("climb", Does::Climb),
    ];

    /// Seconds it takes to get to its moment, and to be done after it.
    fn takes(self) -> (f64, f64) {
        match self {
            Does::Sit => (0.9, 0.9),
            Does::Crouch => (0.5, 0.6),
            Does::PickUp | Does::PutDown => (0.8, 0.9),
            Does::Throw => (0.8, 1.0),
            Does::Startle => (0.35, 2.4),
            Does::Climb => (0.4, 0.5),
        }
    }
}

/// Something it does.
#[derive(Debug, Clone)]
pub(super) struct Act {
    pub does: Does,
    /// What messages call it.
    pub name: String,
    pub at: f64,
    pub until: f64,
    pub before: f64,
    pub after: f64,
    pub to: Option<Param>,
    /// The same by name, until the film is laid out.
    pub named: Option<String>,
    /// The thing it does it with.
    pub what: Option<String>,
    /// When what it throws lands, and px it rises on its way.
    pub lands: Option<f64>,
    pub arc: Option<f64>,
    /// Seconds before its moment at which a thing it takes is looked at.
    pub early: f64,
    /// Which arms: near, far.
    pub arms: [bool; 2],
    pub carry: Option<P>,
    /// Px between its hands.
    pub apart: Option<f64>,
    pub size: f64,
    pub rungs: f64,
    pub under: bool,
    /// How far it must bend for it, and where what holds its arms is then
    /// (and its turn), once known.
    pub need: OnceLock<Bend>,
    pub there: OnceLock<(P, f64)>,
}

/// What a line may say.
pub(super) const KEYS: &[&str] = &[
    "do", "at", "until", "before", "after", "to", "what", "lands", "arc", "arm", "carry", "apart", "size", "rungs",
    "how",
];

/// Seconds a hand stays with what it takes or leaves.
const GRAB: f64 = 0.08;
/// Just before the moment that counts: where a thing is until a hand has it.
pub(super) const JUST: f64 = 1e-3;

impl Act {
    /// What the item `name` says, on a rig with `params`.
    pub fn of(name: &str, p: &BTreeMap<String, Param>, params: &BTreeMap<String, Param>) -> Result<Act, String> {
        let does = named(Does::NAMES, "`do`", text(p, "do").unwrap_or_default())?;
        let (before, after) = does.takes();
        let at = match (number(p, "at"), does) {
            (Some(at), _) => at,
            // It does so from the start.
            (None, Does::Sit | Does::Crouch) => f64::NEG_INFINITY,
            (None, _) => return Err("`at`: say when, in seconds".into()),
        };
        let until = number(p, "until").unwrap_or(f64::INFINITY);
        if until < at {
            return Err(format!("it ends ({until} s) before it begins ({at} s)"));
        }
        let written = text(p, "to").map(str::to_string);
        let what = text(p, "what").map(str::to_string);
        // (Where a name leads is a param, once that is known.)
        let given = params.get(&format!("{}{name}", super::things::GOES));
        let to = given.or(p.get("to")).filter(|p| !matches!(p, Param::Text(_))).cloned();
        let taken = does == Does::PickUp && what.is_some();
        if to.is_none() && written.is_none() && !taken && matches!(does, Does::PickUp | Does::PutDown | Does::Climb) {
            return Err(match does {
                Does::PickUp => "`what` it picks up (a thing, or a point of it), or `to`: where, [x, y]".into(),
                _ => "`to`: say where, [x, y] or the name of a point".into(),
            });
        }
        let arms = match text(p, "arm") {
            None | Some("near") => [true, false],
            Some("far") => [false, true],
            Some("both") => [true, true],
            Some(s) => return Err(format!("unknown `arm` `{s}` (near | far | both)")),
        };
        Ok(Act {
            does,
            name: name.to_string(),
            at,
            until,
            before: number(p, "before").unwrap_or(before).max(0.0),
            after: number(p, "after").unwrap_or(after).max(0.0),
            to,
            named: written,
            what,
            lands: number(p, "lands"),
            arc: number(p, "arc"),
            early: number(params, super::things::BEFORE).unwrap_or(JUST).max(JUST),
            arms,
            carry: pair(p, "carry"),
            apart: number(p, "apart"),
            size: number(p, "size").unwrap_or(1.0).clamp(0.0, 2.0),
            rungs: number(p, "rungs").unwrap_or(0.0).max(0.0),
            under: text(p, "how") == Some("under"),
            need: OnceLock::new(),
            there: OnceLock::new(),
        })
    }

    /// What messages about a thing it holds call it.
    pub fn label(&self) -> String {
        let name = Does::NAMES.iter().find(|n| n.1 == self.does).map_or("", |n| n.0);
        match self.name.parse::<usize>() {
            // (Without a name of its own it goes by its place.)
            Ok(_) => format!("{name}@{}", self.at),
            Err(_) => self.name.clone(),
        }
    }

    /// How far it got there, and back, at `t`: both 0..1.
    fn on_its_way(&self, t: f64) -> (f64, f64) {
        let part = |t: f64, from: f64, long: f64| match t >= from + long {
            true => 1.0,
            false if t <= from => 0.0,
            false => (t - from) / long,
        };
        (
            part(t, self.at - self.before, self.before),
            part(t, self.until, self.after),
        )
    }

    /// The moment at which where it goes is read: what a hand picks up lies
    /// there until then.
    fn when(&self, t: f64) -> f64 {
        match self.does {
            Does::PickUp => t.min(self.at - self.early),
            _ => t,
        }
    }
}

/// How a value gets from one key to the next.
#[derive(Debug, Clone, Copy)]
enum By {
    /// Easing in and out.
    Both,
    In,
    Out,
}
use By::{Both, In, Out};

/// A value through keys `(when, value, how it goes on)`.
fn keyed(t: f64, keys: &[(f64, f64, By)]) -> f64 {
    let Some(k) = keys.iter().rposition(|k| k.0 <= t) else {
        return keys.first().map_or(0.0, |k| k.1);
    };
    let (a, Some(b)) = (keys[k], keys.get(k + 1)) else {
        return keys[k].1;
    };
    let x = ((t - a.0) / (b.0 - a.0).max(1e-9)).clamp(0.0, 1.0);
    let x = match a.2 {
        Both => smooth(x),
        In => x * x,
        Out => 1.0 - (1.0 - x) * (1.0 - x),
    };
    a.1 + (b.1 - a.1) * x
}

/// Up and down again over 0..1.
fn bump(x: f64) -> f64 {
    (PI * x.clamp(0.0, 1.0)).sin()
}

/// Starts and stops even more softly.
fn soft(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
}

/// A foot that steps from 0 to 1 over 0..1: how far it is, and how high (0..1).
fn step(x: f64) -> (f64, f64) {
    let x = x.clamp(0.0, 1.0);
    (smooth((x / 0.92).min(1.0).powf(1.15)), bump(x.powf(0.8)).powi(2))
}

/// Where a leg stands by itself: its end, and the turn of its foot.
#[derive(Debug, Clone, Copy)]
pub(super) struct Stand {
    pub to: P,
    pub pitch: f64,
}

/// Where a hand is, by what it does.
#[derive(Clone, Copy)]
enum Spot<'a> {
    Free,
    At(&'a Act),
    Carry(&'a Act),
}

impl Rig {
    /// What a figure lacks to do this.
    pub(super) fn lacks(&self, a: &Act) -> Option<String> {
        let p = &self.parts;
        let legs = match a.does {
            Does::Sit | Does::Crouch | Does::Startle | Does::Climb => !p.legs.is_empty(),
            _ => true,
        };
        let arms = match a.does {
            Does::PickUp | Does::PutDown | Does::Throw => (0..2).all(|s| !a.arms[s] || p.arms[s].is_some()),
            Does::Climb => p.arms.iter().all(Option::is_some),
            _ => true,
        };
        let name = Does::NAMES.iter().find(|n| n.1 == a.does).map_or("", |n| n.0);
        match (legs, arms) {
            (true, true) => None,
            (false, _) => Some(format!("`do: {name}` needs legs: say which `leg` a bone is the top of")),
            (_, false) => Some(format!(
                "`do: {name}` needs that arm: a bone named arm_near or arm_far, or with `arm: near | far`, and one under it"
            )),
        }
    }

    /// A place of the scene in the figure's own space.
    fn own(&self, p: &Param, when: f64, t: f64) -> Option<P> {
        let v = p.eval(when)?;
        Some(self.inward([*v.first()?, *v.get(1)?], t))
    }

    /// A joint's own turn that points a bone drawn from `a` to `b` this many
    /// degrees forward of straight down.
    fn points(a: P, b: P, deg: f64) -> f64 {
        FRAC_PI_2 - deg.to_radians() - angle(sub(b, a))
    }

    /// The lengths of the two bones of a leg.
    pub(super) fn leg_bones(&self, b: usize) -> Option<(f64, f64)> {
        let (low, end) = self.lower(b)?;
        let knee = self.bones[low].pivot;
        Some((length(sub(knee, self.bones[b].pivot)), length(sub(end, knee))))
    }

    /// Points an arm (degrees forward of straight down, with the torso).
    fn aim(&self, body: &mut Body, arm: usize, [upper, fore, hand]: [f64; 3], much: f64) {
        let Some((low, end)) = self.lower(arm) else { return };
        let (top, elbow) = (self.bones[arm].pivot, self.bones[low].pivot);
        let aim = Aim {
            upper: Rig::points(top, elbow, upper),
            lower: Rig::points(elbow, end, fore),
            hand: Rig::points(elbow, end, hand),
            much,
        };
        if body.aims[arm].is_none_or(|a| a.much <= much) {
            body.aims[arm] = Some(aim);
        }
    }

    /// Adds what it does at `t` to where its body is, and where its feet are.
    pub(super) fn act(&self, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        for a in &self.acts {
            let (there, back) = a.on_its_way(t);
            match a.does {
                // (It has jumped back for good.)
                Does::Startle => self.startles(a, t, body, stands),
                Does::Throw if t > a.at - a.before && t < a.at + 2.0 * a.after => self.throws(a, t, body, stands),
                Does::Climb if there > 0.0 => self.climbs(a, t, body, stands),
                _ if there <= 0.0 || back >= 1.0 => {}
                Does::Sit => self.sit(a, t, body, stands),
                Does::Crouch => {
                    let much = 0.62 * a.size * soft(there) * (1.0 - soft(back));
                    body.bends = body.bends.or(Bend { much, knees: 1.0 });
                }
                Does::PickUp | Does::PutDown => self.stoops(a, t, body),
                Does::Climb | Does::Throw => {}
            }
        }
    }

    /// Where its hands are by what it does, once its body is.
    pub(super) fn hands(&self, t: f64, body: &mut Body, stands: &[Option<Stand>], bent: Bend) {
        self.rests(t, body, stands, bent);
        for (side, arm) in self.parts.arms.iter().enumerate() {
            if let Some(arm) = *arm {
                self.carries(side, arm, t, body);
            }
        }
    }

    // -- sitting ------------------------------------------------------------

    /// How much it sits, 0..1.
    pub(super) fn sits(&self, t: f64) -> f64 {
        let seated = self.acts.iter().filter(|a| a.does == Does::Sit);
        seated.map(|a| self.seating(a, t).1).fold(0.0, f64::max)
    }

    /// How far its hips are on their way to a seat: across, and down.
    fn seating(&self, a: &Act, t: f64) -> (f64, f64) {
        let (there, back) = a.on_its_way(t);
        let down = (smooth(there / 0.85), soft((there - 0.06) / 0.94));
        let up = (smooth((back - 0.2) / 0.7), soft((back - 0.16) / 0.84));
        (down.0 * (1.0 - up.0), down.1 * (1.0 - up.1))
    }

    /// Where its hips are once it sits, own px.
    fn seat(&self, a: &Act, t: f64) -> P {
        let p = &self.parts;
        let (thigh, shin) = p.legs.first().and_then(|b| self.leg_bones(*b)).unwrap_or((1.0, 1.0));
        let on = a.to.as_ref().and_then(|s| self.own(s, t, t));
        // (No seat said: one as high as its knees, right behind it.)
        let on = on.unwrap_or([p.hip[0] - 0.9 * thigh, -(shin + p.ankle) + self.rump()]);
        [on[0], on[1] - self.rump()]
    }

    /// How far its hips are from what it sits on.
    fn rump(&self) -> f64 {
        let hips = self.parts.legs.first().and_then(|b| self.bones[*b].parent);
        let told = hips.and_then(|b| self.bones[b].tip);
        told.map_or(0.13 * self.parts.leg, |tip| tip[1] - self.parts.hip[1])
    }

    /// Where a leg's end is once it sits, and how far that is from where it
    /// stands.
    fn footing(&self, b: usize, seat: P, stand: Stand) -> (P, f64) {
        let (thigh, shin) = self.leg_bones(b).unwrap_or((1.0, 1.0));
        let hip = add(seat, sub(self.bones[b].pivot, self.parts.hip));
        // Under its knee; on a low seat, further out.
        let high = stand.to[1] - hip[1];
        let out = (thigh * thigh - (high - shin) * (high - shin)).max(0.0).sqrt();
        let low = (1.0 - high / shin).clamp(0.0, 1.0);
        let to = [hip[0] + out + 0.04 * shin + 0.42 * shin * low, stand.to[1]];
        // Feet that are about there stay.
        let far = (to[0] - stand.to[0]).abs() / self.parts.leg.max(1.0);
        (to, smooth((far - 0.1) / 0.12))
    }

    fn sit(&self, a: &Act, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        let (there, back) = a.on_its_way(t);
        let (across, down) = self.seating(a, t);
        let seat = self.seat(a, t);
        let d = sub(seat, self.parts.hip);
        // It gives a little as it lands.
        let land = (t - a.at) / 0.32;
        let give = if a.at.is_finite() {
            0.02 * self.parts.leg * bump(land) * (1.0 - land.clamp(0.0, 1.0))
        } else {
            0.0
        };
        body.whole = add(body.whole, [d[0] * across, d[1] * down + give]);
        body.held_up = body.held_up.max(down);
        // It leans forward to sit down, and before it gets up.
        let mut lean = 0.0;
        if a.at.is_finite() {
            let (s, b) = (a.at - a.before, a.before);
            lean += keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.56 * b, 30.0, Both),
                    (a.at, 9.0, Out),
                    (a.at + 0.28, -3.0, Both),
                    (a.at + 0.7, 0.0, Both),
                ],
            );
        }
        if a.until.is_finite() {
            let (s, b) = (a.until, a.after);
            lean += keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.36 * b, 36.0, Both),
                    (s + 0.74 * b, 16.0, Both),
                    (s + b, 0.0, Both),
                ],
            );
        }
        self.leans(body, lean, 0.6, 0.75);
        for (k, &b) in self.parts.legs.iter().enumerate() {
            let Some(stand) = stands[b] else { continue };
            let (to, moves) = self.footing(b, seat, stand);
            // One foot, then the other; and back before it gets up.
            let late = 0.15 * k as f64;
            let (out, high) = step((there - 0.5 - late) / 0.32);
            let (home, high2) = step((back - 0.5 * late) / 0.26);
            let x = moves * out * (1.0 - home);
            let up = 0.06 * self.parts.leg * moves * (high + high2);
            body.put(
                b,
                End {
                    to: sub(mid(stand.to, to, x), [0.0, up]),
                    much: smooth(there / 0.12) * (1.0 - smooth((back - 0.85) / 0.15)),
                    pitch: Some(0.0),
                },
            );
        }
    }

    /// The place on a leg where an arm rests with an easy bend: on the thigh,
    /// or when that is too near, on the knee or the shin.
    fn rest(&self, side: usize, arm: usize, body: &Body, stands: &[Option<Stand>]) -> Option<P> {
        // (Near arm, near leg.)
        let legs = &self.parts.legs;
        let leg = *legs.iter().rev().nth(side).or(legs.first())?;
        let (thigh, shin) = self.leg_bones(leg)?;
        let foot = body.ends[leg].map_or(stands[leg]?.to, |e| e.to);
        let (hip, _) = self.joint(leg, body, 0.0, [0.0; 2]);
        let bend = self.bones[leg].bend.unwrap_or(1.0);
        let (upper, lower) = two_bones(hip, foot, thigh, shin, bend);
        let way = |a: f64| [a.cos(), a.sin()];
        let knee = add(hip, [way(upper)[0] * thigh, way(upper)[1] * thigh]);
        let over = 0.8 * self.rump();
        // Along the leg, 0..1 the thigh, 1..2 the shin, on its upper side.
        let on = |s: f64| {
            let turn = smooth((s - 0.85) / 0.3);
            let a = upper + toward(upper, lower) * turn;
            let p = match s < 1.0 {
                true => mid(hip, knee, s),
                false => add(
                    knee,
                    [way(lower)[0] * shin * (s - 1.0), way(lower)[1] * shin * (s - 1.0)],
                ),
            };
            [p[0] + a.sin() * over, p[1] - a.cos() * over]
        };
        let shoulder = self.joint(arm, body, 0.0, [0.0; 2]).0;
        let easy = |s: f64| length(sub(on(s), shoulder)) - 0.76 * self.parts.arm;
        let (from, to) = (0.5, 1.55);
        const STEPS: usize = 21;
        let at = |k: usize| from + (to - from) * k as f64 / STEPS as f64;
        let Some(k) = (0..=STEPS).find(|k| easy(at(*k)) >= 0.0) else {
            return Some(on(to));
        };
        if k == 0 {
            return Some(on(from));
        }
        let (a, b) = (easy(at(k - 1)), easy(at(k)));
        let f = if b > a { -a / (b - a) } else { 1.0 };
        Some(on(at(k - 1) + (at(k) - at(k - 1)) * f))
    }

    /// Hands with nothing to do rest on its legs as it sits, or stoops low.
    fn rests(&self, t: f64, body: &mut Body, stands: &[Option<Stand>], bent: Bend) {
        let mut much = smooth((bent.much * bent.knees - 0.4) / 0.35);
        for a in self.acts.iter().filter(|a| a.does == Does::Sit) {
            let (there, back) = a.on_its_way(t);
            much = much.max(smooth((there - 0.45) / 0.5) * (1.0 - smooth((back - 0.3) / 0.35)));
        }
        if much <= 0.0 {
            return;
        }
        for (side, arm) in self.parts.arms.iter().enumerate() {
            let Some(arm) = arm.filter(|a| body.ends[*a].is_none()) else {
                continue;
            };
            if let Some(to) = self.rest(side, arm, body, stands) {
                let pitch = None;
                body.put(arm, End { to, much, pitch });
            }
        }
    }

    /// Leans it `deg` forward; its head and arms keep `head` and `arms` of
    /// that back.
    fn leans(&self, body: &mut Body, deg: f64, head: f64, arms: f64) {
        let r = deg.to_radians();
        for &(b, much) in &self.parts.spine {
            body.turn[b] += r * much;
        }
        if let Some(h) = self.parts.head {
            body.turn[h] -= head * r;
        }
        for &b in self.parts.arms.iter().flatten() {
            body.turn[b] -= arms * r;
        }
    }

    // -- picking up, putting down, carrying ---------------------------------

    /// How far it must bend for its hands to get there.
    fn need(&self, a: &Act) -> Bend {
        *a.need.get_or_init(|| {
            let mut body = self.posed(a.at);
            let stands = self.stands(a.at, &body);
            for s in self.acts.iter().filter(|s| s.does == Does::Sit) {
                let (there, back) = s.on_its_way(a.at);
                if there > 0.0 && back < 1.0 {
                    self.sit(s, a.at, &mut body, &stands);
                }
            }
            let to = |side| self.grip(a, side, a.at);
            let of = |side: usize| Some(self.bend(self.parts.arms[side]?, to(side)?, &body, a.at, 0.91, true));
            let arms = (0..2).filter(|s| a.arms[*s]).filter_map(of);
            arms.fold(Bend::default(), Bend::or)
        })
    }

    /// Where a thing is taken or left, own px.
    fn middle(&self, a: &Act, t: f64) -> Option<P> {
        self.own(a.to.as_ref()?, a.when(t), t)
    }

    /// Where a hand takes or leaves it.
    fn grip(&self, a: &Act, side: usize, t: f64) -> Option<P> {
        Some(add(self.middle(a, t)?, self.side(a, side)))
    }

    /// Where a hand is beside the near one, on a thing two hands hold (it is
    /// kept level).
    fn side(&self, a: &Act, side: usize) -> P {
        match a.arms == [true, true] && side == 1 {
            true => [a.apart.unwrap_or(0.2 * self.parts.arm), 0.0],
            false => [0.0; 2],
        }
    }

    fn stoops(&self, a: &Act, t: f64, body: &mut Body) {
        let need = self.need(a);
        let much = keyed(
            t,
            &[
                (a.at - 0.95 * a.before, 0.0, Both),
                (a.at - 0.03, 1.0, Both),
                (a.at + GRAB + 0.08 * a.after, 1.0, Both),
                (a.at + GRAB + 0.95 * a.after, 0.0, Both),
            ],
        );
        body.bends = body.bends.or(need.times(much));
        // It looks where its hand goes, first.
        let look = keyed(
            t,
            &[
                (a.at - a.before - 0.12, 0.0, Both),
                (a.at - a.before + 0.16, 1.0, Both),
                (a.at + 0.2, 1.0, Both),
                (a.at + 0.65, 0.0, Both),
            ],
        );
        if let Some(to) = a.to.as_ref().and_then(|p| self.own(p, a.when(t), t)) {
            body.look(to, look);
        }
    }

    /// Where a thing it carries is, beside what holds its arms.
    fn carry(&self, a: &Act, arm: usize) -> P {
        let long = self.parts.arm;
        let to = match a.arms == [true, true] {
            // (Its middle in front of it.)
            true => [0.55 * long - 0.5 * self.side(a, 1)[0], 0.54 * long],
            false => [0.5 * long, 0.58 * long],
        };
        let p = a.carry.unwrap_or(add(self.bones[arm].pivot, to));
        self.bones[arm].parent.map_or(p, |b| sub(p, self.bones[b].pivot))
    }

    /// Where what holds an arm is, and its turn.
    fn holder(&self, arm: usize, body: &Body) -> (P, f64) {
        match self.bones[arm].parent {
            None => (body.whole, 0.0),
            Some(b) => self.joint(b, body, 0.0, [0.0; 2]),
        }
    }

    /// Where a hand is at `t`, by all it does with it.
    fn carries(&self, side: usize, arm: usize, t: f64, body: &mut Body) {
        fn go<'a>(keys: &mut Vec<(f64, Spot<'a>)>, t: f64, s: Spot<'a>) {
            let t = keys.last().map_or(t, |k| t.max(k.0));
            keys.push((t, s));
        }
        // One thing after another.
        let mut keys: Vec<(f64, Spot)> = Vec::new();
        for a in self.acts.iter().filter(|a| a.arms[side]) {
            let was = keys.last().map_or(Spot::Free, |k| k.1);
            match a.does {
                Does::PickUp | Does::PutDown => {
                    go(&mut keys, a.at - 0.82 * a.before, was);
                    go(&mut keys, a.at, Spot::At(a));
                    go(&mut keys, a.at + GRAB, Spot::At(a));
                }
                Does::Throw => {
                    go(&mut keys, a.at - a.before, was);
                    go(&mut keys, a.at - 0.7 * a.before, Spot::Free);
                }
                _ => {}
            }
            match a.does {
                Does::PickUp => {
                    go(&mut keys, a.at + GRAB + a.after, Spot::Carry(a));
                    if a.until.is_finite() {
                        go(&mut keys, a.until, Spot::Carry(a));
                        go(&mut keys, a.until + 0.5, Spot::Free);
                    }
                }
                Does::PutDown => go(&mut keys, a.at + GRAB + 0.7 * a.after, Spot::Free),
                _ => {}
            }
        }
        let Some(k) = keys.iter().rposition(|k| k.0 <= t) else {
            return;
        };
        let (from, to) = (keys[k], keys.get(k + 1).copied().unwrap_or(keys[k]));
        let u = match to.0 > from.0 {
            true => smooth((t - from.0) / (to.0 - from.0)),
            false => 1.0,
        };
        let now = self.holder(arm, body);
        let on = |p: P| add(now.0, turned(p, now.1));
        // Where the near hand is (or the only one), and this one beside it.
        let at = |s: Spot| match s {
            Spot::Free => None,
            Spot::At(a) => Some((self.middle(a, t)?, self.side(a, side))),
            Spot::Carry(a) => Some((on(self.carry(a, arm)), self.side(a, side))),
        };
        // Between a place and where it carries things its hand keeps to its
        // chest, whatever that does: always within reach.
        let along = |act: &Act, place: P, q: P, u: f64| {
            let there = act.there.get_or_init(|| self.holder(arm, &self.trunk(act.at, true).0));
            let of = |p: P, (at, turn): (P, f64)| turned(sub(p, at), -turn);
            on(mid(of(place, *there), of(q, now), u))
        };
        let ((p, beside), much) = match (at(from.1), at(to.1)) {
            (Some(a), Some(b)) => {
                let p = match (from.1, to.1) {
                    (Spot::At(act), Spot::Carry(_)) => along(act, a.0, b.0, u),
                    (Spot::Carry(_), Spot::At(act)) => along(act, b.0, a.0, 1.0 - u),
                    _ => mid(a.0, b.0, u),
                };
                ((p, mid(a.1, b.1, u)), 1.0)
            }
            (Some(a), None) => (a, 1.0 - u),
            (None, Some(b)) => (b, u),
            (None, None) => return,
        };
        let pitch = None;
        let to = add(p, beside);
        body.put(arm, End { to, much, pitch });
    }

    // -- throwing -----------------------------------------------------------

    fn throws(&self, a: &Act, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        let (w, r) = (a.before.max(0.1), a.after.max(0.1) / 1.3);
        let (s, at) = (a.at - w, a.at);
        let tall = self.parts.leg + self.parts.ankle;
        let much = smooth((t - s) / (0.22 * w)) * (1.0 - smooth((t - at - 0.95 * r) / (0.35 * r)));
        let (go, by, torso, head, arm, other, stride);
        if a.under {
            torso = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.5 * w, 14.0, Both),
                    (at, 6.0, Out),
                    (at + 0.35 * r, -4.0, Both),
                    (at + r, 0.0, Both),
                ],
            );
            head = -0.6 * torso;
            by = [
                keyed(
                    t,
                    &[
                        (s, 0.0, Both),
                        (s + 0.5 * w, -0.05, Both),
                        (at, 0.08, Out),
                        (at + r, 0.0, Both),
                    ],
                ),
                keyed(
                    t,
                    &[
                        (s, 0.0, Both),
                        (s + 0.5 * w, 0.08, Both),
                        (at, 0.02, Both),
                        (at + r, 0.0, Both),
                    ],
                ),
            ];
            let upper = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.5 * w, -48.0, In),
                    (at, 58.0, Out),
                    (at + 0.4 * r, 96.0, Both),
                    (at + 1.2 * r, 4.0, Both),
                ],
            );
            let fore = keyed(
                t,
                &[
                    (s, 10.0, Both),
                    (s + 0.5 * w, -34.0, In),
                    (at, 66.0, Out),
                    (at + 0.4 * r, 116.0, Both),
                    (at + 1.2 * r, 16.0, Both),
                ],
            );
            arm = [upper, fore, fore + 10.0];
            let u = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.5 * w, 22.0, Both),
                    (at, -24.0, Both),
                    (at + r, 0.0, Both),
                ],
            );
            other = [u, u + 16.0, u + 16.0];
            (go, stride) = ((0.3, 0.34), 0.22);
        } else {
            torso = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.42 * w, -10.0, Both),
                    (s + 0.8 * w, -9.0, Both),
                    (at - 0.12 * w, -2.0, In),
                    (at, 24.0, Out),
                    (at + 0.4 * r, 36.0, Both),
                    (at + 1.3 * r, 0.0, Both),
                ],
            );
            head = keyed(
                t,
                &[
                    (s, 0.0, Both),
                    (s + 0.42 * w, 8.0, Both),
                    (s + 0.8 * w, 6.0, Both),
                    (at, -16.0, Both),
                    (at + 0.4 * r, -28.0, Both),
                    (at + 1.3 * r, 0.0, Both),
                ],
            );
            by = [
                keyed(
                    t,
                    &[
                        (s, 0.0, Both),
                        (s + 0.4 * w, -0.1, Both),
                        (s + 0.78 * w, 0.12, Both),
                        (at, 0.22, Out),
                        (at + 0.5 * r, 0.27, Both),
                        (at + 1.35 * r, 0.0, Both),
                    ],
                ),
                keyed(
                    t,
                    &[
                        (s - 0.1 * w, 0.0, Both),
                        (s + 0.4 * w, 0.04, Both),
                        (s + 0.78 * w, 0.1, Both),
                        (at + 0.15 * w, 0.13, Both),
                        (at + 0.6 * r, 0.06, Both),
                        (at + 1.3 * r, 0.0, Both),
                    ],
                ),
            ];
            // The arm goes once round: back, up behind, over the top, down in
            // front; the forearm lags, then snaps straight.
            let upper = keyed(
                t,
                &[
                    (s, 5.0, Both),
                    (s + 0.38 * w, -55.0, Both),
                    (s + 0.78 * w, -85.0, Both),
                    (at - 0.16 * w, -112.0, In),
                    (at, -196.0, Out),
                    (at + 0.35 * r, -305.0, Both),
                    (at + 1.2 * r, -352.0, Both),
                ],
            );
            let fore = keyed(
                t,
                &[
                    (s, 20.0, Both),
                    (s + 0.38 * w, -48.0, Both),
                    (s + 0.78 * w, -182.0, Both),
                    (at - 0.16 * w, -150.0, In),
                    (at, -202.0, Out),
                    (at + 0.35 * r, -285.0, Both),
                    (at + 1.2 * r, -340.0, Both),
                ],
            );
            let hand = keyed(
                t,
                &[
                    (s, 5.0, Both),
                    (s + 0.78 * w, -15.0, Both),
                    (at - 0.06 * w, -38.0, In),
                    (at + 0.05 * w, 30.0, Out),
                    (at + 0.6 * r, 8.0, Both),
                ],
            );
            arm = [upper, fore, fore + hand];
            // The other arm points where it goes, then tucks in.
            let u = keyed(
                t,
                &[
                    (s, 3.0, Both),
                    (s + 0.5 * w, 80.0, Both),
                    (s + 0.82 * w, 74.0, Both),
                    (at - 0.05 * w, 40.0, In),
                    (at + 0.25 * r, -5.0, Both),
                    (at + 0.6 * r, -15.0, Both),
                    (at + 1.3 * r, 4.0, Both),
                ],
            );
            let f = keyed(
                t,
                &[
                    (s, 12.0, Both),
                    (s + 0.5 * w, 10.0, Both),
                    (s + 0.82 * w, 14.0, Both),
                    (at + 0.1 * w, 85.0, Both),
                    (at + 0.6 * r, 60.0, Both),
                    (at + 1.3 * r, 14.0, Both),
                ],
            );
            other = [u, u + f, u + f];
            (go, stride) = ((0.42, 0.36), 0.5);
        }
        let k = a.size;
        self.leans(body, torso * k, 0.0, 0.0);
        if let Some(h) = self.parts.head {
            body.turn[h] += (head * k).to_radians();
        }
        let standing = 1.0 - body.held_up;
        body.whole = add(body.whole, [by[0] * tall * k * standing, by[1] * tall * k * standing]);
        for side in 0..2 {
            let Some(arm_) = self.parts.arms[side] else { continue };
            if a.arms[side] {
                self.aim(body, arm_, arm, much);
            } else if !self.busy(side, t) {
                self.aim(body, arm_, other, much);
            }
        }
        // It steps into it, and back; the foot behind comes up on its toes.
        if standing <= 0.0 || self.parts.legs.len() != 2 {
            return;
        }
        for (i, &b) in self.parts.legs.iter().enumerate() {
            let Some(stand) = stands[b] else { continue };
            let end = if i == 0 {
                let (out, high) = step((t - s - go.0 * w) / (go.1 * w));
                let (home, high2) = step((t - at - 0.7 * r) / (0.5 * r));
                let x = stride * tall * k * out * (1.0 - home);
                End {
                    to: add(stand.to, [x, -0.1 * tall * k * (high + high2)]),
                    much: smooth((t - s) / (0.1 * w)) * (1.0 - smooth((t - at - 1.25 * r) / (0.2 * r))),
                    pitch: Some(stand.pitch),
                }
            } else {
                let up = smooth((t - s - 0.7 * w) / (0.3 * w)) * (1.0 - smooth((t - at - 0.5 * r) / (0.5 * r)));
                let pitch = (32.0 * k * up * if a.under { 0.4 } else { 1.0 }).to_radians();
                End {
                    to: add(stand.to, self.rolled(b, pitch)),
                    much: smooth((t - s) / (0.1 * w)) * (1.0 - smooth((t - at - 1.25 * r) / (0.2 * r))),
                    pitch: Some(stand.pitch + pitch),
                }
            };
            body.put(b, end);
        }
    }

    /// Whether a hand holds something at `t`, or is on its way to.
    fn busy(&self, side: usize, t: f64) -> bool {
        let mut on = false;
        for a in self.acts.iter().filter(|a| a.arms[side]) {
            match a.does {
                Does::PickUp if t >= a.at - a.before => on = t < a.until,
                Does::PutDown if t >= a.at + a.after => on = false,
                Does::Throw if t >= a.at => on = false,
                _ => {}
            }
        }
        on
    }

    /// Whether a hand has something in it at `t`, or holds on.
    pub(super) fn has(&self, side: usize, t: f64) -> bool {
        let mut has = false;
        for a in &self.acts {
            match a.does {
                Does::Climb if t >= a.at - 0.1 => return true,
                _ if !a.arms[side] || t < a.at => {}
                Does::PickUp => has = t < a.until,
                Does::PutDown | Does::Throw => has = false,
                _ => {}
            }
        }
        has
    }

    // -- starting back ------------------------------------------------------

    fn startles(&self, a: &Act, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        let seen = a.at - a.before;
        if t <= seen {
            return;
        }
        let tall = self.parts.leg + self.parts.ankle;
        // A small one only starts; a big one jumps back.
        let jump = smooth((a.size - 0.2) / 0.3) * (1.0 - body.held_up);
        let (back, high) = (0.8 * a.size * tall * jump, 0.2 * a.size * tall * jump);
        let air = 0.46 * a.size.sqrt() * jump;
        let (at, land) = (a.at, a.at + air);
        let k = a.before / 0.35;
        let done = land + a.after;
        let u = match air > 0.0 {
            true => ((t - at) / air).clamp(0.0, 1.0),
            false if t < at => 0.0,
            false => 1.0,
        };
        // It gathers itself, is off the ground, lands on soft knees.
        let gone = keyed(t, &[(seen, 0.0, Both), (at - 0.18 * k, -0.03, Both), (at, -0.06, Both)]) * tall;
        let settle = keyed(
            t,
            &[
                (land, -0.06, Out),
                (land + 0.35, -0.11, Both),
                (land + 1.0, -0.06, Both),
                (done, 0.0, Both),
            ],
        ) * tall;
        let x = if t < land { gone } else { settle } - back * u;
        let dip = keyed(
            t,
            &[(at - 0.2 * k, 0.0, Both), (at - 0.05 * k, 0.15, In), (at, 0.0, Both)],
        );
        let soft_knees = keyed(
            t,
            &[
                (land, 0.0, Out),
                (land + 0.1, 0.16, Both),
                (land + 0.45, 0.05, Both),
                (land + 1.2, 0.03, Both),
                (done, 0.0, Both),
            ],
        );
        let y = (dip + soft_knees) * tall * (0.3 + 0.7 * jump) * (1.0 - body.held_up);
        let up = high * 4.0 * u * (1.0 - u);
        body.whole = add(body.whole, [x * (1.0 - body.held_up), y - up]);
        for &b in &self.parts.legs {
            let Some(stand) = stands[b] else { continue };
            let to = if u <= 0.0 {
                stand.to
            } else if u >= 1.0 {
                add(stand.to, [-back, 0.0])
            } else {
                // Along with the body, pulled up a little.
                let tuck = 0.13 * tall * jump * bump(u).powf(1.5);
                add(stand.to, [-back * u, -up - tuck])
            };
            let toes = 16.0 * jump * bump(u);
            body.put(
                b,
                End {
                    to,
                    much: smooth((t - seen) / 0.1),
                    pitch: Some(stand.pitch + toes.to_radians()),
                },
            );
        }
        let m = 0.35 + 0.65 * a.size.min(1.0);
        let torso = keyed(
            t,
            &[
                (seen, 0.0, Out),
                (seen + 0.15, 5.0, Both),
                (at - 0.05 * k, -6.0, Both),
                (at + 0.5 * air + 0.05, -16.0, Both),
                (land + 0.1, 7.0, Out),
                (land + 0.5, -5.0, Both),
                (land + 1.5, 0.0, Both),
            ],
        );
        self.leans(body, torso * m, 0.4, 0.0);
        let on = smooth((t - seen - 0.06) / 0.2) * (1.0 - smooth((t - done + 0.7) / 0.7));
        let lines = [(0.0, 120.0, 52.0, 30.0), (0.03, 106.0, 45.0, 26.0)];
        for (side, (late, top, then, last)) in lines.into_iter().enumerate() {
            let Some(arm) = self.parts.arms[side].filter(|_| !self.busy(side, t)) else {
                continue;
            };
            let t = t - late;
            let upper = keyed(
                t,
                &[
                    (seen + 0.06, 4.0, Both),
                    (at - 0.04 * k, 25.0, Out),
                    (at + 0.6 * air + 0.04, top * m, Both),
                    (land + 0.28, then, Both),
                    (land + 0.85, last, Both),
                ],
            );
            let elbow = keyed(
                t,
                &[
                    (seen + 0.06, 12.0, Both),
                    (at - 0.04 * k, 70.0, Out),
                    (at + 0.6 * air + 0.04, 38.0, Both),
                    (land + 0.28, 86.0, Both),
                    (land + 0.85, 94.0, Both),
                ],
            );
            let wrist = keyed(t, &[(at, -10.0, Both), (land + 0.4, 25.0, Both)]);
            self.aim(body, arm, [upper, upper + elbow, upper + elbow + wrist], on);
        }
        let look = keyed(
            t,
            &[
                (seen, 0.0, Out),
                (seen + 0.12, 1.0, Both),
                (done - 0.8, 1.0, Both),
                (done, 0.0, Both),
            ],
        );
        match a.to.as_ref().and_then(|p| self.own(p, t, t)) {
            Some(p) => body.look(p, look),
            None => {
                if let Some(h) = self.parts.head {
                    body.turn[h] += (8.0 * look * m).to_radians();
                }
            }
        }
        body.eyes = body.eyes.max(look);
        body.mouth = body.mouth.max(
            m * keyed(
                t,
                &[
                    (at - 0.1, 0.0, Out),
                    (at + 0.1, 0.8, Both),
                    (land + 0.5, 0.35, Both),
                    (land + 1.5, 0.0, Both),
                ],
            ),
        );
    }

    // -- climbing -----------------------------------------------------------

    fn climbs(&self, a: &Act, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        let Some(to) = a.to.as_ref().and_then(|p| self.own(p, t, t)) else {
            return;
        };
        let p = &self.parts;
        let tall = p.leg + p.ankle;
        let Some(shoulder) = p.arms.iter().flatten().next().map(|b| self.bones[*b].pivot) else {
            return;
        };
        // How far each limb goes at a time; on a ladder, whole rungs.
        let lean = 14f64.to_radians();
        let body_up = (p.hip[1] - shoulder[1]) * lean.cos();
        let hips = [to[0] - 0.5 * tall, -1.02 * tall];
        let side = to[0] - (hips[0] + (p.hip[1] - shoulder[1]) * lean.sin());
        let most = ((0.95 * p.arm).powi(2) - side * side).max(0.0).sqrt().min(0.64 * tall);
        let first = hips[1] - body_up - most;
        let mut each = 0.36 * tall;
        let high = (first - to[1]).max(0.0);
        // Where the near hand first holds on, lower than it ever reaches; the
        // far one is half a round ahead.
        let (start, rounds);
        if a.rungs > 0.0 {
            each = 2.0 * a.rungs * (each / (2.0 * a.rungs)).round().max(1.0);
            let y = first + 0.75 * each;
            start = to[1] + ((y - to[1]) / a.rungs).ceil() * a.rungs;
            rounds = ((2.0 * ((start - to[1]) / each - 0.5)).round() / 2.0).max(0.5);
        } else {
            rounds = ((2.0 * (high / each + 0.25)).round() / 2.0).max(0.5);
            each = high / (rounds - 0.25);
            start = first + 0.75 * each;
        }
        let on = a.at + 0.3;
        let each_round = match a.until.is_finite() {
            true => ((a.until - on) / rounds).max(0.05),
            false => 0.85,
        };
        let c = ((t - on) / each_round).clamp(0.0, rounds);
        // A limb holds on while the body goes past it, then takes the next.
        const TAKES: f64 = 0.3;
        let risen = |phase: f64| {
            let of = |x: f64| x.floor() + smooth(x.rem_euclid(1.0) / TAKES);
            of(c + phase) - of(phase)
        };
        let away = |phase: f64| bump(smooth((c + phase).rem_euclid(1.0) / TAKES));
        let hop = smooth((t - a.at + 0.02) / 0.32);
        let dip = tall
            * keyed(
                t,
                &[
                    (a.at - 0.35, 0.0, Both),
                    (a.at - 0.06, 0.1, Out),
                    (a.at + 0.12, -0.06, Both),
                    (on, 0.0, Both),
                ],
            );
        let pull = (2.0 * TAU * c).sin();
        let up = [hips[0] + 0.01 * tall * pull, hips[1] - each * (c - 0.05 * pull)];
        let d = sub(up, p.hip);
        body.whole = add(body.whole, [d[0] * hop, d[1] * hop + dip]);
        body.held_up = body.held_up.max(hop);
        let sway = 3.0 * (2.0 * TAU * c + 0.6).sin();
        self.leans(body, (14.0 + sway) * hop, 0.0, 0.0);
        if let Some(h) = p.head {
            let looks = smooth((t - a.at + a.before) / 0.35);
            body.turn[h] -= (24.0 * looks).to_radians();
        }
        // A rung is at `to`, and so on down.
        let rung = |y: f64| match a.rungs > 0.0 {
            true => to[1] + ((y - to[1]) / a.rungs).round() * a.rungs,
            false => y,
        };
        for (i, &b) in p.legs.iter().enumerate() {
            let Some(stand) = stands[b] else { continue };
            let phase = 0.5 * (i % 2) as f64;
            // The ball of the foot presses on it; on a rung it stands.
            let pitch: f64 = if a.rungs > 0.0 { -0.15 } else { -0.75 };
            let (toe, _) = self.sole(b).unwrap_or((0.0, 0.0));
            let foot = turned([0.8 * toe, p.ankle], pitch);
            let y = rung(hips[1] + 0.74 * tall) - if i % 2 == 1 { 0.5 * each } else { 0.0 };
            let x = to[0] - foot[0] - 0.1 * tall * away(phase);
            let y = y - foot[1] + if a.rungs > 0.0 { 0.0 } else { 0.5 * foot[1] };
            let at = mid(stand.to, [x, y - each * risen(phase)], hop);
            body.put(
                b,
                End {
                    to: sub(at, [0.0, 0.12 * tall * bump(hop)]),
                    much: smooth((t - a.at + a.before) / 0.1),
                    pitch: Some(pitch * hop),
                },
            );
        }
        let takes = smooth((t - a.at + a.before) / (a.before - 0.04).max(0.1));
        for (i, arm) in p.arms.iter().enumerate() {
            let Some(arm) = *arm else { continue };
            let phase = 0.5 * i as f64;
            let y = start - if i == 1 { 0.5 * each } else { 0.0 } - each * risen(phase);
            let x = to[0] + 0.02 * tall - 0.07 * tall * away(phase);
            body.put(
                arm,
                End {
                    to: [x, y],
                    much: takes,
                    pitch: None,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{close, person, spot};
    use super::*;

    const PALM: P = [0.0, -90.0];

    /// The person of the rig's own tests, with a second arm, and feet that
    /// turn, doing this.
    fn does(params: &str, acts: &str) -> Rig {
        let mut n = person(params);
        let more: Vec<Item> = serde_json::from_str(&format!(
            r#"[{{"id":"arm_f","parent":"torso","pivot":[0,-150],"source":"a","arm":"far"}},
            {{"id":"fore_f","parent":"arm_f","pivot":[0,-120],"tip":[0,-90],"source":"a"}},
            {{"id":"foot_f","parent":"shin_f","pivot":[0,0],"source":"a"}},{acts}]"#
        ))
        .unwrap();
        n.items.extend(more);
        let (rig, bad) = Rig::of(&n);
        assert!(bad.is_empty(), "{bad:?}");
        rig.unwrap()
    }

    fn near(r: &Rig, t: f64) -> P {
        spot(r, "fore", PALM, t)
    }

    fn far(r: &Rig, t: f64) -> P {
        spot(r, "fore_f", PALM, t)
    }

    fn feet(r: &Rig, t: f64) -> [P; 2] {
        [spot(r, "shin_f", [0.0; 2], t), spot(r, "shin_n", [0.0; 2], t)]
    }

    /// Nothing jumps from one moment to the next.
    fn flows(r: &Rig, from: f64, to: f64, most: f64) {
        let ends = |t: f64| {
            let [a, b] = feet(r, t);
            [near(r, t), far(r, t), a, b, spot(r, "head", [0.0, -170.0], t)]
        };
        let step = 1.0 / 480.0;
        let mut was = ends(from);
        for k in 1..((to - from) / step) as usize {
            let t = from + step * k as f64;
            let now = ends(t);
            for (i, (a, b)) in was.iter().zip(&now).enumerate() {
                let d = length(sub(*a, *b));
                assert!(d < most, "end {i} at {t}: {d}");
            }
            was = now;
        }
    }

    #[test]
    fn it_sits_down_on_a_seat_and_gets_up() {
        for gait in ["none", "idle"] {
            let r = does(
                &format!(r#""gait":"{gait}","position":[500,800]"#),
                r#"{"do":"sit","at":2,"until":4,"to":[452,750]}"#,
            );
            let hip = |t: f64| spot(&r, "hips", [0.0, -100.0], t);
            close(hip(0.5), [500.0, 700.0], 0.2);
            for t in [2.4, 3.0, 3.9] {
                close(hip(t), [452.0, 737.0], 0.3);
                // Its feet stay where it stood, its hands lie on its legs.
                for foot in feet(&r, t) {
                    close(foot, [500.0, 800.0], 0.3);
                }
            }
            let hand = near(&r, 3.0);
            assert!(
                (715.0..745.0).contains(&hand[1]) && (455.0..505.0).contains(&hand[0]),
                "{hand:?}"
            );
            close(hip(5.0), [500.0, 700.0], 0.3);
            close(near(&r, 5.2), [500.0, 710.0], 0.5);
            flows(&r, 0.8, 5.2, 1.5);
        }
        // From the start, where there is no room for its feet under it: they
        // are ahead of the seat.
        let r = does("", r#"{"do":"sit","to":[0,-60]}"#);
        close(spot(&r, "hips", [0.0, -100.0], 0.0), [0.0, -73.0], 0.1);
        for foot in feet(&r, 0.0) {
            assert!(foot[0] > 35.0 && foot[1].abs() < 0.1, "{foot:?}");
        }
    }

    #[test]
    fn a_hand_takes_a_thing_carries_it_and_puts_it_down() {
        for (gait, flip) in [("none", false), ("idle", true)] {
            let s = if flip { -1.0 } else { 1.0 };
            let (a, b) = ([300.0 + s * 45.0, 490.0], [300.0 + s * 60.0, 420.0]);
            let r = does(
                &format!(r#""gait":"{gait}","flip":{flip},"position":[300,500]"#),
                &format!(
                    r#"{{"do":"pick_up","at":2,"to":[{},{}]}},{{"do":"put_down","at":5,"to":[{},{}]}}"#,
                    a[0], a[1], b[0], b[1]
                ),
            );
            close(near(&r, 0.5), [300.0, 410.0], 0.2);
            for t in [2.0, 2.05] {
                close(near(&r, t), a, 0.3);
            }
            // It stands again, with the thing in front of it.
            close(spot(&r, "head", [0.0, -160.0], 3.4), [300.0, 340.0], 1.0);
            let held = near(&r, 3.6);
            assert!(
                s * (held[0] - 300.0) > 20.0 && (370.0..420.0).contains(&held[1]),
                "{held:?}"
            );
            for t in [5.0, 5.05] {
                close(near(&r, t), b, 0.3);
            }
            close(near(&r, 7.0), [300.0, 410.0], 0.4);
            for k in 0..140 {
                for foot in feet(&r, 0.05 * k as f64) {
                    close(foot, [300.0, 500.0], 0.6);
                }
            }
            flows(&r, 0.8, 7.0, 2.5);
        }
    }

    #[test]
    fn two_hands_hold_one_thing() {
        let r = does(
            "",
            r#"{"do":"pick_up","at":2,"until":4,"to":[33,-20],"arm":"both","apart":24},
               {"do":"pick_up","at":7,"to":[40,-100],"arm":"far"}"#,
        );
        close(near(&r, 2.0), [33.0, -20.0], 0.3);
        close(far(&r, 2.0), [57.0, -20.0], 0.3);
        for k in 0..100 {
            let t = 2.0 + 0.02 * k as f64;
            let d = sub(far(&r, t), near(&r, t));
            // (It is kept level.)
            close(d, [24.0, 0.0], 0.5);
        }
        close(near(&r, 5.0), [0.0, -90.0], 0.3);
        close(far(&r, 7.0), [40.0, -100.0], 0.3);
        close(near(&r, 7.0), [0.0, -90.0], 14.0);
        flows(&r, 0.8, 8.5, 2.5);
    }

    #[test]
    fn a_throw_winds_up_lets_go_in_front_and_ends_where_it_began() {
        for how in ["over", "under"] {
            let r = does(r#""gait":"idle""#, &format!(r#"{{"do":"throw","at":2,"how":"{how}"}}"#));
            let shoulder = |t: f64| spot(&r, "arm", [0.0, -150.0], t);
            let speed = |t: f64| length(sub(near(&r, t + 0.01), near(&r, t - 0.01))) / 0.02;
            let back = (0..80).map(|k| sub(near(&r, 1.2 + 0.01 * k as f64), shoulder(1.2 + 0.01 * k as f64))[0]);
            assert!(back.fold(f64::MAX, f64::min) < -30.0, "{how}");
            let d = sub(near(&r, 2.0), shoulder(2.0));
            assert!(d[0] > 10.0, "{how}: {d:?}");
            assert!((d[1] < 0.0) == (how == "over"), "{how}: {d:?}");
            assert!(
                speed(2.0) > 250.0 && speed(2.0) > 2.0 * speed(1.5),
                "{how}: {}",
                speed(2.0)
            );
            close(near(&r, 3.6), [0.0, -90.0], 1.0);
            for foot in feet(&r, 3.6) {
                close(foot, [0.0, 0.0], 0.1);
            }
            flows(&r, 1.0, 3.6, 5.0);
        }
    }

    #[test]
    fn it_jumps_back_startled_and_stays_there() {
        let r = does(r#""gait":"idle""#, r#"{"do":"startle","at":1,"to":[100,0]}"#);
        let lowest = |t: f64| feet(&r, t).iter().map(|f| f[1]).fold(f64::MIN, f64::max);
        assert!(lowest(1.2) < -10.0, "{}", lowest(1.2));
        assert!(near(&r, 1.3)[1] < -130.0);
        for t in [1.6, 2.5, 6.0] {
            for foot in feet(&r, t) {
                close(foot, [-80.0, 0.0], 0.1);
            }
        }
        close(near(&r, 6.0), [-80.0, -90.0], 1.0);
        flows(&r, 0.4, 6.0, 4.0);
        // A little one stays where it stands.
        let r = does("", r#"{"do":"startle","at":1,"size":0.2}"#);
        for k in 0..60 {
            for foot in feet(&r, 0.1 * k as f64) {
                close(foot, [0.0, 0.0], 0.5);
            }
        }
        flows(&r, 0.4, 5.0, 2.0);
    }

    #[test]
    fn it_climbs_hand_over_hand() {
        for (rungs, to) in [("", -420.0), (r#","rungs":20"#, -420.0)] {
            let r = does(
                r#""gait":"idle""#,
                &format!(r#"{{"do":"climb","at":1,"until":6,"to":[45,{to}]{rungs}}}"#),
            );
            let hands = |t: f64| [near(&r, t), far(&r, t)];
            let top = hands(7.0).iter().map(|h| h[1]).fold(f64::MAX, f64::min);
            assert!((top - to).abs() < 12.0, "{top}");
            // While a hand holds on, it stays: at every moment one does.
            for k in 0..480 {
                let t = 1.4 + 0.0095 * k as f64;
                let (a, b) = (hands(t), hands(t + 0.0095));
                let least = (0..2).map(|i| length(sub(a[i], b[i]))).fold(f64::MAX, f64::min);
                assert!(least < 0.2, "at {t}: {least}");
            }
            if !rungs.is_empty() {
                for h in hands(7.0) {
                    let off = (h[1] - to).rem_euclid(20.0);
                    assert!(off.min(20.0 - off) < 0.5, "{h:?}");
                }
            }
            flows(&r, 0.2, 7.0, 3.0);
        }
    }

    #[test]
    fn what_it_cannot_do_is_said() {
        let of = |items: &str| {
            let n: Node = serde_json::from_str(&format!(r#"{{"op":"rig","items":[{items}]}}"#)).unwrap();
            let (rig, bad) = Rig::of(&n);
            assert!(rig.is_none(), "{items}");
            bad.iter()
                .map(|w| format!("{}: {}", w.at, w.why))
                .collect::<Vec<_>>()
                .join("; ")
        };
        let bone = r#"{"id":"body","pivot":[0,0]}"#;
        for (act, why) in [
            (r#"{"id":"x","do":"dance","at":1}"#, "x: unknown `do` `dance`"),
            (r#"{"do":"throw"}"#, "`at`: say when"),
            (r#"{"do":"pick_up","at":1}"#, "`what` it picks up"),
            (r#"{"do":"put_down","at":1}"#, "`to`: say where"),
            (r#"{"do":"sit","at":3,"until":2}"#, "before it begins"),
            (r#"{"do":"sit","at":3}"#, "needs legs"),
            (r#"{"do":"throw","at":3}"#, "needs that arm"),
            (r#"{"do":"throw","at":3,"arm":"left"}"#, "unknown `arm` `left`"),
        ] {
            let said = of(&format!("{bone},{act}"));
            assert!(said.contains(why), "{said}");
        }
    }
}
