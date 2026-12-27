//! What a figure does: it goes somewhere (see `trip`), sits down, kneels, lies
//! (see `low`), picks things up, holds them, brings them somewhere and puts them
//! down, throws, starts back, climbs. A line says which, and the moment that counts (it touches the seat,
//! has the thing, lets go of it, leaves the ground); the body gets there by
//! then, and back.

use super::body::{Aim, Bend, Body, End, mid};
use super::low::{Low, Way};
use super::trip::{Going, Stands, Turns};
use super::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Does {
    Go(Gait),
    Turn,
    Sit,
    Kneel,
    Squat,
    Lie,
    Crouch,
    PickUp,
    Hold,
    Bring,
    PutDown,
    Throw,
    Startle,
    Climb,
}

impl Does {
    pub const NAMES: &'static [(&'static str, Does)] = &[
        ("walk", Does::Go(Gait::Walk)),
        ("run", Does::Go(Gait::Run)),
        ("trot", Does::Go(Gait::Trot)),
        ("gallop", Does::Go(Gait::Gallop)),
        ("turn", Does::Turn),
        ("sit", Does::Sit),
        ("kneel", Does::Kneel),
        ("squat", Does::Squat),
        ("lie", Does::Lie),
        ("crouch", Does::Crouch),
        ("pick_up", Does::PickUp),
        ("hold", Does::Hold),
        ("bring", Does::Bring),
        (TOUCH, Does::Bring),
        ("put_down", Does::PutDown),
        ("throw", Does::Throw),
        ("startle", Does::Startle),
        ("climb", Does::Climb),
    ];

    pub fn named(name: &str) -> Option<Does> {
        Does::NAMES.iter().find(|n| n.0 == name).map(|n| n.1)
    }

    /// Seconds it takes to get to its moment, and to be done after it.
    fn takes(self) -> (f64, f64) {
        match self {
            // (As long as it needs.)
            Does::Go(_) | Does::Turn => (0.0, 0.0),
            // (By how it does: see `Way`.)
            Does::Sit | Does::Kneel | Does::Squat | Does::Lie => (0.9, 0.9),
            Does::Crouch => (0.5, 0.6),
            Does::PickUp | Does::PutDown => (0.8, 0.9),
            Does::Hold => (0.0, 0.0),
            Does::Bring => (0.7, 0.6),
            Does::Throw => (0.8, 1.0),
            Does::Startle => (0.35, 2.4),
            Does::Climb => (0.4, 0.5),
        }
    }

    /// Whether a hand has a thing by it: from its moment on.
    pub fn takes_hold(self) -> bool {
        matches!(self, Does::PickUp | Does::Hold)
    }
}

/// Something it does.
#[derive(Debug, Clone)]
pub(super) struct Act {
    pub does: Does,
    /// How it has it low, when it does.
    pub way: Option<Way>,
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
    /// Which arms: near, far. (Whether that is said: see [`by_who_has`].)
    pub arms: [bool; 2],
    said: bool,
    /// Which have what it takes from then on, and which had that already: those don't
    /// go for it.
    pub has: [bool; 2],
    pub had: [bool; 2],
    /// Until when each has it: see [`by_who_has`].
    lasts: [f64; 2],
    pub carry: Option<P>,
    /// Px between its hands.
    pub apart: Option<f64>,
    pub size: f64,
    pub rungs: f64,
    pub under: bool,
    /// The figure has a way of its own to hold what it takes, for its arms to
    /// go to.
    pub posed: bool,
    /// The point of what it holds that it brings there, and how far that is
    /// turned then (degrees from upright).
    pub by: Option<String>,
    pub turn: Option<Param>,
    /// Its hand itself goes there, not what that holds.
    pub touches: bool,
    /// How far along the line it goes to that is.
    pub along: Option<Param>,
    /// Where a seat has places for its hands and its feet (near, far).
    pub hands: [Option<Param>; 2],
    pub feet: [Option<Param>; 2],
    /// How it goes there, or turns to it.
    pub going: Going,
    /// How far it must bend for it, and where what holds its arms is then
    /// (and its turn), once known.
    pub need: Known<Bend>,
    pub there: Known<(P, f64)>,
    /// The same as its hand leaves with it.
    pub left: Known<(P, f64)>,
}

/// [`Does::Bring`] with a fingertip, whatever the hand holds.
const TOUCH: &str = "touch";

/// What a line may say.
pub(super) const KEYS: &[&str] = &[
    "do", "from", "at", "until", "before", "after", "to", "what", "by", "turn", "along", "lands", "arc", "arm",
    "carry", "apart", "size", "scale", "rungs", "how",
];

/// Seconds a hand stays with what it takes or leaves.
const GRAB: f64 = 0.08;
/// Seconds it looks there before it goes, and how long after it still does.
const LOOKS: f64 = 0.12;
const LOOKED: f64 = 0.65;
/// Just before the moment that counts: where a thing is until a hand has it.
pub(super) const JUST: f64 = 1e-3;

impl Act {
    /// What the item `name` says, on a rig with `params`.
    pub fn of(name: &str, p: &BTreeMap<String, Param>, params: &BTreeMap<String, Param>) -> Result<Act, String> {
        let does = named(Does::NAMES, "`do`", text(p, "do").unwrap_or_default())?;
        let way = Way::of(does, text(p, "how"))?;
        let (before, after) = way.map_or(does.takes(), Way::takes);
        let goes = matches!(does, Does::Go(_) | Does::Turn);
        let from = number(p, "from").filter(|_| goes);
        let at = match (number(p, "at"), does) {
            // (Whenever it is done with what comes before: see `in_order`.)
            (at, _) if goes => at.or(from).unwrap_or(f64::NAN),
            // It does so from the start: it doesn't settle into it.
            (at, _)
                if (way.is_some() || matches!(does, Does::Crouch | Does::Hold)) && at.is_none_or(|at| at <= 0.0) =>
            {
                f64::NEG_INFINITY
            }
            (Some(at), _) => at,
            (None, _) => return Err("`at`: say when, in seconds".into()),
        };
        let until = number(p, "until").unwrap_or(f64::INFINITY);
        if until < at {
            return Err(format!("it ends ({until} s) before it begins ({at} s)"));
        }
        // (Which way it turns is no place.)
        let turns = text(p, "to").map(|s| crate::snap::unscoped(s).map_or(s, |s| s.1));
        let turns = turns.filter(|_| does == Does::Turn);
        let turns = turns.and_then(|s| Turns::NAMES.iter().find(|n| n.0 == s)).map(|n| n.1);
        let written = text(p, "to").filter(|_| turns.is_none()).map(str::to_string);
        let what = text(p, "what").map(str::to_string);
        // (Where a name leads is a param, once that is known.)
        let given = params.get(&format!("{}{name}", super::things::GOES));
        let to = given.or(p.get("to")).filter(|p| !matches!(p, Param::Text(_))).cloned();
        let taken = does.takes_hold() && what.is_some();
        let needs = matches!(
            does,
            Does::PickUp | Does::Hold | Does::Bring | Does::PutDown | Does::Climb
        );
        if to.is_none() && written.is_none() && turns.is_none() && !taken && (needs || goes) {
            return Err(match does {
                Does::Turn => "`to`: say which way: left, right or around, or what it turns to".into(),
                Does::Go(_) => "`to`: say where: a thing, a point of one (`house.door`), [x, y] or x".into(),
                Does::PickUp => "`what` it picks up (a thing, or a point of it), or `to`: where, [x, y]".into(),
                Does::Hold => "`what` it holds: a thing, or a point of it".into(),
                Does::Bring => "`to`: say where, a point of its own (`mouth`), another's (`pot.rim`) or [x, y]".into(),
                _ => "`to`: say where, [x, y] or the name of a point".into(),
            });
        }
        let place = |what: &str| {
            let p = params.get(&format!("{}{name}/{what}", super::things::GOES))?;
            (!matches!(p, Param::Text(_))).then(|| p.clone())
        };
        let hands = |s: &str| match s {
            "near" => Ok([true, false]),
            "far" => Ok([false, true]),
            "both" => Ok([true, true]),
            s => Err(format!("unknown `arm` `{s}` (near | far | both)")),
        };
        let has = hands(text(p, "arm").unwrap_or("near"))?;
        let had = text(params, &format!("{}{name}", super::things::HAS)).map_or(Ok([false; 2]), hands)?;
        // (The far one that has it besides goes to where the near one did, to have it
        // alone.)
        let stays = |side: usize| had[side] && !(side == 1 && had[0] && !has[0]);
        let arms = std::array::from_fn(|side| has[side] && !stays(side));
        Ok(Act {
            does,
            way,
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
            said: p.contains_key("arm"),
            has,
            had,
            lasts: [until; 2],
            carry: pair(p, "carry"),
            apart: number(p, "apart"),
            size: number(p, "size").unwrap_or(1.0).clamp(0.0, 2.0),
            rungs: number(p, "rungs").unwrap_or(0.0).max(0.0),
            under: text(p, "how") == Some("under"),
            posed: on(params, &format!("{}{name}", super::things::POSED)).unwrap_or(false),
            by: text(p, "by").map(str::to_string),
            touches: text(p, "do") == Some(TOUCH),
            turn: p.get("turn").cloned(),
            along: p.get("along").cloned(),
            hands: [place("hand_near"), place("hand_far")],
            feet: [place("foot_near"), place("foot_far")],
            going: Going {
                from,
                at: number(p, "at"),
                long: number(p, "before").map(|s| s.max(0.0)),
                stands: text(params, &format!("{}{name}", super::things::STANDS))
                    .and_then(|s| Stands::NAMES.iter().find(|n| n.0 == s))
                    .map_or(Stands::default(), |n| n.1),
                sides: [place("left"), place("right")],
                ground: place("ground"),
                back: place("back"),
                front: place(super::things::FRONT),
                turns,
                scale: p.get("scale").cloned(),
            },
            need: Known::default(),
            there: Known::default(),
            left: Known::default(),
        })
    }

    /// Whether a hand goes anywhere for it.
    pub fn goes(&self) -> bool {
        self.arms != [false; 2]
    }

    /// What messages about a thing it holds call it.
    pub fn label(&self) -> String {
        let name = Does::NAMES.iter().find(|n| n.1 == self.does).map_or("", |n| n.0);
        match self.name.parse::<usize>() {
            // (Without a name of its own it goes by its place.)
            Ok(_) if self.at.is_finite() => format!("{name}@{}", self.at),
            Ok(_) => name.to_string(),
            Err(_) => self.name.clone(),
        }
    }

    /// What they call where it goes.
    pub fn toward(&self) -> String {
        self.named
            .as_ref()
            .map_or_else(|| "there".into(), |s| format!("to `{s}`"))
    }

    /// How far it got there, and back from when it ends, at `t`: both 0..1.
    pub fn on_its_way(&self, t: f64, until: f64) -> (f64, f64) {
        let part = |t: f64, from: f64, long: f64| match t >= from + long {
            true => 1.0,
            false if t <= from => 0.0,
            false => (t - from) / long,
        };
        (part(t, self.at - self.before, self.before), part(t, until, self.after))
    }

    /// From when to when a throw moves its body.
    fn throwing(&self) -> (f64, f64) {
        (
            self.at - 1.1 * self.before.max(0.1),
            self.at + 2.0 * self.after.max(0.1),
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

/// An over-hand throw at `t`: how far it leans its torso forward, and its
/// throwing arm (degrees forward of straight down, with the torso), which goes
/// once round: back, up behind, over the top, down in front.
fn overhand(a: &Act, t: f64) -> (f64, f64) {
    let (w, r) = (a.before.max(0.1), a.after.max(0.1) / 1.3);
    let (s, at) = (a.at - w, a.at);
    let torso = keyed(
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
    (torso, upper)
}

/// What goes somewhere, or turns, and doesn't say when does so once it is done
/// with what is written before it.
pub(super) fn in_order(acts: &mut [Act]) {
    let mut at = 0.0;
    for a in acts {
        if a.at.is_nan() {
            a.at = at;
        }
        at = a.at.max(0.0);
    }
}

/// Which hand puts something down or throws it, when that isn't said (they come one after
/// another): the one that has it, the near one when both do. And until when each has what
/// it takes: until the figure has that no more, or goes on with it in its other hand alone.
pub(super) fn by_who_has(acts: &mut [Act]) {
    // (A thing, or a point of it.)
    let same = |a: &str, b: &str| {
        let of = |a: &str, b: &str| {
            a.strip_prefix(b)
                .is_some_and(|r| r.is_empty() || r.starts_with(['.', '#']))
        };
        of(a, b) || of(b, a)
    };
    // By which of them each hand has what it has: it may take that more than once.
    let mut has: [Vec<usize>; 2] = Default::default();
    for k in 0..acts.len() {
        let (before, now) = acts.split_at_mut(k);
        let a = &mut now[0];
        let ends = |by: &[usize], side: usize, t: f64, before: &mut [Act]| {
            by.iter()
                .for_each(|i| before[*i].lasts[side] = before[*i].lasts[side].min(t));
        };
        let there = |side: usize| has[side].last().filter(|i| a.at <= before[**i].lasts[side]);
        let what = |side: usize| there(side).and_then(|i| before[*i].what.as_deref());
        match a.does {
            Does::PickUp | Does::Hold => {
                let had = [0, 1].map(|side| {
                    let it = a.what.as_deref().zip(what(side));
                    a.had[side] || it.is_some_and(|(a, b)| same(a, b))
                });
                for side in 0..2 {
                    match (a.has[side], had[side]) {
                        (true, true) => has[side].iter().for_each(|i| before[*i].lasts[side] = a.until),
                        (true, false) => has[side].clear(),
                        (false, true) => ends(&std::mem::take(&mut has[side]), side, a.at, before),
                        (false, false) => {}
                    }
                    if a.has[side] {
                        has[side].push(k);
                    }
                }
            }
            Does::PutDown | Does::Throw => {
                // (What that is isn't always said, by this or as it was taken.)
                let by = (0..2).find(|s| there(*s).is_some() && (!a.said || a.arms[*s]));
                let it = a.what.as_deref().or(by.and_then(what));
                let had = [0, 1].map(|side| match it.zip(what(side)) {
                    Some((it, what)) => same(it, what),
                    None => a.what.is_none() && by == Some(side),
                });
                if !a.said && had == [false, true] {
                    (a.arms, a.has) = (had, had);
                }
                for side in (0..2).filter(|s| had[*s] || a.arms[*s]) {
                    let by = std::mem::take(&mut has[side]);
                    // (It has a way back of its own.)
                    if !a.arms[side] {
                        ends(&by, side, a.at, before);
                    }
                }
            }
            _ => {}
        }
    }
}

/// What is thrown is taken first: there is no winding up before.
pub(super) fn in_turn(acts: &mut [Act]) {
    for k in 1..acts.len() {
        let (before, now) = acts.split_at_mut(k);
        let b = &mut now[0];
        let same = |a: &&Act| a.does == Does::PickUp && (0..2).any(|s| a.arms[s] && b.arms[s]);
        if b.does == Does::Throw
            && let Some(a) = before.iter().rev().find(same)
        {
            b.before = b.before.min((b.at - a.at - GRAB).max(0.0));
        }
    }
}

/// How a value gets from one key to the next.
#[derive(Debug, Clone, Copy)]
pub(super) enum By {
    /// Easing in and out.
    Both,
    In,
    Out,
}
use By::{Both, In, Out};

/// A value through keys `(when, value, how it goes on)`.
pub(super) fn keyed(t: f64, keys: &[(f64, f64, By)]) -> f64 {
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
pub(super) fn bump(x: f64) -> f64 {
    (PI * x.clamp(0.0, 1.0)).sin()
}

/// Starts and stops even more softly.
pub(super) fn soft(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
}

/// A foot that steps from 0 to 1 over 0..1: how far it is, and how high (0..1).
pub(super) fn step(x: f64) -> (f64, f64) {
    let x = x.clamp(0.0, 1.0);
    (smooth((x / 0.92).min(1.0).powf(1.15)), bump(x.powf(0.8)).powi(2))
}

/// Where a leg stands by itself: its end, and the turn of its foot; whether
/// that is on the ground (not a step in the air), how much it is about to
/// lift (its heel comes up), how much it holds the body down to where it
/// reaches (a foot that has just lifted still does, a little), and how much its
/// knee gives for it to lift.
#[derive(Debug, Clone, Copy)]
pub(super) struct Stand {
    pub to: P,
    pub pitch: f64,
    pub down: bool,
    pub lifts: f64,
    pub holds: f64,
    pub gives: f64,
}

/// Where a hand is, by what it does.
#[derive(Clone, Copy)]
enum Spot<'a> {
    Free,
    At(&'a Act),
    Carry(&'a Act),
}

/// How a figure climbs (own px).
struct Climb {
    /// The highest hold.
    to: P,
    /// Where its hips are as it hangs on, and how far a limb goes at a time.
    hips: P,
    each: f64,
    /// How often each limb takes the next hold (halves too; none: it stays).
    rounds: f64,
    /// Where the near hand first holds on.
    start: f64,
    /// When it hangs on, and the seconds of a round.
    on: f64,
    round: f64,
    /// Where the body is by the climb before, if any, and its lean (degrees).
    from: Option<(P, f64)>,
}

impl Climb {
    /// How many rounds it has done at `t`.
    fn done(&self, t: f64) -> f64 {
        ((t - self.on) / self.round).clamp(0.0, self.rounds)
    }

    /// Where its hips are after `c` rounds: it pulls itself up in each.
    fn up(&self, c: f64, tall: f64) -> P {
        let pull = (2.0 * TAU * c).sin();
        [
            self.hips[0] + 0.01 * tall * pull,
            self.hips[1] - self.each * (c - 0.05 * pull),
        ]
    }

    /// Where its hips are once it is up.
    fn ends(&self) -> P {
        [self.hips[0], self.hips[1] - self.each * self.rounds]
    }
}

/// How a climbing body sways, after `c` rounds (degrees).
fn sway(c: f64) -> f64 {
    3.0 * (2.0 * TAU * c + 0.6).sin()
}

impl Rig {
    /// What a figure lacks to do this.
    pub(super) fn lacks(&self, a: &Act) -> Option<String> {
        if self.slope != 0.0
            && let Some(why) = super::view::cannot(a.does)
        {
            return Some(why);
        }
        let p = &self.parts;
        let legs = match a.does {
            Does::Go(_) | Does::Sit | Does::Crouch | Does::Startle | Does::Climb => !p.legs.is_empty(),
            Does::Kneel | Does::Squat | Does::Lie => p.legs.len() == 2,
            _ => true,
        };
        let arms = match a.does {
            Does::PickUp | Does::Hold | Does::Bring | Does::PutDown | Does::Throw => {
                (0..2).all(|s| !a.arms[s] || p.arms[s].is_some())
            }
            Does::Climb => p.arms.iter().all(Option::is_some),
            _ => true,
        };
        let name = Does::NAMES.iter().find(|n| n.1 == a.does).map_or("", |n| n.0);
        match (legs, arms) {
            (true, true) => None,
            (false, _) if matches!(a.does, Does::Kneel | Does::Squat | Does::Lie) => Some(format!(
                "`do: {name}` needs two legs: say which `leg` a bone is the top of (near, far)"
            )),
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
    /// `sees`: and what it looks at.
    pub(super) fn act(&self, t: f64, body: &mut Body, stands: &[Option<Stand>], sees: bool) {
        let mut low = Low::default();
        for a in &self.acts {
            let (there, back) = a.on_its_way(t, self.ends(a));
            match a.does {
                _ if a.way.is_some() => low = self.gets_low(a, t, low, body, stands),
                // (Nothing but its hand goes there.)
                Does::Hold | Does::Bring => {}
                Does::PickUp if !a.goes() => {}
                // (It has jumped back for good.)
                Does::Startle => self.startles(a, t, body, stands),
                Does::Throw if t > a.throwing().0 && t < a.throwing().1 => self.throws(a, t, body, stands),
                Does::Climb if there > 0.0 => self.climbs(a, t, body, stands),
                Does::PickUp | Does::PutDown
                    if t > a.at - a.before - LOOKS && t < a.at + GRAB + a.after.max(LOOKED) =>
                {
                    self.stoops(a, t, body);
                    if sees {
                        self.glances(a, t, body);
                    }
                }
                _ if there <= 0.0 || back >= 1.0 => {}
                Does::Crouch => {
                    let much = 0.62 * a.size * Rig::crouching(a, t);
                    body.bends = body.bends.or(Bend::fold(much, 1.0));
                }
                _ => {}
            }
        }
    }

    /// Where its hands are by what it does, once its body is: those of the bones asked
    /// for (`only`).
    pub(super) fn hands(&self, t: f64, body: &mut Body, stands: &[Option<Stand>], bent: Bend, only: Option<&[bool]>) {
        self.rests(t, body, stands, bent);
        for (side, arm) in self.parts.arms.iter().enumerate() {
            if let Some(arm) = arm.filter(|a| only.is_none_or(|o| o[*a])) {
                self.carries(side, arm, t, body);
            }
        }
    }

    // -- sitting ------------------------------------------------------------

    /// How far down a crouch is, 0..1.
    fn crouching(a: &Act, t: f64) -> f64 {
        let (there, back) = a.on_its_way(t, a.until);
        soft(there) * (1.0 - soft(back))
    }

    /// How much it crouches, 0..1.
    pub(super) fn crouches(&self, t: f64) -> f64 {
        let crouched = self.acts.iter().filter(|a| a.does == Does::Crouch);
        crouched.map(|a| Rig::crouching(a, t)).fold(0.0, f64::max)
    }

    /// Whether it sits or crouches at all.
    pub(super) fn ever_sits(&self) -> bool {
        self.acts.iter().any(|a| a.way.is_some() || a.does == Does::Crouch)
    }

    /// Whether bone `b` is a skirt: cloth (it hangs, but not all the way, as
    /// a sword does) from about its hips, straight down past its knees, and
    /// not open in front of its legs (see `open_in_front`). Sat in, or as it
    /// crouches, it lies over the thighs and falls from the knees (only on a
    /// figure that does so at all: standing, it hangs as drawn). A coat's
    /// skirts, that end at the knees or leave the legs bare in front, keep
    /// hanging as drawn.
    pub(super) fn skirt(&self, b: usize) -> bool {
        let (bone, p) = (&self.bones[b], &self.parts);
        let Some((leg, knee, shin)) = self.knee() else {
            return false;
        };
        let thigh = length(sub(knee, self.bones[leg].pivot));
        let cloth = bone.hang > 0.0 && bone.hang < 1.0 && bone.drape <= 0.0 && !bone.open && self.deep.is_none();
        let hips = (-thigh..0.5 * thigh).contains(&(bone.pivot[1] - p.hip[1]));
        let down = |tip: P| {
            let d = sub(tip, bone.pivot);
            tip[1] > knee[1] + 0.1 * shin && d[0].abs() < 0.25 * d[1]
        };
        cloth && hips && bone.tip.is_some_and(down) && self.ever_sits()
    }

    /// The first leg's top bone, its knee (rest px) and how long its shin is.
    fn knee(&self) -> Option<(usize, P, f64)> {
        let leg = *self.parts.legs.first()?;
        let (low, _) = self.lower(leg)?;
        let (_, shin) = self.leg_bones(leg)?;
        Some((leg, self.bones[low].pivot, shin))
    }

    /// How far forward cloth over the legs reaches, as drawn, to be over the
    /// front of them: at heights (rest px) from halfway down the thighs to
    /// nearly the knees, each a little past the leg furthest forward there.
    pub fn front_of_legs(&self) -> Vec<P> {
        let Some((leg, knee, _)) = self.knee() else {
            return Vec::new();
        };
        let top = self.bones[leg].pivot;
        let past = 0.1 * self.parts.leg;
        let at = |l: usize, s: f64| {
            let (low, _) = self.lower(l)?;
            let (a, b) = (self.bones[l].pivot, self.bones[low].pivot);
            Some(a[0] + s * (b[0] - a[0]))
        };
        let legs = &self.parts.legs;
        [0.5, 0.6, 0.7, 0.8, 0.9]
            .into_iter()
            .filter_map(|s| {
                let x = legs.iter().filter_map(|l| at(*l, s)).reduce(f64::max)?;
                Some([x + past, top[1] + s * (knee[1] - top[1])])
            })
            .collect()
    }

    /// The bones that would lie over its legs as it sits or crouches.
    pub fn skirts(&self) -> impl Iterator<Item = usize> {
        (0..self.bones.len()).filter(|b| self.skirt(*b))
    }

    /// Says that bone `b` is cloth open in front of the legs, as drawn (a
    /// coat's skirts, that hang behind): sat in, it hangs as drawn.
    pub fn open_in_front(&mut self, b: usize) {
        if let Some(bone) = self.bones.get_mut(b) {
            bone.open = true;
        }
    }

    /// The upper side of the leg an arm rests on: along its thigh (0..1) and its
    /// shin (1..2).
    fn along_a_leg(&self, side: usize, body: &Body, stands: &[Option<Stand>]) -> Option<impl Fn(f64) -> P + use<>> {
        // (Near arm, near leg.)
        let legs = &self.parts.legs;
        let leg = *legs.iter().rev().nth(side).or(legs.first())?;
        let (thigh, shin) = self.leg_bones(leg)?;
        let short = |b: Option<usize>| b.map_or(1.0, |b| body.short[b]);
        let (thigh, shin) = (thigh * short(Some(leg)), shin * short(self.child[leg]));
        let foot = body.ends[leg].map_or(stands[leg]?.to, |e| e.to);
        let (hip, _) = self.joint(leg, body, 0.0, [0.0; 2]);
        let bend = self.bones[leg].bend.unwrap_or(1.0);
        let (_, upper, lower) = two_bones(hip, foot, thigh, shin, bend);
        let way = |a: f64| [a.cos(), a.sin()];
        let knee = add(hip, [way(upper)[0] * thigh, way(upper)[1] * thigh]);
        let over = 0.8 * self.rump().min(super::low::RUMP * self.parts.leg);
        Some(move |s: f64| {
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
        })
    }

    /// The place on a leg where an arm rests with an easy bend, as
    /// [`Self::along_a_leg`] has it: on the thigh, or when that is too near, on the
    /// knee or the shin.
    fn easy_on_a_leg(&self, side: usize, arm: usize, body: &Body, on: impl Fn(f64) -> P) -> f64 {
        let shoulder = self.joint(arm, body, 0.0, [0.0; 2]).0;
        // (The far one is straighter: its elbow would stand out behind its
        // back.)
        let bent = if side == 0 { 0.76 } else { 0.88 };
        let easy = |s: f64| length(sub(on(s), shoulder)) - bent * self.parts.arm;
        let (from, to) = (0.5, 1.55);
        const STEPS: usize = 21;
        let at = |k: usize| from + (to - from) * k as f64 / STEPS as f64;
        // (All along the leg, each place as much as it is that far off: with
        // one on the thigh and one on the shin, it goes from the one to the
        // other as they get to be so, and doesn't jump. The thigh first.)
        let soft = 0.08 * self.parts.arm.max(1e-9);
        let off: Vec<(f64, f64)> = (0..=STEPS).map(|k| (at(k), easy(at(k)) / soft)).collect();
        let least = off.iter().map(|o| o.1 * o.1).fold(f64::INFINITY, f64::min);
        let (mut sum, mut all) = (0.0, 0.0);
        for (s, e) in off {
            let w = (least - e * e - 3.0 * (s - from)).exp();
            sum += w * s;
            all += w;
        }
        sum / all
    }

    /// Hands with nothing to do rest on its legs as it sits, or stoops low,
    /// and lie by it as it lies; an arm posed to hold something or to point
    /// keeps its pose.
    fn rests(&self, t: f64, body: &mut Body, stands: &[Option<Stand>], bent: Bend) {
        let low = self.low(t);
        let sits = smooth((bent.stoops() - 0.4) / 0.35).max(low.rests);
        if sits <= 0.0 && low.held <= 0.0 {
            return;
        }
        // (Bent down so far that its legs are at its chest, they hang.)
        let folded = smooth((body.tipped.to_degrees() - 48.0) / 24.0);
        // (Who squats and leans over its legs for something has its shoulders over its
        // knees: a hand stays where it is on a leg without that, and comes back there.
        // That of who sits slides along: its elbow would stand out behind its back.)
        let squats = low.rests * (1.0 - low.sits) * (1.0 - low.kneels);
        let calm = (squats > 0.0 && bent != Bend::default()).then(|| {
            let mut calm = self.posed(t);
            self.all_low(t, &mut calm, stands);
            for (end, stand) in calm.ends.iter_mut().zip(stands) {
                if let (Some(end), Some(stand)) = (end, stand) {
                    end.to = mid(stand.to, end.to, end.much);
                }
            }
            (calm, squats * smooth(bent.much() / 0.1))
        });
        for (side, arm) in self.parts.arms.iter().enumerate() {
            let Some(arm) = *arm else { continue };
            let on = (sits > 0.0).then(|| {
                let on = self.along_a_leg(side, body, stands)?;
                let mut s = self.easy_on_a_leg(side, arm, body, &on);
                if let Some((calm, much)) = &calm {
                    let was = self.easy_on_a_leg(side, arm, calm, self.along_a_leg(side, calm, stands)?);
                    s += (was - s) * much;
                }
                Some(on(s))
            });
            let on = on.flatten();
            let on = on.map(|on| {
                let [x, y] = self.joint(arm, body, 0.0, [0.0; 2]).0;
                let (long, ground) = (self.parts.arm, low.ground);
                let hangs = [x + 0.12 * long, (y + 0.94 * long).min(ground - 0.1 * long).max(y)];
                // (Nor does it rest behind its shoulder.)
                let behind = smooth(((x - on[0]) / long.max(1e-9) - 0.05) / 0.3) * smooth(bent.much() / 0.1);
                let hung = folded.max(self.fetches(side, t) * (1.0 - low.rests));
                mid(on, hangs, hung.max(behind))
            });
            let sat = on.map(|to| (self.armrest(side, arm, to, body, t), sits));
            let lies = self.lies_with(side, arm, body, &low, t);
            let pitch = lies.as_ref().and_then(|e| e.pitch);
            let lies = lies.map(|e| (e.to, e.much));
            let down = lies.map_or(0.0, |(_, y)| y / (y + sat.map_or(0.0, |s| s.1)).max(1e-9));
            let on = match (sat, lies) {
                (Some((a, x)), Some((b, y))) => Some((mid(a, b, down), (x + y).min(1.0))),
                (one, other) => one.or(other),
            };
            // (One it is posed to do something with keeps doing that. How it
            // stands is a pose too as it sits, not as it lies.)
            let posed = |t: f64| {
                let [stands, lying] = [true, false].map(|stands| self.arm_posed(arm, t, stands));
                stands + (lying - stands) * down
            };
            // (That changes while its hand is where it takes or leaves something:
            // it goes there from where it was, and home to where it will be.)
            let posed = match self.posed_at(side, t) {
                Some((was, is, much)) => posed(was) + (posed(is) - posed(was)) * much,
                None => posed(t),
            };
            let free = (1.0 - body.aims[arm].map_or(0.0, |a| a.much)) * (1.0 - posed);
            let Some((to, much)) = self.off_the_ground(arm, on, body, &low, t) else {
                continue;
            };
            let much = much * free;
            if much > 0.0 {
                body.rests[arm] = Some(End { to, much, pitch });
            }
        }
    }

    /// 0..1, how much it stoops to take or leave something with that arm.
    pub(super) fn fetches(&self, side: usize, t: f64) -> f64 {
        let does = |a: &&Act| a.arms[side] && matches!(a.does, Does::PickUp | Does::PutDown);
        let much = |a: &Act| {
            let (from, to) = (a.at - a.before - 0.25, a.at + GRAB + a.after);
            smooth((t - from) / 0.25) * (1.0 - smooth((t - to) / 0.25))
        };
        self.acts.iter().filter(does).map(much).fold(0.0, f64::max)
    }

    /// Leans it `deg` forward; its head and arms keep `head` and `arms` of
    /// that back.
    pub(super) fn leans(&self, body: &mut Body, deg: f64, head: f64, arms: f64) {
        let r = deg.to_radians();
        body.tipped += r;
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

    /// How far it must bend for its hands to get there. (Not for what it has in its
    /// other hand: that goes along.)
    fn need(&self, a: &Act) -> Bend {
        if a.had != [false; 2] {
            return Bend::default();
        }
        a.need.or(|| {
            let mut body = self.posed(a.at);
            let stands = self.stands(a.at, &body);
            self.all_low(a.at, &mut body, &stands);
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
            true => [a.apart.unwrap_or(0.2 * self.parts.arm) * self.beside_it(), 0.0],
            false => [0.0; 2],
        }
    }

    fn stoops(&self, a: &Act, t: f64, body: &mut Body) {
        let need = self.need(a);
        let much = keyed(
            t,
            &[
                (a.at - 0.95 * a.before, 0.0, Both),
                (a.at - f64::min(0.03, 0.3 * a.before), 1.0, Both),
                (a.at + GRAB + 0.08 * a.after, 1.0, Both),
                (a.at + GRAB + 0.95 * a.after, 0.0, Both),
            ],
        );
        body.bends = body.bends.or(need.times(much));
    }

    /// It looks where its hand goes, first.
    pub(super) fn glances(&self, a: &Act, t: f64, body: &mut Body) {
        let look = smooth((t - a.at + a.before + LOOKS) / (LOOKS + 0.16));
        let look = look * (1.0 - smooth((t - a.at - 0.2) / (LOOKED - 0.2)));
        if let Some(to) = a.to.as_ref().and_then(|p| self.own(p, a.when(t), t)) {
            body.look(to, look);
        }
    }

    /// Where a thing it carries is, beside what holds its arms.
    fn carry(&self, a: &Act, arm: usize) -> P {
        let long = self.parts.arm;
        let to = match a.arms == [true, true] {
            _ if self.deep.is_some() => self.carries_before_it(arm, a.arms == [true, true], self.side(a, 1)[0]),
            // (Its middle in front of it.)
            true => [0.55 * long - 0.5 * self.side(a, 1)[0], 0.54 * long],
            false => [0.5 * long, 0.58 * long],
        };
        let p = a.carry.unwrap_or(add(self.bones[arm].pivot, to));
        self.bones[arm].parent.map_or(p, |b| sub(p, self.bones[b].pivot))
    }

    /// Where what holds an arm is, and its turn.
    pub(super) fn holder(&self, arm: usize, body: &Body) -> (P, f64) {
        match self.bones[arm].parent {
            None => (body.whole, 0.0),
            Some(b) => self.joint(b, body, 0.0, [0.0; 2]),
        }
    }

    /// Where a hand is one after another, and by when.
    fn spots(&self, side: usize) -> Vec<(f64, Spot<'_>)> {
        fn go<'a>(keys: &mut Vec<(f64, Spot<'a>)>, t: f64, s: Spot<'a>) {
            let t = keys.last().map_or(t, |k| t.max(k.0));
            keys.push((t, s));
        }
        // One thing after another. Where there is no time for all of the way
        // back from one and the way to the next, both are shorter.
        let does = |a: &&Act| a.arms[side] && matches!(a.does, Does::PickUp | Does::PutDown | Does::Throw);
        let mine: Vec<&Act> = self.acts.iter().filter(does).collect();
        let (lead, rest) = (
            |a: &Act| {
                if a.does == Does::Throw {
                    a.before
                } else {
                    0.82 * a.before
                }
            },
            |a: &Act| match a.does {
                Does::PickUp => a.after.min((a.lasts[side] - a.at - GRAB).max(0.0)),
                Does::PutDown => 0.7 * a.after,
                _ => 0.0,
            },
        );
        let left = |a: &Act| a.at + if a.does == Does::Throw { 0.0 } else { GRAB };
        // Between one and the next: how much there is of what they take, and
        // whether that is enough to come back at all. (Thrown soon, a thing
        // goes straight from where it was taken.)
        let between = |k: usize| match (mine.get(k), mine.get(k + 1)) {
            (Some(a), Some(b)) => {
                let has = (b.at - left(a)).max(0.0);
                let part = (has / (rest(a) + lead(b)).max(1e-6)).min(1.0);
                match b.does {
                    Does::Throw if part < 1.0 => ((has / lead(b).max(1e-6)).min(1.0), false),
                    _ => (part, has > 0.4),
                }
            }
            _ => (1.0, true),
        };
        let mut keys: Vec<(f64, Spot)> = Vec::new();
        for (k, a) in mine.iter().copied().enumerate() {
            let was = keys.last().map_or(Spot::Free, |k| k.1);
            let to = lead(a) * if k > 0 { between(k - 1).0 } else { 1.0 };
            let (part, comes) = between(k);
            let back = rest(a) * part;
            go(&mut keys, a.at - to, was);
            match a.does {
                Does::Throw => go(&mut keys, a.at - 0.7 * to, Spot::Free),
                _ => {
                    go(&mut keys, a.at, Spot::At(a));
                    go(&mut keys, a.at + GRAB, Spot::At(a));
                }
            }
            let next = mine.get(k + 1).map_or(f64::INFINITY, |b| b.at - lead(b) * part);
            match a.does {
                Does::PickUp if comes => {
                    // (Its own way to hold it is where its arms go by
                    // themselves.)
                    go(
                        &mut keys,
                        a.at + GRAB + back,
                        if a.posed { Spot::Free } else { Spot::Carry(a) },
                    );
                    let until = a.lasts[side];
                    if until < next && !a.posed {
                        go(&mut keys, until, Spot::Carry(a));
                        go(&mut keys, (until + 0.5).min(next), Spot::Free);
                    }
                }
                Does::PutDown if comes => go(&mut keys, a.at + GRAB + back, Spot::Free),
                _ => {}
            }
        }
        keys
    }

    /// When how an arm is posed counts, as its hand takes or leaves something at
    /// `t`: until that is there as it was before it went, and from then on as it will
    /// be once it is back; and how much of that by now.
    fn posed_at(&self, side: usize, t: f64) -> Option<(f64, f64, f64)> {
        let keys = self.spots(side);
        let k = keys.iter().rposition(|k| k.0 <= t)?;
        let there = |k: usize| keys.get(k).is_some_and(|k| matches!(k.1, Spot::At(_)));
        let free = |k: Option<usize>| Some(keys.get(k?)?).filter(|k| matches!(k.1, Spot::Free)).map(|k| k.0);
        match (there(k), there(k + 1)) {
            (false, true) => free(Some(k)).map(|t| (t, t, 0.0)),
            (true, false) => free(Some(k + 1)).map(|t| (t, t, 1.0)),
            (true, true) => {
                let much = smooth((t - keys[k].0) / (keys[k + 1].0 - keys[k].0).max(1e-9));
                let [was, is] = [k.checked_sub(1), Some(k + 2)].map(|k| free(k).unwrap_or(t));
                Some((was, is, much))
            }
            (false, false) => None,
        }
    }

    /// When a hand goes to where something has it, or comes from there, that does
    /// so at `t`.
    pub(super) fn comes(&self, side: usize, t: f64) -> Option<When> {
        let keys = self.spots(side);
        let k = keys.iter().rposition(|k| k.0 <= t)?;
        let (from, to) = (keys[k], *keys.get(k + 1)?);
        let half = 0.5 * (from.0 + to.0);
        let (none, whole) = match (from.1, to.1) {
            (Spot::Free, Spot::Free) => return None,
            (Spot::Free, _) => (from.0, to.0),
            (_, Spot::Free) => (to.0, from.0),
            _ => return None,
        };
        Some(When { none, half, whole })
    }

    /// Where a hand is at `t`, by all it does with it.
    pub(super) fn carries(&self, side: usize, arm: usize, t: f64, body: &mut Body) {
        let keys = self.spots(side);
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
        let along = |act: &Act, leaves: bool, place: P, q: P, u: f64| {
            // (Just before it goes: its hand is there still.)
            let (known, t) = match leaves {
                false => (&act.there, act.at),
                true => (&act.left, act.at + GRAB - 1e-6),
            };
            // (Asked for as it is worked out, by a hand on what this one has:
            // that goes round once, and stops elsewhere.)
            let there = known.or(|| self.holder(arm, &self.trunk(t, true, false).0));
            let of = |p: P, (at, turn): (P, f64)| turned(sub(p, at), -turn);
            on(mid(of(place, there), of(q, now), u))
        };
        let ((p, beside), much) = match (at(from.1), at(to.1)) {
            (Some(a), Some(b)) => {
                let p = match (from.1, to.1) {
                    (Spot::At(act), Spot::Carry(_)) => along(act, true, a.0, b.0, u),
                    (Spot::Carry(_), Spot::At(act)) => along(act, false, b.0, a.0, 1.0 - u),
                    _ => mid(a.0, b.0, u),
                };
                ((p, mid(a.1, b.1, u)), 1.0)
            }
            // (What takes both hands goes up with its chest, as its legs lift it:
            // left behind where it lay, it would be pulled up at once when its
            // arms are straight.)
            (Some(a), None) => match from.1 {
                Spot::At(act) if act.does == Does::PickUp && act.arms == [true, true] => {
                    ((along(act, true, a.0, a.0, 0.0), a.1), 1.0 - u)
                }
                _ => (a, 1.0 - u),
            },
            (None, Some(b)) => (b, u),
            (None, None) => return,
        };
        let to = add(p, beside);
        let pitch = None;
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
            let upper;
            (torso, upper) = overhand(a, t);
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
            // (The arm goes once round, see `overhand`;) the forearm lags, then
            // snaps straight.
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
            } else {
                self.aim(body, arm_, other, much * (1.0 - self.busy(side, t)));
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

    /// While an over-hand throw swings arm `b` round, past `behind`, and the
    /// arm also reaches for something with a part (`share`, the reach's own)
    /// that is more than none and less than all: the whole turn that what it
    /// reaches is counted in (as [`Rig::wound`] counts), so that the arm goes
    /// on smoothly where it passes `behind`. That is the turn the arm is in
    /// where the reach is all as it lets go, or the one it gets to where it is
    /// all as it takes. None while the arm doesn't pass `behind` in that time.
    pub(super) fn round_turn(&self, b: usize, t: f64, share: impl Fn(f64) -> f64) -> Option<f64> {
        let side = self.parts.arms.iter().position(|a| *a == Some(b))?;
        let a = self
            .acts
            .iter()
            .find(|a| a.does == Does::Throw && !a.under && a.arms[side] && t > a.throwing().0 && t < a.throwing().1)?;
        let (lo, hi) = a.throwing();
        let partial = |x: f64| {
            let w = share(x);
            w > 0.0 && w < 1.0
        };
        // Where the part is none or all, before `t` and after it (or where the
        // throw begins or ends).
        let edge = |dir: f64| {
            const STEP: f64 = 1.0 / 480.0;
            let mut inside = t;
            loop {
                let next = (inside + dir * STEP).clamp(lo, hi);
                if !partial(next) {
                    let (mut p, mut q) = (inside, next);
                    for _ in 0..40 {
                        let m = 0.5 * (p + q);
                        match partial(m) {
                            true => p = m,
                            false => q = m,
                        }
                    }
                    return (q, share(q));
                }
                if next == lo || next == hi {
                    return (next, share(next));
                }
                inside = next;
            }
        };
        let ((from, w), (to, _)) = (edge(-1.0), edge(1.0));
        let turn = |x: f64| (Self::wound(a, x) / TAU).floor();
        let (first, last) = (turn(from), turn(to));
        (first != last).then_some(if w > 0.0 { first } else { last })
    }

    /// How far an over-hand throw has swung its arm round at `t`, as its
    /// shoulder goes (radians from `behind`, see `shoulder`), counted on past
    /// whole turns: as the throw alone has it.
    fn wound(a: &Act, t: f64) -> f64 {
        let (torso, upper) = overhand(a, t);
        1.25 * PI - upper.to_radians() + (torso * a.size).to_radians()
    }

    /// How much a hand holds something at `t`, or is on its way to: 0..1.
    pub(super) fn busy(&self, side: usize, t: f64) -> f64 {
        let mut on = 0.0;
        let mut goes = |to: f64, from: f64| on += (to - on) * smooth((t - from) / 0.25);
        for a in self.acts.iter().filter(|a| a.has[side]) {
            match a.does {
                Does::PickUp | Does::Hold => {
                    goes(1.0, a.at - a.before);
                    goes(0.0, a.lasts[side]);
                }
                Does::PutDown => goes(0.0, a.at + a.after - 0.25),
                Does::Throw => goes(0.0, a.at),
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
                _ if !a.has[side] || t < a.at => {}
                Does::PickUp | Does::Hold => has = t < a.lasts[side],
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
        // (Away from us that looks like being off the ground: only a little.)
        let back = if self.is_deep() { 0.3 * back } else { back };
        let air = 0.46 * a.size.sqrt() * jump;
        let (at, land) = (a.at, a.at + air);
        // (Told to be quicker, every part of it is.)
        let k = a.before / 0.35;
        let (soon, q) = (k.min(1.0), (a.after / 2.4).min(1.0));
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
                (land + 0.35 * q, -0.11, Both),
                (land + 1.0 * q, -0.06, Both),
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
                (land + 0.1 * q, 0.16, Both),
                (land + 0.45 * q, 0.05, Both),
                (land + 1.2 * q, 0.03, Both),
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
                (seen + 0.15 * soon, 5.0, Both),
                (at - 0.05 * k, -6.0, Both),
                (at + 0.5 * air + 0.05 * q, -16.0, Both),
                (land + 0.1 * q, 7.0, Out),
                (land + 0.5 * q, -5.0, Both),
                (land + 1.5 * q, 0.0, Both),
            ],
        );
        self.leans(body, torso * m, 0.4, 0.0);
        let on = smooth((t - seen - 0.06 * soon) / 0.2) * (1.0 - smooth((t - done + 0.7 * q) / (0.7 * q).max(1e-6)));
        let lines = [(0.0, 120.0, 52.0, 30.0), (0.03, 106.0, 45.0, 26.0)];
        for (side, (late, top, then, last)) in lines.into_iter().enumerate() {
            let Some(arm) = self.parts.arms[side] else { continue };
            let on = on * (1.0 - self.busy(side, t));
            let t = t - late;
            let upper = keyed(
                t,
                &[
                    (seen + 0.06 * soon, 4.0, Both),
                    (at - 0.04 * k, 25.0, Out),
                    (at + 0.6 * air + 0.04 * q, top * m, Both),
                    (land + 0.28 * q, then, Both),
                    (land + 0.85 * q, last, Both),
                ],
            );
            let elbow = keyed(
                t,
                &[
                    (seen + 0.06 * soon, 12.0, Both),
                    (at - 0.04 * k, 70.0, Out),
                    (at + 0.6 * air + 0.04 * q, 38.0, Both),
                    (land + 0.28 * q, 86.0, Both),
                    (land + 0.85 * q, 94.0, Both),
                ],
            );
            let wrist = keyed(t, &[(at, -10.0, Both), (land + 0.4 * q, 25.0, Both)]);
            self.aim(body, arm, [upper, upper + elbow, upper + elbow + wrist], on);
        }
        let look = keyed(t, &[(seen, 0.0, Out), (seen + 0.12 * soon, 1.0, Both)]);
        let look = look * (1.0 - smooth((t - done + 0.8 * q) / (0.8 * q).max(1e-6)));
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
                    (at - 0.1 * soon, 0.0, Out),
                    (at + 0.1 * q, 0.8, Both),
                    (land + 0.5 * q, 0.35, Both),
                    (land + 1.5 * q, 0.0, Both),
                ],
            ),
        );
    }

    // -- climbing -----------------------------------------------------------

    /// The climb `a` at `t`: from the ground, or from where the one before it
    /// got to.
    fn climb(&self, a: &Act, t: f64) -> Option<Climb> {
        let to = a.to.as_ref().and_then(|p| self.own(p, t, t))?;
        let p = &self.parts;
        let tall = p.leg + p.ankle;
        let shoulder = p.arms.iter().flatten().next().map(|b| self.bones[*b].pivot)?;
        let was = self
            .acts
            .iter()
            .filter(|b| b.does == Does::Climb && b.at < a.at)
            .max_by(|x, y| x.at.total_cmp(&y.at))
            .and_then(|b| self.climb(b, t));
        let from = was.as_ref().map(|w| {
            let c = w.done(t);
            (w.up(c, tall), 14.0 + sway(c))
        });
        // How far each limb goes at a time; on a ladder, whole rungs.
        let lean = 14f64.to_radians();
        let body_up = (p.hip[1] - shoulder[1]) * lean.cos();
        let ground = was.as_ref().map_or(-1.02 * tall, |w| w.ends()[1]);
        let hips = [to[0] - 0.5 * tall, ground];
        let side = to[0] - (hips[0] + (p.hip[1] - shoulder[1]) * lean.sin());
        let most = ((0.95 * p.arm).powi(2) - side * side).max(0.0).sqrt().min(0.64 * tall);
        let first = hips[1] - body_up - most;
        let mut each = 0.36 * tall;
        let high = (first - to[1]).max(0.0);
        // Where the near hand first holds on, lower than it ever reaches; the
        // far one is half a round ahead. (Going on, there may be no more.)
        let least = if was.is_some() { 0.0 } else { 0.5 };
        let (mut start, rounds);
        if a.rungs > 0.0 {
            each = 2.0 * a.rungs * (each / (2.0 * a.rungs)).round().max(1.0);
            let y = first + 0.75 * each;
            start = to[1] + ((y - to[1]) / a.rungs).ceil() * a.rungs;
            rounds = ((2.0 * ((start - to[1]) / each - 0.5)).round() / 2.0).max(least);
        } else {
            rounds = match high > 0.0 {
                true => ((2.0 * (high / each + 0.25)).round() / 2.0).max(0.5),
                false => least,
            };
            if rounds > 0.0 {
                each = high / (rounds - 0.25);
            }
            start = first + 0.75 * each;
        }
        let mut hips = hips;
        if rounds <= 0.0 {
            // (It stays where it is.)
            hips = was.as_ref().map_or(hips, Climb::ends);
            start = hips[1];
        }
        let on = a.at + 0.3;
        let round = match a.until.is_finite() && rounds > 0.0 {
            true => ((a.until - on) / rounds).max(0.05),
            false => 0.85,
        };
        Some(Climb {
            to,
            hips,
            each,
            rounds,
            start,
            on,
            round,
            from,
        })
    }

    fn climbs(&self, a: &Act, t: f64, body: &mut Body, stands: &[Option<Stand>]) {
        let Some(l) = self.climb(a, t) else {
            return;
        };
        // (Up there already, it stays as the climb before left it.)
        if l.from.is_some() && l.rounds <= 0.0 {
            return;
        }
        let p = &self.parts;
        let tall = p.leg + p.ankle;
        let (to, each, start, c) = (l.to, l.each, l.start, l.done(t));
        let on = l.on;
        // A limb holds on while the body goes past it, then takes the next.
        const TAKES: f64 = 0.3;
        let risen = |phase: f64| {
            let of = |x: f64| x.floor() + smooth(x.rem_euclid(1.0) / TAKES);
            of(c + phase) - of(phase)
        };
        let away = |phase: f64| bump(smooth((c + phase).rem_euclid(1.0) / TAKES));
        let hop = smooth((t - a.at + 0.02) / 0.32);
        let soon = (a.before / 0.4).min(1.0);
        // From the ground it gets down for a jump; going on, it doesn't.
        let fresh = if l.from.is_some() { 0.0 } else { 1.0 };
        let dip = fresh
            * tall
            * keyed(
                t,
                &[
                    (a.at - 0.35 * soon, 0.0, Both),
                    (a.at - 0.06 * soon, 0.1, Out),
                    (a.at + 0.12, -0.06, Both),
                    (on, 0.0, Both),
                ],
            );
        // The body goes from where it stands, or where the climb before has
        // it, to where this one does.
        let (was, leant) = l.from.unwrap_or((p.hip, 0.0));
        let d = sub(l.up(c, tall), was);
        body.whole = add(body.whole, [d[0] * hop, d[1] * hop + dip]);
        body.held_up = body.held_up.max(hop);
        self.leans(body, (14.0 + sway(c) - leant) * hop, 0.0, 0.0);
        if let (Some(h), None) = (p.head, l.from) {
            let looks = smooth((t - a.at + a.before) / 0.35);
            body.turn[h] -= (24.0 * looks).to_radians();
        }
        let hips = l.hips;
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
            // (Going on, a foot goes from the rung it is on.)
            let from = match l.from {
                Some(_) => body.ends[b].map_or(stand.to, |e| e.to),
                None => stand.to,
            };
            let at = mid(from, [x, y - each * risen(phase)], hop);
            body.put(
                b,
                End {
                    to: sub(at, [0.0, 0.12 * tall * bump(hop) * fresh]),
                    much: smooth((t - a.at + a.before) / 0.1),
                    pitch: Some(pitch * hop.max(1.0 - fresh)),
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
pub(super) mod tests {
    use super::super::tests::{close, person, spot};
    use super::*;

    const PALM: P = [0.0, -90.0];

    /// The person of the rig's own tests, with a second arm, and feet that
    /// turn, doing this.
    pub(in super::super) fn does(params: &str, acts: &str) -> Rig {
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

    pub(in super::super) fn near(r: &Rig, t: f64) -> P {
        spot(r, "fore", PALM, t)
    }

    fn far(r: &Rig, t: f64) -> P {
        spot(r, "fore_f", PALM, t)
    }

    pub(in super::super) fn feet(r: &Rig, t: f64) -> [P; 2] {
        [spot(r, "shin_f", [0.0; 2], t), spot(r, "shin_n", [0.0; 2], t)]
    }

    /// Nothing jumps from one moment to the next.
    pub(in super::super) fn flows(r: &Rig, from: f64, to: f64, most: f64) {
        let ends = |t: f64| {
            let [a, b] = feet(r, t);
            let head = |p: P| spot(r, "head", p, t);
            [near(r, t), far(r, t), a, b, head([0.0, -170.0]), head([20.0, -190.0])]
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

    /// When it jumps, and by how much: what changes as much in a small part of
    /// a step as in all of it. (An elbow that gets straight does so quickly:
    /// less than that isn't seen.)
    pub(in super::super) fn jumps(r: &Rig, from: f64, to: f64) -> Vec<(f64, f64)> {
        const SEEN: f64 = 2.5;
        let step = 1.0 / 120.0;
        // (One that looks short goes that much less far as it turns.)
        let change = |a: &[f64], b: &[f64], k: usize| match k >= ROOT && (k - ROOT) % PER_BONE == 2 {
            true => toward(a[k].to_radians(), b[k].to_radians()).to_degrees().abs() * b[k + 2].abs().min(1.0),
            false => (b[k] - a[k]).abs(),
        };
        let mut out = Vec::new();
        let mut was = r.at(from);
        for n in 1..=((to - from) / step) as usize {
            let t = from + step * n as f64;
            let now = r.at(t);
            let big: Vec<usize> = (0..now.len()).filter(|k| change(&was, &now, *k) > SEEN).collect();
            if !big.is_empty() {
                let fine: Vec<Vec<f64>> = (0..=32).map(|p| r.at(t - step * (1.0 - p as f64 / 32.0))).collect();
                let most = |k: usize| fine.windows(2).map(|w| change(&w[0], &w[1], k)).fold(0.0, f64::max);
                let jump = |k: &usize| most(*k) > 0.5 * change(&was, &now, *k);
                out.extend(big.into_iter().find(jump).map(|k| (t, change(&was, &now, k))));
            }
            was = now;
        }
        out
    }

    /// Whatever it does, with the time it usually has for it and with less, and
    /// one thing soon after another.
    #[test]
    fn nothing_it_does_jumps() {
        // (The floor, a table, a shelf, over its head, behind it.)
        let places = ["[45,-5]", "[35,-80]", "[30,-185]", "[3,-220]", "[-30,-60]"];
        let mut all: Vec<String> = Vec::new();
        for p in places {
            all.push(format!(r#"{{"do":"pick_up","at":2,"until":3.2,"to":{p}}}"#));
            all.push(format!(
                r#"{{"do":"pick_up","at":0.5,"to":[45,-5]}},{{"do":"put_down","at":2.4,"to":{p},"before":0.3,"after":0.3}}"#
            ));
        }
        for a in [
            r#""do":"throw","to":[300,-120]"#,
            r#""do":"throw","how":"under","to":[300,-120]"#,
            r#""do":"startle","to":[200,0]"#,
            r#""do":"startle","to":[200,0],"before":0.15,"after":0.5"#,
            r#""do":"sit","until":3.5,"to":[-24,-50]"#,
            r#""do":"crouch","until":3"#,
            r#""do":"climb","until":4,"to":[30,-350]"#,
            r#""do":"climb","until":4,"to":[30,-350],"before":0.2"#,
        ] {
            all.push(format!(r#"{{{a},"at":2}}"#));
        }
        for gap in [0.6, 1.0] {
            let at = 1.6 + gap;
            for (a, b) in [(0, 1), (1, 0), (0, 2), (2, 1)] {
                let (a, b) = (places[a], places[b]);
                let first = format!(r#"{{"do":"pick_up","at":1.6,"to":{a}}}"#);
                all.push(format!(r#"{first},{{"do":"put_down","at":{at},"to":{b}}}"#));
                all.push(format!(r#"{first},{{"do":"pick_up","arm":"far","at":{at},"to":{b}}}"#));
            }
            all.push(format!(
                r#"{{"do":"pick_up","at":1.6,"to":[45,-5]}},{{"do":"throw","at":{at}}}"#
            ));
            let then = format!(r#"{{"do":"pick_up","at":{at},"to":[35,-80]}}"#);
            all.push(format!(r#"{{"do":"startle","size":0.2,"at":1.6}},{then}"#));
            all.push(format!(r#"{{"do":"sit","at":0.5,"until":1.6,"to":[-24,-50]}},{then}"#));
            all.push(format!(r#"{{"do":"throw","arm":"far","at":1.6}},{then}"#));
        }
        let mut bad = Vec::new();
        for (k, acts) in all.iter().enumerate() {
            let gait = ["none", "idle"][k % 2];
            // (With arms that give, and without.)
            for arms in ["", r#","stretch":1.15,"rise":1,"elbows":"free""#] {
                let j = jumps(&does(&format!(r#""gait":"{gait}"{arms}"#), acts), 0.8, 4.2);
                if let Some(worst) = j.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                    bad.push(format!("{gait}{arms} {acts}: {worst:?}"));
                }
            }
        }
        assert!(bad.is_empty(), "{} of {}: {bad:#?}", bad.len(), all.len());
    }

    /// A place out of reach that moves is followed without steps.
    #[test]
    fn it_leans_smoothly_to_what_is_out_of_reach() {
        let r = does(
            r#""reach_arm":{"keys":[[0,[120,-60]],[2,[90,-330]],[4,[-90,-300]]]}"#,
            r#"{"do":"crouch","at":9}"#,
        );
        assert_eq!(jumps(&r, 0.0, 4.0), Vec::new());
        let lean = |t: f64| spot(&r, "head", [0.0, -170.0], t);
        let far = |a: f64, b: f64| length(sub(lean(a), lean(b)));
        // (It moves by as much in each of two halves of a moment.)
        let moved: Vec<f64> = (1..400).map(|k| far(0.01 * k as f64, 0.01 * (k - 1) as f64)).collect();
        assert!(moved.iter().all(|d| *d < 2.0), "{moved:?}");
        assert!(far(0.0, 2.0) > 10.0, "{:?} {:?}", lean(0.0), lean(2.0));
    }

    /// One hand needs it to lean forward, the other back, and then the other
    /// way round: it goes from the one to the other without a step.
    #[test]
    fn it_leans_smoothly_from_one_hand_to_the_other() {
        let r = does(
            r#""reach_arm":{"keys":[[0,[57,-152]],[4,[50,-152]]]},"reach_arm_f":{"keys":[[0,[-44,-150]],[4,[-64,-152]]]}"#,
            r#"{"do":"crouch","at":9}"#,
        );
        assert_eq!(jumps(&r, 0.0, 4.0), Vec::new());
        let lean = |t: f64| spot(&r, "torso", [0.0, -150.0], t)[0];
        assert!(lean(0.1) > 1.0 && lean(3.9) < -2.0, "{} {}", lean(0.1), lean(3.9));
        let moved: Vec<f64> = (1..400)
            .map(|k| (lean(0.01 * k as f64) - lean(0.01 * (k - 1) as f64)).abs())
            .collect();
        assert!(moved.iter().all(|d| *d < 0.4), "{moved:?}");
    }

    /// A place to reach that comes up from low ahead of it to beside its hips
    /// (as a hand let go goes back to its own reach) only ever needs less of a
    /// lean, and the lean ends without a jolt.
    #[test]
    fn its_lean_only_lessens_as_what_it_reaches_comes_nearer() {
        let r = does(
            r#""reach_arm":{"keys":[[0,[40,-20]],[4,[10,-112]]]}"#,
            r#"{"do":"crouch","at":9}"#,
        );
        let b = r.bone("torso").unwrap();
        let lean = |t: f64| r.at(t)[ROOT + PER_BONE * b + 2];
        let all: Vec<f64> = (0..=4000).map(|k| lean(k as f64 / 1000.0)).collect();
        assert!(all[0].abs() > 5.0 && all[4000].abs() < 1e-9, "{} {}", all[0], all[4000]);
        let steps: Vec<f64> = all.windows(2).map(|w| (w[1] - w[0]) * all[0].signum()).collect();
        let more = steps.iter().position(|d| *d > 1e-9);
        assert!(
            more.is_none(),
            "it leans more again at {:?} s",
            more.map(|k| k as f64 / 1000.0)
        );
        // (A step in its pace stays as big however finely it is looked at.)
        let most = steps.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        let turns = steps.windows(2).fold(0.0_f64, |m, w| m.max((w[1] - w[0]).abs()));
        assert!(turns < 0.1 * most, "its lean changes pace at once: {turns} of {most}");
    }

    /// A mouth that is told nothing opens from how it was drawn, and shuts to
    /// that.
    #[test]
    fn a_startle_opens_a_mouth_without_a_step() {
        for (told, rest, most) in [("", 1.0, 1.5), (r#""mouth":0"#, 0.14, 0.7), (r#""talk":0"#, 0.14, 0.7)] {
            let mouth = r#"{"id":"mouth","parent":"head","pivot":[8,-165],"source":"a","mouth":true}"#;
            let r = does(told, &format!(r#"{mouth},{{"do":"startle","at":2,"to":[200,0]}}"#));
            let b = r.bone("mouth").unwrap();
            let open = |t: f64| r.at(t)[ROOT + PER_BONE * b + 4];
            let all: Vec<f64> = (0..2400).map(|k| open(k as f64 / 480.0)).collect();
            assert!(all.windows(2).all(|w| (w[1] - w[0]).abs() < 0.04), "{told}: {all:?}");
            let (least, big) = all.iter().fold((9.0_f64, 0.0_f64), |(a, b), x| (a.min(*x), b.max(*x)));
            assert!((least - rest).abs() < 1e-9 && big > most, "{told}: {least} {big}");
            assert!(
                (all[0] - rest).abs() < 1e-9 && (all[2399] - rest).abs() < 1e-9,
                "{told}"
            );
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

    /// On a seat too high for its feet to reach the ground with its thighs
    /// on the seat (a tall stool, or a chair for a child), its feet hang
    /// ahead of the seat under its knees: it doesn't stand in front of it.
    #[test]
    fn its_feet_hang_from_a_high_seat() {
        let r = does("", r#"{"do":"sit","to":[0,-90]}"#);
        let hip = spot(&r, "hips", [0.0, -100.0], 0.5);
        close(hip, [0.0, -103.0], 0.1);
        let knee = spot(&r, "shin_n", [0.0, -50.0], 0.5);
        assert!(knee[0] > 35.0 && knee[1] - hip[1] < 35.0, "{knee:?}");
        for foot in feet(&r, 0.5) {
            assert!(foot[1] < -20.0 && foot[0] > 30.0, "{foot:?}");
        }
        // Its toes are lower than its heels, and it may swing its legs.
        let toes = |more: &str, seat: f64| {
            let r = does(more, &format!(r#"{{"do":"sit","to":[0,{seat}]}}"#));
            sub(
                spot(&r, "foot_n", [20.0, 0.0], 0.5),
                spot(&r, "foot_n", [0.0, 0.0], 0.5),
            )
        };
        let hangs = toes("", -90.0);
        assert!(hangs[1] > 4.0 && hangs[0] > 15.0, "{hangs:?}");
        assert!(toes("", -64.0)[1].abs() < 0.1);
        let swings = toes(r#""turn_shin_n":-40"#, -90.0);
        assert!(swings[1] < -4.0, "{swings:?}");
        assert!(toes(r#""turn_shin_n":-40"#, -64.0)[1].abs() < 0.1);
        // (By themselves too, one after the other.)
        let r = does(r#""dangle":1"#, r#"{"do":"sit","to":[0,-90]}"#);
        let ahead = |t: f64| feet(&r, t).map(|f| f[0]);
        let (a, b) = (ahead(0.0), ahead(0.45));
        assert!((a[0] - b[0]).abs() > 8.0 && (a[1] - b[1]).abs() > 8.0, "{a:?} {b:?}");
        assert!((a[0] - b[0]) * (a[1] - b[1]) < 0.0, "{a:?} {b:?}");
        // (Its feet reach the ground from a seat a little lower, as before.)
        let r = does("", r#"{"do":"sit","to":[0,-64]}"#);
        for foot in feet(&r, 0.5) {
            assert!(foot[1].abs() < 0.1, "{foot:?}");
        }
        flows(
            &does("", r#"{"do":"sit","at":1,"until":3,"to":[0,-90]}"#),
            0.0,
            4.5,
            2.0,
        );
    }

    /// Who sits on something without being told where they stand (their own
    /// ground is above the seat), or on something a floor higher, has their
    /// feet on what that stands on.
    #[test]
    fn its_feet_go_to_the_ground_of_a_seat_when_its_own_is_out_of_reach() {
        let sits = |more: &str, to: &str| does(more, &format!(r#"{{"id":"s","do":"sit","to":{to}}}"#));
        let ground = r#""do_to_s/ground":[300,900]"#;
        let usual = feet(&sits(r#""position":[300,900]"#, "[300,840]"), 0.5);
        for own in ["", r#""position":[300,1300],"#] {
            let r = sits(&format!("{own}{ground}"), "[300,840]");
            for (foot, was) in feet(&r, 0.5).into_iter().zip(usual) {
                close(foot, was, 0.5);
            }
        }
        // (Its own ground is in reach, though a little lower.)
        let r = sits(&format!(r#""position":[300,905],{ground}"#), "[300,840]");
        assert!(feet(&r, 0.5).iter().all(|f| (f[1] - 905.0).abs() < 0.1));
        // (A seat that says nothing of that is as high as its shins.)
        for foot in feet(&sits("", "[300,840]"), 0.5) {
            assert!((foot[1] - 890.0).abs() < 0.1 && foot[0] > 335.0, "{foot:?}");
        }
        // Lifted off the ground in it, its feet hang.
        let up = r#""position":[300,900],"do_to_s/ground":{"expr":["300","900 - 300*t"]}"#;
        let r = sits(up, r#"{"expr":["300","840 - 300*t"]}"#);
        let toes = |t: f64| spot(&r, "foot_n", [20.0, 0.0], t)[1] - spot(&r, "foot_n", [0.0, 0.0], t)[1];
        assert!(toes(0.0).abs() < 0.1 && toes(1.0) > 4.0, "{} {}", toes(0.0), toes(1.0));
    }

    /// An arm posed to do something (raised, or its elbow bent) keeps its
    /// pose as it sits: only hands with nothing to do rest on its legs.
    #[test]
    fn a_posed_arm_keeps_its_pose_as_it_sits() {
        for (pose, at) in [
            (r#""turn_arm":160"#, [0.0, -165.0]),
            (r#""turn_fore":-110"#, [0.0, -100.0]),
        ] {
            let stands = near(&does(pose, r#"{"do":"crouch","at":9}"#), 0.5);
            let r = does(pose, r#"{"do":"sit","to":[0,-60]}"#);
            let sits = near(&r, 0.5);
            // (It sits 27 px lower.)
            assert!(
                length(sub(sits, add(stands, [0.0, 27.0]))) < 8.0,
                "{pose}: {sits:?} {stands:?}"
            );
            assert!(sits[1] < at[1], "{pose}: {sits:?}");
            let free = far(&r, 0.5);
            assert!(free[1] > -80.0 && free[0] > 10.0, "{pose}: {free:?}");
        }
        // How it stands (its forearms up) is such a pose as it sits; as it
        // lies its arms lie too, and only another pose keeps one up.
        let near = |ready: &str, does_: &str| {
            let stands = r#"{"pose":"ready","rest":true,"fore":-80}"#;
            let r = does(&format!(r#""pose_ready":{ready}"#), &format!("{stands},{does_}"));
            near(&r, 0.5)
        };
        let sits = near("1", r#"{"do":"sit","to":[0,-60]}"#);
        assert!(sits[1] < -85.0, "{sits:?}");
        let [lies, plain] = ["1", "0"].map(|ready| near(ready, r#"{"do":"lie"}"#));
        assert!(length(sub(lies, plain)) < 1.0, "{lies:?} {plain:?}");
        let up = near(r#"1,"turn_arm":-90"#, r#"{"do":"lie"}"#);
        assert!(up[1] < lies[1] - 10.0, "{up:?} {lies:?}");
    }

    #[test]
    fn a_skirt_lies_over_the_thighs_as_it_sits_or_crouches() {
        let skirt = r#"{"id":"skirt","parent":"hips","pivot":[0,-105],"tip":[0,0],"hang":0.85,"source":"a"}"#;
        // Standing, it is only what it is drawn as.
        assert_eq!(does("", skirt).draped().count(), 0);
        let r = does(
            "",
            &format!(r#"{skirt},{{"do":"sit","at":2,"until":4,"to":[-48,-50]}}"#),
        );
        let k = r.bones().position(|b| b.0 == "skirt").unwrap();
        assert_eq!(r.draped().collect::<Vec<_>>(), [k]);
        // How much it follows the legs, and falls from the knees.
        let much = |r: &Rig, t: f64| {
            let all = r.at(t);
            let d = &all[ROOT + PER_BONE * r.bones().count()..][..PER_DRAPE];
            (d[13], d[14])
        };
        for t in [0.0, 1.0, 5.0] {
            assert_eq!(much(&r, t), (0.0, 0.0), "at {t}");
        }
        for t in [2.0, 3.0, 4.0] {
            assert_eq!(much(&r, t), (1.0, 1.0), "at {t}");
        }
        let (down, _) = much(&r, 1.5);
        assert!(down > 0.0 && down < 1.0, "{down}");
        let r = does("", &format!(r#"{skirt},{{"do":"crouch","at":1,"until":2}}"#));
        assert_eq!(much(&r, 1.5), (1.0, 1.0));
        // One that also drapes goes with the legs all the time, and falls from
        // the knees as it sits.
        let both = skirt.replace(r#""hang":0.85"#, r#""hang":0.85,"drape":1"#);
        let r = does("", &format!(r#"{both},{{"do":"sit","at":2,"until":4,"to":[-48,-50]}}"#));
        assert_eq!((much(&r, 0.0), much(&r, 3.0)), ((1.0, 0.0), (1.0, 1.0)));
        // A sword that hangs from the hips, or cloth from the shoulders, isn't
        // a skirt.
        let not = [
            r#"{"id":"sword","parent":"hips","pivot":[0,-105],"tip":[-10,-20],"hang":1,"source":"a"}"#,
            r#"{"id":"cape","parent":"torso","pivot":[0,-155],"tip":[0,-45],"hang":0.7,"source":"a"}"#,
        ];
        for item in not {
            let r = does("", &format!(r#"{item},{{"do":"sit","to":[-48,-50]}}"#));
            assert_eq!(r.skirts().count(), 0, "{item}");
        }
        // Nor are a coat's skirts: ones that end at the knees (here at -50),
        // or that leave the legs bare in front, as its art shows them.
        let coat = r#"{"id":"skirt","parent":"hips","pivot":[0,-105],"tip":[0,-48],"hang":0.85,"source":"a"}"#;
        let r = does("", &format!(r#"{coat},{{"do":"sit","to":[-48,-50]}}"#));
        assert_eq!(r.skirts().count(), 0);
        let mut r = does("", &format!(r#"{skirt},{{"do":"sit","to":[-48,-50]}}"#));
        r.open_in_front(k);
        assert!(!r.skirt(k) && r.tail(k));
        // In front of the legs is a tenth of a leg forward of them, from
        // halfway down the thighs to near the knees.
        let front = r.front_of_legs();
        assert_eq!(front.len(), 5);
        for (f, y) in front.iter().zip([-75.0, -70.0, -65.0, -60.0, -55.0]) {
            assert!((f[1] - y).abs() < 1e-9 && f[0] > 5.0 && f[0] < 15.0, "{f:?}");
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

    /// What takes both hands goes up with the chest that lifts it, so it starts as
    /// gently as that: left where it lay until its arms are straight, it would be
    /// pulled up at once.
    #[test]
    fn a_load_is_lifted_gently() {
        // (It has a way of its own to hold it: that is where its arms go.)
        let r = does(
            r#""do_posed_lifts":true"#,
            r#"{"id":"lifts","do":"pick_up","at":2,"to":[33,-10],"arm":"both","apart":24}"#,
        );
        close(near(&r, 2.0), [33.0, -10.0], 0.3);
        close(near(&r, 3.5), [0.0, -90.0], 0.3);
        let frame = |k: usize| near(&r, 2.0 + k as f64 / 30.0);
        let speeds: Vec<f64> = (0..45).map(|k| length(sub(frame(k + 1), frame(k)))).collect();
        let jolt = speeds.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        assert!(jolt < 2.0, "{jolt} px faster from one frame to the next: {speeds:.1?}");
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

    /// A climb after a climb goes on from where the first got to: to the same
    /// hold it does nothing, higher it climbs on, and nothing jumps.
    #[test]
    fn it_climbs_on_from_where_it_got_to() {
        for rungs in ["", r#","rungs":20"#] {
            let climb = |at: f64, until: f64, to: f64| {
                format!(r#"{{"do":"climb","at":{at},"until":{until},"to":[45,{to}]{rungs}}}"#)
            };
            let once = does(r#""gait":"idle""#, &climb(1.0, 3.0, -300.0));
            let again = does(
                r#""gait":"idle""#,
                &format!("{},{}", climb(1.0, 3.0, -300.0), climb(4.0, 5.0, -300.0)),
            );
            for k in 0..140 {
                let t = 0.05 * k as f64;
                assert_eq!(once.at(t), again.at(t), "{rungs} at {t}");
            }
            let on = does(
                r#""gait":"idle""#,
                &format!("{},{}", climb(1.0, 3.0, -300.0), climb(4.0, 6.0, -420.0)),
            );
            assert_eq!(jumps(&on, 0.5, 7.0), Vec::new(), "{rungs}");
            flows(&on, 0.5, 7.0, 3.0);
            let hands = |t: f64| [near(&on, t), far(&on, t)];
            let top = |t: f64| hands(t).iter().map(|h| h[1]).fold(f64::MAX, f64::min);
            assert!((top(3.5) + 300.0).abs() < 12.0, "{rungs}: {}", top(3.5));
            assert!((top(7.0) + 420.0).abs() < 12.0, "{rungs}: {}", top(7.0));
            // Its hips never go higher than the hands can hold them.
            let hips = |t: f64| spot(&on, "hips", [0.0, -100.0], t)[1];
            assert!(
                hips(3.5) > top(3.5) && hips(7.0) > top(7.0),
                "{} {}",
                hips(3.5),
                hips(7.0)
            );
            // While a hand holds on, it stays, also as the second climb starts.
            for k in 0..300 {
                let t = 3.0 + 0.0095 * k as f64;
                let (a, b) = (hands(t), hands(t + 0.0095));
                let least = (0..2).map(|i| length(sub(a[i], b[i]))).fold(f64::MAX, f64::min);
                assert!(least < 0.2, "{rungs} at {t}: {least}");
            }
        }
    }

    /// A hand held still where the body goes by its shoulder: the arm goes
    /// round as it must, but never turns over at once.
    #[test]
    fn an_arm_goes_round_with_a_shoulder_that_passes_its_hand() {
        // (A free arm that has only half taken it, folded at its shoulder,
        // turns its forearm over as its hand goes out behind.)
        let free = r#","elbows":"free""#;
        for (below, until, more) in [5.0, 1.0, 12.0, -6.0]
            .iter()
            .flat_map(|b| [(b, 1.5, ""), (b, 1.3, free)])
        {
            let r = does(
                &format!(
                    r#""position":{{"keys":[[0,[-30,0]],[2,[30,0]]]}},"reach_arm":[0,{}],"reach_mix_arm":{{"keys":[[0,0],[{until},1]]}}{more}"#,
                    -150.0 + below
                ),
                r#"{"do":"crouch","at":9}"#,
            );
            assert_eq!(jumps(&r, 0.0, 2.0), Vec::new(), "{below}{more}");
            close(near(&r, 1.8), [0.0, -150.0 + below], 0.5);
        }
    }

    /// A line that takes the throwing hand while the arm goes round, behind
    /// and over the top, takes it without a jump, before the throw lets go or
    /// soon after; and one that lets go of it as it winds up lets it go so.
    /// (Not a place right behind its head: the shoulder steps forward under
    /// it, and that it passes `behind` is another matter.)
    #[test]
    fn a_hand_taken_while_it_throws_goes_there_without_a_jump() {
        let mut bad = Vec::new();
        let mut n = 0;
        for to in ["[40,-110]", "[30,-190]", "[-35,-120]", "[5,-205]"] {
            for keys in [
                "[1.7,0],[2.0,1]",
                "[1.85,0],[2.15,1]",
                "[1.9,0],[2.2,1]",
                "[2.0,0],[2.2,1]",
                "[1.6,0],[2.4,1]",
                "[1.3,0],[1.6,1]",
                "[1.0,1],[1.9,0]",
                "[1.7,1],[2.1,0]",
            ] {
                for how in ["over", "under"] {
                    n += 1;
                    let r = does(
                        &format!(r#""gait":"idle","reach_arm":{to},"reach_mix_arm":{{"keys":[{keys}]}}"#),
                        &format!(r#"{{"do":"throw","at":2,"how":"{how}"}}"#),
                    );
                    let j = jumps(&r, 0.9, 4.2);
                    if let Some(worst) = j.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                        bad.push(format!("{how} to {to}, mix {keys}: {worst:?}"));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{} of {n}: {bad:#?}", bad.len());
    }

    /// What it can't do is said, and it is there as if nobody had asked it to.
    #[test]
    fn what_it_cannot_do_is_said() {
        let bone = r#"{"id":"body","pivot":[0,0]},{"pose":"nod","body":10}"#;
        let made = |items: &str| {
            let n: Node = serde_json::from_str(&format!(r#"{{"op":"rig","items":[{items}]}}"#)).unwrap();
            Rig::of(&n)
        };
        let of = |items: &str| {
            let (rig, bad) = made(items);
            assert_eq!(rig.expect(items).at(3.0), made(bone).0.unwrap().at(3.0), "{items}");
            assert!(bad.iter().all(|w| w.error), "{items}");
            bad.iter()
                .map(|w| format!("{}: {}", w.at, w.why))
                .collect::<Vec<_>>()
                .join("; ")
        };
        for (act, why) in [
            (r#"{"id":"x","do":"dance","at":1}"#, "x: unknown `do` `dance`"),
            (r#"{"id":"x","do":"dance","at":1}"#, "climb; its poses: nod)"),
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
