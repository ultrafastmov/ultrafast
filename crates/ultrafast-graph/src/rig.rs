//! Rigs: where each bone of a figure is at a moment, from poses, joints that
//! turn, feet that stay where they land, and hands that reach.
//!
//! Everything is worked out in the figure's own space, as it was drawn at
//! rest: +x is the way it faces, y down, and (0, 0) is where it stands
//! unless it says otherwise. [`Rig::at`] gives each bone's place as a plain
//! transform, so nothing here knows how bones are drawn.

use crate::computed::Motion;
use crate::{Item, Node, Param};
use std::collections::{BTreeMap, HashMap};

/// Numbers [`Rig::at`] gives the whole figure, then each bone: the figure's
/// position and scale; a bone's position (where its pivot is), rotation
/// (degrees) and scale.
pub const ROOT: usize = 4;
pub const PER_BONE: usize = 5;

type P = [f64; 2];

fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

fn turned(p: P, a: f64) -> P {
    let (s, c) = a.sin_cos();
    [c * p[0] - s * p[1], s * p[0] + c * p[1]]
}

fn length(p: P) -> f64 {
    p[0].hypot(p[1])
}

fn angle(p: P) -> f64 {
    p[1].atan2(p[0])
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The turn from `a` to `b`, the short way.
fn toward(a: f64, b: f64) -> f64 {
    (b - a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

fn mixed(a: f64, b: f64, u: f64) -> f64 {
    a + toward(a, b) * u
}

/// How it steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gait {
    /// Legs are joints like any others.
    None,
    /// Feet stay where they stand.
    Idle,
    Walk,
    Run,
    Trot,
    Gallop,
}

impl Gait {
    pub const NAMES: &'static [(&'static str, Gait)] = &[
        ("none", Gait::None),
        ("idle", Gait::Idle),
        ("walk", Gait::Walk),
        ("run", Gait::Run),
        ("trot", Gait::Trot),
        ("gallop", Gait::Gallop),
    ];

    /// The share of a stride a foot is on the ground.
    fn down(self, legs: usize) -> f64 {
        match (self, legs) {
            (Gait::Walk, 0..=2) => 0.6,
            (Gait::Walk, _) => 0.66,
            (Gait::Run, _) => 0.36,
            (Gait::Trot, _) => 0.48,
            (Gait::Gallop, _) => 0.3,
            _ => 1.0,
        }
    }

    /// A stride's length, and how high feet lift, over a leg's length.
    fn size(self, legs: usize) -> (f64, f64) {
        match (self, legs) {
            (Gait::Walk, 0..=2) => (1.15, 0.12),
            (Gait::Walk, _) => (1.05, 0.14),
            (Gait::Run, _) => (2.2, 0.34),
            (Gait::Trot, _) => (1.5, 0.22),
            (Gait::Gallop, _) => (3.0, 0.34),
            _ => (1.0, 0.0),
        }
    }

    /// When in the stride a leg lands.
    fn lands(self, leg: Leg) -> f64 {
        match (self, leg) {
            (_, Leg::Near) => 0.0,
            (_, Leg::Far) => 0.5,
            (Gait::Trot | Gait::Run, Leg::NearHind | Leg::FarFore) => 0.0,
            (Gait::Trot | Gait::Run, _) => 0.5,
            (Gait::Gallop, Leg::NearHind) => 0.0,
            (Gait::Gallop, Leg::FarHind) => 0.12,
            (Gait::Gallop, Leg::NearFore) => 0.46,
            (Gait::Gallop, Leg::FarFore) => 0.6,
            (_, Leg::NearHind) => 0.0,
            (_, Leg::NearFore) => 0.25,
            (_, Leg::FarHind) => 0.5,
            (_, Leg::FarFore) => 0.75,
        }
    }
}

/// Which leg a bone is the top of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Leg {
    Near,
    Far,
    NearFore,
    FarFore,
    NearHind,
    FarHind,
}

impl Leg {
    pub const NAMES: &'static [(&'static str, Leg)] = &[
        ("near", Leg::Near),
        ("far", Leg::Far),
        ("near_fore", Leg::NearFore),
        ("far_fore", Leg::FarFore),
        ("near_hind", Leg::NearHind),
        ("far_hind", Leg::FarHind),
    ];
}

fn named<T: Copy>(names: &[(&str, T)], what: &str, s: &str) -> Result<T, String> {
    names.iter().find(|(n, _)| *n == s).map(|(_, v)| *v).ok_or_else(|| {
        let all: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
        format!("unknown {what} `{s}` ({})", all.join(" | "))
    })
}

#[derive(Clone)]
struct Bone {
    id: String,
    /// The node it shows.
    source: Option<String>,
    parent: Option<usize>,
    pivot: P,
    /// Where it ends, for the bones of an arm or leg.
    tip: Option<P>,
    /// Its middle joint bends forward (+1) or back (-1).
    bend: Option<f64>,
    leg: Option<Leg>,
    swing: f64,
    lag: f64,
    looks: Looks,
    blinks: bool,
    mouth: bool,
    breath: f64,
    turn: Option<Param>,
    shift: Option<Param>,
    reach: Option<(Param, Option<Param>)>,
    /// The point of it that its limb brings to what it reaches (rest px),
    /// when that is not where the limb ends.
    reach_at: Option<Param>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Looks {
    No,
    Head,
    /// By this many px.
    Eyes(f64),
}

#[derive(Clone)]
struct Pose {
    weight: Option<Param>,
    angles: Vec<(usize, Param)>,
    shift: Option<Param>,
}

/// What is worked out when bones are placed.
#[derive(Clone, Copy, Default)]
struct How<'a> {
    /// How much feet keep to the ground.
    planted: f64,
    /// Feet go where they stand or step.
    steps: bool,
    /// Arms and legs go where they reach.
    reach: bool,
    /// Only these bones (with a bone, all that hold it).
    only: Option<&'a [bool]>,
}

/// A figure: its bones, poses and how it moves.
#[derive(Clone)]
pub struct Rig {
    bones: Vec<Bone>,
    /// Bones, each after its parent.
    order: Vec<usize>,
    /// The first bone under each.
    child: Vec<Option<usize>>,
    poses: Vec<Pose>,
    params: BTreeMap<String, Param>,
    gait: Gait,
    legs: usize,
    seed: f64,
}

/// An arm or leg that reaches for something.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reaching {
    /// Its top bone.
    pub limb: usize,
    /// Where the point it brings is, and where that is to be, in the scene.
    pub is: P,
    pub to: P,
    /// How much it reaches, 0..1.
    pub much: f64,
}

/// What is wrong with a rig: the item or param, why, and whether it stops it.
#[derive(Debug, Clone, PartialEq)]
pub struct Wrong {
    pub at: String,
    pub why: String,
    pub error: bool,
}

fn wrong(at: impl Into<String>, why: impl Into<String>, error: bool) -> Wrong {
    Wrong {
        at: at.into(),
        why: why.into(),
        error,
    }
}

fn text<'a>(params: &'a BTreeMap<String, Param>, k: &str) -> Option<&'a str> {
    match params.get(k) {
        Some(Param::Text(s)) => Some(s),
        _ => None,
    }
}

fn on(params: &BTreeMap<String, Param>, k: &str) -> Option<bool> {
    match params.get(k) {
        Some(Param::Bool(b)) => Some(*b),
        Some(p) => p.eval(0.0).and_then(|v| v.first().map(|v| *v > 0.5)),
        None => None,
    }
}

fn number(params: &BTreeMap<String, Param>, k: &str) -> Option<f64> {
    params.get(k)?.eval(0.0)?.first().copied()
}

fn pair(params: &BTreeMap<String, Param>, k: &str) -> Option<P> {
    match params.get(k)?.eval(0.0)?.as_slice() {
        [a, b, ..] => Some([*a, *b]),
        _ => None,
    }
}

/// What an item says besides which bone it is and the angles of a pose.
const BONE_KEYS: &[&str] = &[
    "parent", "pivot", "tip", "bend", "leg", "swing", "lag", "looks", "blink", "mouth", "breath",
];
const POSE_KEYS: &[&str] = &["pose", "shift"];
/// Params that name a bone (`turn_head`), and those that name a pose.
const OF_BONES: &[&str] = &["reach_mix_", "reach_at_", "reach_", "turn_", "move_"];
const OF_POSES: &str = "pose_";

fn is_pose(i: &Item) -> bool {
    i.params.contains_key("pose")
}

impl Rig {
    /// The rig a node says, and what is wrong with it. None when that stops
    /// it.
    pub fn of(n: &Node) -> (Option<Rig>, Vec<Wrong>) {
        let mut bad: Vec<Wrong> = Vec::new();
        let bones: Vec<(usize, &Item)> = n.items.iter().enumerate().filter(|(_, i)| !is_pose(i)).collect();
        let ids: Vec<String> = bones.iter().map(|(k, i)| i.name(*k)).collect();
        let mut place: HashMap<&str, usize> = HashMap::new();
        for (b, id) in ids.iter().enumerate() {
            place.entry(id).or_insert(b);
        }
        if bones.is_empty() {
            bad.push(wrong(
                "",
                "a `rig` needs bones: items with an `id`, a `pivot` and a `source`",
                true,
            ));
            return (None, bad);
        }
        let near = |k: &str| {
            let close = |n: &str| n.chars().zip(k.chars()).take_while(|(a, b)| a == b).count();
            let best = ids.iter().max_by_key(|n| close(n)).filter(|n| close(n) > 0);
            best.map(|b| format!(" (did you mean `{b}`?)")).unwrap_or_default()
        };
        let mut out: Vec<Bone> = Vec::new();
        for ((_, item), id) in bones.iter().zip(&ids) {
            let p = &item.params;
            let parent = match text(p, "parent") {
                None => None,
                Some(name) => {
                    if !place.contains_key(name) {
                        let why = format!("`parent`: there is no bone `{name}`{}", near(name));
                        bad.push(wrong(id, why, true));
                    }
                    place.get(name).copied()
                }
            };
            let leg = text(p, "leg").and_then(|s| match named(Leg::NAMES, "leg", s) {
                Ok(l) => Some(l),
                Err(why) => {
                    bad.push(wrong(id, why, true));
                    None
                }
            });
            let looks = match (text(p, "looks"), id.as_str()) {
                (Some("eyes"), _) => Looks::Eyes(3.0),
                (Some("head"), _) | (None, "head") => Looks::Head,
                _ => Looks::No,
            };
            let breath = match (number(p, "breath"), id.as_str()) {
                (Some(b), _) => b,
                (None, "torso" | "chest" | "body") => 1.0,
                _ => 0.0,
            };
            let bend = text(p, "bend").map(|b| if b == "back" { -1.0 } else { 1.0 });
            let pivot = pair(p, "pivot").unwrap_or([0.0; 2]);
            if !p.contains_key("pivot") && parent.is_some() {
                bad.push(wrong(id, "no `pivot`: it turns about (0, 0)", false));
            }
            let of = |k: &str| n.params.get(&format!("{k}{id}")).cloned();
            out.push(Bone {
                id: id.clone(),
                source: item.source.clone(),
                parent,
                pivot,
                tip: pair(p, "tip"),
                bend,
                leg,
                swing: number(p, "swing").unwrap_or(0.0),
                lag: number(p, "lag").unwrap_or(0.0).clamp(0.0, 4.0),
                looks,
                blinks: on(p, "blink").unwrap_or(false),
                mouth: on(p, "mouth").unwrap_or(false),
                breath,
                turn: of("turn_"),
                shift: of("move_"),
                reach: of("reach_").map(|r| (r, of("reach_mix_"))),
                reach_at: of("reach_at_"),
            });
        }
        // Parents before children.
        let mut order = Vec::new();
        let mut done = vec![false; out.len()];
        loop {
            let before = order.len();
            for b in 0..out.len() {
                if !done[b] && out[b].parent.is_none_or(|p| done[p]) {
                    done[b] = true;
                    order.push(b);
                }
            }
            if order.len() == before {
                break;
            }
        }
        for (b, _) in done.iter().enumerate().filter(|(_, d)| !**d) {
            bad.push(wrong(&out[b].id, "`parent`: these bones hold one another", true));
        }
        let mut child = vec![None; out.len()];
        for &b in &order {
            if let Some(p) = out[b].parent
                && child[p].is_none()
            {
                child[p] = Some(b);
            }
        }
        let mut poses = Vec::new();
        let mut names: Vec<&str> = Vec::new();
        for item in n.items.iter().filter(|i| is_pose(i)) {
            let Some(name) = text(&item.params, "pose") else {
                bad.push(wrong("", "`pose`: a name, as text", true));
                continue;
            };
            names.push(name);
            let mut angles = Vec::new();
            for (k, v) in &item.params {
                match place.get(k.as_str()) {
                    Some(b) => angles.push((*b, v.clone())),
                    None if POSE_KEYS.contains(&k.as_str()) => {}
                    None => bad.push(wrong(name, format!("there is no bone `{k}`{}", near(k)), false)),
                }
            }
            poses.push(Pose {
                weight: n.params.get(&format!("{OF_POSES}{name}")).cloned(),
                angles,
                shift: item.params.get("shift").cloned(),
            });
        }
        for k in n.params.keys() {
            if let Some(name) = k.strip_prefix(OF_POSES) {
                if !names.contains(&name) {
                    let have = names.join(", ");
                    bad.push(wrong("", format!("`{k}`: there is no pose `{name}` ({have})"), false));
                }
            } else if let Some(name) = OF_BONES.iter().find_map(|p| k.strip_prefix(p))
                && !place.contains_key(name)
            {
                bad.push(wrong(
                    "",
                    format!("`{k}`: there is no bone `{name}`{}", near(name)),
                    false,
                ));
            }
        }
        let gait = match text(&n.params, "gait") {
            None => Gait::None,
            Some(s) => named(Gait::NAMES, "gait", s).unwrap_or_else(|why| {
                bad.push(wrong("", why, true));
                Gait::None
            }),
        };
        let legs = out.iter().filter(|b| b.leg.is_some()).count();
        if gait != Gait::None && legs == 0 {
            let why = "`gait`: no bone says which `leg` it is the top of, so nothing steps";
            bad.push(wrong("", why, false));
        }
        for (b, bone) in out.iter().enumerate() {
            if (bone.leg.is_some() || bone.reach.is_some()) && child[b].is_none() {
                let why = "a leg, or an arm that reaches, needs a second bone under it";
                bad.push(wrong(&bone.id, why, true));
            }
        }
        if bad.iter().any(|w| w.error) {
            return (None, bad);
        }
        let rig = Rig {
            bones: out,
            order,
            child,
            poses,
            params: n.params.clone(),
            gait,
            legs,
            seed: number(&n.params, "seed").unwrap_or(1.0),
        };
        (Some(rig), bad)
    }

    /// Whether an item of a rig may say `k`: a bone's keys, or in a pose the
    /// name of a bone.
    pub fn takes(n: &Node, item: &Item, k: &str) -> bool {
        match is_pose(item) {
            true => POSE_KEYS.contains(&k) || n.items.iter().enumerate().any(|(i, b)| !is_pose(b) && b.name(i) == k),
            false => BONE_KEYS.contains(&k),
        }
    }

    /// Each bone's name, the node it shows, and its pivot; in the order they
    /// are drawn.
    pub fn bones(&self) -> impl Iterator<Item = (&str, Option<&String>, P)> {
        self.bones.iter().map(|b| (b.id.as_str(), b.source.as_ref(), b.pivot))
    }

    /// The bone named `id`.
    pub fn bone(&self, id: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.id == id)
    }

    /// Where a bone ends, at rest: its `tip`, else where the next bone turns,
    /// else where it turns itself.
    pub fn end(&self, b: usize) -> P {
        let next = || self.child[b].map(|c| self.bones[c].pivot);
        self.bones[b].tip.or_else(next).unwrap_or(self.bones[b].pivot)
    }

    /// Where a bone turns, at rest.
    pub fn pivot(&self, b: usize) -> P {
        self.bones[b].pivot
    }

    /// The name of a bone.
    pub fn name(&self, b: usize) -> &str {
        &self.bones[b].id
    }

    /// The top of the arm or leg that bone `b` is under: its lower bone, the
    /// hand or foot, or what that holds.
    pub fn limb(&self, b: usize) -> Option<usize> {
        // (low, top) from the bone up.
        let mut pairs = Vec::new();
        let mut low = b;
        while let Some(top) = self.bones[low].parent {
            pairs.push((low, top));
            low = top;
        }
        let told = |top: usize| {
            let t = &self.bones[top];
            let named = ["arm", "leg", "thigh"].iter().any(|n| t.id.starts_with(n));
            named || t.leg.is_some() || t.bend.is_some() || t.reach.is_some()
        };
        let first = |(low, top): &(usize, usize)| self.child[*top] == Some(*low);
        // (`arm_near_fore` is an arm's name too: the topmost counts.)
        let by_name = pairs.iter().rev().find(|p| told(p.1) && first(p));
        let by_tip = || pairs.iter().find(|p| self.bones[p.0].tip.is_some() && first(p));
        by_name.or_else(by_tip).map(|p| p.1)
    }

    /// Where what is drawn on bone `b` (rest px) is at `t` in the scene the
    /// figure stands in, as a transform `[a, b, c, d, e, f]`: (x, y) goes to
    /// (a x + c y + e, b x + d y + f). Asks only for what that bone depends
    /// on: what another arm reaches for may follow this one.
    pub fn bone_at(&self, b: usize, t: f64) -> [f64; 6] {
        self.one(b, t, true)
    }

    /// [`Rig::bone_at`] as it is posed, reaching for nothing.
    pub fn bone_posed(&self, b: usize, t: f64) -> [f64; 6] {
        self.one(b, t, false)
    }

    fn one(&self, b: usize, t: f64, reach: bool) -> [f64; 6] {
        let mut only = vec![false; self.bones.len()];
        let mut on = Some(b);
        while let Some(k) = on {
            only[k] = true;
            on = self.bones[k].parent;
        }
        let how = How {
            reach,
            only: Some(&only),
            ..Default::default()
        };
        let p = self.solve(t, true, how)[b];
        let pivot = self.bones[b].pivot;
        let (at, s) = self.root(t);
        let x = turned([p.scale[0], 0.0], p.turn);
        let y = turned([0.0, p.scale[1]], p.turn);
        let o = sub(
            p.at,
            [x[0] * pivot[0] + y[0] * pivot[1], x[1] * pivot[0] + y[1] * pivot[1]],
        );
        [
            s[0] * x[0],
            s[1] * x[1],
            s[0] * y[0],
            s[1] * y[1],
            at[0] + s[0] * o[0],
            at[1] + s[1] * o[1],
        ]
    }

    /// Where the figure itself (rest px, no bone's turn) is at `t`, as
    /// [`Rig::bone_at`] says it.
    pub fn root_at(&self, t: f64) -> [f64; 6] {
        let (at, s) = self.root(t);
        [s[0], 0.0, 0.0, s[1], at[0], at[1]]
    }

    /// The arms and legs that reach for something at `t`.
    pub fn reaching(&self, t: f64) -> Vec<Reaching> {
        let how = How {
            reach: true,
            ..Default::default()
        };
        let (mut placed, turn) = (None, self.posed(t).0);
        let (at, s) = self.root(t);
        let mut out = Vec::new();
        for (b, bone) in self.bones.iter().enumerate() {
            let Some((to, mix)) = &bone.reach else { continue };
            let much = mix.as_ref().and_then(|m| m.eval(t)).map_or(1.0, |v| v[0]);
            let to = to.eval(t);
            let (Some([x, y, ..]), true) = (to.as_deref(), much > 0.0) else {
                continue;
            };
            let Some((low, end)) = self.brings(b, &turn, t) else {
                continue;
            };
            let p = placed.get_or_insert_with(|| self.solve(t, true, how))[low];
            let end = add(p.at, turned(sub(end, self.bones[low].pivot), p.turn));
            out.push(Reaching {
                limb: b,
                is: [at[0] + s[0] * end[0], at[1] + s[1] * end[1]],
                to: [*x, *y],
                much: much.min(1.0),
            });
        }
        out
    }

    /// Whether anything about it changes with time.
    pub fn moves(&self) -> bool {
        let animated = |p: &Option<Param>| p.as_ref().is_some_and(Param::is_animated);
        self.params.values().any(Param::is_animated)
            || self
                .poses
                .iter()
                .any(|p| animated(&p.weight) || animated(&p.shift) || p.angles.iter().any(|(_, a)| a.is_animated()))
            || ["breathe", "blink", "talk"]
                .iter()
                .any(|k| self.num(k, 0.0, 0.0) != 0.0)
    }

    fn num(&self, k: &str, t: f64, d: f64) -> f64 {
        let v = self.params.get(k).and_then(|p| p.eval(t));
        v.and_then(|v| v.first().copied()).unwrap_or(d)
    }

    fn two(&self, k: &str, t: f64) -> Option<P> {
        match self.params.get(k)?.eval(t)?.as_slice() {
            [a, b, ..] => Some([*a, *b]),
            [a] => Some([*a, *a]),
            [] => None,
        }
    }

    fn flipped(&self, t: f64) -> bool {
        match self.params.get("flip") {
            Some(Param::Bool(b)) => *b,
            Some(p) => p.eval(t).and_then(|v| v.first().map(|v| *v > 0.5)).unwrap_or(false),
            None => false,
        }
    }

    /// Where the figure stands and its scale, x turned when it faces left.
    fn root(&self, t: f64) -> (P, P) {
        let s = self.num("scale", t, 1.0);
        let side = if self.flipped(t) { -1.0 } else { 1.0 };
        let mut at = self.two("position", t).unwrap_or([0.0; 2]);
        if !on(&self.params, "in_place").unwrap_or(false) {
            at[0] += side * self.num("travel", t, 0.0);
        }
        (at, [s * side, s])
    }

    /// A point of the scene in the figure's own space.
    fn inward(&self, p: P, t: f64) -> P {
        let (at, s) = self.root(t);
        let d = sub(p, at);
        [
            d[0] / if s[0] == 0.0 { 1.0 } else { s[0] },
            d[1] / if s[1] == 0.0 { 1.0 } else { s[1] },
        ]
    }

    /// The last bone of the arm or leg whose top is `b`: its hand or foot, or
    /// its lower bone.
    pub fn last(&self, b: usize) -> Option<usize> {
        let low = self.child[b]?;
        Some(self.child[low].unwrap_or(low))
    }

    /// The end of the lower bone of an arm or leg whose top is `b`: that
    /// bone, and its end at rest.
    pub fn lower(&self, b: usize) -> Option<(usize, P)> {
        let low = self.child[b]?;
        let bone = &self.bones[low];
        let end = bone.tip.or_else(|| self.child[low].map(|c| self.bones[c].pivot));
        Some((
            low,
            end.unwrap_or_else(|| add(bone.pivot, sub(bone.pivot, self.bones[b].pivot))),
        ))
    }

    /// What the limb whose top is `b` brings to what it reaches: its lower
    /// bone and the point, as the lower bone carries it at rest.
    fn brings(&self, b: usize, turn: &[f64], t: f64) -> Option<(usize, P)> {
        let (low, end) = self.lower(b)?;
        // (No number: it doesn't count now.)
        let of = |b: usize| match self.bones[b].reach_at.as_ref()?.eval(t)?.as_slice() {
            [x, y, ..] if x.is_finite() && y.is_finite() => Some([*x, *y]),
            _ => None,
        };
        // Told by the limb, it is on its last bone; else on the one named.
        let under = |k: usize| {
            let mut at = Some(k);
            while let Some(k) = at.filter(|k| *k != low) {
                at = self.bones[k].parent;
            }
            at.is_some()
        };
        let told = match of(b) {
            Some(p) => Some((self.child[low].unwrap_or(low), p)),
            None => (0..self.bones.len())
                .filter(|k| self.bones[*k].reach_at.is_some() && under(*k))
                .find_map(|k| Some((k, of(k)?))),
        };
        let Some((mut on, mut at)) = told else {
            return Some((low, end));
        };
        // (A hand turns on the wrist, whatever the arm does.)
        while on != low {
            let pivot = self.bones[on].pivot;
            at = add(pivot, turned(sub(at, pivot), turn[on]));
            on = self.bones[on].parent?;
        }
        Some((low, at))
    }

    /// The length of a leg.
    fn leg_length(&self) -> f64 {
        let first = self.bones.iter().position(|b| b.leg.is_some());
        let of = |b: usize| {
            let (low, end) = self.lower(b)?;
            let knee = self.bones[low].pivot;
            Some(length(sub(knee, self.bones[b].pivot)) + length(sub(end, knee)))
        };
        first.and_then(of).unwrap_or(100.0).max(1.0)
    }

    /// How far along its stride it is, and how much it steps at all (0
    /// standing, 1 under way), with a stride's length in its own px.
    fn stride(&self, t: f64) -> (f64, f64, f64) {
        let (long, _) = self.gait.size(self.legs);
        let stride = self.num("stride", t, long * self.leg_length()).max(1.0);
        let scale = self.num("scale", t, 1.0).abs().max(1e-6);
        let travel = |t: f64| self.num("travel", t, 0.0) / scale;
        let step = travel(t) / stride;
        // Under way by how fast it goes: a figure that stops puts its feet
        // together.
        let over = 0.1;
        let speed = (travel(t + over) - travel(t - over)).abs() / (2.0 * over);
        let moving = match self.gait {
            Gait::None | Gait::Idle => 0.0,
            _ => smooth(speed / (0.35 * stride)),
        };
        (step, moving, stride)
    }

    /// Where a leg's foot is, from where it stands at rest (in its own
    /// space), whether it is on the ground, and the foot's pitch.
    fn foot(&self, leg: Leg, t: f64) -> (P, bool, f64) {
        let (step, moving, stride) = self.stride(t);
        if moving <= 0.0 {
            return ([0.0; 2], true, 0.0);
        }
        let down = self.gait.down(self.legs);
        let (_, high) = self.gait.size(self.legs);
        let lift = self.num("lift", t, high * self.leg_length());
        let u = (step - self.gait.lands(leg)).rem_euclid(1.0);
        let half = stride * down / 2.0;
        let (at, stands, pitch) = if u < down {
            // On the ground, it goes back just as the body goes forward.
            let roll = smooth((u / down - 0.7) / 0.3);
            ([half - stride * u, 0.0], true, 0.35 * roll)
        } else {
            let v = (u - down) / (1.0 - down);
            let x = -half + 2.0 * half * smooth(v);
            let y = -lift * (std::f64::consts::PI * v.powf(0.8)).sin().max(0.0);
            (
                [x, y],
                false,
                0.35 * (1.0 - smooth(v * 2.2)) - 0.2 * smooth((v - 0.5) * 2.0),
            )
        };
        ([at[0] * moving, at[1] * moving], stands, pitch * moving)
    }

    /// How far off the ground the whole figure is: only while no foot is on
    /// it.
    fn air(&self, t: f64) -> f64 {
        let high = match self.gait {
            Gait::Run => 0.09,
            Gait::Gallop => 0.12,
            Gait::Trot => 0.03,
            _ => return 0.0,
        };
        let (step, moving, _) = self.stride(t);
        let down = self.gait.down(self.legs);
        // Since the last foot left the ground, and until the next lands.
        let (mut since, mut until) = (f64::MAX, f64::MAX);
        for leg in self.bones.iter().filter_map(|b| b.leg) {
            let u = (step - self.gait.lands(leg)).rem_euclid(1.0);
            if u < down {
                return 0.0;
            }
            since = since.min(u - down);
            until = until.min(1.0 - u);
        }
        let up = (std::f64::consts::PI * since / (since + until).max(1e-9)).sin();
        high * self.leg_length() * up * up * moving
    }

    /// A joint's turn (radians) and shift from poses and its own params, at
    /// `t`.
    fn posed(&self, t: f64) -> (Vec<f64>, Vec<P>, P) {
        let mut turn = vec![0.0; self.bones.len()];
        let mut shift = vec![[0.0; 2]; self.bones.len()];
        let mut whole = [0.0; 2];
        let num = |p: &Param| p.eval(t).and_then(|v| v.first().copied()).unwrap_or(0.0);
        let two = |p: &Param| match p.eval(t).as_deref() {
            Some([a, b, ..]) => [*a, *b],
            _ => [0.0; 2],
        };
        for p in &self.poses {
            let w = p.weight.as_ref().map_or(0.0, num);
            if w == 0.0 {
                continue;
            }
            for (b, a) in &p.angles {
                turn[*b] += w * num(a);
            }
            if let Some(s) = &p.shift {
                let s = two(s);
                whole = add(whole, [w * s[0], w * s[1]]);
            }
        }
        for (b, bone) in self.bones.iter().enumerate() {
            turn[b] += bone.turn.as_ref().map_or(0.0, num);
            if let Some(s) = &bone.shift {
                shift[b] = two(s);
            }
        }
        let (step, moving, _) = self.stride(t);
        for (b, bone) in self.bones.iter().enumerate() {
            turn[b] += bone.swing * moving * (step * std::f64::consts::TAU).cos();
        }
        // A gallop rocks the body.
        if self.gait == Gait::Gallop {
            for (b, bone) in self.bones.iter().enumerate() {
                if bone.parent.is_none() {
                    turn[b] += 4.0 * moving * ((step - 0.1) * std::f64::consts::TAU).sin();
                }
            }
        }
        (turn.into_iter().map(f64::to_radians).collect(), shift, whole)
    }

    /// The bones' places at `t`. `late`: with what follows late.
    fn solve(&self, t: f64, late: bool, how: How) -> Vec<Placed> {
        let (turn, shift, whole) = self.posed(t);
        let planted = match self.gait {
            Gait::None => 0.0,
            _ => self.num("planted", t, 1.0).clamp(0.0, 1.0),
        };
        // How far the body sinks so that the feet on the ground stay there.
        let mut sink = 0.0;
        if planted > 0.0 {
            let up = self.place(t, &turn, &shift, whole, How::default());
            for (b, bone) in self.bones.iter().enumerate() {
                let (Some(leg), Some((low, end))) = (bone.leg, self.lower(b)) else {
                    continue;
                };
                let (off, _, _) = self.foot(leg, t);
                let knee = self.bones[low].pivot;
                let long = (length(sub(knee, bone.pivot)) + length(sub(end, knee))) * 0.999;
                let d = sub(add(end, off), up[b].at);
                let most = (long * long - d[0] * d[0]).max(0.0).sqrt();
                sink = f64::max(sink, d[1] - most);
            }
            sink -= self.air(t);
            sink *= planted;
        }
        let how = How {
            planted,
            steps: true,
            ..how
        };
        let asked = |b: usize| how.only.is_none_or(|o| o[b]);
        if late
            && self
                .bones
                .iter()
                .enumerate()
                .any(|(b, bone)| bone.lag > 0.0 && asked(b))
        {
            return self.follow(t, turn, &shift, add(whole, [0.0, sink]), how);
        }
        self.place(t, &turn, &shift, add(whole, [0.0, sink]), how)
    }

    /// The same with bones that follow late: each keeps some of where what
    /// holds it pointed, and drags behind as it is carried along.
    fn follow(&self, t: f64, mut turn: Vec<f64>, shift: &[P], whole: P, how: How) -> Vec<Placed> {
        let now = self.solve(t, false, how);
        let root = |t: f64| {
            let (at, s) = self.root(t);
            (at, s[0])
        };
        let mut before: HashMap<u64, Vec<Placed>> = HashMap::new();
        for &b in &self.order {
            let bone = &self.bones[b];
            let (true, Some(p)) = (bone.lag > 0.0, bone.parent) else {
                continue;
            };
            if how.only.is_some_and(|o| !o[b]) {
                continue;
            }
            let was = before
                .entry(bone.lag.to_bits())
                .or_insert_with(|| self.solve(t - bone.lag, false, how));
            let held = toward(now[p].turn, was[p].turn);
            // Carried forward, it hangs back.
            let ((a, sx), (z, _)) = (root(t), root(t - bone.lag));
            let carried = (a[0] - z[0]) / if sx == 0.0 { 1.0 } else { sx } + now[b].at[0] - was[b].at[0];
            let reach = self
                .lower(b)
                .map_or(60.0, |(_, end)| length(sub(end, bone.pivot)))
                .max(10.0);
            let hangs = bone.tip.is_none_or(|tip| tip[1] >= bone.pivot[1] - 1.0);
            let drag = (carried / (reach * 4.0)).clamp(-0.6, 0.6) * if hangs { 1.0 } else { -1.0 };
            turn[b] += held + drag;
        }
        self.place(t, &turn, shift, whole, how)
    }

    /// Puts every bone where its joints say, hands and feet where they reach
    /// or step (see [`How`]).
    fn place(&self, t: f64, turn: &[f64], shift: &[P], whole: P, how: How) -> Vec<Placed> {
        let mut out = vec![Placed::default(); self.bones.len()];
        // Turns (as drawn, not from the parent) that reaching gives bones.
        let mut held: Vec<Option<(f64, f64)>> = vec![None; self.bones.len()];
        let breathe = self.num("breathe", t, 0.0);
        let breath = (t * std::f64::consts::TAU / 3.4 + self.seed).sin();
        let look = self.two("look", t).map(|p| self.inward(p, t));
        let much = self.num("look_amount", t, 1.0);
        let blink = self.num("blink", t, 0.0) * self.lids(t);
        let mouth = self.open(t);
        for &b in &self.order {
            if how.only.is_some_and(|o| !o[b]) {
                continue;
            }
            let bone = &self.bones[b];
            let (at, base) = match bone.parent {
                None => (add(bone.pivot, whole), 0.0),
                Some(p) => {
                    let o = &out[p];
                    let d = sub(bone.pivot, self.bones[p].pivot);
                    (
                        add(o.at, turned([d[0] * o.scale[0], d[1] * o.scale[1]], o.turn)),
                        o.turn,
                    )
                }
            };
            let mut at = add(at, shift[b]);
            let mut facing = base + turn[b];
            if let Some((a, w)) = held[b] {
                facing = mixed(facing, a, w);
            }
            if let (Looks::Head, Some(p)) = (bone.looks, look) {
                let d = sub(p, at);
                let a = d[1].atan2(d[0].abs().max(1.0));
                facing += (a * 0.7).clamp(-0.6, 0.5) * much;
            }
            if let (Looks::Eyes(far), Some(p)) = (bone.looks, look) {
                let d = sub(p, at);
                let l = length(d).max(1e-6);
                at = add(at, [d[0] / l * far * much, d[1] / l * far * much]);
            }
            let mut scale = [1.0, 1.0];
            if bone.breath != 0.0 && breathe != 0.0 {
                let k = bone.breath * breathe * breath;
                scale = [1.0 + 0.004 * k, 1.0 + 0.012 * k];
            }
            if bone.blinks {
                scale[1] *= 1.0 - 0.94 * blink.clamp(0.0, 1.0);
            }
            if bone.mouth
                && let Some(open) = mouth
            {
                scale[1] *= 0.14 + 0.86 * open;
            }
            out[b] = Placed {
                at,
                turn: facing,
                scale,
            };
            // An arm that reaches, or a leg with a place for its foot.
            let reach = bone.reach.as_ref().filter(|_| how.reach).and_then(|(p, mix)| {
                let w = mix.as_ref().and_then(|m| m.eval(t)).map_or(1.0, |v| v[0]);
                let w = w.clamp(0.0, 1.0);
                if w <= 0.0 {
                    return None;
                }
                let v = p.eval(t)?;
                Some((self.inward([*v.first()?, *v.get(1)?], t), w))
            });
            let stepped = bone.leg.filter(|_| how.steps && how.planted > 0.0).and_then(|leg| {
                let (off, stands, pitch) = self.foot(leg, t);
                let air = if stands { 0.0 } else { self.air(t) };
                let (low, end) = self.lower(b)?;
                Some((low, end, add(end, sub(off, [0.0, air])), pitch))
            });
            let (low, end, to, w, pitch) = match (reach, stepped) {
                (Some((to, w)), None) => {
                    let Some((low, end)) = self.brings(b, turn, t) else {
                        continue;
                    };
                    (low, end, to, w, None)
                }
                // From where it steps to what it reaches.
                (Some((to, m)), Some((_, foot, step, pitch))) => {
                    let Some((low, end)) = self.brings(b, turn, t) else {
                        continue;
                    };
                    let step = add(step, sub(end, foot));
                    let to = [step[0] + (to[0] - step[0]) * m, step[1] + (to[1] - step[1]) * m];
                    let w = how.planted + (1.0 - how.planted) * m;
                    (low, end, to, w, Some((pitch, how.planted * (1.0 - m))))
                }
                (None, Some((low, end, to, pitch))) => (low, end, to, how.planted, Some((pitch, how.planted))),
                (None, None) => continue,
            };
            let knee = self.bones[low].pivot;
            let (u, l) = (sub(knee, bone.pivot), sub(end, knee));
            // Elbows bend back, knees forward, unless they say.
            let bend = bone.bend.unwrap_or(if bone.leg.is_some() { 1.0 } else { -1.0 });
            let (a1, a2) = two_bones(at, to, length(u), length(l), bend);
            let (top, bottom) = (a1 - angle(u), a2 - angle(l));
            out[b].turn = mixed(facing, top, w);
            held[low] = Some((bottom, w));
            if let (Some(pitch), Some(foot)) = (pitch, self.child[low]) {
                held[foot] = Some(pitch);
            }
        }
        out
    }

    /// How shut the eyes are: a short blink every few seconds.
    fn lids(&self, t: f64) -> f64 {
        let every = 3.4;
        let k = (t / every).floor();
        (-1..=0)
            .map(|i| {
                let k = k + i as f64;
                let at = (k + 0.15 + 0.7 * hash(k, self.seed)) * every;
                let d = ((t - at) / 0.075).abs();
                smooth(1.4 - d)
            })
            .fold(0.0, f64::max)
    }

    /// How open the mouth is, 0..1: as told, and chattering by itself.
    fn open(&self, t: f64) -> Option<f64> {
        if !self.params.contains_key("mouth") && !self.params.contains_key("talk") {
            return None;
        }
        let told = self.num("mouth", t, 0.0);
        let talk = self.num("talk", t, 0.0).clamp(0.0, 1.0);
        let x = t * 8.5;
        let k = x.floor();
        let f = smooth(x - k);
        let chatter = hash(k, self.seed + 5.0) * (1.0 - f) + hash(k + 1.0, self.seed + 5.0) * f;
        Some((told + talk * chatter).clamp(0.0, 1.0))
    }
}

/// Random but always the same, 0..1.
fn hash(a: f64, b: f64) -> f64 {
    let mut h = (a as i64 as u32).wrapping_mul(0x9E37_79B9) ^ ((b * 16.0) as i64 as u32).wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h as f64 / u32::MAX as f64
}

/// The directions of two bones of lengths `a` and `b`, from `from`, whose end
/// comes as near to `to` as it can. `bend`: the middle joint goes forward
/// (+1) or back.
fn two_bones(from: P, to: P, a: f64, b: f64, bend: f64) -> (f64, f64) {
    let d = sub(to, from);
    let far = length(d).clamp((a - b).abs() + 1e-6, (a + b) * 0.9999).max(1e-6);
    let way = if length(d) > 1e-9 {
        angle(d)
    } else {
        std::f64::consts::FRAC_PI_2
    };
    let cos = ((a * a + far * far - b * b) / (2.0 * a.max(1e-9) * far)).clamp(-1.0, 1.0);
    // (y is down: a smaller angle from "down" is more forward.)
    let top = way - bend * cos.acos();
    let joint = [from[0] + top.cos() * a, from[1] + top.sin() * a];
    let end = [from[0] + way.cos() * far, from[1] + way.sin() * far];
    (top, angle(sub(end, joint)))
}

#[derive(Debug, Clone, Copy, Default)]
struct Placed {
    /// Where its pivot is.
    at: P,
    /// Its turn from how it was drawn, radians.
    turn: f64,
    scale: P,
}

impl Rig {
    fn numbers(&self, t: f64, how: How) -> Vec<f64> {
        let (at, s) = self.root(t);
        let mut out = vec![at[0], at[1], s[0], s[1]];
        for p in self.solve(t, true, how) {
            out.extend([p.at[0], p.at[1], p.turn.to_degrees(), p.scale[0], p.scale[1]]);
        }
        out
    }
}

impl Motion for Rig {
    fn at(&self, t: f64) -> Vec<f64> {
        let reach = true;
        self.numbers(
            t,
            How {
                reach,
                ..Default::default()
            },
        )
    }

    /// As it is posed, reaching for nothing.
    fn rest(&self, t: f64) -> Vec<f64> {
        self.numbers(t, How::default())
    }

    fn rig(&self) -> Option<&Rig> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A person 100 px of leg tall: hips at 100 above the ground.
    fn person(params: &str) -> Node {
        serde_json::from_str(&format!(
            r#"{{"op":"rig","params":{{{params}}},"items":[
            {{"id":"hips","pivot":[0,-100],"source":"a"}},
            {{"id":"torso","parent":"hips","pivot":[0,-100],"source":"a"}},
            {{"id":"head","parent":"torso","pivot":[0,-160],"source":"a"}},
            {{"id":"arm","parent":"torso","pivot":[0,-150],"source":"a","swing":20}},
            {{"id":"fore","parent":"arm","pivot":[0,-120],"tip":[0,-90],"source":"a"}},
            {{"id":"thigh_n","parent":"hips","pivot":[0,-100],"leg":"near","source":"a"}},
            {{"id":"shin_n","parent":"thigh_n","pivot":[0,-50],"source":"a"}},
            {{"id":"foot_n","parent":"shin_n","pivot":[0,0],"source":"a"}},
            {{"id":"thigh_f","parent":"hips","pivot":[0,-100],"leg":"far","source":"a"}},
            {{"id":"shin_f","parent":"thigh_f","pivot":[0,-50],"tip":[0,0],"source":"a"}},
            {{"id":"tail","parent":"hips","pivot":[-5,-100],"lag":0.2,"source":"a"}},
            {{"pose":"strike","torso":10,"arm":-90}},
            {{"pose":"sit","thigh_n":-90,"shin_n":90,"shift":[0,50]}}]}}"#
        ))
        .unwrap()
    }

    fn rig(params: &str) -> Rig {
        let (rig, bad) = Rig::of(&person(params));
        assert!(bad.is_empty(), "{bad:?}");
        rig.unwrap()
    }

    /// Where a point drawn on bone `id` is in the scene.
    fn spot(r: &Rig, id: &str, p: P, t: f64) -> P {
        let all = r.at(t);
        let k = r.bones().position(|b| b.0 == id).unwrap();
        let b = &all[ROOT + PER_BONE * k..][..PER_BONE];
        let pivot = r.bones[k].pivot;
        let d = sub(p, pivot);
        let d = turned([d[0] * b[3], d[1] * b[4]], b[2].to_radians());
        [all[0] + all[2] * (b[0] + d[0]), all[1] + all[3] * (b[1] + d[1])]
    }

    fn close(a: P, b: P, by: f64) {
        assert!(length(sub(a, b)) < by, "{a:?} is not {b:?}");
    }

    #[test]
    fn at_rest_everything_is_as_drawn() {
        let r = rig(r#""position":[500,800],"scale":2"#);
        assert!(!r.moves());
        close(spot(&r, "head", [3.0, -170.0], 0.0), [506.0, 460.0], 1e-9);
        close(spot(&r, "shin_f", [0.0, 0.0], 0.0), [500.0, 800.0], 1e-9);
        let left = rig(r#""position":[500,800],"flip":true"#);
        close(spot(&left, "head", [3.0, -170.0], 0.0), [497.0, 630.0], 1e-9);
    }

    #[test]
    fn poses_mix_and_parents_carry() {
        let r = rig(r#""pose_strike":{"keys":[[0,0],[2,1]]},"turn_fore":-90"#);
        // Half a strike: the arm is turned half way, and the torso's lean on
        // top.
        let all = r.at(1.0);
        let arm = r.bones().position(|b| b.0 == "arm").unwrap();
        assert!((all[ROOT + PER_BONE * arm + 2] - (5.0 - 45.0)).abs() < 1e-9);
        // Struck: the upper arm points ahead and the forearm up.
        close(
            spot(&r, "fore", [0.0, -120.0], 2.0),
            add(
                spot(&r, "arm", [0.0, -150.0], 2.0),
                turned([30.0, 0.0], 10f64.to_radians()),
            ),
            1e-9,
        );
        let sits = rig(r#""pose_sit":1"#);
        close(spot(&sits, "head", [0.0, -160.0], 0.0), [0.0, -110.0], 1e-9);
        close(spot(&sits, "shin_n", [0.0, 0.0], 0.0), [50.0, 0.0], 1e-9);
    }

    #[test]
    fn a_hand_reaches_a_point() {
        let r = rig(r#""position":[100,500],"reach_arm":[130,360]"#);
        close(spot(&r, "fore", [0.0, -90.0], 0.0), [130.0, 360.0], 0.1);
        // Facing the other way too.
        let r = rig(r#""position":[100,500],"flip":true,"scale":2,"reach_arm":[60,250]"#);
        close(spot(&r, "fore", [0.0, -90.0], 0.0), [60.0, 250.0], 0.1);
        // Too far, it points there.
        let r = rig(r#""reach_arm":[1000,-150]"#);
        close(spot(&r, "fore", [0.0, -90.0], 0.0), [60.0, -150.0], 0.1);
        let half = rig(r#""reach_arm":[1000,-150],"reach_mix_arm":0"#);
        close(spot(&half, "fore", [0.0, -90.0], 0.0), [0.0, -90.0], 1e-6);
    }

    /// Where a point drawn on bone `id` is, by that bone alone.
    fn alone(r: &Rig, id: &str, p: P, t: f64) -> P {
        let m = r.bone_at(r.bone(id).unwrap(), t);
        [m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]]
    }

    #[test]
    fn one_bone_is_where_it_is_with_the_others() {
        let r = rig(
            r#""position":[500,800],"scale":1.5,"flip":true,"pose_strike":{"keys":[[0,0],[2,1]]},"turn_fore":-40,
            "gait":"walk","travel":{"keys":[[0,0],[4,400]]},"breathe":1,"reach_arm":{"keys":[[0,[430,600]],[4,[200,560]]]},
            "reach_mix_arm":{"keys":[[0,0],[1,1]]},"turn_hips":{"keys":[[0,0],[2,10]]}"#,
        );
        for id in [
            "hips", "torso", "head", "arm", "fore", "thigh_n", "shin_n", "foot_n", "shin_f", "tail",
        ] {
            for t in [0.0, 0.4, 1.3, 2.7] {
                for p in [[0.0, 0.0], [12.0, -140.0]] {
                    close(alone(&r, id, p, t), spot(&r, id, p, t), 1e-9);
                }
            }
        }
        let root = r.root_at(1.0);
        close([root[4], root[5]], [400.0, 800.0], 1e-9);
        assert_eq!((root[0], root[3]), (-1.5, 1.5));
    }

    #[test]
    fn one_bone_asks_for_nothing_another_reaches() {
        use crate::computed::{Computed, Shared};
        struct Asked;
        impl Motion for Asked {
            fn at(&self, _: f64) -> Vec<f64> {
                panic!("asked")
            }
        }
        let mut n = person("");
        let of = Shared::new(Asked);
        n.params
            .insert("reach_arm".into(), Param::Computed(Computed { of, from: 0, len: 2 }));
        let r = Rig::of(&n).0.unwrap();
        for id in ["torso", "head", "shin_n", "tail"] {
            alone(&r, id, [0.0, 0.0], 0.5);
        }
        // Worked out whole without reaching, it isn't asked either.
        assert_eq!(r.rest(0.0).len(), ROOT + PER_BONE * 11);
    }

    #[test]
    fn a_limb_is_found_by_its_end_and_brings_the_point_it_is_told() {
        let r = rig(r#""reach_arm":[30,-140],"reach_at_arm":[0,-100]"#);
        let of = |id: &str| r.bone(id).and_then(|b| r.limb(b)).map(|b| r.name(b));
        assert_eq!(of("fore"), Some("arm"));
        assert_eq!(of("shin_n"), Some("thigh_n"));
        assert_eq!(of("foot_n"), Some("thigh_n"));
        for id in ["hips", "torso", "head", "arm", "thigh_n", "tail"] {
            assert_eq!(of(id), None, "{id}");
        }
        // However many bones it has, its top is the same.
        let long: Node = serde_json::from_str(
            r#"{"op":"rig","items":[{"id":"torso","pivot":[0,-100]},{"id":"arm_near","parent":"torso","pivot":[0,-90]},
            {"id":"arm_near_fore","parent":"arm_near","pivot":[0,-60]},{"id":"hand","parent":"arm_near_fore","pivot":[0,-30],"tip":[0,-24]},
            {"id":"thumb","parent":"hand","pivot":[2,-28]},{"id":"upper","parent":"torso","pivot":[0,-90]},
            {"id":"lower","parent":"upper","pivot":[0,-60],"tip":[0,-30]}]}"#,
        )
        .unwrap();
        let l = Rig::of(&long).0.unwrap();
        let of = |id: &str| l.limb(l.bone(id).unwrap()).map(|b| l.name(b));
        for id in ["arm_near_fore", "hand", "thumb"] {
            assert_eq!(of(id), Some("arm_near"), "{id}");
        }
        assert_eq!((of("lower"), of("arm_near"), of("torso")), (Some("upper"), None, None));
        assert_eq!(r.end(r.bone("fore").unwrap()), [0.0, -90.0]);
        assert_eq!(r.end(r.bone("arm").unwrap()), [0.0, -120.0]);
        assert_eq!(r.end(r.bone("head").unwrap()), [0.0, -160.0]);
        // The middle of the forearm is brought there.
        close(alone(&r, "fore", [0.0, -100.0], 0.0), [30.0, -140.0], 0.1);
        // A point of the hand too, however the hand is turned.
        let mut n = person(r#""reach_arm":[25,-135],"reach_at_hand":[4,-78],"turn_hand":35"#);
        let hand = r#"{"id":"hand","parent":"fore","pivot":[0,-90],"source":"a"}"#;
        n.items.insert(5, serde_json::from_str(hand).unwrap());
        let (r, bad) = Rig::of(&n);
        assert!(bad.is_empty(), "{bad:?}");
        let r = r.unwrap();
        close(alone(&r, "hand", [4.0, -78.0], 0.0), [25.0, -135.0], 0.1);
        assert_eq!(r.bone("hand").and_then(|b| r.limb(b)).map(|b| r.name(b)), Some("arm"));
    }

    #[test]
    fn a_foot_goes_smoothly_from_its_step_to_what_it_reaches() {
        let r = rig(r#""gait":"idle","reach_thigh_n":[25,-40],"reach_mix_thigh_n":{"keys":[[0,0],[1,1]]}"#);
        let foot = |t: f64| alone(&r, "shin_n", [0.0, 0.0], t);
        close(foot(0.0), [0.0, 0.0], 0.1);
        close(foot(1.0), [25.0, -40.0], 0.1);
        let mut last = foot(0.0);
        for k in 1..=100 {
            let now = foot(k as f64 / 100.0);
            assert!(length(sub(now, last)) < 1.0, "at {k}: {last:?} to {now:?}");
            last = now;
        }
    }

    #[test]
    fn planted_feet_do_not_slide() {
        for (gait, scale) in [("walk", 1.0), ("walk", 0.6), ("run", 1.0)] {
            let r = rig(&format!(
                r#""gait":"{gait}","scale":{scale},"position":[0,0],"travel":{{"keys":[[0,0],[10,2000]]}}"#
            ));
            let mut held: Option<P> = None;
            let (mut down, mut most, mut highest) = (0, 0.0f64, 0.0f64);
            for i in 120..1080 {
                let t = i as f64 / 120.0;
                let (off, stands, _) = r.foot(Leg::Far, t);
                let p = spot(&r, "shin_f", [0.0, 0.0], t);
                highest = highest.min(off[1]);
                match (stands, held) {
                    (true, None) => held = Some(p),
                    (true, Some(h)) => {
                        down += 1;
                        most = most.max(length(sub(p, h)));
                    }
                    (false, _) => held = None,
                }
            }
            assert!(most < 1.0, "{gait}: slid {most}");
            assert!(down > 200, "{gait}: {down}");
            assert!(highest < -5.0, "{gait}");
        }
        // It leaves from where it stands and stops with its feet together.
        let r = rig(r#""gait":"walk","travel":{"keys":[[1,0],[3,300]]}"#);
        close(spot(&r, "shin_f", [0.0, 0.0], 0.5), [0.0, 0.0], 0.5);
        close(spot(&r, "shin_f", [0.0, 0.0], 4.0), [300.0, 0.0], 0.5);
    }

    #[test]
    fn knees_bend_forward_and_elbows_back() {
        let r = rig(r#""gait":"idle","pose_low":1"#.replace("\"pose_low\":1", "\"move_hips\":[0,20]").as_str());
        close(spot(&r, "shin_n", [0.0, 0.0], 0.0), [0.0, 0.0], 0.1);
        assert!(spot(&r, "shin_n", [0.0, -50.0], 0.0)[0] > 10.0);
        let r = rig(r#""reach_arm":[0,-110]"#);
        assert!(spot(&r, "fore", [0.0, -120.0], 0.0)[0] < -10.0);
    }

    #[test]
    fn the_body_sinks_into_a_long_stride_and_never_floats() {
        let r = rig(r#""gait":"walk","travel":{"keys":[[0,0],[10,1000]]}"#);
        let heights: Vec<f64> = (0..200)
            .map(|i| spot(&r, "hips", [0.0, -100.0], 3.0 + i as f64 * 0.02)[1])
            .collect();
        let (low, high) = (
            heights.iter().copied().fold(f64::MIN, f64::max),
            heights.iter().copied().fold(f64::MAX, f64::min),
        );
        assert!(high >= -100.5 && high < -97.0, "{high}");
        assert!(low < -85.0 && low - high > 2.0, "{low} {high}");
    }

    #[test]
    fn a_tail_follows_late_and_comes_to_rest() {
        let r = rig(r#""turn_hips":{"keys":[[1,0],[1.1,40]]}"#);
        let tail = r.bones().position(|b| b.0 == "tail").unwrap();
        let turn = |t: f64| r.at(t)[ROOT + PER_BONE * tail + 2];
        assert!((turn(0.5)).abs() < 1e-9);
        assert!(turn(1.12) < 25.0, "{}", turn(1.12));
        assert!((turn(2.0) - 40.0).abs() < 1e-6, "{}", turn(2.0));
    }

    #[test]
    fn it_breathes_blinks_talks_and_looks() {
        let mut n = person(r#""breathe":1,"blink":1,"talk":1,"look":[100,-160]"#);
        n.items[2].params.insert("blink".into(), Param::Bool(true));
        n.items[2].params.insert("mouth".into(), Param::Bool(true));
        let r = Rig::of(&n).0.unwrap();
        assert!(r.moves());
        let head = r.bones().position(|b| b.0 == "head").unwrap();
        let of = |t: f64, k: usize| r.at(t)[ROOT + PER_BONE * head + k];
        let ys: Vec<f64> = (0..1000).map(|i| of(i as f64 * 0.02, 4)).collect();
        assert!(ys.iter().any(|y| *y < 0.05) && ys.iter().any(|y| *y > 0.8));
        let rise: Vec<f64> = (0..200).map(|i| of(i as f64 * 0.02, 1)).collect();
        let span = rise.iter().copied().fold(f64::MIN, f64::max) - rise.iter().copied().fold(f64::MAX, f64::min);
        assert!((1.0..2.0).contains(&span), "{span}");
        // Looking up and down turns the head.
        let turn = |y: f64| {
            let r = rig(&format!(r#""look":[100,{y}]"#));
            r.at(0.0)[ROOT + PER_BONE * head + 2]
        };
        assert!(turn(-400.0) < -20.0 && turn(0.0) > 20.0 && turn(-160.0).abs() < 1e-6);
    }

    #[test]
    fn mistakes_are_said() {
        let of = |items: &str, params: &str| {
            let n: Node =
                serde_json::from_str(&format!(r#"{{"op":"rig","params":{{{params}}},"items":[{items}]}}"#)).unwrap();
            let (rig, bad) = Rig::of(&n);
            (
                rig.is_some(),
                bad.iter().map(|w| w.why.clone()).collect::<Vec<_>>().join("; "),
            )
        };
        let (made, why) = of(r#"{"id":"a","pivot":[0,0]},{"id":"b","parent":"aa","pivot":[0,0]}"#, "");
        assert!(!made && why.contains("no bone `aa` (did you mean `a`?)"), "{why}");
        let (made, why) = of(
            r#"{"id":"a","parent":"b","pivot":[0,0]},{"id":"b","parent":"a","pivot":[0,0]}"#,
            "",
        );
        assert!(!made && why.contains("hold one another"), "{why}");
        let (made, why) = of(
            r#"{"id":"a","pivot":[0,0]},{"pose":"x","nose":3}"#,
            r#""pose_y":1,"turn_c":2,"gait":"walk""#,
        );
        assert!(made, "{why}");
        for part in ["no bone `nose`", "no pose `y`", "no bone `c`", "nothing steps"] {
            assert!(why.contains(part), "{why}");
        }
        assert!(!of(r#"{"id":"a","pivot":[0,0],"leg":"left"}"#, "").0);
        assert!(!of("", "").0);
    }
}
