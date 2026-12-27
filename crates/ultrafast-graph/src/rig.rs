//! Rigs: where each bone of a figure is at a moment, from poses, joints that
//! turn, feet that stay where they land, and hands that reach.
//!
//! Everything is worked out in the figure's own space, as it was drawn at
//! rest: +x is the way it faces, y down, and (0, 0) is where it stands
//! unless it says otherwise. [`Rig::at`] gives each bone's place as a plain
//! transform, so nothing here knows how bones are drawn.

use crate::computed::{self, Ask, Further, Known, Motion, Once};
use crate::{Item, Node, Param, used};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

mod acts;
mod arms;
mod body;
mod gait;
mod kept;
mod low;
mod nears;
mod own;
mod posing;
mod things;
mod trip;
mod view;
mod wrists;

pub use things::{
    Bringing, GOES, HELD_BY, LEFT_BY, ON, THINGS, bringings, done_at, goes_by, handled, leave_out, with_holds,
};

use acts::{Act, Stand};
use body::{Bend, Body, End, Parts};
pub use posing::posing;
use view::View;

/// Numbers [`Rig::at`] gives the whole figure, then each bone: the figure's
/// position, scale and rotation (degrees); a bone's position (where its pivot
/// is), rotation and scale.
pub const ROOT: usize = 5;
pub const PER_BONE: usize = 5;
/// After all bones: how each that is cloth hangs over the legs (as
/// `ultrafast-geom`'s `drape` reads it).
pub const PER_DRAPE: usize = 16;
/// And after those, for each with other art while it holds something, the
/// scale of its own art and of that.
pub const PER_GRIP: usize = 4;
/// And after those, for each that shows only while an arm is up, its scale.
pub const PER_RAISED: usize = 2;
/// And after those, for each hand it says how loose that is, what that is told
/// of its arm: how its forearm goes on from it, and how far it is behind; and how
/// much it is before its figure's face.
pub const PER_HAND: usize = 5;

/// Begins a param the engine gives a figure while a thing is stuck to one of
/// its hands (`holds_arm_near`): 0..1, and that arm doesn't swing as it walks.
pub const HOLDS: &str = "holds_";
/// Begins a param the engine gives a figure whose hand keeps what it holds as
/// that is to be (`level_arm_near`): the hand's turn (degrees, however its arm
/// is turned), and how much it keeps to it, 0..1.
pub const LEVEL: &str = "level_";
/// Begins a param the engine gives a figure while something hangs from one of
/// its hands (`hangs_arm_near`): how far below that it ends, in the px the
/// figure is drawn in.
pub const HANGS: &str = "hangs_";
/// How far a wrist bends easily, and how much further at most (radians).
const WRIST: (f64, f64) = (1.05, 0.45);

/// How tall a figure is taken to be (metres) unless it says (`tall`): a
/// grown person, or an animal at the shoulder; and how much of that is leg
/// (as figures are drawn: their heads are big).
const TALL: (f64, f64) = (1.7, 1.2);
const LEGGY: (f64, f64) = (0.47, 0.62);
/// How far through its swing a foot begins to take the body down to where it
/// lands.
const LANDS: f64 = 0.5;
/// How much shorter than straight a leg is, its knee bent, as its foot lifts.
const KNEES: f64 = 0.05;
/// How much shorter one is that a runner lands on.
const SOFT: f64 = 0.012;
/// How far (radians) a foot comes up on its toes for that, and how much less
/// than its shin one in the air is turned.
const TOES: f64 = 1.15;
const ANKLE: f64 = 0.15;
/// How much higher than something thrown up goes a figure leaps as it runs.
const LOFT: f64 = 2.0;
/// How near its neck (of its leg's length) a point it looks at turns its head
/// less than its direction would; and how far short of where a neck stops
/// bending the head begins to ease into that (radians).
const NEAR: f64 = 0.75;
const STOPS: f64 = 0.15;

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

/// 0..1, how much an arm turned so (degrees: the arm, its forearm) is posed
/// to hold something or to point, its elbow bent or the arm raised: doing
/// that, it neither swings as it walks nor rests as it sits.
fn posed_arm(upper: f64, fore: f64) -> f64 {
    smooth((fore.abs() - 35.0) / 20.0).max(smooth((upper.abs() - 30.0) / 20.0))
}

/// How far a wrist bends to have a hand turned so far from its forearm: as
/// far, until that is more than it can. `seen`: how long that looks, of its
/// length. (Told to be the other way round, a hand lies in line with its
/// forearm: it doesn't go from one side to the other at once. And on one that
/// points toward us it may be turned any way as we see it: then it goes on past
/// that, if `off` does.)
fn wrist(off: f64, seen: f64) -> f64 {
    let is = if off.abs() > std::f64::consts::PI {
        toward(0.0, off)
    } else {
        off
    };
    let ((easy, more), far) = (WRIST, is.abs());
    if off.abs() <= easy {
        return off;
    }
    let most = far.min(easy) + more * ((far - easy).max(0.0) / more).tanh();
    let back = 0.7 * std::f64::consts::PI;
    let bends = is.signum() * most * (1.0 - smooth((far - back) / (std::f64::consts::PI - back)));
    bends + (off - bends) * (1.0 - smooth((seen - 0.35) / 0.5))
}

/// The turn from `a` to `b`, the short way.
fn toward(a: f64, b: f64) -> f64 {
    (b - a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}

fn mixed(a: f64, b: f64, u: f64) -> f64 {
    a + toward(a, b) * u
}

/// The turn from `a` to `b` that is nearest to `way`: as far round, and the same
/// way, as it was at another moment.
fn as_before(a: f64, b: f64, way: f64) -> f64 {
    let d = toward(a, b);
    d + std::f64::consts::TAU * ((way - d) / std::f64::consts::TAU).round()
}

/// When something comes to have a hand, or lets go of it: when nothing of it is
/// there, when it is there by half, and when as much as it gets.
#[derive(Debug, Clone, Copy, PartialEq)]
struct When {
    none: f64,
    half: f64,
    whole: f64,
}

impl When {
    /// Of what is there by `much` (0..1, by when) and partly at `t`: from every
    /// moment as it comes, or goes, the same.
    fn of(t: f64, much: impl Fn(f64) -> f64) -> Option<When> {
        const STEP: f64 = 0.04;
        if !(0.001..0.999).contains(&much(t)) {
            return None;
        }
        let comes = much(t + 0.01) >= much(t - 0.01);
        // Round once on the grid. Adding two times instead can sample a
        // different side of a hold boundary depending on the first frame.
        let tick = (t / STEP).round();
        let at = |k: i32| (tick + f64::from(if comes { k } else { -k })) * STEP;
        let none = (0..150).map(|k| -k).find(|k| much(at(*k)) <= 0.001)?;
        let whole = (none + 1..none + 300).find(|k| much(at(*k)) >= 0.999 || much(at(k + 1)) <= much(at(*k)))?;
        let half = (none..=whole).find(|k| much(at(*k)) >= 0.5 * much(at(whole)))?;
        Some(When {
            none: at(none),
            half: at(half),
            whole: at(whole),
        })
    }
}

/// All ways round: by the side of the hand, what turns it ([`Rounds::to`]) and
/// when that is halfway there.
type AllWays = HashMap<WayOf, Arc<Ways>>;

/// How far round something turns a hand, and which way, as it comes to have it or
/// lets go of it: at the half of it, and where that is needed from moment to
/// moment (only that, of what never has all of the hand).
#[derive(Debug, Default)]
struct Ways {
    half: Known<f64>,
    all: Known<Arc<Moments>>,
}

#[derive(Debug)]
struct Moments {
    from: f64,
    step: f64,
    ways: Vec<f64>,
}

impl Moments {
    /// By the way it goes at the half of it, and `at`: from what to what, by when.
    fn new(when: When, way: f64, mut at: impl FnMut(f64) -> Option<(f64, f64)>) -> Moments {
        let long = when.whole - when.none;
        let n = (long.abs() / 0.04).round().clamp(2.0, 24.0) as usize;
        let step = long / n as f64;
        let mid = (((when.half - when.none) / step).round() as usize).min(n);
        let mut ways = vec![way; n + 1];
        let mut next = |k: usize, was: f64| at(when.none + k as f64 * step).map_or(was, |(a, b)| as_before(a, b, was));
        ways[mid] = next(mid, way);
        for k in (0..mid).rev() {
            ways[k] = next(k, ways[k + 1]);
        }
        for k in mid + 1..=n {
            ways[k] = next(k, ways[k - 1]);
        }
        Moments {
            from: when.none,
            step,
            ways,
        }
    }

    fn at(&self, t: f64) -> f64 {
        let k = ((t - self.from) / self.step).round().max(0.0) as usize;
        self.ways[k.min(self.ways.len() - 1)]
    }
}

/// The way a figure faces by its `flip`: 1 as it is drawn, -1 the other.
fn flipped(flip: Option<&Param>, t: f64) -> f64 {
    let left = match flip {
        Some(Param::Bool(b)) => *b,
        Some(p) => p.eval(t).and_then(|v| v.first().map(|v| *v > 0.5)).unwrap_or(false),
        None => false,
    };
    if left { -1.0 } else { 1.0 }
}

/// An arm's turn as a shoulder goes: from `behind`, the turn that has it up
/// and back, all the way round to it again.
fn shoulder(a: f64, behind: f64) -> f64 {
    (a - behind).rem_euclid(std::f64::consts::TAU)
}

/// From an arm's turn as a shoulder goes (`was`) towards one that brings its
/// hand where it goes: `way` (a turn) to there, and `off`, how far its elbow
/// turns the arm from that. Never through `behind`; but an elbow folded far
/// takes the arm up and back past it as long as its hand is not behind it, so
/// that a shoulder that goes by its hand doesn't turn the arm round at once.
fn swung(was: f64, way: f64, off: f64, u: f64, behind: f64) -> f64 {
    let to = swing_to(way, off, behind);
    was + (to - was) * u
}

/// Where [`swung`] takes an arm, all the way.
fn swing_to(way: f64, off: f64, behind: f64) -> f64 {
    const FOLD: f64 = std::f64::consts::FRAC_PI_4;
    let some = off.clamp(-FOLD, FOLD);
    shoulder(way + some, behind) + off - some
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

    /// What it does, in a word.
    fn goes(self) -> &'static str {
        match self {
            Gait::Run => "runs",
            Gait::Trot => "trots",
            Gait::Gallop => "gallops",
            _ => "walks",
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

/// What is said of a `do` that is neither something a figure can do nor one of
/// its `poses`.
fn unknown<'a>(does: &str, poses: impl Iterator<Item = &'a &'a str>) -> String {
    let all: Vec<&str> = acts().collect();
    let poses: Vec<&str> = poses.copied().filter(|p| !p.starts_with('_')).collect();
    let poses = match poses.is_empty() {
        true => String::new(),
        false => format!("; its poses: {}", poses.join(" | ")),
    };
    format!("unknown `do` `{does}` ({}{poses})", all.join(" | "))
}

fn named<T: Copy>(names: &[(&str, T)], what: &str, s: &str) -> Result<T, String> {
    names.iter().find(|(n, _)| *n == s).map(|(_, v)| *v).ok_or_else(|| {
        let all: Vec<&str> = names.iter().map(|(n, _)| *n).collect();
        format!("unknown {what} `{s}` ({})", all.join(" | "))
    })
}

/// While what a bone of an arm shows.
#[derive(Clone, Copy, PartialEq)]
enum Shows {
    /// Seen from behind: that arm has its hand before its body.
    Ahead,
    /// It hasn't.
    Aside,
    /// The bone looks less than half as long as it is: it points to us.
    Short,
    /// It doesn't.
    Long,
}

#[derive(Clone)]
struct Bone {
    id: String,
    /// The node it shows, and the one it shows while it holds something.
    source: Option<String>,
    with: Option<String>,
    /// No bone but a place among them: what is on these points (or bones) of
    /// the figure is drawn there. It turns nothing and nothing turns it.
    slot: Option<Vec<String>>,
    /// How much it holds something, when that is told.
    grip: Option<Param>,
    parent: Option<usize>,
    pivot: P,
    /// Where it ends, for the bones of an arm or leg.
    tip: Option<P>,
    /// The way what is on its end faces, degrees at rest (a hand: where its
    /// thumb points along what it holds).
    faces: Option<f64>,
    /// Its middle joint bends forward (+1) or back (-1).
    bend: Option<f64>,
    leg: Option<Leg>,
    /// The top of an arm: whether it is the far one.
    arm: Option<bool>,
    /// A foot: how far ahead of where it turns its sole goes.
    toe: Option<f64>,
    /// Cloth: how much it goes with the legs, 0..1.
    drape: f64,
    /// How much it hangs straight down, however what holds it is turned.
    hang: f64,
    /// Cloth open in front of the legs, as drawn (see `open_in_front`).
    open: bool,
    swing: f64,
    lag: f64,
    looks: Looks,
    blinks: bool,
    mouth: bool,
    breath: f64,
    /// The upper bone of an arm: this shows only while that is up.
    raised: Option<usize>,
    /// The upper bone of an arm that this cloth lies over: this shows only
    /// while its elbow is under it.
    covers: Option<usize>,
    /// This shows only at times.
    shows: Option<Shows>,
    /// It lies on a bone of an arm, at the joint of that, or is that drawn
    /// again elsewhere: it is as long as that looks.
    again: bool,
    /// A stick, its tip its foot: that goes in no ground, and stands on it
    /// when it ends near it.
    stands: bool,
    /// What a hand has on it is seen the other way round.
    mirrored: bool,
    turn: Option<Param>,
    long: Option<Param>,
    shift: Option<Param>,
    reach: Option<(Param, Option<Param>)>,
    /// The point of it that its limb brings to what it reaches (rest px),
    /// when that is not where the limb ends.
    reach_at: Option<Param>,
}

impl Bone {
    /// A place among the bones, at rest where the figure is.
    fn slot(id: &str, item: &Item) -> Bone {
        Bone {
            id: id.to_string(),
            source: item.source.clone(),
            with: None,
            slot: Some(slot_names(item).map(String::from).collect()),
            grip: None,
            parent: None,
            pivot: [0.0; 2],
            tip: None,
            faces: None,
            bend: None,
            leg: None,
            arm: None,
            toe: None,
            drape: 0.0,
            hang: 0.0,
            open: false,
            swing: 0.0,
            lag: 0.0,
            looks: Looks::No,
            blinks: false,
            mouth: false,
            breath: 0.0,
            raised: None,
            covers: None,
            shows: None,
            again: false,
            stands: false,
            mirrored: false,
            turn: None,
            long: None,
            shift: None,
            reach: None,
            reach_at: None,
        }
    }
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
    /// An arm keeps it as far as no other pose has that arm.
    yields: bool,
    /// How it is while nothing poses it: others don't yield to it.
    rest: bool,
    angles: Vec<(usize, Param)>,
    /// How long bones look in it.
    long: Vec<(usize, Param)>,
    shift: Option<Param>,
    /// Degrees it leans forward from its hips, its head and arms giving way.
    leans: Option<Param>,
    /// The bone its near and its far hand are at, and go along with ([`own`]).
    hands_on: [Option<usize>; 2],
}

/// How much poses have a figure at a moment: which of them do, in their order.
type Weights = Arc<[(usize, f64)]>;

/// Where those are kept, for the last moments asked for. None: something else
/// that moves has a say in them, and that may wait for the figure.
fn weights_kept(poses: &[Pose]) -> Option<Arc<computed::Moments<Weights>>> {
    let mut asks = false;
    for w in poses.iter().flat_map(|p| &p.weight) {
        w.each(&mut |p| asks |= matches!(p, Param::Computed(_)));
    }
    (!asks).then(|| Arc::new(computed::Moments::new()))
}

/// What is worked out when bones are placed.
#[derive(Clone, Copy, Default)]
struct How<'a> {
    /// Arms and legs go where they stand, step, and by what it does.
    ends: bool,
    /// And where they are told to reach.
    reach: bool,
    /// Only these bones (with a bone, all that hold it).
    only: Option<&'a [bool]>,
    /// Of what turns a hand, one after another ([`Rounds::to`]), so many go the
    /// way round they do all the while ([`Rig::way`]).
    round: usize,
    /// Loose hands don't come after their arms.
    stiff: bool,
    /// How its near and its far arm are after all (see [`kept`]).
    calm: [Option<kept::Calm>; 2],
}

/// How the hand of an arm is turned.
#[derive(Debug, Clone, Copy, Default)]
struct Rounds {
    /// What it goes on from: how its forearm is turned, as far as that shows.
    base: f64,
    /// How it is turned so, before it is kept turned ([`LAST`]).
    own: f64,
    /// What turns it, each of what brings the hand and last how it is kept: from
    /// what, to what, and how much.
    to: [Option<[f64; 3]>; LAST + 1],
    /// How it is told to be kept, whether its wrist lets it or not.
    told: f64,
}

/// Where [`Rounds::to`] has how a hand is kept turned.
const LAST: usize = 3;

/// A figure: its bones, poses and how it moves.
#[derive(Clone)]
pub struct Rig {
    bones: Vec<Bone>,
    /// Bones, each after its parent.
    order: Vec<usize>,
    /// The first bone under each.
    child: Vec<Option<usize>>,
    /// Which bones are its arms, legs and spine.
    parts: Parts,
    poses: Vec<Pose>,
    /// Whether a pose has its near and its far hand at a part of itself.
    on_itself: [bool; 2],
    /// See [`Rig::weights`].
    weights: Option<Arc<computed::Moments<Weights>>>,
    /// What it does, by when.
    acts: Vec<Act>,
    params: BTreeMap<String, Param>,
    gait: Gait,
    legs: usize,
    /// What of it is drawn: 0 all, 1 all but its near arm, 2 that alone.
    layer: u8,
    seed: f64,
    /// For each arm (near, far), how much something stuck to its hand keeps
    /// it from swinging.
    held: [Option<Param>; 2],
    /// And how that hand is kept turned ([`LEVEL`]).
    level: [Option<Param>; 2],
    /// How far below it that ends ([`HANGS`]); of a stick, also how long it is
    /// from there to its foot, and how far it goes on above the hand.
    hangs: [Option<Param>; 2],
    /// How its arms give, and its wrists.
    supple: arms::Supple,
    loose: wrists::Loose,
    /// Every step it takes as it travels, once it is asked.
    steps: Arc<Further<Arc<gait::Plan>>>,
    /// Which way round what turns a hand does that, once that is asked: which
    /// arm, by what, and when it is there by half.
    rounds: Arc<RwLock<AllWays>>,
    /// How its arms are, step by step, where they may leap.
    kept: Option<Arc<kept::Kept>>,
    /// Where it goes by itself, and which way it faces for that: worked out by
    /// itself, what that said last, and that once all is known.
    ways: Option<Arc<crate::computed::Shared>>,
    guess: Arc<RwLock<Option<Arc<trip::Trip>>>>,
    trip: Known<Arc<trip::Trip>>,
    /// How much lower in the picture what is ahead of it is, of how far ahead:
    /// 0 seen from the side; over 0 it faces us, under 0 it has its back to us.
    slope: f64,
    /// Seen so, the same figure from the side, which does what it does (see
    /// `view`); none on that one.
    deep: Option<Arc<view::Deep>>,
    /// The node it is, when an instance gave that what changes with time and
    /// copies may read it ahead ([`crate::outside`]).
    given: Option<Arc<Node>>,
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
    "parent", "pivot", "tip", "angle", "bend", "leg", "arm", "toe", "drape", "hang", "swing", "lag", "looks", "blink",
    "mouth", "breath", "raised", "covers", "shows", "stands", "mirrored",
];
/// The key of an item that is a place for what the figure has: the points (or
/// bones) that things are on, in words.
pub const SLOT: &str = "slot";
const POSE_KEYS: &[&str] = &["pose", "shift", "yields", "rest", "idle", "leans", "near_on", "far_on"];
/// Params that name a bone (`turn_head`), and those that name a pose.
const OF_BONES: &[&str] = &[
    "reach_mix_",
    "reach_at_",
    "reach_",
    "turn_",
    "move_",
    "grip_",
    LONG,
    LEVEL,
];
/// Before a bone's name, among the params or in a pose: how long it looks, of
/// its length (one that points toward us, or away, is shorter to us).
const LONG: &str = "long_";
const OF_POSES: &str = "pose_";

fn is_pose(i: &Item) -> bool {
    i.params.contains_key("pose")
}

/// Whether an item is something it does.
fn is_act(i: &Item) -> bool {
    i.params.contains_key("do")
}

/// What is said of a `do` among a node's params.
pub const NOT_A_PARAM: &str = "what a figure does goes in the node's `items`, beside its `params`: \"items\": [{\"do\": \"sit\", \"to\": \"chair\"}]";

/// All that a figure can do (`do`), by name.
pub fn acts() -> impl Iterator<Item = &'static str> {
    acts::Does::NAMES.iter().map(|n| n.0)
}

/// Whether a node is a figure that goes somewhere by itself.
pub fn goes(n: &Node) -> bool {
    let does = |i: &Item| text(&i.params, "do").and_then(acts::Does::named);
    n.items.iter().any(|i| matches!(does(i), Some(acts::Does::Go(_))))
}

/// Whether any of what a figure does takes a hand somewhere.
pub fn brings(items: &[Item]) -> bool {
    let does = |i: &Item| text(&i.params, "do").and_then(acts::Does::named);
    items.iter().any(|i| does(i) == Some(acts::Does::Bring))
}

/// Params of what a figure does that may name a thing.
const NAMES_THINGS: &[&str] = &["what", "to"];

/// The things that what figures do names, as they are written.
pub fn things_named(items: &[Item]) -> impl Iterator<Item = &str> {
    fn named(p: Option<&Param>) -> Option<&str> {
        match p {
            Some(Param::Text(s)) if !s.is_empty() && !s.starts_with('$') => Some(s),
            _ => None,
        }
    }
    let acts = items.iter().filter(|i| is_act(i));
    acts.flat_map(|i| NAMES_THINGS.iter().filter_map(move |k| named(i.params.get(*k))))
}

/// Whether what figures do names a thing.
pub fn names_things(items: &[Item]) -> bool {
    things_named(items).next().is_some()
}

/// Marks the things that what a figure does names with the graph they were
/// written in, whose prefix this is.
pub fn mark_things(items: &mut [Item], prefix: &str) {
    for i in items.iter_mut().filter(|i| is_act(i)) {
        for k in NAMES_THINGS {
            if let Some(Param::Text(s)) = i.params.get_mut(*k)
                && !s.is_empty()
                && !s.starts_with('$')
                && crate::snap::unscoped(s).is_none()
            {
                *s = crate::snap::scoped(prefix, s);
            }
        }
    }
}

/// Whether an item is a place for what the figure has.
pub fn is_slot(i: &Item) -> bool {
    i.params.contains_key(SLOT)
}

fn is_bone(i: &Item) -> bool {
    !is_pose(i) && !is_act(i) && !is_slot(i)
}

/// The points (or bones) whose things an item of a rig is the place of.
pub fn slot_names(i: &Item) -> impl Iterator<Item = &str> {
    text(&i.params, SLOT).into_iter().flat_map(str::split_whitespace)
}

impl Rig {
    /// The rig a node says, and what is wrong with it. None when that stops
    /// it.
    pub fn of(n: &Node) -> (Option<Rig>, Vec<Wrong>) {
        Rig::made(n, 0.0)
    }

    /// The same. `slope`: of one from the side that another is seen by from the
    /// front, or from behind (see `view`), how it is; else 0.
    fn made(n: &Node, slope: f64) -> (Option<Rig>, Vec<Wrong>) {
        let poses = || n.items.iter().filter_map(|i| text(&i.params, "pose"));
        if let Some((params, items)) = posing(|name| poses().any(|p| p == name), &n.params, &n.items) {
            let n = Node {
                params,
                items,
                ..n.clone()
            };
            return Rig::made(&n, slope);
        }
        // What stops it; and what is wrong with what a film gives it, which it
        // does without.
        let mut bad: Vec<Wrong> = Vec::new();
        let mut said: Vec<Wrong> = Vec::new();
        // (Slots are drawn among the bones, and are none.)
        let drawn = |i: &Item| is_bone(i) || is_slot(i);
        let bones: Vec<(usize, &Item)> = n.items.iter().enumerate().filter(|(_, i)| drawn(i)).collect();
        let ids: Vec<String> = bones.iter().map(|(k, i)| i.name(*k)).collect();
        let mut place: HashMap<&str, usize> = HashMap::new();
        for (b, id) in ids.iter().enumerate().filter(|(b, _)| is_bone(bones[*b].1)) {
            place.entry(id).or_insert(b);
        }
        if place.is_empty() {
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
            if is_slot(item) {
                if slot_names(item).next().is_none() {
                    let why = "`slot`: the points whose things are drawn here, as text (`grip_near`)";
                    bad.push(wrong(id, why, true));
                }
                out.push(Bone::slot(id, item));
                continue;
            }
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
            let arm = match text(p, "arm") {
                None => None,
                Some("near") => Some(false),
                Some("far") => Some(true),
                Some(s) => {
                    bad.push(wrong(id, format!("unknown arm `{s}` (near | far)"), true));
                    None
                }
            };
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
            let [raised, covers] = ["raised", "covers"].map(|k| {
                let name = text(p, k)?;
                if !place.contains_key(name) {
                    let why = format!("`{k}`: there is no bone `{name}`{}", near(name));
                    bad.push(wrong(id, why, true));
                }
                place.get(name).copied()
            });
            let shows = text(p, "shows").and_then(|s| match s {
                "ahead" => Some(Shows::Ahead),
                "aside" => Some(Shows::Aside),
                "short" => Some(Shows::Short),
                "long" => Some(Shows::Long),
                _ => {
                    let known = "ahead | aside | short | long";
                    bad.push(wrong(id, format!("unknown `shows` `{s}` ({known})"), true));
                    None
                }
            });
            let bend = text(p, "bend").map(|b| if b == "back" { -1.0 } else { 1.0 });
            let pivot = pair(p, "pivot").unwrap_or([0.0; 2]);
            if !p.contains_key("pivot") && parent.is_some() {
                bad.push(wrong(id, "no `pivot`: it turns about (0, 0)", false));
            }
            let of = |k: &str| n.params.get(&format!("{k}{id}")).cloned();
            out.push(Bone {
                id: id.clone(),
                source: item.source.clone(),
                with: item.with.clone(),
                slot: None,
                grip: of("grip_"),
                parent,
                pivot,
                tip: pair(p, "tip"),
                faces: number(p, "angle"),
                bend,
                leg,
                arm,
                toe: number(p, "toe"),
                drape: number(p, "drape")
                    .unwrap_or(on(p, "drape").unwrap_or(false) as u8 as f64)
                    .clamp(0.0, 1.0),
                hang: number(p, "hang")
                    .unwrap_or(on(p, "hang").unwrap_or(false) as u8 as f64)
                    .clamp(0.0, 1.0),
                open: false,
                swing: number(p, "swing").unwrap_or(0.0),
                lag: number(p, "lag").unwrap_or(0.0).clamp(0.0, 4.0),
                looks,
                blinks: on(p, "blink").unwrap_or(false),
                mouth: on(p, "mouth").unwrap_or(false),
                breath,
                raised,
                covers,
                shows,
                again: false,
                stands: on(p, "stands").unwrap_or(false),
                mirrored: on(p, "mirrored").unwrap_or(false),
                turn: of("turn_"),
                long: of(LONG),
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
        // (An arm drawn again while it is up isn't the next bone of it, nor is
        // the shawl that hangs from it, or what is drawn where it turns itself.)
        let mut child = vec![None; out.len()];
        for (hangs, there) in [(false, false), (false, true), (true, false), (true, true)] {
            for &b in &order {
                if let Some(p) = out[b].parent
                    && child[p].is_none()
                    && out[b].raised.is_none()
                    && out[b].covers.is_none()
                    && (out[b].hang > 0.0) == hangs
                    && (out[b].pivot == out[p].pivot) == there
                {
                    child[p] = Some(b);
                }
            }
        }
        let mut poses = Vec::new();
        let mut names: Vec<&str> = Vec::new();
        let steps = text(&n.params, "gait").is_some_and(|g| g != "none" && !g.starts_with('$'));
        let busy = steps || n.items.iter().any(is_act);
        for item in n.items.iter().filter(|i| is_pose(i)) {
            let Some(name) = text(&item.params, "pose") else {
                bad.push(wrong("", "`pose`: a name, as text", true));
                continue;
            };
            names.push(name);
            let (mut angles, mut long) = (Vec::new(), Vec::new());
            for (k, v) in &item.params {
                let looks = k.strip_prefix(LONG).and_then(|b| place.get(b));
                match (place.get(k.as_str()), looks) {
                    (Some(b), _) => angles.push((*b, v.clone())),
                    (None, Some(b)) => long.push((*b, v.clone())),
                    _ if POSE_KEYS.contains(&k.as_str()) => {}
                    _ => {
                        let bone = k.strip_prefix(LONG).unwrap_or(k);
                        bad.push(wrong(name, format!("there is no bone `{bone}`{}", near(bone)), false));
                    }
                }
            }
            // (One of a figure that does nothing goes as soon as it does.)
            let idle = on(&item.params, "idle").unwrap_or(false);
            let weight = n.params.get(&format!("{OF_POSES}{name}"));
            poses.push(Pose {
                weight: weight.filter(|_| !idle || !busy).cloned(),
                yields: matches!(item.params.get("yields"), Some(Param::Bool(true))),
                rest: matches!(item.params.get("rest"), Some(Param::Bool(true))),
                angles,
                long,
                shift: item.params.get("shift").cloned(),
                leans: item.params.get("leans").cloned(),
                hands_on: own::HANDS_ON.map(|k| {
                    let on = text(&item.params, k)?;
                    if !place.contains_key(on) {
                        let why = format!("`{k}`: there is no bone `{on}`{}", near(on));
                        bad.push(wrong(name, why, false));
                    }
                    place.get(on).copied()
                }),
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
            // (In a component: what an instance gives it isn't known here.)
            None => Gait::None,
            Some(s) if s.starts_with('$') => Gait::None,
            Some(s) => named(Gait::NAMES, "gait", s).unwrap_or_else(|why| {
                said.push(wrong("", why, true));
                Gait::None
            }),
        };
        let layer = match n.params.get("layer") {
            // (In a component: what an instance gives it isn't known here.)
            None | Some(Param::Text(_)) => 0.0,
            Some(p) if p.is_animated() => {
                said.push(wrong(
                    "",
                    "`layer` says what of it is drawn at all: it can't change",
                    true,
                ));
                0.0
            }
            Some(p) => p.eval(0.0).and_then(|v| v.first().copied()).unwrap_or(0.0),
        };
        let view = match text(&n.params, "view") {
            Some(s) if !s.starts_with('$') => named(View::NAMES, "view", s).unwrap_or_else(|why| {
                said.push(wrong("", why, true));
                View::Side
            }),
            _ => View::Side,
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
        let mut acts = Vec::new();
        // The items it can't do, by their names.
        let mut cannot: Vec<String> = Vec::new();
        for (place, item) in n.items.iter().enumerate().filter(|(_, i)| is_act(i)) {
            let name = item.name(place);
            match Act::of(&name, &item.params, &n.params) {
                Ok(a) => acts.push(a),
                Err(why) => {
                    let why = match text(&item.params, "do").filter(|d| acts::Does::named(d).is_none()) {
                        None => why,
                        Some(d) if names.contains(&d) => format!(
                            "`{OF_POSES}{d}` has keys, and they say when it is in that pose: leave them out, or this"
                        ),
                        Some(d) => unknown(d, names.iter()),
                    };
                    said.push(wrong(&name, why, true));
                    cannot.push(name);
                }
            }
        }
        acts::in_order(&mut acts);
        acts.sort_by(|a, b| a.at.total_cmp(&b.at));
        acts::by_who_has(&mut acts);
        acts::in_turn(&mut acts);
        if bad.iter().any(|w| w.error) {
            bad.extend(said);
            return (None, bad);
        }
        let mut rig = Rig {
            bones: out,
            order,
            child,
            parts: Parts::default(),
            weights: weights_kept(&poses),
            poses,
            on_itself: [false; 2],
            acts,
            params: n.params.clone(),
            gait,
            legs,
            layer: layer.round() as u8,
            seed: number(&n.params, "seed").unwrap_or(1.0),
            held: [None, None],
            level: [None, None],
            hangs: [None, None],
            supple: arms::Supple::of(&n.params),
            loose: Default::default(),
            steps: Default::default(),
            rounds: Default::default(),
            kept: None,
            ways: None,
            guess: Default::default(),
            trip: Default::default(),
            slope: if view == View::Side { slope } else { view.slope() },
            deep: None,
            given: crate::outside::any(n).then(|| Arc::new(n.clone())),
        };
        rig.parts = Parts::of(&rig.bones, &rig.child, |b| rig.lower(b));
        for b in rig.order.clone() {
            rig.bones[b].again = rig.again(b);
        }
        bad.extend(rig.puts_arms_last(&names));
        for side in 0..2 {
            let arm = rig.parts.arms[side].map(|b| rig.bones[b].id.clone());
            let told = |k: &str| n.params.get(&format!("{k}{}", arm.as_ref()?)).cloned();
            (rig.held[side], rig.level[side]) = (told(HOLDS), told(LEVEL));
            rig.hangs[side] = told(HANGS);
        }
        for a in &rig.acts {
            if let Some(why) = rig.lacks(a) {
                said.push(wrong(&a.name, why, true));
                cannot.push(a.name.clone());
            }
            if a.going.scale.is_some() && rig.slope == 0.0 {
                let why = "`scale`: how big it is where it goes to is said of one seen from the front, or from behind (`view`)";
                bad.push(wrong(&a.name, why, false));
            }
        }
        if rig.goes() {
            // (Two things can't both say where it is.)
            let mut both = Vec::new();
            if rig.params.get("travel").is_some_and(Param::is_animated) {
                both.push("it moves by its `travel` and walks to a place by what it does: leave one of them out");
            }
            if on(&rig.params, "in_place").unwrap_or(false) {
                both.push(
                    "`in_place` keeps it where it is, and it walks to a place by what it does: leave one of them out",
                );
            }
            if !both.is_empty() {
                said.extend(both.into_iter().map(|why| wrong("", why, true)));
                let goes = (rig.acts.iter()).filter(|a| matches!(a.does, acts::Does::Go(_)));
                cannot.extend(goes.map(|a| a.name.clone()));
            }
        }
        // It stands there without what it can't do.
        if !cannot.is_empty() {
            let mut n = n.clone();
            leave_out(&mut n, |name| cannot.iter().any(|c| c == name));
            let (rig, more) = Rig::made(&n, slope);
            said.extend(more);
            return (rig, said);
        }
        bad.extend(said);
        if view != View::Side {
            // (Where it goes is in its place and its size.)
            let near = rig.goes().then(|| nears::told(&rig, n));
            if let Some((near, ways)) = &near {
                rig.params = near.params.clone();
                let gait = text(&near.params, "gait").and_then(|s| named(Gait::NAMES, "gait", s).ok());
                rig.gait = gait.unwrap_or(rig.gait);
                rig.ways = Some(ways.clone());
            }
            match view::Deep::of(&rig, near.as_ref().map_or(n, |near| &near.0)) {
                Ok(deep) => rig.deep = Some(Arc::new(deep)),
                Err(more) => {
                    bad.extend(more);
                    return (None, bad);
                }
            }
        } else if slope == 0.0 {
            rig.ways = trip::Ways::of(&rig);
        }
        rig.loose = wrists::Loose::of(&rig);
        rig.kept = kept::Kept::of(&rig);
        (Some(rig), bad)
    }

    /// Whether an item of a rig may say `k`: a bone's keys, or in a pose the
    /// name of a bone.
    pub fn takes(n: &Node, item: &Item, k: &str) -> bool {
        if is_act(item) {
            return acts::KEYS.contains(&k);
        }
        if is_slot(item) {
            return k == SLOT;
        }
        let of = |k: &str| (n.items.iter().enumerate()).any(|(i, b)| is_bone(b) && b.name(i) == k);
        match is_pose(item) {
            true => POSE_KEYS.contains(&k) || of(k) || k.strip_prefix(LONG).is_some_and(of),
            false => BONE_KEYS.contains(&k),
        }
    }

    /// Whether `k` in an item of a rig is a bone of a pose, and so the degrees
    /// it turns, whatever else has that name.
    pub fn is_angle(n: &Node, item: &Item, k: &str) -> bool {
        let names = |(i, b): (usize, &Item)| is_bone(b) && b.name(i) == k;
        is_pose(item) && !POSE_KEYS.contains(&k) && n.items.iter().enumerate().any(names)
    }

    /// Each bone's name, the node it shows, and its pivot; in the order they
    /// are drawn.
    pub fn bones(&self) -> impl Iterator<Item = (&str, Option<&String>, P)> {
        self.bones.iter().map(|b| (b.id.as_str(), b.source.as_ref(), b.pivot))
    }

    /// The bone named `id`.
    pub fn bone(&self, id: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.id == id && b.slot.is_none())
    }

    /// Whether what is in its place in the order they are drawn is no bone but
    /// a place for what the figure has.
    pub fn is_slot(&self, b: usize) -> bool {
        self.bones[b].slot.is_some()
    }

    /// Where a bone ends, at rest: its `tip`, else where the next bone turns,
    /// else where it turns itself.
    pub fn end(&self, b: usize) -> P {
        let next = || self.child[b].map(|c| self.bones[c].pivot);
        self.bones[b].tip.or_else(next).unwrap_or(self.bones[b].pivot)
    }

    /// The way what is on a bone's end faces, degrees at rest, when it says so.
    pub fn faces(&self, b: usize) -> Option<f64> {
        self.bones[b].faces
    }

    /// The way a bone goes, degrees at rest (none, when it is a point).
    pub fn goes_by(&self, b: usize) -> Option<f64> {
        let (from, end) = (self.bones[b].pivot, self.end(b));
        let long = length(sub(end, from)) > 1e-9;
        long.then(|| (end[1] - from[1]).atan2(end[0] - from[0]).to_degrees())
    }

    /// Where a bone turns, at rest.
    pub fn pivot(&self, b: usize) -> P {
        self.bones[b].pivot
    }

    /// The name of a bone.
    pub fn name(&self, b: usize) -> &str {
        &self.bones[b].id
    }

    /// Whether what is in place `b` of the order bones are drawn in is drawn:
    /// a figure may be all but its near arm with what that has, or that alone
    /// (its `layer`), to be drawn with something between the two.
    pub fn shows(&self, b: usize) -> bool {
        let Some(arm) = self.parts.arms[0].filter(|_| self.layer > 0) else {
            return true;
        };
        let near = match &self.bones[b].slot {
            None => b == arm || self.limb(b) == Some(arm),
            // (Named by what is there: bones, or points of the arm.)
            Some(words) => words.iter().any(|w| match self.bone(w) {
                Some(b) => self.limb(b) == Some(arm),
                None => match crate::used::sided(w) {
                    (at, Some("near")) => ["hand", "finger", "grip", "wrist", "elbow", "pen", "shield"].contains(&at),
                    _ => false,
                },
            }),
        };
        near == (self.layer > 1)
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

    /// Whether bone `b` is on an arm or leg drawn behind the body it hangs
    /// from (a far arm, drawn before the torso): where they overlap, the
    /// body hides it.
    pub fn behind_body(&self, b: usize) -> bool {
        let Some(top) = self.limb(b) else {
            return false;
        };
        // (The first bone up from it that has art of its own.)
        let mut body = self.bones[top].parent;
        while let Some(k) = body.filter(|k| self.bones[*k].source.is_none()) {
            body = self.bones[k].parent;
        }
        // (Bones are drawn in their order.)
        body.is_some_and(|k| b < k)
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

    /// A bone and all that hold it.
    fn with_what_holds(&self, b: usize) -> Vec<bool> {
        let mut only = vec![false; self.bones.len()];
        let mut on = Some(b);
        while let Some(k) = on {
            only[k] = true;
            on = self.bones[k].parent;
        }
        only
    }

    fn one(&self, b: usize, t: f64, reach: bool) -> [f64; 6] {
        let mut only = self.with_what_holds(b);
        self.with_what_its_hands_are_on(&mut only, t);
        let how = How {
            reach,
            only: Some(&only),
            ..Default::default()
        };
        let p = self.solve(t, true, how, &mut Default::default())[b];
        let pivot = self.bones[b].pivot;
        let m = self.root_at(t);
        let x = turned([p.scale[0], 0.0], p.turn);
        let y = turned([0.0, p.scale[1]], p.turn);
        let o = sub(
            p.at,
            [x[0] * pivot[0] + y[0] * pivot[1], x[1] * pivot[0] + y[1] * pivot[1]],
        );
        let way = |v: P| [m[0] * v[0] + m[2] * v[1], m[1] * v[0] + m[3] * v[1]];
        let (x, y, o) = (way(x), way(y), way(o));
        [x[0], x[1], y[0], y[1], m[4] + o[0], m[5] + o[1]]
    }

    /// Where the figure itself (rest px, no bone's turn) is at `t`, as
    /// [`Rig::bone_at`] says it.
    pub fn root_at(&self, t: f64) -> [f64; 6] {
        let (at, s, turn) = self.stood(t);
        let (x, y) = match turn {
            0.0 => ([s[0], 0.0], [0.0, s[1]]),
            turn => (turned([s[0], 0.0], turn), turned([0.0, s[1]], turn)),
        };
        [x[0], x[1], y[0], y[1], at[0] + self.aside(t), at[1]]
    }

    /// How far all of it is turned about where it stands, radians.
    fn leant(&self, t: f64) -> f64 {
        self.num("rotation", t, 0.0).to_radians()
    }

    /// Where its own (0, 0) is, its scale and its turn (radians), with how it
    /// lies: that turns all of it about its hips.
    fn stood(&self, t: f64) -> (P, P, f64) {
        let ((at, s), leant) = (self.root(t), self.leant(t));
        let Some((turn, [x, y])) = self.lying(t) else {
            return (at, s, leant);
        };
        let all = leant + if s[0] < 0.0 { -turn } else { turn };
        let hips = [x * s[0], y * s[1]];
        (add(at, sub(turned(hips, leant), turned(hips, all))), s, all)
    }

    /// A point of the figure in what that stands in.
    fn outward(&self, p: P, t: f64) -> P {
        let m = self.root_at(t);
        [m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]]
    }

    /// The arms and legs that reach for something at `t`.
    pub fn reaching(&self, t: f64) -> Vec<Reaching> {
        let how = How {
            reach: true,
            ..Default::default()
        };
        let mut placed = None;
        let mut out = Vec::new();
        for (b, bone) in self.bones.iter().enumerate() {
            let Some((to, mix)) = &bone.reach else { continue };
            let much = mix.as_ref().and_then(|m| m.eval(t)).map_or(1.0, |v| v[0]);
            let to = to.eval(t);
            let (Some([x, y, ..]), true) = (to.as_deref(), much > 0.0) else {
                continue;
            };
            // (Where that is drawn: a hand turns on its wrist, and an arm that
            // comes toward us looks shorter.)
            let Some((on, end)) = self.brought_on(b, t, false) else {
                continue;
            };
            let p = placed.get_or_insert_with(|| self.solve(t, true, how, &mut Default::default()))[on];
            let [x_on, y_on] = sub(end, self.bones[on].pivot);
            let end = add(p.at, turned([x_on * p.scale[0], y_on * p.scale[1]], p.turn));
            out.push(Reaching {
                limb: b,
                is: self.outward(end, t),
                to: [*x, *y],
                much: much.min(1.0),
            });
        }
        out
    }

    /// Whether anything about it changes with time.
    pub fn moves(&self) -> bool {
        let animated = |p: &Option<Param>| p.as_ref().is_some_and(Param::is_animated);
        !self.acts.is_empty()
            || self.params.values().any(Param::is_animated)
            || self
                .poses
                .iter()
                .any(|p| animated(&p.weight) || animated(&p.shift) || p.angles.iter().any(|(_, a)| a.is_animated()))
            || ["breathe", "blink", "talk", "dangle"]
                .iter()
                .any(|k| self.num(k, 0.0, 0.0) != 0.0)
            || self.deep.as_ref().is_some_and(|d| d.rig.moves())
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

    /// Where the figure stands and its scale, x turned when it faces left.
    fn root(&self, t: f64) -> (P, P) {
        let s = self.num("scale", t, 1.0);
        let trip = self.trip();
        // (What it does turns it: it faces the way it goes.)
        let told = || flipped(self.params.get("flip"), t);
        let side = trip.as_ref().and_then(|w| w.side(t)).unwrap_or_else(told);
        let went = trip.and_then(|w| w.at(t).or_else(|| self.starts(&w, t)));
        let went = went.or_else(|| self.before_its_seat(t));
        let at = went.unwrap_or_else(|| {
            let mut at = self.two("position", t).unwrap_or([0.0; 2]);
            if !on(&self.params, "in_place").unwrap_or(false) {
                let far = self.num("travel", t, 0.0);
                match self.slope {
                    0.0 => at[0] += told() * far,
                    // (It comes nearer, or goes away.)
                    slope => at[1] += slope * far,
                }
            }
            at
        });
        (at, [s * side, s])
    }

    /// A point of the scene in the figure's own space.
    fn inward(&self, p: P, t: f64) -> P {
        let p = self.upright(p, t);
        if self.is_deep() {
            return self.ahead_of_it(p);
        }
        match self.lying(t) {
            Some((turn, hips)) => add(hips, turned(sub(p, hips), -turn)),
            None => p,
        }
    }

    /// The same as that is while it doesn't lie.
    fn upright(&self, p: P, t: f64) -> P {
        let (at, s) = self.root(t);
        let d = match self.leant(t) {
            0.0 => sub(p, at),
            turn => turned(sub(p, at), -turn),
        };
        [
            d[0] / if s[0] == 0.0 { 1.0 } else { s[0] },
            d[1] / if s[1] == 0.0 { 1.0 } else { s[1] },
        ]
    }

    /// The bone at the end of its near (0) or far arm.
    pub fn hand(&self, side: usize) -> Option<&str> {
        let arm = *self.parts.arms.get(side)?;
        Some(self.name(self.last(arm?)?))
    }

    /// The bone a thing is stuck to that it has in its near (0) or far hand,
    /// held as that says: the arm's own for such things (`pen_near`), else the
    /// hand.
    pub fn has_at(&self, side: usize, held: Option<&str>) -> Option<&str> {
        let arm = (*self.parts.arms.get(side)?)?;
        let on = |own: String| self.bone(&own).filter(|b| self.limb(*b) == Some(arm));
        match held.and_then(|held| used::places(held, ["near", "far"][side]).find_map(on)) {
            Some(b) => Some(self.name(b)),
            None => self.hand(side),
        }
    }

    /// What an arm whose top is `arm` takes and leaves things with at `t`: a
    /// point (at rest) of the bone that comes first. That is its palm, unless it
    /// is told what it reaches with (where it has a pen, once it is to have one).
    pub fn takes_by(&self, arm: usize, t: f64) -> Option<(usize, P)> {
        self.brought_on(arm, t, true)
    }

    /// Where on a line (a table's top, a bench) it does by itself what `act` is
    /// called, in what it stands in: where its hands get to most easily, before
    /// it, or right behind it to sit down there. None: in the middle.
    pub fn handy(&self, act: &str, t: f64) -> Option<P> {
        let act = self.acts.iter().find(|a| a.name == act);
        if let Some((a, way)) = act.and_then(|a| Some((a, a.way?))) {
            // (Where it stands may follow from where that is.)
            let known = a.at.is_finite() || self.params.contains_key(things::POSITION);
            let hip = self.parts.hip;
            // (Seen from the front it is right behind it.)
            let back = if self.deep.is_some() { 0.0 } else { 0.9 * self.thigh() };
            let at = [hip[0] - back, hip[1]];
            return (known && !way.lies()).then(|| self.outward(at, t));
        }
        let long = self.parts.arm;
        let top = self.parts.arms.iter().flatten().next();
        let top = top.map_or([0.0, -1.5 * long], |a| self.bones[*a].pivot);
        let at = match self.deep.is_some() {
            true => [self.parts.hip[0], top[1] + 0.5 * long],
            false => add(top, [0.6 * long, 0.5 * long]),
        };
        Some(self.outward(at, t))
    }

    /// Where the shoulder of an arm is as it is posed, how long the arm is and
    /// gets, and how far down along its trunk each px across and down is, in
    /// what the figure stands in.
    pub fn shoulder(&self, arm: usize, t: f64) -> (P, [f64; 2], P) {
        let p = self.bones[arm].pivot;
        let body = self.trunk(t, false, false).0;
        let at = self.joint(arm, &body, 0.0, [0.0; 2]).0;
        let down = add(at, turned([0.0, 1.0], self.holder(arm, &body).1));
        // (To the palm.)
        let long = self.lower(arm).map_or(0.0, |(low, end)| {
            let elbow = self.bones[low].pivot;
            let palm = self.child[low].and_then(|h| self.bones[h].tip);
            length(sub(elbow, p)) + length(sub(end, elbow)) + palm.map_or(0.0, |p| length(sub(p, end)))
        });
        let long = long * self.root(t).1[1].abs();
        let (at, down) = (self.outward(at, t), self.outward(down, t));
        let down = sub(down, at);
        let one = length(down).max(1e-9);
        (
            at,
            [long, long * (1.0 + self.supple.longer)],
            [down[0] / one, down[1] / one],
        )
    }

    /// How far down the trunk an arm is on goes at `t`, of its length: 1 as it
    /// stands straight, 0 as it is level.
    pub fn trunk_down(&self, arm: usize, t: f64) -> f64 {
        let on = self.bones[arm].parent.map(|b| self.bone_at(b, t));
        on.map_or(1.0, |m| m[3] / m[2].hypot(m[3]).max(1e-9))
    }

    /// Whether bone `b` lies on one of an arm, at its joint.
    fn again(&self, b: usize) -> bool {
        let Some(p) = self.bones[b].parent else { return false };
        let of = |a: &usize| {
            let low = self.child[*a];
            p == *a || Some(p) == low || low.is_some_and(|low| self.child[low] == Some(p))
        };
        let on = self.bones[p].again || self.parts.arms.iter().flatten().any(of);
        let same = length(sub(self.bones[b].pivot, self.bones[p].pivot)) < 1e-6;
        on && same && self.bones[b].tip.is_none() && self.child[p] != Some(b)
    }

    /// Whether it faces us, or has its back to us; none when it is seen from
    /// the side.
    pub fn faces_us(&self) -> Option<bool> {
        self.deep.as_ref().map(|_| self.slope > 0.0)
    }

    /// The side of the picture its near arm (0) or its far one is on, seen from
    /// the front or from behind: 1 right, -1 left.
    pub fn arm_out(&self, side: usize) -> Option<f64> {
        self.deep.as_ref().and(self.parts.arms[side]).map(|arm| self.out(arm))
    }

    /// Whether what a hand has on bone `b` is seen the other way round: a jug's
    /// handle is to the other hand of somebody who faces us, too.
    pub fn mirrors(&self, b: usize) -> bool {
        self.bones[b].mirrored
    }

    /// Whether `b` is the top of its far arm.
    pub fn is_far(&self, b: usize) -> bool {
        self.parts.arms[1] == Some(b)
    }

    /// The end of bone `b` as drawn: the middle of a hand.
    pub fn tip(&self, b: usize) -> Option<P> {
        self.bones[b].tip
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

    /// What the limb whose top is `b` brings to what it is told to reach: its
    /// lower bone and the point, as the lower bone carries it at rest. That is
    /// where the limb ends, unless it is told otherwise.
    fn brings(&self, b: usize, turn: &[f64], t: f64) -> Option<(usize, P)> {
        self.brought(b, turn, t, false)
    }

    /// What it brings to what it takes or leaves: a hand its palm.
    fn grasps(&self, b: usize, turn: &[f64], t: f64) -> Option<(usize, P)> {
        self.brought(b, turn, t, true)
    }

    fn brought(&self, b: usize, turn: &[f64], t: f64, palm: bool) -> Option<(usize, P)> {
        let (low, _) = self.lower(b)?;
        let (mut on, mut at) = self.brought_on(b, t, palm)?;
        // (A hand turns on the wrist, whatever the arm does.)
        while on != low {
            let pivot = self.bones[on].pivot;
            at = add(pivot, turned(sub(at, pivot), turn[on]));
            on = self.bones[on].parent?;
        }
        Some((low, at))
    }

    /// The same as a point of the bone that has it, at rest.
    fn brought_on(&self, b: usize, t: f64, palm: bool) -> Option<(usize, P)> {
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
        // (A hand that says where its palm is brings that.)
        let palm = || {
            let hand = self.child[low].filter(|_| palm && self.bones[b].leg.is_none())?;
            Some((hand, self.bones[hand].tip?))
        };
        told.or_else(palm).or(Some((low, end)))
    }

    /// How the hand of an arm whose top is `arm` is kept turned at `t`: the
    /// hand, its turn (as drawn, however the arm is) and how much.
    fn level(&self, arm: usize, t: f64) -> Option<(usize, f64, f64)> {
        let side = self.parts.arms.iter().position(|a| *a == Some(arm))?;
        let v = self.level[side].as_ref()?.eval(t)?;
        let hand = self.child[self.child[arm]?]?;
        let own = self.bones[hand].turn.as_ref().and_then(|p| p.eval(t));
        let own = own.and_then(|v| v.first().copied()).unwrap_or(0.0);
        let much = v.get(1)?.clamp(0.0, 1.0);
        (much > 0.0).then_some((hand, (v[0] + own).to_radians(), much))
    }

    /// Where the wrist of a hand kept turned to `turn` goes to have its point
    /// `q` (from the wrist, at rest) at `to`, and how much further than its
    /// forearm lets it ([`wrist`]) that hand is turned then. `fore`: for a wrist
    /// that is there, how its forearm is turned, and how long that looks.
    ///
    /// (A wrist bends only so far from its forearm, and how that goes depends on
    /// where the wrist is. A hand that can't be as it is told gives that up, not
    /// its place.)
    fn wrist_to(to: P, fore: impl Fn(P) -> (f64, f64), q: P, turn: f64) -> (f64, f64) {
        use std::f64::consts::{PI, TAU};
        // How far it is to how its forearm lets it, and how far from that it is told
        // to be: going on from as far as that was, past half round.
        let off = |is: f64, was: f64| {
            let (fore, seen) = fore(sub(to, turned(q, is)));
            let told = as_before(fore, turn, was);
            (toward(is, fore + wrist(told, seen)), told)
        };
        // (Each time some of the way to what its forearm lets it: so it goes on
        // smoothly where that would have it one way or another. On one that points
        // toward us that changes fast, and there may be more than one way: it goes to
        // the first it comes by, a little at a time. All round, and it can't be so
        // anywhere: then it is as it is told.)
        let find = |(mut left, mut told): (f64, f64)| {
            let mut is = turn;
            for _ in 0..8 {
                if left.abs() < 1e-3 {
                    break;
                }
                let (by, from, way) = (0.6 * left, is, left.signum());
                let n = (by.abs() / 0.3).ceil();
                for k in 1..=n as usize {
                    let next = from + by * (k as f64 / n);
                    if (next - turn).abs() > TAU {
                        return None;
                    }
                    let now = off(next, told);
                    let more = match (now.0 - left).abs() <= PI {
                        true => now.0,
                        false => left + toward(left, now.0),
                    };
                    if more * way >= 0.0 {
                        (is, left, told) = (next, more, now.1);
                        continue;
                    }
                    let (mut near, mut far) = (is, next);
                    for _ in 0..12 {
                        let mid = (near + far) / 2.0;
                        if off(mid, told).0 * way > 0.0 {
                            near = mid
                        } else {
                            far = mid
                        }
                    }
                    return Some(near);
                }
            }
            Some(is)
        };
        let first = off(turn, 0.0);
        let mut is = find(first);
        // (Told to be about the other way round, it is that one way as well as the
        // other: it goes where it is more as it is told.)
        if first.1.abs() > 2.0 {
            let far = |is: &f64| (is - turn).abs();
            let other = find(off(turn, first.1 - TAU * first.1.signum()));
            is = is.into_iter().chain(other).min_by(|a, b| far(a).total_cmp(&far(b)));
        }
        is.map_or((turn, -first.0), |is| (is, -off(is, 0.0).0))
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

    /// Every step it takes as it travels, known at least until `t`; none
    /// while it doesn't step.
    fn plan(&self, t: f64) -> Option<Arc<gait::Plan>> {
        if self.parts.legs.is_empty() || self.deep.is_some() {
            return None;
        }
        if self.goes() {
            let trip = self.trip()?;
            if let Some(plan) = trip.steps.get() {
                return Some(plan);
            }
            // (Worked out for nothing, it would be kept all the same.)
            if computed::is_void() {
                return None;
            }
            let gone = gait::Gone {
                at: &|t| trip.gone(t),
                span: Some(trip.span()?),
                by_travel: false,
            };
            let plan = gait::Plan::new(&self.stepped(trip.gaits(), gone), t);
            // (Not held while it is worked out: what that asks for may ask.)
            return Some(trip.steps.set(Arc::new(plan)));
        }
        if matches!(self.gait, Gait::None | Gait::Idle) {
            return None;
        }
        // (One that comes toward us may go as fast as its place in the picture
        // says: own px.)
        let comes = self.params.get(view::COMES);
        let travel = comes.or(self.params.get("travel")).filter(|p| p.is_animated())?;
        if let Some(p) = self.steps.with(|p| (t <= p.until).then(|| p.clone())) {
            return Some(p);
        }
        // (A `travel` that never ends is worked out further each time. Not held
        // while it is worked out: what that asks for may ask.)
        let was = self.steps.with(|p| Some(p.until));
        let until = was.map_or(t, |until| 2.0 * until.max(t));
        let scale = self.params.get("scale");
        let at = |t: f64| {
            let s = if comes.is_some() { None } else { scale };
            let s = gait::number(s, t, 1.0).abs().max(1e-6);
            gait::number(Some(travel), t, 0.0) / s
        };
        // Where it changes: its keys, and its scale's.
        let keys = match comes {
            Some(_) => self.params.get("position"),
            None => Some(travel),
        };
        let spans = [keys, scale].into_iter().flatten();
        let spans: Vec<Option<(f64, f64)>> = spans.filter(|p| p.is_animated()).map(gait::keyed).collect();
        let span = spans
            .iter()
            .try_fold(None, |all: Option<(f64, f64)>, s| {
                let s = (*s)?;
                Some(Some(all.map_or(s, |a| (a.0.min(s.0), a.1.max(s.1)))))
            })
            .flatten();
        let gone = gait::Gone {
            at: &at,
            span,
            by_travel: true,
        };
        let gaits = || self.nears_so().unwrap_or_else(|| vec![(f64::NEG_INFINITY, self.gait)]);
        let ((plan, round), known) =
            computed::settled(|| computed::probe(|| Arc::new(gait::Plan::new(&self.stepped(gaits(), gone), until))));
        if known && !round {
            self.steps.put(plan.clone(), |p| p.until);
        }
        Some(plan)
    }

    /// How tall it is taken to be, and how long its legs are then: metres.
    fn metres(&self) -> (f64, f64) {
        let (tall, leggy) = match self.legs <= 2 {
            true => (TALL.0, LEGGY.0),
            false => (TALL.1, LEGGY.1),
        };
        let tall = number(&self.params, "tall").unwrap_or(tall);
        (tall, tall.max(0.1) * leggy)
    }

    /// What its steps are worked out from, as it goes that far that way.
    fn stepped<'a>(&'a self, gaits: Vec<(f64, Gait)>, gone: gait::Gone<'a>) -> gait::Told<'a> {
        let two = self.legs <= 2;
        // (Two feet drawn apart step in one line, and their hips come
        // together: see `hips_in_line`. Four legs step each from its own
        // top, a pair alike, however far apart its feet are drawn.)
        let drawn: Vec<f64> = (self.parts.legs.iter())
            .map(|b| self.lower(*b).map_or(0.0, |(_, end)| end[0]))
            .collect();
        let middle = drawn.iter().sum::<f64>() / drawn.len().max(1) as f64;
        let fore = |b: usize| matches!(self.bones[b].leg, Some(Leg::NearFore | Leg::FarFore));
        let hind = |b: usize| matches!(self.bones[b].leg, Some(Leg::NearHind | Leg::FarHind));
        // (From where its tops are told to be, as it sets off: the plan is
        // the same whichever moment asks for it first.)
        let reach: Vec<f64> = (self.parts.legs.iter().zip(&drawn))
            .map(|(b, x)| x - self.moved(*b, 0.0)[0])
            .collect();
        let paired = |j: usize| {
            let b = self.parts.legs[j];
            let same = |k: &usize| fore(self.parts.legs[*k]) == fore(b) && hind(self.parts.legs[*k]) == hind(b);
            let pair: Vec<f64> = (0..reach.len()).filter(same).map(|k| reach[k]).collect();
            reach[j] - pair.iter().sum::<f64>() / pair.len().max(1) as f64
        };
        gait::Told {
            gaits,
            two,
            legs: self.parts.legs.iter().map(|b| self.bones[*b].leg).collect(),
            ahead: (drawn.iter().enumerate())
                .map(|(j, x)| if two { x - middle } else { paired(j) })
                .collect(),
            leg: self.tall(),
            metres: self.metres().1,
            gone,
            stride: self.params.get("stride"),
        }
    }

    /// What looks wrong with how it walks or runs, at moments it is seen
    /// (its own seconds, in order): a sentence each, saying what to do.
    pub fn walk_notes(&self, seen: &[f64]) -> Vec<String> {
        let mut out = Vec::new();
        let Some(&last) = seen.last() else {
            return out;
        };
        if self.goes() {
            return self.way_notes(seen);
        }
        if let Some(deep) = &self.deep {
            return self.comes_notes(deep, seen);
        }
        let Some(plan) = self.plan(last) else {
            return out;
        };
        let two = self.legs <= 2;
        let what = self.gait.goes();
        // (Where it clearly goes.)
        let going: Vec<f64> = seen.iter().copied().filter(|t| plan.froude(*t) > 0.012).collect();
        if going.len() >= 3 {
            let mut fast: Vec<f64> = going.iter().map(|t| plan.froude(*t)).collect();
            fast.sort_by(f64::total_cmp);
            let v = fast[fast.len() / 2];
            let at = going[going.len() / 2];
            let mps = v * (gait::G * plan.leg_metres()).sqrt();
            let tall = self.metres().0;
            // Px of `travel` a second at a speed (over √(g × leg)).
            let px = |v: f64| v / (plan.leg_metres() / gait::G).sqrt() * self.tall() * self.num("scale", at, 1.0).abs();
            let (least, most) = self.gait.range(two);
            let usual = self.gait.usual(two);
            if let Some(stride) = self.params.get("stride") {
                let rate = |t: f64| (plan.phase(t + 0.05) - plan.phase(t - 0.05)) / 0.1;
                let mut rates: Vec<f64> = going.iter().map(|t| rate(*t)).collect();
                rates.sort_by(f64::total_cmp);
                let made = rates[rates.len() / 2];
                let natural = self.gait.rate(two, v) * (gait::G / plan.leg_metres()).sqrt();
                let k = if two { 2.0 } else { 1.0 };
                let unit = if two { "steps" } else { "strides" };
                if made > 1.4 * natural || made < 0.7 * natural {
                    let s = stride.eval(at).and_then(|v| v.first().copied()).unwrap_or(0.0);
                    out.push(format!(
                        "`stride` {s:.0} has it take {:.1} {unit} a second at {mps:.2} m/s, where it would take about {:.1}: leave `stride` out and it steps as fast as it goes",
                        k * made,
                        k * natural
                    ));
                }
            }
            if v < least {
                out.push(format!(
                    "it {what} only {mps:.2} m/s (taken as {tall} m tall), too slowly to look like it: about {:.0} px of `travel` a second looks natural here. Give it more `travel`, or let it stand (`gait: idle`)",
                    px(usual)
                ));
            } else if v > most {
                let instead = match (self.gait, two) {
                    (Gait::Walk, true) => "make it run (`gait: run`)",
                    (Gait::Walk, false) => "make it trot (`gait: trot`)",
                    (Gait::Trot, _) => "make it gallop (`gait: gallop`)",
                    _ => "slow it down",
                };
                out.push(format!(
                    "it {what} {mps:.2} m/s (taken as {tall} m tall), faster than anything {what}: {instead}, or give it less `travel` (about {:.0} px a second looks natural)",
                    px(usual)
                ));
            }
        }
        // Backwards.
        let back: Vec<f64> = seen
            .iter()
            .copied()
            .filter(|t| plan.speed(*t) < 0.0 && plan.froude(*t) > 0.04)
            .collect();
        if back.len() >= 3 {
            out.push(format!(
                "it {what} backwards from {:.1} to {:.1} s: `travel` goes down there. `travel` is px the way it faces: let it grow, and `flip` the figure to go the other way",
                back[0],
                back[back.len() - 1]
            ));
        }
        // Moved by its position, its feet slide.
        if let Some(p) = self.params.get("position").filter(|p| p.is_animated()) {
            let xs: Vec<f64> = (going.iter())
                .filter_map(|t| p.eval(*t).and_then(|v| v.first().copied()))
                .collect();
            let (lo, hi) = xs.iter().fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
            if !xs.is_empty() && hi - lo > 0.05 * self.tall() * self.num("scale", last, 1.0).abs() {
                out.push(format!(
                    "its `position` moves while it {what}, so its feet slide: keep `position` still and move it with `travel`"
                ));
            }
        }
        // A start or a stop at full speed, from one frame to the next.
        let speed = |a: f64, b: f64| (self.went(b, &plan) - self.went(a, &plan)) / (b - a).max(1e-9);
        let most = seen.windows(2).map(|w| speed(w[0], w[1]).abs()).fold(0.0, f64::max);
        for w in seen.windows(3) {
            let (a, b) = (speed(w[0], w[1]).abs(), speed(w[1], w[2]).abs());
            let near = (w[2] - w[0]) < 0.1;
            if near && most > 0.0 && plan.froude(w[1]).max(plan.froude(w[2])) > 0.1 {
                if a < 0.05 * most && b > 0.5 * most {
                    out.push(format!(
                        "it sets off at full speed at {:.1} s, so its body jolts: ease `travel` in (\"in_out_sine\" on the key it sets off from)",
                        w[1]
                    ));
                    break;
                }
                if a > 0.5 * most && b < 0.05 * most {
                    out.push(format!(
                        "it stops dead at {:.1} s, so its body jolts: ease `travel` out (\"in_out_sine\" on the key before it stops)",
                        w[1]
                    ));
                    break;
                }
            }
        }
        out
    }

    /// How high its hips are as it stands, own px: its leg and its foot.
    fn tall(&self) -> f64 {
        match self.parts.leg > 0.0 {
            true => self.parts.leg + self.parts.ankle,
            false => self.leg_length(),
        }
    }

    /// Own px it has gone at `t` the way it faces, for its feet: what a
    /// `travel` that starts over jumped taken out.
    fn went(&self, t: f64, plan: &gait::Plan) -> f64 {
        if self.goes() {
            return self.trip().map_or(0.0, |trip| trip.gone(t));
        }
        if self.params.contains_key(view::COMES) {
            return self.num(view::COMES, t, 0.0) - plan.jumped(t);
        }
        let scale = self.num("scale", t, 1.0).abs().max(1e-6);
        self.num("travel", t, 0.0) / scale - plan.jumped(t)
    }

    /// How far ahead of and behind a leg's end its foot goes, for one whose
    /// foot turns.
    fn sole(&self, b: usize) -> Option<(f64, f64)> {
        let foot = self.child[self.lower(b)?.0]?;
        let (toe, heel) = match self.legs {
            0..=2 => (0.27, 0.07),
            _ => (0.06, 0.03),
        };
        let told = self.bones[foot].toe;
        Some((told.unwrap_or(toe * self.parts.leg), heel * self.parts.leg))
    }

    /// Where a leg's end goes when its foot turns by `a` (radians): on its
    /// toes, or (below 0) on its heel.
    fn rolled(&self, b: usize, a: f64) -> P {
        let Some((toe, heel)) = self.sole(b) else {
            return [0.0; 2];
        };
        let from = match a > 0.0 {
            true => [-toe, -self.parts.ankle],
            false => [heel, -self.parts.ankle],
        };
        sub(turned(from, a), from)
    }

    /// Has a foot that is further than `long` from its hip come up on its toes
    /// for that, as far as it can.
    fn on_toes(&self, b: usize, foot: &mut End, hip: P, long: f64) {
        let pitch = foot.pitch.unwrap_or(0.0).max(0.0);
        if self.sole(b).is_none() || length(sub(foot.to, hip)) <= long || pitch >= TOES {
            return;
        }
        let flat = sub(foot.to, self.rolled(b, foot.pitch.unwrap_or(0.0)));
        let at = |a: f64| add(flat, self.rolled(b, a));
        let near = |a: f64| length(sub(at(a), hip)) <= long;
        let (mut from, mut to) = (pitch, TOES);
        if near(to) {
            for _ in 0..20 {
                let a = 0.5 * (from + to);
                if near(a) { to = a } else { from = a }
            }
        }
        (foot.to, foot.pitch) = (at(to), Some(to));
    }

    /// Where a leg's foot is, from where it stands at rest (in its own
    /// space), whether it is on the ground, and the foot's pitch.
    #[cfg(test)]
    fn foot(&self, b: usize, t: f64) -> (P, bool, f64) {
        let s = self.stepping(b, t);
        (s.to, s.down, s.pitch)
    }

    /// The same as a [`Stand`], from where it stands at rest.
    fn stepping(&self, b: usize, t: f64) -> Stand {
        let still = Stand {
            to: [0.0; 2],
            pitch: 0.0,
            down: true,
            lifts: 0.0,
            holds: 1.0,
            gives: 0.0,
        };
        let (Some(_), Some(plan)) = (self.bones[b].leg, self.plan(t)) else {
            return still;
        };
        let Some(j) = self.parts.legs.iter().position(|l| *l == b) else {
            return still;
        };
        let f = plan.foot(j, t, self.went(t, &plan));
        // It comes down on its heel, rolls, and goes up on its toes: less so
        // as it goes slowly.
        let rolls = |gait: Gait| match (gait, self.legs) {
            (Gait::Walk, 0..=2) => (-0.26, 0.6),
            (Gait::Run, 0..=2) => (-0.1, 0.25),
            (Gait::Walk, _) => (-0.1, 0.4),
            _ => (-0.1, 0.5),
        };
        let (heel, toes) = (plan.by(t, |g| rolls(g).0), plan.by(t, |g| rolls(g).1));
        let much = 0.35 + 0.65 * plan.vigor(t).min(1.0);
        let pitch = (heel * f.heel + toes * f.toes) * much;
        let up = f.arc * self.num("lift", t, f.lift);
        // (A leg with a foot comes up on its toes, and has let go of the
        // ground once it lifts: one without lets go a little later.)
        let footed = self.sole(b).is_some();
        let lifts = if f.down && footed { f.toes } else { 0.0 };
        let holds = match (f.down, footed) {
            (true, _) => 1.0 - lifts,
            (false, true) => 0.0,
            (false, false) => 1.0 - smooth(f.swing / 0.3),
        };
        // (Where it goes by itself its feet stay where they come down in the
        // scene.)
        let trip = if self.goes() { self.trip() } else { None };
        let [x, y] = trip.map_or([f.x, 0.0], |trip| self.treads(&trip, &f, t));
        // (On a lower step than the rest of it a foot stands on its toes.)
        let toe = self.sole(b).map_or(0.0, |s| s.0);
        let pitch = if y > 0.0 && toe > 0.0 {
            pitch.max((y / toe).min(0.8).asin())
        } else {
            pitch
        };
        // (Its knee gives as its heel comes up, one that pushes off to run
        // hardly before it has, and is straight again as it comes down.)
        let pushes = plan.by(t, |g| if g == Gait::Walk { 1.0 } else { 0.2 });
        let gives = match (f.down, footed) {
            (true, _) => pushes * lifts,
            (false, true) => (pushes + (1.0 - pushes) * smooth(f.swing / 0.3)) * (1.0 - smooth((f.swing - 0.35) / 0.5)),
            (false, false) => 0.0,
        };
        Stand {
            to: add([x, y - up], self.rolled(b, pitch)),
            pitch,
            down: f.down,
            lifts,
            holds,
            gives,
        }
    }

    /// Of a leg whose foot is coming down: where it lands (as `stepping`
    /// says, at the moment it lands) and how much the body already goes down
    /// for it, 0..1.
    fn coming_down(&self, b: usize, t: f64) -> Option<(P, f64)> {
        let plan = self.plan(t)?;
        let j = self.parts.legs.iter().position(|l| *l == b)?;
        let f = plan.foot(j, t, self.went(t, &plan));
        if f.down || !f.lands.is_finite() {
            return None;
        }
        let much = smooth((f.swing - LANDS) / (1.0 - LANDS));
        (much > 0.0).then(|| (self.stepping(b, f.lands).to, much))
    }

    /// How far off the ground the whole figure is: only while no foot is on
    /// it.
    fn air(&self, t: f64) -> f64 {
        let Some(plan) = self.plan(t) else {
            return 0.0;
        };
        let Some((since, until)) = plan.flight(t) else {
            return 0.0;
        };
        let u = (t - since) / (until - since).max(1e-9);
        // (Up and down again like something thrown; four legs, which don't
        // bounce on the ground, ease into it.)
        let up = match self.legs {
            0..=2 => 4.0 * u * (1.0 - u),
            _ => (std::f64::consts::PI * u).sin().powi(2),
        };
        self.leaps(t, &plan, until - since) * up
    }

    /// How high (own px) it goes as it is off the ground for `long` seconds.
    fn leaps(&self, t: f64, plan: &gait::Plan, long: f64) -> f64 {
        let high = plan.by(t, |g| match g {
            Gait::Run => 0.09,
            Gait::Gallop => 0.12,
            Gait::Trot => 0.03,
            _ => 0.0,
        });
        // (No higher than something thrown up for that long goes, a little
        // more: a short time in the air is a small hop, not a jolt.)
        let thrown = gait::G * long.powi(2) / 8.0 * LOFT;
        let high = (high * plan.leg_metres()).min(thrown);
        high / plan.leg_metres() * self.leg_length() * plan.vigor(t).min(1.0)
    }

    /// How much each pose has it at `t`, of those that do: worked out once, for
    /// all that ask how it is posed.
    fn weights(&self, t: f64) -> Weights {
        let known = self.weights.as_ref().and_then(|w| w.get(t.to_bits()));
        known.unwrap_or_else(|| {
            let of = |p: &Pose| p.weight.as_ref()?.eval(t)?.first().copied();
            let all = self.poses.iter().map(|p| of(p).unwrap_or(0.0)).enumerate();
            let all: Weights = all.filter(|(_, w)| *w != 0.0).collect();
            if let Some(weights) = &self.weights {
                weights.put(t.to_bits(), all.clone());
            }
            all
        })
    }

    /// A body by its poses and its joints' own params, at `t`.
    fn posed(&self, t: f64) -> Body {
        self.posed_of(t, None)
    }

    /// The same of only these bones: an arm, and all that hold it.
    fn posed_of(&self, t: f64, only: Option<&[bool]>) -> Body {
        let asked = |b: usize| only.is_none_or(|o| o[b]);
        let mut body = Body::new(self.bones.len());
        let Body {
            turn,
            shift,
            whole,
            short,
            ..
        } = &mut body;
        let num = |p: &Param| p.eval(t).and_then(|v| v.first().copied()).unwrap_or(0.0);
        let two = |p: &Param| match p.eval(t).as_deref() {
            Some([a, b, ..]) => [*a, *b],
            _ => [0.0; 2],
        };
        // How much each arm is posed by those that don't yield: by where it is
        // then, and by the poses that turn anything of it far.
        let (mut taken, mut busy) = ([0.0; 2], [0.0; 2]);
        let mut leans = 0.0;
        let weights = self.weights_with(t, only);
        for (yields, rest) in [(false, false), (false, true), (true, false)] {
            if rest {
                let posed = |a: usize| posed_arm(turn[a], self.child[a].map_or(0.0, |l| turn[l]));
                busy = self.parts.arms.map(|a| a.map_or(0.0, posed));
                for (b, taken) in busy.iter_mut().zip(&taken) {
                    *b = b.max(f64::min(*taken, 1.0));
                }
            }
            let has = |(k, w): &(usize, f64)| (&self.poses[*k], *w);
            let now = |p: &Pose| p.yields == yields && (yields || p.rest == rest);
            for (p, w) in weights.iter().map(has).filter(|(p, _)| now(p)) {
                for (arm, taken) in taken.iter_mut().enumerate().filter(|_| !yields) {
                    let of = |b: usize| asked(b) && self.arm_with(b) == Some(arm);
                    let its = p.angles.iter().filter(|(b, _)| of(*b));
                    let far = its.map(|(_, a)| num(a).abs()).fold(0.0, f64::max);
                    *taken += w * smooth((far - 20.0) / 15.0);
                }
                for (b, a) in p.angles.iter().filter(|(b, _)| asked(*b)) {
                    let free = 1.0 - self.arm_with(*b).filter(|_| yields).map_or(0.0, |arm| busy[arm]);
                    turn[*b] += w * free * num(a);
                }
                for (b, l) in p.long.iter().filter(|(b, _)| asked(*b)) {
                    let free = 1.0 - self.arm_with(*b).filter(|_| yields).map_or(0.0, |arm| busy[arm]);
                    short[*b] += w * free * (num(l) - 1.0);
                }
                if let Some(s) = &p.shift {
                    let s = two(s);
                    *whole = add(*whole, [w * s[0], w * s[1]]);
                }
                leans += p.leans.as_ref().map_or(0.0, |l| w * num(l));
            }
        }
        for (b, bone) in self.bones.iter().enumerate().filter(|(b, _)| asked(*b)) {
            turn[b] += bone.turn.as_ref().map_or(0.0, num);
            short[b] = short[b].max(0.02) * bone.long.as_ref().map_or(1.0, num).max(0.02);
            if let Some(s) = &bone.shift {
                shift[b] = two(s);
            }
        }
        let plan = self.plan(t);
        if let Some(plan) = &plan {
            self.swing(t, plan, turn);
            for (j, &b) in self.parts.legs.iter().enumerate() {
                shift[b][0] += self.hips_in_line(j, t, plan);
            }
        }
        for a in turn.iter_mut() {
            *a = a.to_radians();
        }
        if let Some(plan) = &plan {
            let lean = self.leaning(t, plan);
            if lean != 0.0 {
                self.leans(&mut body, lean, 0.7, 0.8);
            }
        }
        // (Toward us, or away from us, it is the one from the side that does.)
        if leans != 0.0 && self.deep.is_none() {
            // (It looks where it did as it leans a little, down as it bows.)
            let head = 0.6 * (1.0 - smooth((leans.abs() - 14.0) / 22.0));
            self.leans(&mut body, leans, head, 0.75);
        }
        body
    }

    /// Which arm bone `b` is of (0 near, 1 far), if it is of one.
    fn arm_with(&self, b: usize) -> Option<usize> {
        let mut on = Some(b);
        while let Some(k) = on {
            if let Some(side) = self.parts.arms.iter().position(|a| *a == Some(k)) {
                return Some(side);
            }
            on = self.bones[k].parent;
        }
        None
    }

    /// How its bones swing as it goes (degrees): its arms against its legs,
    /// as much as it goes fast and they are free (not holding, reaching or
    /// posed to); anything else that swings with its strides.
    fn swing(&self, t: f64, plan: &gait::Plan, turn: &mut [f64]) {
        use std::f64::consts::TAU;
        let vigor = plan.vigor(t);
        let going = smooth(vigor / 0.3);
        let phase = plan.phase(t);
        let much = plan.by(t, |g| match g {
            Gait::Run => (1.25 * vigor.powf(0.8)).min(1.6),
            _ => (0.75 * vigor.powf(1.3)).min(1.0),
        });
        let bent = plan.by(t, |g| if g == Gait::Run { 75.0 } else { 6.0 }) * going;
        let apart = self.apart(t, plan);
        for (b, bone) in self.bones.iter().enumerate() {
            if bone.swing == 0.0 {
                continue;
            }
            let side = self.parts.arms.iter().position(|a| *a == Some(b));
            match (side, apart) {
                (Some(side), Some(apart)) => {
                    // (An arm posed to hold something or to point, its elbow
                    // bent or the arm raised, is doing that.)
                    let fore = self.child[b].map_or(0.0, |l| turn[l]);
                    let posed = posed_arm(turn[b], fore);
                    let free = (1.0 - self.arm_busy(side, b, t)) * (1.0 - posed);
                    // A free arm's pose to stand in gives way to the walk: it
                    // hangs, and swings from there.
                    let eases = 1.0 - going * free;
                    turn[b] *= eases;
                    if let Some(low) = self.child[b] {
                        turn[low] *= eases;
                    }
                    // Back as the leg on its side is forward, whichever way
                    // its `swing` is written.
                    let way = if side == 0 { 1.0 } else { -1.0 };
                    let a = bone.swing.abs() * much * apart * way * free;
                    turn[b] += a;
                    // Its elbow bends as it swings forward; running, always.
                    if let Some(low) = self.child[b] {
                        turn[low] -= (0.45 * (-a).max(0.0) + bent) * free;
                    }
                }
                _ => turn[b] += bone.swing * going * (phase * TAU).cos(),
            }
        }
        // A gallop rocks the body.
        let rocks = plan.by(t, |g| if g == Gait::Gallop { 4.0 } else { 0.0 });
        if rocks > 0.0 {
            for (b, bone) in self.bones.iter().enumerate() {
                if bone.parent.is_none() {
                    turn[b] += rocks * going * ((phase - 0.1) * TAU).sin();
                }
            }
        }
    }

    /// How far its near foot is ahead of its far one, over a step: -1..1, a
    /// little more as it slows down. None without a near and a far leg.
    fn apart(&self, t: f64, plan: &gait::Plan) -> Option<f64> {
        let leg = |which: Leg| (self.parts.legs.iter()).position(|b| self.bones[*b].leg == Some(which));
        let (near, far) = (leg(Leg::Near)?, leg(Leg::Far)?);
        let went = self.went(t, plan);
        let x = |j: usize| plan.foot(j, t, went).x;
        let step = (0.5 * plan.stride(t)).max(0.12 * self.tall());
        Some(((x(near) - x(far)) / step).clamp(-1.15, 1.15))
    }

    /// A bone's own turn at `t` (degrees), as its settings and poses have it.
    /// stands: with how it stands while nothing poses it.
    fn own_turn(&self, b: usize, t: f64, stands: bool) -> f64 {
        let num = |p: &Param| p.eval(t).and_then(|v| v.first().copied()).unwrap_or(0.0);
        let mut a = self.bones[b].turn.as_ref().map_or(0.0, num);
        for (k, w) in self.weights(t).iter() {
            let pose = Some(&self.poses[*k]).filter(|p| stands || !p.rest);
            let its = pose.iter().flat_map(|p| &p.angles).filter(|(k, _)| *k == b);
            a += its.map(|(_, v)| w * num(v)).sum::<f64>();
        }
        a
    }

    /// 0..1, how much an arm is posed by its own turns at `t` to do
    /// something. stands: how it stands counts too.
    fn arm_posed(&self, arm: usize, t: f64, stands: bool) -> f64 {
        let fore = self.child[arm].map_or(0.0, |l| self.own_turn(l, t, stands));
        posed_arm(self.own_turn(arm, t, stands), fore)
    }

    /// How much an arm is kept from swinging, 0..1: it holds something or is
    /// on its way to, or it reaches for something.
    fn arm_busy(&self, side: usize, arm: usize, t: f64) -> f64 {
        let of = |p: &Param| p.eval(t).and_then(|v| v.first().copied()).unwrap_or(0.0);
        let held = self.held[side].as_ref().map_or(0.0, of);
        // (A reach that a hold works out goes with its arm anyway.)
        let reach = match &self.bones[arm].reach {
            Some((p, mix)) if !matches!(p, Param::Computed(_)) => mix.as_ref().map_or(1.0, of),
            _ => 0.0,
        };
        self.busy(side, t).max(held).max(reach).clamp(0.0, 1.0)
    }

    /// Degrees it leans forward as it walks or runs: more as it goes faster,
    /// and as it speeds up (back as it slows down).
    fn leaning(&self, t: f64, plan: &gait::Plan) -> f64 {
        let vigor = plan.vigor(t);
        // (On four legs it doesn't.)
        if self.legs > 2 {
            return 0.0;
        }
        let much = plan.by(t, |g| match g {
            Gait::Run => 5.0 + 3.0 * vigor.min(2.0),
            _ => 2.5 * vigor.min(1.6),
        });
        let leans = plan.by(t, |g| if matches!(g, Gait::Walk | Gait::Run) { 1.0 } else { 0.0 });
        let way = plan.speed(t).signum();
        let speeding = (1.2 * plan.metres(plan.speeding(t)) * way).clamp(-3.0, 3.5);
        (much + speeding) * way * smooth(vigor / 0.3) * leans
    }

    /// How low its body goes as it steps (own px): as a foot comes down, as
    /// low as its legs need it, and as high as soft knees let it between; as
    /// much as it goes fast. A run comes down onto a leg that bends under it,
    /// and pushes off from there: as fast as it came down and goes up.
    fn bob(&self, t: f64, plan: &gait::Plan) -> f64 {
        use std::f64::consts::TAU;
        if self.legs > 2 {
            return 0.0;
        }
        let (tall, vigor) = (self.tall(), plan.vigor(t));
        let (before, up, after) = plan.landings(t);
        if !(before.is_finite() && after.is_finite()) || after - before > 1.5 {
            return 0.0;
        }
        let u = ((t - before) / (after - before)).clamp(0.0, 1.0);
        plan.by(t, |g| match g {
            Gait::Walk => {
                let much = 0.035 * tall * vigor.clamp(0.0, 1.15).powf(1.5);
                // (Its knees give a little; its legs do the rest as a foot
                // comes down.)
                let soft = |at: f64| (self.needs(at) - much).clamp(0.0, 0.025 * tall);
                let knees = soft(before) + (soft(after) - soft(before)) * u;
                knees + much * (0.5 + 0.5 * (TAU * u).cos())
            }
            Gait::Run => {
                let much = 0.025 * tall * smooth(vigor / 0.3);
                let up = up.min(after);
                let (stood, flies) = ((up - before).max(1e-9), (after - up).max(1e-3));
                let fast = 4.0 * self.leaps(t, plan, flies) / flies;
                let sharp = (0.5 * fast * stood / much.max(1e-9)).clamp(2.0, 4.0);
                let s = ((t - before) / stood).clamp(0.0, 1.0);
                let lands = self.needs(before) + (self.needs(after) - self.needs(before)) * u;
                lands + much * (1.0 - (1.0 - 2.0 * s).abs().powf(sharp))
            }
            _ => 0.0,
        })
    }

    /// Own px the top of leg `j` goes along as it steps: two legs drawn apart
    /// step in one line, and their hips come together to the middle as they
    /// do, so that each foot lands as far from its own hip as the other.
    /// (From where they are told to be: hips moved together already stay.)
    fn hips_in_line(&self, j: usize, t: f64, plan: &gait::Plan) -> f64 {
        if self.legs != 2 {
            return 0.0;
        }
        let x = |b: &usize| self.moved(*b, t)[0];
        let middle = self.parts.legs.iter().map(x).sum::<f64>() / 2.0;
        let lined = plan.foot(j, t, self.went(t, plan)).lined;
        (middle - x(&self.parts.legs[j])) * lined
    }

    /// Where bone `b` turns at `t`: where it is drawn, moved as it is told.
    fn moved(&self, b: usize, t: f64) -> P {
        let at = self.bones[b].pivot;
        match self.bones[b].shift.as_ref().and_then(|p| p.eval(t)) {
            Some(v) => add(
                at,
                [v.first().copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(0.0)],
            ),
            None => at,
        }
    }

    /// Where the top of leg `j` (bone `b`) is at `t`, before the body sinks
    /// or leans: where it is drawn, moved as it is told and as it steps.
    fn hip(&self, j: usize, b: usize, t: f64, plan: Option<&gait::Plan>) -> P {
        let mut at = self.moved(b, t);
        if let Some(plan) = plan {
            at[0] += self.hips_in_line(j, t, plan);
        }
        at
    }

    /// How long a leg it stands on is, of its bones' lengths: as good as
    /// straight; a runner lands on one that gives a little.
    fn straight(&self, t: f64) -> f64 {
        let runs = |p: Arc<gait::Plan>| p.by(t, |g| if g == Gait::Run { SOFT } else { 0.0 }) * smooth(p.vigor(t) / 0.3);
        0.999 - self.plan(t).filter(|_| self.legs <= 2).map_or(0.0, runs)
    }

    /// How far its hips must come down at `t` for its feet to stay where they
    /// step, standing as drawn.
    fn needs(&self, t: f64) -> f64 {
        let mut sink = 0.0f64;
        let plan = self.plan(t);
        for (j, &b) in self.parts.legs.iter().enumerate() {
            let Some((low, end)) = self.lower(b) else { continue };
            let knee = self.bones[low].pivot;
            let long = (length(sub(knee, self.bones[b].pivot)) + length(sub(end, knee))) * self.straight(t);
            let step = self.stepping(b, t);
            let d = sub(add(end, step.to), self.hip(j, b, t, plan.as_deref()));
            sink = sink.max((d[1] - (long * long - d[0] * d[0]).max(0.0).sqrt()) * step.holds);
        }
        sink
    }

    /// How far a head tilts (radians; down is over 0) to look along `d` from
    /// its neck. A point near the neck turns it less than its direction
    /// would, so one that goes over or close by doesn't swing it from stop to
    /// stop; and it eases into how far a neck bends, up or down, rather than
    /// halting there.
    fn tilt(&self, d: P) -> f64 {
        let near = NEAR * self.tall();
        let a = 0.7 * d[1].atan2(d[0].hypot(near));
        let stop = |x: f64, most: f64| {
            let soft = most - STOPS;
            match x <= soft {
                true => x,
                false => most - STOPS * (-(x - soft) / STOPS).exp(),
            }
        };
        match a >= 0.0 {
            true => stop(a, 0.5),
            false => -stop(-a, 0.6),
        }
    }

    /// How much its feet keep to the ground.
    fn planted(&self, t: f64) -> f64 {
        match self.gait {
            Gait::None if !self.goes() => 0.0,
            _ => self.num("planted", t, 1.0).clamp(0.0, 1.0),
        }
    }

    /// Where each leg ends as it stands, steps or is posed.
    fn stands(&self, t: f64, body: &Body) -> Vec<Option<Stand>> {
        let planted = self.planted(t);
        let posed = (planted < 1.0).then(|| self.place(t, body, How::default()));
        let of = |(b, bone): (usize, &Bone)| {
            bone.leg?;
            let (low, end) = self.lower(b)?;
            let mut step = self.stepping(b, t);
            let air = if step.down { 0.0 } else { self.air(t) };
            step.to = add(end, sub(step.to, [0.0, air]));
            let Some(posed) = &posed else { return Some(step) };
            let at = &posed[low];
            let as_posed = add(at.at, turned(sub(end, self.bones[low].pivot), at.turn));
            let pitch = self.child[low].map_or(0.0, |f| posed[f].turn);
            Some(Stand {
                to: body::mid(as_posed, step.to, planted),
                pitch: mixed(pitch, step.pitch, planted),
                down: step.down,
                lifts: step.lifts * planted,
                holds: 1.0 - (1.0 - step.holds) * planted,
                gives: step.gives * planted,
            })
        };
        self.bones.iter().enumerate().map(of).collect()
    }

    /// A body at `t`, with what it does, and leaning to what it reaches: all that
    /// the bones asked for (`only`) go by.
    fn told(&self, t: f64, reach: bool, only: Option<&[bool]>) -> Body {
        let mut body = match &self.deep {
            Some(deep) => self.seen(deep, t, reach, Some(only)),
            None => {
                let (mut body, stands, bent) = self.trunk(t, reach, self.sees(only));
                if !stands.is_empty() {
                    self.hands(t, &mut body, &stands, bent, only);
                }
                body
            }
        };
        self.lifts(t, &mut body);
        body
    }

    /// Whether some of those bones look at something. (What they look at may wait
    /// for the others.)
    fn sees(&self, only: Option<&[bool]>) -> bool {
        only.is_none_or(|o| {
            self.bones
                .iter()
                .zip(o)
                .any(|(b, asked)| *asked && b.looks != Looks::No)
        })
    }

    /// The same before its hands are: also where its legs stand (nothing,
    /// when it stands as it is posed), and how it bends. `sees`: and what it looks
    /// at.
    fn trunk(&self, t: f64, reach: bool, sees: bool) -> (Body, Vec<Option<Stand>>, Bend) {
        if let Some(deep) = &self.deep {
            return (self.seen(deep, t, reach, None), Vec::new(), Bend::default());
        }
        let mut body = self.posed(t);
        let planted = self.planted(t);
        if self.acts.is_empty() && planted <= 0.0 && !(reach && self.reaches_out()) {
            return (body, Vec::new(), Bend::default());
        }
        let stands = self.stands(t, &body);
        self.act(t, &mut body, &stands, sees);
        // (A foot in the air as it walks bends its knee as it likes, unless
        // what it does puts it somewhere.)
        let told: Vec<bool> = body.ends.iter().map(Option::is_some).collect();
        let bent = self.lean(t, &mut body, reach);
        // Feet: from where they stand to where what it does puts them.
        for (b, stand) in stands.iter().enumerate() {
            let Some(stand) = stand else { continue };
            // (Legs that are joints hold on to the ground as it bends.)
            let much = planted.max(smooth(bent.much() / 0.04));
            let end = End {
                to: stand.to,
                much,
                pitch: Some(stand.pitch),
            };
            body.ends[b] = match body.ends[b] {
                None => (much > 0.0).then_some(end),
                Some(e) => Some(End {
                    to: body::mid(stand.to, e.to, e.much),
                    much: much + (1.0 - much) * e.much,
                    pitch: Some(mixed(stand.pitch, e.pitch.unwrap_or(stand.pitch), e.much)),
                }),
            };
        }
        // (Where they are in the scene, however all of it is turned.)
        if let Some((turn, hips)) = self.lying(t) {
            for b in &self.parts.legs {
                if let Some(e) = &mut body.ends[*b] {
                    e.to = add(hips, turned(sub(e.to, hips), -turn));
                    e.pitch = e.pitch.map(|p| p - turn);
                }
            }
        }
        // How far the body sinks so that the feet on the ground stay there.
        if planted > 0.0 {
            let up = self.place(t, &body, How::default());
            let mut sink = 0.0;
            for (b, bone) in self.bones.iter().enumerate() {
                let (Some(_), Some((low, end)), Some(foot)) = (bone.leg, self.lower(b), body.ends[b]) else {
                    continue;
                };

                let knee = self.bones[low].pivot;
                let long = (length(sub(knee, bone.pivot)) + length(sub(end, knee))) * self.straight(t);
                let to = match self.air(t) {
                    0.0 => foot.to,
                    air => add(foot.to, [0.0, air]),
                };
                let d = sub(to, up[b].at);
                let most = (long * long - d[0] * d[0]).max(0.0).sqrt();
                // (A foot about to lift has its heel come up; one in the air
                // bends its knee as it likes.)
                let holds = stands[b].filter(|_| !told[b]).map_or(1.0, |s| s.holds);
                sink = f64::max(sink, (d[1] - most) * holds);
                // A foot coming down takes the body down to where it will
                // land as it comes, not all at once as it lands.
                if let Some((off, much)) = self.coming_down(b, t).filter(|_| !told[b]) {
                    let d = sub(add(end, off), up[b].at);
                    let most = (long * long - d[0] * d[0]).max(0.0).sqrt();
                    sink = f64::max(sink, (d[1] - most) * much);
                }
            }
            // It rises and falls as it steps.
            if let Some(plan) = self.plan(t) {
                let bob = self.bob(t, &plan);
                if bob > 0.0 {
                    let soft = 0.01 * self.tall();
                    sink = 0.5 * (sink + bob + ((sink - bob).powi(2) + soft * soft).sqrt());
                }
            }
            sink -= self.air(t);
            let down = sink * planted * (1.0 - body.held_up);
            body.whole[1] += down;
            // A foot about to lift that its leg no longer reaches with its
            // knee a little bent comes up on its toes where it is: it doesn't
            // slide. Once it has lifted, it goes on from there the same way:
            // it doesn't snap to where the leg would reach toward its step.
            for (b, bone) in self.bones.iter().enumerate() {
                let (Some(_), Some((low, end)), Some(foot)) = (bone.leg, self.lower(b), body.ends[b].as_mut()) else {
                    continue;
                };
                let footed = self.sole(b).is_some();
                let steps = |s: &Stand| if s.down { s.lifts > 0.0 } else { footed };
                let Some(stand) = stands[b].filter(|s| !told[b] && steps(s)) else {
                    continue;
                };
                let (thigh, shin) = (sub(self.bones[low].pivot, bone.pivot), sub(end, self.bones[low].pivot));
                let long = (length(thigh) + length(shin)) * (0.999 - KNEES * stand.gives);
                let hip = add(up[b].at, [0.0, down]);
                self.on_toes(b, foot, hip, long);
                let d = sub(foot.to, hip);
                if length(d) > long && d[0].abs() < long {
                    foot.to[1] = hip[1] + (long * long - d[0] * d[0]).sqrt();
                }
                // (In the air it follows its shin, as far as it has room.)
                if let (false, 0..=2, Some((toe, _)), Some(pitch)) = (stand.down, self.legs, self.sole(b), foot.pitch) {
                    let bend = bone.bend.unwrap_or(1.0);
                    let (_, _, lower) = two_bones(hip, foot.to, length(thigh), length(shin), bend);
                    let room = ((end[1] - foot.to[1]) / toe.max(1e-9)).clamp(0.0, 1.0).asin();
                    let follows = (toward(angle(shin), lower) - ANKLE).min(room);
                    foot.pitch = Some(0.5 * (pitch + follows + ((pitch - follows).powi(2) + 0.01).sqrt()));
                }
            }
        }
        (body, stands, bent)
    }

    /// Whether a hand reaches for anything.
    fn reaches_out(&self) -> bool {
        self.parts.arms.iter().flatten().any(|a| self.bones[*a].reach.is_some())
    }

    /// The bones' places at `t`. `late`: with what follows late.
    fn solve(&self, t: f64, late: bool, how: How, turns: &mut [Rounds; 2]) -> Vec<Placed> {
        let body = self.told(t, how.reach, how.only);
        let how = How {
            ends: true,
            round: LAST + 1,
            ..how
        };
        let asked = |b: usize| how.only.is_none_or(|o| o[b]);
        let lags = |(b, bone): (usize, &Bone)| bone.lag > 0.0 && asked(b);
        // (What it reaches for may be drawn on it: asked where it was a
        // moment before, it isn't late again, or that goes on for ever.)
        let once = (late && self.bones.iter().enumerate().any(lags))
            .then(|| Once::start(Ask::Late(self as *const Rig as usize)))
            .flatten();
        match once {
            Some(_) => self.follow(t, body, how, turns),
            None => self.placed(t, &body, how, turns),
        }
    }

    /// The same with bones that follow late: each keeps some of where what
    /// holds it pointed, and drags behind as it is carried along.
    fn follow(&self, t: f64, mut body: Body, how: How, turns: &mut [Rounds; 2]) -> Vec<Placed> {
        let now = self.solve(t, false, how, turns);
        let root = |t: f64| {
            let (at, s) = self.root(t);
            (turned(at, -self.leant(t)), s[0])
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
                .or_insert_with(|| self.solve(t - bone.lag, false, how, &mut Default::default()));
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
            body.turn[b] += held + drag;
        }
        self.placed(t, &body, how, turns)
    }

    /// Puts every bone where its joints say, hands and feet where they reach
    /// or step (see [`How`]).
    fn place(&self, t: f64, body: &Body, how: How) -> Vec<Placed> {
        self.placed(t, body, how, &mut Default::default())
    }

    /// How far round the `k`th of what turns the hand of an arm does that at `t`,
    /// from `a` to `b`, as that comes to have it or lets go of it: so that from
    /// how it was to how it is then it goes the short way (see
    /// [`Rig::before_it`]), whatever the rest of the figure does meanwhile.
    fn way(&self, arm: usize, k: usize, t: f64, (a, b): (f64, f64), when: Option<When>, how: How) -> Option<f64> {
        // (Worked out for nothing, it would be kept all the same.)
        let when = when.filter(|_| how.round > k && !computed::is_void())?;
        let side = self.parts.arms.iter().position(|a| *a == Some(arm))?;
        // The preliminary pass in trailing() holds the wrist stiff. It can
        // choose the opposite turn from the loose hand at the same moment.
        let key = (side, k, when.half.to_bits(), how.stiff);
        let kept = self.rounds.read().ok().and_then(|r| r.get(&key).cloned());
        let kept = kept.or_else(|| Some(self.rounds.write().ok()?.entry(key).or_default().clone()))?;
        let hand = self.child[self.child[arm]?]?;
        // (How far it leans for what its arms reach makes no odds, and that may
        // wait for this hand.)
        let at = |t: &[f64]| {
            let only = self.with_what_holds(hand);
            let how = How {
                round: k,
                only: Some(&only),
                calm: [None; 2],
                ..how
            };
            let at = |t: &f64| {
                let mut turns = <[Rounds; 2]>::default();
                self.placed(*t, &self.told(*t, false, how.only), how, &mut turns);
                turns[side]
            };
            computed::alone(|| t.iter().map(at).collect::<Vec<_>>())
        };
        // From its half on, or from its end back, it goes on as it does from moment
        // to moment, and whether all that asked for is known.
        let moments = |when: When, way: f64| {
            computed::settled(|| {
                let mut whole = true;
                let ways = Moments::new(when, way, |t| {
                    let (all, round) = computed::probe(|| at(&[t]));
                    whole &= !round;
                    let [a, b, _] = all[0].to[k]?;
                    Some((a, b))
                });
                (Arc::new(ways), whole)
            })
        };
        let half = match (kept.half.get(), kept.all.get()) {
            (Some(half), _) => half,
            (None, Some(all)) => return Some(as_before(a, b, all.at(t))),
            (None, None) => {
                // (Where this hand has a thing, the other one may wait for that,
                // and this one for the other: asked for again as it is worked out,
                // it isn't known.)
                let _turning = Once::start(Ask::Way(Arc::as_ptr(&self.rounds) as usize, key))?;
                let (all, known) = computed::settled(|| computed::whole(|| at(&[when.none, when.half, when.whole])));
                let [none, half, whole] = all?[..].try_into().ok()?;
                let from = if k == LAST { none.own } else { none.base };
                let ([own, then, w], [last, to, most]) = (half.to[k]?, whole.to[k]?);
                // (What never has all of the hand ends as it is from then on: of a
                // whole turn more a part would be seen, and be gone at once.)
                if most < 0.999 {
                    let back = When {
                        half: when.whole,
                        ..when
                    };
                    let ((ways, all), more) = moments(back, self.before_it(arm, last, to));
                    if known && all && more {
                        kept.all.set(ways.clone());
                    }
                    return Some(as_before(a, b, ways.at(t)));
                }
                let there = from + self.before_it(arm, from, to) * w;
                let short = toward(own, then);
                let off = |d: &f64| toward(there, own + d * w).abs();
                let way = [short, short - std::f64::consts::TAU * short.signum()]
                    .into_iter()
                    .min_by(|x, y| off(x).total_cmp(&off(y)))?;
                if !known {
                    return Some(as_before(a, b, way));
                }
                kept.half.set(way)
            }
        };
        let d = as_before(a, b, half);
        // (That needs working out only where it could be either way.)
        if (d - half).abs() < 2.0 {
            return Some(d);
        }
        let all = kept.all.get().unwrap_or_else(|| kept.all.set(moments(when, half).0.0));
        Some(as_before(a, b, all.at(t)))
    }

    /// The turn from `a` to `b` of the hand of an arm: the short one; or that
    /// before its body, when it turns about.
    fn before_it(&self, arm: usize, a: f64, b: f64) -> f64 {
        let d = toward(a, b);
        // (As it is drawn, its fingers point down.)
        let ahead = match self.deep.is_some() && self.out(arm) > 0.0 {
            true => std::f64::consts::FRAC_PI_2,
            false => -std::f64::consts::FRAC_PI_2,
        };
        match d.abs() > 2.6 && (a + d / 2.0 - ahead).cos() < 0.0 {
            true => d - std::f64::consts::TAU * d.signum(),
            false => d,
        }
    }

    /// See [`Rig::place`]. `turns`: how its hands are turned.
    fn placed(&self, t: f64, body: &Body, how: How, turns: &mut [Rounds; 2]) -> Vec<Placed> {
        let trailing = self.trailing(t, body, how);
        let (body, behind) = trailing.as_ref().map_or((body, [None; 2]), |(body, all)| (body, *all));
        let mut out = vec![Placed::default(); self.bones.len()];
        let mut said = vec![Said::default(); self.bones.len()];
        // How long each bone of an arm looks, of its length.
        let mut looks = vec![1.0; self.bones.len()];
        let mut short = body.short.clone();
        let breathe = self.num("breathe", t, 0.0);
        let breath = (t * std::f64::consts::TAU / 3.4 + self.seed).sin();
        // (A keyed look turns the head from where one key has it to where
        // the next does, as the keys ease, not wherever the point between
        // them is: one that goes over or behind it doesn't throw it back.)
        let look = self.sees(how.only).then(|| self.two("look", t)).flatten().map(|p| {
            let keys = self.params.get("look").and_then(|l| l.between(t));
            let two = |v: &[f64]| Some([*v.first()?, *v.get(1)?]);
            match keys.and_then(|(a, b, u)| Some((two(a)?, two(b)?, u))) {
                Some((a, b, u)) => (self.inward(a, t), self.inward(b, t), u),
                None => (self.inward(p, t), self.inward(p, t), 0.0),
            }
        });
        let much = self.num("look_amount", t, 1.0);
        let blink = self.num("blink", t, 0.0) * self.lids(t);
        let mouth = self.open(t);
        let levels = self.parts.arms.map(|a| {
            let a = a.filter(|a| how.ends && how.only.is_none_or(|o| o[*a]))?;
            self.level(a, t).or_else(|| self.laid(a, body, t))
        });
        for &b in &self.order {
            if how.only.is_some_and(|o| !o[b]) {
                continue;
            }
            let bone = &self.bones[b];
            let (at, base) = match bone.parent {
                None => (add(bone.pivot, body.whole), 0.0),
                Some(p) => {
                    let o = &out[p];
                    let d = sub(bone.pivot, self.bones[p].pivot);
                    (
                        add(o.at, turned([d[0] * o.scale[0], d[1] * o.scale[1]], o.turn)),
                        o.turn,
                    )
                }
            };
            let mut at = add(add(at, body.shift[b]), said[b].aside);
            let seen = bone.parent.map_or(1.0, |p| out[p].scale[1].abs());
            let base = said[b].base.unwrap_or(base);
            let mut facing = self.goes_on(b, base, body, &said[b]);
            // (A hand kept level is, whatever its arm does.)
            for side in 0..2 {
                let Some(arm) = self.parts.arms[side].filter(|a| self.child[*a].and_then(|l| self.child[l]) == Some(b))
                else {
                    continue;
                };
                (turns[side].base, turns[side].own) = (base, facing);
                if let Some((_, to, w)) = levels[side] {
                    let itself = base + wrist(toward(base, to), seen);
                    // (Its palm is in place only as it gets there.)
                    let there = said[b].more.iter().flatten().map(|(a, m)| (a, smooth((m - 0.6) / 0.4)));
                    let is = itself + there.fold(0.0, |was, (a, m)| was + (a - was) * m);
                    turns[side].to[LAST] = Some([facing, is, w]);
                    turns[side].told = to;
                    let when = When::of(t, |t| self.level(arm, t).map_or(0.0, |l| l.2));
                    let way = self.way(arm, LAST, t, (facing, is), when, how);
                    facing += way.unwrap_or_else(|| self.before_it(arm, facing, is)) * w;
                }
                facing = how.calm[side].map_or(facing, |calm| calm.hand);
            }
            // (What it does looks elsewhere for a moment.)
            let all: f64 = body.looks.iter().map(|l| l.1).sum();
            let own = look.map(|p| (p, much * (1.0 - all.min(1.0))));
            let acts = body.looks.iter().map(|(p, w)| ((*p, *p, 0.0), w / all.max(1.0)));
            for ((a, b, u), much) in own.into_iter().chain(acts) {
                match bone.looks {
                    // (It turns to us, or away: not in the picture.)
                    Looks::Head if self.deep.is_some() => {}
                    Looks::Head => {
                        let (from, to) = (self.tilt(sub(a, at)), self.tilt(sub(b, at)));
                        facing += (from + (to - from) * u) * much;
                    }
                    Looks::Eyes(far) => {
                        // (Toward a point over or behind it, they come round
                        // through the middle: they don't dart.)
                        let e = 0.1 * self.tall();
                        let way = |p: P| {
                            let d = sub(p, at);
                            let l = (d[0] * d[0] + d[1] * d[1] + e * e).sqrt();
                            [d[0] / l, d[1] / l]
                        };
                        let (from, to) = (way(a), way(b));
                        let w = [from[0] + (to[0] - from[0]) * u, from[1] + (to[1] - from[1]) * u];
                        at = add(at, [w[0] * far * much, w[1] * far * much]);
                    }
                    Looks::No => {}
                }
            }
            if let Some(p) = bone.parent.filter(|_| bone.again) {
                (short[b], looks[b]) = (short[p], looks[p]);
            }
            let mut scale = [1.0, short[b]];
            if bone.breath != 0.0 && breathe != 0.0 {
                let k = bone.breath * breathe * breath;
                scale = [scale[0] * (1.0 + 0.004 * k), scale[1] * (1.0 + 0.012 * k)];
            }
            if bone.blinks {
                let wide = 1.0 + 0.22 * body.eyes;
                scale[0] *= wide;
                scale[1] *= wide * (1.0 - 0.94 * blink.clamp(0.0, 1.0));
            }
            if bone.mouth {
                // (One that is told nothing is as it was drawn, and opens.)
                scale[1] *= match mouth {
                    Some(open) => 0.14 + 0.86 * open.max(body.mouth),
                    None => 1.0 + 0.9 * body.mouth,
                };
            }
            // What it does points an arm.
            if let Some(aim) = body.aims[b].filter(|a| how.ends && a.much > 0.0) {
                facing = mixed(facing, base + aim.upper, aim.much);
                if let Some(low) = self.child[b] {
                    said[low].held[0] = Some((base + aim.lower, aim.much));
                    if let Some(hand) = self.child[low] {
                        said[hand].held[0] = Some((base + aim.hand, aim.much));
                    }
                }
            }
            // (One that gets longer, or is seen turned toward us.)
            scale[1] *= looks[b];
            out[b] = Placed {
                at,
                turn: facing,
                scale,
                behind: behind.iter().flatten().find(|d| d.0 == b).map_or([0.0; 2], |d| d.1),
            };
            match bone.tip.map(|tip| sub(tip, bone.pivot)) {
                Some(foot) if bone.stands => out[b].at = self.on_its_foot(&out[b], foot, t),
                Some(end) if bone.hang >= 1.0 && self.gets_down() => out[b].turn = self.turned_up(&out[b], end, t),
                _ => {}
            }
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
            let end = body.ends[b].filter(|_| how.ends);
            let rests = body.rests[b].filter(|_| how.ends);
            // Its shoulder goes along, wherever that has its hand.
            let side = self.parts.arms.iter().position(|a| *a == Some(b));
            if let Some((low, own)) = side.filter(|_| self.supple.rise > 0.0).and_then(|_| self.lower(b)) {
                let (u, l) = (sub(self.bones[low].pivot, bone.pivot), sub(own, self.bones[low].pivot));
                let fore = facing + body.turn[low];
                let fore = said[low].held[0].map_or(fore, |(a, w)| mixed(fore, a, w));
                let looks = |v: P, k: usize| [v[0], v[1] * short[k]];
                let hand = add(turned(looks(u, b), facing), turned(looks(l, low), fore));
                let mut along = self.supple.along(hand, length(u) + length(l));
                let ends = [rests.map(|e| (e.to, e.much)), end.map(|e| (e.to, e.much)), reach];
                for (k, (to, w)) in ends.into_iter().enumerate().filter_map(|(k, e)| Some((k, e?))) {
                    let of = if k < 2 {
                        self.grasps(b, &body.turn, t)
                    } else {
                        self.brings(b, &body.turn, t)
                    };
                    let point = of.map_or(own, |x| x.1);
                    let long = length(u) + length(sub(point, self.bones[low].pivot));
                    along = body::mid(along, self.supple.along(sub(to, at), long), w);
                }
                at = add(at, along);
                out[b].at = at;
            }
            // A hand at its own face goes along with that.
            let on_itself = side.filter(|side| self.on_itself[*side]);
            if let Some((side, (low, end))) = on_itself.and_then(|side| Some((side, self.lower(b)?))) {
                let (upper, lower) = (sub(self.bones[low].pivot, bone.pivot), sub(end, self.bones[low].pivot));
                let fore = self.goes_on(low, out[b].turn, body, &said[low]);
                let elbow = add(at, turned([upper[0], upper[1] * out[b].scale[1]], out[b].turn));
                let wrist = add(elbow, turned([lower[0], lower[1] * short[low] * looks[low]], fore));
                let along = self.goes_with(side, t, &out, how.only, [at, elbow, wrist]);
                let free = 1.0 - body.aims[b].filter(|_| how.ends).map_or(0.0, |a| a.much);
                if let Some([top, fore, hand]) = along.map(|a| a.map(|a| a * free)) {
                    out[b].turn += top;
                    said[low].along = fore;
                    if let Some(b) = self.child[low] {
                        said[b].along = hand;
                    }
                }
            }
            if reach.is_none() && end.is_none() && rests.is_none() {
                continue;
            }
            let Some((low, own)) = self.lower(b) else { continue };
            // (Brought somewhere, an arm is as long as that takes, however
            // short it is posed.)
            if side.is_some() {
                let brought = [reach.map(|r| r.1), end.map(|e| e.much), rests.map(|e| e.much)];
                let free = 1.0 - brought.into_iter().flatten().fold(0.0, f64::max).clamp(0.0, 1.0);
                for k in [b, low] {
                    let was = std::mem::replace(&mut short[k], 1.0 + (body.short[k] - 1.0) * free);
                    if k == b {
                        out[b].scale[1] *= short[b] / was;
                    }
                }
            }
            let knee = self.bones[low].pivot;
            // Elbows bend back, knees forward, unless they say.
            let bend = bone.bend.unwrap_or(if bone.leg.is_some() { 1.0 } else { -1.0 });
            // (A neck or a tail that reaches goes the short way.)
            let hangs = std::f64::consts::FRAC_PI_2 - angle(sub(knee, bone.pivot));
            let arm = self.parts.arms.contains(&Some(b)) && (-1.2..2.0).contains(&hangs);
            // (An arm's turn as its shoulder goes, once something brings it
            // there: one after another, it goes on from the last.)
            let mut swing: Option<f64> = None;
            // (A throw that swings it round while it takes or lets go of what
            // it reaches: where that is counted, and how the throw points it.)
            let round = match (&bone.reach, body.aims[b]) {
                (Some((_, Some(mix))), Some(aim)) if arm && how.ends && aim.much > 0.0 => {
                    let share = |x: f64| {
                        mix.eval(x)
                            .and_then(|v| v.first().copied())
                            .map_or(1.0, |w| w.clamp(0.0, 1.0))
                    };
                    match reach {
                        Some((_, w)) if w < 1.0 => self.round_turn(b, t, share).map(|k| (k, aim.upper)),
                        _ => None,
                    }
                }
                _ => None,
            };
            // (How far what it reaches with a line turns the arm.)
            let mut lined = 0.0;
            // The hand it keeps turned (see `Rig::level`), and the way that
            // points then.
            let level = levels.iter().flatten().find(|l| Some(l.0) == self.child[low]);
            let points = level.and_then(|(hand, turn, w)| {
                let bone = &self.bones[*hand];
                let points = sub(bone.tip?, bone.pivot);
                let long = length(points).max(1e-9);
                Some((turned([points[0] / long, points[1] / long], *turn), *w))
            });
            // (A hand that has nothing and isn't kept turned points to us as its
            // forearm does: the way it is drawn from its wrist, and how much.)
            let goes_short = side.filter(|_| self.supple.loose).map_or(([0.0; 2], 0.0), |side| {
                let held = self.held[side].as_ref().and_then(|p| p.eval(t)?.first().copied());
                let kept = level.map_or(0.0, |l| l.2).max(held.unwrap_or(0.0));
                let turn = self.child[low].map_or(0.0, |hand| body.turn[hand]);
                (turned([0.0, 1.0], turn), 1.0 - kept.clamp(0.0, 1.0))
            });
            let calm = side.and_then(|side| how.calm[side]);
            // (`fixed`: what of a point goes with the end of the second bone,
            // however long that is drawn; `by`: where its hand goes, or its
            // wrist: its elbow is on the side that suits that; `further`: how
            // much further round that hand that is.)
            let bent = |[point, fixed]: [P; 2], [to, by]: [P; 2], further: f64| {
                let (u, l) = (sub(knee, bone.pivot), sub(point, knee));
                let (u, l) = ([u[0], u[1] * short[b]], [l[0], l[1] * short[low]]);
                if side.is_some_and(|side| self.deep.is_some() && self.supple.told[side].is_none()) {
                    return self.hung(b, [at, to], u, [sub(l, fixed), fixed], bend, further);
                }
                if let Some(side) = side {
                    let lower = arms::Lower {
                        own: sub(l, fixed),
                        more: fixed,
                        hand: goes_short,
                    };
                    return self.supple.bent(side, [at, to, by], u, lower, (bend, points), t);
                }
                let (way, top, bottom) = two_bones(at, to, length(u), length(l), bend);
                arms::Bent {
                    way,
                    top,
                    bottom,
                    side: 1.0,
                    looks: [1.0; 2],
                    ends: [u, l],
                    hand: 1.0,
                    other: 0.0,
                }
            };
            let brought = |does: bool| {
                let of = match does {
                    true => self.grasps(b, &body.turn, t),
                    false => self.brings(b, &body.turn, t),
                };
                let point = of.map_or(own, |x| x.1);
                let on = self.brought_on(b, t, does).map(|on| on.0);
                let held = on.is_some_and(|on| on != low);
                (point, if held { sub(point, own) } else { [0.0; 2] })
            };
            // What an arm brings, and where: kept level, a hand takes its wrist
            // to where that has the point there.
            let hand = |does: bool, to: P| {
                let (point, fixed) = brought(does);
                let itself = Brings {
                    point,
                    fixed,
                    to,
                    by: to,
                    more: None,
                };
                let kept = level.and_then(|(hand, turn, w)| {
                    let (_, q) = self.brought_on(b, t, does).filter(|on| on.0 == *hand)?;
                    let joint = self.bones[*hand].pivot;
                    let fore = |there: P| {
                        let bent = bent([joint, [0.0; 2]], [there, to], 0.0);
                        (bent.fore(), short[low] * bent.looks[1])
                    };
                    let q = sub(q, joint);
                    let (is, more) = Rig::wrist_to(to, fore, q, *turn);
                    let is = is + calm.map_or(0.0, |calm| calm.more);
                    let there = sub(to, turned(q, is));
                    Some(Brings {
                        point: body::mid(point, joint, *w),
                        fixed: body::mid(fixed, [0.0; 2], *w),
                        to: body::mid(to, there, *w),
                        by: to,
                        more: Some((*hand, more)),
                    })
                });
                kept.unwrap_or(itself)
            };
            // (Where its middle joint and its end are, as it is so far.)
            let ends = [sub(knee, bone.pivot), sub(own, knee)];
            let drawn = |v: P, long: f64, turn: f64| turned([v[0], v[1] * long], turn);
            let joints = |is: &Placed, of: &Said, long: f64| {
                let bends = add(is.at, drawn(ends[0], is.scale[1], is.turn));
                let fore = self.goes_on(low, is.turn, body, of);
                ([bends, add(add(bends, of.aside), drawn(ends[1], long, fore))], fore)
            };
            // (How much of it is brought, by one and the next.)
            let mut all = 0.0;
            let mut bring = |slot: usize, what: Brings, w: f64| {
                use std::f64::consts::{FRAC_PI_2, PI, TAU};
                if let Some((hand, more)) = what.more {
                    said[hand].more[slot] = Some((more, w));
                }
                let bent = |further: f64| bent([what.point, what.fixed], [what.to, what.by], further);
                let mut there = bent(0.0);
                if let Some(fore) = calm.and_then(|calm| calm.fores[slot]) {
                    there = bent(toward(there.fore(), fore));
                }
                let arms::Bent {
                    way,
                    top,
                    bottom,
                    side: past,
                    looks: long,
                    ends: [u, l],
                    hand,
                    other,
                } = there;
                if let Some(b) = self.child[low].filter(|_| self.supple.loose) {
                    looks[b] += (hand - looks[b]) * w;
                }
                // An arm that folds toward us, the sooner as it goes up and
                // back, to an ear, and any seen from the front, goes there
                // straight, its elbow and its wrist: by parts of how its bones
                // are turned and how they are to be, that are turned right
                // round then, it would swing out, or not know which way round.
                let behind = base - body.tipped - self.over_its_shoulder(b) - angle(u);
                let straight = match (side.is_some(), self.deep.is_some()) {
                    (true, false) => {
                        let back = 1.0 - smooth((toward(behind, way - angle(u)).abs() - 1.0) / 0.5);
                        1.0 - (1.0 - other) * smooth((long[0].min(long[1]) - 0.3 - 0.35 * back) / 0.3)
                    }
                    (true, true) => 1.0,
                    (false, _) => 0.0,
                };
                let (was, along) = joints(&out[b], &said[low], short[low] * looks[low]);
                let turn = out[b].turn;
                // (How far its joints turn on all of the way there, and how long both
                // bones are before it: so it goes there unless that is straight.)
                let (long_was, looked) = (out[b].scale[1] / looks[b], [looks[b], looks[low]]);
                let mut joined: Option<(f64, f64, Said)> = None;
                // (Counted on from what brought it before, taken straight or not.)
                let swings = (arm && self.deep.is_none()).then(|| {
                    let was = *swing.get_or_insert_with(|| shoulder(turn, behind));
                    let (was, now) = match round.filter(|_| slot == 2) {
                        // Counted on round with the throw, not from `behind`.
                        Some((k, upper)) => {
                            let a = upper + body.tipped + 0.75 * PI + angle(u);
                            let was = a + toward(a, was);
                            let to = swing_to(way - angle(u), top - way, behind) + TAU * k;
                            (was, was + (to - was) * w)
                        }
                        None => (was, swung(was, way - angle(u), top - way, w, behind)),
                    };
                    swing = Some(now);
                    now - was
                });
                if straight < 1.0 || swings.is_some() {
                    let as_much = |was: f64, now: f64| was + (now - was) * w;
                    out[b].scale[1] *= as_much(looks[b], long[0]) / looks[b];
                    (looks[b], looks[low]) = (as_much(looks[b], long[0]), as_much(looks[low], long[1]));
                    // (A point on the joint is brought by the upper bone alone:
                    // the lower one keeps its bend.)
                    let lower = length(l) > 1e-6;
                    if let Some(swings) = swings {
                        out[b].turn += swings;
                        let usual = bend.signum() * FRAC_PI_2 * past;
                        let fold = usual + toward(usual, bottom - top);
                        if lower {
                            let fold = fold - toward(angle(u), angle(l));
                            joined = side.map(|_| (swings / w.max(1e-9), fold, said[low]));
                            said[low].folds[slot] = Some((fold, w));
                        }
                        if slot == 2 {
                            lined = swings;
                            said[low].carried(lined);
                        }
                    } else {
                        out[b].turn = mixed(out[b].turn, top - angle(u), w);
                        if lower {
                            said[low].held[slot] = Some((bottom - angle(l), w));
                        }
                    }
                }
                let bends = add(at, turned(u, top - angle(u)));
                let goes = [bends, add(bends, drawn(ends[1], short[low] * long[1], there.fore()))];
                let (is, _) = joints(&out[b], &said[low], short[low] * looks[low]);
                // (Nor does an arm swing through the ground on its way.)
                let straight = match joined {
                    Some((swings, fold, before)) => {
                        let end = |w: f64| {
                            let as_much = |k: usize| looked[k] + (long[k] - looked[k]) * w;
                            let is = Placed {
                                turn: turn + swings * w,
                                scale: [1.0, long_was * as_much(0)],
                                ..out[b]
                            };
                            let mut of: Said = before;
                            of.folds[slot] = Some((fold, w));
                            if slot == 2 {
                                of.carried(swings * w);
                            }
                            joints(&is, &of, short[low] * as_much(1)).0[1]
                        };
                        1.0 - (1.0 - straight) * (1.0 - self.digs(at, end, t))
                    }
                    None => straight,
                };
                if straight > 0.0 {
                    let [bends, ends_at] = std::array::from_fn(|k| {
                        let there = body::mid(was[k], goes[k], w);
                        body::mid(is[k], there, straight)
                    });
                    if self.deep.is_some() {
                        all = 1.0 - (1.0 - all) * (1.0 - w);
                    }
                    let (upper, is, aside) = view::look_aside(ends[0], sub(bends, at), all);
                    (out[b].at, out[b].turn, out[b].scale[1]) = (add(at, aside), is, upper);
                    let (long, fore, aside) = view::look_aside(ends[1], sub(ends_at, bends), all);
                    (looks[b], looks[low]) = (upper / short[b], long / short[low]);
                    said[low].aside = aside;
                    // (Seen from the side it goes on by its joints from there, each as
                    // much further as it is.)
                    if let Some(swings) = swings {
                        let further = toward(turn + swings, is);
                        swing = swing.map(|a| a + further);
                        if slot == 2 {
                            lined += further;
                            said[low].carried(further);
                        }
                        said[low].off[slot] = toward(self.goes_on(low, is, body, &said[low]), fore);
                    } else {
                        (said[low].held[slot], said[low].folds) = (Some((fore, 1.0)), [None; 3]);
                    }
                    // (A forearm that points to us is turned any way as we see
                    // it: its hand goes from how it was to how it is there.)
                    if let (Some(hand), Some(side), true) = (self.child[low], side, self.deep.is_some()) {
                        let (from, to) = (said[hand].base.unwrap_or(along), there.fore());
                        let w = w * smooth((there.looks[1] - 0.15) / 0.3);
                        turns[side].to[slot] = Some([from, to, w]);
                        let when = match slot {
                            1 => self.comes(side, t),
                            2 => When::of(t, |t| self.reached(b, t)),
                            _ => None,
                        };
                        let way = self.way(b, slot, t, (from, to), when, how);
                        let d = way.unwrap_or_else(|| self.before_it(b, from, to));
                        said[hand].base = Some(from + d * w);
                    }
                }
            };
            let mut pitch = end.and_then(|e| Some((e.pitch?, e.much)));
            match (end, reach) {
                // A leg: from where it steps to what it reaches.
                (Some(e), Some((to, m))) if bone.leg.is_some() => {
                    let (point, fixed) = brought(false);
                    let to = body::mid(add(e.to, sub(point, own)), to, m);
                    let what = Brings {
                        point,
                        fixed,
                        to,
                        by: to,
                        more: None,
                    };
                    bring(1, what, e.much + (1.0 - e.much) * m);
                    pitch = pitch.map(|(a, w)| (a, w * (1.0 - m)));
                }
                // An arm: from what it does to what it reaches.
                (end, reach) => {
                    if let Some(e) = rests {
                        bring(0, hand(true, e.to), e.much);
                    }
                    if let Some(e) = end {
                        // (A hand brings its palm, a foot its ankle.)
                        let what = if bone.leg.is_some() {
                            Brings {
                                point: own,
                                fixed: [0.0; 2],
                                to: e.to,
                                by: e.to,
                                more: None,
                            }
                        } else {
                            hand(true, e.to)
                        };
                        bring(1, what, e.much);
                    }
                    if let Some((to, w)) = reach {
                        bring(2, hand(false, to), w);
                    }
                }
            }
            if let (Some((a, w)), Some(foot)) = (pitch, self.child[low]) {
                said[foot].held[1] = Some((a, w));
            }
            // An arm that is pointed keeps the bend it is pointed with at the
            // elbow and wrist, however far what it reaches with a line turns it.
            if let Some(hand) = self.child[low].filter(|_| arm && lined != 0.0) {
                said[hand].carried(lined);
            }
        }
        out
    }

    /// How much an arm goes where it is told to reach.
    fn reached(&self, arm: usize, t: f64) -> f64 {
        let w = self.bones[arm].reach.as_ref().map(|(_, mix)| match mix {
            // (Where that is may wait for this arm.)
            Some(Param::Computed(c)) => c.first(t),
            Some(m) => m.eval(t).map_or(1.0, |v| v[0]),
            None => 1.0,
        });
        w.map_or(0.0, |w| w.clamp(0.0, 1.0))
    }

    /// How a bone is turned that goes on from one turned so.
    fn goes_on(&self, b: usize, base: f64, body: &Body, said: &Said) -> f64 {
        let mut facing = base * (1.0 - self.bones[b].hang) + body.turn[b] + said.along;
        for (a, w) in said.held.into_iter().flatten() {
            facing = mixed(facing, a, w);
        }
        for (fold, off) in said.folds.into_iter().zip(said.off) {
            if let Some((a, w)) = fold {
                let own = toward(base, facing);
                facing = base + own + (a - own) * w;
            }
            facing += off;
        }
        facing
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

/// A way round of a hand ([`Rig::way`]): on which side, by what, and when that
/// is there by half, and whether its wrist is held stiff.
pub(crate) type WayOf = (usize, usize, u64, bool);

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

/// The way from `from` to `to`, and the directions of two bones of lengths `a`
/// and `b` from `from` whose end comes as near to `to` as it can. `bend`: the
/// middle joint goes forward (+1) or back.
fn two_bones(from: P, to: P, a: f64, b: f64, bend: f64) -> (f64, f64, f64) {
    let d = sub(to, from);
    // (A lower bone of no length, its point on the joint, reaches no nearer
    // or further than the upper one.)
    let near = (a - b).abs() + 1e-6;
    let far = length(d).clamp(near, ((a + b) * 0.9999).max(near)).max(1e-6);
    // Nearer than the end can come, the way turns to straight down: a point
    // that goes by the joint takes the limb round with it, not across at once.
    let near = (a - b).abs() - length(d);
    let d = if near > 0.0 { add(d, [0.0, near]) } else { d };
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
    (way, top, angle(sub(end, joint)))
}

/// How a bone is turned by what has its limb, one after another, and how much.
#[derive(Debug, Clone, Copy, Default)]
struct Said {
    /// As drawn, not from its parent.
    held: [Option<(f64, f64)>; 3],
    /// An arm's second bone, from the first: an elbow bends one way only.
    folds: [Option<(f64, f64)>; 3],
    /// How much further it is turned than that, each time.
    off: [f64; 3],
    /// How much further than its forearm lets it a hand that is kept turned is
    /// turned, for its point to be there.
    more: [Option<(f64, f64)>; 3],
    /// Where it starts, from its joint (see [`view::look_aside`]).
    aside: P,
    /// What it goes on from, when that isn't how the bone it is on is turned.
    base: Option<f64>,
    /// How much further it is turned to go along with what its hand is at
    /// ([`Rig::goes_with`]).
    along: f64,
}

impl Said {
    /// What it is pointed with goes round with its arm.
    fn carried(&mut self, by: f64) {
        if let Some((a, _)) = self.held[0].as_mut() {
            *a += by;
        }
    }
}

/// What an arm or a leg brings, and where.
#[derive(Debug, Clone, Copy)]
struct Brings {
    /// The point of its lower bone, at rest, and what of that goes with the end
    /// of it, however long it is drawn.
    point: P,
    fixed: P,
    /// Where that goes, and where the hand (or foot) does.
    to: P,
    by: P,
    /// How much further than its forearm lets it a hand that is kept turned is
    /// turned there.
    more: Option<(usize, f64)>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Placed {
    /// Where its pivot is.
    at: P,
    /// Its turn from how it was drawn, radians.
    turn: f64,
    scale: P,
    /// How far a loose hand is behind where its arm has it.
    behind: P,
}

impl Rig {
    fn numbers(&self, t: f64, how: How) -> Vec<f64> {
        let (at, s, turn) = self.stood(t);
        let mut out = vec![at[0], at[1], s[0], s[1], turn.to_degrees()];
        let mut turns = Default::default();
        let mut placed = self.solve(t, true, how, &mut turns);
        if how.reach
            && let Some(calm) = self.calm(t, &placed, &turns)
        {
            placed = self.solve(t, true, How { calm, ..how }, &mut turns);
        }
        for p in &placed {
            out.extend([p.at[0], p.at[1], p.turn.to_degrees(), p.scale[0], p.scale[1]]);
        }
        match &self.deep {
            Some(deep) => out.extend(self.laps(deep, t, how.reach, &placed)),
            None => {
                for b in self.draped() {
                    out.extend(self.drape(b, t, &placed));
                }
            }
        }
        for b in self.grips() {
            let [x, y] = placed[b].scale;
            out.extend(match self.holds(b, t) {
                true => [0.0, 0.0, x, y],
                false => [x, y, 0.0, 0.0],
            });
        }
        let ahead = self.before_its_body(t, how.reach, &placed);
        for b in self.raised() {
            let bone = &self.bones[b];
            let up = bone
                .raised
                .is_none_or(|arm| self.is_sole(b) || self.is_up(arm, &placed));
            let over = bone.covers.is_none_or(|arm| self.is_under(b, arm, &placed));
            let before = self.on_arm(b).is_some_and(|side| ahead[side]);
            let short = placed[b].scale[1].abs() < 0.5;
            let there = bone.shows.is_none_or(|shows| match shows {
                Shows::Ahead => before,
                Shows::Aside => !before,
                Shows::Short => short,
                Shows::Long => !short,
            });
            out.extend(if up && over && there { placed[b].scale } else { [0.0; 2] });
        }
        out.extend(self.told_hands(&placed));
        out
    }

    /// The bones that show only at times (while an arm is up, or under them, or
    /// before its body, or points to us), as their numbers come.
    pub fn raised(&self) -> impl Iterator<Item = usize> {
        let at_times = |b: &Bone| b.raised.is_some() || b.covers.is_some() || b.shows.is_some();
        (0..self.bones.len()).filter(move |b| at_times(&self.bones[*b]) && self.bones[*b].source.is_some())
    }

    /// Which arm a bone is on: 0 its near one, 1 its far one.
    fn on_arm(&self, b: usize) -> Option<usize> {
        let mut on = Some(b);
        while let Some(k) = on {
            if let Some(side) = self.parts.arms.iter().position(|a| *a == Some(k)) {
                return Some(side);
            }
            on = self.bones[k].parent;
        }
        None
    }

    /// Whether an arm is up: its upper bone past level, by the body it is on.
    fn is_up(&self, arm: usize, placed: &[Placed]) -> bool {
        const PAST: f64 = 0.2;
        let turn = placed[arm].turn - self.bones[arm].parent.map_or(0.0, |p| placed[p].turn);
        let way = sub(self.end(arm), self.bones[arm].pivot);
        turned(way, turn)[1] < -PAST * length(way)
    }

    /// Whether the elbow of an arm is under a cloth that lies over that arm, by
    /// the body it is on. Seen from the side: while it isn't ahead of its
    /// shoulder and its forearm isn't lifted past level (one that is brings its
    /// hand before the cloth). An end of the cloth that hangs ahead of the
    /// shoulder is over an arm that comes ahead with its forearm hanging; any
    /// other forearm crosses before it. From the front or from behind: while
    /// the forearm hangs.
    fn is_under(&self, cloth: usize, arm: usize, placed: &[Placed]) -> bool {
        // (As a hanging arm swings, its forearm leaves the edge of a shawl just
        // about here, so nothing is seen to come or go.)
        const AHEAD: f64 = 0.1;
        const LIFTED: f64 = 0.26;
        // (It gets to the end before the breast here.)
        const COMES: f64 = -0.035;
        const FALLS: f64 = 0.26;
        const HANGS: f64 = 0.9;
        let body = self.bones[arm].parent.map_or(0.0, |p| placed[p].turn);
        let goes = |b: usize| {
            let way = turned(sub(self.end(b), self.bones[b].pivot), placed[b].turn - body);
            way.map(|v| v / length(way).max(1e-9))
        };
        let falls = self.lower(arm).map_or(1.0, |(low, _)| goes(low)[1]);
        if self.deep.is_some() {
            return falls > HANGS;
        }
        let [x, y] = goes(arm);
        let ahead = self.bones[cloth].pivot[0] > self.bones[arm].pivot[0] + 1e-6;
        y > 0.0
            && match ahead {
                true => x > COMES && falls > FALLS,
                false => x < AHEAD && falls > -LIFTED,
            }
    }

    /// The bones with other art while they hold something, as their numbers
    /// come.
    pub fn grips(&self) -> impl Iterator<Item = usize> {
        (0..self.bones.len()).filter(|b| self.bones[*b].with.is_some() && self.bones[*b].source.is_some())
    }

    /// What a bone shows while it holds something.
    pub fn with(&self, b: usize) -> Option<&String> {
        self.bones[b].with.as_ref()
    }

    /// Whether a bone holds something.
    fn holds(&self, b: usize, t: f64) -> bool {
        if let Some(told) = &self.bones[b].grip {
            return told.eval(t).and_then(|v| v.first().copied()).unwrap_or(0.0) >= 0.5;
        }
        let Some(arm) = self.limb(b) else { return false };
        let side = self.parts.arms.iter().position(|a| *a == Some(arm));
        side.is_some_and(|s| self.has(s, t))
    }

    /// The bones that are cloth over the legs, as their numbers come.
    pub fn draped(&self) -> impl Iterator<Item = usize> {
        // (Seen from the front, a skirt says `drape`: see `view`.)
        let legs = !self.parts.legs.is_empty();
        let cloth = |b: &usize| self.bones[*b].drape > 0.0 || self.skirt(*b) || self.tail(*b);
        (0..self.bones.len()).filter(move |b| legs && cloth(b))
    }

    /// Where the ground is, or what the figure is on, in its own space: the
    /// way down, and a point of it.
    fn ground(&self, low: &low::Low, t: f64) -> (P, P) {
        match self.lying(t) {
            Some((turn, hips)) => {
                let on = add(hips, turned(sub([hips[0], low.ground], hips), -turn));
                (turned([0.0, 1.0], -turn), on)
            }
            None => ([0.0, 1.0], [0.0, low.ground]),
        }
    }

    /// Where a stick has its pivot, its foot `foot` from there: through the
    /// hand and up along itself, as far as that would be in the ground, or down
    /// to it when it ends a little above.
    fn on_its_foot(&self, is: &Placed, foot: P, t: f64) -> P {
        let (down, on) = self.ground(&self.low(t), t);
        let dot = |a: P, b: P| a[0] * b[0] + a[1] * b[1];
        let foot = turned([foot[0] * is.scale[0], foot[1] * is.scale[1]], is.turn);
        let long = length(foot);
        if long < 1e-9 {
            return is.at;
        }
        let deep = -used::slides(-dot(sub(add(is.at, foot), on), down), long);
        let way = [foot[0] / long, foot[1] / long];
        let falls = dot(way, down);
        // (One that all but lies goes straight up, not off along itself, and
        // stays where it is above the ground.)
        let (w, up) = match deep > 0.0 {
            true => (smooth(falls / 0.5), 1.0 - smooth(falls / 0.5)),
            false => (smooth((falls - 0.5) / 0.4), 0.0),
        };
        let (by, up) = (w * deep / falls.max(1e-6), up * deep);
        sub(is.at, [by * way[0] + up * down[0], by * way[1] + up * down[1]])
    }

    /// The turn of what hangs from it (a sword), its end `end` from its pivot:
    /// up to the side it hangs to, once that would be in the ground.
    fn turned_up(&self, is: &Placed, end: P, t: f64) -> f64 {
        let (down, on) = self.ground(&self.low(t), t);
        let dot = |a: P, b: P| a[0] * b[0] + a[1] * b[1];
        let end = turned([end[0] * is.scale[0], end[1] * is.scale[1]], is.turn);
        let (high, long) = (dot(sub(on, is.at), down), length(end));
        if dot(end, down) <= high || long < 1e-9 {
            return is.turn;
        }
        let off = toward(angle(down), angle(end));
        let to = (high / long).clamp(-1.0, 1.0).acos();
        is.turn + if off < 0.0 { -to } else { to } - off
    }

    /// How far down the ground is for cloth that starts at `at`, in the px it is
    /// drawn in (`n` its way down there). Cloth moved under it (a skirt put away
    /// with `move_skirt`) goes in no ground: it would show as a bar on it.
    fn floor(&self, at: &Placed, on: P, down: P, n: P, into: P) -> f64 {
        let d = sub(at.at, on);
        match d[0] * down[0] + d[1] * down[1] > 0.3 * self.parts.leg {
            true => 1e6,
            false => n[0] * into[0] + n[1] * into[1],
        }
    }

    /// How cloth hangs that goes with no leg (a coat's tails, a cape), on a
    /// figure so low that it gets to the ground: there it lies behind.
    fn trails(&self, b: usize, t: f64, at: &Placed) -> [f64; PER_DRAPE] {
        let (bone, low) = (&self.bones[b], self.low(t));
        let (down, on) = self.ground(&low, t);
        let long = bone.tip.map_or(0.0, |tip| length(sub(tip, bone.pivot))).max(1e-6);
        // (Along the way it hangs; as it lies, all of it lies.)
        let way = turned([0.0, 1.0], at.turn);
        let slope = (way[0] * down[0] + way[1] * down[1]).max(0.0);
        let d = sub(on, at.at);
        let high = (d[0] * down[0] + d[1] * down[1]) / slope.max(0.2);
        let lies = smooth((long - high) / (0.2 * long)) * smooth(slope / 0.5);
        let thick = 0.13 * self.parts.leg;
        let back = toward(0.0, angle(way) - angle(down) - std::f64::consts::FRAC_PI_2);
        let ways = [0.0, back * lies];
        let n = turned(down, -at.turn);
        let c = {
            let d = turned(sub(on, at.at), -at.turn);
            let o = add(bone.pivot, [d[0] / at.scale[0].max(1e-6), d[1] / at.scale[1].max(1e-6)]);
            self.floor(at, on, down, n, o)
        };
        // (It bends about its middle, down there.)
        let (x, y) = (bone.tip.map_or(bone.pivot[0], |tip| tip[0]), bone.pivot[1]);
        let to = (high - 0.6 * thick).clamp(0.1 * long, long);
        let much = if c < 1e6 && (high < long || low.laps > 0.0) {
            1.0
        } else {
            0.0
        };
        [
            x,
            y,
            to,
            ways[0],
            ways[1],
            ways[0],
            ways[1],
            lies,
            0.2 * self.parts.leg,
            thick,
            n[0],
            n[1],
            c,
            much,
            0.0,
            // (Thinner and thinner to its end.)
            -0.2 * thick,
        ]
    }

    /// How cloth hangs: where its front and its back go.
    fn drape(&self, b: usize, t: f64, placed: &[Placed]) -> [f64; PER_DRAPE] {
        let (bone, at) = (&self.bones[b], &placed[b]);
        if self.tail(b) {
            return self.trails(b, t, at);
        }
        // A place in the px the cloth is drawn in.
        let into = |p: P| {
            let d = turned(sub(p, at.at), -at.turn);
            add(bone.pivot, [d[0] / at.scale[0].max(1e-6), d[1] / at.scale[1].max(1e-6)])
        };
        let (mut knees, mut ends) = (Vec::new(), Vec::new());
        for &l in &self.parts.legs {
            let Some((low, end)) = self.lower(l) else { continue };
            let d = sub(end, self.bones[low].pivot);
            let d = turned([d[0], d[1] * placed[low].scale[1]], placed[low].turn);
            knees.push((into(placed[l].at), into(placed[low].at)));
            ends.push(into(add(placed[low].at, d)));
        }
        let Some((thigh, _)) = self.leg_bones(self.parts.legs[0]) else {
            return [0.0; PER_DRAPE];
        };
        let short = (self.parts.legs.iter()).map(|l| placed[*l].scale[1]);
        let thigh = thigh * short.fold(1.0, f64::min);
        let low = self.low(t);
        // Forward of straight down.
        let way = |from: P, to: P| (to[0] - from[0]).atan2(to[1] - from[1]);
        let hang = at.turn;
        // The further one, smoothly.
        let most = |of: &dyn Fn(usize) -> f64, sign: f64| {
            let soft = 0.12;
            let all = (0..knees.len()).map(|i| sign * of(i));
            sign * all.fold(sign * hang, |a, v| {
                let w = smooth(0.5 + (v - a) / (2.0 * soft));
                a + (v - a) * w
            })
        };
        let upper = |i: usize| way(knees[i].0, knees[i].1);
        let lower = |i: usize| way(knees[i].1, ends[i]);
        let front = [most(&upper, 1.0), most(&lower, 1.0)];
        let sits = low.sits;
        // Sat on, its back goes under the legs.
        let under = |of: &dyn Fn(usize) -> f64| (0..knees.len()).map(of).fold(f64::MAX, f64::min);
        let back = [most(&upper, -1.0), most(&lower, -1.0)];
        // (Below a knee that bends it hangs more than the shin does.)
        let back = [back[0], back[0] + 0.4 * (back[1] - back[0])];
        // (And with shins that are behind it only as it kneels: under feet that
        // are drawn back it falls straight down, not into itself.)
        let falls_to = under(&lower);
        let falls_to = falls_to + (falls_to.max(hang) - falls_to) * (1.0 - low.kneels);
        let back = [
            back[0] + (under(&upper) - back[0]) * sits,
            back[1] + (falls_to - back[1]) * sits,
        ];
        // A skirt that hangs (see `skirt`) is cloth over the legs only as
        // much as it sits or crouches; below the knees it falls, as far
        // forward as a shin takes it. One that both hangs and drapes goes
        // with the legs as it walks, and falls from the knees as it sits.
        let laps = low.laps.max(self.crouches(t));
        let (much, falls) = match (bone.drape > 0.0, bone.hang > 0.0) {
            (true, false) => (bone.drape, 0.0),
            (true, true) => (bone.drape.min(1.0).max(laps), laps),
            _ => (laps, laps),
        };
        let front = [front[0], front[1] + (front[1].max(hang) - front[1]) * falls];
        // (Its back goes with shins that are behind it.)
        let back = [back[0], back[1] + (hang - back[1]) * falls * (1.0 - low.kneels)];
        let hip = self.parts.hip;
        // (Over the knee that is furthest out.)
        let out = knees.iter().map(|k| length(sub(k.1, hip))).fold(thigh, f64::max);
        let thigh = thigh + (out - thigh) * falls;
        // The ground (y 0, or what it is on), in the px it is drawn in.
        let (down, on) = self.ground(&low, t);
        let n = turned(down, -at.turn);
        let c = self.floor(at, on, down, n, into(on));
        let (half, thick) = (0.2 * self.parts.leg, 0.13 * self.parts.leg);
        [
            hip[0],
            hip[1],
            thigh,
            front[0],
            front[1],
            back[0],
            back[1],
            sits,
            half,
            thick,
            n[0],
            n[1],
            c,
            much,
            falls,
            self.rump(),
        ]
    }

    /// Whether any leg is cloth's to follow.
    pub fn drapes(&self) -> bool {
        self.draped().next().is_some()
    }
}

/// Where a figure stands, by itself: the first [`ROOT`] of its numbers. What
/// lies in a place of its own (a slot) is in the picture there, and an arm of
/// it may reach for that: asked for all of its numbers, it would wait for
/// itself.
pub struct Stands(pub Rig);

impl Motion for Stands {
    fn at(&self, t: f64) -> Vec<f64> {
        let (at, s, turn) = self.0.stood(t);
        vec![at[0] + self.0.aside(t), at[1], s[0], s[1], turn.to_degrees()]
    }

    fn rest(&self, t: f64) -> Vec<f64> {
        self.at(t)
    }

    fn ahead(&self, of: &str, by: f64) -> Option<Arc<crate::computed::Shared>> {
        Some(crate::computed::Shared::new(Stands(self.0.sooner(of, by)?)))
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

    fn ahead(&self, of: &str, by: f64) -> Option<Arc<crate::computed::Shared>> {
        Some(crate::computed::Shared::new(self.sooner(of, by)?))
    }
}

impl Rig {
    /// The same figure as [`Motion::ahead`] has it.
    fn sooner(&self, of: &str, by: f64) -> Option<Rig> {
        let mut n = Node::clone(self.given.as_deref()?);
        crate::outside::Ahead::new(of).read(&mut n, by);
        let mut rig = Rig::of(&n).0?;
        for (b, was) in rig.bones.iter_mut().zip(&self.bones) {
            b.open = was.open;
        }
        Some(rig)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A person 100 px of leg tall: hips at 100 above the ground.
    pub(super) fn person(params: &str) -> Node {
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

    pub(super) fn rig(params: &str) -> Rig {
        let (rig, bad) = Rig::of(&person(params));
        assert!(bad.is_empty(), "{bad:?}");
        rig.unwrap()
    }

    /// Where a point drawn on bone `id` is in the scene.
    pub(super) fn spot(r: &Rig, id: &str, p: P, t: f64) -> P {
        let all = r.at(t);
        let k = r.bones().position(|b| b.0 == id).unwrap();
        let b = &all[ROOT + PER_BONE * k..][..PER_BONE];
        let pivot = r.bones[k].pivot;
        let d = sub(p, pivot);
        let d = turned([d[0] * b[3], d[1] * b[4]], b[2].to_radians());
        let own = [all[2] * (b[0] + d[0]), all[3] * (b[1] + d[1])];
        add([all[0], all[1]], turned(own, all[4].to_radians()))
    }

    pub(super) fn close(a: P, b: P, by: f64) {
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

    /// A bone that points toward us is shorter to us: its own param says so, or
    /// a pose. What hangs from it goes along; an arm that is brought somewhere
    /// is as long as that takes.
    #[test]
    fn a_bone_looks_as_long_as_it_is_said() {
        let r = rig(r#""long_arm":0.5"#);
        close(spot(&r, "arm", [0.0, -120.0], 0.0), [0.0, -135.0], 1e-9);
        close(spot(&r, "fore", [0.0, -120.0], 0.0), [0.0, -135.0], 1e-9);
        close(spot(&r, "fore", [0.0, -90.0], 0.0), [0.0, -105.0], 1e-9);
        let mut n = person(r#""pose_out":0.5,"turn_arm":-90"#);
        n.items
            .push(serde_json::from_str(r#"{"pose":"out","long_fore":0.2}"#).unwrap());
        let (r, bad) = Rig::of(&n);
        assert!(bad.is_empty(), "{bad:?}");
        close(spot(&r.unwrap(), "fore", [0.0, -90.0], 0.0), [48.0, -150.0], 1e-9);
        for long in ["", r#","long_arm":0.5"#] {
            let r = rig(&format!(r#""reach_arm":[40,-130]{long}"#));
            close(spot(&r, "fore", [0.0, -90.0], 0.0), [40.0, -130.0], 0.1);
        }
        let (_, bad) = Rig::of(&person(r#""long_nose":0.5"#));
        assert!(bad[0].why.contains("no bone `nose`"), "{bad:?}");
    }

    /// How much poses have a figure is kept for the moments asked for last: it is
    /// the same at each, whichever were asked for before, and between them. What
    /// another motion has a say in is asked every time: it may not be known yet.
    #[test]
    fn how_poses_weigh_is_what_it_is_at_each_moment() {
        let keyed = r#""pose_strike":{"keys":[[0,0],[1,1]]},"pose_sit":{"expr":"max(0, sin(3 * t))"}"#;
        let going = rig(keyed);
        assert!(going.weights.is_some());
        for t in [0.0, 0.25, 0.25, 0.5, 1.0, 2.0, 0.25] {
            assert_eq!(going.at(t), rig(keyed).at(t), "at {t}");
            let strikes = t.min(1.0);
            let sits = f64::max(0.0, (3.0 * t).sin());
            let want: Vec<(usize, f64)> = [(0, strikes), (1, sits)].into_iter().filter(|w| w.1 != 0.0).collect();
            assert_eq!(going.weights(t)[..], want, "at {t}");
        }
        struct Says(Arc<std::sync::atomic::AtomicU64>);
        impl Motion for Says {
            fn at(&self, _: f64) -> Vec<f64> {
                computed::guessed();
                vec![self.0.load(std::sync::atomic::Ordering::Relaxed) as f64]
            }
        }
        let said = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let mut n = person("");
        let of = computed::Shared::new(Says(said.clone()));
        let says = Param::Computed(computed::Computed { of, from: 0, len: 1 });
        n.params.insert("pose_strike".into(), says);
        let r = Rig::of(&n).0.unwrap();
        assert_eq!(r.weights(0.5)[..], [(0, 1.0)]);
        said.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(r.weights(0.5).is_empty());
    }

    #[test]
    fn a_pose_that_yields_leaves_its_arm_to_others() {
        let of = |more: &str| {
            let mut n = person(more);
            let holds = r#"{"pose":"holds","yields":true,"torso":4,"arm":-20,"fore":-90}"#;
            n.items.push(serde_json::from_str(holds).unwrap());
            let low = r#"{"pose":"low","torso":-4,"arm":4,"fore":-36}"#;
            n.items.push(serde_json::from_str(low).unwrap());
            let (r, bad) = Rig::of(&n);
            assert!(bad.is_empty(), "{bad:?}");
            let r = r.unwrap();
            let all = r.at(1.0);
            ["torso", "arm", "fore"].map(|id| {
                let b = r.bones().position(|b| b.0 == id).unwrap();
                all[ROOT + PER_BONE * b + 2].round()
            })
        };
        // (Turns as drawn: with those of what holds them.)
        assert_eq!(of(r#""pose_holds":1"#), [4.0, -16.0, -106.0]);
        // Another pose has the arm: only the rest of it stays.
        assert_eq!(of(r#""pose_holds":1,"pose_strike":1"#), [14.0, -76.0, -76.0]);
        // One that turns another bone takes nothing from it, and what turns
        // the arm by itself is on top.
        assert_eq!(of(r#""pose_holds":1,"pose_sit":1"#), [4.0, -16.0, -106.0]);
        assert_eq!(of(r#""pose_holds":1,"turn_fore":10"#), [4.0, -16.0, -96.0]);
        // How it stands has nothing: that is where it is posed from.
        let stands = r#"{"pose":"bent","rest":true,"arm":-10,"fore":-60}"#;
        let bent = {
            let mut n = person(r#""pose_holds":1,"pose_bent":1"#);
            for i in [r#"{"pose":"holds","yields":true,"arm":-20,"fore":-90}"#, stands] {
                n.items.push(serde_json::from_str(i).unwrap());
            }
            let (r, bad) = Rig::of(&n);
            assert!(bad.is_empty(), "{bad:?}");
            let r = r.unwrap();
            let b = r.bones().position(|b| b.0 == "fore").unwrap();
            r.at(1.0)[ROOT + PER_BONE * b + 2].round()
        };
        assert_eq!(bent, -180.0);
        // One of a figure that does nothing goes as it does something.
        let sits = |more: &str, does: &str| {
            let mut n = person(&format!(r#""pose_idle":1{more}"#));
            let idle = r#"{"pose":"idle","idle":true,"torso":-20}"#;
            for i in [idle, does].into_iter().filter(|i| !i.is_empty()) {
                n.items.push(serde_json::from_str(i).unwrap());
            }
            let (r, bad) = Rig::of(&n);
            assert!(bad.is_empty(), "{bad:?}");
            let r = r.unwrap();
            let b = r.bones().position(|b| b.0 == "torso").unwrap();
            r.at(1.0)[ROOT + PER_BONE * b + 2].round()
        };
        assert_eq!((sits("", ""), sits(r#","gait":"none""#, "")), (-20.0, -20.0));
        let walks = [
            ("", r#"{"do":"walk","to":[400,0],"at":9}"#),
            (r#","gait":"walk","torso":0"#, ""),
        ];
        for (more, does) in walks {
            assert_eq!(sits(more, does), 0.0, "{more}{does}");
        }
        // So does one that has it nearly hang.
        assert_eq!(of(r#""pose_holds":1,"pose_low":1"#), [0.0, 4.0, -32.0]);
        // Half way to the other pose, half way there.
        let [_, arm, fore] = of(r#""pose_holds":1,"pose_strike":0.44"#);
        assert!(
            (-60.0..-30.0).contains(&arm) && (-106.0..-60.0).contains(&fore),
            "{arm} {fore}"
        );
    }

    #[test]
    fn an_arm_drawn_again_shows_only_while_it_is_up() {
        let of = |more: &str| {
            let mut n = person(more);
            let over = r#"{"id":"arm_over","parent":"arm","pivot":[0,-150],"source":"a","raised":"arm"}"#;
            n.items.insert(4, serde_json::from_str(over).unwrap());
            let (r, bad) = Rig::of(&n);
            assert!(bad.is_empty(), "{bad:?}");
            r.unwrap()
        };
        let shown = |more: &str| {
            let r = of(more);
            let all = r.at(0.0);
            assert_eq!(all.len(), ROOT + PER_BONE * 12 + PER_RAISED);
            all[ROOT + PER_BONE * 12..].to_vec()
        };
        for (turn, up) in [(0, 0.0), (-90, 0.0), (-120, 1.0), (-200, 1.0), (60, 0.0)] {
            assert_eq!(shown(&format!(r#""turn_arm":{turn}"#)), [up, up], "{turn}");
        }
        // By the body it is on, however that lies.
        assert_eq!(shown(r#""turn_arm":-60,"turn_torso":-80"#), [0.0, 0.0]);
        assert_eq!(shown(r#""turn_arm":-120,"turn_torso":80"#), [1.0, 1.0]);
        // The arm still ends in its lower bone, which gets where it reaches.
        let r = of(r#""reach_arm":[30,-190],"lean":0"#);
        assert_eq!(shown(r#""reach_arm":[30,-190],"lean":0"#), [1.0, 1.0]);
        close(spot(&r, "fore", [0.0, -90.0], 0.0), [30.0, -190.0], 0.5);
        close(
            spot(&r, "arm_over", [0.0, -120.0], 0.0),
            spot(&r, "arm", [0.0, -120.0], 0.0),
            1e-9,
        );
        // An arm that isn't there is said.
        let mut n = person("");
        n.items[4].params.insert("raised".into(), Param::Text("wing".into()));
        let (_, bad) = Rig::of(&n);
        assert!(
            bad.iter().any(|b| b.error && b.why.contains("no bone `wing`")),
            "{bad:?}"
        );
    }

    /// A shawl over an arm, drawn again over the forearm.
    #[test]
    fn a_cloth_is_over_a_forearm_while_the_elbow_is_under_it() {
        let shown_at = |x: f64, more: &str| {
            let mut n = person(more);
            let shawl =
                format!(r#"{{"id":"shawl_low","parent":"torso","pivot":[{x},-150],"source":"a","covers":"arm"}}"#);
            n.items.push(serde_json::from_str(&shawl).unwrap());
            let (r, bad) = Rig::of(&n);
            assert!(bad.is_empty(), "{bad:?}");
            let (r, all) = (r.as_ref().unwrap(), r.as_ref().unwrap().at(0.0));
            // (It lies where the torso has it, whether that shows or not.)
            close(
                spot(r, "shawl_low", [0.0, -150.0], 0.0),
                spot(r, "torso", [0.0, -150.0], 0.0),
                1e-9,
            );
            all[all.len() - PER_RAISED..].to_vec()
        };
        let shown = |more: &str| shown_at(0.0, more);
        // (Degrees the arm and its forearm are turned: over 0 back, under 0
        // ahead and up.)
        for (turn, fore, under) in [
            (0, 0, 1.0),
            (-4, 0, 1.0),
            (-9, 0, 0.0),
            (60, 0, 1.0),
            (110, 0, 0.0),
            (-40, 0, 0.0),
            (-170, 0, 0.0),
            // A forearm that carries is under it still, one to the breast or the
            // face before it.
            (0, -100, 1.0),
            (0, -115, 0.0),
            (0, -160, 0.0),
            (30, -130, 1.0),
            (30, -150, 0.0),
        ] {
            let said = format!(r#""turn_arm":{turn},"turn_fore":{fore}"#);
            assert_eq!(shown(&said), [under, under], "{said}");
        }
        // By the body it is on, however that leans.
        assert_eq!(shown(r#""turn_arm":30,"turn_torso":-40"#), [1.0, 1.0]);
        assert_eq!(shown(r#""turn_arm":-30,"turn_torso":40"#), [0.0, 0.0]);
        // The end that hangs before the breast is over an arm that swings ahead,
        // and under a forearm that crosses it.
        for (turn, fore, under) in [
            (10, 0, 0.0),
            (-5, -10, 1.0),
            (-25, -20, 1.0),
            (-5, -80, 0.0),
            (30, -80, 0.0),
            (-100, 40, 0.0),
        ] {
            let said = format!(r#""turn_arm":{turn},"turn_fore":{fore}"#);
            assert_eq!(shown_at(40.0, &said), [under, under], "{said}");
        }
        // An arm that isn't there is said.
        let mut n = person("");
        n.items[4].params.insert("covers".into(), Param::Text("wing".into()));
        let (_, bad) = Rig::of(&n);
        assert!(
            bad.iter()
                .any(|b| b.error && b.why.contains("`covers`") && b.why.contains("no bone `wing`")),
            "{bad:?}"
        );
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
        let r = rig(r#""reach_arm":[1000,-150],"lean":0"#);
        close(spot(&r, "fore", [0.0, -90.0], 0.0), [60.0, -150.0], 0.1);
        let half = rig(r#""reach_arm":[1000,-150],"reach_mix_arm":0"#);
        close(spot(&half, "fore", [0.0, -90.0], 0.0), [0.0, -90.0], 1e-6);
    }

    #[test]
    fn a_figure_turned_about_its_foot_reaches_and_faces_as_it_stands() {
        for (flip, y) in [(false, 355.0), (true, 445.0)] {
            let r = rig(&format!(
                r#""position":[300,400],"scale":1.5,"flip":{flip},"rotation":-90,"lean":0,"reach_arm":[135,{y}]"#
            ));
            assert_eq!(r.at(0.0)[4], -90.0);
            // Its head is to the left, whichever way it faces.
            let m = r.bone_at(r.bone("head").unwrap(), 0.0);
            close(
                [m[2] * -160.0 + m[4], m[3] * -160.0 + m[5]],
                [300.0 - 240.0, 400.0],
                1e-6,
            );
            // Its hand gets where that is in what it stands in.
            close(r.reaching(0.0)[0].is, [135.0, y], 1e-3);
            close(r.inward([135.0, y], 0.0), [30.0, -110.0], 1e-9);
            close(r.outward([30.0, -110.0], 0.0), [135.0, y], 1e-9);
        }
    }

    #[test]
    fn it_leans_to_what_is_out_of_reach() {
        for gait in ["none", "idle"] {
            let r = |to: P| rig(&format!(r#""gait":"{gait}","reach_arm":[{},{}]"#, to[0], to[1]));
            // Ahead, on a table, on the ground.
            for to in [[80.0, -140.0], [70.0, -90.0], [55.0, -30.0], [40.0, -4.0]] {
                let r = r(to);
                close(spot(&r, "fore", [0.0, -90.0], 0.0), to, 0.2);
                for (id, end) in [("shin_f", [0.0, 0.0]), ("shin_n", [0.0, 0.0])] {
                    close(spot(&r, id, end, 0.0), end, 0.6);
                }
            }
            // Within reach it stands as it stood.
            close(spot(&r([40.0, -130.0]), "head", [0.0, -160.0], 0.0), [0.0, -160.0], 0.2);
            // A little further is a little lean, however it goes.
            let head = |x: f64| spot(&r([x, -140.0]), "head", [0.0, -160.0], 0.0);
            for k in 0..290 {
                let x = 30.0 + 0.2 * k as f64;
                let d = length(sub(head(x), head(x + 0.2)));
                assert!(d < 1.6, "at {x}: {d}");
            }
        }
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
    fn it_does_not_lean_to_what_goes_with_it() {
        use crate::computed::{Computed, Shared};
        use std::sync::{Arc, OnceLock};
        // A thing that is held 40 px beyond the head, and what it is worked
        // out from.
        struct Held(Arc<OnceLock<Rig>>);
        impl Motion for Held {
            fn at(&self, t: f64) -> Vec<f64> {
                let r = self.0.get().unwrap();
                alone(r, "head", [40.0, -160.0], t).to_vec()
            }
            fn rest(&self, _: f64) -> Vec<f64> {
                vec![7.0; 2]
            }
        }
        // What an arm reaches: the thing.
        struct Reach(Arc<Shared>);
        impl Motion for Reach {
            fn at(&self, t: f64) -> Vec<f64> {
                self.0.at(t).to_vec()
            }
            fn rest(&self, _: f64) -> Vec<f64> {
                vec![0.0; 2]
            }
        }
        let whole = || {
            let late = Arc::new(OnceLock::new());
            let thing = Shared::new(Held(late.clone()));
            let of = Shared::new(Reach(thing.clone()));
            let mut n = person(r#""turn_hips":{"keys":[[0,0],[4,30]]}"#);
            n.params
                .insert("reach_arm".into(), Param::Computed(Computed { of, from: 0, len: 2 }));
            let r = Rig::of(&n).0.unwrap();
            late.set(r.clone()).ok();
            (r, thing)
        };
        // Whichever is asked for first.
        for first in [true, false] {
            let (r, thing) = whole();
            let t = 1.5;
            if first {
                thing.at(t);
            }
            let hand = spot(&r, "fore", [0.0, -90.0], t);
            let at = thing.at(t);
            let head = spot(&r, "head", [40.0, -160.0], t);
            close(head, [at[0], at[1]], 1e-9);
            // (Out of its reach: it points there, and that is all.)
            let shoulder = spot(&r, "arm", [0.0, -150.0], t);
            let (a, b) = (sub(hand, shoulder), sub([at[0], at[1]], shoulder));
            assert!(toward(angle(a), angle(b)).abs() < 1e-6);
            assert_eq!(thing.ring(), None);
            close(alone(&r, "torso", [0.0, -150.0], t), shoulder, 1e-9);
        }
        // Worked out whole without reaching, nothing is asked.
        assert_eq!(whole().0.rest(0.0).len(), ROOT + PER_BONE * 11);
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
        // What hangs from its forearm isn't its hand, wherever it is listed.
        for at in [2, 4] {
            let mut n = long.clone();
            let lace = r#"{"id":"lace","parent":"arm_near_fore","pivot":[0,-60],"tip":[0,-40],"hang":0.9}"#;
            n.items.insert(at, serde_json::from_str(lace).unwrap());
            let l = Rig::of(&n).0.unwrap();
            assert_eq!(l.hand(0), Some("hand"), "{at}");
        }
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

    /// A point of the forearm on the elbow is brought there by the upper
    /// arm alone.
    #[test]
    fn a_limb_brings_a_point_on_its_joint() {
        let at_rest = spot(&rig(""), "fore", [0.0, -120.0], 0.0);
        for to in [[20.0, -140.0], [30.0, -140.0], [0.0, -120.0]] {
            let r = rig(&format!(
                r#""reach_arm":[{},{}],"reach_at_arm":[0,-120],"lean":0"#,
                to[0], to[1]
            ));
            let elbow = spot(&r, "fore", [0.0, -120.0], 0.0);
            assert!(elbow.iter().all(|v| v.is_finite()), "{elbow:?}");
            assert!(
                length(sub(elbow, to)) <= length(sub(at_rest, to)) + 1e-9,
                "{to:?}: {elbow:?}"
            );
        }
        // As far from the shoulder as the elbow is, it is there, and the
        // forearm keeps its bend (none: straight on from the upper arm).
        let r = rig(r#""reach_arm":[18,-126],"reach_at_arm":[0,-120],"lean":0"#);
        let elbow = spot(&r, "fore", [0.0, -120.0], 0.0);
        close(elbow, [18.0, -126.0], 0.1);
        let shoulder = spot(&r, "arm", [0.0, -150.0], 0.0);
        close(
            spot(&r, "fore", [0.0, -90.0], 0.0),
            add(elbow, sub(elbow, shoulder)),
            1e-6,
        );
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
                let (off, stands, _) = r.foot(r.bone("thigh_f").unwrap(), t);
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
    fn what_hangs_hangs_straight_down() {
        let mut n = person(r#""turn_torso":50"#);
        n.items[10].params.insert("parent".into(), Param::Text("torso".into()));
        n.items[10].params.remove("lag");
        let turn = |n: &Node| {
            let r = Rig::of(n).0.unwrap();
            r.at(0.0)[ROOT + PER_BONE * r.bone("tail").unwrap() + 2]
        };
        assert!((turn(&n) - 50.0).abs() < 1e-9);
        n.items[10].params.insert("hang".into(), Param::Number(0.8));
        assert!((turn(&n) - 10.0).abs() < 1e-9);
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
    fn a_head_turns_as_its_look_keys_ease_and_eases_into_its_stops() {
        let head = |r: &Rig| r.bones().position(|b| b.0 == "head").unwrap();
        let turns = |look: &str, to: f64| {
            let r = rig(&format!(r#""look":{look}"#));
            let h = head(&r);
            (0..=100)
                .map(|k| r.at(to * k as f64 / 100.0)[ROOT + PER_BONE * h + 2])
                .collect::<Vec<f64>>()
        };
        // A point that goes from in front of it to behind it, just over its
        // neck (at [0, -160]), where both keys have it look the same way: its
        // head stays as it is, not thrown back as the point goes over.
        let over = turns(r#"{"keys":[[0,[220,-186],"in_out_sine"],[1,[-220,-186]]]}"#, 1.0);
        let most = over.iter().map(|a| (a - over[0]).abs()).fold(0.0, f64::max);
        assert!(most < 0.5, "{most} degrees");
        // The same point moving by itself, as a figure walks under it: a
        // little up as it goes over, never to the stop.
        let by = turns(r#"{"expr":["220 - 440 * t","-186"]}"#, 1.0);
        let most = by.iter().map(|a| a.abs()).fold(0.0, f64::max);
        assert!(most < 15.0, "{most} degrees");
        // A point that goes up and up: it slows into its stop rather than
        // halting there at once.
        let up = turns(r#"{"keys":[[0,[400,-160]],[1,[400,-2400]]]}"#, 1.0);
        let steps: Vec<f64> = up.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        for w in steps.windows(2) {
            assert!(w[0] < 0.05 || w[1] > 0.6 * w[0], "{steps:?}");
        }
        assert!(up[100] < -25.0 && up[100] > -34.4, "{}", up[100]);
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
