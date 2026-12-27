//! `hand`: a close-up hand drawn as one connected shape from a posed 3D
//! skeleton. A hand in millimetres (wrist, carpals, four metacarpals, three
//! bones a finger, a thumb of three) is posed by joint angles, turned by yaw,
//! pitch and roll and projected for the camera. Each bone is a round-capped
//! stroke as wide as its flesh, and all of them share one `limb`, so the toon
//! light outlines the whole hand once: no seams at the joints, and fingers are
//! always joined to the palm. Lines only where they belong: along the nearer
//! finger's edge where two fingers touch (a closed hand is never a mitten),
//! and nails on the fingertips that face the camera. One that is seen close
//! (`folds`) has a line wherever one part of it is over another ([`lines`]).
//!
//! It is worked out at each moment: items move it between poses, press its
//! fingers (`tap`), bring a fingertip onto a point (`touch`: the hand goes
//! there; `reach`: the finger bends there).

use crate::effects::clock;
use crate::expand::Expansion;
use crate::light::COPY_OF;
use crate::looks::{Nodes, Value, worked, worked_all};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use ultrafast_geom::geom;
use ultrafast_graph::rig::PER_HAND;
use ultrafast_graph::{Document, Item, Node, NodeId, Param};

mod lines;

pub const OP: &str = "hand";
/// The hidden param of a hand that is on a figure's arm: what that tells it
/// ([`PER_HAND`] numbers), how its forearm goes on from it, how far it is behind
/// that, and how much it is before its figure's face.
pub(crate) const TOLD: &str = "_told";

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| n.op == OP)
}

/// Every hand of `doc` as the nodes it is drawn with.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| n.op == OP) {
        match Hand::of(n).map(|h| h.nodes(id, n)) {
            Ok(nodes) => d.nodes.extend(nodes),
            Err(why) => {
                problems.push((id.clone(), why));
                d.nodes.insert(id.clone(), crate::looks::clear());
            }
        }
    }
    (d, problems)
}

type V3 = [f64; 3];

// ---------------------------------------------------------------- the skeleton (a right hand, mm)
// x toward the fingers, y toward the thumb, z out of the back of the hand; the
// wrist's middle at the origin.

/// The four fingers, in order; the thumb is apart.
pub const FINGERS: [&str; 4] = ["index", "middle", "ring", "little"];
const MCP: [V3; 4] = [
    [84.0, 26.0, 3.0],
    [88.0, 7.0, 5.0],
    [84.0, -11.0, 3.0],
    [75.0, -28.0, 0.0],
];
const BASE: [V3; 4] = [
    [16.0, 12.0, 3.0],
    [16.0, 4.0, 5.0],
    [15.0, -4.0, 4.0],
    [14.0, -12.0, 1.0],
];
/// Each finger's way in the palm at rest, degrees.
const FAN: [f64; 4] = [5.0, 0.0, -5.0, -11.0];
const BONES: [[f64; 3]; 4] = [
    [41.0, 24.0, 19.0],
    [45.0, 27.0, 20.0],
    [42.0, 26.0, 19.0],
    [33.0, 19.0, 17.0],
];
const WIDTH: [[f64; 3]; 4] = [
    [20.5, 18.5, 17.0],
    [21.0, 19.0, 17.5],
    [20.0, 18.0, 16.5],
    [17.5, 16.0, 15.0],
];
const META_W: [f64; 4] = [26.0, 26.0, 25.0, 23.0];
const CMC: V3 = [18.0, 19.0, -7.0];
const THUMB_BONES: [f64; 3] = [42.0, 31.0, 26.0];
const THUMB_W: [f64; 3] = [28.0, 22.5, 21.0];
/// How far the forearm runs back from the wrist, mm.
const FOREARM: f64 = 230.0;
/// The longest forearm a sleeve follows the keys of, mm.
const SLEEVE_ARM: f64 = 1000.0;
/// How long a finger takes to go down to the bottom of a key, and back up.
const DOWN: f64 = 0.11;
const UP: f64 = 0.1;
/// Seconds apart of the moments a seam is steadied over.
const STEP: f64 = 1.0 / 60.0;

/// The pieces of a hand, in the order they are drawn: what `layer` and
/// `in_front` name.
pub const PIECES: [&str; 24] = [
    "arm_a",
    "arm_b",
    "carpal",
    "meta_index",
    "meta_middle",
    "meta_ring",
    "meta_little",
    "hypo",
    "thumb_0",
    "web",
    "thumb_1",
    "thumb_2",
    "index_0",
    "index_1",
    "index_2",
    "middle_0",
    "middle_1",
    "middle_2",
    "ring_0",
    "ring_1",
    "ring_2",
    "little_0",
    "little_1",
    "little_2",
];

/// Where each named piece is in [`PIECES`].
fn piece(name: &str) -> usize {
    PIECES.iter().position(|p| *p == name).unwrap_or(usize::MAX)
}

// ---------------------------------------------------------------- poses

/// A hand's joints, degrees. A finger: its three bends (toward the palm) and
/// how far it spreads from the others (-1..1). The thumb: its metacarpal
/// turned out from the index side (radial) and out of the palm (palmar),
/// `toward` (0 bends it across the palm's plane, 90 straight at the palm),
/// and its two bends. The wrist: how far it bends back and to the side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose {
    pub fingers: [[f64; 4]; 4],
    pub thumb: [f64; 5],
    pub wrist: [f64; 2],
    /// 0 a grown person's hand .. 1 a small child's: its fingers shorter and
    /// fuller at their roots, its palm a little shorter.
    pub young: f64,
    /// Whether it is drawn to be seen close ([`lines`]).
    folds: bool,
}

/// How much shorter a small child's palm, fingers and thumb are, and how much
/// wider its palm and each bone of a finger, for the hand's length.
const YOUNG_LONG: [f64; 3] = [0.06, 0.2, 0.1];
const YOUNG_WIDE: [f64; 4] = [0.08, 0.24, 0.14, 0.03];

/// The named poses, and the point a closed one's thumb rests on (its tip
/// is solved onto it when the pose is made).
const POSES: &[(&str, Pose, Option<On>)] = &[
    (
        "rest",
        pose4(
            [18., 28., 12., 0.1],
            [22., 32., 14., 0.],
            [26., 36., 15., -0.1],
            [30., 38., 16., -0.2],
            [38., 28., 55., 12., 12.],
            [8., 0.],
        ),
        None,
    ),
    (
        "type",
        pose4(
            [30., 52., 22., 0.15],
            [32., 56., 24., 0.],
            [34., 58., 24., -0.15],
            [36., 56., 22., -0.3],
            [40., 34., 45., 10., 6.],
            [12., 0.],
        ),
        None,
    ),
    (
        "point",
        pose4(
            [2., 4., 2., 0.],
            [82., 98., 52., 0.],
            [86., 98., 52., 0.],
            [88., 94., 48., 0.],
            [24., 44., 72., 28., 26.],
            [6., 0.],
        ),
        Some(On::Middle(1)),
    ),
    (
        "press",
        pose4(
            [24., 34., 14., 0.],
            [74., 92., 50., 0.],
            [80., 94., 50., 0.],
            [84., 92., 46., 0.],
            [26., 44., 72., 24., 24.],
            [10., 0.],
        ),
        Some(On::Middle(1)),
    ),
    (
        "flat",
        pose4(
            [4., 5., 2., -0.35],
            [4., 5., 2., -0.35],
            [4., 5., 2., -0.35],
            [6., 6., 3., -0.35],
            [30., 14., 40., 6., 4.],
            [4., 0.],
        ),
        None,
    ),
    (
        "grip",
        pose4(
            [62., 86., 46., -0.3],
            [66., 90., 48., -0.3],
            [70., 90., 48., -0.3],
            [74., 88., 44., -0.3],
            [34., 52., 74., 30., 34.],
            [10., 0.],
        ),
        Some(On::Middle(0)),
    ),
    (
        "fist",
        pose4(
            [86., 100., 60., -0.3],
            [88., 102., 60., -0.3],
            [90., 100., 58., -0.3],
            [90., 96., 54., -0.3],
            [30., 46., 80., 40., 40.],
            [6., 0.],
        ),
        Some(On::Middle(0)),
    ),
    (
        "pinch",
        pose4(
            [50., 62., 24., 0.],
            [60., 78., 40., -0.1],
            [66., 84., 42., -0.2],
            [70., 86., 44., -0.3],
            [40., 46., 70., 16., 18.],
            [8., 0.],
        ),
        Some(On::Tip(0)),
    ),
    (
        "write",
        pose4(
            [52., 50., 8., 0.],
            [58., 62., 22., 0.],
            [70., 82., 38., -0.1],
            [76., 84., 40., -0.2],
            [34., 46., 70., 14., 8.],
            [8., 0.],
        ),
        Some(On::Tip(0)),
    ),
    (
        "hold",
        pose4(
            [40., 50., 22., 0.25],
            [42., 54., 24., 0.05],
            [44., 56., 24., -0.15],
            [46., 54., 22., -0.35],
            [46., 24., 30., 6., 4.],
            [6., 0.],
        ),
        None,
    ),
    (
        "open",
        pose4(
            [4., 8., 4., 0.55],
            [4., 8., 4., 0.2],
            [6., 10., 4., -0.2],
            [8., 10., 5., -0.6],
            [54., 14., 30., 4., 2.],
            [12., 0.],
        ),
        None,
    ),
    // Those a hand shows something with: palms together or held out, well done, two to
    // four, just so.
    (
        "together",
        pose4(
            [2., 4., 2., -0.45],
            [2., 4., 2., 0.],
            [2., 4., 2., 0.45],
            [3., 5., 3., 1.],
            [22., 8., 10., 10., 8.],
            [4., 0.],
        ),
        None,
    ),
    (
        "thumb_up",
        pose4(
            [86., 100., 60., -0.3],
            [88., 102., 60., -0.3],
            [90., 100., 58., -0.3],
            [90., 96., 54., -0.3],
            [70., 0., 0., -4., -18.],
            [6., 0.],
        ),
        None,
    ),
    (
        "two",
        pose4(
            [3., 5., 3., 0.45],
            [3., 5., 3., -0.35],
            [90., 100., 58., -0.3],
            [90., 96., 54., -0.3],
            [18., 60., -36., 36., 60.],
            [6., 0.],
        ),
        None,
    ),
    (
        "three",
        pose4(
            [3., 5., 3., 0.45],
            [3., 5., 3., 0.],
            [4., 6., 3., -0.35],
            [90., 96., 54., -0.3],
            [8., 58., -44., 44., 44.],
            [6., 0.],
        ),
        None,
    ),
    (
        "four",
        pose4(
            [3., 5., 3., 0.4],
            [3., 5., 3., 0.1],
            [4., 6., 3., -0.2],
            [6., 8., 4., -0.5],
            [10., 40., -30., 44., 46.],
            [6., 0.],
        ),
        None,
    ),
    (
        "ok",
        pose4(
            [50., 62., 24., 0.],
            [16., 22., 10., 0.],
            [9., 14., 7., -0.1],
            [5., 9., 5., -0.4],
            [26., 61., -51., 31., 32.],
            [8., 0.],
        ),
        None,
    ),
];

/// The names of the poses.
pub fn pose_names() -> impl Iterator<Item = &'static str> {
    POSES.iter().map(|p| p.0)
}

const fn pose4(i: [f64; 4], m: [f64; 4], r: [f64; 4], l: [f64; 4], thumb: [f64; 5], wrist: [f64; 2]) -> Pose {
    Pose {
        fingers: [i, m, r, l],
        thumb,
        wrist,
        young: 0.0,
        folds: false,
    }
}

/// Where a closed hand's thumb rests: a finger's tip, or the outside of a
/// finger's middle bone (across the front of the hand), by the finger.
#[derive(Debug, Clone, Copy, PartialEq)]
enum On {
    Tip(usize),
    /// The index's (0) or the middle finger's (1) middle bone.
    Middle(usize),
}

impl Pose {
    /// How long its palm (0), its fingers (1) or its thumb (2) are, of a grown
    /// person's.
    fn long(&self, k: usize) -> f64 {
        1.0 - YOUNG_LONG[k] * self.young
    }

    /// How wide its palm is (0), and a finger at each of its bones (1 to 3).
    fn wide(&self, k: usize) -> f64 {
        1.0 + YOUNG_WIDE[k] * self.young
    }

    /// Where a finger starts, its knuckle.
    fn knuckle(&self, f: usize) -> V3 {
        let [x, y, z] = MCP[f];
        [x * self.long(0), y, z]
    }

    /// A named pose (its thumb not yet solved).
    fn named(name: &str) -> Option<(Pose, Option<On>)> {
        POSES.iter().find(|p| p.0 == name).map(|p| (p.1, p.2))
    }

    /// The pose `u` of the way to `b`.
    pub fn mix(&self, b: &Pose, u: f64) -> Pose {
        let m = |x: f64, y: f64| x + (y - x) * u;
        let mut out = *self;
        for (f, o) in out.fingers.iter_mut().enumerate() {
            for (k, v) in o.iter_mut().enumerate() {
                *v = m(self.fingers[f][k], b.fingers[f][k]);
            }
        }
        for k in 0..5 {
            out.thumb[k] = m(self.thumb[k], b.thumb[k]);
        }
        for k in 0..2 {
            out.wrist[k] = m(self.wrist[k], b.wrist[k]);
        }
        out
    }

    /// A finger (0..4: index to little; 4: the thumb) bent further by `v`:
    /// 1 is a key pressed to its bottom.
    pub fn bent(&mut self, finger: usize, v: f64) {
        if finger == 4 {
            self.thumb[3] += 14.0 * v;
            self.thumb[4] += 16.0 * v;
        } else {
            let a = &mut self.fingers[finger];
            a[0] += 16.0 * v;
            a[1] += 12.0 * v;
            a[2] += 5.0 * v;
        }
    }

    /// The point a closed hand's thumb rests on, in its own frame.
    fn thumb_target(&self, on: On) -> V3 {
        match on {
            On::Tip(f) => finger_chain(self, f).0[3],
            On::Middle(f) => {
                let (pts, _) = finger_chain(self, f);
                let [mcp, pip, _, spread] = self.fingers[f];
                let th = (mcp + pip).to_radians();
                let ang = (FAN[f] + spread * 11.0).to_radians();
                let n = [ang.cos() * th.sin(), ang.sin() * th.sin(), th.cos()];
                let r = WIDTH[f][1] / 2.0 * self.wide(2) + THUMB_W[2] / 2.0 * self.wide(3) - 2.0;
                std::array::from_fn(|i| (pts[1][i] + pts[2][i]) / 2.0 + n[i] * r)
            }
        }
    }

    /// The thumb bent so its tip lands on `on`, its `toward` kept: a small
    /// search over its angles near the pose's own.
    fn thumb_onto(&mut self, on: On) {
        let target = self.thumb_target(on);
        const LIMITS: [(f64, f64); 5] = [(-10.0, 85.0), (0.0, 85.0), (0.0, 100.0), (-10.0, 75.0), (-15.0, 85.0)];
        let (base, long) = (self.thumb, self.long(2));
        let cost = |v: &[f64; 5]| {
            let tip = thumb_chain(v, long).0[3];
            let reg: f64 = v.iter().zip(&base).map(|(x, y)| ((x - y) / 40.0).powi(2)).sum();
            dist3(tip, target) + reg
        };
        let mut cur = self.thumb;
        let mut best = cost(&cur);
        let mut step = 12.0;
        while step > 0.4 {
            let mut moved = false;
            // (Its `toward` is kept.)
            for i in [0, 1, 3, 4] {
                for sgn in [1.0, -1.0] {
                    let mut v = cur;
                    v[i] = (v[i] + sgn * step).clamp(LIMITS[i].0, LIMITS[i].1);
                    let c = cost(&v);
                    if c < best {
                        (best, cur, moved) = (c, v, true);
                    }
                }
            }
            if !moved {
                step *= 0.5;
            }
        }
        self.thumb = cur.map(|x| (x * 100.0).round() / 100.0);
    }
}

/// The finger (0..4: index to little, 4: thumb) a name means.
fn finger_of(name: &str) -> Option<usize> {
    match name {
        "thumb" => Some(4),
        _ => FINGERS.iter().position(|f| *f == name),
    }
}

/// A hand's named points over time, for what is stuck to it.
pub(crate) struct Points {
    hand: Hand,
    offsets: Vec<[f64; 2]>,
}

impl Points {
    pub(crate) fn of(n: &Node) -> Result<Points, String> {
        let hand = Hand::of(n)?;
        let offsets = hand.touch_offsets();
        Ok(Points { hand, offsets })
    }

    /// Where `point` is at `t` (the hand's own time, px as it is drawn) and
    /// the way it faces, degrees.
    pub(crate) fn at(&self, t: f64, point: Point) -> ([f64; 2], f64) {
        self.hand.point_way(t, &self.offsets, point)
    }

    pub(crate) fn moves(&self) -> bool {
        self.hand.moves
    }
}

// ---------------------------------------------------------------- vectors

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn mul(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: V3) -> V3 {
    let n = dot(a, a).sqrt();
    let n = if n > 0.0 { n } else { 1.0 };
    [a[0] / n, a[1] / n, a[2] / n]
}

fn dist3(a: V3, b: V3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn lerp3(a: V3, b: V3, u: f64) -> V3 {
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}

/// The hand's frame to the screen's (x right, y down, z into the picture), as
/// three columns: yaw turns it on the screen, pitch tips the fingers into the
/// picture, roll turns it about the forearm.
fn turned(yaw: f64, pitch: f64, roll: f64) -> [V3; 3] {
    let (sy, cy) = yaw.to_radians().sin_cos();
    let (sp, cp) = pitch.to_radians().sin_cos();
    let (sr, cr) = roll.to_radians().sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cr, sr], [0.0, -sr, cr]];
    let ry = |v: V3| [v[0] * cp + v[2] * sp, v[1], -v[0] * sp + v[2] * cp];
    rx.map(|c| {
        let c = ry(c);
        // Hand x to screen x, hand y to screen -y, hand z toward the camera.
        let c = [c[0], -c[1], -c[2]];
        [c[0] * cy - c[1] * sy, c[0] * sy + c[1] * cy, c[2]]
    })
}

fn apply(r: &[V3; 3], v: V3) -> V3 {
    std::array::from_fn(|i| r[0][i] * v[0] + r[1][i] * v[1] + r[2][i] * v[2])
}

// ---------------------------------------------------------------- the posed hand (its own frame, mm)

/// A finger's four points (its knuckle to its tip) and its nail's way out.
fn finger_chain(p: &Pose, f: usize) -> ([V3; 4], V3) {
    let [mcp, pip, dip, spread] = p.fingers[f];
    let a = (FAN[f] + spread * 11.0).to_radians();
    let d0 = [a.cos(), a.sin(), 0.0];
    let mut pts = [p.knuckle(f); 4];
    let mut th = 0.0f64;
    for (k, (len, flex)) in BONES[f].iter().zip([mcp, pip, dip]).enumerate() {
        th += flex.to_radians();
        let u = [d0[0] * th.cos(), d0[1] * th.cos(), -th.sin()];
        pts[k + 1] = add(pts[k], mul(u, *len * p.long(1)));
    }
    (pts, [d0[0] * th.sin(), d0[1] * th.sin(), th.cos()])
}

/// The thumb's four points (its base to its tip) and its nail's way out.
/// long: of a grown person's.
fn thumb_chain(ang: &[f64; 5], long: f64) -> ([V3; 4], V3) {
    let [radial, palmar, toward, mcp, ip] = *ang;
    let (ra, pa, op) = (radial.to_radians(), palmar.to_radians(), toward.to_radians());
    let d1 = [pa.cos() * ra.cos(), pa.cos() * ra.sin(), -pa.sin()];
    let g = unit([0.25, -op.cos(), -op.sin()]);
    let f = unit(add(g, mul(d1, -dot(g, d1))));
    let mut pts = [CMC; 4];
    pts[1] = add(CMC, mul(d1, THUMB_BONES[0] * long));
    let mut th = 0.0f64;
    for (k, (len, flex)) in THUMB_BONES[1..].iter().zip([mcp, ip]).enumerate() {
        th += flex.to_radians();
        let u = add(mul(d1, th.cos()), mul(f, th.sin()));
        pts[k + 2] = add(pts[k + 1], mul(u, *len * long));
    }
    (pts, add(mul(d1, th.sin()), mul(f, -th.cos())))
}

/// A bone drawn as a round-capped stroke: its ends and width, mm.
#[derive(Debug, Clone, Copy)]
struct Cap {
    a: V3,
    b: V3,
    w: f64,
}

/// A nail: on its finger's last bone, facing `n`.
#[derive(Debug, Clone, Copy)]
struct Nail {
    a: V3,
    b: V3,
    w: f64,
    n: V3,
}

/// The posed hand in its own frame.
struct Bones {
    /// As [`PIECES`].
    caps: [Cap; 24],
    /// The thumb's, then the fingers'.
    nails: [Nail; 5],
    /// Each finger's points, the thumb's last (as [`finger_of`]).
    fingers: [[V3; 4]; 5],
    /// What fills a closed hand ([`INSIDE`]).
    inside: [Cap; 4],
    /// The way the forearm runs from the wrist.
    forearm: V3,
}

fn bones(p: &Pose, arm: f64) -> Bones {
    let none = Cap {
        a: [0.0; 3],
        b: [0.0; 3],
        w: 0.0,
    };
    let mut caps = [none; 24];
    let (e, r) = (p.wrist[0].to_radians(), p.wrist[1].to_radians());
    let fa = unit([-e.cos() * r.cos(), e.cos() * r.sin(), e.sin()]);
    let side = if fa[2].abs() < 0.99 {
        unit([-fa[1], fa[0], 0.0])
    } else {
        [0.0, 1.0, 0.0]
    };
    for (k, off) in [8.5, -8.5].into_iter().enumerate() {
        let a = add([-2.0, 0.0, -1.0], mul(side, off));
        caps[k] = Cap {
            a,
            b: add(a, mul(fa, arm)),
            w: 33.0,
        };
    }
    caps[2] = Cap {
        a: [7.0, 10.0, 0.0],
        b: [7.0, -9.0, 0.0],
        w: 30.0,
    };
    for f in 0..4 {
        caps[3 + f] = Cap {
            a: BASE[f],
            b: p.knuckle(f),
            w: META_W[f] * p.wide(0),
        };
    }
    caps[7] = Cap {
        a: [16.0, -15.0, -5.0],
        b: [64.0, -25.0, -4.0],
        w: 20.0,
    };
    let (tp, tn) = thumb_chain(&p.thumb, p.long(2));
    let thumb_w: [f64; 3] = std::array::from_fn(|i| THUMB_W[i] * p.wide(i + 1));
    caps[8] = Cap {
        a: tp[0],
        b: tp[1],
        w: thumb_w[0],
    };
    let web_end = add(tp[1], mul(unit(add(tp[1], [-58.0, -22.0, 3.0])), -6.0));
    caps[9] = Cap {
        a: [58.0, 22.0, -3.0],
        b: web_end,
        w: 13.0,
    };
    let mut inside = [none; 4];
    if p.folds {
        let crosses = smooth((p.thumb[1] - 30.0) / 20.0);
        for (f, c) in inside.iter_mut().take(3).enumerate() {
            // (From the middle of its curl to just under the thumb: no farther out than
            // the index is.)
            let curl = mul(finger_chain(p, f).0.into_iter().fold([0.0; 3], add), 0.25);
            let curl = add(curl, [0.0, if f == 0 { -6.0 } else { 0.0 }, 0.0]);
            *c = Cap {
                a: curl,
                b: lerp3(lerp3(tp[1], tp[2], 0.4), curl, 0.2),
                w: INSIDE * crosses * smooth((p.fingers[f][0] + p.fingers[f][1] - 110.0) / 50.0),
            };
        }
        // (And between the roots of that and of its index.)
        let root = [42.0, 20.0, -6.0];
        inside[3] = Cap {
            a: root,
            b: lerp3(tp[1], root, 0.15),
            w: 26.0 * crosses,
        };
        // (As far out, and wider to the thumb's root: no hole is left there.)
        let c = &mut caps[9];
        let back = unit(add(CMC, mul(add(c.a, c.b), -0.5)));
        (c.a, c.b, c.w) = (add(c.a, mul(back, 3.5)), add(c.b, mul(back, 3.5)), 20.0);
    }
    caps[10] = Cap {
        a: tp[1],
        b: tp[2],
        w: thumb_w[1],
    };
    caps[11] = Cap {
        a: tp[2],
        b: tp[3],
        w: thumb_w[2],
    };
    let mut nails = [Nail {
        a: tp[2],
        b: tp[3],
        w: thumb_w[2],
        n: tn,
    }; 5];
    let mut fingers = [[[0.0; 3]; 4]; 5];
    fingers[4] = tp;
    for f in 0..4 {
        let (pts, n) = finger_chain(p, f);
        fingers[f] = pts;
        for i in 0..3 {
            caps[12 + 3 * f + i] = Cap {
                a: pts[i],
                b: pts[i + 1],
                w: WIDTH[f][i] * p.wide(i + 1),
            };
        }
        nails[f + 1] = Nail {
            a: pts[2],
            b: pts[3],
            w: WIDTH[f][2] * p.wide(3),
            n,
        };
    }
    Bones {
        caps,
        nails,
        fingers,
        inside,
        forearm: fa,
    }
}

/// The hand on the screen, mm from the wrist (x right, y down) with how far
/// toward the camera each point is (z).
struct Seen {
    caps: [Cap; 24],
    nails: [Nail; 5],
    fingers: [[V3; 4]; 5],
    inside: [Cap; 4],
    forearm: V3,
    /// How wide (mm) a gap between a finger and the next is closed ([`GAP`]).
    closes: [f64; 3],
    /// Where the line between a finger and the next begins, along their first bones
    /// ([`ROOT`]): before 0 it runs back between their knuckles.
    roots: [f64; 3],
}

fn seen(p: &Pose, arm: f64, mirror: f64, r: &[V3; 3]) -> Seen {
    let b = bones(p, arm);
    let to = |v: V3| {
        let s = apply(r, [v[0], v[1] * mirror, v[2]]);
        [s[0], s[1], -s[2]]
    };
    let cap = |c: Cap| Cap {
        a: to(c.a),
        b: to(c.b),
        w: c.w,
    };
    Seen {
        caps: b.caps.map(cap),
        inside: b.inside.map(cap),
        nails: b.nails.map(|n| Nail {
            a: to(n.a),
            b: to(n.b),
            w: n.w,
            n: to(n.n),
        }),
        fingers: b.fingers.map(|f| f.map(to)),
        forearm: to(b.forearm),
        closes: std::array::from_fn(|f| {
            let bent = [f, f + 1].map(|f| p.fingers[f][0] + p.fingers[f][1]);
            if p.folds {
                GAP * smooth((bent[0].min(bent[1]) - 50.0) / 70.0)
            } else {
                0.0
            }
        }),
        roots: {
            // (As its back is to us.)
            let back = smooth(to([0.0, 0.0, 1.0])[2] / 0.5);
            std::array::from_fn(|f| {
                let bent = p.fingers[f][0].min(p.fingers[f + 1][0]);
                ROOT * (1.0 - 2.0 * back * smooth((bent - 30.0) / 45.0))
            })
        },
    }
}

impl Seen {
    /// Its forearm as the arm it is on has that: `turn` (degrees, on the screen,
    /// about the wrist) from how it goes on by itself, and `long`, how much of its
    /// length shows.
    fn goes_on(&mut self, turn: f64, long: f64) {
        let (sin, cos) = turn.to_radians().sin_cos();
        let long = long.clamp(0.0, 1.5);
        let turned = |v: V3, k: f64| [k * (cos * v[0] - sin * v[1]), k * (sin * v[0] + cos * v[1]), v[2]];
        // (It begins as wide as the wrist it goes on from, however that bends.)
        for c in &mut self.caps[..2] {
            c.b = add(turned(c.a, 1.0), turned(add(c.b, mul(c.a, -1.0)), long));
        }
        self.forearm = turned(self.forearm, long);
    }
}

/// A finger's tip on the screen (as [`seen`]), with less work.
fn tip_seen(p: &Pose, finger: usize, mirror: f64, r: &[V3; 3]) -> V3 {
    let t = if finger == 4 {
        thumb_chain(&p.thumb, p.long(2)).0[3]
    } else {
        finger_chain(p, finger).0[3]
    };
    let s = apply(r, [t[0], t[1] * mirror, t[2]]);
    [s[0], s[1], -s[2]]
}

/// Screen distance from `q` to the segment `a`-`b`, and where along it.
fn seg_dist(q: &[f64], a: &[f64], b: &[f64]) -> (f64, f64) {
    let (ax, ay) = (b[0] - a[0], b[1] - a[1]);
    let l2 = ax * ax + ay * ay;
    let u = if l2 < 1e-9 {
        0.0
    } else {
        (((q[0] - a[0]) * ax + (q[1] - a[1]) * ay) / l2).clamp(0.0, 1.0)
    };
    ((q[0] - (a[0] + ax * u)).hypot(q[1] - (a[1] + ay * u)), u)
}

/// Whether the screen point `q` (`dq` toward the camera) is behind a piece
/// that is drawn and not in `skip`.
fn covered(q: &[f64], dq: f64, caps: &[Cap; 24], drawn: &[bool; 24], skip: &[usize]) -> bool {
    caps.iter().enumerate().any(|(k, c)| {
        if !drawn[k] || skip.contains(&k) {
            return false;
        }
        let r = c.w / 2.0;
        let (dist, u) = seg_dist(q, &c.a, &c.b);
        dist < r * 0.98 && c.a[2] + (c.b[2] - c.a[2]) * u + (r * r - dist * dist).max(0.0).sqrt() > dq + 0.8
    })
}

/// The pairs of fingers a seam may run between (as [`finger_of`]).
const SEAMS: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (4, 0)];
/// Points along a seam.
const SEAM_POINTS: usize = 16;

/// The name of bone `i` of finger `f`.
fn bone(f: usize, i: usize) -> usize {
    if f == 4 { [8, 10, 11][i] } else { 12 + 3 * f + i }
}

/// A seam where two fingers touch: points along the nearer one's edge facing
/// the other, and the stretch of it (0..1 of its length) where they touch.
struct Seam {
    pts: [[f64; 2]; SEAM_POINTS],
    s0: f64,
    s1: f64,
}

/// One candidate point of a seam.
struct Near {
    a: V3,
    b: V3,
    ra: f64,
    rb: f64,
    n: [f64; 2],
    side: f64,
    a_in_front: bool,
    along: [f64; 2],
}

fn seam(s: &Seen, drawn: &[bool; 24], fa: usize, fb: usize) -> Seam {
    let (a_pts, b_pts) = (&s.fingers[fa], &s.fingers[fb]);
    let widths = |f: usize| [0, 1, 2].map(|i| s.caps[bone(f, i)].w);
    let (wa, wb) = (widths(fa), widths(fb));
    let (rx, ry) = (a_pts[1][0] - a_pts[0][0], a_pts[1][1] - a_pts[0][1]);
    let rn = rx.hypot(ry);
    let mut folded = false;
    let mut cand: Vec<Option<Near>> = Vec::with_capacity(SEAM_POINTS);
    let mut touch = [false; SEAM_POINTS];
    for (j, touching) in touch.iter_mut().enumerate() {
        let sj = j as f64 / (SEAM_POINTS - 1) as f64 * 2.85;
        let i = (sj as usize).min(2);
        let a = lerp3(a_pts[i], a_pts[i + 1], sj - i as f64);
        let ra = wa[i] / 2.0;
        let mut best: Option<(f64, V3, f64)> = None;
        for k in 0..3 {
            let (dist, v) = seg_dist(&a, &b_pts[k], &b_pts[k + 1]);
            if best.is_none_or(|b| dist < b.0) {
                best = Some((dist, lerp3(b_pts[k], b_pts[k + 1], v), wb[k] / 2.0));
            }
        }
        let Some((dist, b, rb)) = best.filter(|b| b.0 >= 1e-6) else {
            cand.push(None);
            continue;
        };
        let (tx, ty) = (a_pts[i + 1][0] - a_pts[i][0], a_pts[i + 1][1] - a_pts[i][1]);
        let tn = tx.hypot(ty);
        // A finger curled back toward its own base on the screen folds under
        // its knuckle: the line stops there.
        if rn > 1e-6 && tn > 1e-6 && (tx * rx + ty * ry) / (tn * rn) < -0.1 {
            folded = true;
        }
        if folded {
            cand.push(None);
            continue;
        }
        let n = if tn > 1e-6 {
            [-ty / tn, tx / tn]
        } else {
            [(b[0] - a[0]) / dist, (b[1] - a[1]) / dist]
        };
        let side = (b[0] - a[0]) * n[0] + (b[1] - a[1]) * n[1];
        let (ux, uy) = ((b[0] - a[0]) / dist, (b[1] - a[1]) / dist);
        let e = if a[2] >= b[2] {
            [a[0] + ux * ra, a[1] + uy * ra, a[2] + 0.3]
        } else {
            [b[0] - ux * rb, b[1] - uy * rb, b[2] + 0.3]
        };
        let near = dist < (ra + rb) * if fa == 4 { 0.9 } else { 0.97 } && !(fa == 4 && j < 5);
        let skip = [bone(fa, i), bone(fb, 0), bone(fb, 1), bone(fb, 2)];
        *touching = near && !covered(&e, e[2], &s.caps, drawn, &skip);
        cand.push(Some(Near {
            a,
            b,
            ra,
            rb,
            n,
            side,
            a_in_front: a[2] >= b[2],
            along: if tn > 1e-6 { [tx / tn, ty / tn] } else { [0.0, 0.0] },
        }));
    }
    // One side and one finger for the whole line, so it never flips or
    // zigzags: the other finger's side, summed over the points that touch
    // (else all), and the edge of whichever is in front at most of them.
    let live: Vec<&Near> = {
        let touching: Vec<&Near> = cand
            .iter()
            .zip(&touch)
            .filter(|(_, t)| **t)
            .filter_map(|(c, _)| c.as_ref())
            .collect();
        if touching.is_empty() {
            cand.iter().flatten().collect()
        } else {
            touching
        }
    };
    let sgn = if live.iter().map(|c| c.side).sum::<f64>() >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let use_a = live.is_empty() || 2 * live.iter().filter(|c| c.a_in_front).count() >= live.len();
    let mut pts = [[0.0; 2]; SEAM_POINTS];
    let mut last = [a_pts[0][0], a_pts[0][1]];
    for (j, c) in cand.iter().enumerate() {
        if let Some(c) = c {
            let next = if use_a {
                [c.a[0] + c.n[0] * sgn * c.ra, c.a[1] + c.n[1] * sgn * c.ra]
            } else {
                [c.b[0] - c.n[0] * sgn * c.rb, c.b[1] - c.n[1] * sgn * c.rb]
            };
            // Never backwards along the finger: the inside of a tight bend
            // folds a line set off from it back on itself.
            let back = j > 0 && (next[0] - pts[j - 1][0]) * c.along[0] + (next[1] - pts[j - 1][1]) * c.along[1] < 0.0;
            last = if back { pts[j - 1] } else { next };
        }
        pts[j] = last;
    }
    // The longest run of points that touch, gaps of up to two bridged.
    for j in 1..SEAM_POINTS - 1 {
        if !touch[j]
            && touch[j.saturating_sub(2)..j].iter().any(|t| *t)
            && touch[j + 1..(j + 3).min(SEAM_POINTS)].iter().any(|t| *t)
        {
            touch[j] = true;
        }
    }
    let (mut best, mut from) = ((0, 0, 0), None);
    for (j, t) in touch.iter().chain([&false]).enumerate() {
        match (t, from) {
            (true, None) => from = Some(j),
            (false, Some(f)) => {
                if j - f > best.0 {
                    best = (j - f, f, j - 1);
                }
                from = None;
            }
            _ => {}
        }
    }
    let mut cum = [0.0; SEAM_POINTS];
    for j in 1..SEAM_POINTS {
        cum[j] = cum[j - 1] + (pts[j][0] - pts[j - 1][0]).hypot(pts[j][1] - pts[j - 1][1]);
    }
    let total = if cum[SEAM_POINTS - 1] > 0.0 {
        cum[SEAM_POINTS - 1]
    } else {
        1.0
    };
    let (s0, s1) = if best.0 >= 2 {
        (cum[best.1] / total, cum[best.2] / total)
    } else {
        (0.0, 0.0)
    };
    Seam { pts, s0, s1 }
}

/// How far along its first bone the line between a finger and the next begins, of a
/// hand that is seen close; and as far back from the knuckle where they are bent there
/// and we see the back of the hand.
const ROOT: f64 = 0.3;
/// How wide (mm) a gap between two bent neighbours is that is closed, for a hand
/// that is seen close: nothing shows through a closed hand. (Straight ones are
/// apart from where they are.)
const GAP: f64 = 3.0;
/// How wide (mm) a stroke does it, and points of that from the knuckles up.
const WEB: (f64, usize) = (9.0, 5);
/// How wide (mm) what fills a closed hand is, from inside each curled finger to the
/// thumb that lies over them: nor does anything show between those.
const INSIDE: f64 = 30.0;
/// How many polygons all that is, and the corners of each.
const FILLS: usize = 3 * (WEB.1 - 1) + 4;
const CORNERS: usize = 12;
/// How wide (mm) the line is round a hand before its figure's own face, which has the
/// same skin; and the first of the pieces it goes round.
const ROUND: f64 = 2.2;
const FROM: usize = 2;

/// A bone this much `r` round it, half of its corners round each end. (One that has
/// nothing has all of them in one place.)
fn round(c: &Cap, r: f64) -> [[f64; 2]; CORNERS] {
    let way = (c.b[1] - c.a[1]).atan2(c.b[0] - c.a[0]);
    std::array::from_fn(|i| {
        let half = CORNERS / 2;
        let end = if i < half && r > 0.0 { c.b } else { c.a };
        let turn = way + PI * (i / half) as f64 - PI / 2.0 + PI * (i % half) as f64 / (half - 1) as f64;
        [end[0] + r * turn.cos(), end[1] + r * turn.sin()]
    })
}

/// What closes the gaps of a hand that is seen close, under its pieces: those between
/// bent fingers, from their knuckles to where they are apart, and what is inside a
/// closed hand. (One that isn't there has all its corners in one place.)
fn fills(s: &Seen, drawn: &[bool; 24]) -> Vec<[[f64; 2]; CORNERS]> {
    let mut out = Vec::with_capacity(FILLS);
    for f in 0..3 {
        let up = gap(s, drawn, f);
        for k in 1..WEB.1 {
            let (a, b) = (up[k - 1], up[k]);
            let long = (b[0] - a[0]).hypot(b[1] - a[1]);
            let half = if long > 1e-6 { WEB.0 / 2.0 / long } else { 0.0 };
            let out_ = [-(b[1] - a[1]) * half, (b[0] - a[0]) * half];
            let at = |p: [f64; 2], side: f64| [p[0] + side * out_[0], p[1] + side * out_[1]];
            let four = [at(a, -1.0), at(b, -1.0), at(b, 1.0), at(a, 1.0)];
            out.push(std::array::from_fn(|i| four[i * four.len() / CORNERS]));
        }
    }
    // (As long as all of what is round it is drawn: a layer may be over what it holds.)
    let thumb = (8..=11).all(|k| drawn[k]);
    for (f, c) in s.inside.iter().enumerate() {
        let is = thumb && (f == 3 || (0..3).all(|i| drawn[bone(f, i)]));
        out.push(round(c, if is { c.w / 2.0 } else { 0.0 }));
    }
    out
}

/// The middle of the gap between a finger and the next, from their knuckles to where
/// they are apart.
fn gap(s: &Seen, drawn: &[bool; 24], f: usize) -> [[f64; 2]; WEB.1] {
    const LAST: f64 = 2.8;
    let least = s.closes[f];
    let (a_pts, b_pts) = (&s.fingers[f], &s.fingers[f + 1]);
    let half = |f: usize, u: f64| s.caps[bone(f, (u as usize).min(2))].w / 2.0;
    // The middle of the gap beside a place of the first one, and how wide it is.
    let beside = |u: f64| {
        let i = (u as usize).min(2);
        let a = lerp3(a_pts[i], a_pts[i + 1], u - i as f64);
        let (mut dist, mut b, mut rb) = (f64::INFINITY, a, 0.0);
        for k in 0..3 {
            let (d, v) = seg_dist(&a, &b_pts[k], &b_pts[k + 1]);
            if d < dist {
                (dist, b, rb) = (d, lerp3(b_pts[k], b_pts[k + 1], v), half(f + 1, k as f64));
            }
        }
        let ra = half(f, u);
        let way = if dist > 1e-6 {
            (dist + ra - rb) / (2.0 * dist)
        } else {
            0.0
        };
        ([a[0] + (b[0] - a[0]) * way, a[1] + (b[1] - a[1]) * way], dist - ra - rb)
    };
    // (What isn't drawn has none: its layer may be over what the hand holds.)
    let both = |i: usize| drawn[bone(f, i)] && drawn[bone(f + 1, i)];
    let Some(from) = (0..3).find(|i| both(*i)).map(|i| i as f64) else {
        return [[0.0; 2]; WEB.1];
    };
    let (mut to, mut was) = (from, beside(from).1);
    while was <= least && to < LAST && both(to as usize) {
        let next = (to + 0.1).min(LAST);
        let gap = beside(next).1;
        if gap > least {
            to += (next - to) * ((least - was) / (gap - was));
            break;
        }
        (to, was) = (next, gap);
    }
    std::array::from_fn(|k| beside(from + (to - from) * k as f64 / (WEB.1 - 1) as f64).0)
}

/// How much of a nail shows: as it faces the camera, and not behind another
/// piece.
fn nail_shows(s: &Seen, drawn: &[bool; 24], k: usize) -> f64 {
    let nl = &s.nails[k];
    let vis = ((nl.n[2] - 0.15) / 0.35).clamp(0.0, 1.0);
    if vis <= 0.0 {
        return 0.0;
    }
    let q = lerp3(nl.a, nl.b, 0.62);
    let f = if k == 0 { 4 } else { k - 1 };
    if covered(&q, q[2] + nl.w * 0.5, &s.caps, drawn, &[bone(f, 1), bone(f, 2)]) {
        0.0
    } else {
        vis
    }
}

/// The same of a hand that is seen close: one that goes under another finger fades as it
/// does.
fn nail_fades(s: &Seen, drawn: &[bool; 24], k: usize) -> f64 {
    let nl = &s.nails[k];
    let q = lerp3(nl.a, nl.b, 0.62);
    let f = if k == 0 { 4 } else { k - 1 };
    // (How far, mm, it is under what is over it, and that goes on beyond it.)
    let under = (s.caps.iter().enumerate())
        .filter(|(i, _)| drawn[*i] && ![bone(f, 1), bone(f, 2)].contains(i))
        .map(|(_, c)| {
            let (dist, u) = seg_dist(&q, &c.a, &c.b);
            let r = c.w / 2.0;
            let top = c.a[2] + (c.b[2] - c.a[2]) * u + (r * r - dist * dist).max(0.0).sqrt();
            (top - q[2] - nl.w * 0.5).min(r - dist)
        })
        .fold(f64::NEG_INFINITY, f64::max);
    smooth((nl.n[2] - 0.15) / 0.35) * (1.0 - smooth((under + 1.0) / 3.0))
}

// ---------------------------------------------------------------- what moves it

fn ease(u: f64) -> f64 {
    0.5 - 0.5 * (PI * u.clamp(0.0, 1.0)).cos()
}

fn smooth(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// 0..1: how far a finger is pressed at `t` by a strike that bottoms out at
/// `at`.
fn tap(t: f64, at: f64, down: f64, up: f64) -> f64 {
    if at - down <= t && t <= at {
        ease((t - (at - down)) / down.max(1e-6))
    } else if at < t && t <= at + up {
        1.0 - ease((t - at) / up.max(1e-6))
    } else {
        0.0
    }
}

/// A pose a hand comes to: by `at`, from `take` seconds before.
struct PoseItem {
    pose: Pose,
    at: f64,
    take: f64,
}

/// A finger pressed: down to the bottom at `at`, `depth` deep.
struct Tap {
    finger: usize,
    at: f64,
    depth: f64,
    down: f64,
    up: f64,
}

/// The hand goes so that `finger`, pressed, lands on `to` at `at`.
struct Touch {
    finger: usize,
    at: f64,
    to: [f64; 2],
}

/// `finger` bends to put its tip on `to` from `from` until `until`.
struct Reach {
    finger: usize,
    to: Value,
    from: f64,
    until: f64,
    take: f64,
    front: Option<f64>,
    /// Angles it keeps, by their place (thumb: radial palmar toward mcp ip;
    /// finger: mcp pip dip spread).
    pins: Vec<(usize, f64)>,
}

/// A named point of the hand: the one `position` puts, and those things are
/// stuck to (`hand.grip`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Point {
    Wrist,
    Palm,
    Grip,
    /// Between the tips of its thumb and index.
    Pen,
    Tip(usize),
}

/// Its names, as `point` and a snap line's `to` take them.
pub const POINTS: [&str; 9] = [
    "wrist", "palm", "grip", "pen", "thumb", "index", "middle", "ring", "little",
];

impl Point {
    pub(crate) fn named(name: &str) -> Option<Point> {
        match name {
            "wrist" => Some(Point::Wrist),
            "palm" => Some(Point::Palm),
            "grip" => Some(Point::Grip),
            "pen" => Some(Point::Pen),
            o => finger_of(o).map(Point::Tip),
        }
    }
}

/// A finger's own number param: how much further it bends, or all its
/// angles.
struct Own {
    finger: usize,
    value: Value,
}

struct Hand {
    mirror: f64,
    /// px a mm, and mm of forearm: keyed, as the angles are.
    size: Value,
    arm: Value,
    position: Option<Value>,
    point: Point,
    yaw: Value,
    pitch: Value,
    roll: Value,
    wrist: Option<Value>,
    base: Pose,
    poses: Vec<PoseItem>,
    /// How much of a pose there is over those.
    weights: Vec<(Pose, Value)>,
    own: Vec<Own>,
    taps: Vec<Tap>,
    touches: Vec<Touch>,
    arrive: f64,
    reaches: Vec<Reach>,
    drawn: [bool; 24],
    skin: Param,
    nail: Param,
    line: Param,
    tones: Option<Param>,
    tones_in: Option<Param>,
    lit_width: Param,
    shade_width: Param,
    sleeve: Option<Param>,
    cuff: Option<Param>,
    /// The limb its skin is a part of, when that is more than itself.
    limb: Option<String>,
    /// What the arm it is on tells it ([`TOLD`]).
    told: Option<Value>,
    /// Whether it moves, and whether by itself, whatever its arm does.
    moves: bool,
    itself: bool,
}

/// The dark that what is `dim` goes toward (sRGB).
const DARK: [f64; 3] = [28.0 / 255.0, 16.0 / 255.0, 36.0 / 255.0];

/// `color`, `dim` (0..1) of the way to the dark: as under a see-through layer
/// of it.
fn dimmed(color: Param, dim: f64) -> Param {
    if dim <= 0.0 {
        return color;
    }
    let linear = ultrafast_geom::srgb_to_linear;
    let coded = |x: f64| match x <= 0.0031308 {
        true => x * 12.92,
        false => 1.055 * x.powf(1.0 / 2.4) - 0.055,
    };
    let mix = move |c: &[f64]| -> Vec<f64> {
        let one = |(k, v): (usize, &f64)| match DARK.get(k) {
            Some(d) => coded(linear(*v) * (1.0 - dim) + linear(*d) * dim),
            None => *v,
        };
        c.iter().enumerate().map(one).collect()
    };
    match &color {
        Param::Text(s) => match ultrafast_geom::parse_hex(s) {
            Some(c) => {
                let c = mix(&c);
                let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                Param::Text(format!(
                    "#{:02x}{:02x}{:02x}{:02x}",
                    byte(c[0]),
                    byte(c[1]),
                    byte(c[2]),
                    byte(c[3])
                ))
            }
            None => color,
        },
        _ => {
            let black = vec![0.0; color.eval(0.0).map_or(4, |v| v.len())];
            let from = Value::of_param(Some(color), &black);
            let [out] = worked(&[&from.clone()], false, [black.len()], move |t| mix(&from.at(t)));
            out
        }
    }
}

fn text<'a>(params: &'a BTreeMap<String, Param>, name: &str) -> Option<&'a str> {
    match params.get(name) {
        Some(Param::Text(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn number(params: &BTreeMap<String, Param>, name: &str) -> Option<f64> {
    params
        .get(name)
        .and_then(|p| p.eval(0.0))
        .and_then(|v| v.first().copied())
}

fn finger_named(name: &str, what: &str) -> Result<usize, String> {
    finger_of(name).ok_or_else(|| format!("{what}: `{name}` is not a finger (thumb, index, middle, ring, little)"))
}

/// A named pose with its fingers' params (`index`: four angles, or a number
/// that bends it further), its thumb solved onto its finger when it closes
/// on one and isn't given (across them all, [`ACROSS`], when it is seen close).
fn made_pose(name: &str, over: &BTreeMap<String, Param>, young: f64, folds: bool) -> Result<Pose, String> {
    let names = || pose_names().collect::<Vec<_>>().join(", ");
    let (mut p, on) = Pose::named(name).ok_or_else(|| format!("`{name}` is not a pose ({})", names()))?;
    (p.young, p.folds) = (young, folds);
    let mut thumb_given = false;
    for (f, fname) in FINGERS.iter().chain(&["thumb"]).enumerate() {
        let Some(v) = over.get(*fname).and_then(|p| p.eval(0.0)) else {
            continue;
        };
        thumb_given |= f == 4;
        match (v.len(), f) {
            (1, _) => p.bent(f, v[0]),
            (5, 4) => p.thumb.copy_from_slice(&v[..5]),
            (4, f) if f < 4 => p.fingers[f].copy_from_slice(&v[..4]),
            _ => {
                return Err(format!(
                    "`{fname}`: one number (how much further it bends) or its {} angles",
                    if f == 4 { 5 } else { 4 }
                ));
            }
        }
    }
    let across = ACROSS.iter().find(|a| folds && a.0 == name);
    match (across, on) {
        _ if thumb_given => {}
        (Some(a), _) => p.thumb = a.1,
        (None, Some(on)) => p.thumb_onto(on),
        (None, None) => {}
    }
    Ok(p)
}

/// The thumb of a closed hand that is seen close: across its fingers or against their
/// tips with its nail out, where the others' lies along the index.
const ACROSS: [(&str, [f64; 5]); 6] = [
    ("point", [28., 56., -36., 28., 73.]),
    ("press", [28., 56., -36., 28., 73.]),
    ("grip", [6., 54., -60., 18., 30.]),
    ("fist", [28., 56., -36., 28., 73.]),
    ("pinch", [26., 61., -51., 31., 32.]),
    ("write", [28., 61., -60., 23., 30.]),
];

fn time(item: &Item, name: &str, what: &str) -> Result<f64, String> {
    number(&item.params, name).ok_or_else(|| format!("{what} needs `{name}`: s"))
}

fn point2(item: &Item, what: &str) -> Result<[f64; 2], String> {
    match item.params.get("to").and_then(|p| p.eval(0.0)) {
        Some(v) if v.len() >= 2 => Ok([v[0], v[1]]),
        _ => Err(format!("{what} needs `to`: [x, y] px")),
    }
}

impl Hand {
    fn of(n: &Node) -> Result<Hand, String> {
        let p = &n.params;
        let mirror = match text(p, "side").unwrap_or("right") {
            "right" => 1.0,
            "left" => -1.0,
            o => return Err(format!("`side`: `{o}` is not right or left")),
        };
        let o = text(p, "point").unwrap_or("wrist");
        let point = Point::named(o).ok_or_else(|| {
            format!("`point`: `{o}` is not wrist, palm, grip, pen or a finger (thumb, index, middle, ring, little)")
        })?;
        let young = match p.get("young") {
            Some(v) if v.is_animated() => return Err("`young` is a number: a hand has one age".into()),
            _ => number(p, "young").unwrap_or(0.0).clamp(0.0, 1.0),
        };
        let folds = match p.get("folds") {
            Some(v) if v.is_animated() => return Err("`folds` is true or false: a hand is drawn one way".into()),
            Some(Param::Bool(b)) => *b,
            _ => number(p, "folds").unwrap_or(0.0) > 0.5,
        };
        let base = made_pose(text(p, "pose").unwrap_or("rest"), &BTreeMap::new(), young, folds)?;
        let weights = (p.iter().filter_map(|(k, v)| Some((k.strip_prefix("pose_")?, v))))
            .map(|(name, v)| {
                let pose =
                    made_pose(name, &BTreeMap::new(), young, folds).map_err(|e| format!("`pose_{name}`: {e}"))?;
                Ok((pose, Value::of_param(Some(v.clone()), &[0.0])))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let own: Vec<Own> = FINGERS
            .iter()
            .chain(&["thumb"])
            .enumerate()
            .filter_map(|(finger, name)| {
                p.get(*name).map(|v| Own {
                    finger,
                    value: Value::of_param(Some(v.clone()), &[0.0]),
                })
            })
            .collect();
        for o in &own {
            let len = o.value.at(0.0).len();
            let ok = len == 1 || len == if o.finger == 4 { 5 } else { 4 };
            if !ok {
                return Err(format!(
                    "`{}`: one number (how much further it bends) or its {} angles",
                    if o.finger == 4 { "thumb" } else { FINGERS[o.finger] },
                    if o.finger == 4 { 5 } else { 4 }
                ));
            }
        }
        let mut drawn = [true; 24];
        let in_front: Vec<usize> = text(p, "in_front")
            .unwrap_or("thumb_1 thumb_2")
            .split([' ', ','])
            .filter(|s| !s.is_empty())
            .map(|s| {
                let hit: Vec<usize> = (0..24)
                    .filter(|k| PIECES[*k] == s || PIECES[*k].starts_with(&format!("{s}_")))
                    .collect();
                if hit.is_empty() {
                    Err(format!(
                        "`in_front`: `{s}` is no piece of a hand ({})",
                        PIECES.join(" ")
                    ))
                } else {
                    Ok(hit)
                }
            })
            .collect::<Result<Vec<_>, _>>()?
            .concat();
        match text(p, "layer").unwrap_or("all") {
            "all" => {}
            "behind" => in_front.iter().for_each(|k| drawn[*k] = false),
            "in_front" => (0..24).filter(|k| !in_front.contains(k)).for_each(|k| drawn[k] = false),
            o => return Err(format!("`layer`: `{o}` is not all, behind or in_front")),
        }
        let dim = number(p, "dim").unwrap_or(0.0).clamp(0.0, 1.0);
        let color = |name: &str, usual: &str| {
            let own = p.get(name).cloned();
            dimmed(own.unwrap_or(Param::Text(usual.into())), dim)
        };
        let mut hand = Hand {
            mirror,
            size: Value::of(n, "size", &[2.0]),
            arm: Value::of(n, "arm", &[FOREARM]),
            position: p.get("position").map(|v| Value::of_param(Some(v.clone()), &[0.0, 0.0])),
            point,
            yaw: Value::of(n, "yaw", &[0.0]),
            pitch: Value::of(n, "pitch", &[0.0]),
            roll: Value::of(n, "roll", &[0.0]),
            wrist: p.get("wrist").map(|v| Value::of_param(Some(v.clone()), &[0.0, 0.0])),
            base,
            poses: Vec::new(),
            weights,
            own,
            taps: Vec::new(),
            touches: Vec::new(),
            arrive: number(p, "arrive").unwrap_or(0.35).max(0.0),
            reaches: Vec::new(),
            drawn,
            skin: color("skin", "#d09a78"),
            nail: color("nail", "#f1c9b8"),
            line: color("line", "#6e3a30"),
            tones: p.get("tones").cloned(),
            tones_in: p.get("tones_in").cloned(),
            lit_width: p.get("lit_width").cloned().unwrap_or(Param::Number(2.5)),
            shade_width: p.get("shade_width").cloned().unwrap_or(Param::Number(5.0)),
            sleeve: p.get("sleeve").cloned(),
            cuff: p.get("cuff").cloned(),
            limb: text(p, "limb").filter(|s| !s.is_empty()).map(str::to_string),
            told: (p.get(TOLD)).map(|v| Value::of_param(Some(v.clone()), &[0.0, 1.0, 0.0, 0.0, 0.0])),
            moves: false,
            itself: false,
        };
        for (k, item) in n.items.iter().enumerate() {
            let what = format!("item {}", item.name(k));
            let kinds: Vec<&str> = ["pose", "tap", "touch", "reach"]
                .into_iter()
                .filter(|w| item.params.contains_key(*w))
                .collect();
            match kinds.as_slice() {
                ["pose"] => {
                    let name = text(&item.params, "pose").ok_or_else(|| format!("{what}: `pose` is a pose's name"))?;
                    hand.poses.push(PoseItem {
                        pose: made_pose(name, &item.params, young, folds).map_err(|e| format!("{what}: {e}"))?,
                        at: time(item, "at", &what)?,
                        take: number(&item.params, "take").unwrap_or(0.25).max(0.0),
                    });
                }
                ["tap"] => {
                    let finger = finger_named(text(&item.params, "tap").unwrap_or(""), &what)?;
                    hand.taps.push(Tap {
                        finger,
                        at: time(item, "at", &what)?,
                        depth: number(&item.params, "depth").unwrap_or(1.0),
                        down: number(&item.params, "down").unwrap_or(DOWN).max(0.01),
                        up: number(&item.params, "up").unwrap_or(UP).max(0.01),
                    });
                }
                ["touch"] => {
                    let finger = finger_named(text(&item.params, "touch").unwrap_or(""), &what)?;
                    let at = time(item, "at", &what)?;
                    hand.touches.push(Touch {
                        finger,
                        at,
                        to: point2(item, &what)?,
                    });
                    hand.taps.push(Tap {
                        finger,
                        at,
                        depth: number(&item.params, "depth").unwrap_or(1.0),
                        down: number(&item.params, "down").unwrap_or(DOWN).max(0.01),
                        up: number(&item.params, "up").unwrap_or(UP).max(0.01),
                    });
                }
                ["reach"] => {
                    let finger = finger_named(text(&item.params, "reach").unwrap_or(""), &what)?;
                    point2(item, &what)?;
                    let order: &[&str] = if finger == 4 {
                        &["radial", "palmar", "toward", "mcp", "ip"]
                    } else {
                        &["mcp", "pip", "dip", "spread"]
                    };
                    let pins = order
                        .iter()
                        .enumerate()
                        .filter_map(|(i, nm)| number(&item.params, nm).map(|v| (i, v)))
                        .collect();
                    hand.reaches.push(Reach {
                        finger,
                        to: Value::of_param(item.params.get("to").cloned(), &[0.0, 0.0]),
                        // From its first moment or before, it is on its point
                        // from the start: there is nothing for it to come from.
                        from: number(&item.params, "from")
                            .filter(|from| *from > 0.0)
                            .unwrap_or(f64::NEG_INFINITY),
                        until: number(&item.params, "until").unwrap_or(f64::INFINITY),
                        take: number(&item.params, "take").unwrap_or(0.2).max(0.0),
                        front: number(&item.params, "front"),
                        pins,
                    });
                }
                [] => return Err(format!("{what}: say what it does: `pose`, `tap`, `touch` or `reach`")),
                more => {
                    return Err(format!(
                        "{what}: one of `pose`, `tap`, `touch` or `reach`, not {}",
                        more.join(" and ")
                    ));
                }
            }
        }
        hand.poses.sort_by(|a, b| a.at.total_cmp(&b.at));
        hand.touches.sort_by(|a, b| a.at.total_cmp(&b.at));
        let values = [&hand.yaw, &hand.pitch, &hand.roll, &hand.size, &hand.arm];
        hand.itself = !n.items.is_empty()
            || values.iter().any(|v| v.animated())
            || hand.position.as_ref().is_some_and(Value::animated)
            || hand.wrist.as_ref().is_some_and(Value::animated)
            || hand.weights.iter().any(|w| w.1.animated())
            || hand.own.iter().any(|o| o.value.animated());
        hand.moves = hand.itself || hand.told.as_ref().is_some_and(Value::animated);
        Ok(hand)
    }

    /// Its fingers give as it is behind its arm: they bend as it is held back on
    /// the side of its palm, open as it is on its back's, and go to its side with
    /// it, the little one most. One that is closed hardly does.
    fn gives(&self, p: &mut Pose, [x, y]: [f64; 2], r: &[V3; 3]) {
        const BENDS: f64 = 2.2;
        const OPENS: f64 = 1.0;
        const ASIDE: f64 = 1.2;
        const EACH: [f64; 5] = [0.8, 0.95, 1.1, 1.25, 0.6];
        let on = |c: V3| c[0] * x + c[1] * y;
        let bends = -BENDS * on(r[2]) - OPENS * on(r[0]);
        let aside = ASIDE * on(r[1]) * self.mirror;
        for (f, each) in EACH.into_iter().enumerate() {
            let closed = match f {
                4 => p.thumb[3] + p.thumb[4],
                f => p.fingers[f][0] + p.fingers[f][1],
            };
            let gives = each * (1.0 - smooth((closed - 60.0) / 70.0));
            p.bent(f, bends * gives);
            if let Some(a) = p.fingers.get_mut(f) {
                a[0] = a[0].max(-14.0);
                a[1] = a[1].max(-4.0);
                a[2] = a[2].max(-4.0);
                a[3] += aside * gives;
            }
        }
    }

    /// Its pose at `t` before its fingers tap: the poses it goes through, its
    /// fingers' own params and its wrist.
    fn posed(&self, t: f64) -> Pose {
        let mut p = self.base;
        for item in &self.poses {
            if t >= item.at {
                p = item.pose;
            } else {
                if item.take > 0.0 && t > item.at - item.take {
                    p = p.mix(&item.pose, ease((t - (item.at - item.take)) / item.take));
                }
                break;
            }
        }
        // (Several share the hand; what is left is as it was.)
        let much: Vec<f64> = self.weights.iter().map(|w| w.1.num(t).clamp(0.0, 1.0)).collect();
        let all: f64 = much.iter().sum();
        let mut has = (1.0 - all).max(0.0);
        for ((pose, _), much) in self.weights.iter().zip(&much).filter(|w| *w.1 > 0.0) {
            let share = much / all.max(1.0);
            has += share;
            p = p.mix(pose, share / has);
        }
        for o in &self.own {
            let v = o.value.at(t);
            match (v.len(), o.finger) {
                (1, f) => p.bent(f, v[0]),
                (5, 4) => p.thumb.copy_from_slice(&v[..5]),
                (4, f) if f < 4 => p.fingers[f].copy_from_slice(&v[..4]),
                _ => {}
            }
        }
        if let Some(w) = &self.wrist {
            let v = w.at(t);
            p.wrist = [v[0], v[1]];
        }
        p
    }

    /// Its pose at `t` with its fingers pressed.
    fn tapped(&self, t: f64) -> Pose {
        let mut p = self.posed(t);
        for k in &self.taps {
            let v = tap(t, k.at, k.down, k.up) * k.depth;
            if v != 0.0 {
                p.bent(k.finger, v);
            }
        }
        p
    }

    fn turn(&self, t: f64) -> [V3; 3] {
        turned(self.yaw.num(t), self.pitch.num(t), self.roll.num(t))
    }

    /// px a mm at `t`.
    fn size(&self, t: f64) -> f64 {
        self.size.num(t).max(1e-3)
    }

    /// mm of forearm at `t`.
    fn arm(&self, t: f64) -> f64 {
        self.arm.num(t).max(0.0)
    }

    /// A point of the posed hand at `t` from its wrist, screen px.
    fn point_at(&self, t: f64, p: &Pose, r: &[V3; 3], point: Point) -> [f64; 2] {
        let s = seen(p, self.arm(t), self.mirror, r);
        let v = match point {
            Point::Wrist => [0.0, 0.0],
            Point::Palm => {
                let c = s.caps[piece("meta_middle")];
                [(c.a[0] + c.b[0]) / 2.0, (c.a[1] + c.b[1]) / 2.0]
            }
            Point::Grip => {
                let g = |i: usize| (s.fingers[0][1][i] + s.fingers[1][2][i] + s.fingers[4][2][i]) / 3.0;
                [g(0), g(1)]
            }
            Point::Pen => {
                let g = |i: usize| (s.fingers[0][3][i] + s.fingers[4][3][i]) / 2.0;
                [g(0), g(1)]
            }
            Point::Tip(f) => [s.fingers[f][3][0], s.fingers[f][3][1]],
        };
        let size = self.size(t);
        [v[0] * size, v[1] * size]
    }

    /// Where its wrist is at `t`, by `position` alone.
    fn placed(&self, t: f64) -> [f64; 2] {
        let at = self.position.as_ref().map_or([0.0, 0.0], |v| {
            let v = v.at(t);
            [v[0], v[1]]
        });
        if self.point == Point::Wrist {
            return at;
        }
        let off = self.point_at(t, &self.posed(t), &self.turn(t), self.point);
        [at[0] - off[0], at[1] - off[1]]
    }

    /// How far each touch moves the wrist from where `position` has it.
    fn touch_offsets(&self) -> Vec<[f64; 2]> {
        self.touches
            .iter()
            .map(|k| {
                let tip = self.point_at(k.at, &self.tapped(k.at), &self.turn(k.at), Point::Tip(k.finger));
                let w = self.placed(k.at);
                [k.to[0] - tip[0] - w[0], k.to[1] - tip[1] - w[1]]
            })
            .collect()
    }

    /// Where its wrist is at `t`: where `position` has it, moved by the
    /// touches: it is in place for each a little before it presses, goes from
    /// one to the next between them, and stays after the last.
    fn wrist_at(&self, t: f64, offsets: &[[f64; 2]]) -> [f64; 2] {
        let w = self.placed(t);
        let Some(first) = self.touches.first() else {
            return w;
        };
        let mix = |a: [f64; 2], b: [f64; 2], u: f64| [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
        let off = if t <= first.at - DOWN {
            // It comes from where `position` has it; with none, it is there.
            match self.position {
                Some(_) if self.arrive > 0.0 => mix(
                    [0.0, 0.0],
                    offsets[0],
                    ease((t - (first.at - DOWN - self.arrive)) / self.arrive),
                ),
                _ => offsets[0],
            }
        } else {
            let i = self.touches.iter().rposition(|k| k.at - DOWN <= t).unwrap_or(0);
            match self.touches.get(i + 1) {
                None => offsets[i],
                Some(next) => {
                    let gap = next.at - self.touches[i].at;
                    let (t0, t1) = (self.touches[i].at + UP.min(gap * 0.3), next.at - DOWN.min(gap * 0.3));
                    let u = if t1 > t0 {
                        (t - t0) / (t1 - t0)
                    } else {
                        f64::from(t >= t0)
                    };
                    mix(offsets[i], offsets[i + 1], ease(u))
                }
            }
        };
        [w[0] + off[0], w[1] + off[1]]
    }

    /// The pose at `t` with a finger bent onto each point it reaches for
    /// (from the wrist at `wrist`).
    fn reached(&self, t: f64, mut p: Pose, wrist: [f64; 2], r: &[V3; 3]) -> Pose {
        for k in &self.reaches {
            let w = if t < k.from || t > k.until {
                0.0
            } else if k.take > 0.0 {
                ease((t - k.from) / k.take).min(ease((k.until - t) / k.take))
            } else {
                1.0
            };
            if w <= 0.0 {
                continue;
            }
            let to = k.to.at(t);
            let size = self.size(t);
            let target = [(to[0] - wrist[0]) / size, (to[1] - wrist[1]) / size];
            let solved = self.solve(&p, r, k, target);
            p = p.mix(&solved, w);
        }
        p
    }

    /// `p` with `k`'s finger bent so its tip lands on `target` (screen mm
    /// from the wrist): a small search near its own angles.
    fn solve(&self, p: &Pose, r: &[V3; 3], k: &Reach, target: [f64; 2]) -> Pose {
        let thumb = k.finger == 4;
        let mut limits: Vec<(f64, f64)> = if thumb {
            vec![(-10.0, 85.0), (0.0, 85.0), (0.0, 100.0), (-10.0, 75.0), (-15.0, 85.0)]
        } else {
            vec![(-15.0, 95.0), (-5.0, 110.0), (-5.0, 80.0), (-1.0, 1.0)]
        };
        for (i, v) in &k.pins {
            limits[*i] = (*v, *v);
        }
        let get = |q: &Pose| -> Vec<f64> {
            if thumb {
                q.thumb.to_vec()
            } else {
                q.fingers[k.finger].to_vec()
            }
        };
        let set = |q: &mut Pose, v: &[f64]| {
            if thumb {
                q.thumb.copy_from_slice(v);
            } else {
                q.fingers[k.finger].copy_from_slice(v);
            }
        };
        let base = get(p);
        let mut cur: Vec<f64> = base
            .iter()
            .zip(&limits)
            .map(|(x, (lo, hi))| x.clamp(*lo, *hi))
            .collect();
        let mut q = *p;
        let mut cost = |v: &[f64]| {
            set(&mut q, v);
            let tip = tip_seen(&q, k.finger, self.mirror, r);
            let mut e = (tip[0] - target[0]).hypot(tip[1] - target[1]);
            if let Some(front) = k.front
                && tip[2] < front
            {
                e += (front - tip[2]) * 2.0;
            }
            let reg: f64 = v
                .iter()
                .zip(&base)
                .enumerate()
                .map(|(i, (x, y))| ((x - y) / if i < 3 { 40.0 } else { 1.5 }).powi(2) * 0.5)
                .sum();
            e + reg
        };
        let mut best = cost(&cur);
        let angles = if thumb { 5 } else { 3 };
        let mut step = 10.0;
        while step > 0.3 {
            let mut moved = false;
            for i in 0..cur.len() {
                for sgn in [1.0, -1.0] {
                    let mut v = cur.clone();
                    v[i] = (v[i] + sgn * if i < angles { step } else { step / 20.0 }).clamp(limits[i].0, limits[i].1);
                    let c = cost(&v);
                    if c < best {
                        (best, cur, moved) = (c, v, true);
                    }
                }
            }
            if !moved {
                step *= 0.5;
            }
        }
        let mut out = *p;
        set(&mut out, &cur);
        out
    }

    /// The hand at `t`: how it is seen, and where its wrist is (px). `told`: by
    /// the arm it is on.
    fn at(&self, t: f64, offsets: &[[f64; 2]], told: Option<[f64; PER_HAND]>) -> (Seen, [f64; 2]) {
        let r = self.turn(t);
        let wrist = self.wrist_at(t, offsets);
        let mut p = self.reached(t, self.tapped(t), wrist, &r);
        if let Some([_, _, x, y, _]) = told.filter(|_| self.reaches.is_empty() && self.touches.is_empty()) {
            self.gives(&mut p, [x, y], &r);
        }
        let mut s = seen(&p, self.arm(t), self.mirror, &r);
        if let Some([turn, long, ..]) = told {
            s.goes_on(turn, long);
        }
        (s, wrist)
    }

    /// Everything its nodes read at `t`, in the order [`Hand::nodes`] lays
    /// them out.
    fn numbers(&self, t: f64, offsets: &[[f64; 2]]) -> Vec<f64> {
        // The moments around this one steady the seams. (What its arm tells it is
        // asked for once: one that only that moves has none around this. The lines of
        // one that is seen close are steady by themselves.)
        let told = self.told.as_ref().map(|v| {
            let v = v.at(t);
            std::array::from_fn(|k| v[k])
        });
        let folds = self.base.folds;
        let around = if folds || told.is_some() && !self.itself { 0 } else { 7 };
        let near: Vec<(Seen, [f64; 2])> = (-around..=around)
            .map(|k| self.at(t + f64::from(k) * STEP, offsets, told))
            .collect();
        let (s, wrist) = &near[around as usize];
        let (s, wrist) = (s, *wrist);
        let sz = self.size(t);
        let px = |v: &[f64]| [wrist[0] + v[0] * sz, wrist[1] + v[1] * sz];
        let mut out = Vec::with_capacity(OUT);
        for c in &s.caps {
            out.extend(px(&c.a));
            out.extend(px(&c.b));
        }
        // Seams, steadied: shown where most of the moments near each show
        // it, its ends the middle of theirs.
        for (fa, fb) in SEAMS.into_iter().filter(|_| !folds) {
            let raw: Vec<Seam> = near.iter().map(|(s, _)| seam(s, &self.drawn, fa, fb)).collect();
            let (s0, s1, shown) = steady(&raw);
            let pts = &raw[around as usize].pts;
            for p in pts {
                out.extend(px(p));
            }
            out.extend([s0, s1, 0.62 * shown]);
        }
        for k in 0..5 {
            let nl = &s.nails[k];
            let off = [nl.n[0] * nl.w * 0.32, nl.n[1] * nl.w * 0.32];
            let at = |u: f64| {
                let v = lerp3(nl.a, nl.b, u);
                px(&[v[0] + off[0], v[1] + off[1]])
            };
            out.extend(at(0.42));
            out.extend(at(0.86));
            let shows = if folds { nail_fades } else { nail_shows };
            out.push(0.8 * shows(s, &self.drawn, k));
        }
        // The sleeve: its wrist, the way the forearm runs on the screen, and
        // how much of its length shows.
        let fa = s.forearm;
        out.extend(wrist);
        out.push((-fa[1]).atan2(-fa[0]).to_degrees());
        out.extend([sz * fa[0].hypot(fa[1]).max(0.15), sz * self.mirror]);
        if folds {
            out.extend(fills(s, &self.drawn).iter().flatten().flat_map(|p| px(p)));
            out.extend(lines::lines(s, &self.drawn).iter().flatten().flat_map(|p| px(p)));
        }
        if self.set_off() {
            let much = told.map_or(0.0, |t| t[PER_HAND - 1]);
            let r = |c: &Cap| if much > 0.0 { c.w / 2.0 + ROUND } else { 0.0 };
            out.extend(s.caps[FROM..].iter().flat_map(|c| round(c, r(c))).flat_map(|p| px(&p)));
            out.push(much);
        }
        out
    }

    /// Whether it has a line round it while it is before its figure's face: one that is
    /// seen close, and all of it. (A layer of it may be over the rest.)
    fn set_off(&self) -> bool {
        self.base.folds && self.told.is_some() && self.drawn.iter().all(|d| *d)
    }

    /// Where `point` is at `t` as it is drawn (px), and the way it faces
    /// (degrees, clockwise from right): the wrist and palm along the middle
    /// finger's bone in the palm, the grip across the fist out of its thumb's
    /// side (as a marker held in it), a pen from the index's knuckle to its
    /// tip, a fingertip the way its finger points.
    /// The grip is the pose's, as `point` puts it: what the hand holds stays
    /// in it while its fingers tap and reach.
    fn point_way(&self, t: f64, offsets: &[[f64; 2]], point: Point) -> ([f64; 2], f64) {
        let r = self.turn(t);
        let wrist = self.wrist_at(t, offsets);
        let p = match point {
            Point::Grip => self.posed(t),
            _ => self.reached(t, self.tapped(t), wrist, &r),
        };
        let off = self.point_at(t, &p, &r, point);
        let s = seen(&p, self.arm(t), self.mirror, &r);
        let (a, b) = match point {
            Point::Wrist | Point::Palm => {
                let c = s.caps[piece("meta_middle")];
                (c.a, c.b)
            }
            Point::Grip => (s.fingers[3][0], s.fingers[0][0]),
            // (A pen lies on the index's knuckle.)
            Point::Pen => (s.fingers[0][0], lerp3(s.fingers[0][3], s.fingers[4][3], 0.5)),
            Point::Tip(f) => (s.fingers[f][2], s.fingers[f][3]),
        };
        let way = (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees();
        ([wrist[0] + off[0], wrist[1] + off[1]], way)
    }

    fn nodes(self, id: &str, n: &Node) -> Nodes {
        let offsets = self.touch_offsets();
        let folds = self.base.folds;
        let seams = if folds { 0 } else { SEAMS.len() };
        let mut lens = vec![4; 24];
        lens.extend([SEAM_POINTS * 2, 1, 1, 1].repeat(seams));
        lens.extend([4, 1].repeat(5));
        lens.extend([2, 1, 2]);
        if folds {
            lens.extend([FILLS * CORNERS * 2, lines::MOST * lines::EACH]);
        }
        let set_off = self.set_off();
        if set_off {
            lens.extend([(PIECES.len() - FROM) * CORNERS * 2, 1]);
        }
        let (moves, drawn) = (self.moves, self.drawn);
        let hand = std::sync::Arc::new(self);
        let params = {
            let hand = hand.clone();
            worked_all(&[], moves, &lens, move |t| hand.numbers(t, &offsets))
        };
        let mut params = params.into_iter();
        let mut next = || params.next().unwrap_or(Param::Number(0.0));
        let mut out = Nodes::new();
        let mut layers: Vec<NodeId> = Vec::new();
        let clocked = |mut x: Node| {
            x.timing = clock(n);
            x
        };
        let path = |kind: &str, points: Param, extra: Vec<(&str, Param)>| {
            let mut x = Node {
                op: "path".into(),
                params: [
                    ("kind".to_string(), Param::Text(kind.into())),
                    ("points".to_string(), points),
                ]
                .into(),
                ..Default::default()
            };
            x.params.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
            clocked(x)
        };
        // (Paths are one limb where their ids have the same part before the
        // last `/`: joined to a drawn arm, its pieces are beside that.)
        let (limb, join) = match &hand.limb {
            Some(limb) => (limb.clone(), "__"),
            None => (format!("{id}/skin"), "/"),
        };
        let limb = Param::Text(limb);
        let copy_of = n.params.get(COPY_OF);
        let key_of = |name: &str| format!("{id}{join}{name}");
        let caps = bones(&hand.base, FOREARM).caps;
        let nail_w = [4, 0, 1, 2, 3].map(|f| caps[bone(f, 2)].w);
        // The widths of its lines (mm): the pieces', the seams', the nails'.
        // As wide as the hand is large, when its size is keyed too.
        let widths: Vec<f64> = (caps.iter().map(|c| c.w))
            .chain([1.5].repeat(seams))
            .chain(nail_w.iter().map(|w| w * 0.56))
            .collect();
        let strokes = if hand.size.animated() {
            let hand = hand.clone();
            let lens = vec![1; widths.len()];
            worked_all(&[], true, &lens, move |t| {
                let size = hand.size(t);
                widths.iter().map(|w| w * size).collect()
            })
        } else {
            let size = hand.size(0.0);
            widths.iter().map(|w| Param::Number(w * size)).collect()
        };
        let mut strokes = strokes.into_iter();
        let mut stroke = || strokes.next().unwrap_or(Param::Number(0.0));
        let skin = |line: Vec<(&'static str, Param)>| {
            let mut extra = line;
            extra.extend([
                ("color", hand.skin.clone()),
                ("limb", limb.clone()),
                ("lit_width", hand.lit_width.clone()),
                ("shade_width", hand.shade_width.clone()),
            ]);
            for (k, v) in [("tones", &hand.tones), ("tones_in", &hand.tones_in)] {
                extra.extend(v.clone().map(|v| (k, v)));
            }
            extra.extend(copy_of.cloned().map(|v| (COPY_OF, v)));
            extra
        };
        for (k, name) in PIECES.iter().enumerate() {
            let (points, stroke) = (next(), stroke());
            if !drawn[k] {
                continue;
            }
            let key = key_of(name);
            let round = |k| (k, Param::Text("round".into()));
            let line = vec![("stroke", stroke), round("cap"), round("join")];
            out.insert(key.clone(), path("line", points, skin(line)));
            layers.push(key);
        }
        for (fa, fb) in SEAMS.into_iter().take(seams) {
            let (points, s0, s1, op, stroke) = (next(), next(), next(), next(), stroke());
            let fname = |f: usize| if f == 4 { "thumb" } else { FINGERS[f] };
            if !drawn[bone(fa, 2)] || !drawn[bone(fb, 2)] {
                continue;
            }
            let key = key_of(&format!("seam_{}_{}", fname(fa), fname(fb)));
            let extra = vec![
                ("color", hand.line.clone()),
                ("stroke", stroke),
                ("cap", Param::Text("round".into())),
                ("join", Param::Text("round".into())),
                ("toon", Param::Bool(false)),
                ("trim_start", s0),
                ("trim_end", s1),
                ("opacity", op),
            ];
            out.insert(key.clone(), path("polyline", points, extra));
            layers.push(key);
        }
        for k in 0..nail_w.len() {
            let (points, op, stroke) = (next(), next(), stroke());
            let f = if k == 0 { 4 } else { k - 1 };
            if !drawn[bone(f, 2)] {
                continue;
            }
            let key = key_of(&format!("nail_{}", if f == 4 { "thumb" } else { FINGERS[f] }));
            let extra = vec![
                ("color", hand.nail.clone()),
                ("stroke", stroke),
                ("cap", Param::Text("round".into())),
                ("toon", Param::Bool(false)),
                ("opacity", op),
            ];
            out.insert(key.clone(), path("line", points, extra));
            layers.push(key);
        }
        let (position, rotation, scale) = (next(), next(), next());
        // Seen close: what closes its gaps, under its pieces, and its lines, over them
        // and under its nails.
        if folds {
            let apart = |corners: usize| (geom::APART, Param::Number(corners as f64));
            let over = layers
                .iter()
                .take_while(|l| PIECES.iter().any(|p| **l == key_of(p)))
                .count();
            let (gaps, points) = (next(), next());
            if (3..24).any(|k| drawn[k]) {
                let key = key_of("lines");
                let extra = vec![
                    ("color", hand.line.clone()),
                    ("toon", Param::Bool(false)),
                    ("opacity", Param::Number(0.9)),
                    apart(lines::EACH / 2),
                ];
                out.insert(key.clone(), path("polygon_points", points, extra));
                layers.insert(over, key);
            }
            if (0..3).any(|f| (0..3).any(|i| drawn[bone(f, i)] && drawn[bone(f + 1, i)])) {
                let key = key_of("fills");
                out.insert(key.clone(), path("polygon_points", gaps, skin(vec![apart(CORNERS)])));
                layers.insert(0, key);
            }
            if set_off {
                let (points, much) = (next(), next());
                let key = key_of("round");
                let extra = vec![
                    ("color", hand.line.clone()),
                    ("toon", Param::Bool(false)),
                    ("opacity", much),
                    apart(CORNERS),
                ];
                out.insert(key.clone(), path("polygon_points", points, extra));
                layers.insert(0, key);
            }
        }

        // What rides the forearm: its own sleeve, and one given.
        let mut riding: Vec<NodeId> = Vec::new();
        if let Some(color) = &hand.sleeve
            && drawn[0]
        {
            let key = key_of("sleeve_cloth");
            let x0 = -14.0;
            // On past the elbow and out of the frame, as an arm goes.
            let cloth_d = |arm: f64| {
                let elbow = -arm.max(40.0);
                let l = elbow - 600.0;
                format!(
                    "M{x0} -31C{a:.1} -33 {b:.1} -44 {elbow:.1} -46L{l:.1} -50L{l:.1} 50L{elbow:.1} 46C{b:.1} 44 {a:.1} 33 {x0} 31Z",
                    a = x0 + (elbow - x0) * 0.4,
                    b = x0 + (elbow - x0) * 0.7,
                )
            };
            let mut cloth = Node {
                op: "path".into(),
                ..Default::default()
            };
            if hand.arm.animated() {
                // Its elbow goes where the keys put the forearm's: the two
                // sleeves are drawn alike, so the morph between the shortest
                // and the longest moves it along the arm.
                let hand = hand.clone();
                let [morph] = worked(&[], true, [1], move |t| {
                    vec![(hand.arm(t).max(40.0) - 40.0) / (SLEEVE_ARM - 40.0)]
                });
                cloth.params.extend([
                    ("d".to_string(), Param::Text(cloth_d(40.0))),
                    ("to".to_string(), Param::Text(cloth_d(SLEEVE_ARM))),
                    ("morph".to_string(), morph),
                ]);
            } else {
                cloth
                    .params
                    .insert("d".to_string(), Param::Text(cloth_d(hand.arm(0.0))));
            }
            cloth.params.extend([
                ("color".to_string(), color.clone()),
                ("texture".to_string(), Param::Text("weave".into())),
                ("texture_amount".to_string(), Param::Number(0.22)),
                ("lit_width".to_string(), Param::Number(1.5)),
                ("shade_width".to_string(), Param::Number(4.0)),
            ]);
            out.insert(key.clone(), clocked(cloth));
            riding.push(key);
            if let Some(cuff) = &hand.cuff {
                let key = key_of("sleeve_cuff");
                let mut band = Node {
                    op: "path".into(),
                    ..Default::default()
                };
                band.params.extend([
                    (
                        "d".to_string(),
                        Param::Text(format!("M{x0} -32L{} -33L{} 33L{x0} 32Z", x0 - 24.0, x0 - 24.0)),
                    ),
                    ("color".to_string(), cuff.clone()),
                    ("lit_width".to_string(), Param::Number(1.0)),
                    ("shade_width".to_string(), Param::Number(2.5)),
                ]);
                out.insert(key.clone(), clocked(band));
                riding.push(key);
            }
        }
        if let Some(given) = n.inputs.get("sleeve")
            && drawn[0]
        {
            riding.push(given.clone());
        }
        if !riding.is_empty() {
            let mut group = Node {
                op: "over".into(),
                ..Default::default()
            };
            for (k, r) in riding.iter().enumerate() {
                group.inputs.insert(format!("in{k}"), r.clone());
            }
            let gkey = key_of("sleeve_art");
            out.insert(gkey.clone(), clocked(group));
            let mut tr = Node {
                op: "transform".into(),
                ..Default::default()
            };
            tr.params.extend([
                ("anchor".to_string(), Param::Vector(vec![0.0, 0.0])),
                ("position".to_string(), position),
                ("rotation".to_string(), rotation),
                ("scale".to_string(), scale),
            ]);
            tr.inputs.insert("source".into(), gkey);
            let key = key_of("sleeve");
            out.insert(key.clone(), clocked(tr));
            // Over the skin, under the seams and nails.
            let skin = layers
                .iter()
                .take_while(|l| PIECES.iter().chain(&["fills"]).any(|p| **l == key_of(p)))
                .count();
            layers.insert(skin, key);
        }
        let mut all = Node {
            op: "over".into(),
            timing: n.timing,
            ..Default::default()
        };
        for (k, l) in layers.iter().enumerate() {
            all.inputs.insert(format!("in{k}"), l.clone());
        }
        out.insert(id.to_string(), all);
        out
    }
}

/// How many numbers [`Hand::numbers`] gives.
const OUT: usize = 24 * 4 + 4 * (SEAM_POINTS * 2 + 3) + 5 * 5 + 5;

/// A seam steadied over the moments around one (the middle of `raw`): its
/// ends, and how much it shows.
fn steady(raw: &[Seam]) -> (f64, f64, f64) {
    let n = raw.len();
    let c = n / 2;
    let shows: Vec<bool> = raw.iter().map(|s| s.s1 > s.s0).collect();
    let win = |i: usize, k: usize| i.saturating_sub(k)..(i + k + 1).min(n);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (mut a, mut b, mut vote) = (0.0, 0.0, 0.0);
    let span = win(c, 3);
    let count = span.len() as f64;
    for i in span {
        let w = win(i, 4);
        let seen: Vec<usize> = w.clone().filter(|j| shows[*j]).collect();
        if 2 * seen.len() > w.len() {
            vote += 1.0;
        }
        let ends = if seen.is_empty() {
            // Held from the nearest moment that shows it, if one does.
            (0..n)
                .filter(|j| shows[*j])
                .min_by_key(|j| j.abs_diff(i))
                .map(|j| (raw[j].s0, raw[j].s1))
        } else {
            Some((
                median(seen.iter().map(|j| raw[*j].s0).collect()),
                median(seen.iter().map(|j| raw[*j].s1).collect()),
            ))
        };
        let (s0, s1) = ends.unwrap_or((0.0, 0.0));
        a += s0;
        b += s1;
    }
    (a / count, b / count, vote / count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(name: &str) -> Pose {
        made_pose(name, &BTreeMap::new(), 0.0, false).unwrap()
    }

    #[test]
    fn a_closed_hands_thumb_lands_on_its_finger() {
        for (name, on) in [
            ("pinch", On::Tip(0)),
            ("write", On::Tip(0)),
            ("fist", On::Middle(0)),
            ("grip", On::Middle(0)),
            ("point", On::Middle(1)),
        ] {
            for young in [0.0, 0.5, 1.0] {
                let p = made_pose(name, &BTreeMap::new(), young, false).unwrap();
                let tip = thumb_chain(&p.thumb, p.long(2)).0[3];
                let target = p.thumb_target(on);
                let raw = Pose {
                    young,
                    ..Pose::named(name).unwrap().0
                };
                let before = thumb_chain(&raw.thumb, raw.long(2)).0[3];
                let off = dist3(tip, target);
                assert!(
                    off < 8.0 + young,
                    "{name}, {young}: the thumb's tip is {off:.1} mm off its finger"
                );
                assert!(
                    off <= dist3(before, raw.thumb_target(on)) + 1e-9,
                    "{name}: solving moved it away"
                );
            }
        }
    }

    #[test]
    fn a_small_childs_hand_is_short_and_full() {
        let of = |young: f64| {
            let b = bones(&made_pose("flat", &BTreeMap::new(), young, false).unwrap(), FOREARM);
            let index = b.fingers[0];
            let long: f64 = index.windows(2).map(|w| dist3(w[0], w[1])).sum();
            let palm = dist3(b.caps[4].b, [0.0; 3]);
            (long, palm, b.caps[12].w, b.caps[14].w, b.caps[0].w)
        };
        let ((long, palm, root, tip, arm), child) = (of(0.0), of(1.0));
        assert!((child.0 / long - 0.8).abs() < 1e-6, "{}", child.0 / long);
        assert!(child.1 < palm && child.1 > 0.9 * palm);
        assert!(child.2 > 1.2 * root && child.3 > tip && child.3 < 1.05 * tip);
        assert_eq!(child.4, arm);
        // Its age is one: it can't be keyed.
        let hand = |young: &str| {
            let n = format!(r#"{{"op":"hand","params":{{"young":{young}}}}}"#);
            Hand::of(&serde_json::from_str(&n).unwrap()).map(|h| h.base.young)
        };
        assert_eq!(hand("0.6"), Ok(0.6));
        assert!(hand(r#"{"keys":[[0,0],[1,1]]}"#).is_err());
    }

    #[test]
    fn every_finger_stays_joined_to_the_palm() {
        for name in pose_names() {
            let b = bones(&pose(name), FOREARM);
            for f in 0..4 {
                let meta = b.caps[3 + f];
                let first = b.caps[12 + 3 * f];
                assert!(
                    dist3(meta.b, first.a) < 1e-9,
                    "{name}: {} leaves its knuckle",
                    FINGERS[f]
                );
                for i in 0..2 {
                    assert!(dist3(b.caps[12 + 3 * f + i].b, b.caps[12 + 3 * f + i + 1].a) < 1e-9);
                }
            }
            assert!(dist3(b.caps[10].b, b.caps[11].a) < 1e-9 && dist3(b.caps[8].b, b.caps[10].a) < 1e-9);
        }
    }

    #[test]
    fn a_hand_at_rest_faces_as_the_guide_says() {
        // Yaw 0, pitch 0, roll 0: the fingers point right with the back of the
        // hand to the camera; a right hand's thumb is up, a left hand's down.
        let r = turned(0.0, 0.0, 0.0);
        let right = seen(&pose("flat"), FOREARM, 1.0, &r);
        let left = seen(&pose("flat"), FOREARM, -1.0, &r);
        assert!(right.fingers[1][3][0] > 100.0 && right.fingers[1][3][1].abs() < 20.0);
        assert!(right.fingers[4][3][1] < -20.0 && left.fingers[4][3][1] > 20.0);
        // The nails of a flat hand seen from its back face the camera.
        assert!(right.nails[2].n[2] > 0.5);
        // Yaw 90 turns it on the screen: the fingers point down.
        let down = seen(&pose("flat"), FOREARM, 1.0, &turned(90.0, 0.0, 0.0));
        assert!(down.fingers[1][3][1] > 100.0 && down.fingers[1][3][0].abs() < 20.0);
        // Roll 180: the palm to the camera, no nails.
        let palm = seen(&pose("flat"), FOREARM, 1.0, &turned(0.0, 0.0, 180.0));
        let drawn = [true; 24];
        assert!((0..5).all(|k| nail_shows(&palm, &drawn, k) == 0.0));
    }

    #[test]
    fn a_tap_goes_down_and_comes_back_up() {
        assert_eq!(tap(0.0, 0.5, DOWN, UP), 0.0);
        assert!((tap(0.5, 0.5, DOWN, UP) - 1.0).abs() < 1e-12);
        assert!(tap(0.5 - DOWN / 2.0, 0.5, DOWN, UP) > 0.4);
        assert_eq!(tap(0.5 + UP + 0.01, 0.5, DOWN, UP), 0.0);
    }

    fn hand_of(doc: serde_json::Value) -> Hand {
        let n: Node = serde_json::from_value(doc).unwrap();
        Hand::of(&n).unwrap()
    }

    /// Where a fingertip is at `t`, px.
    fn tip_px(h: &Hand, t: f64, finger: usize) -> [f64; 2] {
        let (s, wrist) = h.at(t, &h.touch_offsets(), None);
        let v = s.fingers[finger][3];
        [wrist[0] + v[0] * h.size(t), wrist[1] + v[1] * h.size(t)]
    }

    /// A hand on somebody's arm, as that tells it `told`.
    fn told(pose: &str, more: serde_json::Value, told: [f64; PER_HAND]) -> Seen {
        let mut params = serde_json::json!({"position": [200, 200], "pose": pose});
        for (k, v) in more.as_object().unwrap() {
            params[k] = v.clone();
        }
        let h = hand_of(serde_json::json!({"op": "hand", "params": params}));
        h.at(0.0, &[], Some(told)).0
    }

    #[test]
    fn its_forearm_goes_on_as_its_arm_does() {
        let of = |t: [f64; PER_HAND]| told("flat", serde_json::json!({"wrist": [20, 10]}), t);
        let by_itself = hand_of(
            serde_json::json!({"op": "hand", "params": {"position": [200, 200], "pose": "flat", "wrist": [20, 10]}}),
        );
        let (is, bent) = (by_itself.at(0.0, &[], None).0, of([30.0, 0.5, 0.0, 0.0, 0.0]));
        let same = |a: V3, b: V3| assert!(dist3(a, b) < 1e-9, "{a:?} {b:?}");
        // Told what it does by itself, it is as it is.
        let (as_is, turn) = (of([0.0, 1.0, 0.0, 0.0, 0.0]), 30f64.to_radians());
        for k in 0..24 {
            same(as_is.caps[k].a, is.caps[k].a);
            same(as_is.caps[k].b, is.caps[k].b);
        }
        // About its wrist, where it is as wide as that; its fingers stay.
        for k in 0..2 {
            let (a, b) = (is.caps[k].a, is.caps[k].b);
            same(bent.caps[k].a, a);
            let to = |v: V3| {
                [
                    v[0] * turn.cos() - v[1] * turn.sin(),
                    v[0] * turn.sin() + v[1] * turn.cos(),
                ]
            };
            let ([x, y], on) = (to(a), to([b[0] - a[0], b[1] - a[1], 0.0]));
            let end = [x + 0.5 * on[0], y + 0.5 * on[1]];
            assert!((bent.caps[k].b[0] - end[0]).hypot(bent.caps[k].b[1] - end[1]) < 1e-9);
        }
        for k in 2..24 {
            same(bent.caps[k].a, is.caps[k].a);
        }
    }

    #[test]
    fn its_fingers_give_as_it_is_behind_its_arm() {
        // A right hand that points right, with its palm down (the thumb to us) and
        // up (its little finger).
        for roll in [90, -90] {
            let more = serde_json::json!({"roll": roll});
            // Each fingertip's way when it is as far behind, up and down.
            let goes = |pose: &str, behind: f64| {
                let of = |y: f64| told(pose, more.clone(), [0.0, 1.0, 0.0, y, 0.0]);
                let (a, b) = (of(behind), of(0.0));
                [0, 1, 2, 3].map(|f| (a.fingers[f][3][1] - b.fingers[f][3][1]) * behind.signum())
            };
            for behind in [0.3, -0.3] {
                let (flat, fist) = (goes("flat", behind), goes("fist", behind));
                assert!(
                    flat.iter().all(|v| (4.0..40.0).contains(v)),
                    "{roll} {behind}: {flat:?}"
                );
                assert!(fist.iter().all(|v| v.abs() < 1.5), "{roll} {behind}: {fist:?}");
            }
        }
        // To its side they go with it, and one that is where it is to be is at rest.
        let of = |x: f64, y: f64| told("open", serde_json::json!({"roll": 0}), [0.0, 1.0, x, y, 0.0]);
        let side = |y: f64| of(0.0, y).fingers[3][3][1] - of(0.0, 0.0).fingers[3][3][1];
        assert!(side(0.3) > 2.0 && side(-0.3) < -2.0, "{} {}", side(0.3), side(-0.3));
    }

    #[test]
    fn a_touch_puts_the_pressed_fingertip_on_its_point() {
        let keys = [
            (0.5, "index", [600.0, 1000.0]),
            (0.8, "middle", [660.0, 990.0]),
            (1.05, "index", [540.0, 1060.0]),
        ];
        let items: Vec<serde_json::Value> = keys
            .iter()
            .map(|(t, f, to)| serde_json::json!({"touch": f, "at": t, "to": to}))
            .collect();
        for position in [None, Some([300.0, 700.0])] {
            let mut params = serde_json::json!({"size": 2.2, "yaw": 200, "pitch": 30, "pose": "type"});
            if let Some(p) = position {
                params["position"] = serde_json::json!(p);
            }
            let h = hand_of(serde_json::json!({"op": "hand", "params": params, "items": items}));
            for (t, f, to) in keys {
                let tip = tip_px(&h, t, finger_of(f).unwrap());
                let off = (tip[0] - to[0]).hypot(tip[1] - to[1]);
                assert!(off < 0.5, "{f} at {t}: {off:.2} px off its key ({position:?})");
            }
            // Pressed at the hit, lifted between hits.
            assert!((h.tapped(0.5).fingers[0][0] - h.posed(0.5).fingers[0][0] - 16.0).abs() < 1e-9);
            assert_eq!(h.tapped(0.3).fingers[0], h.posed(0.3).fingers[0]);
            // It stays after the last.
            assert_eq!(h.wrist_at(2.0, &h.touch_offsets()), h.wrist_at(1.5, &h.touch_offsets()));
            // With no `position` it starts at its first key; with one, it comes from there.
            let early = h.wrist_at(0.0, &h.touch_offsets());
            let first = h.wrist_at(0.5 - DOWN, &h.touch_offsets());
            assert_eq!(position.is_none(), early == first);
        }
    }

    #[test]
    fn a_reach_bends_a_finger_onto_its_point_and_lets_go() {
        let h = hand_of(serde_json::json!({"op": "hand",
            "params": {"size": 2.0, "position": [500, 900], "yaw": -100, "pitch": -10, "roll": 180, "pose": "hold"},
            "items": [{"reach": "thumb", "to": [560, 700], "from": 0.4, "until": 1.2}]}));
        let tip = tip_px(&h, 0.8, 4);
        let off = (tip[0] - 560.0).hypot(tip[1] - 700.0);
        assert!(off < 6.0, "the thumb is {off:.1} px off its point");
        let before = tip_px(&h, 0.1, 4);
        assert!((before[0] - 560.0).hypot(before[1] - 700.0) > off + 5.0);
        assert_eq!(tip_px(&h, 1.5, 4), tip_px(&h, 0.1, 4));
    }

    #[test]
    fn weights_share_a_hand_between_poses() {
        let of = |params: &str| {
            let text = format!(r#"{{"op":"hand","params":{{{params}}}}}"#);
            Hand::of(&serde_json::from_str::<Node>(&text).unwrap())
        };
        let near = |a: &Pose, b: &Pose| {
            let of = |p: &Pose| [p.fingers.concat(), p.thumb.to_vec(), p.wrist.to_vec()].concat();
            let off = of(a).iter().zip(&of(b)).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(off < 1e-9, "{a:?} {b:?}");
        };
        let (rest, fist, open) = (pose("rest"), pose("fist"), pose("open"));
        near(&of(r#""pose_fist":0"#).unwrap().posed(0.0), &rest);
        near(&of(r#""pose_fist":1"#).unwrap().posed(0.0), &fist);
        near(&of(r#""pose_fist":0.3"#).unwrap().posed(0.0), &rest.mix(&fist, 0.3));
        // Half of each, and nothing of what it had; the same when they are
        // more than one hand can have.
        let half = fist.mix(&open, 0.5);
        near(&of(r#""pose_fist":0.5,"pose_open":0.5"#).unwrap().posed(0.0), &half);
        near(&of(r#""pose_fist":1,"pose_open":1"#).unwrap().posed(0.0), &half);
        // It changes over time, over the poses its items have it in.
        let h = of(r#""pose":"flat","pose_fist":{"keys":[[1,0],[2,1]]}"#).unwrap();
        assert!(h.moves);
        near(&h.posed(0.0), &pose("flat"));
        near(&h.posed(2.0), &fist);
        assert!(of(r#""pose_claw":1"#).err().unwrap().contains("`claw` is not a pose"));
    }

    #[test]
    fn a_pose_items_fingers_change_that_pose() {
        let h = hand_of(serde_json::json!({"op": "hand", "params": {"pose": "open"},
            "items": [{"pose": "grip", "at": 0.6, "take": 0.3, "index": 0.4, "little": [10, 20, 30, 0]}]}));
        let grip = pose("grip");
        let p = h.posed(1.0);
        assert!((p.fingers[0][0] - grip.fingers[0][0] - 16.0 * 0.4).abs() < 1e-9);
        assert_eq!(p.fingers[3], [10.0, 20.0, 30.0, 0.0]);
        assert_eq!(p.fingers[1], grip.fingers[1]);
    }

    #[test]
    fn what_is_in_its_grip_stays_while_its_fingers_tap_and_reach() {
        let n: Node = serde_json::from_value(serde_json::json!({"op": "hand",
            "params": {"size": 0.9, "point": "grip", "position": [470, 812], "yaw": 220, "pitch": 30, "roll": 170,
                       "pose": "grip", "wrist": [0, -15]},
            "items": [{"reach": "thumb", "toward": -60, "to": [481.7, 815.6], "front": 9, "from": -0.05, "take": 0.01},
                      {"reach": "thumb", "toward": -60, "to": [466.1, 802.8], "front": 9, "from": 0.45, "take": 0.18},
                      {"tap": "index", "at": 0.8}]}))
        .unwrap();
        let points = Points::of(&n).unwrap();
        let (thumb_a, thumb_b) = (points.at(0.3, Point::Tip(4)).0, points.at(0.7, Point::Tip(4)).0);
        assert!(
            (thumb_a[0] - thumb_b[0]).hypot(thumb_a[1] - thumb_b[1]) > 5.0,
            "the thumb reaches"
        );
        for t in [0.0, 0.3, 0.5, 0.7, 0.8] {
            let (grip, _) = points.at(t, Point::Grip);
            assert!(
                (grip[0] - 470.0).hypot(grip[1] - 812.0) < 1e-6,
                "at {t}: the grip is at {grip:?}"
            );
        }
    }

    #[test]
    fn a_reach_from_the_first_moment_is_on_its_point_from_then() {
        let reach = |from: Option<f64>| {
            let mut item = serde_json::json!({"reach": "thumb", "to": [560, 700], "take": 0.2});
            if let Some(f) = from {
                item["from"] = serde_json::json!(f);
            }
            hand_of(serde_json::json!({"op": "hand",
                "params": {"size": 2.0, "position": [500, 900], "yaw": -100, "pitch": -10, "roll": 180, "pose": "hold"},
                "items": [item]}))
        };
        let always = reach(None);
        for from in [0.0, -0.05] {
            let h = reach(Some(from));
            for t in [0.0, 0.05, 0.5] {
                assert_eq!(tip_px(&h, t, 4), tip_px(&always, t, 4), "from {from} at {t}");
            }
        }
        // Later, it comes from the pose over `take`.
        let later = reach(Some(0.3));
        assert_eq!(tip_px(&later, 0.3, 4), tip_px(&reach(Some(5.0)), 0.3, 4));
        assert_ne!(tip_px(&later, 0.4, 4), tip_px(&later, 0.3, 4));
        assert_eq!(tip_px(&later, 0.5, 4), tip_px(&always, 0.5, 4));
    }

    #[test]
    fn its_params_and_items_are_checked() {
        let bad = |doc: serde_json::Value| {
            let n: Node = serde_json::from_value(doc).unwrap();
            Hand::of(&n).err().unwrap()
        };
        assert!(bad(serde_json::json!({"op": "hand", "params": {"pose": "wave"}})).contains("`wave` is not a pose"));
        assert!(bad(serde_json::json!({"op": "hand", "params": {"side": "both"}})).contains("right or left"));
        assert!(bad(serde_json::json!({"op": "hand", "items": [{"tap": "toe", "at": 1}]})).contains("not a finger"));
        assert!(bad(serde_json::json!({"op": "hand", "items": [{"touch": "index", "at": 1}]})).contains("needs `to`"));
        assert!(bad(serde_json::json!({"op": "hand", "items": [{"at": 1}]})).contains("say what it does"));
        assert!(bad(serde_json::json!({"op": "hand", "params": {"index": [1, 2]}})).contains("its 4 angles"));
        assert!(
            bad(serde_json::json!({"op": "hand", "params": {"folds": {"keys": [[0, 0], [1, 1]]}}})).contains("one way")
        );
    }

    #[test]
    fn it_lays_out_a_node_for_each_piece_and_one_for_the_hand() {
        let doc: Document = serde_json::from_value(serde_json::json!({"version": 1,
            "format": {"width": 400, "height": 400, "fps": 30, "duration": 1},
            "nodes": {"h": {"op": "hand", "params": {"position": [200, 200], "sleeve": "#445566", "cuff": "#ddd", "layer": "behind"}}},
            "output": "h"})).unwrap();
        let (d, problems) = expand(&doc);
        assert!(problems.is_empty(), "{problems:?}");
        let h = &d.nodes["h"];
        assert_eq!(h.op, "over");
        let layers: Vec<&String> = h.inputs.values().collect();
        // 22 pieces (the thumb's front two are in front), the sleeve, 3 seams
        // (not the thumb's), 4 nails.
        assert_eq!(layers.len(), 22 + 1 + 3 + 4, "{layers:?}");
        assert!(!d.nodes.contains_key("h/thumb_2") && d.nodes.contains_key("h/thumb_0"));
        assert_eq!(d.nodes["h/index_2"].params["limb"], Param::Text("h/skin".into()));
        assert!(d.nodes.contains_key("h/sleeve_cuff"));
    }

    /// A hand that ends a drawn arm is lit as one with it: its pieces are of
    /// the arm's limb, and beside it. A far one is darker.
    #[test]
    fn it_is_the_end_of_a_drawn_arm_and_a_far_one_is_darker() {
        let hand = |id: &str, more: serde_json::Value| {
            let mut n = serde_json::json!({"op": "hand", "params": {"position": [200, 200], "skin": "#c08060"}});
            for (k, v) in more.as_object().unwrap() {
                n["params"][k] = v.clone();
            }
            let doc: Document = serde_json::from_value(serde_json::json!({"version": 1,
                "format": {"width": 400, "height": 400, "fps": 30, "duration": 1}, "nodes": {id: n}, "output": id}))
            .unwrap();
            let (d, problems) = expand(&doc);
            assert!(problems.is_empty(), "{problems:?}");
            d
        };
        let d = hand("man/hand", serde_json::json!({"limb": "arm_near"}));
        assert_eq!(
            d.nodes["man/hand__index_2"].params["limb"],
            Param::Text("arm_near".into())
        );
        assert!(
            !d.nodes.keys().any(|k| k.starts_with("man/hand/")),
            "{:?}",
            d.nodes.keys()
        );
        // A copy's pieces are of the limb its own hand's are of.
        let d = hand("copy/hand", serde_json::json!({"limb": "arm_near", COPY_OF: "copy/"}));
        let piece = &d.nodes["copy/hand__index_2"].params;
        assert_eq!(piece[COPY_OF], Param::Text("copy/".into()));
        let paint = |d: &Document, name: &str| match &d.nodes[&format!("h/{name}")].params["color"] {
            Param::Text(s) => ultrafast_geom::parse_hex(s).unwrap(),
            other => panic!("{other:?}"),
        };
        let (near, far) = (
            hand("h", serde_json::json!({})),
            hand("h", serde_json::json!({"dim": 0.2})),
        );
        for name in ["meta_index", "index_2", "nail_index"]
            .into_iter()
            .filter(|n| near.nodes.contains_key(&format!("h/{n}")))
        {
            let (a, b) = (paint(&near, name), paint(&far, name));
            assert!((0..3).all(|k| b[k] < a[k] && b[k] > 0.7 * a[k]), "{name}: {a:?} {b:?}");
            assert_eq!(a[3], b[3]);
        }
        // A color that changes is darker at every moment.
        let keys = serde_json::json!({"keys": [[0, "#c08060"], [1, "#804020"]]});
        let (near, far) = (
            hand("h", serde_json::json!({"skin": keys.clone()})),
            hand("h", serde_json::json!({"skin": keys, "dim": 0.5})),
        );
        for t in [0.0, 0.5, 1.0] {
            let at = |d: &Document| d.nodes["h/index_1"].params["color"].eval(t).unwrap()[0];
            assert!(at(&far) < 0.85 * at(&near), "{} {}", at(&near), at(&far));
        }
    }

    #[test]
    fn its_size_and_forearm_follow_their_keys() {
        let doc = |size: serde_json::Value, arm: serde_json::Value| -> Document {
            serde_json::from_value(serde_json::json!({"version": 1,
                "format": {"width": 400, "height": 400, "fps": 30, "duration": 1},
                "nodes": {"h": {"op": "hand", "params": {"position": [200, 200], "pose": "flat", "size": size,
                                                         "arm": arm, "sleeve": "#445566"}}},
                "output": "h"}))
            .unwrap()
        };
        let (d, problems) = expand(&doc(
            serde_json::json!({"keys": [[0, 1], [1, 2]]}),
            serde_json::json!({"keys": [[0, 100], [1, 300]]}),
        ));
        assert!(problems.is_empty(), "{problems:?}");
        let at = |node: &str, param: &str, t: f64| d.nodes[node].params[param].eval(t).unwrap();
        let long = |v: Vec<f64>| (v[2] - v[0]).hypot(v[3] - v[1]);
        let tip = |t: f64| {
            let v = at("h/middle_2", "points", t);
            (v[2] - 200.0).hypot(v[3] - 200.0)
        };
        assert!((tip(1.0) / tip(0.0) - 2.0).abs() < 1e-9);
        assert!((at("h/middle_2", "stroke", 0.5)[0] - WIDTH[1][2] * 1.5).abs() < 1e-9);
        assert!((at("h/nail_index", "stroke", 1.0)[0] - WIDTH[0][2] * 0.56 * 2.0).abs() < 1e-9);
        // The forearm: 300 mm at 2 px a mm, from 100 at 1.
        assert!((long(at("h/arm_a", "points", 1.0)) / long(at("h/arm_a", "points", 0.0)) - 6.0).abs() < 1e-9);
        // Its sleeve's elbow goes with it.
        assert!((at("h/sleeve_cloth", "morph", 0.0)[0] - 60.0 / (SLEEVE_ARM - 40.0)).abs() < 1e-9);
        assert!((at("h/sleeve_cloth", "morph", 1.0)[0] - 260.0 / (SLEEVE_ARM - 40.0)).abs() < 1e-9);
        // Unkeyed, they are numbers, as they were.
        let (d, _) = expand(&doc(serde_json::json!(1.5), serde_json::json!(200)));
        assert_eq!(d.nodes["h/middle_2"].params["stroke"], Param::Number(WIDTH[1][2] * 1.5));
        assert!(!d.nodes["h/sleeve_cloth"].params.contains_key("morph"));
    }

    /// The lines of one that is seen close: each mm of them where it is and how wide of
    /// the widest.
    fn inked(p: &Pose, mirror: f64, [yaw, pitch, roll]: [f64; 3]) -> Vec<(V3, f64)> {
        let s = seen(p, FOREARM, mirror, &turned(yaw, pitch, roll));
        let mut out = Vec::new();
        for [a, b, c, d] in lines::lines(&s, &[true; 24])
            .into_iter()
            .map(|c| c.map(|p| [p[0], p[1], 0.0]))
        {
            let (p, q) = (lerp3(a, d, 0.5), lerp3(b, c, 0.5));
            let n = dist3(p, q).ceil() as usize;
            out.extend((0..n).map(|k| {
                let u = (k as f64 + 0.5) / n as f64;
                let wide = dist3(a, d) * (1.0 - u) + dist3(b, c) * u;
                (lerp3(p, q, u), wide / lines::LINE * dist3(p, q) / n as f64)
            }));
        }
        out
    }

    #[test]
    fn one_seen_close_has_a_line_wherever_a_part_is_over_another() {
        let long = |name: &str, mirror: f64, turn: [f64; 3]| {
            let p = made_pose(name, &BTreeMap::new(), 0.0, true).unwrap();
            inked(&p, mirror, turn).iter().map(|l| l.1).sum::<f64>()
        };
        // (Its back, and its palm.)
        let (back, palm) = ([0.0, 0.0, 8.0], [0.0, 0.0, 180.0]);
        assert!(long("open", 1.0, back) < 1.0 && long("open", 1.0, palm) < 1.0);
        let (over, under) = (long("fist", 1.0, back), long("fist", 1.0, palm));
        assert!((30.0..120.0).contains(&over), "between its knuckles: {over:.0} mm");
        assert!(
            (150.0..400.0).contains(&under),
            "round its fingers and thumb: {under:.0} mm"
        );
        // A left hand has a right one's from the other side.
        let left = long("fist", -1.0, [0.0, 0.0, -180.0]);
        assert!((left - under).abs() < 8.0, "{left:.0} mm, {under:.0} mm");
        // Between its knuckles three lines, each across the edge of the fist's back.
        let p = made_pose("fist", &BTreeMap::new(), 0.0, true).unwrap();
        let ink = inked(&p, 1.0, back);
        for f in 0..3 {
            let mid = lerp3(p.knuckle(f), p.knuckle(f + 1), 0.5);
            let here = ink.iter().filter(|l| (l.0[0] - mid[0]).hypot(l.0[1] - mid[1]) < 14.0);
            assert!(
                here.map(|l| l.1).sum::<f64>() > 5.0,
                "between the knuckles {f} and {}",
                f + 1
            );
        }
    }

    /// Its lines come and go as softly as its fingers and it itself stir: nothing of
    /// them flickers.
    #[test]
    fn the_lines_of_one_seen_close_are_steady() {
        // How much of `a` is nowhere near anything of `b`, mm.
        let gone = |a: &[(V3, f64)], b: &[(V3, f64)]| {
            let near = |p: V3| {
                b.iter()
                    .filter(move |q| dist3(p, q.0) < 2.5)
                    .map(|q| q.1)
                    .fold(0.0, f64::max)
            };
            a.iter().map(|(p, ink)| (ink - near(*p)).max(0.0)).sum::<f64>()
        };
        for (name, mirror, roll, pitch) in [
            ("grip", 1.0, 8.0, 0.0),
            ("grip", -1.0, 165.0, 0.0),
            ("write", 1.0, -45.0, -55.0),
            ("write", -1.0, 140.0, 20.0),
            ("hold", -1.0, 190.0, -30.0),
            ("pinch", 1.0, 10.0, -20.0),
            ("fist", 1.0, 90.0, 0.0),
            ("point", -1.0, 180.0, 0.0),
            ("rest", 1.0, 90.0, 0.0),
            ("type", 1.0, -45.0, -30.0),
        ] {
            let mut was: Option<(Vec<(V3, f64)>, [f64; 5])> = None;
            for k in 0..45 {
                let t = f64::from(k) / 30.0;
                let mut p = made_pose(name, &BTreeMap::new(), 0.0, true).unwrap();
                (0..5).for_each(|f| p.bent(f, 0.2 * (t * 1.5 + f as f64 * 0.6).sin()));
                let turn = [
                    0.0,
                    pitch + 5.0 * t.sin(),
                    mirror * (roll + 8.0 * (t * 0.8 + 1.0).sin()),
                ];
                let now = inked(&p, mirror, turn);
                let s = seen(&p, FOREARM, mirror, &turned(turn[0], turn[1], turn[2]));
                let nails = std::array::from_fn(|k| nail_fades(&s, &[true; 24], k));
                if let Some((was, had)) = &was {
                    let jump = gone(was, &now).max(gone(&now, was));
                    assert!(jump < 14.0, "{name} {roll} at {t:.2} s: {jump:.0} mm at once");
                    let nail = (0..5).map(|k| f64::abs(nails[k] - had[k])).fold(0.0, f64::max);
                    assert!(nail < 0.25, "{name} {roll} at {t:.2} s: a nail by {nail:.2} at once");
                }
                was = Some((now, nails));
            }
        }
    }

    /// Whichever way a closed hand that is seen close is turned, it has no holes, and what
    /// fills it doesn't stick out of it.
    #[test]
    fn nothing_shows_through_a_closed_hand() {
        // Places 1.5 mm apart: within the hand or not.
        const SIZE: usize = 200;
        let at = |k: usize| [(k % SIZE) as f64 * 1.5 - 100.0, (k / SIZE) as f64 * 1.5 - 150.0];
        let drawn = |s: &Seen, filled: bool| -> Vec<bool> {
            let fills = if filled { fills(s, &[true; 24]) } else { Vec::new() };
            let around = |c: &[[f64; 2]; CORNERS], q: [f64; 2]| {
                let crossed = |(k, a): (usize, &[f64; 2])| {
                    let b = c[(k + 1) % CORNERS];
                    (a[1] > q[1]) != (b[1] > q[1]) && q[0] < a[0] + (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1])
                };
                c.iter().enumerate().filter(|c| crossed(*c)).count() % 2 == 1
            };
            let cap = |c: &Cap, q: [f64; 2]| {
                let r = c.w / 2.0;
                let beside = |i: usize| c.a[i].min(c.b[i]) - r <= q[i] && q[i] <= c.a[i].max(c.b[i]) + r;
                beside(0) && beside(1) && seg_dist(&q, &c.a, &c.b).0 <= r
            };
            let one = |q: [f64; 2]| s.caps.iter().any(|c| cap(c, q)) || fills.iter().any(|c| around(c, q));
            (0..SIZE * SIZE).map(|k| one(at(k))).collect()
        };
        // How many of them have the hand all round, and how many are of it or have.
        let holes = |mut full: Vec<bool>| {
            let empty = full.iter().filter(|f| !**f).count();
            let (mut open, mut reached) = (vec![0], 1);
            full[0] = true;
            while let Some(k) = open.pop() {
                let (x, y) = (k % SIZE, k / SIZE);
                let near = [
                    (x > 0, k.wrapping_sub(1)),
                    (x + 1 < SIZE, k + 1),
                    (y > 0, k.wrapping_sub(SIZE)),
                    (y + 1 < SIZE, k + SIZE),
                ];
                for (_, n) in near.into_iter().filter(|n| n.0) {
                    if !std::mem::replace(&mut full[n], true) {
                        reached += 1;
                        open.push(n);
                    }
                }
            }
            (empty - reached, SIZE * SIZE - reached)
        };
        let mut told = Vec::new();
        for name in ["fist", "point", "thumb_up"] {
            for roll in (0..360).step_by(45) {
                for pitch in [-50.0, 0.0, 50.0] {
                    let p = made_pose(name, &BTreeMap::new(), 0.0, true).unwrap();
                    let s = seen(&p, 60.0, 1.0, &turned(0.0, pitch, roll as f64));
                    let ((hole, all), (_, bare)) = (holes(drawn(&s, true)), holes(drawn(&s, false)));
                    let mm = |n: usize| n as f64 * 1.5 * 1.5;
                    if mm(hole) > 25.0 || mm(all - bare) > 120.0 {
                        told.push(format!(
                            "{name}, roll {roll}, pitch {pitch}: a hole of {} mm², {} mm² out",
                            mm(hole),
                            mm(all - bare)
                        ));
                    }
                }
            }
        }
        assert!(told.is_empty(), "{told:#?}");
    }

    /// The thumb of a closed one lies over its fingers with its nail to us, and is a
    /// line over them; one that isn't seen close has it as it had.
    #[test]
    fn the_thumb_of_one_seen_close_is_across_its_fingers() {
        for (name, ang) in ACROSS {
            let p = made_pose(name, &BTreeMap::new(), 0.0, true).unwrap();
            assert_eq!(p.thumb, ang);
            let (pts, nail) = thumb_chain(&p.thumb, 1.0);
            // (Out of its palm is −z.)
            assert!(nail[2] < -0.2, "{name}: its nail is out {nail:.2?}");
            let index = finger_chain(&p, 0).0;
            assert!(pts[3][2] < index[1][2], "{name}: it is over its index");
            let given = BTreeMap::from([("thumb".to_string(), Param::Vector(vec![20.0, 34.0, 0.0, 14.0, 14.0]))]);
            assert_eq!(
                made_pose(name, &given, 0.0, true).unwrap().thumb,
                [20.0, 34.0, 0.0, 14.0, 14.0]
            );
            assert_ne!(pose(name).thumb, ang);
        }
        for (name, _, on) in POSES {
            if ACROSS.iter().all(|a| a.0 != *name) {
                assert_eq!(
                    made_pose(name, &BTreeMap::new(), 0.0, true).unwrap().thumb,
                    pose(name).thumb,
                    "{name} {on:?}"
                );
            }
        }
    }

    /// A hand shows as many fingers as its pose says, side by side where it is flat.
    #[test]
    fn a_hand_counts_on_its_fingers() {
        let up = |name: &str| {
            let p = pose(name);
            let straight = |f: &usize| {
                let pts = finger_chain(&p, *f).0;
                dist3(pts[0], pts[3]) > 0.9 * BONES[*f].iter().sum::<f64>()
            };
            (0..4).filter(straight).collect::<Vec<_>>()
        };
        assert_eq!(up("point"), [0]);
        assert_eq!(up("two"), [0, 1]);
        assert_eq!(up("three"), [0, 1, 2]);
        assert_eq!(up("four"), [0, 1, 2, 3]);
        assert!(up("fist").is_empty() && up("thumb_up").is_empty());
        // Its thumb out of its fist, across its hand.
        let tip = thumb_chain(&pose("thumb_up").thumb, 1.0).0[3];
        assert!(tip[1] > 100.0 && tip[0] < 60.0, "{tip:.0?}");
        // (In the others it is before the palm.)
        for name in ["two", "three", "four"] {
            let tip = thumb_chain(&pose(name).thumb, 1.0).0[3];
            assert!(tip[1] < 25.0 && tip[2] < -20.0, "{name}: {tip:.0?}");
        }
        let flat = pose("together");
        let tips: Vec<V3> = (0..4).map(|f| finger_chain(&flat, f).0[3]).collect();
        for f in 0..3 {
            let apart = tips[f][1] - tips[f + 1][1];
            assert!(
                (WIDTH[f][2] - 1.0..WIDTH[f][2] + 5.0).contains(&apart),
                "{f}: {apart:.1} mm"
            );
        }
        // Its index's tip and its thumb's meet.
        let p = pose("ok");
        let gap = dist3(finger_chain(&p, 0).0[3], thumb_chain(&p.thumb, 1.0).0[3]);
        assert!(gap < 20.0, "{gap:.0} mm");
    }

    #[test]
    fn one_seen_close_has_one_node_for_its_lines() {
        let doc = |more: &str| -> Document {
            serde_json::from_str(&format!(
                r##"{{"version": 1, "format": {{"width": 640, "height": 360, "fps": 30, "duration": 1}}, "output": "h",
                    "nodes": {{"h": {{"op": "hand", "params": {{"pose": "fist", "sleeve": "#203040"{more}}}}}}}}}"##
            ))
            .unwrap()
        };
        let drawn = |more: &str| {
            let (d, _) = expand(&doc(more));
            d.nodes["h"].inputs.values().cloned().collect::<Vec<_>>()
        };
        let plain = drawn("");
        assert!(plain.iter().filter(|n| n.contains("seam_")).count() == 4 && plain.len() == 24 + 4 + 5 + 1);
        assert_eq!(plain, drawn(r#", "folds": false"#));
        let close = drawn(r#", "folds": true"#);
        assert_eq!(
            close.len(),
            1 + 24 + 1 + 1 + 5,
            "the gaps, its pieces, its sleeve, its lines, its nails"
        );
        let at = |name: &str| close.iter().position(|n| n.ends_with(name)).unwrap();
        assert_eq!(at("fills"), 0);
        assert!(at("little_2") < at("sleeve") && at("sleeve") < at("lines") && at("lines") < at("nail_thumb"));
        // Those in front of what it holds have the lines of their edges.
        let front = drawn(r#", "folds": true, "layer": "in_front", "in_front": "thumb index_2""#);
        assert!(front.iter().any(|n| n.ends_with("lines")) && !front.iter().any(|n| n.ends_with("fills")));
    }

    #[test]
    fn one_on_an_arm_has_a_line_round_it_before_a_face() {
        let drawn = |more: &str, told: f64| -> Nodes {
            let n: Node = serde_json::from_str(&format!(
                r##"{{"op": "hand", "params": {{"position": [200, 200], "pose": "flat", "size": 2, "folds": true, "_told": [0, 1, 0, 0, {told}]{more}}}}}"##
            ))
            .unwrap();
            Hand::of(&n).unwrap().nodes("h", &n)
        };
        let round = |n: &Nodes| n.values().filter(|n| n.params.contains_key(geom::APART)).count();
        let of = |n: &Nodes, k: &str| n["h/round"].params[k].eval(0.0).unwrap();
        for much in [0.0, 0.4, 1.0] {
            let n = drawn("", much);
            assert_eq!(of(&n, "opacity"), [much]);
            // As far beyond each of its pieces: none is in the way of a point that is
            // farther out than its own.
            let points = of(&n, "points");
            let corners: Vec<[f64; 2]> = points.chunks(2).map(|p| [p[0], p[1]]).collect();
            for (k, corners) in corners.chunks(CORNERS).enumerate() {
                let piece = &n[&format!("h/{}", PIECES[k + FROM])].params;
                let ends = piece["points"].eval(0.0).unwrap();
                let half = piece["stroke"].eval(0.0).unwrap()[0] / 2.0;
                let (a, b) = ([ends[0], ends[1], 0.0], [ends[2], ends[3], 0.0]);
                for c in corners {
                    let far = seg_dist(&[c[0], c[1], 0.0], &a, &b).0;
                    let out = if much > 0.0 { half + 2.0 * ROUND } else { 0.0 };
                    assert!((far - out).abs() < 1e-6, "{much} {}: {far} {out}", PIECES[k + FROM]);
                }
            }
        }
        // Under all of it; and none round a layer of it, nor round one that isn't seen
        // close.
        let n = drawn("", 1.0);
        assert_eq!(n["h"].inputs.values().next().unwrap(), "h/round");
        assert_eq!(round(&n), 3, "its gaps, its lines and that");
        for more in [r#", "layer": "behind", "in_front": "thumb""#, r#", "folds": false"#] {
            assert!(!drawn(more, 1.0).contains_key("h/round"), "{more}");
        }
    }

    /// The hands the films were first drawn with (a script of their own)
    /// gave these fingertips, seams and nails for these poses and views.
    #[test]
    fn it_draws_what_the_films_first_hands_drew() {
        let cases: serde_json::Value = serde_json::from_str(include_str!("hand_reference.json")).unwrap();
        let drawn = [true; 24];
        let (mut seams, mut differ) = (0, Vec::new());
        for c in cases.as_array().unwrap() {
            let name = c[0].as_str().unwrap();
            let ypr: Vec<f64> = c[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let s = seen(&pose(name), FOREARM, 1.0, &turned(ypr[0], ypr[1], ypr[2]));
            let tips: Vec<f64> = c[4].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            for (k, f) in [4, 0, 1, 2, 3].into_iter().enumerate() {
                for i in 0..3 {
                    assert!(
                        (s.fingers[f][3][i] - tips[k * 3 + i]).abs() < 0.05,
                        "{name} {ypr:?}: fingertip {f}"
                    );
                }
            }
            for (k, (fa, fb)) in SEAMS.into_iter().enumerate() {
                let want = &c[2][k];
                let (w0, w1) = (want[0].as_f64().unwrap(), want[1].as_f64().unwrap());
                let got = seam(&s, &drawn, fa, fb);
                seams += usize::from(w1 > w0);
                if (got.s0 - w0).abs() > 0.02 || (got.s1 - w1).abs() > 0.02 {
                    differ.push(format!(
                        "{name} {ypr:?} seam {k}: {:.3}..{:.3}, was {w0}..{w1}",
                        got.s0, got.s1
                    ));
                }
            }
            for k in 0..5 {
                let want = c[3][k].as_f64().unwrap();
                let got = nail_shows(&s, &drawn, k);
                if (got - want).abs() > 0.01 {
                    differ.push(format!("{name} {ypr:?} nail {k}: {got:.3}, was {want}"));
                }
            }
        }
        assert!(seams >= 40, "the cases show seams");
        assert!(differ.is_empty(), "{}", differ.join("\n"));
    }
}
