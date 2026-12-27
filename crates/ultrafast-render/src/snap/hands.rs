//! Things stuck to hands. The arm that holds one doesn't swing as its figure
//! walks, and reaches with the point the thing hangs from; and a hand gets to
//! a thing as it takes it, and brings it to the place it leaves it on, so that
//! nothing jumps as it changes hands. One that has a thing that says how it is
//! held turns on its wrist for that to be upright ([`Upright`]).

use super::held::is_given;
use super::places::{Scene, Spot, When, film_time, local};
use super::solve::carried;
use std::sync::Arc;
use ultrafast_graph::computed::{Computed, Motion, Shared};
use ultrafast_graph::rig::{Bringing, HOLDS, LEVEL, Rig, THINGS, bringings};
use ultrafast_graph::snap::{Hold, Part, Span, Then, To, scoped, unscoped};
use ultrafast_graph::used::{self, GRIP, part_of, placed, sided};
use ultrafast_graph::{Document, Ease, Key, NodeId, Param, Timing};

/// Seconds a hand takes to get to what it takes, to bring it to where it
/// leaves it, and to go back to what it did before.
const TAKES: f64 = 0.4;
const BRINGS: f64 = 0.45;
const BACK: f64 = 0.45;
/// How long the line that takes a hand somewhere lasts: none, but a line
/// must begin before it ends.
const JUST: f64 = 1e-3;
/// Places that have a thing by its grip: how they face is how a hand has it.
const HANDS: &[&str] = &["hand", "finger", "pen", "grip"];

/// A point of a figure's arm: the graph and node of the figure, the top of
/// the arm, and the bone and point (px as drawn at rest) it is.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Arm {
    pub graph: usize,
    pub rig: NodeId,
    pub top: usize,
    pub bone: usize,
    at: [f64; 2],
}

/// The point of a figure's arm that `part` of node `id` in graph `g` is,
/// however it is wrapped.
pub(super) fn arm(scene: &Scene, g: usize, id: &str, part: &Part, depth: usize) -> Option<Arm> {
    let n = scene.node(g, id).filter(|_| depth <= 16)?;
    let (Part::Item(name) | Part::Point(name)) = part else {
        return None;
    };
    if n.op == "rig" {
        let rig = scene.rig(g, id)?;
        let bone = rig.bone(name)?;
        return Some(Arm {
            graph: g,
            rig: id.to_string(),
            top: rig.limb(bone)?,
            bone,
            at: rig.end(bone),
        });
    }
    if let Some(k) = scene.inside(g, id) {
        let component = scene.graphs[k].component.as_deref()?;
        return match scene.doc.components[component].points.get(name) {
            Some(p) => {
                let (kk, on) = scene.find(k, p.on.as_deref()?).ok()?;
                let found = arm(scene, kk, &on.node, &on.part, depth + 1)?;
                Some(Arm { at: p.at, ..found })
            }
            None => arm(scene, k, scene.output(k), part, depth + 1),
        };
    }
    arm(scene, g, n.inputs.get("source")?, part, depth + 1)
}

/// Degrees the point `part` of node `id` faces, on a figure at rest.
fn faces(scene: &Scene, g: usize, id: &str, part: &Part, depth: usize) -> Option<f64> {
    let n = scene.node(g, id).filter(|_| depth <= 16)?;
    let (Part::Item(name) | Part::Point(name)) = part else {
        return None;
    };
    if n.op == "rig" {
        let rig = scene.rig(g, id)?;
        return scene.faces(g, id, &rig, rig.bone(name)?);
    }
    if let Some(k) = scene.inside(g, id) {
        let component = scene.graphs[k].component.as_deref()?;
        return match scene.doc.components[component].points.get(name) {
            Some(p) => p.angle,
            None => faces(scene, k, scene.output(k), part, depth + 1),
        };
    }
    faces(scene, g, n.inputs.get("source")?, part, depth + 1)
}

/// Whether a hand has a thing (its graph and node) the other way round than its
/// figure is: on a place that says so, and what is drawn with its handle away from
/// it (as `Solved` has it).
fn turned_about(scene: &Scene, hand: &Arm, (g, id): (usize, &str)) -> bool {
    let away = ahead(scene, (g, id)).is_some_and(|ahead| ahead != mirrored(scene, g, id));
    let rig = scene.rig(hand.graph, &hand.rig);
    rig.is_some_and(|rig| rig.mirrors(hand.bone)) != away
}

/// Whether a thing is drawn with the handle it is had by at its right
/// ([`used::handle_ahead`]).
fn ahead(scene: &Scene, (g, id): (usize, &str)) -> Option<bool> {
    let part = part_of(&scene.doc, scene.nodes(g), id)?;
    used::handle_ahead(part.held.as_deref()?, part)
}

/// Whether the thing node `id` shows is drawn mirrored by itself: a part's
/// setting `flip`, a scale below 0.
pub(super) fn mirrored(scene: &Scene, g: usize, id: &str) -> bool {
    let nodes = scene.nodes(g);
    let first = |p: &Param| p.eval(0.0).unwrap_or_default();
    let (mut at, mut mirrored) = (id, false);
    for _ in 0..=nodes.len() {
        let Some(n) = nodes.get(at) else { break };
        if let Some(c) = scene.doc.components.get(&n.op) {
            let flip = n.params.get("flip").or(c.params.get("flip"));
            let on = flip.is_some_and(|p| matches!(p, Param::Bool(true)) || first(p).first().is_some_and(|v| *v > 0.5));
            return mirrored != on;
        }
        if let Some([x, y]) = n.params.get("scale").map(first).as_deref() {
            mirrored ^= x * y < 0.0;
        }
        let Some(next) = placed(n) else { break };
        at = next;
    }
    mirrored
}

/// The params of a figure that are how far its near and far hand lean what they
/// keep upright.
const TILT: [&str; 2] = ["tilt_near", "tilt_far"];
/// And those that say which way they point the end of a tool they have,
/// degrees, and how much.
const AIM: [&str; 2] = ["aim_near", "aim_far"];

/// A line of a list, read: the graph of the list, the thing it moves (none:
/// it moves an arm, or nothing that is there), and the arm it is stuck to.
struct Read {
    graph: usize,
    hold: Hold,
    thing: Option<(usize, NodeId)>,
    hand: Option<Arm>,
    /// What a figure does says it (and moves its arm itself).
    done: bool,
    turn: Option<Kept>,
}

/// How a hand keeps a thing upright that it has.
#[derive(Clone)]
struct Kept {
    /// How it is turned for that, degrees.
    turn: f64,
    /// The way its thumb goes then.
    thumb: f64,
    /// The word for how it has it.
    word: String,
    /// It has an edge.
    cuts: bool,
}

impl Kept {
    /// Whether the hand has it the other way round where its thumb would go
    /// this way along it.
    fn over(&self, thumb: f64) -> bool {
        !self.cuts && used::turns_over(&self.word, thumb)
    }
}

impl Read {
    /// Whether its hand has the thing the other way round.
    fn about(&self, scene: &Scene) -> bool {
        let both = self.hand.as_ref().zip(self.thing.as_ref());
        both.is_some_and(|(hand, (g, id))| turned_about(scene, hand, (*g, id)))
    }

    /// How `hand` with `what` in it, by its point `by`, is turned for that to be
    /// upright, when it says how it is held and both know how they face.
    fn turn(scene: &Scene, g: usize, hold: &Hold, hand: &Arm) -> Option<Kept> {
        let To::Named(to) = &hold.to else { return None };
        let (at, thing) = scene.moved(g, &hold.what).ok()?;
        let c = part_of(&scene.doc, scene.nodes(at), &thing.node)?;
        let Part::Point(by) = &thing.part else { return None };
        let (k, on) = scene.find(g, to).ok()?;
        let held = c.held.as_ref().filter(|_| hold.turn.is_none())?;
        let to = faces(scene, k, &on.node, &on.part, 0)?;
        let way = c.points.get(by)?.angle?;
        let way = if mirrored(scene, at, &thing.node) != turned_about(scene, hand, (at, &thing.node)) {
            180.0 - way
        } else {
            way
        };
        let thumb = way - used::aside(held);
        Some(Kept {
            turn: thumb - to,
            thumb,
            word: held.clone(),
            cuts: c.points.contains_key(used::EDGE),
        })
    }
}

/// When a hand has something, on the clock of its figure, and how it is turned
/// for that.
#[derive(Clone)]
struct Has {
    from: f64,
    until: f64,
    turn: f64,
    /// It keeps it upright all the time, not only as it takes and leaves it.
    always: bool,
    /// It turns for it as it takes and leaves it.
    turns: bool,
    /// It puts it down: that is upright again then.
    puts: bool,
    /// Its holder walks with it.
    walks: bool,
    /// As much as the film says from moment to moment that it has it, by its
    /// figure's setting for that.
    said: Option<Spot>,
}

/// When a hand brings what it has somewhere, on the same clock.
#[derive(Clone)]
struct Brought {
    at: f64,
    until: f64,
    before: f64,
    after: f64,
    /// How far that is turned there from upright, degrees.
    tips: Param,
    /// The hand has it the other way round there.
    over: bool,
    /// It is upright until it gets there: a cup. What isn't is turned on its
    /// way, as the hand has it ([`Brought::there`]).
    upright: bool,
    /// Px it stays off the place.
    shift: Option<Param>,
    /// How what is flat is turned there, by its setting `side`, when that is
    /// not how the hand has it.
    side: Option<f64>,
    /// Nowhere, that: the figure points it (`tips` is [`AIM`] then), and what it
    /// points of it goes this way as it is drawn.
    aimed: Option<f64>,
}

impl Brought {
    /// How much it is there, or on its way: 0..1.
    fn there(&self, t: f64) -> f64 {
        if self.aimed.is_some() {
            // (Taken, or let go of, it comes round to that and back.)
            let (come, go) = (ease((t - self.at) / 0.3 + 1.0), ease((t - self.until) / 0.3 + 1.0));
            let much = self.tips.eval(t).and_then(|v| v.get(1).copied()).unwrap_or(1.0);
            return much.clamp(0.0, 1.0) * come * (1.0 - go);
        }
        let (b, a) = (self.before.max(1e-3), self.after.max(1e-3));
        ease((t - self.at + 0.9 * b) / (0.5 * b)) * (1.0 - ease((t - self.until - 0.3 * a) / (0.6 * a)))
    }

    /// How far it is turned from upright at `t`, degrees: once it is nearly
    /// there.
    fn tips(&self, t: f64) -> f64 {
        let most = self.tips.eval(t).and_then(|v| v.first().copied()).unwrap_or(0.0);
        if let Some(drawn) = self.aimed {
            return most - drawn;
        }
        if !self.upright {
            return most;
        }
        let on = ease((t - self.at + 0.12) / 0.45) * (1.0 - ease((t - self.until + 0.33) / 0.45));
        most * on
    }
}

fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How far a figure leans what a hand of it keeps upright (`tilt_near`), at a
/// moment of its clock: degrees.
fn leans(tilt: &Option<Param>, t: f64) -> f64 {
    let v = tilt.as_ref().and_then(|p| p.eval(t));
    v.and_then(|v| v.first().copied()).unwrap_or(0.0)
}

/// Whether [`AIM`] ever points anything.
fn aims(aim: &Param) -> bool {
    let much = |v: Vec<f64>| v.get(1).is_none_or(|w| *w > 0.0);
    aim.is_animated() || aim.eval(0.0).is_some_and(much)
}

/// The way it points a thing on the whole, `from` until `until` (seconds of the
/// film, where its clock is `own`), degrees: which way round a hand has it for
/// that doesn't change as it works.
fn usual(aim: &Param, own: &[Timing], (from, until): (f64, f64)) -> f64 {
    const MOMENTS: usize = 24;
    let at = |k: usize| {
        let u = (k as f64 + 0.5) / MOMENTS as f64;
        let v = aim.eval(local(own, from + (until - from) * u))?;
        Some((*v.first()?, v.get(1).copied().unwrap_or(1.0).clamp(0.0, 1.0)))
    };
    let all = (0..MOMENTS).filter_map(at);
    let (sum, all) = all.fold((0.0, 0.0), |(s, n), (a, much)| (s + a * much, n + much));
    if all > 0.0 { sum / all } else { 0.0 }
}

/// How a hand is turned for what it has, at each moment of its figure's clock:
/// the turn in degrees, and how much it keeps to it.
struct Upright {
    has: Vec<Has>,
    brings: Vec<Brought>,
    tilt: Option<Param>,
    own: Vec<Timing>,
    /// Whose hand it is, and of which arm (1: the far one).
    of: (Arc<Rig>, usize),
}

impl Upright {
    /// How much a hand keeps to how a thing wants it, by when it has it.
    fn much(&self, h: &Has, t: f64) -> f64 {
        let said = |s: &Spot| s.num(When::at(film_time(&self.own, t))).clamp(0.0, 1.0);
        Upright::keeps(h, t) * h.said.as_ref().map_or(1.0, said)
    }

    /// The same as far as its lines say when that is.
    fn keeps(h: &Has, t: f64) -> f64 {
        // (It is turned right a little before it takes it, and until a little
        // after it leaves it.)
        let come = match h.from.is_finite() {
            true => ease((t - h.from + 0.4) / 0.36),
            false => 1.0,
        };
        let go = match (h.until.is_finite(), h.puts) {
            (false, _) => 1.0,
            (_, true) => 1.0 - ease((t - h.until - 0.04) / 0.36),
            // (Thrown, or taken by another, it goes as the arm does.)
            _ => 1.0 - ease((t - h.until + 0.7) / 0.3),
        };
        if h.always {
            return come * go;
        }
        if !h.turns {
            return 0.0;
        }
        let near = |d: f64| 1.0 - ease((d - 0.04) / 0.36);
        let takes = if h.from.is_finite() {
            near((t - h.from).max(0.0))
        } else {
            0.0
        };
        let leaves = match h.until.is_finite() && h.puts {
            true => near((h.until - t).max(0.0)),
            false => 0.0,
        };
        come * go * f64::max(takes, leaves)
    }
}

/// How far things a hand has are turned from upright: by where it brings them,
/// and those it keeps upright by how the figure leans them.
#[derive(Clone)]
pub(super) struct Tips {
    /// The arm: its figure's graph and node, and its top bone.
    arm: (usize, NodeId, usize),
    brings: Vec<Brought>,
    tilt: Option<Param>,
    own: Vec<Timing>,
}

impl Tips {
    /// What `arm` keeps upright is, but for these.
    pub fn of(all: &[Tips], scene: &Scene, arm: &Arm) -> Tips {
        let key = (arm.graph, arm.rig.clone(), arm.top);
        all.iter().find(|t| t.arm == key).cloned().unwrap_or(Tips {
            own: scene.clock(arm.graph, &arm.rig),
            arm: key,
            brings: Vec::new(),
            tilt: None,
        })
    }

    /// Degrees, at a time of the film.
    pub fn at(&self, film: f64) -> f64 {
        let t = local(&self.own, film);
        let upright: f64 = (self.brings.iter().filter(|b| b.upright)).map(|b| b.tips(t)).sum();
        // (What isn't goes from how the one has it to how the next does.)
        let mut others = self.brings.iter().filter(|b| !b.upright);
        let first = others.next().map_or((0.0, 0.0), |b| (b.tips(t), b.there(t)));
        let (turned, _) = others.fold(first, |(was, all), b| {
            let w = b.there(t);
            let now = 1.0 - (1.0 - all) * (1.0 - w);
            let of = if now > 0.0 { w / now } else { 0.0 };
            (was + (b.tips(t) - was) * of, now)
        });
        upright + turned + leans(&self.tilt, t) * (1.0 - self.there(film))
    }

    /// How much (0..1) what it has is where it brings it, or on its way.
    pub fn there(&self, film: f64) -> f64 {
        let t = local(&self.own, film);
        self.brings.iter().map(|b| b.there(t)).fold(0.0, f64::max)
    }

    /// How something flat it has is turned (its setting `side`), when the hand
    /// has it turned `was`.
    pub fn side(&self, was: f64, film: f64) -> f64 {
        let t = local(&self.own, film);
        let there = self.brings.iter().filter_map(|b| Some((b.side?, b.there(t))));
        there.fold(was, |was, (side, much)| was + (side - was) * much)
    }

    pub fn moves(&self) -> bool {
        !self.brings.is_empty() || self.tilt.as_ref().is_some_and(Param::is_animated)
    }
}

impl Motion for Upright {
    fn at(&self, t: f64) -> Vec<f64> {
        // (One it still has counts before one it is on its way to.)
        let (mut turn, mut all, mut much) = (0.0, 0.0, 0.0);
        let tilt = leans(&self.tilt, t);
        for h in &self.has {
            let w = self.much(h, t);
            let leans = if h.walks {
                self.of.0.leans_with(self.of.1, t)
            } else {
                0.0
            };
            turn += w * (h.turn + leans + if h.always { tilt } else { 0.0 });
            all += w;
            much = f64::max(much, w);
        }
        for b in &self.brings {
            let w = b.there(t);
            let has = self.has.iter().find(|h| h.from <= b.at && b.at < h.until);
            let Some(h) = has.filter(|_| w > 0.0) else { continue };
            let own = if all > 0.0 { turn / all } else { h.turn };
            // (What was there already is as it was.)
            let over = if b.over { 180.0 } else { 0.0 };
            let to = own + (h.turn - own) * w + b.tips(t) - over;
            much = f64::max(much, w);
            (turn, all) = (to * much, much);
        }
        vec![if all > 0.0 { turn / all } else { 0.0 }, much]
    }
}

/// From where a hand has a thing to where that is brought by another point of
/// it, turned as it is there: px of what the arm is in, on the clock of the
/// list that says so.
struct Beside {
    from: [f64; 2],
    /// It is mirrored there, as its figure is.
    mirrored: bool,
    brings: Brought,
    list: Vec<Timing>,
    own: Vec<Timing>,
}

impl Motion for Beside {
    fn at(&self, t: f64) -> Vec<f64> {
        let side = if self.mirrored { -1.0 } else { 1.0 };
        let turn = side * self.brings.tips(local(&self.own, film_time(&self.list, t)));
        let (s, c) = turn.to_radians().sin_cos();
        let [x, y] = self.from;
        let [dx, dy] = aside(&self.brings.shift, &self.list, &self.own, t);
        vec![c * x - s * y + dx, s * x + c * y + dy]
    }
}

/// What an arm takes and leaves things with ([`Rig::takes_by`]) as a point of its
/// hand, on the clock of its figure.
struct Takes {
    rig: Arc<Rig>,
    arm: usize,
}

impl Motion for Takes {
    fn at(&self, t: f64) -> Vec<f64> {
        let by = self.rig.takes_by(self.arm, t).zip(self.rig.last(self.arm));
        let by = by.and_then(|((on, at), hand)| carried(&self.rig, on, at, hand, t));
        by.unwrap_or_default().to_vec()
    }
}

/// The same as a param.
pub(super) fn takes(rig: Arc<Rig>, arm: usize) -> Param {
    Param::Computed(Computed {
        of: Shared::new(Takes { rig, arm }),
        from: 0,
        len: 2,
    })
}

/// How far a hand stays off the place it goes to with nothing in it.
struct Aside {
    shift: Option<Param>,
    list: Vec<Timing>,
    own: Vec<Timing>,
}

impl Motion for Aside {
    fn at(&self, t: f64) -> Vec<f64> {
        aside(&self.shift, &self.list, &self.own, t).to_vec()
    }
}

/// `shift` of a line that brings something somewhere, on its figure's `own`
/// clock, at `t` of the clock `list`.
fn aside(shift: &Option<Param>, list: &[Timing], own: &[Timing], t: f64) -> [f64; 2] {
    let v = shift.as_ref().and_then(|p| p.eval(local(own, film_time(list, t))));
    match v.as_deref() {
        Some([x, y, ..]) => [*x, *y],
        _ => [0.0, 0.0],
    }
}

/// What hands that hold things are told.
#[derive(Default)]
pub(super) struct Hands {
    /// Params figures are given: the graph and node, the param, its value,
    /// and whether a param written there stays.
    params: Vec<(usize, NodeId, String, Param, bool)>,
    /// Lines that take a hand to a thing, or a thing to where it is left, in
    /// the graph of the list that has the thing; and for one that brings it,
    /// the points it is held by and left by when they are not the same.
    pub lines: Vec<(usize, Hold, Option<Brings>)>,
    pub tips: Vec<Tips>,
}

/// A thing a hand holds by one point (`what` and `at` of a line) and leaves
/// by another: the hand brings the first where the second will put it.
#[derive(Clone)]
pub(super) struct Brings {
    pub held: (String, Option<Param>),
    pub left: (String, Option<Param>),
    /// The moment of the film it does (none: when the line begins).
    pub at: Option<f64>,
    /// It is in the hand there, turned with it.
    pub inside: Option<Inside>,
}

/// What a hand has as it brings it somewhere.
#[derive(Clone)]
pub(super) struct Inside {
    /// The figure whose hand that is: its graph and node.
    figure: (usize, NodeId),
    /// It is drawn at the figure's size.
    sized: bool,
    /// The hand has it the other way round ([`turned_about`]).
    about: bool,
    brings: Brought,
    list: Vec<Timing>,
}

impl Inside {
    /// The offset of the hand from the place, `from` the thing's point that
    /// gets there to the one it is held by, as the thing is by itself.
    pub fn offset(&self, scene: &Scene, from: [f64; 2]) -> Param {
        let own = scene.clock(self.figure.0, &self.figure.1);
        let at = if self.brings.at.is_finite() {
            self.brings.at
        } else {
            0.0
        };
        // (As the figure is: mirrored, turned, and as large when it is drawn at
        // its size.)
        let m = scene.rig(self.figure.0, &self.figure.1).map(|r| r.root_at(at));
        let m = m.unwrap_or([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let size = m[2].hypot(m[3]).max(1e-9);
        let k = if self.sized { 1.0 } else { 1.0 / size };
        let mirrored = m[0] * m[3] < m[1] * m[2];
        let [x, y] = [if self.about { -from[0] } else { from[0] }, from[1]];
        let of = Beside {
            from: [k * (m[0] * x + m[2] * y), k * (m[1] * x + m[3] * y)],
            mirrored,
            brings: self.brings.clone(),
            list: self.list.clone(),
            own,
        };
        Param::Computed(Computed {
            of: Shared::new(of),
            from: 0,
            len: 2,
        })
    }
}

impl Hands {
    pub fn of(scene: &Scene, written: &Document) -> Hands {
        let mut read: Vec<Read> = Vec::new();
        for g in 0..scene.graphs.len() {
            let prefix = &scene.graphs[g].prefix;
            for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "snap") {
                let (holds, _) = Hold::all(&format!("{prefix}{id}"), &super::numbered(scene, written, g, id, n));
                for hold in holds {
                    let moved = scene.moved(g, &hold.what).ok();
                    let what_arm = moved.as_ref().and_then(|(k, m)| arm(scene, *k, &m.node, &m.part, 0));
                    let hand = match &hold.to {
                        To::Named(s) => (scene.find(g, s).ok()).and_then(|(k, m)| arm(scene, k, &m.node, &m.part, 0)),
                        To::Place(_) => None,
                    };
                    read.push(Read {
                        turn: hand.as_ref().and_then(|hand| Read::turn(scene, g, &hold, hand)),
                        graph: g,
                        thing: moved.filter(|_| what_arm.is_none()).map(|(k, m)| (k, m.node)),
                        hold,
                        hand,
                        done: id.ends_with(THINGS),
                    });
                }
            }
        }
        let mut out = Hands::default();
        out.hold(scene, &read);
        out.meet(scene, &read);
        out.upright(scene, &read);
        out
    }

    /// Hands turned for what they have to be upright, and those that bring it
    /// somewhere.
    fn upright(&mut self, scene: &Scene, read: &[Read]) {
        for g in 0..scene.graphs.len() {
            for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "rig") {
                let brings = bringings(n);
                for side in 0..2 {
                    let mine: Vec<&Read> = (read.iter())
                        .filter(|r| r.thing.is_some())
                        .filter(|r| {
                            let hand = r.hand.as_ref().filter(|h| h.graph == g && h.rig == *id);
                            hand.is_some_and(|h| scene.rig(g, id).is_some_and(|rig| rig.is_far(h.top) == (side == 1)))
                        })
                        .collect();
                    let brings: Vec<&Bringing> = brings.iter().filter(|b| b.side == side).collect();
                    if mine.is_empty() && brings.is_empty() {
                        continue;
                    }
                    self.turned(scene, read, (g, id), side, &mine, &brings);
                }
            }
        }
    }

    /// The same for one arm of a figure, by what it has and where it brings
    /// that.
    fn turned(
        &mut self,
        scene: &Scene,
        read: &[Read],
        (g, id): (usize, &NodeId),
        side: usize,
        mine: &[&Read],
        brings: &[&Bringing],
    ) {
        let Some(rig) = scene.rig(g, id) else { return };
        let Some(hand) = rig.hand(side) else { return };
        let own = scene.clock(g, id);
        let there = |r: &Read, t: f64| match t.is_finite() {
            true => local(&own, film_time(&scene.graphs[r.graph].chain, t)),
            false => t,
        };
        let has = |r: &&Read| {
            let Kept { turn, word, .. } = r.turn.clone()?;
            // (Something at rest has it next, at once.)
            let next = read.iter().filter(|o| o.thing == r.thing && !std::ptr::eq(*o, *r));
            let mut next = next.filter(|o| {
                let quick = o.hold.when.before.is_none_or(|b| b <= 0.0);
                o.graph == r.graph && o.hand.is_none() && quick && (o.hold.when.from - r.hold.when.until).abs() < 1e-3
            });
            // (What a figure is given is in its slot all the while, though the film may
            // say that it has it, and show it, only at times.)
            let given = r.hold.id.rsplit_once('#').is_some_and(|(list, _)| is_given(list));
            let said = || {
                let (up, at) = scene.graphs[g].of.as_ref().filter(|_| given)?;
                let params = &scene.node(*up, at)?.params;
                let mut words = used::places(&word, ["near", "far"][side]);
                let said = words.find_map(|name| params.get(&name))?;
                Some(Spot::new(said, &scene.graphs[g].chain)).filter(Spot::moves)
            };
            Some(Has {
                said: said(),
                from: there(r, r.hold.when.from),
                until: there(r, r.hold.when.until),
                turn,
                always: used::upright(&word),
                turns: used::turned_for(&word),
                puts: next.next().is_some(),
                walks: used::walks(&word),
            })
        };
        let mut all: Vec<Brought> = Vec::new();
        for b in brings {
            let film = film_time(&own, b.at);
            // (What it has then.)
            let holds = mine.iter().filter(|_| !b.touches).rfind(|r| {
                let t = local(&scene.graphs[r.graph].chain, film);
                r.hold.when.from <= t && t < r.hold.when.until
            });
            let to = match &b.to {
                Param::Text(s) => To::Named(s.clone()),
                p => To::Place(p.clone()),
            };
            let point = match &to {
                To::Named(s) => s.rsplit(['.', '#']).next().map(|p| sided(p).0),
                To::Place(_) => None,
            };
            // (To its holder's own mouth.)
            let mouth = match &b.to {
                Param::Text(s) if point == Some("mouth") => scene.find(g, s).ok(),
                _ => None,
            };
            let eats =
                mouth.is_some_and(|(k, n)| scene.graphs[g].of == Some((k, n.node.clone())) || (k, &n.node) == (g, id));
            let by = holds.and_then(|r| {
                let of = |r: &Read| {
                    let (k, thing) = r.thing.as_ref()?;
                    part_of(&scene.doc, scene.nodes(*k), thing)?.at_mouth()
                };
                let before = of(r).filter(|_| eats && rig.faces_us().is_some());
                Some((r, by(scene, r, b.by.as_deref().or(before), point)?))
            });
            // (To a place worn or leant things go to, and how that faces.)
            let meets = match &to {
                To::Named(s) if !point.is_some_and(|p| HANDS.contains(&p)) => {
                    let on = scene.find(g, s).ok();
                    on.and_then(|(k, n)| faces(scene, k, &n.node, &n.part, 0))
                }
                _ => None,
            };
            let same = point.map(str::to_string);
            let list = scene.graphs[g].chain.clone();
            let on = |t: f64| {
                if t.is_finite() {
                    local(&list, film_time(&own, t))
                } else {
                    t
                }
            };
            // (With what it has it in: its own place for that.)
            let has = by.as_ref().and_then(|(r, _)| r.hand.as_ref()).map(|h| rig.name(h.bone));
            let mut line = Hold {
                what: format!("{id}#{}", has.unwrap_or(hand)),
                to,
                along: b.along.clone(),
                ..line(
                    &format!("{}{id}#{}", scene.graphs[g].prefix, b.label),
                    on(b.at),
                    b.before,
                )
            };
            line.when.from = on(b.at);
            line.when.until = on(b.until).max(line.when.from + JUST);
            line.when.after = Some(b.after);
            let brought = |tips: Param, kept: &Kept| {
                let there = tips.eval(if b.at.is_finite() { b.at } else { 0.0 });
                let there = there.and_then(|v| v.first().copied()).unwrap_or(0.0);
                Brought {
                    at: b.at,
                    until: b.until,
                    before: b.before,
                    after: b.after,
                    over: kept.over(kept.thumb + there),
                    upright: used::upright(&kept.word),
                    tips,
                    shift: b.shift.clone(),
                    side: (same.as_deref()).and_then(|p| used::side_at(&kept.word, p, rig.faces_us())),
                    aimed: None,
                }
            };
            let Some((r, by)) = by else {
                // (Its hand goes there itself, by its palm or the point said.)
                let finger = b.touches && used::touches(&b.to, None) == "point";
                let by = b.by.as_deref().or(finger.then_some("finger"));
                if let Some((bone, at)) = by.and_then(|p| point_of(scene, g, id, p, side)) {
                    line.what = format!("{id}#{bone}");
                    line.at = Some(Param::Vector(at.to_vec()));
                }
                if b.shift.is_some() {
                    let of = Aside {
                        shift: b.shift.clone(),
                        list,
                        own: own.clone(),
                    };
                    line.offset = Some(Param::Computed(Computed {
                        of: Shared::new(of),
                        from: 0,
                        len: 2,
                    }));
                }
                self.lines.push((g, line, None));
                continue;
            };
            let tips = |word: &str| {
                let point = by.rsplit('.').next().unwrap_or_default();
                let part = (r.thing.as_ref()).and_then(|(k, thing)| part_of(&scene.doc, scene.nodes(*k), thing));
                let at = |name: &str| part?.points.get(name);
                let ends = at(point)
                    .zip(at(GRIP))
                    .filter(|_| eats && matches!(point, "mouth" | "tip"));
                // (Of one piece, where the way from the one to the other is known.)
                let ends = ends
                    .filter(|(p, grip)| p.on == grip.on)
                    .map(|(p, grip)| (p.at, grip.at));
                let eats = ends.map(|(p, grip)| (p[1] - grip[1]).atan2(p[0] - grip[0]).to_degrees());
                let faces = part.and_then(|c| c.points.get(point)?.angle);
                let there = same.as_deref().filter(|p| *p == point).and(meets);
                let mirrored = (r.thing.as_ref()).is_some_and(|(k, thing)| mirrored(scene, *k, thing));
                // (By its handle it is had as if that were drawn at its left.)
                let ahead = (r.thing.as_ref()).and_then(|(k, thing)| ahead(scene, (*k, thing)));
                let round = |way: f64| if ahead == Some(true) { 180.0 - way } else { way };
                let (faces, eats, mirrored) = (faces.map(round), eats.map(round), mirrored && ahead.is_none());
                let own = used::tips(word, point, faces, eats, there, mirrored);
                let own = match rig.arm_out(side).filter(|_| point == "ear" && there.is_some()) {
                    Some(out) => used::tips_beside(own, out),
                    None => own,
                };
                // (Said as the figure is drawn: on a place that has it the other way round it
                // tips the other way.)
                let across = r.hand.as_ref().is_some_and(|hand| rig.mirrors(hand.bone));
                let own = if across { -own } else { own };
                b.turn.clone().unwrap_or(Param::Number(own))
            };
            let turns = r.turn.as_ref().map(|kept| brought(tips(&kept.word), kept));
            let held = scene.moved(r.graph, &r.hold.what).ok();
            let held = held.map(|(k, _)| match unscoped(&r.hold.what) {
                Some(_) => r.hold.what.clone(),
                None => scoped(&scene.graphs[k].prefix, &r.hold.what),
            });
            let brings = held.map(|held| Brings {
                held: (held, r.hold.at.clone()),
                left: (by.clone(), None),
                at: Some(film),
                inside: turns.clone().map(|brings| Inside {
                    figure: (g, id.clone()),
                    sized: r.hold.size,
                    about: r.about(scene),
                    brings,
                    list,
                }),
            });
            self.lines.push((g, line, brings));
            all.extend(turns);
        }
        let mine: Vec<(&Kept, Has)> = (mine.iter())
            .filter_map(|r| Some((r.turn.as_ref()?, has(r)?)))
            .collect();
        if mine.is_empty() {
            return;
        }
        // (Where it points a tool counts less than where it brings it.)
        let node = scene.node(g, id);
        let aim = node.and_then(|n| n.params.get(AIM[side])).filter(|p| aims(p));
        let (from, until) = scene.when_shown(g, id);
        // (While it has it and is seen.)
        let seen = |h: &Has| {
            let (a, b) = (film_time(&own, h.from), film_time(&own, h.until));
            let from = from.max(a.min(b));
            (from, until.min(a.max(b)).max(from))
        };
        let aimed = mine.iter().filter(|(_, h)| !h.always).filter_map(|(kept, h)| {
            Some(Brought {
                at: h.from,
                until: h.until,
                before: 0.0,
                after: 0.0,
                over: kept.over(usual(aim?, &own, seen(h))),
                upright: false,
                tips: aim?.clone(),
                shift: None,
                side: None,
                aimed: Some(kept.thumb + used::aside(&kept.word)),
            })
        });
        let all: Vec<Brought> = aimed.chain(all).collect();
        let has: Vec<Has> = mine.into_iter().map(|(_, h)| h).collect();
        let Some(top) = rig.bone(hand).and_then(|b| rig.limb(b)) else {
            return;
        };
        let tilt = scene.node(g, id).and_then(|n| n.params.get(TILT[side])).cloned();
        self.tips.push(Tips {
            arm: (g, id.clone(), top),
            brings: all.clone(),
            tilt: tilt.clone(),
            own: own.clone(),
        });
        let top = rig.name(top).to_string();
        let level = Param::Computed(Computed {
            of: Shared::new(Upright {
                has,
                brings: all,
                tilt,
                own,
                of: (rig.clone(), side),
            }),
            from: 0,
            len: 2,
        });
        self.params.push((g, id.clone(), format!("{LEVEL}{top}"), level, false));
    }

    /// Each arm that something is stuck to holds it: it doesn't swing, and
    /// what it is told to reach it reaches with that point.
    fn hold(&mut self, scene: &Scene, read: &[Read]) {
        let mut arms: Vec<(Arm, Vec<(f64, f64)>)> = Vec::new();
        for r in read.iter().filter(|r| r.thing.is_some()) {
            let Some(hand) = &r.hand else { continue };
            // In the figure's own seconds.
            let (list, own) = (&scene.graphs[r.graph].chain, scene.clock(hand.graph, &hand.rig));
            let at = |t: f64| match t.is_finite() {
                true => local(&own, film_time(list, t)),
                false => t,
            };
            let span = (at(r.hold.when.from), at(r.hold.when.until));
            let same = |a: &Arm| (a.graph, &a.rig, a.top) == (hand.graph, &hand.rig, hand.top);
            match arms.iter_mut().find(|(a, _)| same(a)) {
                Some((_, spans)) => spans.push(span),
                None => arms.push((hand.clone(), vec![span])),
            }
        }
        for (hand, mut spans) in arms {
            let Some(rig) = scene.rig(hand.graph, &hand.rig) else {
                continue;
            };
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            let key = |t: f64, v: f64| Key {
                t,
                v: vec![v],
                ease: Ease::InOutSine,
                ease_in: Ease::Linear,
                cue: None,
            };
            let mut keys = vec![key(-1e6, 0.0)];
            for (from, until) in spans {
                if from.is_finite() {
                    keys.push(key(from - 0.25, 0.0));
                }
                keys.push(key(from.max(-1e5), 1.0));
                if until.is_finite() {
                    keys.push(key(until, 1.0));
                    keys.push(key(until + 0.3, 0.0));
                }
            }
            keys.sort_by(|a, b| a.t.total_cmp(&b.t));
            // (Where spans overlap, it holds on.)
            let mut held: Vec<Key> = Vec::new();
            for k in keys {
                match held.last_mut() {
                    Some(last) if (last.t - k.t).abs() < 1e-9 => last.v[0] = last.v[0].max(k.v[0]),
                    _ => held.push(k),
                }
            }
            let top = rig.name(hand.top).to_string();
            let param = Param::keyed(held);
            self.params
                .push((hand.graph, hand.rig.clone(), format!("{HOLDS}{top}"), param, false));
            // What it is told to reach, it reaches with the point things
            // hang from (unless it is told another).
            let Some(n) = scene.node(hand.graph, &hand.rig) else {
                continue;
            };
            let reaches = n
                .params
                .get(&format!("reach_{top}"))
                .is_some_and(|p| !matches!(p, Param::Text(_)));
            let named = |k: &String| {
                let bone = k.strip_prefix("reach_at_").and_then(|b| rig.bone(b));
                bone.is_some_and(|b| b == hand.top || rig.limb(b) == Some(hand.top))
            };
            if reaches && !n.params.keys().any(named) {
                let bone = rig.name(hand.bone).to_string();
                let at = Param::Vector(hand.at.to_vec());
                self.params
                    .push((hand.graph, hand.rig.clone(), format!("reach_at_{bone}"), at, true));
            }
        }
    }

    /// Lines that take a hand to a thing just as it takes it, and that bring
    /// a thing to where it is left just as it lets go: unless a figure's
    /// doings do so, or the line says how long the thing takes to get there.
    fn meet(&mut self, scene: &Scene, read: &[Read]) {
        let fps = scene.doc.format.fps.max(1.0);
        let mut things: Vec<(usize, NodeId)> = read.iter().filter_map(|r| r.thing.clone()).collect();
        things.sort();
        things.dedup();
        for thing in things {
            let mut mine: Vec<&Read> = read
                .iter()
                .filter(|r| r.thing.as_ref() == Some(&thing) && !r.done)
                .collect();
            mine.sort_by(|a, b| a.hold.when.from.total_cmp(&b.hold.when.from));
            let quick = |r: &Read| r.hold.when.before.is_none_or(|b| b <= 0.0);
            for (i, r) in mine.iter().enumerate() {
                let (Some(hand), To::Named(name)) = (&r.hand, &r.hold.to) else {
                    continue;
                };
                let same = |o: &Read| {
                    o.hand
                        .as_ref()
                        .is_some_and(|a| (a.graph, &a.rig, a.top) == (hand.graph, &hand.rig, hand.top))
                };
                let Span { from, until, .. } = r.hold.when;
                let offset = |r: &Read, t: f64| {
                    let p = r.hold.offset.as_ref().and_then(|p| p.eval(t));
                    p.as_deref()
                        .map_or([0.0; 2], |v| [v[0], v.get(1).copied().unwrap_or(0.0)])
                };
                // It takes it from wherever it is: its hand gets there first.
                let before = mine[..i].iter().copied().filter(|o| o.hold.when.from < from);
                let was = before.max_by(|a, b| a.hold.when.until.min(from).total_cmp(&b.hold.when.until.min(from)));
                let holds = |o: &Read| o.hold.when.until >= from - 0.5 / fps;
                if from.is_finite() && quick(r) && !was.is_some_and(|o| same(o) && holds(o)) {
                    let o = offset(r, from);
                    self.lines.push((
                        r.graph,
                        Hold {
                            what: name.clone(),
                            at: r.hold.to_at.clone(),
                            to: To::Named(r.hold.what.clone()),
                            to_at: r.hold.at.clone(),
                            offset: (o != [0.0; 2]).then(|| Param::Vector(vec![-o[0], -o[1]])),
                            ..line(&r.hold.id, from, TAKES)
                        },
                        None,
                    ));
                }
                // It leaves it on a place or a thing (not a hand, that takes
                // it itself): its hand brings it there. A line that puts it
                // there while the hand still holds it (the later line counts)
                // takes the hand along, and keeps it there while both hold.
                let soon = 0.5 / fps;
                let next = (mine.iter().copied())
                    .filter(|o| {
                        !std::ptr::eq(*o, *r) && o.hold.when.from > from + soon && o.hold.when.from < until + soon
                    })
                    .min_by(|a, b| a.hold.when.from.total_cmp(&b.hold.when.from));
                let Some(next) = next.filter(|o| o.hold.when.from.is_finite()) else {
                    continue;
                };
                if next.hand.is_some() || !quick(next) || next.graph != r.graph {
                    continue;
                }
                let (at, stays) = match (next.hold.when.from - until).abs() < soon {
                    true => (until, until),
                    false => (next.hold.when.from, until.min(next.hold.when.until)),
                };
                let (a, b) = (offset(r, at), offset(next, at));
                let d = [b[0] - a[0], b[1] - a[1]];
                // (Left by another point than it is held by, it is brought so
                // that one gets there.)
                let point = |o: &Read| (o.hold.what.clone(), o.hold.at.clone());
                let brings = (point(r) != point(next)).then(|| Brings {
                    held: point(r),
                    left: point(next),
                    at: None,
                    inside: None,
                });
                self.lines.push((
                    r.graph,
                    Hold {
                        what: name.clone(),
                        at: r.hold.to_at.clone(),
                        to: next.hold.to.clone(),
                        to_at: next.hold.to_at.clone(),
                        offset: (d != [0.0; 2]).then(|| Param::Vector(d.to_vec())),
                        ..lasting(&next.hold.id, at, stays, BRINGS)
                    },
                    brings,
                ));
            }
        }
    }

    /// `doc` with what its figures are told; none when that is nothing.
    pub fn told(&self, doc: &Document, scene: &Scene) -> Option<Document> {
        if self.params.is_empty() {
            return None;
        }
        let mut d = doc.clone();
        for (g, id, k, v, stays) in &self.params {
            let nodes = super::nodes_mut(&mut d, scene.graphs[*g].component.as_deref());
            if let Some(n) = nodes.get_mut(id)
                && !(*stays && n.params.contains_key(k))
            {
                n.params.insert(k.clone(), v.clone());
            }
        }
        Some(d)
    }
}

/// [`line`], that keeps the hand there until `until`.
fn lasting(id: &str, at: f64, until: f64, takes: f64) -> Hold {
    let mut h = line(id, at, takes);
    h.when.until = until.max(at);
    h
}

/// The full name of the point of a thing a hand has (by the line `r`) that it
/// brings to a point called `to`: as told, else the one of that name, or what
/// pours into a rim, or what it works with.
fn by(scene: &Scene, r: &Read, told: Option<&str>, to: Option<&str>) -> Option<String> {
    let (k, name) = scene.moved(r.graph, &r.hold.what).ok()?;
    let c = part_of(&scene.doc, scene.nodes(k), &name.node)?;
    let has = |p: &&str| c.points.contains_key(*p);
    let point = match (told, to) {
        (Some(p), _) => Some(p).filter(has),
        (None, Some("rim")) => ["lip", "tip"].into_iter().find(has),
        (None, Some(p)) => [p, "tip"].into_iter().find(has),
        (None, None) => Some("tip").filter(has),
    }?;
    Some(scoped(&scene.graphs[k].prefix, &format!("{}.{point}", name.node)))
}

/// A point of a figure's own component that is on one of its bones: the bone,
/// and where on it.
fn point_of(scene: &Scene, g: usize, id: &str, name: &str, side: usize) -> Option<(String, [f64; 2])> {
    let c = &scene.doc.components[scene.graphs[g].component.as_deref()?];
    let own = used::place(name, ["near", "far"][side]);
    let p = c.points.get(name).or_else(|| c.points.get(&own))?;
    let bone = p.on.as_deref()?.strip_prefix(id)?.strip_prefix('#')?;
    Some((bone.to_string(), p.at))
}

/// A line that takes a hand to where it is by `at`, in `takes` seconds, and
/// lets it go back.
fn line(id: &str, at: f64, takes: f64) -> Hold {
    Hold {
        id: id.to_string(),
        what: String::new(),
        at: None,
        to: To::Place(Param::Vector(vec![0.0, 0.0])),
        to_at: None,
        when: Span {
            from: at - JUST,
            until: at,
            before: Some(takes),
            after: Some(BACK),
            then: Then::Back,
            arc: 0.0,
        },
        turn: None,
        size: false,
        offset: None,
        along: None,
        within: None,
        lands: false,
    }
}
