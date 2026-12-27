//! What figures do with things: the holds that follow from it. A thing that
//! is picked up is stuck to the hand, until that puts it down or throws it, or
//! another hand takes it. One that says how it is used is left by the point it
//! stands on, not by the one it was held by.

use super::acts::{Does, JUST};
use super::*;
use crate::snap::{Name, scoped, unscoped};
use crate::used::{self, FOOT, GRIP_FAR};
use crate::{Component, Document, NodeId, Timing};

/// Ends the name of a list of holds that a rig's doings ask for: its lines go
/// by the rig's name.
pub const THINGS: &str = "/things";
/// Where what an item does goes, when that is named: a param of the rig.
pub const GOES: &str = "do_to_";
/// By which point a hand has a thing it puts down there, and by which that is
/// left: params of the rig, when they are not the same.
pub const HELD_BY: &str = "do_held_";
pub const LEFT_BY: &str = "do_left_";
/// The figure has a setting of its own for how it holds what it takes.
pub(super) const POSED: &str = "do_posed_";
/// The hands (`near`, `far` or `both`) in which it has what it picks up there already.
pub(super) const HAS: &str = "do_has_";
/// How a figure goes to what it goes to (see `trip::Stands`), and where on that
/// a place is that its component names no point for (px on it): params of the
/// rig, by the param that is for the place.
pub(super) const STANDS: &str = "do_stands_";
pub const ON: &str = "do_on_";
/// How far what is ahead of a figure goes when it is drawn by itself (own px),
/// and the param that says where it stands, by which it is told the same of that
/// as of what it goes to.
pub(super) const AHEAD: &str = "do_ahead";
pub(super) const POSITION: &str = "position";
/// The points of a seat for who sits on it: beside a point `x_seat` they are
/// `x_hand_near` and so on, beside `seat_2` `hand_near_2`, or just `hand_near`.
const SEAT: &str = "seat";
/// A place of a seat, for which way who sits there faces.
pub(super) const FRONT: &str = "front";
const RESTS: [&str; 4] = ["hand_near", "hand_far", "foot_near", "foot_far"];
const BACK: &str = "back";

/// Takes what a figure does, by those names, out of a rig, with where that is.
/// The rest of its items keep their names.
pub fn leave_out(n: &mut Node, gone: impl Fn(&str) -> bool) {
    for (k, i) in n.items.iter_mut().enumerate() {
        i.id = Some(i.name(k));
    }
    n.items.retain(|i| !is_act(i) || !i.id.as_deref().is_some_and(&gone));
    n.params.retain(|k, _| {
        let mut of = [GOES, HELD_BY, LEFT_BY, POSED, HAS, STANDS, ON].iter();
        let act = of.find_map(|p| k.strip_prefix(p));
        !act.is_some_and(|act| gone(act.split_once('/').map_or(act, |a| a.0)))
    });
}

/// What such a param of a figure is for: what messages call what it does, and
/// which of that's keys names the place.
pub fn goes_by(n: &Node, param: &str) -> Option<(String, &'static str)> {
    let name = param.strip_prefix(GOES).filter(|_| n.op == "rig")?;
    let (_, item) = (n.items.iter().enumerate()).find(|(k, i)| is_act(i) && i.name(*k) == name)?;
    let act = Act::of(name, &item.params, &n.params).ok()?;
    Some((act.label(), if act.named.is_some() { "to" } else { "what" }))
}

/// When what such a param is for happens, on the clock of the figure, and how
/// far along the line it leads to (when it says).
pub fn done_at(n: &Node, param: &str) -> Option<(f64, Option<Param>)> {
    let name = param.strip_prefix(GOES).filter(|_| n.op == "rig")?;
    let mut acts = (n.items.iter().enumerate())
        .filter(|(_, i)| is_act(i))
        .map(|(k, i)| (i.name(k), i))
        .skip_while(|(k, _)| k != name)
        .filter_map(|(k, i)| Act::of(&k, &i.params, &n.params).ok());
    let act = acts.next().filter(|a| a.name == name)?;
    let goes = |a: &Act| matches!(a.does, Does::Go(_));
    // (Who goes to a line goes to where it sits down then, or to the middle.)
    let then = || {
        let next = acts.take_while(|a| !goes(a)).find(|a| a.way.is_some());
        next.and_then(|a| a.along).unwrap_or(Param::Number(0.5))
    };
    let along = act.along.clone().or_else(|| goes(&act).then(then));
    Some((act.at, along))
}

/// A hand on its way to a place with what it holds, or with nothing.
#[derive(Debug, Clone)]
pub struct Bringing {
    /// What messages call it.
    pub label: String,
    /// The near hand (0) or the far one.
    pub side: usize,
    pub at: f64,
    pub until: f64,
    pub before: f64,
    pub after: f64,
    /// Where: a point's name, or a place.
    pub to: Param,
    pub along: Option<Param>,
    /// What it brings (else what it has in its hand), and by which point.
    pub what: Option<String>,
    pub by: Option<String>,
    /// Its hand touches that itself.
    pub touches: bool,
    /// How far that is turned from upright, degrees.
    pub turn: Option<Param>,
    /// Px it stays off the place, on the figure's own clock: it stirs, it saws.
    pub shift: Option<Param>,
}

/// The places a figure's hands bring things to.
pub fn bringings(n: &Node) -> Vec<Bringing> {
    let acts = n.items.iter().enumerate().filter(|(_, i)| n.op == "rig" && is_act(i));
    acts.filter_map(|(k, i)| {
        let a = Act::of(&i.name(k), &i.params, &n.params).ok()?;
        Some(Bringing {
            label: a.label(),
            side: if a.arms[0] { 0 } else { 1 },
            at: a.at,
            until: a.until,
            before: a.before,
            after: a.after,
            to: i.params.get("to").filter(|_| a.does == Does::Bring)?.clone(),
            along: a.along,
            what: a.what,
            by: a.by,
            touches: a.touches,
            turn: a.turn,
            shift: i.params.get("shift").cloned(),
        })
    })
    .collect()
}

/// When the second hand of a figure has what both hold from the one time to the
/// other, on the clock its node is on: it lets go while the first has that at
/// an ear, which is no way for two arms.
fn both(n: &Node, (from, until): (f64, f64)) -> Vec<(f64, f64)> {
    let ear =
        |to: &Param| matches!(to, Param::Text(s) if used::sided(s.rsplit(['.', '#']).next().unwrap_or(s)).0 == "ear");
    let mut alone: Vec<(f64, f64)> = (bringings(n).iter())
        .filter(|b| b.side == 0 && !b.touches && ear(&b.to))
        .map(|b| {
            (
                outside(&n.timing, b.at - b.before),
                outside(&n.timing, b.until + b.after),
            )
        })
        .filter(|(gone, back)| *back > from && *gone < until)
        .collect();
    alone.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let mut since = from;
    for (gone, back) in alone.into_iter().chain([(until, f64::INFINITY)]) {
        if gone > since {
            out.push((since, gone));
        }
        since = since.max(back);
    }
    out
}

/// The things a figure takes, brings, puts down and throws, as they are named:
/// each with what messages call what it does.
pub fn handled(n: &Node) -> Vec<(String, &str)> {
    let acts = n.items.iter().enumerate().filter(|(_, i)| n.op == "rig" && is_act(i));
    acts.filter_map(|(k, i)| {
        let act = Act::of(&i.name(k), &i.params, &n.params).ok()?;
        let handles = act.does.takes_hold() || matches!(act.does, Does::Bring | Does::PutDown | Does::Throw);
        match i.params.get("what").filter(|_| handles) {
            Some(Param::Text(s)) if !s.is_empty() => Some((act.label(), s.as_str())),
            _ => None,
        }
    })
    .collect()
}

/// Seconds before the moment a thing is taken at which its place is read: a
/// frame's time may be the frame after it.
pub(super) const BEFORE: &str = "do_before";
/// How much of a frame that is.
pub(super) const HALF: f64 = 0.51;

/// Seconds in which a hand goes from where it had a thing to where it has that
/// besides the other one.
const OVER: f64 = 0.5;

/// A thing in a hand, or on its way from one.
struct Event<'a> {
    /// The graph it is in.
    graph: usize,
    rig: &'a str,
    act: &'a Act,
    /// The thing, as it is named.
    what: String,
    /// The same, whoever names it: its graph and its node.
    thing: (String, NodeId),
    /// The part it is, when that says how it is used.
    part: Option<&'a Component>,
    /// The name of the point it is left by, put down or thrown.
    left: Option<String>,
    /// The hand that has it, and the other one when it takes both.
    hand: Option<String>,
    other: Option<String>,
    /// Seconds on the clock of the graph it is in, and of the film.
    at: f64,
    film: f64,
    until: f64,
    lands: f64,
    /// Px of the scene for one of the figure's.
    scale: f64,
}

impl Event<'_> {
    /// What its figure has the thing from already as it picks that up: again, or with
    /// its other hand (too).
    fn goes_on<'e, 'a>(&self, all: &'e [Event<'a>]) -> Option<&'e Event<'a>> {
        let before = all.iter().filter(|o| o.thing == self.thing && o.film < self.film);
        let last = before.max_by(|a, b| a.film.total_cmp(&b.film))?;
        let mine = (last.graph, last.rig) == (self.graph, self.rig) && last.act.does.takes_hold();
        (mine && self.act.does == Does::PickUp && self.at < last.until).then_some(last)
    }

    /// Whether the hand that has it by its grip has it as in `o`.
    fn as_in(&self, o: &Event) -> bool {
        self.act.has[0] == o.act.has[0] && self.what == o.what
    }

    /// The same of the other hand.
    fn both_as_in(&self, o: &Event) -> bool {
        self.other.is_some() && o.other.is_some() && self.what == o.what
    }
}

/// A clock's own seconds in those it is on.
fn outside(clock: &Option<Timing>, t: f64) -> f64 {
    match clock {
        Some(c) if c.speed != 0.0 => c.offset + t / c.speed,
        Some(c) => c.offset + t,
        None => t,
    }
}

/// The other way.
fn within(clock: &Timing, t: f64) -> f64 {
    (t - clock.offset) * if clock.speed == 0.0 { 1.0 } else { clock.speed }
}

/// The document's nodes, or a component's, and the clocks they are on.
struct Graph<'a> {
    nodes: &'a BTreeMap<NodeId, Node>,
    component: Option<&'a String>,
    /// What names written in it are marked with, and how its things are told
    /// from another's: the prefix of its instance when there is one only.
    prefix: String,
    /// From the film down; None: it is shown more than once, or not at all.
    clocks: Option<Vec<Timing>>,
}

impl Graph<'_> {
    fn film(&self, t: f64) -> f64 {
        let clocks = self.clocks.as_deref().unwrap_or_default();
        clocks.iter().rev().fold(t, |t, c| outside(&Some(*c), t))
    }

    fn own(&self, film: f64) -> f64 {
        let clocks = self.clocks.as_deref().unwrap_or_default();
        clocks.iter().fold(film, |t, c| within(c, t))
    }
}

/// Every graph of the document, with the one place each is shown at (where a
/// component is shown twice, its figures only see one another's things).
fn graphs(doc: &Document) -> Vec<Graph<'_>> {
    /// Nesting deeper than this is left to flattening.
    const DEPTH: usize = 32;
    type Shown = BTreeMap<String, Vec<(String, Vec<Timing>)>>;
    fn visit(
        doc: &Document,
        nodes: &BTreeMap<NodeId, Node>,
        at: &str,
        clocks: &[Timing],
        depth: usize,
        out: &mut Shown,
    ) {
        for (id, n) in nodes.iter().filter(|(_, n)| doc.components.contains_key(&n.op)) {
            let prefix = format!("{at}{id}/");
            let mut here = clocks.to_vec();
            here.extend(n.timing);
            out.entry(n.op.clone())
                .or_default()
                .push((prefix.clone(), here.clone()));
            if depth < DEPTH {
                visit(doc, &doc.components[&n.op].nodes, &prefix, &here, depth + 1, out);
            }
        }
    }
    let mut shown = Shown::new();
    visit(doc, &doc.nodes, "", &[], 0, &mut shown);
    let whole = Graph {
        nodes: &doc.nodes,
        component: None,
        prefix: String::new(),
        clocks: Some(Vec::new()),
    };
    let mut out = vec![whole];
    for (name, c) in &doc.components {
        let (prefix, clocks) = match shown.get(name).map(Vec::as_slice) {
            Some([(prefix, clocks)]) => (prefix.clone(), Some(clocks.clone())),
            _ => (format!("{name}\u{1}"), None),
        };
        out.push(Graph {
            nodes: &c.nodes,
            component: Some(name),
            prefix,
            clocks,
        });
    }
    out
}

/// The outermost of the transforms that do nothing but place `id`, itself
/// without one: that moves it as the scene sees it.
fn placed<'a>(nodes: &'a BTreeMap<NodeId, Node>, id: &'a NodeId) -> &'a NodeId {
    let mut at = id;
    for _ in 0..nodes.len() {
        let mut readers = nodes.iter().filter(|(_, n)| n.sources().any(|s| s == at));
        match (readers.next(), readers.next()) {
            (Some((id, n)), None) if n.op == "transform" => at = id,
            _ => break,
        }
    }
    at
}

/// What a name in `graph` means: the name of what places it, and the graph and
/// node of that. (Two who name one thing differently mean the same.)
fn thing(graph: &Graph, all: &[Graph], what: &str) -> Option<(String, (String, NodeId))> {
    let of = |nodes: &BTreeMap<NodeId, Node>, name: &str| {
        let node = Name::of(name, nodes)?.node;
        let top = placed(nodes, &node).clone();
        Some((format!("{top}{}", &name[node.len()..]), top))
    };
    match crate::snap::unscoped(what) {
        None => {
            let (name, node) = of(graph.nodes, what)?;
            Some((name, (graph.prefix.clone(), node)))
        }
        Some((prefix, name)) => {
            let (name, node) = match all.iter().find(|g| g.prefix == prefix) {
                Some(g) => of(g.nodes, name)?,
                // (Named in full, whatever is there.)
                None => {
                    let node = name.split(['.', '#']).next().unwrap_or(name);
                    (name.to_string(), node.to_string())
                }
            };
            Some((crate::snap::scoped(prefix, &name), (prefix.to_string(), node)))
        }
    }
}

/// The part a thing is, when that says how it is used.
fn part<'a>(doc: &'a Document, all: &[Graph<'a>], (prefix, node): &(String, NodeId)) -> Option<&'a Component> {
    let g = all.iter().find(|g| g.prefix == *prefix)?;
    used::part_of(doc, g.nodes, node).filter(|c| c.tells())
}

/// A name of `graph` that means the same wherever it is read.
fn full(graph: &Graph, name: &str) -> String {
    match unscoped(name) {
        Some(_) => name.to_string(),
        None => scoped(&graph.prefix, name),
    }
}

/// `doc` with the holds that its figures' doings ask for. None when there are
/// none.
pub fn with_holds(doc: &Document) -> Option<Document> {
    let says = |nodes: &BTreeMap<NodeId, Node>| {
        let of = |n: &Node| n.op == "rig" && n.items.iter().any(is_act);
        nodes.values().any(of)
    };
    if !says(&doc.nodes) && !doc.components.values().any(|c| says(&c.nodes)) {
        return None;
    }
    let fps = doc.format.fps.max(1e-6);
    let graphs = graphs(doc);
    let rigs: Vec<Rigs> = graphs.iter().map(|g| Rigs::of(doc, g, &graphs, fps)).collect();
    let events: Vec<Event> = (0..graphs.len())
        .flat_map(|k| rigs[k].events(doc, k, &graphs))
        .collect();
    let given = handed(&graphs, &rigs, &events);
    let mut out = doc.clone();
    let mut fewer = false;
    for (k, id, act) in given {
        let nodes = match graphs[k].component {
            None => Some(&mut out.nodes),
            Some(name) => out.components.get_mut(name).map(|c| &mut c.nodes),
        };
        if let Some(n) = nodes.and_then(|nodes| nodes.get_mut(id)) {
            let had = n.items.len();
            leave_out(n, |name| name == act);
            fewer |= n.items.len() < had;
        }
    }
    if fewer {
        return with_holds(&out).or(Some(out));
    }
    for (k, g) in graphs.iter().enumerate() {
        let settings = g.component.and_then(|c| doc.components.get(c)).map(|c| &c.params);
        let more = rigs[k].changed(g, k, &events, settings);
        if more.is_empty() {
            continue;
        }
        let nodes = match g.component {
            None => &mut out.nodes,
            Some(name) => match out.components.get_mut(name) {
                Some(c) => &mut c.nodes,
                None => continue,
            },
        };
        nodes.extend(more);
    }
    Some(out)
}

/// What figures say too much of to hand something over: the graph, the figure
/// and the act. Who takes a thing out of a hand comes for it there; held out
/// to the taker's own hand besides, each would wait for the other.
fn handed<'a>(graphs: &[Graph], rigs: &'a [Rigs], events: &[Event]) -> Vec<(usize, &'a str, &'a str)> {
    /// Seconds after something was to be put in a hand in which that takes it.
    const SOON: f64 = 1.0;
    let mut out = Vec::new();
    for (k, g) in graphs.iter().enumerate() {
        for (id, n, rig) in &rigs[k].of {
            for a in (rig.acts.iter()).filter(|a| matches!(a.does, Does::Bring | Does::PutDown) && !a.touches) {
                let Some(to) = a.named.as_deref() else { continue };
                let Some((_, (prefix, them))) = thing(g, graphs, to) else {
                    continue;
                };
                let name = to.rsplit_once('\u{1}').map_or(to, |(_, name)| name);
                if let Some((_, point)) = name.rsplit_once(['.', '#'])
                    && !["hand", "finger", "pen", "grip"].contains(&used::sided(point).0)
                {
                    continue;
                }
                let has = |e: &&Event| {
                    let hand = (0..2).any(|s| e.act.arms[s] && a.arms[s]);
                    (e.graph, e.rig) == (k, id.as_str()) && hand && e.act.does.takes_hold() && e.act.at <= a.at
                };
                let Some(has) = events.iter().filter(has).max_by(|x, y| x.act.at.total_cmp(&y.act.at)) else {
                    continue;
                };
                let ends = match a.does {
                    Does::Bring => a.until + a.after,
                    _ => a.at + SOON,
                };
                let film = |t: f64| g.film(outside(&n.timing, t));
                let (from, until) = (film(a.at - a.before), film(ends));
                let takes = |e: &Event| {
                    let of = &graphs[e.graph];
                    let is_them = match of.prefix.strip_prefix(prefix.as_str()) {
                        Some("") => *placed(of.nodes, &e.rig.to_string()) == them || e.rig == them,
                        Some(inner) => inner.strip_prefix(them.as_str()).is_some_and(|s| s.starts_with('/')),
                        None => false,
                    };
                    is_them && e.act.does == Does::PickUp && e.thing == has.thing && from <= e.film && e.film <= until
                };
                if events.iter().any(takes) {
                    out.push((k, id.as_str(), a.name.as_str()));
                }
            }
        }
    }
    out
}

/// The figures of a graph that do something.
struct Rigs<'a> {
    of: Vec<(&'a NodeId, &'a Node, Rig)>,
    /// Those that are told where what they do goes.
    told: Vec<(NodeId, Node)>,
}

/// The seat of a thing called `name`: the thing, its component, and which of
/// its seats, as what is before `seat` in the point's name, and what after it.
struct Seat<'a> {
    thing: String,
    of: &'a Component,
    before: String,
    after: String,
}

impl<'a> Seat<'a> {
    fn of(doc: &'a Document, graph: &Graph<'a>, all: &[Graph<'a>], name: &str) -> Option<Seat<'a>> {
        let (what, (prefix, node)) = thing(graph, all, name)?;
        let nodes = all.iter().find(|g| g.prefix == prefix)?.nodes;
        let of = used::part_of(doc, nodes, &node)?;
        let (thing, point) = what.rsplit_once('.')?;
        let (before, after) = point.split_once(SEAT)?;
        Some(Seat {
            thing: thing.to_string(),
            of,
            before: before.to_string(),
            after: after.to_string(),
        })
    }

    /// The name of its point `what`, when it has one.
    fn point(&self, what: &str) -> Option<String> {
        let (before, after) = (&self.before, &self.after);
        let names = [format!("{before}{what}{after}"), format!("{before}{what}")];
        names.into_iter().find(|p| self.of.points.contains_key(p))
    }

    /// The way who leans on its back faces, degrees: a line's, whichever way
    /// along it was told (185 is 5).
    fn leans(&self, doc: &Document) -> Option<f64> {
        let (mut c, mut name) = (self.of, self.point(BACK)?);
        // (One that is a point of what is in it is turned as that says.)
        for _ in 0..16 {
            let p = c.points.get(&name)?;
            if let Some(angle) = p.angle {
                return Some((angle + 90.0).rem_euclid(180.0) - 90.0);
            }
            let on = Name::of(p.on.as_deref()?, &c.nodes)?;
            let crate::snap::Part::Point(point) = on.part else {
                return None;
            };
            (c, name) = (used::part_of(doc, &c.nodes, &on.node)?, point);
        }
        None
    }
}

/// Points of places that people stand at, or on. Those before the bar are
/// where one goes who goes to the place itself.
const GROUND: &[&str] = &[
    "stand", "door", "gate", "way_in", "entrance", "porch", "|", "landing", "step", "steps", "spot", "path", "floor",
    "ground", "street", "road", "deck", "bank", "shore", "foot",
];
/// What may follow such a name, or a number.
const WHICH: &[&str] = &[
    "left", "right", "front", "rear", "back", "mid", "middle", "near", "far", "floor", "in", "out",
];
/// Px above where a thing stands a place that people stand at may be: from
/// higher than that it is a door for hands.
const STEPS: f64 = 90.0;

/// Whether people stand at a point called `p`, `high` px above where its thing
/// stands: `stand`, `door_left`, `stand_window`, `kitchen_floor`.
fn is_ground(p: &str, high: f64) -> bool {
    let of = |base: &str| GROUND.contains(&base) && base != "|";
    let which = |s: &str| WHICH.contains(&s) || s.chars().all(|c| c.is_ascii_digit());
    // (The door of a cupboard, say, is for hands.)
    let low = |last: &str| high <= STEPS || !["door", "gate", "step", "steps"].contains(&last);
    let one =
        |p: &str| of(p) || p.starts_with("stand_") || p.rsplit_once('_').is_some_and(|(_, last)| of(last) && low(last));
    one(p) || p.rsplit_once('_').is_some_and(|(base, more)| which(more) && one(base))
}

/// What a figure goes to: the point's name, how it goes there, and what else it
/// is told of that, each by what that is, with a place on it (px).
struct Goal {
    to: String,
    stands: &'static str,
    more: Vec<(&'static str, String, Option<P>)>,
}

impl Goal {
    /// `next`: what it sits down or lies down on once it is there.
    fn of<'a>(doc: &'a Document, graph: &Graph<'a>, all: &[Graph<'a>], name: &str, next: Option<&str>) -> Goal {
        let to = |to: String, stands| Goal {
            to,
            stands,
            more: Vec::new(),
        };
        let near = to(name.to_string(), "near");
        let find = |name: &str| {
            let (prefix, name) = unscoped(name).unwrap_or((graph.prefix.as_str(), name));
            let g = all.iter().find(|g| g.prefix == prefix)?;
            let n = Name::of(name, g.nodes)?;
            Some((used::part_of(doc, g.nodes, &n.node), n, prefix.to_string()))
        };
        let Some((Some(c), n, prefix)) = find(name) else {
            return near;
        };
        // (`name` without its point.)
        let thing = &name[..name.len() - (unscoped(name).map_or(name, |s| s.1).len() - n.node.len())];
        let foot = c.points.get(FOOT).filter(|p| p.on.is_none()).map(|p| p.at[1]);
        let figure = c.nodes.get(&c.output).is_some_and(|n| n.op == "rig");
        let foot = foot.or(figure.then_some(0.0));
        // The ground under a point of it.
        let under = |p: &str| {
            let p = c.points.get(p).filter(|p| p.on.is_none() && p.along.is_none())?;
            Some(("ground", thing.to_string(), Some([p.at[0], foot?])))
        };
        let high = |p: &str| foot.unwrap_or(0.0) - c.points.get(p).map_or(0.0, |p| p.at[1]);
        let seat = |name: &str| {
            let mut out = to(name.to_string(), "seat");
            if let Some(s) = Seat::of(doc, graph, all, name) {
                out.more
                    .extend(s.point(BACK).map(|p| (BACK, format!("{}.{p}", s.thing), None)));
            }
            out.more
                .extend(foot.map(|y| ("ground", thing.to_string(), Some([0.0, y]))));
            out
        };
        match n.part {
            crate::snap::Part::Point(p) if p.contains(SEAT) || p == "lie" => seat(name),
            crate::snap::Part::Point(p) if is_ground(&p, high(&p)) => Goal {
                more: under(&p).into_iter().collect(),
                ..to(name.to_string(), "there")
            },
            crate::snap::Part::Itself => {
                // The seat of it that it is to have.
                if let Some(on) = next
                    && find(on).is_some_and(|(_, m, p)| (m.node, p) == (n.node.clone(), prefix))
                {
                    return seat(on);
                }
                let low = |p: &&&str| {
                    let at = c.points.get(**p);
                    at.is_some_and(|p| foot.is_none_or(|y| p.on.is_some() || y - p.at[1] <= STEPS))
                };
                if let Some(p) = GROUND.iter().take_while(|p| **p != "|").find(low).filter(|_| !figure) {
                    return Goal {
                        more: under(p).into_iter().collect(),
                        ..to(format!("{name}.{p}"), "there")
                    };
                }
                if c.held.is_some() && c.points.contains_key(used::GRIP) {
                    return to(format!("{name}.{}", used::GRIP), "near");
                }
                let sides = || Some((c.points.get("left")?.at[0], c.points.get("right")?.at[0]));
                let Some((l, r)) = c.bounds.map(|b| (b[0], b[2])).or_else(sides) else {
                    return near;
                };
                // (Somebody who sits is where their hips are, their legs before
                // them.)
                let who = c.nodes.get(&c.output).filter(|_| figure).and_then(|n| Rig::of(n).0);
                let hips = who.as_ref().and_then(|w| {
                    let hips = w.bones[*w.parts.legs.first()?].parent?;
                    let sits = w.acts.iter().any(|a| a.way == Some(super::low::Way::Seat));
                    let knees = if sits { w.parts.hip[0] + 1.3 * w.thigh() } else { r };
                    Some((format!("{name}#{}", w.name(hips)), w.parts.hip[1], r.max(knees)))
                });
                let (on, y, r) = hips.unwrap_or_else(|| (name.to_string(), foot.unwrap_or(0.0), r));
                let side = |what, x| (what, on.clone(), Some([x, y]));
                let mut out = to(on.clone(), if figure { "with" } else { "beside" });
                out.more = vec![side("left", l), side("right", r)];
                // (What isn't anybody may stand on a table.)
                let ground = ("ground", name.to_string(), Some([0.0; 2]));
                out.more.extend(figure.then_some(ground));
                out
            }
            _ => near,
        }
    }

    /// Tells a figure's params of it, for what it does by that name.
    fn tell(self, act: &str, params: &mut BTreeMap<String, Param>) {
        if act != POSITION {
            params.insert(format!("{GOES}{act}"), Param::Text(self.to.clone()));
        }
        params.insert(format!("{STANDS}{act}"), Param::Text(self.stands.into()));
        self.also(act, params);
    }

    /// The same of what else there is.
    fn also(self, act: &str, params: &mut BTreeMap<String, Param>) {
        for (what, to, on) in self.more {
            params.insert(format!("{GOES}{act}/{what}"), Param::Text(to));
            if let Some(on) = on {
                params.insert(format!("{ON}{act}/{what}"), Param::Vector(on.to_vec()));
            }
        }
    }
}

impl<'a> Rigs<'a> {
    fn of(doc: &'a Document, graph: &Graph<'a>, all: &[Graph<'a>], fps: f64) -> Rigs<'a> {
        let of: Vec<(&'a NodeId, &'a Node, Rig)> = graph
            .nodes
            .iter()
            .filter(|(_, n)| n.op == "rig" && n.items.iter().any(is_act))
            .filter_map(|(id, n)| Some((id, n, Rig::of(n).0?)))
            .collect();
        let mut told = Vec::new();
        for (id, n, rig) in &of {
            let mut tell = (*n).clone();
            for (k, a) in rig.acts.iter().enumerate() {
                let goes = |a: &Act| matches!(a.does, Does::Go(_));
                // Who goes to a thing goes to its door, before it when it is a
                // seat, beside it.
                if let Some(name) = a.named.as_ref().filter(|_| goes(a)) {
                    let mut then = rig.acts[k + 1..].iter().take_while(|o| !goes(o));
                    let next = then.find(|o| o.way.is_some()).and_then(|o| o.named.as_deref());
                    Goal::of(doc, graph, all, name, next).tell(&a.name, &mut tell.params);
                    continue;
                }
                // (The place it says itself comes first.)
                let taken = a.what.as_ref().filter(|_| a.does == Does::PickUp && a.to.is_none());
                if let Some(to) = a.named.as_ref().or(taken) {
                    tell.params.insert(format!("{GOES}{}", a.name), Param::Text(to.clone()));
                }
                // (Before it goes anywhere it gets up from there; and its feet
                // go there from a seat, when its own ground is out of reach.)
                let there = a.way.is_some() && rig.goes() || a.does == Does::Sit;
                if let Some(name) = a.named.as_ref().filter(|_| there) {
                    let mut goal = Goal::of(doc, graph, all, name, Some(name));
                    goal.more.retain(|m| m.0 == "ground");
                    goal.also(&a.name, &mut tell.params);
                }
                // What it sits on says where its hands and feet go, and how far
                // it leans back.
                let seat = a.named.as_ref().filter(|_| a.does == Does::Sit);
                let Some(seat) = seat.and_then(|s| Seat::of(doc, graph, all, s)) else {
                    continue;
                };
                for what in RESTS.into_iter().chain([BACK]) {
                    if let Some(p) = seat.point(what) {
                        let to = Param::Text(format!("{}.{p}", seat.thing));
                        tell.params.insert(format!("{GOES}{}/{what}", a.name), to);
                    }
                }
                // (Which way that faces doesn't depend on where on a bench it
                // is.)
                let own = seat.of.points.get(&format!("{}{SEAT}{}", seat.before, seat.after));
                if let Some(p) = own.filter(|p| p.on.is_none() && seat.point(BACK).is_some()) {
                    let front = format!("{}/{FRONT}", a.name);
                    tell.params
                        .insert(format!("{GOES}{front}"), Param::Text(seat.thing.clone()));
                    tell.params.insert(format!("{ON}{front}"), Param::Vector(p.at.to_vec()));
                }
                let mut items = tell.items.iter_mut().enumerate();
                if let Some((_, i)) = items.find(|(k, i)| is_act(i) && i.name(*k) == a.name)
                    && !i.params.contains_key("turn")
                    && let Some(turn) = seat.leans(doc)
                {
                    i.params.insert("turn".into(), Param::Number(turn));
                }
            }
            if rig.goes() {
                // Where it starts from may be a step, or a seat; and how far it
                // goes ahead.
                let at = n.params.get(POSITION);
                if let Some(Param::Text(name)) = at.filter(|_| !n.params.contains_key("travel")) {
                    let goal = Goal::of(doc, graph, all, name, None);
                    if goal.to == *name && ["there", "seat"].contains(&goal.stands) {
                        goal.tell(POSITION, &mut tell.params);
                    }
                }
                let own = graph.component.and_then(|c| doc.components.get(c));
                if let Some(b) = own.filter(|c| c.output == **id).and_then(|c| c.bounds) {
                    tell.params.insert(AHEAD.into(), Param::Number(b[2].max(0.0)));
                }
            }
            if tell.params != n.params || rig.goes() {
                let speed = n.timing.map_or(1.0, |t| t.speed.abs());
                tell.params.insert(BEFORE.into(), Param::Number(HALF * speed / fps));
                told.push(((*id).clone(), tell));
            }
        }
        Rigs { of, told }
    }

    /// What its figures do with things.
    fn events(&'a self, doc: &'a Document, k: usize, graphs: &[Graph<'a>]) -> Vec<Event<'a>> {
        let graph = &graphs[k];
        let mut events = Vec::new();
        for (id, n, rig) in &self.of {
            // What each hand has had last.
            let mut has: [Option<String>; 2] = [None, None];
            for a in &rig.acts {
                let takes = match a.does {
                    Does::PickUp | Does::Hold => a.what.clone(),
                    Does::PutDown | Does::Throw => {
                        let had = (0..2).filter(|s| a.arms[*s]).find_map(|s| has[s].clone());
                        a.what.clone().or(had)
                    }
                    _ => None,
                };
                let Some(what) = takes else { continue };
                let Some((what, thing)) = thing(graph, graphs, &what) else {
                    continue;
                };
                if a.does.takes_hold() {
                    for s in (0..2).filter(|s| a.arms[*s]) {
                        has[s] = Some(what.clone());
                    }
                }
                let part = part(doc, graphs, &thing);
                // (It lands on the point of it that goes there, or stands.)
                let left = part.filter(|_| !a.does.takes_hold()).map(|c| {
                    let on = a.named.as_deref().and_then(|s| s.rsplit(['.', '#']).next());
                    let stands = || c.points.contains_key(FOOT).then_some(FOOT);
                    let by = on.and_then(|p| c.goes_to(p)).or_else(stands);
                    let name = by.map_or(thing.1.clone(), |by| format!("{}.{by}", thing.1));
                    match unscoped(&what) {
                        Some((prefix, _)) => scoped(prefix, &name),
                        None => name,
                    }
                });
                let hand = |side: usize| rig.hand(side).map(|b| format!("{id}#{b}"));
                let held = part.and_then(|c| c.held.as_deref());
                let long = (a.lands.unwrap_or(a.at + 0.6) - a.at).max(0.05);
                let at = outside(&n.timing, a.at);
                let side = usize::from(!a.arms[0]);
                events.push(Event {
                    graph: k,
                    rig: id.as_str(),
                    act: a,
                    what,
                    thing,
                    part,
                    left,
                    hand: rig.has_at(side, held).map(|b| format!("{id}#{b}")),
                    other: hand(1).filter(|_| a.arms == [true, true]),
                    at,
                    film: graph.film(at),
                    until: outside(&n.timing, a.until),
                    lands: outside(&n.timing, a.at + long).max(at),
                    scale: rig.num("scale", a.at, 1.0).abs() * (rig.parts.leg + rig.parts.ankle),
                });
            }
        }
        events
    }

    /// The nodes of its graph that change, and lists of holds. `all`: what
    /// every figure of the film does. `settings`: those of the graph's
    /// component.
    fn changed<'e>(
        &self,
        graph: &Graph,
        k: usize,
        all: &[Event<'e>],
        settings: Option<&BTreeMap<String, Param>>,
    ) -> Vec<(NodeId, Node)> {
        let mut lists: BTreeMap<String, Vec<Item>> = BTreeMap::new();
        let after = |e: &Event, o: &Event| {
            o.thing == e.thing
                && (o.film > e.film || o.film == e.film && !std::ptr::eq(o, e) && !o.act.does.takes_hold())
        };
        // The next thing that happens to it, and when: its figure may have it as it does
        // for longer (`same`), however often it picks that up.
        let next = |e: &Event<'e>, same: fn(&Event<'e>, &Event<'e>) -> bool| {
            let mut last = e;
            loop {
                let of = all.iter().filter(|o| after(last, o));
                let of = of.filter(|o| o.act.does.takes_hold() || (o.graph, o.rig) == (e.graph, e.rig));
                let at = |o: &Event| if o.graph == k { o.at } else { graph.own(o.film) };
                let next = of.min_by(|a, b| at(a).total_cmp(&at(b)));
                match next.filter(|o| o.goes_on(all).is_some_and(|p| std::ptr::eq(p, last)) && same(o, last)) {
                    Some(o) => last = o,
                    None => return (next.map_or(f64::INFINITY, at), next, last.until),
                }
            }
        };
        for e in all.iter().filter(|e| e.graph == k) {
            let mut line = |id: String, what: &str, to: Param, (from, until): (f64, f64), more: &[(&str, Param)]| {
                let mut params: BTreeMap<String, Param> = [
                    ("what".to_string(), Param::Text(what.to_string())),
                    ("to".to_string(), to),
                ]
                .into();
                if from.is_finite() {
                    params.insert("from".into(), Param::Number(from));
                }
                if until.is_finite() {
                    params.insert("until".into(), Param::Number(until));
                }
                params.extend(more.iter().map(|(k, v)| (k.to_string(), v.clone())));
                lists.entry(format!("{}{THINGS}", e.rig)).or_default().push(Item {
                    id: Some(id),
                    params,
                    ..Default::default()
                });
            };
            let id = e.act.label();
            // (Left by another point than it is held by.)
            let what = e.left.as_ref().unwrap_or(&e.what);
            match e.act.does {
                Does::PickUp | Does::Hold => {
                    let was = e.goes_on(all);
                    if let Some(hand) = e.hand.as_ref().filter(|_| !was.is_some_and(|o| e.as_in(o))) {
                        let (next, _, until) = next(e, |a, b| a.as_in(b));
                        // (Put down on a spot, it stays where the hand left it.)
                        let left = |o: &&Event| {
                            after(e, o)
                                && o.act.does == Does::PutDown
                                && o.act.named.is_none()
                                && o.left.is_none()
                                && (o.graph, o.rig) == (e.graph, e.rig)
                                && (o.at - next).abs() < 1e-9
                        };
                        let stay = Param::Text("stay".into());
                        let more: &[(&str, Param)] = match all.iter().any(|o| left(&o)) {
                            true => &[("then", stay)],
                            false => &[],
                        };
                        let span = (e.at, next.min(until));
                        line(id.clone(), what, Param::Text(hand.clone()), span, more);
                    }
                    // The other hand has it by a point of its own.
                    let has = e.part.is_some_and(|c| c.points.contains_key(GRIP_FAR));
                    let other = e.other.as_ref().filter(|_| has && e.hand.is_some());
                    if let Some(other) = other.filter(|_| !was.is_some_and(|o| e.both_as_in(o))) {
                        let node = &e.thing.1;
                        let by = match unscoped(&e.what) {
                            Some((prefix, _)) => scoped(prefix, &format!("{node}.{GRIP_FAR}")),
                            None => format!("{node}.{GRIP_FAR}"),
                        };
                        let seconds = |s: f64| Param::Number(s);
                        // (One that had it goes there just after the first has it; one that
                        // has it alone next goes to where that has it.)
                        let over = was.is_some_and(|o| o.act.has == [false, true]);
                        let (before, late) = if over { (OVER - JUST, OVER) } else { (0.6, 0.0) };
                        let (at, then, until) = next(e, |a, b| a.both_as_in(b));
                        let alone = then.filter(|o| o.goes_on(all).is_some() && o.act.has == [false, true]);
                        let until = match alone {
                            Some(o) => outside(&graph.nodes[o.rig].timing, o.act.at - o.act.before),
                            None => at.min(until),
                        };
                        let more = [("before", seconds(before)), ("after", seconds(0.4))];
                        let span = (e.at + late, until.max(e.at + late));
                        for (k, span) in both(&graph.nodes[e.rig], span).into_iter().enumerate() {
                            let id = match k {
                                0 => format!("{id}, far"),
                                k => format!("{id}, far {}", k + 1),
                            };
                            line(id, other, Param::Text(by.clone()), span, &more);
                        }
                    }
                }
                Does::PutDown => {
                    // (Put down on a place, it stays where the hand left it.)
                    let place = e.act.to.as_ref().filter(|_| e.left.is_some());
                    let along = e.act.along.iter().map(|p| ("along", p.clone()));
                    let more: Vec<(&str, Param)> = along.collect();
                    let span = (e.at, next(e, |a, b| a.as_in(b)).0);
                    if let Some(on) = &e.act.named {
                        line(id, what, Param::Text(on.clone()), span, &more);
                    } else if let Some(on) = place {
                        line(id, what, on.clone(), span, &more);
                    }
                }
                Does::Throw => {
                    let to = match (&e.act.named, &e.act.to) {
                        (Some(s), _) => Param::Text(s.clone()),
                        (None, Some(p)) => p.clone(),
                        (None, None) => continue,
                    };
                    // Whoever takes it sooner has it by then.
                    let next = next(e, |a, b| a.as_in(b)).0;
                    let lands = e.lands.min(next).max(e.at + JUST);
                    let long = lands - e.at;
                    // As high as it falls in that time, for a figure 0.9 m to
                    // the hip.
                    let falls = 9.81 * e.scale / 0.9 * long * long / 8.0;
                    let arc = Param::Number(e.act.arc.unwrap_or(falls));
                    // (Taken just as it lands, it is there for a moment, or
                    // that would be a hold that ends as it begins.)
                    let until = match next <= lands + JUST {
                        true => lands + JUST,
                        false => next,
                    };
                    let more = [("before", Param::Number(long)), ("arc", arc)];
                    line(id, what, to, (lands, until), &more);
                }
                _ => {}
            }
        }
        let list = |items: Vec<Item>| Node {
            op: "snap".into(),
            items,
            ..Default::default()
        };
        let lists: Vec<(NodeId, Node)> = lists.into_iter().map(|(id, items)| (id, list(items))).collect();
        let mut out = self.told.clone();
        for e in all.iter().filter(|e| e.graph == k) {
            let mut tell = |k: &str, v: Param| {
                let n = match out.iter_mut().find(|(id, _)| id == e.rig) {
                    Some((_, n)) => n,
                    None => {
                        out.push((e.rig.to_string(), graph.nodes[e.rig].clone()));
                        &mut out.last_mut().expect("just put there").1
                    }
                };
                n.params.insert(format!("{k}{}", e.act.name), v);
            };
            if let (Does::PutDown, Some(left)) = (e.act.does, &e.left) {
                tell(HELD_BY, Param::Text(full(graph, &e.what)));
                tell(LEFT_BY, Param::Text(full(graph, left)));
                if let (None, Some(to)) = (&e.act.named, &e.act.to) {
                    tell(GOES, to.clone());
                }
            }
            if let Some(had) = e.goes_on(all) {
                let hands = match had.act.has {
                    [true, true] => "both",
                    [true, false] => "near",
                    _ => "far",
                };
                tell(HAS, Param::Text(hands.into()));
            }
            // (How it holds that is a setting it has.)
            let word = e.part.and_then(|c| c.held.as_ref()).filter(|_| e.act.does.takes_hold());
            let side = if e.act.arms[0] { "near" } else { "far" };
            let has = |own: String| settings.is_some_and(|s| s.contains_key(&own));
            if word.is_some_and(|held| used::places(held, side).any(has)) {
                tell(POSED, Param::Bool(true));
            }
        }
        grip(graph.nodes, &lists, &mut out);
        out.extend(lists);
        out
    }
}

/// Tells hands with art for it when something is stuck to them, or they to
/// something.
fn grip(nodes: &BTreeMap<NodeId, Node>, lists: &[(NodeId, Node)], out: &mut Vec<(NodeId, Node)>) {
    let mut spans: BTreeMap<(NodeId, String), Vec<(f64, f64)>> = BTreeMap::new();
    let written = nodes.iter().filter(|(_, n)| crate::snap::is_list(n) && n.op == "snap");
    for (id, n) in written.chain(lists.iter().map(|(id, n)| (id, n))) {
        for h in crate::snap::Hold::all(id, n).0 {
            let to = match &h.to {
                crate::snap::To::Named(s) => Some(s.as_str()),
                crate::snap::To::Place(_) => None,
            };
            for name in to.into_iter().chain([h.what.as_str()]) {
                let Some(name) = Name::of(name, nodes) else { continue };
                let (crate::snap::Part::Item(bone) | crate::snap::Part::Point(bone)) = name.part else {
                    continue;
                };
                let rig = nodes.get(&name.node).filter(|n| n.op == "rig");
                let has = |n: &Node| {
                    let named = |(k, i): (usize, &Item)| i.name(k) == bone && i.with.is_some();
                    n.items.iter().enumerate().any(named) && !n.params.contains_key(&format!("grip_{bone}"))
                };
                if rig.is_some_and(has) {
                    spans
                        .entry((name.node, bone))
                        .or_default()
                        .push((h.when.from, h.when.until));
                }
            }
        }
    }
    for ((id, bone), mut all) in spans {
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let clock = nodes[&id].timing;
        // In the figure's own seconds.
        let own = |t: f64| clock.map_or(t, |c| (t - c.offset) * if c.speed == 0.0 { 1.0 } else { c.speed });
        let key = |t: f64, v: f64| crate::Key {
            t,
            v: vec![v],
            ease: crate::Ease::Hold,
            ease_in: crate::Ease::Linear,
            cue: None,
        };
        let mut keys = vec![key(-1e6, 0.0)];
        for (from, until) in all {
            keys.push(key(own(from).max(-1e5), 1.0));
            if until.is_finite() {
                keys.push(key(own(until), 0.0));
            }
        }
        keys.sort_by(|a, b| a.t.total_cmp(&b.t));
        let told = match out.iter_mut().find(|(n, _)| *n == id) {
            Some((_, n)) => n,
            None => {
                out.push((id.clone(), nodes[&id].clone()));
                &mut out.last_mut().expect("just put there").1
            }
        };
        told.params.insert(format!("grip_{bone}"), Param::keyed(keys));
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::person;
    use super::*;

    #[test]
    fn places_to_stand_go_by_their_names() {
        for p in [
            "stand",
            "door",
            "door_left",
            "gate_2",
            "stand_window",
            "stand_fire_left",
            "far_bank",
            "kitchen_floor",
            "tower_door",
        ] {
            assert!(is_ground(p, 0.0), "{p}");
        }
        // What is at a door is for hands, and so is one high up.
        for p in ["door_knob", "gate_handle", "seat", "understand", "door_stand_by"] {
            assert!(!is_ground(p, 0.0), "{p}");
        }
        assert!(!is_ground("fridge_door", 150.0) && is_ground("river_bank", 150.0) && is_ground("door", 150.0));
    }

    fn doc(acts: &[(&str, &str)]) -> Document {
        let mut d = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":25,"duration":9},"output":"log",
               "nodes":{"log":{"op":"solid"},"table":{"op":"solid"}}}"#,
        )
        .unwrap();
        for (id, items) in acts {
            let mut n = person("");
            n.items.extend(serde_json::from_str::<Vec<Item>>(items).unwrap());
            d.nodes.insert(id.to_string(), n);
        }
        d
    }

    #[test]
    fn who_takes_a_thing_from_a_hand_comes_for_it() {
        let acts = |d: &Document, who: &str| {
            let does = |i: &Item| match i.params.get("do") {
                Some(Param::Text(s)) => Some(s.clone()),
                _ => None,
            };
            d.nodes[who].items.iter().filter_map(does).collect::<Vec<_>>()
        };
        let film = |gives: &str, takes: f64| {
            let man = format!(r#"[{{"do":"pick_up","what":"log","at":1}},{gives}]"#);
            let woman = format!(r#"[{{"do":"pick_up","what":"log","at":{takes}}}]"#);
            with_holds(&doc(&[("man", &man), ("woman", &woman)])).unwrap()
        };
        let plain = film(r#"{"do":"walk","to":[400,0],"at":3}"#, 5.0);
        // Held out to the hand that takes it then, put in it, or by her name.
        for gives in [
            r#"{"do":"bring","to":"woman.hand_near","at":4.6,"until":5}"#,
            r#"{"do":"bring","what":"log","to":"woman#hand_near","at":4.6}"#,
            r#"{"do":"bring","to":"woman","at":4.6,"until":5.4}"#,
            r#"{"do":"put_down","to":"woman.hand_near","at":4.8}"#,
        ] {
            let d = film(&format!(r#"{{"do":"walk","to":[400,0],"at":3}},{gives}"#), 5.0);
            assert_eq!(acts(&d, "man"), ["pick_up", "walk"], "{gives}");
            assert_eq!(lines(&d, "man/things"), lines(&plain, "man/things"), "{gives}");
        }
        // Shown to her, brought elsewhere, or taken another time, it is as
        // it was said.
        for (gives, takes) in [
            (r#"{"do":"bring","to":"woman.hand_near","at":2,"until":3}"#, 5.0),
            (r#"{"do":"bring","to":"woman.mouth","at":4.6,"until":5}"#, 5.0),
            (r#"{"do":"touch","to":"woman.hand_near","at":4.6,"until":5}"#, 5.0),
            (r#"{"do":"put_down","to":"table.top","at":4.8}"#, 5.0),
            (r#"{"do":"put_down","to":"woman.hand_near","at":4.8}"#, 7.0),
        ] {
            assert_eq!(acts(&film(gives, takes), "man").len(), 2, "{gives}");
        }
    }

    /// The lines of a list, as one text each.
    fn lines(d: &Document, list: &str) -> Vec<String> {
        let text = |i: &Item| {
            let of = |k: &str| match i.params.get(k) {
                Some(Param::Text(s)) => s.clone(),
                Some(p) => p.eval(0.0).map_or(String::new(), |v| format!("{v:?}")),
                None => "-".into(),
            };
            ["what", "to", "from", "until", "before", "arc"].map(of).join(" ")
        };
        d.nodes[list].items.iter().map(text).collect()
    }

    #[test]
    fn what_is_picked_up_is_stuck_to_the_hand_until_it_is_let_go() {
        let d = doc(&[(
            "man",
            r#"[{"id":"take","do":"pick_up","what":"log.grip","at":2},{"do":"put_down","at":4,"to":"table.top"},
                {"id":"again","do":"pick_up","what":"log","at":6,"to":[40,-80]},{"do":"throw","at":8,"to":[300,0],"lands":8.5,"arc":50}]"#,
        )]);
        let x = with_holds(&d).unwrap();
        assert_eq!(
            lines(&x, "man/things"),
            [
                "log.grip man#fore [2.0] [4.0] - -",
                "log.grip table.top [4.0] [6.0] - -",
                "log man#fore [6.0] [8.0] - -",
                "log [300.0, 0.0] [8.5] - [0.5] [50.0]",
            ]
        );
        let ids = |d: &Document| -> Vec<String> {
            let (holds, _) = crate::snap::Hold::all("man/things", &d.nodes["man/things"]);
            holds.into_iter().map(|h| h.id).collect()
        };
        assert_eq!(ids(&x), ["man#take", "man#put_down@4", "man#again", "man#throw@8"]);
        // The hand goes to what it takes, and where it puts it.
        let of = |k: &str| match &x.nodes["man"].params[k] {
            Param::Text(s) => s.clone(),
            p => format!("{:?}", p.eval(0.0)),
        };
        assert_eq!(of("do_to_take"), "log.grip");
        assert!(
            x.nodes["man"]
                .params
                .keys()
                .any(|k| k.starts_with("do_to_") && of(k) == "table.top")
        );
        assert!(!x.nodes["man"].params.contains_key("do_to_again"));
        // (It is a fist while it has it.)
        let mut d = d;
        let bones = &mut d.nodes.get_mut("man").unwrap().items;
        bones.iter_mut().find(|i| i.id.as_deref() == Some("fore")).unwrap().with = Some("table".into());
        let x = with_holds(&d).unwrap();
        let r = Rig::of(&x.nodes["man"]).0.unwrap();
        let grips = ROOT + PER_BONE * r.bones().count();
        for (t, fist) in [
            (1.9, false),
            (2.1, true),
            (3.9, true),
            (4.1, false),
            (7.0, true),
            (8.1, false),
        ] {
            let all = r.at(t);
            assert_eq!((all[grips] == 0.0, all[grips + 2] == 1.0), (fist, fist), "at {t}");
        }
        // Nothing is named: nothing is held.
        let d = doc(&[("man", r#"[{"do":"pick_up","at":2,"to":[40,-80]},{"do":"sit","at":5}]"#)]);
        assert_eq!(with_holds(&d).unwrap().nodes.len(), d.nodes.len());
        assert!(with_holds(&doc(&[("man", "[]")])).is_none());
    }

    #[test]
    fn a_thing_that_says_how_it_is_held_is_left_standing_and_both_hands_have_it() {
        let mut d = doc(&[(
            "man",
            r#"[{"id":"arm_far","parent":"torso","pivot":[0,-150]},
                {"id":"fore_far","parent":"arm_far","pivot":[0,-120],"tip":[0,-90]},
                {"do":"hold","what":"sack.grip","arm":"both"},{"do":"put_down","at":1,"to":"table.top","along":0.2},
                {"id":"take","do":"pick_up","what":"hat.grip","at":2},{"id":"on","do":"put_down","at":3,"to":"man.head"},
                {"do":"pick_up","what":"hat.grip","at":4},{"id":"by","do":"put_down","at":5,"to":[90,0]}]"#,
        )]);
        let part = |text: &str| -> Component { serde_json::from_str(text).unwrap() };
        let sack = r#"{"output":"a","nodes":{"a":{"op":"solid"}},"held":"load",
            "points":{"grip":[0,-8],"grip_far":[9,-8],"foot":[0,0]}}"#;
        let hat = r#"{"output":"a","nodes":{"a":{"op":"solid"}},"held":"tool","points":{"grip":[4,-1],"head":[0,3]}}"#;
        d.components = [("sack".to_string(), part(sack)), ("hat".to_string(), part(hat))].into();
        for id in ["sack", "hat"] {
            let node = Node {
                op: id.into(),
                ..Default::default()
            };
            d.nodes.insert(id.into(), node);
        }
        let x = with_holds(&d).unwrap();
        assert_eq!(
            lines(&x, "man/things"),
            [
                "sack.grip man#fore - [1.0] - -",
                "man#fore_far sack.grip_far - [1.0] [0.6] -",
                "sack.foot table.top [1.0] - - -",
                "hat.grip man#fore [2.0] [3.0] - -",
                // (Where a point of its own goes, it is left by that.)
                "hat.head man.head [3.0] [4.0] - -",
                "hat.grip man#fore [4.0] [5.0] - -",
                // (Else by where it stands.)
                "hat [90.0, 0.0] [5.0] - - -",
            ]
        );
        assert_eq!(x.nodes["man/things"].items[2].params["along"], Param::Number(0.2));
        let said = |k: &str| match &x.nodes["man"].params[k] {
            Param::Text(s) => s.replace('\u{2}', "|"),
            p => format!("{:?}", p.eval(0.0).unwrap()),
        };
        assert_eq!(said("do_held_on"), "||hat.grip");
        assert_eq!(said("do_left_on"), "||hat.head");
        assert_eq!(
            (said("do_left_by"), said("do_to_by")),
            ("||hat".into(), "[90.0, 0.0]".into())
        );
        assert!(!x.nodes["man"].params.contains_key("do_held_take"));
    }

    /// One that has a thing and takes it again, or with its other hand (too), goes on with
    /// it: a hand has it by one line for as long as it has it the same way, and only one
    /// that hasn't goes for it.
    #[test]
    fn a_hand_has_what_it_has_until_that_is_let_go() {
        let film = |acts: &str| {
            let mut d = doc(&[(
                "man",
                &format!(
                    r#"[{{"id":"arm_far","parent":"torso","pivot":[0,-150]}},
                    {{"id":"fore_far","parent":"arm_far","pivot":[0,-120],"tip":[0,-90]}},{acts}]"#
                ),
            )]);
            let sack = r#"{"output":"a","nodes":{"a":{"op":"solid"}},"held":"load","points":{"grip":[0,-8],"grip_far":[9,-8]}}"#;
            d.components = [("sack".to_string(), serde_json::from_str(sack).unwrap())].into();
            let node = Node {
                op: "sack".into(),
                ..Default::default()
            };
            d.nodes.insert("sack".into(), node);
            with_holds(&d).unwrap()
        };
        let take = |id: &str, arm: &str, at: f64| {
            format!(r#"{{"id":"{id}","do":"pick_up","what":"sack.grip","arm":"{arm}","at":{at}}}"#)
        };
        let puts = r#"{"do":"put_down","at":8,"to":"table.top"}"#;
        let [near, far] = ["sack.grip man#fore", "sack.grip man#fore_far"];
        let (both, put) = ("man#fore_far sack.grip_far", "sack table.top [8.0] - - -");
        let takes = |arms: &[&str]| -> (Vec<String>, Vec<Act>) {
            let all: Vec<String> = arms
                .iter()
                .enumerate()
                .map(|(k, arm)| take(&format!("t{k}"), arm, 1.0 + k as f64))
                .collect();
            let x = film(&format!("{},{puts}", all.join(",")));
            (lines(&x, "man/things"), Rig::of(&x.nodes["man"]).0.unwrap().acts)
        };
        let line = |s: &str, from: f64, until: f64, before: &str| format!("{s} [{from:?}] [{until:?}] {before} -");
        for (arms, want, goes) in [
            (&["near"][..], vec![line(near, 1.0, 8.0, "-")], vec![[true, false]]),
            (
                &["near", "near", "near"],
                vec![line(near, 1.0, 8.0, "-")],
                vec![[true, false], [false; 2], [false; 2]],
            ),
            (
                &["both", "both"],
                vec![line(near, 1.0, 8.0, "-"), line(both, 1.0, 8.0, "[0.6]")],
                vec![[true; 2], [false; 2]],
            ),
            // The other one comes to it, and lets go of it.
            (
                &["near", "both", "near", "both"],
                vec![
                    line(near, 1.0, 8.0, "-"),
                    line(both, 2.0, 3.0, "[0.6]"),
                    line(both, 4.0, 8.0, "[0.6]"),
                ],
                vec![[true, false], [false, true], [false; 2], [false, true]],
            ),
            // It has it alone from then on, by the grip.
            (
                &["near", "far", "far"],
                vec![line(near, 1.0, 2.0, "-"), line(far, 2.0, 8.0, "-")],
                vec![[true, false], [false, true], [false; 2]],
            ),
            // (And goes over to where it has it besides, half a second each way.)
            (
                &["far", "both"],
                vec![
                    line(far, 1.0, 2.0, "-"),
                    line(near, 2.0, 8.0, "-"),
                    line(both, 2.5, 8.0, "[0.499]"),
                ],
                vec![[false, true], [true, false]],
            ),
        ] {
            let (lines, acts) = takes(arms);
            assert_eq!(lines, [&want[..], &[put.to_string()]].concat(), "{arms:?}");
            let went: Vec<_> = acts.iter().take(arms.len()).map(|a| a.arms).collect();
            assert_eq!(went, goes, "{arms:?}");
        }
        // One that has it besides goes to have it alone.
        let (lines, acts) = takes(&["both", "far"]);
        assert_eq!(acts[1].arms, [false, true]);
        let leaves = 2.0 - acts[1].before;
        let want = [
            line(near, 1.0, 2.0, "-"),
            line(both, 1.0, leaves, "[0.6]"),
            line(far, 2.0, 8.0, "-"),
        ];
        assert_eq!(lines, [&want[..], &[put.to_string()]].concat());
        // Put down, or taken by the other end, it is taken as ever.
        let again = film(&format!(
            r#"{},{{"do":"put_down","at":3,"to":"table.top"}},{}"#,
            take("one", "near", 1.0),
            take("two", "near", 5.0)
        ));
        let want = [
            line(near, 1.0, 3.0, "-"),
            "sack table.top [3.0] [5.0] - -".into(),
            format!("{near} [5.0] - - -"),
        ];
        assert_eq!(super::tests::lines(&again, "man/things"), want);
        let other = film(&format!(
            r#"{},{{"id":"two","do":"pick_up","what":"sack.grip_far","at":3}}"#,
            take("one", "near", 1.0)
        ));
        let want = [line(near, 1.0, 3.0, "-"), "sack.grip_far man#fore [3.0] - - -".into()];
        assert_eq!(super::tests::lines(&other, "man/things"), want);
    }

    /// It puts down and throws what it has with the hand that has that; when both do, the
    /// other one lets go of it then too.
    #[test]
    fn who_has_it_puts_it_down() {
        let rig = |acts: &str| {
            let d = doc(&[(
                "man",
                &format!(
                    r#"[{{"id":"arm_far","parent":"torso","pivot":[0,-150]}},
                    {{"id":"fore_far","parent":"arm_far","pivot":[0,-120],"tip":[0,-90]}},{acts}]"#
                ),
            )]);
            let x = with_holds(&d).unwrap();
            (lines(&x, "man/things"), Rig::of(&x.nodes["man"]).0.unwrap())
        };
        let take =
            |what: &str, arm: &str, at: f64| format!(r#"{{"do":"pick_up","what":"{what}","arm":"{arm}","at":{at}}},"#);
        let two = |near: &str, far: &str| take(near, "near", 1.0) + &take(far, "far", 2.0);
        let puts = |more: &str| format!(r#"{{"do":"put_down",{more}"at":5,"to":[90,0]}}"#);
        let throws = r#"{"do":"throw","at":5,"to":[300,0],"lands":5.5}"#.to_string();
        let (none, near, far) = ([false; 2], [true, false], [false, true]);
        // What it takes; how that is let go, by which hand, of what; what has something
        // after that.
        for (takes, lets_go, by, of, has) in [
            (take("log", "near", 1.0), puts(""), near, "log", none),
            (take("log", "far", 1.0), puts(""), far, "log", none),
            (take("log", "far", 1.0), throws, far, "log", none),
            (take("log", "both", 1.0), puts(""), near, "log", none),
            (take("log", "both", 1.0), puts(r#""arm":"far","#), far, "log", none),
            // The near one, of two; unless the other one's is named, or the hand is.
            (two("log", "table"), puts(""), near, "log", far),
            (two("log", "table"), puts(r#""what":"table","#), far, "table", near),
            (two("log", "table"), puts(r#""arm":"far","#), far, "table", near),
            // The far one has it alone by then, or the near one nothing any more.
            (
                take("log", "both", 1.0) + &take("log", "far", 2.0),
                puts(""),
                far,
                "log",
                none,
            ),
            (
                take("log", "far", 1.0) + r#"{"do":"pick_up","what":"table","at":2,"until":3},"#,
                puts(""),
                far,
                "log",
                none,
            ),
        ] {
            let (lines, rig) = rig(&format!("{takes}{lets_go}"));
            assert_eq!(rig.acts.last().unwrap().arms, by, "{takes}{lets_go}");
            let until: Vec<_> = lines.iter().filter(|l| l.contains("[5.0]")).collect();
            assert!(
                until.len() == 1 && until[0].starts_with(&format!("{of} ")),
                "{takes}{lets_go}: {lines:?}"
            );
            let busy = [0, 1].map(|side| rig.busy(side, 7.0) > 0.5);
            assert_eq!(busy, has, "{takes}{lets_go}");
        }
    }

    /// The other hand lets go of what the first has at an ear, and only then.
    #[test]
    fn one_hand_has_what_is_at_an_ear() {
        let far = |more: &str| {
            let mut d = doc(&[(
                "man",
                &format!(
                    r#"[{{"id":"arm_far","parent":"torso","pivot":[0,-150]}},
                    {{"id":"fore_far","parent":"arm_far","pivot":[0,-120],"tip":[0,-90]}},
                    {{"do":"hold","what":"sack.grip","arm":"both"}},{{"do":"put_down","at":8,"to":"table.top"}}{more}]"#
                ),
            )]);
            let sack = r#"{"output":"a","nodes":{"a":{"op":"solid"}},"held":"load","points":{"grip":[0,-8],"grip_far":[9,-8]}}"#;
            d.components = [("sack".to_string(), serde_json::from_str(sack).unwrap())].into();
            let node = Node {
                op: "sack".into(),
                ..Default::default()
            };
            d.nodes.insert("sack".into(), node);
            let x = with_holds(&d).unwrap();
            let all = lines(&x, "man/things").into_iter();
            all.filter(|l| l.starts_with("man#fore_far")).collect::<Vec<_>>()
        };
        let all_the_time = ["man#fore_far sack.grip_far - [8.0] [0.6] -"];
        assert_eq!(far(""), all_the_time);
        assert_eq!(
            far(r#",{"do":"bring","to":"man.mouth","at":2,"until":3}"#),
            all_the_time
        );
        let brings = |to: &str, at: f64| {
            format!(
                r#",{{"do":"bring","to":"{to}","at":{at},"until":{},"before":0.5,"after":0.25}}"#,
                at + 1.0
            )
        };
        assert_eq!(
            far(&(brings("man.ear", 2.0) + &brings("man.ear_near", 5.0))),
            [
                "man#fore_far sack.grip_far - [1.5] [0.6] -",
                "man#fore_far sack.grip_far [3.25] [4.5] [0.6] -",
                "man#fore_far sack.grip_far [6.25] [8.0] [0.6] -",
            ]
        );
    }

    /// What a seat's own points say of who sits there.
    #[test]
    fn a_seat_says_how_it_is_sat_on() {
        let part = |text: &str| -> Component { serde_json::from_str(text).unwrap() };
        let nodes = r#""output":"a","nodes":{"a":{"op":"solid"},"b":{"op":"bench"}}"#;
        let bench = r#"{"output":"a","nodes":{"a":{"op":"solid"}},"points":{"foot":[0,0],"seat":[0,-90],"seat_2":[60,-90],
            "back":{"at":[-40,-150],"angle":168},"hand_near":[30,-130],"hand_near_2":[90,-130],"foot_near":[40,-10]}}"#;
        let yard = format!(
            r#"{{{nodes},"points":{{"bench_seat":{{"on":"b.seat"}},"bench_back":{{"on":"b.back"}},"foot_far":[1,1],
            "bench_foot_far":{{"on":"b.foot_near"}}}}}}"#
        );
        let said = |sit: &str| {
            let mut d = doc(&[("man", &format!(r#"[{{"id":"s","do":"sit",{sit}}}]"#))]);
            d.components = [("bench".to_string(), part(bench)), ("yard".to_string(), part(&yard))].into();
            for (id, op) in [("bench1", "bench"), ("yard", "yard")] {
                let node = Node {
                    op: op.into(),
                    ..Default::default()
                };
                d.nodes.insert(id.into(), node);
            }
            let n = with_holds(&d).unwrap().nodes["man"].clone();
            let turn = n.items.last().unwrap().params.get("turn").and_then(|p| p.eval(0.0));
            let mut out: Vec<String> = (n.params.iter())
                .filter_map(|(k, v)| match v {
                    Param::Text(s) => Some(format!("{} {s}", k.strip_prefix("do_to_s/")?)),
                    _ => None,
                })
                .collect();
            out.extend(turn.map(|v| format!("{}", v[0])));
            out
        };
        assert_eq!(
            said(r#""to":"bench1.seat""#),
            [
                "back bench1.back",
                "foot_near bench1.foot_near",
                "front bench1",
                "ground bench1",
                "hand_near bench1.hand_near",
                "-12"
            ]
        );
        assert_eq!(
            said(r#""to":"bench1.seat_2","turn":3"#),
            [
                "back bench1.back",
                "foot_near bench1.foot_near",
                "front bench1",
                "ground bench1",
                "hand_near bench1.hand_near_2",
                "3"
            ]
        );
        // (Of a scene's own, not what else it has points for.)
        assert_eq!(
            said(r#""to":"yard.bench_seat""#),
            ["back yard.bench_back", "foot_far yard.bench_foot_far", "-12"]
        );
        assert_eq!(said(r#""to":"bench1""#), ["ground bench1"]);
    }

    /// Who goes to a thing named alone goes to its door, before it when it is
    /// to sit there, beside it, to where a hand gets to it.
    #[test]
    fn a_thing_says_how_to_go_to_it() {
        let solid = r#""output":"a","nodes":{"a":{"op":"solid"}}"#;
        let parts = [
            (
                "house",
                r#""points":{"foot":[0,0],"door":[60,-40],"sign":[80,-300],"knob_door":[0,0],"door_knob":[70,-120]}"#,
            ),
            (
                "cupboard",
                r#""bounds":[-50,-400,60,0],"points":{"foot":[5,0],"door":[0,-200]}"#,
            ),
            ("room", r#""points":{"door":[400,-60],"floor":[0,0]}"#),
            (
                "chair",
                r#""bounds":[-40,-170,40,0],"points":{"foot":[0,0],"seat":[0,-90],"back":[-40,-160]}"#,
            ),
            ("cup", r#""held":"cup","points":{"grip":[0,-9],"foot":[0,0]}"#),
        ];
        let somebody = r#"{"output":"r","nodes":{"r":{"op":"rig"}},"rest":"r","bounds":[-50,-350,50,0],"points":{"head":[0,-300]}}"#;
        let said = |does: &str| {
            let mut d = doc(&[("man", &format!("[{does}]"))]);
            for (name, more) in parts {
                let c: Component = serde_json::from_str(&format!("{{{solid},{more}}}")).unwrap();
                d.components.insert(name.into(), c);
            }
            d.components
                .insert("wife".into(), serde_json::from_str(somebody).unwrap());
            for (id, op) in parts
                .iter()
                .map(|p| (p.0, p.0))
                .chain([("ann", "wife"), ("box", "solid")])
            {
                let node = Node {
                    op: op.into(),
                    ..Default::default()
                };
                d.nodes.insert(format!("{id}1"), node);
            }
            let n = with_holds(&d).unwrap().nodes["man"].clone();
            let mut out = Vec::new();
            for (k, v) in &n.params {
                let v = match v {
                    Param::Text(s) => s.clone(),
                    p => format!("{:?}", p.eval(0.0).unwrap()),
                };
                if let Some(k) = k.strip_prefix("do_").filter(|k| *k != "before") {
                    out.push(format!("{k} {v}"));
                }
            }
            out.join(", ")
        };
        let to = |to: &str| said(&format!(r#"{{"id":"w","do":"walk","to":"{to}","at":3}}"#));
        assert_eq!(
            to("house1"),
            "on_w/ground [60.0, 0.0], stands_w there, to_w house1.door, to_w/ground house1"
        );
        assert_eq!(to("house1.door"), to("house1"));
        // (No place to stand at: as near as a hand needs.)
        for name in ["house1.sign", "house1.door_knob", "box1", "ann1.head"] {
            assert_eq!(to(name), format!("stands_w near, to_w {name}"));
        }
        // A cupboard's door is no way in.
        assert_eq!(
            to("cupboard1"),
            "on_w/left [-50.0, 0.0], on_w/right [60.0, 0.0], stands_w beside, to_w cupboard1, to_w/left cupboard1, to_w/right cupboard1"
        );
        // In a room it goes over the floor, up to its far wall.
        assert_eq!(to("room1"), "stands_w there, to_w room1.door");
        assert_eq!(to("cup1"), "stands_w near, to_w cup1.grip");
        assert!(to("ann1").contains("on_w/ground [0.0, 0.0]") && to("ann1").contains("stands_w with"));
        // Beside a chair, but before it to sit down.
        assert!(to("chair1").contains("stands_w beside"));
        let seat = "on_w/ground [0.0, 0.0], stands_w seat, to_w chair1.seat, to_w/back chair1.back, to_w/ground chair1";
        assert_eq!(to("chair1.seat"), seat);
        let sits =
            said(r#"{"id":"w","do":"walk","to":"chair1","at":3},{"id":"x","do":"sit","to":"chair1.seat","at":4}"#);
        assert!(
            sits.contains("stands_w seat") && sits.contains("to_w/back chair1.back"),
            "{sits}"
        );
        // (It only turns to that.)
        assert_eq!(said(r#"{"id":"w","do":"turn","to":"house1","at":3}"#), "to_w house1");
        assert_eq!(said(r#"{"id":"w","do":"turn","to":"left","at":3}"#), "");
    }

    #[test]
    fn another_hand_takes_it_and_clocks_are_kept() {
        let mut d = doc(&[
            ("man", r#"[{"do":"pick_up","what":"log","at":2}]"#),
            ("wife", r#"[{"do":"pick_up","what":"log","at":3}]"#),
        ]);
        let late = Timing {
            offset: 1.0,
            speed: 2.0,
            ..Default::default()
        };
        d.nodes.get_mut("wife").unwrap().timing = Some(late);
        let x = with_holds(&d).unwrap();
        assert_eq!(lines(&x, "man/things"), ["log man#fore [2.0] [2.5] - -"]);
        assert_eq!(lines(&x, "wife/things"), ["log wife#fore [2.5] - - -"]);
    }
}
