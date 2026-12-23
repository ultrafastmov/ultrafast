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
/// The points of a seat for who sits on it: beside a point `x_seat` they are
/// `x_hand_near` and so on, beside `seat_2` `hand_near_2`, or just `hand_near`.
const SEAT: &str = "seat";
const RESTS: [&str; 4] = ["hand_near", "hand_far", "foot_near", "foot_far"];
const BACK: &str = "back";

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
    let (_, item) = (n.items.iter().enumerate()).find(|(k, i)| is_act(i) && i.name(*k) == name)?;
    let act = Act::of(name, &item.params, &n.params).ok()?;
    Some((act.at, act.along))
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
    /// How far that is turned from upright, degrees.
    pub turn: Option<Param>,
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
            turn: a.turn,
        })
    })
    .collect()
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
    let mut out = doc.clone();
    for (k, g) in graphs.iter().enumerate() {
        let settings = g.component.and_then(|c| doc.components.get(c)).map(|c| &c.params);
        let more = rigs[k].changed(g, k, &events, settings);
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

    /// The way who leans on its back faces, degrees.
    fn leans(&self, doc: &Document) -> Option<f64> {
        let (mut c, mut name) = (self.of, self.point(BACK)?);
        // (One that is a point of what is in it is turned as that says.)
        for _ in 0..16 {
            let p = c.points.get(&name)?;
            if p.angle.is_some() {
                return p.angle;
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
            for a in &rig.acts {
                // (The place it says itself comes first.)
                let taken = a.what.as_ref().filter(|_| a.does == Does::PickUp && a.to.is_none());
                if let Some(to) = a.named.as_ref().or(taken) {
                    tell.params.insert(format!("{GOES}{}", a.name), Param::Text(to.clone()));
                }
                // What it sits on says where its hands and feet go, and how far
                // it leans back.
                let seat = a.named.as_ref().filter(|_| a.does == Does::Sit);
                let Some(seat) = seat.and_then(|s| Seat::of(doc, graph, all, s)) else {
                    continue;
                };
                for what in RESTS {
                    if let Some(p) = seat.point(what) {
                        let to = Param::Text(format!("{}.{p}", seat.thing));
                        tell.params.insert(format!("{GOES}{}/{what}", a.name), to);
                    }
                }
                let mut items = tell.items.iter_mut().enumerate();
                if let Some((_, i)) = items.find(|(k, i)| is_act(i) && i.name(*k) == a.name)
                    && !i.params.contains_key("turn")
                    && let Some(turn) = seat.leans(doc)
                {
                    i.params.insert("turn".into(), Param::Number(turn));
                }
            }
            if tell.params != n.params {
                let speed = n.timing.map_or(1.0, |t| t.speed.abs());
                tell.params.insert(BEFORE.into(), Param::Number(0.51 * speed / fps));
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
                let side = if a.arms[0] { 0 } else { 1 };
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
                let long = (a.lands.unwrap_or(a.at + 0.6) - a.at).max(0.05);
                let at = outside(&n.timing, a.at);
                events.push(Event {
                    graph: k,
                    rig: id.as_str(),
                    act: a,
                    what,
                    thing,
                    part,
                    left,
                    hand: hand(side),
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
    fn changed(
        &self,
        graph: &Graph,
        k: usize,
        all: &[Event],
        settings: Option<&BTreeMap<String, Param>>,
    ) -> Vec<(NodeId, Node)> {
        let mut lists: BTreeMap<String, Vec<Item>> = BTreeMap::new();
        for e in all.iter().filter(|e| e.graph == k) {
            // The next thing that happens to it.
            let after = |o: &&Event| {
                o.thing == e.thing
                    && (o.film > e.film || o.film == e.film && !std::ptr::eq(*o, e) && !o.act.does.takes_hold())
            };
            let next = all
                .iter()
                .filter(after)
                .filter(|o| o.act.does.takes_hold() || (o.graph, o.rig) == (e.graph, e.rig))
                .map(|o| match o.graph == k {
                    true => o.at,
                    false => graph.own(o.film),
                })
                .fold(f64::INFINITY, f64::min);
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
                    if let Some(hand) = &e.hand {
                        // (Put down on a spot, it stays where the hand left it.)
                        let left = |o: &&Event| {
                            after(o)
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
                        let span = (e.at, next.min(e.until));
                        line(id.clone(), what, Param::Text(hand.clone()), span, more);
                        // The other hand has it by a point of its own.
                        let has = e.part.is_some_and(|c| c.points.contains_key(GRIP_FAR));
                        if let Some(other) = e.other.as_ref().filter(|_| has) {
                            let node = &e.thing.1;
                            let by = match unscoped(&e.what) {
                                Some((prefix, _)) => scoped(prefix, &format!("{node}.{GRIP_FAR}")),
                                None => format!("{node}.{GRIP_FAR}"),
                            };
                            let seconds = |s: f64| Param::Number(s);
                            let more = [("before", seconds(0.6)), ("after", seconds(0.4))];
                            line(format!("{id}, far"), other, Param::Text(by), span, &more);
                        }
                    }
                }
                Does::PutDown => {
                    // (Put down on a place, it stays where the hand left it.)
                    let place = e.act.to.as_ref().filter(|_| e.left.is_some());
                    let along = e.act.along.iter().map(|p| ("along", p.clone()));
                    let more: Vec<(&str, Param)> = along.collect();
                    if let Some(on) = &e.act.named {
                        line(id, what, Param::Text(on.clone()), (e.at, next), &more);
                    } else if let Some(on) = place {
                        line(id, what, on.clone(), (e.at, next), &more);
                    }
                }
                Does::Throw => {
                    let to = match (&e.act.named, &e.act.to) {
                        (Some(s), _) => Param::Text(s.clone()),
                        (None, Some(p)) => p.clone(),
                        (None, None) => continue,
                    };
                    // Whoever takes it sooner has it by then.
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
            // (How it holds that is a setting it has.)
            let word = e.part.and_then(|c| c.held.as_ref()).filter(|_| e.act.does.takes_hold());
            let side = if e.act.arms[0] { "near" } else { "far" };
            let has = |w: &String| settings.is_some_and(|s| s.contains_key(&format!("{w}_{side}")));
            if word.is_some_and(has) {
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

    /// What a seat's own points say of who sits there.
    #[test]
    fn a_seat_says_how_it_is_sat_on() {
        let part = |text: &str| -> Component { serde_json::from_str(text).unwrap() };
        let nodes = r#""output":"a","nodes":{"a":{"op":"solid"},"b":{"op":"bench"}}"#;
        let bench = r#"{"output":"a","nodes":{"a":{"op":"solid"}},"points":{"seat":[0,-90],"seat_2":[60,-90],
            "back":{"at":[-40,-150],"angle":-12},"hand_near":[30,-130],"hand_near_2":[90,-130],"foot_near":[40,-10]}}"#;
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
            ["foot_near bench1.foot_near", "hand_near bench1.hand_near", "-12"]
        );
        assert_eq!(
            said(r#""to":"bench1.seat_2","turn":3"#),
            ["foot_near bench1.foot_near", "hand_near bench1.hand_near_2", "3"]
        );
        // (Of a scene's own, not what else it has points for.)
        assert_eq!(
            said(r#""to":"yard.bench_seat""#),
            ["foot_far yard.bench_foot_far", "-12"]
        );
        assert_eq!(said(r#""to":"bench1""#), Vec::<String>::new());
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
