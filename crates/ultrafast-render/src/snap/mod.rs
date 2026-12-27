//! Things that stay where they touch. A `snap` list becomes motion in two
//! steps:
//!
//! - [`prepare`] runs on the document. What each line moves is given numbers
//!   that are not known yet: a drawing gets a transform over it, an arm or
//!   leg a place to reach, a param its value.
//! - [`attach`] runs on the film laid out, where every layer, camera, limb
//!   and clock is known. It finds the transforms each end of a line is seen
//!   through, and with those the numbers.
//!
//! A line holds where its two ends are seen. What is stuck is drawn as if it
//! stood right beside what it is stuck to, at that depth, so no camera can
//! pull them apart; a camera over both changes nothing, so a scene two
//! cameras look at is still there once.
//!
//! A hold is worked out again for every moment a frame is drawn at (motion
//! blur), and begins and ends on whole frames. What it needs is a list of
//! transforms to multiply and the numbers of its line: nothing here keeps
//! anything from one frame to the next.

mod acts;
mod check;
mod hands;
pub(crate) mod held;
mod places;
pub(crate) mod size;
mod solve;
#[cfg(test)]
mod tests;

pub(crate) use check::wanted;

use crate::looks::{clear, node};
use crate::schema::{self, may_name};
use places::{Beside, Goes, Laid, P, Point, Scene, Spot, Step, Stuck, When};
use solve::{Held, Moves, Numbers, Place, Solved, Touching, Windows};
use std::cell::LazyCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use ultrafast_graph::computed::{Computed, Shared};
use ultrafast_graph::rig::{self, GOES, HELD_BY, LEFT_BY, ON, Rig, done_at, is_slot, slot_names};
use ultrafast_graph::snap::{self, EARLY, Hold, Name, Part, Span, To, unscoped};
use ultrafast_graph::used::{self, GRIP, GRIP_FAR, part_of, sided};
use ultrafast_graph::{Document, Flat, Node, NodeId, Param, Timing};

/// What is wrong with a line.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    pub node: String,
    pub message: String,
    pub error: bool,
}

impl Problem {
    /// The same, with the names in it as they were written (not marked with
    /// the graph they were written in).
    pub(crate) fn plain(mut self) -> Problem {
        for s in [&mut self.node, &mut self.message] {
            *s = without_marks(s);
        }
        self
    }

    pub fn severity(&self) -> &'static str {
        match self.error {
            true => "error",
            false => "warning",
        }
    }
}

/// A text with the marks of names taken out.
fn without_marks(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find('\u{2}') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        match after.find('\u{2}') {
            Some(j) => rest = &after[j + 1..],
            None => rest = after,
        }
    }
    out.push_str(rest);
    out
}

/// What a param written `"$name"` takes.
fn taken(p: &Param) -> Option<&str> {
    match p {
        Param::Text(s) => s.strip_prefix('$').filter(|r| !r.starts_with('$')),
        _ => None,
    }
}

/// Params of components that an instance names a point in.
pub struct Given(BTreeSet<(String, String)>);

/// What a component's own settings are, by component: anything else its
/// instances say goes to its `rest` node.
struct Settings<'a> {
    doc: &'a Document,
    own: HashMap<&'a str, BTreeSet<&'a str>>,
}

impl<'a> Settings<'a> {
    fn of(doc: &'a Document) -> Settings<'a> {
        let own = doc
            .components
            .iter()
            .filter(|(_, c)| c.rest.is_some())
            .map(|(name, c)| {
                let mut own = c.reads();
                own.extend(c.params.keys().map(String::as_str));
                own.insert(ultrafast_graph::settings::PRESET);
                (name.as_str(), own)
            });
        Settings {
            doc,
            own: own.collect(),
        }
    }

    /// The node `k` of an instance of a component goes to, when it is none of
    /// its own settings.
    fn rest(&self, component: &str, k: &str) -> Option<(&'a NodeId, &'a Node)> {
        let c = self.doc.components.get(component)?;
        let id = c.rest.as_ref().filter(|_| !self.own[component].contains(k))?;
        Some((id, c.nodes.get(id)?))
    }

    /// Whether `k` of an instance of a component ends up as a point that can
    /// follow another.
    fn follows(&self, component: &str, k: &str, depth: usize) -> bool {
        let ends = |op: &str, k: &str| {
            schema::can_follow(op, k)
                || depth < 16 && self.doc.components.contains_key(op) && self.follows(op, k, depth + 1)
        };
        let Some(c) = self.doc.components.get(component) else {
            return false;
        };
        let takes = |n: &Node| {
            // (A formula of what draws reads where it is.)
            let draws = !self.doc.components.contains_key(&n.op);
            let of = |(p, v): (&String, &Param)| match reads(v, k) {
                true => draws || ends(&n.op, p),
                false => taken(v) == Some(k) && ends(&n.op, p),
            };
            n.params.iter().any(of) || draws && n.items.iter().flat_map(|i| i.params.values()).any(|v| reads(v, k))
        };
        c.nodes.values().any(takes) || self.rest(component, k).is_some_and(|(_, n)| ends(&n.op, k))
    }
}

/// Whether a formula reads the setting `k`.
fn reads(p: &Param, k: &str) -> bool {
    matches!(p, Param::Expr { expr } if expr.settings().contains(&k))
}

/// The params of a node and of its items.
fn all_params(n: &Node) -> impl Iterator<Item = (&String, &Param)> {
    n.params.iter().chain(n.items.iter().flat_map(|i| &i.params))
}

/// The places the formulas of `n` read by their names: each with a param that
/// does.
fn in_formulas(n: &Node) -> Vec<(&String, &str)> {
    let mut out: Vec<(&String, &str)> = Vec::new();
    for (k, p) in all_params(n) {
        let Param::Expr { expr } = p else { continue };
        for s in expr.names() {
            if !out.iter().any(|o| o.1 == s) {
                out.push((k, s));
            }
        }
    }
    out
}

impl Given {
    pub fn of(doc: &Document) -> Given {
        // The params a text is given to somewhere.
        let settings = Settings::of(doc);
        let has = |of: &BTreeSet<(String, String)>, c: &str, p: &str| of.contains(&(c.to_string(), p.to_string()));
        let mut texts: BTreeSet<(String, String)> = BTreeSet::new();
        let text = |p: &Param| matches!(p, Param::Text(s) if may_name(s));
        for (name, c) in &doc.components {
            let of = c.params.iter().filter(|(_, v)| text(v));
            texts.extend(of.map(|(k, _)| (name.clone(), k.clone())));
        }
        loop {
            let mut more = Vec::new();
            let mut look = |inside: Option<&str>, nodes: &BTreeMap<NodeId, Node>| {
                for n in nodes.values().filter(|n| doc.components.contains_key(&n.op)) {
                    let given = |p: &str| inside.is_some_and(|c| has(&texts, c, p));
                    let by = |v: &Param| match v {
                        Param::Expr { expr } => expr.settings().into_iter().any(given),
                        v => taken(v).is_some_and(given),
                    };
                    let of = n.params.iter().filter(|(_, v)| text(v) || by(v));
                    more.extend(of.map(|(k, _)| (n.op.clone(), k.clone())));
                }
            };
            look(None, &doc.nodes);
            for (name, c) in &doc.components {
                look(Some(name), &c.nodes);
            }
            for (c, k) in &texts {
                if let Some((_, n)) = settings.rest(c, k)
                    && doc.components.contains_key(&n.op)
                {
                    more.push((n.op.clone(), k.clone()));
                }
            }
            let before = texts.len();
            texts.extend(more);
            if texts.len() == before {
                break;
            }
        }
        // Of those, the ones that end up as a point.
        Given(texts.into_iter().filter(|(c, k)| settings.follows(c, k, 0)).collect())
    }

    /// Whether a node of `component` is given the name of a point.
    pub fn names(&self, doc: &Document, component: &str, id: &str, n: &Node) -> bool {
        let has = |k: &str| self.0.contains(&(component.to_string(), k.to_string()));
        let mine = n
            .params
            .iter()
            .any(|(k, v)| schema::can_follow(&n.op, k) && taken(v).is_some_and(has));
        let formula =
            |(_, v): (&String, &Param)| matches!(v, Param::Expr { expr } if expr.settings().into_iter().any(has));
        let mine = mine || all_params(n).any(formula);
        let c = &doc.components[component];
        let rest = || {
            let of = self.0.iter().filter(|(c, _)| c == component);
            of.map(|(_, k)| k)
                .any(|k| schema::can_follow(&n.op, k) && !c.params.contains_key(k))
        };
        mine || c.rest.as_deref() == Some(id) && rest()
    }

    /// Notes the graph that gives an instance of `component` its names.
    pub fn scope(&self, component: &str, params: &mut BTreeMap<String, Param>, prefix: &str) {
        for (k, v) in params.iter_mut() {
            if let Param::Text(s) = v
                && may_name(s)
                && unscoped(s).is_none()
                && self.0.contains(&(component.to_string(), k.clone()))
            {
                *s = snap::scoped(prefix, s);
            }
        }
    }
}

/// A point's name in a param of `n`: the params that hold one.
fn named(n: &Node) -> impl Iterator<Item = (&String, &String)> {
    n.params.iter().filter_map(|(k, v)| match v {
        Param::Text(s) if may_name(s) && schema::can_follow(&n.op, k) => Some((k, s)),
        _ => None,
    })
}

/// Whether a node is a list of holds, names a point, or is a figure that takes a
/// hand somewhere (with a name or without).
pub(crate) fn used_by_node(n: &Node) -> bool {
    snap::is_list(n) || named(n).next().is_some() || !in_formulas(n).is_empty() || rig::brings(&n.items)
}

/// Whether anything in `doc` is stuck, or should touch.
pub fn used_by(doc: &Document) -> bool {
    let any = |nodes: &BTreeMap<NodeId, Node>| nodes.values().any(used_by_node);
    any(&doc.nodes) || doc.components.values().any(|c| any(&c.nodes))
}

/// What follows the id of a thing that is held, in that of the transform over
/// it.
const HELD: &str = "/__held";

/// The id of the transform over a thing that is held, laid out.
pub(crate) fn held_id(prefix: &str, id: &str) -> NodeId {
    format!("{prefix}{id}{HELD}")
}

/// A thing's own id, when it is that of the transform over it.
fn thing(id: &str) -> &str {
    id.strip_suffix(HELD).unwrap_or(id)
}

/// What a line moves.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Kind {
    Drawing,
    /// The limb whose top is this bone.
    Limb(usize),
    Param(String),
    /// What its formulas read as the place of this name.
    Formula(String),
    /// A camera's look.
    Look,
    /// Where a figure's head and eyes turn.
    Gaze,
}

/// Something lines move, with its lines.
struct Mover {
    graph: usize,
    id: NodeId,
    kind: Kind,
    lines: Vec<Line>,
    numbers: Numbers,
    /// What it was told without them.
    own: Option<(Param, Option<Param>)>,
    /// Of a limb: its figure, and the bones lines name of it (with where on
    /// each it was told to reach by).
    rig: Option<Arc<Rig>>,
    bones: Vec<(usize, Option<Param>)>,
    /// Of a gaze: how much it was told to turn.
    amount: Option<Param>,
}

impl Mover {
    /// Of a drawing: the node, laid out, that stands for it in the slot that
    /// the line of `hold` puts it in, when it has one.
    fn slot(&self, scene: &Scene, hold: &Hold) -> Option<NodeId> {
        let line = self.lines.iter().find(|l| l.hold.id == hold.id)?;
        let slot = line.slot.as_ref()?;
        Some(format!("{}{}", scene.graphs[slot.graph].prefix, slot.holds()))
    }
}

/// A line, and the graph it is read in.
#[derive(Clone)]
struct Line {
    hold: Hold,
    /// The param that names what it is stuck to (None: it is a list's).
    key: Option<String>,
    graph: usize,
    /// What of the thing it moves.
    part: Part,
    /// A hand's line that brings a thing it holds by one point where it is
    /// left by another.
    brings: Option<hands::Brings>,
    /// Where the figure it is stuck to draws what it has there.
    slot: Option<Slot>,
}

/// A place a figure has among its own drawings for what is stuck to it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Slot {
    graph: usize,
    rig: NodeId,
    /// The item of the rig.
    item: usize,
}

impl Slot {
    /// The id, in its graph, of the node that stands for what is stuck there
    /// until that is laid out.
    fn holds(&self) -> NodeId {
        format!("{}/__slot{}", self.rig, self.item)
    }

    /// Whether what has a point of this name goes there by that: a hat by its
    /// `head`.
    fn is_for(&self, scene: &Scene, point: &str) -> bool {
        let rig = scene.node(self.graph, &self.rig);
        rig.is_some_and(|n| slot_names(&n.items[self.item]).any(|name| name == point))
    }

    /// The slot of what is stuck to `part` of node `id` in graph `g`, however
    /// that is wrapped: one that names the point it is stuck to, or the bone.
    fn of(scene: &Scene, g: usize, id: &str, part: &Part, depth: usize) -> Option<Slot> {
        let n = scene.node(g, id).filter(|_| depth <= 16)?;
        let (Part::Item(name) | Part::Point(name)) = part else {
            return None;
        };
        if n.op == "rig" {
            return Slot::named(n, g, id, name);
        }
        if let Some(k) = scene.inside(g, id) {
            let component = scene.graphs[k].component.as_deref()?;
            let Some(p) = scene.doc.components[component].points.get(name) else {
                return Slot::of(scene, k, scene.output(k), part, depth + 1);
            };
            let (kk, on) = scene.find(k, p.on.as_deref()?).ok()?;
            let inner = scene.node(kk, &on.node)?;
            // (By the point's own name first, then by what it is on.)
            let own = (inner.op == "rig")
                .then(|| Slot::named(inner, kk, &on.node, name))
                .flatten();
            return own.or_else(|| Slot::of(scene, kk, &on.node, &on.part, depth + 1));
        }
        Slot::of(scene, g, n.inputs.get("source")?, part, depth + 1)
    }

    fn named(rig: &Node, graph: usize, id: &str, name: &str) -> Option<Slot> {
        let mut slots = rig.items.iter().enumerate().filter(|(_, i)| is_slot(i));
        let (item, _) = slots.find(|(_, i)| slot_names(i).any(|n| n == name))?;
        Some(Slot {
            graph,
            rig: id.to_string(),
            item,
        })
    }
}

/// What a name moves.
struct What {
    graph: usize,
    id: NodeId,
    kind: Kind,
    /// Of a limb: its figure, and the bone named.
    limb: Option<(Arc<Rig>, usize)>,
}

/// Everything stuck in a film.
pub(crate) struct Holds {
    scene: Scene,
    movers: Vec<Mover>,
    /// Lines that are only checked.
    touches: Vec<Line>,
    /// What is wrong if a figure is in the picture: its graph and node.
    figures: Vec<(usize, NodeId, Problem)>,
    /// They are looked at first: things stay in the film's layers until they are
    /// put [`in_slots`].
    inspect: bool,
    /// What goes on reading a thing in its own place while it is in a slot: by the
    /// node, laid out, that moves the thing.
    apart: BTreeMap<NodeId, Apart>,
    /// How hands turn what they keep upright.
    tips: Vec<hands::Tips>,
    /// Which movers are in the picture and have nothing to go by.
    lost: Vec<usize>,
    pub problems: Vec<Problem>,
}

impl Holds {
    /// Whether some thing is to go into a slot of a figure (see [`in_slots`]).
    pub(crate) fn fills_slots(&self) -> bool {
        let slot = |m: &Mover| {
            let solved = m.numbers.solved();
            solved.is_some_and(|s| s.holds.iter().any(|h| h.slot))
        };
        self.movers.iter().any(|m| m.kind == Kind::Drawing && slot(m))
    }

    /// What should touch in `flat`, where things are in the film's own layers, and
    /// doesn't.
    pub(crate) fn misses(&self, flat: &Flat) -> Vec<Problem> {
        check::all(flat, self).into_iter().map(Problem::plain).collect()
    }

    /// `d`, as it was before those numbers, without what figures were to do at
    /// places there are none of; none when there is no such thing. They stand
    /// there as if nobody had said it: what is wrong is told already.
    pub(crate) fn without_lost(&self, d: &Document) -> Option<Document> {
        // (A figure may be shown in several places, and find it in some.)
        let mut found = HashSet::new();
        let mut lost = HashSet::new();
        for (at, m) in self.movers.iter().enumerate() {
            let Kind::Param(k) = &m.kind else { continue };
            let Some(act) = k.strip_prefix(GOES).filter(|k| !k.contains('/')) else {
                continue;
            };
            let what = (self.scene.graphs[m.graph].component.as_deref(), &m.id, act);
            match m.numbers.solved() {
                Some(s) if !s.holds.is_empty() => found.insert(what),
                None if self.lost.contains(&at) => lost.insert(what),
                _ => false,
            };
        }
        lost.retain(|what| !found.contains(what));
        if lost.is_empty() {
            return None;
        }
        let mut d = d.clone();
        for (component, id, act) in lost {
            if let Some(n) = nodes_mut(&mut d, component).get_mut(id) {
                rig::leave_out(n, |name| name == act);
            }
        }
        Some(d)
    }
}

/// Where a param's numbers start, and how many, in a mover's.
const POINT: (usize, usize) = (0, 2);
const MUCH: (usize, usize) = (2, 1);
/// How much an arm or leg reaches, and how much its body leans for that.
const REACHES: (usize, usize) = (solve::REACHES, 2);
const ROTATION: (usize, usize) = (2, 1);
const SKEW: (usize, usize) = (3, 1);
const SCALE: (usize, usize) = (4, 2);

/// What should touch in a film and doesn't, and what is wrong with what is
/// stuck in it, with no GPU. `base`: where its files are.
pub fn misses(doc: &Document, base: &Path) -> Vec<Problem> {
    match wanted(doc) {
        true => crate::layouts::look_through(doc, base).misses,
        false => Vec::new(),
    }
}

/// Gives what `doc`'s lists and named points move numbers to be, and takes
/// the lists out. None when nothing is stuck or should touch (with `inspect`
/// there are holds all the same). `written`: the document before its shots
/// and groups were taken apart.
pub(crate) fn prepare(doc: &Document, written: &Document, inspect: bool) -> Option<(Document, Holds)> {
    if !inspect && !used_by(doc) {
        return None;
    }
    // Hands that things are stuck to are told so first.
    let hands = {
        let first = Scene::of(doc.clone());
        let hands = hands::Hands::of(&first, written);
        (hands.told(doc, &first), hands.lines, hands.tips)
    };
    let doc = hands.0.as_ref().unwrap_or(doc);
    let scene = Scene::of(doc.clone());
    let mut problems = Vec::new();
    let mut movers: Vec<Mover> = Vec::new();
    let mut index: HashMap<(usize, NodeId, Kind), usize> = HashMap::new();
    let mut touches = Vec::new();
    type Read<'a> = (
        bool,
        Option<&'a String>,
        usize,
        Hold,
        Result<(usize, Name), String>,
        Option<hands::Brings>,
        Option<Kind>,
    );
    let mut lines: Vec<Read> = Vec::new();
    for g in 0..scene.graphs.len() {
        let prefix = scene.graphs[g].prefix.clone();
        for (id, n) in scene.nodes(g) {
            if snap::is_list(n) {
                let (holds, bad) = Hold::all(&format!("{prefix}{id}"), &numbered(&scene, written, g, id, n));
                problems.extend(bad.into_iter().map(|w| Problem {
                    node: w.at,
                    message: w.why,
                    error: w.error,
                }));
                for h in holds {
                    let what = scene.moved(g, &h.what);
                    lines.push((n.op == "touch", None, g, h, what, None, None));
                }
            }
            // (Named from outside, messages name it from there.)
            let of = |s: &str, k: &str| match unscoped(s) {
                Some((p, name)) => {
                    let of = scene.graphs.iter().position(|x| x.prefix == p);
                    (of.unwrap_or(g), name.to_string(), format!("{prefix}{id}.{k}"))
                }
                None => (g, s.to_string(), format!("{id}.{k}")),
            };
            // (An instance only hands them on.)
            let draws = !scene.doc.components.contains_key(&n.op);
            for (k, s) in in_formulas(n).into_iter().filter(|_| draws) {
                let (graph, to, called) = of(s, k);
                let hold = Hold::always(&format!("{prefix}{id}"), &called, &to);
                let what = Name {
                    node: id.clone(),
                    part: Part::Point(k.clone()),
                };
                let kind = Some(Kind::Formula(s.to_string()));
                lines.push((false, Some(k), graph, hold, Ok((g, what)), None, kind));
            }
            for (k, s) in named(n) {
                let (graph, to, called) = of(s, k);
                let of = acts::called(format!("{prefix}{id}"), n, k);
                let hold = Hold::always(&of, &called, &to);
                let what = Name {
                    node: id.clone(),
                    part: Part::Point(k.clone()),
                };
                let (along, brings) = leaves(&scene, g, id, k);
                // (A place on it that has no name: its side.)
                let on = k.strip_prefix(GOES).and_then(|k| n.params.get(&format!("{ON}{k}")));
                let hold = Hold {
                    along,
                    to_at: on.cloned(),
                    ..hold
                };
                lines.push((false, Some(k), graph, hold, Ok((g, what)), brings, None));
            }
            // (A place it says itself needs the same when what it leaves
            // there is left by another point than it is held by.)
            for (k, p) in n
                .params
                .iter()
                .filter(|(k, p)| k.starts_with(GOES) && !matches!(p, Param::Text(_)))
            {
                let (_, Some(brings)) = leaves(&scene, g, id, k) else {
                    continue;
                };
                let of = acts::called(format!("{prefix}{id}"), n, k);
                let hold = Hold {
                    to: To::Place(p.clone()),
                    ..Hold::always(&of, &format!("{id}.{k}"), "")
                };
                let what = Name {
                    node: id.clone(),
                    part: Part::Point(k.clone()),
                };
                lines.push((false, Some(k), g, hold, Ok((g, what)), Some(brings), None));
            }
        }
    }
    for (g, hold, brings) in hands.1 {
        let what = scene.moved(g, &hold.what);
        lines.push((false, None, g, hold, what, brings, None));
    }
    for (touch, key, graph, hold, what, brings, kind) in lines {
        let bad = |message: String| Problem {
            node: hold.id.clone(),
            message,
            error: true,
        };
        let (g, name) = match what {
            Ok(x) => x,
            Err(why) => {
                problems.push(bad(format!("`what`: {why}")));
                continue;
            }
        };
        // (What a figure is given is in its slot already.)
        let given = hold.id.rsplit_once('#').is_some_and(|(list, _)| held::is_given(list));
        let slot = match &hold.to {
            To::Named(s) if !touch && !given => scene
                .find(graph, s)
                .ok()
                .and_then(|(g, n)| Slot::of(&scene, g, &n.node, &n.part, 0)),
            _ => None,
        };
        let line = Line {
            hold: hold.clone(),
            key: key.cloned(),
            graph,
            part: name.part.clone(),
            brings,
            slot,
        };
        if touch {
            touches.push(line);
            continue;
        }
        let known = kind.map(|kind| What {
            graph: g,
            id: name.node.clone(),
            kind,
            limb: None,
        });
        let what = match known.map_or_else(|| kind_of(&scene, g, &name, 0), Ok) {
            Ok(x) => x,
            Err(why) => {
                problems.push(bad(format!("`what`: {why}")));
                continue;
            }
        };
        // (A limb is named where it is asked for; the line is its figure's.)
        let key = (what.graph, what.id.clone(), what.kind.clone());
        let at = *index.entry(key).or_insert_with(|| {
            movers.push(mover(&scene, &what, &line.hold.what));
            movers.len() - 1
        });
        if let Some((rig, bone)) = &what.limb {
            let m = &mut movers[at];
            if !m.bones.iter().any(|(b, _)| b == bone) {
                m.bones.push((*bone, told(&scene, &what, rig.name(*bone), "reach_at_")));
            }
        }
        movers[at].lines.push(line);
    }
    for m in &mut movers {
        m.lines.sort_by(|a, b| a.hold.when.from.total_cmp(&b.hold.when.from));
    }
    let mut d = doc.clone();
    for m in &movers {
        edit(&mut d, &scene, m);
    }
    held::turned(&mut d, &scene, &movers);
    held::hang(&mut d, &scene, &movers);
    open_slots(&mut d, &scene, &mut movers);
    let of = |g: usize| scene.graphs[g].component.clone();
    let components: HashSet<Option<String>> = (0..scene.graphs.len()).map(of).collect();
    for c in components {
        // (Most have neither lists nor names from outside: those stay as they
        // are.)
        let nodes = match &c {
            None => &d.nodes,
            Some(c) => &d.components[c].nodes,
        };
        let marked = |p: &Param| matches!(p, Param::Text(s) if unscoped(s).is_some());
        let has = |n: &Node| {
            snap::is_list(n)
                || n.params
                    .values()
                    .chain(n.items.iter().flat_map(|i| i.params.values()))
                    .any(marked)
        };
        if !nodes.values().any(has) {
            continue;
        }
        let nodes = nodes_mut(&mut d, c.as_deref());
        nodes.retain(|_, n| !snap::is_list(n));
        for n in nodes.values_mut() {
            let params = n
                .params
                .values_mut()
                .chain(n.items.iter_mut().flat_map(|i| i.params.values_mut()));
            for p in params {
                // (What was no point's name is the text it was.)
                if let Param::Text(s) = p
                    && let Some((_, name)) = unscoped(s)
                {
                    *s = name.to_string();
                }
            }
        }
    }
    let holds = Holds {
        figures: (0..scene.graphs.len()).flat_map(|g| acts::nowhere(&scene, g)).collect(),
        scene: Scene::of(d.clone()),
        movers,
        touches,
        inspect,
        apart: BTreeMap::new(),
        tips: hands.2,
        lost: Vec::new(),
        problems,
    };
    Some((d, holds))
}

/// How far along a line what a figure does goes to, as it says, and by which
/// points of what it leaves there it holds that and leaves it: for the param
/// `key` of the rig `id`.
fn leaves(scene: &Scene, g: usize, id: &str, key: &str) -> (Option<Param>, Option<hands::Brings>) {
    let Some((n, name)) = scene.node(g, id).zip(key.strip_prefix(GOES)) else {
        return (None, None);
    };
    let Some((at, along)) = done_at(n, key) else {
        return (None, None);
    };
    let by = |k: &str| match n.params.get(&format!("{k}{name}")) {
        Some(Param::Text(s)) => Some((s.clone(), None)),
        _ => None,
    };
    let brings = by(HELD_BY).zip(by(LEFT_BY)).map(|(held, left)| hands::Brings {
        held,
        left,
        at: Some(places::film_time(&scene.clock(g, id), at)),
        inside: None,
    });
    (along, brings)
}

/// Puts a node that stands for what will be there in each slot that something
/// is stuck in, over what its figure is given there.
fn open_slots(d: &mut Document, scene: &Scene, movers: &mut [Mover]) {
    let mut open: BTreeSet<Slot> = BTreeSet::new();
    for m in movers.iter_mut() {
        for l in &mut m.lines {
            // (Only drawings are shown there.)
            l.slot = l.slot.take().filter(|_| m.kind == Kind::Drawing);
            open.extend(l.slot.clone());
        }
    }
    for s in open {
        let nodes = nodes_mut(d, scene.graphs[s.graph].component.as_deref());
        let id = s.holds();
        let Some(item) = nodes.get_mut(&s.rig).and_then(|n| n.items.get_mut(s.item)) else {
            continue;
        };
        let given = item.source.replace(id.clone());
        nodes.insert(id.clone(), clear());
        if let Some(given) = given {
            let both = format!("{id}/__and");
            let over = node("over", [], [("in0", given), ("in1", id)]);
            nodes.insert(both.clone(), over);
            if let Some(i) = nodes.get_mut(&s.rig).and_then(|n| n.items.get_mut(s.item)) {
                i.source = Some(both);
            }
        }
    }
}

fn nodes_mut<'a>(d: &'a mut Document, component: Option<&str>) -> &'a mut BTreeMap<NodeId, Node> {
    match component {
        None => &mut d.nodes,
        Some(c) => &mut d.components.get_mut(c).expect("a component of a graph").nodes,
    }
}

/// A list whose lines go by their places in the list as it was written: a
/// shot's has only those on what it shows.
fn numbered(scene: &Scene, written: &Document, g: usize, id: &NodeId, list: &Node) -> Node {
    let what = |i: &ultrafast_graph::Item| match i.params.get("what") {
        Some(Param::Text(s)) => s.clone(),
        _ => String::new(),
    };
    let all = match scene.written(g) {
        0 => written.nodes.get(id),
        k => scene.node(k, id),
    };
    let all: Vec<String> = all.iter().flat_map(|n| n.items.iter().map(what)).collect();
    let mut list = list.clone();
    // (Lines on one thing stay together, in their order.)
    let mut next: HashMap<String, usize> = HashMap::new();
    for i in &mut list.items {
        let what = what(i);
        let from = next.get(&what).copied().unwrap_or(0);
        if let Some(k) = (from..all.len()).find(|k| all[*k] == what) {
            i.id.get_or_insert_with(|| k.to_string());
            next.insert(what, k + 1);
        }
    }
    list
}

/// A param of what a line moves, as it was told.
fn told(scene: &Scene, what: &What, name: &str, before: &str) -> Option<Param> {
    let n = scene.node(what.graph, &what.id)?;
    let p = n.params.get(&format!("{before}{name}"))?;
    (!matches!(p, Param::Text(_))).then(|| p.clone())
}

/// What a line moves, with no line yet.
fn mover(scene: &Scene, what: &What, name: &str) -> Mover {
    let told = |name: &str, before: &str| told(scene, what, name, before);
    let middle = {
        let f = &scene.doc.format;
        vec![f.width as f64 / 2.0, f.height as f64 / 2.0]
    };
    let mut bones = Vec::new();
    let (own, rest) = match &what.kind {
        Kind::Drawing => (None, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        Kind::Limb(top) => {
            let rig = what.limb.as_ref().map(|l| &l.0);
            let name = rig.map_or("", |r| r.name(*top));
            // (Told by the limb, the point is on its last bone.)
            if let Some(at) = told(name, "reach_at_") {
                bones.extend(rig.and_then(|r| r.last(*top)).map(|b| (b, Some(at))));
            }
            let own = told(name, "reach_").map(|p| (p, told(name, "reach_mix_")));
            (own, vec![0.0; 4])
        }
        Kind::Param(k) => (told(k, "").map(|p| (p, None)), vec![0.0; 2]),
        Kind::Formula(_) => (None, vec![0.0; 2]),
        Kind::Look => (told("look", "").map(|p| (p, None)), middle),
        Kind::Gaze => (told("look", "").map(|p| (p, None)), vec![0.0; 3]),
    };
    Mover {
        graph: what.graph,
        id: what.id.clone(),
        kind: what.kind.clone(),
        lines: Vec::new(),
        numbers: Numbers::new(name, rest, what.kind == Kind::Gaze),
        own,
        rig: what.limb.as_ref().map(|l| l.0.clone()),
        bones,
        amount: told("look_amount", "").filter(|_| what.kind == Kind::Gaze),
    }
}

/// What a line moves when it says `name` in graph `g`.
fn kind_of(scene: &Scene, g: usize, name: &Name, depth: usize) -> Result<What, String> {
    let id = &name.node;
    let n = scene.node(g, id).ok_or_else(|| format!("there is no `{id}`"))?;
    let whole = |kind| What {
        graph: g,
        id: id.clone(),
        kind,
        limb: None,
    };
    let drawing = || match n.op.as_str() {
        "audio" | "camera" | "light" | "mesh" | "scene2d" => Err(format!(
            "`{id}` is a `{}`: that can't be stuck to anything. Name a thing in it, or a param of it that is a point",
            n.op
        )),
        _ => Ok(whole(Kind::Drawing)),
    };
    let part = match &name.part {
        Part::Itself if n.op == "camera2d" => return Ok(whole(Kind::Look)),
        Part::Itself => return drawing(),
        Part::Item(s) | Part::Point(s) => s,
    };
    if let Some(limb) = limb_of(scene, g, id, &name.part, depth) {
        return Ok(limb);
    }
    let point = matches!(name.part, Part::Point(_));
    if point && n.op == "camera2d" && part == "look" {
        return Ok(whole(Kind::Look));
    }
    if point
        && part == "look"
        && let Some((graph, id)) = figure_of(scene, g, id, 0)
    {
        return Ok(What {
            graph,
            id,
            kind: Kind::Gaze,
            limb: None,
        });
    }
    let is_bone = n.op == "rig" && scene.rig(g, id).is_some_and(|r| r.bone(part).is_some());
    if point && !is_bone && schema::can_follow(&n.op, part) {
        return Ok(whole(Kind::Param(part.clone())));
    }
    // (Any other point of it, or one that is read once: the whole of it moves.)
    drawing()
}

/// The figure a thing shows, however it is wrapped, unless the thing has a
/// point or a setting called `look` of its own.
fn figure_of(scene: &Scene, g: usize, id: &str, depth: usize) -> Option<(usize, NodeId)> {
    let n = scene.node(g, id)?;
    if n.op == "rig" {
        return Some((g, id.to_string()));
    }
    if depth > 16 {
        return None;
    }
    if let Some(k) = scene.inside(g, id) {
        let c = &scene.doc.components[scene.graphs[k].component.as_deref()?];
        let own = c.points.contains_key("look") || c.params.contains_key("look");
        return (!own).then(|| figure_of(scene, k, scene.output(k), depth + 1))?;
    }
    figure_of(scene, g, n.inputs.get("source")?, depth + 1)
}

/// The limb a name ends, when it names the end of one.
fn limb_of(scene: &Scene, g: usize, id: &str, part: &Part, depth: usize) -> Option<What> {
    if depth > 16 {
        return None;
    }
    let n = scene.node(g, id)?;
    let (Part::Item(name) | Part::Point(name)) = part else {
        return None;
    };
    if n.op == "rig" {
        let rig = scene.rig(g, id)?;
        let bone = rig.bone(name)?;
        return Some(What {
            graph: g,
            id: id.to_string(),
            kind: Kind::Limb(rig.limb(bone)?),
            limb: Some((rig, bone)),
        });
    }
    if let Some(k) = scene.inside(g, id) {
        let component = scene.graphs[k].component.as_deref()?;
        return match scene.doc.components[component].points.get(name) {
            Some(p) => {
                let (kk, on) = scene.find(k, p.on.as_deref()?).ok()?;
                limb_of(scene, kk, &on.node, &on.part, depth + 1)
            }
            None => limb_of(scene, k, scene.output(k), part, depth + 1),
        };
    }
    let source = n.inputs.get("source")?;
    limb_of(scene, g, source, part, depth + 1)
}

/// Gives what a mover moves its numbers.
fn edit(d: &mut Document, scene: &Scene, m: &Mover) {
    let component = scene.graphs[m.graph].component.clone();
    let numbers = |(from, len): (usize, usize)| m.numbers.param(from, len);
    let nodes = nodes_mut(d, component.as_deref());
    match &m.kind {
        Kind::Drawing => {
            let held = held_id("", &m.id);
            for n in nodes.values_mut() {
                for (port, s) in n.inputs.iter_mut() {
                    // (What reads the thing for what it is, not its picture.)
                    let shows = !matches!(
                        (n.op.as_str(), port.as_str()),
                        ("pin3d" | "camera2d", "scene") | ("render3d", _)
                    );
                    if shows && *s == m.id {
                        *s = held.clone();
                    }
                }
                for i in &mut n.items {
                    for s in i.source.iter_mut().chain(&mut i.with).filter(|s| **s == m.id) {
                        *s = held.clone();
                    }
                }
            }
            let over = node(
                "transform",
                [
                    ("anchor", Param::Vector(vec![0.0, 0.0])),
                    ("position", numbers(POINT)),
                    ("rotation", numbers(ROTATION)),
                    ("skew", numbers(SKEW)),
                    ("scale", numbers(SCALE)),
                ],
                [("source", m.id.clone())],
            );
            nodes.insert(held.clone(), over);
            let output = match &component {
                None => &mut d.output,
                Some(c) => &mut d.components.get_mut(c).expect("a component of a graph").output,
            };
            if *output == m.id {
                *output = held;
            }
        }
        Kind::Limb(top) => {
            let Some((rig, n)) = m.rig.as_ref().zip(nodes.get_mut(&m.id)) else {
                return;
            };
            let top = rig.name(*top);
            n.params.remove(&format!("reach_at_{top}"));
            n.params.insert(format!("reach_{top}"), numbers(POINT));
            n.params.insert(format!("reach_mix_{top}"), numbers(REACHES));
            for (k, (b, _)) in m.bones.iter().enumerate() {
                let at = m.numbers.brought(k);
                n.params.insert(format!("reach_at_{}", rig.name(*b)), at);
            }
        }
        Kind::Param(k) => {
            if let Some(n) = nodes.get_mut(&m.id) {
                n.params.insert(k.clone(), numbers(POINT));
            }
        }
        Kind::Formula(name) => {
            let Some(n) = nodes.get_mut(&m.id) else { return };
            let at = numbers(POINT);
            let of_items = n.items.iter_mut().flat_map(|i| i.params.values_mut());
            for p in n.params.values_mut().chain(of_items) {
                if let Param::Expr { expr } = p {
                    expr.place(name, &at);
                }
            }
        }
        Kind::Look => {
            if let Some(n) = nodes.get_mut(&m.id) {
                n.params.insert("look".into(), numbers(POINT));
            }
        }
        Kind::Gaze => {
            if let Some(n) = nodes.get_mut(&m.id) {
                n.params.insert("look".into(), numbers(POINT));
                n.params.insert("look_amount".into(), numbers(MUCH));
            }
        }
    }
}

/// Works out what holds need to know, with the film laid out. What is wrong
/// is added to its problems.
pub(crate) fn attach(flat: &mut Flat, holds: &mut Holds) {
    let mut problems = std::mem::take(&mut holds.problems);
    let mut still: Vec<(NodeId, Vec<f64>)> = Vec::new();
    let mut films: Vec<NodeId> = Vec::new();
    let mut lost: Vec<usize> = Vec::new();
    let mut apart: BTreeMap<NodeId, Apart> = BTreeMap::new();
    let mut keeps = std::mem::take(&mut flat.keeps);
    {
        let mut figures: Figures = HashMap::new();
        let held = held_things(holds);
        let laid = Laid::of(&holds.scene, flat, held);
        let handy: BTreeMap<&str, Arc<Shared>> = holds.movers.iter().flat_map(|m| handy(&holds.scene, m)).collect();
        for (at, m) in holds.movers.iter().enumerate() {
            let me = reader(&laid, m);
            if m.kind == Kind::Drawing {
                films.push(me.clone());
            }
            let Some(mut solved) = solve(&laid, m, &me, (&handy, &holds.tips), &mut problems) else {
                lost.extend((laid.seen(&me) > 0).then_some(at));
                continue;
            };
            let more = in_its_place(&laid, m, &me, &mut solved, &mut figures);
            if m.kind == Kind::Drawing && !solved.changes() && !solved.holds.iter().any(|h| h.slot) {
                still.push((me.clone(), solved.at(0.0)));
            }
            apart.insert(me, more);
            keeps.add(m.numbers.set(solved));
        }
        // (What no line of counts for is known now, too: asked for as if it
        // weren't, it would be worked out again by all that asks for it.)
        for m in &holds.movers {
            let _ = m.numbers.cell.laid.set(());
        }
        for (g, id, p) in &holds.figures {
            if laid.seen(&holds.scene.laid(*g, id)) > 0 && !problems.contains(p) {
                problems.push(p.clone());
            }
        }
    }
    flat.keeps = keeps;
    // Its transform is on the film's clock: what it follows may be on any.
    for id in films {
        flat.chains.remove(&id);
    }
    holds.apart = apart;
    if !holds.inspect {
        in_slots(flat, holds);
    }
    for (id, v) in still {
        if let Some(n) = flat.doc.nodes.get_mut(&id) {
            let pair = |k: usize| Param::Vector(vec![v[k], v[k + 1]]);
            n.params.insert("position".into(), pair(POINT.0));
            n.params.insert("rotation".into(), Param::Number(v[ROTATION.0]));
            n.params.insert("skew".into(), Param::Number(v[SKEW.0]));
            n.params.insert("scale".into(), pair(SCALE.0));
        }
    }
    holds.problems = problems;
    holds.lost = lost;
}

/// What reads a thing that is in slots, and goes on seeing it in its own place
/// while these holds have it there.
type Apart = BTreeMap<NodeId, Vec<usize>>;

/// The pictures figures are in, by a place among their own drawings, for things
/// in a graph.
type Figures = HashMap<(NodeId, usize), Option<places::Within>>;

/// Settles which holds have a thing (`me`) in a slot of its figure: only where
/// it looks there as it does in its own place, but for what it is over and
/// under. One the film cuts something out by, or blends, stays where the film
/// has it.
fn in_its_place(laid: &Laid, m: &Mover, me: &str, solved: &mut Solved, figures: &mut Figures) -> Apart {
    let mut apart = Apart::new();
    let (list, fmt) = (&solved.list, &laid.scene.doc.format);
    let looks = LazyCell::new(|| laid.looks(m.graph, me));
    for (i, h) in solved.holds.iter_mut().enumerate().filter(|(_, h)| h.slot) {
        let figure = m.slot(laid.scene, &h.hold).and_then(|there| {
            let of = |(there, g): &(NodeId, usize)| laid.within(there, *g);
            figures.entry((there, m.graph)).or_insert_with_key(of).as_ref()
        });
        h.slot = false;
        let Some(figure) = figure else { continue };
        let when = LazyCell::new(|| places::moments(&h.hold, list, fmt));
        // (What fades or colors it alone goes there with it.)
        let had = h.gripped || h.worn;
        let bare = Stuck {
            graph: m.graph,
            held: me,
            top: me,
            goes: if had { Goes::Along } else { Goes::Alone },
        };
        let whole = looks.last().filter(|_| had).map(|last| Stuck {
            top: last,
            goes: Goes::Beside,
            ..bare
        });
        let found = whole.into_iter().chain([bare]).find_map(|it| {
            let all = laid.readers_beside(&it, figure, &when);
            all.iter().any(|(_, same)| *same).then_some((it, all))
        });
        let Some((mut it, all)) = found else { continue };
        h.slot = true;
        if it.top != me {
            h.looks = looks.iter().map(|id| id.to_string()).collect();
        }
        for (r, _) in all.iter().filter(|(_, same)| !same) {
            apart.entry((*r).clone()).or_default().push(i);
        }
        // Before it is taken and after it is let go, too, while the hand is closed
        // on it: when all that sees it there by then sees it as it does now.
        let Some(closes) = &h.closes else { continue };
        it.goes = Goes::Beside;
        let span = solved.spans[i];
        h.nearby = [true, false].map(|before| {
            let near = |t: f64| {
                let l = places::local(list, t) + EARLY;
                (if before { l < span.from } else { span.until <= l }) && closes.at(When::at(t))
            };
            let when = LazyCell::new(|| places::frames(fmt, &near));
            let then = laid.readers_beside(&it, figure, &when);
            all.iter().zip(&then).all(|((_, now), (_, then))| *then || !now)
        });
    }
    apart
}

/// Shows things in the slots of the figures they are stuck to, and not in
/// their own places meanwhile. (What is worked out from them goes on as if
/// they were in those: they are seen in the same place.) What [`Holds::apart`]
/// has for one reads it in its own place all the same: a shadow it throws, a mask
/// it is the shape of as well.
pub(crate) fn in_slots(flat: &mut Flat, holds: &Holds) {
    // (What of each thing goes there: that, where it is, and its own looks.)
    type Shown<'a> = (NodeId, Vec<(String, Param)>, &'a [NodeId]);
    let mut there: BTreeMap<NodeId, Vec<Shown>> = BTreeMap::new();
    for m in holds.movers.iter().filter(|m| m.kind == Kind::Drawing) {
        let Some(solved) = m.numbers.solved() else {
            continue;
        };
        if !solved.holds.iter().any(|h| h.slot) {
            continue;
        }
        let own = held_id(&holds.scene.graphs[m.graph].prefix, &m.id);
        let Some(source) = flat.doc.nodes.get(&own).and_then(|n| n.inputs.get("source")).cloned() else {
            continue;
        };
        for (i, h) in solved.holds.iter().enumerate().filter(|(_, h)| h.slot) {
            let Some(id) = m.slot(&holds.scene, &h.hold) else {
                continue;
            };
            let params = solve::shown(&m.numbers.cell, Place::Slot(i));
            there.entry(id).or_default().push((source.clone(), params, &h.looks));
        }
        let mut copies: BTreeMap<&Vec<usize>, NodeId> = BTreeMap::new();
        for (r, holds) in holds.apart.get(&own).into_iter().flatten() {
            let next = format!("{own}/__apart{}", copies.len());
            let copy = copies.entry(holds).or_insert(next);
            let inputs = flat
                .doc
                .nodes
                .get_mut(r)
                .into_iter()
                .flat_map(|n| n.inputs.values_mut());
            inputs.filter(|s| **s == own).for_each(|s| *s = copy.clone());
        }
        let copies = copies.into_iter().map(|(holds, id)| (id, Place::Own(holds.clone())));
        for (id, place) in copies
            .chain([(own.clone(), Place::Own(Vec::new()))])
            .collect::<Vec<_>>()
        {
            let Some(mut n) = flat.doc.nodes.get(&own).cloned() else {
                continue;
            };
            n.params.extend(solve::shown(&m.numbers.cell, place));
            flat.doc.nodes.insert(id, n);
        }
    }
    for (id, things) in there {
        // (Nothing shows the figure.)
        if !flat.doc.nodes.contains_key(&id) {
            continue;
        }
        let last = things.len() - 1;
        let mut under: Option<NodeId> = None;
        for (k, (source, params, looks)) in things.into_iter().enumerate() {
            let mut n = node("transform", [], [("source", source)]);
            n.params.extend(params);
            let alone = last == 0;
            let own = if alone { id.clone() } else { format!("{id}/{k}") };
            let of = |look: usize| match look == looks.len() {
                true => own.clone(),
                false => format!("{own}/__look{look}"),
            };
            flat.doc.nodes.insert(of(0), n);
            // (It is worked out on the film's clock.)
            flat.chains.remove(&of(0));
            for (at, look) in looks.iter().enumerate() {
                let Some(mut n) = flat.doc.nodes.get(look).cloned() else {
                    continue;
                };
                n.inputs.values_mut().for_each(|s| *s = of(at));
                flat.doc.nodes.insert(of(at + 1), n);
                match flat.chains.get(look).cloned() {
                    Some(clock) => flat.chains.insert(of(at + 1), clock),
                    None => flat.chains.remove(&of(at + 1)),
                };
            }
            let Some(bg) = under.replace(own.clone()) else { continue };
            let link = if k == last {
                id.clone()
            } else {
                format!("{id}/{k}/__over")
            };
            let over = node("over", [], [("fg", own), ("bg", bg)]);
            flat.doc.nodes.insert(link.clone(), over);
            flat.chains.remove(&link);
            under = Some(link);
        }
    }
}

/// Things with a transform of their own over them.
fn held_things(holds: &Holds) -> places::Held {
    let things = holds.movers.iter().filter(|m| m.kind == Kind::Drawing);
    things
        .map(|m| ((m.graph, m.id.clone()), m.numbers.cell.clone()))
        .collect()
}

/// The figure whose hand a line moves or says where it goes, and the moment of the
/// film that is for: when it takes what is there, leaves something there, or has it
/// from.
fn whose(scene: &Scene, m: &Mover, l: &Line) -> Option<((usize, NodeId), f64)> {
    let (own, list) = (|| scene.clock(m.graph, &m.id), &scene.graphs[l.graph].chain);
    let film = match &m.kind {
        Kind::Param(k) if k.starts_with(GOES) => {
            let (at, _) = done_at(scene.node(m.graph, &m.id)?, k)?;
            places::film_time(&own(), at)
        }
        Kind::Limb(_) => {
            let Span { from, until, .. } = l.hold.when;
            let at = if from.is_finite() { from } else { until };
            places::film_time(list, at)
        }
        _ => return None,
    };
    Some(((m.graph, m.id.clone()), if film.is_finite() { film } else { 0.0 }))
}

/// What shows the figure that does what the line `l` says, when that is in another
/// picture than `me` is: a place it is told (to put something down, to throw it to) is
/// one where it is drawn, as where it walks to is.
fn who_is_told(laid: &Laid, l: &Line, me: &str) -> Option<NodeId> {
    let (list, _) = l.hold.id.rsplit_once('#')?;
    let id = list.strip_prefix(laid.scene.graphs[l.graph].prefix.as_str())?;
    let figure = laid
        .scene
        .node(l.graph, id)
        .filter(|n| n.op == "rig")
        .map(|_| laid.top(l.graph, id))?;
    let (clock, fmt) = (&laid.scene.graphs[l.graph].chain, &laid.scene.doc.format);
    let when = || places::moments(&l.hold, clock, fmt);
    let mut beside = (laid.top_first(me).into_iter()).filter_map(|way| laid.beside(me, way, &figure, &when));
    let apart = beside.any(|b| !(b.mine.is_empty() && b.theirs.is_empty()));
    apart.then_some(figure)
}

/// The step to where a hand has a thing the line `l` takes it to by the point
/// `part` of `id` (in graph `g`), when that is one a hand has it by: it may have it
/// the other way round.
fn round(laid: &Laid, m: &Mover, l: &Line, (g, id): (usize, &str), part: &Part) -> Option<Step> {
    let Part::Point(point) = part else { return None };
    let (whose, film) = whose(laid.scene, m, l).filter(|_| sided(point).0 == GRIP)?;
    let (at, thing) = match laid.held.contains_key(&(g, id.to_string())) {
        true => (g, id.to_string()),
        // (What places it is moved.)
        false => {
            let (at, thing) = laid.scene.moved(g, &format!("{id}.{point}")).ok()?;
            (at, thing.node)
        }
    };
    let cell = laid.held.get(&(at, thing.clone()))?.clone();
    let own = laid.own_point(at, &thing, part, None, 0).ok()?.steps;
    Some(Step::Round(Arc::new(solve::Round {
        cell,
        own,
        whose: solve::Whose::Hand(whose, film),
    })))
}

/// The node, laid out, whose place in the picture says what a mover's numbers
/// are in.
fn reader(laid: &Laid, m: &Mover) -> NodeId {
    match m.kind {
        Kind::Drawing => held_id(&laid.scene.graphs[m.graph].prefix, &m.id),
        _ => laid.scene.laid(m.graph, &m.id),
    }
}

/// How `me` is seen beside `others` (those it is stuck to, by lines of a list
/// on the clock `list`; none: to a place, which is beside itself), by each of
/// its ways that isn't like another: what must be open for each, and how each
/// of `others` is seen by it. Those that are open at once go by the first: as
/// it is itself, not its shadow or its image in a mirror, which are moved
/// once more, and of two such the one on top.
fn ways(
    laid: &Laid,
    me: &str,
    others: &[(Option<&NodeId>, &Hold)],
    list: &[Timing],
) -> (Vec<Windows>, Vec<Vec<Beside>>) {
    let mut keys: Vec<Vec<Vec<String>>> = Vec::new();
    let (mut windows, mut seen): (Vec<Windows>, Vec<Vec<Beside>>) = Default::default();
    let beside = |way: usize| -> (usize, Vec<Beside>) {
        let by = others.iter().map(|(o, hold)| match o {
            Some(id) => {
                let when = || places::moments(hold, list, &laid.scene.doc.format);
                let beside = laid.beside(me, way, id, &when);
                beside.unwrap_or_else(|| solve::here(Vec::new()))
            }
            None => solve::here(laid.steps_over(me, way, 0)),
        });
        (way, by.collect())
    };
    let mut all: Vec<(usize, Vec<Beside>)> = laid.top_first(me).into_iter().map(beside).collect();
    all.sort_by_key(|(_, by)| by.iter().map(|b| b.mine.len()).sum::<usize>());
    for (way, by) in all {
        let key: Vec<Vec<String>> = by.iter().map(Beside::key).collect();
        let k = keys.iter().position(|k| *k == key).unwrap_or_else(|| {
            keys.push(key);
            windows.push(Vec::new());
            seen.push(by);
            keys.len() - 1
        });
        windows[k].push(laid.windows(me, way));
    }
    (apart(windows), seen)
}

/// Windows without those every way is behind (its shot's own): they don't
/// tell ways apart, and a hold may begin or end while they are shut.
fn apart(mut ways: Vec<Windows>) -> Vec<Windows> {
    let all: Vec<Vec<Vec<Timing>>> = ways.iter().flatten().cloned().collect();
    let everywhere = |c: &Vec<Timing>| all.iter().all(|w| w.contains(c));
    for w in ways.iter_mut().flatten() {
        w.retain(|c| !everywhere(c));
    }
    ways
}

/// The points a thing is held and left by, as it is by itself when it is let go
/// (`at`, on the clock of graph `g`'s lists), and what says where it is had.
fn between(laid: &Laid, g: usize, b: &hands::Brings, at: f64) -> Result<(P, P, Option<Arc<solve::Cell>>), String> {
    let scene = laid.scene;
    let clock = &scene.graphs[g].chain;
    let when = When::at(b.at.unwrap_or_else(|| places::film_time(clock, at)));
    let at = |(what, at): &(String, Option<Param>)| -> Result<P, String> {
        let (g, name) = scene.moved(g, what)?;
        let spot = at.as_ref().map(|p| Spot::new(p, clock));
        let p = laid.own_point(g, &name.node, &name.part, spot, 0)?;
        Ok(places::apply(
            places::product(&p.steps, &scene.doc.format, when),
            p.at.at(when),
        ))
    };
    let cell = scene.moved(g, &b.held.0).ok();
    let cell = cell.and_then(|(g, name)| laid.held.get(&(g, name.node)).cloned());
    Ok((at(&b.held)?, at(&b.left)?, cell))
}

/// How far along a line (when it leads to one) what a figure does goes, by what
/// messages call that.
fn handy<'a>(scene: &Scene, m: &'a Mover) -> Vec<(&'a str, Arc<Shared>)> {
    let goes = matches!(&m.kind, Kind::Param(k) if k.starts_with(GOES));
    let Some(rig) = scene.rig(m.graph, &m.id).filter(|_| goes) else {
        return Vec::new();
    };
    let of = |l: &'a Line| {
        let key = l.key.as_deref()?;
        let (at, _) = done_at(scene.node(m.graph, &m.id)?, key)?;
        let chain = scene.clock(m.graph, &m.id);
        let film = places::film_time(&chain, if at.is_finite() { at } else { 0.0 });
        let near = solve::Handy {
            cell: m.numbers.cell.clone(),
            rig: rig.clone(),
            act: key.strip_prefix(GOES)?.to_string(),
            chain,
            film,
            kept: Default::default(),
        };
        Some((l.hold.id.as_str(), Shared::new(near)))
    };
    m.lines.iter().filter_map(of).collect()
}

/// What a mover needs to know. None when it is not in the picture, or no line
/// of it can be read.
fn solve(
    laid: &Laid,
    m: &Mover,
    me: &str,
    (handy, tips): (&BTreeMap<&str, Arc<Shared>>, &[hands::Tips]),
    problems: &mut Vec<Problem>,
) -> Option<Solved> {
    let scene = laid.scene;
    if laid.seen(me) == 0 {
        return None;
    }
    // (What a line sticks, what it is stuck to, the node that shows that, and
    // for a camera how it sees it.)
    type Read<'a> = (Hold, Point, Point, Option<NodeId>, Option<(Beside, Spot)>, &'a Line);
    let mut read: Vec<Read> = Vec::new();
    // (How a hand has it, when it says.)
    let nodes = scene.nodes(m.graph);
    let part = part_of(&scene.doc, nodes, &m.id).filter(|_| m.kind == Kind::Drawing);
    let word = part.and_then(|c| c.held.as_deref());
    let list = m.lines.first().map_or(0, |l| l.graph);
    let mut spared = false;
    for l in &m.lines {
        let clock = &scene.graphs[l.graph].chain;
        let mut bad = |message: String| {
            let p = Problem {
                node: l.hold.id.clone(),
                message,
                error: true,
            };
            if !problems.contains(&p) {
                problems.push(p);
            }
        };
        if *clock != scene.graphs[list].chain {
            bad(format!(
                "`{}` is also moved by a list on another clock: put both in one list",
                l.hold.what
            ));
            continue;
        }
        let spot = |p: &Option<Param>| p.as_ref().map(|p| Spot::new(p, clock));
        let by = match &m.kind {
            Kind::Drawing => laid.own_point(m.graph, &m.id, &l.part, spot(&l.hold.at), 0),
            Kind::Limb(_) => by_limb(laid, m, l, spot(&l.hold.at)),
            _ => Ok(solve::place(&Param::Vector(vec![0.0, 0.0]), &[])),
        };
        let by = match by {
            Ok(p) => p,
            Err(why) => {
                bad(format!("`what`: {why}"));
                continue;
            }
        };
        let found = match &l.hold.to {
            To::Place(p) => Ok((solve::place(p, clock), who_is_told(laid, l, me), None)),
            To::Named(s) => scene.find(l.graph, s).and_then(|(g, n)| {
                if (g, &n.node) == (m.graph, &m.id) && m.kind == Kind::Drawing {
                    return Err("a thing can't be stuck to itself".into());
                }
                let top = laid.top(g, &n.node);
                if laid.seen(&top) == 0 {
                    return Err(format!("`{}` is not in the picture: nothing shows it", n.node));
                }
                let mut to = laid.point(g, &n.node, &n.part, spot(&l.hold.to_at))?;
                to.steps.extend(round(laid, m, l, (g, &n.node), &n.part));
                let look = match m.kind {
                    Kind::Look => Some(
                        look_at(laid, m, &top, &|| places::moments(&l.hold, clock, &scene.doc.format))
                            .ok_or_else(|| format!("`{}` is not on a layer `{}` moves over", n.node, m.id))?,
                    ),
                    _ => None,
                };
                Ok((to, Some(top), look))
            }),
        };
        // (In a shot without what it goes to, a line of a list counts for
        // nothing.)
        let left_out = |to: &To| matches!(to, To::Named(s) if scene.counts_elsewhere(l.graph, &l.hold.what, s));
        match found {
            Ok((mut to, top, look)) => {
                let mut hold = l.hold.clone();
                if let Some(b) = &l.brings {
                    match between(laid, l.graph, b, hold.when.from) {
                        Ok((held, left, _)) if b.inside.is_some() => {
                            let v = [held[0] - left[0], held[1] - left[1]];
                            hold.offset = b.inside.as_ref().map(|i| i.offset(scene, v));
                        }
                        Ok((held, left, cell)) => {
                            let d = hold.offset.as_ref().and_then(|p| p.eval(0.0)).unwrap_or_default();
                            let more = [d.first().copied().unwrap_or(0.0), d.get(1).copied().unwrap_or(0.0)];
                            // (It stands there as that hand had it: which way round
                            // isn't known yet.)
                            let of = cell
                                .zip(whose(scene, m, l))
                                .map(|(cell, (figure, film))| solve::Leaves {
                                    cell,
                                    figure,
                                    film,
                                    held,
                                    left,
                                    more,
                                });
                            hold.offset = Some(match of {
                                Some(of) => Param::Computed(Computed {
                                    of: Shared::new(of),
                                    from: 0,
                                    len: 2,
                                }),
                                None => Param::Vector((0..2).map(|k| more[k] + held[k] - left[k]).collect()),
                            });
                        }
                        Err(why) => {
                            bad(format!("`what`: {why}"));
                            continue;
                        }
                    }
                }
                if to.line.is_some()
                    && hold.along.is_none()
                    && let Some(near) = handy.get(hold.id.as_str())
                {
                    hold.along = Some(Param::Computed(Computed {
                        of: near.clone(),
                        from: 0,
                        len: 1,
                    }));
                }
                // (What is told where it is has no place of its own that one of
                // a line could be near to: it is where the point of that is.)
                if hold.along.is_none() && !matches!(m.kind, Kind::Drawing | Kind::Limb(_)) {
                    to.line = None;
                }
                read.push((hold, by, to, top, look, l))
            }
            Err(_) if l.key.is_none() && left_out(&l.hold.to) => {}
            Err(why) => match acts::missing(laid, m, l, me, why) {
                Some((key, why)) => bad(format!("`{}`: {why}", key.or(l.key.as_deref()).unwrap_or("to"))),
                // (Wherever that is, nothing here goes there.)
                None => spared = true,
            },
        }
    }
    let ends: Vec<(Option<&NodeId>, &Hold)> = read.iter().map(|r| (r.3.as_ref(), &r.0)).collect();
    let (ways, by_way) = ways(laid, me, &ends, &scene.graphs[list].chain);
    let mut holds: Vec<Held> = Vec::new();
    let mut depths: Vec<Option<Spot>> = Vec::new();
    for (k, (hold, by, to, _, look, line)) in read.into_iter().enumerate() {
        let (beside, depth) = match look {
            // (A camera's own layer is the same by any way it is seen.)
            Some((b, d)) => (vec![b; by_way.len()], Some(d)),
            None => (by_way.iter().map(|b| b[k].clone()).collect(), None),
        };
        let mut held = Held::new(hold, beside, to, by);
        held.slot = line.slot.is_some();
        held.worn = matches!((&line.part, &line.slot), (Part::Point(p), Some(slot)) if slot.is_for(scene, p));
        let grip = matches!(&line.part, Part::Point(p) if sided(p).0 == GRIP);
        held.gripped = grip;
        held.on_foot = matches!(&line.part, Part::Point(p) if p == used::FOOT);
        let on = match &line.hold.to {
            To::Named(s) => scene.find(line.graph, s).ok(),
            To::Place(_) => None,
        };
        if let (Some(word), Some((g, on))) = (word.filter(|_| grip), &on)
            && let Some(arm) = hands::arm(scene, *g, &on.node, &on.part, 0)
        {
            held.aside = used::aside(word);
            held.eases = true;
            held.closes = held::Closes::of(scene, line.graph, &line.hold, &arm, word);
            let rig = scene.rig(arm.graph, &arm.rig);
            let far = rig.as_ref().is_some_and(|rig| rig.is_far(arm.top));
            let faces_us = rig.as_ref().and_then(|rig| rig.faces_us());
            held.side = used::side(word, far, faces_us).unwrap_or(0.0);
            held.stands = used::stands(word);
            held.walks = used::walks(word);
            // (By what it does itself, it takes it with its palm, or what it is
            // told to reach with then.)
            held.palm = match &on.part {
                Part::Item(at) => rig.as_ref().and_then(|rig| {
                    let hand = rig.hand(usize::from(far)).filter(|hand| hand != at)?;
                    let by = hands::takes(rig.clone(), arm.top);
                    let by = Spot::new(&by, &scene.clock(arm.graph, &arm.rig));
                    laid.point(*g, &on.node, &Part::Item(hand.into()), Some(by)).ok()
                }),
                Part::Point(_) | Part::Itself => None,
            };
            let foot = Part::Point(used::FOOT.into());
            held.foot = laid.own_point(m.graph, &m.id, &foot, None, 0).ok();
            let end = Part::Point(used::END.into());
            held.end = (held.stands.then(|| laid.own_point(m.graph, &m.id, &end, None, 0))).and_then(Result::ok);
            // (Told how it is turned there, it is so.)
            if held.hold.turn.is_none() {
                held.tips = Some(hands::Tips::of(tips, scene, &arm));
                held.upright = used::upright(word);
                held.keeps = part.is_some_and(|c| used::either_way(word, c));
                held.ahead = part.and_then(|c| used::handle_ahead(word, c));
            }
        }
        // (A second hand has it where it gets to, as near to its own place as
        // it can.)
        if let (Kind::Limb(_), Some((g, on))) = (&m.kind, &on)
            && matches!(&on.part, Part::Point(p) if p == GRIP_FAR)
        {
            let point = |name: &str| {
                let part = Part::Point(name.into());
                let mut p = laid.point(*g, &on.node, &part, None).ok()?;
                p.steps.extend(round(laid, m, line, (*g, &on.node), &part));
                Some(p)
            };
            held.slides = point(GRIP);
            let part = part_of(&scene.doc, scene.nodes(*g), &on.node);
            if let (Kind::Limb(top), true) = (&m.kind, part.and_then(|c| c.held.as_deref()).is_some_and(used::stands)) {
                let rig = scene.rig(m.graph, &m.id)?;
                let other = usize::from(!rig.is_far(*top));
                held.first = rig.hand(other).and_then(|hand| rig.bone(hand));
                held.foot = point(used::FOOT);
            }
        }
        if let Some((id, op)) = held.lost() {
            problems.push(Problem {
                node: held.hold.id.clone(),
                message: format!(
                    "`{}` and what it is stuck to are seen through `{id}` (a `{op}`): where that puts a point isn't known",
                    held.hold.what
                ),
                error: true,
            });
            continue;
        }
        holds.push(held);
        depths.push(depth);
    }
    if holds.is_empty() && !spared {
        return None;
    }
    // (What hands have by its grip stays the way round it is wherever it is put.)
    let taken = holds.iter().any(|h| h.eases);
    for h in holds.iter_mut().filter(|h| taken && !h.eases) {
        h.keeps = !h.worn && h.to.bone.is_none() && !matches!(h.hold.turn, Some(snap::Turn::With(_)));
    }
    let f = &scene.doc.format;
    let spans: Vec<Span> = holds
        .iter()
        .map(|h| on_frames(h.hold.when, &scene.graphs[list].chain, f.fps))
        .collect();
    Some(Solved {
        moves: match &m.kind {
            Kind::Drawing => Moves::Drawing,
            Kind::Limb(top) => Moves::Limb {
                rig: scene.rig(m.graph, &m.id)?,
                top: *top,
                bones: m
                    .bones
                    .iter()
                    .map(|(bone, own)| Touching {
                        bone: *bone,
                        own: own.clone(),
                    })
                    .collect(),
                chain: scene.clock(m.graph, &m.id),
            },
            Kind::Param(_) | Kind::Formula(_) => Moves::Param,
            Kind::Gaze => Moves::Gaze {
                amount: m.amount.clone(),
            },
            Kind::Look => Moves::Look {
                home: [f.width as f64 / 2.0, f.height as f64 / 2.0],
                depths,
            },
        },
        fmt: *f,
        reader: match m.kind {
            Kind::Drawing => Vec::new(),
            _ => scene.clock(m.graph, &m.id),
        },
        list: scene.graphs[list].chain.clone(),
        ways,
        holds,
        spans,
        own: m.own.clone(),
    })
}

/// A hold that begins in the first frame that is in it, and ends in the first
/// that no longer is (`list`: the clock of its list).
fn on_frames(s: Span, list: &[Timing], fps: f64) -> Span {
    let on = |l: f64| {
        let frame = (places::film_time(list, l) * fps - 1e-3).ceil();
        let there = places::local(list, frame / fps);
        // (A clock that starts over or stands still has no such time.)
        match (there - l).abs() * fps < 2.0 * speed(list).max(1.0) {
            true => there,
            false => l,
        }
    };
    let (from, until) = (on(s.from), on(s.until));
    match from < until {
        true => Span { from, until, ..s },
        false => s,
    }
}

/// How fast a clock goes.
fn speed(list: &[Timing]) -> f64 {
    list.iter().map(|c| c.speed).product::<f64>().abs()
}

/// The point of a limb that a line sticks.
fn by_limb(laid: &Laid, m: &Mover, l: &Line, at: Option<Spot>) -> Result<Point, String> {
    let (g, n) = laid.scene.moved(l.graph, &l.hold.what)?;
    let p = laid.own_point(g, &n.node, &n.part, at, 0)?;
    match &p.bone {
        Some(b) if (b.graph, &b.rig_id) == (m.graph, &m.id) => Ok(p),
        _ => Err(format!("`{}` is no end of an arm or leg", l.hold.what)),
    }
}

/// How a camera sees a thing when a line counts: what is over the thing within
/// its layer, and the layer's depth.
fn look_at(laid: &Laid, m: &Mover, top: &str, when: &dyn Fn() -> Vec<When>) -> Option<(Beside, Spot)> {
    let layers: HashMap<NodeId, &ultrafast_graph::Item> = laid.scene.layers(m.graph, &m.id).into_iter().collect();
    let layer = |k: usize| laid.over(top, k).iter().position(|id| layers.contains_key(*id));
    let k = *laid.seen_first(top, &|k| layer(k).is_some(), when).first()?;
    let i = layer(k)?;
    let depth = layers[laid.over(top, k)[i]].params.get("parallax").cloned();
    let clock = laid.scene.clock(m.graph, &m.id);
    let mut shared = laid.steps_over(top, k, 0);
    let theirs = laid.steps_over(top, k, i + 1);
    shared.truncate(shared.len() - theirs.len());
    Some((
        Beside {
            shared,
            mine: Vec::new(),
            depth: laid.depth(&theirs),
            theirs,
            way: k,
        },
        Spot::new(&depth.unwrap_or(Param::Number(1.0)), &clock),
    ))
}
