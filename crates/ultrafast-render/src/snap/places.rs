//! Where points are: names, read in the graph they are written in, and the
//! transforms each point is seen through once the film is laid out.

use crate::ops::{self, Affine};
use crate::schema;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use ultrafast_graph::rig::Rig;
use ultrafast_graph::snap::{Name, Part};
use ultrafast_graph::{Document, Flat, Format, Item, Node, NodeId, Param, Timing};

pub(crate) type P = [f64; 2];

/// Seconds [`When::just_before`] goes back. (More than clocks are ever off.)
const JUST: f64 = 2.0 * ultrafast_graph::snap::EARLY;

/// A moment of the film: params are read at `t`, windows at `frame`, the time
/// of the frame it belongs to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct When {
    pub t: f64,
    pub frame: f64,
}

impl When {
    /// A moment a frame is drawn at.
    pub fn at(t: f64) -> When {
        When { t, frame: t }
    }

    /// The moment just before a time of the film: of a frame's, the last one
    /// of the frame before it.
    pub fn just_before(t: f64) -> When {
        When::at(t - JUST)
    }

    /// Any moment: a sample of a frame, or just before one.
    pub fn of(t: f64, fps: f64) -> When {
        let mut frame = (t * fps).round();
        let early = frame / fps - t;
        if (early - JUST).abs() < 0.25 * JUST {
            frame -= 1.0;
        }
        When { t, frame: frame / fps }
    }
}

/// What a clock (its windows aside) reads at a time of the film.
pub(crate) fn local(chain: &[Timing], t: f64) -> f64 {
    chain.iter().fold(t, |t, c| c.local(t))
}

/// The time of the film when a clock reads `l` (the first, when it loops).
pub(crate) fn film_time(chain: &[Timing], l: f64) -> f64 {
    chain.iter().rev().fold(l, |l, c| match c.speed {
        0.0 => c.offset,
        s => l / s + c.offset,
    })
}

pub(crate) fn apply(m: Affine, p: P) -> P {
    let (x, y) = m.apply(p[0], p[1]);
    [x, y]
}

/// `m` without its move.
pub(crate) fn turns(m: Affine) -> Affine {
    let [a, b, c, d, ..] = m.0;
    Affine([a, b, c, d, 0.0, 0.0])
}

/// A clock without its windows.
fn clock(t: Timing) -> Timing {
    Timing {
        in_point: None,
        out_point: None,
        ..t
    }
}

/// A graph of the film: its own, or a component's for one instance of it.
pub(crate) struct Graph {
    /// What its nodes' ids begin with once the film is laid out.
    pub prefix: String,
    pub component: Option<String>,
    /// The clock of what is in it.
    pub chain: Vec<Timing>,
    /// The graph it is in, and the instance it is there.
    pub of: Option<(usize, NodeId)>,
    /// What its picture reads, once that was asked.
    reads: OnceLock<HashSet<NodeId>>,
}

/// A document by its graphs, with the names in them.
pub(crate) struct Scene {
    pub doc: Document,
    pub graphs: Vec<Graph>,
    inner: HashMap<(usize, NodeId), usize>,
    rigs: Mutex<HashMap<(usize, NodeId), Option<Arc<Rig>>>>,
}

/// Components deeper than this are left to flattening (which rejects rings).
const DEPTH: usize = 32;

/// What the components that shots and groups become are called first.
const SHOT: &str = "sequence:";

impl Scene {
    pub fn of(doc: Document) -> Scene {
        let mut s = Scene {
            doc,
            graphs: Vec::new(),
            inner: HashMap::new(),
            rigs: Default::default(),
        };
        s.add(
            Graph {
                prefix: String::new(),
                component: None,
                chain: Vec::new(),
                of: None,
                reads: OnceLock::new(),
            },
            0,
        );
        s
    }

    fn add(&mut self, g: Graph, depth: usize) -> usize {
        let at = self.graphs.len();
        let (prefix, chain) = (g.prefix.clone(), g.chain.clone());
        self.graphs.push(g);
        if depth >= DEPTH {
            return at;
        }
        let instances: Vec<(NodeId, String, Option<Timing>)> = self
            .nodes(at)
            .iter()
            .filter(|(_, n)| self.doc.components.contains_key(&n.op))
            .map(|(id, n)| (id.clone(), n.op.clone(), n.timing))
            .collect();
        for (id, component, timing) in instances {
            let g = Graph {
                prefix: format!("{prefix}{id}/"),
                component: Some(component),
                chain: chain.iter().copied().chain(timing.map(clock)).collect(),
                of: Some((at, id.clone())),
                reads: OnceLock::new(),
            };
            let k = self.add(g, depth + 1);
            self.inner.insert((at, id), k);
        }
        at
    }

    pub fn nodes(&self, g: usize) -> &BTreeMap<NodeId, Node> {
        match &self.graphs[g].component {
            None => &self.doc.nodes,
            Some(c) => &self.doc.components[c].nodes,
        }
    }

    pub fn node(&self, g: usize, id: &str) -> Option<&Node> {
        self.nodes(g).get(id)
    }

    /// The graph inside an instance.
    pub fn inside(&self, g: usize, id: &str) -> Option<usize> {
        self.inner.get(&(g, id.to_string())).copied()
    }

    /// The node a graph shows.
    pub fn output(&self, g: usize) -> &NodeId {
        match &self.graphs[g].component {
            None => &self.doc.output,
            Some(c) => &self.doc.components[c].output,
        }
    }

    /// The id of the node that makes `id`'s picture, laid out.
    pub fn laid(&self, g: usize, id: &str) -> NodeId {
        let prefix = &self.graphs[g].prefix;
        match (self.node(g, id), self.inside(g, id)) {
            // (A timed instance shows through its gate.)
            (Some(n), Some(_)) if n.timing.is_some_and(|t| t.has_window()) => format!("{prefix}{id}/__gate"),
            (_, Some(k)) => self.laid(k, self.output(k)),
            _ => format!("{prefix}{id}"),
        }
    }

    /// The clock a node's params are on.
    pub fn clock(&self, g: usize, id: &str) -> Vec<Timing> {
        let own = self.node(g, id).and_then(|n| n.timing).map(clock);
        self.graphs[g].chain.iter().copied().chain(own).collect()
    }

    /// The figure a `rig` node is.
    pub fn rig(&self, g: usize, id: &str) -> Option<Arc<Rig>> {
        let key = (g, id.to_string());
        let rigs = || self.rigs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = rigs().get(&key) {
            return r.clone();
        }
        let made = self.node(g, id).filter(|n| n.op == "rig").and_then(|n| Rig::of(n).0);
        let made = made.map(Arc::new);
        rigs().insert(key, made.clone());
        made
    }

    /// What a name written in graph `g` means: the graph it is in, the node,
    /// and what of it.
    pub fn find(&self, g: usize, s: &str) -> Result<(usize, Name), String> {
        // What its instance is given on a port.
        if let Some(rest) = s.strip_prefix('$') {
            let (port, part) = match rest.find(['.', '#']) {
                Some(i) => (&rest[..i], &rest[i..]),
                None => (rest, ""),
            };
            let given = self.graphs[g].of.as_ref().and_then(|(up, id)| {
                let source = self.node(*up, id)?.inputs.get(port)?;
                Some((*up, super::thing(source).to_string()))
            });
            return match given {
                Some((up, source)) => self.find(up, &format!("{source}{part}")),
                None => Err(format!("nothing is connected to `${port}`")),
            };
        }
        let mut there = self.means(g, s);
        match there.len() {
            0 => Err(self.missing(g, s)),
            1 => Ok(there.remove(0)),
            n => Err(format!(
                "`{s}` is shown {n} times, in {}: put the other end of the line with one of them",
                self.holders(g, &there)
            )),
        }
    }

    /// What a line of graph `g` moves. (What is in the graph, shown or not:
    /// shots and groups have their own copies of the lines on what they show.)
    pub fn moved(&self, g: usize, s: &str) -> Result<(usize, Name), String> {
        match Name::of(s, self.nodes(g)) {
            Some(n) => Ok((g, n)),
            None => self.find(g, s),
        }
    }

    /// Whether a line on `s` is copied to graph `g` and nothing shows `s`
    /// there, but where another copy of the line is.
    pub fn is_spare(&self, g: usize, s: &str) -> bool {
        let there = self.means(self.written(g), s);
        there.iter().any(|(k, n)| *k != g && self.shown(*k, &n.node))
    }

    /// What a name could mean in graph `g`: what that shows, else what shots
    /// and groups in it do.
    fn means(&self, g: usize, s: &str) -> Vec<(usize, Name)> {
        let here: Vec<(usize, Name)> = Name::of(s, self.nodes(g)).map(|n| (g, n)).into_iter().collect();
        if here.iter().any(|(_, n)| self.reads(g, &n.node)) {
            return here;
        }
        let mut there = Vec::new();
        self.in_shots(g, s, &mut there);
        let (shown, hidden) = there.into_iter().partition(|(k, n)| self.shown(*k, &n.node));
        let mut best = [shown, here, hidden].into_iter();
        best.find(|found: &Vec<_>| !found.is_empty()).unwrap_or_default()
    }

    fn in_shots(&self, g: usize, s: &str, out: &mut Vec<(usize, Name)>) {
        for k in self.shots(g) {
            let found = Name::of(s, self.nodes(k));
            let shown = found.as_ref().is_some_and(|n| self.reads(k, &n.node));
            out.extend(found.map(|n| (k, n)));
            if !shown {
                self.in_shots(k, s, out);
            }
        }
    }

    /// The shots and groups right in a graph.
    fn shots(&self, g: usize) -> impl Iterator<Item = usize> {
        let made = self.nodes(g).iter().filter(|(_, n)| n.op.starts_with(SHOT));
        made.filter_map(move |(id, _)| self.inside(g, id))
    }

    /// The graph a shot or group is in, and the instance it is there.
    fn around(&self, g: usize) -> Option<(usize, &str)> {
        let Graph { component, of, .. } = &self.graphs[g];
        let (up, id) = of.as_ref()?;
        let shot = component.as_ref().is_some_and(|c| c.starts_with(SHOT));
        shot.then_some((*up, id.as_str()))
    }

    /// The graph what is in graph `g` was written in.
    pub fn written(&self, g: usize) -> usize {
        self.around(g).map_or(g, |(up, _)| self.written(up))
    }

    /// Whether graph `g`'s picture reads a node.
    fn reads(&self, g: usize, id: &str) -> bool {
        let all = self.graphs[g].reads.get_or_init(|| {
            let mut seen = HashSet::new();
            let mut stack = vec![self.output(g)];
            while let Some(at) = stack.pop() {
                if let Some(n) = self.nodes(g).get(at)
                    && seen.insert(at.clone())
                {
                    stack.extend(n.sources());
                }
            }
            seen
        });
        all.contains(id)
    }

    /// Whether the film shows a node of graph `g`.
    fn shown(&self, g: usize, id: &str) -> bool {
        let up = self.graphs[g].of.as_ref();
        self.reads(g, id) && up.is_none_or(|(up, at)| self.shown(*up, at))
    }

    /// Why a name means nothing in graph `g`: there is no such thing, or it is
    /// around the shot or group this is.
    fn missing(&self, g: usize, s: &str) -> String {
        let mut at = g;
        while let Some((up, id)) = self.around(at) {
            let there = self.means(up, s);
            if let Some((k, Name { node, .. })) = there.first() {
                let (mine, so) = self.called(up, id);
                return match (*k == up, self.reads(up, node)) {
                    (true, false) => format!("`{node}` is not in the picture: nothing shows it"),
                    (true, true) => format!("`{node}` is outside {mine}, and the other end of the line is in it: {so}"),
                    (false, _) => format!(
                        "`{node}` is in {}, and the other end of the line is in {mine}: {so}",
                        self.holders(up, &there)
                    ),
                };
            }
            at = up;
        }
        let first = s.split(['.', '#']).next().unwrap_or(s);
        let mut names = BTreeSet::new();
        self.names(at, &mut names);
        format!("there is no `{first}`{}", closest(first, names.into_iter()))
    }

    /// The names in a graph and in its shots and groups (but those made for
    /// them).
    fn names<'a>(&'a self, g: usize, out: &mut BTreeSet<&'a str>) {
        out.extend(self.nodes(g).keys().map(String::as_str).filter(|id| !id.contains('/')));
        self.shots(g).for_each(|k| self.names(k, out));
    }

    /// The shots and groups of graph `g` that things are in, as messages list
    /// them.
    fn holders(&self, g: usize, things: &[(usize, Name)]) -> String {
        let mut all: Vec<String> = Vec::new();
        for (k, _) in things {
            let mut at = *k;
            while let Some((up, id)) = self.around(at).filter(|_| at != g) {
                if up == g {
                    all.push(self.called(g, id).0);
                }
                at = up;
            }
        }
        all.dedup();
        match all.as_slice() {
            [a, b, more @ ..] if !more.is_empty() => format!("{a}, {b} and {} more", more.len()),
            all => all.join(" and "),
        }
    }

    /// A shot or group (its instance in graph `g`), as messages name it, and
    /// how something in it can be stuck to what isn't.
    fn called(&self, g: usize, id: &str) -> (String, String) {
        let nodes = self.nodes(g);
        let made = |(i, _): &(usize, &str)| nodes.contains_key(&format!("{}/empty", &id[..*i]));
        let Some((i, _)) = id.match_indices('/').find(made) else {
            return (format!("`{id}`"), "put both in one".to_string());
        };
        let (of, name) = (&id[..i], &id[i + 1..]);
        let over = |port: &str, what: &str| {
            let source = nodes.get(of).and_then(|n| n.inputs.get(port));
            source.is_some_and(|s| s.strip_prefix(of) == Some(what))
        };
        if name == "in" && over("fg", "/in") && over("bg", "/empty") {
            return (
                format!("the group `{of}`"),
                format!("put both in one group, or name `{of}` itself (with `at`)"),
            );
        }
        let shot = match name.strip_suffix("/__with") {
            Some(name) => format!("the cover of `{name}`"),
            None => format!("the shot `{name}`"),
        };
        (shot, "put both in one shot".to_string())
    }

    /// The transforms a camera moves its layers by, laid out, each with the
    /// item of its scene.
    pub fn layers(&self, g: usize, camera: &str) -> Vec<(NodeId, &Item)> {
        let prefix = &self.graphs[g].prefix;
        let world = || {
            let mut at = self.node(g, camera)?.inputs.get("scene")?;
            // (No further than a chain can be.)
            for _ in 0..self.nodes(g).len() {
                let n = self.node(g, at)?;
                match n.op.as_str() {
                    "toon" | "relight" => at = n.inputs.get("source")?,
                    _ => return Some(n),
                }
            }
            None
        };
        let items = world().map_or(&[][..], |n| &n.items);
        let shown = items.iter().filter(|i| i.source.is_some()).enumerate();
        shown
            .map(|(k, i)| (format!("{prefix}{camera}/{}", i.name(k)), i))
            .collect()
    }

    /// The points a component has, as messages list them.
    fn points_of(&self, g: usize, id: &str) -> Vec<String> {
        let Some(k) = self.inside(g, id) else {
            return Vec::new();
        };
        let Some(c) = &self.graphs[k].component else {
            return Vec::new();
        };
        self.doc.components[c].points.keys().cloned().collect()
    }
}

/// `(did you mean ...?)`, when one is close.
pub(crate) fn closest<'a>(s: &str, among: impl Iterator<Item = &'a str>) -> String {
    among
        .map(|n| (schema::edit_distance(n, s), n))
        .min()
        .filter(|(d, n)| *d <= 3 && *d < n.len().max(s.len()))
        .map(|(_, n)| format!(" (did you mean `{n}`?)"))
        .unwrap_or_default()
}

/// A number or a point over time, on a clock.
#[derive(Debug, Clone)]
pub(crate) struct Spot {
    pub value: Param,
    pub clock: Vec<Timing>,
}

impl Spot {
    pub fn fixed(p: P) -> Spot {
        Spot {
            value: Param::Vector(p.to_vec()),
            clock: Vec::new(),
        }
    }

    pub fn new(value: &Param, clock: &[Timing]) -> Spot {
        Spot {
            value: value.clone(),
            clock: clock.to_vec(),
        }
    }

    pub fn at(&self, when: When) -> P {
        match self.value.eval(local(&self.clock, when.t)).as_deref() {
            Some([x, y, ..]) => [*x, *y],
            Some([x]) => [*x, *x],
            _ => [0.0; 2],
        }
    }

    pub fn num(&self, when: When) -> f64 {
        let v = self.value.eval(local(&self.clock, when.t));
        v.and_then(|v| v.first().copied()).unwrap_or(0.0)
    }

    pub fn moves(&self) -> bool {
        self.value.is_animated()
    }
}

/// One thing that moves what is under it.
#[derive(Clone)]
pub(crate) enum Step {
    /// A transform.
    Moved {
        id: NodeId,
        node: Arc<Node>,
        chain: Vec<Timing>,
    },
    /// A bone of a figure, with the figure.
    Bone {
        rig: Arc<Rig>,
        bone: usize,
        chain: Vec<Timing>,
    },
    /// A figure, whatever its bones do.
    Figure { rig: Arc<Rig>, chain: Vec<Timing> },
    /// What it does to a point isn't known.
    Lost { id: NodeId, op: String },
}

impl Step {
    pub fn affine(&self, fmt: &Format, when: When) -> Affine {
        match self {
            // (Outside its window a transform passes its source on.)
            Step::Moved { node, chain, .. } => match ultrafast_graph::resolve_chain_at(chain, when.t, when.frame) {
                Some(t) => ops::transform_affine(node, fmt, t),
                None => Affine::IDENTITY,
            },
            Step::Bone { rig, bone, chain } => Affine(rig.bone_at(*bone, local(chain, when.t))),
            Step::Figure { rig, chain } => Affine(rig.root_at(local(chain, when.t))),
            Step::Lost { .. } => Affine::IDENTITY,
        }
    }

    fn moves(&self) -> bool {
        match self {
            Step::Moved { node, chain, .. } => node.is_animated() || chain.iter().any(Timing::has_window),
            Step::Bone { rig, .. } | Step::Figure { rig, .. } => rig.moves(),
            Step::Lost { .. } => false,
        }
    }
}

/// Every step of `steps` (outermost first) as one.
pub(crate) fn product(steps: &[Step], fmt: &Format, when: When) -> Affine {
    steps.iter().fold(Affine::IDENTITY, |m, s| m.mul(s.affine(fmt, when)))
}

pub(crate) fn any_moves(steps: &[Step]) -> bool {
    steps.iter().any(Step::moves)
}

pub(crate) fn lost(steps: &[Step]) -> Option<(&NodeId, &str)> {
    steps.iter().find_map(|s| match s {
        Step::Lost { id, op } => Some((id, op.as_str())),
        _ => None,
    })
}

/// A bone of a figure.
#[derive(Clone)]
pub(crate) struct OfBone {
    pub graph: usize,
    pub rig_id: NodeId,
    pub bone: usize,
}

/// A point of a thing: what moves it between where the thing is shown and
/// what it is drawn in, and where it is in that.
#[derive(Clone)]
pub(crate) struct Point {
    pub steps: Vec<Step>,
    pub at: Spot,
    /// The way it faces, degrees.
    pub angle: Option<f64>,
    /// The line it is.
    pub line: Option<Arc<Vec<P>>>,
    pub bone: Option<OfBone>,
}

/// Ops that show their source where it is: what it has, they have.
fn shows_source(op: &str) -> bool {
    matches!(
        op,
        "opacity"
            | "toon"
            | "relight"
            | "mask"
            | "adjust"
            | "levels"
            | "color_matrix"
            | "lut"
            | "invert"
            | "tint"
            | "threshold"
            | "crop"
            | "blur"
            | "group"
    )
}

/// Ops over which a point is not where it was drawn.
fn loses(op: &str) -> bool {
    matches!(
        op,
        "corner_pin"
            | "twirl"
            | "tile"
            | "stack"
            | "instances"
            | "render3d"
            | "mesh"
            | "particles"
            | "swarm"
            | "fluid"
            | "feedback"
    )
}

/// A film laid out, and how each of its nodes is seen.
pub(crate) struct Laid<'a> {
    pub scene: &'a Scene,
    pub flat: &'a Flat,
    /// Things with a transform of their own over them, by graph and id.
    pub held: HashSet<(usize, NodeId)>,
    /// Those transforms.
    holders: HashSet<NodeId>,
    ids: Vec<&'a NodeId>,
    index: HashMap<&'a str, usize>,
    /// The ways each node is seen: the moves on its way to the output, and
    /// what it was reached from (a node, and which of its ways).
    ways: Vec<Vec<Way>>,
    /// The transforms cameras move their layers by.
    layers: HashSet<NodeId>,
}

#[derive(Clone, Copy)]
struct Way {
    moves: usize,
    via: Option<(usize, usize)>,
}

/// More ways to see one node than this are not told apart.
const WAYS: usize = 64;

/// How a thing is seen beside another: the transforms over each, from where
/// they part (outermost first), and those they share.
#[derive(Clone)]
pub(crate) struct Beside {
    pub shared: Vec<Step>,
    /// Over the first.
    pub mine: Vec<Step>,
    /// Over the second.
    pub theirs: Vec<Step>,
    /// How many of those, from the outermost on, put it at the depth it is
    /// at: up to its camera's.
    pub depth: usize,
    /// Which of the second's ways this is.
    pub way: usize,
}

impl Beside {
    /// What tells it from another.
    pub fn key(&self) -> Vec<String> {
        let of = |s: &Step| match s {
            Step::Moved { id, .. } | Step::Lost { id, .. } => id.clone(),
            _ => String::new(),
        };
        let gap = std::iter::once("|".to_string());
        self.mine
            .iter()
            .map(of)
            .chain(gap)
            .chain(self.theirs.iter().map(of))
            .collect()
    }
}

impl<'a> Laid<'a> {
    pub fn of(scene: &'a Scene, flat: &'a Flat, held: HashSet<(usize, NodeId)>) -> Laid<'a> {
        let holder = |(g, id): &(usize, NodeId)| super::held_id(&scene.graphs[*g].prefix, id);
        let mut laid = Laid {
            scene,
            flat,
            holders: held.iter().map(holder).collect(),
            held,
            ids: Vec::new(),
            index: HashMap::new(),
            ways: Vec::new(),
            layers: HashSet::new(),
        };
        for g in 0..scene.graphs.len() {
            for (id, _) in scene.nodes(g).iter().filter(|(_, n)| n.op == "camera2d") {
                laid.layers.extend(scene.layers(g, id).into_iter().map(|(id, _)| id));
            }
        }
        let Ok(order) = flat.doc.reachable_topo_order() else {
            return laid;
        };
        for id in &order {
            let Some((id, _)) = flat.doc.nodes.get_key_value(id) else {
                continue;
            };
            laid.index.insert(id, laid.ids.len());
            laid.ids.push(id);
        }
        laid.ways = vec![Vec::new(); laid.ids.len()];
        // Moves on a way, as a list that shares its beginning.
        let mut known: HashMap<(usize, usize), usize> = HashMap::new();
        let mut count = 1;
        if let Some(o) = laid.index.get(flat.doc.output.as_str()) {
            laid.ways[*o].push(Way { moves: 0, via: None });
        }
        for r in (0..laid.ids.len()).rev() {
            let n = &flat.doc.nodes[laid.ids[r]];
            let moves = n.op == "transform" || loses(&n.op);
            for (k, w) in laid.ways[r].clone().into_iter().enumerate() {
                let over = match moves {
                    false => w.moves,
                    true => *known.entry((w.moves, r)).or_insert_with(|| {
                        count += 1;
                        count - 1
                    }),
                };
                for s in n.inputs.values() {
                    let Some(&s) = laid.index.get(s.as_str()) else {
                        continue;
                    };
                    let there = &mut laid.ways[s];
                    if there.len() < WAYS && !there.iter().any(|x| x.moves == over) {
                        there.push(Way {
                            moves: over,
                            via: Some((r, k)),
                        });
                    }
                }
            }
        }
        laid
    }

    /// How many ways a node is seen (none: not in the picture).
    pub fn seen(&self, id: &str) -> usize {
        self.index.get(id).map_or(0, |i| self.ways[*i].len())
    }

    /// The clocks whose windows must be open for a node to be seen by one of
    /// its ways.
    pub fn windows(&self, id: &str, way: usize) -> Vec<Vec<Timing>> {
        let Some(&i) = self.index.get(id) else {
            return Vec::new();
        };
        let path = self.path(i, way);
        let windowed = |r: &NodeId| {
            // (What holds a thing is on the film's clock, and shown by the
            // thing's.)
            let chain = match self.holders.contains(r) {
                true => self.flat.chains.get(self.flat.doc.nodes[r].inputs.get("source")?)?,
                false => self.flat.chains.get(r)?,
            };
            chain.iter().any(Timing::has_window).then(|| chain.clone())
        };
        let over = path.windows(2).filter_map(|w| {
            let (r, s) = (self.ids[w[0].0], self.ids[w[1].0]);
            // (Closed, a composite shows what it is over, and an effect what
            // it is on.)
            let inputs = &self.flat.doc.nodes[r].inputs;
            let through = ["bg", "a", "source"].iter().find_map(|p| inputs.get(*p));
            windowed(r).filter(|_| through != Some(s))
        });
        over.chain(windowed(self.ids[i])).collect()
    }

    /// How faded a node is by one of its ways: opacities, and their clocks.
    pub fn fades(&self, id: &str, way: usize) -> Vec<(Param, Vec<Timing>)> {
        let of = |r: &NodeId| {
            let n = &self.flat.doc.nodes[r];
            let p = n.params.get("opacity").filter(|p| !matches!(p, Param::Text(_)))?;
            Some((p.clone(), self.flat.chains.get(r).cloned().unwrap_or_default()))
        };
        let me = self.index.get(id).map(|i| self.ids[*i]);
        self.over(id, way).into_iter().chain(me).filter_map(of).collect()
    }

    /// From the output down to a node, by one of its ways.
    fn path(&self, node: usize, way: usize) -> Vec<(usize, usize)> {
        let mut out = vec![(node, way)];
        let mut at = (node, way);
        while let Some(up) = self.ways[at.0][at.1].via {
            out.push(up);
            at = up;
        }
        out.reverse();
        out
    }

    /// The nodes over a node by one of its ways, the output first.
    pub fn over(&self, id: &str, way: usize) -> Vec<&'a NodeId> {
        let Some(&i) = self.index.get(id) else {
            return Vec::new();
        };
        let mut path = self.path(i, way);
        path.pop();
        path.into_iter().map(|(n, _)| self.ids[n]).collect()
    }

    /// The transforms over a node by one of its ways, from the `from`th of the
    /// nodes over it on.
    pub fn steps_over(&self, id: &str, way: usize, from: usize) -> Vec<Step> {
        let Some(&i) = self.index.get(id) else {
            return Vec::new();
        };
        let path = self.path(i, way);
        self.steps(&path[from..path.len() - 1])
    }

    fn step(&self, i: usize) -> Option<Step> {
        let id = self.ids[i];
        let n = &self.flat.doc.nodes[id];
        match n.op.as_str() {
            "transform" => Some(Step::Moved {
                id: id.clone(),
                node: Arc::new(n.clone()),
                chain: match self.holders.contains(id) {
                    true => Vec::new(),
                    false => self.flat.chains.get(id).cloned().unwrap_or_default(),
                },
            }),
            op if loses(op) => Some(Step::Lost {
                id: id.clone(),
                op: op.to_string(),
            }),
            _ => None,
        }
    }

    fn steps(&self, path: &[(usize, usize)]) -> Vec<Step> {
        path.iter().filter_map(|(n, _)| self.step(*n)).collect()
    }

    /// How `b` is seen beside `a`, by one of `a`'s ways: by the way of `b`
    /// that shares the most of it.
    pub fn beside(&self, a: &str, way: usize, b: &str) -> Option<Beside> {
        let (&a, &b) = (self.index.get(a)?, self.index.get(b)?);
        if self.ways[a].len() <= way {
            return None;
        }
        let mine = self.path(a, way);
        let up = &mine[..mine.len() - 1];
        let mut best: Option<(usize, Vec<(usize, usize)>, usize)> = None;
        for k in 0..self.ways[b].len() {
            let mut theirs = self.path(b, k);
            theirs.pop();
            let shared = up.iter().zip(&theirs).take_while(|(x, y)| x.0 == y.0).count();
            if best.as_ref().is_none_or(|(s, ..)| shared > *s) {
                best = Some((shared, theirs, k));
            }
        }
        let (shared, theirs, way) = best?;
        let theirs = self.steps(&theirs[shared..]);
        Some(Beside {
            shared: self.steps(&up[..shared]),
            mine: self.steps(&up[shared..]),
            depth: self.depth(&theirs),
            theirs,
            way,
        })
    }

    /// How many of `steps` go down to the last camera's layer.
    pub fn depth(&self, steps: &[Step]) -> usize {
        let layer = |s: &Step| matches!(s, Step::Moved { id, .. } if self.layers.contains(id));
        steps.iter().rposition(layer).map_or(0, |i| i + 1)
    }

    /// What moves `to` under `from` (which is its own first step, when it
    /// moves something), both laid out.
    fn down(&self, from: &str, to: &str) -> Option<Vec<Step>> {
        let nodes = &self.flat.doc.nodes;
        let mut came: HashMap<&str, &str> = HashMap::new();
        let mut stack = vec![from];
        let mut found = from == to;
        while let Some(at) = stack.pop() {
            if found {
                break;
            }
            for s in nodes.get(at)?.inputs.values() {
                if s.as_str() != from && !came.contains_key(s.as_str()) {
                    came.insert(s, at);
                    found |= s == to;
                    stack.push(s);
                }
            }
        }
        if !found {
            return None;
        }
        let mut out = Vec::new();
        let mut at = to;
        while at != from {
            at = came[at];
            out.extend(self.index.get(at).and_then(|i| self.step(*i)));
        }
        out.reverse();
        Some(out)
    }

    /// The node whose picture `id` is, with the transform that holds it.
    pub fn top(&self, g: usize, id: &str) -> NodeId {
        match self.held.contains(&(g, id.to_string())) {
            true => super::held_id(&self.scene.graphs[g].prefix, id),
            false => self.scene.laid(g, id),
        }
    }

    /// The point `part` of a node, from where the node is shown. `at`: where
    /// on it, when the name doesn't say.
    pub fn point(&self, g: usize, id: &str, part: &Part, at: Option<Spot>) -> Result<Point, String> {
        let mut p = self.own_point(g, id, part, at, 0)?;
        if self.held.contains(&(g, id.to_string())) {
            let top = self.top(g, id);
            let step = self.index.get(top.as_str()).and_then(|i| self.step(*i));
            p.steps.splice(0..0, step);
        }
        Ok(p)
    }

    /// The same without the transform that holds it.
    pub fn own_point(&self, g: usize, id: &str, part: &Part, at: Option<Spot>, depth: usize) -> Result<Point, String> {
        let scene = self.scene;
        if depth > DEPTH {
            return Err(format!("`{id}` nests too deeply"));
        }
        let Some(n) = scene.node(g, id) else {
            return Err(format!("there is no `{id}`"));
        };
        let plain = |steps: Vec<Step>, at: Option<Spot>| Point {
            steps,
            at: at.unwrap_or_else(|| Spot::fixed([0.0; 2])),
            angle: None,
            line: None,
            bone: None,
        };
        if let Some(k) = scene.inside(g, id) {
            return self.point_inside(g, id, k, part, at, depth);
        }
        if n.op == "rig" {
            let Some(rig) = scene.rig(g, id) else {
                return Err(format!("`{id}` can't be drawn (check says why)"));
            };
            let chain = scene.clock(g, id);
            let name = match part {
                Part::Itself => return Ok(plain(vec![Step::Figure { rig, chain }], at)),
                Part::Item(b) | Part::Point(b) => b,
            };
            let Some(bone) = rig.bone(name) else {
                // (A param of it that is a point.)
                if let (true, Some(value)) = (schema::is_point("rig", name), n.params.get(name.as_str())) {
                    return Ok(plain(Vec::new(), Some(Spot::new(value, &chain))));
                }
                let have: Vec<&str> = rig.bones().map(|b| b.0).collect();
                let near = closest(name, have.iter().copied());
                return Err(format!("`{id}` has no bone `{name}`{near}; it has {}", have.join(", ")));
            };
            let (from, end) = (rig.pivot(bone), rig.end(bone));
            let long = (end[0] - from[0]).hypot(end[1] - from[1]) > 1e-9;
            return Ok(Point {
                at: at.unwrap_or_else(|| Spot::fixed(end)),
                angle: long.then(|| (end[1] - from[1]).atan2(end[0] - from[0]).to_degrees()),
                bone: Some(OfBone {
                    graph: g,
                    rig_id: id.to_string(),
                    bone,
                }),
                ..plain(vec![Step::Bone { rig, bone, chain }], None)
            });
        }
        let source = n.inputs.get("source").filter(|s| scene.node(g, s).is_some());
        if let (true, Some(s)) = (matches!(n.op.as_str(), "transform" | "pin3d"), source) {
            let (top, under) = (scene.laid(g, id), self.top(g, s));
            let Some(mut steps) = self.down(&top, &under) else {
                return Err(format!("`{id}` is not in the picture"));
            };
            if *part == Part::Itself {
                return Ok(plain(steps, at));
            }
            let mut p = self.point_at(g, s, part, at, depth)?;
            steps.append(&mut p.steps);
            return Ok(Point { steps, ..p });
        }
        match (part, source) {
            (Part::Itself, _) => Ok(plain(Vec::new(), at)),
            // A param that is a point.
            (Part::Point(name), _) if schema::is_point(&n.op, name) => {
                let Some(value) = n.params.get(name) else {
                    return Err(format!("`{id}` says no `{name}`"));
                };
                Ok(plain(Vec::new(), Some(Spot::new(value, &scene.clock(g, id)))))
            }
            (_, Some(s)) if shows_source(&n.op) => self.point_at(g, s, part, at, depth),
            (Part::Item(name) | Part::Point(name), _) => Err(format!(
                "`{id}` is a `{}`: it has no `{name}`. Say where on it with `at` or `to_at` (px as it is drawn)",
                n.op
            )),
        }
    }

    /// [`Laid::point`], further in.
    fn point_at(&self, g: usize, id: &str, part: &Part, at: Option<Spot>, depth: usize) -> Result<Point, String> {
        let mut p = self.own_point(g, id, part, at, depth + 1)?;
        if self.held.contains(&(g, id.to_string())) {
            let top = self.top(g, id);
            let step = self.index.get(top.as_str()).and_then(|i| self.step(*i));
            p.steps.splice(0..0, step);
        }
        Ok(p)
    }

    /// A point of an instance (`k`: the graph inside it).
    fn point_inside(
        &self,
        g: usize,
        id: &str,
        k: usize,
        part: &Part,
        at: Option<Spot>,
        depth: usize,
    ) -> Result<Point, String> {
        let scene = self.scene;
        let output = super::thing(scene.output(k)).to_string();
        let component = scene.graphs[k].component.as_deref().unwrap_or_default();
        let name = match part {
            Part::Itself => return self.point_at(k, &output, part, at, depth),
            Part::Item(name) | Part::Point(name) => name,
        };
        let Some(point) = scene.doc.components[component].points.get(name) else {
            // A figure's bones are its own, however it is wrapped.
            let found = self.point_at(k, &output, part, at, depth);
            let have = scene.points_of(g, id);
            return found.map_err(|why| match have.is_empty() {
                true => why,
                false => {
                    let near = closest(name, have.iter().map(String::as_str));
                    format!("`{id}` has no point `{name}`{near}; it has {}", have.join(", "))
                }
            });
        };
        let at = at.or(Some(Spot::fixed(point.at)));
        let mut p = match &point.on {
            None => self.point_at(k, &output, &Part::Itself, at, depth)?,
            Some(on) => {
                let (kk, n) = scene.find(k, on)?;
                let inner = match n.part {
                    Part::Point(_) => None,
                    _ => at,
                };
                let mut p = self.point_at(kk, &n.node, &n.part, inner, depth)?;
                let (top, under) = (self.top(k, &output), self.top(kk, &n.node));
                let Some(mut steps) = self.down(&top, &under) else {
                    return Err(format!("`{id}` does not show what its point `{name}` is on"));
                };
                steps.append(&mut p.steps);
                Point { steps, ..p }
            }
        };
        // (What a bone faces is not what a point on it does.)
        p.angle = point.angle;
        if let Some(d) = &point.along {
            let lines = crate::geom::outline(d).map_err(|e| format!("`along` of `{name}`: {e}"))?;
            p.line = lines.into_iter().next().map(Arc::new);
        }
        Ok(p)
    }
}

/// The place on a line nearest to `p`.
pub(crate) fn nearest(line: &[P], p: P) -> P {
    let mut best = (f64::INFINITY, p);
    for w in line.windows(2) {
        let (a, d) = (w[0], [w[1][0] - w[0][0], w[1][1] - w[0][1]]);
        let l = d[0] * d[0] + d[1] * d[1];
        let f = match l > 0.0 {
            true => (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l).clamp(0.0, 1.0),
            false => 0.0,
        };
        let q = [a[0] + d[0] * f, a[1] + d[1] * f];
        let far = (q[0] - p[0]).hypot(q[1] - p[1]);
        if far < best.0 {
            best = (far, q);
        }
    }
    best.1
}

/// The place `f` (0..1) along a line.
pub(crate) fn along(line: &[P], f: f64) -> P {
    let lengths: Vec<f64> = line
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .collect();
    let mut left = f.clamp(0.0, 1.0) * lengths.iter().sum::<f64>();
    for (w, l) in line.windows(2).zip(&lengths) {
        if left <= *l && *l > 0.0 {
            let f = left / l;
            return [w[0][0] + (w[1][0] - w[0][0]) * f, w[0][1] + (w[1][1] - w[0][1]) * f];
        }
        left -= l;
    }
    line.last().copied().unwrap_or([0.0; 2])
}
