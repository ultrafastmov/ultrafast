//! Where points are: names, read in the graph they are written in, and the
//! transforms each point is seen through once the film is laid out.

use super::solve::{Cell, Round};
use crate::ops::{self, Affine};
use crate::pushdown::window;
use crate::{hand, schema};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use ultrafast_graph::rig::Rig;
use ultrafast_graph::snap::{Hold, Name, Part};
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
pub(super) fn clock(t: Timing) -> Timing {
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

/// Where in it the picture of an effect that is a graph of its own is made
/// (`drop_shadow`), `None` for a plain op.
fn effect(op: &str) -> Option<String> {
    let c = crate::builtins::components().iter().find(|(name, _)| name == op);
    c.map(|(_, c)| match effect(&c.nodes[&c.output].op) {
        Some(end) => format!("{}/{end}", c.output),
        None => c.output.clone(),
    })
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
        let me = format!("{}{id}", self.graphs[g].prefix);
        let (node, inside) = (self.node(g, id), self.inside(g, id));
        let effect = node.and_then(|n| effect(&n.op)).filter(|_| inside.is_none());
        match (node, inside) {
            // (A timed instance shows through its gate.)
            (Some(n), _) if (inside.is_some() || effect.is_some()) && n.timing.is_some_and(|t| t.has_window()) => {
                format!("{me}/__gate")
            }
            (_, Some(k)) => self.laid(k, self.output(k)),
            _ => match effect {
                Some(end) => format!("{me}/{end}"),
                None => me,
            },
        }
    }

    /// The clock a node's params are on.
    pub fn clock(&self, g: usize, id: &str) -> Vec<Timing> {
        let own = self.node(g, id).and_then(|n| n.timing).map(clock);
        self.graphs[g].chain.iter().copied().chain(own).collect()
    }

    /// From when until when the film may show a node, by the windows of its
    /// clock: seconds of the film.
    pub fn when_shown(&self, g: usize, id: &str) -> (f64, f64) {
        let own = |g: usize, id: &str| self.node(g, id).and_then(|n| n.timing);
        let mut clocks: Vec<Timing> = own(g, id).into_iter().collect();
        let mut at = g;
        while let Some((up, id)) = &self.graphs[at].of {
            clocks.extend(own(*up, id));
            at = *up;
        }
        clocks.reverse();
        let (from, until) = window(&clocks);
        (from.max(0.0), until.min(self.doc.format.duration))
    }

    /// The way what is on the end of a bone of figure `id` faces, degrees at
    /// rest: as the bone says, or the point its component has there under the
    /// same name (`hand_near`), else the way the bone goes.
    pub fn faces(&self, g: usize, id: &str, rig: &Rig, bone: usize) -> Option<f64> {
        let point = || {
            let c = self.doc.components.get(self.graphs[g].component.as_ref()?)?;
            let on = format!("{id}#{}", rig.name(bone));
            let p = c.points.get(rig.name(bone))?;
            p.angle.filter(|_| p.on.as_ref() == Some(&on))
        };
        rig.faces(bone).or_else(point).or_else(|| rig.goes_by(bone))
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
        // Written in another graph, and given to this one.
        if let Some((prefix, name)) = ultrafast_graph::snap::unscoped(s) {
            let at = self.graphs.iter().position(|x| x.prefix == prefix).unwrap_or(g);
            return self.find(at, name);
        }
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
                listed(&self.holders(g, &there))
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

    /// Where a name that means nothing in graph `g` means something, going out
    /// of the shots and groups it is in: that graph, the instance of it that
    /// `g` is in, and what it could mean there.
    fn parted(&self, g: usize, s: &str) -> Option<(usize, &str, Vec<(usize, Name)>)> {
        let (up, id) = self.around(g)?;
        match self.means(up, s) {
            there if there.is_empty() => self.parted(up, s),
            there => Some((up, id, there)),
        }
    }

    /// Whether a name means nothing in graph `g` because that is a group, and
    /// what it means is beside that.
    pub fn grouped(&self, g: usize, s: &str) -> bool {
        self.parted(g, s).is_some_and(|(up, id, there)| {
            self.called(up, id).shot.is_none() && there.iter().any(|(k, n)| *k == up && self.reads(up, &n.node))
        })
    }

    /// Why a name means nothing in graph `g`: there is no such thing, or it is
    /// around the shot or group this is.
    fn missing(&self, g: usize, s: &str) -> String {
        let Some((up, id, there)) = self.parted(g, s) else {
            let first = s.split(['.', '#']).next().unwrap_or(s);
            let mut names = BTreeSet::new();
            self.names(self.written(g), &mut names);
            return format!("there is no `{first}`{}", closest(first, names.into_iter()));
        };
        let (k, Name { node, .. }) = &there[0];
        let mine = self.called(up, id);
        match (*k == up, self.reads(up, node)) {
            (true, false) => format!("`{node}` is not in the picture: nothing shows it"),
            (true, true) => format!(
                "`{node}` is outside {mine}, and the other end of the line is in it: {}",
                mine.both()
            ),
            (false, _) => format!(
                "`{node}` is in {}, and the other end of the line is in {mine}: {}",
                listed(&self.holders(up, &there)),
                mine.both()
            ),
        }
    }

    /// Whether a line read in graph `g` goes to nothing only because this is a
    /// shot without that, and another shot shows both.
    pub fn counts_elsewhere(&self, g: usize, what: &str, to: &str) -> bool {
        if !self.means(g, to).is_empty() {
            return false;
        }
        let Some((up, id, there)) = self.parted(g, to) else {
            return false;
        };
        // (Another shot of the same film: what is around them all is on screen
        // with this one.)
        let mine = self.called(up, id);
        let apart = |h: &Holder| h.of == mine.of && h.shot.is_some() && *h != mine;
        let beside = there.iter().any(|(k, _)| *k == up);
        if beside || !self.holders(up, &there).iter().all(apart) {
            return false;
        }
        let counts = |k: usize| {
            let (Ok((on, n)), Ok((at, m))) = (self.moved(k, what), self.find(k, to)) else {
                return false;
            };
            on == k && self.shown(on, &n.node) && self.shown(at, &m.node)
        };
        let root = self.written(g);
        (0..self.graphs.len()).any(|k| k != g && self.written(k) == root && counts(k))
    }

    /// The names in a graph and in its shots and groups (but those made for
    /// them).
    fn names<'a>(&'a self, g: usize, out: &mut BTreeSet<&'a str>) {
        out.extend(self.nodes(g).keys().map(String::as_str).filter(|id| !id.contains('/')));
        self.shots(g).for_each(|k| self.names(k, out));
    }

    /// The shots and groups of graph `g` that things are in.
    fn holders(&self, g: usize, things: &[(usize, Name)]) -> Vec<Holder<'_>> {
        let mut all = Vec::new();
        for (k, _) in things {
            let mut at = *k;
            while let Some((up, id)) = self.around(at).filter(|_| at != g) {
                if up == g {
                    all.push(self.called(g, id));
                }
                at = up;
            }
        }
        all.dedup();
        all
    }

    /// The shot or group that is an instance of graph `g`.
    fn called<'a>(&self, g: usize, id: &'a str) -> Holder<'a> {
        let nodes = self.nodes(g);
        let Some((i, _)) = id.match_indices('/').find(|(i, _)| nodes.contains_key(&id[..*i])) else {
            return Holder { of: id, shot: None };
        };
        let (of, name) = (&id[..i], &id[i + 1..]);
        // (A group lies over an empty layer, a shot over the one before it.)
        let under = nodes[of].inputs.get("bg").and_then(|s| nodes.get(s));
        let group = name == "in" && under.is_some_and(|n| n.op == "solid");
        Holder {
            of,
            shot: (!group).then_some(name),
        }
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
        (crate::camera2d::named_layers(items).into_iter())
            .map(|(name, i)| (format!("{prefix}{camera}/{name}"), i))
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

/// A shot or a group, as messages name it: the node that has it, and of a shot
/// its name there.
#[derive(PartialEq)]
struct Holder<'a> {
    of: &'a str,
    shot: Option<&'a str>,
}

impl std::fmt::Display for Holder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self.shot.map(|s| s.strip_suffix("/__with").ok_or(s)) {
            None => write!(f, "the group `{}`", self.of),
            Some(Ok(shot)) => write!(f, "the cover of `{shot}`"),
            Some(Err(shot)) => write!(f, "the shot `{shot}`"),
        }
    }
}

impl Holder<'_> {
    /// How something in it can be stuck to what isn't.
    fn both(&self) -> String {
        match self.shot {
            None => format!("put both in one group, or name `{}` itself (with `at`)", self.of),
            Some(_) => "put both in one shot".into(),
        }
    }
}

fn listed(all: &[Holder]) -> String {
    let names: Vec<String> = all.iter().map(|h| h.to_string()).collect();
    match names.as_slice() {
        [a, b, more @ ..] if !more.is_empty() => format!("{a}, {b} and {} more", more.len()),
        names => names.join(" and "),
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
    /// A named point of a hand, facing its way.
    Hand {
        hand: Arc<hand::Points>,
        point: hand::Point,
        chain: Vec<Timing>,
    },
    /// To the other side of a thing, for who has it the other way round.
    Round(Arc<Round>),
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
            Step::Hand { hand, point, chain } => {
                let (p, way) = hand.at(local(chain, when.t), *point);
                Affine::translate(p[0], p[1]).mul(Affine::rotate(way.to_radians()))
            }
            Step::Round(round) => round.at(fmt, when),
            Step::Lost { .. } => Affine::IDENTITY,
        }
    }

    fn moves(&self) -> bool {
        match self {
            Step::Moved { node, chain, .. } => node.is_animated() || chain.iter().any(Timing::has_window),
            Step::Bone { rig, .. } | Step::Figure { rig, .. } => rig.moves(),
            Step::Hand { hand, chain, .. } => hand.moves() || chain.iter().any(Timing::has_window),
            Step::Round(round) => any_moves(&round.own),
            Step::Lost { .. } => false,
        }
    }
}

/// Whether what is on the last of `steps` is seen the other way round there: it
/// is a place of a figure that says so.
pub(crate) fn mirrors(steps: &[Step]) -> bool {
    matches!(steps.last(), Some(Step::Bone { rig, bone, .. }) if rig.mirrors(*bone))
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
    /// How large its thing is there, px across.
    pub size: Option<f64>,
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

/// Whether a node's `opacity` fades what it shows of its input `from`, or
/// (None) all it shows: a layer over another fades itself alone, a shadow only
/// what it throws.
fn fades(n: &Node, from: Option<&NodeId>) -> bool {
    match n.op.as_str() {
        "over" | "blend" => from.is_some_and(|s| n.inputs.get("bg") != Some(s)),
        "drop_shadow" => false,
        _ => true,
    }
}

/// Ops that put what they show somewhere else.
fn moves(op: &str) -> bool {
    op == "transform" || loses(op)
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

/// How much of something one way up shows, and in what light: the clocks whose
/// windows must be open and the opacities that fade it, each by a node that has
/// it.
#[derive(Clone, Default)]
struct Through {
    open: Vec<usize>,
    fades: Vec<usize>,
    light: u8,
}

/// The kinds of light that has: a `toon`'s or a `relight`'s, one drawn over it,
/// and (which makes it another color) a grade of its own; and what a room does
/// to one of its layers: a waterline, a window.
const LIT: u8 = 1;
const SHADED: u8 = 2;
const COLORED: u8 = 4;
const CUT: u8 = 8;

/// The pictures a figure is in as it is drawn, and the ways up to each.
pub(crate) struct Within(HashMap<usize, Vec<Through>>);

/// Things with a transform of their own over them, by graph and id, with what says
/// where that has them.
pub(crate) type Held = HashMap<(usize, NodeId), Arc<Cell>>;

/// A film laid out, and how each of its nodes is seen.
pub(crate) struct Laid<'a> {
    pub scene: &'a Scene,
    pub flat: &'a Flat,
    pub held: Held,
    /// Those transforms.
    holders: HashSet<NodeId>,
    ids: Vec<&'a NodeId>,
    index: HashMap<&'a str, usize>,
    /// The ways each node is seen: the moves on its way to the output, and
    /// what it was reached from (a node, and which of its ways).
    ways: Vec<Vec<Way>>,
    /// What else shows each node by one of its ways, moved alike (an evening's
    /// light laid over the day's): the way, and what that is reached from.
    also: Vec<Vec<(usize, (usize, usize))>>,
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

/// The most routes one way is looked at by.
const ROUTES: usize = 16;

/// The most moments one line is looked at: a longer one skips some.
pub(crate) const MOMENTS: usize = 2000;

/// The frames a line counts in (`list`: the clock of its list).
pub(crate) fn moments(hold: &Hold, list: &[Timing], fmt: &Format) -> Vec<When> {
    frames(fmt, &|t| hold.when.holds(local(list, t)))
}

/// The frames at whose times (of the film) something is `so`.
pub(crate) fn frames(fmt: &Format, so: &dyn Fn(f64) -> bool) -> Vec<When> {
    let all: Vec<u64> = (0..fmt.frame_count()).filter(|f| so(fmt.time_of(*f))).collect();
    let every = all.len().div_ceil(MOMENTS).max(1);
    let some = all.into_iter().step_by(every);
    some.map(|f| When::at(fmt.time_of(f))).collect()
}

/// What must be open, and how faded it is, for something to be seen by one
/// route.
#[derive(Default, PartialEq)]
struct Route {
    open: Vec<Vec<Timing>>,
    fades: Vec<(Param, Vec<Timing>)>,
    /// How far (0..1) what turns one picture into another is that has it in
    /// one of them, and whether in the second.
    turns: Vec<(Param, Vec<Timing>, bool)>,
}

/// How faded something may be and still not be seen.
const SEEN: f64 = 0.02;

/// The moments something counts at, worked out when they are asked for.
pub(crate) type Moments<'m> = &'m dyn std::ops::Deref<Target = Vec<When>>;

/// When things are seen at once: the routes of each.
#[derive(PartialEq)]
pub(crate) struct Shows(Vec<Vec<Route>>);

impl Shows {
    /// Whether they are on screen at a moment.
    pub fn at(&self, when: When) -> bool {
        let shows = |(p, clock): &(Param, Vec<Timing>)| {
            let v = p.eval(local(clock, when.t)).and_then(|v| v.first().copied());
            v.is_none_or(|v| v > SEEN)
        };
        let seen = |r: &Route| r.is_open(when) && r.fades.iter().all(shows);
        self.0.iter().all(|routes| routes.iter().any(seen))
    }

    fn ever(&self, when: &[When]) -> bool {
        when.iter().any(|t| self.at(*t))
    }

    /// Whether they may be on screen at a moment, however faded.
    pub fn open(&self, when: When) -> bool {
        self.0.iter().all(|routes| routes.iter().any(|r| r.is_open(when)))
    }

    /// How much (0..1) of them is seen at a moment, by the route of each that
    /// shows most.
    pub fn much(&self, when: When) -> f64 {
        let much = |r: &Route| if r.is_open(when) { r.much(when) } else { 0.0 };
        let of = |routes: &Vec<Route>| routes.iter().map(much).fold(0.0, f64::max);
        self.0.iter().map(of).fold(1.0, f64::min)
    }
}

impl Route {
    fn is_open(&self, when: When) -> bool {
        let open = |c: &Vec<Timing>| ultrafast_graph::resolve_chain(c, when.frame).is_some();
        self.open.iter().all(open)
    }

    fn much(&self, when: When) -> f64 {
        let of = |p: &Param, clock: &[Timing]| {
            let v = p.eval(local(clock, when.t)).and_then(|v| v.first().copied());
            v.unwrap_or(1.0).clamp(0.0, 1.0)
        };
        let faded: f64 = self.fades.iter().map(|(p, clock)| of(p, clock)).product();
        let turned = self.turns.iter().map(|(p, clock, second)| match second {
            true => of(p, clock),
            false => 1.0 - of(p, clock),
        });
        faded * turned.product::<f64>()
    }
}

/// How far something stuck to a figure goes by that.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Goes {
    /// It is just stuck there (a ring round a head), and looks as it does.
    Alone,
    /// It is held by its grip, or worn on a head by its `head`: it has their light,
    /// is seen when they are, and has left the layer of the room it was in for
    /// theirs.
    Along,
    /// The same, but it stands in a place of its own yet, or again, or has a look of
    /// its own: only as long as both are seen as much, and no layer cuts one alone.
    Beside,
}

/// Something stuck to a figure, as the film shows it.
#[derive(Clone, Copy)]
pub(crate) struct Stuck<'s> {
    /// The graph it is in.
    pub graph: usize,
    /// The transform over it.
    pub held: &'s str,
    /// The last of its own [`Laid::looks`] that go there with it, or `held`.
    pub top: &'s str,
    pub goes: Goes,
}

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
    pub fn of(scene: &'a Scene, flat: &'a Flat, held: Held) -> Laid<'a> {
        let holder = |(g, id): &(usize, NodeId)| super::held_id(&scene.graphs[*g].prefix, id);
        let mut laid = Laid {
            scene,
            flat,
            holders: held.keys().map(holder).collect(),
            held,
            ids: Vec::new(),
            index: HashMap::new(),
            ways: Vec::new(),
            also: Vec::new(),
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
        laid.also = vec![Vec::new(); laid.ids.len()];
        // Moves on a way, as a list that shares its beginning.
        let mut known: HashMap<(usize, usize), usize> = HashMap::new();
        let mut count = 1;
        if let Some(o) = laid.index.get(flat.doc.output.as_str()) {
            laid.ways[*o].push(Way { moves: 0, via: None });
        }
        for r in (0..laid.ids.len()).rev() {
            let n = &flat.doc.nodes[laid.ids[r]];
            let moves = moves(&n.op);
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
                    let (there, also) = (&mut laid.ways[s], &mut laid.also[s]);
                    let via = Some((r, k));
                    match there.iter().position(|x| x.moves == over) {
                        Some(w) if there[w].via != via && also.len() < WAYS => also.push((w, (r, k))),
                        None if there.len() < WAYS => there.push(Way { moves: over, via }),
                        _ => {}
                    }
                }
            }
        }
        laid
    }

    /// The nodes that read a node.
    fn readers(&self, i: usize) -> BTreeSet<usize> {
        let first = self.ways[i].iter().filter_map(|w| w.via);
        let more = self.also[i].iter().map(|(_, from)| *from);
        first.chain(more).map(|(r, _)| r).collect()
    }

    /// How something that the node `s` shows `by` is seen in the one `r` that
    /// reads it, when that has it as it is: among other layers, moved, faded or
    /// lit. (A mask, a blend or a blur makes something else of it: None, or
    /// what one of a `room` around it counts as.)
    fn seen_in(&self, r: usize, s: usize, by: &Through, room: &dyn Fn() -> Option<u8>) -> Option<Through> {
        let (id, n) = (self.ids[r], &self.flat.doc.nodes[self.ids[r]]);
        let mut by = by.clone();
        if let Some(clock) = self.window_on(r, s)
            && !by.open.iter().any(|k| self.window(*k) == Some(clock))
        {
            by.open.push(r);
        }
        // (What stands at another depth has the air and the softness of that.)
        if crate::camera2d::is_of_depth(id) {
            return Some(by);
        }
        let on = |port: &str| n.inputs.get(port) == Some(self.ids[s]);
        let word = |name: &str, usual: &'static str| match n.params.get(name) {
            Some(Param::Text(t)) => t.clone(),
            _ => usual.to_string(),
        };
        // (One color over all of it is a grade.)
        let laid = || match n.inputs.get("fg").and_then(|fg| self.flat.doc.nodes.get(fg)) {
            Some(fg) if fg.op != "solid" => SHADED,
            _ => COLORED,
        };
        by.light |= match n.op.as_str() {
            "over" | "transform" | "opacity" => 0,
            "toon" | "relight" => LIT,
            "blend" if on("bg") => laid(),
            "blend" if word("mode", "normal") == "normal" => 0,
            "composite" => match word("operator", "over").as_str() {
                "over" => 0,
                "multiply" | "atop" if on("bg") => laid(),
                _ => return None,
            },
            "adjust" | "levels" | "lut" | "tint" | "color_matrix" | "invert" => COLORED,
            // (A timed instance shows through its gate.)
            "mix" if id.ends_with("/__gate") && on("b") => 0,
            "mask" | "crop" | "blur" if on("source") => room()?,
            _ => return None,
        };
        if fades(n, Some(self.ids[s])) && !matches!(n.params.get("opacity"), None | Some(Param::Number(1.0))) {
            by.fades.push(r);
        }
        Some(by)
    }

    /// Whether two ways are open at the same times.
    fn same_clocks(&self, a: &Through, b: &Through) -> bool {
        let known = |k: &usize| b.open.iter().any(|j| self.window(*j) == self.window(*k));
        a.open.len() == b.open.len() && a.open.iter().all(known)
    }

    /// Notes a way that leads to a node; false when one like it is known.
    fn is_new(&self, ways: &mut Vec<Through>, by: &Through) -> bool {
        let like = |w: &Through| (w.light, &w.fades) == (by.light, &by.fades) && self.same_clocks(w, by);
        let new = ways.len() < ROUTES && !ways.iter().any(like);
        if new {
            ways.push(by.clone());
        }
        new
    }

    /// The pictures a figure is in, by a place `there` among its own drawings,
    /// for a thing in graph `g`. None when nothing shows that.
    pub fn within(&self, there: &str, g: usize) -> Option<Within> {
        let mut whole = HashMap::new();
        let mut ahead = vec![(*self.index.get(there)?, Through::default())];
        while let Some((s, by)) = ahead.pop() {
            for r in self.readers(s) {
                // (What the figure does to itself it does to all it has.)
                let room = || {
                    self.room(r, g)
                        .map(|room| if there.starts_with(room) { 0 } else { CUT })
                };
                let by = self.seen_in(r, s, &by, &room);
                ahead.extend(
                    by.filter(|by| self.is_new(whole.entry(r).or_default(), by))
                        .map(|by| (r, by)),
                );
            }
        }
        Some(Within(whole))
    }

    /// How the ids begin of what the node `r` is part of, when that is
    /// something else in graph `g` or in one around it (a room, that things and
    /// people are given to), not one of the nodes there.
    fn room(&self, r: usize, g: usize) -> Option<&str> {
        let id = self.ids[r].as_str();
        let up = |g: &usize| self.scene.graphs[*g].of.as_ref().map(|(up, _)| *up);
        let own = std::iter::successors(Some(g), up).find(|g| id.starts_with(&self.scene.graphs[*g].prefix))?;
        let from = self.scene.graphs[own].prefix.len();
        let ends = id[from..].match_indices('/').map(|(i, _)| from + i);
        let end = ends
            .into_iter()
            .find(|end| self.scene.inside(own, &id[from..*end]).is_some())?;
        Some(&id[..=end])
    }

    /// What fades or colors a thing and nothing else, each by its id, the innermost
    /// first: nothing else reads that thing, or what it makes of it.
    pub fn looks(&self, g: usize, held: &str) -> Vec<&'a NodeId> {
        let mut out = Vec::new();
        let mut at = self.index.get(held).copied();
        while let Some(s) = at.take() {
            let mut readers = self.readers(s).into_iter();
            let (Some(r), None) = (readers.next(), readers.next()) else {
                // (What several see is not its own any more.)
                out.pop_if(|last: &mut &NodeId| *last == self.ids[s]);
                break;
            };
            let n = &self.flat.doc.nodes[self.ids[r]];
            // (What a room does to its layer isn't.)
            if n.inputs.len() != 1 || self.room(r, g).is_some() {
                break;
            }
            match n.op.as_str() {
                "opacity" | "adjust" | "levels" | "lut" | "tint" | "color_matrix" | "invert" => out.push(self.ids[r]),
                "transform" | "toon" | "relight" => {}
                _ => break,
            }
            at = Some(r);
        }
        out
    }

    /// The nodes that read a thing stuck to a figure (or the last of the looks that
    /// go with it), and whether each shows it as it would be seen among that
    /// figure's own drawings, but for what it is over and under and for a light on
    /// the figure. `when`: the moments it is stuck there.
    pub fn readers_beside(&self, thing: &Stuck, figure: &Within, when: Moments) -> Vec<(&'a NodeId, bool)> {
        let (Some(&me), Some(&top)) = (self.index.get(thing.held), self.index.get(thing.top)) else {
            return Vec::new();
        };
        let g = thing.graph;
        // The ways up from each, to where the figure is seen.
        let ways = |first: usize| {
            let mut found: Vec<(Through, &[Through])> = Vec::new();
            let mut seen: HashMap<usize, Vec<Through>> = HashMap::new();
            let mut ahead = vec![(top, first, Through::default())];
            while let Some((s, r, by)) = ahead.pop() {
                // (Of a layer of the room that who has it is in, too.)
                let room = || {
                    let room = self.room(r, g).filter(|_| thing.goes != Goes::Alone)?;
                    figure.0.keys().any(|k| self.ids[*k].starts_with(room)).then_some(CUT)
                };
                let faded = by.fades.len();
                let Some(mut by) = self.seen_in(r, s, &by, &room) else {
                    continue;
                };
                // (How that room shows its own layer stays behind with it.)
                if thing.goes == Goes::Along && room().is_some() {
                    by.fades.truncate(faded);
                }
                if let Some(there) = figure.0.get(&r) {
                    found.push((by, there));
                } else if self.is_new(seen.entry(r).or_default(), &by) {
                    ahead.extend(self.readers(r).into_iter().map(|up| (r, up, by.clone())));
                }
            }
            found
        };
        let all = self.readers(top).into_iter().map(|r| (r, ways(r)));
        let all: Vec<_> = all
            .map(|(r, w)| (r, self.seen_alike(me, &w, thing.goes, when), w))
            .collect();
        // (By day by one of them, by night by another.)
        let any = all.iter().any(|(_, alike, _)| *alike);
        let ways: Vec<_> = all.iter().flat_map(|(.., w)| w.iter().cloned()).collect();
        let together = !any && self.seen_alike(me, &ways, thing.goes, when);
        let same = |(r, alike, w): (usize, bool, Vec<_>)| (self.ids[r], alike || together && !w.is_empty());
        all.into_iter().map(same).collect()
    }

    /// Whether a thing (`me`) is seen by the first of each of `ways` as much as
    /// the figure it is stuck to is by the second, whenever both could be. A
    /// color that only one of them has tells them apart, and a light that the
    /// thing has alone, which it would lose there, when it doesn't go by who has it.
    fn seen_alike(&self, me: usize, ways: &[(Through, &[Through])], goes: Goes, when: Moments) -> bool {
        let fits = |by: &Through, f: &Through| {
            let light = match goes {
                Goes::Alone => by.light & !f.light == 0 && f.light & CUT == 0,
                Goes::Along => true,
                Goes::Beside => (by.light | f.light) & CUT == 0,
            };
            light && (by.light ^ f.light) & COLORED == 0
        };
        let both = |(by, there): &'_ (Through, &[Through])| -> Vec<(Through, Through)> {
            let there = there.iter().filter(|f| fits(by, f));
            there.map(|f| (by.clone(), f.clone())).collect()
        };
        let ways: Vec<(Through, Through)> = ways.iter().flat_map(both).collect();
        let full = |(by, f): &(Through, Through)| by.fades.is_empty() && f.fades.is_empty() && self.same_clocks(by, f);
        if ways.iter().any(full) {
            return true;
        }
        let open = |clock: Option<&Vec<Timing>>, at: &When| {
            clock.is_none_or(|c| ultrafast_graph::resolve_chain(c, at.frame).is_some())
        };
        let much = |way: &Through, at: &When| {
            let faded = |k: &usize| {
                let clock = self.flat.chains.get(self.ids[*k]).map_or(&[][..], |c| c);
                let p = &self.flat.doc.nodes[self.ids[*k]].params["opacity"];
                let v = p.eval(local(clock, at.t)).and_then(|v| v.first().copied());
                v.unwrap_or(1.0).clamp(0.0, 1.0)
            };
            match way.open.iter().all(|k| open(self.window(*k), at)) {
                true => way.fades.iter().map(faded).product(),
                false => 0.0,
            }
        };
        let mut seen = false;
        for at in when.iter().filter(|at| open(self.window(me), at)) {
            let thing = ways.iter().map(|(by, _)| much(by, at)).fold(0.0, f64::max);
            let figure = ways.iter().map(|(_, f)| much(f, at)).fold(0.0, f64::max);
            if figure - thing > SEEN || goes != Goes::Along && thing - figure > SEEN {
                return false;
            }
            seen |= figure > SEEN;
        }
        seen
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
        self.open(&self.path(i, way))
    }

    /// The same by one route.
    fn open(&self, path: &[(usize, usize)]) -> Vec<Vec<Timing>> {
        let over = path.windows(2).filter_map(|w| self.window_on(w[0].0, w[1].0));
        let me = path.last().and_then(|(i, _)| self.window(*i));
        over.chain(me).cloned().collect()
    }

    /// The clock of a node, when it has a window.
    fn window(&self, i: usize) -> Option<&Vec<Timing>> {
        let r = self.ids[i];
        // (What holds a thing is on the film's clock, and shown by the
        // thing's.)
        let chain = match self.holders.contains(r) {
            true => self.flat.chains.get(self.flat.doc.nodes[r].inputs.get("source")?)?,
            false => self.flat.chains.get(r)?,
        };
        chain.iter().any(Timing::has_window).then_some(chain)
    }

    /// The same, when the node `r` shows the one `s` that it reads only while
    /// that is open. (Closed, a composite shows what it is over, and an effect
    /// what it is on.)
    fn window_on(&self, r: usize, s: usize) -> Option<&Vec<Timing>> {
        let inputs = &self.flat.doc.nodes[self.ids[r]].inputs;
        let through = ["bg", "a", "source"].iter().find_map(|p| inputs.get(*p));
        self.window(r).filter(|_| through != Some(self.ids[s]))
    }

    /// When things are seen at once, each by one of its ways: by any of the
    /// routes that are one.
    pub fn shows(&self, of: &[(&str, usize)]) -> Shows {
        let route = |path: Vec<(usize, usize)>| Route {
            open: self.open(&path),
            fades: self.fades(&path),
            turns: self.turns(&path),
        };
        let routes = |(id, way): &(&str, usize)| match self.index.get(*id) {
            Some(&i) => self.routes(i, *way).into_iter().map(route).collect(),
            None => vec![Route::default()],
        };
        Shows(of.iter().map(routes).collect())
    }

    /// How faded a node is by one route: opacities, and their clocks.
    fn fades(&self, path: &[(usize, usize)]) -> Vec<(Param, Vec<Timing>)> {
        let of = |r: usize, from: Option<usize>| {
            let n = &self.flat.doc.nodes[self.ids[r]];
            let p = n.params.get("opacity").filter(|p| !matches!(p, Param::Text(_)))?;
            let clocks = || self.flat.chains.get(self.ids[r]).cloned().unwrap_or_default();
            fades(n, from.map(|s| self.ids[s])).then(|| (p.clone(), clocks()))
        };
        let over = path.windows(2).filter_map(|w| of(w[0].0, Some(w[1].0)));
        let me = path.last().and_then(|(i, _)| of(*i, None));
        over.chain(me).collect()
    }

    /// How far the transitions and mixes on a route are, and whether it goes
    /// by the second of their pictures.
    fn turns(&self, path: &[(usize, usize)]) -> Vec<(Param, Vec<Timing>, bool)> {
        let of = |w: &[(usize, usize)]| {
            let (r, s) = (self.ids[w[0].0], self.ids[w[1].0]);
            let n = &self.flat.doc.nodes[r];
            let (by, second) = match n.op.as_str() {
                "mix" => ("t", "b"),
                "shader" if crate::transitions::is_shader(n) => crate::transitions::TURNS,
                _ => return None,
            };
            let by = n.params.get(by).cloned().unwrap_or(Param::Number(0.5));
            let clocks = self.flat.chains.get(r).cloned().unwrap_or_default();
            Some((by, clocks, n.inputs.get(second) == Some(s)))
        };
        path.windows(2).filter_map(of).collect()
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

    /// Every such path that counts as the same way, that one first.
    fn routes(&self, node: usize, way: usize) -> Vec<Vec<(usize, usize)>> {
        let mut out = Vec::new();
        let mut path = Vec::new();
        let mut ahead = vec![(0, (node, way))];
        while let Some((depth, at)) = ahead.pop().filter(|_| out.len() < ROUTES) {
            path.truncate(depth);
            path.push(at);
            let also = self.also[at.0].iter().filter(|(w, _)| *w == at.1);
            ahead.extend(also.rev().map(|(_, up)| (path.len(), *up)));
            match self.ways[at.0][at.1].via {
                Some(up) => ahead.push((path.len(), up)),
                None => out.push(path.iter().rev().copied().collect()),
            }
        }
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

    /// How `b` is seen beside `a`, by one of `a`'s ways, when a line counts:
    /// by the way of `b` that shares the most pictures with it, and of those
    /// that are seen then by the one on top.
    pub fn beside(&self, a: &str, way: usize, b: &str, when: &dyn Fn() -> Vec<When>) -> Option<Beside> {
        self.all_beside(a, way, b, when).into_iter().next()
    }

    /// The same by every way of `b` that shares as much, that one first.
    pub fn all_beside(&self, a: &str, way: usize, b: &str, when: &dyn Fn() -> Vec<When>) -> Vec<Beside> {
        let (Some(&from), Some(&to)) = (self.index.get(a), self.index.get(b)) else {
            return Vec::new();
        };
        if self.ways[from].len() <= way {
            return Vec::new();
        }
        let mine = self.path(from, way);
        let up = &mine[..mine.len() - 1];
        let by = |way: usize| {
            let mut theirs = self.path(to, way);
            theirs.pop();
            let shared = up.iter().zip(&theirs).take_while(|(x, y)| x.0 == y.0).count();
            (self.pictures(&up[..shared]), shared, theirs, way)
        };
        let all: Vec<_> = self.top_first(b).into_iter().map(by).collect();
        let most = all.iter().map(|w| w.0).max();
        let mut best: Vec<_> = all.into_iter().filter(|w| Some(w.0) == most).collect();
        if best.len() > 1 {
            let when = when();
            best.sort_by_cached_key(|w| !self.shows(&[(a, way), (b, w.3)]).ever(&when));
        }
        let beside = |(_, shared, theirs, way): (usize, usize, Vec<(usize, usize)>, usize)| {
            let theirs = self.steps(&theirs[shared..]);
            Beside {
                shared: self.steps(&up[..shared]),
                mine: self.steps(&up[shared..]),
                depth: self.depth(&theirs),
                theirs,
                way,
            }
        };
        best.into_iter().map(beside).collect()
    }

    /// How many pictures a path goes through. (Layers laid over one another are
    /// one, however far down: the links of their chain are made for it.)
    fn pictures(&self, path: &[(usize, usize)]) -> usize {
        let mut count = 0;
        let mut last: &str = "";
        let mut under: Option<&NodeId> = None;
        for (n, _) in path {
            let id = self.ids[*n];
            let node = &self.flat.doc.nodes[id];
            let made = id.strip_prefix(last).is_some_and(|rest| rest.starts_with('/'));
            let link = made && under == Some(id) && matches!(node.op.as_str(), "over" | "blend");
            if !link {
                count += 1;
                last = id;
            }
            under = node.inputs.get("bg");
        }
        count
    }

    /// The ways a node is seen, the one drawn on top first.
    pub fn top_first(&self, id: &str) -> Vec<usize> {
        let Some(&i) = self.index.get(id) else {
            return Vec::new();
        };
        let paths: Vec<Vec<(usize, usize)>> = (0..self.ways[i].len()).map(|k| self.path(i, k)).collect();
        let mut ways: Vec<usize> = (0..paths.len()).collect();
        ways.sort_by(|a, b| self.above(&paths[*b], &paths[*a]));
        ways
    }

    /// The same with the ways that move it least first: as it is itself, not
    /// its shadow or its image in a mirror.
    pub fn itself_first(&self, id: &str) -> Vec<usize> {
        let mut ways = self.top_first(id);
        ways.sort_by_cached_key(|k| self.movers(id, *k).len());
        ways
    }

    /// Whether a node's way `b` shows what its way `a` does once more, moved
    /// besides: its shadow, its image in a mirror.
    pub fn images(&self, id: &str, a: usize, b: usize) -> bool {
        let (a, b) = (self.movers(id, a), self.movers(id, b));
        let mut rest = b.iter();
        b.len() > a.len() && a.iter().all(|n| rest.any(|m| m == n))
    }

    /// The nodes that move a node by one of its ways, the outermost first.
    fn movers(&self, id: &str, way: usize) -> Vec<usize> {
        let Some(&i) = self.index.get(id) else {
            return Vec::new();
        };
        let mut path = self.path(i, way);
        path.pop();
        path.into_iter()
            .map(|(n, _)| n)
            .filter(|n| moves(&self.flat.doc.nodes[self.ids[*n]].op))
            .collect()
    }

    /// Those that `keep`, and of them those that are seen at one of `when`
    /// first.
    pub fn seen_first(&self, id: &str, keep: &dyn Fn(usize) -> bool, when: &dyn Fn() -> Vec<When>) -> Vec<usize> {
        let mut ways: Vec<usize> = self.top_first(id).into_iter().filter(|k| keep(*k)).collect();
        if ways.len() > 1 {
            let when = when();
            ways.sort_by_cached_key(|k| !self.shows(&[(id, *k)]).ever(&when));
        }
        ways
    }

    /// Whether the way `p` to a node is drawn over the way `q`: by where they
    /// part.
    fn above(&self, p: &[(usize, usize)], q: &[(usize, usize)]) -> std::cmp::Ordering {
        let parts = p.iter().zip(q).position(|(x, y)| x.0 != y.0);
        let Some(i) = parts.filter(|i| *i > 0) else {
            return std::cmp::Ordering::Equal;
        };
        let inputs = &self.flat.doc.nodes[self.ids[p[i - 1].0]].inputs;
        // (What is on top is the last by name: `bg` and `fg`, `a` and `b`.)
        let place = |n: usize| inputs.values().rposition(|s| s == self.ids[n]);
        place(p[i].0).cmp(&place(q[i].0)).then(p[i].0.cmp(&q[i].0))
    }

    /// Whether `a`, by its way `wa`, is drawn over `b` by its way `wb`.
    pub fn drawn_over(&self, a: &str, wa: usize, b: &str, wb: usize) -> bool {
        let (Some(&i), Some(&j)) = (self.index.get(a), self.index.get(b)) else {
            return false;
        };
        if wa >= self.ways[i].len() || wb >= self.ways[j].len() {
            return false;
        }
        self.above(&self.path(i, wa), &self.path(j, wb)).is_gt()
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
        match self.held.contains_key(&(g, id.to_string())) {
            true => super::held_id(&self.scene.graphs[g].prefix, id),
            false => self.scene.laid(g, id),
        }
    }

    /// The point `part` of a node, from where the node is shown. `at`: where
    /// on it, when the name doesn't say.
    pub fn point(&self, g: usize, id: &str, part: &Part, at: Option<Spot>) -> Result<Point, String> {
        let mut p = self.own_point(g, id, part, at, 0)?;
        if self.held.contains_key(&(g, id.to_string())) {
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
            size: None,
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
                let have: Vec<&str> = rig
                    .bones()
                    .map(|b| b.0)
                    .enumerate()
                    .filter(|(b, _)| !rig.is_slot(*b))
                    .map(|(_, n)| n)
                    .collect();
                let near = closest(name, have.iter().copied());
                return Err(format!("`{id}` has no bone `{name}`{near}; it has {}", have.join(", ")));
            };
            return Ok(Point {
                at: at.unwrap_or_else(|| Spot::fixed(rig.end(bone))),
                angle: scene.faces(g, id, &rig, bone),
                bone: Some(OfBone {
                    graph: g,
                    rig_id: id.to_string(),
                    bone,
                }),
                ..plain(vec![Step::Bone { rig, bone, chain }], None)
            });
        }
        if let (hand::OP, Part::Item(name) | Part::Point(name)) = (n.op.as_str(), part)
            && !schema::is_point(hand::OP, name)
        {
            let Some(point) = hand::Point::named(name) else {
                let near = closest(name, hand::POINTS.iter().copied());
                return Err(format!(
                    "`{id}` is a hand: it has no `{name}`{near}; it has {}",
                    hand::POINTS.join(", ")
                ));
            };
            let hand = hand::Points::of(n).map_err(|_| format!("`{id}` can't be drawn (check says why)"))?;
            let step = Step::Hand {
                hand: Arc::new(hand),
                point,
                chain: scene.clock(g, id),
            };
            return Ok(Point {
                at: at.unwrap_or_else(|| Spot::fixed([0.0; 2])),
                angle: Some(0.0),
                ..plain(vec![step], None)
            });
        }
        let source = n.inputs.get("source").filter(|s| scene.node(g, s).is_some());
        if let (true, Some(s)) = (matches!(n.op.as_str(), "transform" | "pin3d"), source) {
            let (top, under) = (scene.laid(g, id), self.top(g, s));
            let Some(mut steps) = self.down(&top, &under) else {
                return Err(format!("`{id}` is not in the picture"));
            };
            if *part == Part::Itself {
                // (A transform's own point is the anchor it says: the point
                // of what it shows that it puts at its `position`.)
                let anchor = n
                    .params
                    .get("anchor")
                    .filter(|p| n.op == "transform" && !matches!(p, Param::Text(_)));
                let at = at.or_else(|| anchor.map(|p| Spot::new(p, &scene.clock(g, id))));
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
        if self.held.contains_key(&(g, id.to_string())) {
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
        p.size = scene.doc.components[component].sizes.get(name).copied();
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

/// How far (0..1) along a line the place of it nearest to `p` is.
pub(crate) fn nearest_along(line: &[P], p: P) -> f64 {
    let q = nearest(line, p);
    let far = |a: P, b: P| (a[0] - b[0]).hypot(a[1] - b[1]);
    let (mut best, mut before) = ((f64::INFINITY, 0.0), 0.0);
    for w in line.windows(2) {
        // (On the piece it is on, the ways to its ends make up all of it.)
        let off = far(w[0], q) + far(q, w[1]) - far(w[0], w[1]);
        if off < best.0 - 1e-9 {
            best = (off, before + far(w[0], q));
        }
        before += far(w[0], w[1]);
    }
    if before > 0.0 { best.1 / before } else { 0.0 }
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
