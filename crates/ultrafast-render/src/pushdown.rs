//! Transforms pushed down through composites, so a camera over a whole
//! composition keeps type, vectors and particles sharp.
//!
//! A `transform` over a composite resamples the composite's pixels: zoom a
//! camera in on a scene and its type goes soft. But an affine transform of
//! a pixelwise composite equals the composite of the transformed layers
//! (T(over(a, b)) = over(T(a), T(b)), and likewise for blends, masks and
//! color ops), and a transform directly on a text, path, shape or particles
//! node is absorbed into its geometry and drawn at full resolution. So before
//! planning, each such transform is copied down onto the layers of the
//! composite it moves. It goes through three more ops, each in its own way:
//!
//! - `crop`: T(crop(x)) is T(x) masked by the moved crop window.
//! - `wave` and `displace`: T(W(x)) = T(W(T^-1(T(x)))). The kernel works out
//!   where the displaced pixel reads in the layer's own space, as before,
//!   and reads the moved layer there.
//! - `blur`, when it may be too fine to hide that its source was resampled
//!   (see [`FINE_BLUR`]): the moved layers blurred by as much as the
//!   transform scales (the transforms it went through are named in
//!   [`UNDER`]).
//!
//! Wide blurs, other warps, shaders that read a layer, footage and other
//! images stop the descent: those keep the transform over them, which
//! resamples them as before. (Shaders and other generators that read nothing are evaluated
//! where the transform puts each pixel, so they stay sharp.)
//!
//! What a transform moves must not be drawn before it moves: a kernel's
//! picture is the size of the frame, so a part drawn around (0, 0) to be
//! moved into place would lose all but its lower right quarter. Two things
//! would make a kernel draw it first:
//!
//! - More textures than one kernel can bind: the planner splits it. With the
//!   transform on each layer, every part is drawn moved.
//! - Another reader. A layer several transforms read (a world two cameras
//!   look at, one fill in every part of a figure) would be drawn once,
//!   unmoved, and stretched by each: so each transform gets its own copy of
//!   it, named `layer/transform` (it reports as `layer`). A vector layer that
//!   more than [`MAX_COPIES`] show at once is drawn once for all of them
//!   instead, where they look and as finely as the one that shows it biggest
//!   needs (see `Renderer::fineness`).

use crate::canvas;
use std::collections::{BTreeMap, HashMap};
use ultrafast_graph::{Document, Flat, Node, NodeId, Param, Timing, stopped};
use ultrafast_ops::ops::CANVAS;

/// Pixelwise ops: transforming their inputs is the same as transforming
/// their output.
fn distributes(op: &str) -> bool {
    matches!(
        op,
        "over"
            | "blend"
            | "composite"
            | "mix"
            | "mask"
            | "opacity"
            | "adjust"
            | "levels"
            | "tint"
            | "relight"
            | "color_matrix"
            | "lut"
            | "invert"
            | "threshold"
            | "_edge"
    )
}

/// A blur this wide (px) hides that what it blurs was resampled, and is
/// cheaper kept as it is while a camera moves over it. (Not the soft edge of a
/// path larger than its picture: see [`crate::texture::VAST`].)
const FINE_BLUR: f64 = 3.0;

/// The hidden param of a `blur` that transforms were pushed through: their
/// nodes' ids, innermost first, separated by line breaks.
pub const UNDER: &str = "_under";
/// The hidden param of a `transform` that undoes the move its params say.
pub use ultrafast_ops::ops::INVERSE;

/// Whether the blur `n` stays under the transforms over it.
pub fn wide(n: &Node) -> bool {
    let fine = |p: &Param| p.is_animated() || p.eval(0.0).is_some_and(|v| v.first().is_some_and(|r| *r < FINE_BLUR));
    !n.params.contains_key(crate::texture::VAST) && !n.params.get("radius").is_some_and(fine)
}

/// Whether the canvas `n` shows pictures that what moves it moves.
fn shows(n: &Node) -> bool {
    n.inputs.keys().any(|p| canvas::goes_along(p))
}

/// Whether a transform over `n` can move its inputs instead.
fn passes(n: &Node) -> bool {
    match n.op.as_str() {
        "crop" | "wave" | "displace" => true,
        "blur" => !wide(n),
        // (It moves by itself; the pictures it shows are to be moved too.)
        op if op == CANVAS.name => shows(n),
        op => distributes(op),
    }
}

/// The canvas at the end of the transforms that `id` is the last of (itself,
/// with none), when it shows pictures; and those, the last first.
fn canvas_under<'a>(nodes: &'a BTreeMap<NodeId, Node>, id: &'a str) -> Option<(&'a str, Vec<&'a str>)> {
    let (mut at, mut over) = (id, Vec::new());
    // (No further than a chain can be: a document may hold a loop.)
    while over.len() <= nodes.len() {
        let n = nodes.get(at)?;
        match n.op.as_str() {
            "transform" => {
                over.push(at);
                at = n.inputs.get("source")?;
            }
            op => return (op == CANVAS.name && shows(n)).then_some((at, over)),
        }
    }
    None
}

/// Drawn at the size it ends up, under any transform.
fn sharp(op: &str) -> bool {
    matches!(op, "text" | "path" | "particles" | "swarm" | "instances") || op == CANVAS.name
}

/// Whether `id` is a text, path or particles, or transforms stacked on one.
fn drawn(nodes: &BTreeMap<NodeId, Node>, id: &str) -> bool {
    let mut at = id;
    // (No further than a chain can be: a document may hold a loop.)
    for _ in 0..=nodes.len() {
        match nodes.get(at) {
            Some(n) if sharp(&n.op) => return true,
            Some(n) if n.op == "transform" => match n.inputs.get("source") {
                Some(s) => at = s,
                None => return false,
            },
            _ => return false,
        }
    }
    false
}

/// The hidden transforms a blur was pushed through.
pub fn under(n: &Node) -> impl Iterator<Item = &str> {
    match n.params.get(UNDER) {
        Some(Param::Text(s)) => s.as_str(),
        _ => "",
    }
    .lines()
}

/// What is known of the picture a node makes, by the layers under it.
#[derive(Debug, Clone, Copy, Default)]
struct Below {
    /// Text, paths or shapes, through composites and transforms.
    vector: bool,
    /// Text, paths or particles (drawn into textures), through anything a
    /// transform passes.
    raster: bool,
    /// Textures a kernel evaluating it binds.
    textures: usize,
    /// Evaluated whole inside a kernel: no pass of its own anywhere.
    inline: bool,
    /// It holds a generator worth caching (a shader, noise).
    heavy: bool,
    /// Nodes, those under it included.
    size: usize,
}

type Known = HashMap<NodeId, Below>;

/// A picture a transform reads whole: small, and evaluated in the kernel
/// that reads it.
const LEAF: usize = 8;

/// Whether `n` makes its picture from nothing (and is cheap to evaluate
/// twice): footage has a decoder each, and a shader may read layers.
fn generates(n: &Node) -> bool {
    match n.op.as_str() {
        "solid" | "gradient" | "shape" | "checker" | "noise" => true,
        "shader" => n.inputs.is_empty(),
        "image" => !matches!(n.params.get("src"), Some(Param::Text(s)) if s.contains("{frame")),
        _ => false,
    }
}

fn below(nodes: &BTreeMap<NodeId, Node>, id: &str, known: &mut Known) -> Below {
    // Inputs before the node that reads them, in a loop of its own rather
    // than by recursion: an over list may be as long as a film likes.
    struct Visit<'a> {
        id: &'a str,
        node: &'a Node,
        inputs: std::collections::btree_map::Values<'a, String, NodeId>,
        ins: Vec<Below>,
    }
    let mut stack: Vec<Visit<'_>> = Vec::new();
    let mut next = id;
    loop {
        // (Documents may hold loops, which are reported later: a node met
        // again while what is under it is looked at counts as nothing.)
        let mut got = match known.get(next) {
            Some(&b) => Some(b),
            None => {
                known.insert(next.to_string(), Below::default());
                match nodes.get(next) {
                    Some(node) => {
                        stack.push(Visit {
                            id: next,
                            node,
                            inputs: node.inputs.values(),
                            ins: Vec::new(),
                        });
                        None
                    }
                    None => Some(Below::default()),
                }
            }
        };
        loop {
            let Some(top) = stack.last_mut() else {
                return got.unwrap_or_default();
            };
            if let Some(b) = got.take() {
                top.ins.push(b);
            }
            if let Some(s) = top.inputs.next() {
                next = s.as_str();
                break;
            }
            let done = stack.pop().expect("a visit");
            let b = summary(done.node, &done.ins);
            known.insert(done.id.to_string(), b);
            got = Some(b);
        }
    }
}

/// What is known of `n`'s picture, from what is known of its inputs'.
fn summary(n: &Node, ins: &[Below]) -> Below {
    let move_or_mix = distributes(&n.op) || n.op == "transform";
    let raster = sharp(&n.op);
    let reads_texture = matches!(n.op.as_str(), "image" | "lut");
    let in_kernel = move_or_mix
        || matches!(
            n.op.as_str(),
            "crop" | "wave" | "displace" | "twirl" | "tile" | "corner_pin"
        );
    Below {
        vector: raster || n.op == "shape" || (move_or_mix && ins.iter().any(|b| b.vector)),
        raster: raster || ((move_or_mix || passes(n)) && ins.iter().any(|b| b.raster)),
        textures: if in_kernel {
            ins.iter().map(|b| b.textures).sum::<usize>() + reads_texture as usize
        } else {
            (reads_texture || !generates(n)) as usize
        },
        inline: generates(n) || (in_kernel && ins.iter().all(|b| b.inline)),
        heavy: matches!(n.op.as_str(), "shader" | "noise") || ins.iter().any(|b| b.heavy),
        size: 1 + ins.iter().map(|b| b.size).sum::<usize>(),
    }
}

/// Whether a transform over `id` should move what is under it: anything it
/// passes but a small picture the kernel evaluates where the transform puts
/// each pixel anyway.
fn worth_moving(nodes: &BTreeMap<NodeId, Node>, id: &str, known: &mut Known) -> bool {
    let Some(n) = nodes.get(id) else { return false };
    if !passes(n) {
        return n.op == "transform" && canvas_under(nodes, id).is_some();
    }
    let b = below(nodes, id, known);
    if distributes(&n.op) {
        // (A shader may get a pass of its own, which must draw it moved.)
        return b.vector || !b.inline || b.heavy || b.size > LEAF;
    }
    // A crop or a warp is evaluated in the kernel whatever it is of; it
    // matters that layers under it are drawn into textures, or are so many.
    n.op == "blur"
        || b.raster
        || b.textures > crate::plan::MAX_TEXTURES - 1
        || (n.op == "crop" && (!b.inline || b.size > LEAF))
}

/// With more readers than this on screen at once, a vector layer keeps one
/// shared drawing: a mark stamped all over the frame is cheaper drawn once,
/// as finely as its biggest reader needs, than for each. (Cameras that show
/// it in turn, one a shot, can be any number.)
pub const MAX_COPIES: usize = 8;
/// A shared drawing takes at most four frames of memory, so a layer bigger
/// than the frame is stretched past this zoom.
const SHARED_ZOOM: f64 = 2.0;
/// The same for a generator worth caching (a shader, noise): copies are
/// evaluated again for every pixel. One shown smaller counts as much less as
/// it is smaller: drawn once, it would be drawn that much bigger than what
/// shows, and only four frames of it fit.
const MAX_HEAVY_COPIES: usize = 4;

/// How a layer several transforms read is given to each.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Copies {
    /// Copied with everything under it, for any number of readers.
    Any,
    /// Copied (alone) for readers with at most this many on screen at once.
    AtOnce(usize),
    /// Copied with everything under it for readers that show as much of it at
    /// once as this many at its own size.
    Shown(usize),
}

/// Whether and how `id` is copied for a transform that reads it.
fn copies(nodes: &BTreeMap<NodeId, Node>, id: &str, known: &mut Known) -> Option<Copies> {
    if nodes.get(id).is_some_and(|n| n.op == CANVAS.name) {
        return Some(Copies::Any);
    }
    if drawn(nodes, id) {
        return Some(Copies::AtOnce(MAX_COPIES));
    }
    let b = below(nodes, id, known);
    if b.inline && b.size <= LEAF {
        return Some(match b.heavy {
            true => Copies::Shown(MAX_HEAVY_COPIES),
            false => Copies::Any,
        });
    }
    // A transform over a picture with a pass of its own: that stays, and
    // each reader moves it in one step.
    (nodes.get(id)?.op == "transform").then_some(Copies::Any)
}

/// Times (seconds) something is on screen: sorted, apart.
pub(crate) type Spans = Vec<(f64, f64)>;

pub(crate) const ALWAYS: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

pub(crate) fn join(a: &mut Spans, b: &[(f64, f64)]) {
    a.extend_from_slice(b);
    a.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Spans = Vec::with_capacity(a.len());
    for &(s, e) in a.iter() {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    *a = out;
}

pub(crate) fn within(a: &[(f64, f64)], w: (f64, f64)) -> Spans {
    a.iter()
        .map(|&(s, e)| (s.max(w.0), e.min(w.1)))
        .filter(|(s, e)| s < e)
        .collect()
}

/// When the windows of a timing chain are open, in composition time (at
/// least: what a loop repeats is taken as always open).
pub(crate) fn window(chain: &[Timing]) -> (f64, f64) {
    let mut w = ALWAYS;
    // Local time is `(t - start) * speed`.
    let (mut start, mut speed) = (0.0, 1.0);
    for c in chain {
        if speed > 0.0 {
            let t = |l: f64| l / speed + start;
            w.0 = c.in_point.map_or(w.0, |v| w.0.max(t(v)));
            w.1 = c.out_point.map_or(w.1, |v| w.1.min(t(v)));
        }
        if c.loop_duration.is_some() || c.speed <= 0.0 || speed <= 0.0 {
            return w;
        }
        start += c.offset / speed;
        speed *= c.speed;
    }
    w
}

/// When each node can reach the output.
pub(crate) fn on_screen(doc: &Document, chains: &HashMap<NodeId, Vec<Timing>>) -> HashMap<NodeId, Spans> {
    let mut on: HashMap<NodeId, Spans> = HashMap::new();
    let Ok(order) = doc.reachable_topo_order() else {
        return on;
    };
    on.insert(doc.output.clone(), vec![ALWAYS]);
    for id in order.iter().rev() {
        let Some(mine) = on.get(id).cloned() else { continue };
        let n = &doc.nodes[id];
        let open = chains.get(id).map_or(ALWAYS, |c| window(c));
        let shown = within(&mine, open);
        // Closed, a composite shows its background and an effect its source.
        let through = n.inputs.get("bg").or_else(|| n.inputs.get("source"));
        for s in n.inputs.values() {
            let spans = if open != ALWAYS && through == Some(s) {
                &mine
            } else {
                &shown
            };
            join(on.entry(s.clone()).or_default(), spans);
        }
    }
    on
}

/// Of readers on screen during `spans`, those that never share it with readers
/// that count more than `most` together, themselves included. How much each of
/// them counts: `each`, in 64ths.
fn seldom(spans: &[&Spans], each: impl Fn(usize) -> i32, most: usize) -> Vec<bool> {
    let most = 64 * most as i32;
    let mut edges: Vec<(f64, i32)> = spans
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            let n = each(i);
            s.iter().flat_map(move |&(a, b)| [(a, n), (b, -n)])
        })
        .collect();
    // (A reader that ends where another begins is gone by then.)
    edges.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
    // Stretches where too many show.
    let (mut at_once, mut crowded): (i32, Spans) = (0, Vec::new());
    for (t, d) in edges {
        let was = at_once;
        at_once += d;
        if was <= most && at_once > most {
            crowded.push((t, f64::INFINITY));
        } else if was > most && at_once <= most {
            crowded.last_mut().expect("opened").1 = t;
        }
    }
    spans
        .iter()
        .map(|s| !s.iter().any(|a| crowded.iter().any(|c| a.0 < c.1 && c.0 < a.1)))
        .collect()
}

/// Of transforms over one vector layer, on screen during `spans`, those that
/// one drawing of it is stretched for.
pub(crate) fn crowded(spans: &[&Spans]) -> Vec<bool> {
    seldom(spans, |_| 64, MAX_COPIES).into_iter().map(|s| !s).collect()
}

/// Transforms over a layer something else reads too that get a copy of it.
fn shared(flat: &Flat, known: &mut Known) -> Vec<(NodeId, NodeId)> {
    let doc = &flat.doc;
    let Ok(order) = doc.reachable_topo_order() else {
        return Vec::new();
    };
    let mut readers: HashMap<&str, Vec<&NodeId>> = HashMap::new();
    let mut reads: HashMap<&str, usize> = HashMap::from([(doc.output.as_str(), 1)]);
    for id in &order {
        let n = &doc.nodes[id];
        for s in n.inputs.values() {
            *reads.entry(s).or_default() += 1;
        }
        if let Some(s) = n.inputs.get("source").filter(|_| n.op == "transform") {
            readers.entry(s).or_default().push(id);
        }
    }
    let mut on = None;
    let mut found = Vec::new();
    for id in &order {
        // (Inputs first, so this never goes deep.)
        below(&doc.nodes, id, known);
        let Some(ts) = readers.get(id.as_str()) else { continue };
        let total = reads[id.as_str()];
        if total < 2 {
            continue;
        }
        let Some(how) = copies(&doc.nodes, id, known) else {
            continue;
        };
        let fits = match how {
            Copies::AtOnce(most) | Copies::Shown(most) if total > most => {
                let on = on.get_or_insert_with(|| on_screen(doc, &flat.chains));
                let none = Spans::new();
                let spans: Vec<&Spans> = ts.iter().map(|t| on.get(*t).unwrap_or(&none)).collect();
                let each: Vec<i32> = match how {
                    // (None counts for nothing, so there is an end to them.)
                    Copies::Shown(_) => ts
                        .iter()
                        .map(|t| {
                            (64.0 * zoom(&doc.nodes[*t], doc, flat.chains.get(*t)).powi(2)).clamp(4.0, 64.0) as i32
                        })
                        .collect(),
                    _ => vec![64; ts.len()],
                };
                seldom(&spans, |i| each[i], most)
            }
            _ => vec![true; ts.len()],
        };
        // The last reader keeps the layer itself.
        let mut left = total;
        for (t, ok) in ts.iter().zip(fits) {
            if ok && left > 1 {
                left -= 1;
                found.push(((*t).clone(), id.clone()));
            }
        }
    }
    found
}

/// A copy of the node `id` for the transform `t`, with everything under it
/// when it is evaluated whole inside a kernel. Returns its id.
fn copy_for(flat: &mut Flat, t: &str, id: &str, known: &mut Known) -> NodeId {
    // Inputs before the node that reads them, in a loop of its own rather
    // than by recursion.
    struct Visit {
        id: NodeId,
        copy: Node,
        ports: Vec<String>,
        next: usize,
    }
    let mut stack: Vec<Visit> = Vec::new();
    let mut next = id.to_string();
    loop {
        let deep = !stopped() && below(&flat.doc.nodes, &next, known).inline;
        let copy = flat.doc.nodes[&next].clone();
        let mut got = None;
        if deep && !copy.inputs.is_empty() {
            let ports = copy.inputs.keys().cloned().collect();
            stack.push(Visit {
                id: next,
                copy,
                ports,
                next: 0,
            });
        } else {
            got = Some(place_copy(flat, t, &next, copy));
        }
        loop {
            let Some(top) = stack.last_mut() else {
                return got.expect("a copy");
            };
            if let Some(name) = got.take() {
                let port = top.ports[top.next - 1].clone();
                top.copy.inputs.insert(port, name);
            }
            if let Some(port) = top.ports.get(top.next) {
                next = top.copy.inputs[port].clone();
                top.next += 1;
                break;
            }
            let done = stack.pop().expect("a visit");
            got = Some(place_copy(flat, t, &done.id, done.copy));
        }
    }
}

/// `copy`, a copy of the node `id` for the transform `t`, added on the clock
/// of `id`. Returns its id.
fn place_copy(flat: &mut Flat, t: &str, id: &str, copy: Node) -> NodeId {
    let name = format!("{id}/{t}");
    if let Some(c) = flat.chains.get(id).cloned() {
        flat.chains.insert(name.clone(), c);
    }
    flat.doc.nodes.insert(name.clone(), copy);
    name
}

/// Gives each transform over a shared layer its own copy of it. False if
/// work on the film was told to stop.
fn unshare(flat: &mut Flat) -> bool {
    // A copied transform reads what it moves once more, so this repeats
    // until the layers at the bottom have one reader each.
    let mut known = Known::new();
    loop {
        let found = shared(flat, &mut known);
        if found.is_empty() {
            return true;
        }
        for (t, s) in found {
            if stopped() {
                return false;
            }
            let id = copy_for(flat, &t, &s, &mut known);
            let n = flat.doc.nodes.get_mut(&t).expect("transform");
            n.inputs.insert("source".into(), id);
        }
    }
}

/// Whether any transform in `doc` may move what is under it, or a layer
/// something else reads too.
pub fn wanted(doc: &Document) -> bool {
    let mut over: HashMap<&str, usize> = HashMap::new();
    for n in doc.nodes.values().filter(|n| n.op == "transform") {
        let Some(s) = n.inputs.get("source") else { continue };
        if doc.nodes.get(s).is_some_and(passes) {
            return true;
        }
        over.insert(s, 0);
    }
    if over.is_empty() {
        return false;
    }
    for s in doc.nodes.values().flat_map(|n| n.inputs.values()).chain([&doc.output]) {
        if let Some(n) = over.get_mut(s.as_str()) {
            *n += 1;
        }
    }
    over.values().any(|&n| n > 1)
}

fn node<const P: usize, const I: usize>(op: &str, params: [(&str, Param); P], inputs: [(&str, NodeId); I]) -> Node {
    Node {
        op: op.to_string(),
        params: params.map(|(k, v)| (k.to_string(), v)).into(),
        inputs: inputs.map(|(k, v)| (k.to_string(), v)).into(),
        ..Default::default()
    }
}

struct Push<'a> {
    nodes: &'a mut BTreeMap<NodeId, Node>,
    chains: &'a mut HashMap<NodeId, Vec<Timing>>,
    known: Known,
}

impl Push<'_> {
    /// Adds a node, on the clock of `like`.
    fn add(&mut self, id: String, node: Node, like: &str) -> String {
        if let Some(c) = self.chains.get(like).cloned() {
            self.chains.insert(id.clone(), c);
        }
        self.nodes.insert(id.clone(), node);
        id
    }

    /// A copy of the transform `t` over `source`, named `id`.
    fn moved(&mut self, t: &str, tnode: &Node, id: String, source: String) -> String {
        let mut copy = tnode.clone();
        copy.inputs.insert("source".into(), source);
        self.add(id, copy, t)
    }

    /// A copy of the transform `t` that undoes it.
    fn unmoved(&mut self, t: &str, tnode: &Node, id: String, source: String) -> String {
        let mut copy = tnode.clone();
        copy.params.insert(INVERSE.into(), Param::Bool(true));
        copy.inputs.insert("source".into(), source);
        self.add(id, copy, t)
    }

    /// The id of a node that shows `n` moved by the transform `t`: a copy of
    /// `n` over moved inputs, or a copy of `t` over `n`.
    fn push(&mut self, t: &str, tnode: &Node, n: &str, memo: &mut HashMap<String, String>) -> String {
        // Inputs before the node that reads them, in a loop of its own rather
        // than by recursion: an over list may be as long as a film likes.
        struct Visit {
            n: String,
            id: String,
            copy: Node,
            /// The transforms over it (a canvas), the last first.
            over: Vec<String>,
            inputs: Vec<(String, String)>,
            next: usize,
        }
        let mut stack: Vec<Visit> = Vec::new();
        let mut next = n.to_string();
        loop {
            let mut got = match memo.get(&next) {
                Some(id) => Some(id.clone()),
                None => {
                    let id = format!("{t}~{next}");
                    // (Known before what is under it is moved: a document
                    // may hold a loop, which is reported later.)
                    memo.insert(next.clone(), id.clone());
                    if !stopped() && worth_moving(self.nodes, &next, &mut self.known) {
                        let (n, over) = match canvas_under(self.nodes, &next) {
                            Some((n, over)) => (n.to_string(), over.into_iter().map(String::from).collect()),
                            None => (next, Vec::new()),
                        };
                        let copy = self.nodes[&n].clone();
                        let all = copy
                            .inputs
                            .iter()
                            .filter(|(p, _)| copy.op != CANVAS.name || canvas::goes_along(p));
                        let inputs = all.map(|(p, s)| (p.clone(), s.clone())).collect();
                        stack.push(Visit {
                            n,
                            id,
                            copy,
                            over,
                            inputs,
                            next: 0,
                        });
                        None
                    } else {
                        Some(self.moved(t, tnode, id, next))
                    }
                }
            };
            loop {
                let Some(top) = stack.last_mut() else {
                    return got.expect("a moved node");
                };
                if let Some(moved) = got.take() {
                    let port = top.inputs[top.next - 1].0.clone();
                    top.copy.inputs.insert(port, moved);
                }
                if let Some((_, src)) = top.inputs.get(top.next) {
                    next = src.clone();
                    top.next += 1;
                    break;
                }
                let done = stack.pop().expect("a visit");
                got = Some(match done.copy.op == CANVAS.name {
                    true => self.canvas(t, tnode, &done.n, done.copy, &done.over, done.id),
                    false => self.place(t, tnode, &done.n, done.copy, done.id),
                });
            }
        }
    }

    /// `copy`, a copy of the canvas `n` that shows moved pictures, under the
    /// transforms that were `over` it (the last first) and `t`, as `id`.
    fn canvas(&mut self, t: &str, tnode: &Node, n: &str, copy: Node, over: &[String], id: String) -> String {
        let mut at = self.add(format!("{id}#canvas"), copy, n);
        for (k, o) in over.iter().rev().enumerate() {
            let node = self.nodes[o].clone();
            at = self.moved(o, &node, format!("{id}#{k}"), at);
        }
        self.moved(t, tnode, id, at)
    }

    /// `copy`, a copy of `n` over moved inputs, made to show `n` moved by the
    /// transform `t`, as `id`.
    fn place(&mut self, t: &str, tnode: &Node, n: &str, mut copy: Node, id: String) -> String {
        match copy.op.as_str() {
            "crop" => self.crop(t, tnode, n, copy, id),
            "wave" | "displace" => {
                for (port, src) in copy.inputs.iter_mut() {
                    *src = self.unmoved(t, tnode, format!("{id}#{port}"), src.clone());
                }
                let warp = self.add(format!("{id}#warp"), copy, n);
                self.moved(t, tnode, id, warp)
            }
            "blur" => {
                // (The transform itself gives way to what it moves, so the
                // blur names a copy kept for its params.)
                let kept = format!("{t}~");
                if !self.nodes.contains_key(&kept) {
                    self.add(kept.clone(), tnode.clone(), t);
                }
                let ids = under(&copy).chain([kept.as_str()]).collect::<Vec<_>>().join("\n");
                copy.params.insert(UNDER.into(), Param::Text(ids));
                self.add(id, copy, n)
            }
            _ => self.add(id, copy, n),
        }
    }

    /// A crop (`copy`, of moved layers) as a mask by its moved window.
    fn crop(&mut self, t: &str, tnode: &Node, n: &str, mut copy: Node, id: String) -> String {
        let source = copy.inputs.remove("source").unwrap_or_default();
        let white = node("solid", [("color", Param::Text("#ffffff".into()))], []);
        let white = self.add(format!("{id}#white"), white, "");
        copy.inputs.insert("source".into(), white);
        let window = self.add(format!("{id}#window"), copy, n);
        let matte = self.moved(t, tnode, format!("{id}#matte"), window);
        self.add(id, node("mask", [], [("source", source), ("matte", matte)]), n)
    }
}

/// Pushes every transform that moves more than a small picture down onto
/// the layers under it. The transform's own id then holds the moved
/// composite, so its consumers are unchanged. False, and nothing to be drawn,
/// if work on the film was told to stop.
pub fn distribute(flat: &mut Flat) -> bool {
    let doc = &flat.doc;
    // Inner transforms first (sources before consumers), so an outer one
    // reaches layers an inner one has already moved.
    let order = doc
        .reachable_topo_order()
        .unwrap_or_else(|_| doc.nodes.keys().cloned().collect());
    let mut known = Known::new();
    for id in &order {
        // (Inputs first, so this never goes deep.)
        below(&doc.nodes, id, &mut known);
    }
    let mut p = Push {
        nodes: &mut flat.doc.nodes,
        chains: &mut flat.chains,
        known,
    };
    for t in order {
        if stopped() {
            return false;
        }
        // (As it is by now: the transform of a transform moves what that one
        // gave way to.)
        let Some(n) = p.nodes.get(&t).filter(|n| n.op == "transform") else {
            continue;
        };
        let Some(s) = n.inputs.get("source").cloned() else {
            continue;
        };
        if !worth_moving(p.nodes, &s, &mut p.known) {
            continue;
        }
        let tnode = p.nodes[&t].clone();
        let mut memo = HashMap::new();
        let moved = p.push(&t, &tnode, &s, &mut memo);
        // The transform's id becomes the moved composite. Outside the
        // transform's window its copies pass their layers through, so the
        // result is the unmoved composite, as before.
        let root = p.nodes.remove(&moved).expect("pushed node");
        let root_chain = p.chains.remove(&moved);
        p.nodes.insert(t.clone(), root);
        match root_chain {
            Some(c) => {
                p.chains.insert(t.clone(), c);
            }
            None => {
                p.chains.remove(&t);
            }
        }
    }
    unshare(flat)
}

/// What transforms still stretch in a document they were pushed through, as
/// (node, message): layers too many of them show at once, and zooms over
/// looks that are drawn before they move.
pub fn notes(flat: &Flat) -> Vec<(NodeId, String)> {
    let doc = &flat.doc;
    let Ok(order) = doc.reachable_topo_order() else {
        return Vec::new();
    };
    // As the document names it: copies are `transform~layer`, `layer/transform`.
    let named = |id: &str| {
        let id = id.rsplit('~').next().unwrap_or(id);
        id.split('#').next().unwrap_or(id).to_string()
    };
    let mut out: Vec<(NodeId, String)> = Vec::new();
    let mut known = Known::new();
    let mut movers: HashMap<&str, usize> = HashMap::new();
    for id in &order {
        let n = &doc.nodes[id];
        if let Some(s) = n.inputs.get("source").filter(|_| n.op == "transform") {
            *movers.entry(s).or_default() += 1;
        }
    }
    // Whether text or paths are anywhere under a node.
    let mut lines: HashMap<&str, bool> = HashMap::new();
    for id in &order {
        let n = &doc.nodes[id];
        below(&doc.nodes, id, &mut known);
        let has = matches!(n.op.as_str(), "text" | "path")
            || n.op == CANVAS.name
            || n.inputs
                .values()
                .any(|s| lines.get(s.as_str()).copied().unwrap_or(false));
        lines.insert(id, has);
        // (What could have a copy for each was given one.)
        if let Some(&readers) = movers.get(id.as_str()).filter(|n| **n > 1)
            && let Some(Copies::AtOnce(most) | Copies::Shown(most)) = copies(&doc.nodes, id, &mut known)
        {
            let why = match drawn(&doc.nodes, id) {
                true => {
                    let readers = |n: &&NodeId| doc.nodes[*n].inputs.get("source") == Some(id);
                    let zoom = order
                        .iter()
                        .filter(|n| doc.nodes[*n].op == "transform")
                        .filter(readers)
                        .map(|n| zoom(&doc.nodes[n], doc, flat.chains.get(n)))
                        .fold(0.0, f64::max);
                    if zoom <= SHARED_ZOOM {
                        continue;
                    }
                    format!(
                        "so it is drawn once for all of them, at most four frames big, and the zoom of up to {zoom:.1} times comes out soft where it is bigger than the frame. Give the ones that zoom in a copy of their own"
                    )
                }
                false => "so it is drawn once and stretched by each: what lies outside the frame before it moves is cut off. Give the ones that zoom or move it far a copy of their own".into(),
            };
            out.push((
                named(id),
                format!("{readers} transforms show it, more than {most} of them at the same moment, {why}"),
            ));
        }
    }
    for id in &order {
        let n = &doc.nodes[id];
        let Some(s) = n.inputs.get("source").filter(|_| n.op == "transform") else {
            continue;
        };
        let look = &doc.nodes[s];
        let stops = match look.op.as_str() {
            "twirl" | "tile" | "corner_pin" => true,
            // (A transition's own shader runs only while it lasts.)
            "shader" => !look.inputs.is_empty() && !crate::transitions::is_shader(look),
            _ => false,
        };
        if !stops || !lines.get(s.as_str()).copied().unwrap_or(false) {
            continue;
        }
        let zoom = zoom(n, doc, flat.chains.get(id));
        if zoom > 1.2 {
            let camera = id.split('~').next().unwrap_or(id).to_string();
            let found = (
                camera,
                format!(
                    "zooms in up to {zoom:.1} times over `{}` ({}), which draws what it reads before the zoom: text and paths under it come out soft. Put the zoom under `{}` instead, on what it reads",
                    named(s),
                    look.op,
                    named(s)
                ),
            );
            if !out.contains(&found) {
                out.push(found);
            }
        }
    }
    // One film can hold thousands of the same.
    let more = out.len().saturating_sub(NOTES);
    out.truncate(NOTES);
    if let Some(last) = out.last_mut().filter(|_| more > 0) {
        last.1 += &format!(" (and {more} more like these)");
    }
    out
}

/// Notes are listed one by one up to this many.
const NOTES: usize = 12;

/// The most a transform scales while it is on screen.
fn zoom(n: &Node, doc: &Document, chain: Option<&Vec<Timing>>) -> f64 {
    let end = doc.format.duration;
    (0..=200)
        .filter_map(|i| ultrafast_graph::resolve_chain(chain.map_or(&[], |c| c), end * i as f64 / 200.0))
        .map(|t| {
            ultrafast_ops::ops::transform_affine(n, &doc.format, t)
                .det()
                .abs()
                .sqrt()
        })
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n` shapes in one over list, under a camera that moves them.
    fn under_a_camera(n: usize) -> Flat {
        let layers: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
        let mut nodes = serde_json::Map::new();
        for id in &layers {
            nodes.insert(id.clone(), serde_json::json!({"op": "shape"}));
        }
        nodes.insert("all".into(), serde_json::json!({"op": "over", "inputs": layers}));
        let camera = serde_json::json!({"op": "transform", "inputs": {"source": "all"},
            "params": {"anchor": [32, 18], "position": [40, 20], "scale": 2}});
        nodes.insert("camera".into(), camera);
        let doc = serde_json::json!({"version": 1, "output": "camera", "nodes": nodes,
            "format": {"width": 64, "height": 36, "fps": 30, "duration": 1}});
        Document::from_json(&doc.to_string()).unwrap().flatten().unwrap()
    }

    /// However many layers a camera moves, each is moved on its own: in
    /// loops, not by recursion, so no stack runs out. (A test runs in 2 MB;
    /// 8,000 layers took the 8 MB of a program's main thread.)
    #[test]
    fn a_camera_moves_any_number_of_layers() {
        let n = 50_000;
        let mut flat = under_a_camera(n);
        assert!(wanted(&flat.doc));
        assert!(distribute(&mut flat));
        let nodes = &flat.doc.nodes;
        // The camera's id now holds the moved composite, and each shape is
        // under a copy of the camera.
        assert_eq!(nodes["camera"].op, "over");
        for i in 0..n {
            let moved = &nodes[&format!("camera~s{i}")];
            assert_eq!(moved.op, "transform", "{i}");
            assert_eq!(moved.inputs["source"], format!("s{i}"));
        }
        // What is drawn reaches every shape through its copy, and nothing
        // else unmoved.
        let order = flat.doc.reachable_topo_order().unwrap();
        let shapes = order.iter().filter(|id| nodes[*id].op == "shape").count();
        let cameras = order.iter().filter(|id| nodes[*id].op == "transform").count();
        assert_eq!((shapes, cameras), (n, n));
        // (The notes go over it all the same way.)
        assert!(notes(&flat).is_empty());
    }
}
