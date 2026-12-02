//! Transforms pushed down through composites, so a camera over a whole
//! composition keeps type and vectors sharp.
//!
//! A `transform` over a composite resamples the composite's pixels: zoom a
//! camera in on a scene and its type goes soft. But an affine transform of
//! a pixelwise composite equals the composite of the transformed layers
//! (T(over(a, b)) = over(T(a), T(b)), and likewise for blends, masks and
//! color ops), and a transform directly on a text, path or shape node is
//! absorbed into its geometry and drawn at full resolution. So before
//! planning, each such transform is copied down onto the layers of the
//! composite it moves. Blurs, shaders, footage and other images stop the
//! descent: those keep the transform over them, which resamples them as
//! before.
//!
//! A composite holding more footage (images, video) than one kernel can
//! bind is pushed through too, even without vector layers: the planner
//! has to split it into several passes, and a pass rendered below the
//! transform would be drawn where the layers sit before it moves them,
//! mostly outside the frame (a camera flying over many plates showed
//! nothing). With the transform on each layer every pass is drawn moved.
//!
//! A vector layer takes a transform into its geometry only when nothing
//! else reads it. One read by several transforms (a world two cameras
//! look at) would be drawn once, unmoved and far past the frame, and
//! stretched by each: so each transform gets its own copy of it, named
//! `layer/transform` (it reports as `layer`).

use std::collections::{BTreeMap, HashMap};
use ultrafast_graph::{Document, Flat, Node, NodeId, Timing};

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
            | "color_matrix"
            | "invert"
            | "threshold"
    )
}

/// Vector layers that draw a transform into their geometry.
fn vector(op: &str) -> bool {
    matches!(op, "text" | "path" | "shape")
}

fn has_vector(nodes: &BTreeMap<NodeId, Node>, id: &str, seen: &mut HashMap<String, bool>) -> bool {
    if let Some(&v) = seen.get(id) {
        return v;
    }
    seen.insert(id.to_string(), false);
    let Some(n) = nodes.get(id) else { return false };
    let v = vector(&n.op)
        || (distributes(&n.op) && n.inputs.values().any(|s| has_vector(nodes, s, seen)))
        || (n.op == "transform" && n.inputs.values().any(|s| has_vector(nodes, s, seen)));
    seen.insert(id.to_string(), v);
    v
}

/// Footage a kernel cannot hold under one transform: more images and
/// videos than its texture budget (one slot stays for its output).
const FOOTAGE_BUDGET: usize = crate::plan::MAX_TEXTURES - 1;

/// Images and videos reached from `id` through composites and transforms.
fn footage(nodes: &BTreeMap<NodeId, Node>, id: &str, memo: &mut HashMap<String, usize>) -> usize {
    if let Some(&v) = memo.get(id) {
        return v;
    }
    memo.insert(id.to_string(), 0);
    let Some(n) = nodes.get(id) else { return 0 };
    let v = if matches!(n.op.as_str(), "image" | "video") {
        1
    } else if distributes(&n.op) || n.op == "transform" {
        n.inputs.values().map(|s| footage(nodes, s, memo)).sum()
    } else {
        0
    };
    memo.insert(id.to_string(), v);
    v
}

/// Whether a transform over the composite `id` should move its layers:
/// it holds vector layers (drawn sharp when moved), or more footage than
/// one pass can bind.
fn worth_moving(
    nodes: &BTreeMap<NodeId, Node>,
    id: &str,
    seen: &mut HashMap<String, bool>,
    counts: &mut HashMap<String, usize>,
) -> bool {
    has_vector(nodes, id, seen) || footage(nodes, id, counts) > FOOTAGE_BUDGET
}

/// More readers than this keep one shared drawing of a layer: a mark
/// stamped all over the frame is cheaper stretched than drawn each time.
const MAX_COPIES: usize = 8;

/// Whether `id` is a vector layer, or transforms stacked on one.
fn movable(nodes: &BTreeMap<NodeId, Node>, id: &str) -> bool {
    let mut at = id;
    // (No further than a chain can be: a document may hold a loop, which
    // is reported later.)
    for _ in 0..=nodes.len() {
        match nodes.get(at) {
            Some(n) if matches!(n.op.as_str(), "text" | "path") => return true,
            Some(n) if n.op == "transform" => match n.inputs.get("source") {
                Some(s) => at = s,
                None => return false,
            },
            _ => return false,
        }
    }
    false
}

/// Transforms over a vector layer (or over the transforms stacked on one)
/// that something else reads too, with what they move, and how many inputs
/// read that.
fn shared(doc: &Document) -> (Vec<(NodeId, NodeId)>, HashMap<NodeId, usize>) {
    let over: Vec<(&NodeId, &NodeId)> = doc
        .nodes
        .iter()
        .filter(|(_, n)| n.op == "transform")
        .filter_map(|(id, n)| Some((id, n.inputs.get("source")?)))
        .filter(|(_, s)| movable(&doc.nodes, s))
        .collect();
    let mut reads: HashMap<NodeId, usize> = over.iter().map(|(_, s)| ((*s).clone(), 0)).collect();
    if reads.is_empty() {
        return (Vec::new(), reads);
    }
    for s in doc.nodes.values().flat_map(|n| n.inputs.values()).chain([&doc.output]) {
        if let Some(r) = reads.get_mut(s) {
            *r += 1;
        }
    }
    let found = over
        .into_iter()
        .filter(|(_, s)| (2..=MAX_COPIES).contains(&reads[*s]))
        .map(|(t, s)| (t.clone(), s.clone()))
        .collect();
    (found, reads)
}

/// Gives each transform over a shared vector layer its own copy of it (the
/// last reader keeps the layer itself).
fn unshare(flat: &mut Flat) {
    // A copied transform reads what it moves once more, so this repeats
    // until the layers at the bottom have one reader each.
    loop {
        let (found, mut reads) = shared(&flat.doc);
        if found.is_empty() {
            return;
        }
        for (t, s) in found {
            let left = reads.get_mut(&s).expect("read");
            if *left < 2 {
                continue;
            }
            *left -= 1;
            let id = format!("{s}/{t}");
            let copy = flat.doc.nodes[&s].clone();
            flat.doc.nodes.insert(id.clone(), copy);
            if let Some(c) = flat.chains.get(&s).cloned() {
                flat.chains.insert(id.clone(), c);
            }
            let n = flat.doc.nodes.get_mut(&t).expect("transform");
            n.inputs.insert("source".into(), id);
        }
    }
}

/// Whether any transform in `doc` moves a composite worth pushing through,
/// or a vector layer something else reads too.
pub fn wanted(doc: &Document) -> bool {
    if !shared(doc).0.is_empty() {
        return true;
    }
    let mut seen = HashMap::new();
    let mut counts = HashMap::new();
    doc.nodes.values().any(|n| {
        n.op == "transform"
            && n.inputs.get("source").is_some_and(|s| {
                doc.nodes.get(s).is_some_and(|m| distributes(&m.op))
                    && worth_moving(&doc.nodes, s, &mut seen, &mut counts)
            })
    })
}

struct Push<'a> {
    nodes: &'a mut BTreeMap<NodeId, Node>,
    chains: &'a mut HashMap<NodeId, Vec<Timing>>,
    seen: HashMap<String, bool>,
    counts: HashMap<String, usize>,
}

impl Push<'_> {
    /// The id of a node that shows `n` moved by the transform `t` (a copy of
    /// `t` over `n`, or a copy of the composite `n` over moved inputs).
    fn push(&mut self, t: &str, tnode: &Node, n: &str, memo: &mut HashMap<String, String>) -> String {
        if let Some(id) = memo.get(n) {
            return id.clone();
        }
        let node = self.nodes[n].clone();
        let worth = distributes(&node.op) && worth_moving(self.nodes, n, &mut self.seen, &mut self.counts);
        let id = format!("{t}~{n}");
        if worth {
            let mut copy = node.clone();
            for (port, src) in node.inputs.iter() {
                let moved = self.push(t, tnode, src, memo);
                copy.inputs.insert(port.clone(), moved);
            }
            if let Some(c) = self.chains.get(n).cloned() {
                self.chains.insert(id.clone(), c);
            }
            self.nodes.insert(id.clone(), copy);
        } else {
            let mut copy = tnode.clone();
            copy.inputs.insert("source".into(), n.to_string());
            if let Some(c) = self.chains.get(t).cloned() {
                self.chains.insert(id.clone(), c);
            }
            self.nodes.insert(id.clone(), copy);
        }
        memo.insert(n.to_string(), id.clone());
        id
    }
}

/// Pushes every transform that moves a composite with vector layers (or
/// more footage than one pass binds) down onto that composite's layers. The transform's own id then holds the
/// moved composite, so its consumers are unchanged.
pub fn distribute(flat: &mut Flat) {
    let doc = &flat.doc;
    let mut seen = HashMap::new();
    let mut counts = HashMap::new();
    // Inner transforms first (sources before consumers), so an outer one
    // reaches layers an inner one has already moved.
    let order = doc
        .reachable_topo_order()
        .unwrap_or_else(|_| doc.nodes.keys().cloned().collect());
    let targets: Vec<(String, String)> = order
        .iter()
        .filter_map(|id| {
            let n = &doc.nodes[id];
            let s = n.inputs.get("source").filter(|_| n.op == "transform")?;
            (doc.nodes.get(s).is_some_and(|m| distributes(&m.op))
                && worth_moving(&doc.nodes, s, &mut seen, &mut counts))
            .then(|| (id.clone(), s.clone()))
        })
        .collect();
    let mut p = Push {
        nodes: &mut flat.doc.nodes,
        chains: &mut flat.chains,
        seen: HashMap::new(),
        counts: HashMap::new(),
    };
    for (t, s) in targets {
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
    unshare(flat);
}
