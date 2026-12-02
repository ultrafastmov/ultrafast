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

/// A layer that transforms move: the transforms over it, and how many inputs
/// read it.
#[derive(Default)]
struct Layer {
    over: Vec<NodeId>,
    reads: usize,
}

impl Layer {
    /// Whether something else reads it too, and few enough to copy it for.
    fn shared(&self) -> bool {
        (2..=MAX_COPIES).contains(&self.reads)
    }
}

/// Every vector layer (or transform stacked on one) that a transform moves,
/// by id.
fn moved_layers(doc: &Document) -> HashMap<NodeId, Layer> {
    let mut layers: HashMap<NodeId, Layer> = HashMap::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| n.op == "transform") {
        if let Some(s) = n.inputs.get("source").filter(|s| movable(&doc.nodes, s)) {
            layers.entry(s.clone()).or_default().over.push(id.clone());
        }
    }
    if !layers.is_empty() {
        for s in doc.nodes.values().flat_map(|n| n.inputs.values()).chain([&doc.output]) {
            if let Some(l) = layers.get_mut(s) {
                l.reads += 1;
            }
        }
    }
    layers
}

/// Gives each transform over a shared vector layer its own copy of it (the
/// last reader keeps the layer itself).
fn unshare(flat: &mut Flat) {
    let mut layers = moved_layers(&flat.doc);
    // Layers whose readers may have changed. A copied transform reads what it
    // moves once more, so this goes on until the layers at the bottom have
    // one reader each; only the layers that gained readers are looked at
    // again (a film has hundreds of thousands).
    let mut look: Vec<NodeId> = layers.keys().cloned().collect();
    loop {
        look.sort();
        look.dedup();
        let mut pairs: Vec<(NodeId, NodeId)> = Vec::new();
        for s in look.drain(..) {
            if let Some(l) = layers.get(&s).filter(|l| l.shared()) {
                pairs.extend(l.over.iter().map(|t| (t.clone(), s.clone())));
            }
        }
        if pairs.is_empty() {
            return;
        }
        // By transform: the order the layers would be met in the document.
        pairs.sort();
        // How many still read each layer, as this round leaves it.
        let mut left: HashMap<NodeId, usize> = HashMap::new();
        // Readers the copies made: counted when the round is over.
        let mut gained: Vec<NodeId> = Vec::new();
        for (t, s) in pairs {
            let reads = left.entry(s.clone()).or_insert_with(|| layers[&s].reads);
            if *reads < 2 {
                continue;
            }
            *reads -= 1;
            let id = format!("{s}/{t}");
            let copy = flat.doc.nodes[&s].clone();
            gained.extend(copy.inputs.values().cloned());
            if copy.op == "transform"
                && let Some(u) = copy.inputs.get("source")
                && let Some(l) = layers.get_mut(u)
            {
                l.over.push(id.clone());
            }
            flat.doc.nodes.insert(id.clone(), copy);
            if let Some(c) = flat.chains.get(&s).cloned() {
                flat.chains.insert(id.clone(), c);
            }
            let n = flat.doc.nodes.get_mut(&t).expect("transform");
            n.inputs.insert("source".into(), id.clone());
            // The copy is moved by `t` alone.
            layers.get_mut(&s).expect("layer").over.retain(|o| *o != t);
            layers.insert(
                id,
                Layer {
                    over: vec![t],
                    reads: 1,
                },
            );
        }
        for (s, reads) in left {
            layers.get_mut(&s).expect("layer").reads = reads;
            look.push(s);
        }
        for s in gained {
            if let Some(l) = layers.get_mut(&s) {
                l.reads += 1;
                look.push(s);
            }
        }
    }
}

/// Whether any transform in `doc` moves a composite worth pushing through,
/// or a vector layer something else reads too.
pub fn wanted(doc: &Document) -> bool {
    if moved_layers(doc).values().any(Layer::shared) {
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
    push_down(flat);
    unshare(flat);
}

/// [`distribute`] without the copies for shared layers.
fn push_down(flat: &mut Flat) {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What [`unshare`] must do, done the plain way: look at every node
    /// again for each round of copies.
    fn unshare_by_rounds(flat: &mut Flat) {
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

    /// A small generator: the same documents every run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    /// A document of vector layers read by stacks of transforms, composites
    /// and effects, some of them many times, and a random set of windows.
    fn document(seed: u64) -> Flat {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed + 1).wrapping_mul(0x2545_f491_4f6c_dd1d));
        let n = 4 + r.next(40);
        let mut nodes: BTreeMap<NodeId, Node> = BTreeMap::new();
        let mut chains = HashMap::new();
        let mut ids: Vec<String> = Vec::new();
        for i in 0..n {
            // Ids that sort in mixed ways, some with the names the copies get.
            let id = match r.next(6) {
                0 => format!("n{i}"),
                1 => format!("shot/{i}"),
                2 => format!("{}~{i}", r.next(9)),
                _ => format!("{}_{i}", (b'a' + r.next(26) as u8) as char),
            };
            let pick = |r: &mut Rng, ids: &[String]| ids[r.next(ids.len())].clone();
            let mut inputs: BTreeMap<String, NodeId> = BTreeMap::new();
            let op = if ids.is_empty() || r.next(5) == 0 {
                ["text", "path", "text", "shape", "blur"][r.next(5)]
            } else {
                // Mostly transforms, over whatever is there.
                match r.next(8) {
                    0..=3 => {
                        inputs.insert("source".into(), pick(&mut r, &ids));
                        "transform"
                    }
                    4 => {
                        inputs.insert("fg".into(), pick(&mut r, &ids));
                        inputs.insert("bg".into(), pick(&mut r, &ids));
                        "over"
                    }
                    5 => {
                        inputs.insert("source".into(), pick(&mut r, &ids));
                        "opacity"
                    }
                    6 => {
                        inputs.insert("source".into(), pick(&mut r, &ids));
                        "blur"
                    }
                    _ => "path",
                }
            };
            if r.next(4) == 0 && !matches!(op, "over") {
                // A second input, read too.
                if !ids.is_empty() && op == "path" {
                    inputs.insert("along".into(), pick(&mut r, &ids));
                }
            }
            nodes.insert(
                id.clone(),
                Node {
                    op: op.into(),
                    inputs,
                    ..Default::default()
                },
            );
            if r.next(3) == 0 {
                chains.insert(
                    id.clone(),
                    vec![Timing {
                        in_point: Some(r.next(9) as f64),
                        ..Default::default()
                    }],
                );
            }
            ids.push(id);
        }
        let output = ids[r.next(ids.len())].clone();
        let doc: Document = serde_json::from_value(serde_json::json!({
            "version": 1,
            "format": {"width": 64, "height": 64, "fps": 30, "duration": 1.0},
            "output": output,
            "nodes": {},
        }))
        .unwrap();
        Flat {
            doc: Document { nodes, ..doc },
            chains,
        }
    }

    fn same(flat: &Flat, what: &str) -> usize {
        let mut new = flat.clone();
        unshare(&mut new);
        let mut old = flat.clone();
        unshare_by_rounds(&mut old);
        assert_eq!(new.doc.nodes.len(), old.doc.nodes.len(), "{what}: node count");
        assert!(new.doc.nodes == old.doc.nodes, "{what}: nodes differ");
        assert!(new.chains == old.chains, "{what}: timing differs");
        new.doc.nodes.len() - flat.doc.nodes.len()
    }

    #[test]
    fn unshare_makes_the_copies_round_by_round_looking_does() {
        let (mut copied, mut documents) = (0, 0);
        for seed in 0..3000 {
            let made = same(&document(seed), &format!("document {seed}"));
            copied += made;
            documents += usize::from(made > 0);
        }
        // Enough of them share layers, over several rounds, to mean something.
        assert!(
            documents > 1000 && copied > 3000,
            "{documents} documents, {copied} copies"
        );
    }

    /// The same on real films: `PD_DOCS=a.json:b.json`.
    #[test]
    #[ignore = "reads documents named in PD_DOCS"]
    fn unshare_makes_the_same_copies_on_documents() {
        for path in std::env::var("PD_DOCS").expect("PD_DOCS").split(':') {
            let doc: Document = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            let mut flat = doc.flatten().unwrap();
            let before = flat.doc.nodes.len();
            push_down(&mut flat);
            let made = same(&flat, path);
            println!("{path}: {before} nodes, {made} copies made of {}", flat.doc.nodes.len());
        }
    }
}
