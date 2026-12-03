//! Figures with bones. Each bone of a `rig` becomes one transform over its
//! art, its place worked out for the whole figure once a moment
//! (`ultrafast_graph::rig`), and the figure one more over all of them.

use crate::expand::Expansion;
use crate::looks::{Nodes, clear, node};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use ultrafast_graph::computed::{Motion, Shared};
use ultrafast_graph::rig::{PER_BONE, PER_DRAPE, PER_GRIP, ROOT, Rig};
use ultrafast_graph::{Computed, Document, Node, NodeId, Param, Timing};

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| n.op == "rig")
}

/// Every rig of `doc` as the nodes it stands for.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| n.op == "rig") {
        match Rig::of(n) {
            (Some(rig), _) => d.nodes.extend(nodes(id, n, rig, &doc.nodes)),
            (None, bad) => {
                let why = bad.into_iter().filter(|w| w.error);
                problems.extend(why.map(|w| (named(id, &w.at), w.why)));
                d.nodes.insert(id.clone(), clear());
            }
        }
    }
    (d, problems)
}

fn named(id: &str, item: &str) -> String {
    match item {
        "" => id.to_string(),
        item => format!("{id}#{item}"),
    }
}

/// Whether there are paths under a node, by each node asked.
fn has_paths(id: &str, all: &BTreeMap<NodeId, Node>, known: &mut HashMap<NodeId, bool>) -> bool {
    if let Some(k) = known.get(id) {
        return *k;
    }
    // (Nodes that read one another are said elsewhere.)
    known.insert(id.to_string(), false);
    let Some(n) = all.get(id) else { return false };
    let mut has = n.op == "path";
    for s in n.inputs.values() {
        has |= has_paths(s, all, known);
    }
    known.insert(id.to_string(), has);
    has
}

/// A copy of the art under `id` whose paths hang as `drape` says: its id.
fn cloth(
    id: &str,
    under: &str,
    drape: &Param,
    all: &BTreeMap<NodeId, Node>,
    known: &mut HashMap<NodeId, bool>,
    out: &mut Nodes,
) -> NodeId {
    if !has_paths(id, all, known) {
        return id.to_string();
    }
    let name = format!("{under}/{id}");
    if out.contains_key(&name) {
        return name;
    }
    let mut n = all[id].clone();
    if n.op == "path" {
        n.params.insert(crate::geom::DRAPE.into(), drape.clone());
    }
    out.insert(name.clone(), n.clone());
    for s in n.inputs.values_mut() {
        *s = cloth(s, under, drape, all, known, out);
    }
    out.insert(name.clone(), n);
    name
}

fn nodes(id: &str, n: &Node, rig: Rig, all: &BTreeMap<NodeId, Node>) -> Nodes {
    let bones: Vec<(String, Option<NodeId>, [f64; 2])> = rig
        .bones()
        .map(|(name, source, pivot)| (name.to_string(), source.cloned(), pivot))
        .collect();
    let draped: Vec<usize> = rig.draped().collect();
    let grips: Vec<(usize, NodeId)> = rig.grips().filter_map(|b| Some((b, rig.with(b)?.clone()))).collect();
    // (from, len) of the numbers a param is.
    let of: Box<dyn Fn(usize, usize) -> Param> = if rig.moves() {
        let shared: Arc<Shared> = Shared::new(rig);
        Box::new(move |from, len| {
            Param::Computed(Computed {
                of: shared.clone(),
                from,
                len,
            })
        })
    } else {
        let all = rig.at(0.0);
        Box::new(move |from, len| match len {
            1 => Param::Number(all[from]),
            _ => Param::Vector(all[from..from + len].to_vec()),
        })
    };
    let clock = n.timing.map(|t| Timing {
        in_point: None,
        out_point: None,
        ..t
    });
    let mut out = Nodes::new();
    let mut shown: Vec<NodeId> = Vec::new();
    let mut known = HashMap::new();
    let drapes = ROOT + PER_BONE * bones.len();
    let gripping = drapes + PER_DRAPE * draped.len();
    for (b, (name, source, pivot)) in bones.into_iter().enumerate() {
        let Some(mut source) = source else { continue };
        let at = ROOT + PER_BONE * b;
        if let Some(k) = draped.iter().position(|d| *d == b) {
            let hangs = of(drapes + PER_DRAPE * k, PER_DRAPE);
            let mut art = Nodes::new();
            source = cloth(&source, &format!("{id}/{name}"), &hangs, all, &mut known, &mut art);
            // (On the figure's clock, as its bones are.)
            if let Some(c) = clock {
                for n in art.values_mut().filter(|n| n.op == "path" && n.timing.is_none()) {
                    n.timing = Some(c);
                }
            }
            out.extend(art);
        }
        // (Its other art, at no size while it isn't shown.)
        let mut arts = vec![(format!("{id}/{name}"), source, at + 3)];
        if let Some(k) = grips.iter().position(|g| g.0 == b) {
            let of = gripping + PER_GRIP * k;
            arts[0].2 = of;
            arts.push((format!("{id}/{name}/with"), grips[k].1.clone(), of + 2));
        }
        for (name, source, scale) in arts {
            let mut t = node(
                "transform",
                [
                    ("anchor", Param::Vector(pivot.to_vec())),
                    ("position", of(at, 2)),
                    ("rotation", of(at + 2, 1)),
                    ("scale", of(scale, 2)),
                ],
                [("source", source)],
            );
            t.timing = clock;
            out.insert(name.clone(), t);
            shown.push(name);
        }
    }
    let all = format!("{id}/figure");
    let mut over = node("over", [], []);
    match shown.len() {
        0 => over = clear(),
        1 => over = node("opacity", [], [("source", shown[0].clone())]),
        _ => {
            for (k, s) in shown.into_iter().enumerate() {
                over.inputs.insert(format!("in{k}"), s);
            }
        }
    }
    out.insert(all.clone(), over);
    let mut whole = node(
        "transform",
        [
            ("anchor", Param::Vector(vec![0.0, 0.0])),
            ("position", of(0, 2)),
            ("scale", of(2, 2)),
        ],
        [("source", all)],
    );
    whole.timing = clock;
    let Some(window) = n.timing.filter(Timing::has_window) else {
        out.insert(id.to_string(), whole);
        return out;
    };
    // Outside its window a figure shows nothing.
    let (stood, empty) = (format!("{id}/stood"), format!("{id}/empty"));
    out.insert(stood.clone(), whole);
    out.insert(empty.clone(), clear());
    let mut gate = node("mix", [("t", Param::Number(1.0))], [("a", empty), ("b", stood)]);
    gate.timing = Some(window);
    out.insert(id.to_string(), gate);
    out
}
