//! Figures with bones. Each bone of a `rig` becomes one transform over its
//! art, its place worked out for the whole figure once a moment
//! (`ultrafast_graph::rig`), and the figure one more over all of them.

use crate::expand::Expansion;
use crate::looks::{Nodes, clear, node};
use kurbo::{BezPath, PathEl, Point};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use ultrafast_graph::computed::{Motion, Shared};
use ultrafast_graph::rig::{PER_BONE, PER_DRAPE, PER_GRIP, PER_HAND, PER_RAISED, ROOT, Rig, Stands};
use ultrafast_graph::{Computed, Document, Node, NodeId, Param, Timing, names_apart};

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| n.op == "rig")
}

/// Every rig of `doc` as the nodes it stands for.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| n.op == "rig") {
        let (rig, bad) = Rig::of(n);
        let why = bad.into_iter().filter(|w| w.error);
        problems.extend(why.map(|w| (named(id, &w.at), w.why)));
        match rig {
            Some(rig) => d.nodes.extend(nodes(id, n, rig, &doc.nodes)),
            None => {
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
        let clear = |s: &str| ultrafast_geom::parse_hex(s).is_some_and(|c| c[3] <= 0.0);
        if matches!(n.params.get("color"), Some(Param::Text(s)) if clear(s)) {
            n.params.insert(crate::geom::UNSEEN.into(), Param::Bool(true));
        }
        // (Of the same limbs as the art it is a copy of.)
        n.params
            .insert(crate::light::COPY_OF.into(), Param::Text(format!("{under}/")));
    }
    out.insert(name.clone(), n.clone());
    for s in n.inputs.values_mut() {
        *s = cloth(s, under, drape, all, known, out);
    }
    out.insert(name.clone(), n);
    name
}

/// Whether there are hands right under a node, by each node asked: not those
/// that something else puts there.
fn has_hands(id: &str, all: &BTreeMap<NodeId, Node>, known: &mut HashMap<NodeId, bool>) -> bool {
    if let Some(k) = known.get(id) {
        return *k;
    }
    known.insert(id.to_string(), false);
    let Some(n) = all.get(id).filter(|n| n.op != "transform") else {
        return false;
    };
    let mut has = n.op == crate::hand::OP;
    for s in n.inputs.values() {
        has |= has_hands(s, all, known);
    }
    known.insert(id.to_string(), has);
    has
}

/// The art on an arm whose hands are told how that goes.
struct Told<'a> {
    under: String,
    /// What they are told.
    told: Param,
    /// The clock that is on.
    clock: Option<Timing>,
    all: &'a BTreeMap<NodeId, Node>,
}

impl Told<'_> {
    /// A copy of the art under `id` whose hands are: its id.
    fn of(&self, id: &str, known: &mut HashMap<NodeId, bool>, out: &mut Nodes) -> NodeId {
        if !has_hands(id, self.all, known) {
            return id.to_string();
        }
        let name = format!("{}/{id}", self.under);
        if out.contains_key(&name) {
            return name;
        }
        let mut n = self.all[id].clone();
        if n.op == crate::hand::OP && n.timing == self.clock {
            n.params.insert(crate::hand::TOLD.into(), self.told.clone());
            // (Of the same limbs as the hand it is a copy of.)
            let under = Param::Text(format!("{}/", self.under));
            n.params.insert(crate::light::COPY_OF.into(), under);
        }
        out.insert(name.clone(), n.clone());
        for s in n.inputs.values_mut() {
            *s = self.of(s, known, out);
        }
        out.insert(name.clone(), n);
        name
    }
}

/// A number param of `n` at `t`.
fn number(n: &Node, name: &str, t: f64) -> Option<f64> {
    n.params.get(name)?.eval(t)?.first().copied()
}

/// Puts the outlines of what shows under `id` at `t` (not see-through, nor
/// only lines) in `out`, as drawn. None when there is art there that isn't
/// plain paths shown or hidden.
fn drawn(id: &str, all: &BTreeMap<NodeId, Node>, t: f64, out: &mut Vec<BezPath>, depth: usize) -> Option<()> {
    let n = all.get(id).filter(|_| depth < 64)?;
    let shown = number(n, "opacity", t).unwrap_or(1.0) >= 0.5;
    match n.op.as_str() {
        _ if !shown => {}
        "path" => {
            let moved = ["to", "morph", "mix", "kind", "position", "anchor", "scale", "rotation"];
            if moved.iter().any(|k| n.params.contains_key(*k)) {
                return None;
            }
            if number(n, "stroke", t).unwrap_or(0.0) <= 0.0 {
                let Some(Param::Text(d)) = n.params.get("d") else {
                    return None;
                };
                out.push(BezPath::from_svg(d).ok()?);
            }
        }
        "over" | "opacity" => {
            for s in n.inputs.values() {
                drawn(s, all, t, out, depth + 1)?;
            }
        }
        _ => return None,
    }
    Some(())
}

/// How far forward outlines reach at height `y`.
fn reach(paths: &[BezPath], y: f64) -> Option<f64> {
    let mut most: Option<f64> = None;
    let mut cross = |a: Point, b: Point| {
        if (a.y <= y && y < b.y) || (b.y <= y && y < a.y) {
            let x = a.x + (y - a.y) * (b.x - a.x) / (b.y - a.y);
            most = Some(most.map_or(x, |m| m.max(x)));
        }
    };
    for p in paths {
        // (Filled, so each outline closes.)
        let (mut start, mut last) = (Point::ZERO, Point::ZERO);
        kurbo::flatten(p, 0.25, |el| match el {
            PathEl::MoveTo(q) => {
                cross(last, start);
                (start, last) = (q, q);
            }
            PathEl::LineTo(q) => {
                cross(last, q);
                last = q;
            }
            PathEl::ClosePath => {
                cross(last, start);
                last = start;
            }
            _ => {}
        });
        cross(last, start);
    }
    most
}

/// Cloth that would lie over the legs as the figure sits, but whose art
/// leaves the front of the legs bare (a coat's skirts, behind them), hangs
/// as drawn. Art that can't be read here stays a skirt.
fn coats(rig: &mut Rig, all: &BTreeMap<NodeId, Node>) {
    let skirts: Vec<usize> = rig.skirts().collect();
    if skirts.is_empty() {
        return;
    }
    let front = rig.front_of_legs();
    let sources: Vec<Option<NodeId>> = rig.bones().map(|(_, s, _)| s.cloned()).collect();
    for b in skirts {
        let Some(source) = &sources[b] else { continue };
        let mut paths = Vec::new();
        if drawn(source, all, 0.0, &mut paths, 0).is_none() {
            continue;
        }
        let over = front.iter().filter(|f| reach(&paths, f[1]).is_some_and(|x| x >= f[0]));
        if 2 * over.count() < front.len() {
            rig.open_in_front(b);
        }
    }
}

fn nodes(id: &str, n: &Node, mut rig: Rig, all: &BTreeMap<NodeId, Node>) -> Nodes {
    coats(&mut rig, all);
    let names = names_apart(rig.bones().map(|(name, ..)| name));
    let bones: Vec<(String, Option<NodeId>, [f64; 2])> = names
        .into_iter()
        .zip(rig.bones())
        .map(|(name, (_, source, pivot))| (name, source.cloned(), pivot))
        .collect();
    let slots: Vec<bool> = (0..bones.len()).map(|b| rig.is_slot(b)).collect();
    let shows: Vec<bool> = (0..bones.len()).map(|b| rig.shows(b)).collect();
    let draped: Vec<usize> = rig.draped().collect();
    let grips: Vec<(usize, NodeId)> = rig.grips().filter_map(|b| Some((b, rig.with(b)?.clone()))).collect();
    let raised: Vec<usize> = rig.raised().collect();
    let hands: Vec<usize> = rig.loose_hands().collect();
    let on_hand: Vec<Option<usize>> = (0..bones.len())
        .map(|b| hands.iter().position(|h| !slots[b] && rig.is_on(b, *h)))
        .collect();
    let turns = n.params.contains_key("rotation") || rig.lies();
    // (With places for things, where it stands is known without the rest.)
    let apart = (rig.moves() && slots.contains(&true)).then(|| Shared::new(Stands(rig.clone())));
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
    let (mut known, mut known_hands) = (HashMap::new(), HashMap::new());
    let drapes = ROOT + PER_BONE * bones.len();
    let gripping = drapes + PER_DRAPE * draped.len();
    let raising = gripping + PER_GRIP * grips.len();
    let telling = raising + PER_RAISED * raised.len();
    for (b, (name, source, pivot)) in bones.into_iter().enumerate() {
        let Some(mut source) = source.filter(|_| shows[b]) else {
            continue;
        };
        // (What a figure has is drawn in its place, as it is.)
        if slots[b] {
            shown.push(source);
            continue;
        }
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
            arts.push((format!("{id}/{name}/__with"), grips[k].1.clone(), of + 2));
        }
        if let Some(k) = raised.iter().position(|r| *r == b) {
            arts[0].2 = raising + PER_RAISED * k;
        }
        for (name, mut source, scale) in arts {
            if let Some(k) = on_hand[b] {
                let told = Told {
                    under: name.clone(),
                    told: of(telling + PER_HAND * k, PER_HAND),
                    clock,
                    all,
                };
                source = told.of(&source, &mut known_hands, &mut out);
            }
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
    let of: Box<dyn Fn(usize, usize) -> Param> = match apart {
        Some(of) => Box::new(move |from, len| {
            Param::Computed(Computed {
                of: of.clone(),
                from,
                len,
            })
        }),
        None => of,
    };
    let all = format!("{id}/__figure");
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
    if turns {
        whole.params.insert("rotation".into(), of(4, 1));
    }
    whole.timing = clock;
    let Some(window) = n.timing.filter(Timing::has_window) else {
        out.insert(id.to_string(), whole);
        return out;
    };
    // Outside its window a figure shows nothing.
    let (stood, empty) = (format!("{id}/__stood"), format!("{id}/__empty"));
    out.insert(stood.clone(), whole);
    out.insert(empty.clone(), clear());
    let mut gate = node("mix", [("t", Param::Number(1.0))], [("a", empty), ("b", stood)]);
    gate.timing = Some(window);
    out.insert(id.to_string(), gate);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value as Json, json};

    /// What a rig of these bones draws, in order (nothing reads itself).
    fn drawn(bones: Json) -> Vec<NodeId> {
        let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 4},
            "output": "o", "nodes": {"a": {"op": "solid"}, "b": {"op": "solid"}, "c": {"op": "solid"},
                "o": {"op": "rig", "items": bones, "timing": {"in": 1, "out": 2}}}});
        let (d, problems) = expand(&Document::from_json(&text.to_string()).unwrap());
        assert!(problems.is_empty(), "{problems:?}");
        d.reachable_topo_order().unwrap()
    }

    #[test]
    fn a_bone_may_have_any_name() {
        // (The first three were names of the figure's own nodes.)
        for name in ["figure", "stood", "empty", "with", "__figure", "__stood", "__empty"] {
            let order = drawn(json!([{"id": "body", "pivot": [0, 0], "source": "a"},
                {"id": name, "parent": "body", "pivot": [0, -10], "source": "b", "with": "c"}]));
            for art in ["a", "b", "c", "o/body", "o/__figure", "o/__stood", "o/__empty"] {
                assert!(order.iter().any(|n| n == art), "{name}: {art} is not in {order:?}");
            }
        }
    }

    #[test]
    fn an_arm_drawn_again_has_a_size_only_while_it_is_up() {
        let scale = |turn: f64| {
            let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 4},
                "output": "o", "nodes": {"a": {"op": "solid"}, "b": {"op": "solid"}, "c": {"op": "solid"},
                    "o": {"op": "rig", "params": {"turn_arm": turn}, "items": [
                        {"id": "body", "pivot": [0, 0], "source": "a"},
                        {"id": "arm", "parent": "body", "pivot": [0, -50], "tip": [0, -30], "source": "b"},
                        {"id": "head", "parent": "body", "pivot": [0, -60], "source": "a"},
                        {"id": "over", "parent": "arm", "pivot": [0, -50], "source": "b", "raised": "arm"},
                        {"id": "hand", "parent": "arm", "pivot": [0, -30], "source": "b", "with": "c"}]}}});
            let (d, problems) = expand(&Document::from_json(&text.to_string()).unwrap());
            assert!(problems.is_empty(), "{problems:?}");
            let of = |id: &str| d.nodes[id].params["scale"].eval(0.0).unwrap();
            assert_eq!(
                [of("o/arm"), of("o/hand"), of("o/hand/__with")],
                [vec![1.0; 2], vec![1.0; 2], vec![0.0; 2]]
            );
            of("o/over")
        };
        assert_eq!([scale(-60.0), scale(-130.0)], [vec![0.0; 2], vec![1.0; 2]]);
    }

    #[test]
    fn a_hand_on_a_loose_wrist_is_told_how_its_arm_goes() {
        // Its hand is in a group, and has a thing beside it that is no hand.
        let of = |params: Json, by: &str| {
            let under = if by == "over" {
                json!({"a": "h", "b": "ring"})
            } else {
                json!({"source": "h"})
            };
            let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 4},
                "output": "o", "nodes": {"a": {"op": "solid"}, "ring": {"op": "solid"},
                    "h": {"op": "hand", "params": {"position": [0, -90], "yaw": 90, "limb": "arm"}},
                    "g": {"op": by, "inputs": under},
                    "o": {"op": "rig", "params": params, "items": [
                        {"id": "body", "pivot": [0, 0], "source": "a"},
                        {"id": "arm", "parent": "body", "pivot": [0, -150], "arm": "near", "source": "a"},
                        {"id": "fore", "parent": "arm", "pivot": [0, -120], "tip": [0, -90], "source": "a"},
                        {"id": "hand", "parent": "fore", "pivot": [0, -90], "tip": [0, -80], "source": "g"},
                        {"id": "thumb", "parent": "hand", "pivot": [0, -90], "source": "h"},
                        {"id": "kept", "parent": "fore", "pivot": [0, -90], "source": "g"}]}}});
            let (d, problems) = expand(&Document::from_json(&text.to_string()).unwrap());
            assert!(problems.is_empty(), "{problems:?}");
            d
        };
        let up = json!({"keys": [[0.5, 0], [1, -40]]});
        let d = of(json!({"wrist_near": 1, "turn_arm": &up}), "over");
        let drawn = d.reachable_topo_order().unwrap();
        let is = |id: &str| drawn.iter().any(|n| n == id);
        // What is on the hand is a copy that is told; its other art is as it was.
        assert!(
            is("o/hand/g") && is("o/hand/h") && is("o/thumb/h") && is("ring"),
            "{drawn:?}"
        );
        assert!(!is("o/hand/ring") && !is("o/hand/a") && is("g") && is("h"), "{drawn:?}");
        // How its forearm goes on, and how far it is behind: at rest, and on its way.
        let told = |t: f64| d.nodes["o/hand/h"].params[crate::hand::TOLD].eval(t).unwrap();
        let (rest, goes) = (told(0.2), told(0.7));
        assert!(
            (0..4).all(|k| (rest[k] - [0.0, 1.0, 0.0, 0.0][k]).abs() < 1e-9),
            "{rest:?}"
        );
        assert!(goes[0] < -5.0 && goes[2].hypot(goes[3]) > 0.05, "{goes:?}");
        assert!(!d.nodes["h"].params.contains_key(crate::hand::TOLD));
        // (Of the limbs it was of.)
        let copy_of = &d.nodes["o/hand/h"].params[crate::light::COPY_OF];
        assert_eq!(copy_of, &Param::Text("o/hand/".into()));
        // Not without the setting, nor one that something else has turned.
        let still = [
            of(json!({"turn_arm": &up}), "over"),
            of(json!({"wrist_far": 1, "turn_arm": &up}), "over"),
            of(json!({"wrist_near": 1, "turn_arm": &up}), "transform"),
        ];
        for d in still {
            assert!(!d.nodes.contains_key("o/hand/h"), "{:?}", d.nodes.keys());
        }
    }

    #[test]
    fn a_slot_shows_what_is_in_it_among_the_bones() {
        let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 4},
            "output": "o", "nodes": {"a": {"op": "solid"}, "b": {"op": "solid"}, "cup": {"op": "solid"},
                "o": {"op": "rig", "items": [
                    {"id": "body", "pivot": [0, 0], "source": "a"},
                    {"id": "in_hand", "slot": "grip hand", "source": "cup"},
                    {"id": "on_back", "slot": "back"},
                    {"id": "hand", "parent": "body", "pivot": [0, -10], "source": "b"}]}}});
        let (d, problems) = expand(&Document::from_json(&text.to_string()).unwrap());
        assert!(problems.is_empty(), "{problems:?}");
        let figure = &d.nodes["o/__figure"];
        let drawn: Vec<&str> = figure.inputs.values().map(String::as_str).collect();
        assert_eq!(drawn, ["o/body", "cup", "o/hand"]);
    }

    #[test]
    fn a_figure_may_be_drawn_in_two_layers() {
        let of = |layer: Json| {
            let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 4},
                "output": "o", "nodes": {"a": {"op": "solid"}, "cup": {"op": "solid"}, "ring": {"op": "solid"},
                    "o": {"op": "rig", "params": {"layer": layer}, "items": [
                        {"id": "arm_far", "parent": "body", "pivot": [0, -50], "tip": [0, -30], "arm": "far", "source": "a"},
                        {"id": "body", "pivot": [0, 0], "source": "a"},
                        {"id": "on_lap", "slot": "lap", "source": "ring"},
                        {"id": "in_near", "slot": "hand_near pen_near", "source": "cup"},
                        {"id": "hand_near", "parent": "fore_near", "pivot": [0, -10], "source": "a"},
                        {"id": "arm_near", "parent": "body", "pivot": [0, -50], "tip": [0, -30], "arm": "near", "source": "a"},
                        {"id": "fore_near", "parent": "arm_near", "pivot": [0, -30], "tip": [0, -10], "source": "a"},
                        {"id": "on_wrist", "slot": "wrist_near", "source": "ring"}]}}});
            let (d, problems) = expand(&Document::from_json(&text.to_string()).unwrap());
            let drawn = |f: &Node| {
                f.inputs
                    .values()
                    .map(|s| s.rsplit('/').next().unwrap().to_string())
                    .collect()
            };
            let shown: Vec<String> = d.nodes.get("o/__figure").map(drawn).unwrap_or_default();
            (shown.join(" "), problems.len())
        };
        let (behind, arm) = ("arm_far body ring", "cup hand_near arm_near fore_near ring");
        let all = "arm_far body ring cup hand_near arm_near fore_near ring";
        assert_eq!(of(json!(0)), (all.to_string(), 0));
        assert_eq!(of(json!(1)), (behind.to_string(), 0));
        assert_eq!(of(json!(2)), (arm.to_string(), 0));
        assert_eq!(of(json!({"keys": [[0, 0], [1, 2]]})).1, 1);
    }

    #[test]
    fn bones_of_one_name_are_all_drawn() {
        let order = drawn(json!([{"id": "body", "pivot": [0, 0], "source": "a"},
            {"id": "arm", "parent": "body", "pivot": [0, -10], "source": "b"},
            {"id": "arm", "parent": "body", "pivot": [4, -10], "source": "c"}]));
        for art in ["a", "b", "c", "o/arm", "o/arm~2"] {
            assert!(order.iter().any(|n| n == art), "{art} is not in {order:?}");
        }
    }
}
