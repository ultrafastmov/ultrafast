//! What figures have: what one is given on an input that a slot of its rig
//! shows is stuck to the slot's point ([`given`]), who has a thing in a hand
//! has the setting for how that is held (`cup_near`) at 1 for as long, and who
//! wears one has the setting for where (`wears_head`) ([`styles`]). What is
//! held has the setting for how far that turns it (`turned_by`) ([`turned`]).

use super::hands;
use super::places::{Scene, film_time, local};
use super::solve::Turned;
use super::{Kind, Mover, nodes_mut};
use std::collections::{BTreeMap, BTreeSet};
use ultrafast_graph::computed::{Computed, Shared};
use ultrafast_graph::rig::{is_slot, slot_names};
use ultrafast_graph::snap::{Hold, Name, Part, To};
use ultrafast_graph::used::{GRIP, part_of, sided};
use ultrafast_graph::{Component, Document, Ease, Item, Key, Node, NodeId, Param, Timing};

/// Ends the id of a list that sticks what an instance is given to it.
const GIVEN: &str = "/__given";
/// Seconds before a hand has a thing at which it begins to get ready for it,
/// and after it lets go until it is as before.
const READY: f64 = 0.3;
const DONE: f64 = 0.35;
/// Begins the setting of a figure that is 1 while a thing sits on a point of
/// it: `wears_head` while a hat does.
const WEARS: &str = "wears_";
/// The setting of a part that is how far what has it turns it: degrees
/// clockwise in the picture, as it is drawn before it is mirrored. A jug's
/// stream still falls straight down.
const TURNED: &str = "turned_by";

/// Whether any part of `doc` says how it is used, or any figure has a place
/// for it.
pub(crate) fn used_by(doc: &Document) -> bool {
    let slots = |nodes: &BTreeMap<NodeId, Node>| nodes.values().any(|n| n.op == "rig" && n.items.iter().any(is_slot));
    slots(&doc.nodes)
        || doc
            .components
            .values()
            .any(|c| c.tells() || c.params.contains_key(TURNED) || slots(&c.nodes))
        || wearing(doc).next().is_some()
}

/// Whether a node reads how far what has it turns it: each instance of a part
/// is turned on its own.
pub(crate) fn reads_turn(n: &Node) -> bool {
    let mut all = n.params.values().chain(n.items.iter().flat_map(|i| i.params.values()));
    all.any(|p| p.settings().contains(&TURNED))
}

/// The settings figures have for things on them.
fn wearing(doc: &Document) -> impl Iterator<Item = &String> {
    let all = doc.components.values().flat_map(|c| c.params.keys());
    all.filter(|k| k.starts_with(WEARS))
}

/// The settings figures have for things in their hands and on them: what
/// these are isn't known until all that is held is.
pub(crate) fn settings(doc: &Document) -> BTreeSet<String> {
    let words: BTreeSet<&String> = doc.components.values().filter_map(|c| c.held.as_ref()).collect();
    let all = words
        .into_iter()
        .flat_map(|w| ["near", "far"].map(|side| format!("{w}_{side}")));
    let turned = std::iter::once(TURNED.to_string());
    all.chain(turned)
        .filter(|k| doc.components.values().any(|c| c.params.contains_key(k)))
        .chain(wearing(doc).cloned())
        .collect()
}

/// `doc` with what figures are given stuck to them, and those who hold things
/// told how. `later`: the settings that say so ([`settings`]), left alone in
/// the components that have them until now.
pub(crate) fn told(doc: Document, later: &BTreeSet<String>) -> Document {
    let mut scene = Scene::of(doc);
    let lists = given(&scene);
    if !lists.is_empty() {
        let mut d = scene.doc.clone();
        for (g, id, items) in lists {
            let nodes = super::nodes_mut(&mut d, scene.graphs[g].component.as_deref());
            let list = Node {
                op: "snap".into(),
                items,
                ..Default::default()
            };
            nodes.insert(id, list);
        }
        scene = Scene::of(d);
    }
    if later.is_empty() {
        return scene.doc;
    }
    let held = styles(&scene, later);
    // (How far what lines move is turned isn't known yet: see [`turned`].)
    let moved = moved(&scene);
    let mut d = scene.doc;
    for (component, name, value) in held {
        if let Some(c) = d.components.get_mut(&component) {
            c.params.insert(name, value);
        }
    }
    // Now they are known.
    for (name, c) in &mut d.components {
        let mut values = c.params.clone();
        if moved.contains(name) {
            values.remove(TURNED);
        }
        if !later.iter().any(|k| values.contains_key(k)) {
            continue;
        }
        let own = |v: &mut Param| {
            if v.settings().iter().any(|s| later.contains(*s))
                && let Ok(with) = v.with_settings(&values)
            {
                *v = with;
            }
        };
        for n in c.nodes.values_mut() {
            n.params.values_mut().for_each(own);
            n.items.iter_mut().flat_map(|i| i.params.values_mut()).for_each(own);
        }
    }
    d
}

/// Tells the parts lines move how far those turn them.
pub(super) fn turned(d: &mut Document, scene: &Scene, movers: &[Mover]) {
    for m in movers.iter().filter(|m| m.kind == Kind::Drawing) {
        let Some(k) = scene.inside(m.graph, &m.id) else {
            continue;
        };
        let graph = &scene.graphs[k];
        let Some(c) = graph.component.as_ref().and_then(|c| d.components.get_mut(c)) else {
            continue;
        };
        // (Its own copy, when anything in it reads that.)
        if !c.params.contains_key(TURNED) || !c.nodes.values().any(reads_turn) {
            continue;
        }
        let by = |chain: Vec<Timing>| {
            let of = Shared::new(Turned {
                numbers: m.numbers.shared.clone(),
                chain,
            });
            Param::Computed(Computed { of, from: 0, len: 1 })
        };
        let mut values = c.params.clone();
        for (id, n) in &mut c.nodes {
            if !reads_turn(n) {
                continue;
            }
            values.insert(TURNED.into(), by(scene.clock(k, id)));
            let params = n.params.values_mut();
            for v in params.chain(n.items.iter_mut().flat_map(|i| i.params.values_mut())) {
                if v.settings().contains(&TURNED)
                    && let Ok(with) = v.with_settings(&values)
                {
                    *v = with;
                }
            }
        }
        let chain = graph.chain.clone();
        if let Some(n) = nodes_mut(d, scene.graphs[m.graph].component.as_deref()).get_mut(&m.id) {
            n.params.entry(TURNED.into()).or_insert_with(|| by(chain));
        }
    }
}

/// Lists that stick what instances are given to the points of the slots that
/// show it: each with the graph it goes in, and its id there.
fn given(scene: &Scene) -> Vec<(usize, NodeId, Vec<Item>)> {
    let mut out = Vec::new();
    for (g, graph) in scene.graphs.iter().enumerate() {
        let (Some((up, at)), Some(own)) = (&graph.of, &graph.component) else {
            continue;
        };
        let mut items = Vec::new();
        for n in scene.nodes(g).values().filter(|n| n.op == "rig") {
            for i in n.items.iter().filter(|i| is_slot(i)) {
                let Some(port) = i.source.as_ref().and_then(|s| s.strip_prefix('$')) else {
                    continue;
                };
                let Some(thing) = scene.node(*up, at).and_then(|n| n.inputs.get(port)) else {
                    continue;
                };
                // (Said by the film where it goes, it goes there.)
                if is_moved(scene, *up, thing) {
                    continue;
                }
                let part = part_given(scene, *up, thing);
                let points = &scene.doc.components[own].points;
                let names: Vec<&str> = slot_names(i).collect();
                let on = names.iter().find(|n| points.contains_key(**n)).or(names.first());
                let Some(on) = on else { continue };
                let by = part.and_then(|c| names.iter().find_map(|n| c.goes_to(n)));
                let what = match by {
                    Some(by) => format!("{thing}.{by}"),
                    None => thing.clone(),
                };
                let params = [
                    ("what", Param::Text(what)),
                    ("to", Param::Text(format!("{at}.{on}"))),
                    ("size", Param::Bool(true)),
                ];
                items.push(Item {
                    id: Some(port.to_string()),
                    params: params.map(|(k, v)| (k.to_string(), v)).into(),
                    ..Default::default()
                });
            }
        }
        if !items.is_empty() {
            out.push((*up, format!("{at}{GIVEN}"), items));
        }
    }
    out
}

/// Whether a list is one of [`given`].
pub(super) fn is_given(id: &str) -> bool {
    id.ends_with(GIVEN)
}

/// Whether a line of the film moves a thing of graph `g`.
fn is_moved(scene: &Scene, g: usize, thing: &str) -> bool {
    scene.nodes(g).values().filter(|n| n.op == "snap").any(|n| {
        n.items.iter().any(|i| match i.params.get("what") {
            Some(Param::Text(s)) => s == thing || Name::of(s, scene.nodes(g)).is_some_and(|n| n.node == thing),
            _ => false,
        })
    })
}

/// The components of the parts that lines move, whoever's lines they are: the
/// film's, or a figure's that holds one.
fn moved(scene: &Scene) -> BTreeSet<String> {
    let lines = (0..scene.graphs.len()).flat_map(|g| {
        let lists = scene.nodes(g).values().filter(|n| n.op == "snap");
        lists.flat_map(move |n| n.items.iter().map(move |i| (g, i)))
    });
    let of = |(g, i): (usize, &Item)| {
        let Some(Param::Text(what)) = i.params.get("what") else {
            return None;
        };
        let (at, thing) = scene.moved(g, what).ok()?;
        scene.graphs[scene.inside(at, &thing.node)?].component.clone()
    };
    lines.filter_map(of).collect()
}

/// The part that `thing` of graph `g` is: what `g`'s own instance is given,
/// when it is that.
fn part_given<'a>(scene: &'a Scene, g: usize, thing: &str) -> Option<&'a Component> {
    match thing.strip_prefix('$') {
        None => part_of(&scene.doc, scene.nodes(g), thing),
        Some(port) => {
            let (up, id) = scene.graphs[g].of.as_ref()?;
            part_given(scene, *up, scene.node(*up, id)?.inputs.get(port)?)
        }
    }
}

/// What the settings of figures that hold or wear things are: the component
/// of each, the setting, and its value.
fn styles(scene: &Scene, later: &BTreeSet<String>) -> Vec<(String, String, Param)> {
    let mut all: BTreeMap<(String, String), Vec<(f64, f64)>> = BTreeMap::new();
    for g in 0..scene.graphs.len() {
        for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "snap") {
            for hold in Hold::all(id, n).0 {
                let both = [style(scene, g, &hold), worn(scene, g, &hold)];
                for (component, name, span) in both.into_iter().flatten() {
                    if later.contains(&name) && scene.doc.components[&component].params.contains_key(&name) {
                        all.entry((component, name)).or_default().push(span);
                    }
                }
            }
        }
    }
    let kept = |(key, spans)| Some((key, during(spans)?));
    all.into_iter()
        .filter_map(kept)
        .map(|((component, name), value)| (component, name, value))
        .collect()
}

/// The setting a hold gives who holds by it: its component, its name, and from
/// when until when, on that component's clock.
fn style(scene: &Scene, g: usize, hold: &Hold) -> Option<(String, String, (f64, f64))> {
    let To::Named(to) = &hold.to else { return None };
    let (at, thing) = scene.moved(g, &hold.what).ok()?;
    let by_grip = matches!(&thing.part, Part::Point(p) if sided(p).0 == GRIP);
    let word = part_of(&scene.doc, scene.nodes(at), &thing.node)?
        .held
        .as_ref()
        .filter(|_| by_grip)?;
    let (k, on) = scene.find(g, to).ok()?;
    let arm = hands::arm(scene, k, &on.node, &on.part, 0)?;
    let rig = scene.rig(arm.graph, &arm.rig)?;
    let side = if rig.is_far(arm.top) { "far" } else { "near" };
    let (component, span) = on_its_clock(scene, g, hold, arm.graph)?;
    Some((component, format!("{word}_{side}"), span))
}

/// The setting a hold gives who wears a thing by it: one that sits on a point
/// of its by its own point of that name (a hat's `head`).
fn worn(scene: &Scene, g: usize, hold: &Hold) -> Option<(String, String, (f64, f64))> {
    let To::Named(to) = &hold.to else { return None };
    let (k, on) = scene.find(g, to).ok()?;
    let Part::Point(place) = &on.part else { return None };
    let (_, thing) = scene.moved(g, &hold.what).ok()?;
    if !matches!(&thing.part, Part::Point(by) if by == place) {
        return None;
    }
    let (component, span) = on_its_clock(scene, g, hold, scene.inside(k, &on.node)?)?;
    Some((component, format!("{WEARS}{place}"), span))
}

/// The component of graph `own`, and from when until when a hold of graph `g`
/// lasts on its clock.
fn on_its_clock(scene: &Scene, g: usize, hold: &Hold, own: usize) -> Option<(String, (f64, f64))> {
    let component = scene.graphs[own].component.clone()?;
    let (own, list) = (&scene.graphs[own].chain, &scene.graphs[g].chain);
    let there = |t: f64| match t.is_finite() {
        true => local(own, film_time(list, t)),
        false => t,
    };
    Some((component, (there(hold.when.from), there(hold.when.until))))
}

/// 1 during `spans`, and 0 between them; a little before each it is on its
/// way.
fn during(mut spans: Vec<(f64, f64)>) -> Option<Param> {
    spans.retain(|s| s.1 > s.0);
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    // (Spans that meet are one.)
    let mut one: Vec<(f64, f64)> = Vec::new();
    for s in spans {
        match one.last_mut() {
            Some(last) if s.0 <= last.1 + READY + DONE => last.1 = last.1.max(s.1),
            _ => one.push(s),
        }
    }
    if one.is_empty() {
        return None;
    }
    let always = |s: &(f64, f64)| s.0 == f64::NEG_INFINITY && s.1 == f64::INFINITY;
    if one.iter().any(always) {
        return Some(Param::Number(1.0));
    }
    let key = |t: f64, v: f64| Key {
        t,
        v: vec![v],
        ease: Ease::InOutSine,
        ease_in: Ease::Linear,
        cue: None,
    };
    let mut keys = Vec::new();
    for (from, until) in one {
        match from.is_finite() {
            true => keys.extend([key(from - READY, 0.0), key(from, 1.0)]),
            false => keys.push(key(until.min(0.0) - 1.0, 1.0)),
        }
        if until.is_finite() {
            keys.extend([key(until, 1.0), key(until + DONE, 0.0)]);
        }
    }
    Some(Param::keyed(keys))
}
