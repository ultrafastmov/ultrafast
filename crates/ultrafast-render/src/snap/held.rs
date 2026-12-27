//! What figures have: what one is given on an input that a slot of its rig
//! shows is stuck to the slot's point ([`given`]), who has a thing in a hand
//! has the setting for how that is held (`cup_near`) at 1 for as long, and who
//! wears one has the setting for where (`wears_head`) ([`styles`]). What is
//! held has settings for that (`in_hand`), and for how far that turns it
//! (`turned_by`), whether it is seen mirrored (`mirrored`), and when it is flat
//! how it is turned to who has it (`side`) ([`turned`]).

use super::hands;
use super::places::{Scene, Spot, When, film_time, local};
use super::size::{self, SCALED, Sizes};
use super::solve::{Hangs, Turned};
use super::{Kind, Mover, nodes_mut};
use crate::specialize::{of_one, waiting};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use ultrafast_graph::computed::{Computed, Shared};
use ultrafast_graph::rig::{HANGS, bringings, is_slot, slot_names};
use ultrafast_graph::snap::{EARLY, Hold, Name, Part, To};
use ultrafast_graph::used::{self, FOOT, GRIP, GRIP_FAR, part_of, placed, sided};
use ultrafast_graph::{Component, Document, Ease, Item, Key, Node, NodeId, Param, Timing};

/// Ends the id of a list that sticks what an instance is given to it.
const GIVEN: &str = "/__given";
/// Seconds before a hand has a thing at which it begins to get ready for it; for
/// how long it is still closed once it has let go; and from then until it is as
/// before.
const READY: f64 = 0.3;
const STAYS: f64 = 0.12;
const DONE: f64 = 0.35;
/// What a figure calls the place of what it has in its hand.
const PALM: [&str; 2] = ["hand", GRIP];
/// Begins the setting of a figure that is 1 while a thing sits on a point of
/// it: `wears_head` while a hat does.
const WEARS: &str = "wears_";
/// The point of a thing that sits in who wears it and covers nothing of them:
/// a comb in the hair.
const IN_HAIR: &str = "hair";
/// The settings of a figure that are how a hand is that touches something.
const TOUCHES: [&str; 6] = [
    "point_near",
    "point_far",
    "fist_near",
    "fist_far",
    "flat_near",
    "flat_far",
];
/// Those that are 1 while its near and its far hand have anything, whatever that
/// is and however they have it.
const HAS: [&str; 2] = ["has_near", "has_far"];
/// The setting of a part that is how far what has it turns it: degrees
/// clockwise in the picture, as it is drawn before it is mirrored, by that or by
/// its own setting `flip`. A jug's stream still falls straight down.
const TURNED: &str = "turned_by";
/// The setting of a part that is 1 while what has it shows it mirrored, as a
/// figure does that faces the other way: letters on it are turned back.
const MIRRORED: &str = "mirrored";
/// The setting of a page or a shield that is how it is turned: 0 it is drawn
/// flat, 1 as one sees it who stands beside its reader, 2 from behind it.
const SIDE: &str = "side";
/// The setting of a part that is 1 while a hand has it by its grip, and on its
/// way there a little before and after, as the hand's own are: the handle of a
/// bucket goes up.
const IN_HAND: &str = "in_hand";
/// These, as [`Turned`] has them.
const TOLD: [&str; 3] = [TURNED, MIRRORED, SIDE];

/// The settings a part is told by what has it, but for those its instance `n`
/// gives itself.
fn told_of(c: &Component, n: Option<&Node>) -> Vec<&'static str> {
    let flat = || c.held.as_deref().is_some_and(|h| used::side(h, false, None).is_some());
    let own = |k: &&str| c.params.contains_key(*k) && !n.is_some_and(|n| n.params.contains_key(*k));
    TOLD.into_iter().filter(|k| own(k) && (*k != SIDE || flat())).collect()
}

/// Whether a part is told when a hand has it.
fn knows_hands(c: &Component) -> bool {
    c.held.is_some() && c.params.contains_key(IN_HAND)
}

/// Whether a value reads one of the settings `told`.
fn reads(p: &Param, told: &[&str]) -> bool {
    p.settings().iter().any(|s| told.contains(s))
}

/// Whether a node does.
fn reads_told(n: &Node, told: &[&str]) -> bool {
    let mut all = n.params.values().chain(n.items.iter().flat_map(|i| i.params.values()));
    all.any(|p| reads(p, told))
}

/// Whether any part of `doc` says how it is used, or any figure has a place
/// for it.
pub(crate) fn used_by(doc: &Document) -> bool {
    let slots = |nodes: &BTreeMap<NodeId, Node>| nodes.values().any(|n| n.op == "rig" && n.items.iter().any(is_slot));
    slots(&doc.nodes)
        || doc
            .components
            .values()
            .any(|c| c.tells() || !told_of(c, None).is_empty() || slots(&c.nodes))
        || wearing(doc).next().is_some()
}

/// Whether a node of `doc` gives a figure something for one of its places.
pub(super) fn gives(doc: &Document, n: &Node) -> bool {
    let Some(c) = doc.components.get(&n.op) else {
        return false;
    };
    let slots = c.nodes.values().filter(|r| r.op == "rig").flat_map(|r| &r.items);
    let mut ports = slots
        .filter(|i| is_slot(i))
        .filter_map(|i| i.source.as_ref()?.strip_prefix('$'));
    ports.any(|p| n.inputs.contains_key(p))
}

/// Whether a node reads how what has it turns or mirrors it, or how large it
/// is seen, of the settings `later` that are told: each instance of a part is
/// told on its own.
pub(crate) fn reads_turn(n: &Node, later: &BTreeSet<String>) -> bool {
    let told = TOLD.into_iter().chain([SCALED, IN_HAND]);
    let told: Vec<&str> = told.filter(|k| later.contains(*k)).collect();
    !told.is_empty() && reads_told(n, &told)
}

/// The settings figures have for things on them.
fn wearing(doc: &Document) -> impl Iterator<Item = &String> {
    let all = doc.components.values().flat_map(|c| c.params.keys());
    all.filter(|k| k.starts_with(WEARS))
}

/// The settings figures have for things in their hands and on them, and parts
/// for how large they are seen: what these are isn't known until all that is
/// held is, and what is over them.
pub(crate) fn settings(doc: &Document) -> BTreeSet<String> {
    let words: BTreeSet<&String> = doc.components.values().filter_map(|c| c.held.as_ref()).collect();
    let sides = |held| {
        ["near", "far"]
            .into_iter()
            .flat_map(move |side| used::places(held, side))
    };
    let all = words.into_iter().flat_map(|held| sides(held));
    let told = doc.components.values().flat_map(|c| told_of(c, None));
    let nodes = || {
        doc.nodes
            .values()
            .chain(doc.components.values().flat_map(|c| c.nodes.values()))
    };
    let touch = |i: &Item| matches!(i.params.get("do"), Some(Param::Text(s)) if s == "touch");
    let touch = nodes().any(|n| n.items.iter().any(touch)).then_some(TOUCHES);
    all.chain(touch.into_iter().flatten().chain(HAS).map(String::from))
        .filter(|k| doc.components.values().any(|c| c.params.contains_key(k)))
        .chain(told.map(String::from))
        .chain(doc.components.values().any(knows_hands).then(|| IN_HAND.to_string()))
        .chain(wearing(doc).cloned())
        .chain(size::used_by(doc).then(|| SCALED.to_string()))
        .collect()
}

/// `doc` with what figures are given stuck to them, those who hold things told
/// how, and parts how large they are seen. `later`: the settings that say so
/// ([`settings`]), left alone in the components that have them until now.
pub(crate) fn told(doc: Document, later: &BTreeSet<String>, sizes: &Sizes) -> Document {
    let mut scene = Scene::of(doc);
    let (lists, spare) = given(&scene);
    if !lists.is_empty() || !spare.is_empty() {
        let mut d = scene.doc.clone();
        for (g, rig, k) in spare {
            let nodes = super::nodes_mut(&mut d, scene.graphs[g].component.as_deref());
            if let Some(i) = nodes.get_mut(&rig).and_then(|n| n.items.get_mut(k)) {
                i.source = None;
            }
        }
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
    // The copies, by what each is in and its instance there, what is around one
    // before it, and what of that waits for what is known only now.
    let copies = scene.graphs.iter().filter_map(|g| {
        let (up, at) = g.of.as_ref()?;
        let own = g.component.clone().filter(|c| of_one(c))?;
        let waits = scene.node(*up, at).map(|n| waiting(&n.params).cloned().collect());
        Some((
            (own, g.chain.clone()),
            scene.graphs[*up].component.clone(),
            at.clone(),
            waits.unwrap_or_default(),
        ))
    });
    type Copy = ((String, Vec<Timing>), Option<String>, NodeId, Vec<String>);
    let copies: Vec<Copy> = copies.collect();
    let mut d = scene.doc;
    for (component, name, value) in held {
        if let Some(c) = d.components.get_mut(&component) {
            c.params.insert(name, value);
        }
    }
    // Now they are known: in the copy each instance has, those around a part
    // before the part. (A formula that reads one that isn't yet has its others
    // already: one may be the name of a place.)
    for ((own, clock), up, at, waits) in copies {
        let given = nodes_mut(&mut d, up.as_deref()).get(&at).map(|n| n.params.clone());
        let Some((c, given)) = d.components.get_mut(&own).zip(given) else {
            continue;
        };
        let mut values = c.params.clone();
        for k in &waits {
            match given.get(k).filter(|v| v.settings().is_empty()) {
                Some(v) => values.insert(k.clone(), v.clone()),
                None => values.remove(k),
            };
        }
        let told = moved.get(&own).filter(|told| !told.is_empty());
        if let Some(told) = told {
            values.retain(|k, _| !told.contains(&k.as_str()));
        }
        if told.is_none() && waits.is_empty() && !later.iter().any(|k| values.contains_key(k)) {
            continue;
        }
        let own_size = values.remove(SCALED);
        if !sizes.tell(&own, c, &values, &clock) {
            values.extend(own_size.map(|v| (SCALED.to_string(), v)));
        }
        let with = |v: &mut Param| {
            let reads = |s: &&str| later.contains(*s) || waits.iter().any(|w| w == s);
            if v.settings().iter().any(reads)
                && let Ok(with) = v.with_some(&values)
            {
                *v = with;
            }
        };
        for n in c.nodes.values_mut() {
            n.params.values_mut().for_each(with);
            n.items.iter_mut().flat_map(|i| i.params.values_mut()).for_each(with);
        }
    }
    d
}

/// Tells the parts lines move how far those turn them, and whether they are
/// mirrored there.
pub(super) fn turned(d: &mut Document, scene: &Scene, movers: &[Mover]) {
    for m in movers.iter().filter(|m| m.kind == Kind::Drawing) {
        let Some((id, k)) = instance(scene, m.graph, &m.id) else {
            continue;
        };
        let graph = &scene.graphs[k];
        let Some(c) = graph.component.as_ref().and_then(|c| d.components.get_mut(c)) else {
            continue;
        };
        // (Its own copy, when anything in it reads that.)
        let own = told_of(c, scene.node(m.graph, id));
        if own.is_empty() || !c.nodes.values().any(|n| reads_told(n, &own)) {
            continue;
        }
        let by = |chain: Vec<Timing>| {
            let of = Shared::new(Turned {
                cell: m.numbers.cell.clone(),
                chain,
                flipped: hands::mirrored(scene, m.graph, id),
            });
            let told = (0..).zip(TOLD).filter(|(_, k)| own.contains(k));
            let told = told.map(|(from, k)| {
                let of = of.clone();
                (k.to_string(), Param::Computed(Computed { of, from, len: 1 }))
            });
            told.collect::<Vec<_>>()
        };
        let mut values = c.params.clone();
        if let Some(n) = scene.node(m.graph, id) {
            waiting(&n.params).for_each(|k| drop(values.remove(k)));
        }
        for (inner, n) in &mut c.nodes {
            if !reads_told(n, &own) {
                continue;
            }
            values.extend(by(scene.clock(k, inner)));
            let params = n.params.values_mut();
            for v in params.chain(n.items.iter_mut().flat_map(|i| i.params.values_mut())) {
                if reads(v, &own)
                    && let Ok(with) = v.with_some(&values)
                {
                    *v = with;
                }
            }
        }
        let chain = graph.chain.clone();
        if let Some(n) = nodes_mut(d, scene.graphs[m.graph].component.as_deref()).get_mut(id) {
            for (key, v) in by(chain) {
                n.params.entry(key).or_insert(v);
            }
        }
    }
}

/// Tells figures how far below their hands what hangs from those ends.
pub(super) fn hang(d: &mut Document, scene: &Scene, movers: &[Mover]) {
    let mut all: Vec<Hangs> = Vec::new();
    for m in movers.iter().filter(|m| m.kind == Kind::Drawing) {
        let part = part_of(&scene.doc, scene.nodes(m.graph), &m.id);
        // (A stick, when it says where it ends: it slips no further.)
        let hangs = |c: &&Component| {
            let has = |p: &str| c.points.contains_key(p);
            let so = |w: &str| used::hangs(w) || used::walks(w) || used::stands(w) && has(used::END);
            has(FOOT) && c.held.as_deref().is_some_and(so)
        };
        if part.filter(hangs).is_none() {
            continue;
        }
        for l in &m.lines {
            let grip = matches!(&l.part, Part::Point(p) if sided(p).0 == GRIP);
            let To::Named(to) = &l.hold.to else { continue };
            let on = scene.find(l.graph, to).ok().filter(|_| grip);
            let Some(arm) = on.and_then(|(g, on)| hands::arm(scene, g, &on.node, &on.part, 0)) else {
                continue;
            };
            let cell = &m.numbers.cell;
            let arm = (arm.graph, arm.rig, arm.top);
            match all.iter_mut().find(|h| h.arm == arm) {
                Some(h) if h.things.iter().any(|c| Arc::ptr_eq(c, cell)) => {}
                Some(h) => h.things.push(cell.clone()),
                None => all.push(Hangs {
                    things: vec![cell.clone()],
                    chain: scene.clock(arm.0, &arm.1),
                    arm,
                }),
            }
        }
    }
    for h in all {
        let (g, id, top) = h.arm.clone();
        let Some(rig) = scene.rig(g, &id) else { continue };
        if let Some(n) = nodes_mut(d, scene.graphs[g].component.as_deref()).get_mut(&id) {
            let of = Shared::new(h);
            let long = Param::Computed(Computed { of, from: 0, len: 4 });
            n.params.insert(format!("{HANGS}{}", rig.name(top)), long);
        }
    }
}

/// The instance whose picture a node of graph `g` is, however it is placed,
/// and the graph in it.
fn instance<'a>(scene: &'a Scene, g: usize, id: &'a NodeId) -> Option<(&'a NodeId, usize)> {
    let mut at = id;
    for _ in 0..=scene.nodes(g).len() {
        if let Some(k) = scene.inside(g, at) {
            return Some((at, k));
        }
        at = placed(scene.node(g, at)?)?;
    }
    None
}

/// A list for a graph, by its id there.
type List = (usize, NodeId, Vec<Item>);
/// A slot of a rig: the graph, the rig, and the item.
type SlotOf = (usize, NodeId, usize);

/// Lists that stick what instances are given to the points of the slots that
/// show it, and the other slots that would show the same.
fn given(scene: &Scene) -> (Vec<List>, Vec<SlotOf>) {
    let (mut out, mut spare) = (Vec::new(), Vec::new());
    for (g, graph) in scene.graphs.iter().enumerate() {
        let (Some((up, at)), Some(own)) = (&graph.of, &graph.component) else {
            continue;
        };
        let points = &scene.doc.components[own].points;
        let there = |port: &str| scene.node(*up, at).and_then(|n| n.inputs.get(port));
        let mut items: Vec<Item> = Vec::new();
        for (rig, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "rig") {
            // What each input's things may be stuck to, in the order drawn.
            let mut ports: Vec<(&str, Vec<&str>)> = Vec::new();
            for i in n.items.iter().filter(|i| is_slot(i)) {
                let Some(port) = i.source.as_ref().and_then(|s| s.strip_prefix('$')) else {
                    continue;
                };
                match ports.iter_mut().find(|(p, _)| *p == port) {
                    Some((_, names)) => names.extend(slot_names(i)),
                    None => ports.push((port, slot_names(i).collect())),
                }
            }
            for (port, names) in ports {
                let Some(thing) = there(port) else { continue };
                let part = part_given(scene, *up, thing);
                let has = |n: &&&str| points.contains_key(**n);
                // (Its own place there, when there is one for how it is held.)
                let held = part.and_then(|c| c.held.as_deref());
                let so = |word: &str| names.iter().filter(|n| sided(n).0 == word).find(has);
                let kept = held.and_then(|held| used::words(held).find_map(so));
                // (And its hand, wherever among the bones that is drawn, before the
                // places of things held in other ways.)
                let hand = || (names.iter()).filter(|n| PALM.contains(&sided(n).0)).find(has);
                let first = || names.iter().find(has).or(names.first());
                let on = kept.or_else(hand).or_else(first);
                let Some(on) = on else { continue };
                // (Said by the film where it goes, it goes there.)
                let moved = is_moved(scene, *up, thing);
                let told = |n: &&&str| moved && sticks(scene, *up, thing, &format!("{at}.{n}"));
                let on = names.iter().find(told).unwrap_or(on);
                // It is drawn once, among what is drawn where it is.
                let shows = |i: &Item| is_slot(i) && i.source.as_ref().and_then(|s| s.strip_prefix('$')) == Some(port);
                let slots: Vec<usize> = (0..n.items.len()).filter(|k| shows(&n.items[*k])).collect();
                let its = (slots.iter()).find(|k| slot_names(&n.items[**k]).any(|s| s == *on));
                let others = slots.iter().filter(|k| Some(*k) != its.or(slots.first()));
                spare.extend(others.map(|k| (g, rig.clone(), *k)));
                if moved {
                    continue;
                }
                // By its point for that place, else for another where it has one: a mask
                // with a `nose` goes to the nose. What has none for a head stands on it.
                let mut places = std::iter::once(on).chain(names.iter().filter(has));
                let named = places.find_map(|n| Some((n, part?.goes_to(n)?)));
                let on_top = || names.iter().find(|n| **n == "top" && part.is_some() && has(n));
                let (on, by) = match named {
                    Some((on, by)) => (on, Some(by)),
                    None => (on_top().unwrap_or(on), None),
                };
                let what = match by {
                    Some(by) => format!("{thing}.{by}"),
                    None => thing.clone(),
                };
                let line = |id: String, what: String, to: String, size: bool| Item {
                    id: Some(id),
                    params: [("what", what), ("to", to)]
                        .map(|(k, v)| (k.to_string(), Param::Text(v)))
                        .into_iter()
                        .chain(size.then(|| ("size".to_string(), Param::Bool(true))))
                        .collect(),
                    ..Default::default()
                };
                items.push(line(port.to_string(), what, format!("{at}.{on}"), true));
                // What takes two hands is in both, when the other has nothing.
                let both = held.is_some() && part.is_some_and(|c| c.points.contains_key(GRIP_FAR));
                let near = sided(on).1 == Some("near");
                let other = points
                    .keys()
                    .find(|p| p.as_str() == "hand_far" || p.as_str() == "grip_far");
                let busy = |far: &str| {
                    let slots = n.items.iter().filter(|i| is_slot(i) && slot_names(i).any(|n| n == far));
                    let ports = slots.filter_map(|i| i.source.as_ref()?.strip_prefix('$'));
                    let mut ports = ports.filter(|p| there(p).is_some());
                    ports.next().is_some() || is_moved(scene, *up, &format!("{at}.{far}"))
                };
                if let Some(far) = other.filter(|far| both && near && !busy(far)) {
                    let to = format!("{thing}.{GRIP_FAR}");
                    items.push(line(format!("{port}, far"), format!("{at}.{far}"), to, false));
                }
            }
        }
        if !items.is_empty() {
            out.push((*up, format!("{at}{GIVEN}"), items));
        }
    }
    (out, spare)
}

/// Whether a list is one of [`given`].
pub(super) fn is_given(id: &str) -> bool {
    id.ends_with(GIVEN)
}

/// The lines of the film that move a thing of graph `g`.
fn moving<'a>(scene: &'a Scene, g: usize, thing: &'a str) -> impl Iterator<Item = &'a Item> {
    let lists = scene.nodes(g).values().filter(|n| n.op == "snap");
    lists
        .flat_map(|n| &n.items)
        .filter(move |i| match i.params.get("what") {
            Some(Param::Text(s)) => s == thing || Name::of(s, scene.nodes(g)).is_some_and(|n| n.node == thing),
            _ => false,
        })
}

/// Whether a line of the film moves a thing of graph `g`.
fn is_moved(scene: &Scene, g: usize, thing: &str) -> bool {
    moving(scene, g, thing).next().is_some()
}

/// Whether one sticks it to a point, by the name of that.
fn sticks(scene: &Scene, g: usize, thing: &str, to: &str) -> bool {
    moving(scene, g, thing).any(|i| matches!(i.params.get("to"), Some(Param::Text(s)) if s.replace('#', ".") == to))
}

/// The components of the parts that lines move, whoever's lines they are (the
/// film's, or a figure's that holds one), and what each is told.
fn moved(scene: &Scene) -> BTreeMap<String, Vec<&'static str>> {
    let lines = (0..scene.graphs.len()).flat_map(|g| {
        let lists = scene.nodes(g).values().filter(|n| n.op == "snap");
        lists.flat_map(move |n| n.items.iter().map(move |i| (g, i)))
    });
    let of = |(g, i): (usize, &Item)| {
        let Some(Param::Text(what)) = i.params.get("what") else {
            return None;
        };
        let (at, thing) = scene.moved(g, what).ok()?;
        let (id, k) = instance(scene, at, &thing.node)?;
        let name = scene.graphs[k].component.clone()?;
        let told = told_of(&scene.doc.components[&name], scene.node(at, id));
        Some((name, told))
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

/// What the settings of figures that hold or wear things are, and those of the
/// things they hold: the component of each, the setting, and its value.
fn styles(scene: &Scene, later: &BTreeSet<String>) -> Vec<(String, String, Param)> {
    let mut all: BTreeMap<(String, String), Vec<(f64, f64)>> = BTreeMap::new();
    for g in 0..scene.graphs.len() {
        for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "snap") {
            let lines = Hold::all(id, n).0;
            for hold in &lines {
                let in_hand = [
                    style(scene, g, hold).or_else(|| anyhow(scene, g, hold)),
                    second(scene, g, hold),
                    had(scene, g, hold),
                ];
                // (A hand is still round what it leaves somewhere.)
                let still = |(component, names, (from, until)): Given| {
                    let stays = if flies(scene, g, hold, &lines) { 0.0 } else { STAYS };
                    (component, names, (from, until + stays))
                };
                let told = in_hand.into_iter().flatten().map(still);
                for (component, names, span) in told.chain(worn(scene, g, hold)) {
                    let has = |k: &String| later.contains(k) && scene.doc.components[&component].params.contains_key(k);
                    for name in names.into_iter().filter(has) {
                        all.entry((component.clone(), name)).or_default().push(span);
                    }
                }
            }
        }
    }
    // (A hand that touches something points at it, takes hold of it or lies on it.)
    for g in 0..scene.graphs.len() {
        let Some(component) = &scene.graphs[g].component else {
            continue;
        };
        for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "rig") {
            let (own, chain) = (scene.clock(g, id), &scene.graphs[g].chain);
            let there = |t: f64| {
                if t.is_finite() {
                    local(chain, film_time(&own, t))
                } else {
                    t
                }
            };
            for b in bringings(n).iter().filter(|b| b.touches) {
                let side = ["near", "far"][b.side];
                let name = format!("{}_{side}", used::touches(&b.to, b.by.as_deref()));
                if later.contains(&name) && scene.doc.components[component].params.contains_key(&name) {
                    let span = (there(b.at), there(b.until));
                    all.entry((component.clone(), name)).or_default().push(span);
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

/// Whether what a hold has, or the hand by it, is on its way somewhere as soon as
/// that lets it go, by one of `lines`: it is thrown, and the hand open.
fn flies(scene: &Scene, g: usize, hold: &Hold, lines: &[Hold]) -> bool {
    let at_once = |o: &&Hold| {
        let (until, before) = (hold.when.until, o.when.before.unwrap_or(0.0));
        before > 0.0 && o.when.from > until && o.when.from - before <= until + EARLY
    };
    let mut next = lines.iter().filter(at_once).peekable();
    if next.peek().is_none() {
        return false;
    }
    let what = |h: &Hold| scene.moved(g, &h.what).ok();
    let is_hand = |(k, n): &(usize, Name)| hands::arm(scene, *k, &n.node, &n.part, 0).is_some();
    let thing = match (what(hold), &hold.to) {
        (Some(hand), To::Named(to)) if is_hand(&hand) => scene.find(g, to).ok(),
        (what, _) => what,
    };
    let Some((at, thing)) = thing else { return false };
    next.any(|o| what(o).is_some_and(|(k, n)| (k, n.node) == (at, thing.node.clone())))
}

/// How a hand closes on a thing it takes by its grip, and opens as it lets go: the
/// setting of its figure that says so, on the clock of that, and when it has it.
pub(crate) struct Closes {
    much: Spot,
    from: f64,
    until: f64,
}

impl Closes {
    /// The hand of `arm`, by a hold of graph `g` of what is `held` so. None when
    /// its figure has no such setting, or the film says itself what that is.
    pub(super) fn of(scene: &Scene, g: usize, hold: &Hold, arm: &hands::Arm, held: &str) -> Option<Closes> {
        let far = scene.rig(arm.graph, &arm.rig)?.is_far(arm.top);
        let (component, (from, until)) = on_its_clock(scene, g, hold, arm.graph)?;
        let own = &scene.doc.components[&component].params;
        let mut places = used::places(held, if far { "far" } else { "near" });
        let name = places.find(|k| own.contains_key(k))?;
        let graph = &scene.graphs[arm.graph];
        let given = graph.of.as_ref().and_then(|(up, at)| scene.node(*up, at));
        if given.is_some_and(|n| n.params.contains_key(&name)) {
            return None;
        }
        let much = Spot::new(&own[&name], &graph.chain);
        Some(Closes { much, from, until })
    }

    /// Whether it is closed on it at a moment, near when it has it: more than half,
    /// as a figure draws the fingers over the thing from then on. (Not on what it
    /// left a while ago, however it is by then.)
    pub fn at(&self, when: When) -> bool {
        let t = local(&self.much.clock, when.t) + EARLY;
        let near = self.from - READY / 2.0 <= t && t <= self.until + STAYS + DONE / 2.0 + 2.0 * EARLY;
        near && self.much.num(when) >= 0.5
    }
}

/// Settings a hold gives a figure, or what that has: its component, their names,
/// and from when until when, on that component's clock.
type Given = (String, Vec<String>, (f64, f64));

/// Those of who holds by it.
fn style(scene: &Scene, g: usize, hold: &Hold) -> Option<Given> {
    let To::Named(to) = &hold.to else { return None };
    let (at, thing) = scene.moved(g, &hold.what).ok()?;
    let by_grip = matches!(&thing.part, Part::Point(p) if sided(p).0 == GRIP);
    let held = part_of(&scene.doc, scene.nodes(at), &thing.node)?
        .held
        .as_ref()
        .filter(|_| by_grip)?;
    let (k, on) = scene.find(g, to).ok()?;
    let arm = hands::arm(scene, k, &on.node, &on.part, 0)?;
    having(scene, g, hold, &arm, Some(held))
}

/// Those of whose hand has it in any other way, or that doesn't say how it is had.
fn anyhow(scene: &Scene, g: usize, hold: &Hold) -> Option<Given> {
    let To::Named(to) = &hold.to else { return None };
    let (at, thing) = scene.moved(g, &hold.what).ok()?;
    let (k, on) = scene.find(g, to).ok()?;
    let arm = hands::arm(scene, k, &on.node, &on.part, 0)?;
    let rig = scene.rig(arm.graph, &arm.rig)?;
    // (On its hand: not on its sleeve, nor on a foot. Nor is it a hand itself.)
    let hand = rig.bone(rig.hand(usize::from(rig.is_far(arm.top)))?)?;
    let has = rig.is_on(arm.bone, hand) && hands::arm(scene, at, &thing.node, &thing.part, 0).is_none();
    having(scene, g, hold, &arm, None).filter(|_| has)
}

/// Those of who has a thing in the hand of `arm`, held as that says (`held`).
fn having(scene: &Scene, g: usize, hold: &Hold, arm: &hands::Arm, held: Option<&str>) -> Option<Given> {
    let far = scene.rig(arm.graph, &arm.rig)?.is_far(arm.top);
    let words = held.map(|held| used::places(held, if far { "far" } else { "near" }));
    let names = words.into_iter().flatten().chain([HAS[usize::from(far)].to_string()]);
    let (component, span) = on_its_clock(scene, g, hold, arm.graph)?;
    Some((component, names.collect(), span))
}

/// Those of who has a thing in both hands: for the second, which has it as the
/// first does.
fn second(scene: &Scene, g: usize, hold: &Hold) -> Option<Given> {
    let To::Named(to) = &hold.to else { return None };
    let (at, on) = scene.find(g, to).ok()?;
    if !matches!(&on.part, Part::Point(p) if p == GRIP_FAR) {
        return None;
    }
    let held = part_of(&scene.doc, scene.nodes(at), &on.node)?.held.as_ref()?;
    let (k, hand) = scene.moved(g, &hold.what).ok()?;
    let arm = hands::arm(scene, k, &hand.node, &hand.part, 0)?;
    having(scene, g, hold, &arm, Some(held))
}

/// That of who wears a thing by it: one that sits on a point of its by its own
/// point of that name (a hat's `head`).
fn worn(scene: &Scene, g: usize, hold: &Hold) -> Option<Given> {
    let To::Named(to) = &hold.to else { return None };
    let (k, on) = scene.find(g, to).ok()?;
    let Part::Point(place) = &on.part else { return None };
    let (at, thing) = scene.moved(g, &hold.what).ok()?;
    let covers = |c: &Component| !c.points.contains_key(IN_HAIR);
    if !matches!(&thing.part, Part::Point(by) if by == place)
        || !part_of(&scene.doc, scene.nodes(at), &thing.node).is_none_or(covers)
    {
        return None;
    }
    let (component, span) = on_its_clock(scene, g, hold, scene.inside(k, &on.node)?)?;
    Some((component, vec![format!("{WEARS}{place}")], span))
}

/// That of a thing a hand has by it.
fn had(scene: &Scene, g: usize, hold: &Hold) -> Option<Given> {
    style(scene, g, hold)?;
    let (at, thing) = scene.moved(g, &hold.what).ok()?;
    let (_, own) = instance(scene, at, &thing.node)?;
    let (component, span) = on_its_clock(scene, g, hold, own)?;
    Some((component, vec![IN_HAND.into()], span))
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
