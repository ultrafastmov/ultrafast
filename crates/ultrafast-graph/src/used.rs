//! How things say they are used. A part whose component says how a hand has it
//! (`held`), or how large it is at its points (`sizes`), may be named alone
//! where a line wants a point: the point it means is the one that goes there,
//! a cup's `grip` in a hand, a hat's `head` on a head.

use crate::snap::{self, Name, Part};
use crate::{Component, Document, Item, Node, NodeId, Param};
use std::collections::BTreeMap;

/// The point a hand has a thing by, and the one a second hand has.
pub const GRIP: &str = "grip";
pub const GRIP_FAR: &str = "grip_far";
/// The point of a thing that stands on what it is put on.
pub const FOOT: &str = "foot";

/// Words for things a hand keeps upright as it has them, whatever its arm does:
/// the wrist turns for it. (Others are upright as they are taken and left, and
/// in between turn with the hand.)
const UPRIGHT: &[&str] = &["cup", "bag", "staff", "page", "tray", "load", "head", "shoulder"];
/// One that goes along the fingers, not where the thumb points.
const PEN: &str = "pen";

/// Whether a hand keeps a thing held so upright all the time.
pub fn upright(held: &str) -> bool {
    UPRIGHT.contains(&held)
}

/// How far from where the thumb points a hand has a thing held so, degrees.
pub fn aside(held: &str) -> f64 {
    if held == PEN { 90.0 } else { 0.0 }
}

/// How far a thing held so is turned from upright, when a hand brings its
/// point `by` somewhere: a cup tips to a mouth, a jug over what it fills, a
/// pen leans.
pub fn tips(held: &str, by: &str) -> f64 {
    match (held, by) {
        ("cup", "mouth") => -40.0,
        (_, "lip") => 65.0,
        (PEN, "tip") => -35.0,
        _ => 0.0,
    }
}

/// The name of a place without its side (`hand_near`: `hand`), and the side.
pub fn sided(name: &str) -> (&str, Option<&'static str>) {
    for side in ["near", "far"] {
        if let Some(base) = name.strip_suffix(side).and_then(|n| n.strip_suffix('_')) {
            return (base, Some(side));
        }
    }
    (name, None)
}

impl Component {
    /// Whether it says how it is used, so that its name alone will do.
    pub fn tells(&self) -> bool {
        self.held.is_some() || !self.sizes.is_empty()
    }

    /// The point of it that goes to a point called `to` of what it is on.
    pub fn goes_to<'a>(&self, to: &'a str) -> Option<&'a str> {
        let base = match sided(to).0 {
            "hand" | "finger" => GRIP,
            base => base,
        };
        // (What stands on the top of another doesn't do so by its own top.)
        (base != "top" && self.points.contains_key(base)).then_some(base)
    }
}

/// The component whose picture a node of `nodes` is, however it is placed.
pub fn part_of<'a>(doc: &'a Document, nodes: &BTreeMap<NodeId, Node>, id: &str) -> Option<&'a Component> {
    let mut at = id;
    for _ in 0..nodes.len() {
        let n = nodes.get(at)?;
        if let Some(c) = doc.components.get(&n.op) {
            return Some(c);
        }
        at = match n.op.as_str() {
            "transform" | "opacity" | "toon" | "relight" => n.inputs.get("source")?,
            _ => return None,
        };
    }
    None
}

/// The points of a figure a thing may be put on by its name alone, the first
/// that both have.
const MEET: &[&str] = &[
    "head", "eye", "ear", "neck", "back", "waist", "wrist", "shoulder", "chest", "lap", "seat", "mouth", FOOT,
];

/// The points by which two things meet, neither named: a thing's, and that of
/// who has it.
fn meet<'a>(thing: &'a Component, other: &'a Component) -> Option<(&'a str, &'a str)> {
    let has = |c: &'a Component, name: &str| c.points.keys().find(|k| *k == name).map(String::as_str);
    let there = |name: &str| has(other, name).or_else(|| has(other, &format!("{name}_near")));
    let grip = thing.held.as_ref().and_then(|_| has(thing, GRIP));
    if let Some((by, to)) = grip.zip(there(GRIP).or_else(|| there("hand"))) {
        return Some((by, to));
    }
    MEET.iter().find_map(|name| Some((has(thing, name)?, there(name)?)))
}

/// The point of the thing `c` a figure goes to by what it does (and how), when
/// the thing is named alone.
fn done_at(c: &Component, does: &str, how: Option<&str>) -> Option<&'static str> {
    let names: &[&str] = match (does, how) {
        ("sit", None | Some("chair")) => &["seat", "lie", "top"],
        // (On the floor, its heels: on a bed, a mat, a rug.)
        ("sit" | "kneel" | "lie", _) => &["lie", "seat", "top"],
        // (A chair's top is its back's.)
        ("put_down", _) if c.points.get("top").is_none_or(|p| p.along.is_none()) => &["seat", "top"],
        ("climb" | "put_down" | "squat", _) => &["top"],
        _ => &[],
    };
    names.iter().find(|p| c.points.contains_key(**p)).copied()
}

/// `doc` with lines that name a thing alone naming the point of it they mean.
/// None when there are none.
pub fn named(doc: &Document) -> Option<Document> {
    let mut out = doc.clone();
    let mut any = false;
    let mut look = |nodes: &BTreeMap<NodeId, Node>, into: &mut BTreeMap<NodeId, Node>| {
        for (id, n) in nodes.iter().filter(|(_, n)| !n.items.is_empty()) {
            for (k, i) in n.items.iter().enumerate() {
                for (key, v) in meant(doc, nodes, id, n, i) {
                    any = true;
                    if let Some(i) = into.get_mut(id).and_then(|n| n.items.get_mut(k)) {
                        i.params.insert(key.to_string(), Param::Text(v));
                    }
                }
            }
        }
    };
    look(&doc.nodes, &mut out.nodes);
    for (name, c) in &doc.components {
        if let Some(into) = out.components.get_mut(name) {
            look(&c.nodes, &mut into.nodes);
        }
    }
    any.then_some(out)
}

/// A point of the figure `id` itself that what it does goes to: `mouth`, when
/// nothing around it is called so; of two, that of the arm that does it.
fn own(doc: &Document, nodes: &BTreeMap<NodeId, Node>, id: &str, n: &Node, i: &Item, to: &str) -> Option<String> {
    if Name::of(to, nodes).is_some() || !snap::may_name(to) {
        return None;
    }
    let side = match i.params.get("arm") {
        Some(Param::Text(s)) if s == "far" => "far",
        _ => "near",
    };
    let names = [to.to_string(), format!("{to}_{side}")];
    match doc.components.get(&n.op) {
        Some(c) => (names.iter().find(|p| c.points.contains_key(*p))).map(|p| format!("{id}.{p}")),
        None => {
            let bone =
                |b: &&String| (n.items.iter()).any(|i| i.id.as_ref() == Some(*b) && i.params.contains_key("pivot"));
            (names.iter().find(bone)).map(|b| format!("{id}#{b}"))
        }
    }
}

/// What a line of `n` means by the names in it that say too little: its keys,
/// and what they are then.
fn meant(doc: &Document, nodes: &BTreeMap<NodeId, Node>, id: &str, n: &Node, i: &Item) -> Vec<(&'static str, String)> {
    let text = |k: &str| match i.params.get(k) {
        Some(Param::Text(s)) => Some(s.as_str()),
        _ => None,
    };
    // (A part, when it is named alone.)
    let alone = |s: Option<&str>| {
        let id = Name::of(s?, nodes).filter(|n| n.part == Part::Itself)?.node;
        part_of(doc, nodes, &id)
    };
    let (what, to) = (text("what"), text("to"));
    let mut out = Vec::new();
    // (Which way it turns is no place.)
    let way = |to: &&str| text("do") == Some("turn") && matches!(*to, "left" | "right" | "around");
    if let Some(own) = to
        .filter(|to| i.params.contains_key("do") && !way(to))
        .and_then(|to| own(doc, nodes, id, n, i, to))
    {
        out.push(("to", own));
    }
    let mut say = |k: &'static str, s: Option<&str>, point: &str| {
        out.extend(s.map(|s| (k, format!("{s}.{point}"))));
    };
    if let Some(does) = text("do") {
        let grip = |c: &&Component| c.tells() && c.points.contains_key(GRIP);
        if let Some(c) = alone(what).filter(grip) {
            say("what", what, GRIP);
            // (What takes two hands is taken with both.)
            if matches!(does, "pick_up" | "hold") && c.points.contains_key(GRIP_FAR) && !i.params.contains_key("arm") {
                out.push(("arm", "both".into()));
                return out;
            }
        }
        if let Some(c) = alone(to) {
            match done_at(c, does, text("how")) {
                Some(p) => say("to", to, p),
                None if does == "pick_up" && grip(&c) => say("to", to, GRIP),
                None => {}
            }
        }
        return out;
    }
    if !snap::is_list(n) || i.params.contains_key("at") {
        return out;
    }
    let Some(thing) = alone(what).filter(|c| c.tells()) else {
        return out;
    };
    match alone(to).filter(|_| !i.params.contains_key("to_at")) {
        Some(other) => {
            if let Some((by, on)) = meet(thing, other) {
                say("what", what, by);
                say("to", to, on);
            }
        }
        None => {
            let on = to.and_then(|s| Some(Name::of(s, nodes)?.part));
            if let Some(Part::Point(p) | Part::Item(p)) = on
                && let Some(by) = thing.goes_to(&p)
            {
                say("what", what, by);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lines of the list `l`, and of what `man` does, once their names
    /// say all they mean.
    fn lines(list: &str, does: &str) -> Vec<String> {
        let doc = Document::from_json(&format!(
            r#"{{"version": 1, "format": {{"width": 8, "height": 8, "fps": 30, "duration": 2}}, "output": "man",
            "components": {{
              "man": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}},
                "points": {{"grip_near": [1, 1], "head": [0, -9], "top": [0, -12]}}}},
              "cup": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "cup",
                "points": {{"grip": [0, -8], "top": [0, -16]}}}},
              "sack": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "load",
                "points": {{"grip": [0, -8], "grip_far": [9, -8]}}}},
              "hat": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "sizes": {{"head": 7}}, "points": {{"head": [0, 0]}}}},
              "old": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"grip": [0, -8], "head": [0, 0]}}}},
              "chair": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"seat": [0, -90], "top": [0, -9]}}}},
              "bed": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"lie": [0, -40], "top": {{"at": [0, -40], "along": "M-50 -40H50"}}}}}}}},
            "nodes": {{"man": {{"op": "man", "items": [{does}]}}, "cup1": {{"op": "cup"}}, "sack": {{"op": "sack"}},
              "put": {{"op": "transform", "inputs": {{"source": "cup1"}}}}, "hat1": {{"op": "hat"}}, "old1": {{"op": "old"}},
              "chair": {{"op": "chair"}}, "bed": {{"op": "bed"}}, "l": {{"op": "snap", "items": [{list}]}}}}}}"#
        ))
        .unwrap();
        let named = named(&doc).unwrap_or(doc);
        let items = named.nodes["l"].items.iter().chain(&named.nodes["man"].items);
        let text = |i: &Item, k: &str| match i.params.get(k) {
            Some(Param::Text(s)) => s.clone(),
            _ => "-".into(),
        };
        items
            .map(|i| format!("{} {} {}", text(i, "what"), text(i, "to"), text(i, "arm")))
            .collect()
    }

    #[test]
    fn a_part_that_says_how_it_is_used_may_be_named_alone() {
        let said = lines(
            r#"{"what": "cup1", "to": "man"}, {"what": "put", "to": "man.grip_near"}, {"what": "hat1", "to": "man"},
               {"what": "cup1", "to": "man.top"}, {"what": "cup1", "at": [0, 0], "to": "man.grip_near"},
               {"what": "old1", "to": "man.grip_near"}, {"what": "old1", "to": "man"}, {"what": "hat1", "to": [4, 4]}"#,
            r#"{"do": "pick_up", "what": "cup1", "at": 1}, {"do": "pick_up", "what": "sack", "at": 2},
               {"do": "pick_up", "what": "sack", "arm": "far", "at": 3}, {"do": "sit", "to": "chair", "at": 4},
               {"do": "put_down", "to": "chair", "at": 5}, {"do": "pick_up", "what": "old1", "at": 6},
               {"do": "hold", "what": "sack"}, {"do": "bring", "to": "head", "at": 7}, {"do": "bring", "to": "grip", "at": 8},
               {"do": "put_down", "to": "nowhere", "at": 9}, {"do": "put_down", "to": "bed", "at": 9},
               {"do": "lie", "to": "bed"}, {"do": "sit", "how": "out", "to": "bed", "at": 9}, {"do": "kneel", "to": "chair"},
               {"do": "squat", "to": "bed"}, {"do": "sit", "to": "cup1"}"#,
        );
        assert_eq!(
            said,
            [
                "cup1.grip man.grip_near -",
                "put.grip man.grip_near -",
                "hat1.head man.head -",
                // (It stands there.)
                "cup1 man.top -",
                "cup1 man.grip_near -",
                // (Those that say nothing are as they were written.)
                "old1 man.grip_near -",
                "old1 man -",
                "hat1 - -",
                "cup1.grip - -",
                "sack.grip - both",
                "sack.grip - far",
                "- chair.seat -",
                // (Not on its back.)
                "- chair.seat -",
                "old1 - -",
                "sack.grip - both",
                // (A place on itself, when nothing else is called so.)
                "- man.head -",
                "- man.grip_near -",
                "- nowhere -",
                "- bed.top -",
                "- bed.lie -",
                "- bed.lie -",
                "- chair.seat -",
                "- bed.top -",
                "- cup1.top -",
            ]
        );
    }
}
