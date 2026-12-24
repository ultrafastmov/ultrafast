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
/// And its other end: a stick slips no further through a hand than that.
pub const END: &str = "top";

/// Words for things a hand keeps upright as it has them, whatever its arm does:
/// the wrist turns for it. (Others are upright as they are taken and left, and
/// in between turn with the hand.)
const UPRIGHT: &[&str] = &["cup", "bag", "staff", "page", "tray", "load", "head", "shield", "above"];
/// One that goes along the fingers, not where the thumb points.
const PEN: &str = "pen";
/// How far down a thumb points along a tool (degrees) before the hand has it
/// the other way round, its thumb up: a spoon that goes in a pot.
const DOWN: f64 = 40.0;
/// How far down the tip of a pen goes on what it writes on, degrees.
const WRITES: f64 = 55.0;

/// Whether a hand keeps a thing held so upright all the time.
pub fn upright(held: &str) -> bool {
    UPRIGHT.contains(&held)
}

/// Whether what is held so stands on the ground beside its holder: it neither
/// goes into it nor ends a little above it ([`slides`]).
pub fn stands(held: &str) -> bool {
    held == "staff"
}

/// Whether what is held so hangs below its hand: one longer than that is high
/// has its elbow bend, for the foot of it to be on the ground and not in it.
pub fn hangs(held: &str) -> bool {
    held == "bag"
}

/// How far a staff goes down through the hand that has it, `long` from its
/// foot, when that is `gap` off the ground (< 0: in it, and it goes up): on to
/// the ground, when that is near. One lifted off it is had as it is held, and
/// on the way there nothing jumps.
pub fn slides(gap: f64, long: f64) -> f64 {
    let near = 0.35 * long;
    if gap <= near {
        return gap;
    }
    let off = ((gap - near) / (0.45 * long).max(1e-9)).min(1.0);
    near * (1.0 - off * off * (3.0 - 2.0 * off))
}

/// The same of one whose foot is `down` below the hand: one that leans far
/// stays where it is above the ground.
pub fn slips(gap: f64, down: f64, long: f64) -> f64 {
    let by = slides(gap, long);
    if by <= 0.0 {
        return by;
    }
    let leans = ((down / long.max(1e-9) - 0.5) / 0.4).clamp(0.0, 1.0);
    by * leans * leans * (3.0 - 2.0 * leans)
}

/// How far from where the thumb points a hand has a thing held so, degrees.
pub fn aside(held: &str) -> f64 {
    if held == PEN { 90.0 } else { 0.0 }
}

/// Whether a hand turns for a thing held so to be as it is drawn when it takes
/// it and leaves it. (Fingers take a pen however it lies, and turn it.)
pub fn turned_for(held: &str) -> bool {
    held != PEN
}

/// How what is flat is turned while a hand has it so, by its setting `side`: a
/// page to who reads it; a shield shows its face on the near arm (0), on the
/// `far` one its inside (2). None: such things are not turned.
pub fn side(held: &str, far: bool) -> Option<f64> {
    match held {
        "page" => Some(1.0),
        "shield" => Some(if far { 2.0 } else { 0.0 }),
        _ => None,
    }
}

/// How far a thing held so is turned from upright, when a hand brings its
/// point `by` somewhere, `faces` as it is drawn: a cup tips to a mouth, a jug
/// over what it fills, a pen leans on what it writes on. `eats`: the way from
/// where the hand has it to that point, when it goes to its holder's own
/// mouth: a spoon points there. `there`: how the place it goes to faces, when
/// that is a point of the same name: it goes there as it would be stuck to it,
/// an earpiece to an ear, a spade over a shoulder.
pub fn tips(held: &str, by: &str, faces: Option<f64>, eats: Option<f64>, there: Option<f64>) -> f64 {
    match (held, by) {
        ("cup", "mouth") => -40.0,
        (_, "lip") => 65.0,
        _ if let Some(way) = eats.filter(|_| !upright(held)) => {
            // (What goes there as it is drawn does.)
            let off = 180.0 - way.rem_euclid(360.0);
            if off.abs() <= 60.0 { 0.0 } else { off }
        }
        (PEN, "tip") => WRITES - faces.unwrap_or(90.0),
        _ => match there.zip(faces) {
            Some((to, by)) => (to - by + 180.0).rem_euclid(360.0) - 180.0,
            None => 0.0,
        },
    }
}

/// Whether a hand has a thing held so the other way round than it says, when
/// its thumb would point `thumb` along it there (degrees).
pub fn turns_over(held: &str, thumb: f64) -> bool {
    turned_for(held) && !upright(held) && thumb.to_radians().sin() > DOWN.to_radians().sin()
}

/// The place a figure may have on one side for things held so, a bone or a
/// point called `pen_near`: without it, its hand has them.
pub fn place(held: &str, side: &str) -> String {
    format!("{held}_{side}")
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
        let base = match sided(to) {
            ("hand" | "finger", _) => GRIP,
            // (What is carried on the head has no grip there.)
            (base @ ("head" | "shoulder"), None) => base,
            (base, _) if self.held.as_deref() == Some(base) => GRIP,
            (base, _) => base,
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
        at = placed(n)?;
    }
    None
}

/// The picture a node only places or lights.
pub fn placed(n: &Node) -> Option<&NodeId> {
    match n.op.as_str() {
        "transform" | "opacity" | "toon" | "relight" => n.inputs.get("source"),
        _ => None,
    }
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
    let own = || has(other, &place(thing.held.as_deref()?, "near"));
    if let Some((by, to)) = grip.zip(own().or_else(|| there(GRIP)).or_else(|| there("hand"))) {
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

/// Whether a hand does it, so that it may go to its owner's own mouth: who sits
/// or walks goes to what is not themselves.
fn by_hand(does: &str) -> bool {
    matches!(does, "pick_up" | "hold" | "bring" | "put_down" | "throw")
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
    if let Some(own) = to
        .filter(|_| text("do").is_some_and(by_hand))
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
            let on = to.and_then(|s| Name::of(s, nodes));
            if let Some(Name {
                node,
                part: Part::Point(p) | Part::Item(p),
            }) = on
                && let Some(by) = thing.goes_to(&p)
            {
                say("what", what, by);
                // (In the hand, it is where that has such things.)
                let (base, side) = sided(&p);
                let own = thing.held.as_deref().zip(side.filter(|_| base == "hand"));
                let own = own.map(|(held, side)| place(held, side));
                let there = |own: &String| part_of(doc, nodes, &node).is_some_and(|c| c.points.contains_key(own));
                if let Some(own) = own.filter(there).filter(|_| !i.params.contains_key("to_at")) {
                    let of = to.and_then(|s| s.strip_suffix(p.as_str()));
                    out.extend(of.map(|of| ("to", format!("{of}{own}"))));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_staff_slips_to_the_ground_but_not_one_that_leans_far() {
        assert_eq!((slips(20.0, 100.0, 100.0), slips(-20.0, 20.0, 100.0)), (20.0, -20.0));
        assert_eq!((slips(20.0, 50.0, 100.0), slips(90.0, 100.0, 100.0)), (0.0, 0.0));
        // (What is over a head is as upright as a cup.)
        assert!(upright("above") && upright("cup") && !upright("over") && !upright("tool"));
    }

    /// The lines of the list `l`, and of what `man` does, once their names
    /// say all they mean.
    fn lines(list: &str, does: &str) -> Vec<String> {
        let doc = Document::from_json(&format!(
            r#"{{"version": 1, "format": {{"width": 8, "height": 8, "fps": 30, "duration": 2}}, "output": "man",
            "components": {{
              "man": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}},
                "points": {{"grip_near": [1, 1], "hand_far": [2, 1], "pen_near": [1, 2], "pen_far": [2, 2],
                  "head": [0, -9], "top": [0, -12]}}}},
              "quill": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "pen", "points": {{"grip": [0, -8]}}}},
              "cup": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "cup",
                "points": {{"grip": [0, -8], "top": [0, -16]}}}},
              "sack": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "held": "load",
                "points": {{"grip": [0, -8], "grip_far": [9, -8]}}}},
              "hat": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "sizes": {{"head": 7}}, "points": {{"head": [0, 0]}}}},
              "old": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"grip": [0, -8], "head": [0, 0]}}}},
              "chair": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"seat": [0, -90], "top": [0, -9]}}}},
              "bed": {{"output": "a", "nodes": {{"a": {{"op": "solid"}}}}, "points": {{"lie": [0, -40], "top": {{"at": [0, -40], "along": "M-50 -40H50"}}}}}}}},
            "nodes": {{"man": {{"op": "man", "items": [{does}]}}, "cup1": {{"op": "cup"}}, "sack": {{"op": "sack"}},
              "quill1": {{"op": "quill"}},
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

    /// A hand goes to its owner's own points; who sits or walks goes to what
    /// is not themselves.
    #[test]
    fn only_a_hand_goes_to_its_own_figure() {
        let said = lines(
            "",
            r#"{"do": "bring", "to": "head", "at": 1}, {"do": "sit", "to": "head", "at": 2},
               {"do": "walk", "to": "head", "at": 3}, {"do": "turn", "to": "left", "at": 4}"#,
        );
        assert_eq!(said, ["- man.head -", "- head -", "- head -", "- left -"]);
    }

    #[test]
    fn a_part_that_says_how_it_is_used_may_be_named_alone() {
        let said = lines(
            r#"{"what": "cup1", "to": "man"}, {"what": "put", "to": "man.grip_near"}, {"what": "hat1", "to": "man"},
               {"what": "cup1", "to": "man.top"}, {"what": "cup1", "at": [0, 0], "to": "man.grip_near"},
               {"what": "old1", "to": "man.grip_near"}, {"what": "old1", "to": "man"}, {"what": "hat1", "to": [4, 4]},
               {"what": "quill1", "to": "man"}, {"what": "quill1", "to": "man.hand_far"},
               {"what": "cup1", "to": "man.hand_far"}, {"what": "quill1", "to": "man.pen_far"}"#,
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
                // (A hand has its own place for some.)
                "quill1.grip man.pen_near -",
                "quill1.grip man.pen_far -",
                "cup1.grip man.hand_far -",
                "quill1.grip man.pen_far -",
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
