//! How much a part draws, counted without drawing it. Limits on it keep a
//! part from filling a computer's memory or keeping it busy for minutes; the
//! largest parts of real packs stay far under them.

use super::rules::DEEPEST;
use crate::path_text::number_end;
use crate::{Component, Node, NodeId, Param};
use std::collections::{BTreeMap, HashMap};

/// What a part comes to, with every part it uses.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Size {
    /// Nodes (a bone of a figure counts as two).
    pub nodes: u64,
    /// The most of them on top of one another (each the source of the next).
    pub layers: u64,
    /// How often copies are copied again (`instances` of `instances`).
    pub copies: u64,
    /// All copies that are made.
    pub stamps: u64,
    /// Lines and curves of its paths as they are drawn, with dashes, rough
    /// edges and all copies.
    pub pieces: u64,
    /// Effects that draw much by themselves: weather, smoke, blurs.
    pub effects: u64,
    /// What it draws point by point: fills and shapes, what goes once over
    /// a picture, gradients for 3, effects for 6.
    pub points: u64,
    /// Letters of its texts.
    pub letters: u64,
    /// Numbers it holds (keys, lists), and letters of its formulas.
    pub values: u64,
    /// The pieces of its largest path: what a copy of it copies.
    largest: u64,
    /// The letters of its largest text: what a copy of it copies.
    spoken: u64,
}

/// The most one part may come to.
pub const MOST_IN_PART: Size = Size {
    nodes: 5_000,
    layers: 100,
    copies: 2,
    stamps: 20_000,
    pieces: 2_000_000,
    effects: 64,
    points: 400,
    letters: 50_000,
    values: 1_000_000,
    largest: u64::MAX,
    spoken: u64::MAX,
};

/// Ops that draw no more than what they are given. (Every other counts as an
/// effect.)
const LIGHT: &[&str] = &[
    "path",
    "shape",
    "solid",
    "gradient",
    "over",
    "group",
    "transform",
    "opacity",
    "relight",
    "crop",
    "mask",
    "text",
    "instances",
    "rig",
    "toon",
    "scene2d",
    "camera2d",
];

/// Ops that go over what they are given once, and look at one point of each
/// for a point: they cost what a fill does.
const ONE_PASS: &[&str] = &["composite", "blend", "mix", "adjust", "color_matrix", "corner_pin"];

/// Ops that draw letters.
const LIGHT_WORDS: &[&str] = &["text", "block"];

/// Settings of those that are no letters.
fn is_style(key: &str) -> bool {
    key.contains("font")
        || key.contains("color")
        || matches!(key, "features" | "variations" | "style" | "align" | "valign" | "kind")
}

/// What the renderer makes of each at most.
const MOST_COPIES: f64 = 20_000.0;
const MOST_MERGED: u64 = 4_000_000;
const MOST_DASHES: f64 = 100_000.0;
const MOST_ROUGH: f64 = 40_000.0;
/// The nodes a chart comes to for each of its values.
const MADE_OF_A_VALUE: u64 = 8;

impl Size {
    /// That of a part that uses itself, or parts in parts without end.
    pub const ENDLESS: Size = Size {
        nodes: u64::MAX,
        layers: u64::MAX,
        copies: u64::MAX,
        stamps: u64::MAX,
        pieces: u64::MAX,
        effects: u64::MAX,
        points: u64::MAX,
        letters: u64::MAX,
        values: u64::MAX,
        largest: u64::MAX,
        spoken: u64::MAX,
    };

    /// Everything of both.
    fn plus(self, o: Size) -> Size {
        Size {
            nodes: self.nodes.saturating_add(o.nodes),
            layers: self.layers.max(o.layers),
            copies: self.copies.max(o.copies),
            stamps: self.stamps.saturating_add(o.stamps),
            pieces: self.pieces.saturating_add(o.pieces),
            effects: self.effects.saturating_add(o.effects),
            points: self.points.saturating_add(o.points),
            letters: self.letters.saturating_add(o.letters),
            values: self.values.saturating_add(o.values),
            largest: self.largest.max(o.largest),
            spoken: self.spoken.max(o.spoken),
        }
    }

    /// That of a node of an op that comes with ultrafast, over sources whose
    /// paths are of `copied` pieces at most and whose texts of `said`
    /// letters.
    fn of_node(n: &Node, copied: u64, said: u64) -> Size {
        let written = |v: &Param| match v {
            Param::Text(t) => t.chars().count() as u64,
            _ => 0,
        };
        let once = ONE_PASS.contains(&n.op.as_str());
        let mut s = Size {
            nodes: 1 + 2 * n.items.len() as u64,
            layers: 1,
            effects: !(once || LIGHT.contains(&n.op.as_str())) as u64,
            values: held(n),
            ..Size::default()
        };
        if n.op == "block" {
            s.nodes += MADE_OF_A_VALUE * listed(n);
        }
        match n.op.as_str() {
            "path" | "shape" => {
                s.pieces = pieces(n);
                s.largest = s.pieces;
            }
            "instances" => {
                s.copies = 1;
                let times = copies(n);
                s.stamps = times;
                s.pieces = times.saturating_mul(copied.max(1)).min(MOST_MERGED);
                s.largest = s.pieces;
                // (Copies of a text are stamped from one picture of it; a
                // few hundred letters of it at the most are seen.)
                s.letters = said.saturating_mul(times.min(50));
            }
            "repeater" => s.effects = (most(n, "count").unwrap_or(1e6).max(1.0) as u64).min(1 << 20),
            // (A bone is a layer over the one it hangs from.)
            "rig" => s.layers = 1 + hanging(n),
            _ if LIGHT_WORDS.contains(&n.op.as_str()) => {
                let words = n.params.iter().filter(|(k, _)| !is_style(k)).map(|(_, v)| written(v));
                s.letters = words.sum();
                s.spoken = s.letters;
            }
            _ => {}
        }
        s.points = match n.op.as_str() {
            "solid" | "shape" => 1,
            "gradient" => 3,
            _ if once => 1,
            _ => s.effects.saturating_mul(6),
        };
        s
    }

    /// That of a graph; `inner` says what a part or component comes to
    /// (None: an op that comes with ultrafast).
    pub fn of(nodes: &BTreeMap<NodeId, Node>, inner: &mut dyn FnMut(&str) -> Option<Size>) -> Size {
        // Sources first, each with what is under it. (Nodes in a ring are
        // never reached: checks say what is wrong with them.)
        let mut waits: BTreeMap<&str, usize> = BTreeMap::new();
        let mut readers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (id, n) in nodes {
            let sources: Vec<&str> = n
                .sources()
                .map(String::as_str)
                .filter(|s| nodes.contains_key(*s))
                .collect();
            waits.insert(id, sources.len());
            for s in sources {
                readers.entry(s).or_default().push(id);
            }
        }
        let mut todo: Vec<&str> = waits.iter().filter(|(_, n)| **n == 0).map(|(id, _)| *id).collect();
        // (layers, copies, and the largest path and text under a node)
        let mut under: BTreeMap<&str, (u64, u64, u64, u64)> = BTreeMap::new();
        let mut all = Size::default();
        let (mut layers, mut copied) = (0, 0);
        while let Some(id) = todo.pop() {
            let n = &nodes[id];
            let (below, times, path, text) = under.get(id).copied().unwrap_or_default();
            let part = inner(&n.op).map(|p| p.plus(given(n)));
            let mut own = part.unwrap_or_else(|| Size::of_node(n, path, text));
            if n.op == "camera2d" {
                // (Each camera shows every layer of its scene by itself.)
                let scene = n.inputs.get("scene").and_then(|s| nodes.get(s));
                own.nodes += scene.map_or(0, |s| s.items.len() as u64);
            }
            let here = (below.saturating_add(own.layers), times.saturating_add(own.copies));
            layers = layers.max(here.0);
            copied = copied.max(here.1);
            // (A part, and most ops, may hand on what they are given.)
            let passes = (own.largest.max(path), own.spoken.max(text));
            all = all.plus(own);
            for r in readers.get(id).into_iter().flatten() {
                let u = under.entry(r).or_default();
                *u = (u.0.max(here.0), u.1.max(here.1), u.2.max(passes.0), u.3.max(passes.1));
                let left = waits.entry(r).or_default();
                *left -= 1;
                if *left == 0 {
                    todo.push(r);
                }
            }
        }
        Size {
            layers,
            copies: copied,
            ..all
        }
    }

    /// Why a part of this size can't be used.
    pub fn too_much(&self) -> Option<String> {
        if self.nodes == u64::MAX {
            return Some(format!("it uses itself, or parts in parts more than {DEEPEST} deep"));
        }
        let m = MOST_IN_PART;
        [
            (self.nodes, m.nodes, "it stands for # nodes"),
            (self.layers, m.layers, "# of its nodes are on top of one another"),
            (self.copies, m.copies, "it copies copies # times over"),
            (self.stamps, m.stamps, "it makes # copies"),
            (
                self.pieces,
                m.pieces,
                "its paths are # lines and curves, with all their copies",
            ),
            (self.effects, m.effects, "it has # effects"),
            (
                self.points,
                m.points,
                "its fills, shapes and effects count # (gradients 3 each, effects 6)",
            ),
            (self.letters, m.letters, "its texts are # letters"),
            (self.values, m.values, "its keys and formulas are # numbers and letters"),
        ]
        .iter()
        .find_map(|(has, most, what)| beyond(*has, *most, what))
    }
}

fn beyond(has: u64, most: u64, what: &str) -> Option<String> {
    (has > most).then(|| format!("{} (at most {most})", what.replace('#', &has.to_string())))
}

/// What a component comes to, with every component in it. `counts` says
/// which count themselves (the others, only for what is in them).
pub fn of_component(
    all: &BTreeMap<String, Component>,
    name: &str,
    counts: &dyn Fn(&str) -> bool,
    known: &mut HashMap<String, Size>,
    open: &mut Vec<String>,
) -> Option<Size> {
    if let Some(s) = known.get(name) {
        return Some(*s);
    }
    let c = all.get(name)?;
    let own = counts(name);
    if open.len() >= DEEPEST || open.iter().any(|o| o == name) {
        return Some(if own { Size::ENDLESS } else { Size::default() });
    }
    open.push(name.to_string());
    let sum = Size::of(&c.nodes, &mut |op| match of_component(all, op, counts, known, open) {
        None if !own => Some(Size::default()),
        size => size,
    });
    open.pop();
    known.insert(name.to_string(), sum);
    Some(sum)
}

/// What an instance gives a part: its values count, and its words as letters
/// that the part may draw.
fn given(n: &Node) -> Size {
    let words = |v: &Param| match v {
        Param::Text(t) if t.len() > 24 => t.chars().count() as u64,
        _ => 0,
    };
    let letters = n.params.values().map(words).sum();
    Size {
        values: held(n),
        letters,
        spoken: letters,
        ..Size::default()
    }
}

/// The longest line of bones of a figure, each hanging from the one before.
fn hanging(figure: &Node) -> u64 {
    let names: Vec<String> = figure.items.iter().enumerate().map(|(k, i)| i.name(k)).collect();
    let mut place: HashMap<&str, usize> = HashMap::new();
    for (k, name) in names.iter().enumerate() {
        place.entry(name).or_insert(k);
    }
    let parent = |i: &crate::Item| match i.params.get("parent") {
        Some(Param::Text(p)) => place.get(p.as_str()).copied(),
        _ => None,
    };
    let parents: Vec<Option<usize>> = figure.items.iter().map(parent).collect();
    // (0: not known yet. Bones in a ring are no line: checks say what is
    // wrong with them.)
    const ON_THE_WAY: u64 = u64::MAX;
    let mut deep = vec![0u64; parents.len()];
    for first in 0..parents.len() {
        let mut way = Vec::new();
        let mut at = Some(first);
        while let Some(b) = at
            && deep[b] == 0
        {
            deep[b] = ON_THE_WAY;
            way.push(b);
            at = parents[b];
        }
        let mut d = match at {
            Some(b) if deep[b] != ON_THE_WAY => deep[b],
            _ => 0,
        };
        for b in way.into_iter().rev() {
            d += 1;
            deep[b] = d;
        }
    }
    deep.into_iter().max().unwrap_or(0)
}

/// How long the lists are that a node is given (the values and labels of a
/// chart).
fn listed(n: &Node) -> u64 {
    let long = |v: &Param| match v {
        Param::Vector(v) => v.len(),
        Param::Animated { keys, .. } => keys.iter().map(|k| k.v.len()).max().unwrap_or(0),
        Param::Text(t) => 1 + t.matches(',').count(),
        _ => 0,
    };
    let lists = ["values", "labels"].map(|k| n.params.get(k).map_or(0, long));
    lists.into_iter().max().unwrap_or(0) as u64
}

/// The numbers a node's params and items hold, and the letters of its
/// formulas.
fn held(n: &Node) -> u64 {
    let items = n.items.iter().flat_map(|i| i.params.values());
    let mut sum = 0u64;
    for v in n.params.values().chain(items) {
        v.each(&mut |v| {
            sum += match v {
                Param::Vector(v) => v.len() as u64,
                Param::Animated { keys, .. } => keys.iter().map(|k| 1 + k.v.len() as u64).sum(),
                Param::Expr { expr } => expr.sources().iter().map(|s| s.len() as u64).sum(),
                Param::Wiggle { .. } | Param::Oscillate { .. } => 4,
                _ => 0,
            }
        });
    }
    sum
}

/// The most a number a node gives may be (None: it gives none, or it isn't
/// known).
fn most(n: &Node, key: &str) -> Option<f64> {
    match n.params.get(key)? {
        Param::Number(v) => Some(*v),
        Param::Vector(v) => v.iter().copied().reduce(f64::max),
        Param::Animated { keys, .. } => keys.iter().flat_map(|k| k.v.iter().copied()).reduce(f64::max),
        _ => None,
    }
}

/// How many copies an `instances` node makes at most. (`most` says it where a
/// formula or a setting decides.)
fn copies(n: &Node) -> u64 {
    let allowed = most(n, "most").unwrap_or(MOST_COPIES).min(MOST_COPIES);
    let given = |k: &str| n.params.get(k);
    let counted = match given("count") {
        None => Some(40.0),
        Some(_) => most(n, "count"),
    };
    let count = if let Some(d) = given("along") {
        match (d, given("count"), given("spacing")) {
            (_, Some(_), _) => counted,
            (Param::Text(d), None, None) if !d.starts_with('$') => Some(measure(d).1 / 100.0),
            (Param::Text(d), None, Some(Param::Number(gap))) if !d.starts_with('$') => {
                Some(measure(d).1 / gap.max(0.5))
            }
            _ => None,
        }
    } else if let Some(p) = given("points") {
        match p {
            Param::Vector(v) => Some(v.len() as f64 / 2.0),
            // (A formula is one number of the list.)
            Param::Expr { expr } => Some(expr.sources().len() as f64 / 2.0),
            Param::Animated { .. } => Some(held_in(p) / 2.0),
            _ => None,
        }
    } else if given("inside").is_some() {
        counted
    } else if let Some(g) = given("grid") {
        match g {
            Param::Vector(g) => Some(g.iter().map(|v| v.max(1.0)).product()),
            _ => None,
        }
    } else {
        counted
    };
    count.unwrap_or(MOST_COPIES).min(allowed).max(1.0) as u64
}

/// The lines and curves a path is drawn with.
fn pieces(n: &Node) -> u64 {
    // (A shape by its kind: so many sides, or points.)
    let (mut segments, mut length) = (8.0, 10_000.0);
    if n.params.contains_key("sides") {
        segments += 2.0 * most(n, "sides").unwrap_or(1e6);
    }
    match n.params.get("points") {
        Some(Param::Vector(v)) => segments += v.len() as f64,
        // (A formula for each number of a list.)
        Some(Param::Expr { expr }) if expr.sources().len() > 1 => segments += expr.sources().len() as f64,
        Some(p) => segments += most(n, "points").unwrap_or(1e6).max(held_in(p)),
        None => {}
    }
    for key in ["d", "to", "mix"] {
        match n.params.get(key) {
            Some(Param::Text(d)) if !d.starts_with('$') => {
                // (A morph's targets, or other states, `|` between them, each.)
                for d in d.split('|') {
                    let m = measure(d);
                    segments += m.0 as f64;
                    length = if key == "d" { m.1 } else { length.max(m.1) };
                }
            }
            // (Rules let no setting give a path.)
            Some(_) => (segments, length) = (1e6, 1e9),
            None => {}
        }
    }
    if n.params.contains_key("rough") {
        let size = match n.params.get("rough") {
            Some(Param::Vector(v)) => v.get(1).copied().unwrap_or(0.5),
            Some(Param::Number(_)) => 20.0,
            _ => 0.5,
        };
        segments += (length / size.max(0.5) * 5.0).min(MOST_ROUGH);
    }
    if let Some(dash) = n.params.get("dash") {
        let dashes = match dash {
            Param::Vector(v) if !v.is_empty() => length / v.iter().sum::<f64>().max(1e-3) * v.len() as f64,
            Param::Number(v) => length / v.max(1e-3),
            _ => MOST_DASHES,
        };
        segments += dashes.min(MOST_DASHES) * 4.0;
    }
    segments.min(1e12) as u64
}

/// The numbers in a param.
fn held_in(p: &Param) -> f64 {
    match p {
        Param::Animated { keys, .. } => keys.iter().map(|k| k.v.len()).max().unwrap_or(0) as f64,
        _ => 0.0,
    }
}

/// How many lines and curves are in a path's text, and how long they are at
/// most.
fn measure(d: &str) -> (u64, f64) {
    let (mut segments, mut length) = (0u64, 0.0f64);
    let (mut at, mut start) = ([0.0f64; 2], [0.0f64; 2]);
    let mut command = 'M';
    let mut args: Vec<f64> = Vec::new();
    let mut rest = d.trim_start();
    let wanted = |c: char| match c.to_ascii_uppercase() {
        'M' | 'L' | 'T' => 2,
        'H' | 'V' => 1,
        'C' => 6,
        'S' | 'Q' => 4,
        'A' => 7,
        _ => 0,
    };
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        let Some(c) = rest.chars().next() else { break };
        if c.is_ascii_alphabetic() {
            (command, rest) = (c, &rest[1..]);
            args.clear();
            if c.eq_ignore_ascii_case(&'z') {
                segments += 1;
                length += (start[0] - at[0]).hypot(start[1] - at[1]);
                at = start;
            }
            continue;
        }
        let end = number_end(rest);
        if end == 0 {
            // (Nothing a path has.)
            rest = &rest[c.len_utf8()..];
            continue;
        }
        args.push(rest[..end].parse().unwrap_or(0.0));
        rest = &rest[end..];
        let n = wanted(command);
        if n == 0 || args.len() < n {
            continue;
        }
        segments += 1;
        let from = if command.is_ascii_lowercase() { at } else { [0.0; 2] };
        let to = match command.to_ascii_uppercase() {
            'H' => [from[0] + args[0], at[1]],
            'V' => [at[0], from[1] + args[0]],
            _ => [from[0] + args[n - 2], from[1] + args[n - 1]],
        };
        // Along the points that bend it: never shorter than the curve.
        let mut was = at;
        match command.to_ascii_uppercase() {
            'C' | 'S' | 'Q' => {
                for p in args[..n].chunks(2) {
                    let p = [from[0] + p[0], from[1] + p[1]];
                    length += (p[0] - was[0]).hypot(p[1] - was[1]);
                    was = p;
                }
            }
            'A' => length += (args[0].abs() + args[1].abs()) * 6.3 + (to[0] - at[0]).hypot(to[1] - at[1]),
            'M' => start = to,
            _ => length += (to[0] - at[0]).hypot(to[1] - at[1]),
        }
        at = to;
        args.clear();
    }
    (segments, if length.is_finite() { length } else { 1e12 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(json: &str) -> Node {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn paths_are_measured() {
        assert_eq!(measure("M0 0H100V50h-100z").0, 5);
        assert!((measure("M0 0H100V50h-100z").1 - 300.0).abs() < 1e-9);
        let (n, l) = measure("M10,10 L20 10 30 10-5.5e1 10");
        assert!(n == 4 && (l - 105.0).abs() < 1e-9, "{n} {l}");
        // Curves: along the points that bend them.
        assert!((measure("M0 0C0 10 10 10 10 0").1 - 30.0).abs() < 1e-9);
        assert!(measure("M0 0a50 50 0 1 1 100 0").1 > 100.0);
        // What is no path is no end.
        assert_eq!(measure("").0, 0);
        measure("M1e999 -1e999 L ;;; é ..");
        assert!(measure(&format!("M0 0{}", "L1 1 ".repeat(50_000))).0 > 50_000);
    }

    #[test]
    fn bones_that_hang_from_one_another_are_layers() {
        let figure = |parents: &[Option<usize>]| {
            let item = |k: usize, p: &Option<usize>| match p {
                Some(p) => format!(r#"{{"id": "b{k}", "parent": "b{p}"}}"#),
                None => format!(r#"{{"id": "b{k}"}}"#),
            };
            let items: Vec<String> = parents.iter().enumerate().map(|(k, p)| item(k, p)).collect();
            Size::of_node(
                &node(&format!(r#"{{"op": "rig", "items": [{}]}}"#, items.join(","))),
                0,
                0,
            )
        };
        // All from the first, or one from the other, in whatever order.
        assert_eq!(figure(&[None, Some(0), Some(0), Some(0)]).layers, 3);
        let line = |n: usize| (0..n).map(|k| k.checked_sub(1)).collect::<Vec<_>>();
        assert_eq!(figure(&line(99)).layers, 100);
        let back: Vec<Option<usize>> = (0..40).map(|k| (k < 39).then_some(k + 1)).collect();
        assert_eq!(figure(&back).layers, 41);
        // Two lines: the longer one counts.
        assert_eq!(
            figure(&[None, Some(0), Some(1), None, Some(3), Some(4), Some(5)]).layers,
            5
        );
        // A ring of bones, and a parent that isn't there, are no line (checks
        // say so).
        assert!(figure(&[Some(1), Some(2), Some(0)]).layers <= 4);
        assert_eq!(figure(&[Some(9)]).layers, 2);
        // The largest figure of a real pack has 10 in a line.
        assert!(figure(&line(10)).too_much().is_none());
        let why = figure(&line(1_950)).too_much().unwrap();
        assert!(
            why.contains("1951 of its nodes are on top of one another (at most 100)"),
            "{why}"
        );
        assert!(figure(&line(2_400)).too_much().is_some());
    }

    #[test]
    fn what_a_node_draws_is_counted() {
        let size = |json: &str| Size::of_node(&node(json), 0, 0);
        let plain = size(r#"{"op": "path", "params": {"d": "M0 0H100V100H0Z"}}"#);
        assert!(plain.nodes == 1 && plain.pieces < 20 && plain.effects == 0);
        let dashed = size(r#"{"op": "path", "params": {"d": "M0 0H1000", "stroke": 2, "dash": [5, 5]}}"#);
        assert!(dashed.pieces > 400 && dashed.pieces < 1200, "{}", dashed.pieces);
        let rough = size(r#"{"op": "path", "params": {"d": "M0 0H1000", "rough": [2, 10]}}"#);
        assert!(rough.pieces > 400 && rough.pieces < 600, "{}", rough.pieces);
        // As fine as it can be: what the renderer makes of it at most.
        // Through a setting, or by its kind: as many as it can be.
        assert!(size(r#"{"op": "path", "params": {"d": "$shape"}}"#).pieces >= 1_000_000);
        assert!(size(r#"{"op": "path", "params": {"kind": "polygon", "sides": 300000}}"#).pieces >= 300_000);
        assert!(size(r#"{"op": "path", "params": {"kind": "polygon", "sides": "$n"}}"#).pieces >= 1_000_000);
        assert!(
            size(r#"{"op": "path", "params": {"kind": "polygon", "sides": {"keys": [[0, 3], [1, 900000]]}}}"#).pieces
                >= 900_000
        );
        assert!(size(r#"{"op": "path", "params": {"d": "M0 0L1 1", "dash": "$dash"}}"#).pieces >= 400_000);
        let points: Vec<String> = (0..4_000).map(|i| i.to_string()).collect();
        assert!(
            size(&format!(
                r#"{{"op": "path", "params": {{"points": [{}]}}}}"#,
                points.join(",")
            ))
            .pieces
                >= 4_000
        );
        // A formula for each number of a list, or one for all of them.
        let curve = size(r#"{"op": "path", "params": {"points": {"expr": ["t", "0", "2 * t", "9"]}}}"#);
        assert!(curve.pieces < 30, "{}", curve.pieces);
        assert!(size(r#"{"op": "path", "params": {"points": {"expr": "t"}}}"#).pieces >= 1_000_000);
        let fine = size(r#"{"op": "path", "params": {"d": "M0 0H1000000", "rough": [2, 0.0001], "dash": [0, 0]}}"#);
        assert!(fine.pieces > 400_000 && fine.pieces < 500_000, "{}", fine.pieces);
        let drawn = |json: &str| {
            let s = size(json);
            (s.effects, s.points)
        };
        assert_eq!(drawn(r#"{"op": "snowfall"}"#), (1, 6));
        assert_eq!(drawn(r#"{"op": "gradient"}"#), (0, 3));
        assert_eq!(drawn(r#"{"op": "composite"}"#), (0, 1));
        assert_eq!(drawn(r#"{"op": "corner_pin"}"#), (0, 1));
        assert_eq!(drawn(r#"{"op": "mask"}"#), (0, 0));
        assert_eq!(drawn(r#"{"op": "blur"}"#), (1, 6));
        assert_eq!(drawn(r#"{"op": "shape"}"#), (0, 1));
        assert_eq!(drawn(r#"{"op": "path", "params": {"d": "M0 0h9"}}"#), (0, 0));
        let rig = size(r#"{"op": "rig", "items": [{"id": "a"}, {"id": "b"}]}"#);
        assert_eq!((rig.nodes, rig.effects), (5, 0));
        // A chart is several for each value, and a camera one for each layer.
        for (values, nodes) in [
            ("[1, 2, 3]", 25),
            (r#"{"keys": [[0, [1, 2, 3, 4]], [1, [4, 3, 2, 1]]]}"#, 33),
        ] {
            let chart =
                format!(r#"{{"op": "block", "params": {{"kind": "bar_chart", "values": {values}, "labels": "a,b"}}}}"#);
            assert_eq!(size(&chart).nodes, nodes, "{values}");
        }
        let layers: Vec<String> = (0..50).map(|i| format!(r#"{{"id": "i{i}", "source": "a"}}"#)).collect();
        let scene = format!(
            r#"{{"a": {{"op": "solid"}}, "s": {{"op": "scene2d", "items": [{}]}}}}"#,
            layers.join(",")
        );
        let mut graph: BTreeMap<NodeId, Node> = serde_json::from_str(&scene).unwrap();
        let count = |g: &BTreeMap<NodeId, Node>| Size::of(g, &mut |_| None).nodes;
        assert_eq!(count(&graph), 1 + 101);
        for k in 0..10 {
            graph.insert(format!("c{k}"), node(r#"{"op": "camera2d", "inputs": {"scene": "s"}}"#));
        }
        assert_eq!(count(&graph), 1 + 101 + 10 * 51);
        assert_eq!(size(r#"{"op": "text", "params": {"text": "hello"}}"#).letters, 5);
        for (copies_, params) in [
            (40, r#"{"scatter": [0, 0, 9, 9]}"#),
            (7, r#"{"scatter": [0, 0, 9, 9], "count": 7}"#),
            (20_000, r#"{"scatter": [0, 0, 9, 9], "count": 1e6}"#),
            (20_000, r#"{"scatter": [0, 0, 9, 9], "count": "$many"}"#),
            (12, r#"{"grid": [3, 4], "spacing": 9}"#),
            (3, r#"{"points": [0, 0, 1, 1, 2, 2]}"#),
            (20_000, r#"{"points": "$points"}"#),
            (3, r#"{"points": {"expr": ["0", "$sag", "9", "$sag * 2", "18", "0"]}}"#),
            (2, r#"{"points": {"keys": [[0, [0, 0, 1, 1]], [1, [0, 0, 9, 9]]]}}"#),
            (
                30,
                r#"{"grid": {"expr": ["$length / 9", "1"]}, "spacing": 9, "most": 30}"#,
            ),
            (30, r#"{"scatter": [0, 0, 9, 9], "count": "$many", "most": 30}"#),
            (7, r#"{"scatter": [0, 0, 9, 9], "count": 7, "most": 30}"#),
            (
                20_000,
                r#"{"scatter": [0, 0, 9, 9], "count": "$many", "most": "$most"}"#,
            ),
            (20_000, r#"{"scatter": [0, 0, 9, 9], "count": 1e6, "most": 1e9}"#),
            (20_000, r#"{"grid": "$grid", "spacing": 9}"#),
            (20_000, r#"{"along": "$line"}"#),
            (20_000, r#"{"along": "M0 0H1000", "spacing": "$gap"}"#),
            (
                5_000,
                r#"{"scatter": [0, 0, 9, 9], "count": {"keys": [[0, 1], [1, 5000]]}}"#,
            ),
            (20_000, r#"{"scatter": [0, 0, 9, 9], "count": {"expr": "9 * $n"}}"#),
            (10, r#"{"along": "M0 0H1000"}"#),
            (20_000, r#"{"along": "M0 0H1000000", "spacing": 0.01}"#),
        ] {
            let n = node(&format!(r#"{{"op": "instances", "params": {params}}}"#));
            assert_eq!(copies(&n), copies_, "{params}");
        }
    }

    #[test]
    fn keys_formulas_and_words_are_counted() {
        let graph = |json: &str| -> Size {
            let nodes: BTreeMap<NodeId, Node> = serde_json::from_str(json).unwrap();
            Size::of(&nodes, &mut |op| {
                op.starts_with("p:").then(|| Size {
                    nodes: 7,
                    ..Size::default()
                })
            })
        };
        let keys: Vec<String> = (0..3_000).map(|i| format!("[{i}, [1, 2]]")).collect();
        let s = graph(&format!(
            r#"{{"a": {{"op": "solid", "params": {{"x": {{"keys": [{}]}}, "y": [1, 2, 3]}}}}}}"#,
            keys.join(",")
        ));
        assert_eq!(s.values, 3_000 * 3 + 3);
        // A room with people in it holds many: they are only held.
        let of = |values: u64| Size { values, ..s }.too_much();
        assert_eq!(of(900_000), None);
        assert!(of(1_100_000).is_some_and(|why| why.contains("1100000 numbers and letters (at most 1000000)")));
        let s = graph(r#"{"a": {"op": "solid", "params": {"x": {"expr": ["sin(t)", "cos(t) + 1"]}}}}"#);
        assert_eq!(s.values, 6 + 10);
        // In bones as well.
        let s =
            graph(r#"{"a": {"op": "rig", "items": [{"id": "b", "pivot": [1, 2], "rotation": {"expr": "sin(t)"}}]}}"#);
        assert_eq!(s.values, 8);
        // What a part is given counts where it is given.
        let long = "x".repeat(500);
        let s = graph(&format!(
            r#"{{"a": {{"op": "p:t", "params": {{"text": "{long}", "size": {{"expr": "1 + 1"}}}}}}}}"#
        ));
        assert_eq!((s.letters, s.values, s.nodes), (500, 5, 7));
        // Copies of a text, also through what it is drawn by.
        let s = graph(&format!(
            r#"{{"t": {{"op": "text", "params": {{"text": "{long}", "font": "ultrafast:sans"}}}},
                "b": {{"op": "opacity", "inputs": {{"source": "t"}}}},
                "c": {{"op": "instances", "params": {{"scatter": [0, 0, 9, 9], "count": 9000}}, "inputs": {{"source": "b"}}}}}}"#
        ));
        assert_eq!(s.letters, 500 + 50 * 500);
        assert!(graph(r#"{"r": {"op": "repeater", "params": {"count": 5000}}}"#).effects >= 5_000);
        assert!(
            graph(r#"{"r": {"op": "repeater", "params": {"count": "$n"}}}"#)
                .too_much()
                .is_some()
        );
    }

    #[test]
    fn copies_count_for_what_they_copy() {
        let nodes: BTreeMap<NodeId, Node> = serde_json::from_str(
            r#"{"leaf": {"op": "path", "params": {"d": "M0 0L1 1L2 2L3 3L4 4"}},
                "many": {"op": "instances", "params": {"scatter": [0, 0, 9, 9], "count": 100}, "inputs": {"source": "leaf"}},
                "more": {"op": "instances", "params": {"scatter": [0, 0, 9, 9], "count": 1000}, "inputs": {"source": "many"}}}"#,
        )
        .unwrap();
        let s = Size::of(&nodes, &mut |_| None);
        let leaf = pieces(&nodes["leaf"]);
        assert!(leaf >= 5);
        assert_eq!(s.pieces, leaf + 100 * leaf + 100_000 * leaf);
        assert_eq!((s.nodes, s.layers, s.copies), (3, 3, 2));
        // What the renderer stamps instead of drawing it piece by piece.
        let mut nodes = nodes;
        let more = nodes.get_mut("more").unwrap();
        more.params.insert("count".into(), Param::Number(1e9));
        assert!(Size::of(&nodes, &mut |_| None).pieces < MOST_MERGED + 10_000);
    }
}
