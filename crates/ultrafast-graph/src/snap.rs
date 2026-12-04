//! Things that stay where they touch: a `snap` is a list of points stuck to
//! other points, a `touch` a list of points that should meet (it moves
//! nothing). Here is what each line says, and which one counts at a moment;
//! where the points are is worked out once the film is laid out.

use crate::{Document, Item, Node, NodeId, Param};
use std::collections::{BTreeMap, BTreeSet};

/// Lists of holds. No picture: nothing reads them.
pub const OPS: &[&str] = &["snap", "touch"];

pub fn is_list(n: &Node) -> bool {
    OPS.contains(&n.op.as_str())
}

/// Begins a text that names a point, with the graph it was written in: what a
/// component is given names things around it, not in it.
const SCOPED: char = '\u{2}';

/// `name`, as it is written in the graph at `prefix`.
pub fn scoped(prefix: &str, name: &str) -> String {
    format!("{SCOPED}{prefix}{SCOPED}{name}")
}

/// Takes such a text apart: the prefix of its graph, and the name.
pub fn unscoped(s: &str) -> Option<(&str, &str)> {
    s.strip_prefix(SCOPED)?.split_once(SCOPED)
}

/// What of a thing a name means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// Itself: its (0, 0), where a part or a figure stands.
    Itself,
    /// An item of it (`figure#bone`).
    Item(String),
    /// A point or a param of it (`cup.handle`).
    Point(String),
}

/// A node, and what of it is meant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Name {
    pub node: NodeId,
    pub part: Part,
}

impl Name {
    /// `thing`, `thing.point` or `figure#bone`. Ids may hold dots and #: the
    /// longest one that is a node counts.
    pub fn of(s: &str, nodes: &BTreeMap<NodeId, Node>) -> Option<Name> {
        let name = |node: &str, part| Name {
            node: node.to_string(),
            part,
        };
        if nodes.contains_key(s) {
            return Some(name(s, Part::Itself));
        }
        let mut best = None;
        for (i, c) in s.char_indices().filter(|(_, c)| matches!(c, '.' | '#')) {
            let (node, rest) = (&s[..i], s[i + 1..].to_string());
            if nodes.contains_key(node) && !rest.is_empty() {
                best = Some(match c {
                    '#' => name(node, Part::Item(rest)),
                    _ => name(node, Part::Point(rest)),
                });
            }
        }
        best
    }
}

/// Whether a text could be a point's name.
pub fn may_name(s: &str) -> bool {
    !s.is_empty() && s.len() < 200 && !s.starts_with(['$', '@', '#']) && !s.contains([' ', ','])
}

/// What a document's own lists and names tie together: where what moves goes
/// depends on more than what it reads.
#[derive(Debug, Clone, PartialEq)]
pub struct Tie {
    /// The node that moves (None: it can't be told, it may be any).
    pub moves: Option<NodeId>,
    /// What that depends on: the two things, all they are drawn from and all
    /// they are seen through.
    pub on: BTreeSet<NodeId>,
    /// The line, as it is written (a name: nothing, its node says it).
    pub said: String,
}

/// Whether the lists of a component, or of those in it, name what it is given
/// (`$cup`).
fn names_given(doc: &Document, component: &str, depth: usize) -> bool {
    let Some(c) = doc.components.get(component).filter(|_| depth < 16) else {
        return false;
    };
    let given = |p: &Param| matches!(p, Param::Text(s) if s.starts_with('$'));
    c.nodes.values().any(|n| {
        let list = n.op == "snap" && n.items.iter().any(|i| i.params.values().any(given));
        list || names_given(doc, &n.op, depth + 1)
    })
}

/// The lines of a document's own lists, the points its nodes name, the
/// instances whose lists name what they are given, and the things its figures
/// handle. (What else a component has is part of the component.)
pub fn ties(doc: &Document) -> Vec<Tie> {
    let nodes = &doc.nodes;
    let named = |s: &str| Name::of(s, nodes).filter(|_| may_name(s)).map(|n| n.node);
    let mut over: BTreeMap<&str, Vec<&NodeId>> = BTreeMap::new();
    for (id, n) in nodes {
        for s in n.sources() {
            over.entry(s).or_default().push(id);
        }
    }
    let around = |id: &NodeId| {
        let mut out: BTreeSet<NodeId> = [id.clone()].into();
        let mut up = vec![id];
        while let Some(at) = up.pop() {
            let more = over.get(at.as_str()).into_iter().flatten();
            up.extend(more.filter(|r| out.insert((**r).clone())));
        }
        let mut down = vec![id];
        let mut seen: BTreeSet<&NodeId> = BTreeSet::new();
        while let Some(at) = down.pop() {
            for s in nodes.get(at).into_iter().flat_map(Node::sources) {
                if seen.insert(s) {
                    down.push(s);
                }
            }
        }
        out.extend(seen.into_iter().cloned());
        out
    };
    let mut out = Vec::new();
    for (id, n) in nodes {
        if n.op == "snap" {
            for i in &n.items {
                let text = |k: &str| match i.params.get(k) {
                    Some(Param::Text(s)) => Some(s.as_str()),
                    _ => None,
                };
                let moves = text("what").and_then(named);
                let to = text("to").map(named);
                let on = match (&moves, &to) {
                    (Some(a), None) => around(a),
                    (Some(a), Some(Some(b))) => around(a).into_iter().chain(around(b)).collect(),
                    // (Shots have it, or nothing does.)
                    _ => nodes.keys().cloned().collect(),
                };
                let said = serde_json::to_string(i).unwrap_or_default();
                out.push(Tie { moves, on, said });
            }
            continue;
        }
        if !n.inputs.is_empty() && names_given(doc, &n.op, 0) {
            out.push(Tie {
                moves: Some(id.clone()),
                on: around(id)
                    .into_iter()
                    .chain(n.inputs.values().flat_map(around))
                    .collect(),
                said: String::new(),
            });
        }
        for p in n.params.values() {
            let Param::Text(s) = p else { continue };
            let Some(to) = named(s).filter(|to| to != id) else {
                continue;
            };
            out.push(Tie {
                moves: Some(id.clone()),
                on: around(id).into_iter().chain(around(&to)).collect(),
                said: String::new(),
            });
        }
        // What a figure handles goes by what it does, and it by where that
        // is: they all go together. (An instance says what its figure does.)
        let things: Vec<&str> = crate::rig::things_named(&n.items).collect();
        if things.is_empty() {
            continue;
        }
        match things.iter().map(|s| named(s)).collect::<Option<BTreeSet<NodeId>>>() {
            // (Shots have one, or nothing does.)
            None => out.push(Tie {
                moves: None,
                on: nodes.keys().cloned().collect(),
                said: String::new(),
            }),
            Some(mut all) => {
                all.insert(id.clone());
                let on: BTreeSet<NodeId> = all.iter().flat_map(around).collect();
                out.extend(all.into_iter().map(|moves| Tie {
                    moves: Some(moves),
                    on: on.clone(),
                    said: String::new(),
                }));
            }
        }
    }
    out
}

/// What a point is stuck to.
#[derive(Debug, Clone, PartialEq)]
pub enum To {
    /// A thing, by name.
    Named(String),
    /// A place, where what is stuck to it is drawn.
    Place(Param),
}

/// What a thing does after it was let go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Then {
    /// It stays where it was left.
    Stay,
    /// It goes back to where it is drawn.
    Back,
}

/// One line of a list.
#[derive(Debug, Clone, PartialEq)]
pub struct Hold {
    /// What messages call it: `list#line`.
    pub id: String,
    pub what: String,
    /// The point of `what`, px on it, when its name doesn't say.
    pub at: Option<Param>,
    pub to: To,
    pub to_at: Option<Param>,
    pub when: Span,
    /// Degrees added where it turns with what it is stuck to; None: only
    /// when both points face a way.
    pub turn: Option<Turn>,
    /// It takes the size of what it is stuck to.
    pub size: bool,
    /// Px from there.
    pub offset: Option<Param>,
    /// How far along the line it is stuck to, 0..1 (None: the nearest place).
    pub along: Option<Param>,
    /// Px a touch may be off.
    pub within: Option<f64>,
    /// It says what happens once it is let go.
    pub lands: bool,
}

/// Whether something turns with what it is stuck to.
#[derive(Debug, Clone, PartialEq)]
pub enum Turn {
    No,
    /// With it, and this many degrees more.
    With(Param),
}

/// When a hold lasts, on the clock of its list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub from: f64,
    pub until: f64,
    /// Seconds it takes to get there, until `from`.
    pub before: Option<f64>,
    /// Seconds it takes to let go, from `until`.
    pub after: Option<f64>,
    pub then: Then,
    /// Px it rises on its way there.
    pub arc: f64,
}

impl Span {
    pub const ALWAYS: Span = Span {
        from: f64::NEG_INFINITY,
        until: f64::INFINITY,
        before: None,
        after: None,
        then: Then::Stay,
        arc: 0.0,
    };

    /// Whether it counts in the frame at `t`.
    pub fn holds(&self, t: f64) -> bool {
        self.from <= t + EARLY && t + EARLY < self.until
    }
}

/// Holds change this much before their frame, so a frame's own time, worked
/// out through several clocks, is never just short of it.
pub const EARLY: f64 = 1e-6;

/// What is wrong with a line.
#[derive(Debug, Clone, PartialEq)]
pub struct Wrong {
    pub at: String,
    pub why: String,
    pub error: bool,
}

/// What lines may say besides `id`.
pub const KEYS: &[&str] = &[
    "what", "at", "to", "to_at", "from", "until", "before", "after", "turn", "size", "offset", "along", "arc", "then",
    "within",
];

impl Hold {
    /// `what` stuck to `to`, always.
    pub fn always(id: &str, what: &str, to: &str) -> Hold {
        Hold {
            id: id.to_string(),
            what: what.to_string(),
            at: None,
            to: To::Named(to.to_string()),
            to_at: None,
            when: Span::ALWAYS,
            turn: None,
            size: false,
            offset: None,
            along: None,
            within: None,
            lands: false,
        }
    }

    /// The holds a list says, and what is wrong with it.
    pub fn all(id: &str, n: &Node) -> (Vec<Hold>, Vec<Wrong>) {
        let (mut out, mut bad) = (Vec::new(), Vec::new());
        // (What a figure does with things goes by the figure.)
        let id = id.strip_suffix(crate::rig::THINGS).unwrap_or(id);
        for (k, i) in n.items.iter().enumerate() {
            let at = format!("{id}#{}", i.name(k));
            match Hold::of(&at, i) {
                Ok(h) => out.push(h),
                Err(why) => bad.push(Wrong { at, why, error: true }),
            }
        }
        (out, bad)
    }

    pub fn of(id: &str, i: &Item) -> Result<Hold, String> {
        let text = |k: &str| match i.params.get(k) {
            Some(Param::Text(s)) => Some(s.clone()),
            _ => None,
        };
        let point = |k: &str| i.params.get(k).filter(|p| !matches!(p, Param::Text(_))).cloned();
        let num = |k: &str| i.params.get(k).and_then(|p| p.eval(0.0)?.first().copied());
        let what = text("what").ok_or("`what`: say what is stuck, as \"cup.handle\"")?;
        let to = match i.params.get("to") {
            Some(Param::Text(s)) => To::Named(s.clone()),
            Some(p) if p.eval(0.0).is_some_and(|v| v.len() >= 2) => To::Place(p.clone()),
            _ => return Err("`to`: say what it is stuck to, as \"hunter.hand_near\", or a place [x, y]".into()),
        };
        let when = Span {
            from: num("from").unwrap_or(f64::NEG_INFINITY),
            until: num("until").unwrap_or(f64::INFINITY),
            before: num("before").map(|s| s.max(0.0)),
            after: num("after").map(|s| s.max(0.0)),
            then: match text("then").as_deref() {
                Some("back") => Then::Back,
                _ => Then::Stay,
            },
            arc: num("arc").unwrap_or(0.0),
        };
        if when.until <= when.from {
            return Err(format!("it ends ({} s) before it begins ({} s)", when.until, when.from));
        }
        Ok(Hold {
            id: id.to_string(),
            what,
            at: point("at"),
            to,
            to_at: point("to_at"),
            when,
            turn: match i.params.get("turn") {
                None => None,
                Some(Param::Bool(true)) => Some(Turn::With(Param::Number(0.0))),
                Some(Param::Bool(false)) => Some(Turn::No),
                Some(p) => Some(Turn::With(p.clone())),
            },
            size: matches!(i.params.get("size"), Some(Param::Bool(true))),
            offset: point("offset"),
            along: point("along"),
            within: num("within"),
            lands: text("then").is_some(),
        })
    }
}

/// Where something is, by its holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Stand {
    /// Held by nothing: where it is drawn.
    Free,
    /// In a hold.
    On(usize),
    /// Where a hold left it.
    Left(usize),
}

/// Where something is at a moment: on its way from one place to another.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Now {
    pub from: Stand,
    pub to: Stand,
    /// How far on its way, 0..1.
    pub u: f64,
    /// Px it rises on the way.
    pub arc: f64,
}

impl Now {
    fn at(s: Stand) -> Now {
        Now {
            from: s,
            to: s,
            u: 1.0,
            arc: 0.0,
        }
    }
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Where something with these holds (sorted by when they begin) is at `t`, in
/// the frame at `frame`: which hold counts is the frame's, how far on its way
/// it is the moment's. `stays`: let go, it stays where it was left unless its
/// hold says otherwise (a limb goes back to its pose). `lead`: seconds it
/// takes to get to a hold that doesn't say, and to let go.
pub fn now(holds: &[Span], t: f64, frame: f64, stays: bool, lead: f64) -> Now {
    // (Of two at once the later one counts.)
    if let Some(i) = holds.iter().rposition(|h| h.holds(frame)) {
        // The frame a hold begins in opens before it does: until then what
        // goes there is still on its way, as in the frame before.
        if t + EARLY < holds[i].from {
            let way = now(holds, t, t, stays, lead);
            if way.to == Stand::On(i) {
                return way;
            }
        }
        return Now::at(Stand::On(i));
    }
    let gone = |h: &Span| h.until <= frame + EARLY;
    let last = (0..holds.len()).filter(|i| gone(&holds[*i])).max_by(|a, b| {
        let of = |i: &usize| (holds[*i].until, holds[*i].from);
        of(a).partial_cmp(&of(b)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let next = holds.iter().position(|h| h.from > frame + EARLY);
    let left = last.map(|i| (i, &holds[i], stays && holds[i].then == Then::Stay));
    let going = |from: Stand, to: Stand, a: f64, b: f64, arc: f64| Now {
        from,
        to,
        u: smooth(if b > a { (t - a) / (b - a) } else { 1.0 }),
        arc,
    };
    if let Some(n) = next {
        let h = &holds[n];
        let before = h.before.unwrap_or(lead);
        // Straight from one to the next, when there is no time to let go.
        if let Some((i, l, false)) = left
            && h.from - l.until <= before + l.after.unwrap_or(lead) + EARLY
        {
            return going(Stand::Left(i), Stand::On(n), l.until, h.from, h.arc);
        }
        let start = left.map_or(f64::NEG_INFINITY, |(_, l, _)| l.until).max(h.from - before);
        if before > 0.0 && frame + EARLY >= start {
            let from = match left {
                Some((i, _, true)) => Stand::Left(i),
                _ => Stand::Free,
            };
            return going(from, Stand::On(n), start, h.from, h.arc);
        }
    }
    match left {
        None => Now::at(Stand::Free),
        Some((i, _, true)) => Now::at(Stand::Left(i)),
        Some((i, l, false)) => {
            let after = l.after.unwrap_or(lead);
            match t < l.until + after {
                true => going(Stand::Left(i), Stand::Free, l.until, l.until + after, 0.0),
                false => Now::at(Stand::Free),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(items: &str) -> Node {
        serde_json::from_str(&format!(r#"{{"op":"snap","items":[{items}]}}"#)).unwrap()
    }

    #[test]
    fn names_are_read_by_the_nodes_there_are() {
        let nodes: BTreeMap<NodeId, Node> = ["cup", "shot.1", "shot.1.cup", "man"]
            .map(|id| (id.to_string(), Node::default()))
            .into();
        let of = |s: &str| Name::of(s, &nodes).map(|n| (n.node, n.part));
        let is = |node: &str, part| Some((node.to_string(), part));
        assert_eq!(of("cup"), is("cup", Part::Itself));
        assert_eq!(of("cup.handle"), is("cup", Part::Point("handle".into())));
        assert_eq!(of("man#hand_near"), is("man", Part::Item("hand_near".into())));
        assert_eq!(of("shot.1"), is("shot.1", Part::Itself));
        assert_eq!(of("shot.1.door"), is("shot.1", Part::Point("door".into())));
        assert_eq!(of("shot.1.cup.lip"), is("shot.1.cup", Part::Point("lip".into())));
        assert_eq!(of("dog.nose"), None);
        assert_eq!(of("cup."), None);
    }

    #[test]
    fn what_is_given_to_lists_ties_too() {
        let doc = |to: &str| {
            Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 3}, "output": "film",
                "components": {
                    "holder": {"output": "arm", "inputs": ["thing"], "nodes": {
                        "arm": {"op": "path", "params": {"kind": "circle", "radius": 5, "center": [10, 10]}},
                        "list": {"op": "snap", "items": [{"what": "arm", "to": to}]}}},
                    "outer": {"output": "in", "inputs": ["thing"], "nodes": {
                        "in": {"op": "holder", "inputs": {"thing": "$thing"}}}}},
                "nodes": {
                    "cup": {"op": "path", "params": {"kind": "circle", "radius": 2, "center": [10, 10]}},
                    "moved": {"op": "transform", "inputs": {"source": "cup"}, "params": {"position": [30, 10]}},
                    "who": {"op": "outer", "inputs": {"thing": "cup"}},
                    "other": {"op": "path", "params": {"kind": "circle", "radius": 2, "center": [10, 10]}},
                    "all": {"op": "over", "inputs": ["moved", "who"]},
                    "film": {"op": "over", "inputs": ["all", "other"]}}})
                .to_string(),
            )
            .unwrap()
        };
        let found = ties(&doc("$thing"));
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].moves.as_deref(), Some("who"));
        // (What moves the cup where it is seen counts, though `who` doesn't
        // read it.)
        let on: Vec<&str> = found[0].on.iter().map(String::as_str).collect();
        assert_eq!(on, ["all", "cup", "film", "moved", "who"]);
        assert!(ties(&doc("arm")).is_empty());
    }

    #[test]
    fn a_figure_and_what_it_handles_are_tied() {
        let doc = |what: &str, to: &str| {
            Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 3}, "output": "film",
                "components": {"person": {"output": "figure", "rest": "figure", "nodes": {"a": {"op": "shape"},
                    "figure": {"op": "rig", "items": [{"id": "body", "pivot": [0, 0], "source": "a"}]}}}},
                "nodes": {
                    "cup": {"op": "shape"}, "table": {"op": "shape"}, "hat": {"op": "shape"}, "film": {"op": "over", "inputs": ["cup", "hat"]},
                    "man": {"op": "person", "items": [{"do": "pick_up", "what": what, "at": 1}, {"do": "put_down", "at": 2, "to": to}]}}})
                .to_string(),
            )
            .unwrap()
        };
        let moved = |d: &Document| -> Vec<(String, Vec<String>)> {
            ties(d)
                .into_iter()
                .map(|t| (t.moves.unwrap_or_else(|| "any".into()), t.on.into_iter().collect()))
                .collect()
        };
        // All three go together; who shows them counts too.
        let on = ["cup", "film", "man", "table"].map(String::from).to_vec();
        let of = |id: &str| (id.to_string(), on.clone());
        assert_eq!(moved(&doc("cup.rim", "table.top")), ["cup", "man", "table"].map(of));
        // A place is no thing, and a thing that isn't here may be in a shot.
        let d = Document::from_json(
            &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 3}, "output": "cup",
            "nodes": {"cup": {"op": "shape"},
                "man": {"op": "rig", "items": [{"id": "body", "pivot": [0, 0], "source": "cup"}, {"do": "sit", "to": [4, 5]}]}}})
            .to_string(),
        )
        .unwrap();
        assert!(ties(&d).is_empty());
        assert_eq!(moved(&doc("ball", "table.top"))[0].0, "any");
    }

    #[test]
    fn lines_are_read() {
        let n = list(
            r#"{"what":"cup.handle","to":"man.hand","from":2.1,"until":4,"turn":true,"before":0.4,"arc":30},
            {"id":"put","what":"cup","at":[3,4],"to":[400,700],"from":4,"then":"back","turn":-20,"size":true}"#,
        );
        let (holds, bad) = Hold::all("holds", &n);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(holds[0].id, "holds#0");
        assert_eq!(holds[0].to, To::Named("man.hand".into()));
        assert_eq!((holds[0].when.from, holds[0].when.until), (2.1, 4.0));
        assert_eq!((holds[0].when.before, holds[0].when.after), (Some(0.4), None));
        assert_eq!(holds[0].turn, Some(Turn::With(Param::Number(0.0))));
        assert_eq!(holds[1].id, "holds#put");
        assert_eq!(holds[1].to, To::Place(Param::Vector(vec![400.0, 700.0])));
        assert_eq!(holds[1].at, Some(Param::Vector(vec![3.0, 4.0])));
        assert_eq!(holds[1].turn, Some(Turn::With(Param::Number(-20.0))));
        assert!(holds[1].size && holds[1].when.then == Then::Back && holds[1].when.until == f64::INFINITY);
        for (line, why) in [
            (r#"{"to":"man"}"#, "`what`"),
            (r#"{"what":"cup"}"#, "`to`"),
            (r#"{"what":"cup","to":"man","from":3,"until":2}"#, "before it begins"),
        ] {
            let (_, bad) = Hold::all("holds", &list(line));
            assert!(bad[0].error && bad[0].why.contains(why), "{bad:?}");
        }
    }

    fn span(from: f64, until: f64, before: Option<f64>, after: Option<f64>) -> Span {
        Span {
            from,
            until,
            before,
            after,
            ..Span::ALWAYS
        }
    }

    #[test]
    fn a_thing_is_picked_up_and_put_down_and_stays() {
        let h = [span(2.0, 4.0, None, None)];
        let at = |t: f64| now(&h, t, t, true, 0.0);
        assert_eq!(at(1.99), Now::at(Stand::Free));
        assert_eq!(at(2.0), Now::at(Stand::On(0)));
        assert_eq!(at(3.99), Now::at(Stand::On(0)));
        assert_eq!(at(4.0), Now::at(Stand::Left(0)));
        assert_eq!(at(90.0), Now::at(Stand::Left(0)));
        // It goes to its next hold when told how long that takes.
        let h = [span(2.0, 4.0, None, None), span(5.0, 6.0, Some(0.5), None)];
        let at = |t: f64| now(&h, t, t, true, 0.0);
        assert_eq!(at(4.4), Now::at(Stand::Left(0)));
        let mid = at(4.75);
        assert_eq!((mid.from, mid.to, mid.u), (Stand::Left(0), Stand::On(1), 0.5));
        assert_eq!(at(5.0), Now::at(Stand::On(1)));
        // Told to, it goes back.
        let back = Span {
            then: Then::Back,
            ..span(2.0, 4.0, None, Some(1.0))
        };
        let mid = now(&[back], 4.5, 4.5, true, 0.0);
        assert_eq!((mid.from, mid.to, mid.u), (Stand::Left(0), Stand::Free, 0.5));
        assert_eq!(now(&[back], 5.0, 5.0, true, 0.0), Now::at(Stand::Free));
    }

    #[test]
    fn a_limb_gets_there_in_time_lets_go_and_goes_straight_on() {
        let h = [
            span(1.0, 2.0, None, None),
            span(2.4, 3.0, None, None),
            span(9.0, 10.0, Some(0.0), None),
        ];
        let at = |t: f64| now(&h, t, t, false, 0.3);
        assert_eq!(at(0.69), Now::at(Stand::Free));
        assert_eq!((at(0.85).from, at(0.85).to), (Stand::Free, Stand::On(0)));
        assert!((at(0.85).u - 0.5).abs() < 1e-9);
        assert_eq!(at(1.5), Now::at(Stand::On(0)));
        // The gap is too short to let go in.
        assert_eq!((at(2.2).from, at(2.2).to), (Stand::Left(0), Stand::On(1)));
        assert!((at(2.2).u - 0.5).abs() < 1e-9);
        // Then there is time.
        assert_eq!((at(3.15).from, at(3.15).to), (Stand::Left(1), Stand::Free));
        assert_eq!(at(3.31), Now::at(Stand::Free));
        assert_eq!(at(8.99), Now::at(Stand::Free));
        assert_eq!(at(9.0), Now::at(Stand::On(2)));
        // Nothing jumps but where it was told to take no time.
        let place = |t: f64| {
            let n = at(t);
            let of = |s: Stand| match s {
                Stand::Free => 0.0,
                Stand::On(i) | Stand::Left(i) => i as f64 + 1.0,
            };
            of(n.from) + (of(n.to) - of(n.from)) * n.u
        };
        for k in 0..8900 {
            let (a, b) = (place(k as f64 / 1000.0), place((k + 1) as f64 / 1000.0));
            assert!((a - b).abs() < 0.02, "at {k}: {a} {b}");
        }
    }

    #[test]
    fn a_frame_has_one_hold_for_all_its_moments() {
        let h = [
            span(f64::NEG_INFINITY, 2.0, None, None),
            span(2.0, f64::INFINITY, None, None),
        ];
        // The shutter of the frame at 2.0 opens before it.
        for t in [1.99, 2.0, 2.01] {
            assert_eq!(now(&h, t, 2.0, true, 0.0), Now::at(Stand::On(1)));
        }
        // A frame's time, worked out, may fall just short.
        assert_eq!(now(&h, 2.0 - 1e-9, 2.0 - 1e-9, true, 0.0), Now::at(Stand::On(1)));
        // The later of two at once counts.
        let h = [span(0.0, 5.0, None, None), span(2.0, 3.0, None, None)];
        assert_eq!(now(&h, 2.5, 2.5, true, 0.0), Now::at(Stand::On(1)));
        assert_eq!(now(&h, 3.5, 3.5, true, 0.0), Now::at(Stand::On(0)));
    }

    #[test]
    fn what_goes_to_a_hold_is_on_its_way_until_it_begins() {
        // A limb takes 0.3 s to get there, so it goes straight on from the first.
        let h = [span(1.0, 1.25, None, None), span(1.45, 2.0, None, None)];
        let at = |t: f64, frame: f64| now(&h, t, frame, false, 0.3);
        // The frame at 1.45 opens half a frame (at 60 a second) before it.
        let opens = 1.45 - 0.5 / 60.0;
        let (a, b) = (at(opens - 1e-6, 1.45 - 1.0 / 60.0), at(opens + 1e-6, 1.45));
        assert_eq!((b.from, b.to), (Stand::Left(0), Stand::On(1)));
        assert!((a.u - b.u).abs() < 1e-4 && b.u < 0.999, "{a:?} {b:?}");
        assert_eq!(at(1.45, 1.45), Now::at(Stand::On(1)));
        // From nowhere, too.
        let h = [span(1.45, 2.0, None, None)];
        let b = now(&h, opens + 1e-6, 1.45, false, 0.3);
        assert_eq!((b.from, b.to), (Stand::Free, Stand::On(0)));
        // Told to take no time, it is there for the whole frame.
        let h = [span(1.45, 2.0, Some(0.0), None)];
        assert_eq!(now(&h, opens + 1e-6, 1.45, false, 0.3), Now::at(Stand::On(0)));
    }
}
