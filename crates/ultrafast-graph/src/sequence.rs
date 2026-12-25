//! Shots: a `sequence` plays a list of them, a `group` is one part of a
//! picture on a clock of its own.
//!
//! What a shot shows, with everything under it, becomes a component, and the
//! shot an instance of it that starts at 0. So moving a shot moves all of it,
//! its sounds too, and a node two shots read is there once for each clock. A
//! sequence is then those instances laid over one another in windows that
//! start and end on whole frames.
//!
//! This runs before everything else reads the document, and uses no GPU: the
//! renderer, the sound mixer and `check` see the same shots.

use crate::cues::CueProblem;
use crate::flatten::{Component, Reader};
use crate::items::names_apart;
use crate::snap::{self, Name};
use crate::{Document, Item, Node, NodeId, Param, Timing};
use std::collections::{BTreeMap, BTreeSet};

/// Ops this expands.
pub const OPS: &[&str] = &["sequence", "group"];

/// Sequences inside sequences, no deeper than this.
const DEPTH: usize = 16;

/// Windows open and close this much before their frame, so a frame's own
/// time, worked out through several clocks, is never just short of it.
const EARLY: f64 = 1e-6;

/// One shot of the film's outermost sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    /// Its item's id, or its place (from 0).
    pub id: String,
    /// Its frames: from `first` up to, not including, `end`.
    pub first: u64,
    pub end: u64,
    /// It lies over the shot under it.
    pub over: bool,
}

/// What is wrong with a sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    /// `sequence` or `sequence#shot`.
    pub node: NodeId,
    pub error: bool,
    pub message: String,
}

/// A document with its sequences and groups turned into what they stand for.
pub struct Expanded {
    pub doc: Document,
    pub shots: Vec<Shot>,
    pub problems: Vec<Problem>,
    pub cue_problems: Vec<(NodeId, CueProblem)>,
}

fn uses(nodes: &BTreeMap<NodeId, Node>) -> bool {
    nodes.values().any(|n| OPS.contains(&n.op.as_str()))
}

impl Document {
    /// Whether it has sequences or groups.
    pub fn uses_shots(&self) -> bool {
        uses(&self.nodes) || self.components.values().any(|c| uses(&c.nodes))
    }

    /// The document with every sequence and group turned into what it stands
    /// for. (Cues are read where a shot's clock is known; load their words
    /// first.)
    pub fn with_shots(&self) -> Expanded {
        let mut x = Expander {
            fps: self.format.fps.max(1e-6),
            duration: self.format.duration,
            made: BTreeMap::new(),
            problems: Vec::new(),
            shots: Vec::new(),
            reader: Reader {
                cues: self.cues.as_ref(),
                problems: Vec::new(),
                missing: Vec::new(),
            },
            main: self.film_sequence(),
            output: self.output.clone(),
            given: Vec::new(),
        };
        let mut d = self.clone();
        x.graph(&mut d.nodes, "", Some(&[]), 0);
        // (A component's instances each have a clock of their own, so cues
        // in it wait for them.)
        for (name, c) in d.components.iter_mut() {
            if uses(&c.nodes) {
                x.given = c
                    .inputs
                    .iter()
                    .filter(|p| !c.params.contains_key(*p))
                    .cloned()
                    .collect();
                x.graph(&mut c.nodes, &format!("{name}/"), None, 0);
            }
        }
        d.components.extend(x.made);
        Expanded {
            doc: d,
            shots: x.shots,
            problems: x.problems,
            cue_problems: x.reader.problems,
        }
    }

    /// The shots of the sequence the film is, in order (none when its output
    /// is no sequence).
    pub fn shots(&self) -> Vec<Shot> {
        if self.uses_shots() {
            self.with_shots().shots
        } else {
            Vec::new()
        }
    }
}

struct Expander<'a> {
    fps: f64,
    duration: f64,
    made: BTreeMap<String, Component>,
    problems: Vec<Problem>,
    shots: Vec<Shot>,
    reader: Reader<'a>,
    /// The node whose shots are the film's.
    main: NodeId,
    /// What the film shows.
    output: NodeId,
    /// What the component it is in is given.
    given: Vec<String>,
}

/// A shot as it is placed.
struct Placed {
    start: f64,
    end: f64,
    over: bool,
}

fn num(i: &Item, name: &str) -> Option<f64> {
    i.params.get(name)?.eval(0.0)?.first().copied()
}

fn text<'a>(i: &'a Item, name: &str) -> Option<&'a str> {
    match i.params.get(name) {
        Some(Param::Text(s)) => Some(s),
        _ => None,
    }
}

fn node<const P: usize, const I: usize>(op: &str, params: [(&str, Param); P], inputs: [(&str, NodeId); I]) -> Node {
    Node {
        op: op.to_string(),
        params: params.map(|(k, v)| (k.to_string(), v)).into(),
        inputs: inputs.map(|(k, v)| (k.to_string(), v)).into(),
        ..Default::default()
    }
}

fn clear() -> Node {
    node("solid", [("color", Param::Text("#00000000".into()))], [])
}

/// The empty layer under the shots of a sequence, or under a group: every node
/// with one is what a sequence or a group stands for.
pub fn empty_of(id: &str) -> NodeId {
    format!("{id}/__empty")
}

/// `top` over `under`, shown only from `start` up to `end`.
fn shown(top: &str, under: &str, start: f64, end: f64) -> Node {
    let mut n = node("over", [], [("fg", top.to_string()), ("bg", under.to_string())]);
    n.timing = Some(Timing {
        in_point: Some(start - EARLY),
        out_point: end.is_finite().then_some(end - EARLY),
        ..Default::default()
    });
    n
}

/// A list of holds with only the lines `keep` says, by the node each line
/// moves (None: it names none of `nodes`). None when none is left.
fn lines_of(list: &Node, nodes: &BTreeMap<NodeId, Node>, keep: impl Fn(Option<&NodeId>) -> bool) -> Option<Node> {
    let mut list = list.clone();
    list.items.retain(|i| {
        let moved = text(i, "what").and_then(|s| Name::of(s, nodes));
        keep(moved.as_ref().map(|n| &n.node))
    });
    (!list.items.is_empty()).then_some(list)
}

/// Everything `from` reads, itself included.
fn under(nodes: &BTreeMap<NodeId, Node>, from: &[&NodeId]) -> BTreeSet<NodeId> {
    let mut seen = BTreeSet::new();
    let mut stack: Vec<&NodeId> = from.to_vec();
    while let Some(id) = stack.pop() {
        let Some((id, n)) = nodes.get_key_value(id) else {
            continue;
        };
        if seen.insert(id.clone()) {
            stack.extend(n.sources());
        }
    }
    seen
}

impl Expander<'_> {
    fn problem(&mut self, node: String, error: bool, message: impl Into<String>) {
        self.problems.push(Problem {
            node,
            error,
            message: message.into(),
        });
    }

    /// Expands the sequences and groups of one graph, named `prefix` in
    /// messages, on the clock `chain` (when there is one).
    fn graph(&mut self, nodes: &mut BTreeMap<NodeId, Node>, prefix: &str, chain: Option<&[Timing]>, depth: usize) {
        let ids: Vec<NodeId> = nodes
            .iter()
            .filter(|(_, n)| OPS.contains(&n.op.as_str()))
            .map(|(id, _)| id.clone())
            .collect();
        if ids.is_empty() {
            return;
        }
        if depth >= DEPTH {
            for id in ids {
                let why = "sequences nest too deeply (or one holds itself)";
                self.problem(format!("{prefix}{id}"), true, why);
                nodes.insert(id, clear());
            }
            return;
        }
        // What each shows is taken from the graph as it was written.
        let written = nodes.clone();
        let mut taken: BTreeSet<NodeId> = BTreeSet::new();
        let mut sounds: BTreeSet<NodeId> = BTreeSet::new();
        for id in &ids {
            let n = &written[id];
            taken.extend(under(&written, &[id]));
            sounds.extend(n.items.iter().flat_map(|i| i.sounds.iter().cloned()));
            match n.op.as_str() {
                "group" => self.group(id, n, &written, nodes, prefix, chain, depth),
                _ => self.sequence(id, n, &written, nodes, prefix, chain, depth),
            }
        }
        // A shot's sounds play on its clock, and nowhere else.
        nodes.retain(|id, _| !sounds.contains(id));
        // Parts only shots read are in their components now.
        if prefix.is_empty() && depth == 0 {
            // (What anything left reads stays, shown or not.)
            let left: Vec<&NodeId> = nodes
                .keys()
                .filter(|id| !taken.contains(*id) || **id == self.main || **id == self.output)
                .collect();
            let kept = under(nodes, &left);
            nodes.retain(|id, n| n.op == "audio" || kept.contains(id));
            // What holds on to a shot's things went with them.
            let lists: Vec<NodeId> = nodes.keys().filter(|id| snap::is_list(&nodes[*id])).cloned().collect();
            for id in lists {
                let stays = |n: Option<&NodeId>| n.is_none_or(|n| nodes.contains_key(n));
                match lines_of(&nodes[&id], &written, stays) {
                    Some(list) => nodes.insert(id, list),
                    None => nodes.remove(&id),
                };
            }
        }
    }

    /// Makes what `source` shows a component, and `at` the instance of it on
    /// `clock`.
    #[allow(clippy::too_many_arguments)]
    fn instance(
        &mut self,
        at: &str,
        source: &NodeId,
        sounds: &[NodeId],
        clock: Timing,
        written: &BTreeMap<NodeId, Node>,
        nodes: &mut BTreeMap<NodeId, Node>,
        prefix: &str,
        chain: Option<&[Timing]>,
        depth: usize,
    ) {
        let mut from = vec![source];
        from.extend(sounds);
        let mut inside: BTreeMap<NodeId, Node> = under(written, &from)
            .into_iter()
            .map(|id| (id.clone(), written[&id].clone()))
            .collect();
        for (id, list) in written.iter().filter(|(_, n)| snap::is_list(n)) {
            let here = |n: Option<&NodeId>| n.is_some_and(|n| inside.contains_key(n));
            if let Some(list) = lines_of(list, written, here) {
                inside.insert(id.clone(), list);
            }
        }
        // (What is passed into the component itself is shown as it comes.)
        let mut output = source.clone();
        if !prefix.is_empty() && source.starts_with('$') {
            output = "given".to_string();
            inside.insert(output.clone(), node("opacity", [], [("source", source.clone())]));
        }
        // What the graph it is in is given, it is given too.
        let mut ports = BTreeSet::new();
        let mut params = BTreeSet::new();
        let refer = |p: &Param, params: &mut BTreeSet<String>| {
            params.extend(p.settings().into_iter().map(String::from));
        };
        if !prefix.is_empty() {
            for n in inside.values() {
                ports.extend(n.sources().filter_map(|s| s.strip_prefix('$')).map(String::from));
                n.params.values().for_each(|p| refer(p, &mut params));
                for p in n.items.iter().flat_map(|i| i.params.values()) {
                    // (A line may name what the component is given.)
                    match self.given(p).filter(|_| snap::is_list(n)) {
                        Some(port) => ports.extend([port.to_string()]),
                        None => refer(p, &mut params),
                    }
                }
            }
        }
        let own: Option<Vec<Timing>> = chain.map(|c| c.iter().copied().chain([clock]).collect());
        let named = format!("{prefix}{at}");
        if let Some(own) = &own {
            // This is its only instance: its cues can be read now.
            for (id, n) in inside.iter_mut() {
                self.read(n, &format!("{named}/{id}"), own);
            }
        }
        let nested = uses(&inside);
        self.graph(&mut inside, &format!("{named}/"), own.as_deref(), depth + 1);
        // What a sequence in it shows went into that one's shots: a copy left
        // here that nothing reads would be there twice, and a figure in it
        // would do what it does twice.
        if nested {
            let written = inside.clone();
            let kept = under(&inside, &[&output]);
            inside.retain(|id, n| n.op == "audio" || snap::is_list(n) || kept.contains(id));
            let lists: Vec<NodeId> = inside
                .keys()
                .filter(|id| snap::is_list(&inside[*id]))
                .cloned()
                .collect();
            for id in lists {
                let stays = |n: Option<&NodeId>| n.is_none_or(|n| inside.contains_key(n));
                match lines_of(&inside[&id], &written, stays) {
                    Some(list) => inside.insert(id, list),
                    None => inside.remove(&id),
                };
            }
        }
        let name = format!("sequence:{named}");
        self.made.insert(
            name.clone(),
            Component {
                nodes: inside.into(),
                output,
                inputs: ports.iter().cloned().collect(),
                ..Default::default()
            },
        );
        nodes.insert(
            at.to_string(),
            Node {
                op: name,
                params: params
                    .into_iter()
                    .map(|p| (p.clone(), Param::Text(format!("${p}"))))
                    .collect(),
                inputs: ports.into_iter().map(|p| (p.clone(), format!("${p}"))).collect(),
                timing: (clock != Timing::default()).then_some(clock),
                ..Default::default()
            },
        );
    }

    /// The port a text names (`$cup.rim`) of the component it is in.
    fn given<'a>(&self, p: &'a Param) -> Option<&'a str> {
        let Param::Text(s) = p else { return None };
        let port = s.strip_prefix('$')?.split(['.', '#']).next()?;
        self.given.iter().any(|x| x == port).then_some(port)
    }

    /// Reads a node's cues on the clock `chain`.
    fn read(&mut self, n: &mut Node, id: &str, chain: &[Timing]) {
        n.timing = self.reader.timing(n, id, chain);
        n.timing_cues = None;
        let own: Vec<Timing> = chain.iter().copied().chain(n.timing).collect();
        self.reader.params(&mut n.params, id, &own);
        // (A sequence's shots start on the clock it is on.)
        for item in &mut n.items {
            self.reader.params(&mut item.params, id, &own);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn group(
        &mut self,
        id: &NodeId,
        n: &Node,
        written: &BTreeMap<NodeId, Node>,
        nodes: &mut BTreeMap<NodeId, Node>,
        prefix: &str,
        chain: Option<&[Timing]>,
        depth: usize,
    ) {
        let Some(source) = n.inputs.get("source") else {
            self.problem(format!("{prefix}{id}"), true, "`group` needs an input `source`");
            nodes.insert(id.clone(), clear());
            return;
        };
        let mut n = n.clone();
        if let Some(chain) = chain {
            self.read(&mut n, &format!("{prefix}{id}"), chain);
        }
        let t = n.timing.unwrap_or_default();
        let clock = Timing {
            in_point: None,
            out_point: None,
            ..t
        };
        let inner = format!("{id}/in");
        self.instance(&inner, source, &[], clock, written, nodes, prefix, chain, depth);
        let empty = empty_of(id);
        nodes.insert(empty.clone(), clear());
        let mut top = node("over", [], [("fg", inner), ("bg", empty)]);
        top.timing = t.has_window().then_some(Timing {
            in_point: t.in_point,
            out_point: t.out_point,
            ..Default::default()
        });
        nodes.insert(id.clone(), top);
    }

    fn on_frame(&self, t: f64) -> f64 {
        (t * self.fps).round() / self.fps
    }

    /// How long a shot's transition into it lasts: none for a cut.
    fn turn_into(&self, shot: &Item) -> f64 {
        let kind = text(shot, "transition").unwrap_or("cut");
        let long = num(shot, "transition_time").unwrap_or(0.5).max(0.0);
        if kind == "cut" || kind == "cover" {
            0.0
        } else {
            self.on_frame(long)
        }
    }

    /// Where each shot is, on the sequence's clock.
    fn place(&mut self, id: &str, items: &[Item], prefix: &str) -> Vec<Placed> {
        let frame = 1.0 / self.fps;
        let mut out: Vec<Placed> = Vec::new();
        // The shots that aren't laid over another, by place.
        let mut base: Vec<usize> = Vec::new();
        for (k, i) in items.iter().enumerate() {
            let over = matches!(i.params.get("over"), Some(Param::Bool(true)));
            let before = base.last().map(|b| (out[*b].start, out[*b].end));
            let start = match (num(i, "start"), before) {
                (Some(s), _) => s,
                (None, None) => 0.0,
                (None, Some((s, _))) if over => s,
                (None, Some((_, e))) if e.is_finite() => e,
                (None, Some(_)) => {
                    let why = "says neither when it starts nor how long the shot before it lasts";
                    self.problem(format!("{prefix}{id}#{}", i.name(k)), true, why);
                    0.0
                }
            };
            // (At the times written, as every other window of the film is:
            // a frame shows the shot that is on at its time.)
            let end = match (num(i, "end"), num(i, "duration")) {
                (Some(e), _) => e,
                (None, Some(d)) => start + d,
                (None, None) => f64::INFINITY,
            };
            let end = if end.is_finite() { end.max(start + frame) } else { end };
            if !over {
                if let Some(b) = base.last().copied() {
                    if start < out[b].start + frame / 2.0 {
                        let (it, was) = (i.name(k), items[b].name(b));
                        let why = format!(
                            "starts at {start:.3} s, not after `{was}` before it ({:.3} s)",
                            out[b].start
                        );
                        self.problem(format!("{prefix}{id}#{it}"), true, why);
                    }
                    if out[b].end < start - frame / 2.0 {
                        let why = format!(
                            "nothing shows from {:.3} s, where `{}` ends, until it starts at {start:.3} s",
                            out[b].end,
                            items[b].name(b)
                        );
                        self.problem(format!("{prefix}{id}#{}", i.name(k)), false, why);
                    }
                    out[b].end = out[b].end.min(start.max(out[b].start + frame));
                }
                base.push(k);
            }
            out.push(Placed { start, end, over });
        }
        // A cut-in that doesn't say how long it lasts ends with the shot
        // under it.
        for k in 0..out.len() {
            if out[k].over && !out[k].end.is_finite() {
                let s = out[k].start;
                out[k].end = base
                    .iter()
                    .map(|b| out[*b].end)
                    .find(|e| *e > s + frame / 2.0)
                    .unwrap_or(f64::INFINITY);
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn sequence(
        &mut self,
        id: &NodeId,
        n: &Node,
        written: &BTreeMap<NodeId, Node>,
        nodes: &mut BTreeMap<NodeId, Node>,
        prefix: &str,
        chain: Option<&[Timing]>,
        depth: usize,
    ) {
        let mut n = n.clone();
        if let Some(chain) = chain {
            self.read(&mut n, &format!("{prefix}{id}"), chain);
        }
        // Its own `timing` is its shots' clock.
        let t = n.timing.unwrap_or_default();
        let clock = Timing {
            in_point: None,
            out_point: None,
            ..t
        };
        if clock != Timing::default() || t.has_window() {
            let why = "a sequence starts at 0 and plays its shots; put it in a `group` to move it in time";
            self.problem(format!("{prefix}{id}"), true, why);
        }
        let items: Vec<(usize, &Item)> = n.items.iter().enumerate().collect();
        for (k, i) in &items {
            if i.source.is_none() {
                self.problem(
                    format!("{prefix}{id}#{}", i.name(*k)),
                    true,
                    "a shot needs a `source`: the node it shows",
                );
            }
        }
        let shots: Vec<Item> = items
            .iter()
            .filter(|(_, i)| i.source.is_some())
            .map(|(k, i)| {
                let mut i = (*i).clone();
                // (Its name stays the place it was written at.)
                i.id.get_or_insert_with(|| k.to_string());
                i
            })
            .collect();
        // What each is called here, whatever the others are.
        let names = names_apart(shots.iter().map(|i| i.id.clone().unwrap_or_default()));
        let placed = self.place(id, &shots, prefix);
        let film = prefix.is_empty() && depth == 0 && *id == self.main;
        if film {
            // (The first frame at or after each time.)
            let frame = |t: f64| ((t.min(self.duration) - EARLY) * self.fps).ceil().max(0.0) as u64;
            self.shots = names
                .iter()
                .zip(&placed)
                .map(|(name, p)| Shot {
                    id: name.clone(),
                    first: frame(p.start),
                    end: frame(p.end),
                    over: p.over,
                })
                .collect();
            for (i, p) in shots.iter().zip(&placed) {
                if p.start > self.duration - 0.5 / self.fps {
                    let it = format!("{id}#{}", i.id.clone().unwrap_or_default());
                    let why = format!(
                        "starts at {:.3} s, after the film ends ({:.3} s)",
                        p.start, self.duration
                    );
                    self.problem(it, false, why);
                }
            }
        }
        // When each is on: a shot stays under the next one's transition.
        let mut spans: Vec<(f64, f64)> = placed.iter().map(|p| (p.start, p.end)).collect();
        let base: Vec<usize> = (0..shots.len()).filter(|k| !placed[*k].over).collect();
        for (b, &k) in base.iter().enumerate() {
            if let Some(&next) = base.get(b + 1)
                && placed[k].end.is_finite()
                && placed[next].start <= placed[k].end + 1e-9
            {
                spans[k].1 = placed[k].end + self.turn_into(&shots[next]);
            }
        }
        for (((i, p), name), span) in shots.iter().zip(&placed).zip(&names).zip(&spans) {
            let speed = num(i, "speed").unwrap_or(1.0);
            // Its clock reads `from` when it starts.
            let from = num(i, "from").unwrap_or(0.0);
            let offset = if speed != 0.0 { p.start - from / speed } else { p.start };
            let clock = Timing {
                offset,
                speed,
                span: Some(*span),
                ..Default::default()
            };
            let at = format!("{id}/{name}");
            let source = i.source.as_ref().expect("a shot's source");
            self.instance(&at, source, &i.sounds, clock, written, nodes, prefix, chain, depth);
        }
        // Shots, one after another; then what is laid over them.
        let mut top = empty_of(id);
        nodes.insert(top.clone(), clear());
        let mut covers: Vec<(usize, f64)> = Vec::new();
        for (b, k) in base.iter().copied().enumerate() {
            let (i, p) = (&shots[k], &placed[k]);
            let it = format!("{id}/{}", names[k]);
            let into = |j: usize| self.turn_into(&shots[j]);
            // It stays under the next one's transition.
            let end = match base.get(b + 1) {
                Some(next) if p.end.is_finite() && placed[*next].start <= p.end + 1e-9 => p.end + into(*next),
                _ => p.end,
            };
            let long = into(k);
            let kind = text(i, "transition").unwrap_or("cut");
            let below = top.clone();
            top = format!("{it}/__cut");
            if long > 0.0 && b > 0 {
                let mut t = node(
                    "transition",
                    [
                        ("kind", Param::Text(kind.into())),
                        ("at", Param::Number(p.start)),
                        ("duration", Param::Number(long)),
                    ],
                    [("a", below), ("b", it.clone())],
                );
                for k in ["direction", "softness", "color", "ease", "glow", "grain", "center"] {
                    if let Some(v) = i.params.get(k) {
                        t.params.insert(k.to_string(), v.clone());
                    }
                }
                let mix = format!("{it}/__mix");
                nodes.insert(mix.clone(), t);
                nodes.insert(top.clone(), shown(&mix, &empty_of(id), f64::MIN / 2.0, end));
            } else {
                if long > 0.0 {
                    let why = "nothing comes before the first shot to go from: it starts with a cut";
                    self.problem(format!("{prefix}{id}#{}", i.id.clone().unwrap_or_default()), false, why);
                }
                nodes.insert(top.clone(), shown(&it, &below, p.start, end));
            }
            if kind == "cover" {
                covers.push((k, num(i, "transition_time").unwrap_or(0.5).max(0.0)));
            }
        }
        for k in (0..shots.len()).filter(|k| placed[*k].over) {
            let it = format!("{id}/{}", names[k]);
            let below = top.clone();
            top = format!("{it}/__cut");
            nodes.insert(top.clone(), shown(&it, &below, placed[k].start, placed[k].end));
        }
        for (k, long) in covers {
            let i = &shots[k];
            let name = i.id.clone().unwrap_or_default();
            let Some(with) = &i.with else {
                let why = "`cover` needs `with`: the node that passes over the cut";
                self.problem(format!("{prefix}{id}#{name}"), true, why);
                continue;
            };
            // It is halfway through at the cut, on a clock of its own.
            let (start, end) = (placed[k].start - long / 2.0, placed[k].start + long / 2.0);
            let clock = Timing {
                offset: start,
                ..Default::default()
            };
            let it = format!("{id}/{}", names[k]);
            let at = format!("{it}/__with");
            self.instance(&at, with, &[], clock, written, nodes, prefix, chain, depth);
            let below = top.clone();
            top = format!("{it}/__cover");
            nodes.insert(top.clone(), shown(&at, &below, start, end));
        }
        // The sequence itself is the top of them.
        let last = nodes.remove(&top).expect("the top of a sequence");
        nodes.insert(id.clone(), last);
    }
}

/// A long film drawn a few shots at a time (see [`Document::window`]).
pub struct Window {
    /// The film with only those shots, or None when it leaves none out.
    pub doc: Option<Document>,
    /// The times (seconds) at which it draws what the whole film does.
    pub from: f64,
    pub to: f64,
}

impl Document {
    /// The film with only the shots of its outermost sequences that show
    /// from `t` for `ahead` seconds (with the shot each of them turns from),
    /// and with what no shot of it reads left out: a frame of a long film
    /// plans and holds what it may draw, not all the film. None when it has
    /// no such sequence.
    pub fn window(&self, t: f64, ahead: f64) -> Option<Window> {
        let outer = self.outer_sequences();
        if outer.is_empty() {
            return None;
        }
        let mut x = self.placer();
        let (mut from, mut to) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut trimmed: Vec<(NodeId, Vec<Item>)> = Vec::new();
        for id in outer {
            let written = &self.nodes[id];
            let mut n = written.clone();
            x.read(&mut n, id, &[]);
            let shots: Vec<usize> = (0..n.items.len()).filter(|&k| n.items[k].source.is_some()).collect();
            let items: Vec<Item> = shots.iter().map(|&k| n.items[k].clone()).collect();
            // (Each is called what it is in the whole film.)
            let names = names_apart(
                shots
                    .iter()
                    .map(|&k| n.items[k].id.clone().unwrap_or_else(|| k.to_string())),
            );
            let placed = x.place(id, &items, "");
            let kind = |k: usize| text(&items[k], "transition").unwrap_or("cut");
            let long = |k: usize| num(&items[k], "transition_time").unwrap_or(0.5).max(0.0);
            // When each shows: a shot stays under the next one's transition,
            // and what covers a cut passes over it halfway before.
            let base: Vec<usize> = (0..items.len()).filter(|&k| !placed[k].over).collect();
            let mut spans: Vec<(f64, f64)> = placed.iter().map(|p| (p.start, p.end)).collect();
            for (b, &k) in base.iter().enumerate() {
                if let Some(&next) = base.get(b + 1)
                    && placed[k].end.is_finite()
                    && placed[next].start <= placed[k].end + 1e-9
                    && !matches!(kind(next), "cut" | "cover")
                {
                    spans[k].1 = placed[k].end + x.on_frame(long(next));
                }
                if kind(k) == "cover" {
                    spans[k].0 = spans[k].0.min(placed[k].start - long(k) / 2.0);
                    spans[k].1 = spans[k].1.max(placed[k].start + long(k) / 2.0);
                }
            }
            let shows = |(a, b): (f64, f64)| a < t + ahead && b > t;
            let mut keep: Vec<bool> = spans.iter().map(|&s| shows(s)).collect();
            for (k, &(a, b)) in spans.iter().enumerate() {
                match keep[k] {
                    true => {}
                    false if b <= t => from = from.max(b),
                    false => to = to.min(a),
                }
            }
            // A shot that turns from the one before it reads that one.
            for b in 1..base.len() {
                if keep[base[b]] && kind(base[b]) != "cut" {
                    keep[base[b - 1]] = true;
                }
            }
            if keep.iter().all(|k| *k) {
                continue;
            }
            // Where each starts and ends stays where it was.
            let mut left: Vec<Item> = written.items.iter().filter(|i| i.source.is_none()).cloned().collect();
            for (j, &k) in shots.iter().enumerate().filter(|(j, _)| keep[*j]) {
                let mut i = written.items[k].clone();
                i.id = Some(names[j].clone());
                i.params.insert("start".into(), Param::Number(placed[j].start));
                if placed[j].end.is_finite() {
                    i.params.insert("end".into(), Param::Number(placed[j].end));
                }
                left.push(i);
            }
            trimmed.push((id.clone(), left));
        }
        let mut window = Window { doc: None, from, to };
        if trimmed.is_empty() {
            return Some(window);
        }
        let mut nodes = self.nodes.clone();
        for (id, items) in trimmed {
            if let Some(n) = nodes.get_mut(&id) {
                n.items = items;
            }
        }
        let kept = needed(&nodes, &self.output);
        nodes.retain(|id, _| kept.contains(id));
        // A list's lines for what is left out go with it.
        let lists: Vec<NodeId> = nodes
            .iter()
            .filter(|(_, n)| snap::is_list(n))
            .map(|(id, _)| id.clone())
            .collect();
        for id in lists {
            match lines_of(&nodes[&id], &self.nodes, |n| n.is_none_or(|n| kept.contains(n))) {
                Some(list) => nodes.insert(id, list),
                None => nodes.remove(&id),
            };
        }
        // And the components no node left is made of: all that lays the shots
        // out goes through all of them.
        let used = instanced(&nodes, &self.components);
        let components = used.iter().map(|n| (n.clone(), self.components[n].clone())).collect();
        let mut doc = self.with_graph(nodes, components);
        if !doc.borrowed.is_empty() {
            let left = self.own_components().filter(|(n, _)| !used.contains(*n));
            left.for_each(|(_, c)| c.words(&mut doc.left_words));
        }
        doc.film_fonts = Some(self.fonts_named());
        doc.instance = crate::next_instance();
        window.doc = Some(doc);
        Some(window)
    }
}

impl Document {
    /// When the shots of its outermost sequences start and end (seconds;
    /// the end may be infinite), sequence by sequence: where what a frame
    /// draws changes most. Empty when it has no such sequence.
    pub fn shot_times(&self) -> Vec<(f64, f64)> {
        let mut x = self.placer();
        let mut times = Vec::new();
        for id in self.outer_sequences() {
            let mut n = self.nodes[id].clone();
            x.read(&mut n, id, &[]);
            let items: Vec<Item> = n.items.into_iter().filter(|i| i.source.is_some()).collect();
            times.extend(x.place(id, &items, "").into_iter().map(|p| (p.start, p.end)));
        }
        times
    }

    /// Its sequences on the film's own clock (not in a group, or in
    /// another's shot: those are on another clock).
    /// The sequence whose shots are the film's: its output, or the one
    /// sequence under it (with grain or captions laid over the film).
    fn film_sequence(&self) -> NodeId {
        if self.nodes.get(&self.output).is_some_and(|n| n.op == "sequence") {
            return self.output.clone();
        }
        let shown = under(&self.nodes, &[&self.output]);
        let outer: Vec<&NodeId> = self
            .outer_sequences()
            .into_iter()
            .filter(|id| shown.contains(*id))
            .collect();
        match outer.as_slice() {
            [one] => (*one).clone(),
            _ => self.output.clone(),
        }
    }

    fn outer_sequences(&self) -> Vec<&NodeId> {
        let inner: BTreeSet<NodeId> = (self.nodes.values())
            .filter(|n| OPS.contains(&n.op.as_str()))
            .flat_map(|n| {
                let from: Vec<&NodeId> = n.sources().collect();
                under(&self.nodes, &from)
            })
            .collect();
        (self.nodes.iter())
            .filter(|(id, n)| n.op == "sequence" && !inner.contains(*id))
            .map(|(id, _)| id)
            .collect()
    }

    /// What places the shots of its sequences (expanding nothing).
    fn placer(&self) -> Expander<'_> {
        Expander {
            fps: self.format.fps.max(1e-6),
            duration: self.format.duration,
            made: BTreeMap::new(),
            problems: Vec::new(),
            shots: Vec::new(),
            reader: Reader {
                cues: self.cues.as_ref(),
                problems: Vec::new(),
                missing: Vec::new(),
            },
            main: self.film_sequence(),
            output: self.output.clone(),
            given: Vec::new(),
        }
    }
}

/// The components that `nodes` and what they are made of are instances of.
fn instanced(nodes: &BTreeMap<NodeId, Node>, components: &BTreeMap<String, Component>) -> BTreeSet<String> {
    let mut used = BTreeSet::new();
    let mut todo = vec![nodes];
    while let Some(nodes) = todo.pop() {
        for n in nodes.values() {
            if let Some(c) = components.get(&n.op)
                && used.insert(n.op.clone())
            {
                todo.push(&c.nodes);
            }
        }
    }
    used
}

/// What a film with nodes `nodes` and output `output` draws, or may: what the
/// output reads, its sounds and lists, and what any of it names.
fn needed(nodes: &BTreeMap<NodeId, Node>, output: &NodeId) -> BTreeSet<NodeId> {
    let lists = |n: &Node| snap::is_list(n);
    let mut roots: Vec<&NodeId> = vec![output];
    roots.extend(
        nodes
            .iter()
            .filter(|(_, n)| n.op == "audio" || lists(n))
            .map(|(id, _)| id),
    );
    let mut kept = under(nodes, &roots);
    // (A name is a node's id, with a point or a part after it.)
    let named = |s: &str| {
        let short = s.len() < 256 && !s.contains(char::is_whitespace);
        short.then(|| Name::of(s, nodes)).flatten().map(|n| n.node)
    };
    let mut todo: Vec<NodeId> = kept.iter().cloned().collect();
    while let Some(id) = todo.pop() {
        let n = &nodes[&id];
        let mut found: Vec<NodeId> = Vec::new();
        let mut look = |p: &Param| {
            p.each(&mut |v| {
                if let Param::Text(s) = v
                    && let Some(m) = named(s)
                {
                    found.push(m);
                }
            })
        };
        n.params.values().for_each(&mut look);
        for i in &n.items {
            // (A list's lines for what is left out are left out with it.)
            let moved = text(i, "what").and_then(|s| Name::of(s, nodes));
            if lists(n) && moved.is_none_or(|m| !kept.contains(&m.node)) {
                continue;
            }
            i.params.values().for_each(&mut look);
        }
        for m in found {
            if !kept.contains(&m) {
                let more = under(nodes, &[&m]);
                todo.extend(more.iter().filter(|x| !kept.contains(*x)).cloned());
                kept.extend(more);
            }
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::resolve_chain;
    use serde_json::{Value as Json, json};

    fn doc(nodes: Json) -> Document {
        let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 10},
            "output": "film", "nodes": nodes});
        Document::from_json(&text.to_string()).unwrap()
    }

    /// Three layers, each one shot's.
    fn film(items: Json) -> Document {
        let key = json!({"keys": [[0, 0], [10, 10]]});
        doc(json!({
            "a": {"op": "solid"}, "b": {"op": "blur", "inputs": {"source": "dot"}, "params": {"radius": key}},
            "c": {"op": "solid"}, "dot": {"op": "shape", "params": {"radius": key}},
            "film": {"op": "sequence", "items": items}}))
    }

    /// The node on top of the film at a frame (what the windows leave open).
    fn on_top(d: &Document, frame: u64) -> String {
        let flat = d.flatten().unwrap();
        let t = frame as f64 / 30.0;
        let mut at = flat.doc.output.clone();
        loop {
            let n = &flat.doc.nodes[&at];
            if n.op != "over" {
                return at;
            }
            let open = flat.chains.get(&at).is_none_or(|c| resolve_chain(c, t).is_some());
            at = n.inputs[if open { "fg" } else { "bg" }].clone();
        }
    }

    /// What a node's own clock reads at a frame.
    fn clock(d: &Document, id: &str, frame: u64) -> f64 {
        let flat = d.flatten().unwrap();
        resolve_chain(
            flat.chains.get(id).map(Vec::as_slice).unwrap_or(&[]),
            frame as f64 / 30.0,
        )
        .unwrap()
    }

    fn problems(d: &Document) -> Vec<String> {
        let p = d.with_shots().problems;
        p.into_iter().map(|p| format!("{}: {}", p.node, p.message)).collect()
    }

    #[test]
    fn a_long_film_is_drawn_a_few_shots_at_a_time() {
        let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 70}, "output": "top",
            "nodes": {
                "a": {"op": "solid"}, "b": {"op": "solid"}, "c": {"op": "solid"}, "d": {"op": "solid"}, "e": {"op": "solid"},
                "b2": {"op": "blur", "inputs": {"source": "b"}}, "loose": {"op": "solid"},
                "holds": {"op": "snap", "items": [{"what": "b2", "to": [1, 2]}, {"what": "d", "to": [3, 4]}]},
                "film": {"op": "sequence", "items": [
                    {"id": "one", "source": "a", "duration": 14},
                    {"source": "b2", "duration": 14},
                    {"id": "three", "source": "c", "duration": 14, "transition": "dissolve", "transition_time": 1},
                    {"id": "four", "source": "d", "duration": 14},
                    {"id": "five", "source": "e"}]},
                "top": {"op": "grain", "inputs": {"source": "film"}}}});
        let d = Document::from_json(&text.to_string()).unwrap();
        // From 20 s for 20: the second shot (14 to 28 s, and under the third's
        // dissolve to 29 s) and the third (28 to 42 s); so from 14 s to 42 s.
        let w = d.window(20.0, 20.0).unwrap();
        assert_eq!((w.from, w.to), (14.0, 42.0));
        let part = w.doc.unwrap();
        let names: Vec<&str> = part.nodes.keys().map(String::as_str).collect();
        assert_eq!(names, ["b", "b2", "c", "film", "holds", "top"]);
        // (A shot is called what it is in the whole film; a list keeps its lines
        // for what is there.)
        let ids: Vec<_> = part.nodes["film"].items.iter().map(|i| i.id.clone().unwrap()).collect();
        assert_eq!(ids, ["1", "three"]);
        assert_eq!(part.nodes["holds"].items.len(), 1);
        assert_ne!(part.instance, d.instance);
        assert!(problems(&part).is_empty(), "{:?}", problems(&part));
        // What it shows, and on what clock, is what the whole film does.
        for frame in [14 * 30, 20 * 30, 28 * 30, 28 * 30 + 20, 29 * 30, 35 * 30, 42 * 30 - 1] {
            assert_eq!(on_top(&part, frame), on_top(&d, frame), "{frame}");
        }
        for (id, frame) in [("film/1/b2", 20 * 30), ("film/three/c", 30 * 30)] {
            assert_eq!(clock(&part, id, frame), clock(&d, id, frame), "{id}");
        }
        // The last window: the last two shots, the one with no end to the end.
        let last = d.window(60.0, 20.0).unwrap();
        assert_eq!((last.from, last.to), (56.0, f64::INFINITY));
        let ids: Vec<_> = last.doc.unwrap().nodes["film"]
            .items
            .iter()
            .map(|i| i.id.clone().unwrap())
            .collect();
        assert_eq!(ids, ["five"]);
        // A window that holds every shot leaves the film as it is, and a film
        // with no sequence has none.
        let all = d.window(0.0, 70.0).unwrap();
        assert!(all.doc.is_none() && all.from == f64::NEG_INFINITY && all.to == f64::INFINITY);
        assert!(doc(json!({"film": {"op": "solid"}})).window(0.0, 20.0).is_none());
        // Nor is a sequence in a group's shot cut: it is on the group's clock.
        let grouped = doc(json!({"a": {"op": "solid"}, "b": {"op": "solid"},
            "seq": {"op": "sequence", "items": [{"source": "a", "duration": 1}, {"source": "b", "duration": 30}]},
            "film": {"op": "group", "inputs": {"source": "seq"}, "timing": {"offset": 5}}}));
        assert!(grouped.window(20.0, 5.0).is_none());
        // Where its shots start and end, the film's sequence's alone.
        let inf = f64::INFINITY;
        let times = [(0.0, 14.0), (14.0, 28.0), (28.0, 42.0), (42.0, 56.0), (56.0, inf)];
        assert_eq!(d.shot_times(), times);
        assert!(grouped.shot_times().is_empty());
    }

    #[test]
    fn shots_follow_one_another_at_the_times_written() {
        // 1.01 s is not on a frame: frame 30 (1.0 s) is before it, so the
        // cut is at frame 31, as anything else timed at 1.01 s changes.
        let d = film(
            json!([{"id": "open", "source": "a"}, {"id": "mid", "source": "b", "start": 1.01},
            {"id": "end", "source": "c", "start": 2}]),
        );
        assert_eq!(problems(&d), Vec::<String>::new());
        let seen: Vec<String> = [0, 30, 31, 59, 60, 299].iter().map(|f| on_top(&d, *f)).collect();
        assert_eq!(
            seen,
            [
                "film/open/a",
                "film/open/a",
                "film/mid/b",
                "film/mid/b",
                "film/end/c",
                "film/end/c"
            ]
        );
        let shots: Vec<(String, u64, u64)> = d.shots().into_iter().map(|s| (s.id, s.first, s.end)).collect();
        let want = [("open", 0, 31), ("mid", 31, 60), ("end", 60, 300)];
        assert_eq!(shots, want.map(|(i, a, b)| (i.to_string(), a, b)));
    }

    #[test]
    fn a_shot_has_its_own_clock_all_the_way_down() {
        let d = film(json!([{"id": "open", "source": "a", "duration": 2},
            {"id": "mid", "source": "b", "from": 4, "speed": 0.5}]));
        // (It starts where the one before it ends.)
        for id in ["film/mid/b", "film/mid/dot"] {
            assert!((clock(&d, id, 60) - 4.0).abs() < 1e-9, "{id}");
            assert!((clock(&d, id, 90) - 4.5).abs() < 1e-9, "{id}");
        }
    }

    #[test]
    fn every_frame_of_a_film_shows_one_shot() {
        // A frame rate that thirds and seventeenths do not divide.
        let mut items = vec![];
        for k in 0..25 {
            items.push(json!({"id": format!("s{k}"), "source": "a", "start": k as f64 * 0.3711}));
        }
        let d = film(json!(items));
        let shots = d.shots();
        for f in 0..300 {
            let of: Vec<&Shot> = shots.iter().filter(|s| (s.first..s.end).contains(&f)).collect();
            assert_eq!(of.len(), 1, "frame {f}");
            assert_eq!(on_top(&d, f), format!("film/{}/a", of[0].id), "frame {f}");
        }
    }

    #[test]
    fn what_two_shots_read_is_there_for_each() {
        let d = film(json!([{"id": "x", "source": "b", "duration": 1}, {"id": "y", "source": "b"}]));
        assert!((clock(&d, "film/x/dot", 15) - 0.5).abs() < 1e-9);
        assert!((clock(&d, "film/y/dot", 45) - 0.5).abs() < 1e-9);
        // And not where only shots read it.
        assert!(!d.flatten().unwrap().doc.nodes.contains_key("dot"));
    }

    #[test]
    fn a_cut_in_lies_over_the_shot_under_it() {
        let d = film(
            json!([{"id": "wide", "source": "a"}, {"id": "close", "source": "c", "over": true, "start": 1, "duration": 0.5},
            {"id": "next", "source": "b", "start": 3}]),
        );
        let seen: Vec<String> = [29, 30, 44, 45, 90].iter().map(|f| on_top(&d, *f)).collect();
        assert_eq!(
            seen,
            [
                "film/wide/a",
                "film/close/c",
                "film/close/c",
                "film/wide/a",
                "film/next/b"
            ]
        );
        // Without a length it ends with the shot under it.
        let d = film(
            json!([{"id": "wide", "source": "a"}, {"id": "close", "source": "c", "over": true, "start": 1},
            {"id": "next", "source": "b", "start": 3}]),
        );
        assert_eq!(on_top(&d, 89), "film/close/c");
        assert_eq!(on_top(&d, 90), "film/next/b");
    }

    #[test]
    fn transitions_and_covers() {
        let d = film(json!([{"id": "x", "source": "a"},
            {"id": "y", "source": "b", "start": 2, "transition": "wipe", "transition_time": 0.5, "direction": 90},
            {"id": "z", "source": "c", "start": 4, "transition": "cover", "with": "dot", "transition_time": 1}]));
        assert_eq!(problems(&d), Vec::<String>::new());
        let flat = d.flatten().unwrap();
        let t = &flat.doc.nodes["film/y/__mix"];
        assert_eq!(t.op, "transition");
        assert_eq!(t.params["at"], Param::Number(2.0));
        assert_eq!(t.params["direction"], Param::Number(90.0));
        assert_eq!(t.inputs["b"], "film/y/b");
        // The shot before it stays under it until it is over.
        let x = &flat.chains["film/x/__cut"][0];
        assert!((x.out_point.unwrap() - 2.5).abs() < 1e-5);
        // The cover passes over the cut, halfway through at it.
        assert_eq!(on_top(&d, 104), "film/y/__mix");
        assert_eq!(on_top(&d, 105), "film/z/__with/dot");
        assert_eq!(on_top(&d, 134), "film/z/__with/dot");
        assert_eq!(on_top(&d, 135), "film/z/c");
        assert!((clock(&d, "film/z/__with/dot", 120) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn sounds_move_with_their_shot_and_play_once() {
        let d = doc(json!({
            "a": {"op": "solid"}, "b": {"op": "solid"}, "door": {"op": "audio"}, "music": {"op": "audio"},
            "film": {"op": "sequence", "items": [{"id": "x", "source": "a"},
                {"id": "y", "source": "b", "start": 2, "sounds": ["door"]}]}}));
        let flat = d.flatten().unwrap();
        let audio: Vec<&String> = flat
            .doc
            .nodes
            .iter()
            .filter(|(_, n)| n.op == "audio")
            .map(|(k, _)| k)
            .collect();
        assert_eq!(audio, ["film/y/door", "music"]);
        assert!((clock(&d, "film/y/door", 60)).abs() < 1e-9);
        // It may ring on past the cut: no window closes it.
        assert!(flat.chains["film/y/door"].iter().all(|t| !t.has_window()));
    }

    #[test]
    fn a_group_holds_what_its_component_is_given() {
        let d = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":4},"output":"o",
            "components":{"room":{"inputs":["people"],"optional":["people"],"output":"all","nodes":{
              "wall":{"op":"solid"},
              "crew":{"op":"group","inputs":{"source":"$people"}},
              "all":{"op":"over","inputs":["wall","crew"]}}}},
            "nodes":{"family":{"op":"shape"},"o":{"op":"room","inputs":{"people":"family"}}}}"##,
        )
        .unwrap();
        let flat = d.flatten().unwrap().doc;
        assert!(
            flat.nodes.values().any(|n| n.inputs.values().any(|s| s == "family")),
            "{:?}",
            flat.nodes.keys()
        );
        // With nobody in it, it is an empty layer.
        let mut empty = d.clone();
        empty.nodes.get_mut("o").unwrap().inputs.clear();
        empty.flatten().unwrap();
    }

    #[test]
    fn a_group_moves_a_part_of_a_picture_whole() {
        let d = doc(json!({
            "dot": {"op": "shape", "params": {"radius": {"keys": [[0, 0], [10, 10]]}}},
            "soft": {"op": "blur", "inputs": {"source": "dot"}},
            "film": {"op": "group", "inputs": {"source": "soft"}, "timing": {"in": 2, "out": 9, "offset": 2}}}));
        assert_eq!(on_top(&d, 59), "film/__empty");
        assert_eq!(on_top(&d, 60), "film/in/soft");
        assert_eq!(on_top(&d, 270), "film/__empty");
        assert!((clock(&d, "film/in/dot", 90) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_shot_may_have_any_name() {
        // (`empty` was the name of the layer under them all.)
        for name in ["empty", "in", "film", "0", "__empty", "__cut"] {
            let d = film(
                json!([{"id": name, "source": "a", "start": 1}, {"id": "next", "source": "b", "start": 2},
                {"id": "last", "source": "c", "start": 3, "duration": 1}]),
            );
            assert_eq!(problems(&d), Vec::<String>::new(), "{name}");
            let at = match name.starts_with("__") {
                true => format!("film/~{name}/a"),
                false => format!("film/{name}/a"),
            };
            assert_eq!(on_top(&d, 30), at);
            assert_eq!(on_top(&d, 60), "film/next/b", "{name}");
            // Before the first shot and after the last there is nothing.
            assert_eq!(on_top(&d, 0), "film/__empty", "{name}");
            assert_eq!(on_top(&d, 200), "film/__empty", "{name}");
        }
    }

    #[test]
    fn shots_of_one_name_are_shots_of_their_own() {
        // (The third is called by its place, as the fourth is by its id.)
        let d = film(
            json!([{"id": "x", "source": "a"}, {"id": "x", "source": "b", "start": 1},
            {"source": "c", "start": 2}, {"id": "2", "source": "a", "start": 3}]),
        );
        let seen: Vec<String> = [0, 30, 60, 90].iter().map(|f| on_top(&d, *f)).collect();
        assert_eq!(seen, ["film/x/a", "film/x~2/b", "film/2/c", "film/2~2/a"]);
        let ids: Vec<String> = d.shots().into_iter().map(|s| s.id).collect();
        assert_eq!(ids, ["x", "x~2", "2", "2~2"]);
        assert!((clock(&d, "film/x~2/dot", 45) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn holds_go_with_their_things() {
        let d = doc(json!({
            "cup": {"op": "solid"}, "table": {"op": "over", "inputs": ["cup", "top"]}, "top": {"op": "solid"},
            "hat": {"op": "solid"}, "bird": {"op": "solid"},
            "holds": {"op": "snap", "items": [
                {"what": "cup.rim", "to": "top", "from": 1.5}, {"what": "hat", "to": "cup"}, {"what": "bird", "to": [3, 4]},
                {"what": "cpu", "to": "top"}]},
            "film": {"op": "sequence", "items": [{"id": "x", "source": "table"}, {"id": "y", "source": "hat", "start": 2},
                {"id": "z", "source": "table", "start": 4}]},
            "all": {"op": "over", "inputs": ["film", "bird"]}}));
        let d = Document {
            output: "all".into(),
            ..d
        };
        let x = d.with_shots().doc;
        let what = |nodes: &BTreeMap<NodeId, Node>| -> Vec<String> {
            let lines = nodes.get("holds").map(|n| n.items.as_slice()).unwrap_or_default();
            lines.iter().map(|i| text(i, "what").unwrap().to_string()).collect()
        };
        let shot = |name: &str| what(&x.components[&format!("sequence:film/{name}")].nodes);
        assert_eq!(shot("x"), ["cup.rim"]);
        assert_eq!(shot("y"), ["hat"]);
        assert_eq!(shot("z"), ["cup.rim"]);
        // What no shot shows keeps its own, and so does a name that is wrong.
        assert_eq!(what(&x.nodes), ["bird", "cpu"]);
        let mut d = d;
        let again = r#"{"op": "opacity", "inputs": {"source": "cup"}}"#;
        d.nodes.insert("again".into(), serde_json::from_str(again).unwrap());
        assert_eq!(what(&d.with_shots().doc.nodes), ["cup.rim", "bird", "cpu"]);
    }

    #[test]
    fn what_anything_left_reads_stays() {
        let d = doc(json!({
            "dot": {"op": "shape"}, "unused": {"op": "blur", "inputs": {"source": "dot"}},
            "film": {"op": "group", "inputs": {"source": "dot"}}}));
        let flat = d.flatten().unwrap();
        assert!(flat.doc.nodes.contains_key("dot") && flat.doc.nodes.contains_key("film/in/dot"));
    }

    #[test]
    fn sequences_inside_shots_have_the_shots_clock() {
        let d = doc(json!({
            "a": {"op": "solid"}, "b": {"op": "solid"},
            "scene": {"op": "sequence", "items": [{"id": "one", "source": "a"}, {"id": "two", "source": "b", "start": 0.7}]},
            "film": {"op": "sequence", "items": [{"id": "x", "source": "a"}, {"id": "y", "source": "scene", "start": 1.3}]}}));
        assert_eq!(problems(&d), Vec::<String>::new());
        let seen: Vec<String> = [38, 39, 59, 60].iter().map(|f| on_top(&d, *f)).collect();
        assert_eq!(
            seen,
            [
                "film/x/a",
                "film/y/scene/one/a",
                "film/y/scene/one/a",
                "film/y/scene/two/b"
            ]
        );
    }

    #[test]
    fn a_sequence_works_inside_a_component() {
        let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 10}, "output": "film",
            "components": {"act": {"params": {"r": 5}, "inputs": ["under"], "output": "s", "nodes": {
                "dot": {"op": "shape", "params": {"radius": "$r"}},
                "both": {"op": "over", "inputs": {"fg": "dot", "bg": "$under"}},
                "s": {"op": "sequence", "items": [{"id": "one", "source": "dot"}, {"id": "two", "source": "both", "start": 1}]}}}},
            "nodes": {"sky": {"op": "solid"},
                "film": {"op": "act", "inputs": {"under": "sky"}, "params": {"r": 9}, "timing": {"offset": 2}}}});
        let d = Document::from_json(&text.to_string()).unwrap();
        assert_eq!(problems(&d), Vec::<String>::new());
        let flat = d.flatten().unwrap();
        assert_eq!(flat.doc.nodes["film/s/two/dot"].params["radius"], Param::Number(9.0));
        assert_eq!(flat.doc.nodes["film/s/two/both"].inputs["bg"], "sky");
        assert!((clock(&d, "film/s/two/dot", 90)).abs() < 1e-9);
    }

    #[test]
    fn cues_place_shots_and_read_on_their_clocks() {
        let text = json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 10}, "output": "film",
            "cues": {"names": {"cut": 3.0, "fire": 4.5}},
            "nodes": {"a": {"op": "solid"},
                "b": {"op": "solid", "params": {"color": {"keys": [["@fire", [0, 0, 0]], ["@fire+1", [1, 1, 1]]]}}},
                "film": {"op": "sequence", "items": [{"id": "x", "source": "a"}, {"id": "y", "source": "b", "start": "@cut"}]}}});
        let d = Document::from_json(&text.to_string()).unwrap();
        let x = d.with_shots();
        assert!(x.cue_problems.is_empty(), "{:?}", x.cue_problems);
        assert_eq!(x.shots[1].first, 90);
        let flat = d.flatten().unwrap();
        let Param::Animated { keys, .. } = &flat.doc.nodes["film/y/b"].params["color"] else {
            panic!("keys")
        };
        // A cue is film time; the shot's clock starts at 3 s.
        assert_eq!(keys.iter().map(|k| k.t).collect::<Vec<_>>(), [1.5, 2.5]);
    }

    #[test]
    fn what_is_wrong_is_said() {
        let has = |d: &Document, what: &str| {
            let p = problems(d);
            assert!(p.iter().any(|m| m.contains(what)), "{what}: {p:?}");
        };
        has(
            &film(json!([{"id": "x", "source": "a", "start": 2}, {"id": "y", "source": "b", "start": 1}])),
            "film#y: starts at 1.000 s, not after `x`",
        );
        has(
            &film(json!([{"id": "x", "source": "a", "duration": 1}, {"id": "y", "source": "b", "start": 2}])),
            "film#y: nothing shows from 1.000 s",
        );
        has(
            &film(json!([{"id": "x", "source": "a"}, {"id": "y", "source": "b"}])),
            "film#y: says neither when it starts",
        );
        has(&film(json!([{"id": "x"}])), "film#x: a shot needs a `source`");
        has(
            &film(json!([{"source": "a"}, {"source": "b", "start": 11}])),
            "film#1: starts at 11.000 s, after the film ends",
        );
        has(
            &film(json!([{"source": "a"}, {"source": "b", "start": 1, "transition": "cover"}])),
            "film#1: `cover` needs `with`",
        );
        // A film with grain over its sequence has its shots.
        let mut graded = film(json!([{"id": "open", "source": "a"}, {"id": "mid", "source": "b", "start": 1}]));
        graded.nodes.insert(
            "grain".into(),
            serde_json::from_value(json!({"op": "grain", "inputs": {"source": "film"}})).unwrap(),
        );
        graded.output = "grain".into();
        let names: Vec<String> = graded.shots().into_iter().map(|s| s.id).collect();
        assert_eq!(names, ["open", "mid"]);
        // A film without sequences is left alone.
        let d = doc(json!({"film": {"op": "solid"}}));
        assert!(!d.uses_shots() && d.shots().is_empty());
    }
}
