//! Things stuck to hands. The arm that holds one doesn't swing as its figure
//! walks, and reaches with the point the thing hangs from; and a hand gets to
//! a thing as it takes it, and brings it to the place it leaves it on, so that
//! nothing jumps as it changes hands.

use super::places::{Scene, film_time, local};
use ultrafast_graph::rig::{HOLDS, THINGS};
use ultrafast_graph::snap::{Hold, Part, Span, Then, To};
use ultrafast_graph::{Document, Ease, Key, NodeId, Param};

/// Seconds a hand takes to get to what it takes, to bring it to where it
/// leaves it, and to go back to what it did before.
const TAKES: f64 = 0.4;
const BRINGS: f64 = 0.45;
const BACK: f64 = 0.45;
/// How long the line that takes a hand somewhere lasts: none, but a line
/// must begin before it ends.
const JUST: f64 = 1e-3;

/// A point of a figure's arm: the graph and node of the figure, the top of
/// the arm, and the bone and point (px as drawn at rest) it is.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Arm {
    pub graph: usize,
    pub rig: NodeId,
    pub top: usize,
    bone: usize,
    at: [f64; 2],
}

/// The point of a figure's arm that `part` of node `id` in graph `g` is,
/// however it is wrapped.
pub(super) fn arm(scene: &Scene, g: usize, id: &str, part: &Part, depth: usize) -> Option<Arm> {
    let n = scene.node(g, id).filter(|_| depth <= 16)?;
    let (Part::Item(name) | Part::Point(name)) = part else {
        return None;
    };
    if n.op == "rig" {
        let rig = scene.rig(g, id)?;
        let bone = rig.bone(name)?;
        return Some(Arm {
            graph: g,
            rig: id.to_string(),
            top: rig.limb(bone)?,
            bone,
            at: rig.end(bone),
        });
    }
    if let Some(k) = scene.inside(g, id) {
        let component = scene.graphs[k].component.as_deref()?;
        return match scene.doc.components[component].points.get(name) {
            Some(p) => {
                let (kk, on) = scene.find(k, p.on.as_deref()?).ok()?;
                let found = arm(scene, kk, &on.node, &on.part, depth + 1)?;
                Some(Arm { at: p.at, ..found })
            }
            None => arm(scene, k, scene.output(k), part, depth + 1),
        };
    }
    arm(scene, g, n.inputs.get("source")?, part, depth + 1)
}

/// A line of a list, read: the graph of the list, the thing it moves (none:
/// it moves an arm, or nothing that is there), and the arm it is stuck to.
struct Read {
    graph: usize,
    hold: Hold,
    thing: Option<(usize, NodeId)>,
    hand: Option<Arm>,
    /// What a figure does says it (and moves its arm itself).
    done: bool,
}

/// What hands that hold things are told.
#[derive(Default)]
pub(super) struct Hands {
    /// Params figures are given: the graph and node, the param, its value,
    /// and whether a param written there stays.
    params: Vec<(usize, NodeId, String, Param, bool)>,
    /// Lines that take a hand to a thing, or a thing to where it is left, in
    /// the graph of the list that has the thing; and for one that brings it,
    /// the points it is held by and left by when they are not the same.
    pub lines: Vec<(usize, Hold, Option<Brings>)>,
}

/// A thing a hand holds by one point (`what` and `at` of a line) and leaves
/// by another: the hand brings the first where the second will put it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Brings {
    pub held: (String, Option<Param>),
    pub left: (String, Option<Param>),
}

impl Hands {
    pub fn of(scene: &Scene, written: &Document) -> Hands {
        let mut read: Vec<Read> = Vec::new();
        for g in 0..scene.graphs.len() {
            let prefix = &scene.graphs[g].prefix;
            for (id, n) in scene.nodes(g).iter().filter(|(_, n)| n.op == "snap") {
                let (holds, _) = Hold::all(&format!("{prefix}{id}"), &super::numbered(scene, written, g, id, n));
                for hold in holds {
                    let moved = scene.moved(g, &hold.what).ok();
                    let what_arm = moved.as_ref().and_then(|(k, m)| arm(scene, *k, &m.node, &m.part, 0));
                    let hand = match &hold.to {
                        To::Named(s) => (scene.find(g, s).ok()).and_then(|(k, m)| arm(scene, k, &m.node, &m.part, 0)),
                        To::Place(_) => None,
                    };
                    read.push(Read {
                        graph: g,
                        thing: moved.filter(|_| what_arm.is_none()).map(|(k, m)| (k, m.node)),
                        hold,
                        hand,
                        done: id.ends_with(THINGS),
                    });
                }
            }
        }
        let mut out = Hands::default();
        out.hold(scene, &read);
        out.meet(scene, &read);
        out
    }

    /// Each arm that something is stuck to holds it: it doesn't swing, and
    /// what it is told to reach it reaches with that point.
    fn hold(&mut self, scene: &Scene, read: &[Read]) {
        let mut arms: Vec<(Arm, Vec<(f64, f64)>)> = Vec::new();
        for r in read.iter().filter(|r| r.thing.is_some()) {
            let Some(hand) = &r.hand else { continue };
            // In the figure's own seconds.
            let (list, own) = (&scene.graphs[r.graph].chain, scene.clock(hand.graph, &hand.rig));
            let at = |t: f64| match t.is_finite() {
                true => local(&own, film_time(list, t)),
                false => t,
            };
            let span = (at(r.hold.when.from), at(r.hold.when.until));
            let same = |a: &Arm| (a.graph, &a.rig, a.top) == (hand.graph, &hand.rig, hand.top);
            match arms.iter_mut().find(|(a, _)| same(a)) {
                Some((_, spans)) => spans.push(span),
                None => arms.push((hand.clone(), vec![span])),
            }
        }
        for (hand, mut spans) in arms {
            let Some(rig) = scene.rig(hand.graph, &hand.rig) else {
                continue;
            };
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            let key = |t: f64, v: f64| Key {
                t,
                v: vec![v],
                ease: Ease::InOutSine,
                ease_in: Ease::Linear,
                cue: None,
            };
            let mut keys = vec![key(-1e6, 0.0)];
            for (from, until) in spans {
                if from.is_finite() {
                    keys.push(key(from - 0.25, 0.0));
                }
                keys.push(key(from.max(-1e5), 1.0));
                if until.is_finite() {
                    keys.push(key(until, 1.0));
                    keys.push(key(until + 0.3, 0.0));
                }
            }
            keys.sort_by(|a, b| a.t.total_cmp(&b.t));
            // (Where spans overlap, it holds on.)
            let mut held: Vec<Key> = Vec::new();
            for k in keys {
                match held.last_mut() {
                    Some(last) if (last.t - k.t).abs() < 1e-9 => last.v[0] = last.v[0].max(k.v[0]),
                    _ => held.push(k),
                }
            }
            let top = rig.name(hand.top).to_string();
            let param = Param::keyed(held);
            self.params
                .push((hand.graph, hand.rig.clone(), format!("{HOLDS}{top}"), param, false));
            // What it is told to reach, it reaches with the point things
            // hang from (unless it is told another).
            let Some(n) = scene.node(hand.graph, &hand.rig) else {
                continue;
            };
            let reaches = n
                .params
                .get(&format!("reach_{top}"))
                .is_some_and(|p| !matches!(p, Param::Text(_)));
            let named = |k: &String| {
                let bone = k.strip_prefix("reach_at_").and_then(|b| rig.bone(b));
                bone.is_some_and(|b| b == hand.top || rig.limb(b) == Some(hand.top))
            };
            if reaches && !n.params.keys().any(named) {
                let bone = rig.name(hand.bone).to_string();
                let at = Param::Vector(hand.at.to_vec());
                self.params
                    .push((hand.graph, hand.rig.clone(), format!("reach_at_{bone}"), at, true));
            }
        }
    }

    /// Lines that take a hand to a thing just as it takes it, and that bring
    /// a thing to where it is left just as it lets go: unless a figure's
    /// doings do so, or the line says how long the thing takes to get there.
    fn meet(&mut self, scene: &Scene, read: &[Read]) {
        let fps = scene.doc.format.fps.max(1.0);
        let mut things: Vec<(usize, NodeId)> = read.iter().filter_map(|r| r.thing.clone()).collect();
        things.sort();
        things.dedup();
        for thing in things {
            let mut mine: Vec<&Read> = read
                .iter()
                .filter(|r| r.thing.as_ref() == Some(&thing) && !r.done)
                .collect();
            mine.sort_by(|a, b| a.hold.when.from.total_cmp(&b.hold.when.from));
            let quick = |r: &Read| r.hold.when.before.is_none_or(|b| b <= 0.0);
            for (i, r) in mine.iter().enumerate() {
                let (Some(hand), To::Named(name)) = (&r.hand, &r.hold.to) else {
                    continue;
                };
                let same = |o: &Read| {
                    o.hand
                        .as_ref()
                        .is_some_and(|a| (a.graph, &a.rig, a.top) == (hand.graph, &hand.rig, hand.top))
                };
                let Span { from, until, .. } = r.hold.when;
                let offset = |r: &Read, t: f64| {
                    let p = r.hold.offset.as_ref().and_then(|p| p.eval(t));
                    p.as_deref()
                        .map_or([0.0; 2], |v| [v[0], v.get(1).copied().unwrap_or(0.0)])
                };
                // It takes it from wherever it is: its hand gets there first.
                let before = mine[..i].iter().copied().filter(|o| o.hold.when.from < from);
                let was = before.max_by(|a, b| a.hold.when.until.min(from).total_cmp(&b.hold.when.until.min(from)));
                let holds = |o: &Read| o.hold.when.until >= from - 0.5 / fps;
                if from.is_finite() && quick(r) && !was.is_some_and(|o| same(o) && holds(o)) {
                    let o = offset(r, from);
                    self.lines.push((
                        r.graph,
                        Hold {
                            what: name.clone(),
                            at: r.hold.to_at.clone(),
                            to: To::Named(r.hold.what.clone()),
                            to_at: r.hold.at.clone(),
                            offset: (o != [0.0; 2]).then(|| Param::Vector(vec![-o[0], -o[1]])),
                            ..line(&r.hold.id, from, TAKES)
                        },
                        None,
                    ));
                }
                // It leaves it on a place or a thing (not a hand, that takes
                // it itself): its hand brings it there. A line that puts it
                // there while the hand still holds it (the later line counts)
                // takes the hand along, and keeps it there while both hold.
                let soon = 0.5 / fps;
                let next = (mine.iter().copied())
                    .filter(|o| {
                        !std::ptr::eq(*o, *r) && o.hold.when.from > from + soon && o.hold.when.from < until + soon
                    })
                    .min_by(|a, b| a.hold.when.from.total_cmp(&b.hold.when.from));
                let Some(next) = next.filter(|o| o.hold.when.from.is_finite()) else {
                    continue;
                };
                if next.hand.is_some() || !quick(next) || next.graph != r.graph {
                    continue;
                }
                let (at, stays) = match (next.hold.when.from - until).abs() < soon {
                    true => (until, until),
                    false => (next.hold.when.from, until.min(next.hold.when.until)),
                };
                let (a, b) = (offset(r, at), offset(next, at));
                let d = [b[0] - a[0], b[1] - a[1]];
                // (Left by another point than it is held by, it is brought so
                // that one gets there.)
                let point = |o: &Read| (o.hold.what.clone(), o.hold.at.clone());
                let brings = (point(r) != point(next)).then(|| Brings {
                    held: point(r),
                    left: point(next),
                });
                self.lines.push((
                    r.graph,
                    Hold {
                        what: name.clone(),
                        at: r.hold.to_at.clone(),
                        to: next.hold.to.clone(),
                        to_at: next.hold.to_at.clone(),
                        offset: (d != [0.0; 2]).then(|| Param::Vector(d.to_vec())),
                        ..lasting(&next.hold.id, at, stays, BRINGS)
                    },
                    brings,
                ));
            }
        }
    }

    /// `doc` with what its figures are told; none when that is nothing.
    pub fn told(&self, doc: &Document, scene: &Scene) -> Option<Document> {
        if self.params.is_empty() {
            return None;
        }
        let mut d = doc.clone();
        for (g, id, k, v, stays) in &self.params {
            let nodes = super::nodes_mut(&mut d, scene.graphs[*g].component.as_deref());
            if let Some(n) = nodes.get_mut(id)
                && !(*stays && n.params.contains_key(k))
            {
                n.params.insert(k.clone(), v.clone());
            }
        }
        Some(d)
    }
}

/// [`line`], that keeps the hand there until `until`.
fn lasting(id: &str, at: f64, until: f64, takes: f64) -> Hold {
    let mut h = line(id, at, takes);
    h.when.until = until.max(at);
    h
}

/// A line that takes a hand to where it is by `at`, in `takes` seconds, and
/// lets it go back.
fn line(id: &str, at: f64, takes: f64) -> Hold {
    Hold {
        id: id.to_string(),
        what: String::new(),
        at: None,
        to: To::Place(Param::Vector(vec![0.0, 0.0])),
        to_at: None,
        when: Span {
            from: at - JUST,
            until: at,
            before: Some(takes),
            after: Some(BACK),
            then: Then::Back,
            arc: 0.0,
        },
        turn: None,
        size: false,
        offset: None,
        along: None,
        within: None,
        lands: false,
    }
}
