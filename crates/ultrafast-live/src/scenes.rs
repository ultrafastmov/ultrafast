//! A film's shots, as its document has them: the shots of a `sequence`, or
//! the layers that take turns on the screen, or what `transition`s join.
//! What a look at a film goes by, and where its pieces start.

use ultrafast_graph::{Document, Node};

/// A stretch of a film between two cuts: frames `first` up to, not
/// including, `end` at the document's frame rate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scene {
    /// Its shot's id, or the node's that shows it.
    pub name: String,
    pub first: u64,
    pub end: u64,
}

impl Scene {
    /// The frame in its middle.
    pub fn middle(&self) -> u64 {
        self.first + (self.end - self.first) / 2
    }
}

/// The film's shots, in order, none overlapping. Empty when it is all one,
/// or can't be told apart. (A `sequence` with word cues needs its cues
/// loaded.)
pub fn scenes(doc: &Document) -> Vec<Scene> {
    let total = doc.format.frame_count();
    let mut found = in_sequence(doc);
    if found.is_empty() {
        found = taking_turns(doc);
    }
    if found.is_empty() {
        found = joined(doc);
    }
    // One after another, inside the film.
    found.sort_by_key(|s| (s.first, s.end));
    let mut out: Vec<Scene> = Vec::new();
    for mut s in found {
        s.end = s.end.min(total);
        if let Some(last) = out.last_mut() {
            // (A crossfade: the next one starts in this one's end.)
            last.end = last.end.min(s.first);
            if last.first >= last.end {
                out.pop();
            }
        }
        if s.first < s.end {
            out.push(s);
        }
    }
    match out.len() {
        0 | 1 => Vec::new(),
        _ => out,
    }
}

/// The shots of the film's `sequence`, which effects and titles may lie on.
fn in_sequence(doc: &Document) -> Vec<Scene> {
    let mut id = doc.output.as_str();
    for _ in 0..=doc.nodes.len() {
        let Some(n) = doc.nodes.get(id) else { break };
        if n.op == "sequence" {
            let shots = match id == doc.output {
                true => doc.shots(),
                // (The film's shots are those of its output.)
                false => {
                    let mut d = doc.clone();
                    d.output = id.to_string();
                    d.shots()
                }
            };
            let scene = |s: ultrafast_graph::sequence::Shot| Scene {
                name: s.id,
                first: s.first,
                end: s.end,
            };
            return shots.into_iter().filter(|s| !s.over).map(scene).collect();
        }
        let Some(next) = beneath(n) else { break };
        id = next;
    }
    Vec::new()
}

/// The one input of a node that only changes a picture.
fn source(n: &Node) -> Option<&str> {
    match n.inputs.len() {
        1 if n.op != "over" => n.inputs.values().next().map(String::as_str),
        _ => None,
    }
}

/// The picture that a node changes, or puts something on.
fn beneath(n: &Node) -> Option<&str> {
    let under = || n.layers().and_then(|l| l.first().map(|id| id.as_str()));
    let bg = || n.inputs.get("bg").filter(|_| n.op == "over").map(String::as_str);
    source(n).or_else(under).or_else(bg)
}

/// The frames a node's window shows (None: it has none, or only half of
/// one). Films open theirs half a shutter early, so that the blur of a
/// shot's first frame is all its own.
fn window(doc: &Document, n: &Node) -> Option<(u64, u64)> {
    let t = n.timing.as_ref()?;
    let frame = |s: f64| (s.is_finite()).then(|| (s * doc.format.fps - 1e-3).ceil().max(0.0) as u64);
    Some((frame(t.in_point?)?, frame(t.out_point?)?))
}

/// The layers under the film's finish that take turns: one's window opens
/// where the one before it closes.
fn taking_turns(doc: &Document) -> Vec<Scene> {
    let mut found: Vec<Scene> = Vec::new();
    let mut add = |id: &str, span: Option<(u64, u64)>| {
        let shown = span.filter(|(a, b)| a < b);
        if let Some((first, end)) = shown {
            found.push(Scene {
                name: id.to_string(),
                first,
                end,
            });
        }
        shown.is_some()
    };
    let mut id = doc.output.as_str();
    // (No longer a walk than there are nodes: one that holds itself is
    // refused elsewhere.)
    for _ in 0..=doc.nodes.len() {
        let Some(n) = doc.nodes.get(id) else { break };
        let shows = |id: &str| doc.nodes.get(id).and_then(|n| window(doc, n));
        if let Some(layers) = n.layers() {
            for l in layers.iter().skip(1) {
                add(l, shows(l));
            }
            let Some(under) = layers.first() else { break };
            if add(under, shows(under)) {
                break;
            }
            id = under;
        } else if n.op == "over" {
            // The window is on the layer, or on what puts it there.
            let span = window(doc, n);
            match n.inputs.get("fg") {
                Some(fg) if span.is_none() => add(fg, shows(fg)),
                _ => add(id, span),
            };
            let Some(bg) = n.inputs.get("bg") else { break };
            id = bg;
        } else if let Some(s) = source(n) {
            id = s;
        } else {
            add(id, window(doc, n));
            break;
        }
    }
    // Titles and the like come and go over a film; shots follow each other.
    found.sort_by_key(|s| (s.first, s.end));
    let follow = |w: &&[Scene]| w[1].first.abs_diff(w[0].end) <= 2;
    let following = found.windows(2).filter(follow).count();
    if found.len() < 2 || following * 10 < (found.len() - 1) * 6 {
        return Vec::new();
    }
    found
}

/// What a chain of `transition`s joins, cut in the middle of each.
fn joined(doc: &Document) -> Vec<Scene> {
    let fps = doc.format.fps;
    let mut cuts: Vec<(u64, String)> = Vec::new();
    let mut id = doc.output.as_str();
    for _ in 0..=doc.nodes.len() {
        let Some(n) = doc.nodes.get(id) else { break };
        let number = |k: &str, or: f64| {
            n.params
                .get(k)
                .and_then(|p| p.eval(0.0))
                .and_then(|v| v.first().copied())
                .unwrap_or(or)
        };
        if n.op == "transition" {
            let (Some(a), Some(b)) = (n.inputs.get("a"), n.inputs.get("b")) else {
                break;
            };
            let middle = (number("at", 0.0) + number("duration", 0.8) / 2.0) * fps;
            if !(middle > 0.0 && middle.is_finite()) {
                return Vec::new();
            }
            cuts.push((middle.round() as u64, b.clone()));
            id = a;
        } else if let Some(next) = beneath(n) {
            id = next;
        } else {
            break;
        }
    }
    if cuts.is_empty() {
        return Vec::new();
    }
    // The film's first shot is what is under them all.
    cuts.push((0, id.to_string()));
    cuts.sort();
    let total = doc.format.frame_count();
    let ends: Vec<u64> = cuts.iter().skip(1).map(|c| c.0).chain([total]).collect();
    cuts.into_iter()
        .zip(ends)
        .map(|((first, name), end)| Scene { name, first, end })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn film(nodes: Value, output: &str) -> Document {
        let d = json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 60, "duration": 10}, "output": output, "nodes": nodes});
        Document::from_json(&d.to_string()).unwrap()
    }

    fn found(d: &Document) -> Vec<(String, u64, u64)> {
        scenes(d).into_iter().map(|s| (s.name, s.first, s.end)).collect()
    }

    fn list(v: &[(&str, u64, u64)]) -> Vec<(String, u64, u64)> {
        v.iter().map(|(n, a, b)| (n.to_string(), *a, *b)).collect()
    }

    #[test]
    fn the_shots_of_a_sequence() {
        let d = film(
            json!({"a": {"op": "solid"}, "b": {"op": "solid"},
            "film": {"op": "sequence", "items": [{"id": "open", "source": "a"}, {"id": "rest", "source": "b", "start": 4}]},
            "finish": {"op": "grain", "inputs": {"source": "film"}}}),
            "finish",
        );
        assert_eq!(found(&d), list(&[("open", 0, 240), ("rest", 240, 600)]));
    }

    /// As films made before `sequence` have them: a chain, each shot's window
    /// opening half a shutter early, under a finish.
    #[test]
    fn layers_that_take_turns() {
        let half = 0.25 / 60.0;
        let shot = |fg: &str, bg: &str, a: f64, b: f64| json!({"op": "over", "inputs": {"fg": fg, "bg": bg}, "timing": {"in": a - half, "out": b - half}});
        let d = film(
            json!({
                "ground": {"op": "solid"}, "x": {"op": "solid"}, "y": {"op": "solid"}, "z": {"op": "solid"},
                "s1": shot("x", "ground", 0.0, 2.0),
                "s2": shot("y", "s1", 2.0, 5.5),
                "s3": shot("z", "s2", 5.5, 10.0),
                "soft": {"op": "bloom", "inputs": {"source": "s3"}},
                "out": {"op": "grain", "inputs": {"source": "soft"}}
            }),
            "out",
        );
        assert_eq!(found(&d), list(&[("s1", 0, 120), ("s2", 120, 330), ("s3", 330, 600)]));
        // Windows on the layers themselves, in one stack; a title that comes
        // and goes is no shot.
        let shot = |a: f64, b: f64| json!({"op": "solid", "timing": {"in": a, "out": b}});
        let d = film(
            json!({"ground": {"op": "solid"}, "one": shot(0.0, 3.0), "two": shot(3.0, 6.0), "three": shot(6.0, 10.0),
            "all": {"op": "over", "inputs": ["ground", "one", "two", "three"]}}),
            "all",
        );
        assert_eq!(
            found(&d),
            list(&[("one", 0, 180), ("two", 180, 360), ("three", 360, 600)])
        );
        let d = film(
            json!({"ground": {"op": "solid"}, "name": shot(1.0, 3.0), "logo": shot(7.0, 9.0), "end": shot(9.5, 10.0),
            "all": {"op": "over", "inputs": ["ground", "name", "logo", "end"]}}),
            "all",
        );
        assert!(found(&d).is_empty());
    }

    #[test]
    fn what_transitions_join() {
        let d = film(
            json!({"a": {"op": "solid"}, "b": {"op": "solid"}, "c": {"op": "solid"},
            "t1": {"op": "transition", "inputs": {"a": "a", "b": "b"}, "params": {"at": 2, "duration": 1}},
            "t2": {"op": "transition", "inputs": {"a": "t1", "b": "c"}, "params": {"at": 6, "duration": 0.5}},
            "out": {"op": "grain", "inputs": {"source": "t2"}}}),
            "out",
        );
        assert_eq!(found(&d), list(&[("a", 0, 150), ("b", 150, 375), ("c", 375, 600)]));
        assert_eq!(scenes(&d)[1].middle(), 262);
        // All one picture.
        assert!(found(&film(json!({"a": {"op": "solid"}}), "a")).is_empty());
    }
}
