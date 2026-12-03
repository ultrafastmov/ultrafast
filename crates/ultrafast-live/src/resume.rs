//! What a resumable export keeps between runs: its finished parts, each with
//! a key of everything its frames show, so a part is used again exactly when
//! rendering it would give the same picture. Changing one shot changes the
//! keys of the parts it is in and no others.

use crate::output::Target;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use ultrafast_graph::snap::{self, Tie};
use ultrafast_graph::{Document, Node};
use ultrafast_render::{media_path, ops};

/// Ops whose picture depends on every frame before it.
pub fn simulated(doc: &Document) -> bool {
    let sim = |n: &Node| matches!(n.op.as_str(), "fluid" | "feedback");
    doc.nodes.values().any(sim) || doc.components.values().any(|c| c.nodes.values().any(sim))
}

/// The keys of a film's parts.
pub struct Keys<'a> {
    doc: &'a Document,
    /// Each node's own content: its JSON, the files it names as they are
    /// now, and for an instance everything a component can hold.
    nodes: HashMap<&'a str, [u8; 32]>,
    /// What every part depends on: the engine, the GPU, the format, what is
    /// written.
    base: [u8; 32],
    simulated: bool,
    /// What is stuck to what.
    ties: Vec<Tie>,
}

impl<'a> Keys<'a> {
    /// Keys for exporting `doc` (files relative to `dir`) as `target` with
    /// the GPU called `gpu`.
    pub fn new(doc: &'a Document, dir: &Path, target: &Target, gpu: &str) -> Keys<'a> {
        // Sound is mixed in at the end, whatever the parts are.
        let target = Target { audio: None, ..*target };
        let engine = std::env::current_exe().ok().map(|p| stamp(&p));
        // Parts of different encoders don't join.
        let mut encoder: Vec<_> = std::env::vars_os()
            .filter(|(k, _)| k.to_string_lossy().starts_with("ULTRAFAST_NVENC"))
            .collect();
        encoder.sort();
        let mut h = blake3::Hasher::new();
        for s in [
            env!("CARGO_PKG_VERSION").to_string(),
            format!("{engine:?}"),
            gpu.to_string(),
            format!("{target:?}"),
            format!("{:?}", doc.format),
            doc.output.clone(),
            format!("{encoder:?}"),
        ] {
            h.update(s.as_bytes());
            h.update(b"\0");
        }
        // (Where its cues look, and the words there.)
        h.update(&content(&serde_json::to_value(&doc.cues).unwrap_or_default(), dir));
        let base = *h.finalize().as_bytes();
        let mut components = HashMap::new();
        for name in doc.components.keys() {
            component(doc, name, dir, &mut components);
        }
        let nodes = doc
            .nodes
            .iter()
            .filter(|(_, n)| n.op != "audio")
            .map(|(id, n)| {
                let mut h = blake3::Hasher::new();
                h.update(&content(&serde_json::to_value(n).unwrap_or_default(), dir));
                if let Some(c) = components.get(n.op.as_str()) {
                    h.update(c);
                }
                (id.as_str(), *h.finalize().as_bytes())
            })
            .collect();
        Keys {
            doc,
            nodes,
            base,
            simulated: simulated(doc),
            ties: snap::ties(doc),
        }
    }

    /// The key of the frames whose first is at `first` seconds and whose last
    /// is at `last`.
    pub fn part(&self, first: f64, last: f64) -> String {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut stack = vec![self.doc.output.as_str()];
        // A simulation shows what came before: everything counts.
        if self.simulated {
            stack.extend(self.nodes.keys());
        }
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(n) = self.doc.nodes.get(id) {
                stack.extend(self.shown(id, n, first, last));
            }
        }
        // What it shows may be stuck to things it doesn't.
        let mut held = vec![false; self.ties.len()];
        loop {
            let here = |t: &Tie| t.moves.as_ref().is_none_or(|id| seen.contains(id.as_str()));
            let Some(k) = (0..held.len()).find(|k| !held[*k] && here(&self.ties[*k])) else {
                break;
            };
            held[k] = true;
            seen.extend(self.ties[k].on.iter().map(String::as_str));
        }
        let mut ids: Vec<&str> = seen.into_iter().collect();
        ids.sort_unstable();
        let mut h = blake3::Hasher::new();
        h.update(&self.base);
        for (t, _) in self.ties.iter().zip(&held).filter(|(_, held)| **held) {
            h.update(t.said.as_bytes());
            h.update(b"\0");
        }
        for id in ids {
            h.update(id.as_bytes());
            h.update(b"\0");
            h.update(self.nodes.get(id).unwrap_or(&[0; 32]));
        }
        h.finalize().to_hex().to_string()
    }

    /// The inputs of a node that show in the frames from `first` to `last`:
    /// all of them, or where its window is shut throughout, the one it passes
    /// on. (Windows are judged at frames' own times, under motion blur too.)
    fn shown(&self, id: &str, n: &'a Node, first: f64, last: f64) -> Vec<&'a str> {
        let all = || n.sources().map(String::as_str).collect();
        let shut = n
            .timing
            .as_ref()
            .filter(|_| n.timing_cues.is_none())
            .is_some_and(|t| t.out_point.is_some_and(|out| out <= first) || t.in_point.is_some_and(|at| at > last));
        if !shut || self.doc.components.contains_key(&n.op) {
            return all();
        }
        // A list of layers shows its bottom one (a single one, nothing).
        if let Some(layers) = n.layers() {
            let under = layers.first().filter(|_| layers.len() > 1);
            return under.map(|s| s.as_str()).into_iter().collect();
        }
        let Ok(def) = ops::resolve(id, n) else { return all() };
        let Ok(ports) = ops::connected_ports(def, id, n) else {
            return all();
        };
        ops::passthrough(def, ports.len())
            .and_then(|i| n.inputs.get(&ports[i]))
            .map(String::as_str)
            .into_iter()
            .collect()
    }
}

/// What a component's picture depends on: its own nodes (sound is mixed in at
/// the end) and the components they use.
fn component<'a>(doc: &'a Document, name: &'a str, dir: &Path, known: &mut HashMap<&'a str, [u8; 32]>) -> [u8; 32] {
    if let Some(k) = known.get(name) {
        return *k;
    }
    // (One that holds itself is refused elsewhere; here it ends the walk.)
    known.insert(name, [0; 32]);
    let Some(c) = doc.components.get(name) else {
        return [0; 32];
    };
    let mut h = blake3::Hasher::new();
    let shown = ultrafast_graph::Component {
        nodes: c
            .nodes
            .iter()
            .filter(|(_, n)| n.op != "audio")
            .map(|(k, n)| (k.clone(), n.clone()))
            .collect(),
        ..c.clone()
    };
    h.update(&content(&serde_json::to_value(&shown).unwrap_or_default(), dir));
    for n in c.nodes.values().filter(|n| doc.components.contains_key(&n.op)) {
        h.update(&component(doc, &n.op, dir, known));
    }
    let key = *h.finalize().as_bytes();
    known.insert(name, key);
    key
}

/// A node's JSON and, for every text in it that names a file, the file as it
/// is now (a frame sequence: its folder).
fn content(v: &serde_json::Value, dir: &Path) -> [u8; 32] {
    fn files(v: &serde_json::Value, dir: &Path, h: &mut blake3::Hasher) {
        match v {
            serde_json::Value::String(s) if !s.is_empty() && s.len() < 4096 && !s.contains("://") => {
                let path = media_path(dir, s);
                let path = match s.contains("{frame") {
                    true => path.parent().map(Path::to_path_buf).unwrap_or(path),
                    false => path,
                };
                if let Some(s) = stamp(&path) {
                    h.update(format!("{s:?}").as_bytes());
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|v| files(v, dir, h)),
            serde_json::Value::Object(o) => o.values().for_each(|v| files(v, dir, h)),
            _ => {}
        }
    }
    let mut h = blake3::Hasher::new();
    h.update(v.to_string().as_bytes());
    files(v, dir, &mut h);
    *h.finalize().as_bytes()
}

/// What tells a file apart from another version of itself (a folder: from
/// when its files were other ones): its size, and when it was written (ns).
fn stamp(path: &Path) -> Option<(u64, u64)> {
    let time = |m: &std::fs::Metadata| {
        m.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64)
    };
    let m = std::fs::metadata(path).ok()?;
    if !m.is_dir() {
        return Some((m.len(), time(&m)));
    }
    let files = std::fs::read_dir(path)
        .ok()?
        .flatten()
        .filter_map(|e| e.metadata().ok());
    let (mut n, mut newest) = (0, 0);
    for f in files.filter(|f| f.is_file()) {
        n += f.len() + 1;
        newest = newest.max(time(&f));
    }
    Some((n, newest))
}

/// A finished part, as `parts.json` lists it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Kept {
    /// Frames of the output's own clock (frame 0 at the film's start).
    frames: Range<u64>,
    key: String,
    /// The file as it was written (see [`stamp`]).
    file: (u64, u64),
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Manifest {
    parts: BTreeMap<String, Kept>,
}

/// The parts of earlier runs of an export that can be used again, in its
/// folder, and where this run's are recorded.
pub struct Shelf {
    dir: PathBuf,
    manifest: Manifest,
}

impl Shelf {
    const LIST: &str = "parts.json";

    /// The shelf in `dir`, with the parts whose files are still as they
    /// were written.
    pub fn open(dir: &Path) -> Shelf {
        let mut manifest: Manifest = std::fs::read(dir.join(Self::LIST))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        manifest.parts.retain(|name, k| stamp(&dir.join(name)) == Some(k.file));
        Shelf {
            dir: dir.to_path_buf(),
            manifest,
        }
    }

    /// The parts of the output's frames `span` that show what rendering
    /// them now would, in order, none overlapping. Their files keep their
    /// names.
    pub fn usable(&self, span: &Range<u64>, key: impl Fn(&Range<u64>) -> String) -> Vec<(Range<u64>, String)> {
        let mut found: Vec<(&Range<u64>, &String)> = self
            .manifest
            .parts
            .iter()
            .filter(|(_, k)| !k.frames.is_empty() && k.frames.start >= span.start && k.frames.end <= span.end)
            .filter(|(_, k)| key(&k.frames) == k.key)
            .map(|(name, k)| (&k.frames, name))
            .collect();
        found.sort_by_key(|(f, _)| (f.start, f.end));
        let mut out: Vec<(Range<u64>, String)> = Vec::new();
        for (f, name) in found {
            if out.last().is_none_or(|(l, _)| l.end <= f.start) {
                out.push((f.clone(), name.clone()));
            }
        }
        out
    }

    /// Records a finished part.
    pub fn put(&mut self, name: &str, frames: Range<u64>, key: String) -> Result<(), String> {
        let file = stamp(&self.dir.join(name)).ok_or_else(|| format!("{name} is gone"))?;
        self.manifest.parts.insert(name.to_string(), Kept { frames, key, file });
        self.write()
    }

    /// Takes away the parts that aren't among `names`, recorded or not (an
    /// export that was killed leaves some).
    pub fn keep_only(&mut self, names: &HashSet<String>) -> Result<(), String> {
        remove_parts(&self.dir, |n| !names.contains(n));
        self.manifest.parts.retain(|n, _| names.contains(n));
        self.write()
    }

    /// Frames in the parts recorded.
    pub fn frames(&self) -> u64 {
        self.manifest
            .parts
            .values()
            .map(|k| k.frames.end - k.frames.start)
            .sum()
    }

    fn write(&self) -> Result<(), String> {
        let path = self.dir.join(Self::LIST);
        let new = self.dir.join("parts.json.new");
        std::fs::write(&new, serde_json::to_vec_pretty(&self.manifest).unwrap_or_default())
            .and_then(|()| std::fs::rename(&new, &path))
            .map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Takes away the parts in `dir` whose names `gone` picks: no file that isn't
/// a part.
pub fn remove_parts(dir: &Path, gone: impl Fn(&str) -> bool) {
    for f in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = f.file_name();
        let name = name.to_string_lossy();
        let part = name
            .strip_prefix("part")
            .is_some_and(|n| n.as_bytes().first().is_some_and(u8::is_ascii_digit));
        if part && gone(&name) {
            let _ = std::fs::remove_file(f.path());
        }
    }
}

/// The runs of `span` that `done` (in order) leaves.
pub fn gaps(span: &Range<u64>, done: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut out = Vec::new();
    let mut at = span.start;
    for d in done {
        if d.start > at {
            out.push(at..d.start);
        }
        at = at.max(d.end);
    }
    if at < span.end {
        out.push(at..span.end);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::Settings;

    fn film(red: &str, blue_radius: f64) -> Document {
        Document::from_json(
            &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
            "nodes": {
                "paper": {"op": "solid", "params": {"color": "#202020"}},
                "red": {"op": "solid", "params": {"color": red}},
                "blue": {"op": "path", "params": {"kind": "circle", "radius": blue_radius, "center": [10, 10]}},
                "soft": {"op": "blur", "inputs": {"source": "blue"}, "params": {"radius": 2}},
                "one": {"op": "over", "inputs": {"fg": "red", "bg": "paper"}, "timing": {"in": 0, "out": 10}},
                "film": {"op": "over", "inputs": {"fg": "soft", "bg": "one"}, "timing": {"in": 10, "out": 20}}
            }})
            .to_string(),
        )
        .unwrap()
    }

    fn key(d: &Document, from: f64, to: f64) -> String {
        let t = Settings::default().resolve(None, &d.format).unwrap();
        Keys::new(d, Path::new("/nowhere"), &t, "gpu").part(from, to)
    }

    #[test]
    fn a_change_to_one_shot_changes_its_parts_alone() {
        let a = film("#ff0000", 5.0);
        let b = film("#ff0000", 6.0);
        assert_eq!(key(&a, 0.0, 5.0), key(&b, 0.0, 5.0), "the second shot changed");
        assert_ne!(key(&a, 12.0, 18.0), key(&b, 12.0, 18.0));
        assert_ne!(key(&a, 5.0, 15.0), key(&b, 5.0, 15.0), "a part across the cut");
        assert_eq!(key(&a, 25.0, 30.0), key(&b, 25.0, 30.0));
        // Up to the very frames at its cuts.
        let frame = 1.0 / 30.0;
        assert_eq!(key(&a, 0.0, 10.0 - frame), key(&b, 0.0, 10.0 - frame));
        assert_ne!(key(&a, 0.0, 10.0), key(&b, 0.0, 10.0));
        assert_eq!(key(&a, 20.0, 25.0), key(&b, 20.0, 25.0));
        assert_ne!(key(&a, 20.0 - frame, 25.0), key(&b, 20.0 - frame, 25.0));
        let c = film("#ff0100", 5.0);
        assert_ne!(key(&a, 0.0, 5.0), key(&c, 0.0, 5.0));
        assert_eq!(key(&a, 12.0, 18.0), key(&c, 12.0, 18.0));
        // Times, size and settings.
        assert_ne!(key(&a, 0.0, 5.0), key(&a, 12.0, 18.0));
        let k = |json: &str| {
            let t = Settings::from_json(&serde_json::from_str(json).unwrap())
                .unwrap()
                .resolve(None, &a.format)
                .unwrap();
            Keys::new(&a, Path::new("/nowhere"), &t, "gpu").part(0.0, 5.0)
        };
        assert_ne!(k("{}"), k(r#"{"bitrate": "9M"}"#));
        assert_eq!(
            k("{}"),
            k(r#"{"audio_bitrate": "64k"}"#),
            "sound is mixed in at the end"
        );
    }

    #[test]
    fn a_change_to_one_shot_of_a_sequence_changes_its_parts_alone() {
        let film = |radius: f64, gain: f64| {
            let d = Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
                "nodes": {
                    "red": {"op": "solid", "params": {"color": "#ff0000"}},
                    "blue": {"op": "path", "params": {"kind": "circle", "radius": radius, "center": [10, 10]}},
                    "soft": {"op": "blur", "inputs": {"source": "blue"}, "params": {"radius": 2}},
                    "door": {"op": "audio", "params": {"src": "a.wav", "gain": gain}},
                    "film": {"op": "sequence", "items": [{"source": "red"}, {"source": "soft", "start": 10, "sounds": ["door"]},
                        {"source": "red", "start": 20}]}
                }})
                .to_string(),
            )
            .unwrap();
            d.with_shots().doc
        };
        let (a, b, louder) = (film(5.0, 1.0), film(6.0, 1.0), film(5.0, 0.5));
        assert_eq!(key(&a, 0.0, 9.9), key(&b, 0.0, 9.9));
        assert_ne!(key(&a, 10.0, 19.9), key(&b, 10.0, 19.9));
        assert_eq!(key(&a, 20.0, 29.0), key(&b, 20.0, 29.0));
        for (from, to) in [(0.0, 9.9), (10.0, 19.9), (20.0, 29.0)] {
            assert_eq!(
                key(&a, from, to),
                key(&louder, from, to),
                "sound is mixed in at the end"
            );
        }
    }

    /// A cup is seen from 10 to 20 s, in the hand of a man seen until 10 s; the
    /// list is the film's own.
    #[test]
    fn what_a_shot_is_stuck_to_changes_its_parts() {
        let film = |man: f64, bird: f64, until: f64, after: f64| {
            let d = Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
                "nodes": {
                    "art": {"op": "path", "params": {"kind": "circle", "radius": 5, "center": [10, 10]}},
                    "man": {"op": "transform", "inputs": {"source": "art"}, "params": {"position": [man, 10]}},
                    "cup": {"op": "path", "params": {"kind": "circle", "radius": 2, "center": [10, 10]}},
                    "bird": {"op": "path", "params": {"kind": "circle", "radius": bird, "center": [1, 1]}},
                    "hat": {"op": "path", "params": {"kind": "circle", "radius": 3, "center": [1, 1]}},
                    "paper": {"op": "solid", "params": {"color": "#202020"}},
                    "one": {"op": "over", "inputs": {"fg": "man", "bg": "paper"}, "timing": {"in": 0, "out": 10}},
                    "two": {"op": "over", "inputs": {"fg": "cup", "bg": "one"}, "timing": {"in": 10, "out": 20}},
                    "film": {"op": "over", "inputs": {"fg": "hat", "bg": "two"}, "timing": {"in": 20, "out": 30}},
                    "near": {"op": "over", "inputs": {"fg": "bird", "bg": "paper"}},
                    "holds": {"op": "snap", "items": [
                        {"what": "cup", "to": "man", "until": until},
                        {"what": "hat", "to": [5, after]}]}
                }})
                .to_string(),
            )
            .unwrap();
            [key(&d, 0.0, 9.0), key(&d, 12.0, 18.0), key(&d, 22.0, 28.0)]
        };
        let a = film(20.0, 4.0, 15.0, 5.0);
        // The man moves: so does the cup. The hat and the paper stay.
        let b = film(21.0, 4.0, 15.0, 5.0);
        assert!(a[0] != b[0] && a[1] != b[1] && a[2] == b[2]);
        // The hand lets go at another time.
        let b = film(20.0, 4.0, 16.0, 5.0);
        assert!(a[0] == b[0] && a[1] != b[1] && a[2] == b[2]);
        // Another line is of other parts, what nothing holds of none.
        let b = film(20.0, 4.0, 15.0, 6.0);
        assert!(a[0] == b[0] && a[1] == b[1] && a[2] != b[2]);
        assert_eq!(a, film(20.0, 9.0, 15.0, 5.0));
    }

    /// A light at a lamp is drawn again when the lamp moves.
    #[test]
    fn a_named_point_changes_the_parts_that_follow_it() {
        let film = |lamp: f64| {
            let d = Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
                "nodes": {
                    "art": {"op": "path", "params": {"kind": "circle", "radius": 5, "center": [10, 10]}},
                    "lamp": {"op": "transform", "inputs": {"source": "art"}, "params": {"position": [lamp, 10]}},
                    "glow": {"op": "shape", "params": {"center": "lamp", "size": [8, 8]}},
                    "paper": {"op": "solid", "params": {"color": "#202020"}},
                    "one": {"op": "over", "inputs": {"fg": "lamp", "bg": "paper"}, "timing": {"in": 0, "out": 10}},
                    "film": {"op": "over", "inputs": {"fg": "glow", "bg": "one"}, "timing": {"in": 10, "out": 20}}
                }})
                .to_string(),
            )
            .unwrap();
            [key(&d, 0.0, 9.0), key(&d, 12.0, 18.0), key(&d, 22.0, 28.0)]
        };
        let (a, b) = (film(20.0), film(30.0));
        assert!(a[0] != b[0] && a[1] != b[1] && a[2] == b[2]);
    }

    /// A thing is drawn again when what a figure does with it changes, though
    /// the figure is not there any more; whether the figure is drawn in the
    /// film or a component has it.
    #[test]
    fn what_a_figure_did_with_a_thing_changes_the_parts_that_show_it() {
        let film = |part: bool, to: f64, gone: f64| {
            let bones = serde_json::json!([
                {"id": "body", "pivot": [0, -60], "source": "art"},
                {"id": "arm_near", "parent": "body", "pivot": [0, -50], "source": "art"},
                {"id": "fore_near", "parent": "arm_near", "pivot": [0, -40], "tip": [0, -30], "source": "art"},
                {"id": "hand_near", "parent": "fore_near", "pivot": [0, -30], "tip": [0, -26], "source": "art"}]);
            let acts = serde_json::json!([
                {"do": "pick_up", "what": "cup", "at": 2}, {"do": "put_down", "at": 5, "to": [to, 20]}]);
            let all: Vec<_> = [&bones, &acts].iter().flat_map(|a| a.as_array().unwrap().clone()).collect();
            let (man, components) = match part {
                true => (
                    serde_json::json!({"op": "person", "items": acts}),
                    serde_json::json!({"person": {"output": "figure", "rest": "figure", "nodes": {
                        "art": {"op": "shape"}, "figure": {"op": "rig", "items": bones}}}}),
                ),
                false => (serde_json::json!({"op": "rig", "items": all}), serde_json::json!({})),
            };
            let d = Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
                "components": components,
                "nodes": {
                    "art": {"op": "shape"},
                    "man": man,
                    "cup": {"op": "path", "params": {"kind": "circle", "radius": 2, "center": [10, 10]}},
                    "hat": {"op": "path", "params": {"kind": "circle", "radius": 3, "center": [1, 1]}},
                    "paper": {"op": "solid", "params": {"color": "#202020"}},
                    "one": {"op": "over", "inputs": {"fg": "man", "bg": "paper"}, "timing": {"in": 0, "out": gone}},
                    "two": {"op": "over", "inputs": {"fg": "cup", "bg": "one"}, "timing": {"in": 10, "out": 20}},
                    "film": {"op": "over", "inputs": {"fg": "hat", "bg": "two"}, "timing": {"in": 20, "out": 30}}
                }})
                .to_string(),
            )
            .unwrap();
            [key(&d, 0.0, 9.0), key(&d, 12.0, 18.0), key(&d, 22.0, 28.0)]
        };
        // (Whether a component has him, and which parts keep their key.)
        let mut kept = Vec::new();
        for part in [false, true] {
            let a = film(part, 30.0, 10.0);
            // He puts it somewhere else: the cup alone, later, is drawn again.
            let b = film(part, 40.0, 10.0);
            kept.push((part, [a[0] == b[0], a[1] == b[1], a[2] == b[2]]));
        }
        // He is seen doing it, the cup is where he left it, and the hat has
        // nothing to do with it.
        let only_the_hat = [false, false, true];
        assert_eq!(kept, [(false, only_the_hat), (true, only_the_hat)]);
    }

    #[test]
    fn a_list_of_layers_shows_its_bottom_one_outside_its_window() {
        let film = |top: &str, bottom: &str| {
            Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
                "nodes": {
                    "bottom": {"op": "solid", "params": {"color": bottom}},
                    "top": {"op": "solid", "params": {"color": top}},
                    "mid": {"op": "path", "params": {"kind": "circle", "radius": 5, "center": [10, 10]}},
                    "film": {"op": "over", "inputs": ["bottom", "mid", "top"], "timing": {"in": 10, "out": 20}}
                }})
                .to_string(),
            )
            .unwrap()
        };
        let a = film("#ff0000", "#000000");
        let (top, bottom) = (film("#00ff00", "#000000"), film("#ff0000", "#111111"));
        assert_eq!(key(&a, 0.0, 5.0), key(&top, 0.0, 5.0));
        assert_ne!(key(&a, 0.0, 5.0), key(&bottom, 0.0, 5.0));
        assert_ne!(key(&a, 12.0, 18.0), key(&top, 12.0, 18.0));
        assert_ne!(key(&a, 12.0, 18.0), key(&bottom, 12.0, 18.0));
    }

    #[test]
    fn a_changed_file_changes_the_parts_that_show_it() {
        let dir = std::env::temp_dir().join(format!("ultrafast-keys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.png"), "one").unwrap();
        let mut d = film("#ff0000", 5.0);
        let image: Node = serde_json::from_str(r#"{"op":"image","params":{"src":"a.png"}}"#).unwrap();
        d.nodes.insert("red".into(), image);
        let t = Settings::default().resolve(None, &d.format).unwrap();
        let k = |from, to| Keys::new(&d, &dir, &t, "gpu").part(from, to);
        let (one, two) = (k(0.0, 5.0), k(12.0, 18.0));
        std::fs::write(dir.join("a.png"), "another").unwrap();
        assert_ne!(k(0.0, 5.0), one);
        assert_eq!(k(12.0, 18.0), two);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_simulation_depends_on_the_whole_film() {
        let mut d = film("#ff0000", 5.0);
        let sim: Node = serde_json::from_str(r#"{"op":"fluid","params":{}}"#).unwrap();
        d.nodes.insert("smoke".into(), sim);
        let before = key(&d, 25.0, 30.0);
        let solid: Node = serde_json::from_str(r##"{"op":"solid","params":{"color":"#00ff00"}}"##).unwrap();
        d.nodes.insert("red".into(), solid);
        assert_ne!(key(&d, 25.0, 30.0), before);
    }

    #[test]
    fn parts_are_kept_while_their_files_and_keys_hold() {
        let dir = std::env::temp_dir().join(format!("ultrafast-shelf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = Shelf::open(&dir);
        for (name, frames) in [
            ("part0.mp4", 0..100),
            ("part100.mp4", 100..160),
            ("part160.mp4", 160..200),
        ] {
            std::fs::write(dir.join(name), "frames").unwrap();
            s.put(name, frames, "k".into()).unwrap();
        }
        // One cut short since, one with another key.
        std::fs::write(dir.join("part0.mp4"), "fr").unwrap();
        let s = Shelf::open(&dir);
        let usable = |key: &dyn Fn(&Range<u64>) -> String, span| -> Vec<Range<u64>> {
            s.usable(&span, key).into_iter().map(|(f, _)| f).collect()
        };
        assert_eq!(usable(&|_| "k".into(), 0..300), [100..160, 160..200]);
        assert_eq!(
            usable(&|f| if f.start == 100 { "other".into() } else { "k".into() }, 0..300),
            [160..200]
        );
        assert_eq!(usable(&|_| "k".into(), 120..300), [160..200]);
        assert_eq!(gaps(&(0..300), &[100..160, 160..200]), [0..100, 200..300]);
        assert_eq!(gaps(&(0..10), &[]), [0..10]);
        assert!(gaps(&(0..10), &[0..10]).is_empty());
        // Written again since, as long as it was.
        let again = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
        let f = std::fs::File::options()
            .write(true)
            .open(dir.join("part100.mp4"))
            .unwrap();
        f.set_modified(again).unwrap();
        assert_eq!(Shelf::open(&dir).usable(&(0..300), |_| "k".into()).len(), 1);
        let mut s = Shelf::open(&dir);
        for other in ["part300.partial.mp4", "party.mp4"] {
            std::fs::write(dir.join(other), "").unwrap();
        }
        s.keep_only(&["part160.mp4".to_string()].into()).unwrap();
        let there = |n: &str| dir.join(n).exists();
        assert_eq!(
            (s.frames(), there("part160.mp4"), there("part100.mp4")),
            (40, true, false)
        );
        assert!(!there("part300.partial.mp4") && there("party.mp4"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
