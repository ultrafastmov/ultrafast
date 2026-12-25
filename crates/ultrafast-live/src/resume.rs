//! What a resumable export keeps between runs: its finished parts, each with
//! a key of everything its frames show, so a part is used again exactly when
//! rendering it would give the same picture. Changing one shot changes the
//! keys of the parts it is in and no others.

use crate::output::Target;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use ultrafast_graph::snap::{self, Tie};
use ultrafast_graph::{Document, Node, NodeId, Param, Timing};
use ultrafast_render::{geom, media_path, ops};

/// Ops whose picture depends on every frame before it.
pub fn simulated(doc: &Document) -> bool {
    let sim = |n: &Node| matches!(n.op.as_str(), "fluid" | "feedback");
    doc.nodes.values().any(sim) || doc.components.values().any(|c| c.nodes.values().any(sim))
}

/// The keys of a film's parts.
pub struct Keys<'a> {
    doc: Cow<'a, Document>,
    /// Each node's own content: its JSON, the files it names as they are
    /// now, and for an instance everything a component can hold.
    nodes: HashMap<String, [u8; 32]>,
    /// What lays the shots of sequences over one another (see [`joins`]):
    /// its content without when it does that, where that may be left out.
    joins: HashMap<String, Option<[u8; 32]>>,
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
    pub fn new(doc: Cow<'a, Document>, dir: &Path, target: &Target, gpu: &str) -> Keys<'a> {
        // Sound is mixed in at the end, whatever the parts are.
        let target = Target { audio: None, ..*target };
        let engine = std::env::current_exe().ok().map(|p| stamp(&p));
        // Parts of different encoders don't join. (How many there may be, and
        // when they are opened, makes no difference to what they make.)
        let same = |k: &str| ["ULTRAFAST_NVENC_SESSIONS", "ULTRAFAST_NVENC_AHEAD"].contains(&k);
        let mut encoder: Vec<_> = std::env::vars_os()
            .filter(|(k, _)| {
                let k = k.to_string_lossy();
                k.starts_with("ULTRAFAST_NVENC") && !same(&k)
            })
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
        // (A family may be found in a file that other shots are set in.)
        for file in geom::files_of_families(&doc.fonts_named(), dir) {
            h.update(format!("{} {:?}", file.display(), stamp(&file)).as_bytes());
        }
        // (Where its cues look, and the words there.)
        h.update(&content(&serde_json::to_value(&doc.cues).unwrap_or_default(), dir));
        let base = *h.finalize().as_bytes();
        let mut components = HashMap::new();
        for name in doc.components.keys() {
            component(&doc, name, dir, &mut components);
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
                (id.clone(), *h.finalize().as_bytes())
            })
            .collect();
        let joins = joins(&doc)
            .into_iter()
            .map(|(id, n, free)| {
                let always = Node {
                    timing: None,
                    ..n.clone()
                };
                let whenever = || content(&serde_json::to_value(&always).unwrap_or_default(), dir);
                (id.to_string(), free.then(whenever))
            })
            .collect();
        Keys {
            nodes,
            joins,
            base,
            simulated: simulated(&doc),
            ties: snap::ties(&doc),
            doc,
        }
    }

    /// The key of the frames whose first is at `first` seconds and whose last
    /// is at `last`.
    pub fn part(&self, first: f64, last: f64) -> String {
        let mut h = blake3::Hasher::new();
        h.update(&self.base);
        let say = |id: Option<&str>, h: &mut blake3::Hasher| {
            h.update(id.unwrap_or_default().as_bytes());
            h.update(b"\0");
        };
        let top = self.stands(&self.doc.output, first, last);
        say(top, &mut h);
        let mut stack: Vec<&str> = top.into_iter().collect();
        // A simulation shows what came before: everything counts.
        if self.simulated {
            stack.extend(self.nodes.keys().map(String::as_str));
        }
        // Each node, and what stands at its inputs.
        let mut seen: BTreeMap<&str, Vec<Option<&str>>> = BTreeMap::new();
        while let Some(id) = stack.pop() {
            if seen.contains_key(id) {
                continue;
            }
            let n = self.doc.nodes.get(id);
            let shown = n.map_or(Vec::new(), |n| self.shown(id, n, first, last));
            let at_inputs: Vec<Option<&str>> = shown.into_iter().map(|s| self.stands(s, first, last)).collect();
            stack.extend(at_inputs.iter().flatten());
            seen.insert(id, at_inputs);
        }
        // What it shows may be stuck to things it doesn't: they count as they
        // are, with all they are drawn from and seen through.
        let mut held = vec![false; self.ties.len()];
        loop {
            let here = |t: &Tie| t.moves.as_ref().is_none_or(|id| seen.contains_key(id.as_str()));
            let Some(k) = (0..held.len()).find(|k| !held[*k] && here(&self.ties[*k])) else {
                break;
            };
            held[k] = true;
            for id in &self.ties[k].on {
                seen.entry(id.as_str()).or_default();
            }
        }
        for (t, _) in self.ties.iter().zip(&held).filter(|(_, held)| **held) {
            h.update(t.said.as_bytes());
            h.update(b"\0");
        }
        for (id, at_inputs) in seen {
            say(Some(id), &mut h);
            h.update(self.content(id, first, last));
            at_inputs.into_iter().for_each(|s| say(s, &mut h));
            h.update(b"\0");
        }
        h.finalize().to_hex().to_string()
    }

    /// What counts of a node in the frames from `first` to `last`. What lays
    /// a shot over another all through them is the same wherever its cuts
    /// are.
    fn content(&self, id: &str, first: f64, last: f64) -> &[u8; 32] {
        let on = |t: Timing| t.in_point.is_none_or(|at| at <= first) && t.out_point.is_none_or(|out| out > last);
        let on = |id: &str| self.doc.nodes.get(id).and_then(|n| n.timing).is_some_and(on);
        let whenever = self.joins.get(id).and_then(Option::as_ref);
        whenever
            .filter(|_| on(id))
            .or_else(|| self.nodes.get(id))
            .unwrap_or(&[0; 32])
    }

    /// What shows in the frames from `first` to `last` where the node `id`
    /// is read: itself, or under the shots of a sequence that are not on
    /// then, the one that is (None: nothing).
    fn stands<'n>(&'n self, id: &'n str, first: f64, last: f64) -> Option<&'n str> {
        let mut at = id;
        // (No longer a walk than there are nodes: one that holds itself is
        // refused elsewhere.)
        for _ in 0..=self.doc.nodes.len() {
            let (Some(n), Some(join)) = (self.doc.nodes.get(at), self.joins.get(at)) else {
                break;
            };
            let Some(next) = self.passes(at, n, first, last) else {
                break;
            };
            // (How a shot that counts when it comes is come to, counts.)
            let into = n.op == "transition" && n.inputs.get("b").map(String::as_str) == next;
            if into && join.is_none() {
                break;
            }
            at = next?;
        }
        Some(at)
    }

    /// The inputs of a node that show in the frames from `first` to `last`:
    /// all of them, or the one it passes on.
    fn shown<'n>(&self, id: &str, n: &'n Node, first: f64, last: f64) -> Vec<&'n str> {
        match self.passes(id, n, first, last) {
            None => n.sources().map(String::as_str).collect(),
            Some(one) => one.into_iter().collect(),
        }
    }

    /// The input a node passes on in the frames from `first` to `last`, if
    /// that is all it does in them: its window is shut throughout, or it is a
    /// transition that is yet to start, or over. (Some(None): it shows
    /// nothing. Windows are judged at frames' own times, under motion blur
    /// too.)
    fn passes<'n>(&self, id: &str, n: &'n Node, first: f64, last: f64) -> Option<Option<&'n str>> {
        if let Some((start, end)) = runs(n, self.doc.format.fps) {
            let input = |port: &str| n.inputs.get(port).map(|s| Some(s.as_str()));
            return match () {
                () if last < start => input("a"),
                () if first >= end => input("b"),
                () => None,
            };
        }
        let shut = n
            .timing
            .as_ref()
            .filter(|_| n.timing_cues.is_none())
            .is_some_and(|t| t.out_point.is_some_and(|out| out <= first) || t.in_point.is_some_and(|at| at > last));
        if !shut || self.doc.components.contains_key(&n.op) {
            return None;
        }
        // A list of layers shows its bottom one (a single one, nothing).
        if let Some(layers) = n.layers() {
            let under = layers.first().filter(|_| layers.len() > 1);
            return Some(under.map(|s| s.as_str()));
        }
        let def = ops::resolve(id, n).ok()?;
        let ports = ops::connected_ports(def, id, n).ok()?;
        let through = ops::passthrough(def, ports.len()).and_then(|i| n.inputs.get(&ports[i]));
        Some(through.map(String::as_str))
    }
}

/// When a transition runs, where plain numbers say so: from, and up to.
fn runs(n: &Node, fps: f64) -> Option<(f64, f64)> {
    if n.op != "transition" || n.timing.is_some() || n.timing_cues.is_some() {
        return None;
    }
    let number = |name: &str, or: f64| match n.params.get(name) {
        None => Some(or),
        Some(Param::Number(v)) => Some(*v),
        Some(_) => None,
    };
    let start = number("at", 0.0)?;
    // (As the renderer has it: a frame at least.)
    let long = number("duration", 0.8)?.max(1.0 / fps.max(1e-6));
    (start.is_finite() && long.is_finite()).then_some((start, start + long))
}

/// What lays the shots of sequences over one another, their cuts and the
/// transitions between them, and whether a shot that is on is drawn the same
/// whenever it comes and goes. Shots share no nodes (see
/// [`Document::with_shots`]), so one that isn't on changes nothing in those
/// that are. But where much in a shot reads the same node, how that is drawn
/// may depend on when things are on.
fn joins(doc: &Document) -> Vec<(&str, &Node, bool)> {
    let mut known = HashMap::new();
    let mut shot = |id: &NodeId| {
        let op = &doc.nodes.get(id).filter(|n| n.op.starts_with("sequence:"))?.op;
        Some(!*known.entry(op).or_insert_with(|| crowded(doc, op, 0)))
    };
    let mut crossings: HashMap<&str, bool> = HashMap::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| n.op == "transition") {
        if let Some(free) = n.inputs.get("b").and_then(&mut shot) {
            crossings.insert(id, free);
        }
    }
    let window_alone = |t: &Timing| {
        *t == Timing {
            in_point: t.in_point,
            out_point: t.out_point,
            ..Default::default()
        }
    };
    let mut free = |id: &str, n: &Node| match n.op.as_str() {
        "transition" => crossings.get(id).copied(),
        "over" if n.timing_cues.is_none() && n.timing.as_ref().is_some_and(window_alone) => {
            let top = n.inputs.get("fg")?;
            crossings.get(top.as_str()).copied().or_else(|| shot(top))
        }
        _ => None,
    };
    doc.nodes
        .iter()
        .filter_map(|(id, n)| Some((id.as_str(), n, free(id, n)?)))
        .collect()
}

/// The most readers a node of a shot has for that. (The renderer looks at
/// when they are on where there are more than its most copies of a heavy
/// layer; some nodes stand for two.)
const READERS: usize = 2;

/// Whether the component `name` has a node that many others in it read.
fn crowded(doc: &Document, name: &str, depth: usize) -> bool {
    let Some(c) = doc.components.get(name) else {
        return false;
    };
    if depth > 16 {
        return true;
    }
    let mut reads: HashMap<&str, usize> = HashMap::new();
    for s in c.nodes.values().flat_map(Node::sources) {
        *reads.entry(s.as_str()).or_default() += 1;
    }
    reads.values().any(|r| *r > READERS) || c.nodes.values().any(|n| crowded(doc, &n.op, depth + 1))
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
pub(crate) fn stamp(path: &Path) -> Option<(u64, u64)> {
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
    /// Parts being made, by their stems.
    #[serde(default)]
    making: BTreeMap<String, Making>,
    /// The parts of a finished export stay too (`--keep-parts`).
    #[serde(default)]
    stay: bool,
}

/// A part being made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Making {
    /// Its frames, if it gets to make them all.
    frames: Range<u64>,
    key: String,
}

/// What ends the name of a part that is being written (its first frame
/// begins it: `part0000500.partial.ts`), whose frames so far can be read.
pub const UNFINISHED: &str = ".partial.ts";

/// The unfinished parts in `dir`: each file, and the frame it starts at.
fn unfinished(dir: &Path) -> Vec<(PathBuf, u64)> {
    let files = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut found: Vec<(PathBuf, u64)> = files
        .filter_map(|f| {
            let name = f.file_name();
            let start = name.to_str()?.strip_prefix("part")?.strip_suffix(UNFINISHED)?;
            Some((f.path(), start.parse().ok()?))
        })
        .collect();
    found.sort();
    found
}

/// Frames in the unfinished parts in `dir`.
pub fn unfinished_frames(dir: &Path) -> u64 {
    unfinished(dir).iter().map(|(file, _)| whole_frames(file)).sum()
}

/// The frames that are whole in an unfinished part.
pub fn whole_frames(file: &Path) -> u64 {
    open_part(file).and_then(crate::ts::whole_units).unwrap_or(0)
}

fn open_part(file: &Path) -> std::io::Result<impl std::io::Read> {
    Ok(std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(file)?))
}

/// What tells `file` apart (see [`stamp`]), once what is in it is on the disk
/// (where that can be had).
pub fn on_the_disk(file: &Path) -> Option<(u64, u64)> {
    let file_to_write = std::fs::File::options().write(true).open(file);
    let _ = file_to_write.and_then(|f| f.sync_data());
    stamp(file)
}

/// An export may stop here while it starts: the tests make it.
fn may_stop() {
    #[cfg(test)]
    tests::may_stop();
}

/// The name the file of a part has until it is whole and on the list: that
/// of `part0000500.mp4` is `part0000500.partial.mp4`.
fn unnamed(name: &str) -> String {
    match name.split_once('.') {
        Some((stem, ending)) => format!("{stem}.partial.{ending}"),
        None => format!("{name}.partial"),
    }
}

/// Whether an export that wrote to `dir` left something to go on from.
pub fn left(dir: &Path) -> bool {
    dir.is_dir() && (!Shelf::open(dir).manifest.parts.is_empty() || !unfinished(dir).is_empty())
}

/// The parts of earlier runs of an export that can be used again, in its
/// folder, and where this run's are recorded.
pub struct Shelf {
    dir: PathBuf,
    manifest: Manifest,
    /// When the list was written, and whether it has changed since.
    written: Option<Instant>,
    changed: bool,
    /// When the parts being made were started, by their stems.
    started: HashMap<String, Instant>,
}

impl Shelf {
    const LIST: &str = "parts.json";

    /// How long the list may be behind, and how long a part takes to make
    /// that may be lost with it if this process stops: each writing of it
    /// waits for the disk, as long as a few light frames take.
    pub const HOLD: Duration = Duration::from_secs(1);

    /// The shelf in `dir`, with the parts whose files are still as they
    /// were written (those an export was stopped in the middle of naming,
    /// too).
    pub fn open(dir: &Path) -> Shelf {
        let mut manifest: Manifest = std::fs::read(dir.join(Self::LIST))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        manifest.parts.retain(|name, k| {
            let is = |name: &str| stamp(&dir.join(name)) == Some(k.file);
            is(name) || is(&unnamed(name))
        });
        Shelf {
            dir: dir.to_path_buf(),
            manifest,
            written: None,
            changed: false,
            started: HashMap::new(),
        }
    }

    /// Starts an export. A part the last one was in the middle of is a part
    /// of its own, up to its last whole frame, if its frames still hold, and
    /// is taken away otherwise. `key` is a part's key now.
    ///
    /// Wherever this stops, the next one has all that this one had.
    pub fn begin(&mut self, stay: bool, key: impl Fn(&Range<u64>) -> String) -> Result<(), String> {
        // Parts that were on the list and didn't get their names any more.
        let dir = &self.dir;
        self.manifest.parts.retain(|name, k| {
            let to = dir.join(name);
            if stamp(&to) != Some(k.file) {
                let _ = std::fs::rename(dir.join(unnamed(name)), &to);
                may_stop();
            }
            stamp(&to) == Some(k.file)
        });
        let making = std::mem::take(&mut self.manifest.making);
        let mut unnamed_yet = Vec::new();
        for (file, start) in unfinished(&self.dir) {
            let stem = file
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(UNFINISHED))
                .unwrap_or_default();
            let end = match making.get(stem) {
                Some(m) if m.frames.start == start && key(&m.frames) == m.key => {
                    m.frames.end.min(start + whole_frames(&file))
                }
                _ => start,
            };
            let name = format!("{stem}.ts");
            let frames = start..end;
            if frames.is_empty() || self.has(&name, &frames, &key) {
                continue;
            }
            let Some(written) = on_the_disk(&file) else { continue };
            let key = key(&frames);
            let kept = Kept {
                frames,
                key,
                file: written,
            };
            self.manifest.parts.insert(name.clone(), kept);
            unnamed_yet.push((file, name));
        }
        self.manifest.stay |= stay;
        // On the list before they have their names, as all parts are: the
        // next one gives them theirs, if this one doesn't get there.
        self.write()?;
        for (file, name) in unnamed_yet {
            let to = self.dir.join(name);
            std::fs::rename(&file, &to).map_err(|e| format!("{}: {e}", to.display()))?;
            may_stop();
        }
        // (By its name alone, a file is no part.)
        remove_parts(&self.dir, |n| !self.manifest.parts.contains_key(n));
        // (The first part that is made is on the list at once.)
        self.written = None;
        Ok(())
    }

    /// Whether the part `name` on the list has the frames `frames`, which an
    /// export stopped in the middle of making once more: it is as it was
    /// written, shows what rendering it now would, and can be read to its
    /// end.
    fn has(&self, name: &str, frames: &Range<u64>, key: impl Fn(&Range<u64>) -> String) -> bool {
        self.manifest.parts.get(name).is_some_and(|k| {
            let there = || crate::ts::units(open_part(&self.dir.join(name))?);
            k.frames.start == frames.start
                && k.frames.end >= frames.end
                && key(&k.frames) == k.key
                && there().is_ok_and(|n| n == k.frames.end - k.frames.start)
        })
    }

    /// The part `stem` is being made: `frames`, or the first of them. `key`
    /// is theirs.
    pub fn start(&mut self, stem: &str, frames: Range<u64>, key: String) -> Result<(), String> {
        self.manifest.making.insert(stem.to_string(), Making { frames, key });
        self.started.insert(stem.to_string(), Instant::now());
        self.changed = true;
        self.save(Self::HOLD)
    }

    /// Whether the parts of a finished export stay.
    pub fn stays(&self) -> bool {
        self.manifest.stay
    }

    /// The parts of the output's frames `span`, among those `of` picks by
    /// their frames and names, that show what rendering them now would, in
    /// order, none overlapping.
    pub fn usable(
        &self,
        span: &Range<u64>,
        of: impl Fn(&Range<u64>, &str) -> bool,
        key: impl Fn(&Range<u64>) -> String,
    ) -> Vec<Range<u64>> {
        let mut found: Vec<&Range<u64>> = self
            .manifest
            .parts
            .iter()
            .filter(|(_, k)| !k.frames.is_empty() && k.frames.start >= span.start && k.frames.end <= span.end)
            .filter(|(name, k)| of(&k.frames, name) && key(&k.frames) == k.key)
            .map(|(_, k)| &k.frames)
            .collect();
        found.sort_by_key(|f| (f.start, f.end));
        let mut out: Vec<Range<u64>> = Vec::new();
        for f in found {
            if out.last().is_none_or(|l| l.end <= f.start) {
                out.push(f.clone());
            }
        }
        out
    }

    /// Records a part that is whole and on the disk, but doesn't have its
    /// name yet: it gets that next. So one that has its name is never lost,
    /// and one that is recorded is the very file it was recorded as, or none.
    pub fn put(&mut self, name: &str, frames: Range<u64>, key: String) -> Result<(), String> {
        let file = stamp(&self.dir.join(unnamed(name))).ok_or_else(|| format!("{name} is gone"))?;
        self.manifest.parts.insert(name.to_string(), Kept { frames, key, file });
        let stem = name.split_once('.').map_or(name, |(stem, _)| stem);
        self.manifest.making.remove(stem);
        self.changed = true;
        // (What took long to make is not left to chance.)
        let quick = self.started.remove(stem).is_some_and(|t| t.elapsed() < Self::HOLD);
        self.save(if quick { Self::HOLD } else { Duration::ZERO })
    }

    /// Writes the list, if it has changed and was not written for `age`.
    pub fn save(&mut self, age: Duration) -> Result<(), String> {
        if !self.changed || self.written.is_some_and(|w| w.elapsed() < age) {
            return Ok(());
        }
        self.write()
    }

    /// Takes the part `name` away: it isn't what it was recorded as.
    pub fn forget(&mut self, name: &str) {
        self.manifest.parts.remove(name);
        let _ = std::fs::remove_file(self.dir.join(name));
        let _ = self.write();
    }

    /// Takes away the parts that aren't among `names`, recorded or not (an
    /// export that was killed leaves some).
    pub fn keep_only(&mut self, names: &HashSet<String>) -> Result<(), String> {
        remove_parts(&self.dir, |n| !names.contains(n));
        self.manifest.parts.retain(|n, _| names.contains(n));
        self.manifest.making.clear();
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

    fn write(&mut self) -> Result<(), String> {
        (self.written, self.changed) = (Some(Instant::now()), false);
        let path = self.dir.join(Self::LIST);
        let new = self.dir.join("parts.json.new");
        let text = serde_json::to_vec_pretty(&self.manifest).unwrap_or_default();
        // (On the disk before it takes the other's place: a machine that
        // stops has one or the other.)
        may_stop();
        std::fs::File::create(&new)
            .and_then(|mut f| {
                std::io::Write::write_all(&mut f, &text)?;
                f.sync_data()
            })
            .and_then(|()| {
                may_stop();
                std::fs::rename(&new, &path)
            })
            .map_err(|e| format!("{}: {e}", path.display()))?;
        may_stop();
        Ok(())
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
            may_stop();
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
        Keys::new(Cow::Borrowed(d), Path::new("/nowhere"), &t, "gpu").part(from, to)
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
            Keys::new(Cow::Borrowed(&a), Path::new("/nowhere"), &t, "gpu").part(0.0, 5.0)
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

    /// Text that names a family may be set from a file that another shot names.
    #[test]
    fn a_font_file_counts_where_its_family_is_named() {
        let fonts = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets/fonts");
        let film = |first: &str, second: &str| {
            let text = |font: &str| serde_json::json!({"op": "text", "params": {"text": "Ag", "font": font}});
            let d = Document::from_json(
                &serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 20}, "output": "film",
                "nodes": {
                    "a": text(first), "b": text(second),
                    "film": {"op": "sequence", "items": [{"source": "a"}, {"source": "b", "start": 10}]}
                }})
                .to_string(),
            )
            .unwrap();
            let t = Settings::default().resolve(None, &d.format).unwrap();
            Keys::new(Cow::Owned(d.with_shots().doc), &fonts, &t, "gpu").part(10.0, 19.0)
        };
        let anton = film("Anton-Regular.ttf", "Anton");
        assert_ne!(anton, film("VT323-Regular.ttf", "Anton"), "no such file any more");
        assert_eq!(anton, film("Anton-Regular.ttf", "Anton"));
        assert_eq!(
            film("Anton-Regular.ttf", "Lora"),
            film("VT323-Regular.ttf", "Lora"),
            "other fonts"
        );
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
            let all: Vec<_> = [&bones, &acts]
                .iter()
                .flat_map(|a| a.as_array().unwrap().clone())
                .collect();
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

    /// Shots of a sequence, as `(id, color, start, transition)`, in a film of
    /// 30 s.
    fn shots(items: &[(&str, &str, f64, &str)]) -> Document {
        let mut nodes = serde_json::json!({});
        let mut list = Vec::new();
        for (id, color, start, transition) in items {
            nodes[format!("look-{id}")] = serde_json::json!({"op": "solid", "params": {"color": color}});
            list.push(
                serde_json::json!({"id": id, "source": format!("look-{id}"), "start": start,
                "transition": transition, "transition_time": 1}),
            );
        }
        nodes["film"] = serde_json::json!({"op": "sequence", "items": list});
        let d = serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30},
            "output": "film", "nodes": nodes});
        Document::from_json(&d.to_string()).unwrap().with_shots().doc
    }

    /// Parts that differ between two films, of those of 5 s each.
    fn other_parts(a: &Document, b: &Document) -> Vec<usize> {
        let frame = 1.0 / 30.0;
        (0..6)
            .filter(|i| {
                let (from, to) = (5.0 * *i as f64, 5.0 * (*i + 1) as f64 - frame);
                key(a, from, to) != key(b, from, to)
            })
            .collect()
    }

    #[test]
    fn a_cut_that_moves_changes_the_parts_at_it_alone() {
        let film = |one: f64, two: f64| {
            shots(&[
                ("a", "#ff0000", 0.0, "cut"),
                ("b", "#00ff00", one, "cut"),
                ("c", "#0000ff", two, "cut"),
            ])
        };
        // A shot's clock starts with it, so all of the one that starts there
        // is another. The one before it and the one after it stay.
        assert_eq!(other_parts(&film(10.0, 20.0), &film(12.0, 20.0)), [2, 3]);
        // A long shot stays up to the part its end is in.
        assert_eq!(other_parts(&film(5.0, 20.0), &film(5.0, 22.0)), [4, 5]);
        assert!(other_parts(&film(5.0, 22.0), &film(5.0, 22.0)).is_empty());
    }

    #[test]
    fn a_shot_put_in_between_changes_the_parts_it_is_in_alone() {
        let a = shots(&[("a", "#ff0000", 0.0, "cut"), ("c", "#0000ff", 20.0, "cut")]);
        let b = shots(&[
            ("a", "#ff0000", 0.0, "cut"),
            ("b", "#00ff00", 10.0, "cut"),
            ("c", "#0000ff", 20.0, "cut"),
        ]);
        // (And the last shot's: what is under it is another's.)
        let other = other_parts(&a, &b);
        assert_eq!(other[..2], [2, 3], "{other:?}");
        assert!(!other.contains(&0) && !other.contains(&1), "{other:?}");
    }

    #[test]
    fn a_shot_past_a_transition_changes_its_own_parts_alone() {
        let film = |last: &str| {
            shots(&[
                ("a", "#ff0000", 0.0, "cut"),
                ("b", "#00ff00", 10.0, "crossfade"),
                ("c", last, 20.0, "crossfade"),
            ])
        };
        // It fades in from 20 s on.
        assert_eq!(other_parts(&film("#0000ff"), &film("#0000fe")), [4, 5]);
        // The one it comes from is under it until the fade is over (21 s).
        let film = |middle: &str| {
            shots(&[
                ("a", "#ff0000", 0.0, "cut"),
                ("b", middle, 10.0, "crossfade"),
                ("c", "#0000ff", 20.0, "crossfade"),
            ])
        };
        assert_eq!(other_parts(&film("#00ff00"), &film("#00fe00")), [2, 3, 4]);
    }

    /// Where layers may be drawn in another way when others come and go, they
    /// all count.
    #[test]
    fn windows_count_where_shots_share_layers() {
        let film = |cut: f64| {
            let d = serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30}, "output": "film",
            "nodes": {
                "paper": {"op": "solid", "params": {"color": "#202020"}},
                "red": {"op": "solid", "params": {"color": "#ff0000"}},
                "one": {"op": "over", "inputs": {"fg": "red", "bg": "paper"}, "timing": {"in": 0, "out": cut}},
                "film": {"op": "over", "inputs": {"fg": "red", "bg": "one"}, "timing": {"in": cut, "out": 30}}
            }});
            Document::from_json(&d.to_string()).unwrap()
        };
        assert_eq!(other_parts(&film(10.0), &film(12.0)), [0, 1, 2, 3, 4, 5]);
        // So they do for a shot with a layer that much of it reads, but not
        // for the others.
        let film = |cut: f64, readers: usize| {
            let mut nodes = serde_json::json!({"ball": {"op": "path", "params": {"kind": "circle", "radius": 5, "center": [10, 10]}},
                "other": {"op": "solid", "params": {"color": "#ff0000"}}, "last": {"op": "solid", "params": {"color": "#0000ff"}}});
            let ids: Vec<String> = (0..3).map(|i| format!("t{i}")).collect();
            for (i, id) in ids.iter().enumerate() {
                let source = if i < readers {
                    "ball".to_string()
                } else {
                    format!("ball{i}")
                };
                nodes[&source] = nodes["ball"].clone();
                nodes[id] =
                    serde_json::json!({"op": "transform", "inputs": {"source": source}, "params": {"scale": 1 + i}});
            }
            nodes["all"] = serde_json::json!({"op": "over", "inputs": ids});
            nodes["film"] = serde_json::json!({"op": "sequence", "items": [{"source": "all"}, {"source": "other", "start": cut},
                {"source": "last", "start": 20}]});
            let d = serde_json::json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 30},
                "output": "film", "nodes": nodes});
            Document::from_json(&d.to_string()).unwrap().with_shots().doc
        };
        assert_eq!(other_parts(&film(10.0, 3), &film(12.0, 3)), [0, 1, 2, 3]);
        assert_eq!(other_parts(&film(10.0, 2), &film(12.0, 2)), [2, 3]);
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
        let k = |from, to| Keys::new(Cow::Borrowed(&d), &dir, &t, "gpu").part(from, to);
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

    /// What an export was in the middle of when it stopped is a part of its
    /// own, if its frames still hold.
    #[test]
    fn an_unfinished_part_is_used_up_to_its_last_whole_frame() {
        let dir = std::env::temp_dir().join(format!("ultrafast-resume-unfinished-{}", std::process::id()));
        let left_by_one_that_stopped = || {
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut s = Shelf::open(&dir);
            s.begin(false, |_| String::new()).unwrap();
            for (start, frames) in [(500u64, 40u64), (1000, 7)] {
                let stem = format!("part{start:07}");
                s.start(&stem, start..start + 500, "as it was".into()).unwrap();
                let file = std::fs::File::create(dir.join(stem + UNFINISHED)).unwrap();
                let mut w = crate::ts::TsWriter::new(file, crate::ts::Stream::H264);
                for i in 0..frames {
                    w.write(&[7; 500], 90_000 + i * 1500, 90_000 + i * 1500, i == 0)
                        .unwrap();
                }
            }
            s.save(Duration::ZERO).unwrap();
            // One that was never begun as a part of this film.
            std::fs::write(dir.join(format!("part0002000{UNFINISHED}")), "what").unwrap();
        };
        left_by_one_that_stopped();
        assert!(left(&dir));
        assert_eq!(unfinished_frames(&dir), 39 + 6, "the last of each may be cut off");
        let mut s = Shelf::open(&dir);
        s.begin(false, |_| "as it was".into()).unwrap();
        let all = |_: &Range<u64>, _: &str| true;
        assert_eq!(
            s.usable(&(0..3000), all, |_| "as it was".into()),
            [500..539, 1000..1006]
        );
        assert_eq!(unfinished_frames(&dir), 0);
        assert!(!dir.join(format!("part0002000{UNFINISHED}")).exists());
        // One of them shows something else now.
        left_by_one_that_stopped();
        let mut s = Shelf::open(&dir);
        let key = |f: &Range<u64>| match f.start {
            1000 => "as it was".to_string(),
            _ => "another".to_string(),
        };
        s.begin(false, key).unwrap();
        assert_eq!(s.usable(&(0..3000), all, key), vec![1000..1006]);
        let files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(files.len(), 2, "its list and one part: {files:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A part as it is made: `frames` of a stream, under the name it has until
    /// it is on the list.
    fn written(dir: &Path, name: &str, frames: u64, byte: u8) {
        let file = std::fs::File::create(dir.join(unnamed(name))).unwrap();
        let mut w = crate::ts::TsWriter::new(file, crate::ts::Stream::H264);
        for i in 0..frames {
            w.write(&[byte; 500], 90_000 + i * 1500, 90_000 + i * 1500, i == 0)
                .unwrap();
        }
    }

    fn named(dir: &Path, name: &str) {
        std::fs::rename(dir.join(unnamed(name)), dir.join(name)).unwrap();
    }

    /// The files of parts in `dir`, by name.
    fn files(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = (std::fs::read_dir(dir).unwrap().flatten())
            .map(|f| f.file_name().into_string().unwrap())
            .filter(|n| n.strip_prefix("part").is_some_and(|n| n.starts_with(char::is_numeric)))
            .collect();
        names.sort();
        names
    }

    /// What an export finds that comes after one that stopped, of the frames
    /// 0 to 600, with every part's key `key` now.
    fn gone_on(dir: &Path, key: &str) -> Vec<Range<u64>> {
        let had = left(dir);
        let mut s = Shelf::open(dir);
        s.begin(false, |_| key.into()).unwrap();
        let used = s.usable(&(0..600), |_, _| true, |_| key.into());
        assert!(had || used.is_empty(), "{used:?} where nothing was left");
        // All it has are whole files by their names.
        assert!(files(dir).iter().all(|n| !n.contains("partial")), "{:?}", files(dir));
        assert_eq!(files(dir).len(), s.manifest.parts.len());
        used
    }

    /// Wherever an export stops while it makes a part, the part is used from
    /// when it is on the list on, and is the new one, not the one that was
    /// there before. (One that is made in less than [`Shelf::HOLD`] may not
    /// be on the list yet, and is made again then.)
    #[test]
    fn a_part_is_not_lost_wherever_an_export_stops() {
        let dir = std::env::temp_dir().join(format!("ultrafast-steps-{}", std::process::id()));
        for (name, older, quick) in [
            ("part0.ts", false, false),
            ("part0.ts", true, false),
            ("part0.ts", false, true),
            ("part0.ts", true, true),
            ("part0.mp4", false, false),
            ("part0.mp4", true, false),
        ] {
            let stream = name.ends_with(".ts");
            // Stopped before the first step, after it, and so on.
            for steps in 0..=5 {
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                let mut s = Shelf::open(&dir);
                s.begin(false, |_| String::new()).unwrap();
                if older {
                    written(&dir, name, 60, 1);
                    s.put(name, 0..60, "old".into()).unwrap();
                    named(&dir, name);
                }
                // (Exactly as many bytes as the one before it.)
                let step: [&dyn Fn(&mut Shelf); 5] = [
                    &|s: &mut Shelf| {
                        if stream {
                            s.start("part0", 0..60, "new".into()).unwrap();
                            s.save(Duration::ZERO).unwrap();
                        }
                    },
                    &|_| written(&dir, name, 30, 2),
                    &|_| written(&dir, name, 60, 2),
                    &|s: &mut Shelf| {
                        if !quick {
                            let since = Instant::now().checked_sub(Shelf::HOLD).unwrap();
                            s.started.insert("part0".into(), since);
                        }
                        s.put(name, 0..60, "new".into()).unwrap()
                    },
                    &|_| named(&dir, name),
                ];
                for step in &step[..steps] {
                    step(&mut s);
                }
                drop(s);
                let want = match steps {
                    0 | 1 => 0,
                    // (Of a stream, what can be read of it is used.)
                    2 if stream => 29,
                    3 if stream => 59,
                    2 | 3 => 0,
                    4 if quick => 59,
                    5 if quick => 0,
                    _ => 60,
                };
                let told = format!("{name}, older {older}, quick {quick}, stopped after {steps} steps");
                let used = gone_on(&dir, "new");
                let frames: u64 = used.iter().map(|f| f.end - f.start).sum();
                assert_eq!(frames, want, "{told}");
                if want > 0 {
                    let bytes = std::fs::read(dir.join(name)).unwrap();
                    let has = |byte: u8| bytes.windows(99).any(|w| w == [byte; 99]);
                    assert!(has(2) && !has(1), "{told}");
                }
                // The one before it is there until another takes its name.
                let kept = older && (steps <= 1 || (!stream && steps <= 3));
                if kept {
                    assert_eq!(gone_on(&dir, "old"), vec![0..60], "{told}");
                } else {
                    assert!(gone_on(&dir, "old").is_empty(), "{told}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A part that is on the list, but isn't there, or isn't what was listed,
    /// isn't used: whether it has its name or had yet to get it.
    #[test]
    fn a_part_on_the_list_that_is_not_whole_is_not_used() {
        let dir = std::env::temp_dir().join(format!("ultrafast-listed-{}", std::process::id()));
        // (One that is another is as long, and written a moment later.)
        let gone = |f: &Path| std::fs::remove_file(f).unwrap();
        let short = |f: &Path| {
            let bytes = std::fs::read(f).unwrap();
            let was = f.metadata().unwrap().modified().unwrap();
            std::fs::write(f, &bytes[..bytes.len() / 2]).unwrap();
            let f = std::fs::File::options().write(true).open(f).unwrap();
            f.set_modified(was).unwrap();
        };
        let empty = |f: &Path| std::fs::write(f, "").unwrap();
        let another = |f: &Path| {
            let was = f.metadata().unwrap().modified().unwrap();
            let f = std::fs::File::options().write(true).open(f).unwrap();
            f.set_modified(was + Duration::from_millis(1)).unwrap();
        };
        let damage: [(&str, &dyn Fn(&Path)); 4] = [
            ("gone", &gone),
            ("short", &short),
            ("empty", &empty),
            ("another", &another),
        ];
        for name in ["part60.ts", "part60.mp4"] {
            for has_its_name in [false, true] {
                // (Its name is free, or that of the one before it.)
                for older in [false, true] {
                    for (what, damage) in damage {
                        let _ = std::fs::remove_dir_all(&dir);
                        std::fs::create_dir_all(&dir).unwrap();
                        let mut s = Shelf::open(&dir);
                        s.begin(false, |_| String::new()).unwrap();
                        let other = name.replace("60", "0");
                        written(&dir, &other, 60, 3);
                        s.put(&other, 0..60, "k".into()).unwrap();
                        if older {
                            written(&dir, name, 60, 1);
                            s.put(name, 60..120, "k".into()).unwrap();
                            named(&dir, name);
                        }
                        written(&dir, name, 60, 2);
                        s.put(name, 60..120, "k".into()).unwrap();
                        if has_its_name {
                            named(&dir, name);
                        }
                        drop(s);
                        let told = format!("{name} {what}, named {has_its_name}, older {older}");
                        damage(&dir.join(match has_its_name {
                            true => name.to_string(),
                            false => unnamed(name),
                        }));
                        assert_eq!(gone_on(&dir, "k"), vec![0..60], "{told}");
                        assert_eq!(files(&dir), [other], "{told}");
                    }
                }
            }
        }
        // One that is whole takes the place of any other file by its name.
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = Shelf::open(&dir);
        written(&dir, "part0.ts", 60, 2);
        s.put("part0.ts", 0..60, "k".into()).unwrap();
        std::fs::write(dir.join("part0.ts"), "something").unwrap();
        // And by its name alone, a file is no part.
        std::fs::write(dir.join("part120.ts"), "something").unwrap();
        std::fs::write(dir.join("party.ts"), "something").unwrap();
        assert_eq!(gone_on(&dir, "k"), vec![0..60]);
        assert!(std::fs::read(dir.join("part0.ts")).unwrap().len() > 60 * 500);
        assert!(!dir.join("part120.ts").exists() && dir.join("party.ts").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    thread_local! {
        /// How many steps an export that starts takes before it is stopped
        /// (None: it isn't).
        static STEPS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }

    const STOPPED: &str = "stopped here";

    pub fn may_stop() {
        STEPS.with(|s| match s.get() {
            Some(0) => std::panic::panic_any(STOPPED),
            n => s.set(n.map(|n| n - 1)),
        });
    }

    /// Starts an export and stops it after so many steps. Whether it was done
    /// before.
    fn begin_and_stop(dir: &Path, key: &str, steps: u32) -> bool {
        STEPS.with(|s| s.set(Some(steps)));
        let done = std::panic::catch_unwind(|| Shelf::open(dir).begin(false, |_| key.into()).unwrap());
        STEPS.with(|s| s.set(None));
        match done {
            Ok(()) => true,
            Err(e) if e.downcast_ref() == Some(&STOPPED) => false,
            Err(e) => std::panic::resume_unwind(e),
        }
    }

    /// A part that was whole may be made once more (by a worker that takes
    /// over another's), and the export stop in the middle of that. The whole
    /// one stays then, unless the film has changed, it can't be read to its
    /// end, or there is less of it: more frames alone don't win. Wherever the
    /// next export stops while it chooses, neither is lost.
    #[test]
    fn a_whole_part_is_not_lost_to_the_start_of_another() {
        let dir = std::env::temp_dir().join(format!("ultrafast-again-{}", std::process::id()));
        let fine = |_: &Path| {};
        // As long and as old as it was, and 512 bytes of it are others (or
        // one is: where a packet starts, the first of a unit or the last).
        let change = |f: &Path, from: usize, to: usize| {
            let was = f.metadata().unwrap().modified().unwrap();
            let mut bytes = std::fs::read(f).unwrap();
            bytes[from..to].fill(0);
            std::fs::write(f, bytes).unwrap();
            let f = std::fs::File::options().write(true).open(f).unwrap();
            f.set_modified(was).unwrap();
        };
        let len = |f: &Path| f.metadata().unwrap().len() as usize;
        let hole = |f: &Path| change(f, len(f) / 2, len(f) / 2 + 512);
        let start = |f: &Path| change(f, 2 * 188, 2 * 188 + 1);
        let end = |f: &Path| change(f, len(f) - 188, len(f) - 187);
        type Damage<'a> = &'a dyn Fn(&Path);
        // How many frames the whole one has, how many it should have, its key;
        // what happens to it; the units of the one begun again, and its key.
        // Then which of them is used, and its frames.
        let cases: [(&str, u64, u64, &str, Damage, u64, &str, u8, u64); 13] = [
            ("as it was", 60, 60, "k", &fine, 40, "k", 1, 60),
            ("all but its last frame made again", 60, 60, "k", &fine, 60, "k", 1, 60),
            ("nothing made again", 60, 60, "k", &fine, 1, "k", 1, 60),
            ("made again for another film", 60, 60, "k", &fine, 40, "old", 1, 60),
            ("of another film", 60, 60, "old", &fine, 40, "k", 2, 39),
            ("a hole in it", 60, 60, "k", &hole, 40, "k", 2, 39),
            ("damaged at its start", 60, 60, "k", &start, 40, "k", 2, 39),
            ("damaged at its end", 60, 60, "k", &end, 40, "k", 2, 39),
            ("shorter than the list says", 45, 60, "k", &fine, 40, "k", 2, 39),
            ("longer than the list says", 60, 45, "k", &fine, 40, "k", 2, 39),
            ("there is less of it", 30, 30, "k", &fine, 40, "k", 2, 39),
            ("there is as much of it", 39, 39, "k", &fine, 40, "k", 1, 39),
            ("of another film, and less of it", 30, 30, "old", &fine, 40, "k", 2, 39),
        ];
        for (what, whole, listed, key, damage, again, again_key, used, frames) in cases {
            let name = "part0000100.ts";
            let leave = || {
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                let mut s = Shelf::open(&dir);
                s.begin(false, |_| String::new()).unwrap();
                // Beside it: a part with its name, one that is yet to get it,
                // and one that was being made.
                written(&dir, "part0000000.ts", 60, 3);
                s.put("part0000000.ts", 0..60, "k".into()).unwrap();
                named(&dir, "part0000000.ts");
                written(&dir, "part0000060.ts", 40, 4);
                s.put("part0000060.ts", 60..100, "k".into()).unwrap();
                written(&dir, "part0000300.ts", 10, 5);
                s.start("part0000300", 300..400, "k".into()).unwrap();
                written(&dir, name, whole, 1);
                s.put(name, 100..100 + listed, key.into()).unwrap();
                named(&dir, name);
                damage(&dir.join(name));
                s.start("part0000100", 100..160, again_key.into()).unwrap();
                written(&dir, name, again, 2);
                s.save(Duration::ZERO).unwrap();
            };
            let mut steps = 0;
            loop {
                leave();
                let done = begin_and_stop(&dir, "k", steps);
                let told = format!("{what}, stopped after {steps} steps");
                let now = gone_on(&dir, "k");
                assert_eq!(now, [0..60, 60..100, 100..100 + frames, 300..309], "{told}");
                let bytes = std::fs::read(dir.join(name)).unwrap();
                let has = |byte: u8| bytes.windows(99).any(|w| w == [byte; 99]);
                assert!(has(used) && !has(3 - used), "{told}");
                if done {
                    break;
                }
                steps += 1;
            }
            // (A part gets its name that was on the list; the list is begun,
            // is there, and takes its place; the part at 300 gets its name,
            // and the one begun again does or is taken away.)
            assert_eq!(steps, 6, "{what}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A list that can't be read, or is of parts that are gone, is none.
    #[test]
    fn a_list_alone_is_nothing() {
        let dir = std::env::temp_dir().join(format!("ultrafast-nolist-{}", std::process::id()));
        for list in [None, Some(""), Some("{\"parts\": {\"part0"), Some("[]")] {
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut s = Shelf::open(&dir);
            s.begin(false, |_| String::new()).unwrap();
            written(&dir, "part0.ts", 60, 2);
            s.put("part0.ts", 0..60, "k".into()).unwrap();
            let before = std::fs::read(dir.join(Shelf::LIST)).unwrap();
            drop(s);
            match list {
                // Half a new one beside it, as a machine that stops may leave.
                None => {
                    std::fs::write(dir.join("parts.json.new"), &before[..before.len() / 2]).unwrap();
                    assert_eq!(gone_on(&dir, "k"), vec![0..60]);
                    continue;
                }
                Some(text) => std::fs::write(dir.join(Shelf::LIST), text).unwrap(),
            }
            assert!(gone_on(&dir, "k").is_empty(), "{list:?}");
            assert!(files(&dir).is_empty());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// However quickly parts are made, the list waits for the disk now and
    /// then; what took long to make is on it at once.
    #[test]
    fn the_list_is_written_now_and_then() {
        let dir = std::env::temp_dir().join(format!("ultrafast-list-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = Shelf::open(&dir);
        s.begin(false, |_| String::new()).unwrap();
        let make = |s: &mut Shelf, n: u64, took: Duration| {
            let (name, frames) = (format!("part{n}.ts"), n * 100..n * 100 + 100);
            s.start(&format!("part{n}"), frames.clone(), "k".into()).unwrap();
            let since = Instant::now().checked_sub(took).unwrap();
            s.started.insert(format!("part{n}"), since);
            std::fs::write(dir.join(unnamed(&name)), "frames").unwrap();
            s.put(&name, frames, "k".into()).unwrap();
            named(&dir, &name);
        };
        // (Just written: as if for an hour.)
        s.written = Instant::now().checked_add(Duration::from_secs(3600));
        let listed = || Shelf::open(&dir).frames();
        for n in 0..3 {
            make(&mut s, n, Duration::ZERO);
        }
        assert_eq!((s.frames(), listed()), (300, 0));
        s.save(Shelf::HOLD).unwrap();
        assert_eq!(listed(), 0);
        s.save(Duration::ZERO).unwrap();
        assert_eq!(listed(), 300);
        s.written = Instant::now().checked_add(Duration::from_secs(3600));
        make(&mut s, 3, Duration::ZERO);
        assert_eq!(listed(), 300);
        make(&mut s, 4, Shelf::HOLD);
        assert_eq!(listed(), 500);
        // Or when it was written long enough ago.
        make(&mut s, 5, Duration::ZERO);
        assert_eq!(listed(), 500);
        s.written = Instant::now().checked_sub(Shelf::HOLD);
        s.save(Shelf::HOLD).unwrap();
        assert_eq!(listed(), 600);
        let _ = std::fs::remove_dir_all(&dir);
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
            std::fs::write(dir.join(unnamed(name)), "frames").unwrap();
            s.put(name, frames, "k".into()).unwrap();
            named(&dir, name);
        }
        // One cut short since, one with another key.
        std::fs::write(dir.join("part0.mp4"), "fr").unwrap();
        let s = Shelf::open(&dir);
        let usable = |key: &dyn Fn(&Range<u64>) -> String, span: Range<u64>| s.usable(&span, |_, _| true, key);
        assert_eq!(usable(&|_| "k".into(), 0..300), [100..160, 160..200]);
        assert_eq!(
            usable(&|f| if f.start == 100 { "other".into() } else { "k".into() }, 0..300),
            [160..200]
        );
        assert_eq!(usable(&|_| "k".into(), 120..300), [160..200]);
        assert_eq!(
            s.usable(&(0..300), |_, name| name == "part100.mp4", |_| "k".into()),
            [100..160]
        );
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
        assert_eq!(
            Shelf::open(&dir).usable(&(0..300), |_, _| true, |_| "k".into()).len(),
            1
        );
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
