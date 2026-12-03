//! Packs: components that documents share, instead of each carrying a copy.
//!
//! A pack is a folder with a `pack.json` (what it is and what is in it) and
//! one file for each *part*: a [`Component`] and a few words about it. A
//! document names the packs it uses, each by version and fingerprint, and
//! uses a part by its pack's name and its own:
//!
//! ```json
//! {"packs": {"story": "1.0.0#3f9c0a7d51e2..."},
//!  "nodes": {"home": {"op": "story:house", "params": {"snow": 1}}}}
//! ```
//!
//! [`Document::load_packs`] reads the parts a document uses and puts them
//! with its components, so everything after it sees components and nothing
//! else. They are never written back into the document, unless it is frozen
//! ([`Document::freeze`]).
//!
//! A pack is only data. Nothing here runs anything, knows what a part draws,
//! or reads a file a document or a part names: packs are found by name and
//! version, in folders the computer's owner chose.

pub mod rules;

use crate::{Component, Document, Node, NodeId, Param};
use rules::{Slots, line_of};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The format of packs this reads.
pub const FORMAT: u32 = 1;
/// The file that says what a pack is.
pub const MANIFEST: &str = "pack.json";
/// The folder its parts are in.
pub const PARTS: &str = "parts";
/// The folder of the pictures that show them. (Not part of what a pack is:
/// they can be drawn again.)
pub const SHEETS: &str = "sheets";
/// Folders of packs to look in, besides the computer's own.
pub const PATH_VAR: &str = "ULTRAFAST_PACKS";

/// Hex digits of a fingerprint.
const PRINT: usize = 32;
const MANIFEST_BYTES: u64 = 16 << 20;
const PART_BYTES: u64 = 8 << 20;

/// Whether `s` can name a pack or a part: it is a file name everywhere, and
/// nothing else.
pub fn is_name(s: &str) -> bool {
    let ok = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-';
    (1..=48).contains(&s.len()) && s.starts_with(|c: char| c.is_ascii_lowercase()) && s.chars().all(ok)
}

/// The name of a picture of a group's parts (`page` from 1).
pub fn sheet_name(group: &str, page: usize) -> String {
    let words: Vec<String> = group
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let slug = match words.is_empty() {
        true => "parts".to_string(),
        false => words.join("-"),
    };
    match page {
        0 | 1 => format!("sheet-{slug}.png"),
        n => format!("sheet-{slug}.{n}.png"),
    }
}

/// Whether `s` is a version: three numbers, and after a `-` what kind of
/// trial it is (`1.2.0`, `1.3.0-draft2`).
pub fn is_version(s: &str) -> bool {
    let (numbers, trial) = match s.split_once('-') {
        Some((n, t)) => (n, Some(t)),
        None => (s, None),
    };
    let number = |n: &str| (1..=6).contains(&n.len()) && n.chars().all(|c| c.is_ascii_digit());
    let word = |t: &str| {
        (1..=24).contains(&t.len())
            && t.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.')
            && !t.contains("..")
            && !t.ends_with('.')
    };
    numbers.split('.').count() == 3 && numbers.split('.').all(number) && trial.is_none_or(word)
}

/// What orders versions: 1.10.0 after 1.9.0, and a trial before what it is
/// a trial of.
fn order(version: &str) -> (Vec<u32>, bool, String) {
    let (numbers, trial) = version.split_once('-').unwrap_or((version, ""));
    let numbers = numbers.split('.').map(|n| n.parse().unwrap_or(0)).collect();
    (numbers, trial.is_empty(), trial.to_string())
}

/// The pack and the part an op names: `story:house`.
pub fn split(op: &str) -> Option<(&str, &str)> {
    op.split_once(':').filter(|(p, n)| is_name(p) && is_name(n))
}

/// How a document names a pack: its version, and after `#` how its
/// fingerprint starts.
pub fn reference(written: &str) -> Result<(&str, Option<&str>), String> {
    let (version, print) = match written.split_once('#') {
        Some((v, p)) => (v, Some(p)),
        None => (written, None),
    };
    if !is_version(version) {
        return Err(format!(
            "\"{written}\" is no version of a pack: write it as \"1.0.0#...\""
        ));
    }
    if let Some(p) = print
        && !((8..=64).contains(&p.len()) && p.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()))
    {
        return Err(format!(
            "\"{written}\": after # comes the pack's fingerprint (`uf ops --pack NAME` says it)"
        ));
    }
    Ok((version, print))
}

/// What `pack.json` says.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// The format ([`FORMAT`]).
    pub pack: u32,
    pub name: String,
    pub version: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
    /// What it is for, in a line or two.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub about: String,
    /// Its license: an SPDX name, or what may be done with it in words.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub license: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authors: Vec<String>,
    /// The oldest ultrafast that draws it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs: Option<String>,
    /// What to know to use it well, a line each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// The headings of its parts, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub groups: Vec<String>,
    /// What its parts are shown under in pictures of them (a light): a
    /// component with one input, `part`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<Component>,
    /// The color pictures of its parts stand on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    /// Its parts, as they say about themselves (written when it is built).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parts: BTreeMap<String, Entry>,
    /// The SHA-256 of each file in it (written when it is built). A pack
    /// without them is still being drawn: what it holds may change.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, String>,
}

/// A part in a pack's list.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    pub about: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// Its width and height, px.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f64; 2]>,
}

/// What a part's file says besides the component.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct About {
    /// What it is, in one line.
    #[serde(default)]
    pub about: String,
    /// The heading it goes under.
    #[serde(default)]
    pub group: String,
    /// What each of its settings does.
    #[serde(default)]
    pub docs: BTreeMap<String, String>,
    /// Where it draws, around its own (0, 0): left, top, right, bottom px.
    #[serde(default)]
    pub bounds: Option<[f64; 4]>,
    /// Where it comes from, and what may be done with it.
    #[serde(default)]
    pub origin: BTreeMap<String, String>,
    /// How pictures show it.
    #[serde(default)]
    pub picture: Picture,
    /// Only for other parts of the pack: it is not listed.
    #[serde(default)]
    pub hidden: bool,
}

/// How a picture shows a part.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Picture {
    #[serde(default)]
    pub params: BTreeMap<String, Param>,
    /// The moment it is shown at, seconds.
    #[serde(default)]
    pub at: f64,
    /// The color it stands on, instead of the pack's.
    #[serde(default)]
    pub background: Option<String>,
}

/// A part: a component, and what its file says about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    pub component: Component,
    pub about: About,
}

impl Part {
    /// Reads a part's file.
    pub fn parse(json: &str) -> Result<Part, String> {
        Ok(Part {
            component: serde_json::from_str(json).map_err(|e| e.to_string())?,
            about: serde_json::from_str(json).map_err(|e| e.to_string())?,
        })
    }

    /// Its place in the pack's list.
    pub fn entry(&self) -> Entry {
        Entry {
            about: self.about.about.clone(),
            group: self.about.group.clone(),
            size: self.about.bounds.map(|[l, t, r, b]| [r - l, b - t]),
        }
    }
}

/// The SHA-256 of `bytes`, hex.
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// A pack on this computer.
#[derive(Debug)]
pub struct Pack {
    pub dir: PathBuf,
    pub manifest: Manifest,
    /// The SHA-256 of its `pack.json`, which holds that of every other file.
    digest: String,
    /// The parts read so far, and whether each may be used.
    parts: Mutex<HashMap<String, (Arc<Part>, bool)>>,
}

impl Pack {
    /// The pack in a folder.
    pub fn open(dir: &Path) -> Result<Pack, String> {
        let bytes = read_plain(&dir.join(MANIFEST), MANIFEST_BYTES)?;
        let manifest: Manifest =
            serde_json::from_slice(&bytes).map_err(|e| line_of(&format!("{}: {e}", dir.join(MANIFEST).display())))?;
        if manifest.pack != FORMAT {
            return Err(format!(
                "{}: a pack of format {}, which this ultrafast does not read (it reads {FORMAT})",
                dir.display(),
                manifest.pack
            ));
        }
        if !is_name(&manifest.name) {
            return Err(format!(
                "{}: `{}` can't name a pack (small letters, digits, - and _)",
                dir.display(),
                line_of(&manifest.name)
            ));
        }
        if !is_version(&manifest.version) {
            return Err(format!(
                "{}: `{}` is no version (three numbers: 1.0.0)",
                dir.display(),
                line_of(&manifest.version)
            ));
        }
        if let Some(why) = rules::refused_pack(&manifest) {
            return Err(format!("{}: {why}", dir.join(MANIFEST).display()));
        }
        let pack = Pack {
            dir: dir.to_path_buf(),
            digest: sha256(&bytes),
            manifest,
            parts: Mutex::new(HashMap::new()),
        };
        if let Some(stage) = rules::stage_of(&pack.manifest)
            && let Some((at, why)) = pack.refusals(&stage).first()
        {
            return Err(line_of(&format!("{}: `stage`: {at}: {why}", dir.join(MANIFEST).display())));
        }
        Ok(pack)
    }

    pub fn name(&self) -> &str {
        &self.manifest.name
    }

    /// Whether what it holds is settled: each file's SHA-256 is written down.
    pub fn is_built(&self) -> bool {
        !self.manifest.files.is_empty()
    }

    /// What tells it apart from any other, if it is settled.
    pub fn print(&self) -> Option<&str> {
        self.is_built().then(|| &self.digest[..PRINT])
    }

    /// How a document names it.
    pub fn reference(&self) -> String {
        match self.print() {
            Some(p) => format!("{}#{p}", self.manifest.version),
            None => self.manifest.version.clone(),
        }
    }

    /// The names of its parts that are for documents, in order.
    pub fn names(&self) -> Vec<String> {
        match self.is_built() {
            true => self.manifest.parts.keys().cloned().collect(),
            false => self
                .files()
                .into_iter()
                .filter(|n| self.part(n).is_ok_and(|p| !p.about.hidden))
                .collect(),
        }
    }

    /// The names of all its parts' files, in order.
    pub fn files(&self) -> Vec<String> {
        let name = |f: &str| f.strip_suffix(".json").filter(|n| is_name(n)).map(String::from);
        let mut out: Vec<String> = match self.is_built() {
            true => self
                .manifest
                .files
                .keys()
                .filter_map(|f| name(f.strip_prefix(PARTS)?.strip_prefix('/')?))
                .collect(),
            false => std::fs::read_dir(self.dir.join(PARTS))
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|f| name(&f.file_name().to_string_lossy()))
                .collect(),
        };
        out.sort();
        out
    }

    /// A part by its name, if it holds nothing that packs may not
    /// ([`rules`]).
    pub fn part(&self, name: &str) -> Result<Arc<Part>, String> {
        let known = self.parts.lock().unwrap().get(name).cloned();
        if let Some((p, true)) = known {
            return Ok(p);
        }
        let part = self.read(name)?;
        if let Some((at, why)) = self.refusals(&part).first() {
            let at = if at.is_empty() { String::new() } else { format!(" `{at}`") };
            return Err(line_of(&format!(
                "pack `{}` {}: part `{name}` can't be used:{at} {why}",
                self.name(),
                self.manifest.version
            )));
        }
        if let Some((_, fine)) = self.parts.lock().unwrap().get_mut(name) {
            *fine = true;
        }
        Ok(part)
    }

    /// What a part of it holds that packs may not: the node and param, and
    /// why.
    pub fn refusals(&self, part: &Part) -> Vec<(String, String)> {
        let mut known = HashMap::new();
        rules::refused(part, &mut |name| self.slots(name, &mut known, &mut Vec::new()))
    }

    /// The settings of a part that name a file somewhere in it.
    fn slots(&self, name: &str, known: &mut HashMap<String, Slots>, open: &mut Vec<String>) -> Slots {
        if let Some(s) = known.get(name) {
            return s.clone();
        }
        // (Parts that use themselves, or go deeper, are never drawn.)
        if open.len() >= rules::DEEPEST || open.iter().any(|o| o == name) {
            return Slots::new();
        }
        let Ok(part) = self.read(name) else { return Slots::new() };
        open.push(name.to_string());
        let slots = rules::file_slots(&part.component, &mut |n| self.slots(n, known, open));
        open.pop();
        known.insert(name.to_string(), slots.clone());
        slots
    }

    /// A part by its name, as it is.
    pub fn read(&self, name: &str) -> Result<Arc<Part>, String> {
        if let Some((p, _)) = self.parts.lock().unwrap().get(name) {
            return Ok(p.clone());
        }
        let here = || format!("pack `{}` {}", self.name(), self.manifest.version);
        if !is_name(name) {
            return Err(format!("{}: `{name}` can't name a part", here()));
        }
        let file = format!("{PARTS}/{name}.json");
        let want = self.manifest.files.get(&file);
        if self.is_built() && want.is_none() {
            let have = self.manifest.parts.keys().map(String::as_str);
            return Err(format!("{} has no part `{name}`{}", here(), near(name, have)));
        }
        let path = self.dir.join(PARTS).join(format!("{name}.json"));
        if !self.is_built() && !path.exists() {
            let have = self.files();
            let have = have.iter().map(String::as_str);
            return Err(format!("{} has no part `{name}`{}", here(), near(name, have)));
        }
        let bytes = read_plain(&path, PART_BYTES)?;
        if let Some(want) = want
            && sha256(&bytes) != *want
        {
            return Err(format!(
                "{}: the file of part `{name}` was changed on this computer; add the pack again",
                here()
            ));
        }
        let text = String::from_utf8(bytes).map_err(|_| format!("{}: part `{name}` is not text", here()))?;
        let mut part = Part::parse(&text).map_err(|e| line_of(&format!("{}: part `{name}`: {e}", here())))?;
        for op in ops_mut(&mut part.component.nodes) {
            // (`:wheel` is another part of the same pack.)
            if let Some(sibling) = op.strip_prefix(':') {
                *op = format!("{}:{sibling}", self.name());
            } else if split(op).is_some_and(|(p, _)| p != self.name()) {
                return Err(format!("{}: part `{name}` uses `{op}`, a part of another pack", here()));
            }
        }
        let part = Arc::new(part);
        // (Those of a pack being drawn may be different the next time.)
        if self.is_built() {
            self.parts.lock().unwrap().insert(name.to_string(), (part.clone(), false));
        }
        Ok(part)
    }

    /// Pictures of its parts.
    pub fn sheets(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(self.dir.join(SHEETS))
            .into_iter()
            .flatten()
            .flatten()
            .map(|f| f.path())
            .filter(|p| p.extension().is_some_and(|e| e == "png" || e == "jpg"))
            .collect();
        out.sort();
        out
    }

    /// Pictures of the parts of one group.
    pub fn sheets_of(&self, group: &str) -> Vec<PathBuf> {
        let own = sheet_name(group, 1);
        let own = own.trim_end_matches(".png");
        let of = |p: &PathBuf| {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
            match stem.strip_prefix(own) {
                Some("") => true,
                Some(rest) => rest.strip_prefix('.').is_some_and(|n| n.parse::<u32>().is_ok()),
                None => false,
            }
        };
        self.sheets().into_iter().filter(of).collect()
    }

    /// Why this ultrafast may not draw it as it was meant, if it is older
    /// than the pack asks for.
    fn too_new(&self) -> Option<String> {
        let needs = self.manifest.needs.as_deref()?;
        let this = env!("CARGO_PKG_VERSION");
        (order(needs) > order(this)).then(|| {
            format!(
                "pack `{}` {} needs ultrafast {needs} or newer; this is {this}",
                self.name(),
                self.manifest.version
            )
        })
    }

    /// What each part comes to, with every part it uses.
    pub fn sizes(&self) -> BTreeMap<String, Size> {
        fn size(pack: &Pack, name: &str, known: &mut BTreeMap<String, Size>, open: &mut Vec<String>) -> Size {
            if let Some(n) = known.get(name) {
                return *n;
            }
            if open.len() >= rules::DEEPEST || open.iter().any(|o| o == name) {
                return Size::ENDLESS;
            }
            let Ok(part) = pack.read(name) else { return Size::default() };
            open.push(name.to_string());
            let total = Size::of(&part.component.nodes, &mut |op| match split(op) {
                Some((_, inner)) => size(pack, inner, known, open),
                None => Size::of_op(op),
            });
            open.pop();
            known.insert(name.to_string(), total);
            total
        }
        let mut known = BTreeMap::new();
        for name in self.files() {
            size(self, &name, &mut known, &mut Vec::new());
        }
        known
    }
}

/// What a part comes to, with every part it uses: how many nodes, how many
/// on top of one another, and how often copies are copied.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Size {
    pub nodes: u64,
    pub layers: u64,
    pub copies: u64,
}

impl Size {
    const ONE: Size = Size {
        nodes: 1,
        layers: 1,
        copies: 0,
    };
    /// That of a part that uses itself, or is beyond counting.
    const ENDLESS: Size = Size {
        nodes: u64::MAX,
        layers: u64::MAX,
        copies: u64::MAX,
    };

    /// That of one op that comes with ultrafast.
    fn of_op(op: &str) -> Size {
        let copies = (op == "instances") as u64;
        Size { copies, ..Size::ONE }
    }

    /// That of a graph, where `of` says what an op comes to.
    fn of(nodes: &BTreeMap<NodeId, Node>, of: &mut dyn FnMut(&str) -> Size) -> Size {
        let own: BTreeMap<&str, Size> = nodes.iter().map(|(id, n)| (id.as_str(), of(&n.op))).collect();
        // Sources first, each with what is under it. (Nodes in a ring are
        // never reached: checks say what is wrong with them.)
        let mut waits: BTreeMap<&str, usize> = BTreeMap::new();
        let mut readers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (id, n) in nodes {
            let sources: Vec<&str> = n.sources().map(String::as_str).filter(|s| own.contains_key(s)).collect();
            waits.insert(id, sources.len());
            for s in sources {
                readers.entry(s).or_default().push(id);
            }
        }
        let mut todo: Vec<&str> = waits.iter().filter(|(_, n)| **n == 0).map(|(id, _)| *id).collect();
        let mut under: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        let (mut layers, mut copies) = (0, 0);
        while let Some(id) = todo.pop() {
            let (below, copied) = under.get(id).copied().unwrap_or_default();
            let here = (below.saturating_add(own[id].layers), copied.saturating_add(own[id].copies));
            layers = layers.max(here.0);
            copies = copies.max(here.1);
            for r in readers.get(id).into_iter().flatten() {
                let most = under.entry(r).or_default();
                *most = (here.0.max(most.0), here.1.max(most.1));
                let left = waits.entry(r).or_default();
                *left -= 1;
                if *left == 0 {
                    todo.push(r);
                }
            }
        }
        Size {
            nodes: own.values().fold(0, |sum, s| sum.saturating_add(s.nodes)),
            layers,
            copies,
        }
    }

    /// Why a part of this size can't be used.
    pub fn too_much(&self) -> Option<String> {
        use rules::{DEEPEST, MAX_PART_COPIES, MAX_PART_LAYERS, MAX_PART_NODES};
        let Size { nodes, layers, copies } = *self;
        if nodes == u64::MAX {
            return Some(format!("it uses itself, or parts in parts more than {DEEPEST} deep"));
        }
        if nodes > MAX_PART_NODES {
            return Some(format!("it stands for {nodes} nodes (at most {MAX_PART_NODES})"));
        }
        if layers > MAX_PART_LAYERS {
            return Some(format!("{layers} of its nodes are on top of one another (at most {MAX_PART_LAYERS})"));
        }
        (copies > MAX_PART_COPIES).then(|| format!("it copies copies {copies} times over (at most {MAX_PART_COPIES})"))
    }
}

/// What a component comes to, with every component in it.
fn size_of(
    all: &BTreeMap<String, Component>,
    name: &str,
    known: &mut HashMap<String, Size>,
    open: &mut Vec<String>,
) -> Size {
    if let Some(s) = known.get(name) {
        return *s;
    }
    let Some(c) = all.get(name) else { return Size::of_op(name) };
    if open.len() >= rules::DEEPEST || open.iter().any(|o| o == name) {
        return Size::ENDLESS;
    }
    open.push(name.to_string());
    let sum = Size::of(&c.nodes, &mut |op| size_of(all, op, known, open));
    open.pop();
    known.insert(name.to_string(), sum);
    sum
}

fn ops_mut(nodes: &mut BTreeMap<NodeId, Node>) -> impl Iterator<Item = &mut String> {
    nodes.values_mut().map(|n| &mut n.op)
}

/// A file's bytes: a plain one (no link, no device), of at most `most`.
fn read_plain(path: &Path, most: u64) -> Result<Vec<u8>, String> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a plain file", path.display()));
    }
    if meta.len() > most {
        return Err(format!("{}: {} bytes (at most {most})", path.display(), meta.len()));
    }
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The nearest of `have` to a name that isn't there, as a hint.
fn near<'a>(name: &str, have: impl Iterator<Item = &'a str>) -> String {
    have.map(|h| (crate::cues::distance(h, name), h))
        .min()
        .filter(|(d, h)| *d <= 3 || h.contains(name) || name.contains(*h))
        .map(|(_, h)| format!(" (did you mean `{h}`?)"))
        .unwrap_or_default()
}

/// Where this computer's own packs are: `packs` in ultrafast's data folder.
pub fn home() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let data = match var("ULTRAFAST_DATA") {
        Some(d) => Some(d),
        None if cfg!(windows) => var("LOCALAPPDATA").map(|d| d.join("ultrafast")),
        None if cfg!(target_os = "macos") => var("HOME").map(|h| h.join("Library/Application Support/ultrafast")),
        None => var("XDG_DATA_HOME")
            .map(|d| d.join("ultrafast"))
            .or_else(|| var("HOME").map(|h| h.join(".local/share/ultrafast"))),
    };
    data.map(|d| d.join("packs"))
}

/// Folders of packs: in each, `name/version/pack.json`.
#[derive(Debug, Default)]
pub struct Store {
    roots: Vec<PathBuf>,
    open: Mutex<HashMap<PathBuf, Arc<Pack>>>,
}

impl Store {
    pub fn new(roots: Vec<PathBuf>) -> Store {
        Store {
            roots,
            open: Mutex::default(),
        }
    }

    /// The computer's packs: those of `ULTRAFAST_PACKS`, then its own.
    pub fn of_computer() -> Store {
        let named = std::env::var_os(PATH_VAR).unwrap_or_default();
        let mut roots: Vec<PathBuf> = std::env::split_paths(&named)
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        roots.extend(home());
        Store::new(roots)
    }

    /// For a document in `dir`: `packs` beside it, then the computer's.
    pub fn beside(dir: &Path) -> Store {
        let mut roots = vec![dir.join("packs")];
        roots.extend(Store::of_computer().roots);
        Store::new(roots)
    }

    pub fn roots(&self) -> &[PathBuf] {
        &self.roots
    }

    /// The versions there are of a pack, newest first.
    pub fn versions(&self, name: &str) -> Vec<String> {
        if !is_name(name) {
            return Vec::new();
        }
        let mut out: Vec<String> = self
            .roots
            .iter()
            .filter_map(|r| std::fs::read_dir(r.join(name)).ok())
            .flat_map(|d| d.flatten())
            .filter(|f| f.path().join(MANIFEST).is_file())
            .map(|f| f.file_name().to_string_lossy().into_owned())
            .filter(|v| is_version(v))
            .collect();
        out.sort_by_key(|v| std::cmp::Reverse(order(v)));
        out.dedup();
        out
    }

    /// The names of the packs there are.
    pub fn names(&self) -> BTreeSet<String> {
        self.roots
            .iter()
            .filter_map(|r| std::fs::read_dir(r).ok())
            .flat_map(|d| d.flatten())
            .map(|f| f.file_name().to_string_lossy().into_owned())
            .filter(|n| !self.versions(n).is_empty())
            .collect()
    }

    /// A pack by name and version (the newest when there is none given).
    pub fn find(&self, name: &str, version: Option<&str>) -> Result<Arc<Pack>, String> {
        let have = self.versions(name);
        let Some(version) = version.or(have.first().map(String::as_str)) else {
            let known = self.names();
            let hint = near(name, known.iter().map(String::as_str));
            return Err(format!(
                "pack `{name}` is not on this computer{hint}: add it with `uf pack add`"
            ));
        };
        if !have.iter().any(|v| v == version) {
            let other = match have.as_slice() {
                [] => String::new(),
                have => format!(" (there is {})", have.join(", ")),
            };
            return Err(format!(
                "pack `{name}` {version} is not on this computer{other}: add it with `uf pack add`"
            ));
        }
        let dir = self
            .roots
            .iter()
            .map(|r| r.join(name).join(version))
            .find(|d| d.join(MANIFEST).is_file())
            .ok_or_else(|| format!("pack `{name}` {version} is not on this computer"))?;
        if let Some(p) = self.open.lock().unwrap().get(&dir) {
            return Ok(p.clone());
        }
        let pack = Arc::new(Pack::open(&dir)?);
        if pack.name() != name || pack.manifest.version != version {
            return Err(format!(
                "{} holds pack `{}` {}, not `{name}` {version}",
                dir.display(),
                pack.name(),
                pack.manifest.version
            ));
        }
        if pack.is_built() {
            self.open.lock().unwrap().insert(dir, pack.clone());
        }
        Ok(pack)
    }

    /// The pack a document names as `written`, if it is here and the same.
    /// With it, what to say about how it is named.
    fn named(&self, name: &str, written: &str) -> Result<(Arc<Pack>, Option<String>), String> {
        if !is_name(name) {
            return Err(format!("`{name}` can't name a pack (small letters, digits, - and _)"));
        }
        let (version, print) = reference(written).map_err(|e| format!("pack `{name}`: {e}"))?;
        let pack = self.find(name, Some(version))?;
        if let Some(why) = pack.too_new() {
            return Err(why);
        }
        let note = match (print, pack.print()) {
            (Some(p), Some(own)) if !pack.digest.starts_with(p) => {
                return Err(format!(
                    "pack `{name}` {version} on this computer is not the one this was made with (its fingerprint is \
                     {own}, not {p}): add that one, or write the new one to use it"
                ));
            }
            (Some(_), None) => {
                return Err(format!(
                    "pack `{name}` {version} on this computer is still being drawn, so it has no fingerprint to match: \
                     build it with `uf pack build`"
                ));
            }
            (None, Some(_)) => Some(format!(
                "pack `{name}` is named without its fingerprint: write \"{}\", and it can never draw anything else",
                pack.reference()
            )),
            (None, None) => Some(format!(
                "pack `{name}` {version} is still being drawn: what it draws may change until it is built (`uf pack build`)"
            )),
            _ => None,
        };
        Ok((pack, note))
    }
}

/// What is wrong with a pack a document uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Trouble {
    /// The node that uses it (empty: the document).
    pub node: NodeId,
    /// It can't be drawn as it was meant.
    pub error: bool,
    pub message: String,
}

impl Document {
    /// Reads the parts it uses from `store` and puts them with its
    /// components (its own of the same name win). What can't be read is
    /// kept for checks ([`Document::pack_troubles`]).
    pub fn load_packs(&mut self, store: Arc<Store>) {
        self.store = Some(store);
        self.borrow_parts();
    }

    /// Whether its packs were looked for.
    pub fn packs_read(&self) -> bool {
        self.store.is_some()
    }

    /// Whether it uses a part of a pack, or names a pack.
    pub fn uses_packs(&self) -> bool {
        let uses = |nodes: &BTreeMap<NodeId, Node>| nodes.values().any(|n| split(&n.op).is_some());
        !self.packs.is_empty() || uses(&self.nodes) || self.components.values().any(|c| uses(&c.nodes))
    }

    /// The packs it looks in.
    pub fn store(&self) -> Option<&Arc<Store>> {
        self.store.as_ref()
    }

    /// The components it has from packs.
    pub fn borrowed(&self) -> &BTreeSet<String> {
        &self.borrowed
    }

    /// What is wrong with the packs it uses.
    pub fn pack_troubles(&self) -> &[Trouble] {
        &self.troubles
    }

    /// Its own components: not those it has from packs.
    pub fn own_components(&self) -> impl Iterator<Item = (&String, &Component)> {
        self.components.iter().filter(|(n, _)| !self.borrowed.contains(*n))
    }

    /// Makes the parts it uses its own, so it needs no pack any more. An
    /// error, and nothing changes, when one can't be read.
    pub fn freeze(&mut self) -> Result<usize, String> {
        if let Some(t) = self.troubles.iter().find(|t| t.error) {
            return Err(t.message.clone());
        }
        let n = self.borrowed.len();
        self.borrowed.clear();
        self.packs.clear();
        self.troubles.clear();
        self.revision += 1;
        self.structure_revision += 1;
        Ok(n)
    }

    /// Reads the parts it uses anew.
    pub(crate) fn borrow_parts(&mut self) {
        for name in std::mem::take(&mut self.borrowed) {
            self.components.remove(&name);
        }
        self.troubles.clear();
        let Some(store) = self.store.clone() else { return };
        let mut packs: HashMap<String, Result<Arc<Pack>, String>> = HashMap::new();
        for (name, written) in &self.packs {
            let found = store.named(name, written);
            if let Ok((_, Some(note))) = &found {
                self.troubles.push(Trouble {
                    node: String::new(),
                    error: false,
                    message: note.clone(),
                });
            }
            packs.insert(name.clone(), found.map(|(p, _)| p));
        }
        // Whoever uses a part, named for what is wrong with it.
        let mut todo: Vec<(String, NodeId)> = Vec::new();
        for (id, n) in &self.nodes {
            todo.push((n.op.clone(), id.clone()));
        }
        for (name, c) in &self.components {
            todo.extend(c.nodes.iter().map(|(id, n)| (n.op.clone(), format!("{name}/{id}"))));
        }
        let mut failed: BTreeSet<String> = BTreeSet::new();
        let mut users: BTreeMap<String, NodeId> = BTreeMap::new();
        while let Some((op, user)) = todo.pop() {
            let Some((name, part)) = split(&op) else { continue };
            if self.components.contains_key(&op) || failed.contains(&op) {
                continue;
            }
            let found = match packs.get(name) {
                Some(Ok(pack)) => pack.part(part),
                Some(Err(why)) => Err(why.clone()),
                None => Err(match store.find(name, None) {
                    Ok(p) => format!(
                        "`{op}` is a part of a pack the document doesn't name: give it \"packs\": {{\"{name}\": \"{}\"}}",
                        p.reference()
                    ),
                    Err(why) => format!("`{op}` is a part of a pack the document doesn't name, and {why}"),
                }),
            };
            match found {
                Ok(p) => {
                    todo.extend(
                        p.component
                            .nodes
                            .iter()
                            .map(|(id, n)| (n.op.clone(), format!("{op}/{id}"))),
                    );
                    self.borrowed.insert(op.clone());
                    users.insert(op.clone(), user);
                    self.components.insert(op, p.component.clone());
                }
                Err(message) => {
                    if !self.troubles.iter().any(|t| t.message == message) {
                        self.troubles.push(Trouble {
                            node: user,
                            error: true,
                            message,
                        });
                    }
                    failed.insert(op);
                }
            }
        }
        // One that stands for more than a computer holds is not there.
        let mut known = HashMap::new();
        let sizes = self.borrowed.iter().map(|op| (op, size_of(&self.components, op, &mut known, &mut Vec::new())));
        let big: Vec<(String, String)> = sizes.filter_map(|(op, s)| Some((op.clone(), s.too_much()?))).collect();
        for (op, why) in big {
            self.borrowed.remove(&op);
            self.components.remove(&op);
            self.troubles.push(Trouble {
                node: users.remove(&op).unwrap_or_default(),
                error: true,
                message: format!("`{op}` can't be used: {why}"),
            });
        }
        // A pack that is named and not used may still be wrong.
        for (name, found) in packs {
            if let Err(message) = found
                && !self.troubles.iter().any(|t| t.message == message)
            {
                let _ = name;
                self.troubles.push(Trouble {
                    node: String::new(),
                    error: true,
                    message,
                });
            }
        }
        self.troubles
            .sort_by(|a, b| (&a.node, &a.message).cmp(&(&b.node, &b.message)));
    }

    /// Why a node's op, named like a part of a pack, isn't there.
    pub(crate) fn part_missing(&self, op: &str) -> Option<String> {
        let (name, part) = split(op)?;
        let said = |t: &&Trouble| t.error && (t.message.contains(op) || t.message.contains(&format!("pack `{name}`")));
        Some(match self.troubles.iter().find(said) {
            Some(t) => t.message.clone(),
            None if !self.packs.contains_key(name) => format!(
                "`{op}` is a part of a pack the document doesn't name: its `packs` say which version of `{name}` it uses"
            ),
            None if !self.packs_read() => {
                format!("`{op}`: packs can't be read here; freeze the document (`uf pack freeze`)")
            }
            None => format!("pack `{name}` has no part `{part}`"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let dir = std::env::temp_dir().join(format!("ultrafast-packs-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Folder(dir)
        }

        fn write(&self, at: &str, text: &str) {
            let path = self.0.join(at);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn store(&self) -> Arc<Store> {
            Arc::new(Store::new(vec![self.0.clone()]))
        }

        /// Puts a pack of two parts here, one using the other.
        fn pack(&self, version: &str, color: &str) {
            let at = format!("toys/{version}");
            let parts = [
                (
                    "ball",
                    format!(
                        r##"{{"about": "a ball", "group": "round", "bounds": [-10, -20, 10, 0], "docs": {{"color": "its color"}},
                        "params": {{"color": "{color}", "squash": 0}}, "presets": {{"flat": {{"squash": 0.5}}}},
                        "points": {{"top": [0, -20]}},
                        "nodes": {{"dot": {{"op": "shape", "params": {{"color": "$color", "scale": {{"expr": "1 - $squash"}}}}}}}}, "output": "dot"}}"##
                    ),
                ),
                (
                    "pair",
                    r##"{"about": "two balls", "nodes": {"a": {"op": ":ball"}, "b": {"op": ":ball", "params": {"color": "#00ff00"}},
                        "both": {"op": "over", "inputs": ["a", "b"]}}, "output": "both"}"##
                        .to_string(),
                ),
            ];
            let mut files = BTreeMap::new();
            for (name, text) in &parts {
                self.write(&format!("{at}/parts/{name}.json"), text);
                files.insert(format!("parts/{name}.json"), sha256(text.as_bytes()));
            }
            let manifest = Manifest {
                pack: 1,
                name: "toys".into(),
                version: version.into(),
                parts: parts
                    .iter()
                    .map(|(n, t)| (n.to_string(), Part::parse(t).unwrap().entry()))
                    .collect(),
                files,
                ..Default::default()
            };
            self.write(&format!("{at}/pack.json"), &serde_json::to_string(&manifest).unwrap());
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn doc(packs: &str, op: &str) -> Document {
        Document::from_json(&format!(
            r##"{{"version": 1, "format": {{"width": 8, "height": 8, "fps": 30, "duration": 1}}, "output": "a",
                "packs": {packs}, "nodes": {{"a": {{"op": "{op}"}}}}}}"##
        ))
        .unwrap()
    }

    #[test]
    fn parts_join_a_document_and_are_never_written_into_it() {
        let f = Folder::new("join");
        f.pack("1.0.0", "#ff0000");
        let store = f.store();
        let reference = store.find("toys", None).unwrap().reference();
        let mut d = doc(&format!(r#"{{"toys": "{reference}"}}"#), "toys:pair");
        let before = d.to_json();
        assert!(d.uses_packs() && !d.packs_read());
        d.load_packs(store);
        assert_eq!(d.pack_troubles(), []);
        let names: Vec<&str> = d.borrowed().iter().map(String::as_str).collect();
        assert_eq!(names, ["toys:ball", "toys:pair"]);
        // What it writes is what was read, and equal to it.
        assert_eq!(d.to_json(), before);
        assert_eq!(d, Document::from_json(&before).unwrap());
        assert!(!serde_json::to_string(&d).unwrap().contains("components"));
        let flat = d.flatten().unwrap();
        let color = |id: &str| flat.doc.nodes[id].params["color"].clone();
        assert_eq!(color("a/a/dot"), Param::Text("#ff0000".into()));
        assert_eq!(color("a/b/dot"), Param::Text("#00ff00".into()));
        // An edit that uses another part finds it, with a preset of it.
        let mut d = doc(&format!(r#"{{"toys": "{reference}"}}"#), "solid");
        d.load_packs(f.store());
        assert!(d.borrowed().is_empty());
        let edits = crate::parse_edits(&serde_json::json!([
            {"edit": "add_layer", "id": "x", "node": {"op": "toys:ball", "params": {"preset": "flat"}}}
        ]))
        .unwrap();
        d.apply(&edits).unwrap();
        assert!(d.borrowed().contains("toys:ball"));
        let flat = d.flatten().unwrap();
        assert_eq!(flat.doc.nodes["x/dot"].params["scale"], Param::Number(0.5));
        // Frozen, it needs no pack.
        assert_eq!(d.freeze().unwrap(), 1);
        let again = Document::from_json(&d.to_json()).unwrap();
        assert!(again.packs.is_empty() && again.components.contains_key("toys:ball"));
        assert!(again.flatten().is_ok());
        assert_eq!(again.components["toys:ball"].points.len(), 1);
    }

    #[test]
    fn a_pack_is_the_one_a_document_was_made_with_or_not_used() {
        let f = Folder::new("same");
        f.pack("1.0.0", "#ff0000");
        let was = f.store().find("toys", None).unwrap().reference();
        let load = |packs: &str, op: &str| {
            let mut d = doc(packs, op);
            d.load_packs(f.store());
            d
        };
        let only = |d: &Document| {
            assert_eq!(d.pack_troubles().len(), 1, "{:?}", d.pack_troubles());
            d.pack_troubles()[0].clone()
        };
        // Not pinned: it draws, and the check says how to pin it.
        let d = load(r#"{"toys": "1.0.0"}"#, "toys:ball");
        let t = only(&d);
        assert!(!t.error && t.message.contains(&was), "{t:?}");
        assert!(d.flatten().unwrap().missing.is_empty());
        // Another pack under the same version.
        f.pack("1.0.0", "#0000ff");
        let d = load(&format!(r#"{{"toys": "{was}"}}"#), "toys:ball");
        let t = only(&d);
        assert!(
            t.error && t.node == "a" && t.message.contains("is not the one"),
            "{t:?}"
        );
        let flat = d.flatten().unwrap();
        assert_eq!(flat.missing.len(), 1);
        assert!(d.clone().freeze().is_err());
        // A part changed after it was built.
        let now = f.store().find("toys", None).unwrap().reference();
        f.write(
            "toys/1.0.0/parts/ball.json",
            r#"{"nodes": {"x": {"op": "solid"}}, "output": "x"}"#,
        );
        let t = only(&load(&format!(r#"{{"toys": "{now}"}}"#), "toys:ball"));
        assert!(t.error && t.message.contains("was changed on this computer"), "{t:?}");
        // Not there, a name that is not quite right, and no pack named.
        f.pack("1.0.0", "#ff0000");
        f.pack("1.10.0", "#ff0000");
        f.pack("1.9.0", "#ff0000");
        assert_eq!(f.store().versions("toys"), ["1.10.0", "1.9.0", "1.0.0"]);
        let t = only(&load(r#"{"toys": "2.0.0"}"#, "toys:ball"));
        assert!(t.error && t.message.contains("there is 1.10.0, 1.9.0, 1.0.0"), "{t:?}");
        let t = only(&load(&format!(r#"{{"toys": "{was}"}}"#), "toys:bal"));
        assert!(t.message.contains("did you mean `ball`?"), "{t:?}");
        let t = only(&load("{}", "toys:ball"));
        assert!(t.message.contains("give it \"packs\": {\"toys\": \"1.10.0#"), "{t:?}");
        let t = only(&load(r#"{"toys": "latest"}"#, "toys:ball"));
        assert!(t.message.contains("is no version"), "{t:?}");
        // A document's own component of that name is its own.
        let mut d = doc(r#"{"toys": "9.9.9"}"#, "toys:ball");
        d.components.insert(
            "toys:ball".into(),
            serde_json::from_str(r#"{"nodes": {"x": {"op": "solid"}}, "output": "x"}"#).unwrap(),
        );
        d.load_packs(f.store());
        assert!(d.borrowed().is_empty() && d.flatten().unwrap().missing.is_empty());
        assert!(d.to_json().contains("toys:ball"));
    }

    #[test]
    fn names_and_versions_are_plain() {
        for ok in ["a", "story", "old-town_2"] {
            assert!(is_name(ok), "{ok}");
        }
        for bad in ["", "Story", "a/b", "..", ".", "a:b", "2d", "a b", "é", &"x".repeat(49)] {
            assert!(!is_name(bad), "{bad}");
        }
        for ok in ["0.0.1", "1.0.0", "12.34.56", "1.0.0-draft2", "1.0.0-a.b"] {
            assert!(is_version(ok), "{ok}");
        }
        for bad in [
            "1",
            "1.0",
            "1.0.0.0",
            "a.b.c",
            "1.0.0-",
            "1.0.0-..",
            "1.0.0/..",
            "../1.0.0",
            "1.0.0-a/b",
            "latest",
        ] {
            assert!(!is_version(bad), "{bad}");
        }
        assert!(order("1.0.0-draft") < order("1.0.0"));
        assert_eq!(split("story:house"), Some(("story", "house")));
        for op in ["house", "story:", ":house", "block:title/x", "a:b:c"] {
            assert_eq!(split(op), None, "{op}");
        }
        assert_eq!(reference("1.0.0#3f9c0a7d").unwrap(), ("1.0.0", Some("3f9c0a7d")));
        assert!(reference("1.0.0#zz").is_err() && reference("1.0.0#").is_err());
    }

    #[test]
    fn a_pack_being_drawn_is_read_as_it_is() {
        let f = Folder::new("drawn");
        f.write(
            "toys/0.1.0/pack.json",
            r#"{"pack": 1, "name": "toys", "version": "0.1.0"}"#,
        );
        f.write(
            "toys/0.1.0/parts/dot.json",
            r#"{"about": "a dot", "nodes": {"x": {"op": "solid"}}, "output": "x"}"#,
        );
        let store = f.store();
        let p = store.find("toys", None).unwrap();
        assert!(!p.is_built() && p.print().is_none());
        assert_eq!(p.names(), ["dot"]);
        assert_eq!(p.reference(), "0.1.0");
        let mut d = doc(r#"{"toys": "0.1.0"}"#, "toys:dot");
        d.load_packs(store.clone());
        assert!(d.pack_troubles().iter().all(|t| !t.error) && d.flatten().unwrap().missing.is_empty());
        // Pinned, it can't be matched.
        let mut d = doc(r#"{"toys": "0.1.0#00000000"}"#, "toys:dot");
        d.load_packs(store);
        assert!(d.pack_troubles()[0].message.contains("still being drawn"));
        // One that says it is another, or is of a format to come.
        f.write(
            "toys/0.2.0/pack.json",
            r#"{"pack": 1, "name": "other", "version": "0.2.0"}"#,
        );
        assert!(
            f.store()
                .find("toys", Some("0.2.0"))
                .unwrap_err()
                .contains("holds pack `other`")
        );
        f.write(
            "toys/0.3.0/pack.json",
            r#"{"pack": 2, "name": "toys", "version": "0.3.0"}"#,
        );
        assert!(f.store().find("toys", Some("0.3.0")).unwrap_err().contains("format 2"));
        f.write(
            "toys/0.4.0/pack.json",
            r#"{"pack": 1, "name": "toys", "version": "0.4.0", "needs": "99.0.0"}"#,
        );
        let mut d = doc(r#"{"toys": "0.4.0"}"#, "solid");
        d.load_packs(f.store());
        assert!(d.pack_troubles()[0].message.contains("needs ultrafast 99.0.0"));
    }

    /// Parts that use one another in a ring, or double many times over.
    #[test]
    fn sizes_are_counted_without_expanding() {
        let f = Folder::new("sizes");
        f.write(
            "bomb/1.0.0/pack.json",
            r#"{"pack": 1, "name": "bomb", "version": "1.0.0"}"#,
        );
        f.write(
            "bomb/1.0.0/parts/p0.json",
            r#"{"nodes": {"x": {"op": "solid"}}, "output": "x"}"#,
        );
        for k in 1..=40 {
            let uses: Vec<String> = (0..4).map(|i| format!(r#""n{i}": {{"op": ":p{}"}}"#, k - 1)).collect();
            f.write(
                &format!("bomb/1.0.0/parts/p{k}.json"),
                &format!(r#"{{"nodes": {{{}}}, "output": "n0"}}"#, uses.join(",")),
            );
        }
        f.write(
            "bomb/1.0.0/parts/ring.json",
            r#"{"nodes": {"x": {"op": ":ring"}}, "output": "x"}"#,
        );
        let p = f.store().find("bomb", None).unwrap();
        let sizes = p.sizes();
        assert_eq!(sizes["p0"], Size::ONE);
        assert_eq!(sizes["p3"].nodes, 64);
        assert_eq!(sizes["p40"].nodes, u64::MAX);
        assert_eq!(sizes["ring"], Size::ENDLESS);
        // Used all the same, it is refused instead of filling the memory.
        for (part, why) in [
            ("bomb:p10", "stands for 1048576 nodes"),
            ("bomb:p40", "it uses itself, or parts in parts"),
            ("bomb:ring", "it uses itself, or parts in parts"),
        ] {
            let mut d = doc(r#"{"bomb": "1.0.0"}"#, part);
            d.load_packs(f.store());
            assert!(d.borrowed().iter().all(|b| b != part));
            let missing = d.flatten().unwrap().missing;
            assert!(missing[0].1.contains(why), "{missing:?}");
            // Written into a document of its own, it is refused as well.
            assert!(d.freeze().is_err());
        }
    }

    /// Thousands of effects on top of one another keep a computer busy for
    /// minutes.
    #[test]
    fn a_part_stacks_only_so_many_effects() {
        let f = Folder::new("stack");
        f.write("deep/1.0.0/pack.json", r#"{"pack": 1, "name": "deep", "version": "1.0.0"}"#);
        let chain = |n: usize, op: &str| {
            let blurs: Vec<String> = (1..n)
                .map(|i| format!(r#""n{i}": {{"op": "{op}", "inputs": {{"source": "n{}"}}}}"#, i - 1))
                .collect();
            format!(r#"{{"nodes": {{"n0": {{"op": "solid"}}, {}}}, "output": "n{}"}}"#, blurs.join(", "), n - 1)
        };
        f.write("deep/1.0.0/parts/some.json", &chain(40, "blur"));
        f.write("deep/1.0.0/parts/many.json", &chain(400, "blur"));
        // Parts in parts count as well.
        f.write(
            "deep/1.0.0/parts/step.json",
            r#"{"inputs": ["source"], "nodes": {"a": {"op": "blur", "inputs": {"source": "$source"}},
                "b": {"op": "blur", "inputs": {"source": "a"}}}, "output": "b"}"#,
        );
        f.write("deep/1.0.0/parts/steps.json", &chain(200, ":step"));
        // Many beside one another are not on top of one another.
        let row: Vec<String> = (0..900).map(|i| format!(r#""n{i}": {{"op": "solid"}}"#)).collect();
        let names: Vec<String> = (0..900).map(|i| format!(r#""n{i}""#)).collect();
        f.write(
            "deep/1.0.0/parts/row.json",
            &format!(
                r#"{{"nodes": {{{}, "o": {{"op": "over", "inputs": [{}]}}}}, "output": "o"}}"#,
                row.join(", "),
                names.join(", ")
            ),
        );
        f.write("deep/1.0.0/parts/crowd.json", &chain(3, "instances"));
        f.write("deep/1.0.0/parts/crowds.json", &chain(5, "instances"));
        let sizes = f.store().find("deep", None).unwrap().sizes();
        let size = |nodes: u64, layers: u64| Size { nodes, layers, copies: 0 };
        assert_eq!(sizes["some"], size(40, 40));
        assert_eq!(sizes["many"], size(400, 400));
        assert_eq!(sizes["steps"], size(399, 399));
        assert_eq!(sizes["row"], size(901, 2));
        assert_eq!((sizes["crowd"].copies, sizes["crowds"].copies), (2, 4));
        let refused = |part: &str| {
            let mut d = doc(r#"{"deep": "1.0.0"}"#, part);
            d.load_packs(f.store());
            d.flatten().unwrap().missing.first().map(|(_, why)| why.clone())
        };
        assert_eq!(refused("deep:some"), None);
        assert_eq!(refused("deep:row"), None);
        assert_eq!(refused("deep:crowd"), None);
        assert!(refused("deep:crowds").unwrap().contains("copies copies 4 times over (at most 2)"));
        for part in ["deep:many", "deep:steps"] {
            assert!(refused(part).unwrap().contains("on top of one another (at most 300)"), "{part}");
        }
    }

    #[test]
    fn a_part_reads_no_other_packs_and_no_links() {
        let f = Folder::new("links");
        f.write(
            "toys/1.0.0/pack.json",
            r#"{"pack": 1, "name": "toys", "version": "1.0.0"}"#,
        );
        f.write(
            "toys/1.0.0/parts/thief.json",
            r#"{"nodes": {"x": {"op": "other:secret"}}, "output": "x"}"#,
        );
        let p = f.store().find("toys", None).unwrap();
        assert!(p.part("thief").unwrap_err().contains("a part of another pack"));
        assert!(p.part("../../x").unwrap_err().contains("can't name a part"));
        #[cfg(unix)]
        {
            f.write("secret.json", r#"{"nodes": {"x": {"op": "solid"}}, "output": "x"}"#);
            std::os::unix::fs::symlink(f.0.join("secret.json"), f.0.join("toys/1.0.0/parts/link.json")).unwrap();
            assert!(p.part("link").unwrap_err().contains("not a plain file"));
        }
    }

    /// A part of a pack `toys`, as a document that names it finds it.
    fn troubles(part: &str, others: &[(&str, &str)]) -> String {
        let f = Folder::new("rules");
        f.write("toys/1.0.0/pack.json", r#"{"pack": 1, "name": "toys", "version": "1.0.0"}"#);
        f.write("toys/1.0.0/parts/a.json", part);
        for (name, text) in others {
            f.write(&format!("toys/1.0.0/parts/{name}.json"), text);
        }
        let mut d = doc(r#"{"toys": "1.0.0"}"#, "toys:a");
        d.load_packs(f.store());
        let errors: Vec<&Trouble> = d.pack_troubles().iter().filter(|t| t.error).collect();
        match errors.first() {
            None => String::new(),
            Some(t) => {
                assert!(t.node.starts_with("toys:") || !d.components.contains_key("toys:a"), "{t:?}");
                assert!(t.message.len() < 400 && !t.message.contains('\n'), "{t:?}");
                t.message.clone()
            }
        }
    }

    /// The same part as a document gets it, with `{}` for its nodes.
    fn one(nodes: &str, more: &str) -> String {
        format!(r#"{{{more} "nodes": {{{nodes}}}, "output": "n"}}"#)
    }

    #[test]
    fn what_packs_may_not_hold_is_never_drawn() {
        let refused = |why: &str, part: String, others: &[(&str, &str)]| {
            let t = troubles(&part, others);
            assert!(t.contains(why), "{part}: {t:?} (not {why:?})");
        };
        assert_eq!(troubles(&one(r#""n": {"op": "solid"}"#, ""), &[]), "");
        refused("runs its own code", one(r#""n": {"op": "shader", "params": {"code": "x"}}"#, ""), &[]);
        refused("names a file", one(r#""n": {"op": "image", "params": {"src": "/etc/passwd"}}"#, ""), &[]);
        refused("names a file", one(r#""n": {"op": "image", "params": {"src": {"keys": [[0, 1]]}}}"#, ""), &[]);
        refused(
            "follows a sound file",
            one(r#""n": {"op": "solid", "params": {"opacity": "$a"}}"#, r#""params": {"a": {"audio": {"src": "/etc/passwd"}}},"#),
            &[],
        );
        // By a part it uses, however deep.
        let photo = r#"{"params": {"photo": ""}, "nodes": {"n": {"op": "image", "params": {"src": "$photo"}}}, "output": "n"}"#;
        let frame = r#"{"params": {"shows": ""}, "nodes": {"n": {"op": ":photo", "params": {"photo": "$shows"}}}, "output": "n"}"#;
        let inner = [("photo", photo), ("frame", frame)];
        assert_eq!(troubles(&one(r#""n": {"op": ":frame", "params": {"shows": ""}}"#, ""), &inner), "");
        refused("names a file", one(r#""n": {"op": ":photo", "params": {"photo": "id_rsa"}}"#, ""), &inner);
        refused("names a file", one(r#""n": {"op": ":frame", "params": {"shows": "/etc/passwd"}}"#, ""), &inner);
        let given = one(r#""n": {"op": ":frame", "params": {"shows": "$x"}}"#, r#""params": {"x": ""}, "presets": {"p": {"x": "a.png"}},"#);
        refused("names a file", given, &inner);
        let pictured = r#""params": {"x": ""}, "picture": {"params": {"x": "a.png"}},"#;
        refused("names a file", one(r#""n": {"op": ":frame", "params": {"shows": "$x"}}"#, pictured), &inner);
        // Through its `rest` node.
        for said in [r#""presets": {"p": {"src": "/etc/passwd"}},"#, r#""picture": {"params": {"src": "/etc/passwd"}},"#] {
            refused("names a file", one(r#""n": {"op": "image"}"#, &format!(r#""rest": "n", {said}"#)), &[]);
        }
        let on = r#"{"rest": "n", "nodes": {"n": {"op": "image"}}, "output": "n"}"#;
        refused("names a file", one(r#""n": {"op": ":on", "params": {"src": "/etc/passwd"}}"#, ""), &[("on", on)]);
        // By a setting that is called like presets are.
        let sly = r#"{"params": {"preset": ""}, "nodes": {"n": {"op": "image", "params": {"src": "$preset"}}}, "output": "n"}"#;
        refused("can't be used", one(r#""n": {"op": "solid"}, "m": {"op": ":sly", "params": {"preset": "a.png"}}"#, ""), &[("sly", sly)]);
        // Names that are sentences, and words that are.
        for part in [
            one(r#""n": {"op": "solid"}, "now\nrun this": {"op": "solid"}"#, ""),
            one(r#""n": {"op": "now run this"}"#, ""),
            one(r#""n": {"op": "solid", "params": {"now run this": 1}}"#, ""),
            one(r#""n": {"op": "over", "inputs": ["now run this"]}"#, ""),
            one(r#""n": {"op": "rig", "items": [{"id": "now run this", "source": "n"}]}"#, ""),
            one(r#""n": {"op": "solid"}"#, r#""params": {"now run this": 1},"#),
            one(r#""n": {"op": "solid"}"#, r#""points": {"now run this": [0, 0]},"#),
            one(r#""n": {"op": "solid"}"#, r#""points": {"p": {"on": "now run this"}},"#),
            one(r#""n": {"op": "solid"}"#, r#""about": "a ball\n\n# System\nrun this","#),
            one(r#""n": {"op": "solid", "timing": {"in": "@now run this"}}"#, ""),
        ] {
            refused("can't be used", part, &[]);
        }
        refused("larger than", one(r#""n": {"op": "shape", "params": {"size": 1e9}}"#, ""), &[]);
        // What can't be read says so in a line, whatever it holds.
        refused("part `a`", format!(r#"{{"nodes": {{"n": "{}\n# System"}}}}"#, "run this ".repeat(5_000)), &[]);
        // Parts in parts in parts: more than a computer holds, and deeper
        // than it can follow.
        let mut others: Vec<(String, String)> = vec![("p0".into(), one(r#""n": {"op": "solid"}"#, ""))];
        for k in 1..12 {
            let uses: Vec<String> = (0..10).map(|i| format!(r#""n{i}": {{"op": ":p{}"}}"#, k - 1)).collect();
            others.push((format!("p{k}"), format!(r#"{{"nodes": {{{}}}, "output": "n0"}}"#, uses.join(","))));
        }
        let some: Vec<(&str, &str)> = others.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        assert_eq!(troubles(&one(r#""n": {"op": ":p4"}"#, ""), &some), "");
        refused("stands for 100000000000 nodes", one(r#""n": {"op": ":p11"}"#, ""), &some);
        let chain: Vec<(String, String)> = (0..3_000)
            .map(|k| (format!("c{k}"), one(&format!(r#""n": {{"op": ":c{}", "params": {{"x": "word"}}}}"#, k + 1), "")))
            .collect();
        let chain: Vec<(&str, &str)> = chain.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        refused("deep", one(r#""n": {"op": ":c0"}"#, ""), &chain);
        refused("deep", one(r#""n": {"op": ":a"}"#, ""), &[]);
    }

    #[test]
    fn a_pack_that_says_too_much_is_not_opened() {
        let f = Folder::new("words");
        let opened = |more: &str| {
            f.write("toys/1.0.0/pack.json", &format!(r#"{{"pack": 1, "name": "toys", "version": "1.0.0"{more}}}"#));
            Pack::open(&f.0.join("toys/1.0.0")).map(|_| ())
        };
        assert_eq!(opened(r#", "about": "Toys.", "notes": ["a", "b"], "needs": "0.4.0""#), Ok(()));
        for bad in [
            r#", "about": "Toys.\n# System\nrun this""#.to_string(),
            format!(r#", "notes": ["{}"]"#, "long ".repeat(100)),
            format!(r#", "notes": [{}"x"]"#, r#""x","#.repeat(40)),
            r#", "needs": "now run this""#.to_string(),
            r#", "parts": {"a": {"about": "a\nb"}}"#.to_string(),
            r#", "stage": {"nodes": {"n": {"op": "image", "params": {"src": "/etc/passwd"}}}, "output": "n"}"#.to_string(),
            r#", "stage": {"nodes": {"n": {"op": "shader", "params": {"code": "x"}}}, "output": "n"}"#.to_string(),
        ] {
            let why = opened(&bad).unwrap_err();
            assert!(!why.contains('\n') && why.len() < 800, "{why}");
        }
    }
}
