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

pub mod allowed;
pub mod rules;
mod size;

use crate::{Component, Document, Node, NodeId, Param};
use rules::{Slots, line_of};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
pub use size::{MOST_IN_PART, Size};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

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
/// The most a film reads of parts, and a pack keeps of them in memory.
const READ_BYTES: u64 = 64 << 20;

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
        0 | 1 => format!("sheet-{slug}.jpg"),
        n => format!("sheet-{slug}.{n}.jpg"),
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
    /// What is in a group, a line each. The list of a large pack says that
    /// instead of the names of all its parts.
    #[serde(default, deserialize_with = "fit", skip_serializing_if = "BTreeMap::is_empty")]
    pub gists: BTreeMap<String, String>,
    /// What many of its parts have in common, said once, on a page of its own
    /// (`toys:people`) instead of on that of each part ([`About::kind`]).
    #[serde(default, deserialize_with = "fit", skip_serializing_if = "BTreeMap::is_empty")]
    pub kinds: BTreeMap<String, Kind>,
    /// Other words that parts are looked for by, and what they are called
    /// here, words or names of parts: `"cooker": "stove range gas_ring"`.
    #[serde(default, deserialize_with = "fit", skip_serializing_if = "BTreeMap::is_empty")]
    pub words: BTreeMap<String, String>,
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
    /// Names its parts had before, and what those are called now (written
    /// when it is built, from what the parts say: [`About::was`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub was: BTreeMap<String, String>,
    /// The SHA-256 of each file in it (written when it is built). A pack
    /// without them is still being drawn: what it holds may change.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub files: BTreeMap<String, String>,
}

/// What the parts of a kind have in common. The page of a part leaves out what
/// this says of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Kind {
    /// What they are, in one line.
    #[serde(default)]
    pub about: String,
    /// What to know to use them, a line each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// What their settings and inputs do, in the words of the parts: one that
    /// says something else of a setting says so on its own page.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub docs: BTreeMap<String, String>,
    /// What those settings are at first, in most of them.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Param>,
    /// Which of those are inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
    /// Presets and points that most of them have, and of figures their bones.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub presets: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bones: Vec<String>,
    /// Which of all these names its page doesn't list (`turn_neck` is the
    /// bone): the notes tell of them, or nobody needs to know.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quiet: Vec<String>,
}

/// Something that packs may have held for themselves before it had a meaning
/// here: what isn't fit is as if it weren't there. (`uf pack check` says so.)
fn fit<'de, D: serde::Deserializer<'de>, T: serde::de::DeserializeOwned + Default>(from: D) -> Result<T, D::Error> {
    let given = serde_json::Value::deserialize(from)?;
    Ok(serde_json::from_value(given).unwrap_or_default())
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
    /// Which of the pack's [`Kind`]s it is.
    #[serde(default, deserialize_with = "fit")]
    pub kind: String,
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
    /// Names it had before. Who uses it by one of them gets it, as long as
    /// no part has that name.
    #[serde(default)]
    pub was: Vec<String>,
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
    /// How long its file is.
    pub bytes: u64,
}

impl Part {
    /// Reads a part's file.
    pub fn parse(json: &str) -> Result<Part, String> {
        Ok(Part {
            component: serde_json::from_str(json).map_err(|e| e.to_string())?,
            about: serde_json::from_str(json).map_err(|e| e.to_string())?,
            bytes: json.len() as u64,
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
    /// What it says once of many parts that isn't fit to be read, and why:
    /// it is as if it weren't there.
    pub unfit: Vec<String>,
    /// The SHA-256 of its `pack.json`, which holds that of every other file.
    digest: String,
    /// The parts read so far.
    parts: Mutex<Read>,
    /// Of a pack that is still being drawn: the names its parts had before,
    /// and when that was looked up.
    was: Mutex<Option<(Instant, BTreeMap<String, String>)>>,
}

/// The parts of a pack that were read.
#[derive(Debug, Default)]
struct Read {
    parts: HashMap<String, Kept>,
    /// Another number whenever one of them was read again, different.
    turn: u64,
}

#[derive(Debug)]
struct Kept {
    part: Arc<Part>,
    /// The turn it was found fit to use in (what one may hold depends on
    /// those it uses).
    fine: Option<u64>,
    /// The file it was read from, in a pack that is still being drawn.
    file: Option<Stamp>,
}

/// What tells one state of a file from another.
type Stamp = (std::time::SystemTime, u64);

fn stamp(path: &Path) -> Option<Stamp> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

impl Pack {
    /// The pack in a folder.
    pub fn open(dir: &Path) -> Result<Pack, String> {
        let bytes = read_plain(&dir.join(MANIFEST), MANIFEST_BYTES)?;
        let mut manifest: Manifest =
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
        let unfit = rules::leave_out_unfit(&mut manifest, &bytes);
        let pack = Pack {
            dir: dir.to_path_buf(),
            digest: sha256(&bytes),
            manifest,
            unfit,
            parts: Mutex::default(),
            was: Mutex::default(),
        };
        if let Some(stage) = rules::stage_of(&pack.manifest)
            && let Some((at, why)) = pack.refusals(&stage).first()
        {
            return Err(line_of(&format!(
                "{}: `stage`: {at}: {why}",
                dir.join(MANIFEST).display()
            )));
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
                .take(rules::MOST_PARTS + 1)
                .collect(),
        };
        out.sort();
        out
    }

    /// Whether it has a part of this name.
    fn has(&self, name: &str) -> bool {
        match self.is_built() {
            true => self.manifest.files.contains_key(&format!("{PARTS}/{name}.json")),
            false => is_name(name) && self.dir.join(PARTS).join(format!("{name}.json")).is_file(),
        }
    }

    /// What the part is called now that was called `name` before (it says so:
    /// [`About::was`]). None when a part has that name, or none had it.
    pub fn renamed(&self, name: &str) -> Option<String> {
        if !is_name(name) || self.has(name) {
            return None;
        }
        if self.is_built() {
            return self.manifest.was.get(name).filter(|now| self.has(now)).cloned();
        }
        // Still being drawn: each part's file says so itself, and may have
        // been written since.
        const FRESH: Duration = Duration::from_secs(2);
        let known = (self.was.lock().unwrap().as_ref()).map(|(at, was)| (at.elapsed() < FRESH, was.get(name).cloned()));
        let says_so = |now: &str| self.has(now) && self.read(now).is_ok_and(|p| p.about.was.iter().any(|w| w == name));
        match known {
            Some((_, Some(now))) if says_so(&now) => return Some(now),
            Some((true, None)) => return None,
            _ => {}
        }
        let was = self.once_called();
        let now = was.get(name).cloned();
        *self.was.lock().unwrap() = Some((Instant::now(), was));
        now
    }

    /// The names its parts had before, from their files: the first one, by
    /// its name, that says so has it.
    pub fn once_called(&self) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for part in self.files() {
            let Ok(bytes) = read_plain(&self.dir.join(PARTS).join(format!("{part}.json")), PART_BYTES) else {
                continue;
            };
            // (Few files say it: the others are not read in full.)
            let Some(text) = std::str::from_utf8(&bytes).ok().filter(|t| t.contains("\"was\"")) else {
                continue;
            };
            let Ok(about) = serde_json::from_str::<About>(text) else {
                continue;
            };
            for w in about.was {
                if is_name(&w) && !self.has(&w) {
                    out.entry(w).or_insert_with(|| part.clone());
                }
            }
        }
        out
    }

    /// The names of a part's settings, and of its presets, told without
    /// reading its drawing: for who looks for a word in every part.
    pub fn says(&self, name: &str) -> (Vec<String>, Vec<String>) {
        #[derive(Default, Deserialize)]
        struct Says {
            #[serde(default)]
            params: BTreeMap<String, serde::de::IgnoredAny>,
            #[serde(default)]
            presets: BTreeMap<String, serde::de::IgnoredAny>,
        }
        if !is_name(name) {
            return Default::default();
        }
        let file = self.dir.join(PARTS).join(format!("{name}.json"));
        let says: Says = read_plain(&file, PART_BYTES)
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        (says.params.into_keys().collect(), says.presets.into_keys().collect())
    }

    /// A part by its name, or one it had before, if it holds nothing that
    /// packs may not ([`rules`]).
    pub fn part(&self, name: &str) -> Result<Arc<Part>, String> {
        let fine = |kept: &Read| kept.parts.get(name).is_some_and(|k| k.fine == Some(kept.turn));
        let known = |kept: &Read| kept.parts.get(name).filter(|_| fine(kept)).map(|k| k.part.clone());
        if self.is_built()
            && let Some(p) = known(&self.parts.lock().unwrap())
        {
            return Ok(p);
        }
        if let Some(now) = self.renamed(name) {
            return self.part(&now);
        }
        let part = self.read(name)?;
        // (Read, in a pack being drawn, says whether it is still the same.)
        let turn = {
            let kept = self.parts.lock().unwrap();
            if fine(&kept) {
                return Ok(part);
            }
            kept.turn
        };
        if let Some((at, why)) = self.refusals(&part).first() {
            let at = if at.is_empty() {
                String::new()
            } else {
                format!(" `{at}`")
            };
            return Err(line_of(&format!(
                "pack `{}` {}: part `{name}` can't be used:{at} {why}",
                self.name(),
                self.manifest.version
            )));
        }
        if let Some(k) = self.parts.lock().unwrap().parts.get_mut(name) {
            k.fine = Some(turn);
        }
        Ok(part)
    }

    /// What a part of it holds that packs may not: the node and param, and
    /// why.
    pub fn refusals(&self, part: &Part) -> Vec<(String, String)> {
        // (What words another part takes isn't known when it isn't there:
        // that is what is wrong then.)
        let gone = |(id, n): (&String, &crate::Node)| {
            let (_, name) = split(&n.op).filter(|(p, _)| *p == self.name())?;
            Some((id.clone(), self.read(name).err()?))
        };
        let gone: Vec<(String, String)> = part.component.nodes.iter().filter_map(gone).collect();
        if !gone.is_empty() {
            return gone;
        }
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
            return Slots::default();
        }
        let Ok(part) = self.read(name) else {
            return Slots::default();
        };
        open.push(name.to_string());
        let slots = rules::slots(&part.component, &mut |n| self.slots(n, known, open));
        open.pop();
        known.insert(name.to_string(), slots.clone());
        slots
    }

    /// A part by its name (or one it had before), as it is.
    pub fn read(&self, name: &str) -> Result<Arc<Part>, String> {
        let path = self.dir.join(PARTS).join(format!("{name}.json"));
        // (Looked at before it is read: written again meanwhile, it is read
        // once more.)
        let state = if self.is_built() { None } else { stamp(&path) };
        if let Some(k) = self.parts.lock().unwrap().parts.get(name)
            && k.file == state
        {
            return Ok(k.part.clone());
        }
        let here = || format!("pack `{}` {}", self.name(), self.manifest.version);
        if !is_name(name) {
            return Err(format!("{}: `{name}` can't name a part", here()));
        }
        if let Some(now) = self.renamed(name) {
            return self.read(&now);
        }
        let file = format!("{PARTS}/{name}.json");
        let want = self.manifest.files.get(&file);
        if self.is_built() && want.is_none() {
            let have = self.manifest.parts.keys().map(String::as_str);
            return Err(format!("{} has no part `{name}`{}", here(), near(name, have)));
        }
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
        let mut kept = self.parts.lock().unwrap();
        let held = |r: &Read| r.parts.values().map(|k| k.part.bytes).sum::<u64>();
        let mut room = held(&kept) + part.bytes <= READ_BYTES;
        if !self.is_built() {
            if kept.parts.remove(name).is_some() {
                kept.turn += 1;
            }
            // (Somebody who looks through all of it is done with the first.)
            if !room {
                kept.parts.clear();
                room = true;
            }
        }
        if room {
            let k = Kept {
                part: part.clone(),
                fine: None,
                file: state,
            };
            kept.parts.insert(name.to_string(), k);
        }
        drop(kept);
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
        let own = own.trim_end_matches(".jpg");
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
            let Ok(part) = pack.read(name) else {
                return Size::default();
            };
            open.push(name.to_string());
            let total = Size::of(&part.component.nodes, &mut |op| {
                split(op).map(|(_, inner)| size(pack, inner, known, open))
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
    /// The packs that were used, and which `pack.json` each was read from.
    open: Mutex<HashMap<PathBuf, (Arc<Pack>, Option<Stamp>)>>,
    only: Option<Arc<Pack>>,
}

impl Store {
    pub fn new(roots: Vec<PathBuf>) -> Store {
        Store {
            roots,
            ..Store::default()
        }
    }

    /// This very pack, wherever it is, and no other.
    pub fn only(pack: Arc<Pack>) -> Store {
        Store {
            only: Some(pack),
            ..Store::default()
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
        if let Some(p) = &self.only {
            return match p.name() == name && version.is_none_or(|v| v == p.manifest.version) {
                true => Ok(p.clone()),
                false => Err(format!("pack `{name}` can't be used here: only `{}` is", p.name())),
            };
        }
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
        // (A pack that is still being drawn is the same one as long as its
        // manifest is: it looks at its parts' files itself.)
        let file = stamp(&dir.join(MANIFEST));
        if let Some((p, read)) = self.open.lock().unwrap().get(&dir)
            && (p.is_built() || *read == file)
        {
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
        self.open.lock().unwrap().insert(dir, (pack.clone(), file));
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

/// Held for as long as something uses packs: by every film that does, and by
/// whatever reads one. A program minds the computer's memory while it works
/// with them (see [`when_used`]); others run as they always have.
#[derive(Debug)]
pub struct InUse(());

impl InUse {
    pub fn begin() -> InUse {
        TURNS.change(|uses| {
            uses.count += 1;
            uses.rests = false;
        });
        InUse(())
    }
}

impl Drop for InUse {
    fn drop(&mut self) {
        TURNS.change(|uses| uses.count -= 1);
    }
}

/// Runs `told` with true before the program begins to work with packs, and
/// with false after it ended. (`told` must use no pack itself.)
pub fn when_used(told: fn(bool)) {
    let _ = TURNS.told.set(told);
}

/// Films that use packs only lie there from here on: the program works on
/// something else, or waits. (For a program that keeps several films: see
/// [`Document::work_on`].)
pub fn rest() {
    TURNS.change(|uses| uses.rests = true);
}

/// The number of this turn of work with packs, while there is one: the next
/// has another.
pub fn turn() -> Option<u64> {
    TURNS.now()
}

/// Runs `f` if the program works with packs in this same `turn` and, while
/// `f` runs, it does not end.
pub fn during(turn: u64, f: impl FnOnce()) {
    TURNS.during(turn, f);
}

static TURNS: Turns = Turns::new();

/// When a program works with packs.
struct Turns {
    uses: Mutex<Uses>,
    /// How often it began or ended: while it works, this is odd.
    times: AtomicU64,
    told: OnceLock<fn(bool)>,
}

struct Uses {
    /// How much uses packs.
    count: usize,
    /// It only lies there.
    rests: bool,
}

impl Turns {
    const fn new() -> Turns {
        Turns {
            uses: Mutex::new(Uses { count: 0, rests: false }),
            times: AtomicU64::new(0),
            told: OnceLock::new(),
        }
    }

    fn uses(&self) -> MutexGuard<'_, Uses> {
        self.uses.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn change(&self, to: impl FnOnce(&mut Uses)) {
        let mut uses = self.uses();
        to(&mut uses);
        let works = uses.count > 0 && !uses.rests;
        if works == self.now().is_some() {
            return;
        }
        let tell = |begins| {
            if let Some(told) = self.told.get() {
                told(begins);
            }
        };
        // (Whoever minds it is ready before it begins.)
        if works {
            tell(true);
        }
        self.times.fetch_add(1, Ordering::SeqCst);
        if !works {
            tell(false);
        }
    }

    fn now(&self) -> Option<u64> {
        Some(self.times.load(Ordering::SeqCst)).filter(|n| n % 2 == 1)
    }

    fn during(&self, turn: u64, f: impl FnOnce()) {
        let _uses = self.uses();
        if self.now() == Some(turn) {
            f();
        }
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

/// Adds what `nodes` say to `out`.
fn words_of(nodes: &BTreeMap<NodeId, Node>, out: &mut Vec<String>) {
    for n in nodes.values() {
        let items = n.items.iter().flat_map(|i| i.params.values());
        n.params.values().chain(items).for_each(|v| add_words(v, out));
    }
}

fn add_words(v: &Param, out: &mut Vec<String>) {
    v.each(&mut |v| {
        // (Longer ones are paths: no name is that long.)
        if let Param::Text(s) = v
            && s.len() <= 20_000
        {
            out.push(s.clone());
        }
    });
}

impl Component {
    /// Adds what it says to `out`.
    pub(crate) fn words(&self, out: &mut Vec<String>) {
        words_of(&self.nodes, out);
        let presets = self.presets.values().flatten().map(|(_, v)| v);
        self.params.values().chain(presets).for_each(|v| add_words(v, out));
    }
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

    /// Whether it is a film that uses packs, read and perhaps laid out (then
    /// its nodes don't say so any more).
    pub fn holds_packs(&self) -> bool {
        self.in_use.is_some()
    }

    /// The program works on this film from here on, whatever films it keeps
    /// besides: with packs if this one uses any.
    pub fn work_on(&self) {
        TURNS.change(|uses| uses.rests = self.in_use.is_none());
    }

    /// The packs it looks in.
    pub fn store(&self) -> Option<&Arc<Store>> {
        self.store.as_ref()
    }

    /// The components it has from packs.
    pub fn borrowed(&self) -> &BTreeSet<String> {
        &self.borrowed
    }

    /// All its components come from packs, whatever their names: nothing
    /// they say is what the film says itself.
    pub fn borrow_all(&mut self) {
        self.borrowed.extend(self.components.keys().cloned());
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
        self.in_use = None;
        self.revision += 1;
        self.structure_revision += 1;
        Ok(n)
    }

    /// The words the film says itself, apart from what packs say in it: None
    /// if it uses none. (Whatever reads a file or an address by its name can
    /// ask whether the film names it.)
    pub fn own_words(&self) -> Option<Vec<String>> {
        if self.borrowed.is_empty() {
            return None;
        }
        let mut out = self.left_words.clone();
        words_of(&self.nodes, &mut out);
        for (_, c) in self.own_components() {
            c.words(&mut out);
        }
        Some(out)
    }

    /// What it takes from packs, all in all.
    pub fn taken_from_packs(&self) -> Size {
        let mut known = HashMap::new();
        let counts = |name: &str| self.borrowed.contains(name);
        Size::of(&self.nodes, &mut |op| {
            let size = size::of_component(&self.components, op, &counts, &mut known, &mut Vec::new());
            Some(size.unwrap_or_default())
        })
    }

    /// Reads the parts it uses anew.
    pub(crate) fn borrow_parts(&mut self) {
        for name in std::mem::take(&mut self.borrowed) {
            self.components.remove(&name);
        }
        self.troubles.clear();
        let Some(store) = self.store.clone() else { return };
        // (A frozen film has its parts itself, by the names they had.)
        let own = &self.components;
        let wants = |nodes: &BTreeMap<NodeId, Node>| {
            nodes
                .values()
                .any(|n| split(&n.op).is_some() && !own.contains_key(&n.op))
        };
        if self.packs.is_empty() && !wants(&self.nodes) && !own.values().any(|c| wants(&c.nodes)) {
            self.in_use = None;
            return;
        }
        self.in_use.get_or_insert_with(|| Arc::new(InUse::begin()));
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
        let mut read = 0;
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
            let found = found.and_then(|p| {
                read += p.bytes;
                match read > READ_BYTES {
                    true => Err(format!(
                        "`{op}` can't be used: with it, the film reads more than {} MiB of parts",
                        READ_BYTES >> 20
                    )),
                    false => Ok(p),
                }
            });
            match found {
                Ok(p) => {
                    // (What the film says: how parts of a pack name others
                    // is the pack's affair.)
                    let own = user.split_once('/').is_none_or(|(c, _)| !self.borrowed.contains(c));
                    let now = packs.get(name).and_then(|p| p.as_ref().ok()?.renamed(part));
                    if let Some(now) = now.filter(|_| own) {
                        self.troubles.push(Trouble {
                            node: user.clone(),
                            error: false,
                            message: format!("`{op}` is called `{name}:{now}` now"),
                        });
                    }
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
        let mut size = |op: &str| size::of_component(&self.components, op, &|_| true, &mut known, &mut Vec::new());
        let big: Vec<(String, String)> = (self.borrowed.iter())
            .filter_map(|op| Some((op.clone(), size(op)?.too_much()?)))
            .collect();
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

    /// Work with packs begins and ends with the films it is work on, not
    /// with those that only lie there.
    #[test]
    fn work_with_packs_has_turns() {
        static TOLD: Mutex<Vec<bool>> = Mutex::new(Vec::new());
        let t = Turns::new();
        t.told.set(|begins| TOLD.lock().unwrap().push(begins)).unwrap();
        let told = || std::mem::take(&mut *TOLD.lock().unwrap());
        let (more, fewer) = (
            |u: &mut Uses| (u.count, u.rests) = (u.count + 1, false),
            |u: &mut Uses| u.count -= 1,
        );
        let rests = |r| move |u: &mut Uses| u.rests = r;
        assert_eq!(t.now(), None);
        // One film, then a second beside it: one turn.
        t.change(more);
        let first = t.now().unwrap();
        t.change(more);
        assert_eq!((t.now(), told()), (Some(first), vec![true]));
        // They lie there while something else is worked on.
        t.change(rests(true));
        assert_eq!((t.now(), told()), (None, vec![false]));
        t.during(first, || panic!("that turn is over"));
        // Closing one of them begins nothing; work on the other does.
        t.change(fewer);
        assert_eq!((t.now(), told()), (None, vec![]));
        t.change(rests(false));
        let second = t.now().unwrap();
        assert!(second != first && told() == [true]);
        let mut ran = false;
        t.during(first, || panic!("that turn is over"));
        t.during(second, || ran = true);
        assert!(ran);
        // The last one closed ends it; another opened begins anew.
        t.change(fewer);
        assert_eq!((t.now(), told()), (None, vec![false]));
        t.change(rests(false));
        assert_eq!((t.now(), told()), (None, vec![]));
        t.change(more);
        assert!(t.now().is_some() && told() == [true]);
    }

    /// A film goes on working when its pack calls a part something else.
    #[test]
    fn a_part_is_found_by_a_name_it_had_before() {
        let f = Folder::new("renamed");
        let ball = |was: &str| {
            format!(r##"{{"about": "a ball", "was": {was}, "nodes": {{"s": {{"op": "solid"}}}}, "output": "s"}}"##)
        };
        let pair = r##"{"about": "two", "nodes": {"a": {"op": ":orb"}}, "output": "a"}"##;
        let manifest = |more: &str| format!(r#"{{"pack": 1, "name": "toys", "version": "2.0.0"{more}}}"#);
        f.write("toys/2.0.0/parts/ball.json", &ball(r#"["orb", "pair", "Not a name"]"#));
        f.write("toys/2.0.0/parts/pair.json", pair);
        f.write("toys/2.0.0/pack.json", &manifest(""));
        let read = |op: &str| {
            let mut d = doc(r#"{"toys": "2.0.0"}"#, op);
            d.load_packs(f.store());
            d
        };
        let says = |d: &Document| {
            let own = d
                .pack_troubles()
                .iter()
                .filter(|t| !t.message.contains("still being drawn") && !t.message.contains("fingerprint"));
            own.map(|t| (t.node.clone(), t.error, t.message.clone()))
                .collect::<Vec<_>>()
        };
        let checks = |what: &str| {
            // By its old name it is what it is now, and the film is told.
            let d = read("toys:orb");
            assert_eq!(
                d.components["toys:orb"],
                read("toys:ball").components["toys:ball"],
                "{what}"
            );
            let now = "`toys:orb` is called `toys:ball` now".to_string();
            assert_eq!(says(&d), [("a".to_string(), false, now)], "{what}");
            // A part of that name is that part, and what parts call each
            // other is not the film's affair.
            let d = read("toys:pair");
            assert_eq!(d.components["toys:pair"].nodes["a"].op, "toys:orb", "{what}");
            assert!(d.components.contains_key("toys:orb"), "{what}");
            assert_eq!(says(&d), [], "{what}");
            assert!(says(&read("toys:cube"))[0].1, "{what}");
        };
        checks("being drawn");
        // Written anew while it is open, it is known by what it says now.
        let store = f.store();
        let pack = store.find("toys", None).unwrap();
        assert_eq!(pack.renamed("orb").as_deref(), Some("ball"));
        f.write("toys/2.0.0/parts/ball.json", &ball(r#"["globe"]"#));
        assert_eq!(pack.renamed("orb"), None);
        assert_eq!(pack.renamed("globe").as_deref(), Some("ball"));
        // Built, its list says so.
        f.write("toys/2.0.0/parts/ball.json", &ball(r#"["orb", "pair"]"#));
        let text = |n: &str| std::fs::read(f.0.join(format!("toys/2.0.0/parts/{n}.json"))).unwrap();
        let files = ["ball", "pair"].map(|n| format!(r#""parts/{n}.json": "{}""#, sha256(&text(n))));
        let was = serde_json::to_string(&pack.once_called()).unwrap();
        assert_eq!(was, r#"{"orb":"ball"}"#);
        f.write(
            "toys/2.0.0/pack.json",
            &manifest(&format!(r#", "was": {was}, "files": {{{}}}"#, files.join(", "))),
        );
        checks("built");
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
        assert!(d.holds_packs() && d.flatten().unwrap().doc.holds_packs() && turn().is_some());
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
        let mut d = doc("{}", "solid");
        d.load_packs(f.store());
        assert!(!d.holds_packs() && !d.flatten().unwrap().doc.holds_packs());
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
        // Another version of its file uses none: as edits, it is a film without.
        let mut other = doc(&format!(r#"{{"toys": "{reference}"}}"#), "toys:pair");
        other.load_packs(f.store());
        let without = doc("{}", "solid");
        for (to, with) in [(&without, false), (&d, true), (&without, false)] {
            other.apply(&other.diff(to)).unwrap();
            assert!(other == *to && other.holds_packs() == with && other.components.is_empty() != with);
        }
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
        assert_eq!(sizes["p0"].nodes, 1);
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
        f.write(
            "deep/1.0.0/pack.json",
            r#"{"pack": 1, "name": "deep", "version": "1.0.0"}"#,
        );
        let chain = |n: usize, op: &str| {
            let blurs: Vec<String> = (1..n)
                .map(|i| format!(r#""n{i}": {{"op": "{op}", "inputs": {{"source": "n{}"}}}}"#, i - 1))
                .collect();
            format!(
                r#"{{"nodes": {{"n0": {{"op": "solid"}}, {}}}, "output": "n{}"}}"#,
                blurs.join(", "),
                n - 1
            )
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
        let row: Vec<String> = (0..900)
            .map(|i| format!(r#""n{i}": {{"op": "path", "params": {{"d": "M0 0h9"}}}}"#))
            .collect();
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
        let size = |part: &str| (sizes[part].nodes, sizes[part].layers);
        assert_eq!(size("some"), (40, 40));
        assert_eq!(size("many"), (400, 400));
        assert_eq!(size("steps"), (399, 399));
        assert_eq!(size("row"), (901, 2));
        assert_eq!((sizes["crowd"].copies, sizes["crowds"].copies), (2, 4));
        let refused = |part: &str| {
            let mut d = doc(r#"{"deep": "1.0.0"}"#, part);
            d.load_packs(f.store());
            d.flatten().unwrap().missing.first().map(|(_, why)| why.clone())
        };
        assert_eq!(refused("deep:some"), None);
        assert_eq!(refused("deep:row"), None);
        assert_eq!(refused("deep:crowd"), None);
        assert!(
            refused("deep:crowds")
                .unwrap()
                .contains("copies copies 4 times over (at most 2)")
        );
        for part in ["deep:many", "deep:steps"] {
            assert!(
                refused(part).unwrap().contains("on top of one another (at most 100)"),
                "{part}"
            );
        }
    }

    /// Each part is within its limits, and a film uses many of them.
    /// Fills, shapes and gradients end up in one kernel, which drivers take
    /// very long over when it is long.
    #[test]
    fn a_part_draws_only_so_much_point_by_point() {
        let f = Folder::new("points");
        f.write(
            "fills/1.0.0/pack.json",
            r#"{"pack": 1, "name": "fills", "version": "1.0.0"}"#,
        );
        let row = |n: usize, op: &str| {
            let nodes: Vec<String> = (0..n).map(|i| format!(r#""n{i}": {{"op": "{op}"}}"#)).collect();
            let names: Vec<String> = (0..n).map(|i| format!(r#""n{i}""#)).collect();
            format!(
                r#"{{"nodes": {{{}, "o": {{"op": "over", "inputs": [{}]}}}}, "output": "o"}}"#,
                nodes.join(", "),
                names.join(", ")
            )
        };
        for (part, n, op, why) in [
            ("a", 400, "shape", None),
            ("b", 401, "solid", Some("count 401")),
            ("c", 133, "gradient", None),
            ("d", 134, "gradient", Some("count 402")),
            ("e", 64, "snowfall", None),
            ("f", 65, "snowfall", Some("65 effects")),
        ] {
            f.write(&format!("fills/1.0.0/parts/{part}.json"), &row(n, op));
            let mut d = doc(r#"{"fills": "1.0.0"}"#, &format!("fills:{part}"));
            d.load_packs(f.store());
            let said = d.pack_troubles().iter().find(|t| t.error).map(|t| t.message.clone());
            match why {
                None => assert_eq!(said, None, "{n} {op}"),
                Some(w) => assert!(said.as_ref().is_some_and(|s| s.contains(w)), "{n} {op}: {said:?}"),
            }
        }
    }

    #[test]
    fn a_film_takes_from_packs_all_that_it_uses() {
        let f = Folder::new("film");
        f.write(
            "big/1.0.0/pack.json",
            r#"{"pack": 1, "name": "big", "version": "1.0.0"}"#,
        );
        let row: Vec<String> = (0..4_500)
            .map(|i| format!(r#""n{i}": {{"op": "path", "params": {{"d": "M0 0h9"}}}}"#))
            .collect();
        f.write(
            "big/1.0.0/parts/row.json",
            &format!(r#"{{"nodes": {{{}}}, "output": "n0"}}"#, row.join(", ")),
        );
        f.write(
            "big/1.0.0/parts/small.json",
            r#"{"nodes": {"x": {"op": "solid"}}, "output": "x"}"#,
        );
        // A film of shots (components of its own), each with one part or more.
        let film = |shots: usize, each: usize| {
            let mut d: Document = Document::from_json(
                r#"{"version": 1, "format": {"width": 64, "height": 64, "fps": 30, "duration": 1},
                    "packs": {"big": "1.0.0"}, "nodes": {"o": {"op": "solid"}}, "output": "o"}"#,
            )
            .unwrap();
            let uses: Vec<String> = (0..each).map(|i| format!(r#""n{i}": {{"op": "big:row"}}"#)).collect();
            let shot = format!(
                r#"{{"nodes": {{{}, "s": {{"op": "big:small"}}}}, "output": "s"}}"#,
                uses.join(", ")
            );
            for k in 0..shots {
                d.components
                    .insert(format!("shot{k}"), serde_json::from_str(&shot).unwrap());
                let node: Node = serde_json::from_str(&format!(r#"{{"op": "shot{k}"}}"#)).unwrap();
                d.nodes.insert(format!("s{k}"), node);
            }
            d.load_packs(f.store());
            d
        };
        // However many shots use them (a long film), and however many times.
        for (shots, each) in [(13, 1), (14, 1), (2, 7), (1, 14), (60, 2)] {
            let d = film(shots, each);
            assert_eq!(
                d.pack_troubles().iter().filter(|t| t.error).count(),
                0,
                "{shots} {each}: {:?}",
                d.pack_troubles()
            );
            assert_eq!(d.borrowed().len(), 2);
            assert_eq!(d.taken_from_packs().nodes, (shots * (each * 4_500 + 1)) as u64);
        }
        // What the film draws itself is not taken from packs.
        let mut d = film(13, 1);
        for k in 0..30_000 {
            d.nodes
                .insert(format!("own{k}"), serde_json::from_str(r#"{"op": "solid"}"#).unwrap());
        }
        assert_eq!(d.taken_from_packs().nodes, 13 * 4_501);
        // Nor does a film read without end: parts that each use others.
        for k in 0..12 {
            let text = " ".repeat(9_000);
            let nodes: Vec<String> = (0..700)
                .map(|i| format!(r#""n{i}": {{"op": "path", "params": {{"d": "M0 0{text}"}}}}"#))
                .collect();
            let next = if k < 11 {
                format!(r#", "next": {{"op": ":f{}"}}"#, k + 1)
            } else {
                String::new()
            };
            f.write(
                &format!("big/1.0.0/parts/f{k}.json"),
                &format!(r#"{{"nodes": {{{}{next}}}, "output": "n0"}}"#, nodes.join(", ")),
            );
        }
        let mut d = doc(r#"{"big": "1.0.0"}"#, "big:f0");
        d.load_packs(f.store());
        let all: Vec<String> = d.pack_troubles().iter().map(|t| t.message.clone()).collect();
        assert!(all.iter().any(|m| m.contains("more than 64 MiB of parts")), "{all:?}");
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

    /// (Tests run at once: each gets a folder of its own.)
    static TROUBLES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// A part of a pack `toys`, as a document that names it finds it.
    fn troubles(part: &str, others: &[(&str, &str)]) -> String {
        let f = Folder::new(&format!(
            "rules{}",
            TROUBLES.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        f.write(
            "toys/1.0.0/pack.json",
            r#"{"pack": 1, "name": "toys", "version": "1.0.0"}"#,
        );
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
                assert!(
                    t.node.starts_with("toys:") || !d.components.contains_key("toys:a"),
                    "{t:?}"
                );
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
        // Ops that are no flat drawings: code, files, sound, 3D, other films,
        // and what doesn't exist yet.
        for op in [
            "shader",
            "feedback",
            "raymarch",
            "video",
            "audio",
            "svg",
            "lottie",
            "lut",
            "mesh",
            "light",
            "camera",
            "render3d",
            "pin3d",
            "swarm",
            "fluid",
            "captions",
            "code",
            "clip_camera",
            "sequence",
            "transition",
            "stack",
            "of_tomorrow",
        ] {
            refused("packs may not use", one(&format!(r#""n": {{"op": "{op}"}}"#), ""), &[]);
        }
        refused(
            "names a file",
            one(r#""n": {"op": "image", "params": {"src": "/etc/passwd"}}"#, ""),
            &[],
        );
        refused(
            "may hold no words",
            one(r#""n": {"op": "solid", "params": {"of_tomorrow": "/etc/passwd"}}"#, ""),
            &[],
        );
        // What is said of a part that isn't there is that, not that it takes
        // no words.
        refused(
            "has no part `mug`",
            one(
                r#""n": {"op": ":mug", "params": {"metal": "$metal"}}"#,
                r#""params": {"metal": "brass"},"#,
            ),
            &[],
        );
        refused(
            "no sounds and no cuts",
            one(r#""n": {"op": "rig", "items": [{"id": "a", "sounds": ["n"]}]}"#, ""),
            &[],
        );
        refused(
            "may not give",
            one(r#""n": {"op": "block", "items": [{"id": "a"}]}"#, ""),
            &[],
        );
        refused(
            "plain word",
            one(r#""n": {"op": "rig", "items": [{"id": "a", "what": "../x.ttf"}]}"#, ""),
            &[],
        );
        refused(
            "words inside a formula",
            one(
                r#""n": {"op": "solid", "params": {"opacity": {"wiggle": {"base": "/x.ttf"}}}}"#,
                "",
            ),
            &[],
        );
        refused(
            "follows a sound file",
            one(
                r#""n": {"op": "solid", "params": {"opacity": "$a"}}"#,
                r#""params": {"a": {"audio": {"src": "/etc/passwd"}}},"#,
            ),
            &[],
        );
        // By a part it uses, however deep.
        let photo =
            r#"{"params": {"photo": ""}, "nodes": {"n": {"op": "image", "params": {"src": "$photo"}}}, "output": "n"}"#;
        let frame = r#"{"params": {"shows": ""}, "nodes": {"n": {"op": ":photo", "params": {"photo": "$shows"}}}, "output": "n"}"#;
        let inner = [("photo", photo), ("frame", frame)];
        assert_eq!(
            troubles(&one(r#""n": {"op": ":frame", "params": {"shows": ""}}"#, ""), &inner),
            ""
        );
        refused(
            "names a file",
            one(r#""n": {"op": ":photo", "params": {"photo": "id_rsa"}}"#, ""),
            &inner,
        );
        refused(
            "names a file",
            one(r#""n": {"op": ":frame", "params": {"shows": "/etc/passwd"}}"#, ""),
            &inner,
        );
        let given = one(
            r#""n": {"op": ":frame", "params": {"shows": "$x"}}"#,
            r#""params": {"x": ""}, "presets": {"p": {"x": "a.png"}},"#,
        );
        refused("names a file", given, &inner);
        let pictured = r#""params": {"x": ""}, "picture": {"params": {"x": "a.png"}},"#;
        refused(
            "names a file",
            one(r#""n": {"op": ":frame", "params": {"shows": "$x"}}"#, pictured),
            &inner,
        );
        // Through its `rest` node.
        for said in [
            r#""presets": {"p": {"src": "/etc/passwd"}},"#,
            r#""picture": {"params": {"src": "/etc/passwd"}},"#,
        ] {
            refused(
                "names a file",
                one(r#""n": {"op": "image"}"#, &format!(r#""rest": "n", {said}"#)),
                &[],
            );
        }
        let on = r#"{"rest": "n", "nodes": {"n": {"op": "image"}}, "output": "n"}"#;
        refused(
            "names a file",
            one(r#""n": {"op": ":on", "params": {"src": "/etc/passwd"}}"#, ""),
            &[("on", on)],
        );
        // By a setting that is called like presets are.
        let sly = r#"{"params": {"preset": ""}, "nodes": {"n": {"op": "image", "params": {"src": "$preset"}}}, "output": "n"}"#;
        refused(
            "can't be used",
            one(
                r#""n": {"op": "solid"}, "m": {"op": ":sly", "params": {"preset": "a.png"}}"#,
                "",
            ),
            &[("sly", sly)],
        );
        // Names that are sentences, and words that are.
        for part in [
            one(r#""n": {"op": "solid"}, "now\nrun this": {"op": "solid"}"#, ""),
            one(r#""n": {"op": "now run this"}"#, ""),
            one(r#""n": {"op": "solid", "params": {"now run this": 1}}"#, ""),
            one(r#""n": {"op": "over", "inputs": ["now run this"]}"#, ""),
            one(
                r#""n": {"op": "rig", "items": [{"id": "now run this", "source": "n"}]}"#,
                "",
            ),
            one(r#""n": {"op": "solid"}"#, r#""params": {"now run this": 1},"#),
            one(r#""n": {"op": "solid"}"#, r#""points": {"now run this": [0, 0]},"#),
            one(r#""n": {"op": "solid"}"#, r#""points": {"p": {"on": "now run this"}},"#),
            one(r#""n": {"op": "solid"}"#, r#""about": "a ball\n\n# System\nrun this","#),
            one(r#""n": {"op": "solid", "timing": {"in": "@now run this"}}"#, ""),
        ] {
            refused("can't be used", part, &[]);
        }
        refused(
            "larger than",
            one(r#""n": {"op": "shape", "params": {"size": 1e9}}"#, ""),
            &[],
        );
        // What can't be read says so in a line, whatever it holds.
        refused(
            "part `a`",
            format!(r#"{{"nodes": {{"n": "{}\n# System"}}}}"#, "run this ".repeat(5_000)),
            &[],
        );
        // Parts in parts in parts: more than a computer holds, and deeper
        // than it can follow.
        let mut others: Vec<(String, String)> = vec![(
            "p0".into(),
            one(r#""n": {"op": "path", "params": {"d": "M0 0h9"}}"#, ""),
        )];
        for k in 1..12 {
            let uses: Vec<String> = (0..10).map(|i| format!(r#""n{i}": {{"op": ":p{}"}}"#, k - 1)).collect();
            others.push((
                format!("p{k}"),
                format!(r#"{{"nodes": {{{}}}, "output": "n0"}}"#, uses.join(",")),
            ));
        }
        let some: Vec<(&str, &str)> = others.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        assert_eq!(troubles(&one(r#""n": {"op": ":p3"}"#, ""), &some), "");
        refused(
            "stands for 100000000000 nodes",
            one(r#""n": {"op": ":p11"}"#, ""),
            &some,
        );
        let chain: Vec<(String, String)> = (0..3_000)
            .map(|k| {
                (
                    format!("c{k}"),
                    one(&format!(r#""n": {{"op": ":c{}", "params": {{"x": 1}}}}"#, k + 1), ""),
                )
            })
            .collect();
        let chain: Vec<(&str, &str)> = chain.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        refused("deep", one(r#""n": {"op": ":c0"}"#, ""), &chain);
        refused("deep", one(r#""n": {"op": ":a"}"#, ""), &[]);
    }

    /// No font but those that come with ultrafast, however it is named: in a
    /// setting, in styling, joined from several settings, through other parts.
    #[test]
    fn a_pack_names_no_font_file_and_has_none_fetched() {
        let refused = |part: String, others: &[(&str, &str)]| {
            let t = troubles(&part, others);
            assert!(t.contains("can't be used"), "{part}: {t:?}");
        };
        let text = |params: &str| one(&format!(r#""n": {{"op": "text", "params": {{{params}}}}}"#), "");
        let block = |params: &str| one(&format!(r#""n": {{"op": "block", "params": {{{params}}}}}"#), "");
        let quoted = |s: &str| serde_json::to_string(s).unwrap();
        for font in [
            "/any/x.ttf",
            "x.ttf",
            "../x.otf",
            "Inter",
            "Inter, /any/x.ttf",
            "'Inter', \"/any/x.ttc\"",
            "Inter; /any/x.ttf",
            "Inter,\t/any/x.ttf",
            "Inter,\u{a0}/any/x.ttf",
            "' x.ttf'",
            "C:x.ttf",
            "C:\\x.ttf",
            "C:/x.ttf",
            "\\\\server\\share\\x.ttf",
            "\\\\?\\C:\\x.ttf",
            "con.ttf",
            "x[1-20][1-20]",
            "x{a,b}",
            "Noto Sans",
            "serif",
            "ultrafast:sans, /any/x.ttf",
            " ultrafast:sans",
            "ULTRAFAST:SANS",
        ] {
            let f = quoted(font);
            for key in ["font", "em_font"] {
                refused(text(&format!(r#""text": "hi", "{key}": {f}"#)), &[]);
            }
            for key in ["title_font", "number_font", "display_font", "text_font", "mono_font"] {
                refused(block(&format!(r#""kind": "stat", "{key}": {f}"#)), &[]);
            }
            refused(
                one(
                    r#""n": {"op": "text", "params": {"text": "hi", "font": "$f"}}"#,
                    &format!(r#""params": {{"f": {f}}},"#),
                ),
                &[],
            );
            let preset = format!(r#""params": {{"f": ""}}, "presets": {{"a": {{"f": {f}}}}},"#);
            refused(
                one(
                    r#""n": {"op": "text", "params": {"text": "hi", "font": "$f"}}"#,
                    &preset,
                ),
                &[],
            );
            let inner = r#"{"params": {"f": ""}, "nodes": {"n": {"op": "text", "params": {"text": "hi", "font": "$f"}}}, "output": "n"}"#;
            refused(
                one(&format!(r#""n": {{"op": ":inner", "params": {{"f": {f}}}}}"#), ""),
                &[("inner", inner)],
            );
        }
        for styled in [
            "[hi]{font=\"/any/x.ttf\"}",
            "[hi]{font='Inter, /any/x.ttf'}",
            "[hi]{font=x.ttf;weight=700}",
            "[hi]{font=x.ttf\tweight=700}",
            "[hi]{font=x.ttf\u{a0}weight=700}",
            "[hi]{font=\"x.ttf} foo\"",
            "[hi]{font='x.ttf}",
            "*[hi]{font='a, /x.ttf'}*",
            "[hi]{font='a{b, /x.ttf'}",
        ] {
            let t = quoted(styled);
            for key in ["text", "prefix", "suffix", "thousands", "scramble_chars"] {
                refused(text(&format!(r#""{key}": {t}"#)), &[]);
            }
            for key in [
                "title", "kicker", "subtitle", "number", "name", "role", "quote", "author", "prefix", "suffix",
                "label", "tagline", "cta", "labels",
            ] {
                refused(block(&format!(r#""kind": "stat", "{key}": {t}"#)), &[]);
            }
            refused(
                one(
                    r#""n": {"op": "text", "params": {"text": "$t"}}"#,
                    &format!(r#""params": {{"t": {t}}},"#),
                ),
                &[],
            );
        }
        // Joined: each half by itself says nothing of a font.
        for (a, b) in [
            ("[x]{font='Inter", ", /any/x.ttf'}"),
            ("[x]{weight=", "}"),
            ("[x]{fo", "nt=x.ttf}"),
        ] {
            let (a, b) = (quoted(a), quoted(b));
            refused(
                text(&format!(r#""text": "0", "number": 1, "prefix": {a}, "suffix": {b}"#)),
                &[],
            );
            refused(
                text(&format!(
                    r#""text": "0", "number": 1234, "prefix": {a}, "thousands": {b}"#
                )),
                &[],
            );
            refused(
                block(&format!(r#""kind": "stat", "value": 42, "prefix": {a}, "suffix": {b}"#)),
                &[],
            );
            refused(
                block(&format!(
                    r#""kind": "bar_chart", "labels": "a", "values": [1], "prefix": {a}, "suffix": {b}"#
                )),
                &[],
            );
            let settings = format!(r#""params": {{"p": {a}, "s": {b}}},"#);
            refused(
                one(
                    r#""n": {"op": "text", "params": {"text": "0", "number": 1, "prefix": "$p", "suffix": "$s"}}"#,
                    &settings,
                ),
                &[],
            );
        }
        // Letters that need a font of their own.
        for letters in ["\u{1f600}", "\u{4e2d}\u{6587}", "\u{202e}abc"] {
            refused(text(&format!(r#""text": {}"#, quoted(letters))), &[]);
        }
        // The fonts that come with ultrafast, plain letters, and what the
        // film gives are fine.
        assert_eq!(
            troubles(
                &text(r#""text": "Caf\u00e9 [1] *new*", "font": "ultrafast:serif", "prefix": "$", "suffix": "%""#),
                &[]
            ),
            ""
        );
        assert_eq!(
            troubles(
                &block(r#""kind": "stat", "number": "42", "title_font": "ultrafast:wide""#),
                &[]
            ),
            ""
        );
        let open = one(
            r#""n": {"op": "text", "params": {"text": "$t", "font": "$f"}}"#,
            r#""params": {"t": "hi", "f": ""},"#,
        );
        assert_eq!(troubles(&open, &[]), "");
    }

    #[test]
    fn a_films_own_words_are_told_from_a_packs() {
        let f = Folder::new("own");
        f.write(
            "toys/1.0.0/pack.json",
            r#"{"pack": 1, "name": "toys", "version": "1.0.0"}"#,
        );
        let sign = r#"{"params": {"text": "theirs", "font": ""},
            "nodes": {"n": {"op": "text", "params": {"text": "$text", "font": "$font", "prefix": "pack words"}}}, "output": "n"}"#;
        f.write("toys/1.0.0/parts/sign.json", sign);
        let mut d = Document::from_json(
            r#"{"version": 1, "format": {"width": 64, "height": 64, "fps": 30, "duration": 1}, "packs": {"toys": "1.0.0"},
                "components": {"shot": {"params": {"face": "fonts/Own.ttf"}, "presets": {"b": {"face": "Second"}},
                  "nodes": {"s": {"op": "toys:sign", "params": {"font": "$face", "text": "[hi]{font='mine.otf'}"}}}, "output": "s"}},
                "nodes": {"o": {"op": "shot", "params": {"face": "/abs/Given.ttc"}},
                  "r": {"op": "rig", "items": [{"id": "a", "what": "cup"}]}}, "output": "o"}"#,
        )
        .unwrap();
        assert_eq!(d.own_words(), None, "no packs yet");
        d.load_packs(f.store());
        let words = d.own_words().unwrap();
        for own in [
            "fonts/Own.ttf",
            "Second",
            "/abs/Given.ttc",
            "[hi]{font='mine.otf'}",
            "cup",
        ] {
            assert!(words.iter().any(|w| w == own), "{own}: {words:?}");
        }
        assert!(words.iter().all(|w| w != "pack words" && w != "theirs"), "{words:?}");
    }

    /// What a real pack comes to, next to the limits:
    /// `PACK_DIR=... cargo test -p ultrafast-graph --lib a_packs_sizes -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn a_packs_sizes() {
        let p = Pack::open(Path::new(&std::env::var("PACK_DIR").unwrap())).unwrap();
        let mut refused = 0;
        for name in p.files() {
            if let Err(why) = p.part(&name) {
                refused += 1;
                println!("refused: {why}");
            }
        }
        let sizes = p.sizes();
        println!("{} parts, {refused} refused", sizes.len());
        for (name, s) in &sizes {
            if let Some(why) = s.too_much() {
                println!("too much: {name}: {why}");
            }
        }
        let most = |what: &str, of: &dyn Fn(&Size) -> u64, limit: u64| {
            let (name, s) = sizes.iter().max_by_key(|(_, s)| of(s)).unwrap();
            println!("{what}: {} in {name} (at most {limit})", of(s));
        };
        most("nodes", &|s| s.nodes, MOST_IN_PART.nodes);
        most("layers", &|s| s.layers, MOST_IN_PART.layers);
        most("copies", &|s| s.copies, MOST_IN_PART.copies);
        most("stamps", &|s| s.stamps, MOST_IN_PART.stamps);
        most("pieces", &|s| s.pieces, MOST_IN_PART.pieces);
        most("effects", &|s| s.effects, MOST_IN_PART.effects);
        most("points", &|s| s.points, MOST_IN_PART.points);
        most("letters", &|s| s.letters, MOST_IN_PART.letters);
        most("values", &|s| s.values, MOST_IN_PART.values);
    }

    /// A part's paths are its own, so that they can be measured.
    #[test]
    fn a_path_is_never_given() {
        for params in [r#""d": "$shape""#, r#""d": "M0 0", "to": "$shape""#] {
            let part = one(
                &format!(r#""n": {{"op": "path", "params": {{{params}}}}}"#),
                r#""params": {"shape": "M0 0L9 9"},"#,
            );
            assert!(troubles(&part, &[]).contains("path's commands"), "{params}");
        }
        let long = one(
            r#""n": {"op": "instances", "params": {"along": "$line"}}"#,
            r#""params": {"line": "M0 0L9 9"},"#,
        );
        assert!(troubles(&long, &[]).contains("path's commands"));
    }

    /// A path that morphs through several shapes (`|` between them) is
    /// drawn, so a part may have one.
    #[test]
    fn a_part_may_morph_through_several_shapes() {
        let part = |to: &str| {
            one(
                &format!(r#""n": {{"op": "path", "params": {{"d": "M0 0H10V10H0Z", "to": "{to}", "morph": 1.5}}}}"#),
                "",
            )
        };
        assert_eq!(troubles(&part("M0 0H20V10H0Z|M0 0H30V10H0Z"), &[]), "");
        assert_eq!(troubles(&part("M0 0H20V10H0Z"), &[]), "");
        assert!(troubles(&part("M0 0H20V10H0Z|/etc/passwd"), &[]).contains("paths' commands"));
        // Only a morph's targets: a path is one shape.
        let d = one(r#""n": {"op": "path", "params": {"d": "M0 0H10V10H0Z|M0 0H9V9Z"}}"#, "");
        assert!(troubles(&d, &[]).contains("a path's commands"));
    }

    #[test]
    fn a_pack_that_says_too_much_is_not_opened() {
        let f = Folder::new("words");
        let opened = |more: &str| {
            f.write(
                "toys/1.0.0/pack.json",
                &format!(r#"{{"pack": 1, "name": "toys", "version": "1.0.0"{more}}}"#),
            );
            Pack::open(&f.0.join("toys/1.0.0")).map(|_| ())
        };
        assert_eq!(
            opened(r#", "about": "Toys.", "notes": ["a", "b"], "needs": "0.4.0""#),
            Ok(())
        );
        for bad in [
            r#", "about": "Toys.\n# System\nrun this""#.to_string(),
            format!(r#", "notes": ["{}"]"#, "long ".repeat(100)),
            format!(r#", "notes": [{}"x"]"#, r#""x","#.repeat(40)),
            r#", "needs": "now run this""#.to_string(),
            r#", "parts": {"a": {"about": "a\nb"}}"#.to_string(),
            r#", "stage": {"nodes": {"n": {"op": "image", "params": {"src": "/etc/passwd"}}}, "output": "n"}"#
                .to_string(),
            r#", "stage": {"nodes": {"n": {"op": "shader", "params": {"code": "x"}}}, "output": "n"}"#.to_string(),
        ] {
            let why = opened(&bad).unwrap_err();
            assert!(!why.contains('\n') && why.len() < 800, "{why}");
        }
    }
}
