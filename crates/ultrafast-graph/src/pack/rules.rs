//! What a pack may not hold. It is looked at whenever a part is read, so it
//! doesn't matter how a pack got to this computer: installed, unpacked by
//! hand, or lying beside a film someone else made.
//!
//! A pack holds drawings: it runs nothing, names no file and no address, is
//! no larger than drawings are, and its words are short lines.

use super::{Manifest, Part, Picture, split};
use crate::settings::{PRESET, named};
use crate::{Component, Item, Node, Param};
use std::collections::{BTreeMap, BTreeSet};

/// Params of built-in ops that name a file (or a font family).
pub const FILE_PARAMS: &[(&str, &str)] = &[
    ("image", "src"),
    ("video", "src"),
    ("audio", "src"),
    ("svg", "src"),
    ("lottie", "src"),
    ("lut", "src"),
    ("mesh", "src"),
    ("captions", "src"),
    ("clip_camera", "src"),
    ("clip_camera", "faces"),
    ("block", "logo"),
    ("text", "font"),
    ("text", "em_font"),
    ("block", "display_font"),
    ("block", "text_font"),
    ("block", "mono_font"),
    ("mesh", "font"),
    ("swarm", "font"),
    ("code", "font"),
    ("captions", "font"),
];

/// Ops that run the document's own code on the graphics card.
const CODE: &[&str] = &["shader", "feedback", "raymarch"];

/// The most nodes one part may stand for, with every part it uses.
pub const MAX_PART_NODES: u64 = 20_000;
/// The most of them on top of one another (each the source of the next).
pub const MAX_PART_LAYERS: u64 = 300;
/// How often copies may be copied again (`instances` of `instances`).
pub const MAX_PART_COPIES: u64 = 2;
/// How deep parts may use parts.
pub const DEEPEST: usize = 24;

/// What drawings need, with room to spare.
const MOST_NUMBER: f64 = 1e6;
const MOST_KEYS: usize = 5_000;
const MOST_ITEMS: usize = 2_000;
const MOST_TEXT: usize = 10_000;
const MOST_PATH: usize = 1 << 20;
/// Settings, presets, points, inputs or parts' notes: the most of each.
const MOST_NAMES: usize = 300;
const MOST_PARTS: usize = 2_000;
const MOST_NOTES: usize = 20;
/// Letters in a line a pack says about itself.
pub const LINE: usize = 240;

/// A pack's words as one short line, with nothing in them but words.
pub fn line_of(s: &str) -> String {
    let plain: String = s.chars().take(4 * LINE).map(|c| if c.is_control() { ' ' } else { c }).collect();
    let one: Vec<&str> = plain.split_whitespace().collect();
    let one = one.join(" ");
    match one.char_indices().nth(LINE) {
        Some((i, _)) => format!("{}...", &one[..i]),
        None => one,
    }
}

/// Whether a pack's words are more than a line.
pub fn too_wordy(s: &str) -> bool {
    s.chars().count() > LINE || s.chars().any(char::is_control)
}

/// Whether a font param value is a family name rather than a file.
pub fn is_family_name(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    !s.contains('/')
        && !s.contains('\\')
        && !s.starts_with('.')
        && !s.starts_with('~')
        && ![".ttf", ".otf", ".ttc", ".otc", ".woff", ".woff2", ".dfont"]
            .iter()
            .any(|e| {
                lower
                    .split(',')
                    .any(|one| one.trim().trim_matches(['"', '\'']).ends_with(e))
            })
}

/// Whether `s` can name a setting, a preset or a point.
pub fn is_setting_name(s: &str) -> bool {
    (1..=48).contains(&s.len())
        && s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// Whether `s` is only a name (of a node, an op, a param): no sentence, where
/// a message repeats it.
fn is_plain(s: &str) -> bool {
    (1..=96).contains(&s.len())
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '#' | ':' | '$' | '/'))
}

fn is_color(s: &str) -> bool {
    s.strip_prefix('#')
        .is_some_and(|h| matches!(h.len(), 3 | 4 | 6 | 8) && h.chars().all(|c| c.is_ascii_hexdigit()))
}

/// The settings of a part that reach a place where a file is named, and
/// whether only as a font.
pub type Slots = BTreeMap<String, bool>;

/// The params of an op that name files; `inner` says those of other parts.
fn slots_of(op: &str, inner: &mut dyn FnMut(&str) -> Slots) -> Slots {
    match split(op) {
        Some((_, part)) => inner(part),
        None => FILE_PARAMS
            .iter()
            .filter(|(o, _)| *o == op)
            .map(|(_, k)| (k.to_string(), k.ends_with("font")))
            .collect(),
    }
}

/// Whether a param a component's instance gives goes to its `rest` node.
fn goes_on(c: &Component, reads: &BTreeSet<&str>, k: &str) -> bool {
    c.rest.is_some() && !c.params.contains_key(k) && !reads.contains(k)
}

/// The settings of `c` that name a file somewhere in it.
pub fn file_slots(c: &Component, inner: &mut dyn FnMut(&str) -> Slots) -> Slots {
    let mut out = Slots::new();
    let mut add = |name: &str, font: bool| {
        let was = out.get(name).copied().unwrap_or(true);
        out.insert(name.to_string(), was && font);
    };
    let reads = c.reads();
    for (id, n) in &c.nodes {
        let rest = c.rest.as_ref() == Some(id);
        for (k, font) in slots_of(&n.op, inner) {
            if let Some(Param::Text(s)) = n.params.get(&k)
                && let Some(name) = named(s)
            {
                add(name, font);
            }
            if rest && goes_on(c, &reads, &k) {
                add(&k, font);
            }
        }
    }
    out
}

/// Why a part may not be used: the node and param, and why. `inner` says
/// which settings of the pack's other parts name a file.
pub fn refused(part: &Part, inner: &mut dyn FnMut(&str) -> Slots) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let c = &part.component;
    misnamed(part, &mut out);
    for (id, n) in &c.nodes {
        if CODE.contains(&n.op.as_str()) {
            out.push((
                id.clone(),
                format!("`{}` runs its own code on the graphics card: packs hold drawings", n.op),
            ));
        }
        if n.op.contains(':') && split(&n.op).is_none() {
            out.push((id.clone(), format!("`{}` can't name a part", line_of(&n.op))));
        }
    }
    each_param(part, &mut |at, key, v| {
        if !v.sounds().is_empty() {
            out.push((at(), "follows a sound file: packs name no files".into()));
        }
        if matches!(v, Param::Text(t) if styled_by_file(t)) {
            out.push((at(), "names a file: packs read none".into()));
        }
        if let Some(why) = outsized(key, v) {
            out.push((at(), why));
        }
    });
    named_files(part, inner, &mut out);
    for (id, n) in &c.nodes {
        if n.items.len() > MOST_ITEMS {
            out.push((id.clone(), format!("{} items (at most {MOST_ITEMS})", n.items.len())));
        }
    }
    out
}

/// Calls `f` on every param in a part: where it is, its name, and it.
fn each_param(part: &Part, f: &mut dyn FnMut(&dyn Fn() -> String, &str, &Param)) {
    let c = &part.component;
    for (id, n) in &c.nodes {
        for (k, v) in &n.params {
            f(&|| format!("{id}.{k}"), k, v);
        }
        for (i, item) in n.items.iter().enumerate() {
            for (k, v) in &item.params {
                f(&|| format!("{id}#{}.{k}", item.name(i)), k, v);
            }
        }
    }
    for (k, v) in c.params.iter().chain(c.presets.values().flatten()).chain(&part.about.picture.params) {
        f(&|| format!(".{k}"), k, v);
    }
}

/// Where a part names a file.
fn named_files(part: &Part, inner: &mut dyn FnMut(&str) -> Slots, out: &mut Vec<(String, String)>) {
    let c = &part.component;
    let fine = |v: &Param, font: bool| matches!(v, Param::Text(s) if s.is_empty() || (font && is_family_name(s)));
    // What the part itself gives a setting: its default, its presets, how
    // pictures show it.
    let says = |name: &str| -> Vec<&Param> {
        let presets = c.presets.values().filter_map(|p| p.get(name));
        c.params.get(name).into_iter().chain(presets).chain(part.about.picture.params.get(name)).collect()
    };
    // (Colors, numbers and the like are no files: what is inside another
    // part is looked at only for words.)
    let words = |v: &Param| match v {
        Param::Text(s) => match named(s) {
            Some(name) => says(name)
                .iter()
                .any(|v| matches!(v, Param::Text(s) if !s.is_empty() && !is_color(s))),
            None => !s.is_empty() && !is_color(s),
        },
        _ => false,
    };
    let reads = c.reads();
    let said: BTreeSet<&String> = c.presets.values().flatten().chain(&part.about.picture.params).map(|(k, _)| k).collect();
    for (id, n) in &c.nodes {
        let rest = c.rest.as_ref() == Some(id) && said.iter().any(|k| goes_on(c, &reads, k));
        let looked = split(&n.op).is_none() || rest || n.params.iter().any(|(k, v)| k != PRESET && words(v));
        if !looked {
            continue;
        }
        for (k, font) in slots_of(&n.op, inner) {
            let bad = match n.params.get(&k) {
                None => false,
                Some(Param::Text(s)) if named(s).is_some() => {
                    // (Whoever uses the part may name a file of theirs.)
                    named(s).is_some_and(|name| says(name).iter().any(|v| !fine(v, font)))
                }
                Some(v) => !fine(v, font),
            };
            let bad = bad || (rest && goes_on(c, &reads, &k) && says(&k).iter().any(|v| !fine(v, font)));
            if bad {
                out.push((
                    format!("{id}.{k}"),
                    "names a file: packs read none. Let a setting with no default name it".into(),
                ));
            }
        }
    }
}

/// What in a part is named as nothing should be, or too often.
fn misnamed(part: &Part, out: &mut Vec<(String, String)>) {
    let (c, a) = (&part.component, &part.about);
    if too_wordy(&a.about) || too_wordy(&a.group) || a.docs.values().any(|d| too_wordy(d)) {
        out.push((String::new(), format!("its words are lines of at most {LINE} letters")));
    }
    let names = c.params.keys().chain(c.presets.keys()).chain(c.points.keys()).chain(&c.inputs);
    for k in names.filter(|k| !is_setting_name(k)) {
        out.push((String::new(), format!("`{}` can't name a setting, a preset, a point or an input", line_of(k))));
    }
    if c.params.contains_key(PRESET) && c.presets.is_empty() || c.reads().contains(PRESET) {
        out.push((String::new(), format!("`{PRESET}` names presets: it is no setting")));
    }
    for (what, n) in [
        ("settings", c.params.len()),
        ("presets", c.presets.len()),
        ("points", c.points.len()),
        ("inputs", c.inputs.len()),
        ("lines about its settings", a.docs.len()),
    ] {
        if n > MOST_NAMES {
            out.push((String::new(), format!("{n} {what} (at most {MOST_NAMES})")));
        }
    }
    let item = |i: &Item| {
        let ids = i.id.iter().chain(i.sources().map(|(_, s)| s)).chain(i.params.keys());
        ids.into_iter().find(|s| !is_plain(s)).cloned()
    };
    let node = |id: &String, n: &Node| {
        let own = [id, &n.op].into_iter().chain(n.params.keys()).chain(n.inputs.iter().flat_map(|(k, v)| [k, v]));
        own.into_iter().find(|s| !is_plain(s)).cloned().or_else(|| n.items.iter().find_map(item))
    };
    let on = c.points.values().filter_map(|p| p.on.as_ref());
    let outer = on.chain([&c.output]).chain(&c.rest).chain(&c.optional).find(|s| !is_plain(s)).cloned();
    let wrong = c.nodes.iter().filter_map(|(id, n)| node(id, n)).chain(outer);
    out.extend(wrong.map(|s| (String::new(), format!("`{}` can't name anything in a part", line_of(&s)))));
    for (id, _) in c.nodes.iter().filter(|(_, n)| n.uses_cues()) {
        out.push((id.clone(), "reads the film's cues: let a setting take the time".into()));
    }
    for (k, p) in &c.points {
        if p.along.as_ref().is_some_and(|d| d.len() > MOST_PATH) {
            out.push((String::new(), format!("point `{k}`: more than {MOST_PATH} letters")));
        }
    }
}

/// What in a param is larger than any drawing needs: it could only be there
/// to fill the memory, or to keep the computer busy.
fn outsized(key: &str, v: &Param) -> Option<String> {
    let mut why = None;
    v.each(&mut |v| {
        let (numbers, keys): (Vec<f64>, usize) = match v {
            Param::Number(n) => (vec![*n], 0),
            Param::Vector(n) => (n.clone(), n.len()),
            Param::Animated { keys, .. } => (keys.iter().flat_map(|k| k.v.iter().copied()).collect(), keys.len()),
            Param::Text(t) => {
                let path = ["d", "to", "along", "inside"].contains(&key);
                let most = if path { MOST_PATH } else { MOST_TEXT };
                if t.len() > most {
                    why.get_or_insert(format!("{} letters (at most {most})", t.len()));
                }
                (Vec::new(), 0)
            }
            _ => (Vec::new(), 0),
        };
        if let Some(n) = numbers.iter().find(|n| n.is_nan() || n.abs() > MOST_NUMBER) {
            why.get_or_insert(format!("{n:e} is larger than a drawing needs (at most {MOST_NUMBER})"));
        }
        if keys > MOST_KEYS {
            why.get_or_insert(format!("{keys} numbers or keys (at most {MOST_KEYS})"));
        }
    });
    why
}

/// Whether styling in a text names a font by a file (`[word]{font="x.ttf"}`).
fn styled_by_file(text: &str) -> bool {
    text.match_indices("font=").any(|(i, m)| {
        let rest = &text[i + m.len()..];
        let name = match rest.strip_prefix('"') {
            Some(r) => r.split('"').next(),
            None => rest.split([' ', '}']).next(),
        };
        name.is_some_and(|n| !is_family_name(n))
    })
}

/// Why a pack may not be used, by what it says about itself.
pub fn refused_pack(m: &Manifest) -> Option<String> {
    let lines = [&m.title, &m.about, &m.license].into_iter().chain(&m.notes).chain(&m.groups).chain(&m.authors);
    let listed = m.parts.values().flat_map(|e| [&e.about, &e.group]);
    if lines.chain(&m.background).chain(listed).any(|w| too_wordy(w)) || m.notes.len() > MOST_NOTES {
        return Some(format!(
            "what it says about itself is lines of at most {LINE} letters, and at most {MOST_NOTES} notes"
        ));
    }
    if m.needs.as_ref().is_some_and(|v| !super::is_version(v)) {
        return Some("`needs` is the oldest ultrafast that draws it: three numbers (0.4.0)".into());
    }
    if m.parts.len().max(m.files.len()) > MOST_PARTS || m.groups.len().max(m.authors.len()) > MOST_NAMES {
        return Some(format!("more than {MOST_PARTS} parts, or {MOST_NAMES} groups"));
    }
    None
}

/// What a pack's pictures are shown under, as a part to look at.
pub fn stage_of(m: &Manifest) -> Option<Part> {
    let component = m.stage.clone()?;
    let about = super::About {
        picture: Picture::default(),
        ..Default::default()
    };
    Some(Part { component, about })
}
