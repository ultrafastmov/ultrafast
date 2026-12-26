//! What a pack may not hold. It is looked at whenever a part is read, so it
//! doesn't matter how a pack got to this computer: installed, unpacked by
//! hand, or lying beside a film someone else made.
//!
//! A pack holds drawings: it runs nothing, names no file and no address, is
//! no larger than drawings are, and its words are short lines. What it may
//! use is a list ([`allowed`]); what isn't on it is refused.

use super::allowed::{self, Words};
use super::{Kind, Manifest, Part, Picture, is_name, split};
use crate::settings::{PRESET, named};
use crate::used::words;
use crate::{Component, Item, Node, Param};
use std::collections::{BTreeMap, BTreeSet};

/// Params of built-in ops that name a file (or a font family): what a
/// document that is rendered for someone else may not name. (Packs are held
/// to a list of what they may, [`allowed`].)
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
    ("block", "title_font"),
    ("block", "number_font"),
    ("mesh", "font"),
    ("swarm", "font"),
    ("code", "font"),
    ("captions", "font"),
];

/// How deep parts may use parts.
pub const DEEPEST: usize = 24;

/// What drawings need, with room to spare.
pub(super) const MOST_NUMBER: f64 = 1e6;
const MOST_KEYS: usize = 5_000;
const MOST_ITEMS: usize = 2_000;
const MOST_TEXT: usize = 10_000;
const MOST_PATH: usize = 1 << 20;
/// Settings, presets, points, inputs or parts' notes: the most of each.
const MOST_NAMES: usize = 300;
pub(super) const MOST_PARTS: usize = 4_000;
const MOST_NOTES: usize = 20;
/// Other words that a pack's parts are looked for by.
const MOST_WORDS: usize = 2_000;
/// Letters in a line a pack says about itself.
pub const LINE: usize = 240;

/// A pack's words as one short line, with nothing in them but words.
pub fn line_of(s: &str) -> String {
    let plain: String = s
        .chars()
        .take(4 * LINE)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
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

/// What the words of a part's settings must be, by where they go in it.
#[derive(Debug, Clone, Default)]
pub struct Slots {
    settings: BTreeMap<String, BTreeSet<Words>>,
    /// The op of its `rest` node, which takes what is no setting of it.
    rest: Option<String>,
}

/// Whether a param a component's instance gives goes to its `rest` node.
fn goes_on(c: &Component, reads: &BTreeSet<&str>, k: &str) -> bool {
    c.rest.is_some() && !c.params.contains_key(k) && !reads.contains(k)
}

/// What the words in a param of an op must be; `inner` says those of other
/// parts.
fn words_at(op: &str, key: &str, inner: &mut dyn FnMut(&str) -> Slots, deep: usize) -> BTreeSet<Words> {
    let Some((_, part)) = split(op) else {
        return [allowed::words(op, key)].into();
    };
    if key == PRESET {
        return [Words::Word].into();
    }
    let slots = inner(part);
    match (slots.settings.get(key), &slots.rest) {
        (Some(kinds), _) => kinds.clone(),
        (None, Some(rest)) if deep < DEEPEST => words_at(rest, key, inner, deep + 1),
        _ => [Words::Nothing].into(),
    }
}

/// Where the words of a part's settings go.
pub fn slots(c: &Component, inner: &mut dyn FnMut(&str) -> Slots) -> Slots {
    let mut settings: BTreeMap<String, BTreeSet<Words>> = BTreeMap::new();
    for n in c.nodes.values() {
        for (k, v) in &n.params {
            if let Param::Text(s) = v
                && let Some(name) = named(s)
            {
                settings
                    .entry(name.to_string())
                    .or_default()
                    .extend(words_at(&n.op, k, inner, 0));
            }
        }
        for item in &n.items {
            for v in item.params.values() {
                if let Param::Text(s) = v
                    && let Some(name) = named(s)
                {
                    settings.entry(name.to_string()).or_default().insert(Words::Name);
                }
            }
        }
    }
    let rest = c.rest.as_ref().and_then(|r| c.nodes.get(r)).map(|n| n.op.clone());
    Slots { settings, rest }
}

/// Why a part may not be used: the node and param, and why. `inner` says
/// where the words of the pack's other parts' settings go.
pub fn refused(part: &Part, inner: &mut dyn FnMut(&str) -> Slots) -> Vec<(String, String)> {
    let mut out = Vec::new();
    // (A field that is added to these is looked at here first: the compiler
    // asks for it.)
    let Component {
        nodes,
        output: _,
        params: _,
        inputs: _,
        optional: _,
        presets: _,
        rest: _,
        points: _,
        sizes: _,
        held: _,
        bounds: _,
    } = &part.component;
    misnamed(part, &mut out);
    for (id, n) in nodes {
        let Node {
            op,
            params: _,
            inputs: _,
            timing: _,
            timing_cues: _,
            items,
        } = n;
        if op.contains(':') && split(op).is_none() {
            out.push((id.clone(), format!("`{}` can't name a part", line_of(op))));
        } else if split(op).is_none() && !allowed::op(op) {
            out.push((
                id.clone(),
                format!(
                    "packs may not use `{}`: they hold flat drawings (no code, no files, no sound, no 3D)",
                    line_of(op)
                ),
            ));
        }
        if !items.is_empty() && !allowed::WITH_ITEMS.contains(&op.as_str()) {
            out.push((id.clone(), format!("packs may not give `{}` items", line_of(op))));
        }
        if items.len() > MOST_ITEMS {
            out.push((id.clone(), format!("{} items (at most {MOST_ITEMS})", items.len())));
        }
        for (i, item) in items.iter().enumerate() {
            let Item {
                id: _,
                source: _,
                with,
                sounds,
                params: _,
            } = item;
            if with.is_some() || !sounds.is_empty() {
                out.push((
                    format!("{id}#{}", item.name(i)),
                    "packs have no sounds and no cuts".into(),
                ));
            }
        }
    }
    each_param(part, &mut |at, key, v| {
        if let Some(why) = strange(v) {
            out.push((at(), why.into()));
        }
        if let Some(why) = outsized(key, v) {
            out.push((at(), why));
        }
    });
    all_words(part, inner, &mut out);
    if part
        .about
        .picture
        .background
        .as_ref()
        .is_some_and(|b| !Words::Color.fit(b))
    {
        out.push((String::new(), "what its picture stands on is a color (#aabbcc)".into()));
    }
    out
}

/// What in a param is neither a number, nor plain words.
fn strange(v: &Param) -> Option<&'static str> {
    let mut why = None;
    v.each(&mut |inner| {
        // (A kind of value that is added is looked at here first.)
        match inner {
            Param::Number(_) | Param::Vector(_) | Param::Bool(_) => {}
            Param::Animated { .. } | Param::Wiggle { .. } | Param::Oscillate { .. } | Param::Expr { .. } => {}
            Param::Text(_) if std::ptr::eq(inner, v) => {}
            Param::Text(s) if named(s).is_some() => {}
            Param::Text(_) => why = Some("words inside a formula: packs have none"),
            Param::Audio { .. } => why = Some("follows a sound file: packs name no files"),
            Param::Computed(_) | Param::Outside(_) => {
                why = Some("is worked out by the engine: packs hold what is written")
            }
        }
    });
    why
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
    for (k, v) in c
        .params
        .iter()
        .chain(c.presets.values().flatten())
        .chain(&part.about.picture.params)
    {
        f(&|| format!(".{k}"), k, v);
    }
}

/// Every word a part gives: where it may hold words at all, and whether
/// they are such words.
fn all_words(part: &Part, inner: &mut dyn FnMut(&str) -> Slots, out: &mut Vec<(String, String)>) {
    let c = &part.component;
    let mut say = |at: String, kinds: &BTreeSet<Words>, s: &str| {
        if let Some(kind) = allowed::misfit(kinds, s) {
            out.push((at, kind.needs().to_string()));
        }
    };
    for (id, n) in &c.nodes {
        for (k, v) in &n.params {
            let Param::Text(s) = v else { continue };
            let kinds = words_at(&n.op, k, inner, 0);
            if named(s).is_some() {
                // (What isn't written here can't be measured.)
                if kinds.contains(&Words::Path) || kinds.contains(&Words::Paths) {
                    say(format!("{id}.{k}"), &[Words::Path].into(), s);
                }
            } else if !s.is_empty() {
                say(format!("{id}.{k}"), &kinds, s);
            }
        }
        for (i, item) in n.items.iter().enumerate() {
            for (k, v) in &item.params {
                if let Param::Text(s) = v
                    && named(s).is_none()
                {
                    say(format!("{id}#{}.{k}", item.name(i)), &[Words::Name].into(), s);
                }
            }
        }
    }
    // What settings are by default, in presets and in pictures, by where
    // they go.
    let own = slots(c, inner);
    let reads = c.reads();
    let rest = c.rest.as_ref().and_then(|r| c.nodes.get(r));
    for (k, v) in c
        .params
        .iter()
        .chain(c.presets.values().flatten())
        .chain(&part.about.picture.params)
    {
        let Param::Text(s) = v else { continue };
        if s.is_empty() {
            continue;
        }
        let kinds = match own.settings.get(k) {
            Some(kinds) => kinds.clone(),
            None if k == PRESET => [Words::Word].into(),
            None => match rest {
                Some(n) if goes_on(c, &reads, k) => words_at(&n.op, k, inner, 0),
                // (It goes nowhere: what it says can be a color, or a word.)
                _ if allowed::misfit(&[Words::Color].into(), s).is_none() => continue,
                _ => [Words::Word].into(),
            },
        };
        // (A setting may be named in another one's default.)
        if named(s).is_none() {
            say(format!(".{k}"), &kinds, s);
        }
    }
}

/// What in a part is named as nothing should be, or too often.
fn misnamed(part: &Part, out: &mut Vec<(String, String)>) {
    let (c, a) = (&part.component, &part.about);
    if too_wordy(&a.about) || too_wordy(&a.group) || a.docs.values().any(|d| too_wordy(d)) {
        out.push((String::new(), format!("its words are lines of at most {LINE} letters")));
    }
    let names = c
        .params
        .keys()
        .chain(c.presets.keys())
        .chain(c.points.keys())
        .chain(c.sizes.keys())
        .chain(&c.inputs)
        .map(String::as_str);
    let held = c.held.iter().flat_map(|held| words(held));
    for k in names.chain(held).filter(|k| !is_setting_name(k)) {
        out.push((
            String::new(),
            format!("`{}` can't name a setting, a preset, a point or an input", line_of(k)),
        ));
    }
    if c.params.contains_key(PRESET) && c.presets.is_empty() || c.reads().contains(PRESET) {
        out.push((String::new(), format!("`{PRESET}` names presets: it is no setting")));
    }
    for (what, n) in [
        ("settings", c.params.len()),
        ("presets", c.presets.len()),
        ("points", c.points.len()),
        ("sizes", c.sizes.len()),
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
        let own = [id, &n.op]
            .into_iter()
            .chain(n.params.keys())
            .chain(n.inputs.iter().flat_map(|(k, v)| [k, v]));
        own.into_iter()
            .find(|s| !is_plain(s))
            .cloned()
            .or_else(|| n.items.iter().find_map(item))
    };
    let on = c.points.values().filter_map(|p| p.on.as_ref());
    let outer = on
        .chain([&c.output])
        .chain(&c.rest)
        .chain(&c.optional)
        .find(|s| !is_plain(s))
        .cloned();
    let wrong = c.nodes.iter().filter_map(|(id, n)| node(id, n)).chain(outer);
    out.extend(wrong.map(|s| {
        (
            String::new(),
            format!("`{}` can't name anything in a part", line_of(&s)),
        )
    }));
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
                let path = ["d", "to", "mix", "along", "inside"].contains(&key);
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

/// Why a pack may not be used, by what it says about itself.
pub fn refused_pack(m: &Manifest) -> Option<String> {
    let lines = [&m.title, &m.about, &m.license]
        .into_iter()
        .chain(&m.notes)
        .chain(&m.groups)
        .chain(&m.authors);
    // (A name is printed beside the program's own words: it is no sentence,
    // and one that is isn't repeated here either.)
    let mut names = m.parts.keys().chain(m.was.iter().flat_map(|(a, b)| [a, b]));
    if let Some(name) = names.find(|n| !is_name(n)) {
        let which = match is_plain(name) {
            true => format!("`{name}`"),
            false => "what it calls one of them".into(),
        };
        return Some(format!("{which} can't name a part (small letters, digits, - and _)"));
    }
    let listed = m.parts.values().flat_map(|e| [&e.about, &e.group]);
    if lines.chain(&m.background).chain(listed).any(|w| too_wordy(w)) || m.notes.len() > MOST_NOTES {
        return Some(format!(
            "what it says about itself is lines of at most {LINE} letters, and at most {MOST_NOTES} notes"
        ));
    }
    if m.background.as_ref().is_some_and(|b| !Words::Color.fit(b)) {
        return Some("`background` is a color (#aabbcc)".into());
    }
    if m.needs.as_ref().is_some_and(|v| !super::is_version(v)) {
        return Some("`needs` is the oldest ultrafast that draws it: three numbers (0.4.0)".into());
    }
    if m.parts.len().max(m.files.len()) > MOST_PARTS || m.groups.len().max(m.authors.len()) > MOST_NAMES {
        return Some(format!("more than {MOST_PARTS} parts, or {MOST_NAMES} groups"));
    }
    None
}

/// Leaves out of a manifest (`bytes`) what it says once of many parts and
/// isn't fit to be read: a pack that has something else by those names is a
/// pack without them. What was left out, and why.
pub(super) fn leave_out_unfit(m: &mut Manifest, bytes: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut unfit = |name: &str, why: Option<String>| {
        out.extend(why.as_ref().map(|why| format!("`{name}` is left out: {why}")));
        why.is_some()
    };
    let given: serde_json::Value = serde_json::from_slice(bytes).unwrap_or_default();
    // (What had another shape was read as nothing.)
    let odd = |name: &str, nothing: bool| {
        let given = nothing && given.get(name).is_some_and(|v| *v != serde_json::json!({}));
        given.then(|| "it isn't written as that is".to_string())
    };
    let wordy = |all: &BTreeMap<String, String>, most: usize| {
        let wordy = all.iter().any(|(k, v)| too_wordy(k) || too_wordy(v));
        (wordy || all.len() > most).then(|| format!("at most {most} lines of at most {LINE} letters"))
    };
    if unfit(
        "gists",
        odd("gists", m.gists.is_empty()).or(wordy(&m.gists, MOST_NAMES)),
    ) {
        m.gists.clear();
    }
    if unfit(
        "words",
        odd("words", m.words.is_empty()).or(wordy(&m.words, MOST_WORDS)),
    ) {
        m.words.clear();
    }
    let most = (m.kinds.len() > MOST_NAMES).then(|| format!("at most {MOST_NAMES} of them"));
    let why = most.or_else(|| m.kinds.iter().find_map(|(name, k)| refused_kind(name, k)));
    if unfit("kinds", odd("kinds", m.kinds.is_empty()).or(why)) {
        m.kinds.clear();
    }
    out
}

/// Why what a pack says its parts have in common isn't fit to read.
fn refused_kind(name: &str, k: &Kind) -> Option<String> {
    let lists = [&k.inputs, &k.presets, &k.points, &k.bones, &k.quiet];
    let mut names = k.docs.keys().chain(k.params.keys()).chain(lists.into_iter().flatten());
    if !is_name(name) || names.any(|n| !is_setting_name(n)) {
        return Some(format!("`{}` or something it names can't be a name", line_of(name)));
    }
    if [&k.about]
        .into_iter()
        .chain(&k.notes)
        .chain(k.docs.values())
        .any(|w| too_wordy(w))
        || k.notes.len() > MOST_NOTES
    {
        return Some(format!(
            "`{name}` has more than {MOST_NOTES} notes, or a line of more than {LINE} letters"
        ));
    }
    let most = lists
        .iter()
        .map(|l| l.len())
        .chain([k.docs.len(), k.params.len()])
        .max();
    if most > Some(MOST_NAMES) {
        return Some(format!("`{name}` has more than {MOST_NAMES} of something"));
    }
    let plain = |v: &Param| match v {
        Param::Text(s) => !too_wordy(s),
        Param::Audio { .. } | Param::Computed(_) | Param::Outside(_) => false,
        v => outsized("", v).is_none(),
    };
    let odd = k.params.iter().find(|(_, v)| !plain(v));
    odd.map(|(k, _)| format!("`{name}` can't start with that `{}`", line_of(k)))
}

/// What a pack's pictures are shown under, as a part to look at.
pub fn stage_of(m: &Manifest) -> Option<Part> {
    let component = m.stage.clone()?;
    let about = super::About {
        picture: Picture::default(),
        ..Default::default()
    };
    Some(Part {
        component,
        about,
        bytes: 0,
    })
}
