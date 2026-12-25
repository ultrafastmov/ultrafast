//! A pack that says once what its parts have in common (`gists`, `kinds`) is
//! read in short: its list says what is in each group, not every name, and a
//! part's page says only what its kind's doesn't. (Any other pack is printed
//! as it always was.)

use super::{Ask, Group, PLACING, SET_BY, WORDS, acts, called, is_own, kind as type_and_default, line_of, lines_of};
use super::{LISTED, limbs, poses_and_bones};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;
use ultrafast_graph::pack::rules::DEEPEST;
use ultrafast_graph::pack::{Entry, Kind, Pack, Part, split};
use ultrafast_graph::settings::PRESET;
use ultrafast_graph::used::GRIP;
use ultrafast_graph::{Component, Param};

/// How the pages are read, said before them.
pub(super) const HOW: &str = "`name` = what it is at first - what it does. Sizes and points are px around a part's \
     own (0, 0). Every part takes `position`, `scale`, `flip` and `rotation`, unless its page says no.";

/// Of more parts than this at once a list only says what each is, not how it
/// is used.
const TOLD: usize = 30;

/// Whether a pack is read so.
pub(super) fn is_short(pack: &Pack) -> bool {
    let m = &pack.manifest;
    !m.gists.is_empty() || !m.kinds.is_empty()
}

/// The whole of a pack: how to use it, how to find its parts, and what is in
/// each group (each part, when there are few). Pictures only of a few: of
/// more they come with a group.
pub(super) fn list(pack: &Pack, all: &[Group], ask: &Ask) -> (String, Vec<PathBuf>) {
    let m = &pack.manifest;
    let (name, count) = (&m.name, all.iter().map(|(_, parts)| parts.len()).sum::<usize>());
    // One to show how: a part its notes speak of, or else the first.
    let names = || all.iter().flat_map(|(_, parts)| parts).map(|(part, _)| part.as_str());
    let spoken = |part: &&str| m.notes.iter().any(|n| names_it(n, &format!("{name}:{part}")));
    let shown = names().find(spoken).or(names().next()).unwrap_or("part");
    let mut md = format!("# The {name} pack, {}", m.version);
    if !m.title.is_empty() {
        md += &format!(": {}", line_of(&m.title));
    }
    md += &format!("\n\n{WORDS}\n\n");
    if !m.about.is_empty() {
        md += &format!("{}\n\n", line_of(&m.about));
    }
    md += &format!(
        "A document that uses it says `\"packs\": {{\"{name}\": \"{}\"}}`; then any part of it is an op: \
         `{{\"op\": \"{name}:{shown}\", \"params\": {{...}}}}`.\n",
        pack.reference()
    );
    for n in &m.notes {
        md += &format!("- {}\n", line_of(n));
    }
    md += &format!("\n## Its {count} parts\n");
    let told = all.iter().any(|(group, _)| m.gists.contains_key(group));
    let few = count <= LISTED || all.len() < 2 && !told;
    if count > LISTED {
        let group = &all.get(1).unwrap_or(&all[0]).0;
        md += &format!(
            "- Find them by words, the nearest first, several things at once: `{}`. A group, with pictures of its \
             parts: `{}`.\n",
            (ask.group)("brass lamp, kettle"),
            (ask.group)(&called(group))
        );
    }
    md += &format!("- What a part takes, several at once: `{}`.", (ask.part)(shown));
    if !m.kinds.is_empty() {
        md += " What many have in common is on one page for all of them:";
    }
    md += "\n";
    for (kind, k) in &m.kinds {
        md += &format!("  - `{}`: {}\n", (ask.part)(kind), line_of(&k.about));
    }
    if few {
        md.extend(all.iter().map(|(group, parts)| lines_of(pack, group, parts, false)));
        return (md, pack.sheets());
    }
    md += "\n";
    for (group, parts) in all {
        let says = match m.gists.get(group) {
            Some(gist) => line_of(gist),
            None => parts.iter().map(|(p, _)| p.as_str()).collect::<Vec<_>>().join(", "),
        };
        md += &format!("- {} ({}): {says}\n", called(group), parts.len());
    }
    (md, Vec::new())
}

/// Whether a list of so many says only what each is.
pub(super) fn is_many(count: usize) -> bool {
    count > TOLD
}

/// A part in a list: its name and what it is, and how it is used unless
/// there are `many`.
pub(super) fn line_for(name: &str, entry: &Entry, many: bool) -> String {
    let about = line_of(&entry.about);
    let says = if many { what(&about) } else { &about };
    format!("`{name}`: {says}")
}

/// What a part is, of what is said of it: up to how it is used (`a lamp, 40
/// cm: `lit` lights it`).
fn what(about: &str) -> &str {
    let ends = [": ", "; ", " (`"].iter().filter_map(|end| about.find(end));
    let end = ends.filter(|at| *at >= 12).min().unwrap_or(about.len());
    about[..end].trim_end()
}

/// A setting on a page: its name, what it is at first, and what it does.
struct Row {
    name: String,
    first: Option<String>,
    does: String,
}

impl Row {
    fn new(name: &str, first: Option<&Param>, does: &str) -> Row {
        Row {
            name: name.into(),
            first: first.map(written),
            does: line_of(does),
        }
    }

    /// Whether it is another of what `first` is one of: `lamp_2` as `lamp_1`.
    fn goes_with(&self, first: &Row) -> bool {
        let (Some((a, n, b)), Some((x, m, y))) = (numbered(&self.name), numbered(&first.name)) else {
            return false;
        };
        let with = |number: &str, r: &Row| but_for(&r.does, number);
        (a, b) == (x, y)
            && (self.does == first.does
                || self.does == format!("as `{}`", first.name)
                || with(n, self) == with(m, first))
    }
}

/// A default, as it is written in a document.
fn written(v: &Param) -> String {
    let v = serde_json::to_value(v).unwrap_or_default();
    match (type_and_default(&v), &v) {
        (("text", _), Value::String(s)) => format!("\"{}\"", line_of(s)),
        ((_, default), _) => default,
    }
}

/// A name with a number in it: what is before it, the number, what is after.
fn numbered(name: &str) -> Option<(&str, &str, &str)> {
    let end = name.rfind(|c: char| c.is_ascii_digit())? + 1;
    let start = name[..end].rfind(|c: char| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    (start > 0).then(|| (&name[..start], &name[start..end], &name[end..]))
}

/// A text with `#` where it has a number by itself (`lamp 2`, not `0..2`).
fn but_for(text: &str, number: &str) -> String {
    let (mut md, mut from) = (String::new(), 0);
    for (i, _) in text.match_indices(number) {
        let before = text[..i].ends_with(|c: char| c.is_ascii_digit() || c == '.');
        if !before && !text[i + number.len()..].starts_with(|c: char| c.is_ascii_digit()) {
            md += &format!("{}#", &text[from..i]);
            from = i + number.len();
        }
    }
    md + &text[from..]
}

/// Settings (or, by `what` they are, inputs), a line each: one line for those
/// that are numbered and do the same.
fn lines(what: &str, rows: &[Row]) -> String {
    let (mut md, mut said) = (String::new(), BTreeSet::new());
    for (i, row) in rows.iter().enumerate() {
        if said.contains(&i) {
            continue;
        }
        let more = rows.iter().enumerate().skip(i + 1).filter(|(_, r)| r.goes_with(row));
        let mut all: Vec<(usize, &Row)> = [(i, row)].into_iter().chain(more).collect();
        all.sort_by_key(|(_, r)| numbered(&r.name).and_then(|(_, n, _)| n.parse::<u64>().ok()));
        said.extend(all.iter().map(|(i, _)| *i));
        let names: Vec<&str> = all.iter().map(|(_, r)| r.name.as_str()).collect();
        md += &format!("- {what}{}", ranges(&names, "`").join(", "));
        let mut first: Vec<&str> = all.iter().filter_map(|(_, r)| r.first.as_deref()).collect();
        // (One for all that start alike.)
        if first.windows(2).all(|w| w[0] == w[1]) {
            first.truncate(1);
        }
        if !first.is_empty() {
            md += &format!(" = {}", line_of(&first.join(", ")));
        }
        let sep = if row.first.is_some() { " -" } else { ":" };
        if !row.does.is_empty() {
            md += &format!("{sep} {}", row.does);
        }
        md += "\n";
    }
    md
}

/// Names, those that are numbered in a row as one: `lamp_1..lamp_8`.
fn ranges(names: &[&str], quote: &str) -> Vec<String> {
    let next = |a: &str, b: &str| match (numbered(a), numbered(b)) {
        (Some((a, n, x)), Some((b, m, y))) => {
            let (n, m) = (n.parse::<u64>().ok(), m.parse::<u64>().ok());
            (a, x) == (b, y) && m.is_some() && n.and_then(|n| n.checked_add(1)) == m
        }
        _ => false,
    };
    let mut runs: Vec<(&str, &str, usize)> = Vec::new();
    for name in names {
        match runs.last_mut() {
            Some((_, last, count)) if next(last, name) => (*last, *count) = (name, *count + 1),
            _ => runs.push((name, name, 1)),
        }
    }
    let said = |(first, last, count): (&str, &str, usize)| match count {
        1 => vec![format!("{quote}{first}{quote}")],
        2 => vec![format!("{quote}{first}{quote}"), format!("{quote}{last}{quote}")],
        _ => vec![format!("{quote}{first}{quote}..{quote}{last}{quote}")],
    };
    runs.into_iter().flat_map(said).collect()
}

/// Whether a text has a name: by itself, no part of another one.
fn names_it(text: &str, name: &str) -> bool {
    let part = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    text.match_indices(name)
        .any(|(i, _)| !part(text[..i].chars().next_back()) && !part(text[i + name.len()..].chars().next()))
}

impl Told<'_> {
    /// Whether the kind says of a setting just what the part does.
    fn so(&self, name: &str, does: &str) -> bool {
        self.0.is_some_and(|(_, k)| k.docs.get(name).is_some_and(|d| d == does))
    }

    /// Whether the notes of the kind name something.
    fn noted(&self, name: &str) -> bool {
        self.0.is_some_and(|(_, k)| k.notes.iter().any(|n| names_it(n, name)))
    }

    fn list(&self, which: impl Fn(&Kind) -> &Vec<String>, name: &str) -> bool {
        self.0.is_some_and(|(_, k)| which(k).iter().any(|n| n == name))
    }
}

/// What a part's kind says, if it is of one: its name and it.
struct Told<'a>(Option<(&'a str, &'a Kind)>);

/// The page of a kind: its notes, and all it names that it isn't quiet about.
pub(super) fn kind(pack: &Pack, name: &str, k: &Kind) -> String {
    let mut md = format!("\n## {}:{name}\n{}\n", pack.name(), line_of(&k.about));
    for n in &k.notes {
        md += &format!("- {}\n", line_of(n));
    }
    let docs = k.docs.iter().filter(|(n, _)| !k.quiet.contains(n));
    let (inputs, others): (Vec<_>, Vec<_>) = docs.partition(|(n, _)| k.inputs.contains(n));
    let row = |(n, does): (&String, &String)| Row::new(n, k.params.get(n), does);
    md += &lines("input ", &inputs.into_iter().map(row).collect::<Vec<Row>>());
    md += &lines("", &others.into_iter().map(row).collect::<Vec<Row>>());
    let said = |names: &[String], of: &str| -> Vec<String> {
        let said = names.iter().filter(|n| !k.quiet.contains(&format!("{of}{n}")));
        said.cloned().collect()
    };
    let listed = |names: &[String]| ranges(&names.iter().map(String::as_str).collect::<Vec<&str>>(), "").join(", ");
    let (presets, points, bones) = (said(&k.presets, ""), said(&k.points, ""), said(&k.bones, "turn_"));
    if !presets.is_empty() {
        md += &format!("- presets: {}\n", listed(&presets));
    }
    if !points.is_empty() {
        md += &format!("- points: {}\n", listed(&points));
    }
    if !k.bones.is_empty() {
        md += &format!("- and everything `rig` takes (the op `rig`)\n{}", acts());
    }
    if !bones.is_empty() {
        md += &format!("- bones (`turn_<bone>` degrees): {}\n", listed(&bones));
    }
    md + &limbs(&bones)
}

/// The page of a part: what it has that its kind doesn't tell.
pub(super) fn part(pack: &Pack, asked: &str, part: &Part) -> String {
    let (c, a) = (&part.component, &part.about);
    let told = Told(pack.manifest.kinds.get_key_value(&a.kind).map(|(n, k)| (n.as_str(), k)));
    let says = |k: &str| a.docs.get(k).map_or("", String::as_str);
    let own_ports: Vec<String> = (c.inputs.iter().filter(|p| !told.so(p, says(p))))
        .map(|p| {
            if c.optional.contains(p) {
                format!("[{p}]")
            } else {
                p.clone()
            }
        })
        .collect();
    let ports = match own_ports.is_empty() {
        true => String::new(),
        false => format!("({})", own_ports.join(", ")),
    };
    let mut md = format!("\n## {}:{asked}{ports}\n{}\n", pack.name(), line_of(&a.about));
    if let Some(now) = pack.renamed(asked) {
        md += &format!("It is called `{now}` now.\n");
    }
    md += &where_it_draws(pack, c, a.bounds);
    // Its inputs, colors and settings: those its kind says the same of are
    // only named where they are something else at first.
    let (mut common, mut here): (Vec<&str>, Vec<String>) = Default::default();
    let (mut inputs, mut rows, mut colors): (Vec<Row>, Vec<Row>, Vec<String>) = Default::default();
    for p in &c.inputs {
        match told.so(p, says(p)) {
            true => common.push(p),
            false if says(p).is_empty() => {}
            false => inputs.push(Row::new(p, None, says(p))),
        }
    }
    for (k, v) in c.params.iter().filter(|(k, _)| !is_own(k)) {
        let (does, first) = (says(k), written(v));
        let same = told.so(k, does);
        if does.starts_with(SET_BY) {
            continue;
        }
        // (Where it goes at first is only told where that isn't (0, 0), at
        // its own size.)
        if does.is_empty() && PLACING.contains(&k.as_str()) {
            let usual = match k.as_str() {
                "scale" => ["1", "[1,1]"],
                _ => ["0", "[0,0]"],
            };
            if !usual.contains(&first.as_str()) && first != "false" {
                rows.push(Row::new(k, Some(v), does));
            }
            continue;
        }
        if same {
            common.push(k);
        }
        if first.starts_with('#') {
            let does = if same {
                String::new()
            } else {
                format!(" {}", line_of(does))
            };
            colors.push(format!("`{k}` {first}{does}").trim_end().to_string());
        } else if !same {
            rows.push(Row::new(k, Some(v), does));
        } else if told.0.is_some_and(|(_, kind)| kind.params.get(k) != Some(v)) {
            here.push(format!("`{k}` = {}", line_of(&first)));
        }
    }
    md += &lines("input ", &inputs);
    md += &lines("", &rows);
    if !colors.is_empty() {
        md += &format!("- colors: {}\n", colors.join("; "));
    }
    md += &presets(c, says(PRESET), &told);
    md += &rest(c, a.docs.keys(), &told);
    md += &across(c);
    if let Some(held) = &c.held {
        let at = if c.points.contains_key(GRIP) {
            format!(", at its `{GRIP}`")
        } else {
            String::new()
        };
        md += &format!("- in a hand it is held as a `{held}`{at}\n");
    }
    md += &points(c, a.bounds, &told);
    md + &as_its_kind(pack, c, &told, &common, &here)
}

/// Its size, and which of what every part takes it doesn't.
fn where_it_draws(pack: &Pack, c: &Component, bounds: Option<[f64; 4]>) -> String {
    let mut all: Vec<String> = Vec::new();
    if let Some([l, t, r, b]) = bounds {
        let (w, h) = (r - l, b - t);
        all.push(format!("{w:.0}x{h:.0} px, from [{l:.0}, {t:.0}] to [{r:.0}, {b:.0}]"));
    }
    let rest = goes_on(pack, c, DEEPEST);
    let not: Vec<String> = (PLACING.iter())
        .filter(|k| !c.params.contains_key(**k) && !rest.contains(**k))
        .map(|k| format!("`{k}`"))
        .collect();
    if !not.is_empty() {
        all.push(format!("takes no {}", not.join(", ")));
    }
    match all.is_empty() {
        true => String::new(),
        false => format!("{}.\n", all.join("; ")),
    }
}

/// The settings a part has no name for, but takes: those of its `rest` node,
/// an op, or another part and what that takes.
fn goes_on(pack: &Pack, c: &Component, deep: usize) -> BTreeSet<String> {
    let Some(n) = c.rest.as_ref().and_then(|r| c.nodes.get(r)).filter(|_| deep > 0) else {
        return BTreeSet::new();
    };
    let Some((_, part)) = split(&n.op).filter(|(of, _)| *of == pack.name()) else {
        return takes(&n.op).into_iter().collect();
    };
    let Ok(part) = pack.read(part) else {
        return BTreeSet::new();
    };
    let own = part.component.params.keys().cloned();
    own.chain(goes_on(pack, &part.component, deep - 1)).collect()
}

/// The settings of an op that comes with ultrafast.
fn takes(op: &str) -> Vec<String> {
    let vocabulary = crate::schema::vocabulary();
    let ops = vocabulary.as_array().into_iter().flatten();
    let params = ops
        .filter(|o| o["op"] == op)
        .filter_map(|o| o["params"].as_array())
        .flatten();
    params.filter_map(|p| p["name"].as_str().map(String::from)).collect()
}

/// Its presets, by what is said of them, and those that says nothing of.
fn presets(c: &Component, says: &str, told: &Told) -> String {
    let own: Vec<&str> = (c.presets.keys().map(String::as_str))
        .filter(|p| !is_own(p) && !told.list(|k| &k.presets, p))
        .collect();
    let says = if told.so(PRESET, says) { "" } else { says };
    if own.is_empty() && says.is_empty() {
        return String::new();
    }
    let rest: Vec<&str> = own.iter().copied().filter(|p| !names_it(says, p)).collect();
    let (none_told, all_told) = (rest.len() == own.len(), rest.is_empty());
    let rest = ranges(&rest, "").join(", ");
    let says = line_of(says);
    let all = match says.is_empty() {
        true => format!("one or several of {rest}"),
        false if all_told => format!("one or several: {says}"),
        false if none_told => format!("one or several of {rest}: {says}"),
        false => format!("one or several: {says}; also {rest}"),
    };
    format!("- `{PRESET}`: {all}\n")
}

/// What the node takes that gets the settings the part has no name for: of a
/// figure what it does, and its poses and bones that nobody told of.
fn rest<'a>(c: &Component, described: impl Iterator<Item = &'a String>, told: &Told) -> String {
    let Some(n) = c.rest.as_ref().and_then(|r| c.nodes.get(r)) else {
        return String::new();
    };
    let figures = told.0.is_some_and(|(_, k)| !k.bones.is_empty());
    let mut md = match n.op == "rig" && figures {
        true => String::new(),
        false => format!("- and everything `{0}` takes (the op `{0}`)\n", n.op),
    };
    if n.op != "rig" {
        return md;
    }
    if !figures {
        md += &acts();
    }
    let described: BTreeSet<&String> = described.collect();
    let (poses, bones) = poses_and_bones(n);
    // (How it stands while nothing poses it is no pose to ask for.)
    let is_rest = |p: &String| {
        let mut all = n
            .items
            .iter()
            .filter(|i| matches!(i.params.get("pose"), Some(Param::Text(t)) if t == p));
        all.any(|i| matches!(i.params.get("rest"), Some(Param::Bool(true))))
    };
    let poses: Vec<String> = (poses.into_iter())
        .filter(|p| {
            let k = format!("pose_{p}");
            !described.contains(&k) && !told.noted(&k) && !is_rest(p)
        })
        .collect();
    if !poses.is_empty() {
        md += &format!("- poses (`pose_<name>`, 0..1, several add up): {}\n", poses.join(", "));
    }
    let bones: Vec<String> = bones.into_iter().filter(|b| !told.list(|k| &k.bones, b)).collect();
    if !bones.is_empty() {
        md += &format!("- bones (`turn_<bone>` degrees): {}\n", bones.join(", "));
    }
    md + &limbs(&bones)
}

/// How wide it is at some of its points: a table for what stands on it, a
/// head for a hat.
fn across(c: &Component) -> String {
    let mut all: Vec<(String, Vec<&str>)> = Vec::new();
    for (name, size) in &c.sizes {
        let size = format!("{size:.0}");
        match all.iter_mut().find(|(s, _)| *s == size) {
            Some((_, names)) => names.push(name),
            None => all.push((size, vec![name])),
        }
    }
    let said: Vec<String> = all
        .iter()
        .map(|(size, names)| format!("{} {size}", ranges(names, "").join(", ")))
        .collect();
    match said.is_empty() {
        true => String::new(),
        false => format!("- px across there: {}\n", said.join("; ")),
    }
}

/// Its points: where those are that stay, the names of those that go with
/// something, and of the edges any drawing has.
fn points(c: &Component, bounds: Option<[f64; 4]>, told: &Told) -> String {
    let near = |a: f64, b: f64| (a - b).abs() < 1.5;
    let is_edge = |name: &str, [x, y]: [f64; 2]| {
        let Some([l, t, r, b]) = bounds else { return false };
        match name {
            "foot" => near(x, 0.0) && near(y, 0.0),
            "left" => near(x, l),
            "right" => near(x, r),
            "top" => near(y, t),
            "middle" => near(x, (l + r) / 2.0) && near(y, (t + b) / 2.0),
            _ => false,
        }
    };
    let (mut still, mut moving, mut edges): (Vec<String>, Vec<&str>, Vec<&str>) = Default::default();
    let own = c
        .points
        .iter()
        .filter(|(k, _)| !is_own(k) && !told.list(|k| &k.points, k));
    for (name, p) in own {
        match (p.on.is_some(), p.along.is_some()) {
            (true, _) => moving.push(name),
            (false, true) => still.push(format!("{name} (a line)")),
            (false, false) if is_edge(name, p.at) => edges.push(name),
            (false, false) => still.push(format!("{name} [{:.0}, {:.0}]", p.at[0], p.at[1])),
        }
    }
    let mut all = Vec::from_iter((!still.is_empty()).then(|| still.join(", ")));
    if !moving.is_empty() {
        all.push(format!("that go with it: {}", ranges(&moving, "").join(", ")));
    }
    if !edges.is_empty() {
        all.push(edges.join(", "));
    }
    match all.is_empty() {
        true => String::new(),
        false => format!("- points: {}\n", all.join("; ")),
    }
}

/// What it has as all of its kind do, and what it hasn't.
fn as_its_kind(pack: &Pack, c: &Component, told: &Told, common: &[&str], here: &[String]) -> String {
    let Some((name, k)) = told.0 else {
        return String::new();
    };
    // (What nobody needs to know is no news when it is missing, either.)
    let is_told = |n: &String| !k.quiet.contains(n) || told.noted(n);
    let has = |n: &&String| *n == PRESET || c.params.contains_key(*n) || c.inputs.contains(*n);
    let lacks = k.docs.keys().filter(|n| !has(n) && is_told(n));
    let mut lacks: Vec<&str> = lacks.map(String::as_str).collect();
    let quoted = |names: &[&str]| ranges(names, "`").join(", ");
    let page = format!("`{}:{name}` (a page like this one, for all of them)", pack.name());
    if common.is_empty() && !lacks.is_empty() {
        return format!("- how its kind is used is told in {page}; its settings are its own\n");
    }
    let mut md = match lacks.len() > common.len() {
        false => format!("- and all that is told in {page}"),
        true => {
            lacks.clear();
            format!("- and of what is told in {page}: {}", quoted(common))
        }
    };
    for name in others_it_lacks(c, k) {
        if !lacks.contains(&name) {
            lacks.push(name);
        }
    }
    if !lacks.is_empty() {
        md += &format!(", but not {}", quoted(&lacks));
    }
    if !here.is_empty() {
        md += &format!("; at first {}", here.join(", "));
    }
    md + "\n"
}

/// The presets, points, poses and bones that the page of its kind tells of
/// and it hasn't.
fn others_it_lacks<'a>(c: &Component, k: &'a Kind) -> Vec<&'a str> {
    let is_told = |n: &&String| !k.quiet.contains(*n) || k.notes.iter().any(|note| names_it(note, n));
    let presets = k.presets.iter().filter(|n| !c.presets.contains_key(*n));
    let points = k.points.iter().filter(|n| !c.points.contains_key(*n));
    let mut out: Vec<&str> = presets.chain(points).filter(is_told).map(String::as_str).collect();
    if !k.bones.is_empty() {
        let figure = c.rest.as_ref().and_then(|r| c.nodes.get(r)).filter(|n| n.op == "rig");
        let (poses, bones) = figure.map(poses_and_bones).unwrap_or_default();
        let listed = k
            .bones
            .iter()
            .filter(|b| !bones.contains(*b) && !k.quiet.contains(&format!("turn_{b}")));
        out.extend(listed.map(String::as_str));
        let by_part = |w: &&str| {
            let of = [("pose_", &poses), ("turn_", &bones), ("reach_", &bones)];
            let named = of.iter().find_map(|(what, have)| Some((w.strip_prefix(what)?, have)));
            named.is_some_and(|(n, have)| !n.is_empty() && !have.iter().any(|h| h == n))
        };
        let word = |c: char| c.is_alphanumeric() || c == '_';
        let words = k.notes.iter().flat_map(|n| n.split(move |c| !word(c)));
        out.extend(words.filter(by_part));
    }
    out.retain(|n| !c.params.contains_key(*n));
    out
}
