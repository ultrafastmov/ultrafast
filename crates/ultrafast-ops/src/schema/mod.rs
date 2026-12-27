//! Machine-readable op vocabulary: every op's ports and params with types,
//! defaults and meaning. Agents read it (`ultrafast ops`, the live `ops` request)
//! and `ultrafast check` uses it to flag misspelled or mistyped params.

mod build;
mod combine;
mod draw;
mod effects;
mod film;
mod keys;
mod light;
mod rig;
mod simulate;
mod snap;
mod three;

use serde_json::{Value, json};
use ultrafast_graph::{Component, Document, Node, Param};

/// (name, type, default, description)
type P = (&'static str, &'static str, &'static str, &'static str);

const PLACEMENT: &[P] = &[
    ("position", "vec2", "[0,0]", "where the anchor lands, px"),
    ("anchor", "vec2", "[0,0]", "pivot in the node's own space, px"),
    ("scale", "vec2|number", "[1,1]", "scale around the anchor"),
    ("rotation", "number", "0", "degrees, clockwise"),
];

const STROKE: &[P] = &[
    ("stroke", "number", "0", "stroke width px; 0 fills"),
    ("join", "enum(miter|round|bevel)", "miter", "stroke joins"),
    ("cap", "enum(butt|round|square)", "butt", "stroke caps"),
    ("dash", "number[]", "", "dash pattern [on, off, ...] px"),
    ("dash_offset", "number", "0", "dash phase px"),
];

struct OpSchema {
    name: &'static str,
    summary: &'static str,
    ports: &'static [&'static str],
    params: &'static [P],
    /// Shared param groups appended to `params`.
    extra: &'static [&'static [P]],
    /// What its items take, besides `id` (none: it takes no items). A type
    /// of `node` names a node (`source`, `with`), `nodes` several (`sounds`).
    items: &'static [P],
}

const GRADIENT: &[P] = &[
    ("kind", "enum(linear|radial|conic)", "linear", "gradient shape"),
    ("a", "color", "", "start color (with b: a two-stop gradient)"),
    ("b", "color", "", "end color"),
    (
        "stops",
        "text|number[]",
        "",
        "\"0:#ff0000, 1:#0000ff\" or [pos,r,g,b,a,...], up to 8",
    ),
    (
        "space",
        "enum(linear|srgb)",
        "linear",
        "interpolation space; srgb matches CSS/Figma",
    ),
    ("start", "vec2", "[0,0]", "linear: start point px"),
    ("end", "vec2", "[0,h]", "linear: end point px"),
    ("center", "vec2", "frame center", "radial/conic center px"),
    ("radius", "number", "max(w,h)/2", "radial radius px"),
    ("angle", "number", "0", "conic start angle, degrees"),
    (
        "steps",
        "number",
        "0",
        "2+: that many flat bands instead of a smooth blend",
    ),
];

/// Every op, by family, in the order agents read them.
const FAMILIES: &[&[OpSchema]] = &[
    draw::OPS,
    combine::OPS,
    film::OPS,
    snap::OPS,
    three::OPS,
    simulate::OPS,
    effects::OPS,
    build::OPS,
];

/// Ops only some films use, by pack: known like any other, and left out of
/// the list agents read first.
const PACKS: &[(&str, &[OpSchema])] = &[
    ("illustrated", light::OPS),
    ("illustrated", effects::PACK),
    ("illustrated", rig::OPS),
];

fn schemas() -> impl Iterator<Item = &'static OpSchema> {
    FAMILIES
        .iter()
        .copied()
        .chain(PACKS.iter().map(|(_, ops)| *ops))
        .flatten()
}

/// The pack `op` is in.
fn pack_of(op: &str) -> Option<&'static str> {
    let in_pack = |ops: &[OpSchema]| ops.iter().any(|s| s.name == op);
    PACKS.iter().find(|(_, ops)| in_pack(ops)).map(|(name, _)| *name)
}

fn find(op: &str) -> Option<&'static OpSchema> {
    schemas().find(|s| s.name == op)
}

/// Params whose animation changes how a node looks without moving anything
/// on screen (opacities, colors, grades, light levels): motion blur does
/// not sample them.
pub fn moves_nothing(op: &str, param: &str) -> bool {
    match (op, param) {
        (_, "opacity" | "glyph_opacity") | ("adjust" | "levels", _) | ("lut" | "invert" | "relight", "amount") => true,
        ("light", "intensity") | ("render3d", "ambient") | ("raymarch", "light_intensity" | "exposure") => true,
        _ => find(op).is_some_and(|s| {
            s.params
                .iter()
                .chain(s.extra.iter().flat_map(|e| e.iter()))
                .any(|p| p.0 == param && p.1 == "color")
        }),
    }
}

/// Params that are a point of what their node is drawn in.
const POINTS: &[&str] = &[
    "position", "center", "origin", "sun", "pole", "start", "end", "look", "light", "foot", "seat",
];

/// Whether param `k` of `op` is a point.
pub fn is_point(op: &str, k: &str) -> bool {
    // (Where what a figure does goes, by name.)
    if op == "rig" && k.starts_with(ultrafast_graph::rig::GOES) {
        return true;
    }
    let reaches = k.starts_with("reach_") && !k.starts_with("reach_mix_") && !k.starts_with("reach_at_");
    (POINTS.contains(&k) || reaches) && find(op).and_then(|s| op_param(s, k)).is_some_and(|p| p.1 == "vec2")
}

/// Points read only once, as the film is laid out.
const READ_ONCE: &[(&str, &str)] = &[
    ("block", "position"),
    ("captions", "position"),
    ("code", "position"),
    ("lightning", "start"),
    ("lightning", "end"),
    ("splashes", "start"),
    ("splashes", "end"),
    ("stack", "position"),
    ("transition", "center"),
];

/// Whether point `k` of `op` can follow another.
pub fn can_follow(op: &str, k: &str) -> bool {
    is_point(op, k) && !READ_ONCE.contains(&(op, k))
}

pub use ultrafast_graph::snap::may_name;

fn all_params(s: &OpSchema) -> impl Iterator<Item = &'static P> {
    s.params.iter().chain(s.extra.iter().flat_map(|g| g.iter()))
}

/// The op's entry for param `k`, counting the numbered families (`u0` to
/// `u15`, `k0` to `k4`) and `axis_<tag>`.
fn op_param(s: &OpSchema, k: &str) -> Option<&'static P> {
    all_params(s).find(|p| {
        p.0 == k
            || (k.starts_with('u') && p.0 == "u0" && k[1..].parse::<u8>().is_ok_and(|i| i < 16))
            || (k.starts_with('k') && p.0 == "k0" && k[1..].parse::<u8>().is_ok_and(|i| i < 5))
            || (k.starts_with("axis_") && p.0 == "axis_<tag>" && (6..=9).contains(&k.len()))
            // (A name with a `*` stands for any: `turn_*`.)
            || p.0.strip_suffix('*').is_some_and(|stem| k.len() > stem.len() && k.starts_with(stem))
    })
}

/// What is wrong with an item of an op that takes them: the key, why, and
/// how bad it is.
fn item_problems(s: &OpSchema, item: &ultrafast_graph::Item) -> Vec<(String, String, &'static str)> {
    let mut out = Vec::new();
    let takes = |k: &str| s.items.iter().find(|p| p.0 == k);
    for (k, _) in item.sources() {
        if takes(k).is_none() {
            out.push((k.to_string(), format!("`{}` items take no `{k}`", s.name), "warning"));
        }
    }
    for (k, v) in &item.params {
        // (Names with a `*` stand for any: `turn_*`.)
        let known = takes(k).or_else(|| {
            s.items
                .iter()
                .find(|p| p.0.strip_suffix('*').is_some_and(|stem| k.starts_with(stem)))
        });
        match known {
            None => {
                let near = s
                    .items
                    .iter()
                    .map(|p| p.0)
                    .min_by_key(|n| edit_distance(n, k))
                    .filter(|n| edit_distance(n, k) <= 3)
                    .map(|n| format!(" (did you mean `{n}`?)"))
                    .unwrap_or_default();
                out.push((
                    k.clone(),
                    format!("`{}` items take no `{k}`{near}; it is ignored", s.name),
                    "warning",
                ));
            }
            Some(p) => {
                if let Param::Expr { expr } = v {
                    out.extend(expr.errors().into_iter().map(|e| (k.clone(), e, "error")));
                }
                if !matches!(v, Param::Text(t) if t.starts_with('$'))
                    && !v.uses_cues(k)
                    && let Some((severity, msg)) = type_mismatch(p, v)
                {
                    out.push((k.clone(), msg, severity));
                }
            }
        }
    }
    out
}

/// The component `op` names: the document's own, else a builtin.
fn component<'a>(doc: &'a Document, op: &str) -> Option<&'a ultrafast_graph::Component> {
    doc.components.get(op).or_else(|| {
        crate::builtins::components()
            .iter()
            .find(|(n, _)| n == op)
            .map(|(_, c)| c)
    })
}

/// Why a node whose op is `op` takes no param `k`, with the nearest it
/// does take (what [`check`] warns), or `None` when it takes `k` or `op`
/// is unknown.
pub fn unknown_param(doc: &Document, op: &str, k: &str) -> Option<String> {
    let hint = |names: &mut dyn Iterator<Item = &str>| {
        names
            .min_by_key(|n| edit_distance(n, k))
            .filter(|n| edit_distance(n, k) <= 3)
            .map(|n| format!(" (did you mean `{n}`?)"))
            .unwrap_or_default()
    };
    if let Some(c) = component(doc, op) {
        // Declared, or used as `$k` inside: every param an instance sets
        // reaches its nodes.
        if c.params.contains_key(k)
            || (k == ultrafast_graph::settings::PRESET && !c.presets.is_empty())
            || c.reads().contains(k)
        {
            return None;
        }
        // Or taken by the node the rest goes to.
        let rest = c.rest.as_ref().and_then(|r| c.nodes.get(r));
        if let Some(n) = rest.filter(|n| n.op != op) {
            unknown_param(doc, &n.op, k)?;
        }
        let of_rest = rest.and_then(|n| find(&n.op));
        let of_rest = of_rest
            .into_iter()
            .flat_map(|s| all_params(s).map(|p| p.0.trim_end_matches('*')));
        if k == "do" && rest.is_some_and(|n| n.op == "rig") {
            return Some(format!("param `do`: {}", ultrafast_graph::rig::NOT_A_PARAM));
        }
        return Some(format!(
            "component `{op}` has no param `{k}`{}",
            hint(&mut c.params.keys().map(String::as_str).chain(of_rest))
        ));
    }
    let s = find(op)?;
    if k == "do" && op == "rig" {
        return Some(format!("param `do`: {}", ultrafast_graph::rig::NOT_A_PARAM));
    }
    op_param(s, k)
        .is_none()
        .then(|| format!("`{op}` has no param `{k}`{}", hint(&mut all_params(s).map(|p| p.0))))
}

/// The full vocabulary as JSON.
pub fn vocabulary() -> Value {
    let mut ops: Vec<Value> = schemas()
        .map(|s| {
            let param = |(n, ty, d, desc): &P| json!({ "name": n, "type": ty, "default": d, "doc": desc });
            let mut op = json!({
                "op": s.name,
                "summary": s.summary,
                "ports": s.ports,
                "params": all_params(s).map(param).collect::<Vec<_>>(),
            });
            if !s.items.is_empty() {
                op["items"] = s.items.iter().map(param).collect();
            }
            if let Some(pack) = pack_of(s.name) {
                op["pack"] = json!(pack);
            }
            op
        })
        .collect();
    for (name, c) in crate::builtins::components() {
        ops.push(json!({
            "op": name,
            "summary": crate::builtins::summary(name),
            "ports": c.inputs,
            "params": c
                .params
                .iter()
                .map(|(k, v)| {
                    let v = serde_json::to_value(v).unwrap();
                    // A builtin's params are its defaults; their form says the type.
                    let ty = match &v {
                        Value::Number(_) => "number",
                        Value::Bool(_) => "bool",
                        Value::String(s) if s.starts_with('#') => "color",
                        Value::String(_) => "text",
                        Value::Array(a) if a.len() == 2 => "vec2",
                        Value::Array(_) => "vector",
                        _ => "animated",
                    };
                    let default = match &v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    json!({ "name": k, "type": ty, "default": default })
                })
                .collect::<Vec<_>>(),
        }));
    }
    json!(ops)
}

/// A problem found by [`check`].
#[derive(Debug, Clone)]
pub struct Issue {
    pub node: String,
    pub severity: &'static str,
    pub message: String,
}

/// What to say about a node key (or `timing.` key) the format doesn't have,
/// which reading the document dropped.
pub fn unread_message(doc: &Document, u: &ultrafast_graph::UnreadKey) -> String {
    let near = |names: &[&str], k: &str| {
        names
            .iter()
            .min_by_key(|n| edit_distance(n, k))
            .filter(|n| edit_distance(n, k) <= 2)
            .map(|n| n.to_string())
    };
    let node = match u.node.split_once('/') {
        Some((c, id)) => doc.components.get(c).and_then(|c| c.nodes.get(id)),
        None => doc.nodes.get(&u.node),
    };
    if let Some(k) = u.key.strip_prefix("timing.") {
        if matches!(k, "duration" | "length" | "dur") {
            let t = node.and_then(|n| n.timing);
            return match (t.and_then(|t| t.in_point), t.and_then(|t| t.out_point)) {
                (_, Some(_)) => format!("`timing` has no `{k}`; it is ignored (the window is `in` to `out`)"),
                (Some(_), None) => format!(
                    "`timing` has no `{k}`, so this node stays on from `in` to the end: give it `out` too (where \
                     it ends, in its parent's seconds)"
                ),
                (None, None) => format!(
                    "`timing` has no `{k}`, so this node has no window and shows from the start: give it `in` \
                     and `out` instead, in its parent's seconds (from 0.5 s for 3 s: \
                     {{\"in\": 0.5, \"out\": 3.5, \"offset\": 0.5}})"
                ),
            };
        }
        let hint = match k {
            "start" | "begin" | "from" => Some("in".to_string()),
            "end" | "stop" | "until" | "to" => Some("out".to_string()),
            "delay" | "at" => Some("offset".to_string()),
            "rate" => Some("speed".to_string()),
            _ => near(ultrafast_graph::TIMING_KEYS, k),
        };
        let hint = hint.map(|n| format!(" (did you mean `{n}`?)")).unwrap_or_default();
        return format!(
            "`timing` has no `{k}`{hint}; it is ignored. Timing takes `in` and `out` (a window, in its parent's \
             seconds), `offset`, `speed` and `loop`"
        );
    }
    let k = u.key.as_str();
    let op = node.map(|n| n.op.as_str()).unwrap_or("");
    if find(op).is_some_and(|s| op_param(s, k).is_some()) {
        return format!("`{k}` is a param of `{op}`: put it in `params`; here it is ignored");
    }
    let hint = near(ultrafast_graph::NODE_KEYS, k)
        .map(|n| format!(" (did you mean `{n}`?)"))
        .unwrap_or_default();
    format!("a node has no `{k}`{hint}; it is ignored. A node has `op`, `params`, `inputs`, `items` and `timing`")
}

/// The node that takes what `c` lists no setting for, through the components
/// in between.
fn rest_node<'a>(doc: &'a Document, c: &'a Component) -> Option<&'a Node> {
    let mut node = c.nodes.get(c.rest.as_ref()?)?;
    for _ in 0..32 {
        let Some(inner) = component(doc, &node.op) else {
            return Some(node);
        };
        node = inner.nodes.get(inner.rest.as_ref()?)?;
    }
    None
}

/// What a node gives a component, with each preset it may name: in a
/// component, its `preset` may be a setting, which has a default and what
/// the component's own presets say.
fn given_presets(doc: &Document, prefix: &str, node: &Node) -> Vec<std::collections::BTreeMap<String, Param>> {
    use ultrafast_graph::settings::{PRESET, named};
    let mut params = node.params.clone();
    let Some(Param::Text(s)) = params.get(PRESET) else {
        return vec![params];
    };
    let Some(setting) = named(s) else { return vec![params] };
    let own = doc.components.get(prefix.trim_end_matches('/'));
    let said = own.into_iter().flat_map(|c| {
        let presets = c.presets.values().filter_map(|p| p.get(setting));
        c.params.get(setting).into_iter().chain(presets)
    });
    let said: Vec<Param> = said
        .filter(|v| !matches!(v, Param::Text(s) if named(s).is_some()))
        .cloned()
        .collect();
    params.remove(PRESET);
    let mut out = vec![params.clone()];
    for v in said {
        out.push(
            params
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .chain([(PRESET.to_string(), v)])
                .collect(),
        );
    }
    out
}

/// What is wrong with the items an instance gives its component, and how bad
/// it is: they are things a figure does, and poses, and say what a figure's
/// own do.
fn given_items(doc: &Document, c: &Component, node: &Node) -> Vec<(String, String, &'static str)> {
    let to = rest_node(doc, c).and_then(|to| Some((to, find(&to.op).filter(|s| !s.items.is_empty())?)));
    if node.items.is_empty() && !to.is_some_and(|(to, _)| to.op == "rig") {
        return Vec::new();
    }
    let Some((to, schema)) = to else {
        let why = format!("`{}` takes no `items`; they are ignored", node.op);
        return vec![(String::new(), why, "warning")];
    };
    let mut out = Vec::new();
    for (place, item) in node.items.iter().enumerate() {
        let does = item.params.contains_key("do") || item.params.contains_key("pose");
        if item.sources().next().is_some() || !does {
            out.push((
                format!("#{}", item.name(place)),
                format!(
                    "an item of `{}` says what it does (`do`) or a `pose`, and shows no node",
                    node.op
                ),
                "warning",
            ));
        }
    }
    if !out.is_empty() {
        return out;
    }
    let mut with = to.clone();
    with.items.extend(node.items.iter().cloned());
    // (What it is told as a whole: in a setting of the component's that is
    // the figure's own, or in one that the component doesn't know.)
    for (k, v) in &node.params {
        let its = |p: &Param| matches!(p, Param::Text(s) if s.strip_prefix('$') == Some(k));
        if to.params.get(k).map_or(!c.params.contains_key(k), its) {
            with.params.insert(k.clone(), v.clone());
        }
    }
    for (place, item) in node.items.iter().enumerate() {
        for (k, why, severity) in item_problems(schema, item) {
            // (What it can do, and its poses, are said below.)
            if !may_say(&with, item, &k, severity) && !(k == "do" && to.op == "rig") {
                out.push((format!("#{}", item.name(place)), format!("`{k}`: {why}"), severity));
            }
        }
    }
    if to.op == "rig" {
        // What its bones have to say about them, besides what they say anyway.
        let before: Vec<String> = ultrafast_graph::rig::Rig::of(to).1.into_iter().map(|w| w.why).collect();
        for w in ultrafast_graph::rig::Rig::of(&with).1 {
            if !before.contains(&w.why) {
                // (They come after its own, and one without a name goes by its
                // place.)
                let mut given = node.items.iter().enumerate();
                let at = given.find(|(i, item)| item.name(to.items.len() + i) == w.at);
                let at = at.map(|(i, item)| format!("#{}", item.name(i))).unwrap_or_default();
                out.push((at, w.why, if w.error { "error" } else { "warning" }));
            }
        }
    }
    out
}

/// Whether what `item_problems` finds wrong with `k` is right for a figure's
/// item. (A pose's are named after bones.)
fn may_say(figure: &Node, item: &ultrafast_graph::Item, k: &str, severity: &str) -> bool {
    let takes = figure.op == "rig" && ultrafast_graph::rig::Rig::takes(figure, item, k);
    takes && (severity == "warning" || ultrafast_graph::rig::Rig::is_angle(figure, item, k))
}

/// Static checks agents can run before rendering: unknown ops, misspelled
/// params (with suggestions), wrong value shapes, missing inputs, unused
/// nodes, and keys of a node or its timing that reading it dropped.
pub fn check(doc: &Document) -> Vec<Issue> {
    let mut out = Vec::new();
    // Cues are checked as they are read, and everything else with them read.
    let read;
    let doc = if doc.uses_cues() {
        // (Built-ins are only named; a document that can't flatten says why.)
        let flat = crate::builtins::with_builtins(doc).flatten_unplaced().ok();
        for (node, p) in flat.into_iter().flat_map(|f| f.cue_problems) {
            out.push(Issue {
                node,
                severity: if p.error { "error" } else { "warning" },
                message: p.message,
            });
        }
        read = doc.with_cues_read();
        &read
    } else {
        doc
    };
    if doc.uses_shots() {
        for p in doc.with_shots().problems {
            out.push(Issue {
                node: p.node,
                severity: if p.error { "error" } else { "warning" },
                message: p.message,
            });
        }
    }
    for u in &doc.unread {
        out.push(Issue {
            node: u.node.clone(),
            severity: "warning",
            message: unread_message(doc, u),
        });
    }
    // (One sample a frame is the frame drawn once: no motion blur, and none
    // for `max_samples` to add to.)
    if let Some(mb) = doc.format.motion_blur
        && mb.samples <= 1
        && mb.max_samples.is_some_and(|most| most > 1)
    {
        out.push(Issue {
            node: String::new(),
            severity: "warning",
            message: format!(
                "`format.motion_blur`: `samples` {} draws each frame once, without motion blur, and `max_samples` \
                 adds none; for blur only where things move fast, give `samples` 2 or more with `max_samples`",
                mb.samples
            ),
        });
    }
    for t in doc.pack_troubles() {
        out.push(Issue {
            node: t.node.clone(),
            severity: if t.error { "error" } else { "info" },
            message: t.message.clone(),
        });
    }
    let mut issue = |node: &str, severity: &'static str, message: String| {
        out.push(Issue {
            node: node.to_string(),
            severity,
            message,
        });
    };
    let mut graphs: Vec<(String, &std::collections::BTreeMap<String, ultrafast_graph::Node>)> =
        vec![(String::new(), &doc.nodes)];
    // (What it has from packs is checked when a pack is built.)
    for (name, c) in doc.own_components() {
        graphs.push((format!("{name}/"), &c.nodes));
        for (point, why) in c.point_problems(&|op| component(doc, op)) {
            issue(name, "error", format!("point `{point}`: {why}"));
        }
        if let Some(r) = c.rest.as_ref().filter(|r| !c.nodes.contains_key(*r)) {
            issue(name, "error", format!("`rest`: no node `{r}` in the component"));
        }
    }
    for (prefix, nodes) in graphs {
        for (id, node) in nodes {
            let path = format!("{prefix}{id}");
            if let Some((a, b)) = node.timing.and_then(|t| t.in_point.zip(t.out_point))
                && a >= b
            {
                issue(
                    &path,
                    "warning",
                    format!("its window closes ({b} s) before it opens ({a} s): it never shows"),
                );
            }
            if let Some(c) = component(doc, &node.op) {
                for k in node.params.keys() {
                    if let Some(why) = unknown_param(doc, &node.op, k) {
                        issue(&path, "warning", why);
                    }
                }
                for p in node.inputs.keys() {
                    if !c.inputs.contains(p) {
                        let have = match c.inputs.is_empty() {
                            true => "it takes none".to_string(),
                            false => format!("it takes {}", c.inputs.join(", ")),
                        };
                        issue(
                            &path,
                            "warning",
                            format!("component `{}` has no input `{p}` ({have})", node.op),
                        );
                    }
                }
                for params in given_presets(doc, &prefix, node) {
                    if let Err(why) = c.given(&params) {
                        issue(&path, "error", why);
                    }
                }
                for (at, why, severity) in given_items(doc, c, node) {
                    issue(&format!("{path}{at}"), severity, why);
                }
                continue;
            }
            let Some(schema) = find(&node.op) else {
                match ultrafast_graph::pack::split(&node.op) {
                    // (What is wrong with a pack that was looked for is said.)
                    Some(_) if doc.packs_read() => {}
                    // (A server's tools that only read a film: it is checked
                    // where it is drawn.)
                    Some((pack, _)) => issue(
                        &path,
                        "info",
                        format!("`{}`: pack `{pack}` is not looked for here", node.op),
                    ),
                    None => issue(&path, "error", format!("unknown op `{}`", node.op)),
                }
                continue;
            };
            if let Some(Param::Text(s)) = node.params.get("tones")
                && matches!(node.op.as_str(), "path" | "hand")
                && !s.starts_with('$')
                && crate::ops::tones(s).is_none()
            {
                issue(
                    &path,
                    "error",
                    format!(
                        "param `tones`: `{s}` is not three colors (base, shade, lit), as \"#a5543d #62304a #ffaa6e\""
                    ),
                );
            }
            for (k, v) in &node.params {
                if prefix.is_empty() || !matches!(v, Param::Text(s) if s.starts_with('$')) {
                    match op_param(schema, k) {
                        None => {
                            let why = unknown_param(doc, &node.op, k).unwrap_or_default();
                            issue(&path, "warning", format!("{why}; it is ignored"));
                        }
                        Some(p) => {
                            if let Param::Expr { expr } = v {
                                for e in expr.errors() {
                                    issue(&path, "error", format!("param `{k}`: {e}"));
                                }
                                for name in expr.settings().into_iter().filter(|_| prefix.is_empty()) {
                                    issue(
                                        &path,
                                        "error",
                                        format!(
                                            "param `{k}`: `${name}` is a component's setting: the document's own nodes \
                                             have none"
                                        ),
                                    );
                                }
                            }
                            // What expands before its instance's clock is known.
                            if !prefix.is_empty()
                                && matches!(v, Param::Text(_))
                                && v.uses_cues(k)
                                && matches!(node.op.as_str(), "transition" | "code" | "stack" | "clip_camera")
                            {
                                issue(
                                    &path,
                                    "error",
                                    format!(
                                        "param `{k}`: a cue can't give a `{}` its time inside a component",
                                        node.op
                                    ),
                                );
                            }
                            // (A cue inside a component is a time of its instances.)
                            // (A point's name is looked up with the rest of the film.)
                            let named = matches!(v, Param::Text(s) if may_name(s)) && can_follow(&node.op, k);
                            if !v.uses_cues(k)
                                && !named
                                && let Some((severity, mut msg)) = type_mismatch(p, v)
                            {
                                if matches!(v, Param::Text(s) if may_name(s)) && is_point(&node.op, k) {
                                    msg.push_str(&format!(
                                        "; it is read once, so it can't follow a point: a `snap` line with `what`: \"{id}\" moves all of it"
                                    ));
                                }
                                issue(&path, severity, format!("param `{k}`: {msg}"));
                            }
                            if let Some((i, t, before)) = v.key_out_of_order() {
                                issue(
                                    &path,
                                    "warning",
                                    format!(
                                        "param `{k}`: key {} (at {t} s) is written after key {i} (at {before} s): \
                                         keys play in time order, so it plays first; write them in that order",
                                        i + 1
                                    ),
                                );
                            }
                            if k == "size"
                                && GLYPH_SIZES.contains(&node.op.as_str())
                                && let Some(msg) = negative_size(v)
                            {
                                issue(&path, "error", format!("param `{k}`: {msg}"));
                            }
                        }
                    }
                }
            }
            for (place, item) in node.items.iter().enumerate() {
                let path = format!("{path}#{}", item.name(place));
                if schema.items.is_empty() {
                    issue(
                        &path,
                        "warning",
                        format!("`{}` takes no `items`; it is ignored", node.op),
                    );
                    break;
                }
                if let Some(id) = &item.id
                    && node.items[..place].iter().any(|i| i.id.as_ref() == Some(id))
                {
                    issue(
                        &path,
                        "warning",
                        format!("two items are named `{id}`: edits find the first"),
                    );
                }
                for (k, why, severity) in item_problems(schema, item) {
                    // (A pose's other keys are bones, and one may be named as
                    // another key is.)
                    let takes = node.op == "rig" && ultrafast_graph::rig::Rig::takes(node, item, &k);
                    // (And what it can do is said below, with its poses.)
                    let said =
                        severity == "warning" || k == "do" || ultrafast_graph::rig::Rig::is_angle(node, item, &k);
                    if takes && said {
                        continue;
                    }
                    issue(&path, severity, format!("`{k}`: {why}"));
                }
            }
            if node.op == "rig" {
                for w in ultrafast_graph::rig::Rig::of(node).1 {
                    let at = match w.at.as_str() {
                        "" => path.clone(),
                        item => format!("{path}#{item}"),
                    };
                    issue(&at, if w.error { "error" } else { "warning" }, w.why);
                }
            }
            if let Some(layers) = node.layers() {
                if layers.len() == 1 {
                    issue(
                        &path,
                        "warning",
                        "one layer: an `over` lists its layers bottom first, two or more".into(),
                    );
                }
            } else if schema.ports != ["*"] {
                for p in node.inputs.keys() {
                    if !schema.ports.contains(&p.as_str()) {
                        issue(
                            &path,
                            "warning",
                            format!("`{}` has no input `{p}` (ports: {:?})", node.op, schema.ports),
                        );
                    }
                }
                let optional = matches!(
                    node.op.as_str(),
                    "path" | "shader" | "raymarch" | "mesh" | "particles" | "fluid" | "feedback" | "stack" | "hand"
                );
                for p in schema.ports {
                    if (node.op.as_str(), *p) == ("instances", "behind") {
                        continue;
                    }
                    if !optional && !node.inputs.contains_key(*p) {
                        issue(&path, "error", format!("missing input `{p}`"));
                    }
                }
            }
        }
    }
    let mut unlit = lights_on_nothing(doc, &doc.nodes, "");
    for (name, c) in doc.own_components() {
        unlit.extend(lights_on_nothing(doc, &c.nodes, &format!("{name}/")));
    }
    for id in unlit {
        issue(
            &id,
            "warning",
            "no path or shape under this light: `toon` lights drawn shapes, not text, footage or shaders".into(),
        );
    }
    let mut idle = idle_clocks(doc, &doc.nodes, "");
    for (name, c) in doc.own_components() {
        idle.extend(idle_clocks(doc, &c.nodes, &format!("{name}/")));
    }
    // (A film that stamps a clock, or an ease, on everything would say it
    // thousands of times.)
    for idle in [idle, keys::of(doc)] {
        let more = idle.len().saturating_sub(IDLE_LISTED);
        for (i, (id, message)) in idle.into_iter().take(IDLE_LISTED).enumerate() {
            let and = if i + 1 == IDLE_LISTED && more > 0 {
                format!(" (and {more} more like it)")
            } else {
                String::new()
            };
            issue(&id, "warning", message + &and);
        }
    }
    if let Ok(order) = doc.reachable_topo_order() {
        let reachable: std::collections::HashSet<&String> = order.iter().collect();
        for id in doc.nodes.keys() {
            let used_elsewhere = doc
                .nodes
                .get(id)
                .is_some_and(|n| n.op == "audio" || ultrafast_graph::snap::is_list(n));
            if !reachable.contains(id) && !used_elsewhere {
                issue(id, "info", "not reachable from the output (not rendered)".into());
            }
        }
        // A timed effect (a crop, a mask, a transform...) passes its source
        // through untouched outside its window: if the source shows longer
        // than the effect, that is the uncropped, unmasked source on screen.
        // When each node can reach the screen (a hull): everything at the
        // output; a transition shows `a` only until it ends and `b` only
        // from when it starts.
        let mut reach: std::collections::HashMap<&str, (f64, f64)> = std::collections::HashMap::new();
        reach.insert(doc.output.as_str(), (0.0, doc.format.duration));
        let num = |n: &ultrafast_graph::Node, k: &str, d: f64| match n.params.get(k) {
            Some(Param::Number(v)) => *v,
            _ => d,
        };
        for id in order.iter().rev() {
            let Some(&(ra, rb)) = reach.get(id.as_str()) else {
                continue;
            };
            let node = &doc.nodes[id];
            // A timed node shows its inputs only inside its window, except the
            // one it passes through outside it.
            let window = node.timing.filter(|t| t.has_window()).map(|t| {
                (
                    t.in_point.unwrap_or(f64::NEG_INFINITY),
                    t.out_point.unwrap_or(f64::INFINITY),
                )
            });
            let through = through_port(doc, id, node);
            for (port, src) in &node.inputs {
                let (mut a, mut b) = (ra, rb);
                if let Some((wa, wb)) = window
                    && through.as_deref() != Some(port.as_str())
                {
                    a = a.max(wa);
                    b = b.min(wb);
                }
                if node.op == "transition" {
                    let at = num(node, "at", 0.0);
                    let end = at + num(node, "duration", 0.8);
                    if port == "a" {
                        b = b.min(end);
                    } else if port == "b" {
                        a = a.max(at);
                    }
                }
                if a < b {
                    let e = reach.entry(src.as_str()).or_insert((a, b));
                    *e = (e.0.min(a), e.1.max(b));
                }
            }
        }
        for id in &order {
            let node = &doc.nodes[id];
            let Some(w) = node.timing.filter(|t| t.has_window()) else {
                continue;
            };
            // Only effects that bound, place or hide their source leak when
            // they pass it through: a timed blur or grade is meant to apply
            // for a moment and leave the picture as it was.
            if !matches!(
                node.op.as_str(),
                "crop" | "mask" | "transform" | "corner_pin" | "opacity" | "tile" | "wave" | "twirl" | "displace"
            ) {
                continue;
            }
            let Some(port) = through_port(doc, id, node) else {
                continue;
            };
            let Some(src) = node.inputs.get(&port) else { continue };
            let (a, b) = visible(doc, src, 0);
            let (wa, wb) = (
                w.in_point.unwrap_or(f64::NEG_INFINITY),
                w.out_point.unwrap_or(f64::INFINITY),
            );
            // Leaks only where the effect reaches the screen.
            let (ra, rb) = reach
                .get(id.as_str())
                .copied()
                .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
            let (a, b) = (a.max(ra), b.min(rb));
            let before = a < wa - 1e-6 && a < b;
            let after = b > wb + 1e-6 && a < b;
            if before || after {
                issue(
                    id,
                    "warning",
                    format!(
                        "outside its window ({}) `{id}` passes `{src}` through as it is, and `{src}` shows {}: give `{src}` the same window, or time a composite above both",
                        span(wa, wb),
                        span(a, b)
                    ),
                );
            }
        }
    }
    out
}

/// `toon` nodes of one graph with nothing under them to light.
fn lights_on_nothing(
    doc: &Document,
    nodes: &std::collections::BTreeMap<String, ultrafast_graph::Node>,
    prefix: &str,
) -> Vec<String> {
    use std::collections::BTreeSet;
    // Whether a component draws a shape (or may: through what it expands to).
    fn draws(doc: &Document, op: &str, seen: &mut BTreeSet<String>) -> bool {
        if !seen.insert(op.to_string()) {
            return false;
        }
        component(doc, op).is_some_and(|c| c.nodes.values().any(|n| shape(doc, n, seen)))
    }
    fn shape(doc: &Document, n: &ultrafast_graph::Node, seen: &mut BTreeSet<String>) -> bool {
        match n.op.as_str() {
            "path" | "shape" => !matches!(n.params.get("toon"), Some(Param::Bool(false))),
            "svg" | "lottie" | "block" | "code" | "captions" | "rig" | "instances" | "hand" => true,
            op => draws(doc, op, seen),
        }
    }
    let mut out = Vec::new();
    for (id, n) in nodes.iter().filter(|(_, n)| n.op == "toon") {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<&str> = n.inputs.values().map(String::as_str).collect();
        let mut lit = stack.is_empty();
        while let Some(s) = stack.pop() {
            if lit || !seen.insert(s.to_string()) {
                continue;
            }
            match nodes.get(s) {
                Some(n) => {
                    lit = shape(doc, n, &mut BTreeSet::new());
                    let items = n.items.iter().flat_map(|i| i.sources().map(|(_, s)| s.as_str()));
                    stack.extend(n.inputs.values().map(String::as_str).chain(items));
                }
                // (A component's input may be anything.)
                None => lit = true,
            }
        }
        if !lit {
            out.push(format!("{prefix}{id}"));
        }
    }
    out
}

/// Clocks that change nothing are listed one by one up to this many.
const IDLE_LISTED: usize = 12;

/// Nodes of one graph whose clock (`offset`, `speed`, `loop`) changes
/// nothing: it moves a plain node's own params, not what it is laid over or
/// applied to, and it has none that change with time.
fn idle_clocks(
    doc: &Document,
    nodes: &std::collections::BTreeMap<String, ultrafast_graph::Node>,
    prefix: &str,
) -> Vec<(String, String)> {
    use std::collections::HashMap;
    use ultrafast_graph::{Node, Timing};
    let clock = |n: &Node| {
        let t = n.timing.unwrap_or_default();
        Timing {
            in_point: None,
            out_point: None,
            ..t
        }
    };
    if nodes.values().all(|n| clock(n) == Timing::default()) {
        return Vec::new();
    }
    // Reads its clock: a param that changes (or may: `$name`), a component's
    // inside, footage, sound, and whatever is built into nodes of its own.
    let ticks = |id: &str, n: &Node| {
        let moving =
            |p: &Param| p.is_animated() || (!prefix.is_empty() && matches!(p, Param::Text(s) if s.starts_with('$')));
        n.params.values().any(moving)
            || match crate::ops::resolve(id, n) {
                Ok(def) => n.op == "audio" || crate::ops::time_varying(def, n),
                Err(_) => true,
            }
    };
    // The clocks that what a node shows reads: none, one, or several.
    #[derive(Clone, Copy, PartialEq)]
    enum Shows {
        Still,
        One(Timing),
        Several,
    }
    let mut shows: HashMap<&str, Shows> = HashMap::new();
    let mut stack: Vec<(&str, bool)> = nodes.keys().map(|k| (k.as_str(), false)).collect();
    while let Some((id, ready)) = stack.pop() {
        let Some(n) = nodes.get(id) else { continue };
        if !ready {
            // (A loop is reported elsewhere; here it ends the walk.)
            if !shows.contains_key(id) {
                shows.insert(id, Shows::Still);
                stack.push((id, true));
                stack.extend(n.inputs.values().map(|s| (s.as_str(), false)));
            }
            continue;
        }
        let own = if ticks(id, n) {
            Shows::One(clock(n))
        } else {
            Shows::Still
        };
        let all = n
            .inputs
            .values()
            .filter_map(|s| shows.get(s.as_str()).copied())
            .fold(own, |a, b| match (a, b) {
                (Shows::Still, x) | (x, Shows::Still) => x,
                (a, b) if a == b => a,
                _ => Shows::Several,
            });
        shows.insert(id, all);
    }
    // Read by something on the same clock: a shot with its clock written on
    // every node of it, still or not.
    let mut stamped: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for n in nodes.values() {
        for s in n.inputs.values() {
            if nodes.get(s).is_some_and(|r| clock(r) == clock(n)) {
                stamped.insert(s);
            }
        }
    }
    let mut out = Vec::new();
    for (id, n) in nodes {
        let t = clock(n);
        if t == Timing::default() || component(doc, &n.op).is_some() || ticks(id, n) {
            continue;
        }
        let what = match () {
            _ if t.offset != 0.0 => "offset",
            _ if t.speed != 1.0 => "speed",
            _ => "loop",
        };
        let reads = shows.get(id.as_str()).copied().unwrap_or(Shows::Still);
        let window = n.timing.is_some_and(|t| t.has_window());
        let message = match reads {
            // What it shows has that clock too.
            Shows::One(c) if c == t => continue,
            Shows::One(_) | Shows::Several => format!(
                "`{what}` changes nothing here: it moves only this node's own keys, and it has none (what it shows keeps its own clock). To move all of it in time, put this timing on a `group` (its `source` is what to move)"
            ),
            Shows::Still if !window && n.inputs.is_empty() && !stamped.contains(id.as_str()) => format!(
                "`{what}` changes nothing here: none of its params change with time. `in` and `out` say when it shows"
            ),
            Shows::Still => continue,
        };
        out.push((format!("{prefix}{id}"), message));
    }
    out
}

/// The input a node shows unchanged outside its timing window: an op's pass
/// through port, or `source` for a component instance that takes one (an
/// effect: its inner nodes go inactive and pass their sources on).
fn through_port(doc: &Document, id: &str, n: &ultrafast_graph::Node) -> Option<String> {
    let component =
        doc.components.contains_key(&n.op) || crate::builtins::components().iter().any(|(name, _)| *name == n.op);
    if component {
        return n.inputs.contains_key("source").then(|| "source".to_string());
    }
    let def = crate::ops::resolve(id, n).ok()?;
    let ports = crate::ops::connected_ports(def, id, n).ok()?;
    let k = crate::ops::passthrough(def, ports.len())?;
    ports.get(k).cloned()
}

/// When a node can show anything: its own window for a generator, its
/// inputs' for effects and composites (a window on those narrows nothing:
/// outside it they pass an input through). Hulls, not exact sets.
fn visible(doc: &Document, id: &str, depth: usize) -> (f64, f64) {
    let all = (f64::NEG_INFINITY, f64::INFINITY);
    let Some(n) = doc.nodes.get(id) else { return all };
    // Generators that read images (a particle sprite, a raymarch texture,
    // 3D) show only in their own window, whatever their inputs do.
    let generator = matches!(
        n.op.as_str(),
        "particles" | "instances" | "raymarch" | "render3d" | "swarm" | "fluid" | "feedback"
    );
    let own = n
        .timing
        .filter(|t| t.has_window())
        .map(|t| {
            (
                t.in_point.unwrap_or(f64::NEG_INFINITY),
                t.out_point.unwrap_or(f64::INFINITY),
            )
        })
        .unwrap_or(all);
    if n.inputs.is_empty() || generator || depth > 64 {
        return own;
    }
    // A mask (not inverted) shows only where and when its matte does.
    let inverted = matches!(n.params.get("mode"), Some(Param::Text(m)) if m.ends_with("inverted"));
    if n.op == "mask" && !inverted {
        let empty = (f64::INFINITY, f64::NEG_INFINITY);
        let src = n
            .inputs
            .get("source")
            .map(|s| visible(doc, s, depth + 1))
            .unwrap_or(empty);
        let matte = n
            .inputs
            .get("matte")
            .map(|s| visible(doc, s, depth + 1))
            .unwrap_or(empty);
        let inside = (src.0.max(matte.0).max(own.0), src.1.min(matte.1).min(own.1));
        let mut hull = if inside.0 < inside.1 { inside } else { empty };
        // Outside its own window it passes the source through.
        let film = (0.0, doc.format.duration);
        for (a, b) in [(src.0, src.1.min(own.0)), (src.0.max(own.1), src.1)] {
            let (a, b) = (a.max(film.0), b.min(film.1));
            if a < b {
                hull = (hull.0.min(a), hull.1.max(b));
            }
        }
        return hull;
    }
    if n.op == "transition" {
        let num = |k: &str, d: f64| match n.params.get(k) {
            Some(Param::Number(v)) => *v,
            _ => d,
        };
        let at = num("at", 0.0);
        let end = at + num("duration", 0.8);
        let a = n
            .inputs
            .get("a")
            .map(|s| visible(doc, s, depth + 1))
            .unwrap_or((f64::INFINITY, f64::NEG_INFINITY));
        let b = n
            .inputs
            .get("b")
            .map(|s| visible(doc, s, depth + 1))
            .unwrap_or((f64::INFINITY, f64::NEG_INFINITY));
        let a = (a.0, a.1.min(end));
        let b = (b.0.max(at), b.1);
        return (a.0.min(b.0), a.1.max(b.1));
    }
    // With a window, inputs show only inside it, except the one the node
    // passes through outside it.
    let through = n
        .timing
        .filter(|t| t.has_window())
        .and_then(|_| through_port(doc, id, n));
    let windowed = n.timing.is_some_and(|t| t.has_window());
    let mut hull = (f64::INFINITY, f64::NEG_INFINITY);
    for (port, src) in &n.inputs {
        let (mut a, mut b) = visible(doc, src, depth + 1);
        if windowed && through.as_deref() != Some(port.as_str()) {
            a = a.max(own.0);
            b = b.min(own.1);
        }
        if a < b {
            hull = (hull.0.min(a), hull.1.max(b));
        }
    }
    hull
}

fn span(a: f64, b: f64) -> String {
    let t = |v: f64, open: &str| {
        if v.is_finite() {
            format!("{v:.2} s")
        } else {
            open.to_string()
        }
    };
    format!("{} to {}", t(a, "the start"), t(b, "the end"))
}

/// What is wrong with `v` as a value of param `p`, and how much it
/// matters. An error when the node can't read it at all (text where
/// numbers go, numbers where text goes, a color that isn't one, an option
/// the param doesn't have): the render would fail on it or quietly use the
/// default, so renders refuse it. A warning when only the count of numbers
/// is off, which the renderer reads anyway (one number spreads to every
/// axis, a longer list is cut, a shorter one padded with zeros).
fn type_mismatch(p: &P, v: &Param) -> Option<(&'static str, String)> {
    let (ty, default) = (p.1, p.2);
    let numeric = !matches!(v, Param::Text(_) | Param::Bool(_));
    let len = match v {
        Param::Number(_) => Some(1),
        Param::Vector(x) => Some(x.len()),
        Param::Animated { keys, .. } => keys.first().map(|k| k.v.len()),
        // Drivers: their value's shape at t = 0.
        p => p.eval(0.0).map(|x| x.len()),
    };
    let counted = |ok: bool| match (ok, numeric) {
        (true, _) => None,
        (false, true) => Some("warning"),
        (false, false) => Some("error"),
    };
    let options = ty.strip_prefix("enum(").and_then(|t| t.strip_suffix(')'));
    let severity = match (ty, v) {
        ("color", Param::Text(s)) => crate::ops::parse_hex(s).is_none().then_some("error"),
        ("color", _) => (!matches!(len, Some(3 | 4))).then_some("error"),
        ("number", _) => counted(len == Some(1)),
        ("vec2" | "vec2|number", _) => counted(matches!(len, Some(1 | 2))),
        ("vec3" | "vec3|number", _) => counted(matches!(len, Some(1 | 3))),
        ("vec4", _) => counted(matches!(len, Some(1 | 4))),
        ("number[]", _) => (!numeric).then_some("error"),
        ("text", _) => (!matches!(v, Param::Text(_))).then_some("error"),
        ("text|number[]", _) => matches!(v, Param::Bool(_)).then_some("error"),
        ("bool", _) => (!matches!(v, Param::Bool(_))).then_some("error"),
        ("bool|number", Param::Bool(_)) => None,
        ("bool|number", _) => counted(len == Some(1)),
        (_, Param::Text(s)) if options.is_some() => {
            (!options.unwrap_or("").split('|').any(|o| o == s)).then_some("error")
        }
        _ => options.map(|_| "error"),
    }?;
    // How to write it instead, where that is clear.
    let numbers = match v {
        Param::Text(s) if options.is_none() && ty != "bool" => quoted_numbers(s),
        _ => None,
    };
    let hint = match v {
        Param::Text(_) if numbers.is_some() => format!(" (write {} without quotes)", numbers.unwrap_or_default()),
        // The documented default, written out: leaving the param out is how
        // to get it.
        Param::Text(s) if !default.is_empty() && s.eq_ignore_ascii_case(default) => {
            format!(" (leave it out for the default: {default})")
        }
        Param::Text(s) if options.is_some() => options
            .unwrap_or("")
            .split('|')
            .min_by_key(|o| edit_distance(o, s))
            .filter(|o| edit_distance(o, s) <= 2)
            .map(|o| format!(" (did you mean `{o}`?)"))
            .unwrap_or_default(),
        Param::Text(s) if ty == "bool" && (s == "true" || s == "false") => format!(" (write {s} without quotes)"),
        Param::Text(_) if ty == "color" => " (a color is #rgb, #rrggbb, #rrggbbaa or [r, g, b] in 0..1)".into(),
        Param::Number(x) if ty == "text" => format!(" (write \"{x}\" in quotes)"),
        _ if ty == "bool" => " (write true or false)".into(),
        _ => String::new(),
    };
    Some((
        severity,
        format!(
            "expected {ty}, got {}{hint}",
            serde_json::to_string(v).unwrap_or_default()
        ),
    ))
}

/// A number or a comma-separated list of them written as text (`"120"`,
/// `"1920, 1080"`), as JSON writes it without the quotes.
fn quoted_numbers(s: &str) -> Option<String> {
    let parts: Vec<f64> = s
        .split(',')
        .map(|x| x.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .ok()?;
    let list: Vec<String> = parts.iter().filter(|x| x.is_finite()).map(|x| x.to_string()).collect();
    match list.len() {
        n if n != parts.len() => None,
        1 => Some(list[0].clone()),
        _ => Some(format!("[{}]", list.join(", "))),
    }
}

/// Ops whose `size` is the size of the glyphs they set.
const GLYPH_SIZES: &[&str] = &["text", "captions", "code", "swarm"];

/// What is wrong with a glyph size below 0, as a value or one of its keys
/// (drivers and expressions aren't judged): `text` and `swarm` draw it
/// upside down, `code` collapses its panel, `captions` sets the words
/// larger.
fn negative_size(v: &Param) -> Option<String> {
    match v {
        Param::Number(x) if *x < 0.0 => Some(format!("{x} is below 0")),
        Param::Vector(x) if x.first().is_some_and(|x| *x < 0.0) => Some(format!("{} is below 0", x[0])),
        Param::Animated { keys, .. } => keys
            .iter()
            .enumerate()
            .find(|(_, k)| k.v.first().is_some_and(|x| *x < 0.0))
            .map(|(i, k)| format!("key {} of its `keys` is {}, below 0", i + 1, k.v[0])),
        _ => None,
    }
}

/// Edits from `a` to `b`, two letters swapped counting as one: `valeus`
/// is one from `values` and two from `value`.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0; b.len() + 1]; a.len() + 1];
    for (i, row) in d.iter_mut().enumerate() {
        row[0] = i;
    }
    for j in 0..=b.len() {
        d[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let mut v = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + (a[i - 1] != b[j - 1]) as usize);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                v = v.min(d[i - 2][j - 2] + 1);
            }
            d[i][j] = v;
        }
    }
    d[a.len()][b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hand_level_is_an_angle_and_a_weight_on_a_named_arm() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":1},"output":"r",
            "nodes":{"r":{"op":"rig","params":{"view":"front",
                "level_arm_near":{"expr":["-90","0.5"]},"level_arm_far":[45,1],"level_missing":[0,1]},
                "items":[{"id":"body","pivot":[0,0]},
                    {"id":"arm_near","arm":"near","parent":"body","pivot":[1,2],"tip":[1,4]},
                    {"id":"arm_far","arm":"far","parent":"body","pivot":[3,2],"tip":[3,4]}]}}}"#,
        )
        .unwrap();
        let issues = check(&doc);
        for p in ["level_arm_near", "level_arm_far"] {
            assert_eq!(op_param(find("rig").unwrap(), p).unwrap().1, "vec2");
            assert!(!is_point("rig", p));
            assert!(!issues.iter().any(|i| i.message.contains(p)), "{issues:?}");
        }
        assert!(
            issues.iter().any(|i| i.message.contains("no bone `missing`")),
            "{issues:?}"
        );
    }

    /// What a figure in a component is asked to do is checked as what one in
    /// the film does.
    #[test]
    fn a_figure_in_a_component_is_checked_as_any_other() {
        let bones = r#"{"id": "body", "pivot": [0, 0], "source": "leg"}, {"id": "head", "parent": "body", "pivot": [0, -9], "source": "leg"},
            {"id": "thigh", "parent": "body", "pivot": [0, 9], "leg": "near", "source": "leg"},
            {"id": "shin", "parent": "thigh", "pivot": [0, 18], "tip": [0, 27], "source": "leg"}"#;
        let leg = r#""leg": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}"#;
        let film = |nodes: String, components: String| {
            let doc = format!(
                r#"{{"version": 1, "format": {{"width": 64, "height": 64, "fps": 30, "duration": 2}}, "output": "who",
                    "components": {{{components}}}, "nodes": {{{nodes}}}}}"#
            );
            let mut said: Vec<(String, String)> = check(&Document::from_json(&doc).unwrap())
                .into_iter()
                .filter(|i| i.severity != "info")
                .map(|i| (i.severity.to_string(), i.message))
                .collect();
            said.sort();
            said
        };
        for (item, fine) in [
            (r#"{"id": "nod", "pose": "nod", "head": 20}"#, true),
            (r#"{"id": "nod", "pose": "nod", "haed": 20}"#, false),
            (r#"{"id": "nod", "pose": 3, "head": 20}"#, false),
            (r#"{"id": "nod", "pose": "nod", "head": 20, "weight": "much"}"#, false),
            (r#"{"id": "low", "do": "crouch", "at": 0.5, "until": 1.5}"#, true),
            (r#"{"id": "low", "do": "crowch", "at": 0.5, "until": 1.5}"#, false),
            (r#"{"id": "low", "do": "crouch", "at": 0.5, "utnil": 1.5}"#, false),
            (r#"{"id": "low", "do": "crouch", "at": "soon", "until": 1.5}"#, false),
            (
                r#"{"id": "low", "do": "crouch", "at": 0.5, "until": 1.5, "arm": "left"}"#,
                false,
            ),
            (r#"{"id": "jump", "do": "startle"}"#, false),
            (r#"{"id": "low", "do": "crouch", "at": 1.5, "until": 0.5}"#, false),
        ] {
            let here = film(
                format!(r#"{leg}, "who": {{"op": "rig", "items": [{bones}, {item}]}}"#),
                String::new(),
            );
            let inside = film(
                format!(r#""who": {{"op": "person", "items": [{item}]}}"#),
                format!(
                    r#""person": {{"rest": "fig", "nodes": {{{leg}, "fig": {{"op": "rig", "items": [{bones}]}}}}, "output": "fig"}}"#
                ),
            );
            assert_eq!(inside, here, "{item}");
            assert_eq!(here.is_empty(), fine, "{item}: {here:?}");
        }
    }

    /// What a film gives a figure is told as if the figure were its own.
    #[test]
    fn what_a_figure_is_told_is_checked_where_it_is_told() {
        let said = |params: &str, items: &str| {
            let doc = Document::from_json(&format!(
                r#"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":4}},"output":"who",
                "components":{{"person":{{"rest":"fig","output":"fig","params":{{"gait":"none","pose_nod":0}},"nodes":{{
                  "leg":{{"op":"shape"}},"fig":{{"op":"rig","params":{{"gait":"$gait","pose_nod":"$pose_nod"}},"items":[
                    {{"id":"head","pivot":[0,-90],"source":"leg"}},{{"pose":"nod","head":20}}]}}}}}}}},
                "nodes":{{"who":{{"op":"person","params":{{{params}}},"items":[{items}]}}}}}}"#
            ))
            .unwrap();
            let found = check(&doc).into_iter().filter(|i| i.severity == "error");
            found.map(|i| format!("{}: {}", i.node, i.message)).collect::<Vec<_>>()
        };
        let none: [String; 0] = [];
        assert_eq!(said("", r#"{"do":"nod","at":1,"until":2}"#), none);
        assert_eq!(said(r#""gait":"idle","turn_head":10"#, ""), none);
        let one = |found: Vec<String>, is: &str| {
            assert!(found.len() == 1 && found[0].starts_with(is), "{found:?}");
        };
        one(said(r#""gait":"strut""#, ""), "who: unknown gait `strut`");
        one(said("", r#"{"do":"nood","at":1}"#), "who#0: unknown `do` `nood`");
        one(
            said(
                r#""pose_nod":{"keys":[[0,0],[1,1]]}"#,
                r#"{"id":"x","do":"nod","at":1}"#,
            ),
            "who#x: `pose_nod` has keys",
        );
    }

    #[test]
    fn cues_and_items_are_checked() {
        let mut doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":9},"output":"o",
            "cues":{"src":"vo.json","names":{"fire":2.0}},
            "components":{"cord":{"params":{"to":[0,0]},"output":"l","nodes":{
              "l":{"op":"path","params":{"d":"M0 0H1","position":{"expr":["$to.x","$to.y"]}}}}}},
            "nodes":{
              "hung":{"op":"cord","params":{"to":"a"}},
              "a":{"op":"shape","timing":{"in":"@s1","out":"@s1.end"},
                   "params":{"opacity":{"keys":[["@s1/ember",0],["@s1/nothing",1]]}}},
              "late":{"op":"shape","timing":{"in":"@s1.end","out":"@fire"}},
              "o":{"op":"over","inputs":["a","late","hung"],"items":[{"id":"x"}]}}}"##,
        )
        .unwrap();
        let words = r#"{"sections":[{"id":"s1","start":3,"end":6,"words":[
            {"word":"ember","start":4,"end":4.4},{"word":"Ember","start":5,"end":5.4}]}]}"#;
        let said = |doc: &Document, severity: &str, part: &str| {
            check(doc)
                .iter()
                .any(|i| i.severity == severity && i.message.contains(part))
        };
        // Until the words are read, nothing is known of them.
        assert!(said(&doc, "error", "has not been read"));
        doc.cues.as_mut().unwrap().words =
            Some(std::sync::Arc::new(ultrafast_graph::cues::Words::parse(words).unwrap()));
        assert!(!said(&doc, "error", "has not been read"));
        assert!(said(&doc, "error", "`nothing` is not said there"));
        assert!(said(&doc, "warning", "`ember` is said 2 times"));
        // The window is judged by the times the cues are.
        assert!(said(&doc, "warning", "closes (2 s) before it opens (6 s)"));
        assert!(said(&doc, "warning", "`over` takes no `items`"));
    }

    #[test]
    fn every_op_has_a_schema() {
        for d in crate::ops::OPS {
            assert!(find(d.name).is_some(), "no schema for {}", d.name);
        }
    }

    /// Keys reading drops are warned about, with what to write instead.
    #[test]
    fn keys_reading_drops_are_warned_about() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":4},"output":"o",
            "nodes":{
              "t":{"op":"text","text":"Hi","params":{"text":"Hi"},"timing":{"offset":0.5,"duration":2}},
              "u":{"op":"solid","timing":{"in":1,"duration":2,"delay":1}},
              "o":{"op":"over","input":{"fg":"t"},"inputs":{"fg":"t","bg":"u"}}}}"#,
        )
        .unwrap();
        let said: Vec<(String, String)> = check(&doc)
            .into_iter()
            .filter(|i| i.severity == "warning")
            .map(|i| (i.node, i.message))
            .collect();
        let has = |node: &str, words: &str| said.iter().any(|(n, m)| n == node && m.contains(words));
        assert!(has("t", "`text` is a param of `text`: put it in `params`"), "{said:?}");
        assert!(has("t", "has no `duration`, so this node has no window"), "{said:?}");
        assert!(has("u", "stays on from `in` to the end: give it `out`"), "{said:?}");
        assert!(has("u", "has no `delay` (did you mean `offset`?)"), "{said:?}");
        assert!(has("o", "a node has no `input` (did you mean `inputs`?)"), "{said:?}");
    }

    /// `samples` 1 with `max_samples` reads as blur where things move fast,
    /// and draws none: it is said.
    #[test]
    fn one_sample_with_more_for_fast_moves_is_warned_about() {
        let said = |mb: &str| -> Vec<String> {
            let doc = Document::from_json(&format!(
                r#"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":1,"motion_blur":{mb}}},
                "output":"o","nodes":{{"o":{{"op":"solid"}}}}}}"#
            ))
            .unwrap();
            check(&doc)
                .into_iter()
                .filter(|i| i.message.contains("max_samples"))
                .map(|i| i.message)
                .collect()
        };
        let warned = said(r#"{"samples": 1, "max_samples": 8}"#);
        assert!(
            warned.len() == 1 && warned[0].contains("without motion blur"),
            "{warned:?}"
        );
        for fine in [
            r#"{"samples": 2, "max_samples": 8}"#,
            r#"{"samples": 8}"#,
            r#"{"samples": 1}"#,
        ] {
            assert!(said(fine).is_empty(), "{fine}: {:?}", said(fine));
        }
    }

    #[test]
    fn a_swapped_pair_is_one_edit() {
        assert_eq!(edit_distance("valeus", "values"), 1);
        assert_eq!(edit_distance("valeus", "value"), 2);
        assert_eq!(edit_distance("kitten", "sitting"), 3);
        assert_eq!(edit_distance("", "ab"), 2);
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"c",
            "nodes":{"c":{"op":"block","params":{"kind":"bar_chart","values":[1],"valeus":[2]}}}}"#,
        )
        .unwrap();
        let msgs: Vec<String> = check(&doc).into_iter().map(|i| i.message).collect();
        assert!(
            msgs.contains(&"`block` has no param `valeus` (did you mean `values`?); it is ignored".to_string()),
            "{msgs:?}"
        );
    }

    #[test]
    fn params_a_node_does_take_are_known() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"o",
            "components":{"card":{"output":"t","params":{"size":40},
                "nodes":{"t":{"op":"text","params":{"text":"$title","size":"$size"}}}}},
            "nodes":{"c":{"op":"card","params":{"title":"Hi","sise":30}},
                     "e":{"op":"block","params":{"kind":"end_card","title_font":"ultrafast:sans"}},
                     "o":{"op":"over","inputs":{"fg":"c","bg":"e"}}}}"#,
        )
        .unwrap();
        // The end card reads `title_font`; a component's nodes read every
        // param its instance sets, declared or not (`title` here).
        assert_eq!(unknown_param(&doc, "block", "title_font"), None);
        assert_eq!(unknown_param(&doc, "card", "title"), None);
        assert_eq!(
            unknown_param(&doc, "card", "sise").as_deref(),
            Some("component `card` has no param `sise` (did you mean `size`?)")
        );
        let msgs: Vec<String> = check(&doc).into_iter().map(|i| i.message).collect();
        assert_eq!(msgs, ["component `card` has no param `sise` (did you mean `size`?)"]);
    }

    #[test]
    fn what_a_figure_does_belongs_in_its_items() {
        let film = |given: &str| {
            Document::from_json(&format!(
                r#"{{"version":1,"format":{{"width":100,"height":100,"fps":30,"duration":1}},"output":"man",
                "components":{{"figure":{{"output":"all","rest":"all","nodes":{{
                    "all":{{"op":"rig","items":[{{"bone":"leg","length":40}}]}}}}}}}},
                "nodes":{{"man":{{"op":"figure","params":{{{given}}}}}}}}}"#
            ))
        };
        let doc = film(r#""do":"sit""#).unwrap();
        let said = unknown_param(&doc, "figure", "do").unwrap();
        assert!(said.contains("goes in the node's `items`"), "{said}");
        assert_eq!(unknown_param(&doc, "rig", "do"), Some(said));
        let said = film(r#""do":[{"do":"sit"}]"#).unwrap_err().to_string();
        assert!(said.contains("goes in the node's `items`"), "{said}");
    }

    #[test]
    fn check_flags_a_window_that_never_opens() {
        let found = |timing: &str| {
            let doc = Document::from_json(&format!(
                r##"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":9}},"output":"o","nodes":{{
                "bg":{{"op":"solid"}},"hi":{{"op":"text","params":{{"text":"hi"}},"timing":{timing}}},
                "o":{{"op":"over","inputs":{{"fg":"hi","bg":"bg"}}}}}}}}"##
            ))
            .unwrap();
            check(&doc)
                .iter()
                .any(|i| i.node == "hi" && i.severity == "warning" && i.message.contains("never shows"))
        };
        assert!(found(r##"{"in":4.5,"out":2.0}"##) && found(r##"{"in":2,"out":2}"##));
        assert!(!found(r##"{"in":2.0,"out":4.5}"##) && !found(r##"{"in":2.0}"##));
    }

    #[test]
    fn check_flags_a_clock_that_changes_nothing() {
        let found = |nodes: &str, extra: &str| -> Vec<(String, String)> {
            let doc = Document::from_json(&format!(
                r##"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":9}},"output":"o","nodes":{{{nodes}}}{extra}}}"##
            ))
            .unwrap();
            check(&doc)
                .into_iter()
                .filter(|i| i.message.contains("changes nothing"))
                .map(|i| (i.node, i.message))
                .collect()
        };
        let moving = r##""dot":{"op":"shape","params":{"center":{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}}}"##;
        // Meant to start the shot at 5 s; the shape still moves from 0.
        let shot = format!(
            r##"{moving},"bg":{{"op":"solid"}},"shot":{{"op":"over","inputs":{{"fg":"dot","bg":"bg"}},"timing":{{"in":5,"offset":5}}}},"o":{{"op":"opacity","inputs":{{"source":"shot"}}}}"##
        );
        let f = found(&shot, "");
        assert_eq!(f.len(), 1, "{f:?}");
        assert!(f[0].0 == "shot" && f[0].1.contains("`group`"), "{f:?}");
        // The same clock on what moves; keys of the node's own; a component.
        assert!(found(&shot.replace("9,9]}]}}", r##"9,9]}]}},"timing":{"offset":5}"##), "").is_empty());
        assert!(
            found(
                &shot.replace(
                    r##""timing":{"in":5"##,
                    r##""params":{"opacity":{"keys":[{"t":0,"v":[0]},{"t":1,"v":[1]}]}},"timing":{"in":5"##
                ),
                ""
            )
            .is_empty()
        );
        // What the advice says to do.
        let group = shot.replace(
            r##""o":{"op":"opacity","inputs":{"source":"shot"}}"##,
            r##""o":{"op":"group","inputs":{"source":"dot"},"timing":{"in":5,"offset":5}}"##,
        );
        let group = group.replace(r##""timing":{"in":5,"offset":5}},"o""##, r##""timing":{"in":5}},"o""##);
        assert!(found(&group, "").is_empty(), "{:?}", found(&group, ""));
        let component = format!(r##","components":{{"shot":{{"output":"dot","nodes":{{{moving}}}}}}}"##);
        assert!(found(r##""o":{"op":"shot","timing":{"offset":5}}"##, &component).is_empty());
        // Meant to appear at 2 s.
        let f = found(
            r##""o":{"op":"text","params":{"text":"hi"},"timing":{"offset":2}}"##,
            "",
        );
        assert!(f.len() == 1 && f[0].1.contains("`in`"), "{f:?}");
        // A clock written on every node of a shot.
        let f = found(
            r##""hi":{"op":"text","params":{"text":"hi"},"timing":{"offset":2}},"bg":{"op":"solid","timing":{"offset":2}},"o":{"op":"over","inputs":{"fg":"hi","bg":"bg"},"timing":{"offset":2}}"##,
            "",
        );
        assert!(f.is_empty(), "{f:?}");
        // Thousands are not listed one by one.
        let many: Vec<String> = (0..500)
            .map(|i| format!(r##""t{i}":{{"op":"text","params":{{"text":"hi"}},"timing":{{"speed":2}}}}"##))
            .collect();
        let f = found(&format!(r##"{},"o":{{"op":"solid"}}"##, many.join(",")), "");
        assert!(
            f.len() == IDLE_LISTED && f.last().unwrap().1.contains("488 more"),
            "{f:?}"
        );
    }

    #[test]
    fn check_flags_an_effect_that_would_pass_its_source_through() {
        // The crop is on for 1..2 s but the video under it shows the whole
        // film: before and after, the uncropped picture would be on screen.
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":3},"output":"o",
            "nodes":{"bg":{"op":"solid"},"pic":{"op":"checker"},
                     "cut":{"op":"crop","params":{"rect":[0,0,32,32]},"inputs":{"source":"pic"},"timing":{"in":1,"out":2}},
                     "o":{"op":"over","inputs":{"fg":"cut","bg":"bg"}}}}"##,
        )
        .unwrap();
        let found = check(&doc);
        assert!(
            found
                .iter()
                .any(|i| i.node == "cut" && i.severity == "warning" && i.message.contains("passes `pic` through")),
            "{found:?}"
        );
        // Given the same window, the picture cannot leak.
        let mut doc = doc;
        doc.nodes.get_mut("pic").unwrap().timing = doc.nodes["cut"].timing;
        assert!(!check(&doc).iter().any(|i| i.severity == "warning"));
    }

    #[test]
    fn check_reads_an_overs_layers() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"o",
            "nodes":{"a":{"op":"solid"},"b":{"op":"shape","params":{"opacity":{"keys":[[0,0,"out_cubic"],[0.5,1]]}}},
                     "o":{"op":"over","inputs":["a","b","one"],"params":{"space":"srgb"}},
                     "one":{"op":"over","inputs":["b"]},
                     "mixed":{"op":"over","inputs":{"fg":"a","bg":"b","in0":"a"}}}}"##,
        )
        .unwrap();
        let text: Vec<String> = check(&doc)
            .iter()
            .map(|i| format!("{}: {}", i.node, i.message))
            .collect();
        assert!(
            !text.iter().any(|t| t.starts_with("o:") || t.starts_with("b:")),
            "{text:?}"
        );
        assert!(
            text.iter().any(|t| t.starts_with("one:") && t.contains("one layer")),
            "{text:?}"
        );
        assert!(
            text.iter()
                .any(|t| t.starts_with("mixed:") && t.contains("no input `in0`")),
            "{text:?}"
        );
    }

    #[test]
    fn check_flags_typos_and_shapes() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"s",
            "nodes":{"s":{"op":"shape","params":{"colour":"#ff0000","radius":[1,2],"kind":"triangle"}},
                     "x":{"op":"sparkle"}}}"##,
        )
        .unwrap();
        let issues = check(&doc);
        let text: Vec<String> = issues.iter().map(|i| format!("{}: {}", i.node, i.message)).collect();
        assert!(
            text.iter()
                .any(|t| t.contains("colour") && t.contains("did you mean `color`")),
            "{text:?}"
        );
        assert!(text.iter().any(|t| t.contains("param `radius`")), "{text:?}");
        assert!(text.iter().any(|t| t.contains("param `kind`")), "{text:?}");
        assert!(text.iter().any(|t| t.contains("unknown op `sparkle`")), "{text:?}");
    }

    /// The issue `check` raises about `param` of node `t` (a `text` node
    /// with `params`), as (severity, message).
    fn text_issue(params: &str, param: &str) -> Option<(&'static str, String)> {
        let doc = Document::from_json(&format!(
            r#"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":1}},"output":"t",
            "nodes":{{"t":{{"op":"text","params":{params}}}}}}}"#
        ))
        .unwrap();
        check(&doc)
            .into_iter()
            .find(|i| i.node == "t" && i.message.starts_with(&format!("param `{param}`")))
            .map(|i| (i.severity, i.message))
    }

    #[test]
    fn a_value_the_node_cant_read_is_an_error() {
        // Each of these renders as if the param weren't there, or fails.
        for (params, param, says) in [
            (
                r#"{"text":"Hi","size":"huge"}"#,
                "size",
                r#"expected number, got "huge""#,
            ),
            (r#"{"text":"Hi","size":"120"}"#, "size", "(write 120 without quotes)"),
            (
                r#"{"text":"Hi","position":"540, 960"}"#,
                "position",
                "(write [540, 960] without quotes)",
            ),
            (
                r#"{"text":"Hi","color":"white"}"#,
                "color",
                "(a color is #rgb, #rrggbb, #rrggbbaa",
            ),
            (r##"{"text":"Hi","color":"#12345"}"##, "color", r##"got "#12345""##),
            (
                r#"{"text":"Hi","color":[1,0]}"#,
                "color",
                "expected color, got [1.0,0.0]",
            ),
            (r#"{"text":"Hi","align":"centre"}"#, "align", "(did you mean `center`?)"),
            (
                r#"{"text":"Hi","valign":"center"}"#,
                "valign",
                "expected enum(top|middle|baseline|bottom)",
            ),
            (r#"{"text":"Hi","skim":1}"#, "skim", "(write true or false)"),
            (r#"{"text":"Hi","skim":"true"}"#, "skim", "(write true without quotes)"),
            (r#"{"text":2024}"#, "text", r#"(write "2024" in quotes)"#),
            (
                r#"{"text":"Hi","reveal":"all"}"#,
                "reveal",
                "(leave it out for the default: all)",
            ),
            // The default, but as text: what was meant is the number.
            (r#"{"text":"Hi","size":"64"}"#, "size", "(write 64 without quotes)"),
            (r#"{"text":"Hi","skim":"1"}"#, "skim", "(write true or false)"),
        ] {
            let (severity, message) = text_issue(params, param).unwrap_or_else(|| panic!("{params}: no issue"));
            assert_eq!(severity, "error", "{params}: {message}");
            assert!(message.contains(says), "{params}: {message}");
        }
    }

    #[test]
    fn points_can_be_named_where_they_are_followed() {
        let issues = |op: &str, param: &str| {
            let doc = Document::from_json(&format!(
                r##"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":1}},"output":"a",
                "nodes":{{"a":{{"op":"{op}","params":{{"{param}":"cup.handle"}}}}}}}}"##
            ))
            .unwrap();
            let of = check(&doc)
                .into_iter()
                .filter(|i| i.message.contains(&format!("`{param}`")));
            of.map(|i| i.message).collect::<Vec<_>>()
        };
        for (op, param) in [
            ("smoke", "position"),
            ("transform", "position"),
            ("sky", "sun"),
            ("camera2d", "look"),
        ] {
            assert!(can_follow(op, param) && issues(op, param).is_empty(), "{op} {param}");
        }
        for (op, param) in READ_ONCE {
            assert!(is_point(op, param) && !can_follow(op, param), "{op} {param}");
            let said = issues(op, param);
            assert!(
                said.len() == 1 && said[0].contains("it is read once") && said[0].contains("`what`: \"a\""),
                "{op} {param}: {said:?}"
            );
        }
        // Numbers that are no point take no name at all.
        assert!(!is_point("shape", "size") && !is_point("smoke", "seed"));
    }

    #[test]
    fn numbers_of_the_wrong_count_are_a_warning() {
        // The renderer reads them: a longer list is cut, a shorter padded.
        for (params, param) in [
            (r#"{"text":"Hi","size":[120,80]}"#, "size"),
            (r#"{"text":"Hi","position":[1,2,3]}"#, "position"),
        ] {
            let (severity, message) = text_issue(params, param).unwrap_or_else(|| panic!("{params}: no issue"));
            assert_eq!(severity, "warning", "{params}: {message}");
        }
        assert_eq!(text_issue(r#"{"text":"Hi","position":540}"#, "position"), None);
    }

    #[test]
    fn keys_out_of_time_order_are_a_warning() {
        let (severity, message) =
            text_issue(r#"{"text":"Hi","size":{"keys":[[0,80],[0.6,90],[0.3,70]]}}"#, "size").unwrap();
        assert_eq!(severity, "warning");
        assert!(
            message.contains("key 3 (at 0.3 s) is written after key 2 (at 0.6 s)"),
            "{message}"
        );
        assert_eq!(
            text_issue(r#"{"text":"Hi","size":{"keys":[[0,80],[0.3,70],[0.3,90]]}}"#, "size"),
            None
        );
    }

    #[test]
    fn a_negative_text_size_is_an_error() {
        let (severity, message) = text_issue(r#"{"text":"Hi","size":-50}"#, "size").unwrap();
        assert_eq!(severity, "error");
        assert!(message.ends_with("-50 is below 0"), "{message}");
        let (severity, message) = text_issue(r#"{"text":"Hi","size":{"keys":[[0,80],[1,-10]]}}"#, "size").unwrap();
        assert_eq!(severity, "error");
        assert!(message.ends_with("key 2 of its `keys` is -10, below 0"), "{message}");
        // Growing from nothing is fine; so is any other op's size.
        assert_eq!(
            text_issue(r#"{"text":"Hi","size":{"keys":[[0,0],[1,80]]}}"#, "size"),
            None
        );
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":1},"output":"s",
            "nodes":{"s":{"op":"checker","params":{"size":-4}}}}"#,
        )
        .unwrap();
        assert!(check(&doc).is_empty(), "{:?}", check(&doc));
    }

    #[test]
    fn a_light_on_nothing_is_a_warning() {
        let warned = |nodes: &str| {
            let doc = Document::from_json(&format!(
                r##"{{"version":1,"format":{{"width":100,"height":100,"fps":30,"duration":1}},"output":"lit",
                "components":{{"pair":{{"inputs":["x"],"output":"p","nodes":{{"p":{{"op":"path","params":{{"d":"M0 0H9V9Z"}}}}}}}}}},
                "nodes":{{"lit":{{"op":"toon","inputs":{{"source":"a"}}}},{nodes}}}}}"##
            ))
            .unwrap();
            check(&doc)
                .iter()
                .any(|i| i.node == "lit" && i.message.contains("no path or shape"))
        };
        assert!(warned(r##""a":{"op":"text","params":{"text":"hi"}}"##));
        assert!(warned(r##""a":{"op":"path","params":{"d":"M0 0H9V9Z","toon":false}}"##));
        assert!(!warned(r##""a":{"op":"path","params":{"d":"M0 0H9V9Z"}}"##));
        // A hand is drawn in paths the light outlines as one.
        assert!(!warned(r##""a":{"op":"hand","params":{"pose":"open"}}"##));
        assert!(!warned(
            r##""a":{"op":"blur","inputs":{"source":"b"}},"b":{"op":"shape"}"##
        ));
        assert!(!warned(r##""a":{"op":"pair","inputs":{"x":"b"}},"b":{"op":"solid"}"##));
        assert!(warned(
            r##""a":{"op":"glow","inputs":{"source":"b"}},"b":{"op":"solid"}"##
        ));
    }

    /// A hand's `tones` are a path's: three colors, each checked.
    #[test]
    fn a_hands_tones_are_three_colors_as_a_paths() {
        let issues = |tones: &str| -> Vec<String> {
            let doc = Document::from_json(&format!(
                r##"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":1}},"output":"h",
                "nodes":{{"h":{{"op":"hand","params":{{"tones":"{tones}"}}}}}}}}"##
            ))
            .unwrap();
            check(&doc)
                .into_iter()
                .map(|i| format!("{}: {}", i.severity, i.message))
                .collect()
        };
        assert!(
            issues("#c98a6a #8c4f33 #e6ad8a").is_empty(),
            "{:?}",
            issues("#c98a6a #8c4f33 #e6ad8a")
        );
        let two = issues("#c98a6a #8c4f33");
        assert!(
            two.iter()
                .any(|i| i.starts_with("error") && i.contains("not three colors")),
            "{two:?}"
        );
    }

    /// What `uf ops hand` says its items take, check takes.
    #[test]
    fn a_hands_items_take_their_fingers_and_the_angles_a_reach_keeps() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":1},"output":"h",
            "nodes":{"h":{"op":"hand","items":[
              {"pose":"grip","at":0.6,"take":0.3,"index":0.4,"middle":[60,80,40,0],"thumb":[34,52,74,30,34]},
              {"reach":"thumb","to":[9,9],"toward":-60,"radial":20,"palmar":10,"mcp":5,"ip":5},
              {"reach":"index","to":[9,9],"mcp":20,"pip":30,"dip":10,"spread":0.1}]}}}"##,
        )
        .unwrap();
        let issues: Vec<String> = check(&doc)
            .into_iter()
            .map(|i| format!("{}: {}", i.node, i.message))
            .collect();
        assert!(issues.is_empty(), "{issues:?}");
    }
}
