//! Crowds: one layer stamped many times. [`attach`] runs on the flattened
//! document and picks how each is drawn:
//!
//! - One still path: its copies merged into one path, drawn once and sharp
//!   at any zoom.
//! - Anything else: a sheet of what it looks like at a few moments (and
//!   facing the other way), drawn at the size copies appear, stamped from
//!   there by the particle pass. A camera that closes in has the sheet drawn
//!   larger.
//!
//! Particles that carry a picture are told the part of it that each shows.

use crate::particles::{self, Emitter, Particles, hash};
use crate::{RenderError, geom, ops};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use ultrafast_graph::changes::{Changes, Meanwhile};
use ultrafast_graph::computed::{Motion, Shared};
use ultrafast_graph::{Computed, Document, Flat, Format, Node, NodeId, Param, Timing, outside};

/// The hidden params [`attach`] gives a stamped node: the part of its layer
/// that is stamped (x, y, w, h), how many moments the sheet holds, whether
/// it holds them facing the other way too, and the sheet's scale.
const BOX: &str = "_box";
const MOMENTS: &str = "_moments";
const BOTH_WAYS: &str = "_both";
const SHEET: &str = "_sheet";
/// And one of particles that carry a picture ([`BOX`] is the part of it each
/// shows): whether they keep that part's shape, or are square whatever it is.
const KEEPS: &str = "_keeps";

/// The most copies of one node.
const MOST: usize = 20_000;
/// The most pieces (lines and curves) that copies merged into one path may
/// have: more are stamped.
const MOST_MERGED: usize = 4_000_000;
/// Texels kept clear around each picture of a sheet (frame px).
const PAD: f64 = 3.0;
/// Sheets are drawn this much finer than copies appear: stamped at their own
/// size, edges would come out half a pixel soft.
const FINER: f64 = 1.5;
/// Moments a sheet holds when copies start at different times.
const DEFAULT_MOMENTS: f64 = 8.0;
/// How many times a layer is measured to find the part it fills.
const MEASURED: usize = 16;

/// The blocks textures come in, px.
const BLOCK: f64 = 64.0;

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| n.op == "instances" || carries(n))
}

/// Whether it is particles with a picture to carry.
fn carries(n: &Node) -> bool {
    n.op == "particles" && n.inputs.contains_key("sprite")
}

/// Pictures in rows, all one size, in a frame.
struct Sheet {
    /// A picture's size at scale 1.
    size: [f64; 2],
    pictures: usize,
    frame: [f64; 2],
}

impl Sheet {
    fn columns(&self, scale: f64) -> usize {
        ((self.frame[0] / (self.size[0] * scale + 2.0 * PAD)).floor() as usize).max(1)
    }

    /// The scale nearest to `want` at which they all fit.
    fn fit(&self, want: f64) -> f64 {
        let fits = |s: f64| {
            let (w, h) = (self.size[0] * s + 2.0 * PAD, self.size[1] * s + 2.0 * PAD);
            let cols = (self.frame[0] / w).floor();
            cols >= 1.0 && self.pictures.div_ceil(cols as usize) as f64 * h <= self.frame[1]
        };
        let mut s = want.max(1e-4);
        while !fits(s) && s > 1e-4 {
            s *= 0.92;
        }
        s
    }

    /// The middle of picture `k`.
    fn center(&self, k: usize, scale: f64) -> [f64; 2] {
        let cols = self.columns(scale);
        let (w, h) = (self.size[0] * scale + 2.0 * PAD, self.size[1] * scale + 2.0 * PAD);
        [((k % cols) as f64 + 0.5) * w, ((k / cols) as f64 + 0.5) * h]
    }
}

struct R<'a> {
    node: &'a Node,
    t: f64,
}

impl R<'_> {
    fn v(&self, name: &str) -> Option<Vec<f64>> {
        self.node.params.get(name)?.eval(self.t).filter(|v| !v.is_empty())
    }
    fn n(&self, name: &str, d: f64) -> f64 {
        self.v(name).map_or(d, |v| v[0])
    }
    /// Two numbers: one stands for both.
    fn two(&self, name: &str, d: [f64; 2]) -> [f64; 2] {
        match self.v(name).as_deref() {
            Some([a]) => [*a, *a],
            Some([a, b, ..]) => [*a, *b],
            _ => d,
        }
    }
    fn on(&self, name: &str, d: bool) -> bool {
        match self.node.params.get(name) {
            Some(Param::Bool(b)) => *b,
            _ => d,
        }
    }
    fn text(&self, name: &str) -> Option<&str> {
        ops::text(self.node, name).filter(|s| !s.trim().is_empty())
    }
}

/// One copy: where its anchor is, how fast that moves, its size, turn and
/// side.
#[derive(Debug, Clone, Copy)]
struct Place {
    at: [f64; 2],
    velocity: [f64; 2],
    scale: f64,
    turn: f64,
    flip: bool,
    /// Its number, which its random choices go by.
    i: u32,
}

/// Every copy at local time `t`, the ones drawn first first.
fn places(node: &Node, t: f64) -> Result<Vec<Place>, (String, String)> {
    let r = R { node, t };
    let bad = |param: &str, why: String| (param.to_string(), why);
    let seed = r.n("seed", 1.0) as u32;
    let h = |i: u32, k: u32| hash(seed ^ 0x1f35, i, k);
    let most = (r.n("most", MOST as f64).max(0.0) as usize).min(MOST);
    let count = |default: f64| (r.n("count", default).max(0.0) as usize).min(most);
    let jitter = r.two("jitter", [0.0; 2]);
    let flips = r.n("flip", 0.0);
    let sizes = r.two("scale", [1.0; 2]);
    let turns = r.two("rotation", [0.0; 2]);
    let depth = r.v("depth");
    let mut out: Vec<Place> = Vec::new();
    let mut add = |i: usize, at: [f64; 2], velocity: [f64; 2], facing: Option<bool>, along: f64| {
        let i = i as u32;
        let at = [
            at[0] + (h(i, 1) - 0.5) * 2.0 * jitter[0],
            at[1] + (h(i, 2) - 0.5) * 2.0 * jitter[1],
        ];
        // Farther up the picture is farther away.
        let by_depth = match depth.as_deref() {
            Some([far, small, near, large, ..]) if near != far => {
                let u = ((at[1] - far) / (near - far)).clamp(0.0, 1.0);
                small + (large - small) * u
            }
            _ => 1.0,
        };
        out.push(Place {
            at,
            velocity,
            scale: (sizes[0] + (sizes[1] - sizes[0]) * h(i, 3)) * by_depth,
            turn: (turns[0] + (turns[1] - turns[0]) * h(i, 4)).to_radians() + along,
            flip: facing.unwrap_or(h(i, 5) < flips),
            i,
        });
    };
    if let Some(d) = r.text("along") {
        let line = Emitter::line(d).map_err(|why| bad("along", why))?;
        let length = line.length();
        let spacing = r.two("spacing", [100.0; 2])[0].max(0.5);
        let n = match node.params.contains_key("count") {
            true => count(0.0),
            false => ((length / spacing).floor().max(1.0) as usize).min(most),
        };
        let speed = r.n("speed", 0.0);
        let (face, turn) = (r.on("face", true), r.on("turn", false));
        for i in 0..n {
            let s = (i as f64 * spacing + speed * t).rem_euclid(length.max(1e-6));
            let (at, dir) = line.along(s);
            let way = if speed < 0.0 { [-dir[0], -dir[1]] } else { dir };
            let facing = (face && !turn).then_some(way[0] < -1e-6);
            let along = if turn { way[1].atan2(way[0]) } else { 0.0 };
            add(i, at, [dir[0] * speed, dir[1] * speed], facing, along);
        }
    } else if let Some(p) = r.v("points") {
        for (i, p) in p.as_chunks().0.iter().take(most).enumerate() {
            add(i, *p, [0.0; 2], None, 0.0);
        }
    } else if let Some(d) = r.text("inside") {
        let shape = Emitter::inside(d).map_err(|why| bad("inside", why))?;
        for i in 0..count(40.0) {
            let k = i as u32;
            add(
                i,
                shape.place(spread(k, seed, 0), h(k, 7), h(k, 8)),
                [0.0; 2],
                None,
                0.0,
            );
        }
    } else if let Some(g) = r.v("grid") {
        let (cols, rows) = (
            g[0].max(0.0) as usize,
            g.get(1).copied().unwrap_or(1.0).max(0.0) as usize,
        );
        let gap = r.two("spacing", [100.0; 2]);
        let from = r.two("position", [0.0; 2]);
        for i in 0..cols.saturating_mul(rows).min(most) {
            let at = [
                from[0] + (i % cols) as f64 * gap[0],
                from[1] + (i / cols) as f64 * gap[1],
            ];
            add(i, at, [0.0; 2], None, 0.0);
        }
    } else if let Some([x, y, w, hh, ..]) = r.v("scatter").as_deref() {
        for i in 0..count(40.0) {
            let k = i as u32;
            add(
                i,
                [x + spread(k, seed, 0) * w, y + spread(k, seed, 1) * hh],
                [0.0; 2],
                None,
                0.0,
            );
        }
    } else {
        let why = "`instances` needs one of `scatter`, `grid`, `along`, `inside` or `points`: where copies go";
        return Err(bad("scatter", why.into()));
    }
    if r.on("sort", true) {
        // Who stands lower is nearer.
        out.sort_by(|a, b| a.at[1].total_cmp(&b.at[1]));
    }
    Ok(out)
}

/// Numbers 0..1 that keep apart from one another: no clumps, no gaps.
fn spread(i: u32, seed: u32, axis: u32) -> f64 {
    let step = [0.754_877_666_246_693, 0.569_840_290_998_053][axis as usize];
    (hash(seed, 17 + axis, 3) + i as f64 * step + (hash(seed ^ 0x77, i, axis) - 0.5) * 0.02).rem_euclid(1.0)
}

fn colors(node: &Node) -> Vec<[f64; 3]> {
    let list = ops::text(node, "colors").unwrap_or("");
    list.split([' ', ','])
        .filter_map(ops::parse_hex)
        .map(|c| [0, 1, 2].map(|i| ops::srgb_to_linear(c[i])))
        .collect()
}

/// What the particle pass is told of the sheet copies are stamped from:
/// columns, a cell's size, half a picture's, and where the first cell begins
/// (frame px). Pictures without room around them in their cells are cut out.
#[derive(Clone, Copy)]
pub(crate) struct Stamp {
    pub columns: f64,
    pub cell: [f64; 2],
    pub half: [f64; 2],
    pub from: [f64; 2],
}

/// The picture particles carry, as a sheet of one, and how wide and high one
/// of them is for its size. (None: all of the texture it is drawn into.)
pub(crate) fn carried(node: &Node) -> Option<(Stamp, [f64; 2])> {
    let held = |name: &str| node.params.get(name)?.eval(0.0);
    let (b, keeps) = (held(BOX)?, held(KEEPS)?[0] > 0.5);
    let &[x, y, w, h] = b.as_slice() else { return None };
    // (Cut from a picture, what is beside it doesn't show.)
    let room = if node.params.contains_key("box") && ops::text(node, "box").is_none() {
        0.0
    } else {
        PAD
    };
    let stamp = Stamp {
        columns: 1.0,
        cell: [w + 2.0 * room, h + 2.0 * room],
        half: [w / 2.0, h / 2.0],
        from: [x - room, y - room],
    };
    let long = w.max(h);
    Some((stamp, if keeps { [w / long, h / long] } else { [1.0; 2] }))
}

/// The copies of the last frame, which are the same ones for as long as nothing
/// that says where they are changes.
#[derive(Default)]
pub(crate) struct Copies {
    /// The document they are of.
    of: (u64, u64),
    /// The number of the frame.
    frame: u64,
    all: HashMap<NodeId, Stays>,
}

struct Stays {
    /// The last frame that had them, and from when to when (film seconds) they are
    /// known to be the same.
    frame: u64,
    holds: [f64; 2],
    /// When what they are made from changes: on the node's clock, and on the
    /// film's.
    own: Changes,
    sheet: Changes,
    copies: (Arc<Particles>, Stamp),
}

impl Copies {
    /// Every copy that node `id`, on the clocks `chain`, shows at `t`, its own time
    /// `lt`, in the frame with this number: see [`evaluate`]. `anew`: worked out
    /// again whatever is known.
    pub fn at(
        &mut self,
        doc: &Document,
        (frame, anew): (u64, bool),
        (id, chain): (&NodeId, &[Timing]),
        (t, lt): (f64, f64),
    ) -> Result<(Arc<Particles>, Stamp), RenderError> {
        if anew || self.of != (doc.instance, doc.revision) {
            self.of = (doc.instance, doc.revision);
            self.all.clear();
        }
        if self.frame != frame {
            self.all.retain(|_, s| s.frame == self.frame);
            self.frame = frame;
        }
        if let Some(s) = self.all.get_mut(id) {
            let same = |from: f64, to: f64| {
                s.sheet.none(from, to)
                    && match Meanwhile::of(chain, from, to) {
                        Meanwhile::Goes(from, to) => s.own.none(from, to),
                        _ => false,
                    }
            };
            let [from, to] = s.holds;
            if (t <= to || same(to, t)) && (t >= from || same(t, from)) {
                (s.frame, s.holds) = (frame, [from.min(t), to.max(t)]);
                return Ok(s.copies.clone());
            }
        }
        let node = &doc.nodes[id];
        let (made, stamp) = evaluate(id, node, &doc.format, lt, t)?;
        let copies = (Arc::new(made), stamp);
        let sheet = |k: &str| [BOX, MOMENTS, BOTH_WAYS, SHEET].contains(&k);
        let of = |on_sheet: bool| {
            let params = node.params.iter().filter(move |(k, _)| sheet(k) == on_sheet);
            Changes::of(params.filter(|(_, p)| p.is_animated()).map(|(_, p)| p.changes()))
        };
        // (Along a line they go on by themselves.)
        let own = match (R { node, t: lt }).n("speed", 0.0) == 0.0 {
            true => of(false),
            false => Changes::always(),
        };
        let stays = Stays {
            frame,
            holds: [t; 2],
            own,
            sheet: of(true),
            copies: copies.clone(),
        };
        self.all.insert(id.clone(), stays);
        Ok(copies)
    }
}

/// Every copy as a sprite, at local time `lt` (`t` in the composition).
fn evaluate(id: &str, node: &Node, fmt: &Format, lt: f64, t: f64) -> Result<(Particles, Stamp), RenderError> {
    let bad = |(param, reason): (String, String)| RenderError::BadParam {
        node: id.into(),
        param,
        reason,
    };
    let held = |name: &str, d: Vec<f64>| node.params.get(name).and_then(|p| p.eval(t)).unwrap_or(d);
    let b = held(BOX, vec![0.0, 0.0, fmt.width as f64, fmt.height as f64]);
    let moments = held(MOMENTS, vec![1.0])[0].max(1.0) as usize;
    let both = held(BOTH_WAYS, vec![0.0])[0] > 0.5;
    let sheet = Sheet {
        size: [b[2].max(1e-3), b[3].max(1e-3)],
        pictures: moments * (1 + both as usize),
        frame: [fmt.width as f64, fmt.height as f64],
    };
    let scale = held(SHEET, vec![1.0])[0].max(1e-4);
    let r = R { node, t: lt };
    let anchor = r.two("anchor", [0.0; 2]);
    let opacity = r.n("opacity", 1.0).clamp(0.0, 1.0);
    let off = [b[0] + b[2] / 2.0 - anchor[0], b[1] + b[3] / 2.0 - anchor[1]];
    let tints = colors(node);
    let mut out = Particles {
        data: Vec::new(),
        count: 0,
        bounds: [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
    };
    for p in places(node, lt).map_err(bad)? {
        let (w, h) = (b[2] * p.scale, b[3] * p.scale);
        if !(w.abs() > 1e-4 && h.abs() > 1e-4) || opacity <= 0.0 {
            continue;
        }
        let side = if p.flip { -1.0 } else { 1.0 };
        let (sin, cos) = p.turn.sin_cos();
        let (ox, oy) = (off[0] * p.scale * side, off[1] * p.scale);
        let at = [p.at[0] + cos * ox - sin * oy, p.at[1] + sin * ox + cos * oy];
        // Which moment it shows goes round the sheet, shuffled.
        let k = (hash(0x2ab1, p.i, 9) * moments as f64) as usize % moments;
        let cell = k + if p.flip && both { moments } else { 0 };
        let tint = match tints.len() {
            0 => [1.0; 3],
            n => tints[(hash(0x9c77, p.i, 11) * n as f64) as usize % n],
        };
        let half = h / 2.0;
        out.data.extend([
            at[0] as f32,
            at[1] as f32,
            half as f32,
            p.turn as f32,
            (tint[0] * opacity) as f32,
            (tint[1] * opacity) as f32,
            (tint[2] * opacity) as f32,
            opacity as f32,
            p.velocity[0] as f32,
            p.velocity[1] as f32,
            (w / h - 1.0) as f32,
            4.0 + cell as f32,
        ]);
        let reach = w.hypot(h) / 2.0 + 2.0;
        let a = &mut out.bounds;
        *a = [
            a[0].min(at[0] - reach),
            a[1].min(at[1] - reach),
            a[2].max(at[0] + reach),
            a[3].max(at[1] + reach),
        ];
        out.count += 1;
    }
    if out.count == 0 {
        out.bounds = [0.0; 4];
    }
    let stamp = Stamp {
        columns: sheet.columns(scale) as f64,
        cell: [sheet.size[0] * scale + 2.0 * PAD, sheet.size[1] * scale + 2.0 * PAD],
        half: [sheet.size[0] * scale / 2.0, sheet.size[1] * scale / 2.0],
        from: [0.0; 2],
    };
    Ok((out, stamp))
}

/// Prepares every `instances` node of a flattened document, and all particles
/// that carry a picture. Returns what is wrong, by node.
pub(crate) fn attach(flat: &mut Flat, fonts: &mut geom::Fonts, base: &Path) -> Vec<(String, String)> {
    let mut problems = Vec::new();
    let Ok(order) = flat.doc.reachable_topo_order() else {
        return problems;
    };
    // Who reads each node, looked up once for the whole film: sources come
    // first, so nothing above a node changes before that node's turn.
    let mut readers = None;
    // (Sources first: a crowd may be made of crowds.)
    for id in order {
        if flat.doc.nodes.get(&id).is_some_and(carries) {
            problems.extend(shown(flat, &id, fonts, base).map(|why| (id, why)));
            continue;
        }
        let Some(n) = flat.doc.nodes.get(&id).filter(|n| n.op == "instances").cloned() else {
            continue;
        };
        let Some(source) = n.inputs.get("source").cloned() else {
            problems.push((id.clone(), "`instances` needs an input `source`: what it copies".into()));
            flat.doc.nodes.insert(id, crate::looks::clear());
            continue;
        };
        if let Err((param, why)) = places(&n, 0.0) {
            problems.push((id.clone(), format!("param `{param}`: {why}")));
            flat.doc.nodes.insert(id, crate::looks::clear());
            continue;
        }
        // Copies behind something: shown where it is not.
        let mut at = id.clone();
        if let Some(matte) = n.inputs.get("behind").cloned() {
            at = format!("{id}/copies");
            let mut cut = Node {
                op: "mask".into(),
                ..Default::default()
            };
            cut.params.insert("mode".into(), Param::Text("alpha_inverted".into()));
            cut.inputs.insert("source".into(), at.clone());
            cut.inputs.insert("matte".into(), matte);
            if let Some(chain) = flat.chains.remove(&id) {
                flat.chains.insert(at.clone(), chain);
            }
            flat.doc.nodes.insert(id.clone(), cut);
        }
        let mut n = n;
        n.inputs.remove("behind");
        match merged(flat, &n, &source) {
            Some(path) => {
                flat.doc.nodes.insert(at, path);
            }
            None => {
                let above = readers.get_or_insert_with(|| readers_of(&flat.doc));
                let (ways, all) = ways_up(flat, above, &id);
                let ways = (ways, all && only_moved(flat, above, &id));
                stamped(flat, &at, &id, n, &source, ways, fonts, base)
            }
        }
    }
    problems
}

/// Tells particles which part of the picture they carry each shows, the same
/// whatever size the film is drawn at. Returns what is wrong with them.
fn shown(flat: &mut Flat, id: &str, fonts: &mut geom::Fonts, base: &Path) -> Option<String> {
    let n = &flat.doc.nodes[id];
    if ops::text(n, "shape") != Some("sprite") {
        return Some("it doesn't show its `sprite`: `shape` has to be `sprite` for that".into());
    }
    let source = n.inputs["sprite"].clone();
    let mine = flat.chains.get(id).cloned().unwrap_or_default();
    let r = R { node: n, t: 0.0 };
    let (part, text, given) = (r.v("box"), r.text("box"), n.params.contains_key("box"));
    let (area, keeps) = match (part.as_deref(), text) {
        (Some(&[x, y, w, h]), _) if w > 0.0 && h > 0.0 => ([x, y, w, h], true),
        (_, Some("picture")) => {
            let b = drawn(flat, &source, &mine, fonts, base);
            ([b[0], b[1], (b[2] - b[0]).max(1.0), (b[3] - b[1]).max(1.0)], true)
        }
        _ if given => return Some("param `box`: expected `picture` or [x, y, w, h]".into()),
        // A picture that is one path or text has always been shown with the
        // texture it is drawn into, which comes in blocks: as it is at the
        // film's own size. (Any other fills one as large as the frame.)
        _ if alone(flat, &source) => {
            let b = drawn(flat, &source, &mine, fonts, base);
            let from = [b[0].floor() - 1.0, b[1].floor() - 1.0];
            let long = |k: usize| ((b[k + 2].ceil() + 2.0 - from[k]) / BLOCK).ceil() * BLOCK;
            ([from[0], from[1], long(0), long(1)], false)
        }
        _ => return None,
    };
    let n = flat.doc.nodes.get_mut(id)?;
    n.params.insert(BOX.into(), Param::Vector(area.to_vec()));
    n.params.insert(KEEPS.into(), Param::Number(keeps as u8 as f64));
    None
}

/// Whether a layer is one path or text, however it is moved: drawn into a
/// texture its own size.
fn alone<'a>(flat: &'a Flat, mut id: &'a str) -> bool {
    let read_once = |id: &str| {
        let all = flat.doc.nodes.values().flat_map(|n| n.inputs.values());
        all.filter(|s| *s == id).count() == 1
    };
    loop {
        match flat.doc.nodes.get(id) {
            Some(n) if n.op == "path" || n.op == "text" => return true,
            Some(n) if n.op == "transform" && !ops::undoes(n) => match n.inputs.get("source") {
                Some(s) if read_once(s) => id = s,
                _ => return false,
            },
            _ => return false,
        }
    }
}

/// One path for all copies of a still path, when that is what they are of.
fn merged(flat: &Flat, n: &Node, source: &str) -> Option<Node> {
    let path = flat.doc.nodes.get(source).filter(|s| s.op == "path")?;
    let still = |n: &Node| !n.params.values().any(Param::is_animated);
    let r = R { node: n, t: 0.0 };
    let num = |k: &str, d: f64| R { node: path, t: 0.0 }.n(k, d);
    let tints = ops::text(n, "colors")
        .unwrap_or("")
        .split([' ', ','])
        .filter(|s| !s.is_empty())
        .count();
    let moments = r.two("clock", [0.0; 2]);
    let plain = still(n)
        && still(path)
        && flat.chains.get(source).is_none_or(|c| !c.iter().any(Timing::has_window))
        && r.n("speed", 0.0) == 0.0
        && moments[0] == moments[1]
        && tints < 2
        && r.n("opacity", 1.0) == 1.0
        && num("stroke", 0.0) <= 0.0
        && num("boil", 0.0) == 0.0
        && !path.params.contains_key("texture")
        && !path.params.contains_key("rough")
        && !path.params.contains_key(geom::DRAPE)
        // (Overlapping copies would cut one another out.)
        && ops::text(path, "fill_rule") != Some("evenodd");
    if !plain {
        return None;
    }
    let own = geom::local_path("instances", path, &flat.doc.format, 0.0).ok()?;
    let placed = geom::placement_affine(path, 0.0);
    let anchor = r.two("anchor", [0.0; 2]);
    let mut all = kurbo::BezPath::new();
    let places = places(n, 0.0).ok()?;
    // (Copies of copies of copies would fill the memory.)
    if places.len().saturating_mul(own.elements().len()) > MOST_MERGED {
        return None;
    }
    for p in places {
        let side = if p.flip { -p.scale } else { p.scale };
        let m = ops::Affine::translate(p.at[0], p.at[1])
            .mul(ops::Affine::rotate(p.turn))
            .mul(ops::Affine::scale(side, p.scale))
            .mul(ops::Affine::translate(-anchor[0], -anchor[1]))
            .mul(placed);
        let copy = kurbo::Affine::new(m.0) * own.clone();
        // A mirrored copy winds the other way: turned around, or it would
        // cut out what it overlaps.
        all.extend(match m.det() < 0.0 {
            true => copy.reverse_subpaths(),
            false => copy,
        });
    }
    let mut out = path.clone();
    for k in [
        "kind",
        "to",
        "morph",
        "mix",
        "mix_by",
        "position",
        "anchor",
        "scale",
        "rotation",
        "trim_start",
        "trim_end",
    ] {
        out.params.remove(k);
    }
    out.params.insert("d".into(), Param::Text(all.to_svg()));
    if tints == 1 {
        out.params.insert("color".into(), n.params["colors"].clone());
    }
    Some(out)
}

/// How much a transform enlarges what it is over.
struct Enlarges {
    chain: Vec<Timing>,
    by: ops::Transform<'static>,
    /// That, when it is so much at any time.
    still: Option<f64>,
}

impl Enlarges {
    fn of((n, chain): &(Node, Vec<Timing>), fmt: &Format) -> Enlarges {
        let by = ops::Transform::of(n, fmt).owned();
        Enlarges {
            chain: chain.clone(),
            still: (!by.resizes()).then(|| Self::much(&by, 0.0)),
            by,
        }
    }

    fn much(by: &ops::Transform, t: f64) -> f64 {
        by.at(t).det().abs().sqrt()
    }

    /// None at a time it is not on.
    fn at(&self, t: f64) -> Option<f64> {
        let t = ultrafast_graph::resolve_chain(&self.chain, t)?;
        Some(self.still.unwrap_or_else(|| Self::much(&self.by, t)))
    }

    /// Whether it is as much all the way from `from` to `to`, for sure.
    fn holds(&self, from: f64, to: f64) -> bool {
        match Meanwhile::of(&self.chain, from, to) {
            Meanwhile::Off => true,
            Meanwhile::Goes(..) => self.still.is_some(),
            Meanwhile::Turns => false,
        }
    }
}

/// How much the cameras over a node zoom, the most of them.
struct Zoom {
    /// The transforms from it to the picture, by each way there.
    ways: Vec<Vec<Enlarges>>,
    fmt: Format,
    /// The largest copy.
    size: f64,
    sheet: Sheet,
}

impl Zoom {
    /// How much they do at `t`.
    fn much(&self, t: f64) -> f64 {
        let way = |w: &Vec<Enlarges>| w.iter().filter_map(|e| e.at(t)).product::<f64>();
        self.ways.iter().map(way).fold(1e-3, f64::max)
    }

    /// The sheet's scale at `t`: as large as copies appear, in steps, so it
    /// is not drawn again at every moment of a push.
    fn scale(&self, t: f64) -> f64 {
        let want = (self.much(t) * self.size * FINER).max(1e-3);
        self.sheet.fit((2.0 * want.log2()).ceil().exp2().sqrt())
    }
}

impl Motion for Zoom {
    /// Whole frames, so all moments a frame's motion blur looks at are stamped
    /// from one sheet.
    fn moment(&self, t: f64) -> f64 {
        (t * self.fmt.fps).round() / self.fmt.fps
    }

    fn lasts(&self) -> Option<f64> {
        Some(1.0 / self.fmt.fps)
    }

    /// (Before a camera that goes by, a scale does.)
    fn holds(&self, from: f64, to: f64) -> bool {
        let (from, to) = (from.min(self.moment(from)), to.max(self.moment(to)));
        self.ways.iter().flatten().all(|e| e.holds(from, to))
    }

    /// The sheet's scale, then each picture's middle.
    fn at(&self, t: f64) -> Vec<f64> {
        let s = self.scale(self.moment(t));
        let mut out = vec![s, s, -s, s];
        for k in 0..self.sheet.pictures {
            out.extend(self.sheet.center(k, s));
        }
        out
    }
}

/// The transforms on one way from a layer to the output, and their clocks.
type Way = Vec<(Node, Vec<Timing>)>;

/// The nodes that read each node.
fn readers_of(doc: &Document) -> HashMap<NodeId, Vec<NodeId>> {
    let mut readers: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (r, n) in &doc.nodes {
        for s in n.inputs.values() {
            match readers.get_mut(s) {
                Some(all) => all.push(r.clone()),
                None => {
                    readers.insert(s.clone(), vec![r.clone()]);
                }
            }
        }
    }
    readers
}

/// Every way from `id` to the output, as the transforms on it, and whether these
/// are all of them.
fn ways_up(flat: &Flat, readers: &HashMap<NodeId, Vec<NodeId>>, id: &str) -> (Vec<Way>, bool) {
    let mut out = Vec::new();
    let mut stack: Vec<(&str, Way)> = vec![(id, Vec::new())];
    let mut steps = 0;
    while let Some((at, way)) = stack.pop() {
        steps += 1;
        // (A layer read in very many places: the first of them say enough.)
        if steps > 4000 || out.len() >= 32 {
            return (out, false);
        }
        if at == flat.doc.output {
            out.push(way.clone());
        }
        for r in readers.get(at).into_iter().flatten() {
            let n = &flat.doc.nodes[r];
            let mut way = way.clone();
            if n.op == "transform" {
                let chain = flat.chains.get(r).cloned().unwrap_or_default();
                way.push((n.clone(), chain));
            }
            stack.push((r, way));
        }
    }
    (out, true)
}

/// Whether nothing but transforms puts what `id` shows elsewhere on its way to
/// the output.
fn only_moved(flat: &Flat, readers: &HashMap<NodeId, Vec<NodeId>>, id: &str) -> bool {
    let mut seen = HashSet::new();
    let mut todo = vec![id];
    while let Some(at) = todo.pop() {
        for r in readers.get(at).into_iter().flatten() {
            if !seen.insert(r) {
                continue;
            }
            let there = matches!(
                flat.doc.nodes[r].op.as_str(),
                "transform"
                    | "over"
                    | "blend"
                    | "composite"
                    | "mix"
                    | "mask"
                    | "opacity"
                    | "crop"
                    | "toon"
                    | "relight"
                    | "adjust"
                    | "levels"
                    | "color_matrix"
                    | "tint"
                    | "lut"
                    | "invert"
                    | "threshold"
                    | "blur"
            );
            if !there {
                return false;
            }
            todo.push(r);
        }
    }
    true
}

/// Whether some copy of `n` shows what its source has at `r`: on the frame or a
/// frame's size around it, as it is looked at now and then only.
fn shows(n: &Node, mine: &[Timing], ways: &[Way], fmt: &Format, r: ops::Rect) -> bool {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let looks = (2.0 * fmt.duration).clamp(8.0, 60.0) as u32;
    (0..=looks).any(|i| {
        let t = fmt.duration * f64::from(i) / f64::from(looks);
        let Some(lt) = ultrafast_graph::resolve_chain(mine, t) else {
            return false;
        };
        let Ok(copies) = places(n, lt) else {
            return true;
        };
        let anchor = R { node: n, t: lt }.two("anchor", [0.0; 2]);
        ways.iter().any(|way| {
            let there = way.iter().filter_map(|(n, chain)| {
                let t = ultrafast_graph::resolve_chain(chain, t)?;
                Some(ops::transform_affine(n, fmt, t))
            });
            let there = there.fold(ops::Affine::IDENTITY, |m, next| next.mul(m));
            copies.iter().any(|p| {
                let m = there
                    .mul(ops::Affine::translate(p.at[0], p.at[1]))
                    .mul(ops::Affine::rotate(p.turn))
                    .mul(ops::Affine::scale(if p.flip { -p.scale } else { p.scale }, p.scale))
                    .mul(ops::Affine::translate(-anchor[0], -anchor[1]));
                let b = [(r[0], r[1]), (r[2], r[1]), (r[0], r[3]), (r[2], r[3])]
                    .map(|(x, y)| m.apply(x, y))
                    .iter()
                    .fold(ops::EMPTY, |b, &(x, y)| ops::union(b, [x, y, x, y]));
                b[0] < 2.0 * w && b[1] < 2.0 * h && b[2] > -w && b[3] > -h
            })
        })
    })
}

/// The sheet `at` is stamped from, and `at` as the node that stamps it. `ways`:
/// how that gets to the output, and whether that is all that moves it.
#[allow(clippy::too_many_arguments)]
fn stamped(
    flat: &mut Flat,
    at: &str,
    id: &str,
    mut n: Node,
    source: &str,
    (ways, plain): (Vec<Way>, bool),
    fonts: &mut geom::Fonts,
    base: &Path,
) {
    let fmt = flat.doc.format;
    let frame = [fmt.width as f64, fmt.height as f64];
    let r = R { node: &n, t: 0.0 };
    let clock = r.two("clock", [0.0; 2]);
    let mut moments = match clock[0] == clock[1] {
        true => 1,
        false => r.n("moments", DEFAULT_MOMENTS).clamp(1.0, 64.0) as usize,
    };
    let some_flip = n
        .params
        .get("flip")
        .is_some_and(|p| p.is_animated() || p.eval(0.0).is_some_and(|v| v[0] > 0.0));
    let faces = r.text("along").is_some() && r.on("face", true) && !r.on("turn", false);
    let both = some_flip || faces;
    // The part of the source that is stamped: as given, or all it fills.
    let mine = flat.chains.get(at).cloned().unwrap_or_default();
    let area = match r.v("box").as_deref() {
        Some([x, y, w, h, ..]) => [*x, *y, *w, *h],
        _ => {
            let mut all = spots(flat, source, &mine, fonts, base);
            // (A sheet that held what is a long way off as well would be a blur.)
            if all.len() > 1 && plain {
                let near: Spots = all
                    .iter()
                    .copied()
                    .filter(|r| shows(&n, &mine, &ways, &fmt, *r))
                    .collect();
                all = if near.is_empty() { all } else { near };
            }
            let b = roomy(match goes_on(&all, &fmt) {
                true => [0.0, 0.0, frame[0], frame[1]],
                false => around(&all, &fmt),
            });
            [b[0], b[1], b[2] - b[0], b[3] - b[1]]
        }
    };
    let area = [area[0], area[1], area[2].max(1.0), area[3].max(1.0)];
    // The largest any copy is, over a while.
    let size = (0..8)
        .filter_map(|i| places(&n, fmt.duration * i as f64 / 7.0).ok())
        .flatten()
        .map(|p| p.scale.abs())
        .fold(0.0, f64::max)
        .max(1e-3);
    let sheet = |moments: usize| Sheet {
        size: [area[2], area[3]],
        pictures: moments * (1 + both as usize),
        frame,
    };
    let moving = |(n, c): &(Node, Vec<Timing>)| n.is_animated() || c.iter().any(Timing::has_window);
    let moving = ways.iter().flatten().any(moving);
    let way = |w: &Way| w.iter().map(|m| Enlarges::of(m, &fmt)).collect();
    let mut zoom = Zoom {
        ways: ways.iter().map(way).collect(),
        fmt,
        size,
        sheet: sheet(moments),
    };
    // Fewer moments rather than soft ones: at its largest, a copy keeps at
    // least this much of its sharpness.
    let widest = (0..=24)
        .map(|i| zoom.much(fmt.duration * i as f64 / 24.0))
        .fold(1e-3, f64::max)
        * size;
    while moments > 2 && zoom.sheet.fit(widest) < 0.75 * widest {
        moments -= 1;
        zoom.sheet = sheet(moments);
    }
    let pictures = zoom.sheet.pictures;
    // (from, len) of the numbers a param is.
    let of: Box<dyn Fn(usize, usize) -> Param> = if moving {
        let shared: Arc<Shared> = Shared::new(zoom);
        Box::new(move |from, len| {
            Param::Computed(Computed {
                of: shared.clone(),
                from,
                len,
            })
        })
    } else {
        let all = zoom.at(0.0);
        Box::new(move |from, len| match len {
            1 => Param::Number(all[from]),
            _ => Param::Vector(all[from..from + len].to_vec()),
        })
    };
    let mut layers: Vec<NodeId> = Vec::new();
    for k in 0..pictures {
        let (moment, flip) = (k % moments, k >= moments);
        let u = if moments > 1 {
            moment as f64 / moments as f64
        } else {
            0.0
        };
        let ahead = clock[0] + (clock[1] - clock[0]) * u;
        let top = later(flat, source, &mine, ahead, &format!("{id}/m{moment}"));
        let put = format!("{id}/p{k}");
        let mut t = Node {
            op: "transform".into(),
            ..Default::default()
        };
        let mid = [area[0] + area[2] / 2.0, area[1] + area[3] / 2.0];
        t.params.insert("anchor".into(), Param::Vector(mid.to_vec()));
        t.params.insert("position".into(), of(4 + 2 * k, 2));
        t.params.insert("scale".into(), of(if flip { 2 } else { 0 }, 2));
        t.inputs.insert("source".into(), top);
        flat.doc.nodes.insert(put.clone(), t);
        layers.push(put);
    }
    let mut over = layers[0].clone();
    for (k, l) in layers.iter().enumerate().skip(1) {
        let up = if k + 1 == layers.len() {
            format!("{id}/sheet")
        } else {
            format!("{id}/sheet{k}")
        };
        let mut o = Node {
            op: "over".into(),
            ..Default::default()
        };
        o.inputs.insert("fg".into(), l.clone());
        o.inputs.insert("bg".into(), over);
        flat.doc.nodes.insert(up.clone(), o);
        over = up;
    }
    n.inputs = BTreeMap::from([("source".to_string(), over)]);
    n.params.insert(BOX.into(), Param::Vector(area.to_vec()));
    n.params.insert(MOMENTS.into(), Param::Number(moments as f64));
    n.params.insert(BOTH_WAYS.into(), Param::Number(both as u8 as f64));
    n.params.insert(SHEET.into(), of(0, 1));
    flat.doc.nodes.insert(at.to_string(), n);
}

/// `source` with all under it `ahead` seconds later on its clock (as it is,
/// when that is 0). Returns its id.
fn later(flat: &mut Flat, source: &str, mine: &[Timing], ahead: f64, name: &str) -> NodeId {
    if ahead == 0.0 {
        return source.to_string();
    }
    let mut under: Vec<NodeId> = vec![source.to_string()];
    let mut seen: HashSet<NodeId> = under.iter().cloned().collect();
    let mut k = 0;
    while k < under.len() {
        for s in flat
            .doc
            .nodes
            .get(&under[k])
            .into_iter()
            .flat_map(|n| n.inputs.values())
        {
            if seen.insert(s.clone()) {
                under.push(s.clone());
            }
        }
        k += 1;
    }
    let named = |id: &str| format!("{name}/{id}");
    let mut read = outside::Ahead::new(name);
    for id in &under {
        let Some(mut n) = flat.doc.nodes.get(id).cloned() else {
            continue;
        };
        for s in n.inputs.values_mut() {
            if seen.contains(s) {
                *s = named(s);
            }
        }
        // Its own clock is moved: inside the windows it shares with the
        // copies, which stay.
        let mut chain = flat.chains.get(id).cloned().unwrap_or_default();
        let shared = chain.iter().zip(mine).take_while(|(a, b)| a == b).count();
        // (What the instance it is in was given stays on that one's clock.)
        let speed: f64 = chain[shared..].iter().map(|c| c.speed).product();
        read.read(&mut n, ahead * speed);
        chain.insert(
            shared,
            Timing {
                offset: -ahead,
                ..Default::default()
            },
        );
        flat.chains.insert(named(id), chain);
        flat.doc.nodes.insert(named(id), n);
    }
    named(source)
}

/// The part of the plane `source` fills, over its first while, and a little
/// room around it.
pub(crate) fn fills(flat: &Flat, source: &str, mine: &[Timing], fonts: &mut geom::Fonts, base: &Path) -> ops::Rect {
    roomy(drawn(flat, source, mine, fonts, base))
}

fn roomy(all: ops::Rect) -> ops::Rect {
    [all[0] - 1.0, all[1] - 1.0, all[2] + 1.0, all[3] + 1.0]
}

/// The same without the room.
fn drawn(flat: &Flat, source: &str, mine: &[Timing], fonts: &mut geom::Fonts, base: &Path) -> ops::Rect {
    around(&spots(flat, source, mine, fonts, base), &flat.doc.format)
}

/// All of `spots`: what has no end is cut to the frame, and so is nothing.
fn around(spots: &[ops::Rect], fmt: &Format) -> ops::Rect {
    let frame = [0.0, 0.0, fmt.width as f64, fmt.height as f64];
    let all = spots.iter().copied().fold(ops::EMPTY, ops::union);
    if all[0] > all[2] || all[1] > all[3] {
        return frame;
    }
    std::array::from_fn(|k| if all[k].abs() >= 1e8 { frame[k] } else { all[k] })
}

/// Whether these go on for frames and frames on every side, as a sheet laid under
/// or over all else does: a picture of all that would be a blur.
fn goes_on(spots: &[ops::Rect], fmt: &Format) -> bool {
    let size = [fmt.width as f64, fmt.height as f64];
    let far = 3.0 * size[0].max(size[1]);
    let all = spots.iter().copied().fold(ops::EMPTY, ops::union);
    (0..2).all(|k| all[k] < -far && all[k + 2] > size[k] + far)
}

/// Where a layer shows anything: boxes far apart from one another. (What a
/// drawing leaves out is often put a long way off.)
type Spots = Vec<ops::Rect>;

/// Puts `r` in too, in one with what is near it.
fn put(spots: &mut Spots, mut r: ops::Rect, fmt: &Format) {
    if r[0] > r[2] || r[1] > r[3] {
        return;
    }
    // (Nearer than either is large, or the frame.)
    let long = |r: &ops::Rect| (r[2] - r[0]).max(r[3] - r[1]);
    let near = |a: &ops::Rect, b: &ops::Rect| {
        let room = long(a).max(long(b)).max(fmt.width.max(fmt.height) as f64);
        (0..2).all(|k| a[k] - room <= b[k + 2] && b[k] - room <= a[k + 2])
    };
    while let Some(k) = spots.iter().position(|s| near(s, &r)) {
        r = ops::union(r, spots.swap_remove(k));
    }
    spots.push(r);
    while spots.len() > 8 {
        // (The two that grow least by it are one from here on.)
        let grows = |&(i, j): &(usize, usize)| {
            let (a, b) = (&spots[i], &spots[j]);
            long(&ops::union(*a, *b)) - long(a).max(long(b))
        };
        let pairs = (1..spots.len()).flat_map(|j| (0..j).map(move |i| (i, j)));
        let least = pairs.min_by(|a, b| grows(a).total_cmp(&grows(b)));
        let (i, j) = least.expect("two spots");
        let b = spots.swap_remove(j);
        spots[i] = ops::union(spots[i], b);
    }
}

fn join(mut a: Spots, b: &[ops::Rect], fmt: &Format) -> Spots {
    b.iter().for_each(|r| put(&mut a, *r, fmt));
    a
}

/// Where `source` shows anything over its first while (or has anything, if none of
/// it is ever to be seen).
fn spots(flat: &Flat, source: &str, mine: &[Timing], fonts: &mut geom::Fonts, base: &Path) -> Spots {
    let doc = &flat.doc;
    // From when it is on screen.
    let start: f64 = mine
        .iter()
        .fold((0.0, 1.0, 0.0), |(start, speed, shown): (f64, f64, f64), c| {
            let shown = c.in_point.map_or(shown, |v| shown.max(start + v / speed.max(1e-6)));
            (
                start + c.offset / speed.max(1e-6),
                speed * c.speed.abs().max(1e-6),
                shown,
            )
        })
        .2;
    let span = doc.format.duration.clamp(0.1, 8.0);
    let mut over_time = |what: What| {
        let mut all = Spots::new();
        for i in 0..MEASURED {
            let t = start + span * i as f64 / MEASURED as f64;
            let now = filled(flat, source, t, what, fonts, base, &mut Default::default());
            all = join(all, &now, &doc.format);
        }
        all
    };
    match over_time(What::Shows) {
        none if none.is_empty() => over_time(What::IsThere),
        all => all,
    }
}

/// What of a layer is looked for.
#[derive(Clone, Copy, PartialEq)]
enum What {
    /// All that it has, to be seen or not.
    IsThere,
    /// What may be seen of it.
    Shows,
    /// What may be seen and isn't black: all of it that a matte read by its
    /// brightness lets through.
    Shines,
}

/// Where `id` has any of `what` at `t`.
fn filled(
    flat: &Flat,
    id: &str,
    t: f64,
    what: What,
    fonts: &mut geom::Fonts,
    base: &Path,
    known: &mut [HashMap<NodeId, Spots>; 3],
) -> Spots {
    if let Some(r) = known[what as usize].get(id) {
        return r.clone();
    }
    known[what as usize].insert(id.to_string(), Spots::new());
    let Some(n) = flat.doc.nodes.get(id) else {
        return Spots::new();
    };
    // (A light, which isn't drawn itself, shows on what is there.)
    if let ("toon", Some(on)) = (n.op.as_str(), n.inputs.get("source")) {
        let r = filled(flat, on, t, what, fonts, base, known);
        known[what as usize].insert(id.to_string(), r.clone());
        return r;
    }
    let fmt = &flat.doc.format;
    let Ok(def) = ops::resolve(id, n) else {
        return vec![ops::UNBOUNDED];
    };
    let Ok(ports) = ops::connected_ports(def, id, n) else {
        return vec![ops::UNBOUNDED];
    };
    let chain = flat.chains.get(id).map_or(&[][..], Vec::as_slice);
    let own = ultrafast_graph::resolve_chain(chain, t);
    if own.is_some() && what != What::IsThere && never_shows(n) {
        return Spots::new();
    }
    let mut ins: Vec<Spots> = ports
        .iter()
        .map(|p| {
            let what = own.map_or(what, |lt| reads(n, p, lt, what));
            filled(flat, &n.inputs[p], t, what, fonts, base, known)
        })
        .collect();
    let grown = |of: Option<&Spots>, x: f64, y: f64| -> Spots {
        let of = of.into_iter().flatten();
        of.map(|b| [b[0] - x, b[1] - y, b[2] + x, b[3] + y]).collect()
    };
    let r = match own {
        None => ops::passthrough(def, ins.len()).map_or_else(Spots::new, |k| ins.swap_remove(k)),
        Some(lt) => match n.op.as_str() {
            "path" | "text" => {
                let g = match n.op.as_str() {
                    "path" => geom::path(id, n, fmt, lt, ops::Affine::IDENTITY),
                    _ => geom::text_node(id, n, fmt, lt, ops::Affine::IDENTITY, fonts, base),
                };
                match g {
                    Ok(g) if !g.is_empty() && g.bounds[0] <= g.bounds[2] => outlines(&g, fmt),
                    _ => Spots::new(),
                }
            }
            "instances" => evaluate(id, n, fmt, lt, t).map_or_else(|_| Spots::new(), |(p, _)| each(&p, fmt)),
            "particles" => flown(id, n, lt).into_iter().collect(),
            // (An empty layer has no end, and nothing in it.)
            "solid" if n.params == crate::looks::clear().params => Spots::new(),
            "solid" if what == What::Shines && black(def, id, n, fmt, lt) => Spots::new(),
            // (A glow ends where it is clear.)
            "gradient" => {
                let mut v = Vec::with_capacity(def.params);
                let read = ops::pack(def, id, n, fmt, lt, None, &mut v);
                vec![read.map_or(ops::UNBOUNDED, |()| ops::shown(def, &v))]
            }
            // (Its map moves a point so far at most.)
            "displace" => {
                let [x, y] = R { node: n, t: lt }.two("amount", [20.0; 2]);
                grown(ins.first(), x.abs(), y.abs())
            }
            // (It is cut out of its source, blurred.)
            "shader" if crate::expand::is_outline(n) => ins.into_iter().next().unwrap_or_default(),
            "blur" => {
                let radius = n.params.get("radius").and_then(|p| p.eval(lt)).map_or(8.0, |v| v[0]);
                // (A path's soft edge grows with the path's own scale.)
                let stretch = crate::texture::own(n, lt).map_or(1.0, |m| {
                    let [a, b, c, d, ..] = m.0;
                    a.hypot(b).max(c.hypot(d))
                });
                let far = 3.0 * radius * stretch;
                grown(ins.first(), far, far)
            }
            "over" | "blend" | "mix" => ins.into_iter().fold(Spots::new(), |all, r| join(all, &r, fmt)),
            "composite" if matches!(ops::text(n, "operator"), None | Some("over" | "plus")) => {
                ins.into_iter().fold(Spots::new(), |all, r| join(all, &r, fmt))
            }
            // Of each of its inputs' with each of the other's.
            _ => {
                ins.iter_mut().filter(|r| r.is_empty()).for_each(|r| r.push(ops::EMPTY));
                let none = vec![ops::EMPTY];
                let (a, b) = (ins.first().unwrap_or(&none), ins.get(1).unwrap_or(&none));
                let mut all = Spots::new();
                for (a, b) in a.iter().flat_map(|a| b.iter().map(move |b| (*a, *b))) {
                    let two = [a, b];
                    put(
                        &mut all,
                        ops::bounds(def, n, fmt, lt, &two[..ins.len().min(2)], None),
                        fmt,
                    );
                }
                all
            }
        },
    };
    let r: Spots = r.into_iter().filter(|r| r[0] <= r[2] && r[1] <= r[3]).collect();
    known[what as usize].insert(id.to_string(), r.clone());
    r
}

/// Whether `n` is there and never to be seen, whatever its size.
fn never_shows(n: &Node) -> bool {
    let fades = matches!(
        n.op.as_str(),
        "path" | "text" | "shape" | "image" | "video" | "particles" | "instances" | "opacity"
    );
    let none = |p: &Param| p.changes().is_never() && p.eval(0.0).is_some_and(|v| v[0] <= 0.0);
    fades && n.params.get("opacity").is_some_and(none)
}

/// Whether the layer `n` of one colour is black, and stays so.
fn black(def: &ops::OpDef, id: &str, n: &Node, fmt: &Format, lt: f64) -> bool {
    let mut v = Vec::with_capacity(def.params);
    let read = ops::pack(def, id, n, fmt, lt, None, &mut v);
    read.is_ok() && v.len() >= 3 && v[..3] == [0.0; 3] && n.changes().is_never()
}

/// What to look for in what `n` reads at `port`, looking for `what` in it.
fn reads(n: &Node, port: &str, lt: f64, what: What) -> What {
    let text = |name: &str| ops::text(n, name);
    let at = |name: &str| n.params.get(name).and_then(|p| p.eval(lt)).map_or(0.0, |v| v[0]);
    let black_stays = match n.op.as_str() {
        "over" | "mix" | "mask" | "opacity" | "crop" | "transform" | "blur" | "displace" => true,
        "blend" => text("mode") != Some("divide"),
        "composite" => matches!(text("operator"), None | Some("over" | "plus" | "multiply")),
        "levels" => at("in_black") >= 0.0 && at("out_black") <= 0.0,
        _ => false,
    };
    match what {
        What::IsThere => What::IsThere,
        _ if n.op == "mask" && port != "source" => match text("mode") {
            Some("luma") => What::Shines,
            _ => What::Shows,
        },
        What::Shines if !black_stays => What::Shows,
        what => what,
    }
}

/// Where these outlines are.
fn outlines(g: &geom::Geometry, fmt: &Format) -> Spots {
    let all = g.bounds.map(f64::from);
    // (So near to one another they are in one.)
    let near = (all[2] - all[0]).max(all[3] - all[1]) <= fmt.width.max(fmt.height) as f64;
    if near || !g.images.is_empty() {
        return vec![all];
    }
    let mut out = Spots::new();
    for l in g.segments.chunks_exact(8) {
        let [x, y, u, v] = [l[0], l[1], l[2], l[3]].map(f64::from);
        put(&mut out, [x.min(u), y.min(v), x.max(u), y.max(v)], fmt);
    }
    out
}

/// Where each of these copies is.
fn each(copies: &Particles, fmt: &Format) -> Spots {
    let mut all = Spots::new();
    for p in copies.data.chunks_exact(12) {
        let [x, y, half, wider] = [p[0], p[1], p[2], p[10]].map(f64::from);
        let reach = (half * (wider + 1.0)).hypot(half) + 2.0;
        put(&mut all, [x - reach, y - reach, x + reach, y + reach], fmt);
    }
    all
}

/// Where particles fly until they are looked at again. (None: nowhere.)
fn flown(id: &str, n: &Node, lt: f64) -> Option<ops::Rect> {
    // (More often than the rest: one may live for a moment only.)
    const LOOKS: u32 = 4;
    const STEP: f64 = 8.0 / (MEASURED as f64 * LOOKS as f64);
    let at = |k: u32| particles::evaluate(id, n, lt + f64::from(k) * STEP).ok();
    let there = (0..LOOKS).filter_map(at).filter(|p| p.count > 0).map(|p| {
        // (As far as the fastest gets, back and forth.)
        let fast = p
            .data
            .chunks_exact(12)
            .fold([0.0f32; 2], |v, one| [v[0].max(one[8].abs()), v[1].max(one[9].abs())]);
        let [x, y] = fast.map(|v| f64::from(v) * STEP);
        let b = p.bounds;
        [b[0] - x, b[1] - y, b[2] + x, b[3] + y]
    });
    there.reduce(ops::union)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(params: &str) -> Node {
        serde_json::from_str(&format!(r#"{{"op":"instances","params":{{{params}}}}}"#)).unwrap()
    }

    #[test]
    fn copies_spread_and_stand_in_order() {
        let n = node(r#""scatter":[100,200,800,100],"count":60,"scale":[0.5,1],"flip":0.5"#);
        let p = places(&n, 0.0).unwrap();
        assert_eq!(p.len(), 60);
        assert!(p.windows(2).all(|w| w[0].at[1] <= w[1].at[1]));
        assert!(
            p.iter()
                .all(|p| (100.0..=900.0).contains(&p.at[0]) && (200.0..=300.0).contains(&p.at[1]))
        );
        assert!(p.iter().all(|p| (0.5..=1.0).contains(&p.scale)));
        let flipped = p.iter().filter(|p| p.flip).count();
        assert!((18..=42).contains(&flipped), "{flipped}");
        // No two on top of one another, as random places would be.
        let near = |a: &Place, b: &Place| (a.at[0] - b.at[0]).hypot(a.at[1] - b.at[1]);
        let least = (0..60)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| near(&p[i], &p[j]))
            .fold(f64::MAX, f64::min);
        assert!(least > 8.0, "{least}");
        assert_eq!(format!("{p:?}"), format!("{:?}", places(&n, 9.0).unwrap()));
    }

    #[test]
    fn rows_lines_and_points() {
        let g = places(
            &node(r#""grid":[3,2],"spacing":[10,20],"position":[5,5],"sort":false"#),
            0.0,
        )
        .unwrap();
        assert_eq!(g.iter().map(|p| p.at).collect::<Vec<_>>()[4], [15.0, 25.0]);
        let l = node(r#""along":"M0 0H100V100","spacing":50,"speed":20"#);
        let at = |t: f64| places(&l, t).unwrap();
        assert_eq!(at(0.0).len(), 4);
        let mut xs: Vec<[f64; 2]> = at(1.0).iter().map(|p| p.at).collect();
        xs.sort_by(|a, b| (a[0] + a[1]).total_cmp(&(b[0] + b[1])));
        assert_eq!(xs, [[20.0, 0.0], [70.0, 0.0], [100.0, 20.0], [100.0, 70.0]]);
        // Round again at the end, at the speed of the walk.
        assert!(at(1.0).iter().any(|p| p.velocity == [20.0, 0.0]));
        assert!(at(9.0).iter().all(|p| p.at[0] <= 100.0 && p.at[1] <= 100.0));
        // Walking left, they face left.
        let back = places(&node(r#""along":"M100 0H0","spacing":50,"speed":20"#), 0.0).unwrap();
        assert!(back.iter().all(|p| p.flip));
        let p = places(&node(r#""points":[1,2,3,4]"#), 0.0).unwrap();
        assert_eq!((p.len(), p[1].at), (2, [3.0, 4.0]));
        assert!(places(&node(""), 0.0).is_err());
        // No more than are allowed, whatever says how many there are.
        for (many, given) in [
            (5, r#""scatter":[0,0,9,9],"count":60"#),
            (5, r#""inside":"M0 0H9V9H0Z","count":60"#),
            (5, r#""grid":{"expr":["4 + 5","2"]},"spacing":9"#),
            (5, r#""along":"M0 0H1000","spacing":10"#),
            (3, r#""points":[1,2,3,4,5,6]"#),
        ] {
            let given = format!(r#"{given},"most":5"#);
            assert_eq!(places(&node(&given), 0.0).unwrap().len(), many, "{given}");
        }
    }

    #[test]
    fn a_grid_of_any_size_is_cut_off() {
        let g = places(&node(r#""grid":[1e300,1e300],"spacing":9,"most":7"#), 0.0).unwrap();
        assert_eq!(g.len(), 7);
    }

    #[test]
    fn nearer_is_larger() {
        let p = places(&node(r#""points":[0,100,0,150,0,200],"depth":[100,0.2,200,1]"#), 0.0).unwrap();
        let s: Vec<f64> = p.iter().map(|p| p.scale).collect();
        assert!(
            (s[0] - 0.2).abs() < 1e-9 && (s[1] - 0.6).abs() < 1e-9 && (s[2] - 1.0).abs() < 1e-9,
            "{s:?}"
        );
    }

    #[test]
    fn a_sheet_holds_all_its_pictures() {
        for (size, pictures, want) in [
            ([80.0, 200.0], 8, 1.0),
            ([600.0, 700.0], 12, 1.0),
            ([30.0, 40.0], 16, 3.0),
        ] {
            let s = Sheet {
                size,
                pictures,
                frame: [1920.0, 1080.0],
            };
            let k = s.fit(want);
            assert!(k <= want);
            for i in 0..pictures {
                let c = s.center(i, k);
                assert!(c[0] - size[0] * k / 2.0 >= 0.0 && c[0] + size[0] * k / 2.0 <= 1920.0);
                assert!(c[1] - size[1] * k / 2.0 >= 0.0 && c[1] + size[1] * k / 2.0 <= 1080.0);
            }
        }
    }

    fn flat(json: &str) -> Flat {
        Document::from_json(json).unwrap().flatten().unwrap()
    }

    fn attached(nodes: &str) -> Flat {
        let mut f = flat(&format!(
            r##"{{"version":1,"format":{{"width":1920,"height":1080,"fps":30,"duration":4}},"output":"o","nodes":{{{nodes}}}}}"##
        ));
        let problems = attach(&mut f, &mut geom::Fonts::new(), Path::new("."));
        assert!(problems.is_empty(), "{problems:?}");
        f
    }

    #[test]
    fn one_still_path_is_merged() {
        let f = attached(
            r##""blade":{"op":"path","params":{"d":"M0 0 L4 0 L2 -30 Z","color":"#3a7a2a","toon":false}},
            "o":{"op":"instances","inputs":{"source":"blade"},"params":{"scatter":[0,600,1920,200],"count":500,"flip":0.5}}"##,
        );
        assert_eq!(f.doc.nodes["o"].op, "path");
        assert!(f.doc.nodes["o"].inputs.is_empty());
        let Param::Text(d) = &f.doc.nodes["o"].params["d"] else {
            panic!()
        };
        assert_eq!(geom::outline(d).unwrap().len(), 500);
    }

    #[test]
    fn others_are_stamped_from_a_sheet() {
        let f = attached(
            r##""body":{"op":"path","params":{"d":"M-20 -80h40v80h-40Z","rotation":{"keys":[[0,-9],[1,9]]}}},
            "head":{"op":"path","params":{"kind":"circle","center":[0,-95],"radius":15}},"man":{"op":"over","inputs":["body","head"]},
            "o":{"op":"instances","inputs":{"source":"man"},"params":{"scatter":[0,600,1920,200],"count":50,"clock":[0,1],"moments":4,"flip":0.5}}"##,
        );
        let o = &f.doc.nodes["o"];
        assert_eq!(o.op, "instances");
        let b = o.params[BOX].eval(0.0).unwrap();
        // All of it, with a little room.
        assert!(b[0] < -20.0 && b[1] < -109.0 && b[1] > -114.0 && b[2] < 70.0, "{b:?}");
        assert_eq!(o.params[MOMENTS], Param::Number(4.0));
        // Four moments each way: one second's walk, a quarter apart.
        assert!(f.doc.nodes.contains_key("o/p7") && !f.doc.nodes.contains_key("o/p8"));
        assert_eq!(f.chains["o/m2/body"][0].offset, -0.5);
        let scale = |k: &str| f.doc.nodes[k].params["scale"].eval(0.0).unwrap();
        let s = scale("o/p0")[0];
        assert!(s >= FINER);
        assert_eq!(scale("o/p4"), [-s, s]);
        f.doc.reachable_topo_order().unwrap();
    }

    /// Who reads what is looked up once for a film. A crowd of crowds, crowds
    /// of one and the same layer and a crowd that two cameras show are drawn
    /// as large as the nearest camera over each of them asks for.
    #[test]
    fn crowds_of_crowds_know_the_cameras_over_them() {
        let f = attached(
            r##""body":{"op":"path","params":{"d":"M-20 -80h40v80h-40Z"}},"hat":{"op":"path","params":{"d":"M-20 -95h40v15h-40Z"}},
            "man":{"op":"over","inputs":["body","hat"]},"wall":{"op":"path","params":{"d":"M0 0h9v9h-9Z"}},
            "pair":{"op":"instances","inputs":{"source":"man"},"params":{"points":[0,0,60,0]}},
            "ranks":{"op":"instances","inputs":{"source":"pair","behind":"wall"},"params":{"points":[0,0,150,0],"clock":[0,1],"moments":3}},
            "camera":{"op":"transform","inputs":{"source":"ranks"},"params":{"scale":{"keys":[[0,1],[4,2]]}}},
            "close":{"op":"transform","inputs":{"source":"pair"},"params":{"scale":3}},
            "others":{"op":"instances","inputs":{"source":"man"},"params":{"points":[0,0,60,0]}},
            "far":{"op":"transform","inputs":{"source":"others"},"params":{"scale":0.5}},
            "two":{"op":"over","inputs":["camera","close"]},"o":{"op":"over","inputs":["two","far"]}"##,
        );
        let sheet = |id: &str, t: f64| f.doc.nodes[id].params[SHEET].eval(t).unwrap()[0];
        // (Half as fine again, and in steps of the root of two.)
        for (id, t, want) in [
            ("pair", 0.0, 32f64.sqrt()),
            ("pair", 4.0, 32f64.sqrt()),
            ("ranks/copies", 0.0, 2.0),
            ("ranks/copies", 4.0, 4.0),
            ("others", 0.0, 1.0),
            // (The crowd in the crowd, at another of its moments.)
            ("ranks/m1/pair", 0.0, 32f64.sqrt()),
        ] {
            assert!((sheet(id, t) - want).abs() < 1e-9, "{id} at {t}: {}", sheet(id, t));
        }
        f.doc.reachable_topo_order().unwrap();
    }

    #[test]
    fn a_layer_alone_is_stamped_whole() {
        // (Laid over nothing, which has no end.)
        let dot = r##""dot":{"op":"path","params":{"kind":"circle","center":[0,0],"radius":10,"texture":"grain"}}"##;
        let f = attached(&format!(
            r##""all":{{"op":"over","inputs":["dot"]}},{dot},
            "o":{{"op":"instances","params":{{"points":[100,90,300,90]}},"inputs":{{"source":"all"}}}}"##
        ));
        let Some(Param::Vector(b)) = f.doc.nodes["o"].params.get(BOX) else {
            panic!("no box")
        };
        assert_eq!(*b, [-11.0, -11.0, 22.0, 22.0]);
    }

    /// What never shows, or lies a long way off where no copy shows it, takes no
    /// room on a sheet that something else is on.
    #[test]
    fn a_sheet_holds_what_may_show() {
        let copied = |others: &str| {
            let f = attached(&format!(
                r##""man":{{"op":"path","params":{{"d":"M-20 -80h40v80h-40Z"}}}},
                "hat":{{"op":"path","params":{{"d":"M-10 -90h20v10h-20Z"}}}},{others},
                "o":{{"op":"instances","params":{{"points":[100,90,300,90]}},"inputs":{{"source":"all"}}}}"##
            ));
            f.doc.nodes["o"].params[BOX].eval(0.0).unwrap()
        };
        let all = r##""all":{"op":"over","inputs":["other","man","hat"]}"##;
        let sheet = |opacity: &str| {
            copied(&format!(
                r##""other":{{"op":"path","params":{{"d":"M-3000 -3000h6000v6000h-6000Z","opacity":{opacity}}}}},{all}"##
            ))
        };
        let man = [-21.0, -91.0, 42.0, 92.0];
        assert_eq!(sheet("0"), man);
        assert_eq!(sheet(r##"{"expr":"0.5*0"}"##), man);
        // (It comes later.)
        assert_eq!(sheet(r##"{"keys":[[3,0],[4,1]]}"##), [-3001.0, -3001.0, 6002.0, 6002.0]);
        // Copies of its own, one of them near.
        let hats = |at: &str| {
            copied(&format!(
                r##""other":{{"op":"instances","inputs":{{"source":"hat"}},"params":{{"points":{at}}}}},{all}"##
            ))
        };
        assert_eq!(hats("[0,-10,70000,0,150000,0,240000,0]"), [-21.0, -101.0, 42.0, 102.0]);
        // Nothing of it ever shows: it is no larger for that.
        let puff = copied(
            r##""a":{"op":"path","params":{"kind":"circle","center":[0,0],"radius":10,"opacity":0}},
            "b":{"op":"path","params":{"kind":"circle","center":[0,0],"radius":5,"opacity":0}},"all":{"op":"over","inputs":["a","b"]}"##,
        );
        assert_eq!(puff, [-11.0, -11.0, 22.0, 22.0]);
        // Nor is what goes on for good a blur of it all: the frame's part of it is copied.
        let under = copied(
            r##""other":{"op":"path","params":{"d":"M-20000 -20000h40000v40000h-40000Z"}},"all":{"op":"over","inputs":["other","man"]}"##,
        );
        assert_eq!(under, [-1.0, -1.0, 1922.0, 1082.0]);
    }

    #[test]
    fn copies_ahead_read_what_a_film_keys_on_its_clock() {
        let mut f = flat(
            r##"{"version":1,"format":{"width":1920,"height":1080,"fps":30,"duration":9},"output":"o",
            "components":{"lamps":{"output":"row","params":{"lit":0},"nodes":{
              "wick":{"op":"path","params":{"kind":"circle","radius":2,"opacity":"$lit","rotation":{"expr":"t"}},"timing":{"offset":-1,"speed":2}},
              "flame":{"op":"path","params":{"kind":"circle","radius":9,"opacity":"$lit","rotation":{"expr":"t"}}},
              "lamp":{"op":"over","inputs":["wick","flame"]},
              "row":{"op":"instances","inputs":{"source":"lamp"},"params":{"points":[0,9,30,9,60,9],"clock":[0,3],"moments":3}}}}},
            "nodes":{"o":{"op":"lamps","params":{"lit":{"keys":[[6,0],[7,1]]}},"timing":{"offset":0.25}}}}"##,
        );
        attach(&mut f, &mut geom::Fonts::new(), Path::new("."));
        let read = |id: &str, k: &str, t: f64| {
            let t = ultrafast_graph::resolve_chain(&f.chains[id], t).unwrap();
            f.doc.nodes[id].params[k].eval(t).unwrap()[0]
        };
        // Each is in its own moment, and all are lit as the film says.
        assert_eq!(read("o/flame", "rotation", 6.75), 6.5);
        assert_eq!(read("o/row/m2/o/flame", "rotation", 6.75), 8.5);
        assert_eq!(read("o/flame", "opacity", 6.75), 0.5);
        assert_eq!(read("o/row/m2/o/flame", "opacity", 6.75), 0.5);
        // (One whose own clock runs at another speed reads it on that one.)
        assert_eq!(read("o/row/m2/o/wick", "rotation", 2.5), 10.5);
        assert_eq!(read("o/wick", "opacity", 2.5), 0.5);
        assert_eq!(read("o/row/m2/o/wick", "opacity", 2.5), 0.5);
    }

    #[test]
    fn a_camera_that_closes_in_draws_the_sheet_larger() {
        let f = attached(
            r##""a":{"op":"path","params":{"kind":"circle","radius":20,"center":[0,0]}},"b":{"op":"path","params":{"kind":"star","radius":9,"center":[0,0]}},
            "s":{"op":"over","inputs":["a","b"]},"c":{"op":"instances","inputs":{"source":"s"},"params":{"scatter":[0,0,900,900],"count":9}},
            "o":{"op":"transform","inputs":{"source":"c"},"params":{"scale":{"keys":[[0,1],[2,6]]}}}"##,
        );
        let s = |t: f64| f.doc.nodes["c"].params[SHEET].eval(t).unwrap()[0];
        assert!(s(0.0) >= FINER && s(0.0) < FINER * 1.42, "{}", s(0.0));
        assert!(s(2.0) >= 6.0 * FINER && s(2.0) < 6.0 * FINER * 1.42, "{}", s(2.0));
    }
}
