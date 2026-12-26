//! Flat light on paths. A `toon` node stands for its source, lit: the light
//! travels down to every path under it, as a camera's transform does, so a
//! shape is lit where it ends up, even when a limb turns.
//!
//! [`attach`] gives each path the id of its light and of the transforms
//! between them (hidden params), and takes `toon` nodes out of the picture
//! graph; it runs before transforms are pushed down, so their copies of a
//! path carry its light along. When a path is drawn, the light is mapped
//! into the pixels it is drawn in ([`Paint`]).

use super::*;
use std::hash::{Hash, Hasher};
use ultrafast_graph::{Flat, Node, NodeId, Param, Timing};

/// The hidden param of a lit path: its light's id, then those of the
/// transforms between them, innermost first, separated by line breaks.
const LIGHT: &str = "_light";
/// The hidden param of a path in a limb: the limb's other paths, each with
/// the transforms between it and the light.
const LIMB: &str = "_limb";
/// The hidden param of a copied path (cloth, where it hangs): what its id has
/// that the id of the path it is a copy of, whose limbs it has, hasn't.
pub(crate) const COPY_OF: &str = "_copy_of";
/// Separates the paths of a limb.
const PART: &str = "\u{1f}";

/// Widths of the lit and shaded edges, px in the shape's own space.
pub(crate) const LIT_WIDTH: f64 = 6.5;
pub(crate) const SHADE_WIDTH: f64 = 12.0;
/// How much of a shape's thickness both edges together may cover before its
/// shade narrows (its lit edge never does: a thin shape is all lit, not all
/// shade).
pub(crate) const THIN: f64 = 1.2;

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| n.op == "toon")
}

/// The input of `op` named `port` is seen in the picture as it was drawn
/// (mattes, maps, sprites and textures are not).
pub(crate) fn shows(op: &str, port: &str) -> bool {
    match op {
        "mask" => port != "matte",
        "displace" => port != "map",
        "render3d" | "mesh" | "particles" | "swarm" | "fluid" | "feedback" | "lut" => false,
        _ => true,
    }
}

/// Whether a light paints `n`.
pub(crate) fn lightable(n: &Node) -> bool {
    let on = !matches!(n.params.get("toon"), Some(Param::Bool(false)));
    let sharp = || {
        n.params
            .get("softness")
            .is_none_or(|p| p.eval(0.0).is_some_and(|v| v.first().is_some_and(|s| *s <= 1.5)))
    };
    on && match n.op.as_str() {
        "path" => true,
        "shape" => sharp(),
        _ => false,
    }
}

/// Where on its way down from its light a node is: the transforms passed.
struct Way {
    /// The way to the transform (or light) before `id`.
    from: usize,
    /// A transform, or the light when `depth` is 0.
    id: NodeId,
    depth: usize,
}

/// Ways down from the lights; 0 is unlit.
struct Ways {
    all: Vec<Way>,
    known: HashMap<(usize, bool, NodeId), usize>,
}

impl Ways {
    fn new() -> Self {
        Ways {
            all: vec![Way {
                from: 0,
                id: String::new(),
                depth: 0,
            }],
            known: HashMap::new(),
        }
    }

    fn step(&mut self, from: usize, id: &str, light: bool) -> usize {
        let from = if light { 0 } else { from };
        let key = (from, light, id.to_string());
        if let Some(w) = self.known.get(&key) {
            return *w;
        }
        let depth = if light { 0 } else { self.all[from].depth + 1 };
        self.all.push(Way {
            from,
            id: id.to_string(),
            depth,
        });
        self.known.insert(key, self.all.len() - 1);
        self.all.len() - 1
    }

    /// The light of `way`, and the transforms from it, innermost first.
    fn ids(&self, way: usize) -> (&str, Vec<&str>) {
        let mut under = Vec::new();
        let mut at = way;
        while self.all[at].depth > 0 {
            under.push(self.all[at].id.as_str());
            at = self.all[at].from;
        }
        (&self.all[at].id, under)
    }

    /// How many transforms `a` and `b` share, from their light down (None
    /// under different lights).
    fn shared(&self, mut a: usize, mut b: usize) -> Option<usize> {
        while self.all[a].depth > self.all[b].depth {
            a = self.all[a].from;
        }
        while self.all[b].depth > self.all[a].depth {
            b = self.all[b].from;
        }
        while a != b {
            if self.all[a].depth == 0 {
                return None;
            }
            a = self.all[a].from;
            b = self.all[b].from;
        }
        Some(self.all[a].depth)
    }
}

/// The limb the path `n` (`id`) is a part of: the instance it is in, and its
/// name.
pub(crate) fn limb_of(id: &str, n: &Node) -> Option<[String; 2]> {
    let Some(Param::Text(limb)) = n.params.get("limb") else {
        return None;
    };
    // (Of the art it is a copy of, if it is one.)
    let of = match n.params.get(COPY_OF) {
        Some(Param::Text(under)) => id.replacen(under.as_str(), "", 1),
        _ => id.to_string(),
    };
    let scope = of.rsplit_once('/').map_or("", |(s, _)| s);
    Some([scope.to_string(), limb.clone()])
}

/// Whether the shade of the path `n` is kept warm.
pub(crate) fn warm(n: &Node) -> bool {
    matches!(n.params.get("warm_shade"), Some(Param::Bool(true)))
}

/// Lights every path under a `toon` node. The node itself gives way to its
/// source: what read it reads that instead. Returns what is wrong, by node.
/// (What is reached by several ways is drawn for each.)
pub fn attach(flat: &mut Flat) -> Vec<(String, String)> {
    let mut problems = Vec::new();
    let doc = &flat.doc;
    let Ok(order) = doc.reachable_topo_order() else {
        // (Reported where the graph is planned.)
        return problems;
    };
    // What has a path to light in it.
    let mut lit_below: std::collections::HashSet<&str> = Default::default();
    for id in &order {
        let n = &doc.nodes[id];
        if lightable(n)
            || n.inputs
                .iter()
                .any(|(port, s)| shows(&n.op, port) && lit_below.contains(s.as_str()))
        {
            lit_below.insert(id);
        }
    }
    let mut ways = Ways::new();
    // The ways each node is reached by, in the order met, with the id of the
    // copy of it for each.
    let mut reached: HashMap<&str, Vec<(usize, NodeId)>> = HashMap::new();
    let start = |s: &str, way: usize| if lit_below.contains(s) { way } else { 0 };
    reached.entry(&doc.output).or_default().push((0, doc.output.clone()));
    // (node that reads, its way) -> per input port: the source and its way.
    let mut reads: Vec<(NodeId, String, &str, usize)> = Vec::new();
    let mut added: Vec<(NodeId, &str, usize)> = Vec::new();
    let mut taken: std::collections::HashSet<NodeId> = doc.nodes.keys().cloned().collect();
    for id in order.iter().rev() {
        let n = &doc.nodes[id];
        let Some(list) = reached.get_mut(id.as_str()) else {
            continue;
        };
        // (Unlit, it keeps its id: what it was drawn as stays as it was.)
        list.sort_by_key(|(w, _)| *w != 0);
        for (k, (way, name)) in list.iter_mut().enumerate() {
            *name = id.clone();
            if k > 0 {
                *name = format!("{id}/{}", ways.ids(*way).0);
                for c in 2.. {
                    if !taken.contains(name.as_str()) {
                        break;
                    }
                    *name = format!("{id}/{}{c}", ways.ids(*way).0);
                }
                taken.insert(name.clone());
            }
        }
        let list = list.clone();
        for (way, name) in list {
            if n.op != "toon" {
                added.push((name.clone(), id, way));
            }
            for (port, s) in &n.inputs {
                let w = if n.op == "toon" {
                    ways.step(0, id, true)
                } else if way == 0 || !shows(&n.op, port) {
                    0
                } else if n.op == "transform" {
                    ways.step(way, id, false)
                } else {
                    way
                };
                let w = start(s, w);
                let there = reached.entry(s).or_default();
                if !there.iter().any(|(x, _)| *x == w) {
                    there.push((w, String::new()));
                }
                reads.push((name.clone(), port.clone(), s, w));
            }
        }
    }
    // What a read of `s` by way `w` reads now: a light gives way to its
    // source.
    let find = |s: &str, w: usize| -> NodeId {
        let (mut s, mut w) = (s, w);
        loop {
            let n = &doc.nodes[s];
            if n.op == "toon"
                && let Some(next) = n.inputs.get("source")
            {
                let l = ways.known.get(&(0, true, s.to_string())).copied().unwrap_or(0);
                w = if lit_below.contains(next.as_str()) { l } else { 0 };
                s = next;
                continue;
            }
            let list = reached.get(s).map(Vec::as_slice).unwrap_or_default();
            return list
                .iter()
                .find(|(x, _)| *x == w)
                .map(|(_, name)| name.clone())
                .unwrap_or_else(|| s.to_string());
        }
    };
    let mut inputs: HashMap<NodeId, Vec<(String, NodeId)>> = HashMap::new();
    for (reader, port, s, w) in &reads {
        inputs
            .entry(reader.clone())
            .or_default()
            .push((port.clone(), find(s, *w)));
    }
    let output = find(&doc.output, 0);
    // The limbs, by light, instance and name: their paths.
    let mut limbs: BTreeMap<(String, String, String), Vec<(NodeId, NodeId, usize)>> = BTreeMap::new();
    let mut nodes: Vec<(NodeId, Node, Option<Vec<Timing>>)> = Vec::new();
    let mut kept: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    for (name, id, way) in &added {
        let mut n = doc.nodes[*id].clone();
        for (port, s) in inputs.remove(name).unwrap_or_default() {
            n.inputs.insert(port, s);
        }
        if *way != 0 && lightable(&n) {
            let (light, under) = ways.ids(*way);
            for t in &under {
                kept.insert(t.to_string(), format!("{t}~"));
            }
            let ids = std::iter::once(light.to_string()).chain(under.iter().map(|t| format!("{t}~")));
            n.params
                .insert(LIGHT.into(), Param::Text(ids.collect::<Vec<_>>().join("\n")));
            if let Some([scope, limb]) = limb_of(id, &n) {
                let key = (light.to_string(), scope, limb);
                limbs.entry(key).or_default().push((name.clone(), id.to_string(), *way));
            }
            if n.op == "shape" {
                as_path(&mut n);
            }
        }
        let chain = flat.chains.get(*id).cloned();
        nodes.push((name.clone(), n, chain));
    }
    for (id, n) in &doc.nodes {
        if n.op == "toon" && !n.inputs.contains_key("source") {
            problems.push((id.clone(), "`toon` needs an input `source`: what it lights".into()));
        }
    }
    // Each path of a limb reads the others': where it is reached twice, the
    // ones the same transforms lead to.
    let mut parts: HashMap<NodeId, String> = HashMap::new();
    for paths in limbs.values() {
        for (name, id, way) in paths {
            let mut others: BTreeMap<&str, (usize, &str, usize)> = BTreeMap::new();
            for (other, oid, oway) in paths.iter().filter(|(_, oid, _)| oid != id) {
                let Some(shared) = ways.shared(*way, *oway) else {
                    continue;
                };
                let at = others.entry(oid).or_insert((shared, other, *oway));
                if shared > at.0 {
                    *at = (shared, other, *oway);
                }
            }
            let text: Vec<String> = others
                .values()
                .map(|(_, other, oway)| {
                    let under = ways.ids(*oway).1;
                    let ids = std::iter::once(other.to_string()).chain(under.iter().map(|t| format!("{t}~")));
                    ids.collect::<Vec<_>>().join("\n")
                })
                .collect();
            if !text.is_empty() {
                parts.insert(name.clone(), text.join(PART));
            }
        }
    }
    // The transforms between are kept for their params: pushed down, their
    // own ids hold other things.
    let kept: Vec<(NodeId, Node, Option<Vec<Timing>>)> = kept
        .into_iter()
        .map(|(t, name)| (name, doc.nodes[&t].clone(), flat.chains.get(&t).cloned()))
        .collect();
    flat.doc.output = output;
    for (name, mut n, chain) in nodes {
        if let Some(text) = parts.remove(&name) {
            n.params.insert(LIMB.into(), Param::Text(text));
        }
        put(flat, name, n, chain);
    }
    for (name, n, chain) in kept {
        put(flat, name, n, chain);
    }
    problems
}

fn put(flat: &mut Flat, name: NodeId, n: Node, chain: Option<Vec<Timing>>) {
    if let Some(c) = chain {
        flat.chains.insert(name.clone(), c);
    }
    flat.doc.nodes.insert(name, n);
}

/// A shape drawn as a path, to be lit like one.
pub(crate) fn as_path(n: &mut Node) {
    let kind = match n.params.remove("kind") {
        Some(Param::Text(k)) => k,
        _ => "rect".into(),
    };
    n.op = "path".into();
    n.params.insert(geom::SHAPE.into(), Param::Text(kind));
}

/// A node read for its params, on its own clock.
#[derive(Debug, Clone)]
pub struct Clocked {
    pub id: NodeId,
    pub chain: Vec<Timing>,
}

impl Clocked {
    fn new(id: &str) -> Self {
        Clocked {
            id: id.to_string(),
            chain: Vec::new(),
        }
    }

    fn at(&self, at: At) -> Option<f64> {
        ultrafast_graph::resolve_chain_at(&self.chain, at.t, at.frame)
    }
}

/// What lights a path.
#[derive(Debug, Clone)]
pub struct Lit {
    light: Clocked,
    /// The transforms between it and the path, innermost first.
    under: Vec<Clocked>,
    /// The other paths of its limb, with theirs.
    limb: Vec<(Clocked, Vec<Clocked>)>,
}

impl Lit {
    /// What [`attach`] wrote on a path.
    pub fn of(n: &Node) -> Option<Lit> {
        let lines = |s: &str| -> Option<(Clocked, Vec<Clocked>)> {
            let mut l = s.split('\n').map(Clocked::new);
            Some((l.next()?, l.collect()))
        };
        let Some(Param::Text(s)) = n.params.get(LIGHT) else {
            return None;
        };
        let (light, under) = lines(s)?;
        let limb = match n.params.get(LIMB) {
            Some(Param::Text(s)) => s.split(PART).filter_map(lines).collect(),
            _ => Vec::new(),
        };
        Some(Lit { light, under, limb })
    }

    /// Takes the timing chains of a document whose plan is the same.
    pub fn retime(&mut self, chains: Option<&plan::Chains>) {
        let of = |c: &mut Clocked| c.chain = chains.and_then(|m| m.get(&c.id)).cloned().unwrap_or_default();
        of(&mut self.light);
        self.under.iter_mut().for_each(of);
        for (p, under) in &mut self.limb {
            of(p);
            under.iter_mut().for_each(of);
        }
    }

    /// Every node it reads.
    fn reads(&self) -> impl Iterator<Item = &Clocked> {
        let limb = self.limb.iter().flat_map(|(p, u)| std::iter::once(p).chain(u));
        std::iter::once(&self.light).chain(&self.under).chain(limb)
    }

    /// Whether the light never changes.
    pub fn is_static(&self, doc: &Document) -> bool {
        self.reads()
            .all(|c| doc.nodes.get(&c.id).is_some_and(|n| !n.is_animated()) && !c.chain.iter().any(Timing::has_window))
    }
}

pub(crate) fn num(n: &Node, name: &str, t: f64, default: f64) -> f64 {
    n.params
        .get(name)
        .and_then(|p| p.eval(t))
        .and_then(|v| v.first().copied())
        .unwrap_or(default)
}

/// What of a node's light shapes the plan.
pub fn signature(n: &Node, h: &mut impl Hasher) {
    for k in [LIGHT, LIMB] {
        if let Some(Param::Text(s)) = n.params.get(k) {
            (k, s).hash(h);
        }
    }
}

/// The transforms of `under`, as one.
fn product(under: &[Clocked], doc: &Document, at: At) -> ops::Affine {
    under
        .iter()
        .fold(ops::Affine::IDENTITY, |acc, c| match (doc.nodes.get(&c.id), c.at(at)) {
            (Some(n), Some(lt)) => ops::transform_affine(n, &doc.format, lt).mul(acc),
            _ => acc,
        })
}

/// How much `a` scales (the geometric mean of its stretches).
fn scale_of(a: &ops::Affine) -> f64 {
    a.det().abs().sqrt()
}

/// How many px of its own space a texel is to a light that is drawn `scale` times
/// as large, which only a lamp (`point`) that reaches so far and no farther is
/// asked for. (0 for all others: a layer they shine on would seem to be another
/// one at every moment that a camera closes in.)
pub(crate) fn per_texel(point: bool, reach: f32, scale: f64) -> f32 {
    match point && reach > 0.0 {
        true => (1.0 / scale) as f32,
        false => 0.0,
    }
}

/// A path's light at a moment, in the pixels it is drawn in.
pub(crate) struct Paint {
    /// What [`Renderer::encode_lit`] sends from param 9 on, colors excepted.
    kind: f32,
    at: [f32; 2],
    /// Widths of the edges (device texels) before thin shapes narrow them.
    widths: [f64; 2],
    /// The path set its own widths: they stay.
    fixed: bool,
    strengths: [f32; 2],
    reach: f32,
    per_texel: f32,
    /// Shade and lit colors, linear straight RGB, and the base.
    tones: [[f32; 3]; 3],
    texture: Option<texture::Texture>,
    /// The other paths of its limb: id, their transform, their time, a key.
    pub limb: Vec<(NodeId, ops::Affine, f64, u64)>,
    pub key: u64,
}

impl Paint {
    /// How plan node `rn` is painted, when it is lit or textured: `device` is
    /// the map from frame px to device texels, `transforms` what the path
    /// absorbed, `color` its own, as packed. None for flat paint.
    #[allow(clippy::too_many_arguments)]
    pub fn of(
        plan: &Plan,
        doc: &Document,
        rn: usize,
        transforms: &[usize],
        device: ops::Affine,
        when: At,
        color: [f32; 4],
        keys: &mut raster::Keys,
    ) -> Option<Paint> {
        let pn = &plan.nodes[rn];
        let (lt, on) = local_time(pn, when);
        let path = doc.nodes.get(&pn.id).filter(|_| on)?;
        let local = device
            .mul(absorbed(plan, doc, transforms, when))
            .mul(geom::placement_affine(path, lt));
        let texture = texture::Texture::of(path, lt, local);
        let mut paint = match Self::lit(plan, doc, rn, transforms, device, when, color, keys) {
            Some(lit) => lit,
            None if texture.is_some() => Self::flat(color),
            None => return None,
        };
        if let Some(texture) = texture {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            paint.key.hash(&mut h);
            texture.hash(&mut h);
            paint.key = h.finish() | 1;
            paint.texture = Some(texture);
        }
        Some(paint)
    }

    /// Paint of one color, unlit.
    fn flat(color: [f32; 4]) -> Paint {
        let a = color[3].max(1e-6);
        let c = [color[0] / a, color[1] / a, color[2] / a];
        Paint {
            kind: 0.0,
            at: [1.0, 0.0],
            widths: [0.0; 2],
            fixed: true,
            strengths: [0.0; 2],
            reach: 0.0,
            per_texel: 1.0,
            tones: [c; 3],
            texture: None,
            limb: Vec::new(),
            key: 1,
        }
    }

    /// The light of a path. None when nothing lights it now.
    #[allow(clippy::too_many_arguments)]
    fn lit(
        plan: &Plan,
        doc: &Document,
        rn: usize,
        transforms: &[usize],
        device: ops::Affine,
        when: At,
        color: [f32; 4],
        keys: &mut raster::Keys,
    ) -> Option<Paint> {
        let pn = &plan.nodes[rn];
        let lit = pn.lit.as_ref()?;
        let light = doc.nodes.get(&lit.light.id)?;
        // A light that flickers does so from frame to frame, not within the
        // shutter: a still layer is drawn once a frame.
        let frame = At {
            t: when.frame,
            frame: when.frame,
        };
        let lt = lit.light.at(frame)?;
        let (path_lt, on) = local_time(pn, when);
        let path = doc.nodes.get(&pn.id).filter(|_| on)?;
        // From the light's space to device texels: through what moves the
        // light and the path alike, or back through what moves the path on
        // its way to the light after it is drawn.
        let m = lit.under.len();
        let to_device = if transforms.len() >= m {
            device.mul(absorbed(plan, doc, &transforms[m..], when))
        } else {
            device.mul(product(&lit.under[transforms.len()..], doc, when).inverse()?)
        };
        let local = device
            .mul(absorbed(plan, doc, transforms, when))
            .mul(geom::placement_affine(path, path_lt));
        let scale = scale_of(&local);
        let light_scale = scale_of(&to_device);
        if !(scale.is_finite() && light_scale.is_finite()) || light_scale <= 0.0 {
            return None;
        }
        let point = ops::text(light, "kind") == Some("point");
        let at = if point {
            let c = [doc.format.width as f64 / 2.0, doc.format.height as f64 / 2.0];
            let v = light.params.get("light").and_then(|p| p.eval(lt)).unwrap_or(c.to_vec());
            let (x, y) = (v.first().copied().unwrap_or(c[0]), v.get(1).copied().unwrap_or(c[1]));
            let (x, y) = to_device.apply(x, y);
            [x, y]
        } else {
            let a = num(light, "angle", lt, -120.0).to_radians();
            // (A direction turns with the space it is in, but isn't moved.)
            let (o, p) = (to_device.apply(0.0, 0.0), to_device.apply(a.cos(), a.sin()));
            let (x, y) = (p.0 - o.0, p.1 - o.1);
            let len = x.hypot(y).max(1e-12);
            [x / len, y / len]
        };
        let own = |k: &str| path.params.contains_key(k);
        let width = |k: &str, default: f64| {
            let n = if own(k) { path } else { light };
            let t = if own(k) { path_lt } else { lt };
            num(n, k, t, default).max(0.0) * scale
        };
        let flicker = num(light, "flicker", lt, 0.0);
        let waver = if flicker > 0.0 {
            1.0 - flicker + ultrafast_graph::expr::wiggle(lt, 5.0, flicker, 21.0)
        } else {
            1.0
        };
        let unit = |v: f64| v.clamp(0.0, 1.0) as f32;
        let tones = match Own::of(path) {
            Some(own) => own.under(light, lt),
            None => moods(light, lt, color, warm(path)),
        };
        let mut limb = Vec::new();
        for (p, under) in &lit.limb {
            let (Some(n), Some(plt)) = (doc.nodes.get(&p.id), p.at(when)) else {
                continue;
            };
            let outer = to_device.mul(product(under, doc, when));
            limb.push((p.id.clone(), outer, plt, keys.geometry(n, plt, &outer)));
        }
        let reach = num(light, "reach", lt, 0.0).max(0.0) as f32;
        let mut paint = Paint {
            kind: point as u8 as f32,
            at: at.map(|v| v as f32),
            widths: [width("lit_width", LIT_WIDTH), width("shade_width", SHADE_WIDTH)],
            fixed: own("lit_width") || own("shade_width"),
            strengths: [
                unit(num(light, "lit", lt, 1.0) * waver),
                unit(num(light, "shade", lt, 1.0)),
            ],
            reach,
            per_texel: per_texel(point, reach, light_scale),
            tones,
            texture: None,
            limb,
            key: 0,
        };
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let k = &paint;
        for v in [k.kind, k.reach, k.per_texel].iter().chain(&k.at).chain(&k.strengths) {
            v.to_bits().hash(&mut h);
        }
        k.widths.map(f64::to_bits).hash(&mut h);
        k.tones.iter().flatten().for_each(|v| v.to_bits().hash(&mut h));
        k.limb.iter().for_each(|l| l.3.hash(&mut h));
        paint.key = h.finish() | 1;
        Some(paint)
    }

    /// How far past a pixel the light's edges reach (frame px, at `px` per
    /// device texel).
    pub fn margin(&self, px: f64) -> f64 {
        (self.widths[0].max(self.widths[1]) + 2.0) * px
    }

    /// How far past the path its limb's other parts cut its light (device
    /// texels).
    pub fn past(&self) -> f64 {
        if self.limb.is_empty() { 0.0 } else { self.margin(1.0) }
    }

    /// The widths of the edges on a shape of this area and outline length
    /// (device texels): a thin one isn't all shade.
    fn narrowed(&self, (area, length): (f64, f64)) -> [f64; 2] {
        let [lit, shade] = self.widths;
        if self.fixed || length <= 0.0 {
            return self.widths;
        }
        // (A long strip w wide has 2 * area / length = w.)
        let most = THIN * 2.0 * area / length;
        [lit, shade.min((most - lit).max(0.0))]
    }
}

/// Signed area (device texels) of geometry, by its sign the way it winds.
fn winding(g: &geom::Geometry) -> f64 {
    g.segments
        .chunks_exact(8)
        .map(|s| (s[0] as f64 * s[3] as f64 - s[2] as f64 * s[1] as f64) * s[4] as f64)
        .sum::<f64>()
}

/// Area (each contour's, holes added) and outline length of geometry.
fn measure(g: &geom::Geometry) -> (f64, f64) {
    let (mut area, mut length, mut contour) = (0.0, 0.0, 0.0);
    let mut last: Option<(f32, f32)> = None;
    for s in g.segments.chunks_exact(8) {
        if last != Some((s[0], s[1])) {
            area += f64::abs(contour) / 2.0;
            contour = 0.0;
        }
        let [x0, y0, x1, y1] = [s[0], s[1], s[2], s[3]].map(|v| v as f64);
        contour += x0 * y1 - x1 * y0;
        length += (x1 - x0).hypot(y1 - y0);
        last = Some((s[2], s[3]));
    }
    (area + f64::abs(contour) / 2.0, length)
}

impl Renderer {
    /// Geometry for [`Renderer::encode_lit`]: the path in plane 0 and, for a
    /// limb, its whole outline in plane 1. Also its area and length.
    fn lit_planes(
        &mut self,
        id: &str,
        geo: &geom::Geometry,
        paint: &Paint,
        doc: &Document,
    ) -> Result<(Vec<f32>, usize, (f64, f64)), RenderError> {
        let mut segments = geo.segments.clone();
        let mut size = measure(geo);
        let mut others = Vec::new();
        for (other, outer, lt, key) in &paint.limb {
            let as_id = format!("{other}\u{1f}{id}");
            let g = self.geometry_as(&as_id, other, doc, *lt, *outer, *key)?;
            let (a, l) = measure(&g);
            size = (size.0 + a, size.1 + l);
            others.push(g);
        }
        if others.is_empty() {
            return Ok((segments, 1, size));
        }
        // One outline: parts that wind the other way are turned around, or
        // they would cut each other out where they overlap.
        for g in std::iter::once(geo).chain(others.iter().map(|g| &**g)) {
            let turn = if winding(g) < 0.0 { -1.0 } else { 1.0 };
            for s in g.segments.chunks_exact(8) {
                segments.extend([s[0], s[1], s[2], s[3], s[4] * turn, 1.0, 0.0, 0.0]);
            }
        }
        Ok((segments, 2, size))
    }

    /// [`Renderer::encode_raster`] for a lit path: its coverage (and its
    /// limb's) kept, then painted in three tones.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_lit(
        &mut self,
        id: &str,
        geo: &geom::Geometry,
        paint: &Paint,
        prev: Option<Placed>,
        region: [i64; 4],
        px: f32,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<Placed, RenderError> {
        let (segments, planes, size) = self.lit_planes(id, geo, paint, doc)?;
        let [x0, y0, x1, y1] = region;
        let (rw, rh) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let tex = self.raster_texture(prev, rw, rh)?;
        let acc = self.accumulator(rw, rh, planes, list)?;
        let hdr = header(doc, t, self.view);
        let n = segments.len() / 8;
        if n > 0 {
            let mut p = hdr.to_vec();
            p.extend([n as f32, rw as f32, rh as f32, x0 as f32, y0 as f32]);
            list.dispatch_ex(
                &self.kernels.utility("k_raster_lines"),
                &tex,
                &[],
                &p,
                Bindings {
                    buffers: &[BufferBinding::Buffer(&acc), BufferBinding::Data(f32_bytes(&segments))],
                    grid: Some((n as u32, 1)),
                    threadgroup: Some((64, 1)),
                    ..Default::default()
                },
            );
        }
        let tool = |r: &Self, name: &str, code: &str| r.kernels.tool(name, code).map_err(RenderError::Setup);
        let cover = tool(self, "toon_cover", include_str!("../shaders/toon_cover.slang"))?;
        let toon = match &paint.texture {
            None => tool(self, "toon", include_str!("../shaders/toon.slang"))?,
            Some(_) => tool(
                self,
                "toon_textured",
                concat!(
                    "#define TEXTURED 1\n",
                    include_str!("../shaders/textures.slang"),
                    include_str!("../shaders/toon.slang")
                ),
            )?,
        };
        let rule = self.scratch[8];
        for plane in 0..planes {
            let mut p = hdr.to_vec();
            // (A limb's outline is the union of its parts.)
            p.extend([if plane == 0 { rule } else { 0.0 }, rw as f32, rh as f32, plane as f32]);
            list.dispatch_ex(
                &cover,
                &tex,
                &[],
                &p,
                Bindings {
                    buffers: &[BufferBinding::Buffer(&acc), BufferBinding::Data(&[0u8; 32])],
                    grid: Some((256, rh as u32)),
                    threadgroup: Some((256, 1)),
                    ..Default::default()
                },
            );
        }
        let widths = paint.narrowed(size);
        let alpha = self.scratch[7];
        let mut p = hdr.to_vec();
        p.extend([
            rw as f32,
            rh as f32,
            x0 as f32,
            y0 as f32,
            (planes - 1) as f32,
            paint.kind,
        ]);
        p.extend(paint.at);
        p.extend(widths.map(|w| w as f32));
        p.extend(paint.strengths);
        p.push(paint.reach);
        for c in paint.tones {
            p.extend([c[0] * alpha, c[1] * alpha, c[2] * alpha, alpha]);
        }
        p.push(paint.per_texel);
        if let Some(texture) = &paint.texture {
            p.extend_from_slice(texture.params());
        }
        list.dispatch_ex(
            &toon,
            &tex,
            &[],
            &p,
            Bindings {
                buffers: &[BufferBinding::Buffer(&acc), BufferBinding::Data(&[0u8; 32])],
                grid: Some((tex.desc().width, tex.desc().height)),
                threadgroup: Some((8, 8)),
                ..Default::default()
            },
        );
        Ok(Placed {
            tex,
            origin: [x0 as f32 * px, y0 as f32 * px],
            scale: px,
        })
    }
}

/// How a color splits into base, shade and lit under a light: what the base
/// is mixed with and by how much; then for shade and lit a change of value,
/// a hue to pull toward and by how much, and a saturation factor. (The
/// illustrated films' rule, exactly.)
#[derive(Debug)]
struct Mood {
    name: &'static str,
    base: ([u8; 3], f64),
    shade: [f64; 4],
    lit: [f64; 4],
}

const fn mood(name: &'static str, base: ([u8; 3], f64), shade: [f64; 4], lit: [f64; 4]) -> Mood {
    Mood { name, base, shade, lit }
}

const MOODS: &[Mood] = &[
    mood("day", ([0; 3], 0.0), [-0.3, 0.72, 0.22, 1.08], [0.34, 0.09, 0.2, 1.0]),
    mood(
        "morning",
        ([0xcf, 0xe0, 0xff], 0.06),
        [-0.32, 0.7, 0.25, 1.08],
        [0.38, 0.1, 0.25, 0.98],
    ),
    mood(
        "golden",
        ([0xff, 0x9a, 0x6a], 0.08),
        [-0.36, 0.8, 0.28, 1.12],
        [0.45, 0.08, 0.35, 1.05],
    ),
    mood(
        "dusk",
        ([0x7a, 0x3d, 0x78], 0.28),
        [-0.45, 0.8, 0.3, 1.1],
        [0.45, 0.05, 0.45, 1.15],
    ),
    mood(
        "fire",
        ([0x2a, 0x12, 0x38], 0.36),
        [-0.45, 0.82, 0.3, 1.1],
        [0.55, 0.07, 0.55, 1.25],
    ),
    mood(
        "cave",
        ([0x22, 0x10, 0x2c], 0.42),
        [-0.5, 0.82, 0.3, 1.1],
        [0.6, 0.08, 0.6, 1.3],
    ),
    mood(
        "night",
        ([0x1c, 0x24, 0x56], 0.52),
        [-0.45, 0.66, 0.3, 1.05],
        [0.3, 0.62, 0.3, 0.9],
    ),
    mood("flat", ([0; 3], 0.0), [-0.26, 0.72, 0.2, 1.06], [0.3, 0.1, 0.18, 1.0]),
];

/// An sRGB color, 0..1.
type Rgb = [f64; 3];

fn to_hsv([r, g, b]: Rgb) -> Rgb {
    let (hi, lo) = (r.max(g).max(b), r.min(g).min(b));
    if hi == lo {
        return [0.0, 0.0, hi];
    }
    let d = hi - lo;
    let [rc, gc, bc] = [r, g, b].map(|v| (hi - v) / d);
    let h = if r == hi {
        bc - gc
    } else if g == hi {
        2.0 + rc - bc
    } else {
        4.0 + gc - rc
    };
    [(h / 6.0).rem_euclid(1.0), d / hi, hi]
}

fn from_hsv([h, s, v]: Rgb) -> Rgb {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match (i as i64).rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// To the nearest of 256 levels, as colors written in hex are.
fn rounded(c: Rgb) -> Rgb {
    c.map(|v| (v * 255.0).round_ties_even().clamp(0.0, 255.0) / 255.0)
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// A color's tone: its value moved, its hue pulled toward `hue` the short
/// way round, its saturation scaled. With `near` a hue more than a quarter
/// turn from it is pulled less, and one opposite it not at all, as a lit
/// tone's is: warm light turned blue cloth violet and teal a hard green, the
/// long way round being as near.
fn shifted(c: Rgb, [value, hue, amount, sat]: [f64; 4], near: bool) -> Rgb {
    let [h, s, v] = to_hsv(c);
    let d = (hue - h + 0.5).rem_euclid(1.0) - 0.5;
    let amount = match near {
        true => amount * smooth((0.5 - d.abs()) / 0.25),
        false => amount,
    };
    let v = if value > 0.0 {
        v + (1.0 - v) * value
    } else {
        v * (1.0 + value)
    };
    rounded(from_hsv([(h + d * amount).rem_euclid(1.0), (s * sat).min(1.0), v]))
}

/// Base, shade and lit of an sRGB color.
fn split(c: Rgb, m: &Mood) -> [Rgb; 3] {
    let c = rounded(c);
    let (tint, k) = m.base;
    let base = if k > 0.0 {
        let tint = tint.map(|v| v as f64 / 255.0);
        rounded(std::array::from_fn(|i| c[i] + (tint[i] - c[i]) * k))
    } else {
        c
    };
    [base, shifted(base, m.shade, false), shifted(base, m.lit, true)]
}

/// `split`, the shade kept warm (`warm_shade`). The way from yellow to a
/// shade's violet leads through red, and gold, brass and straw got a brick-red
/// edge: by day a hue that far from the shade's is pulled less here, as a lit
/// tone's is, and the brown it comes out as moves on to the other moods as a
/// tone of its own.
fn split_warm(c: Rgb, m: &Mood) -> [Rgb; 3] {
    let [base, _, lit] = split(c, m);
    let (day, c) = (&MOODS[0], rounded(c));
    let [_, shade, _] = moved([c, shifted(c, day.shade, true), c], day, m);
    [base, shade, lit]
}

pub(crate) fn to_srgb(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn linear(c: Rgb) -> [f32; 3] {
    c.map(|v| ops::srgb_to_linear(v) as f32)
}

/// The tones a path's color (linear premultiplied, as packed) has under
/// `light`, its shade as the mood's or kept `warm`.
pub(crate) fn moods(light: &Node, t: f64, color: [f32; 4], warm: bool) -> [[f32; 3]; 3] {
    let a = color[3].max(1e-6);
    let c: Rgb = std::array::from_fn(|i| (color[i] / a).max(0.0) as f64);
    // Light past white keeps its strength: the rule is for colors.
    let over = c.iter().copied().fold(1.0, f64::max);
    let c = c.map(|v| to_srgb(v / over));
    let out = in_mood(light, t, |m| if warm { split_warm(c, m) } else { split(c, m) });
    out.map(|c| linear(c).map(|v| v * over as f32))
}

/// Tones by the mood `light` is in, between its two while it changes from
/// one to the other.
fn in_mood(light: &Node, t: f64, tones: impl Fn(&Mood) -> [Rgb; 3]) -> [Rgb; 3] {
    let named = |k: &str| mood_named(ops::text(light, k).unwrap_or("day")).unwrap_or(&MOODS[0]);
    let mix = num(light, "mood_mix", t, 0.0).clamp(0.0, 1.0);
    let mut out = tones(named("mood"));
    if mix > 0.0 {
        let other = tones(named("mood_b"));
        for (a, b) in out.iter_mut().flatten().zip(other.iter().flatten()) {
            *a += (b - *a) * mix;
        }
    }
    out
}

fn mood_named(name: &str) -> Option<&'static Mood> {
    MOODS.iter().find(|m| m.name == name)
}

/// A path's own tones.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Own {
    /// Base, shade and lit (sRGB).
    tones: [Rgb; 3],
    /// The mood they were mixed for (`tones_in`). None: they stay as they
    /// are under every one.
    mixed: Option<&'static Mood>,
}

impl Own {
    pub fn of(path: &Node) -> Option<Own> {
        Some(Own {
            tones: ops::tones(ops::text(path, "tones")?)?.map(|c| [c[0], c[1], c[2]]),
            mixed: ops::text(path, "tones_in").and_then(mood_named),
        })
    }

    /// The same for all that have the same.
    pub fn key(&self) -> ([[u64; 3]; 3], Option<&'static str>) {
        (self.tones.map(|c| c.map(f64::to_bits)), self.mixed.map(|m| m.name))
    }

    /// What they are under `light` (linear).
    pub fn under(&self, light: &Node, t: f64) -> [[f32; 3]; 3] {
        let out = match self.mixed {
            Some(from) => in_mood(light, t, |to| moved(self.tones, from, to)),
            None => self.tones,
        };
        out.map(linear)
    }
}

/// Tones mixed for one mood, under another: each is taken for the tone the
/// rule gives some paint under the first, and becomes the one it gives that
/// paint under the second. A color's own tones come out as the rule's.
fn moved(tones: [Rgb; 3], from: &Mood, to: &Mood) -> [Rgb; 3] {
    if from.name == to.name {
        return tones;
    }
    // A base under the one, under the other.
    let rebased = |c: Rgb| -> Rgb {
        let ((a, k), (b, l)) = (from.base, to.base);
        std::array::from_fn(|i| {
            let paint = ((c[i] - a[i] as f64 / 255.0 * k) / (1.0 - k)).max(0.0);
            paint + (b[i] as f64 / 255.0 - paint) * l
        })
    };
    let [base, shade, lit] = tones;
    [
        rounded(rebased(base)),
        shade_moved(shade, from.shade, to.shade, rebased),
        lit_moved(lit, from.lit, to.lit, rebased),
    ]
}

/// A shade keeps its own hue, and is pulled only by how much more the other
/// mood pulls one: what hue it had before the first did can't be told (near
/// the hue opposite, two far apart end up side by side, and gold's brown
/// shade would turn green at night).
fn shade_moved(c: Rgb, from: [f64; 4], to: [f64; 4], rebased: impl Fn(Rgb) -> Rgb) -> Rgb {
    let [h, s, v] = to_hsv(c);
    let base = rebased(from_hsv([h, (s / from[3]).min(1.0), v / (1.0 + from[0])]));
    let more = 1.0 - (1.0 - to[2]) / (1.0 - from[2]);
    shifted(base, [to[0], to[1], more, to[3]], false)
}

/// A lit tone's hue before the first mood pulled it can be told: see
/// [`shifted`]. One darker than the first mood lights black stays that much
/// darker than the other lights it.
fn lit_moved(c: Rgb, from: [f64; 4], to: [f64; 4], rebased: impl Fn(Rgb) -> Rgb) -> Rgb {
    let [h, s, v] = to_hsv(c);
    let d = (from[1] - h + 0.5).rem_euclid(1.0) - 0.5;
    let pulled = |d: f64| d * (1.0 - from[2] * smooth((0.5 - d) / 0.25));
    let (mut lo, mut hi) = (0.0, 0.5);
    for _ in 0..24 {
        let mid = (lo + hi) / 2.0;
        if pulled(mid) < d.abs() { lo = mid } else { hi = mid }
    }
    let h = (from[1] - lo.copysign(d)).rem_euclid(1.0);
    let paint = [h, (s / from[3]).min(1.0), ((v - from[0]) / (1.0 - from[0])).max(0.0)];
    let short = (v / from[0]).min(1.0);
    rounded(shifted(rebased(from_hsv(paint)), to, true).map(|v| v * short))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(c: Rgb) -> String {
        let [r, g, b] = c.map(|v| (v * 255.0).round() as u8);
        format!("#{r:02x}{g:02x}{b:02x}")
    }

    fn rgb(s: &str) -> Rgb {
        let c = ops::parse_hex(s).unwrap();
        [c[0], c[1], c[2]]
    }

    #[test]
    fn moods_split_colors_as_the_films_do() {
        for line in include_str!("../tests/data/moods.txt").lines() {
            let f: Vec<&str> = line.split(' ').collect();
            let m = mood_named(f[0]).unwrap();
            let got = split(rgb(f[1]), m).map(hex);
            assert_eq!(got.to_vec(), f[2..5].to_vec(), "{line}");
        }
    }

    /// Tones mixed for one mood move to another as a color does: its own
    /// split comes out as the other's (a shade's hue, that the first mood
    /// pulled, nearly), and those a painter chose keep their characters.
    #[test]
    fn tones_mixed_for_a_mood_move_with_it() {
        let far = |a: Rgb, b: Rgb| {
            let d = (0..3).map(|i| (a[i] - b[i]).abs() * 255.0);
            d.fold(0.0, f64::max).round()
        };
        let day = mood_named("day").unwrap();
        for line in include_str!("../tests/data/moods.txt").lines() {
            let f: Vec<&str> = line.split(' ').collect();
            let (c, m) = (rgb(f[1]), mood_named(f[0]).unwrap());
            let got = moved(split(c, day), day, m);
            let want = [rgb(f[2]), rgb(f[3]), rgb(f[4])];
            assert_eq!(far(got[0], want[0]), 0.0, "{line}: {:?}", got.map(hex));
            assert!(far(got[2], want[2]) <= 7.0, "{line}: {:?}", got.map(hex));
            assert!((to_hsv(got[1])[2] - to_hsv(want[1])[2]).abs() < 0.03, "{line}");
        }
        let under = |tones: [&str; 3], m: &str| moved(tones.map(rgb), day, mood_named(m).unwrap()).map(hex).join(" ");
        let gold = ["#d9a93a", "#8a5a1e", "#fff0a8"];
        assert_eq!(under(gold, "day"), gold.join(" "));
        assert_eq!(under(gold, "night"), "#776449 #3c2726 #abac9f");
        assert_eq!(under(gold, "fire"), "#9a7339 #4e2819 #dcba8e");
        // Darker than black is lit by day: darker than it is at night too.
        assert_eq!(
            under(["#14110f", "#0a0807", "#4a3c34"], "night"),
            "#181b34 #0b0d1b #242e5c"
        );
    }

    /// Gold, brass and straw keep a brown shade in every mood; what is no
    /// yellow gets the shade it had, and base and lit are the mood's.
    #[test]
    fn a_warm_shade_is_brown_where_it_was_brick_red() {
        let hue = |c: Rgb| to_hsv(c)[0] * 360.0;
        let under = |c: &str, m: &str| {
            let m = mood_named(m).unwrap();
            (split(rgb(c), m), split_warm(rgb(c), m))
        };
        for gold in ["#d9a93a", "#c9a24a", "#e8c878", "#f0d59a"] {
            let ([base, red, lit], brown) = under(gold, "day");
            assert_eq!([base, lit], [brown[0], brown[2]], "{gold}");
            assert!(hue(red) < 16.0, "{gold}: {}", hue(red));
            assert!((27.0..42.0).contains(&hue(brown[1])), "{gold}: {}", hue(brown[1]));
            assert!((to_hsv(brown[1])[2] - to_hsv(red)[2]).abs() < 0.01, "{gold}");
            for m in ["morning", "golden", "flat"] {
                let ([_, red, _], [_, brown, _]) = under(gold, m);
                assert!(hue(brown) > hue(red) + 6.0, "{gold} {m}: {}", hue(brown));
            }
        }
        for other in ["#2a6fb8", "#8a4fa0", "#b8323e", "#808080", "#ffffff"] {
            let (as_ever, warm) = under(other, "day");
            assert_eq!(as_ever.map(hex), warm.map(hex), "{other}");
        }
    }

    #[test]
    fn own_tones_stay_unless_they_say_what_they_were_mixed_for() {
        let node = |json: &str| -> Node { serde_json::from_str(json).unwrap() };
        let light = node(r#"{"op":"toon","params":{"mood":"day","mood_b":"night","mood_mix":{"expr":"t"}}}"#);
        let path = |more: &str| {
            let json = format!(r##"{{"op":"path","params":{{"tones":"#d9a93a #8a5a1e #fff0a8"{more}}}}}"##);
            Own::of(&node(&json)).unwrap()
        };
        let (as_is, by_day) = (path(""), path(r#","tones_in":"day""#));
        let day = as_is.under(&light, 0.0);
        assert_eq!(as_is.under(&light, 1.0), day);
        assert_eq!(by_day.under(&light, 0.0), day);
        let (half, night) = (by_day.under(&light, 0.5), by_day.under(&light, 1.0));
        for i in 0..3 {
            assert!(day[i][0] > half[i][0] && half[i][0] > night[i][0], "{i}");
        }
    }

    fn doc(json: &str) -> Flat {
        Document::from_json(json).unwrap().flatten().unwrap()
    }

    #[test]
    fn a_light_reaches_the_paths_under_it() {
        let mut f = doc(
            r##"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"cam","nodes":{
            "arm":{"op":"path","params":{"d":"M0 0H9V9H0Z"}},
            "eye":{"op":"path","params":{"d":"M0 0H9V9H0Z","toon":false}},
            "joint":{"op":"transform","inputs":{"source":"arm"},"params":{"rotation":20}},
            "both":{"op":"over","inputs":{"fg":"joint","bg":"eye"}},
            "lit":{"op":"toon","inputs":{"source":"both"}},
            "cam":{"op":"transform","inputs":{"source":"lit"},"params":{"scale":2}}}}"##,
        );
        assert!(attach(&mut f).is_empty());
        let n = &f.doc.nodes;
        assert_eq!(n["cam"].inputs["source"], "both");
        assert_eq!(n["arm"].params[LIGHT], Param::Text("lit\njoint~".into()));
        assert!(!n["eye"].params.contains_key(LIGHT));
        assert!(n.contains_key("joint~"));
        let l = Lit::of(&n["arm"]).unwrap();
        assert_eq!((l.light.id.as_str(), l.under.len(), l.limb.len()), ("lit", 1, 0));
    }

    #[test]
    fn what_is_lit_and_unlit_is_drawn_twice() {
        let mut f = doc(
            r##"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"out","nodes":{
            "arm":{"op":"path","params":{"d":"M0 0H9V9H0Z"}},
            "flat":{"op":"solid"},
            "pair":{"op":"over","inputs":{"fg":"arm","bg":"flat"}},
            "lit":{"op":"toon","inputs":{"source":"pair"}},
            "out":{"op":"over","inputs":{"fg":"lit","bg":"pair"}}}}"##,
        );
        attach(&mut f);
        let n = &f.doc.nodes;
        assert_eq!(n["out"].inputs["bg"], "pair");
        assert_eq!(n["out"].inputs["fg"], "pair/lit");
        assert_eq!(n["pair"].inputs["fg"], "arm");
        assert_eq!(n["pair/lit"].inputs["fg"], "arm/lit");
        assert_eq!(n["pair/lit"].inputs["bg"], "flat");
        assert!(!n["arm"].params.contains_key(LIGHT));
        assert!(n["arm/lit"].params.contains_key(LIGHT));
    }

    #[test]
    fn the_nearest_light_wins_and_the_output_may_be_one() {
        let mut f = doc(
            r##"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"outer","nodes":{
            "arm":{"op":"path","params":{"d":"M0 0H9V9H0Z"}},
            "leg":{"op":"path","params":{"d":"M0 0H9V9H0Z"}},
            "inner":{"op":"toon","inputs":{"source":"arm"}},
            "both":{"op":"over","inputs":{"fg":"inner","bg":"leg"}},
            "outer":{"op":"toon","inputs":{"source":"both"}}}}"##,
        );
        attach(&mut f);
        let n = &f.doc.nodes;
        assert_eq!(f.doc.output, "both");
        assert_eq!(n["both"].inputs["fg"], "arm");
        assert_eq!(n["arm"].params[LIGHT], Param::Text("inner".into()));
        assert_eq!(n["leg"].params[LIGHT], Param::Text("outer".into()));
    }

    #[test]
    fn a_limb_seen_twice_is_two_limbs() {
        let mut f = doc(
            r##"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"lit","nodes":{
            "up":{"op":"path","params":{"d":"M0 0H9V9H0Z","limb":"arm"}},
            "fore":{"op":"path","params":{"d":"M0 9H9V19H0Z","limb":"arm"}},
            "elbow":{"op":"transform","inputs":{"source":"fore"},"params":{"rotation":20}},
            "arm":{"op":"over","inputs":{"fg":"elbow","bg":"up"}},
            "left":{"op":"transform","inputs":{"source":"arm"},"params":{"position":[-20,0]}},
            "right":{"op":"transform","inputs":{"source":"arm"},"params":{"position":[20,0]}},
            "all":{"op":"over","inputs":{"fg":"left","bg":"right"}},
            "lit":{"op":"toon","inputs":{"source":"all"}}}}"##,
        );
        attach(&mut f);
        let ups: Vec<Lit> = ["up", "up/lit"]
            .iter()
            .map(|id| Lit::of(&f.doc.nodes[*id]).unwrap())
            .collect();
        for up in &ups {
            let (fore, under) = &up.limb[0];
            let of = Lit::of(&f.doc.nodes[&fore.id]).unwrap();
            let ids = |v: &[Clocked]| v.iter().map(|c| c.id.clone()).collect::<Vec<_>>();
            assert_eq!(ids(under), ids(&of.under));
            // The forearm under the same side's transform.
            assert_eq!(under.last().unwrap().id, up.under.last().unwrap().id);
            assert_eq!(under.len(), 2);
        }
        assert_ne!(ups[0].under[0].id, ups[1].under[0].id);
    }

    #[test]
    fn thin_shapes_are_not_all_shade() {
        let strip = |w: f32| geom::Geometry {
            segments: [
                [0.0, 0.0, 100.0, 0.0],
                [100.0, 0.0, 100.0, w],
                [100.0, w, 0.0, w],
                [0.0, w, 0.0, 0.0],
            ]
            .iter()
            .flat_map(|s| [s[0], s[1], s[2], s[3], 1.0, 0.0, 0.0, 0.0])
            .collect(),
            bounds: [0.0, 0.0, 100.0, w],
            groups: Vec::new(),
            images: Vec::new(),
            units: 0,
            blocks: Vec::new(),
        };
        let (area, length) = measure(&strip(4.0));
        assert_eq!((area, length), (400.0, 208.0));
        assert!(winding(&strip(4.0)) > 0.0);
        let paint = |fixed| Paint {
            kind: 0.0,
            at: [0.0, -1.0],
            widths: [6.0, 12.0],
            fixed,
            strengths: [1.0, 1.0],
            reach: 0.0,
            per_texel: 1.0,
            tones: [[0.0; 3]; 3],
            texture: None,
            limb: Vec::new(),
            key: 1,
        };
        assert_eq!(paint(false).narrowed((area, length)), [6.0, 0.0]);
        let [lit, shade] = paint(false).narrowed(measure(&strip(12.0)));
        assert!(lit == 6.0 && shade > 6.0 && shade < 7.2, "{shade}");
        assert_eq!(paint(true).narrowed((area, length)), [6.0, 12.0]);
        assert_eq!(paint(false).narrowed(measure(&strip(60.0))), [6.0, 12.0]);
    }
}
