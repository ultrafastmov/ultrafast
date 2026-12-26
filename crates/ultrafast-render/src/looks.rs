//! Looks made of other nodes whose settings take a little maths: a light
//! pool, a cast shadow. Each becomes a few nodes named after it, the last
//! one under its own id, so what reads it is unchanged.

use crate::expand::Expansion;
use std::collections::BTreeMap;
use std::sync::Arc;
use ultrafast_graph::computed::{Motion, Shared};
use ultrafast_graph::{Changes, Computed, Document, Format, Node, NodeId, Param, Timing};

/// Ops this expands.
pub const OPS: &[&str] = &["light_pool", "cast_shadow"];

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| OPS.contains(&n.op.as_str()))
}

pub(crate) type Nodes = BTreeMap<NodeId, Node>;

/// Every look of `doc` as the nodes it stands for.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    let ids: Vec<NodeId> = doc
        .nodes
        .iter()
        .filter(|(_, n)| OPS.contains(&n.op.as_str()))
        .map(|(id, _)| id.clone())
        .collect();
    for id in ids {
        let n = doc.nodes[&id].clone();
        let made = match n.op.as_str() {
            "light_pool" => Ok(light_pool(&id, &n, &doc.format)),
            _ => cast_shadow(&id, &n, &doc.format),
        };
        match made {
            Ok(nodes) => d.nodes.extend(nodes),
            Err(why) => problems.push((id, why)),
        }
    }
    (d, problems)
}

/// A param's value, or what it is when not set.
#[derive(Clone)]
pub(crate) struct Value {
    pub param: Option<Param>,
    default: Vec<f64>,
}

impl Value {
    pub fn of(n: &Node, name: &str, default: &[f64]) -> Value {
        Value::of_param(n.params.get(name).cloned(), default)
    }

    pub fn of_param(param: Option<Param>, default: &[f64]) -> Value {
        Value {
            param,
            default: default.to_vec(),
        }
    }

    pub fn at(&self, t: f64) -> Vec<f64> {
        let mut v = self
            .param
            .as_ref()
            .and_then(|p| p.eval(t))
            .unwrap_or_else(|| self.default.clone());
        // (One number stands for as many as there are.)
        if v.len() == 1 && self.default.len() > 1 {
            v = vec![v[0]; self.default.len()];
        }
        let have = v.len();
        v.extend(self.default.iter().skip(have));
        v
    }

    pub fn num(&self, t: f64) -> f64 {
        self.at(t).first().copied().unwrap_or(0.0)
    }

    pub fn animated(&self) -> bool {
        self.param.as_ref().is_some_and(Param::is_animated)
    }
}

struct Worked<F> {
    by: F,
    /// When what it is worked out of changes.
    changes: Changes,
}

impl<F: Fn(f64) -> Vec<f64> + Send + Sync> Motion for Worked<F> {
    fn at(&self, t: f64) -> Vec<f64> {
        (self.by)(t)
    }

    fn holds(&self, from: f64, to: f64) -> bool {
        self.changes.none(from, to)
    }
}

/// Params worked out of `from` by `f`, as many numbers each as `lens` says:
/// plain numbers unless one of `from` moves (or `moves` does).
pub(crate) fn worked_all(
    from: &[&Value],
    moves: bool,
    lens: &[usize],
    f: impl Fn(f64) -> Vec<f64> + Send + Sync + 'static,
) -> Vec<Param> {
    let mut at = 0;
    let places: Vec<(usize, usize)> = lens
        .iter()
        .map(|len| {
            at += len;
            (at - len, *len)
        })
        .collect();
    if !moves && !from.iter().any(|v| v.animated()) {
        let all = f(0.0);
        return places
            .into_iter()
            .map(|(from, len)| match len {
                1 => Param::Number(all[from]),
                _ => Param::Vector(all[from..from + len].to_vec()),
            })
            .collect();
    }
    let changes = match moves {
        true => Changes::always(),
        false => Changes::of(from.iter().filter_map(|v| v.param.as_ref()).map(Param::changes)),
    };
    let of: Arc<Shared> = Shared::new(Worked { by: f, changes });
    places
        .into_iter()
        .map(|(from, len)| {
            Param::Computed(Computed {
                of: of.clone(),
                from,
                len,
            })
        })
        .collect()
}

/// [`worked_all`], a known number of them.
pub(crate) fn worked<const N: usize>(
    from: &[&Value],
    moves: bool,
    lens: [usize; N],
    f: impl Fn(f64) -> Vec<f64> + Send + Sync + 'static,
) -> [Param; N] {
    worked_all(from, moves, &lens, f)
        .try_into()
        .unwrap_or_else(|_| unreachable!("one param a length"))
}

/// An empty layer.
pub(crate) fn clear() -> Node {
    node("solid", [("color", Param::Text("#00000000".into()))], [])
}

pub(crate) fn node<const P: usize, const I: usize>(
    op: &str,
    params: [(&str, Param); P],
    inputs: [(&str, NodeId); I],
) -> Node {
    Node {
        op: op.to_string(),
        params: params.map(|(k, v)| (k.to_string(), v)).into(),
        inputs: inputs.map(|(k, v)| (k.to_string(), v)).into(),
        ..Default::default()
    }
}

/// Puts the look's nodes on its clock. Only its paint has its window: with no
/// paint the rest shows nothing, and passes nothing through.
fn clocked(n: &Node, nodes: impl IntoIterator<Item = (NodeId, Node)>, paint: &str) -> Nodes {
    let clock = n.timing.map(|t| Timing {
        in_point: None,
        out_point: None,
        ..t
    });
    nodes
        .into_iter()
        .map(|(id, mut x)| {
            x.timing = if id == paint { n.timing } else { clock };
            (id, x)
        })
        .collect()
}

fn color(n: &Node, name: &str, default: &str) -> Param {
    n.params
        .get(name)
        .cloned()
        .unwrap_or_else(|| Param::Text(default.into()))
}

/// Flat rings of light around a point: a stepped gradient from white to
/// nothing, squashed, as the matte of the light's color.
fn light_pool(id: &str, n: &Node, fmt: &Format) -> Nodes {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let radius = Value::of(n, "radius", &[400.0]);
    let steps = Value::of(n, "steps", &[5.0]);
    let squash = Value::of(n, "squash", &[0.31]);
    let flicker = Value::of(n, "flicker", &[0.0]);
    let center = n
        .params
        .get("center")
        .cloned()
        .unwrap_or_else(|| Param::Vector(vec![w / 2.0, h / 2.0]));
    let wavers = flicker.animated() || flicker.num(0.0) != 0.0;
    let (r, s, q, k) = (radius.clone(), steps.clone(), squash.clone(), flicker.clone());
    let [radius, steps, scale] = worked(&[&radius, &steps, &squash, &flicker], wavers, [1, 1, 2], move |t| {
        let k = k.num(t);
        let waver = 1.0 + ultrafast_graph::expr::wiggle(t, 4.2, k, 11.0);
        let n = s.num(t).round().clamp(1.0, 16.0);
        // One more band, of nothing, lies outside its edge.
        let r = (r.num(t) * waver).max(0.0) * (n + 1.0) / n;
        vec![r, n + 1.0, 1.0, q.num(t)]
    });
    let rings = node(
        "gradient",
        [
            ("kind", Param::Text("radial".into())),
            ("center", center.clone()),
            ("radius", radius),
            ("steps", steps),
            ("a", Param::Text("#ffffff".into())),
            ("b", Param::Text("#ffffff00".into())),
        ],
        [],
    );
    let (rings_id, flat_id, paint_id) = (format!("{id}/rings"), format!("{id}/flat"), format!("{id}/paint"));
    let flat = node(
        "transform",
        [("position", center.clone()), ("anchor", center), ("scale", scale)],
        [("source", rings_id.clone())],
    );
    let paint = node("solid", [("color", color(n, "color", "#ff9a4a"))], []);
    let out = node("mask", [], [("source", paint_id.clone()), ("matte", flat_id.clone())]);
    let nodes = [
        (rings_id, rings),
        (flat_id, flat),
        (paint_id.clone(), paint),
        (id.to_string(), out),
    ];
    clocked(n, nodes, &paint_id)
}

/// The least a shadow lies toward or away from the viewer: a light level
/// with the foot would make it a line.
const FLATTEST: f64 = 0.12;

/// The source's outline in one color, laid on the ground away from a light.
fn cast_shadow(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let Some(source) = n.inputs.get("source").cloned() else {
        return Err("`cast_shadow` needs an input `source`: what casts it".into());
    };
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let foot = Value::of(n, "foot", &[w / 2.0, h * 0.8]);
    let light = Value::of(n, "light", &[w / 4.0, h * 0.6]);
    let length = Value::of(n, "length", &[0.5]);
    let (f, l, k) = (foot.clone(), light.clone(), length.clone());
    let [position, anchor, scale, skew] = worked(&[&foot, &light, &length], false, [2, 2, 2, 1], move |t| {
        let (f, l) = (f.at(t), l.at(t));
        let k = k.num(t).max(0.0);
        let (dx, dy) = (f[0] - l[0], f[1] - l[1]);
        let len = dx.hypot(dy).max(1e-6);
        let (dx, mut dy) = (dx / len, dy / len);
        if dy.abs() < FLATTEST {
            dy = if dy < 0.0 { -FLATTEST } else { FLATTEST };
        }
        // What stands h above the foot lands h * k along (dx, dy) from it.
        vec![f[0], f[1], f[0], f[1], 1.0, -k * dy, (dx / dy).atan().to_degrees()]
    });
    let (paint_id, cut_id) = (format!("{id}/paint"), format!("{id}/cut"));
    let paint = node("solid", [("color", color(n, "color", "#1b0d2080"))], []);
    let cut = node("mask", [], [("source", paint_id.clone()), ("matte", source)]);
    let out = node(
        "transform",
        [
            ("position", position),
            ("anchor", anchor),
            ("scale", scale),
            ("skew", skew),
        ],
        [("source", cut_id.clone())],
    );
    let nodes = [(paint_id.clone(), paint), (cut_id, cut), (id.to_string(), out)];
    Ok(clocked(n, nodes, &paint_id))
}
