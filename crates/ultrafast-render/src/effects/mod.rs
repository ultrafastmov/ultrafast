//! Built-in weather, skies, fire and water. Most are one shader node that
//! reads nothing, so cameras redraw them at their size wherever they put
//! them; a few are particles, or paths. Each group is a file.

mod fire;
mod rain;
mod sky;
mod snow;
mod water;

use crate::expand::Expansion;
use crate::looks::{Nodes, Value, clear, node, worked_all};
use crate::ops;
use std::collections::BTreeMap;
use ultrafast_graph::{Document, Format, Node, NodeId, Param, Timing};

/// What an effect's shader reads, in order: its `u0`, `u1`, ...
pub(crate) enum Arg {
    Num(&'static str, f64),
    /// A point, two numbers: its default as shares of the frame.
    At(&'static str, f64, f64),
    /// A number whose default is a share of the frame's height.
    High(&'static str, f64),
    /// A color packed in one number.
    Rgb(&'static str, &'static str),
    /// A strength, times the alpha of a color.
    Alpha(&'static str, f64, &'static str),
}

/// An effect that is one shader.
pub(crate) struct Shaded {
    op: &'static str,
    code: &'static str,
    args: &'static [Arg],
    /// Where it draws, by the numbers its shader reads: nothing outside that.
    within: fn(&[f64]) -> ops::Rect,
}

/// It may draw anywhere.
fn anywhere(_: &[f64]) -> ops::Rect {
    ops::UNBOUNDED
}

/// Between two heights, however far to the sides.
fn band(top: f64, bottom: f64) -> ops::Rect {
    const FAR: f64 = 1e6;
    [-FAR, top, FAR, bottom]
}

/// Around the point (`u[0]`, `u[1]`), as far as `r` says (left, up, right,
/// down).
fn around(u: &[f64], r: ops::Rect) -> ops::Rect {
    [u[0] + r[0], u[1] + r[1], u[0] + r[2], u[1] + r[3]]
}

/// Effects built of other nodes.
pub(crate) struct Made {
    op: &'static str,
    make: fn(&str, &Node, &Format) -> Result<Nodes, String>,
}

const PRELUDE: &str = include_str!("../../shaders/effects/fx.slang");

const SHADED: &[&[Shaded]] = &[sky::SHADED, fire::SHADED, rain::SHADED, snow::SHADED, water::SHADED];
const MADE: &[&[Made]] = &[sky::MADE, fire::MADE, rain::MADE, snow::MADE];

fn shaded(op: &str) -> Option<&'static Shaded> {
    SHADED.iter().flat_map(|s| s.iter()).find(|s| s.op == op)
}

fn made(op: &str) -> Option<&'static Made> {
    MADE.iter().flat_map(|s| s.iter()).find(|s| s.op == op)
}

/// Whether `op` is an effect.
pub fn is(op: &str) -> bool {
    shaded(op).is_some() || made(op).is_some()
}

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| is(&n.op))
}

/// Every effect of `doc` as the nodes it stands for.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| is(&n.op)) {
        let nodes = match (shaded(&n.op), made(&n.op)) {
            (Some(s), _) => Ok([(id.clone(), shader(s, n, &doc.format))].into()),
            (_, Some(m)) => (m.make)(id, n, &doc.format),
            _ => unreachable!("an effect"),
        };
        match nodes {
            Ok(nodes) => d.nodes.extend(nodes),
            Err(why) => {
                problems.push((id.clone(), why));
                d.nodes.insert(id.clone(), clear());
            }
        }
    }
    (d, problems)
}

/// A color over time: sRGB and alpha, 0..1.
#[derive(Clone)]
pub(crate) struct Color {
    param: Option<Param>,
    default: [f64; 4],
}

impl Color {
    pub fn of(n: &Node, name: &str, default: &str) -> Color {
        let default = ops::parse_hex(default).unwrap_or([1.0; 4]);
        match n.params.get(name) {
            Some(Param::Text(s)) => Color {
                param: None,
                default: ops::parse_hex(s).unwrap_or(default),
            },
            param => Color {
                param: param.cloned(),
                default,
            },
        }
    }

    pub fn at(&self, t: f64) -> [f64; 4] {
        match self.param.as_ref().and_then(|p| p.eval(t)) {
            Some(v) if v.len() >= 3 => [v[0], v[1], v[2], v.get(3).copied().unwrap_or(1.0)],
            _ => self.default,
        }
    }

    pub fn animated(&self) -> bool {
        self.param.as_ref().is_some_and(Param::is_animated)
    }

    /// Its hex form at rest, with another alpha when asked.
    pub fn hex(&self, alpha: Option<f64>) -> String {
        let c = self.at(0.0);
        let b = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let a = alpha.unwrap_or(1.0) * c[3];
        format!("#{:02x}{:02x}{:02x}{:02x}", b(c[0]), b(c[1]), b(c[2]), b(a))
    }
}

/// A color as `fx_rgb` reads it.
pub(crate) fn packed(c: [f64; 4]) -> f64 {
    let b = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round();
    b(c[0]) * 65536.0 + b(c[1]) * 256.0 + b(c[2])
}

/// One of a shader's values, ready to be read at any time.
enum Read {
    Num(Value),
    Point(Value),
    Rgb(Color),
    Alpha(Value, Color),
}

fn read(args: &[Arg], n: &Node, fmt: &Format) -> Vec<Read> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    // (What an alpha belongs to has its own default.)
    let color = |name: &str| {
        let default = args
            .iter()
            .find_map(|a| match a {
                Arg::Rgb(k, d) if *k == name => Some(*d),
                _ => None,
            })
            .unwrap_or("#ffffff");
        Color::of(n, name, default)
    };
    args.iter()
        .map(|a| match a {
            Arg::Num(k, d) => Read::Num(Value::of(n, k, &[*d])),
            Arg::At(k, x, y) => Read::Point(Value::of(n, k, &[x * w, y * h])),
            Arg::High(k, f) => Read::Num(Value::of(n, k, &[f * h])),
            Arg::Rgb(k, _) => Read::Rgb(color(k)),
            Arg::Alpha(k, d, of) => Read::Alpha(Value::of(n, k, &[*d]), color(of)),
        })
        .collect()
}

impl Read {
    fn animated(&self) -> bool {
        match self {
            Read::Num(v) | Read::Point(v) => v.animated(),
            Read::Rgb(c) => c.animated(),
            Read::Alpha(v, c) => v.animated() || c.animated(),
        }
    }

    fn put(&self, t: f64, out: &mut Vec<f64>) {
        match self {
            Read::Num(v) => out.push(v.num(t)),
            Read::Point(v) => {
                let v = v.at(t);
                out.extend([v[0], v[1]]);
            }
            Read::Rgb(c) => out.push(packed(c.at(t))),
            Read::Alpha(v, c) => out.push(v.num(t) * c.at(t)[3]),
        }
    }
}

/// A shader node that reads `values` (worked out at each moment; `moves` when
/// any of them changes).
pub(crate) fn shader_of(
    n: &Node,
    code: &str,
    moves: bool,
    count: usize,
    values: impl Fn(f64) -> Vec<f64> + Send + Sync + 'static,
) -> Node {
    let mut s = node("shader", [("code", Param::Text(format!("{PRELUDE}{code}")))], []);
    for (k, p) in worked_all(&[], moves, &vec![1; count], values).into_iter().enumerate() {
        s.params.insert(format!("u{k}"), p);
    }
    s.timing = n.timing;
    s
}

fn shader(s: &Shaded, n: &Node, fmt: &Format) -> Node {
    let reads = read(s.args, n, fmt);
    let moves = reads.iter().any(Read::animated);
    let values = move |t: f64| {
        let mut out = Vec::new();
        reads.iter().for_each(|r| r.put(t, &mut out));
        out
    };
    let count = values(0.0).len();
    let within = s.within;
    if within(&values(0.0)) == ops::UNBOUNDED {
        return shader_of(n, s.code, moves, count, values);
    }
    let values = std::sync::Arc::new(values);
    let of = values.clone();
    let mut out = shader_of(n, s.code, moves, count, move |t| values(t));
    // (The shader reads single floats: a px more than it says.)
    let rect = move |t: f64| {
        let [x0, y0, x1, y1] = within(&of(t));
        vec![x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0]
    };
    out.params.extend(
        worked_all(&[], moves, &[4], rect)
            .into_iter()
            .map(|p| (ops::WITHIN.to_string(), p)),
    );
    out
}

pub(crate) fn num(n: &Node, name: &str, default: f64) -> f64 {
    Value::of(n, name, &[default]).num(0.0)
}

pub(crate) fn point(n: &Node, name: &str, default: [f64; 2]) -> [f64; 2] {
    let v = Value::of(n, name, &default).at(0.0);
    [v[0], v[1]]
}

/// `n`'s clock, with no window.
pub(crate) fn clock(n: &Node) -> Option<Timing> {
    n.timing.map(|t| Timing {
        in_point: None,
        out_point: None,
        ..t
    })
}

/// A particle node with these params, on `n`'s timing.
pub(crate) fn particles(n: &Node, params: Vec<(&str, Param)>) -> Node {
    Node {
        op: "particles".into(),
        params: params
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<BTreeMap<_, _>>(),
        timing: n.timing,
        ..Default::default()
    }
}

pub(crate) fn one(id: &str, n: Node) -> Nodes {
    [(NodeId::from(id), n)].into()
}

/// `n`'s param, or a value of its own.
pub(crate) fn or(n: &Node, name: &str, default: Param) -> Param {
    n.params.get(name).cloned().unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Every setting an effect reads is in the op list, and the other way
    /// around: with the same default, where the list gives one.
    #[test]
    fn settings_are_the_listed_ones() {
        let vocab = crate::schema::vocabulary();
        let listed = |op: &str| -> BTreeMap<String, String> {
            let of = vocab.as_array().unwrap().iter().find(|o| o["op"] == op);
            let of = of.unwrap_or_else(|| panic!("`{op}` is not in the op list"));
            let params = of["params"].as_array().unwrap().iter();
            params
                .map(|p| {
                    (
                        p["name"].as_str().unwrap().into(),
                        p["default"].as_str().unwrap_or("").into(),
                    )
                })
                .collect()
        };
        for s in SHADED.iter().flat_map(|s| s.iter()) {
            let listed = listed(s.op);
            let mut read = BTreeSet::new();
            for a in s.args {
                let (k, d) = match a {
                    Arg::Num(k, d) | Arg::Alpha(k, d, _) => (*k, Some(d.to_string())),
                    Arg::At(k, ..) | Arg::High(k, _) => (*k, None),
                    Arg::Rgb(k, d) => (*k, Some(d.to_string())),
                };
                read.insert(k.to_string());
                let there = listed
                    .get(k)
                    .unwrap_or_else(|| panic!("`{}` `{k}` is not listed", s.op));
                assert!(
                    d.is_none_or(|d| d == *there),
                    "`{}` `{k}` says {there}, is {d:?}",
                    s.op,
                    d = a_default(a)
                );
            }
            let extra: Vec<&String> = listed.keys().filter(|k| !read.contains(*k)).collect();
            assert!(extra.is_empty(), "`{}` lists {extra:?}, which nothing reads", s.op);
            let floats = s
                .args
                .iter()
                .map(|a| 1 + matches!(a, Arg::At(..)) as usize)
                .sum::<usize>();
            assert!(floats <= 16, "`{}` takes {floats} numbers", s.op);
            let used = (0..16)
                .filter(|i| s.code.contains(&format!("param({i})")))
                .max()
                .unwrap_or(0);
            assert!(used < floats, "`{}` reads u{used} of {floats}", s.op);
        }
        for m in MADE.iter().flat_map(|m| m.iter()) {
            listed(m.op);
        }
    }

    fn a_default(a: &Arg) -> String {
        match a {
            Arg::Num(_, d) | Arg::Alpha(_, d, _) => d.to_string(),
            Arg::Rgb(_, d) => d.to_string(),
            _ => String::new(),
        }
    }

    #[test]
    fn colors_are_packed_and_their_alpha_is_strength() {
        let n: Node = serde_json::from_str(r##"{"op":"mist","params":{"color":"#ff800080","opacity":0.5}}"##).unwrap();
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":100,"height":100,"fps":30,"duration":1},"output":"a","nodes":{"a":{"op":"solid"}}}"##,
        )
        .unwrap();
        let s = shader(shaded("mist").unwrap(), &n, &doc.format);
        let u = |k: &str| s.params[k].eval(0.0).unwrap()[0];
        assert_eq!(u("u2"), (0xff8000) as f64);
        assert!((u("u3") - 0.5 * 128.0 / 255.0).abs() < 1e-9);
        assert!(!s.is_animated());
        // Moving one of them moves the shader's numbers, not its code.
        let moving: Node =
            serde_json::from_str(r##"{"op":"mist","params":{"color":{"keys":[[0,"#000000"],[2,"#ffffff"]]}}}"##)
                .unwrap();
        let m = shader(shaded("mist").unwrap(), &moving, &doc.format);
        assert!(m.is_animated());
        assert_eq!(m.params["code"], s.params["code"]);
        assert_eq!(m.params["u2"].eval(0.0).unwrap()[0], 0.0);
        assert_eq!(m.params["u2"].eval(2.0).unwrap()[0], 0xffffff as f64);
    }
}
