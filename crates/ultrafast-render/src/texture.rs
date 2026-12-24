//! Textures, fills, soft edges and outlines of paths.
//!
//! A `texture` is painted with its shape, in the shape's own space
//! ([`Texture`]): no layer of its own. The rest stands for a few other nodes
//! ([`expand`]), the last one under the path's own id.

use crate::expand::Expansion;
use crate::looks::{Nodes, node};
use crate::{geom, ops};
use std::hash::{Hash, Hasher};
use ultrafast_graph::{Document, Format, Node, NodeId, Param, Timing};

/// The names of textures, in the order `tx_value` numbers them from 1.
pub const NAMES: &[&str] = &[
    "paper", "grain", "brush", "hatch", "stipple", "mottle", "weave", "fur", "halftone",
];

/// The texture of a path at a moment.
#[derive(Debug, Clone)]
pub(crate) struct Texture {
    /// What `textured` reads, in order.
    params: [f32; 13],
}

/// The texture a path names, from 1.
fn kind(n: &Node) -> Option<usize> {
    let name = ops::text(n, "texture").filter(|_| n.op == "path")?;
    NAMES.iter().position(|k| *k == name).map(|k| k + 1)
}

/// Whether a path is painted with a texture.
pub(crate) fn on(n: &Node) -> bool {
    kind(n).is_some()
}

impl Texture {
    /// The texture of path `n` at its own time `t`; `local` maps its space to
    /// device texels.
    pub fn of(n: &Node, t: f64, local: ops::Affine) -> Option<Texture> {
        let kind = kind(n)?;
        let num = |k: &str, d: f64| {
            n.params
                .get(k)
                .and_then(|p| p.eval(t))
                .and_then(|v| v.first().copied())
                .unwrap_or(d)
        };
        let amount = num("texture_amount", 0.35).clamp(0.0, 4.0);
        let scale = num("texture_scale", 1.0);
        if amount <= 0.0 || scale.abs() < 1e-6 {
            return None;
        }
        let turn = num("texture_angle", 0.0).to_radians();
        // The texture's space to the shape's, and on to the texels.
        let from = local
            .mul(ops::Affine::rotate(turn))
            .mul(ops::Affine::scale(scale, scale));
        let to = from.inverse()?.0;
        let px = to[0].hypot(to[1]).max(to[2].hypot(to[3]));
        let ink = match n.params.get("texture_color") {
            Some(Param::Text(s)) => ops::parse_hex(s),
            Some(p) => p
                .eval(t)
                .filter(|v| v.len() >= 3)
                .map(|v| [v[0], v[1], v[2], v.get(3).copied().unwrap_or(1.0)]),
            None => None,
        };
        let [r, g, b, a] = ink.unwrap_or([0.0; 4]);
        let lin = ops::srgb_to_linear;
        let params = [
            kind as f64,
            amount,
            to[0],
            to[1],
            to[2],
            to[3],
            to[4],
            to[5],
            px,
            lin(r),
            lin(g),
            lin(b),
            a,
        ];
        params.iter().all(|v| v.is_finite()).then(|| Texture {
            params: params.map(|v| v as f32),
        })
    }

    pub fn params(&self) -> &[f32] {
        &self.params
    }

    pub fn hash(&self, h: &mut impl Hasher) {
        self.params.iter().for_each(|v| v.to_bits().hash(h));
    }
}

/// The hidden params of a path's soft edge (a `blur`) that hold the path's
/// own `scale` and `rotation`, which size the blur as they size the path
/// (see `Spread::of`).
pub(crate) const OWN: [(&str, &str); 2] = [("scale", "_own_scale"), ("rotation", "_own_rotation")];

/// The hidden param of a path's soft edge that is of a path larger than a
/// picture of it can be: what moves it moves the path under it.
pub(crate) const VAST: &str = "_vast";

/// Whether a path reaches further than its picture, a frame past the frame
/// each way: seen small, it would end there.
fn vast(id: &str, n: &Node, fmt: &Format) -> bool {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let moves = geom::outline_changes(n) || geom::placement_changes(n);
    (0..=if moves { 8 } else { 0 }).any(|k| {
        let t = fmt.duration * k as f64 / 8.0;
        let t = n.timing.map_or(t, |own| own.local(t));
        let Ok(path) = geom::local_path(id, n, fmt, t) else {
            return false;
        };
        if path.elements().is_empty() {
            return false;
        }
        let place = kurbo::Affine::new(geom::placement_affine(n, t).0);
        let b = kurbo::Shape::bounding_box(&(place * path));
        b.x0 < -w || b.y0 < -h || b.x1 > 2.0 * w || b.y1 > 2.0 * h
    })
}

/// How the soft edge `n` (a `blur`) is scaled and turned with its path at
/// its own time `t`, if it is a path's.
pub(crate) fn own(n: &Node, t: f64) -> Option<ops::Affine> {
    if !OWN.iter().any(|(_, own)| n.params.contains_key(*own)) {
        return None;
    }
    let [sx, sy] = ultrafast_graph::Nums::of(n, OWN[0].1, [1.0, 1.0]).at(t);
    let [turn] = ultrafast_graph::Nums::of(n, OWN[1].1, [0.0]).at(t);
    Some(ops::Affine::rotate(turn.to_radians()).mul(ops::Affine::scale(sx, sy)))
}

fn positive(n: &Node, name: &str) -> bool {
    n.params.get(name).is_some_and(|p| match p {
        Param::Number(v) => *v > 0.0,
        _ => true,
    })
}

fn stands_for_more(n: &Node) -> bool {
    n.op == "path"
        && (n.inputs.contains_key("fill")
            || positive(n, "feather")
            || (n.params.contains_key("stroke_color") && positive(n, "stroke")))
}

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(stands_for_more)
}

/// Every such path of `doc` as the nodes it stands for.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| stands_for_more(n)) {
        d.nodes.extend(nodes(id, n, &doc.format));
    }
    (d, Vec::new())
}

/// The clock of `n`, with no window.
fn clock(n: &Node) -> Option<Timing> {
    n.timing.map(|t| Timing {
        in_point: None,
        out_point: None,
        ..t
    })
}

fn nodes(id: &str, n: &Node, fmt: &Format) -> Nodes {
    let mut out = Nodes::new();
    let mut shape = n.clone();
    let fill = shape.inputs.remove("fill");
    let feather = shape.params.remove("feather").filter(|_| positive(n, "feather"));
    let line = shape.params.remove("stroke_color").filter(|_| positive(n, "stroke"));
    // Only the shape has the window: with no shape the rest shows nothing.
    let clocked = |mut x: Node| {
        x.timing = clock(n);
        x
    };
    // Its outline, over it: drawn as it is, not lit.
    let outline = line.map(|color| {
        let mut l = n.clone();
        l.inputs.clear();
        for k in ["feather", "stroke_color", "texture", "tones", "tones_in", "limb"] {
            l.params.remove(k);
        }
        l.params.insert("color".into(), color);
        l.params.insert("toon".into(), Param::Bool(false));
        for k in geom::STROKE_PARAMS {
            shape.params.remove(*k);
        }
        l
    });
    let mut top: NodeId = format!("{id}/shape");
    if let Some(fill) = fill {
        // The fill moves with the shape. Multiplied by the shape in white,
        // colour and alpha, it is cut to the shape and takes the light the
        // shape is under; where it is clear (rings on water, a picture's
        // see-through parts) the shape is too. (A `multiply` blend laid the
        // white shape wherever the fill was clear.)
        let mut moved = node("transform", [], [("source", fill)]);
        // (A path's own are the origin; a transform's the frame's center.)
        let origin = || Param::Vector(vec![0.0, 0.0]);
        for (k, default) in [
            ("position", Some(origin())),
            ("anchor", Some(origin())),
            ("scale", None),
            ("rotation", None),
        ] {
            if let Some(p) = n.params.get(k).cloned().or(default) {
                moved.params.insert(k.into(), p);
            }
        }
        shape.params.insert("color".into(), Param::Text("#ffffff".into()));
        let (moved_id, paint_id) = (format!("{id}/fill"), format!("{id}/paint"));
        let paint = node(
            "composite",
            [("operator", Param::Text("multiply".into()))],
            [("fg", top.clone()), ("bg", moved_id.clone())],
        );
        out.insert(top, shape);
        out.insert(moved_id, clocked(moved));
        out.insert(paint_id.clone(), clocked(paint));
        top = paint_id;
    } else {
        out.insert(top.clone(), shape);
    }
    if let Some(line) = outline {
        let (line_id, inked) = (format!("{id}/line"), format!("{id}/inked"));
        out.insert(line_id.clone(), line);
        out.insert(inked.clone(), node("over", [], [("fg", line_id), ("bg", top)]));
        top = inked;
    }
    if let Some(radius) = feather {
        // The soft edge is as wide in the path's own space as its outline:
        // the path's own scale and turn size it with the shape.
        let mut blur = node("blur", [("radius", radius)], [("source", top)]);
        for (k, own) in OWN {
            if let Some(p) = n.params.get(k) {
                blur.params.insert(own.into(), p.clone());
            }
        }
        if vast(id, n, fmt) {
            blur.params.insert(VAST.into(), Param::Bool(true));
        }
        let soft = format!("{id}/soft");
        out.insert(soft.clone(), clocked(blur));
        top = soft;
    }
    // The last of them is the path, to what reads it.
    let last = out.remove(&top).expect("the last node made");
    out.insert(id.to_string(), last);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn expanded(nodes: Value) -> std::collections::BTreeMap<NodeId, Node> {
        let doc = Document::from_json(
            &json!({"version": 1, "format": {"width": 100, "height": 100, "fps": 30, "duration": 4},
            "output": "p", "nodes": nodes})
            .to_string(),
        )
        .unwrap();
        assert!(used_by(&doc));
        expand(&doc).0.nodes
    }

    #[test]
    fn a_fill_rides_its_shape() {
        let n = expanded(json!({"g": {"op": "gradient"},
            "p": {"op": "path", "inputs": {"fill": "g"}, "params": {"kind": "circle", "position": [5, 6], "rotation": 30},
                "timing": {"in": 1, "out": 2, "offset": 1}}}));
        assert_eq!(n["p"].op, "composite");
        assert_eq!(n["p"].params["operator"], Param::Text("multiply".into()));
        assert_eq!(
            (&n["p"].inputs["fg"], &n["p"].inputs["bg"]),
            (&"p/shape".to_string(), &"p/fill".to_string())
        );
        assert_eq!(n["p/fill"].params["position"], Param::Vector(vec![5.0, 6.0]));
        assert_eq!(n["p/fill"].params["rotation"], Param::Number(30.0));
        assert_eq!(n["p/fill"].params["anchor"], Param::Vector(vec![0.0, 0.0]));
        assert!(n["p/shape"].inputs.is_empty());
        // Only the shape has the window; all have the clock.
        assert_eq!(n["p/shape"].timing.unwrap().in_point, Some(1.0));
        assert!(!n["p"].timing.unwrap().has_window());
        assert_eq!(n["p/fill"].timing.unwrap().offset, 1.0);
    }

    #[test]
    fn a_soft_edge_is_sized_with_its_path() {
        let keys = json!({"keys": [{"t": 0, "v": [0.1, 0.2], "ease": "linear"}, {"t": 2, "v": [0.3, 0.4]}]});
        let n = expanded(json!({"p": {"op": "path", "params": {"kind": "circle", "feather": 50,
            "scale": keys, "rotation": 90, "position": [5, 6], "anchor": [1, 2]}}}));
        assert_eq!(n["p"].op, "blur");
        assert_eq!(n["p"].params["radius"], Param::Number(50.0));
        let m = own(&n["p"], 1.0).unwrap().0;
        // Scaled [0.2, 0.3], then turned a quarter: no move.
        let want = [0.0, 0.2, -0.3, 0.0, 0.0, 0.0];
        assert!(m.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-9), "{m:?}");
    }

    #[test]
    fn a_soft_edge_knows_a_path_larger_than_its_picture() {
        let wide = |params: Value| {
            let mut p = json!({"feather": 5});
            p.as_object_mut().unwrap().extend(params.as_object().unwrap().clone());
            expanded(json!({"p": {"op": "path", "params": p}}))["p"]
                .params
                .contains_key(VAST)
        };
        // (The frame is 100 px wide and high.)
        assert!(!wide(json!({"d": "M-100 0H200V50H-100Z"})));
        assert!(wide(json!({"d": "M-101 0H200V50H-101Z"})));
        assert!(wide(json!({"d": "M0 0H50V201H0Z"})));
        // As large as it is drawn itself, whenever it is.
        assert!(!wide(json!({"d": "M-1000 0H1000V50H-1000Z", "scale": 0.05})));
        assert!(wide(json!({"d": "M0 0H50V50H0Z", "position": [160, 0]})));
        assert!(wide(json!({"d": "M0 0H50V50H0Z",
            "position": {"keys": [{"t": 1, "v": [0, 0]}, {"t": 2, "v": [160, 0]}]}})));
        assert!(!wide(json!({"d": "nothing"})));
    }

    #[test]
    fn an_outline_and_a_soft_edge() {
        let n = expanded(
            json!({"p": {"op": "path", "params": {"kind": "circle", "color": "#ff0000", "stroke": 4,
            "dash": [3, 2], "stroke_color": "#000000", "feather": 2}}}),
        );
        assert_eq!(n["p"].op, "blur");
        assert_eq!(n["p"].inputs["source"], "p/inked");
        assert!(own(&n["p"], 0.0).is_none());
        assert_eq!(n["p/line"].params["color"], Param::Text("#000000".into()));
        assert_eq!(n["p/line"].params["stroke"], Param::Number(4.0));
        assert_eq!(n["p/line"].params["toon"], Param::Bool(false));
        assert!(!n["p/shape"].params.contains_key("stroke") && !n["p/shape"].params.contains_key("dash"));
        // An outline alone is a stroked path, as ever.
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":9,"height":9,"fps":30,"duration":1},"output":"p",
            "nodes":{"p":{"op":"path","params":{"kind":"circle","stroke":4,"texture":"paper"}}}}"##,
        )
        .unwrap();
        assert!(!used_by(&doc));
    }

    #[test]
    fn a_texture_is_in_its_shapes_space() {
        let n: Node =
            serde_json::from_value(json!({"op": "path", "params": {"texture": "fur", "texture_scale": 2}})).unwrap();
        // A camera that doubles the shape at (10, 20): 4 texels a px of it.
        let local = ops::Affine::translate(10.0, 20.0).mul(ops::Affine::scale(2.0, 2.0));
        let t = Texture::of(&n, 0.0, local).unwrap();
        let p = t.params();
        assert_eq!(p[0], 8.0);
        assert!((p[2] - 0.25).abs() < 1e-6 && (p[8] - 0.25).abs() < 1e-6, "{p:?}");
        // The shape's origin is the texture's.
        assert!((p[2] * 10.0 + p[4] * 20.0 + p[6]).abs() < 1e-5, "{p:?}");
        let plain: Node = serde_json::from_value(json!({"op": "path", "params": {"texture_amount": 1}})).unwrap();
        assert!(Texture::of(&plain, 0.0, local).is_none());
    }
}
