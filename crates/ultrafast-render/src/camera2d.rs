//! A camera over flat layers at different depths. A `scene2d` lists the
//! layers; each `camera2d` on it becomes one transform per layer, worked out
//! once a moment, and the layers laid over one another. A transform travels
//! down to what a layer draws, so paths stay sharp and shaders follow.

use crate::expand::Expansion;
use crate::looks::{Nodes, Value, clear, node, worked_all};
use std::collections::BTreeMap;
use ultrafast_graph::{Document, Format, Item, KeySpace, Node, NodeId, Param, Timing, names_apart};

/// Ops this expands.
pub const OPS: &[&str] = &["scene2d", "camera2d"];

/// End the ids of what a camera lays over a layer for how far away it is: air,
/// and the softness of what is out of focus.
const HAZE: &str = "/__haze";
const SOFT: &str = "/__soft";

/// Whether a node is one of those: what stands at another depth has that
/// one's.
pub(crate) fn is_of_depth(id: &str) -> bool {
    id.ends_with(HAZE) || id.ends_with(SOFT)
}

pub fn used_by(doc: &Document) -> bool {
    doc.nodes.values().any(|n| OPS.contains(&n.op.as_str()))
}

/// Every camera and scene of `doc` as the nodes they stand for.
pub fn expand(doc: &Document) -> Expansion {
    let mut d = doc.clone();
    let mut problems = Vec::new();
    for (id, n) in doc.nodes.iter().filter(|(_, n)| OPS.contains(&n.op.as_str())) {
        let made = match n.op.as_str() {
            "scene2d" => Ok(at_rest(id, n)),
            _ => camera(id, n, &doc.nodes, &doc.format),
        };
        match made {
            Ok(nodes) => d.nodes.extend(nodes),
            Err(why) => {
                problems.push((id.clone(), why));
                d.nodes.insert(id.clone(), clear());
            }
        }
    }
    (d, problems)
}

/// How a layer is laid over those under it.
fn mode(item: &Item) -> &str {
    match item.params.get("mode") {
        Some(Param::Text(m)) => m,
        _ => "normal",
    }
}

/// Lays `layers` (each with its blend mode) over one another, bottom first,
/// under the id `id`.
fn stacked(id: &str, layers: &[(NodeId, String)]) -> Nodes {
    let mut out = Nodes::new();
    let (Some((first, _)), true) = (layers.first(), layers.len() > 1) else {
        let only = layers.first().map(|(s, _)| s.clone());
        out.insert(
            id.to_string(),
            match only {
                Some(s) => node("opacity", [("opacity", Param::Number(1.0))], [("source", s)]),
                None => clear(),
            },
        );
        return out;
    };
    if layers.iter().all(|(_, m)| m == "normal") {
        let mut n = node("over", [], []);
        for (k, (s, _)) in layers.iter().enumerate() {
            n.inputs.insert(format!("in{k}"), s.clone());
        }
        out.insert(id.to_string(), n);
        return out;
    }
    let mut under = first.clone();
    for (k, (s, m)) in layers.iter().enumerate().skip(1) {
        let at = if k + 1 == layers.len() {
            id.to_string()
        } else {
            format!("{id}/__on{k}")
        };
        let n = match m.as_str() {
            "normal" => node("over", [], [("fg", s.clone()), ("bg", under)]),
            m => node(
                "blend",
                [("mode", Param::Text(m.into()))],
                [("fg", s.clone()), ("bg", under)],
            ),
        };
        out.insert(at.clone(), n);
        under = at;
    }
    out
}

/// The layers of a scene a camera moves, each with what it is called under
/// the camera.
pub(crate) fn named_layers(items: &[Item]) -> Vec<(String, &Item)> {
    let shown: Vec<&Item> = items.iter().filter(|i| i.source.is_some()).collect();
    let names = names_apart(shown.iter().enumerate().map(|(k, i)| i.name(k)));
    names.into_iter().zip(shown).collect()
}

/// A scene nothing looks at through a camera: its layers as they are.
fn at_rest(id: &str, n: &Node) -> Nodes {
    let layers: Vec<(NodeId, String)> = n
        .items
        .iter()
        .filter_map(|i| Some((i.source.clone()?, mode(i).to_string())))
        .collect();
    let mut out = stacked(id, &layers);
    if let Some(top) = out.get_mut(id) {
        top.timing = n.timing;
    }
    out
}

/// What a camera's `scene` input leads to: the scene, and the `toon` and
/// `relight` nodes on the way to it, outermost first.
fn scene_of<'a>(start: &str, nodes: &'a BTreeMap<NodeId, Node>) -> Option<(&'a Node, Vec<(&'a NodeId, &'a Node)>)> {
    let mut at = start;
    let mut through = Vec::new();
    // (No further than a chain can be: a document may hold a loop.)
    for _ in 0..=nodes.len() {
        let (id, n) = nodes.get_key_value(at)?;
        match n.op.as_str() {
            "scene2d" => return Some((n, through)),
            "toon" | "relight" => {
                through.push((id, n));
                at = n.inputs.get("source")?;
            }
            _ => return None,
        }
    }
    None
}

/// `zoom` as it eases: by ratio, unless its keys say otherwise.
fn by_ratio(mut v: Value) -> Value {
    if let Some(Param::Animated { space, .. }) = &mut v.param {
        space.get_or_insert(KeySpace::Log);
    }
    v
}

/// Hertz of `drift` and `shake`.
const DRIFT: f64 = 0.12;
const SHAKE: f64 = 3.2;

/// Numbers a layer's transform takes: anchor, scale, position, rotation.
const PER_LAYER: [usize; 4] = [2, 1, 2, 1];

fn camera(id: &str, n: &Node, nodes: &BTreeMap<NodeId, Node>, fmt: &Format) -> Result<Nodes, String> {
    let Some(start) = n.inputs.get("scene") else {
        return Err("`camera2d` needs an input `scene`: the `scene2d` it looks at".into());
    };
    let Some((scene, through)) = scene_of(start, nodes) else {
        return Err(format!(
            "`camera2d` looks at a `scene2d` (or a `toon` or `relight` of one) in the same graph; `{start}` isn't one"
        ));
    };
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let home = [w / 2.0, h / 2.0];
    let look = Value::of(n, "look", &home);
    let zoom = by_ratio(Value::of(n, "zoom", &[1.0]));
    let roll = Value::of(n, "roll", &[0.0]);
    let drift = Value::of(n, "drift", &[0.0]);
    let shake = Value::of(n, "shake", &[0.0]);
    let seed = Value::of(n, "seed", &[1.0]);
    let layers: Vec<(String, &NodeId, &Item)> = named_layers(&scene.items)
        .into_iter()
        .filter_map(|(name, i)| Some((name, i.source.as_ref()?, i)))
        .collect();
    let depths: Vec<Value> = layers
        .iter()
        .map(|(_, _, i)| Value::of_param(i.params.get("parallax").cloned(), &[1.0]))
        .collect();
    let moved = |v: &Value| v.animated() || v.num(0.0) != 0.0;
    let alive = moved(&drift) || moved(&shake);
    let mut from: Vec<&Value> = vec![&look, &zoom, &roll];
    from.extend(&depths);
    let (lk, zm, rl, dr, sh, sd, dp) = (
        look.clone(),
        zoom.clone(),
        roll.clone(),
        drift.clone(),
        shake.clone(),
        seed.clone(),
        depths.clone(),
    );
    let lens: Vec<usize> = layers.iter().flat_map(|_| PER_LAYER).collect();
    let params = worked_all(&from, alive, &lens, move |t| {
        let wiggle = ultrafast_graph::expr::wiggle;
        let l = lk.at(t);
        let z = zm.num(t).max(1e-4);
        let (d, s, seed) = (dr.num(t), sh.num(t), sd.num(t) * 17.0);
        // (Both as far on screen however close the camera is.)
        let x = l[0] + wiggle(t, DRIFT, d, seed + 1.0) / z;
        let y = l[1] + wiggle(t, DRIFT, d * 0.7, seed + 2.0) / z;
        let (sx, sy) = (wiggle(t, SHAKE, s, seed + 3.0), wiggle(t, SHAKE, s, seed + 4.0));
        let r = rl.num(t);
        dp.iter()
            .flat_map(|p| {
                let p = p.num(t);
                [
                    home[0] + p * (x - home[0]),
                    home[1] + p * (y - home[1]),
                    z.powf(p),
                    home[0] + sx,
                    home[1] + sy,
                    r,
                ]
            })
            .collect()
    });
    let clock = n.timing.map(|t| Timing {
        in_point: None,
        out_point: None,
        ..t
    });
    let haze = n.params.get("haze").cloned();
    let haze_amount = Value::of(n, "haze_amount", &[0.35]);
    let focus = Value::of(n, "focus", &[1.0]);
    let aperture = Value::of(n, "aperture", &[0.0]);
    let mut out = Nodes::new();
    let mut shown: Vec<(NodeId, String)> = Vec::new();
    for (k, ((name, source, item), p)) in layers.iter().zip(&depths).enumerate() {
        let named = format!("{id}/{name}");
        let mut top: NodeId = (*source).clone();
        for (wid, wn) in through.iter().rev() {
            let mut copy = (*wn).clone();
            copy.inputs.insert("source".into(), top);
            top = format!("{named}/{wid}");
            out.insert(top.clone(), copy);
        }
        let fixed = !p.animated() && p.num(0.0) == 0.0;
        if !fixed {
            let [a, s, pos, r] = &params[k * 4..k * 4 + 4] else {
                unreachable!("four params a layer")
            };
            let mut t = node(
                "transform",
                [
                    ("anchor", a.clone()),
                    ("scale", s.clone()),
                    ("position", pos.clone()),
                    ("rotation", r.clone()),
                ],
                [("source", top)],
            );
            t.timing = clock;
            top = named.clone();
            out.insert(top.clone(), t);
        }
        // Air between the camera and what is farther than the subject.
        if let (Some(color), false) = (&haze, fixed) {
            let (p, k) = (p.clone(), haze_amount.clone());
            let amount = worked_all(&[&p.clone(), &k.clone()], false, &[1], move |t| {
                vec![k.num(t) * (1.0 - p.num(t)).clamp(0.0, 1.0)]
            });
            if amount[0] != Param::Number(0.0) {
                let mut r = node(
                    "relight",
                    [("color", color.clone()), ("amount", amount[0].clone())],
                    [("source", top)],
                );
                r.timing = clock;
                top = format!("{named}{HAZE}");
                out.insert(top.clone(), r);
            }
        }
        // Depth of field.
        let (p, f, a) = (p.clone(), focus.clone(), aperture.clone());
        let radius = worked_all(&[&p.clone(), &f.clone(), &a.clone()], false, &[1], move |t| {
            vec![(a.num(t) * (p.num(t) - f.num(t)).abs()).max(0.0)]
        });
        if radius[0] != Param::Number(0.0) && !fixed {
            let mut b = node("blur", [("radius", radius[0].clone())], [("source", top)]);
            b.timing = clock;
            top = format!("{named}{SOFT}");
            out.insert(top.clone(), b);
        }
        shown.push((top, mode(item).to_string()));
    }
    let Some(window) = n.timing.filter(Timing::has_window) else {
        out.extend(stacked(id, &shown));
        return Ok(out);
    };
    // Outside its window a camera shows nothing.
    let all = format!("{id}/__all");
    out.extend(stacked(&all, &shown));
    let empty = format!("{id}/__empty");
    out.insert(empty.clone(), clear());
    let mut gate = node("mix", [("t", Param::Number(1.0))], [("a", empty), ("b", all)]);
    gate.timing = Some(window);
    out.insert(id.to_string(), gate);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value as Json, json};

    fn doc(nodes: Json) -> Document {
        let text = json!({"version": 1, "format": {"width": 1920, "height": 1080, "fps": 60, "duration": 6},
            "output": "cam", "nodes": nodes});
        Document::from_json(&text.to_string()).unwrap()
    }

    fn expanded(nodes: Json) -> ultrafast_graph::Nodes {
        let (d, problems) = expand(&doc(nodes));
        assert!(problems.is_empty(), "{problems:?}");
        d.nodes
    }

    fn scene(items: Json) -> Json {
        json!({"op": "scene2d", "items": items})
    }

    fn at(n: &Node, name: &str, t: f64) -> Vec<f64> {
        n.params[name].eval(t).unwrap()
    }

    #[test]
    fn layers_move_and_zoom_by_their_depth() {
        let n = expanded(json!({
            "sky": {"op": "solid"}, "hill": {"op": "solid"}, "near": {"op": "solid"}, "label": {"op": "solid"},
            "world": scene(json!([{"id": "sky", "source": "sky", "parallax": 0.25}, {"id": "hill", "source": "hill"},
                {"id": "near", "source": "near", "parallax": 1.5}, {"id": "label", "source": "label", "parallax": 0}])),
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {
                "look": {"keys": [[0, [960, 540]], [2, [1360, 340]]]}, "zoom": {"keys": [[0, 1], [2, 4]]}}}}));
        // The episode 2 camera: home + p (look - home), zoom to the power p.
        for (layer, p) in [("cam/sky", 0.25), ("cam/hill", 1.0), ("cam/near", 1.5)] {
            for (t, look, zoom) in [
                (0.0, [960.0, 540.0], 1.0),
                (1.0, [1160.0, 440.0], 2.0f64),
                (2.0, [1360.0, 340.0], 4.0),
            ] {
                let l = &n[layer];
                let a = at(l, "anchor", t);
                assert!((a[0] - (960.0 + p * (look[0] - 960.0))).abs() < 1e-9, "{layer} at {t}");
                assert!((a[1] - (540.0 + p * (look[1] - 540.0))).abs() < 1e-9, "{layer} at {t}");
                assert!((at(l, "scale", t)[0] - zoom.powf(p)).abs() < 1e-9, "{layer} at {t}");
                assert_eq!(at(l, "position", t), [960.0, 540.0]);
            }
        }
        let over: Vec<&NodeId> = n["cam"].layers().unwrap();
        assert_eq!(over, ["cam/sky", "cam/hill", "cam/near", "label"]);
        // Without a camera the scene is its layers.
        assert_eq!(n["world"].layers().unwrap().len(), 4);
    }

    #[test]
    fn a_still_camera_is_plain_numbers() {
        let n = expanded(json!({"a": {"op": "solid"}, "world": scene(json!([{"source": "a"}])),
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": [1210, 600], "zoom": 2.6}}}));
        assert!(!n["cam/0"].is_animated());
        assert_eq!(n["cam/0"].params["scale"], Param::Number(2.6));
        let n = expanded(json!({"a": {"op": "solid"}, "world": scene(json!([{"source": "a"}])),
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"drift": 9}}}));
        assert!(n["cam/0"].is_animated());
        for t in 0..60 {
            let a = at(&n["cam/0"], "anchor", t as f64 / 10.0);
            assert!((a[0] - 960.0).abs() <= 9.0 && (a[1] - 540.0).abs() <= 9.0);
        }
    }

    #[test]
    fn two_cameras_share_one_scene() {
        let n = expanded(
            json!({"a": {"op": "solid"}, "world": scene(json!([{"id": "a", "source": "a"}])),
            "wide": {"op": "camera2d", "inputs": {"scene": "world"}},
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 2}}}),
        );
        assert_eq!(n["wide/a"].inputs["source"], "a");
        assert_eq!(n["cam/a"].inputs["source"], "a");
    }

    #[test]
    fn lights_on_the_scene_go_with_its_layers() {
        let n = expanded(
            json!({"a": {"op": "path"}, "world": scene(json!([{"id": "a", "source": "a"}])),
            "lit": {"op": "toon", "inputs": {"source": "world"}},
            "cam": {"op": "camera2d", "inputs": {"scene": "lit"}, "params": {"zoom": 2}}}),
        );
        assert_eq!(n["cam/a"].inputs["source"], "cam/a/lit");
        assert_eq!(n["cam/a/lit"].op, "toon");
        assert_eq!(n["cam/a/lit"].inputs["source"], "a");
    }

    #[test]
    fn haze_and_blur_go_by_depth() {
        let n = expanded(json!({"a": {"op": "solid"}, "b": {"op": "solid"},
            "world": scene(json!([{"id": "far", "source": "a", "parallax": 0.2}, {"id": "near", "source": "b"}])),
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"haze": "#9fb8c8", "haze_amount": 0.5, "aperture": 10}}}));
        assert!((at(&n["cam/far/__haze"], "amount", 0.0)[0] - 0.4).abs() < 1e-9);
        assert!((at(&n["cam/far/__soft"], "radius", 0.0)[0] - 8.0).abs() < 1e-9);
        assert!(!n.contains_key("cam/near/__haze") && !n.contains_key("cam/near/__soft"));
    }

    /// What the camera draws, in order (nothing reads itself).
    fn drawn(nodes: Json) -> Vec<NodeId> {
        let (d, problems) = expand(&doc(nodes));
        assert!(problems.is_empty(), "{problems:?}");
        d.reachable_topo_order().unwrap()
    }

    #[test]
    fn a_layer_may_have_any_name() {
        // (The first four were names of the camera's own nodes.)
        for name in ["all", "empty", "on1", "on2", "__all", "__empty", "__on1", "0"] {
            let order = drawn(json!({"a": {"op": "solid"}, "b": {"op": "solid"}, "c": {"op": "solid"},
                "world": scene(json!([{"id": "back", "source": "a"}, {"id": name, "source": "b", "mode": "multiply"},
                    {"id": "front", "source": "c"}])),
                "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 2}, "timing": {"in": 1, "out": 3}}}));
            for art in ["a", "b", "c", "cam/back", "cam/front", "cam/__empty"] {
                assert!(order.iter().any(|n| n == art), "{name}: {art} is not in {order:?}");
            }
        }
    }

    #[test]
    fn layers_of_one_name_are_all_drawn() {
        let order = drawn(
            json!({"a": {"op": "solid"}, "b": {"op": "solid"}, "c": {"op": "solid"}, "d": {"op": "solid"},
            "world": scene(json!([{"id": "x", "source": "a"}, {"id": "x", "source": "b"}, {"source": "c"},
                {"id": "2", "source": "d"}])),
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 2}}}),
        );
        for art in ["a", "b", "c", "d", "cam/x", "cam/x~2", "cam/2", "cam/2~2"] {
            assert!(order.iter().any(|n| n == art), "{art} is not in {order:?}");
        }
    }

    #[test]
    fn what_lights_a_scene_may_have_any_name() {
        // (The camera's air and its blur had these names.)
        for name in ["haze", "soft"] {
            let order = drawn(json!({"a": {"op": "solid"},
                "world": scene(json!([{"id": "far", "source": "a", "parallax": 0.2}])),
                name: {"op": "relight", "inputs": {"source": "world"}, "params": {"color": "#402000", "amount": 0.5}},
                "cam": {"op": "camera2d", "inputs": {"scene": name},
                    "params": {"haze": "#9fb8c8", "aperture": 10}}}));
            for art in ["a", &format!("cam/far/{name}"), "cam/far/__haze", "cam/far/__soft"] {
                assert!(order.iter().any(|n| n == art), "{name}: {art} is not in {order:?}");
            }
        }
    }

    #[test]
    fn what_is_no_scene_is_a_problem() {
        let (d, problems) = expand(&doc(json!({"a": {"op": "solid"},
            "cam": {"op": "camera2d", "inputs": {"scene": "a"}}})));
        assert_eq!(problems.len(), 1);
        assert!(problems[0].1.contains("`a` isn't one"), "{problems:?}");
        assert_eq!(d.nodes["cam"].op, "solid");
    }
}
