//! Scenes with things stuck in them, laid out without a GPU. Where a point
//! lands is worked out here from the transforms that are drawn, on their own.

use super::*;
use crate::ops::Affine;
use serde_json::{Value as Json, json};
use std::path::Path;

/// A film of `nodes` (and `components`), 1920x1080 at 60 frames a second.
fn film(nodes: Json, components: Json) -> Document {
    let text = json!({"version": 1, "format": {"width": 1920, "height": 1080, "fps": 60, "duration": 6},
        "output": "out", "nodes": nodes, "components": components});
    Document::from_json(&text.to_string()).unwrap()
}

/// Laid out, with everything that was wrong.
fn lay(doc: &Document) -> (Flat, Vec<String>) {
    let (mut fonts, mut kept, mut diagnostics) = (crate::geom::Fonts::new(), Default::default(), Vec::new());
    let mut x = crate::expand::Expander {
        device: None,
        base_dir: Path::new("."),
        fonts: &mut fonts,
        kept: &mut kept,
        diagnostics: &mut diagnostics,
    };
    let (flat, _) = x.laid_out(doc).unwrap();
    let bad = diagnostics.iter().map(|d| format!("{}: {}", d.node, d.message));
    (flat, bad.collect())
}

fn laid(doc: &Document) -> Flat {
    let (flat, bad) = lay(doc);
    assert!(bad.is_empty(), "{bad:?}");
    flat
}

/// Where the px `p` of what the node `id` draws lands in the frame at `t`:
/// the transforms over it, by the way to the output that goes through
/// `through`.
fn lands_by(flat: &Flat, id: &str, through: &str, p: P, t: f64) -> P {
    let doc = &flat.doc;
    // From the node up.
    fn up<'a>(doc: &'a Document, at: &str, through: &str, seen: bool) -> Option<Vec<&'a NodeId>> {
        let seen = seen || at.contains(through);
        if at == doc.output && seen {
            return Some(Vec::new());
        }
        doc.nodes
            .iter()
            .filter(|(_, n)| n.inputs.values().any(|s| s == at))
            .find_map(|(r, _)| {
                let mut way = up(doc, r, through, seen)?;
                way.push(r);
                Some(way)
            })
    }
    assert!(doc.nodes.contains_key(id), "no {id} in {:?}", doc.nodes.keys());
    let way = up(doc, id, through, false).unwrap_or_else(|| panic!("no way from {id} through {through}"));
    let frame = (t * doc.format.fps).round() / doc.format.fps;
    let m = way.iter().fold(Affine::IDENTITY, |m, r| {
        let n = &doc.nodes[*r];
        let chain = flat.chains.get(*r).map_or(&[][..], |c| c);
        match (n.op.as_str(), ultrafast_graph::resolve_chain_at(chain, t, frame)) {
            ("transform", Some(l)) => m.mul(crate::ops::transform_affine(n, &doc.format, l)),
            _ => m,
        }
    });
    let (x, y) = m.apply(p[0], p[1]);
    [x, y]
}

fn lands(flat: &Flat, id: &str, p: P, t: f64) -> P {
    lands_by(flat, id, "", p, t)
}

fn far(a: P, b: P) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

use super::places::P;

/// A man whose near arm is 120 px long, standing at (0, 0); his hand's art
/// is `hand` (drawn at rest, its palm at (40, -200)).
fn man() -> Json {
    json!({"op": "rig", "items": [
        {"id": "torso", "source": "body", "pivot": [0, -120]},
        {"id": "head", "parent": "torso", "source": "body", "pivot": [0, -260]},
        {"id": "arm_near", "parent": "torso", "source": "arm", "pivot": [40, -320]},
        {"id": "fore_near", "parent": "arm_near", "source": "arm", "pivot": [40, -260]},
        {"id": "hand_near", "parent": "fore_near", "source": "hand", "pivot": [40, -200], "tip": [40, -190]}]})
}

fn art() -> Json {
    json!({"op": "path", "params": {"d": "M-10 -10L10 -10L10 10L-10 10Z", "fill": "#804020"}})
}

fn with(mut a: Json, more: Json) -> Json {
    let a_map = a.as_object_mut().unwrap();
    for (k, v) in more.as_object().unwrap() {
        a_map.insert(k.clone(), v.clone());
    }
    a
}

/// A man at (700, 900) waving, a cup on a nearer layer, a camera that zooms,
/// pans and rolls over both.
fn scene(holds: Json, more: Json) -> Json {
    with(
        json!({
            "body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": man(),
            "stood": {"op": "transform", "inputs": {"source": "man"}, "params": {
                "anchor": [0, 0], "position": {"keys": [[0, [700, 900]], [6, [1100, 880]]]}, "scale": 1.2}},
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {
                "anchor": [0, 0], "position": [1300, 800], "rotation": 10}},
            "world": {"op": "scene2d", "items": [
                {"id": "mid", "source": "stood"}, {"id": "near", "source": "cup_at", "parallax": 1.3}]},
            "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {
                "look": {"keys": [[0, [960, 540]], [6, [1200, 640]]]}, "zoom": {"keys": [[0, 1], [6, 2.2]]},
                "roll": {"keys": [[0, 0], [6, 9]]}}},
            "holds": holds,
        }),
        more,
    )
}

fn snap(items: Json) -> Json {
    json!({"op": "snap", "items": items})
}

/// The palm, where it is drawn: the tip of the hand's bone.
fn palm(flat: &Flat, t: f64) -> P {
    lands(flat, "hand", [40.0, -190.0], t)
}

#[test]
fn a_cup_stays_in_a_hand_through_camera_and_depth() {
    let held = snap(json!([{"what": "cup_at", "at": [0, -8], "to": "man.hand_near"}]));
    let nodes = scene(held, json!({}));
    let nodes = with(
        nodes,
        json!({"man": with(man(), json!({"params": {"turn_arm_near": {"keys": [[0, -40], [2, 60], [6, -30]]}}}))}),
    );
    let flat = laid(&film(nodes, json!({})));
    for k in 0..360 {
        let t = k as f64 / 60.0;
        assert!(
            far(lands(&flat, "cup", [0.0, -8.0], t), palm(&flat, t)) < 1e-6,
            "at {t}"
        );
    }
    // It keeps its own turn, and is not drawn larger by its nearer layer.
    let side = |t: f64| far(lands(&flat, "cup", [0.0, 0.0], t), lands(&flat, "cup", [10.0, 0.0], t));
    let zoom = |t: f64| 2.2f64.powf(t / 6.0);
    for t in [0.0, 3.0, 5.0] {
        assert!((side(t) / (10.0 * zoom(t)) - 1.0).abs() < 1e-6, "{} at {t}", side(t));
    }
}

#[test]
fn a_hand_reaches_a_cup_on_another_layer() {
    let held = snap(json!([{"what": "man.hand_near", "to": "cup_at", "to_at": [0, -8], "from": 1, "until": 4}]));
    let nodes = with(
        scene(held, json!({})),
        json!({"cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [820, 620]], [6, [1130, 600]]]}}}}),
    );
    let flat = laid(&film(nodes, json!({})));
    let miss = |t: f64| far(lands(&flat, "cup", [0.0, -8.0], t), palm(&flat, t));
    for k in 60..240 {
        let t = k as f64 / 60.0;
        assert!(miss(t) < 1e-6, "{} at {t}", miss(t));
    }
    assert!(miss(0.5) > 20.0 && miss(5.0) > 20.0);
    // It gets there over 0.3 s and lets go as slowly.
    for k in 0..359 {
        let (a, b) = (k as f64 / 60.0, (k + 1) as f64 / 60.0);
        assert!(far(palm(&flat, a), palm(&flat, b)) < 40.0, "at {a}");
    }
}

/// Once picked up a thing keeps its size, and puts up with the figure that
/// holds it being drawn larger.
#[test]
fn nothing_jumps_in_size_when_it_is_taken() {
    let held = snap(json!([
        {"what": "cup_at", "to": "man.hand_near", "from": 1, "until": 3, "before": 0.5},
        {"what": "cup_at", "to": "other.hand_near", "from": 3, "until": 5},
        {"what": "cup_at", "to": [400, 300], "from": 5.5, "before": 0.3}]));
    let nodes = with(
        scene(held, json!({})),
        json!({
            "man": with(man(), json!({"params": {"turn_arm_near": {"keys": [[0, -40], [2, 60], [6, -30]]}}})),
            "other": man(),
            "other_at": {"op": "transform", "inputs": {"source": "other"}, "params": {
                "anchor": [0, 0], "position": [1500, 950], "scale": {"keys": [[0, 0.6], [6, 0.3]]}}},
            "world": {"op": "scene2d", "items": [
                {"id": "far", "source": "other_at", "parallax": 0.6},
                {"id": "mid", "source": "stood"}, {"id": "near", "source": "cup_at", "parallax": 1.3}]}}),
    );
    let flat = laid(&film(nodes, json!({})));
    let side = |t: f64| far(lands(&flat, "cup", [0.0, 0.0], t), lands(&flat, "cup", [10.0, 0.0], t));
    let mut was = side(0.0);
    for k in 1..360 {
        let t = k as f64 / 60.0;
        let is = side(t);
        assert!((is / was - 1.0).abs() < 0.02, "{was} to {is} at {t}");
        was = is;
    }
    // In the second hand it shrinks as that figure does, on its far layer.
    let zoom = |t: f64| 2.2f64.powf(t / 6.0 * 0.6);
    let figure = |t: f64| 0.6 - 0.05 * t;
    let grown = side(4.5) / side(3.5);
    assert!((grown / (zoom(4.5) / zoom(3.5) * figure(4.5) / figure(3.5)) - 1.0).abs() < 1e-6);
    // Let go, it stays where it was left.
    let (a, b) = (
        lands(&flat, "cup", [0.0, 0.0], 5.0),
        lands(&flat, "hand", [40.0, -190.0], 5.0),
    );
    assert!(far(a, b) > 1.0);
}

/// Two cameras on one scene, one after the other: each sees the cup in the
/// hand, though both stand at different depths.
#[test]
fn each_camera_sees_it_held() {
    let held = snap(json!([{"what": "cup_at", "to": "man.hand_near", "from": 0.5, "until": 5}]));
    let nodes = with(
        scene(held, json!({})),
        json!({
            "wide": {"op": "camera2d", "inputs": {"scene": "world"}, "timing": {"out": 3}, "params": {
                "look": {"keys": [[0, [960, 540]], [6, [1200, 640]]]}, "zoom": {"keys": [[0, 1], [6, 2.2]]}}},
            "close": {"op": "camera2d", "inputs": {"scene": "world"}, "timing": {"in": 3}, "params": {
                "look": [900, 700], "zoom": {"keys": [[3, 3], [6, 2]]}, "roll": 4}},
            "out": {"op": "over", "inputs": ["wide", "close"]}}),
    );
    let flat = laid(&film(nodes, json!({})));
    for k in 30..300 {
        let t = k as f64 / 60.0;
        let by = if t < 3.0 { "wide/" } else { "close/" };
        let cup = lands_by(&flat, "cup", by, [0.0, 0.0], t);
        let palm = lands_by(&flat, "hand", by, [40.0, -190.0], t);
        assert!(far(cup, palm) < 1e-6, "{cup:?} {palm:?} at {t}");
    }
    // Let go, it stays where it was in the world, at the depth of the hand
    // (that is on the layer the man walks on), while he walks on.
    let was = lands_by(&flat, "hand", "close/", [40.0, -190.0], 5.0);
    let layer = |t: f64| crate::ops::transform_affine(&flat.doc.nodes["close/mid"], &flat.doc.format, t);
    let world = layer(5.0).inverse().unwrap().apply(was[0], was[1]);
    for k in 300..360 {
        let t = k as f64 / 60.0;
        let (x, y) = layer(t).apply(world.0, world.1);
        let cup = lands_by(&flat, "cup", "close/", [0.0, 0.0], t);
        assert!(far(cup, [x, y]) < 1e-6, "{cup:?} {x} {y} at {t}");
        assert!(t < 5.2 || far(cup, lands_by(&flat, "hand", "close/", [40.0, -190.0], t)) > 5.0);
    }
}

/// Points that are a param: a light, a shadow's foot, a glow's middle.
#[test]
fn params_take_the_place_of_points() {
    let lit = json!({
        "lamp": {"op": "lantern"},
        "lamp_at": {"op": "transform", "inputs": {"source": "lamp"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [300, 400]], [6, [900, 500]]]}, "rotation": {"keys": [[0, 0], [6, 90]]}}},
        "glow": {"op": "shape", "params": {"center": "lamp_at.flame", "size": [80, 80]}},
        "wash": {"op": "gradient", "params": {"center": [10, 20]}},
        "world": {"op": "scene2d", "items": [
            {"id": "far", "source": "lamp_at", "parallax": 0.5}, {"id": "near", "source": "glow"}, {"id": "w", "source": "wash"}]},
        "list": snap(json!([{"what": "wash.center", "to": "lamp_at.flame", "from": 2, "until": 4, "before": 1, "after": 1}]))});
    let nodes = with(scene(snap(json!([])), json!({})), lit);
    let lamp = json!({"lantern": {"output": "wick", "nodes": {"wick": art()}, "points": {"flame": [0, -30]}}});
    let flat = laid(&film(nodes, lamp));
    let at = |id: &str, t: f64| {
        let v = flat.doc.nodes[id].params["center"].eval(t).unwrap();
        lands(&flat, id, [v[0], v[1]], t)
    };
    let flame = |t: f64| lands(&flat, "lamp/wick", [0.0, -30.0], t);
    for k in 0..360 {
        let t = k as f64 / 60.0;
        assert!(far(at("glow", t), flame(t)) < 1e-6, "at {t}");
    }
    // In its window only; before, it is where it was told to be.
    let told = |t: f64| lands(&flat, "wash", [10.0, 20.0], t);
    assert!(far(at("wash", 0.9), told(0.9)) < 1e-6 && far(at("wash", 5.1), told(5.1)) < 1e-6);
    for t in [2.0, 3.0, 3.9] {
        assert!(far(at("wash", t), flame(t)) < 1e-6, "at {t}");
    }
    let mid = |t: f64| far(at("wash", t), flame(t)) / far(told(t), flame(t));
    assert!((mid(1.5) - 0.5).abs() < 1e-6, "{}", mid(1.5));
    assert!((0.2..0.8).contains(&mid(4.5)), "{}", mid(4.5));
}

/// A camera keeps its eye on a hoof, whatever layer that is on.
#[test]
fn a_camera_looks_at_a_point() {
    for depth in [1.0, 0.4, 1.5] {
        let held = snap(json!([{"what": "out.look", "to": "man.hand_near"}]));
        let nodes = with(
            scene(held, json!({})),
            json!({"world": {"op": "scene2d", "items": [
                {"id": "near", "source": "cup_at", "parallax": 1.3}, {"id": "mid", "source": "stood", "parallax": depth}]}}),
        );
        let flat = laid(&film(nodes, json!({})));
        for t in [0.0, 1.7, 4.0] {
            assert!(far(palm(&flat, t), [960.0, 540.0]) < 1e-6, "{depth} at {t}");
        }
    }
    // The same, named where the point goes.
    let nodes = with(
        scene(snap(json!([])), json!({})),
        json!({"out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": "man#hand_near", "zoom": 2}}}),
    );
    let flat = laid(&film(nodes, json!({})));
    assert!(far(palm(&flat, 2.0), [960.0, 540.0]) < 1e-6);
}
