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
        inspect: false,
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
        // (Where it was just before that.)
        assert!(far(cup, [x, y]) < 1e-3, "{cup:?} {x} {y} at {t}");
        assert!(t < 5.2 || far(cup, lands_by(&flat, "hand", "close/", [40.0, -190.0], t)) > 5.0);
    }
}

/// A thing that is taken before its shot comes on has the size it has for the
/// camera that would have been on, wherever the cut is.
#[test]
fn where_the_cut_is_changes_nothing() {
    let drawn = |cut: f64, listed: [&str; 2]| {
        let held = snap(json!([{"what": "cup_at", "to": "man.hand_near", "from": 0.5, "until": 1.5}]));
        let nodes = with(
            scene(held, json!({})),
            json!({
                "wide": {"op": "camera2d", "inputs": {"scene": "world"}, "timing": {"out": 2}, "params": {"zoom": 1.2}},
                "close": {"op": "camera2d", "inputs": {"scene": "world"}, "timing": {"in": 2}, "params": {"zoom": 2, "look": [900, 700]}},
                // (The one that is listed first is found first.)
                "shot": {"op": "over", "inputs": listed},
                "paper": {"op": "solid", "params": {"color": "#202020"}},
                "out": {"op": "over", "inputs": {"fg": "shot", "bg": "paper"}, "timing": {"in": cut, "out": 6}}}),
        );
        let flat = laid(&film(nodes, json!({})));
        [[0.0, 0.0], [10.0, 0.0]].map(|p| lands_by(&flat, "cup", "close/", p, 4.0))
    };
    for listed in [["wide", "close"], ["close", "wide"]] {
        let (on, off) = (drawn(0.2, listed), drawn(3.0, listed));
        for k in 0..2 {
            assert!(far(on[k], off[k]) < 1e-9, "{listed:?}: {on:?} {off:?}");
        }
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

/// What is asked for while the film is laid out (an effect counts its numbers
/// at 0 s) is not taken for what it is then.
#[test]
fn an_effect_is_on_its_point_from_the_first_frame() {
    let nodes = json!({
        "house": art(),
        "house_at": {"op": "transform", "inputs": {"source": "house"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [400, 700]], [6, [1000, 730]]]}}},
        "smoke": {"op": "smoke", "params": {"position": "house_at"}},
        "out": {"op": "over", "inputs": ["house_at", "smoke"]}});
    assert_eq!(said(nodes.clone(), json!({})), Vec::<String>::new());
    let flat = laid(&film(nodes, json!({})));
    let rises = |t: f64| {
        let u = |k: &str| flat.doc.nodes["smoke"].params[k].eval(t).unwrap()[0];
        [u("u0"), u("u1")]
    };
    for t in [0.0, 1.0, 0.0, 5.9] {
        let foot = lands(&flat, "house", [0.0, 0.0], t);
        assert!(far(rises(t), foot) < 1e-6, "at {t}: {:?} {foot:?}", rises(t));
    }
}

/// A point that is read once moves all of what it is on.
#[test]
fn what_is_read_once_is_moved_whole() {
    let nodes = json!({
        "tree": art(),
        "tree_at": {"op": "transform", "inputs": {"source": "tree"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [400, 700]], [6, [1000, 730]]]}}},
        "bolt": {"op": "lightning", "params": {"start": [900, 0], "end": [960, 700], "at": 1}},
        "out": {"op": "over", "inputs": ["tree_at", "bolt"]},
        "holds": snap(json!([{"what": "bolt.end", "to": "tree_at"}]))});
    let flat = laid(&film(nodes.clone(), json!({})));
    assert_eq!(said(nodes, json!({})), Vec::<String>::new());
    let bolt = flat.doc.nodes["bolt/__held"].inputs["source"].clone();
    for t in [1.0, 1.6] {
        let top = lands(&flat, "tree", [0.0, 0.0], t);
        assert!(far(lands(&flat, &bolt, [960.0, 700.0], t), top) < 1e-6, "at {t}");
    }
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

/// In shots, each with its own clock, a list written once holds in all that
/// show its things.
#[test]
fn lists_hold_in_shots() {
    let held = snap(json!([
        {"what": "cup_at", "to": "man.hand_near", "from": 1, "until": 4},
        {"what": "cup_at", "to": [1500, 700], "from": 4}]));
    let nodes = with(
        scene(held, json!({})),
        json!({
            "wide": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 1.1}},
            "close": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": [900, 700], "zoom": 3}},
            "out": {"op": "sequence", "items": [
                {"id": "a", "source": "wide", "duration": 2},
                {"id": "b", "source": "close", "duration": 2, "from": 2},
                {"id": "c", "source": "wide", "duration": 2, "from": 3.5, "speed": 0.5}]}}),
    );
    let flat = laid(&film(nodes, json!({})));
    let miss = |shot: &str, t: f64| {
        let cup = lands(&flat, &format!("out/{shot}/cup"), [0.0, 0.0], t);
        far(cup, lands(&flat, &format!("out/{shot}/hand"), [40.0, -190.0], t))
    };
    assert!(miss("a", 0.9) > 5.0 && miss("a", 1.0) < 1e-6 && miss("a", 1.9) < 1e-6);
    assert!(miss("b", 2.0) < 1e-6 && miss("b", 3.9) < 1e-6);
    // Its clock goes at half speed from 3.5: at 5.0 it reads 4.
    assert!(miss("c", 4.0) < 1e-6 && miss("c", 4.98) < 1e-6);
    let put = |t: f64| lands(&flat, "out/c/cup_at", [1500.0, 700.0], t);
    let near = crate::ops::transform_affine(&flat.doc.nodes["out/c/wide/near"], &flat.doc.format, 0.0);
    let (x, y) = near.apply(1500.0, 700.0);
    let cup = lands(&flat, "out/c/cup", [0.0, 0.0], 5.1);
    assert!(far(cup, [x, y]) < 1e-6, "{cup:?} {x} {y} {:?}", put(5.1));
}

/// A part with things stuck in it, used twice; and a part told what to reach
/// for by a name around it.
#[test]
fn parts_hold_in_themselves_and_reach_for_what_they_are_told() {
    let waiter = json!({"output": "all", "params": {"swing": 0}, "points": {"cup": {"on": "cup_at", "at": [0, -8]}},
        "nodes": {
            "body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": with(man(), json!({"params": {"turn_arm_near": "$swing"}})),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [0, 0]}},
            "all": {"op": "over", "inputs": ["man", "cup_at"]},
            "holds": snap(json!([{"what": "cup_at", "at": [0, -8], "to": "man.hand_near"}]))}});
    let guest = json!({"output": "man", "params": {"reach": [0, 0]}, "nodes": {
        "body": art(), "arm": art(), "hand": art(),
        "man": with(man(), json!({"params": {"reach_arm_near": "$reach"}}))}});
    let nodes = json!({
        "left": {"op": "waiter", "params": {"swing": {"keys": [[0, -50], [6, 30]]}}},
        "left_at": {"op": "transform", "inputs": {"source": "left"}, "params": {"anchor": [0, 0], "position": [500, 900]}},
        "right": {"op": "waiter", "params": {"swing": 80}},
        "right_at": {"op": "transform", "inputs": {"source": "right"}, "params": {
            "anchor": [0, 0], "position": [1300, 900], "scale": [-1, 1]}},
        "guest": {"op": "guest", "params": {"reach": "left.cup"}},
        "guest_at": {"op": "transform", "inputs": {"source": "guest"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [520, 960]], [6, [540, 960]]]}, "scale": [0.9, 0.9]}},
        "out": {"op": "over", "inputs": ["left_at", "right_at", "guest_at"]}});
    let flat = laid(&film(nodes, json!({"waiter": waiter, "guest": guest})));
    for t in [0.0, 2.5, 5.9] {
        for side in ["left", "right"] {
            let cup = lands(&flat, &format!("{side}/cup"), [0.0, -8.0], t);
            let palm = lands(&flat, &format!("{side}/hand"), [40.0, -190.0], t);
            assert!(far(cup, palm) < 1e-6, "{side} at {t}: {cup:?} {palm:?}");
        }
        let (cup, wrist) = (
            lands(&flat, "left/cup", [0.0, -8.0], t),
            lands(&flat, "guest/hand", [40.0, -200.0], t),
        );
        assert!(far(cup, wrist) < 1e-6, "at {t}: {cup:?} {wrist:?}");
    }
}

/// A hand slides along a rope; both hands hold one; a spear turns with the
/// hand that holds it, mirrored with a figure that faces left.
#[test]
fn lines_turns_and_mirrors() {
    let rope = json!({"output": "line", "nodes": {"line": art()}, "points": {
        "line": {"at": [0, 0], "along": "M0 -400 L0 0 L60 100"}, "end": {"at": [60, 100], "angle": 90}}});
    let spear = json!({"output": "shaft", "nodes": {"shaft": art()}, "points": {"grip": {"at": [0, 0], "angle": 0}}});
    let nodes = json!({
        "body": art(), "arm": art(), "hand": art(),
        "man": with(man(), json!({"params": {"position": [700, 900], "flip": true, "turn_hand_near": 35,
            "turn_arm_near": {"keys": [[0, -20], [6, 70]]}}})),
        "rope": {"op": "rope"},
        "rope_at": {"op": "transform", "inputs": {"source": "rope"}, "params": {
            "anchor": [0, 0], "position": [630, 640], "rotation": {"keys": [[0, -4], [6, 4]]}}},
        "spear": {"op": "spear"},
        "out": {"op": "over", "inputs": ["rope_at", "man", "spear"]},
        "holds": snap(json!([
            {"what": "man.hand_near", "to": "rope_at.line", "along": {"keys": [[0, 0.7], [6, 0.8]]}, "until": 3},
            {"what": "spear.grip", "to": "man.hand_near", "from": 3, "turn": 10}]))});
    let flat = laid(&film(nodes, json!({"rope": rope, "spear": spear})));
    for k in 0..180 {
        let t = k as f64 / 60.0;
        // Up to 0.75 along: in the first stretch, 400 of 516.6 px long.
        let f = 0.7 + 0.1 * t / 6.0;
        let y = f * (400.0 + 60f64.hypot(100.0)) - 400.0;
        let (held, palm) = (lands(&flat, "rope/line", [0.0, y], t), palm(&flat, t));
        assert!(far(held, palm) < 1e-6, "at {t}: {held:?} {palm:?}");
    }
    for k in 180..360 {
        let t = k as f64 / 60.0;
        let (grip, palm) = (lands(&flat, "spear/shaft", [0.0, 0.0], t), palm(&flat, t));
        assert!(far(grip, palm) < 1e-6, "at {t}");
        // The way the hand points, 10 degrees on as it is drawn on it.
        let hand = |p: P| lands(&flat, "hand", p, t);
        let (a, b) = (hand([40.0, -200.0]), hand([40.0, -190.0]));
        let way = (b[1] - a[1]).atan2(b[0] - a[0]);
        let tip = lands(&flat, "spear/shaft", [100.0, 0.0], t);
        let is = (tip[1] - grip[1]).atan2(tip[0] - grip[0]);
        // (Mirrored, it turns the other way round.)
        let off = (is - way).to_degrees().rem_euclid(360.0);
        assert!((off - 350.0).abs() < 1e-6, "{off} at {t}");
        assert!((far(tip, grip) - 100.0).abs() < 1e-6);
    }
}

/// Wrong names say so, and what is nearest to them.
#[test]
fn wrong_lines_say_so() {
    let cup = json!({"cup": {"output": "c", "nodes": {"c": art()}, "points": {"handle": [12, 0], "lip": [0, -20]}}});
    for (line, why) in [
        (
            json!({"what": "cup.handel", "to": "man.hand_near"}),
            "no point `handel` (did you mean `handle`?)",
        ),
        (
            json!({"what": "cup.handle", "to": "man.hand_neer"}),
            "no bone `hand_neer` (did you mean `hand_near`?)",
        ),
        (
            json!({"what": "cub", "to": "man"}),
            "there is no `cub` (did you mean `cup`?)",
        ),
        (json!({"what": "cup", "to": "nobody"}), "there is no `nobody`"),
        (json!({"what": "cup", "to": "hidden"}), "`hidden` is not in the picture"),
        (json!({"what": "cup", "to": "cup.lip"}), "can't be stuck to itself"),
        (json!({"what": "cup"}), "`to`: say what it is stuck to"),
        (json!({"what": "cup", "to": "body"}), ""),
        (
            json!({"what": "cup", "to": "body.middle"}),
            "`body` is a `path`: it has no `middle`",
        ),
        (json!({"what": "sound", "to": "man"}), "that can't be stuck"),
    ] {
        let nodes = json!({
            "body": art(), "arm": art(), "hand": art(), "man": man(), "cup": {"op": "cup"}, "hidden": art(),
            "sound": {"op": "audio", "params": {"src": "none.wav"}},
            "out": {"op": "over", "inputs": ["man", "cup", "body"]},
            "holds": snap(json!([line]))});
        let (_, bad) = lay(&film(nodes, cup.clone()));
        match why {
            "" => assert!(bad.is_empty(), "{line}: {bad:?}"),
            why => assert!(bad.len() == 1 && bad[0].contains(why), "{line}: {bad:?}"),
        }
    }
}

/// What waits for itself stops, is named, and the rest goes on.
#[test]
fn a_ring_is_named_and_stops() {
    let nodes = with(
        scene(
            snap(json!([
                {"what": "cup_at", "to": "man.hand_near"},
                {"what": "man.hand_near", "to": "cup_at"}])),
            json!({}),
        ),
        json!({}),
    );
    let flat = laid(&film(nodes, json!({})));
    let cup = lands(&flat, "cup", [0.0, 0.0], 1.0);
    assert!(cup[0].is_finite() && cup[1].is_finite());
}

/// Each of two hands holds its own thing: one arm's reach doesn't wait for
/// what the other holds.
#[test]
fn one_hand_takes_from_the_other() {
    let two = json!({"op": "rig", "items": [
        {"id": "torso", "source": "body", "pivot": [0, -120]},
        {"id": "arm_near", "parent": "torso", "source": "arm", "pivot": [40, -320]},
        {"id": "fore_near", "parent": "arm_near", "source": "arm", "pivot": [40, -260]},
        {"id": "hand_near", "parent": "fore_near", "source": "hand", "pivot": [40, -200], "tip": [40, -190]},
        {"id": "arm_far", "parent": "torso", "source": "arm", "pivot": [-40, -320]},
        {"id": "fore_far", "parent": "arm_far", "source": "arm", "pivot": [-40, -260]},
        {"id": "hand_far", "parent": "fore_far", "source": "hand2", "pivot": [-40, -200], "tip": [-40, -190]}],
        "params": {"position": [900, 900], "turn_arm_near": {"keys": [[0, 30], [6, 45]]}, "turn_fore_near": 30}});
    let nodes = json!({
        "body": art(), "arm": art(), "hand": art(), "hand2": art(), "cup": art(), "man": two,
        "out": {"op": "over", "inputs": ["man", "cup"]},
        "holds": snap(json!([
            {"what": "cup", "at": [0, 10], "to": "man.hand_near", "until": 3},
            {"what": "cup", "at": [0, -10], "to": "man.hand_far", "from": 3},
            {"what": "man.hand_far", "to": "cup", "to_at": [0, -10], "from": 2, "until": 3, "before": 0.5}]))});
    let flat = laid(&film(nodes, json!({})));
    let (near, other) = (
        |t: f64| lands(&flat, "hand", [40.0, -190.0], t),
        |t: f64| lands(&flat, "hand2", [-40.0, -190.0], t),
    );
    for k in 0..360 {
        let t = k as f64 / 60.0;
        let cup = |p: P| lands(&flat, "cup", p, t);
        if t < 3.0 - 1e-9 {
            assert!(far(cup([0.0, 10.0]), near(t)) < 1e-6, "at {t}");
        }
        if t >= 2.0 {
            let d = far(cup([0.0, -10.0]), other(t));
            assert!(d < 1e-6, "{d} at {t}");
        }
    }
}

fn said(nodes: Json, components: Json) -> Vec<String> {
    let found = misses(&film(nodes, components), Path::new("."));
    found.iter().map(|p| format!("{}: {}", p.node, p.message)).collect()
}

fn touch(items: Json) -> Json {
    json!({"op": "touch", "items": items})
}

/// One message, with all of `parts` in it.
fn one(said: &[String], parts: &[&str]) {
    assert!(said.len() == 1 && parts.iter().all(|p| said[0].contains(p)), "{said:?}");
}

#[test]
fn a_miss_is_named_with_its_px_and_times() {
    // The cup is 30 px off the palm from 2 to 3 s, in the frame 2 times that.
    let nodes = json!({
        "body": art(), "arm": art(), "hand": art(), "cup": art(),
        "man": with(man(), json!({"params": {"position": [700, 900]}})),
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [740, 710], "hold"], [2, [770, 710], "hold"], [3, [740, 710]]]}}},
        "world": {"op": "scene2d", "items": [{"source": "man"}, {"source": "cup_at"}]},
        "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": [740, 710], "zoom": 2}},
        "meets": touch(json!([{"what": "man.hand_near", "to": "cup_at"}]))});
    let found = said(nodes.clone(), json!({}));
    one(
        &found,
        &[
            "meets#0",
            "`man.hand_near` misses `cup_at` by up to 60 px from 2.0 to 3.0 s",
        ],
    );
    // Told that is near enough, or not to look then, it is silent.
    let list = |line: Json| {
        let nodes = with(nodes.clone(), json!({"meets": touch(json!([line]))}));
        said(nodes, json!({}))
    };
    for quiet in [
        json!({"what": "man.hand_near", "to": "cup_at", "within": 61}),
        json!({"what": "man.hand_near", "to": "cup_at", "until": 2}),
        json!({"what": "man.hand_near", "to": "cup_at", "from": 3}),
    ] {
        assert_eq!(list(quiet.clone()), Vec::<String>::new(), "{quiet}");
    }
    // A line that never counts says so.
    one(
        &list(json!({"what": "man.hand_near", "to": "cup_at", "from": 8})),
        &["never seen at once"],
    );
    one(
        &list(json!({"what": "man.hand_neer", "to": "cup_at"})),
        &["did you mean `hand_near`?"],
    );
    // A film without lists has nothing to say.
    assert!(said(with(nodes, json!({"meets": art()})), json!({})).is_empty());
}

/// What nobody sees doesn't count: before it fades in, in a closed window,
/// off the frame.
#[test]
fn only_what_is_seen_counts() {
    let nodes = |over: Json| {
        with(
            json!({
                "cup": art(), "table": art(),
                "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {
                    "anchor": [0, 0], "position": {"keys": [[0, [300, 300]], [2, [900, 700]]]}}},
                "shown": {"op": "opacity", "inputs": {"source": "cup_at"}, "params": {
                    "opacity": {"keys": [[0, 0, "hold"], [2, 1]]}}},
                "table_at": {"op": "transform", "inputs": {"source": "table"}, "params": {
                    "anchor": [0, 0], "position": [900, 700]}},
                "out": {"op": "over", "inputs": ["table_at", "shown"]},
                "meets": touch(json!([{"what": "cup_at", "to": "table_at"}]))}),
            over,
        )
    };
    assert_eq!(said(nodes(json!({})), json!({})), Vec::<String>::new());
    let opaque = json!({"shown": {"op": "opacity", "inputs": {"source": "cup_at"}, "params": {"opacity": 1}}});
    one(&said(nodes(opaque), json!({})), &["from 0.0 to 2.0 s"]);
    let timed = json!({"shown": {"op": "opacity", "inputs": {"source": "cup_at"}, "timing": {"in": 2}},
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "timing": {"in": 2}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [300, 300]], [2, [900, 700]]]}}}});
    assert_eq!(said(nodes(timed), json!({})), Vec::<String>::new());
    let gone = json!({"shown": {"op": "opacity", "inputs": {"source": "cup_at"}},
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [3000, 700]}},
        "table_at": {"op": "transform", "inputs": {"source": "table"}, "params": {"anchor": [0, 0], "position": [4000, 700]}}});
    one(&said(nodes(gone), json!({})), &["never seen at once"]);
}

#[test]
fn an_arm_that_is_too_short_says_by_how_much() {
    // Its cup is 60 px past where a 130 px arm ends, from 3 s on.
    let nodes = |list: Json, reach: Json| {
        json!({
            "body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": with(man(), json!({"params": with(json!({"position": [700, 900], "lean": 0}), reach)})),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {
                "anchor": [0, 0], "position": {"keys": [[0, [840, 580], "hold"], [3, [930, 580]]]}}},
            "out": {"op": "over", "inputs": ["man", "cup_at"]},
            "holds": list})
    };
    let held = snap(json!([{"what": "man.hand_near", "to": "cup_at"}]));
    let found = said(nodes(held.clone(), json!({})), json!({}));
    one(
        &found,
        &[
            "holds#0: `man.hand_near` can't reach `cup_at`: 6",
            " px short from 3.0 to 6.0 s",
        ],
    );
    // Its body leans to it, unless it is told not to.
    let leans = |list: Json, reach: Json| {
        let mut n = nodes(list, reach);
        n["man"]["params"].as_object_mut().unwrap().remove("lean");
        said(n, json!({}))
    };
    assert_eq!(leans(held.clone(), json!({})), Vec::<String>::new());
    // Out of reach of that too, it says by how much.
    let mut far_off = nodes(held, json!({}));
    far_off["man"]["params"].as_object_mut().unwrap().remove("lean");
    far_off["cup_at"]["params"]["position"] = json!({"keys": [[0, [840, 580], "hold"], [3, [1400, 580]]]});
    one(
        &said(far_off, json!({})),
        &["`man.hand_near` can't reach `cup_at`: ", " px short from 3.0 to 6.0 s"],
    );
    // Told by its own param: the same.
    let told = json!({"reach_arm_near": {"keys": [[0, [840, 580], "hold"], [3, [930, 580]]]}});
    let found = said(nodes(snap(json!([])), told), json!({}));
    one(
        &found,
        &[
            "man: `arm_near` can't reach as far as it is told: 7",
            " px short from 3.0 to 6.0 s",
        ],
    );
    let near = json!({"reach_arm_near": {"keys": [[0, [840, 580], "hold"], [3, [820, 600]]]}});
    assert_eq!(said(nodes(snap(json!([])), near), json!({})), Vec::<String>::new());
}

#[test]
fn jumps_and_things_left_in_the_air_are_named() {
    let nodes = |items: Json| {
        json!({
            "body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": with(man(), json!({"params": {"position": [700, 900], "turn_arm_near": {"keys": [[0, 0], [3, 0], [6, -80]]}}})),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [820, 800]}},
            "out": {"op": "over", "inputs": ["man", "cup_at"]},
            "holds": snap(items)})
    };
    // Taken from 120 px away, at once.
    let found = said(
        nodes(json!([{"what": "cup_at", "to": "man.hand_near", "from": 2}])),
        json!({}),
    );
    one(
        &found,
        &[
            "`cup_at` jumps 120 px as it is taken to `man.hand_near` at 2.0 s",
            "`before`",
        ],
    );
    let slow = json!([{"what": "cup_at", "to": "man.hand_near", "from": 2, "before": 0.5}]);
    assert_eq!(said(nodes(slow), json!({})), Vec::<String>::new());
    // Let go as the arm moves on.
    let found = said(
        nodes(json!([{"what": "cup_at", "to": "man.hand_near", "from": 2, "before": 0.5, "until": 3.5}])),
        json!({}),
    );
    one(
        &found,
        &["`cup_at` is held by nothing after 3.5 s and stays in the air as `man.hand_near` goes on"],
    );
    for fine in [
        json!([{"what": "cup_at", "to": "man.hand_near", "from": 2, "before": 0.5, "until": 3.5, "then": "stay"}]),
        json!([{"what": "cup_at", "to": "man.hand_near", "from": 2, "before": 0.5, "until": 3.5},
            {"what": "cup_at", "to": [740, 730], "from": 3.7, "before": 0.2}]),
        // (Nothing moves on: it is as good as held.)
        json!([{"what": "cup_at", "to": "man.hand_near", "from": 1, "before": 0.5, "until": 2.9, "then": "back", "after": 0.5}]),
    ] {
        assert_eq!(said(nodes(fine.clone()), json!({})), Vec::<String>::new(), "{fine}");
    }
}

#[test]
fn rings_and_two_cameras_are_named() {
    let found = said(
        scene(
            snap(json!([
                {"what": "cup_at", "to": "man.hand_near"},
                {"what": "man.hand_near", "to": "cup_at"}])),
            json!({}),
        ),
        json!({}),
    );
    assert!(
        found
            .iter()
            .any(|s| s.contains("`cup_at` and `man.hand_near` wait for each other")),
        "{found:?}"
    );
    // Two cameras at once, the cup on a nearer layer than the hand.
    let nodes = with(
        scene(snap(json!([{"what": "cup_at", "to": "man.hand_near"}])), json!({})),
        json!({
            "wide": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 1.2}},
            "close": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 3}},
            "inset": {"op": "crop", "inputs": {"source": "close"}, "params": {"center": [300, 300], "size": [300, 300]}},
            "out": {"op": "over", "inputs": ["wide", "inset"]}}),
    );
    let found = said(nodes, json!({}));
    assert!(
        found.iter().any(|s| s.contains("two cameras show `cup_at` at once")),
        "{found:?}"
    );
}

/// The scenes that hold exactly have nothing to say.
#[test]
fn what_holds_is_silent() {
    let held = snap(json!([
        {"what": "cup_at", "at": [0, -8], "to": "man.hand_near", "from": 1, "until": 4, "before": 0.6, "then": "stay"},
        {"what": "out.look", "to": "man", "from": 4, "before": 1}]));
    let nodes = scene(
        held,
        json!({"man": with(man(), json!({"params": {
        "breathe": 1, "turn_arm_near": {"keys": [[0, -20], [3, 60], [6, -30]]}}}))}),
    );
    assert_eq!(said(nodes, json!({})), Vec::<String>::new());
}

/// A person drawn around the ground it stands on: what it does with things.
fn person(position: Json, acts: Json) -> Json {
    let mut items = json!([
        {"id": "hips", "pivot": [0, -200]},
        {"id": "thigh_far", "parent": "hips", "pivot": [0, -200], "leg": "far", "source": "dot"},
        {"id": "shin_far", "parent": "thigh_far", "pivot": [0, -100], "tip": [0, 0], "source": "dot"},
        {"id": "thigh_near", "parent": "hips", "pivot": [0, -200], "leg": "near", "source": "dot"},
        {"id": "shin_near", "parent": "thigh_near", "pivot": [0, -100], "tip": [0, 0], "source": "dot"},
        {"id": "torso", "parent": "hips", "pivot": [0, -200], "source": "dot"},
        {"id": "arm_near", "parent": "torso", "pivot": [0, -300], "source": "dot"},
        {"id": "fore_near", "parent": "arm_near", "pivot": [0, -240], "tip": [0, -190], "source": "dot"},
        {"id": "hand_near", "parent": "fore_near", "pivot": [0, -190], "tip": [0, -176], "source": "dot"},
        {"id": "arm_far", "parent": "torso", "pivot": [0, -300], "source": "dot"},
        {"id": "fore_far", "parent": "arm_far", "pivot": [0, -240], "tip": [0, -190], "source": "dot"},
        {"id": "hand_far", "parent": "fore_far", "pivot": [0, -190], "tip": [0, -176], "source": "dot"}]);
    items.as_array_mut().unwrap().extend(acts.as_array().unwrap().clone());
    json!({"op": "rig", "params": {"position": position, "gait": "idle"}, "items": items})
}

#[test]
fn a_figure_picks_a_thing_up_carries_it_and_puts_it_down() {
    let acts = json!([{"do": "pick_up", "what": "log", "at": 2}, {"do": "put_down", "at": 4, "to": "table"}]);
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let put = |of: &str, at: [f64; 2]| json!({"op": "transform", "inputs": {"source": of}, "params": {"anchor": [0, 0], "position": at}});
    let nodes = json!({"dot": dot, "log_at": dot, "log": put("log_at", [590.0, 790.0]), "top": dot, "table": put("top", [640.0, 690.0]),
        "man": person(json!([500, 800]), acts), "out": {"op": "over", "inputs": ["table", "man", "log"]}});
    let f = laid(&film(nodes, json!({})));
    let log = |t: f64| lands(&f, "log_at", [0.0, 0.0], t);
    let hand = |t: f64| lands_by(&f, "dot", "man/hand_near", [0.0, -176.0], t);
    assert!(far(log(1.0), [590.0, 790.0]) < 0.01);
    for t in [2.0, 2.3, 2.7, 3.2, 3.9] {
        assert!(far(log(t), hand(t)) < 0.1, "at {t}: {:?} {:?}", log(t), hand(t));
    }
    // It stands with it, in front of its chest.
    assert!(log(3.1)[1] < 640.0 && log(3.1)[0] > 530.0, "{:?}", log(3.1));
    // Nothing jumps as it is taken and left.
    for t in [2.0, 4.0] {
        assert!(far(log(t - 1.0 / 60.0), log(t)) < 1.0, "{t}");
    }
    assert!(far(log(4.5), [640.0, 690.0]) < 0.5, "{:?}", log(4.5));
    assert!(far(log(5.5), [640.0, 690.0]) < 0.5);
    assert!(hand(5.8)[1] > 615.0, "{:?}", hand(5.8));
}

/// A thing that isn't there is named, with a near one, before rendering.
#[test]
fn what_a_figure_does_with_a_thing_that_is_not_there_is_said() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let nodes = json!({"dot": dot, "log": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
        "man": person(json!([500, 800]), json!([{"do": "pick_up", "what": "lgo", "at": 1}])),
        "out": {"op": "over", "inputs": ["man", "log"]}});
    let found = said(nodes, json!({}));
    assert!(found.iter().any(|m| m.contains("there is no `lgo`") && m.contains("did you mean `log`?")), "{found:?}");
}

/// Whatever it does with it, wherever it is told to go, and whoever draws it.
#[test]
fn a_thing_that_is_nowhere_is_said_once() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let parts = json!({"person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}}});
    for (acts, at, says) in [
        (json!([{"do": "pick_up", "what": "lgo", "at": 2}]), "pick_up@2", "`what`: there is no `lgo`"),
        (json!([{"do": "pick_up", "what": "lgo", "at": 2, "to": [590, 790]}]), "pick_up@2", "`what`: there is no `lgo`"),
        (json!([{"do": "put_down", "id": "down", "what": "lgo.grip", "at": 3, "to": [640, 690]}]), "down", "`what`: there is no `lgo`"),
        (json!([{"do": "throw", "what": "lgo", "at": 3, "to": [900, 500]}]), "throw@3", "`what`: there is no `lgo`"),
        (json!([{"do": "put_down", "at": 3, "to": "tabel"}]), "put_down@3", "`to`: there is no `tabel`"),
    ] {
        for part in [false, true] {
            let (man, at) = match part {
                true => (json!({"op": "person", "params": {"position": [500, 800]}, "items": acts}), format!("man/figure#{at}: {says}")),
                false => (person(json!([500, 800]), acts.clone()), format!("man#{at}: {says}")),
            };
            let nodes = json!({"dot": dot, "man": man,
                "log": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
                "table": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": [640, 690]}},
                "out": {"op": "over", "inputs": ["table", "man", "log"]}});
            one(&said(nodes.clone(), parts.clone()), &[&at]);
            // (Nobody in the picture does it.)
            let mut hidden = nodes;
            hidden["out"]["inputs"] = json!(["table", "log"]);
            assert_eq!(said(hidden, parts.clone()), Vec::<String>::new(), "{acts}");
        }
    }
}

/// A man with a log in one shot, and alone in another that `y` says more of.
fn alone_in_another(acts: &Json, y: &Json, part: bool, man: Json) -> (Json, Json) {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let head = json!({"id": "head", "parent": "torso", "pivot": [0, -310], "tip": [0, -360], "source": "dot"});
    let mut figure = person(json!([0, 0]), json!([head]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let who = match part {
        true => json!({"op": "person", "params": {"position": [500, 800]}, "items": acts}),
        false => {
            let mut items = vec![head];
            items.extend(acts.as_array().unwrap().clone());
            person(json!([500, 800]), json!(items))
        }
    };
    let nodes = json!({"dot": dot, "paper": {"op": "solid"}, "man": with(who, man),
        "log": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
        "x": {"op": "over", "inputs": ["paper", "man", "log"]},
        "y": {"op": "over", "inputs": ["paper", "man"]},
        "out": {"op": "sequence", "items": [
            {"id": "x", "source": "x", "duration": 3}, with(json!({"id": "y", "source": "y"}), y.clone())]}});
    (nodes, json!({"person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}}}))
}

/// A figure does what it does in every shot it is in. Where the thing is in
/// another, that is wrong only if a frame shows the figure go to it.
#[test]
fn a_shot_without_the_thing_is_wrong_only_where_the_figure_goes_to_it() {
    let acts = |what: &str| json!([{"do": "pick_up", "id": "take", "what": what, "at": 2}]);
    // (It looks there from 1.08 s of its clock on, and is up again at 2.98 s.)
    let none = json!({});
    for part in [false, true] {
        for (y, man, wrong) in [
            (json!({"duration": 1}), &none, None),
            (json!({"duration": 2, "speed": 0.5}), &none, None),
            (json!({"duration": 2, "from": 3}), &none, None),
            (json!({"duration": 3}), &none, Some("from 4.1 to 6.0 s")),
            (json!({"duration": 1.5}), &none, Some("from 4.1 to 4.5 s")),
            (json!({"duration": 1, "from": 2.5}), &none, Some("from 3.0 to 3.5 s")),
            // (Gone by then.)
            (json!({"duration": 3}), &json!({"timing": {"out": 1}}), None),
        ] {
            let (nodes, parts) = alone_in_another(&acts("log"), &y, part, man.clone());
            let found = said(nodes, parts.clone());
            match wrong {
                None => assert_eq!(found, Vec::<String>::new(), "{y} {man} {part}"),
                Some(when) => {
                    let at = if part { "out/y/man/figure#take" } else { "out/y/man#take" };
                    one(&found, &[at, "`what`: `log` is not in this shot", when]);
                }
            }
            // One that is nowhere is said, whatever is shown of it.
            let (nodes, parts) = alone_in_another(&acts("lgo"), &y, part, man.clone());
            let found = said(nodes, parts);
            let says = |at: &str| found.iter().any(|m| m.starts_with(at) && m.contains("there is no `lgo`"));
            assert!(says("out/x/man") && says("out/y/man"), "{y} {man} {part}: {found:?}");
        }
    }
}

/// The same of everything else that goes somewhere.
#[test]
fn what_is_done_with_a_thing_in_another_shot_counts_where_it_is_seen() {
    let (early, late, shown) = (json!({"duration": 1}), json!({"duration": 1, "from": 5.2}), json!({"duration": 3}));
    for (act, then) in [
        (json!({"do": "put_down", "at": 2, "to": "log"}), false),
        (json!({"do": "sit", "at": 2, "until": 4, "to": "log"}), false),
        (json!({"do": "startle", "at": 2, "to": "log"}), false),
        // (Up there, it stays there.)
        (json!({"do": "climb", "at": 2, "to": "log"}), true),
    ] {
        for (y, wrong) in [(&early, false), (&shown, true), (&late, then)] {
            let (nodes, parts) = alone_in_another(&json!([act]), y, false, json!({}));
            let found = said(nodes, parts);
            let says = found.iter().any(|m| m.contains("`log` is not in this shot"));
            assert_eq!(says, wrong, "{act} {y}: {found:?}");
            assert_eq!(found.is_empty(), !wrong, "{act} {y}: {found:?}");
        }
    }
    // (A throw looks the same wherever it goes.)
    let (nodes, parts) = alone_in_another(&json!([{"do": "throw", "at": 2, "to": "log"}]), &shown, false, json!({}));
    assert_eq!(said(nodes, parts), Vec::<String>::new());
}

/// What such a shot shows is what the figure does without the thing: it stands
/// there before it takes it, and as it carries it once it has.
#[test]
fn a_figure_stands_the_same_without_what_it_takes_in_another_shot() {
    let acts = json!([{"do": "pick_up", "id": "take", "what": "log", "at": 2}]);
    for part in [false, true] {
        let of = |acts: &Json, y: Json| {
            let (nodes, parts) = alone_in_another(acts, &y, part, json!({}));
            let doc = film(nodes, parts);
            let (flat, holds) = {
                let (mut fonts, mut kept, mut diagnostics) = (crate::geom::Fonts::new(), Default::default(), Vec::new());
                let mut x = crate::expand::Expander {
                    device: None,
                    base_dir: Path::new("."),
                    fonts: &mut fonts,
                    kept: &mut kept,
                    diagnostics: &mut diagnostics,
                    inspect: true,
                };
                x.laid_out(&doc).unwrap()
            };
            // (Every number is known: one that isn't is worked out again for
            // each bone.)
            let known = holds.unwrap().movers.iter().all(|m| m.numbers.cell.solved.get().is_some());
            (flat, known)
        };
        let (dot, bone) = match part {
            true => ("man/dot", "man/figure/"),
            false => ("dot", "man/"),
        };
        let at = |f: &Flat, shot: &str, b: &str, t: f64| {
            lands_by(f, &format!("out/{shot}/{dot}"), &format!("out/{shot}/{bone}{b}"), [0.0, -176.0], t)
        };
        let ((before, known), (after, known_after)) =
            (of(&acts, json!({"duration": 1})), of(&acts, json!({"duration": 2, "from": 4})));
        assert!(known && known_after, "{part}");
        let (idle, _) = of(&json!([]), json!({"duration": 1}));
        for b in ["hand_near", "hand_far", "shin_near", "torso"] {
            for k in 0..60 {
                let t = 3.0 + k as f64 / 60.0;
                assert!(far(at(&before, "y", b, t), at(&idle, "y", b, t)) < 1e-6, "{part} {b} at {t}");
            }
        }
        // In the shot with the log it has that in its hand, in front of it.
        let hand = at(&after, "y", "hand_near", 3.5);
        assert!(hand[1] < 640.0 && hand[0] > 530.0, "{hand:?}");
        assert!(far(at(&after, "x", "hand_near", 2.99), at(&after, "y", "hand_near", 3.0)) < 12.0);
    }
}

#[test]
fn a_figure_throws_what_it_holds_and_another_takes_it() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let nodes = json!({"dot": dot, "ball_at": dot,
        "ball": {"op": "transform", "inputs": {"source": "ball_at"}, "params": {"anchor": [0, 0], "position": [560, 620]}},
        "man": person(json!([500, 800]), json!([{"do": "pick_up", "what": "ball", "at": 1}, {"do": "throw", "at": 3, "to": [1100, 560], "lands": 3.6, "how": "under"}])),
        "wife": person(json!([1040, 800]), json!([{"do": "pick_up", "what": "ball", "at": 3.6}])),
        "out": {"op": "over", "inputs": ["man", "wife", "ball"]}});
    let f = laid(&film(nodes, json!({})));
    let ball = |t: f64| lands(&f, "ball_at", [0.0, 0.0], t);
    let hand = |who: &str, t: f64| lands_by(&f, "dot", &format!("{who}/hand_near"), [0.0, -176.0], t);
    for t in [1.0, 1.7, 2.5, 2.9] {
        assert!(far(ball(t), hand("man", t)) < 0.1, "at {t}");
    }
    // It flies over the top of a straight line.
    let mid = ball(3.3);
    assert!(mid[0] > 700.0 && mid[0] < 1000.0 && mid[1] < 560.0, "{mid:?}");
    assert!(far(ball(3.6), [1100.0, 560.0]) < 1.0, "{:?}", ball(3.6));
    for t in [3.6, 4.0, 5.5] {
        assert!(
            far(ball(t), hand("wife", t)) < 0.1,
            "at {t}: {:?} {:?}",
            ball(t),
            hand("wife", t)
        );
    }
}

/// The same in a part that is drawn once: what an instance has its figure do
/// names what is around it, and figures in two parts see one another's things.
#[test]
fn figures_in_parts_do_things_with_what_is_around_them() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let part = json!({"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}});
    let nodes = json!({"dot": dot, "ball_at": dot,
        "ball": {"op": "transform", "inputs": {"source": "ball_at"}, "params": {"anchor": [0, 0], "position": [560, 620]}},
        "man": {"op": "person", "params": {"position": [500, 800]}, "items": [
            {"do": "pick_up", "what": "ball", "at": 1},
            {"do": "throw", "at": 3, "to": [1100, 560], "lands": 3.6, "how": "under"}]},
        "wife": {"op": "person", "params": {"position": [1040, 800]}, "items": [{"do": "pick_up", "what": "ball", "at": 3.6}]},
        "out": {"op": "over", "inputs": ["man", "wife", "ball"]}});
    let f = laid(&film(nodes, json!({"person": part})));
    let ball = |t: f64| lands(&f, "ball_at", [0.0, 0.0], t);
    let hand = |who: &str, t: f64| lands_by(&f, &format!("{who}/dot"), &format!("{who}/figure/hand_near"), [0.0, -176.0], t);
    for t in [1.0, 1.7, 2.5, 2.9] {
        assert!(far(ball(t), hand("man", t)) < 0.1, "at {t}: {:?} {:?}", ball(t), hand("man", t));
    }
    let mid = ball(3.3);
    assert!(mid[0] > 700.0 && mid[0] < 1000.0 && mid[1] < 560.0, "{mid:?}");
    assert!(far(ball(3.6), [1100.0, 560.0]) < 1.0, "{:?}", ball(3.6));
    for t in [3.6, 4.0, 5.5] {
        assert!(far(ball(t), hand("wife", t)) < 0.1, "at {t}: {:?} {:?}", ball(t), hand("wife", t));
    }
    // Picked up and put on a thing in the same scene, whatever stands between.
    let nodes = json!({"dot": dot, "log_at": dot, "top": dot,
        "log": {"op": "transform", "inputs": {"source": "log_at"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
        "table": {"op": "transform", "inputs": {"source": "top"}, "params": {"anchor": [0, 0], "position": [640, 690]}},
        "man": {"op": "person", "params": {"position": [500, 800]}, "items": [
            {"do": "pick_up", "what": "log", "at": 2}, {"do": "put_down", "at": 4, "to": "table"}]},
        "out": {"op": "over", "inputs": ["table", "man", "log"]}});
    let f = laid(&film(nodes, json!({"person": part})));
    let log = |t: f64| lands(&f, "log_at", [0.0, 0.0], t);
    let hand = |t: f64| lands_by(&f, "man/dot", "man/figure/hand_near", [0.0, -176.0], t);
    assert!(far(log(1.0), [590.0, 790.0]) < 1e-6, "{:?}", log(1.0));
    assert!(far(log(3.0), hand(3.0)) < 0.1, "{:?} {:?}", log(3.0), hand(3.0));
    assert!(far(log(4.5), [640.0, 690.0]) < 1.0, "{:?}", log(4.5));

    // Left on a plain spot, it is left on purpose; messages name things as
    // they were written.
    let nodes = json!({"dot": dot, "log_at": dot,
        "log": {"op": "transform", "inputs": {"source": "log_at"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
        "man": {"op": "person", "params": {"position": [500, 800]}, "items": [
            {"do": "pick_up", "what": "log", "at": 2}, {"do": "put_down", "at": 4, "to": [640, 690]}]},
        "out": {"op": "over", "inputs": ["man", "log"]}});
    assert_eq!(said(nodes.clone(), json!({"person": part})), Vec::<String>::new());
    let mut wrong = nodes;
    wrong["man"]["items"][0]["what"] = json!("lgo");
    let found = said(wrong, json!({"person": part}));
    assert!(found.iter().any(|m| m.contains("there is no `lgo` (did you mean `log`?)")), "{found:?}");
    assert!(found.iter().all(|m| !m.contains('\u{2}')), "{found:?}");
}

/// Held by its named point, and put on one: a log by its grip, on a table's top,
/// whoever draws them.
#[test]
fn figures_in_parts_hold_things_by_their_points() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let parts = json!({
        "person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}},
        "log": {"output": "bark", "points": {"grip": [0, -8], "end": [30, 0]}, "nodes": {"bark": dot}},
        "table": {"output": "leg", "points": {"top": [4, -60]}, "nodes": {"leg": dot}}});
    for thing in ["log", "log_at"] {
        let nodes = json!({
            "log": {"op": "log"}, "log_at": {"op": "transform", "inputs": {"source": "log"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
            "table": {"op": "table"}, "table_at": {"op": "transform", "inputs": {"source": "table"}, "params": {"anchor": [0, 0], "position": [640, 800]}},
            "man": {"op": "person", "params": {"position": [500, 800]}, "items": [
                {"do": "pick_up", "what": format!("{thing}.grip"), "at": 2},
                {"do": "put_down", "at": 4, "to": "table_at.top"}]},
            "out": {"op": "over", "inputs": ["table_at", "man", "log_at"]}});
        assert_eq!(said(nodes.clone(), parts.clone()), Vec::<String>::new(), "{thing}");
        let f = laid(&film(nodes, parts.clone()));
        let grip = |t: f64| lands(&f, "log/bark", [0.0, -8.0], t);
        let palm = |t: f64| lands_by(&f, "man/dot", "man/figure/hand_near", [0.0, -176.0], t);
        for t in [2.0, 2.6, 3.3, 3.9] {
            assert!(far(grip(t), palm(t)) < 0.1, "{thing} at {t}: {:?} {:?}", grip(t), palm(t));
        }
        assert!(far(grip(4.5), [644.0, 740.0]) < 1.0, "{thing}: {:?}", grip(4.5));
    }
}

/// A spot to throw a thing to is one of the scene the thrower stands in, whether
/// the thing is named itself or by the transform that places it.
#[test]
fn a_thing_lands_on_the_spot_it_is_thrown_to_however_it_is_named() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let parts = json!({
        "person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}},
        "log": {"output": "bark", "points": {"grip": [0, -8]}, "nodes": {"bark": dot}}});
    let mut landed = Vec::new();
    for part in [false, true] {
        for thing in ["log.grip", "log_at.grip", "log_up.grip"] {
            let acts = json!([{"do": "pick_up", "what": thing, "at": 1}, {"do": "throw", "at": 3, "to": [1100, 560], "lands": 3.6}]);
            let man = match part {
                true => json!({"op": "person", "params": {"position": [500, 800]}, "items": acts}),
                false => person(json!([500, 800]), acts),
            };
            let put = |of: &str, at: [f64; 2]| json!({"op": "transform", "inputs": {"source": of}, "params": {"anchor": [0, 0], "position": at}});
            let nodes = json!({"dot": dot, "man": man, "log": {"op": "log"}, "log_at": put("log", [40.0, 20.0]), "log_up": put("log_at", [500.0, 760.0]),
                "out": {"op": "over", "inputs": ["man", "log_up"]}});
            let f = laid(&film(nodes, parts.clone()));
            let grip = |t: f64| lands(&f, "log/bark", [0.0, -8.0], t);
            // (Where it lies, and where it lands and stays.)
            let is = [far(grip(0.5), [540.0, 772.0]) < 0.1, far(grip(3.6), [1100.0, 560.0]) < 1.0, far(grip(5.0), [1100.0, 560.0]) < 1.0];
            let high = grip(3.3)[1] < 560.0;
            landed.push((part, thing, is, high));
        }
    }
    let wrong: Vec<_> = landed.iter().filter(|(.., is, high)| *is != [true; 3] || !high).collect();
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// The hand goes to the cup until the moment the cup is in the hand: neither
/// waits for the other.
#[test]
fn a_hand_reaches_a_cup_and_takes_it() {
    let nodes = json!({
        "body": art(), "arm": art(), "hand": art(), "cup": art(),
        "man": with(man(), json!({"params": {"position": [700, 900], "turn_arm_near": {"keys": [[0, 0], [3, 0], [5, -70]]}}})),
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [815, 640]}},
        "out": {"op": "over", "inputs": ["man", "cup_at"]},
        "holds": snap(json!([
            {"what": "man.hand_near", "to": "cup_at", "until": 2, "from": 1.5},
            {"what": "cup_at", "to": "man.hand_near", "from": 2, "until": 4.5, "then": "stay"}]))});
    let doc = film(nodes, json!({}));
    assert_eq!(misses(&doc, Path::new(".")), Vec::new());
    let flat = laid(&doc);
    let cup = |t: f64| lands(&flat, "cup", [0.0, 0.0], t);
    for k in 90..270 {
        let t = k as f64 / 60.0;
        assert!(
            far(cup(t), palm(&flat, t)) < 1e-3,
            "at {t}: {:?} {:?}",
            cup(t),
            palm(&flat, t)
        );
    }
    // It goes with the arm, smoothly, from where it stood.
    assert!(far(cup(1.9), [815.0, 640.0]) < 1e-9 && far(cup(4.4), [815.0, 640.0]) > 30.0);
    for k in 60..300 {
        let (a, b) = (k as f64 / 60.0, (k + 1) as f64 / 60.0);
        assert!(far(cup(a), cup(b)) < 25.0, "{:?} {:?} at {a}", cup(a), cup(b));
    }
}

/// The same at a time between two frames, on a list whose clock is not the
/// film's, with every sample of a blurred frame.
#[test]
fn a_cup_is_taken_between_two_frames() {
    for (at, offset, speed) in [
        (2.0113, 0.0, 1.0),
        (1.3027, 0.71, 1.0),
        (1.201, 0.5, 0.6),
        (3.1177, 0.2, 2.0),
    ] {
        let shot = json!({
            "body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": with(man(), json!({"params": {"position": [700, 900], "turn_arm_near": {"keys": [[0, 0], [at + 1.0, 0], [at + 2.0, -70]]}}})),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [815, 640]}},
            "out": {"op": "over", "inputs": ["man", "cup_at"]},
            "holds": snap(json!([
                {"what": "man.hand_near", "to": "cup_at", "until": at, "from": at - 0.4},
                {"what": "cup_at", "to": "man.hand_near", "from": at, "until": at + 2.5, "then": "stay"}]))});
        let nodes = json!({
            "shot": {"op": "shot", "timing": {"offset": offset, "speed": speed}},
            "out": {"op": "over", "inputs": ["shot"]}});
        let doc = film(nodes, json!({"shot": {"nodes": shot, "output": "out"}}));
        assert_eq!(misses(&doc, Path::new(".")), Vec::new(), "{at} {offset} {speed}");
        let flat = laid(&doc);
        let cup = |t: f64| lands(&flat, "shot/cup", [0.0, 0.0], t);
        let palm = |t: f64| lands(&flat, "shot/hand", [40.0, -190.0], t);
        // (Both are in the list's time; frames are the film's.)
        let film_at = |l: f64| l / speed + offset;
        let first = (film_at(at) * 60.0 - 1e-3).ceil() as u64;
        for k in first..(film_at(at + 2.4) * 60.0) as u64 {
            let t = k as f64 / 60.0;
            for s in [-0.004, 0.0, 0.004] {
                assert!(
                    far(cup(t + s), palm(t + s)) < 1e-3,
                    "{at} at {t}: {:?} {:?}",
                    cup(t + s),
                    palm(t + s)
                );
            }
        }
        // Taken, it is where it stood.
        let (a, b) = (cup((first - 1) as f64 / 60.0), cup(first as f64 / 60.0));
        assert!(far(a, [815.0, 640.0]) < 1e-9 && far(a, b) < 1e-3, "{a:?} {b:?}");
    }
}

/// A figure looks at a thing for a while, in a part too, and turns there and
/// back.
#[test]
fn a_figure_looks_at_a_thing_for_a_while() {
    // (Its head's art is a dot far in front of its pivot, so it says the turn.)
    let figure = with(
        man(),
        json!({"params": {"position": [700, 900], "look_amount": {"keys": [[0, 1], [6, 1]]}}}),
    );
    let part = json!({"person": {"output": "figure", "nodes": {"body": art(), "arm": art(), "hand": art(), "figure": figure}}});
    let nodes = |list: Json| {
        with(
            json!({
                "cup": art(), "man": {"op": "person"},
                "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [1100, 300]}},
                "out": {"op": "over", "inputs": ["man", "cup_at"]}}),
            list,
        )
    };
    let film_of = |list: Json| film(nodes(list), part.clone());
    let free = laid(&film_of(json!({})));
    let timed = snap(json!([{"what": "man.look", "to": "cup_at", "from": 1, "until": 3}]));
    let held = laid(&film_of(json!({"list": timed.clone()})));
    assert_eq!(misses(&film_of(json!({"list": timed})), Path::new(".")), Vec::new());
    let params = |flat: &Flat, t: f64| {
        let n = flat
            .doc
            .nodes
            .iter()
            .find(|(id, n)| n.op == "transform" && id.ends_with("head"));
        n.map(|(_, n)| crate::ops::transform_affine(n, &flat.doc.format, t).0)
            .unwrap_or_else(|| panic!("no head in {:?}", flat.doc.nodes.keys()))
    };
    let turned = |t: f64| {
        let (a, b) = (params(&free, t), params(&held, t));
        (0..6).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max)
    };
    assert!(
        turned(0.6) < 1e-9 && turned(3.4) < 1e-9,
        "{} {}",
        turned(0.6),
        turned(3.4)
    );
    assert!(turned(1.0) > 1e-3 && turned(2.9) > 1e-3 && turned(0.85) > 1e-4 && turned(3.15) > 1e-4);
    assert!(turned(0.85) < turned(1.0) && turned(3.15) < turned(2.9));
}

/// An arm told by name what to reach for says when it can't.
#[test]
fn a_named_reach_is_looked_at_too() {
    let nodes = |x: f64| {
        json!({
            "body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": with(man(), json!({"params": {"position": [700, 900], "reach_arm_near": "cup_at"}})),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [x, 600]}},
            "out": {"op": "over", "inputs": ["man", "cup_at"]}})
    };
    assert_eq!(said(nodes(800.0), json!({})), Vec::<String>::new());
    one(
        &said(nodes(1000.0), json!({})),
        &["man: `arm_near` can't reach as far as it is told", "from 0.0 to 6.0 s"],
    );
}

/// What a part doesn't take itself goes on to its figure, names too: they mean
/// what they do where they were written.
#[test]
fn a_figure_in_a_part_is_told_names() {
    let person = json!({
        "body": art(), "arm": art(), "hand": art(),
        // (A thing of the part's own with the same name.)
        "cup_at": {"op": "transform", "inputs": {"source": "body"}, "params": {"anchor": [0, 0], "position": [1, 2]}},
        "figure": man()});
    let parts = json!({
        "person": {"output": "figure", "rest": "figure", "params": {"coat": "#123456"}, "nodes": person},
        "king": {"output": "m", "rest": "m", "params": {"crown": 1}, "nodes": {"m": {"op": "person", "params": {"coat": "#800000"}}}}});
    // (Told a place, it is the end of the arm that gets there.)
    let wrist = [40.0, -200.0];
    for (op, inside) in [("person", "who/hand"), ("king", "who/m/hand")] {
        let nodes = json!({
            "cup": art(),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {
                "anchor": [0, 0], "position": {"keys": [[0, [790, 660]], [6, [815, 640]]]}}},
            "who": {"op": op, "params": {"position": [700, 900], "reach_arm_near": "cup_at"}},
            // (Another of the same part, told a place.)
            "also": {"op": op, "params": {"position": [300, 900], "reach_arm_near": [390, 660]}},
            "out": {"op": "over", "inputs": ["who", "also", "cup_at"]}});
        assert_eq!(said(nodes.clone(), parts.clone()), Vec::<String>::new(), "{op}");
        let flat = laid(&film(nodes, parts.clone()));
        for t in [0.0, 2.5, 5.9] {
            let cup = lands(&flat, "cup", [0.0, 0.0], t);
            assert!(far(lands(&flat, inside, wrist, t), cup) < 1e-3, "{op} at {t}");
            let other = lands(&flat, &inside.replace("who", "also"), wrist, t);
            assert!(far(other, [390.0, 660.0]) < 1e-3, "{op} at {t}: {other:?}");
        }
    }
}

/// A bolt on a folding door is squashed with it, and turns with it.
#[test]
fn what_is_drawn_on_a_thing_is_stretched_with_it() {
    let door = json!({"output": "leaf", "nodes": {"leaf": art()}, "points": {"staple": [40, -20]}});
    let nodes = json!({
        "door": {"op": "door"}, "bolt": art(),
        "door_at": {"op": "transform", "inputs": {"source": "door"}, "params": {"anchor": [0, 0], "position": [500, 600],
            "scale": {"keys": [[0, [1, 1]], [6, [0.1, 1.2]]]}, "rotation": {"keys": [[0, 0], [6, 30]]}}},
        "out": {"op": "over", "inputs": ["door_at", "bolt"]},
        "holds": snap(json!([{"what": "bolt", "at": [5, 0], "to": "door_at.staple", "turn": true, "size": true}]))});
    let flat = laid(&film(nodes, json!({"door": door})));
    for t in [0.0, 2.0, 5.5] {
        // Any px of the bolt is where that px of the leaf is, from the staple.
        for p in [[5.0, 0.0], [25.0, 0.0], [5.0, 12.0], [-9.0, -7.0]] {
            let on = lands(&flat, "door/leaf", [40.0 + p[0] - 5.0, -20.0 + p[1]], t);
            assert!(far(lands(&flat, "bolt", p, t), on) < 1e-6, "{p:?} at {t}");
        }
    }
}
