//! Scenes with things stuck in them, laid out without a GPU. Where a point
//! lands is worked out here from the transforms that are drawn, on their own.

mod apart;
mod found;
mod held;
mod size;
mod trips;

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

/// Laid out, with everything that was wrong; what should touch in it is looked at
/// for `found`.
fn lay_for(found: Option<&mut crate::Found>, doc: &Document) -> (Flat, Vec<String>) {
    let (mut fonts, mut kept, mut diagnostics) = (crate::geom::Fonts::new(), Default::default(), Vec::new());
    let mut x = crate::expand::Expander {
        device: None,
        base_dir: Path::new("."),
        fonts: &mut fonts,
        kept: &mut kept,
        diagnostics: &mut diagnostics,
        found,
    };
    let (flat, _) = x.laid_out(doc).unwrap();
    let bad = diagnostics.iter().map(|d| format!("{}: {}", d.node, d.message));
    (flat, bad.collect())
}

/// Laid out, with everything that was wrong: the same whether what should touch in
/// it is looked at or not.
fn lay(doc: &Document) -> (Flat, Vec<String>) {
    let (flat, bad) = lay_for(None, doc);
    let (looked, same) = lay_for(Some(&mut Default::default()), doc);
    assert_eq!(same, bad);
    let (looked, not) = (told(&looked), told(&flat));
    assert_eq!(looked.len(), not.len());
    looked.iter().zip(&not).for_each(|(a, b)| assert_eq!(a, b));
    (flat, bad)
}

/// Every node of a film laid out and when it shows, with numbers as what they are
/// every half second.
fn told(flat: &Flat) -> Vec<String> {
    let told = |params: &BTreeMap<String, Param>| {
        let one = |(k, p): (&String, &Param)| match p.eval(0.0) {
            Some(_) => format!(
                "{k}: {:?}",
                (0..=12).map(|t| p.eval(t as f64 / 2.0)).collect::<Vec<_>>()
            ),
            None => format!("{k}: {p:?}"),
        };
        params.iter().map(one).collect::<Vec<_>>().join(", ")
    };
    let nodes = flat.doc.nodes.iter().map(|(id, n)| {
        let items = n.items.iter().map(|i| format!("{:?} {}", i.source, told(&i.params)));
        let (items, shows) = (items.collect::<Vec<_>>(), flat.chains.get(id));
        format!("{id}: {} {:?} {} {items:?} {shows:?}", n.op, n.inputs, told(&n.params))
    });
    nodes.collect()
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

/// Who is shown with a shadow, or an image in the water, goes by themselves,
/// whichever is drawn first.
#[test]
fn a_figure_reaches_as_itself_and_not_as_its_shadow() {
    let shadow = json!({"op": "transform", "inputs": {"source": "stood"}, "params": {
        "anchor": [0, 900], "position": [40, 940], "scale": [1, -0.4], "skew": 30}});
    for layers in [["shadow", "stood", "cup_at"], ["stood", "shadow", "cup_at"]] {
        let held = snap(json!([{"what": "man.hand_near", "to": "cup_at", "to_at": [0, -8]}]));
        let more = json!({"shadow": shadow, "out": over(&layers), "cup_at": {"op": "transform", "inputs": {"source": "cup"},
            "params": {"anchor": [0, 0], "position": {"keys": [[0, [820, 620]], [6, [1130, 600]]]}}}});
        let flat = laid(&film(scene(held, more), json!({})));
        for t in [0.0, 2.5, 5.9] {
            // (The first way up from him is his own.)
            let palm = |way: &str| lands_by(&flat, "hand", way, [40.0, -190.0], t);
            let miss = |way: &str| far(palm(way), lands(&flat, "cup", [0.0, -8.0], t));
            assert!(miss("stood") < 1e-6, "{layers:?} at {t}: {}", miss("stood"));
            assert!(miss("shadow") > 50.0, "{layers:?} at {t}");
        }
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

/// A part's formulas read where a place is that it is given by name, in its
/// own px, however deep it is and whatever moves it; and a place of its own.
#[test]
fn formulas_read_where_a_named_place_is() {
    let between = |x: &str, y: &str| json!({"expr": [format!("0.5 * ($from.x + $to.x){x}"), format!("0.5 * ($from.y + $to.y){y}")]});
    let rope = json!({"output": "all", "params": {"from": [0, 0], "to": [300, 0]}, "points": {"middle": {"on": "bow"}}, "nodes": {
        "line": {"op": "path", "params": {"kind": "polyline", "stroke": 4, "color": "#804020",
            "points": {"expr": ["$from.x", "$from.y", "$to.x", "$to.y"]}}},
        "bow": with(art(), json!({"op": "path", "params": {"kind": "circle", "radius": 4, "position": between("", " + 60")}})),
        "all": {"op": "over", "inputs": ["line", "bow"]}}});
    let tackle = json!({"output": "all", "params": {"load": [0, 0], "own": "hook.position"}, "nodes": {
        "hook": with(art(), json!({"op": "path", "params": {"kind": "circle", "radius": 4, "position": {"keys": [[0, [70, -300]], [6, [90, -200]]]}}})),
        "long": {"op": "rope", "params": {"from": [10, -400], "to": "$load"}},
        "turned": {"op": "transform", "inputs": {"source": "long"}, "params": {
            "anchor": [0, 0], "position": [-30, 80], "rotation": 20, "scale": 0.7}},
        "next": {"op": "rope", "params": {"from": "$load", "to": {"expr": ["$load.x + 40", "$load.y"]}}},
        "self": {"op": "path", "params": {"kind": "polyline", "stroke": 4, "color": "#804020",
            "points": {"expr": ["$own.x", "$own.y", "0", "0"]}}},
        "all": {"op": "over", "inputs": ["hook", "turned", "next", "self"]}}});
    let nodes = json!({
        "cup": {"op": "cup"},
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0],
            "position": {"keys": [[0, [600, 700]], [6, [1200, 300]]]}, "rotation": {"keys": [[0, 0], [6, 200]]}}},
        "crane": {"op": "tackle", "params": {"load": "cup_at.lip"}},
        "crane_at": {"op": "transform", "inputs": {"source": "crane"}, "params": {"anchor": [0, 0],
            "position": {"keys": [[0, [900, 900]], [6, [700, 800]]]}, "rotation": -15, "scale": [-1.2, 1.4]}},
        "flag": art(),
        "world": {"op": "scene2d", "items": [{"id": "far", "source": "cup_at", "parallax": 0.6}, {"id": "near", "source": "crane_at"}]},
        "seen": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": {"keys": [[0, [960, 540]], [6, [1200, 640]]]}, "zoom": 1.3}},
        "out": {"op": "over", "inputs": ["seen", "flag"]},
        "list": snap(json!([{"what": "flag", "to": "crane"}]))});
    let cup = json!({"output": "c", "nodes": {"c": art()}, "points": {"lip": [9, -20]}});
    let flat = laid(&film(nodes, json!({"cup": cup, "rope": rope, "tackle": tackle})));
    for t in [0.0, 1.3, 3.0, 5.9] {
        let points = |id: &str| flat.doc.nodes[id].params["points"].eval(t).unwrap();
        let lip = lands(&flat, "cup/c", [9.0, -20.0], t);
        for id in ["crane/long/line", "crane/next/line"] {
            let v = points(id);
            let end = if id.contains("long") {
                [v[2], v[3]]
            } else {
                [v[0], v[1]]
            };
            assert!(far(lands(&flat, id, end, t), lip) < 1e-6, "{id} at {t}");
        }
        let (v, next) = (points("crane/long/line"), points("crane/next/line"));
        assert_eq!([v[0], v[1]], [10.0, -400.0]);
        assert!(far([next[2], next[3]], [next[0] + 40.0, next[1]]) < 1e-9);
        let bow = flat.doc.nodes["crane/long/bow"].params["position"].eval(t).unwrap();
        assert!(far([bow[0], bow[1]], [0.5 * (v[0] + v[2]), 0.5 * (v[1] + v[3]) + 60.0]) < 1e-9);
        let own = flat.doc.nodes["crane/hook"].params["position"].eval(t).unwrap();
        let read = points("crane/self");
        assert!(far([own[0], own[1]], [read[0], read[1]]) < 1e-9, "{own:?} {read:?}");
    }
    // One that is nowhere is said.
    let nodes = json!({"r": {"op": "rope", "params": {"to": "cup.lip"}}, "out": {"op": "over", "inputs": ["r"]}});
    let rope = json!({"output": "line", "params": {"to": [300, 0]}, "nodes": {
        "line": {"op": "path", "params": {"kind": "polyline", "points": {"expr": ["0", "0", "$to.x", "$to.y"]}}}}});
    let bad = lay(&film(nodes, json!({"rope": rope}))).1;
    assert!(bad.len() == 1 && bad[0].contains("there is no `cup`"), "{bad:?}");
}

/// A thing told to be at a table's top is where that point is, wherever that
/// line begins; one that is stuck to it from where it is drawn, and a hand,
/// go to the place of it that is nearest.
#[test]
fn what_is_told_to_be_on_a_line_is_at_its_point() {
    let table = json!({"output": "t", "params": {"position": [0, 0], "flip": false}, "points": {
        "top": {"at": [30, -80], "along": "M-100 -80 H100"}},
        "nodes": {"wood": art(), "t": {"op": "transform", "inputs": {"source": "wood"}, "params": {
            "anchor": [0, 0], "position": "$position", "scale": {"expr": ["1 - 2 * $flip", "1"]}}}}});
    let candle = json!({"output": "c", "params": {"position": [0, 0]}, "nodes": {"wax": art(),
        "c": {"op": "transform", "inputs": {"source": "wax"}, "params": {"anchor": [0, 0], "position": "$position"}}}});
    let line = json!({"output": "line", "params": {"to": [0, 0]}, "nodes": {
        "line": {"op": "path", "params": {"kind": "polyline", "points": {"expr": ["0", "0", "$to.x", "$to.y"]}}}}});
    let parts = json!({"table": table, "candle": candle, "line": line});
    for (flip, x) in [(false, 730.0), (true, 670.0)] {
        let nodes = json!({
            "tb": {"op": "table", "params": {"position": {"keys": [[0, [700, 800]], [6, [760, 800]]]}, "flip": flip}},
            "c": {"op": "candle", "params": {"position": "tb.top"}},
            "smoke": {"op": "smoke", "params": {"position": "tb.top"}},
            "string": {"op": "line", "params": {"to": "tb.top"}},
            "cup": art(),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [620, 500]}},
            "out": {"op": "over", "inputs": ["tb", "c", "smoke", "string", "cup_at"]},
            "holds": snap(json!([{"what": "cup_at", "to": "tb.top"}]))});
        assert_eq!(said(nodes.clone(), parts.clone()), Vec::<String>::new());
        let flat = laid(&film(nodes, parts.clone()));
        for t in [0.0, 3.0, 5.9] {
            let at = [x + 10.0 * t, 720.0];
            assert!(far(lands(&flat, "c/wax", [0.0, 0.0], t), at) < 1e-6, "at {t}");
            let u = |k: &str| flat.doc.nodes["smoke"].params[k].eval(t).unwrap()[0];
            assert!(far([u("u0"), u("u1")], at) < 1e-6, "at {t}");
            let string = flat.doc.nodes["string/line"].params["points"].eval(t).unwrap();
            assert!(far([string[2], string[3]], at) < 1e-6, "at {t}: {string:?}");
            // (The table is over it from 600 to 800 px, then further on.)
            let cup = [f64::max(620.0, 600.0 + 10.0 * t), 720.0];
            assert!(far(lands(&flat, "cup", [0.0, 0.0], t), cup) < 1e-6, "at {t}");
        }
    }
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

/// A cutter read only as a mask's matte (a shoe cut out of a figure) is
/// moved by its line as anything drawn is, through the camera.
#[test]
fn a_cutter_read_only_as_a_matte_follows_its_point() {
    let held = snap(json!([{"what": "eraser_at", "to": "man.hand_near", "to_at": [40, -190], "turn": true}]));
    let nodes = scene(
        held,
        json!({
            "eraser": art(),
            "eraser_at": {"op": "transform", "inputs": {"source": "eraser"}, "params": {"anchor": [0, 0], "position": [0, 0]}},
            "cut": {"op": "mask", "params": {"mode": "alpha_inverted"}, "inputs": {"source": "stood", "matte": "eraser_at"}},
            "world": {"op": "scene2d", "items": [
                {"id": "mid", "source": "cut"}, {"id": "near", "source": "cup_at", "parallax": 1.3}]},
            "man": with(man(), json!({"params": {"turn_arm_near": {"keys": [[0, -40], [2, 60], [6, -30]]}}})),
        }),
    );
    let flat = laid(&film(nodes, json!({})));
    for k in 0..36 {
        let t = k as f64 / 6.0;
        let (cutter, hand) = (lands(&flat, "eraser", [0.0, 0.0], t), palm(&flat, t));
        assert!(far(cutter, hand) < 1e-6, "at {t}: {cutter:?} {hand:?}");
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

/// A hand's named points hold what is stuck to them as it turns and changes
/// pose, and turn it with them.
#[test]
fn things_stick_to_a_hands_points() {
    let mut nodes = serde_json::Map::new();
    let mut items = Vec::new();
    let mut layers = Vec::new();
    for name in crate::hand::POINTS {
        // `position` puts the same point, so it is there at every moment.
        let hand = json!({"op": "hand", "params": {"size": 2.0, "pose": "grip", "point": name,
            "position": [600, 500], "pitch": 20, "roll": 40, "yaw": {"keys": [[0, 0], [4, 90]]}},
            "items": [{"pose": "open", "at": 3, "take": 1}]});
        nodes.insert(format!("h_{name}"), hand);
        nodes.insert(format!("d_{name}"), art());
        items.push(json!({"what": format!("d_{name}"), "to": format!("h_{name}.{name}"), "turn": true}));
        layers.extend([format!("h_{name}"), format!("d_{name}")]);
    }
    nodes.insert("holds".into(), snap(json!(items)));
    nodes.insert("out".into(), json!({"op": "over", "inputs": layers}));
    let flat = laid(&film(Json::Object(nodes), json!({})));
    for name in crate::hand::POINTS {
        let d = format!("d_{name}");
        let way = |t: f64| {
            let (a, b) = (lands(&flat, &d, [0.0, 0.0], t), lands(&flat, &d, [10.0, 0.0], t));
            assert!((far(a, b) - 10.0).abs() < 1e-6, "{name} at {t}: drawn at its own size");
            (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
        };
        let first = way(0.0);
        for k in 0..240 {
            let t = k as f64 / 60.0;
            let at = lands(&flat, &d, [0.0, 0.0], t);
            assert!(far(at, [600.0, 500.0]) < 1e-6, "{name} at {t}: {at:?}");
            // Before it changes pose, it turns as the hand turns on the screen.
            if t <= 2.0 {
                let turned = (way(t) - first - 22.5 * t).rem_euclid(360.0);
                assert!(turned.min(360.0 - turned) < 1e-6, "{name} at {t}: {turned}");
            }
        }
    }
}

/// A fingertip's point is on each key as the hand types (the hand goes there
/// for it), and a grip follows a hand that is itself stuck to something.
#[test]
fn a_hands_points_follow_where_it_goes() {
    let keys = [
        (0.5, "index", [600.0, 700.0]),
        (0.8, "middle", [660.0, 690.0]),
        (1.05, "index", [540.0, 760.0]),
    ];
    let touches: Vec<Json> = keys
        .iter()
        .map(|(t, f, to)| json!({"touch": f, "at": t, "to": to}))
        .collect();
    let nodes = json!({
        "typing": {"op": "hand", "params": {"size": 2.2, "yaw": 200, "pitch": 30, "pose": "type"}, "items": touches},
        "dot": art(),
        // A still hand that a moving thing carries.
        "carrier": art(),
        "carried": {"op": "transform", "inputs": {"source": "carrier"}, "params": {
            "anchor": [0, 0], "position": {"keys": [[0, [300, 300]], [6, [1500, 800]]]}}},
        "holding": {"op": "hand", "params": {"size": 2.0, "pose": "grip", "point": "grip", "yaw": 30}},
        "cup": art(),
        "holds": snap(json!([
            {"what": "dot", "to": "typing.index"},
            {"what": "holding.position", "to": "carried"},
            {"what": "cup", "to": "holding.grip"}])),
        "out": {"op": "over", "inputs": ["typing", "dot", "carried", "holding", "cup"]}});
    let flat = laid(&film(nodes, json!({})));
    for (t, f, to) in keys {
        if f == "index" {
            let at = lands(&flat, "dot", [0.0, 0.0], t);
            assert!(far(at, to) < 0.5, "at {t}: {at:?} is not on {to:?}");
        }
    }
    for k in 0..360 {
        let t = k as f64 / 60.0;
        let (cup, carrier) = (
            lands(&flat, "cup", [0.0, 0.0], t),
            lands(&flat, "carrier", [0.0, 0.0], t),
        );
        assert!(far(cup, carrier) < 1e-6, "at {t}: {cup:?} {carrier:?}");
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
        (
            json!({"what": "cup", "to": "rh.grap"}),
            "`rh` is a hand: it has no `grap` (did you mean `grip`?)",
        ),
        (json!({"what": "cup", "to": "rh.little"}), ""),
    ] {
        let nodes = json!({
            "body": art(), "arm": art(), "hand": art(), "man": man(), "cup": {"op": "cup"}, "hidden": art(),
            "sound": {"op": "audio", "params": {"src": "none.wav"}},
            "rh": {"op": "hand", "params": {"pose": "grip"}},
            "out": {"op": "over", "inputs": ["man", "cup", "body", "rh"]},
            "holds": snap(json!([line]))});
        let (_, bad) = lay(&film(nodes, cup.clone()));
        match why {
            "" => assert!(bad.is_empty(), "{line}: {bad:?}"),
            why => assert!(bad.len() == 1 && bad[0].contains(why), "{line}: {bad:?}"),
        }
    }
}

/// A cup at (400, 300) and a table that moves, each shown as `more` says.
fn two(more: Json) -> Json {
    with(
        json!({
            "cup_art": art(), "table_art": art(), "sky": art(), "lamp": art(),
            "cup": {"op": "transform", "inputs": {"source": "cup_art"}, "params": {"anchor": [0, 0], "position": [400, 300]}},
            "table": {"op": "transform", "inputs": {"source": "table_art"}, "params": {
                "anchor": [0, 0], "position": {"keys": [[0, [900, 600]], [6, [1500, 400]]]}}}}),
        more,
    )
}

fn over(layers: &[&str]) -> Json {
    json!({"op": "over", "inputs": layers})
}

/// `source` on a clock that is `late` seconds behind.
fn group(source: &str, late: f64) -> Json {
    json!({"op": "group", "inputs": {"source": source}, "timing": {"offset": late}})
}

/// Shots of three seconds, by their names and what each shows.
fn shots(of: &[(&str, &str)]) -> Json {
    let one = |(k, (id, source)): (usize, &(&str, &str))| json!({"id": id, "source": source, "start": 3 * k});
    let items: Vec<Json> = of.iter().enumerate().map(one).collect();
    json!({"op": "sequence", "items": items})
}

/// A line holds within a shot or a group. When its other end is around that,
/// or in another, it says so, and what to do.
#[test]
fn what_is_around_a_shot_or_group_is_said_to_be() {
    let so = "put both in one group, or name `g` itself (with `at`)";
    let outside = format!("`table` is outside the group `g`, and the other end of the line is in it: {so}");
    let in_h = format!("`table` is in the group `h`, and the other end of the line is in the group `g`: {so}");
    let in_y = "`table` is in the shot `y`, and the other end of the line is in the shot `x`: put both in one shot";
    for (more, why) in [
        // Beside a group, whether that has a clock of its own or not.
        (
            json!({"g": group("cup", 0.3), "out": over(&["sky", "table", "g"])}),
            outside.as_str(),
        ),
        (
            json!({"g": {"op": "group", "inputs": {"source": "cup"}}, "out": over(&["sky", "table", "g"])}),
            outside.as_str(),
        ),
        (
            json!({"g": group("cup", 0.3), "h": group("table", 0.1), "out": over(&["sky", "h", "g"])}),
            in_h.as_str(),
        ),
        // Over a shot, and in another.
        (
            json!({"one": over(&["sky", "cup"]), "seq": shots(&[("x", "one")]), "out": over(&["seq", "table"])}),
            "`table` is outside the shot `x`, and the other end of the line is in it: put both in one shot",
        ),
        (
            json!({"one": over(&["sky", "cup"]), "two": over(&["sky", "table"]), "out": shots(&[("x", "one"), ("y", "two")])}),
            in_y,
        ),
        // In a shot as anywhere: it says where they part.
        (
            json!({"g": group("cup", 0.3), "one": over(&["table", "g"]), "out": shots(&[("x", "one"), ("y", "sky")])}),
            outside.as_str(),
        ),
        (
            json!({"g": group("cup", 0.3), "one": over(&["sky", "g"]), "out": shots(&[("x", "one"), ("y", "table")])}),
            in_y,
        ),
        (
            json!({"g": group("cup", 0.3), "h": group("table", 0.1), "one": over(&["h", "g"]),
                "out": shots(&[("x", "one"), ("y", "sky")])}),
            in_h.as_str(),
        ),
        // And in a group.
        (
            json!({"g": group("cup", 0.3), "both": over(&["table", "g"]), "all": group("both", 0.1),
                "out": over(&["sky", "all"])}),
            outside.as_str(),
        ),
        (
            json!({"g": group("cup", 0.3), "h": group("table", 0.1), "both": over(&["h", "g"]), "all": group("both", 0.2),
                "out": over(&["sky", "all"])}),
            in_h.as_str(),
        ),
        // Whatever the shots are called.
        (
            json!({"one": over(&["sky", "cup"]), "two": over(&["sky", "table"]), "out": shots(&[("in", "one"), ("late", "two")])}),
            "`table` is in the shot `late`, and the other end of the line is in the shot `in`: put both in one shot",
        ),
        (
            json!({"out": {"op": "sequence", "items": [{"id": "x", "source": "table", "duration": 3},
                {"id": "y", "source": "sky", "transition": "cover", "with": "cup"}]}}),
            "`table` is in the shot `x`, and the other end of the line is in the cover of `y`: put both in one shot",
        ),
        // One of many.
        (
            json!({"g": group("cup", 0.3), "h": group("table", 0.1), "i": group("table", 0.2), "j": group("table", 0.4),
                "out": over(&["h", "i", "j", "g"])}),
            "`table` is in the group `h`, the group `i` and 1 more, and the other end of the line is in the group `g`",
        ),
        // Nowhere.
        (
            json!({"g": group("cup", 0.3), "out": over(&["sky", "g"])}),
            "`table` is not in the picture: nothing shows it",
        ),
    ] {
        for list in [snap, touch] {
            let nodes = two(with(
                more.clone(),
                json!({"list": list(json!([{"what": "cup", "to": "table"}]))}),
            ));
            one(&said(nodes, json!({})), &[&format!("list#0: `to`: {why}")]);
        }
        // Drawn, it says the same.
        let list = snap(json!([{"what": "cup", "to": "table"}]));
        let (_, bad) = lay(&film(two(with(more.clone(), json!({"list": list}))), json!({})));
        one(&bad, &[why]);
    }
    // In a part.
    let part = two(
        json!({"g": group("cup", 0.3), "h": group("table", 0.1), "all": over(&["h", "g"]),
        "list": snap(json!([{"what": "cup", "to": "table"}]))}),
    );
    let nodes = json!({"part": {"op": "part"}, "sky": art(), "out": over(&["sky", "part"])});
    let found = said(nodes, json!({"part": {"output": "all", "nodes": part}}));
    one(&found, &["part/g/in/list#0: `to`: ", &in_h]);
    // Where a camera looks is a line too.
    let camera = json!({"world": {"op": "scene2d", "items": [{"source": "cup"}]}, "g": group("cam", 0.3),
        "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": "table"}}});
    let found = said(two(with(camera, json!({"out": over(&["table", "g"])}))), json!({}));
    one(&found, &[&format!("g/in/cam: `look`: {outside}")]);
}

/// What such a line is told to do works.
#[test]
fn a_group_can_be_named_itself() {
    let nodes = |more: Json, line: Json| two(with(more, json!({"list": snap(json!([line]))})));
    let beside = json!({"g": group("cup", 0.3), "h": group("table", 0.1), "out": over(&["sky", "h", "g"])});
    let one = json!({"both": over(&["table", "cup"]), "g": group("both", 0.3), "out": over(&["sky", "g"])});
    for (more, line, table) in [
        (
            beside,
            json!({"what": "g", "at": [400, 300], "to": "table"}),
            "h/in/table_art",
        ),
        (one, json!({"what": "cup", "to": "table"}), "g/in/table_art"),
    ] {
        let flat = laid(&film(nodes(more.clone(), line.clone()), json!({})));
        assert_eq!(said(nodes(more, line), json!({})), Vec::<String>::new());
        for t in [0.0, 2.5, 5.9] {
            let (cup, table) = (
                lands(&flat, "g/in/cup_art", [0.0, 0.0], t),
                lands(&flat, table, [0.0, 0.0], t),
            );
            assert!(far(cup, table) < 1e-6, "at {t}: {cup:?} {table:?}");
        }
    }
}

/// Names that are wrong are told from all that could be meant, and what is
/// shown more than once by where.
#[test]
fn names_around_shots_and_groups_are_known() {
    let line = |what: &str, to: &str| json!({"list": snap(json!([{"what": what, "to": to}]))});
    let grouped = json!({"g": group("cup", 0.3), "out": over(&["table", "g"])});
    let say = |more: &Json, what: &str, to: &str| said(two(with(more.clone(), line(what, to))), json!({}));
    one(
        &say(&grouped, "cup", "tabel"),
        &["`to`: there is no `tabel` (did you mean `table`?)"],
    );
    one(
        &say(&grouped, "cupp", "table"),
        &["`what`: there is no `cupp` (did you mean `cup`?)"],
    );
    let twice = json!({"one": over(&["sky", "table"]), "two": over(&["table", "lamp"]),
        "seq": shots(&[("x", "one"), ("y", "two")]), "out": over(&["seq", "cup"])});
    one(
        &say(&twice, "cup", "table"),
        &["`table` is shown 2 times, in the shot `x` and the shot `y`: put the other end of the line with one of them"],
    );
    let often = json!({"h": group("table", 0.1), "i": group("table", 0.2), "j": group("table", 0.4),
        "out": over(&["h", "i", "j", "cup"])});
    one(
        &say(&often, "cup", "table"),
        &["shown 3 times, in the group `h`, the group `i` and 1 more:"],
    );
}

/// From outside, what a group shows is found wherever the group is: in a shot,
/// in a part, in another group.
#[test]
fn what_groups_show_is_found_from_outside() {
    let list = snap(json!([{"what": "cup", "to": "table"}]));
    let touching = touch(json!([{"what": "cup", "to": "table"}]));
    let check = |film_with: &dyn Fn(&Json) -> (Json, Json), cup: &str, table: &str, times: [f64; 2]| {
        let (held, inside) = film_with(&list);
        assert_eq!(said(held.clone(), inside.clone()), Vec::<String>::new(), "{table}");
        let flat = laid(&film(held, inside));
        for t in times {
            let (cup, table) = (lands(&flat, cup, [0.0, 0.0], t), lands(&flat, table, [0.0, 0.0], t));
            assert!(far(cup, table) < 1e-6, "{table:?} {cup:?} at {t}");
        }
        // Not held, the check sees where it is.
        let (free, inside) = film_with(&touching);
        one(&said(free, inside), &["list#0: `cup` misses `table` by up to "]);
    };
    let plain = |more: &Json, list: &Json| (two(with(more.clone(), json!({"list": list}))), json!({}));
    // Over a film, to a group in one of its shots.
    let more = json!({"h": group("table", 0.4), "one": over(&["sky", "h"]), "seq": shots(&[("x", "lamp"), ("y", "one")]),
        "out": over(&["seq", "cup"])});
    check(&|l| plain(&more, l), "cup_art", "seq/y/h/in/table_art", [3.2, 5.8]);
    // In a shot, beside the group.
    let more =
        json!({"h": group("table", 0.4), "one": over(&["h", "cup"]), "out": shots(&[("x", "lamp"), ("y", "one")])});
    check(
        &|l| plain(&more, l),
        "out/y/cup_art",
        "out/y/h/in/table_art",
        [3.2, 5.8],
    );
    // In a group, beside another.
    let more = json!({"h": group("table", 0.4), "both": over(&["h", "cup"]), "all": group("both", 0.1),
        "out": over(&["sky", "all"])});
    check(
        &|l| plain(&more, l),
        "all/in/cup_art",
        "all/in/h/in/table_art",
        [0.2, 5.8],
    );
    // In a part.
    let nodes = json!({"part": {"op": "part"}, "back": art(), "out": over(&["back", "part"])});
    let in_part = |list: &Json| {
        let part = two(json!({"h": group("table", 0.4), "all": over(&["h", "cup"]), "list": list}));
        (nodes.clone(), json!({"part": {"output": "all", "nodes": part}}))
    };
    check(&in_part, "part/cup_art", "part/h/in/table_art", [0.2, 5.8]);
    // A point a part has, on what a group in it shows.
    let part = json!({"output": "all", "points": {"top": {"on": "table", "at": [3, -10]}},
        "nodes": two(json!({"h": group("table", 0.4), "all": over(&["sky", "h"])}))});
    let nodes = two(json!({"part": {"op": "part"}, "out": over(&["part", "cup"]),
        "list": snap(json!([{"what": "cup", "to": "part.top"}]))}));
    let flat = laid(&film(nodes, json!({"part": part})));
    for t in [0.0, 5.5] {
        let top = lands(&flat, "part/h/in/table_art", [3.0, -10.0], t);
        assert!(far(lands(&flat, "cup_art", [0.0, 0.0], t), top) < 1e-6, "at {t}");
    }
}

/// A line of a `touch` is looked at once, where its things are shown, and not
/// where a shot or a group took them from.
#[test]
fn a_touch_is_looked_at_where_it_is_shown() {
    let list = touch(json!([{"what": "cup", "to": "table"}]));
    let held = snap(json!([{"what": "cup", "to": "table"}]));
    let found = |more: Json| {
        // (Held, it doesn't miss: that says nothing wherever it is.)
        let said = |list: &Json| said(two(with(more.clone(), json!({"list": list}))), json!({}));
        assert_eq!(said(&held), Vec::<String>::new(), "{more}");
        said(&list)
    };
    let both = json!({"both": over(&["table", "cup"]), "g": group("both", 0.3), "pic": over(&["sky", "g"])});
    let misses = "`cup` misses `table` by up to ";
    // A group in a shot, and in a group.
    let more = with(both.clone(), json!({"out": shots(&[("x", "pic"), ("y", "lamp")])}));
    one(&found(more), &["out/x/g/in/list#0: ", misses]);
    let more = with(
        both.clone(),
        json!({"all": group("pic", 0.1), "out": over(&["lamp", "all"])}),
    );
    one(&found(more), &["all/in/g/in/list#0: ", misses]);
    // Shots in a shot.
    let more = json!({"both": over(&["table", "cup"]), "scene": shots(&[("one", "both"), ("two", "lamp")]),
        "out": shots(&[("x", "scene"), ("y", "lamp")])});
    one(&found(more), &["out/x/scene/one/list#0: ", misses]);
    // A group, and shots, in a part.
    let nodes = json!({"part": {"op": "part"}, "back": art(), "out": over(&["back", "part"])});
    let in_part = |more: Json| {
        let said = |list: &Json| {
            let part = two(with(more.clone(), json!({"list": list})));
            said(nodes.clone(), json!({"part": {"output": "pic", "nodes": part}}))
        };
        assert_eq!(said(&held), Vec::<String>::new(), "{more}");
        said(&list)
    };
    one(&in_part(both.clone()), &["part/g/in/list#0: ", misses]);
    let more = json!({"both": over(&["table", "cup"]), "pic": shots(&[("x", "both"), ("y", "lamp")])});
    one(&in_part(more), &["part/pic/x/list#0: ", misses]);
    // Shown in two places, it is looked at in both.
    let more = with(
        both,
        json!({"pic": over(&["table", "cup", "g"]), "out": shots(&[("x", "pic"), ("y", "lamp")])}),
    );
    let two_of = found(more);
    assert!(
        two_of.len() == 2 && two_of.iter().all(|s| s.contains(misses)),
        "{two_of:?}"
    );
    // What nothing shows is still named.
    let hidden = "list#0: `what`: `cup` is not in the picture: nothing shows it";
    one(&found(json!({"out": over(&["sky", "table"])})), &[hidden]);
    one(
        &found(json!({"g": group("cup", 0.3), "out": over(&["sky", "table"])})),
        &[hidden],
    );
}

/// Messages call a line by its place in the list as it was written, though a
/// shot has only some of its lines.
#[test]
fn lines_keep_their_places_in_shots() {
    let lines = json!([
        {"what": "lamp", "to": [10, 10], "until": 1}, {"what": "cup", "to": "table", "until": 1},
        {"what": "lamp", "to": [20, 20], "from": 2}, {"what": "cup", "to": "table.nose", "from": 2},
        {"id": "last", "what": "cup", "to": "table.ear", "from": 2.5}]);
    let wrong = |at: &str| format!("{at}: `to`: `table_art` is a `path`: it has no ");
    for list in [snap, touch] {
        let more = json!({"one": over(&["sky", "lamp"]), "two": over(&["table", "cup"]), "list": list(lines.clone())});
        let found = said(
            two(with(more.clone(), json!({"out": shots(&[("x", "one"), ("y", "two")])}))),
            json!({}),
        );
        for at in ["out/y/list#3", "out/y/list#last"] {
            assert!(found.iter().any(|s| s.starts_with(&wrong(at))), "{at}: {found:?}");
        }
        assert!(
            !found.iter().any(|s| s.starts_with(&wrong("out/y/list#1"))),
            "{found:?}"
        );
        // With some in a group and some beside it, in a part.
        let part = two(with(more, json!({"g": group("two", 0.2), "all": over(&["one", "g"])})));
        let nodes = json!({"part": {"op": "part"}, "back": art(), "out": over(&["back", "part"])});
        let found = said(nodes, json!({"part": {"output": "all", "nodes": part}}));
        let at = wrong("part/g/in/list#3");
        assert_eq!(found.iter().filter(|s| s.starts_with(&at)).count(), 1, "{found:?}");
    }
}

/// What a part is given may be held by something around it, and the part
/// itself by a line in it: what is stuck to those goes along.
#[test]
fn what_is_held_can_be_held_on_to_through_a_part() {
    let cup = [0.0, 0.0];
    let at_table = |flat: &Flat, id: &str, t: f64| {
        let (at, table) = (lands(flat, id, cup, t), lands(flat, "table_art", [0.0, 0.0], t));
        assert!(far(at, table) < 1e-6, "{id} at {t}: {at:?} {table:?}");
    };
    // The cup is on the table, the part's lamp on the cup it is given.
    let part = json!({"output": "all", "inputs": ["thing"], "nodes": {
        "lamp": art(), "lamp_at": {"op": "transform", "inputs": {"source": "lamp"}, "params": {"anchor": [0, 0], "position": [5, 9]}},
        "all": over(&["$thing", "lamp_at"]), "list": snap(json!([{"what": "lamp_at", "to": "$thing"}]))}});
    let nodes = two(
        json!({"part": {"op": "part", "inputs": {"thing": "cup"}}, "out": over(&["table", "part"]),
        "list": snap(json!([{"what": "cup", "to": "table"}]))}),
    );
    let flat = laid(&film(nodes.clone(), json!({"part": part})));
    assert_eq!(said(nodes, json!({"part": part})), Vec::<String>::new());
    for t in [0.0, 2.5, 5.9] {
        at_table(&flat, "cup_art", t);
        at_table(&flat, "part/lamp", t);
    }
    // A part sticks what it is given to its own table.
    let part = json!({"output": "all", "inputs": ["thing"], "nodes": with(two(json!({})), json!({
        "all": over(&["table", "$thing"]), "list": snap(json!([{"what": "$thing", "to": "table"}]))}))});
    let nodes = two(json!({"part": {"op": "part", "inputs": {"thing": "cup"}}, "out": over(&["sky", "part"])}));
    let flat = laid(&film(nodes.clone(), json!({"part": part})));
    assert_eq!(said(nodes, json!({"part": part})), Vec::<String>::new());
    for t in [0.0, 2.5, 5.9] {
        let table = lands(&flat, "part/table_art", [0.0, 0.0], t);
        assert!(far(lands(&flat, "cup_art", cup, t), table) < 1e-6, "at {t}");
    }
    // A part that moves itself, and a cup stuck to it, by itself or by a point.
    for (to, points, off) in [
        ("part", json!({}), [0.0, 0.0]),
        ("part.top", json!({"top": [3, -10]}), [3.0, -10.0]),
        (
            "part.top",
            json!({"top": {"on": "lamp_at", "at": [3, -10]}}),
            [3.0, -10.0],
        ),
    ] {
        let part = json!({"output": "lamp_at", "points": points, "nodes": {
            "lamp": art(), "lamp_at": {"op": "transform", "inputs": {"source": "lamp"}, "params": {"anchor": [0, 0], "position": [5, 9]}},
            "list": snap(json!([{"what": "lamp_at", "to": {"keys": [[0, [700, 500]], [6, [900, 400]]]}}]))}});
        let nodes = two(json!({"part": {"op": "part"}, "out": over(&["part", "cup"]),
            "list": snap(json!([{"what": "cup", "to": to}]))}));
        let flat = laid(&film(nodes.clone(), json!({"part": part})));
        assert_eq!(said(nodes, json!({"part": part})), Vec::<String>::new());
        for t in [0.0, 3.0] {
            let there = lands(&flat, "part/lamp", off, t);
            let want = [700.0 + t / 6.0 * 200.0 + off[0], 500.0 - t / 6.0 * 100.0 + off[1]];
            assert!(far(there, want) < 1e-6, "{to} at {t}: {there:?}");
            assert!(far(lands(&flat, "cup_art", cup, t), there) < 1e-6, "{to} at {t}");
        }
    }
}

/// In a part, a line of a group or a shot may name what the part is given,
/// wherever the part shows that.
#[test]
fn a_group_in_a_part_knows_what_the_part_is_given() {
    let all = |layers: &[&str], more: Json| with(more, json!({"all": over(layers)}));
    let alone = json!({"g": group("lamp_at", 0.3)});
    for (shown, to, lamp) in [
        // Beside it, by a point of it too.
        (all(&["sky", "$thing", "g"], alone.clone()), "$thing", "part/g/in/lamp"),
        (all(&["sky", "$thing", "g"], alone), "$thing.top", "part/g/in/lamp"),
        // With it.
        (
            all(
                &["sky", "g"],
                json!({"pic": over(&["$thing", "lamp_at"]), "g": group("pic", 0.3)}),
            ),
            "$thing",
            "part/g/in/lamp",
        ),
        // In a group in a group, and in a shot.
        (
            all(
                &["$thing", "g"],
                json!({"h": group("lamp_at", 0.3), "pic": over(&["sky", "h"]), "g": group("pic", 0.1)}),
            ),
            "$thing",
            "part/g/in/h/in/lamp",
        ),
        (
            all(
                &["sky", "s"],
                json!({"pic": over(&["$thing", "lamp_at"]), "s": shots(&[("x", "pic")])}),
            ),
            "$thing.top",
            "part/s/x/lamp",
        ),
    ] {
        let parts = |list: Json| {
            let nodes = json!({"sky": art(), "lamp": art(), "lamp_at": {"op": "transform", "inputs": {"source": "lamp"},
                "params": {"anchor": [0, 0], "position": [5, 9]}}, "list": list});
            json!({"cups": {"output": "cup", "points": {"top": [0, -10]}, "nodes": two(json!({}))},
                "part": {"output": "all", "inputs": ["thing"], "nodes": with(nodes, shown.clone())}})
        };
        let nodes = json!({"given": {"op": "cups"}, "stood": {"op": "transform", "inputs": {"source": "given"}, "params": {
                "anchor": [0, 0], "position": {"keys": [[0, [40, 20]], [6, [300, 60]]]}}},
            "part": {"op": "part", "inputs": {"thing": "stood"}}, "back": art(), "out": over(&["back", "part"])});
        let held = parts(snap(json!([{"what": "lamp_at", "to": to}])));
        assert_eq!(said(nodes.clone(), held.clone()), Vec::<String>::new(), "{shown}");
        let flat = laid(&film(nodes.clone(), held));
        for t in [0.4, 2.9] {
            let thing = match to {
                "$thing" => lands(&flat, "given/cup", [0.0, 0.0], t),
                _ => lands(&flat, "given/cup_art", [0.0, -10.0], t),
            };
            let at = lands(&flat, lamp, [0.0, 0.0], t);
            assert!(far(at, thing) < 1e-6, "{shown} at {t}: {at:?} {thing:?}");
        }
        let free = said(nodes, parts(touch(json!([{"what": "lamp_at", "to": to}]))));
        one(&free, &[&format!("`lamp_at` misses `{to}` by up to ")]);
    }
}

/// A hand goes from a place its body leans to on to its own head: the body
/// gets up as the hand goes, without a step, and there the hand is on the head.
#[test]
fn a_body_gets_up_as_its_hand_goes_to_its_own_head() {
    let holds = json!([
        {"what": "man#hand_near", "to": [930, 560], "until": 1.3},
        {"what": "man#hand_near", "to": "man#head", "to_at": [60, -280], "from": 2.4, "before": 0.8, "until": 4}]);
    // (On a clock that is not the film's, too.)
    for timing in [json!({}), json!({"timing": {"offset": 0.7310585786300049}})] {
        let t0 = if timing.get("timing").is_some() {
            0.7310585786300049
        } else {
            0.0
        };
        let stood = json!({"op": "transform", "inputs": {"source": "man"}, "params": {"anchor": [0, 0], "position": [700, 900], "scale": 1.2}});
        let nodes = json!({"body": art(), "arm": art(), "hand": art(), "man": with(man(), timing), "stood": stood,
            "holds": snap(holds.clone()), "out": over(&["stood"])});
        let flat = laid(&film(nodes, json!({})));
        let torso = &flat.doc.nodes["man/torso"];
        let chain = flat.chains.get("man/torso").map_or(&[][..], |c| c);
        let lean = |t: f64| match ultrafast_graph::resolve_chain(chain, t) {
            Some(l) => torso.params["rotation"].eval(l).unwrap()[0],
            None => panic!("{t}"),
        };
        assert!(lean(1.0 + t0) > 8.0, "{}", lean(1.0 + t0));
        let all: Vec<f64> = (0..960).map(|k| lean(t0 + 0.5 + k as f64 / 240.0)).collect();
        let most = all.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
        assert!(most < 0.03 * lean(1.0 + t0), "{most}: {all:?}");
        for t in [2.5 + t0, 3.2 + t0] {
            assert!(lean(t).abs() < 0.2, "{}", lean(t));
            let hand = lands_by(&flat, "hand", "man/hand_near", [40.0, -190.0], t);
            let head = lands_by(&flat, "body", "man/head", [60.0, -280.0], t);
            assert!(far(hand, head) < 0.5, "{t}: {hand:?} {head:?}");
        }
    }
}

/// A hand on its own body lets go: the body doesn't begin to lean to where that
/// was. One that lets go of what it leaned to gets up.
#[test]
fn a_body_does_not_lean_to_where_its_own_hip_was() {
    for (to, most) in [
        // (Further from its shoulder than its arm is long.)
        (json!({"to": "man#torso", "to_at": [0, -130]}), 0.0),
        (json!({"to": [930, 560]}), 90.0),
    ] {
        let line = with(
            json!({"what": "man#hand_near", "from": 1, "until": 2, "after": 0.5}),
            to.clone(),
        );
        let stood = json!({"op": "transform", "inputs": {"source": "man"}, "params": {
            "anchor": [0, 0], "position": [700, 900], "scale": 1.2}});
        let nodes = json!({"body": art(), "arm": art(), "hand": art(), "man": man(), "stood": stood,
            "holds": snap(json!([line])), "out": over(&["stood"])});
        let flat = laid(&film(nodes, json!({})));
        let lean = |t: f64| flat.doc.nodes["man/torso"].params["rotation"].eval(t).unwrap()[0];
        let all: Vec<f64> = (0..960).map(|k| lean(k as f64 / 240.0)).collect();
        let big = all.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        let step = all.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
        assert!(
            big <= most + 1e-6 && step <= 0.05 * big + 1e-6,
            "{to}: {big} {step} {all:?}"
        );
        assert!(most == 0.0 || big > 8.0, "{to}: {big}");
        assert!(lean(2.6).abs() < 1e-6, "{to}: {}", lean(2.6));
    }
}

/// What a thing is stuck to may be shown in more than one place: the one drawn
/// on top counts, and the check says there is another.
#[test]
fn of_two_places_the_one_on_top_counts() {
    let at = |x: f64| json!({"op": "transform", "inputs": {"source": "table"}, "params": {"anchor": [0, 0], "position": [x, 40]}});
    let places = |more: Json| {
        let list = snap(json!([{"what": "cup", "to": "table"}]));
        with(two(json!({"left": at(-300.0), "right": at(300.0), "list": list})), more)
    };
    let camera = json!({"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 1}});
    let twelve = [
        "sky", "lamp", "left", "sky", "sky", "sky", "sky", "sky", "sky", "sky", "right", "cup",
    ];
    let layers: Vec<Json> = twelve.iter().map(|s| json!({"source": s})).collect();
    for (more, on) in [
        (
            json!({"world": {"op": "scene2d", "items": layers}, "out": camera}),
            "right",
        ),
        (json!({"out": over(&["sky", "left", "right", "cup"])}), "right"),
        (json!({"out": over(&["sky", "right", "left", "cup"])}), "left"),
        (json!({"out": over(&["cup", "right", "left"])}), "left"),
        // The eleventh layer is over the third.
        (json!({"out": over(&twelve)}), "right"),
        (
            json!({"both": {"op": "over", "inputs": {"fg": "left", "bg": "right"}}, "out": over(&["both", "cup"])}),
            "left",
        ),
        // However deep they are, where they part counts.
        (
            json!({"low": over(&["sky", "right"]), "high": over(&["left", "lamp"]), "out": over(&["low", "cup", "high"])}),
            "left",
        ),
        // The same, as a camera's layers, blended or not.
        (
            json!({"world": {"op": "scene2d", "items": [{"source": "cup"}, {"source": "right"}, {"source": "left"}]}, "out": camera}),
            "left",
        ),
        (
            json!({"world": {"op": "scene2d", "items": [
                {"source": "cup"}, {"source": "right", "mode": "screen"}, {"source": "left"}, {"source": "sky", "mode": "multiply"}]}, "out": camera}),
            "left",
        ),
        // Over its own shadow, in its own place: that is no other.
        (
            json!({"soft": {"op": "blur", "inputs": {"source": "left"}}, "out": over(&["soft", "table", "cup"])}),
            "",
        ),
    ] {
        let flat = laid(&film(places(more.clone()), json!({})));
        for t in [0.0, 2.5, 5.9] {
            let cup = lands(&flat, "cup_art", [0.0, 0.0], t);
            let table = match on {
                "" => [900.0 + 100.0 * t, 600.0 - 100.0 / 3.0 * t],
                on => lands_by(&flat, "table_art", on, [0.0, 0.0], t),
            };
            assert!(far(cup, table) < 1e-6, "{more} at {t}: {cup:?} {table:?}");
        }
        let twice = "list#0: `table` is shown in more than one place: `cup` goes by the one on top";
        if on.is_empty() {
            assert_eq!(said(places(more), json!({})), Vec::<String>::new());
            continue;
        }
        one(&said(places(more.clone()), json!({})), &[twice]);
        let touching = touch(json!([{"what": "cup", "to": "table"}]));
        let found = said(with(places(more), json!({"list": touching})), json!({}));
        assert!(found.len() == 2 && found[0].contains(twice), "{found:?}");
        assert!(found[1].contains("`cup` misses `table`"), "{found:?}");
    }
    // The one in the same picture counts, whatever is on top.
    let more = json!({"room": over(&["cup", "right"]), "out": over(&["room", "left"])});
    let flat = laid(&film(places(more.clone()), json!({})));
    for t in [0.0, 5.9] {
        let table = lands_by(&flat, "table_art", "right", [0.0, 0.0], t);
        assert!(far(lands(&flat, "cup_art", [0.0, 0.0], t), table) < 1e-6, "at {t}");
    }
    assert_eq!(said(places(more), json!({})), Vec::<String>::new());
    let more = json!({"room": over(&["cup", "right"]), "show": over(&["room", "left"]), "out": shots(&[("x", "show"), ("y", "lamp")])});
    let flat = laid(&film(places(more.clone()), json!({})));
    let table = lands_by(&flat, "out/x/table_art", "out/x/right", [0.0, 0.0], 1.0);
    assert!(far(lands(&flat, "out/x/cup_art", [0.0, 0.0], 1.0), table) < 1e-6);
    assert_eq!(said(places(more), json!({})), Vec::<String>::new());
    // Where that is shown twice, each is beside its own.
    let flip = json!({"op": "transform", "inputs": {"source": "both"}, "params": {"anchor": [0, 0], "position": [1900, 0], "scale": [-1, 1]}});
    let plain = json!({"op": "opacity", "inputs": {"source": "both"}, "params": {"opacity": 0.9}});
    for layers in [["flip", "plain"], ["plain", "flip"]] {
        let more = json!({"both": over(&["table", "cup"]), "flip": flip, "plain": plain, "out": over(&layers)});
        let flat = laid(&film(places(more.clone()), json!({})));
        for (t, by) in [(0.0, "flip"), (0.0, "plain"), (5.9, "flip"), (5.9, "plain")] {
            let of = |art: &str| lands_by(&flat, art, by, [0.0, 0.0], t);
            assert!(far(of("cup_art"), of("table_art")) < 1e-6, "{layers:?} by {by} at {t}");
        }
        assert_eq!(said(places(more), json!({})), Vec::<String>::new());
    }
    // Seen twice at one place, where the other's place isn't known, or when the
    // line doesn't count, there is nothing to say.
    let soft = json!({"soft": {"op": "blur", "inputs": {"source": "table"}}, "out": over(&["soft", "table", "cup"])});
    let still =
        json!({"op": "transform", "inputs": {"source": "table"}, "params": {"anchor": [0, 0], "position": [2, 3]}});
    let still = json!({"still": still, "out": over(&["still", "table", "cup"])});
    let bent = json!({"bent": {"op": "twirl", "inputs": {"source": "left"}}, "out": over(&["bent", "right", "cup"])});
    for more in [soft, still, bent] {
        assert_eq!(said(places(more), json!({})), Vec::<String>::new());
    }
    let more = |from: f64| {
        json!({"out": over(&["right", "late", "cup"]), "list": snap(json!([{"what": "cup", "to": "table", "until": 3, "then": "stay"}])),
            "late": {"op": "opacity", "inputs": {"source": "left"}, "params": {"opacity": {"keys": [[0, 0, "hold"], [from, 1]]}}}})
    };
    // (One that isn't seen then is not on top.)
    for (from, on) in [(4.0, "right"), (2.0, "left")] {
        let flat = laid(&film(places(more(from)), json!({})));
        let table = lands_by(&flat, "table_art", on, [0.0, 0.0], 1.0);
        assert!(far(lands(&flat, "cup_art", [0.0, 0.0], 1.0), table) < 1e-6, "{on}");
    }
    assert_eq!(said(places(more(4.0)), json!({})), Vec::<String>::new());
    // (Nor one that is seen only when what is stuck isn't.)
    let gone = json!({"list": snap(json!([{"what": "cup", "to": "table"}])), "out": over(&["right", "late", "there"]),
        "there": {"op": "opacity", "inputs": {"source": "cup"}, "params": {"opacity": {"keys": [[0, 1, "hold"], [3, 0]]}}}});
    let gone = places(with(more(4.0), gone));
    let flat = laid(&film(gone.clone(), json!({})));
    let table = lands_by(&flat, "table_art", "right", [0.0, 0.0], 1.0);
    assert!(far(lands(&flat, "cup_art", [0.0, 0.0], 1.0), table) < 1e-6);
    assert_eq!(said(gone, json!({})), Vec::<String>::new());
    one(
        &said(places(more(2.0)), json!({})),
        &["`table` is shown in more than one place"],
    );
}

/// A label over two cameras, one after the other: a line for each time goes by
/// the camera that is on then.
#[test]
fn a_label_goes_by_the_camera_that_is_on() {
    let camera = |zoom: f64, timing: Json| json!({"op": "camera2d", "inputs": {"scene": "world"}, "timing": timing, "params": {"look": [1000, 700], "zoom": zoom}});
    let nodes = |times: Json| {
        let lines = times.as_array().unwrap().iter();
        let lines: Vec<Json> = lines
            .map(|t| with(json!({"what": "label", "to": "man.hand_near"}), t.clone()))
            .collect();
        let more = json!({
            "sign": art(), "label": {"op": "transform", "inputs": {"source": "sign"}, "params": {"anchor": [0, 0], "position": [200, 200]}},
            "wide": camera(1.0, json!({"out": 3})), "close": camera(2.5, json!({"in": 3})),
            "out": over(&["wide", "close", "label"])});
        scene(snap(json!(lines)), more)
    };
    let two = nodes(json!([{"until": 3}, {"from": 3}]));
    let flat = laid(&film(two.clone(), json!({})));
    for (t, on) in [(0.0, "wide/"), (2.9, "wide/"), (3.0, "close/"), (5.5, "close/")] {
        let palm = lands_by(&flat, "hand", on, [40.0, -190.0], t);
        assert!(far(lands(&flat, "sign", [0.0, 0.0], t), palm) < 1e-6, "{on} at {t}");
    }
    assert_eq!(said(two, json!({})), Vec::<String>::new());
    one(
        &said(nodes(json!([{}])), json!({})),
        &["`man.hand_near` is shown in more than one place: `label` goes by the one on top"],
    );
}

/// A camera follows what is on two of its layers by the one on top, of those
/// that are seen.
#[test]
fn a_camera_follows_the_one_on_top() {
    let layer = |id: &str, source: &str, depth: f64| json!({"id": id, "source": source, "parallax": depth});
    let shade =
        json!({"op": "transform", "inputs": {"source": "stood"}, "params": {"anchor": [0, 0], "position": [-300, 40]}});
    let gone = json!({"op": "opacity", "inputs": {"source": "shade"}, "params": {"opacity": 0}});
    for (bottom, top, by, other) in [
        ("stood", "shade", "out/high", "out/low"),
        ("shade", "stood", "out/high", "out/low"),
        ("stood", "gone", "out/low", "out/high"),
    ] {
        let items = [layer("low", bottom, 1.0), layer("high", top, 1.4)];
        let more = json!({"shade": shade, "gone": gone, "world": {"op": "scene2d", "items": items}});
        let held = snap(json!([{"what": "out.look", "to": "man.hand_near"}]));
        let flat = laid(&film(scene(held, more), json!({})));
        for t in [0.0, 1.7, 4.0] {
            let seen = |layer: &str| lands_by(&flat, "hand", layer, [40.0, -190.0], t);
            assert!(far(seen(by), [960.0, 540.0]) < 1e-6, "{top} at {t}");
            assert!(far(seen(other), [960.0, 540.0]) > 100.0, "{top} at {t}");
        }
    }
}

/// A list written once holds in each shot that shows both things of a line. In
/// one that shows only what it moves, it counts for nothing.
#[test]
fn a_line_is_left_out_of_a_shot_without_its_other_end() {
    let own = [400.0, 300.0];
    let both = json!({"both": over(&["table", "cup"]), "alone": over(&["sky", "cup"]), "g": group("alone", 0.3)});
    for second in ["alone", "g", "cup"] {
        let nodes = |list: Json| {
            let more = json!({"list": list, "out": shots(&[("x", "both"), ("y", second)])});
            two(with(both.clone(), more))
        };
        let list = snap(json!([{"what": "cup", "to": "table"}]));
        assert_eq!(said(nodes(list.clone()), json!({})), Vec::<String>::new(), "{second}");
        let flat = laid(&film(nodes(list), json!({})));
        for t in [0.0, 2.5] {
            let table = lands(&flat, "out/x/table_art", [0.0, 0.0], t);
            assert!(
                far(lands(&flat, "out/x/cup_art", [0.0, 0.0], t), table) < 1e-6,
                "{second} at {t}"
            );
        }
        let inside = if second == "g" {
            "out/y/g/in/cup_art"
        } else {
            "out/y/cup_art"
        };
        for t in [3.4, 5.5] {
            assert!(far(lands(&flat, inside, [0.0, 0.0], t), own) < 1e-6, "{second} at {t}");
        }
        one(
            &said(nodes(touch(json!([{"what": "cup", "to": "table"}]))), json!({})),
            &["out/x/list#0: `cup` misses `table` by up to "],
        );
    }
    // A param has nothing else to go by there.
    let smoke = json!({"smoke": {"op": "smoke", "params": {"position": "table"}}, "both": over(&["table", "smoke"]),
        "alone": over(&["sky", "smoke"]), "out": shots(&[("x", "both"), ("y", "alone")])});
    let apart = "`table` is in the shot `x`, and the other end of the line is in the shot `y`";
    one(&said(two(smoke), json!({})), &["out/y/smoke", "`position`: ", apart]);
    // What is in the shot all the same, or around it, is said to be.
    let list = snap(json!([{"what": "cup", "to": "table"}]));
    let apart = json!({"h": group("cup", 0.3), "two": over(&["table", "h"]), "list": list,
        "out": shots(&[("x", "both"), ("y", "two")])});
    one(
        &said(two(with(both.clone(), apart)), json!({})),
        &["out/y/h/in/list#0: `to`: `table` is outside the group `h`"],
    );
    for (of, at) in [
        ([("x", "alone"), ("y", "lamp")], "x"),
        ([("x", "both"), ("y", "alone")], "y"),
        ([("x", "lamp"), ("in", "alone")], "in"),
    ] {
        let around = json!({"seq": shots(&of), "out": over(&["seq", "table"]), "list": list});
        let so = format!("seq/{at}/list#0: `to`: `table` is outside the shot `{at}`");
        one(&said(two(with(both.clone(), around)), json!({})), &[so.as_str()]);
    }
    let beside = json!({"seq": shots(&[("x", "both"), ("y", "alone")]), "h": group("table", 0.3),
        "out": over(&["seq", "h"]), "list": list});
    one(
        &said(two(with(both, beside)), json!({})),
        &[
            "seq/y/list#0: `to`: `table` is in ",
            "the group `h`",
            "the shot `x`",
            "the other end of the line is in the shot `y`",
        ],
    );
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
    // (Where they are depends on which is asked for first.)
    let (flat, bad) = lay_for(None, &film(nodes, json!({})));
    assert!(bad.is_empty(), "{bad:?}");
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
    // Taken from 120 px away, at once: the hand gets there first.
    let at_once = json!([{"what": "cup_at", "to": "man.hand_near", "from": 2}]);
    assert_eq!(said(nodes(at_once), json!({})), Vec::<String>::new());
    // Out of its reach, it jumps.
    let mut far = nodes(json!([{"what": "cup_at", "to": "man.hand_near", "from": 2}]));
    far["cup_at"]["params"]["position"] = json!([1500, 300]);
    let found = said(far, json!({}));
    assert!(
        found
            .iter()
            .any(|m| m.contains("`cup_at` jumps") && m.contains("as it is taken to `man.hand_near` at 2.0 s")),
        "{found:?}"
    );
    // So it does under a layer or a shadow that is faded away (an evening's
    // light by day), and not where all of it is.
    let among = |more: Json| {
        let mut n = nodes(json!([{"what": "cup_at", "to": "man.hand_near", "from": 2}]));
        n["cup_at"]["params"]["position"] = json!([1500, 300]);
        let sides = json!({"in": {"op": "over", "inputs": ["man", "cup_at"]}});
        let found = said(with(with(n, sides), more), json!({}));
        found.iter().any(|m| m.contains("`cup_at` jumps"))
    };
    let layers = json!({"bg": "in", "fg": "light"});
    for (top, seen) in [
        (json!({"op": "blend", "inputs": layers}), true),
        (json!({"op": "over", "inputs": layers}), true),
        (json!({"op": "drop_shadow", "inputs": {"source": "in"}}), true),
        (json!({"op": "over", "inputs": {"bg": "light", "fg": "in"}}), false),
        (json!({"op": "opacity", "inputs": {"source": "in"}}), false),
    ] {
        let out = with(top.clone(), json!({"params": {"opacity": 0}}));
        assert_eq!(among(json!({"light": art(), "out": out})), seen, "{top}");
    }
    // Lit twice, for the day and the evening, it is seen while one of them is.
    let turns = |from: i32, to: i32| json!({"keys": [[0, from], [1, to]]});
    for (day, evening, seen) in [
        (json!(1), json!(0), true),
        (json!(0), json!(1), true),
        (turns(1, 0), turns(0, 1), true),
        (turns(1, 0), json!(0), false),
        (json!(0), turns(1, 0), false),
    ] {
        let lit = |by: &Json| json!({"op": "opacity", "inputs": {"source": "in"}, "params": {"opacity": by}});
        let out = json!({"op": "over", "inputs": ["day", "evening"]});
        let all = json!({"day": lit(&day), "evening": lit(&evening), "out": out});
        assert_eq!(among(all), seen, "{day} {evening}");
    }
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

/// A room shows who is in it once more, in its polished floor and in the shades
/// they cast, without all they touch: those are no second place, and no second
/// camera.
#[test]
fn a_shadow_and_a_mirror_image_have_nothing_to_say() {
    let again = |source: &str, position: Json, scale: Json| {
        json!({"op": "transform", "inputs": {"source": source},
            "params": {"anchor": [0, 0], "position": position, "scale": scale}})
    };
    let holds = json!([
        {"what": "man.hand_near", "to": "lamp_at", "until": 2},
        {"what": "cup_at", "at": [0, -8], "to": "man.hand_near", "from": 3, "before": 0.5}]);
    let nodes = with(
        scene(snap(holds), json!({})),
        json!({
            "lamp": art(), "lamp_at": again("lamp", json!([830, 640]), json!([1, 1])),
            "crew": over(&["stood"]), "there": {"op": "opacity", "inputs": {"source": "crew"}, "params": {"opacity": 0.9}},
            "floor": again("crew", json!([0, 1800]), json!([1, -1])),
            "shade": again("crew", json!([60, 300]), json!([1.2, 0.7])),
            "wall": {"op": "mask", "inputs": {"source": "lamp", "matte": "shade"}},
            "out": over(&["floor", "wall", "there", "lamp_at", "cup_at"]),
        }),
    );
    let flat = laid(&film(nodes.clone(), json!({})));
    let lamp = lands_by(&flat, "lamp", "lamp_at", [0.0, 0.0], 1.0);
    let hand = lands_by(&flat, "hand", "there", [40.0, -190.0], 1.0);
    assert!(far(hand, lamp) < 0.5, "{hand:?} {lamp:?}");
    assert_eq!(said(nodes, json!({})), Vec::<String>::new());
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
    assert!(
        found
            .iter()
            .any(|m| m.contains("there is no `lgo`") && m.contains("did you mean `log`?")),
        "{found:?}"
    );
}

/// Whatever it does with it, wherever it is told to go, and whoever draws it.
#[test]
fn a_thing_that_is_nowhere_is_said_once() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let parts = json!({"person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}}});
    for (acts, at, says) in [
        (
            json!([{"do": "pick_up", "what": "lgo", "at": 2}]),
            "pick_up@2",
            "`what`: there is no `lgo`",
        ),
        (
            json!([{"do": "pick_up", "what": "lgo", "at": 2, "to": [590, 790]}]),
            "pick_up@2",
            "`what`: there is no `lgo`",
        ),
        (
            json!([{"do": "put_down", "id": "down", "what": "lgo.grip", "at": 3, "to": [640, 690]}]),
            "down",
            "`what`: there is no `lgo`",
        ),
        (
            json!([{"do": "throw", "what": "lgo", "at": 3, "to": [900, 500]}]),
            "throw@3",
            "`what`: there is no `lgo`",
        ),
        (
            json!([{"do": "put_down", "at": 3, "to": "tabel"}]),
            "put_down@3",
            "`to`: there is no `tabel`",
        ),
    ] {
        for part in [false, true] {
            let (man, at) = match part {
                true => (
                    json!({"op": "person", "params": {"position": [500, 800]}, "items": acts}),
                    format!("man/figure#{at}: {says}"),
                ),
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
    (
        nodes,
        json!({"person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}}}),
    )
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
                    let at = if part {
                        "out/y/man/figure#take"
                    } else {
                        "out/y/man#take"
                    };
                    one(&found, &[at, "`what`: `log` is not in this shot", when]);
                }
            }
            // One that is nowhere is said, whatever is shown of it.
            let (nodes, parts) = alone_in_another(&acts("lgo"), &y, part, man.clone());
            let found = said(nodes, parts);
            let says = |at: &str| {
                found
                    .iter()
                    .any(|m| m.starts_with(at) && m.contains("there is no `lgo`"))
            };
            assert!(says("out/x/man") && says("out/y/man"), "{y} {man} {part}: {found:?}");
        }
    }
}

/// Beside the group a figure is in, a thing is in the picture and still out of
/// its reach.
#[test]
fn a_figure_in_a_group_is_told_that_the_thing_is_outside_it() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    for (act, at) in [
        (
            json!({"do": "pick_up", "what": "log", "at": 2}),
            "man#pick_up@2: `what`",
        ),
        (json!({"do": "sit", "to": "log", "at": 2}), "man#sit@2: `to`"),
    ] {
        let nodes = json!({"dot": dot, "man": person(json!([500, 800]), json!([act])),
            "log": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": [590, 790]}},
            "g": {"op": "group", "inputs": {"source": "man"}},
            "out": {"op": "over", "inputs": ["log", "g"]}});
        let outside = "`log` is outside the group `g`, and the other end of the line is in it: put both in one group";
        one(&said(nodes, json!({})), &[at, outside]);
    }
}

/// The same of everything else that goes somewhere.
#[test]
fn what_is_done_with_a_thing_in_another_shot_counts_where_it_is_seen() {
    let (early, late, shown) = (
        json!({"duration": 1}),
        json!({"duration": 1, "from": 5.2}),
        json!({"duration": 3}),
    );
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
    let (nodes, parts) = alone_in_another(
        &json!([{"do": "throw", "at": 2, "to": "log"}]),
        &shown,
        false,
        json!({}),
    );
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
                let (mut fonts, mut kept, mut diagnostics) =
                    (crate::geom::Fonts::new(), Default::default(), Vec::new());
                let mut x = crate::expand::Expander {
                    device: None,
                    base_dir: Path::new("."),
                    fonts: &mut fonts,
                    kept: &mut kept,
                    diagnostics: &mut diagnostics,
                    found: Some(&mut Default::default()),
                };
                x.laid_out(&doc).unwrap()
            };
            // (Every number is known: one that isn't is worked out again for
            // each bone.)
            let movers = holds.iter().flat_map(|h| &h.movers);
            let known = { movers }.all(|m| m.numbers.solved().is_some());
            (flat, known)
        };
        let (dot, bone) = match part {
            true => ("man/dot", "man/figure/"),
            false => ("dot", "man/"),
        };
        let at = |f: &Flat, shot: &str, b: &str, t: f64| {
            lands_by(
                f,
                &format!("out/{shot}/{dot}"),
                &format!("out/{shot}/{bone}{b}"),
                [0.0, -176.0],
                t,
            )
        };
        let ((before, known), (after, known_after)) = (
            of(&acts, json!({"duration": 1})),
            of(&acts, json!({"duration": 2, "from": 4})),
        );
        assert!(known && known_after, "{part}");
        let (idle, _) = of(&json!([]), json!({"duration": 1}));
        for b in ["hand_near", "hand_far", "shin_near", "torso"] {
            for k in 0..60 {
                let t = 3.0 + k as f64 / 60.0;
                assert!(
                    far(at(&before, "y", b, t), at(&idle, "y", b, t)) < 1e-6,
                    "{part} {b} at {t}"
                );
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
    let hand = |who: &str, t: f64| {
        lands_by(
            &f,
            &format!("{who}/dot"),
            &format!("{who}/figure/hand_near"),
            [0.0, -176.0],
            t,
        )
    };
    for t in [1.0, 1.7, 2.5, 2.9] {
        assert!(
            far(ball(t), hand("man", t)) < 0.1,
            "at {t}: {:?} {:?}",
            ball(t),
            hand("man", t)
        );
    }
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
    assert!(
        found
            .iter()
            .any(|m| m.contains("there is no `lgo` (did you mean `log`?)")),
        "{found:?}"
    );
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
            assert!(
                far(grip(t), palm(t)) < 0.1,
                "{thing} at {t}: {:?} {:?}",
                grip(t),
                palm(t)
            );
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
            let is = [
                far(grip(0.5), [540.0, 772.0]) < 0.1,
                far(grip(3.6), [1100.0, 560.0]) < 1.0,
                far(grip(5.0), [1100.0, 560.0]) < 1.0,
            ];
            let high = grip(3.3)[1] < 560.0;
            landed.push((part, thing, is, high));
        }
    }
    let wrong: Vec<_> = landed
        .iter()
        .filter(|(.., is, high)| *is != [true; 3] || !high)
        .collect();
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

/// A hand that reaches somewhere by itself is taken from there and let go to
/// there, and goes from one line to the next, without a jump: the place it goes
/// to and the point of it that gets there change together.
#[test]
fn a_hand_changes_what_it_holds_without_a_jump() {
    let nodes = |told: Json, lines: Json| {
        let man = with(man(), json!({"params": with(json!({"position": [700, 900]}), told)}));
        json!({"body": art(), "arm": art(), "hand": art(), "cup": art(), "man": man,
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [815, 640]}},
            "out": over(&["man", "cup_at"]), "holds": snap(lines)})
    };
    let line = |more: Json| with(json!({"what": "man.hand_near", "to": "cup_at"}), more);
    let once = json!([line(json!({"from": 2, "until": 3, "before": 1, "after": 1}))]);
    let own = json!({"reach_arm_near": [790, 670]});
    let elsewhere = json!({"reach_arm_near": [790, 670], "reach_at_arm_near": [66, -176]});
    let fading = json!({"reach_arm_near": [760, 690], "reach_mix_arm_near": {"keys": [[0, 1], [0.8, 1], [1.4, 0], [3.2, 0], [3.8, 1]]}});
    let turned = json!({"reach_arm_near": [790, 670], "turn_hand_near": {"keys": [[0, 0], [6, 40]]}});
    // From one line to the next: another point, or another bone.
    let two = |first: Json, second: Json| {
        let first = line(with(json!({"until": 2, "after": 0.5}), first));
        json!([first, line(with(json!({"from": 3, "before": 0.6}), second))])
    };
    let (plain, bent) = (json!({}), json!({"turn_hand_near": 70}));
    let (palm_at, fore) = (
        json!({"at": [66, -176]}),
        json!({"what": "man.fore_near", "at": [58, -240]}),
    );
    for (told, lines) in [
        (own.clone(), once.clone()),
        (elsewhere, once.clone()),
        (fading, once.clone()),
        (turned, once.clone()),
        (plain.clone(), once),
        (plain.clone(), two(plain.clone(), palm_at)),
        (bent.clone(), two(plain.clone(), fore.clone())),
        (bent, two(fore, plain.clone())),
        (own, two(plain, json!({"what": "man.fore_near"}))),
    ] {
        let flat = laid(&film(nodes(told.clone(), lines.clone()), json!({})));
        for p in [[40.0, -200.0], [40.0, -190.0], [66.0, -176.0]] {
            for k in 0..359 {
                let hand = |f: f64| lands(&flat, "hand", p, (k as f64 + f) / 60.0);
                let whole = far(hand(0.0), hand(1.0));
                if whole < 1.0 {
                    continue;
                }
                // (A jump stays as long when the time is shorter.)
                let part = |f: i32| far(hand(f as f64 / 16.0), hand((f + 1) as f64 / 16.0));
                let most = (0..16).map(part).fold(0.0, f64::max);
                assert!(
                    most < 0.4 * whole,
                    "{told} {lines}: {most} of {whole} px at {}",
                    k as f64 / 60.0
                );
            }
        }
        // Held, it is there.
        for t in [2.0, 2.9] {
            if lines[0]["from"] == json!(2) {
                assert!(far(palm(&flat, t), [815.0, 640.0]) < 1e-6, "{told} at {t}");
            }
        }
    }
    // By itself, it brings what it is told to.
    let wrist = |told: Json, t: f64, p: P| {
        let lines = json!([line(json!({"from": 2, "until": 3}))]);
        lands(&laid(&film(nodes(told, lines), json!({}))), "hand", p, t)
    };
    for t in [0.5, 3.5] {
        let own = json!({"reach_arm_near": [790, 670]});
        assert!(far(wrist(own.clone(), t, [40.0, -200.0]), [790.0, 670.0]) < 1e-6);
        let told = with(own, json!({"reach_at_arm_near": [66, -176]}));
        assert!(far(wrist(told, t, [66.0, -176.0]), [790.0, 670.0]) < 1e-6);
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

/// The frame a hold begins in opens before it does: until then a hand or a cup
/// on its way there goes on from where the frame before left it.
#[test]
fn a_frame_a_hold_begins_in_is_on_the_way_until_then() {
    let nodes = |lines: Json| {
        json!({"body": art(), "arm": art(), "hand": art(), "cup": art(),
            "man": with(man(), json!({"params": {"position": [700, 900]}})),
            "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [815, 640]}},
            "out": over(&["man", "cup_at"]), "holds": snap(lines)})
    };
    // (Both begin on a frame and take 0.2 s to get there.)
    let hand = json!([{"what": "man.hand_near", "to": "cup_at", "from": 2, "until": 3, "before": 0.2}]);
    let cup = json!([{"what": "cup_at", "to": "man.hand_near", "from": 2, "until": 3, "before": 0.2}]);
    for (lines, id, p) in [(hand, "hand", [40.0, -190.0]), (cup, "cup", [0.0, 0.0])] {
        let flat = laid(&film(nodes(lines.clone()), json!({})));
        let at = |t: f64| lands(&flat, id, p, t);
        let there = |t: f64| match id {
            "hand" => far(at(t), [815.0, 640.0]),
            _ => far(at(t), palm(&flat, t)),
        };
        // The frame at 2 s opens half a frame before it.
        let opens = 2.0 - 0.5 / 60.0;
        let (a, b) = (at(opens - 1e-6), at(opens + 1e-6));
        assert!(far(a, b) < 1e-3, "{lines}: {a:?} {b:?}");
        assert!(there(opens + 1e-6) > 0.1 && there(2.0) < 1e-3, "{lines}");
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

/// A figure inside a part (a pack's person, say) told by the part's own param
/// to reach too far says so, with nothing else in the film to look at.
#[test]
fn a_figure_in_a_part_says_when_it_cant_reach() {
    let parts = json!({"person": {"output": "figure", "rest": "figure",
        "nodes": {"body": art(), "arm": art(), "hand": art(), "figure": man()}}});
    let nodes = |to: Json| {
        json!({"who": {"op": "person", "params": {"position": [700, 900], "reach_arm_near": to}},
            "out": {"op": "over", "inputs": ["who"]}})
    };
    assert_eq!(said(nodes(json!([790, 660])), parts.clone()), Vec::<String>::new());
    let far = json!({"keys": [[0, [790, 660]], [6, [790, 100]]]});
    let found = said(nodes(far), parts);
    // (Named by the node the film wrote.)
    one(
        &found,
        &["who: `arm_near` can't reach as far as it is told", " px short from "],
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

/// A transform is stuck by the point of what it shows that it puts at its
/// `position`: its anchor, when it says one.
#[test]
fn a_transform_is_stuck_by_its_anchor() {
    let bar = json!({"op": "path", "params": {"d": "M0 -10h200v20h-200Z", "fill": "#ffffff"}});
    for (anchor, end) in [(json!([200, 0]), [200.0, 0.0]), (json!([0, 0]), [0.0, 0.0])] {
        let nodes = json!({"bar": bar,
            "bar_at": {"op": "transform", "inputs": {"source": "bar"}, "params": {"anchor": anchor, "position": [0, 0]}},
            "out": {"op": "over", "inputs": ["bar_at"]},
            "holds": snap(json!([{"what": "bar_at", "to": [540, 960]}]))});
        let f = laid(&film(nodes, json!({})));
        assert!(far(lands(&f, "bar", end, 1.0), [540.0, 960.0]) < 0.01, "{anchor}");
    }
    // Without one, by what it shows's own (0, 0), as before.
    let nodes = json!({"bar": bar,
        "bar_at": {"op": "transform", "inputs": {"source": "bar"}, "params": {"position": [300, 300]}},
        "out": {"op": "over", "inputs": ["bar_at"]},
        "holds": snap(json!([{"what": "bar_at", "to": [540, 960]}]))});
    let f = laid(&film(nodes, json!({})));
    assert!(far(lands(&f, "bar", [0.0, 0.0], 1.0), [540.0, 960.0]) < 0.01);
}

/// A part that is a person, and one that is a cup with a point to hold it by.
fn person_and_cup() -> Json {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    json!({"person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}},
        "cup": {"output": "c", "points": {"grip": [0, -2]}, "nodes": {"c": {"op": "shape", "params": {"size": [6, 6]}}}}})
}

/// A hand goes to a place that is said in px where nothing in the film has a name,
/// too; and one too far for it is told.
#[test]
fn a_hand_goes_to_a_place_where_nothing_is_named() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let person_and_cup = person_and_cup();
    for (does, part) in [("bring", false), ("touch", false), ("bring", true), ("touch", true)] {
        let film = |to: Json| {
            let acts = json!([{"do": does, "to": to, "at": 2, "until": 4}]);
            let man = match part {
                true => json!({"op": "person", "params": {"position": [500, 800]}, "items": acts}),
                false => person(json!([500, 800]), acts),
            };
            film(
                json!({"dot": dot, "man": man, "out": {"op": "over", "inputs": ["man"]}}),
                person_and_cup.clone(),
            )
        };
        let (at, bone) = match part {
            true => ("man/dot", "man/figure/hand_near"),
            false => ("dot", "man/hand_near"),
        };
        let near = film(json!([560, 520]));
        let flat = laid(&near);
        let hand = |t: f64| lands_by(&flat, at, bone, [0.0, -176.0], t);
        assert!(far(hand(0.5), [500.0, 624.0]) < 8.0, "{does} {part}: {:?}", hand(0.5));
        for t in [2.0, 3.0, 4.0] {
            assert!(
                far(hand(t), [560.0, 520.0]) < 0.5,
                "{does} {part} at {t}: {:?}",
                hand(t)
            );
        }
        let said = |doc: &Document| misses(doc, Path::new("."));
        assert_eq!(said(&near), [], "{does} {part}");
        let short = said(&film(json!([900, 520])));
        assert!(
            short.len() == 1 && short[0].node.starts_with("man"),
            "{does} {part}: {short:?}"
        );
    }
}

/// Who is to go where there is nothing is told so, and is there as if nobody
/// had asked: not at the frame's corner.
#[test]
fn a_figure_that_is_sent_nowhere_stays_where_it_is() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let shot = |acts: Json| {
        film(
            json!({"dot": dot, "man": person(json!([500, 800]), acts), "log": dot,
                "seat": {"op": "transform", "inputs": {"source": "dot"}, "params": {"position": [900, 700]}},
                "out": {"op": "over", "inputs": ["man", "log"]}}),
            json!({}),
        )
    };
    let hand = |flat: &Flat, t: f64| lands_by(flat, "dot", "man/hand_near", [0.0, -176.0], t);
    let alone = laid(&shot(json!([{"do": "bring", "to": [560, 520], "at": 3}])));
    assert!(far(hand(&alone, 3.0), [560.0, 520.0]) < 0.5, "{:?}", hand(&alone, 3.0));
    for (act, said) in [
        (
            json!({"do": "walk", "to": "nowhere", "at": 1}),
            "`to`: there is no `nowhere`",
        ),
        (json!({"do": "sit", "to": "nowhere"}), "`to`: there is no `nowhere`"),
        (
            json!({"do": "pick_up", "what": "nothing", "at": 1}),
            "`what`: there is no `nothing`",
        ),
        // (There is one that nothing shows.)
        (
            json!({"do": "sit", "to": "seat", "at": 1}),
            "`seat` is not in the picture",
        ),
    ] {
        let doc = shot(json!([act, {"do": "bring", "to": [560, 520], "at": 3}]));
        let (flat, bad) = lay(&doc);
        assert!(bad.len() == 1 && bad[0].contains(said), "{bad:?}");
        for t in [0.0, 0.8, 1.5, 3.0, 4.0] {
            let (is, was) = (hand(&flat, t), hand(&alone, t));
            assert!(far(is, was) < 1e-6, "{act} at {t}: {is:?}, not {was:?}");
        }
        let found = misses(&doc, Path::new("."));
        assert!(found.len() == 1 && found[0].message.contains(said), "{found:?}");
    }
}

/// What a figure does goes as well in a shot of a film's sequence, and in a
/// cut-in (a second camera on the same scene).
#[test]
fn what_a_figure_does_goes_in_shots_in_a_film_and_in_cut_ins() {
    let man = json!({"op": "person", "params": {"position": [500, 800]}, "items": [{"do": "pick_up", "what": "cup.grip", "at": 1}]});
    let cup = json!({"op": "cup"});
    let cup_at =
        json!({"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [545, 560]}});
    let shot = |source: &str| json!({"op": "sequence", "items": [{"source": source, "duration": 2}]});
    let mut nested =
        json!({"man": man, "cup": cup, "cup_at": cup_at, "all": {"op": "over", "inputs": ["man", "cup_at"]}});
    nested["shot"] = shot("all");
    nested["out"] = shot("shot");
    assert_eq!(said(nested, person_and_cup()), Vec::<String>::new());
    let cut_in = json!({"man": man, "cup": cup, "cup_at": cup_at,
        "world": {"op": "scene2d", "items": [{"source": "cup_at"}, {"source": "man"}]},
        "a": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 1}},
        "b": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 2, "look": [520, 650]}},
        "shot": {"op": "sequence", "items": [{"source": "a", "duration": 0.5}, {"source": "b", "duration": 1.5, "from": 0.5}]},
        "out": {"op": "sequence", "items": [{"id": "X", "source": "shot", "duration": 2}]}});
    assert_eq!(said(cut_in, person_and_cup()), Vec::<String>::new());
}

/// A hand gets to what it is to take, and brings it to where it is left,
/// whatever else its arm was told: nothing jumps. Its own reach, after,
/// brings the point things hang from.
#[test]
fn a_hand_gets_to_what_it_takes_and_brings_it_where_it_is_left() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let nodes = json!({"dot": dot, "cup": dot,
        "man": with(person(json!([500, 800]), json!([])), json!({"params": {"position": [500, 800], "gait": "idle",
            "reach_arm_near": {"keys": [[0, [470, 640]], [6, [480, 650]]]}}})),
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [560, 690]}},
        "out": {"op": "over", "inputs": ["man", "cup_at"]},
        "holds": snap(json!([
            {"what": "cup_at", "to": "man#hand_near", "from": 2, "until": 4, "offset": [6, 0]},
            {"what": "cup_at", "to": [600, 650], "from": 4}]))});
    let f = laid(&film(nodes.clone(), json!({})));
    let cup = |t: f64| lands(&f, "cup", [0.0, 0.0], t);
    // As it is taken and as it is left it moves no more than either side.
    for t in [2.0, 4.0] {
        let at = |k: f64| cup(t + k / 60.0);
        let (step, usual) = (
            far(at(-1.0), at(0.0)),
            far(at(-2.0), at(-1.0)).max(far(at(0.0), at(1.0))),
        );
        assert!(step < 1.5 * usual + 0.5, "at {t}: {step} px against {usual}");
    }
    assert!(far(cup(1.0), [560.0, 690.0]) < 0.01);
    assert!(far(cup(5.0), [600.0, 650.0]) < 0.01);
    assert_eq!(said(nodes, json!({})), Vec::<String>::new());
}

/// A thing held by one of its points and left by another is brought so that
/// the second gets where it is left: it doesn't jump by the space between
/// them. Points written by `at`, and a part's own points, the same.
#[test]
fn a_thing_left_by_another_point_than_it_was_held_by_does_not_jump() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let bag = json!({"bag": {"output": "b", "params": {"position": [0, 0]}, "points": {"grip": [0, -30], "foot": [0, 0]},
        "nodes": {"dot": dot, "b": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": "$position"}}}}});
    let man = with(
        person(json!([500, 800]), json!([])),
        json!({"params": {"position": [500, 800], "gait": "idle"}}),
    );
    let lines = [
        (
            json!({"what": "cup_at", "at": [0, -30], "to": "man#hand_near", "from": 2, "until": 4}),
            json!({"what": "cup_at", "to": [600, 650], "from": 4}),
            "cup",
        ),
        (
            json!({"what": "cup_at.grip", "to": "man#hand_near", "from": 2, "until": 4}),
            json!({"what": "cup_at.foot", "to": [600, 650], "from": 4}),
            "cup_at/dot",
        ),
    ];
    for (held, left, drawn) in lines {
        let cup = match drawn {
            "cup" => {
                json!({"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [530, 650]}})
            }
            _ => json!({"op": "bag", "params": {"position": [530, 650]}}),
        };
        let nodes = json!({"dot": dot, "cup": dot, "man": man, "cup_at": cup,
            "out": {"op": "over", "inputs": ["man", "cup_at"]},
            "holds": snap(json!([held, left]))});
        let f = laid(&film(nodes.clone(), bag.clone()));
        let at = |t: f64| lands(&f, drawn, [0.0, 0.0], t);
        let (step, usual) = (
            far(at(4.0 - 1.0 / 60.0), at(4.0)),
            far(at(4.0 - 2.0 / 60.0), at(4.0 - 1.0 / 60.0)).max(far(at(4.0), at(4.0 + 1.0 / 60.0))),
        );
        assert!(step < 1.5 * usual + 0.5, "{drawn}: {step} px against {usual}");
        assert!(far(at(5.0), [600.0, 650.0]) < 0.01, "{drawn}: {:?}", at(5.0));
        assert_eq!(said(nodes, bag.clone()), Vec::<String>::new(), "{drawn}");
    }
}

/// A thing a hand still holds that a later line puts somewhere takes the hand
/// with it, and the hand stays on it while both lines hold.
#[test]
fn a_hand_goes_with_what_it_holds_when_that_is_put_somewhere() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let man = with(
        person(json!([500, 800]), json!([])),
        json!({"params": {"position": [500, 800], "gait": "idle"}}),
    );
    let nodes = json!({"dot": dot, "cup": dot, "man": man,
        "cup_at": {"op": "transform", "inputs": {"source": "cup"}, "params": {"anchor": [0, 0], "position": [530, 650]}},
        "out": {"op": "over", "inputs": ["man", "cup_at"]},
        "holds": snap(json!([
            {"what": "cup_at", "to": "man#hand_near"},
            {"what": "cup_at", "to": [580, 660], "from": 2}]))});
    let f = laid(&film(nodes.clone(), json!({})));
    let cup = |t: f64| lands(&f, "cup", [0.0, 0.0], t);
    let hand = |t: f64| lands_by(&f, "dot", "man/hand_near", [0.0, -176.0], t);
    let at = |t: f64| cup(t);
    let (step, usual) = (
        far(at(2.0 - 1.0 / 60.0), at(2.0)),
        far(at(2.0 - 2.0 / 60.0), at(2.0 - 1.0 / 60.0)).max(far(at(2.0), at(2.0 + 1.0 / 60.0))),
    );
    assert!(step < 1.5 * usual + 0.5, "{step} px against {usual}");
    for t in [3.0, 5.0] {
        assert!(far(cup(t), [580.0, 660.0]) < 0.01, "{:?}", cup(t));
        assert!(
            far(hand(t), cup(t)) < 0.5,
            "at {t}: hand {:?}, cup {:?}",
            hand(t),
            cup(t)
        );
    }
    assert_eq!(said(nodes, json!({})), Vec::<String>::new());
}

/// A walking figure whose hand holds something doesn't swing that arm.
#[test]
fn an_arm_that_holds_something_does_not_swing_as_it_walks() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let walks = json!({"gait": "walk", "travel": {"keys": [[0, 0, "linear"], [6, 900]]}});
    let mut man = with(person(json!([300, 800]), json!([])), json!({"params": walks}));
    man["params"]["position"] = json!([300, 800]);
    man["items"][6]["swing"] = json!(24);
    man["items"][9]["swing"] = json!(-24);
    let nodes = |holds: bool| {
        let mut n = json!({"dot": dot, "cup": dot, "man": man, "out": {"op": "over", "inputs": ["man", "cup"]}});
        if holds {
            n["holds"] = snap(json!([{"what": "cup", "to": "man#hand_near"}]));
        }
        n
    };
    let swings = |holds: bool| {
        let f = laid(&film(nodes(holds), json!({})));
        let hand = |t: f64| lands_by(&f, "dot", "man/hand_near", [0.0, -176.0], t);
        let shoulder = |t: f64| lands_by(&f, "dot", "man/arm_near", [0.0, -300.0], t);
        let x: Vec<f64> = (0..120)
            .map(|k| 2.0 + k as f64 / 60.0)
            .map(|t| hand(t)[0] - shoulder(t)[0])
            .collect();
        x.iter().fold(f64::MIN, |a, b| a.max(*b)) - x.iter().fold(f64::MAX, |a, b| a.min(*b))
    };
    let (free, held) = (swings(false), swings(true));
    assert!(free > 10.0 && held < 1.0, "{free} {held}");
}

/// A stick its holder walks with is set down with the foot of the other side and
/// stays there as long as that does, off the ground in between; it leans over its
/// foot, its hand on it by its grip. Any other staff goes along upright.
#[test]
fn a_walking_stick_is_set_down_and_passed() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    for (side, hand, held, on) in [
        (1.0, "near", "staff.stick", true),
        (-1.0, "near", "staff.stick", true),
        (1.0, "far", "staff.stick", true),
        (1.0, "near", "staff", false),
    ] {
        let walks = json!({"params": {"flip": side < 0.0, "gait": "walk", "position": [900.0 - 400.0 * side, 800],
            "travel": {"keys": [[0, 0, "linear"], [6, 900.0 * side]]}}});
        let man = with(person(json!([0, 800]), json!([])), walks);
        let stick = json!({"output": "c", "nodes": {"c": art()}, "held": held,
            "points": {"grip": {"at": [0, -205], "angle": -90}, "foot": [0, 0], "top": [0, -270]}});
        let nodes = json!({"dot": dot, "stick": {"op": "stick"}, "man": man, "out": {"op": "over", "inputs": ["man", "stick"]},
            "holds": snap(json!([{"what": "stick.grip", "to": format!("man#hand_{hand}")}]))});
        let f = laid(&film(nodes, json!({"stick": stick})));
        let other = if hand == "near" { "far" } else { "near" };
        let at = |y: f64, t: f64| lands(&f, "stick/c", [0.0, y], t);
        let sole = |t: f64| lands_by(&f, "dot", &format!("man/shin_{other}"), [0.0, 0.0], t);
        let palm = |t: f64| lands_by(&f, "dot", &format!("man/hand_{hand}"), [0.0, -176.0], t);
        let (mut still, mut leans, mut up) = (0, [0.0f64; 2], 0.0f64);
        for k in 120..300 {
            let (t, next) = (k as f64 / 60.0, (k + 1) as f64 / 60.0);
            assert!(
                far(at(-205.0, t), palm(t)) < 3.0 || !on,
                "{held} at {t}: {:?} {:?}",
                at(-205.0, t),
                palm(t)
            );
            let leant = side * (at(-240.0, t)[0] - at(0.0, t)[0]) / 240.0;
            leans = [leans[0].min(leant), leans[1].max(leant)];
            up = up.max(800.0 - at(0.0, t)[1]);
            if far(sole(t), sole(next)) < 0.01 {
                still += 1;
                if on {
                    assert!(
                        far(at(0.0, t), at(0.0, next)) < 0.2 && (at(0.0, t)[1] - 800.0).abs() < 0.2,
                        "{t}"
                    );
                }
            }
        }
        assert!(still > 80, "{still}");
        if on {
            assert!(leans[0] < -0.08 && leans[1] > 0.12, "{leans:?}");
            assert!((4.0..14.0).contains(&up), "{up}");
        } else {
            assert!(leans[0].abs().max(leans[1].abs()) < 1e-6 && up < 0.01, "{leans:?} {up}");
        }
    }
}

/// What looks wrong with a walk is said, of the node written.
#[test]
fn a_walk_that_looks_wrong_is_said() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let parts = json!({"person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}}});
    let walker = |more: Json| {
        let mut p = json!({"position": [300, 900], "gait": "walk", "travel": {"keys": [[0, 0, "linear"], [6, 1200]]}});
        for (k, v) in more.as_object().unwrap() {
            p[k] = v.clone();
        }
        json!({"dot": dot, "man": {"op": "person", "params": p}, "out": {"op": "over", "inputs": ["man"]}})
    };
    assert_eq!(said(walker(json!({})), parts.clone()), Vec::<String>::new());
    let found = said(walker(json!({"stride": 40})), parts.clone());
    one(&found, &["man: ", "`stride` 40 has it take", "leave `stride` out"]);
    let found = said(
        walker(json!({"travel": {"keys": [[0, 0, "linear"], [6, 60]]}})),
        parts.clone(),
    );
    one(&found, &["man: it walks only", "Give it more `travel`"]);
    let found = said(
        walker(json!({"travel": {"keys": [[0, 0, "linear"], [6, -1200]]}})),
        parts,
    );
    one(&found, &["man: it walks backwards"]);
}

/// A hand told to hold what is drawn on its own figure, which has a bone that
/// follows late, is said to wait for itself; it doesn't ask on for ever. Told
/// to hold the bone that is drawn on, it holds it.
#[test]
fn a_hand_on_what_its_own_figure_draws_is_said_not_asked_for_ever() {
    let mut man = man();
    let items = man["items"].as_array_mut().unwrap();
    items.push(json!({"id": "hair", "parent": "head", "source": "body", "pivot": [-10, -300], "lag": 0.2}));
    items.push(json!({"id": "horn", "parent": "head", "source": "horn_at", "pivot": [0, -280]}));
    let nodes = |to: Json| {
        json!({"body": art(), "arm": art(), "hand": art(), "dot": art(),
            "horn_at": {"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": [60, -280]}},
            "man": with(man.clone(), json!({"params": {"position": [700, 900], "turn_head": {"keys": [[0, 0], [3, 20]]}}})),
            "out": {"op": "over", "inputs": ["man"]},
            "holds": snap(json!([with(json!({"what": "man#hand_near"}), to)]))})
    };
    let found = said(nodes(json!({"to": "horn_at"})), json!({}));
    assert!(found.iter().any(|m| m.contains("waits for itself")), "{found:?}");
    let bone = said(nodes(json!({"to": "man#horn", "to_at": [60, -280]})), json!({}));
    assert!(bone.iter().all(|m| !m.contains("waits for itself")), "{bone:?}");
}

/// A thing that hangs from a hand the holder draws behind its body, drawn
/// over the holder, floats in front of the body with no hand on it: that is
/// said. Drawn under it, or held in the hand drawn in front, it is not.
#[test]
fn a_thing_in_a_hand_behind_the_body_drawn_over_it_is_said() {
    // (A pack's person: its far arm drawn first, behind the torso.)
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let items = figure["items"].as_array_mut().unwrap();
    let far: Vec<Json> = items.drain(9..12).collect();
    items.splice(1..1, far);
    let rig = figure.clone();
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let parts = json!({
        "person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure}, "points": {
            "hand_near": {"on": "figure#hand_near", "at": [0, -176]},
            "hand_far": {"on": "figure#hand_far", "at": [0, -176]}}},
        "purse": {"output": "p", "points": {"grip": [0, -8]}, "nodes": {"p": {"op": "shape", "params": {"size": [10, 16]}}}}});
    let nodes = |man: Json, to: &str, order: [&str; 2]| {
        json!({"dot": dot, "man": man, "purse": {"op": "purse"},
            "held": snap(json!([{"what": "purse.grip", "to": to}])),
            "out": {"op": "over", "inputs": order}})
    };
    let part = json!({"op": "person", "params": {"position": [900, 800]}});
    let found = said(nodes(part.clone(), "man.hand_far", ["man", "purse"]), parts.clone());
    one(
        &found,
        &[
            "held#0: `purse.grip` hangs from `man.hand_far`, which `man` draws behind its body, but it is drawn over `man`",
            "it floats in front of the body with no hand on it",
            "Draw it under `man` (before it in their `over`), or hold it in the hand drawn in front (`man.hand_near`)",
        ],
    );
    for (to, order) in [("man.hand_far", ["purse", "man"]), ("man.hand_near", ["man", "purse"])] {
        let quiet = said(nodes(part.clone(), to, order), parts.clone());
        assert_eq!(quiet, Vec::<String>::new(), "{to} {order:?}");
    }
    // A figure of its own, named by its bones.
    let rig = with(rig, json!({"params": {"position": [900, 800]}}));
    one(
        &said(nodes(rig, "man#hand_far", ["man", "purse"]), parts),
        &["which `man` draws behind its body", "(`man#hand_near`)"],
    );
}

/// A thing held in a hand of a figure that a part lights and places (a room
/// with a light, a fade and a mirroring scale, as pack rooms are) is in that
/// hand, and the arm reaches just where it does in a plain transform.
#[test]
fn a_hand_holds_a_thing_the_same_in_a_lit_room() {
    let dot = json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut figure = person(json!([0, 0]), json!([]));
    figure["params"].as_object_mut().unwrap().remove("position");
    let parts = json!({
        "person": {"output": "figure", "rest": "figure", "nodes": {"dot": dot, "figure": figure},
            "points": {"hand_near": {"on": "figure#hand_near", "at": [0, -176]}}},
        "purse": {"output": "p", "points": {"grip": [0, -8]}, "nodes": {"p": {"op": "shape", "params": {"size": [10, 16]}}}},
        "room": {"output": "placed", "inputs": ["people"], "params": {"scale": 1, "flip": false, "position": [0, 0]},
            "nodes": {"wall": {"op": "shape", "params": {"size": [3000, 800], "color": "#e0d5bc"}},
                "crew": {"op": "opacity", "params": {"opacity": 1}, "inputs": {"source": "$people"}},
                "all": {"op": "over", "inputs": ["wall", "crew"]},
                "light": {"op": "toon", "params": {"kind": "point", "light": [300, -240], "reach": 1500}, "inputs": {"source": "all"}},
                "placed": {"op": "transform", "inputs": {"source": "light"}, "params": {"anchor": [0, 0], "position": "$position",
                    "scale": {"expr": ["$scale * (1 - 2 * $flip)", "$scale"]}}}}}});
    let nodes = |room: bool| {
        let around = match room {
            true => json!({"op": "room", "params": {"position": [1050, 880]}, "inputs": {"people": "crew"}}),
            false => {
                json!({"op": "transform", "inputs": {"source": "crew"}, "params": {"anchor": [0, 0], "position": [1050, 880]}})
            }
        };
        json!({"dot": dot, "purse": {"op": "purse", "params": {"position": [112, -128]}},
            "man": {"op": "person", "params": {"position": [100, 70], "reach_arm_near": [112, -128]}},
            "held": snap(json!([{"what": "purse.grip", "to": "man.hand_near"}])),
            "crew": {"op": "over", "inputs": ["man", "purse"]}, "around": around,
            "out": {"op": "transform", "inputs": {"source": "around"}, "params": {"anchor": [1200, 780], "position": [960, 540], "scale": 3}}})
    };
    let palm = |f: &Flat| lands_by(f, "man/dot", "man/figure/hand_near", [0.0, -176.0], 0.5);
    let (plain, room) = (
        laid(&film(nodes(false), parts.clone())),
        laid(&film(nodes(true), parts)),
    );
    // Where the arm reaches: 112 px along and 128 up from where the room is.
    let want = [
        960.0 + 3.0 * (1050.0 + 112.0 - 1200.0),
        540.0 + 3.0 * (880.0 - 128.0 - 780.0),
    ];
    for f in [&plain, &room] {
        assert!(far(palm(f), want) < 0.01, "{:?}", palm(f));
        let grip = lands(f, "purse/p", [0.0, -8.0], 0.5);
        assert!(far(grip, want) < 0.01, "{grip:?}");
    }
}
