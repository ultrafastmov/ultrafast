//! Figures with bones, in pixels.

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 320;
const H: usize = 200;

fn doc(nodes: Value) -> Document {
    Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
            "output": "o", "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

fn draw(r: &mut Renderer, nodes: Value, t: f64) -> Vec<u8> {
    let d = doc(nodes);
    let px = r.render_rgba8(&d, t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    let issues = ultrafast_render::schema::check(&d);
    assert!(issues.iter().all(|i| i.severity == "info"), "{issues:?}");
    px
}

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

/// A body 60 px tall and an arm 40 px long that hangs from its shoulder, with
/// tones easy to tell apart on the arm.
fn parts() -> Value {
    json!({"body": {"op": "path", "params": {"d": "M-10 -60h20v60h-20Z", "color": "#804020"}},
        "arm": {"op": "path", "params": {"d": "M-10 -60h20v40h-20Z", "tones": "#ff0000 #0000ff #00ff00"}}})
}

fn bones() -> Value {
    json!([{"id": "body", "pivot": [0, 0], "source": "body"},
        {"id": "arm", "parent": "body", "pivot": [0, -60], "source": "arm"},
        {"pose": "out", "arm": -90}])
}

fn with(mut a: Value, b: Value) -> Value {
    a.as_object_mut().unwrap().extend(b.as_object().unwrap().clone());
    a
}

#[test]
fn bones_carry_their_art() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let rig = |p: Value| with(parts(), json!({"o": {"op": "rig", "params": p, "items": bones()}}));
    let px = draw(&mut r, rig(json!({"position": [160, 150]})), 0.0);
    assert_eq!(at(&px, 160, 140), [0x80, 0x40, 0x20, 255]);
    assert_eq!(at(&px, 190, 92)[3], 0);
    // Turned out, the arm lies to the right, or to the left when it faces so.
    let px = draw(&mut r, rig(json!({"position": [160, 150], "pose_out": 1})), 0.0);
    assert!(at(&px, 190, 92)[0] > 250 && at(&px, 130, 92)[3] == 0);
    let px = draw(
        &mut r,
        rig(json!({"position": [160, 150], "pose_out": 1, "flip": true})),
        0.0,
    );
    assert!(at(&px, 130, 92)[0] > 250 && at(&px, 190, 92)[3] == 0);
}

#[test]
fn light_stays_on_its_side_as_a_joint_turns() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let lit = |p: Value| {
        with(
            parts(),
            json!({"f": {"op": "rig", "params": p, "items": bones()},
                "o": {"op": "toon", "inputs": {"source": "f"}, "params": {"angle": -90, "lit_width": 5, "shade_width": 5}}}),
        )
    };
    for (p, x) in [
        (json!({"position": [160, 150], "pose_out": 1}), 190),
        (json!({"position": [160, 150], "pose_out": 1, "flip": true}), 130),
    ] {
        let px = draw(&mut r, lit(p), 0.0);
        // From above: lit on top, shade below.
        assert!(at(&px, x, 82)[1] > 250, "{:?}", at(&px, x, 82));
        assert!(at(&px, x, 90)[0] > 250, "{:?}", at(&px, x, 90));
        assert!(at(&px, x, 98)[2] > 250, "{:?}", at(&px, x, 98));
    }
}

#[test]
fn a_window_and_a_shot_show_it_only_while_open() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let rig = json!({"op": "rig", "params": {"position": [160, 150]}, "items": bones(), "timing": {"in": 1, "out": 2}});
    let nodes = with(parts(), json!({"o": rig}));
    for (t, shown) in [(0.5, false), (1.5, true), (2.5, false)] {
        assert_eq!(at(&draw(&mut r, nodes.clone(), t), 160, 140)[3] > 250, shown, "{t}");
    }
    let nodes = with(
        parts(),
        json!({"f": {"op": "rig", "params": {"position": [160, 150], "turn_arm": {"keys": [[0, 0], [1, -90]]}}, "items": bones()},
            "o": {"op": "sequence", "items": [{"source": "f", "start": 2}]}}),
    );
    assert_eq!(at(&draw(&mut r, nodes.clone(), 1.0), 160, 140)[3], 0);
    // A second into its shot the arm is out.
    assert!(at(&draw(&mut r, nodes, 3.0), 190, 92)[0] > 250);
}

#[test]
fn a_crowd_of_figures_and_one_in_a_component() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let nodes = with(
        parts(),
        json!({"f": {"op": "rig", "params": {"turn_arm": {"keys": [[0, 0], [1, -90]]}}, "items": bones()},
            "o": {"op": "instances", "inputs": {"source": "f"}, "params": {"points": [80, 150, 240, 150]}}}),
    );
    let px = draw(&mut r, nodes, 1.0);
    for x in [80, 240] {
        assert!(at(&px, x + 30, 92)[0] > 240, "{:?}", at(&px, x + 30, 92));
    }
    let d = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "o",
            "components": {"man": {"params": {"at": [0, 0], "out": 0}, "output": "f", "nodes": with(parts(), json!({
                "f": {"op": "rig", "params": {"position": "$at", "pose_out": "$out"}, "items": bones()}}))}},
            "nodes": {"a": {"op": "man", "params": {"at": [80, 150], "out": 1}}, "b": {"op": "man", "params": {"at": [240, 150]}},
                "o": {"op": "over", "inputs": ["a", "b"]}}})
        .to_string(),
    )
    .unwrap();
    let px = r.render_rgba8(&d, 0.0).unwrap().0;
    assert!(at(&px, 110, 92)[0] > 250 && at(&px, 270, 92)[3] == 0 && at(&px, 240, 140)[3] == 255);
}

#[test]
fn what_is_wrong_is_said_before_rendering() {
    let d = doc(with(
        parts(),
        json!({"o": {"op": "rig", "params": {"pose_jump": 1}, "items": [
            {"id": "body", "pivot": [0, 0], "source": "body"}, {"id": "arm", "parent": "boddy", "pivot": [0, -60], "source": "arm"},
            {"pose": "out", "leg": 4}]}}),
    ));
    let issues = ultrafast_render::schema::check(&d);
    let said = |node: &str, what: &str| issues.iter().any(|i| i.node == node && i.message.contains(what));
    assert!(said("o#arm", "no bone `boddy` (did you mean `body`?)"), "{issues:?}");
    assert!(said("o#out", "no bone `leg`"), "{issues:?}");
    assert!(said("o", "no pose `jump`"), "{issues:?}");
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.render_rgba8(&d, 0.0).unwrap();
    assert!(r.diagnostics().iter().any(|x| x.node == "o#arm"));
}

/// A person drawn as plain bars, hips 100 px over the ground, in a skirt.
fn dressed() -> Value {
    let bar = |d: &str, color: &str| json!({"op": "path", "params": {"d": d, "color": color}});
    json!({"trunk": bar("M-12 -165h24v65h-24Z", "#804020"), "thigh": bar("M-8 -100h16v50h-16Z", "#ffffff"),
        "shin": bar("M-8 -50h16v50h-16Z", "#ffffff"), "arm": bar("M-5 -150h10v30h-10Z", "#202020"),
        "fore": bar("M-5 -120h10v24h-10Z", "#202020"), "palm": bar("M-4 -96h8v8h-8Z", "#ffff00"),
        "fist": bar("M-6 -96h12v10h-12Z", "#ff00ff"),
        "skirt": bar("M-14 -110h28l12 62h-52Z", "#00ff00")})
}

fn person(drape: f64, acts: Value) -> Value {
    let mut items = json!([
        {"id": "hips", "pivot": [0, -100]},
        {"id": "thigh_far", "parent": "hips", "pivot": [0, -100], "leg": "far", "source": "thigh"},
        {"id": "shin_far", "parent": "thigh_far", "pivot": [0, -50], "tip": [0, 0], "source": "shin"},
        {"id": "thigh_near", "parent": "hips", "pivot": [0, -100], "leg": "near", "source": "thigh"},
        {"id": "shin_near", "parent": "thigh_near", "pivot": [0, -50], "tip": [0, 0], "source": "shin"},
        {"id": "torso", "parent": "hips", "pivot": [0, -100], "source": "trunk"},
        {"id": "skirt", "parent": "hips", "pivot": [0, -105], "source": "skirt", "drape": drape},
        {"id": "arm_near", "parent": "torso", "pivot": [0, -150], "source": "arm"},
        {"id": "fore_near", "parent": "arm_near", "pivot": [0, -120], "tip": [0, -96], "source": "fore"},
        {"id": "hand_near", "parent": "fore_near", "pivot": [0, -96], "tip": [0, -90], "source": "palm", "with": "fist"}]);
    let all = items.as_array_mut().unwrap();
    all.extend(acts.as_array().unwrap().clone());
    items
}

#[test]
fn cloth_goes_with_the_legs() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let rig = |drape: f64, p: Value, acts: Value| {
        with(
            dressed(),
            json!({"o": {"op": "rig", "params": with(json!({"position": [160, 190]}), p), "items": person(drape, acts)}}),
        )
    };
    let green = |px: &[u8], x: usize, y: usize| at(px, x, y)[1] > 200 && at(px, x, y)[0] < 60;
    // Standing it hangs as it is drawn.
    let (a, b) = (
        draw(&mut r, rig(0.0, json!({}), json!([])), 0.0),
        draw(&mut r, rig(1.0, json!({}), json!([])), 0.0),
    );
    let off = a.iter().zip(&b).filter(|(a, b)| a.abs_diff(**b) > 24).count();
    assert!(off < 40, "{off}");
    // A thigh held out is covered; a stiff skirt leaves it bare.
    let up = json!({"turn_thigh_near": -70, "turn_shin_near": 70});
    for (drape, covered) in [(1.0, true), (0.0, false)] {
        let px = draw(&mut r, rig(drape, up.clone(), json!([])), 0.0);
        assert_eq!(green(&px, 160 + 33, 190 - 92), covered, "drape {drape}");
    }
    // Sitting, it lies on the legs and not through the seat.
    let sits = json!([{"do": "sit", "to": [130, 140]}]);
    let px = draw(&mut r, rig(1.0, json!({}), sits), 0.0);
    // (Clear of the hand that rests on it.)
    assert!(green(&px, 172, 132), "over the thighs");
    assert!((165..190).all(|y| !green(&px, 130, y)), "under the seat");
}

#[test]
fn cloth_that_goes_with_the_legs_is_lit_as_one_with_its_limb() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut stands = |drape: f64| {
        let mut nodes = dressed();
        for name in ["trunk", "skirt"] {
            let p = nodes[name]["params"].as_object_mut().unwrap();
            p.remove("color");
            p.extend(
                json!({"tones": "#ff0000 #0000ff #00ff00", "limb": "dress"})
                    .as_object()
                    .unwrap()
                    .clone(),
            );
        }
        let rig = json!({"op": "rig", "params": {"position": [160, 190]}, "items": person(drape, json!([]))});
        let nodes = with(nodes, json!({"f": rig, "o": {"op": "toon", "inputs": {"source": "f"}}}));
        draw(&mut r, nodes, 0.0)
    };
    // No shade where the one ends on the other, whether it bends or not.
    let (stiff, cloth) = (stands(0.0), stands(1.0));
    let off = stiff.iter().zip(&cloth).filter(|(a, b)| a.abs_diff(**b) > 24).count();
    assert!(off < 40, "{off}");
}

#[test]
fn a_long_skirt_sits() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // A skirt to the ground that hangs, as long skirts do, and isn't cloth over
    // the legs (`drape`).
    let rig = |acts: Value| {
        let mut items = person(0.0, acts);
        let skirt = items
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|i| i["id"] == "skirt")
            .unwrap();
        skirt.as_object_mut().unwrap().remove("drape");
        skirt
            .as_object_mut()
            .unwrap()
            .extend(json!({"hang": 0.85, "tip": [0, 0]}).as_object().unwrap().clone());
        let mut nodes = dressed();
        nodes["skirt"]["params"]["d"] = json!("M-14 -110h28l16 110h-60Z");
        with(
            nodes,
            json!({"o": {"op": "rig", "params": {"position": [160, 190]}, "items": items}}),
        )
    };
    let count = |px: &[u8], c: [u8; 3], ys: std::ops::Range<usize>| {
        ys.flat_map(|y| (0..W).map(move |x| (x, y)))
            .filter(|&(x, y)| at(px, x, y)[..3].iter().zip(&c).all(|(a, b)| a.abs_diff(*b) < 40))
            .count()
    };
    let (green, legs) = ([0, 255, 0], [255, 255, 255]);
    // Until it sits, it hangs as it always did.
    let stands = draw(&mut r, rig(json!([])), 1.0);
    let sits = json!([{"do": "sit", "at": 2, "until": 3, "to": [130, 140]}]);
    assert!(draw(&mut r, rig(sits.clone()), 1.0) == stands);
    // Sat, it lies over the thighs and falls from the knees to the ground:
    // the legs are under it, and none of it is under the ground.
    let px = draw(&mut r, rig(sits), 2.5);
    assert!(count(&px, green, 120..140) > 300, "over the thighs");
    assert!(count(&px, legs, 0..H) < 40, "the legs show: {}", count(&px, legs, 0..H));
    assert_eq!(count(&px, green, 191..H), 0, "under the ground");
    assert!(count(&px, green, 180..190) > 100, "its hem");
    // From the front of the seat it falls, as skirts do, and nothing shows
    // under the thighs (trousers would leave a gap there).
    let under = (158..178)
        .flat_map(|y| (130..150).map(move |x| (x, y)))
        .filter(|&(x, y)| at(&px, x, y)[1] > 200 && at(&px, x, y)[0] < 60)
        .count();
    assert!(under > 380, "under the thighs: {under} of 400");
}

#[test]
fn a_coat_sat_in_hangs_as_drawn() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // Coat tails behind the legs that hang as a skirt does, `long` from the
    // waist.
    let rig = |acts: Value, tip: bool, long: i32| {
        let mut items = person(0.0, acts);
        let coat = items
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|i| i["id"] == "skirt")
            .unwrap()
            .as_object_mut()
            .unwrap();
        coat.remove("drape");
        coat.insert("hang".into(), json!(0.85));
        if tip {
            coat.insert("tip".into(), json!([-14, long - 110]));
        }
        let mut nodes = dressed();
        nodes["skirt"]["params"]["d"] = json!(format!("M-14 -110h10l-4 {long}h-16Z"));
        with(
            nodes,
            json!({"o": {"op": "rig", "params": {"position": [160, 190]}, "items": items}}),
        )
    };
    // Sat, one to the knees hangs as drawn, as cloth that isn't a skirt does:
    // not over the thighs.
    let sits = json!([{"do": "sit", "at": 0, "until": 3, "to": [130, 140]}]);
    for t in [0.5, 1.5, 2.5] {
        let (coat, not) = (
            draw(&mut r, rig(sits.clone(), true, 55), t),
            draw(&mut r, rig(sits.clone(), false, 55), t),
        );
        assert!(coat == not, "at {t}");
    }
    // One to the shins ends on the ground, not under it.
    let under = |px: &[u8]| {
        (192..H)
            .flat_map(|y| (0..W).map(move |x| (x, y)))
            .filter(|&(x, y)| at(px, x, y)[3] > 40)
            .count()
    };
    let (coat, not) = (
        draw(&mut r, rig(sits.clone(), true, 90), 1.5),
        draw(&mut r, rig(sits, false, 90), 1.5),
    );
    assert!(
        under(&not) > 100 && under(&coat) == 0,
        "{} {}",
        under(&not),
        under(&coat)
    );
}

#[test]
fn a_hand_is_a_fist_while_it_holds() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let nodes = with(
        dressed(),
        json!({"man": {"op": "rig", "params": {"position": [120, 190]}, "items": person(1.0, json!([
                {"do": "pick_up", "what": "box", "at": 1.5}, {"do": "put_down", "at": 3, "to": [175, 110]}]))},
            "box": {"op": "path", "params": {"d": "M150 120h30v20h-30Z", "color": "#0000ff"}},
            "o": {"op": "over", "inputs": ["man", "box"]}}),
    );
    let any = |px: &[u8], c: [u8; 3]| {
        px.chunks_exact(4)
            .filter(|p| p.iter().zip(&c).all(|(a, b)| a.abs_diff(*b) < 30) && p[3] > 200)
            .count()
    };
    for (t, fist) in [
        (0.0, false),
        (1.4, false),
        (1.6, true),
        (2.9, true),
        (3.1, false),
        (3.9, false),
    ] {
        let px = draw(&mut r, nodes.clone(), t);
        let (palm, hand) = (any(&px, [255, 255, 0]), any(&px, [255, 0, 255]));
        assert_eq!((palm > 0, hand > 0), (!fist, fist), "at {t}: {palm} {hand}");
    }
}
