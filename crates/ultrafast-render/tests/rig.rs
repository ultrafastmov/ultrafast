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
