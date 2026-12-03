//! Flat 3D, in pixels.

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 320;
const H: usize = 200;

fn draw(r: &mut Renderer, nodes: Value, t: f64) -> Vec<u8> {
    let d = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
            "output": "o", "nodes": nodes})
        .to_string(),
    )
    .unwrap();
    let px = r.render_rgba8(&d, t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    let issues = ultrafast_render::schema::check(&d);
    assert!(issues.iter().all(|i| i.severity == "info"), "{issues:?}");
    px
}

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

fn colors(px: &[u8]) -> usize {
    px.chunks_exact(4)
        .filter(|p| p[3] == 255)
        .map(|p| [p[0], p[1], p[2]])
        .collect::<std::collections::HashSet<_>>()
        .len()
}

/// A box of 4 in an isometric view 10 units high (20 px a unit).
fn town(more: Value, scene: Value) -> Value {
    let mut n = json!({"cam": {"op": "camera", "params": {"view": "isometric", "height": 10}},
        "sun": {"op": "light", "params": {"direction": [-0.3, 1, 0.5]}},
        "block": {"op": "mesh", "items": [{"at": [0, -2, 0], "size": 4, "color": "#c08040"}]},
        "o": {"op": "render3d", "inputs": {"camera": "cam", "sun": "sun", "block": "block"}, "params": scene}});
    n.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    n
}

#[test]
fn faces_are_three_flat_tones() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let px = draw(
        &mut r,
        town(json!({}), json!({"shading": "toon", "shadows": false})),
        0.0,
    );
    let (top, left, right) = (at(&px, 160, 60), at(&px, 130, 120), at(&px, 190, 120));
    let light = |c: [u8; 4]| c[0] as u32 + c[1] as u32 + c[2] as u32;
    assert!(
        light(top) > light(left) && light(left) > light(right),
        "{top:?} {left:?} {right:?}"
    );
    // The middle tone is the color itself.
    assert_eq!(left[..3], [0xc0, 0x80, 0x40]);
    assert!(colors(&px) < 12, "{}", colors(&px));
    // Standard shading is not flat.
    let px = draw(&mut r, town(json!({}), json!({"shadows": false})), 0.0);
    assert_ne!(at(&px, 130, 120)[..3], [0xc0, 0x80, 0x40]);
}

#[test]
fn a_mood_is_the_one_drawn_shapes_have() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let px = draw(
        &mut r,
        town(json!({}), json!({"shading": "toon", "mood": "night", "shadows": false})),
        0.0,
    );
    let flat = json!({"p": {"op": "path", "params": {"d": "M60 60h200v100h-200Z", "color": "#c08040"}},
        "o": {"op": "toon", "inputs": {"source": "p"}, "params": {"mood": "night", "angle": -90, "lit_width": 10, "shade_width": 10}}});
    let q = draw(&mut r, flat, 0.0);
    for (a, b) in [
        (at(&px, 160, 60), at(&q, 160, 64)),
        (at(&px, 130, 120), at(&q, 160, 110)),
        (at(&px, 190, 120), at(&q, 160, 155)),
    ] {
        assert!((0..3).all(|i| a[i].abs_diff(b[i]) <= 2), "{a:?} {b:?}");
    }
}

#[test]
fn shadows_are_flat_with_hard_edges() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let land = json!({"land": {"op": "mesh", "params": {"color": "#e0e0e0"}, "items": [{"at": [0, -2.5, 0], "size": [40, 0.5, 40]}]},
        "o": {"op": "render3d", "inputs": {"camera": "cam", "sun": "low", "block": "block", "land": "land"},
            "params": {"shading": "toon", "shadow_color": "#0000ff80", "lit_above": 0.9}},
        "low": {"op": "light", "params": {"direction": [-1, 1, 0.4]}}});
    let px = draw(&mut r, town(land, json!({})), 0.0);
    let is_dark = |p: [u8; 4]| p[0] < 0xd0 && p[2] > p[0] + 20;
    let dark = px.chunks_exact(4).filter(|p| is_dark([p[0], p[1], p[2], p[3]])).count();
    assert!(dark > 500, "{dark}");
    // Between full and none there is next to nothing.
    let half = px
        .chunks_exact(4)
        .filter(|p| p[0] == p[1] && p[2] > p[0] + 8 && p[0] > 0xb4 && p[0] < 0xde)
        .count();
    assert!(half * 4 < dark, "{half} of {dark}");
}

#[test]
fn blocks_move_and_the_scene_is_drawn_again() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let moving = json!({"block": {"op": "mesh", "items": [{"at": {"keys": [[0, [0, -2, 0]], [1, [0, 40, 0]]]}, "size": 4, "color": "#c08040"}]}});
    let nodes = town(moving, json!({"shading": "toon"}));
    assert_eq!(at(&draw(&mut r, nodes.clone(), 0.0), 130, 120)[..3], [0xc0, 0x80, 0x40]);
    assert_eq!(at(&draw(&mut r, nodes, 1.0), 130, 120)[3], 0);
    // Blocks under standard shading have their own colors too.
    let two = json!({"block": {"op": "mesh", "items": [{"at": [-3, -1, 0], "size": 2, "color": "#ff0000"}, {"at": [3, -1, 0], "size": 2, "color": "#0000ff"}]}});
    let px = draw(&mut r, town(two, json!({})), 0.0);
    let most = |x: std::ops::Range<usize>, c: usize| {
        x.clone().any(|x| {
            (60..160).any(|y| {
                let p = at(&px, x, y);
                p[3] == 255 && p[c] > 2 * p[2 - c].max(20)
            })
        })
    };
    assert!(most(0..160, 0) && most(160..320, 2));
}

#[test]
fn a_pinned_layer_follows_its_point() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let pinned = |at: Value, units: f64| {
        let more = json!({"scene": {"op": "render3d", "inputs": {"camera": "cam", "sun": "sun", "block": "block"}, "params": {"shading": "toon"}},
            "mark": {"op": "path", "params": {"d": "M-5 -5h10v10h-10Z", "color": "#ffffff"}},
            "o": {"op": "pin3d", "inputs": {"source": "mark", "scene": "scene"}, "params": {"at": at, "units": units}}});
        town(more, json!({}))
    };
    let px = draw(&mut r, pinned(json!([0, 0, 0]), 0.0), 0.0);
    assert!(at(&px, 160, 100)[3] == 255 && at(&px, 168, 100)[3] == 0);
    // Up by 2 units: 2 * 20 * cos(35.26 degrees) px.
    let px = draw(&mut r, pinned(json!([0, 2, 0]), 0.0), 0.0);
    assert!(at(&px, 160, 67)[3] == 255 && at(&px, 160, 100)[3] == 0);
    // A mark ten px across that is a unit across in the scene is 20 px.
    let px = draw(&mut r, pinned(json!([0, 0, 0]), 10.0), 0.0);
    assert!(at(&px, 168, 100)[3] == 255 && at(&px, 172, 100)[3] == 0);
    // It moves with the camera.
    let mut n = pinned(json!([3, 0, 0]), 0.0);
    n["cam"]["params"]["orbit"] = json!({"keys": [[0, [45, 35.26, 50]], [1, [-45, 35.26, 50]]]});
    let mid = |px: &[u8]| {
        let xs: Vec<usize> = (0..W * H).filter(|i| px[i * 4 + 3] > 128).map(|i| i % W).collect();
        xs.iter().sum::<usize>() / xs.len().max(1)
    };
    let (a, b) = (mid(&draw(&mut r, n.clone(), 0.0)), mid(&draw(&mut r, n, 1.0)));
    assert!(a > 190 && b > 190, "{a} {b}");
}
