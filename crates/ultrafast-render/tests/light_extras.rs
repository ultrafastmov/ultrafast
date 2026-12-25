//! Light pools, cast shadows, relit groups and stepped gradients, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 200;
const H: usize = 200;

fn doc(nodes: Value, output: &str) -> Document {
    Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
            "output": output, "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

fn renderer() -> Renderer {
    Renderer::new(Device::new().unwrap()).unwrap()
}

fn draw(r: &mut Renderer, d: &Document, t: f64) -> Vec<u8> {
    let px = r.render_rgba8(d, t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    px
}

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

/// The lengths of a row's runs of one color, from `x` on; edges between (one
/// or two pixels) are left out.
fn runs(px: &[u8], y: usize, x: usize) -> Vec<usize> {
    let mut out: Vec<([u8; 4], usize)> = Vec::new();
    for x in x..W {
        let c = at(px, x, y);
        match out.last_mut() {
            Some((l, n)) if *l == c => *n += 1,
            _ => out.push((c, 1)),
        }
    }
    out.into_iter().map(|(_, n)| n).filter(|n| *n > 2).collect()
}

#[test]
fn a_stepped_gradient_is_flat_bands() {
    let mut r = renderer();
    let nodes = json!({"g": {"op": "gradient", "params": {"kind": "linear", "start": [0, 0], "end": [200, 0],
        "a": "#ff0000", "b": "#0000ff", "steps": 4}}});
    let px = draw(&mut r, &doc(nodes, "g"), 0.0);
    assert_eq!(at(&px, 20, 100), [255, 0, 0, 255]);
    assert_eq!(at(&px, 180, 100), [0, 0, 255, 255]);
    let n = runs(&px, 100, 0);
    assert_eq!(n.len(), 4, "{n:?}");
    assert!(n.iter().all(|n| (48..=50).contains(n)), "{n:?}");
    // Conic: the last band meets the first.
    let nodes = json!({"g": {"op": "gradient", "params": {"kind": "conic", "center": [100, 100],
        "a": "#ff0000", "b": "#0000ff", "steps": 2}}});
    let px = draw(&mut r, &doc(nodes, "g"), 0.0);
    assert_eq!(at(&px, 100, 180), [255, 0, 0, 255]);
    assert_eq!(at(&px, 100, 20), [0, 0, 255, 255]);
}

#[test]
fn bands_stay_sharp_under_a_camera() {
    let mut r = renderer();
    let nodes = json!({
        "g": {"op": "gradient", "params": {"kind": "radial", "center": [100, 100], "radius": 8,
            "a": "#ff0000", "b": "#0000ff", "steps": 2}},
        "cam": {"op": "transform", "inputs": {"source": "g"}, "params": {"anchor": [100, 100], "position": [100, 100], "scale": 20}}});
    let px = draw(&mut r, &doc(nodes, "cam"), 0.0);
    // The edge is at 4 px, 80 under the zoom, and a pixel wide.
    assert_eq!(at(&px, 177, 100), [255, 0, 0, 255]);
    assert_eq!(at(&px, 183, 100), [0, 0, 255, 255]);
    let mixed = (170..190)
        .filter(|x| ![[255, 0, 0, 255], [0, 0, 255, 255]].contains(&at(&px, *x, 100)))
        .count();
    assert!(mixed <= 2, "{mixed}");
}

#[test]
fn a_light_pool_is_rings_that_end_at_its_radius() {
    let mut r = renderer();
    let nodes = json!({"p": {"op": "light_pool", "params": {"center": [100, 100], "radius": 80, "steps": 4, "squash": 0.5, "color": "#ff9a4a"}}});
    let px = draw(&mut r, &doc(nodes, "p"), 0.0);
    let alpha = |x, y| at(&px, x, y)[3];
    assert_eq!(alpha(100, 100), 255);
    // Four rings of 20 px, a quarter apart, squashed to half as high.
    for (k, want) in [255u8, 191, 128, 64].iter().enumerate() {
        assert!(alpha(110 + 20 * k, 100).abs_diff(*want) <= 2, "ring {k}");
        assert!(alpha(100, 105 + 10 * k).abs_diff(*want) <= 2, "ring {k} down");
    }
    assert_eq!(alpha(182, 100), 0);
    assert_eq!(alpha(100, 142), 0);
    // Its window hides all of it.
    let nodes = json!({"p": {"op": "light_pool", "params": {"center": [100, 100], "radius": 80}, "timing": {"in": 1, "out": 2}}});
    let d = doc(nodes, "p");
    assert!(draw(&mut r, &d, 0.5).iter().all(|v| *v == 0));
    assert!(at(&draw(&mut r, &d, 1.5), 100, 100)[3] == 255);
}

#[test]
fn a_flicker_moves_from_frame_to_frame() {
    let mut r = renderer();
    let nodes = json!({"p": {"op": "light_pool", "params": {"center": [100, 100], "radius": 80, "flicker": 0.2}}});
    let d = doc(nodes, "p");
    let a = draw(&mut r, &d, 0.5);
    assert_ne!(a, draw(&mut r, &d, 0.8));
    assert_eq!(a, draw(&mut r, &d, 0.5));
}

/// A figure 60 px tall and 20 wide, standing at (100, 100), and its shadow.
fn shadow(light: [f64; 2], extra: Value) -> Document {
    let mut p = json!({"foot": [100, 100], "light": light, "length": 0.5, "color": "#0000ff"});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    doc(
        json!({
            "fig": {"op": "path", "params": {"d": "M90 40h20v60h-20Z"}},
            "s": {"op": "cast_shadow", "inputs": {"source": "fig"}, "params": p}}),
        "s",
    )
}

#[test]
fn a_shadow_falls_away_from_the_light() {
    let mut r = renderer();
    let on = |px: &[u8], x: usize, y: usize| at(px, x, y)[3] > 200;
    // From behind: toward the viewer, half as long as the figure is tall.
    let px = draw(&mut r, &shadow([100.0, 0.0], json!({})), 0.0);
    assert!(on(&px, 100, 105) && on(&px, 100, 127) && !on(&px, 100, 133) && !on(&px, 100, 95));
    assert_eq!(at(&px, 100, 110), [0, 0, 255, 255]);
    // From the front: away.
    let px = draw(&mut r, &shadow([100.0, 200.0], json!({})), 0.0);
    assert!(on(&px, 100, 95) && on(&px, 100, 73) && !on(&px, 100, 67) && !on(&px, 100, 105));
    // From behind, to the left: toward the viewer, to the right.
    let px = draw(&mut r, &shadow([0.0, 0.0], json!({})), 0.0);
    assert!(on(&px, 118, 118) && !on(&px, 82, 118));
    // Level with the foot it is still a shape, not a line.
    let px = draw(&mut r, &shadow([0.0, 100.0], json!({})), 0.0);
    assert!(on(&px, 115, 102) && !on(&px, 85, 102));
    // Outside its window there is no shadow, and no figure in its place.
    let mut d = shadow([100.0, 0.0], json!({}));
    d.nodes.get_mut("s").unwrap().timing = serde_json::from_value(json!({"in": 1})).unwrap();
    assert!(draw(&mut r, &d, 0.5).iter().all(|v| *v == 0));
}

#[test]
fn a_shadow_follows_a_figure_and_its_light() {
    let mut r = renderer();
    let d = shadow(
        [100.0, 0.0],
        json!({"light": {"keys": [{"t": 0, "v": [0, 0]}, {"t": 1, "v": [200, 0]}]}}),
    );
    let on = |px: &[u8], x: usize, y: usize| at(px, x, y)[3] > 200;
    let px = draw(&mut r, &d, 0.0);
    assert!(on(&px, 118, 118) && !on(&px, 82, 118));
    let px = draw(&mut r, &d, 1.0);
    assert!(!on(&px, 118, 118) && on(&px, 82, 118));
}

#[test]
fn looks_work_inside_components() {
    let mut r = renderer();
    let json = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "a",
        "components": {"fire": {"params": {"glow": "#00ff00", "r": 80}, "inputs": [], "output": "p", "nodes": {
            "p": {"op": "light_pool", "params": {"center": [100, 100], "radius": "$r", "color": "$glow"}}}}},
        "nodes": {"a": {"op": "fire", "params": {"r": 40}}}});
    let d = Document::from_json(&json.to_string()).unwrap();
    let px = draw(&mut r, &d, 0.0);
    assert_eq!(at(&px, 100, 100), [0, 255, 0, 255]);
    assert_eq!(at(&px, 142, 100)[3], 0);
    assert!(at(&px, 137, 100)[3] > 0);
}

#[test]
fn relight_fades_a_group_to_a_color() {
    let mut r = renderer();
    let relit = |amount: f64| {
        doc(
            json!({
                "a": {"op": "path", "params": {"d": "M0 0h100v200h-100Z", "color": "#ff8040"}},
                "n": {"op": "relight", "inputs": {"source": "a"}, "params": {"color": "#0000ff", "amount": amount}}}),
            "n",
        )
    };
    assert_eq!(at(&draw(&mut r, &relit(0.0), 0.0), 50, 100), [255, 128, 64, 255]);
    // Halfway in sRGB, as the moods mix.
    let half = at(&draw(&mut r, &relit(0.5), 0.0), 50, 100);
    for (got, want) in half.iter().zip([128u8, 64, 160, 255]) {
        assert!(got.abs_diff(want) <= 1, "{half:?}");
    }
    assert_eq!(at(&draw(&mut r, &relit(1.0), 0.0), 50, 100), [0, 0, 255, 255]);
    // What is empty stays empty.
    assert_eq!(at(&draw(&mut r, &relit(0.5), 0.0), 150, 100), [0, 0, 0, 0]);
}

#[test]
fn a_camera_keeps_a_relit_group_sharp_and_lit() {
    let mut r = renderer();
    let d = doc(
        json!({
            "a": {"op": "path", "params": {"d": "M-10 -10h20v20h-20Z", "tones": "#ff0000 #0000ff #00ff00"}},
            "n": {"op": "relight", "inputs": {"source": "a"}, "params": {"amount": 0}},
            "lit": {"op": "toon", "inputs": {"source": "n"}, "params": {"angle": 180, "lit_width": 2, "shade_width": 4}},
            "cam": {"op": "transform", "inputs": {"source": "lit"}, "params": {"anchor": [0, 0], "position": [100, 100], "scale": 6}}}),
        "cam",
    );
    let px = draw(&mut r, &d, 0.0);
    assert_eq!(at(&px, 45, 100), [0, 255, 0, 255]);
    assert_eq!(at(&px, 100, 100), [255, 0, 0, 255]);
    assert_eq!(at(&px, 150, 100), [0, 0, 255, 255]);
    // Its edge is a pixel wide.
    assert_eq!(at(&px, 38, 100)[3], 0);
    assert_eq!(at(&px, 41, 100)[3], 255);
}
