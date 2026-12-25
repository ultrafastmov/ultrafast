//! The built-in effects, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 240;
const H: usize = 160;

fn doc(nodes: Value) -> Document {
    Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 6},
            "output": "o", "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

fn draw(r: &mut Renderer, nodes: Value, t: f64) -> Vec<u8> {
    let px = r.render_rgba8(&doc(nodes), t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    px
}

fn shown(px: &[u8]) -> usize {
    px.chunks_exact(4)
        .filter(|p| p[3] > 12 || p[0] as u32 + p[1] as u32 + p[2] as u32 > 40)
        .count()
}

const ALL: &[&str] = &[
    "sky",
    "clouds",
    "stars",
    "moon",
    "milky_way",
    "aurora",
    "fire",
    "torch",
    "smoke",
    "embers",
    "rain",
    "ripples",
    "splashes",
    "drip_curtain",
    "lightning",
    "snowfall",
    "spindrift",
    "breath",
    "frost",
    "water",
    "mist",
    "steam",
];

fn params(op: &str) -> Value {
    match op {
        "drip_curtain" => json!({"d": "M0 20H240", "ground": 120}),
        "splashes" => json!({"start": [0, 100], "end": [240, 100]}),
        "lightning" => json!({"at": 1}),
        "breath" => json!({"size": 3}),
        _ => json!({}),
    }
}

#[test]
fn every_effect_draws_is_there_from_the_start_and_is_always_the_same() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for op in ALL {
        let nodes = json!({"e": {"op": op, "params": params(op)}, "bg": {"op": "solid", "params": {"color": "#000000"}},
            "o": {"op": "over", "inputs": ["bg", "e"]}});
        let t = if *op == "lightning" { 1.0 } else { 0.0 };
        let a = draw(&mut r, nodes.clone(), t);
        assert!(shown(&a) > 10, "{op}: {}", shown(&a));
        let later = draw(&mut r, nodes.clone(), 2.5);
        let moves = !matches!(*op, "sky" | "moon" | "milky_way" | "frost");
        assert_eq!(a != later, moves, "{op}");
        assert!(a == draw(&mut r, nodes, t), "{op}");
    }
}

#[test]
fn a_camera_draws_effects_at_their_final_size() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // The same thing at twice the size, and twice the thing.
    let zoomed = |op: &str, p: Value| json!({"e": {"op": op, "params": p}, "o": {"op": "transform", "inputs": {"source": "e"}, "params": {"anchor": [0, 0], "position": [0, 0], "scale": 2}}});
    for (op, small, large) in [
        (
            "moon",
            json!({"center": [60, 40], "radius": 20}),
            json!({"center": [120, 80], "radius": 40}),
        ),
        (
            "torch",
            json!({"position": [60, 60], "height": 40, "glow": 0}),
            json!({"position": [120, 120], "height": 80, "glow": 0}),
        ),
        (
            "fire",
            json!({"position": [60, 70], "size": 0.2, "glow": 0}),
            json!({"position": [120, 140], "size": 0.4, "glow": 0}),
        ),
        (
            "steam",
            json!({"position": [60, 70], "size": 0.1}),
            json!({"position": [120, 140], "size": 0.2}),
        ),
    ] {
        let a = draw(&mut r, zoomed(op, small), 1.0);
        let b = draw(&mut r, json!({"o": {"op": op, "params": large}}), 1.0);
        let off = a.iter().zip(&b).filter(|(x, y)| x.abs_diff(**y) > 24).count();
        assert!(off * 100 < a.len(), "{op}: {off}");
        assert!(shown(&a) > 300, "{op}");
    }
}

/// An effect is drawn only where it says it draws, and looks the same.
#[test]
fn nothing_of_an_effect_is_left_out() {
    let device = Device::new().unwrap();
    let mut r = Renderer::new(device.clone()).unwrap();
    let mut all_over = Renderer::new(device).unwrap();
    all_over.set_raster_reach(false);
    // (Over black: the color of what is hardly there is whatever it is.)
    let laid = |p: &[u8]| -> Vec<u8> {
        let over = |c: &[u8]| [0, 1, 2, 3].map(|k| (c[k] as u32 * if k < 3 { c[3] as u32 } else { 255 } / 255) as u8);
        p.chunks_exact(4).flat_map(over).collect()
    };
    let cases = [
        ("fire", json!({"position": [480, 400], "size": 0.12, "lean": 1.5})),
        (
            "fire",
            json!({"position": [480, 500], "size": 0.8, "height": 1.4, "lean": -0.6, "glow": 0}),
        ),
        (
            "fire",
            json!({"position": [260, 480], "size": 0.7, "height": 0, "glow": 0}),
        ),
        ("fire", json!({"position": [480, 320], "size": 0.1, "glow": 3})),
        ("torch", json!({"position": [480, 320], "height": 20})),
        (
            "torch",
            json!({"position": [240, 480], "height": 160, "lean": 1.8, "sway": 3, "glow": 0}),
        ),
        (
            "torch",
            json!({"position": [480, 320], "height": 16, "lean": -14, "glow": 2}),
        ),
        (
            "smoke",
            json!({"position": [720, 560], "size": 0.8, "lean": -500, "opacity": 0.9, "puffs": 24}),
        ),
        ("steam", json!({"position": [400, 520], "size": 1, "opacity": 0.9})),
        ("moon", json!({"center": [480, 320], "radius": 50, "phase": 0.4})),
        ("clouds", json!({"top": 280, "bottom": 320, "size": 0.4, "density": 1})),
        ("mist", json!({"top": 240, "bottom": 360, "opacity": 1})),
        ("spindrift", json!({"top": 200, "bottom": 240, "opacity": 1})),
        ("water", json!({"horizon": 400})),
    ];
    for (op, p) in cases {
        // (A blur reads a picture of it; the turn puts what lies in a band on a
        // slope.)
        let d = Document::from_json(
            &json!({"version": 1, "format": {"width": 960, "height": 640, "fps": 30, "duration": 6}, "output": "o",
                "nodes": {"e": {"op": op, "params": p},
                    "turned": {"op": "transform", "inputs": {"source": "e"}, "params": {"rotation": 8}},
                    "o": {"op": "blur", "inputs": {"source": "turned"}, "params": {"radius": 1}}}})
            .to_string(),
        )
        .unwrap();
        for t in [0.0, 1.3, 2.9] {
            let part = r.render_rgba8(&d, t).unwrap().0;
            let whole = all_over.render_rgba8(&d, t).unwrap().0;
            let off = laid(&part).iter().zip(laid(&whole)).map(|(a, b)| a.abs_diff(b)).max();
            assert!(off <= Some(1), "{op} at {t}: {off:?}");
            assert!(shown(&whole) > 100, "{op} at {t}: {}", shown(&whole));
        }
    }
}

#[test]
fn pale_colors_are_exact() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for (color, rgb) in [
        ("#e4f0ff", [0xe4, 0xf0, 0xff]),
        ("#ffffff", [255; 3]),
        ("#800001", [0x80, 0, 1]),
    ] {
        let px = draw(
            &mut r,
            json!({"o": {"op": "water", "params": {"horizon": -900, "color": color, "color_near": color,
            "light": color, "dark": color}}}),
            0.0,
        );
        let p = &px[(80 * W + 120) * 4..][..4];
        assert!((0..3).all(|i| p[i].abs_diff(rgb[i]) <= 1), "{color}: {p:?}");
    }
    // Half covered, an edge is half of its color and not brighter.
    let px = draw(
        &mut r,
        json!({"o": {"op": "water", "params": {"horizon": 80.25, "color": "#808080", "color_near": "#808080",
        "light": "#808080", "dark": "#808080"}}}),
        0.0,
    );
    assert!((78..84).all(|y| px[(y * W + 120) * 4] <= 0x82));
}

#[test]
fn effects_take_their_params_inside_components_and_shots() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let d = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 6}, "output": "o",
            "components": {"lamp": {"params": {"at": [0, 0], "tone": "#ffffff"}, "output": "m", "nodes": {
                "m": {"op": "moon", "params": {"center": "$at", "color": "$tone", "radius": 20, "halo": 0}}}}},
            "nodes": {"a": {"op": "lamp", "params": {"at": [60, 80], "tone": "#ff0000"}},
                "b": {"op": "lamp", "params": {"at": [180, 80], "tone": "#0000ff"}},
                "both": {"op": "over", "inputs": ["a", "b"]},
                "o": {"op": "sequence", "items": [{"source": "both", "start": 1}]}}})
        .to_string(),
    )
    .unwrap();
    let px = r.render_rgba8(&d, 2.0).unwrap().0;
    let at = |x: usize| -> [u8; 4] { px[(80 * W + x) * 4..][..4].try_into().unwrap() };
    assert!(at(60)[0] > 200 && at(60)[2] < 10, "{:?}", at(60));
    assert!(at(180)[2] > 200 && at(180)[0] < 10, "{:?}", at(180));
    assert_eq!(at(120), [0; 4]);
    let px = r.render_rgba8(&d, 0.5).unwrap().0;
    assert_eq!(shown(&px), 0);
}

#[test]
fn an_unknown_palette_is_reported() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let d = doc(json!({"o": {"op": "sky", "params": {"palette": "noon"}}}));
    r.render_rgba8(&d, 0.0).unwrap();
    assert!(r.diagnostics().iter().any(|d| d.message.contains("day | morning")));
    assert!(
        ultrafast_render::schema::check(&d)
            .iter()
            .any(|i| i.message.contains("palette"))
    );
}
