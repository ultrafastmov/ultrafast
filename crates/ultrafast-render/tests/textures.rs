//! Textures, fills, outlines and rough edges of paths, in pixels.

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 240;
const H: usize = 160;

fn doc(nodes: Value) -> Document {
    Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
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

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

const BOX: &str = "M-40 -40h80v80h-80Z";

/// How many different colors a patch holds.
fn colors(px: &[u8], x: usize, y: usize, s: usize) -> usize {
    let mut seen = std::collections::HashSet::new();
    for j in 0..s {
        for i in 0..s {
            seen.insert(at(px, x + i, y + j));
        }
    }
    seen.len()
}

#[test]
fn a_texture_moves_with_its_shape_and_keeps_its_outline() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for name in [
        "paper", "grain", "brush", "hatch", "stipple", "mottle", "weave", "fur", "halftone",
    ] {
        let path = |x: i32, texture: &str| {
            json!({"o": {"op": "path", "params": {"d": BOX, "color": "#a06040", "position": [x, 80],
                "texture": texture, "texture_amount": 0.8}}})
        };
        let (a, b) = (draw(&mut r, path(60, name), 0.0), draw(&mut r, path(140, name), 0.0));
        let plain = draw(&mut r, path(60, "none"), 0.0);
        assert!(colors(&a, 30, 50, 60) > 2, "{name}: {}", colors(&a, 30, 50, 60));
        assert_eq!(colors(&plain, 30, 50, 60), 1);
        for (x, y) in [(22, 42), (40, 70), (60, 80), (71, 90), (95, 110)] {
            let (p, q) = (at(&a, x, y), at(&b, x + 80, y));
            let far = p.iter().zip(q).map(|(a, b)| a.abs_diff(b)).max().unwrap();
            assert!(far <= 3, "{name} at {x},{y}: {p:?} {q:?}");
        }
        // Its edge is the shape's own.
        for (p, q) in a.chunks_exact(4).zip(plain.chunks_exact(4)) {
            assert!(p[3].abs_diff(q[3]) <= 1, "{name}");
        }
    }
}

#[test]
fn a_texture_lies_on_the_tones_of_a_light() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let lit = |texture: &str| {
        json!({"p": {"op": "path", "params": {"d": BOX, "position": [100, 80], "tones": "#800000 #000080 #008000",
            "texture": texture, "texture_amount": 1}},
            "o": {"op": "toon", "inputs": {"source": "p"}, "params": {"angle": -90, "lit_width": 10, "shade_width": 10}}})
    };
    let (marked, plain) = (draw(&mut r, lit("weave"), 0.0), draw(&mut r, lit("none"), 0.0));
    for (x, y, tone) in [(100, 45, 1), (100, 80, 0), (100, 115, 2)] {
        let (p, q) = (at(&marked, x, y), at(&plain, x, y));
        assert!(q[tone] > 100, "{q:?}");
        // The same tone, darker or lighter.
        for c in (0..3).filter(|c| *c != tone) {
            assert!(p[c] < 10, "{x},{y}: {p:?}");
        }
    }
    assert!(colors(&marked, 70, 60, 40) > 4);
    assert_eq!(colors(&plain, 70, 60, 40), 1);
}

#[test]
fn a_fill_is_seen_through_the_shape_and_moves_with_it() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let nodes = |x: i32| {
        json!({"g": {"op": "gradient", "params": {"a": "#ff0000", "b": "#0000ff", "space": "srgb", "start": [-40, 0], "end": [40, 0]}},
            "o": {"op": "path", "inputs": {"fill": "g"}, "params": {"d": BOX, "position": [x, 80]}}})
    };
    let (a, b) = (draw(&mut r, nodes(60), 0.0), draw(&mut r, nodes(150), 0.0));
    for (px, x) in [(&a, 60), (&b, 150)] {
        let (l, m, e) = (at(px, x - 38, 80), at(px, x, 80), at(px, x + 37, 80));
        assert!(l[0] > 240 && l[2] < 15, "{l:?}");
        assert!(m[0].abs_diff(127) < 5 && m[2].abs_diff(127) < 5, "{m:?}");
        assert!(e[0] < 15 && e[2] > 240, "{e:?}");
        assert_eq!(at(px, x, 20), [0; 4]);
    }
    // In a component, the fill may be what the component was given.
    let d = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "o",
            "components": {"cut": {"inputs": ["paint"], "params": {"soft": 0}, "output": "p", "nodes": {
                "p": {"op": "path", "inputs": {"fill": "$paint"}, "params": {"d": BOX, "position": [60, 80]}}}}},
            "nodes": {"red": {"op": "solid", "params": {"color": "#ff0000"}}, "o": {"op": "cut", "inputs": {"paint": "red"}}}})
        .to_string(),
    )
    .unwrap();
    let px = r.render_rgba8(&d, 0.0).unwrap().0;
    assert_eq!(at(&px, 60, 80), [255, 0, 0, 255]);
    assert_eq!(at(&px, 150, 80), [0; 4]);
}

#[test]
fn fill_and_outline_soft_and_rough_edges() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let path = |more: Value| {
        let mut p = json!({"d": BOX, "color": "#ff0000", "position": [100, 80]});
        p.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        json!({"o": {"op": "path", "params": p}})
    };
    let px = draw(&mut r, path(json!({"stroke": 8, "stroke_color": "#0000ff"})), 0.0);
    assert_eq!(at(&px, 100, 80), [255, 0, 0, 255]);
    assert_eq!(at(&px, 100, 41), [0, 0, 255, 255]);
    let px = draw(&mut r, path(json!({"feather": 6})), 0.0);
    assert!(at(&px, 100, 80)[3] > 250 && (60..200).contains(&at(&px, 100, 40)[3]));
    let edge = |px: &[u8]| -> Vec<usize> {
        (64..136)
            .map(|x| (0..H).find(|&y| at(px, x, y)[3] > 128).unwrap())
            .collect()
    };
    let rough = path(json!({"rough": [6, 12], "boil": 5}));
    let (a, b, later) = (
        edge(&draw(&mut r, rough.clone(), 0.0)),
        edge(&draw(&mut r, rough.clone(), 0.1)),
        edge(&draw(&mut r, rough, 0.3)),
    );
    assert!(a.iter().max().unwrap() - a.iter().min().unwrap() >= 4, "{a:?}");
    assert_eq!(a, b);
    assert_ne!(a, later);
    let still = path(json!({"rough": [6, 12]}));
    assert_eq!(edge(&draw(&mut r, still.clone(), 0.0)), edge(&draw(&mut r, still, 3.0)));
}
