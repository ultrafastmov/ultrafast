//! Textures, fills, outlines and rough edges of paths, in pixels.

ultrafast_test_cache::own!();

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

/// Where a path's fill is clear the path is clear too: ripples as a
/// puddle's fill draw their rings on what is under it, as the same ripples
/// cut to the puddle do. A `multiply` blend of the white shape over the fill
/// laid the shape's white wherever the fill was clear: the puddle came out
/// a plain white (Dexter's mansion shot).
#[test]
fn a_fill_clear_in_places_leaves_the_shape_clear_there() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let puddle = "M20 80C60 60 180 58 220 80C180 100 60 102 20 80Z";
    let ripples = json!({"op": "ripples", "params": {"spacing": 20, "squash": 0.3, "radius": 12, "thickness": 1.6,
        "color": "#c9daec", "opacity": 0.6, "seed": 3}});
    let ground = json!({"op": "solid", "params": {"color": "#202838"}});
    let filled = json!({"bg": ground, "rip": ripples,
        "p": {"op": "path", "inputs": {"fill": "rip"}, "params": {"d": puddle, "toon": false}},
        "o": {"op": "over", "inputs": ["bg", "p"]}});
    let cut = json!({"bg": ground, "rip": ripples,
        "shape": {"op": "path", "params": {"d": puddle, "toon": false}},
        "p": {"op": "mask", "inputs": {"source": "rip", "matte": "shape"}},
        "o": {"op": "over", "inputs": ["bg", "p"]}});
    for t in [0.0, 0.7] {
        let (a, b) = (draw(&mut r, filled.clone(), t), draw(&mut r, cut.clone(), t));
        let off = a.iter().zip(&b).map(|(p, q)| p.abs_diff(*q)).max().unwrap();
        assert!(off <= 1, "at {t}: {off} levels from the ripples cut to the puddle");
        let (mut rings, mut ground) = (0, 0);
        for y in 66..94 {
            for x in 40..200 {
                let p = at(&a, x, y);
                rings += (p[2] > 90) as usize;
                ground += (p[..3] == [0x20, 0x28, 0x38]) as usize;
            }
        }
        assert!(
            rings > 20 && ground > 2000,
            "at {t}: {rings} px of ring, {ground} of ground"
        );
    }
    // A fill that fades out leaves the shape fading with it.
    let fading = json!({"g": {"op": "gradient", "params": {"a": "#ff0000", "b": "#ff000000", "start": [-40, 0], "end": [40, 0]}},
        "o": {"op": "path", "inputs": {"fill": "g"}, "params": {"d": BOX, "position": [100, 80], "toon": false}}});
    let px = draw(&mut r, fading, 0.0);
    let (l, m, e) = (at(&px, 62, 80), at(&px, 100, 80), at(&px, 138, 80));
    assert!(l[0] > 240 && l[3] > 240, "{l:?}");
    assert!(m[3].abs_diff(128) < 8 && m[1] == 0, "{m:?}");
    assert!(e[3] < 8, "{e:?}");
}

/// A filled path under a light takes it: its fill is multiplied by the
/// shape in white, lit, so a white fill shows the light's own tones and a
/// half-clear one the same tones half clear.
#[test]
fn a_fill_takes_its_shapes_light() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let lit = |fill: Option<&str>| {
        let mut p =
            json!({"op": "path", "params": {"d": BOX, "position": [100, 80], "tones": "#800000 #000080 #008000"}});
        let mut nodes = json!({"o": {"op": "toon", "inputs": {"source": "p"}, "params": {"angle": -90, "lit_width": 10, "shade_width": 10}}});
        if let Some(color) = fill {
            p["inputs"] = json!({"fill": "f"});
            nodes["f"] = json!({"op": "solid", "params": {"color": color}});
        }
        nodes["p"] = p;
        nodes
    };
    let plain = draw(&mut r, lit(None), 0.0);
    let (white, half) = (
        draw(&mut r, lit(Some("#ffffff")), 0.0),
        draw(&mut r, lit(Some("#ffffff80")), 0.0),
    );
    for (x, y, tone) in [(100, 45, 1), (100, 80, 0), (100, 115, 2)] {
        let (p, w, h) = (at(&plain, x, y), at(&white, x, y), at(&half, x, y));
        assert!(p[tone] > 100, "{p:?}");
        assert!(
            p.iter().zip(w).all(|(a, b)| a.abs_diff(b) <= 1),
            "{x},{y}: {p:?} lit, {w:?} filled white"
        );
        assert!(
            h[3].abs_diff(128) <= 2 && h[tone] > 60,
            "{x},{y}: {h:?} filled half clear"
        );
        assert!((0..3).filter(|c| *c != tone).all(|c| h[c] < 10), "{x},{y}: {h:?}");
    }
}

/// `composite` `multiply` multiplies each channel and the alpha, so it shows
/// only where both are, in the colours of both.
#[test]
fn composite_multiply_takes_each_channel_and_alpha_of_both() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let px = draw(
        &mut r,
        json!({"a": {"op": "shape", "params": {"kind": "rect", "size": [100, 100], "center": [80, 80], "color": "#ffff00"}},
            "b": {"op": "shape", "params": {"kind": "rect", "size": [100, 100], "center": [160, 80], "color": "#00ffff80"}},
            "o": {"op": "composite", "params": {"operator": "multiply"}, "inputs": {"fg": "a", "bg": "b"}}}),
        0.0,
    );
    // Yellow times half-clear cyan: half-clear green, where both are only.
    let both = at(&px, 120, 80);
    assert!(both[0] == 0 && both[2] == 0 && both[3].abs_diff(128) <= 1, "{both:?}");
    assert!(both[1] > 180, "{both:?}");
    assert_eq!(at(&px, 50, 80), [0; 4]);
    assert_eq!(at(&px, 190, 80), [0; 4]);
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

/// A path's soft edge is sized in the path's own space, as its outline is:
/// its own scale (here keyed, and two ways, and turned) sizes it as a
/// `transform` over it does, and the same as drawing it that size.
#[test]
fn a_soft_edge_scales_with_its_path() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let big = "M-400 -400h800v800h-800Z";
    let path = |d: &str, more: Value| {
        let mut p = json!({"d": d, "color": "#ff0000", "anchor": [0, 0], "position": [120, 80]});
        p.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        json!({"o": {"op": "path", "params": p}})
    };
    let moved = |d: &str, more: Value, by: Value| {
        let mut p = json!({"d": d, "color": "#ff0000"});
        p.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        json!({"p": {"op": "path", "params": p},
            "o": {"op": "transform", "inputs": {"source": "p"}, "params": by}})
    };
    // (How far apart in cover: the paint is one color.)
    let apart = |a: &[u8], b: &[u8]| {
        a.iter()
            .zip(b)
            .skip(3)
            .step_by(4)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap()
    };
    // Scaled to a tenth: an edge 6 px soft, as the box drawn that size.
    let own = draw(&mut r, path(big, json!({"scale": 0.1, "feather": 60})), 0.0);
    let small = draw(&mut r, path(BOX, json!({"feather": 6})), 0.0);
    assert!(apart(&own, &small) <= 1, "{}", apart(&own, &small));
    assert!(at(&own, 120, 80)[3] > 250 && (60..200).contains(&at(&own, 120, 40)[3]));
    let keys = json!({"keys": [{"t": 0, "v": 0.05, "ease": "linear"}, {"t": 2, "v": 0.15}]});
    let keyed = draw(&mut r, path(big, json!({"scale": keys, "feather": 60})), 1.0);
    assert!(apart(&keyed, &small) <= 1, "{}", apart(&keyed, &small));
    // Two ways and turned: as a transform over it shows it.
    let (scale, turn, d) = (json!([0.6, 0.3]), 30, "M-100 -100h200v200h-200Z");
    let own = draw(
        &mut r,
        path(d, json!({"scale": scale, "rotation": turn, "feather": 20})),
        0.0,
    );
    let by = json!({"anchor": [0, 0], "position": [120, 80], "scale": scale, "rotation": turn});
    let under = draw(&mut r, moved(d, json!({"feather": 20}), by), 0.0);
    assert!(apart(&own, &under) <= 3, "{}", apart(&own, &under));
}

/// Grain shown far bigger than it is drawn: its specks are shown smooth, not
/// as squares, and as strong on the way there.
#[test]
fn grain_shown_big_has_no_squares() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let grain = |scale: f64, texture_scale: f64| {
        json!({"o": {"op": "path", "params": {"d": BOX, "color": "#a06040", "position": [120, 80], "scale": scale,
            "texture": "grain", "texture_scale": texture_scale, "texture_amount": 1.5}}})
    };
    // Neighbours along a row that are the same color; and how far colors
    // spread.
    let patch = |px: &[u8]| {
        let (mut same, mut pairs, mut sum, mut sq) = (0, 0, 0.0, 0.0);
        for y in 60..100 {
            for x in 100..140 {
                let (p, q) = (at(px, x, y), at(px, x + 1, y));
                same += usize::from(p == q);
                pairs += 1;
                let v = p[0] as f64;
                (sum, sq) = (sum + v, sq + v * v);
            }
        }
        let n = pairs as f64;
        (same as f64 / n, (sq / n - (sum / n).powi(2)).sqrt())
    };
    // Specks 9 texels wide, and 3 (half way to smooth).
    let (_, smooth) = patch(&draw(&mut r, grain(1.0, 6.0), 0.0));
    let (_, half) = patch(&draw(&mut r, grain(1.0, 2.0), 0.0));
    assert!((half / smooth - 1.0).abs() < 0.2, "{half} half way, {smooth} smooth");
    for (scale, texture_scale) in [(1.0, 6.0), (2.5, 3.0), (6.0, 1.0)] {
        let (same, spread) = patch(&draw(&mut r, grain(scale, texture_scale), 0.0));
        assert!(
            same < 0.25,
            "scale {scale}, texture_scale {texture_scale}: {same} of neighbours alike"
        );
        assert!(
            (spread / smooth - 1.0).abs() < 0.2,
            "scale {scale}, texture_scale {texture_scale}: spread {spread}, {smooth}"
        );
    }
}
