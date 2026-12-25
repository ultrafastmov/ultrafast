//! Flat 3D, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 320;
const H: usize = 200;

fn draw(r: &mut Renderer, nodes: Value, t: f64) -> Vec<u8> {
    draw_in(r, json!({"width": W, "height": H, "fps": 30, "duration": 4}), nodes, t)
}

fn draw_in(r: &mut Renderer, format: Value, nodes: Value, t: f64) -> Vec<u8> {
    let d = Document::from_json(&json!({"version": 1, "format": format, "output": "o", "nodes": nodes}).to_string())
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

/// A town with a low house in front and a tall one behind, and a person
/// `units` px a world unit high pinned at `at`.
fn street(at: Value, more: Value) -> Value {
    let mut nodes = town(
        json!({
            "block": {"op": "mesh", "items": [
                {"at": [4, -2, 4], "size": [2, 2.2, 2], "color": "#40a060"},
                {"at": [-4, -2, -4], "size": [3, 6, 3], "color": "#a04060"},
                {"at": [0, -2.2, 0], "size": [30, 0.2, 30], "color": "#d8c8a0"}]},
            "scene": {"op": "render3d", "inputs": {"camera": "cam", "sun": "sun", "block": "block"},
                "params": {"shading": "toon", "background": "#86b8d8"}},
            "man": {"op": "path", "params": {"d": "M-8 -70L8 -70L8 0L-8 0Z", "color": "#202060"}},
            "there": {"op": "pin3d", "inputs": {"source": "man", "scene": "scene"}, "params": {"at": at, "units": 20}},
            "o": {"op": "over", "inputs": ["scene", "there"]}}),
        json!({}),
    );
    for (k, v) in more.as_object().unwrap() {
        nodes[k] = v.clone();
    }
    nodes
}

fn is_man(p: [u8; 4]) -> bool {
    p.iter().zip([0x20, 0x20, 0x60]).all(|(a, b)| a.abs_diff(b) < 10)
}

fn man(px: &[u8]) -> usize {
    (0..W * H)
        .filter(|i| is_man([px[i * 4], px[i * 4 + 1], px[i * 4 + 2], px[i * 4 + 3]]))
        .count()
}

#[test]
fn a_pinned_person_passes_behind_a_house() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // In the open, behind the low house, and in front of the tall one.
    let open = man(&draw(&mut r, street(json!([4, -2, -1]), json!({})), 0.0));
    let behind = man(&draw(&mut r, street(json!([2.6, -2, 2.6]), json!({})), 0.0));
    let before = man(&draw(&mut r, street(json!([-1, -2, -1]), json!({})), 0.0));
    let label = man(&draw(
        &mut r,
        street(
            json!([2.6, -2, 2.6]),
            json!({"there": {"op": "pin3d", "inputs": {"source": "man", "scene": "scene"},
                "params": {"at": [2.6, -2, 2.6], "units": 20, "behind": false}}}),
        ),
        0.0,
    ));
    // (Between two columns of pixels it has one less that is all its own.)
    let alike = |a: usize, b: usize| a.abs_diff(b) < 120;
    assert!(open > 900 && alike(before, open), "{open} {before}");
    assert!(behind > 100 && behind < open * 7 / 10, "{behind} of {open}");
    assert!(alike(label, open), "{label} {open}");
}

#[test]
fn its_edges_are_the_houses_edges() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let at = json!([2.6, -2, 2.6]);
    let all = draw(&mut r, street(at.clone(), json!({})), 0.0);
    // The same from its parts: the town, the house in front of them alone,
    // and the person alone.
    let only = |o: &str| json!({"o": {"op": "opacity", "inputs": {"source": o}}});
    let town = draw(&mut r, street(at.clone(), only("scene")), 0.0);
    let person = draw(&mut r, street(at.clone(), only("there")), 0.0);
    let alone = draw(
        &mut r,
        street(
            at.clone(),
            json!({"o": {"op": "opacity", "inputs": {"source": "there"}},
                "there": {"op": "pin3d", "inputs": {"source": "man", "scene": "scene"}, "params": {"at": at, "units": 20, "behind": false}}}),
        ),
        0.0,
    );
    let front = draw(
        &mut r,
        street(
            json!([2.6, -2, 2.6]),
            json!({"o": {"op": "opacity", "inputs": {"source": "scene"}},
                "block": {"op": "mesh", "items": [{"at": [4, -2, 4], "size": [2, 2.2, 2], "color": "#40a060"}]},
                "scene": {"op": "render3d", "inputs": {"camera": "cam", "sun": "sun", "block": "block"}, "params": {"shading": "toon"}}}),
        ),
        0.0,
    );
    let lin = |c: u8| {
        let c = c as f64 / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    // (Straight colors; premultiplied, linear.)
    let of = |px: &[u8], i: usize| {
        let a = px[i * 4 + 3] as f64 / 255.0;
        [0, 1, 2, 3].map(|k| if k == 3 { a } else { lin(px[i * 4 + k]) * a })
    };
    let (mut worst, mut mixed) = (0.0f64, 0);
    for i in 0..W * H {
        let (s, f, p) = (of(&town, i), of(&front, i), of(&alone, i));
        let want = [0, 1, 2].map(|k| s[k] * (1.0 - p[3]) + p[3] * f[k] + (1.0 - f[3]) * p[k]);
        let is = of(&all, i);
        for k in 0..3 {
            worst = worst.max((is[k] - want[k]).abs());
        }
        mixed += (f[3] > 0.1 && f[3] < 0.9 && p[3] > 0.5) as usize;
    }
    // (There are pixels on the house's edge over the person, or this says
    // nothing.)
    assert!(mixed > 10, "{mixed}");
    assert!(worst < 0.02, "{worst}");
    // The layer by itself is cut to where the person is.
    let grown = (0..W * H)
        .filter(|i| person[i * 4 + 3] > alone[i * 4 + 3].saturating_add(2))
        .count();
    assert_eq!(grown, 0);
}

#[test]
fn they_walk_behind_it_frame_by_frame_and_blurred() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let walk = json!({"keys": [[0, [5.5, -2, -0.5]], [1, [-0.5, -2, 5.5]]]});
    let mut seen = Vec::new();
    for k in 0..=10 {
        let t = k as f64 / 10.0;
        seen.push(man(&draw(&mut r, street(walk.clone(), json!({})), t)));
    }
    let (most, least) = (*seen.iter().max().unwrap(), *seen.iter().min().unwrap());
    assert!(seen[0] > 500 && least < most * 7 / 10, "{seen:?}");
    // A camera that turns at the same time: what hides them turns too.
    let mut nodes = street(walk, json!({}));
    nodes["cam"]["params"]["orbit"] = json!({"keys": [[0, [35, 35.26, 50]], [1, [55, 35.26, 50]]]});
    let turned = man(&draw(&mut r, nodes.clone(), 0.5));
    assert!(turned < most * 8 / 10, "{turned} {most}");
    // Blurred: where the house is in every sample, the person is in none.
    // (Within its faces: what moves decides how often each film is drawn in a
    // frame, and edges show it.)
    let blur = json!({"width": W, "height": H, "fps": 30, "duration": 4, "motion_blur": {"samples": 8, "shutter": 1}});
    let mut town = nodes.clone();
    town["o"] = json!({"op": "opacity", "inputs": {"source": "scene"}});
    let mut house = town.clone();
    house["block"] = json!({"op": "mesh", "items": [{"at": [4, -2, 4], "size": [2, 2.2, 2], "color": "#40a060"}]});
    house["scene"]["params"]["background"] = json!("#00000000");
    let (mut differ, mut within) = (0, 0);
    for k in [12, 15, 18] {
        let t = k as f64 / 30.0;
        let all = draw_in(&mut r, blur.clone(), nodes.clone(), t);
        let town = draw_in(&mut r, blur.clone(), town.clone(), t);
        let house = draw_in(&mut r, blur.clone(), house.clone(), t);
        let close =
            |a: &[u8], b: &[u8], i: usize, j: usize, by: u8| (0..4).all(|c| a[i * 4 + c].abs_diff(b[j * 4 + c]) < by);
        for y in 1..H - 1 {
            for x in 1..W - 1 {
                let i = y * W + x;
                let same = close(&all, &town, i, i, 3);
                differ += !same as usize;
                let around = (y - 1..=y + 1).flat_map(|y| (x - 1..=x + 1).map(move |x| y * W + x));
                if house[i * 4 + 3] == 255 && around.into_iter().all(|j| close(&house, &house, i, j, 2)) {
                    within += 1;
                    assert!(same, "at {t}: {x} {y}");
                }
            }
        }
    }
    assert!(within > 3000, "{within}");
    assert!(differ > 1500, "{differ}");
}
