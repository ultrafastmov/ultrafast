//! Crowds (`instances`), in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 320;
const H: usize = 200;

fn draw(r: &mut Renderer, nodes: Value, t: f64) -> Vec<u8> {
    let doc = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
            "output": "o", "nodes": nodes})
        .to_string(),
    )
    .unwrap();
    let px = r.render_rgba8(&doc, t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    px
}

/// Share of pixels that differ clearly, as light over black. (Edge pixels may
/// be a few percent softer: the color of a nearly clear one says nothing.)
fn off(a: &[u8], b: &[u8]) -> f64 {
    let light = |p: &[u8], i: usize| (p[i] as f64 / 255.0).powf(2.2) * p[3] as f64 / 255.0;
    let n = a.chunks_exact(4).zip(b.chunks_exact(4));
    let far = n.filter(|(p, q)| (0..3).any(|i| (light(p, i) - light(q, i)).abs() > 0.2));
    far.count() as f64 / (W * H) as f64
}

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

/// A figure around its feet at (0, 0): a red body, a blue flag on its right.
fn figure() -> Value {
    json!({"body": {"op": "path", "params": {"d": "M-10 -50h20v50h-20Z", "color": "#d02020"}},
        "flag": {"op": "path", "params": {"d": "M10 -50h24v14h-24Z", "color": "#2030d0"}},
        "man": {"op": "over", "inputs": ["body", "flag"]}})
}

fn with(mut a: Value, b: Value) -> Value {
    a.as_object_mut().unwrap().extend(b.as_object().unwrap().clone());
    a
}

#[test]
fn copies_are_the_layer_itself() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let copies = with(
        figure(),
        json!({"o": {"op": "instances", "inputs": {"source": "man"}, "params": {"points": [60, 120, 200, 160], "scale": 1.5}}}),
    );
    let put = |x: i32, y: i32| json!({"op": "transform", "inputs": {"source": "man"}, "params": {"anchor": [0, 0], "position": [x, y], "scale": 1.5}});
    let by_hand = with(
        figure(),
        json!({"a": put(60, 120), "b": put(200, 160), "o": {"op": "over", "inputs": ["a", "b"]}}),
    );
    let (a, b) = (draw(&mut r, copies, 0.0), draw(&mut r, by_hand, 0.0));
    assert!(off(&a, &b) < 0.004, "{}", off(&a, &b));
    assert_eq!(at(&a, 60, 100)[0], 0xd0);
}

/// So are those of layers that only the frame would seem to end: all of them is
/// copied, not only what of it is on the frame where it is drawn.
#[test]
fn copies_of_what_spreads_are_the_layer_itself() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let layers = [
        (
            "a light of its own",
            json!({"one": {"op": "toon", "inputs": {"source": "man"}}}),
        ),
        (
            "a glow",
            json!({"halo": {"op": "gradient", "params": {"kind": "radial", "center": [0, -30], "radius": 36,
                "stops": "0:#ffe0a0, 0.7:#ffe0a0, 1:#ffe0a000"}},
                "one": {"op": "over", "inputs": ["halo", "man"]}}),
        ),
        (
            "sparks",
            json!({"dots": {"op": "particles", "params": {"position": [-5, -30], "rate": 40, "life": [1, 1], "speed": [10, 30],
                "spread": 360, "gravity": [0, 0], "size": [12, 12], "fade_in": 0, "fade_out": 0, "color_start": "#40ff60"}},
                "one": {"op": "over", "inputs": ["man", "dots"]}}),
        ),
        (
            "an outlined figure",
            json!({"one": {"op": "stroke_outline", "inputs": {"source": "man"}, "params": {"width": 5, "color": "#ffffff"}}}),
        ),
        (
            "what shows where another is bright",
            json!({"dark": {"op": "solid", "params": {"color": "#000000"}}, "red": {"op": "solid", "params": {"color": "#c03020"}},
                "pale": {"op": "path", "params": {"d": "M-14 -56h40v56h-40Z", "color": "#ffffff"}},
                "lit": {"op": "over", "inputs": ["dark", "pale"]},
                "matte": {"op": "levels", "inputs": {"source": "lit"}, "params": {"in_black": 0.1, "in_white": 0.9}},
                "one": {"op": "mask", "inputs": {"source": "red", "matte": "matte"}, "params": {"mode": "luma"}}}),
        ),
        (
            "a shifted figure",
            json!({"map": {"op": "solid", "params": {"color": "#00ff00"}},
                "one": {"op": "displace", "inputs": {"source": "man", "map": "map"}, "params": {"amount": [16, 12]}}}),
        ),
    ];
    for (what, layer) in layers {
        let one = with(figure(), layer);
        let copies = with(
            one.clone(),
            json!({"o": {"op": "instances", "inputs": {"source": "one"}, "params": {"points": [60, 120, 200, 160], "scale": 1.5}}}),
        );
        let put = |x: i32, y: i32| json!({"op": "transform", "inputs": {"source": "one"}, "params": {"anchor": [0, 0], "position": [x, y], "scale": 1.5}});
        let by_hand = with(
            one,
            json!({"a": put(60, 120), "b": put(200, 160), "o": {"op": "over", "inputs": ["a", "b"]}}),
        );
        let (a, b) = (draw(&mut r, copies, 1.5), draw(&mut r, by_hand, 1.5));
        let shows = b.chunks_exact(4).filter(|p| p[3] > 128).count();
        assert!(shows > 4000, "{what}: {shows} px show");
        assert!(off(&a, &b) < 0.006, "{what}: {}", off(&a, &b));
    }
}

/// What a drawing puts a long way off, as it is not to be seen, takes nothing of
/// the sheet its copies are stamped from, and nor does what never shows; what one
/// of them shows does.
#[test]
fn what_is_not_seen_does_not_blur_the_copies() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let put = |of: &str, x: i32, y: i32, scale: f64| json!({"op": "transform", "inputs": {"source": of}, "params": {"anchor": [0, 0], "position": [x, y], "scale": scale}});
    let one = with(
        figure(),
        json!({"hat": {"op": "path", "params": {"d": "M-10 -70h20v20h-20Z", "color": "#20c040"}},
            "away": put("hat", 0, 40000, 1.0),
            "farther": {"op": "instances", "inputs": {"source": "hat"}, "params": {"points": [0, -90000, 70000, 0, 150000, 0, 240000, 0]}},
            "sheet": {"op": "path", "params": {"d": "M-3000 -3000h6000v6000h-6000Z", "color": "#101018", "opacity": {"expr": "0.5 * 0"}}},
            "one": {"op": "over", "inputs": ["sheet", "man", "away", "farther"]}}),
    );
    let copies = |points: Value| {
        with(
            one.clone(),
            json!({"o": {"op": "instances", "inputs": {"source": "one"}, "params": {"points": points, "scale": 1.5}}}),
        )
    };
    let by_hand = with(
        one.clone(),
        json!({"a": put("one", 60, 120, 1.5), "b": put("one", 200, 160, 1.5), "o": {"op": "over", "inputs": ["a", "b"]}}),
    );
    let (a, b) = (
        draw(&mut r, copies(json!([60, 120, 200, 160])), 0.0),
        draw(&mut r, by_hand, 0.0),
    );
    assert!(off(&a, &b) < 0.004, "{}", off(&a, &b));
    // (Another copy shows the hat: all of them have it, if not as sharp.)
    let c = draw(&mut r, copies(json!([60, 120, 200, 160 - 60000])), 0.0);
    let green = c.chunks_exact(4).filter(|p| p[1] > p[0] && p[3] > 0).count();
    assert!(green > 100, "{green}");
}

/// A crowd of crowds beside another crowd of the same figure, seen closer.
#[test]
fn copies_of_copies_are_the_layer_itself() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let crowd = |of: &str, points: Value, scale: f64| json!({"op": "instances", "inputs": {"source": of}, "params": {"points": points, "scale": scale}});
    let put = |of: &str, x: f64, y: f64, scale: f64| json!({"op": "transform", "inputs": {"source": of}, "params": {"anchor": [0, 0], "position": [x, y], "scale": scale}});
    let closer = |of: &str| put(of, 0.0, 0.0, 2.0);
    let copies = with(
        figure(),
        json!({"pair": crowd("man", json!([0, 0, 50, 0]), 1.0), "rows": crowd("pair", json!([20, 40, 20, 80]), 0.5),
            "one": crowd("man", json!([110, 70]), 0.8), "all": {"op": "over", "inputs": ["rows", "one"]}, "o": closer("all")}),
    );
    let by_hand = with(
        figure(),
        json!({"left": put("man", 0.0, 0.0, 1.0), "right": put("man", 50.0, 0.0, 1.0), "pair": {"op": "over", "inputs": ["left", "right"]},
            "back": put("pair", 20.0, 40.0, 0.5), "front": put("pair", 20.0, 80.0, 0.5), "rows": {"op": "over", "inputs": ["back", "front"]},
            "one": put("man", 110.0, 70.0, 0.8), "all": {"op": "over", "inputs": ["rows", "one"]}, "o": closer("all")}),
    );
    let (a, b) = (draw(&mut r, copies, 0.0), draw(&mut r, by_hand, 0.0));
    assert!(off(&a, &b) < 0.006, "{}", off(&a, &b));
    for (x, y) in [(40, 60), (90, 60), (40, 140), (90, 140), (220, 100)] {
        assert_eq!(at(&a, x, y)[0], 0xd0, "{x} {y}");
    }
}

#[test]
fn a_camera_keeps_copies_sharp() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let zoom = |source: &str| json!({"op": "transform", "inputs": {"source": source}, "params": {"anchor": [100, 80], "position": [160, 100], "scale": 4}});
    let copies = with(
        figure(),
        json!({"c": {"op": "instances", "inputs": {"source": "man"}, "params": {"points": [100, 100], "scale": 0.8}}, "o": zoom("c")}),
    );
    let by_hand = with(
        figure(),
        json!({"c": {"op": "transform", "inputs": {"source": "man"}, "params": {"anchor": [0, 0], "position": [100, 100], "scale": 0.8}}, "o": zoom("c")}),
    );
    let (a, b) = (draw(&mut r, copies, 0.0), draw(&mut r, by_hand, 0.0));
    assert!(off(&a, &b) < 0.004, "{}", off(&a, &b));
}

/// The camera comes closer, and in the middle of a frame's shutter the copies
/// are drawn sharper from there on: that frame shows them once, like any other.
#[test]
fn copies_drawn_sharper_from_a_frame_on_show_no_ghost_in_it() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let push = json!({"keys": [[0, 1, "linear"], [4, 1.5]]});
    let film = |blur: bool| {
        let mut d = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "o",
            "nodes": with(figure(), json!({
                "c": {"op": "instances", "inputs": {"source": "man"}, "params": {"points": [60, 120, 160, 150, 230, 90], "clock": [0, 1], "moments": 3}},
                "o": {"op": "transform", "inputs": {"source": "c"}, "params": {"anchor": [160, 100], "position": [160, 100], "scale": push}}}))});
        if blur {
            d["format"]["motion_blur"] = json!({"samples": 8, "shutter": 0.5});
        }
        Document::from_json(&d.to_string()).unwrap()
    };
    // (At 1.3333 times it steps: at 2.6667 s, frame 80.)
    for frame in [79, 80, 81] {
        let t = frame as f64 / 30.0;
        let (a, b) = (
            r.render_rgba8(&film(true), t).unwrap().0,
            r.render_rgba8(&film(false), t).unwrap().0,
        );
        assert!(off(&a, &b) < 0.004, "frame {frame}: {}", off(&a, &b));
    }
}

#[test]
fn a_flipped_copy_turns_and_its_light_does_not() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let lit = json!({"body": {"op": "path", "params": {"d": "M-20 -60h40v60h-40Z", "tones": "#ff0000 #0000ff #00ff00"}},
        "flag": {"op": "path", "params": {"d": "M20 -60h20v10h-20Z", "color": "#ffffff", "toon": false}},
        "man": {"op": "over", "inputs": ["body", "flag"]},
        "crowd": {"op": "instances", "inputs": {"source": "man"}, "params": {"points": [100, 120, 220, 120], "flip": {"keys": [[0, 1]]}}},
        "o": {"op": "toon", "inputs": {"source": "crowd"}, "params": {"angle": 180, "lit_width": 8, "shade_width": 8}}});
    let px = draw(&mut r, lit, 0.0);
    for x in [100, 220] {
        // The flag is on the other side, the light still from the left.
        assert!(at(&px, x - 30, 65)[0] > 240 && at(&px, x + 30, 65)[3] == 0, "{x}");
        assert!(at(&px, x - 17, 100)[1] > 240, "{:?}", at(&px, x - 17, 100));
        assert!(at(&px, x + 17, 100)[2] > 240, "{:?}", at(&px, x + 17, 100));
    }
}

#[test]
fn copies_start_at_different_moments() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // A block that fades from black to red in a second.
    let nodes = json!({"b": {"op": "path", "params": {"d": "M-8 -8h16v16h-16Z", "color": {"keys": [[0, "#000000"], [1, "#ff0000"]]}}},
        "k": {"op": "path", "params": {"d": "M-8 8h16v2h-16Z", "color": "#ffffff"}}, "m": {"op": "over", "inputs": ["b", "k"]},
        "o": {"op": "instances", "inputs": {"source": "m"}, "params": {"grid": [10, 5], "spacing": 30, "position": [20, 20],
            "clock": [0, 1], "moments": 4}}});
    let px = draw(&mut r, nodes, 0.0);
    let reds: std::collections::BTreeSet<u8> = (0..50)
        .map(|i| at(&px, 20 + (i % 10) * 30, 20 + (i / 10) * 30)[0] / 8)
        .collect();
    assert_eq!(reds.len(), 4, "{reds:?}");
}

#[test]
fn still_paths_are_merged_and_overlaps_stay_whole() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let nodes = json!({"b": {"op": "path", "params": {"d": "M-10 -20 L14 -20 L10 20 L-10 20 Z", "color": "#208020"}},
        "o": {"op": "instances", "inputs": {"source": "b"}, "params": {"points": [100, 100, 108, 104, 116, 100, 124, 104], "flip": 0.5}}});
    let px = draw(&mut r, nodes, 0.0);
    assert!(
        (94..130).all(|x| at(&px, x, 100)[3] > 250),
        "a hole where copies overlap"
    );
}

#[test]
fn copies_hide_behind_something() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let nodes = with(
        figure(),
        json!({"wall": {"op": "path", "params": {"d": "M0 0h160v200h-160Z", "color": "#ffffff"}},
            "o": {"op": "instances", "inputs": {"source": "man", "behind": "wall"}, "params": {"points": [80, 120, 240, 120]}}}),
    );
    let px = draw(&mut r, nodes, 0.0);
    assert_eq!(at(&px, 80, 100)[3], 0);
    assert_eq!(at(&px, 240, 100)[0], 0xd0);
}

#[test]
fn crowds_work_inside_shots_and_components() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let doc = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "o",
            "components": {"walker": {"output": "b", "nodes": {
                "b": {"op": "path", "params": {"d": "M-6 -30h12v30h-12Z", "color": "#ffffff", "rotation": {"keys": [[0, -20], [1, 20]]}}}}}},
            "nodes": {"w": {"op": "walker"},
                "c": {"op": "instances", "inputs": {"source": "w"}, "params": {"scatter": [20, 60, 280, 120], "count": 30, "clock": [0, 1]}},
                "o": {"op": "sequence", "items": [{"source": "c", "start": 1}]}}})
        .to_string(),
    )
    .unwrap();
    let shown = |px: &[u8]| px.chunks_exact(4).filter(|p| p[3] > 128).count();
    let px = r.render_rgba8(&doc, 1.5).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    assert!((5000..11000).contains(&shown(&px)), "{}", shown(&px));
    // (A copy that starts ahead is there from the shot's first frame.)
    let px = r.render_rgba8(&doc, 1.0).unwrap().0;
    assert!((5000..11000).contains(&shown(&px)), "{}", shown(&px));
    assert_eq!(shown(&r.render_rgba8(&doc, 0.9).unwrap().0), 0);
}

/// A crowd whose people sway each in their own time puts its hands up when the
/// film says so.
#[test]
fn a_crowd_does_together_what_the_film_keys_on_it() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut crowd = |up: Value, t: f64| {
        let path = |d: &str, c: &str| json!({"op": "path", "params": {"d": d, "color": c, "toon": false}});
        let doc = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 8}, "output": "o",
            "components": {"crowd": {"output": "row", "params": {"up": 0}, "nodes": {
                "body": path("M-10 -60h20v60h-20Z", "#d02020"),
                "arm": path("M-4 -58h8v34h-8Z", "#2030d0"),
                "man": {"op": "rig", "params": {"pose_up": "$up"}, "items": [
                    {"id": "torso", "source": "body", "pivot": [0, 0], "turn": {"expr": "12 * sin(t * 3)"}},
                    {"id": "arm_near", "source": "arm", "parent": "torso", "pivot": [0, -56], "tip": [0, -24], "arm": "near"},
                    {"pose": "up", "arm_near": -170}]},
                "row": {"op": "instances", "inputs": {"source": "man"},
                    "params": {"points": [60, 120, 160, 150, 250, 120], "clock": [0, 1.5], "moments": 3}}}}},
            "nodes": {"o": {"op": "crowd", "params": {"up": up}}}});
        let px = r
            .render_rgba8(&Document::from_json(&doc.to_string()).unwrap(), t)
            .unwrap()
            .0;
        assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
        px
    };
    let keys = json!({"keys": [[5, 0], [6, 1]]});
    let (down, up) = (crowd(json!(0), 4.6), crowd(json!(1), 6.1));
    assert!(off(&down, &up) > 0.02);
    assert_eq!(off(&crowd(keys.clone(), 4.6), &down), 0.0);
    assert_eq!(off(&crowd(keys, 6.1), &up), 0.0);
}

#[test]
fn what_is_missing_is_said() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let doc = Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "o",
            "nodes": with(figure(), json!({"o": {"op": "instances", "inputs": {"source": "man"}}}))})
        .to_string(),
    )
    .unwrap();
    r.render_rgba8(&doc, 0.0).unwrap();
    assert!(r.diagnostics().iter().any(|d| d.message.contains("where copies go")));
}
