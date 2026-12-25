//! A frame is the same whichever frames were drawn before it, bit for bit.
//! Outlines are worked out at no size and no place of their own, cut for the
//! size each frame shows them at, and put where it shows them: none is moved
//! on from where an earlier frame had it. A layer that only turns is cut the
//! same at every angle, and nothing jumps as a layer grows or shrinks.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const STAR: &str = "M0 -40L10 -12L40 -12L16 6L25 36L0 18L-25 36L-16 6L-40 -12L-10 -12Z";
const LEAF: &str = "M0 0C20 -30 40 30 60 0C40 60 10 50 0 0Z";

fn doc(nodes: Value, output: &str, motion_blur: bool) -> Document {
    let mut format = json!({"width": 320, "height": 180, "fps": 30, "duration": 2});
    if motion_blur {
        format["motion_blur"] = json!({"samples": 6, "shutter": 0.5});
    }
    Document::from_json(&json!({"version": 1, "format": format, "output": output, "nodes": nodes}).to_string()).unwrap()
}

/// A value at each of `0` and `1` s.
fn keys(a: Value, b: Value) -> Value {
    json!({"keys": [{"t": 0, "v": a, "ease": "linear"}, {"t": 1, "v": b}]})
}

fn path(params: Value) -> Value {
    json!({"op": "path", "params": params})
}

fn text(params: Value) -> Value {
    json!({"op": "text", "params": params})
}

/// Two shapes and a line of text, under a camera of `params`, over a plain
/// background.
fn under_camera(params: Value) -> Value {
    json!({
        "bg": {"op": "solid", "params": {"color": "#202028"}},
        "star": path(json!({"d": STAR, "color": "#e0b030", "anchor": [0, 0], "position": [70, 60]})),
        "leaf": path(json!({"d": LEAF, "color": "#30a060", "stroke": 3, "cap": "round", "position": [180, 100]})),
        "word": text(json!({"text": "Winter", "size": 34, "color": "#f0f0f0", "position": [30, 150]})),
        "a": {"op": "over", "inputs": {"fg": "star", "bg": "leaf"}},
        "b": {"op": "over", "inputs": {"fg": "word", "bg": "a"}},
        "cam": {"op": "transform", "inputs": {"source": "b"}, "params": params},
        "out": {"op": "over", "inputs": {"fg": "cam", "bg": "bg"}},
    })
}

fn over(fg: &str, bg: &str) -> Value {
    json!({"op": "over", "inputs": {"fg": fg, "bg": bg}})
}

fn render(r: &mut Renderer, d: &Document, frame: u32) -> Vec<u8> {
    r.render_rgba8(d, frame as f64 / 30.0).unwrap().0
}

/// `d` drawn at `frame` by a renderer that has drawn nothing, and by ones
/// that drew other frames first.
fn same_after_any(name: &str, d: &Document) {
    let frame = 17;
    let mut fresh = Renderer::new(Device::new().unwrap()).unwrap();
    let want = render(&mut fresh, d, frame);
    let orders: [(&str, Vec<u32>); 4] = [
        ("the frames before it, in order", (0..frame).collect()),
        ("the frames after it, backward", (frame + 1..30).rev().collect()),
        ("frames far from it", vec![2, 29, 1]),
        ("itself", vec![frame]),
    ];
    for (what, before) in orders {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        for f in before {
            render(&mut r, d, f);
        }
        let got = render(&mut r, d, frame);
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        let worst = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(
            differ == 0,
            "{name}, after {what}: {differ} bytes differ, by up to {worst}"
        );
    }
}

/// `nodes` with and without motion blur.
fn same(name: &str, nodes: &Value) {
    for blur in [false, true] {
        same_after_any(&format!("{name}, motion blur {blur}"), &doc(nodes.clone(), "out", blur));
    }
}

#[test]
fn a_camera_that_pans_zooms_and_turns() {
    for (name, position, scale, rotation) in [
        (
            "pans",
            keys(json!([160, 90]), json!([220, 40])),
            json!([1.0, 1.0]),
            json!(0),
        ),
        (
            "zooms in",
            json!([160, 90]),
            keys(json!([0.7, 0.7]), json!([3.1, 3.1])),
            json!(0),
        ),
        (
            "zooms out",
            json!([160, 90]),
            keys(json!([3.1, 3.1]), json!([0.7, 0.7])),
            json!(0),
        ),
        (
            "turns",
            json!([160, 90]),
            json!([1.3, 1.3]),
            keys(json!([0.0]), json!([70.0])),
        ),
        (
            "squeezes",
            json!([160, 90]),
            keys(json!([1.0, 0.5]), json!([0.6, 1.9])),
            json!(0),
        ),
        (
            "drifts and tilts",
            keys(json!([140, 80]), json!([190, 100])),
            keys(json!([1.0, 1.0]), json!([1.05, 1.05])),
            keys(json!([-4.0]), json!([4.0])),
        ),
    ] {
        same(
            name,
            &under_camera(json!({"anchor": [160, 90], "position": position, "scale": scale, "rotation": rotation})),
        );
    }
}

#[test]
fn layers_that_move_turn_and_grow_on_their_own() {
    let layer = |params: Value| {
        let mut p = params;
        p["color"] = json!("#d05030");
        json!({"bg": {"op": "solid", "params": {"color": "#202028"}}, "mark": path(p), "out": over("mark", "bg")})
    };
    same(
        "a path that moves",
        &layer(json!({"d": STAR, "position": keys(json!([30, 40]), json!([291.3, 133.7]))})),
    );
    same(
        "a path that moves a little at a time",
        &layer(json!({"d": LEAF, "position": keys(json!([120.0, 70.0]), json!([121.7, 70.9]))})),
    );
    same(
        "a path that turns and grows",
        &layer(
            json!({"d": LEAF, "position": [160, 90], "anchor": [30, 20], "rotation": keys(json!([0.0]), json!([300.0])),
            "scale": keys(json!([0.4, 0.4]), json!([4.0, 4.0]))}),
        ),
    );
    let word = |params: Value| json!({"bg": {"op": "solid", "params": {"color": "#202028"}}, "word": text(params), "out": over("word", "bg")});
    same(
        "text that moves",
        &word(json!({"text": "Winter", "size": 40, "position": keys(json!([10.0, 60.0]), json!([151.3, 99.1]))})),
    );
    same(
        "text that types",
        &word(
            json!({"text": "Winter comes", "size": 30, "position": [20, 90], "reveal": keys(json!([0.0]), json!([12.0]))}),
        ),
    );
}

#[test]
fn a_moving_layer_under_a_moving_camera() {
    let nodes = json!({
        "bg": {"op": "solid", "params": {"color": "#202028"}},
        "ball": path(json!({"d": "M 20 0 A 20 20 0 1 1 -20 0 A 20 20 0 1 1 20 0 Z", "color": "#60b0f0",
            "position": keys(json!([40, 40]), json!([250, 120]))})),
        "ring": path(json!({"kind": "circle", "center": [160, 90], "radius": 70, "stroke": 2, "dash": [14, 9], "color": "#f0f0f0"})),
        "a": over("ball", "ring"),
        "cam": {"op": "transform", "inputs": {"source": "a"}, "params": {
            "anchor": [160, 90], "position": keys(json!([150, 100]), json!([175, 82])),
            "scale": keys(json!([0.9, 0.9]), json!([2.4, 2.4])), "rotation": keys(json!([0.0]), json!([11.0]))}},
        "out": over("cam", "bg"),
    });
    same("a ball and a dashed ring", &nodes);
}

#[test]
fn the_same_frame_drawn_again_costs_no_new_outline() {
    let d = doc(
        under_camera(
            json!({"anchor": [160, 90], "position": [160, 90], "scale": keys(json!([0.7, 0.7]), json!([3.1, 3.1]))}),
        ),
        "out",
        false,
    );
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for f in 0..30 {
        render(&mut r, &d, f);
    }
    // Nothing but the size of the three layers changes: each is worked out
    // once, and cut at most once for a frame.
    assert_eq!(r.outlines_made(), 3);
    let cuts = r.outlines_cut();
    assert!(cuts <= 3 * 30, "{cuts} cuts for 30 frames of 3 layers");
    let more = (r.outlines_made(), r.outlines_cut());
    render(&mut r, &d, 29);
    assert_eq!(
        (r.outlines_made(), r.outlines_cut()),
        more,
        "a frame drawn again cuts nothing"
    );
}

/// A shape that turns, at `size`.
fn turning(size: f64) -> Document {
    doc(
        json!({
            "bg": {"op": "solid", "params": {"color": "#202028"}},
            "shape": path(json!({"d": "M0 -70C40 -70 70 -40 70 0C70 20 60 30 40 35C30 40 30 55 20 65C10 75 -30 75 -55 50C-80 30 -75 5 -60 -15C-50 -30 -60 -50 -40 -65C-28 -74 -15 -70 0 -70Z", "color": "#8a4a3a"})),
            "turned": {"op": "transform", "inputs": {"source": "shape"}, "params": {"anchor": [0, 0], "position": [160, 90],
                "scale": size, "rotation": keys(json!([0.0]), json!([36.0]))}},
            "out": over("turned", "bg"),
        }),
        "out",
        false,
    )
}

/// A layer that only turns is cut once, whatever its size, and is drawn at 1,
/// 0.5, 2 and the like as it is at a size next to that.
#[test]
fn a_layer_that_only_turns_is_cut_once() {
    for size in [
        1.0,
        0.5,
        2.0,
        0.25,
        1.5,
        2f64.sqrt(),
        0.5f64.sqrt(),
        2.0f64.powf(1.0 / 3.0),
        0.75,
    ] {
        let d = turning(size);
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        for f in 0..30 {
            render(&mut r, &d, f);
        }
        assert_eq!((r.outlines_made(), r.outlines_cut()), (1, 1), "at size {size}");
        // A hair smaller: its pictures are the same but for a level (here and
        // there it is measured at a different size).
        let near = turning(size * (1.0 - 1e-7));
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        for f in 0..30 {
            let (a, b) = (render(&mut r, &d, f), render(&mut r, &near, f));
            let worst = a.iter().zip(&b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            assert!(
                worst <= 2,
                "at size {size}, frame {f}: {worst} levels from a hair's difference"
            );
        }
    }
}

/// Straight lines are the same at every size: a layer without curves is cut
/// once, however it zooms and turns, and its frames are the same on their
/// own.
#[test]
fn a_layer_without_curves_is_cut_once() {
    let d = doc(
        json!({
            "bg": {"op": "solid", "params": {"color": "#202028"}},
            "star": path(json!({"d": STAR, "color": "#e0b030"})),
            "cam": {"op": "transform", "inputs": {"source": "star"}, "params": {"anchor": [0, 0], "position": [160, 90],
                "scale": keys(json!(0.3), json!(5.0)), "rotation": keys(json!(0.0), json!(80.0))}},
            "out": over("cam", "bg"),
        }),
        "out",
        false,
    );
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let all: Vec<Vec<u8>> = (0..30).map(|f| render(&mut r, &d, f)).collect();
    assert_eq!((r.outlines_made(), r.outlines_cut()), (1, 1));
    for f in [2, 13, 29] {
        let mut alone = Renderer::new(Device::new().unwrap()).unwrap();
        assert!(render(&mut alone, &d, f) == all[f as usize], "frame {f}");
    }
}

/// Sizes a millionth apart, across every size where lines are added or taken
/// away, look the same.
#[test]
fn nothing_jumps_as_a_layer_changes_its_size() {
    let shape = |size: f64| {
        doc(
            json!({
                "bg": {"op": "solid", "params": {"color": "#202028"}},
                "leaf": path(json!({"d": LEAF, "color": "#30a060", "position": [90, 50]})),
                "ring": path(json!({"kind": "circle", "center": [200, 90], "radius": 40, "stroke": 3, "color": "#f0f0f0"})),
                "word": text(json!({"text": "Winter", "size": 34, "color": "#f0f0f0", "position": [30, 150]})),
                "a": over("leaf", "ring"),
                "b": over("word", "a"),
                "cam": {"op": "transform", "inputs": {"source": "b"}, "params": {"anchor": [160, 90], "position": [160, 90], "scale": size}},
                "out": over("cam", "bg"),
            }),
            "out",
            false,
        )
    };
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for around in [
        0.5,
        2f64.sqrt() / 2.0,
        1.0,
        2f64.sqrt(),
        2.0,
        2.0 * 2f64.sqrt(),
        1.1,
        1.37,
    ] {
        let mut before: Option<Vec<u8>> = None;
        for i in -20..=20 {
            let d = shape(around * (1.0 + i as f64 * 1e-6));
            let now = render(&mut r, &d, 0);
            if let Some(b) = &before {
                let worst = now.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                assert!(worst <= 1, "around {around}, step {i}: {worst} levels");
            }
            before = Some(now);
        }
    }
}

/// A blur that holds still is drawn once and kept: what reads it takes it to
/// reach as far as when it was drawn, so nothing moves by a hair in the frames
/// after. (Contrast shows what would go unseen.)
#[test]
fn a_blur_that_is_kept_reads_as_it_was_drawn() {
    for radius in [2, 4, 11] {
        let nodes = json!({
            "bg": {"op": "gradient", "params": {"kind": "linear", "a": "#203040", "b": "#405060", "start": [0, 0], "end": [320, 180]}},
            "leaf": path(json!({"d": "M-30 -20L35 -15L25 22L-10 10L-32 19Z", "color": "#e0a060", "position": [150, 91]})),
            "soft": {"op": "blur", "inputs": {"source": "leaf"}, "params": {"radius": radius}},
            "turned": {"op": "transform", "inputs": {"source": "soft"}, "params": {"rotation": keys(json!(0), json!(20)), "scale": 0.7}},
            "softer": {"op": "blur", "inputs": {"source": "turned"}, "params": {"radius": 10}},
            "all": over("softer", "bg"),
            "seen": {"op": "adjust", "inputs": {"source": "all"}, "params": {"contrast": 60}},
        });
        same_after_any(&format!("radius {radius}"), &doc(nodes, "seen", false));
    }
}
