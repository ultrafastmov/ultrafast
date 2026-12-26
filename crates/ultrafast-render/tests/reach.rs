//! Vector layers are rasterized only as far past the frame as what reads
//! them can see: frames match drawing them a frame past it on every side,
//! for far less memory. (The reach of each reader is worked out from the
//! frame alone, so a frame is the same whichever frames came before it.)

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: u32 = 320;
const H: u32 = 180;

/// Shapes reaching far past the frame on every side, and a bright disc
/// just off its right edge.
fn layers() -> Value {
    json!({
        "bg": {"op": "solid", "params": {"color": "#101018"}},
        "hill": {"op": "path", "params": {"d": "M -400 120 L 700 60 L 700 400 L -400 400 Z", "color": "#405080"}},
        "beam": {"op": "path", "params": {"d": "M -300 -200 L 500 300 L 480 320 L -320 -180 Z", "color": "#ffe0a0"}},
        "sun": {"op": "path", "params": {"kind": "circle", "center": [345, 30], "radius": 30, "color": "#ffffff"}},
        "s1": {"op": "over", "inputs": {"fg": "hill", "bg": "bg"}},
        "s2": {"op": "over", "inputs": {"fg": "beam", "bg": "s1"}},
        "s3": {"op": "over", "inputs": {"fg": "sun", "bg": "s2"}},
    })
}

fn doc(extra: Value, output: &str, motion_blur: bool) -> Document {
    let mut nodes = layers();
    for (k, v) in extra.as_object().unwrap() {
        nodes[k] = v.clone();
    }
    let mut format = json!({"width": W, "height": H, "fps": 30, "duration": 2});
    if motion_blur {
        format["motion_blur"] = json!({"samples": 6, "shutter": 0.5});
    }
    Document::from_json(&json!({"version": 1, "format": format, "output": output, "nodes": nodes}).to_string()).unwrap()
}

/// The largest difference between two frames, as laid over anything: in
/// opacity, or in color by its opacity (the color of an all but transparent
/// pixel is rounding).
fn difference(a: &[u8], b: &[u8]) -> i32 {
    let laid = |p: &[u8]| {
        let a = p[3] as f64 / 255.0;
        [p[0] as f64 * a, p[1] as f64 * a, p[2] as f64 * a, p[3] as f64]
    };
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .flat_map(|(x, y)| {
            let (x, y) = (laid(x), laid(y));
            (0..4).map(move |i| (x[i] - y[i]).abs().round() as i32)
        })
        .max()
        .unwrap()
}

/// The largest difference between frames drawn with and without
/// the reach, over `times` (in that order, then the first again); and the
/// GPU memory each one's vector layers held then.
fn compare(d: &Document, times: &[f64]) -> (i32, u64, u64) {
    let mut near = Renderer::new(Device::new().unwrap()).unwrap();
    let mut wide = Renderer::new(Device::new().unwrap()).unwrap();
    wide.set_raster_reach(false);
    let mut worst = 0;
    for &t in times.iter().chain(&times[..1]) {
        let (a, _) = near.render_rgba8(d, t).unwrap();
        let (b, _) = wide.render_rgba8(d, t).unwrap();
        worst = worst.max(difference(&a, &b));
    }
    (worst, near.raster_bytes(), wide.raster_bytes())
}

#[test]
fn bloom_over_layers_matches_and_keeps_them_to_the_frame() {
    let d = doc(
        json!({"glow": {"op": "bloom", "inputs": {"source": "s3"}, "params": {"threshold": 0.5, "radius": 12}}}),
        "glow",
        false,
    );
    let (worst, near, wide) = compare(&d, &[0.0]);
    assert!(worst <= 1, "frames differ by {worst}");
    assert!(near * 4 < wide, "held {near} bytes, {wide} drawing a frame past it");
}

#[test]
fn a_blur_reading_a_layer_sees_as_far_as_it_reaches() {
    for radius in [3.0, 40.0] {
        let d = doc(
            json!({
                "soft": {"op": "blur", "inputs": {"source": "beam"}, "params": {"radius": radius}},
                "sunsoft": {"op": "blur", "inputs": {"source": "sun"}, "params": {"radius": radius}},
                "lit": {"op": "blend", "inputs": {"fg": "soft", "bg": "s3"}, "params": {"mode": "add"}},
                "out": {"op": "blend", "inputs": {"fg": "sunsoft", "bg": "lit"}, "params": {"mode": "add"}},
            }),
            "out",
            false,
        );
        let (worst, near, wide) = compare(&d, &[0.0]);
        assert!(worst <= 1, "radius {radius}: frames differ by {worst}");
        assert!(
            near < wide,
            "radius {radius}: held {near} bytes, {wide} drawing a frame past it"
        );
    }
}

#[test]
fn a_moving_camera_over_a_blurred_layer_matches_with_motion_blur() {
    let camera = json!({"op": "transform", "inputs": {"source": "lit"}, "params": {
        "position": {"keys": [{"t": 0, "v": [160, 90]}, {"t": 1, "v": [40, 140]}]},
        "scale": {"keys": [{"t": 0, "v": [1.0, 1.0]}, {"t": 1, "v": [0.6, 0.6]}]},
        "rotation": {"keys": [{"t": 0, "v": [0]}, {"t": 1, "v": [20]}]}}});
    for mb in [false, true] {
        let d = doc(
            json!({
                "soft": {"op": "blur", "inputs": {"source": "beam"}, "params": {"radius": 5}},
                "lit": {"op": "blend", "inputs": {"fg": "soft", "bg": "s3"}, "params": {"mode": "add"}},
                "camera": camera,
            }),
            "camera",
            mb,
        );
        let (worst, _, _) = compare(&d, &[0.0, 0.3, 0.31, 0.5, 0.9]);
        assert!(worst <= 1, "motion blur {mb}: frames differ by {worst}");
    }
}

#[test]
fn transitions_see_their_shots_past_the_frame_while_they_run() {
    let other = json!({"op": "path", "params": {"d": "M -500 -300 L 800 -300 L 100 500 Z", "color": "#e05030"}});
    for kind in ["blur", "zoom", "push", "slide", "glitch", "crossfade", "iris"] {
        let d = doc(
            json!({
                "other": other,
                "cut": {"op": "transition", "inputs": {"a": "beam", "b": "other"},
                    "params": {"kind": kind, "at": 0.2, "duration": 0.6, "center": [300, 20]}},
                "out": {"op": "over", "inputs": {"fg": "cut", "bg": "bg"}},
            }),
            "out",
            false,
        );
        let (worst, _, _) = compare(&d, &[0.1, 0.35, 0.5, 0.65, 1.0]);
        assert!(worst <= 1, "{kind}: frames differ by {worst}");
    }
}

#[test]
fn displaced_and_warped_layers_match() {
    let d = doc(
        json!({
            "grain": {"op": "noise", "params": {"scale": [40, 40], "octaves": 2}},
            "moved": {"op": "displace", "inputs": {"source": "beam", "map": "grain"}, "params": {"amount": [30, 12]}},
            "waved": {"op": "wave", "inputs": {"source": "hill"}},
            "a": {"op": "over", "inputs": {"fg": "moved", "bg": "bg"}},
            "out": {"op": "over", "inputs": {"fg": "waved", "bg": "a"}},
        }),
        "out",
        false,
    );
    let (worst, _, _) = compare(&d, &[0.0, 0.7]);
    assert!(worst <= 1, "frames differ by {worst}");
}

/// A composite with nothing to lay now shows its background layer as it is,
/// past the frame too: a blur or camera over it sees that.
#[test]
fn a_layer_passed_through_is_seen_past_the_frame() {
    for (op, params) in [
        ("blur", json!({"radius": 12})),
        ("transform", json!({"scale": [0.5, 0.5], "position": [200, 60]})),
    ] {
        let d = doc(
            json!({
                "mark": {"op": "path", "params": {"kind": "circle", "center": [160, 90], "radius": 20, "color": "#ff0000"}},
                "late": {"op": "over", "inputs": {"fg": "mark", "bg": "beam"}, "timing": {"in": 1.0}},
                "grey": {"op": "shader", "inputs": {"in0": "late"}, "params": {"code": "float4 shade(float2 pos, float px) { return input(0, pos); }"}},
                "look": {"op": op, "inputs": {"source": "late"}, "params": params},
                "both": {"op": "over", "inputs": {"fg": "look", "bg": "grey"}},
            }),
            "both",
            false,
        );
        let (worst, _, _) = compare(&d, &[0.2, 1.5, 0.4]);
        assert!(worst <= 1, "{op}: frames differ by {worst}");
    }
}

/// A move at zero scale reads nothing of its layer, and out of its window it
/// passes the layer through as it is (it is worked out once for all that
/// depends on it).
#[test]
fn a_move_at_zero_scale_or_out_of_its_window_matches() {
    let at = |extra: Value| {
        let mut p = json!({"anchor": [160, 90], "position": [170, 80]});
        for (k, v) in extra.as_object().unwrap() {
            p[k] = v.clone();
        }
        p
    };
    let keys = |a: [f64; 2], b: [f64; 2]| json!({"scale": {"keys": [{"t": 0, "v": a}, {"t": 1, "v": b}]}});
    for (name, params, timing) in [
        ("grows from nothing", at(keys([0.0, 0.0], [1.5, 1.5])), json!({})),
        ("is flat", at(json!({"scale": [0.0, 1.0]})), json!({})),
        ("turns over", at(keys([-1.0, 1.0], [1.0, 1.0])), json!({})),
        ("is late", at(json!({"scale": [0.5, 0.5]})), json!({"in": 1.0})),
        ("is over early", at(json!({"scale": [0.5, 0.5]})), json!({"out": 0.4})),
    ] {
        for mb in [false, true] {
            let d = doc(
                json!({
                    "look": {"op": "transform", "inputs": {"source": "s2"}, "params": params.clone(), "timing": timing.clone()},
                    "soft": {"op": "blur", "inputs": {"source": "look"}, "params": {"radius": 6}},
                    "lit": {"op": "blend", "inputs": {"fg": "soft", "bg": "s3"}, "params": {"mode": "add"}},
                }),
                "lit",
                mb,
            );
            let (worst, _, _) = compare(&d, &[0.0, 0.02, 0.39, 0.41, 0.5, 0.51, 1.0, 1.2]);
            assert!(worst <= 1, "{name}, motion blur {mb}: frames differ by {worst}");
        }
    }
}

/// Two cameras over one world: each draws the world's layers through its
/// own move, as sharp and as small as a camera with the world to itself.
#[test]
fn a_world_two_cameras_share_is_drawn_through_each() {
    let cameras = |two: bool| {
        let mut nodes = json!({
            "word": {"op": "text", "params": {"text": "Rome", "size": 24, "position": [160, 90], "align": "center"}},
            "world": {"op": "over", "inputs": {"fg": "word", "bg": "beam"}},
            "near": {"op": "transform", "inputs": {"source": "world"}, "timing": {"in": 1.0},
                "params": {"anchor": [160, 90], "position": [160, 90], "scale": [5, 5]}},
            "out": {"op": "over", "inputs": {"fg": "near", "bg": "bg"}},
        });
        if two {
            nodes["wide"] = json!({"op": "transform", "inputs": {"source": "world"}, "timing": {"in": 0.0, "out": 1.0},
                "params": {"position": [150, 90]}});
            nodes["first"] = json!({"op": "over", "inputs": {"fg": "wide", "bg": "bg"}, "timing": {"out": 1.0}});
            nodes["out"]["inputs"]["bg"] = json!("first");
            nodes["out"]["timing"] = json!({"in": 1.0});
        }
        doc(nodes, "out", false)
    };
    let mut alone = Renderer::new(Device::new().unwrap()).unwrap();
    let mut shared = Renderer::new(Device::new().unwrap()).unwrap();
    let (a, _) = alone.render_rgba8(&cameras(false), 1.5).unwrap();
    let d = cameras(true);
    let (b, _) = shared.render_rgba8(&d, 1.5).unwrap();
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (*x as i32 - *y as i32).abs())
        .max()
        .unwrap();
    assert!(worst <= 1, "differs by {worst} from a camera of its own");
    assert_eq!(alone.raster_bytes(), shared.raster_bytes());
    // The copies report as the layers they are of.
    let seen: Vec<String> = shared.visible(&d, 1.5).into_iter().map(|v| v.element.node).collect();
    assert!(
        seen.contains(&"word".to_string()) && seen.contains(&"beam".to_string()),
        "{seen:?}"
    );
}

/// A tuft of two paths, so that copies of it are stamped (one still path would
/// be merged into a single drawing).
fn tuft() -> Value {
    json!({
        "leaf": {"op": "path", "params": {"d": "M 0 0 Q -14 -20 0 -40 Q 14 -20 0 0 Z", "color": "#60a050"}},
        "stem": {"op": "path", "params": {"d": "M -2 0 L 0 -36 L 2 0 Z", "color": "#e0f0a0"}},
        "tuft": {"op": "over", "inputs": {"fg": "stem", "bg": "leaf"}},
    })
}

/// The GPU memory layer `node` took for a frame.
fn took(r: &Renderer, node: &str) -> u64 {
    let of = |(what, bytes): (String, u64)| what.contains(node).then_some(bytes);
    r.memory_by_layer().into_iter().filter_map(of).sum()
}

/// Copies and particles are drawn as far as they are read, too: the same frame
/// for far less memory.
#[test]
fn copies_are_drawn_as_far_as_they_are_read() {
    let mut nodes = tuft();
    nodes["field"] = json!({"op": "instances", "inputs": {"source": "tuft"}, "params": {
        "scatter": [-600, -300, 1500, 800], "count": 900, "rotation": [-30, 30], "seed": 3}});
    nodes["snow"] = json!({"op": "particles", "params": {"seed": 2, "rate": 900, "life": [3, 3], "position": [160, 90],
        "emitter_size": [1800, 900], "speed": [5, 20], "gravity": [0, 30], "size": [5, 5]}});
    nodes["both"] = json!({"op": "over", "inputs": {"fg": "snow", "bg": "field"}});
    nodes["hole"] =
        json!({"op": "path", "params": {"kind": "circle", "center": [150, 80], "radius": 90, "color": "#ffffff"}});
    nodes["cut"] = json!({"op": "mask", "inputs": {"source": "both", "matte": "hole"}});
    nodes["soft"] = json!({"op": "blur", "inputs": {"source": "field"}, "params": {"radius": 9}});
    nodes["lit"] = json!({"op": "blend", "inputs": {"fg": "soft", "bg": "bg"}, "params": {"mode": "add"}});
    nodes["camera"] = json!({"op": "transform", "inputs": {"source": "cut"}, "params": {
        "position": {"keys": [{"t": 0, "v": [0, 0]}, {"t": 1, "v": [60, -20]}]}}});
    nodes["out"] = json!({"op": "over", "inputs": {"fg": "camera", "bg": "lit"}});
    for mb in [false, true] {
        let d = doc(nodes.clone(), "out", mb);
        let mut near = Renderer::new(Device::new().unwrap()).unwrap();
        let mut wide = Renderer::new(Device::new().unwrap()).unwrap();
        wide.set_raster_reach(false);
        for t in [0.5, 0.9, 1.6, 0.5] {
            let (a, _) = near.render_rgba8(&d, t).unwrap();
            let (b, _) = wide.render_rgba8(&d, t).unwrap();
            let worst = difference(&a, &b);
            assert!(worst <= 1, "motion blur {mb}, {t} s: frames differ by {worst}");
            for node in ["field", "snow"] {
                let (few, many) = (took(&near, node), took(&wide, node));
                assert!(
                    few > 0 && few * 3 < many,
                    "{node}, motion blur {mb}, {t} s: took {few} bytes of {many}"
                );
            }
        }
    }
}

/// And wherever that is: a camera that shows what lies far from the frame, over
/// what it can't be drawn through, finds them there.
#[test]
fn a_camera_finds_copies_far_from_the_frame() {
    let film = |x: f64, soft: bool| {
        let mut nodes = tuft();
        let at: Vec<f64> = (0..5).flat_map(|k| [x + 40.0 + 60.0 * k as f64, 120.0]).collect();
        nodes["row"] = json!({"op": "instances", "inputs": {"source": "tuft"}, "params": {"points": at}});
        nodes["soft"] = json!({"op": "blur", "inputs": {"source": "row"}, "params": {"radius": 4}});
        nodes["tint"] = json!({"op": "shader", "inputs": {"in0": if soft { "soft" } else { "row" }}, "params": {
            "code": "float4 shade(float2 pos, float px) { return input(0, pos).bgra; }"}});
        nodes["camera"] = json!({"op": "transform", "inputs": {"source": "tint"}, "params": {"position": [-x, 0]}});
        nodes["out"] = json!({"op": "over", "inputs": {"fg": "camera", "bg": "bg"}});
        doc(nodes, "out", false)
    };
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for soft in [false, true] {
        let (here, _) = r.render_rgba8(&film(0.0, soft), 0.0).unwrap();
        let shown = here.chunks_exact(4).filter(|p| p[..] != here[..4]).count();
        assert!(shown > 2000, "{shown} pixels shown");
        for x in [900.0, 5000.0] {
            let (there, _) = r.render_rgba8(&film(x, soft), 0.0).unwrap();
            let worst = difference(&here, &there);
            assert!(worst <= 1, "{x} px away, soft {soft}: differs by {worst}");
        }
    }
}
