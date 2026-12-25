//! `camera2d` over a `scene2d`, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 200;
const H: usize = 200;

fn doc(nodes: Value, output: &str) -> Document {
    let text = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
        "output": output, "nodes": nodes});
    Document::from_json(&text.to_string()).unwrap()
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

/// How many of a row's pixels are neither empty nor full: its soft edges.
fn soft(px: &[u8], y: usize) -> usize {
    (0..W).filter(|x| !matches!(at(px, *x, y)[3], 0 | 255)).count()
}

/// A square 4 px wide at (100, 100) as a path, and one drawn by a shader.
fn squares() -> Value {
    json!({
        "path": {"op": "path", "params": {"d": "M98 98h4v4h-4Z", "color": "#ff0000"}},
        "shader": {"op": "shader", "params": {"code":
            "float4 shade(float2 pos, float px) { float2 d = abs(pos - 100.0); return max(d.x, d.y) < 2.0 ? float4(0,0,1,1) : float4(0); }"}},
        "world": {"op": "scene2d", "items": [{"id": "far", "source": "shader", "parallax": 0.5}, {"id": "me", "source": "path"}]},
    })
}

fn with(camera: Value) -> Document {
    let mut n = squares();
    n["cam"] = json!({"op": "camera2d", "inputs": {"scene": "world"}, "params": camera});
    doc(n, "cam")
}

#[test]
fn paths_and_shaders_follow_it_and_stay_sharp() {
    let mut r = renderer();
    // 16 times on the path, 4 times on the layer at half the depth.
    let px = draw(&mut r, &with(json!({"zoom": 16})), 0.0);
    assert_eq!(at(&px, 100, 100), [255, 0, 0, 255]);
    assert_eq!((at(&px, 69, 100)[3], at(&px, 66, 100)[3]), (255, 0));
    assert!(soft(&px, 100) <= 2, "{}", soft(&px, 100));
    // Looking away, the near one leaves twice as fast.
    let px = draw(&mut r, &with(json!({"look": [140, 100]})), 0.0);
    assert_eq!(at(&px, 60, 100), [255, 0, 0, 255]);
    assert_eq!(at(&px, 80, 100), [0, 0, 255, 255]);
}

#[test]
fn it_matches_transforms_written_by_hand() {
    let mut r = renderer();
    let keys = json!({"keys": [[0, [100, 100]], [2, [130, 90]]], "interp": "smooth"});
    let zoom = json!({"keys": [[0, 1], [2, 4]], "space": "log"});
    let cam = with(json!({"look": keys, "zoom": {"keys": [[0, 1], [2, 4]]}}));
    let mut n = squares();
    let half = json!({"keys": [[0, [100, 100]], [2, [115, 95]]], "interp": "smooth"});
    n["a"] = json!({"op": "transform", "inputs": {"source": "shader"}, "params": {"position": [100, 100],
        "anchor": half, "scale": {"keys": [[0, 1], [2, 2]], "space": "log"}}});
    n["b"] = json!({"op": "transform", "inputs": {"source": "path"}, "params": {"position": [100, 100], "anchor": keys, "scale": zoom}});
    n["hand"] = json!({"op": "over", "inputs": ["a", "b"]});
    let hand = doc(n, "hand");
    for t in [0.0, 0.5, 1.1, 2.0] {
        assert!(draw(&mut r, &cam, t) == draw(&mut r, &hand, t), "at {t}");
    }
}

#[test]
fn a_cut_in_is_one_more_camera() {
    let mut r = renderer();
    let mut n = squares();
    n["wide"] = json!({"op": "camera2d", "inputs": {"scene": "world"}});
    n["close"] =
        json!({"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": 16}, "timing": {"in": 1, "out": 2}});
    n["cut"] = json!({"op": "over", "inputs": ["wide", "close"]});
    let d = doc(n, "cut");
    assert_eq!(at(&draw(&mut r, &d, 0.5), 80, 100)[3], 0);
    let px = draw(&mut r, &d, 1.5);
    assert_eq!(at(&px, 80, 100), [255, 0, 0, 255]);
    assert!(soft(&px, 100) <= 2);
    assert_eq!(at(&draw(&mut r, &d, 2.5), 80, 100)[3], 0);
}

#[test]
fn a_light_on_the_scene_moves_with_it() {
    let mut r = renderer();
    let n = json!({
        "a": {"op": "path", "params": {"d": "M90 90h20v20h-20Z", "tones": "#ff0000 #0000ff #00ff00"}},
        "world": {"op": "scene2d", "items": [{"source": "a"}]},
        "lit": {"op": "toon", "inputs": {"source": "world"}, "params": {"angle": 180, "lit_width": 2, "shade_width": 4}},
        "cam": {"op": "camera2d", "inputs": {"scene": "lit"}, "params": {"zoom": 6, "roll": 180}},
    });
    let px = draw(&mut r, &doc(n, "cam"), 0.0);
    assert_eq!(at(&px, 155, 100), [0, 255, 0, 255]);
    assert_eq!(at(&px, 100, 100), [255, 0, 0, 255]);
    assert_eq!(at(&px, 50, 100), [0, 0, 255, 255]);
}

#[test]
fn it_works_inside_a_component() {
    let mut r = renderer();
    let text = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "shot",
        "components": {"shot": {"params": {"z": 1, "p": 1}, "inputs": [], "output": "cam", "nodes": {
            "a": {"op": "path", "params": {"d": "M98 98h4v4h-4Z", "color": "#ff0000"}},
            "world": {"op": "scene2d", "items": [{"source": "a", "parallax": "$p"}]},
            "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": "$z"}}}}},
        "nodes": {"shot": {"op": "shot", "params": {"z": 16, "p": 0.5}}}});
    let d = Document::from_json(&text.to_string()).unwrap();
    let px = draw(&mut r, &d, 0.0);
    assert_eq!((at(&px, 93, 100)[3], at(&px, 90, 100)[3]), (255, 0));
}

#[test]
fn haze_and_blend_modes() {
    let mut r = renderer();
    let n = json!({
        "far": {"op": "solid", "params": {"color": "#000000"}},
        "glow": {"op": "path", "params": {"d": "M0 0h100v200h-100Z", "color": "#ff0000"}},
        "world": {"op": "scene2d", "items": [{"source": "far", "parallax": 0.5}, {"source": "glow", "mode": "add"}]},
        "cam": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"haze": "#0000ff", "haze_amount": 1}},
    });
    let px = draw(&mut r, &doc(n, "cam"), 0.0);
    // Half the depth, half the haze; the light adds to it.
    // (Half of 255 rounds either way.)
    for (x, red) in [(150, 0), (50, 255)] {
        let [r, g, b, a] = at(&px, x, 100);
        assert_eq!((r, g, a), (red, 0, 255));
        assert!(b.abs_diff(128) <= 1, "{b}");
    }
}
