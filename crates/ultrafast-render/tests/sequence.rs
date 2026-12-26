//! `sequence` and `group`, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::{Found, Renderer};

const W: usize = 64;
const H: usize = 64;

fn doc(nodes: Value, blur: bool) -> Document {
    let mut format = json!({"width": W, "height": H, "fps": 30, "duration": 4});
    if blur {
        format["motion_blur"] = json!({"samples": 8, "shutter": 0.5});
    }
    let text = json!({"version": 1, "format": format, "output": "film", "nodes": nodes});
    Document::from_json(&text.to_string()).unwrap()
}

fn renderer() -> Renderer {
    Renderer::new(Device::new().unwrap()).unwrap()
}

fn draw(r: &mut Renderer, d: &Document, frame: usize) -> Vec<u8> {
    let px = r.render_rgba8(d, frame as f64 / 30.0).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    px
}

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

/// A red and a blue shot; a green dot crosses the blue one in its first second.
fn shots(items: Value) -> Value {
    json!({
        "red": {"op": "solid", "params": {"color": "#ff0000"}},
        "blue": {"op": "solid", "params": {"color": "#0000ff"}},
        "dot": {"op": "path", "params": {"d": "M-8 -8h16v16h-16Z", "color": "#00ff00",
            "position": {"keys": [[0, [0, 32]], [1, [64, 32]]]}}},
        "scene": {"op": "over", "inputs": {"fg": "dot", "bg": "blue"}},
        "film": {"op": "sequence", "items": items}})
}

#[test]
fn cuts_are_clean_under_motion_blur() {
    let mut r = renderer();
    // (1.01 s is not on a frame: the cut is at the first frame after it.)
    let d = doc(
        shots(json!([{"id": "a", "source": "red"}, {"id": "b", "source": "scene", "start": 1.01}])),
        true,
    );
    let (last, first) = (draw(&mut r, &d, 30), draw(&mut r, &d, 31));
    assert!(last.chunks(4).all(|p| p == [255, 0, 0, 255]));
    // No red is left in the new shot's first frame.
    assert!(first.chunks(4).all(|p| p[0] == 0 && p[3] == 255));
}

/// What a shot is from its cut on is all there on its first frame, under
/// motion blur too: its samples from before the cut read the cut.
#[test]
fn a_state_keyed_at_a_cut_is_all_there_on_its_first_frame() {
    let mut r = renderer();
    // The dot moves, so its frames are drawn sample by sample; it turns
    // white at the cut.
    let mut nodes = shots(json!([{"id": "a", "source": "red"}, {"id": "b", "source": "scene", "start": 1}]));
    nodes["dot"]["params"]["color"] = json!({"keys": [[-1, "#0000ff", "hold"], [0, "#ffffff"]]});
    let d = doc(nodes, true);
    let first = draw(&mut r, &d, 30);
    assert_eq!(at(&first, 3, 32), [255, 255, 255, 255]);
}

#[test]
fn moving_a_shot_moves_everything_in_it() {
    let mut r = renderer();
    let at_one = doc(
        shots(json!([{"source": "red"}, {"source": "scene", "start": 1}])),
        false,
    );
    let at_two = doc(
        shots(json!([{"source": "red"}, {"source": "scene", "start": 2}])),
        false,
    );
    for f in [0, 7, 15] {
        assert!(
            draw(&mut r, &at_one, 30 + f) == draw(&mut r, &at_two, 60 + f),
            "frame {f}"
        );
    }
    // Half a second into the shot the dot is halfway across.
    assert_eq!(at(&draw(&mut r, &at_two, 75), 32, 32), [0, 255, 0, 255]);
}

#[test]
fn transitions_and_cut_ins_show() {
    let mut r = renderer();
    let d = doc(
        shots(
            json!([{"source": "red"}, {"source": "blue", "start": 1, "transition": "crossfade", "transition_time": 1},
            {"source": "scene", "over": true, "start": 3, "duration": 0.5}]),
        ),
        false,
    );
    let mid = at(&draw(&mut r, &d, 45), 32, 32);
    assert!(mid[0] > 60 && mid[2] > 60, "{mid:?}");
    assert_eq!(at(&draw(&mut r, &d, 62), 32, 32), [0, 0, 255, 255]);
    // The cut-in's dot is a quarter of the way over at 3.25 s.
    let px = draw(&mut r, &d, 98);
    assert_eq!(at(&px, 17, 32), [0, 255, 0, 255]);
    assert_eq!(at(&draw(&mut r, &d, 106), 17, 32), [0, 0, 255, 255]);
}

#[test]
fn cameras_lights_and_looks_work_inside_shots() {
    let mut r = renderer();
    let nodes = json!({
        "red": {"op": "solid", "params": {"color": "#ff0000"}},
        "art": {"op": "path", "params": {"d": "M30 30h4v4h-4Z", "tones": "#ffffff #0000ff #00ff00"}},
        "pool": {"op": "light_pool", "params": {"center": [32, 32], "radius": 30, "squash": 1, "color": "#400000"}},
        "world": {"op": "scene2d", "items": [{"source": "pool"}, {"source": "art"}]},
        "lit": {"op": "toon", "inputs": {"source": "world"}, "params": {"angle": 180, "lit_width": 0.5, "shade_width": 1}},
        "cam": {"op": "camera2d", "inputs": {"scene": "lit"}, "params": {"zoom": {"keys": [[0, 1], [1, 8]]}}},
        "film": {"op": "sequence", "items": [{"source": "red"}, {"source": "cam", "start": 1}]}});
    let d = doc(nodes, false);
    // A second into the shot: 8 times, 32 px wide, from 16 to 48.
    let px = draw(&mut r, &d, 60);
    assert_eq!(at(&px, 17, 32), [0, 255, 0, 255]);
    assert_eq!(at(&px, 32, 32), [255, 255, 255, 255]);
    assert_eq!(at(&px, 45, 32), [0, 0, 255, 255]);
}

#[test]
fn a_group_is_empty_outside_its_window() {
    let mut r = renderer();
    let mut nodes = shots(json!([]));
    nodes["film"] = json!({"op": "group", "inputs": {"source": "dot"}, "timing": {"in": 1, "out": 2, "offset": 1}});
    let d = doc(nodes, false);
    assert!(draw(&mut r, &d, 29).iter().all(|v| *v == 0));
    assert_eq!(at(&draw(&mut r, &d, 45), 32, 32), [0, 255, 0, 255]);
    assert!(draw(&mut r, &d, 60).iter().all(|v| *v == 0));
}

#[test]
fn a_shot_of_any_name_shows() {
    let mut r = renderer();
    for (a, b) in [
        ("empty", "next"),
        ("first", "empty"),
        ("__empty", "in"),
        ("same", "same"),
    ] {
        let d = doc(
            shots(json!([{"id": a, "source": "red"}, {"id": b, "source": "blue", "start": 1}])),
            false,
        );
        assert_eq!(at(&draw(&mut r, &d, 10), 32, 32), [255, 0, 0, 255], "{a}, {b}");
        assert_eq!(at(&draw(&mut r, &d, 40), 32, 32), [0, 0, 255, 255], "{a}, {b}");
    }
    // Halfway through a transition from it, both show.
    let d = doc(
        shots(json!([{"id": "empty", "source": "red"},
            {"source": "blue", "start": 1, "transition": "crossfade", "transition_time": 1}])),
        false,
    );
    let mid = at(&draw(&mut r, &d, 45), 32, 32);
    assert!(mid[0] > 60 && mid[2] > 60, "{mid:?}");
}

/// A film longer than what is planned at once is drawn a window of its shots
/// at a time: every frame shows what the whole film does, a fade across
/// from one window into the next too, and a frame is the same however the
/// renderer got to it.
#[test]
fn a_long_film_shows_every_shot_a_window_at_a_time() {
    let color = |k: usize| [20 * k as u8, 200 - 15 * k as u8, 40];
    let mut nodes = serde_json::Map::new();
    let mut items = Vec::new();
    // Twelve shots over a minute; the ninth fades in from 39.5 s.
    for k in 0..12 {
        let [r, g, b] = color(k);
        nodes.insert(
            format!("s{k}"),
            json!({"op": "solid", "params": {"color": format!("#{r:02x}{g:02x}{b:02x}")}}),
        );
        let mut item = json!({"id": format!("shot{k}"), "source": format!("s{k}"), "duration": 5});
        match k {
            7 => item["duration"] = json!(4.5),
            8 => {
                item["duration"] = json!(5.5);
                item["transition"] = json!("crossfade");
                item["transition_time"] = json!(1);
            }
            _ => {}
        }
        items.push(item);
    }
    nodes.insert("film".into(), json!({"op": "sequence", "items": items}));
    let text = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 60}, "output": "film", "nodes": nodes});
    let d = Document::from_json(&text.to_string()).unwrap();
    let mut r = renderer();
    let near = |p: [u8; 4], c: [u8; 3]| (0..3).all(|i| p[i].abs_diff(c[i]) <= 1) && p[3] == 255;
    for k in [0, 3, 4, 7, 9, 11] {
        let middle = match k {
            7 => 37 * 30,
            _ => (5 * k + 2) * 30,
        };
        let px = draw(&mut r, &d, middle);
        assert!(near(at(&px, 8, 8), color(k)), "shot {k}: {:?}", at(&px, 8, 8));
    }
    // Halfway through the fade, either side of 40 s.
    for frame in [39 * 30 + 24, 40 * 30 + 3] {
        let p = at(&draw(&mut r, &d, frame), 8, 8);
        assert!(!near(p, color(7)) && !near(p, color(8)), "{frame}: {p:?}");
        assert!((p[0] as usize) > 140 && (p[0] as usize) < 160, "{frame}: {p:?}");
    }
    let planned = r.plan().unwrap().nodes.len();
    // The same frame, drawn first by another renderer.
    let px = draw(&mut r, &d, 40 * 30 + 3);
    assert_eq!(draw(&mut renderer(), &d, 40 * 30 + 3), px);
    // What it planned for a frame is less than the whole film.
    r.prepare(&d).unwrap();
    assert!(
        planned < r.plan().unwrap().nodes.len(),
        "{planned} {}",
        r.plan().unwrap().nodes.len()
    );
}

/// A long film is looked through to its end: what is stretched in any shot is said,
/// in the film's order, and that one of them can't be drawn. What is drawn next is as
/// if nobody had looked.
#[test]
fn a_long_film_is_checked_to_its_end() {
    let film = |last: Value| {
        let mut nodes = json!({
            "word": {"op": "text", "params": {"text": "Aa", "size": 20}},
            "look": {"op": "shader", "inputs": {"in0": "word"},
                "params": {"code": "float4 shade(float2 pos, float px) { return input(0, pos); }"}},
            "red": {"op": "solid", "params": {"color": "#ff0000"}}, "last": last});
        let mut items = Vec::new();
        // (A shot of 9 s each: some show in two windows.)
        for k in 0..12 {
            let source = match k {
                3 | 7 | 10 => format!("cam{k}"),
                11 => "last".into(),
                _ => "red".into(),
            };
            items.push(json!({"id": format!("s{k}"), "source": source, "start": 9 * k}));
            nodes[format!("cam{k}")] = json!({"op": "transform", "inputs": {"source": "look"},
                "params": {"scale": {"keys": [[0, 1], [4, 3 + k]]}}});
        }
        nodes["film"] = json!({"op": "sequence", "items": items});
        let text = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 108},
            "output": "film", "nodes": nodes});
        Document::from_json(&text.to_string()).unwrap()
    };
    let named = ["cam3", "cam7", "cam10"];
    let d = film(json!({"op": "solid", "params": {"color": "#0000ff"}}));
    let mut r = renderer();
    let (found, drawn) = r.check(&d);
    drawn.unwrap();
    let nodes = |f: &Found| -> Vec<String> { f.stretched.iter().map(|(n, _)| n.clone()).collect() };
    assert_eq!(nodes(&found).len(), named.len(), "{found:?}");
    assert!(
        nodes(&found).iter().zip(named).all(|(n, c)| n.ends_with(c)),
        "{found:?}"
    );
    assert_eq!(r.look_through(&d), found);
    for frame in [30, 9 * 3 * 30 + 45, 107 * 30] {
        assert_eq!(
            draw(&mut r, &d, frame),
            draw(&mut renderer(), &d, frame),
            "frame {frame}"
        );
    }
    // The last shot has nothing to draw it.
    let (same, drawn) = r.check(&film(json!({"op": "blot"})));
    assert!(drawn.unwrap_err().to_string().contains("blot"));
    assert_eq!(same, found);
}
