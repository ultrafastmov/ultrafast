//! Flat light (`toon`) on paths, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 200;
const H: usize = 200;

/// Tones easy to tell apart: base red, shade blue, lit green.
const TONES: &str = "#ff0000 #0000ff #00ff00";

fn doc(nodes: Value, output: &str) -> Document {
    Document::from_json(
        &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
            "output": output, "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

fn square(x: i32, y: i32, s: i32) -> String {
    format!("M{x} {y}h{s}v{s}h-{s}Z")
}

/// A lit path's params.
fn lit(d: String) -> Value {
    json!({"op": "path", "params": {"d": d, "tones": TONES}})
}

fn renderer() -> Renderer {
    Renderer::new(Device::new().unwrap()).unwrap()
}

/// The letter of a pixel's tone: base, shade, lit, nothing, or ? for a mix.
fn tone(px: &[u8], x: usize, y: usize) -> char {
    let p = &px[(y * W + x) * 4..][..4];
    match (p[0] > 200, p[1] > 200, p[2] > 200, p[3] > 200) {
        (true, false, false, true) => 'b',
        (false, false, true, true) => 's',
        (false, true, false, true) => 'l',
        (_, _, _, false) if p[3] < 20 => '.',
        _ => '?',
    }
}

/// A row of pixels, as runs: "l6 b12" is six lit then twelve of base (mixed
/// pixels are left out).
fn row(px: &[u8], y: usize) -> String {
    let mut out: Vec<(char, usize)> = Vec::new();
    for x in 0..W {
        let c = tone(px, x, y);
        match out.last_mut() {
            Some((l, n)) if *l == c => *n += 1,
            _ => out.push((c, 1)),
        }
    }
    let shown = out.iter().filter(|(c, _)| *c != '?' && *c != '.');
    shown.map(|(c, n)| format!("{c}{n}")).collect::<Vec<_>>().join(" ")
}

fn draw(r: &mut Renderer, d: &Document, t: f64) -> Vec<u8> {
    let px = r.render_rgba8(d, t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    px
}

/// `nodes` with a light from the left over `source`.
fn from_left(mut nodes: Value, source: &str) -> Value {
    nodes["lit"] = json!({"op": "toon", "inputs": {"source": source},
        "params": {"angle": 180, "lit_width": 6, "shade_width": 12}});
    nodes
}

#[test]
fn a_shape_is_lit_toward_the_light_and_shaded_away_from_it() {
    let mut r = renderer();
    let d = doc(from_left(json!({"a": lit(square(50, 50, 100))}), "a"), "lit");
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12");
    // Outside the light it is its own color, flat.
    let d = doc(
        json!({"a": {"op": "path", "params": {"d": square(50, 50, 100), "color": "#ff0000", "tones": TONES}}}),
        "a",
    );
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "b100");
    // And so is what opts out.
    let d = doc(
        from_left(
            json!({"a": {"op": "path", "params": {"d": square(50, 50, 100), "color": "#ff0000", "toon": false}}}),
            "a",
        ),
        "lit",
    );
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "b100");
}

#[test]
fn turning_a_limb_does_not_turn_its_light() {
    let mut r = renderer();
    for angle in [0, 90, 180, 270] {
        let nodes = json!({
            "a": lit(square(-50, -50, 100)),
            "joint": {"op": "transform", "inputs": {"source": "a"},
                "params": {"anchor": [0, 0], "position": [100, 100], "rotation": angle}},
            "bg": {"op": "path", "params": {"d": square(0, 0, 1), "toon": false}},
            "both": {"op": "over", "inputs": {"fg": "joint", "bg": "bg"}},
        });
        let d = doc(from_left(nodes, "both"), "lit");
        assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12", "{angle} degrees");
    }
}

#[test]
fn a_camera_over_the_light_moves_it_along() {
    let mut r = renderer();
    let nodes = from_left(
        json!({
            "a": lit(square(-20, -20, 40)),
            "b": lit(square(30, 30, 4)),
            "both": {"op": "over", "inputs": {"fg": "a", "bg": "b"}},
        }),
        "both",
    );
    let cam = |scale: f64, rotation: f64| {
        let mut n = nodes.clone();
        n["cam"] = json!({"op": "transform", "inputs": {"source": "lit"},
            "params": {"anchor": [0, 0], "position": [100, 100], "scale": scale, "rotation": rotation}});
        doc(n, "cam")
    };
    // Edges grow with the zoom, like strokes do.
    assert_eq!(row(&draw(&mut r, &cam(2.0, 0.0), 0.0), 100), "l12 b44 s24");
    // Upside down, the light is on the other side.
    assert_eq!(row(&draw(&mut r, &cam(2.0, 180.0), 0.0), 100), "s24 b44 l12");
}

#[test]
fn a_point_light_lights_every_shape_from_itself() {
    let mut r = renderer();
    let mut nodes = json!({"a": lit(format!("{}{}", square(20, 80, 40), square(140, 80, 40)))});
    nodes["lit"] = json!({"op": "toon", "inputs": {"source": "a"},
        "params": {"kind": "point", "light": [100, 100], "lit_width": 4, "shade_width": 8}});
    assert_eq!(
        row(&draw(&mut r, &doc(nodes.clone(), "lit"), 0.0), 100),
        "s8 b28 l4 l4 b28 s8"
    );
    // Out of reach, no edge is lit (the shade stays).
    nodes["lit"]["params"]["reach"] = json!(30);
    assert_eq!(row(&draw(&mut r, &doc(nodes, "lit"), 0.0), 100), "s8 b32 b32 s8");
}

#[test]
fn the_frame_edge_lights_nothing() {
    let mut r = renderer();
    let d = doc(from_left(json!({"a": lit(square(-60, 50, 400))}), "a"), "lit");
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "b200");
    let moved = |x: i32| {
        let mut n = from_left(json!({"a": lit(square(0, 50, 100))}), "a");
        n["cam"] =
            json!({"op": "transform", "inputs": {"source": "lit"}, "params": {"anchor": [0, 0], "position": [x, 0]}});
        doc(n, "cam")
    };
    // Only the part of an edge that shows.
    assert_eq!(row(&draw(&mut r, &moved(-3), 0.0), 100), "l3 b82 s12");
    assert_eq!(row(&draw(&mut r, &moved(-30), 0.0), 100), "b58 s12");
    assert_eq!(row(&draw(&mut r, &moved(105), 0.0), 100), "l6 b82 s7");
}

/// Two overlapping boxes end to end, the second under a joint.
fn limb(name: Option<&str>, bend: f64) -> Value {
    let part = |d: String| {
        let mut p = lit(d);
        if let Some(n) = name {
            p["params"]["limb"] = json!(n);
        }
        p
    };
    json!({
        "up": part("M20 90h90v20h-90Z".into()),
        "fore": part("M-10 -10h80v20h-80Z".into()),
        "elbow": {"op": "transform", "inputs": {"source": "fore"},
            "params": {"anchor": [0, 0], "position": [100, 100], "rotation": bend}},
        "arm": {"op": "over", "inputs": {"fg": "elbow", "bg": "up"}},
    })
}

#[test]
fn a_limb_is_shaded_from_its_whole_outline() {
    let mut r = renderer();
    let at = |r: &mut Renderer, n: Value| row(&draw(r, &doc(from_left(n, "arm"), "lit"), 0.0), 100);
    // Alone, the forearm has a lit edge inside the arm.
    let apart = at(&mut r, limb(None, 0.0));
    assert!(apart.matches('l').count() == 2, "{apart}");
    // (The bottom part's shade is under the forearm.)
    assert_eq!(at(&mut r, limb(Some("arm"), 0.0)), "l6 b132 s12");
    // Bent the other way round, its outline is still the arm's.
    let mut n = limb(Some("arm"), 0.0);
    n["fore"]["params"]["d"] = json!("M-10 -10v20h80v-20Z");
    assert_eq!(at(&mut r, n), "l6 b132 s12");
    // Bent straight down, the forearm's own lit edge is not the upper arm's.
    let px = draw(&mut r, &doc(from_left(limb(Some("arm"), 90.0), "arm"), "lit"), 0.0);
    assert_eq!(row(&px, 100), "l6 b72 s12");
    assert_eq!(row(&px, 140), "l6 b2 s12");
}

#[test]
fn limbs_hold_under_a_camera_and_twice() {
    let mut r = renderer();
    let mut n = limb(Some("arm"), 0.0);
    n["upper"] =
        json!({"op": "transform", "inputs": {"source": "arm"}, "params": {"anchor": [0, 0], "position": [0, -60]}});
    n["lower"] =
        json!({"op": "transform", "inputs": {"source": "arm"}, "params": {"anchor": [0, 0], "position": [10, 60]}});
    n["both"] = json!({"op": "over", "inputs": {"fg": "upper", "bg": "lower"}});
    let mut n = from_left(n, "both");
    n["cam"] =
        json!({"op": "transform", "inputs": {"source": "lit"}, "params": {"anchor": [0, 0], "position": [5, 0]}});
    let px = draw(&mut r, &doc(n, "cam"), 0.0);
    assert_eq!(row(&px, 40), "l6 b132 s12");
    assert_eq!(row(&px, 160), "l6 b132 s12");
}

#[test]
fn a_light_that_changes_is_drawn_again() {
    let mut r = renderer();
    let mut n = json!({"a": lit(square(50, 50, 100))});
    n["lit"] = json!({"op": "toon", "inputs": {"source": "a"}, "params": {
        "angle": {"keys": [{"t": 0, "v": 180}, {"t": 2, "v": 0}]}, "lit_width": 6, "shade_width": 12}});
    let d = doc(n.clone(), "lit");
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12");
    assert_eq!(row(&draw(&mut r, &d, 2.0), 100), "s12 b82 l6");
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12");
    // Outside its window the light is out: the path is its own color.
    n["a"]["params"]["color"] = json!("#ff0000");
    n["lit"]["timing"] = json!({"in": 1.0, "out": 3.0});
    let d = doc(n, "lit");
    assert_eq!(row(&draw(&mut r, &d, 0.5), 100), "b100");
    assert_eq!(row(&draw(&mut r, &d, 2.5), 100), "s12 b82 l6");
}

#[test]
fn shapes_are_lit_like_paths() {
    let mut r = renderer();
    let shape = |params: Value| {
        let mut p = params;
        p["tones"] = json!(TONES);
        doc(from_left(json!({"a": {"op": "shape", "params": p}}), "a"), "lit")
    };
    let d = shape(json!({"kind": "rect", "center": [100, 100], "size": [100, 60]}));
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12");
    let d = shape(json!({"kind": "circle", "center": [100, 100], "size": [100, 100]}));
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12");
    // A quarter turn swaps its sides.
    let d = shape(json!({"center": [100, 100], "size": [60, 100], "rotation": 90}));
    assert_eq!(row(&draw(&mut r, &d, 0.0), 100), "l6 b82 s12");
}

#[test]
fn moods_color_the_edges() {
    let mut r = renderer();
    let mut n = json!({"a": {"op": "path", "params": {"d": square(50, 50, 100), "color": "#a5543d"}}});
    n["lit"] = json!({"op": "toon", "inputs": {"source": "a"}, "params": {
        "angle": 180, "mood": "fire", "lit_width": 6, "shade_width": 12}});
    let px = draw(&mut r, &doc(n.clone(), "lit"), 0.0);
    let hex = |px: &[u8], x: usize| {
        let p = &px[(100 * W + x) * 4..][..3];
        format!("#{:02x}{:02x}{:02x}", p[0], p[1], p[2])
    };
    let tones = |px: &[u8]| format!("{} {} {}", hex(px, 100), hex(px, 148), hex(px, 52));
    let want = include_str!("data/moods.txt")
        .lines()
        .find(|l| l.starts_with("fire #a5543d "))
        .unwrap();
    assert_eq!(format!("fire #a5543d {}", tones(&px)), want);
    // A path's own stay as they are, or move with the mood from the one
    // they were mixed for.
    let mut own = n.clone();
    own["a"]["params"]["tones"] = json!("#d9a93a #8a5a1e #fff0a8");
    let px = draw(&mut r, &doc(own.clone(), "lit"), 0.0);
    assert_eq!(tones(&px), "#d9a93a #8a5a1e #fff0a8");
    own["a"]["params"]["tones_in"] = json!("day");
    let px = draw(&mut r, &doc(own, "lit"), 0.0);
    assert_eq!(tones(&px), "#9a7339 #4e2819 #dcba8e");
    // Gold's shade is brick red, or a warm brown when asked for one.
    let mut gold = n.clone();
    gold["a"]["params"]["color"] = json!("#d9a93a");
    gold["lit"]["params"]["mood"] = json!("day");
    let px = draw(&mut r, &doc(gold.clone(), "lit"), 0.0);
    assert_eq!(tones(&px), "#d9a93a #983520 #e6ae3d");
    gold["a"]["params"]["warm_shade"] = json!(true);
    let px = draw(&mut r, &doc(gold, "lit"), 0.0);
    assert_eq!(tones(&px), "#d9a93a #985c20 #e6ae3d");
    // Opacity fades all three.
    n["a"]["params"]["opacity"] = json!(0.5);
    let px = draw(&mut r, &doc(n, "lit"), 0.0);
    for x in [52, 100, 148] {
        assert!((px[(100 * W + x) * 4 + 3] as i32 - 128).abs() <= 1);
    }
}
