//! A camera over a composition draws what is under it moved, rather than
//! moving a picture of it: sharp through crops, warps and blurs, and whole
//! wherever its layers sit.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 320;
const H: usize = 180;

fn doc_with(nodes: Value, output: &str, motion_blur: Option<u32>) -> Document {
    let mut format = json!({"width": W, "height": H, "fps": 30, "duration": 4});
    if let Some(samples) = motion_blur {
        format["motion_blur"] = json!({"samples": samples, "shutter": 0.5});
    }
    Document::from_json(&json!({"version": 1, "format": format, "output": output, "nodes": nodes}).to_string()).unwrap()
}

fn frame(nodes: Value, output: &str, t: f64) -> Vec<u8> {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.render_rgba8(&doc_with(nodes, output, None), t).unwrap().0
}

fn worst(a: &[u8], b: &[u8]) -> u8 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

/// How sharp a frame is: its mean second difference.
fn sharpness(px: &[u8]) -> f64 {
    let v = |x: usize, y: usize| px[(y * W + x) * 4] as f64;
    let mut sum = 0.0;
    for y in 1..H - 1 {
        for x in 1..W - 1 {
            sum += (4.0 * v(x, y) - v(x - 1, y) - v(x + 1, y) - v(x, y - 1) - v(x, y + 1)).abs();
        }
    }
    sum / ((W - 2) * (H - 2)) as f64
}

fn over(fg: &str, bg: &str) -> Value {
    json!({"op": "over", "inputs": {"fg": fg, "bg": bg}})
}

/// A small word, `look` applied to it, and a camera close in on that.
fn zoomed(look: Value) -> Value {
    let mut nodes = json!({
        "bg": {"op": "solid", "params": {"color": "#000000"}},
        "word": {"op": "text", "params": {"text": "Aa", "size": 24, "color": "#ffffff", "font": "ultrafast:sans", "position": [140, 80]}},
        "cam": {"op": "transform", "inputs": {"source": "word"}, "params": {"position": [160, 90], "anchor": [160, 90], "scale": 6}},
        "out": over("cam", "bg"),
    });
    if !look.is_null() {
        nodes["look"] = look;
        nodes["cam"]["inputs"]["source"] = json!("look");
    }
    nodes
}

#[test]
fn a_zoom_through_a_crop_or_a_warp_stays_sharp() {
    let plain = frame(zoomed(Value::Null), "out", 0.5);
    let crop = json!({"op": "crop", "inputs": {"source": "word"}, "params": {"rect": [100, 40, 120, 100]}});
    assert!(
        worst(&plain, &frame(zoomed(crop), "out", 0.5)) <= 1,
        "a crop around all of it changes nothing"
    );
    let wave = json!({"op": "wave", "inputs": {"source": "word"}, "params": {"amplitude": 0.5, "wavelength": 200}});
    let displace = json!({"op": "displace", "inputs": {"source": "word", "map": "grey"}, "params": {"amount": [3, 3]}});
    for (name, look) in [("wave", wave), ("displace", displace)] {
        let mut nodes = zoomed(look);
        nodes["grey"] = json!({"op": "solid", "params": {"color": "#bcbcbc"}});
        let (got, want) = (sharpness(&frame(nodes, "out", 0.5)), sharpness(&plain));
        // (Resampled once, off the pixel grid.)
        assert!(got > 0.8 * want, "{name}: {got:.2}, {want:.2} without it");
    }
}

/// A crop cuts where it did, turned and zoomed with what it crops, while
/// its window is open and as its rect moves.
#[test]
fn a_crop_cuts_where_it_did_under_a_camera() {
    let rect = json!({"keys": [{"t": 0, "v": [120, 60, 60, 50], "ease": "linear"}, {"t": 2, "v": [140, 80, 20, 20]}]});
    let camera = json!({"op": "transform", "inputs": {"source": "cut"}, "params": {
        "anchor": [150, 85], "position": [160, 90], "scale": [2.0, 1.5],
        "rotation": {"keys": [{"t": 0, "v": [-20], "ease": "linear"}, {"t": 2, "v": [60]}]}}});
    let nodes = |plain: bool| {
        let mut n = json!({
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "ink": {"op": "solid", "params": {"color": "#f0a020"}},
            "sheet": {"op": "path", "params": {"d": "M -400 -400 L 800 -400 L 800 800 L -400 800 Z", "color": "#f0a020"}},
            "spot": {"op": "path", "params": {"d": "M 145 80 l 8 0 l 0 8 l -8 0 Z", "color": "#f0a020"}},
            "pair": over("spot", "sheet"),
            "cut": {"op": "crop", "inputs": {"source": "pair"}, "params": {"rect": rect}, "timing": {"in": 0.25, "out": 1.75}},
            "cam": camera,
            "out": over("cam", "bg"),
        });
        if plain {
            // Evaluated in the kernel, with nothing to push through.
            n["cut"]["inputs"]["source"] = json!("ink");
        }
        n
    };
    for t in [0.0, 0.25, 0.9, 1.6, 1.75] {
        let (a, b) = (frame(nodes(false), "out", t), frame(nodes(true), "out", t));
        assert!(worst(&a, &b) <= 2, "t={t}: differs by {}", worst(&a, &b));
    }
}

/// A blur radius that could change (so a camera goes through the blur).
fn held(r: f64) -> Value {
    json!({"keys": [{"t": 0, "v": [r]}, {"t": 4, "v": [r]}]})
}

/// What a camera's frame cuts through is still blurred with what lies past
/// the cut: no fading at the frame's edges.
#[test]
fn a_blur_under_a_zoom_does_not_fade_at_the_frames_edges() {
    let nodes = |apart: bool| {
        let mut n = json!({
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "wall": {"op": "path", "params": {"d": "M -400 -400 L 800 -400 L 800 800 L -400 800 Z", "color": "#f0e0c0"}},
            "a": {"op": "path", "params": {"d": "M 60 20 l 40 0 l 0 150 l -40 0 Z", "color": "#4060a0"}},
            "b": {"op": "path", "params": {"d": "M 40 110 l 240 10 l 0 30 l -240 0 Z", "color": "#a04040"}},
            "ab": over("a", "wall"),
            "both": over("b", "ab"),
            "soft": {"op": "blur", "inputs": {"source": "both"}, "params": {"radius": held(6.0)}},
            // (A `twirl` by nothing keeps the blur apart from the camera.)
            "same": {"op": "twirl", "inputs": {"source": "soft"}, "params": {"angle": 0}},
            "cam": {"op": "transform", "inputs": {"source": "soft"}, "params": {
                "anchor": [160, 90], "position": [160, 90], "scale": {"keys": [{"t": 0, "v": [2]}, {"t": 4, "v": [2]}]}}},
            "out": over("cam", "bg"),
        });
        if apart {
            n["cam"]["inputs"]["source"] = json!("same");
        }
        n
    };
    for mb in [None, Some(4)] {
        let draw = |apart| {
            let mut r = Renderer::new(Device::new().unwrap()).unwrap();
            let (px, _) = r.render_rgba8(&doc_with(nodes(apart), "out", mb), 1.0).unwrap();
            let under = |n: &ultrafast_render::plan::PlanNode| n.def.name == "blur" && !n.under.is_empty();
            assert_eq!(r.plan().unwrap().nodes.iter().any(under), !apart);
            px
        };
        let (a, b) = (draw(false), draw(true));
        assert!(worst(&a, &b) <= 4, "motion blur {mb:?}: differs by {}", worst(&a, &b));
    }
}

/// A wide blur hides that it was resampled, so a camera moving over one does
/// not draw it again every frame.
#[test]
fn a_camera_leaves_wide_blurs_as_they_are() {
    let mut nodes = zoomed(json!({"op": "drop_shadow", "inputs": {"source": "word"}, "params": {"radius": 12}}));
    nodes["cam"]["params"]["scale"] = json!({"keys": [{"t": 0, "v": [1]}, {"t": 4, "v": [2]}]});
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.render_rgba8(&doc_with(nodes, "out", Some(4)), 1.0).unwrap();
    let plan = r.plan().unwrap();
    assert!(plan.nodes.iter().all(|n| n.under.is_empty()));
    // The word moved, and the word its shadow is made of.
    let rasters = plan.groups.iter().filter(|g| g.raster.is_some()).count();
    assert_eq!(rasters, 2, "{}", plan.describe());
}

/// Blurred, then moved: the same as moved, then blurred by as much as it
/// was scaled; and where it is stretched, as blurred and then stretched.
#[test]
fn a_blur_under_a_camera_is_scaled_and_stretched_with_it() {
    let blur = |r: f64| json!({"op": "blur", "inputs": {"source": "word"}, "params": {"radius": r}});
    let got = frame(zoomed(blur(0.3)), "out", 0.5);
    let mut after = zoomed(Value::Null);
    after["soft"] = json!({"op": "blur", "inputs": {"source": "cam"}, "params": {"radius": 1.8}});
    after["out"]["inputs"]["fg"] = json!("soft");
    let want = frame(after, "out", 0.5);
    assert!(worst(&got, &want) <= 1, "differs by {}", worst(&got, &want));

    // (A `twirl` by nothing keeps the blur apart from the camera.)
    let nodes = |apart: bool| {
        let mut n = json!({
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "mark": {"op": "path", "params": {"d": "M 130 70 l 60 0 l 0 12 l -24 0 l 0 30 l -36 0 Z", "color": "#ffffff"}},
            "dot": {"op": "path", "params": {"d": "M 180 100 l 10 0 l 0 10 l -10 0 Z", "color": "#40c0ff"}},
            "both": over("dot", "mark"),
            "soft": {"op": "blur", "inputs": {"source": "both"}, "params": {"radius": held(5.0)}},
            "same": {"op": "twirl", "inputs": {"source": "soft"}, "params": {"angle": 0}},
            "cam": {"op": "transform", "inputs": {"source": "soft"}, "params": {
                "anchor": [160, 90], "position": [150, 96], "scale": [2.0, 0.6], "rotation": 35, "skew": 20}},
            "out": over("cam", "bg"),
        });
        if apart {
            n["cam"]["inputs"]["source"] = json!("same");
        }
        n
    };
    let (a, b) = (frame(nodes(false), "out", 0.5), frame(nodes(true), "out", 0.5));
    assert!(worst(&a, &b) <= 4, "differs by {}", worst(&a, &b));
}

/// Still generators under a moving camera are evaluated where it puts each
/// pixel: not drawn once and stretched, nor cut off at the frame's edge.
#[test]
fn a_camera_moving_over_still_shaders_keeps_them_sharp_and_whole() {
    let code = "float4 shade(float2 pos, float px) { float2 g = floor(pos / 2.0); \
                float k = frac((g.x + g.y) * 0.5) * 2.0; return float4(k, k, k, 1.0); }";
    let scale = |moving: bool| match moving {
        true => json!({"keys": [{"t": 0, "v": [3], "ease": "linear"}, {"t": 4, "v": [5]}]}),
        false => json!(4),
    };
    let nodes = |moving: bool, shader: &Value, look: Value| {
        let mut n = json!({
            "checks": shader,
            "cam": {"op": "transform", "inputs": {"source": "checks"}, "params": {
                "anchor": [-40, -30], "position": [160, 90], "scale": scale(moving)}},
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "out": over("cam", "bg"),
        });
        if !look.is_null() {
            n["look"] = look;
            n["cam"]["inputs"]["source"] = json!("look");
        }
        n
    };
    let shader = json!({"op": "shader", "params": {"code": code}});
    let want = frame(nodes(false, &shader, Value::Null), "out", 2.0);
    assert!(sharpness(&want) > 50.0);
    let mut timed = shader.clone();
    timed["timing"] = json!({"in": 0.5, "out": 3.0});
    let faded = json!({"op": "opacity", "inputs": {"source": "checks"}, "params": {"opacity":
        {"keys": [{"t": 0, "v": [0]}, {"t": 1, "v": [1]}]}}});
    for (name, shader, look) in [
        ("still", &shader, Value::Null),
        ("with a window", &timed, Value::Null),
        ("under a fade", &shader, faded.clone()),
        ("with a window, under a fade", &timed, faded),
    ] {
        let got = frame(nodes(true, shader, look), "out", 2.0);
        assert!(worst(&got, &want) <= 1, "{name}: differs by {}", worst(&got, &want));
    }
    // At half resolution it is upscaled, but of what the camera shows.
    let mut half = shader.clone();
    half["params"]["resolution"] = json!(0.5);
    half["params"]["code"] = json!(code.replace("/ 2.0", "/ 16.0"));
    let mut full = half.clone();
    full["params"]["resolution"] = json!(1.0);
    let a = frame(nodes(true, &half, Value::Null), "out", 2.0);
    let b = frame(nodes(true, &full, Value::Null), "out", 2.0);
    let off = a.iter().zip(&b).filter(|(x, y)| x.abs_diff(**y) > 8).count();
    assert!(off * 10 < a.len(), "{off} of {} channels differ", a.len());
}

/// With motion blur, what a moving camera shows through a crop, a warp and
/// a blur matches sampling every layer.
#[test]
fn pushed_looks_match_full_sampling_under_motion_blur() {
    let nodes = json!({
        "bg": {"op": "solid", "params": {"color": "#102030"}},
        "a": {"op": "path", "params": {"d": "M 100 60 l 90 10 l -10 60 l -70 -5 Z", "color": "#f0c040"}},
        "b": {"op": "path", "params": {"d": "M 150 40 l 40 0 l 0 80 l -40 0 Z", "color": "#4080f0"}},
        "pair": over("a", "b"),
        "cut": {"op": "crop", "inputs": {"source": "pair"}, "params": {"rect": [110, 50, 90, 60]}},
        "wavy": {"op": "wave", "inputs": {"source": "cut"}, "params": {"amplitude": 3, "wavelength": 40}},
        "soft": {"op": "blur", "inputs": {"source": "pair"}, "params": {"radius": 2}},
        "lit": {"op": "blend", "inputs": {"fg": "soft", "bg": "wavy"}, "params": {"mode": "add", "opacity": 0.4}},
        "cam": {"op": "transform", "inputs": {"source": "lit"}, "params": {"anchor": [150, 80],
            "position": {"keys": [{"t": 0, "v": [100, 60], "ease": "linear"}, {"t": 0.5, "v": [220, 120]}]},
            "scale": {"keys": [{"t": 0, "v": [1], "ease": "linear"}, {"t": 0.5, "v": [1.8]}]}}},
        "out": over("cam", "bg"),
    });
    let d = doc_with(nodes, "out", Some(6));
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.1, 0.25, 0.4] {
        let (a, _) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        // Only where layers cross may an average of each differ.
        let off = a.iter().zip(&b).filter(|(x, y)| x.abs_diff(**y) > 6).count();
        assert!(off * 100 < a.len(), "t={t}: {off} of {} channels differ", a.len());
    }
}

/// What is on screen is still told from what a camera's crop cuts away.
#[test]
fn a_word_a_moved_crop_cuts_away_is_not_on_screen() {
    let nodes = |rect: [i32; 4]| {
        json!({
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "word": {"op": "text", "params": {"text": "Aa", "size": 24, "font": "ultrafast:sans", "position": [140, 80]}},
            "cut": {"op": "crop", "inputs": {"source": "word"}, "params": {"rect": rect}},
            "cam": {"op": "transform", "inputs": {"source": "cut"}, "params": {"anchor": [160, 90], "position": [160, 90], "scale": 2}},
            "out": over("cam", "bg"),
        })
    };
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut seen = |rect| {
        let d = doc_with(nodes(rect), "out", None);
        r.render_rgba8(&d, 0.0).unwrap();
        r.visible(&d, 0.0).iter().any(|v| v.element.node == "word")
    };
    assert!(seen([100, 60, 100, 60]));
    assert!(!seen([0, 0, 60, 40]));
}
/// `n` shots in turn, each its own camera on the same word.
fn shots(n: usize, at_once: bool) -> Document {
    let mut nodes = json!({
        "word": {"op": "text", "params": {"text": "Aa", "size": 24, "color": "#ffffff", "font": "ultrafast:sans", "position": [140, 80]}},
        "bg": {"op": "solid", "params": {"color": "#000000"}},
    });
    let mut under = "bg".to_string();
    for i in 0..n {
        nodes[format!("c{i}")] = json!({"op": "transform", "inputs": {"source": "word"},
            "params": {"position": [160, 90], "anchor": [160, 90], "scale": 6.0}});
        let mut shot = over(&format!("c{i}"), &under);
        if !at_once {
            shot["timing"] = json!({"in": 0.1 * i as f64, "out": 0.1 * (i + 1) as f64});
        }
        nodes[format!("o{i}")] = shot;
        under = format!("o{i}");
    }
    doc_with(nodes, &under, None)
}

/// Any number of shots may show one layer: each camera draws it sharp, and
/// holds no more memory than the only camera would.
#[test]
fn a_layer_many_shots_show_stays_sharp_in_each() {
    let mut one = Renderer::new(Device::new().unwrap()).unwrap();
    let (want, _) = one.render_rgba8(&shots(1, false), 0.05).unwrap();
    for n in [9, 35] {
        let d = shots(n, false);
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        for i in [0, 4, n - 1] {
            let (got, _) = r.render_rgba8(&d, 0.1 * i as f64 + 0.05).unwrap();
            assert!(
                worst(&got, &want) <= 1,
                "shot {i} of {n}: differs by {}",
                worst(&got, &want)
            );
        }
        let mut fresh = Renderer::new(Device::new().unwrap()).unwrap();
        fresh.render_rgba8(&d, 0.15).unwrap();
        assert_eq!(fresh.raster_bytes(), one.raster_bytes(), "{n} shots");
    }
}

/// A mark stamped all over one picture keeps one drawing, as fine as they
/// need and half as fine again (in steps of a fifth).
#[test]
fn a_layer_stamped_many_times_at_once_is_drawn_once() {
    let mut one = Renderer::new(Device::new().unwrap()).unwrap();
    let (want, _) = one.render_rgba8(&shots(1, true), 0.05).unwrap();
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let (got, _) = r.render_rgba8(&shots(30, true), 0.05).unwrap();
    assert!(
        r.raster_bytes() <= 4 * one.raster_bytes(),
        "{} bytes, {} for one",
        r.raster_bytes(),
        one.raster_bytes()
    );
    let (got, want) = (sharpness(&got), sharpness(&want));
    assert!(got > 0.9 * want, "sharpness {got}, {want} drawn by itself");
    // (Up to eight each have their own.)
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.render_rgba8(&shots(8, true), 0.05).unwrap();
    assert_eq!(r.raster_bytes(), 8 * one.raster_bytes());
}
/// `n` marks at once, of one layer or a layer each; drawn around `o`, in
/// sizes around `scale`.
fn marks(n: usize, o: [f64; 2], size: f64, scale: f64, shared: bool) -> Value {
    let s = size / 20.0;
    let d = format!(
        "M {} {} l {} {} l {} {} l {} {} Z M {} {} l {} 0 l 0 {} l {} 0 Z",
        o[0] - 10.0 * s,
        o[1] + 8.0 * s,
        10.0 * s,
        -18.0 * s,
        10.0 * s,
        18.0 * s,
        -10.0 * s,
        -5.0 * s,
        o[0] - 9.0 * s,
        o[1] + 8.5 * s,
        18.0 * s,
        1.5 * s,
        -18.0 * s,
    );
    let mut nodes = json!({"bg": {"op": "solid", "params": {"color": "#102030"}}});
    let mut under = "bg".to_string();
    for i in 0..n {
        let layer = if shared { "mark".to_string() } else { format!("mark{i}") };
        nodes[&layer] = json!({"op": "path", "params": {"d": d, "color": "#ffffff"}});
        let at = [40.0 + 60.0 * (i % 5) as f64, 34.0 + 52.0 * (i / 5) as f64];
        nodes[format!("t{i}")] = put(
            &layer,
            o,
            json!(at),
            json!(scale * (1.0 - 0.03 * i as f64)),
            7.0 * i as f64,
        );
        nodes[format!("o{i}")] = over(&format!("t{i}"), &under);
        under = format!("o{i}");
    }
    nodes["out"] = over(&under, "bg");
    nodes
}

/// A layer more than eight transforms show at once is drawn once for all of
/// them: whole wherever it lies, and as sharp as a layer for each.
#[test]
fn a_layer_shown_many_times_at_once_is_whole_and_sharp() {
    for (name, o, size, scale) in [
        ("as drawn", [160.0, 90.0], 40.0, 1.0),
        ("drawn around its own (0, 0)", [0.0, 0.0], 40.0, 1.0),
        ("far off and shown small", [4200.0, 2600.0], 1200.0, 1.0 / 30.0),
        ("small and shown big", [60.0, 40.0], 5.0, 8.0),
    ] {
        for mb in [None, Some(4)] {
            let draw = |shared: bool| {
                let mut r = Renderer::new(Device::new().unwrap()).unwrap();
                let d = doc_with(marks(13, o, size, scale, shared), "out", mb);
                r.render_rgba8(&d, 0.5).unwrap().0
            };
            let (got, want) = (draw(true), draw(false));
            let lit = |px: &[u8]| px.chunks_exact(4).map(|p| p[0] as f64).sum::<f64>();
            assert!(lit(&want) > 1.2 * 16.0 * (W * H) as f64, "{name}: in the picture");
            assert!(
                (lit(&got) / lit(&want) - 1.0).abs() < 0.02,
                "{name}, motion blur {mb:?}: {} and {}",
                lit(&got),
                lit(&want)
            );
            let (s, w) = (sharpness(&got), sharpness(&want));
            assert!(
                s > 0.85 * w,
                "{name}, motion blur {mb:?}: sharpness {s}, {w} drawn each"
            );
        }
    }
}

/// Nine cameras at once over one layer of `kind`, each on its own part of it,
/// `apart` px from the last one's: of one layer, or a layer each.
fn looks_at(kind: &str, apart: f64, scale: f64, shared: bool) -> Value {
    let long = 8.0 * apart + 600.0;
    let layer = match kind {
        "copies" => {
            let at: Vec<f64> = (0..(long / 40.0) as usize)
                .flat_map(|k| [40.0 * k as f64 - 280.0, 60.0])
                .collect();
            json!({"op": "instances", "inputs": {"source": "tuft"}, "params": {"points": at}})
        }
        _ => json!({"op": "particles", "params": {"seed": 4, "rate": long / 20.0, "life": [2, 2],
            "position": [long / 2.0 - 300.0, 30], "emitter_size": [long, 40], "speed": [0, 4], "size": [20, 20]}}),
    };
    let mut nodes = json!({
        "bg": {"op": "solid", "params": {"color": "#102030"}},
        // (Of one still path all copies would be one, too.)
        "leaf": {"op": "path", "params": {"d": "M 0 0 L -12 -30 L 12 -30 Z", "color": "#ffffff"}},
        "stem": {"op": "path", "params": {"d": "M -8 0 L -8 -40 L 8 -40 L 8 0 Z", "color": "#f0a040"}},
        "tuft": over("leaf", "stem"),
    });
    let mut under = "bg".to_string();
    for i in 0..9 {
        let name = if shared {
            "field".to_string()
        } else {
            format!("field{i}")
        };
        nodes[&name] = layer.clone();
        let y = 26.0 + 16.0 * i as f64;
        let on = json!({"keys": [{"t": 0, "v": [150, y]}, {"t": 1, "v": [170, y]}]});
        nodes[format!("t{i}")] = put(&name, [apart * i as f64, 40.0], on, json!(scale), 0.0);
        nodes[format!("o{i}")] = over(&format!("t{i}"), &under);
        under = format!("o{i}");
    }
    nodes["out"] = over(&under, "bg");
    nodes
}

/// So are copies and particles, however far apart the places are that the
/// cameras show.
#[test]
fn copies_shown_many_times_at_once_are_whole_and_sharp() {
    for kind in ["copies", "particles"] {
        for (name, apart, scale) in [
            ("shown small, far apart", 1200.0, 0.3),
            ("as drawn", 300.0, 1.0),
            ("all of one place, shown big", 0.0, 2.0),
        ] {
            for mb in [None, Some(4)] {
                let draw = |shared: bool| {
                    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
                    let d = doc_with(looks_at(kind, apart, scale, shared), "out", mb);
                    r.render_rgba8(&d, 0.5).unwrap().0
                };
                let (got, want) = (draw(true), draw(false));
                let lit = |px: &[u8]| px.chunks_exact(4).map(|p| p[0] as f64).sum::<f64>();
                let (l, w) = (lit(&got), lit(&want));
                assert!(w > 1.5 * 16.0 * (W * H) as f64, "{kind}, {name}: in the picture ({w})");
                assert!(
                    (l / w - 1.0).abs() < 0.03,
                    "{kind}, {name}, motion blur {mb:?}: {l} and {w}"
                );
                let (s, w) = (sharpness(&got), sharpness(&want));
                assert!(
                    s > 0.85 * w,
                    "{kind}, {name}, motion blur {mb:?}: sharpness {s}, {w} drawn each"
                );
            }
        }
    }
}

/// A figure drawn around `o` in its own space, put into the frame by the
/// transforms over it: the picture is the same wherever `o` is.
fn placed(o: [f64; 2], make: &dyn Fn([f64; 2]) -> Value) -> Value {
    let mut nodes = make(o);
    nodes["bg"] = json!({"op": "solid", "params": {"color": "#304050"}});
    nodes["out"] = over("top", "bg");
    nodes
}

fn bar(o: [f64; 2], x: f64, y: f64, w: f64, h: f64, color: &str) -> Value {
    json!({"op": "path", "params": {"d": format!("M {} {} l {w} 0 l 0 {h} l {} 0 Z", o[0] + x, o[1] + y, -w), "color": color}})
}

fn put(source: &str, anchor: [f64; 2], position: Value, scale: Value, rotation: f64) -> Value {
    json!({"op": "transform", "inputs": {"source": source},
        "params": {"anchor": anchor, "position": position, "scale": scale, "rotation": rotation}})
}

/// Draws `make`'s figure inside the frame, around (0, 0) and far outside
/// it, and compares.
fn whole_anywhere(name: &str, make: &dyn Fn([f64; 2]) -> Value) {
    for mb in [None, Some(4)] {
        let at = |o: [f64; 2]| {
            let mut r = Renderer::new(Device::new().unwrap()).unwrap();
            r.render_rgba8(&doc_with(placed(o, make), "out", mb), 1.0).unwrap().0
        };
        let want = at([160.0, 90.0]);
        let lit = want.chunks_exact(4).filter(|p| p[0] > 180).count();
        assert!(lit > 1500, "{name}: the figure is in the picture ({lit} pixels)");
        for o in [[0.0, 0.0], [2000.0, 2000.0], [-900.0, 60.0]] {
            let got = at(o);
            let off = got.iter().zip(&want).filter(|(a, b)| a.abs_diff(**b) > 24).count();
            assert!(
                off < 60,
                "{name}, drawn around {o:?}, motion blur {mb:?}: {off} channels differ"
            );
        }
    }
}

/// Films lost parts of their figures: a group under two stacked transforms
/// was drawn before the outer one moved it, as far as the frame reaches.
#[test]
fn a_transform_of_a_transform_loses_nothing() {
    // More layers than one kernel binds textures; a breathing scale on the
    // body, a transform that places it.
    let many = |o: [f64; 2]| {
        let mut n = json!({});
        let mut top = String::new();
        for i in 0..24 {
            n[format!("b{i}")] = bar(o, -48.0 + 4.0 * i as f64, -30.0, 3.0, 60.0, "#f06040");
            top = match i {
                0 => "b0".into(),
                _ => {
                    n[format!("o{i}")] = over(&format!("b{i}"), &top);
                    format!("o{i}")
                }
            };
        }
        let breath = json!({"keys": [{"t": 0, "v": [1, 1], "ease": "linear"}, {"t": 2, "v": [1, 1.1]}]});
        n["body"] = put(&top, o, json!(o), breath, 0.0);
        n["top"] = put("body", o, json!([150, 80]), json!(1.2), 10.0);
        n
    };
    whole_anywhere("24 layers", &many);
    // Still parts, one limb that swings, stacked under a walk.
    let puppet = |o: [f64; 2]| {
        let walk = json!({"keys": [{"t": 0, "v": [100, 90], "ease": "linear"}, {"t": 2, "v": [200, 90]}]});
        let mut n = json!({
            "torso": bar(o, -20.0, -30.0, 40.0, 50.0, "#f0a040"),
            "head": {"op": "shape", "params": {"kind": "ellipse", "center": [o[0], o[1] - 42.0], "size": [26, 26], "color": "#f0c080"}},
            "limb": bar(o, -8.0, 18.0, 16.0, 36.0, "#e05050"),
            "swing": put("limb", [o[0], o[1] + 18.0], json!([o[0], o[1] + 18.0]), json!(1), 25.0),
            "b1": over("head", "torso"),
            "b2": over("swing", "b1"),
            "pose": put("b2", o, json!(o), json!(1), 0.0),
            "still": put("pose", o, json!(o), json!([1.1, 1.0]), 0.0),
            "top": put("still", o, walk, json!(1), 0.0),
        });
        n["swing"]["params"]["rotation"] =
            json!({"keys": [{"t": 0, "v": [-30], "ease": "linear"}, {"t": 2, "v": [80]}]});
        n
    };
    whole_anywhere("a puppet", &puppet);
}

/// One fill, texture or part read by several figures, each under its own
/// transform, is drawn whole for each.
#[test]
fn a_part_several_transforms_read_is_whole_for_each() {
    let fills = [
        ("a solid", json!({"op": "solid", "params": {"color": "#f0a020"}})),
        (
            "a shader",
            json!({"op": "shader", "params": {"code": "float4 shade(float2 pos, float px) { return float4(1.0, 0.5, 0.0, 1.0); }"}}),
        ),
        (
            "noise",
            json!({"op": "noise", "params": {"a": "#f0a020", "b": "#f0a020"}}),
        ),
    ];
    for (name, fill) in fills {
        let masked = |o: [f64; 2]| {
            json!({
                "fill": fill,
                "p": bar(o, -30.0, -30.0, 60.0, 60.0, "#ffffff"),
                "q": bar(o, -20.0, -40.0, 40.0, 80.0, "#ffffff"),
                "m1": {"op": "mask", "inputs": {"source": "fill", "matte": "p"}},
                "m2": {"op": "mask", "inputs": {"source": "fill", "matte": "q"}},
                "a": put("m1", o, json!([80, 90]), json!(1), 0.0),
                "b": put("m2", o, json!([240, 90]), json!(1), 90.0),
                "top": over("a", "b"),
            })
        };
        whole_anywhere(name, &masked);
    }
    let shape = |o: [f64; 2]| {
        json!({
            "leg": {"op": "shape", "params": {"kind": "rect", "center": o, "size": [40, 60], "color": "#f0a020"}},
            "half": {"op": "opacity", "inputs": {"source": "leg"}, "params": {"opacity": 0.98}},
            "a": put("leg", o, json!([80, 90]), json!(1), 0.0),
            "b": put("half", o, json!([240, 90]), json!(1), 30.0),
            "c": put("leg", o, json!([160, 90]), json!(0.8), 60.0),
            "ab": over("a", "b"),
            "top": over("c", "ab"),
        })
    };
    whole_anywhere("a shape", &shape);
}

/// Blurs, shadows, warps and crops of figures, and figures under an
/// `opacity`, wherever they are drawn.
#[test]
fn looks_on_a_figure_lose_nothing() {
    let walk = || json!({"keys": [{"t": 0, "v": [140, 90], "ease": "linear"}, {"t": 2, "v": [180, 90]}]});
    let shade = |of: &str, code: &str| {
        let code = format!("float4 shade(float2 pos, float px) {{ {code} }}");
        json!({"op": "shader", "inputs": {"in0": of}, "params": {"code": code}})
    };
    let looks: [(&str, &dyn Fn([f64; 2]) -> Value); 13] = [
        (
            "blur",
            &|_| json!({"op": "blur", "inputs": {"source": "pair"}, "params": {"radius": 4}}),
        ),
        (
            "blur of a path",
            &|_| json!({"op": "blur", "inputs": {"source": "b"}, "params": {"radius": 4}}),
        ),
        (
            "drop shadow",
            &|_| json!({"op": "drop_shadow", "inputs": {"source": "pair"}, "params": {"radius": 5, "offset": [10, 12]}}),
        ),
        (
            "glow",
            &|_| json!({"op": "glow", "inputs": {"source": "pair"}, "params": {"radius": 6}}),
        ),
        (
            "wave",
            &|_| json!({"op": "wave", "inputs": {"source": "pair"}, "params": {"amplitude": 0}}),
        ),
        (
            "crop",
            &|o: [f64; 2]| json!({"op": "crop", "inputs": {"source": "pair"}, "params": {"rect": [o[0] - 30.0, o[1] - 35.0, 70, 60]}}),
        ),
        (
            "opacity",
            &|_| json!({"op": "opacity", "inputs": {"source": "pair"}, "params": {"opacity": {"keys": [{"t": 0, "v": [0.9]}, {"t": 2, "v": [1]}]}}}),
        ),
        (
            "lut",
            &|_| json!({"op": "adjust", "inputs": {"source": "pair"}, "params": {"saturation": 0.9}}),
        ),
        // (Shaders may read a layer anywhere: an outline is one over a blur.)
        (
            "outline",
            &|_| json!({"op": "stroke_outline", "inputs": {"source": "pair"}, "params": {"width": 4, "color": "#ffffff"}}),
        ),
        (
            "outline of a path",
            &|_| json!({"op": "stroke_outline", "inputs": {"source": "b"}, "params": {"width": 4, "color": "#ffffff"}}),
        ),
        ("shader", &|_| shade("pair", "return input(0, pos);")),
        ("shader that looks beside it", &|_| {
            shade("pair", "return max(input(0, pos), input(0, pos + float2(5, 4)));")
        }),
        ("shader of a blur", &|_| {
            shade(
                "soft",
                "return smoothstep(0.3, 0.5, input(0, pos).a) * float4(1, 1, 1, 1);",
            )
        }),
    ];
    for (name, look) in looks {
        let figure = |o: [f64; 2]| {
            json!({
                "a": bar(o, -35.0, -30.0, 50.0, 40.0, "#f0a020"),
                "b": bar(o, -10.0, -20.0, 45.0, 45.0, "#f06060"),
                "pair": over("b", "a"),
                "soft": {"op": "blur", "inputs": {"source": "pair"}, "params": {"radius": 5}},
                "look": look(o),
                "top": put("look", o, walk(), json!(1), 0.0),
            })
        };
        whole_anywhere(name, &figure);
    }
}

/// A blurred mark far off in a wide world, with the camera on it, and the
/// world seen small.
#[test]
fn a_camera_finds_a_blurred_mark_far_outside_the_frame() {
    let world = |position: [f64; 2], scale: f64| {
        json!({
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "mark": {"op": "path", "params": {"d": "M 1970 60 l 60 0 l 0 60 l -60 0 Z", "color": "#ffffff"}},
            "soft": {"op": "blur", "inputs": {"source": "mark"}, "params": {"radius": 6}},
            "cam": put("soft", [2000.0, 90.0], json!(position), json!(scale), 0.0),
            "out": over("cam", "bg"),
        })
    };
    for (scale, most) in [(1.0, 60.0), (0.4, 24.0)] {
        let px = frame(world([160.0, 90.0], scale), "out", 0.0);
        let row: Vec<u8> = (0..W).map(|x| px[(90 * W + x) * 4]).collect();
        // (As wide as it is, at half its brightness in linear light.)
        let wide = row.iter().filter(|v| **v > 188).count() as f64;
        assert!(
            (wide - most).abs() <= 4.0,
            "at scale {scale}: {wide} px wide, {most} drawn"
        );
    }
}

/// Soft-edged ground many frames wide seen small, by itself and in a group,
/// is as wide as it is.
#[test]
fn a_soft_edge_far_wider_than_the_frame_is_whole_seen_small() {
    let row = |scale: f64, half: f64, group: bool| {
        let d = format!("M{} -400H{half}V400H{}Z", -half, -half);
        let source = if group { "pair" } else { "ground" };
        let nodes = json!({
            "bg": {"op": "solid", "params": {"color": "#000000"}},
            "ground": {"op": "path", "params": {"d": d, "color": "#ffffff", "feather": 8}},
            "stone": {"op": "path", "params": {"d": "M-10 -10H10V10H-10Z", "color": "#ffffff"}},
            "pair": over("ground", "stone"),
            "small": put(source, [0.0, 0.0], json!([160, 90]), json!(scale), 0.0),
            "out": over("small", "bg"),
        });
        let px = frame(nodes, "out", 0.0);
        let on: Vec<usize> = (0..W).filter(|&x| px[(90 * W + x) * 4] > 188).collect();
        (on.first().copied().unwrap_or(W), on.last().copied().unwrap_or(0))
    };
    for (scale, half) in [(0.1, 1200.0), (0.3, 480.0), (0.3, 5000.0)] {
        let wide = f64::min(scale * half, 160.0);
        let want = (160.0 - wide, 160.0 + wide - 1.0);
        for group in [false, true] {
            let (a, b) = row(scale, half, group);
            assert!(
                (a as f64 - want.0).abs() <= 2.0 && (b as f64 - want.1).abs() <= 2.0,
                "{half} px each way at scale {scale} (in a group: {group}): from {a} to {b}, not {want:?}"
            );
        }
    }
}

/// A soft-edged ground several frames wide under a camera that pans along
/// it: the ground is in every frame of the pan.
#[test]
fn a_soft_ground_wider_than_three_frames_stays_under_a_panning_camera() {
    let nodes = json!({
        "sky": {"op": "path", "params": {"d": "M -400 -100 H 2000 V 300 H -400 Z", "color": "#000000"}},
        "ground": {"op": "path", "params": {"d": "M -300 120 H 1700 V 300 H -300 Z", "color": "#ffffff", "feather": 10}},
        "world": {"op": "scene2d", "items": [{"source": "sky"}, {"source": "ground"}]},
        "cam": {"op": "camera2d", "inputs": {"scene": "world"},
                "params": {"look": {"keys": [[0, [160, 90]], [4, [1400, 90]]]}, "zoom": 1}},
    });
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let d = doc_with(nodes, "cam", None);
    for step in 0..=80 {
        let t = step as f64 * 0.05;
        let px = r.render_rgba8(&d, t).unwrap().0;
        let dark: Vec<usize> = (0..W).filter(|&x| px[(160 * W + x) * 4] < 200).collect();
        assert!(
            dark.is_empty(),
            "at {t} s the ground is missing at x {:?}..{:?}",
            dark.first(),
            dark.last()
        );
    }
}

/// A soft ground reaching far past a frame `h` px tall, and a camera that
/// looks at it far below its middle, a little closer. The frame's leftmost
/// column, row by row.
fn tall_ground(h: usize, blur: bool, zoom: f64) -> Vec<u8> {
    let far = 20 * h as i64;
    let nodes = json!({
        "bg": {"op": "solid", "params": {"color": "#000000"}},
        "ground": {"op": "path", "params": {"color": "#ffffff", "feather": 12.0,
            "d": format!("M-200 {}H200V{far}H-200Z", -far)}},
        "all": over("ground", "bg"),
        "cam": {"op": "transform", "inputs": {"source": "all"}, "params": {
            "anchor": [32, 2 * h], "position": [32, h / 2], "scale": zoom}},
    });
    let mut format = json!({"width": 64, "height": h, "fps": 30, "duration": 4});
    if blur {
        format["motion_blur"] = json!({"samples": 4, "shutter": 0.5});
    }
    let doc = json!({"version": 1, "format": format, "output": "cam", "nodes": nodes});
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let px = r
        .render_rgba8(&Document::from_json(&doc.to_string()).unwrap(), 1.0)
        .unwrap()
        .0;
    px.chunks_exact(64 * 4).map(|row| row[0]).collect()
}

/// What a soft layer is made of is drawn as far as it is read, however tall
/// the frame: a frame as tall as a 4K short's had the lower part of it empty
/// (nothing was drawn wider or taller than 8192 texels, counted from the top).
#[test]
fn a_soft_ground_is_whole_in_a_tall_frame() {
    for h in [64, 4096] {
        for blur in [false, true] {
            for zoom in [1.0, 1.02, 1.4] {
                let rows = tall_ground(h, blur, zoom);
                let (least, row) = rows.iter().zip(0..).min().unwrap();
                assert!(
                    *least >= 254,
                    "{h} rows, blur {blur}, zoom {zoom}: {least} in row {row}"
                );
            }
        }
    }
}

/// Eight squares of noise in a grid, shown much smaller than they are.
/// `shared`: they all show the same one.
fn grid_of_noise(shared: bool) -> Vec<u8> {
    let mut nodes = json!({"bg": {"op": "solid", "params": {"color": "#ffffff"}}});
    let mut under = "bg".to_string();
    for i in 0..8 {
        let own = if shared { 0 } else { i };
        let [noise, square, tex] = ["noise", "square", "tex"].map(|n| format!("{n}{own}"));
        nodes[&noise] = json!({"op": "noise", "params": {"scale": [60, 60], "octaves": 3}});
        nodes[&square] = json!({"op": "path", "params": {"d": "M-250 -150H250V150H-250Z", "color": "#cc3355"}});
        nodes[&tex] = json!({"op": "mask", "inputs": {"source": noise, "matte": square}});
        nodes[format!("m{i}")] = json!({"op": "transform", "inputs": {"source": tex}, "params": {
            "anchor": [0, 0], "scale": 0.12, "position": [40 + 80 * (i % 4), 45 + 90 * (i / 4)]}});
        nodes[format!("o{i}")] = over(&format!("m{i}"), &under);
        under = format!("o{i}");
    }
    frame(nodes, &under, 0.0)
}

/// Noise that many small transforms show is drawn for each where it shows: in
/// one picture for all of them it would be far larger than the frame, and all
/// of that but four frames was left out.
#[test]
fn noise_shown_small_many_times_is_whole() {
    let (own, shared) = (grid_of_noise(false), grid_of_noise(true));
    assert!(worst(&own, &shared) <= 1, "differs by {}", worst(&own, &shared));
}
