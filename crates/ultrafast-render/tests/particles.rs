//! Particles under transforms, in pixels.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 240;
const H: usize = 160;

fn draw(r: &mut Renderer, nodes: Value, blur: bool, t: f64) -> Vec<u8> {
    let mut format = json!({"width": W, "height": H, "fps": 30, "duration": 4});
    if blur {
        format["motion_blur"] = json!({"samples": 8, "shutter": 0.5});
    }
    let doc = Document::from_json(&json!({"version": 1, "format": format, "output": "o", "nodes": nodes}).to_string())
        .unwrap();
    let px = r.render_rgba8(&doc, t).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    px
}

fn far(a: &[u8], b: &[u8]) -> (u8, f64) {
    let d: Vec<u8> = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).collect();
    let big = d.iter().filter(|v| **v > 24).count() as f64 / d.len() as f64;
    (d.iter().copied().max().unwrap_or(0), big)
}

/// Dots `k` times as large and as far apart, around the frame's center.
fn dots(k: f64) -> Value {
    json!({"op": "particles", "params": {"seed": 3, "rate": 40, "life": [1, 1], "position": [120, 80],
        "emitter_size": [60.0 * k, 40.0 * k], "speed": [5.0 * k, 20.0 * k], "gravity": [0, 30.0 * k],
        "size": [4.0 * k, 4.0 * k], "fade_in": 0, "fade_out": 0}})
}

#[test]
fn a_zoom_draws_particles_at_their_final_size() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let zoomed = draw(
        &mut r,
        json!({"p": dots(1.0), "o": {"op": "transform", "inputs": {"source": "p"}, "params": {"scale": 3}}}),
        false,
        1.0,
    );
    let large = draw(&mut r, json!({"o": dots(3.0)}), false, 1.0);
    let (most, big) = far(&zoomed, &large);
    assert!(big < 0.002, "{most} {big}");
    assert!(large.chunks_exact(4).filter(|p| p[3] > 200).count() > 300);
    // Under a picture of several layers too, and turned.
    let nodes = |over: bool| {
        let bg = json!({"op": "solid", "params": {"color": "#203040"}});
        let turn = json!({"scale": 3, "rotation": 40});
        match over {
            true => json!({"p": dots(1.0), "bg": bg, "all": {"op": "over", "inputs": ["bg", "p"]},
                "o": {"op": "transform", "inputs": {"source": "all"}, "params": turn}}),
            false => {
                json!({"p": dots(3.0), "bg": bg, "t": {"op": "transform", "inputs": {"source": "p"}, "params": {"rotation": 40}},
                "o": {"op": "over", "inputs": ["bg", "t"]}})
            }
        }
    };
    let (a, b) = (
        draw(&mut r, nodes(true), false, 1.0),
        draw(&mut r, nodes(false), false, 1.0),
    );
    let (most, big) = far(&a, &b);
    assert!(big < 0.002, "{most} {big}");
}

#[test]
fn two_cameras_each_draw_their_own() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let cam = |x: i32, s: i32| json!({"op": "transform", "inputs": {"source": "p"}, "params": {"scale": s, "position": [x, 80]}});
    let both = draw(
        &mut r,
        json!({"p": dots(1.0), "a": cam(120, 3), "b": cam(120, 1), "o": {"op": "over", "inputs": ["a", "b"]}}),
        false,
        1.0,
    );
    let apart = draw(
        &mut r,
        json!({"p": dots(1.0), "q": dots(1.0), "a": cam(120, 3),
            "b": {"op": "transform", "inputs": {"source": "q"}, "params": {"scale": 1, "position": [120, 80]}},
            "o": {"op": "over", "inputs": ["a", "b"]}}),
        false,
        1.0,
    );
    assert_eq!(far(&both, &apart).0, 0);
}

#[test]
fn a_moving_camera_blurs_still_particles() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut p = dots(1.0);
    for k in ["speed", "gravity"] {
        p["params"][k] = json!([0, 0]);
    }
    let pan = |p: &Value| {
        json!({"p": p, "o": {"op": "transform", "inputs": {"source": "p"},
            "params": {"position": {"keys": [[0, [-780, 80]], [2, [1020, 80]]]}}}})
    };
    // 900 px/s for a 60th of a second: 15 px.
    let blurred = draw(&mut r, pan(&p), true, 1.0);
    let sharp = draw(&mut r, pan(&p), false, 1.0);
    let sum = |px: &[u8]| px.chunks_exact(4).map(|p| p[3] as f64).sum::<f64>();
    let wide = |px: &[u8]| px.chunks_exact(4).filter(|p| p[3] > 8).count();
    assert!(
        (sum(&blurred) / sum(&sharp) - 1.0).abs() < 0.05,
        "{} {}",
        sum(&blurred),
        sum(&sharp)
    );
    assert!(wide(&blurred) > wide(&sharp) * 2, "{} {}", wide(&blurred), wide(&sharp));
    // As many samples as anyone could want look the same.
    r.set_full_motion_blur(true);
    let mut format = pan(&p);
    format["o"]["params"]["position"] = json!({"keys": [[0, [-780, 80]], [2, [1020, 80]]]});
    let sampled = draw(&mut r, format, true, 1.0);
    let (most, big) = far(&blurred, &sampled);
    assert!(big < 0.02, "{most} {big}");
}

/// Drawn at `k` times the film's size: how much of it (0..1) is lit, and the
/// box (film px) all that is lit is in.
fn lit(r: &mut Renderer, nodes: &Value, k: f64) -> (f64, [f64; 4]) {
    let (w, h) = ((W as f64 * k) as usize, (H as f64 * k) as usize);
    r.set_output_size(Some((w as u32, h as u32)));
    let px = draw(r, nodes.clone(), false, 1.0);
    r.set_output_size(None);
    let (mut sum, mut b) = (0.0, [f64::MAX, f64::MAX, f64::MIN, f64::MIN]);
    for (i, p) in px.as_chunks::<4>().0.iter().enumerate() {
        let a = p[3] as f64 / 255.0;
        sum += a;
        if a > 0.5 {
            let (x, y) = ((i % w) as f64 / k, (i / w) as f64 / k);
            b = [b[0].min(x), b[1].min(y), b[2].max(x + 1.0 / k), b[3].max(y + 1.0 / k)];
        }
    }
    (sum / (w * h) as f64, b)
}

/// One still particle in the middle that shows a leaf 30 x 12 px big.
fn leaf(more: Value) -> Value {
    let mut params = json!({"seed": 2, "rate": 1, "life": [9, 9], "position": [120, 80], "speed": [0, 0], "gravity": [0, 0], "size": [60, 60],
        "size_jitter": 0, "fade_in": 0, "fade_out": 0, "shape": "sprite", "rotation": 0});
    params
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    json!({"leaf": {"op": "path", "params": {"d": "M100 40h30v12h-30Z", "color": "#40a040"}},
        "o": {"op": "particles", "inputs": {"sprite": "leaf"}, "params": params}})
}

#[test]
fn a_sprite_is_as_large_whatever_size_the_film_is_drawn_at() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // As it always was at the film's own size: a square of its layer, 64 px
    // of it here, shown 60 px large.
    let old = leaf(json!({}));
    let (whole, b) = lit(&mut r, &old, 1.0);
    assert!(
        (b[2] - b[0] - 30.0 * 60.0 / 64.0).abs() < 1.5 && (b[3] - b[1] - 12.0 * 60.0 / 64.0).abs() < 1.5,
        "{b:?}"
    );
    // With a box, that part of it, in its shape.
    let all = leaf(json!({"box": "picture"}));
    let (filled, b) = lit(&mut r, &all, 1.0);
    assert!(
        (b[2] - b[0] - 60.0).abs() < 1.5 && (b[3] - b[1] - 24.0).abs() < 1.5,
        "{b:?}"
    );
    assert!(
        (b[0] + b[2] - 240.0).abs() < 2.0 && (b[1] + b[3] - 160.0).abs() < 2.0,
        "{b:?}"
    );
    let part = leaf(json!({"box": [100, 40, 10, 20]}));
    let (some, b) = lit(&mut r, &part, 1.0);
    assert!(
        (b[2] - b[0] - 30.0).abs() < 1.5 && (b[3] - b[1] - 36.0).abs() < 1.5,
        "{b:?}"
    );
    for (film, was) in [(&old, whole), (&all, filled), (&part, some)] {
        for k in [0.5, 2.0, 4.0] {
            let now = lit(&mut r, film, k).0;
            assert!((now / was - 1.0).abs() < 0.06, "{k} times: {now} was {was}");
        }
    }
}

#[test]
fn a_sprite_that_is_not_shown_is_said() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for (more, said) in [
        (json!({"shape": "circle"}), "`shape`"),
        (json!({"box": "all"}), "`box`"),
    ] {
        let doc = json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4}, "output": "o", "nodes": leaf(more)});
        r.render_rgba8(&Document::from_json(&doc.to_string()).unwrap(), 1.0)
            .unwrap();
        let d = r.diagnostics();
        assert!(d.iter().any(|d| d.node == "o" && d.message.contains(said)), "{d:?}");
    }
}
