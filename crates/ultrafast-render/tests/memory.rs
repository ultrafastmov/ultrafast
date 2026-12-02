//! A frame that does not fit in GPU memory is an error that names the layer
//! and its size, wherever in the frame memory runs out, and the renderer
//! draws the next frame that fits as if nothing had happened. (It used to
//! panic, in every command.)

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::{RenderError, Renderer};

const W: u32 = 512;
const H: u32 = 288;

fn doc(nodes: Value, output: &str, motion_blur: bool) -> Document {
    let mut format = json!({"width": W, "height": H, "fps": 30, "duration": 4});
    if motion_blur {
        format["motion_blur"] = json!({"samples": 6, "shutter": 0.5});
    }
    Document::from_json(&json!({"version": 1, "format": format, "output": output, "nodes": nodes}).to_string()).unwrap()
}

/// Two shots, each a moving shape over a ground, blurred and graded: fused
/// groups, vector layers, blurs, and averages under motion blur.
fn film(motion_blur: bool) -> Document {
    let mut n = json!({});
    for (shot, from, color) in [("a", 0.0, "#c04030"), ("b", 2.0, "#3060c0")] {
        n[format!("{shot}_ground")] = json!({"op": "gradient", "params": {}});
        n[format!("{shot}_disc")] =
            json!({"op": "path", "params": {"kind": "circle", "center": [150, 140], "radius": 90, "color": color}});
        n[format!("{shot}_move")] = json!({"op": "transform", "inputs": {"source": format!("{shot}_disc")},
            "params": {"x": {"keys": [{"t": 0, "v": -200}, {"t": 4, "v": 400}]}}});
        n[format!("{shot}_soft")] =
            json!({"op": "blur", "inputs": {"source": format!("{shot}_move")}, "params": {"radius": 9}});
        n[format!("{shot}_lay")] =
            json!({"op": "over", "inputs": {"fg": format!("{shot}_soft"), "bg": format!("{shot}_ground")}});
        n[format!("{shot}_wave")] =
            json!({"op": "wave", "inputs": {"source": format!("{shot}_lay")}, "params": {"amplitude": 6}});
        n[format!("{shot}_shot")] = json!({"op": "blur", "inputs": {"source": format!("{shot}_wave")}, "params": {"radius": 2},
            "timing": {"in": from, "out": from + 2.0}});
    }
    n["cut"] = json!({"op": "over", "inputs": {"fg": "b_shot", "bg": "a_shot"}, "timing": {"in": 2.0}});
    n["film"] = json!({"op": "adjust", "inputs": {"source": "cut"}, "params": {"contrast": 1.1}});
    doc(n, "film", motion_blur)
}

/// A renderer with every kernel `d` uses compiled (a blur is drawn another
/// way, a level off in places, while the kernel reading it compiles) and
/// nothing else of it on the GPU.
fn renderer(d: &Document) -> Renderer {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for t in [0.5, 2.5] {
        r.render_rgba8(d, t).unwrap();
    }
    r.release_gpu();
    r
}

#[test]
fn a_frame_that_does_not_fit_names_its_layer() {
    let d = film(false);
    let mut r = renderer(&d);
    let want = r.render_rgba8(&d, 0.5).unwrap().0;
    r.release_gpu();
    let base = r.device().memory_live();
    // Room for the frame's read-back texture and little else.
    r.device().set_memory_limit(base + 2 * (W * H * 4) as u64);
    let e = r.render_rgba8(&d, 0.5).unwrap_err();
    assert!(e.is_out_of_memory(), "{e}");
    let RenderError::OutOfMemory { what, t, shortage } = &e else {
        panic!("{e:?}");
    };
    assert!(what.contains("`a_"), "a layer of the first shot: {what}");
    assert_eq!(*t, 0.5);
    assert!(
        shortage.bytes > 0 && shortage.what.starts_with("texture"),
        "{shortage:?}"
    );
    let said = e.to_string();
    assert!(
        said.contains("out of GPU memory at t=0.500") && said.contains(" needs "),
        "{said}"
    );
    // With room again, the same frame.
    r.device().set_memory_limit(0);
    let (px, report) = r.render_rgba8(&d, 0.5).unwrap();
    assert!(px == want, "the frame after a failed one differs");
    assert!(!report.retried);
}

/// Wherever in a frame memory runs out, the frame is either right or an
/// out-of-memory error, and the frame after it is right.
#[test]
fn memory_running_out_anywhere_never_spoils_a_frame() {
    for motion_blur in [false, true] {
        let d = film(motion_blur);
        let mut r = renderer(&d);
        // What a frame needs, not what may be kept for later ones.
        r.set_slot_budget(0);
        let times = [0.5, 2.5];
        let want: Vec<Vec<u8>> = times.iter().map(|&t| r.render_rgba8(&d, t).unwrap().0).collect();
        r.release_gpu();
        let base = r.device().memory_live();
        r.device().reset_peak();
        r.render_rgba8(&d, times[0]).unwrap();
        let needs = r.device().memory_peak() - base;
        let (mut failed, mut fit) = (0, 0);
        for step in 0..24u64 {
            r.release_gpu();
            r.device().set_memory_limit(base + needs * (step + 1) / 20);
            for (t, want) in times.iter().zip(&want) {
                match r.render_rgba8(&d, *t) {
                    Ok((px, _)) => {
                        assert!(
                            px == *want,
                            "t={t} with {step}/20 of the memory (motion blur {motion_blur})"
                        );
                        fit += 1;
                    }
                    Err(e) => {
                        assert!(e.is_out_of_memory(), "{e}");
                        failed += 1;
                    }
                }
            }
            r.device().set_memory_limit(0);
            for (t, want) in times.iter().zip(&want) {
                let px = r.render_rgba8(&d, *t).unwrap().0;
                assert!(
                    px == *want,
                    "t={t} after {step}/20 of the memory (motion blur {motion_blur})"
                );
            }
        }
        assert!(
            failed > 8 && fit > 4,
            "{failed} failed, {fit} fit: the limits miss the interesting range"
        );
    }
}

/// What earlier frames left behind is let go before a frame is given up.
#[test]
fn kept_textures_make_room_for_a_frame() {
    // Four shots that hold still, so each keeps its own frames' worth of
    // layers.
    let mut n = json!({"paper": {"op": "solid", "params": {"color": "#202020"}}});
    let mut below = "paper".to_string();
    for shot in 0..4 {
        let id = |k: &str| format!("s{shot}_{k}");
        n[id("ground")] = json!({"op": "gradient", "params": {}});
        n[id("soft")] = json!({"op": "blur", "inputs": {"source": id("ground")}, "params": {"radius": 2 + shot}});
        n[id("grade")] =
            json!({"op": "adjust", "inputs": {"source": id("soft")}, "params": {"contrast": 1.0 + shot as f64 / 10.0}});
        n[id("shot")] = json!({"op": "blur", "inputs": {"source": id("grade")}, "params": {"radius": 1}});
        n[id("cut")] = json!({"op": "over", "inputs": {"fg": id("shot"), "bg": below},
            "timing": {"in": shot as f64, "out": shot as f64 + 1.0}});
        below = id("cut");
    }
    let d = doc(n, &below, false);
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for t in [0.5, 1.5, 2.5, 3.5] {
        r.render_rgba8(&d, t).unwrap();
    }
    r.release_gpu();
    let base = r.device().memory_live();
    r.device().reset_peak();
    let want = r.render_rgba8(&d, 3.5).unwrap().0;
    let needs = r.device().memory_peak() - base;
    r.release_gpu();
    for t in [0.5, 1.5, 2.5] {
        r.render_rgba8(&d, t).unwrap();
    }
    let held = r.device().memory_live();
    assert!(held > base + needs, "the other shots hold {} of {needs}", held - base);
    // Room for this frame alone.
    r.device().set_memory_limit(base + needs);
    let (px, report) = r.render_rgba8(&d, 3.5).unwrap();
    assert!(px == want);
    assert!(report.retried, "the frame was meant to run out of memory at first");
}
