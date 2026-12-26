//! A frame that does not fit in GPU memory is an error that names the layer
//! and its size, wherever in the frame memory runs out, and the renderer
//! draws the next frame that fits as if nothing had happened. (It used to
//! panic, in every command.)

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::{Class, Device};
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
            "params": {"anchor": [0, 0],
            "position": {"keys": [{"t": 0, "v": [-200, 0]}, {"t": 4, "v": [400, 0]}]}}});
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
    // (Its texture, or what it is drawn with.)
    let kinds = ["texture", "private buffer"];
    assert!(
        shortage.bytes > 0 && kinds.iter().any(|k| shortage.what.starts_with(k)),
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

/// A picture with eight frame-sized layers over it, each faded by what
/// `fade` gives for it, and a title whose own opacity fades.
fn faded(fade: impl Fn(usize) -> Value, title: Value, motion_blur: bool) -> Document {
    let mut n = json!({
        "paper": {"op": "gradient", "params": {}},
        "title": {"op": "path", "params": {"kind": "circle", "center": [300, 120], "radius": 60, "color": "#ffffff", "opacity": title}},
        "titled": {"op": "over", "inputs": {"fg": "title", "bg": "paper"}}
    });
    let mut below = "titled".to_string();
    for i in 0..8 {
        let id = |k: &str| format!("{k}{i}");
        n[id("hill")] = json!({"op": "path", "params": {"color": "#40a060",
            "d": format!("M -100 {} L 700 {} L 700 400 L -100 400 Z", 40 + 20 * i, 90 + 10 * i)}});
        n[id("move")] = json!({"op": "transform", "inputs": {"source": id("hill")},
            "params": {"anchor": [0, 0],
            "position": {"keys": [{"t": 0, "v": [-60, 0]}, {"t": 4, "v": [60 + i, 0]}]}}});
        n[id("soft")] = json!({"op": "blur", "inputs": {"source": id("move")}, "params": {"radius": 3}});
        // The three ways to fade a layer.
        match i % 3 {
            0 => {
                n[id("lay")] =
                    json!({"op": "over", "inputs": {"fg": id("soft"), "bg": below}, "params": {"opacity": fade(i)}})
            }
            1 => {
                n[id("lay")] = json!({"op": "blend", "inputs": {"fg": id("soft"), "bg": below}, "params": {"mode": "multiply", "opacity": fade(i)}})
            }
            _ => {
                n[id("dim")] =
                    json!({"op": "opacity", "inputs": {"source": id("soft")}, "params": {"opacity": fade(i)}});
                n[id("lay")] = json!({"op": "over", "inputs": {"fg": id("dim"), "bg": below}});
            }
        }
        below = id("lay");
    }
    doc(n, &below, motion_blur)
}

#[test]
fn layers_faded_out_take_no_memory() {
    let hidden = faded(|_| json!(0), json!(0), false);
    let shown = faded(|_| json!(1), json!(1), false);
    let bytes = |d: &Document, skip: bool| {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        r.set_skip_redundant(skip);
        let px = r.render_rgba8(d, 1.0).unwrap().0;
        (r.raster_bytes(), px)
    };
    let (none, px) = bytes(&hidden, true);
    let (all, reference) = bytes(&hidden, false);
    assert!(px == reference);
    assert_eq!(none, 0);
    assert!(all > 8 * 200 * 288 * 8, "{all}");
    assert_eq!(bytes(&shown, true).0, all);
}

/// Fading in and out, one after another, with and without motion blur:
/// every frame is as if nothing were skipped, whichever came before it.
#[test]
fn layers_fade_as_if_nothing_were_skipped() {
    let fade = |i: usize| {
        let at = i as f64 * 0.2;
        json!({"keys": [{"t": at, "v": 0}, {"t": at + 0.3, "v": 1}, {"t": at + 0.8, "v": 1}, {"t": at + 1.0, "v": 0}]})
    };
    let title = json!({"keys": [{"t": 0.5, "v": 0}, {"t": 0.6, "v": 1}, {"t": 1.5, "v": 1}, {"t": 1.6, "v": 0}]});
    for motion_blur in [false, true] {
        let d = faded(fade, title.clone(), motion_blur);
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        let mut reference = Renderer::new(Device::new().unwrap()).unwrap();
        reference.set_skip_redundant(false);
        // In order, then jumping about.
        let mut frames: Vec<u64> = (0..78).collect();
        frames.extend([60, 3, 17, 77, 0, 48, 12]);
        for f in frames {
            let t = f as f64 / 30.0;
            let a = r.render_rgba8(&d, t).unwrap().0;
            let b = reference.render_rgba8(&d, t).unwrap().0;
            let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            assert!(worst <= 1, "frame {f}: off by {worst} (motion blur {motion_blur})");
        }
    }
}

/// A fade that starts inside the shutter shows in the samples after it.
#[test]
fn a_fade_starting_inside_the_shutter_is_not_skipped() {
    // Ten moving layers laid straight over one another: drawn at every
    // sample of the shutter, each at its own opacity there.
    let mut n = json!({"paper": {"op": "solid", "params": {"color": "#101010"}}});
    let mut below = "paper".to_string();
    for i in 0..10 {
        let id = |k: &str| format!("{k}{i}");
        n[id("disc")] = json!({"op": "path", "params": {"kind": "circle", "center": [40 + 45 * i, 140], "radius": 60, "color": "#80c0ff"}});
        n[id("move")] = json!({"op": "transform", "inputs": {"source": id("disc")},
            "params": {"anchor": [0, 0],
            "position": {"keys": [{"t": 0, "v": [-60, 0]}, {"t": 4, "v": [500, 0]}]}}});
        n[id("lay")] = json!({"op": "over", "inputs": {"fg": id("move"), "bg": below},
            "params": {"opacity": {"keys": [{"t": 1.0, "v": 0}, {"t": 1.01, "v": 1}]}}});
        below = id("lay");
    }
    let d = doc(n, &below, true);
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut reference = Renderer::new(Device::new().unwrap()).unwrap();
    reference.set_skip_redundant(false);
    let mut lit = Vec::new();
    for f in [29u64, 30, 31] {
        let t = f as f64 / 30.0;
        let a = r.render_rgba8(&d, t).unwrap().0;
        let b = reference.render_rgba8(&d, t).unwrap().0;
        let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(worst <= 1, "frame {f}: off by {worst}");
        lit.push(b.chunks_exact(4).any(|p| p[2] > 40));
    }
    // The frame the fade starts in shows it: the case is the one meant.
    assert_eq!(lit, [false, true, true]);
}

/// A layer that moves too little to blur is drawn once, and what shows it as
/// it is may be read only after the layers that do blur are drawn: its texture
/// is not given to them. (It was, in every other frame: the frames that drew
/// it again gave its texture back too early, and those between kept it.)
#[test]
fn a_layer_shown_as_it_is_outlasts_the_blurred_ones() {
    let circle = |x: f64, y: f64, color: &str| json!({"op": "path", "params": {"kind": "circle", "radius": 60, "center": [x, y], "color": color}});
    // Textured shapes are drawn on their own; all of a size, so that each
    // could be drawn in another's texture.
    let grained = |x: f64, y: f64, color: &str| {
        let mut c = circle(x, y, color);
        c["params"]["texture"] = json!("grain");
        c["params"]["opacity"] = json!(0.6);
        c
    };
    // `marked` shows `spot` as it is until `mark` comes in.
    let mut n = json!({
        "paper": {"op": "solid", "params": {"color": "#f0e8d8"}},
        "spot": grained(110.0, 90.0, "#c04030"),
        "mark": grained(120.0, 100.0, "#3060c0"),
        "marked": {"op": "over", "inputs": {"fg": "mark", "bg": "spot"}, "timing": {"in": 3}},
        "ball": grained(90.0, 140.0, "#20a060")
    });
    let mut pile = vec!["marked".to_string()];
    for k in 0..10 {
        let (at, color) = (k as f64, format!("#{:02x}80a0", 20 * k));
        n[format!("disc_{k}")] = circle(200.0 + 6.0 * at, 150.0 + 4.0 * at, &color);
        pile.push(format!("disc_{k}"));
    }
    let moved = |of: &str, to: f64| {
        let slide = json!({"keys": [{"t": 0, "v": [0, 0]}, {"t": 4, "v": [to, 0.6 * to]}]});
        json!({"op": "transform", "inputs": {"source": of}, "params": {"anchor": [0, 0], "position": slide}})
    };
    n["fly"] = moved("ball", 1500.0);
    pile.push("fly".into());
    n["pile"] = json!({"op": "over", "inputs": pile});
    n["cam"] = moved("pile", 30.0);
    n["film"] = json!({"op": "over", "inputs": ["paper", "cam"]});
    let d = doc(n, "film", true);
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut reference = Renderer::new(Device::new().unwrap()).unwrap();
    reference.set_skip_redundant(false);
    for f in 10..18u64 {
        let t = f as f64 / 30.0;
        let a = r.render_rgba8(&d, t).unwrap().0;
        let b = reference.render_rgba8(&d, t).unwrap().0;
        let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(worst <= 1, "frame {f}: off by {worst}");
    }
}

/// A frame that other programs left no room for waits for them, as long as
/// it is told to.
#[test]
fn a_frame_waits_for_other_programs_to_free_memory() {
    use std::time::{Duration, Instant};
    let d = film(false);
    let mut r = renderer(&d);
    let want = r.render_rgba8(&d, 0.5).unwrap().0;
    r.release_gpu();
    let base = r.device().memory_live();
    let needs = {
        r.device().reset_peak();
        r.render_rgba8(&d, 0.5).unwrap();
        r.device().memory_peak() - base
    };
    r.release_gpu();
    // A GPU with room for four such frames, the rest of it taken.
    let total = base + 4 * needs;
    r.device().set_memory_limit(total);
    r.device().pretend_others(total - base - needs / 4);
    let t0 = Instant::now();
    let e = r.render_rgba8(&d, 0.5).unwrap_err();
    assert!(e.to_string().contains("other programs"), "{e}");
    assert!(t0.elapsed() < Duration::from_millis(500), "it wasn't told to wait");
    // They let go of it after half a second.
    r.set_memory_wait(Duration::from_secs(20));
    let device = r.device().clone();
    let freed = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        device.pretend_others(0);
    });
    let t0 = Instant::now();
    let (px, report) = r.render_rgba8(&d, 0.5).unwrap();
    freed.join().unwrap();
    assert!(px == want && report.retried);
    assert!((0.4..5.0).contains(&t0.elapsed().as_secs_f64()), "{:?}", t0.elapsed());
    // A frame too large for the GPU itself is not waited for.
    r.device().set_memory_limit(base + needs / 4);
    let t0 = Instant::now();
    assert!(r.render_rgba8(&d, 2.5).is_err());
    assert!(t0.elapsed() < Duration::from_secs(1), "{:?}", t0.elapsed());
}

/// A scene that doesn't fit when it is drawn in one go is drawn layer by layer
/// by whoever draws the film alone, from there on; one of several leaves it to
/// the others.
#[test]
fn a_scene_with_no_room_in_one_go_is_drawn_layer_by_layer() {
    // (No other GPU draws one in one go, unless it is told to.)
    if Device::new().unwrap().traits().class == Class::Small {
        return;
    }
    let mut n = json!({"bg": {"op": "solid", "params": {"color": "#182028"}}});
    let mut under = "bg".to_string();
    for i in 0..24 {
        // (Nobody knows where a shader draws.)
        let code = format!(
            "float4 shade(float2 pos, float px) {{ float2 p = pos / 288.0 - float2({:.3}, 0.5); \
             float a = 0.5 * exp(-90.0 * dot(p, p)); return float4(a, a * 0.7, 0, a); }}",
            i as f64 / 14.0
        );
        n[format!("glow{i}")] = json!({"op": "shader", "params": {"code": code}});
        n[format!("p{i}")] = json!({"op": "path", "params": {"color": "#c04030",
            "d": format!("M {} 40 l 90 {} l -40 170 Z", 20 * i, 20 + i)}});
        // (And as many paths as a film has that is drawn in one go.)
        let dots = (0..5).map(|k| (format!("dot{i}_{k}"), k));
        for (dot, k) in dots.clone() {
            n[dot] = json!({"op": "path", "params": {"color": "#e0c080",
                "d": format!("M {} {} l 9 0 l 0 9 Z", 24 * i, 30 + 40 * k)}});
        }
        let tops = [format!("glow{i}"), format!("p{i}")].into_iter();
        for top in tops.chain(dots.map(|(dot, _)| dot)) {
            n[format!("{top}_over")] = json!({"op": "over", "inputs": {"fg": top, "bg": under}});
            under = format!("{top}_over");
        }
    }
    let pan = json!({"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 2, "v": [600, 0]}]});
    n["cam"] = json!({"op": "transform", "inputs": {"source": under}, "params": {"position": pan}});
    let d = doc(n, "cam", true);
    let mut r = renderer(&d);
    let most = |r: &mut Renderer, t: f64| {
        r.release_gpu();
        let base = r.device().memory_live();
        r.device().reset_peak();
        let (px, report) = r.render_rgba8(&d, t).unwrap();
        (r.device().memory_peak() - base, px, report)
    };
    let (in_one_go, _, report) = most(&mut r, 0.5);
    assert!(!report.by_layer);
    r.set_whole(true);
    let (by_layer, want, _) = most(&mut r, 0.5);
    r.set_whole(false);
    assert!(
        by_layer * 3 < in_one_go * 2,
        "{by_layer} bytes by layer, {in_one_go} in one go"
    );
    r.release_gpu();
    let base = r.device().memory_live();
    r.device().set_memory_limit(base + (by_layer + in_one_go) / 2);
    r.set_alone(false);
    let e = r.render_rgba8(&d, 0.5).unwrap_err();
    assert!(e.is_out_of_memory(), "{e}");
    r.set_alone(true);
    let (px, report) = r.render_rgba8(&d, 0.5).unwrap();
    assert!(report.by_layer && report.retried);
    assert!(px == want);
    // The next ones are, too, without another try.
    let (_, report) = r.render_rgba8(&d, 0.55).unwrap();
    assert!(report.by_layer && !report.retried);
    // Another film starts anew.
    r.release_document();
    r.device().set_memory_limit(0);
    assert!(!r.render_rgba8(&d, 0.5).unwrap().1.by_layer);
}

/// `figures` figures of four large overlapping parts each, each figure
/// softened, all of them under a camera panning fast (as a crowd that a
/// camera moves past): every part moves, and what composites a figure's
/// parts holds still.
fn crowd(figures: usize, motion_blur: bool) -> Document {
    let mut n = json!({"bg": {"op": "solid", "params": {"color": "#182028"}}});
    let mut under = "bg".to_string();
    for f in 0..figures {
        let (x, y) = ((37 * f) as f64 % 300.0 - 60.0, (23 * f) as f64 % 150.0 - 40.0);
        let mut below = String::new();
        for k in 0..4 {
            let part = format!("f{f}p{k}");
            n[&part] = json!({"op": "path", "params": {
                "d": format!("M {} {} l 300 {} l -40 170 l -250 -12 Z", x + 9.0 * k as f64, y + 7.0 * k as f64, 20 + 3 * k),
                "color": format!("#{:02x}{:02x}{:02x}", (40 + 9 * f) % 256, (90 + 37 * k) % 256, 200usize.wrapping_sub(5 * f) % 256)}});
            below = match k {
                0 => part,
                _ => {
                    n[format!("f{f}o{k}")] = json!({"op": "over", "inputs": {"fg": part, "bg": below}});
                    format!("f{f}o{k}")
                }
            };
        }
        n[format!("f{f}soft")] = json!({"op": "blur", "inputs": {"source": below}, "params": {"radius": 1}});
        n[format!("f{f}in")] = json!({"op": "over", "inputs": {"fg": format!("f{f}soft"), "bg": under}});
        under = format!("f{f}in");
    }
    n["cam"] = json!({"op": "transform", "inputs": {"source": under}, "params": {"anchor": [0, 0],
        "position": {"keys": [{"t": 0, "v": [0, 0]}, {"t": 2, "v": [-400, -150]}]}}});
    let mut format = json!({"width": W, "height": H, "fps": 30, "duration": 2});
    if motion_blur {
        format["motion_blur"] = json!({"samples": 8, "shutter": 0.5});
    }
    Document::from_json(&json!({"version": 1, "format": format, "output": "cam", "nodes": n}).to_string()).unwrap()
}

/// GPU memory a frame of `d` at `t` needs, on its own.
fn needs(r: &mut Renderer, d: &Document, t: f64) -> (u64, Vec<u8>, ultrafast_render::FrameReport) {
    r.render_rgba8(d, t).unwrap();
    r.release_gpu();
    let base = r.device().memory_live();
    r.device().reset_peak();
    let (px, report) = r.render_rgba8(d, t).unwrap();
    (r.device().memory_peak() - base, px, report)
}

/// Motion blur over a crowd under a moving camera takes about the memory the
/// frame takes without it, however many layers move (it used to keep an
/// average of every moving part until the frame was done: hundreds of
/// frame-sized textures for a camera over a crowd, more than any GPU holds at
/// 4K), and it blurs them as sampling everything would.
#[test]
fn motion_blur_holds_little_however_many_layers_move() {
    let t = 1.0;
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.set_frugal();
    let (sharp, ..) = needs(&mut r, &crowd(24, false), t);
    let d = crowd(24, true);
    let (blurred, px, report) = needs(&mut r, &d, t);
    // Each part as it was: an average of each held to the end.
    let mut old = Renderer::new(Device::new().unwrap()).unwrap();
    old.set_frugal();
    old.set_motion_blur_hold(usize::MAX);
    let (each, _, kept) = needs(&mut old, &d, t);
    eprintln!(
        "sharp {} KiB, blurred {} KiB (held {}), each part averaged {} KiB (held {})",
        sharp >> 10,
        blurred >> 10,
        report.mb_held,
        each >> 10,
        kept.mb_held
    );
    assert!(
        kept.mb_held >= 96,
        "the crowd is meant to hold an average of every part: {}",
        kept.mb_held
    );
    assert!(each > 4 * sharp, "each part averaged {each}, sharp {sharp}");
    assert_eq!(report.mb_samples, 8);
    assert!(report.mb_held <= 16, "{}", report.mb_held);
    // (Blurred layers cover more of the frame, and the output is averaged.)
    assert!(2 * blurred <= 3 * sharp, "blurred {blurred}, sharp {sharp}");
    // So with no textures kept between frames (the least an export keeps):
    // what a frame lets go of, it uses again before the GPU is done with it.
    let mut least = Renderer::new(Device::new().unwrap()).unwrap();
    least.set_slot_budget(0);
    let (sharp, ..) = needs(&mut least, &crowd(24, false), t);
    let (blurred, ..) = needs(&mut least, &d, t);
    eprintln!(
        "keeping nothing: sharp {} KiB, blurred {} KiB",
        sharp >> 10,
        blurred >> 10
    );
    assert!(
        2 * blurred <= 3 * sharp,
        "keeping nothing: blurred {blurred}, sharp {sharp}"
    );
    // As sampling every layer blurs it.
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    let want = full.render_rgba8(&d, t).unwrap().0;
    let worst = px.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(worst <= 1, "differs from sampling everything by {worst}");
}

/// `n` large turning layers laid at once (one kernel reads them all): a
/// frame needs all of them together, however soon each is given back.
fn at_once(n: usize) -> Document {
    let mut nodes = json!({"bg": {"op": "solid", "params": {"color": "#182028"}}});
    let mut all = vec![json!("bg")];
    for i in 0..n {
        nodes[format!("p{i}")] = json!({"op": "path", "params": {
            "d": "M -100 -100 L 620 -60 L 600 400 L -80 380 Z",
            "color": format!("#{:02x}6040", 40 + 15 * i)}});
        nodes[format!("t{i}")] = json!({"op": "transform", "inputs": {"source": format!("p{i}")},
            "params": {"anchor": [256, 144], "position": [256, 144], "rotation": {"expr": format!("t * {}", 5 + i)}}});
        all.push(json!(format!("t{i}")));
    }
    nodes["out"] = json!({"op": "over", "inputs": all});
    doc(nodes, "out", false)
}

/// A frame that had taken more of the GPU than other programs hold when it
/// ran out is not waited for: their letting go would not make room for it.
#[test]
fn a_frame_larger_than_what_others_hold_does_not_wait() {
    use std::time::{Duration, Instant};
    // (Layers it can let go of on the way would make room for it.)
    let d = at_once(12);
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.set_frugal();
    let (needs, ..) = needs(&mut r, &d, 1.0);
    r.release_gpu();
    let base = r.device().memory_live();
    // Others hold a tenth of what the frame needs, more than a twentieth of
    // the GPU.
    let total = base + needs;
    let others = (needs / 10).max(total / 19);
    r.device().set_memory_limit(total);
    r.device().pretend_others(others);
    // Waiting would take all of it: the others never let go. Not waiting
    // takes the frame's own tries, 3.2 s on CI's CPU driver beside other
    // tests.
    let wait = Duration::from_secs(60);
    r.set_memory_wait(wait);
    let t0 = Instant::now();
    let e = r.render_rgba8(&d, 1.0).unwrap_err();
    let RenderError::OutOfMemory { shortage, .. } = &e else {
        panic!("{e:?}");
    };
    assert!(shortage.memory.used > base + others, "{shortage:?}");
    assert!(t0.elapsed() < wait / 3, "{:?}", t0.elapsed());
}

/// Soft-edged paths that hold still keep only textures the size of what they
/// cover: a still layer kept a slot of its own, the size of the frame, which
/// vector layers and blurs never draw into (two for each soft path, seen or
/// not: a third of a GiB for three at 4K).
#[test]
fn still_soft_paths_hold_only_what_they_cover() {
    let frame = W as u64 * H as u64 * 8;
    let held = |n: usize| {
        let mut nodes = json!({"bg": {"op": "gradient", "params": {}}});
        let mut layers = vec![json!("bg")];
        for i in 0..n {
            // (Some of them off the frame.)
            let (x, y) = (-40.0 + 53.0 * i as f64, 20.0 + 23.0 * (i % 5) as f64);
            nodes[format!("c{i}")] = json!({"op": "path", "params": {"kind": "circle", "center": [0, 0],
                "radius": 12, "color": "#d04050", "position": [x, y], "anchor": [0, 0], "feather": 4}});
            layers.push(json!(format!("c{i}")));
        }
        nodes["out"] = json!({"op": "over", "inputs": layers});
        let d = doc(nodes, "out", false);
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        for t in [1.0, 1.1] {
            r.render_rgba8(&d, t).unwrap();
        }
        r.memory_by_layer().iter().map(|(_, b)| b).sum::<u64>()
    };
    let (one, many) = (held(1), held(12));
    // (Each a small texture or two; the frame's layers, an `over` of 13 in
    // two kernels, a slot more.)
    let each = many.saturating_sub(one) / 11;
    assert!(
        each < frame / 4,
        "{one} and {many} bytes, {each} a path: a frame is {frame}"
    );
}

/// A camera moving fast past a crowd of large parts: a frame gives each
/// part's texture back once what reads it has run, so a figure more costs
/// little more than its outlines (each held every texture to its end, about
/// three frames' worth a figure here: a camera close on a crowd took more
/// than a GPU has at 4K).
#[test]
fn a_frame_needs_little_more_for_more_large_layers() {
    let of = |figures: usize| {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        r.set_frugal();
        needs(&mut r, &crowd(figures, false), 1.0).0
    };
    let (some, many) = (of(24), of(96));
    let frame = W as u64 * H as u64 * 8;
    let each = many.saturating_sub(some) / 72;
    eprintln!(
        "24 figures {} KiB, 96 figures {} KiB: {} KiB a figure",
        some >> 10,
        many >> 10,
        each >> 10
    );
    assert!(each < frame / 2, "{each} bytes a figure: a frame is {frame}");
}

/// Large parts that hold still under a camera that moves over them (a wide
/// blur keeps it off them).
fn still_parts() -> Document {
    let mut n = json!({"bg": {"op": "solid", "params": {"color": "#182028"}}});
    let mut under = "bg".to_string();
    for f in 0..24 {
        let (x, y) = ((37 * f) as f64 % 300.0 - 60.0, (23 * f) as f64 % 150.0 - 40.0);
        n[format!("f{f}")] = json!({"op": "path", "params": {
            "d": format!("M {x} {y} l 300 20 l -40 170 l -250 -12 Z"),
            "color": format!("#{:02x}{:02x}{:02x}", (40 + 9 * f) % 256, (90 + 31 * f) % 256, 200usize.wrapping_sub(5 * f) % 256)}});
        n[format!("f{f}soft")] = json!({"op": "blur", "inputs": {"source": format!("f{f}")}, "params": {"radius": 6}});
        n[format!("f{f}in")] = json!({"op": "over", "inputs": {"fg": format!("f{f}soft"), "bg": under}});
        under = format!("f{f}in");
    }
    n["cam"] = json!({"op": "transform", "inputs": {"source": under}, "params": {"anchor": [0, 0],
        "position": {"keys": [{"t": 0, "v": [0, 0]}, {"t": 2, "v": [-200, -80]}]}}});
    doc(n, "cam", false)
}

/// Large parts that hold still are kept from frame to frame while there is
/// room, given back as soon as nothing more reads them when there is none, and
/// drawn the same either way.
#[test]
fn still_layers_are_kept_while_there_is_room() {
    let d = still_parts();
    let run = |frugal: bool| {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        if frugal {
            r.set_frugal();
        }
        let mut pictures = Vec::new();
        let mut most = 0;
        for t in [0.5, 0.55, 0.6, 1.2] {
            r.device().reset_peak();
            let base = r.device().memory_live();
            pictures.push(r.render_rgba8(&d, t).unwrap().0);
            most = most.max(r.device().memory_peak().saturating_sub(base));
        }
        (pictures, r.raster_bytes(), most)
    };
    let (kept, kept_held, _) = run(false);
    let (given, given_held, _) = run(true);
    eprintln!(
        "held between frames: {} KiB with room, {} KiB without",
        kept_held >> 10,
        given_held >> 10
    );
    assert!(
        given_held * 4 < kept_held,
        "held {given_held} bytes without room, {kept_held} with"
    );
    for (k, (a, b)) in kept.iter().zip(&given).enumerate() {
        let worst = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert_eq!(worst, 0, "frame {k} differs by {worst}");
    }
}

/// Less of it is kept while the GPU is nearly full, whoever fills it, so that it
/// doesn't run out for what may only make the next frame faster; and all of it
/// again once there is room.
#[test]
fn still_layers_go_as_the_gpu_fills_up() {
    let d = still_parts();
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // (What is drawn side by side in memory of its own would let go of that
    // first, and it would do.)
    r.set_apart(0);
    let kept = |r: &mut Renderer, from: usize| {
        let pictures: Vec<_> = (from..from + 3)
            .map(|k| r.render_rgba8(&d, 0.5 + k as f64 / 30.0).unwrap().0)
            .collect();
        (r.raster_bytes(), pictures)
    };
    let (all, _) = kept(&mut r, 0);
    // A sixteenth of the GPU is meant to stay free, and lacks half of that. (Their
    // blurs are kept as well, so these alone need not make up for all of it.)
    let total = 64 * all;
    r.device().set_memory_limit(total);
    let used = r.device().memory_state().used;
    r.device().pretend_others(total - total / 16 + all / 2 - used);
    let (few, full) = kept(&mut r, 3);
    eprintln!("{} KiB kept, {} KiB as it fills up", all >> 10, few >> 10);
    assert!(few <= all / 4 * 3, "{few} bytes of {all}");
    r.device().pretend_others(0);
    let (again, _) = kept(&mut r, 6);
    assert_eq!(again, all);
    let mut other = Renderer::new(Device::new().unwrap()).unwrap();
    assert!(full == kept(&mut other, 3).1, "another picture");
}
