//! Motion blur samples only what moves, and looks the same as sampling
//! everything.

ultrafast_test_cache::own!();

use serde_json::json;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

fn doc() -> Document {
    Document::from_json(
        r##"{"version":1,"format":{"width":160,"height":90,"fps":30,"duration":2,"motion_blur":{"samples":8,"shutter":0.5}},
        "output":"graded","nodes":{
          "bg":{"op":"solid","params":{"color":"#202028"}},
          "ball":{"op":"shape","params":{"kind":"ellipse","size":[20,20],"color":"#a04030",
             "center":{"keys":[{"t":0,"v":[20,45]},{"t":0.25,"v":[140,45]},{"t":2,"v":[140,45]}]}}},
          "label":{"op":"shape","params":{"kind":"rect","center":[80,15],"size":[60,10],"color":"#ffffff"}},
          "a":{"op":"over","inputs":{"fg":"ball","bg":"bg"}},
          "b":{"op":"over","inputs":{"fg":"label","bg":"a"}},
          "glow":{"op":"blur","params":{"radius":4},"inputs":{"source":"b"}},
          "lit":{"op":"blend","params":{"mode":"add","opacity":0.3},"inputs":{"fg":"glow","bg":"b"}},
          "graded":{"op":"adjust","params":{"exposure":0.0,"contrast":1.1},"inputs":{"source":"lit"}}}}"##,
    )
    .unwrap()
}

#[test]
fn samples_only_moving_layers_and_matches_full_sampling() {
    let d = doc();
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.125, 1.5] {
        let (a, ra) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (*x as i32 - *y as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 3, "t={t}: differs by {worst}");
        if t < 1.0 {
            // The ball moves: sampled, but the glow and grade run once.
            assert_eq!(ra.mb_samples, 8);
            assert!(ra.mb_split < fast.plan().unwrap().groups.len() - 1, "{}", ra.mb_split);
        } else {
            // Nothing moves: one render.
            assert_eq!(ra.mb_samples, 1);
        }
    }
    // The ball is blurred along its path: soft well past its edge.
    let (px, _) = fast.render_rgba8(&d, 0.125).unwrap();
    let (bg, _) = fast.render_rgba8(&d, 1.5).unwrap();
    let red = |p: &[u8], x: usize| p[(45 * 160 + x) * 4] as i32;
    assert!(
        red(&px, 80) > red(&px, 93) && red(&px, 93) > red(&bg, 60) + 10,
        "{} {}",
        red(&px, 80),
        red(&px, 93)
    );
}

/// Up to the split, groups that read nothing moving render once a frame
/// (before the samples), and what they make outlasts the samples even where
/// a sampled group writes their slot in between: the same image as sampling
/// everything. Here the still backdrop takes over the moving box's slot
/// (freed once the box's blur chain has read it), and the sampled
/// composite reads the backdrop.
#[test]
fn still_groups_render_once_and_match_full_sampling() {
    // The still layers fade later on: not static, so they share slots.
    let fade = json!({"keys": [{"t": 0, "v": [1]}, {"t": 1, "v": [1]}, {"t": 2, "v": [0.5]}]});
    let path = |a: [i32; 2], b: [i32; 2]| json!({"keys": [{"t": 0, "v": a}, {"t": 0.5, "v": b}, {"t": 2, "v": b}]});
    let mut nodes = json!({
        "bg": {"op": "gradient", "params": {"kind": "linear", "a": "#203040", "b": "#402030", "start": [0, 0], "end": [160, 90]}},
        "p1": {"op": "shape", "params": {"kind": "rect", "center": [40, 30], "size": [50, 30], "color": "#3070c0", "opacity": fade}},
        "s1": {"op": "over", "inputs": {"fg": "p1", "bg": "bg"}},
        "p2": {"op": "shape", "params": {"kind": "ellipse", "center": [120, 60], "size": [40, 40], "color": "#c09030", "opacity": fade}},
        "s2": {"op": "blend", "params": {"mode": "screen"}, "inputs": {"fg": "p2", "bg": "s1"}},
        "edge": {"op": "blur", "params": {"radius": 4}, "inputs": {"source": "s2"}},
        "ball": {"op": "shape", "params": {"kind": "ellipse", "size": [16, 16], "color": "#e04030", "center": path([10, 45], [150, 45])}},
        "c1": {"op": "over", "inputs": {"fg": "ball", "bg": "s2"}},
        "box": {"op": "shape", "params": {"kind": "rect", "size": [12, 12], "color": "#40e080", "center": path([80, 5], [80, 85])}},
        "c3": {"op": "over", "inputs": {"fg": "h11", "bg": "c1"}},
        "c4": {"op": "blend", "params": {"mode": "add", "opacity": 0.5}, "inputs": {"fg": "edge", "bg": "c3"}}
    });
    for i in 1..12 {
        let source = if i == 1 {
            "box".to_string()
        } else {
            format!("h{}", i - 1)
        };
        nodes[format!("h{i}")] = json!({"op": "blur", "params": {"radius": 1 + i % 3}, "inputs": {"source": source}});
    }
    let d = Document::from_json(
        &json!({"version": 1, "output": "c4", "nodes": nodes,
            "format": {"width": 160, "height": 90, "fps": 30, "duration": 2, "motion_blur": {"samples": 4, "shutter": 0.5}}})
        .to_string(),
    )
    .unwrap();
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.1, 0.25, 0.4] {
        let (a, ra) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        let apart = |(x, y): (&u8, &u8)| (*x as i32 - *y as i32).abs();
        let worst = a.iter().zip(&b).map(apart).max().unwrap();
        // (A pixel or two on the moving box's blurred edge comes out 2 levels
        // apart, with 16-bit sums as with 32-bit ones, at other moments: what
        // stands still is drawn once here, averaged over the samples there.)
        let over = a.iter().zip(&b).filter(|p| apart(*p) > 1).count();
        assert!(
            worst <= 2 && over <= 2,
            "t={t}: differs by {worst}, {over} values by more than 1"
        );
        assert_eq!(ra.mb_samples, 4);
        assert!(ra.mb_once > 0, "t={t}: nothing ran once");
    }
}

/// Each moving layer is blurred on its own: what lies between two moving
/// layers (a haze over the first, under the second) renders once a frame,
/// on the first layer's average, and the second is sampled over it.
#[test]
fn layers_between_moving_layers_render_once() {
    let d = Document::from_json(
        r##"{"version":1,"format":{"width":160,"height":90,"fps":30,"duration":2,"motion_blur":{"samples":4,"shutter":0.5}},
        "output":"top","nodes":{
          "bg":{"op":"solid","params":{"color":"#202028"}},
          "ball":{"op":"shape","params":{"kind":"ellipse","size":[16,16],"color":"#e04030",
             "center":{"keys":[{"t":0,"v":[10,30]},{"t":0.5,"v":[150,30]},{"t":2,"v":[150,30]}]}}},
          "a":{"op":"over","inputs":{"fg":"ball","bg":"bg"}},
          "haze":{"op":"blur","params":{"radius":6},"inputs":{"source":"a"}},
          "bar":{"op":"shape","params":{"kind":"rect","size":[30,6],"color":"#40e080",
             "center":{"keys":[{"t":0,"v":[150,75]},{"t":0.5,"v":[10,75]},{"t":2,"v":[10,75]}]}}},
          "top":{"op":"over","inputs":{"fg":"bar","bg":"haze"}}}}"##,
    )
    .unwrap();
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.1, 0.25, 0.4] {
        let (a, ra) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (*x as i32 - *y as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 1, "t={t}: differs by {worst}");
        assert_eq!(ra.mb_samples, 4);
        assert!(ra.mb_once >= 1, "t={t}: the haze was sampled");
    }
}

/// However many samples a film asks for, a frame takes so many at most: the
/// few thousand million that fit in the number filled the memory.
#[test]
fn a_frame_takes_only_so_many_samples() {
    use ultrafast_graph::MotionBlur;
    let blur = |samples: u32, max_samples: Option<u32>| MotionBlur {
        samples,
        shutter: 0.5,
        max_samples,
    };
    for px in [0.0, 10.0, 1e6, f64::INFINITY, f64::NAN] {
        assert_eq!(blur(u32::MAX, None).samples_for(px), MotionBlur::MOST);
        assert!(blur(4, Some(u32::MAX)).samples_for(px) <= MotionBlur::MOST);
        assert_eq!(blur(128, None).samples_for(px), 128);
    }
    assert_eq!(blur(4, Some(u32::MAX)).samples_for(1e9), MotionBlur::MOST);
}

/// With `max_samples`, fast motion takes more samples: a bar whipping
/// 100 px across the shutter blurs into an even streak instead of eight
/// separate copies, slow motion keeps the base count, and a small layer
/// growing fast is measured on its own bounds, not the whole frame's.
#[test]
fn fast_motion_takes_more_samples() {
    let doc = |adaptive: bool| {
        let mb = if adaptive {
            json!({"samples": 8, "shutter": 0.5, "max_samples": 64})
        } else {
            json!({"samples": 8, "shutter": 0.5})
        };
        let bar = |h: i32| json!({"op": "path", "params": {"d": format!("M -3 -{h} L 3 -{h} L 3 {h} L -3 {h} Z"), "color": "#ffffff"}});
        Document::from_json(
            &json!({"version": 1, "output": "top",
                "format": {"width": 320, "height": 90, "fps": 30, "duration": 3, "motion_blur": mb},
                "nodes": {
                    "bg": {"op": "solid", "params": {"color": "#000000"}},
                    "bar": bar(20),
                    // 6000 px/s until 0.6 s (100 px over the shutter), then held off the frame.
                    "whip": {"op": "transform", "params": {"anchor": [0, 0], "position": {"keys": [
                        {"t": 0, "v": [-1640, 40], "ease": "linear"}, {"t": 0.6, "v": [1960, 40]}]}},
                        "inputs": {"source": "bar"}},
                    "slow_bar": bar(6),
                    // 600 px/s throughout: 10 px over the shutter.
                    "slow": {"op": "transform", "params": {"anchor": [0, 0], "position": {"keys": [
                        {"t": 0, "v": [-1340, 76], "ease": "linear"}, {"t": 3, "v": [460, 76]}]}},
                        "inputs": {"source": "slow_bar"}},
                    "dot": {"op": "path", "params": {"d": "M -5 -5 L 5 -5 L 5 5 L -5 5 Z", "color": "#ff0000"}},
                    // Grows twentyfold in a tenth of a second about its centre.
                    "grow": {"op": "transform", "params": {"anchor": [0, 0], "position": [280, 12], "scale": {"keys": [
                        {"t": 0, "v": [0.1]}, {"t": 1.5, "v": [0.1], "ease": "linear"}, {"t": 1.6, "v": [2.0]}]}},
                        "inputs": {"source": "dot"}},
                    // A plate (not vector) growing the same way: measured on what it moves.
                    "fill": {"op": "solid", "params": {"color": "#00ff00"}},
                    "plate": {"op": "crop", "params": {"rect": [-5, -5, 10, 10]}, "inputs": {"source": "fill"}},
                    "grow_plate": {"op": "transform", "params": {"anchor": [0, 0], "position": [40, 12], "scale": {"keys": [
                        {"t": 0, "v": [0.1]}, {"t": 1.5, "v": [0.1], "ease": "linear"}, {"t": 1.6, "v": [2.0]}]}},
                        "inputs": {"source": "plate"}},
                    "a": {"op": "over", "inputs": {"fg": "whip", "bg": "bg"}},
                    "b": {"op": "over", "inputs": {"fg": "slow", "bg": "a"}},
                    "c": {"op": "over", "inputs": {"fg": "grow_plate", "bg": "b"}},
                    "top": {"op": "over", "inputs": {"fg": "grow", "bg": "c"}}}})
            .to_string(),
        )
        .unwrap()
    };
    let streak = |px: &[u8]| (115..=205).map(|x| px[(40 * 320 + x) * 4] as i32).collect::<Vec<_>>();
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let d = doc(true);
    let (px, rep) = r.render_rgba8(&d, 0.3).unwrap();
    assert_eq!(rep.mb_samples, 50, "100 px over the shutter at 2 px a sample");
    let s = streak(&px);
    let (lo, hi) = (*s.iter().min().unwrap(), *s.iter().max().unwrap());
    assert!(lo >= 30 && hi <= lo * 2, "an even streak: {lo}..{hi} {s:?}");
    // The same frame at a fixed eight samples: copies with gaps between.
    let mut f = Renderer::new(Device::new().unwrap()).unwrap();
    let (px8, rep8) = f.render_rgba8(&doc(false), 0.3).unwrap();
    assert_eq!(rep8.mb_samples, 8);
    assert!(*streak(&px8).iter().min().unwrap() < 10, "{:?}", streak(&px8));
    // Slow motion keeps the base count.
    assert_eq!(r.render_rgba8(&d, 2.5).unwrap().1.mb_samples, 8);
    // The dot and the plate grow twentyfold in a tenth of a second:
    // measured on their own 10 px bounds that is a few px over the shutter,
    // though the frame's corners, far from their centres, would move tens.
    assert_eq!(r.render_rgba8(&d, 1.55).unwrap().1.mb_samples, 8);
}

/// `n` small vector layers moving fast in every direction, over one another
/// and across the frame's edge; layer `soft` (if any) under its own blur.
fn movers(n: usize, soft: Option<usize>) -> Document {
    let mut nodes = json!({"bg": {"op": "solid", "params": {"color": "#182028"}}});
    let mut under = "bg".to_string();
    for i in 0..n {
        let (x, y) = (20.0 + 21.0 * i as f64, 20.0 + 11.0 * i as f64);
        let (dx, dy) = [(-260.0, 30.0), (180.0, -90.0), (40.0, 150.0), (-30.0, 8.0)][i % 4];
        nodes[format!("p{i}")] = json!({"op": "path", "params": {
            "d": format!("M {x} {y} l 18 -6 l 6 14 l -20 8 Z"),
            "color": format!("#{:02x}{:02x}c0", 60 + i * 12, 220 - i * 10)}});
        nodes[format!("m{i}")] = json!({"op": "transform", "inputs": {"source": format!("p{i}")}, "params": {
            "anchor": [0, 0],
            "position": {"keys": [{"t": 0, "v": [0, 0]}, {"t": 0.3, "v": [dx, dy]}, {"t": 2, "v": [dx, dy]}]}}});
        let mut layer = format!("m{i}");
        if soft == Some(i) {
            nodes["soft"] = json!({"op": "blur", "inputs": {"source": layer}, "params": {"radius": 1.5}});
            layer = "soft".into();
        }
        nodes[format!("o{i}")] = json!({"op": "over", "inputs": {"fg": layer, "bg": under}});
        under = format!("o{i}");
    }
    Document::from_json(
        &json!({"version": 1, "output": under, "nodes": nodes,
            "format": {"width": 320, "height": 180, "fps": 30, "duration": 2, "motion_blur": {"samples": 12, "shutter": 1.0}}})
        .to_string(),
    )
    .unwrap()
}

/// A composite of many moving layers is sampled with them rather than laid
/// from an average of each, so it matches sampling everything even where
/// they cross (averages of layers that cross do not add up to the average
/// picture).
#[test]
fn a_composite_of_many_moving_layers_is_sampled_with_them() {
    let d = movers(14, None);
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.05, 0.15, 0.28] {
        let (a, ra) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (*x as i32 - *y as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 1, "t={t}: differs by {worst}");
        assert_eq!((ra.mb_samples, ra.mb_once), (12, 0), "t={t}");
    }
}

/// One blurred layer among them (its blur runs once, on its average) does
/// not turn the others into averages: they are sampled where they are read.
#[test]
fn a_blurred_layer_leaves_the_others_sampled() {
    let d = movers(14, Some(5));
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.05, 0.15, 0.28] {
        let (a, ra) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        let off = a.iter().zip(&b).filter(|(x, y)| x.abs_diff(**y) > 2).count();
        // Only around the blurred layer, where it crosses another.
        assert!(off * 50 < a.len(), "t={t}: {off} of {} channels differ", a.len());
        assert_eq!((ra.mb_samples, ra.mb_once), (12, 1), "t={t}");
    }
}

/// Two shots that each hold something moving, cut at 1 s: a window on an
/// `over`, on a component's instance, or on the solid itself.
fn cut_doc(kind: &str) -> Document {
    let dot = json!({"op": "shape", "params": {"kind": "rect", "color": "#ffffff", "size": [20, 20],
        "center": {"keys": [{"t": 0, "v": [20, 20], "ease": "linear"}, {"t": 2, "v": [300, 20]}]}}});
    let mut d = json!({"version": 1, "output": "cut",
        "format": {"width": 320, "height": 180, "fps": 30, "duration": 2, "motion_blur": {"samples": 8, "shutter": 0.5}},
        "nodes": {
            "a": {"op": "solid", "params": {"color": "#ff0000"}},
            "b": {"op": "solid", "params": {"color": "#0000ff"}},
            "dot": dot,
            "bshot": {"op": "over", "inputs": {"fg": "dot", "bg": "b"}},
            "cut": {"op": "over", "inputs": {"fg": "bshot", "bg": "a"}, "timing": {"in": 1.0}}}});
    match kind {
        "over" => {}
        "component" => {
            let mut nodes = json!({});
            for n in ["b", "dot", "bshot"] {
                nodes[n] = d["nodes"][n].clone();
                d["nodes"].as_object_mut().unwrap().remove(n);
            }
            d["components"] = json!({"shot": {"output": "bshot", "nodes": nodes}});
            d["nodes"]["shot"] = json!({"op": "shot", "timing": {"in": 1.0, "offset": 1.0}});
            d["nodes"]["cut"] = json!({"op": "over", "inputs": {"fg": "shot", "bg": "a"}});
        }
        "generator" => {
            d["nodes"]["b"]["timing"] = json!({"in": 1.0});
            d["nodes"]["dot"]["timing"] = json!({"in": 1.0});
            d["nodes"]["cut"].as_object_mut().unwrap().remove("timing");
        }
        "out" => {
            // The first shot lies over the second and closes at the cut.
            d["nodes"]["ashot"] = json!({"op": "over", "inputs": {"fg": "dot", "bg": "a"}});
            d["nodes"]["cut"] =
                json!({"op": "over", "inputs": {"fg": "ashot", "bg": "b"}, "timing": {"in": 0.0, "out": 1.0}});
        }
        _ => unreachable!(),
    }
    Document::from_json(&d.to_string()).unwrap()
}

/// A hard cut is between frames, so no frame blends the two shots, though
/// its shutter opens before the cut: the windows of every sample are the
/// frame's. What moves in the new shot still blurs.
#[test]
fn a_hard_cut_never_blends_two_shots() {
    for kind in ["over", "component", "generator", "out"] {
        let d = cut_doc(kind);
        for full in [false, true] {
            let mut r = Renderer::new(Device::new().unwrap()).unwrap();
            r.set_full_motion_blur(full);
            let mut at = |t: f64| {
                let (px, _) = r.render_rgba8(&d, t).unwrap();
                let i = (150 * 320 + 160) * 4;
                [px[i], px[i + 1], px[i + 2]]
            };
            let (red, blue) = ([255, 0, 0], [0, 0, 255]);
            assert_eq!(
                at(29.0 / 30.0),
                red,
                "{kind} full={full}: the last frame of the first shot"
            );
            assert_eq!(at(1.0), blue, "{kind} full={full}: the first frame of the second");
            assert_eq!(at(31.0 / 30.0), blue, "{kind} full={full}");
        }
    }
}

/// A window that opens at 0 shows the document's first frame in full (half
/// of its shutter is before time zero).
#[test]
fn a_window_that_opens_at_zero_shows_the_first_frame_in_full() {
    let d = cut_doc("out");
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let (first, _) = r.render_rgba8(&d, 0.0).unwrap();
    let i = (150 * 320 + 160) * 4;
    assert_eq!(first[i..i + 3], [255, 0, 0]);
}

/// On the first frame of a shot, a layer that moves is blurred along its
/// path as if the shot had always been there.
#[test]
fn motion_in_the_first_frame_of_a_shot_is_blurred_as_in_any_other() {
    let doc = |windowed: bool| {
        let mut d = json!({"version": 1, "output": "cut",
            "format": {"width": 320, "height": 90, "fps": 30, "duration": 2, "motion_blur": {"samples": 8, "shutter": 1.0}},
            "nodes": {
                "a": {"op": "solid", "params": {"color": "#400000"}},
                "b": {"op": "solid", "params": {"color": "#000040"}},
                "bar": {"op": "path", "params": {"d": "M -20 -20 L 20 -20 L 20 20 L -20 20 Z", "color": "#ffffff"}},
                "move": {"op": "transform", "inputs": {"source": "bar"}, "params": {"anchor": [0, 0], "position":
                    {"keys": [{"t": 0.5, "v": [-240, 45], "ease": "linear"}, {"t": 1.5, "v": [560, 45]}]}}},
                "bshot": {"op": "over", "inputs": {"fg": "move", "bg": "b"}},
                "cut": {"op": "over", "inputs": {"fg": "bshot", "bg": "a"}}}});
        if windowed {
            d["nodes"]["cut"]["timing"] = json!({"in": 1.0, "out": 1.2});
        }
        Document::from_json(&d.to_string()).unwrap()
    };
    let (cut, always) = (doc(true), doc(false));
    for t in [1.0, 1.0 + 5.0 / 30.0] {
        let mut a = Renderer::new(Device::new().unwrap()).unwrap();
        let mut b = Renderer::new(Device::new().unwrap()).unwrap();
        let (pa, ra) = a.render_rgba8(&cut, t).unwrap();
        let (pb, rb) = b.render_rgba8(&always, t).unwrap();
        assert_eq!((ra.mb_samples, rb.mb_samples), (8, 8));
        let worst = pa.iter().zip(&pb).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(worst <= 1, "t={t}: differs by {worst}");
        // Soft at both ends of the bar, which moves 27 px over the shutter.
        let row: Vec<u8> = (0..320).map(|x| pa[(45 * 320 + x) * 4]).collect();
        let soft = row.iter().filter(|v| (20..235).contains(*v)).count();
        assert!((35..60).contains(&soft), "t={t}: {soft} soft pixels {row:?}");
    }
}

/// A 3D scene in a timed shot: all there on its first frame, not mixed with
/// the frames before it.
#[test]
fn a_timed_mesh_is_all_there_on_its_first_frame() {
    let doc = |timing: serde_json::Value| {
        Document::from_json(
            &json!({"version": 1, "output": "r",
                "format": {"width": 160, "height": 90, "fps": 30, "duration": 2, "motion_blur": {"samples": 8, "shutter": 1.0}},
                "nodes": {
                    "box": {"op": "mesh", "params": {"kind": "box", "color": "#ffffff",
                        "rotation": {"keys": [{"t": 0, "v": [0, 0, 0], "ease": "linear"}, {"t": 2, "v": [0, 720, 0]}]}},
                        "timing": timing},
                    "r": {"op": "render3d", "params": {"background": "#000000", "ambient": 1.0}, "inputs": {"in0": "box"}}}})
            .to_string(),
        )
        .unwrap()
    };
    let frame = |d: &Document| {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        // Once to build the mesh, then the measured frame.
        r.render_rgba8(d, 1.0).unwrap();
        r.render_rgba8(d, 1.0).unwrap().0
    };
    let (a, b) = (frame(&doc(json!({"in": 1.0}))), frame(&doc(json!({}))));
    let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    assert!(worst <= 2, "differs by {worst}");
    assert!(b[(45 * 160 + 80) * 4] > 40, "the box is in the picture");
}

/// A frame is the same whichever frame was drawn before it: the first frame
/// of an export, or of a part rendered again, matches the same frame in the
/// middle of one.
#[test]
fn a_frame_is_the_same_whatever_was_drawn_before_it() {
    let keys = |a: [f64; 2], b: [f64; 2]| json!({"keys": [{"t": 0, "v": a, "ease": "linear"}, {"t": 1, "v": b}]});
    let doc = |layer: serde_json::Value, camera: serde_json::Value| {
        Document::from_json(
            &json!({"version": 1, "output": "out",
                "format": {"width": 320, "height": 180, "fps": 30, "duration": 1,
                    "motion_blur": {"samples": 4, "shutter": 0.5, "max_samples": 32}},
                "nodes": {
                    "bg": {"op": "solid", "params": {"color": "#202028"}},
                    "layer": layer,
                    "cam": {"op": "transform", "params": camera, "inputs": {"source": "layer"}},
                    "out": {"op": "over", "inputs": {"fg": "cam", "bg": "bg"}}}})
            .to_string(),
        )
        .unwrap()
    };
    let still = json!({"anchor": [0, 0], "position": [0, 0]});
    let d = "M0 0L40 0L40 40L0 40Z";
    let docs = [
        (
            "a path that moves",
            doc(
                json!({"op": "path", "params": {"d": d, "color": "#e05030", "anchor": [20, 20], "position": keys([-600.0, 90.0], [920.0, 90.0])}}),
                still.clone(),
            ),
        ),
        (
            "a path a camera moves past",
            doc(
                json!({"op": "path", "params": {"d": d, "color": "#e05030", "anchor": [20, 20], "position": [160, 90]}}),
                json!({"anchor": [160, 90], "position": keys([-600.0, 90.0], [920.0, 90.0])}),
            ),
        ),
        (
            "a path that turns and grows",
            doc(
                json!({"op": "path", "params": {"d": "M0 0C20 -30 40 30 60 0L60 40L0 40Z", "color": "#30a0e0", "anchor": [30, 20], "position": [160, 90],
                    "rotation": {"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 1400}]}, "scale": keys([1.0, 1.0], [6.0, 6.0])}}),
                still.clone(),
            ),
        ),
        (
            "a path that turns and shrinks",
            doc(
                json!({"op": "path", "params": {"d": "M0 0C20 -30 40 30 60 0L60 40C40 70 20 10 0 40Z", "color": "#30a0e0", "anchor": [30, 20], "position": [160, 90],
                    "rotation": {"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 400}]}, "scale": keys([6.0, 6.0], [1.0, 1.0])}}),
                still.clone(),
            ),
        ),
        (
            "text that moves",
            doc(
                json!({"op": "text", "params": {"text": "winter", "size": 40, "color": "#ffffff", "position": keys([-600.0, 90.0], [920.0, 90.0])}}),
                still,
            ),
        ),
    ];
    for (what, d) in &docs {
        for frame in [13.0, 15.0] {
            let t = frame / 30.0;
            let mut fresh = Renderer::new(Device::new().unwrap()).unwrap();
            let (a, ra) = fresh.render_rgba8(d, t).unwrap();
            let mut going = Renderer::new(Device::new().unwrap()).unwrap();
            going.render_rgba8(d, t - 1.0 / 30.0).unwrap();
            let (b, rb) = going.render_rgba8(d, t).unwrap();
            assert_eq!(
                ra.mb_samples, rb.mb_samples,
                "{what}, frame {frame}: blur steps, first and later"
            );
            assert!(ra.mb_samples > 4, "{what}, frame {frame}: {} blur steps", ra.mb_samples);
            let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            assert!(worst <= 1, "{what}, frame {frame}: differs by {worst}");
        }
    }
}

/// A soft-edged shape drawn around (0, 0) and moved into place by a
/// transform (a part's own shape under a blur too wide to push the move
/// through), changing shape as it goes: its average over the samples keeps
/// all of it, not only what lay inside the frame before the move (its lower
/// right quarter).
#[test]
fn a_changing_shape_moved_into_place_keeps_all_of_it() {
    let ellipse = |rx: f64, ry: f64| {
        let mut d = String::new();
        for k in 0..48 {
            let a = k as f64 / 48.0 * std::f64::consts::TAU;
            d += &format!(
                "{}{:.2} {:.2} ",
                if k == 0 { "M" } else { "L" },
                rx * a.cos(),
                ry * a.sin()
            );
        }
        d + "Z"
    };
    let d = Document::from_json(
        &json!({"version": 1, "output": "out",
            "format": {"width": 160, "height": 240, "fps": 30, "duration": 1,
                "motion_blur": {"samples": 2, "max_samples": 8, "shutter": 0.5}},
            "nodes": {
                "bg": {"op": "solid", "params": {"color": "#d97182"}},
                "shape": {"op": "path", "params": {"d": ellipse(12.0, 9.0), "to": ellipse(220.0, 190.0),
                    "morph": {"keys": [{"t": 0, "v": 0.1, "ease": "linear"}, {"t": 1, "v": 0.9}]},
                    "color": "#eef6ff", "feather": 4}},
                "placed": {"op": "transform", "params": {"anchor": [0, 0], "position": [80, 120]},
                    "inputs": {"source": "shape"}},
                "out": {"op": "over", "inputs": {"fg": "placed", "bg": "bg"}}}})
        .to_string(),
    )
    .unwrap();
    let mut fast = Renderer::new(Device::new().unwrap()).unwrap();
    let mut full = Renderer::new(Device::new().unwrap()).unwrap();
    full.set_full_motion_blur(true);
    for t in [0.3, 0.5] {
        let (a, ra) = fast.render_rgba8(&d, t).unwrap();
        let (b, _) = full.render_rgba8(&d, t).unwrap();
        assert!(ra.mb_samples > 1, "t={t}: not sampled");
        let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(worst <= 2, "t={t}: differs by {worst}");
        // Pale on every side of its middle.
        for (x, y) in [(40, 80), (120, 80), (40, 160), (120, 160)] {
            let g = a[(y * 160 + x) * 4 + 1];
            assert!(g > 200, "t={t}: ({x}, {y}) is {g}");
        }
    }
}
