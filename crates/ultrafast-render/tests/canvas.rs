//! Canvases: a whole scene drawn in one go looks as it does drawn layer by
//! layer.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::{Device, Order};
use ultrafast_graph::{Document, Edit, Node, NodeId, Param, resolve_chain_at};
use ultrafast_ops::ops::{Affine, Transform};
use ultrafast_render::plan::GroupKind;
use ultrafast_render::{FrameReport, Readback, RenderError, Renderer};

const W: u32 = 320;
const H: u32 = 180;

/// A document of `nodes` (a map) whose picture is `out`, with motion blur.
fn doc(nodes: &Value, out: &str) -> Document {
    Document::from_json(
        &json!({"version": 1, "output": out, "nodes": nodes,
            "format": {"width": W, "height": H, "fps": 30, "duration": 2,
                "motion_blur": {"samples": 4, "shutter": 0.5, "max_samples": 16}}})
        .to_string(),
    )
    .unwrap()
}

/// `layers` (node ids) over one another, the first at the bottom.
fn pile(nodes: &mut Value, layers: &[String]) -> String {
    let mut below = "bg".to_string();
    nodes["bg"] = json!({"op": "solid", "params": {"color": "#c8b890"}});
    for (i, l) in layers.iter().enumerate() {
        let id = format!("over{i}");
        nodes[&id] = json!({"op": "over", "inputs": {"fg": l, "bg": below}});
        below = id;
    }
    below
}

fn renderer(canvases: bool) -> Renderer {
    ultrafast_render::draw_all_on_canvases();
    let mut r = Renderer::new_on_demand(Device::new().unwrap()).unwrap();
    r.set_whole(!canvases);
    r.set_stacks(canvases);
    r
}

fn canvases(r: &Renderer) -> usize {
    let groups = &r.plan().unwrap().groups;
    groups.iter().filter(|g| g.kind == GroupKind::Canvas).count()
}

/// Draws `d` at `t` on canvases and, to compare, exactly: every layer alone, in
/// a picture of its own for each blur step. Returns the worst difference
/// (levels), how many channels are off by more than `over`, and the canvas's
/// report.
fn both(d: &Document, t: f64, over: u8) -> (u8, usize, FrameReport) {
    let mut new = renderer(true);
    let (a, report) = new.render_rgba8(d, t).unwrap();
    assert!(canvases(&new) > 0, "no canvas in the plan");
    let b = match report.mb_samples {
        1 => {
            let mut old = renderer(false);
            let (still, before) = old.render_rgba8(d, t).unwrap();
            assert_eq!(canvases(&old), 0);
            assert_eq!(before.mb_samples, 1, "blur steps at t={t}");
            still
        }
        n => averaged(d, t, n),
    };
    let diff = |(x, y): (&u8, &u8)| x.abs_diff(*y);
    let worst = a.iter().zip(&b).map(diff).max().unwrap();
    let off = a.iter().zip(&b).map(diff).filter(|d| *d > over).count();
    (worst, off, report)
}

/// `d` at `t`, exactly: a picture without blur for each of `n` blur steps,
/// averaged (as light). Layers drawn one by one at every step, as in [`both`],
/// add up their steps in 16-bit floats: 128 of them come out 4 levels dark.
fn averaged(d: &Document, t: f64, n: u32) -> Vec<u8> {
    let span = d.format.motion_blur.unwrap().shutter / d.format.fps;
    let mut still = d.clone();
    still.format.motion_blur = None;
    // (What holds still is painted as at the frame's time in all of them: a
    // drawing that gives way to another at once does so between two frames.)
    let during = [t - span / 2.0, t, t + span / 2.0];
    for (id, n) in &mut still.nodes {
        let own: &[&str] = match n.op.as_str() {
            "path" if !goes(d, id, during) => &["color", "opacity"],
            "solid" => &["color"],
            _ => continue,
        };
        for name in own {
            let Some(p) = n.params.get_mut(*name).filter(|p| p.is_animated()) else {
                continue;
            };
            *p = Param::Vector(p.eval(t).unwrap());
        }
    }
    let mut r = renderer(false);
    let light = |v: u8| match f64::from(v) / 255.0 {
        v if v <= 0.04045 => v / 12.92,
        v => ((v + 0.055) / 1.055).powf(2.4),
    };
    let mut sum = Vec::new();
    for i in 0..n {
        let at = t - span / 2.0 + span * (f64::from(i) + 0.5) / f64::from(n);
        let (p, _) = r.render_rgba8(&still, at).unwrap();
        sum.resize(p.len(), 0.0);
        sum.iter_mut().zip(&p).for_each(|(s, v)| *s += light(*v));
    }
    let level = |s: &f64| match s / f64::from(n) {
        v if v <= 0.0031308 => (v * 12.92 * 255.0).round() as u8,
        v => ((1.055 * v.powf(1.0 / 2.4) - 0.055) * 255.0).round() as u8,
    };
    sum.iter().map(level).collect()
}

/// Whether shape `id` of `d` goes anywhere from `during[0]` over the frame's
/// time to `during[2]`: by itself, or carried by a transform that moves enough
/// to be seen to.
fn goes(d: &Document, id: &NodeId, during: [f64; 3]) -> bool {
    let local = |n: &Node, t: f64| match &n.timing {
        None => Some(t),
        Some(own) => resolve_chain_at(std::slice::from_ref(own), t, during[1]),
    };
    let own = &d.nodes[id];
    let at = |k: &str| during.map(|t| local(own, t).and_then(|t| own.params[k].eval(t)));
    let differs = |k: &String| !["color", "opacity"].contains(&k.as_str()) && at(k).windows(2).any(|v| v[0] != v[1]);
    if own.params.keys().any(differs) {
        return true;
    }
    let (w, h) = (d.format.width as f64, d.format.height as f64);
    // (What these show is a picture: what is in it stays where it is.)
    let pictures = ["wave", "corner_pin"];
    let mut under = vec![id];
    while let Some(id) = under.pop() {
        for (reader, n) in d.nodes.iter().filter(|(_, n)| n.inputs.values().any(|i| i == id)) {
            if n.op == "transform" && local(n, during[1]).is_some() {
                let m = Transform::of(n, &d.format);
                let [a, m, b] = during.map(|t| m.at(local(n, t).unwrap()));
                let far = |a: &Affine, b: &Affine| {
                    let by = b.mul(a.inverse().unwrap());
                    let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].into_iter();
                    corners.fold(0.0, |far: f64, (x, y)| {
                        let to = by.apply(x, y);
                        far.max((to.0 - x).hypot(to.1 - y))
                    })
                };
                if far(&a, &b).max(far(&a, &m)).max(far(&m, &b)) >= 1.5 {
                    return true;
                }
            }
            if !pictures.contains(&n.op.as_str()) {
                under.push(reader);
            }
        }
    }
    false
}

/// Numbers that look random, the same every time.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn of(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.roll()
    }
}

fn color(d: &mut Dice) -> String {
    let c = [0, 1, 2].map(|_| d.of(20.0, 235.0) as u8);
    // One in three is see-through.
    let a = if d.roll() < 0.33 { d.of(40.0, 220.0) as u8 } else { 255 };
    format!("#{:02x}{:02x}{:02x}{a:02x}", c[0], c[1], c[2])
}

/// A polygon of `n` corners around (x, y), which may cross itself.
fn polygon(d: &mut Dice, n: usize, x: f64, y: f64, size: f64) -> String {
    let mut s = String::new();
    for i in 0..n {
        let (px, py) = (x + d.of(-size, size), y + d.of(-size, size));
        s += &format!("{}{px:.2} {py:.2}", if i == 0 { "M" } else { "L" });
    }
    s + "Z"
}

/// `n` polygons all over the frame and past its edges, some of them moving.
fn polygons(seed: u64, n: usize, moving: bool) -> Document {
    let mut d = Dice(seed);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..n {
        let size = [3.0, 12.0, 40.0, 200.0, 900.0][(d.roll() * 5.0) as usize % 5];
        let (x, y) = (d.of(-40.0, W as f64 + 40.0), d.of(-30.0, H as f64 + 30.0));
        let sides = 3 + (d.roll() * 9.0) as usize;
        let mut p = json!({"d": polygon(&mut d, sides, 0.0, 0.0, size), "color": color(&mut d), "position": [x, y]});
        if d.roll() < 0.4 {
            p["fill_rule"] = json!("evenodd");
        }
        if d.roll() < 0.5 {
            p["rotation"] = json!(d.of(0.0, 360.0));
        }
        if d.roll() < 0.3 {
            p["scale"] = json!([d.of(-2.0, 2.0), d.of(0.2, 3.0)]);
        }
        if moving && d.roll() < 0.5 {
            let to = [x + d.of(-300.0, 300.0), y + d.of(-200.0, 200.0)];
            p["position"] = json!({"keys": [{"t": 0, "v": [x, y], "ease": "linear"}, {"t": 1, "v": to}]});
        }
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    doc(&nodes, &out)
}

/// Straight-edged shapes: nothing is rounded differently but the last bit.
#[test]
fn polygons_match_those_drawn_one_by_one() {
    for seed in 1..7 {
        let d = polygons(seed * 7919, 60, false);
        let (worst, off, report) = both(&d, 0.5, 1);
        assert_eq!(report.mb_samples, 1);
        assert!(
            worst <= 2 && off < 40,
            "still, seed {seed}: worst {worst}, {off} off by more than 1"
        );
        let d = polygons(seed * 104729, 60, true);
        let (worst, off, report) = both(&d, 0.5, 1);
        assert!(report.mb_samples > 1);
        assert!(
            worst <= 2 && off < 40,
            "moving, seed {seed}: worst {worst}, {off} off by more than 1"
        );
    }
}

/// Edges on the lines between tiles, and along them.
#[test]
fn edges_on_tile_borders_match() {
    let rect = |x: i32, y: i32, w: i32, h: i32| format!("M{x} {y}h{w}v{h}h{}Z", -w);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let shapes = [
        rect(16, 16, 16, 16),
        rect(32, 16, 48, 32),
        rect(0, 0, 16, 180),
        rect(304, 0, 16, 180),
        rect(-16, 64, 352, 16),
        rect(-100, -100, 116, 116),
        rect(160, 160, 400, 400),
        // Corners that meet at tile corners, from every side.
        "M64 64L128 128L64 128Z".into(),
        "M128 64L192 64L128 128Z".into(),
        "M192 64L256 64L256 128Z".into(),
        "M256 128L192 128L192 64Z".into(),
        // Crossing tile corners exactly.
        "M0 0L160 160L176 160L16 0Z".into(),
        "M320 0L160 160L176 160L320 16Z".into(),
        // A hole, and the same outline wound twice.
        "M100 20h80v80h-80Z M120 40v40h40v-40Z".into(),
        "M200 100h60v60h-60Z M200 100h60v60h-60Z".into(),
        // Thin, along and across the borders.
        rect(47, 10, 1, 150),
        rect(48, 10, 1, 150),
        rect(10, 79, 300, 1),
        rect(10, 80, 300, 1),
        "M15.99 100L16.01 100L16.01 170L15.99 170Z".into(),
    ];
    let mut dice = Dice(99);
    for (i, s) in shapes.iter().enumerate() {
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": {"d": s, "color": color(&mut dice)}});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 1);
    assert!(worst <= 2 && off < 20, "worst {worst}, {off} off by more than 1");
}

/// Curves, strokes and outlines that change, under a camera that turns and
/// zooms: cut into lines a little differently, so edges may differ a little.
#[test]
fn curves_under_a_camera_match_closely() {
    let mut d = Dice(5);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..24 {
        let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
        let r = d.of(8.0, 50.0);
        let mut p = json!({"d": format!("M{x} {y}c{r} {} {r} {r} 0 {r}s{} {} {} {}Z", -r, -r, -r, -r, -r), "color": color(&mut d)});
        match i % 6 {
            1 => {
                p["stroke"] = json!(5);
                p["join"] = json!("round");
                p["cap"] = json!("round");
            }
            2 => {
                p["stroke"] = json!(4);
                p["trim_end"] = json!({"keys": [{"t": 0, "v": 0.2, "ease": "linear"}, {"t": 1, "v": 1}]});
            }
            3 => {
                p["to"] = json!(format!("M{x} {y}l{r} {r}l{} {r}Z", -2.0 * r));
                p["morph"] = json!({"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 1}]});
            }
            4 => p["rough"] = json!([2.0, 9.0]),
            _ => {}
        }
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let pile = pile(&mut nodes, &layers);
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": pile}, "params": {
        "position": {"keys": [{"t": 0, "v": [60, 60], "ease": "linear"}, {"t": 1, "v": [260, 120]}]},
        "rotation": {"keys": [{"t": 0, "v": -20, "ease": "linear"}, {"t": 1, "v": 30}]},
        "scale": {"keys": [{"t": 0, "v": [0.6], "ease": "linear"}, {"t": 1, "v": [2.6]}]}}});
    nodes["sky"] = json!({"op": "solid", "params": {"color": "#304050"}});
    nodes["all"] = json!({"op": "over", "inputs": {"fg": "cam", "bg": "sky"}});
    let d = doc(&nodes, "all");
    for t in [0.2, 0.5, 0.8] {
        let (worst, off, report) = both(&d, t, 4);
        assert!(report.mb_samples > 1);
        // (Outlines are cut within a tenth of a texel: at most that much of
        // an edge's contrast.)
        assert!(
            worst <= 26 && off < 900,
            "t={t}: worst {worst}, {off} off by more than 4"
        );
    }
}

/// One camera over many shapes is worked out once: for all of them, also
/// while the shape it is worked out for is hidden.
#[test]
fn a_camera_blurs_all_it_moves_whichever_shapes_show() {
    let mut d = Dice(29);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..14 {
        let (x, y) = (d.of(50.0, 270.0), d.of(40.0, 140.0));
        let p = json!({"d": polygon(&mut d, 5, x, y, 40.0), "color": color(&mut d)});
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let pile = pile(&mut nodes, &layers);
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": pile}, "params": {
        "position": {"keys": [{"t": 0, "v": [20, 90], "ease": "linear"}, {"t": 1, "v": [300, 90]}]}}});
    // Hidden: faded out, or not in its window.
    let mut faded = nodes.clone();
    faded["p0"]["params"]["opacity"] = json!(0);
    let mut later = nodes.clone();
    later["over0"]["timing"] = json!({"in": 1.5});
    let mut most = nodes.clone();
    for i in 0..13 {
        most[format!("over{i}")]["timing"] = json!({"in": 1.5});
    }
    for nodes in [nodes, faded, later, most] {
        let (worst, off, report) = both(&doc(&nodes, "cam"), 0.5, 1);
        assert!(report.mb_samples > 1);
        assert!(worst <= 2 && off < 40, "worst {worst}, {off} off by more than 1");
    }
}

/// A camera that moves too little to be blurred by itself is in the blur of
/// the shapes it carries that move, as it is where they are drawn one by one.
#[test]
fn a_slow_camera_is_in_the_blur_of_what_moves() {
    for (what, cam) in [
        (
            "moves",
            json!({"position": {"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 1, "v": [70, 45]}]}}),
        ),
        (
            "turns",
            json!({"anchor": [160, 90], "position": [160, 90],
            "rotation": {"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 22}]}}),
        ),
        (
            "zooms",
            json!({"anchor": [160, 90], "position": [160, 90],
            "scale": {"keys": [{"t": 0, "v": [1, 1], "ease": "linear"}, {"t": 1, "v": [1.4, 1.4]}]}}),
        ),
    ] {
        let mut nodes = json!({});
        let mut layers = Vec::new();
        let mut dice = Dice(83);
        for i in 0..14 {
            let (x, y) = (dice.of(20.0, 300.0), dice.of(10.0, 170.0));
            let to = dice.of(300.0, 420.0);
            let id = format!("leaf{i}");
            nodes[&id] = json!({"op": "path", "params": {"d": "M0 -3C30 -14 50 -10 70 0C50 10 30 14 0 3Z", "position": [x, y],
                "color": color(&mut dice), "rotation": {"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": to}]}}});
            layers.push(id);
        }
        let pile = pile(&mut nodes, &layers);
        nodes["cam"] = json!({"op": "transform", "inputs": {"source": pile}, "params": cam});
        nodes["sky"] = json!({"op": "solid", "params": {"color": "#204060"}});
        nodes["all"] = json!({"op": "over", "inputs": {"fg": "cam", "bg": "sky"}});
        let d = doc(&nodes, "all");
        let (worst, off, report) = both(&d, 0.4, 3);
        assert!(report.mb_samples > 1);
        assert!(
            worst <= 6 && off < 60,
            "the camera {what}: worst {worst}, {off} off by more than 3"
        );
    }
}

/// Layers faded and masked together, pictures among the shapes, windows.
#[test]
fn fades_masks_pictures_and_windows_match() {
    let mut d = Dice(17);
    let mut nodes = json!({});
    let mut shape = |nodes: &mut Value, id: &str, x: f64, y: f64, size: f64, moves: bool| {
        let mut p = json!({"d": polygon(&mut d, 6, 0.0, 0.0, size), "color": color(&mut d), "position": [x, y]});
        if moves {
            p["position"] =
                json!({"keys": [{"t": 0, "v": [x - 60.0, y], "ease": "linear"}, {"t": 1, "v": [x + 60.0, y]}]});
        }
        nodes[id] = json!({"op": "path", "params": p});
    };
    for (i, moves) in [
        false, true, true, false, true, false, true, false, true, true, true, false,
    ]
    .iter()
    .enumerate()
    {
        shape(
            &mut nodes,
            &format!("s{i}"),
            30.0 + 24.0 * i as f64,
            60.0 + 7.0 * i as f64,
            60.0,
            *moves,
        );
    }
    let over = |a: &str, b: &str| json!({"op": "over", "inputs": {"fg": a, "bg": b}});
    let fade = |from: f64, to: f64| json!({"keys": [{"t": 0, "v": from, "ease": "linear"}, {"t": 1, "v": to}]});
    nodes["bg"] = json!({"op": "gradient", "params": {"kind": "linear", "a": "#203040", "b": "#a08060", "start": [0, 0], "end": [320, 180]}});
    // A group at half strength, a group that fades, one lone layer that does.
    nodes["g1"] = over("s1", "s0");
    nodes["half"] = json!({"op": "opacity", "params": {"opacity": 0.5}, "inputs": {"source": "g1"}});
    nodes["g2"] = over("s3", "s2");
    nodes["fading"] = json!({"op": "opacity", "params": {"opacity": fade(1.0, 0.1)}, "inputs": {"source": "g2"}});
    nodes["o1"] = over("half", "bg");
    nodes["o2"] = over("fading", "o1");
    nodes["o3"] = json!({"op": "over", "params": {"opacity": fade(0.2, 0.9)}, "inputs": {"fg": "s4", "bg": "o2"}});
    // A group in a group, both faded.
    nodes["g3"] = over("s6", "s5");
    nodes["in"] = json!({"op": "opacity", "params": {"opacity": 0.7}, "inputs": {"source": "g3"}});
    nodes["g4"] = over("s7", "in");
    nodes["o4"] = json!({"op": "over", "params": {"opacity": 0.6}, "inputs": {"fg": "g4", "bg": "o3"}});
    // Masks: a matte that moves, and what it leaves out.
    nodes["m1"] = json!({"op": "mask", "inputs": {"source": "s8", "matte": "s9"}});
    nodes["m2"] =
        json!({"op": "mask", "params": {"mode": "alpha_inverted"}, "inputs": {"source": "s10", "matte": "s11"}});
    nodes["o5"] = over("m1", "o4");
    nodes["o6"] = over("m2", "o5");
    // A picture among the shapes, faded.
    nodes["glow"] = json!({"op": "gradient", "params": {"kind": "radial", "a": "#ffe0a0c0", "b": "#ffe0a000", "center": [220, 90], "radius": 80}});
    nodes["o7"] = json!({"op": "over", "params": {"opacity": 0.8}, "inputs": {"fg": "glow", "bg": "o6"}});
    // Windows: one open, one shut.
    shape(&mut nodes, "w0", 80.0, 120.0, 40.0, true);
    shape(&mut nodes, "w1", 240.0, 120.0, 40.0, true);
    nodes["o8"] = over("w0", "o7");
    nodes["o8"]["timing"] = json!({"in": 0.2, "out": 1.5});
    nodes["o9"] = over("w1", "o8");
    nodes["o9"]["timing"] = json!({"in": 1.5});
    let d = doc(&nodes, "o9");
    for t in [0.3, 0.6] {
        let (worst, off, report) = both(&d, t, 1);
        assert!(report.mb_samples > 1);
        assert!(
            worst <= 3 && off < 200,
            "t={t}: worst {worst}, {off} off by more than 1"
        );
    }
}

/// More layers than one list holds, in one tile.
#[test]
fn thousands_of_layers_match() {
    let mut d = Dice(3);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..4700 {
        let (x, y) = (d.of(60.0, 110.0), d.of(60.0, 110.0));
        let p = json!({"d": polygon(&mut d, 3, x, y, 3.0), "color": color(&mut d)});
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    nodes["p4699"]["params"]["position"] =
        json!({"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 1, "v": [300, 0]}]});
    let out = pile(&mut nodes, &layers);
    let d = doc(&nodes, &out);
    let mut new = renderer(true);
    let (a, _) = new.render_rgba8(&d, 0.5).unwrap();
    // (Drawn one by one it would take minutes on a CPU: checked in halves,
    // each within one list.)
    let half = |range: std::ops::Range<usize>| {
        let mut n = nodes.clone();
        let out = pile(&mut n, &layers[range]);
        renderer(true).render_rgba8(&doc(&n, &out), 0.5).unwrap().0
    };
    let top = half(4096..4700);
    let mut same = 0;
    for (x, y) in a.chunks(4).zip(top.chunks(4)) {
        same += (x.iter().zip(y).all(|(a, b)| a.abs_diff(*b) <= 1)) as usize;
    }
    // Where the top layers hide the rest it is theirs.
    assert!(
        same > (W * H) as usize * 9 / 10,
        "{same} texels as the top 604 layers leave them"
    );
    let bottom = half(0..4096);
    assert_ne!(a, bottom, "the layers past the first list are drawn");
}

/// What an edit changes shows in the next frame: the same renderer draws the
/// edited document as a new one does.
#[test]
fn edits_show() {
    let mut d = Dice(37);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..12 {
        let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
        let p = json!({"d": polygon(&mut d, 6, 0.0, 0.0, 70.0), "color": color(&mut d),
            "position": {"keys": [{"t": 0, "v": [x, y], "ease": "linear"}, {"t": 1, "v": [x + 90.0, y]}]}});
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    // (The layers the edits are of, in sight of the mask.)
    for (i, y) in [(3, 70), (9, 80), (10, 90), (11, 100)] {
        nodes[format!("p{i}")]["params"]["position"] =
            json!({"keys": [{"t": 0, "v": [60 + 10 * i, y], "ease": "linear"}, {"t": 1, "v": [150 + 10 * i, y]}]});
    }
    let matte = json!({"d": "M40 20h220v120h-220Z", "color": "#808080c0"});
    nodes["matte"] = json!({"op": "path", "params": matte});
    let out = pile(&mut nodes, &layers);
    nodes["m"] = json!({"op": "mask", "inputs": {"source": out, "matte": "matte"}});
    nodes["ground"] = json!({"op": "solid", "params": {"color": "#204060"}});
    nodes["all"] = json!({"op": "over", "inputs": {"fg": "m", "bg": "ground"}});
    let mut d = doc(&nodes, "all");
    let mut r = renderer(true);
    let mut before = r.render_rgba8(&d, 0.5).unwrap().0;
    let edits = [
        json!({"edit": "set_param", "node": "p11", "param": "color", "value": "#ff2030"}),
        json!({"edit": "set_param", "node": "p11", "param": "d", "value": "M-30 -20h60v40h-60Z"}),
        json!({"edit": "set_param", "node": "p11", "param": "texture", "value": "paper"}),
        json!({"edit": "set_param", "node": "over10", "param": "opacity", "value": 0.4}),
        json!({"edit": "set_param", "node": "over9", "param": "space", "value": "srgb"}),
        json!({"edit": "set_param", "node": "m", "param": "mode", "value": "luma"}),
        json!({"edit": "set_param", "node": "m", "param": "mode", "value": "alpha_inverted"}),
        json!({"edit": "set_param", "node": "p3", "param": "position", "value": [160, 90]}),
    ];
    for e in edits {
        d.apply(&[serde_json::from_value::<Edit>(e.clone()).unwrap()]).unwrap();
        let after = r.render_rgba8(&d, 0.5).unwrap().0;
        let fresh = renderer(true).render_rgba8(&d, 0.5).unwrap().0;
        assert!(after == fresh, "after {e}");
        assert!(after != before, "{e} shows nothing");
        before = after;
    }
}

/// A frame takes the blur steps it took: a turned shape is measured on its own
/// box, not on a box around its box, and one that changes while the shutter is
/// open as it is at the frame's time.
#[test]
fn a_frame_takes_as_many_blur_steps_as_before() {
    let turn = |from: f64, to: f64| json!({"keys": [{"t": 0, "v": from, "ease": "linear"}, {"t": 1, "v": to}]});
    let fast = [
        // A square stood on a corner, lying flat at 0.5.
        (
            "turned",
            json!({"d": "M0 -60L60 0L0 60L-60 0Z", "rotation": turn(-315.0, 405.0)}),
        ),
        // Many times its size by the time the shutter shuts.
        (
            "growing",
            json!({"d": "M-10 -10h20v20h-20Z", "to": "M-70 -70h140v140h-140Z", "rotation": turn(0.0, 720.0),
                "morph": {"keys": [{"t": 0.49, "v": 0, "ease": "linear"}, {"t": 0.51, "v": 1}]}}),
        ),
    ];
    for (what, mut p) in fast {
        let mut d = Dice(61);
        let mut nodes = json!({});
        let mut layers = Vec::new();
        for i in 0..10 {
            let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
            let still = json!({"d": polygon(&mut d, 5, x, y, 20.0), "color": color(&mut d)});
            let id = format!("p{i}");
            nodes[&id] = json!({"op": "path", "params": still});
            layers.push(id);
        }
        p["position"] = json!([160, 90]);
        p["color"] = json!("#c04030");
        nodes["fast"] = json!({"op": "path", "params": p});
        layers.push("fast".into());
        let out = pile(&mut nodes, &layers);
        let d = doc(&nodes, &out);
        let (worst, off, report) = both(&d, 0.5, 4);
        let (_, before) = renderer(false).render_rgba8(&d, 0.5).unwrap();
        assert_eq!(report.mb_samples, before.mb_samples, "{what}");
        // Between the fewest and the most: the count is the movement's.
        assert!(
            (5..16).contains(&report.mb_samples),
            "{what}: {} steps",
            report.mb_samples
        );
        assert!(
            worst <= 26 && off < 900,
            "{what}: worst {worst}, {off} off by more than 4"
        );
    }
}

/// Little memory means bands; they look the same to the last bit.
#[test]
fn bands_are_the_same_picture() {
    let d = polygons(31, 80, true);
    let mut whole = renderer(true);
    let (a, _) = whole.render_rgba8(&d, 0.5).unwrap();
    let mut bands = renderer(true);
    bands.set_canvas_scratch(200_000);
    let (b, _) = bands.render_rgba8(&d, 0.5).unwrap();
    assert_eq!(a, b);
}

/// What is in each tile is worked out before it is painted, or at each of its
/// texels where there is too much of it: that looks the same.
#[test]
fn tiles_are_painted_the_same_either_way() {
    let films = [
        polygons(37, 260, true),
        polygons(41, 200, false),
        random(3),
        random(8),
        random(QUADS + 2),
    ];
    for (k, d) in films.iter().enumerate() {
        // (More samples than 16 are drawn in two goes, more than 32 in three.)
        let finer = |n: u32| {
            let mut d = d.clone();
            let mb = d.format.motion_blur.as_mut().unwrap();
            (mb.samples, mb.max_samples) = (n, Some(n));
            d
        };
        for (d, most) in [(d, 16), (&finer(17), 17), (&finer(40), 40)] {
            let (a, report) = renderer(true).render_rgba8(d, 0.5).unwrap();
            assert_eq!(report.mb_samples > 1, k != 1, "film {k}");
            assert!(report.mb_samples <= most, "film {k}");
            let mut plain = renderer(true);
            plain.set_canvas_steps(false);
            let (b, _) = plain.render_rgba8(d, 0.5).unwrap();
            let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max();
            assert!(worst <= Some(1), "film {k}, at most {most} samples: {worst:?}");
        }
    }
}

/// `deep` groups in one another, each with shapes of its own that move, below
/// the group in it and above. `scope`: what makes the one so deep a picture of
/// its own, if anything does.
fn groups(deep: usize, scope: impl Fn(usize) -> Option<Value>) -> Document {
    let mut d = Dice(61);
    let mut nodes = json!({});
    let mut inside = None;
    for k in 0..deep {
        let mut layers = Vec::new();
        for side in ["below", "above"] {
            let size = d.of(10.0, 30.0);
            let (x, y) = (d.of(0.0, W as f64), d.of(0.0, H as f64));
            let to = [x + d.of(-90.0, 90.0), y + d.of(-50.0, 50.0)];
            let id = format!("{side}{k}");
            nodes[&id] = json!({"op": "path", "params": {"color": color(&mut d),
                "d": polygon(&mut d, 5, 0.0, 0.0, size),
                "position": {"keys": [{"t": 0, "v": [x, y], "ease": "linear"}, {"t": 1, "v": to}]}}});
            layers.push(id);
        }
        if let Some(inside) = inside {
            layers.insert(1, inside);
        }
        let mut below = layers.remove(0);
        for (i, top) in layers.iter().enumerate() {
            let id = format!("group{k}_{i}");
            nodes[&id] = json!({"op": "over", "inputs": {"fg": top, "bg": below}});
            below = id;
        }
        if let Some(mut own) = scope(k) {
            own["inputs"]["source"] = json!(below);
            if own["op"] == "mask" {
                let id = format!("matte{k}");
                let outline = format!("M{} 4L316 {}L300 176L6 170Z", 4 + k, 6 + k % 7);
                nodes[&id] = json!({"op": "path", "params": {"color": "#ffffff", "d": outline}});
                own["inputs"]["matte"] = json!(id);
            }
            below = format!("one{k}");
            nodes[&below] = own;
        }
        inside = Some(below);
    }
    let out = pile(&mut nodes, &[inside.unwrap()]);
    doc(&nodes, &out)
}

/// Whether all of `d` is drawn in one go, as it is planned by `r`.
fn one_scene(r: &mut Renderer, d: &Document) -> bool {
    r.prepare(d).unwrap();
    canvases(r) == 1 && r.plan().unwrap().groups.len() == 1
}

/// Groups in groups are one scene however deep, when all but a few of them are
/// just laid over what is below them.
#[test]
fn groups_in_groups_match() {
    let faded = |k: usize| match k % 8 {
        3 => Some(json!({"op": "opacity", "params": {"opacity": 0.8}})),
        6 => Some(json!({"op": "opacity", "params":
            {"opacity": {"keys": [{"t": 0, "v": 1, "ease": "linear"}, {"t": 1, "v": 0.6}]}}})),
        _ => None,
    };
    let d = groups(40, faded);
    assert!(one_scene(&mut renderer(true), &d));
    let (worst, off, report) = both(&d, 0.5, 4);
    assert!(report.mb_samples > 1);
    assert!(worst <= 8 && off < 60, "worst {worst}, {off} off by more than 4");
}

/// As many scopes in one another as one scene may have, each faded, changed or
/// cut as one, with what moves in all of them: by either painter.
#[test]
fn the_deepest_scopes_match() {
    let scope = |k: usize| match k % 3 {
        0 => json!({"op": "opacity", "params": {"opacity": 0.96}}),
        1 => json!({"op": "adjust", "params": {"exposure": 0.05}}),
        _ => json!({"op": "mask"}),
    };
    let deep = |n: usize| groups(n, |k| Some(scope(k)));
    let mut r = renderer(true);
    let most = (6..100).take_while(|&n| one_scene(&mut r, &deep(n))).last().unwrap();
    assert!((12..99).contains(&most), "{most} deep at most");
    for n in [most / 2, most - 1, most] {
        let d = deep(n);
        let (worst, off, report) = both(&d, 0.5, 4);
        assert!(report.mb_samples > 1);
        assert!(
            worst <= 8 && off < 60,
            "{n} deep: worst {worst}, {off} off by more than 4"
        );
        let (a, _) = renderer(true).render_rgba8(&d, 0.5).unwrap();
        let mut plain = renderer(true);
        plain.set_canvas_steps(false);
        let (b, _) = plain.render_rgba8(&d, 0.5).unwrap();
        let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max();
        assert!(worst <= Some(1), "{n} deep: {worst:?}");
    }
}

/// How many tiles of 16 by 16 texels `d` is painted in at `t`: by the steps
/// worked out for each of them, and those left over that needed too much for
/// that. Those take many times as long.
fn painted(d: &Document, t: f64) -> [u32; 2] {
    let mut r = renderer(true);
    r.prepare(d).unwrap();
    r.count_canvas_tiles().unwrap();
    let (_, report) = r.render_rgba8(d, t).unwrap();
    assert!(report.mb_samples > 1 && !report.by_layer);
    r.canvas_tiles()
}

/// Tiles of a frame.
const TILES: u32 = W.div_ceil(16) * H.div_ceil(16);

/// However deep a film's layers are in one another, faded, changed, cut or
/// blended as one: each tile is painted by its steps, and once. Leaving a few of
/// them to a painter that goes through everything at each texel is enough to
/// make a film several times slower, which no picture shows.
#[test]
fn scenes_deep_in_layers_are_painted_by_steps() {
    let scope = |k: usize| match k % 4 {
        0 => json!({"op": "opacity", "params": {"opacity": 0.96}}),
        1 => json!({"op": "mask"}),
        2 => json!({"op": "adjust", "params": {"exposure": 0.05}}),
        _ => json!({"op": "mask", "params": {"mode": "luma"}}),
    };
    for n in [4, 6, 9, 13, 17, 21] {
        let d = groups(n, |k| Some(scope(k)));
        assert!(one_scene(&mut renderer(true), &d), "{n} deep");
        assert_eq!(painted(&d, 0.5), [TILES, 0], "{n} deep");
    }
}

/// Two versions of a scene, one fading into the other, behind a window they are
/// both seen in.
fn two_versions(deep: usize) -> Document {
    let scope = |k: usize| match k % 3 {
        0 => json!({"op": "opacity", "params": {"opacity": 0.96}}),
        1 => json!({"op": "mask"}),
        _ => json!({"op": "adjust", "params": {"exposure": -0.05}}),
    };
    let one = groups(deep, |k| Some(scope(k)));
    let one: Value = serde_json::from_str(&one.to_json()).unwrap();
    let mut nodes = one["nodes"].clone();
    let day = one["output"].clone();
    let fade = json!({"keys": [{"t": 0, "v": 0.2, "ease": "linear"}, {"t": 1, "v": 0.8}]});
    nodes["night"] = json!({"op": "relight", "inputs": {"source": day}, "params": {"color": "#203060", "amount": 0.6}});
    nodes["both"] = json!({"op": "mix", "inputs": {"a": day, "b": "night"}, "params": {"t": fade}});
    nodes["pane"] = json!({"op": "path", "params": {"color": "#ffffff", "d": "M60 30L260 24L250 150L70 156Z"}});
    nodes["seen"] = json!({"op": "mask", "inputs": {"source": "both", "matte": "pane"}});
    nodes["glass"] = json!({"op": "blend", "inputs": {"fg": "seen", "bg": day}, "params": {"mode": "multiply"}});
    doc(&nodes, "glass")
}

/// A scene shown in two versions at once, and seen through itself, is painted
/// once and by its steps, and looks as it does layer by layer.
#[test]
fn a_scene_in_two_versions_is_painted_by_steps() {
    for deep in [4, 9] {
        let d = two_versions(deep);
        assert!(one_scene(&mut renderer(true), &d), "{deep} deep");
        assert_eq!(painted(&d, 0.5), [TILES, 0], "{deep} deep");
        let (worst, off, _) = both(&d, 0.5, 4);
        assert!(
            worst <= 8 && off < 60,
            "{deep} deep: worst {worst}, {off} off by more than 4"
        );
    }
}

/// The same frame drawn again is the same picture to the last bit, whatever the
/// GPU does first. (Tiles share masks, as the light on a shape looks for its
/// edges in the tiles around: where several asked for one at once, some got
/// another's now and then.)
#[test]
fn a_frame_is_the_same_each_time() {
    let mut film = polygons(43, 500, true);
    (film.format.width, film.format.height) = (1280, 720);
    let mut nodes: Value = serde_json::from_str(&film.to_json()).unwrap();
    let out = nodes["output"].as_str().unwrap().to_string();
    nodes["nodes"]["lit"] = json!({"op": "toon", "inputs": {"source": out},
        "params": {"angle": -120, "lit_width": 5, "shade_width": 9}});
    nodes["nodes"]["big"] = json!({"op": "transform", "inputs": {"source": "lit"}, "params": {"anchor": [160, 90],
        "position": {"keys": [{"t": 0, "v": [600, 340], "ease": "linear"}, {"t": 1, "v": [680, 380]}]}, "scale": 4}});
    nodes["output"] = json!("big");
    let film = Document::from_json(&nodes.to_string()).unwrap();
    let mut r = renderer(true);
    let (first, report) = r.render_rgba8(&film, 0.5).unwrap();
    assert!(canvases(&r) > 0 && report.mb_samples > 1);
    for k in 0..12 {
        // (Something else in between, so that it is drawn anew.)
        r.render_rgba8(&film, 0.2 + 0.05 * k as f64).unwrap();
        let (again, _) = r.render_rgba8(&film, 0.5).unwrap();
        let off = first.iter().zip(&again).filter(|(a, b)| a != b).count();
        assert_eq!(off, 0, "drawn {} times", k + 2);
    }
}

/// Blurred shapes are drawn side by side before they are blurred, those that
/// reach far out of the frame cut off at its edges: nothing of one shows in
/// the next one's picture.
#[test]
fn blurred_shapes_that_leave_the_frame_match() {
    for seed in 0..6 {
        let mut dice = Dice(83 + seed);
        let mut nodes = json!({});
        let mut layers = Vec::new();
        for i in 0..14 {
            // Over an edge or a corner of the frame, or all of it.
            let wide = [300.0, 2_000.0, 9_000.0, 40_000.0][i % 4];
            let edge = [dice.of(20.0, 300.0), dice.of(10.0, 170.0)];
            let side = |d: &mut Dice, at: f64| match (d.roll() * 3.0) as usize {
                0 => (at, at + wide),
                1 => (at - wide, at),
                _ => (at - wide, at + wide),
            };
            let ((x0, x1), (y0, y1)) = (side(&mut dice, edge[0]), side(&mut dice, edge[1]));
            let slant = dice.of(-30.0, 30.0);
            let d = format!(
                "M{x0} {y0}L{x1} {}L{} {y1}L{x0} {}Z",
                y0 + slant,
                x1 - slant,
                y1 - slant
            );
            let sharp = format!("p{i}");
            let mut p = json!({"d": d, "color": color(&mut dice)});
            if i % 3 == 0 {
                let by = [dice.of(-90.0, 90.0), dice.of(-60.0, 60.0)];
                p["position"] = json!({"keys": [{"t": 0, "v": [-by[0], -by[1]], "ease": "linear"}, {"t": 1, "v": by}]});
            }
            nodes[&sharp] = json!({"op": "path", "params": p});
            let radius = [1.5, 2.5, 5.0, 11.0, 30.0][(dice.roll() * 5.0) as usize % 5];
            let id = format!("b{i}");
            nodes[&id] = json!({"op": "blur", "inputs": {"source": sharp}, "params": {"radius": radius}});
            layers.push(id);
        }
        let out = pile(&mut nodes, &layers);
        let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 2);
        assert!(
            worst <= 4 && off < 100,
            "seed {seed}: worst {worst}, {off} off by more than 2"
        );
    }
}

/// The very last of a glow shows at the edge of the frame when all that glows is
/// past it: a frame that goes on there has the same.
#[test]
fn the_rim_of_a_glow_shows() {
    let wide = W + 64;
    for (radius, size) in [(8.0, 80.0), (16.0, 80.0), (40.0, 170.0)] {
        for past in 0..9 {
            let x = f64::from(W + past) + 3.0 * radius;
            let mut nodes = json!({
                "lamp": {"op": "path", "params": {"color": "#ffffff",
                    "d": format!("M{x} {}h{size}v{}h-{size}Z", 90.0 - size, 2.0 * size)}},
                "glow": {"op": "blur", "inputs": {"source": "lamp"}, "params": {"radius": radius}}});
            let mut layers = vec!["glow".to_string()];
            // (They go somewhere: what holds still is drawn farther than the frame.)
            for i in 0..12 {
                let keys = json!({"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 2, "v": [i * 9, 0]}]});
                let d = format!("M9 {}h9v9h-9Z", 9 + 12 * i);
                layers.push(format!("mote{i}"));
                nodes[&layers[i + 1]] = json!({"op": "path", "params": {"color": "#808080", "d": d, "position": keys}});
            }
            let out = pile(&mut nodes, &layers);
            nodes["bg"]["params"]["color"] = json!("#000000");
            let film = doc(&nodes, &out);
            let mut wider = film.clone();
            wider.format.width = wide;
            let draw = |d: &Document| {
                let mut r = renderer(true);
                let (picture, _) = r.render_rgba8(d, 0.5).unwrap();
                assert!(canvases(&r) > 0);
                picture
            };
            let (a, b) = (draw(&film), draw(&wider));
            let rows = a.chunks((W * 4) as usize).zip(b.chunks((wide * 4) as usize));
            let off = rows.filter(|(a, b)| *a != &b[..a.len()]).count();
            assert_eq!(off, 0, "rows of a blur of {radius} that is {past} px past the frame");
        }
    }
}

/// Glows that go somewhere, stretched and turned, over shapes and one another.
/// `end`: the alpha past where they end.
fn glows(end: f64) -> Document {
    let mut d = Dice(23);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..30 {
        let stops = match i % 4 {
            0 => json!([0, 1, 0.8, 0.5, 1, 1, 1, 0.8, 0.5, end]),
            // One with a hard edge,
            1 => json!([
                0, 0.5, 0.8, 1, 0.8, 0.6, 0.5, 0.8, 1, 0.8, 0.6, 0.5, 0.8, 1, end, 1, 0.5, 0.8, 1, end
            ]),
            2 => json!([0, 1, 1, 1, 1, 0.4, 1, 0.5, 0.5, 0.9, 0.7, 1, 0.5, 0.5, end]),
            // and one that has no end.
            _ if i == 15 => json!([0, 0.2, 0.6, 0.4, 0.3, 1, 0.2, 0.6, 0.4, 0.3, 1, 0.2, 0.6, 0.4, end]),
            _ => json!([0, 0.6, 0.4, 1, 0.6, 1, 0.9, 0.4, 1, end]),
        };
        let (steps, space) = ([0, 0, 0, 5, 2][i % 5], ["linear", "srgb"][i % 2]);
        let (glow, put, shape) = (format!("glow{i}"), format!("put{i}"), format!("shape{i}"));
        nodes[&glow] = json!({"op": "gradient", "params": {"kind": "radial", "stops": stops, "radius": d.of(6.0, 70.0),
            "center": [d.of(-20.0, 20.0), d.of(-20.0, 20.0)], "steps": steps, "space": space}});
        let (x, y) = (d.of(-20.0, W as f64 + 20.0), d.of(-20.0, H as f64 + 20.0));
        let to = [x + d.of(-60.0, 60.0), y + d.of(-60.0, 60.0)];
        let turn = d.of(0.0, 180.0) * (i / 4 % 2) as f64;
        nodes[&put] = json!({"op": "transform", "inputs": {"source": glow}, "params": {"anchor": [0, 0],
            "rotation": turn, "scale": [d.of(0.2, 2.0), d.of(0.2, 2.0)],
            "position": {"keys": [{"t": 0, "v": [x, y], "ease": "linear"}, {"t": 1, "v": to}]}}});
        nodes[&shape] = json!({"op": "path", "params": {"color": color(&mut d), "d": polygon(&mut d, 5, x, y, 9.0)}});
        layers.extend([put, shape]);
    }
    let out = pile(&mut nodes, &layers);
    doc(&nodes, &out)
}

/// A glow is looked at only as far as it goes. That is all of it, to its very
/// edge: next to nothing past it, which has no end, makes no difference.
#[test]
fn glows_are_whole() {
    let draw = |end: f64, blurs: bool, t: f64| {
        let mut film = glows(end);
        film.format.motion_blur = film.format.motion_blur.filter(|_| blurs);
        let mut r = renderer(true);
        let (picture, report) = r.render_rgba8(&film, t).unwrap();
        assert!(canvases(&r) > 0 && (report.mb_samples > 1) == blurs);
        picture
    };
    for (blurs, t) in [(true, 0.2), (true, 0.7), (false, 0.2), (false, 0.7)] {
        let (ends, endless) = (draw(0.0, blurs, t), draw(1e-7, blurs, t));
        let worst = ends.iter().zip(&endless).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(1), "t={t}, blur {blurs}: {worst:?}");
    }
}

/// Blurred lines, each of another width at every blur step.
fn widening() -> Document {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let mut dice = Dice(59);
    for i in 0..12 {
        let (y, wide) = (14 + 13 * i, 200 + 30 * i);
        let color = color(&mut dice);
        nodes[&format!("p{i}")] = json!({"op": "path", "params": {
            "d": format!("M30 {y}L290 {}", y + 10), "color": color,
            "stroke": {"keys": [{"t": 0, "v": [1], "ease": "linear"}, {"t": 1, "v": [wide]}]}}});
        let id = format!("b{i}");
        nodes[&id] = json!({"op": "blur", "inputs": {"source": format!("p{i}")}, "params": {"radius": 2.5}});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    doc(&nodes, &out)
}

/// Blurred shapes that are too many to be kept at once are drawn a blur step at
/// a time, and coarser where a step alone has too many.
#[test]
fn blurred_shapes_too_many_for_one_go_match() {
    let d = widening();
    let (a, report) = renderer(true).render_rgba8(&d, 0.2).unwrap();
    assert!(report.mb_samples > 3, "{} blur steps", report.mb_samples);
    // Texels wide and tall that all of them have room in, those of one step
    // have, not even those have.
    for (widest, most) in [(2048, 0), (768, 1), (384, 12)] {
        let mut small = renderer(true);
        small.set_canvas_softs(widest);
        let (b, _) = small.render_rgba8(&d, 0.2).unwrap();
        let off: Vec<u32> = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y).into()).collect();
        let worst = off.iter().max().unwrap();
        let mean = f64::from(off.iter().sum::<u32>()) / off.len() as f64;
        assert!(
            *worst <= most && mean < 0.5,
            "{widest} texels: worst {worst}, {mean:.3} on average"
        );
    }
}

/// A frame of a canvas is the same whichever frames were drawn before.
#[test]
fn a_canvas_does_not_depend_on_the_frames_before() {
    let mut d = Dice(11);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..20 {
        let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
        let r = d.of(8.0, 60.0);
        let p = json!({"d": format!("M{x} {y}c{r} {} {r} {r} 0 {r}Z", -r), "color": color(&mut d)});
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let pile = pile(&mut nodes, &layers);
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": pile}, "params": {
        "scale": {"keys": [{"t": 0, "v": [3.0], "ease": "linear"}, {"t": 1, "v": [0.5]}]}}});
    let d = doc(&nodes, "cam");
    let (alone, _) = renderer(true).render_rgba8(&d, 0.5).unwrap();
    let mut going = renderer(true);
    for k in 0..8 {
        going.render_rgba8(&d, 0.1 + 0.05 * k as f64).unwrap();
    }
    let (after, _) = going.render_rgba8(&d, 0.5).unwrap();
    assert_eq!(alone, after);
}

/// Squares all over ten frames and more, `wide` times two px.
fn all_over(nodes: &mut Value, seed: u64, n: usize, wide: f64) -> String {
    let mut d = Dice(seed);
    let mut layers = Vec::new();
    for i in 0..n {
        let at = [d.of(0.0, 1000.0), d.of(0.0, 600.0)];
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": {"color": color(&mut d), "position": at,
            "d": format!("M{0} {0}L{wide} {0}L{wide} {wide}L{0} {wide}Z", -wide)}});
        layers.push(id);
    }
    pile(nodes, &layers)
}

/// A scene that holds still is drawn once, for as long as the camera reads the
/// same texture of it: what was past the edge of what it read at first is there as
/// it comes to it. (This one looks through a swirl, so it isn't in the scene, and
/// backs away from the upper left corner: only the right and the lower edge go on.)
#[test]
fn a_still_scene_has_what_a_camera_comes_to() {
    let mut nodes = json!({});
    let out = all_over(&mut nodes, 5, 220, 3.0);
    nodes["swirl"] = json!({"op": "twirl", "inputs": {"source": out}, "params": {"radius": 40, "angle": 60}});
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": "swirl"}, "params": {"anchor": [0, 0], "position": [0, 0],
        "scale": {"keys": [{"t": 0, "v": [1.0], "ease": "linear"}, {"t": 1, "v": [0.6]}]}}});
    let film = doc(&nodes, "cam");
    let mut sharp = film.clone();
    sharp.format.motion_blur = None;
    for (d, blurred) in [(film, true), (sharp, false)] {
        let mut export = renderer(true);
        let mut kept = 0;
        for k in 0..24 {
            let t = 0.1 + k as f64 / 30.0;
            let (drawn, report) = export.render_rgba8(&d, t).unwrap();
            assert!(canvases(&export) > 0 && (report.mb_samples > 1) == blurred);
            kept += report.groups_cached;
            let (alone, _) = renderer(true).render_rgba8(&d, t).unwrap();
            let off = drawn.iter().zip(&alone).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "frame at {t}, blurred: {blurred}");
        }
        assert!(kept > 6, "drawn anew at nearly every frame, blurred: {blurred}");
    }
}

/// A scene before a camera that stands between two moves, from frame 9 to 21, and
/// from 30 on (under a swirl, so the frame isn't the scene).
fn a_camera_that_stands() -> Document {
    let mut nodes = json!({});
    let out = all_over(&mut nodes, 6, 160, 5.0);
    let keys = [(0.0, 400), (0.3, 340), (0.7, 340), (1.0, 300)].map(|(t, x)| json!({"t": t, "v": [x, 200]}));
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": out}, "params": {"anchor": {"keys": keys}}});
    nodes["swirl"] = json!({"op": "twirl", "inputs": {"source": "cam"}, "params": {"radius": 60, "angle": 80}});
    doc(&nodes, "swirl")
}

/// Nor is a scene drawn again that could be another one and isn't. It looks as if
/// it were.
#[test]
fn a_scene_that_is_as_it_was_is_not_drawn_again() {
    let film = a_camera_that_stands();
    let mut sharp = film.clone();
    sharp.format.motion_blur = None;
    for d in [film, sharp] {
        let (mut export, mut anew) = (renderer(true), renderer(true));
        anew.set_skip_redundant(false);
        let (mut kept, mut held) = (Vec::new(), Vec::new());
        for k in 0..36 {
            let t = k as f64 / 30.0;
            let (drawn, report) = export.render_rgba8(&d, t).unwrap();
            assert!(canvases(&export) > 0);
            kept.extend((report.groups_cached > 0).then_some(k));
            held.extend((export.canvases_held() > 0).then_some(k));
            assert!(drawn == anew.render_rgba8(&d, t).unwrap().0, "frame {k} is another one");
            assert_eq!(anew.canvases_held(), 0);
        }
        // (What is as it was in the last frame is held on to, for the one after
        // that.)
        let still = |k: &usize| (11..=21).contains(k) || *k >= 32;
        assert!(kept.iter().all(still) && kept.len() >= 12, "kept at {kept:?}");
        // (Nor is it looked at to know that, from the second frame on at which
        // nothing moves while the shutter is open.)
        let of: Vec<usize> = (11..21).chain(32..36).collect();
        assert_eq!(held, of);
    }
}

/// `n` leaves on stalks, side by side, turned by `sway` (a param).
fn leaves(nodes: &mut Value, name: &str, n: usize, sway: &Value) -> String {
    let mut top = String::new();
    for i in 0..n {
        let (id, x) = (format!("{name}{i}"), 8 * i as i64 - 4 * n as i64);
        let color = ["#3d6b33", "#5a8f4a", "#c8b45a"][i % 3];
        nodes[&id] = json!({"op": "path", "params": {"color": color, "rotation": sway,
            "d": format!("M{x} 0c-9 -14 {} -30 4 -44c9 12 8 30 0 44Z", i % 5)}});
        let below = std::mem::replace(&mut top, id);
        if i > 0 {
            let both = format!("{name}{i}_on");
            nodes[&both] = json!({"op": "over", "inputs": {"fg": top, "bg": below}});
            top = both;
        }
    }
    top
}

/// What isn't worked out again as nothing in it changes is what it would be, however
/// it is that nothing does and whatever goes on around it: a window that ends, a loop,
/// a param that is written as if it moved, a light that wanders or flickers, one over a
/// camera that drifts and turns.
#[test]
fn what_holds_still_is_what_it_would_be() {
    let keys = |of: &[(f64, Value)]| -> Value {
        let all: Vec<Value> = of
            .iter()
            .map(|(t, v)| json!({"t": t, "v": v, "ease": "linear"}))
            .collect();
        json!({"keys": all})
    };
    let still = json!(4);
    let gust = keys(&[(0.2, json!(0)), (0.4, json!(12)), (0.7, json!(12)), (0.8, json!(3))]);
    let mut nodes = json!({"sky": {"op": "gradient", "params": {"kind": "linear", "a": "#a8c8e0", "b": "#f0e0c0",
        "start": [0, 0], "end": [0, 180]}}});
    // Six kinds of plants. One moves for a while, one is written as if it did, one has
    // a window, one goes round, one is lit from its side, one by a fire.
    let mut plants = Vec::new();
    for (k, sway) in [&gust, &json!({"expr": "4 + 0 * t"}), &still, &still, &still, &still]
        .into_iter()
        .enumerate()
    {
        let mut top = leaves(&mut nodes, &format!("p{k}l"), 12 + k, sway);
        let (id, timing, light) = (format!("p{k}"), &mut Value::Null, &mut Value::Null);
        match k {
            2 => *timing = json!({"in": 0.25, "out": 0.8}),
            3 => {
                nodes["round"] = json!({"op": "transform", "inputs": {"source": top}, "timing": {"loop": 0.5},
                    "params": {"skew": keys(&[(0.0, json!(0)), (0.1, json!(9)), (0.2, json!(0))])}});
                top = "round".into();
            }
            4 => {
                let turn = keys(&[(0.3, json!(-40)), (0.5, json!(30))]);
                *light = json!({"angle": turn, "lit_width": 3, "shade_width": 5});
            }
            5 => *light = json!({"kind": "point", "light": [0, 10], "flicker": 0.6, "lit_width": 4}),
            _ => {}
        }
        if !light.is_null() {
            nodes[format!("lit{k}")] = json!({"op": "toon", "inputs": {"source": top}, "params": light});
            top = format!("lit{k}");
        }
        nodes[&id] = json!({"op": "instances", "inputs": {"source": top}, "params": {"count": 12, "seed": k,
            "scatter": [10, 50, 300, 130], "scale": [0.5, 1.1]}});
        if !timing.is_null() {
            nodes[&id]["timing"] = timing.clone();
        }
        plants.push(id);
    }
    // One that goes somewhere else, copies and all, after a rest.
    nodes["p1"]["params"]["scatter"] = keys(&[(0.5, json!([10, 50, 300, 130])), (0.6, json!([0, 70, 200, 60]))]);
    let field = pile(&mut nodes, &plants);
    let field = {
        nodes["on_sky"] = json!({"op": "over", "inputs": {"fg": field, "bg": "sky"}});
        "on_sky"
    };
    // A camera that drifts, stands, and turns as it comes closer, and the light over
    // all of it.
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": field}, "params": {"anchor": [160, 90],
        "position": keys(&[(0.0, json!([150, 90])), (0.3, json!([160, 90])), (0.6, json!([160, 90])), (1.0, json!([170, 94]))]),
        "rotation": keys(&[(0.75, json!(0)), (1.0, json!(6))]),
        "scale": keys(&[(0.65, json!([1.0])), (1.0, json!([1.1]))])}});
    nodes["lit"] = json!({"op": "toon", "inputs": {"source": "cam"},
        "params": {"angle": -50, "lit_width": 2, "shade_width": 4}});
    let film = doc(&nodes, "lit");
    let mut sharp = film.clone();
    sharp.format.motion_blur = None;
    for (d, budget) in [(&film, None), (&sharp, None), (&sharp, Some(100 << 10))] {
        let (mut export, mut anew) = (renderer(true), renderer(true));
        budget.into_iter().for_each(|b| export.set_slot_budget(b));
        anew.set_skip_redundant(false);
        let mut held = 0;
        for k in 0..32 {
            let t = k as f64 / 30.0;
            let (drawn, _) = export.render_rgba8(d, t).unwrap();
            held += export.canvases_held();
            let now = anew.render_rgba8(d, t).unwrap().0;
            let off = drawn.iter().zip(&now).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "frame {k} (budget {budget:?})");
        }
        // (There are seven: the plants and all of it.)
        assert!(held > 100, "only {held} were not looked at again");
        // (Nor does it depend on which frames were drawn before it.)
        for k in [3, 25, 12, 13, 31, 0] {
            let t = k as f64 / 30.0;
            let (after, _) = export.render_rgba8(d, t).unwrap();
            assert!(after == renderer(true).render_rgba8(d, t).unwrap().0, "frame {k}");
        }
    }
}

/// Solids that turn, each in a picture of its own, over shapes; every third
/// is blurred.
fn solids(n: usize) -> Document {
    let mut d = Dice(29);
    let mut nodes = json!({"eye": {"op": "camera", "params": {"view": "isometric", "height": 10}},
        "sun": {"op": "light", "params": {"direction": [-0.3, 1, 0.5]}}});
    let mut layers = Vec::new();
    for i in 0..n {
        let (block, solid, soft, shape) = (
            format!("block{i}"),
            format!("solid{i}"),
            format!("soft{i}"),
            format!("shape{i}"),
        );
        let at = [d.of(-6.0, 6.0), d.of(-4.0, 1.0), d.of(-2.0, 2.0)];
        let turn =
            json!({"keys": [{"t": 0, "v": [0, 0, 0], "ease": "linear"}, {"t": 1, "v": [0, d.of(20.0, 300.0), 0]}]});
        nodes[&block] = json!({"op": "mesh", "params": {"primitive": "cube", "scale": d.of(1.0, 3.0), "position": at,
            "rotation": turn, "color": color(&mut d)}});
        nodes[&solid] = json!({"op": "render3d", "params": {"shadows": i % 2 == 0},
            "inputs": {"camera": "eye", "sun": "sun", "block": block}});
        nodes[&soft] = json!({"op": "blur", "inputs": {"source": solid}, "params": {"radius": 3}});
        let (x, y) = (d.of(0.0, W as f64), d.of(0.0, H as f64));
        nodes[&shape] = json!({"op": "path", "params": {"color": color(&mut d), "d": polygon(&mut d, 5, x, y, 40.0)}});
        layers.extend([shape, if i % 3 == 2 { soft } else { solid }]);
    }
    let out = pile(&mut nodes, &layers);
    doc(&nodes, &out)
}

/// The GPU draws side by side what needs nothing of each other. A picture says
/// nothing of that, nor of how much memory it had to do so.
#[test]
fn nobody_can_tell_what_was_drawn_side_by_side() {
    let scenes = [
        polygons(3, 60, true),
        glows(0.0),
        full_of_pictures(12),
        solids(9),
        random(103),
        random(QUADS + 21),
        // (Drawn a blur step at a time, each where the one before it was.)
        widening(),
    ];
    for (k, d) in scenes.iter().enumerate() {
        for whole in [true, false] {
            let film = |order: Order, apart: u64| {
                let mut r = renderer(whole);
                r.device().set_order(order);
                r.set_apart(apart);
                r.set_canvas_softs(if k == 6 { 768 } else { 16384 });
                [0.5, 1.2, 0.53].map(|t| r.render_rgba8(d, t).unwrap().0)
            };
            let in_turn = film(Order::InTurn, 0);
            for (order, apart) in [
                (Order::Together, 0),
                (Order::Backwards, 200 << 10),
                (Order::Backwards, 32 << 20),
            ] {
                let same = film(order, apart) == in_turn;
                assert!(same, "scene {k} (canvases: {whole}), {order:?}, {apart} bytes apart");
            }
        }
    }
}

/// A frame that is timed when only the one before it was drawn is given what that
/// showed, as it is in an export.
#[test]
fn a_frame_takes_from_the_one_before_it_what_it_does_in_an_export() {
    let film = a_camera_that_stands();
    let frame = |r: &mut Renderer, k: usize| r.render_rgba8(&film, k as f64 / 30.0).unwrap();
    for run_up in [false, true] {
        let mut r = renderer(true);
        frame(&mut r, 2);
        r.set_run_up(run_up);
        frame(&mut r, 14);
        r.set_run_up(false);
        let (picture, report) = frame(&mut r, 15);
        assert_eq!(report.groups_cached > 0, run_up);
        assert!(picture == frame(&mut renderer(true), 15).0);
    }
}

/// Nor is a sheet that copies are stamped from, for as long as a camera that closes
/// in on them takes them from the same one: the light on all of it is the same, too.
#[test]
fn a_sheet_of_copies_is_not_drawn_again_as_a_camera_closes_in() {
    let mut nodes = json!({"blade0": {"op": "path", "params": {"d": "M0 0L0 -34", "stroke": 3, "color": "#3d6b33"}}});
    let mut tuft = "blade0".to_string();
    for i in 1..12 {
        let (x, up) = (4 * i - 24, 30 + 7 * i % 5);
        nodes[&format!("blade{i}")] = json!({"op": "path", "params": {"color": "#5a8f4a",
            "d": format!("M0 0c-9 -14 {x} -{up} {x} -{up}c4 10 9 20 0 {up}Z")}});
        nodes[&format!("tuft{i}")] = json!({"op": "over", "inputs": {"fg": format!("blade{i}"), "bg": tuft}});
        tuft = format!("tuft{i}");
    }
    nodes["field"] = json!({"op": "instances", "inputs": {"source": tuft},
        "params": {"count": 60, "scatter": [0, 20, 320, 160], "scale": [0.6, 1.0], "seed": 4}});
    let out = pile(&mut nodes, &["field".to_string()]);
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": out}, "params": {"anchor": [160, 90],
        "scale": {"keys": [{"t": 0, "v": [1.0], "ease": "linear"}, {"t": 2, "v": [1.1]}]}}});
    nodes["lit"] = json!({"op": "toon", "inputs": {"source": "cam"},
        "params": {"angle": -40, "lit_width": 3, "shade_width": 5}});
    let film = doc(&nodes, "lit");
    // (What a frame takes besides doesn't count: the sheet is 128 KiB of the 900
    // that its layers hold.)
    for (budget, times) in [(None, 6), (Some(200 << 10), 6), (Some(100 << 10), 0)] {
        let (mut r, mut anew) = (renderer(true), renderer(true));
        budget.into_iter().for_each(|b| r.set_slot_budget(b));
        anew.set_skip_redundant(false);
        let mut kept = 0;
        for k in 0..8 {
            let t = 0.5 + k as f64 / 30.0;
            let (drawn, report) = r.render_rgba8(&film, t).unwrap();
            kept += usize::from(report.groups_cached > 0);
            assert!(
                drawn == anew.render_rgba8(&film, t).unwrap().0,
                "frame {k} is another one"
            );
        }
        assert!(canvases(&r) > 0);
        assert_eq!(
            kept, times,
            "frames that took the sheet as it was, of 8 (budget {budget:?})"
        );
    }
}

/// What is nowhere near the frame is left out of a canvas, without motion blur
/// (drafts, single frames) as with it: that takes no part of what drawing it
/// takes, which no picture shows.
#[test]
fn what_is_off_the_frame_is_left_out() {
    let mut nodes = json!({});
    let out = all_over(&mut nodes, 7, 300, 4.0);
    // (It moves on, so it is another picture at every frame.)
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": out}, "params": {
        "position": {"keys": [{"t": 0, "v": [160, 90], "ease": "linear"}, {"t": 1, "v": [-140, 0]}]}}});
    let film = doc(&nodes, "cam");
    let mut sharp = film.clone();
    sharp.format.motion_blur = None;
    let layers = |d: &Document| {
        let mut r = renderer(true);
        let (picture, _) = r.render_rgba8(d, 0.5).unwrap();
        (r.canvas_layers(), picture)
    };
    // (A tenth of them is on it.)
    let (n, _) = layers(&film);
    assert!((10..60).contains(&n), "{n} layers");
    let (worst, off, _) = both(&film, 0.5, 1);
    assert!(worst <= 2 && off < 60, "worst {worst}, {off} off by more than 1");
    let (n, picture) = layers(&sharp);
    assert!((10..60).contains(&n), "{n} layers without blur");
    let (one_by_one, _) = renderer(false).render_rgba8(&sharp, 0.5).unwrap();
    let worst = picture.iter().zip(&one_by_one).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(worst <= Some(2), "without blur: worst {worst:?}");
}

/// Blurred shapes are drawn several at once, then kept from frame to frame side
/// by side in one picture, which is larger the more of them there were: a frame
/// is the same to the last bit wherever they were drawn and are kept, so that
/// several workers draw the film that one draws.
#[test]
fn blurred_shapes_do_not_depend_on_the_frames_before() {
    const EARLY: usize = 14;
    const ALL: usize = 80;
    let mut d = Dice(29);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..ALL {
        // (The first ones, which are gone later on, are longer than what the
        // others are kept in is wide.)
        let early = i < EARLY;
        let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
        let (w, h) = match early {
            true => (d.of(8_000.0, 9_000.0), d.of(9.0, 30.0)),
            false => (d.of(30.0, 90.0), d.of(20.0, 80.0)),
        };
        let radius = if early { 2.5 } else { d.of(2.5, 8.0) };
        let blob = format!("M{} {}c{w} {} {w} {h} 0 {h}Z", -w / 2.0, -h / 2.0, -h / 3.0);
        let still = i % 6 != 0;
        let by = d.of(60.0, 160.0);
        let position = match still {
            true => json!([x, y]),
            false => json!({"keys": [{"t": 0, "v": [x - by, y], "ease": "linear"}, {"t": 1, "v": [x + by, y + 20.0]}]}),
        };
        let mut p = json!({"d": blob, "color": color(&mut d), "position": position});
        if i % 5 == 1 {
            (p["texture"], p["texture_amount"]) = (json!("grain"), json!(0.8));
        }
        let (shape, soft) = (format!("p{i}"), format!("b{i}"));
        nodes[&shape] = json!({"op": "path", "params": p});
        nodes[&soft] = json!({"op": "blur", "inputs": {"source": shape}, "params": {"radius": radius}});
        layers.push(soft);
    }
    let out = pile(&mut nodes, &layers);
    for i in 0..ALL {
        // (The others come a few at a time.)
        let window = if i < EARLY {
            json!({"out": 0.5})
        } else {
            json!({"in": 0.1 * (i % 5) as f64})
        };
        nodes[format!("over{i}")]["timing"] = window;
    }
    let film = doc(&nodes, &out);
    let mut going = renderer(true);
    for k in 0..6 {
        going.render_rgba8(&film, 0.05 + 0.08 * k as f64).unwrap();
    }
    let exactly = |r: &mut Renderer, t| r.render_readback(&film, t, Readback::LinearHalf, false).unwrap();
    for t in [0.6, 0.65, 0.9] {
        let (after, report) = exactly(&mut going, t);
        assert!(canvases(&going) > 0 && report.mb_samples > 1);
        let (alone, _) = exactly(&mut renderer(true), t);
        let off = after.iter().zip(&alone).filter(|(a, b)| a != b).count();
        assert_eq!(off, 0, "at {t}");
    }
}

/// One that is wider than what those before it are kept in is whole. (Here its
/// right end shows, once small ones are gone. It is drawn twice as fine as the
/// frame.)
#[test]
fn a_blurred_shape_wider_than_those_before_it_is_whole() {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..13 {
        let (d, color) = match i {
            12 => ("M-2700 60h3000v50h-3000z".to_string(), "#802010"),
            i => (format!("M{} 9h15v20h-15z", 25 * i), "#204080"),
        };
        nodes[format!("p{i}")] = json!({"op": "path", "params": {"d": d, "color": color}});
        nodes[format!("b{i}")] =
            json!({"op": "blur", "inputs": {"source": format!("p{i}")}, "params": {"radius": 1.5}});
        layers.push(format!("b{i}"));
    }
    let out = pile(&mut nodes, &layers);
    for i in 0..13 {
        nodes[format!("over{i}")]["timing"] = if i == 12 {
            json!({"in": 0.5})
        } else {
            json!({"out": 0.5})
        };
    }
    let film = doc(&nodes, &out);
    let mut going = renderer(true);
    going.render_rgba8(&film, 0.2).unwrap();
    let (after, _) = going.render_rgba8(&film, 1.0).unwrap();
    assert!(canvases(&going) > 0);
    let (alone, _) = renderer(true).render_rgba8(&film, 1.0).unwrap();
    assert!(after == alone);
    // (Along its middle.)
    let at = |x: u32| &after[(85 * W + x) as usize * 4..][..4];
    assert_eq!(at(100), at(280));
    assert_ne!(at(280), at(315));
}

/// `n` curved shapes around the frame, each a color of its own, one over the
/// other with the words `text` going across them, one after another: a canvas
/// drawn blur step by step. Returns the top layer.
fn curves(nodes: &mut Value, d: &mut Dice, name: &str, n: usize, text: &str) -> String {
    let mut below = String::new();
    for i in 0..n {
        let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
        let r = d.of(6.0, 40.0);
        let p = json!({"d": format!("M{x} {y}c{r} {} {r} {r} 0 {r}c{} 0 {} {} 0 {}Z", -r, -r, -r, -r, -r),
            "color": color(d)});
        let shape = format!("{name}{i}");
        nodes[&shape] = json!({"op": "path", "params": p});
        below = match i {
            0 => shape,
            _ => {
                let layer = format!("{name}_over{i}");
                nodes[&layer] = json!({"op": "over", "inputs": {"fg": shape, "bg": below}});
                layer
            }
        };
        if i == n / 2 {
            let words = format!("{name}_words");
            nodes[&words] = json!({"op": "text", "params": {"text": text, "size": 40, "color": "#ffffff", "reveal": 2.5,
                "position": {"keys": [{"t": 0, "v": [10, 90], "ease": "linear"}, {"t": 1, "v": [290, 90]}]}}});
            let layer = format!("{name}_over_words");
            nodes[&layer] = json!({"op": "over", "inputs": {"fg": words, "bg": below}});
            below = layer;
        }
    }
    below
}

/// Frames drawn one after another, as an export draws them, are the frames
/// drawn alone, whatever the canvases put on the GPU in between. Here they are
/// drawn blur step by step, side by side, so each is drawn between two steps
/// of the others; and their lines have little room, so that one of them often
/// puts them all in anew there.
#[test]
fn frames_drawn_in_turn_are_the_frames_drawn_alone() {
    let mut d = Dice(71);
    let mut nodes = json!({"bg": {"op": "solid", "params": {"color": "#c8b890"}}});
    let mut below = "bg".to_string();
    for (i, (shapes, from, to)) in [(12, 3.0, 0.6), (30, 0.7, 2.5), (20, 1.5, 0.4)].into_iter().enumerate() {
        let top = curves(&mut nodes, &mut d, &format!("s{i}_"), shapes, "words");
        let zoom = json!({"keys": [{"t": 0, "v": [from], "ease": "linear"}, {"t": 1, "v": [to]}]});
        let (cam, soft, layer) = (format!("cam{i}"), format!("soft{i}"), format!("layer{i}"));
        nodes[&cam] = json!({"op": "transform", "inputs": {"source": top}, "params": {"scale": zoom}});
        // (Each a canvas of its own.)
        nodes[&soft] = json!({"op": "blur", "inputs": {"source": cam}, "params": {"radius": 1}});
        nodes[&layer] = json!({"op": "over", "inputs": {"fg": soft, "bg": below}});
        below = layer;
    }
    let film = doc(&nodes, &below);
    let mut export = renderer(true);
    export.set_sequential(true);
    export.set_canvas_heap(64);
    for k in 0..20 {
        let t = 0.1 + k as f64 / 30.0;
        let (drawn, report) = export.render_rgba8(&film, t).unwrap();
        assert!(canvases(&export) >= 3, "three canvases");
        assert!(report.mb_samples > 1);
        let (alone, _) = renderer(true).render_rgba8(&film, t).unwrap();
        let worst = drawn.iter().zip(&alone).map(|(x, y)| x.abs_diff(*y)).max();
        assert_eq!(worst, Some(0), "frame at {t}");
    }
}

/// A canvas that reads something blurred step by step is drawn step by step
/// with it.
#[test]
fn a_moving_picture_on_a_canvas_matches() {
    let mut d = Dice(23);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..12 {
        let (x, y) = (d.of(0.0, 320.0), d.of(0.0, 180.0));
        let p = json!({"d": polygon(&mut d, 5, 0.0, 0.0, 50.0), "color": color(&mut d),
            "position": {"keys": [{"t": 0, "v": [x, y], "ease": "linear"}, {"t": 1, "v": [x + 200.0, y]}]}});
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    nodes["words"] = json!({"op": "text", "params": {"text": "winter", "size": 50, "color": "#ffffff", "reveal": 4.5,
        "position": {"keys": [{"t": 0, "v": [20, 90], "ease": "linear"}, {"t": 1, "v": [300, 90]}]}}});
    layers.insert(6, "words".into());
    let out = pile(&mut nodes, &layers);
    let d = doc(&nodes, &out);
    let (worst, off, report) = both(&d, 0.5, 2);
    assert!(report.mb_samples > 1);
    assert!(worst <= 4 && off < 200, "worst {worst}, {off} off by more than 2");
}

/// A film of two shots with a glow each, and words over them that move now and then:
/// each shot is drawn once, and what the film shows is its picture.
#[test]
fn a_film_shows_the_pictures_its_glows_are_made_of() {
    let mut dice = Dice(71);
    let mut nodes = json!({});
    for (shot, moving) in [("a", true), ("b", false)] {
        let mut below = format!("{shot}_bg");
        nodes[&below] = json!({"op": "solid", "params": {"color": &color(&mut dice)[..7]}});
        for i in 0..80 {
            let (x, y) = (dice.of(0.0, W as f64), dice.of(0.0, H as f64));
            let to = match moving && i % 3 == 0 {
                true => [x + dice.of(-200.0, 200.0), y + dice.of(-90.0, 90.0)],
                false => [x, y],
            };
            let p = json!({"d": polygon(&mut dice, 5, 0.0, 0.0, 30.0), "color": color(&mut dice),
                "position": {"keys": [{"t": 0, "v": [x, y], "ease": "linear"}, {"t": 1, "v": to}]}});
            let (id, over) = (format!("{shot}_p{i}"), format!("{shot}_o{i}"));
            nodes[&id] = json!({"op": "path", "params": p});
            nodes[&over] = json!({"op": "over", "inputs": {"fg": id, "bg": below}});
            below = over;
        }
        let [soft, lit] = ["soft", "lit"].map(|k| format!("{shot}_{k}"));
        nodes[&soft] = json!({"op": "blur", "inputs": {"source": below}, "params": {"radius": 9}});
        nodes[&lit] = json!({"op": "blend", "params": {"mode": "add", "opacity": 0.2},
            "inputs": {"fg": soft, "bg": below}});
    }
    nodes["film"] = json!({"op": "sequence", "items": [
        {"id": "a", "source": "a_lit", "duration": 1}, {"id": "b", "source": "b_lit", "duration": 1}]});
    let pops = |from: f64, x: f64| {
        json!({"d": "M-60 -20H60V20H-60Z", "color": "#f4f0e0", "position": [x, 90],
            "scale": {"keys": [{"t": from, "v": 0.5, "ease": "linear"}, {"t": from + 0.2, "v": 1.2}]}})
    };
    nodes["word"] = json!({"op": "path", "params": pops(0.4, 100.0)});
    nodes["next"] = json!({"op": "path", "params": pops(1.4, 200.0)});
    nodes["words"] = json!({"op": "over", "inputs": ["film", "word", "next"]});
    let d = doc(&nodes, "words");
    let mut film = renderer(true);
    // (Only the shot moves; the word, too; the cut to one that holds still; a word; nothing.)
    for (t, steps) in [(0.2, true), (0.5, true), (1.0, false), (1.5, true), (1.8, false)] {
        let (worst, off, report) = both(&d, t, 2);
        assert_eq!(report.mb_samples > 1, steps, "at {t}");
        let (alone, _) = renderer(true).render_rgba8(&d, t).unwrap();
        if t == 0.5 {
            // The word and the shot move together. The glow is made once,
            // from the averaged shot. Only where the word's edge crosses
            // something moving can the two averages disagree appreciably.
            assert_eq!(report.mb_once, 1);
            assert!(worst <= 18 && off < 80, "worst {worst}, {off} off by more than 2");
            let exact = averaged(&d, t, report.mb_samples);
            for (i, (a, b)) in alone.iter().zip(exact).enumerate() {
                let x = (i / 4 % W as usize).abs_diff(100);
                let y = (i / 4 / W as usize).abs_diff(90);
                let edge = x.abs_diff(51) <= 3 && y <= 19 || y.abs_diff(17) <= 2 && x <= 54;
                assert!(edge || a.abs_diff(b) <= 4, "off the word at {x}, {y}");
            }
        } else {
            assert!(
                worst <= 4 && off < 40,
                "at {t}: worst {worst}, {off} off by more than 2"
            );
        }
        let (drawn, _) = film.render_rgba8(&d, t).unwrap();
        assert!(alone == drawn, "after other frames, at {t}");
    }
    // The shots' canvases, and the film's.
    assert_eq!(canvases(&film), 3);
    let plan = film.plan().unwrap();
    let paths = plan.nodes.iter().filter(|n| n.def.name == "path").count();
    assert_eq!(paths, 0, "layers of their own");
}

/// The second shot of a film: it cuts to a scene whose camera goes past a soft light,
/// and has a glow. That scene is a canvas of its own for the moment of the cut, and
/// part of the shot's: on both the light is where the camera has it at that time of
/// the shot.
#[test]
fn a_soft_light_is_where_the_camera_of_its_shot_is() {
    let mut dice = Dice(79);
    let mut nodes = json!({});
    // (Of several things: a picture.)
    for (id, d) in [("beam", "M90 20h60l40 120h-60z"), ("lamp", "M200 30h50v50h-50z")] {
        nodes[id] = json!({"op": "path", "params": {"d": d, "color": "#807050"}});
    }
    nodes["both"] = json!({"op": "over", "inputs": {"fg": "beam", "bg": "lamp"}});
    nodes["light"] = json!({"op": "blur", "inputs": {"source": "both"}, "params": {"radius": 8}});
    for scene in ["a", "b"] {
        nodes[scene] = json!({"op": "solid", "params": {"color": "#405060"}});
        let mut layers = vec![scene.to_string()];
        for i in 0..40 {
            let (x, y) = (dice.of(0.0, W as f64), dice.of(0.0, H as f64));
            let id = format!("{scene}{i}");
            let d = polygon(&mut dice, 5, x, y, 24.0);
            nodes[&id] = json!({"op": "path", "params": {"d": d, "color": color(&mut dice)}});
            layers.push(id);
        }
        if scene == "b" {
            layers.insert(30, "light".into());
        }
        nodes[format!("{scene}_all")] = json!({"op": "over", "inputs": layers});
    }
    let goes = json!({"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 1, "v": [-80, 30]}]});
    let more = json!({
        "placed": {"op": "transform", "inputs": {"source": "b_all"}, "params": {"position": goes, "anchor": [0, 0]}},
        "cut": {"op": "transition", "inputs": {"a": "a_all", "b": "placed"},
            "params": {"kind": "crossfade", "at": 0.2, "duration": 0.001}},
        "glow": {"op": "blur", "inputs": {"source": "cut"}, "params": {"radius": 9}},
        "shot": {"op": "blend", "params": {"mode": "add", "opacity": 0.2}, "inputs": {"fg": "glow", "bg": "cut"}},
        "film": {"op": "sequence", "items": [
            {"id": "a", "source": "a_all", "duration": 0.75}, {"id": "b", "source": "shot", "duration": 1.25}]},
    });
    nodes.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    let d = doc(&nodes, "film");
    for t in [1.0, 1.3, 1.7] {
        let (worst, off, _) = both(&d, t, 2);
        assert!(
            worst <= 4 && off < 40,
            "at {t}: worst {worst}, {off} off by more than 2"
        );
    }
}

/// A coast of `n` curves around (x, y).
fn coast(d: &mut Dice, n: usize, x: f64, y: f64, size: f64) -> String {
    let mut at = |i: usize, near: f64| {
        let a = std::f64::consts::TAU * i as f64 / (2 * n) as f64;
        let r = size * near * d.of(0.8, 1.0);
        format!("{:.2} {:.2}", x + r * a.cos(), y + r * a.sin())
    };
    let first = at(0, 1.0);
    let mut s = format!("M{first}");
    for i in 0..n {
        s += &format!("Q{} ", at(2 * i + 1, 1.05));
        s += &if i + 1 == n { first.clone() } else { at(2 * i + 2, 1.0) };
    }
    s + "Z"
}

/// A world far larger than the frame, whose lines keep their width while a camera
/// closes in on a place in it: only what is seen of it is cut, and it looks as if all
/// of it were. So does what is somewhere else at an instant of the shutter than at
/// its start, its middle and end.
#[test]
fn a_world_seen_in_part_matches() {
    let mut dice = Dice(73);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    // (As wide on the frame at any time, or nearly.)
    let wide = |w: f64| json!({"expr": format!("{w} * pow(2, 0 - 3 * t)")});
    for i in 0..12 {
        // (All pass the place the camera goes to.)
        let (y, x) = (0.5 * i as f64).sin_cos();
        let d = coast(&mut dice, 400, 40.0 + 380.0 * x, 30.0 + 380.0 * y, 420.0);
        let more = match i % 6 {
            0 => json!({}),
            1 => json!({"stroke": "#2b2320", "stroke_width": wide(3.0), "join": "round"}),
            2 => {
                json!({"stroke": "#f0e8d8", "stroke_width": wide(8.0), "dash": [9, 4], "dash_offset": {"expr": "20 * t"}})
            }
            3 => json!({"stroke": "#803020", "stroke_width": 0.4, "cap": "round"}),
            4 => json!({"stroke": "#103040", "stroke_width": wide(2.0), "trim_end": {"expr": "0.4 + t / 4"}}),
            _ => {
                json!({"stroke": "#a0c0d0", "stroke_width": wide(1.0), "position": {"expr": ["1500 * (sin(188.5 * t) + 1)", "0"]}})
            }
        };
        let mut p = json!({"d": d, "color": if i % 3 == 0 { color(&mut dice) } else { "#00000000".into() }});
        p.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        let id = format!("land{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let world = pile(&mut nodes, &layers);
    nodes["seen"] = json!({"op": "transform", "inputs": {"source": world}, "params": {
        "anchor": [40, 30], "position": [160, 90], "scale": {"expr": "2 * pow(2, 3 * t)"}}});
    let d = doc(&nodes, "seen");
    let mut film = renderer(true);
    for t in [0.1, 0.4, 0.75] {
        let (worst, off, report) = both(&d, t, 1);
        assert!(report.mb_samples > 1, "at {t}");
        assert!(
            worst <= 3 && off < 40,
            "at {t}: worst {worst}, {off} off by more than 1"
        );
        let (alone, _) = renderer(true).render_rgba8(&d, t).unwrap();
        let (drawn, _) = film.render_rgba8(&d, t).unwrap();
        assert!(alone == drawn, "after other frames, at {t}");
    }
}

/// A picture stretched until a frame of it is one color goes by many frames when
/// it is stretched from another place a moment later: further than a picture of it
/// holds. Its color is what shows, for all of the shutter.
#[test]
fn a_picture_stretched_to_one_color_shows() {
    let mut nodes = json!({"sky": {"op": "shader", "params":
        {"code": "float4 shade(float2 pos, float px) { return float4(pos.y / 180.0, 0.4, 1.0 - pos.y / 180.0, 1.0); }"}}});
    let down =
        |from: f64, to: f64| json!({"keys": [{"t": 0, "v": [0, from], "ease": "linear"}, {"t": 1, "v": [0, to]}]});
    let mut layers = Vec::new();
    for k in 0..9 {
        let y = 18.0 * k as f64;
        let [line, color, band] = ["line", "color", "band"].map(|v| format!("{v}{k}"));
        nodes[&color] = json!({"op": "transform", "inputs": {"source": "sky"}, "params": {
            "anchor": down(y, y + 12.0), "position": [0, 0], "scale": [1, 100_000]}});
        nodes[&line] = json!({"op": "path", "params": {"color": "#ffffff",
            "d": format!("M-20 {y}Q160 {} 340 {y}V200H-20Z", y + 9.0),
            "position": down(0.0, 30.0)}});
        nodes[&band] = json!({"op": "composite", "params": {"operator": "multiply"},
            "inputs": {"fg": line, "bg": color}});
        layers.push(band);
    }
    let out = pile(&mut nodes, &layers);
    let d = doc(&nodes, &out);
    let (worst, off, report) = both(&d, 0.5, 2);
    assert!(report.mb_samples > 1);
    assert!(worst <= 3 && off < 40, "worst {worst}, {off} off by more than 2");
}

/// What is displaced and then moved twice is drawn before the second move, at a
/// size that may be many frames when that shows it small. All of it is there.
#[test]
fn a_large_scene_shown_small_is_whole() {
    let larger = 5.0;
    let mut d = Dice(67);
    let mut nodes = json!({"map": {"op": "gradient", "params": {"a": "#bcbcbc", "b": "#404040"}}});
    let mut layers = Vec::new();
    for i in 0..13 {
        let (x, y) = (d.of(0.0, 320.0 * larger), d.of(0.0, 180.0 * larger));
        let d = polygon(&mut d, 6, x, y, 60.0 * larger);
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": {"d": d, "color": format!("#{:02x}80c0", 18 * i)}});
        layers.push(id);
    }
    let scene = pile(&mut nodes, &layers);
    nodes["ripple"] = json!({"op": "displace", "inputs": {"source": scene, "map": "map"},
        "params": {"amount": [10.0 * larger, 0]}});
    for (id, source, scale) in [("placed", "ripple", 1.0), ("small", "placed", 1.0 / larger)] {
        nodes[id] = json!({"op": "transform", "inputs": {"source": source},
            "params": {"anchor": [0, 0], "position": [0, 0], "scale": scale}});
    }
    let (worst, off, report) = both(&doc(&nodes, "small"), 0.5, 8);
    assert!(!report.by_layer);
    assert!(worst <= 40 && off < 400, "worst {worst}, {off} off by more than 8");
}

/// An effect that isn't on yet shows what it is of as that is, also where the
/// canvas over it takes a picture of every sample, and other layers are drawn
/// in between.
#[test]
fn what_shows_through_an_effect_that_is_not_on_matches() {
    for op in ["wave", "blur", "glow"] {
        let mut d = Dice(41);
        let line = |a: [f64; 2], b: [f64; 2]| json!({"keys": [{"t": 0, "v": a, "ease": "linear"}, {"t": 1, "v": b}]});
        let mut nodes = json!({
            "words": {"op": "text", "params": {"text": "Rain", "size": 40, "position": [60, 40],
                "reveal": {"keys": [{"t": 0, "v": 1.5, "ease": "linear"}, {"t": 1, "v": 3.5}]}}},
            "dash": {"op": "path", "params": {"d": "M200 20H260", "stroke": 5, "color": "#ffffff"}},
            "joined": {"op": "mix", "inputs": {"a": "dash", "b": "words"}},
            "sheet": {"op": "path", "params": {"d": "M-40 -30H40V30H-40Z", "color": "#ff4030",
                "position": line([260.0, 90.0], [60.0, 90.0])}},
            "soft": {"op": "blur", "inputs": {"source": "sheet"}, "params": {"radius": 4}},
            "late": {"op": op, "inputs": {"source": "soft"}, "timing": {"in": 0.7}}});
        let mut layers = vec!["joined".to_string(), "late".to_string()];
        for i in 0..14 {
            let from = [d.of(0.0, 320.0), d.of(0.0, 180.0)];
            let to = [d.of(0.0, 320.0), d.of(0.0, 180.0)];
            let id = format!("p{i}");
            nodes[&id] = json!({"op": "path", "params": {"d": "M-8 -6H8V6H-8Z", "color": color(&mut d),
                "position": line(from, to)}});
            layers.push(id);
        }
        let out = pile(&mut nodes, &layers);
        let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 4);
        assert!(worst <= 8 && off < 40, "{op}: worst {worst}, {off} off by more than 4");
    }
}

/// A blurred shape past the frame's edge that a light falls on (which makes it a
/// picture on the canvas) shows as much of its blur as it does anywhere.
#[test]
fn a_lit_blur_from_past_the_frame_matches() {
    let mut nodes = json!({"sky": {"op": "solid", "params": {"color": "#30404a"}}});
    let mut layers = vec!["sky".to_string()];
    // (Two are moved: the frame's edge isn't theirs.)
    for (k, [x, y]) in [[160, -14], [334, 90], [160, 194], [-14, 90]].into_iter().enumerate() {
        nodes[format!("bar{k}")] = json!({"op": "path", "params": {
            "d": "M-40 -12H40V12H-40Z", "color": "#f0e0c0", "position": [x, y]}});
        nodes[format!("soft{k}")] =
            json!({"op": "blur", "inputs": {"source": format!("bar{k}")}, "params": {"radius": 12}});
        nodes[format!("lit{k}")] = json!({"op": "toon", "inputs": {"source": format!("soft{k}")}});
        let moved = json!({"op": "transform", "inputs": {"source": format!("lit{k}")}, "params": {
            "position": {"keys": [{"t": 0, "v": [100, 90], "ease": "linear"}, {"t": 1, "v": [220, 90]}]}}});
        nodes[format!("moved{k}")] = moved;
        layers.push(format!("{}{k}", ["lit", "moved"][k % 2]));
    }
    for i in 0..10 {
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": {
            "d": "M-6 -6H6V6H-6Z", "color": "#60a080", "position": [40 + 25 * i, 90]}});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 2);
    assert!(worst <= 4 && off < 40, "worst {worst}, {off} off by more than 2");
}

/// The light on a shape goes by where its edge is, also where a mask, or
/// another shape it is seen in, lets only a part of it through that is nowhere
/// near.
#[test]
fn a_light_looks_past_what_a_mask_shows() {
    let sway = |x: f64, y: f64| json!({"keys": [{"t": 0, "v": [x - 50.0, y], "ease": "linear"}, {"t": 1, "v": [x + 50.0, y]}]});
    let ways = [
        json!({"op": "mask", "inputs": {"source": "lit", "matte": "pane"}}),
        json!({"op": "composite", "inputs": {"fg": "lit", "bg": "pane"}, "params": {"operator": "in"}}),
        json!({"op": "composite", "inputs": {"fg": "pane", "bg": "lit"}, "params": {"operator": "atop"}}),
    ];
    for way in ways {
        for kind in ["directional", "point"] {
            let mut nodes = json!({"seen": way.clone()});
            nodes["shape"] = json!({"op": "path", "params": {"d": "M-140 -70L130 -80L145 75L-150 80Z", "color": "#c08040", "position": sway(160.0, 90.0)}});
            nodes["lit"] = json!({"op": "toon", "inputs": {"source": "shape"},
                "params": {"kind": kind, "angle": -30, "light": [20, 10], "lit_width": 45, "shade_width": 60}});
            nodes["pane"] = json!({"op": "path", "params": {"d": "M-20 -16L22 -18L19 17L-18 20Z", "color": "#ffffff", "position": [168, 94]}});
            let mut layers = Vec::new();
            for i in 0..10 {
                let id = format!("p{i}");
                nodes[&id] = json!({"op": "path", "params": {"d": "M-6 -6H6V6H-6Z", "color": "#60a080", "position": sway(40.0 + 25.0 * f64::from(i), 20.0)}});
                layers.push(id);
            }
            layers.push("seen".to_string());
            let out = pile(&mut nodes, &layers);
            let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 3);
            assert!(
                worst <= 8 && off < 40,
                "{kind}, {way}: worst {worst}, {off} off by more than 3"
            );
        }
    }
}

/// What a scene holds past the frame's edges is there for a warp that reads it
/// there: a quad's edges are smoothed over it, a twirl turns it in, a tile
/// repeats it. The warp lies under all else, or over some of it.
#[test]
fn a_warp_shows_what_a_scene_holds_past_the_frame() {
    let warps = [
        json!({"op": "corner_pin", "params": {"corners": [40.5, 30.2, 250.3, 12.7, 300.1, 150.4, 12.6, 120.9]}}),
        json!({"op": "twirl", "params": {"center": [30, 40], "radius": 90, "angle": 140}}),
        json!({"op": "tile", "params": {"origin": [-60, -40], "size": [170, 120]}}),
        // (By less than what counts as the frame's edge, and by more.)
        json!({"op": "wave", "params": {"amplitude": 0.6, "wavelength": 40}}),
        json!({"op": "wave", "params": {"amplitude": 20, "wavelength": 90, "direction": 40}}),
    ];
    let mut bad = false;
    for warp in warps {
        for below in [0, 9] {
            let mut d = Dice(43);
            let mut nodes = json!({"sky": {"op": "solid", "params": {"color": "#30404a"}}});
            let mut scene = String::new();
            for i in 0..12 {
                // (Each crosses an edge of the frame.)
                let (x, y) = match i % 4 {
                    0 => (d.of(0.0, 320.0), 0.0),
                    1 => (320.0, d.of(0.0, 180.0)),
                    2 => (d.of(0.0, 320.0), 180.0),
                    _ => (0.0, d.of(0.0, 180.0)),
                };
                let id = format!("s{i}");
                nodes[&id] = json!({"op": "path", "params": {
                    "d": "M-60 -45H60V45H-60Z", "color": color(&mut d), "position": [x, y]}});
                if i > 0 {
                    nodes[format!("in{i}")] = json!({"op": "over", "inputs": {"fg": id, "bg": scene}});
                }
                scene = if i > 0 { format!("in{i}") } else { id };
            }
            nodes["warped"] = warp.clone();
            nodes["warped"]["inputs"] = json!({"source": scene});
            let mut layers = vec!["sky".to_string()];
            for i in 0..below + 10 {
                if i == below {
                    layers.push("warped".into());
                }
                let from = [d.of(0.0, 320.0), d.of(0.0, 180.0)];
                let to = [d.of(0.0, 320.0), d.of(0.0, 180.0)];
                let id = format!("p{i}");
                nodes[&id] = json!({"op": "path", "params": {"d": "M-8 -6H8V6H-8Z", "color": color(&mut d),
                    "position": {"keys": [{"t": 0, "v": from, "ease": "linear"}, {"t": 1, "v": to}]}}});
                layers.push(id);
            }
            let out = pile(&mut nodes, &layers);
            let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 4);
            eprintln!("{} over {below}: worst {worst}, {off} off by more than 4", warp["op"]);
            bad |= worst > 48 || off > 300;
        }
    }
    assert!(!bad, "see above");
}

/// The frame cuts what a blur, a glow or an outline spreads of a scene, as ever,
/// whether that moves (then it is drawn once and moved, from just past the
/// frame's edges) or stands still: nothing jumps as it starts to go. So it does
/// when a camera looks a hair past the frame's edge.
#[test]
fn the_frame_cuts_what_spreads_still_or_moving() {
    // (Of a frame `k` times as large, under a camera `off` px away.)
    let film = |op: &str, goes: f64, k: f64, off: f64| {
        let mut d = Dice(43);
        let mut nodes = json!({"sky": {"op": "solid", "params": {"color": "#30404a"}}});
        let mut scene = String::new();
        for i in 0..12 {
            let (x, y) = match i % 4 {
                0 => (d.of(0.0, 320.0), 0.0),
                1 => (320.0, d.of(0.0, 180.0)),
                2 => (d.of(0.0, 320.0), 180.0),
                _ => (0.0, d.of(0.0, 180.0)),
            };
            let at = |gone: f64| [k * (x + goes * gone), k * y];
            let id = format!("s{i}");
            nodes[&id] = json!({"op": "path", "params": {
                "d": "M-60 -45H60V45H-60Z", "color": color(&mut d), "scale": k,
                "position": {"keys": [{"t": 0, "v": at(-0.5), "ease": "linear"}, {"t": 1, "v": at(0.5)}]}}});
            if i > 0 {
                nodes[format!("in{i}")] = json!({"op": "over", "inputs": {"fg": id, "bg": scene}});
            }
            scene = if i > 0 { format!("in{i}") } else { id };
        }
        nodes["spread"] = json!({"op": op, "inputs": {"source": scene}});
        let mut shown = "spread";
        if off != 0.0 {
            shown = "camera";
            nodes[shown] = json!({"op": "transform", "inputs": {"source": "spread"},
                "params": {"position": [160.0 * k + off, 90.0 * k + off]}});
        }
        let mut layers = vec!["sky".to_string(), shown.to_string()];
        for i in 0..10 {
            let [from, to] = [0; 2].map(|_| [k * d.of(0.0, 320.0), k * d.of(0.0, 180.0)]);
            let id = format!("p{i}");
            nodes[&id] = json!({"op": "path", "params": {"d": "M-8 -6H8V6H-8Z", "color": color(&mut d),
                "position": {"keys": [{"t": 0, "v": from, "ease": "linear"}, {"t": 1, "v": to}]}}});
            layers.push(id);
        }
        let out = pile(&mut nodes, &layers);
        let mut d = doc(&nodes, &out);
        (d.format.width, d.format.height) = (320 * k as u32, 180 * k as u32);
        d
    };
    let mut bad = false;
    for op in ["blur", "glow", "stroke_outline"] {
        for (goes, k, by) in [
            (0.0, 1.0, 0.0),
            (60.0, 1.0, 0.0),
            (300.0, 1.0, 0.0),
            (0.0, 4.0, 0.4),
            (60.0, 4.0, 0.4),
        ] {
            let d = film(op, goes, k, by);
            let mut r = renderer(true);
            let (a, report) = r.render_rgba8(&d, 0.5).unwrap();
            assert!(canvases(&r) > 0, "no canvas in the plan");
            let b = averaged(&d, 0.5, report.mb_samples);
            let off = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y));
            let (worst, off) = (off.clone().max().unwrap(), off.filter(|d| *d > 4).count());
            eprintln!("{op} of what goes {goes}, {by} px past the frame: worst {worst}, {off} off by more than 4");
            // (A trace more of it, as far out as it comes in from; and off a
            // moved outline's own edge a texel's row.)
            if op == "blur" && by == 0.0 {
                // The cut at the frame stays put while the scene moves.
                bad |= worst > 4;
            } else {
                bad |= worst > 16 && by == 0.0 || off > 3500 * k as usize;
            }
        }
    }
    assert!(!bad, "see above");
}

/// A shader may say that something is more than opaque. It hides all that lies
/// below it then, no more, still or moved.
#[test]
fn nothing_hides_more_than_all_that_lies_below() {
    let code = "float4 shade(float2 pos, float px) { return float4(0.1, 0.02, 0.02, pos.x < 160.0 ? 1.0 : 2.0); }";
    for goes in [0.0, 60.0] {
        let mut d = Dice(43);
        let mut nodes = json!({
            "red": {"op": "shader", "params": {"code": code}},
            "moved": {"op": "transform", "inputs": {"source": "red"}, "params": {
                "position": {"keys": [{"t": 0, "v": [160.0 - goes, 90], "ease": "linear"}, {"t": 1, "v": [160.0 + goes, 90]}]}}}
        });
        let mut layers = vec![if goes == 0.0 { "red" } else { "moved" }.to_string()];
        for i in 0..10 {
            let id = format!("p{i}");
            let x = 20.0 + 30.0 * f64::from(i);
            nodes[&id] = json!({"op": "path", "params": {"d": "M-8 -6H8V6H-8Z", "color": color(&mut d),
                "position": {"keys": [{"t": 0, "v": [x, 100], "ease": "linear"}, {"t": 1, "v": [x, 160]}]}}});
            layers.push(id);
        }
        let out = pile(&mut nodes, &layers);
        let mut r = renderer(true);
        let (a, _) = r.render_rgba8(&doc(&nodes, &out), 0.5).unwrap();
        assert!(canvases(&r) > 0, "no canvas in the plan");
        let at = |x: usize| &a[(20 * W as usize + x) * 4..][..3];
        assert_eq!(at(60), at(260), "going {goes}");
        assert!(at(60)[0] > 80, "{:?}", at(60));
    }
}

/// An expression may turn many times while the shutter is open: what it lights
/// up in between shows, also where it is dark at the shutter's start, its middle
/// and its end. (A shape that holds still has the color of the frame's time.)
#[test]
fn what_flickers_within_the_shutter_shows() {
    let flicker = |k: f64, turn: f64| {
        let e = format!("0.7 * clamp(2.2 * cos({k} * t + {turn}), 0, 1)");
        json!({"expr": e})
    };
    let (mut most, mut dark) = (0, 0);
    for turn in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] {
        let mut nodes = json!({});
        let mut layers = Vec::new();
        for i in 0..8 {
            let id = format!("p{i}");
            let (x, k) = (30.0 + 36.0 * f64::from(i), [755.0, 1386.0][i as usize % 2]);
            let d = "M-14 -40H14V40H-14Z";
            let mut path = json!({"op": "path", "params": {"d": d, "color": "#ffffff", "position": [x, 60]}});
            if i % 4 < 2 {
                path["params"]["position"] =
                    json!({"keys": [{"t": 0, "v": [x, -60], "ease": "linear"}, {"t": 1, "v": [x, 180]}]});
            }
            if i < 4 {
                path["params"]["opacity"] = flicker(k, turn);
                nodes[&id] = path;
            } else {
                let source = format!("{id}s");
                nodes[&source] = path;
                nodes[&id] =
                    json!({"op": "opacity", "inputs": {"source": source}, "params": {"opacity": flicker(k, turn)}});
            }
            layers.push(id);
        }
        for i in 0..8 {
            let id = format!("q{i}");
            nodes[&id] = json!({"op": "path", "params": {"d": "M0 0H9V9H0Z", "color": "#407060",
                "position": {"keys": [{"t": 0, "v": [i * 30, 120], "ease": "linear"}, {"t": 1, "v": [i * 30, 170]}]}}});
            layers.push(id);
        }
        let out = pile(&mut nodes, &layers);
        let d = doc(&nodes, &out);
        let (worst, off, _) = both(&d, 0.5, 4);
        assert!(
            worst <= 12 && off < 200,
            "worst {worst}, {off} off by more than 4, from {turn}"
        );
        most = most.max(worst);
        // (As dark at these three as the ground: seen between them only.)
        let at = |t: f64| (0.7 * (2.2 * (1386.0 * t + turn).cos()).clamp(0.0, 1.0)).max(0.0);
        dark += usize::from([0.5, 0.5 - 0.25 / 30.0, 0.5 + 0.25 / 30.0].map(at) == [0.0; 3]);
    }
    assert!(dark > 0, "never dark at all three (worst {most})");
}

/// Light added up past an alpha of one hides what is below, no more, and leaves
/// the picture as opaque as it was: over a still ground, over a path, and while
/// it goes.
#[test]
fn light_added_up_leaves_the_picture_opaque() {
    let film = |goes: f64, below: &str, ground: &str| {
        let mut nodes = json!({
            "sky": {"op": "solid", "params": {"color": ground}},
            "low": {"op": "path", "params": {"d": "M-200 -200H200V200H-200Z", "color": ground, "position": [160, 90]}},
            "path": {"op": "over", "inputs": {"fg": "low", "bg": "sky"}},
            "plus": {"op": "composite", "params": {"operator": "plus"}, "inputs": {"bg": "a9_", "fg": "b9_"}},
            "all": {"op": "over", "inputs": {"fg": "plus", "bg": below}}
        });
        for (n, x, c) in [("a", 120.0, "#447d28c0"), ("b", 190.0, "#683ba6d0")] {
            for i in 0..10 {
                let (x, y) = (x + 4.0 * f64::from(i), 80.0 + f64::from(i));
                nodes[format!("{n}{i}")] = json!({"op": "path", "params": {"d": "M-60 -40H60V40H-60Z", "color": c,
                    "position": {"keys": [{"t": 0, "v": [x - goes, y], "ease": "linear"}, {"t": 1, "v": [x + goes, y]}]}}});
                let below = if i == 1 {
                    format!("{n}0")
                } else {
                    format!("{n}{}_", i - 1)
                };
                if i > 0 {
                    nodes[format!("{n}{i}_")] = json!({"op": "over", "inputs": {"fg": format!("{n}{i}"), "bg": below}});
                }
            }
        }
        let mut r = renderer(true);
        let (a, _) = r.render_rgba8(&doc(&nodes, "all"), 0.5).unwrap();
        assert!(canvases(&r) > 0, "no canvas in the plan");
        a
    };
    let at = |a: &[u8], x: usize| a[(85 * W as usize + x) * 4..][..4].to_vec();
    for (goes, below) in [(0.0, "sky"), (0.0, "path"), (50.0, "path")] {
        let (a, b) = (film(goes, below, "#7090a0"), film(goes, below, "#000000"));
        assert!(
            a.chunks(4).all(|c| c[3] == 255),
            "see-through over {below}, going {goes}"
        );
        assert_eq!(at(&a, 172), at(&b, 172), "over {below}, going {goes}");
        assert!(at(&a, 172)[1] > at(&a, 80)[1], "{:?} {:?}", at(&a, 172), at(&a, 80));
        assert!(at(&a, 10)[2] > 90, "{:?}", at(&a, 10));
    }
}

/// `n` pictures as large as the frame, from its first second on, and as many
/// small ones, under shapes; a camera moves them all.
fn full_of_pictures(n: usize) -> Document {
    let mut d = Dice(37);
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..n {
        // (Nobody knows where a shader draws.)
        let id = format!("glow{i}");
        let ([x, y], [r, g, b]) = (
            [d.of(0.1, 0.9), d.of(0.1, 0.9)],
            [d.of(0.2, 0.9), d.of(0.2, 0.9), d.of(0.2, 0.9)],
        );
        let code = format!(
            "float4 shade(float2 pos, float px) {{ float2 p = pos / 180.0 - float2({x:.3} * 1.78, {y:.3}); \
             float a = 0.6 * exp(-60.0 * dot(p, p)); return float4(float3({r:.2}, {g:.2}, {b:.2}) * a, a); }}"
        );
        nodes[&id] = json!({"op": "shader", "params": {"code": code}, "timing": {"in": 1}});
        layers.push(id);
        let id = format!("small{i}");
        nodes[&id] = json!({"op": "wave", "inputs": {"source": format!("dot{i}")}, "params": {"amplitude": 2}});
        nodes[format!("dot{i}")] = json!({"op": "path", "params": {"kind": "circle", "radius": 12, "color": color(&mut d),
            "center": [d.of(20.0, 300.0), d.of(20.0, 160.0)]}});
        layers.push(id);
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": {"d": polygon(&mut d, 5, 60.0, 60.0, 30.0), "color": color(&mut d),
            "position": [d.of(0.0, 200.0), d.of(0.0, 80.0)]}});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    let pan = json!({"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 2, "v": [400, 60]}]});
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": out}, "params": {"position": pan}});
    doc(&nodes, "cam")
}

/// What an edge that a camera moves cuts is blurred along it: a colour that is
/// the same everywhere, a gradient, a picture.
#[test]
fn what_a_moving_edge_cuts_matches() {
    let mut d = Dice(41);
    let mut nodes = json!({
        "red": {"op": "solid", "params": {"color": "#c04030"}},
        "sky": {"op": "gradient", "params": {}},
        "made": {"op": "shader", "params": {"code": "float4 shade(float2 pos, float px) { return float4(pos / 320.0, 0.2, 1.0); }"}},
    });
    // (What lies under all paths would be a picture of its own.)
    nodes["ground"] = json!({"op": "path", "params": {"d": "M 0 0 H 320 V 180 H 0 Z", "color": "#a0b0c0"}});
    let mut layers = vec!["ground".to_string()];
    for (i, of) in ["red", "sky", "made"].into_iter().enumerate() {
        let slide = json!({"keys": [{"t": 0, "v": [0, 0], "ease": "linear"}, {"t": 2, "v": [900, 200]}]});
        nodes[format!("cut{i}")] = json!({"op": "crop", "inputs": {"source": of},
            "params": {"rect": [10 + 90 * i, 20 + 30 * i, 70, 50]}});
        nodes[format!("cam{i}")] = json!({"op": "transform", "inputs": {"source": format!("cut{i}")},
            "params": {"anchor": [0, 0], "position": slide}});
        layers.push(format!("cam{i}"));
    }
    for i in 0..10 {
        nodes[format!("p{i}")] = json!({"op": "path", "params": {"d": polygon(&mut d, 5, 60.0, 60.0, 30.0),
            "color": color(&mut d), "position": [d.of(0.0, 200.0), d.of(0.0, 80.0)]}});
        layers.push(format!("p{i}"));
    }
    let out = pile(&mut nodes, &layers);
    let (worst, off, report) = both(&doc(&nodes, &out), 0.1, 2);
    assert!(report.mb_samples > 2);
    assert!(worst <= 3 && off < 100, "worst {worst}, {off} off by more than 2");
}

/// More pictures than a kernel can read: the largest are read as textures, the
/// others copied.
#[test]
fn many_pictures_on_a_canvas_match() {
    let (worst, off, report) = both(&full_of_pictures(12), 1.2, 2);
    assert!(report.mb_samples > 1 && !report.by_layer);
    assert!(worst <= 4 && off < 200, "worst {worst}, {off} off by more than 2");
}

/// Frames whose pictures are more than the GPU takes at once are drawn layer by
/// layer, and only those.
#[test]
fn a_canvas_that_needs_too_much_is_drawn_layer_by_layer() {
    let film = full_of_pictures(12);
    let (mut new, mut old, mut free) = (renderer(true), renderer(true), renderer(true));
    // (Room for the small ones, not for those as large as the frame.)
    new.set_canvas_copies(40_000);
    old.set_whole(true);
    for (t, by_layer) in [(0.5, false), (1.2, true), (1.24, true), (0.6, false), (1.3, true)] {
        let (a, report) = new.render_rgba8(&film, t).unwrap();
        assert_eq!(report.by_layer, by_layer, "at {t}");
        assert!(canvases(&new) > 0, "it goes on with canvases");
        let other = if by_layer { &mut old } else { &mut free };
        let (b, _) = other.render_rgba8(&film, t).unwrap();
        assert!(a == b, "at {t}");
    }
}

/// Pictures that are others at every blur step, more of them than the GPU takes
/// for all steps at once, are drawn and read a step at a time: the scene is still
/// drawn in one go at each of them.
#[test]
fn pictures_that_change_at_every_step_are_read_a_step_at_a_time() {
    let mut film = full_of_pictures(20);
    // (Small ones, next to the frame.)
    (film.format.width, film.format.height) = (1280, 720);
    let sway = json!({"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 2, "v": 4000}]});
    for (id, n) in &mut film.nodes {
        if id.starts_with("small") {
            n.params
                .insert("phase".into(), serde_json::from_value(sway.clone()).unwrap());
        } else if id.as_str() == "cam" {
            n.params.insert("anchor".into(), Param::Vector(vec![0.0, 0.0]));
        }
    }
    let mut r = renderer(true);
    // (Room for one step's, not for those of all.)
    r.set_canvas_copies(1_000_000);
    let (got, report) = r.render_rgba8(&film, 0.5).unwrap();
    assert!(report.mb_samples > 2 && !report.by_layer, "{report:?}");
    let want = averaged(&film, 0.5, report.mb_samples);
    let worst = got.iter().zip(&want).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(worst <= Some(2), "{worst:?}");
}

/// Outlines that change all the time: another one at every blur step, and
/// more steps than outlines are kept for.
#[test]
fn outlines_that_change_at_every_step_match() {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let mut dice = Dice(53);
    for i in 0..9 {
        let (y, wide, color) = (20 + 16 * i, 300 + 20 * i, color(&mut dice));
        let p = json!({"d": format!("M30 {y}L290 {}", y + 10), "color": color,
            "stroke": {"keys": [{"t": 0, "v": [1], "ease": "linear"}, {"t": 1, "v": [wide]}]}});
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    let mut d = doc(&nodes, &out);
    let mb = d.format.motion_blur.as_mut().unwrap();
    (mb.samples, mb.max_samples) = (128, None);
    let mut new = renderer(true);
    let (a, report) = new.render_rgba8(&d, 0.2).unwrap();
    assert!(canvases(&new) > 0, "no canvas in the plan");
    assert_eq!(report.mb_samples, 128);
    let worst = a.iter().zip(&averaged(&d, 0.2, 128)).map(|(x, y)| x.abs_diff(*y)).max();
    assert!(worst <= Some(2), "worst {worst:?}");
}

/// A line that begins or ends while the shutter is open shows for that part of
/// it, whether it is there at the frame's own time or not: sharp, blurred, and
/// as a part of what is lit as one.
#[test]
fn lines_that_begin_within_the_shutter_match() {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let mut dice = Dice(59);
    for i in 0..16 {
        let (x, y) = (20 + 70 * (i % 4), 24 + 40 * (i / 4));
        // (The shutter is open from 0.4917 to 0.5083.)
        let at = 0.4917 + 0.0166 * (i as f64 + 0.5) / 16.0;
        let trim = match i % 3 {
            0 => json!({"trim_end": {"keys": [{"t": at, "v": 0, "ease": "linear"}, {"t": at + 0.02, "v": 1}]}}),
            1 => json!({"trim_start": {"keys": [{"t": at - 0.02, "v": 0, "ease": "linear"}, {"t": at, "v": 1}]}}),
            _ => json!({"stroke": {"keys": [{"t": at, "v": 0, "ease": "linear"}, {"t": at + 0.02, "v": 60}]}}),
        };
        let mut p = json!({"d": format!("M{x} {y}l50 6"), "color": color(&mut dice), "stroke": 14, "cap": "round"});
        for (k, v) in trim.as_object().unwrap() {
            p[k] = v.clone();
        }
        if i % 4 == 3 {
            p["limb"] = json!("arm");
        }
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        let last = match i % 5 {
            1 => json!({"op": "blur", "inputs": {"source": id}, "params": {"radius": 3}}),
            2 | 4 => json!({"op": "toon", "inputs": {"source": id}, "params": {"lit_width": 3, "shade_width": 5}}),
            _ => json!({"op": "opacity", "inputs": {"source": id}, "params": {"opacity": 0.9}}),
        };
        let id = format!("l{i}");
        nodes[&id] = last;
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    let mut d = doc(&nodes, &out);
    let mb = d.format.motion_blur.as_mut().unwrap();
    (mb.samples, mb.max_samples) = (8, Some(8));
    let (worst, off, _) = both(&d, 0.5, 2);
    assert!(worst <= 4 && off < 40, "worst {worst}, {off} off by more than 2");
}

/// What comes, goes or changes its color while the shutter is open shows for as
/// long as it is there, though it stays where it is.
#[test]
fn what_changes_where_it_is_shows_for_its_part_of_the_shutter() {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let mut dice = Dice(61);
    for i in 0..18 {
        let (x, y) = (30 + 50 * (i % 6), 30 + 55 * (i / 6));
        // (The shutter is open from 0.4917 to 0.5083.)
        let at = 0.4917 + 0.0166 * (i as f64 + 0.5) / 18.0;
        let cut = |a: Value, b: Value| json!({"keys": [{"t": 0, "v": a, "ease": "hold"}, {"t": at, "v": b}]});
        let (from, to) = (color(&mut dice), color(&mut dice));
        let mut p = json!({"d": polygon(&mut dice, 5, 0.0, 0.0, 24.0), "color": from, "position": [x, y]});
        let id = format!("p{i}");
        let on = match i % 6 {
            0 => ("opacity", json!({"opacity": cut(json!(0), json!(1))})),
            1 => ("opacity", json!({"opacity": cut(json!(1), json!(0))})),
            2 => {
                p["color"] = cut(json!(from), json!(to));
                ("opacity", json!({"opacity": cut(json!(0.3), json!(0.9))}))
            }
            3 => {
                p["opacity"] = cut(json!(0), json!(0.8));
                ("blur", json!({"radius": 4}))
            }
            4 => {
                p["opacity"] = cut(json!(1), json!(0));
                if i > 6 {
                    p["limb"] = json!("arm");
                }
                ("toon", json!({"lit_width": 3, "shade_width": 5}))
            }
            _ => {
                // (One goes by.)
                p["position"] =
                    json!({"keys": [{"t": 0, "v": [x - 200, y], "ease": "linear"}, {"t": 1, "v": [x + 200, y]}]});
                ("opacity", json!({"opacity": 0.9}))
            }
        };
        nodes[&id] = json!({"op": "path", "params": p});
        let id2 = format!("l{i}");
        nodes[&id2] = json!({"op": on.0, "params": on.1, "inputs": {"source": id}});
        layers.push(id2);
    }
    // Several, as one.
    let some = |n: &[&str], nodes: &mut Value| {
        nodes["both"] = json!({"op": "over", "inputs": {"fg": n[0], "bg": n[1]}});
        nodes["both_on"] = json!({"op": "opacity", "inputs": {"source": "both"},
            "params": {"opacity": {"keys": [{"t": 0, "v": 0, "ease": "hold"}, {"t": 0.498, "v": 0.8}]}}});
    };
    some(&["p6", "p7"], &mut nodes);
    layers.push("both_on".into());
    let out = pile(&mut nodes, &layers);
    let mut d = doc(&nodes, &out);
    let mb = d.format.motion_blur.as_mut().unwrap();
    (mb.samples, mb.max_samples) = (8, Some(8));
    let (worst, off, _) = both(&d, 0.5, 2);
    assert!(worst <= 4 && off < 40, "worst {worst}, {off} off by more than 2");
}

/// A picture on a quad is moved once by what moves the film it is in, whether
/// it is shown elsewhere too or not.
#[test]
fn a_moved_film_moves_what_is_on_a_quad_once() {
    for shown_too in [false, true] {
        let mut dice = Dice(67);
        let mut nodes = json!({});
        let mut shot = |name: &str, nodes: &mut Value, first: Option<&str>| {
            let mut below = format!("{name}_bg");
            nodes[&below] = json!({"op": "solid", "params": {"color": color(&mut dice)}});
            for i in 0..12 {
                let place = [dice.of(20.0, 300.0), dice.of(20.0, 160.0)];
                let p =
                    json!({"d": polygon(&mut dice, 5, 0.0, 0.0, 40.0), "color": color(&mut dice), "position": place});
                let (id, over) = (format!("{name}_p{i}"), format!("{name}_o{i}"));
                nodes[&id] = json!({"op": "path", "params": p});
                nodes[&over] = json!({"op": "over", "inputs": {"fg": id, "bg": below}});
                below = over;
                if let (5, Some(first)) = (i, first) {
                    let over = format!("{name}_first");
                    nodes[&over] = json!({"op": "over", "inputs": {"fg": first, "bg": below}});
                    below = over;
                }
            }
            below
        };
        let page = shot("page", &mut nodes, None);
        nodes["pin"] = json!({"op": "corner_pin", "inputs": {"source": page},
            "params": {"corners": [60, 20, 250, 40, 270, 150, 40, 130]}});
        nodes["small"] = json!({"op": "transform", "inputs": {"source": page}, "params": {"scale": 0.3}});
        nodes["two"] = json!({"op": "over", "inputs": {"fg": "pin", "bg": "small"}});
        let first = shot("first", &mut nodes, Some(if shown_too { "two" } else { "pin" }));
        let next = shot("next", &mut nodes, None);
        nodes["film"] = json!({"op": "sequence", "items": [
            {"id": "a", "source": first, "duration": 1}, {"id": "b", "source": next, "duration": 1}]});
        nodes["all"] = json!({"op": "transform", "inputs": {"source": "film"}, "params": {"rotation": 3,
            "scale": {"keys": [{"t": 0, "v": 1.05, "ease": "linear"}, {"t": 1, "v": 1.35}]}}});
        let d = doc(&nodes, "all");
        let (worst, off, _) = both(&d, 0.5, 4);
        assert!(
            worst <= 24 && off < 300,
            "shown too {shown_too}: worst {worst}, {off} off by more than 4"
        );
    }
}

/// A quad shows what it reads of a scene past the frame, always or for a while,
/// as it shows that scene when it is in the frame. While its window is closed
/// all of the scene is there, where that lies.
#[test]
fn a_quad_shows_what_a_scene_holds_past_the_frame() {
    // The same film with all that the quad reads moved by `by`.
    let film = |by: [i32; 2], quad: usize| {
        let mut d = Dice(71);
        let mut nodes = json!({"sky": {"op": "solid", "params": {"color": "#30404a"}}});
        let mut scene = String::new();
        for i in 0..40 {
            let id = format!("s{i}");
            let at = [
                d.of(-30.0, 350.0) + f64::from(by[0]),
                d.of(-30.0, 210.0) + f64::from(by[1]),
            ];
            nodes[&id] = json!({"op": "path", "params":
                {"d": "M-40 -30H40V30H-40Z", "color": color(&mut d), "position": at}});
            if i > 0 {
                nodes[format!("in{i}")] = json!({"op": "over", "inputs": {"fg": id, "bg": scene}});
            }
            scene = if i > 0 { format!("in{i}") } else { id };
        }
        let rect = |x: i32| json!([by[0] + x, by[1], 320, 180]);
        nodes["quad"] = json!({"op": "corner_pin", "inputs": {"source": scene}, "params": {
        "corners": [40, 30, 250, 12, 300, 150, 12, 120], "source_rect": match quad {
            1 => json!({"keys": [{"t": 0, "v": rect(0), "ease": "linear"}, {"t": 1, "v": rect(9)}]}),
            _ => rect(0),
        }}});
        if quad > 1 {
            nodes["quad"]["timing"] = json!({"in": if quad == 2 { 0.25 } else { 0.75 }});
        }
        let mut layers = vec!["sky".to_string(), "quad".into()];
        for i in 0..10 {
            let id = format!("p{i}");
            nodes[&id] = json!({"op": "path", "params": {"d": "M-8 -6H8V6H-8Z", "color": color(&mut d),
                "position": [d.of(0.0, 320.0), d.of(0.0, 180.0)]}});
            layers.push(id);
        }
        let all = pile(&mut nodes, &layers);
        nodes["cam"] = json!({"op": "transform", "inputs": {"source": all}, "params": {"scale": 0.7, "rotation": 24,
            "position": {"keys": [{"t": 0, "v": [60, 90], "ease": "linear"}, {"t": 1, "v": [260, 60]}]}}});
        doc(&nodes, "cam")
    };
    let shown = |d: &Document| renderer(true).render_rgba8(d, 0.5).unwrap().0;
    for (quad, name) in ["fixed", "keyed", "with a window"].iter().enumerate() {
        let (here, there) = (shown(&film([0, 0], quad)), shown(&film([-160, -90], quad)));
        let worst = here.iter().zip(&there).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(worst <= 2, "{name}: {worst} levels");
    }
    let (worst, off, _) = both(&film([-160, -90], 3), 0.5, 4);
    assert!(
        worst <= 24 && off < 2000,
        "out of its window: worst {worst}, {off} off by more than 4"
    );
}

/// The parts of a limb are lit as one. Where some of them are in a picture and
/// others aren't, no canvas has them all: the film is drawn layer by layer. Of a
/// figure shown twice, each has its own limb.
#[test]
fn a_limb_is_lit_whole_in_several_pictures() {
    let film = |split: bool| {
        let mut nodes = json!({"sky": {"op": "solid", "params": {"color": "#30404a"}}});
        let part = |y: f64| {
            json!({"op": "path", "params":
                {"d": "M-20 -30H20V30H-20Z", "color": "#c08050", "limb": "arm", "position": [120, y]}})
        };
        (nodes["upper"], nodes["fore"]) = (part(60.0), part(110.0));
        let quad = |source: &str| {
            json!({"op": "corner_pin", "inputs": {"source": source},
                "params": {"corners": [0, 0, 320, 0, 320, 180, 0, 180]}})
        };
        nodes["on_quad"] = quad("fore");
        nodes["arm"] = json!({"op": "over", "inputs": {"fg": if split { "on_quad" } else { "fore" }, "bg": "upper"}});
        nodes["again"] = quad("arm");
        nodes["there"] = json!({"op": "transform", "inputs": {"source": "again"}, "params": {"position": [230, 90]}});
        nodes["both"] = json!({"op": "over", "inputs": {"fg": "there", "bg": "arm"}});
        nodes["lit"] =
            json!({"op": "toon", "inputs": {"source": "both"}, "params": {"lit_width": 6, "shade_width": 9}});
        let mut layers = vec!["sky".to_string(), "lit".to_string()];
        let mut d = Dice(59);
        for i in 0..10 {
            let id = format!("p{i}");
            nodes[&id] = json!({"op": "path", "params": {"d": "M-8 -6H8V6H-8Z", "color": color(&mut d),
                "position": [d.of(0.0, 320.0), d.of(0.0, 20.0)]}});
            layers.push(id);
        }
        let out = pile(&mut nodes, &layers);
        doc(&nodes, &out)
    };
    let (whole, split) = (film(false), film(true));
    let (worst, off, _) = both(&whole, 0.5, 4);
    assert!(worst <= 24 && off < 300, "worst {worst}, {off} off by more than 4");
    let mut r = renderer(true);
    let a = r.render_rgba8(&split, 0.5).unwrap().0;
    assert_eq!(canvases(&r), 0, "canvases for a limb in two pictures");
    let b = renderer(false).render_rgba8(&split, 0.5).unwrap().0;
    let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
    assert!(worst <= 1, "{worst} levels");
}

/// Shapes far off the frame, huge, or scaled to nothing cost and show nothing
/// wrong.
#[test]
fn far_huge_and_vanishing_shapes_match() {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let mut d = Dice(41);
    let shapes = [
        ("M-100000 -100000H100000V100000H-100000Z", json!({})),
        ("M0 0L200000 100000L0 100000Z", json!({})),
        ("M-5000 90L5000 91L5000 95L-5000 94Z", json!({})),
        ("M400 10h50v50h-50Z", json!({})),
        ("M-90 10h50v50h-50Z", json!({})),
        ("M0 0h50v50h-50Z", json!({"position": [100, 400]})),
        ("M0 0h50v50h-50Z", json!({"position": [100, 60], "scale": [0, 1]})),
        ("M0 0h50v50h-50Z", json!({"position": [100, 60], "scale": [0, 0]})),
        ("M0 0h50v50h-50Z", json!({"position": [160, 60], "scale": [1e-7, 1e-7]})),
        (
            "M0 0h0.02v0.02h-0.02Z",
            json!({"position": [160, 60], "scale": [4000, 2000]}),
        ),
        ("M10 10", json!({})),
        ("M10 10L20 20", json!({})),
    ];
    for (i, (path, more)) in shapes.iter().enumerate() {
        let mut p = more.clone();
        p["d"] = json!(path);
        p["color"] = json!(color(&mut d));
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    let (worst, off, _) = both(&doc(&nodes, &out), 0.5, 1);
    assert!(worst <= 2 && off < 60, "worst {worst}, {off} off by more than 1");
}

/// Shapes that reach `big` px out of the frame, whose edges in it are the same
/// however far that is: a corner, a band across, all around, a wedge, an edge
/// at a zoom, a curve's flat end. `moving`: they all go somewhere.
fn reaching(big: f64, moving: bool) -> Document {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    let mut dice = Dice(67);
    let path = |p: &[(f64, f64)]| {
        let c: Vec<String> = p.iter().map(|(x, y)| format!("{x:.6} {y:.6}")).collect();
        format!("M{}Z", c.join("L"))
    };
    // From (x, y), `far` px in direction `turn` (degrees), `side` px to its
    // right.
    let to = |x: f64, y: f64, turn: f64, far: f64, side: f64| {
        let (s, c) = turn.to_radians().sin_cos();
        (x + c * far - s * side, y + s * far + c * side)
    };
    let band = |turn: f64, w: f64| {
        let end = |far: f64, side: f64| to(160.0, 90.0, turn, far, side);
        path(&[end(-big, -w), end(big, -w), end(big, w), end(-big, w)])
    };
    let mut shapes = vec![
        (path(&[(-big, -big), (big, -big), (big, big), (-big, big)]), json!({})),
        (path(&[(100.0, 60.0), (big, 60.0), (big, big), (100.0, big)]), json!({})),
        (band(27.0, 4.0), json!({})),
        (band(-61.0, 0.7), json!({})),
        (
            path(&[
                (40.0, 30.0),
                to(40.0, 30.0, 20.0, big, 0.0),
                to(40.0, 30.0, 33.0, big, 0.0),
            ]),
            json!({}),
        ),
        (
            path(&[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
            json!({"position": [210, 110], "rotation": 12, "scale": [big, big]}),
        ),
        // (Its other end is as far to the left.)
        (
            format!("M50 20C50 60 40 80 20 90L-{big:.0} 90L-{big:.0} 20Z"),
            json!({}),
        ),
    ];
    for i in 0..9 {
        let p = [(0.0, 0.0), (14.0, 3.0), (9.0, 16.0)].map(|(x, y)| (x + 30.0 * i as f64, y + 12.0 * i as f64));
        shapes.push((path(&p), json!({})));
    }
    for (i, (d, more)) in shapes.into_iter().enumerate() {
        let mut p = more;
        p["d"] = json!(d);
        p["color"] = json!(color(&mut dice));
        if moving {
            let at = match p.get("position") {
                Some(v) => [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()],
                None => [0.0, 0.0],
            };
            let v = [at[0] + dice.of(-60.0, 60.0), at[1] + dice.of(-40.0, 40.0)];
            p["position"] = json!({"keys": [{"t": 0, "v": at, "ease": "linear"}, {"t": 1, "v": v}]});
        }
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let out = pile(&mut nodes, &layers);
    doc(&nodes, &out)
}

/// However large a shape is, its edges in the frame are where they are, to a
/// hundredth of a pixel, and it can be drawn at all (its lines were once
/// sorted into tiles that aren't there).
#[test]
fn shapes_far_larger_than_the_frame_match() {
    for moving in [false, true] {
        let near = reaching(20_000.0, moving);
        let (worst, off, _) = both(&near, 0.5, 2);
        assert!(worst <= 3 && off < 40, "worst {worst}, {off} off by more than 2");
        let (a, report) = renderer(true).render_rgba8(&near, 0.5).unwrap();
        assert_eq!(report.mb_samples > 1, moving);
        // (Path data of a billion and more is refused in any film.)
        let refused = renderer(true).render_rgba8(&reaching(1e12, moving), 0.5);
        assert!(matches!(refused, Err(RenderError::Endless(_))));
        // (The last is as large as may be drawn: the square scaled so much
        // and turned has a corner 9.5e8 px away.)
        for big in [60_000.0, 140_000.0, 3e6, 1e8, 8e8] {
            let mut r = renderer(true);
            let (b, _) = r.render_rgba8(&reaching(big, moving), 0.5).unwrap();
            assert!(canvases(&r) > 0);
            let worst = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
            assert!(worst <= 3, "{big} px, moving: {moving}: {worst} levels");
        }
    }
}

/// What is zoomed until its numbers are a billion px is refused, as path data
/// with such numbers is, whichever engine draws it: before it is cut, still
/// and moving, with curves and without, and seen at a smaller size first.
/// Where it is put counts too: one that is a billion px across, 100 px from
/// the corner, is past it.
#[test]
fn what_is_zoomed_past_any_frame_is_refused() {
    for d in ["M0 0h100v100h-100Z", "M0 0C100 0 100 100 0 100C-100 100 -100 0 0 0Z"] {
        let film = |scale: Value, moving: bool| {
            let mut nodes = json!({});
            let mut layers = Vec::new();
            for i in 0..9 {
                let id = format!("s{i}");
                let mut p = json!({"d": "M0 0L14 3L9 16Z", "color": "#22558899", "position": [20 + 30 * i, 20]});
                if moving {
                    p["position"] = json!({"keys": [{"t": 0, "v": [20 + 30 * i, 20], "ease": "linear"}, {"t": 2, "v": [40 + 25 * i, 150]}]});
                }
                nodes[&id] = json!({"op": "path", "params": p});
                layers.push(id);
            }
            nodes["far"] =
                json!({"op": "path", "params": {"d": d, "color": "#304050", "position": [100, 60], "scale": scale}});
            layers.push("far".into());
            let out = pile(&mut nodes, &layers);
            doc(&nodes, &out)
        };
        for canvas in [true, false] {
            for moving in [false, true] {
                let mut r = renderer(canvas);
                r.render_rgba8(&film(json!([9e6, 9e6]), moving), 0.5).unwrap();
                for big in [1e7, 1.2e7, 1e9, 1e12, 1e30, 1e200] {
                    let e = r.render_rgba8(&film(json!([big, big]), moving), 0.5).map(|_| ());
                    assert!(
                        matches!(&e, Err(RenderError::Endless(id)) if id == "far"),
                        "{d} at {big}, canvas: {canvas}, moving: {moving}: {e:?}"
                    );
                }
            }
            // The same film, first small and then past it.
            let grows = json!({"keys": [{"t": 0, "v": [1, 1], "ease": "linear"}, {"t": 2, "v": [1e9, 1e9]}]});
            let (grows, mut r) = (film(grows, true), renderer(canvas));
            r.render_rgba8(&grows, 0.005).unwrap();
            assert!(
                matches!(r.render_rgba8(&grows, 1.5), Err(RenderError::Endless(_))),
                "{d}, canvas: {canvas}"
            );
            r.render_rgba8(&grows, 0.005).unwrap();
        }
    }
}

/// Big curves, and thin strokes of them, under a camera that turns (36 degrees
/// in a second) at `size`.
fn turning(size: f64) -> Document {
    let mut nodes = json!({});
    let mut layers = Vec::new();
    for i in 0..6 {
        let (x, y) = (20.0 + 50.0 * i as f64, 30.0 + 22.0 * i as f64);
        let r = 34.0 + 6.0 * i as f64;
        let color = ["#2b2b30", "#a04a3a", "#30506a"][i % 3];
        let d = format!("M{x} {y}c{r} {} {r} {r} 0 {r}s{} {} {} {}Z", -r, -r, -r, -r, -r);
        let mut p = json!({"d": d, "color": color});
        if i % 2 == 1 {
            p["stroke"] = json!(1.5);
            p["color"] = json!("#101014");
        }
        let id = format!("p{i}");
        nodes[&id] = json!({"op": "path", "params": p});
        layers.push(id);
    }
    let pile = pile(&mut nodes, &layers);
    nodes["cam"] = json!({"op": "transform", "inputs": {"source": pile}, "params": {
        "anchor": [160, 90], "position": [160, 90], "scale": size,
        "rotation": {"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 36}]}}});
    nodes["sky"] = json!({"op": "solid", "params": {"color": "#d9cf9a"}});
    nodes["all"] = json!({"op": "over", "inputs": {"fg": "cam", "bg": "sky"}});
    doc(&nodes, "all")
}

/// A canvas that only turns is drawn at 1, 0.5, 2 and the like as at a size
/// next to it, at every angle.
#[test]
fn a_canvas_that_turns_is_drawn_as_at_a_hair_less() {
    for size in [1.0, 0.5, 2.0, 2f64.sqrt()] {
        let (a, b) = (turning(size), turning(size * (1.0 - 1e-7)));
        let (mut r, mut s) = (renderer(true), renderer(true));
        for k in 0..12 {
            let t = 0.04 + 0.075 * k as f64;
            let (x, report) = r.render_rgba8(&a, t).unwrap();
            let (y, _) = s.render_rgba8(&b, t).unwrap();
            assert!(report.mb_samples > 1, "no blur at t={t}");
            let worst = x.iter().zip(&y).map(|(p, q)| p.abs_diff(*q)).max().unwrap();
            assert!(
                worst <= 2,
                "size {size}, t={t}: {worst} levels from a hair's difference"
            );
        }
    }
}

/// Sizes a hundred-thousandth apart, across every size where lines are added or
/// taken away, look the same.
#[test]
fn nothing_jumps_as_a_canvas_changes_its_size() {
    let mut r = renderer(true);
    for around in [0.5, 2f64.sqrt() / 2.0, 1.0, 2f64.sqrt(), 2.0, 1.1, 1.37] {
        let mut before: Option<Vec<u8>> = None;
        for i in -12..=12 {
            let (now, _) = r.render_rgba8(&turning(around * (1.0 + i as f64 * 1e-5)), 0.5).unwrap();
            if let Some(b) = &before {
                let worst = now.iter().zip(b).map(|(p, q)| p.abs_diff(*q)).max().unwrap();
                assert!(worst <= 2, "around {around}, step {i}: {worst} levels");
            }
            before = Some(now);
        }
    }
}

/// Scenes put together at random.
struct Scenes {
    dice: Dice,
    nodes: Value,
    n: usize,
    /// Some of it is on quads.
    quads: bool,
}

impl Scenes {
    fn add(&mut self, node: Value) -> String {
        let id = format!("n{:03}", self.n);
        self.n += 1;
        self.nodes[&id] = node;
        id
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.dice.roll() * n as f64) as usize % n
    }

    /// `v`, or half the time something that goes from there to `to` in a
    /// second.
    fn going(&mut self, v: Value, to: Value) -> Value {
        match self.pick(2) {
            0 => v,
            _ => json!({"keys": [{"t": 0, "v": v, "ease": "linear"}, {"t": 1, "v": to}]}),
        }
    }

    fn part(&mut self, a: f64, b: f64) -> Value {
        json!(self.dice.of(a, b))
    }

    /// One of the things scenes are made of.
    fn leaf(&mut self) -> String {
        let at = [self.dice.of(20.0, 300.0), self.dice.of(10.0, 170.0)];
        let far = [60.0, 300.0, 1500.0][self.pick(3)];
        // (There at half a second, when it is looked at.)
        let half = [self.dice.of(-far, far) / 2.0, self.dice.of(-far, far) / 2.0];
        let place = self.going(
            json!([at[0] - half[0], at[1] - half[1]]),
            json!([at[0] + half[0], at[1] + half[1]]),
        );
        let fill = color(&mut self.dice);
        let size = self.dice.of(8.0, 90.0);
        match self.pick(14) {
            0 => {
                let (w, h) = (self.dice.of(20.0, 150.0), self.dice.of(20.0, 100.0));
                let kind = ["rect", "ellipse"][self.pick(2)];
                self.add(json!({"op": "shape", "params": {"kind": kind, "center": place, "size": [w, h], "color": fill, "radius": 6}}))
            }
            1 => {
                let (from, to) = (color(&mut self.dice), color(&mut self.dice));
                let kind = ["linear", "radial"][self.pick(2)];
                let ends = match kind {
                    "linear" => json!({"kind": kind, "a": format!("{}60", &from[..7]), "b": format!("{}90", &to[..7]),
                        "start": [at[0], 0], "end": [at[0] + 60.0, 150]}),
                    _ => {
                        json!({"kind": kind, "a": from, "b": format!("{}00", &to[..7]), "center": place, "radius": size})
                    }
                };
                self.add(json!({"op": "gradient", "params": ends}))
            }
            2 => self
                .add(json!({"op": "text", "params": {"text": "Rain", "size": 40, "color": fill, "position": place}})),
            // One whose letters come one by one: a picture.
            5 => {
                let shown = self.going(json!(1.5), json!(3.5));
                self.add(
                    json!({"op": "text", "params": {"text": "Rain", "size": 40, "color": fill, "position": place,
                    "reveal": shown}}),
                )
            }
            // A stroke that is drawn, or a dash that goes along it.
            6 | 7 => {
                let d = polygon(&mut self.dice, 6, 0.0, 0.0, size);
                let mut p =
                    json!({"d": d, "color": fill, "position": place, "stroke": 5, "join": "round", "cap": "round"});
                match self.pick(3) {
                    0 => p["trim_end"] = json!({"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 1}]}),
                    1 => p["trim_start"] = json!({"keys": [{"t": 0.5, "v": 0, "ease": "linear"}, {"t": 0.6, "v": 1}]}),
                    _ => {
                        p["dash"] = json!([18, 12]);
                        p["dash_offset"] = json!({"keys": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 1, "v": 400}]});
                    }
                }
                self.add(json!({"op": "path", "params": p}))
            }
            // Paper, cloth, fur.
            8 => {
                let d = polygon(&mut self.dice, 5, 0.0, 0.0, size);
                let kind = ["paper", "grain", "hatch", "weave", "fur", "halftone"][self.pick(6)];
                self.add(
                    json!({"op": "path", "params": {"d": d, "color": fill, "position": place, "texture": kind,
                    "texture_amount": 0.8}}),
                )
            }
            // There one moment, gone the next, as it goes by or stays.
            9 => {
                let far = if at[1] < 90.0 { 90.0 } else { 0.0 };
                let place = json!({"keys": [{"t": 0, "v": [at[0] - far, at[1]], "ease": "linear"}, {"t": 1, "v": [at[0] + far, at[1]]}]});
                let d = polygon(&mut self.dice, 5, 0.0, 0.0, size);
                let at = 0.5 + self.dice.of(-0.005, 0.005);
                let (a, b) = (self.part(0.0, 1.0), self.part(0.0, 1.0));
                let gone = json!({"keys": [{"t": at - 0.0005, "v": a, "ease": "linear"}, {"t": at + 0.0005, "v": b}]});
                self.add(json!({"op": "path", "params": {"d": d, "color": fill, "position": place, "opacity": gone}}))
            }
            3 | 4 => {
                let d = polygon(&mut self.dice, 5, 0.0, 0.0, size);
                let turn = self.dice.of(0.0, 360.0);
                let turn = self.going(json!(turn), json!(turn + 200.0));
                let sharp = self
                    .add(json!({"op": "path", "params": {"d": d, "color": fill, "position": place, "rotation": turn}}));
                let r = self.dice.of(1.0, 14.0);
                self.add(json!({"op": "blur", "inputs": {"source": sharp}, "params": {"radius": r}}))
            }
            _ => {
                let sides = 3 + self.pick(5);
                let d = polygon(&mut self.dice, sides, 0.0, 0.0, size);
                let faint = self.part(0.3, 1.0);
                let faint = self.going(json!(1), faint);
                let mut p = json!({"d": d, "color": fill, "position": place, "opacity": faint});
                // Parts of a limb, lit as one; some don't show.
                if self.pick(3) == 0 {
                    p["limb"] = json!("arm");
                    if self.pick(3) == 0 {
                        p["opacity"] = json!(0);
                    }
                }
                self.add(json!({"op": "path", "params": p}))
            }
        }
    }

    /// A scene on a quad (of enough shapes to be drawn as a picture first).
    fn on_quad(&mut self) -> String {
        let mut a = self.leaf();
        for _ in 0..9 {
            let top = self.leaf();
            a = self.add(json!({"op": "over", "inputs": {"fg": top, "bg": a}}));
        }
        let mut d = |a: f64, b: f64| self.dice.of(a, b);
        let quad = [
            d(10.0, 120.0),
            d(5.0, 70.0),
            d(190.0, 310.0),
            d(5.0, 70.0),
            d(190.0, 310.0),
            d(110.0, 175.0),
            d(10.0, 120.0),
            d(110.0, 175.0),
        ];
        let by = [d(-60.0, 60.0), d(-30.0, 30.0)];
        let (mut from, mut to) = (quad, quad);
        for k in 0..8 {
            from[k] -= by[k % 2];
            to[k] += by[k % 2];
        }
        let corners = self.going(json!(from), json!(to));
        let mut p = json!({"corners": corners});
        if self.pick(2) == 0 {
            let (x, y) = (self.dice.of(0.0, 100.0), self.dice.of(0.0, 60.0));
            p["source_rect"] = self.going(json!([x, y, 200, 110]), json!([x + 20.0, y, 200, 110]));
        }
        self.add(json!({"op": "corner_pin", "params": p, "inputs": {"source": a}}))
    }

    /// A scene `deep` levels deep.
    fn scene(&mut self, deep: usize) -> String {
        if self.quads && deep < 3 && self.pick(4) == 0 {
            let id = self.on_quad();
            if self.pick(6) == 0 {
                self.nodes[&id]["timing"] = [json!({"in": 0.2, "out": 0.8}), json!({"in": 0.7})][self.pick(2)].clone();
            }
            return id;
        }
        if deep == 0 || self.pick(8) == 0 {
            return self.leaf();
        }
        let a = self.scene(deep - 1);
        let kind = self.pick(28);
        let one = |op: &str, params: Value| json!({"op": op, "params": params, "inputs": {"source": a}});
        let node = match kind {
            0 => {
                let (from, to) = (self.part(0.2, 1.0), self.part(0.2, 1.0));
                let k = self.going(from, to);
                one("opacity", json!({"opacity": k}))
            }
            1 | 2 => {
                let (x, y) = (self.dice.of(-30.0, 30.0), self.dice.of(-20.0, 20.0));
                let (turn, size) = (self.dice.of(-40.0, 40.0), self.dice.of(0.5, 1.6));
                let far = [60.0, 300.0, 1500.0][self.pick(3)];
                // (There at half a second, when it is looked at.)
                let half = self.dice.of(-far, far) / 2.0;
                let p = self.going(json!([160.0 + x - half, 90.0 + y]), json!([160.0 + x + half, 90.0 + y]));
                let r = self.going(json!(turn), json!(turn + 60.0));
                one(
                    "transform",
                    json!({"anchor": [160, 90], "position": p, "rotation": r, "scale": size}),
                )
            }
            3 => one("levels", json!({"in_black": 0.1, "in_white": 0.9, "gamma": 1.3})),
            4 => one("adjust", json!({"exposure": 0.4, "saturation": 0.5, "contrast": 1.2})),
            5 => one("tint", json!({"dark": "#102040", "light": "#f0e0c0"})),
            6 => one("invert", json!({"amount": 0.7})),
            7 => {
                let x = self.dice.of(0.0, 120.0);
                let rect = self.going(json!([x, 20, 160, 120]), json!([x + 90.0, 20, 160, 120]));
                one("crop", json!({"rect": rect}))
            }
            8 => one("threshold", json!({"level": 0.3, "softness": 0.2})),
            9 => one("relight", json!({"color": "#ffb060", "amount": 0.4})),
            10..=12 => {
                let b = self.scene(deep - 1);
                let mode = ["alpha", "alpha_inverted", "luma", "luma_inverted"][self.pick(4)];
                json!({"op": "mask", "params": {"mode": mode}, "inputs": {"source": a, "matte": b}})
            }
            13 | 14 => {
                let b = self.scene(deep - 1);
                let mode = ["multiply", "screen", "add", "overlay", "darken", "soft_light"][self.pick(6)];
                let k = self.part(0.4, 1.0);
                json!({"op": "blend", "params": {"mode": mode, "opacity": k}, "inputs": {"fg": a, "bg": b}})
            }
            15 => {
                let b = self.scene(deep - 1);
                let how = ["in", "out", "atop", "xor", "plus", "multiply"][self.pick(6)];
                json!({"op": "composite", "params": {"operator": how}, "inputs": {"fg": a, "bg": b}})
            }
            16 => {
                let b = self.scene(deep - 1);
                let t = self.part(0.2, 0.8);
                json!({"op": "mix", "params": {"t": t}, "inputs": {"a": a, "b": b}})
            }
            // Some of it a picture.
            17 => one("wave", json!({"amplitude": 6, "wavelength": 50})),
            18 | 19 => {
                // (A band along the edges, or one that looks for them from afar.)
                let (kind, wide) = [("directional", 5), ("point", 40)][self.pick(2)];
                let angle = self.dice.of(-180.0, 180.0);
                let angle = self.going(json!(angle), json!(angle + 90.0));
                one(
                    "toon",
                    json!({"kind": kind, "angle": angle, "light": [160, 40], "lit_width": wide, "shade_width": 9}),
                )
            }
            _ => {
                let b = self.scene(deep - 1);
                let (from, to) = (self.part(0.4, 1.0), self.part(0.4, 1.0));
                let k = self.going(from, to);
                json!({"op": "over", "params": {"opacity": k}, "inputs": {"fg": a, "bg": b}})
            }
        };
        let id = self.add(node);
        // Some are there for a while only: then what they do is not done.
        if self.pick(6) == 0 {
            self.nodes[&id]["timing"] = [json!({"in": 0.2, "out": 0.8}), json!({"in": 0.7})][self.pick(2)].clone();
        }
        id
    }
}

/// The scenes from here on hold quads.
const QUADS: u64 = 10_000;

/// A scene put together at random, over a sky.
fn random(seed: u64) -> Document {
    let mut s = Scenes {
        dice: Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1),
        nodes: json!({"sky": {"op": "solid", "params": {"color": "#7090a0"}}}),
        n: 0,
        quads: seed >= QUADS,
    };
    let mut below = "sky".to_string();
    for _ in 0..4 {
        let top = s.scene(3);
        below = s.add(json!({"op": "over", "inputs": {"fg": top, "bg": below}}));
    }
    // (Enough shapes for a canvas.)
    for _ in 0..8 {
        let top = s.leaf();
        below = s.add(json!({"op": "over", "inputs": {"fg": top, "bg": below}}));
    }
    doc(&s.nodes, &below)
}

/// Whatever scenes are made of, and however that is put together.
/// (ULTRAFAST_TEST_SEEDS=from,to: other ones.)
#[test]
fn scenes_put_together_at_random_match() {
    let seeds = std::env::var("ULTRAFAST_TEST_SEEDS").ok();
    match seeds.as_deref().and_then(|s| s.split_once(',')) {
        Some((a, b)) => scenes_match(a.parse().unwrap(), b.parse().unwrap()),
        None => scenes_match(1, 13),
    }
}

/// The same with some of it put on quads.
#[test]
fn scenes_on_quads_match() {
    scenes_match(QUADS, QUADS + 8);
}

/// They are the same to the last bit whichever of their frames were drawn
/// before: several workers, who draw some of a film's frames each, draw the
/// film that one draws. (ULTRAFAST_TEST_SEEDS=from,to: other ones.)
#[test]
fn scenes_put_together_at_random_do_not_depend_on_the_frames_before() {
    let seeds = std::env::var("ULTRAFAST_TEST_SEEDS").ok();
    let seeds: Vec<u64> = match seeds.as_deref().and_then(|s| s.split_once(',')) {
        Some((a, b)) => (a.parse().unwrap()..b.parse().unwrap()).collect(),
        None => (101..121).chain(QUADS + 20..QUADS + 30).collect(),
    };
    let mut bad = Vec::new();
    for seed in seeds {
        let d = random(seed);
        let (mut one, mut other) = (renderer(true), renderer(true));
        for r in [&mut one, &mut other] {
            r.set_canvas_plates(seed % 2 == 0);
        }
        // (Nor on whether there is room to keep anything.)
        if seed % 3 == 0 {
            other.set_slot_budget(0);
        }
        let (alone, _) = one.render_rgba8(&d, 0.5).unwrap();
        for before in [0.8, 0.2, 0.47] {
            other.render_rgba8(&d, before).unwrap();
            let (after, _) = other.render_rgba8(&d, 0.5).unwrap();
            let far = || alone.iter().zip(&after).map(|(a, b)| a.abs_diff(*b));
            if let Some(worst) = far().max().filter(|w| *w > 0) {
                bad.push(format!(
                    "seed {seed} after {before}: worst {worst}, {} differ",
                    far().filter(|d| *d > 0).count()
                ));
            }
        }
    }
    assert!(bad.is_empty(), "{}:\n{}", bad.len(), bad.join("\n"));
}

fn scenes_match(from: u64, to: u64) {
    let mut bad = Vec::new();
    let mut drawn = 0;
    for seed in from..to {
        let d = random(seed);
        let mut new = renderer(true);
        let (a, report) = new.render_rgba8(&d, 0.5).unwrap();
        // (One of a few paths is drawn as ever.)
        drawn += canvases(&new).min(1);
        let n = report.mb_samples;
        // (What goes as one is drawn once where that saves enough: in frames
        // that are larger.)
        new.set_canvas_plates(true);
        let (once, _) = new.render_rgba8(&d, 0.5).unwrap();
        let exact = averaged(&d, 0.5, n);
        let far = |(x, y): (&u8, &u8)| x.abs_diff(*y);
        let far_from = |a: &[u8], b: &[u8]| {
            let all = || a.iter().zip(b).map(far);
            (all().max().unwrap(), all().filter(|d| *d > 4).count())
        };
        // (Light past white is cut off in each of those pictures, but only at
        // the end in one that is blurred as it is drawn: the nearer counts.)
        let mut old = None;
        // (What is drawn once and moved is read between its texels: a trace
        // softer, texture above all.)
        for (how, a, limit) in [("as it is", a, (8, 60)), ("what goes as one once", once, (32, 500))] {
            let (mut before, mut b) = ((0, 0), exact.clone());
            if a.iter().zip(&b).any(|(x, y)| x.abs_diff(*y) > 4) {
                let old: &Vec<u8> = old.get_or_insert_with(|| {
                    let mut fixed = d.clone();
                    let mb = fixed.format.motion_blur.as_mut().unwrap();
                    (mb.samples, mb.max_samples) = (n, Some(n));
                    renderer(false).render_rgba8(&fixed, 0.5).unwrap().0
                });
                before = far_from(old, &b);
                for ((x, y), z) in a.iter().zip(&mut b).zip(old) {
                    if x.abs_diff(*z) < x.abs_diff(*y) {
                        *y = *z;
                    }
                }
            }
            let (worst, off) = far_from(&a, &b);
            eprintln!(
                "seed {seed}, {how}: {n} samples, worst {worst}, {off} off by more than 4 (one by one: {before:?})"
            );
            // (Layers that are pictures are blurred one by one, then laid over
            // one another, as ever: no further off than it was.)
            let near = worst <= limit.0 && off <= limit.1;
            if !near && (worst > before.0.saturating_add(4) || off > before.1 + before.1 / 8) {
                bad.push((seed, how, worst, off));
            }
        }
    }
    assert!(drawn * 10 > (to - from) as usize * 9, "only {drawn} on canvases");
    assert!(bad.is_empty(), "seed, how, worst, off by more than 4: {bad:?}");
}

/// A soft, lit stripe down a floor that is seen in bands, each moved and laid
/// on a quad, is whole on all of them: it is drawn once, as far as any of them
/// reads it, more than three frames. (It ended where the frame did, and in a
/// document without motion blur at 8192 texels.)
#[test]
fn a_soft_stripe_down_a_floor_of_bands_is_whole() {
    const TALL: f64 = 1800.0;
    let (w, h) = (324u32, 576u32);
    let floor = |blur: bool, bands: usize| {
        let bar = |x0: f64, y0: f64, x1: f64, y1: f64, color: &str| json!({"op": "path", "params": {"d": format!("M{x0} {y0}H{x1}V{y1}H{x0}Z"), "color": color}});
        let mut nodes = json!({
            "sky": {"op": "solid", "params": {"color": "#203040"}},
            "ground": bar(-150.0, 0.0, 474.0, TALL, "#806040"),
            "stripe": bar(240.0, 15.0, 270.0, TALL - 15.0, "#30c0d0"),
        });
        nodes["stripe"]["params"]["feather"] = json!(12);
        let mut on = vec!["ground".to_string()];
        for i in 0..14 {
            let y = 30.0 + i as f64 * 123.0;
            nodes[format!("r{i}")] = bar(-120.0, y, 210.0, y + 18.0, "#d0c0a0");
            on.push(format!("r{i}"));
        }
        on.push("stripe".into());
        nodes["all"] = json!({"op": "over", "inputs": on});
        nodes["lit"] = json!({"op": "toon", "inputs": {"source": "all"}, "params": {"angle": -120, "lit_width": 1, "shade_width": 2}});
        let mut out = "sky".to_string();
        let (tall, high) = (TALL / bands as f64, 516.0 / bands as f64);
        for k in 0..bands {
            let (top, end) = (60.0 + high * k as f64, 60.0 + high * (k + 1) as f64);
            nodes[format!("t{k}")] = json!({"op": "transform", "inputs": {"source": "lit"}, "params": {
                "anchor": [162, tall * (k as f64 + 0.5)], "position": [162, 288], "scale": 0.4}});
            nodes[format!("pin{k}")] = json!({"op": "corner_pin", "inputs": {"source": format!("t{k}")}, "params": {
                "corners": [30, top, 294, top, 294, end, 30, end],
                "source_rect": [30, 288.0 - tall * 0.2, 264, tall * 0.4]}});
            nodes[format!("p{k}")] = json!({"op": "over", "inputs": {"fg": format!("pin{k}"), "bg": out}});
            out = format!("p{k}");
        }
        let mut format = json!({"width": w, "height": h, "fps": 30, "duration": 2});
        if blur {
            format["motion_blur"] = json!({"samples": 2, "max_samples": 8, "shutter": 0.5});
        }
        let doc = json!({"version": 1, "format": format, "output": out, "nodes": nodes});
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        r.render_rgba8(&Document::from_json(&doc.to_string()).unwrap(), 0.5)
            .unwrap()
            .0
    };
    for bands in [2, 4] {
        for (px, name) in [false, true]
            .map(|blur| floor(blur, bands))
            .iter()
            .zip(["still", "blurred"])
        {
            // The stripe, in each row well inside the floor.
            for y in 80..h as usize - 20 {
                let row = &px[y * w as usize * 4..][..w as usize * 4];
                let blue = row.chunks_exact(4).filter(|p| p[2] > 110 && p[0] < 120).count();
                assert!(blue > 4, "{name}, {bands} bands: no stripe in row {y}");
            }
        }
    }
}
