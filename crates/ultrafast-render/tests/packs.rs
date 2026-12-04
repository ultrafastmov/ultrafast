//! Documents that use parts of packs, in pixels.

use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_graph::pack::{Pack, Store};
use ultrafast_render::Renderer;

const W: usize = 320;
const H: usize = 200;

/// A folder of packs, with one: a lamp on a post, and a figure with one arm.
struct Packs(PathBuf);

impl Packs {
    fn new(name: &str) -> Packs {
        let root = std::env::temp_dir().join(format!("ultrafast-packpixels-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let p = Packs(root);
        p.write(
            "lamp",
            json!({"about": "a lamp", "params": {"post": "#404040", "lit": 0, "position": [0, 0], "scale": 1, "flip": false},
                "presets": {"night": {"lit": 1}}, "inputs": ["moth"], "optional": ["moth"], "points": {"bulb": [0, -60]},
                "nodes": {
                    "post": {"op": "path", "params": {"d": "M-4 0h8v-50h-8Z", "color": "$post"}},
                    "bulb": {"op": ":bulb", "params": {"shine": "$lit"}},
                    "arm": {"op": "path", "params": {"d": "M4 -50h20v6h-20Z", "color": "$post"}},
                    "all": {"op": "over", "inputs": ["post", "arm", "bulb", "$moth"]},
                    "placed": {"op": "transform", "inputs": {"source": "all"}, "params": {"anchor": [0, 0], "position": "$position",
                        "scale": {"expr": ["$scale * (1 - 2 * $flip)", "$scale"]}}}},
                "output": "placed"}),
        );
        p.write(
            "bulb",
            json!({"about": "its bulb", "hidden": true, "params": {"shine": 0}, "nodes": {
                    "glass": {"op": "path", "params": {"kind": "circle", "center": [0, -60], "radius": 12, "color": "#202020"}},
                    "light": {"op": "path", "params": {"kind": "circle", "center": [0, -60], "radius": 12, "color": "#ffe080", "opacity": "$shine"}},
                    "o": {"op": "over", "inputs": ["glass", "light"]}}, "output": "o"}),
        );
        p.write(
            "waver",
            json!({"about": "a figure", "params": {"coat": "#804020"}, "rest": "figure", "nodes": {
                    "body": {"op": "path", "params": {"d": "M-10 -60h20v60h-20Z", "color": "$coat"}},
                    "arm": {"op": "path", "params": {"d": "M-5 -60h10v40h-10Z", "color": "#0040ff"}},
                    "figure": {"op": "rig", "items": [{"id": "body", "pivot": [0, 0], "source": "body"},
                        {"id": "arm", "parent": "body", "pivot": [0, -60], "source": "arm"}]}},
                "output": "figure"}),
        );
        std::fs::write(
            p.0.join("toys/1.0.0/pack.json"),
            r#"{"pack": 1, "name": "toys", "version": "1.0.0", "title": "Toys", "about": "x", "license": "CC0-1.0"}"#,
        )
        .unwrap();
        p
    }

    fn write(&self, part: &str, json: Value) {
        let dir = self.0.join("toys/1.0.0/parts");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{part}.json")), json.to_string()).unwrap();
    }

    fn store(&self) -> Arc<Store> {
        Arc::new(Store::new(vec![self.0.clone()]))
    }

    fn doc(&self, nodes: Value) -> Document {
        let mut d = Document::from_json(
            &json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 4},
                "packs": {"toys": "1.0.0"}, "output": "o", "nodes": nodes})
            .to_string(),
        )
        .unwrap();
        d.load_packs(self.store());
        d
    }
}

impl Drop for Packs {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn at(px: &[u8], x: usize, y: usize) -> [u8; 4] {
    px[(y * W + x) * 4..][..4].try_into().unwrap()
}

#[test]
fn parts_draw_as_any_node_and_freezing_changes_nothing() {
    let p = Packs::new("draw");
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let nodes = json!({
        "sky": {"op": "solid", "params": {"color": "#102030"}},
        "a": {"op": "toys:lamp", "params": {"position": [60, 150], "preset": "night", "post": "#c00000"}},
        "b": {"op": "toys:lamp", "params": {"position": [160, 150], "flip": true, "scale": {"keys": [[0, 1], [2, 2]]}}, "inputs": {"moth": "m"}},
        "m": {"op": "path", "params": {"kind": "circle", "center": [0, -90], "radius": 5, "color": "#ffffff"}},
        "w": {"op": "toys:waver", "params": {"position": [260, 150], "coat": "#00a000", "turn_arm": {"keys": [[0, 0], [1, -90]]}}},
        "o": {"op": "over", "inputs": ["sky", "a", "b", "w"]}});
    let doc = p.doc(nodes);
    let issues = ultrafast_render::schema::check(&doc);
    assert!(issues.iter().all(|i| i.severity == "info"), "{issues:?}");
    let px = r.render_rgba8(&doc, 1.0).unwrap().0;
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    assert_eq!(at(&px, 60, 120), [0xc0, 0, 0, 255], "its own color");
    assert_eq!(at(&px, 75, 103), [0xc0, 0, 0, 255], "an arm to the right");
    assert_eq!(at(&px, 60, 90), [0xff, 0xe0, 0x80, 255], "the preset lights it");
    // Flipped, one and a half times the size, dark, with a moth.
    assert_eq!(at(&px, 160, 120), [0x40, 0x40, 0x40, 255]);
    assert_eq!(at(&px, 142, 79), [0x40, 0x40, 0x40, 255], "an arm to the left");
    assert_eq!(at(&px, 160, 60), [0x20, 0x20, 0x20, 255]);
    assert_eq!(at(&px, 160, 15), [255, 255, 255, 255], "what it was given");
    // What it lists no setting for goes to its rig.
    assert_eq!(at(&px, 260, 130), [0, 0xa0, 0, 255]);
    assert_eq!(at(&px, 290, 90), [0, 0x40, 0xff, 255], "the arm is out");
    // It faces left, and goes where it walks to: what it is given is given
    // once.
    let turned = p.doc(json!({
        "a": {"op": "toys:waver", "params": {"position": [160, 150], "flip": true, "turn_arm": -90}},
        "b": {"op": "toys:waver", "params": {"position": [40, 150], "travel": {"keys": [[0, 0], [1, 200]]}}},
        "o": {"op": "over", "inputs": ["a", "b"]}}));
    let px = r.render_rgba8(&turned, 1.0).unwrap().0;
    assert_eq!(at(&px, 130, 90), [0, 0x40, 0xff, 255], "its arm is out to the left");
    assert_eq!(at(&px, 190, 90)[3], 0);
    assert_eq!(at(&px, 240, 130), [0x80, 0x40, 0x20, 255], "it has walked there");
    assert_eq!(at(&px, 40, 130)[3], 0);
    // Frozen, saved and read with no pack in reach, it is the same picture.
    let mut frozen = doc.clone();
    assert_eq!(frozen.freeze().unwrap(), 3);
    let mut alone = Document::from_json(&frozen.to_json()).unwrap();
    alone.load_packs(Arc::new(Store::new(Vec::new())));
    for t in [0.0, 0.7, 1.0, 3.0] {
        let a = r.render_rgba8(&doc, t).unwrap().0;
        let b = r.render_rgba8(&alone, t).unwrap().0;
        assert!(a == b, "at {t}");
    }
    // And the document itself holds no part.
    assert!(!doc.to_json().contains("placed"));
}

#[test]
fn what_is_not_the_pack_it_was_made_with_is_not_drawn() {
    let p = Packs::new("other");
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let uses = |version: &str| {
        let mut d = p.doc(json!({"o": {"op": "toys:lamp", "params": {"position": [60, 150]}}}));
        d.packs = [("toys".to_string(), version.to_string())].into();
        d.load_packs(p.store());
        d
    };
    let error = |r: &mut Renderer, d: &Document| r.render_rgba8(d, 0.0).map(|_| ()).unwrap_err().to_string();
    // Another version, a part there is none of, a pack that isn't there.
    let e = error(&mut r, &uses("2.0.0"));
    assert!(
        e.contains("`toys` 2.0.0 is not on this computer (there is 1.0.0)"),
        "{e}"
    );
    let e = error(&mut r, &p.doc(json!({"o": {"op": "toys:lamb"}})));
    assert!(e.contains("no part `lamb` (did you mean `lamp`?)"), "{e}");
    let e = error(&mut r, &p.doc(json!({"o": {"op": "other:thing"}})));
    assert!(e.contains("`other:thing`"), "{e}");
    // Named with a fingerprint of something else.
    let e = error(&mut r, &uses("1.0.0#0123456789abcdef"));
    assert!(e.contains("still being drawn"), "{e}");
    // It draws when it is the one.
    assert!(r.render_rgba8(&uses("1.0.0"), 0.0).is_ok());
    assert!(Pack::open(&p.0.join("toys/1.0.0")).unwrap().print().is_none());
}

/// What is too long for one kernel is drawn in several, and looks as the
/// frozen film draws it (cut too, as any film's kernels are, though not
/// always in the same places): also where a camera goes close, and where a
/// warp moves it.
#[test]
fn a_part_too_long_for_one_kernel_stays_sharp() {
    let p = Packs::new("long");
    let mut nodes = serde_json::Map::new();
    let mut names = Vec::new();
    for i in 0..280 {
        let (x, y) = (4 + i * 37 % 312, 4 + i * 91 % 192);
        let color = format!("#{:06x}", (i * 791_900 + 4096) % 0xff_ffff);
        let kind = if i % 2 == 0 { "rect" } else { "circle" };
        let shape = json!({"op": "shape", "params": {"kind": kind, "center": [x, y], "size": [7 + i % 5, 5 + i % 4], "radius": 2 + i % 3, "color": color}});
        nodes.insert(format!("s{i}"), shape);
        names.push(format!("s{i}"));
    }
    nodes.insert("all".into(), json!({"op": "over", "inputs": names}));
    nodes.insert(
        "way".into(),
        json!({"op": "wave", "inputs": {"source": "all"}, "params": {"amplitude": 2}}),
    );
    p.write("many", json!({"about": "many shapes", "nodes": nodes, "output": "all"}));
    p.write(
        "waving",
        json!({"about": "many shapes", "nodes": nodes, "output": "way"}),
    );
    let close = json!({"anchor": [160, 100], "position": [160, 100], "scale": 4});
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    for (part, how, params) in [
        ("many", "transform", close.clone()),
        (
            "many",
            "camera2d",
            json!({"zoom": {"keys": [[0, 1], [2, 5]]}, "look": {"keys": [[0, [160, 100]], [2, [190, 80]]]}}),
        ),
        ("waving", "transform", close),
    ] {
        let (port, seen) = if how == "camera2d" {
            ("scene", "world")
        } else {
            ("source", "a")
        };
        let doc = p.doc(json!({"sky": {"op": "solid", "params": {"color": "#e8e2d6"}},
            "a": {"op": format!("toys:{part}")}, "world": {"op": "scene2d", "items": [{"source": "a", "parallax": 1}]},
            "z": {"op": how, "inputs": {port: seen}, "params": params},
            "o": {"op": "over", "inputs": ["sky", "z"]}}));
        assert_eq!(doc.pack_troubles().iter().find(|t| t.error), None);
        let mut frozen = doc.clone();
        frozen.freeze().unwrap();
        let mut alone = Document::from_json(&frozen.to_json()).unwrap();
        alone.load_packs(Arc::new(Store::new(Vec::new())));
        assert!(doc.holds_packs() && !alone.holds_packs());
        // The most shapes any one kernel draws.
        let most = |r: &Renderer| {
            let p = r.plan().unwrap();
            let shapes = p
                .groups
                .iter()
                .map(|g| g.nodes.iter().filter(|&&i| p.nodes[i].def.name == "shape").count());
            shapes.max().unwrap_or(0)
        };
        let a = r.render_rgba8(&doc, 1.5).unwrap().0;
        r.prepare(&doc).unwrap();
        let packed = most(&r);
        let b = r.render_rgba8(&alone, 1.5).unwrap().0;
        r.prepare(&alone).unwrap();
        assert!(packed < 280 && most(&r) < 280, "{part}: it was not cut");
        let off = a.iter().zip(&b).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(off <= 2, "{part} under {how}: {off}");
        // (It shows something.)
        assert!(
            a.chunks_exact(4).filter(|p| *p != &a[..4]).count() > W * H / 20,
            "{part} under {how}"
        );
    }
}

/// A session that edits a document looks its parts up again.
#[test]
fn edits_bring_in_the_parts_they_name() {
    let p = Packs::new("edit");
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let mut doc = p.doc(json!({"o": {"op": "solid", "params": {"color": "#102030"}}}));
    assert!(doc.borrowed().is_empty());
    doc.apply(&[ultrafast_graph::Edit::AddNode {
        id: "lamp".into(),
        node: serde_json::from_value(json!({"op": "toys:lamp", "params": {"position": [60, 150]}})).unwrap(),
    }])
    .unwrap();
    doc.apply(&[ultrafast_graph::Edit::SetOutput { node: "lamp".into() }])
        .unwrap();
    assert_eq!(doc.borrowed().len(), 2);
    let px = r.render_rgba8(&doc, 0.0).unwrap().0;
    assert_eq!(at(&px, 60, 120), [0x40, 0x40, 0x40, 255]);
    // Taken out again, its parts go with it.
    doc.apply(&[
        ultrafast_graph::Edit::SetOutput { node: "o".into() },
        ultrafast_graph::Edit::RemoveNode { id: "lamp".into() },
    ])
    .unwrap();
    assert!(doc.borrowed().is_empty());
}

/// A drawing laid over itself, moved, `n` times: each time doubles it.
fn doubled(n: usize) -> Value {
    let mut nodes = serde_json::Map::new();
    nodes.insert(
        "x0".into(),
        json!({"op": "path", "params": {"d": "M0 0h9v9h-9Z", "color": "#c00000"}}),
    );
    for i in 1..=n {
        nodes.insert(
            format!("t{i}"),
            json!({"op": "transform", "inputs": {"source": format!("x{}", i - 1)}, "params": {"position": [i, 1]}}),
        );
        nodes.insert(
            format!("x{i}"),
            json!({"op": "over", "inputs": {"fg": format!("t{i}"), "bg": format!("x{}", i - 1)}}),
        );
    }
    json!({"about": "x", "nodes": nodes, "output": format!("x{n}")})
}

/// What would double without end is refused before it fills the memory.
#[test]
fn what_doubles_itself_is_refused_at_once() {
    let p = Packs::new("much");
    p.write("endless", doubled(45));
    p.write("twice", doubled(5));
    let film =
        |op: &str| p.doc(json!({"a": {"op": op}, "sky": {"op": "solid"}, "o": {"op": "over", "inputs": ["sky", "a"]}}));
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let begun = std::time::Instant::now();
    let doc = film("toys:endless");
    assert!(
        doc.pack_troubles().iter().all(|t| !t.error),
        "{:?}",
        doc.pack_troubles()
    );
    let e = r.render_rgba8(&doc, 0.0).err().expect("refused").to_string();
    assert!(e.contains("comes to more than 150000 nodes"), "{e}");
    assert!(begun.elapsed().as_secs() < 60, "{:?}", begun.elapsed());
    let px = r.render_rgba8(&film("toys:twice"), 0.0).unwrap().0;
    assert_eq!(at(&px, 4, 4), [0xc0, 0, 0, 255]);
}

/// A curve is more lines the larger it is drawn: so many, and no more.
#[test]
fn curves_drawn_very_large_are_refused() {
    let p = Packs::new("large");
    let d: String = (0..30_000)
        .map(|i| {
            format!(
                "C{} {} {} {} {} {}",
                i * 37 % 90,
                i * 91 % 90,
                i * 53 % 90,
                i * 17 % 90,
                i * 71 % 90,
                i * 29 % 90
            )
        })
        .collect();
    p.write(
        "knot",
        json!({"about": "x", "params": {"scale": 1}, "output": "k",
            "nodes": {"k": {"op": "path", "params": {"d": format!("M0 0{d}Z"), "scale": "$scale", "color": "#c00000"}}}}),
    );
    let film = |scale: f64| {
        let knots: Vec<String> = (0..6).map(|i| format!("k{i}")).collect();
        let mut nodes: serde_json::Map<String, Value> = knots
            .iter()
            .map(|k| (k.clone(), json!({"op": "toys:knot", "params": {"scale": scale}})))
            .collect();
        nodes.insert("o".into(), json!({"op": "over", "inputs": knots}));
        p.doc(Value::Object(nodes))
    };
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let few = film(1.0);
    assert!(
        few.pack_troubles().iter().all(|t| !t.error),
        "{:?}",
        few.pack_troubles()
    );
    let px = r.render_rgba8(&few, 0.0).unwrap().0;
    let e = r.render_rgba8(&film(1000.0), 0.0).err().expect("refused").to_string();
    assert!(e.contains("may come to 32000000 lines at most"), "{e}");
    // What is drawn next is as it was.
    assert!(r.render_rgba8(&few, 0.0).unwrap().0 == px);
}
