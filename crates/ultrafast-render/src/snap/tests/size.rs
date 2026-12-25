//! Parts that are drawn by how large they are seen.

use super::held::parts as things;
use super::*;

/// Parts that show what they are told as the width of a line: one alone, one
/// that hands it on to a part of its own, one that a figure with a place for
/// them has at hand. And a face: a dot for an eye, and one with a lid where it
/// is seen twice as large as it is drawn.
fn parts() -> Json {
    let told = |by: Json| {
        with(
            art(),
            json!({"params": {"d": "M0 0L10 0", "stroke": "#000", "stroke_width": by}}),
        )
    };
    let mark = |more: Json| {
        with(
            json!({"output": "m", "params": {"scaled_by": 1}, "nodes": {"m": told(json!("$scaled_by"))}}),
            more,
        )
    };
    let mut parts = things();
    let more = json!({
        "mark": mark(json!({})),
        "cup": mark(json!({"held": "cup", "points": {"grip": {"at": [0, -8], "angle": -90}, "foot": [0, 0]}})),
        "line": {"output": "l", "params": {"wide": 1}, "nodes": {"l": told(json!("$wide"))}},
        "hands_on": {"output": "o", "params": {"scaled_by": 1, "scale": 1}, "nodes": {
            "o": {"op": "line", "params": {"wide": {"expr": "$scaled_by * $scale"}}}}},
        "room": {"output": "both", "inputs": ["people"], "nodes": {
            "own": {"op": "mark"},
            "small": {"op": "transform", "inputs": {"source": "own"}, "params": {"scale": 0.5}},
            "large": {"op": "transform", "inputs": {"source": "$people"}, "params": {"scale": [3, 0.75]}},
            "both": {"op": "over", "inputs": {"bg": "small", "fg": "large"}}}},
        "face": {"output": "all", "params": {"scaled_by": 1}, "nodes": {
            "dot": with(art(), json!({"params": {"d": "M0 0H4V4Z", "opacity": {"expr": "1 - step(2, $scaled_by)"}}})),
            "eye": with(art(), json!({"params": {"d": "M0 0H4V4Z", "opacity": {"expr": "smoothstep(1.5, 2, $scaled_by)"}}})),
            "all": {"op": "over", "inputs": ["dot", "eye"]}}},
        "winks": {"output": "f", "params": {"scaled_by": 1}, "nodes": {"p": art(), "f": {"op": "rig",
            "params": {"pose_shut": {"expr": "step(2, $scaled_by)"}}, "items": [
                {"id": "lid", "source": "p", "pivot": [0, 0]}, {"pose": "shut", "lid": 90}]}}},
    });
    // And a person who bows their head where they are seen twice as large.
    let mut bows = parts["person"].clone();
    bows["params"]["scaled_by"] = json!(1);
    let figure = &mut bows["nodes"]["figure"];
    figure["params"]["pose_bow"] = json!({"expr": "step(2, $scaled_by)"});
    let poses = figure["items"].as_array_mut().unwrap();
    poses.push(json!({"pose": "bow", "head": 90}));
    let all = parts.as_object_mut().unwrap();
    all.extend(more.as_object().unwrap().clone());
    all.insert("bows".into(), bows);
    parts
}

fn stage(nodes: Json) -> Document {
    film(nodes, parts())
}

/// What the line `id` was told, on the film's clock.
fn told(flat: &Flat, id: &str, t: f64) -> f64 {
    let chain = flat.chains.get(id).map_or(&[][..], |c| c);
    let v = flat.doc.nodes[id].params["stroke_width"].eval(places::local(chain, t));
    v.unwrap()[0]
}

/// How much larger than it is drawn a px of the node `id` is in the picture,
/// from where its corners land.
fn seen(flat: &Flat, id: &str, by: &str, t: f64) -> f64 {
    let at = |p: P| lands_by(flat, id, by, p, t);
    let (o, x, y) = (at([0.0, 0.0]), at([10.0, 0.0]), at([0.0, 10.0]));
    let (a, b) = ([x[0] - o[0], x[1] - o[1]], [y[0] - o[0], y[1] - o[1]]);
    (a[0] * b[1] - a[1] * b[0]).abs().sqrt() / 10.0
}

fn over(source: &str, params: Json) -> Json {
    json!({"op": "transform", "inputs": {"source": source}, "params": params})
}

/// Whatever is over a part: transforms, a camera that closes in on layers at
/// their depths, a place it is in or given to, a figure that has it.
#[test]
fn a_part_knows_how_large_it_is_seen() {
    let flat = laid(&stage(json!({
        "plain": {"op": "mark"}, "says": {"op": "mark", "params": {"scaled_by": 7}},
        "a": {"op": "mark"}, "a_at": over("a", json!({"scale": 1.5, "rotation": 30})),
        "b": {"op": "mark", "timing": {"offset": 1.5, "speed": 2}},
        "b_at": over("b", json!({"scale": {"keys": [[0, 0.5], [6, 2]]}, "skew": 20})),
        "c": {"op": "hands_on", "params": {"scale": 1.25}},
        "guest": {"op": "mark"}, "room": {"op": "room", "inputs": {"people": "guest"}},
        "cup1": {"op": "cup"},
        "man": {"op": "person", "inputs": {"holds": "cup1"}, "params": {"position": [700, 900], "scale": 1.6,
            "turn_arm_near": {"keys": [[0, 0], [4, -60]]}}},
        "d": {"op": "mark"}, "row": {"op": "instances", "inputs": {"source": "d"}, "params": {
            "points": [0, 9, 300, 9, 600, 9], "clock": [0, 3], "moments": 3}},
        "world": {"op": "scene2d", "items": [
            {"source": "plain"}, {"source": "says"}, {"source": "a_at", "parallax": 0.5}, {"source": "b_at"},
            {"source": "c"}, {"source": "room", "parallax": 1.4}, {"source": "man"}, {"source": "row"}]},
        "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {
            "look": {"keys": [[0, [960, 540]], [6, [1200, 640]]]}, "zoom": {"keys": [[0, 1], [6, 2.2]]}}},
    })));
    for k in 0..=60 {
        let t = k as f64 / 10.0;
        for (id, own) in [
            ("plain/m", 1.0),
            ("a/m", 1.0),
            ("b/m", 1.0),
            // (A part's own size is for the part to count in.)
            ("c/o/l", 1.25),
            ("room/own/m", 1.0),
            ("guest/m", 1.0),
            ("cup1/m", 1.0),
        ] {
            let (is, want) = (told(&flat, id, t), own * seen(&flat, id, "", t));
            assert!((is - want).abs() < 1e-6 * want, "{id} at {t}: {is}, seen {want}");
        }
        // What the film says stays. Copies that are ahead in what they do are
        // seen when all is.
        assert_eq!(told(&flat, "says/m", t), 7.0);
        for id in ["row/m1/d/m", "row/m2/d/m"] {
            assert!(
                (told(&flat, id, t) - told(&flat, "plain/m", t)).abs() < 1e-9,
                "{id} at {t}"
            );
        }
    }
    assert!(told(&flat, "room/own/m", 6.0) > 1.5 && told(&flat, "guest/m", 6.0) > 4.0);
}

/// It is the same whatever size a film is made at, and a number while nothing
/// over it changes: pans and turns don't.
#[test]
fn a_size_that_stays_is_a_number() {
    let film = |by: f64| {
        let mut doc = stage(json!({
            "a": {"op": "mark"}, "a_at": over("a", json!({"scale": 1.5 * by, "position": {"keys": [[0, [0, 0]], [6, [900, 9]]]}})),
            "b": {"op": "mark"}, "b_at": over("b", json!({"scale": [-2.0 * by, 2.0 * by], "rotation": {"expr": "t"}})),
            "world": {"op": "scene2d", "items": [{"source": "a_at"}, {"source": "b_at", "parallax": 0.5}]},
            "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {
                "look": {"keys": [[0, [0, 0]], [6, [500, 0]]]}, "zoom": 4}},
        }));
        doc.format.width = (1920.0 * by) as u32;
        doc.format.height = (1080.0 * by) as u32;
        doc
    };
    for by in [1.0, 2.0, 0.5] {
        let flat = laid(&film(by));
        let of = |id: &str| flat.doc.nodes[id].params["stroke_width"].clone();
        let is = |id: &str, want: f64| match of(id) {
            Param::Number(v) => assert!((v - want).abs() < 1e-9, "{id}: {v}, not {want}"),
            p => panic!("{id}: {p:?}"),
        };
        is("a/m", 6.0);
        is("b/m", 4.0);
    }
}

/// Two cameras on one scene: a part is as large as the one that shows it has
/// it, and its shadow and its image in a mirror don't count.
#[test]
fn a_part_goes_by_the_camera_that_shows_it() {
    let camera = |zoom: Json, more: Json| {
        with(
            json!({"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": zoom}}),
            more,
        )
    };
    let cut = laid(&stage(json!({
        "a": {"op": "mark"},
        "shade": over("a", json!({"scale": [6, 5], "skew": 40})),
        "both": {"op": "over", "inputs": {"bg": "shade", "fg": "a"}},
        "world": {"op": "scene2d", "items": [{"source": "both"}]},
        "wide": camera(json!({"keys": [[0, 1], [6, 1.2]]}), json!({"timing": {"out": 3}})),
        "close": camera(json!(2.5), json!({"timing": {"in": 3}})),
        "out": {"op": "over", "inputs": {"bg": "wide", "fg": "close"}},
    })));
    assert!((told(&cut, "a/m", 1.5) - 1.2f64.powf(0.25)).abs() < 1e-9);
    assert!(told(&cut, "a/m", 3.0 - 1.0 / 60.0) < 1.2);
    // (The samples of a frame go by the camera of that frame.)
    assert!(told(&cut, "a/m", 3.0 - 1.0 / 60.0 + 0.004) < 1.2);
    assert_eq!(told(&cut, "a/m", 3.0 - 0.004), 2.5);
    assert_eq!(told(&cut, "a/m", 5.0), 2.5);
    // One that fades in over the other counts as much as it shows.
    let fades = laid(&stage(json!({
        "a": {"op": "mark"},
        "world": {"op": "scene2d", "items": [{"source": "a"}]},
        "wide": camera(json!(1), json!({})), "close": camera(json!(3), json!({})),
        "out": {"op": "over", "inputs": {"bg": "wide", "fg": "close"}, "params": {
            "opacity": {"keys": [[2, 0], [3, 1, "linear"]]}}},
    })));
    let sizes: Vec<f64> = (0..=60).map(|k| told(&fades, "a/m", 1.5 + k as f64 / 30.0)).collect();
    assert_eq!((sizes[0], sizes[60]), (1.0, 3.0));
    assert!(
        sizes.is_sorted() && sizes.windows(2).all(|w| w[1] - w[0] < 0.11),
        "{sizes:?}"
    );
    // And so do those one turns into the other.
    for (turns, params) in [
        (
            "transition",
            json!({"kind": "wipe", "at": 2, "duration": 1, "ease": "linear"}),
        ),
        ("mix", json!({"t": {"keys": [[2, 0], [3, 1, "linear"]]}})),
    ] {
        let flat = laid(&stage(json!({
            "a": {"op": "mark"},
            "world": {"op": "scene2d", "items": [{"source": "a"}]},
            "close": camera(json!(3), json!({})), "wide": camera(json!(1), json!({})),
            "out": {"op": turns, "inputs": {"a": "close", "b": "wide"}, "params": params},
        })));
        let sizes: Vec<f64> = (0..=60).map(|k| told(&flat, "a/m", 1.5 + k as f64 / 30.0)).collect();
        assert_eq!((sizes[0], sizes[60]), (3.0, 1.0), "{turns}");
        let steady = |w: &[f64]| (0.0..0.4).contains(&(w[0] - w[1]));
        assert!(sizes.windows(2).all(steady), "{turns}: {sizes:?}");
    }
}

/// What is the same at every size a part has in the film is a number, and
/// what shows at none of them isn't there: up close, it is.
#[test]
fn what_never_shows_at_its_sizes_is_left_out() {
    let film = |zoom: f64| {
        laid(&stage(json!({
            "a": {"op": "face"},
            "world": {"op": "scene2d", "items": [{"source": "a"}]},
            "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {"zoom": {"keys": [[0, 1], [6, zoom]]}}},
        })))
    };
    let far = film(1.4);
    assert!(!far.doc.nodes.contains_key("a/eye"));
    assert_eq!(far.doc.nodes["a/dot"].params["opacity"], Param::Number(1.0));
    let near = film(4.0);
    let of = |id: &str, t: f64| near.doc.nodes[id].params["opacity"].eval(t).unwrap()[0];
    assert_eq!((of("a/dot", 0.0), of("a/eye", 0.0)), (1.0, 0.0));
    assert_eq!((of("a/dot", 3.1), of("a/eye", 3.1)), (0.0, 1.0));
    let steps: Vec<f64> = (0..360).map(|f| of("a/eye", f as f64 / 60.0)).collect();
    assert!(steps.is_sorted() && steps.windows(2).all(|w| w[1] - w[0] < 0.05));
}

/// Of sizes that are nearly the same one counts: a part that isn't there yet
/// is as large in every frame until it comes.
#[test]
fn sizes_that_are_nearly_the_same_count_once() {
    use super::super::size::apart;
    let mut frames = vec![0.0; 30_000];
    frames.extend([1.0, 0.5, 1.004, 3.0, 3.002, 3.0]);
    assert_eq!(apart(frames), [0.0, 0.5, 1.0, 3.0, 3.002]);
    assert_eq!(apart(vec![2.0; 60]), [2.0]);
    assert!(apart(Vec::new()).is_empty());
}

/// A figure in a part is told before it is made, however deep the part is.
#[test]
fn what_a_part_is_made_from_is_told() {
    let flat = laid(&stage(json!({
        "a": {"op": "winks"}, "b": {"op": "winks"}, "c": {"op": "winks", "timing": {"offset": -1}},
        "b_at": over("b", json!({"scale": 2.5})),
        "c_at": over("c", json!({"scale": {"keys": [[0, 1], [4, 3, "linear"]]}})),
        "out": {"op": "over", "inputs": ["a", "b_at", "c_at"]},
    })));
    let turned = |id: &str, t: f64| {
        let n = &flat.doc.nodes[&format!("{id}/f/lid")];
        n.params["rotation"].eval(t).unwrap()[0].round()
    };
    assert_eq!((turned("a", 0.0), turned("b", 0.0)), (0.0, 90.0));
    // (Its clock is a second ahead of the film's.)
    assert_eq!((turned("c", 2.9), turned("c", 3.1)), (0.0, 90.0));
}

/// Who is told holds what is told: each by all that is over it, the figure's
/// own settings too for what it has.
#[test]
fn what_a_told_figure_has_is_told() {
    let flat = laid(&stage(json!({
        "cup1": {"op": "cup"}, "cup2": {"op": "cup"}, "hat1": {"op": "bows", "inputs": {"holds": "cup3"}}, "cup3": {"op": "cup"},
        "man": {"op": "bows", "inputs": {"holds": "cup1", "holds_far": "cup2", "on_head": "hat1"}, "params": {"scale": 1.5}},
        "man_at": over("man", json!({"scale": {"keys": [[0, 1], [4, 3, "linear"]]}})),
        "out": {"op": "over", "inputs": ["man_at"]},
    })));
    for k in 0..=50 {
        let t = k as f64 / 10.0;
        for id in ["cup1/m", "cup2/m", "cup3/m"] {
            let (is, want) = (told(&flat, id, t), seen(&flat, id, "", t));
            assert!((is - want).abs() < 1e-6 * want, "{id} at {t}: {is}, seen {want}");
        }
    }
    let bowed = |id: &str, t: f64| flat.doc.nodes[id].params["rotation"].eval(t).unwrap()[0].round();
    assert_eq!(
        (bowed("man/figure/head", 1.9), bowed("man/figure/head", 2.1)),
        (0.0, 90.0)
    );
}
