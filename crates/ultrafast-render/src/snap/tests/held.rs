//! Things that say how they are used, and figures with places for them.

use super::*;

/// A person as a pack has one: a figure with a hand that says how it faces,
/// places for what it has, and a setting for how it holds a cup.
fn person() -> Json {
    let points = json!({
        "grip_near": {"on": "figure#hand_near", "at": [40, -190], "angle": 0},
        "grip_far": {"on": "figure#hand_far", "at": [20, -190], "angle": 0},
        "head": {"on": "figure#head", "at": [0, -280], "angle": 0},
        "mouth": {"on": "figure#head", "at": [18, -270], "angle": 0},
    });
    json!({
        "output": "figure", "rest": "figure", "inputs": ["holds", "holds_far", "on_head"],
        "optional": ["holds", "holds_far", "on_head"],
        "params": {"cup_near": 0, "cup_far": 0}, "points": points, "sizes": {"head": 60},
        "nodes": {
            "body": art(), "arm": art(), "skull": art(), "hand": art(), "fingers": art(), "far": art(),
            "figure": {"op": "rig", "params": {"pose_cup": "$cup_near", "pose_cup_far": "$cup_far"}, "items": [
                {"id": "arm_far", "parent": "torso", "source": "far", "pivot": [20, -320]},
                {"id": "fore_far", "parent": "arm_far", "source": "far", "pivot": [20, -260]},
                {"id": "hand_far", "parent": "fore_far", "source": "far", "pivot": [20, -200], "tip": [20, -190], "angle": 0},
                {"id": "in_far", "slot": "grip_far hand_far", "source": "$holds_far"},
                {"id": "torso", "source": "body", "pivot": [0, -120]},
                {"id": "head", "parent": "torso", "source": "skull", "pivot": [0, -260]},
                {"id": "worn", "slot": "head", "source": "$on_head"},
                {"id": "in_near", "slot": "grip_near hand_near", "source": "$holds"},
                {"id": "arm_near", "parent": "torso", "source": "arm", "pivot": [40, -320]},
                {"id": "fore_near", "parent": "arm_near", "source": "arm", "pivot": [40, -260]},
                {"id": "hand_near", "parent": "fore_near", "source": "hand", "pivot": [40, -200], "tip": [40, -190], "angle": 0},
                {"pose": "cup", "arm_near": -20, "fore_near": -70},
                {"pose": "cup_far", "arm_far": -20, "fore_far": -70}]},
        },
    })
}

/// A cup, held upright by its middle, 8 px over its foot; a hat for a head
/// of 30 px; a stone that says nothing.
fn parts() -> Json {
    json!({
        "person": person(),
        "cup": {"output": "c", "nodes": {"c": art()}, "held": "cup",
            "points": {"grip": {"at": [0, -8], "angle": -90}, "foot": [0, 0], "mouth": [-5, -16]}},
        "hat": {"output": "c", "nodes": {"c": art()}, "sizes": {"head": 30},
            "points": {"head": {"at": [0, 12], "angle": 0}}},
        "sack": {"output": "c", "nodes": {"c": art()}, "held": "load",
            "points": {"grip": {"at": [-20, -10], "angle": -90}, "grip_far": [20, -10], "foot": [0, 0]}},
        "stone": {"output": "c", "nodes": {"c": art()}, "points": {"grip": [0, -8]}},
        "table": {"output": "c", "nodes": {"c": art()}, "points": {"top": {"at": [0, -150], "along": "M-300 -150H300"}}},
        "chair": {"output": "c", "nodes": {"c": art()}, "points": {"seat": [0, -90]}},
    })
}

fn stage(nodes: Json) -> Document {
    film(nodes, parts())
}

/// Where in the order they are drawn two pictures of `figure` are.
fn order(flat: &Flat, figure: &str, a: &str, b: &str) -> std::cmp::Ordering {
    let mut all: Vec<NodeId> = Vec::new();
    let mut at = figure.to_string();
    // (The top of a chain first.)
    while let Some(n) = flat.doc.nodes.get(&at).filter(|n| n.op == "over") {
        all.push(n.inputs["fg"].clone());
        at = n.inputs["bg"].clone();
    }
    all.push(at);
    all.reverse();
    let shows = |top: &str, id: &str| {
        let mut stack = vec![top.to_string()];
        while let Some(at) = stack.pop() {
            if at == id {
                return true;
            }
            stack.extend(flat.doc.nodes[&at].inputs.values().cloned());
        }
        false
    };
    let place = |id: &str| all.iter().position(|top| shows(top, id));
    let (x, y) = (place(a), place(b));
    assert!(x.is_some() && y.is_some(), "{a} {x:?}, {b} {y:?} of {all:?}");
    x.cmp(&y)
}

#[test]
fn what_a_figure_is_given_is_in_its_hand_and_on_its_head() {
    let doc = stage(json!({
        "cup1": {"op": "cup"}, "cup2": {"op": "cup"}, "hat1": {"op": "hat"},
        "man": {"op": "person", "inputs": {"holds": "cup1", "holds_far": "cup2", "on_head": "hat1"},
            "params": {"position": [700, 900], "scale": 1.5, "flip": true,
                "turn_arm_near": {"keys": [[0, 0], [4, -60]]}, "turn_head": {"keys": [[0, 0], [4, 20]]}}},
        "out": {"op": "opacity", "inputs": {"source": "man"}},
    }));
    let flat = laid(&doc);
    for k in 0..240 {
        let t = k as f64 / 60.0;
        let palm = lands(&flat, "man/hand", [40.0, -190.0], t);
        assert!(far(lands(&flat, "cup1/c", [0.0, -8.0], t), palm) < 1e-6, "at {t}");
        let palm = lands_by(&flat, "man/far", "hand_far", [20.0, -190.0], t);
        assert!(far(lands(&flat, "cup2/c", [0.0, -8.0], t), palm) < 1e-6, "at {t}");
        // The hat sits on the skull, made for one half as large.
        for (hat, head) in [([0.0, 12.0], [0.0, -280.0]), ([10.0, 12.0], [20.0, -280.0])] {
            let skull = lands(&flat, "man/skull", head, t);
            assert!(far(lands(&flat, "hat1/c", hat, t), skull) < 1e-6, "at {t}");
        }
    }
    // A cup is upright where the thumb is up: held so, the hand points ahead,
    // and the figure faces left.
    let at = |p: P| lands(&flat, "cup1/c", p, 0.0);
    let (foot, rim) = (at([0.0, 0.0]), at([0.0, -10.0]));
    let hand = |p: P| lands(&flat, "man/hand", p, 0.0);
    let (back, thumb) = (hand([0.0, 0.0]), hand([10.0, 0.0]));
    let along = [(rim[0] - foot[0]) / 15.0, (rim[1] - foot[1]) / 15.0];
    let faces = [(thumb[0] - back[0]) / 15.0, (thumb[1] - back[1]) / 15.0];
    assert!(far(along, faces) < 1e-6, "{along:?} {faces:?}");
    // Each in its place among what is drawn.
    let figure = "man/figure/__figure";
    for (under, over) in [
        ("man/body", "cup1/c"),
        ("cup1/c", "man/hand"),
        ("man/far", "cup2/c"),
        ("cup2/c", "man/body"),
        ("man/skull", "hat1/c"),
    ] {
        assert!(order(&flat, figure, under, over).is_lt(), "{under} over {over}");
    }
}

#[test]
fn a_slot_nobody_uses_costs_nothing() {
    let doc = stage(json!({
        "man": {"op": "person"}, "out": {"op": "opacity", "inputs": {"source": "man"}},
    }));
    let flat = laid(&doc);
    let drawn = flat.doc.reachable_topo_order().unwrap();
    assert!(
        !drawn.iter().any(|id| flat.doc.nodes[id].op == "solid"),
        "{:?}",
        drawn
            .iter()
            .filter(|id| flat.doc.nodes[*id].op == "solid")
            .collect::<Vec<_>>()
    );
}

/// Whether a picture shows at `t` by the way that goes through `through`.
fn shows(flat: &Flat, id: &str, through: &str, t: f64) -> bool {
    let (a, b) = (
        lands_by(flat, id, through, [0.0, 0.0], t),
        lands_by(flat, id, through, [10.0, 0.0], t),
    );
    far(a, b) > 1e-6
}

#[test]
fn what_a_figure_takes_is_drawn_in_its_hand_for_as_long() {
    let man = |x: f64, items: Json| json!({"op": "person", "params": {"position": [x, 900]}, "items": items});
    let doc = stage(json!({
        "cup": {"op": "transform", "inputs": {"source": "mug"}, "params": {"anchor": [0, 0], "position": [760, 700]}},
        "mug": {"op": "cup"}, "desk": {"op": "transform", "inputs": {"source": "t"}, "params": {
            "anchor": [0, 0], "position": [1010, 900], "scale": 1.2}},
        "t": {"op": "table"},
        "ann": man(700.0, json!([{"do": "pick_up", "what": "cup", "at": 1}, {"do": "put_down", "to": "desk", "at": 4}])),
        "bob": man(1000.0, json!([])),
        "own": {"op": "snap", "items": [{"what": "cup", "to": "bob.grip_far", "from": 2, "until": 3}]},
        "world": {"op": "scene2d", "items": [{"id": "far", "source": "bob", "parallax": 0.7},
            {"id": "mid", "source": "ann"}, {"id": "near", "source": "things", "parallax": 1.2}]},
        "things": {"op": "over", "inputs": {"in0": "desk", "in1": "cup"}},
        "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": {
            "look": {"keys": [[0, [960, 540]], [6, [1200, 640]]]}, "zoom": {"keys": [[0, 1], [6, 1.6]]}}},
    }));
    let flat = laid(&doc);
    let (own, ann, bob) = ("cup/__held", "ann/figure/__slot", "bob/figure/__slot");
    for k in 0..360 {
        let t = k as f64 / 60.0;
        let there = [own, ann, bob].map(|w| shows(&flat, "mug/c", w, t));
        let is = match t {
            t if t < 1.0 => own,
            t if t < 2.0 => ann,
            // (Bob has it in between: then Ann has it again, by what she does.)
            t if t < 3.0 => bob,
            t if t < 4.0 => ann,
            _ => own,
        };
        assert_eq!(there, [own, ann, bob].map(|w| w == is), "at {t}");
        let grip = lands_by(&flat, "mug/c", is, [0.0, -8.0], t);
        let palm = match is {
            w if w == ann => lands(&flat, "ann/hand", [40.0, -190.0], t),
            w if w == bob => lands_by(&flat, "bob/far", "hand_far", [20.0, -190.0], t),
            _ => continue,
        };
        assert!(far(grip, palm) < 1e-6, "{} at {t}", far(grip, palm));
    }
    assert!(order(&flat, "ann/figure/__figure", "mug/c", "ann/hand").is_lt());
    assert!(order(&flat, "ann/figure/__figure", "ann/body", "mug/c").is_lt());
    assert!(order(&flat, "bob/figure/__figure", "mug/c", "bob/body").is_lt());
}

/// Degrees what is drawn at (0, 0) to (10, 0) of a picture is turned, and
/// whether it is mirrored.
fn turn(flat: &Flat, id: &str, through: &str, t: f64) -> f64 {
    let at = |p: P| lands_by(flat, id, through, p, t);
    let (a, b) = (at([0.0, 0.0]), at([10.0, 0.0]));
    (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
}

#[test]
fn what_is_put_down_stands_where_the_hand_gets_to_and_stays_there() {
    let doc = stage(json!({
        "cup": {"op": "transform", "inputs": {"source": "mug"}, "params": {"anchor": [0, 0], "position": [790, 700]}},
        "mug": {"op": "cup"}, "desk": {"op": "transform", "inputs": {"source": "t"}, "params": {
            "anchor": [0, 0], "position": [1010, 920], "scale": 1.2}},
        "t": {"op": "table"},
        "man": {"op": "person", "params": {"position": {"keys": [[5, [700, 900]], [7, [400, 900]]]}},
            "items": [{"do": "pick_up", "what": "cup", "at": 1}, {"do": "put_down", "to": "desk", "at": 4}]},
        "out": {"op": "over", "inputs": {"in0": "man", "in1": "desk", "in2": "cup"}},
    }));
    let flat = laid(&doc);
    let (own, hand) = ("cup/__held", "man/figure/__slot");
    let foot = |t: f64| {
        lands_by(
            &flat,
            "mug/c",
            if t < 1.0 || t >= 4.0 { own } else { hand },
            [0.0, 0.0],
            t,
        )
    };
    let grip = |t: f64| lands_by(&flat, "mug/c", hand, [0.0, -8.0], t);
    // It stands on the table's top, in front of who put it there, for good.
    let stands = foot(4.0);
    assert!(
        (stands[1] - 740.0).abs() < 1e-6 && (760.0..880.0).contains(&stands[0]),
        "{stands:?}"
    );
    for k in 240..360 {
        assert!(far(foot(k as f64 / 60.0), stands) < 1e-6, "at frame {k}");
    }
    // It doesn't jump as it is taken and left, and is upright then and in
    // between.
    for t in [1.0, 4.0] {
        let d = far(foot(t - 1.0 / 60.0), foot(t));
        assert!(d < 4.0, "{d} px at {t}");
    }
    for k in 60..240 {
        let t = k as f64 / 60.0;
        let palm = lands(&flat, "man/hand", [40.0, -190.0], t);
        assert!(far(grip(t), palm) < 1e-6, "at {t}");
        assert!(
            turn(&flat, "mug/c", hand, t).abs() < 3.0,
            "{} at {t}",
            turn(&flat, "mug/c", hand, t)
        );
    }
}

#[test]
fn a_hand_brings_what_it_holds_by_the_point_that_goes_there() {
    for side in [1.0, -1.0] {
        let doc = stage(json!({
            "mug": {"op": "cup"},
            "man": {"op": "person", "params": {"position": [900, 900], "flip": side < 0.0, "scale": 1.5}, "items": [
                {"do": "hold", "what": "mug"}, {"do": "bring", "to": "mouth", "at": 2, "until": 4}]},
            "out": {"op": "over", "inputs": {"in0": "man", "in1": "mug"}},
        }));
        let flat = laid(&doc);
        let hand = "man/figure/__slot";
        for k in 0..360 {
            let t = k as f64 / 60.0;
            let palm = lands(&flat, "man/hand", [40.0, -190.0], t);
            let grip = lands_by(&flat, "mug/c", hand, [0.0, -8.0], t);
            assert!(far(grip, palm) < 1e-6, "at {t}");
            let tilt = side * turn(&flat, "mug/c", hand, t);
            let tilt = if side < 0.0 {
                (tilt + 360.0).rem_euclid(360.0) - 180.0
            } else {
                tilt
            };
            match t {
                t if t < 1.0 || t > 4.8 => assert!(tilt.abs() < 3.0, "{tilt} at {t}"),
                t if (2.4..3.6).contains(&t) => assert!((tilt + 40.0).abs() < 3.0, "{tilt} at {t}"),
                _ => {}
            }
            if (2.0..4.0).contains(&t) {
                let (rim, lips) = (
                    lands_by(&flat, "mug/c", hand, [-5.0, -16.0], t),
                    lands(&flat, "man/skull", [18.0, -270.0], t),
                );
                assert!(far(rim, lips) < 1.5, "{} at {t}", far(rim, lips));
            }
        }
    }
}

/// A line that goes to nothing counts for nothing, and that is known: asked for
/// as if it weren't, what it would have given was worked out again by each of
/// the many that need it, which never ended.
#[test]
fn a_thing_for_two_hands_told_to_go_nowhere_stays_in_them() {
    let doc = |more: &[Json]| {
        let mut items = vec![json!({"do": "hold", "what": "sack"})];
        items.extend(more.iter().cloned());
        stage(json!({
            "sack": {"op": "sack"},
            "man": {"op": "person", "params": {"position": [700, 900]}, "items": items},
            "out": {"op": "over", "inputs": {"in0": "man", "in1": "sack"}},
        }))
    };
    let (told, plain) = (doc(&[json!({"do": "bring", "to": "ear", "at": 1.5})]), doc(&[]));
    let ((told, bad), plain) = (lay(&told), laid(&plain));
    assert!(bad.len() == 1 && bad[0].contains("there is no `ear`"), "{bad:?}");
    let hand = "man/figure/__slot";
    for k in 0..240 {
        let t = k as f64 / 60.0;
        let grip = |flat: &Flat| lands_by(flat, "sack/c", hand, [-20.0, -10.0], t);
        // (All of it is known: nothing is left to be asked for again.)
        let (there, known) = ultrafast_graph::computed::settled(|| grip(&told));
        assert!(known, "at {t}");
        assert!(far(there, grip(&plain)) < 1e-6, "at {t}");
        let palm = lands(&told, "man/hand", [40.0, -190.0], t);
        assert!(far(there, palm) < 1e-6, "at {t}");
    }
}

#[test]
fn a_thing_for_two_hands_is_in_both() {
    let doc = stage(json!({
        "bag": {"op": "transform", "inputs": {"source": "sack"}, "params": {"anchor": [0, 0], "position": [790, 740]}},
        "sack": {"op": "sack"},
        "man": {"op": "person", "params": {"position": [700, 900]}, "items": [
            {"do": "pick_up", "what": "bag", "at": 1}, {"do": "put_down", "to": [800, 750], "at": 3}]},
        "out": {"op": "over", "inputs": {"in0": "man", "in1": "bag"}},
    }));
    let flat = laid(&doc);
    let hand = "man/figure/__slot";
    for k in 63..177 {
        let t = k as f64 / 60.0;
        let near = lands(&flat, "man/hand", [40.0, -190.0], t);
        let grip = lands_by(&flat, "sack/c", hand, [-20.0, -10.0], t);
        assert!(far(grip, near) < 1e-6, "{} at {t}", far(grip, near));
        // The other hand has it by its own place, or as near to that as it
        // gets.
        let palm = lands_by(&flat, "man/far", "hand_far", [20.0, -190.0], t);
        let (a, b) = (grip, lands_by(&flat, "sack/c", hand, [20.0, -10.0], t));
        let off = |f: f64| far(palm, [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]);
        let (f, d) = (0..=100)
            .map(|k| (k as f64 / 100.0, off(k as f64 / 100.0)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!(f > 0.6 && d < 2.0, "{d} px, {f} along at {t}");
    }
    // Put down on a spot, it stands on it.
    assert!(far(lands_by(&flat, "sack/c", "bag/__held", [0.0, 0.0], 3.5), [800.0, 750.0]) < 1e-6);
    // Where its far hand gets to depends on how far it bends down for it.
    let found = misses(&doc, Path::new("."));
    assert!(
        found.is_empty(),
        "{:?}",
        found.iter().map(|p| &p.message).collect::<Vec<_>>()
    );
}

/// A hand on what the other one holds goes along with the body, which leans
/// for neither: whoever asks for what first, and whatever other threads find
/// out meanwhile.
#[test]
fn hands_are_where_they_are_whoever_asks_first() {
    let mut parts = parts();
    parts["sack"]["points"]["grip_far"] = json!([75, -60]);
    let nodes = json!({
        "sack": {"op": "sack"},
        "man": {"op": "person", "params": {"position": [700, 900], "breathe": 1}, "items": [{"do": "hold", "what": "sack"}]},
        "out": {"op": "over", "inputs": {"in0": "man", "in1": "sack"}},
    });
    let doc = film(nodes, parts);
    let at = |flat: &Flat, what: usize, t: f64| match what {
        0 => lands(flat, "man/hand", [40.0, -190.0], t),
        1 => lands_by(flat, "man/far", "hand_far", [20.0, -190.0], t),
        2 => lands_by(flat, "sack/c", "man/figure/__slot", [-20.0, -10.0], t),
        _ => lands(flat, "man/skull", [0.0, -280.0], t),
    };
    let times: Vec<f64> = (0..240).map(|k| k as f64 / 60.0).collect();
    let flat = laid(&doc);
    let alone: Vec<[P; 4]> = times.iter().map(|t| [0, 1, 2, 3].map(|k| at(&flat, k, *t))).collect();
    let flat = laid(&doc);
    std::thread::scope(|s| {
        for first in 0..4 {
            let (flat, times, alone, at) = (&flat, &times, &alone, &at);
            s.spawn(move || {
                for (t, want) in times.iter().zip(alone) {
                    for k in 0..4 {
                        let k = (first + k) % 4;
                        let d = far(at(flat, k, *t), want[k]);
                        assert!(d < 1e-6, "{k} is {d} px off at {t}");
                    }
                }
            });
        }
    });
}

#[test]
fn a_figure_knows_what_it_wears() {
    let mut parts = parts();
    parts["person"]["params"]["wears_head"] = json!(0);
    let bare = json!({"expr": "1 - step(0.5, $wears_head)"});
    parts["person"]["nodes"]["skull"]["params"]["opacity"] = bare;
    let hair = |on_head: &str, holds: Json, times: &[f64]| {
        let doc = film(
            json!({
                "hat1": {"op": "hat"}, "stone1": {"op": "stone"},
                "man": {"op": "person", "inputs": if on_head.is_empty() { json!({}) } else { json!({"on_head": on_head}) }},
                "on": {"op": "snap", "items": holds},
                "out": {"op": "over", "inputs": {"bg": "man", "fg": "hat1"}},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        let skull = &flat.doc.nodes["man/skull"].params["opacity"];
        times.iter().map(|t| skull.eval(*t).unwrap()[0]).collect::<Vec<_>>()
    };
    // Its hair is pressed under a hat it is given, and under one it puts on,
    // for as long as that is on.
    assert_eq!(hair("hat1", json!([]), &[0.0, 1.5, 3.5]), [0.0, 0.0, 0.0]);
    let puts_on = json!([{"what": "hat1.head", "to": "man.head", "from": 1, "until": 2}]);
    assert_eq!(hair("", puts_on, &[0.2, 1.0, 1.5, 3.0]), [1.0, 0.0, 0.0, 1.0]);
    // What lies on its head by another point of its own isn't worn.
    let lies = json!([{"what": "stone1.grip", "to": "man.head"}]);
    assert_eq!(hair("", lies, &[0.0, 2.0]), [1.0, 1.0]);
}

/// What has a thing turns it, and it is told how far: what falls out of a jug
/// still falls straight down.
#[test]
fn a_thing_knows_how_far_it_is_turned() {
    let mut parts = parts();
    // (Its stream goes back the way it was turned, in the jug's own graph or
    // in a part of its own.)
    let back = |source: &str| {
        json!({"op": "transform", "inputs": {"source": source}, "params": {
            "anchor": [0, -20], "position": [0, -20], "rotation": {"expr": "0 - $turned_by"}}})
    };
    let jug = |stream: Json| {
        json!({
            "output": "both", "held": "tool", "params": {"turned_by": 0},
            "points": {"grip": {"at": [0, -8], "angle": -90}, "foot": [0, 0]},
            "nodes": {"c": art(), "drops": art(), "stream": stream,
                "both": {"op": "over", "inputs": {"bg": "c", "fg": "stream"}}},
        })
    };
    parts["jug"] = jug(back("drops"));
    parts["falls"] = json!({"output": "s", "params": {"turned_by": 0}, "nodes": {"d": art(), "s": back("d")}});
    parts["can"] = jug(json!({"op": "falls", "params": {"turned_by": "$turned_by"}}));
    let doc = film(
        json!({
            "jug1": {"op": "jug", "timing": {"offset": 0.5}}, "can1": {"op": "can"},
            "jug2": {"op": "jug", "params": {"turned_by": 30}}, "jug3": {"op": "jug"}, "jug4": {"op": "jug"},
            "man": {"op": "person", "inputs": {"holds": "jug1", "holds_far": "can1"},
                "params": {"position": [700, 900], "scale": 1.5, "flip": true,
                    "turn_arm_near": {"keys": [[0, 0], [4, -100]]}, "turn_arm_far": {"keys": [[0, -50], [4, 40]]}}},
            "other": {"op": "person", "params": {"position": [1200, 900], "turn_arm_near": {"keys": [[0, 0], [4, -100]]}}},
            "on": {"op": "snap", "items": [
                {"what": "jug3.grip", "to": "other.grip_near", "turn": true, "from": 1, "until": 3}]},
            // (What figures do themselves turns things too.)
            "third": {"op": "person", "params": {"position": [300, 900], "turn_arm_near": {"keys": [[0, 0], [4, -100]]}},
                "items": [{"do": "hold", "what": "jug5"}]},
            "fourth": {"op": "person", "params": {"position": [1600, 900]}, "items": [
                {"do": "pick_up", "what": "can2", "at": 0.8},
                {"do": "bring", "to": [1750, 650], "at": 2, "until": 3, "turn": 70}]},
            "jug5": {"op": "jug"}, "can2": {"op": "can", "params": {"position": [1660, 880]}},
            "far": {"op": "over", "inputs": {"in0": "man", "in1": "other", "in2": "third", "in3": "fourth"}},
            "own": {"op": "over", "inputs": {"in0": "far", "in1": "jug2", "in2": "jug3", "in3": "jug4", "in4": "jug5",
                "in5": "can2"}},
            "out": {"op": "opacity", "inputs": {"source": "own"}},
        }),
        parts,
    );
    let flat = laid(&doc);
    let down = |id: &str, t: f64| {
        // (What a figure takes is drawn in its hand.)
        let by = match &id[..4] {
            "jug3" if (1.0..3.0).contains(&t) => "other/",
            "jug5" => "third/",
            "can2" if t >= 0.8 => "fourth/",
            _ => "",
        };
        let at = |p: P| lands_by(&flat, id, by, p, t);
        let (a, b) = (at([0.0, 0.0]), at([0.0, 10.0]));
        (b[0] - a[0]).atan2(b[1] - a[1]).to_degrees()
    };
    let mut most: BTreeMap<&str, f64> = BTreeMap::new();
    for k in 0..240 {
        let t = k as f64 / 60.0;
        for (jug, stream) in [
            ("jug1/c", "jug1/drops"),
            ("can1/c", "can1/stream/d"),
            ("jug3/c", "jug3/drops"),
            ("jug5/c", "jug5/drops"),
            ("can2/c", "can2/stream/d"),
        ] {
            most.entry(jug)
                .and_modify(|m| *m = down(jug, t).abs().max(*m))
                .or_insert(0.0);
            assert!(
                down(stream, t).abs() < 1e-6,
                "{stream} falls {} degrees off at {t}",
                down(stream, t)
            );
        }
        // (One that says so itself is turned as it says; one that nothing has
        // isn't.)
        assert!((down("jug2/drops", t) - 30.0).abs() < 1e-6, "at {t}");
        assert!(down("jug4/drops", t).abs() < 1e-6, "at {t}");
    }
    assert!(most.values().all(|m| *m > 60.0), "they turn: {most:?}");
}
