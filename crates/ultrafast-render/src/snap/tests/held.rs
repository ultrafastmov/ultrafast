//! Things that say how they are used, and figures with places for them.

use super::*;

/// A person as a pack has one: a figure with a hand that says how it faces,
/// places for what it has, and a setting for how it holds a cup.
fn person() -> Json {
    let points = json!({
        "grip_near": {"on": "figure#hand_near", "at": [40, -190], "angle": 0},
        "grip_far": {"on": "figure#hand_far", "at": [-20, -190], "angle": 0},
        "head": {"on": "figure#head", "at": [0, -280], "angle": 0},
    });
    json!({
        "output": "figure", "rest": "figure", "inputs": ["holds", "holds_far", "on_head"],
        "optional": ["holds", "holds_far", "on_head"],
        "params": {"cup_near": 0, "cup_far": 0}, "points": points, "sizes": {"head": 60},
        "nodes": {
            "body": art(), "arm": art(), "skull": art(), "hand": art(), "fingers": art(), "far": art(),
            "figure": {"op": "rig", "params": {"pose_cup": "$cup_near", "pose_cup_far": "$cup_far"}, "items": [
                {"id": "arm_far", "parent": "torso", "source": "far", "pivot": [-20, -320]},
                {"id": "fore_far", "parent": "arm_far", "source": "far", "pivot": [-20, -260]},
                {"id": "hand_far", "parent": "fore_far", "source": "far", "pivot": [-20, -200], "tip": [-20, -190], "angle": 0},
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
        "stone": {"output": "c", "nodes": {"c": art()}, "points": {"grip": [0, -8]}},
        "table": {"output": "c", "nodes": {"c": art()}, "points": {"top": [0, -150]}},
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
        let palm = lands_by(&flat, "man/far", "hand_far", [-20.0, -190.0], t);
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
            w if w == bob => lands_by(&flat, "bob/far", "hand_far", [-20.0, -190.0], t),
            _ => continue,
        };
        assert!(far(grip, palm) < 1e-6, "{} at {t}", far(grip, palm));
    }
    assert!(order(&flat, "ann/figure/__figure", "mug/c", "ann/hand").is_lt());
    assert!(order(&flat, "ann/figure/__figure", "ann/body", "mug/c").is_lt());
    assert!(order(&flat, "bob/figure/__figure", "mug/c", "bob/body").is_lt());
}
