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
pub(super) fn parts() -> Json {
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

pub(super) fn stage(nodes: Json) -> Document {
    film(nodes, parts())
}

/// Where in the order they are drawn two pictures of `figure` are.
pub(super) fn order(flat: &Flat, figure: &str, a: &str, b: &str) -> std::cmp::Ordering {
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

/// A figure that is given a cup has it in its slot from start to end. Said by the
/// film to have it for a while only (which shows it only then), its wrist turns for
/// it then, and is as it was before and after.
#[test]
fn a_wrist_turns_for_what_the_film_says_it_has_then() {
    let doc = |cup: Json, has: Json| {
        stage(json!({
            "cup1": {"op": "cup"},
            "man": with(json!({"op": "person", "params": {"position": [700, 900], "scale": 1.5, "cup_near": has,
                "turn_fore_near": {"keys": [[0, -35], [4, -55]]}}}), cup),
            "out": {"op": "opacity", "inputs": {"source": "man"}},
        }))
    };
    let held = json!({"inputs": {"holds": "cup1"}});
    let keys = json!({"keys": [[1.0, 0], [1.3, 1], [3.0, 1], [3.3, 0]]});
    let (with_it, without) = (laid(&doc(held.clone(), keys.clone())), laid(&doc(json!({}), keys)));
    let (never, always) = (laid(&doc(held.clone(), json!(0))), laid(&doc(held, json!(1))));
    let fingers = |flat: &Flat, t: f64| lands(flat, "man/hand", [40.0, -160.0], t);
    // (The thumb along the cup, up.)
    let turned = |flat: &Flat, t: f64| {
        let (back, thumb) = (
            lands(flat, "man/hand", [0.0, 0.0], t),
            lands(flat, "man/hand", [10.0, 0.0], t),
        );
        far([thumb[0] - back[0], thumb[1] - back[1]], [0.0, -15.0]) < 1e-6
    };
    let mut before = [fingers(&with_it, 0.0), fingers(&without, 0.0)];
    for k in 0..240 {
        let t = k as f64 / 60.0;
        let (is, plain) = (fingers(&with_it, t), fingers(&without, t));
        if !(1.0..3.3).contains(&t) {
            assert!(far(is, plain) < 1e-6, "at {t}: {is:?}, not {plain:?}");
        }
        assert_eq!(turned(&with_it, t), (1.3..=3.0).contains(&t), "at {t}");
        // (It goes there and back with the arm, and doesn't jump.)
        let more = far(is, before[0]) - far(plain, before[1]);
        assert!(more < 6.0, "at {t}: {is:?} after {before:?}");
        before = [is, plain];
        // Said once for all, it is turned for it, whatever that is.
        assert!(turned(&never, t) && turned(&always, t), "at {t}");
    }
}

/// A thing it is told to hold is in its hand as one it is given is, though only
/// its component says how that hand faces, not the figure's bone.
#[test]
fn a_hand_faces_as_its_component_says() {
    let mut parts = parts();
    let man = &mut parts["person"];
    for i in man["nodes"]["figure"]["items"].as_array_mut().unwrap() {
        i.as_object_mut().unwrap().remove("angle");
    }
    for (side, x) in [("near", 40), ("far", 20)] {
        let on = format!("figure#hand_{side}");
        man["points"][format!("hand_{side}")] = json!({"on": on, "at": [x, -190], "angle": 0});
    }
    let doc = film(
        json!({
            "cup1": {"op": "cup"}, "cup2": {"op": "cup"},
            "a": {"op": "person", "inputs": {"holds": "cup1"}},
            "b": {"op": "person", "items": [{"do": "hold", "what": "cup2"}]},
            "out": {"op": "over", "inputs": ["a", "b", "cup2"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    for (man, cup) in [("a", "cup1/c"), ("b", "cup2/c")] {
        // Upright, the thumb up along it, the fingers ahead.
        let at = |id: &str, p: P| lands_by(&flat, id, &format!("{man}/"), p, 1.0);
        let up = |a: P, b: P| [b[0] - a[0], b[1] - a[1]];
        assert!(
            far(up(at(cup, [0.0, 0.0]), at(cup, [0.0, -10.0])), [0.0, -10.0]) < 1e-6,
            "{man}"
        );
        let hand = format!("{man}/hand");
        assert!(
            far(up(at(&hand, [40.0, -190.0]), at(&hand, [50.0, -190.0])), [0.0, -10.0]) < 1e-6,
            "{man}"
        );
    }
}

/// A hat that was scaled as its wearer is, by hand, is as large as one that
/// was not; one that is scaled otherwise is that much larger.
#[test]
fn a_hat_scaled_as_its_wearer_is_fits_him() {
    let wide = |hat: f64, man: Json| {
        let doc = stage(json!({
            "hat1": {"op": "hat"},
            "sized": {"op": "transform", "inputs": {"source": "hat1"}, "params": {"scale": hat}},
            "man": {"op": "person", "params": {"position": [700, 900], "scale": man}},
            "list": snap(json!([{"what": "sized.head", "to": "man.head"}])),
            "out": {"op": "over", "inputs": ["man", "sized"]},
        }));
        let flat = laid(&doc);
        move |t: f64| {
            far(
                lands(&flat, "hat1/c", [0.0, 12.0], t),
                lands(&flat, "hat1/c", [10.0, 12.0], t),
            ) / 10.0
        }
    };
    // (The hat is made for a head half as large.)
    let two = json!(2.3);
    assert!((wide(1.0, two.clone())(1.0) - 4.6).abs() < 1e-6);
    assert!((wide(2.3, two.clone())(1.0) - 4.6).abs() < 1e-6);
    assert!((wide(1.1, two)(1.0) - 1.1 * 4.6).abs() < 1e-6);
    assert!((wide(1.1, json!(1.0))(1.0) - 2.2).abs() < 1e-6);
    // Decided once, not as its wearer passes that size.
    let grows = wide(
        2.0,
        json!({"keys": [{"t": 0, "v": 1, "ease": "linear"}, {"t": 2, "v": 3}]}),
    );
    for k in 0..=20 {
        let t = 0.1 * k as f64;
        assert!((grows(t) - 2.0 * 2.0 * (1.0 + t)).abs() < 1e-6, "at {t}: {}", grows(t));
    }
}

/// A figure that draws what it has over or under its hand, by how that is
/// held, draws it once.
#[test]
fn what_a_figure_is_given_is_drawn_once_in_its_own_place() {
    let mut parts = parts();
    let man = &mut parts["person"];
    man["points"]["shield_near"] = json!({"on": "figure#hand_near", "at": [40, -190], "angle": 0});
    let before = json!({"id": "before", "slot": "shield_near", "source": "$holds"});
    let items = man["nodes"]["figure"]["items"].as_array_mut().unwrap();
    let hand = items.iter().position(|i| i["id"] == "hand_near").unwrap();
    items.insert(hand + 1, before);
    parts["shield"] = json!({"output": "c", "nodes": {"c": art()}, "held": "shield",
        "points": {"grip": {"at": [0, 0], "angle": -90}, "foot": [0, 40]}});
    let doc = film(
        json!({
            "cup1": {"op": "cup"}, "shield1": {"op": "shield"}, "cup2": {"op": "cup"},
            "a": {"op": "person", "inputs": {"holds": "cup1"}},
            "b": {"op": "person", "inputs": {"holds": "shield1"}},
            // (The film says where it is stuck.)
            "c": {"op": "person", "inputs": {"holds": "cup2"}},
            "list": snap(json!([{"what": "cup2.grip", "to": "c.grip_near"}])),
            "out": {"op": "over", "inputs": ["a", "b", "c"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    // The layers of a figure that show something.
    let times = |figure: &str, id: &str| {
        let mut layers = Vec::new();
        let mut at = format!("{figure}/figure/__figure");
        while let Some(n) = flat.doc.nodes.get(&at).filter(|n| n.op == "over") {
            layers.push(n.inputs["fg"].clone());
            at = n.inputs["bg"].clone();
        }
        layers.push(at);
        let shows = |top: &NodeId| {
            let mut stack = vec![top.clone()];
            while let Some(at) = stack.pop() {
                if at == id {
                    return true;
                }
                stack.extend(flat.doc.nodes[&at].inputs.values().cloned());
            }
            false
        };
        layers.iter().filter(|l| shows(l)).count()
    };
    for (man, thing) in [("a", "cup1/c"), ("b", "shield1/c"), ("c", "cup2/c")] {
        assert_eq!(times(man, thing), 1, "{thing}");
        let over = order(&flat, &format!("{man}/figure/__figure"), thing, &format!("{man}/hand")).is_gt();
        assert_eq!(over, man == "b", "{thing}");
    }
}

/// A figure may draw what it has in one hand at several places among its bones,
/// by how that is held. What is held in a way it has no place for is in its
/// hand, wherever among them that is, by the point it is held by.
#[test]
fn what_a_figure_has_no_place_for_is_in_its_hand() {
    let mut parts = parts();
    let man = &mut parts["person"];
    for (place, y) in [("back_near", -300), ("pen_near", -230)] {
        man["points"][place] = json!({"on": "figure#fore_near", "at": [40, y], "angle": 0});
    }
    let items = man["nodes"]["figure"]["items"].as_array_mut().unwrap();
    items.insert(
        0,
        json!({"id": "deep", "slot": "back_near pen_near", "source": "$holds"}),
    );
    let thing = |held: &str| {
        json!({"output": "c", "nodes": {"c": art()}, "held": held,
            "points": {"grip": {"at": [0, -4], "angle": -90}, "back": [0, 30], "pen": [9, 9]}})
    };
    parts["pen"] = thing("pen");
    parts["satchel"] = thing("bag");
    let doc = film(
        json!({
            "pen1": {"op": "pen"}, "bag1": {"op": "satchel"}, "stone1": {"op": "stone"},
            "a": {"op": "person", "inputs": {"holds": "pen1"}},
            "b": {"op": "person", "inputs": {"holds": "bag1"}},
            "c": {"op": "person", "inputs": {"holds": "stone1"}},
            "out": {"op": "over", "inputs": ["a", "b", "c"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    let pen = lands_by(&flat, "a/arm", "fore_near", [40.0, -230.0], 0.0);
    assert!(far(lands(&flat, "pen1/c", [0.0, -4.0], 0.0), pen) < 1e-6);
    for (thing, by, man) in [("bag1/c", -4.0, "b"), ("stone1/c", -8.0, "c")] {
        let palm = lands(&flat, &format!("{man}/hand"), [40.0, -190.0], 0.0);
        let at = lands(&flat, thing, [0.0, by], 0.0);
        assert!(far(at, palm) < 1e-6, "{thing}: {at:?} {palm:?}");
    }
}

/// What goes on a head by a point of its own does so by that, a hat by its
/// `head`, a mask by its `nose`; a pot, or a basket for the head, stands on it.
#[test]
fn what_has_no_place_for_a_head_stands_on_it() {
    let mut parts = parts();
    let man = &mut parts["person"];
    man["points"]["top"] = json!({"on": "figure#head", "at": [0, -310]});
    man["points"]["nose"] = json!({"on": "figure#head", "at": [22, -276], "angle": 0});
    let items = man["nodes"]["figure"]["items"].as_array_mut().unwrap();
    let worn = items.iter_mut().find(|i| i["id"] == "worn").unwrap();
    worn["slot"] = json!("head top nose");
    let thing =
        |held: &str, points: Json| json!({"output": "c", "nodes": {"c": art()}, "held": held, "points": points});
    parts["pot"] = thing("load", json!({"grip": [-20, -10], "foot": [0, 0], "top": [0, -40]}));
    parts["basket"] = thing("head", json!({"grip": [30, -10], "foot": [0, 0], "top": [0, -40]}));
    parts["mask"] = thing("page", json!({"grip": [0, 30], "nose": [4, 6], "top": [0, -40]}));
    for (thing, own, place) in [
        ("hat", [0.0, 12.0], [0.0, -280.0]),
        ("pot", [0.0, 0.0], [0.0, -310.0]),
        ("basket", [0.0, 0.0], [0.0, -310.0]),
        ("mask", [4.0, 6.0], [22.0, -276.0]),
    ] {
        let doc = film(
            json!({"it": {"op": thing}, "out": {"op": "person", "inputs": {"on_head": "it"}}}),
            parts.clone(),
        );
        let flat = laid(&doc);
        let (at, to) = (lands(&flat, "it/c", own, 0.0), lands(&flat, "out/skull", place, 0.0));
        assert!(far(at, to) < 1e-6, "{thing}: {at:?} {to:?}");
    }
}

/// A staff stands on the ground its holder does, however low the hand gets:
/// it is had higher up then. Lifted, it is off the ground, had by its grip.
#[test]
fn a_staff_stays_out_of_the_ground() {
    for side in [1.0, -1.0] {
        let mut parts = parts();
        parts["mop"] = json!({"output": "c", "nodes": {"c": art()}, "held": "staff",
            "points": {"grip": {"at": [0, -250], "angle": -90}, "foot": [0, 0]}});
        let doc = film(
            json!({
                "mop1": {"op": "mop"},
                "man": {"op": "person", "inputs": {"holds": "mop1"}, "params": {
                    "position": [900, 900], "scale": 0.8, "flip": side < 0.0,
                    "tilt_near": {"keys": [[0, 0], [1, 0], [2, -30]]},
                    "turn_arm_near": {"keys": [[0, 0], [3, 0], [4, -160]]}}},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts,
        );
        assert!(
            misses(&doc, Path::new(".")).is_empty(),
            "{:?}",
            misses(&doc, Path::new("."))
        );
        let flat = laid(&doc);
        for t in [0.0, 1.0, 1.5, 2.0, 2.5, 3.0] {
            let (foot, top) = (
                lands(&flat, "mop1/c", [0.0, 0.0], t),
                lands(&flat, "mop1/c", [0.0, -400.0], t),
            );
            assert!((foot[1] - 900.0).abs() < 0.01, "{foot:?} at {t}");
            // The hand has it, by another part of it.
            let palm = lands(&flat, "man/hand", [40.0, -190.0], t);
            let long = far(foot, top);
            let off = ((palm[0] - foot[0]) * (top[1] - foot[1]) - (palm[1] - foot[1]) * (top[0] - foot[0])) / long;
            assert!(off.abs() < 0.01, "{off} at {t}");
        }
        let grip = lands(&flat, "mop1/c", [0.0, -250.0], 4.0);
        assert!(far(grip, lands(&flat, "man/hand", [40.0, -190.0], 4.0)) < 0.01);
        assert!(lands(&flat, "mop1/c", [0.0, 0.0], 4.0)[1] < 880.0);
    }
}

/// One that would end a little above the ground stands on it too: the hand has
/// it higher up. One with its grip near its foot is carried as it is, and none
/// jumps as it is lifted.
#[test]
fn a_staff_comes_down_to_the_ground() {
    let made = |grip: f64| {
        let mut parts = parts();
        parts["mop"] = json!({"output": "c", "nodes": {"c": art()}, "held": "staff",
            "points": {"grip": {"at": [0, -grip], "angle": -90}, "foot": [0, 0]}});
        let doc = film(
            json!({
                "mop1": {"op": "mop"},
                "man": {"op": "person", "inputs": {"holds": "mop1"}, "params": {
                    "position": [900, 900], "turn_arm_near": {"keys": [[0, 0], [2, 0], [4, -160]]}}},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts,
        );
        assert!(
            misses(&doc, Path::new(".")).is_empty(),
            "{:?}",
            misses(&doc, Path::new("."))
        );
        doc
    };
    let flat = laid(&made(150.0));
    let palm = |t: f64| lands(&flat, "man/hand", [40.0, -190.0], t);
    let foot = |t: f64| lands(&flat, "mop1/c", [0.0, 0.0], t);
    for t in [0.0, 1.0, 2.0] {
        // (40 px above its grip.)
        assert!((foot(t)[1] - 900.0).abs() < 0.01, "{:?} at {t}", foot(t));
        assert!((foot(t)[0] - palm(t)[0]).abs() < 0.01, "{:?} {:?}", foot(t), palm(t));
    }
    let up: Vec<f64> = (0..=60).map(|k| foot(2.0 + k as f64 / 30.0)[1]).collect();
    assert!(up.windows(2).all(|w| w[1] < w[0] + 1.5), "{up:?}");
    assert!(up.windows(2).all(|w| w[0] - w[1] < 25.0), "{up:?}");
    assert!((palm(4.0)[1] + 150.0 - foot(4.0)[1]).abs() < 0.01);
    // (A flag on a short stick.)
    let flat = laid(&made(80.0));
    let palm = lands(&flat, "man/hand", [40.0, -190.0], 1.0);
    assert!((lands(&flat, "mop1/c", [0.0, 0.0], 1.0)[1] - palm[1] - 80.0).abs() < 0.01);
}

/// One that ends just above its grip (a spade) doesn't slip out of the hand:
/// that goes down with it.
#[test]
fn a_stick_stays_in_the_hand_that_has_its_end() {
    for (side, port, hand, x) in [(1.0, "holds", "man/hand", 40.0), (-1.0, "holds_far", "man/far", 20.0)] {
        let mut parts = parts();
        parts["spade"] = json!({"output": "c", "nodes": {"c": art()}, "held": "staff",
            "points": {"grip": {"at": [0, -200], "angle": -90}, "top": [0, -205], "foot": [0, 0]}});
        let (arm, fore) = match side > 0.0 {
            true => ("turn_arm_near", "turn_fore_near"),
            false => ("turn_arm_far", "turn_fore_far"),
        };
        let doc = film(
            json!({
                "spade1": {"op": "spade"},
                "man": {"op": "person", "inputs": {port: "spade1"}, "params": {
                    "position": [900, 900], "scale": 0.8, "flip": side < 0.0,
                    arm: {"keys": [[0, 20], [2, 20], [4, -160]]}, fore: -70}},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts,
        );
        let bad = misses(&doc, Path::new("."));
        assert!(bad.is_empty(), "{bad:?}");
        let flat = laid(&doc);
        let palm = |t: f64| lands_by(&flat, hand, if side > 0.0 { "" } else { "hand_far" }, [x, -190.0], t);
        let at = |y: f64, t: f64| lands(&flat, "spade1/c", [0.0, y], t);
        for t in [0.0, 1.0, 2.0] {
            assert!((at(0.0, t)[1] - 900.0).abs() < 0.5, "{:?} at {t}", at(0.0, t));
        }
        // (It has its very end then, and its grip once it is off the ground.)
        let off: Vec<f64> = (0..=80)
            .map(|k| far(palm(k as f64 / 20.0), at(-200.0, k as f64 / 20.0)))
            .collect();
        assert!(off.iter().all(|d| *d < 0.8 * 5.0 + 0.5), "{off:?}");
        assert!(off[20] > 3.5 && off[80] < 0.01, "{off:?}");
        let up: Vec<f64> = (0..=60).map(|k| at(0.0, 2.0 + k as f64 / 30.0)[1]).collect();
        assert!(up.windows(2).all(|w| w[1] < w[0] + 1.5 && w[0] - w[1] < 25.0), "{up:?}");
    }
}

/// What hangs further below a hand than that is high has its elbow bend, just
/// so far that its foot is on the ground. A short one changes nothing, one too
/// long for that trails.
#[test]
fn a_long_bag_bends_the_elbow() {
    let given = |long: f64, port: &str, params: Json| {
        let mut parts = parts();
        parts["case"] = json!({"output": "c", "nodes": {"c": art()}, "held": "bag",
            "points": {"grip": {"at": [5, 7.0 - long], "angle": -90}, "foot": [0, 7]}});
        let doc = film(
            json!({
                "case1": {"op": "case"},
                "man": {"op": "person", "inputs": {port: "case1"}, "params": params},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts,
        );
        let bad = misses(&doc, Path::new("."));
        assert!(bad.is_empty(), "{bad:?}");
        laid(&doc)
    };
    let foot = |flat: &Flat, t: f64| lands(flat, "case1/c", [0.0, 7.0], t);
    for side in [1.0, -1.0] {
        for (port, x) in [("holds", 40.0), ("holds_far", 20.0)] {
            // (A palm that hangs, turned for what it has, is 198.5 px up.)
            for (long, up) in [
                (150.0, 198.5),
                (180.0, 198.5),
                (230.0, 230.0),
                (300.0, 300.0),
                (340.0, 320.0),
            ] {
                let flat = given(
                    long,
                    port,
                    json!({"position": [900, 900], "scale": 0.8, "flip": side < 0.0}),
                );
                let [at, y] = foot(&flat, 1.0);
                assert!((y - 900.0 - 0.8 * (long - up)).abs() < 1.0, "{port} {long}: {y}");
                let ahead = side * (at - 900.0) / 0.8 + 5.0 - x;
                assert!((ahead > 25.0) == (up > 200.0) && ahead > -1.0, "{port} {long}: {ahead}");
            }
        }
    }
    // Nothing jumps as it swings by there.
    let swings = json!({"position": [900, 900], "turn_arm_near": {"keys": [[0, 40], [2, -80]]}});
    let flat = given(200.0, "holds", swings);
    let all: Vec<P> = (0..=120).map(|k| foot(&flat, k as f64 / 60.0)).collect();
    assert!(all.iter().all(|p| p[1] < 901.0), "{all:?}");
    assert!(all.iter().any(|p| p[1] > 899.0) && all[120][1] < 880.0, "{all:?}");
    assert!(all.windows(2).all(|w| far(w[0], w[1]) < 8.0), "{all:?}");
}

/// A thing with a soft shadow of its own (an effect that is a graph itself) is
/// taken and put down as any other.
#[test]
fn a_thing_with_a_shadow_of_its_own_is_put_down() {
    let mut parts = parts();
    parts["lamp"] = json!({
        "output": "placed", "held": "tool", "params": {"position": [0, 0], "scale": 1},
        "points": {"grip": {"at": [0, -8], "angle": -90}, "foot": [0, 0]},
        "nodes": {"c": art(),
            "shade": {"op": "drop_shadow", "inputs": {"source": "c"}, "params": {"offset": [30, 20]}},
            "placed": {"op": "transform", "inputs": {"source": "shade"}, "params": {
                "anchor": [0, 0], "position": "$position", "scale": "$scale"}}},
    });
    let doc = film(
        json!({
            "one": {"op": "lamp", "params": {"position": [780, 760]}},
            "man": {"op": "person", "params": {"position": [700, 900]}, "items": [
                {"do": "pick_up", "what": "one", "at": 1}, {"do": "put_down", "to": [800, 700], "at": 3}]},
            "out": {"op": "over", "inputs": ["one", "man"]},
        }),
        parts,
    );
    let bad = misses(&doc, Path::new("."));
    assert!(bad.is_empty(), "{bad:?}");
    let flat = laid(&doc);
    let foot = |t: f64| lands_by(&flat, "one/c", "one/__held", [0.0, 0.0], t);
    assert!(far(foot(0.0), [780.0, 760.0]) < 0.01, "{:?}", foot(0.0));
    let palm = lands(&flat, "man/hand", [40.0, -190.0], 2.0);
    let grip = lands_by(&flat, "one/c", "man/", [0.0, -8.0], 2.0);
    assert!(far(grip, palm) < 0.01, "{grip:?} {palm:?}");
    assert!(far(foot(3.5), [800.0, 700.0]) < 0.01, "{:?}", foot(3.5));
}

/// The second hand on a staff stays by the first, however low that has it.
#[test]
fn both_hands_have_a_staff_at_the_same_height() {
    let mut parts = parts();
    parts["mop"] = json!({"output": "c", "nodes": {"c": art()}, "held": "staff",
        "points": {"grip": {"at": [0, -300], "angle": -90}, "grip_far": [0, -330], "foot": [0, 0]}});
    let doc = film(
        json!({
            "mop1": {"op": "mop"},
            "man": {"op": "person", "inputs": {"holds": "mop1"}, "params": {
                "position": [900, 900], "turn_arm_near": 20, "turn_fore_near": -70}},
            "out": {"op": "over", "inputs": ["man"]},
        }),
        parts,
    );
    assert!(
        misses(&doc, Path::new(".")).is_empty(),
        "{:?}",
        misses(&doc, Path::new("."))
    );
    let flat = laid(&doc);
    let near = lands(&flat, "man/hand", [40.0, -190.0], 1.0);
    let other = lands_by(&flat, "man/far", "hand_far", [20.0, -190.0], 1.0);
    assert!((near[0] - other[0]).abs() < 0.5, "{near:?} {other:?}");
    assert!((near[1] - other[1] - 30.0).abs() < 0.5, "{near:?} {other:?}");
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

/// The one of `ways` by which a picture shows at `t`. (Some may not be there.)
fn shown_by<'w>(flat: &Flat, id: &str, ways: &[&'w str], t: f64) -> &'w str {
    let there = |w: &&&str| flat.doc.nodes.keys().any(|id| id.contains(**w));
    let mut by = ways.iter().filter(there).filter(|w| shows(flat, id, w, t));
    let (first, more) = (by.next(), by.next());
    assert!(more.is_none(), "{id} by {first:?} and {more:?} at {t}");
    first.unwrap_or_else(|| panic!("{id} by none at {t}"))
}

/// The parts, with a person whose fingers go round what is held as they do in a
/// pack: at once, when the hand is half closed.
fn fingers() -> Json {
    let mut parts = parts();
    for (art, setting) in [("hand", "cup_near"), ("far", "cup_far")] {
        let closed = json!({"expr": format!("step(0.5, ${setting})")});
        parts["person"]["nodes"][art]["params"]["opacity"] = closed;
    }
    parts
}

/// Whether the fingers of a hand (the art `id`) are round something at `t`.
fn closed(flat: &Flat, id: &str, t: f64) -> bool {
    // (Always open, it isn't drawn at all.)
    let n = flat.doc.nodes.get(id);
    n.is_some_and(|n| n.params["opacity"].eval(t).unwrap()[0] > 0.5)
}

/// It is among a figure's own drawings from when its fingers close round it until
/// they open again, whatever else has it by then, and stays where it lies before
/// it is taken and once it is let go.
#[test]
fn what_a_figure_takes_is_drawn_in_its_hand_for_as_long() {
    let man = |x: f64, items: Json| json!({"op": "person", "params": {"position": [x, 900]}, "items": items});
    let nodes = json!({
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
    });
    let flat = laid(&film(nodes, fingers()));
    let (own, ann, bob) = ("cup/__held", "ann/figure/__slot", "bob/figure/__slot");
    // Where it stands beside the desk, that the camera moves by too.
    let on_desk = |by: &str, t: f64| {
        let [o, x] = [[0.0, 0.0], [1.0, 0.0]].map(|p| lands_by(&flat, "t/c", "desk", p, t));
        let (p, x) = (lands_by(&flat, "mug/c", by, [0.0, 0.0], t), [x[0] - o[0], x[1] - o[1]]);
        let (p, long) = ([p[0] - o[0], p[1] - o[1]], x[0] * x[0] + x[1] * x[1]);
        [(p[0] * x[0] + p[1] * x[1]) / long, (p[1] * x[0] - p[0] * x[1]) / long]
    };
    let lies = [on_desk(own, 0.0), on_desk(own, 5.9)];
    assert!(
        far(lies[0], [-250.0 / 1.2, -200.0 / 1.2]) < 1e-6 && (lies[1][1] + 150.0).abs() < 1e-6,
        "{lies:?}"
    );
    // (At four moments of each frame: they are the frame's as it is taken and let
    // go, and its own as the fingers close.)
    let mut near = [0; 2];
    for k in 0..1440 {
        let t = k as f64 / 240.0;
        let frame = (t * 60.0).round() / 60.0;
        let (is, has) = match frame {
            // (Bob has it in between: then Ann has it again, by what she does.)
            f if (2.0..3.0).contains(&f) => (bob, true),
            f if (1.0..4.0).contains(&f) => (ann, true),
            _ if closed(&flat, "ann/hand", t) => (ann, false),
            _ => (own, false),
        };
        assert_eq!(shown_by(&flat, "mug/c", &[own, ann, bob], t), is, "at {t}");
        if !has {
            let after = usize::from(t > 2.0);
            near[after] += usize::from(is == ann);
            assert!(far(on_desk(is, t), lies[after]) < 1e-6, "{:?} at {t}", on_desk(is, t));
            continue;
        }
        let grip = lands_by(&flat, "mug/c", is, [0.0, -8.0], t);
        let palm = match is == ann {
            true => lands(&flat, "ann/hand", [40.0, -190.0], t),
            false => lands_by(&flat, "bob/far", "hand_far", [20.0, -190.0], t),
        };
        assert!(far(grip, palm) < 1e-6, "{} at {t}", far(grip, palm));
    }
    // (From 0.15 s before until 0.295 s after.)
    assert!((33..=34).contains(&near[0]) && near[1] == 73, "{near:?}");
    assert!(order(&flat, "ann/figure/__figure", "mug/c", "ann/hand").is_lt());
    assert!(order(&flat, "ann/figure/__figure", "ann/body", "mug/c").is_lt());
    assert!(order(&flat, "bob/figure/__figure", "mug/c", "bob/body").is_lt());
}

/// What is had elsewhere on an arm than in its hand (a shield) goes there from
/// the hand as it is taken, what lies on the ground gets up in the hand, and
/// both go back that way to be left: nothing jumps.
#[test]
fn what_is_taken_and_left_does_not_jump() {
    let mut parts = parts();
    let man = &mut parts["person"];
    man["points"]["shield_near"] = json!({"on": "figure#fore_near", "at": [40, -232], "angle": 0});
    let items = man["nodes"]["figure"]["items"].as_array_mut().unwrap();
    let hand = items.iter().position(|i| i["id"] == "hand_near").unwrap();
    items.insert(
        hand + 1,
        json!({"id": "before", "slot": "shield_near", "source": "$holds"}),
    );
    parts["shield"] = json!({"output": "c", "nodes": {"c": art()}, "held": "shield",
        "points": {"grip": {"at": [0, -60], "angle": -90}, "foot": [0, 0]}});
    parts["rake"] = json!({"output": "c", "nodes": {"c": art()}, "held": "staff",
        "points": {"grip": {"at": [0, -150], "angle": -90}, "top": [0, -200], "foot": [0, 0]}});
    for (thing, grip, at, turned) in [
        ("shield", -60.0, [790.0, 810.0], 0.0),
        ("rake", -150.0, [720.0, 880.0], 75.0),
        ("rake", -150.0, [830.0, 900.0], -12.0),
    ] {
        let (grips, feet) = jolts(&parts, thing, grip, at, turned, [820.0, 900.0]);
        assert!(grips < 8.0 && feet < 8.0, "{thing} {turned}: {grips} {feet}");
    }
}

/// How far a thing that lies at `at`, turned, and that somebody picks up and
/// puts down at `to`, goes at most in a quarter of a frame, by its grip and by
/// its foot.
fn jolts(parts: &Json, thing: &str, grip: f64, at: P, turned: f64, to: P) -> (f64, f64) {
    let doc = film(
        json!({
            "it": {"op": thing},
            "put": {"op": "transform", "inputs": {"source": "it"},
                "params": {"anchor": [0, 0], "position": at, "rotation": turned}},
            "man": {"op": "person", "params": {"position": [700, 900]}, "items": [
                {"do": "pick_up", "what": "put", "at": 1.5}, {"do": "put_down", "to": to, "at": 4}]},
            "out": {"op": "over", "inputs": ["man", "put"]},
        }),
        parts.clone(),
    );
    let said = misses(&doc, Path::new("."));
    assert!(said.is_empty(), "{thing} {turned}: {said:?}");
    let flat = laid(&doc);
    let ways = ["put/__held", "man/figure/__slot", "man/figure/before"];
    // (Four times a frame: how fast it goes is no jump.)
    let along: Vec<[P; 2]> = (240..1100)
        .map(|k| {
            let t = k as f64 / 240.0;
            let way = shown_by(&flat, "it/c", &ways, t);
            [[0.0, grip], [0.0, 0.0]].map(|p| lands_by(&flat, "it/c", way, p, t))
        })
        .collect();
    let steps = |k: usize| along.windows(2).map(move |w| far(w[0][k], w[1][k]));
    (steps(0).fold(0.0, f64::max), steps(1).fold(0.0, f64::max))
}

/// A pen, and a person who has a place for one in the hand and reaches with
/// that once it is to have one, if `told`, else with the palm.
fn pens(told: bool) -> Json {
    let mut parts = parts();
    let man = &mut parts["person"];
    man["params"]["pen_near"] = json!(0);
    man["points"]["pen_near"] = json!({"on": "figure#pen_near", "at": [22, -186], "angle": 0});
    let figure = &mut man["nodes"]["figure"];
    if told {
        figure["params"]["reach_at_hand_near"] = json!({"expr": ["40 - 18 * $pen_near", "-190 + 4 * $pen_near"]});
    }
    let items = figure["items"].as_array_mut().unwrap();
    let hand = items.iter().position(|i| i["id"] == "hand_near").unwrap();
    items.insert(
        hand + 1,
        json!({"id": "pen_near", "parent": "hand_near", "pivot": [22, -186], "angle": 0}),
    );
    let slot = items.iter().position(|i| i["id"] == "in_near").unwrap();
    items[slot]["slot"] = json!("grip_near hand_near pen_near");
    parts["pen"] = json!({"output": "c", "nodes": {"c": art()}, "held": "pen",
        "points": {"grip": {"at": [0, -10], "angle": 90}, "tip": [0, 0], "foot": [0, 0]}});
    parts
}

/// A pen is taken and left with what the hand reaches with: it goes on to its
/// place from there, and doesn't jump.
#[test]
fn a_pen_is_taken_with_what_the_hand_reaches_with() {
    for told in [false, true] {
        let (grips, feet) = jolts(&pens(told), "pen", -10.0, [780.0, 810.0], 80.0, [800.0, 815.0]);
        assert!(grips < 8.0 && feet < 8.0, "told {told}: {grips} {feet}");
    }
}

/// A hand that still goes where it brought something, once another has that,
/// needn't be there.
#[test]
fn a_hand_whose_pen_is_taken_from_it_is_not_short_of_a_place() {
    for told in [false, true] {
        let film = |to: P, takes: bool| {
            let mut bob = json!({"op": "person", "params": {"position": [930, 900], "flip": true}});
            if takes {
                bob["items"] = json!([{"do": "pick_up", "what": "put", "at": 3}]);
            }
            let doc = film(
                json!({
                    "it": {"op": "pen"},
                    "put": {"op": "transform", "inputs": {"source": "it"},
                        "params": {"anchor": [0, 0], "position": [780, 810]}},
                    "ann": {"op": "person", "params": {"position": [700, 900]}, "items": [
                        {"do": "pick_up", "what": "put", "at": 1}, {"do": "bring", "to": to, "at": 2.4, "until": 4}]},
                    "bob": bob,
                    "out": {"op": "over", "inputs": ["ann", "bob", "put"]},
                }),
                pens(told),
            );
            misses(&doc, Path::new("."))
        };
        for takes in [false, true] {
            let said = film([815.0, 760.0], takes);
            assert!(said.is_empty(), "told {told}, {takes}: {said:?}");
            // (As long as it has it, it is told how far it is off.)
            let said = film([1015.0, 500.0], takes);
            assert!(
                said.iter().any(|p| p.message.contains("can't bring")),
                "told {told}, {takes}: {said:?}"
            );
        }
    }
}

/// A finer word for how a thing is held (`cup.mug`) is for who has it: it is had
/// as any cup is, by one whose settings for both words say so, at the place for
/// the finer one when there is such.
#[test]
fn a_mug_is_held_as_a_cup_by_who_knows_mugs() {
    let film = |held: &str, place: bool, how: &str| {
        let mut parts = parts();
        let man = &mut parts["person"];
        man["params"]["mug_near"] = json!(0);
        for (name, x) in [("cup_near", 30), ("mug_near", 50)].into_iter().filter(|_| place) {
            man["points"][name] = json!({"on": format!("figure#{name}"), "at": [x, -190], "angle": 0});
        }
        let figure = &mut man["nodes"]["figure"];
        figure["params"]["pose_mug"] = json!("$mug_near");
        let items = figure["items"].as_array_mut().unwrap();
        items.push(json!({"pose": "mug", "head": 30}));
        let slot = items.iter().position(|i| i["id"] == "in_near").unwrap();
        items[slot]["slot"] = json!("grip_near hand_near cup_near mug_near");
        if place {
            let hand = items.iter().position(|i| i["id"] == "hand_near").unwrap();
            for (name, x) in [("cup_near", 30), ("mug_near", 50)] {
                items.insert(
                    hand + 1,
                    json!({"id": name, "parent": "hand_near", "pivot": [x, -190], "angle": 0}),
                );
            }
        }
        parts["mug"] = parts["cup"].clone();
        parts["mug"]["held"] = json!(held);
        let mut man = json!({"op": "person", "params": {"position": [700, 900]}});
        let mut nodes = json!({"mug1": {"op": "mug"}, "out": {"op": "over", "inputs": ["man", "mug1"]}});
        match how {
            "given" => {
                man["inputs"] = json!({"holds": "mug1"});
                nodes["out"]["inputs"] = json!(["man"]);
            }
            "stuck" => nodes["l"] = snap(json!([{"what": "mug1", "to": "man.hand_near"}])),
            _ => man["items"] = json!([{"do": "hold", "what": "mug1"}]),
        }
        nodes["man"] = man;
        laid(&super::film(nodes, parts))
    };
    let at = |flat: &Flat, id: &str, p: P| lands(flat, id, p, 1.0);
    for how in ["given", "stuck", "held"] {
        let (cup, mug) = (film("cup", false, how), film("cup.mug", false, how));
        for p in [[0.0, 0.0], [0.0, -8.0], [9.0, -16.0]] {
            let (a, b) = (at(&cup, "mug1/c", p), at(&mug, "mug1/c", p));
            assert!(far(a, b) < 1e-6, "{how}: {a:?} {b:?}");
        }
        let skull = |flat: &Flat| at(flat, "man/skull", [0.0, -300.0]);
        assert!(far(skull(&cup), skull(&mug)) > 15.0, "{how}");
        let held = |held: &str, x: f64| {
            let flat = film(held, true, how);
            let (grip, place) = (at(&flat, "mug1/c", [0.0, -8.0]), at(&flat, "man/hand", [x, -190.0]));
            assert!(far(grip, place) < 1e-6, "{how} {held}: {grip:?} {place:?}");
        };
        held("cup", 30.0);
        held("cup.mug", 50.0);
        held("cup.glass", 30.0);
        held("tool.spoon", 40.0);
    }
}

/// A hand touches a thing with its finger, whatever it holds, takes hold of a handle
/// and lies flat on what it touches by the hand; its owner is told how it is meanwhile.
#[test]
fn a_hand_touches_with_its_finger() {
    let mut parts = parts();
    let man = &mut parts["person"];
    man["points"]["finger_near"] = json!({"on": "figure#hand_near", "at": [36, -176], "angle": 0});
    man["points"]["finger_far"] = json!({"on": "figure#hand_far", "at": [16, -176], "angle": 0});
    man["nodes"]["brow"] = man["nodes"]["skull"].clone();
    for (setting, shown) in [
        ("point_near", "skull"),
        ("fist_near", "body"),
        ("point_far", "fingers"),
        ("flat_near", "brow"),
    ] {
        man["params"][setting] = json!(0);
        man["nodes"][shown]["params"]["opacity"] = json!({"expr": format!("0.2 + 0.8 * ${setting}")});
    }
    let items = man["nodes"]["figure"]["items"].as_array_mut().unwrap();
    items.push(json!({"id": "more", "parent": "head", "source": "fingers"}));
    items.push(json!({"id": "most", "parent": "head", "source": "brow"}));
    let wall = json!({"switch": [0, 0], "door_handle": [40, 60]});
    parts["wall"] = json!({"output": "c", "nodes": {"c": art()}, "points": wall});
    for side in [1.0, -1.0] {
        let (x, back) = (900.0 + side * 130.0, side < 0.0);
        let doc = film(
            json!({
                "cup1": {"op": "cup"},
                "wall": {"op": "transform", "inputs": {"source": "w"},
                    "params": {"anchor": [0, 0], "position": [x, 560], "scale": [side, 1]}},
                "w": {"op": "wall"},
                "man": {"op": "person", "inputs": {"holds": "cup1"}, "params": {"position": [900, 900], "flip": back},
                    "items": [{"do": "touch", "to": "wall.switch", "at": 1, "until": 2},
                        {"do": "touch", "to": "wall.door_handle", "at": 3, "until": 4},
                        {"do": "touch", "to": "wall.switch", "arm": "far", "at": 5, "until": 5.5},
                        {"do": "touch", "to": "wall.switch", "by": "hand", "at": 7, "until": 8}]},
                "out": {"op": "over", "inputs": ["wall", "man"]},
            }),
            parts.clone(),
        );
        let bad = misses(&doc, Path::new("."));
        assert!(bad.is_empty(), "{bad:?}");
        let flat = laid(&doc);
        let finger = lands(&flat, "man/hand", [36.0, -176.0], 1.5);
        assert!(far(finger, [x, 560.0]) < 0.5, "{finger:?}");
        let palm = lands(&flat, "man/hand", [40.0, -190.0], 3.5);
        assert!(far(palm, [x + side * 40.0, 620.0]) < 0.5, "{palm:?}");
        let other = lands_by(&flat, "man/far", "hand_far", [16.0, -176.0], 5.2);
        assert!(far(other, [x, 560.0]) < 0.5, "{other:?}");
        let how = |id: &str, t: f64| flat.doc.nodes[&format!("man/{id}")].params["opacity"].eval(t).unwrap()[0];
        let palm = lands(&flat, "man/hand", [40.0, -190.0], 7.5);
        assert!(far(palm, [x, 560.0]) < 0.5, "{palm:?}");
        for (t, told) in [
            (0.0, [0.2, 0.2, 0.2, 0.2]),
            (1.5, [1.0, 0.2, 0.2, 0.2]),
            (3.5, [0.2, 1.0, 0.2, 0.2]),
            (5.2, [0.2, 0.2, 1.0, 0.2]),
            (7.5, [0.2, 0.2, 0.2, 1.0]),
        ] {
            assert_eq!(
                ["skull", "body", "fingers", "brow"].map(|id| how(id, t)),
                told,
                "at {t}"
            );
        }
        // (It has its cup all the while.)
        let grip = lands(&flat, "cup1/c", [0.0, -8.0], 1.5);
        assert!(far(grip, lands(&flat, "man/hand", [40.0, -190.0], 1.5)) < 1e-6);
    }
}

/// (A cap it could wear, and doesn't, is left out of it.)
#[test]
fn a_figure_with_something_hidden_takes_things_too() {
    let mut parts = parts();
    let nodes = &mut parts["person"]["nodes"];
    nodes["cap"] = with(art(), json!({"op": "path"}));
    nodes["cap"]["params"]["opacity"] = json!({"expr": "$cup_far"});
    nodes["bald"] = nodes["skull"].take();
    nodes["skull"] = json!({"op": "over", "inputs": ["bald", "cap"]});
    let doc = film(
        json!({
            "cup": {"op": "transform", "inputs": {"source": "mug"}, "params": {"anchor": [0, 0], "position": [760, 700]}},
            "mug": {"op": "cup"},
            "ann": {"op": "person", "params": {"position": [700, 900]}, "items": [{"do": "pick_up", "what": "cup", "at": 1}]},
            "out": {"op": "over", "inputs": ["ann", "cup"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    assert!(!flat.doc.nodes.contains_key("ann/cap"));
    for t in [1.0, 1.7, 5.0] {
        assert!(shows(&flat, "mug/c", "ann/figure/__slot", t), "at {t}");
        let palm = lands(&flat, "ann/hand", [40.0, -190.0], t);
        let grip = lands_by(&flat, "mug/c", "ann/figure/__slot", [0.0, -8.0], t);
        assert!(far(grip, palm) < 1e-6, "at {t}");
    }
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
    let foot = |t: f64| lands_by(&flat, "mug/c", shown_by(&flat, "mug/c", &[own, hand], t), [0.0, 0.0], t);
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

/// What a hand works with goes to where it is told, by its own point, and that
/// is what is looked at: not where the hand itself is.
#[test]
fn a_hand_that_brings_something_by_its_tip_is_there_when_that_is() {
    let doc = |to: Json| {
        let mut parts = parts();
        parts["mop"] = json!({"output": "c", "nodes": {"c": art()}, "held": "staff",
            "points": {"grip": {"at": [0, -250], "angle": -90}, "foot": [0, 0]}});
        film(
            json!({
                "mop1": {"op": "mop"},
                "man": {"op": "person", "inputs": {"holds": "mop1"}, "params": {"position": [900, 900]}, "items": [
                    {"do": "bring", "by": "foot", "to": to, "turn": -30, "at": 1, "until": 3}]},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts,
        )
    };
    let near = doc(json!({"keys": [[1, [1010, 900]], [2, [1030, 900]], [3, [1010, 900]]]}));
    let said = |doc: &Document| {
        misses(doc, Path::new("."))
            .into_iter()
            .map(|p| p.message)
            .collect::<Vec<_>>()
    };
    assert_eq!(said(&near), Vec::<String>::new());
    let foot = lands(&laid(&near), "mop1/c", [0.0, 0.0], 2.0);
    assert!(far(foot, [1030.0, 900.0]) < 0.5, "{foot:?}");
    // It moves about there.
    let mut mops = near.clone();
    let line = &mut mops.nodes.get_mut("man").unwrap().items[0];
    let shift = json!({"expr": ["12 * sin(t * 6)", "-4"]});
    line.params
        .insert("shift".into(), serde_json::from_value(shift).unwrap());
    assert_eq!(said(&mops), Vec::<String>::new());
    let flat = laid(&mops);
    for t in [1.5, 1.8, 2.0, 2.4] {
        let to = [1030.0 - 20.0 * (t - 2.0_f64).abs() + 12.0 * (t * 6.0).sin(), 896.0];
        let foot = lands(&flat, "mop1/c", [0.0, 0.0], t);
        assert!(far(foot, to) < 0.5, "{foot:?} for {to:?} at {t}");
    }
    let away = said(&doc(json!([1500, 900])));
    assert!(
        away.len() == 1 && away[0].contains("can't bring `mop1.foot` to [1500, 900]: "),
        "{away:?}"
    );
}

/// A spoon goes to its holder's mouth by its bowl, from the front: the hand
/// stays before the face all the way. To somebody else's it goes as it is.
#[test]
fn a_spoon_goes_to_a_mouth_from_the_front() {
    let mut parts = parts();
    parts["spoon"] = json!({"output": "c", "nodes": {"c": art()}, "held": "tool",
        "points": {"grip": {"at": [-40, 0], "angle": 0}, "mouth": [40, 0], "foot": [0, 0]}});
    for side in [1.0, -1.0] {
        let doc = film(
            json!({
                "spoon1": {"op": "spoon"}, "spoon2": {"op": "spoon"},
                "man": {"op": "person", "inputs": {"holds": "spoon1"},
                    "params": {"position": [900, 900], "flip": side < 0.0},
                    "items": [{"do": "bring", "to": "mouth", "at": 2, "until": 3}]},
                "nurse": {"op": "person", "inputs": {"holds": "spoon2"},
                    "params": {"position": [900.0 - side * 110.0, 900], "flip": side < 0.0},
                    "items": [{"do": "bring", "to": "man.mouth", "at": 2, "until": 3}]},
                "out": {"op": "over", "inputs": ["man", "nurse"]},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        for t in [2.0, 2.5, 3.0] {
            let lips = lands(&flat, "man/skull", [18.0, -270.0], t);
            let (bowl, end) = (
                lands(&flat, "spoon1/c", [40.0, 0.0], t),
                lands(&flat, "spoon1/c", [-40.0, 0.0], t),
            );
            assert!(far(bowl, lips) < 0.5, "{bowl:?} {lips:?} at {t}");
            assert!(
                (side * (end[0] - bowl[0]) - 80.0).abs() < 1e-6,
                "{end:?} {bowl:?} at {t}"
            );
            let (bowl, end) = (
                lands(&flat, "spoon2/c", [40.0, 0.0], t),
                lands(&flat, "spoon2/c", [-40.0, 0.0], t),
            );
            assert!(far(bowl, lips) < 0.5, "{bowl:?} {lips:?} at {t}");
            assert!(
                (side * (bowl[0] - end[0]) - 80.0).abs() < 1e-6,
                "{end:?} {bowl:?} at {t}"
            );
        }
        for k in 0..240 {
            let t = k as f64 / 60.0;
            let palm = lands(&flat, "man/hand", [40.0, -190.0], t);
            assert!(side * (palm[0] - 900.0) > 15.0, "its hand is at {palm:?} at {t}");
        }
    }
}

/// A figure that faces us, 200 px tall, its hands beside its hips.
fn faces() -> Json {
    let mut items = vec![
        json!({"id": "torso", "source": "body", "pivot": [0, -100], "tip": [0, -150]}),
        json!({"id": "head", "parent": "torso", "source": "skull", "pivot": [0, -157]}),
    ];
    for (side, x) in [("near", -1.0), ("far", 1.0)] {
        let mut bone = |id: &str, on: &str, at: [f64; 2], more: Json| {
            let mut all = json!({"id": format!("{id}_{side}"), "source": "arm", "pivot": [x * at[0], at[1]],
                "parent": if on == "torso" { on.to_string() } else { format!("{on}_{side}") }});
            all.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            items.push(all);
        };
        bone("leg", "torso", [10.0, -100.0], json!({"leg": side}));
        bone("shin", "leg", [10.0, -52.0], json!({"tip": [x * 10.0, 0]}));
        bone("arm", "torso", [18.0, -150.0], json!({"arm": side}));
        bone("fore", "arm", [20.0, -122.0], json!({}));
        bone(
            "hand",
            "fore",
            [21.0, -95.0],
            json!({"tip": [x * 21.0, -87], "angle": 90}),
        );
    }
    items.push(json!({"id": "in_near", "slot": "grip_near hand_near", "source": "$holds"}));
    let mut faces = person();
    faces["nodes"]["figure"] = json!({"op": "rig", "params": {"view": "front"}, "items": items});
    faces["params"] = json!({});
    faces["inputs"] = json!(["holds"]);
    faces["optional"] = json!(["holds"]);
    faces["points"] = json!({
        "grip_near": {"on": "figure#hand_near", "at": [-21, -87], "angle": 0},
        "grip_far": {"on": "figure#hand_far", "at": [21, -87], "angle": 180},
        "mouth": {"on": "figure#head", "at": [0, -165]},
        "elbow_near": {"on": "figure#fore_near", "at": [-20, -122]},
        "wrist_far": {"on": "figure#hand_far", "at": [21, -95]},
    });
    faces
}

/// From the front a cup is before the mouth of who drinks from it, upright, the
/// middle of its rim at the lips (a fruit its own middle); from the side its
/// edge is at them. To somebody else's mouth it goes by its edge.
#[test]
fn a_cup_is_before_the_mouth_of_one_who_faces_us() {
    let mut parts = parts();
    parts["glass"] = json!({"output": "c", "nodes": {"c": art()}, "held": "cup",
        "points": {"grip": {"at": [0, -30], "angle": -90}, "foot": [0, 0], "middle": [0, -30],
            "rim": [0, -60], "mouth": {"at": [12, -60], "angle": 0}}});
    parts["fruit"] = json!({"output": "c", "nodes": {"c": art()}, "held": "cup",
        "points": {"grip": {"at": [0, -10], "angle": -90}, "middle": [0, -14], "mouth": [9, -16]}});
    parts["faces"] = faces();
    let drinks = json!([{"do": "bring", "to": "mouth", "at": 2, "until": 3}]);
    let doc = film(
        json!({
            "one": {"op": "glass"}, "other": {"op": "glass"}, "third": {"op": "glass"}, "apple": {"op": "fruit"},
            "a": {"op": "faces", "inputs": {"holds": "one"}, "params": {"position": [300, 900]}, "items": drinks},
            "b": {"op": "person", "inputs": {"holds": "other"}, "params": {"position": [600, 900]}, "items": drinks},
            "c": {"op": "faces", "inputs": {"holds": "third"}, "params": {"position": [350, 900]},
                "items": [{"do": "bring", "to": "a.mouth", "at": 2, "until": 3}]},
            "d": {"op": "faces", "inputs": {"holds": "apple"}, "params": {"position": [800, 900]}, "items": drinks},
            "out": {"op": "over", "inputs": ["a", "b", "c", "d"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    for t in [2.0, 2.5, 3.0] {
        for (who, thing, y) in [("a", "one", -60.0), ("d", "apple", -14.0)] {
            let lips = lands(&flat, &format!("{who}/skull"), [0.0, -165.0], t);
            let [by, foot] = [[0.0, y], [0.0, 0.0]].map(|p| lands(&flat, &format!("{thing}/c"), p, t));
            assert!(far(by, lips) < 0.5, "{thing}: {by:?} {lips:?} at {t}");
            assert!(far(foot, [by[0], by[1] - y]) < 1e-3, "{thing}: {foot:?} {by:?}");
        }
        let lips = lands(&flat, "b/skull", [18.0, -270.0], t);
        let edge = lands(&flat, "other/c", [12.0, -60.0], t);
        assert!(far(edge, lips) < 0.5, "{edge:?} {lips:?} at {t}");
        let lips = lands(&flat, "a/skull", [0.0, -165.0], t);
        let edge = lands(&flat, "third/c", [12.0, -60.0], t);
        assert!(far(edge, lips) < 0.5, "{edge:?} {lips:?} at {t}");
    }
}

/// A tool a hand turns with is where it is told once it is brought somewhere,
/// however far a wrist bends; pointing down, it is had with the thumb up. What
/// is kept upright leans as far as its holder says.
#[test]
fn a_tool_points_where_it_is_told() {
    let mut parts = parts();
    parts["spoon"] = json!({"output": "c", "nodes": {"c": art()}, "held": "tool",
        "points": {"grip": {"at": [-20, 0], "angle": 0}, "tip": {"at": [40, 0], "angle": 0}, "foot": [0, 0]}});
    for side in [1.0, -1.0] {
        let doc = film(
            json!({
                "spoon1": {"op": "spoon"}, "cup1": {"op": "cup"},
                "man": {"op": "person", "inputs": {"holds": "spoon1", "holds_far": "cup1"},
                    "params": {"position": [900, 900], "flip": side < 0.0, "tilt_far": {"keys": [[0, 0], [1, 25]]}},
                    "items": [{"do": "bring", "by": "tip", "to": [900.0 + side * 90.0, 760], "turn": 70, "at": 1, "until": 3}]},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        let way = |id: &str, a: P, b: P, t: f64| {
            let (a, b) = (lands(&flat, id, a, t), lands(&flat, id, b, t));
            ((b[1] - a[1]).atan2(side * (b[0] - a[0]))).to_degrees()
        };
        for t in [1.5, 2.0, 2.4] {
            let tip = lands(&flat, "spoon1/c", [40.0, 0.0], t);
            assert!(far(tip, [900.0 + side * 90.0, 760.0]) < 0.5, "{tip:?} at {t}");
            let along = way("spoon1/c", [-20.0, 0.0], [40.0, 0.0], t);
            assert!((along - 70.0).abs() < 1e-6, "{along} at {t}");
            // (The hand's art is drawn hanging, its thumb ahead.)
            let thumb = way("man/hand", [40.0, -190.0], [50.0, -190.0], t);
            assert!(thumb < -40.0, "its thumb goes {thumb} at {t}");
        }
        // It turns from how it has it to there and back, never at once.
        let mut was = way("spoon1/c", [-20.0, 0.0], [40.0, 0.0], 0.0);
        for k in 1..240 {
            let is = way("spoon1/c", [-20.0, 0.0], [40.0, 0.0], k as f64 / 60.0);
            let step = (is - was + 180.0).rem_euclid(360.0) - 180.0;
            assert!(step.abs() < 25.0, "{step} degrees at frame {k}");
            was = is;
        }
        let lean = way("cup1/c", [0.0, 0.0], [10.0, 0.0], 2.0);
        assert!((lean - 25.0).abs() < 1e-6, "{lean}");
    }
}

/// What is drawn for the other side is brought there as it is mirrored: a
/// ladle by its bowl, ahead of the hand, a jug that pours over its lip.
#[test]
fn a_mirrored_thing_is_brought_as_it_is_drawn() {
    let mut parts = parts();
    let flips = |points: Json, held: &str| {
        json!({"output": "o", "params": {"flip": false}, "held": held, "points": points, "nodes": {"c": art(),
            "o": {"op": "transform", "inputs": {"source": "c"},
                "params": {"anchor": [0, 0], "scale": {"expr": ["1 - 2 * $flip", "1"]}}}}})
    };
    parts["ladle"] = flips(
        json!({"grip": {"at": [60, 0], "angle": 180}, "tip": {"at": [0, 0], "angle": 180}, "foot": [0, 0]}),
        "tool",
    );
    parts["jug"] = flips(
        json!({"grip": {"at": [-20, -30], "angle": -90}, "lip": [15, -50], "foot": [0, 0]}),
        "cup",
    );
    for side in [1.0, -1.0] {
        let doc = film(
            json!({
                "ladle1": {"op": "ladle", "params": {"flip": true}}, "jug1": {"op": "jug", "params": {"flip": true}},
                "man": {"op": "person", "inputs": {"holds": "ladle1", "holds_far": "jug1"},
                    "params": {"position": [900, 900], "flip": side < 0.0},
                    "items": [{"do": "bring", "by": "tip", "to": [900.0 + side * 150.0, 740], "at": 1, "until": 3},
                        {"do": "bring", "by": "lip", "arm": "far", "to": [900.0 + side * 60.0, 720], "at": 1, "until": 3}]},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        let at = |id: &str, p: P| lands(&flat, id, p, 2.0);
        let (bowl, grip, up) = (
            at("ladle1/c", [0.0; 2]),
            at("ladle1/c", [60.0, 0.0]),
            at("ladle1/c", [0.0, -10.0]),
        );
        assert!(far(bowl, [900.0 + side * 150.0, 740.0]) < 0.5, "{bowl:?}");
        assert!((side * (bowl[0] - grip[0]) - 60.0).abs() < 1e-6 && (bowl[1] - up[1] - 10.0).abs() < 1e-6);
        // (Its handle is ahead of its lip: it pours toward its holder.)
        let (lip, grip, foot) = (
            at("jug1/c", [15.0, -50.0]),
            at("jug1/c", [-20.0, -30.0]),
            at("jug1/c", [0.0; 2]),
        );
        assert!(far(lip, [900.0 + side * 60.0, 720.0]) < 0.5, "{lip:?}");
        assert!(
            side * (grip[0] - lip[0]) > 0.0 && side * (foot[0] - lip[0]) > 40.0,
            "{grip:?} {foot:?}"
        );
    }
}

/// A figure points a tool it has (`aim_near`) whatever its arm does, its thumb
/// up when that is down; where it brings it counts more, and it comes back to
/// that. What a hand keeps upright is not pointed.
#[test]
fn a_figure_points_a_tool_it_has() {
    let mut parts = parts();
    parts["ladle"] = json!({"output": "c", "nodes": {"c": art()}, "held": "tool",
        "points": {"grip": {"at": [-20, 0], "angle": 0}, "tip": {"at": [40, 0], "angle": 0}, "foot": [0, 0]}});
    for side in [1.0, -1.0] {
        let doc = film(
            json!({
                "ladle1": {"op": "ladle"}, "cup1": {"op": "cup"},
                "man": {"op": "person", "inputs": {"holds": "ladle1", "holds_far": "cup1"},
                    "params": {"position": [900, 900], "flip": side < 0.0, "aim_near": {"expr": ["80 + 10 * sin(t * 3)", "step(0.5, t)"]},
                        "aim_far": [80, 1], "turn_arm": {"expr": "-40 + 15 * sin(t * 2)"}},
                    "items": [{"do": "bring", "by": "tip", "to": [900.0 + side * 90.0, 760], "turn": 10, "at": 3, "until": 4}]},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        let way = |id: &str, a: P, b: P, t: f64| {
            let (a, b) = (lands(&flat, id, a, t), lands(&flat, id, b, t));
            ((b[1] - a[1]).atan2(side * (b[0] - a[0]))).to_degrees()
        };
        for t in [1.0, 1.7, 2.2, 6.0] {
            let along = way("ladle1/c", [-20.0, 0.0], [40.0, 0.0], t);
            let told = 80.0 + 10.0 * (t * 3.0_f64).sin();
            assert!((along - told).abs() < 1e-6, "{along} for {told} at {t}");
            let thumb = way("man/hand", [40.0, -190.0], [50.0, -190.0], t);
            assert!(thumb < 0.0, "its thumb goes {thumb} at {t}");
        }
        let there = way("ladle1/c", [-20.0, 0.0], [40.0, 0.0], 3.5);
        assert!((there - 10.0).abs() < 1e-6, "{there}");
        let mut was = way("ladle1/c", [-20.0, 0.0], [40.0, 0.0], 0.6);
        for k in 37..420 {
            let is = way("ladle1/c", [-20.0, 0.0], [40.0, 0.0], k as f64 / 60.0);
            let step = (is - was + 180.0).rem_euclid(360.0) - 180.0;
            assert!(step.abs() < 25.0, "{step} degrees at frame {k}");
            was = is;
        }
        let cup = way("cup1/c", [0.0, 0.0], [10.0, 0.0], 2.0);
        assert!(cup.abs() < 1e-6, "{cup}");
    }
}

/// A pen is pointed by its tip, whatever its holder's arm does, and is never
/// had the other way round.
#[test]
fn a_figure_points_a_pen_it_has() {
    for (side, picks_up) in [(1.0, false), (-1.0, false), (1.0, true)] {
        let mut nodes = json!({
            "it": {"op": "pen"}, "out": {"op": "over", "inputs": ["man"]},
            "man": {"op": "person", "params": {"position": [900, 900], "flip": side < 0.0,
                "aim_near": {"expr": ["58 + 25 * sin(t * 2)", "step(0.5, t)"]},
                "turn_arm": {"expr": "-40 + 15 * sin(t * 2)"}}},
        });
        if picks_up {
            nodes["put"] = json!({"op": "transform", "inputs": {"source": "it"},
                "params": {"anchor": [0, 0], "position": [980, 710], "rotation": 90}});
            nodes["man"]["items"] = json!([{"do": "pick_up", "what": "put", "at": 1}]);
            nodes["out"]["inputs"] = json!(["man", "put"]);
        } else {
            nodes["man"]["inputs"] = json!({"holds": "it"});
        }
        let flat = laid(&film(nodes, pens(true)));
        // (Before its hand has it nobody points it.)
        let way = |t: f64| {
            let by = match picks_up {
                true => shown_by(&flat, "it/c", &["put/__held", "man/figure"], t),
                false => "",
            };
            let [grip, tip] = [[0.0, -10.0], [0.0, 0.0]].map(|p| lands_by(&flat, "it/c", by, p, t));
            (tip[1] - grip[1]).atan2(side * (tip[0] - grip[0])).to_degrees()
        };
        for t in [1.7, 2.2, 3.1, 4.4, 5.9] {
            let (is, told) = (way(t), 58.0 + 25.0 * (t * 2.0_f64).sin());
            assert!((is - told).abs() < 1e-6, "{side} {picks_up}: {is} for {told} at {t}");
        }
        for k in 36..350 {
            let step = (way((k + 1) as f64 / 60.0) - way(k as f64 / 60.0) + 180.0).rem_euclid(360.0) - 180.0;
            assert!(step.abs() < 30.0, "{side} {picks_up}: {step} degrees at frame {k}");
        }
    }
}

/// Which way round a hand has a tool it points down is by how it points it while
/// it has it and is seen; and one with an edge is never turned over.
#[test]
fn a_tool_is_had_by_how_it_is_pointed_while_it_is_seen() {
    let mut parts = parts();
    let points = json!({"grip": {"at": [-20, 0], "angle": 0}, "tip": {"at": [40, 0], "angle": 0}, "foot": [0, 0]});
    parts["ladle"] = json!({"output": "c", "nodes": {"c": art()}, "held": "tool", "points": points});
    parts["knife"] = parts["ladle"].clone();
    parts["knife"]["points"]["edge"] = json!([10, 2]);
    // The way the hand goes and the way the tool points at a time, degrees.
    let ways = |thing: &str, aim: &Json, picks_up: bool, shown: &Json, t: f64| {
        let mut nodes = json!({
            "it": {"op": thing}, "out": {"op": "over", "inputs": ["man"]},
            "man": {"op": "person", "params": {"position": [900, 900], "aim_near": aim}, "timing": shown},
        });
        if picks_up {
            nodes["put"] = json!({"op": "transform", "inputs": {"source": "it"},
                "params": {"anchor": [0, 0], "position": [980, 710]}});
            nodes["man"]["items"] = json!([{"do": "pick_up", "what": "put", "at": 1}]);
            nodes["out"]["inputs"] = json!(["man", "put"]);
        } else {
            nodes["man"]["inputs"] = json!({"holds": "it"});
        }
        let flat = laid(&film(nodes, parts.clone()));
        let way = |id: &str, a: P, b: P| {
            let (a, b) = (lands(&flat, id, a, t), lands(&flat, id, b, t));
            (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
        };
        let hand = way("man/hand", [40.0, -190.0], [50.0, -190.0]);
        (hand, way("it/c", [-20.0, 0.0], [40.0, 0.0]))
    };
    // Whether the hand has the ladle the other way round than the knife, both
    // of which point the same way.
    let turned_over = |aim: Json, picks_up: bool, shown: Json, t: f64| {
        let [(ladle, a), (knife, b)] = ["ladle", "knife"].map(|thing| ways(thing, &aim, picks_up, &shown, t));
        let apart = |a: f64, b: f64| ((a - b + 180.0).rem_euclid(360.0) - 180.0).abs();
        assert!(apart(a, b) < 1.0, "{aim} at {t}: {a} and {b}");
        apart(ladle, knife) > 1.0
    };
    // (The film is 6 s long.)
    for picks_up in [false, true] {
        assert!(turned_over(json!([80, 1]), picks_up, json!({}), 2.4));
        assert!(!turned_over(json!([10, 1]), picks_up, json!({}), 2.4));
    }
    // It points it down only as the shot ends, or before it has it.
    let ends = json!({"keys": [[0, [10, 1]], [2.6, [10, 1]], [3, [85, 1]]]});
    assert!(turned_over(ends.clone(), false, json!({}), 4.0));
    assert!(!turned_over(ends.clone(), false, json!({"out": 3}), 2.4));
    assert!(!turned_over(ends, false, json!({"out": 3}), 2.9));
    let begins = json!({"keys": [[0, [85, 1]], [0.9, [85, 1]], [1, [10, 1]]]});
    assert!(!turned_over(begins, true, json!({"out": 3}), 2.4));
    // (While it points it nowhere counts for nothing.)
    let once = json!({"keys": [[0, [0, 0]], [2, [0, 0]], [2.2, [80, 1]], [2.8, [80, 1]], [3, [0, 0]]]});
    assert!(turned_over(once, false, json!({}), 2.4));
}

/// What is brought to a place of the name of its own point, both of which say
/// how they face, turns as if it were stuck there: an earpiece to an ear.
#[test]
fn what_is_worn_there_turns_as_a_hand_brings_it() {
    let mut parts = parts();
    parts["person"]["points"]["ear"] = json!({"on": "figure#head", "at": [4, -275], "angle": 10});
    let phone = |ear: Json| {
        json!({"output": "c", "nodes": {"c": art()}, "held": "tool",
            "points": {"grip": {"at": [0, -20], "angle": 90}, "ear": ear, "foot": [0, 0]}})
    };
    parts["phone"] = phone(json!({"at": [0, 0], "angle": -145}));
    parts["plain"] = phone(json!([0, 0]));
    for (what, side, turned) in [("phone", 1.0, 155.0), ("phone", -1.0, 155.0), ("plain", 1.0, 0.0)] {
        let doc = film(
            json!({
                "phone1": {"op": what},
                "man": {"op": "person", "inputs": {"holds": "phone1"},
                    "params": {"position": [900, 900], "flip": side < 0.0},
                    "items": [{"do": "bring", "to": "ear", "at": 1, "until": 3}]},
                "out": {"op": "over", "inputs": ["man"]},
            }),
            parts.clone(),
        );
        assert!(
            misses(&doc, Path::new(".")).is_empty(),
            "{:?}",
            misses(&doc, Path::new("."))
        );
        let flat = laid(&doc);
        for t in [1.5, 2.0, 2.4] {
            let at = |p: P| lands(&flat, "phone1/c", p, t);
            let ear = lands(&flat, "man/skull", [4.0, -275.0], t);
            assert!(far(at([0.0, 0.0]), ear) < 0.5, "{what} at {t}");
            let (a, b) = (at([0.0, 0.0]), at([10.0, 0.0]));
            let way = ((b[1] - a[1]).atan2(side * (b[0] - a[0]))).to_degrees();
            assert!((way - turned).abs() < 1e-6, "{what} {way} at {t}");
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

/// Bent down over what it has, straight below its shoulders, its other hand
/// gets as near to that as it can: only of one who stands upright is that a
/// thing the one hand has down by its side.
#[test]
fn both_hands_have_what_is_below_one_who_bends_down() {
    for side in [1.0, -1.0] {
        for lean in [50.0, 60.0, 70.0] {
            let doc = stage(json!({
                "bag": {"op": "sack"},
                "man": {"op": "person", "inputs": {"holds": "bag"}, "params": {"position": [900, 900],
                    "flip": side < 0.0, "turn_torso": lean, "turn_arm_near": 10.0 - lean, "turn_fore_near": -20}},
                "out": {"op": "over", "inputs": ["man"]},
            }));
            let flat = laid(&doc);
            let palm = lands_by(&flat, "man/far", "hand_far", [20.0, -190.0], 1.0);
            let grip = lands(&flat, "bag/c", [20.0, -10.0], 1.0);
            // (Its arm is that much too short.)
            assert!(far(palm, grip) < 25.0, "{} at {lean}", far(palm, grip));
        }
    }
}

/// The same for what it is given on an input, wherever it stands; and what its
/// other hand has stays there.
#[test]
fn what_takes_two_hands_is_in_both_when_it_is_given() {
    let doc = |more: Json| {
        stage(json!({
            "sack": {"op": "sack"}, "cup1": {"op": "cup"},
            "man": with(json!({"op": "person", "inputs": {"holds": "sack"}, "params": {"scale": 1.5, "flip": true, "breathe": 1,
                "position": {"keys": [[0, [700, 900]], [4, [900, 900]]]}, "turn_torso": {"keys": [[0, 0], [4, 15]]}, "turn_arm_near": 30, "turn_fore_near": -95}}), more),
            "out": {"op": "over", "inputs": ["man"]},
        }))
    };
    let given = doc(json!({}));
    let found = misses(&given, Path::new("."));
    assert!(
        found.is_empty(),
        "{:?}",
        found.iter().map(|p| &p.message).collect::<Vec<_>>()
    );
    let flat = laid(&given);
    for k in 0..240 {
        let t = k as f64 / 60.0;
        let near = lands(&flat, "man/hand", [40.0, -190.0], t);
        assert!(far(lands(&flat, "sack/c", [-20.0, -10.0], t), near) < 1e-6, "at {t}");
        let palm = lands_by(&flat, "man/far", "hand_far", [20.0, -190.0], t);
        let (a, b) = (near, lands(&flat, "sack/c", [20.0, -10.0], t));
        let off = |f: f64| far(palm, [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]);
        let d = (0..=100).map(|k| off(k as f64 / 100.0)).fold(f64::INFINITY, f64::min);
        assert!(d < 0.5, "{d} px at {t}");
    }
    // Its far hand has a cup: that stays there.
    let flat = laid(&doc(json!({"inputs": {"holds": "sack", "holds_far": "cup1"}})));
    let palm = lands_by(&flat, "man/far", "hand_far", [20.0, -190.0], 1.0);
    let end = lands(&flat, "sack/c", [20.0, -10.0], 1.0);
    assert!(far(lands(&flat, "cup1/c", [0.0, -8.0], 1.0), palm) < 1e-6 && far(palm, end) > 20.0);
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

/// Every number of a film is the same whichever moment is asked for first, and by
/// however many threads.
fn same_whoever_asks(doc: &Document) {
    // Every number of it at a moment, of a film nobody asked yet.
    let anew = || lay_for(None, doc).0;
    let last = (20.0 * doc.format.duration) as usize;
    let at = |flat: &Flat, k: usize| {
        let of = |params: &BTreeMap<String, Param>| {
            let all = params.values().map(|p| p.eval(k as f64 / 20.0));
            all.collect::<Vec<_>>()
        };
        let all = flat
            .doc
            .nodes
            .values()
            .map(|n| (of(&n.params), n.items.iter().map(|i| of(&i.params)).collect::<Vec<_>>()));
        all.collect::<Vec<_>>()
    };
    let flat = anew();
    let up: Vec<_> = (0..last).map(|k| at(&flat, k)).collect();
    let flat = anew();
    for k in (0..last).rev() {
        assert!(at(&flat, k) == up[k], "{k}, asked from the last on");
    }
    for _ in 0..8 {
        let (flat, next) = (anew(), std::sync::atomic::AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| {
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if k >= last {
                            break;
                        }
                        assert!(at(&flat, k) == up[k], "{k}, asked with others");
                    }
                });
            }
        });
    }
}

/// From the front each hand goes to the other arm, one on its way back as the other
/// goes there: how each is turned waits for where the other is at many moments. That
/// comes to an end, and only one that sets off while the other is still there is told
/// that they wait for each other.
#[test]
fn a_hand_goes_to_the_arm_whose_hand_comes_from_its_own() {
    let mut parts = parts();
    parts["faces"] = faces();
    for (at, waits) in [(3.1, true), (3.4, false)] {
        let nodes = json!({
            "a": {"op": "faces", "params": {"position": [900, 900], "scale": 2}, "items": [
                {"do": "touch", "at": 1, "until": 2.6, "arm": "near", "to": "wrist_far"},
                {"do": "touch", "at": at, "until": 3.7, "arm": "far", "to": "elbow_near"}]},
            "out": {"op": "over", "inputs": ["a"]},
        });
        let mut doc = film(nodes, parts.clone());
        doc.format.duration = 4.0;
        let (done, came) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            if !waits {
                same_whoever_asks(&doc);
            }
            done.send(misses(&doc, Path::new(".")))
        });
        let said = came.recv_timeout(std::time::Duration::from_secs(120)).expect("no end");
        let of_that = said.iter().filter(|p| p.message.contains("wait for each other"));
        assert_eq!(
            (of_that.count(), said.len()),
            (usize::from(waits), usize::from(waits)),
            "{said:?}"
        );
    }
}

/// Something for two hands is where it is as they take it and leave it, and so is
/// whose they are, who bends for that: whichever moment is asked for first, and by
/// however many threads.
#[test]
fn two_hands_take_a_thing_the_same_way_whoever_asks_first() {
    let mut parts = parts();
    // (There is a way to hold it that comes and goes.)
    parts["sack"]["held"] = json!("cup");
    let nodes = json!({
        "bag": {"op": "sack", "params": {"position": [800, 750]}},
        "table1": {"op": "table", "params": {"position": [800, 900]}},
        "man": {"op": "person", "params": {"position": [700, 900]}, "items": [
            {"do": "pick_up", "what": "bag", "at": 1}, {"do": "put_down", "to": "table1.top", "at": 3}]},
        "out": {"op": "over", "inputs": ["table1", "man", "bag"]},
    });
    let mut doc = film(nodes, parts);
    doc.format.duration = 4.0;
    same_whoever_asks(&doc);
}

/// A film in which `a` takes a thing from where it lies, `b`, who faces the other way,
/// takes it from that hand and puts it down, and `a` takes it up from there. (`left`:
/// `a` faces left.)
fn passed(parts: &Json, thing: &str, left: bool) -> Document {
    let at = |x: f64, y: f64| [900.0 + if left { -x } else { x }, y];
    film(
        json!({
            "it": {"op": thing},
            "put": {"op": "transform", "inputs": {"source": "it"},
                "params": {"anchor": [0, 0], "position": at(-90.0, 735.0)}},
            "a": {"op": "person", "params": {"position": at(-170.0, 900.0), "flip": left}, "items": [
                {"do": "pick_up", "what": "put", "at": 1}, {"do": "pick_up", "what": "put", "at": 5}]},
            "b": {"op": "person", "params": {"position": at(130.0, 900.0), "flip": !left}, "items": [
                {"do": "pick_up", "what": "put", "at": 2.2}, {"do": "put_down", "to": at(-10.0, 730.0), "at": 3.6}]},
            "out": {"op": "over", "inputs": ["a", "b", "put"]},
        }),
        parts.clone(),
    )
}

/// Where a point of that thing is at a moment of that film.
fn passed_at(flat: &Flat, p: P, t: f64) -> P {
    let hands = ["a/figure/__slot7/0", "b/figure/__slot7", "a/figure/__slot7/1"];
    let by = shown_by(flat, "it/c", &[&hands[..], &["put/__held"]].concat(), t);
    lands_by(flat, "it/c", by, p, t)
}

/// Which way round a thing is seen is its own: whoever has it, passes it on, puts it
/// down and takes it up again. Who faces the other way has it by its other side.
#[test]
fn a_thing_stays_the_way_round_it_is_whoever_has_it() {
    let mut parts = parts();
    parts["bag"] = json!({"output": "c", "nodes": {"c": art()}, "held": "bag",
        "points": {"grip": {"at": [6, -40], "angle": -90}, "foot": [0, 0]}});
    let grips = [("cup", [0.0, -8.0]), ("bag", [6.0, -40.0]), ("sack", [-20.0, -10.0])];
    for ((thing, grip), left) in grips.iter().flat_map(|g| [(g, false), (g, true)]) {
        let doc = passed(&parts, thing, left);
        let said = misses(&doc, Path::new("."));
        assert!(said.is_empty(), "{thing} {left}: {said:?}");
        let flat = laid(&doc);
        let mut was = None;
        for k in 0..360 {
            let t = k as f64 / 60.0;
            let [foot, side] = [[0.0; 2], [10.0, 0.0]].map(|p| passed_at(&flat, p, t));
            // (As who has it first has it by itself.)
            let ahead = if left { -10.0 } else { 10.0 };
            assert!(
                far([side[0] - foot[0], side[1] - foot[1]], [ahead, 0.0]) < 0.5,
                "{thing} {left} is turned at {t}: {foot:?} {side:?}"
            );
            if let Some(was) = was.replace(foot) {
                assert!(
                    far(was, foot) < 16.0,
                    "{thing} {left} goes {} px at {t}",
                    far(was, foot)
                );
            }
        }
        for (t, who, side) in [(1.7, "a", 1.0), (3.0, "b", -1.0), (5.6, "a", 1.0)] {
            let palm = lands(&flat, &format!("{who}/hand"), [40.0, -190.0], t);
            let there = passed_at(&flat, [side * grip[0], grip[1]], t);
            assert!(
                far(palm, there) < 1e-6,
                "{thing} {left}: {who} has it {} px off",
                far(palm, there)
            );
        }
        same_whoever_asks(&doc);
    }
}

/// Of somebody who faces us the one hand has a jug's handle at its one side, the
/// other one at its other, the jug toward the middle: the place for that says so. It
/// stands so until it is taken, is upright and leans as the figure says, is brought
/// by its rim, and turns round from hand to hand.
#[test]
fn the_other_hand_of_one_who_faces_us_has_a_jug_the_other_way_round() {
    let mut parts = parts();
    parts["jug"] = json!({"output": "c", "nodes": {"c": art()}, "held": "cup.handle", "bounds": [-20, -76, 20, 0],
        "points": {"grip": {"at": [-22, -12], "angle": -90}, "foot": [0, 0], "rim": [0, -76], "mouth": [-12, -76]}});
    let mut faces = faces();
    for (side, x) in [("near", -21), ("far", 21)] {
        let items = faces["nodes"]["figure"]["items"].as_array_mut().unwrap();
        items.push(
            json!({"id": format!("handle_{side}"), "parent": format!("hand_{side}"), "pivot": [x, -90], "angle": -90,
            "mirrored": side == "far"}),
        );
        items.retain(|i| i["id"] != "in_near");
        faces["points"][format!("handle_{side}")] =
            json!({"on": format!("figure#handle_{side}"), "at": [x, -90], "angle": -90});
    }
    let items = faces["nodes"]["figure"]["items"].as_array_mut().unwrap();
    items.push(json!({"id": "in_near", "slot": "handle_near", "source": "$holds"}));
    items.push(json!({"id": "in_far", "slot": "handle_far"}));
    parts["faces"] = faces;
    // (Its hand has it all the while, or passes it on.)
    let brings = json!({"do": "bring", "to": "mouth", "at": 2, "until": 2.6, "arm": "far"});
    let passes = json!({"do": "pick_up", "what": "put", "at": 5, "arm": "near"});
    for (left, passed) in [(false, false), (false, true), (true, false), (true, true)] {
        let then = if passed { &passes } else { &brings };
        let doc = film(
            json!({
                "it": {"op": "jug"},
                "put": {"op": "transform", "inputs": {"source": "it"},
                    "params": {"anchor": [0, 0], "position": [900, 800]}},
                "a": {"op": "faces", "params": {"position": [900, 900], "flip": left,
                    "tilt_far": {"keys": [[3.2, 0], [3.4, if passed { 0 } else { 20 }]]}},
                    "items": [{"do": "pick_up", "what": "put", "at": 1, "arm": "far"}, then]},
                "out": {"op": "over", "inputs": ["a", "put"]},
            }),
            parts.clone(),
        );
        let said = misses(&doc, Path::new("."));
        assert!(said.is_empty(), "{left}: {said:?}");
        let flat = laid(&doc);
        let slots = ["a/figure/__slot14", "a/figure/__slot15", "put/__held"];
        let at = |p: P, t: f64| lands_by(&flat, "it/c", shown_by(&flat, "it/c", &slots, t), p, t);
        // (To the right of the picture, or to its left when the figure is turned round.)
        let side = if left { -1.0 } else { 1.0 };
        let last = if passed { ("near", -1.0) } else { ("far", 1.0) };
        for (t, (arm, out)) in [(0.2, ("", 1.0)), (1.6, ("far", 1.0)), (3.0, ("far", 1.0)), (6.0, last)] {
            let [grip, foot] = [[-22.0, -12.0], [0.0, 0.0]].map(|p| at(p, t));
            if passed || t < 3.2 {
                let there = [grip[0] - foot[0], grip[1] - foot[1]];
                assert!(
                    far(there, [side * out * 22.0, -12.0]) < 0.01,
                    "{left} at {t}: {there:?}"
                );
            }
            if !arm.is_empty() {
                let palm = lands_by(&flat, "a/arm", &format!("a/figure/hand_{arm}"), [out * 21.0, -90.0], t);
                assert!(far(palm, grip) < 1e-6, "{left} at {t}: {palm:?} {grip:?}");
            }
        }
        if !passed {
            let lips = lands(&flat, "a/skull", [0.0, -165.0], 2.3);
            let rim = at([0.0, -76.0], 2.3);
            assert!(far(rim, lips) < 0.5, "{left}: {rim:?} {lips:?}");
            // (It leans as the figure is drawn, whichever hand has it: 20 degrees clockwise.)
            let [top, foot] = [[0.0, -76.0], [0.0, 0.0]].map(|p| at(p, 4.0));
            let lean = (top[0] - foot[0]).atan2(foot[1] - top[1]).to_degrees();
            assert!((lean - side * 20.0).abs() < 0.01, "{left}: {lean}");
        }
        same_whoever_asks(&doc);
    }
}

/// A thing had by a handle at its side has that to the hand and the rest ahead of
/// it, whichever side it is drawn at, and however a film has turned it round: so it
/// stands until it is taken, too.
#[test]
fn a_handle_is_to_the_hand_whichever_side_it_is_drawn_at() {
    let mut parts = parts();
    for (name, side) in [("pan", 1.0), ("jug", -1.0)] {
        parts[name] = json!({"output": "c", "nodes": {"c": art()}, "held": "cup.handle", "bounds": [-30, -20, 30, 0],
            "points": {"grip": {"at": [side * 40.0, -12], "angle": -90}, "foot": [0, 0], "lip": [side * -30.0, -20]}});
    }
    for ((name, drawn), left, flipped) in [("pan", 1.0), ("jug", -1.0)]
        .iter()
        .flat_map(|p| [(p, false, false), (p, false, true), (p, true, false), (p, true, true)])
    {
        let ahead = if left { -1.0 } else { 1.0 };
        let doc = film(
            json!({
                "it": {"op": name},
                "put": {"op": "transform", "inputs": {"source": "it"},
                    "params": {"anchor": [0, 0], "position": [900.0 + ahead * 100.0, 720], "scale": [if flipped { -1 } else { 1 }, 1]}},
                "a": {"op": "person", "params": {"position": [900, 900], "flip": left}, "items": [
                    {"do": "pick_up", "what": "put", "at": 1},
                    {"do": "bring", "what": "put", "by": "lip", "to": [900.0 + ahead * 130.0, 640], "at": 2.4, "until": 4}]},
                "out": {"op": "over", "inputs": ["a", "put"]},
            }),
            parts.clone(),
        );
        let said = misses(&doc, Path::new("."));
        assert!(said.is_empty(), "{name} {left} {flipped}: {said:?}");
        let flat = laid(&doc);
        let ways = ["a/figure/__slot7", "put/__held"];
        let at = |p: P, t: f64| lands_by(&flat, "it/c", shown_by(&flat, "it/c", &ways, t), p, t);
        for t in [0.2, 1.0, 1.7, 5.0] {
            let [grip, foot] = [[drawn * 40.0, -12.0], [0.0, 0.0]].map(|p| at(p, t));
            let there = [grip[0] - foot[0], grip[1] - foot[1]];
            assert!(
                far(there, [-ahead * 40.0, -12.0]) < 0.01,
                "{name} {left} {flipped} at {t}: {there:?}"
            );
        }
        // (It tips over what its lip is brought to, away from who has it.)
        let [lip, grip] = [[drawn * -30.0, -20.0], [drawn * 40.0, -12.0]].map(|p| at(p, 3.2));
        assert!(
            far(lip, [900.0 + ahead * 130.0, 640.0]) < 0.5,
            "{name} {left} {flipped}: {lip:?}"
        );
        let down = (lip[1] - grip[1]).atan2(ahead * (lip[0] - grip[0])).to_degrees();
        assert!((down - 58.48).abs() < 0.01, "{name} {left} {flipped}: {down}");
        same_whoever_asks(&doc);
    }
}

/// People in a row, each with a hand on the next one's and that one's on his: each
/// waits for all others. Looking for what went wrong with that comes to an end, and
/// says so.
#[test]
fn a_row_of_people_who_wait_for_each_other_is_told_so() {
    const MANY: usize = 8;
    let mut nodes = json!({"body": art(), "arm": art(), "hand": art()});
    for k in 0..MANY {
        let mut items = vec![json!({"id": "torso", "source": "body", "pivot": [0, -120]})];
        for (side, x) in [("far", -20), ("near", 20)] {
            items.extend([
                json!({"id": format!("arm_{side}"), "parent": "torso", "source": "arm", "pivot": [x, -320]}),
                json!({"id": format!("fore_{side}"), "parent": format!("arm_{side}"), "source": "arm", "pivot": [x, -260]}),
                json!({"id": format!("hand_{side}"), "parent": format!("fore_{side}"), "source": "hand",
                    "pivot": [x, -200], "tip": [x, -190]}),
            ]);
        }
        nodes[format!("m{k}")] = json!({"op": "rig", "params": {"position": [200 + 130 * k, 900]}, "items": items});
    }
    let pairs = (1..MANY).flat_map(|k| {
        let (a, b) = (format!("m{}.hand_near", k - 1), format!("m{k}.hand_far"));
        [json!({"what": a, "to": b}), json!({"what": b, "to": a})]
    });
    nodes["holds"] = snap(pairs.collect());
    nodes["out"] = json!({"op": "over", "inputs": (0..MANY).map(|k| format!("m{k}")).collect::<Vec<_>>()});
    let mut doc = film(nodes, json!({}));
    doc.format.duration = 0.5;
    let (done, said) = std::sync::mpsc::channel();
    std::thread::spawn(move || done.send(misses(&doc, Path::new("."))));
    let said = said.recv_timeout(std::time::Duration::from_secs(120)).expect("no end");
    assert!(
        said.iter().any(|p| p.message.contains("wait for each other")),
        "{said:?}"
    );
}

#[test]
fn a_figure_knows_what_it_wears() {
    let mut parts = parts();
    parts["person"]["params"]["wears_head"] = json!(0);
    let bare = json!({"expr": "1 - step(0.5, $wears_head)"});
    parts["person"]["nodes"]["skull"]["params"]["opacity"] = bare;
    parts["comb"] = parts["hat"].clone();
    parts["comb"]["points"]["hair"] = json!([0, 0]);
    let hair = |on_head: &str, holds: Json, times: &[f64]| {
        let doc = film(
            json!({
                "hat1": {"op": "hat"}, "stone1": {"op": "stone"}, "comb1": {"op": "comb"},
                "man": {"op": "person", "inputs": if on_head.is_empty() { json!({}) } else { json!({"on_head": on_head}) }},
                "on": {"op": "snap", "items": holds},
                "out": {"op": "over", "inputs": {"bg": "man", "fg": "hat1"}},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        // (Pressed for good, it isn't there at all.)
        let skull = flat.doc.nodes.get("man/skull").map(|n| &n.params["opacity"]);
        let shows = |t: &f64| skull.map_or(0.0, |o| o.eval(*t).unwrap()[0]);
        times.iter().map(shows).collect::<Vec<_>>()
    };
    // Its hair is pressed under a hat it is given, and under one it puts on,
    // for as long as that is on.
    assert_eq!(hair("hat1", json!([]), &[0.0, 1.5, 3.5]), [0.0, 0.0, 0.0]);
    let puts_on = json!([{"what": "hat1.head", "to": "man.head", "from": 1, "until": 2}]);
    assert_eq!(hair("", puts_on, &[0.2, 1.0, 1.5, 3.0]), [1.0, 0.0, 0.0, 1.0]);
    // What lies on its head by another point of its own isn't worn.
    let lies = json!([{"what": "stone1.grip", "to": "man.head"}]);
    assert_eq!(hair("", lies, &[0.0, 2.0]), [1.0, 1.0]);
    // A comb sits in the hair, that stays.
    assert_eq!(hair("comb1", json!([]), &[0.0, 2.0]), [1.0, 1.0]);
}

/// It is told of a hand that has something, whatever that is, and of the hand
/// alone.
#[test]
fn a_figure_knows_whether_its_hands_have_anything() {
    let mut parts = parts();
    let man = &mut parts["person"];
    for (k, art) in [("has_near", "skull"), ("has_far", "body"), ("cup_near", "arm")] {
        man["params"][k] = json!(0);
        man["nodes"][art]["params"]["opacity"] = json!(format!("${k}"));
    }
    man["points"]["wrist_near"] = json!({"on": "figure#fore_near", "at": [40, -204]});
    let told = |holds: &str, on: Json, times: &[f64]| {
        let doc = film(
            json!({
                "cup1": {"op": "cup"}, "stone1": {"op": "stone"}, "sack1": {"op": "sack"},
                "man": {"op": "person", "inputs": if holds.is_empty() { json!({}) } else { json!({"holds": holds}) }},
                "on": {"op": "snap", "items": on},
                "out": {"op": "over", "inputs": ["man", "cup1", "stone1", "sack1"]},
            }),
            parts.clone(),
        );
        let flat = laid(&doc);
        // (What never shows isn't there at all.)
        let of = |art: &str, t: f64| {
            let n = flat.doc.nodes.get(&format!("man/{art}"));
            n.map_or(0.0, |n| n.params["opacity"].eval(t).unwrap()[0])
        };
        let all = |t: &f64| [of("skull", *t), of("body", *t), of("arm", *t)];
        times.iter().map(all).collect::<Vec<[f64; 3]>>()
    };
    // Near, far, and a cup in the near one: what has a word of its own. Letting
    // go, a hand is still round it for a moment.
    let cup = json!({"what": "cup1.grip", "to": "man.grip_near", "from": 1, "until": 2});
    let is = told("", json!([cup]), &[0.6, 0.85, 1.0, 2.0, 2.11, 2.295, 2.48]);
    assert_eq!(
        [is[0], is[2], is[3], is[4], is[6]],
        [[0.0; 3], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0; 3]]
    );
    for k in [1, 5] {
        assert!(is[k][0] == is[k][2] && (is[k][0] - 0.5).abs() < 1e-6, "{is:?}");
    }
    // Not round what flies off as it lets go; one that waits first is let go of.
    for (from, half) in [(2.6, 2.175), (2.7, 2.295)] {
        let flies = json!({"what": "cup1", "to": [1500, 800], "from": from, "before": 0.6});
        let is = told("", json!([cup, flies]), &[2.0, half, half + 0.18]);
        assert_eq!([is[0], is[2]], [[1.0, 0.0, 1.0], [0.0; 3]], "{from}");
        assert!((is[1][0] - 0.5).abs() < 1e-6, "{from}: {is:?}");
    }
    // One thing after another; and what says nothing, by any point of it, in the
    // other hand.
    let both = json!([
        {"what": "cup1.grip", "to": "man.grip_near", "from": 1, "until": 2},
        {"what": "sack1.grip", "to": "man.grip_near", "from": 2.3, "until": 3},
        {"what": "stone1", "to": "man.grip_far", "from": 2, "until": 4}]);
    let is = told("", both, &[1.5, 2.15, 2.5, 3.8, 5.0]);
    assert_eq!(
        [is[0][0], is[1][0], is[2][0], is[3][0], is[4][0]],
        [1.0, 1.0, 1.0, 0.0, 0.0]
    );
    assert_eq!([is[0][1], is[2][1], is[3][1], is[4][1]], [0.0, 1.0, 1.0, 0.0]);
    assert_eq!([is[0][2], is[2][2]], [1.0, 0.0]);
    // What it is given: a thing for two hands is in both.
    assert_eq!(told("stone1", json!([]), &[0.0, 9.0]), [[1.0, 0.0, 0.0]; 2]);
    assert_eq!(told("sack1", json!([]), &[0.0, 9.0]), [[1.0, 1.0, 0.0]; 2]);
    // What is on its wrist, or its head, isn't in its hand; nor is where that goes.
    let near = json!([{"what": "stone1", "to": "man.wrist_near"}, {"what": "cup1", "to": "man.head"},
        {"what": "man.grip_far", "to": [900, 500]}]);
    assert_eq!(told("", near, &[0.0, 9.0]), [[0.0; 3]; 2]);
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
    // (Or it is drawn the other way round in itself.)
    parts["round"] = jug(back("drops"));
    parts["round"]["params"]["flip"] = json!(false);
    parts["round"]["output"] = json!("all");
    parts["round"]["nodes"]["all"] = json!({"op": "transform", "inputs": {"source": "both"}, "params": {
        "anchor": [0, 0], "position": [0, 0], "scale": {"expr": ["1 - 2 * $flip", "1"]}}});
    let doc = film(
        json!({
            "jug1": {"op": "jug", "timing": {"offset": 0.5}}, "can1": {"op": "can"},
            "jug6": {"op": "round", "params": {"flip": true}}, "jug7": {"op": "round", "params": {"flip": true}},
            "fifth": {"op": "person", "inputs": {"holds": "jug6"},
                "params": {"position": [500, 900], "turn_arm_near": {"keys": [[0, 0], [4, -100]]}}},
            "sixth": {"op": "person", "inputs": {"holds": "jug7"},
                "params": {"position": [600, 900], "flip": true, "turn_arm_near": {"keys": [[0, 0], [4, -100]]}}},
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
            "far": {"op": "over", "inputs": {"in0": "man", "in1": "other", "in2": "third", "in3": "fourth", "in4": "fifth", "in5": "sixth"}},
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
            ("jug6/c", "jug6/drops"),
            ("jug7/c", "jug7/drops"),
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
    assert!(most.values().all(|m| *m > 50.0), "they turn: {most:?}");
}

/// The name of a place in a setting of a thing is where that is in the thing,
/// moment by moment, in a hand too, and in a formula that reads how far it is
/// turned as well: a receiver's cord ends at its telephone.
#[test]
fn a_place_a_thing_is_told_goes_along_in_a_hand() {
    let mut parts = parts();
    parts["receiver"] = json!({
        "output": "both", "held": "tool", "params": {"turned_by": 0, "to": [0, 0]},
        "points": {"grip": {"at": [0, -8], "angle": -90}, "foot": [0, 0]},
        "nodes": {"c": art(), "end": art(),
            "cord": {"op": "transform", "inputs": {"source": "end"}, "params": {
                "anchor": [0, 0], "position": {"expr": ["$to.x", "$to.y + 0 * $turned_by"]}}},
            "both": {"op": "over", "inputs": {"bg": "c", "fg": "cord"}}},
    });
    let doc = film(
        json!({
            "stone1": {"op": "stone"}, "one": {"op": "receiver", "params": {"to": "there.grip"}},
            "there": {"op": "transform", "inputs": {"source": "stone1"}, "params": {
                "anchor": [0, 0], "position": {"keys": [[0, [500, 700]], [4, [800, 650]]]}}},
            "two1": {"op": "receiver", "params": {"to": "there.grip"}},
            "two": {"op": "transform", "inputs": {"source": "two1"}, "params": {
                "anchor": [0, 0], "position": [1330, 890]}},
            "man": {"op": "person", "inputs": {"holds": "one"}, "params": {"position": [700, 900], "scale": 1.5,
                "flip": true, "turn_arm_near": {"keys": [[0, 0], [4, -100]]}}},
            "other": {"op": "person", "params": {"position": [1300, 900]}, "items": [
                {"do": "pick_up", "what": "two", "at": 1.5}]},
            "out": {"op": "over", "inputs": ["there", "two", "man", "other"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    for k in 0..=80 {
        let t = k as f64 / 20.0;
        let stone = lands(&flat, "stone1/c", [0.0, -8.0], t);
        for (end, by) in [
            ("one/end", ""),
            ("two1/end", if t < 1.5 { "two/__held" } else { "other/" }),
        ] {
            let cord = lands_by(&flat, end, by, [0.0, 0.0], t);
            assert!(far(cord, stone) < 0.01, "{end} at {t}: {cord:?} {stone:?}");
        }
    }
}

/// A page is turned to who reads it for as long as a hand has it, unless the
/// film says how it is turned; a shield as the arm is that has it; and what
/// stands around with a setting of that name is left alone.
#[test]
fn a_page_is_turned_to_its_reader() {
    let mut parts = parts();
    let flat = |held: Json| {
        json!({
            "output": "read", "held": held, "params": {"side": 0},
            "points": {"grip": {"at": [0, 0], "angle": -90}, "foot": [0, 0]},
            "nodes": {"c": art(), "read": {"op": "opacity", "inputs": {"source": "c"}, "params": {
                "opacity": {"expr": "1 - 0.25 * $side"}}}},
        })
    };
    parts["book"] = flat(json!("page"));
    parts["shield"] = flat(json!("shield"));
    parts["peel"] = flat(json!("tool"));
    let doc = film(
        json!({
            "book1": {"op": "book"}, "book2": {"op": "book", "params": {"side": 0}}, "book3": {"op": "book"},
            "book4": {"op": "book", "params": {"side": 0.4}},
            "shield1": {"op": "shield"}, "shield2": {"op": "shield"}, "peel1": {"op": "peel", "params": {"side": 0.5}},
            "a": {"op": "person", "inputs": {"holds": "book1", "holds_far": "shield1"}},
            "b": {"op": "person", "inputs": {"holds": "book2"}},
            "c": {"op": "person", "inputs": {"holds": "shield2"}},
            "d": {"op": "person", "inputs": {"holds_far": "peel1"}},
            "e": {"op": "person", "params": {"position": [300, 0]}, "items": [
                {"do": "pick_up", "what": "book3", "at": 1}, {"do": "put_down", "to": [330, -200], "at": 3}]},
            "out": {"op": "over", "inputs": ["a", "b", "c", "d", "e", "book3", "book4"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    let side = |id: &str, t: f64| {
        let v = flat.doc.nodes[&format!("{id}/read")].params["opacity"].eval(t).unwrap()[0];
        (4.0 * (1.0 - v) * 1e6).round() / 1e6
    };
    for t in [0.0, 1.5, 4.0] {
        let all = ["book1", "book2", "book4", "shield1", "shield2", "peel1"].map(|id| side(id, t));
        assert_eq!(all, [1.0, 0.0, 0.4, 2.0, 0.0, 0.5], "at {t}");
    }
    let taken = [0.5, 1.0, 1.9, 2.1, 3.0, 4.0].map(|t| side("book3", t));
    assert_eq!(taken, [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);
    // (Little at first, near where it lies.)
    for t in [1.14, 2.86] {
        assert!((0.1..0.4).contains(&side("book3", t)), "{t}: {}", side("book3", t));
    }
}

/// Letters on what a figure has are read whichever way that faces. What one
/// takes that faces the other way lies as it will have it, and doesn't turn
/// round then; passed on to one that faces it, it does.
#[test]
fn what_is_worn_back_to_front_is_upright() {
    // A hat, a feather in it ahead, and a pouch on a belt that hangs aslant.
    let mut parts = parts();
    let flips = || {
        json!({"op": "transform", "inputs": {"source": "c"}, "params": {
        "anchor": [0, 0], "position": [0, 0], "scale": {"expr": ["1 - 2 * $flip", "1"]}}})
    };
    let worn = |points: Json| {
        json!({"output": "all", "params": {"flip": false}, "points": points, "sizes": {"head": 30},
            "nodes": {"c": art(), "all": flips()}})
    };
    parts["hat"] = worn(json!({"head": {"at": [0, 12], "angle": 0}}));
    parts["pouch"] = worn(json!({"head": {"at": [0, 12], "angle": 20}}));
    for (thing, aslant) in [("hat", 0.0), ("pouch", 20f64)] {
        for (flip, faces) in [(false, false), (true, false), (false, true), (true, true)] {
            let doc = film(
                json!({"it": {"op": thing, "params": {"flip": flip}},
                    "man": {"op": "person", "inputs": {"on_head": "it"}, "params": {"position": [700, 900], "flip": faces}},
                    "out": {"op": "opacity", "inputs": {"source": "man"}}}),
                parts.clone(),
            );
            let flat = laid(&doc);
            let at = |p: P| lands(&flat, "it/c", p, 0.0);
            let skull = lands(&flat, "man/skull", [0.0, -280.0], 0.0);
            assert!(far(at([0.0, 12.0]), skull) < 1e-6, "{thing} {flip} {faces}");
            // (Drawn twice as large: it is made for a head half that.)
            let (o, x, y) = (at([0.0, 0.0]), at([10.0, 0.0]), at([0.0, 10.0]));
            let ahead = if flip == faces { 1.0 } else { -1.0 };
            let (s, c) = aslant.to_radians().sin_cos();
            let off = |p: P, to: P| far([p[0] - o[0], p[1] - o[1]], [to[0] * 20.0, to[1] * 20.0]);
            assert!(off(x, [ahead * c, -s]) < 1e-6, "{thing} {flip} {faces}: {x:?} of {o:?}");
            assert!(off(y, [ahead * s, c]) < 1e-6, "{thing} {flip} {faces}: {y:?} of {o:?}");
        }
    }
}

#[test]
fn a_part_of_a_thing_knows_when_that_is_mirrored() {
    // A sign with an arrow, a part of its own, that points the way `flip` says
    // however the sign is held.
    let mut parts = parts();
    parts["arrow"] = json!({
        "output": "a", "params": {"mirrored": 0, "flip": 0.25},
        "nodes": {"c": art(), "a": {"op": "transform", "inputs": {"source": "c"}, "params": {
            "anchor": [0, 0], "position": [0, 0], "scale": {"expr": ["1 - 2 * $mirrored", "1"]}}}},
    });
    parts["sign"] = json!({
        "output": "a", "held": "page", "params": {"mirrored": 0, "flip": 0},
        "points": {"grip": {"at": [-20, 0], "angle": -90}, "foot": [0, 0]},
        "nodes": {"a": {"op": "arrow", "params": {"mirrored": {"expr": "abs($flip - $mirrored)"}}}},
    });
    let film = film(
        json!({
            "one": {"op": "sign"}, "other": {"op": "sign", "params": {"flip": 1}},
            "sign1": {"op": "sign"}, "sign2": {"op": "sign", "params": {"flip": 1}},
            "sign3": {"op": "sign"}, "sign4": {"op": "sign", "params": {"flip": 1}},
            "man": {"op": "person", "inputs": {"holds": "sign1"}, "params": {"position": [700, 900]}},
            "ed": {"op": "person", "inputs": {"holds": "sign2"}, "params": {"position": [900, 900]}},
            "jo": {"op": "person", "inputs": {"holds": "sign3"}, "params": {"position": [1100, 900], "flip": true}},
            "al": {"op": "person", "inputs": {"holds": "sign4"}, "params": {"position": [1300, 900], "flip": true}},
            "out": {"op": "over", "inputs": ["one", "other", "man", "ed", "jo", "al"]},
        }),
        parts,
    );
    let flat = laid(&film);
    let signs = [
        ("one", false),
        ("other", true),
        ("sign1", false),
        ("sign2", true),
        ("sign3", false),
        ("sign4", true),
    ];
    for (sign, flips) in signs {
        let at = |x: f64| lands(&flat, &format!("{sign}/a/c"), [x, 0.0], 1.0)[0];
        assert_eq!(at(10.0) < at(0.0), flips, "{sign}");
    }
}

/// A thing knows when a hand has it: the handle of a pail is up then, and on
/// its way up as the hand gets there; it lies down once that is put down.
#[test]
fn a_thing_knows_when_a_hand_has_it() {
    let mut parts = parts();
    parts["pail"] = json!({
        "output": "both", "held": "tool", "params": {"in_hand": 0},
        "points": {"grip": {"on": "handle", "at": [0, -60], "angle": 0}, "foot": [0, 0]},
        "nodes": {"c": art(), "bow": art(),
            "handle": {"op": "transform", "inputs": {"source": "bow"}, "params": {
                "anchor": [0, -40], "position": [0, -40], "rotation": {"expr": "90 * (1 - $in_hand)"}}},
            "both": {"op": "over", "inputs": {"bg": "c", "fg": "handle"}}},
    });
    let at = |x: f64, y: f64, of: &str| {
        json!({"op": "transform", "inputs": {"source": of},
        "params": {"anchor": [0, 0], "position": [x, y]}})
    };
    let man = |x: f64, items: Json| json!({"op": "person", "params": {"position": [x, 900]}, "items": items});
    let doc = film(
        json!({
            "p1": {"op": "pail"}, "p2": {"op": "pail"}, "p3": {"op": "pail"}, "p4": {"op": "pail", "params": {"in_hand": 0.5}},
            "one": at(780.0, 800.0, "p1"), "three": at(200.0, 900.0, "p3"), "four": at(300.0, 900.0, "p4"),
            "ann": man(700.0, json!([{"do": "pick_up", "what": "one", "at": 1}, {"do": "put_down", "to": [790, 805], "at": 3}])),
            "bob": {"op": "person", "params": {"position": [1300, 900]}, "inputs": {"holds": "p2"},
                "timing": {"offset": 1}},
            "out": {"op": "over", "inputs": ["ann", "bob", "one", "three", "four"]},
        }),
        parts,
    );
    let said = misses(&doc, Path::new("."));
    assert!(said.is_empty(), "{said:?}");
    let flat = laid(&doc);
    let by = |t: f64| shown_by(&flat, "p1/c", &["ann/figure", "one/__held"], t);
    // How far its handle lies down, in the pail: 1 all the way.
    let lies = |id: &str, by: &str, t: f64| {
        let of = |what: &str| {
            let [a, b] = [[0.0, 0.0], [10.0, 0.0]].map(|p| lands_by(&flat, &format!("{id}/{what}"), by, p, t));
            (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
        };
        (of("bow") - of("c")).rem_euclid(360.0) / 90.0
    };
    for (t, is) in [
        (0.0, 1.0),
        (0.69, 1.0),
        (0.85, 0.5),
        (1.0, 0.0),
        (2.0, 0.0),
        (3.1, 0.0),
        (3.295, 0.5),
        (3.48, 1.0),
        (5.0, 1.0),
    ] {
        let lies = lies("p1", by(t), t);
        assert!((lies - is).abs() < 0.05, "{lies} for {is} at {t}");
    }
    for t in [1.0, 2.0, 5.0] {
        assert!(
            lies("p2", "", t).abs() < 1e-6 && (lies("p3", "", t) - 1.0).abs() < 1e-6,
            "{t}"
        );
        assert!((lies("p4", "", t) - 0.5).abs() < 1e-6, "{t}: told, it is so");
    }
    // It is had by the handle, wherever that is, and stands where it stood.
    let grip = lands_by(&flat, "p1/bow", by(2.0), [0.0, -60.0], 2.0);
    assert!(far(grip, lands(&flat, "ann/hand", [40.0, -190.0], 2.0)) < 1e-6);
    assert!(far(lands_by(&flat, "p1/c", by(0.5), [0.0; 2], 0.5), [780.0, 800.0]) < 1e-6);
    assert!(far(lands_by(&flat, "p1/c", by(4.0), [0.0; 2], 4.0), [790.0, 805.0]) < 1e-6);
    for k in 30..260 {
        let foot = |k: usize| lands_by(&flat, "p1/c", by(k as f64 / 60.0), [0.0; 2], k as f64 / 60.0);
        let step = far(foot(k), foot(k + 1));
        assert!(step < 25.0, "{step} px at frame {k}");
    }
}

#[test]
fn a_thing_knows_when_it_is_mirrored() {
    let mut parts = parts();
    parts["book"] = json!({
        "output": "both", "held": "page", "params": {"mirrored": 0},
        "points": {"grip": {"at": [-20, 0], "angle": -90}, "foot": [0, 0]},
        "nodes": {"c": art(), "words": art(),
            "read": {"op": "transform", "inputs": {"source": "words"}, "params": {
                "anchor": [0, 0], "position": [0, 0], "scale": {"expr": ["1 - 2 * $mirrored", "1"]}}},
            "both": {"op": "over", "inputs": {"bg": "c", "fg": "read"}}},
    });
    let doc = film(
        json!({
            "book1": {"op": "book"}, "book2": {"op": "book"}, "book3": {"op": "book"},
            "lies": {"op": "transform", "inputs": {"source": "book2"}, "params": {
                "anchor": [0, 0], "position": [1100, 740], "rotation": 8}},
            "man": {"op": "person", "inputs": {"holds": "book1"},
                "params": {"position": [700, 900], "flip": {"keys": [[0, 0, "hold"], [2, 1]]}}},
            "other": {"op": "person", "params": {"position": [1200, 900], "flip": true},
                "items": [{"do": "pick_up", "what": "lies", "at": 1}]},
            "third": {"op": "person", "params": {"position": [1000, 900]},
                "items": [{"do": "pick_up", "what": "lies", "at": 3}]},
            "out": {"op": "over", "inputs": ["man", "other", "third", "lies", "book3"]},
        }),
        parts,
    );
    let flat = laid(&doc);
    let at = |id: &str, x: f64, t: f64| {
        let by = match id.starts_with("book2") {
            true if t >= 3.0 => "third/",
            true if t >= 1.0 => "other/",
            _ => "",
        };
        lands_by(&flat, id, by, [x, 0.0], t)
    };
    for k in 0..240 {
        let t = k as f64 / 60.0;
        // (How wide it is seen.)
        let wide = |id: &str| at(id, 10.0, t)[0] - at(id, 0.0, t)[0];
        let sides = [("book1", t >= 2.0), ("book2", t < 3.27), ("book3", false)];
        for (book, mirrored) in sides {
            let (cover, words) = (wide(&format!("{book}/c")), wide(&format!("{book}/words")));
            assert_eq!(cover < 0.0, mirrored, "{book} at {t}: {cover}");
            assert!((words - cover.abs()).abs() < 1e-6, "{book} is read at {t}: {words}");
        }
    }
    // It lies on the same spot, turned as it was told.
    assert!(far(at("book2/c", 0.0, 0.5), [1100.0, 740.0]) < 1e-6);
    let edge = at("book2/c", -10.0, 0.5);
    let (s, c) = 8f64.to_radians().sin_cos();
    assert!(far(edge, [1100.0 + 10.0 * c, 740.0 + 10.0 * s]) < 1e-6, "{edge:?}");
    // Nothing of it jumps as it is taken.
    for x in [-20.0, 0.0, 10.0] {
        for k in 58..64 {
            let t = k as f64 / 60.0;
            let step = far(at("book2/c", x, t), at("book2/c", x, t + 1.0 / 60.0));
            assert!(step < 6.0, "{x} goes {step} px at {t}");
        }
    }
}

/// What a hand lets go of is among its figure's drawings until its fingers open:
/// not what flies off or goes back to where it is drawn, nor what another hand has
/// by then, or is seen without the figure. The same before it is taken.
#[test]
fn what_a_hand_lets_go_of_is_in_it_until_that_opens() {
    let line = |more: Json| {
        with(
            json!({"what": "it.grip", "to": "him.grip_near", "from": 1, "until": 3}),
            more,
        )
    };
    let to = |more: Json| with(json!({"what": "it.grip", "to": [1300, 800]}), more);
    let faded = |of: &str, keys: Json| json!({"op": "opacity", "inputs": {"source": of}, "params": {"opacity": {"keys": keys}}});
    let over = |all: &[&str]| json!({"op": "over", "inputs": all});
    let him = |more: Json| with(json!({"op": "person", "params": {"position": [700, 900]}}), more);
    // What there is of it, and whether it is in the hand before that takes it and
    // after it lets go.
    for (why, lines, more, nearby) in [
        ("it stays there", json!([line(json!({}))]), json!({}), [true; 2]),
        (
            "it is put on something",
            json!([line(json!({})), to(json!({"from": 3}))]),
            json!({}),
            [true; 2],
        ),
        (
            "thrown",
            json!([line(json!({})), to(json!({"from": 3.6, "before": 0.6}))]),
            json!({}),
            [true, false],
        ),
        (
            "caught",
            json!([line(json!({"before": 0.6}))]),
            json!({}),
            [false, true],
        ),
        (
            "it goes back",
            json!([line(json!({"then": "back"}))]),
            json!({}),
            [true, false],
        ),
        (
            "the other hand takes it",
            json!([
                line(json!({})),
                line(json!({"to": "him.grip_far", "from": 3, "until": 4.5}))
            ]),
            json!({}),
            [true; 2],
        ),
        (
            "it has a place of its own",
            json!([to(json!({"from": 0, "until": 5})), line(json!({}))]),
            json!({}),
            [true, false],
        ),
        (
            "he takes another",
            json!([
                line(json!({})),
                line(json!({"what": "more.grip", "from": 3.4, "until": 4.5}))
            ]),
            json!({"more": {"op": "cup"}, "out": over(&["him", "it", "more"])}),
            [true; 2],
        ),
        // He is seen as it is taken and let go, but not as long as it.
        (
            "he comes and goes",
            json!([line(json!({}))]),
            json!({"who": faded("him", json!([[0.9, 0], [1, 1], [3, 1], [3.1, 0]])), "out": over(&["who", "it"])}),
            [false; 2],
        ),
        (
            "he is gone",
            json!([line(json!({}))]),
            json!({"him": him(json!({"timing": {"out": 3.1}}))}),
            [true, false],
        ),
        (
            "both go",
            json!([line(json!({}))]),
            json!({"both": over(&["him", "it"]), "out": faded("both", json!([[3, 1], [3.1, 0]]))}),
            [true; 2],
        ),
        // What it alone is faded by goes along.
        (
            "it goes",
            json!([line(json!({}))]),
            json!({"faint": faded("it", json!([[3, 1], [3.1, 0]])), "out": over(&["him", "faint"])}),
            [true; 2],
        ),
        // The film says itself how the hand is, or it has no word for how it has it.
        (
            "he is told",
            json!([line(json!({}))]),
            json!({"him": him(json!({"params": {"position": [700, 900], "cup_near": 1}}))}),
            [false; 2],
        ),
        (
            "a stone",
            json!([line(json!({}))]),
            json!({"it": {"op": "stone"}}),
            [false; 2],
        ),
    ] {
        let nodes = json!({"it": {"op": "cup"}, "him": him(json!({})), "list": snap(lines.clone()), "out": over(&["him", "it"])});
        let flat = laid(&film(with(nodes, more), fingers()));
        let [own, near, far] = ["it/__held", "him/figure/__slot7", "him/figure/__slot3"];
        let other = lines[1]["to"] == "him.grip_far";
        for k in 0..1200 {
            let t = k as f64 / 240.0;
            let is = match (t * 60.0).round() / 60.0 {
                // (Until then it is in the air.)
                _ if t < 1.0 && why == "caught" => own,
                f if (1.0..3.0).contains(&f) => near,
                f if other && (3.0..4.5).contains(&f) => far,
                f if other && f > 3.0 && closed(&flat, "him/far", t) => far,
                f if f < 1.0 && nearby[0] && closed(&flat, "him/hand", t) => near,
                // (The hand stays closed for what it takes next.)
                f if f > 2.0 && t < 3.295 && !other && nearby[1] && closed(&flat, "him/hand", t) => near,
                _ => own,
            };
            assert_eq!(shown_by(&flat, "it/c", &[own, near, far], t), is, "{why}, at {t}");
        }
    }
}

/// It stands as who takes it first will have it, where that only turns it round on
/// its foot. Without one, or stuck by another point, it lies as the film has it until
/// then.
#[test]
fn a_thing_waits_turned_round_only_on_its_foot() {
    let mut parts = parts();
    parts["sheet"] = json!({"output": "c", "nodes": {"c": art()}, "held": "page",
        "points": {"grip": {"at": [30, -10], "angle": -90}}});
    for (thing, stuck, lies, had) in [
        ("cup", None, -10.0, -10.0),
        ("cup", Some("put.foot"), -10.0, -10.0),
        ("cup", Some("put.mouth"), 10.0, 10.0),
        ("sheet", None, 10.0, -10.0),
        ("sheet", Some("put.grip"), 10.0, -10.0),
    ] {
        let mut nodes = json!({
            "it": {"op": thing},
            "put": {"op": "transform", "inputs": {"source": "it"}, "params": {"anchor": [0, 0], "position": [800, 735]}},
            "her": {"op": "person", "params": {"position": [880, 900], "flip": true}, "items": [
                {"do": "pick_up", "what": "put", "at": 2}]},
            "out": {"op": "over", "inputs": ["her", "put"]},
        });
        if let Some(what) = stuck {
            nodes["list"] = snap(json!([{"what": what, "to": [800, 735], "from": 0, "until": 2}]));
        }
        let flat = laid(&film(nodes, parts.clone()));
        let own = &parts[thing]["points"];
        let at = |t: f64, p: P| {
            let by = shown_by(&flat, "it/c", &["her/figure/__slot7", "put/__held"], t);
            lands_by(&flat, "it/c", by, p, t)
        };
        for (t, wide) in [(0.5, lies), (1.7, lies), (3.0, had)] {
            let [a, b] = [[0.0; 2], [10.0, 0.0]].map(|p| at(t, p));
            assert!(
                (b[0] - a[0] - wide).abs() < 1e-6,
                "{thing} {stuck:?}: {} wide at {t}",
                b[0] - a[0]
            );
        }
        let by = match stuck.map(|s| s.strip_prefix("put.").unwrap()) {
            Some("mouth") => own["mouth"].clone(),
            Some("grip") => own["grip"]["at"].clone(),
            _ => json!([0, 0]),
        };
        let there = at(0.5, [by[0].as_f64().unwrap(), by[1].as_f64().unwrap()]);
        assert!(far(there, [800.0, 735.0]) < 1e-6, "{thing} {stuck:?} lies at {there:?}");
    }
}

/// What turns with the hand comes out right for who faces the other way: its line
/// goes over there by the shorter way, always as long as it is, and it turns round
/// that. (Not round the one that stands up in it, which would make it short.)
#[test]
fn a_tool_that_is_passed_on_turns_round_its_own_line() {
    let mut parts = parts();
    parts["knife"] = json!({"output": "c", "nodes": {"c": art()}, "held": "tool",
        "points": {"grip": {"at": [-20, 0], "angle": 0}, "tip": [40, 0], "edge": [10, 4], "foot": [0, 0]}});
    for left in [false, true] {
        let doc = passed(&parts, "knife", left);
        let flat = laid(&doc);
        let way = |t: f64| {
            let [a, b] = [[-20.0, 0.0], [40.0, 0.0]].map(|p| passed_at(&flat, p, t));
            assert!((far(a, b) - 60.0).abs() < 1e-6, "{left}: {} px long at {t}", far(a, b));
            (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
        };
        // (How wide it is seen, and which side of it is up.)
        let wide = |t: f64| {
            let [a, b, c] = [[0.0; 2], [10.0, 0.0], [0.0, 10.0]].map(|p| passed_at(&flat, p, t));
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 100.0
        };
        let ahead = if left { -1.0 } else { 1.0 };
        assert!((wide(1.7) - ahead).abs() < 1e-6 && (wide(3.0) + ahead).abs() < 1e-6);
        let turns: Vec<f64> = (130..180)
            .map(|k| (way((k + 1) as f64 / 60.0) - way(k as f64 / 60.0) + 180.0).rem_euclid(360.0) - 180.0)
            .collect();
        let most = turns.iter().fold(0.0, |m: f64, d| m.max(d.abs()));
        assert!(
            most < 16.0 && turns.iter().sum::<f64>().abs() < 180.0,
            "{left}: {turns:?}"
        );
        same_whoever_asks(&doc);
    }
}

/// It turns round with who has it, and stays so then; one that is told to be the
/// other way round is so all the time.
#[test]
fn a_thing_turns_round_with_who_has_it() {
    let doc = |flip: bool| {
        stage(json!({
            "it": {"op": "cup"},
            "put": {"op": "transform", "inputs": {"source": "it"}, "params": {
                "anchor": [0, 0], "position": [810, 735], "scale": [if flip { -1 } else { 1 }, 1]}},
            "a": {"op": "person", "params": {"position": [730, 900], "flip": {"keys": [[0, 0, "hold"], [2, 1]]}}, "items": [
                {"do": "pick_up", "what": "put", "at": 1}, {"do": "put_down", "to": [650, 730], "at": 3}]},
            "b": {"op": "person", "params": {"position": [560, 900]}, "items": [{"do": "pick_up", "what": "put", "at": 4.5}]},
            "out": {"op": "over", "inputs": ["a", "b", "put"]},
        }))
    };
    for (flip, own) in [(false, 1.0), (true, -1.0)] {
        let flat = laid(&doc(flip));
        for k in 0..360 {
            let t = k as f64 / 60.0;
            let by = shown_by(
                &flat,
                "it/c",
                &["a/figure/__slot7", "b/figure/__slot7", "put/__held"],
                t,
            );
            let [a, b] = [[0.0; 2], [10.0, 0.0]].map(|p| lands_by(&flat, "it/c", by, p, t));
            let is = if t < 2.0 { own } else { -own };
            assert!((b[0] - a[0] - 10.0 * is).abs() < 0.1, "{flip}: {} at {t}", b[0] - a[0]);
        }
    }
}

/// A figure from the side or from the front that picks up something for two hands with
/// each of `arms`, a second one after another, and puts it down at 5 s.
fn taken_by(who: &str, arms: &[&str]) -> Document {
    let mut parts = parts();
    parts["faces"] = faces();
    let take = |(k, arm): (usize, &&str)| json!({"do": "pick_up", "what": "bag", "arm": arm, "at": 1.0 + k as f64});
    let mut items: Vec<Json> = arms.iter().enumerate().map(take).collect();
    items.push(json!({"do": "put_down", "at": 5, "to": [800, 750]}));
    let (scale, x) = if who == "faces" { (1.5, 780) } else { (1.0, 700) };
    let mut doc = film(
        json!({
            "it": {"op": "sack"},
            "bag": {"op": "transform", "inputs": {"source": "it"}, "params": {"anchor": [0, 0], "position": [800, 750]}},
            "man": {"op": who, "params": {"position": [x, 900], "scale": scale}, "items": items},
            "out": {"op": "over", "inputs": ["man", "bag"]},
        }),
        parts,
    );
    doc.format.duration = 6.5;
    doc
}

/// Where the palms of its near and its far hand are, how those are turned, and where
/// what it takes is: by its grip, and by its foot.
fn hands_and_thing(flat: &Flat, who: &str, t: f64) -> [P; 6] {
    let [(near, by, a), (far_, far_by, b)] = match who {
        "faces" => [
            ("man/arm", "hand_near", [-21.0, -87.0]),
            ("man/arm", "hand_far", [21.0, -87.0]),
        ],
        _ => [
            ("man/hand", "", [40.0, -190.0]),
            ("man/far", "hand_far", [20.0, -190.0]),
        ],
    };
    let ways: Vec<String> = flat
        .doc
        .nodes
        .keys()
        .filter(|k| k.starts_with("man/figure/__slot"))
        .cloned()
        .collect();
    let part = |w: &&str| !ways.iter().any(|o| o.starts_with(&format!("{w}/")));
    let mut ways: Vec<&str> = ways.iter().map(|w| w.as_str()).filter(part).collect();
    ways.push("bag/__held");
    let way = shown_by(flat, "it/c", &ways, t);
    let up = |p: P| [p[0], p[1] - 10.0];
    [
        lands_by(flat, near, by, a, t),
        lands_by(flat, near, by, up(a), t),
        lands_by(flat, far_, far_by, b, t),
        lands_by(flat, far_, far_by, up(b), t),
        lands_by(flat, "it/c", way, [-20.0, -10.0], t),
        lands_by(flat, "it/c", way, [0.0, 0.0], t),
    ]
}

/// How far each of them goes at most in a frame, and each hand turns (degrees).
fn strides(all: &[[P; 6]]) -> (f64, f64) {
    let way = |a: &[P; 6], i: usize| (a[i + 1][1] - a[i][1]).atan2(a[i + 1][0] - a[i][0]).to_degrees();
    let mut most = (0.0f64, 0.0f64);
    for w in all.windows(2) {
        for i in 0..6 {
            most.0 = most.0.max(far(w[0][i], w[1][i]));
        }
        for i in [0, 2] {
            let by = way(&w[1], i) - way(&w[0], i);
            most.1 = most.1.max(((by + 180.0).rem_euclid(360.0) - 180.0).abs());
        }
    }
    most
}

/// Told to take what it has in that hand already, or in both, a figure moves as if it
/// weren't.
#[test]
fn what_it_has_it_does_not_go_for_again() {
    for (who, arm) in ["person", "faces"]
        .iter()
        .flat_map(|w| ["near", "far", "both"].map(|a| (*w, a)))
    {
        let (once, again) = (taken_by(who, &[arm]), taken_by(who, &[arm, arm, arm]));
        let (once, again) = (laid(&once), laid(&again));
        for k in 0..390 {
            let t = k as f64 / 60.0;
            let (a, b) = (hands_and_thing(&once, who, t), hands_and_thing(&again, who, t));
            assert!(
                (0..6).all(|i| far(a[i], b[i]) < 1e-9),
                "{who} {arm} at {t}: {a:?} {b:?}"
            );
        }
    }
}

/// A thing goes from one hand to the other, to both, and back: it stays with those,
/// nothing jumps or turns over, and once it is put down both hands are where they
/// were. (Whichever has it puts it down, and none is left in the air.)
#[test]
fn a_thing_goes_from_hand_to_hand() {
    for (who, arms) in ["person", "faces"].iter().flat_map(|w| {
        [
            &["both"][..],
            &["far"],
            &["near", "both", "far", "near"],
            &["far", "both", "near"],
            &["far", "both"],
            &["both", "near"],
            &["both", "far"],
            &["near", "both", "near"],
        ]
        .map(|a| (*w, a))
    }) {
        let doc = taken_by(who, arms);
        let (done, came) = std::sync::mpsc::channel();
        let looked = doc.clone();
        std::thread::spawn(move || done.send(misses(&looked, Path::new("."))));
        let said = came.recv_timeout(std::time::Duration::from_secs(120)).expect("no end");
        assert!(said.is_empty(), "{who} {arms:?}: {said:?}");
        let flat = laid(&doc);
        let all: Vec<_> = (0..390).map(|k| hands_and_thing(&flat, who, k as f64 / 60.0)).collect();
        let (px, turn) = strides(&all);
        assert!(
            px < 10.0 && turn < 12.0,
            "{who} {arms:?}: {px} px, {turn} degrees in a frame"
        );
        for (k, arm) in arms.iter().enumerate() {
            let until = if k + 1 < arms.len() { 2.0 + k as f64 } else { 5.0 };
            let of = |t: f64| all[(t * 60.0).round() as usize];
            for t in [1.0 + k as f64, 1.5 + k as f64, until - 0.05] {
                let [near, _, other, _, grip, _] = of(t);
                let has = if *arm == "far" { other } else { near };
                assert!(
                    far(has, grip) < 1e-6,
                    "{who} {arms:?}: {} px off at {t}",
                    far(has, grip)
                );
            }
            // (The other one has it by a place of its own, or next to that: once it has
            // gone over there, when it had it alone.)
            let scale = if who == "faces" { 1.5 } else { 1.0 };
            let over = k > 0 && arms[k - 1] == "far";
            let [.., other, _, grip, _] = of(1.0 + k as f64 + if over { 0.6 } else { 0.2 });
            let apart = far(other, grip) / scale;
            assert!(
                *arm != "both" || (20.0..41.0).contains(&apart),
                "{who} {arms:?}: {apart} px apart"
            );
        }
        let ([a, _, b, _, _, foot], last) = (all[0], all[389]);
        assert!(
            far(a, last[0]) < 1e-6 && far(b, last[2]) < 1e-6,
            "{who} {arms:?}: {last:?}"
        );
        assert!(far(foot, last[5]) < 1e-6, "{who} {arms:?}: {last:?}");
    }
}

/// How much a hand goes somewhere is told by when it does, for every hand: as much as
/// it does where it gets there, and as much for the other hand on something the first
/// holds out to its side, where that hardly comes. (Asked for with where that is,
/// whoever asks waits for that.)
#[test]
fn how_much_a_hand_goes_there_is_told_by_the_time() {
    for (who, out) in [("person", false), ("faces", false), ("faces", true)] {
        let mut doc = taken_by(who, &["both"]);
        if out {
            let sack = doc.components.get_mut("sack").unwrap();
            let near = serde_json::from_value(json!([-20, -10])).unwrap();
            sack.points.insert("grip_far".into(), near);
            let man = doc.nodes.get_mut("man").unwrap();
            man.items.clear();
            man.inputs.insert("holds".into(), "it".into());
            man.params.insert("turn_arm_near".into(), Param::Number(60.0));
            doc.nodes.get_mut("out").unwrap().inputs.retain(|_, of| of == "man");
        }
        let (mut fonts, mut kept, mut diagnostics) = (crate::geom::Fonts::new(), Default::default(), Vec::new());
        let mut x = crate::expand::Expander {
            device: None,
            base_dir: Path::new("."),
            fonts: &mut fonts,
            kept: &mut kept,
            diagnostics: &mut diagnostics,
            found: Some(&mut Default::default()),
        };
        let (_flat, holds) = x.laid_out(&doc).unwrap();
        let movers = holds.iter().flat_map(|h| &h.movers);
        let hands: Vec<_> = movers
            .map(|m| m.numbers.solved().unwrap())
            .filter(|s| s.reaches(0.0).is_some())
            .collect();
        assert_eq!(hands.len(), 1, "{who} {out}");
        for k in 0..390 {
            let t = k as f64 / 60.0;
            let (told, is) = (hands[0].reaches(t).unwrap(), hands[0].at(t)[2]);
            match out {
                true => assert!(told == 1.0 && is < 0.9, "{who} at {t}: {told}, {is}"),
                false => assert!((told - is).abs() < 1e-9, "{who} at {t}: {told}, {is}"),
            }
        }
    }
}

/// A film is freed with all it was worked out from once nobody has it any more: a
/// thing and the hand that has it ask each other where they are, and so do people who
/// take it from each other.
#[test]
fn a_film_is_freed_with_what_is_in_its_hands() {
    let flat = laid(&stage(json!({
        "cup1": {"op": "cup"}, "hat1": {"op": "hat"}, "bag": {"op": "sack", "params": {"position": [800, 750]}},
        "table1": {"op": "table", "params": {"position": [800, 900]}},
        "man": {"op": "person", "params": {"position": [700, 900], "look": "other.head"}, "inputs": {"holds_far": "cup1", "on_head": "hat1"},
            "items": [{"do": "pick_up", "what": "bag", "at": 1}]},
        "other": {"op": "person", "params": {"position": [900, 900], "flip": true}, "items": [
            {"do": "pick_up", "what": "bag", "at": 2}, {"do": "put_down", "to": "table1.top", "at": 4}]},
        "out": {"op": "over", "inputs": ["table1", "man", "other", "bag"]},
    })));
    let mut kept = Vec::new();
    for n in flat.doc.nodes.values() {
        for p in n.params.values().chain(n.items.iter().flat_map(|i| i.params.values())) {
            assert!(matches!(p, Param::Text(_)) || p.eval(2.0).is_some() || matches!(p, Param::Bool(_)));
            if let Param::Computed(c) = p {
                kept.push(Arc::downgrade(&c.of));
            }
        }
    }
    assert!(kept.len() > 20, "{} numbers are worked out", kept.len());
    drop(flat);
    let left = kept.iter().filter(|w| w.strong_count() > 0).count();
    assert_eq!(left, 0, "of {}", kept.len());
}

/// Where somebody puts a thing down or throws it to, in numbers, is a place in the
/// picture they are in, as where they walk to is: the thing gets to where the hand
/// does, though it is in another picture.
#[test]
fn a_place_is_one_in_the_picture_of_who_is_told_it() {
    // (What is put into the room is a little smaller, and somewhere else.)
    let room = |scale: f64| json!({"op": "transform", "inputs": {"source": "both"}, "params": {"anchor": [0, 0], "position": [100, 200], "scale": scale}});
    for (does, inside, scale) in ["put_down", "throw"]
        .iter()
        .flat_map(|does| [("man", 0.6), ("it", 0.6), ("man", 1.0)].map(|(i, s)| (*does, i, s)))
    {
        let there = |p: P| [100.0 + scale * p[0], 200.0 + scale * p[1]];
        // (Both stand side by side in the film.)
        let (it, to) = match inside {
            "man" => (there([800.0, 900.0]), there([780.0, 880.0])),
            _ => ([700.0 / scale, 700.0 / scale], [780.0, 880.0]),
        };
        let flat = laid(&stage(json!({
            "it": {"op": "cup", "params": {"position": it}},
            "man": {"op": "person", "params": {"position": [700, 900]}, "items": [
                {"do": "pick_up", "what": "it", "at": 1}, {"do": does, "to": [780, 880], "at": 3}]},
            "stone1": {"op": "stone"},
            "both": {"op": "over", "inputs": ["stone1", inside]},
            "room": room(scale),
            "out": {"op": "over", "inputs": ["room", if inside == "man" { "it" } else { "man" }]},
        })));
        let foot = |t: f64| {
            let way = shown_by(&flat, "it/c", &["man/figure/__slot", "it/__held"], t);
            lands_by(&flat, "it/c", way, [0.0, 0.0], t)
        };
        let (is, left) = (foot(5.0), foot(2.999));
        assert!(far(is, to) < 1e-6, "{does}, {inside} at {scale}: {is:?}, not {to:?}");
        // (It is put down there.)
        assert!(
            does == "throw" || far(left, to) < 2.0,
            "{inside} at {scale}: {left:?}, then {to:?}"
        );
    }
}
