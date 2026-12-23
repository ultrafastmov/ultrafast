//! Figures that go to places by themselves, in scenes laid out as they are for
//! drawing.

use super::*;

/// A street: a house whose door is on a step, a chair with a back, somebody.
/// The person is as wide as a drawn one says it is.
fn street(position: Json, acts: Json, more: Json) -> Document {
    let dot = || json!({"op": "shape", "params": {"size": [4, 4]}});
    let mut drawn = person(json!([0, 0]), json!([]));
    drawn["params"].as_object_mut().unwrap().remove("position");
    let figure = json!({"output": "figure", "rest": "figure", "bounds": [-50, -350, 50, 0],
        "points": {"head": {"on": "figure#torso", "at": [0, -300]}, "foot": [0, 0]},
        "nodes": {"dot": dot(), "figure": drawn}});
    let mut nodes = json!({
        "dot": dot(),
        "house": {"op": "house", "params": {"at": [1000, 800]}},
        "chair": {"op": "chair", "params": {"at": [500, 800]}},
        "ann": {"op": "person", "params": {"position": [1500, 850]}},
        "man": {"op": "person", "items": acts},
        "out": {"op": "over", "inputs": ["house", "chair", "ann", "man"]},
    });
    if !position.is_null() {
        nodes["man"]["params"] = json!({"position": position});
    }
    merge(&mut nodes, more);
    let placed =
        json!({"op": "transform", "inputs": {"source": "dot"}, "params": {"anchor": [0, 0], "position": "$at"}});
    let part = |points: Json| json!({"output": "at", "params": {"at": [0, 0]}, "points": points, "nodes": {"dot": dot(), "at": placed}});
    let components = json!({
        "house": part(json!({"foot": [0, 0], "door": [40, -30]})),
        "chair": part(json!({"foot": [0, 0], "seat": [0, -110], "back": [50, -180]})),
        "person": figure,
    });
    let mut doc = film(nodes, components);
    doc.format.duration = 13.0;
    doc
}

fn merge(a: &mut Json, b: Json) {
    match (a, b) {
        (Json::Object(a), Json::Object(b)) => {
            for (k, v) in b {
                merge(a.entry(k).or_insert(Json::Null), v);
            }
        }
        (a, b) => *a = b,
    }
}

/// Where its hips are (the px of its art at (0, -200)), and which way it
/// faces.
fn hips(f: &Flat, t: f64) -> (P, f64) {
    hips_of(f, "man", t)
}

fn hips_of(f: &Flat, who: &str, t: f64) -> (P, f64) {
    let (dot, torso) = (format!("{who}/dot"), format!("{who}/figure/torso"));
    let at = lands_by(f, &dot, &torso, [0.0, -200.0], t);
    let ahead = lands_by(f, &dot, &torso, [40.0, -200.0], t);
    (at, (ahead[0] - at[0]).signum())
}

/// Where the sole of a foot of its is.
fn sole(f: &Flat, foot: &str, t: f64) -> P {
    lands_by(f, "man/dot", &format!("man/figure/shin_{foot}"), [0.0, 0.0], t)
}

#[test]
fn a_figure_walks_to_what_is_named() {
    let acts = json!([
        {"do": "walk", "to": "house", "at": 4},
        {"do": "walk", "to": "chair", "at": 7.5},
        {"do": "sit", "to": "chair.seat", "at": 8.4, "until": 9},
        {"do": "walk", "to": "ann", "at": 12, "from": 9.2},
    ]);
    let f = laid(&street(json!([200, 800]), acts, json!({})));
    // It stands until it sets off, and is there by then: on the step.
    assert!(far(hips(&f, 0.0).0, [200.0, 600.0]) < 4.0, "{:?}", hips(&f, 0.0));
    let (at, side) = hips(&f, 4.2);
    assert!(
        (at[0] - 1040.0).abs() < 4.0 && (at[1] - 570.0).abs() < 6.0 && side > 0.0,
        "{at:?}"
    );
    for foot in ["near", "far"] {
        assert!(
            (sole(&f, foot, 4.2)[1] - 770.0).abs() < 3.0,
            "{:?}",
            sole(&f, foot, 4.2)
        );
    }
    // Back to the chair, down from the step, and round to face away from what
    // it leans on.
    assert!(hips(&f, 5.5).1 < 0.0);
    let (at, side) = hips(&f, 9.0);
    assert!(
        side < 0.0 && (at[0] - 500.0).abs() < 30.0 && (at[1] - 690.0).abs() < 30.0,
        "{at:?}"
    );
    // It gets up and stands before her, on her ground.
    let (at, side) = hips(&f, 12.9);
    let gap = 1450.0 - at[0];
    assert!(
        side > 0.0 && gap > 60.0 && gap < 180.0 && (at[1] - 650.0).abs() < 6.0,
        "{at:?}"
    );
    // It takes the way there step by step: a foot on the ground stays.
    let mut still = 0;
    for k in 0..240 {
        let t = 1.0 + k as f64 / 80.0;
        let (a, b) = (sole(&f, "near", t), sole(&f, "near", t + 1.0 / 60.0));
        still += (far(a, b) < 0.05) as usize;
        assert!(far(a, b) < 25.0, "at {t}: {a:?} {b:?}");
    }
    assert!((60..200).contains(&still), "{still}");
}

#[test]
fn a_figure_starts_where_a_point_is_and_goes_on_from_there() {
    let more = json!({"yard": {"op": "house", "params": {"at": [300, 820]}},
        "out": {"inputs": ["yard", "house", "chair", "ann", "man"]}});
    let acts = json!([{"do": "walk", "to": [900, 800], "at": 5}]);
    let f = laid(&street(json!("yard.door"), acts, more));
    assert!(far(hips(&f, 0.0).0, [340.0, 590.0]) < 4.0, "{:?}", hips(&f, 0.0));
    assert!(far(hips(&f, 5.3).0, [900.0, 600.0]) < 4.0, "{:?}", hips(&f, 5.3));
}

/// What it goes to moves, or is drawn at another size in a scene of its own.
#[test]
fn a_figure_goes_to_where_things_are_when_it_gets_there() {
    let more = json!({"ann": {"params": {"position": {"keys": [[0, [1100, 850]], [2, [1500, 850]]]}}}});
    let f = laid(&street(
        json!([200, 800]),
        json!([{"do": "run", "to": "ann", "at": 6}]),
        more,
    ));
    let gap = 1450.0 - hips(&f, 6.5).0[0];
    assert!(gap > 60.0 && gap < 180.0, "{gap}");
}

/// Who sits somewhere, and has no place of its own, gets up from there; and
/// that is where others go to it.
#[test]
fn a_seated_figure_is_where_it_sits() {
    let acts = json!([{"do": "sit", "to": "chair"}, {"do": "walk", "to": "house", "at": 11}]);
    let bob =
        json!({"op": "person", "params": {"position": [60, 800]}, "items": [{"do": "walk", "to": "man", "at": 3}]});
    let more = json!({"bob": bob, "out": {"inputs": ["house", "chair", "ann", "man", "bob"]}});
    let f = laid(&street(Json::Null, acts.clone(), more.clone()));
    // It faces away from the back of the chair, its feet on the ground there.
    let (at, side) = hips(&f, 2.0);
    assert!(
        side < 0.0 && (at[0] - 500.0).abs() < 1.0 && (at[1] - 690.0).abs() < 30.0,
        "{at:?}"
    );
    assert!(
        (sole(&f, "near", 2.0)[1] - 800.0).abs() < 1.0,
        "{:?}",
        sole(&f, "near", 2.0)
    );
    // The other stands before its knees.
    let (at, side) = hips_of(&f, "bob", 3.5);
    assert!(side > 0.0 && (200.0..330.0).contains(&at[0]), "{at:?}");
    // It is up, before the chair, as it sets off.
    let walks = (0..120)
        .map(|k| k as f64 / 10.0)
        .find(|t| hips(&f, *t).1 > 0.0)
        .unwrap();
    let (at, _) = hips(&f, walks);
    assert!(
        walks > 5.0 && (380.0..470.0).contains(&at[0]) && (at[1] - 600.0).abs() < 10.0,
        "{at:?}"
    );
    assert!((hips(&f, 11.5).0[0] - 1040.0).abs() < 4.0);
    // (Told that it faces right, it does.)
    let more = json!({"man": {"params": {"flip": false}}});
    let f = laid(&street(Json::Null, acts, more));
    assert!(hips(&f, 2.0).1 > 0.0);
}

/// On a bench it sits right behind where it stands, or as far along it as it
/// says; it lies in the middle.
#[test]
fn a_bench_is_sat_on_where_it_stands() {
    let bench = json!({"op": "bench", "params": {"at": [900, 800]}});
    let more = json!({"bench": bench, "out": {"inputs": ["house", "chair", "ann", "bench", "man"]}});
    let sits = |position: Json, acts: Json| {
        let mut doc = street(position, acts, more.clone());
        let mut bench = doc.components["house"].clone();
        let seat = json!({"seat": {"at": [0, -100], "along": "M-300 -100H300"}, "foot": [0, 0]});
        bench.points = serde_json::from_value(seat).unwrap();
        doc.components.insert("bench".into(), bench);
        let f = laid(&doc);
        hips(&f, 9.0).0[0]
    };
    let sit = |more: Json| {
        let mut a = json!({"do": "sit", "to": "bench.seat"});
        merge(&mut a, more);
        a
    };
    // (Its thighs are 100 px long.)
    let at = sits(json!([1050, 800]), json!([sit(json!({"at": 2}))]));
    assert!((at - 960.0).abs() < 1.0, "{at}");
    let at = sits(json!([1050, 800]), json!([sit(json!({"at": 2, "along": 0.2}))]));
    assert!((at - 720.0).abs() < 1.0, "{at}");
    // It walks to where it is to sit.
    for (along, x) in [(json!({"at": 7}), 900.0), (json!({"at": 7, "along": 0.75}), 1050.0)] {
        let acts = json!([{"do": "walk", "to": "bench", "at": 5}, sit(along)]);
        let at = sits(json!([300, 800]), acts);
        assert!((at - x).abs() < 1.0, "{at}");
    }
    // Nothing says where: in the middle.
    for how in ["sit", "lie"] {
        let at = sits(Json::Null, json!([sit(json!({"do": how}))]));
        assert!((at - 900.0).abs() < 60.0, "{how}: {at}");
    }
}

/// Stuck as a whole while it is to walk, it goes nowhere: that is said.
#[test]
fn a_line_that_keeps_a_walking_figure_is_said() {
    let acts = json!([{"do": "walk", "to": "chair", "at": 5}]);
    let stuck = |more: Json| {
        let mut hold = json!({"what": "man.foot", "to": "house.door"});
        merge(&mut hold, more);
        let holds = json!({"holds": {"op": "snap", "items": [hold]}});
        let found = misses(&street(json!([200, 800]), acts.clone(), holds), Path::new("."));
        found.into_iter().map(|p| p.message).collect::<Vec<String>>()
    };
    let found = stuck(json!({}));
    assert!(
        found
            .iter()
            .any(|m| m.contains("`man.foot` is stuck to `house.door`") && m.contains("`position`")),
        "{found:?}"
    );
    let found = stuck(json!({"until": 1}));
    assert!(!found.iter().any(|m| m.contains("is stuck to")), "{found:?}");
}
