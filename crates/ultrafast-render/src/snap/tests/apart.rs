//! What is stuck to a figure and seen as something else than a part of it: a
//! shape the film cuts by, a light. That stays where the film has it, and the
//! figure doesn't draw it. What the film fades or colors by itself goes there so.

use super::held::{order, parts, stage};
use super::*;

/// Whether the node `top` draws the picture `id` at `t`.
fn draws(flat: &Flat, top: &str, id: &str, t: f64) -> bool {
    let doc = &flat.doc;
    let chain = flat.chains.get(top).map_or(&[][..], |c| c);
    let there = |n: &Node| match (n.op.as_str(), ultrafast_graph::resolve_chain_at(chain, t, t)) {
        ("transform", Some(at)) => {
            let m = crate::ops::transform_affine(n, &doc.format, at);
            let (from, to) = (m.apply(0.0, 0.0), m.apply(10.0, 0.0));
            (to.0 - from.0).hypot(to.1 - from.1) > 1e-6
        }
        _ => true,
    };
    let node = doc.nodes.get(top).filter(|n| there(n));
    top == id || node.is_some_and(|n| n.inputs.values().any(|s| draws(flat, s, id, t)))
}

/// Whether the figure `man` draws the picture `id` among its own at `t`.
fn has(flat: &Flat, man: &str, id: &str, t: f64) -> bool {
    draws(flat, &format!("{man}/figure/__figure"), id, t)
}

/// A man, a hat that a line has on his head from 1 to 5 s, a wall, and the
/// film's `more`.
fn hatted(more: Json) -> Json {
    with(
        json!({
            "hat": {"op": "hat"}, "wall": art(),
            "man": {"op": "person", "params": {"position": [700, 900]}},
            "list": snap(json!([{"what": "hat.head", "to": "man.head", "from": 1, "until": 5}])),
        }),
        more,
    )
}

/// The same with a cup, that he has in his hand then.
fn served(more: Json) -> Json {
    with(
        json!({
            "wall": art(),
            "cup": {"op": "transform", "inputs": {"source": "mug"}, "params": {"anchor": [0, 0], "position": [760, 700]}},
            "mug": {"op": "cup"},
            "man": {"op": "person", "params": {"position": [700, 900]}, "items": [
                {"do": "hold", "what": "cup", "at": 1, "until": 5}]},
        }),
        more,
    )
}

fn on(op: &str, source: &str, params: Json) -> Json {
    json!({"op": op, "inputs": {"source": source}, "params": params})
}

fn layers(all: &[&str]) -> Json {
    json!({"op": "over", "inputs": all})
}

fn cut(source: &str, matte: &str) -> Json {
    json!({"op": "mask", "inputs": {"source": source, "matte": matte}})
}

/// What each of these films does with a hat, and whether that is worn. One that
/// says how it is goes by who wears it, and is faded and tinted there as it is by
/// itself. A shape that is just stuck there (a ring round a head) goes there only
/// where it looks the same.
#[test]
fn what_a_film_cuts_blends_or_softens_by_itself_is_not_worn() {
    let over_him = layers(&["man", "it"]);
    let it = |op: &str, params: Json| json!({"it": on(op, "hat", params), "out": over_him});
    let him = |it: Json| json!({"it": it, "out": layers(&["it", "hat"])});
    let both = |op: &str, params: Json| json!({"in": layers(&["man", "hat"]), "out": on(op, "in", params)});
    let laid_over =
        |op: &str, params: Json| json!({"out": {"op": op, "inputs": {"bg": "man", "fg": "hat"}, "params": params}});
    let shown =
        |from: f64, to: f64| json!({"out": with(layers(&["man", "hat"]), json!({"timing": {"in": from, "out": to}}))});
    let faded = |keys: Json| it("opacity", json!({"opacity": {"keys": keys}}));
    let (red, soft, faint) = (
        json!({"color": "#ff0000"}),
        json!({"radius": 9}),
        json!({"opacity": 0.4}),
    );
    let hole = with(cut("wall", "hat"), json!({"params": {"mode": "alpha_inverted"}}));
    let evening = json!({"haze": "#aabbcc", "aperture": 9, "zoom": {"keys": [[0, 1], [6, 2]]}});
    let away = json!({"id": "far", "source": "man", "parallax": 0.6});
    for (why, more, worn, the_same) in [
        ("over him", json!({"out": layers(&["man", "hat"])}), true, true),
        ("under him", json!({"out": layers(&["hat", "man"])}), true, true),
        // Something is cut out by it, or it by something.
        ("cuts", json!({"it": cut("wall", "hat"), "out": over_him}), false, false),
        ("cuts him", json!({"out": cut("man", "hat")}), false, false),
        ("is a hole", json!({"it": hole, "out": over_him}), false, false),
        (
            "is cut",
            json!({"it": cut("hat", "wall"), "out": over_him}),
            false,
            false,
        ),
        ("he is cut", him(cut("man", "wall")), false, false),
        (
            "both are cut",
            json!({"in": layers(&["man", "hat"]), "out": cut("in", "wall")}),
            true,
            true,
        ),
        // It is blended, softened, tinted or lit by itself.
        ("screens", laid_over("blend", json!({"mode": "screen"})), false, false),
        ("as usual", laid_over("blend", json!({"mode": "normal"})), true, true),
        ("soft", it("blur", soft.clone()), false, false),
        ("he is soft", him(on("blur", "man", soft.clone())), false, false),
        ("both are soft", both("blur", soft), true, true),
        ("red", it("tint", red.clone()), true, false),
        ("he is red", him(on("tint", "man", red.clone())), false, false),
        ("both are red", both("tint", red), true, true),
        ("lit", it("toon", json!({})), true, false),
        // (A light on him alone may well mean all he has.)
        ("he is lit", him(on("toon", "man", json!({}))), true, true),
        ("both are lit", both("toon", json!({})), true, true),
        // It isn't there as much as he is.
        ("faint", it("opacity", faint.clone()), true, false),
        ("laid on faint", laid_over("over", faint.clone()), false, false),
        ("he is faint", him(on("opacity", "man", faint.clone())), true, false),
        ("both are faint", both("opacity", faint), true, true),
        ("fades in", faded(json!([[1, 0], [3, 1]])), true, false),
        ("has faded in", faded(json!([[0, 0], [1, 1]])), true, true),
        ("comes later", json!(shown(2.0, 6.0)), false, false),
        ("goes sooner", json!(shown(0.0, 4.0)), false, false),
        ("is there by then", json!(shown(1.0, 5.0)), true, true),
        // His shadow is drawn of him as well, before him.
        (
            "his shadow",
            json!({"dark": cut("wall", "man"), "out": layers(&["dark", "hat", "man"])}),
            true,
            true,
        ),
        (
            "his shadow alone",
            json!({"dark": cut("wall", "man"), "out": layers(&["dark", "hat"])}),
            false,
            false,
        ),
        // Each has the air and the softness of the layer it is on.
        (
            "nearer",
            json!({"world": {"op": "scene2d", "items": [away, {"id": "near", "source": "hat"}]},
                "out": {"op": "camera2d", "inputs": {"scene": "world"}, "params": evening}}),
            true,
            true,
        ),
    ] {
        let ring =
            json!({"hat": art(), "list": snap(json!([{"what": "hat", "to": "man.head", "from": 1, "until": 5}]))});
        for (nodes, its, point, there) in [
            (more.clone(), "hat/c", [0.0, 12.0], worn),
            (with(ring, more), "hat", [0.0, 0.0], the_same),
        ] {
            let flat = laid(&stage(hatted(nodes)));
            for t in [0.5, 1.0, 3.0, 4.9, 5.5] {
                let there = there && (1.0..5.0).contains(&t);
                assert_eq!(has(&flat, "man", its, t), there, "{its} {why}, at {t}");
                // In one place at a time.
                assert_eq!(draws(&flat, "hat/__held", its, t), !there, "{its} {why}, at {t}");
            }
            // Either way it is where his head is.
            let head = lands(&flat, "man/skull", [0.0, -280.0], 3.0);
            let own = lands_by(&flat, its, if there { "man/figure" } else { "hat/__held" }, point, 3.0);
            assert!(
                why == "nearer" || far(own, head) < 1e-6,
                "{its} {why}: {own:?} {head:?}"
            );
        }
    }
}

/// What a hand has by its grip goes by who has it: it is in his light and is
/// seen as he is. A film can still hold it back: what fades or colors it alone goes
/// along.
#[test]
fn what_a_hand_holds_is_seen_as_who_has_it() {
    let over_him = layers(&["man", "it"]);
    let him = |it: Json| json!({"it": it, "out": layers(&["it", "cup"])});
    let faded = |keys: Json| on("opacity", "cup", json!({"opacity": {"keys": keys}}));
    let shown = |timing: Json| json!({"man": with(served(json!({}))["man"].clone(), json!({"timing": timing})), "out": layers(&["man", "cup"])});
    let half = json!({"op": "mix", "inputs": {"a": "wall", "b": "man"}, "params": {"t": 0.5}});
    for (why, more, held) in [
        ("over him", json!({"out": layers(&["man", "cup"])}), true),
        ("he comes", shown(json!({"in": 0.7})), true),
        ("he goes", shown(json!({"out": 4.2})), true),
        ("he turns into a wall", him(half), false),
        (
            "lit",
            json!({"it": on("toon", "cup", json!({})), "out": over_him}),
            true,
        ),
        ("he is lit", him(on("toon", "man", json!({}))), true),
        (
            "he is half there",
            him(on("opacity", "man", json!({"opacity": 0.4}))),
            true,
        ),
        (
            "tinted",
            json!({"it": on("tint", "cup", json!({"color": "#ff0000"})), "out": over_him}),
            true,
        ),
        ("cuts", json!({"it": cut("wall", "cup"), "out": over_him}), false),
        (
            "half there",
            json!({"it": on("opacity", "cup", json!({"opacity": 0.4})), "out": over_him}),
            true,
        ),
        (
            "comes later",
            json!({"it": faded(json!([[0, 0, "hold"], [2, 1]])), "out": over_him}),
            true,
        ),
        (
            "is there by then",
            json!({"it": faded(json!([[0, 0, "hold"], [1, 1]])), "out": over_him}),
            true,
        ),
        // (Both of them on their own: his fade is his, and all that he has.)
        (
            "both are half there",
            json!({"it": on("opacity", "cup", json!({"opacity": 0.4})), "who": on("opacity", "man", json!({"opacity": 0.4})),
                "out": layers(&["who", "it"])}),
            true,
        ),
        (
            "one more than the other",
            json!({"it": on("opacity", "cup", json!({"opacity": 0.4})), "who": on("opacity", "man", json!({"opacity": 0.8})),
                "out": layers(&["who", "it"])}),
            false,
        ),
    ] {
        let flat = laid(&stage(served(more)));
        for t in [0.5, 1.0, 3.0, 5.5] {
            let held = held && (1.0..5.0).contains(&t);
            assert_eq!(has(&flat, "man", "mug/c", t), held, "{why}, at {t}");
            assert_eq!(draws(&flat, "cup/__held", "mug/c", t), !held, "{why}, at {t}");
        }
    }
}

/// A room is given things and people for places of its own, and does what it
/// does with those: what somebody there takes comes along to where he is.
#[test]
fn what_is_taken_in_a_room_leaves_its_place_there() {
    // A tank with glass in front, a shelf cut by its edge, a crowd at the door.
    let mut parts = parts();
    let sides = |night: &str, day: &str| json!({"op": "over", "inputs": {"bg": night, "fg": day}, "params": {"opacity": {"expr": "1 - $dark"}}});
    parts["room"] = json!({
        "output": "all", "inputs": ["on_shelf", "in_window", "on_swing", "cast", "at_door"],
        "optional": ["on_shelf", "in_window", "on_swing", "cast", "at_door"],
        "params": {"dark": 0, "swing": 0},
        "nodes": {
            "w": art(), "edge": art(), "shade": art(),
            "shelf": cut("$on_shelf", "edge"),
            "swing": on("opacity", "$on_swing", json!({"opacity": "$swing"})),
            "door": cut("$at_door", "edge"),
            // (By day through one, by night through the other.)
            "pane": on("levels", "$in_window", json!({"brightness": -0.3})),
            "window": sides("pane", "$in_window"),
            "crew": {"op": "composite", "inputs": {"bg": "$cast", "fg": "shade"}, "params": {"operator": "multiply"}},
            "all": layers(&["w", "window", "swing", "shelf", "door", "crew"]),
        },
    });
    let given = |place: &str, people: &str, dark: Json, more: Json| {
        let room = json!({"op": "room", "inputs": {place: "cup", people: "man"}, "params": {"dark": dark}});
        let nodes = served(with(json!({"out": room}), more));
        laid(&film(nodes, parts.clone()))
    };
    let falls = json!({"keys": [[1, 0], [4, 1]]});
    for place in ["on_shelf", "on_swing", "in_window"] {
        for people in ["cast", "at_door"] {
            for dark in [json!(0), json!(1), falls.clone()] {
                let flat = given(place, people, dark.clone(), json!({}));
                for t in [0.5, 1.0, 3.0, 5.5] {
                    let held = (1.0..5.0).contains(&t);
                    let why = format!("{place} to {people}, {dark}, at {t}");
                    assert_eq!(has(&flat, "man", "mug/c", t), held, "{why}");
                    assert_eq!(draws(&flat, "cup/__held", "mug/c", t), !held, "{why}");
                }
                // (While he only just doesn't have it, too, when it looks the same
                // in its place there.)
                for (t, day) in [(0.95, dark != json!(1)), (5.1, dark == json!(0))] {
                    let there = place == "in_window" && people == "cast" && day;
                    let why = format!("{place} to {people}, {dark}, at {t}");
                    assert_eq!(has(&flat, "man", "mug/c", t), there, "{why}");
                }
            }
        }
    }
    // One that is only laid on him is where the film gives it to the room.
    let worn = json!({
        "man": {"op": "person", "params": {"position": [700, 900]}},
        "list": snap(json!([{"what": "cup.foot", "to": "man.head", "from": 1, "until": 5}])),
    });
    let flat = given("on_shelf", "cast", json!(0), worn);
    assert!(!has(&flat, "man", "mug/c", 3.0) && draws(&flat, "out/shelf", "mug/c", 3.0));
}

/// A thing that is seen and cut by as well is had by the figure, and the shape
/// it cuts is there all the while.
#[test]
fn what_is_worn_and_cuts_does_both() {
    let doc = stage(hatted(json!({
        "dark": cut("wall", "hat"), "faint": on("opacity", "hat", json!({"opacity": 0.2})),
        "throws": on("drop_shadow", "hat", json!({"offset": [20, 20]})),
        "out": layers(&["throws", "dark", "faint", "man", "hat"]),
    })));
    let flat = laid(&doc);
    for t in [0.5, 1.0, 3.0, 5.5] {
        assert_eq!(has(&flat, "man", "hat/c", t), (1.0..5.0).contains(&t), "at {t}");
        assert!(
            draws(&flat, "dark", "hat/c", t) && draws(&flat, "faint", "hat/c", t),
            "at {t}"
        );
        // (It stays where the line left it.)
        let own = if has(&flat, "man", "hat/c", t) {
            "man/figure"
        } else {
            "out"
        };
        for by in ["hat/__held/__apart0", own] {
            let hat = lands_by(&flat, "hat/c", by, [0.0, 12.0], t);
            let head = lands(&flat, "man/skull", [0.0, -280.0], t);
            assert_eq!(far(hat, head) < 1e-6, t >= 1.0, "{by} at {t}");
        }
    }
    // (One more picture of it for all of them.)
    assert!(!flat.doc.nodes.contains_key("hat/__held/__apart1"));
}

/// What fades and colors a thing and nothing else goes with it into a hand, in its
/// order; a light on it doesn't, nor what something else sees too.
#[test]
fn what_is_faded_by_itself_is_so_in_a_hand() {
    let looks = json!({
        "lit": on("toon", "cup", json!({})),
        "pale": on("adjust", "lit", json!({"saturation": 0.4})),
        "far": on("transform", "pale", json!({"anchor": [0, 0], "position": [30, -20], "scale": 1.1})),
        "goes": on("opacity", "far", json!({"opacity": {"keys": [[4, 1], [5.2, 0]]}})),
        "out": layers(&["man", "goes"]),
    });
    let flat = laid(&stage(served(looks.clone())));
    let slot = "man/figure/__slot7";
    let (mut at, mut ops) = (slot.to_string(), Vec::new());
    while let Some(n) = flat.doc.nodes.get(&at).filter(|n| n.op != "path") {
        ops.push(n.op.as_str());
        at = n.inputs["source"].clone();
    }
    assert_eq!(ops, ["opacity", "adjust", "transform", "transform"]);
    for (own, film) in [("", "goes"), ("/__look1", "pale")] {
        let params = |id: &str| format!("{:?}", flat.doc.nodes[id].params);
        assert_eq!(params(&format!("{slot}{own}")), params(film));
    }
    for t in [0.5, 1.0, 3.0, 4.5, 5.1, 5.5] {
        let held = (1.0..5.2).contains(&t);
        assert_eq!(has(&flat, "man", "mug/c", t), held, "at {t}");
        assert_eq!(draws(&flat, "goes", "mug/c", t), !held, "at {t}");
        if (1.0..5.0).contains(&t) {
            let grip = lands_by(&flat, "mug/c", slot, [0.0, -8.0], t);
            assert!(far(grip, lands(&flat, "man/hand", [40.0, -190.0], t)) < 1e-6, "at {t}");
        }
    }
    // What it is once it is faded cuts a hole in the wall: it stays.
    let more = json!({"hole": cut("wall", "goes"), "out": layers(&["hole", "man", "goes"])});
    let flat = laid(&stage(served(with(looks, more))));
    assert!(!has(&flat, "man", "mug/c", 3.0) && draws(&flat, "hole", "mug/c", 3.0));
}

/// One cup in two shots, in another's hand in each: every shot has it in the
/// hand of who is in that, and on the table of the other's while nobody has it.
#[test]
fn one_thing_in_two_shots_is_in_the_hand_of_each() {
    let drinks = |x: f64, from: f64, until: f64| {
        json!({"op": "person", "params": {"position": [x, 900]}, "items": [
            {"do": "hold", "what": "cup", "at": from, "until": until}]})
    };
    let doc = stage(json!({
        "cup": {"op": "transform", "inputs": {"source": "mug"}, "params": {"anchor": [0, 0], "position": [760, 700]}},
        "mug": {"op": "cup"}, "wall": art(),
        "ann": drinks(700.0, 0.0, 2.0), "bob": drinks(900.0, 3.5, 5.0),
        "one": layers(&["wall", "ann", "cup"]), "two": layers(&["wall", "bob", "cup"]),
        "out": {"op": "over", "inputs": {"bg": "one", "fg": "two"}, "timing": {"in": 3}},
    }));
    let flat = laid(&doc);
    for (t, who) in [(1.0, "ann"), (2.5, ""), (3.2, ""), (4.0, "bob"), (5.5, "")] {
        for (man, shot) in [("ann", "one"), ("bob", "two")] {
            if (t < 3.0) != (man == "ann") {
                continue;
            }
            assert_eq!(has(&flat, man, "mug/c", t), man == who, "{man} at {t}");
            // Seen once: by the figure or beside it.
            let mut at = shot.to_string();
            let mut times = 0;
            while let Some(n) = flat.doc.nodes.get(&at).filter(|n| n.op == "over") {
                times += draws(&flat, &n.inputs["fg"], "mug/c", t) as usize;
                at = n.inputs["bg"].clone();
            }
            assert_eq!(times, 1, "{shot} at {t}");
        }
    }
}

/// A figure and a thing that never move are drawn once too, and what stands
/// between them stays there.
#[test]
fn what_is_still_is_drawn_once() {
    let still = json!({"list": snap(json!([{"what": "hat.head", "to": "man.head"}]))});
    let seen = with(still.clone(), json!({"out": layers(&["man", "hat"])}));
    let flat = laid(&stage(hatted(seen)));
    assert!(has(&flat, "man", "hat/c", 3.0) && !draws(&flat, "hat/__held", "hat/c", 3.0));
    assert!(order(&flat, "man/figure/__figure", "man/skull", "hat/c").is_lt());
    let cuts = with(still, json!({"out": cut("man", "hat")}));
    let flat = laid(&stage(hatted(cuts)));
    assert!(!has(&flat, "man", "hat/c", 3.0) && draws(&flat, "hat/__held", "hat/c", 3.0));
}

/// In the hand he has behind his body a thing is behind that. One that the film
/// shows by itself, over him, is not, and that is said.
#[test]
fn a_thing_apart_from_the_hand_behind_him_is_said() {
    let held = |more: Json| {
        let list = snap(json!([{"what": "cup.grip", "to": "man.grip_far"}]));
        let man = json!({"op": "person", "params": {"position": [700, 900]}});
        said(served(with(json!({"man": man, "list": list}), more)), parts())
    };
    let seen = held(json!({"out": layers(&["man", "cup"])}));
    assert_eq!(seen, Vec::<String>::new());
    let soft = on("blur", "cup", json!({"radius": 9}));
    let found = held(json!({"it": soft, "out": layers(&["man", "it"])}));
    one(
        &found,
        &["which `man` draws behind its body, but it is drawn over `man`"],
    );
}

/// Somebody whom nothing shows has nothing on.
#[test]
fn what_is_stuck_to_somebody_unseen_is_seen_itself() {
    let (flat, said) = lay(&stage(hatted(json!({"out": layers(&["wall", "hat"])}))));
    one(&said, &["`man` is not in the picture"]);
    for t in [0.5, 3.0, 5.5] {
        assert!(draws(&flat, "out", "hat/c", t), "at {t}");
    }
}
