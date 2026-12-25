//! `uf look`: a film checked and seen in one go, and what changed since.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

mod common;

use common::*;
use serde_json::json;

const COLORS: [&str; 3] = ["#c03030", "#30c030", "#3030c0"];

#[test]
fn a_look_shows_every_shot_and_then_what_changed() {
    let s = Scratch::new("look");
    s.film(&shots(&COLORS));
    let said1 = s.run(&["look", "film.json"]);
    assert!(said1.contains("3 shots, 6 s, 640x360 at 60 fps"), "{said1}");
    assert!(
        said1.contains("3 frames") && s.path("film.look.png").exists(),
        "{said1}"
    );
    // Nothing is drawn twice.
    let said2 = s.run(&["look", "film.json"]);
    assert!(said2.contains("(0 drawn, 3 as at the last look)"), "{said2}");
    let said3 = s.run(&["look", "film.json", "--changed"]);
    assert!(said3.contains("Nothing has changed since the last look."), "{said3}");
    // One shot's color.
    let mut colors = COLORS;
    colors[1] = "#ff80ff";
    s.film(&shots(&colors));
    let said4 = s.run(&["look", "film.json", "--changed", "--out", "changed.png"]);
    assert!(said4.contains("s1 looks different"), "{said4}");
    assert!(!said4.contains("s0 looks") && !said4.contains("s2 looks"), "{said4}");
    assert!(s.path("changed.png").exists());
    // It is compared with the look before it from then on.
    let said5 = s.run(&["look", "film.json", "--changed"]);
    assert!(said5.contains("Nothing has changed since the last look."), "{said5}");
}

#[test]
fn a_look_shows_a_shot_and_how_it_moves() {
    let s = Scratch::new("look-shot");
    s.film(&shots(&COLORS));
    let said1 = s.run(&["look", "film.json", "--shot", "s1"]);
    assert!(said1.contains("6 frames"), "{said1}");
    let said2 = s.run(&["look", "film.json", "--shot", "s1", "--motion", "0.5,0.5"]);
    assert!(said2.contains("Moves most between"), "{said2}");
    let o = s.uf(&["look", "film.json", "--shot", "nothing"]).output().unwrap();
    assert!(!o.status.success(), "{}", text(&o));
    assert!(
        text(&o).contains("no shot `nothing` (the shots: s0, s1, s2)"),
        "{}",
        text(&o)
    );
    let said3 = s.run(&[
        "look",
        "film.json",
        "--at",
        "1,5",
        "--part",
        "0,0,200,100",
        "--out",
        "part.png",
    ]);
    assert!(said3.contains("2 frames") && s.path("part.png").exists(), "{said3}");
}

#[test]
fn a_look_says_what_is_wrong() {
    let s = Scratch::new("look-wrong");
    let mut film = shots(&COLORS);
    film["nodes"]["ground1"]["params"]["colour"] = json!("#ffffff");
    s.film(&film);
    let said1 = s.run(&["look", "film.json"]);
    assert!(said1.contains("ground1") && said1.contains("colour"), "{said1}");
}
