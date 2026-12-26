//! Large scenes are drawn in one go where the GPU and its driver can, and layer
//! by layer where they can't, without anybody seeing to it.
#![cfg(unix)]

ultrafast_test_cache::own!();

mod common;

use common::*;
use serde_json::{Value, json};
use std::os::unix::process::CommandExt;
use std::process::Command;

/// Many shapes that move, with motion blur.
fn many() -> Value {
    let mut nodes = json!({"on": {"op": "solid", "params": {"color": "#e8dcc0"}}});
    let mut below = "on".to_string();
    for i in 0..140 {
        let (x, y) = (10 + 23 * i % 300, 8 + 17 * i % 164);
        nodes[format!("dot{i}")] = json!({"op": "path", "params": {"kind": "circle", "radius": 5 + i % 7,
            "center": [0, 0], "color": format!("#{:02x}60{:02x}", 255 - i, 90 + i)}});
        nodes[format!("fly{i}")] = json!({"op": "transform", "inputs": {"source": format!("dot{i}")},
            "params": {"anchor": [0, 0], "position": {"keys": [{"t": 0, "v": [x, y]}, {"t": 1, "v": [x + i % 40, y + 20]}]}}});
        nodes[format!("on{i}")] = json!({"op": "over", "inputs": {"fg": format!("fly{i}"), "bg": below}});
        below = format!("on{i}");
    }
    json!({"version": 1, "output": below, "nodes": nodes, "format": {"width": 320, "height": 180, "fps": 30, "duration": 1,
        "motion_blur": {"samples": 2, "max_samples": 8, "shutter": 0.5}}})
}

/// The film's frame at half a second, and what was said meanwhile.
fn frame(s: &Scratch, name: &str, how: &[(&str, &str)]) -> (Vec<u8>, String) {
    let mut c = s.uf(&["render", "film.json", "--at", "0.5", "--out", name]);
    c.envs(how.iter().copied());
    quietly(&mut c);
    let said = said(c);
    (std::fs::read(s.path(name)).unwrap(), said)
}

/// (What crashes for a test isn't kept as a crash.)
fn quietly(c: &mut Command) {
    // SAFETY: async-signal-safe.
    unsafe {
        c.pre_exec(|| {
            let none = libc::rlimit {
                rlim_cur: 1,
                rlim_max: 1,
            };
            libc::setrlimit(libc::RLIMIT_CORE, &none);
            Ok(())
        });
    }
}

/// What is written down about this GPU.
fn note(s: &Scratch) -> String {
    let dir = std::fs::read_dir(s.path("cache/canvases")).into_iter().flatten();
    let all: Vec<_> = dir
        .flatten()
        .map(|f| std::fs::read_to_string(f.path()).unwrap())
        .collect();
    assert!(all.len() < 2, "{all:?}");
    all.concat()
}

const BY_LAYER: &str = "large scenes are drawn layer by layer";

#[test]
fn a_gpu_is_tried_once() {
    let s = Scratch::new("tried");
    s.film(&many());
    let (one, said) = frame(&s, "one.png", &[]);
    // (A small GPU isn't tried at all.)
    if note(&s).is_empty() {
        return;
    }
    assert_eq!(note(&s), "yes");
    assert!(!said.contains(BY_LAYER), "{said}");
    assert_eq!(frame(&s, "two.png", &[]).0, one);
    // Someone else found it to go wrong.
    let file = std::fs::read_dir(s.path("cache/canvases"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let by_layer = frame(&s, "right.png", &[("ULTRAFAST_CANVAS", "0")]).0;
    for (left, then) in [
        ("no: it does", "no: it does"),
        ("trying", "no: the driver"),
        ("trying 3", "no: a test scene"),
    ] {
        std::fs::write(&file, left).unwrap();
        let (px, said) = frame(&s, "three.png", &[]);
        assert!(said.contains(BY_LAYER), "{left}: {said}");
        assert!(note(&s).starts_with(then), "{left}: {}", note(&s));
        assert_eq!(px, by_layer, "{left}");
    }
    // (One that was ended while it waited says nothing of the GPU.)
    std::fs::write(&file, "trying 1").unwrap();
    assert_eq!(frame(&s, "four.png", &[]).0, one);
    assert_eq!(note(&s), "yes");
}

#[test]
fn a_driver_that_crashes_only_ends_the_program_that_tries_it() {
    let s = Scratch::new("crashes");
    s.film(&many());
    let (px, said) = frame(&s, "one.png", &[("ULTRAFAST_DEBUG_GIVE_UP", "crash")]);
    if note(&s).is_empty() {
        return;
    }
    assert!(said.contains("the GPU's driver crashed over a test scene"), "{said}");
    assert_eq!(frame(&s, "right.png", &[("ULTRAFAST_CANVAS", "0")]).0, px);
    // Nor is it asked again.
    let (again, said) = frame(&s, "two.png", &[]);
    assert!(said.contains(BY_LAYER), "{said}");
    assert_eq!(again, px);
}

#[test]
fn a_command_starts_again_when_the_gpu_gives_up() {
    let s = Scratch::new("gives-up");
    s.film(&many());
    let gives_up = [("ULTRAFAST_DEBUG_GIVE_UP", "1")];
    let (px, said) = frame(&s, "one.png", &gives_up);
    if note(&s).is_empty() {
        return;
    }
    assert!(said.contains("starting again, to draw layer by layer"), "{said}");
    assert_eq!(note(&s), "no: the GPU gave up on them");
    assert_eq!(frame(&s, "right.png", &[("ULTRAFAST_CANVAS", "0")]).0, px);
    if !ffmpeg() {
        return;
    }
    // So does an export, in the midst of it, and each film of several.
    let export: &[&str] = &["export", "film.json", "film.mp4", "--no-audio"];
    for (args, at) in [(export, "9"), (&["warm", "film.json"], "2")] {
        std::fs::remove_dir_all(s.path("cache/canvases")).unwrap();
        let mut c = s.uf(args);
        c.env("ULTRAFAST_DEBUG_GIVE_UP", at);
        let said = common::said(c);
        assert!(!said.contains("error"), "{said}");
        assert_eq!(note(&s), "no: the GPU gave up on them", "{said}");
    }
    assert_eq!(frames(&s.path("film.mp4")).len(), 30);
}

/// Motion blur has nothing to do with it: a draft, which has none, is drawn in one
/// go as its film is, and so is a film that has none itself.
#[test]
fn films_without_motion_blur_are_drawn_in_one_go() {
    let s = Scratch::new("draft");
    s.film(&many());
    frame(&s, "one.png", &[]);
    if note(&s).is_empty() {
        return;
    }
    let export = |quality: &str| {
        let args = ["export", "film.json", "out/", "--quality", quality, "--to", "0.1"];
        let mut c = s.uf(&args);
        c.env("ULTRAFAST_DEBUG_CANVAS", "1");
        said(c)
    };
    let draft = export("draft");
    assert!(draft.contains("canvas g"), "{draft}");
    let mut film = many();
    film["format"].as_object_mut().unwrap().remove("motion_blur");
    s.film(&film);
    let sharp = export("standard");
    assert!(sharp.contains("canvas g"), "{sharp}");
}
