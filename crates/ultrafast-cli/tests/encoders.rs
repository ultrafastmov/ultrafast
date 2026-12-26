//! Exports where programs have the GPU's encoders: a place is waited for, one
//! worker fewer goes on with the film, and where there is none at the end the
//! export says so, and goes on from there the next time.
//!
//! (ULTRAFAST_NVENC_SESSIONS: the encoders this program may have, as if
//! others had the rest.)
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

mod common;

use common::*;
use serde_json::json;
use std::process::Command;

const COLORS: [&str; 4] = ["#c03030", "#30c030", "#3030c0", "#c0c030"];

/// An export that may have `most` encoders, and waits `wait` seconds for one.
fn export(s: &Scratch, out: &str, most: &str, wait: &str, args: &[&str]) -> Command {
    let all: Vec<&str> = ["export", "film.json", out].iter().chain(args).copied().collect();
    let mut c = s.uf(&all);
    c.env("ULTRAFAST_NVENC_SESSIONS", most).env("ULTRAFAST_GPU_WAIT", wait);
    c
}

/// With a film in it, and what it is when nothing is short; None where
/// exports don't go through NVENC.
fn scratch(name: &str) -> Option<Scratch> {
    let s = Scratch::new(name);
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return None;
    }
    s.run(&["export", "film.json", "whole.mp4"]);
    Some(s)
}

#[test]
fn one_encoder_is_enough() {
    let Some(s) = scratch("one-encoder") else { return };
    // One worker's pieces each have the place of the one before.
    let one = said(export(&s, "one.mp4", "1", "1", &["--workers", "1"]));
    assert!(!one.contains("waiting for one"), "{one}");
    same_frames(&s.path("whole.mp4"), &s.path("one.mp4"));
    // The second worker has none: the first makes the film.
    let two = said(export(&s, "two.mp4", "1", "1", &["--workers", "2"]));
    assert!(two.contains("going on with 1 worker"), "{two}");
    assert!(!two.contains("again"), "{two}");
    same_frames(&s.path("whole.mp4"), &s.path("two.mp4"));
}

/// The first encoder's session stays until the others are done, so two
/// workers have three where one starts anew.
#[test]
fn an_encoder_short_takes_longer_and_makes_the_same_film() {
    let Some(s) = scratch("short-encoder") else { return };
    said(export(&s, "two.mp4", "2", "60", &["--workers", "2"]));
    same_frames(&s.path("whole.mp4"), &s.path("two.mp4"));
    said(export(&s, "three.mp4", "3", "60", &["--workers", "3"]));
    same_frames(&s.path("whole.mp4"), &s.path("three.mp4"));
}

/// A film none of which is there yet is encoded in another way, after the
/// wait, and says so.
#[test]
fn a_new_export_without_an_encoder_waits_and_says_so() {
    let Some(s) = scratch("no-encoder") else { return };
    let t = std::time::Instant::now();
    let said1 = said(export(&s, "out.mp4", "0", "3", &["--workers", "2"]));
    assert!(t.elapsed().as_secs_f64() >= 3.0, "{said1}");
    assert!(said1.contains("waiting for one, up to 3 s"), "{said1}");
    assert!(said1.contains("every encoder the GPU allows is in use"), "{said1}");
    assert!(said1.contains("exporting through ffmpeg"), "{said1}");
    assert_eq!(frames(&s.path("out.mp4")).len(), 480);
    // Not at all, where it is told so.
    let t = std::time::Instant::now();
    let said2 = said(export(&s, "now.mp4", "0", "0", &["--to", "0.5"]));
    assert!(said2.contains("exporting through ffmpeg"), "{said2}");
    assert!(!said2.contains("waiting for one"), "{said2}");
    assert!(t.elapsed().as_secs_f64() < 20.0);
}

/// Where the film's other parts are NVENC's, the wait ends in an error that
/// says what is missing and what to do, and the film that is there is as it
/// was.
#[test]
fn a_film_that_is_mended_without_an_encoder_is_a_clear_error() {
    let Some(s) = scratch("mend-no-encoder") else { return };
    s.run(&["export", "film.json", "film.mp4"]);
    let before = std::fs::read(s.path("film.mp4")).unwrap();
    let mut colors = COLORS;
    colors[2] = "#ff80ff";
    s.film(&shots(&colors));
    for workers in ["1", "2"] {
        let t = std::time::Instant::now();
        let o = export(&s, "film.mp4", "0", "2", &["--workers", workers])
            .output()
            .unwrap();
        let said = text(&o);
        assert_eq!(o.status.code(), Some(1), "{said}");
        assert!(t.elapsed().as_secs_f64() >= 2.0, "{said}");
        assert!(said.contains("waiting for one, up to 2 s"), "{said}");
        for why in [
            "has no encoder for this one, and none came free in 2 s",
            "every encoder the GPU allows is in use (all programs together), NVENC error 21",
        ] {
            assert!(said.contains(why), "{said}");
        }
        assert!(said.contains("Run the same command again"), "{said}");
        assert!(!said.contains("panicked"), "{said}");
        assert_eq!(before, std::fs::read(s.path("film.mp4")).unwrap(), "the film there");
        assert!(!s.path("film.partial.mp4").exists());
    }
    // With an encoder: the one shot, and the film it would be.
    let said1 = s.run(&["export", "film.json", "film.mp4"]);
    assert!(said1.contains("360 of 480 frames are there already"), "{said1}");
    s.run(&["export", "film.json", "fresh.mp4", "--fresh"]);
    same_frames(&s.path("film.mp4"), &s.path("fresh.mp4"));
}

/// Films of any small size are encoded, by the GPU's encoder: in three strips an
/// HEVC frame of 193 to 256 rows ended the program.
#[test]
fn small_films_are_encoded() {
    let s = Scratch::new("small-films");
    let small = |w: u32, h: u32| {
        let mut film = shots(&COLORS[..1]);
        film["format"] = json!({"width": w, "height": h, "fps": 30, "duration": 1});
        s.film(&film);
    };
    small(640, 360);
    if !nvenc(&s) {
        return;
    }
    for (w, h) in [(300, 250), (640, 256), (320, 194), (160, 192), (640, 258), (970, 90)] {
        small(w, h);
        for codec in ["hevc", "h264"] {
            let out = format!("{w}x{h}-{codec}.mp4");
            let said = s.run(&["export", "film.json", &out, "--codec", codec]);
            assert!(said.contains(" 0 readbacks"), "{out}: {said}");
            assert_eq!(frames(&s.path(&out)).len(), 30, "{out}");
        }
    }
}
