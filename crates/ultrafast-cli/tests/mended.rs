//! A film that is mended is the film rendered whole, to the last bit of its
//! picture, and so is one by several workers.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

mod common;

use common::*;
use serde_json::json;
use std::process::Stdio;
use std::time::{Duration, Instant};

const COLORS: [&str; 4] = ["#c03030", "#30c030", "#3030c0", "#c0c030"];

/// Every way of making a film makes the same one.
fn the_same(name: &str, more: &[&str]) {
    let s = Scratch::new(name);
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return;
    }
    let export = |out: &str, args: &[&str]| {
        let all: Vec<&str> = ["export", "film.json", out]
            .iter()
            .chain(args)
            .chain(more)
            .copied()
            .collect();
        s.uf(&all)
    };
    said(export("one.mp4", &[]));
    said(export("two.mp4", &["--workers", "2"]));
    said(export("three.mp4", &["--workers", "3"]));
    let one = s.path("one.mp4");
    same_frames(&one, &s.path("two.mp4"));
    same_frames(&one, &s.path("three.mp4"));
    // One that was killed, and went on.
    let mut child = export("stopped.mp4", &[])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    let held = || {
        let files = std::fs::read_dir(s.path("stopped.parts"))
            .into_iter()
            .flatten()
            .flatten();
        files
            .filter(|f| f.file_name().to_string_lossy().ends_with(".ts"))
            .count()
    };
    while held() < 2 && t0.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = child.kill();
    child.wait().unwrap();
    said(export("stopped.mp4", &[]));
    // The frames it had are kept, so the piece it stopped in (a shot) is
    // encoded in two: no frame of another is different.
    let other = different(&one, &s.path("stopped.mp4"));
    let shot = |f: &usize| f / 120;
    assert_eq!(other.first().map(shot), other.last().map(shot), "{other:?}");
    // And mended it is the film rendered whole again.
    let mut colors = COLORS;
    colors[3] = "#102030";
    s.film(&shots(&colors));
    let said1 = said(export("stopped.mp4", &[]));
    assert!(reused(&said1) >= 120, "{said1}");
    said(export("whole.mp4", &[]));
    same_frames(&s.path("stopped.mp4"), &s.path("whole.mp4"));
}

#[test]
fn every_way_of_making_a_film_makes_the_same() {
    the_same("same-h264", &[]);
}

#[test]
fn every_way_of_making_an_hevc_film_makes_the_same() {
    the_same("same-hevc", &["--codec", "hevc", "--quality", "high"]);
}

/// How many frames an export took from earlier ones.
fn reused(said: &str) -> u64 {
    said.lines()
        .find_map(|l| l.trim().strip_suffix(" of them kept from earlier"))
        .map_or(0, |n| n.parse().unwrap())
}

#[test]
fn a_mended_film_is_the_film_rendered_whole() {
    let s = Scratch::new("mended");
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return;
    }
    let export = ["export", "film.json", "film.mp4"];
    assert_eq!(reused(&s.run(&export)), 0);
    std::fs::copy(s.path("film.mp4"), s.path("first.mp4")).unwrap();
    // Only the film is there: no second copy of its frames.
    assert!(!s.path("film.parts").exists());
    // One shot's color: that shot alone.
    let mut colors = COLORS;
    colors[2] = "#ff80ff";
    s.film(&shots(&colors));
    let said1 = s.run(&export);
    assert_eq!(reused(&said1), 360, "{said1}");
    assert!(said1.contains("rendering s2 (0:04.00 to 0:06.00)"), "{said1}");
    s.run(&["export", "film.json", "whole.mp4"]);
    same_frames(&s.path("film.mp4"), &s.path("whole.mp4"));
    // Again, by two workers, and mended twice in different places.
    colors[0] = "#203040";
    colors[3] = "#102030";
    s.film(&shots(&colors));
    let said2 = s.run(&["export", "film.json", "film.mp4", "--workers", "2"]);
    assert_eq!(reused(&said2), 240, "{said2}");
    s.run(&["export", "film.json", "whole.mp4", "--fresh"]);
    same_frames(&s.path("film.mp4"), &s.path("whole.mp4"));
    // Back to what it was: the film it was.
    s.film(&shots(&COLORS));
    s.run(&export);
    same_frames(&s.path("film.mp4"), &s.path("first.mp4"));
    // Nothing changed: nothing is rendered.
    let said3 = s.run(&export);
    assert_eq!(reused(&said3), 480, "{said3}");
    same_frames(&s.path("film.mp4"), &s.path("first.mp4"));
    // Other settings, or a film that isn't the one it wrote: all of it.
    let said4 = s.run(&["export", "film.json", "film.mp4", "--crf", "24"]);
    assert_eq!(reused(&said4), 0, "{said4}");
    std::fs::copy(s.path("first.mp4"), s.path("film.mp4")).unwrap();
    let said5 = s.run(&export);
    assert_eq!(reused(&said5), 0, "{said5}");
    let said6 = s.run(&["export", "film.json", "film.mp4", "--fresh"]);
    assert_eq!(reused(&said6), 0, "{said6}");
}

/// A shot on its own is encoded as inside the film, whatever came before it.
///
/// The rate control of a session that was only reset kept something of the
/// shots before: these colors, of some films, then showed it a second into a
/// shot.
#[test]
fn a_shot_is_encoded_as_if_alone() {
    let s = Scratch::new("alone");
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return;
    }
    let films = [
        COLORS,
        ["#6deceb", "#1332a1", "#2c0146", "#de06ce"],
        ["#d95a94", "#1e43bb", "#3f62f8", "#724c60"],
        ["#1fac61", "#cb19b4", "#1963c5", "#7131a3"],
        ["#17d9af", "#442f7d", "#9447ab", "#d69964"],
    ];
    for colors in films {
        s.film(&shots(&colors));
        s.run(&[
            "export",
            "film.json",
            "whole.mp4",
            "--fresh",
            "--no-audio",
            "--workers",
            "1",
        ]);
        let whole = frames(&s.path("whole.mp4"));
        for (i, from) in ["0", "2", "4", "6"].iter().enumerate() {
            let to = (2 * i + 2).to_string();
            s.run(&[
                "export",
                "film.json",
                "shot.mp4",
                "--fresh",
                "--no-audio",
                "--workers",
                "1",
                "--from",
                from,
                "--to",
                &to,
            ]);
            let shot = frames(&s.path("shot.mp4"));
            assert_eq!(shot.len(), 120, "{colors:?}: shot {i}");
            let other: Vec<usize> = (0..120).filter(|f| shot[*f] != whole[120 * i + f]).collect();
            assert!(
                other.is_empty(),
                "{colors:?}: shot {i} differs in {} frames: {other:?}",
                other.len()
            );
        }
    }
}

/// A shot that gets longer moves those after it, and the others stay.
#[test]
fn a_cut_that_moves_is_mended() {
    let s = Scratch::new("moved");
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return;
    }
    let export = ["export", "film.json", "film.mp4"];
    s.run(&export);
    let mut film = shots(&COLORS);
    film["nodes"]["film"]["items"][2]["start"] = json!(4.5);
    s.film(&film);
    let said1 = s.run(&export);
    let n = reused(&said1);
    assert!((120..=240).contains(&n), "{said1}");
    s.run(&["export", "film.json", "whole.mp4"]);
    same_frames(&s.path("film.mp4"), &s.path("whole.mp4"));
}

/// Frames that look the same, in pieces that start elsewhere now, are not
/// taken over: the film rendered whole has none that start there.
#[test]
fn pieces_that_start_elsewhere_are_made_anew() {
    let s = Scratch::new("elsewhere");
    let mut film = shots(&["#c03030", "#30c030"]);
    film["format"]["duration"] = json!(14);
    film["nodes"]["shot1"] = film["nodes"]["ground1"].clone();
    s.film(&film);
    if !nvenc(&s) {
        return;
    }
    let export = ["export", "film.json", "film.mp4"];
    s.run(&export);
    film["nodes"]["film"]["items"][1]["start"] = json!(1.5);
    s.film(&film);
    s.run(&export);
    s.run(&["export", "film.json", "whole.mp4"]);
    same_frames(&s.path("film.mp4"), &s.path("whole.mp4"));
}

/// Where NVENC may not encode, what it made before is not used, and no frame
/// is missing.
#[test]
fn another_encoder_makes_the_whole_film() {
    let s = Scratch::new("another-encoder");
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return;
    }
    s.run(&["export", "film.json", "film.mp4"]);
    let mut colors = COLORS;
    colors[1] = "#ff80ff";
    s.film(&shots(&colors));
    let mut c = s.uf(&["export", "film.json", "film.mp4"]);
    c.env("ULTRAFAST_NVENC", "0");
    let said1 = said(c);
    assert_eq!(reused(&said1), 0, "{said1}");
    assert_eq!(frames(&s.path("film.mp4")).len(), 480);
}

/// Another engine draws frames of its own: those of the one before it are
/// not used, not even where the film is the same.
#[test]
fn another_engine_makes_the_whole_film() {
    let s = Scratch::new("another-engine");
    s.film(&shots(&COLORS));
    if !nvenc(&s) {
        return;
    }
    s.run(&["export", "film.json", "film.mp4"]);
    // The same program as another file, as a newer one is.
    let other = s.path("newer-engine");
    std::fs::copy(env!("CARGO_BIN_EXE_ultrafast"), &other).unwrap();
    let export = ["export", "film.json", "film.mp4"];
    let said1 = said(s.uf_of(&other, &export));
    assert_eq!(reused(&said1), 0, "{said1}");
    assert_eq!(frames(&s.path("film.mp4")).len(), 480);
    // What it made itself it uses, and the one before it doesn't.
    let said2 = said(s.uf_of(&other, &export));
    assert_eq!(reused(&said2), 480, "{said2}");
    let said3 = s.run(&export);
    assert_eq!(reused(&said3), 0, "{said3}");
}

/// Sound alone changes: the picture stays as it is.
#[test]
fn a_change_of_the_sound_renders_nothing() {
    let s = Scratch::new("sound");
    let mut film = shots(&COLORS);
    film["nodes"]["tone"] = json!({"op": "audio", "params": {"src": "a.wav"}});
    s.film(&film);
    for (file, hz) in [("a.wav", 440), ("b.wav", 880)] {
        let made = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                &format!("sine=frequency={hz}:duration=8"),
            ])
            .arg(s.path(file))
            .status();
        if !made.is_ok_and(|m| m.success()) {
            return;
        }
    }
    if !nvenc(&s) {
        return;
    }
    let export = ["export", "film.json", "film.mp4"];
    s.run(&export);
    std::fs::copy(s.path("film.mp4"), s.path("first.mp4")).unwrap();
    film["nodes"]["tone"]["params"]["src"] = json!("b.wav");
    s.film(&film);
    let said1 = s.run(&export);
    assert_eq!(reused(&said1), 480, "{said1}");
    assert!(said1.contains("there is nothing to render"), "{said1}");
    same_frames(&s.path("film.mp4"), &s.path("first.mp4"));
    let sound = |name: &str| {
        let o = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(s.path(name))
            .args(["-map", "0:a", "-f", "md5", "-"])
            .output()
            .unwrap();
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    assert_ne!(sound("film.mp4"), sound("first.mp4"));
}

/// `uf preview`: small, whole, and only what changed again.
#[test]
fn a_preview_is_small_and_quick_to_mend() {
    let s = Scratch::new("preview");
    let mut film = shots(&COLORS);
    film["format"]["width"] = json!(1280);
    film["format"]["height"] = json!(720);
    s.film(&film);
    if !nvenc(&s) {
        return;
    }
    let said1 = s.run(&["preview", "film.json"]);
    assert!(said1.contains("(960x540 @ 30 fps"), "{said1}");
    assert_eq!(frames(&s.path("film.preview.mp4")).len(), 240);
    let mut colors = COLORS;
    colors[1] = "#ff80ff";
    let mut film = shots(&colors);
    film["format"]["width"] = json!(1280);
    film["format"]["height"] = json!(720);
    s.film(&film);
    let said2 = s.run(&["preview", "film.json"]);
    assert_eq!(reused(&said2), 180, "{said2}");
    assert!(said2.contains("rendering s1 (0:02.00 to 0:04.00)"), "{said2}");
    s.run(&["preview", "film.json", "whole.mp4"]);
    same_frames(&s.path("film.preview.mp4"), &s.path("whole.mp4"));
}
