//! Commands that run on their own: `--background`, `uf wait`, `uf stop` and
//! `uf jobs`.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

mod common;

use common::*;
use serde_json::{Value, json};
use std::process::Command;
use std::time::{Duration, Instant};

/// A film that takes a while, even on a GPU that renders 4K in no time (the
/// tests that use it run where exports go through NVENC only).
fn long() -> Value {
    json!({"version": 1, "format": {"width": 3840, "height": 2160, "fps": 60, "duration": 60}, "output": "film",
        "nodes": {
            "ground": {"op": "noise", "params": {"evolution": {"expr": "t"}}},
            "soft": {"op": "blur", "inputs": {"source": "ground"}, "params": {"radius": 24}},
            "film": {"op": "wave", "inputs": {"source": "soft"}, "params": {"amplitude": 6}}}})
}

fn short() -> Value {
    json!({"version": 1, "format": {"width": 320, "height": 180, "fps": 30, "duration": 1}, "output": "a",
        "nodes": {"a": {"op": "solid", "params": {"color": "#c03030"}}}})
}

/// The number of the job a command started.
fn number(said: &str) -> String {
    let n = said.split_whitespace().skip_while(|w| *w != "job").nth(1);
    n.unwrap_or_else(|| panic!("{said}")).trim_matches(',').to_string()
}

/// Ends what a test started, however the test ends.
struct Job<'a>(&'a Scratch, String);

impl Drop for Job<'_> {
    fn drop(&mut self) {
        let _ = self.0.uf(&["stop", &self.1]).output();
    }
}

/// How far a job is, in frames.
fn done(s: &Scratch, n: &str) -> u64 {
    let file = s.path("cache/jobs").join(n).join("progress.json");
    let text = std::fs::read_to_string(file).unwrap_or_default();
    let v: Value = serde_json::from_str(&text).unwrap_or_default();
    v["done"].as_u64().unwrap_or(0)
}

fn until(what: &str, is: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !is() {
        assert!(t0.elapsed() < Duration::from_secs(60), "never {what}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_job_runs_on_its_own() {
    let s = Scratch::new("job");
    s.film(&short());
    let said1 = s.run(&["export", "film.json", "out.mp4", "--background"]);
    let n = number(&said1);
    let said2 = s.run(&["wait", &n, "--for", "60"]);
    assert!(
        said2.contains("done in") && said2.contains("exported 30 frames"),
        "{said2}"
    );
    assert!(s.path("out.mp4").exists());
    assert!(s.run(&["jobs"]).contains("done"), "{}", s.run(&["jobs"]));
    // It can be asked for by what it wrote.
    assert!(s.run(&["wait", "out.mp4"]).contains("done in"));
    // What is wrong with a command shows at once.
    std::fs::write(s.path("bad.json"), "{").unwrap();
    let o = s
        .uf(&["export", "bad.json", "bad.mp4", "--background"])
        .output()
        .unwrap();
    assert!(!o.status.success() && text(&o).contains("failed"), "{}", text(&o));
}

#[test]
fn a_job_is_waited_for_a_while_and_can_be_stopped() {
    let s = Scratch::new("stopped-job");
    s.film(&long());
    if !nvenc(&s) {
        return;
    }
    let export = ["export", "film.json", "out.mp4"];
    let said1 = s.run(&["export", "film.json", "out.mp4", "--background"]);
    let n = number(&said1);
    let job = Job(&s, n.clone());
    until("under way", || done(&s, &n) > 60);
    let t0 = Instant::now();
    let o = s.uf(&["wait", &n, "--for", "1"]).output().unwrap();
    assert_eq!(o.status.code(), Some(75), "{}", text(&o));
    assert!(
        text(&o).contains("frames") && text(&o).contains("Still running"),
        "{}",
        text(&o)
    );
    assert!(t0.elapsed() < Duration::from_secs(10));
    // Nobody else writes the same file meanwhile.
    let o = s.uf(&export).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("is writing"), "{}", text(&o));
    assert!(s.run(&["stop", &n]).contains("stopped"));
    let o = s.uf(&["wait", &n]).output().unwrap();
    assert!(text(&o).contains("stopped after"), "{}", text(&o));
    assert!(!s.path("out.mp4").exists());
    drop(job);
    // The same command goes on from its frames.
    let said2 = s.run(&["export", "film.json", "out.mp4", "--background"]);
    let n = number(&said2);
    let job = Job(&s, n.clone());
    let log = s.path("cache/jobs").join(&n).join("log.txt");
    until("gone on", || {
        std::fs::read_to_string(&log)
            .unwrap_or_default()
            .contains("frames are there already")
            || done(&s, &n) > 60
    });
    drop(job);
}

/// An export that crashes is started again, and goes on.
#[test]
fn a_crashed_export_goes_on_by_itself() {
    let s = Scratch::new("crashed-job");
    let mut film = long();
    film["format"]["duration"] = json!(30);
    s.film(&film);
    if !nvenc(&s) {
        return;
    }
    let mut c = s.uf(&["export", "film.json", "out.mp4", "--background"]);
    // (No crash report for a crash that is meant.)
    unsafe {
        use std::os::unix::process::CommandExt;
        c.pre_exec(|| {
            let none = libc::rlimit {
                rlim_cur: 1,
                rlim_max: 1,
            };
            libc::setrlimit(libc::RLIMIT_CORE, &none);
            Ok(())
        });
    }
    let said1 = said(c);
    let n = number(&said1);
    let _job = Job(&s, n.clone());
    let process = || {
        let p = std::fs::read_to_string(s.path("cache/jobs").join(&n).join("process"));
        p.unwrap_or_default().trim().to_string()
    };
    until("under way", || done(&s, &n) > 90);
    let first = process();
    // (The first is taken for a full stack, and let go by.)
    let crash = || Command::new("kill").args(["-SEGV", &first]).status().unwrap();
    assert!(crash().success());
    std::thread::sleep(Duration::from_millis(100));
    crash();
    until("started again", || process() != first && !process().is_empty());
    let o = s.uf(&["wait", &n, "--for", "100"]).output().unwrap();
    let said2 = text(&o);
    assert!(o.status.success() && said2.contains("done in"), "{said2}");
    assert!(said2.contains("the export crashed (signal 11)"), "{said2}");
    if ffmpeg() {
        assert_eq!(frames(&s.path("out.mp4")).len(), 1800);
    }
}

#[test]
fn only_commands_that_render_run_on_their_own() {
    let s = Scratch::new("not-a-job");
    s.film(&short());
    let o = s.uf(&["check", "film.json", "--background"]).output().unwrap();
    assert!(
        !o.status.success() && text(&o).contains("--background is for"),
        "{}",
        text(&o)
    );
    let o = s.uf(&["wait", "7"]).output().unwrap();
    assert!(!o.status.success() && text(&o).contains("no job 7"), "{}", text(&o));
}
