//! An export that stopped goes on where it was, however it stopped, and
//! `--keep-parts` renders again only what changed.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ultrafast-resume-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn film(&self, film: &Value) {
        std::fs::write(self.0.join("film.json"), film.to_string()).unwrap();
    }

    fn export(&self, args: &[&str]) -> Command {
        self.export_to("out.mp4", args)
    }

    fn export_to(&self, out: &str, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ultrafast"));
        c.current_dir(&self.0)
            .args(["export", "film.json", out])
            .args(args)
            .stdin(Stdio::null());
        // Tests started in the background ignore Ctrl-C, and so would it.
        // SAFETY: async-signal-safe.
        unsafe {
            c.pre_exec(|| {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                Ok(())
            });
        }
        c
    }

    fn run(&self, args: &[&str]) -> String {
        said(self.export(args))
    }

    /// The files in the folder of the film's parts whose names `is` takes.
    fn kept(&self, is: impl Fn(&str) -> bool) -> Vec<PathBuf> {
        let files = std::fs::read_dir(self.0.join("out.parts")).into_iter().flatten();
        let mut v: Vec<PathBuf> = files
            .flatten()
            .filter(|e| is(&e.file_name().to_string_lossy()))
            .map(|e| e.path())
            .collect();
        v.sort();
        v
    }

    /// Its finished parts.
    fn parts(&self) -> usize {
        self.kept(|n| !n.contains("partial") && (n.ends_with(".mp4") || n.ends_with(".ts")))
            .len()
    }

    /// Bytes in its parts, also those it was in the middle of.
    fn held(&self) -> u64 {
        let files = self.kept(|n| n.ends_with(".ts"));
        files.iter().map(|f| f.metadata().map_or(0, |m| m.len())).sum()
    }
}

/// What a command that succeeds says.
fn said(mut c: Command) -> String {
    let o: Output = c.output().unwrap();
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(o.status.success(), "{c:?}: {said}");
    said
}

/// How many frames an export took from earlier ones.
fn reused(said: &str) -> u64 {
    said.lines()
        .find_map(|l| l.trim().strip_suffix(" of them kept from earlier"))
        .map_or(0, |n| n.parse().unwrap())
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

/// Four shots of ten seconds, each its own color, the brightness of a bar
/// saying which frame it is.
fn shots(colors: [&str; 4]) -> Value {
    let mut nodes = json!({"paper": {"op": "solid", "params": {"color": "#000000"}}});
    let mut below = "paper".to_string();
    for (i, c) in colors.iter().enumerate() {
        nodes[format!("c{i}")] = json!({"op": "solid", "params": {"color": c}});
        nodes[format!("s{i}")] = json!({"op": "over", "inputs": {"fg": format!("c{i}"), "bg": below},
            "timing": {"in": 10 * i, "out": 10 * (i + 1)}});
        below = format!("s{i}");
    }
    nodes["bar"] = json!({"op": "shape", "params": {"kind": "rect", "center": [160, 160], "size": [320, 40], "color":
        {"keys": [{"t": 0, "v": [0, 0, 0, 1]}, {"t": 40, "v": [1, 1, 1, 1]}]}}});
    nodes["film"] = json!({"op": "over", "inputs": {"fg": "bar", "bg": below}});
    json!({"version": 1, "format": {"width": 320, "height": 180, "fps": 30, "duration": 40},
        "output": "film", "nodes": nodes})
}

/// Each frame's shot color and bar, as 8-bit RGB.
fn pixels(path: &Path) -> Vec<[u8; 6]> {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            "format=rgb24,scale=1:180:flags=area,crop=1:160:0:20,scale=1:2:flags=area",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    o.stdout.chunks_exact(6).map(|c| c.try_into().unwrap()).collect()
}

fn same_film(a: &Path, b: &Path) {
    let (a, b) = (pixels(a), pixels(b));
    assert_eq!(a.len(), b.len(), "frames");
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let worst = x.iter().zip(y).map(|(p, q)| p.abs_diff(*q)).max().unwrap();
        assert!(worst <= 6, "frame {i}: {x:?} against {y:?}");
    }
}

const COLORS: [&str; 4] = ["#c03030", "#30c030", "#3030c0", "#c0c030"];

#[test]
fn only_what_changed_is_rendered_again() {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new("changed");
    s.film(&shots(COLORS));
    let said1 = s.run(&["--keep-parts"]);
    assert_eq!(reused(&said1), 0, "{said1}");
    let kept = s.parts();
    assert!(kept >= 3, "{kept} parts");
    // Nothing changed: nothing is rendered.
    let said2 = s.run(&["--keep-parts"]);
    assert_eq!(reused(&said2), 1200, "{said2}");
    // One shot's color: its parts alone.
    let mut colors = COLORS;
    colors[2] = "#ff80ff";
    s.film(&shots(colors));
    let said3 = s.run(&["--keep-parts", "--workers", "2"]);
    let again = reused(&said3);
    assert!((400..=900).contains(&again), "{again} of 1200 frames reused: {said3}");
    assert!(
        said3.contains(&format!("{again} of 1200 frames are there already")),
        "{said3}"
    );
    // The same film as exported afresh.
    said(s.export_to("fresh.mp4", &[]));
    same_film(&s.0.join("out.mp4"), &s.0.join("fresh.mp4"));
    // The same command without the flag uses them too, and they stay.
    let kept = s.parts();
    assert!(kept >= 3, "{kept} parts");
    let said4 = s.run(&[]);
    assert_eq!(reused(&said4), 1200, "{said4}");
    assert_eq!(s.parts(), kept);
    // Starting over uses none, and keeps none.
    let said5 = s.run(&["--fresh"]);
    assert_eq!(reused(&said5), 0, "{said5}");
    assert!(!s.0.join("out.parts").exists());
    same_film(&s.0.join("out.mp4"), &s.0.join("fresh.mp4"));
}

/// Any encoder: the parts that were finished.
#[test]
fn a_stopped_export_goes_on_where_it_was() {
    if !ffmpeg() {
        return;
    }
    // Enough frames to be stopped in the middle of.
    let mut film = shots(COLORS);
    film["format"]["width"] = json!(1280);
    film["format"]["height"] = json!(720);
    film["format"]["fps"] = json!(120);
    for signal in ["-KILL", "-INT"] {
        let s = Scratch::new(&format!("stopped{signal}"));
        s.film(&film);
        let args = ["--workers", "2", "--no-audio"];
        let mut child = s
            .export(&args)
            .env("ULTRAFAST_NVENC", "0")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        while s.parts() < 2 && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(20));
        }
        kill(&mut child, signal);
        assert!(!s.0.join("out.mp4").exists());
        let done = s.parts();
        assert!(done >= 2, "{done} parts");
        let mut again = s.export(&args);
        again.env("ULTRAFAST_NVENC", "0");
        let said1 = said(again);
        assert!(reused(&said1) >= 500, "{said1}");
        assert!(!s.0.join("out.parts").exists(), "the parts of a finished export go");
        let mut fresh = s.export_to("fresh.mp4", &["--no-audio"]);
        fresh.env("ULTRAFAST_NVENC", "0");
        said(fresh);
        same_film(&s.0.join("out.mp4"), &s.0.join("fresh.mp4"));
    }
}

/// Stops an export that is still running.
fn kill(child: &mut Child, signal: &str) {
    Command::new("kill")
        .args([signal, &child.id().to_string()])
        .status()
        .unwrap();
    let status = child.wait().unwrap();
    assert!(!status.success(), "it finished first");
}

const SECONDS: u64 = 50;
const FRAMES: u64 = SECONDS * 60;

/// A film that takes a while, whose frames say which they are: twelve blocks
/// along the bottom, the bits of the frame's number. `tone` colors it.
fn numbered(tone: &str) -> Value {
    let mut nodes = json!({
        "ground": {"op": "noise", "params": {"evolution": {"expr": "t"}}},
        "soft": {"op": "blur", "inputs": {"source": "ground"}, "params": {"radius": 12}},
        "wave": {"op": "wave", "inputs": {"source": "soft"}, "params": {"amplitude": 4}},
        "tone": {"op": "solid", "params": {"color": tone}},
        "wide": {"op": "shape", "params": {"kind": "rect", "center": [640, 620], "size": [1280, 200], "color": "#000000"}},
        "base": {"op": "over", "inputs": {"fg": "wide", "bg": "dim"}},
        "dim": {"op": "mix", "inputs": {"a": "wave", "b": "tone"}, "params": {"t": 0.5}},
    });
    let mut below = "base".to_string();
    for bit in 0..12 {
        // (Half a frame in: what a frame's time rounds to doesn't matter.)
        let on = format!("floor((t * 60 + 0.5) / {}) % 2", 1 << bit);
        nodes[format!("b{bit}")] = json!({"op": "shape", "params": {"kind": "rect",
            "center": [100 * bit + 90, 620], "size": [90, 160], "color": "#ffffff", "opacity": {"expr": on}}});
        nodes[format!("o{bit}")] = json!({"op": "over", "inputs": {"fg": format!("b{bit}"), "bg": below}});
        below = format!("o{bit}");
    }
    nodes["film"] = json!({"op": "over", "inputs": {"fg": "clear", "bg": below}});
    nodes["clear"] = json!({"op": "solid", "params": {"color": "#00000000"}});
    nodes["sound"] = json!({"op": "audio", "params": {"src": "tone.wav"}});
    json!({"version": 1, "format": {"width": 1280, "height": 720, "fps": 60, "duration": SECONDS},
        "output": "film", "nodes": nodes})
}

/// Every frame of a [`numbered`] film is in its place, once, at its time, and
/// the sound is as long as the film.
fn in_order(film: &Path) {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(film)
        .args(["-vf", "crop=1200:80:40:580,format=gray,scale=12:1:flags=area"])
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    assert!(
        o.status.success() && o.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let frames: Vec<&[u8]> = o.stdout.chunks_exact(12).collect();
    assert_eq!(frames.len() as u64, FRAMES);
    for (i, blocks) in frames.iter().enumerate() {
        let number: usize = blocks.iter().enumerate().map(|(b, v)| ((*v > 110) as usize) << b).sum();
        assert_eq!(number, i, "{blocks:?}");
    }
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "frame=pts_time", "-of", "csv=p=0"])
        .arg(film)
        .output()
        .unwrap();
    let times = String::from_utf8_lossy(&o.stdout).into_owned();
    let times: Vec<f64> = times
        .lines()
        .map(|l| l.trim_end_matches(',').parse().unwrap())
        .collect();
    assert_eq!(times.len() as u64, FRAMES);
    for (i, t) in times.iter().enumerate() {
        assert!((t - i as f64 / 60.0).abs() < 2e-3, "frame {i} at {t} s");
    }
    let o = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration",
            "-of",
            "csv=p=0",
        ])
        .arg(film)
        .output()
        .unwrap();
    let streams = String::from_utf8_lossy(&o.stdout).into_owned();
    for kind in ["video,", "audio,"] {
        let seconds: f64 = streams
            .lines()
            .find_map(|l| l.strip_prefix(kind))
            .unwrap_or_else(|| panic!("no {kind} stream: {streams}"))
            .parse()
            .unwrap();
        assert!((seconds - SECONDS as f64).abs() < 0.05, "{streams}");
    }
}

/// Whether exports here go through NVENC, with the sound of [`numbered`]
/// made.
fn nvenc(s: &Scratch) -> bool {
    let made = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i"])
        .arg(format!("sine=duration={SECONDS}"))
        .arg(s.0.join("tone.wav"))
        .status();
    if !made.is_ok_and(|m| m.success()) {
        return false;
    }
    s.film(&numbered("#203040"));
    let said = said(s.export_to("short.mp4", &["--to", "0.1"]));
    said.contains(" 0 readbacks")
}

/// An export that is killed keeps every frame it had, to the last second.
fn killed(codec: &str, workers: &str) {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new(&format!("killed-{codec}-{workers}"));
    if !nvenc(&s) {
        return;
    }
    let args = ["--codec", codec, "--workers", workers];
    let start = || {
        let mut c = s.export(&args);
        c.env("ULTRAFAST_KEEP_AFTER", "0");
        c.stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()
    };
    // Killed twice: what was kept the first time stays.
    let mut had = 0;
    for _ in 0..2 {
        let mut child = start();
        let t0 = Instant::now();
        while s.held() <= had + 100_000 && t0.elapsed() < Duration::from_secs(30) {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(300));
        kill(&mut child, "-KILL");
        assert!(!s.0.join("out.mp4").exists());
        assert!(s.held() > had, "nothing kept");
        had = s.held();
    }
    let said1 = s.run(&args);
    let n = reused(&said1);
    assert!(n > 60 && n < FRAMES, "{said1}");
    eprintln!("{codec}, {workers} workers: {n} of {FRAMES} frames kept");
    assert!(!s.0.join("out.parts").exists(), "the parts of a finished export go");
    assert!(!s.0.join("out.partial.mp4").exists());
    in_order(&s.0.join("out.mp4"));
}

#[test]
fn a_killed_export_keeps_its_frames() {
    killed("h264", "1");
}

#[test]
fn a_killed_export_with_two_workers_keeps_its_frames() {
    killed("h264", "2");
}

#[test]
fn a_killed_hevc_export_keeps_its_frames() {
    killed("hevc", "1");
}

#[test]
fn a_killed_hevc_export_with_two_workers_keeps_its_frames() {
    killed("hevc", "2");
}

/// Frames of a film that has changed since are not used.
#[test]
fn frames_of_another_film_are_not_used() {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new("another");
    if !nvenc(&s) {
        return;
    }
    let mut child = s
        .export(&["--workers", "2"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    while s.held() == 0 && t0.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(10));
    }
    kill(&mut child, "-KILL");
    s.film(&numbered("#f0e0d0"));
    let said1 = s.run(&["--workers", "2"]);
    let n = reused(&said1);
    assert_eq!(n, 0, "{said1}");
    in_order(&s.0.join("out.mp4"));
    said(s.export_to("fresh.mp4", &[]));
    same_film(&s.0.join("out.mp4"), &s.0.join("fresh.mp4"));
}

/// Writes over the second half of the third finished part, as a bad disk
/// would: its size and its time are as they were.
fn damage(s: &Scratch) -> PathBuf {
    let part = s.kept(|n| n.ends_with(".ts")).remove(2);
    let was = part.metadata().unwrap();
    let mut bytes = std::fs::read(&part).unwrap();
    let half = bytes.len() / 2;
    bytes[half..].fill(0);
    std::fs::write(&part, bytes).unwrap();
    let f = std::fs::File::options().write(true).open(&part).unwrap();
    f.set_modified(was.modified().unwrap()).unwrap();
    part
}

/// A part that isn't what it was recorded as is found. Its frames come out of
/// the film, where that is still there, and are rendered again otherwise.
#[test]
fn a_damaged_part_is_rendered_again() {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new("damaged");
    if !nvenc(&s) {
        return;
    }
    s.run(&["--keep-parts"]);
    let out = s.0.join("out.mp4");
    std::fs::copy(&out, s.0.join("first.mp4")).unwrap();
    let found = |part: &Path| {
        let o = s.export(&["--keep-parts"]).output().unwrap();
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert_eq!(o.status.code(), Some(1), "{said}");
        assert!(said.contains("damaged"), "{said}");
        assert!(!part.exists());
    };
    // The film has the frames the part had.
    found(&damage(&s));
    let said1 = s.run(&["--keep-parts"]);
    assert_eq!(reused(&said1), FRAMES, "{said1}");
    in_order(&out);
    same_film(&out, &s.0.join("first.mp4"));
    // Without it they are rendered: those of one part, no others.
    s.run(&["--keep-parts", "--fresh"]);
    let part = damage(&s);
    std::fs::remove_file(&out).unwrap();
    found(&part);
    let said2 = s.run(&["--keep-parts"]);
    let n = reused(&said2);
    assert!(n > FRAMES / 2 && n < FRAMES, "{said2}");
    in_order(&out);
    same_film(&out, &s.0.join("first.mp4"));
}

/// An export may be killed when a part is on the list and doesn't have its
/// name yet. The next one uses it, and no part that is on the list but isn't
/// there, or isn't whole. (Made with NVENC, if `card`.)
fn listed(card: bool) {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new(&format!("listed-{card}"));
    // (At 60 frames a second each shot of ten is two pieces: more parts than
    // are taken away or damaged below.)
    let mut film = shots(COLORS);
    film["format"]["fps"] = json!(60);
    s.film(&film);
    const ALL: u64 = 2400;
    let export = || {
        // (NVENC makes a part of every piece, ffmpeg one of each run of them.)
        let workers = if card { "2" } else { "5" };
        let mut c = s.export(&["--workers", workers, "--no-audio", "--keep-parts"]);
        if !card {
            c.env("ULTRAFAST_NVENC", "0");
        }
        said(c)
    };
    export();
    let ending = if card { ".ts" } else { ".mp4" };
    // The parts on the list, and how many frames each has.
    let list = || -> Vec<(PathBuf, u64)> {
        let text = std::fs::read(s.0.join("out.parts/parts.json")).unwrap();
        let list: Value = serde_json::from_slice(&text).unwrap();
        let parts = list["parts"].as_object().unwrap().iter();
        parts
            .filter(|(name, _)| name.ends_with(ending))
            .map(|(name, p)| {
                let at = |end: &str| p["frames"][end].as_u64().unwrap();
                (s.0.join("out.parts").join(name), at("end") - at("start"))
            })
            .collect()
    };
    let parts = list();
    if card && parts.is_empty() {
        return;
    }
    assert!(parts.len() >= 5, "{parts:?}");
    assert_eq!(parts.iter().map(|p| p.1).sum::<u64>(), ALL, "{parts:?}");
    // As a kill leaves it: whole, but not by its name yet.
    let unnamed = |part: &Path| {
        let to = part.with_extension(format!("partial{ending}"));
        std::fs::rename(part, &to).unwrap();
        to
    };
    let cut = |part: &Path| {
        let was = part.metadata().unwrap();
        let f = std::fs::File::options().write(true).open(part).unwrap();
        f.set_len(was.len() / 2).unwrap();
        f.set_modified(was.modified().unwrap()).unwrap();
    };
    unnamed(&parts[0].0);
    // Not whole, with its name and without; and not there.
    cut(&unnamed(&parts[1].0));
    cut(&parts[2].0);
    std::fs::remove_file(&parts[3].0).unwrap();
    std::fs::rename(s.0.join("out.mp4"), s.0.join("first.mp4")).unwrap();
    let said1 = export();
    let lost: u64 = parts[1..4].iter().map(|p| p.1).sum();
    assert_eq!(reused(&said1), ALL - lost, "{said1}");
    same_film(&s.0.join("out.mp4"), &s.0.join("first.mp4"));
    // All are there now, by their names and whole.
    assert_eq!(s.kept(|n| n.contains(".partial.")), Vec::<PathBuf>::new());
    assert_eq!(list().iter().map(|p| p.1).sum::<u64>(), ALL);
    assert_eq!(reused(&export()), ALL);
}

#[test]
fn a_listed_part_is_used_if_it_is_there_and_whole() {
    listed(false);
}

#[test]
fn a_listed_part_made_by_nvenc_is_used_if_it_is_there_and_whole() {
    listed(true);
}

#[test]
fn one_export_at_a_time_writes_a_file() {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new("twice");
    s.film(&shots(COLORS));
    std::fs::create_dir_all(s.0.join("out.parts")).unwrap();
    let held = std::fs::File::create(s.0.join("out.parts/parts.lock")).unwrap();
    held.lock().unwrap();
    let o = s.export(&["--keep-parts"]).output().unwrap();
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(1), "{said}");
    assert!(said.contains("another export is writing"), "{said}");
    drop(held);
    s.run(&["--keep-parts"]);
}
