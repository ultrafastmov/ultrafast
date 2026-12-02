//! `export --resume` goes on from the parts a stopped export finished, and
//! `--keep-parts` renders again only what changed.
#![cfg(target_os = "linux")]

use serde_json::{Value, json};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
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
        let mut c = Command::new(env!("CARGO_BIN_EXE_ultrafast"));
        c.current_dir(&self.0)
            .args(["export", "film.json", "out.mp4"])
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
        let o: Output = self.export(args).output().unwrap();
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(o.status.success(), "{args:?}: {said}");
        said
    }

    fn parts(&self) -> usize {
        std::fs::read_dir(self.0.join("out.parts"))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.ends_with(".mp4") && !n.contains("partial")
            })
            .count()
    }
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
    let said = s.run(&["--keep-parts"]);
    assert!(!said.contains("kept from earlier"), "{said}");
    let kept = s.parts();
    assert!(kept >= 3, "{kept} parts");
    // Nothing changed: nothing is rendered.
    let said = s.run(&["--keep-parts"]);
    assert!(said.contains("1200 of them kept from earlier"), "{said}");
    // One shot's color: its parts alone.
    let mut colors = COLORS;
    colors[2] = "#ff80ff";
    s.film(&shots(colors));
    let said = s.run(&["--keep-parts", "--workers", "2"]);
    let reused: u64 = said
        .lines()
        .find_map(|l| l.trim().strip_suffix(" of them kept from earlier"))
        .unwrap_or_else(|| panic!("{said}"))
        .parse()
        .unwrap();
    assert!((400..=900).contains(&reused), "{reused} of 1200 frames reused");
    // The same film as exported afresh.
    std::fs::rename(s.0.join("out.mp4"), s.0.join("again.mp4")).unwrap();
    let said = s.run(&[]);
    assert!(!said.contains("kept from earlier"), "{said}");
    same_film(&s.0.join("again.mp4"), &s.0.join("out.mp4"));
    // Without the flag, parts are neither used nor kept, and those kept
    // before stay.
    let kept = s.parts();
    assert!(kept >= 3, "{kept} parts");
    let said = s.run(&["--workers", "3"]);
    assert!(!said.contains("kept from earlier"), "{said}");
    assert_eq!(s.parts(), kept);
    assert!(!s.0.join("out.partial.parts").exists());
    let said = s.run(&["--keep-parts"]);
    assert!(said.contains("1200 of them kept from earlier"), "{said}");
}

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
        let mut child = s
            .export(&["--resume", "--workers", "2", "--no-audio"])
            .env("ULTRAFAST_NVENC", "0")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        while s.parts() < 2 && t0.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(20));
        }
        Command::new("kill")
            .args([signal, &child.id().to_string()])
            .status()
            .unwrap();
        let status = child.wait().unwrap();
        assert!(!status.success(), "it finished first");
        assert!(!s.0.join("out.mp4").exists());
        let done = s.parts();
        assert!(done >= 2, "{done} parts");
        let o = s
            .export(&["--resume", "--workers", "2", "--no-audio"])
            .env("ULTRAFAST_NVENC", "0")
            .output()
            .unwrap();
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(o.status.success(), "{said}");
        assert!(said.contains("kept from earlier"), "{said}");
        assert!(!s.0.join("out.parts").exists(), "the parts of a finished export go");
        std::fs::rename(s.0.join("out.mp4"), s.0.join("resumed.mp4")).unwrap();
        let o = s.export(&["--no-audio"]).env("ULTRAFAST_NVENC", "0").output().unwrap();
        assert!(o.status.success());
        same_film(&s.0.join("resumed.mp4"), &s.0.join("out.mp4"));
    }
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
    let o = s.export(&["--resume"]).output().unwrap();
    let said = String::from_utf8_lossy(&o.stderr).into_owned();
    assert_eq!(o.status.code(), Some(1), "{said}");
    assert!(said.contains("another export is writing"), "{said}");
    drop(held);
    s.run(&["--resume"]);
}
