//! What tests of the program share: a folder of their own, with a cache in
//! it, so that nothing a test does is seen by others or stays behind.
#![allow(dead_code)]

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ultrafast-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("cache")).unwrap();
        // What takes long to make, and is the same for everyone.
        if let Some(root) = ultrafast_live::cache_dir("") {
            for f in std::fs::read_dir(root).into_iter().flatten().flatten() {
                let name = f.file_name();
                if !["jobs", "films", "looks", "canvases"].iter().any(|n| name == *n) {
                    let _ = std::os::unix::fs::symlink(f.path(), dir.join("cache").join(name));
                }
            }
        }
        Scratch(dir)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    pub fn film(&self, film: &Value) {
        std::fs::write(self.path("film.json"), film.to_string()).unwrap();
    }

    /// The program, in this folder.
    pub fn uf(&self, args: &[&str]) -> Command {
        self.uf_of(Path::new(env!("CARGO_BIN_EXE_ultrafast")), args)
    }

    /// The program `exe`, in this folder.
    pub fn uf_of(&self, exe: &Path, args: &[&str]) -> Command {
        use std::os::unix::process::CommandExt;
        let mut c = Command::new(exe);
        c.current_dir(&self.0)
            .args(args)
            .env("ULTRAFAST_CACHE_DIR", self.path("cache"))
            .env("ULTRAFAST_LOOK_LOCK", self.path("look.lock"))
            .env("ULTRAFAST_NVENC_AHEAD", self.path("ahead.lock"))
            .env("ULTRAFAST_KEEP_AFTER", "0")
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

    /// What a command that succeeds says.
    pub fn run(&self, args: &[&str]) -> String {
        said(self.uf(args))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// What a command that succeeds says.
pub fn said(mut c: Command) -> String {
    let o = c.output().unwrap();
    let said = text(&o);
    assert!(o.status.success(), "{c:?}: {said}");
    said
}

/// Whether exports in `s` (the film there) go through NVENC.
pub fn nvenc(s: &Scratch) -> bool {
    ffmpeg()
        && s.run(&["export", "film.json", "short.mp4", "--to", "0.2", "--fresh"])
            .contains(" 0 readbacks")
}

pub fn ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().is_ok()
}

/// Shots of two seconds at 60 fps, of things that move, each its own color.
pub fn shots(colors: &[&str]) -> Value {
    let mut nodes = json!({});
    let mut items = Vec::new();
    for (i, c) in colors.iter().enumerate() {
        nodes[format!("ground{i}")] = json!({"op": "solid", "params": {"color": c}});
        nodes[format!("grain{i}")] = json!({"op": "noise", "params": {"evolution": {"expr": "t * 2"}}});
        nodes[format!("ball{i}")] = json!({"op": "shape", "params": {"kind": "ellipse", "size": [120, 120],
            "center": {"keys": [{"t": 0, "v": [60 + 40 * i, 60]}, {"t": 2, "v": [560, 300 - 30 * i]}]}, "color": "#ffffff"}});
        nodes[format!("shot{i}")] =
            json!({"op": "mix", "inputs": {"a": format!("grain{i}"), "b": format!("with{i}")}, "params": {"t": 0.8}});
        nodes[format!("with{i}")] =
            json!({"op": "over", "inputs": {"fg": format!("ball{i}"), "bg": format!("ground{i}")}});
        items.push(json!({"id": format!("s{i}"), "source": format!("shot{i}"), "start": 2 * i}));
    }
    nodes["film"] = json!({"op": "sequence", "items": items});
    json!({"version": 1, "format": {"width": 640, "height": 360, "fps": 60, "duration": 2 * colors.len()},
        "output": "film", "nodes": nodes})
}

/// The frames of a film, one line each.
pub fn frames(film: &Path) -> Vec<String> {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(film)
        .args(["-map", "0:v", "-f", "framemd5", "-"])
        .output()
        .unwrap();
    assert!(
        o.status.success() && o.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    let of = |l: &str| l.rsplit(',').next().unwrap_or_default().trim().to_string();
    text.lines().filter(|l| !l.starts_with('#')).map(of).collect()
}

/// The frames of two films as long as each other that aren't the same, to the
/// last px.
#[track_caller]
pub fn different(a: &Path, b: &Path) -> Vec<usize> {
    let (a, b) = (frames(a), frames(b));
    assert_eq!(a.len(), b.len(), "frames");
    (0..a.len()).filter(|i| a[*i] != b[*i]).collect()
}

/// That two films have the same frames, every px of them.
#[track_caller]
pub fn same_frames(a: &Path, b: &Path) {
    let other = different(a, b);
    assert!(
        other.is_empty(),
        "{} frames differ: {:?}",
        other.len(),
        &other[..other.len().min(20)]
    );
}
