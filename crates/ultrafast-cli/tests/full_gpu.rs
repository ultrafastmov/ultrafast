//! On a GPU without room, every command says so and exits 1: no panic, no
//! half-written file. `check` and `plan` need almost none, so they work
//! where the film itself does not fit.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Command, Output};

/// A 4K film with several frame-sized layers (about 65 MB each).
fn film() -> Value {
    let mut nodes = json!({"ground": {"op": "noise", "params": {}}});
    let mut below = "ground".to_string();
    for i in 0..4 {
        let id = format!("soft{i}");
        nodes[&id] = json!({"op": "blur", "inputs": {"source": below}, "params": {"radius": 3 + i}});
        let wave = format!("wave{i}");
        nodes[&wave] = json!({"op": "wave", "inputs": {"source": id}, "params": {"amplitude": 4}});
        below = wave;
    }
    json!({
        "version": 1,
        "format": {"width": 3840, "height": 2160, "fps": 30, "duration": 1.0},
        "output": below,
        "nodes": nodes
    })
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ultrafast-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("film.json"), film().to_string()).unwrap();
        Scratch(dir)
    }

    /// Runs `ultrafast <args>` with `mb` megabytes of GPU memory.
    fn uf(&self, mb: u32, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ultrafast"))
            .current_dir(&self.0)
            .args(args)
            .env("ULTRAFAST_GPU_MEMORY_MB", mb.to_string())
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn said(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

#[test]
fn commands_fail_cleanly_when_the_film_does_not_fit() {
    let s = Scratch::new("full-gpu");
    // Enough for the process's own buffers and a frame or so.
    for args in [
        &["render", "film.json", "--out", "f.png"][..],
        &["estimate", "film.json", "--samples", "2"],
        &["sheet", "film.json", "--count", "2", "--out", "s.png"],
        &["review", "film.json"],
        &["export", "film.json", "v.mp4", "--no-audio"],
        &["export", "film.json", "p.mp4", "--no-audio", "--workers", "2"],
    ] {
        let o = s.uf(190, args);
        let said = said(&o);
        assert_eq!(o.status.code(), Some(1), "{args:?}: {:?}\n{said}", o.status);
        assert!(said.contains("out of GPU memory"), "{args:?}: {said}");
        assert!(!said.contains("panicked"), "{args:?}: {said}");
    }
}

#[test]
fn check_and_plan_need_little_memory() {
    let s = Scratch::new("full-gpu-check");
    let o = s.uf(190, &["check", "film.json"]);
    assert!(o.status.success(), "{}", said(&o));
    let report: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(report["ok"], true, "{report}");
    let o = s.uf(190, &["plan", "film.json"]);
    assert!(o.status.success(), "{}", said(&o));
    assert!(said(&o).contains("plan: "), "{}", said(&o));
}

#[test]
fn a_gpu_with_no_room_at_all_is_an_error_too() {
    let s = Scratch::new("full-gpu-none");
    for args in [
        &["check", "film.json"][..],
        &["plan", "film.json"],
        &["estimate", "film.json"],
        &["render", "film.json", "--out", "f.png"],
    ] {
        let o = s.uf(1, args);
        let said = said(&o);
        assert!(!said.contains("panicked"), "{args:?}: {said}");
        assert!(o.status.code() == Some(1), "{args:?}: {:?}: {said}", o.status);
    }
}
