//! While a film uses packs the program holds only so much memory, and stops
//! cleanly at more; any other film is held to nothing.
#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("ultrafast-packmemory-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let d = Dir(d);
        d.write("packs/toys/1.0.0/pack.json", r#"{"pack": 1, "name": "toys", "version": "1.0.0", "title": "Toys", "about": "x", "license": "CC0-1.0"}"#);
        d.write("packs/toys/1.0.0/parts/ball.json", r#"{"about": "a ball", "nodes": {"b": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}}, "output": "b"}"#);
        let film = |packs: &str, op: &str, own: &str| {
            format!(
                r#"{{"version": 1, "format": {{"width": 64, "height": 64, "fps": 30, "duration": 1}}, "packs": {packs}, "components": {{{own}}},
                    "nodes": {{"a": {{"op": "{op}"}}}}, "output": "a"}}"#
            )
        };
        d.write("packed.json", &film(r#"{"toys": "1.0.0"}"#, "toys:ball", ""));
        d.write("plain.json", &film("{}", "ball", r#""ball": {"nodes": {"b": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}}, "output": "b"}"#));
        d
    }

    fn write(&self, name: &str, text: &str) {
        let p = self.0.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    /// Runs the program with a limit no film fits in. (It sees no GPU: what
    /// is asked here comes before any drawing.)
    fn run(&self, args: &[&str], limit: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ultrafast"))
            .args(args)
            .current_dir(&self.0)
            .env("ULTRAFAST_DATA", self.0.join("data"))
            .env("ULTRAFAST_PACK_MEMORY_MB", limit)
            .env("VK_ICD_FILENAMES", "/none")
            .env("CUDA_VISIBLE_DEVICES", "-1")
            .env_remove("ULTRAFAST_PACKS")
            .output()
            .unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn said(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn only_films_that_use_packs_are_held_to_a_limit() {
    let d = Dir::new("held");
    let held = |o: &Output| said(o).contains("stopped before the computer runs out of memory");
    for args in [
        &["check", "packed.json"][..],
        &["render", "packed.json", "--out", "x.png"],
        &["export", "packed.json", "--out", "x.mp4"],
        &["export", "packed.json", "--out", "y.mp4", "--workers", "2"],
        &["frames", "packed.json", "--out-dir", "frames"],
        &["pack", "check", "packs/toys/1.0.0"],
        &["pack", "freeze", "packed.json", "--out", "frozen.json"],
    ] {
        let o = d.run(args, "1");
        assert!(held(&o) && o.status.code() == Some(1), "{args:?}: {:?} {}", o.status, said(&o));
        assert!(said(&o).contains("it may hold 0.0 GB") && said(&o).contains("ULTRAFAST_PACK_MEMORY_MB"));
    }
    // It leaves nothing behind.
    let names = |dir: &Path| -> Vec<String> {
        let all = std::fs::read_dir(dir).unwrap().flatten();
        let mut names: Vec<String> = all.map(|f| f.file_name().to_string_lossy().into_owned()).filter(|n| n != "data").collect();
        names.sort();
        names
    };
    assert_eq!(names(&d.0), ["packed.json", "packs", "plain.json"]);
    // The same limit, a film without packs; and a film with packs that fits.
    for args in [&["check", "plain.json"][..], &["export", "plain.json", "--out", "x.mp4"], &["render", "plain.json", "--out", "x.png"]] {
        assert!(!held(&d.run(args, "1")), "{args:?}");
    }
    assert!(!held(&d.run(&["check", "packed.json"], "100000")));
    // Frozen, it is a film without packs.
    assert!(d.run(&["pack", "freeze", "packed.json", "--out", "frozen.json"], "100000").status.success());
    assert!(!held(&d.run(&["check", "frozen.json"], "1")));
}

/// An agent that drives the program over MCP is told why its call failed.
#[test]
fn an_agents_call_is_answered_before_the_program_ends() {
    use std::io::Write;
    let d = Dir::new("mcp");
    let path = d.0.join("packed.json");
    let call = |id: u32, film: &Path| {
        format!(
            r#"{{"jsonrpc": "2.0", "id": {id}, "method": "tools/call", "params": {{"name": "ultrafast_check", "arguments": {{"path": "{}"}}}}}}"#,
            film.display()
        )
    };
    let mut child = Command::new(env!("CARGO_BIN_EXE_ultrafast"))
        .arg("mcp")
        .current_dir(&d.0)
        .env("ULTRAFAST_DATA", d.0.join("data"))
        .env("ULTRAFAST_PACK_MEMORY_MB", "1")
        .env("VK_ICD_FILENAMES", "/none")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .env_remove("ULTRAFAST_PACKS")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut to = child.stdin.take().unwrap();
    let hello = r#"{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}"#;
    for line in [hello.to_string(), call(2, &path)] {
        writeln!(to, "{line}").unwrap();
    }
    to.flush().unwrap();
    let out = child.wait_with_output().unwrap();
    drop(to);
    assert_eq!(out.status.code(), Some(1), "{}", said(&out));
    let lines: Vec<serde_json::Value> = String::from_utf8_lossy(&out.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(lines[1]["id"], 2);
    assert!(lines[1]["error"]["message"].as_str().unwrap().contains("stopped before"), "{lines:?}");
}
