//! A film whose nodes hang from one another by the thousand gets an answer, and
//! the server goes on: what draws them goes as far down as they do. (The
//! program is one of its own: what runs out of stack ends at once.)
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

struct Service(Child, PathBuf);

impl Drop for Service {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

fn ask(port: u16, method: &str, path: &str, body: &str) -> Option<(u16, String)> {
    let mut to = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    to.set_read_timeout(Some(std::time::Duration::from_secs(120))).unwrap();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    to.write_all(head.as_bytes()).ok()?;
    to.write_all(body.as_bytes()).ok()?;
    let mut said = Vec::new();
    to.read_to_end(&mut said).ok()?;
    let said = String::from_utf8_lossy(&said).into_owned();
    Some((said.split_whitespace().nth(1)?.parse().ok()?, said))
}

/// A film of `n` nodes of `op` in a line, each over the one before (of a `rig`,
/// `n` bones that hang from one another).
fn line(n: usize, op: &str) -> String {
    if op == "rig" {
        let bone = |k: usize| match k {
            0 => r#"{"id": "b0", "pivot": [0, 0], "source": "limb"}"#.to_string(),
            k => format!(
                r#"{{"id": "b{k}", "pivot": [0, 1], "source": "limb", "parent": "b{}"}}"#,
                k - 1
            ),
        };
        let bones: Vec<String> = (0..n).map(bone).collect();
        return format!(
            r#"{{"document": {{"version": 1, "format": {{"width": 32, "height": 18, "fps": 30, "duration": 1}},
                "nodes": {{"limb": {{"op": "path", "params": {{"d": "M0 0h2v9h-2Z"}}}},
                    "r": {{"op": "rig", "params": {{"position": [16, 9]}}, "items": [{}]}}}}, "output": "r"}}, "t": 0.5}}"#,
            bones.join(",")
        );
    }
    let mut nodes = r#""n0": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}"#.to_string();
    for i in 1..=n {
        let before = i - 1;
        nodes += &match op {
            "over" => format!(r#", "n{i}": {{"op": "over", "inputs": ["n{before}", "n0"]}}"#),
            _ => format!(
                r#", "n{i}": {{"op": "{op}", "inputs": {{"source": "n{before}"}}, "params": {{"position": [0, 0]}}}}"#
            ),
        };
    }
    format!(
        r#"{{"document": {{"version": 1, "format": {{"width": 32, "height": 18, "fps": 30, "duration": 1}}, "nodes": {{{nodes}}}, "output": "n{n}"}}, "t": 0.5}}"#
    )
}

#[test]
fn a_film_of_many_nodes_in_a_line_is_answered() {
    let root = std::env::temp_dir().join(format!("ultrafast-deep-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("data")).unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let child = Command::new(env!("CARGO_BIN_EXE_ultrafast-service"))
        .current_dir(&root)
        .env("PORT", port.to_string())
        .env("ULTRAFAST_BIND", "127.0.0.1")
        .env("ULTRAFAST_AUTH", "none")
        .env("ULTRAFAST_DATA", root.join("data"))
        .env("ULTRAFAST_INPUT_CACHE", root.join("data/inputs"))
        .env_remove("ULTRAFAST_PACKS")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut service = Service(child, root);
    let begun = std::time::Instant::now();
    loop {
        match ask(port, "GET", "/v1/health", "") {
            Some((200, _)) => break,
            // (No GPU here, nor a driver in its place.)
            Some((_, said)) if said.contains("\"ok\":false") => return,
            _ => std::thread::sleep(std::time::Duration::from_millis(50)),
        }
        assert!(begun.elapsed().as_secs() < 120, "it never came");
    }
    for (n, op) in [
        (2_400, "rig"),
        (4_000, "transform"),
        (4_000, "opacity"),
        (3_000, "over"),
        (20_000, "transform"),
    ] {
        let film = line(n, op);
        for path in ["/v1/check", "/v1/frame"] {
            let answer = ask(port, "POST", path, &film);
            let ended = service.0.try_wait().unwrap();
            assert!(
                ended.is_none(),
                "{path}: {n} of `{op}` in a line ended the server: {ended:?}"
            );
            assert!(answer.is_some(), "{path}: {n} of `{op}` in a line got no answer");
        }
        assert_eq!(ask(port, "GET", "/v1/health", "").map(|a| a.0), Some(200));
    }
}
