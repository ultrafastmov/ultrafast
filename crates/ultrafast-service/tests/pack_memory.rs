//! The service as a program of its own minds the memory of films with packs as
//! `ultrafast serve` does: the request fails, the program goes on.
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

#[test]
fn a_request_fails_alone() {
    let root = std::env::temp_dir().join(format!("ultrafast-servicememory-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let pack = root.join("data/packs/toys/1.0.0");
    std::fs::create_dir_all(pack.join("parts")).unwrap();
    let about =
        r#"{"pack": 1, "name": "toys", "version": "1.0.0", "title": "Toys", "about": "x", "license": "CC0-1.0"}"#;
    std::fs::write(pack.join("pack.json"), about).unwrap();
    let ball = r#"{"about": "a ball", "nodes": {"b": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}}, "output": "b"}"#;
    std::fs::write(pack.join("parts/ball.json"), ball).unwrap();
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
        .env("ULTRAFAST_PACK_MEMORY_MB", "1")
        .env_remove("ULTRAFAST_PACKS")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _service = Service(child, root);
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
    let frame = |packs: &str, op: &str| {
        let film = format!(
            r#"{{"document": {{"version": 1, "format": {{"width": 64, "height": 64, "fps": 30, "duration": 1}}, "packs": {packs},
                "nodes": {{"a": {{"op": "{op}"}}}}, "output": "a"}}, "at": 0.5}}"#
        );
        ask(port, "POST", "/v1/frame", &film).expect("an answer")
    };
    for _ in 0..3 {
        let (status, said) = frame(r#"{"toys": "1.0.0"}"#, "toys:ball");
        assert!(
            status == 413 && said.contains("stopped before the computer runs out of memory"),
            "{status} {said}"
        );
        assert_eq!(frame("{}", "solid").0, 200);
    }
}
