//! A film that would take more memory than there is ends alone, whatever it
//! uses: whoever sent it hears why, and everyone else's are drawn. An ordinary
//! one is drawn however often.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// All the server may use, in MB.
const MB: u64 = 3000;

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
    to.set_read_timeout(Some(Duration::from_secs(300))).unwrap();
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

/// So many soft shapes on one another, each a picture of its own.
fn shapes(n: usize, width: u32, height: u32) -> String {
    let mut nodes = String::new();
    for i in 0..n {
        let (w, h) = (width * 3 / 4, height * 3 / 4);
        let (x, y) = (i as u32 * 37 % (width / 4), i as u32 * 91 % (height / 4));
        nodes += &format!(
            r##""n{i}": {{"op": "path", "params": {{"d": "M0 0H{w}L{} {h}Z", "position": [{x}, {y}], "color": "#{:06x}"}}}},
                "b{i}": {{"op": "blur", "params": {{"radius": {}}}, "inputs": {{"source": "n{i}"}}}},"##,
            w / 2,
            i * 7919 % 0xffffff,
            4 + i % 7
        );
    }
    let all: Vec<String> = (0..n).map(|i| format!("\"b{i}\"")).collect();
    format!(
        r##"{{"document": {{"version": 1, "format": {{"width": {width}, "height": {height}, "fps": 30, "duration": 1}},
            "nodes": {{{nodes} "o": {{"op": "over", "inputs": [{}]}}}}, "output": "o"}}, "t": 0.5}}"##,
        all.join(",")
    )
}

#[test]
fn a_film_that_takes_too_much_ends_alone() {
    let root = std::env::temp_dir().join(format!("ultrafast-memory-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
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
        .env("ULTRAFAST_MEMORY_MB", MB.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let pid = child.id();
    let _service = Service(child, root);
    let begun = Instant::now();
    loop {
        match ask(port, "GET", "/v1/health", "") {
            // (A GPU has memory of its own: nothing of this is the computer's.)
            Some((200, said)) if !said.contains("llvmpipe") => return,
            Some((200, _)) => break,
            // (No GPU here, nor a driver in its place.)
            Some((_, said)) if said.contains("\"ok\":false") => return,
            _ => std::thread::sleep(Duration::from_millis(50)),
        }
        assert!(begun.elapsed().as_secs() < 120, "it never came");
    }
    let held = || {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:")).unwrap();
        line.trim().trim_end_matches("kB").trim().parse::<u64>().unwrap() >> 10
    };
    // An ordinary film, again and again: what it takes and leaves is no matter.
    let ordinary = shapes(12, 1280, 720);
    for _ in 0..6 {
        let (status, said) = ask(port, "POST", "/v1/frame", &ordinary).expect("an answer");
        assert_eq!(status, 200, "{said}");
    }
    let most = held();
    assert!(most < MB * 3 / 4, "{most} MiB for an ordinary film");
    // One that would take twice what there is, or more: it alone fails, also
    // when it is only checked, and others are drawn. (With a few more shapes it
    // would be drawn in one go, and take little.)
    let large = shapes(120, 3840, 2160);
    for path in ["/v1/frame", "/v1/check", "/v1/frame"] {
        std::thread::scope(|s| {
            let first = s.spawn(|| ask(port, "POST", path, &large).expect("an answer"));
            std::thread::sleep(Duration::from_millis(100));
            let next = s.spawn(|| ask(port, "POST", "/v1/frame", &ordinary).expect("an answer"));
            let (status, said) = first.join().unwrap();
            // (A check draws it small.)
            if path != "/v1/check" {
                assert!(
                    status == 413 && said.contains("\"limit\":\"memory\""),
                    "{status} {said}"
                );
                assert!(said.contains("stopped before the server runs out of memory"), "{said}");
            }
            assert_eq!(next.join().unwrap().0, 200);
        });
    }
    let most = held();
    assert!(most <= MB, "it held {most} MiB of {MB}");
}
