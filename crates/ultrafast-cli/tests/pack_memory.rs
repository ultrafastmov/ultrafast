//! While a film uses packs the program holds only so much memory, and stops
//! cleanly at more; any other film is held to nothing.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use std::path::PathBuf;
use std::process::{Command, Output};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("ultrafast-packmemory-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let d = Dir(d);
        d.write(
            "packs/toys/1.0.0/pack.json",
            r#"{"pack": 1, "name": "toys", "version": "1.0.0", "title": "Toys", "about": "x", "license": "CC0-1.0"}"#,
        );
        d.write(
            "packs/toys/1.0.0/parts/ball.json",
            r#"{"about": "a ball", "nodes": {"b": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}}, "output": "b"}"#,
        );
        let film = |packs: &str, op: &str, own: &str| {
            format!(
                r#"{{"version": 1, "format": {{"width": 64, "height": 64, "fps": 30, "duration": 1}}, "packs": {packs}, "components": {{{own}}},
                    "nodes": {{"a": {{"op": "{op}"}}}}, "output": "a"}}"#
            )
        };
        d.write("packed.json", &film(r#"{"toys": "1.0.0"}"#, "toys:ball", ""));
        d.write(
            "plain.json",
            &film(
                "{}",
                "ball",
                r#""ball": {"nodes": {"b": {"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}}, "output": "b"}"#,
            ),
        );
        d
    }

    fn write(&self, name: &str, text: &str) {
        let p = self.0.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    /// `n` films that each take a lot (on a driver that runs on the CPU: more
    /// than 100 MB), of a part that is many soft shapes.
    fn large_films(&self, n: usize) -> Vec<String> {
        let mut nodes = String::new();
        let mut layers = Vec::new();
        for i in 0..20 {
            let (x, y) = (60 + i * 20, 40 + i * 7);
            nodes += &format!(
                r##""s{i}": {{"op": "path", "params": {{"d": "M0 0H900V700H0Z", "position": [{x}, {y}], "color": "#{:06x}"}}}},"##,
                i * 791_907 % 0xffffff
            );
            nodes += &format!(
                r#""b{i}": {{"op": "blur", "params": {{"radius": {}}}, "inputs": {{"source": "s{i}"}}}},"#,
                12 + i
            );
            layers.push(format!("\"b{i}\""));
        }
        let part = format!(
            r#"{{"about": "soft shapes", "bounds": [0, 0, 1900, 1000], "params": {{"turn": 0}}, "output": "t",
                "nodes": {{{nodes} "o": {{"op": "over", "inputs": [{}]}},
                    "t": {{"op": "transform", "params": {{"rotation": "$turn"}}, "inputs": {{"source": "o"}}}}}}}}"#,
            layers.join(",")
        );
        // (Beside the films, and where a server looks.)
        let about = std::fs::read_to_string(self.0.join("packs/toys/1.0.0/pack.json")).unwrap();
        for packs in ["packs", "data/packs"] {
            self.write(&format!("{packs}/toys/1.0.0/pack.json"), &about);
            self.write(&format!("{packs}/toys/1.0.0/parts/soft.json"), &part);
        }
        let film = |k: usize| {
            let name = format!("large{k}.json");
            let film = format!(
                r#"{{"version": 1, "format": {{"width": 1920, "height": 1080, "fps": 30, "duration": 1}}, "packs": {{"toys": "1.0.0"}},
                    "nodes": {{"a": {{"op": "toys:soft", "params": {{"turn": {k}}}}}}}, "output": "a"}}"#
            );
            self.write(&name, &film);
            name
        };
        (0..n).map(film).collect()
    }

    /// The program with a limit on what it may hold while a film uses packs.
    fn command(&self, args: &[&str], limit: &str) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ultrafast"));
        c.args(args)
            .current_dir(&self.0)
            .env("ULTRAFAST_DATA", self.0.join("data"))
            .env("ULTRAFAST_PACK_MEMORY_MB", limit)
            .env_remove("ULTRAFAST_PACKS");
        c
    }

    /// Runs it. (It sees no GPU: what is asked here comes before any drawing.
    /// The loader takes VK_DRIVER_FILES before VK_ICD_FILENAMES, and adds
    /// what VK_ADD_DRIVER_FILES names.)
    fn run(&self, args: &[&str], limit: &str) -> Output {
        self.command(args, limit)
            .env("VK_ICD_FILENAMES", "/none")
            .env("VK_DRIVER_FILES", "/none")
            .env_remove("VK_ADD_DRIVER_FILES")
            .env("CUDA_VISIBLE_DEVICES", "-1")
            .output()
            .unwrap()
    }

    /// What is in it, but for the program's own data.
    fn names(&self) -> Vec<String> {
        let all = std::fs::read_dir(&self.0).unwrap().flatten();
        let mut names: Vec<String> = all
            .map(|f| f.file_name().to_string_lossy().into_owned())
            .filter(|n| n != "data")
            .collect();
        names.sort();
        names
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

/// One test per way in: every command that takes a film.
#[test]
fn only_films_that_use_packs_are_held_to_a_limit() {
    let d = Dir::new("held");
    d.write(
        "edits.json",
        r#"[{"edit": "set_param", "node": "a", "param": "opacity", "value": 0.5}]"#,
    );
    d.write("steps.json", "[]");
    d.write("rows.json", r#"[{"a.opacity": 0.5}]"#);
    let held = |o: &Output| said(o).contains("stopped before the computer runs out of memory");
    let films = [
        &["check"][..],
        &["plan"],
        &["render", "--out", "x.png"],
        &["sheet", "--out", "x.png"],
        &["record", "steps.json", "x.mp4"],
        &["review"],
        &["frames", "--out-dir", "frames"],
        &["edit", "edits.json", "--out", "x.json"],
        &["inspect"],
        &["profile"],
        &["estimate"],
        &["bench"],
        &["export", "--out", "x.mp4"],
        &["export", "--out", "y.mp4", "--workers", "2"],
        &["batch", "--data", "rows.json", "--out", "x-{row}.mp4"],
        &["live", "--headless", "--port", "0"],
        &["match-font", "x.mp4", "--node", "a"],
        &["pack", "freeze"],
    ];
    let before = d.names();
    for args in films {
        let at = 1 + (args[0] == "pack") as usize;
        let with = |film: &'static str| -> Vec<&str> { [&args[..at], &[film], &args[at..]].concat() };
        let o = d.run(&with("packed.json"), "1");
        assert!(
            held(&o) && o.status.code() == Some(1),
            "{args:?}: {:?} {}",
            o.status,
            said(&o)
        );
        assert!(said(&o).contains("it may hold 0.0 GiB") && said(&o).contains("ULTRAFAST_PACK_MEMORY_MB"));
        // The same limit, a film without packs. (A player would play on, and
        // `uf pack` works with packs whatever the film.)
        if !["live", "pack"].contains(&args[0]) {
            assert!(!held(&d.run(&with("plain.json"), "1")), "{args:?}");
        }
        let _ = std::fs::remove_dir_all(d.0.join("frames"));
        for f in d.names().into_iter().filter(|f| !before.contains(f)) {
            assert!(!f.contains("mp4"), "{args:?} leaves {f}");
            let _ = std::fs::remove_file(d.0.join(f));
        }
    }
    // (With a GPU, or a driver in its place.)
    let o = d.command(&["warm", "packed.json"], "1").output().unwrap();
    let no_gpu = said(&o).contains("no GPU") || said(&o).contains("Vulkan");
    assert!(no_gpu || held(&o) && o.status.code() == Some(1), "{}", said(&o));
    let o = d.run(&["pack", "check", "packs/toys/1.0.0"], "1");
    assert!(held(&o) && o.status.code() == Some(1), "{}", said(&o));
    // A film with packs that fits. Frozen, it is a film without packs.
    assert!(!held(&d.run(&["check", "packed.json"], "100000")));
    assert!(
        d.run(&["pack", "freeze", "packed.json", "--out", "frozen.json"], "100000")
            .status
            .success()
    );
    assert!(!held(&d.run(&["check", "frozen.json"], "1")));
}

/// A program an agent drives, and what it is asked.
struct Agent {
    child: std::process::Child,
    to: Option<std::process::ChildStdin>,
    from: std::io::Lines<std::io::BufReader<std::process::ChildStdout>>,
    id: u32,
}

impl Agent {
    /// (None: there is no GPU here, or a driver in its place, so no film is
    /// loaded.)
    fn new(d: &Dir, limit: &str) -> Option<Agent> {
        use std::io::BufRead;
        let mut child = d
            .command(&["mcp"], limit)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let to = child.stdin.take();
        let from = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
        let mut a = Agent { child, to, from, id: 0 };
        a.ask(
            "initialize",
            serde_json::json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}),
        );
        let plain = a.check(d, "plain.json");
        (!plain.to_string().contains("no GPU")).then_some(a)
    }

    fn ask(&mut self, method: &str, params: serde_json::Value) -> serde_json::Value {
        use std::io::Write;
        self.id += 1;
        let line = serde_json::json!({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params});
        writeln!(self.to.as_mut().unwrap(), "{line}").unwrap();
        let answer = self.from.next().expect("an answer").unwrap();
        let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
        assert_eq!(answer["id"], self.id);
        answer
    }

    fn tool(&mut self, d: &Dir, tool: &str, film: &str, more: serde_json::Value) -> serde_json::Value {
        let mut arguments = serde_json::json!({"path": d.0.join(film)});
        arguments
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        self.ask("tools/call", serde_json::json!({"name": tool, "arguments": arguments}))
    }

    fn check(&mut self, d: &Dir, film: &str) -> serde_json::Value {
        self.tool(d, "ultrafast_check", film, serde_json::json!({}))
    }

    fn runs(&mut self) -> bool {
        self.child.try_wait().unwrap().is_none()
    }

    /// A picture of it.
    fn drawn(&mut self, d: &Dir, film: &str) -> String {
        let answer = self.tool(d, "ultrafast_frame", film, serde_json::json!({"at": 0.5}));
        assert!(!is_held(&answer), "{film}: {answer}");
        let of = |c: &serde_json::Value| c["data"].as_str().map(String::from);
        let content = answer["result"]["content"]
            .as_array()
            .unwrap_or_else(|| panic!("{film}: {answer}"));
        content
            .iter()
            .find_map(of)
            .unwrap_or_else(|| panic!("{film}: {answer}"))
    }
}

/// The most megabytes a program has held, or what it holds now (`VmHWM:`,
/// `VmRSS:`).
fn held(child: &std::process::Child, key: &str) -> u64 {
    let all = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap();
    let line = all.lines().find_map(|l| l.strip_prefix(key)).unwrap();
    line.trim().trim_end_matches(" kB").trim().parse::<u64>().unwrap() / 1024
}

impl Drop for Agent {
    fn drop(&mut self) {
        drop(self.to.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn is_held(answer: &serde_json::Value) -> bool {
    answer
        .to_string()
        .contains("stopped before the computer runs out of memory")
}

/// An agent is told why its call failed, and the program goes on: with films
/// that use no packs, and with what does.
#[test]
fn an_agents_call_fails_alone() {
    let d = Dir::new("mcp");
    let Some(mut a) = Agent::new(&d, "1") else { return };
    let tools = [
        ("ultrafast_check", serde_json::json!({})),
        ("ultrafast_frame", serde_json::json!({"at": 0.5})),
        ("ultrafast_sheet", serde_json::json!({"count": 2})),
        ("ultrafast_review", serde_json::json!({})),
        ("ultrafast_inspect", serde_json::json!({"at": 0.5})),
        ("ultrafast_profile", serde_json::json!({})),
        ("ultrafast_estimate", serde_json::json!({})),
        (
            "ultrafast_edit",
            serde_json::json!({"edits": [{"edit": "set_param", "node": "a", "param": "scale", "value": 2}]}),
        ),
        ("ultrafast_export", serde_json::json!({"out": "x.mp4"})),
        ("ultrafast_batch", serde_json::json!({"rows": [{"a.scale": 1}]})),
    ];
    for (tool, more) in &tools {
        // (An edit reads no more than the film: there is nothing to hold.)
        let draws = *tool != "ultrafast_edit";
        let answer = a.tool(&d, tool, "packed.json", more.clone());
        assert_eq!(is_held(&answer), draws, "{tool}: {answer}");
        assert!(a.runs(), "{tool}");
        let answer = a.tool(&d, "ultrafast_frame", "plain.json", serde_json::json!({"at": 0.5}));
        assert!(
            !is_held(&answer) && answer["error"].is_null() && answer["result"]["isError"] != true,
            "after {tool}: {answer}"
        );
    }
    assert!(
        d.names().iter().all(|n| !n.contains("mp4") && !n.contains("partial")),
        "{:?}",
        d.names()
    );
}

/// After a film with packs was worked on, and stays open, a large film without
/// packs takes what it takes; and the next with packs is held again.
#[test]
fn a_film_without_packs_is_never_held() {
    let d = Dir::new("plain");
    // What the program holds with both open. (Their kernels compiled and kept
    // on disk first: a program that compiles them holds far more while it
    // does, and the one below finds them there.)
    let Some(mut a) = Agent::new(&d, "100000") else { return };
    assert!(!is_held(&a.check(&d, "packed.json")));
    drop(a);
    let mut a = Agent::new(&d, "100000").unwrap();
    assert!(!is_held(&a.check(&d, "packed.json")));
    let limit = held(&a.child, "VmHWM:") + 60;
    drop(a);
    // A film whose words alone are more than is left to the limit.
    let words = "Lorem ipsum dolor sit amet. ".repeat(6_000_000);
    d.write(
        "large.json",
        &format!(
            r#"{{"version": 1, "format": {{"width": 64, "height": 64, "fps": 30, "duration": 1}}, "meta": {{"words": "{words}"}},
                "nodes": {{"a": {{"op": "solid"}}}}, "output": "a"}}"#
        ),
    );
    let mut a = Agent::new(&d, &limit.to_string()).unwrap();
    assert!(!is_held(&a.check(&d, "packed.json")), "{limit} MiB");
    for _ in 0..3 {
        let answer = a.check(&d, "large.json");
        assert!(!is_held(&answer) && answer["error"].is_null(), "{answer}");
        assert!(a.runs());
        let most = held(&a.child, "VmHWM:");
        assert!(most > limit, "{most} of {limit} MiB");
        assert!(!is_held(&a.tool(
            &d,
            "ultrafast_frame",
            "plain.json",
            serde_json::json!({"at": 0.5})
        )));
    }
}

/// Every film has all of the limit, whatever other films keep in the program:
/// one after another, and back again.
#[test]
fn an_agents_films_are_each_held_alone() {
    let d = Dir::new("many");
    let films = d.large_films(4);
    // (Its kernels first, compiled and kept on disk: a program that compiles
    // them holds far more while it does, and the programs below find them
    // there. So what a film takes is measured as they find it, and on a card
    // too, a film is drawn alike each time.)
    let Some(mut a) = Agent::new(&d, "100000") else { return };
    a.drawn(&d, &films[0]);
    drop(a);
    let mut a = Agent::new(&d, "100000").unwrap();
    let before = held(&a.child, "VmRSS:");
    let first = a.drawn(&d, &films[0]);
    let (most, kept) = (
        held(&a.child, "VmHWM:"),
        held(&a.child, "VmRSS:").saturating_sub(before),
    );
    drop(a);
    // A film fits, and two beside one another don't (on a driver that runs on
    // the CPU: a card has its pictures in memory of its own).
    let limit = most + 100;
    let mut a = Agent::new(&d, &limit.to_string()).unwrap();
    let mut seen = Vec::new();
    for round in 0..2 {
        for (k, film) in films.iter().enumerate() {
            let picture = a.drawn(&d, film);
            assert!(round == 0 || seen[k] == picture, "{film}");
            seen.push(picture);
            assert!(
                held(&a.child, "VmRSS:") <= limit,
                "{film}: {} of {limit} MiB, {kept} kept",
                held(&a.child, "VmRSS:")
            );
        }
    }
    assert!(seen[0] == first && seen[0] != seen[1]);
    // One that takes more than the limit by itself fails, and the others are
    // drawn after it.
    let small = Agent::new(&d, &(before + kept / 2).to_string());
    if kept > 100 {
        let mut a = small.unwrap();
        for _ in 0..2 {
            let answer = a.tool(&d, "ultrafast_frame", &films[0], serde_json::json!({"at": 0.5}));
            assert!(is_held(&answer), "{answer}");
            a.drawn(&d, "plain.json");
        }
        assert!(a.runs());
    }
}

/// A server that others' films are on, and what it is asked.
struct Server {
    child: std::process::Child,
    port: u16,
}

impl Server {
    /// (None: there is no GPU here, or a driver in its place.)
    fn new(d: &Dir, limit: &str) -> Option<Server> {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = d
            .command(&["serve", "--host", "127.0.0.1", "--port", &port.to_string()], limit)
            .env("ULTRAFAST_AUTH", "none")
            .env("ULTRAFAST_INPUT_CACHE", d.0.join("data/inputs"))
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let s = Server { child, port };
        let begun = std::time::Instant::now();
        loop {
            match s.ask("GET", "/v1/health", "") {
                Some((200, _)) => return Some(s),
                // (It said that it can't draw.)
                Some((_, body)) if body.contains("\"ok\":false") => return None,
                _ => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
            assert!(begun.elapsed().as_secs() < 120, "the server never came");
        }
    }

    fn ask(&self, method: &str, path: &str, body: &str) -> Option<(u16, String)> {
        use std::io::{Read, Write};
        let mut to = std::net::TcpStream::connect(("127.0.0.1", self.port)).ok()?;
        to.set_read_timeout(Some(std::time::Duration::from_secs(120))).unwrap();
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n\
             Accept: application/json, text/event-stream\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        to.write_all(head.as_bytes()).ok()?;
        to.write_all(body.as_bytes()).ok()?;
        let mut said = Vec::new();
        to.read_to_end(&mut said).ok()?;
        let said = String::from_utf8_lossy(&said).into_owned();
        let status = said.split_whitespace().nth(1)?.parse().ok()?;
        Some((status, said))
    }

    /// Asks for something of a film.
    fn film(&self, d: &Dir, path: &str, film: &str, more: serde_json::Value) -> (u16, String) {
        let document: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.0.join(film)).unwrap()).unwrap();
        let mut body = serde_json::json!({"document": document});
        body.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        self.ask("POST", path, &body.to_string())
            .unwrap_or_else(|| panic!("{path} {film}: no answer"))
    }

    /// The same, as an agent asks for it.
    fn tool(&self, d: &Dir, tool: &str, film: &str, more: serde_json::Value) -> (u16, String) {
        let document: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(d.0.join(film)).unwrap()).unwrap();
        let mut arguments = serde_json::json!({"document": document});
        arguments
            .as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        let call = serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}});
        self.ask("POST", "/mcp", &call.to_string())
            .unwrap_or_else(|| panic!("{tool} {film}: no answer"))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// On a server only the request whose film takes too much fails: every way a
/// film comes in, and whatever is asked besides.
#[test]
fn a_servers_request_fails_alone() {
    let d = Dir::new("serve");
    d.write(
        "data/packs/toys/1.0.0/pack.json",
        &std::fs::read_to_string(d.0.join("packs/toys/1.0.0/pack.json")).unwrap(),
    );
    d.write(
        "data/packs/toys/1.0.0/parts/ball.json",
        &std::fs::read_to_string(d.0.join("packs/toys/1.0.0/parts/ball.json")).unwrap(),
    );
    let Some(s) = Server::new(&d, "1") else { return };
    let held = "stopped before the computer runs out of memory";
    let fine = || {
        let (status, _) = s.film(&d, "/v1/frame", "plain.json", serde_json::json!({"at": 0.5}));
        assert_eq!(status, 200);
    };
    fine();
    for (path, more) in [
        ("/v1/render", serde_json::json!({"output": {"inline": true}})),
        ("/v1/render", serde_json::json!({})),
        ("/v1/frame", serde_json::json!({"at": 0.5})),
        ("/v1/sheet", serde_json::json!({"count": 2})),
        ("/v1/review", serde_json::json!({})),
        ("/v1/estimate", serde_json::json!({})),
    ] {
        let (status, said) = s.film(&d, path, "packed.json", more);
        assert!(
            status == 413 && said.contains(held) && said.contains("pack_memory"),
            "{path}: {status} {said}"
        );
        fine();
    }
    // (A check says what is wrong with a film.)
    let (status, said) = s.film(&d, "/v1/check", "packed.json", serde_json::json!({}));
    assert!(
        status == 200 && said.contains(held) && said.contains("\"ok\":false"),
        "{status} {said}"
    );
    for (tool, more) in [
        ("ultrafast_check", serde_json::json!({})),
        ("ultrafast_frame", serde_json::json!({"at": 0.5})),
        ("ultrafast_sheet", serde_json::json!({"count": 2})),
        ("ultrafast_review", serde_json::json!({})),
        ("ultrafast_inspect", serde_json::json!({"at": 0.5})),
        ("ultrafast_profile", serde_json::json!({})),
        ("ultrafast_estimate", serde_json::json!({})),
        ("ultrafast_export", serde_json::json!({})),
        ("ultrafast_batch", serde_json::json!({"rows": [{"a.scale": 1}]})),
    ] {
        let (status, said) = s.tool(&d, tool, "packed.json", more);
        assert!(status == 200 && said.contains(held), "{tool}: {status} {said}");
        fine();
    }
    // Several at once: each for itself.
    std::thread::scope(|all| {
        for k in 0..12 {
            let (s, d) = (&s, &d);
            all.spawn(move || {
                let packed = k % 2 == 0;
                let film = if packed { "packed.json" } else { "plain.json" };
                let (status, said) = s.film(d, "/v1/frame", film, serde_json::json!({"at": 0.5}));
                assert_eq!(
                    (status, said.contains(held)),
                    if packed { (413, true) } else { (200, false) }
                );
            });
        }
    });
    // And its other limits are as they were.
    d.write(
        "long.json",
        &std::fs::read_to_string(d.0.join("plain.json"))
            .unwrap()
            .replace("\"duration\": 1", "\"duration\": 1000000"),
    );
    let (status, said) = s.film(&d, "/v1/render", "long.json", serde_json::json!({}));
    assert!(status == 413 && said.contains("duration_s"), "{status} {said}");
}

/// And on a server: what a film left is given back before the next one.
#[test]
fn a_servers_films_are_each_held_alone() {
    let d = Dir::new("servemany");
    let films = d.large_films(3);
    let at = serde_json::json!({"t": 0.5});
    // (Its kernels compiled and kept on disk first, as for an agent's films:
    // a server that compiles them would set the limit far too high.)
    let Some(s) = Server::new(&d, "100000") else { return };
    assert_eq!(s.film(&d, "/v1/frame", &films[0], at.clone()).0, 200);
    drop(s);
    let s = Server::new(&d, "100000").unwrap();
    let before = held(&s.child, "VmRSS:");
    assert_eq!(s.film(&d, "/v1/frame", &films[0], at.clone()).0, 200);
    let most = held(&s.child, "VmHWM:");
    drop(s);
    let limit = most + 100;
    let s = Server::new(&d, &limit.to_string()).unwrap();
    for _ in 0..2 {
        for film in &films {
            let (status, said) = s.film(&d, "/v1/frame", film, at.clone());
            assert!(
                status == 200,
                "{film}: {status} {}",
                said.lines().last().unwrap_or_default()
            );
            assert!(s.film(&d, "/v1/frame", "plain.json", at.clone()).0 == 200);
            // (A part of what it took: kernels, and what is kept for speed.)
            let now = held(&s.child, "VmRSS:");
            assert!(
                now < before + (most - before) / 2 + 100,
                "{film}: {now} MiB, {before} before, {most} at most"
            );
        }
    }
}

/// Runs it to its end: whether it succeeded, what it said, and the most
/// megabytes it was seen to hold.
fn watched(c: &mut Command, d: &Dir) -> (bool, String, u64) {
    let log = d.0.join("said.txt");
    let mut child = c
        .stdout(std::process::Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    let mut most = 0;
    while child.try_wait().unwrap().is_none() {
        let status = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap_or_default();
        let kb = status
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .map(|l| l.trim().trim_end_matches(" kB").trim().parse::<u64>().unwrap_or(0));
        most = most.max(kb.unwrap_or(0) / 1024);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let ok = child.wait().unwrap().success();
    (ok, std::fs::read_to_string(&log).unwrap(), most)
}

/// The workers of an export that would hold more together than a film with
/// packs may make room for each other (they begin one by one, wait, or one
/// stops), and the film is drawn; only one that a worker alone can't draw in
/// what it may hold is refused, leaving nothing behind.
#[test]
fn an_exports_workers_make_room_for_each_other() {
    let d = Dir::new("workers");
    let film = d.large_films(1).remove(0);
    // (Into a folder of frames: a video is encoded in pieces that start at its
    // key frames, and so few frames are one piece, which one worker draws.)
    let export = |workers: &str, limit: &str, out: &str| {
        let out = format!("{out}/");
        let args = ["export", &film, "--out", &out, "--to", "0.4", "--workers", workers];
        watched(&mut d.command(&args, limit), &d)
    };
    // (Its kernels first, compiled and kept on disk.)
    let (ok, said, _) = export("1", "100000", "warm");
    // (With a GPU, or a driver in its place.)
    if !ok && (said.contains("no GPU") || said.contains("Vulkan")) {
        return;
    }
    assert!(ok, "{said}");
    let (ok, said, one) = export("1", "100000", "one");
    assert!(ok, "{said}");
    let (ok, said, four) = export("4", "100000", "four");
    assert!(ok, "{said}");
    // On a card, workers hold little of the computer's memory: nothing to show.
    if four < one * 2 {
        return;
    }
    for limit in [(one + four) / 2, one * 3 / 2, one * 5 / 4] {
        let out = format!("near{limit}");
        let (ok, said, most) = export("4", &limit.to_string(), &out);
        assert!(
            ok && !said.contains("stopped before"),
            "{limit} MiB (one {one}, four {four}): {said}"
        );
        assert!(most <= limit + 16, "held {most} MiB of {limit}");
        assert_eq!(std::fs::read_dir(d.0.join(&out)).map_or(0, |f| f.count()), 12);
    }
    let (ok, said, _) = export("4", &(one / 2).to_string(), "small");
    assert!(
        !ok && said.contains("stopped before the computer runs out of memory"),
        "{said}"
    );
    // (No frame of it; the folder named for them may be left, empty.)
    assert_eq!(std::fs::read_dir(d.0.join("small")).map_or(0, |f| f.count()), 0);
}

/// A sheet of a film whose shots each take a lot, one after another, is drawn
/// under a limit that holds one shot and not all of them: what a shot no
/// longer seen keeps is let go of. (A driver that runs on the CPU never says
/// its GPU is full, so it was kept until the film was refused.)
#[test]
fn shots_no_longer_seen_make_room() {
    let d = Dir::new("shots");
    d.large_films(1);
    let k = 4;
    let nodes: Vec<String> = (0..k)
        .map(|i| format!(r#""p{i}": {{"op": "toys:soft", "params": {{"turn": {}}}}}"#, i * 7))
        .collect();
    let items: Vec<String> = (0..k)
        .map(|i| format!(r#"{{"id": "s{i}", "source": "p{i}", "duration": 1}}"#))
        .collect();
    d.write(
        "shots.json",
        &format!(
            r#"{{"version": 1, "format": {{"width": 1920, "height": 1080, "fps": 30, "duration": {k}}}, "packs": {{"toys": "1.0.0"}},
                "nodes": {{{}, "film": {{"op": "sequence", "items": [{}]}}}}, "output": "film"}}"#,
            nodes.join(", "),
            items.join(", ")
        ),
    );
    let sheet = |at: &str, limit: &str, out: &str| {
        watched(
            &mut d.command(&["sheet", "shots.json", "--at", at, "--out", out], limit),
            &d,
        )
    };
    let every = "0.5,1.5,2.5,3.5";
    // (Its kernels first, compiled and kept on disk.)
    let (ok, said, _) = sheet(every, "100000", "warm.png");
    // (With a GPU, or a driver in its place.)
    if !ok && (said.contains("no GPU") || said.contains("Vulkan")) {
        return;
    }
    assert!(ok, "{said}");
    let (ok, said, one) = sheet("0.5", "100000", "one.png");
    assert!(ok, "{said}");
    let (ok, said, all) = sheet(every, "100000", "all.png");
    assert!(ok, "{said}");
    // On a card, shots hold little of the computer's memory: nothing to show.
    if all < one * 2 {
        return;
    }
    for limit in [(one + all) / 2, one * 3 / 2] {
        let out = format!("near{limit}.png");
        let (ok, said, most) = sheet(every, &limit.to_string(), &out);
        assert!(
            ok && !said.contains("stopped before"),
            "{limit} MiB (one {one}, all {all}): {said}"
        );
        assert!(most <= limit + 16, "held {most} MiB of {limit}");
        assert!(d.0.join(&out).exists());
    }
}
