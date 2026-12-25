//! What an agent does through MCP: look, change and look again, and an
//! export that is waited for a while at a time.
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

mod common;

use common::*;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::time::{Duration, Instant};

struct Server {
    child: Child,
    to: ChildStdin,
    from: BufReader<ChildStdout>,
    id: u64,
}

impl Server {
    fn start(s: &Scratch) -> Server {
        let mut child = s
            .uf(&["mcp"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let (to, from) = (child.stdin.take().unwrap(), child.stdout.take().unwrap());
        let mut server = Server {
            child,
            to,
            from: BufReader::new(from),
            id: 0,
        };
        server.ask(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}),
        );
        server.tell(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        server
    }

    fn tell(&mut self, v: Value) {
        writeln!(self.to, "{v}").unwrap();
        self.to.flush().unwrap();
    }

    fn ask(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        let id = self.id;
        self.tell(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        loop {
            let mut line = String::new();
            assert!(self.from.read_line(&mut line).unwrap() > 0, "the server is gone");
            let v: Value = serde_json::from_str(&line).unwrap();
            if v["id"] == id {
                return v;
            }
        }
    }

    /// What a tool says, how many images it shows, and whether it failed.
    fn call(&mut self, tool: &str, args: Value) -> (String, usize, bool) {
        let v = self.ask("tools/call", json!({"name": tool, "arguments": args}));
        let content = v["result"]["content"].as_array().unwrap_or_else(|| panic!("{v}"));
        let texts: Vec<&str> = content.iter().filter_map(|c| c["text"].as_str()).collect();
        let images = content.iter().filter(|c| c["type"] == "image").count();
        (texts.join("\n"), images, v["result"]["isError"] == true)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn an_agent_looks_changes_and_looks_again() {
    let s = Scratch::new("mcp-look");
    s.film(&shots(&["#c03030", "#30c030", "#3030c0"]));
    let path = s.path("film.json");
    let mut m = Server::start(&s);
    let (said, images, failed) = m.call("ultrafast_look", json!({"path": path}));
    assert!(!failed && images == 1 && said.contains("3 shots, 6 s"), "{said}");
    let edit = json!({"path": path, "look": true,
        "edits": [{"edit": "set_param", "node": "ground1", "param": "color", "value": "#ff80ff"}]});
    let (said, images, failed) = m.call("ultrafast_edit", edit);
    assert!(!failed, "{said}");
    assert!(images == 1 && said.contains("s1 looks different"), "{said}");
    let (said, images, _) = m.call("ultrafast_look", json!({"path": path, "changed": true}));
    assert!(images == 0 && said.contains("Nothing has changed"), "{said}");
    let (said, images, _) = m.call(
        "ultrafast_look",
        json!({"path": path, "shot": "s2", "motion": [0.5, 0.5]}),
    );
    assert!(images == 1 && said.contains("Moves most"), "{said}");
    let (said, _, failed) = m.call("ultrafast_look", json!({"path": path, "shot": "nothing"}));
    assert!(failed && said.contains("no shot `nothing`"), "{said}");
}

#[test]
fn an_agent_waits_for_an_export_a_while_at_a_time() {
    let s = Scratch::new("mcp-export");
    let film = json!({"version": 1, "format": {"width": 1280, "height": 720, "fps": 60, "duration": 30}, "output": "film",
        "nodes": {
            "ground": {"op": "noise", "params": {"evolution": {"expr": "t"}}},
            "soft": {"op": "blur", "inputs": {"source": "ground"}, "params": {"radius": 24}},
            "film": {"op": "wave", "inputs": {"source": "soft"}, "params": {"amplitude": 6}}}});
    s.film(&film);
    let mut m = Server::start(&s);
    let ask = |wait: f64| json!({"path": s.path("film.json"), "out": s.path("out.mp4"), "wait": wait});
    let t0 = Instant::now();
    let (said, _, failed) = m.call("ultrafast_export", ask(0.0));
    assert!(!failed && said.contains("Still rendering"), "{said}");
    assert!(t0.elapsed() < Duration::from_secs(10));
    // The other tools work meanwhile.
    let (said, _, failed) = m.call("ultrafast_check", json!({"path": s.path("film.json")}));
    assert!(!failed, "{said}");
    // Not with other settings at the same time.
    let mut other = ask(0.0);
    other["crf"] = json!(30);
    let (said, _, failed) = m.call("ultrafast_export", other);
    assert!(failed && said.contains("with other settings"), "{said}");
    // Stopped, and gone on with.
    let mut stop = ask(0.0);
    stop["stop"] = json!(true);
    let (said, _, failed) = m.call("ultrafast_export", stop);
    assert!(!failed && said.contains("stopped"), "{said}");
    assert!(!s.path("out.mp4").exists());
    // A while at a time, as an agent waits: on a driver that runs on the CPU
    // (CI's runners) the rest takes more than one wait.
    let mut waits = 0;
    let said = loop {
        let (said, _, failed) = m.call("ultrafast_export", ask(60.0));
        assert!(!failed, "{said}");
        waits += 1;
        if !said.contains("Still rendering") || waits == 10 {
            break said;
        }
        assert!(said.contains("/1800 frames"), "{said}");
    };
    assert!(said.contains("exported 1800 frames"), "after {waits} waits: {said}");
    assert!(s.path("out.mp4").exists());
}
