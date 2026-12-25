//! A server that has to end answers everything that waits for it, at once.
//! (For the whole process: a file of its own.)

ultrafast_test_cache::own!();

use std::io::{Read, Write};
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};
use ultrafast_service::config::Config;
use ultrafast_service::server::{self, Handle, HttpRequest, HttpResponse, Mount, Options};

/// Keeps the GPU for a long time.
struct Slow(std::sync::Mutex<std::sync::mpsc::Sender<()>>);

impl Mount for Slow {
    fn claims(&self, _: &str, path: &str) -> bool {
        path == "/slow"
    }

    fn handle(&self, _: &HttpRequest, svc: &Handle) -> HttpResponse {
        let film = serde_json::json!({"version": 1, "format": {"width": 8, "height": 8, "fps": 30, "duration": 1},
            "nodes": {"a": {"op": "solid"}}, "output": "a"});
        let begun = self.0.lock().unwrap().clone();
        let done = svc.with_renderer("local", film, move |_, _| {
            begun.send(()).unwrap();
            std::thread::sleep(Duration::from_secs(20));
            Ok(())
        });
        let (status, body) = match done {
            Ok(()) => (200, String::new()),
            Err(e) => (e.status, e.message),
        };
        HttpResponse {
            status,
            headers: Vec::new(),
            body: body.into_bytes(),
        }
    }
}

fn ask(at: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut to = std::net::TcpStream::connect(at).unwrap();
    to.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    to.write_all(head.as_bytes()).unwrap();
    let mut said = Vec::new();
    to.read_to_end(&mut said).unwrap();
    let said = String::from_utf8_lossy(&said).into_owned();
    (said.split_whitespace().nth(1).unwrap().parse().unwrap(), said)
}

#[test]
fn whatever_waits_is_answered() {
    let root = std::env::temp_dir().join(format!("ultrafast-ending-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    // SAFETY: before any thread of this program.
    unsafe {
        std::env::set_var("ULTRAFAST_AUTH", "none");
        std::env::set_var("ULTRAFAST_DATA", &root);
        std::env::set_var("ULTRAFAST_INPUT_CACHE", root.join("inputs"));
        std::env::set_var("ULTRAFAST_BIND", "127.0.0.1");
        std::env::set_var("PORT", "0");
    }
    let cfg = Config::from_env().unwrap();
    let ((listens, at), (begun, begins)) = (channel(), channel());
    let options = Options {
        mounts: vec![Arc::new(Slow(std::sync::Mutex::new(begun)))],
        on_listen: Some(Box::new(move |a| listens.send(a).unwrap())),
    };
    std::thread::spawn(move || server::run(cfg, options).unwrap());
    let at: SocketAddr = at.recv_timeout(Duration::from_secs(60)).unwrap();
    let start = Instant::now();
    while ask(at, "GET", "/v1/health", "").0 != 200 {
        // (No GPU here, nor a driver in its place.)
        if ask(at, "GET", "/v1/health", "").1.contains("\"ok\":false") {
            return;
        }
        assert!(start.elapsed().as_secs() < 60);
        std::thread::sleep(Duration::from_millis(50));
    }
    let film = r#"{"document": {"version": 1, "format": {"width": 8, "height": 8, "fps": 30, "duration": 1}, "nodes": {"a": {"op": "solid"}}, "output": "a"}}"#;
    std::thread::scope(|all| {
        let drawing = all.spawn(|| ask(at, "GET", "/slow", ""));
        begins.recv_timeout(Duration::from_secs(60)).unwrap();
        let waiting: Vec<_> = (0..20)
            .map(|_| all.spawn(|| ask(at, "POST", "/v1/frame", film)))
            .collect();
        std::thread::sleep(Duration::from_millis(300));
        let begun = Instant::now();
        server::end_all("the memory is full");
        assert!(begun.elapsed() < Duration::from_secs(1), "{:?}", begun.elapsed());
        for one in waiting.into_iter().chain([drawing]) {
            let (status, said) = one.join().unwrap();
            assert!(
                status == 503 && said.contains("the server is stopping"),
                "{status} {said}"
            );
        }
        assert!(begun.elapsed() < Duration::from_secs(2), "{:?}", begun.elapsed());
        // And whatever comes now.
        assert_eq!(ask(at, "POST", "/v1/frame", film).0, 503);
    });
    let _ = std::fs::remove_dir_all(&root);
}
