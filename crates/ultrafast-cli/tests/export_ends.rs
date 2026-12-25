//! However an export ends, the file asked for is whole or not there (or
//! what it was before), and one that hadn't got far leaves nothing lying
//! about: interrupted, its reader gone, its output never read, out of
//! memory. (What others keep to go on from: export_resume.rs.)
#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str, size: [u32; 2], seconds: f64) -> Scratch {
        let dir = std::env::temp_dir().join(format!("ultrafast-ends-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let film = json!({
            "version": 1,
            "format": {"width": size[0], "height": size[1], "fps": 60, "duration": seconds},
            "output": "wave",
            "nodes": {
                "ground": {"op": "noise", "params": {"evolution": {"expr": "t"}}},
                "soft": {"op": "blur", "inputs": {"source": "ground"}, "params": {"radius": 3}},
                "wave": {"op": "wave", "inputs": {"source": "soft"}, "params": {"amplitude": 4}},
                "tone": {"op": "audio", "params": {"src": "tone.wav"}}
            }
        });
        std::fs::write(dir.join("film.json"), film.to_string()).unwrap();
        // (Without ffmpeg there is nothing to test.)
        let _ = Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i", "sine=duration=1"])
            .arg(dir.join("tone.wav"))
            .status();
        Scratch(dir)
    }

    /// An export through a software encoder (a long one takes long).
    fn export(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ultrafast"));
        c.current_dir(&self.0)
            .args(["export", "film.json", "out.mp4"])
            .args(args)
            .env("ULTRAFAST_NVENC", "0")
            .stdin(Stdio::null());
        // Tests started in the background ignore signals, and so would it.
        // SAFETY: async-signal-safe.
        unsafe {
            c.pre_exec(|| {
                for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                    libc::signal(signal, libc::SIG_DFL);
                }
                Ok(())
            });
        }
        c
    }

    /// What is in the folder besides the film and its sound.
    fn files(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.0)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| !matches!(n.as_str(), "film.json" | "tone.wav"))
            .collect();
        v.sort();
        v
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

fn within(child: &mut Child, seconds: u64) -> ExitStatus {
    let t0 = Instant::now();
    loop {
        if let Some(s) = child.try_wait().unwrap() {
            return s;
        }
        if t0.elapsed() > Duration::from_secs(seconds) {
            let _ = child.kill();
            panic!("still running after {seconds} s");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn frames(path: &Path) -> u64 {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .unwrap();
    String::from_utf8_lossy(&o.stdout).trim().parse().unwrap()
}

#[test]
fn an_interrupted_export_leaves_nothing() {
    if !ffmpeg() {
        return;
    }
    for workers in ["1", "2"] {
        for (signal, code) in [("-INT", 130), ("-TERM", 143)] {
            let s = Scratch::new(&format!("signal{workers}{signal}"), [1920, 1080], 120.0);
            std::fs::write(s.0.join("out.mp4"), "the last one").unwrap();
            let mut child = s
                .export(&["--workers", workers])
                .stderr(Stdio::null())
                .stdout(Stdio::null())
                .spawn()
                .unwrap();
            // Once it is writing.
            let t0 = Instant::now();
            while s.files().len() < 2 && t0.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(50));
            }
            std::thread::sleep(Duration::from_millis(500));
            assert!(child.try_wait().unwrap().is_none(), "it finished first");
            Command::new("kill")
                .args([signal, &child.id().to_string()])
                .status()
                .unwrap();
            let status = within(&mut child, 20);
            assert_eq!(status.code(), Some(code), "{workers} {signal}: {status:?}");
            assert_eq!(s.files(), ["out.mp4"], "{workers} {signal}");
            assert_eq!(std::fs::read_to_string(s.0.join("out.mp4")).unwrap(), "the last one");
        }
    }
}

#[test]
fn an_export_stops_when_its_reader_goes() {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new("closed", [1920, 1080], 120.0);
    let mut child = s.export(&["--no-audio"]).stderr(Stdio::piped()).spawn().unwrap();
    // Its first progress (on a driver that runs on the CPU, a note comes first).
    let mut stderr = BufReader::new(child.stderr.take().unwrap());
    let mut first = String::new();
    while stderr.read_line(&mut first).unwrap() > 0 && !first.contains("frames") {
        assert!(first.starts_with("ultrafast: "), "{first}");
        first.clear();
    }
    assert!(first.contains("frames"), "{first}");
    drop(stderr);
    // Its stderr is closed now (`2>&1 | head -1`).
    let status = within(&mut child, 20);
    assert_eq!(status.code(), Some(141), "{status:?}");
    assert!(s.files().is_empty(), "{:?}", s.files());

    // Not with a log: it goes on, and says so there.
    let s = Scratch::new("closed-log", [320, 180], 60.0);
    let mut child = s
        .export(&["--no-audio", "--log", "out.log"])
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let status = within(&mut child, 120);
    assert!(status.success(), "{status:?}");
    assert_eq!(s.files(), ["out.log", "out.mp4"]);
    assert_eq!(frames(&s.0.join("out.mp4")), 3600);
    let log = std::fs::read_to_string(s.0.join("out.log")).unwrap();
    assert!(log.contains("3600/3600 frames") || log.contains("frames"), "{log}");
    assert!(
        log.lines()
            .any(|l| l.starts_with("20") && l.contains("Z exported 3600 frames")),
        "{log}"
    );
}

#[test]
fn an_export_nobody_reads_finishes() {
    if !ffmpeg() {
        return;
    }
    let s = Scratch::new("unread", [320, 180], 1.0);
    // A pipe that is full already.
    let (reader, mut writer) = std::io::pipe().unwrap();
    let fd = writer.as_raw_fd();
    // SAFETY: our own descriptor.
    unsafe {
        libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK);
        while writer.write(&[b'x'; 4096]).is_ok() {}
        while writer.write(b"x").is_ok() {}
        libc::fcntl(fd, libc::F_SETFL, 0);
    }
    let mut child = s
        .export(&["--no-audio"])
        .stderr(writer.try_clone().unwrap())
        .stdout(writer)
        .spawn()
        .unwrap();
    let status = within(&mut child, 60);
    drop(reader);
    assert!(status.success(), "{status:?}");
    assert_eq!(s.files(), ["out.mp4"]);
    assert_eq!(frames(&s.0.join("out.mp4")), 60);
}

#[test]
fn a_failed_export_leaves_what_was_there() {
    if !ffmpeg() {
        return;
    }
    for args in [&["--workers", "1"][..], &["--workers", "3"]] {
        let s = Scratch::new(&format!("failed{}", args[1]), [3840, 2160], 2.0);
        std::fs::write(s.0.join("out.mp4"), "the last one").unwrap();
        let o = s
            .export(args)
            .args(["--log", "out.log"])
            .env("ULTRAFAST_GPU_MEMORY_MB", "150")
            .env_remove("ULTRAFAST_NVENC")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&o.stderr).into_owned();
        assert_eq!(o.status.code(), Some(1), "{said}");
        assert!(
            said.contains("out of GPU memory") && !said.contains("panicked"),
            "{said}"
        );
        // Nothing from ffmpeg about a film cut short.
        assert!(!said.contains("codec parameters"), "{said}");
        assert_eq!(s.files(), ["out.log", "out.mp4"]);
        assert_eq!(std::fs::read_to_string(s.0.join("out.mp4")).unwrap(), "the last one");
        let log = std::fs::read_to_string(s.0.join("out.log")).unwrap();
        assert!(log.contains("out of GPU memory"), "{log}");
    }
}
