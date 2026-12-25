//! Encoders of one process may be opened and closed in any order: the
//! NVIDIA driver goes on using the first session of a process until the last
//! one is closed, and crashed in libnvcuvid when the first was closed before
//! (exports with several workers, near their end).

#![cfg(target_os = "linux")]

ultrafast_test_cache::own!();

use std::os::unix::process::ExitStatusExt;
use std::process::Command;
use std::time::Duration;
use ultrafast_gpu::Device;
use ultrafast_media::nvenc::{Encoder, frames_held};
use ultrafast_media::{Codec, EncodeRate};

/// What the child process does (see [`follow`]).
const STEPS: &str = "ULTRAFAST_TEST_NVENC_STEPS";
/// The driver uses the first session every 10 seconds.
const TICK: Duration = Duration::from_millis(11_500);

fn open(device: &Device) -> Result<Encoder, String> {
    let rate = EncodeRate::bitrate(4_000_000);
    Encoder::new(device, 640, 360, 30.0, Codec::H264, rate, 2 + frames_held(&rate))
}

/// Encodes a frame with `e`, to the end of its stream.
fn encode(e: &mut Encoder) -> usize {
    let mut bytes = 0;
    let mut out = |p: ultrafast_media::nvenc::Packet| {
        bytes += p.data.len();
        Ok(())
    };
    e.encode(0, &mut out).unwrap();
    e.finish(&mut out).unwrap();
    bytes
}

/// Encodes three frames with `e`, which then starts anew: they all come out,
/// numbered from `first` on, the first of them a key frame.
fn start_anew(e: &mut Encoder, first: u64) {
    let mut got = Vec::new();
    let mut out = |p: ultrafast_media::nvenc::Packet| {
        got.push((p.frame, p.key));
        Ok(())
    };
    for i in 0..3 {
        e.encode(i, &mut out).unwrap();
    }
    e.restart(&mut |waited| waited < Duration::from_secs(5), &mut out)
        .unwrap();
    assert_eq!(got, [(first, true), (first + 1, false), (first + 2, false)]);
}

/// Opens an encoder ("+a"), starts it anew after a few frames ("*a") with a
/// session opened ahead (">a"), uses and closes it ("-a"), or waits (".").
fn follow(steps: &str) -> Result<(), String> {
    let device = Device::new().map_err(|e| e.to_string())?;
    let mut encoders = std::collections::HashMap::new();
    for step in steps.split(' ') {
        match step.split_at(1) {
            ("+", name) => {
                encoders.insert(name, (open(&device)?, 0));
            }
            ("*", name) => {
                let (e, frames) = encoders.get_mut(name).unwrap();
                start_anew(e, *frames);
                *frames += 3;
            }
            (">", name) => encoders.get_mut(name).unwrap().0.prepare(),
            ("-", name) => {
                let (mut e, _) = encoders.remove(name).unwrap();
                assert!(encode(&mut e) > 100);
            }
            _ => std::thread::sleep(TICK),
        }
    }
    for (mut e, _) in encoders.into_values() {
        assert!(encode(&mut e) > 100);
    }
    Ok(())
}

#[test]
#[ignore = "run by encoders_close_in_any_order, in a process of its own"]
fn child() {
    if let Ok(steps) = std::env::var(STEPS) {
        match follow(&steps) {
            Ok(()) => println!("followed"),
            Err(e) => println!("no encoder: {e}"),
        }
    }
}

/// One test's cases at a time: those of one test may hold all the sessions
/// the card allows (eight on a GeForce), so two tests at once found none free
/// when starting anew, and failed.
static ONE_TEST_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Follows each of `cases` in a process of its own, all at the same time.
fn all_hold(cases: &[&str]) {
    let _turn = ONE_TEST_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    std::thread::scope(|scope| {
        for steps in cases {
            scope.spawn(move || {
                let out = Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "child", "--ignored", "--nocapture"])
                    .env(STEPS, steps)
                    // Memory given back leaves the process at once: using it
                    // is a crash every time, not now and then.
                    .env("GLIBC_TUNABLES", "glibc.malloc.mmap_threshold=131072")
                    .output()
                    .unwrap();
                let text = String::from_utf8_lossy(&out.stdout);
                if text.contains("no encoder: ") {
                    eprintln!("skipped, {}", text.lines().find(|l| l.contains("no encoder")).unwrap());
                    return;
                }
                assert!(
                    out.status.success() && text.contains("followed"),
                    "{steps}: {} (signal {:?})\n{text}\n{}",
                    out.status,
                    out.status.signal(),
                    String::from_utf8_lossy(&out.stderr)
                );
            });
        }
    });
}

#[test]
fn encoders_close_in_any_order() {
    all_hold(&[
        // The first one first (a worker that is done before the other).
        "+a +b -a . -b",
        // And a new one before the last is closed (a worker's next part).
        "+a +b -a +c -b . -c",
        // Again once none was left.
        "+a +b -a -b +c +d -c . -d",
    ]);
}

/// An encoder that starts anew closes a session and opens another.
#[test]
fn encoders_start_anew_in_any_order() {
    all_hold(&[
        // The only one.
        "+a *a . *a *a . *a -a",
        // The first of two.
        "+a +b *a *a . *a -a . -b",
        // The second of two, then both in turn.
        "+a +b *b . *a *b *a *b . -a *b -b",
    ]);
}

/// One that has the next session open before it closes the one it has.
#[test]
fn sessions_are_opened_ahead_in_any_order() {
    all_hold(&[
        // The only one: its first session stays until it is done.
        "+a >a *a . >a *a >a *a . -a",
        // Opened for nothing, and again once none was left.
        "+a >a . -a +b >b *b >b -b . +c >c *c -c",
        // The first of two, then the second, then both.
        "+a +b >a *a . >b *b *b >a >b *a *b . -a >b *b . -b",
    ]);
}
