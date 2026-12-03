//! Encoders of one process may be opened and closed in any order: the
//! NVIDIA driver goes on using the first session of a process until the last
//! one is closed, and crashed in libnvcuvid when the first was closed before
//! (exports with several workers, near their end).

#![cfg(target_os = "linux")]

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

/// Opens an encoder ("+a"), uses and closes it ("-a"), or waits (".").
fn follow(steps: &str) -> Result<(), String> {
    let device = Device::new().map_err(|e| e.to_string())?;
    let mut encoders = std::collections::HashMap::new();
    for step in steps.split(' ') {
        match step.split_at(1) {
            ("+", name) => {
                encoders.insert(name, open(&device)?);
            }
            ("-", name) => {
                let mut e = encoders.remove(name).unwrap();
                assert!(encode(&mut e) > 100);
            }
            _ => std::thread::sleep(TICK),
        }
    }
    for mut e in encoders.into_values() {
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

#[test]
fn encoders_close_in_any_order() {
    let cases = [
        // The first one first (a worker that is done before the other).
        "+a +b -a . -b",
        // And a new one before the last is closed (a worker's next part).
        "+a +b -a +c -b . -c",
        // Again once none was left.
        "+a +b -a -b +c +d -c . -d",
    ];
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
