//! Exports on a GPU without room for all they were asked to run at once.

use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_live::export::{ExportOptions, Workers, export_parallel, export_video};
use ultrafast_live::output::Settings;
use ultrafast_render::Renderer;

/// A frame whose brightness says which frame it is, through a few
/// frame-sized layers.
fn film(frames: u64) -> Document {
    let d = frames as f64 / 30.0;
    Document::from_json(
        &json!({
            "version": 1,
            "format": {"width": 1280, "height": 720, "fps": 30, "duration": d},
            "output": "c",
            "nodes": {
                "ramp": {"op": "solid", "params": {"color": {"keys": [{"t": 0, "v": [0.0, 0.0, 0.0, 1.0]}, {"t": d, "v": [1.0, 1.0, 1.0, 1.0]}]}}},
                "a": {"op": "blur", "inputs": {"source": "ramp"}, "params": {"radius": 3}},
                "b": {"op": "wave", "inputs": {"source": "a"}, "params": {"amplitude": 3}},
                "c": {"op": "blur", "inputs": {"source": "b"}, "params": {"radius": 2}}
            }
        })
        .to_string(),
    )
    .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ultrafast-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The brightness of each frame's middle (0..255).
fn levels(path: &Path) -> Vec<u8> {
    let o = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vf", "crop=16:16,scale=1:1,format=gray", "-f", "rawvideo", "-"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    o.stdout
}

fn silent() -> ExportOptions {
    ExportOptions::with(Settings {
        audio: Some(false),
        ..Default::default()
    })
}

#[test]
fn workers_that_do_not_fit_leave_the_film_to_those_that_do() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }
    let dir = scratch("export-memory");
    let doc = film(90);
    let doc_path = dir.join("film.json");
    // What one renderer exporting it needs.
    let device = Device::with_lanes(4).unwrap();
    let base = device.memory_live();
    let one = dir.join("one.mp4");
    let mut r = Renderer::new_on_demand(device.fork().unwrap()).unwrap();
    device.reset_peak();
    export_video(&mut r, &doc, &one, silent(), |_, _| {}).unwrap();
    let needs = device.memory_peak() - base;
    drop(r);
    let want = levels(&one);
    assert_eq!(want.len(), 90);

    // Room for one and a bit, asked for three.
    let many = dir.join("many.mp4");
    let device = Device::with_lanes(4).unwrap();
    device.set_memory_limit(device.memory_live() + needs + needs / 2);
    let mut last = 0;
    let rep = export_parallel(
        &device,
        &doc_path,
        &doc,
        &many,
        silent(),
        Workers::Exactly(3),
        |d, _| last = d,
    )
    .unwrap();
    assert_eq!((rep.frames, last), (90, 90));
    let got = levels(&many);
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(a.abs_diff(*b) <= 2, "frame {i}: {a} against {b}");
    }

    // Room for none: an error, and nothing left behind.
    let none = dir.join("none.mp4");
    let device = Device::with_lanes(4).unwrap();
    device.set_memory_limit(device.memory_live() + needs / 4);
    let e = export_parallel(
        &device,
        &doc_path,
        &doc,
        &none,
        silent(),
        Workers::Exactly(3),
        |_, _| {},
    )
    .unwrap_err();
    assert!(e.contains("out of GPU memory"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
