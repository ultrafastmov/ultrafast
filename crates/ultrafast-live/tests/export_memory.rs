//! Exports on a GPU without room for all they were asked to run at once.

ultrafast_test_cache::own!();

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

/// A worker told to leave the others room stops in the middle of its part. The
/// others go on where it was: only what takes a moment is drawn again.
#[test]
fn a_worker_that_stops_leaves_what_it_drew() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }
    const FRAMES: u64 = 2000;
    let dir = scratch("export-left");
    let settings = |json| ExportOptions::with(serde_json::from_value(json).unwrap());
    let small = || settings(json!({"size": [320, 180], "audio": false}));
    let doc = film(FRAMES);
    let doc_path = dir.join("film.json");
    let device = Device::with_lanes(3).unwrap();
    let one = dir.join("one.mp4");
    let mut r = Renderer::new_on_demand(device.fork().unwrap()).unwrap();
    export_video(&mut r, &film(10), &one, small(), |_, _| {}).unwrap();
    let before = device.stats();
    export_video(&mut r, &doc, &one, small(), |_, _| {}).unwrap();
    let each = (device.stats() - before).dispatches as f64 / FRAMES as f64;
    drop(r);

    let two = dir.join("two.mp4");
    let before = device.stats();
    let mut asked = false;
    let far = |d, _| asked = asked || d > FRAMES * 3 / 10 && ultrafast_gpu::stop_one();
    let rep = export_parallel(&device, &doc_path, &doc, &two, small(), Workers::Exactly(2), far).unwrap();
    assert_eq!((rep.frames, asked), (FRAMES, true));
    let drawn = (device.stats() - before).dispatches as f64 / each;
    // (A piece has 250 frames. Without the GPU's encoder a part is one file,
    // of no use unless it is whole.)
    if rep.readbacks == 0 {
        assert!(drawn < FRAMES as f64 + 300.0, "{drawn} frames drawn");
    }
    let (got, want) = (levels(&two), levels(&one));
    assert_eq!((got.len(), want.len()), (FRAMES as usize, FRAMES as usize));
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(a.abs_diff(*b) <= 2, "frame {i}: {a} against {b}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A 30 fps film's bitrate, and its busiest second's (Mbps).
#[cfg(not(target_os = "macos"))]
fn mbps(film: &std::path::Path) -> (f64, f64) {
    let o = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v", "-show_entries", "packet=size"])
        .args(["-of", "csv=p=0"])
        .arg(film)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    let sizes: Vec<f64> = text
        .lines()
        .map(|l| l.trim_end_matches(',').parse::<f64>().unwrap() * 8e-6)
        .collect();
    let sum = |v: &[f64]| v.iter().sum::<f64>();
    let busiest = sizes.windows(30).map(sum).fold(0.0, f64::max);
    (sum(&sizes) / (sizes.len() as f64 / 30.0), busiest)
}

/// `max_bitrate` holds a film to its bitrate where an average runs over.
/// (Apple's encoder takes an average and no limit.)
#[cfg(not(target_os = "macos"))]
#[test]
fn a_bitrate_cap_holds() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }
    let dir = scratch("bitrate");
    // Noise that is new every frame: as many bits as it is allowed.
    let doc = Document::from_json(
        r##"{"version":1,"format":{"width":1280,"height":720,"fps":30,"duration":10},"output":"b","nodes":{
        "a":{"op":"noise","params":{"scale":[6,6],"evolution":{"expr":"t*20"},"octaves":1}},
        "b":{"op":"grain","inputs":{"source":"a"},"params":{"amount":0.3}}}}"##,
    )
    .unwrap();
    let mut r = Renderer::new_on_demand(Device::new().unwrap()).unwrap();
    for codec in ["h264", "hevc"] {
        let settings = |extra: &str| -> Settings {
            serde_json::from_str(&format!(
                r#"{{"codec": "{codec}", "audio": false, "bitrate": "6M"{extra}}}"#
            ))
            .unwrap()
        };
        let export = |r: &mut Renderer, s: Settings| {
            let out = dir.join("out.mp4");
            let rep = export_video(r, &doc, &out, ExportOptions::with(s), |_, _| {}).unwrap();
            assert_eq!(rep.bytes, std::fs::metadata(&out).unwrap().len());
            mbps(&out)
        };
        let (average, _) = export(&mut r, settings(""));
        let (held, busiest) = export(&mut r, settings(r#", "max_bitrate": "6M""#));
        eprintln!("{codec}: 6 Mbps asked for: {average:.2} on average; held: {held:.2}, {busiest:.2} at most");
        assert!(held <= 6.0 * 1.03, "{codec}: {held} Mbps held");
        assert!(busiest <= 6.0 * 1.1, "{codec}: {busiest} Mbps in a second");
        // In parts that are joined.
        let device = Device::with_lanes(4).unwrap();
        let (out, opts) = (
            dir.join("out.mp4"),
            ExportOptions::with(settings(r#", "max_bitrate": "6M""#)),
        );
        export_parallel(
            &device,
            &dir.join("film.json"),
            &doc,
            &out,
            opts,
            Workers::Exactly(3),
            |_, _| {},
        )
        .unwrap();
        let (held, busiest) = mbps(&out);
        assert!(held <= 6.0 * 1.05, "{codec}: {held} Mbps held by three workers");
        // (Each part begins with room to spare, and who takes which depends on
        // how fast they are.)
        assert!(
            busiest <= 6.0 * 1.5,
            "{codec}: {busiest} Mbps in a second, by three workers"
        );
        // A cap over constant quality.
        let quality = format!(r#"{{"codec": "{codec}", "audio": false, "crf": 12, "max_bitrate": "6M"}}"#);
        let (_, busiest) = export(&mut r, serde_json::from_str(&quality).unwrap());
        assert!(
            busiest <= 6.0 * 1.1,
            "{codec}: {busiest} Mbps in a second of constant quality"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
