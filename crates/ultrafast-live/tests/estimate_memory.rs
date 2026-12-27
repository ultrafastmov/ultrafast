//! `uf estimate --memory`: what a worker takes on the heaviest frame, found
//! among many light ones, as much as an export takes, and how many workers
//! that lets run.

ultrafast_test_cache::own!();

use serde_json::json;
use std::collections::VecDeque;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_live::estimate::{Options, estimate, own_bytes, workers_that_fit};
use ultrafast_live::output::Target;
use ultrafast_render::{Mode, Renderer};

/// Twenty light seconds with a burst of `layers` frame-sized layers for a
/// tenth of a second at 13.5 s (between two evenly spread samples).
fn film(layers: usize) -> Document {
    burst(layers, 0)
}

/// The same, with `then` more frame-sized layers coming in just after the
/// burst's, for two frames from 13.62 s.
fn burst(layers: usize, then: usize) -> Document {
    let mut nodes = json!({"paper": {"op": "solid", "params": {"color": "#303030"}}});
    let mut below = "paper".to_string();
    // (Only the shapes' own names say what they are.)
    let hills = (0..layers).map(|i| (["hill", "move", "lay"], i, 13.5, 13.6, 0));
    let rocks = (0..then).map(|i| (["rock", "turn", "put"], i, 13.62, 13.7, 1 + i));
    for ([shape, move_, lay], i, from, to, turn) in hills.chain(rocks) {
        let id = |k: &str| format!("{k}{i}");
        // Every one drawn in its own texture. The hills hold still, so the
        // frame after them begins with theirs (a moving layer's goes as soon
        // as what reads it has run).
        nodes[id(shape)] = json!({"op": "path", "params": {"d": "M -2000 -2000 L 4000 -2000 L 4000 4000 L -2000 4000 Z", "color": "#208040"}});
        nodes[id(move_)] = json!({"op": "transform", "inputs": {"source": id(shape)},
            "params": {"rotation": {"expr": format!("t * {turn}")}}});
        nodes[id(lay)] = json!({"op": "over", "inputs": {"fg": id(move_), "bg": below},
            "timing": {"in": from, "out": to}});
        below = id(lay);
    }
    Document::from_json(
        &json!({"version": 1, "format": {"width": 1280, "height": 720, "fps": 30, "duration": 20},
            "output": below, "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

#[test]
fn the_heaviest_frame_is_found_and_named() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let opts = Options {
        samples: 16,
        memory: true,
        ..Default::default()
    };
    let light = estimate(&mut r, &film(1), &opts).unwrap().memory.unwrap();
    let heavy = estimate(&mut r, &film(12), &opts).unwrap().memory.unwrap();
    // Eleven more frame-sized layers (7 MB each, at least) for three frames.
    assert!(
        heavy.worker_bytes > light.worker_bytes + 11 * 7 * 1024 * 1024,
        "{heavy:?} against {light:?}"
    );
    assert!((13.45..13.65).contains(&heavy.at), "{heavy:?}");
    assert!(heavy.largest[0].0.contains("hill"), "{:?}", heavy.largest);
    assert_eq!(
        heavy.workers,
        workers_that_fit(
            heavy.least_bytes,
            heavy.worker_bytes - heavy.least_bytes,
            heavy.free_bytes,
            heavy.total_bytes
        )
    );
    // Without asking, nothing more is rendered.
    let plain = estimate(
        &mut r,
        &film(1),
        &Options {
            samples: 4,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(plain.memory.is_none());
    // A GPU with room for two, and not three: under a limit, all of it is
    // the GPU and free.
    let m = &heavy;
    let fit = |limit: u64| workers_that_fit(m.least_bytes, m.worker_bytes - m.least_bytes, limit, limit);
    let least_for = |n: u32| (1u64..).map(|mb| mb << 20).find(|&limit| fit(limit) >= n).unwrap();
    r.device().set_memory_limit((least_for(2) + least_for(3)) / 2);
    let tight = estimate(&mut r, &film(12), &opts).unwrap().memory.unwrap();
    assert_eq!(tight.workers, 2, "{tight:?}");
}

#[test]
fn what_the_heaviest_frame_begins_with_is_named() {
    // The first frame of the rocks begins holding the still hills of the
    // frame before it, and lets go of them only once it is under way: they
    // are part of its peak as an export draws it, beside the rocks it is
    // named by. (Looked for around the burst: its layers are a texture each,
    // and over all twenty seconds frames that hold the `over`s' slots come
    // out as heavy in the first samples.)
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let opts = Options {
        samples: 16,
        memory: true,
        from: Some(12.0),
        to: Some(15.0),
        ..Default::default()
    };
    let m = estimate(&mut r, &burst(12, 12), &opts).unwrap().memory.unwrap();
    assert!((13.45..13.7).contains(&m.at), "{m:?}");
    assert!(m.largest.iter().any(|l| l.0.contains("rock")), "{m:?}");
    assert!(m.worker_bytes > m.least_bytes, "{m:?}");
}

/// Four shots of `layers` turning layers over a still one each, `long` seconds
/// every one, with motion blur: every frame lets go of what its samples drew,
/// which lives on while it is in flight, and what earlier shots drew is kept
/// while there is room.
fn shots(layers: usize, long: usize, [width, height]: [u32; 2]) -> Document {
    let mut nodes = json!({"paper": {"op": "solid", "params": {"color": "#303030"}}});
    let mut below = "paper".to_string();
    for s in 0..4 {
        for i in 0..=layers {
            let id = |k: &str| format!("{k}{s}_{i}");
            nodes[id("hill")] = json!({"op": "path", "params": {
                "d": "M -200 -200 L 900 -100 L 800 600 L -100 500 Z",
                "color": format!("#{:02x}8040", 40 * s + 10 * i)}});
            let fg = if i == 0 {
                id("hill")
            } else {
                nodes[id("move")] = json!({"op": "transform", "inputs": {"source": id("hill")},
                    "params": {"rotation": {"expr": format!("t * {}", 40 * i)}}});
                id("move")
            };
            // (A blur reads what it blurs from a texture.)
            nodes[id("soft")] = json!({"op": "blur", "inputs": {"source": fg}, "params": {"radius": 3}});
            nodes[id("lay")] = json!({"op": "over", "inputs": {"fg": id("soft"), "bg": below},
                "timing": {"in": s * long, "out": (s + 1) * long}});
            below = id("lay");
        }
    }
    Document::from_json(
        &json!({"version": 1, "format": {"width": width, "height": height, "fps": 30,
            "duration": 4 * long, "motion_blur": {"samples": 4}}, "output": below, "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

/// The most device memory drawing every frame of `doc` takes as an export
/// draws them: in order, three in flight, nothing kept for seeking back.
fn exported(r: &mut Renderer, doc: &Document) -> u64 {
    r.release_gpu();
    r.set_mode(Mode::Exact);
    r.set_sequential(true);
    let device = r.device().clone();
    let empty = device.memory_live();
    device.reset_peak();
    let fps = doc.format.fps;
    let mut inflight = VecDeque::new();
    for f in 0..(doc.format.duration * fps).round() as u64 {
        inflight.push_back(r.submit_frame(doc, f as f64 / fps, false).unwrap().0);
        while inflight.len() >= 3 {
            inflight.pop_front().unwrap().wait().unwrap();
        }
    }
    for sub in inflight {
        sub.wait().unwrap();
    }
    r.set_sequential(false);
    let took = device.memory_peak() - empty;
    r.release_gpu();
    took
}

/// What `uf estimate --memory` says the frames of `doc` take, and an export takes,
/// in MiB; and how many frames it measured.
fn estimated_and_exported(doc: &Document) -> (u64, u64, u32) {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let took = exported(&mut r, doc);
    let opts = Options {
        memory: true,
        ..Default::default()
    };
    let m = estimate(&mut r, doc, &opts).unwrap().memory.unwrap();
    let own = own_bytes(&Target::of(&doc.format));
    let mb = |b: u64| b >> 20;
    let says = mb(m.worker_bytes - own);
    eprintln!(
        "export {} MiB, estimate {says} MiB ({} MiB keeping nothing) at {:.2} s, {} frames measured",
        mb(took),
        mb(m.least_bytes - own),
        m.at,
        m.measured_frames
    );
    // What the frames in flight and earlier shots hold is part of it.
    assert!(m.least_bytes <= m.worker_bytes, "{m:?}");
    (says, mb(took), m.measured_frames)
}

#[test]
fn a_worker_takes_what_an_export_takes() {
    // A short film's frames are all drawn.
    let (says, took, frames) = estimated_and_exported(&shots(8, 1, [1280, 720]));
    assert_eq!(frames, 120);
    assert!(says > took / 20 * 19 && says < took / 20 * 22, "{says} of {took} MiB");
}

#[test]
fn a_long_films_worker_too() {
    // (The textures frames give back wait to be used again, up to a limit:
    // an export that draws every frame fills more of that than the frames
    // an estimate draws.)
    let (says, took, frames) = estimated_and_exported(&shots(4, 3, [640, 360]));
    assert!(frames < 120, "{frames} frames measured");
    assert!(says > took / 20 * 16 && says < took / 20 * 24, "{says} of {took} MiB");
}
