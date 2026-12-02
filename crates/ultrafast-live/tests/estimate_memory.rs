//! `uf estimate --memory`: what a worker needs on the heaviest frame, found
//! among many light ones, and how many workers that lets run.

use serde_json::json;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_live::estimate::{Options, estimate, workers_that_fit};
use ultrafast_render::Renderer;

/// Twenty light seconds with a burst of `layers` frame-sized layers for a
/// tenth of a second at 13.5 s (between two evenly spread samples).
fn film(layers: usize) -> Document {
    let mut nodes = json!({"paper": {"op": "solid", "params": {"color": "#303030"}}});
    let mut below = "paper".to_string();
    for i in 0..layers {
        let id = |k: &str| format!("{k}{i}");
        // Moving, so every one is drawn in its own texture.
        nodes[id("hill")] = json!({"op": "path", "params": {"d": "M -2000 -2000 L 4000 -2000 L 4000 4000 L -2000 4000 Z", "color": "#208040"}});
        nodes[id("move")] = json!({"op": "transform", "inputs": {"source": id("hill")},
            "params": {"rotation": {"expr": format!("t * {}", 1 + i)}}});
        nodes[id("lay")] = json!({"op": "over", "inputs": {"fg": id("move"), "bg": below},
            "timing": {"in": 13.5, "out": 13.6}});
        below = id("lay");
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
        workers_that_fit(heavy.worker_bytes, heavy.free_bytes, heavy.total_bytes)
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
    // A GPU with room for two.
    let m = &heavy;
    let device = r.device().clone();
    device.set_memory_limit(device.memory_live() + m.worker_bytes * 5 / 2 * 16 / 15);
    let tight = estimate(&mut r, &film(12), &opts).unwrap().memory.unwrap();
    assert_eq!(tight.workers, 2, "{tight:?}");
}
