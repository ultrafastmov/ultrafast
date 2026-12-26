//! Frames of thousands of commands, which the GPU is handed in pieces.

ultrafast_test_cache::own!();

use serde_json::json;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const COLS: u32 = 32;
const ROWS: u32 = 18;
/// A square and its gap, px.
const CELL: u32 = 10;

/// A device that draws everything layer by layer, which takes thousands of
/// commands: many squares go on one canvas otherwise.
fn device() -> Device {
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: both tests begin here, before anything reads it.
    ONCE.call_once(|| unsafe { std::env::set_var("ULTRAFAST_CANVAS", "0") });
    Device::new().unwrap()
}

/// The color of square `i`, told apart from every other.
fn color(i: u32) -> [u8; 3] {
    [
        40 + (i % 13 * 15) as u8,
        40 + (i / 13 % 13 * 15) as u8,
        60 + (i / 169 * 40) as u8,
    ]
}

/// A grid of squares, each drawn into a texture of its own.
fn grid(shift: f64) -> Document {
    let mut nodes = json!({"bg": {"op": "solid", "params": {"color": "#000000"}}});
    let mut below = "bg".to_string();
    for i in 0..COLS * ROWS {
        let (x, y) = (i % COLS * CELL + 1, i / COLS * CELL + 1);
        let [r, g, b] = color(i);
        nodes[format!("p{i}")] = json!({"op": "path", "params": {
            "d": format!("M{x} {y}h8v8h-8Z"), "color": format!("#{r:02x}{g:02x}{b:02x}"),
            "position": {"keys": [{"t": 0, "v": [shift, 0], "ease": "linear"}, {"t": 1, "v": [0, 0]}]}}});
        nodes[format!("o{i}")] = json!({"op": "over", "inputs": {"fg": format!("p{i}"), "bg": below}});
        below = format!("o{i}");
    }
    Document::from_json(
        &json!({"version": 1, "output": below, "nodes": nodes,
            "format": {"width": COLS * CELL, "height": ROWS * CELL, "fps": 30, "duration": 2}})
        .to_string(),
    )
    .unwrap()
}

fn check(frame: &[u8], what: &str) {
    for i in 0..COLS * ROWS {
        let (x, y) = (i % COLS * CELL + 5, i / COLS * CELL + 5);
        let at = ((y * COLS * CELL + x) * 4) as usize;
        let (got, want) = (&frame[at..at + 3], color(i));
        assert!(
            got.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1),
            "{what}: square {i} is {got:?}, not {want:?}"
        );
    }
}

/// Every part of a long frame is drawn, in order, whatever piece it is in.
#[test]
fn a_frame_of_thousands_of_commands_is_whole() {
    let device = device();
    let mut r = Renderer::new_on_demand(device.clone()).unwrap();
    let d = grid(0.0);
    let before = device.stats().dispatches;
    let (frame, _) = r.render_rgba8(&d, 0.5).unwrap();
    check(&frame, "still");
    let commands = device.stats().dispatches - before;
    assert!(commands > 1024, "{commands} commands are one piece");
    // Drawn again for every frame, several of them at once.
    let d = grid(40.0);
    for k in 0..6 {
        drop(r.submit_frame(&d, 0.1 * k as f64, true).unwrap());
    }
    let (frame, _) = r.render_rgba8(&d, 1.5).unwrap();
    check(&frame, "moving");
}

/// The GPU time of a long frame is that of all its pieces.
#[test]
fn a_long_frame_is_timed() {
    let mut r = Renderer::new_on_demand(device()).unwrap();
    let (sub, _) = r.submit_frame(&grid(0.0), 0.5, false).unwrap();
    let ms = sub.wait().unwrap().gpu_ms;
    assert!(ms > 0.0 && ms < 600_000.0, "{ms} ms");
}
