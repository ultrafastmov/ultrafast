//! A shader whose arrays take more than a thread may keep is not compiled.

ultrafast_test_cache::own!();

use std::time::{Duration, Instant};

use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

fn film(op: &str, width: u32) -> Document {
    Document::from_json(&format!(
        r##"{{"version": 1, "format": {{"width": {width}, "height": 36, "fps": 30, "duration": 1}}, "output": "a", "nodes": {{"a": {op}}}}}"##
    ))
    .unwrap()
}

/// A shader whose arrays take more than a thread may keep is not compiled: it
/// says why, and the next film is drawn. (One of 400 MB a thread filled 6 GB
/// on a driver that runs on the processor, and a server ended.)
#[test]
fn a_shader_too_large_for_its_threads_says_so() {
    let shader = |n: usize| {
        film(
            &format!(
                r#"{{"op": "shader", "params": {{"code": "static float a[{n}]; float4 shade(float2 pos, float px) {{ for (int i = 0; i < 10; i++) a[int(pos.x) + i] = i; return float4(a[int(pos.y)], 0, 0, 1); }}"}}}}"#
            ),
            64,
        )
    };
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let start = Instant::now();
    r.render_rgba8(&shader(100_000_000), 0.0).unwrap();
    let said = r.diagnostics();
    // ultrafast reads what a SPIR-V kernel keeps before a driver compiles it.
    // A Metal kernel is MSL, which it doesn't read: Metal's compiler refuses
    // the kernel itself, and says only that, or since macOS 26 also why.
    let why: &[&str] = match ultrafast_gpu::BACKEND {
        "vulkan" => &["take 381 MiB for each pixel"],
        _ => &["Compilation failed", "exceeds available stack space"],
    };
    assert!(
        said.len() == 1 && said[0].node == "a" && why.iter().any(|w| said[0].message.contains(w)),
        "{said:?}"
    );
    assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());
    // A small one is drawn as always, by the same renderer.
    r.clear_diagnostics();
    let (px, _) = r.render_rgba8(&shader(1000), 0.0).unwrap();
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    assert_eq!(px[3], 255);
}
