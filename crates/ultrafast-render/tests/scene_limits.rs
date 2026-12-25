//! A film may not ask for more than a driver can draw at once: a 3D scene of
//! millions of triangles, a chart of a hundred thousand bars.

ultrafast_test_cache::own!();

use serde_json::json;
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

fn spheres(n: usize, segments: u32) -> Document {
    let mut nodes =
        json!({"cam": {"op": "camera", "params": {"position": [0, 0, 12]}}, "sun": {"op": "light", "params": {}}});
    let mut names = Vec::new();
    for i in 0..n {
        let position = [i as f64 % 5.0 - 2.0, (i / 5) as f64 - 1.0, 0.0];
        nodes[format!("m{i}")] = json!({"op": "mesh", "params": {"primitive": "sphere", "segments": segments, "rings": segments, "radius": 0.4, "position": position}});
        names.push(format!("m{i}"));
    }
    names.extend(["cam".to_string(), "sun".to_string()]);
    nodes["r"] = json!({"op": "render3d", "inputs": names});
    let doc = json!({"version": 1, "format": {"width": 160, "height": 90, "fps": 30, "duration": 1}, "nodes": nodes, "output": "r"});
    Document::from_json(&doc.to_string()).unwrap()
}

#[test]
fn a_3d_scene_draws_two_million_triangles_at_most() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // 256 rings make 262,144 triangles a sphere: 7 are drawn, 8 are not.
    r.render_rgba8(&spheres(7, 256), 0.0).unwrap();
    let e = r.render_rgba8(&spheres(8, 256), 0.0).unwrap_err().to_string();
    assert!(e.contains("more than 2000000 triangles"), "{e}");
    // As many with the 32 rings films use are drawn as always.
    r.render_rgba8(&spheres(16, 32), 0.0).unwrap();
}

#[test]
fn a_chart_has_ten_thousand_values_at_most() {
    let chart = |n: usize| {
        let doc = json!({"version": 1, "format": {"width": 320, "height": 180, "fps": 30, "duration": 1},
            "nodes": {"a": {"op": "block", "params": {"kind": "bar_chart", "values": vec![1.0; n]}}}, "output": "a"});
        Document::from_json(&doc.to_string()).unwrap()
    };
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    r.render_rgba8(&chart(12), 0.0).unwrap();
    assert!(r.diagnostics().is_empty(), "{:?}", r.diagnostics());
    // (A block that can't be made is not drawn, and the film's notes say why.)
    r.render_rgba8(&chart(10_001), 0.0).unwrap();
    let said = r.diagnostics();
    assert!(
        said.iter().any(|d| d
            .message
            .contains("a chart has at most 10000 values, and this one has 10001")),
        "{said:?}"
    );
}
