//! The coverage rasterizer against exact coverage, for shapes the raster
//! region cuts.

ultrafast_test_cache::own!();

use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

const W: usize = 64;
const H: usize = 48;

/// Whether `(x, y)` is inside the polygon (even-odd; the test shapes are
/// simple).
fn inside(poly: &[(f64, f64)], x: f64, y: f64) -> bool {
    let mut c = false;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0) {
            c = !c;
        }
    }
    c
}

/// Coverage of each frame pixel, from 16 x 16 samples.
fn coverage(poly: &[(f64, f64)]) -> Vec<f64> {
    let n = 16;
    let mut out = vec![0.0; W * H];
    for y in 0..H {
        for x in 0..W {
            let mut k = 0;
            for j in 0..n {
                for i in 0..n {
                    let sx = x as f64 + (i as f64 + 0.5) / n as f64;
                    let sy = y as f64 + (j as f64 + 0.5) / n as f64;
                    k += inside(poly, sx, sy) as u32;
                }
            }
            out[y * W + x] = k as f64 / (n * n) as f64;
        }
    }
    out
}

/// The polygon as a white path over nothing; `blur` puts it under a blur of
/// that radius, which widens its raster region past the frame.
fn doc(poly: &[(f64, f64)], blur: Option<f64>) -> Document {
    let d: Vec<String> = poly
        .iter()
        .enumerate()
        .map(|(i, (x, y))| format!("{}{x} {y}", if i == 0 { "M" } else { "L" }))
        .collect();
    let mut nodes = serde_json::json!({
        "shape": {"op": "path", "params": {"d": format!("{} Z", d.join(" ")), "color": "#ffffff"}},
    });
    let output = match blur {
        Some(r) => {
            nodes["soft"] = serde_json::json!({"op": "blur", "inputs": {"source": "shape"}, "params": {"radius": r}});
            "soft"
        }
        None => "shape",
    };
    Document::from_json(
        &serde_json::json!({"version": 1, "format": {"width": W, "height": H, "fps": 30, "duration": 1},
            "output": output, "nodes": nodes})
        .to_string(),
    )
    .unwrap()
}

/// Largest difference (in 0..1 alpha) between the rendered coverage and the
/// exact one, and where.
fn worst(r: &mut Renderer, poly: &[(f64, f64)]) -> (f64, usize, usize) {
    let (px, _) = r.render_rgba8(&doc(poly, None), 0.0).unwrap();
    let want = coverage(poly);
    let mut worst = (0.0, 0, 0);
    for y in 0..H {
        for x in 0..W {
            let got = px[(y * W + x) * 4 + 3] as f64 / 255.0;
            let e = (got - want[y * W + x]).abs();
            if e > worst.0 {
                worst = (e, x, y);
            }
        }
    }
    worst
}

/// Long diagonal edges that leave the frame on the left, the right or both
/// sides keep their slope inside it (clamping their ends to the frame's
/// edge instead painted a wedge between the true edge and the clamped one).
#[test]
fn edges_crossing_the_frame_sides_keep_their_slope() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let shapes: &[(&str, &[(f64, f64)])] = &[
        ("off the left", &[(-100.0, -20.0), (60.0, 80.0), (-100.0, 80.0)]),
        ("off the right", &[(20.0, -10.0), (170.0, 60.0), (170.0, -10.0)]),
        (
            "across both sides",
            &[(-80.0, 2.0), (150.0, 40.0), (150.0, 60.0), (-80.0, 60.0)],
        ),
        ("in from the top left", &[(-120.0, -90.0), (50.0, 30.0), (-120.0, 30.0)]),
        (
            "thin sliver across",
            &[(-200.0, 10.0), (260.0, 30.0), (260.0, 33.0), (-200.0, 13.0)],
        ),
    ];
    for (name, poly) in shapes {
        let (e, x, y) = worst(&mut r, poly);
        assert!(e < 0.03, "{name}: coverage off by {e:.3} at ({x}, {y})");
    }
}

/// Under a blur the raster region reaches past the frame; content beyond the
/// region's sides still lands where it should.
#[test]
fn a_blurred_shape_past_the_frame_matches_one_drawn_whole() {
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    // The same wedge, once reaching far past the frame and once ending just
    // past the blur's reach (the edge's slope inside the frame is the same).
    let far = [(-400.0, -60.0), (64.0, 30.0), (-400.0, 300.0)];
    let at = |a: (f64, f64), b: (f64, f64), x: f64| (x, a.1 + (x - a.0) / (b.0 - a.0) * (b.1 - a.1));
    let near = [at(far[0], far[1], -40.0), far[1], at(far[2], far[1], -40.0)];
    let (a, _) = r.render_rgba8(&doc(&far, Some(4.0)), 0.0).unwrap();
    let (b, _) = r.render_rgba8(&doc(&near, Some(4.0)), 0.0).unwrap();
    let diff = a
        .iter()
        .zip(&b)
        .map(|(p, q)| (*p as i32 - *q as i32).abs())
        .max()
        .unwrap();
    assert!(diff <= 3, "blurred far and near shapes differ by {diff}");
}
