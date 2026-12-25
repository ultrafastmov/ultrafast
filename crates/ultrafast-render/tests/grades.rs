//! `adjust` and `levels` keep light: glows (color brighter than their
//! alpha) and highlights past white.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use ultrafast_gpu::Device;
use ultrafast_graph::Document;
use ultrafast_render::Renderer;

/// The middle pixel of `color` (premultiplied, linear) after `looks`, one
/// after another, laid over `bg`.
fn graded(color: [f64; 4], looks: &[Value], bg: &str) -> [u8; 3] {
    let [r, g, b, a] = color;
    let mut nodes = json!({
        "bg": {"op": "solid", "params": {"color": bg}},
        "s": {"op": "shader", "params": {"code": format!("float4 shade(float2 pos, float px) {{ return float4({r:.6}, {g:.6}, {b:.6}, {a:.6}); }}")}},
    });
    let mut under = "s".to_string();
    for (i, look) in looks.iter().enumerate() {
        let mut look = look.clone();
        look["inputs"]["source"] = json!(under);
        under = format!("l{i}");
        nodes[&under] = look;
    }
    nodes["out"] = json!({"op": "over", "inputs": {"fg": under, "bg": "bg"}});
    let d = Document::from_json(
        &json!({"version": 1, "output": "out", "nodes": nodes,
            "format": {"width": 8, "height": 8, "fps": 30, "duration": 1}})
        .to_string(),
    )
    .unwrap();
    let mut r = Renderer::new(Device::new().unwrap()).unwrap();
    let (px, _) = r.render_rgba8(&d, 0.0).unwrap();
    let i = (4 * 8 + 4) * 4;
    [px[i], px[i + 1], px[i + 2]]
}

fn adjust(params: Value) -> Value {
    json!({"op": "adjust", "params": params})
}

fn levels(params: Value) -> Value {
    json!({"op": "levels", "params": params})
}

fn near(a: [u8; 3], b: [u8; 3], by: u8) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= by)
}

/// sRGB, of a linear value.
fn srgb(v: f64) -> u8 {
    let e = if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (e.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[test]
fn a_highlight_past_white_keeps_its_light() {
    let exposure = |stops: f64| adjust(json!({"exposure": stops}));
    for (name, look) in [
        ("adjust", adjust(json!({"saturation": 1.0}))),
        ("levels", levels(json!({}))),
        ("gamma", adjust(json!({"gamma": 1.5}))),
        ("levels' gamma", levels(json!({"gamma": 1.5}))),
        ("levels with a white of its own", levels(json!({"in_white": 1.5}))),
    ] {
        let want = match name {
            // 4.0 is past 1.5 (encoded; 2.42 in light): as it was there, 1.65
            // times over.
            "levels with a white of its own" => srgb(4.0 / 2.4179 / 8.0),
            _ => srgb(0.5),
        };
        let got = graded([4.0, 4.0, 4.0, 1.0], &[look, exposure(-3.0)], "#000000");
        assert!(near(got, [want; 3], 2), "{name}: {got:?}, not {want}");
    }
    // Lifted past white and brought back.
    let got = graded([0.5, 0.2, 0.1, 1.0], &[exposure(3.0), exposure(-3.0)], "#000000");
    assert!(near(got, [srgb(0.5), srgb(0.2), srgb(0.1)], 2), "{got:?}");
    let lift = levels(json!({"out_white": 0.5}));
    assert!(near(
        graded([0.9, 0.9, 0.9, 1.0], &[lift], "#000000"),
        [123, 123, 123],
        3
    ));
}

/// A glow (premultiplied color above its alpha) is graded as the light it
/// is, however much alpha comes with it.
#[test]
fn a_glow_is_graded_like_any_other_light() {
    for alpha in [0.0, 0.0005, 0.02, 0.05] {
        let glow = [0.45, 0.3, 0.15, alpha];
        // A stop down: half the light.
        let got = graded(glow, &[adjust(json!({"exposure": -1.0}))], "#000000");
        let want = [srgb(0.225), srgb(0.15), srgb(0.075)];
        assert!(near(got, want, 2), "alpha {alpha}, a stop down: {got:?}, not {want:?}");
        // Left alone, it is left alone.
        for look in [adjust(json!({"hue": 0.0})), levels(json!({}))] {
            let got = graded(glow, &[look], "#000000");
            let want = [srgb(0.45), srgb(0.3), srgb(0.15)];
            assert!(near(got, want, 2), "alpha {alpha}: {got:?}, not {want:?}");
        }
        // Grey, dark and gone, as a picture that bright would be.
        let grey = graded(glow, &[adjust(json!({"saturation": 0.0}))], "#000000");
        assert!(
            grey[0].abs_diff(grey[2]) <= 2 && grey[0] > 100,
            "alpha {alpha}, grey: {grey:?}"
        );
        for look in [adjust(json!({"brightness": -1.0})), levels(json!({"out_white": 0.0}))] {
            let got = graded(glow, &[look], "#000000");
            assert!(near(got, [0, 0, 0], 12), "alpha {alpha}, faded to black: {got:?}");
        }
    }
    // Under a bloom's threshold a dim glow is dim, and a bright one bright.
    let hot = || levels(json!({"in_black": 0.8, "in_white": 2.0}));
    for alpha in [0.0, 0.02] {
        let dim = graded([0.45, 0.3, 0.15, alpha], &[hot()], "#000000");
        assert_eq!(dim, [0, 0, 0], "alpha {alpha}");
        let bright = graded([3.0, 2.0, 1.0, alpha], &[hot()], "#000000");
        let opaque = graded([3.0, 2.0, 1.0, 1.0], &[hot()], "#000000");
        assert!(
            near(bright, opaque, 2) && bright[0] > 120,
            "alpha {alpha}: {bright:?}, {opaque:?} opaque"
        );
    }
    // Lifting the blacks lifts no light out of nothing, and the edge of a
    // glow fades as softly.
    for look in [
        adjust(json!({"brightness": 0.3})),
        levels(json!({"out_black": 0.3})),
        adjust(json!({"contrast": 0.5})),
    ] {
        let mut last = 0;
        for light in [0.0001, 0.001, 0.01, 0.05, 0.2] {
            let got = graded([light, light, light, 0.0], &[look.clone()], "#000000")[0];
            assert!(got >= last && got <= srgb(light) + 76, "{look}, light {light}: {got}");
            last = got;
        }
        let first = graded([0.0001, 0.0001, 0.0001, 0.0], &[look.clone()], "#000000")[0];
        assert!(first < 12, "{look}: {first}");
    }
    // Nothing is nothing, even with the blacks lifted.
    for look in [adjust(json!({"brightness": 0.5})), levels(json!({"out_black": 0.5}))] {
        assert_eq!(graded([0.0; 4], &[look], "#102030"), [16, 32, 48]);
    }
}

/// Ordinary pictures grade as they always did (these are 0.2.2's values).
#[test]
fn a_picture_within_white_grades_as_before() {
    let mid = [0.5, 0.2, 0.05, 1.0];
    for (look, want) in [
        (adjust(json!({"contrast": 1.3})), [205, 122, 44]),
        (adjust(json!({"brightness": 0.1, "saturation": 0.5})), [186, 154, 123]),
        (adjust(json!({"gamma": 1.4, "hue": 40})), [175, 191, 84]),
        (
            levels(json!({"in_black": 0.1, "in_white": 0.8, "gamma": 1.2})),
            [235, 155, 70],
        ),
        (levels(json!({"out_black": 0.2, "out_white": 0.7})), [145, 113, 83]),
    ] {
        let got = graded(mid, &[look.clone()], "#000000");
        assert!(near(got, want, 1), "{look}: {got:?}, not {want:?}");
        // At half alpha, over black, half the light.
        let half = graded([0.25, 0.1, 0.025, 0.5], &[look.clone()], "#000000");
        let want = want.map(|v| {
            let e = v as f64 / 255.0;
            srgb(
                0.5 * if e <= 0.04045 {
                    e / 12.92
                } else {
                    ((e + 0.055) / 1.055).powf(2.4)
                },
            )
        });
        assert!(near(half, want, 2), "{look}, half there: {half:?}, not {want:?}");
    }
}

/// What reads a graded picture is not upset by light past white: a matte
/// never adds light, a screen never darkens, and nothing goes negative.
#[test]
fn light_past_white_is_safe_in_what_reads_it() {
    let hot = adjust(json!({"exposure": 2.0}));
    // White tinted cream is cream, not past it.
    let tint = json!({"op": "tint", "params": {"dark": "#000000", "light": "#ffe0c0"}});
    let got = graded([1.0, 1.0, 1.0, 1.0], &[hot.clone(), tint], "#000000");
    assert!(near(got, [255, 224, 192], 2), "{got:?}");
    let invert = json!({"op": "invert", "params": {}});
    let lift = adjust(json!({"exposure": 6.0}));
    let got = graded([1.0, 1.0, 1.0, 1.0], &[hot, invert, lift], "#000000");
    assert_eq!(got, [0, 0, 0]);
    let doc = |nodes: Value| {
        Document::from_json(
            &json!({"version": 1, "output": "out", "nodes": nodes,
                "format": {"width": 8, "height": 8, "fps": 30, "duration": 1}})
            .to_string(),
        )
        .unwrap()
    };
    let pixel = |nodes: Value| {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        r.render_rgba8(&doc(nodes), 0.0).unwrap().0[(4 * 8 + 4) * 4]
    };
    let white = || json!({"op": "solid", "params": {"color": "#ffffff"}});
    let hot = || json!({"op": "adjust", "inputs": {"source": "w"}, "params": {"exposure": 1.0}});
    let matte = pixel(json!({
        "w": white(), "hot": hot(), "grey": {"op": "solid", "params": {"color": "#808080"}},
        "out": {"op": "mask", "inputs": {"source": "grey", "matte": "hot"}, "params": {"mode": "luma"}}}));
    assert!(matte.abs_diff(128) <= 1, "a luma matte: {matte}");
    for mode in ["screen", "hard_light", "overlay"] {
        let lit = pixel(json!({
            "w": white(), "hot": hot(),
            "out": {"op": "blend", "inputs": {"fg": "hot", "bg": "hot"}, "params": {"mode": mode}}}));
        assert_eq!(lit, 255, "{mode}");
    }
}
