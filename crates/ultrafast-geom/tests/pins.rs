//! Pinned font files answer for their family ahead of everything else, and
//! only while pinned.

ultrafast_test_cache::own!();

use std::path::{Path, PathBuf};
use ultrafast_geom::geom::{DocFonts, FontPin, Fonts, measure};
use ultrafast_graph::{Node, Param};

fn text(font: &str) -> Node {
    Node {
        op: "text".into(),
        params: [
            ("text".to_string(), Param::Text("Pinned type".into())),
            ("font".to_string(), Param::Text(font.into())),
            ("size".to_string(), Param::Number(64.0)),
        ]
        .into(),
        ..Default::default()
    }
}

fn advance(fonts: &mut Fonts, font: &str) -> f64 {
    measure("t", &text(font), 0.0, fonts, Path::new(".")).unwrap().advance
}

#[test]
fn pins_answer_for_their_family_until_unpinned() {
    // No downloads in tests: an unknown family is not fetched.
    unsafe { std::env::set_var("ULTRAFAST_OFFLINE", "1") };
    let file: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/assets/fonts/Unbounded-VF.ttf");
    let mut fonts = Fonts::new();
    let by_file = advance(&mut fonts, file.to_str().unwrap());
    // A family nobody has falls back to sans-serif.
    let family = "Ultrafast Pin Test Family";
    let fallback = advance(&mut fonts, family);
    assert!((fallback - by_file).abs() > 1.0, "{fallback} vs {by_file}");
    fonts
        .pin(&[FontPin {
            family: family.into(),
            weight: 400,
            italic: false,
            path: file.clone(),
        }])
        .unwrap();
    assert!((advance(&mut fonts, family) - by_file).abs() < 1e-9);
    // A pinned name beats an installed family of the same name too.
    fonts
        .pin(&[FontPin {
            family: "Geist".into(),
            weight: 400,
            italic: false,
            path: file.clone(),
        }])
        .unwrap();
    assert!((advance(&mut fonts, "Geist") - by_file).abs() < 1e-9);
    assert!(
        (advance(&mut fonts, family) - fallback).abs() < 1e-9,
        "the earlier pin was replaced"
    );
    fonts.unpin();
    assert!((advance(&mut fonts, "Geist") - by_file).abs() > 1.0);
}

#[test]
fn a_documents_file_names_its_fonts() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = here.join("../../examples/assets/fonts/Unbounded-VF.ttf");
    let row = |src: &str| serde_json::json!({"family": "Own", "weight": 700, "style": "italic", "src": src});
    let json = serde_json::json!({
        "version": 1,
        "nodes": {"a": {"op": "solid"}},
        "meta": {
            // (Those that aren't on this machine count for nothing.)
            "fonts": [row(file.to_str().unwrap()), row("Unbounded-VF.ttf"), row("/nowhere/Own.ttf"), {"family": "Own"}],
            "script_fonts": [{"scripts": ["Deva"], "default": "Own"}],
        },
    });
    let named = DocFonts::of(&json.to_string()).unwrap();
    let pin = FontPin {
        family: "Own".into(),
        weight: 700,
        italic: true,
        path: file,
    };
    assert_eq!((named.pins.as_slice(), named.scripts.len()), (&[pin][..], 1));
    let mut fonts = Fonts::new();
    fonts.set_for(&named).unwrap();
    // A document without any, and text that isn't one.
    for json in [r#"{"version": 1, "nodes": {}}"#, r#"{"meta": 3}"#, "", "{"] {
        assert!(DocFonts::of(json).unwrap().is_empty(), "{json}");
    }
    assert!(DocFonts::of(r#"{"meta": {"script_fonts": [{"scripts": 3}]}}"#).is_err());
}
