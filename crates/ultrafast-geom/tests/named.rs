//! What a font's name finds doesn't hang on which text is laid out first.

ultrafast_test_cache::own!();

use std::path::{Path, PathBuf};
use std::sync::Arc;
use ultrafast_geom::geom::{Fonts, measure};
use ultrafast_graph::{Node, Param};

fn advance(fonts: &mut Fonts, font: &str, weight: f64) -> f64 {
    let params = [
        ("text".to_string(), Param::Text("Whose type is it".into())),
        ("font".to_string(), Param::Text(font.into())),
        ("weight".to_string(), Param::Number(weight)),
        ("size".to_string(), Param::Number(64.0)),
    ];
    let node = Node {
        op: "text".into(),
        params: params.into(),
        ..Default::default()
    };
    measure("t", &node, 0.0, fonts, Path::new(".")).unwrap().advance
}

/// A copy of one of the examples' fonts whose family nobody has installed
/// (`family` has as many letters as the one it had), and of this weight.
fn font_of(file: &str, was: &str, family: &str, weight: u16) -> PathBuf {
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assets/fonts")
        .join(file);
    let mut bytes = std::fs::read(from).unwrap();
    let wide = |s: &str| s.encode_utf16().flat_map(u16::to_be_bytes).collect::<Vec<u8>>();
    let (was, now) = (wide(was), wide(family));
    assert_eq!(was.len(), now.len());
    let at: Vec<usize> = (0..bytes.len() - was.len())
        .filter(|&i| bytes[i..].starts_with(&was))
        .collect();
    assert!(!at.is_empty(), "{file} doesn't say what it is");
    at.iter().for_each(|&i| bytes[i..i + now.len()].copy_from_slice(&now));
    // (`usWeightClass`, the third number of the table `OS/2`.)
    let table = (12..).step_by(16).find(|&i| &bytes[i..i + 4] == b"OS/2").unwrap();
    let os2 = u32::from_be_bytes(bytes[table + 8..table + 12].try_into().unwrap()) as usize;
    bytes[os2 + 4..os2 + 6].copy_from_slice(&weight.to_be_bytes());
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("named");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{family}-{weight}.ttf"));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn told(names: &[&str]) -> Fonts {
    // No downloads in tests: an unknown family is not fetched.
    unsafe { std::env::set_var("ULTRAFAST_OFFLINE", "1") };
    let mut fonts = Fonts::new();
    let names: Vec<String> = names.iter().map(|n| n.to_string()).collect();
    fonts.set_named(&Arc::new(names), Path::new("."));
    fonts
}

#[test]
fn a_family_is_found_in_the_documents_own_files_in_any_order() {
    let file = font_of("Unbounded-VF.ttf", "Unbounded", "Zqbounded", 400);
    let (file, family) = (file.to_str().unwrap(), "Zqbounded");
    let other = advance(&mut told(&[]), family, 500.0);
    let own = advance(&mut told(&[]), file, 500.0);
    assert!((own - other).abs() > 1.0, "{own} vs {other}");
    let same = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    // By name first, and after the file was opened.
    let mut fonts = told(&[family, file]);
    same(advance(&mut fonts, family, 500.0), own);
    same(advance(&mut fonts, file, 500.0), own);
    let mut fonts = told(&[family, file]);
    same(advance(&mut fonts, file, 500.0), own);
    same(advance(&mut fonts, family, 500.0), own);
    // It has every weight.
    same(advance(&mut fonts, family, 800.0), advance(&mut fonts, file, 800.0));
    // (In a list too.)
    same(advance(&mut fonts, "Zqbounded, sans-serif", 500.0), own);

    // The next document has no such file: it was the last one's.
    let before = fonts.changes();
    fonts.set_named(&Arc::new(vec![family.to_string()]), Path::new("."));
    assert_ne!(fonts.changes(), before);
    same(advance(&mut fonts, family, 500.0), other);
    let (now, names) = (fonts.changes(), fonts.named().clone());
    fonts.set_named(&names, Path::new("."));
    assert_eq!(fonts.changes(), now, "nothing changed");
}

#[test]
fn an_installed_family_stays_what_it_is() {
    // (Anton's letters under the name of a family that comes with ultrafast.)
    let file = font_of("Anton-Regular.ttf", "Anton", "Geist", 400);
    let file = file.to_str().unwrap();
    let installed = advance(&mut told(&[]), "Geist", 400.0);
    let mut fonts = told(&[file, "Geist"]);
    assert!((advance(&mut fonts, file, 400.0) - installed).abs() > 1.0);
    assert!((advance(&mut fonts, "Geist", 400.0) - installed).abs() < 1e-9);
}

#[test]
fn a_file_of_one_weight_answers_for_that_one() {
    // (Two files of a family: each is asked for by its weight.)
    let light = font_of("Anton-Regular.ttf", "Anton", "Zqtwo", 400);
    let heavy = font_of("VT323-Regular.ttf", "VT323", "Zqtwo", 700);
    let (light, heavy) = (light.to_str().unwrap(), heavy.to_str().unwrap());
    let mut fonts = told(&["Zqtwo", light, heavy]);
    for (weight, file) in [(700.0, heavy), (400.0, light), (700.0, heavy)] {
        let (a, b) = (advance(&mut fonts, "Zqtwo", weight), advance(&mut fonts, file, weight));
        assert!((a - b).abs() < 1e-9, "{weight}: {a} vs {b}");
    }
}

#[test]
fn another_family_is_no_weight_of_one_its_name_begins_with() {
    let one = font_of("Anton-Regular.ttf", "Anton", "Zqtho", 400);
    let two = font_of("ArchivoBlack-Regular.ttf", "Archivo Black", "Zqtho Woodenx", 700);
    let (one, two) = (one.to_str().unwrap(), two.to_str().unwrap());
    let mut fonts = told(&["Zqtho", "Zqtho Woodenx", one, two]);
    let by_file = advance(&mut fonts, one, 700.0);
    assert!((by_file - advance(&mut fonts, two, 700.0)).abs() > 1.0);
    assert!((advance(&mut fonts, "Zqtho", 700.0) - by_file).abs() < 1e-9);
}
