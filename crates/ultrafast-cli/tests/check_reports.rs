//! What `ultrafast check` says about documents that go wrong in ways films
//! tripped over, always as JSON.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Command, Output};

fn run(name: &str, args: &[&str], doc: &str) -> (Output, PathBuf) {
    let root = std::env::temp_dir().join(format!("ultrafast-check-reports-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join("doc.json");
    std::fs::write(&path, doc).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_ultrafast"))
        .args(&args[..1])
        .arg(&path)
        .args(&args[1..])
        .current_dir(&root)
        .output()
        .unwrap();
    (out, root)
}

fn check(name: &str, doc: &str) -> (Value, Option<i32>) {
    let (out, root) = run(name, &["check"], doc);
    let _ = std::fs::remove_dir_all(&root);
    let report = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "{e}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )
    });
    (report, out.status.code())
}

fn doc(nodes: Value, output: &str) -> String {
    json!({"version": 1, "output": output, "nodes": nodes,
        "format": {"width": 64, "height": 64, "fps": 30, "duration": 4.0}})
    .to_string()
}

#[test]
fn a_document_that_cannot_be_read_is_reported_as_json() {
    let cycle = doc(
        json!({"a": {"op": "opacity", "inputs": {"source": "b"}}, "b": {"op": "opacity", "inputs": {"source": "a"}}}),
        "a",
    );
    let (r, code) = check("cycle", &cycle);
    assert_eq!((r["ok"].clone(), code), (json!(false), Some(1)));
    assert_eq!(r["issues"][0]["message"], "cycle: `a` reads `b` reads `a`", "{r}");
    assert_eq!(r["issues"][0]["severity"], "error");

    let broken = doc(json!({"a": {"op": "solid", "params": {"color": "#fff"}}}), "a").replace("\"#fff\"", "\"#fff\" 3");
    let (r, code) = check("broken", &broken);
    assert_eq!((r["ok"].clone(), code), (json!(false), Some(1)));
    assert_eq!(r["issues"][0]["node"], "a", "{r}");
    assert!(
        r["issues"][0]["message"].as_str().unwrap().contains("param `color`"),
        "{r}"
    );
}

fn warnings(name: &str, nodes: Value, output: &str) -> Vec<(String, String)> {
    let (r, code) = check(name, &doc(nodes, output));
    assert_eq!((r["ok"].clone(), code), (json!(true), Some(0)), "{r}");
    let s = |v: &Value| v.as_str().unwrap().to_string();
    r["issues"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["severity"] == "warning")
        .map(|i| (s(&i["node"]), s(&i["message"])))
        .collect()
}

fn word() -> Value {
    json!({"op": "text", "params": {"text": "Aa", "size": 20}})
}

fn zoom(source: &str, scale: Value) -> Value {
    json!({"op": "transform", "inputs": {"source": source}, "params": {"scale": scale}})
}

#[test]
fn a_zoom_over_a_shader_that_reads_text_is_flagged() {
    let nodes = |scale: Value, op: Value| {
        let mut look = op;
        look["inputs"] = json!({if look["op"] == "shader" { "in0" } else { "source" }: "word"});
        json!({"word": word(), "look": look, "cam": zoom("look", scale)})
    };
    let shader =
        || json!({"op": "shader", "params": {"code": "float4 shade(float2 pos, float px) { return input(0, pos); }"}});
    let push = json!({"keys": [{"t": 0, "v": [1]}, {"t": 4, "v": [3]}]});
    let w = warnings("zoom", nodes(push.clone(), shader()), "cam");
    assert!(w.len() == 1 && w[0].0 == "cam", "{w:?}");
    assert!(
        w[0].1.contains("3.0 times") && w[0].1.contains("`look` (shader)"),
        "{w:?}"
    );
    // Under a composite too.
    let mut n = nodes(push.clone(), shader());
    n["bg"] = json!({"op": "solid"});
    n["both"] = json!({"op": "over", "inputs": {"fg": "look", "bg": "bg"}});
    n["cam"]["inputs"]["source"] = json!("both");
    let w = warnings("zoom-both", n, "cam");
    assert!(w.len() == 1 && w[0].0 == "cam", "{w:?}");
    // Sharp through these; not zoomed in; a shader that reads nothing.
    for look in [
        json!({"op": "crop", "params": {"rect": [0, 0, 64, 64]}}),
        json!({"op": "wave"}),
        json!({"op": "blur", "params": {"radius": 1}}),
    ] {
        assert_eq!(warnings("zoom-ok", nodes(push.clone(), look), "cam"), []);
    }
    assert_eq!(warnings("zoom-none", nodes(json!(1), shader()), "cam"), []);
    let mut alone = shader();
    alone["params"]["code"] = json!("float4 shade(float2 pos, float px) { return float4(1.0); }");
    let n = json!({"s": alone, "cam": zoom("s", push)});
    assert_eq!(warnings("zoom-alone", n, "cam"), []);
}

#[test]
fn a_layer_too_many_transforms_show_at_once_is_flagged() {
    let stamps = |n: usize, scale: f64, in_turn: bool| {
        let mut nodes = json!({"word": word(), "o0": {"op": "solid"}});
        for i in 0..n {
            nodes[format!("c{i}")] = zoom("word", json!(scale));
            let mut o = json!({"op": "over", "inputs": {"fg": format!("c{i}"), "bg": format!("o{i}")}});
            if in_turn {
                o["timing"] = json!({"in": 0.25 * i as f64, "out": 0.25 * (i + 1) as f64});
            }
            nodes[format!("o{}", i + 1)] = o;
        }
        nodes
    };
    let w = warnings("share", stamps(12, 4.0, false), "o12");
    assert!(
        w.len() == 1 && w[0].0 == "word" && w[0].1.contains("12 transforms") && w[0].1.contains("4.0 times"),
        "{w:?}"
    );
    // (Its one drawing is as fine as a zoom this small needs.)
    assert_eq!(warnings("share-sharp", stamps(12, 2.0, false), "o12"), []);
    assert_eq!(warnings("share-turn", stamps(12, 4.0, true), "o12"), []);
    assert_eq!(warnings("share-few", stamps(8, 4.0, false), "o8"), []);
}

/// A render nobody checked still says which params it could not use.
#[test]
fn a_render_says_which_params_it_cannot_use() {
    let nodes = json!({"a": {"op": "solid", "params": {"colour": "#fff"}}, "b": {"op": "opacity",
        "inputs": {"source": "a"}, "params": {"opacity": "half"}}});
    let (out, root) = run("render", &["render", "--at", "0", "--out", "f.png"], &doc(nodes, "b"));
    let _ = std::fs::remove_dir_all(&root);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("`a`") && err.contains("colour"), "{err}");
    assert!(err.contains("`b`") && err.contains("opacity"), "{err}");
}

/// A 3D object or a sound where a picture belongs is named, by `check` and by
/// a render, however the film reads it.
#[test]
fn an_object_used_as_a_picture_is_an_error() {
    let film = |object: &str, nodes: Value| {
        let mut all = json!({"x": {"op": object}, "bg": {"op": "solid"}});
        for (id, n) in nodes.as_object().unwrap() {
            all[id] = n.clone();
        }
        all
    };
    let on = |op: &str| json!({"n": {"op": op, "inputs": {"source": "x"}}});
    let cases = [
        ("mesh", on("transform"), "node `n` input `source`: `x` is a 3D object"),
        ("mesh", on("blur"), "node `n` input `source`: `x` is a 3D object"),
        ("audio", on("transform"), "node `n` input `source`: `x` is a sound"),
        ("light", on("opacity"), "node `n` input `source`: `x` is a 3D light"),
        (
            "audio",
            json!({"n": {"op": "over", "inputs": {"fg": "x", "bg": "bg"}}}),
            "node `n` input `fg`: `x` is a sound",
        ),
        (
            "mesh",
            json!({"n": {"op": "shader", "inputs": {"in0": "x"},
                "params": {"code": "float4 shade(float2 pos, float px) { return input(0, pos); }"}}}),
            "node `n` input `in0`: `x` is a 3D object",
        ),
        // Only there later.
        (
            "mesh",
            json!({"t": {"op": "transform", "inputs": {"source": "x"}, "timing": {"in": 2, "out": 3}},
                "n": {"op": "over", "inputs": {"fg": "t", "bg": "bg"}}}),
            "node `t` input `source`: `x` is a 3D object",
        ),
        (
            "audio",
            json!({"n": {"op": "toon", "inputs": {"source": "x"}}}),
            "`x` is a sound",
        ),
    ];
    for (i, (object, nodes, says)) in cases.into_iter().enumerate() {
        let doc = doc(film(object, nodes), "n");
        let (r, code) = check(&format!("object-{i}"), &doc);
        assert_eq!((r["ok"].clone(), code), (json!(false), Some(1)), "{r}");
        let issues = r["issues"].as_array().unwrap();
        assert!(
            issues
                .iter()
                .any(|i| i["severity"] == "error" && i["message"].as_str().unwrap().contains(says)),
            "{says}: {r}"
        );
        let (out, root) = run(
            &format!("object-render-{i}"),
            &["render", "--at", "0", "--out", "f.png"],
            &doc,
        );
        let _ = std::fs::remove_dir_all(&root);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{says}: {err}");
        assert!(err.contains(says) && !err.contains("panicked"), "{says}: {err}");
    }
}

/// A sound laid over the picture as its top layer, to export the film with
/// it: the export says what to do instead, and leaves nothing behind.
#[test]
fn an_export_with_a_sound_over_its_picture_says_so() {
    let doc = doc(
        json!({"bg": {"op": "solid", "params": {"color": "#336699"}},
            "tone": {"op": "audio", "params": {"src": "tone.wav"}},
            "film": {"op": "over", "inputs": ["bg", "tone"]}}),
        "film",
    );
    let (r, code) = check("sound-over", &doc);
    assert_eq!((r["ok"].clone(), code), (json!(false), Some(1)), "{r}");
    let says = "`tone` is a sound (`audio`), not an image: it plays without being connected to anything";
    assert!(
        r["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["message"].as_str().unwrap().contains(says)),
        "{r}"
    );
    // (Without ffmpeg there is no export to test.)
    let root = std::env::temp_dir().join(format!(
        "ultrafast-check-reports-{}-sound-over-export",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("doc.json"), &doc).unwrap();
    let made = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i", "sine=duration=1"])
        .arg(root.join("tone.wav"))
        .status();
    if !made.is_ok_and(|s| s.success()) {
        let _ = std::fs::remove_dir_all(&root);
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_ultrafast"))
        .args(["export", "doc.json", "out.mp4"])
        .env("ULTRAFAST_NVENC", "0")
        .current_dir(&root)
        .output()
        .unwrap();
    let mut left: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| !matches!(n.as_str(), "doc.json" | "tone.wav"))
        .collect();
    left.sort();
    let _ = std::fs::remove_dir_all(&root);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains(says) && !err.contains("panicked"), "{err}");
    assert!(left.is_empty(), "{left:?}");
}
