//! What `ultrafast check` says about documents that go wrong in ways films
//! tripped over, always as JSON.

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
