//! `ultrafast edit` saves the edited document where it read it, as
//! `ultrafast_edit` does (it used to say what changed and keep nothing
//! unless asked with `--out`); `--out` saves it elsewhere and leaves the
//! document as it was; an edit that fails saves nothing.

ultrafast_test_cache::own!();

use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Output};

fn edit(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ultrafast"))
        .current_dir(dir)
        .arg("edit")
        .args(args)
        .output()
        .unwrap()
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn an_edit_is_saved_in_the_document_or_where_out_says() {
    let dir = std::env::temp_dir().join(format!("ultrafast-edit-saves-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let film = dir.join("film.json");
    std::fs::write(
        &film,
        json!({
            "version": 1,
            "format": {"width": 64, "height": 64, "fps": 30, "duration": 1},
            "output": "o",
            "nodes": {
                "bg": {"op": "solid", "params": {"color": "#101010"}},
                "dot": {"op": "shape", "params": {"size": [8, 8],
                        "center": {"keys": [[0, [8, 8], "out_cubic"], [1, [56, 56]]]}}},
                "o": {"op": "over", "inputs": ["bg", "dot"]}
            }
        })
        .to_string(),
    )
    .unwrap();
    let color = |v: &Value| v["nodes"]["bg"]["params"]["color"].clone();

    // In place.
    std::fs::write(
        dir.join("edits.json"),
        r##"[{"edit": "set_param", "node": "bg", "param": "color", "value": "#ff80ff"}]"##,
    )
    .unwrap();
    let o = edit(&dir, &["film.json", "edits.json"]);
    let said = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(said.contains("-> film.json"), "{said}");
    let saved = read(&film);
    assert_eq!(color(&saved), json!("#ff80ff"));
    // In the forms it was written in.
    assert_eq!(
        saved["nodes"]["dot"]["params"]["center"]["keys"],
        json!([[0.0, [8.0, 8.0], "out_cubic"], [1.0, [56.0, 56.0]]])
    );
    assert_eq!(saved["nodes"]["o"]["inputs"], json!(["bg", "dot"]));

    // Elsewhere, with --out: the document stays as it is.
    let before = std::fs::read(&film).unwrap();
    std::fs::write(
        dir.join("again.json"),
        r##"[{"edit": "set_param", "node": "bg", "param": "color", "value": "#00ff00"}]"##,
    )
    .unwrap();
    let o = edit(&dir, &["film.json", "again.json", "--out", "other.json"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(String::from_utf8_lossy(&o.stdout).contains("-> other.json"));
    assert_eq!(color(&read(&dir.join("other.json"))), json!("#00ff00"));
    assert_eq!(std::fs::read(&film).unwrap(), before);

    // A batch that fails is not saved, none of it.
    std::fs::write(
        dir.join("bad.json"),
        r##"[{"edit": "set_param", "node": "bg", "param": "color", "value": "#0000ff"},
            {"edit": "remove_node", "id": "nothing_by_this_name"}]"##,
    )
    .unwrap();
    let o = edit(&dir, &["film.json", "bad.json"]);
    assert!(!o.status.success());
    assert_eq!(std::fs::read(&film).unwrap(), before);
    let _ = std::fs::remove_dir_all(&dir);
}
