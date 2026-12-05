//! What a film takes from packs is laid out in full, however much it comes
//! to: packs are drawn as the film's own nodes are.

use serde_json::{Map, Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use ultrafast_graph::Document;
use ultrafast_graph::pack::Store;

struct Packs(PathBuf);

impl Packs {
    fn new(name: &str) -> Packs {
        let root = std::env::temp_dir().join(format!("ultrafast-laidout-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("toys/1.0.0/parts")).unwrap();
        let about =
            r#"{"pack": 1, "name": "toys", "version": "1.0.0", "title": "Toys", "about": "x", "license": "CC0-1.0"}"#;
        std::fs::write(root.join("toys/1.0.0/pack.json"), about).unwrap();
        Packs(root)
    }

    fn write(&self, part: &str, nodes: Map<String, Value>, output: &str, params: Value) {
        let part_ = json!({"about": "x", "params": params, "nodes": nodes, "output": output});
        std::fs::write(self.0.join(format!("toys/1.0.0/parts/{part}.json")), part_.to_string()).unwrap();
    }

    /// A film of one part, over `own` nodes of its own.
    fn film(&self, part: &str, own: usize) -> Document {
        let mut nodes = Map::new();
        nodes.insert("a".into(), json!({"op": format!("toys:{part}")}));
        let mut layers = vec!["a".to_string()];
        for i in 0..own {
            nodes.insert(format!("n{i}"), json!({"op": "path", "params": {"d": "M0 0h2v2h-2Z"}}));
            layers.push(format!("n{i}"));
        }
        nodes.insert("o".into(), json!({"op": "over", "inputs": layers}));
        let film = json!({"version": 1, "format": {"width": 64, "height": 36, "fps": 30, "duration": 1}, "packs": {"toys": "1.0.0"},
            "nodes": nodes, "output": "o"});
        let mut d = Document::from_json(&film.to_string()).unwrap();
        d.load_packs(Arc::new(Store::new(vec![self.0.clone()])));
        assert!(
            d.pack_troubles().iter().all(|t| !t.error),
            "{part}: {:?}",
            d.pack_troubles()
        );
        d
    }

    fn comes_to(&self, doc: &Document) -> Result<usize, String> {
        super::laid_out_nodes(doc, &self.0).map_err(|e| e.to_string())
    }
}

impl Drop for Packs {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A drawing laid over itself, moved, `n` times: each time doubles it.
fn doubled(n: usize) -> Map<String, Value> {
    let mut nodes = Map::new();
    nodes.insert("x0".into(), json!({"op": "path", "params": {"d": "M0 0h9v9h-9Z"}}));
    for i in 1..=n {
        nodes.insert(
            format!("t{i}"),
            json!({"op": "transform", "inputs": {"source": format!("x{}", i - 1)}, "params": {"position": [i, 1]}}),
        );
        nodes.insert(
            format!("x{i}"),
            json!({"op": "over", "inputs": {"fg": format!("t{i}"), "bg": format!("x{}", i - 1)}}),
        );
    }
    nodes
}

#[test]
fn what_a_film_takes_from_packs_is_laid_out_in_full() {
    let p = Packs::new("kinds");
    let none = || json!({});
    p.write("twice", doubled(5), "x5", none());
    // Charts, whose values come from the part that uses them.
    let chart = json!({"c": {"op": "block", "params": {"kind": "bar_chart", "values": "$values", "duration": 100}}});
    p.write("chart", chart.as_object().unwrap().clone(), "c", json!({"values": [1]}));
    let values: Vec<usize> = (0..60).map(|k| k % 7 + 1).collect();
    let names: Vec<String> = (0..12).map(|i| format!("c{i}")).collect();
    let mut charts: Map<String, Value> = names
        .iter()
        .map(|n| (n.clone(), json!({"op": ":chart", "params": {"values": values}})))
        .collect();
    charts.insert("o".into(), json!({"op": "over", "inputs": names}));
    p.write("charts", charts, "o", none());
    // As much as it is, with the film's own nodes or without: as it is frozen,
    // when it is all the film's own.
    for own in [0, 5_000] {
        for part in ["twice", "charts"] {
            let doc = p.film(part, own);
            let all = p.comes_to(&doc).unwrap();
            let mut frozen = doc.clone();
            frozen.freeze().unwrap();
            assert_eq!(p.comes_to(&frozen).unwrap(), all, "{part} {own}");
            assert!(all > own, "{part} {own}: {all}");
        }
    }
    assert!(p.comes_to(&p.film("charts", 0)).unwrap() > 4_000);
}
