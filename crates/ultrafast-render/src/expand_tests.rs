//! What a film takes from packs comes to only so much (`FROM_PACKS`, small in
//! tests), whatever makes it so much.

use super::expand::FROM_PACKS;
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
fn what_a_film_takes_from_packs_comes_to_only_so_much() {
    let p = Packs::new("kinds");
    let none = || json!({});
    p.write("twice", doubled(5), "x5", none());
    p.write("endless", doubled(45), "x45", none());
    // Lit, it is copied for each way the light reaches it.
    let mut lit = doubled(45);
    lit.insert("lit".into(), json!({"op": "toon", "inputs": {"source": "x45"}}));
    p.write("lit", lit, "lit", none());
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
    // Cameras that all look at the same layers, which come from outside.
    let layers: Vec<String> = (0..60).map(|i| format!("l{i}")).collect();
    let mut seen: Map<String, Value> = layers
        .iter()
        .map(|l| (l.clone(), json!({"op": "path", "params": {"d": "M0 0h9v9h-9Z"}})))
        .collect();
    let items: Vec<Value> = layers
        .iter()
        .map(|l| json!({"id": l, "source": l, "parallax": 0.5}))
        .collect();
    seen.insert("world".into(), json!({"op": "scene2d", "items": items}));
    let cameras: Vec<String> = (0..70).map(|i| format!("c{i}")).collect();
    for (i, c) in cameras.iter().enumerate() {
        seen.insert(
            c.clone(),
            json!({"op": "camera2d", "inputs": {"scene": "world"}, "params": {"look": [i, 1], "zoom": 1.5}}),
        );
    }
    seen.insert("all".into(), json!({"op": "over", "inputs": cameras}));
    p.write("seen", seen, "all", none());
    let begun = std::time::Instant::now();
    for part in ["endless", "lit", "charts", "seen"] {
        let e = p
            .comes_to(&p.film(part, 0))
            .err()
            .unwrap_or_else(|| panic!("{part} is let through"));
        assert!(
            e.contains(&format!("comes to more than {FROM_PACKS} nodes")),
            "{part}: {e}"
        );
    }
    assert!(begun.elapsed().as_secs() < 30, "{:?}", begun.elapsed());
    // What is within it is as it was, and frozen it is the same.
    let doc = p.film("twice", 0);
    let few = p.comes_to(&doc).unwrap();
    assert!(few > 60 && few < 400, "{few}");
    let mut frozen = doc.clone();
    frozen.freeze().unwrap();
    assert_eq!(p.comes_to(&frozen).unwrap(), few);
    // The film's own nodes are not counted, and make room for no more of a
    // pack's.
    let many = p.comes_to(&p.film("twice", FROM_PACKS + 200)).unwrap();
    assert!(many > 2 * FROM_PACKS, "{many}");
    assert!(p.comes_to(&p.film("charts", FROM_PACKS + 200)).is_err());
    // A film without packs may come to as much as it does.
    let mut frozen = p.film("charts", 0);
    frozen.freeze().unwrap();
    let all = p.comes_to(&frozen).unwrap();
    assert!(all > FROM_PACKS, "{all}");
}
