//! Long films looked through for what is wrong with them, a window at a time.

use super::held::stage;
use super::*;

/// A shot of 15 s for each of `far`: somebody is to touch what is that far off.
fn reaching(far: &[usize]) -> Document {
    let mut nodes = json!({"out": {"op": "sequence", "items": []}});
    for (k, x) in far.iter().enumerate() {
        nodes[format!("man{k}")] = json!({"op": "person", "params": {"position": [900, 900]},
            "items": [{"do": "touch", "to": [900 + x, 700], "at": 1, "until": 3}]});
        let shot = json!({"source": format!("man{k}"), "start": 15 * k});
        nodes["out"]["items"].as_array_mut().unwrap().push(shot);
    }
    let mut doc = stage(nodes);
    doc.format.duration = 15.0 * far.len() as f64;
    doc
}

/// Its windows are laid out side by side: what is wrong is said in the order it comes
/// in the film all the same, and once, though a shot shows in two of them.
#[test]
fn what_is_wrong_in_a_long_film_is_said_in_its_order() {
    let far = [600, 100, 700, 800, 100, 600, 900, 700, 100, 600, 800, 900];
    let doc = reaching(&far);
    let short = (0..far.len()).filter(|k| far[*k] > 100);
    let short: Vec<String> = short.map(|k| format!("out/{k}/man{k}/figure#bring@1")).collect();
    for _ in 0..4 {
        let said = misses(&doc, Path::new("."));
        let who: Vec<&String> = said.iter().map(|p| &p.node).collect();
        assert_eq!(who, short.iter().collect::<Vec<_>>(), "{said:?}");
    }
}
