//! What never shows is left out before anything is made of it. A part comes
//! with all it can wear and have (its hats, its beards, another hairdo), each
//! piece shown by a setting: what an instance's own settings hide from the
//! film's beginning to its end would be laid out, planned and looked at in
//! every frame for nothing.

use std::collections::BTreeSet;
use ultrafast_graph::{Component, Document, Node, NodeId, Param};

/// Whether a component of `doc` has pieces that never show.
pub fn used_by(doc: &Document) -> bool {
    doc.components.values().any(|c| c.nodes.values().any(hides_itself))
}

/// Takes them out of the components whose settings have their values.
pub fn leave_out(doc: &mut Document) {
    for c in doc.components.values_mut() {
        leave_out_of(c);
    }
}

/// Whether a node's own opacity hides it at any time. (An `over`'s hides only
/// what it lays over the rest.)
fn hides_itself(n: &Node) -> bool {
    let opacity = || matches!(n.params.get("opacity"), Some(Param::Number(o)) if *o == 0.0);
    matches!(n.op.as_str(), "path" | "text" | "opacity") && opacity()
}

/// Whether nothing of a node shows when nothing of `unseen` does.
fn made_of(n: &Node, unseen: &BTreeSet<NodeId>) -> bool {
    match n.op.as_str() {
        "opacity" | "transform" | "toon" | "relight" => n.inputs.get("source").is_some_and(|s| unseen.contains(s)),
        "over" => n
            .layers()
            .is_some_and(|of| !of.is_empty() && of.iter().all(|s| unseen.contains(*s))),
        _ => false,
    }
}

fn leave_out_of(c: &mut Component) {
    let mut unseen: BTreeSet<NodeId> = (c.nodes.iter().filter(|(_, n)| hides_itself(n)))
        .map(|(id, _)| id.clone())
        .collect();
    if unseen.is_empty() {
        return;
    }
    loop {
        let more: Vec<NodeId> = (c.nodes.iter())
            .filter(|(id, n)| !unseen.contains(*id) && made_of(n, &unseen))
            .map(|(id, _)| id.clone())
            .collect();
        if more.is_empty() {
            break;
        }
        unseen.extend(more);
    }
    for n in c.nodes.values_mut() {
        if matches!(n.op.as_str(), "rig" | "scene2d") {
            for i in &mut n.items {
                i.source.take_if(|s| unseen.contains(s));
            }
        } else if let Some(lowest) = n.layers().map(|of| of[0].clone()) {
            // (The lowest layer is laid down as it is, the others with the
            // node's params: the next takes its place only where it has none.
            // And an `over` that something else reads has a layer.)
            let stays = !n.params.is_empty() || n.inputs.values().all(|s| unseen.contains(s));
            n.inputs.retain(|_, s| !unseen.contains(s) || stays && *s == lowest);
        }
    }
    // What nothing reads now goes with them, and all that only they read.
    let of_them = below(c, unseen.into_iter().collect());
    let others = |id: &&NodeId| !of_them.contains(*id);
    let mut kept: Vec<NodeId> = c.nodes.keys().filter(others).cloned().collect();
    let mut named = Vec::new();
    for id in &kept {
        names(&c.nodes[id], &of_them, &mut named);
    }
    let points = c.points.values().filter_map(|p| p.on.as_ref());
    let on = points.map(|s| s.split(['#', '.']).next().unwrap_or(s).to_string());
    kept.extend(named.into_iter().chain(on).chain(c.rest.clone()));
    kept.push(c.output.clone());
    let kept = below(c, kept);
    c.nodes.retain(|id, _| kept.contains(id));
}

/// Nodes and all that they read.
fn below(c: &Component, from: Vec<NodeId>) -> BTreeSet<NodeId> {
    let (mut met, mut open): (BTreeSet<NodeId>, _) = (from.iter().cloned().collect(), from);
    while let Some(id) = open.pop() {
        for s in c.nodes.get(&id).into_iter().flat_map(reads) {
            if met.insert(s.clone()) {
                open.push(s.clone());
            }
        }
    }
    met
}

/// The nodes a node reads.
fn reads(n: &Node) -> impl Iterator<Item = &NodeId> {
    n.inputs
        .values()
        .chain(n.items.iter().flat_map(|i| i.sources().map(|(_, s)| s)))
}

/// Those of `of` that a node names in a line or a formula.
fn names(n: &Node, of: &BTreeSet<NodeId>, out: &mut Vec<NodeId>) {
    // (Longer ones are outlines.)
    const LINE: usize = 200;
    let mut look = |s: &str| {
        let words = s.split(|c: char| !(c.is_alphanumeric() || "_-/".contains(c)));
        out.extend(words.filter_map(|w| of.get(w)).cloned());
    };
    for p in n.params.values().chain(n.items.iter().flat_map(|i| i.params.values())) {
        p.each(&mut |p| match p {
            Param::Text(s) if s.len() <= LINE => look(s),
            Param::Expr { expr } => expr.sources().iter().for_each(|s| look(s)),
            _ => {}
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn left(nodes: &str, params: &str) -> Vec<String> {
        let mut doc = Document::from_json(&format!(
            r##"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":2}},"output":"a",
            "components":{{"who":{{"output":"all","params":{params},"nodes":{nodes}}}}},
            "nodes":{{"a":{{"op":"who"}}}}}}"##
        ))
        .unwrap();
        doc = crate::specialize::per_instance(&doc, &crate::snap::Given::of(&doc), &BTreeSet::new(), |_| true).unwrap();
        let (used, all) = (used_by(&doc), doc.components["who@a"].nodes.len());
        leave_out(&mut doc);
        doc.flatten().unwrap();
        let left: Vec<NodeId> = doc.components["who@a"].nodes.keys().cloned().collect();
        assert!(used || left.len() == all);
        left
    }

    #[test]
    fn what_settings_hide_is_left_out_and_all_that_is_only_for_it() {
        let nodes = r##"{
          "head":{"op":"path","params":{"kind":"circle","radius":9}},
          "crown":{"op":"path","params":{"kind":"circle","radius":9,"opacity":{"expr":"step(0.5, $hat)"}}},
          "band":{"op":"path","params":{"kind":"circle","radius":9,"opacity":{"expr":"step(0.5, $hat)"}}},
          "hat":{"op":"over","inputs":["crown","band"]},
          "straw":{"op":"path","params":{"kind":"circle","radius":9}},
          "worn":{"op":"opacity","params":{"opacity":{"expr":"step(1.5, $hat)"}},"inputs":{"source":"straw"}},
          "all":{"op":"over","inputs":["head","hat","worn"]}}"##;
        assert_eq!(left(nodes, r#"{"hat":0}"#), ["all", "head"]);
        assert_eq!(left(nodes, r#"{"hat":1}"#), ["all", "band", "crown", "hat", "head"]);
        assert_eq!(left(nodes, r#"{"hat":2}"#).len(), 7);
        // One that comes and goes may show.
        assert_eq!(left(nodes, r#"{"hat":{"keys":[[0,0],[1,2]]}}"#).len(), 7);
    }

    #[test]
    fn what_is_named_or_read_otherwise_stays() {
        // (A shape that another follows, and one an effect reads.)
        let nodes = r##"{
          "way":{"op":"path","params":{"kind":"circle","radius":9,"opacity":0}},
          "soft":{"op":"path","params":{"kind":"circle","radius":9,"opacity":0}},
          "blur":{"op":"blur","params":{"radius":2},"inputs":{"source":"soft"}},
          "dot":{"op":"path","params":{"kind":"circle","radius":2,"label":"on way"}},
          "gone":{"op":"path","params":{"kind":"circle","radius":2,"opacity":0}},
          "all":{"op":"over","inputs":["way","blur","dot","gone"]}}"##;
        let doc = left(nodes, "{}");
        assert_eq!(doc, ["all", "blur", "dot", "soft", "way"]);
    }

    #[test]
    fn a_layer_laid_down_first_keeps_its_place_under_ones_with_params() {
        let nodes = r##"{
          "under":{"op":"path","params":{"kind":"circle","radius":9,"opacity":0}},
          "a":{"op":"path","params":{"kind":"circle","radius":9}},
          "b":{"op":"path","params":{"kind":"circle","radius":9,"opacity":0}},
          "all":{"op":"over","params":{"opacity":0.5},"inputs":["under","a","b"]}}"##;
        assert_eq!(left(nodes, "{}"), ["a", "all", "under"]);
    }

    #[test]
    fn of_layers_that_all_are_hidden_one_stays_for_what_reads_them() {
        let nodes = r##"{
          "yard":{"op":"path","params":{"kind":"circle","radius":9}},
          "rain":{"op":"path","params":{"kind":"circle","radius":9,"opacity":0}},
          "snow":{"op":"path","params":{"kind":"circle","radius":9,"opacity":0}},
          "weather":{"op":"over","inputs":["rain","snow"]},
          "soft":{"op":"blur","params":{"radius":2},"inputs":{"source":"weather"}},
          "all":{"op":"over","inputs":["yard","soft"]}}"##;
        assert_eq!(left(nodes, "{}"), ["all", "rain", "soft", "weather", "yard"]);
        // (A plane of a scene goes with it.)
        let (before, _) = nodes.split_once(r#""soft""#).unwrap();
        let scene = r#""all":{"op":"scene2d","items":[{"source":"yard"},{"source":"weather","parallax":0.5}]}}"#;
        assert_eq!(left(&format!("{before}{scene}"), "{}"), ["all", "yard"]);
    }

    #[test]
    fn a_bone_stays_when_what_it_shows_goes() {
        let nodes = r##"{
          "arm":{"op":"path","params":{"kind":"circle","radius":9}},
          "ring":{"op":"path","params":{"kind":"circle","radius":2,"opacity":{"expr":"$ring"}}},
          "all":{"op":"rig","items":[{"id":"arm","source":"arm","pivot":[0,0]},{"id":"finger","parent":"arm","source":"ring","pivot":[0,9]}]}}"##;
        assert_eq!(left(nodes, r#"{"ring":0}"#), ["all", "arm"]);
    }
}
