//! What never shows is left out before anything is made of it. A part comes
//! with all it can wear and have (its hats, its beards, another hairdo), each
//! piece shown by a setting: what an instance's own settings hide from the
//! film's beginning to its end would be laid out, planned and looked at in
//! every frame for nothing.

use std::collections::{BTreeMap, BTreeSet};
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
    // A place is looked for where it is shown: what a point is on, and what a
    // line or a formula names, stays in what shows it when nothing else does.
    // (Nothing reads a list of lines: what a figure takes is told by one.)
    let read: BTreeSet<&NodeId> = c.nodes.values().flat_map(Node::sources).collect();
    let alone = |id: &&NodeId| !read.contains(*id) && !unseen.contains(*id);
    let ends = c.rest.iter().chain([&c.output]);
    let mut from: Vec<NodeId> = ends.chain(c.nodes.keys().filter(alone)).cloned().collect();
    let kept = loop {
        let kept = below(c, from.clone(), &unseen);
        let mut lost = places(c, &kept);
        lost.retain(|id| !kept.contains(id));
        if lost.is_empty() {
            break kept;
        }
        let shown_by = above(c, lost, &kept);
        unseen.retain(|id| !shown_by.contains(id));
        from.extend(shown_by);
    };
    for n in c.nodes.values_mut() {
        if matches!(n.op.as_str(), "rig" | "scene2d") {
            for i in &mut n.items {
                i.source.take_if(|s| unseen.contains(s));
            }
        } else if let Some(left) = layers_left(n, &unseen) {
            let (left, had): (Vec<NodeId>, _) = (left.into_iter().cloned().collect(), n.inputs.len());
            n.inputs.retain(|_, s| left.contains(s));
            // (One that is left alone is all of it: laid over nothing it would
            // be taken to be as large as the frame.)
            let plain = n.params.is_empty() && n.timing.is_none() && n.timing_cues.is_none();
            if n.inputs.len() == 1 && had > 1 && plain {
                n.op = "opacity".into();
                n.params.insert("opacity".into(), Param::Number(1.0));
                n.inputs = n.inputs.values().map(|s| ("source".into(), s.clone())).collect();
            }
        }
    }
    c.nodes.retain(|id, _| kept.contains(id));
}

/// The layers of an `over` that are left without what is `unseen`. The lowest
/// is laid down as it is, the others with the node's params: the next takes its
/// place only where it has none. And an `over` that something else reads has a
/// layer.
fn layers_left<'a>(n: &'a Node, unseen: &BTreeSet<NodeId>) -> Option<Vec<&'a NodeId>> {
    let of = n.layers()?;
    let stays = !n.params.is_empty() || of.iter().all(|s| unseen.contains(*s));
    let left = |(k, s): &(usize, &NodeId)| !unseen.contains(*s) || stays && *k == 0;
    Some(of.into_iter().enumerate().filter(left).map(|(_, s)| s).collect())
}

/// Nodes and all that they read without what is `unseen`.
fn below(c: &Component, from: Vec<NodeId>, unseen: &BTreeSet<NodeId>) -> BTreeSet<NodeId> {
    let (mut met, mut open): (BTreeSet<NodeId>, _) = (from.iter().cloned().collect(), from);
    while let Some(n) = open.pop().map(|id| c.nodes.get(&id)) {
        let Some(n) = n else { continue };
        let goes = |port: &str| port == "source" && matches!(n.op.as_str(), "rig" | "scene2d");
        let items = n.items.iter().flat_map(|i| i.sources());
        let items = items
            .filter(|(port, s)| !goes(port) || !unseen.contains(*s))
            .map(|(_, s)| s);
        let of = layers_left(n, unseen).unwrap_or_else(|| n.inputs.values().chain(items).collect());
        for s in of {
            if met.insert(s.clone()) {
                open.push(s.clone());
            }
        }
    }
    met
}

/// Nodes and all that read them, up to those of `kept`.
fn above(c: &Component, from: Vec<NodeId>, kept: &BTreeSet<NodeId>) -> BTreeSet<NodeId> {
    let mut readers: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
    for (id, n) in c.nodes.iter().filter(|(id, _)| !kept.contains(*id)) {
        n.sources().for_each(|s| readers.entry(s).or_default().push(id));
    }
    let (mut met, mut open): (BTreeSet<NodeId>, _) = (from.iter().cloned().collect(), from);
    while let Some(id) = open.pop() {
        for r in readers.get(&id).into_iter().flatten() {
            if met.insert((*r).clone()) {
                open.push((*r).clone());
            }
        }
    }
    met
}

/// The nodes that points are on, and those that a line or a formula of `kept`
/// names.
fn places(c: &Component, kept: &BTreeSet<NodeId>) -> Vec<NodeId> {
    let on = c.points.values().filter_map(|p| p.on.as_ref());
    let first = |s: &String| s.split(['#', '.', '/']).next().unwrap_or(s).to_string();
    let mut out: Vec<NodeId> = on.map(first).filter(|id| c.nodes.contains_key(id)).collect();
    for id in kept {
        c.nodes.get(id).into_iter().for_each(|n| names(n, &c.nodes, &mut out));
    }
    out
}

/// Those of `of` that a node names in a line or a formula.
fn names(n: &Node, of: &BTreeMap<NodeId, Node>, out: &mut Vec<NodeId>) {
    // (Longer ones are outlines.)
    const LINE: usize = 200;
    let mut look = |s: &str| {
        let words = s.split(|c: char| !(c.is_alphanumeric() || "_-/".contains(c)));
        out.extend(words.filter_map(|w| Some(of.get_key_value(w)?.0.clone())));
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
        doc = crate::specialize::per_instance(&doc, &crate::snap::Given::of(&doc), &BTreeSet::new(), &mut None, |_| {
            true
        })
        .unwrap();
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
    fn what_a_point_is_on_stays_in_what_shows_it() {
        let part = |nodes: &str| -> Component {
            serde_json::from_str(&format!(
                r##"{{"output":"all","points":{{"seat":{{"on":"mark","at":[0,0]}}}},"nodes":{nodes}}}"##
            ))
            .unwrap()
        };
        let mut c = part(
            r##"{
          "stone":{"op":"path","params":{"kind":"circle","radius":9}},
          "dot":{"op":"path","params":{"kind":"circle","radius":1,"opacity":0}},
          "mark":{"op":"transform","params":{"position":[9,0]},"inputs":{"source":"dot"}},
          "soot":{"op":"path","params":{"kind":"circle","radius":1,"opacity":0}},
          "worn":{"op":"over","inputs":["mark","soot"]},
          "aged":{"op":"opacity","params":{"opacity":0},"inputs":{"source":"worn"}},
          "all":{"op":"over","inputs":["stone","aged","soot"]}}"##,
        );
        leave_out_of(&mut c);
        let left: Vec<&str> = c.nodes.keys().map(String::as_str).collect();
        assert_eq!(left, ["aged", "all", "dot", "mark", "stone", "worn"]);
        assert_eq!(c.nodes["all"].layers().unwrap(), ["stone", "aged"]);
        assert_eq!(c.nodes["worn"].inputs["source"], "mark");
    }

    #[test]
    fn a_place_that_is_shown_needs_no_hidden_way() {
        // (A yard by day, by night, and as a map of its places.)
        let nodes = r##"{
          "well":{"op":"path","params":{"kind":"circle","radius":9}},
          "crew":{"op":"path","params":{"kind":"circle","radius":4,"label":"on well"}},
          "yard":{"op":"over","inputs":["places","well","crew"]},
          "places":{"op":"opacity","params":{"opacity":0},"inputs":{"source":"map"}},
          "map":{"op":"over","inputs":["well","crew"]},
          "dark":{"op":"blur","params":{"radius":2},"inputs":{"source":"yard"}},
          "night":{"op":"opacity","params":{"opacity":0},"inputs":{"source":"dark"}},
          "all":{"op":"over","inputs":["yard","night"]}}"##;
        assert_eq!(left(nodes, "{}"), ["all", "crew", "well", "yard"]);
    }

    #[test]
    fn a_list_of_lines_stays_and_what_they_name() {
        let nodes = r##"{
          "table":{"op":"path","params":{"kind":"circle","radius":9}},
          "mark":{"op":"path","params":{"kind":"circle","radius":1,"opacity":0}},
          "gone":{"op":"path","params":{"kind":"circle","radius":1,"opacity":0}},
          "cup":{"op":"path","params":{"kind":"circle","radius":2}},
          "list":{"op":"snap","items":[{"what":"cup","to":"mark"}]},
          "all":{"op":"over","inputs":["table","mark","gone","cup"]}}"##;
        assert_eq!(left(nodes, "{}"), ["all", "cup", "list", "mark", "table"]);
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
