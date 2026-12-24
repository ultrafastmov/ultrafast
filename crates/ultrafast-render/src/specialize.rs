//! Components whose nodes expand from their params before rendering
//! (captions, blocks, code, clip cameras, SVG and Lottie files) can only
//! expand once an instance gives those params values. Such a component gets
//! a copy per instance with the instance's values substituted in, so its
//! nodes expand like the document's own, wherever it is used.

use crate::snap::Given;
use std::collections::{BTreeMap, BTreeSet};
use ultrafast_graph::rig::{is_slot, mark_things, names_things, posing};
use ultrafast_graph::{Component, Document, Item, Node, NodeId, Param, outside};

/// Nesting deeper than this is left to flattening (which rejects cycles).
const DEPTH: usize = 32;

/// The document with every instance of a component that holds a node `takes`
/// says (itself, or through the components it instances) given a copy of its
/// own, named `component@instance/path`; None when there is none. Names of
/// points an instance gives are noted as its graph's. Settings named in
/// `later` that an instance doesn't give are left as they are written: what
/// they are is known later.
pub fn per_instance(
    doc: &Document,
    given: &Given,
    later: &BTreeSet<String>,
    takes: impl Fn(&Node) -> bool,
) -> Option<Document> {
    // (What an instance has a figure do names what is around it: its copy
    // says where that is.)
    let nodes = doc
        .nodes
        .values()
        .chain(doc.components.values().flat_map(|c| c.nodes.values()));
    let mut holds: BTreeSet<String> = nodes
        .filter(|n| names_things(&n.items))
        .flat_map(|n| goes_through(doc, &n.op))
        .collect();
    loop {
        let before = holds.len();
        for (name, c) in &doc.components {
            let any = |(id, n): (&String, &Node)| takes(n) || given.names(doc, name, id, n) || holds.contains(&n.op);
            if !holds.contains(name) && c.nodes.iter().any(any) {
                holds.insert(name.clone());
            }
        }
        if holds.len() == before {
            break;
        }
    }
    if holds.is_empty() {
        return None;
    }
    let mut out = doc.clone();
    let mut made = BTreeMap::new();
    for (id, node) in out.nodes.iter_mut() {
        if holds.contains(&node.op) {
            given.scope(&node.op, &mut node.params, "");
            let from = Copied {
                doc,
                given,
                later,
                holds: &holds,
            };
            let mut items = given_items(doc, node);
            mark_things(&mut items, "");
            node.op = from.copy_for(node, &items, id, 0, &mut made);
        }
    }
    // Every use now has its own copy; the originals' nodes could not expand.
    for name in &holds {
        out.components.remove(name);
    }
    out.components.extend(made);
    Some(out)
}

/// The components that what an instance of `op` has a figure do goes through
/// to it, itself first. None when it goes nowhere.
fn goes_through(doc: &Document, op: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut at = op;
    while let Some(c) = doc.components.get(at) {
        if out.iter().any(|o| o == at) {
            break;
        }
        out.push(at.to_string());
        match c.rest.as_ref().and_then(|r| c.nodes.get(r)) {
            Some(n) => at = &n.op,
            None => break,
        }
    }
    match doc.components.get(op).is_some_and(|c| c.rest.is_some()) {
        true => out,
        false => Vec::new(),
    }
}

/// Takes the items an instance gives its component: the copy holds them.
fn given_items(doc: &Document, node: &mut Node) -> Vec<Item> {
    match doc.components.get(&node.op).is_some_and(|c| c.rest.is_some()) {
        true => std::mem::take(&mut node.items),
        false => Vec::new(),
    }
}

struct Copied<'a> {
    doc: &'a Document,
    given: &'a Given,
    later: &'a BTreeSet<String>,
    holds: &'a BTreeSet<String>,
}

impl Copied<'_> {
    /// A copy of what `node` is an instance of, with what it gives: its name.
    fn copy_for(
        &self,
        node: &Node,
        items: &[Item],
        path: &str,
        depth: usize,
        made: &mut BTreeMap<String, Component>,
    ) -> String {
        let (name, params) = (node.op.as_str(), &node.params);
        let Some(c) = self.doc.components.get(name) else {
            return name.to_string();
        };
        // (A pose it has a figure get into goes by the setting of that pose.)
        let own = posing(|pose| c.params.contains_key(&format!("pose_{pose}")), params, items);
        let (params, items) = own.as_ref().map_or((params, items), |(p, i)| (p, i.as_slice()));
        if depth > DEPTH {
            return name.to_string();
        }
        // (A preset there is none of is said when the document is flattened.)
        let given = c.given(params).unwrap_or_else(|_| ultrafast_graph::settings::Given {
            values: c.params.clone().into_iter().chain(params.clone()).collect(),
            ..Default::default()
        });
        let mut values = given.values;
        let mut copy = c.clone();
        if self.later.iter().any(|k| values.contains_key(k)) {
            copy.params = values.clone();
            values.retain(|k, _| !self.later.contains(k) || params.contains_key(k));
        }
        copy.give_rest(&given.rest, items);
        // (Given once: the node may have become something else by the time the
        // document is flattened.)
        copy.rest = None;
        empty_slots(&mut copy, &node.inputs);
        // (A place its own settings name is one of its own: formulas read
        // names that say whose they are.)
        let mut places = values.clone();
        places.retain(|k, _| !params.contains_key(k));
        self.given.scope(name, &mut places, &format!("{path}/"));
        let places: BTreeMap<_, _> = values.clone().into_iter().chain(places).collect();
        // (What copies with clocks of their own are made of reads them on this
        // instance's clock.)
        let ahead = outside::run_ahead(&copy.nodes);
        let here = format!("{path}/");
        let outside = match ahead.is_empty() {
            true => Default::default(),
            false => (outside::given(&values, &here), outside::given(&places, &here)),
        };
        let given = |of: &BTreeMap<String, Param>, ahead: bool| {
            let (values, places) = if ahead {
                (&outside.0, &outside.1)
            } else {
                (&values, &places)
            };
            let values = |p: &Param| {
                if matches!(p, Param::Expr { .. }) {
                    places
                } else {
                    values
                }
            };
            (of.iter())
                .map(|(k, v)| (k.clone(), v.with_settings(values(v)).unwrap_or_else(|_| v.clone())))
                .collect::<BTreeMap<_, _>>()
        };
        for (id, n) in copy.nodes.iter_mut() {
            let ahead = ahead.contains(id);
            n.params = given(&n.params, ahead);
            for i in &mut n.items {
                i.params = given(&i.params, ahead);
            }
            if self.holds.contains(&n.op) {
                let op = n.op.clone();
                self.given.scope(&op, &mut n.params, &format!("{path}/"));
                let mut items = given_items(self.doc, n);
                mark_things(&mut items, &format!("{path}/"));
                n.op = self.copy_for(n, &items, &format!("{path}/{id}"), depth + 1, made);
            }
        }
        let named = format!("{name}@{path}");
        made.insert(named.clone(), copy);
        named
    }
}

/// Takes out what figures' slots would show of inputs that nothing is
/// connected to: an empty layer costs as much as a full one.
fn empty_slots(c: &mut Component, inputs: &BTreeMap<String, NodeId>) {
    let optional = std::mem::take(&mut c.optional);
    let none = |s: &String| {
        let port = s.strip_prefix('$');
        port.is_some_and(|p| optional.iter().any(|o| o == p) && !inputs.contains_key(p))
    };
    for n in c.nodes.values_mut().filter(|n| n.op == "rig") {
        for i in n.items.iter_mut().filter(|i| is_slot(i)) {
            i.source.take_if(|s| none(s));
        }
    }
    c.optional = optional;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instances_of_expanding_components_get_their_own_copies() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":2},"output":"b",
            "components":{
              "subs":{"output":"c","params":{"words":"","tint":"#fff"},
                "nodes":{"c":{"op":"captions","params":{"words":"$words","color":"$tint"}}}},
              "card":{"output":"s","params":{"line":""},
                "nodes":{"s":{"op":"subs","params":{"words":"$line"}}}},
              "plain":{"output":"x","nodes":{"x":{"op":"solid"}}}},
            "nodes":{
              "a":{"op":"subs","params":{"words":"0 1 hello"}},
              "b":{"op":"card","params":{"line":"0 1 world"}},
              "p":{"op":"plain"}}}"##,
        )
        .unwrap();
        let (given, none) = (Given::of(&doc), BTreeSet::new());
        let d = per_instance(&doc, &given, &none, |n| n.op == "captions").unwrap();
        assert_eq!(d.nodes["a"].op, "subs@a");
        assert_eq!(d.nodes["b"].op, "card@b");
        assert_eq!(d.nodes["p"].op, "plain");
        let a = &d.components["subs@a"].nodes["c"];
        assert_eq!(a.params["words"], Param::Text("0 1 hello".into()));
        assert_eq!(a.params["color"], Param::Text("#fff".into()));
        let inner = &d.components["card@b"].nodes["s"];
        assert_eq!(inner.op, "subs@b/s");
        assert_eq!(
            d.components["subs@b/s"].nodes["c"].params["words"],
            Param::Text("0 1 world".into())
        );
        assert!(!d.components.contains_key("subs") && !d.components.contains_key("card"));
        assert!(d.components.contains_key("plain"));
        assert!(per_instance(&doc, &given, &none, |n| n.op == "block").is_none());
    }

    #[test]
    fn copies_take_presets_and_what_goes_to_the_rest() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":2},"output":"a",
            "components":{"subs":{"output":"c","rest":"c","params":{"tint":"#fff"},
              "presets":{"red":{"tint":"#f00","size":40}},
              "nodes":{"c":{"op":"captions","params":{"color":"$tint"}}}}},
            "nodes":{"a":{"op":"subs","params":{"preset":"red","words":"0 1 hi"}}}}"##,
        )
        .unwrap();
        let (given, none) = (Given::of(&doc), BTreeSet::new());
        let d = per_instance(&doc, &given, &none, |n| n.op == "captions").unwrap();
        // (Its items are in the copy, once.)
        let mut with = doc.clone();
        with.nodes.get_mut("a").unwrap().items = serde_json::from_str(r#"[{"do": "wave", "at": 1}]"#).unwrap();
        let mut w = per_instance(&with, &Given::of(&with), &none, |n| n.op == "captions").unwrap();
        assert!(w.nodes["a"].items.is_empty());
        assert_eq!(w.components["subs@a"].nodes["c"].items.len(), 1);
        w.output = "a".into();
        assert_eq!(w.flatten().unwrap().doc.nodes["a/c"].items.len(), 1);
        // What was given is given once, whatever its node has become since.
        let c = w.components.get_mut("subs@a").unwrap();
        c.nodes
            .get_mut("c")
            .unwrap()
            .params
            .insert("size".into(), Param::Number(7.0));
        assert_eq!(w.flatten().unwrap().doc.nodes["a/c"].params["size"], Param::Number(7.0));
        let p = &d.components["subs@a"].nodes["c"].params;
        assert_eq!(p["color"], Param::Text("#f00".into()));
        assert_eq!(p["size"], Param::Number(40.0));
        assert_eq!(p["words"], Param::Text("0 1 hi".into()));
    }
}
