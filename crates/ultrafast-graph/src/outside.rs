//! What a component is given while copies in it run on clocks of their own.
//!
//! `instances` with a `clock` shows each copy a little later in what it does,
//! so that they don't move as one. That is for what moves of itself: `t` in a
//! formula, keys written in the component. What a film keys on the part (its
//! lamps are lit at 6 s) happens to all copies at once: it is read on the
//! clock of the instance it was given to.

use crate::computed::Shared;
use crate::{Node, NodeId, Param};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// A value an instance gave that changes with time, where it may be read
/// ahead of the instance's clock.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Outside {
    pub param: Param,
    /// The instance: the ids of all in it begin so (`hall/lamp/`).
    pub to: String,
    /// How far ahead of it the clock is that this is read on, seconds.
    pub ahead: f64,
}

impl Outside {
    /// `t` on the instance's clock.
    pub(crate) fn time(&self, t: f64) -> f64 {
        t - self.ahead
    }
}

/// The nodes of a component that copies with clocks of their own are made of.
pub fn run_ahead(nodes: &BTreeMap<NodeId, Node>) -> BTreeSet<NodeId> {
    let apart = |n: &&Node| n.op == "instances" && n.params.contains_key("clock");
    let reads = |n: &Node| -> Vec<NodeId> {
        let items = n.items.iter().flat_map(|i| i.sources().map(|(_, s)| s));
        n.inputs.values().chain(items).cloned().collect()
    };
    let mut out = BTreeSet::new();
    let mut next: Vec<NodeId> = nodes.values().filter(apart).flat_map(reads).collect();
    while let Some(id) = next.pop() {
        if let Some(n) = nodes.get(&id)
            && out.insert(id)
        {
            next.extend(reads(n));
        }
    }
    out
}

/// The settings' `values` as those nodes read them in the instance `to`.
pub fn given(values: &BTreeMap<String, Param>, to: &str) -> BTreeMap<String, Param> {
    let outside = |p: &Param| match p.is_animated() {
        true => Param::Outside(Box::new(Outside {
            param: p.clone(),
            to: to.to_string(),
            ahead: 0.0,
        })),
        false => p.clone(),
    };
    values.iter().map(|(k, p)| (k.clone(), outside(p))).collect()
}

/// What copies the `instances` node `of` shows are made of, as it is read
/// later than the node itself.
pub struct Ahead<'a> {
    of: &'a str,
    /// The motions so read, by what they are of and how much later.
    known: HashMap<(*const Shared, u64), Arc<Shared>>,
}

impl<'a> Ahead<'a> {
    pub fn new(of: &'a str) -> Self {
        let known = HashMap::new();
        Ahead { of, known }
    }

    /// `node` is read `by` seconds ahead now: what was given to an instance
    /// the copies are in is not.
    pub fn read(&mut self, node: &mut Node, by: f64) {
        let items = node.items.iter_mut().flat_map(|i| i.params.values_mut());
        for p in node.params.values_mut().chain(items) {
            self.param(p, by);
        }
    }

    /// Whether that changed it.
    fn param(&mut self, p: &mut Param, by: f64) -> bool {
        match p {
            Param::Outside(o) if self.of.starts_with(&o.to) => {
                o.ahead += by;
                true
            }
            Param::Computed(c) => {
                let key = (Arc::as_ptr(&c.of), by.to_bits());
                let of = self.known.get(&key).cloned().or_else(|| c.of.ahead(self.of, by));
                let Some(of) = of else { return false };
                self.known.insert(key, of.clone());
                c.of = of;
                true
            }
            p => {
                let mut any = false;
                p.within_mut(&mut |p| any |= self.param(p, by));
                if let (true, Param::Expr { expr }) = (any, p) {
                    expr.told(&format!("{by} ahead"));
                }
                any
            }
        }
    }
}

/// Whether an instance gave a node something that changes with time and may
/// be read ahead of it.
pub fn any(node: &Node) -> bool {
    let items = node.items.iter().flat_map(|i| i.params.values());
    let mut found = false;
    for p in node.params.values().chain(items) {
        p.each(&mut |p| found |= matches!(p, Param::Outside(_)));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;

    /// Lamps that flicker each a little later, in a hall that has two rows.
    const HALL: &str = r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":9},"output":"h",
        "components":{
          "lamps":{"output":"o","params":{"lit":0,"tint":"#fff"},"nodes":{
            "wall":{"op":"path","params":{"opacity":"$lit"}},
            "flame":{"op":"path","params":{"color":"$tint","opacity":"$lit","rotation":{"expr":"10 * t + $lit"},"scale":{"keys":[[0,1],[4,2]]}}},
            "row":{"op":"instances","inputs":{"source":"flame"},"params":{"count":3,"clock":[0,2]}},
            "o":{"op":"over","inputs":["wall","row"]}}},
          "hall":{"output":"rows","params":{"lit":0},"nodes":{
            "lamps":{"op":"lamps","params":{"lit":"$lit"}},
            "rows":{"op":"instances","inputs":{"source":"lamps"},"params":{"count":2,"clock":[0,4]}}}}},
        "nodes":{"h":{"op":"hall","params":{"lit":{"keys":[[6,0],[7,1]]}}}}}"##;

    #[test]
    fn what_a_film_keys_stays_on_the_instances_clock() {
        let doc = Document::from_json(HALL).unwrap();
        let n = doc.flatten().unwrap().doc.nodes;
        let first = |n: &Node, k: &str, t: f64| n.params[k].eval(t).unwrap()[0];
        let read = |of: &str, by: f64, n: &Node| {
            let mut n = n.clone();
            Ahead::new(of).read(&mut n, by);
            n
        };
        let flame = &n["h/lamps/flame"];
        // As it was written while nothing is ahead.
        assert_eq!(first(flame, "opacity", 6.5), 0.5);
        assert_eq!(first(flame, "rotation", 6.5), 65.5);
        assert_eq!(flame.params["color"], Param::Text("#fff".into()));
        // A flame half a second ahead of its lamps flickers ahead, and is lit
        // with them.
        let a = read("h/lamps/row/m1", 0.5, flame);
        assert_eq!(first(&a, "opacity", 7.0), 0.5);
        assert_eq!(first(&a, "rotation", 7.0), 70.5);
        assert_eq!(first(&a, "scale", 2.0), 1.5);
        // Its row, a second ahead of the hall, too: each on its own clock.
        let b = read("h/rows/m1", 1.0, &a);
        assert_eq!(first(&b, "opacity", 8.0), 0.5);
        assert_eq!(first(&b, "rotation", 8.0), 80.5);
        let wall = read("h/rows/m1", 1.0, &n["h/lamps/wall"]);
        assert_eq!(first(&wall, "opacity", 7.5), 0.5);
        // (Copies somewhere else are nothing to it.)
        assert_eq!(first(&read("g/row", 1.0, flame), "opacity", 6.5), 0.5);
        // What tells them apart does.
        let text = |n: &Node| serde_json::to_string(&n.params["rotation"]).unwrap();
        assert!(text(flame) != text(&a) && text(&a) != text(&b));
    }

    #[test]
    fn only_what_changes_and_runs_ahead_is_told_apart() {
        let still = HALL.replace(r#"{"keys":[[6,0],[7,1]]}"#, "1");
        let n = Document::from_json(&still).unwrap().flatten().unwrap().doc.nodes;
        assert_eq!(n["h/lamps/flame"].params["opacity"], Param::Number(1.0));
        let plain = HALL.replace(r#","clock":[0,2]"#, "").replace(r#","clock":[0,4]"#, "");
        let n = Document::from_json(&plain).unwrap().flatten().unwrap().doc.nodes;
        assert!(!n.values().any(any));
        // Cues, and keys out of order, are read in them as anywhere.
        let doc = HALL.replace(r#"[[6,0],[7,1]]"#, r#"[[7,1],["@lit",0]]"#);
        let doc = doc.replace(r#""output":"h","#, r#""output":"h","cues":{"names":{"lit":6}},"#);
        let f = Document::from_json(&doc).unwrap().flatten().unwrap();
        assert!(f.cue_problems.is_empty(), "{:?}", f.cue_problems);
        assert_eq!(
            f.doc.nodes["h/lamps/flame"].params["opacity"].eval(6.25).unwrap(),
            [0.25]
        );
    }
}
