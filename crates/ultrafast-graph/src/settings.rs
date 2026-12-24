//! Settings of components: the params an instance gives values, which the
//! nodes inside read as `"$name"` or in expressions.

use crate::{Component, Item, Param};
use std::collections::{BTreeMap, BTreeSet};

/// The setting a text reads: `open` for `"$open"`. Only `$identifier` does;
/// anything else (a shell prompt, prices) is literal text, and `$$` escapes
/// a literal leading dollar sign.
pub fn named(s: &str) -> Option<&str> {
    s.strip_prefix('$').filter(|r| {
        r.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && r.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

impl Param {
    /// The settings it reads.
    pub fn settings(&self) -> Vec<&str> {
        match self {
            Param::Text(s) => named(s).into_iter().collect(),
            Param::Expr { expr } => expr.settings(),
            Param::Wiggle { wiggle } => wiggle.base.as_ref().map(|b| b.settings()).unwrap_or_default(),
            Param::Oscillate { oscillate } => oscillate.base.as_ref().map(|b| b.settings()).unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// The param with its settings' values in. An error says which has none
    /// (`$name`), or can't be read where it is.
    pub fn with_settings(&self, values: &BTreeMap<String, Param>) -> Result<Param, String> {
        self.with(values, true)
    }

    /// The same with those of its settings that have a value: the others stay
    /// as they are, to have theirs later.
    pub fn with_some(&self, values: &BTreeMap<String, Param>) -> Result<Param, String> {
        self.with(values, false)
    }

    fn with(&self, values: &BTreeMap<String, Param>, all: bool) -> Result<Param, String> {
        let based = |base: &Option<Box<Param>>| -> Result<Option<Box<Param>>, String> {
            base.as_ref().map(|b| b.with(values, all).map(Box::new)).transpose()
        };
        Ok(match self {
            Param::Text(s) => match named(s) {
                Some(name) => match values.get(name) {
                    Some(v) => v.clone(),
                    None if all => return Err(format!("param `{s}` is not defined")),
                    None => self.clone(),
                },
                None => self.clone(),
            },
            Param::Expr { expr } if !expr.settings().is_empty() => expr.with(values, all)?,
            Param::Wiggle { wiggle } if !self.settings().is_empty() => {
                let mut w = wiggle.clone();
                w.base = based(&w.base)?;
                Param::Wiggle { wiggle: w }
            }
            Param::Oscillate { oscillate } if !self.settings().is_empty() => {
                let mut o = oscillate.clone();
                o.base = based(&o.base)?;
                Param::Oscillate { oscillate: o }
            }
            p => p.clone(),
        })
    }
}

/// The param that names presets of a component that has them.
pub const PRESET: &str = "preset";

/// What an instance gives a component.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Given {
    /// The settings' values: their defaults, then what its presets say, then
    /// what the instance says.
    pub values: BTreeMap<String, Param>,
    /// What goes to the component's `rest` node.
    pub rest: BTreeMap<String, Param>,
}

impl Component {
    /// The settings its nodes read.
    pub fn reads(&self) -> BTreeSet<&str> {
        let mut out = BTreeSet::new();
        for n in self.nodes.values() {
            let items = n.items.iter().flat_map(|i| i.params.values());
            for p in n.params.values().chain(items) {
                out.extend(p.settings());
            }
        }
        out
    }

    /// What an instance with `params` gives it. An error says which preset
    /// there is none of.
    pub fn given(&self, params: &BTreeMap<String, Param>) -> Result<Given, String> {
        let mut said = BTreeMap::new();
        if !self.presets.is_empty()
            && let Some(p) = params.get(PRESET).or_else(|| self.params.get(PRESET))
        {
            let Param::Text(names) = p else {
                return Err("`preset` takes the name of one, as text".into());
            };
            for name in names.split_whitespace() {
                let set = self.presets.get(name).ok_or_else(|| {
                    let have: Vec<&str> = self.presets.keys().map(String::as_str).collect();
                    format!("no preset `{name}` ({})", have.join(", "))
                })?;
                said.extend(set.clone());
            }
        }
        said.extend(params.iter().map(|(k, v)| (k.clone(), v.clone())));
        let mut given = Given {
            values: self.params.clone(),
            rest: BTreeMap::new(),
        };
        if self.rest.is_none() {
            given.values.extend(said);
            return Ok(given);
        }
        let reads = self.reads();
        for (k, v) in said {
            let own =
                self.params.contains_key(&k) || reads.contains(k.as_str()) || (k == PRESET && !self.presets.is_empty());
            match own {
                true => given.values.insert(k, v),
                false => given.rest.insert(k, v),
            };
        }
        Ok(given)
    }

    /// Puts what an instance gives the `rest` node on it: params, and items
    /// after its own.
    pub fn give_rest(&mut self, rest: &BTreeMap<String, Param>, items: &[Item]) {
        let Some(node) = self.rest.as_ref().and_then(|r| self.nodes.get_mut(r)) else {
            return;
        };
        let literal = |v: &Param| match v {
            // (It is not read again inside.)
            Param::Text(s) if s.starts_with('$') => Param::Text(format!("${s}")),
            v => v.clone(),
        };
        for (k, v) in rest {
            node.params.insert(k.clone(), literal(v));
        }
        for i in items {
            let mut i = i.clone();
            i.params.values_mut().for_each(|v| *v = literal(v));
            node.items.push(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Document;

    fn doc(nodes: &str) -> Document {
        Document::from_json(&format!(
            r##"{{"version": 1, "format": {{"width": 8, "height": 8, "fps": 30, "duration": 2}}, "output": "a",
            "components": {{
              "lamp": {{"output": "dot", "params": {{"glow": 0.2, "color": "#ffffff", "at": [1, 2]}},
                "presets": {{"night": {{"glow": 1, "size": 9}}, "red": {{"color": "#ff0000"}}}},
                "rest": "dot",
                "nodes": {{"dot": {{"op": "shape", "params": {{"opacity": "$glow", "color": "$color", "radius": "$size",
                  "center": {{"expr": ["$at.x * 10", "$at.y + t"]}},
                  "rotation": {{"wiggle": {{"base": "$glow", "amplitude": 0}}}}}}}}}}}},
              "pair": {{"output": "l", "params": {{"g": 0.5}}, "rest": "l",
                "nodes": {{"l": {{"op": "lamp", "params": {{"glow": "$g"}}}}}}}}}},
            "nodes": {{{nodes}}}}}"##
        ))
        .unwrap()
    }

    #[test]
    fn presets_and_expressions_give_settings_their_values() {
        let d = doc(r##""a": {"op": "over", "inputs": ["b", "c"]},
            "b": {"op": "lamp", "params": {"preset": "night red", "glow": 0.7}},
            "c": {"op": "lamp", "params": {"size": 3, "at": {"keys": [[0, [0, 0]], [1, [4, 4]]]}}}"##);
        let flat = d.flatten().unwrap().doc;
        let b = &flat.nodes["b/dot"].params;
        // What the instance says is over what its presets say.
        assert_eq!(b["opacity"], Param::Number(0.7));
        assert_eq!(b["color"], Param::Text("#ff0000".into()));
        assert_eq!(b["radius"], Param::Number(9.0));
        assert_eq!(b["center"].eval(1.0).unwrap(), [10.0, 3.0]);
        assert_eq!(b["rotation"].eval(1.0).unwrap(), [0.7]);
        let c = &flat.nodes["c/dot"].params;
        assert_eq!(c["opacity"], Param::Number(0.2));
        assert_eq!(c["center"].eval(0.5).unwrap(), [20.0, 2.5]);
        // One there is none of is an error that says which there are.
        let e = doc(r#""a": {"op": "lamp", "params": {"preset": "dawn"}}"#)
            .flatten()
            .unwrap_err();
        assert!(e.to_string().contains("no preset `dawn` (night, red)"), "{e}");
        let e = doc(r#""a": {"op": "lamp"}"#).flatten().unwrap_err();
        assert!(e.to_string().contains("`$size` is not defined"), "{e}");
    }

    #[test]
    fn an_instances_items_go_after_those_of_its_rest_node() {
        let d = Document::from_json(
            r#"{"version": 1, "format": {"width": 8, "height": 8, "fps": 30, "duration": 2}, "output": "o",
            "components": {
              "man": {"output": "figure", "rest": "figure", "nodes": {"a": {"op": "shape"},
                "figure": {"op": "rig", "items": [{"id": "body", "pivot": [0, 0], "source": "a"}]}}},
              "king": {"output": "m", "params": {"far": 4}, "rest": "m", "nodes": {"m": {"op": "man",
                "items": [{"pose": "proud", "body": "$far"}]}}}},
            "nodes": {"o": {"op": "king", "params": {"far": 9}, "items": [{"do": "sit", "at": 2, "to": "$5 chair"}]}}}"#,
        )
        .unwrap();
        let flat = d.flatten().unwrap().doc;
        let items = &flat.nodes["o/m/figure"].items;
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].id.as_deref(), Some("body"));
        assert_eq!(items[0].source.as_deref(), Some("o/m/a"));
        assert_eq!(items[1].params["body"], Param::Number(9.0));
        assert_eq!(items[2].params["do"], Param::Text("sit".into()));
        assert_eq!(items[2].params["to"], Param::Text("$5 chair".into()));
    }

    #[test]
    fn the_sounds_a_param_follows_are_found_wherever_they_are() {
        // A setting that follows a sound, read in an expression two
        // components down.
        let d = Document::from_json(
            r#"{"version": 1, "format": {"width": 8, "height": 8, "fps": 30, "duration": 2}, "output": "o",
            "components": {
              "bar": {"output": "x", "params": {"level": 0}, "nodes": {"x": {"op": "shape", "params": {
                "opacity": {"expr": "$level * 2"}, "rotation": {"wiggle": {"base": "$level", "amplitude": 1}}}}}},
              "pair": {"output": "b", "params": {"level": 0}, "nodes": {"b": {"op": "bar", "params": {"level": {"expr": "$level + 1"}}}}}},
            "nodes": {"o": {"op": "pair", "params": {"level": {"audio": {"src": "voice.wav"}}}}}}"#,
        )
        .unwrap();
        let flat = d.flatten().unwrap().doc;
        let p = &flat.nodes["o/b/x"].params;
        for k in ["opacity", "rotation"] {
            let all: Vec<&str> = p[k].sounds().iter().map(|a| a.src.as_str()).collect();
            assert_eq!(all, ["voice.wav"], "{k}");
        }
        // Keys in its place are what it then follows.
        let mut opacity = p["opacity"].clone();
        opacity.each_mut(&mut |v| {
            if matches!(v, Param::Audio { .. }) {
                *v = serde_json::from_str(r#"{"keys": [[0, 0], [1, 1]]}"#).unwrap();
            }
        });
        assert!(opacity.sounds().is_empty());
        assert_eq!(opacity.eval(0.5).unwrap(), [3.0]);
    }

    #[test]
    fn what_a_component_lists_no_setting_for_goes_to_its_rest_node() {
        let d = doc(
            r##""a": {"op": "pair", "params": {"g": 0.4, "size": 5, "softness": 2, "text": "$5 and $$more", "label": "$name"}}"##,
        );
        let flat = d.flatten().unwrap().doc;
        let p = &flat.nodes["a/l/dot"].params;
        assert_eq!(p["opacity"], Param::Number(0.4));
        assert_eq!(p["radius"], Param::Number(5.0));
        assert_eq!(p["softness"], Param::Number(2.0));
        // Literal text stays literal all the way down.
        assert_eq!(p["text"], Param::Text("$5 and $$more".into()));
        assert_eq!(p["label"], Param::Text("$name".into()));
        // A document's own nodes have no settings.
        let d = doc(r##""a": {"op": "shape", "params": {"radius": {"expr": "$x + 1"}, "label": "$x"}}"##);
        let flat = d.flatten().unwrap().doc;
        assert_eq!(flat.nodes["a"].params["label"], Param::Text("$x".into()));
        assert_eq!(flat.nodes["a"].params["radius"].eval(0.0).unwrap(), [1.0]);
    }
}
