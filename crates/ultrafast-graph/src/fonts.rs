//! The fonts a document names.

use crate::{Document, Node, NodeId, Param};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

impl Document {
    /// The fonts it names, each once and in order: families, font files and
    /// lists of them, as they are written (in a window of a film, those of
    /// the whole film). A family may come from an installed font, from a file
    /// another text of the film is set in, or be fetched: which it is can't
    /// hang on what is drawn first, or by which worker, so whoever sets text
    /// looks them all up before.
    pub fn fonts_named(&self) -> Arc<Vec<String>> {
        if let Some(all) = &self.film_fonts {
            return all.clone();
        }
        let mut out = BTreeSet::new();
        in_nodes(&self.nodes, &mut out);
        for c in self.components.values() {
            in_nodes(&c.nodes, &mut out);
            let presets = c.presets.values().flatten();
            c.params.iter().chain(presets).for_each(|(k, v)| named(k, v, &mut out));
        }
        Arc::new(out.into_iter().map(str::to_string).collect())
    }
}

fn in_nodes<'a>(nodes: &'a BTreeMap<NodeId, Node>, out: &mut BTreeSet<&'a str>) {
    for n in nodes.values() {
        let items = n.items.iter().flat_map(|i| &i.params);
        n.params.iter().chain(items).for_each(|(k, v)| named(k, v, out));
    }
}

/// Adds the fonts the param `key` names: what a param for a font says, any
/// font file, and what markup sets words in (`[big]{font="Lora"}`).
fn named<'a>(key: &str, v: &'a Param, out: &mut BTreeSet<&'a str>) {
    let for_font = key == "font" || key.ends_with("_font");
    v.each(&mut |v| {
        let Param::Text(s) = v else { return };
        let file = [".ttf", ".otf", ".ttc"].iter().any(|e| s.ends_with(e));
        // (A component's `$name` stands for what is given to it.)
        if (for_font || file) && !s.is_empty() && !s.starts_with('$') {
            out.insert(s);
        }
        // (Outlines are long: this is all that is read of them.)
        let markup = s.contains('{').then(|| s.split("font=").skip(1));
        for rest in markup.into_iter().flatten() {
            let name = match rest.chars().next() {
                Some(q @ ('"' | '\'')) => rest[1..].split(q).next(),
                _ => rest.split([' ', ',', ';', '}']).next(),
            };
            out.extend(name.filter(|n| !n.is_empty() && !n.starts_with('$')));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_film_names_its_fonts_wherever_it_does() {
        let d = Document::from_json(
            r#"{"version": 1, "format": {"width": 64, "height": 64, "fps": 30, "duration": 40},
                "components": {"sign": {"params": {"face": "fonts/Given.otf", "title_font": "Lora"},
                  "presets": {"b": {"face": "fonts/Second.ttc"}},
                  "nodes": {"s": {"op": "text", "params": {"text": "x", "font": "$face"}}}, "output": "s"}},
                "nodes": {
                  "a": {"op": "text", "params": {"text": "font=no", "font": "fonts/Own.ttf"}},
                  "b": {"op": "text", "params": {"text": "[hi]{font='Mine Too' weight=800} [ho]{font=Bare}", "font": "Poppins, sans-serif"}},
                  "c": {"op": "sign", "params": {"face": "fonts/Third.ttf"}},
                  "film": {"op": "sequence", "items": [{"source": "a", "duration": 20}, {"source": "b", "duration": 20}, {"source": "c"}]}
                }, "output": "film"}"#,
        )
        .unwrap();
        let all = [
            "Bare",
            "Lora",
            "Mine Too",
            "Poppins, sans-serif",
            "fonts/Given.otf",
            "fonts/Own.ttf",
            "fonts/Second.ttc",
            "fonts/Third.ttf",
        ];
        assert_eq!(*d.fonts_named(), all);
        // A window of it names what the whole film does, though its shots
        // name one of them.
        let w = d.window(5.0, 2.0).unwrap().doc.unwrap();
        assert!(!w.nodes.contains_key("b"));
        assert_eq!(*w.fonts_named(), all);
    }
}
