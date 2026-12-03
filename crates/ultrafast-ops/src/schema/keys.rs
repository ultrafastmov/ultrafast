//! Eases on keys that shape nothing.

use ultrafast_graph::{Document, Ease, Interp, Node, Param};

/// What to say about eases of a param that do nothing.
fn idle(p: &Param) -> Option<String> {
    let Param::Animated { keys, interp, .. } = p else {
        return None;
    };
    let [first, .., last] = &keys[..] else { return None };
    let shapes = |e: &Ease| !matches!(e, Ease::Linear | Ease::Hold);
    let named = |e: &Ease| match serde_json::to_value(e) {
        Ok(serde_json::Value::String(s)) => s,
        Ok(v) => v.to_string(),
        Err(_) => String::new(),
    };
    if let Some(i) = interp {
        let eased = |e: &Ease| shapes(e);
        let e = keys.iter().flat_map(|k| [&k.ease, &k.ease_in]).find(|e| eased(e))?;
        let i = match i {
            Interp::Smooth => "smooth",
            Interp::Flow => "flow",
        };
        return Some(format!(
            "`interp: {i}` draws one curve through all its keys, so the eases on them (`{}`) do nothing (only `hold` does): leave out one or the other",
            named(e)
        ));
    }
    let before = &keys[keys.len() - 2];
    // (A list that has an ease on every key says nothing about its last.)
    if shapes(&last.ease) && before.ease == Ease::Linear && last.ease_in == Ease::Linear {
        return Some(format!(
            "the ease on its last key (`{0}`) does nothing: `ease` shapes the move that starts at its key. Put it on the key before, or write it as `ease_in`: \"{0}\" here",
            named(&last.ease)
        ));
    }
    if shapes(&first.ease_in) {
        return Some(format!(
            "`ease_in` on its first key (`{}`) does nothing: it shapes the move that arrives at its key",
            named(&first.ease_in)
        ));
    }
    None
}

/// Params of one graph, and of its items, with such eases.
pub(super) fn idle_eases(nodes: &std::collections::BTreeMap<String, Node>, prefix: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (id, n) in nodes {
        let mut say = |at: String, params: &std::collections::BTreeMap<String, Param>| {
            for (k, p) in params {
                if let Some(why) = idle(p) {
                    out.push((at.clone(), format!("param `{k}`: {why}")));
                }
            }
        };
        say(format!("{prefix}{id}"), &n.params);
        for (place, item) in n.items.iter().enumerate() {
            say(format!("{prefix}{id}#{}", item.name(place)), &item.params);
        }
    }
    out
}

/// Every such ease of a document.
pub(super) fn of(doc: &Document) -> Vec<(String, String)> {
    let mut out = idle_eases(&doc.nodes, "");
    for (name, c) in &doc.components {
        out.extend(idle_eases(&c.nodes, &format!("{name}/")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(keys: &str) -> Vec<String> {
        let doc = Document::from_json(&format!(
            r#"{{"version":1,"format":{{"width":64,"height":64,"fps":30,"duration":2}},"output":"a",
               "nodes":{{"a":{{"op":"shape","params":{{"rotation":{keys}}}}}}}}}"#
        ))
        .unwrap();
        crate::schema::check(&doc).into_iter().map(|i| i.message).collect()
    }

    #[test]
    fn an_ease_on_the_last_key_is_flagged() {
        let m = said(r#"{"keys":[[0,0],[1,90,"out_cubic"]]}"#);
        assert!(m.len() == 1 && m[0].contains("last key (`out_cubic`)"), "{m:?}");
        let m = said(r#"{"keys":[[0,0],[1,90],[2,0,{"bezier":[0.2,0,0,1]}]]}"#);
        assert!(m.len() == 1 && m[0].contains("bezier"), "{m:?}");
        let m = said(r#"{"keys":[[0,0,"linear","out_cubic"],[1,90]]}"#);
        assert!(m.len() == 1 && m[0].contains("first key"), "{m:?}");
    }

    #[test]
    fn eases_that_do_something_are_not() {
        for keys in [
            r#"{"keys":[[0,0,"out_cubic"],[1,90]]}"#,
            // (As a generator writes them.)
            r#"{"keys":[[0,0,"out_cubic"],[1,90,"out_cubic"]]}"#,
            r#"{"keys":[[0,0],[1,90,"linear","out_cubic"]]}"#,
            r#"{"keys":[[0,0],[1,90,"hold"]]}"#,
            r#"{"keys":[[0,0,"hold"],[1,90]],"interp":"smooth"}"#,
            r#"{"keys":[[0,0]]}"#,
        ] {
            assert_eq!(said(keys), Vec::<String>::new(), "{keys}");
        }
    }

    #[test]
    fn eases_inside_one_smooth_curve_are_flagged() {
        let m = said(r#"{"keys":[[0,0,"out_cubic"],[1,90]],"interp":"smooth"}"#);
        assert!(m.len() == 1 && m[0].contains("interp: smooth"), "{m:?}");
    }

    #[test]
    fn items_are_read_too() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":2},"output":"a",
               "nodes":{"p":{"op":"shape"},"a":{"op":"scene2d","items":[
                 {"id":"far","source":"p","parallax":{"keys":[[0,0.1],[1,0.5,"out_quad"]]}}]}}}"#,
        )
        .unwrap();
        let m = crate::schema::check(&doc);
        assert!(
            m.iter().any(|i| i.node == "a#far" && i.message.contains("last key")),
            "{m:?}"
        );
    }
}
