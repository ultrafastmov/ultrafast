//! The starter documents `ultrafast new` writes (and the MCP `ultrafast_new`
//! tool, and `GET /v1/templates/{name}`): each is a finished-looking film to
//! edit. The files live in `examples/templates/`; `templates/` in this crate
//! links to them so the published crate carries them too.
//!
//! They write keys as `{"t", "v", "ease"}` objects and an `over` with `fg`
//! and `bg`, as every release has: code that fetches a template edits it in
//! those forms. The short forms (`[t, v, ease]`, an over's list of layers)
//! are for documents people write, and for `illustrated`, which came after
//! them: no code edits it in the long ones, and it is long enough.

/// Template names, in the order `ultrafast new` lists them.
pub const NAMES: &[&str] = &[
    "vertical",
    "title",
    "square",
    "promo",
    "explainer",
    "product",
    "illustrated",
];

/// The document JSON of template `name`, or `None` for an unknown name.
pub fn get(name: &str) -> Option<&'static str> {
    Some(match name {
        "vertical" => include_str!("../templates/vertical.json"),
        "title" => include_str!("../templates/title.json"),
        "square" => include_str!("../templates/square.json"),
        "promo" => include_str!("../templates/promo.json"),
        "explainer" => include_str!("../templates/explainer.json"),
        "product" => include_str!("../templates/product.json"),
        "illustrated" => include_str!("../templates/illustrated.json"),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_name_has_a_document() {
        for n in super::NAMES {
            let doc = super::get(n).unwrap();
            assert!(serde_json::from_str::<serde_json::Value>(doc).is_ok(), "{n}");
        }
        assert!(super::get("nope").is_none());
    }

    /// Code written against earlier releases edits a fetched template as
    /// `keys[1].v = 30` or `nodes.l1.inputs.fg`. On a `[t, v]` key that
    /// JavaScript assignment is lost without an error, so the templates keep
    /// the long forms.
    #[test]
    fn templates_keep_the_long_forms() {
        use serde_json::Value;
        fn walk(v: &Value, at: &str, name: &str) {
            match v {
                Value::Object(m) => {
                    if let Some(Value::Array(keys)) = m.get("keys") {
                        assert!(
                            keys.iter().all(Value::is_object),
                            "{name}: {at}.keys writes a key as a list"
                        );
                    }
                    if m.get("op").and_then(Value::as_str) == Some("over") {
                        assert!(
                            m.get("inputs").is_some_and(Value::is_object),
                            "{name}: {at} is an over with a list of layers"
                        );
                    }
                    for (k, x) in m {
                        walk(x, &format!("{at}.{k}"), name);
                    }
                }
                Value::Array(a) => {
                    for (i, x) in a.iter().enumerate() {
                        walk(x, &format!("{at}[{i}]"), name);
                    }
                }
                _ => {}
            }
        }
        for n in super::NAMES.iter().filter(|n| **n != "illustrated") {
            let doc: Value = serde_json::from_str(super::get(n).unwrap()).unwrap();
            walk(&doc, "", n);
        }
    }
}
