//! `ultrafast_look`: what there is to see of a film before it is rendered
//! (see `ultrafast_live::look`), as images.

use crate::core::{base64, encode};
use serde_json::{Value, json};
use std::path::Path;
use ultrafast_graph::Document;
use ultrafast_live::look::{Ask, Motion, look};
use ultrafast_live::output::Settings;
use ultrafast_render::Renderer;

/// Sheets that go into one answer.
const SHEETS: usize = 4;

/// What a call asks to see. A number, or a list of them; a name, or a list.
pub fn ask(a: &Value, doc: &Document) -> Result<Ask, String> {
    let numbers = |k: &str| -> Result<Option<Vec<f64>>, String> {
        match a.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => Ok(n.as_f64().map(|n| vec![n])),
            Some(Value::Array(v)) => v
                .iter()
                .map(|v| v.as_f64().ok_or(format!("`{k}` takes numbers, not `{v}`")))
                .collect::<Result<_, _>>()
                .map(Some),
            Some(v) => Err(format!("`{k}` takes numbers, not `{v}`")),
        }
    };
    let shots = match a.get("shot") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(v)) => v.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
        Some(v) => return Err(format!("`shot` takes a name, not `{v}`")),
    };
    let motion = match a.get("motion") {
        None | Some(Value::Null | Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(Motion::default()),
        Some(_) => {
            let v = numbers("motion")?.unwrap_or_default();
            Some(Motion {
                from: v.first().copied(),
                span: v.get(1).copied(),
            })
        }
    };
    let part = match numbers("part")? {
        None => None,
        Some(v) => Some(<[f64; 4]>::try_from(v).map_err(|_| "`part` is [x, y, width, height]")?),
    };
    let size = match a.get("size").and_then(Value::as_str) {
        None => None,
        Some(s) => {
            let settings = Settings {
                size: Some(s.parse()?),
                ..Default::default()
            };
            let t = settings.resolve(Some(Path::new("still.png")), &doc.format)?;
            Some((t.width, t.height))
        }
    };
    Ok(Ask {
        shots,
        at: numbers("at")?.unwrap_or_default(),
        motion,
        changed: a.get("changed") == Some(&Value::Bool(true)),
        count: a.get("count").and_then(Value::as_u64).map(|n| n as usize),
        size,
        part,
    })
}

/// Looks at `doc`, whose album is in `album`.
pub fn call(r: &mut Renderer, doc: &Document, ask: &Ask, album: Option<&Path>) -> Result<Value, String> {
    let seen = look(r, doc, ask, album)?;
    let mut content = Vec::new();
    for s in seen.sheets.iter().take(SHEETS) {
        let (data, mime) = encode(s.w, s.h, &s.rgba())?;
        content.push(json!({ "type": "image", "data": base64(&data), "mimeType": mime }));
    }
    let mut said = seen.said;
    if seen.sheets.len() > SHEETS {
        said.push(format!(
            "{SHEETS} of {} sheets: name shots to see the others.",
            seen.sheets.len()
        ));
    }
    content.push(json!({ "type": "text", "text": said.join("\n") }));
    Ok(json!({ "content": content }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_to_look_at_is_read_from_a_call() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":1920,"height":1080,"fps":60,"duration":4},"nodes":{"a":{"op":"solid"}},"output":"a"}"#,
        )
        .unwrap();
        let of = |v: Value| ask(&v, &doc);
        assert_eq!(of(json!({"path": "f.json"})).unwrap(), Ask::default());
        let a = of(json!({"shot": ["B16", "B17"], "at": [1, 2.5], "count": 4, "size": "720p"})).unwrap();
        assert_eq!((a.shots.len(), a.at.len(), a.count), (2, 2, Some(4)));
        assert_eq!(a.size, Some((1280, 720)));
        let a = of(json!({"shot": "B16", "motion": true, "changed": true, "at": null})).unwrap();
        assert_eq!((a.motion, a.changed), (Some(Motion::default()), true));
        let a = of(json!({"motion": [1.5, 0.5], "part": [0, 0, 400, 300]})).unwrap();
        assert_eq!(a.motion.unwrap().span, Some(0.5));
        assert_eq!(a.part, Some([0.0, 0.0, 400.0, 300.0]));
        for wrong in [json!({"part": [1, 2]}), json!({"at": "soon"}), json!({"shot": 3})] {
            assert!(of(wrong.clone()).is_err(), "{wrong}");
        }
    }
}
