//! Named points of components ("door", "hand_near"): where things are
//! attached to what a component draws.

use crate::Component;
use crate::used::words;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A point of a component, in px.
///
/// Written as a plain pair (`[0, -10]`), or as `{"on": "figure#fore_near",
/// "at": [12, 40], "angle": 90}`.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct Point {
    /// What it is on: an inner node, a bone or other item of one
    /// (`node#bone`), or a point of an inner component (`node.point`). None:
    /// the component's output.
    ///
    /// On a `transform` (or a rig, or one of its bones) it is in the px of
    /// what that moves, so it goes where that goes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on: Option<String>,
    pub at: [f64; 2],
    /// The way it faces, degrees (0 right, 90 down).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub angle: Option<f64>,
    /// SVG path data, for a point that is a line (a rail, a table's edge):
    /// what is stuck to it is at the nearest place on it, and what is told by
    /// its name where to be (a `position`) is at `at`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub along: Option<String>,
}

impl Point {
    pub fn at(x: f64, y: f64) -> Point {
        Point {
            at: [x, y],
            ..Default::default()
        }
    }

    /// Whether it is only a place, written as a plain pair.
    fn is_plain(&self) -> bool {
        self.on.is_none() && self.angle.is_none() && self.along.is_none()
    }
}

impl<'de> Deserialize<'de> for Point {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Full {
            #[serde(default)]
            on: Option<String>,
            #[serde(default)]
            at: [f64; 2],
            #[serde(default)]
            angle: Option<f64>,
            #[serde(default)]
            along: Option<String>,
        }
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Point;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a point: [x, y], or {\"on\", \"at\", \"angle\", \"along\"}")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, s: A) -> Result<Point, A::Error> {
                let [x, y] = <[f64; 2]>::deserialize(serde::de::value::SeqAccessDeserializer::new(s))?;
                Ok(Point::at(x, y))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, m: A) -> Result<Point, A::Error> {
                let f = Full::deserialize(serde::de::value::MapAccessDeserializer::new(m))?;
                Ok(Point {
                    on: f.on,
                    at: f.at,
                    angle: f.angle,
                    along: f.along,
                })
            }
        }
        d.deserialize_any(V)
    }
}

/// Writes points, the plain ones as pairs.
pub(crate) fn write<S: serde::Serializer>(points: &BTreeMap<String, Point>, s: S) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    #[serde(untagged)]
    enum Written<'a> {
        Plain([f64; 2]),
        Full(&'a Point),
    }
    s.collect_map(points.iter().map(|(name, p)| {
        let p = match p.is_plain() {
            true => Written::Plain(p.at),
            false => Written::Full(p),
        };
        (name, p)
    }))
}

/// Whether `s` can name a point.
pub fn is_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

impl Component {
    /// What is wrong with its points: the point, and why. `component` gives
    /// the component an op names.
    pub fn point_problems<'a>(&self, component: &dyn Fn(&str) -> Option<&'a Component>) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for (name, px) in &self.sizes {
            if !self.points.contains_key(name) {
                let have: Vec<&str> = self.points.keys().map(String::as_str).collect();
                out.push((
                    name.clone(),
                    format!("`sizes`: there is no such point ({})", have.join(", ")),
                ));
            } else if !px.is_finite() || *px <= 0.0 {
                out.push((name.clone(), "`sizes`: px across, more than 0".into()));
            }
        }
        if let Some(held) = self.held.as_ref().filter(|held| !words(held).all(is_name)) {
            let why = "`held`: one word, of letters, digits and _, or with a finer one after a dot (`cup.mug`)";
            out.push((held.clone(), why.into()));
        }
        for (name, p) in &self.points {
            let mut bad = |why: String| out.push((name.clone(), why));
            if !is_name(name) {
                bad("a point's name is letters, digits and _".into());
            }
            let Some(on) = &p.on else { continue };
            if self.nodes.contains_key(on) {
                continue;
            }
            // (Ids may hold dots and #: the longest that is one counts.)
            let after = |sep: char| {
                on.match_indices(sep)
                    .filter_map(|(i, _)| Some((self.nodes.get(&on[..i])?, &on[i + 1..])))
                    .next_back()
            };
            if let Some((node, item)) = after('#') {
                if !node.items.iter().enumerate().any(|(k, i)| i.name(k) == item) {
                    let have: Vec<String> = node.items.iter().enumerate().map(|(k, i)| i.name(k)).collect();
                    bad(format!("`on`: no item `{item}` there ({})", have.join(", ")));
                }
            } else if let Some((node, point)) = after('.') {
                match component(&node.op) {
                    Some(c) if c.points.contains_key(point) => {}
                    Some(c) => {
                        let have: Vec<&str> = c.points.keys().map(String::as_str).collect();
                        bad(format!(
                            "`on`: `{}` has no point `{point}` ({})",
                            node.op,
                            have.join(", ")
                        ));
                    }
                    None => bad(format!("`on`: `{}` is no component, so it has no points", node.op)),
                }
            } else {
                bad(format!("`on`: no node `{on}` in the component"));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn component(json: &str) -> Component {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn points_are_written_as_they_are_read() {
        let json = r#"{"nodes":{"a":{"op":"solid"}},"output":"a","points":{"door":[0.0,-10.0],"hand":{"on":"a","at":[1.0,2.0],"angle":90.0},"rail":{"at":[0.0,0.0],"along":"M0 0H90"}}}"#;
        let c = component(json);
        assert_eq!(c.points["door"], Point::at(0.0, -10.0));
        assert_eq!(c.points["hand"].angle, Some(90.0));
        assert_eq!(c.points["rail"].along.as_deref(), Some("M0 0H90"));
        let again = serde_json::to_value(&c).unwrap();
        assert_eq!(again, serde_json::from_str::<serde_json::Value>(json).unwrap());
        // (None: not written at all.)
        let c = component(r#"{"nodes":{"a":{"op":"solid"}},"output":"a"}"#);
        assert!(!serde_json::to_string(&c).unwrap().contains("points"));
        for bad in [r#"[1]"#, r#"{"on":"a","to":[1,2]}"#, r#""door""#] {
            let e = serde_json::from_str::<Point>(bad).unwrap_err().to_string();
            assert!(!e.is_empty());
        }
    }

    #[test]
    fn what_a_point_is_on_is_checked() {
        let lamp = component(r#"{"nodes":{"a":{"op":"solid"}},"output":"a","points":{"flame":[0,0]}}"#);
        let c = component(
            r#"{"nodes":{"fig":{"op":"rig","items":[{"id":"hand_near","pivot":[0,0]}]},"lamp.1":{"op":"lamp"}},"output":"fig",
            "points":{"hand":{"on":"fig#hand_near"},"light":{"on":"lamp.1.flame"},"all":{"on":"lamp.1"},
              "a b":[0,0],"foot":{"on":"fig#foot"},"wick":{"on":"lamp.1.wick"},"gone":{"on":"nowhere"},"flat":{"on":"fig.top"}}}"#,
        );
        let find = |op: &str| (op == "lamp").then_some(&lamp);
        let bad = c.point_problems(&find);
        let names: Vec<&str> = bad.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["a b", "flat", "foot", "gone", "wick"]);
        assert!(bad[2].1.contains("no item `foot`") && bad[2].1.contains("hand_near"));
        assert!(bad[4].1.contains("no point `wick` (flame)"));
    }

    #[test]
    fn a_size_is_a_points_and_held_is_a_word() {
        let c = component(
            r#"{"nodes":{"a":{"op":"solid"}},"output":"a","points":{"head":[0,0],"grip":[0,9]},"sizes":{"head":76.0},"held":"cup"}"#,
        );
        assert_eq!((c.sizes["head"], c.held.as_deref()), (76.0, Some("cup")));
        assert!(c.point_problems(&|_| None).is_empty());
        let c = component(
            r#"{"nodes":{"a":{"op":"solid"}},"output":"a","points":{"head":[0,0]},"sizes":{"head":0,"neck":5},"held":"a cup"}"#,
        );
        let names: Vec<String> = c.point_problems(&|_| None).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["head", "neck", "a cup"]);
        for (held, right) in [
            ("cup.mug", true),
            ("tool.knife.small", true),
            ("cup.", false),
            (".mug", false),
            ("cup.a mug", false),
        ] {
            let c = component(&format!(
                r#"{{"nodes":{{"a":{{"op":"solid"}}}},"output":"a","held":"{held}"}}"#
            ));
            assert_eq!(c.point_problems(&|_| None).is_empty(), right, "{held}");
        }
    }
}
