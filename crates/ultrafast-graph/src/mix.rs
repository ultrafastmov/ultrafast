//! How a document's sounds are mixed: buses (`voice`, `music`, ...), how loud
//! each is, which dip under which, and how loud the whole film is.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// A document's `mix`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Mix {
    /// Loudness of the whole film, LUFS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loudness: Option<f64>,
    /// The most its peaks reach, dBTP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub true_peak: Option<f64>,
    /// The buses `audio` nodes name, by name.
    #[serde(flatten)]
    pub buses: BTreeMap<String, Bus>,
}

/// One bus: sounds leveled together.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bus {
    /// Its loudness before it dips under others, LUFS (as it is unless set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loudness: Option<f64>,
    /// Louder or softer than that, dB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain_db: Option<f64>,
    /// It dips while another bus is heard.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duck: Option<Duck>,
}

/// How a bus dips under another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Duck {
    /// The bus it makes room for.
    pub under: String,
    /// dB it goes down by.
    #[serde(default = "by", skip_serializing_if = "is_by")]
    pub by: f64,
    /// Seconds it takes to go down, and to come back.
    #[serde(default = "attack", skip_serializing_if = "is_attack")]
    pub attack: f64,
    #[serde(default = "release", skip_serializing_if = "is_release")]
    pub release: f64,
}

fn by() -> f64 {
    9.0
}
fn attack() -> f64 {
    0.06
}
fn release() -> f64 {
    0.7
}
fn is_by(v: &f64) -> bool {
    *v == by()
}
fn is_attack(v: &f64) -> bool {
    *v == attack()
}
fn is_release(v: &f64) -> bool {
    *v == release()
}

impl Mix {
    /// What is wrong with it, and whether it can't be mixed so.
    pub fn problems(&self) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        for (name, b) in &self.buses {
            let Some(d) = &b.duck else { continue };
            if d.under == *name {
                out.push((true, format!("mix: `{name}` can't duck under itself")));
            } else if !self.buses.contains_key(&d.under) {
                out.push((
                    true,
                    format!("mix: `{name}` ducks under `{}`, which is no bus of it", d.under),
                ));
            } else if self.buses.get(&d.under).is_some_and(|u| u.duck.is_some()) {
                out.push((
                    true,
                    format!("mix: `{name}` ducks under `{}`, which ducks itself", d.under),
                ));
            }
        }
        if self.loudness.is_some_and(|l| !(-40.0..=-5.0).contains(&l)) {
            out.push((false, "mix: a film's `loudness` is usually -24 to -10 (LUFS)".into()));
        }
        if self.true_peak.is_some_and(|p| p > 0.0) {
            out.push((true, "mix: `true_peak` is at most 0 (dBTP)".into()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_reads_and_writes() {
        let text = r#"{"loudness":-14.0,"true_peak":-1.0,"music":{"loudness":-20.0,"duck":{"under":"voice","by":6.0}},"sfx":{},"voice":{"loudness":-16.0}}"#;
        let m: Mix = serde_json::from_str(text).unwrap();
        assert_eq!(m.buses.len(), 3);
        assert_eq!(m.buses["music"].duck.as_ref().unwrap().release, 0.7);
        assert_eq!(serde_json::to_string(&m).unwrap(), text);
        assert!(m.problems().is_empty());
        assert!(serde_json::from_str::<Mix>(r#"{"music":{"volume":3}}"#).is_err());
    }

    #[test]
    fn what_is_wrong_is_said() {
        let p = |text: &str| serde_json::from_str::<Mix>(text).unwrap().problems();
        assert!(p(r#"{"music":{"duck":{"under":"voice"}}}"#)[0].1.contains("no bus"));
        assert!(p(r#"{"music":{"duck":{"under":"music"}}}"#)[0].1.contains("itself"));
        assert!(
            p(r#"{"a":{"duck":{"under":"b"}},"b":{"duck":{"under":"c"}},"c":{}}"#)[0]
                .1
                .contains("ducks itself")
        );
        assert!(p(r#"{"true_peak":1}"#)[0].0);
    }
}
