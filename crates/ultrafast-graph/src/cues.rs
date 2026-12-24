//! Word cues: times written as a moment of the narration instead of a
//! number, so a film follows its voice when it is recorded again.
//!
//! A time that is text starting with `@` is a cue, in film time (seconds of
//! the composition):
//!
//! - `@s16`: where section `s16` starts. `@s16.end`: where it ends.
//! - `@s16/ochre`: the first "ochre" spoken in it; `@s16/ochre#2` the second.
//!   Several words are a phrase (`@s16/red ochre`). `.end` is where it ends.
//! - `@/ochre`: the first "ochre" of the whole film.
//! - `@fire`: a name from the document's `cues.names`.
//! - `+0.4` or `-0.1` after any of them moves it.
//!
//! The document's `cues` says where the spoken words' times are (`src`, any
//! file `captions` reads, or `{"sections": [{"id", "start", "end", "words"}]}`)
//! and names moments of its own. [`crate::Document::load_cues`] reads the
//! file; flattening turns each cue into seconds on its node's own clock.

use crate::flatten::Reader;
use crate::{Document, Item, Node, NodeId, Timing};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// One spoken word.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// A stretch of narration with an id.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub id: String,
    pub start: f64,
    pub end: f64,
    /// Its words, as a range of [`Words::words`].
    pub words: std::ops::Range<usize>,
}

/// The times a narration was spoken at.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Words {
    pub sections: Vec<Section>,
    pub words: Vec<Word>,
}

/// A time: seconds, or a cue.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Time {
    At(f64),
    Cue(String),
}

impl<'de> Deserialize<'de> for Time {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = Time;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a time (seconds, or a word cue like \"@s02/fire\")")
            }
            fn visit_f64<E>(self, v: f64) -> Result<Time, E> {
                Ok(Time::At(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Time, E> {
                Ok(Time::At(v as f64))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Time, E> {
                Ok(Time::At(v as f64))
            }
            fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<Time, E> {
                match is_cue(s) {
                    true => Ok(Time::Cue(s.to_string())),
                    false => Err(E::invalid_type(serde::de::Unexpected::Str(s), &self)),
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// A document's `cues`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Cues {
    /// Where the spoken words' times are (a file, relative to the document).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub src: Option<String>,
    /// Moments by name: seconds, or other cues.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub names: BTreeMap<String, Time>,
    /// The words of `src`, once read. Not content.
    #[serde(skip)]
    pub words: Option<Arc<Words>>,
}

impl PartialEq for Cues {
    fn eq(&self, o: &Self) -> bool {
        self.src == o.src && self.names == o.names
    }
}

/// Whether a text is written as a cue.
pub fn is_cue(s: &str) -> bool {
    let mut c = s.chars();
    c.next() == Some('@')
        && c.next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '/'))
}

/// Params that are times on a node's or item's clock: a cue there (text
/// starting with `@`) is read as one.
pub const TIME_PARAMS: &[&str] = &["at", "start", "end", "from", "until"];

/// The cue `by` seconds later.
pub(crate) fn moved(s: &str, by: f64) -> String {
    let Ok(cue) = parse(s) else { return s.to_string() };
    let base = match (cue.plus != 0.0).then(|| s.rfind(['+', '-'])).flatten() {
        Some(i) => s[..i].trim_end(),
        None => s.trim_end(),
    };
    let plus = ((cue.plus + by) * 1e6).round() / 1e6;
    match plus == 0.0 {
        true => base.to_string(),
        false => format!("{base}{plus:+}"),
    }
}

/// A cue taken apart.
#[derive(Debug, PartialEq)]
struct Cue<'a> {
    /// A section's id or a name; empty for the whole film.
    name: &'a str,
    /// A word or phrase in it, and which of its occurrences (from 1).
    phrase: Option<(&'a str, usize)>,
    /// Whether the occurrence was given.
    counted: bool,
    end: bool,
    plus: f64,
}

fn parse(s: &str) -> Result<Cue<'_>, String> {
    let bad = |why: &str| format!("cue `{s}`: {why}");
    let body = s
        .strip_prefix('@')
        .ok_or_else(|| bad("a cue starts with @"))?
        .trim_end();
    // A trailing `+0.4` or `-0.1`.
    let (mut body, mut plus) = (body, 0.0);
    if let Some(i) = body.rfind(['+', '-'])
        && i > 0
        && let Ok(v) = body[i + 1..].trim().parse::<f64>()
    {
        plus = if body.as_bytes()[i] == b'-' { -v } else { v };
        body = body[..i].trim_end();
    }
    let mut end = false;
    if let Some(b) = body.strip_suffix(".end") {
        (body, end) = (b, true);
    } else if let Some(b) = body.strip_suffix(".start") {
        body = b;
    }
    let (name, phrase) = match body.split_once('/') {
        Some((n, p)) => (n, Some(p)),
        None => (body, None),
    };
    let mut counted = false;
    let phrase = match phrase {
        None => None,
        Some(p) => {
            let (p, n) = match p.rsplit_once('#') {
                Some((p, n)) => {
                    counted = true;
                    let n: usize = n
                        .trim()
                        .parse()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| bad("`#` takes which time it is said: 1, 2, ..."))?;
                    (p, n)
                }
                None => (p, 1),
            };
            if p.trim().is_empty() {
                return Err(bad("no word after `/`"));
            }
            Some((p.trim(), n))
        }
    };
    if name.is_empty() && phrase.is_none() {
        return Err(bad("names nothing"));
    }
    Ok(Cue {
        name: name.trim(),
        phrase,
        counted,
        end,
        plus,
    })
}

/// A word as it is compared: lower case, without punctuation around it.
fn plain(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric())
        .chars()
        .flat_map(char::to_lowercase)
        .map(|c| if c == '\u{2019}' { '\'' } else { c })
        .collect()
}

impl Words {
    /// Reads word times: `{"sections": [...]}`, or anything [`read_words`]
    /// reads.
    pub fn parse(src: &str) -> Result<Words, String> {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(src)
            && let Some(list) = v.get("sections").and_then(|s| s.as_array())
        {
            let mut out = Words::default();
            for (i, s) in list.iter().enumerate() {
                let num = |k: &str| s.get(k).and_then(|x| x.as_f64());
                let id = match s.get("id") {
                    Some(serde_json::Value::String(t)) => t.clone(),
                    Some(serde_json::Value::Number(n)) => n.to_string(),
                    _ => format!("s{:02}", i + 1),
                };
                let mut words = Vec::new();
                collect_json(s.get("words").unwrap_or(&serde_json::Value::Null), &mut words);
                words.sort_by(|a, b| a.start.total_cmp(&b.start));
                let start = num("start").or(words.first().map(|w| w.start));
                let end = num("end").or(words.last().map(|w| w.end));
                let (Some(start), Some(end)) = (start, end) else {
                    return Err(format!("section `{id}` has neither times nor words"));
                };
                let at = out.words.len();
                out.words.extend(words);
                out.sections.push(Section {
                    id,
                    start,
                    end,
                    words: at..out.words.len(),
                });
            }
            return Ok(out);
        }
        Ok(Words {
            sections: Vec::new(),
            words: read_words(src)?,
        })
    }

    /// Where `phrase` is said in a range of words, each time.
    fn said(&self, range: std::ops::Range<usize>, phrase: &str) -> Vec<(f64, f64)> {
        let want: Vec<String> = phrase.split_whitespace().map(plain).filter(|w| !w.is_empty()).collect();
        if want.is_empty() {
            return Vec::new();
        }
        let words = &self.words[range];
        let have: Vec<String> = words.iter().map(|w| plain(&w.text)).collect();
        (0..have.len().saturating_sub(want.len() - 1))
            .filter(|&i| have[i..i + want.len()] == want[..])
            .map(|i| (words[i].start, words[i + want.len() - 1].end))
            .collect()
    }

    /// Words said in a range that are most like `phrase`.
    fn nearest(&self, range: std::ops::Range<usize>, phrase: &str) -> Vec<String> {
        let want = plain(phrase.split_whitespace().next().unwrap_or(""));
        let mut near: Vec<(usize, String)> = Vec::new();
        for w in &self.words[range] {
            let p = plain(&w.text);
            if !p.is_empty() && !near.iter().any(|(_, x)| *x == p) {
                near.push((distance(&want, &p), p));
            }
        }
        near.sort_by_key(|(d, _)| *d);
        near.truncate(3);
        near.into_iter().map(|(_, w)| w).collect()
    }
}

/// Edit distance between two words.
pub(crate) fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let d = (prev + usize::from(ca != *cb)).min(row[j] + 1).min(row[j + 1] + 1);
            prev = std::mem::replace(&mut row[j + 1], d);
        }
    }
    row[b.len()]
}

/// Word timings: JSON (a list of `{word|text, start, end}`, or
/// `{words: [...]}`, or Whisper's `{segments: [{words: [...]}]}`), SRT /
/// WebVTT (each cue's words spread over the cue by length), or plain
/// lines of `start end word`.
pub fn read_words(src: &str) -> Result<Vec<Word>, String> {
    let s = src.trim_start_matches('\u{feff}').trim();
    let words = if s.starts_with('[') || s.starts_with('{') {
        let v: serde_json::Value = serde_json::from_str(s).map_err(|e| format!("captions JSON: {e}"))?;
        let mut list = Vec::new();
        collect_json(&v, &mut list);
        list
    } else if s.contains("-->") {
        parse_subtitles(s)?
    } else {
        let mut list = Vec::new();
        for (i, line) in s.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.splitn(3, char::is_whitespace);
            let (a, b, w) = (it.next(), it.next(), it.next());
            match (a.and_then(|a| a.parse().ok()), b.and_then(|b| b.parse().ok()), w) {
                (Some(start), Some(end), Some(w)) => list.push(Word {
                    text: w.trim().to_string(),
                    start,
                    end,
                }),
                _ => return Err(format!("captions line {}: expected `start end word`", i + 1)),
            }
        }
        list
    };
    let mut words: Vec<Word> = words.into_iter().filter(|w| !w.text.trim().is_empty()).collect();
    for w in &mut words {
        w.text = w.text.trim().to_string();
        if w.end < w.start {
            w.end = w.start;
        }
    }
    words.sort_by(|a, b| a.start.total_cmp(&b.start));
    if words.is_empty() {
        return Err("captions: no words".into());
    }
    Ok(words)
}

fn collect_json(v: &serde_json::Value, out: &mut Vec<Word>) {
    match v {
        serde_json::Value::Array(a) => a.iter().for_each(|x| collect_json(x, out)),
        serde_json::Value::Object(o) => {
            if let Some(ws) = o.get("words").or_else(|| o.get("segments")) {
                return collect_json(ws, out);
            }
            let text = o.get("word").or_else(|| o.get("text")).and_then(|x| x.as_str());
            let num = |k: &str| o.get(k).and_then(|x| x.as_f64());
            if let (Some(t), Some(s), Some(e)) = (text, num("start"), num("end")) {
                out.push(Word {
                    text: t.to_string(),
                    start: s,
                    end: e,
                });
            }
        }
        _ => {}
    }
}

fn parse_time(t: &str) -> Option<f64> {
    // hh:mm:ss,mmm | mm:ss.mmm | ss.mmm
    let t = t.trim().replace(',', ".");
    let parts: Vec<&str> = t.split(':').collect();
    let mut secs = 0.0;
    for p in &parts {
        secs = secs * 60.0 + p.trim().parse::<f64>().ok()?;
    }
    Some(secs)
}

fn parse_subtitles(s: &str) -> Result<Vec<Word>, String> {
    let mut out = Vec::new();
    let lines: Vec<&str> = s.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        if let Some((a, b)) = lines[i].split_once("-->") {
            let start = parse_time(a).ok_or_else(|| format!("captions: bad time `{a}`"))?;
            // VTT cue settings follow the end time.
            let end = parse_time(b.split_whitespace().next().unwrap_or(""))
                .ok_or_else(|| format!("captions: bad time `{b}`"))?;
            let mut text = String::new();
            i += 1;
            while i < lines.len() && !lines[i].trim().is_empty() {
                text.push(' ');
                text.push_str(lines[i].trim());
                i += 1;
            }
            // Strip simple markup (<i>, {\an8}).
            let mut clean = String::new();
            let mut skip = None;
            for c in text.chars() {
                match (skip, c) {
                    (None, '<') => skip = Some('>'),
                    (None, '{') => skip = Some('}'),
                    (Some(e), c) if c == e => skip = None,
                    (Some(_), _) => {}
                    (None, c) => clean.push(c),
                }
            }
            let ws: Vec<&str> = clean.split_whitespace().collect();
            let total: usize = ws.iter().map(|w| w.chars().count() + 1).sum();
            let mut t = start;
            for w in ws {
                let d = (end - start) * (w.chars().count() + 1) as f64 / total.max(1) as f64;
                out.push(Word {
                    text: w.to_string(),
                    start: t,
                    end: t + d,
                });
                t += d;
            }
        } else {
            i += 1;
        }
    }
    Ok(out)
}

/// What went wrong reading a cue.
#[derive(Debug, Clone, PartialEq)]
pub struct CueProblem {
    /// The cue can't be read (else it can, but may not mean what it says).
    pub error: bool,
    pub message: String,
}

impl Cues {
    /// Film seconds of a cue, and what to warn about.
    pub fn resolve(&self, cue: &str) -> Result<(f64, Option<String>), String> {
        self.resolve_at(cue, 0)
    }

    fn resolve_at(&self, cue: &str, depth: usize) -> Result<(f64, Option<String>), String> {
        let c = parse(cue)?;
        let bad = |why: String| format!("cue `{cue}`: {why}");
        if c.phrase.is_none()
            && let Some(time) = self.names.get(c.name)
        {
            if depth > 16 {
                return Err(bad("names refer to one another in a ring".into()));
            }
            let (t, warn) = match time {
                Time::At(t) => (*t, None),
                Time::Cue(s) => self.resolve_at(s, depth + 1)?,
            };
            return Ok((t + c.plus, warn));
        }
        let Some(words) = self.words.as_deref() else {
            return Err(bad(match &self.src {
                Some(src) => format!("`{src}` (the words' times) has not been read"),
                None => format!(
                    "no name `{}` in the document's `cues`, and no `src` there to find words in",
                    c.name
                ),
            }));
        };
        let (range, span) = if c.name.is_empty() {
            let end = words.words.last().map_or(0.0, |w| w.end);
            (0..words.words.len(), (0.0, end))
        } else {
            match words.sections.iter().find(|s| s.id == c.name) {
                Some(s) => (s.words.clone(), (s.start, s.end)),
                None => {
                    let mut known: Vec<&str> = words.sections.iter().map(|s| s.id.as_str()).collect();
                    known.extend(self.names.keys().map(String::as_str));
                    known.sort_by_key(|k| distance(c.name, k));
                    known.truncate(3);
                    let near = match known.is_empty() {
                        true => " (the words have no sections: use `@/word`)".to_string(),
                        false => format!(" (nearest: {})", known.join(", ")),
                    };
                    return Err(bad(format!("no section or name `{}`{near}", c.name)));
                }
            }
        };
        let mut warn = None;
        let (start, end) = match c.phrase {
            None => span,
            Some((p, n)) => {
                let said = words.said(range.clone(), p);
                if said.len() > 1 && !c.counted {
                    warn = Some(bad(format!(
                        "`{p}` is said {} times there; this is the first (`#2` is the second)",
                        said.len()
                    )));
                }
                match said.get(n - 1) {
                    Some(s) => *s,
                    None if said.is_empty() => {
                        let near = words.nearest(range, p).join(", ");
                        return Err(bad(format!("`{p}` is not said there (nearest: {near})")));
                    }
                    None => return Err(bad(format!("`{p}` is said only {} times there", said.len()))),
                }
            }
        };
        Ok((if c.end { end } else { start } + c.plus, warn))
    }

    /// Reads the words of `src`, under `base`.
    pub fn load(&mut self, base: &Path) -> Result<(), String> {
        let Some(src) = &self.src else { return Ok(()) };
        let path = base.join(src);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cues: {}: {e}", path.display()))?;
        let words = Words::parse(&text).map_err(|e| format!("cues: {}: {e}", path.display()))?;
        self.words = Some(Arc::new(words));
        Ok(())
    }
}

/// A film time on the clock at the end of a timing chain (outermost first).
/// (A loop's time is its first pass.)
pub fn on_clock(chain: &[Timing], t: f64) -> f64 {
    chain.iter().fold(t, |t, c| (t - c.offset) * c.speed)
}

/// Turns cues into seconds before the document is flattened, for what is made
/// from times until then. Whoever reads them says on which clocks.
pub struct CueReader<'a>(Reader<'a>);

impl Document {
    /// A reader of its cues; none when it has none. (Their words are loaded:
    /// [`Document::load_cues`].)
    pub fn cue_reader(&self) -> Option<CueReader<'_>> {
        self.uses_cues().then(|| {
            CueReader(Reader {
                cues: self.cues.as_ref(),
                problems: Vec::new(),
                missing: Vec::new(),
            })
        })
    }
}

impl CueReader<'_> {
    /// Reads all of a node's cues, in a graph on the clock `chain`.
    pub fn node(&mut self, n: &mut Node, id: &str, chain: &[Timing]) {
        n.timing = self.0.timing(n, id, chain);
        n.timing_cues = None;
        let own: Vec<Timing> = chain.iter().copied().chain(n.timing).collect();
        self.0.params(&mut n.params, id, &own);
        self.items(&mut n.items, id, &own);
    }

    /// Reads the cues of items of a node that is on the clock `own` itself.
    pub fn items(&mut self, items: &mut [Item], id: &str, own: &[Timing]) {
        for i in items {
            self.0.params(&mut i.params, id, own);
        }
    }

    /// The clock of what is in an instance, in a graph on the clock `chain`.
    pub fn inside(&mut self, n: &Node, id: &str, chain: &[Timing]) -> Vec<Timing> {
        let clock = self.0.timing(n, id, chain).map(|t| Timing {
            in_point: None,
            out_point: None,
            ..t
        });
        chain.iter().copied().chain(clock).collect()
    }

    /// What was wrong with them.
    pub fn problems(self) -> Vec<(NodeId, CueProblem)> {
        self.0.problems
    }
}

/// The cues in a node's `timing`, as they are written.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TimingCues {
    pub in_point: Option<String>,
    pub out_point: Option<String>,
    pub offset: Option<String>,
}

/// A node's `timing` as it is written: numbers, or cues.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WrittenTiming {
    #[serde(rename = "in", default, skip_serializing_if = "Option::is_none")]
    pub in_point: Option<Time>,
    #[serde(rename = "out", default, skip_serializing_if = "Option::is_none")]
    pub out_point: Option<Time>,
    #[serde(default = "zero", skip_serializing_if = "is_zero")]
    pub offset: Time,
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub speed: f64,
    #[serde(rename = "loop", default, skip_serializing_if = "Option::is_none")]
    pub loop_duration: Option<f64>,
}

fn zero() -> Time {
    Time::At(0.0)
}
fn one() -> f64 {
    1.0
}
fn is_zero(t: &Time) -> bool {
    *t == Time::At(0.0)
}
fn is_one(v: &f64) -> bool {
    *v == 1.0
}

impl From<Timing> for WrittenTiming {
    fn from(t: Timing) -> Self {
        WrittenTiming::new(t, None)
    }
}

impl WrittenTiming {
    pub fn new(timing: Timing, cues: Option<&TimingCues>) -> Self {
        let cues = cues.cloned().unwrap_or_default();
        let time = |t: Option<f64>, c: Option<String>| c.map(Time::Cue).or(t.map(Time::At));
        WrittenTiming {
            in_point: time(timing.in_point, cues.in_point),
            out_point: time(timing.out_point, cues.out_point),
            offset: time(Some(timing.offset), cues.offset).unwrap_or(Time::At(0.0)),
            speed: timing.speed,
            loop_duration: timing.loop_duration,
        }
    }

    /// The times (a cue is 0 until it is read) and the cues among them.
    pub fn parts(self) -> (Timing, Option<Box<TimingCues>>) {
        let part = |t: Option<Time>| match t {
            Some(Time::At(v)) => (Some(v), None),
            Some(Time::Cue(c)) => (Some(0.0), Some(c)),
            None => (None, None),
        };
        let (in_point, a) = part(self.in_point);
        let (out_point, b) = part(self.out_point);
        let (offset, c) = part(Some(self.offset));
        let timing = Timing {
            in_point,
            out_point,
            offset: offset.unwrap_or(0.0),
            speed: self.speed,
            loop_duration: self.loop_duration,
            span: None,
        };
        let cues = TimingCues {
            in_point: a,
            out_point: b,
            offset: c,
        };
        (timing, (cues != TimingCues::default()).then(|| Box::new(cues)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cues() -> Cues {
        let words = Words::parse(
            r#"{"duration": 20, "sections": [
              {"id": "open", "start": 0.6, "end": 4.0, "words": [
                {"word": "There's", "start": 0.6, "end": 0.9}, {"word": "a", "start": 1.0, "end": 1.1},
                {"word": "fire,", "start": 1.2, "end": 1.6}, {"word": "a", "start": 1.8, "end": 1.9},
                {"word": "red", "start": 2.0, "end": 2.2}, {"word": "Fire.", "start": 2.3, "end": 2.9}]},
              {"id": "s16", "start": 5.0, "end": 9.0, "words": [
                {"word": "ochre", "start": 5.5, "end": 6.0}, {"word": "an", "start": 6.1, "end": 6.2}]}]}"#,
        )
        .unwrap();
        Cues {
            src: Some("vo.json".into()),
            names: [
                ("drop".to_string(), Time::At(31.2)),
                ("flame".to_string(), Time::Cue("@open/fire#2+0.5".into())),
            ]
            .into(),
            words: Some(Arc::new(words)),
        }
    }

    #[test]
    fn cues_are_moments_of_the_narration() {
        let c = cues();
        let t = |s: &str| c.resolve(s).unwrap().0;
        assert_eq!(t("@open"), 0.6);
        assert_eq!(t("@s16.end"), 9.0);
        assert_eq!(t("@s16/ochre"), 5.5);
        assert_eq!(t("@open/fire#2"), 2.3);
        assert_eq!(t("@open/red fire.end"), 2.9);
        assert_eq!(t("@/ochre"), 5.5);
        assert!((t("@s16/ochre + 0.25") - 5.75).abs() < 1e-12);
        assert!((t("@s16-0.1") - 4.9).abs() < 1e-12);
        assert_eq!(t("@drop"), 31.2);
        assert!((t("@flame-1") - 1.8).abs() < 1e-12);
        // Words match whole.
        assert!(c.resolve("@s16/a").is_err());
        assert!(c.resolve("@s16/ochr").unwrap_err().contains("nearest: ochre"));
        assert!(c.resolve("@s17").unwrap_err().contains("s16"));
        assert!(c.resolve("@open/fire#3").unwrap_err().contains("only 2 times"));
        // A word said twice, without saying which.
        assert!(c.resolve("@open/fire").unwrap().1.unwrap().contains("2 times"));
        assert!(c.resolve("@open/fire#1").unwrap().1.is_none());
        assert!(Cues::default().resolve("@x").is_err());
        let ring = Cues {
            names: [
                ("a".to_string(), Time::Cue("@b".into())),
                ("b".to_string(), Time::Cue("@a".into())),
            ]
            .into(),
            ..Default::default()
        };
        assert!(ring.resolve("@a").unwrap_err().contains("ring"));
    }

    #[test]
    fn a_cue_is_moved_by_seconds() {
        for (cue, by, is) in [
            ("@open", 0.5, "@open+0.5"),
            ("@open/fire#2+0.5", -0.5, "@open/fire#2"),
            ("@s16.end-0.2", -0.5, "@s16.end-0.7"),
            ("@open/red fire.end", -0.25, "@open/red fire.end-0.25"),
            ("@open", 0.0, "@open"),
            ("no cue", 1.0, "no cue"),
        ] {
            assert_eq!(moved(cue, by), is);
        }
    }

    #[test]
    fn a_handle_in_a_text_is_not_parsed_as_numbers() {
        assert!(is_cue("@s02") && is_cue("@/fire") && !is_cue("@") && !is_cue("#@s02") && !is_cue("@ me"));
    }
}
