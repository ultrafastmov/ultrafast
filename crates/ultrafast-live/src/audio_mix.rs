//! Mixes a document's `audio` nodes for export: each node plays its source
//! from `start` (seconds into the file) at local time `from`, for `duration`
//! seconds (0: to the end), at `rate` (time stretched, pitch kept), inside
//! its timing windows, scaled by `gain` (animatable, linear) and `gain_db`,
//! rising over `fade_in` and falling over `fade_out`. With a `mix` in the
//! document they are leveled together (see [`crate::master`]).

use crate::master::{Loudness, Master};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use ultrafast_graph::{Document, Node, Timing, resolve_chain};
use ultrafast_media::audio::{CHANNELS, Pcm, RATE};

struct Track {
    /// The source decoded at `rate` (time stretched), from `offset` on.
    pcm: Arc<Pcm>,
    rate: f64,
    node: Node,
    chain: Vec<Timing>,
    /// Frame of the whole time-stretched source that `pcm` starts at (0
    /// unless only a span was decoded).
    offset: i64,
    /// Seconds of the whole time-stretched source.
    length: f64,
    /// The bus it is in.
    bus: Option<String>,
    /// It has a `gain_db` or fades.
    shaped: bool,
}

pub struct AudioMix {
    tracks: Vec<Track>,
    master: Option<Arc<Master>>,
    /// What the finished film measures (when the document has a `mix`).
    pub loudness: Option<Loudness>,
}

/// Mix block size: timing and gain are evaluated per block.
const BLOCK: usize = 256;

/// Seconds decoded either side of what a span plays.
const SPAN_MARGIN: f64 = 0.5;

impl AudioMix {
    /// Collects and decodes the document's audio. None if it has none.
    pub fn from_doc(doc: &Document, base_dir: &Path) -> Result<Option<Self>, String> {
        Self::from_doc_range(doc, base_dir, None)
    }

    /// Like [`from_doc`](Self::from_doc), decoding of each source only what
    /// output frames `[a, b)` (48 kHz) play: a minute of a long recording
    /// decodes that minute, not the recording. Sources an export plays from
    /// their start, and that are not much longer, decode whole as before.
    pub fn from_doc_range(
        doc: &Document,
        base_dir: &Path,
        range: Option<(usize, usize)>,
    ) -> Result<Option<Self>, String> {
        Self::collect(doc, base_dir, range, |path, rate, span| {
            match span {
                Some((start, end)) => ultrafast_media::audio::decode_span(path, rate, start, end),
                None => ultrafast_media::audio::decode_rate(path, rate),
            }
            .map(|p| p.map(Arc::new))
            .map_err(|e| e.to_string())
        })
    }

    /// Like [`from_doc`](Self::from_doc), with the caller supplying decoded
    /// sources at a playback rate (the live preview keeps them cached across
    /// edits).
    pub fn from_doc_with(
        doc: &Document,
        base_dir: &Path,
        mut decode: impl FnMut(&Path, f64) -> Result<Option<Arc<Pcm>>, String>,
    ) -> Result<Option<Self>, String> {
        Self::collect(doc, base_dir, None, |path, rate, _| decode(path, rate))
    }

    fn collect(
        doc: &Document,
        base_dir: &Path,
        range: Option<(usize, usize)>,
        mut decode: impl FnMut(&Path, f64, Option<(f64, f64)>) -> Result<Option<Arc<Pcm>>, String>,
    ) -> Result<Option<Self>, String> {
        // A mix is measured over the whole film, whatever part is wanted.
        let range = range.filter(|_| doc.mix.is_none());
        let flat;
        let (nodes, chains) = if doc.needs_flatten() {
            // (Nothing is laid out here: the places its parts are given by name
            // aren't known.)
            flat = doc.flatten_unplaced_in(base_dir).map_err(|e| e.to_string())?;
            (&flat.doc.nodes, Some(&flat.chains))
        } else {
            (&doc.nodes, None)
        };
        // Each node's source, rate, timing chain and (with a range) the
        // source seconds it plays; the sources' spans merged per rate.
        let mut wanted = Vec::new();
        let mut spans: HashMap<String, (f64, f64)> = HashMap::new();
        for (id, node) in nodes {
            if node.op != "audio" {
                continue;
            }
            let Some(src) = ultrafast_render::ops::text(node, "src") else {
                return Err(format!("audio node `{id}` needs `src`"));
            };
            let rate = node
                .params
                .get("rate")
                .and_then(|p| p.eval(0.0))
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0)
                .clamp(0.01, 100.0);
            let chain = chains.and_then(|c| c.get(id)).cloned().unwrap_or_default();
            let key = format!("{src}\u{1f}{rate}");
            // Numbers that go by where a place is aren't known. (The others
            // still say when it doesn't play.)
            let unplaced = node.params.iter().find_map(|(k, p)| Some((k, p.unplaced()?)));
            let mut known = Cow::Borrowed(node);
            if unplaced.is_some() {
                known.to_mut().params.retain(|_, p| p.unplaced().is_none());
            }
            if let Some((a, b)) = range {
                // Nothing of it plays: nothing to decode.
                let Some((s0, s1)) = played_span(&known, &chain, rate, a, b) else {
                    continue;
                };
                let e = spans.entry(key.clone()).or_insert((s0, s1));
                *e = (e.0.min(s0), e.1.max(s1));
            }
            if let Some((k, place)) = unplaced {
                return Err(format!(
                    "audio node `{id}`: its `{k}` goes by where `{place}` is, and a sound can't follow a place by its \
                     name yet: give it the place as numbers"
                ));
            }
            wanted.push((id, node, src, rate, chain, key));
        }
        let mut decoded: HashMap<String, (Arc<Pcm>, i64, f64)> = HashMap::new();
        let mut silent: std::collections::HashSet<String> = Default::default();
        let mut tracks = Vec::new();
        for (id, node, src, rate, chain, key) in wanted {
            if silent.contains(&key) {
                continue;
            }
            let (pcm, offset, length) = match decoded.get(&key) {
                Some(p) => p.clone(),
                None => {
                    let path = ultrafast_render::media_path(base_dir, src);
                    let span = spans.get(&key).and_then(|&(s0, s1)| {
                        let (mut w0, w1) = ((s0 - SPAN_MARGIN).max(0.0), s1 + SPAN_MARGIN);
                        if w0 < 1.0 {
                            w0 = 0.0;
                        }
                        // From the start: a span only if it saves decoding
                        // much of the file (else whole, exactly as before).
                        let saves = w0 > 0.0 || ultrafast_media::audio::duration(&path).is_some_and(|d| d > w1 + 30.0);
                        saves.then_some((w0, w1))
                    });
                    // A source without sound (a silent clip) plays silence.
                    let Some(pcm) = decode(&path, rate, span).map_err(|e| format!("audio node `{id}`: {e}"))? else {
                        silent.insert(key);
                        continue;
                    };
                    let offset = span.map_or(0, |(w0, _)| (w0 / rate * RATE as f64).round() as i64);
                    let whole = pcm.frames() as f64 / RATE as f64;
                    // (Of a span, the file says how long the whole is.)
                    let length = match span {
                        Some(_) => ultrafast_media::audio::duration(&path).map_or(whole, |d| d / rate),
                        None => whole,
                    };
                    decoded.insert(key, (pcm.clone(), offset, length));
                    (pcm, offset, length)
                }
            };
            tracks.push(Track {
                pcm,
                rate,
                shaped: ["gain_db", "fade_in", "fade_out"]
                    .iter()
                    .any(|k| node.params.contains_key(*k)),
                bus: ultrafast_render::ops::text(node, "bus").map(String::from),
                node: node.clone(),
                chain,
                offset,
                length,
            });
        }
        if tracks.is_empty() {
            return Ok(None);
        }
        let mut all = Self {
            tracks,
            master: None,
            loudness: None,
        };
        if let Some(mix) = &doc.mix {
            if let Some((_, why)) = mix.problems().into_iter().find(|(error, _)| *error) {
                return Err(why);
            }
            for t in &all.tracks {
                if let Some(b) = t.bus.as_ref().filter(|b| !mix.buses.contains_key(*b)) {
                    return Err(format!(
                        "an audio node is in bus `{b}`, which the document's `mix` doesn't have"
                    ));
                }
            }
            let frames = (doc.format.duration * RATE as f64).round() as usize;
            let (master, loudness) = Master::of(mix, &all, frames);
            all.master = Some(Arc::new(master));
            all.loudness = Some(loudness);
        }
        Ok(Some(all))
    }

    /// Output frames `[from, from + frames)` (48 kHz) as interleaved stereo.
    pub fn render(&self, from: usize, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0; frames * CHANNELS];
        self.render_into(from, &mut out);
        out
    }

    /// Mixes output frames starting at `from` into `out` (interleaved stereo,
    /// overwritten). Does not allocate, so it can run on an audio thread.
    pub fn render_into(&self, from: usize, out: &mut [f32]) {
        out.fill(0.0);
        match &self.master {
            None => self.tracks.iter().for_each(|t| t.add(from, out, |_| 1.0)),
            Some(m) => {
                self.add_all(m, from, out);
                for (i, f) in out.chunks_exact_mut(CHANNELS).enumerate() {
                    let g = m.film(from + i);
                    f.iter_mut().for_each(|v| *v *= g);
                }
            }
        }
        for s in out.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
    }

    /// Adds the tracks of one bus (None: those in no bus) to `out`, scaled
    /// by `gain` of each frame.
    pub(crate) fn add_bus(&self, bus: Option<&str>, from: usize, out: &mut [f32], gain: impl Fn(usize) -> f32 + Copy) {
        for t in self.tracks.iter().filter(|t| t.bus.as_deref() == bus) {
            t.add(from, out, gain);
        }
    }

    /// Adds every track to `out` at its bus's level.
    pub(crate) fn add_all(&self, m: &Master, from: usize, out: &mut [f32]) {
        for t in &self.tracks {
            match t.bus.as_deref() {
                None => t.add(from, out, |_| 1.0),
                Some(b) => t.add(from, out, |frame| m.bus(b, frame)),
            }
        }
    }
}

impl Track {
    /// Adds it to `out`, the output from frame `from` on, scaled by `by` of
    /// each frame.
    fn add(&self, from: usize, out: &mut [f32], by: impl Fn(usize) -> f32) {
        let frames = out.len() / CHANNELS;
        let mut k = 0;
        while k < frames {
            let n = BLOCK.min(frames - k);
            let t = (from + k) as f64 / RATE as f64;
            if let Some(local) = resolve_chain(&self.chain, t) {
                let num = |name: &str, d: f64| number(&self.node, name, local, d);
                let rate = RATE as f64;
                let begin = begins(&self.node, local);
                let duration = num("duration", 0.0);
                // This block's frames inside the sound's window (the
                // first frame at or after an edge, float noise aside).
                let frame_at = |s: f64| ((s * rate - 1e-6).ceil().max(0.0) as usize).min(n);
                let mut lo = frame_at(begin - local);
                let hi = if duration > 0.0 {
                    frame_at(begin + duration - local)
                } else {
                    n
                };
                // Frame of the (time-stretched) source at the block's
                // first frame; nothing plays before the source starts.
                let start = num("start", 0.0) / self.rate;
                let pos = ((start + local - begin) * rate).round() as i64 - self.offset;
                lo = lo.max((-pos).max(0) as usize);
                let src = &self.pcm;
                if lo < hi && ((pos + lo as i64) as usize) < src.frames() {
                    let mut gain = num("gain", 1.0) as f32;
                    let s0 = (pos + lo as i64) as usize;
                    let len = (hi - lo).min(src.frames() - s0);
                    let dst = &mut out[(k + lo) * CHANNELS..(k + lo + len) * CHANNELS];
                    let heard = &src.samples[s0 * CHANNELS..(s0 + len) * CHANNELS];
                    let pairs = dst.chunks_exact_mut(CHANNELS).zip(heard.chunks_exact(CHANNELS));
                    if !self.shaped {
                        for (i, (d, s)) in pairs.enumerate() {
                            let g = gain * by(from + k + lo + i);
                            d.iter_mut().zip(s).for_each(|(d, s)| *d += s * g);
                        }
                    } else {
                        gain *= 10f64.powf(num("gain_db", 0.0) / 20.0) as f32;
                        let (rise, fall) = (num("fade_in", 0.0), num("fade_out", 0.0));
                        // Where it ends by itself, or is told to.
                        let left = (self.length - start).max(0.0);
                        let long = if duration > 0.0 { duration.min(left) } else { left };
                        for (i, (d, s)) in pairs.enumerate() {
                            let at = local - begin + (lo + i) as f64 / rate;
                            let g = gain * by(from + k + lo + i) * (faded(at, rise) * faded(long - at, fall)) as f32;
                            d.iter_mut().zip(s).for_each(|(d, s)| *d += s * g);
                        }
                    }
                }
            }
            k += n;
        }
    }
}

/// How far a fade of `long` seconds has come after `at`: a sine squared, as
/// loud halfway as two that cross need it.
fn faded(at: f64, long: f64) -> f64 {
    if long <= 0.0 || at >= long {
        return 1.0;
    }
    (at.max(0.0) / long * std::f64::consts::FRAC_PI_2).sin().powi(2)
}

fn number(node: &Node, name: &str, local: f64, default: f64) -> f64 {
    let v = node.params.get(name).and_then(|p| p.eval_vals(local));
    v.and_then(|v| v.first().copied()).unwrap_or(default)
}

/// Local seconds a sound starts at: `at`, or `from`.
fn begins(node: &Node, local: f64) -> f64 {
    let name = if node.params.contains_key("at") { "at" } else { "from" };
    number(node, name, local, 0.0)
}

/// Source seconds `(start, end)` (before the time stretch) of an `audio`
/// node that output frames `[a, b)` (48 kHz) play, by the same arithmetic
/// as [`AudioMix::render_into`]; None if they play none of it.
pub fn played_span(node: &Node, chain: &[Timing], rate: f64, a: usize, b: usize) -> Option<(f64, f64)> {
    let r = RATE as f64;
    let (mut s0, mut s1) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut k = a;
    while k < b {
        let n = BLOCK.min(b - k);
        if let Some(local) = resolve_chain(chain, k as f64 / r) {
            let num = |name: &str, d: f64| {
                node.params
                    .get(name)
                    .and_then(|p| p.eval(local))
                    .and_then(|v| v.first().copied())
                    .unwrap_or(d)
            };
            let begin = begins(node, local);
            let duration = num("duration", 0.0);
            let frame_at = |s: f64| ((s * r - 1e-6).ceil().max(0.0) as usize).min(n);
            let mut lo = frame_at(begin - local);
            let hi = if duration > 0.0 {
                frame_at(begin + duration - local)
            } else {
                n
            };
            let pos = ((num("start", 0.0) / rate + local - begin) * r).round() as i64;
            lo = lo.max((-pos).max(0) as usize);
            if lo < hi {
                s0 = s0.min((pos + lo as i64) as f64 / r * rate);
                s1 = s1.max((pos + hi as i64) as f64 / r * rate);
            }
        }
        k += n;
    }
    (s0 <= s1).then_some((s0, s1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1 s source whose samples count up, mixed by one `audio` node.
    fn mix(params: serde_json::Value) -> Vec<f32> {
        let doc = Document::from_json(
            &serde_json::json!({
                "version": 1,
                "format": {"width": 16, "height": 16, "fps": 30, "duration": 2},
                "nodes": {"a": {"op": "audio", "params": params}, "s": {"op": "solid"}},
                "output": "s"
            })
            .to_string(),
        )
        .unwrap();
        let samples = (0..RATE as usize).flat_map(|i| [i as f32 / 1e6; CHANNELS]).collect();
        let pcm = Arc::new(Pcm { samples });
        let m = AudioMix::from_doc_with(&doc, Path::new("."), |_, _| Ok(Some(pcm.clone())))
            .unwrap()
            .unwrap();
        m.render(0, 2 * RATE as usize).chunks(CHANNELS).map(|c| c[0]).collect()
    }

    #[test]
    fn window_offset_and_gain() {
        // Starts at 0.5 s from 0.25 s into the source, plays 0.1 s, half gain.
        let out = mix(serde_json::json!({"src": "x", "from": 0.5, "start": 0.25, "duration": 0.1, "gain": 0.5}));
        let at = |s: f64| out[(s * RATE as f64) as usize];
        assert_eq!(at(0.499), 0.0);
        assert!((at(0.5) - 0.5 * 12_000.0 / 1e6).abs() < 1e-6);
        assert!((at(0.55) - 0.5 * 14_400.0 / 1e6).abs() < 1e-6);
        assert_eq!(at(0.6), 0.0);
        // Without a duration it plays to the source's end (0.75 s later).
        let out = mix(serde_json::json!({"src": "x", "from": 0.5, "start": 0.25}));
        assert!(out[(1.249 * RATE as f64) as usize] > 0.0);
        assert_eq!(out[(1.26 * RATE as f64) as usize], 0.0);
    }

    /// A cord hung from a hook by its name: where that is isn't known here,
    /// and nobody hears it.
    #[test]
    fn what_hangs_from_a_named_place_changes_no_sound() {
        let film = |sound: serde_json::Value| {
            let mut film = serde_json::json!({
                "version": 1,
                "format": {"width": 16, "height": 16, "fps": 30, "duration": 2},
                "components": {"cord": {"params": {"to": [0, 0]}, "output": "l", "nodes": {
                    "l": {"op": "path", "params": {"d": "M0 0H1", "position": {"expr": ["$to.x / 2", "$to.y"]}}}}}},
                "nodes": {"hook": {"op": "solid"}, "c": {"op": "cord", "params": {"to": "hook.top"}},
                    "s": {"op": "over", "inputs": ["hook", "c"]}},
                "output": "s"
            });
            film["nodes"]
                .as_object_mut()
                .unwrap()
                .extend(sound.as_object().unwrap().clone());
            let doc = Document::from_json(&film.to_string()).unwrap();
            let pcm = Arc::new(Pcm {
                samples: vec![0.25; RATE as usize * CHANNELS],
            });
            AudioMix::from_doc_with(&doc, Path::new("."), |_, _| Ok(Some(pcm.clone()))).unwrap()
        };
        assert!(film(serde_json::json!({})).is_none());
        let m = film(serde_json::json!({"a": {"op": "audio", "params": {"src": "x", "from": 1}}})).unwrap();
        let out = m.render(0, 2 * RATE as usize);
        assert_eq!((out[0], out[3 * RATE as usize / 2 * CHANNELS]), (0.0, 0.25));
    }

    /// A hum that is louder the further right a place is: by its name that
    /// isn't known here, and silence is not what was asked for.
    #[test]
    fn a_sound_that_goes_by_a_named_place_says_so() {
        let hum = |to: serde_json::Value, more: serde_json::Value, range| {
            let mut sound = serde_json::json!({"src": "x", "from": 1, "gain": {"expr": "$to.x / 400"}});
            sound.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            let doc = Document::from_json(
                &serde_json::json!({
                    "version": 1,
                    "format": {"width": 16, "height": 16, "fps": 30, "duration": 4},
                    "components": {"hum": {"params": {"to": [0, 0]}, "output": "a", "nodes": {
                        "a": {"op": "audio", "params": sound, "timing": {"out": 3}}}}},
                    "nodes": {"hook": {"op": "solid"}, "h": {"op": "hum", "params": {"to": to}}},
                    "output": "hook"
                })
                .to_string(),
            )
            .unwrap();
            let pcm = Arc::new(Pcm {
                samples: vec![0.5; 4 * RATE as usize * CHANNELS],
            });
            AudioMix::collect(&doc, Path::new("."), range, |_, _, _| Ok(Some(pcm.clone())))
        };
        let (none, r) = (serde_json::json!({}), RATE as usize);
        let named = |more: &serde_json::Value, range| hum("hook.top".into(), more.clone(), range);
        let why = named(&none, None).err().unwrap();
        assert!(
            why.contains("`h/a`") && why.contains("`gain`") && why.contains("`hook.top`"),
            "{why}"
        );
        // With numbers it is heard.
        let m = hum(serde_json::json!([200, 0]), none.clone(), None).unwrap().unwrap();
        assert_eq!(m.render(0, 2 * r)[3 * r / 2 * CHANNELS], 0.25);
        // Seconds it doesn't play in don't need to know.
        assert!(named(&none, Some((0, r / 2))).unwrap().is_none());
        assert!(named(&none, Some((0, 2 * r))).is_err());
        // When it begins isn't known either: any time while it is there.
        let when = serde_json::json!({"from": {"expr": "$to.x"}, "gain": 1});
        assert!(named(&when, Some((0, r / 2))).err().unwrap().contains("`from`"));
        assert!(named(&when, Some((3 * r, 4 * r))).unwrap().is_none());
    }

    #[test]
    fn played_span_follows_timing_and_rate() {
        let node: Node = serde_json::from_value(serde_json::json!({
            "op": "audio", "params": {"src": "x", "start": 60, "from": 1, "duration": 2, "rate": 2}
        }))
        .unwrap();
        let r = RATE as usize;
        // Output 0..4 s plays local 1..3 s: source 60 + 2 * (0..2) s.
        let (s0, s1) = played_span(&node, &[], 2.0, 0, 4 * r).unwrap();
        assert!((s0 - 60.0).abs() < 1e-3 && (s1 - 64.0).abs() < 1e-3, "{s0} {s1}");
        // Shifted by a timing offset of 10 s: output 10.5..11.5 s is local 0.5..1.5.
        let chain = [Timing {
            offset: 10.0,
            ..Default::default()
        }];
        let (s0, s1) = played_span(&node, &chain, 2.0, 10 * r + r / 2, 11 * r + r / 2).unwrap();
        assert!((s0 - 60.0).abs() < 1e-3 && (s1 - 61.0).abs() < 1e-3, "{s0} {s1}");
        // Nothing plays before `from`.
        assert!(played_span(&node, &[], 2.0, 0, r / 2).is_none());
    }

    /// A chapter deep into a long recording decodes only its span, and mixes
    /// exactly what decoding the whole recording mixes.
    #[test]
    fn span_decode_matches_whole_decode() {
        if std::process::Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("skipped: no ffmpeg");
            return;
        }
        let dir = std::env::temp_dir().join(format!("ultrafast-audio-span-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // 120 s of a ramp that never repeats within a second's error.
        let n = 120 * RATE as usize;
        let pcm = Pcm {
            samples: (0..n)
                .flat_map(|i| [((i % 40_000) as f32 / 40_000.0) - 0.5; CHANNELS])
                .collect(),
        };
        ultrafast_media::audio::write_wav(&dir.join("long.wav"), &pcm).unwrap();
        let doc = Document::from_json(
            &serde_json::json!({
                "version": 1,
                "format": {"width": 16, "height": 16, "fps": 30, "duration": 3},
                "nodes": {"a": {"op": "audio", "params": {"src": "long.wav", "start": 90.25, "from": 0.5}},
                          "s": {"op": "solid"}},
                "output": "s"
            })
            .to_string(),
        )
        .unwrap();
        let r = RATE as usize;
        let span = AudioMix::from_doc_range(&doc, &dir, Some((0, 3 * r))).unwrap().unwrap();
        assert!(span.tracks[0].offset > 0, "decoded a span");
        assert!(
            span.tracks[0].pcm.duration() < 5.0,
            "decoded {} s",
            span.tracks[0].pcm.duration()
        );
        let whole = AudioMix::from_doc(&doc, &dir).unwrap().unwrap();
        let (a, b) = (span.render(0, 3 * r), whole.render(0, 3 * r));
        // A source without sound decodes to nothing either way.
        let silent = dir.join("silent.mp4");
        let made = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:size=16x16:rate=30",
                "-t",
                "2",
            ])
            .arg(&silent)
            .status()
            .is_ok_and(|s| s.success());
        if made {
            assert!(
                ultrafast_media::audio::decode_span(&silent, 1.0, 0.5, 1.5)
                    .unwrap()
                    .is_none()
            );
        }
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "worst sample difference {worst}");
        assert!(a[r * CHANNELS] != 0.0, "plays after `from`");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
