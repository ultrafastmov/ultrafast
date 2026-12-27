//! ultrafast document model.
//!
//! A [`Document`] is a procedural node graph addressed by stable string ids.
//! It has no GPU dependency: documents can be parsed, validated, edited and
//! diffed anywhere. All mutation goes through [`Edit`] so that every change is
//! serializable and classifiable as param-only or structural.

#[cfg(test)]
ultrafast_test_cache::own!();

mod canonical;
pub mod changes;
pub mod computed;
pub mod cues;
mod curve;
pub mod driver;
mod edit;
pub mod expr;
mod flatten;
mod fonts;
mod items;
pub mod mix;
mod nodes;
pub mod outside;
pub mod pack;
pub mod path_text;
pub mod points;
pub mod rig;
pub mod sequence;
pub mod settings;
pub mod snap;
mod stop;
mod timing;
pub mod used;
mod vals;

pub use canonical::canonical_json;
pub use changes::Changes;
pub use computed::Computed;
pub use cues::{Cues, Time};
pub use curve::{Ease, Interp, Key, KeySpace};
pub use edit::{Change, Edit, EditError, parse_edits};
pub use flatten::{Component, Flat, Keeps};
pub use items::{Item, ItemRef, names_apart};
pub use mix::Mix;
pub use nodes::Nodes;
pub use points::Point;
pub use stop::{stop, stop_here_by, stopped};
pub use timing::{Timing, resolve_chain, resolve_chain_at};
pub use vals::Vals;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub type NodeId = String;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Format {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// Seconds.
    pub duration: f64,
    /// Temporal supersampling: each output frame averages `samples` renders
    /// spread over `shutter` frames (0.5 = a 180 degree shutter), centered on
    /// the frame time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_blur: Option<MotionBlur>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotionBlur {
    pub samples: u32,
    #[serde(default = "half")]
    pub shutter: f64,
    /// More samples where things move fast, up to this many: a frame takes
    /// one per [`MotionBlur::SPACING`] px its fastest layer moves over the
    /// shutter, never fewer than `samples`, so a whip pan blurs smooth
    /// instead of in steps while slow frames stay cheap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_samples: Option<u32>,
}

fn half() -> f64 {
    0.5
}

impl MotionBlur {
    /// Px of motion one sample covers when the count adapts.
    pub const SPACING: f64 = 2.0;

    /// The most samples a frame takes, whatever it asks for. (Films ask for
    /// up to 128; each takes time, and memory for what moves.)
    pub const MOST: u32 = 1024;

    /// Samples for a frame whose fastest layer moves `px` over the shutter.
    pub fn samples_for(&self, px: f64) -> u32 {
        self.wanted_for(px).min(Self::MOST)
    }

    fn wanted_for(&self, px: f64) -> u32 {
        match self.max_samples {
            Some(max) if max > self.samples => {
                let want = (px / Self::SPACING - 1e-6).ceil();
                if want.is_nan() {
                    self.samples
                } else {
                    (want.min(max as f64) as u32).clamp(self.samples, max)
                }
            }
            _ => self.samples,
        }
    }
}

impl Format {
    pub fn frame_count(&self) -> u64 {
        (self.duration * self.fps).round().max(0.0) as u64
    }

    pub fn time_of(&self, frame: u64) -> f64 {
        frame as f64 / self.fps
    }
}

/// A parameter value as written in the document.
///
/// Numbers and vectors are plain JSON. An animated param is an object with a
/// `keys` array; any param can become animated without changing its node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Param {
    Number(f64),
    Vector(Vec<f64>),
    Text(String),
    Bool(bool),
    Animated {
        #[serde(serialize_with = "write_keys")]
        keys: Vec<Key>,
        /// After the last key: start over, or play back and forth.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repeat: Option<driver::Repeat>,
        /// How values move between the keys: straight and eased unless set.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        interp: Option<Interp>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        space: Option<KeySpace>,
    },
    Wiggle {
        wiggle: driver::Wiggle,
    },
    Oscillate {
        oscillate: driver::Oscillate,
    },
    Audio {
        audio: driver::AudioDriver,
    },
    /// Computed from time: `{"expr": "540 + 200 * sin(t * 3)"}`, or a list
    /// of expressions for a vector.
    Expr {
        expr: expr::Expr,
    },
    /// Worked out by the engine (see [`computed`]); never read from JSON.
    #[serde(skip_deserializing, serialize_with = "write_computed")]
    Computed(Computed),
    /// What an instance gave, read on its clock (see [`outside`]); never read
    /// from JSON.
    #[serde(skip_deserializing)]
    Outside(Box<outside::Outside>),
}

/// The time on the keys at `t`.
fn repeated(keys: &[Key], repeat: Option<driver::Repeat>, t: f64) -> f64 {
    match (repeat, keys.first(), keys.last()) {
        (Some(r), Some(a), Some(b)) => driver::repeat_time(t, a.t, b.t, r),
        _ => t,
    }
}

fn write_computed<S: serde::Serializer>(c: &Computed, s: S) -> Result<S::Ok, S::Error> {
    s.collect_map([("computed", format!("{c:?}"))])
}

impl Param {
    /// Keys, straight from one to the next.
    pub fn keyed(keys: Vec<Key>) -> Param {
        Param::Animated {
            keys,
            repeat: None,
            interp: None,
            space: None,
        }
    }

    /// Whether the value changes with time.
    pub fn is_animated(&self) -> bool {
        match self {
            Param::Animated { keys, .. } => keys.len() > 1,
            Param::Wiggle { .. } | Param::Oscillate { .. } | Param::Audio { .. } | Param::Expr { .. } => true,
            Param::Computed(_) | Param::Outside(_) => true,
            _ => false,
        }
    }

    /// Whether the param (named `name`) has a word cue in it.
    pub fn uses_cues(&self, name: &str) -> bool {
        match self {
            Param::Animated { keys, .. } => keys.iter().any(|k| k.cue.is_some()),
            Param::Text(s) => cues::TIME_PARAMS.contains(&name) && cues::is_cue(s),
            Param::Expr { expr } => expr.uses_cues(),
            Param::Wiggle { wiggle } => wiggle.base.as_ref().is_some_and(|b| b.uses_cues("")),
            Param::Oscillate { oscillate } => oscillate.base.as_ref().is_some_and(|b| b.uses_cues("")),
            Param::Outside(o) => o.param.uses_cues(name),
            _ => false,
        }
    }

    /// Calls `f` on it and on every value in it: a motion's base, and in an
    /// expression the values of settings.
    pub fn each<'a>(&'a self, f: &mut dyn FnMut(&'a Param)) {
        f(self);
        match self {
            Param::Expr { expr } => expr.held(&mut |p| p.each(f)),
            Param::Wiggle { wiggle } => wiggle.base.iter().for_each(|b| b.each(f)),
            Param::Oscillate { oscillate } => oscillate.base.iter().for_each(|b| b.each(f)),
            Param::Outside(o) => o.param.each(f),
            _ => {}
        }
    }

    pub fn each_mut(&mut self, f: &mut dyn FnMut(&mut Param)) {
        f(self);
        self.within_mut(&mut |p| p.each_mut(f));
    }

    /// Calls `f` on the values right in it.
    pub(crate) fn within_mut(&mut self, f: &mut dyn FnMut(&mut Param)) {
        match self {
            Param::Expr { expr } => expr.held_mut(f),
            Param::Wiggle { wiggle } => wiggle.base.iter_mut().for_each(|b| f(b)),
            Param::Oscillate { oscillate } => oscillate.base.iter_mut().for_each(|b| f(b)),
            Param::Outside(o) => f(&mut o.param),
            _ => {}
        }
    }

    /// The sounds it follows, itself or in a value it holds.
    pub fn sounds(&self) -> Vec<&driver::AudioDriver> {
        let mut out = Vec::new();
        self.each(&mut |p| {
            if let Param::Audio { audio } = p {
                out.push(audio);
            }
        });
        out
    }

    /// Its keys in time order, however they were written (the order keys
    /// are written in is not the order they play in: a list built out of
    /// order played back and forth between them).
    pub fn keys_in_time_order(&mut self) {
        match self {
            Param::Animated { keys, .. } if keys.windows(2).any(|w| w[1].t < w[0].t) => {
                keys.sort_by(|a, b| a.t.total_cmp(&b.t));
            }
            Param::Outside(o) => o.param.keys_in_time_order(),
            _ => {}
        }
    }

    /// The first key written before one at an earlier time: (its place from
    /// 0, its time, and the time of the key before it). Keys with cues are
    /// timed later, so aren't judged.
    pub fn key_out_of_order(&self) -> Option<(usize, f64, f64)> {
        match self {
            Param::Animated { keys, .. } if keys.iter().all(|k| k.cue.is_none()) => keys
                .windows(2)
                .position(|w| w[1].t < w[0].t)
                .map(|i| (i + 1, keys[i + 1].t, keys[i].t)),
            _ => None,
        }
    }

    /// The param with its cues as seconds, by `time` (which is given each
    /// cue). `None` when it has none.
    pub fn with_cues(&self, name: &str, time: &mut dyn FnMut(&str) -> f64) -> Option<Param> {
        if !self.uses_cues(name) {
            return None;
        }
        Some(match self {
            Param::Animated {
                keys,
                repeat,
                interp,
                space,
            } => {
                let mut keys = keys.clone();
                for k in &mut keys {
                    if let Some(c) = k.cue.take() {
                        k.t = time(&c);
                    }
                }
                Param::Animated {
                    keys,
                    repeat: *repeat,
                    interp: *interp,
                    space: *space,
                }
            }
            Param::Text(s) => Param::Number(time(s)),
            Param::Expr { expr } => Param::Expr { expr: expr.bound(time) },
            Param::Wiggle { wiggle } => {
                let mut w = wiggle.clone();
                w.base = w.base.map(|b| Box::new(b.with_cues("", time).unwrap_or(*b)));
                Param::Wiggle { wiggle: w }
            }
            Param::Oscillate { oscillate } => {
                let mut o = oscillate.clone();
                o.base = o.base.map(|b| Box::new(b.with_cues("", time).unwrap_or(*b)));
                Param::Oscillate { oscillate: o }
            }
            Param::Outside(o) => {
                let mut o = o.clone();
                if let Some(read) = o.param.with_cues(name, time) {
                    o.param = read;
                }
                Param::Outside(o)
            }
            p => p.clone(),
        })
    }

    /// Evaluates the param at time `t` (seconds) into a numeric vector.
    /// Returns `None` for text and bool params.
    /// Like [`Param::eval`], without allocating for up to 16 values.
    pub fn eval_vals(&self, t: f64) -> Option<Vals> {
        match self {
            Param::Number(n) => Some(Vals::from_slice(&[*n])),
            Param::Vector(v) => Some(Vals::from_slice(v)),
            Param::Animated {
                keys,
                repeat,
                interp,
                space,
            } => curve::sample_vals(keys, repeated(keys, *repeat, t), *interp, *space),
            Param::Text(_) | Param::Bool(_) => None,
            Param::Computed(c) => Some(c.eval(t)),
            Param::Expr { expr } => Some(expr.eval_vals(t)),
            Param::Outside(o) => o.param.eval_vals(o.time(t)),
            other => other.eval(t).map(Vals::Heap),
        }
    }

    /// Puts its values at `t` into `out`, as many as fit, and says how many
    /// there are: like [`Param::eval`], for reading a few numbers often.
    pub fn eval_to(&self, t: f64, out: &mut [f64]) -> Option<usize> {
        match self {
            Param::Number(n) => Some(vals::put(&[*n], out)),
            Param::Vector(v) => Some(vals::put(v, out)),
            Param::Animated {
                keys,
                repeat,
                interp,
                space,
            } => curve::sample_to(keys, repeated(keys, *repeat, t), *interp, *space, out),
            Param::Expr { expr } => Some(expr.eval_to(t, out)),
            Param::Computed(c) => Some(c.eval_to(t, out)),
            Param::Outside(o) => o.param.eval_to(o.time(t), out),
            Param::Text(_) | Param::Bool(_) => None,
            other => other.eval(t).map(|v| vals::put(&v, out)),
        }
    }

    /// Of keys that go straight from one to the next (no `interp` or
    /// `space`): the values of the keys either side of `t`, and how far it
    /// has gone from the one to the other, 0..1 as their ease goes.
    pub fn between(&self, t: f64) -> Option<(&[f64], &[f64], f64)> {
        match self {
            Param::Animated {
                keys,
                repeat,
                interp: None,
                space: None,
            } => curve::between(keys, repeated(keys, *repeat, t)),
            Param::Outside(o) => o.param.between(o.time(t)),
            _ => None,
        }
    }

    pub fn eval(&self, t: f64) -> Option<Vec<f64>> {
        match self {
            Param::Number(n) => Some(vec![*n]),
            Param::Vector(v) => Some(v.clone()),
            Param::Animated {
                keys,
                repeat,
                interp,
                space,
            } => curve::sample(keys, repeated(keys, *repeat, t), *interp, *space),
            Param::Wiggle { wiggle } => Some(wiggle.eval(t)),
            Param::Oscillate { oscillate } => Some(oscillate.eval(t)),
            Param::Audio { audio } => Some(vec![audio.range.first().copied().unwrap_or(0.0)]),
            Param::Expr { expr } => Some(expr.eval(t)),
            Param::Computed(c) => Some(c.eval(t).to_vec()),
            Param::Outside(o) => o.param.eval(o.time(t)),
            Param::Text(_) | Param::Bool(_) => None,
        }
    }
}

/// A param read as `N` numbers at many times, found by its name once: one
/// number stands for all of them, and what is missing is 0.
#[derive(Debug, Clone)]
pub enum Nums<'a, const N: usize> {
    /// The same at any time.
    Always([f64; N]),
    /// The param, and what there is when it has no numbers.
    Over(std::borrow::Cow<'a, Param>, [f64; N]),
}

impl<'a, const N: usize> Nums<'a, N> {
    /// `node`'s `name`; `default` when it has none.
    pub fn of(node: &'a Node, name: &str, default: [f64; N]) -> Self {
        let over = |p| Nums::Over(std::borrow::Cow::Borrowed(p), default);
        match node.params.get(name) {
            None => Nums::Always(default),
            Some(p) if p.is_animated() => over(p),
            Some(p) => Nums::Always(over(p).at(0.0)),
        }
    }

    /// With a param of its own, for keeping longer than the node. (One that never
    /// changes is these numbers, however it is written.)
    pub fn owned(self) -> Nums<'static, N> {
        match self {
            Nums::Over(p, default) if !p.changes().is_never() => {
                Nums::Over(std::borrow::Cow::Owned(p.into_owned()), default)
            }
            all => Nums::Always(all.at(0.0)),
        }
    }

    /// Whether it changes over time.
    pub fn changes(&self) -> bool {
        matches!(self, Nums::Over(..))
    }

    /// At local time `t`.
    pub fn at(&self, t: f64) -> [f64; N] {
        match self {
            Nums::Always(v) => *v,
            Nums::Over(p, default) => {
                let mut v = [0.0; N];
                match p.eval_to(t, &mut v) {
                    None => *default,
                    Some(1) => [v[0]; N],
                    Some(_) => v,
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Node {
    /// Operation name, for example `solid`, `shape`, `over`.
    pub op: String,
    pub params: BTreeMap<String, Param>,
    /// Named image inputs, mapping port name to source node id. Written as
    /// a list, they are the ports `in0`, `in1`, ... in order: an `over`
    /// takes its layers that way, bottom first (see [`Node::layers`]).
    pub inputs: BTreeMap<String, NodeId>,
    /// Visibility window and local time (see [`Timing`]).
    pub timing: Option<Timing>,
    /// The times of `timing` that are cues (there they are 0 until
    /// flattening reads them).
    pub timing_cues: Option<Box<cues::TimingCues>>,
    /// An ordered list the node holds (see [`Item`]).
    pub items: Vec<Item>,
}

impl<'de> Deserialize<'de> for Node {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Node {
            op: String,
            #[serde(default)]
            params: BTreeMap<String, Param>,
            #[serde(default, deserialize_with = "inputs_map_or_list")]
            inputs: BTreeMap<String, NodeId>,
            #[serde(default)]
            timing: Option<cues::WrittenTiming>,
            #[serde(default)]
            items: Vec<Item>,
        }
        let n = Node::deserialize(d)?;
        let mut node = Self {
            op: n.op,
            params: n.params,
            inputs: n.inputs,
            items: n.items,
            ..Default::default()
        };
        node.set_timing(n.timing);
        Ok(node)
    }
}

impl Node {
    pub fn is_animated(&self) -> bool {
        let items = self.items.iter().flat_map(|i| i.params.values());
        self.params.values().chain(items).any(Param::is_animated)
    }

    /// Its `timing` as it is written, cues and all.
    pub fn written_timing(&self) -> Option<cues::WrittenTiming> {
        self.timing
            .map(|t| cues::WrittenTiming::new(t, self.timing_cues.as_deref()))
    }

    pub fn set_timing(&mut self, timing: Option<cues::WrittenTiming>) {
        (self.timing, self.timing_cues) = match timing {
            Some(t) => {
                let (t, cues) = t.parts();
                (Some(t), cues)
            }
            None => (None, None),
        };
    }

    /// The nodes it reads: its inputs, and what its items name.
    pub fn sources(&self) -> impl Iterator<Item = &NodeId> {
        self.inputs
            .values()
            .chain(self.items.iter().flat_map(|i| i.sources().map(|(_, s)| s)))
    }

    /// Whether any of its times is a word cue.
    pub fn uses_cues(&self) -> bool {
        self.timing_cues.is_some()
            || self.params.iter().any(|(k, p)| p.uses_cues(k))
            || self.items.iter().any(|i| i.params.iter().any(|(k, p)| p.uses_cues(k)))
    }

    /// An `over` whose inputs are a list of layers (ports `in0`, `in1`,
    /// ...): the layers, bottom first. Each paints over the ones before it
    /// with the node's params, as a chain of two-input `over`s would.
    /// `None` for any other node, an `over` on `fg` and `bg` included.
    pub fn layers(&self) -> Option<Vec<&NodeId>> {
        if self.op != "over" || self.inputs.is_empty() {
            return None;
        }
        let mut layers = Vec::with_capacity(self.inputs.len());
        for (port, id) in &self.inputs {
            layers.push((layer_port(port)?, id));
        }
        layers.sort_by_key(|(k, _)| *k);
        Some(layers.into_iter().map(|(_, id)| id).collect())
    }
}

/// The number of a layer port: `in0` is 0, `in12` is 12 (and `in01` none).
fn layer_port(port: &str) -> Option<usize> {
    let k: usize = port.strip_prefix("in")?.parse().ok()?;
    (port.len() == 2 + k.to_string().len()).then_some(k)
}

/// The first node of `nodes` that reads a list of holds ([`snap::is_list`]):
/// they draw nothing, and are taken out before a film is laid out, so what
/// read one would read a node that isn't there. `within` comes first in the
/// error ("component `c` ").
fn lists_read(nodes: &BTreeMap<NodeId, Node>, within: &str) -> Result<(), DocumentError> {
    for (id, node) in nodes {
        let inputs = node.inputs.iter().map(|(port, t)| {
            let said = match (node.op.as_str(), layer_port(port)) {
                ("over", Some(k)) => format!("layer {} of its `inputs`", k + 1),
                _ => format!("input `{port}`"),
            };
            (said, t)
        });
        let items = node.items.iter().enumerate().flat_map(|(i, item)| {
            item.sources()
                .map(move |(key, t)| (format!("`{key}` of its item `{}`", item.name(i)), t))
        });
        for (port, target) in inputs.chain(items) {
            if let Some(list) = nodes.get(target).filter(|n| snap::is_list(n)) {
                return Err(DocumentError::ReadsList {
                    at: format!("{within}node `{id}`"),
                    port,
                    list: target.clone(),
                    op: list.op.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Inputs as a map of port to node id, or as a list of node ids, which are
/// the ports `in0`, `in1`, ... in order.
pub(crate) fn inputs_map_or_list<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<String, NodeId>, D::Error> {
    struct Inputs;
    impl<'de> serde::de::Visitor<'de> for Inputs {
        type Value = BTreeMap<String, NodeId>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a map of port name to node id, or a list of node ids (an `over`'s layers, bottom first)")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut m: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((port, id)) = m.next_entry::<String, NodeId>()? {
                out.insert(port, id);
            }
            Ok(out)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut s: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some(id) = s.next_element::<NodeId>()? {
                out.insert(format!("in{}", out.len()), id);
            }
            Ok(out)
        }
    }
    d.deserialize_any(Inputs)
}

/// Writes a node as it derives, except that an `over`'s layers
/// ([`Node::layers`], numbered `in0` up without a gap) are written back as
/// the list they were read from.
impl Serialize for Node {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let as_list = self
            .layers()
            .is_some_and(|l| (0..l.len()).all(|k| self.inputs.contains_key(&format!("in{k}"))));
        let fields = 1
            + usize::from(!self.params.is_empty())
            + usize::from(!self.inputs.is_empty())
            + usize::from(!self.items.is_empty())
            + usize::from(self.timing.is_some());
        let mut st = s.serialize_struct("Node", fields)?;
        st.serialize_field("op", &self.op)?;
        if self.params.is_empty() {
            st.skip_field("params")?;
        } else {
            st.serialize_field("params", &self.params)?;
        }
        if self.inputs.is_empty() {
            st.skip_field("inputs")?;
        } else if as_list {
            let layers: Vec<&NodeId> = (0..self.inputs.len())
                .map(|k| &self.inputs[&format!("in{k}")])
                .collect();
            st.serialize_field("inputs", &layers)?;
        } else {
            st.serialize_field("inputs", &self.inputs)?;
        }
        if self.items.is_empty() {
            st.skip_field("items")?;
        } else {
            st.serialize_field("items", &self.items)?;
        }
        match self.written_timing() {
            Some(t) => st.serialize_field("timing", &t)?,
            None => st.skip_field("timing")?,
        }
        st.end()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Document {
    pub version: u32,
    pub format: Format,
    pub output: NodeId,
    pub nodes: Nodes,
    /// The packs it uses parts of, each by version and fingerprint (see
    /// [`pack`]).
    #[serde(default)]
    pub packs: BTreeMap<String, String>,
    /// Reusable sub-graphs; a node whose `op` names one is an instance.
    /// (With them, once its packs are read, the parts it uses: those are
    /// never written back.)
    #[serde(default)]
    pub components: BTreeMap<String, Component>,
    /// Where its word cues look (see [`cues`]).
    #[serde(default)]
    pub cues: Option<Cues>,
    /// How its sounds are mixed (see [`mix`]).
    #[serde(default)]
    pub mix: Option<Mix>,
    /// Where its packs are looked for, once they were.
    #[serde(skip)]
    pub(crate) store: Option<std::sync::Arc<pack::Store>>,
    /// The components it has from packs.
    #[serde(skip)]
    pub(crate) borrowed: BTreeSet<String>,
    /// What the film's own components say that this window of it left out
    /// (see [`Document::window`] and [`Document::own_words`]).
    #[serde(skip)]
    pub(crate) left_words: Vec<String>,
    /// The fonts of the whole film, in a window of it (see
    /// [`Document::fonts_named`]).
    #[serde(skip)]
    pub(crate) film_fonts: Option<std::sync::Arc<Vec<String>>>,
    /// What is wrong with its packs.
    #[serde(skip)]
    pub(crate) troubles: Vec<pack::Trouble>,
    /// Says that the program holds a film that uses packs.
    #[serde(skip)]
    pub(crate) in_use: Option<std::sync::Arc<pack::InUse>>,
    /// Bumped on every applied edit batch. Not serialized.
    #[serde(skip)]
    pub revision: u64,
    /// Bumped only on structural edits. Plans are keyed by this.
    #[serde(skip)]
    pub structure_revision: u64,
    /// Identity of this document instance (unique per process, not
    /// serialized). Together with `revision` it tells a renderer whether it
    /// has already seen exactly this content. Mutate documents through
    /// [`Document::apply`] so the revision tracks every change.
    #[serde(skip, default = "next_instance")]
    pub instance: u64,
    /// Keys of its nodes (or their `timing`) that the format doesn't have,
    /// found when it was read: parsing drops them without a word, so
    /// checks name them. Not content.
    #[serde(skip)]
    pub unread: Vec<UnreadKey>,
    /// Whether it was read with keys written short (`[t, v, ease]`): then
    /// [`Document::to_json`] writes its keys that way too. Not content.
    #[serde(skip)]
    pub short_keys: bool,
    /// What a `raymarch` takes, set by an export's quality level and never
    /// read from the film: at least `.0` samples a pixel, and `.1` a pixel
    /// that meets glass (0: no more than the rest). None: 16 for glass.
    #[serde(skip)]
    pub raymarch_samples: Option<(u32, u32)>,
    /// The film has motion blur, but not here: a draft goes without (see
    /// [`Document::with_blur`]). Never read from the film.
    #[serde(skip)]
    pub blur_left_out: bool,
}

/// Writes a document as it was read: without what it has from packs.
impl Serialize for Document {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let own: BTreeMap<&String, &Component> = self.own_components().collect();
        let fields = 4
            + usize::from(!self.packs.is_empty())
            + usize::from(!own.is_empty())
            + usize::from(self.cues.is_some())
            + usize::from(self.mix.is_some());
        let mut st = s.serialize_struct("Document", fields)?;
        st.serialize_field("version", &self.version)?;
        st.serialize_field("format", &self.format)?;
        st.serialize_field("output", &self.output)?;
        st.serialize_field("nodes", &self.nodes)?;
        if self.packs.is_empty() {
            st.skip_field("packs")?;
        } else {
            st.serialize_field("packs", &self.packs)?;
        }
        if own.is_empty() {
            st.skip_field("components")?;
        } else {
            st.serialize_field("components", &own)?;
        }
        match &self.cues {
            Some(c) => st.serialize_field("cues", c)?,
            None => st.skip_field("cues")?,
        }
        match &self.mix {
            Some(m) => st.serialize_field("mix", m)?,
            None => st.skip_field("mix")?,
        }
        st.end()
    }
}

thread_local! {
    /// Set while [`Document::to_json`] writes a document read with short keys.
    static SHORT_KEYS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Keys as `{"t", "v", "ease"}` objects, or while a document read with short
/// keys is written, as `[t, v]` and `[t, v, ease]` (a linear ease left out).
fn write_keys<S: serde::Serializer>(keys: &[Key], s: S) -> Result<S::Ok, S::Error> {
    if !SHORT_KEYS.with(std::cell::Cell::get) {
        return keys.serialize(s);
    }
    struct Short<'a>(&'a Key);
    impl Serialize for Short<'_> {
        fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeSeq;
            let k = self.0;
            let into = k.ease_in != Ease::Linear;
            let eased = into || k.ease != Ease::Linear;
            let mut seq = s.serialize_seq(Some(2 + usize::from(eased) + usize::from(into)))?;
            seq.serialize_element(&k.time())?;
            match k.v.as_slice() {
                [x] => seq.serialize_element(x)?,
                v => seq.serialize_element(v)?,
            }
            if eased {
                seq.serialize_element(&k.ease)?;
            }
            if into {
                seq.serialize_element(&k.ease_in)?;
            }
            seq.end()
        }
    }
    s.collect_seq(keys.iter().map(Short))
}

/// Whether a document's JSON writes any key short (`[t, v, ease, ease_in]`).
fn has_short_keys(doc: &serde_json::Value) -> bool {
    fn short(v: &serde_json::Value) -> bool {
        v.as_object().is_some_and(|p| {
            p.values().any(|x| {
                x.get("keys")
                    .and_then(|k| k.as_array())
                    .is_some_and(|k| k.iter().any(|k| k.is_array()))
            })
        })
    }
    fn params(v: &serde_json::Value) -> bool {
        let items = v.get("items").and_then(|i| i.as_array());
        v.get("params").is_some_and(short) || items.is_some_and(|i| i.iter().any(short))
    }
    let nodes = |v: &serde_json::Value| {
        v.get("nodes")
            .and_then(|n| n.as_object())
            .is_some_and(|n| n.values().any(params))
    };
    nodes(doc)
        || doc
            .get("components")
            .and_then(|c| c.as_object())
            .is_some_and(|c| c.values().any(|c| nodes(c) || params(c)))
}

/// A key of a node, or of its `timing`, that the format doesn't have.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnreadKey {
    /// The node (`component/node` inside a component).
    pub node: NodeId,
    /// The key: a node's own (`text`), or its timing's (`timing.duration`).
    pub key: String,
}

/// The keys a node has.
pub const NODE_KEYS: &[&str] = &["op", "params", "inputs", "timing", "items"];
/// The keys a node's `timing` has.
pub const TIMING_KEYS: &[&str] = &["in", "out", "offset", "speed", "loop"];

/// The keys of a node's JSON (and of its `timing`) that the format doesn't
/// have, which parsing drops.
pub fn unread_node_keys(node: &serde_json::Value, id: &str) -> Vec<UnreadKey> {
    let mut out = Vec::new();
    let Some(o) = node.as_object() else { return out };
    let mut push = |key: String| {
        out.push(UnreadKey {
            node: id.to_string(),
            key,
        })
    };
    for k in o.keys().filter(|k| !NODE_KEYS.contains(&k.as_str())) {
        push(k.clone());
    }
    if let Some(t) = o.get("timing").and_then(|t| t.as_object()) {
        for k in t.keys().filter(|k| !TIMING_KEYS.contains(&k.as_str())) {
            push(format!("timing.{k}"));
        }
    }
    out
}

/// Every unread key of a document's nodes and its components' nodes.
pub fn unread_keys(doc: &serde_json::Value) -> Vec<UnreadKey> {
    let mut out = Vec::new();
    let nodes = |v: &serde_json::Value| v.get("nodes").and_then(|n| n.as_object()).cloned().unwrap_or_default();
    for (id, n) in nodes(doc) {
        out.extend(unread_node_keys(&n, &id));
    }
    if let Some(cs) = doc.get("components").and_then(|c| c.as_object()) {
        for (name, c) in cs {
            for (id, n) in nodes(c) {
                out.extend(unread_node_keys(&n, &format!("{name}/{id}")));
            }
        }
    }
    out
}

/// Unread keys in an edit batch's JSON: the nodes it adds and the timings
/// it sets (parsing the batch drops them as it does a document's).
pub fn unread_in_edits(edits: &serde_json::Value) -> Vec<UnreadKey> {
    let mut out = Vec::new();
    for e in edits.as_array().into_iter().flatten() {
        let id = |k: &str| e.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        if let Some(n) = e.get("node").filter(|n| n.is_object()) {
            out.extend(unread_node_keys(n, &id("id")));
        }
        if let Some(t) = e.get("timing").filter(|t| t.is_object()) {
            out.extend(unread_node_keys(&serde_json::json!({ "timing": t }), &id("node")));
        }
    }
    out
}

/// Content equality: version, format, output, nodes, packs and its own
/// components. Revisions and instance identity are bookkeeping and do not
/// take part.
impl PartialEq for Document {
    fn eq(&self, o: &Self) -> bool {
        self.version == o.version
            && self.format == o.format
            && self.output == o.output
            && self.nodes == o.nodes
            && self.packs == o.packs
            && self.own_components().eq(o.own_components())
            && self.cues == o.cues
            && self.mix == o.mix
    }
}

fn next_instance() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Why a param can't be `value`.
fn no_value(param: &str, value: &str) -> String {
    match param {
        "do" => rig::NOT_A_PARAM.into(),
        _ => format!(
            "{value} is not a param value (a number, vector, color or other text, bool, keys, expr, wiggle, oscillate or audio)"
        ),
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DocumentError {
    #[error("parse error: {0}")]
    Parse(#[from] serde_json::Error),
    /// A parse error, with where in the document it is (a one-line document's
    /// column says little).
    #[error("parse error in {at}: {error}")]
    ParseAt {
        node: NodeId,
        at: String,
        error: serde_json::Error,
    },
    #[error("output node `{0}` does not exist")]
    MissingOutput(NodeId),
    #[error("node `{node}` input `{port}` references missing node `{target}`")]
    MissingInput { node: NodeId, port: String, target: NodeId },
    /// A node that reads a list of holds (`snap`, `touch`), which is no
    /// picture: `at` is "node `id`", or "component `c` node `id`".
    #[error(
        "{at} reads `{list}` ({port}), but `{list}` is a `{op}` list, which draws nothing: no node may read it. Take it out of {at}'s inputs; a `{op}` list works where it is, read by nothing"
    )]
    ReadsList {
        at: String,
        port: String,
        list: NodeId,
        op: String,
    },
    /// Nodes that read one another in a ring, in that order.
    #[error("cycle: {}", ring(.0))]
    Cycle(Vec<NodeId>),
    #[error("component: {0}")]
    Component(String),
    /// A param value that is none of the param forms, located.
    #[error("{at} param `{param}`: {}", no_value(.param, .value))]
    BadParam { at: String, param: String, value: String },
    /// A param's keys parse but for one key, located.
    #[error("{at} param `{param}`: key {key} of its `keys`: {why}")]
    BadKey {
        at: String,
        param: String,
        key: usize,
        why: String,
    },
}

impl DocumentError {
    /// The node the problem is at, when it is at one.
    pub fn node(&self) -> Option<&str> {
        match self {
            DocumentError::ParseAt { node, .. } => Some(node.as_str()).filter(|n| !n.is_empty()),
            DocumentError::MissingInput { node, .. } => Some(node),
            DocumentError::Cycle(nodes) => nodes.first().map(String::as_str),
            DocumentError::BadParam { at, .. } => at.split('`').nth_back(1),
            DocumentError::ReadsList { at, .. } => at.split('`').nth_back(1),
            _ => None,
        }
    }
}

/// `a` reads `b` reads `a`.
fn ring(nodes: &[NodeId]) -> String {
    nodes
        .iter()
        .chain(nodes.first())
        .map(|n| format!("`{n}`"))
        .collect::<Vec<_>>()
        .join(" reads ")
}

/// A parse error with the node and key it is at.
fn located(s: &str, error: serde_json::Error) -> DocumentError {
    let keys = keys_at(s, error.line(), error.column());
    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
    let (component, rest) = match keys[..] {
        ["components", name, ref rest @ ..] => (format!("component `{name}` "), rest),
        _ => (String::new(), &keys[..]),
    };
    let (node, at) = match *rest {
        ["nodes", id, "params", param, ..] => (id, format!("{component}node `{id}` param `{param}`")),
        ["nodes", id] => (id, format!("{component}node `{id}`")),
        ["nodes", id, ref keys @ ..] => (id, format!("{component}node `{id}` `{}`", keys.join("."))),
        [] if component.is_empty() => return DocumentError::Parse(error),
        [] => ("", component.trim_end().to_string()),
        ref keys => ("", format!("{component}`{}`", keys.join("."))),
    };
    DocumentError::ParseAt {
        node: node.to_string(),
        at,
        error,
    }
}

/// The keys (and list positions) of the value at a line and column of JSON
/// text, outermost first. The text may be broken there.
fn keys_at(s: &str, line: usize, column: usize) -> Vec<String> {
    enum In {
        Object { key: Option<String> },
        List { at: usize },
    }
    let start: usize = s.split_inclusive('\n').take(line.saturating_sub(1)).map(str::len).sum();
    let end = (start + column).min(s.len());
    let mut stack: Vec<In> = Vec::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        if i >= end {
            break;
        }
        match c {
            '{' => stack.push(In::Object { key: None }),
            '[' => stack.push(In::List { at: 0 }),
            '}' | ']' => {
                stack.pop();
            }
            ',' => match stack.last_mut() {
                Some(In::Object { key }) => *key = None,
                Some(In::List { at }) => *at += 1,
                None => {}
            },
            '"' => {
                let from = i + 1;
                let mut to = s.len();
                let mut escaped = false;
                for (j, c) in chars.by_ref() {
                    match c {
                        _ if escaped => escaped = false,
                        '\\' => escaped = true,
                        '"' => {
                            to = j;
                            break;
                        }
                        _ => {}
                    }
                }
                // The first string of an entry is its key.
                if let Some(In::Object { key: key @ None }) = stack.last_mut() {
                    *key = Some(s[from..to].to_string());
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for f in stack {
        match f {
            In::Object { key: Some(k) } => out.push(k),
            In::Object { key: None } => break,
            In::List { at } => out.push(at.to_string()),
        }
    }
    out
}

impl Document {
    pub fn from_json(s: &str) -> Result<Self, DocumentError> {
        let mut doc: Document = match serde_json::from_str(s) {
            Ok(d) => d,
            // serde's message for a bad param names neither the node nor the
            // param (and a one-line document's column says little): find it.
            Err(e) => return Err(locate_bad_param(s).unwrap_or_else(|| located(s, e))),
        };
        doc.validate()?;
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
            doc.unread = unread_keys(&v);
            doc.short_keys = has_short_keys(&v);
        }
        Ok(doc)
    }

    /// The document as pretty JSON. Keys come out as they were read: as
    /// `[t, v, ease]` if the document wrote any that way, else as objects.
    pub fn to_json(&self) -> String {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                SHORT_KEYS.with(|s| s.set(self.0));
            }
        }
        let _reset = Reset(SHORT_KEYS.with(|s| s.replace(self.short_keys)));
        serde_json::to_string_pretty(self).expect("document serializes")
    }

    /// A document of one graph's nodes (a component's, say), without
    /// components or bookkeeping.
    pub fn of_graph(version: u32, format: Format, output: NodeId, nodes: impl Into<Nodes>) -> Self {
        Document {
            version,
            format,
            output,
            nodes: nodes.into(),
            packs: BTreeMap::new(),
            components: BTreeMap::new(),
            cues: None,
            mix: None,
            store: None,
            borrowed: BTreeSet::new(),
            left_words: Vec::new(),
            film_fonts: None,
            troubles: Vec::new(),
            in_use: None,
            revision: 0,
            structure_revision: 0,
            instance: 0,
            unread: Vec::new(),
            short_keys: false,
            raymarch_samples: None,
            blur_left_out: false,
        }
    }

    /// It with these nodes and components in place of its own.
    pub(crate) fn with_graph(&self, nodes: Nodes, components: BTreeMap<String, Component>) -> Document {
        let kept = |n: &&String| components.contains_key(*n);
        Document {
            version: self.version,
            format: self.format,
            output: self.output.clone(),
            packs: self.packs.clone(),
            cues: self.cues.clone(),
            mix: self.mix.clone(),
            store: self.store.clone(),
            borrowed: self.borrowed.iter().filter(kept).cloned().collect(),
            left_words: self.left_words.clone(),
            film_fonts: self.film_fonts.clone(),
            troubles: self.troubles.clone(),
            in_use: self.in_use.clone(),
            revision: self.revision,
            structure_revision: self.structure_revision,
            instance: self.instance,
            unread: self.unread.clone(),
            short_keys: self.short_keys,
            raymarch_samples: self.raymarch_samples,
            blur_left_out: self.blur_left_out,
            nodes,
            components,
        }
    }

    /// Whether any of its times is a word cue.
    pub fn uses_cues(&self) -> bool {
        let any = |nodes: &BTreeMap<NodeId, Node>| nodes.values().any(Node::uses_cues);
        any(&self.nodes) || self.components.values().any(|c| any(&c.nodes))
    }

    /// Reads the words its cues look in (a file under `base`), unless they
    /// were read before.
    pub fn load_cues(&mut self, base: &std::path::Path) -> Result<(), String> {
        match &mut self.cues {
            Some(c) if c.words.is_none() => c.load(base),
            _ => Ok(()),
        }
    }

    /// Whether its cues look in a file that was not read yet.
    pub fn cues_unread(&self) -> bool {
        self.cues.as_ref().is_some_and(|c| c.src.is_some() && c.words.is_none())
    }

    /// A copy that renderers treat as a document of its own. A plain clone
    /// keeps the instance, so two clones edited the same number of times
    /// would look to a renderer like content it has already seen: make
    /// variants of one document (a video per row) with this.
    pub fn fork(&self) -> Document {
        let mut d = self.clone();
        d.instance = next_instance();
        d
    }

    /// A copy of its own ([`Document::fork`]) with the motion blur an export's
    /// quality level gives it.
    pub fn with_blur(&self, mb: Option<MotionBlur>) -> Document {
        let mut d = self.fork();
        d.blur_left_out |= mb.is_none() && self.format.motion_blur.is_some_and(|m| m.samples > 1);
        d.format.motion_blur = mb;
        d
    }
}

/// The first param in a document's text (its nodes', or its components')
/// that does not parse as a [`Param`].
/// Keys given twice in one object of a JSON document, as paths
/// (`nodes.title.params.position`). Parsing keeps the last of them without
/// a word, so a param written twice loses its first value.
pub fn duplicate_keys(json: &str) -> Vec<String> {
    use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
    use std::cell::RefCell;
    struct Walk<'a> {
        path: String,
        found: &'a RefCell<Vec<String>>,
    }
    impl<'de> DeserializeSeed<'de> for Walk<'_> {
        type Value = ();
        fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
            d.deserialize_any(self)
        }
    }
    impl<'de> Visitor<'de> for Walk<'_> {
        type Value = ();
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("JSON")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<(), A::Error> {
            let mut seen = std::collections::HashSet::new();
            while let Some(k) = m.next_key::<String>()? {
                let path = if self.path.is_empty() {
                    k.clone()
                } else {
                    format!("{}.{k}", self.path)
                };
                if !seen.insert(k) {
                    self.found.borrow_mut().push(path.clone());
                }
                m.next_value_seed(Walk {
                    path,
                    found: self.found,
                })?;
            }
            Ok(())
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut s: A) -> Result<(), A::Error> {
            let mut i = 0;
            while s
                .next_element_seed(Walk {
                    path: format!("{}[{i}]", self.path),
                    found: self.found,
                })?
                .is_some()
            {
                i += 1;
            }
            Ok(())
        }
        fn visit_bool<E>(self, _: bool) -> Result<(), E> {
            Ok(())
        }
        fn visit_i64<E>(self, _: i64) -> Result<(), E> {
            Ok(())
        }
        fn visit_u64<E>(self, _: u64) -> Result<(), E> {
            Ok(())
        }
        fn visit_f64<E>(self, _: f64) -> Result<(), E> {
            Ok(())
        }
        fn visit_str<E>(self, _: &str) -> Result<(), E> {
            Ok(())
        }
        fn visit_unit<E>(self) -> Result<(), E> {
            Ok(())
        }
    }
    let found = RefCell::new(Vec::new());
    let mut de = serde_json::Deserializer::from_str(json);
    let _ = Walk {
        path: String::new(),
        found: &found,
    }
    .deserialize(&mut de);
    found.into_inner()
}

fn locate_bad_param(s: &str) -> Option<DocumentError> {
    let v: serde_json::Value = serde_json::from_str(s).ok()?;
    let bad = |at: String, nodes: &serde_json::Value| -> Option<DocumentError> {
        for (id, node) in nodes.as_object()? {
            for (k, p) in node
                .get("params")
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flatten()
            {
                if serde_json::from_value::<Param>(p.clone()).is_err() {
                    // One key wrong in otherwise good keys: say which and why.
                    let keys = p.get("keys").and_then(serde_json::Value::as_array);
                    for (i, key) in keys.into_iter().flatten().enumerate() {
                        let why = match key.as_array() {
                            Some(a) if !(2..=3).contains(&a.len()) => {
                                Some(format!("{key} has {} items; a key is [t, v] or [t, v, ease]", a.len()))
                            }
                            _ => serde_json::from_value::<Key>(key.clone()).err().map(|e| e.to_string()),
                        };
                        if let Some(why) = why {
                            return Some(DocumentError::BadKey {
                                at: format!("{at}node `{id}`"),
                                param: k.clone(),
                                key: i + 1,
                                why,
                            });
                        }
                    }
                    let mut value = p.to_string();
                    if value.len() > 120 {
                        value = format!("{}...", &value[..value.floor_char_boundary(117)]);
                    }
                    return Some(DocumentError::BadParam {
                        at: format!("{at}node `{id}`"),
                        param: k.clone(),
                        value,
                    });
                }
            }
        }
        None
    };
    if let Some(e) = v.get("nodes").and_then(|n| bad(String::new(), n)) {
        return Some(e);
    }
    for (name, c) in v
        .get("components")
        .and_then(serde_json::Value::as_object)
        .into_iter()
        .flatten()
    {
        if let Some(e) = c.get("nodes").and_then(|n| bad(format!("component `{name}` "), n)) {
            return Some(e);
        }
    }
    None
}

impl Document {
    pub fn validate(&self) -> Result<(), DocumentError> {
        if !self.nodes.contains_key(&self.output) {
            return Err(DocumentError::MissingOutput(self.output.clone()));
        }
        for (id, node) in &self.nodes {
            for (port, target) in &node.inputs {
                if !self.nodes.contains_key(target) {
                    return Err(DocumentError::MissingInput {
                        node: id.clone(),
                        port: port.clone(),
                        target: target.clone(),
                    });
                }
            }
            for (i, item) in node.items.iter().enumerate() {
                if let Some((key, target)) = item.sources().find(|(_, s)| !self.nodes.contains_key(*s)) {
                    return Err(DocumentError::MissingInput {
                        node: id.clone(),
                        port: format!("items#{}.{key}", item.name(i)),
                        target: target.clone(),
                    });
                }
            }
        }
        lists_read(&self.nodes, "")?;
        for (name, c) in &self.components {
            lists_read(&c.nodes, &format!("component `{name}` "))?;
        }
        self.reachable_topo_order().map(|_| ())
    }

    /// Nodes reachable from the output, dependencies first. Unreachable nodes
    /// are omitted: this is dead-node elimination.
    pub fn reachable_topo_order(&self) -> Result<Vec<NodeId>, DocumentError> {
        // The walk's path to the node at hand is its entries still open.
        fn cycle(stack: &[(&str, bool)], back: &str) -> DocumentError {
            let path = stack.iter().filter(|(_, open)| *open).map(|(id, _)| *id);
            DocumentError::Cycle(path.skip_while(|id| *id != back).map(String::from).collect())
        }
        #[derive(Clone, Copy, PartialEq)]
        enum Mark {
            Visiting,
            Done,
        }
        let mut marks: BTreeMap<&str, Mark> = BTreeMap::new();
        let mut order = Vec::new();
        // Iterative DFS so deep graphs cannot overflow the stack.
        let mut stack: Vec<(&str, bool)> = vec![(self.output.as_str(), false)];
        while let Some((id, expanded)) = stack.pop() {
            if expanded {
                marks.insert(id, Mark::Done);
                order.push(id.to_string());
                continue;
            }
            match marks.get(id) {
                Some(Mark::Done) => continue,
                Some(Mark::Visiting) => return Err(cycle(&stack, id)),
                None => {}
            }
            marks.insert(id, Mark::Visiting);
            stack.push((id, true));
            let Some(node) = self.nodes.get(id) else {
                return Err(DocumentError::MissingOutput(id.to_string()));
            };
            for target in node.sources() {
                match marks.get(target.as_str()) {
                    Some(Mark::Done) => {}
                    Some(Mark::Visiting) => return Err(cycle(&stack, target)),
                    None => stack.push((target.as_str(), false)),
                }
            }
        }
        Ok(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three ways to read a value give the same numbers, bit for bit.
    #[test]
    fn values_read_the_same_every_way() {
        let many: Vec<String> = (0..20).map(|i| format!("{i}.5")).collect();
        let params = [
            "3.25".to_string(),
            "[1, -2, 3.5]".into(),
            "[]".into(),
            format!("[{}]", many.join(",")),
            r#""words""#.into(),
            "true".into(),
            r#"{"keys": [[0, 1], [1, 5], [2, -3]]}"#.into(),
            r#"{"keys": [[0, [1, 2]], [1, [5, 6, 7]], [2, [0, -1]]], "interp": "smooth"}"#.into(),
            r#"{"keys": [[0, 1], [1, 100]], "space": "log", "repeat": "mirror"}"#.into(),
            r#"{"keys": [[0.5, [4, 5]]]}"#.into(),
            r#"{"wiggle": {"frequency": 2, "amplitude": [3, 4], "seed": 7}}"#.into(),
            r#"{"oscillate": {"frequency": 0.5, "amplitude": 12}}"#.into(),
            r#"{"expr": "1 + wiggle(3, 2, 4) * sin(t)"}"#.into(),
            r#"{"expr": ["t * 2", "min(t, 1, 0.5)", "sin("]}"#.into(),
        ];
        let mut read = 0;
        for text in params {
            let Ok(p) = serde_json::from_str::<Param>(&text) else {
                continue;
            };
            read += 1;
            for t in [-1.0, 0.0, 0.3, 0.5, 1.0, 1.7, 2.0, 2.6, 41.234] {
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let all = p.eval(t);
                assert_eq!(
                    p.eval_vals(t).as_deref().map(bits),
                    all.as_deref().map(bits),
                    "{text} at {t}"
                );
                for room in [0, 1, 2, 3, 8, 32] {
                    let mut out = vec![7.0; room];
                    let n = p.eval_to(t, &mut out);
                    assert_eq!(n, all.as_ref().map(|v| v.len()), "{text} at {t}");
                    // (What it has no value for stays as it was.)
                    let mut want = vec![7.0; room];
                    for (w, v) in want.iter_mut().zip(all.iter().flatten()) {
                        *w = *v;
                    }
                    assert_eq!(bits(&out), bits(&want), "{text} at {t}");
                }
            }
        }
        assert!(read >= 12, "only {read} of the params load");
    }

    #[test]
    fn a_bad_key_is_named() {
        let doc = |keys: &str| {
            Document::from_json(&format!(
                r#"{{"version": 1, "format": {{"width": 8, "height": 8, "fps": 30, "duration": 1}}, "output": "s",
                "nodes": {{"s": {{"op": "shape", "params": {{"center": {{"keys": {keys}}}}}}}}}}}"#
            ))
            .unwrap_err()
            .to_string()
        };
        let e = doc(r#"[[0, [1, 2]], [1, [3, 4], "ease_in_out"]]"#);
        assert!(
            e.contains("key 2 of its `keys`") && e.contains("unknown ease `ease_in_out`"),
            "{e}"
        );
        let e = doc(r#"[{"t": 0, "v": [1, 2], "ease": "ease_in_out"}]"#);
        assert!(e.contains("key 1 of its `keys`") && e.contains("unknown ease"), "{e}");
        let e = doc(r#"[[0, [1, 2]], [1, [3, 4], "out_cubic", 9]]"#);
        assert!(
            e.contains("key 2") && e.contains("a key is [t, v] or [t, v, ease]"),
            "{e}"
        );
    }

    #[test]
    fn short_keys_and_layer_lists_read_as_the_long_forms() {
        let head = r#"{"version": 1, "format": {"width": 8, "height": 8, "fps": 30, "duration": 1}, "output": "o", "nodes": {"#;
        let short = Document::from_json(&format!(
            r##"{head}"a": {{"op": "solid", "params": {{"color": {{"keys": [[0, "#000000"], [1, "#ffffff", "out_cubic"]]}}}}}},
              "b": {{"op": "shape", "params": {{"center": {{"keys": [[0, [1, 2], {{"bezier": [0.2, 0, 0, 1]}}], [0.5, [3, 4]]], "repeat": "cycle"}}}}}},
              "o": {{"op": "over", "inputs": ["a", "b"]}}}}}}"##
        ))
        .unwrap();
        let long = Document::from_json(&format!(
            r##"{head}"a": {{"op": "solid", "params": {{"color": {{"keys": [{{"t": 0, "v": "#000000"}}, {{"t": 1, "v": "#ffffff", "ease": "out_cubic"}}]}}}}}},
              "b": {{"op": "shape", "params": {{"center": {{"keys": [{{"t": 0, "v": [1, 2], "ease": {{"bezier": [0.2, 0, 0, 1]}}}}, {{"t": 0.5, "v": [3, 4]}}], "repeat": "cycle"}}}}}},
              "o": {{"op": "over", "inputs": {{"in0": "a", "in1": "b"}}}}}}}}"##
        ))
        .unwrap();
        assert_eq!(short, long);
        assert_eq!(short.nodes["o"].layers().unwrap(), ["a", "b"]);
        // Layers write back as the list; every other node's inputs as a map.
        let json: serde_json::Value = serde_json::from_str(&long.to_json()).unwrap();
        assert_eq!(json["nodes"]["o"]["inputs"], serde_json::json!(["a", "b"]));
        // Keys come back in the form they were read in.
        let keys = |d: &Document| -> serde_json::Value {
            serde_json::from_str::<serde_json::Value>(&d.to_json()).unwrap()["nodes"]["b"]["params"]["center"]["keys"]
                .clone()
        };
        assert_eq!(
            keys(&short),
            serde_json::json!([[0.0, [1.0, 2.0], {"bezier": [0.2, 0.0, 0.0, 1.0]}], [0.5, [3.0, 4.0]]])
        );
        assert_eq!(
            keys(&long)[1],
            serde_json::json!({"t": 0.5, "v": [3.0, 4.0], "ease": "linear"})
        );
        assert_eq!(Document::from_json(&short.to_json()).unwrap(), short);
        let scalar = serde_json::from_str::<serde_json::Value>(&short.to_json()).unwrap()["nodes"]["a"]["params"]["color"]["keys"][1].clone();
        assert_eq!(scalar, serde_json::json!([1.0, [1.0, 1.0, 1.0, 1.0], "out_cubic"]));
        let pair = r#"{"op": "over", "inputs": {"fg": "a", "bg": "b"}}"#;
        let node: Node = serde_json::from_str(pair).unwrap();
        assert!(node.layers().is_none());
        assert_eq!(
            serde_json::to_value(&node).unwrap(),
            serde_json::from_str::<serde_json::Value>(pair).unwrap()
        );
        // A stack's numbered ports stay a map, as an over with a gap does.
        let stack: Node = serde_json::from_str(r#"{"op": "stack", "inputs": ["a", "b"]}"#).unwrap();
        assert_eq!(
            serde_json::to_value(&stack).unwrap()["inputs"],
            serde_json::json!({"in0": "a", "in1": "b"})
        );
        let gap: Node = serde_json::from_str(r#"{"op": "over", "inputs": {"in0": "a", "in2": "b"}}"#).unwrap();
        assert_eq!(gap.layers().unwrap(), ["a", "b"]);
        assert_eq!(
            serde_json::to_value(&gap).unwrap()["inputs"],
            serde_json::json!({"in0": "a", "in2": "b"})
        );
        assert!(
            serde_json::from_str::<Node>(r#"{"op": "over", "inputs": {"in01": "a"}}"#)
                .unwrap()
                .layers()
                .is_none()
        );
        let bad = serde_json::from_str::<Node>(r#"{"op": "over", "inputs": "a"}"#)
            .unwrap_err()
            .to_string();
        assert!(bad.contains("a list of node ids"), "{bad}");
    }

    /// Keys parsing drops are kept by name: a node's own (`text` beside
    /// `params`) and its timing's (`duration`), in components too, and in
    /// the nodes and timings an edit batch carries.
    #[test]
    fn keys_the_format_lacks_are_named() {
        let doc = Document::from_json(
            r#"{"version": 1, "format": {"width": 8, "height": 8, "fps": 30, "duration": 1}, "output": "a",
            "nodes": {"a": {"op": "solid", "text": "hi", "timing": {"in": 0.5, "duration": 2}}},
            "components": {"card": {"output": "x", "nodes": {"x": {"op": "solid", "timing": {"start": 1}}}}}}"#,
        )
        .unwrap();
        let keys: Vec<(&str, &str)> = doc.unread.iter().map(|u| (u.node.as_str(), u.key.as_str())).collect();
        assert_eq!(
            keys,
            [("a", "text"), ("a", "timing.duration"), ("card/x", "timing.start")]
        );
        assert_eq!(
            doc.nodes["a"].timing.and_then(|t| t.in_point),
            Some(0.5),
            "the rest still reads"
        );
        let edits = serde_json::json!([
            {"edit": "add_layer", "id": "w", "node": {"op": "solid", "timing": {"duration": 1}}},
            {"edit": "set_timing", "node": "a", "timing": {"in": 1, "length": 2}},
            {"edit": "set_param", "node": "a", "param": "color", "value": "#fff"}
        ]);
        let found: Vec<(String, String)> = unread_in_edits(&edits).into_iter().map(|u| (u.node, u.key)).collect();
        assert_eq!(
            found,
            [
                ("w".into(), "timing.duration".into()),
                ("a".into(), "timing.length".into())
            ]
        );
    }

    #[test]
    fn keys_given_twice_are_found() {
        let doc = r#"{"version": 1, "nodes": {"title": {"op": "text", "params": {"position": [1, 2], "text": "a",
            "position": [3, 4]}}, "list": {"op": "path", "params": {"points": [{"x": 1, "x": 2}]}}}}"#;
        assert_eq!(
            duplicate_keys(doc),
            ["nodes.title.params.position", "nodes.list.params.points[0].x"]
        );
        assert!(duplicate_keys(r#"{"a": {"b": 1}, "c": {"b": 2}}"#).is_empty());
        assert!(duplicate_keys("not json").is_empty());
    }

    #[test]
    fn a_bad_param_is_located() {
        let e = Document::from_json(
            r#"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"a",
            "nodes":{"a":{"op":"shape","params":{"scale":{"keys":[{"t":0,"v":[[1,1]]}]}}}}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("node `a` param `scale`"), "{e}");
    }

    fn doc() -> Document {
        Document::from_json(
            r#"{
            "version": 1,
            "format": {"width": 64, "height": 64, "fps": 30, "duration": 1},
            "output": "comp",
            "nodes": {
                "bg": {"op": "solid", "params": {"color": [0,0,0,1]}},
                "unused": {"op": "solid"},
                "dot": {"op": "shape", "params": {"x": {"keys": [{"t":0,"v":[0]},{"t":1,"v":[10]}]}}},
                "comp": {"op": "over", "inputs": {"fg": "dot", "bg": "bg"}}
            }}"#,
        )
        .unwrap()
    }

    #[test]
    fn dead_nodes_are_not_planned() {
        let order = doc().reachable_topo_order().unwrap();
        assert!(!order.contains(&"unused".to_string()));
        assert_eq!(order.last().unwrap(), "comp");
    }

    /// A `snap` or `touch` list draws nothing and is taken out before a film
    /// is laid out: a node that reads one is refused when the document is
    /// read, naming itself and the list (it was "output node `hold` does not
    /// exist", at no node). A list read by nothing is as before.
    #[test]
    fn a_node_that_reads_a_list_of_holds_is_named() {
        let film = |out: &str, more: &str| {
            format!(
                r##"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"out","nodes":{{
                "man":{{"op":"solid"}},"cup":{{"op":"solid"}},
                "hold":{{"op":"snap","items":[{{"what":"cup","to":"man"}}]}},
                "meet":{{"op":"touch","items":[{{"what":"cup","to":"man"}}]}},
                "out":{out}}}{more}}}"##
            )
        };
        let refused = |out: &str, more: &str| match Document::from_json(&film(out, more)) {
            Err(e @ DocumentError::ReadsList { .. }) => e,
            other => panic!("{out}: {other:?}"),
        };
        let e = refused(r#"{"op":"over","inputs":["man","cup","hold"]}"#, "");
        assert_eq!(e.node(), Some("out"));
        let said = e.to_string();
        assert!(
            said.starts_with("node `out` reads `hold` (layer 3 of its `inputs`)"),
            "{said}"
        );
        assert!(said.contains("a `snap` list, which draws nothing"), "{said}");
        let e = refused(r#"{"op":"over","inputs":{"fg":"meet","bg":"man"}}"#, "");
        assert!(
            e.to_string().contains("reads `meet` (input `fg`)") && e.to_string().contains("`touch` list"),
            "{e}"
        );
        let e = refused(r#"{"op":"scene2d","items":[{"id":"near","source":"hold"}]}"#, "");
        assert!(e.to_string().contains("(`source` of its item `near`)"), "{e}");
        // Inside a component, too.
        let e = refused(
            r#"{"op":"solid"}"#,
            r#","components":{"lamp":{"output":"o","nodes":{"a":{"op":"solid"},"h":{"op":"snap","items":[]},"o":{"op":"over","inputs":["a","h"]}}}}"#,
        );
        assert_eq!(e.node(), Some("o"));
        assert!(e.to_string().starts_with("component `lamp` node `o` reads `h`"), "{e}");
        // Read by nothing, as lists are meant to be: fine.
        Document::from_json(&film(r#"{"op":"over","inputs":["man","cup"]}"#, "")).unwrap();
    }

    /// A node in a component that reads a node the component doesn't have is
    /// a missing input, named, not a missing output.
    #[test]
    fn a_missing_input_in_a_component_is_named() {
        let d = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"out","nodes":{
            "out":{"op":"lamp"}},"components":{"lamp":{"output":"o","nodes":{"o":{"op":"over","inputs":{"fg":"nope","bg":"nope"}}}}}}"##,
        )
        .unwrap();
        let e = d.flatten().map(|_| ()).unwrap_err();
        assert!(
            matches!(&e, DocumentError::MissingInput { node, target, .. } if node == "out/o" && target == "out/nope"),
            "{e:?}"
        );
        assert_eq!(e.node(), Some("out/o"));
    }

    #[test]
    fn cycles_are_rejected() {
        let mut d = doc();
        d.nodes.get_mut("bg").unwrap().inputs.insert("x".into(), "comp".into());
        assert!(matches!(d.validate(), Err(DocumentError::Cycle(_))));
    }

    #[test]
    fn a_cycle_names_every_node_in_it() {
        let e = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"out","nodes":{
            "bg":{"op":"solid"},
            "out":{"op":"over","inputs":{"fg":"a","bg":"bg"}},
            "a":{"op":"blur","inputs":{"source":"b"}},
            "b":{"op":"over","inputs":{"fg":"c","bg":"bg"}},
            "c":{"op":"opacity","inputs":{"source":"a"}}}}"##,
        )
        .unwrap_err();
        assert_eq!(e.to_string(), "cycle: `a` reads `b` reads `c` reads `a`");
        assert_eq!(e.node(), Some("a"));
    }

    /// One long line says little by its column: the node and key are named.
    #[test]
    fn a_parse_error_names_where_it_is() {
        let doc = |nodes: &str| {
            format!(
                r##"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"a","nodes":{{"a":{{"op":"solid"}},{nodes}}}}}"##
            )
        };
        let at = |text: &str| {
            let e = Document::from_json(text).unwrap_err();
            (e.node().unwrap_or("").to_string(), e.to_string())
        };
        // Broken JSON (a missing comma, deep in a list), a wrong type, a
        // missing field, and a bad value.
        let (node, m) = at(&doc(
            r##""b":{"op":"text","params":{"text":"it \"is\" {here]","position":[1 2]}}"##,
        ));
        assert!(node == "b" && m.contains("node `b` param `position`"), "{m}");
        let (node, m) = at(&doc(r##""b":{"op":"solid","timing":{"in":"soon"}}"##));
        assert!(node == "b" && m.contains("node `b` `timing.in`"), "{m}");
        let (node, m) = at(&doc(r##""b":{"params":{}}"##));
        assert!(node == "b" && m.contains("missing field `op`"), "{m}");
        let (node, m) = at(&doc(r##""b":{"op":"solid","params":{"color":{"key":1}}}"##));
        assert!(node == "b" && m.contains("param `color`"), "{m}");
        let (node, m) = at(&doc("").replace(r##""fps":30"##, r##""fps":"fast""##));
        assert!(node.is_empty() && m.contains("`format.fps`"), "{m}");
        // Over several lines, the same.
        let (node, m) = at(&doc("\n\n\"b\": {\n\"op\": 5\n}"));
        assert!(node == "b" && m.contains("`op`"), "{m}");
    }

    #[test]
    fn animated_params_sample() {
        let d = doc();
        let p = &d.nodes["dot"].params["x"];
        assert_eq!(p.eval(0.5).unwrap(), vec![5.0]);
        assert!(d.nodes["dot"].is_animated());
    }
}
