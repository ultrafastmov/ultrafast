//! Components (precomps) and flattening.
//!
//! A component is a reusable sub-graph with exposed params and image
//! inputs. A node whose `op` names a component is an *instance*. Before
//! planning, instances are expanded into the parent graph with ids prefixed
//! by the instance path (`intro/title`), so fusion works across component
//! boundaries and nothing is rendered twice.
//!
//! Inside a component, a param written as the string `"$name"` takes the
//! instance's value for `name` (or the component's default), an expression
//! reads it as `$name`, and an input written as `"$port"` connects to
//! whatever the instance's `port` input is wired to. The instance's `timing`
//! applies to every node inside it.

use crate::cues::{CueProblem, Cues, on_clock};
use crate::snap::{may_name, scoped, unscoped};
use crate::timing::Timing;
use crate::{Document, DocumentError, Node, NodeId, Nodes, Param, Point, outside};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Component {
    pub nodes: Nodes,
    pub output: NodeId,
    /// Exposed params and their defaults.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Param>,
    /// Image input port names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<String>,
    /// Those of its inputs an instance can do without: nothing is there then
    /// (the people of a place).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub optional: Vec<String>,
    /// Named sets of its params (`night`): the instance's `preset` names
    /// one, or several, the later ones over the earlier.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub presets: BTreeMap<String, BTreeMap<String, Param>>,
    /// The node that takes the params the component itself has none of (a
    /// figure's rig).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest: Option<NodeId>,
    /// Named points of what it draws, for what is attached to it.
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        serialize_with = "crate::points::write"
    )]
    pub points: BTreeMap<String, Point>,
    /// How large what it draws is there, px across, by the name of a point (a
    /// head's skull; whose head a hat was drawn for): two things that meet at
    /// points which both say so are made to fit.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sizes: BTreeMap<String, f64>,
    /// How a hand has it by its `grip`, in a word (`cup`, `pen`): a figure
    /// that takes it has its setting `cup_near` (of its near hand) at 1 for
    /// as long. A finer word may follow after a dot: `cup.mug` is had as any
    /// cup is, by a figure whose `mug_near` is 1 as well.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<String>,
    /// Where it draws, around its own (0, 0): left, top, right, bottom px. Who
    /// goes to it stops beside that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<[f64; 4]>,
}

/// A document with every component instance expanded.
#[derive(Debug, Clone)]
pub struct Flat {
    pub doc: Document,
    /// Timing chain (outermost first) of every node that has one.
    pub chains: HashMap<NodeId, Vec<Timing>>,
    /// Cues that could not be read, or may not mean what they say, by node.
    pub cue_problems: Vec<(NodeId, CueProblem)>,
    /// Nodes that are parts of packs which aren't there, and why; nothing is
    /// in their place.
    pub missing: Vec<(NodeId, String)>,
    pub keeps: Keeps,
}

/// What computed numbers of a film laid out are worked out from, there for as long
/// as that is. (A thing in a hand and the hand ask each other where they are: did
/// they have each other, neither would ever be freed.)
#[derive(Clone, Default)]
pub struct Keeps(Vec<Arc<dyn Any + Send + Sync>>);

impl Keeps {
    pub fn add(&mut self, what: Arc<dyn Any + Send + Sync>) {
        self.0.push(what);
    }
}

impl std::fmt::Debug for Keeps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Keeps({})", self.0.len())
    }
}

/// The most nodes a document may stand for: components that hold one another
/// many times over must not fill the memory.
const MAX_NODES: usize = if cfg!(test) { 20_000 } else { 1_000_000 };

/// What a document is laid out for.
#[derive(Clone, Copy, PartialEq)]
enum For {
    Drawing,
    /// See [`Document::flatten_unplaced`].
    Reading,
    /// See [`Document::flatten_sounds_in`].
    Hearing,
}

impl Document {
    /// Whether rendering needs [`Document::flatten`] (components or timing).
    pub fn needs_flatten(&self) -> bool {
        // Audio drivers are baked into keyframes on the flattened copy, an
        // `over`'s layers become a chain of two-input `over`s there, a part
        // of a pack that isn't there is said, and keys written out of time
        // order are put in it.
        let unordered = |p: &BTreeMap<String, Param>| p.values().any(|p| p.key_out_of_order().is_some());
        !self.components.is_empty()
            || self.uses_shots()
            || self.nodes.values().any(|n| {
                n.timing.is_some()
                    || n.params.values().any(|p| !p.sounds().is_empty())
                    || n.layers().is_some()
                    || n.uses_cues()
                    || crate::pack::split(&n.op).is_some()
                    || unordered(&n.params)
                    || n.items.iter().any(|i| unordered(&i.params))
            })
    }

    pub fn flatten(&self) -> Result<Flat, DocumentError> {
        self.flattened(For::Drawing)
    }

    /// [`Document::flatten`], for what reads the files and sounds of a
    /// document before anybody has laid it out. Where a place is that a
    /// component is given by its name (`"to": "cup.handle"`) isn't known then:
    /// a formula that reads it keeps the name, which has no value. Files,
    /// sounds and when they play are what they will be.
    pub fn flatten_unplaced(&self) -> Result<Flat, DocumentError> {
        self.flattened(For::Reading)
    }

    fn flattened(&self, what: For) -> Result<Flat, DocumentError> {
        if self.uses_shots() {
            let x = self.with_shots();
            let mut flat = x.doc.flattened(what)?;
            flat.cue_problems.extend(x.cue_problems);
            return Ok(flat);
        }
        let mut nodes = BTreeMap::new();
        let mut chains = HashMap::new();
        let mut stack = Vec::new();
        let mut cues = Reader {
            cues: self.cues.as_ref(),
            problems: Vec::new(),
            missing: Vec::new(),
        };
        let silent = match what {
            For::Hearing => self.silent(),
            _ => BTreeSet::new(),
        };
        let ids = self.expand(
            &self.nodes,
            "",
            &[],
            &HashMap::new(),
            &BTreeMap::new(),
            &mut stack,
            &mut nodes,
            &mut chains,
            &mut cues,
            what != For::Drawing,
            &silent,
        )?;
        let output = ids
            .get(&self.output)
            .cloned()
            .ok_or_else(|| DocumentError::MissingOutput(self.output.clone()))?;
        let mut doc = Document {
            revision: self.revision,
            structure_revision: self.structure_revision,
            instance: self.instance,
            short_keys: self.short_keys,
            raymarch_samples: self.raymarch_samples,
            cues: self.cues.clone(),
            mix: self.mix.clone(),
            in_use: self.in_use.clone(),
            ..Document::of_graph(self.version, self.format, output, nodes)
        };
        // Flattened nodes carry no timing of their own: it lives in chains.
        for n in doc.nodes.values_mut() {
            n.set_timing(None);
        }
        doc.validate()?;
        Ok(Flat {
            doc,
            chains,
            cue_problems: cues.problems,
            missing: cues.missing,
            keeps: Keeps::default(),
        })
    }

    /// [`Document::flatten`], with the words its cues look in read from a
    /// file under `base` (when they were not read before).
    pub fn flatten_in(&self, base: &std::path::Path) -> Result<Flat, DocumentError> {
        self.flattened_in(base, For::Drawing)
    }

    /// [`Document::flatten_unplaced`], with cue words read from files under `base`.
    pub fn flatten_unplaced_in(&self, base: &std::path::Path) -> Result<Flat, DocumentError> {
        self.flattened_in(base, For::Reading)
    }

    /// [`Document::flatten_unplaced`], with its cues' words read like that, for who
    /// only listens to it: of the components that hold no sound there is nothing. (A
    /// long film of many figures is more than fits in the memory at once.)
    pub fn flatten_sounds_in(&self, base: &std::path::Path) -> Result<Flat, DocumentError> {
        self.flattened_in(base, For::Hearing)
    }

    /// The components that hold no sound, nor any that do.
    fn silent(&self) -> BTreeSet<String> {
        let mut heard: BTreeSet<&str> = BTreeSet::new();
        loop {
            let before = heard.len();
            for (name, c) in &self.components {
                if c.nodes
                    .values()
                    .any(|n| n.op == "audio" || heard.contains(n.op.as_str()))
                {
                    heard.insert(name);
                }
            }
            if heard.len() == before {
                break;
            }
        }
        let silent = self.components.keys().filter(|name| !heard.contains(name.as_str()));
        silent.cloned().collect()
    }

    fn flattened_in(&self, base: &std::path::Path, what: For) -> Result<Flat, DocumentError> {
        if !self.cues_unread() {
            return self.flattened(what);
        }
        let mut read = self.clone();
        let failed = read.load_cues(base).err();
        let mut flat = read.flattened(what)?;
        if let Some(message) = failed {
            flat.cue_problems = vec![(String::new(), CueProblem { error: true, message })];
        }
        Ok(flat)
    }

    /// Turns the cues of its own nodes into seconds (those inside components
    /// wait for [`Document::flatten`]: each instance has its own clock), for
    /// what reads times before flattening. Returns what was wrong.
    pub fn read_cues(&mut self) -> Vec<(NodeId, CueProblem)> {
        let mut cues = Reader {
            cues: self.cues.as_ref(),
            problems: Vec::new(),
            missing: Vec::new(),
        };
        for (id, n) in self.nodes.iter_mut() {
            n.timing = cues.timing(n, id, &[]);
            n.timing_cues = None;
            let chain: Vec<Timing> = n.timing.into_iter().collect();
            cues.params(&mut n.params, id, &chain);
            for item in &mut n.items {
                cues.params(&mut item.params, id, &chain);
            }
        }
        cues.problems
    }

    /// The document with its own nodes' cues read, for looking at without
    /// expanding components (inside them, a window given by a cue is open).
    pub fn with_cues_read(&self) -> Document {
        let mut d = self.clone();
        d.read_cues();
        for n in d.components.values_mut().flat_map(|c| c.nodes.values_mut()) {
            if let (Some(t), Some(c)) = (&mut n.timing, n.timing_cues.take()) {
                t.in_point = t.in_point.filter(|_| c.in_point.is_none());
                t.out_point = t.out_point.filter(|_| c.out_point.is_none());
            }
        }
        d
    }

    /// Flat id of the node that produces `id`'s image, for a node in a graph
    /// expanded under `prefix`.
    fn output_id(
        &self,
        graph: &BTreeMap<NodeId, Node>,
        id: &str,
        prefix: &str,
        depth: usize,
    ) -> Result<String, DocumentError> {
        if depth > 64 {
            return Err(DocumentError::Component(format!(
                "components nest too deeply at `{id}`"
            )));
        }
        let node = graph
            .get(id)
            .ok_or_else(|| DocumentError::MissingOutput(format!("{prefix}{id}")))?;
        match self.components.get(&node.op) {
            // A timed instance shows through its gate (see `expand`).
            Some(_) if node.timing.is_some_and(|t| t.has_window()) => Ok(format!("{prefix}{id}/__gate")),
            Some(c) => self.output_id(&c.nodes, &c.output, &format!("{prefix}{id}/"), depth + 1),
            None => Ok(format!("{prefix}{id}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand(
        &self,
        graph: &BTreeMap<NodeId, Node>,
        prefix: &str,
        chain: &[Timing],
        ports: &HashMap<String, NodeId>,
        params: &BTreeMap<String, Param>,
        stack: &mut Vec<String>,
        out: &mut BTreeMap<NodeId, Node>,
        chains: &mut HashMap<NodeId, Vec<Timing>>,
        cues: &mut Reader,
        unplaced: bool,
        silent: &BTreeSet<String>,
    ) -> Result<HashMap<NodeId, NodeId>, DocumentError> {
        let mut ids = HashMap::new();
        for id in graph.keys() {
            ids.insert(id.clone(), self.output_id(graph, id, prefix, stack.len())?);
        }
        if crate::stopped() {
            return Err(DocumentError::Component(format!("stopped at `{prefix}`")));
        }
        // What node `id` reads on `port`: a node of this graph, or what the
        // instance was given on one of its ports (`$name`).
        let resolve_input = |id: &str, port: &str, src: &str| -> Result<NodeId, DocumentError> {
            if let Some(given) = src.strip_prefix('$') {
                ports.get(given).cloned().ok_or_else(|| {
                    DocumentError::Component(format!(
                        "input `${given}` is not connected on the instance at `{prefix}`"
                    ))
                })
            } else {
                ids.get(src).cloned().ok_or_else(|| DocumentError::MissingInput {
                    node: format!("{prefix}{id}"),
                    port: port.to_string(),
                    target: format!("{prefix}{src}"),
                })
            }
        };
        // What copies with clocks of their own are made of reads what the
        // instance was given on the instance's clock, not on theirs.
        let ahead = match params.values().any(Param::is_animated) {
            true => outside::run_ahead(graph),
            false => BTreeSet::new(),
        };
        let from_outside = match ahead.is_empty() {
            true => BTreeMap::new(),
            false => outside::given(params, prefix),
        };
        // What formulas read of these: any text may be the name of a place.
        let named = |given: &BTreeMap<String, Param>| unplaced.then(|| names(given, prefix));
        let (inside, before) = (named(params), named(&from_outside));
        for (id, node) in graph {
            let (params, read) = match ahead.contains(id) {
                true => (&from_outside, &before),
                false => (params, &inside),
            };
            let read = read.as_ref().unwrap_or(params);
            let timing = cues.timing(node, &format!("{prefix}{id}"), chain);
            let mut node_chain = chain.to_vec();
            if let Some(t) = timing {
                node_chain.push(t);
            }
            let substituted = substitute(&node.params, params, read, prefix)?;
            match self.components.get(&node.op) {
                Some(_) if silent.contains(&node.op) => {
                    out.insert(ids[id].clone(), clear());
                }
                Some(comp) => {
                    // A timed instance acts as one layer: inside its window it
                    // shows its output; outside it shows its input as it is
                    // (an effect) or nothing (a generator). Its inner nodes run
                    // on its clock but are not gated one by one, which would
                    // pass each inner node's own input through instead.
                    let windowed = timing.filter(|t| t.has_window());
                    if let Some(t) = windowed {
                        let mut clock = chain.to_vec();
                        clock.push(Timing {
                            in_point: None,
                            out_point: None,
                            ..t
                        });
                        node_chain = clock;
                    }
                    if stack.contains(&node.op) {
                        return Err(DocumentError::Component(format!(
                            "component `{}` contains itself",
                            node.op
                        )));
                    }
                    let mut inner_ports = HashMap::new();
                    for p in &comp.inputs {
                        if let Some(src) = node.inputs.get(p) {
                            inner_ports.insert(p.clone(), resolve_input(id, p, src)?);
                        } else if comp.optional.contains(p) {
                            let empty = format!("{prefix}{id}/__no_{p}");
                            out.insert(empty.clone(), clear());
                            inner_ports.insert(p.clone(), empty);
                        }
                    }
                    let given = comp
                        .given(&substituted)
                        .map_err(|e| DocumentError::Component(format!("`{prefix}{id}`: {e}")))?;
                    let inner_params = given.values;
                    let mut items = node.items.clone();
                    for i in &mut items {
                        i.params = substitute(&i.params, params, read, prefix)?;
                    }
                    let mut own = None;
                    if !given.rest.is_empty() || !items.is_empty() {
                        let mut c = comp.clone();
                        c.give_rest(&given.rest, &items);
                        own = Some(c);
                    }
                    let nodes = own.as_ref().map_or(&comp.nodes, |c| &c.nodes);
                    if out.len() > MAX_NODES {
                        return Err(DocumentError::Component(format!(
                            "too many nodes (over {MAX_NODES}) at `{prefix}{id}`"
                        )));
                    }
                    stack.push(node.op.clone());
                    self.expand(
                        nodes,
                        &format!("{prefix}{id}/"),
                        &node_chain,
                        &inner_ports,
                        &inner_params,
                        stack,
                        out,
                        chains,
                        cues,
                        unplaced,
                        silent,
                    )?;
                    stack.pop();
                    if let Some(t) = windowed {
                        let inner =
                            self.output_id(&comp.nodes, &comp.output, &format!("{prefix}{id}/"), stack.len())?;
                        // (What is put into a place is gone with it.)
                        let ports = || comp.inputs.iter().filter(|p| !comp.optional.contains(p));
                        let through = ports()
                            .find(|p| p.as_str() == "source" && inner_ports.contains_key(*p))
                            .or_else(|| ports().find(|p| inner_ports.contains_key(*p)))
                            .map(|p| inner_ports[p].clone());
                        let a = match through {
                            Some(src) => src,
                            None => {
                                let empty = format!("{prefix}{id}/__clear");
                                out.insert(empty.clone(), clear());
                                empty
                            }
                        };
                        let gate = format!("{prefix}{id}/__gate");
                        out.insert(
                            gate.clone(),
                            Node {
                                op: "mix".into(),
                                params: [("t".to_string(), Param::Number(1.0))].into(),
                                inputs: [("a".to_string(), a), ("b".to_string(), inner)].into(),
                                ..Default::default()
                            },
                        );
                        let mut gate_chain = chain.to_vec();
                        gate_chain.push(t);
                        chains.insert(gate, gate_chain);
                    }
                }
                None if let Some(why) = self.part_missing(&node.op) => {
                    let flat_id = format!("{prefix}{id}");
                    cues.missing.push((flat_id.clone(), why));
                    out.insert(flat_id, clear());
                }
                None => {
                    let flat_id = format!("{prefix}{id}");
                    let mut n = node.clone();
                    n.timing = timing;
                    n.timing_cues = None;
                    n.params = substituted;
                    cues.params(&mut n.params, &flat_id, &node_chain);
                    n.inputs = node
                        .inputs
                        .iter()
                        .map(|(port, src)| Ok((port.clone(), resolve_input(id, port, src)?)))
                        .collect::<Result<_, DocumentError>>()?;
                    for item in &mut n.items {
                        item.params = substitute(&item.params, params, read, prefix)?;
                        cues.params(&mut item.params, &flat_id, &node_chain);
                        for src in item.sources_mut() {
                            *src = resolve_input(id, "items", src)?;
                        }
                    }
                    if let Some(layers) = n.layers() {
                        let layers: Vec<NodeId> = layers.into_iter().cloned().collect();
                        lay_over(&flat_id, &layers, &n, &node_chain, out, chains);
                        continue;
                    }
                    if !node_chain.is_empty() {
                        chains.insert(flat_id.clone(), node_chain);
                    }
                    out.insert(flat_id, n);
                }
            }
        }
        Ok(ids)
    }
}

/// An empty layer.
fn clear() -> Node {
    Node {
        op: "solid".into(),
        params: [("color".to_string(), Param::Text("#00000000".into()))].into(),
        ..Default::default()
    }
}

/// Reads cues as seconds on the clock of the node they are in.
pub(crate) struct Reader<'a> {
    pub cues: Option<&'a Cues>,
    pub problems: Vec<(NodeId, CueProblem)>,
    /// Parts of packs that aren't there (see [`Flat::missing`]).
    pub missing: Vec<(NodeId, String)>,
}

impl Reader<'_> {
    /// A cue on the clock at the end of `chain` (0 when it can't be read).
    fn time(&mut self, cue: &str, node: &str, chain: &[Timing]) -> f64 {
        let read = match self.cues {
            Some(c) => c.resolve(cue),
            None => Err(format!(
                "cue `{cue}`: the document has no `cues` (its `src` says where the words' times are)"
            )),
        };
        let (t, problem) = match read {
            Ok((t, warn)) => (on_clock(chain, t), warn.map(|m| (false, m))),
            Err(m) => (0.0, Some((true, m))),
        };
        if let Some((error, message)) = problem {
            let p = (node.to_string(), CueProblem { error, message });
            if !self.problems.contains(&p) {
                self.problems.push(p);
            }
        }
        t
    }

    /// A node's timing, in the time of the graph it lives in (`chain`).
    pub fn timing(&mut self, node: &Node, id: &str, chain: &[Timing]) -> Option<Timing> {
        let mut t = node.timing?;
        if let Some(c) = node.timing_cues.as_deref() {
            if let Some(c) = &c.in_point {
                t.in_point = Some(self.time(c, id, chain));
            }
            if let Some(c) = &c.out_point {
                t.out_point = Some(self.time(c, id, chain));
            }
            if let Some(c) = &c.offset {
                t.offset = self.time(c, id, chain);
            }
        }
        Some(t)
    }

    pub fn params(&mut self, params: &mut BTreeMap<String, Param>, id: &str, chain: &[Timing]) {
        for (k, p) in params.iter_mut() {
            if let Some(read) = p.with_cues(k, &mut |c| self.time(c, id, chain)) {
                *p = read;
            }
            p.keys_in_time_order();
        }
    }
}

/// An `over`'s layers as the chain of two-input `over`s it stands for:
/// each layer over the ones under it, with the node's params and timing.
/// The top of the chain keeps the node's id; the links under it are
/// `<id>/__layer1`, `<id>/__layer2`, ... One layer goes over nothing.
fn lay_over(
    id: &str,
    layers: &[NodeId],
    node: &Node,
    chain: &[Timing],
    out: &mut BTreeMap<NodeId, Node>,
    chains: &mut HashMap<NodeId, Vec<Timing>>,
) {
    let mut under = layers[0].clone();
    let mut rest = &layers[1..];
    if rest.is_empty() {
        let empty = format!("{id}/__clear");
        out.insert(empty.clone(), clear());
        under = empty;
        rest = layers;
    }
    for (k, layer) in rest.iter().enumerate() {
        let link = if k + 1 == rest.len() {
            id.to_string()
        } else {
            format!("{id}/__layer{}", k + 1)
        };
        let over = Node {
            op: "over".into(),
            params: node.params.clone(),
            inputs: [("fg".to_string(), layer.clone()), ("bg".to_string(), under)].into(),
            timing: node.timing,
            ..Default::default()
        };
        if !chain.is_empty() {
            chains.insert(link.clone(), chain.to_vec());
        }
        out.insert(link.clone(), over);
        under = link;
    }
}

impl Param {
    /// The name of a place it reads that has no value yet: of a document
    /// opened by [`Document::flatten_unplaced`].
    pub fn unplaced(&self) -> Option<&str> {
        let mut place = None;
        self.each(&mut |p| {
            if let Param::Text(s) = p {
                place = place.or(unscoped(s).map(|(_, name)| name));
            }
        });
        place
    }
}

/// An instance's values, each text that may name a place noted as the name of
/// one around the graph at `prefix`: a formula takes such a one as it is.
fn names(params: &BTreeMap<String, Param>, prefix: &str) -> BTreeMap<String, Param> {
    let named = |v: &Param| match v {
        Param::Text(s) if may_name(s) => Param::Text(scoped(prefix, s)),
        v => v.clone(),
    };
    params.iter().map(|(k, v)| (k.clone(), named(v))).collect()
}

/// The params of a node inside the instance at `prefix`, with the settings'
/// `values` in; formulas read them from `read`. (A document's own nodes have
/// no settings.)
fn substitute(
    params: &BTreeMap<String, Param>,
    values: &BTreeMap<String, Param>,
    read: &BTreeMap<String, Param>,
    prefix: &str,
) -> Result<BTreeMap<String, Param>, DocumentError> {
    if prefix.is_empty() {
        return Ok(params.clone());
    }
    params
        .iter()
        .map(|(k, v)| {
            let v = match v {
                // `$$` escapes a literal leading dollar sign.
                Param::Text(s) if s.starts_with("$$") => Param::Text(s[1..].to_string()),
                v => v
                    .with_settings(if matches!(v, Param::Text(_)) { values } else { read })
                    .map_err(|e| DocumentError::Component(format!("{e} at `{prefix}`")))?,
            };
            Ok((k.clone(), v))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::resolve_chain;

    /// A cord hung from a hook by the name of a point of it: inside, a formula
    /// reads where that is.
    #[test]
    fn a_document_opens_before_its_places_are_known() {
        let d = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":4},"output":"all",
            "components":{
              "cord":{"params":{"to":[0,0],"look":"plain"},"presets":{"hook":{"look":"thin"}},"output":"l","nodes":{
                "l":{"op":"path","params":{"d":"M0 0H1","position":{"expr":["$to.x / 2","$to.y"]},"color":"$look"}}}},
              "jingle":{"params":{"src":"","from":0},"output":"a","nodes":{
                "a":{"op":"audio","params":{"src":"$src","from":"$from"}}}},
              "scene":{"params":{"to":[0,0],"src":"","kind":""},"output":"c","nodes":{
                "c":{"op":"cord","params":{"to":"$to","preset":"$kind"}},
                "j":{"op":"jingle","params":{"src":"$src"},"timing":{"offset":1}}}}},
            "nodes":{"hook":{"op":"solid"},
              "all":{"op":"scene","params":{"to":"hook.top","src":"hook.wav","kind":"hook"},"timing":{"in":2,"offset":2}}}}"##,
        )
        .unwrap();
        // To draw it one has to know where that is.
        let why = d.flatten().unwrap_err().to_string();
        assert!(why.contains("`$to` is the text \"hook.top\""), "{why}");
        // Its files and its sounds, and when they play, don't ask.
        let flat = d.flatten_unplaced().unwrap();
        let sound = &flat.doc.nodes["all/j/a"];
        assert_eq!(sound.params["src"], Param::Text("hook.wav".into()));
        assert_eq!(resolve_chain(&flat.chains["all/j/a"], 5.0), Some(2.0));
        // A text that is no place's name reaches whatever takes it as it is.
        let cord = &flat.doc.nodes["all/c/l"];
        assert_eq!(cord.params["color"], Param::Text("thin".into()));
        let texts = || flat.doc.nodes.values().flat_map(|n| n.params.values());
        assert!(!texts().any(|p| matches!(p, Param::Text(s) if unscoped(s).is_some())));
        // What reads the place says which.
        assert_eq!(cord.params["position"].unplaced(), Some("hook.top"));
        assert!(
            [&cord.params["color"], &sound.params["src"]]
                .iter()
                .all(|p| p.unplaced().is_none())
        );
        // What needs no place opens the same either way.
        let mut d = d;
        d.nodes
            .get_mut("all")
            .unwrap()
            .params
            .insert("to".into(), Param::Vector(vec![3.0, 4.0]));
        let (a, b) = (d.flatten().unwrap(), d.flatten_unplaced().unwrap());
        assert_eq!((a.doc.nodes, a.chains), (b.doc.nodes, b.chains));
    }

    /// Who listens to a film finds its sounds, and when they play, in one of more
    /// figures than can be laid out at once.
    #[test]
    fn a_film_is_heard_without_laying_out_what_is_silent() {
        let film = |figures: usize| {
            let row = |of: &str, n: usize| {
                let all: Vec<String> = (0..n).map(|i| format!(r#""{of}{i}":{{"op":"{of}"}}"#)).collect();
                all.join(",")
            };
            let doc = format!(
                r##"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":9}},"output":"film",
                "components":{{
                  "limb":{{"output":"l","nodes":{{"l":{{"op":"solid"}}}}}},
                  "figure":{{"output":"limb0","nodes":{{{}}}}},
                  "crowd":{{"output":"figure0","nodes":{{{}}}}},
                  "bell":{{"params":{{"at":0}},"output":"a","nodes":{{"p":{{"op":"path"}},
                    "a":{{"op":"audio","params":{{"src":"bell.wav","start":"$at"}}}}}}}},
                  "square":{{"output":"all","nodes":{{
                    "people":{{"op":"crowd","timing":{{"in":0.5}}}},"church":{{"op":"bell","params":{{"at":2}},"timing":{{"offset":1}}}},
                    "all":{{"op":"over","inputs":["people","church"]}}}}}}}},
                "nodes":{{"town":{{"op":"square"}},"field":{{"op":"crowd"}},
                  "music":{{"op":"audio","params":{{"src":"song.wav"}},"timing":{{"in":3}}}},
                  "film":{{"op":"sequence","items":[{{"source":"field","duration":4}},{{"source":"town"}}]}}}}}}"##,
                row("limb", 40),
                row("figure", figures)
            );
            Document::from_json(&doc).unwrap()
        };
        let heard = |flat: &Flat| -> Vec<(NodeId, Node, Option<Vec<Timing>>)> {
            let sounds = flat.doc.nodes.iter().filter(|(_, n)| n.op == "audio");
            sounds
                .map(|(id, n)| (id.clone(), n.clone(), flat.chains.get(id).cloned()))
                .collect()
        };
        let base = std::path::Path::new(".");
        let few = film(3);
        let (all, sounds) = (few.flatten().unwrap(), few.flatten_sounds_in(base).unwrap());
        assert_eq!(heard(&all).len(), 2);
        assert_eq!(heard(&all), heard(&sounds));
        assert!(all.doc.nodes.len() > 240 && sounds.doc.nodes.len() < 20);
        let many = film(400);
        let why = many.flatten().unwrap_err().to_string();
        assert!(why.contains("too many nodes"), "{why}");
        assert_eq!(heard(&many.flatten_sounds_in(base).unwrap()), heard(&sounds));
    }

    #[test]
    fn a_place_can_do_without_the_inputs_it_says() {
        let doc = |uses: &str| {
            Document::from_json(&format!(
                r##"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":4}},"output":"o",
                "components":{{"room":{{"inputs":["people","light"],"optional":["people"],"output":"all",
                  "nodes":{{"wall":{{"op":"solid"}},
                    "all":{{"op":"over","inputs":["wall","$people","$light"]}}}}}}}},
                "nodes":{{"lamp":{{"op":"solid"}},"family":{{"op":"solid"}},"o":{uses}}}}}"##
            ))
            .unwrap()
        };
        let flat = |uses: &str| doc(uses).flatten().map(|f| f.doc);
        // Nobody is in it: an empty layer is.
        let d = flat(r#"{"op":"room","inputs":{"light":"lamp"}}"#).unwrap();
        let empty = &d.nodes["o/__no_people"];
        assert_eq!(empty.params["color"], Param::Text("#00000000".into()));
        assert!(
            d.nodes
                .values()
                .any(|n| n.inputs.values().any(|s| s == "o/__no_people"))
        );
        // Somebody is.
        let d = flat(r#"{"op":"room","inputs":{"light":"lamp","people":"family"}}"#).unwrap();
        assert!(!d.nodes.contains_key("o/__no_people"));
        assert!(d.nodes.values().any(|n| n.inputs.values().any(|s| s == "family")));
        // Outside its window it is gone with the people in it, but shows what
        // it can't do without, as any effect does.
        let d = flat(r#"{"op":"room","inputs":{"light":"lamp","people":"family"},"timing":{"in":1}}"#).unwrap();
        assert_eq!(d.nodes["o/__gate"].inputs["a"], "lamp");
        // An input it doesn't call optional is needed.
        let e = flat(r#"{"op":"room","inputs":{"people":"family"}}"#).unwrap_err();
        assert!(e.to_string().contains("`$light` is not connected"), "{e}");
    }

    #[test]
    fn instances_expand_with_params_ports_and_timing() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":4},"output":"out",
            "components":{
              "badge":{"output":"comp","params":{"tint":"#ff0000"},"inputs":["under"],
                "nodes":{
                  "dot":{"op":"shape","params":{"color":"$tint"}},
                  "comp":{"op":"over","inputs":{"fg":"dot","bg":"$under"}}}}},
            "nodes":{
              "bg":{"op":"solid"},
              "a":{"op":"badge","inputs":{"under":"bg"},"timing":{"in":1,"offset":1}},
              "b":{"op":"badge","inputs":{"under":"a"},"params":{"tint":"#00ff00"}},
              "out":{"op":"opacity","inputs":{"source":"b"}}}}"##,
        )
        .unwrap();
        let flat = doc.flatten().unwrap();
        let n = &flat.doc.nodes;
        assert_eq!(n["out"].inputs["source"], "b/comp");
        // `a` is timed: it shows through a gate that passes its input on
        // outside the window, and its inner nodes run on its clock.
        assert_eq!(n["b/comp"].inputs["bg"], "a/__gate");
        assert_eq!(n["a/__gate"].inputs["a"], "bg");
        assert_eq!(n["a/__gate"].inputs["b"], "a/comp");
        assert_eq!(n["a/comp"].inputs["bg"], "bg");
        assert_eq!(n["a/dot"].params["color"], Param::Text("#ff0000".into()));
        assert_eq!(n["b/dot"].params["color"], Param::Text("#00ff00".into()));
        let gate = &flat.chains["a/__gate"];
        assert_eq!(resolve_chain(gate, 0.5), None);
        assert_eq!(resolve_chain(gate, 2.0), Some(1.0));
        assert_eq!(resolve_chain(&flat.chains["a/dot"], 2.0), Some(1.0));
        assert!(!flat.chains.contains_key("b/dot"));
    }

    /// Keys written out of time order play in time order, cued or not.
    #[test]
    fn keys_play_in_time_order_however_they_are_written() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"dot",
            "cues":{"names":{"late":0.2}},
            "nodes":{"dot":{"op":"solid","params":{
              "opacity":{"keys":[[0,0],[0.6,1],[0.3,0.5],[1,0]]},
              "color":{"keys":[["@late","#000000"],[0.1,"#ffffff"]]}}}}}"##,
        )
        .unwrap();
        assert!(doc.needs_flatten());
        let flat = doc.flatten().unwrap();
        let p = &flat.doc.nodes["dot"].params;
        let at = |k: &str, t: f64| p[k].eval(t).unwrap()[0];
        assert!((at("opacity", 0.15) - 0.25).abs() < 1e-9, "{}", at("opacity", 0.15));
        assert!((at("opacity", 0.45) - 0.75).abs() < 1e-9, "{}", at("opacity", 0.45));
        assert!((at("color", 0.05) - 1.0).abs() < 1e-9 && at("color", 0.3).abs() < 1e-9);
        assert_eq!(p["opacity"].key_out_of_order(), None);
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"dot",
            "nodes":{"dot":{"op":"solid","params":{"opacity":{"keys":[[0,0],[1,1]]}}}}}"##,
        )
        .unwrap();
        assert!(!doc.needs_flatten());
    }

    #[test]
    fn an_overs_layers_are_a_chain_of_overs() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"out",
            "components":{"card":{"inputs":["under"],"output":"stack","nodes":{
              "dot":{"op":"solid"},
              "stack":{"op":"over","inputs":["$under","dot"]}}}},
            "nodes":{
              "bg":{"op":"solid"},"a":{"op":"solid"},"b":{"op":"solid"},
              "out":{"op":"over","inputs":["bg","a","b","c"],"params":{"space":"srgb"},"timing":{"in":0.5}},
              "c":{"op":"card","inputs":{"under":"bg"}},
              "one":{"op":"over","inputs":["a"]}}}"##,
        )
        .unwrap();
        assert!(doc.needs_flatten());
        assert_eq!(doc.nodes["out"].layers().unwrap(), ["bg", "a", "b", "c"]);
        let flat = doc.flatten().unwrap();
        let n = &flat.doc.nodes;
        let link = |id: &str| {
            (
                n[id].op.as_str(),
                n[id].inputs["fg"].as_str(),
                n[id].inputs["bg"].as_str(),
            )
        };
        assert_eq!(link("out/__layer1"), ("over", "a", "bg"));
        assert_eq!(link("out/__layer2"), ("over", "b", "out/__layer1"));
        assert_eq!(link("out"), ("over", "c/stack", "out/__layer2"));
        assert_eq!(link("c/stack"), ("over", "c/dot", "bg"));
        // Every link has the node's params and its window: outside it, each
        // passes its bg on, down to the bottom layer.
        for id in ["out", "out/__layer1", "out/__layer2"] {
            assert_eq!(n[id].params["space"], Param::Text("srgb".into()));
            assert_eq!(resolve_chain(&flat.chains[id], 0.2), None);
        }
        assert_eq!(link("one"), ("over", "a", "one/__clear"));
    }

    #[test]
    fn cues_are_read_on_the_clock_they_are_in() {
        let mut doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":9},"output":"out",
            "cues": {"src": "vo.json", "names": {"fire": 3.0, "late": "@s1/ember"}},
            "components":{"shot":{"output":"dot","params":{"x":{"keys":[{"t":"@fire","v":0},["@late+0.5",1]]}},
              "nodes":{"dot":{"op":"shape","params":{"opacity":"$x","radius":{"expr":"t - @fire"}},
                              "timing":{"in":"@fire","speed":2}}}}},
            "nodes":{
              "a":{"op":"shot","timing":{"in":"@s1","out":"@s1.end","offset":"@s1"}},
              "sound":{"op":"audio","params":{"src":"@not a cue","start":"@fire"}},
              "out":{"op":"over","inputs":["a"]}}}"##,
        )
        .unwrap();
        // It writes back as it was read.
        let again = Document::from_json(&doc.to_json()).unwrap();
        assert_eq!(doc, again);
        assert!(doc.uses_cues() && doc.cues_unread() && doc.needs_flatten());
        let v: serde_json::Value = serde_json::from_str(&doc.to_json()).unwrap();
        assert_eq!(v["nodes"]["a"]["timing"]["offset"], "@s1");
        assert_eq!(
            v["components"]["shot"]["params"]["x"]["keys"][1],
            serde_json::json!(["@late+0.5", 1.0])
        );
        // Unread, the document still flattens, and says why its times are off.
        let flat = doc.flatten().unwrap();
        assert!(
            flat.cue_problems
                .iter()
                .any(|(_, p)| p.error && p.message.contains("has not been read"))
        );
        let words =
            r#"{"sections":[{"id":"s1","start":2.0,"end":6.0,"words":[{"word":"Ember.","start":4.0,"end":4.4}]}]}"#;
        doc.cues.as_mut().unwrap().words = Some(std::sync::Arc::new(crate::cues::Words::parse(words).unwrap()));
        let flat = doc.flatten().unwrap();
        assert_eq!(flat.cue_problems, vec![]);
        let gate = &flat.chains["a/__gate"];
        assert_eq!(
            (gate[0].in_point, gate[0].out_point, gate[0].offset),
            (Some(2.0), Some(6.0), 2.0)
        );
        // The dot's window is on the shot's clock (fire is 1 s in); its params
        // on its own, at twice the speed.
        assert_eq!(flat.chains["a/dot"][1].in_point, Some(1.0));
        let n = &flat.doc.nodes;
        let Param::Animated { keys, .. } = &n["a/dot"].params["opacity"] else {
            panic!("keys")
        };
        assert_eq!((keys[0].t, keys[1].t), (2.0, 5.0));
        assert_eq!(n["a/dot"].params["radius"].eval(5.0).unwrap(), [3.0]);
        assert_eq!(n["sound"].params["start"], Param::Number(3.0));
        assert_eq!(n["sound"].params["src"], Param::Text("@not a cue".into()));
    }

    #[test]
    fn items_are_read_like_inputs() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":64,"height":64,"fps":30,"duration":9},"output":"c",
            "components":{"card":{"inputs":["under"],"params":{"p":0.5},"output":"l","nodes":{
              "sky":{"op":"solid"},
              "l":{"op":"list","items":[{"id":"sky","source":"sky","parallax":"$p"},{"source":"$under","sounds":["sky"]}]}}}},
            "nodes":{"bg":{"op":"solid"},"c":{"op":"card","inputs":{"under":"bg"}}}}"##,
        )
        .unwrap();
        let flat = doc.flatten().unwrap();
        let items = &flat.doc.nodes["c/l"].items;
        assert_eq!(items[0].source.as_deref(), Some("c/sky"));
        assert_eq!(items[0].params["parallax"], Param::Number(0.5));
        assert_eq!(items[1].source.as_deref(), Some("bg"));
        assert_eq!(items[1].sounds, ["c/sky"]);
        let order = flat.doc.reachable_topo_order().unwrap();
        assert_eq!(order.last().unwrap(), "c/l");
        assert_eq!(order.len(), 3);
        let json = doc.to_json();
        assert_eq!(Document::from_json(&json).unwrap(), doc);
        let bad = json.replace("\"$under\"", "\"nowhere\"");
        assert!(Document::from_json(&bad).unwrap().flatten().is_err());
        let loose = r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"l",
            "nodes":{"l":{"op":"list","items":[{"id":"a","source":"gone"}]}}}"##;
        let e = Document::from_json(loose).unwrap_err().to_string();
        assert!(e.contains("`items#a.source`") && e.contains("`gone`"), "{e}");
    }

    #[test]
    fn recursive_components_are_rejected() {
        let doc = Document::from_json(
            r##"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"x",
            "components":{"loop":{"output":"y","nodes":{"y":{"op":"loop"}}}},
            "nodes":{"x":{"op":"loop"}}}"##,
        );
        // Either parse-time validation or flattening must refuse it.
        match doc {
            Err(_) => {}
            Ok(d) => assert!(d.flatten().is_err()),
        }
    }
}
