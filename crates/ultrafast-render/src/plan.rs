//! Graph -> render plan compiler.
//!
//! The plan partitions the nodes reachable from the output into **groups**.
//! Each group becomes one GPU kernel: its root node plus every upstream node
//! that can be evaluated inline (generators, per-pixel maps, warps) and has no
//! other consumer. Nodes that must exist as textures (the output, nodes with
//! several consumers, inputs of multi-tap ops like blur, agent shaders) are
//! group roots. This is operation fusion: a stack of 30 animated layers over a
//! background is one dispatch with no intermediate textures.
//!
//! Plans are rebuilt only when the document's *structure signature* changes
//! (ops, wiring, kernel variants, which params are animated). Param edits
//! reuse the plan and every compiled kernel unchanged.

use crate::RenderError;
use crate::codegen::{self, Child, SpecNode};
use crate::light;
use crate::ops::{self, Form, OpDef};
use crate::pushdown;
use crate::stack;
use std::collections::HashMap;
use std::sync::Arc;
use ultrafast_graph::{Document, NodeId, Timing};

/// A static subtree at least this heavy is cached as its own texture rather
/// than re-evaluated inside an animated consumer every frame.
const HEAVY_STATIC: usize = 4;
/// Texture bindings available to one kernel (T0..T15).
pub const MAX_TEXTURES: usize = 16;
/// How deep the nodes of one kernel nest, at most.
const DEEPEST: usize = 1000;
/// How much one kernel draws point by point, at most, in a film that uses
/// packs (see [`code_of`]). Drivers take far longer, and far more memory, over
/// one long kernel than over several, and a pack may ask for a very long one.
/// What films draw themselves is held only by [`BIGGEST`].
const LONGEST: usize = 256;
/// How much one kernel holds, at most, in any film (see [`size_of`]). The
/// shader compiler takes time and memory that grow with the square of it, in
/// the process that draws: in one kernel, 400 overs took 3.6 GB and 20 s to
/// compile, 1,000 tints some 19 GB, and a tree of 600 plain fills overflowed
/// the compiling thread's stack. At this size the worst take some 300 MB. The
/// largest kernel of the films we have holds 150 (a shot of a long film); the
/// stress example of many layers, 270, is cut once.
const BIGGEST: usize = 256;

/// What a node that is drawn point by point adds to its kernel: a plain fill
/// or shape counts 1.
fn code_of(def: &OpDef) -> usize {
    match (def.form, def.name) {
        (Form::Custom, _) => 6,
        (Form::Gen, "solid" | "shape" | "checker") => 1,
        (Form::Gen, _) => 3,
        _ => 0,
    }
}

/// What a node adds to the size of its kernel (see [`BIGGEST`]): a composite
/// or a colour step counts 2 (each brings branches that the compiler goes
/// over again for every other one), a fill or other generator nothing (each
/// more than one in a kernel comes with a composite), anything else drawn
/// point by point 1.
fn size_of(def: &OpDef) -> usize {
    match def.form {
        Form::Object | Form::Gen | Form::Canvas => 0,
        Form::Map if def.name != "opacity" => 2,
        _ => 1,
    }
}

#[derive(Debug, Clone)]
pub struct PlanNode {
    pub id: NodeId,
    pub def: &'static OpDef,
    /// Timing chain (outermost first): local time and visibility windows.
    pub chain: Vec<Timing>,
    /// Has a visibility window somewhere in its chain.
    pub gated: bool,
    /// Connected input nodes, in port order.
    pub inputs: Vec<usize>,
    pub is_static: bool,
    pub variant: String,
    /// Agent code's big constant tables, packed after the node's params
    /// (its `variant` reads them there; see [`crate::tables`]).
    pub tables: Option<Arc<[f32]>>,
    /// The transforms a blur was pushed through, innermost first, with their
    /// timing chains: how much more (or less) it blurs than its radius says.
    pub under: Vec<(NodeId, Vec<Timing>)>,
    /// What lights it (a path under a `toon`).
    pub lit: Option<light::Lit>,
}

impl PlanNode {
    /// Takes the timing chains of a document whose plan is the same.
    pub fn retime(&mut self, chains: Option<&Chains>) {
        let of = |id: &str| chains.and_then(|c| c.get(id)).cloned().unwrap_or_default();
        self.chain = of(&self.id);
        for (id, chain) in &mut self.under {
            *chain = of(id);
        }
        if let Some(lit) = &mut self.lit {
            lit.retime(chains);
        }
    }
}

/// Where a kernel texture binding comes from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TexSource {
    /// Output of an earlier group.
    Group(usize),
    /// An external resource (image file, ...), keyed by its source string.
    Resource(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    /// One generated kernel.
    Fused,
    /// Two-pass separable blur of its single input.
    Blur,
    /// GPU coverage rasterization of vector geometry (path, text).
    Raster,
    /// Many shapes over one another, drawn in one go ([`crate::stack`]).
    Stack,
    /// A whole scene, drawn in one go ([`crate::canvas`]).
    Canvas,
    /// 3D pass: meshes, lights and a camera rendered with depth and MSAA.
    Render3D,
    /// Particle sprites, drawn into a texture sized to their bounds.
    Particles,
    /// A simulation stepped once per frame from its own persistent state.
    Sim,
}

/// A raster or particle node (or a canvas) plus the transforms stacked
/// directly on it, which are applied to what it draws instead of resampling
/// it.
#[derive(Debug, Clone)]
pub struct RasterChain {
    pub node: usize,
    /// Absorbed `transform` nodes, innermost first.
    pub transforms: Vec<usize>,
}

/// A run of layers ([`codegen::RunLayout`]) with plan node indices.
#[derive(Debug, Clone)]
pub struct PlanRun {
    pub stride: usize,
    pub payload: usize,
    /// (kind, composite node, layer): a texture binding or a generator node.
    pub layers: Vec<(usize, usize, codegen::LayerRef)>,
}

/// One piece of a group's param block ([`codegen::Slot`], with plan node
/// indices).
#[derive(Debug, Clone, PartialEq)]
pub enum ParamSlot {
    /// A node's block: its op params, its window flag, its guard rect.
    Node(usize),
    /// Where run `r` (of [`Group::runs`]) starts and how many of its layers
    /// show this frame.
    Run(usize),
    Value(f32),
    /// Zeros.
    Pad(usize),
    /// Three floats for the output, then three per texture binding.
    Origins,
}

#[derive(Debug, Clone)]
pub struct Group {
    pub kind: GroupKind,
    /// Plan node index of the root.
    pub root: usize,
    /// Every node evaluated in this group, root last.
    pub nodes: Vec<usize>,
    /// Texture bindings T0.., in kernel order.
    pub textures: Vec<TexSource>,
    /// What fills the param block after the 4-float frame header, in order.
    pub params: Vec<ParamSlot>,
    pub param_len: usize,
    /// The kernel may read any texture binding: bind all 16.
    pub pad_textures: bool,
    /// Runs of layers composited in a loop: their layers, with plan node
    /// indices.
    pub runs: Vec<PlanRun>,
    pub is_static: bool,
    /// Output texture slot.
    pub output: usize,
    /// Kernel identity: hash of the generated code. Equal keys share kernels.
    pub key: String,
    /// Generated Slang for the kernel body (entry named by `codegen::ENTRY`).
    pub body: String,
    pub raster: Option<RasterChain>,
    /// What a stack draws.
    pub stack: Option<Arc<stack::Tree>>,
    /// The canvas it draws, and what moves it.
    pub canvas: Option<RasterChain>,
    /// A shader here that renders at a reduced resolution: the whole group
    /// (it and the transforms over it) does.
    pub coarse: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub signature: u64,
    pub nodes: Vec<PlanNode>,
    pub links: Links,
    pub groups: Vec<Group>,
    /// For each node, the group it is the root of (usize::MAX if inlined).
    pub group_of: Vec<usize>,
    /// For each node, how many inputs it feeds.
    pub readers: Vec<usize>,
    /// Per node: a shape of a stack, or a transform on one.
    pub stacked: Vec<bool>,
    /// The nodes that are not inside a stack (its top is not), in order:
    /// nothing else is read on its own.
    pub open: Vec<usize>,
    /// For each node, the one group it is part of ([`SHARED`] when several
    /// groups evaluate it, usize::MAX when none): an O(1) membership test.
    pub owner: Vec<usize>,
    pub slot_count: usize,
    pub output_slot: usize,
    /// With motion blur: the group holding every moving layer, after which
    /// only finishing looks follow, and which groups are those looks (run
    /// once per frame on the blurred image).
    pub mb_split: Option<usize>,
    pub post: Vec<bool>,
    /// Per group: for a simulation, the plan nodes its root depends on (what
    /// steps with it); nothing for any other.
    pub group_up: Vec<Vec<bool>>,
    /// Per node: a generator only used as an overlay texture.
    pub overlay: Vec<bool>,
    /// Nodes present in the document but not reachable from the output.
    pub eliminated: Vec<NodeId>,
}

/// The graph alone, close together: walking over all of it every frame, the
/// nodes themselves are far apart.
#[derive(Debug, Clone)]
pub struct Links {
    /// Where each node's inputs start, and where the last one's end.
    first: Vec<u32>,
    inputs: Vec<u32>,
    /// The last node that reads each (itself: none does).
    last: Vec<u32>,
    /// [`PlanNode::gated`].
    pub gated: Vec<bool>,
}

impl Links {
    fn of(nodes: &[PlanNode]) -> Self {
        let mut first = Vec::with_capacity(nodes.len() + 1);
        let mut inputs = Vec::new();
        let mut last: Vec<u32> = (0..nodes.len() as u32).collect();
        for (i, pn) in nodes.iter().enumerate() {
            first.push(inputs.len() as u32);
            inputs.extend(pn.inputs.iter().map(|&s| s as u32));
            pn.inputs.iter().for_each(|&s| last[s] = i as u32);
        }
        first.push(inputs.len() as u32);
        Links {
            first,
            inputs,
            last,
            gated: nodes.iter().map(|pn| pn.gated).collect(),
        }
    }

    /// [`PlanNode::inputs`].
    pub fn inputs(&self, i: usize) -> &[u32] {
        &self.inputs[self.first[i] as usize..self.first[i + 1] as usize]
    }

    /// The last node that reads `i`, if any does.
    pub fn last_reader(&self, i: usize) -> Option<usize> {
        Some(self.last[i] as usize).filter(|&r| r != i)
    }
}

/// Hash of everything that shapes the plan. Cheap enough to compute after
/// every edit batch.
/// Timing chains of flattened nodes (see [`ultrafast_graph::Flat`]).
pub type Chains = HashMap<NodeId, Vec<Timing>>;

fn gated(chains: Option<&Chains>, id: &str) -> bool {
    chains
        .and_then(|c| c.get(id))
        .is_some_and(|c| c.iter().any(Timing::has_window))
}

fn is_object(n: &PlanNode) -> bool {
    n.def.form == Form::Object
}

/// Why an object can't be drawn, and what to do instead.
fn not_an_image(o: &PlanNode) -> String {
    let (id, op) = (&o.id, o.def.name);
    match op {
        "audio" => format!("`{id}` is a sound (`audio`), not an image: it plays without being connected to anything"),
        "mesh" => {
            format!(
                "`{id}` is a 3D object (`mesh`), not an image: connect it to a `render3d` node and use that node instead"
            )
        }
        _ => format!("`{id}` is a 3D {op}, not an image: it belongs in a `render3d` node's inputs"),
    }
}

/// The group, sequence or timed component that `reader` is the picture of,
/// if that is what reads `object`.
fn holder<'a>(reader: &'a str, object: &str) -> Option<&'a str> {
    let inside = object.strip_prefix(reader).is_some_and(|rest| rest.starts_with('/'));
    reader.strip_suffix("/__gate").or(inside.then_some(reader))
}

/// Why an object can't be in a group, a sequence or a timed component whose
/// picture is drawn.
fn held(holder: &str, o: &PlanNode) -> String {
    let (id, op) = (o.id.rsplit('/').next().unwrap_or(&o.id), o.def.name);
    if op == "audio" {
        return format!("`{id}` is a sound (`audio`), not an image: it plays without being connected to anything");
    }
    let what = if op == "mesh" {
        "object (`mesh`)".into()
    } else {
        op.to_string()
    };
    format!(
        "`{id}` is a 3D {what}, and `{holder}` makes a picture of what it holds: connect `{id}` to the `render3d` \
         itself (its own `timing` says when it shows), or put the `render3d` inside `{holder}`"
    )
}

/// The op of node `n`: a document's own, or one that only the renderer makes.
fn resolve(id: &str, n: &ultrafast_graph::Node) -> Result<&'static OpDef, ultrafast_ops::OpsError> {
    ops::HIDDEN
        .iter()
        .copied()
        .find(|d| d.name == n.op)
        .map_or_else(|| ops::resolve(id, n), Ok)
}

pub fn signature(doc: &Document, chains: Option<&Chains>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    doc.output.hash(&mut h);
    doc.holds_packs().hash(&mut h);
    (doc.format.width, doc.format.height).hash(&mut h);
    let blurred = doc.format.motion_blur.is_some_and(|m| m.samples > 1);
    blurred.hash(&mut h);
    for (id, n) in &doc.nodes {
        id.hash(&mut h);
        n.op.hash(&mut h);
        n.inputs.hash(&mut h);
        // Kernel variant (gradient kind, shader code, image source) and which
        // params are animated shape the plan; param values do not.
        if let Ok(def) = resolve(id, n) {
            def.func.hash(&mut h);
            ops::variant_key(def, n).hash(&mut h);
        }
        for (k, p) in &n.params {
            if p.is_animated() {
                k.hash(&mut h);
            }
        }
        let mut items = n.items.iter().flat_map(|i| i.params.values());
        items.any(ultrafast_graph::Param::is_animated).hash(&mut h);
        // A reduced-resolution shader is its own group.
        ops::render_scale(n).is_some().hash(&mut h);
        gated(chains, id).hash(&mut h);
        light::signature(n, &mut h);
        if blurred {
            stack::signature(n, &mut h);
        }
    }
    h.finish()
}

pub fn compile(doc: &Document, chains: Option<&Chains>) -> Result<Plan, RenderError> {
    compile_with(doc, chains, stack::wanted())
}

/// Compiles the plan of `doc`, its shapes in stacks where that is worth it or
/// (`stacks` false) each in a texture of its own.
pub fn compile_with(doc: &Document, chains: Option<&Chains>, stacks: bool) -> Result<Plan, RenderError> {
    let order = schedule(doc, &doc.reachable_topo_order()?);
    let index: HashMap<&str, usize> = order.iter().enumerate().map(|(i, id)| (id.as_str(), i)).collect();

    let mut nodes: Vec<PlanNode> = Vec::with_capacity(order.len());
    for id in &order {
        ultrafast_gpu::may_go_on()?;
        let node = &doc.nodes[id];
        let def = resolve(id, node)?;
        let ports = ops::connected_ports(def, id, node)?;
        let inputs: Vec<usize> = ports.iter().map(|p| index[node.inputs[p].as_str()]).collect();
        // Only a 3D pass reads objects: to every other node an input is a
        // picture, and these never become one.
        if def.form != Form::Render3D
            && let Some((port, &i)) = ports.iter().zip(&inputs).find(|&(_, &i)| is_object(&nodes[i]))
        {
            return Err(match holder(id, &nodes[i].id) {
                Some(holder) => RenderError::NotAnImage {
                    node: holder.into(),
                    port: String::new(),
                    reason: held(holder, &nodes[i]),
                },
                None => RenderError::NotAnImage {
                    node: id.clone(),
                    port: port.clone(),
                    reason: not_an_image(&nodes[i]),
                },
            });
        }
        let gated = gated(chains, id);
        let mut lit = light::Lit::of(node);
        if let Some(lit) = &mut lit {
            lit.retime(chains);
        }
        let is_static = !node.is_animated()
            && lit.as_ref().is_none_or(|l| l.is_static(doc))
            && !ops::time_varying(def, node)
            && !gated
            && inputs.iter().all(|&i| nodes[i].is_static);
        // Video decoders and image sequences are per node (each has its own
        // playhead: timing, first_frame, fps), so their resource identity
        // includes the node id.
        let mut variant = if def.name == "video" || (def.name == "image" && ops::time_varying(def, node)) {
            format!("{}\u{1f}{id}", ops::variant_key(def, node))
        } else {
            ops::variant_key(def, node)
        };
        // Agent code's big tables are read from the params, not compiled in.
        let tables = if matches!(def.form, Form::Custom | Form::Sim) {
            crate::tables::hoist(&variant).map(|h| {
                variant = h.code;
                h.data
            })
        } else {
            None
        };
        let mut pn = PlanNode {
            id: id.clone(),
            def,
            chain: Vec::new(),
            gated,
            inputs,
            is_static,
            variant,
            tables,
            under: pushdown::under(node).map(|id| (id.to_string(), Vec::new())).collect(),
            lit,
        };
        pn.retime(chains);
        nodes.push(pn);
    }
    let n = nodes.len();

    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in nodes.iter().enumerate() {
        for &s in &node.inputs {
            consumers[s].push(i);
        }
    }
    // Rough cost: nodes in the subtree, with agent shaders and fractal
    // generators counting as heavy on their own (one node, many noise
    // evaluations per pixel), so a still one is cached rather than fused
    // into a consumer that changes every frame.
    let mut weight = vec![1usize; n];
    for i in 0..n {
        if matches!(nodes[i].def.name, "shader" | "noise" | "marble") {
            weight[i] = HEAVY_STATIC;
        }
        weight[i] += nodes[i].inputs.iter().map(|&s| weight[s]).sum::<usize>();
    }

    // Raster nodes (and particles) absorb the chain of transforms stacked on
    // them. Chain members other than the head are never materialized or
    // inlined.
    let mut chain_head = vec![usize::MAX; n];
    let mut in_chain = vec![false; n];
    for i in 0..n {
        if !matches!(nodes[i].def.form, Form::Raster | Form::Particles | Form::Canvas) {
            continue;
        }
        let mut head = i;
        // (A transform that undoes another reads the layer where that one
        // put it: it is absorbed by neither.)
        while consumers[head].len() == 1
            && nodes[consumers[head][0]].def.func == "transform"
            && !ops::undoes(&doc.nodes[&nodes[consumers[head][0]].id])
        {
            in_chain[head] = true;
            head = consumers[head][0];
        }
        chain_head[head] = i;
    }

    // Which nodes must exist as textures.
    if let Some(o) = nodes.last().filter(|o| is_object(o)) {
        return Err(RenderError::BadParam {
            node: o.id.clone(),
            param: "output".into(),
            reason: not_an_image(o),
        });
    }
    // Motion blur: materialize the image every moving layer reaches, so the
    // finishing looks after it can run once on the blurred result.
    let blurred = doc.format.motion_blur.is_some_and(|m| m.samples > 1);
    let split = match blurred {
        true => finishing_split(&nodes).filter(|&x| !in_chain[x] && chain_head[x] == usize::MAX),
        false => None,
    };
    // What motion blur draws again and again: its shapes go into stacks.
    let stacks = match blurred && stacks {
        true => stack::find(doc, &nodes, &consumers, &chain_head, &in_chain, split),
        false => stack::Found::none(n),
    };
    let mut stacked: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in (0..n).filter(|&i| stacks.holds(i)) {
        stacked.entry(stacks.root[i]).or_default().push(i);
    }
    let mut materialize = vec![false; n];
    // Evaluated where a warp after it, in the same kernel, reads it: drawn
    // into a texture of its own instead, what the frame cuts off there
    // could not be moved in, and what it keeps would be resampled.
    let mut warped = vec![false; n];
    for i in (0..n).rev() {
        if let [c] = consumers[i][..] {
            warped[i] = matches!(nodes[c].def.form, Form::Warp | Form::Displace) || (!materialize[c] && warped[c]);
        }
        if stacks.holds(i) {
            materialize[i] = stacks.is_root(i);
            continue;
        }
        materialize[i] = materialize[i]
            || 'own: {
                // A stack reads pictures.
                if matches!(consumers[i][..], [c] if stacks.holds(c)) {
                    break 'own true;
                }
                // Scene objects are data, never textures; 3D passes always are.
                match nodes[i].def.form {
                    Form::Object => break 'own false,
                    Form::Render3D | Form::Sim => break 'own true,
                    _ => {}
                }
                if chain_head[i] != usize::MAX {
                    break 'own true;
                }
                if in_chain[i] {
                    break 'own false;
                }
                if i == n - 1 || consumers[i].len() != 1 || nodes[i].def.form == Form::Blur {
                    break 'own true;
                }
                // An agent shader with a timing window is its own pass: fused into
                // a composite, it would run whenever anything else in that kernel
                // shows (its window only switches its result off), and a raymarch
                // or a simulation-sized shader is far costlier than the texture
                // it takes to keep it apart. So is one at a reduced resolution.
                // The pass draws it moved, by the transforms directly over it.
                let shader = nodes[i].def.name == "shader";
                if (shader && nodes[i].gated) || ops::render_scale(&doc.nodes[&nodes[i].id]).is_some() {
                    let mut head = i;
                    while let [c] = consumers[head][..]
                        && nodes[c].def.name == "transform"
                        && !ops::undoes(&doc.nodes[&nodes[c].id])
                    {
                        head = c;
                    }
                    materialize[head] = true;
                    break 'own head == i;
                }
                let c = &nodes[consumers[i][0]];
                if matches!(
                    c.def.form,
                    Form::Blur
                        | Form::Custom
                        | Form::Object
                        | Form::Render3D
                        | Form::Particles
                        | Form::Sim
                        | Form::Canvas
                ) {
                    break 'own true;
                }
                nodes[i].is_static && !c.is_static && weight[i] >= HEAVY_STATIC && !warped[i]
            };
    }

    if let Some(x) = split {
        materialize[x] = true;
    }

    // Kernels grow only so long: the heaviest of what one would take in is
    // drawn apart. (Never what a warp moves: it would turn soft.)
    let longest = if doc.holds_packs() { LONGEST } else { usize::MAX };
    let mut code = vec![0usize; n];
    for i in 0..n {
        // (What a stack holds is in no kernel.)
        if stacks.holds(i) {
            continue;
        }
        let inlined = |c: usize, m: &[bool]| !m[c] && !in_chain[c] && nodes[c].def.form != Form::Object;
        let mut sum = code_of(nodes[i].def);
        sum += nodes[i]
            .inputs
            .iter()
            .filter(|&&c| inlined(c, &materialize))
            .map(|&c| code[c])
            .sum::<usize>();
        while sum > longest {
            let apart = nodes[i]
                .inputs
                .iter()
                .copied()
                .filter(|&c| inlined(c, &materialize) && !warped[c]);
            let Some(c) = apart.max_by_key(|&c| code[c]).filter(|&c| code[c] > 0) else {
                break;
            };
            sum -= code[c];
            materialize[c] = true;
        }
        code[i] = sum;
    }

    // Kernels bind at most 16 textures. Walking in dependency order, count
    // the textures each inlined subtree would bring into its group; when a
    // node would exceed the budget, materialize its heaviest inlined child
    // (which then becomes its own group, already within budget).
    let budget = MAX_TEXTURES - 1;
    let fit_textures = |materialize: &mut [bool]| {
        let mut contrib = vec![0usize; n];
        for i in 0..n {
            // (A stack counts its own pictures, and so does a canvas.)
            if matches!(nodes[i].def.form, Form::Object | Form::Canvas) || stacks.holds(i) {
                continue;
            }
            let resource = ops::uses_resource(nodes[i].def) as usize;
            let child = |c: usize, m: &[bool], contrib: &[usize]| if m[c] { 1 } else { contrib[c] };
            let mut own: usize = resource
                + nodes[i]
                    .inputs
                    .iter()
                    .map(|&c| child(c, materialize, &contrib))
                    .sum::<usize>();
            while own > budget {
                let heaviest = nodes[i]
                    .inputs
                    .iter()
                    .copied()
                    .filter(|&c| !materialize[c] && nodes[c].def.form != Form::Object)
                    .max_by_key(|&c| contrib[c]);
                let Some(c) = heaviest else { break };
                own = own - contrib[c] + 1;
                materialize[c] = true;
            }
            contrib[i] = own;
        }
    };
    fit_textures(&mut materialize);

    // Nor does any kernel grow without end, in any film: the largest of what
    // one would take in is drawn apart. What a warp moves only when nothing
    // else is left: it may turn soft, but no film we know comes near. (After
    // the textures, so a film whose kernels they leave within this is planned
    // as before; the pieces drawn apart here, each one more texture for what
    // reads it, are counted again after.)
    let mut size = vec![0usize; n];
    for i in 0..n {
        // (A stack is drawn by a kernel of its own, whatever it holds: cut,
        // it would break.)
        if stacks.holds(i) {
            continue;
        }
        let inlined = |c: usize, m: &[bool]| !m[c] && !in_chain[c] && nodes[c].def.form != Form::Object;
        let mut sum = size_of(nodes[i].def);
        sum += nodes[i]
            .inputs
            .iter()
            .filter(|&&c| inlined(c, &materialize))
            .map(|&c| size[c])
            .sum::<usize>();
        while sum > BIGGEST {
            let largest = |soft: bool| {
                let apart = nodes[i]
                    .inputs
                    .iter()
                    .copied()
                    .filter(|&c| inlined(c, &materialize) && (soft || !warped[c]));
                apart.max_by_key(|&c| size[c]).filter(|&c| size[c] > 0)
            };
            let Some(c) = largest(false).or_else(|| largest(true)) else {
                break;
            };
            sum -= size[c];
            materialize[c] = true;
        }
        size[i] = sum;
    }
    fit_textures(&mut materialize);

    // Nor does one kernel nest without end: a chain longer than films have
    // is cut into several.
    let mut deep = vec![0usize; n];
    for i in 0..n {
        if stacks.holds(i) {
            continue;
        }
        for &c in &nodes[i].inputs {
            if !materialize[c] && deep[c] >= DEEPEST && !in_chain[c] && nodes[c].def.form != Form::Object {
                materialize[c] = true;
            }
        }
        let inner = nodes[i].inputs.iter().filter(|&&c| !materialize[c]).map(|&c| deep[c]);
        deep[i] = 1 + inner.max().unwrap_or(0);
    }

    let mut group_of = vec![usize::MAX; n];
    let mut groups: Vec<Group> = Vec::new();
    for root in 0..n {
        if !materialize[root] {
            continue;
        }
        ultrafast_gpu::may_go_on()?;
        let g = groups.len();
        // What a chain ends in, and the transforms from it to this root.
        let chain = (chain_head[root] != usize::MAX).then(|| {
            let r = chain_head[root];
            let mut transforms = Vec::new();
            let mut cur = r;
            while cur != root {
                cur = consumers[cur][0];
                transforms.push(cur);
            }
            (r, transforms)
        });
        let group = if let Some(members) = stacked.remove(&root) {
            let (tree, pictures) = stack::tree(&nodes, &stacks, &chain_head, root);
            Group {
                kind: GroupKind::Stack,
                root,
                is_static: members.iter().all(|&m| nodes[m].is_static),
                nodes: members,
                textures: pictures.iter().map(|&s| TexSource::Group(group_of[s])).collect(),
                params: Vec::new(),
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4,
                output: usize::MAX,
                key: String::new(),
                body: String::new(),
                raster: None,
                stack: Some(Arc::new(tree)),
                canvas: None,
                coarse: None,
            }
        } else if let Some((r, transforms)) = chain.clone().filter(|(r, _)| nodes[*r].def.form == Form::Canvas) {
            let mut members = vec![r];
            members.extend(&transforms);
            Group {
                kind: GroupKind::Canvas,
                root,
                is_static: members.iter().all(|&m| nodes[m].is_static),
                nodes: members,
                textures: nodes[r].inputs.iter().map(|&s| TexSource::Group(group_of[s])).collect(),
                params: Vec::new(),
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4,
                output: usize::MAX,
                key: String::new(),
                body: String::new(),
                raster: None,
                stack: None,
                canvas: Some(RasterChain { node: r, transforms }),
                coarse: None,
            }
        } else if let Some((r, transforms)) = chain.clone().filter(|(r, _)| nodes[*r].def.form == Form::Particles) {
            let mut members = vec![r];
            members.extend(&transforms);
            Group {
                kind: GroupKind::Particles,
                root,
                is_static: false,
                nodes: members,
                textures: nodes[r].inputs.iter().map(|&s| TexSource::Group(group_of[s])).collect(),
                params: Vec::new(),
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4,
                output: usize::MAX,
                key: String::new(),
                body: String::new(),
                raster: Some(RasterChain { node: r, transforms }),
                stack: None,
                canvas: None,
                coarse: None,
            }
        } else if nodes[root].def.form == Form::Sim {
            // Feedback steps run agent code: one generated kernel.
            let (key, body) = if nodes[root].def.name == "feedback" {
                crate::codegen::feedback(&nodes[root].variant, nodes[root].tables.is_some())
            } else {
                (String::new(), String::new())
            };
            Group {
                kind: GroupKind::Sim,
                root,
                is_static: false,
                nodes: vec![root],
                textures: nodes[root]
                    .inputs
                    .iter()
                    .map(|&s| TexSource::Group(group_of[s]))
                    .collect(),
                params: Vec::new(),
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4,
                output: usize::MAX,
                key,
                body,
                raster: None,
                stack: None,
                canvas: None,
                coarse: None,
            }
        } else if nodes[root].def.form == Form::Render3D {
            // Objects connected to the pass, and the images their materials use.
            let objects: Vec<usize> = nodes[root]
                .inputs
                .iter()
                .copied()
                .filter(|&o| nodes[o].def.form == Form::Object)
                .collect();
            let mut textures = Vec::new();
            // Images on the pass itself (an environment map), then the ones
            // object materials use.
            let images = nodes[root]
                .inputs
                .iter()
                .filter(|&&s| nodes[s].def.form != Form::Object);
            for &src in images.chain(objects.iter().flat_map(|&o| nodes[o].inputs.iter())) {
                let ts = TexSource::Group(group_of[src]);
                if !textures.contains(&ts) {
                    textures.push(ts);
                }
            }
            let mut members = objects.clone();
            members.push(root);
            Group {
                kind: GroupKind::Render3D,
                root,
                is_static: members.iter().all(|&m| nodes[m].is_static),
                nodes: members,
                textures,
                params: Vec::new(),
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4,
                output: usize::MAX,
                key: String::new(),
                body: String::new(),
                raster: None,
                stack: None,
                canvas: None,
                coarse: None,
            }
        } else if let Some((r, transforms)) = chain {
            let mut members = vec![r];
            members.extend(&transforms);
            Group {
                kind: GroupKind::Raster,
                root,
                is_static: members.iter().all(|&m| nodes[m].is_static),
                nodes: members,
                textures: Vec::new(),
                params: vec![ParamSlot::Node(r)],
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4 + nodes[r].def.params,
                output: usize::MAX,
                key: String::new(),
                body: String::new(),
                raster: Some(RasterChain { node: r, transforms }),
                stack: None,
                canvas: None,
                coarse: None,
            }
        } else if nodes[root].def.form == Form::Blur {
            let src = nodes[root].inputs[0];
            Group {
                kind: GroupKind::Blur,
                root,
                nodes: vec![root],
                textures: vec![TexSource::Group(group_of[src])],
                params: vec![ParamSlot::Node(root)],
                pad_textures: false,
                runs: Vec::new(),
                param_len: 4 + nodes[root].def.params,
                is_static: nodes[root].is_static,
                output: usize::MAX,
                key: String::new(),
                body: String::new(),
                raster: None,
                stack: None,
                canvas: None,
                coarse: None,
            }
        } else {
            let mut g = build_fused(&nodes, &materialize, &group_of, root)?;
            let reduced = |&m: &usize| ops::render_scale(&doc.nodes[&nodes[m].id]).is_some();
            g.coarse = g.nodes.iter().copied().find(reduced);
            g
        };
        group_of[root] = g;
        groups.push(group);
    }

    // Motion blur: every group the finishing split depends on goes first,
    // so the groups after it can run once after the samples without reading
    // slots the sampled groups reuse.
    if let Some(x) = split {
        let up = upstream(&nodes, x);
        let order: Vec<usize> = (0..groups.len())
            .filter(|&g| up[groups[g].root])
            .chain((0..groups.len()).filter(|&g| !up[groups[g].root]))
            .collect();
        let mut new_index = vec![0usize; groups.len()];
        for (ni, &og) in order.iter().enumerate() {
            new_index[og] = ni;
        }
        let mut old: Vec<Option<Group>> = std::mem::take(&mut groups).into_iter().map(Some).collect();
        groups = order.iter().map(|&og| old[og].take().unwrap()).collect();
        for g in &mut groups {
            for t in &mut g.textures {
                if let TexSource::Group(s) = t {
                    *s = new_index[*s];
                }
            }
        }
        for v in group_of.iter_mut() {
            if *v != usize::MAX {
                *v = new_index[*v];
            }
        }
    }
    // (What stands in front of a pinned layer is as small as that layer.)
    let small: Vec<bool> = groups
        .iter()
        .map(|g| doc.nodes.get(&nodes[g.root].id).is_some_and(crate::flat3d::is_front))
        .collect();
    let (slot_count, output_slot) = assign_slots(&mut groups, &small);
    let (mb_split, post) = match split {
        Some(x) => {
            let up = upstream(&nodes, x);
            (Some(group_of[x]), groups.iter().map(|g| !up[g.root]).collect())
        }
        None => (None, vec![false; groups.len()]),
    };
    // What each simulation depends on. (Only theirs: a set for every group
    // grows with the square of a film's length.)
    let group_up: Vec<Vec<bool>> = groups
        .iter()
        .map(|g| match g.kind {
            GroupKind::Sim => upstream(&nodes, g.root),
            _ => Vec::new(),
        })
        .collect();
    let overlay = overlays(&nodes);
    let eliminated = doc
        .nodes
        .keys()
        .filter(|id| !index.contains_key(id.as_str()))
        .cloned()
        .collect();
    let mut owner = vec![usize::MAX; nodes.len()];
    for (gi, g) in groups.iter().enumerate() {
        for &m in &g.nodes {
            owner[m] = if owner[m] == usize::MAX || owner[m] == gi {
                gi
            } else {
                SHARED
            };
        }
    }
    Ok(Plan {
        signature: signature(doc, chains),
        links: Links::of(&nodes),
        nodes,
        groups,
        group_of,
        readers: consumers.iter().map(Vec::len).collect(),
        stacked: (0..n)
            .map(|i| stacks.holds(i) && (in_chain[i] || chain_head[i] != usize::MAX))
            .collect(),
        open: (0..n).filter(|&i| !stacks.holds(i) || stacks.is_root(i)).collect(),
        owner,
        slot_count,
        output_slot,
        eliminated,
        mb_split,
        post,
        group_up,
        overlay,
    })
}

/// [`Plan::owner`] of a node several groups evaluate.
pub const SHARED: usize = usize::MAX - 1;

impl Plan {
    /// Whether group `gi` evaluates node `ni`.
    pub fn in_group(&self, gi: usize, ni: usize) -> bool {
        match self.owner[ni] {
            SHARED => self.groups[gi].nodes.contains(&ni),
            o => o == gi,
        }
    }
}

/// Generators that only ever lie over the picture as a texture (grain, a
/// light leak): consumed only as the `fg` of blends.
fn overlays(nodes: &[PlanNode]) -> Vec<bool> {
    let n = nodes.len();
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in nodes.iter().enumerate() {
        for &s in &node.inputs {
            consumers[s].push(i);
        }
    }
    (0..n)
        .map(|i| {
            matches!(nodes[i].def.form, Form::Custom | Form::Gen)
                && nodes[i].inputs.is_empty()
                && !consumers[i].is_empty()
                && consumers[i]
                    .iter()
                    .all(|&c| nodes[c].def.name == "blend" && nodes[c].inputs.first() == Some(&i))
        })
        .collect()
}

/// Nodes `x` depends on, itself included.
fn upstream(nodes: &[PlanNode], x: usize) -> Vec<bool> {
    let mut up = vec![false; nodes.len()];
    let mut stack = vec![x];
    while let Some(i) = stack.pop() {
        if !std::mem::replace(&mut up[i], true) {
            stack.extend(nodes[i].inputs.iter().copied());
        }
    }
    up
}

/// The node whose image already holds every moving layer, when everything
/// after it is a finishing look: color, blur and glow, shaders, still or
/// procedural overlays. With motion blur those run once on the blurred
/// image (as on a camera's exposure). None when there is nothing to gain.
fn finishing_split(nodes: &[PlanNode]) -> Option<usize> {
    let n = nodes.len();
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in nodes.iter().enumerate() {
        for &s in &node.inputs {
            consumers[s].push(i);
        }
    }
    let finishing = |i: usize| {
        let d = nodes[i].def;
        let generator = nodes[i].inputs.is_empty();
        match d.form {
            Form::Map | Form::Blur => true,
            // Filters, and still generators.
            Form::Custom | Form::Gen if !generator || nodes[i].is_static => true,
            // A changing generator is moving content, unless it only ever
            // lies over the picture as a texture (grain, a light leak).
            Form::Custom | Form::Gen => {
                !consumers[i].is_empty()
                    && consumers[i]
                        .iter()
                        .all(|&c| nodes[c].def.name == "blend" && nodes[c].inputs.first() == Some(&i))
            }
            _ => false,
        }
    };
    // It holds every node that is no finishing look: it is the last of them,
    // or reads it. (Each one's upstream nodes are found when it is looked
    // at: a set for every node grows with the square of a film's length.)
    let scene: Vec<usize> = (0..n).filter(|&i| !finishing(i)).collect();
    let Some(&last) = scene.last() else {
        // (Then the first node is as small as any.)
        return (n > 1).then_some(0);
    };
    let mut after = vec![false; n];
    let mut stack = vec![last];
    while let Some(i) = stack.pop() {
        if !std::mem::replace(&mut after[i], true) {
            stack.extend(consumers[i].iter().copied());
        }
    }
    let mut best: Option<(usize, usize)> = None;
    for x in (0..n.saturating_sub(1)).filter(|&x| after[x]) {
        let up = upstream(nodes, x);
        if !scene.iter().all(|&s| up[s]) {
            continue;
        }
        let size = up.iter().filter(|&&u| u).count();
        if best.is_none_or(|(_, b)| size < b) {
            best = Some((x, size));
        }
    }
    best.map(|(x, _)| x)
}

fn build_fused(
    nodes: &[PlanNode],
    materialize: &[bool],
    group_of: &[usize],
    root: usize,
) -> Result<Group, RenderError> {
    // Build a codegen spec of the inlined subtree. Materialized inputs and
    // resources become external texture references.
    let mut spec: Vec<SpecNode> = Vec::new();
    let mut externals: Vec<TexSource> = Vec::new();
    let mut member: Vec<usize> = Vec::new();
    fn ext(externals: &mut Vec<TexSource>, s: TexSource) -> usize {
        externals.iter().position(|e| *e == s).unwrap_or_else(|| {
            externals.push(s);
            externals.len() - 1
        })
    }
    fn walk(
        nodes: &[PlanNode],
        materialize: &[bool],
        group_of: &[usize],
        i: usize,
        spec: &mut Vec<SpecNode>,
        externals: &mut Vec<TexSource>,
        member: &mut Vec<usize>,
    ) -> usize {
        let n = &nodes[i];
        let children = n
            .inputs
            .iter()
            .map(|&s| {
                if materialize[s] {
                    Child::External(ext(externals, TexSource::Group(group_of[s])))
                } else {
                    Child::Node(walk(nodes, materialize, group_of, s, spec, externals, member))
                }
            })
            .collect();
        let resource = ops::uses_resource(n.def).then(|| ext(externals, TexSource::Resource(n.variant.clone())));
        let code = (n.def.form == Form::Custom).then(|| n.variant.clone());
        spec.push(SpecNode {
            def: n.def,
            children,
            resource,
            code,
            tables: n.tables.as_ref().map_or(0, |t| t.len()),
            tag: i,
            gated: n.gated,
        });
        member.push(i);
        spec.len() - 1
    }
    let top = walk(
        nodes,
        materialize,
        group_of,
        root,
        &mut spec,
        &mut externals,
        &mut member,
    );
    // (As its scenes are drawn, where some are drawn in one go.)
    let scenes = nodes.iter().any(|n| n.def.form == Form::Canvas);
    let k = codegen::generate(&spec, top, scenes);
    if k.bindings.len() > MAX_TEXTURES {
        return Err(RenderError::TooManyInputs {
            node: nodes[root].id.clone(),
            count: k.bindings.len(),
        });
    }
    Ok(Group {
        kind: GroupKind::Fused,
        root,
        // Inputs' staticness is folded in by assign_slots.
        is_static: member.iter().all(|&m| nodes[m].is_static),
        nodes: member,
        textures: k.bindings.iter().map(|&b| externals[b].clone()).collect(),
        params: k
            .layout
            .iter()
            .map(|s| match s {
                codegen::Slot::Node(i) => ParamSlot::Node(spec[*i].tag),
                codegen::Slot::Run(r) => ParamSlot::Run(*r),
                codegen::Slot::Value(v) => ParamSlot::Value(*v),
                codegen::Slot::Pad(n) => ParamSlot::Pad(*n),
                codegen::Slot::Origins => ParamSlot::Origins,
            })
            .collect(),
        param_len: k.param_len,
        pad_textures: k.pad_textures,
        runs: k
            .runs
            .iter()
            .map(|r| PlanRun {
                stride: r.stride,
                payload: r.payload,
                layers: r
                    .layers
                    .iter()
                    .map(|l| {
                        let layer = match l.layer {
                            codegen::LayerRef::Gen(g) => codegen::LayerRef::Gen(spec[g].tag),
                            ref t => t.clone(),
                        };
                        (l.kind, spec[l.composite].tag, layer)
                    })
                    .collect(),
            })
            .collect(),
        output: usize::MAX,
        key: k.key,
        body: k.body,
        raster: None,
        stack: None,
        canvas: None,
        coarse: None,
    })
}

/// Assigns texture slots by lifetime. Static group outputs are read on frames
/// where their producer does not run, so they keep dedicated slots. Dynamic
/// outputs share slots once their last reader has run. `small` ones have a
/// texture of their own size and no slot.
fn assign_slots(groups: &mut [Group], small: &[bool]) -> (usize, usize) {
    let n = groups.len();
    // A group is only static if every group it reads is static.
    for g in 0..n {
        let inputs_static = groups[g].textures.iter().all(|t| match t {
            TexSource::Group(s) => groups[*s].is_static,
            TexSource::Resource(_) => true,
        });
        groups[g].is_static &= inputs_static;
    }
    let mut last_use: Vec<usize> = (0..n).collect();
    for g in 0..n {
        for t in &groups[g].textures {
            if let TexSource::Group(s) = t {
                last_use[*s] = last_use[*s].max(g);
            }
        }
    }
    let mut count = 0;
    let mut free: Vec<usize> = Vec::new();
    let mut release_at: Vec<Vec<usize>> = vec![Vec::new(); n];
    let new_slot = |count: &mut usize| {
        *count += 1;
        *count - 1
    };
    for g in 0..n {
        if small[g] {
            continue;
        }
        // 3D passes keep their own slot: with motion blur a still scene is
        // rendered once and read by every sample.
        let slot = if groups[g].is_static || groups[g].kind == GroupKind::Render3D {
            new_slot(&mut count)
        } else {
            free.pop().unwrap_or_else(|| new_slot(&mut count))
        };
        groups[g].output = slot;
        if !groups[g].is_static && groups[g].kind != GroupKind::Render3D && g != n - 1 {
            release_at[last_use[g]].push(slot);
        }
        let released = std::mem::take(&mut release_at[g]);
        free.extend(released);
    }
    (count, groups.last().map(|g| g.output).unwrap_or(0))
}

/// Reorders a valid topological order to keep few intermediates alive at once:
/// at each node, the input with the heaviest subtree is evaluated first, so
/// light branches are produced just before they are consumed (Sethi-Ullman).
fn schedule(doc: &Document, topo: &[NodeId]) -> Vec<NodeId> {
    let mut weight: HashMap<&str, usize> = HashMap::new();
    for id in topo {
        let w = 1 + doc.nodes[id].inputs.values().map(|s| weight[s.as_str()]).sum::<usize>();
        weight.insert(id.as_str(), w);
    }
    let mut out = Vec::with_capacity(topo.len());
    let mut done: HashMap<&str, ()> = HashMap::new();
    let mut stack: Vec<(&str, bool)> = vec![(doc.output.as_str(), false)];
    while let Some((id, expanded)) = stack.pop() {
        if done.contains_key(id) {
            continue;
        }
        if expanded {
            done.insert(id, ());
            out.push(id.to_string());
            continue;
        }
        stack.push((id, true));
        let mut inputs: Vec<&str> = doc.nodes[id].inputs.values().map(String::as_str).collect();
        // Stack is LIFO: push lightest first so the heaviest is expanded first.
        inputs.sort_by_key(|s| weight[s]);
        for s in inputs {
            if !done.contains_key(s) {
                stack.push((s, false));
            }
        }
    }
    out
}

impl Plan {
    /// Human/agent readable description of the plan.
    pub fn describe(&self) -> String {
        let mut s = format!(
            "plan: {} nodes in {} kernels, {} texture slots, output slot {}\n",
            self.nodes.len(),
            self.groups.len(),
            self.slot_count,
            self.output_slot
        );
        for (gi, g) in self.groups.iter().enumerate() {
            let ids: Vec<&str> = g.nodes.iter().map(|&i| self.nodes[i].id.as_str()).collect();
            let tex: Vec<String> = g
                .textures
                .iter()
                .map(|t| match t {
                    TexSource::Group(x) => format!("g{x}"),
                    TexSource::Resource(r) => format!("res:{r}"),
                })
                .collect();
            s += &format!(
                "  g{gi:<3} {:<6} {} -> slot {}{}  [{}]\n",
                match g.kind {
                    GroupKind::Fused => "fused",
                    GroupKind::Blur => "blur",
                    GroupKind::Raster => "raster",
                    GroupKind::Stack => "stack",
                    GroupKind::Canvas => "canvas",
                    GroupKind::Render3D => "3d",
                    GroupKind::Particles => "particles",
                    GroupKind::Sim => "sim",
                },
                if tex.is_empty() {
                    String::new()
                } else {
                    format!("reads {} ", tex.join(","))
                },
                g.output,
                if g.is_static { " static/cached" } else { "" },
                ids.join(" "),
            );
        }
        if let Some(sg) = self.mb_split {
            let post: Vec<String> = (0..self.groups.len())
                .filter(|&g| self.post[g])
                .map(|g| format!("g{g}"))
                .collect();
            s += &format!(
                "  motion blur: samples up to g{sg}; once per frame on the blurred image: {}\n",
                post.join(" ")
            );
        }
        if !self.eliminated.is_empty() {
            s += &format!("  eliminated (unreachable): {}\n", self.eliminated.join(", "));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layered(n: usize, animated: bool) -> Document {
        let anim = r#"{"keys":[{"t":0,"v":[0,0]},{"t":1,"v":[9,9]}]}"#;
        let center = if animated { anim } else { "[4,4]" };
        let mut nodes = format!(r#""s0": {{"op":"shape","params":{{"center":{center}}}}}"#);
        for i in 1..n {
            nodes += &format!(
                r#","s{i}": {{"op":"shape","params":{{"center":{center}}}}}
                ,"o{i}": {{"op":"over","inputs":{{"fg":"s{i}","bg":"{}"}}}}"#,
                if i == 1 {
                    "s0".to_string()
                } else {
                    format!("o{}", i - 1)
                }
            );
        }
        Document::from_json(&format!(
            r#"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"o{}","nodes":{{{nodes}}}}}"#,
            n - 1
        ))
        .unwrap()
    }

    #[test]
    fn layer_stack_fuses_into_one_kernel() {
        let plan = compile(&layered(20, true), None).unwrap();
        assert_eq!(plan.nodes.len(), 39);
        assert_eq!(plan.groups.len(), 1, "{}", plan.describe());
        assert_eq!(plan.slot_count, 1);
    }

    /// `n` layers of `op` (no params), each over the ones before.
    fn stacked(op: &str, n: usize) -> Document {
        let mut nodes = format!(r#""s0": {{"op":"{op}"}}"#);
        for i in 1..n {
            let under = if i == 1 {
                "s0".to_string()
            } else {
                format!("o{}", i - 1)
            };
            nodes +=
                &format!(r#","s{i}": {{"op":"{op}"}},"o{i}": {{"op":"over","inputs":{{"fg":"s{i}","bg":"{under}"}}}}"#);
        }
        Document::from_json(&format!(
            r#"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"o{}","nodes":{{{nodes}}}}}"#,
            n - 1
        ))
        .unwrap()
    }

    fn with_packs(mut d: Document) -> Document {
        d.packs.insert("toys".into(), "1.0.0".into());
        d.load_packs(Arc::new(ultrafast_graph::pack::Store::new(Vec::new())));
        d
    }

    /// Each node is drawn once, and no kernel holds more than `code` of what
    /// films with packs draw, nor more than any film may hold (nor reads more
    /// than `read` pieces drawn apart).
    fn within(plan: &Plan, code: usize, read: usize) {
        for g in &plan.groups {
            let drawn: usize = g.nodes.iter().map(|&i| code_of(plan.nodes[i].def)).sum();
            let size: usize = g.nodes.iter().map(|&i| size_of(plan.nodes[i].def)).sum();
            assert!(
                drawn <= code && size <= BIGGEST && g.textures.len() <= read,
                "{drawn} {size}\n{}",
                plan.describe()
            );
        }
        assert_eq!(
            plan.groups.iter().map(|g| g.nodes.len()).sum::<usize>(),
            plan.nodes.len()
        );
    }

    #[test]
    fn a_kernel_grows_only_so_long_in_films_with_packs() {
        let packed = |shapes: usize| with_packs(layered(shapes, true));
        assert_ne!(signature(&packed(3), None), signature(&layered(3, true), None));
        // Gradients count 3 here, and nothing towards what any film may
        // hold: as many as fit in one, and one more.
        let most = LONGEST / 3;
        assert_eq!(
            compile(&with_packs(stacked("gradient", most)), None)
                .unwrap()
                .groups
                .len(),
            1
        );
        assert_eq!(compile(&stacked("gradient", most + 1), None).unwrap().groups.len(), 1);
        let plan = compile(&with_packs(stacked("gradient", most + 1)), None).unwrap();
        assert_eq!(plan.groups.len(), 2);
        within(&plan, LONGEST, 1);
        for shapes in [LONGEST + 1, 3 * LONGEST, 3000] {
            within(&compile(&packed(shapes), None).unwrap(), LONGEST, 1);
        }
        // What a warp moves stays whole: cut off and stretched, it would be
        // soft.
        let mut waved = with_packs(stacked("gradient", most + 1));
        let wave = serde_json::json!({"op": "wave", "inputs": {"source": waved.output}});
        waved.nodes.insert("w".into(), serde_json::from_value(wave).unwrap());
        waved.output = "w".into();
        assert_eq!(compile(&waved, None).unwrap().groups.len(), 1);
    }

    #[test]
    fn a_kernel_holds_only_so_much_in_any_film() {
        // As many layers as fit in one, and one more (each over counts 2).
        let most = BIGGEST / 2 + 1;
        assert_eq!(compile(&layered(most, true), None).unwrap().groups.len(), 1);
        assert_eq!(compile(&layered(most + 1, true), None).unwrap().groups.len(), 2);
        // A long stack of layers, a chain of colour steps, a wide tree of
        // fills: each is cut, every piece within the size. (The top of the
        // tree reads the four pieces cut just under it.)
        let tints = |n: usize| {
            let mut nodes = r##""t0": {"op":"shape"}"##.to_string();
            for i in 1..=n {
                nodes += &format!(
                    r##","t{i}": {{"op":"tint","params":{{"dark":"#010101"}},"inputs":{{"source":"t{}"}}}}"##,
                    i - 1
                );
            }
            Document::from_json(&format!(
                r#"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"t{n}","nodes":{{{nodes}}}}}"#
            ))
            .unwrap()
        };
        let tree = |n: usize| {
            let mut nodes: Vec<String> = (0..n).map(|i| format!(r#""s{i}": {{"op":"solid"}}"#)).collect();
            let mut layer: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
            let mut k = 0;
            while layer.len() > 1 {
                let mut next = Vec::new();
                for pair in layer.chunks(2) {
                    if let [a, b] = pair {
                        nodes.push(format!(r#""o{k}": {{"op":"over","inputs":{{"fg":"{a}","bg":"{b}"}}}}"#));
                        next.push(format!("o{k}"));
                        k += 1;
                    } else {
                        next.push(pair[0].clone());
                    }
                }
                layer = next;
            }
            Document::from_json(&format!(
                r#"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"{}","nodes":{{{}}}}}"#,
                layer[0],
                nodes.join(",")
            ))
            .unwrap()
        };
        for (doc, kernels, read) in [(layered(3000, true), 24, 1), (tints(1000), 8, 1), (tree(1000), 8, 4)] {
            let plan = compile(&doc, None).unwrap();
            assert!(plan.groups.len() >= kernels, "{}", plan.groups.len());
            within(&plan, usize::MAX, read);
        }
    }

    #[test]
    fn kernels_the_textures_keep_small_are_planned_as_before() {
        // 300 pictures, each over the ones before: a kernel binds 16
        // textures, so the stack is cut every 14 layers, into pieces well
        // within BIGGEST, which then cuts nothing (cutting first, by size, it
        // made three kernels more).
        let mut nodes = r#""p0": {"op":"image","params":{"src":"p0.png"}}"#.to_string();
        for i in 1..300 {
            let under = if i == 1 {
                "p0".to_string()
            } else {
                format!("o{}", i - 1)
            };
            nodes += &format!(
                r#","p{i}": {{"op":"image","params":{{"src":"p{i}.png"}}}},"o{i}": {{"op":"over","inputs":{{"fg":"p{i}","bg":"{under}"}}}}"#
            );
        }
        let doc = Document::from_json(&format!(
            r#"{{"version":1,"format":{{"width":8,"height":8,"fps":30,"duration":1}},"output":"o299","nodes":{{{nodes}}}}}"#
        ))
        .unwrap();
        let plan = compile(&doc, None).unwrap();
        assert_eq!(plan.groups.len(), 22, "{}", plan.describe());
        within(&plan, usize::MAX, MAX_TEXTURES);
    }

    #[test]
    fn shared_nodes_materialize_and_blur_is_a_barrier() {
        let doc = Document::from_json(
            r#"{"version":1,"format":{"width":8,"height":8,"fps":30,"duration":1},"output":"out","nodes":{
            "s": {"op":"shape"},
            "b": {"op":"blur","inputs":{"source":"s"}},
            "m": {"op":"mask","inputs":{"source":"b","matte":"s"}},
            "out": {"op":"transform","inputs":{"source":"m"}}}}"#,
        )
        .unwrap();
        let plan = compile(&doc, None).unwrap();
        // s (2 consumers), b (blur), then m + out fused.
        assert_eq!(plan.groups.len(), 3, "{}", plan.describe());
        assert_eq!(plan.groups[1].kind, GroupKind::Blur);
        assert_eq!(plan.groups[2].nodes.len(), 2);
        for g in &plan.groups {
            for t in &g.textures {
                if let TexSource::Group(s) = t {
                    assert_ne!(plan.groups[*s].output, g.output);
                }
            }
        }
    }

    #[test]
    fn param_values_do_not_change_signature_but_animation_does() {
        let mut a = layered(3, false);
        let s0 = signature(&a, None);
        a.nodes
            .get_mut("s1")
            .unwrap()
            .params
            .insert("size".into(), ultrafast_graph::Param::Number(3.0));
        assert_eq!(signature(&a, None), s0);
        let b = layered(3, true);
        assert_ne!(signature(&b, None), s0);
    }

    /// Whatever op reads it: the plan's other parts take inputs for pictures.
    #[test]
    fn an_object_is_only_read_by_a_3d_pass() {
        let plan = |nodes: serde_json::Value, output: &str| {
            let doc = serde_json::json!({"version": 1, "output": output, "nodes": nodes,
                "format": {"width": 8, "height": 8, "fps": 30, "duration": 1}});
            compile(&Document::from_json(&doc.to_string()).unwrap(), None)
        };
        for object in ops::OPS.iter().filter(|d| d.form == Form::Object) {
            for def in ops::OPS.iter().filter(|d| d.form != Form::Render3D) {
                for port in def.ports {
                    let mut inputs: HashMap<&str, &str> = def.ports.iter().map(|p| (*p, "pic")).collect();
                    inputs.insert(port, "x");
                    let nodes = serde_json::json!({"x": {"op": object.name}, "pic": {"op": "solid"},
                        "n": {"op": def.name, "inputs": inputs}});
                    let e = plan(nodes, "n").unwrap_err();
                    assert!(
                        matches!(&e, RenderError::NotAnImage { node, port: p, .. } if node == "n" && p == port),
                        "{} in {}.{port}: {e}",
                        object.name,
                        def.name
                    );
                }
            }
            let nodes = serde_json::json!({"x": {"op": object.name}, "n": {"op": "render3d", "inputs": {"o": "x"}}});
            assert!(plan(nodes.clone(), "n").is_ok(), "{}", object.name);
            assert!(plan(nodes, "x").is_err(), "{}", object.name);
        }
        // What a group, a timed component or a sequence makes of one is named
        // as the film has it.
        let on = |op: &str, timing: serde_json::Value| {
            let doc = serde_json::json!({"version": 1, "output": "r",
                "format": {"width": 8, "height": 8, "fps": 30, "duration": 1},
                "components": {"card": {"output": "x", "nodes": {"x": {"op": "mesh"}}}},
                "nodes": {"x": {"op": "mesh"}, "r": {"op": "render3d", "inputs": {"o": "g"}},
                    "g": {"op": op, "timing": timing, "inputs": if op == "card" { serde_json::json!({}) } else { serde_json::json!({"source": "x"}) },
                        "items": if op == "sequence" { serde_json::json!([{"id": "a", "source": "x"}]) } else { serde_json::json!([]) }}}});
            let flat = Document::from_json(&doc.to_string()).unwrap().flatten().unwrap();
            compile(&flat.doc, Some(&flat.chains))
        };
        let window = || serde_json::json!({"in": 0.2, "out": 0.8});
        for (op, timing) in [
            ("group", serde_json::json!({})),
            ("group", window()),
            ("card", window()),
            ("sequence", window()),
        ] {
            let e = on(op, timing).unwrap_err().to_string();
            assert!(
                e.starts_with("node `g`: `x` is a 3D object (`mesh`), and `g` makes a picture")
                    && e.contains("its own `timing`"),
                "{op}: {e}"
            );
        }
        // (An untimed component passes it on as it is.)
        assert!(on("card", serde_json::json!({})).is_ok());
        // Not even when a 3D pass shows it too.
        let nodes = serde_json::json!({"x": {"op": "mesh"}, "r": {"op": "render3d", "inputs": {"o": "x"}},
            "t": {"op": "blur", "inputs": {"source": "x"}}, "n": {"op": "over", "inputs": {"fg": "t", "bg": "r"}}});
        let e = plan(nodes, "n").unwrap_err().to_string();
        assert!(
            e.contains("`t` input `source`") && e.contains("`x` is a 3D object"),
            "{e}"
        );
    }
}
