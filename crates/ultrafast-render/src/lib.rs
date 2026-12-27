//! ultrafast renderer: compiles documents into fused GPU plans and executes them.
//!
//! Per frame the renderer: (1) checks the document's structure signature and
//! recompiles the plan only if it changed, (2) packs params for every group
//! into the frame's param arena, (3) skips static groups whose inputs and
//! params are unchanged, (4) dispatches one kernel per group, falling back to
//! tier-0 kernels for groups whose fused kernel is still compiling.
//!
//! Every texture a kernel reads is *placed*: a texture plus the frame
//! position of its top-left texel. Frame-sized intermediates sit at the
//! origin; rasterized paths and text get textures sized to their bounds, so
//! their cost scales with what they cover, not with the frame.

// Engine code: wide kernel and pass signatures and indexed loops over
// parallel arrays are the clearest form here.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop,
    clippy::should_implement_trait
)]

#[cfg(test)]
ultrafast_test_cache::own!();

pub mod autofaces;
mod bench;
pub mod blocks;
mod camera2d;
mod canvas;
pub mod captions;
mod carry;
mod charts;
pub mod code;
pub mod codegen;
mod draw3d;
mod draw_particles;
mod effects;
mod expand;
#[cfg(test)]
mod expand_tests;
mod flat3d;
mod glyph_atlas;
mod hand;
mod helpers;
pub mod images;
mod instances;
pub mod kernels;
pub mod layout;
mod layouts;
pub mod light;
mod looks;
pub mod lottie;
mod moves;
pub mod particles;
pub mod plan;
pub mod pushdown;
mod raster;
pub mod raymarch;
mod reach;
pub mod review;
mod rig;
pub mod scene3d;
mod sim;
pub mod snap;
mod specialize;
pub mod stack;
mod stack_draw;
pub mod svg;
pub mod swarm;
pub mod tables;
mod texture;
pub mod transitions;
mod unseen;

// Text, vector geometry, the face camera and the op vocabulary live in CPU
// crates (tools use them without a GPU), re-exported at
// their old paths.
pub use ultrafast_framing::follow;
pub use ultrafast_geom::{fontfetch, geom, lru, markup};
pub use ultrafast_ops::{builtins, ops, schema};

use bench::Bench;
pub use canvas::{draw_all_on_canvases, gpu_gave_up_on_canvases, try_canvases, try_canvases_with};
use draw3d::scene_key;
pub(crate) use expand::needs_flat;
pub use expand::{Found, laid_out_nodes};
use images::ImageCache;
use kernels::{KernelState, Kernels};
pub use layouts::Layouts;
use layouts::{Laid, Shots};
use ops::ResourceInfo;
use plan::{GroupKind, Plan, TexSource};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use ultrafast_gpu::{
    Bindings, Buffer, BufferBinding, CommandList, Device, GpuError, PixelFormat, Submitted, Texture, TextureDesc,
};
use ultrafast_graph::{Document, DocumentError, NodeId};

#[derive(Debug, thiserror::Error)]
pub enum RenderError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Document(#[from] DocumentError),
    #[error("node `{node}` has unknown op `{op}`")]
    UnknownOp { node: NodeId, op: String },
    #[error("node `{node}` is missing required input `{port}`")]
    MissingPort { node: NodeId, port: String },
    #[error("node `{node}` param `{param}`: {reason}")]
    BadParam {
        node: NodeId,
        param: String,
        reason: String,
    },
    /// A 3D object or a sound where a picture belongs.
    /// (No `port`: what `node` holds.)
    #[error("node `{node}`{}: {reason}", if .port.is_empty() { String::new() } else { format!(" input `{port}`") })]
    NotAnImage { node: NodeId, port: String, reason: String },
    #[error("node `{node}` needs {count} texture inputs in one kernel (max 16)")]
    TooManyInputs { node: NodeId, count: usize },
    #[error("kernel setup failed: {0}")]
    Setup(String),
    /// Curves that can't be drawn, in any film.
    #[error(
        "node `{0}`: its outline is too large to draw (a number beyond 1,000,000,000 px, or more than 32,000,000 lines): draw it smaller, or \
         with a smaller scale"
    )]
    Endless(NodeId),
    /// Shapes of a stack that need more of one buffer than the GPU lets a
    /// kernel read: what is past that would be lost, not drawn. (One that
    /// blurs is drawn a blur step at a time first: this is said when even
    /// that needs too much.)
    #[error(
        "node `{0}` and the shapes drawn with it need {1} MiB in one buffer, and the GPU reads at most {2} MiB of one: draw fewer of them, or \
         with fewer lines"
    )]
    TooMuchAtOnce(NodeId, u64, u64),
    /// This GPU draws no scene in one go: it is drawn layer by layer.
    #[error("scenes are drawn layer by layer on this GPU")]
    NoCanvases,
    /// A frame that doesn't fit in GPU memory, with everything kept from
    /// earlier frames already let go.
    #[error("out of GPU memory at t={t:.3} drawing {what}: {shortage}. {}", advice(.shortage))]
    OutOfMemory {
        /// The layer being drawn ("node `hill`"), or "the frame".
        what: String,
        t: f64,
        shortage: ultrafast_gpu::MemoryShortage,
    },
}

impl RenderError {
    pub fn is_out_of_memory(&self) -> bool {
        match self {
            RenderError::OutOfMemory { .. } => true,
            RenderError::Gpu(e) => e.is_out_of_memory(),
            _ => false,
        }
    }
}

/// What to do about a frame that did not fit.
fn advice(s: &ultrafast_gpu::MemoryShortage) -> &'static str {
    let m = s.memory;
    if m.others() > m.total / 4 && m.others() > m.used {
        "Other programs hold most of the GPU's memory: wait for them, or close them"
    } else {
        "Use fewer --workers or a smaller --size"
    }
}

/// Geometry errors are the render errors of the same name.
impl From<ultrafast_geom::GeomError> for RenderError {
    fn from(e: ultrafast_geom::GeomError) -> Self {
        match e {
            ultrafast_geom::GeomError::BadParam { node, param, reason } => {
                RenderError::BadParam { node, param, reason }
            }
            ultrafast_geom::GeomError::Endless(node) => RenderError::Endless(node),
        }
    }
}

/// Op errors are the render errors of the same name.
impl From<ultrafast_ops::OpsError> for RenderError {
    fn from(e: ultrafast_ops::OpsError) -> Self {
        match e {
            ultrafast_ops::OpsError::UnknownOp { node, op } => RenderError::UnknownOp { node, op },
            ultrafast_ops::OpsError::MissingPort { node, port } => RenderError::MissingPort { node, port },
            ultrafast_ops::OpsError::BadParam { node, param, reason } => RenderError::BadParam { node, param, reason },
        }
    }
}

/// How [`Renderer::render_readback`] hands a frame back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Readback {
    /// sRGB RGBA8.
    Srgb8,
    /// sRGB-encoded RGBA half floats, for 10-bit codecs.
    SrgbHalf,
    /// Linear RGBA half floats (EXR); straight alpha, as encoders that
    /// premultiply take it.
    LinearHalf,
}

/// How the renderer treats kernels that are still compiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Never stall: use tier-0 fallbacks and placeholders while compiling or
    /// loading. For live preview.
    Live,
    /// Wait for every fused kernel and resource. Deterministic; for export.
    Exact,
}

/// What one frame cost and how it was produced.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameReport {
    pub replanned: bool,
    pub kernels_run: usize,
    pub groups_cached: usize,
    /// Groups skipped because nothing they feed is visible at this time.
    pub groups_skipped: usize,
    /// Groups rendered with tier-0 kernels because their fused kernel was
    /// still compiling.
    pub groups_fallback: usize,
    /// Ops of those groups that have no tier-0 kernel (custom shaders,
    /// particles): left out until their fused kernel is ready, so a frame
    /// with any is not whole yet.
    pub ops_left_out: usize,
    /// Simulation steps taken, and frames rendered only to bring
    /// simulations up to this one (after a seek).
    pub sim_steps: usize,
    pub sim_catchup_frames: usize,
    /// Motion blur: samples taken this frame (1 when nothing moved), the
    /// group up to which they were taken, and how many groups up to it read
    /// nothing moving and ran once instead.
    pub mb_samples: u32,
    pub mb_split: usize,
    pub mb_once: usize,
    /// Motion blur: textures the frame holds until it is done (an average
    /// of each sampled group a later group reads, and a texture of its own
    /// for each group that runs once and is read by sampled ones).
    pub mb_held: usize,
    /// Images still decoding and videos whose frame for this time was not
    /// decoded yet (live mode draws what it has): a later frame at the same
    /// time will differ, so a paused player draws again.
    pub media_pending: usize,
    /// The frame ran out of GPU memory at first, and fit once everything
    /// kept from earlier frames was let go (or other programs had freed
    /// some; see [`Renderer::set_memory_wait`]).
    pub retried: bool,
    /// The frame was drawn layer by layer: drawn in one go, its scene needs
    /// more than the GPU has.
    pub by_layer: bool,
    pub cpu_encode_ms: f64,
    pub plan_ms: f64,
    /// Of `cpu_encode_ms`, handing the GPU pieces of a long frame while it
    /// was recorded: the driver holds them while the GPU is far behind, so
    /// this is waiting for the GPU rather than work.
    pub handing_ms: f64,
    /// Handing the frame's commands to the GPU (a long list waits there for
    /// the GPU to take it in).
    pub submit_ms: f64,
}

/// A problem tied to a node that does not stop rendering (bad shader code,
/// missing image). Agents read these to fix their documents.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostic {
    pub node: NodeId,
    pub message: String,
}

impl Diagnostic {
    /// "warning" for parts of an imported file ultrafast leaves out and for
    /// text that renders but not all of it shows, "error" for problems that
    /// stop a node from rendering.
    pub fn severity(&self) -> &'static str {
        if ["lottie: ", "svg: ", "text: "]
            .iter()
            .any(|p| self.message.starts_with(p))
        {
            "warning"
        } else {
            "error"
        }
    }
}

/// Why a text's keyed `reveal` never shows all of it, if it doesn't: its
/// keys stop below the glyphs it has (a typewriter keyed for a shorter
/// text, then edited or filled from a CSV row with a longer one).
fn reveal_falls_short(node: &ultrafast_graph::Node, units: usize) -> Option<String> {
    let Some(ultrafast_graph::Param::Animated { keys, .. }) = node.params.get("reveal") else {
        return None;
    };
    let most = keys
        .iter()
        .filter_map(|k| k.v.first().copied())
        .fold(f64::NEG_INFINITY, f64::max);
    let softness = match node.params.get("reveal_softness") {
        Some(ultrafast_graph::Param::Number(s)) => s.max(1e-3),
        _ => 1.0,
    };
    // Glyph i shows fully once the reveal reaches i + softness.
    let needed = units as f64 - 1.0 + softness;
    if units == 0 || !most.is_finite() || most >= needed - 1e-6 {
        return None;
    }
    let shown = ((most - softness + 1.0).max(0.0).floor() as usize).min(units);
    let fmt = |v: f64| format!("{}", (v * 100.0).round() / 100.0);
    Some(format!(
        "text: its `reveal` keys stop at {}, so the last {} of its {units} glyphs never show in full: key it up to {}",
        fmt(most),
        units - shown,
        fmt(needed)
    ))
}

/// The final image of a frame, handed to [`Renderer::submit_frame_with`]
/// callbacks so they can consume it in the same command buffer.
pub struct FrameOutput<'a> {
    pub list: &'a mut CommandList,
    pub kernels: &'a Kernels,
    pub texture: &'a Texture,
    /// Frame position of the texture's top-left texel.
    pub origin: [f32; 2],
    /// Frame header (time, frame, width, height) for kernel params.
    pub header: [f32; 4],
}

/// How a frame maps onto the textures it renders into: `px` frame pixels
/// per device texel (1 at the document's own size, 0.5 for twice its
/// size) and the device size. Everything in a document stays in frame
/// pixels; only texture sizes and texel steps follow the view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct View {
    pub px: f32,
    pub w: u32,
    pub h: u32,
}

impl View {
    /// The document at its own size.
    pub fn native(doc: &Document) -> View {
        View {
            px: 1.0,
            w: doc.format.width,
            h: doc.format.height,
        }
    }

    /// The document drawn at `w` x `h`: one texel step for both axes, the
    /// finer of the two, so every texel is inside the frame.
    pub fn sized(doc: &Document, size: Option<(u32, u32)>) -> View {
        let (fw, fh) = (doc.format.width.max(1), doc.format.height.max(1));
        match size {
            Some((w, h)) if (w, h) != (fw, fh) && w > 0 && h > 0 => View {
                px: 1.0 / (w as f32 / fw as f32).max(h as f32 / fh as f32),
                w,
                h,
            },
            _ => View::native(doc),
        }
    }
}

/// A texture positioned in the frame.
#[derive(Clone)]
struct Placed {
    tex: Texture,
    origin: [f32; 2],
    /// Frame px per texel: 1, or more for a blur kept at the reduced
    /// resolution it was computed at (the kernels reading it sample it).
    scale: f32,
}

/// Textures of one size that nothing uses any more, those given back longest
/// ago first.
#[derive(Default)]
struct Free {
    all: VecDeque<Texture>,
    /// The last so many of them were used in the frame that is being recorded.
    warm: usize,
}

struct TexturePool {
    free: HashMap<TextureDesc, Free>,
    max_free_per_desc: usize,
    /// Bytes held in free lists, and the most they may hold: raster
    /// textures come in many sizes, so a per-size count alone is unbounded.
    free_bytes: u64,
    max_free_bytes: u64,
    /// When each size was last leased or given back: a full pool lets go
    /// of the sizes nothing has asked for longest (type that grew past a
    /// size, last week's shot) to keep the ones every frame uses.
    clock: u64,
    last_used: HashMap<TextureDesc, u64>,
    /// What it said after each of the last [`IDLE`] frames: what nothing has
    /// asked for since then goes, too. (A layer that grows, or a blur that
    /// spreads, needs other sizes in every frame and none of them again: those
    /// would fill the pool, in every export.)
    frames: VecDeque<u64>,
    /// The layers' textures this frame gave back as soon as nothing more
    /// read them (see [`Early`]): kept for the next frame past the limits
    /// above, as they were kept by their layers before, so it draws into
    /// them rather than making them all again while the frames in flight
    /// still hold these.
    early: std::collections::HashSet<usize>,
    /// Those of the free textures that a layer gave back: one a whole frame
    /// went by without goes, as a layer's own texture did once no frame
    /// drew it (what the pool holds would otherwise keep a burst of layers
    /// in every frame after it).
    from_layers: std::collections::HashSet<usize>,
    /// While a frame is recorded: what it gives back is kept whatever the
    /// limits above, which [`TexturePool::trim`] applies once it is done.
    /// Its commands keep every texture they use alive until the GPU has
    /// run them, so letting go of one would free nothing yet, while kept,
    /// the rest of the frame uses it again (motion blur draws the same
    /// layers once a sample).
    in_frame: bool,
    /// What this frame may take where what is drawn side by side needs memory
    /// of its own ([`Renderer::set_apart`]). Here: what is drawn into a texture
    /// that the frame used before waits until that is done, so as long as those
    /// that lie here ([`Free::warm`]) come to no more bytes, it gets a new one.
    apart: u64,
    warm_bytes: u64,
}

fn tex_bytes(d: TextureDesc) -> u64 {
    d.width as u64 * d.height as u64 * d.format.bytes_per_pixel() as u64
}

/// Frames for which the pool keeps textures of a size that nothing asks for.
const IDLE: usize = 8;

impl TexturePool {
    fn lease(&mut self, device: &Device, desc: TextureDesc) -> Result<Texture, GpuError> {
        self.clock += 1;
        self.last_used.insert(desc, self.clock);
        let bytes = tex_bytes(desc);
        let found = self.free.get_mut(&desc);
        let warm = found.as_ref().is_some_and(|f| f.warm > 0 && f.warm == f.all.len());
        if warm
            && self.warm_bytes + bytes <= self.apart
            && let Ok(t) = device.create_texture(desc)
        {
            return Ok(t);
        }
        match found.and_then(|f| {
            f.warm -= warm as usize;
            f.all.pop_front()
        }) {
            Some(t) => {
                self.free_bytes -= bytes;
                self.warm_bytes -= if warm { bytes } else { 0 };
                self.from_layers.remove(&t.id());
                Ok(t)
            }
            None => device.create_texture(desc).or_else(|e| {
                // Out of memory with textures of other sizes waiting here.
                if !e.is_out_of_memory() || self.free.is_empty() {
                    return Err(e);
                }
                self.clear();
                device.create_texture(desc)
            }),
        }
    }

    /// Gives back a layer's texture once nothing more reads it this frame
    /// (see [`TexturePool::early`]).
    fn give_back_early(&mut self, tex: Texture) {
        self.early.insert(tex.id());
        self.from_layers.insert(tex.id());
        self.give_back(tex);
    }

    /// Lets go of every free texture.
    fn clear(&mut self) {
        self.from_layers.clear();
        self.free.clear();
        self.last_used.clear();
        self.free_bytes = 0;
        self.warm_bytes = 0;
    }

    fn give_back(&mut self, tex: Texture) {
        let desc = tex.desc();
        let bytes = tex_bytes(desc);
        if !self.in_frame
            && (bytes > self.max_free_bytes
                || self
                    .free
                    .get(&desc)
                    .is_some_and(|f| f.all.len() >= self.max_free_per_desc))
        {
            return;
        }
        self.clock += 1;
        self.last_used.insert(desc, self.clock);
        if !self.in_frame && !self.make_room(bytes, Some(desc)) {
            return;
        }
        let f = self.free.entry(desc).or_default();
        f.all.push_back(tex);
        self.free_bytes += bytes;
        if self.in_frame {
            f.warm += 1;
            self.warm_bytes += bytes;
        }
    }

    /// Drops the sizes asked for least recently (but `keep`) until `bytes`
    /// more fit. False when they don't.
    fn make_room(&mut self, bytes: u64, keep: Option<TextureDesc>) -> bool {
        while self.free_bytes + bytes > self.max_free_bytes {
            let Some(old) = self
                .free
                .iter()
                .filter(|(d, f)| !f.all.is_empty() && Some(**d) != keep)
                .min_by_key(|(d, _)| self.last_used.get(*d).copied().unwrap_or(0))
                .map(|(d, _)| *d)
            else {
                return false;
            };
            let list = &mut self.free.get_mut(&old).unwrap().all;
            while self.free_bytes + bytes > self.max_free_bytes && list.pop_back().is_some() {
                self.free_bytes -= tex_bytes(old);
            }
            if list.is_empty() {
                self.free.remove(&old);
                self.last_used.remove(&old);
            }
        }
        true
    }

    /// The frame is recorded: back to the limits, the sizes used last kept.
    fn trim(&mut self) {
        self.in_frame = false;
        self.warm_bytes = 0;
        for f in self.free.values_mut() {
            f.warm = 0;
            while f.all.len() > self.max_free_per_desc {
                let t = f.all.pop_back().unwrap();
                self.free_bytes -= tex_bytes(t.desc());
            }
        }
        let early = std::mem::take(&mut self.early);
        let mut again = 0;
        let stale = |t: &Texture| self.from_layers.contains(&t.id()) && !early.contains(&t.id());
        let mut gone = Vec::new();
        for f in self.free.values_mut() {
            f.all.retain(|t| match stale(t) {
                true => {
                    gone.push(t.id());
                    self.free_bytes -= tex_bytes(t.desc());
                    false
                }
                false => {
                    if early.contains(&t.id()) {
                        again += tex_bytes(t.desc());
                    }
                    true
                }
            });
        }
        for id in gone {
            self.from_layers.remove(&id);
        }
        self.frames.push_back(self.clock);
        if self.frames.len() > IDLE
            && let Some(then) = self.frames.pop_front()
        {
            self.last_used.retain(|_, at| *at > then);
            for (d, f) in &mut self.free {
                if !self.last_used.contains_key(d) {
                    self.free_bytes -= tex_bytes(*d) * f.all.len() as u64;
                    for t in f.all.drain(..) {
                        self.from_layers.remove(&t.id());
                    }
                }
            }
        }
        self.free.retain(|_, f| !f.all.is_empty());
        let most = self.max_free_bytes;
        self.max_free_bytes = most + again;
        self.make_room(0, None);
        self.max_free_bytes = most;
    }
}

type StaticKey = (Vec<f32>, Vec<usize>);

#[derive(Default)]
struct Profiler {
    pending: Vec<(String, Submitted)>,
    totals: HashMap<String, (f64, u32)>,
}

/// An element under a point of the frame ([`Renderer::pick`]).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Picked {
    /// The document node it belongs to (edit this one).
    pub node: String,
    pub op: String,
    /// The node that drew it (inside a component or block: `node/...`).
    pub part: String,
    /// Frame px [x0, y0, x1, y1].
    pub bounds: [f32; 4],
}

/// An element on screen ([`Renderer::visible`]).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Visible {
    #[serde(flatten)]
    pub element: Picked,
    /// What it reads, for text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// Where a document's GPU time goes ([`Renderer::profile_frames`]).
#[derive(Debug, Clone, serde::Serialize)]
pub struct ProfileReport {
    pub frames: u64,
    pub from: f64,
    pub gpu_ms_per_frame: f64,
    /// Most expensive first.
    pub groups: Vec<GroupShare>,
    /// Work outside groups: motion-blur averaging, output conversion.
    pub rest_ms_per_frame: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct GroupShare {
    /// The group's kind and the nodes it renders.
    pub group: String,
    pub ms_per_frame: f64,
    pub share: f64,
    /// Motion-blur samples run groups several times a frame.
    pub runs_per_frame: f64,
}

/// What one render group cost on the GPU while profiling.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GroupCost {
    /// The group's kind and the nodes it renders.
    pub group: String,
    /// Total GPU milliseconds.
    pub ms: f64,
    /// Times it ran (motion blur samples run groups several times a frame).
    pub runs: u32,
}

struct Active {
    plan: Plan,
    /// Frame-sized group outputs. A slot gets a texture the first time a
    /// live group needs it and gives it back when unused slots outgrow the
    /// memory budget (long films plan thousands of slots; a frame touches
    /// a few). Non-resident slots hold the placeholder.
    slots: Vec<Texture>,
    resident: Vec<bool>,
    /// Frame each slot was last needed in.
    slot_used: Vec<u64>,
    /// Groups writing each slot (their caches die with its texture).
    slot_groups: Vec<Vec<usize>>,
    slot_desc: TextureDesc,
    /// The view the slots are sized for.
    view: View,
    /// The fonts its text is set in (see [`geom::Fonts::changes`]).
    fonts: u64,
    /// Frame each group was last live in (cold raster textures are given
    /// back under the same budget).
    group_used: Vec<u64>,
    /// For static groups: params and input identities of the last run.
    cache: Vec<Option<StaticKey>>,
    /// Bounds-sized output textures of raster groups.
    raster: Vec<Option<Placed>>,
    /// What each raster group last drew (geometry and paint) and each canvas
    /// group, so what holds still is not drawn again.
    drawn: Vec<u64>,
    /// The same of canvas groups, whether they still hold it or not.
    shown: Vec<u64>,
    /// Fused groups that only pass an earlier group's output through at
    /// the current time (inactive layers, empty foregrounds) show it
    /// directly instead of copying it.
    alias: Vec<Option<usize>>,
    /// Groups whose `raster` entry is another group's texture shown as it is
    /// (an inactive blur passing its source through): not theirs to reuse
    /// or return to the pool.
    borrowed: Vec<bool>,
    /// Where each group's output can be non-transparent (frame px), as the
    /// last pass that ran it found.
    bounds: Vec<ops::Rect>,
    /// Per blur group and per group of a vector layer, copies or particles: the
    /// fused groups reading it, when every reader can sample it at whatever
    /// resolution it is drawn at (fused groups outside their loops, and blurs);
    /// None when it must have the view's.
    low_readers: Vec<Option<Vec<usize>>>,
    /// How finely each of these but the blurs was drawn last, and in which frame
    /// (its motion-blur samples share that).
    fine: Vec<(u64, f64)>,
    /// Where each group drew anything when it was drawn last (frame px): it is
    /// taken to be as large whether it was kept or not, so what reads it comes
    /// out the same.
    filled: Vec<ops::Rect>,
}

/// Groups that always draw into a texture of their own size, never a slot
/// (unless they are what the frame shows).
fn draws_apart(g: &plan::Group) -> bool {
    matches!(
        g.kind,
        GroupKind::Raster | GroupKind::Blur | GroupKind::Particles | GroupKind::Canvas
    )
}

/// Groups that draw into a texture of their own size when that is much less
/// than the frame's, and into their slot when not: it is known only as they
/// are drawn.
fn may_draw_apart(g: &plan::Group) -> bool {
    g.kind == GroupKind::Fused && g.coarse.is_none()
}

/// When the textures of a pass's vector layers and blurs are given back:
/// once the last group reading them (or reading what shows them as they
/// are) has run, rather than when the frame is done. A frame of many large
/// layers (a camera close on a crowd) then holds a few at a time.
struct Early {
    /// Per group: the last group that reads it, or what shows it as it is
    /// (`usize::MAX`: kept, the pass's output or read by none).
    until: Vec<usize>,
    /// Per group: those whose `until` was this group when it was set.
    at: Vec<Vec<usize>>,
    /// Per group: drawn again in this pass because what it shows changed,
    /// so the next frame draws it again too: what it holds is kept for
    /// nothing (the pool keeps the texture itself for the next frame).
    changes: Vec<bool>,
    /// Per group: the group whose texture it holds, showing it as it is.
    shows: Vec<Option<usize>>,
    /// Per group: its texture was given back in this pass.
    gone: Vec<bool>,
}

/// The bytes of a group's texture of its own (none when it shows
/// another's).
fn own_bytes(raster: &[Option<Placed>], borrowed: &[bool], g: usize) -> u64 {
    match (&raster[g], borrowed[g]) {
        (Some(p), false) => tex_bytes(p.tex.desc()),
        _ => 0,
    }
}

/// GPU memory a renderer holds from earlier frames ([`Renderer::keeps`]), in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Keeps {
    /// Layers that neither the last frame nor the one before it drew.
    pub unused: u64,
    /// The buffers its kernels work in: as large as any frame needed them yet.
    pub work: u64,
}

/// What the groups of a frame keep for the next one though nothing more reads it
/// in theirs.
#[derive(Default)]
struct Keeping {
    groups: HashSet<usize>,
    /// The bytes of all of it, and how many it may come to. (What a frame takes
    /// besides doesn't count: a large scene draws more than that anew each time,
    /// and has hundreds of small pictures that never change.)
    bytes: u64,
    most: u64,
}

impl Keeping {
    /// Whether group `s` keeps the `bytes` it holds: while there is room.
    fn keeps(&mut self, s: usize, bytes: u64) -> bool {
        if self.groups.contains(&s) {
            return true;
        }
        let fits = self.bytes + bytes <= self.most;
        if fits {
            self.groups.insert(s);
            self.bytes += bytes;
        }
        fits
    }
}

impl Early {
    fn of(plan: &Plan, out: usize) -> Early {
        let ng = plan.groups.len();
        let mut until = vec![usize::MAX; ng];
        for (k, g) in plan.groups.iter().enumerate() {
            for ts in &g.textures {
                if let TexSource::Group(s) = *ts
                    && s < ng
                {
                    until[s] = match until[s] {
                        usize::MAX => k,
                        u => u.max(k),
                    };
                }
            }
        }
        until[out.min(ng - 1)] = usize::MAX;
        let mut at = vec![Vec::new(); ng];
        for (s, &u) in until.iter().enumerate() {
            if u < ng {
                at[u].push(s);
            }
        }
        Early {
            until,
            at,
            changes: vec![false; ng],
            shows: vec![None; ng],
            gone: vec![false; ng],
        }
    }

    /// Group `gi` shows `src` as it is (`borrows`: by holding its texture):
    /// what reads `gi` reads the texture `src`, or what `src` shows, holds.
    /// `later`: a later phase of a motion-blurred frame reads `gi`, or what
    /// draws all samples at once does, so that texture lasts until the pass is
    /// done (they ask for `gi`: that it is `src`'s texture shows nowhere else).
    fn reads_through(&mut self, src: usize, gi: usize, borrows: bool, later: bool, alias: &[Option<usize>]) {
        if borrows {
            self.shows[gi] = Some(src);
        }
        let u = match later {
            true => usize::MAX,
            false => self.until[gi],
        };
        let mut f = Some(src);
        while let Some(g) = f {
            if self.until[g] != usize::MAX && (u == usize::MAX || u > self.until[g]) {
                self.until[g] = u;
                if u < self.at.len() {
                    self.at[u].push(g);
                }
            }
            f = alias[g].or(self.shows[g]);
        }
    }
}

/// A motion-blurred frame's schedule, for the passes that run it.
struct MbFrame {
    /// Per group: read by a group of a later phase, so what it makes must
    /// last until then (no showing a slot another group may write first).
    crosses: Vec<bool>,
    /// Per group: runs once and crosses, and other groups write its slot while
    /// it is still read: it draws into a texture of its own.
    pinned: Vec<bool>,
    /// The shutter's span (seconds): particles drawn once blur themselves
    /// along their paths over it.
    span: f64,
    /// Per node, whether it moves ([`Renderer::moving_nodes`]).
    moving: Arc<Vec<bool>>,
    /// Per group: when it is drawn: in which phase ([`mb_phases`]), and how many
    /// times if not at every sample ([`carry::Carry`]).
    turn: Vec<(u32, usize)>,
}

/// What some groups of a wave showed at each of its samples.
#[derive(Default)]
struct Kept {
    samples: HashMap<usize, Vec<Placed>>,
    /// Textures that are the pool's again once that is read.
    back: Vec<Texture>,
}

/// One sampled group's average across a frame's samples.
struct MbAccum {
    /// Running sum (newest, spare) of large outputs: over the frame and
    /// wherever else they are read, or where they are drawn elsewhere than
    /// the frame.
    sum: Option<(Texture, Texture)>,
    /// The texels of the view's grid the sum covers.
    cover: [i64; 4],
    /// Copies of bounds-sized outputs, summed over their union at the end.
    stash: Vec<Placed>,
    /// Union of the samples' content bounds.
    bounds: ops::Rect,
}

impl Default for MbAccum {
    fn default() -> Self {
        MbAccum {
            sum: None,
            stash: Vec::new(),
            bounds: ops::EMPTY,
            cover: [0; 4],
        }
    }
}

/// What is known of every plan node for as long as the document stays as it
/// is: looked up once, not by name in every frame.
#[derive(Default)]
struct Facts {
    /// The document and plan they are of.
    seen: Option<(u64, u64, u64)>,
    fades: Vec<Fades>,
    /// The opacities that change.
    opacities: Vec<ultrafast_graph::Param>,
    /// A param of it that can move what it draws is animated.
    moves: Vec<bool>,
}

/// When a node's `opacity` is 0, so that nothing of it shows.
#[derive(Clone, Copy)]
enum Fades {
    Never,
    Always,
    /// When this one of [`Facts::opacities`] is.
    While(u32),
}

impl Facts {
    fn of(plan: &Plan, doc: &Document, seen: Option<(u64, u64, u64)>) -> Self {
        let mut f = Facts {
            seen,
            fades: Vec::with_capacity(plan.nodes.len()),
            opacities: Vec::new(),
            moves: Vec::with_capacity(plan.nodes.len()),
        };
        for pn in &plan.nodes {
            let node = doc.nodes.get(&pn.id);
            let opacity = match pn.def.name {
                "over" | "blend" | "opacity" | "path" | "text" => node.and_then(|n| n.params.get("opacity")),
                _ => None,
            };
            f.fades.push(match opacity {
                Some(p) if p.is_animated() => {
                    f.opacities.push(p.clone());
                    Fades::While(f.opacities.len() as u32 - 1)
                }
                Some(p) if is_zero(p, 0.0) => Fades::Always,
                _ => Fades::Never,
            });
            let mut params = node.into_iter().flat_map(|n| &n.params);
            f.moves.push(params.any(|(k, p)| p.is_animated() && can_move(pn, k)));
        }
        f
    }

    /// Whether node `i` hides itself at the frame's time `t` and at all of
    /// `times`. None: it does not at `t`, whatever it does at the others.
    fn hides(&self, plan: &Plan, i: usize, t: f64, times: &[f64]) -> Option<bool> {
        match self.fades[i] {
            Fades::Never => None,
            Fades::Always => Some(true),
            Fades::While(k) => {
                let p = &self.opacities[k as usize];
                let none = |at: f64| is_zero(p, local_time(&plan.nodes[i], At { t: at, frame: t }).0);
                none(t).then(|| times.iter().all(|&at| none(at)))
            }
        }
    }
}

/// Whether a change of its param `k` can move what a node draws. (A counter's
/// number or decoding text changes glyphs, not position.)
fn can_move(pn: &plan::PlanNode, k: &str) -> bool {
    k != "number" && k != "scramble" && !schema::moves_nothing(pn.def.name, k)
}

/// Whether the first number of a param is 0 at local time `t`.
fn is_zero(p: &ultrafast_graph::Param, t: f64) -> bool {
    let mut v = [1.0];
    p.eval_to(t, &mut v).is_some_and(|n| n > 0) && v[0] == 0.0
}

/// Which groups a pass over the plan runs, and what it returns.
#[derive(Default, Clone, Copy)]
struct Pass<'a> {
    /// Only these groups (default: every group that reaches the output now).
    only: Option<&'a [bool]>,
    /// The group whose output the pass returns (default: the last).
    target: Option<usize>,
    /// Groups whose outputs were replaced outside the pass.
    changed: &'a [usize],
    /// Keep the bounds earlier passes this frame found for the groups this
    /// one does not run (motion blur's samples read what its once-a-frame
    /// pass made).
    keep_bounds: bool,
}

/// What is planned and kept of a document laid out one way, while it is drawn
/// the other way (see [`Renderer::set_whole`]).
#[derive(Default)]
struct Other {
    active: Option<Active>,
    seen_revision: Option<(u64, u64)>,
    laid: Option<((u64, u64), Arc<Laid>)>,
    facts: Arc<Facts>,
}

pub struct Renderer {
    device: Device,
    /// Shared with the other renderers made with them, or beside this one.
    kernels: Arc<Kernels>,
    active: Option<Active>,
    seen_revision: Option<(u64, u64)>,
    pool: TexturePool,
    images: ImageCache,
    placeholder: Texture,
    export: Option<Texture>,
    mode: Mode,
    diagnostics: Vec<Diagnostic>,
    scratch: Vec<f32>,
    ran: Vec<bool>,
    /// Per-group GPU timing: each group submitted on its own (see
    /// [`Renderer::set_profiling`]).
    profile: Option<Profiler>,
    /// ULTRAFAST_NO_SKIP: draw every live group every time (a reference for
    /// checking that skipped work was really redundant).
    no_skip: bool,
    /// ULTRAFAST_NO_FRAMED: rasterize off-frame content even when nothing reads
    /// it (a reference for checking [`Renderer::needs`]).
    no_framed: bool,
    /// Layers keep their textures to the end of the frame, for what looks at
    /// them once it is drawn (the review's text probes).
    keep_layers: bool,
    /// The groups whose textures the frame being drawn gave back as soon as
    /// nothing more read them, and their bytes (see [`Early`]).
    freed: Vec<(usize, u64)>,
    /// Per group, this frame: where its output may be read (frame px; see
    /// [`reach::Reach::needs`]), or None for anywhere. Empty until the frame's
    /// times are known.
    needs: reach::Reach,
    /// Exact renders wait for a group's fused kernel (default); without,
    /// groups whose ops all have tier-0 kernels render op by op while it
    /// compiles (a new look starts at once; see `set_wait_for_fused`).
    wait_fused: bool,
    /// Groups run op by op where they can, and nothing is compiled for them
    /// (see [`Renderer::set_op_by_op`]).
    op_by_op: bool,
    fonts: geom::Fonts,
    /// The document text is set for, if it needs no laying out.
    plain: Option<layouts::Which>,
    base_dir: PathBuf,
    /// The geometry of each node as last placed, with its key.
    geometry: HashMap<NodeId, (u64, Arc<geom::Geometry>)>,
    /// The outlines of each node it is placed from, and their cuts: see
    /// [`Renderer::geometry_as`].
    built: HashMap<NodeId, Vec<raster::Built>>,
    /// Keys worked out while a frame is drawn.
    keys: raster::Keys,
    /// How many outlines were ever worked out, and how many were cut into
    /// lines (see [`Renderer::outlines_made`]).
    made: u64,
    cuts: u64,
    bounds: HashMap<NodeId, [f32; 4]>,
    /// Where the coverage of single shapes is added up.
    acc: Bench,
    /// See [`Renderer::set_apart`].
    apart: u64,
    videos: HashMap<NodeId, VideoState>,
    /// The document laid out.
    laid: Option<((u64, u64), Arc<Laid>)>,
    /// What others who draw the film laid out, too.
    layouts: Option<Arc<Layouts>>,
    /// What is wrong with a film that is looked through now.
    found: Option<Found>,
    /// The fonts the document names (see [`Renderer::set_doc_fonts`]).
    doc_fonts: geom::DocFonts,
    /// Where swarm particles settle, by the shape they form.
    swarm_homes: HashMap<u64, Arc<Vec<[f32; 2]>>>,
    three: Option<Three>,
    /// Ping-pong accumulation targets for motion blur.
    accum: Option<(Texture, Texture)>,
    /// Color glyph (emoji) bitmaps, created on first use.
    glyph_atlas: Option<glyph_atlas::GlyphAtlas>,
    diff_buf: Option<Buffer>,
    /// Particle pipelines (over, add), the sequential index buffer, and a
    /// white 1x1 fallback sprite.
    sprites: Option<(
        ultrafast_gpu::DrawPipeline,
        ultrafast_gpu::DrawPipeline,
        Buffer,
        Texture,
    )>,
    /// Decoded video frames referenced by in-flight GPU work, by frame number.
    retained: VecDeque<(u64, Arc<ultrafast_media::VideoFrame>)>,
    /// Seconds spent waiting for decoded video frames, and for images an
    /// exact render needs (decode and upload).
    media_wait: f64,
    /// Media not ready for the frame being encoded (see FrameReport::media_pending).
    media_pending: usize,
    image_wait: f64,
    frame_no: u64,
    /// Simulation state by node.
    sims: HashMap<NodeId, sim::SimState>,
    /// What laying documents out keeps.
    kept: expand::Kept,
    /// What is kept for stacks of shapes.
    stacks: stack_draw::Stacks,
    /// The scenes that are drawn in one go.
    canvases: canvas::Canvases,
    /// The copies the frame before showed.
    copies: instances::Copies,
    /// Every layer stays a node of its own (see [`Renderer::set_whole`]).
    whole: bool,
    /// What is planned for the other way.
    other: Other,
    /// Frames are drawn that way until other shots are: whole scenes in one
    /// go don't fit into the GPU's memory.
    layered: bool,
    /// Nobody else draws the film (see [`Renderer::set_alone`]).
    alone: bool,
    facts: Arc<Facts>,
    /// The frame being rendered (motion-blur samples share it).
    frame_t: f64,
    /// While rendering motion-blur samples: (sample, samples, frame time,
    /// shutter seconds).
    mb_sample: Option<(u32, u32, f64, f64)>,
    /// Sample everything every frame (reference renders; ULTRAFAST_MB_FULL=1).
    mb_full: bool,
    /// Most averages (and pinned textures) a motion-blurred frame holds.
    mb_hold: usize,
    /// The motion-blurred frame being encoded, its sampled groups' averages,
    /// and textures it used that go back to the pool next frame.
    mb_frame: Option<MbFrame>,
    mb_acc: Vec<Option<MbAccum>>,
    mb_release: Vec<Texture>,
    /// What groups showed that are drawn a few times in that frame, and while
    /// they are the instants of that ([`carry::Carry`]).
    mb_pieces: HashMap<usize, Vec<Placed>>,
    mb_times: Option<Arc<[f64]>>,
    /// Where the groups that are drawn at several of its instants may show
    /// anything at any of them (frame px); of no others.
    mb_spots: Vec<Option<ops::Rect>>,
    /// The group being encoded (what an allocation that fails was for).
    encoding: Option<usize>,
    /// How long a frame waits for other programs to free GPU memory.
    memory_wait: std::time::Duration,
    /// Motion blur turned off (a player while it plays: one sample a frame).
    mb_off: bool,
    /// Bytes of resident slot textures before unused ones are given back.
    slot_budget: u64,
    /// What they keep from frame to frame of what they drew.
    keeping: Keeping,
    /// What the program held as the last frame began, while a film is held to
    /// a limit of memory (see [`Renderer::room_near_limit`]).
    held_at: Option<u64>,
    /// The most the program held more as a frame began than as the one before
    /// it began, since the document was planned.
    frame_took: u64,
    /// The shots of a long film that frames are drawn from now (see
    /// [`Renderer::window_at`]), for the document and revision they are of.
    window: Option<((u64, u64), Arc<Shots>)>,
    /// The frame being drawn begins other shots of a long film: what frames
    /// still in flight hold of the ones before goes as soon as they are done.
    next_shots: bool,
    /// Frames are rendered once each, in order (an export): no seeking
    /// back, so simulations keep no checkpoints.
    pub(crate) sequential: bool,
    /// See [`Renderer::set_run_up`].
    run_up: bool,
    /// The output size asked for (None: each document's own).
    out_size: Option<(u32, u32)>,
    /// This frame's view.
    pub(crate) view: View,
}

/// GPU state of the 3D pass, created on first use.
struct Three {
    pipeline: ultrafast_gpu::DrawPipeline,
    /// Draws what stands in front of a pinned layer, once one is.
    front_pipeline: Option<ultrafast_gpu::DrawPipeline>,
    shadow_pipeline: ultrafast_gpu::DrawPipeline,
    /// Light-space depth (R32F) and its depth attachment.
    shadow_map: Texture,
    shadow_depth: Texture,
    /// What the shadow map holds, this frame (0: nothing).
    shadow_of: u64,
    /// Multisampled color and depth attachments, by size.
    attachments: HashMap<(u32, u32), (Texture, Texture)>,
    /// Depth of field: camera-distance pass, its target (R32F) and depth
    /// attachment, and the sharp image it blurs (all at frame size).
    dist_pipeline: ultrafast_gpu::DrawPipeline,
    dof: Option<(Texture, Texture, Texture)>,
    white: Texture,
    /// Vertex buffer, index buffer, index count, local bounds (min, max).
    meshes: HashMap<String, (Buffer, Buffer, u32, [[f32; 3]; 2])>,
    /// Meshes of blocks: what they were built from, and their colors.
    blocks: HashMap<String, (u64, Vec<flat3d::Ink>)>,
}

#[derive(Default)]
struct VideoState {
    path: String,
    /// The file as it was when it was opened.
    stamp: Option<images::FileStamp>,
    source: Option<ultrafast_media::VideoSource>,
    error: Option<String>,
    prepared: Option<Texture>,
    prepared_pts: Option<f64>,
}

/// Raster output textures are allocated in steps of this many pixels so
/// small changes in bounds reuse the same texture.
const RASTER_BUCKET: u32 = 64;
/// See [`Renderer::set_apart`].
const APART: u64 = 32 << 20;
/// Motion blur samples a composite reading at least this many moving
/// layers instead of averaging each.
const MB_SAMPLE_COMPOSITE: usize = 8;
/// Most textures a motion-blurred frame holds until it is done (see
/// [`Renderer::set_motion_blur_hold`]).
const MB_HOLD: usize = 16;
/// How many frames of texels a canvas's pictures may have, all samples of
/// them together, for it to read them at once.
const MB_KEPT: f64 = 16.0;
/// A vector layer that several readers share is drawn finer than the view, for
/// the one that shows it biggest, in no more than this many frames' texels.
const SHARED_TEXELS: f64 = 4.0;
/// Frames of an image sequence decoded ahead of the playhead.
const SEQUENCE_AHEAD: usize = 12;
/// What a frame keeps of earlier frames' layers that it doesn't show, at
/// least, before it gives that back to draw its own (see
/// [`Renderer::let_go_of_unseen`]): a cut to other shots, not a layer that
/// fades out.
const UNSEEN_LEAST: u64 = 256 << 20;
/// How much of a long film is planned at once (seconds): it is drawn from
/// windows this long, one after another from its start. A film no longer is
/// planned whole, as ever.
pub const WINDOW: f64 = 20.0;

/// When each window of a long film begins (see [`Renderer::window_at`]), from
/// its start. (One that leaves nothing out is the whole film.)
pub(crate) fn windows(doc: &Document) -> impl Iterator<Item = f64> {
    let end = doc.format.duration;
    (0..)
        .map(|k| k as f64 * WINDOW)
        .take_while(move |&from| from == 0.0 || from < end)
}

/// Gives the computer what was freed: the allocator keeps it for later.
fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: it gives back only what nobody uses.
        unsafe { malloc_trim(0) };
    }
}

/// Where a document's media reference points: URLs (`https://...`, decoded
/// by ffmpeg straight from the network) and absolute paths as they are,
/// relative paths under `base`.
pub fn media_path(base: &Path, src: &str) -> PathBuf {
    if src.contains("://") || Path::new(src).is_absolute() {
        PathBuf::from(src)
    } else {
        base.join(src)
    }
}

impl Renderer {
    pub fn new(device: Device) -> Result<Self, RenderError> {
        let kernels = Kernels::new(device.clone()).map_err(RenderError::Setup)?;
        Self::with_kernels(device, Arc::new(kernels))
    }

    /// A renderer whose ops' tier-0 kernels compile only when a frame first
    /// needs one ([`Kernels::on_demand`]), for a command that renders and
    /// exits (an export, a frame, a check): its exact renders wait for
    /// their fused kernels anyway. On the first run after an install or an
    /// upgrade it starts about 0.9 s sooner. [`Renderer::new`] builds them
    /// all first, so a live session never waits on the compiler.
    pub fn new_on_demand(device: Device) -> Result<Self, RenderError> {
        let kernels = Kernels::on_demand(device.clone()).map_err(RenderError::Setup)?;
        Self::with_kernels(device, Arc::new(kernels))
    }

    /// Another renderer on this one's queue, with its compiled kernels: it
    /// starts in well under a millisecond and holds a document of its own.
    /// For a program that shows many small documents at once (a wall of
    /// previews): one renderer that takes turns between them would plan and
    /// lay out each one anew at every turn.
    pub fn beside(&self) -> Result<Self, RenderError> {
        Self::with_kernels(self.device.clone(), self.kernels.clone())
    }

    /// Like [`Renderer::beside`], with a queue of its own: for another
    /// thread. `small`: it draws small pictures.
    pub fn apart(&self, small: bool) -> Result<Self, RenderError> {
        let device = if small {
            self.device.fork_small()?
        } else {
            self.device.fork()?
        };
        Self::with_kernels(device, self.kernels.clone())
    }

    /// A renderer with the `kernels` of others on the same GPU: renderers side
    /// by side need mostly the same ones, and each is compiled once.
    pub fn with_kernels(device: Device, kernels: Arc<Kernels>) -> Result<Self, RenderError> {
        let placeholder = device.create_texture(TextureDesc {
            width: 1,
            height: 1,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        })?;
        let mb_full = std::env::var("ULTRAFAST_MB_FULL").is_ok();
        let r = Self {
            device,
            kernels,
            active: None,
            seen_revision: None,
            pool: TexturePool {
                free: HashMap::new(),
                max_free_per_desc: 128,
                free_bytes: 0,
                max_free_bytes: 1 << 30,
                clock: 0,
                last_used: HashMap::new(),
                frames: VecDeque::new(),
                early: Default::default(),
                from_layers: Default::default(),
                in_frame: false,
                apart: 0,
                warm_bytes: 0,
            },
            images: ImageCache::new(),
            placeholder,
            export: None,
            mode: Mode::Exact,
            diagnostics: Vec::new(),
            scratch: Vec::with_capacity(256),
            ran: Vec::new(),
            profile: None,
            no_skip: std::env::var_os("ULTRAFAST_NO_SKIP").is_some(),
            no_framed: std::env::var_os("ULTRAFAST_NO_FRAMED").is_some(),
            keep_layers: false,
            freed: Vec::new(),
            needs: Default::default(),
            wait_fused: true,
            op_by_op: false,
            fonts: geom::Fonts::new(),
            plain: None,
            base_dir: PathBuf::from("."),
            geometry: HashMap::new(),
            built: HashMap::new(),
            keys: raster::Keys::default(),
            made: 0,
            cuts: 0,
            bounds: HashMap::new(),
            acc: Bench::default(),
            apart: 0,
            videos: HashMap::new(),
            laid: None,
            layouts: None,
            found: None,
            doc_fonts: Default::default(),
            swarm_homes: HashMap::new(),
            three: None,
            accum: None,
            glyph_atlas: None,
            diff_buf: None,
            sprites: None,
            retained: VecDeque::new(),
            media_wait: 0.0,
            media_pending: 0,
            image_wait: 0.0,
            frame_no: 0,
            sims: HashMap::new(),
            kept: Default::default(),
            stacks: stack_draw::Stacks::new(),
            canvases: Default::default(),
            copies: Default::default(),
            whole: mb_full,
            other: Other::default(),
            layered: false,
            alone: true,
            facts: Default::default(),
            frame_t: 0.0,
            mb_sample: None,
            mb_full,
            mb_hold: std::env::var("ULTRAFAST_MB_HOLD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(MB_HOLD),
            mb_frame: None,
            mb_acc: Vec::new(),
            mb_pieces: HashMap::new(),
            mb_spots: Vec::new(),
            mb_times: None,
            mb_release: Vec::new(),
            encoding: None,
            memory_wait: std::time::Duration::ZERO,
            mb_off: false,
            slot_budget: 0,
            keeping: Keeping {
                most: u64::MAX,
                ..Default::default()
            },
            held_at: None,
            window: None,
            next_shots: false,
            frame_took: 0,
            sequential: false,
            run_up: false,
            out_size: None,
            view: View { px: 1.0, w: 1, h: 1 },
        };
        // Slots may take a third of GPU memory, shared by ULTRAFAST_WORKERS
        // processes (ULTRAFAST_SLOT_BUDGET_MB overrides).
        let mut r = r;
        r.slot_budget = std::env::var("ULTRAFAST_SLOT_BUDGET_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mb| mb << 20)
            .unwrap_or_else(|| {
                // Processes sharing the GPU (parallel export) split it.
                let workers = std::env::var("ULTRAFAST_WORKERS")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(1)
                    .max(1);
                r.device.memory_bytes() / 3 / workers
            });
        // New textures are uninitialized; clear the placeholder once.
        let mut list = r.device.begin()?;
        list.dispatch(
            &r.kernels.utility("k_clear"),
            &r.placeholder,
            &[],
            &[0.0, 0.0, 1.0, 1.0],
        );
        list.submit().wait()?;
        r.placeholder.stand_in();
        r.apart = if r.device.overlaps() { APART } else { 0 };
        let device = r.device.clone();
        r.images.set_device(&device);
        Ok(r)
    }

    /// Bytes it may take, in each of the places where what is drawn side by side
    /// needs memory of its own (textures, buffers that kernels work in), so
    /// that one needn't wait for another that used the same before. As many as
    /// usual where the GPU does such work at the same time, else none: then it
    /// only takes more.
    pub fn set_apart(&mut self, bytes: u64) {
        self.apart = bytes;
    }

    /// Bytes resident group slots and kept raster textures may use before
    /// cold ones are given back.
    pub fn set_slot_budget(&mut self, bytes: u64) {
        self.slot_budget = bytes;
        self.pool.max_free_bytes = (bytes / 8).min(1 << 30);
    }

    /// Keeps as little as possible from frame to frame (what the next one
    /// reuses), so a frame's peak is what it needs, not what there was room
    /// to keep.
    pub fn set_frugal(&mut self) {
        self.apart = 0;
        self.slot_budget = 0;
        self.pool.max_free_bytes = 1 << 30;
    }

    /// Bytes the caches may use (see [`Renderer::set_slot_budget`]).
    pub fn slot_budget(&self) -> u64 {
        self.slot_budget
    }

    /// Draws from what `with` holds laid out, and lays out for it what isn't
    /// there yet: for several renderers of one film (its base directory is the
    /// same for all of them).
    pub fn share_layouts(&mut self, with: Arc<Layouts>) {
        self.layouts = Some(with);
    }

    /// Declares that frames will be rendered once each, in order (an
    /// export), so state kept only for seeking back can be skipped.
    pub fn set_sequential(&mut self, on: bool) {
        self.sequential = on;
    }

    /// Declares that a frame is drawn only to come to the one after it as an
    /// export does: that one may show again whatever this shows, though it wasn't
    /// there in the frame drawn before, so all of it is kept.
    pub fn set_run_up(&mut self, on: bool) {
        self.run_up = on;
    }

    /// Lets go of everything held for the current document (plan, group
    /// and raster textures, decoders, images, simulations, built parts)
    /// and keeps what any document reuses: compiled kernels, pipelines and
    /// fonts. A warm renderer serving one document after another calls this
    /// between them, so GPU memory returns to its baseline instead of
    /// collecting every earlier document's resources. Call with no frames
    /// in flight.
    /// Pins font files to their family, weight and style for what renders
    /// next, until [`Renderer::unpin_fonts`] (see
    /// [`geom::Fonts::pin`]): a document laid out elsewhere with those
    /// files sets its text with them here.
    pub fn pin_fonts(&mut self, pins: &[geom::FontPin]) -> Result<(), String> {
        self.release_document();
        self.doc_fonts = geom::DocFonts {
            pins: pins.to_vec(),
            ..Default::default()
        };
        self.fonts.pin(pins)
    }

    /// How what renders next sets the writing systems its fonts do not
    /// cover, until [`Renderer::unpin_fonts`] (see
    /// [`geom::Fonts::set_script_fonts`]).
    pub fn set_script_fonts(&mut self, rows: Vec<geom::ScriptFont>) {
        self.release_document();
        self.doc_fonts.scripts.clone_from(&rows);
        self.fonts.set_script_fonts(rows);
    }

    /// Both, for what renders next: those a document names.
    pub fn set_doc_fonts(&mut self, fonts: &geom::DocFonts) -> Result<(), String> {
        self.pin_fonts(&fonts.pins)?;
        self.set_script_fonts(fonts.scripts.clone());
        Ok(())
    }

    /// Those it has: another renderer of the same document needs them too.
    pub fn doc_fonts(&self) -> &geom::DocFonts {
        &self.doc_fonts
    }

    /// Drops the pins of [`Renderer::pin_fonts`].
    pub fn unpin_fonts(&mut self) {
        self.release_document();
        self.doc_fonts = Default::default();
        self.fonts.unpin();
    }

    /// Drops the decoded images and video decoders whose files changed on
    /// disk since they were read (a look re-rendered into the same file, a
    /// sheet rebuilt), and the cached results made from them, so the next
    /// frame shows the files as they are now. Returns how many it dropped;
    /// costs a stat per image and video held. A player calls it when a
    /// document is (re)loaded and every so often while it is open.
    pub fn refresh_changed_media(&mut self) -> usize {
        let mut n = self.images.drop_changed();
        let base = self.base_dir.clone();
        self.videos.retain(|_, v| {
            if v.path.is_empty() || v.path.contains("://") {
                return true;
            }
            let same = images::file_stamp(&media_path(&base, &v.path)) == v.stamp;
            n += (!same) as usize;
            same
        });
        if n > 0
            && let Some(a) = self.active.as_mut()
        {
            for c in a.cache.iter_mut() {
                *c = None;
            }
        }
        n
    }

    pub fn release_document(&mut self) {
        self.active = None;
        self.seen_revision = None;
        self.other = Other::default();
        self.layered = false;
        self.pool.clear();
        let base = self.base_dir.clone();
        self.images = ImageCache::new();
        self.images.set_base_dir(&base);
        self.images.set_device(&self.device);
        self.export = None;
        self.geometry.clear();
        self.built.clear();
        self.bounds.clear();
        self.acc = Bench::default();
        self.videos.clear();
        self.laid = None;
        self.window = None;
        self.swarm_homes.clear();
        if let Some(three) = self.three.as_mut() {
            three.attachments.clear();
            three.dof = None;
            three.meshes.clear();
        }
        self.accum = None;
        self.glyph_atlas = None;
        self.diff_buf = None;
        self.retained.clear();
        self.sims.clear();
        self.kept = Default::default();
        self.stacks.release();
        self.stacks.forget();
        self.canvases.release();
        self.facts = Default::default();
        self.diagnostics.clear();
    }

    /// Seconds this renderer has spent waiting for decoded media and
    /// uploading decoded images (part of the CPU time of the frames).
    pub fn media_wait(&self) -> f64 {
        self.media_wait + self.image_wait
    }

    /// The part of [`media_wait`](Self::media_wait) spent on images.
    pub fn image_wait(&self) -> f64 {
        self.image_wait
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Profiling: every group is submitted to the GPU on its own and timed,
    /// which is slower but says what each part of a film costs. Read the
    /// totals with [`Renderer::profile`].
    pub fn set_profiling(&mut self, on: bool) {
        self.profile = on.then(Profiler::default);
    }

    /// GPU time per group so far (waits for groups still running), most
    /// expensive first.
    pub fn profile(&mut self) -> Result<Vec<GroupCost>, RenderError> {
        let Some(p) = &mut self.profile else {
            return Ok(Vec::new());
        };
        for (label, sub) in p.pending.drain(..) {
            let ms = sub.wait()?.gpu_ms;
            let e = p.totals.entry(label).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        let mut out: Vec<GroupCost> = p
            .totals
            .iter()
            .map(|(k, &(ms, runs))| GroupCost {
                group: k.clone(),
                ms,
                runs,
            })
            .collect();
        out.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        Ok(out)
    }

    /// Whether to skip work that cannot change the frame (redrawing still
    /// geometry, copying layers that only pass through). On by default;
    /// off (or ULTRAFAST_NO_SKIP) renders a reference to check it against.
    pub fn set_skip_redundant(&mut self, on: bool) {
        self.no_skip = !on;
    }

    /// Whether vector layers are rasterized only as far past the frame as
    /// anything reading them reaches (a blur's radius, a camera's view, a
    /// running transition). On by default; off (or ULTRAFAST_NO_FRAMED)
    /// draws them up to a frame past it on every side, a reference to
    /// check it against.
    pub fn set_raster_reach(&mut self, on: bool) {
        self.no_framed = !on;
    }

    /// GPU memory (bytes) the current plan's vector layers (paths, text)
    /// hold from frame to frame.
    pub fn raster_bytes(&self) -> u64 {
        let Some(a) = &self.active else { return 0 };
        a.plan
            .groups
            .iter()
            .zip(a.raster.iter().zip(&a.borrowed))
            .filter(|(g, (_, b))| g.kind == GroupKind::Raster && !**b)
            .filter_map(|(_, (p, _))| p.as_ref().map(|p| tex_bytes(p.tex.desc())))
            .sum()
    }

    /// Renders `frames` frames from `from` seconds with every group timed
    /// on its own: where the GPU time of `doc` goes, per frame.
    pub fn profile_frames(&mut self, doc: &Document, frames: u64, from: f64) -> Result<ProfileReport, RenderError> {
        // Compile the plan's kernels first so they are not timed.
        self.submit_frame(doc, from, false)?.0.wait()?;
        self.set_profiling(true);
        let first = (from * doc.format.fps).round() as u64;
        let n = doc.format.frame_count().max(1);
        let frames = frames.max(1);
        let mut rest = 0.0;
        let result = (|| {
            for i in 0..frames {
                let (sub, _) = self.submit_frame(doc, doc.format.time_of((first + i) % n), false)?;
                rest += sub.wait()?.gpu_ms;
                if i % 16 == 15 {
                    self.profile()?;
                }
            }
            self.profile()
        })();
        self.set_profiling(false);
        let costs = result?;
        let f = frames as f64;
        let total = costs.iter().map(|c| c.ms).sum::<f64>() + rest;
        Ok(ProfileReport {
            frames,
            from,
            gpu_ms_per_frame: total / f,
            groups: costs
                .into_iter()
                .map(|c| GroupShare {
                    share: c.ms / total.max(1e-9),
                    ms_per_frame: c.ms / f,
                    runs_per_frame: c.runs as f64 / f,
                    group: c.group,
                })
                .collect(),
            rest_ms_per_frame: rest / f,
        })
    }

    /// How many outlines of vector layers this renderer has worked out: a layer
    /// that moves, turns or zooms keeps its own.
    pub fn outlines_made(&self) -> u64 {
        self.made
    }

    /// How many times this renderer has cut an outline into lines for a size:
    /// a layer that moves or turns, or zooms by less than a hundredth, is not
    /// cut again.
    pub fn outlines_cut(&self) -> u64 {
        self.cuts
    }

    /// Motion blur samples every group on every frame instead of only what
    /// moves, and every layer stays one of its own ([`Renderer::set_whole`]):
    /// reference renders.
    pub fn set_full_motion_blur(&mut self, full: bool) {
        self.mb_full = full;
        self.set_whole(full);
    }

    /// How many textures a motion-blurred frame may hold until it is done
    /// (an average of a moving layer that later groups read, or a texture
    /// of its own for a group that runs once and is read by sampled ones):
    /// past that, what reads them is sampled too, so memory stays near
    /// what the frame needs without motion blur, however many layers move,
    /// and the frame takes longer. 0: average only the output (as sampling
    /// every group does, but still drawing what holds still once).
    pub fn set_motion_blur_hold(&mut self, most: usize) {
        self.mb_hold = most;
    }

    /// Turns the document's motion blur on or off for the frames that
    /// follow. A player turns it off while it plays (one render a frame
    /// keeps playback smooth) and back on when it stops, so a still frame
    /// shows exactly what the export will.
    pub fn set_motion_blur(&mut self, on: bool) {
        self.mb_off = !on;
    }

    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    /// The kernel fused group `gi` runs this frame: Pending means op by op
    /// with tier-0 kernels. Exact renders wait for it, unless they may fall
    /// back (`set_wait_for_fused(false)`) and every op has a tier-0 kernel.
    fn fused_state(&self, plan: &Plan, gi: usize) -> KernelState {
        let g = &plan.groups[gi];
        match self.mode {
            Mode::Exact if (self.wait_fused && !self.op_by_op) || !self.runs_op_by_op(plan, g) => {
                self.kernels.wait(&g.key)
            }
            _ => self.kernels.get(&g.key).unwrap_or(KernelState::Pending),
        }
    }

    /// Whether a fused group is the same op by op: every op has a tier-0
    /// kernel, and none moves another of the group (see [`moves_its_own`]).
    fn runs_op_by_op(&self, plan: &Plan, g: &plan::Group) -> bool {
        !moves_its_own(plan, g)
            && g.nodes
                .iter()
                .all(|&n| self.kernels.tier0(plan.nodes[n].def.func).is_some())
    }

    /// Runs groups op by op with the tier-0 kernels wherever that can be, and
    /// compiles nothing for them: for a program that shows a great many
    /// documents for a moment each, where compiling a kernel of its own for
    /// every one (seconds of CPU) costs more than it ever gives back. The same
    /// image to within half-float rounding of the intermediates, somewhat
    /// slower. Off (the default), the next frame plans as ever.
    pub fn set_op_by_op(&mut self, on: bool) {
        if self.op_by_op != on {
            self.op_by_op = on;
            self.seen_revision = None;
            self.active = None;
        }
    }

    /// Whether exact renders wait for fused kernels still compiling. Off,
    /// such a group renders op by op with the tier-0 kernels (built at
    /// startup) until its fused kernel is ready: the same image to within
    /// half-float rounding of the intermediates, with no compile stall when
    /// a document's structure is new (a new look on a render service).
    /// Groups with an op that has no tier-0 kernel (custom shaders) still
    /// wait.
    pub fn set_wait_for_fused(&mut self, on: bool) {
        self.wait_fused = on;
    }

    pub fn waits_for_fused(&self) -> bool {
        self.wait_fused
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Directory relative resource paths resolve against.
    pub fn set_base_dir(&mut self, dir: &Path) {
        self.base_dir = dir.to_path_buf();
        self.images.set_base_dir(dir);
        // (Fonts are looked for in it too.)
        self.plain = None;
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub fn plan(&self) -> Option<&Plan> {
        self.active.as_ref().map(|a| &a.plan)
    }

    pub fn kernels(&self) -> &Kernels {
        &self.kernels
    }

    pub fn diagnostics(&self) -> &[Diagnostic] {
        &self.diagnostics
    }

    pub fn clear_diagnostics(&mut self) {
        self.diagnostics.clear();
    }

    fn diagnose(&mut self, node: &str, message: String) {
        let d = Diagnostic {
            node: node.to_string(),
            message,
        };
        if !self.diagnostics.contains(&d) {
            self.diagnostics.push(d);
        }
    }

    /// Bounds (min x, min y, max x, max y) in output pixels of a path or text
    /// node, as of the last frame it was rasterized.
    /// Outlines of a text node as SVG path data (pixels, placed), for
    /// morphing letters or reusing type as vector shapes.
    pub fn text_outline(&mut self, node: &ultrafast_graph::Node) -> Result<String, RenderError> {
        let fmt = ultrafast_graph::Format {
            width: 1,
            height: 1,
            fps: 1.0,
            duration: 1.0,
            motion_blur: None,
        };
        let mut all = kurbo::BezPath::new();
        for (p, _, _) in geom::text_paths(
            "text",
            node,
            &fmt,
            0.0,
            ops::Affine::IDENTITY,
            &mut self.fonts,
            &self.base_dir,
        )?
        .0
        {
            all.extend(p);
        }
        Ok(all.to_svg())
    }

    /// Glyph-by-glyph metrics of a single-line text node (see
    /// [`geom::measure`]), with this renderer's fonts and base directory.
    pub fn measure_text(&mut self, node: &ultrafast_graph::Node) -> Result<geom::LineMetrics, RenderError> {
        Ok(geom::measure("text", node, 0.0, &mut self.fonts, &self.base_dir)?)
    }

    pub fn node_bounds(&self, id: &str) -> Option<[f32; 4]> {
        self.bounds.get(id).copied()
    }

    /// What is under frame point (x, y) at `t`, as last rendered: the
    /// smallest visible element there (text, path, shape, image, video),
    /// named by the document node it belongs to (a component instance or
    /// block for its parts) and by the part itself, with its frame bounds.
    pub fn pick(&self, doc: &Document, t: f64, x: f32, y: f32) -> Option<Picked> {
        let (px, py) = (x as f64, y as f64);
        self.elements(doc, t)
            .into_iter()
            .filter(|(p, _)| {
                let b = p.bounds;
                px >= b[0] as f64 && px <= b[2] as f64 && py >= b[1] as f64 && py <= b[3] as f64
            })
            .min_by(|a, b| {
                let area = |p: &Picked| (p.bounds[2] - p.bounds[0]) as f64 * (p.bounds[3] - p.bounds[1]) as f64;
                area(&a.0).total_cmp(&area(&b.0))
            })
            .map(|(p, _)| p)
    }

    /// Every visible element at `t`, as last rendered (render `t` first):
    /// texts, paths, shapes, images and videos that are active and inside
    /// the frame, with their document node, bounds, and the words of text.
    pub fn visible(&self, doc: &Document, t: f64) -> Vec<Visible> {
        let (fw, fh) = (doc.format.width as f32, doc.format.height as f32);
        self.elements(doc, t)
            .into_iter()
            .filter(|(p, _)| p.bounds[2] > 0.0 && p.bounds[3] > 0.0 && p.bounds[0] < fw && p.bounds[1] < fh)
            .map(|(p, text)| Visible { element: p, text })
            .collect()
    }

    fn elements(&self, doc: &Document, t: f64) -> Vec<(Picked, Option<String>)> {
        let Some(active) = self.active.as_ref() else {
            return Vec::new();
        };
        let plan = &active.plan;
        let (fw, fh) = (doc.format.width as f64, doc.format.height as f64);
        let flat = self.laid.as_ref().map(|(_, l)| l.flat.clone());
        let node_of = |id: &str| {
            flat.as_ref()
                .and_then(|f| f.doc.nodes.get(id).cloned())
                .or_else(|| doc.nodes.get(id).cloned())
        };
        // What reaches the output at `t`: an inactive composite passes its
        // background through (a transition before its change shows only
        // the outgoing shot), an inactive effect its source, and nothing
        // shows through a zero opacity.
        let n = plan.nodes.len();
        let mut reaches = vec![false; n];
        let output = flat
            .as_ref()
            .map(|f| f.doc.output.clone())
            .unwrap_or_else(|| doc.output.clone());
        let mut stack: Vec<usize> = plan
            .nodes
            .iter()
            .position(|pn| pn.id == output)
            .or(n.checked_sub(1))
            .into_iter()
            .collect();
        while let Some(i) = stack.pop() {
            if reaches[i] {
                continue;
            }
            reaches[i] = true;
            let pn = &plan.nodes[i];
            let (lt, on) = local_time(pn, t);
            let num = |k: &str, d: f64| {
                node_of(&pn.id)
                    .and_then(|nd| nd.params.get(k).and_then(|p| p.eval(lt)))
                    .and_then(|v| v.first().copied())
                    .unwrap_or(d)
            };
            let ports = pn.def.ports;
            let port = |name: &str| {
                (pn.inputs.len() == ports.len())
                    .then(|| ports.iter().position(|p| *p == name).map(|k| pn.inputs[k]))
                    .flatten()
            };
            let next: Vec<usize> = match (on, pn.def.name) {
                (false, _) => port("bg").or(port("source")).into_iter().collect(),
                (true, "over" | "blend") if num("opacity", 1.0) <= 1e-3 => port("bg").into_iter().collect(),
                (true, "opacity") if num("opacity", 1.0) <= 1e-3 => Vec::new(),
                (true, "mix") if num("t", 0.5) <= 1e-3 => port("a").into_iter().collect(),
                (true, "mix") if num("t", 0.5) >= 1.0 - 1e-3 => port("b").into_iter().collect(),
                _ => pn.inputs.clone(),
            };
            stack.extend(next);
        }
        // Each element is then walked up to the output: under an opaque
        // layer (a card cut in over it), cropped away or faded out on every
        // path there, it is not on screen. Text and paths start where their
        // raster chain ends, which is where their bounds are.
        let fdoc: &Document = match flat.as_ref() {
            Some(f) if needs_flat(doc) => &f.doc,
            _ => doc,
        };
        let consumers = review::consumers(plan);
        let opaque = opaque_rects(plan, fdoc, t);
        let mut root_of: Vec<usize> = (0..n).collect();
        for g in &plan.groups {
            if let Some(rc) = &g.raster {
                root_of[rc.node] = g.root;
            }
            for rc in g.stack.iter().flat_map(|t| &t.shapes) {
                root_of[rc.node] = rc.transforms.last().copied().unwrap_or(rc.node);
            }
        }
        // Paint order: what is under (an over's `bg`) before what is over
        // it, the rest in the order of their inputs.
        let mut rank = vec![usize::MAX; n];
        let mut next = 0;
        let mut walk: Vec<(usize, bool)> = plan
            .nodes
            .iter()
            .position(|pn| pn.id == output)
            .or(n.checked_sub(1))
            .map(|i| (i, false))
            .into_iter()
            .collect();
        let mut seen = vec![false; n];
        while let Some((i, done)) = walk.pop() {
            if done {
                rank[i] = next;
                next += 1;
                continue;
            }
            if std::mem::replace(&mut seen[i], true) {
                continue;
            }
            let pn = &plan.nodes[i];
            walk.push((i, true));
            let ports = pn.def.ports;
            let mut inputs: Vec<(usize, usize)> = pn.inputs.iter().copied().enumerate().collect();
            if inputs.len() == ports.len() {
                // (An over's `bg` is painted first.)
                inputs.sort_by_key(|(k, _)| (ports[*k] != "bg", *k));
            }
            walk.extend(inputs.into_iter().rev().map(|(_, j)| (j, false)));
        }
        let mut out = Vec::new();
        let mut order = Vec::new();
        for (i, pn) in plan.nodes.iter().enumerate() {
            let (lt, on) = local_time(pn, t);
            if !on || !reaches[i] {
                continue;
            }
            // Faded out entirely.
            if node_of(&pn.id)
                .and_then(|nd| nd.params.get("opacity").and_then(|p| p.eval(lt)))
                .and_then(|v| v.first().copied())
                .is_some_and(|o| o <= 1e-3)
            {
                continue;
            }
            let b = match self.bounds.get(&pn.id) {
                Some(b) if b[0] < b[2] => [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64],
                Some(_) => continue,
                None if pn.inputs.is_empty() && matches!(pn.def.name, "shape" | "image" | "video") => {
                    let Some(node) = node_of(&pn.id) else { continue };
                    let r = ops::bounds(pn.def, &node, &doc.format, lt, &[], None);
                    // Whole-frame backgrounds are not things to point at.
                    if r[0] <= 0.0 && r[1] <= 0.0 && r[2] >= fw && r[3] >= fh {
                        continue;
                    }
                    r
                }
                None => continue,
            };
            if !review::reaches_screen(plan, fdoc, &consumers, &opaque, root_of[i], b, 1.0, 1e-3, t) {
                continue;
            }
            let node = pn.id.split('/').next().unwrap_or(&pn.id).to_string();
            let text = (pn.def.name == "text")
                .then(|| node_of(&pn.id).map(|n| geom::display_text(&n, lt)))
                .flatten();
            let r = |v: f64| ((v * 10.0).round() / 10.0) as f32;
            order.push(rank[root_of[i]].min(rank[i]));
            out.push((
                Picked {
                    op: doc.nodes.get(&node).map(|n| n.op.clone()).unwrap_or_default(),
                    node,
                    part: pn.id.clone(),
                    bounds: [r(b[0]), r(b[1]), r(b[2]), r(b[3])],
                },
                text,
            ));
        }
        // Listed as painted, the bottom first.
        let mut sorted: Vec<usize> = (0..out.len()).collect();
        sorted.sort_by_key(|k| order[*k]);
        let mut out: Vec<Option<(Picked, Option<String>)>> = out.into_iter().map(Some).collect();
        sorted.into_iter().filter_map(|k| out[k].take()).collect()
    }

    /// Frame bounds of a node's vector content: its own, or the union over
    /// the nodes of a component instance (`id/...`), as last rendered.
    pub fn content_bounds(&self, id: &str) -> Option<[f32; 4]> {
        let prefix = format!("{id}/");
        self.bounds
            .iter()
            .filter(|(k, b)| (k.as_str() == id || k.starts_with(&prefix)) && b[0] < b[2])
            .map(|(_, b)| *b)
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])])
    }

    /// Fetches the font families `doc` names that this machine lacks,
    /// several at once, before its first render would fetch them one by one.
    pub fn prefetch_fonts(&mut self, doc: &Document) {
        let mut names: Vec<String> = Vec::new();
        let mut scan = |nodes: &BTreeMap<String, ultrafast_graph::Node>| {
            for n in nodes.values() {
                for k in ["font", "em_font"] {
                    if let Some(ultrafast_graph::Param::Text(f)) = n.params.get(k) {
                        for name in f.split(',').map(|x| x.trim().trim_matches(|c| c == '"' || c == '\'')) {
                            if !name.is_empty() && !names.iter().any(|x| x == name) {
                                names.push(name.to_string());
                            }
                        }
                    }
                }
            }
        };
        scan(&doc.nodes);
        for c in doc.components.values() {
            scan(&c.nodes);
        }
        let missing: Vec<String> = names.into_iter().filter(|n| self.fonts.lacks(n)).collect();
        if !missing.is_empty() {
            fontfetch::prefetch(&missing);
        }
    }

    /// Replans if the document's structure changed. Returns whether it did.
    fn ensure_plan(&mut self, doc: &Document, chains: Option<&plan::Chains>) -> Result<bool, RenderError> {
        self.view = View::sized(doc, self.out_size);
        let view = self.view;
        let fonts = self.fonts.changes();
        let same_view = self.active.as_ref().is_some_and(|a| a.view == view && a.fonts == fonts);
        if !same_view {
            // Geometry built for another density is not mapped to this one
            // (outlines are flattened and glyphs drawn for their size): a
            // size renders the same however the renderer got to it. (Nor is
            // text that was set in the fonts of another document.)
            self.geometry.clear();
            self.built.clear();
        }
        if same_view && self.seen_revision == Some((doc.instance, doc.revision)) {
            return Ok(false);
        }
        self.seen_revision = Some((doc.instance, doc.revision));
        let sig = plan::signature(doc, chains);
        if same_view
            && let Some(active) = self.active.as_mut()
            && active.plan.signature == sig
        {
            // Timing is a value like any other: a new offset, speed or window
            // keeps the plan, and its nodes take their new timing chains.
            for pn in &mut active.plan.nodes {
                pn.retime(chains);
            }
            return Ok(false);
        }
        let plan = plan::compile_with(doc, chains, self.stacks.wanted)?;
        // Per-node caches of nodes that no longer exist are dropped.
        self.geometry.retain(|id, _| doc.nodes.contains_key(id));
        self.built.retain(|id, _| doc.nodes.contains_key(id));
        self.bounds.retain(|id, _| doc.nodes.contains_key(id));
        if let Some(three) = self.three.as_mut()
            && three.meshes.len() > 64
        {
            three.meshes.clear();
        }
        // Video decoders of nodes that no longer exist are dropped.
        self.videos
            .retain(|id, _| doc.nodes.get(id).is_some_and(|n| n.op == "video"));
        // Queue every fused kernel this plan needs; known ones are no-ops.
        let jobs: Vec<(String, String)> = plan
            .groups
            .iter()
            .filter(|g| g.kind == GroupKind::Fused || (g.kind == GroupKind::Sim && !g.key.is_empty()))
            .filter(|g| !(self.op_by_op && g.kind == GroupKind::Fused && self.runs_op_by_op(&plan, g)))
            .map(|g| (g.key.clone(), g.body.clone()))
            .chain(
                plan.groups
                    .iter()
                    .any(|g| g.kind == GroupKind::Stack)
                    .then(stack_draw::kernels)
                    .into_iter()
                    .flatten(),
            )
            .chain(
                plan.groups
                    .iter()
                    .any(|g| g.kind == GroupKind::Canvas)
                    .then(|| self.canvases.kernels())
                    .into_iter()
                    .flatten(),
            )
            .collect();
        self.kernels.request(jobs);
        for g in &plan.groups {
            for t in &g.textures {
                if let TexSource::Resource(src) = t
                    && let Some(path) = src.strip_prefix("image:").or_else(|| src.strip_prefix("lut:"))
                {
                    // Sequences are requested per frame.
                    if !path.contains("{frame") {
                        self.images.request(path);
                    }
                }
            }
        }
        if let Some(old) = self.active.take() {
            for (t, r) in old.slots.into_iter().zip(old.resident) {
                if r {
                    self.pool.give_back(t);
                }
            }
            for (p, b) in old.raster.into_iter().zip(old.borrowed) {
                if let (Some(p), false) = (p, b) {
                    self.pool.give_back(p.tex);
                }
            }
        }
        let desc = TextureDesc {
            width: view.w,
            height: view.h,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        let mut slot_groups = vec![Vec::new(); plan.slot_count];
        for (gi, g) in plan.groups.iter().enumerate() {
            if let Some(s) = slot_groups.get_mut(g.output) {
                s.push(gi);
            }
        }
        let n = plan.groups.len();
        let low = low_readers(&plan);
        self.active = Some(Active {
            slots: vec![self.placeholder.clone(); plan.slot_count],
            resident: vec![false; plan.slot_count],
            slot_used: vec![0; plan.slot_count],
            slot_groups,
            slot_desc: desc,
            view,
            fonts,
            group_used: vec![0; n],
            plan,
            cache: vec![None; n],
            raster: vec![None; n],
            drawn: vec![0; n],
            shown: vec![0; n],
            alias: vec![None; n],
            borrowed: vec![false; n],
            bounds: vec![ops::UNBOUNDED; n],
            low_readers: low,
            fine: vec![(0, 1.0); n],
            filled: vec![ops::EMPTY; n],
        });
        Ok(true)
    }

    /// Renders the frames that follow at `size` (device pixels) instead of
    /// each document's own size; None goes back to that. The document stays
    /// in its own frame pixels: a 1920x1080 document at 3840x2160 is drawn
    /// with twice the texels (text, paths, blurs, particles, 3D re-rendered
    /// at the finer grid), not scaled up. A size of another shape keeps the
    /// finer of the two scales and crops the last texel row or column.
    pub fn set_output_size(&mut self, size: Option<(u32, u32)>) {
        self.out_size = size;
    }

    /// The output size asked for (None: each document's own).
    pub fn output_size(&self) -> Option<(u32, u32)> {
        self.out_size
    }

    /// The instant `t` of the frame being rendered.
    pub(crate) fn at(&self, t: f64) -> At {
        At { t, frame: self.frame_t }
    }

    /// The size frames of `doc` render at, in device pixels.
    pub fn frame_size(&self, doc: &Document) -> (u32, u32) {
        let v = View::sized(doc, self.out_size);
        (v.w, v.h)
    }

    fn export_texture(&mut self, w: u32, h: u32, format: PixelFormat) -> Result<Texture, RenderError> {
        let desc = TextureDesc {
            width: w,
            height: h,
            format,
            cpu_readable: true,
        };
        match &self.export {
            Some(t) if t.desc() == desc => Ok(t.clone()),
            _ => {
                let t = self.device.create_texture(desc)?;
                self.export = Some(t.clone());
                Ok(t)
            }
        }
    }

    /// Encodes and submits frame `t` (seconds). With `export`, the final image
    /// is also encoded to sRGB RGBA8 in a CPU-readable texture for
    /// [`Renderer::read_export`]. Does not wait for the GPU.
    pub fn submit_frame(
        &mut self,
        doc: &Document,
        t: f64,
        export: bool,
    ) -> Result<(Submitted, FrameReport), RenderError> {
        if !export {
            return self.submit_frame_with(doc, t, |_| {});
        }
        let (w, h) = self.frame_size(doc);
        let ex = self.export_texture(w, h, PixelFormat::Rgba8Unorm)?;
        self.submit_frame_with(doc, t, |o| {
            let mut p = o.header.to_vec();
            p.extend(o.origin);
            p.push(0.0);
            o.list
                .dispatch(&o.kernels.utility("k_encode_srgb8"), &ex, &[o.texture], &p);
        })
    }

    /// Encodes frame `t`, then lets `finish` add work that consumes the
    /// final image (export, display, video encode) before submitting.
    pub fn submit_frame_with(
        &mut self,
        doc: &Document,
        t: f64,
        finish: impl FnOnce(FrameOutput),
    ) -> Result<(Submitted, FrameReport), RenderError> {
        let start = Instant::now();
        let mut report = FrameReport::default();
        let (mut list, output) = match self.encode_as_fits(doc, t, &mut report) {
            // Everything kept from earlier frames goes, and the frame is
            // drawn again with the GPU to itself.
            Err(e) if e.is_out_of_memory() => {
                // `finish` may be about to write the read-back texture.
                let export = self.export.take();
                self.release_gpu();
                self.export = export;
                report = FrameReport {
                    retried: true,
                    ..Default::default()
                };
                let deadline = Instant::now() + self.memory_wait;
                let mut layered = false;
                loop {
                    let e = match self.encode_as_fits(doc, t, &mut report) {
                        Ok(o) => break o,
                        Err(e) => self.shortage_at(e, t),
                    };
                    let scenes = !self.canvases.list.is_empty();
                    let export = self.export.take();
                    self.release_gpu();
                    self.export = export;
                    if !e.is_out_of_memory() {
                        return Err(e);
                    }
                    // Layer by layer it needs less at once. (With others who
                    // draw the film, it is left to them: rounding differs.)
                    layered = scenes && self.alone && !layered;
                    self.layered = layered;
                    if !layered && !self.wait_for_room(deadline, &e) {
                        return Err(e);
                    }
                }
            }
            other => other?,
        };
        let v = self.view;
        finish(FrameOutput {
            list: &mut list,
            kernels: &self.kernels,
            texture: &output.tex,
            origin: [output.origin[0] / v.px, output.origin[1] / v.px],
            header: [t as f32, 1.0, v.w as f32, v.h as f32],
        });
        report.cpu_encode_ms = start.elapsed().as_secs_f64() * 1000.0;
        report.handing_ms = list.handing().as_secs_f64() * 1000.0;
        report.media_pending = self.media_pending;
        self.images.end_frame();
        let handing = Instant::now();
        let submitted = list.submit();
        report.submit_ms = handing.elapsed().as_secs_f64() * 1000.0;
        Ok((submitted, report))
    }

    /// Records frame `t`: layer by layer when a scene drawn in one go needs
    /// more than the GPU reads at once. (That goes by the frame alone, so a
    /// film is the same whoever draws which of its frames.)
    fn encode_as_fits(
        &mut self,
        doc: &Document,
        t: f64,
        report: &mut FrameReport,
    ) -> Result<(CommandList, Placed), RenderError> {
        if !self.layered {
            match self.encode_frame(doc, t, report) {
                Err(RenderError::TooMuchAtOnce(..) | RenderError::NoCanvases) if !self.whole => {}
                drawn => return drawn,
            }
        }
        *report = FrameReport {
            retried: report.retried,
            by_layer: true,
            ..Default::default()
        };
        let before = self.whole;
        self.set_whole(true);
        let drawn = self.encode_frame(doc, t, report);
        let drawn = drawn.map_err(|e| self.shortage_at(e, t));
        self.set_whole(before);
        drawn
    }

    /// Plans `doc` (see [`Renderer::plan`]) without drawing a frame of it.
    pub fn prepare(&mut self, doc: &Document) -> Result<(), RenderError> {
        let flat = if needs_flat(doc) {
            Some(self.flattened(doc)?)
        } else {
            self.set_plain_text(doc);
            None
        };
        let chains = flat.as_ref().map(|f| &f.chains);
        self.ensure_plan(flat.as_ref().map(|f| &f.doc).unwrap_or(doc), chains)?;
        Ok(())
    }

    /// The film a frame at `t` is drawn from: a long one's shots of the
    /// window `t` is in (see [`Document::window`]), so what is planned and
    /// kept for a frame comes to them, however long the film is; None: `doc`
    /// itself. (A frame is drawn from the same shots however the renderer got
    /// to it: kernels are fused by what is in the plan, and a picture may
    /// round otherwise.)
    fn window_at(&mut self, doc: &Document, t: f64) -> Option<Arc<Document>> {
        let key = (doc.instance, doc.revision);
        if let Some((k, w)) = &self.window
            && *k == key
            && w.from <= t
            && t < w.to
        {
            return w.doc.clone();
        }
        let from = layouts::window_of(t);
        let w = match &self.layouts {
            Some(all) => all.shots(doc, from),
            None => Arc::new(Shots::of(doc, from)),
        };
        let shown = w.doc.clone();
        if self.window.as_ref().is_some_and(|(k, _)| *k == key) {
            // The next shots begin as another film would: what the renderer
            // kept for the last ones goes (what frames still being drawn use
            // stays until they are done), and the memory back to the
            // computer. So a long film holds no more as it goes on, and a
            // window's frames are drawn the same whatever came before it.
            let export = self.export.take();
            let said = std::mem::take(&mut self.diagnostics);
            self.release_document();
            (self.export, self.diagnostics) = (export, said);
            give_back();
            self.next_shots = true;
        }
        self.window = Some((key, w));
        shown
    }

    /// Records frame `t` and returns it with its output, on the device grid.
    fn encode_frame(
        &mut self,
        doc: &Document,
        t: f64,
        report: &mut FrameReport,
    ) -> Result<(CommandList, Placed), RenderError> {
        let start = Instant::now();
        self.encoding = None;
        let (w, h) = self.frame_size(doc);
        ultrafast_gpu::drawing(w as u64 * h as u64);
        // (A frame that failed may not have drawn it.)
        if let Some(three) = &mut self.three {
            three.shadow_of = 0;
        }
        let window = self.window_at(doc, t);
        let doc: &Document = window.as_deref().unwrap_or(doc);
        let flat = if needs_flat(doc) {
            Some(self.flattened(doc)?)
        } else {
            self.set_plain_text(doc);
            None
        };
        let doc: &Document = flat.as_ref().map(|f| &f.doc).unwrap_or(doc);
        let chains = flat.as_ref().map(|f| &f.chains);
        // (What is planned for them is planned for nothing where they can't be
        // drawn; the documents after this one are laid out without.)
        if !self.canvases.list.is_empty() && !canvas::works(&self.device, &self.kernels)? {
            return Err(RenderError::NoCanvases);
        }
        report.replanned = self.ensure_plan(doc, chains)?;
        report.plan_ms = start.elapsed().as_secs_f64() * 1000.0;
        // The frames in flight hold what the last shots kept (up to a third
        // of the GPU) until each of their ring slots is reused, two or three
        // frames on: it goes before these shots take their own, so the two
        // are not held at once. (They were drawn while this was planned.)
        if std::mem::take(&mut self.next_shots) {
            self.device.reclaim();
        }
        self.media_pending = 0;
        self.room_near_limit(doc, t, report.replanned);
        // Under memory pressure (zooming layers replace big textures every
        // frame), finish the frames in flight and let go of what they and
        // the pool hold before starting another.
        // Other programs' share of the GPU counts as much as this one's.
        let m = self.device.memory_state();
        if m.used > m.total / 10 * 7 || (m.free() < m.total / 10 && self.pool.free_bytes > 0) {
            self.pool.clear();
            self.device.reclaim();
        }
        // (Less of what only makes it faster where little is left.)
        self.pool.apart = self.apart.min(m.free() / 16);
        let mut list = self.device.begin()?;
        // (Its document holds still while it is drawn.)
        self.keys.begin();
        let encoded = self.encode_into(doc, t, &mut list, report);
        self.keys.end();
        self.pool.trim();
        self.debug_memory(t);
        match encoded {
            Ok(output) => match list.failed() {
                Some(e) => Err(e.clone().into()),
                None => Ok((list, output)),
            },
            Err(e) => {
                // What was recorded so far happens all the same (images
                // converted, layers drawn): the caches count it as done. Not
                // the layer the error came from.
                drop(list.submit());
                if let Some((a, g)) = self.active.as_mut().zip(self.encoding) {
                    a.cache[g] = None;
                    a.drawn[g] = 0;
                }
                self.mb_frame = None;
                self.mb_sample = None;
                self.mb_acc.clear();
                Err(e)
            }
        }
    }

    /// Records frame `t` on `list` and returns its output.
    fn encode_into(
        &mut self,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
        report: &mut FrameReport,
    ) -> Result<Placed, RenderError> {
        // (Kept whatever the limits until the frame is recorded: given back
        // outside one, each would push out what the pool kept for it.)
        self.pool.in_frame = true;
        self.freed.clear();
        for tex in std::mem::take(&mut self.mb_release) {
            self.pool.give_back(tex);
        }
        // Frames older than the in-flight window are no longer read by the GPU.
        self.frame_no += 1;
        self.stacks.next_frame();
        while self.retained.front().is_some_and(|(n, _)| *n + 4 < self.frame_no) {
            self.retained.pop_front();
        }
        self.prepare_images(list)?;

        let mut active = self.active.take().expect("plan");
        self.trim_slots(&mut active);
        let blur = doc.format.motion_blur.filter(|m| m.samples > 1 && !self.mb_off);
        let span = blur.map_or(0.0, |m| m.shutter / doc.format.fps);
        self.canvases.begin(doc, self.view, (t, span), self.no_skip);
        // A cut to other shots leaves much of what was kept unseen: it goes
        // (and what the frames in flight hold of it, once they are done)
        // before this frame takes its own, so the shots on either side of
        // the cut are not held at once. (A 4K cut of the Dexter film held
        // 9 GiB of one shot and 16 of the next.)
        let least = (self.slot_budget / 8).max(UNSEEN_LEAST);
        match self.let_go_of_unseen(&mut active, doc, t, least) {
            Ok(0) => {}
            Ok(_) => self.device.reclaim(),
            Err(e) => {
                self.active = Some(active);
                return Err(e);
            }
        }
        self.frame_t = t;
        self.needs.clear();
        let result = self
            .sim_catch_up(&mut active, doc, t, list, report)
            .and_then(|_| match blur {
                None => self.encode_groups(&mut active, doc, t, list, report),
                Some(mb) => self.encode_motion_blur(&mut active, doc, t, mb, list, report),
            });
        self.active = Some(active);
        // Consumers get the frame in device texels: the texture at the
        // view's density, its origin and the header's size in texels.
        self.on_device_grid(result?, doc, t, list)
    }

    /// How long a frame that doesn't fit in what other programs leave of the
    /// GPU waits for them to free some (it holds next to nothing
    /// meanwhile). Zero, the default: not at all.
    pub fn set_memory_wait(&mut self, wait: std::time::Duration) {
        self.memory_wait = wait;
    }

    /// Waits a moment for other programs to free GPU memory, once the frame
    /// that ran out (`e`) has let go of what it took. False when they hold
    /// too little to be the reason (a twentieth of the GPU, or less than the
    /// frame had taken when it ran out: it is too large for the GPU more
    /// than they are in its way), or `deadline` has passed.
    fn wait_for_room(&self, deadline: Instant, e: &RenderError) -> bool {
        let start = self.device.memory_state();
        let now = Instant::now();
        let taken = match e {
            RenderError::OutOfMemory { shortage, .. } => shortage.memory.used.saturating_sub(start.used),
            _ => 0,
        };
        if now >= deadline || start.others() < start.total / 20 || start.others() < taken {
            return false;
        }
        // Until they have freed something worth trying again for; now and
        // then anyway (what little this one was short of may have come).
        let until = deadline.min(now + std::time::Duration::from_secs(2));
        while Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(50));
            if self.device.memory_state().free() > start.free() + (64 << 20) {
                break;
            }
        }
        true
    }

    /// `e` as the error of the frame at `t`, naming what was being drawn.
    fn shortage_at(&self, e: RenderError, t: f64) -> RenderError {
        let RenderError::Gpu(GpuError::OutOfMemory(shortage)) = e else {
            return e;
        };
        let what = self
            .active
            .as_ref()
            .zip(self.encoding)
            .and_then(|(a, g)| a.plan.groups.get(g).map(|g| group_label(&a.plan, g)))
            .unwrap_or_else(|| "the frame".into());
        RenderError::OutOfMemory { what, t, shortage }
    }

    /// Lets go of the textures kept from earlier frames, and keeps the plan
    /// and everything else: the next frame holds only what it draws.
    pub fn drop_kept(&mut self) {
        self.device.reclaim();
        self.mb_release.clear();
        self.other = Other::default();
        if let Some(a) = self.active.as_mut() {
            a.slots.fill(self.placeholder.clone());
            a.resident.fill(false);
            a.cache.fill(None);
            a.raster.fill(None);
            a.borrowed.fill(false);
            a.drawn.fill(0);
            a.alias.fill(None);
        }
        self.accum = None;
        self.acc = Bench::default();
        self.stacks.release();
        self.canvases.release();
        self.pool.clear();
    }

    /// Lets go of everything on the GPU that can be made again: frames in
    /// flight are waited for, then the document's textures, caches and
    /// decoders, and the 3D and particle passes' own go.
    pub fn release_gpu(&mut self) {
        self.device.reclaim();
        let diagnostics = std::mem::take(&mut self.diagnostics);
        self.release_document();
        self.diagnostics = diagnostics;
        self.mb_frame = None;
        self.mb_sample = None;
        self.mb_acc.clear();
        self.mb_release.clear();
        self.three = None;
        self.sprites = None;
    }

    /// `p` at the view's density: as it is when it already is, else
    /// resampled into a frame-sized texture (given back next frame).
    fn on_device_grid(
        &mut self,
        p: Placed,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<Placed, RenderError> {
        let v = self.view;
        let aligned = |o: f32| (o / v.px - (o / v.px).round()).abs() < 1e-3;
        if p.scale == v.px && aligned(p.origin[0]) && aligned(p.origin[1]) {
            return Ok(p);
        }
        let desc = TextureDesc {
            width: v.w,
            height: v.h,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        let tex = self.pool.lease(&self.device, desc)?;
        let taps = (v.px / p.scale).ceil().max(1.0);
        let mut prm = header(doc, t, v).to_vec();
        prm.extend([v.px, 0.0, 0.0, p.origin[0], p.origin[1], p.scale, taps]);
        list.dispatch(&self.kernels.utility("k_resample"), &tex, &[&p.tex], &prm);
        self.mb_release.push(tex.clone());
        Ok(Placed {
            tex,
            origin: [0.0, 0.0],
            scale: v.px,
        })
    }

    /// The bytes of the slots and raster textures `active` holds, and those of them
    /// that neither the last frame nor the one before it used: when it was used
    /// last, the slot or group, its bytes.
    fn held_and_cold(&self, active: &Active) -> (u64, Vec<(u64, Result<usize, usize>, u64)>) {
        let slot_bytes = tex_bytes(active.slot_desc);
        let mut held = 0u64;
        let mut cold: Vec<(u64, Result<usize, usize>, u64)> = Vec::new();
        for s in 0..active.slots.len() {
            if active.resident[s] {
                held += slot_bytes;
                if active.slot_used[s] + 1 < self.frame_no {
                    cold.push((active.slot_used[s], Ok(s), slot_bytes));
                }
            }
        }
        for g in 0..active.raster.len() {
            if let (Some(p), false) = (&active.raster[g], active.borrowed[g]) {
                let b = tex_bytes(p.tex.desc());
                held += b;
                if active.group_used[g] + 1 < self.frame_no {
                    cold.push((active.group_used[g], Err(g), b));
                }
            }
        }
        (held, cold)
    }

    /// What it holds from earlier frames though the last one doesn't need it.
    pub fn keeps(&self) -> Keeps {
        let cold = self.active.as_ref().map(|a| self.held_and_cold(a).1);
        Keeps {
            unused: cold.iter().flatten().map(|(_, _, bytes)| bytes).sum(),
            work: self.canvases.painter.bytes() + self.stacks.bytes() + self.acc.bytes(),
        }
    }

    /// Keeps frame-to-frame GPU memory under the budget, and a sixteenth of
    /// the GPU free for the frames and programs that come next: while
    /// resident slots and kept raster textures exceed it, the ones no frame
    /// needed lately are given back, oldest first. Their groups' caches are
    /// dropped, so they render again when next needed.
    fn trim_slots(&mut self, active: &mut Active) {
        let (mut held, mut cold) = self.held_and_cold(active);
        let m = self.device.memory_state();
        let short = (m.total / 16).saturating_sub(m.free());
        let budget = self.slot_budget.min(held.saturating_sub(short));
        // (No more than was kept while the GPU has little more room than that.)
        let most = match short {
            0 if m.free() > m.total / 8 => u64::MAX,
            0 => self.keeping.most,
            _ => self.keeping.bytes.saturating_sub(short),
        };
        self.keeping = Keeping {
            most: most.min(self.slot_budget),
            ..Default::default()
        };
        if held <= budget {
            return;
        }
        cold.sort_by_key(|c| c.0);
        for (_, which, bytes) in cold {
            if held <= budget {
                break;
            }
            held -= bytes;
            // Dropped, not pooled: the point is to free the memory.
            match which {
                Ok(s) => {
                    drop(std::mem::replace(&mut active.slots[s], self.placeholder.clone()));
                    active.resident[s] = false;
                    for &g in &active.slot_groups[s] {
                        active.cache[g] = None;
                    }
                }
                Err(g) => {
                    drop(active.raster[g].take());
                    active.drawn[g] = 0;
                    active.cache[g] = None;
                }
            }
        }
    }

    /// While a film is held to a limit of memory (one with packs), and the
    /// program would come near it if this frame took as much more as one did
    /// before: what can't be seen at `t` (other shots of a sequence, layers
    /// faded out) is given back before it is drawn, with what the pool keeps.
    /// What frames show is kept, so a film of one shot draws as fast as before.
    /// (On its own the renderer gives back only what it keeps past a third of
    /// the GPU's memory, or when the GPU is nearly full: a driver that runs on
    /// the CPU says all of the computer's memory is its own, so under a
    /// film's limit neither comes.)
    fn room_near_limit(&mut self, doc: &Document, t: f64, replanned: bool) {
        let Some((own, most)) = ultrafast_gpu::memory_limit() else {
            self.held_at = None;
            return;
        };
        match (replanned, self.held_at) {
            (true, _) => self.frame_took = 0,
            (false, Some(at)) => self.frame_took = self.frame_took.max(own.saturating_sub(at)),
            (false, None) => {}
        }
        self.held_at = Some(own);
        if own.saturating_add(self.frame_took) <= most / 8 * 7 {
            return;
        }
        let Some(mut active) = self.active.take() else { return };
        self.canvases.begin(doc, self.view, (t, 0.0), self.no_skip);
        let gone = self.let_go_of_unseen(&mut active, doc, t, 0);
        self.active = Some(active);
        // (What went wrong does so again as the frame is drawn.)
        if gone.is_ok_and(|n| n > 0) {
            self.pool.clear();
            self.device.reclaim();
            self.held_at = ultrafast_gpu::held_memory();
        }
    }

    /// Gives back resident slots and kept raster textures that nothing drawn
    /// at `t` uses, as [`Renderer::trim_slots`] gives back cold ones (not
    /// simulations': they go on unseen), if they come to `least` bytes or
    /// more. The bytes given back.
    fn let_go_of_unseen(
        &mut self,
        active: &mut Active,
        doc: &Document,
        t: f64,
        least: u64,
    ) -> Result<u64, RenderError> {
        let live = match self.no_skip {
            true => live_groups(&active.plan, At { t, frame: t }, &mut |i| {
                self.canvases.shows(&active.plan, doc, i)
            }),
            false => {
                self.learn(&active.plan, doc);
                live_shown(&active.plan, &self.facts, t, &[t], &mut |i| {
                    self.canvases.shows(&active.plan, doc, i)
                })
            }
        };
        self.canvases.failure()?;
        let kept = |g: usize| live[g] || active.plan.groups[g].kind == GroupKind::Sim;
        let slot_bytes = tex_bytes(active.slot_desc);
        let unseen_slot = |s: usize| active.resident[s] && !active.slot_groups[s].iter().any(|&g| kept(g));
        let unseen_raster = |g: usize| !kept(g) && !active.borrowed[g];
        let unseen: u64 = (0..active.slots.len()).filter(|&s| unseen_slot(s)).count() as u64 * slot_bytes
            + (0..active.raster.len())
                .filter(|&g| unseen_raster(g))
                .filter_map(|g| active.raster[g].as_ref())
                .map(|p| tex_bytes(p.tex.desc()))
                .sum::<u64>();
        if unseen == 0 || unseen < least {
            return Ok(0);
        }
        let mut gone = 0;
        for s in 0..active.slots.len() {
            if active.resident[s] && !active.slot_groups[s].iter().any(|&g| kept(g)) {
                drop(std::mem::replace(&mut active.slots[s], self.placeholder.clone()));
                active.resident[s] = false;
                for &g in &active.slot_groups[s] {
                    active.cache[g] = None;
                }
                gone += slot_bytes;
            }
        }
        for g in 0..active.raster.len() {
            if kept(g) || active.borrowed[g] {
                continue;
            }
            if let Some(p) = active.raster[g].take() {
                gone += tex_bytes(p.tex.desc());
                active.drawn[g] = 0;
                active.cache[g] = None;
            }
        }
        Ok(gone)
    }

    /// What the layers drawn now hold of GPU memory: (node or nodes,
    /// bytes), largest first. Frame-sized outputs go to the last group that
    /// wrote them. Layers the last frame drew and gave back as soon as
    /// nothing more read them are said "while drawn", with the most one of
    /// that name took (they were not all held at once).
    pub fn memory_by_layer(&self) -> Vec<(String, u64)> {
        let Some(a) = &self.active else { return Vec::new() };
        let mut out: Vec<(String, u64)> = Vec::new();
        let mut drawn: Vec<(String, u64)> = Vec::new();
        for &(g, b) in &self.freed {
            if g >= a.raster.len() || a.raster[g].is_some() {
                continue;
            }
            let label = format!("{} while drawn", group_label(&a.plan, &a.plan.groups[g]));
            match drawn.iter_mut().find(|(l, _)| *l == label) {
                Some((_, most)) => *most = (*most).max(b),
                None => drawn.push((label, b)),
            }
        }
        for (g, gr) in a.plan.groups.iter().enumerate() {
            if let (Some(p), false) = (&a.raster[g], a.borrowed[g]) {
                out.push((group_label(&a.plan, gr), tex_bytes(p.tex.desc())));
            }
        }
        out.extend(drawn);
        for (s, groups) in a.slot_groups.iter().enumerate() {
            if let (true, Some(&g)) = (a.resident[s], groups.iter().max_by_key(|&&g| a.group_used[g])) {
                out.push((group_label(&a.plan, &a.plan.groups[g]), tex_bytes(a.slot_desc)));
            }
        }
        out.sort_by_key(|(_, b)| std::cmp::Reverse(*b));
        out
    }

    /// ULTRAFAST_DEBUG_MEM=N: where GPU memory goes, on the first frame and
    /// every Nth after it, once it is recorded (its own peak included).
    fn debug_memory(&self, t: f64) {
        let Some(every) = std::env::var("ULTRAFAST_DEBUG_MEM")
            .ok()
            .map(|v| v.parse::<u64>().unwrap_or(1).max(1))
        else {
            return;
        };
        let peak = self.device.take_frame_peak();
        if !(self.frame_no - 1).is_multiple_of(every) {
            return;
        }
        let layers = self.memory_by_layer();
        let held: u64 = layers.iter().map(|l| l.1).sum();
        let m = self.device.memory_state();
        eprintln!(
            "mem: frame {} t={t:.3}: peak {} MiB, slots+rasters {} MiB in {} (budget {} MiB), pool {} MiB, stacks {} MiB, canvases {} MiB, acc {} MiB, sims {}, images {} MiB, allocated {}/{} MiB, device {} MiB, free {} MiB, rss {} MiB",
            self.frame_no,
            peak >> 20,
            held >> 20,
            layers.len(),
            self.slot_budget >> 20,
            self.pool.free_bytes >> 20,
            self.stacks.bytes() >> 20,
            self.canvases.painter.bytes() >> 20,
            self.acc.bytes() >> 20,
            self.sims.len(),
            self.images.bytes() >> 20,
            self.device.memory_allocated().0 >> 20,
            self.device.memory_allocated().1 >> 20,
            m.used >> 20,
            m.free() >> 20,
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|s| s.split_whitespace().nth(1)?.parse::<u64>().ok())
                .map_or(0, |pages| pages * 4096 >> 20)
        );
        let top: Vec<String> = layers
            .iter()
            .take(6)
            .map(|(what, b)| format!("{what} {}", ultrafast_gpu::human_bytes(*b)))
            .collect();
        eprintln!("mem:   largest: {}", top.join(", "));
        eprintln!("mem:   {}", self.device.memory_breakdown(8));
    }

    /// Uploads newly decoded images and converts them to the working space.
    fn prepare_images(&mut self, list: &mut CommandList) -> Result<(), RenderError> {
        let block = self.mode == Mode::Exact;
        let t0 = Instant::now();
        let fresh = self.images.poll(&self.device, block)?;
        self.image_wait += t0.elapsed().as_secs_f64();
        if fresh.is_empty() {
            return Ok(());
        }
        let prep = self.kernels.utility("k_prep_srgb8");
        for (src, raw) in fresh {
            let d = raw.desc();
            let tex = self.device.create_texture(TextureDesc {
                width: d.width,
                height: d.height,
                format: PixelFormat::Rgba16Float,
                cpu_readable: false,
            })?;
            list.dispatch(&prep, &tex, &[&raw], &[0.0, 0.0, d.width as f32, d.height as f32, 0.0]);
            self.images.mark_ready(&src, tex);
        }
        Ok(())
    }

    fn resource(
        &mut self,
        key: &str,
        node: &str,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<(Texture, Option<ResourceInfo>), RenderError> {
        if let Some(rest) = key.strip_prefix("video:") {
            let path = rest.split('\u{1f}').next().unwrap_or(rest);
            return self.video_frame(path, node, doc, t, list);
        }
        let raw = key
            .strip_prefix("image:")
            .or_else(|| key.strip_prefix("lut:"))
            .unwrap_or(key);
        // A sequence's key carries its node id after a unit separator.
        let raw = raw.split('\u{1f}').next().unwrap_or(raw);
        // Image sequences resolve to this frame's file.
        let resolved;
        let src = if raw.contains("{frame") && !node.is_empty() {
            resolved = ops::sequence_path(raw, &doc.nodes[node], t, doc.format.fps);
            self.images.request(&resolved);
            // The next frames decode on other threads while this one renders.
            for i in 1..=SEQUENCE_AHEAD {
                let next = ops::sequence_path(raw, &doc.nodes[node], t + i as f64 / doc.format.fps, doc.format.fps);
                if next != resolved {
                    self.images.prefetch(&next);
                }
            }
            if self.mode == Mode::Exact {
                self.prepare_images(list)?;
            }
            resolved.as_str()
        } else {
            // Still images are requested when the plan is built, but the LRU
            // may drop one before its first use (a cutout sequence filling
            // the cache while the image waits for its window): ask again,
            // or it stays a placeholder for the rest of an export.
            if !self.images.is_known(raw) {
                self.images.request(raw);
                if self.mode == Mode::Exact {
                    self.prepare_images(list)?;
                }
            }
            raw
        };
        match self.images.get(src) {
            Some(images::ImageState::Ready(t)) => {
                let d = t.desc();
                Ok((
                    t.clone(),
                    Some(ResourceInfo {
                        width: d.width,
                        height: d.height,
                    }),
                ))
            }
            Some(images::ImageState::Failed(e)) => {
                let e = e.clone();
                self.diagnose(node, e);
                Ok((self.placeholder.clone(), None))
            }
            _ => {
                self.media_pending += 1;
                Ok((self.placeholder.clone(), None))
            }
        }
    }

    /// The current frame of a `video` node, converted to the working space.
    /// Decoded frames arrive zero-copy from the hardware decoder (or as the
    /// decoder's bytes in GPU-visible memory); one pass per new source
    /// frame converts, turns upright and linearizes them into a node-owned
    /// texture.
    fn video_frame(
        &mut self,
        path: &str,
        node: &str,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<(Texture, Option<ResourceInfo>), RenderError> {
        let state = self.videos.entry(node.to_string()).or_default();
        if state.path != path {
            let full = media_path(&self.base_dir, path);
            *state = VideoState {
                path: path.to_string(),
                stamp: images::file_stamp(&full),
                ..Default::default()
            };
            match ultrafast_media::VideoSource::open(&self.device, &full) {
                Ok(s) => state.source = Some(s),
                Err(e) => state.error = Some(e.to_string()),
            }
        }
        if let Some(e) = state.error.clone() {
            self.diagnose(node, e);
            return Ok((self.placeholder.clone(), None));
        }
        let source = state.source.as_ref().unwrap();
        let info = ResourceInfo {
            width: source.info.width,
            height: source.info.height,
        };
        let tau = ops::video_time(&doc.nodes[node], t, source.info.duration);
        let waited = source.waited();
        let frame = source.frame_at(tau, self.mode == Mode::Exact);
        self.media_wait += source.waited() - waited;
        let frame = match frame {
            Ok(f) => f,
            Err(e) => {
                state.error = Some(e.to_string());
                self.diagnose(node, e.to_string());
                return Ok((self.placeholder.clone(), None));
            }
        };
        let Some(frame) = frame else {
            self.media_pending += 1;
            return Ok(match &state.prepared {
                Some(p) => (p.clone(), Some(info)),
                None => (self.placeholder.clone(), Some(info)),
            });
        };
        if state.prepared.is_none() || state.prepared_pts != Some(frame.pts) {
            if state.prepared.is_none() {
                state.prepared = Some(self.device.create_texture(TextureDesc {
                    width: info.width,
                    height: info.height,
                    format: PixelFormat::Rgba16Float,
                    cpu_readable: false,
                })?);
            }
            let tex = state.prepared.clone().unwrap();
            let mut p = vec![0.0, 0.0, info.width as f32, info.height as f32];
            p.extend(source.format.params(source.info.rotation));
            let kernel = self.kernels.utility("k_prep_video");
            #[cfg(all(target_os = "macos", not(feature = "vulkan")))]
            let (input, data) = (frame.texture(), BufferBinding::Data(&[0u8; 16]));
            #[cfg(not(all(target_os = "macos", not(feature = "vulkan"))))]
            let (input, data) = (&self.placeholder, BufferBinding::Buffer(frame.buffer()));
            list.dispatch_ex(
                &kernel,
                &tex,
                &[input],
                &p,
                Bindings {
                    buffers: &[data],
                    ..Default::default()
                },
            );
            state.prepared_pts = Some(frame.pts);
            // The decoded frame must outlive the GPU work reading it.
            self.retained.push_back((self.frame_no, frame));
        }
        Ok((state.prepared.clone().unwrap(), Some(info)))
    }

    /// Renders `mb.samples` sub-frames across the shutter (more where
    /// things move fast, up to `mb.max_samples`) and averages them layer by
    /// layer, as a compositor blurs each moving layer. Every
    /// group runs in one phase: groups that read nothing moving run once, at
    /// the frame's time, first (phase 0); groups holding a moving layer run
    /// per sample, in waves (odd phases), chained to the sampled groups of
    /// their wave they read; a sampled group read by a later phase is
    /// averaged across the samples, and the groups that read it run once,
    /// after its wave (even phases), on that average. A frame where nothing
    /// moves renders once.
    fn encode_motion_blur(
        &mut self,
        active: &mut Active,
        doc: &Document,
        t: f64,
        mb: ultrafast_graph::MotionBlur,
        list: &mut CommandList,
        report: &mut FrameReport,
    ) -> Result<Placed, RenderError> {
        let span = mb.shutter / doc.format.fps;
        let (t0, t1) = (t - span / 2.0, t + span / 2.0);
        self.learn(&active.plan, doc);
        let facts = self.facts.clone();
        // What shows, nodes and groups.
        let (nodes, shown, hidden) = match self.no_skip {
            true => {
                let roots = output_nodes(&active.plan);
                let (nodes, shown) = live_unless(&active.plan, t.into(), &roots, |_| false, &mut |i| {
                    self.canvases.shows(&active.plan, doc, i)
                });
                (nodes, shown, Vec::new())
            }
            false => live_shown_nodes(&active.plan, &facts, t, &[t0, t1], &mut |i| {
                self.canvases.shows(&active.plan, doc, i)
            }),
        };
        self.canvases.failure()?;
        let moving = match self.mb_full {
            true => vec![true; active.plan.nodes.len()],
            false => {
                self.keep_stacks(&active.plan, doc, &shown)?;
                // (Whatever fades, as it did before: it may still move.)
                let now = match self.no_skip {
                    true => None,
                    false => {
                        let roots = output_nodes(&active.plan);
                        let all = live_unless(&active.plan, t.into(), &roots, |_| false, &mut |i| {
                            self.canvases.shows(&active.plan, doc, i)
                        });
                        self.canvases.failure()?;
                        Some(all.0)
                    }
                };
                self.moving_nodes(&active.plan, doc, &nodes, now.as_deref().unwrap_or(&nodes), t0, t1)
            }
        };
        let n = match mb.max_samples {
            Some(max) if max > mb.samples => {
                self.place_moving(&active.plan, doc, &moving, &shown, t)?;
                // Motion measured in device texels: a larger view takes more
                // samples for the same move, so it blurs as smoothly.
                let stacks = self.stacks_motion(&active.plan, doc, &moving, &shown, [t0, t, t1])?;
                let canvases = self.canvases.travel(&active.plan, &shown);
                let rest = self.motion_extent_px(&active.plan, doc, &moving, &shown, t0, t1);
                mb.samples_for(stacks.max(canvases).max(rest / self.view.px as f64))
            }
            _ => mb.samples_for(0.0),
        };
        let plan = &active.plan;
        let ng = plan.groups.len();
        // What reaches the output this frame (every sample shares the
        // frame's windows).
        let at: Vec<f64> = (0..n)
            .map(|s| t - span / 2.0 + span * (s as f64 + 0.5) / n as f64)
            .collect();
        let live = match self.no_skip {
            true => live_groups(plan, t, &mut |i| self.canvases.shows(plan, doc, i)),
            // (The same as before, unless one that hides itself now does not
            // at all of them, or does at these only.)
            false if hidden.iter().all(|&(i, all)| facts.hides(plan, i, t, &at) == Some(all)) => shown,
            false => live_shown(plan, &facts, t, &at, &mut |i| self.canvases.shows(plan, doc, i)),
        };
        self.canvases.failure()?;
        let mut here: Vec<bool> = plan.groups.iter().map(|g| g.nodes.iter().any(|&m| moving[m])).collect();
        // What goes as one is drawn once.
        let carried = self.carry(plan, doc, &moving, &live, &mut here, [t0, t, t1], n as usize)?;
        // A composite of several moving layers (a camera move pushed down
        // onto every vector layer) is sampled with them: an average of
        // each layer on its own would hold a texture per layer through the
        // frame (hundreds under a camera), its own samples one; and the
        // average of the composites is the exact blur where layers overlap.
        for (g, gr) in plan.groups.iter().enumerate() {
            if gr.kind == GroupKind::Fused && !here[g] && !plan.post[g] {
                let moving_in = gr
                    .textures
                    .iter()
                    .filter(|ts| matches!(ts, TexSource::Group(i) if here[*i]))
                    .count();
                here[g] = moving_in >= MB_SAMPLE_COMPOSITE;
            }
        }
        if !self.mb_full {
            self.sample_what_meets(plan, &live, &mut here);
        }
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); ng];
        for (c, gr) in plan.groups.iter().enumerate() {
            for ts in &gr.textures {
                if let TexSource::Group(s) = *ts {
                    consumers[s].push(c);
                }
            }
        }
        // The groups that write each slot (a group pinned below must keep
        // what it made from them).
        let mut writers: Vec<Vec<usize>> = vec![Vec::new(); active.slots.len().max(plan.slot_count)];
        for (k, gr) in plan.groups.iter().enumerate() {
            let writes = match gr.kind {
                GroupKind::Fused | GroupKind::Stack | GroupKind::Render3D | GroupKind::Sim => true,
                // (Any other draws into a texture of its own.)
                GroupKind::Canvas => k + 1 == ng,
                _ => false,
            };
            if writes && gr.output < writers.len() {
                writers[gr.output].push(k);
            }
        }
        // An average of every sampled group that a later phase reads, and a
        // texture of its own for every group pinned below, last until the
        // frame is done: with many layers moving (a camera over a crowd)
        // that is more than a GPU holds, however few the samples. Past
        // `hold` of them, what reads the averages is sampled too, a step
        // nearer the output each time (a composite of k layers then holds
        // one average where they held k), and then what is pinned; at the
        // end only the output is averaged, and the frame needs what it
        // needs without motion blur, taking longer. The same at any size,
        // so a preview blurs as the export does.
        let hold = self.mb_hold;
        let mut promoted = 0;
        let (phase, crosses, pinned) = loop {
            let phase = mb_phases(plan, &here, &live);
            let sampled = |g: usize| phase[g] % 2 == 1;
            let turn = |g: usize| (phase[g], carried.pieces(g));
            // Read by a later phase: what it makes must last until then.
            let crosses: Vec<bool> = (0..ng)
                .map(|g| consumers[g].iter().any(|&c| turn(c) > turn(g)))
                .collect();
            // A group that runs once and crosses, with a slot that another
            // group writes while it is still needed (or itself, when it runs a
            // few times), renders into a texture of its own this frame.
            let pinned: Vec<usize> = (0..ng)
                .filter(|&g| {
                    let gr = &plan.groups[g];
                    !sampled(g)
                        && crosses[g]
                        && live[g]
                        && matches!(gr.kind, GroupKind::Fused | GroupKind::Stack)
                        && !gr.is_static
                        && writers
                            .get(gr.output)
                            .is_some_and(|ws| carried.pieces(g) > 1 || ws.iter().any(|&k| (turn(k), k) > (turn(g), g)))
                })
                .collect();
            let averaged = (0..ng).filter(|&g| live[g] && sampled(g) && crosses[g]).count();
            if averaged + pinned.len() <= hold {
                break (phase, crosses, pinned);
            }
            // (Composites, stacks and blurs: the same whenever they run. A
            // 3D scene is drawn only as often as it moves itself, particles
            // and simulations are stepped once a frame, and finishing looks
            // run on the blurred image.)
            let can = |c: usize| {
                !here[c]
                    && carried.get(c).is_none()
                    && live[c]
                    && !plan.post[c]
                    && matches!(
                        plan.groups[c].kind,
                        GroupKind::Fused | GroupKind::Stack | GroupKind::Canvas | GroupKind::Blur
                    )
            };
            let readers: Vec<usize> = (0..ng)
                .filter(|&c| {
                    can(c)
                        && plan.groups[c].textures.iter().any(
                            |ts| matches!(*ts, TexSource::Group(i) if live[i] && sampled(i) && phase[i] < phase[c]),
                        )
                })
                .collect();
            let more = match readers.is_empty() {
                false => readers,
                true => pinned.iter().copied().filter(|&g| can(g)).collect(),
            };
            if more.is_empty() {
                break (phase, crosses, pinned);
            }
            promoted += more.len();
            for g in more {
                here[g] = true;
            }
        };
        let sampled: Vec<bool> = phase.iter().map(|p| p % 2 == 1).collect();
        if !(0..ng).any(|g| sampled[g] && live[g]) {
            report.mb_samples = 1;
            // (Particles blur themselves, whatever else moves.)
            let drawn = |g: usize| plan.groups[g].kind == GroupKind::Particles && live[g];
            if (0..ng).any(drawn) {
                self.mb_frame = Some(MbFrame {
                    crosses: vec![false; ng],
                    pinned: vec![false; ng],
                    span,
                    moving: Arc::new(moving),
                    turn: vec![(0, 1); ng],
                });
            }
            let done = self.encode_groups(active, doc, t, list, report);
            self.mb_frame = None;
            return done;
        }
        // Where outputs are read at any instant of the shutter: one region
        // for the whole frame, so layers that hold still are drawn once.
        let times: Vec<f64> = std::iter::once(t)
            .chain((0..n).map(|s| t - span / 2.0 + span * (s as f64 + 0.5) / n as f64))
            .collect();
        self.needs = self
            .canvases
            .needs(plan, doc, &times, self.frame_t, self.view.px as f64, &carried);
        report.mb_samples = n;
        report.mb_split = (0..ng).rev().find(|&g| sampled[g] && live[g]).unwrap_or(0);
        report.mb_once = (0..ng).filter(|&g| !sampled[g] && live[g]).count();
        report.mb_held = (0..ng).filter(|&g| live[g] && sampled[g] && crosses[g]).count() + pinned.len();
        if std::env::var_os("ULTRAFAST_DEBUG_MB").is_some() {
            let names: Vec<&str> = moving
                .iter()
                .enumerate()
                .filter(|(_, m)| **m)
                .map(|(i, _)| plan.nodes[i].id.as_str())
                .collect();
            let per: Vec<String> = (0..ng)
                .filter(|&g| sampled[g] && live[g])
                .map(|g| format!("g{g}@{}", phase[g]))
                .collect();
            eprintln!(
                "t={t:.3} {} once ({} pinned), {} held ({promoted} sampled to hold fewer), sampled {}; moving: {}",
                report.mb_once,
                pinned.len(),
                report.mb_held,
                per.join(" "),
                names.join(" ")
            );
        }
        let mut pins = vec![false; ng];
        for &g in &pinned {
            pins[g] = true;
        }
        self.mb_frame = Some(MbFrame {
            crosses,
            pinned: pins,
            span,
            moving: Arc::new(moving),
            turn: (0..ng).map(|g| (phase[g], carried.pieces(g))).collect(),
        });
        let mut installed = Vec::new();
        let out = self.motion_blur_phases(active, doc, t, n, span, &carried, &live, &mut installed, list, report);
        self.mb_frame = None;
        self.mb_sample = None;
        self.mb_times = None;
        self.mb_pieces.clear();
        self.mb_acc.clear();
        // Pinned textures and averages are this frame's only; they go back
        // to the pool once the next frame is under way.
        for g in pinned.into_iter().chain(installed) {
            if let Some(p) = active.raster[g].take() {
                self.mb_release.push(p.tex);
            }
        }
        out
    }

    /// Adds to the groups `here` that are sampled for what they hold those
    /// that show some of it and meet something else that moves, in a group
    /// that reads both or on a canvas: averages laid over one another are not
    /// what is seen where both go. (What reads the last of them runs once, on
    /// its average: so do a picture's glow and all else that is made of one
    /// thing that moves, whichever way it is put together again.) A few layers
    /// that meet are averaged each on its own, as they are in films drawn layer
    /// by layer ([`MB_SAMPLE_COMPOSITE`]), unless a canvas moves one of them. So
    /// are a few that a canvas lays over the picture of a whole scene, as a film
    /// does its words over a shot.
    fn sample_what_meets(&self, plan: &Plan, live: &[bool], here: &mut [bool]) {
        let ng = plan.groups.len();
        let drawn = |g: usize| live[g] && !plan.post[g];
        if !(0..ng).any(|g| drawn(g) && plan.groups[g].kind == GroupKind::Canvas) {
            return;
        }
        let phase = mb_phases(plan, here, live);
        // (Which of what it reads, and which group that is.)
        let moving = |g: usize| {
            plan.groups[g]
                .textures
                .iter()
                .enumerate()
                .filter_map(|(k, ts)| match *ts {
                    TexSource::Group(i) if live[i] && phase[i] > 0 => Some((k, i)),
                    _ => None,
                })
        };
        // The group that all of what moves in each comes from, how many layers
        // that is, and those groups where too many meet.
        let mut from = vec![usize::MAX; ng];
        let mut layers = vec![0usize; ng];
        let mut meets = vec![false; ng];
        for g in (0..ng).filter(|&g| drawn(g) && phase[g] > 0) {
            let mut of: Vec<usize> = moving(g).map(|(_, i)| from[i]).collect();
            of.sort_unstable();
            of.dedup();
            let own = match plan.groups[g].kind {
                GroupKind::Canvas => self.canvases.movers(plan, g),
                _ => here[g] as usize,
            };
            layers[g] = of.iter().fold(own, |n, &i| n.saturating_add(layers[i]));
            // (What a canvas shows of others is one layer there, however many it is made
            // of.)
            let few = || {
                let scenes = || of.iter().filter(|&&i| layers[i] >= MB_SAMPLE_COMPOSITE);
                if own + of.len() >= MB_SAMPLE_COMPOSITE || scenes().count() != 1 {
                    return false;
                }
                let scene = |(_, i): &(usize, usize)| layers[from[*i]] >= MB_SAMPLE_COMPOSITE;
                let (under, over): (Vec<_>, Vec<_>) = moving(g).partition(scene);
                let [over, under] = [over, under].map(|all| all.into_iter().map(|(k, _)| k).collect::<Vec<_>>());
                self.canvases.lies_over(plan, g, &over, &under)
            };
            meets[g] = of.len() + here[g] as usize > 1
                && (layers[g] >= MB_SAMPLE_COMPOSITE && !few()
                    || moving(g).any(|(k, _)| self.canvases.moves_picture(plan, g, k)));
            from[g] = match of[..] {
                [one] if !here[g] => one,
                _ => g,
            };
        }
        for g in (0..ng).rev().filter(|&g| drawn(g) && phase[g] > 0) {
            if meets[g] {
                moving(g).for_each(|(_, i)| meets[i] = true);
            }
            let can = matches!(
                plan.groups[g].kind,
                GroupKind::Fused | GroupKind::Stack | GroupKind::Canvas | GroupKind::Blur
            );
            here[g] |= meets[g] && can;
        }
    }

    /// The phases of a motion-blurred frame, in order. Returns the output.
    #[allow(clippy::too_many_arguments)]
    fn motion_blur_phases(
        &mut self,
        active: &mut Active,
        doc: &Document,
        t: f64,
        n: u32,
        span: f64,
        carried: &carry::Carried,
        live: &[bool],
        installed: &mut Vec<usize>,
        list: &mut CommandList,
        report: &mut FrameReport,
    ) -> Result<Placed, RenderError> {
        let ng = active.plan.groups.len();
        let (crosses, turn) = match &self.mb_frame {
            Some(f) => (f.crosses.clone(), f.turn.clone()),
            None => Default::default(),
        };
        let phase: Vec<u32> = turn.iter().map(|t| t.0).collect();
        let last = phase.iter().copied().max().unwrap_or(0);
        for p in 0..=last {
            if p % 2 == 0 {
                let only: Vec<bool> = (0..ng).map(|g| turn[g] == (p, 1) && live[g]).collect();
                if only.iter().any(|&o| o) {
                    let pass = Pass {
                        only: Some(&only),
                        keep_bounds: p > 0,
                        ..Default::default()
                    };
                    self.encode_groups_masked(active, doc, t, list, report, pass)?;
                }
                if p == 0 {
                    // (Those that are drawn the fewest times first: the others
                    // may show them.)
                    for k in carried.counts().into_iter().rev() {
                        let only: Vec<bool> = (0..ng).map(|g| turn[g] == (0, k) && live[g]).collect();
                        self.pieces(active, doc, (t, span), carried.times(k).into(), &only, list, report)?;
                    }
                }
                continue;
            }
            // A wave: its groups per sample; those a later phase reads (and
            // the output) are averaged.
            self.mb_acc.clear();
            self.mb_acc.resize_with(ng, || None);
            for g in 0..ng {
                if phase[g] == p && (crosses[g] || g == ng - 1) {
                    self.mb_acc[g] = Some(MbAccum::default());
                }
            }
            let mut only: Vec<bool> = (0..ng).map(|g| phase[g] == p && live[g]).collect();
            // A stack or a canvas that nothing else in the wave reads, or is
            // read by, draws all its samples at once; so does a canvas that
            // reads some, when all their samples are there.
            let times = sample_times(t, span, n);
            let mut after = Vec::new();
            for g in (0..ng).rev() {
                let kind = active.plan.groups[g].kind;
                if !only[g] || !matches!(kind, GroupKind::Stack | GroupKind::Canvas) {
                    continue;
                }
                let reads = |a: usize, b: usize| active.plan.groups[a].textures.contains(&TexSource::Group(b));
                if (0..ng).any(|k| (only[k] || after.contains(&k)) && reads(k, g)) {
                    continue;
                }
                if (0..ng).any(|k| only[k] && reads(g, k)) {
                    if kind == GroupKind::Canvas && !self.mb_full {
                        only[g] = false;
                        after.push(g);
                    }
                    continue;
                }
                only[g] = false;
                let acc = self.mb_acc[g].take();
                match self.blur_stack(active, g, doc, &times, &HashMap::new(), list, report, installed) {
                    // (More than the GPU reads at once with all its samples:
                    // it is drawn a sample at a time, with the rest.)
                    Err(RenderError::TooMuchAtOnce(..)) => {
                        only[g] = true;
                        self.mb_acc[g] = acc;
                    }
                    drawn => drawn?,
                }
            }
            if !only.iter().any(|o| *o) {
                continue;
            }
            self.wave(active, doc, (t, span), &times, only, after, list, report, installed)?;
        }
        Ok(placed_output(active, ng - 1))
    }

    /// Draws the groups `only` at each of `times`, and keeps what others read
    /// of that until the frame is done.
    #[allow(clippy::too_many_arguments)]
    fn pieces(
        &mut self,
        active: &mut Active,
        doc: &Document,
        (t, span): (f64, f64),
        times: Arc<[f64]>,
        only: &[bool],
        list: &mut CommandList,
        report: &mut FrameReport,
    ) -> Result<(), RenderError> {
        let crosses = |g: usize| self.mb_frame.as_ref().is_some_and(|f| f.crosses[g]);
        let from: Vec<usize> = (0..only.len()).filter(|&g| only[g] && crosses(g)).collect();
        let mut kept = Kept::default();
        self.mb_spots = self.spots(&active.plan, doc, only, &active.bounds, shutter(t, span))?;
        for (s, &at) in times.iter().enumerate() {
            self.mb_sample = Some((s as u32, times.len() as u32, t, span));
            self.mb_times = Some(times.clone());
            let pass = Pass {
                only: Some(only),
                keep_bounds: true,
                ..Default::default()
            };
            let drawn = self.encode_groups_masked(active, doc, at, list, report, pass);
            (self.mb_sample, self.mb_times) = (None, None);
            drawn?;
            self.keep_sample(active, &from, only, s + 1 == times.len(), t, &mut kept, list)?;
        }
        self.mb_release.append(&mut kept.back);
        self.mb_pieces.extend(kept.samples);
        Ok(())
    }

    /// Runs the groups `only` of a wave at every sample, and averages those
    /// that are read later. `after`: canvases that read them, and draw all
    /// their samples at once when those are there.
    #[allow(clippy::too_many_arguments)]
    fn wave(
        &mut self,
        active: &mut Active,
        doc: &Document,
        (t, span): (f64, f64),
        times: &[f64],
        mut only: Vec<bool>,
        mut after: Vec<usize>,
        list: &mut CommandList,
        report: &mut FrameReport,
        installed: &mut Vec<usize>,
    ) -> Result<(), RenderError> {
        let ng = only.len();
        let n = times.len() as u32;
        // What those read of the wave: it lasts until they are drawn.
        let mut from: Vec<usize> = (0..ng)
            .filter(|&k| {
                let reads = |g: &usize| active.plan.groups[*g].textures.contains(&TexSource::Group(k));
                only[k] && after.iter().any(reads)
            })
            .collect();
        if let Some(f) = &mut self.mb_frame {
            from.iter().for_each(|&k| f.crosses[k] = true);
        }
        let mut kept = Kept::default();
        self.mb_spots = self.spots(&active.plan, doc, &only, &active.bounds, shutter(t, span))?;
        let mut s = 0;
        while s < n {
            let run = |this: &mut Self, active: &mut Active, only: &[bool], list: &mut CommandList, report: &mut _| {
                this.mb_sample = Some((s, n, t, span));
                let pass = Pass {
                    only: Some(only),
                    keep_bounds: true,
                    ..Default::default()
                };
                let r = this.encode_groups_masked(active, doc, times[s as usize], list, report, pass);
                this.mb_sample = None;
                r.map(drop)
            };
            run(self, active, &only, list, report)?;
            // (Those that show too much of the frame, or too many: a sample
            // at a time after all, with the rest.)
            if s == 0 && self.area_of(active, &from) * n as f64 > MB_KEPT {
                let these: Vec<bool> = (0..ng).map(|g| after.contains(&g)).collect();
                run(self, active, &these, list, report)?;
                after.drain(..).for_each(|g| only[g] = true);
                from.clear();
            }
            self.keep_sample(active, &from, &only, s + 1 == n, t, &mut kept, list)?;
            s += 1;
        }
        let mut late = vec![false; ng];
        for g in after {
            let own: HashMap<usize, Vec<Placed>> = active.plan.groups[g]
                .textures
                .iter()
                .enumerate()
                .filter_map(|(k, ts)| match ts {
                    TexSource::Group(s) => Some((k, kept.samples.get(s)?.clone())),
                    _ => None,
                })
                // (One that is the same at all of them is one picture.)
                .filter(|(_, all)| all.iter().any(|p| p.tex.id() != all[0].tex.id()))
                .collect();
            let acc = self.mb_acc[g].take();
            match self.blur_stack(active, g, doc, times, &own, list, report, installed) {
                Err(RenderError::TooMuchAtOnce(..)) if acc.is_some() => late[g] = true,
                drawn => drawn?,
            }
        }
        for tex in kept.back {
            self.pool.give_back(tex);
        }
        // Those that read more than the GPU does at once, with the pictures of
        // all samples, are drawn a sample at a time after all, and what they
        // read again with them.
        if late.contains(&true) {
            let own = late.iter().map(|&l| l.then(MbAccum::default)).collect();
            let done = std::mem::replace(&mut self.mb_acc, own);
            let again = (0..ng).map(|g| only[g] || late[g]).collect();
            self.wave(
                active,
                doc,
                (t, span),
                times,
                again,
                Vec::new(),
                list,
                report,
                installed,
            )?;
            self.mb_acc = done;
        }
        for g in 0..ng {
            if let Some(acc) = self.mb_acc[g].take() {
                self.encoding = Some(g);
                self.mb_install(active, g, acc, n, t, list, installed)?;
            }
        }
        Ok(())
    }

    /// How many frames the outputs of the groups `from` are large, together.
    fn area_of(&self, active: &Active, from: &[usize]) -> f64 {
        let area = |g: &usize| {
            let d = placed_output(active, *g).tex.desc();
            d.width as f64 * d.height as f64
        };
        from.iter().map(area).sum::<f64>() / (self.view.w as f64 * self.view.h as f64)
    }

    /// Keeps what the groups `from` show now, at a sample, for what reads all
    /// samples at once. `only`: the groups that are drawn at each.
    #[allow(clippy::too_many_arguments)]
    fn keep_sample(
        &mut self,
        active: &mut Active,
        from: &[usize],
        only: &[bool],
        last: bool,
        t: f64,
        kept: &mut Kept,
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        let mut here: HashMap<usize, Placed> = HashMap::new();
        for &g in from {
            let mut f = g;
            while let Some(src) = active.alias[f] {
                f = src;
            }
            if !here.contains_key(&f) {
                let now = placed_output(active, f);
                let own = active.raster[f].is_some() && !active.borrowed[f];
                let p = match own {
                    // (Drawn afresh at the next sample, into another.)
                    true if only[f] && !last => {
                        active.raster[f] = None;
                        active.drawn[f] = 0;
                        active.cache[f] = None;
                        kept.back.push(now.tex.clone());
                        now
                    }
                    true => now,
                    // (Another group draws there before long.)
                    false => {
                        let d = now.tex.desc();
                        let tex = self.pool.lease(&self.device, d)?;
                        let p = [t as f32, 1.0, d.width as f32, d.height as f32];
                        list.dispatch(&self.kernels.utility("k_copy"), &tex, &[&now.tex], &p);
                        kept.back.push(tex.clone());
                        Placed { tex, ..now }
                    }
                };
                here.insert(f, p);
            }
            kept.samples.entry(g).or_default().push(here[&f].clone());
        }
        Ok(())
    }

    /// Draws stack (or canvas) `gi` averaged over `times`, in a texture that
    /// is the frame's only. `own`: a canvas's inputs that are another picture
    /// at each of them.
    #[allow(clippy::too_many_arguments)]
    fn blur_stack(
        &mut self,
        active: &mut Active,
        gi: usize,
        doc: &Document,
        times: &[f64],
        own: &HashMap<usize, Vec<Placed>>,
        list: &mut CommandList,
        report: &mut FrameReport,
        installed: &mut Vec<usize>,
    ) -> Result<(), RenderError> {
        self.encoding = Some(gi);
        active.group_used[gi] = self.frame_no;
        let px = self.view.px;
        let inputs: Vec<Placed> = active.plan.groups[gi]
            .textures
            .iter()
            .map(|ts| match ts {
                TexSource::Group(s) if active.group_used[*s] == self.frame_no => placed_output(active, *s),
                _ => Placed {
                    tex: self.placeholder.clone(),
                    origin: [0.0, 0.0],
                    scale: px,
                },
            })
            .collect();
        let mut own = own.clone();
        own.extend(self.pieces_of(&active.plan, gi));
        let last = gi + 1 == active.plan.groups.len();
        let region = self.needs.region(gi).filter(|_| !last).map(|r| Region::on_grid(r, px));
        let run = stack_draw::Run::All(times);
        let (plan, bounds) = (&active.plan, &active.bounds);
        let (placed, bounds) = match plan.groups[gi].kind {
            GroupKind::Canvas => {
                let onto = match last {
                    true => canvas::Onto::Frame(self.pool.lease(&self.device, active.slot_desc)?),
                    false => canvas::Onto::Own(None),
                };
                let (placed, b, _) =
                    self.encode_canvas(plan, gi, &inputs, &own, bounds, region, doc, run, onto, list)?;
                (placed, b)
            }
            _ => {
                let tex = self
                    .pool
                    .lease(&self.device, region.map_or(active.slot_desc, |r| r.desc()))?;
                let b = self.encode_stack(plan, gi, &inputs, bounds, region, doc, run, &tex, list)?;
                let origin = region.map_or([0.0, 0.0], |r| r.origin(px));
                (Placed { tex, origin, scale: px }, b)
            }
        };
        let bounds = match self.needs.cut(gi) {
            Some(r) => {
                self.cut_off(&placed, r, times[0], list);
                intersect(bounds, r)
            }
            None => bounds,
        };
        report.kernels_run += 1;
        self.install(active, gi, placed, bounds, installed);
        self.time_group(&active.plan, gi, list)
    }

    /// Clears what `p` holds right of or below `r` (frame px): its texture has
    /// more room.
    fn cut_off(&self, p: &Placed, r: ops::Rect, t: f64, list: &mut CommandList) {
        let k = self.kernels.utility("k_clear_part");
        let d = p.tex.desc();
        let end = |k: usize, size: u32| {
            let at = ((r[k + 2] - p.origin[k] as f64) / p.scale as f64).ceil();
            at.clamp(0.0, size as f64) as u32
        };
        let (x, y) = (end(0, d.width), end(1, d.height));
        for (from, size) in [((x, 0), (d.width - x, d.height)), ((0, y), (x, d.height - y))] {
            if size.0 == 0 || size.1 == 0 {
                continue;
            }
            let mut params = whole(&p.tex, t).to_vec();
            params.extend([from.0 as f32, from.1 as f32]);
            let b = Bindings {
                grid: Some(size),
                threadgroup: Some((16, 16)),
                ..Default::default()
            };
            list.dispatch_ex(&k, &p.tex, &[], &params, b);
        }
    }

    /// The inputs of group `gi` that were drawn a few times in this frame.
    fn pieces_of(&self, plan: &Plan, gi: usize) -> HashMap<usize, Vec<Placed>> {
        let of = |(k, ts): (usize, &TexSource)| match ts {
            TexSource::Group(s) => Some((k, self.mb_pieces.get(s)?.clone())),
            _ => None,
        };
        plan.groups[gi].textures.iter().enumerate().filter_map(of).collect()
    }

    /// Adds the output of sampled group `gi` (as its readers see it now) to
    /// its average: a running sum when frame-sized, else a copy of each
    /// sample, summed over their union once the wave is done.
    fn mb_collect(
        &mut self,
        gi: usize,
        out: Placed,
        bounds: ops::Rect,
        kind: GroupKind,
        doc: &Document,
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        let Some((_, n, t, _)) = self.mb_sample else {
            return Ok(());
        };
        let Some(mut acc) = self.mb_acc.get_mut(gi).and_then(Option::take) else {
            return Ok(());
        };
        acc.bounds = [
            acc.bounds[0].min(bounds[0]),
            acc.bounds[1].min(bounds[1]),
            acc.bounds[2].max(bounds[2]),
            acc.bounds[3].max(bounds[3]),
        ];
        let frame = TextureDesc {
            width: self.view.w,
            height: self.view.h,
            format: PixelFormat::Rgba32Float,
            cpu_readable: false,
        };
        // Large outputs (a frame-sized slot, particles all over) go into a
        // running sum over the frame and wherever else they are read; small
        // ones (a word) are copied and summed over their union at the end.
        let d = out.tex.desc();
        // Drawn elsewhere than the frame, or only where a canvas draws
        // anything (each sample in the same place): a sum on its own grid.
        let canvas = kind == GroupKind::Canvas;
        let apart = (canvas || self.needs.region(gi).is_some()) && (d.width, d.height) != (frame.width, frame.height);
        let large = out.scale == self.view.px
            && (canvas || d.width as u64 * d.height as u64 * 4 >= frame.width as u64 * frame.height as u64);
        if acc.sum.is_some() || (large && acc.stash.is_empty()) {
            // The texels (of the view's grid) the sample covers, and those
            // of them anything reads: a part drawn around (0, 0) for a blur
            // that a camera moves into place is read there, not in the
            // frame (a sum of the frame alone kept its lower right quarter).
            let px = self.view.px as f64;
            let (x, y) = (
                (out.origin[0] as f64 / px).round() as i64,
                (out.origin[1] as f64 / px).round() as i64,
            );
            let mine = [x, y, x + d.width as i64, y + d.height as i64];
            let in_frame = [0, 0, frame.width as i64, frame.height as i64];
            let want = match (apart, self.needs.get(gi).copied().flatten()) {
                (true, _) => mine,
                (false, Some(r)) => {
                    let read = [
                        (r[0] / px).floor() as i64,
                        (r[1] / px).floor() as i64,
                        (r[2] / px).ceil() as i64,
                        (r[3] / px).ceil() as i64,
                    ];
                    meet(mine, read)
                }
                (false, None) => meet(mine, in_frame),
            };
            let first = acc.sum.is_none();
            let bucket = |v: i64| (v.max(1) as u32).div_ceil(RASTER_BUCKET) as i64 * RASTER_BUCKET as i64;
            let stepped = |r: [i64; 4]| [r[0], r[1], r[0] + bucket(r[2] - r[0]), r[1] + bucket(r[3] - r[1])];
            let nothing = |r: [i64; 4]| r[0] >= r[2] || r[1] >= r[3];
            let cover = match (&acc.sum, apart) {
                (Some(_), _) => acc.cover,
                (None, true) => mine,
                // (Not the frame, too, for what a camera shows from far
                // outside.)
                (None, false) if !nothing(want) && nothing(meet(want, in_frame)) => {
                    let most = reach::nine_frames([in_frame[2], in_frame[3]]);
                    stepped(reach::held(want, in_frame, most))
                }
                (None, false) => in_frame,
            };
            // (No more than a raster: a sum is a texture too.)
            let all = [
                cover[0].min(want[0]),
                cover[1].min(want[1]),
                cover[2].max(want[2]),
                cover[3].max(want[3]),
            ];
            let most = reach::nine_frames([in_frame[2], in_frame[3]]);
            let want = meet(want, reach::held(all, cover, most));
            let wider = !nothing(want) && meet(cover, want) != want;
            let cover = match wider {
                false => cover,
                true => stepped([
                    cover[0].min(want[0]),
                    cover[1].min(want[1]),
                    cover[2].max(want[2]),
                    cover[3].max(want[3]),
                ]),
            };
            let desc = TextureDesc {
                width: (cover[2] - cover[0]) as u32,
                height: (cover[3] - cover[1]) as u32,
                format: PixelFormat::Rgba32Float,
                cpu_readable: false,
            };
            let k = self.kernels.utility("k_accumulate");
            let (sum, spare) = match acc.sum.take() {
                Some(pair) if !wider => pair,
                Some((sum, spare)) => {
                    // The sum so far, moved onto the wider grid.
                    let (a, b) = (
                        self.pool.lease(&self.device, desc)?,
                        self.pool.lease(&self.device, desc)?,
                    );
                    let mut p = whole(&a, t).to_vec();
                    p.extend([
                        (acc.cover[0] - cover[0]) as f32,
                        (acc.cover[1] - cover[1]) as f32,
                        1.0,
                        1.0,
                    ]);
                    list.dispatch(&k, &a, &[&sum, &spare], &p);
                    self.pool.give_back(sum);
                    self.pool.give_back(spare);
                    (a, b)
                }
                None => (
                    self.pool.lease(&self.device, desc)?,
                    self.pool.lease(&self.device, desc)?,
                ),
            };
            acc.cover = cover;
            let mut p = match cover == in_frame {
                true => {
                    let mut p = header(doc, t, self.view).to_vec();
                    p.extend(out.origin);
                    p
                }
                false => {
                    let mut p = whole(&sum, t).to_vec();
                    p.extend([(x - cover[0]) as f32, (y - cover[1]) as f32]);
                    p
                }
            };
            p.extend([1.0 / n as f32, first as u8 as f32]);
            list.dispatch(&k, &spare, &[&out.tex, &sum], &p);
            acc.sum = Some((spare, sum));
        } else {
            let tex = self.pool.lease(&self.device, d)?;
            let p = [t as f32, 1.0, d.width as f32, d.height as f32];
            list.dispatch(&self.kernels.utility("k_copy"), &tex, &[&out.tex], &p);
            acc.stash.push(Placed {
                tex,
                origin: out.origin,
                scale: out.scale,
            });
        }
        self.mb_acc[gi] = Some(acc);
        Ok(())
    }

    /// Makes a wave's average of group `g` its output for the rest of the
    /// frame only (`installed`: next frame draws the group afresh, in a
    /// texture of its own size).
    #[allow(clippy::too_many_arguments)]
    fn mb_install(
        &mut self,
        active: &mut Active,
        g: usize,
        acc: MbAccum,
        n: u32,
        t: f64,
        list: &mut CommandList,
        installed: &mut Vec<usize>,
    ) -> Result<(), RenderError> {
        // What the averages were summed from goes straight back to the pool
        // (later work in this frame writes it only after these reads).
        let placed = if let Some((sum, spare)) = acc.sum {
            self.pool.give_back(spare);
            for s in acc.stash {
                self.pool.give_back(s.tex);
            }
            let px = self.view.px;
            Placed {
                tex: sum,
                origin: [acc.cover[0] as f32 * px, acc.cover[1] as f32 * px],
                scale: px,
            }
        } else if !acc.stash.is_empty() {
            let mut u = ops::EMPTY;
            for s in &acc.stash {
                let e = extent(s);
                u = [u[0].min(e[0]), u[1].min(e[1]), u[2].max(e[2]), u[3].max(e[3])];
            }
            // The union on the samples' grid (texels of the view's size, but
            // for a layer its readers share, drawn finer).
            let px = acc.stash[0].scale as f64;
            let (x0, y0) = ((u[0] / px).floor(), (u[1] / px).floor());
            let bucket = |v: f64| ((v.max(1.0) as u32).div_ceil(RASTER_BUCKET) * RASTER_BUCKET).max(RASTER_BUCKET);
            let desc = TextureDesc {
                width: bucket((u[2] / px).ceil() - x0),
                height: bucket((u[3] / px).ceil() - y0),
                format: PixelFormat::Rgba32Float,
                cpu_readable: false,
            };
            let (mut a, mut b) = (
                self.pool.lease(&self.device, desc)?,
                self.pool.lease(&self.device, desc)?,
            );
            let k = self.kernels.utility("k_accumulate");
            for (i, s) in acc.stash.iter().enumerate() {
                let p = [
                    t as f32,
                    1.0,
                    desc.width as f32,
                    desc.height as f32,
                    s.origin[0] / px as f32 - x0 as f32,
                    s.origin[1] / px as f32 - y0 as f32,
                    1.0 / n as f32,
                    (i == 0) as u8 as f32,
                ];
                list.dispatch(&k, &b, &[&s.tex, &a], &p);
                std::mem::swap(&mut a, &mut b);
            }
            self.pool.give_back(b);
            for s in acc.stash {
                self.pool.give_back(s.tex);
            }
            Placed {
                tex: a,
                origin: [(x0 * px) as f32, (y0 * px) as f32],
                scale: px as f32,
            }
        } else {
            // Not shown during the samples: nothing to average.
            return Ok(());
        };
        self.install(active, g, placed, acc.bounds, installed);
        Ok(())
    }

    /// Makes `placed` the output of group `g` for the rest of the frame.
    fn install(
        &mut self,
        active: &mut Active,
        g: usize,
        placed: Placed,
        bounds: ops::Rect,
        installed: &mut Vec<usize>,
    ) {
        let borrowed = std::mem::replace(&mut active.borrowed[g], false);
        if let Some(old) = active.raster[g].replace(placed)
            && !borrowed
        {
            self.mb_release.push(old.tex);
        }
        active.drawn[g] = 0;
        installed.push(g);
        active.alias[g] = None;
        active.bounds[g] = bounds;
    }

    /// Finds where every vector layer that moves is at the frame's own time
    /// `t`, for [`Renderer::motion_extent_px`]: a frame takes the samples it
    /// needs whichever frame was drawn before it, or none.
    fn place_moving(
        &mut self,
        plan: &Plan,
        doc: &Document,
        moving: &[bool],
        shown: &[bool],
        t: f64,
    ) -> Result<(), RenderError> {
        let when = self.at(t);
        let d = 1.0 / self.view.px as f64;
        for (gi, g) in plan.groups.iter().enumerate() {
            let Some(rc) = g.raster.as_ref().filter(|_| g.kind == GroupKind::Raster && shown[gi]) else {
                continue;
            };
            let rn = &plan.nodes[rc.node];
            let (lt, on) = local_time(rn, when);
            if !on || !(moving[rc.node] || rc.transforms.iter().any(|&ti| moving[ti])) {
                continue;
            }
            let outer = ops::Affine::scale(d, d).mul(absorbed(plan, doc, &rc.transforms, when));
            let key = geom::geometry_key(&doc.nodes[&rn.id], lt, &outer);
            self.encoding = Some(gi);
            self.geometry(&rn.id, doc, lt, outer, key, self.view.px)?;
        }
        Ok(())
    }

    /// Where the output of node `i` lands in the frame: the transforms after it
    /// (along its last consumer), at the frame's time. `known`: where those lie
    /// that were asked for before, and what is after them.
    fn down(
        &self,
        plan: &Plan,
        doc: &Document,
        t: f64,
        i: usize,
        known: &mut HashMap<usize, ops::Affine>,
    ) -> ops::Affine {
        let (mut at, mut way) = (i, Vec::new());
        let mut d = loop {
            if let Some(d) = known.get(&at) {
                break *d;
            }
            let Some(reader) = plan.links.last_reader(at) else {
                break ops::Affine::IDENTITY;
            };
            way.push(at);
            at = reader;
        };
        // (From the frame down.)
        for i in way.into_iter().rev() {
            let pn = &plan.nodes[at];
            if pn.def.name == "transform"
                && !plan.stacked[at]
                && let (t, true) = local_time(pn, self.at(t))
            {
                d = d.mul(ops::transform_affine(&doc.nodes[&pn.id], &doc.format, t));
            }
            known.insert(i, d);
            at = i;
        }
        d
    }

    /// How far (px) the fastest moving layer travels over the shutter
    /// [t0, t1], which sets how many samples an adaptive motion blur takes.
    /// A vector layer (of a group `shown` now) is measured on its bounds at
    /// the frame's time ([`Renderer::place_moving`]) under its own
    /// placement and the transforms it absorbs; any other moving transform
    /// on the corners of what it moves (its source's bounds); both mapped
    /// into the frame by the transforms after them, and only while on
    /// screen. A transform over unbounded content is measured on the
    /// frame's corners, shapes and waves by their own measures. What it
    /// cannot measure (shaders, glyph animation) adds nothing: those take
    /// the format's `samples`.
    fn motion_extent_px(&self, plan: &Plan, doc: &Document, moving: &[bool], shown: &[bool], t0: f64, t1: f64) -> f64 {
        let (w, h) = (doc.format.width as f64, doc.format.height as f64);
        let tm = (t0 + t1) / 2.0;
        let n = plan.nodes.len();
        let affine_of = |i: usize, t: f64| {
            let pn = &plan.nodes[i];
            ops::transform_affine(&doc.nodes[&pn.id], &doc.format, local_time(pn, self.at(t)).0)
        };
        // (Stacks measure their own shapes; with nothing else that moves,
        // there is nothing to measure.)
        let drawn = |g: &plan::Group| {
            g.raster
                .as_ref()
                .is_some_and(|rc| rc.transforms.iter().any(|&t| moving[t]) || moving[rc.node])
        };
        let measured = |i: usize| {
            moving[i] && !plan.stacked[i] && matches!(plan.nodes[i].def.name, "transform" | "shape" | "wave")
        };
        if !plan.groups.iter().any(drawn) && !(0..n).any(measured) {
            return 0.0;
        }
        let mut known = HashMap::new();
        let mut down = |i: usize| self.down(plan, doc, tm, i, &mut known);
        let corners = |b: ops::Rect| [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])];
        let bbox = |pts: [(f64, f64); 4]| {
            pts.iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |r, &(x, y)| {
                [r[0].min(x), r[1].min(y), r[2].max(x), r[3].max(y)]
            })
        };
        // The part of `b` (in the space `f` maps into the frame) that the
        // frame shows, if any.
        let visible = |b: ops::Rect, f: ops::Affine| -> Option<ops::Rect> {
            let back = f.inverse()?;
            let fr = bbox(corners([0.0, 0.0, w, h]).map(|(x, y)| back.apply(x, y)));
            let r = [b[0].max(fr[0]), b[1].max(fr[1]), b[2].min(fr[2]), b[3].min(fr[3])];
            (r[0] < r[2] && r[1] < r[3] && {
                let s = bbox(corners(r).map(|(x, y)| f.apply(x, y)));
                s[2] > 0.0 && s[3] > 0.0 && s[0] < w && s[1] < h
            })
            .then_some(r)
        };
        let mut chained = vec![false; n];
        // (A canvas measures what it shows, with what moves it.)
        for &ti in plan
            .groups
            .iter()
            .flat_map(|g| g.canvas.iter().flat_map(|c| &c.transforms))
        {
            chained[ti] = true;
        }
        let mut most = 0.0f64;
        for (gi, g) in plan.groups.iter().enumerate() {
            let Some(rc) = g.raster.as_ref() else { continue };
            for &ti in &rc.transforms {
                chained[ti] = true;
            }
            if !shown[gi] || !moving[rc.node] && !rc.transforms.iter().any(|&ti| moving[ti]) {
                continue;
            }
            let rn = &plan.nodes[rc.node];
            let Some(b) = self.bounds.get(&rn.id) else { continue };
            let b = [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64];
            // Its bounds are in its chain's output space: the frame, unless
            // transforms follow it.
            let d = down(*rc.transforms.last().unwrap_or(&rc.node));
            let Some(b) = visible(b, d) else { continue };
            let node = &doc.nodes[&rn.id];
            let full = |t: f64| {
                let outer = rc
                    .transforms
                    .iter()
                    .fold(ops::Affine::IDENTITY, |acc, &ti| affine_of(ti, t).mul(acc));
                outer.mul(geom::placement_affine(node, local_time(rn, self.at(t)).0))
            };
            let (f0, fm, f1) = (full(t0), full(tm), full(t1));
            // (A layer at zero scale is nowhere: its growth shows in the
            // other pairs.)
            for (a, z) in [(f0, f1), (f0, fm), (fm, f1)] {
                let Some(back) = a.inverse() else { continue };
                let m = z.mul(back);
                for (x, y) in corners(b) {
                    let (u, v) = m.apply(x, y);
                    let ((x, y), (u, v)) = (d.apply(x, y), d.apply(u, v));
                    most = most.max((u - x).hypot(v - y));
                }
            }
        }
        // Bounds of what the others move in its own space, at the frame's time, and
        // of all that is made of.
        let mut of = vec![false; n];
        for (i, pn) in plan.nodes.iter().enumerate().rev() {
            let source = pn.inputs.first().filter(|_| measured(i) && !chained[i]);
            source.into_iter().for_each(|&s| of[s] = true);
            if of[i] {
                pn.inputs.iter().for_each(|&s| of[s] = true);
            }
        }
        let mut local = vec![ops::EMPTY; n];
        for (i, pn) in plan.nodes.iter().enumerate().filter(|(i, _)| of[*i]) {
            if plan.stacked[i] {
                local[i] = ops::UNBOUNDED;
                continue;
            }
            let ins: Vec<ops::Rect> = pn.inputs.iter().map(|&c| local[c]).collect();
            let (lt, on) = local_time(pn, tm);
            local[i] = if on {
                ops::bounds(pn.def, &doc.nodes[&pn.id], &doc.format, lt, &ins, None)
            } else {
                ops::passthrough(pn.def, ins.len())
                    .map(|k| ins[k])
                    .unwrap_or(ops::EMPTY)
            };
        }
        for (i, pn) in plan.nodes.iter().enumerate() {
            if !measured(i) || chained[i] {
                continue;
            }
            let [l0, lm, l1] = [t0, tm, t1].map(|t| local_time(pn, self.at(t)).0);
            let node = &doc.nodes[&pn.id];
            let b = pn.inputs.first().map(|&s| local[s]).unwrap_or(ops::UNBOUNDED);
            if pn.def.name == "transform" && b[0] > -1e8 && b[2] < 1e8 {
                if b[0] > b[2] || b[1] > b[3] {
                    continue;
                }
                // What it moves, where the frame shows it, at each time.
                let d = down(i);
                let at = |t: f64| d.mul(affine_of(i, t));
                let (f0, fm, f1) = (at(t0), at(tm), at(t1));
                let Some(b) = visible(b, fm) else { continue };
                for (a, z) in [(f0, f1), (f0, fm), (fm, f1)] {
                    for (x, y) in corners(b) {
                        let ((x0, y0), (x1, y1)) = (a.apply(x, y), z.apply(x, y));
                        most = most.max((x1 - x0).hypot(y1 - y0));
                    }
                }
                continue;
            }
            let f = |a: f64, b: f64| match pn.def.name {
                "transform" => transform_motion_px(node, &doc.format, a, b),
                "shape" => ops::shape_motion_px(node, &doc.format, a, b),
                _ => ops::wave_motion_px(node, a, b),
            };
            most = most.max(f(l0, l1).max(f(l0, lm)).max(f(lm, l1)));
        }
        most
    }

    /// Plan nodes whose image moves during [t0, t1], which motion blur
    /// samples: params animating to different values, particles and
    /// simulations; of those in their windows at the frame (`now`) only.
    /// (What appears or vanishes in the shutter is on screen
    /// for all of the frame or none of it: see [`At`].) Time-driven content holds at
    /// the frame's time instead (footage and image-sequence frames, shader
    /// clocks: a camera already blurred its footage, and flicker or noise
    /// would average away), and so do changes that move nothing on screen
    /// (colors, opacities, grades; a transform moving content less than
    /// half a pixel; a 3D scene moving less than 0.75 px). Overlay textures
    /// (grain) count as still.
    fn moving_nodes(&self, plan: &Plan, doc: &Document, shown: &[bool], now: &[bool], t0: f64, t1: f64) -> Vec<bool> {
        let mut moving = vec![false; plan.nodes.len()];
        // A camera over particles is in the blur each draws of itself.
        let mut carried = vec![false; plan.nodes.len()];
        for g in plan.groups.iter().filter(|g| g.kind == GroupKind::Particles) {
            let Some(rc) = &g.raster else { continue };
            if matches!(plan.nodes[rc.node].def.name, "particles" | "instances") {
                rc.transforms.iter().for_each(|&t| carried[t] = true);
            }
        }
        for (i, pn) in plan.nodes.iter().enumerate() {
            if pn.is_static || plan.overlay[i] || carried[i] {
                continue;
            }
            // A stack is sampled for the shapes it shows; a transform copied
            // onto many of them is looked at once, whichever show. Anything
            // else out of its window (another shot of a long film) is no work.
            match plan.stacked[i] {
                true if !self.stacks.looked_at(i, shown[i]) => continue,
                false if !now[i] => continue,
                _ => {}
            }
            // (Looked at already, with what moves it.)
            if pn.def.form == ops::Form::Canvas {
                moving[i] = self.canvases.moves(i);
                continue;
            }
            // Simulations step on the first sample (as seeks replay them),
            // so they stay with the sampled groups.
            if pn.def.form == ops::Form::Sim {
                moving[i] = true;
                continue;
            }
            let (l0, on) = local_time(pn, self.at(t0));
            let l1 = local_time(pn, self.at(t1)).0;
            if !on {
                continue;
            }
            // A particle system blurs itself along its particles' paths
            // (drawn once); a swarm is sampled.
            if pn.def.name == "swarm" {
                moving[i] = true;
                continue;
            }
            if matches!(pn.def.name, "particles" | "instances") {
                continue;
            }
            // (A shader can change with the clock alone.)
            if !self.facts.moves[i] && pn.def.name != "shader" {
                continue;
            }
            let node = &doc.nodes[&pn.id];
            // Also the middle of the shutter: what turns back within it (a
            // key at the frame's time) ends where it began.
            let lm = local_time(pn, self.at((t0 + t1) / 2.0)).0;
            let varies = |p: &ultrafast_graph::Param| {
                p.is_animated() && {
                    let v0 = p.eval_vals(l0);
                    let same = |at: f64| v0.as_deref() == p.eval_vals(at).as_deref();
                    !same(l1) || !same(lm)
                }
            };
            // A shader is an effect: held at the frame's time (its clock and
            // its u values: flicker, pulses, glitches stay crisp) unless it
            // asks to be sampled.
            if pn.def.name == "shader" {
                moving[i] =
                    ops::samples_motion(node) && (ops::time_varying(pn.def, node) || node.params.values().any(varies));
                continue;
            }
            // (Names are looked up only for what is animated.)
            let mut changed = node
                .params
                .iter()
                .filter(|(k, p)| p.is_animated() && can_move(pn, k) && varies(p))
                .map(|(k, _)| k.as_str());
            // Moving less than 1.5 px over the shutter blurs nothing anyone
            // can see (a 3D scene renders once per 1.5 px too).
            // The most it moves between the shutter's ends and its middle.
            let most = |f: &dyn Fn(f64, f64) -> f64| f(l0, l1).max(f(l0, lm)).max(f(lm, l1));
            moving[i] = match pn.def.name {
                "transform" => {
                    let m = ops::Transform::of(node, &doc.format);
                    let [a0, am, a1] = [l0, lm, l1].map(|t| m.at(t));
                    let far = |a: &ops::Affine, b: &ops::Affine| affine_motion_px(&doc.format, a, b);
                    let most = far(&a0, &a1).max(far(&a0, &am)).max(far(&am, &a1));
                    // (What cannot be measured, at zero scale, moves if
                    // anything about it changes.)
                    most >= 1.5 && (most.is_finite() || changed.next().is_some())
                }
                "shape" | "wave" => {
                    let changed: Vec<&str> = changed.collect();
                    match pn.def.name {
                        _ if changed.is_empty() => false,
                        "shape" if changed.iter().all(|k| ops::SHAPE_PLACEMENT.contains(k)) => {
                            most(&|a, b| ops::shape_motion_px(node, &doc.format, a, b)) >= 1.5
                        }
                        "wave" if changed.iter().all(|k| matches!(*k, "amplitude" | "phase")) => {
                            most(&|a, b| ops::wave_motion_px(node, a, b)) >= 1.5
                        }
                        _ => true,
                    }
                }
                _ => changed.next().is_some(),
            };
        }
        for g in &plan.groups {
            if g.kind == GroupKind::Render3D
                && g.nodes.iter().any(|&m| moving[m])
                && self.scene_motion_px(plan, g, doc, t0, t1) < 0.75
            {
                for &m in &g.nodes {
                    moving[m] = false;
                }
            }
        }
        // A simulation steps on the first sample, reading what it reads at
        // that instant (as a seek's catch-up does): that moves with it.
        for (gi, g) in plan.groups.iter().enumerate() {
            if g.kind == GroupKind::Sim {
                for (i, pn) in plan.nodes.iter().enumerate() {
                    if !pn.is_static && plan.group_up[gi][i] {
                        moving[i] = true;
                    }
                }
            }
        }
        moving
    }

    /// Makes sure [`Renderer::facts`] are of this document.
    fn learn(&mut self, plan: &Plan, doc: &Document) {
        let seen = Some((doc.instance, doc.revision, plan.signature));
        if self.facts.seen == seen && self.facts.fades.len() == plan.nodes.len() {
            return;
        }
        self.facts = Arc::new(Facts::of(plan, doc, seen));
    }

    /// Whether every layer stays a node of its own in the plan, instead of
    /// whole scenes being drawn in one go (default: no). What asks about
    /// single layers once a frame is drawn needs that: where one is, what is
    /// at a point.
    pub fn set_whole(&mut self, on: bool) {
        if self.whole == on {
            return;
        }
        self.whole = on;
        // (What is planned for each way stays.)
        let other = &mut self.other;
        std::mem::swap(&mut self.active, &mut other.active);
        std::mem::swap(&mut self.seen_revision, &mut other.seen_revision);
        std::mem::swap(&mut self.laid, &mut other.laid);
        std::mem::swap(&mut self.facts, &mut other.facts);
        self.canvases.forget();
        if let Some((_, l)) = &self.laid {
            self.canvases.list = l.canvases.clone();
        }
    }

    /// Whether nobody else draws the film (default: yes). A frame that doesn't
    /// fit into the GPU's memory when its scenes are drawn in one go is then
    /// drawn layer by layer, which needs less but may round otherwise.
    pub fn set_alone(&mut self, alone: bool) {
        self.alone = alone;
    }

    /// Whether shapes are drawn in stacks (default), or each into a texture
    /// of its own: a reference for checking the two draw the same.
    pub fn set_stacks(&mut self, on: bool) {
        self.stacks.wanted = on;
        self.active = None;
        self.seen_revision = None;
        self.other = Other::default();
    }

    /// The GPU memory one pass over a canvas may use (bytes): what needs more
    /// is drawn in bands, which look the same.
    pub fn set_canvas_scratch(&mut self, bytes: u64) {
        self.canvases.painter.scratch = Some(bytes);
    }

    /// Whether what is in each tile of a canvas is worked out before it is
    /// painted (default), or at each of its texels: a reference for checking
    /// the two paint the same.
    pub fn set_canvas_steps(&mut self, on: bool) {
        self.canvases.painter.plain = !on;
    }

    /// From here on, adds up how many tiles of canvases are painted
    /// ([`Self::canvas_tiles`]).
    pub fn count_canvas_tiles(&mut self) -> Result<(), RenderError> {
        Ok(self.canvases.painter.count_tiles(&self.device)?)
    }

    /// How many tiles of 16 by 16 texels the frames drawn since
    /// [`Self::count_canvas_tiles`] have painted: by the steps worked out for
    /// each, which is quick, and those that needed more than any painter of that
    /// kind keeps track of, where each texel went through all there is.
    pub fn canvas_tiles(&self) -> [u32; 2] {
        let tiles = self.canvases.painter.tiles(&self.device);
        let rest = tiles.last().copied().unwrap_or_default();
        [tiles.iter().sum::<u32>() - rest, rest]
    }

    /// How many layers the canvases of the last frame were made of: those that
    /// nobody could see in it are left out.
    pub fn canvas_layers(&self) -> usize {
        self.canvases.layers()
    }

    /// How many canvases of the last frame were as in the one before it, which was
    /// known without looking at what is in them.
    pub fn canvases_held(&self) -> usize {
        self.canvases.held
    }

    /// Whether the layers of a canvas that go as one are drawn once and moved
    /// even where that saves little (default: no): so they are in small frames,
    /// too, to check that nobody could tell.
    pub fn set_canvas_plates(&mut self, always: bool) {
        self.canvases.plates_always = always;
    }

    /// Bytes of pictures a canvas may copy, past those a kernel can read as
    /// textures: a frame that needs more is drawn layer by layer.
    pub fn set_canvas_copies(&mut self, bytes: u64) {
        self.canvases.painter.copies_most = Some(bytes);
    }

    /// The fewest lines of outlines and texels of soft shapes the GPU keeps
    /// room for, for all canvases together: past what they hold, they are put
    /// in anew, which looks the same.
    pub fn set_canvas_heap(&mut self, least: usize) {
        self.canvases.painter.least = Some(least);
    }

    /// How wide and tall (texels) the picture may be that soft shapes of
    /// canvases are kept in: a frame whose blur steps have more of them at once
    /// is drawn a step at a time.
    pub fn set_canvas_softs(&mut self, widest: u32) {
        self.canvases.painter.widest = Some(widest);
    }

    /// The GPU memory one pass over a stack may use (bytes): what needs more
    /// is drawn in bands, which look the same.
    pub fn set_stack_scratch(&mut self, bytes: u64) {
        self.stacks.scratch = bytes;
    }

    /// The fewest lines of outlines the GPU keeps room for, for all stacks
    /// together: past what they hold, they are put in anew. (A small heap is
    /// put in anew often, even between two blur steps; it looks the same.)
    pub fn set_stack_heap(&mut self, lines: usize) {
        self.stacks.heap_lines = lines;
    }

    /// Encodes every group; returns the placed output of the last one.
    fn encode_groups(
        &mut self,
        active: &mut Active,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
        report: &mut FrameReport,
    ) -> Result<Placed, RenderError> {
        let px = self.view.px as f64;
        let carried = carry::Carried::default();
        self.needs = self.canvases.needs(&active.plan, doc, &[t], self.frame_t, px, &carried);
        self.encode_groups_masked(active, doc, t, list, report, Pass::default())
    }

    /// Like [`Renderer::encode_groups`], running the groups `pass` picks
    /// and returning its target's output.
    fn encode_groups_masked(
        &mut self,
        active: &mut Active,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
        report: &mut FrameReport,
        pass: Pass,
    ) -> Result<Placed, RenderError> {
        let Pass {
            only,
            target,
            changed,
            keep_bounds,
        } = pass;
        let when = self.at(t);
        let Active {
            plan,
            slots,
            resident,
            slot_used,
            slot_groups,
            slot_desc,
            view: _,
            fonts: _,
            group_used,
            cache,
            raster,
            drawn,
            shown,
            alias,
            borrowed,
            bounds,
            low_readers,
            fine,
            filled,
        } = active;
        self.ran.clear();
        self.ran.resize(plan.groups.len(), false);
        for &g in changed {
            self.ran[g] = true;
            alias[g] = None;
        }
        // Work that cannot reach the output at this time (layers outside their
        // windows, and everything only they use) is skipped.
        let live = match only {
            Some(m) => m.to_vec(),
            None if self.no_skip => live_groups(plan, when, &mut |i| self.canvases.shows(plan, doc, i)),
            None => {
                self.learn(plan, doc);
                live_shown(plan, &self.facts, when.frame, &[when.t], &mut |i| {
                    self.canvases.shows(plan, doc, i)
                })
            }
        };
        self.canvases.failure()?;
        let last = target.unwrap_or(plan.groups.len() - 1);
        // Live groups' slots get textures before anything reads them.
        for (gi, g) in plan.groups.iter().enumerate() {
            if !live[gi] {
                continue;
            }
            group_used[gi] = self.frame_no;
            self.encoding = Some(gi);
            let s = g.output;
            // (Drawn elsewhere than the frame: into a texture of its own.)
            let apart = g.coarse.is_none() && gi != last && self.needs.region(gi).is_some();
            // Vector layers, blurs and particles always draw into textures
            // of their own size: a still one's slot of its own (two for a
            // soft-edged path) held a frame's texels that nothing wrote.
            let own = gi != last && draws_apart(g);
            if s >= slots.len() || apart || own {
                continue;
            }
            // (One that may be small takes its slot when it turns out not to
            // be; what a still one drew there stays.)
            if may_draw_apart(g) {
                if cache[gi].is_some() && raster[gi].is_none() {
                    slot_used[s] = self.frame_no;
                }
                continue;
            }
            slot_used[s] = self.frame_no;
            if !resident[s] {
                slots[s] = self.pool.lease(&self.device, *slot_desc)?;
                resident[s] = true;
                for &w in &slot_groups[s] {
                    cache[w] = None;
                }
            }
        }
        let px = self.view.px;
        let placed_of = |slots: &[Texture], raster: &[Option<Placed>], alias: &[Option<usize>], mut gi: usize| {
            while let Some(src) = alias[gi] {
                gi = src;
            }
            match &raster[gi] {
                Some(p) => p.clone(),
                None => Placed {
                    tex: slots[plan.groups[gi].output].clone(),
                    origin: [0.0, 0.0],
                    scale: px,
                },
            }
        };
        let frame_rect = [0.0, 0.0, doc.format.width as f64, doc.format.height as f64];
        // Where each group's output can be non-transparent (frame px).
        if !keep_bounds || bounds.len() != plan.groups.len() {
            bounds.clear();
            bounds.resize(plan.groups.len(), ops::UNBOUNDED);
        }
        let content = bounds;
        let collect = self.mb_sample.is_some() && !self.mb_acc.is_empty();
        let mut early = Early::of(plan, last);
        for (gi, g) in plan.groups.iter().enumerate() {
            // Motion blur: the group before, as its readers see it, joins
            // its average (before anything later can write its slot).
            if collect && gi > 0 && live[gi - 1] && self.mb_acc[gi - 1].is_some() {
                let out = placed_of(slots, raster, alias, gi - 1);
                self.encoding = Some(gi - 1);
                self.mb_collect(gi - 1, out, content[gi - 1], plan.groups[gi - 1].kind, doc, list)?;
            }
            if gi > 0 {
                self.free_early(&mut early, gi - 1, plan, &live, last, raster, borrowed, drawn, cache);
            }
            if !live[gi] {
                report.groups_skipped += 1;
                continue;
            }
            self.encoding = Some(gi);
            content[gi] = ops::UNBOUNDED;
            // Resolve input textures (placed) and resource sizes.
            let mut inputs: Vec<Placed> = Vec::with_capacity(g.textures.len());
            let mut res_info: HashMap<&str, ResourceInfo> = HashMap::new();
            for ts in &g.textures {
                match ts {
                    // Not drawn this frame (faded out, out of its window):
                    // nothing, whatever its texture last held.
                    TexSource::Group(s) if group_used[*s] != self.frame_no => inputs.push(Placed {
                        tex: self.placeholder.clone(),
                        origin: [0.0, 0.0],
                        scale: px,
                    }),
                    TexSource::Group(s) => inputs.push(placed_of(slots, raster, alias, *s)),
                    TexSource::Resource(src) => {
                        let user = g.nodes.iter().map(|&n| &plan.nodes[n]).find(|n| n.variant == *src);
                        // Under motion blur, footage and image sequences hold
                        // the frame's own picture across the shutter.
                        let timed = src.starts_with("video:") || src.contains("{frame");
                        let at = match self.mb_sample {
                            Some((_, _, tc, _)) if timed => tc,
                            _ => t,
                        };
                        let (user_id, user_t, user_on) = match user {
                            Some(n) => (n.id.clone(), local_time(n, self.at(at)).0, local_time(n, when).1),
                            None => (String::new(), at, true),
                        };
                        // A media node outside its window in a fused group
                        // that is live for its other layers: nothing samples
                        // it, so do not decode (or seek) it.
                        if !user_on && (src.starts_with("video:") || src.contains("{frame")) {
                            inputs.push(Placed {
                                tex: self.placeholder.clone(),
                                origin: [0.0, 0.0],
                                scale: 1.0,
                            });
                            continue;
                        }
                        let (tex, info) = self.resource(src, &user_id, doc, user_t, list)?;
                        if let Some(i) = info {
                            res_info.insert(src.as_str(), i);
                        }
                        inputs.push(Placed {
                            tex,
                            origin: [0.0, 0.0],
                            scale: 1.0,
                        });
                    }
                }
            }

            // Where a fused group draws, when that is not the frame: only
            // where it has content, unless motion blur averages it (its
            // samples then share one region).
            let mut cropped = false;
            let averaged = collect && self.mb_acc.get(gi).is_some_and(Option::is_some);
            let holds = |i: usize| holds(g, i, &inputs, content);
            let region = match self.needs.region(gi) {
                Some(r) if g.kind == GroupKind::Fused && g.coarse.is_none() && gi != last => {
                    let r = match averaged {
                        true => self.mb_spots[gi].map_or(r, |b| intersect(r, b)),
                        false => {
                            let b = subtree_bounds(plan, g, g.root, doc, when, &res_info, &holds, &endless);
                            intersect(r, b)
                        }
                    };
                    Some(Region::on_grid(r, px))
                }
                Some(r) if matches!(g.kind, GroupKind::Stack | GroupKind::Canvas) && gi != last => {
                    Some(Region::on_grid(r, px))
                }
                // Within the frame: as much of it as it has content in, when
                // that is much less than all.
                None if may_draw_apart(g) && gi != last && !self.no_framed => {
                    let b = subtree_bounds(plan, g, g.root, doc, when, &res_info, &holds, &endless);
                    let b = match self.needs.get(gi).copied().flatten() {
                        // (A still one is drawn once, wherever it is read.)
                        Some(n) if !g.is_static => intersect(b, n),
                        _ => b,
                    };
                    let r = Region::part_of_frame(b, self.view);
                    cropped = r.is_some();
                    r
                }
                _ => None,
            };

            // Pack params: header, then the group's layout (node blocks,
            // literal values, padding, texture origins), then the blocks of
            // the run layers showing now.
            self.scratch.clear();
            self.scratch.extend(header(doc, t, self.view));
            let mut run_headers: Vec<(usize, usize)> = Vec::new();
            // Where its glows show anything, and its layers: the composite, where
            // its params start, where its guard is.
            let mut glows: HashMap<usize, ops::Rect> = HashMap::new();
            let mut guards: Vec<(usize, usize, usize)> = Vec::new();
            for slot in &g.params {
                match slot {
                    plan::ParamSlot::Node(ni) => {
                        let pn = &plan.nodes[*ni];
                        let info = if ops::uses_resource(pn.def) {
                            res_info.get(pn.variant.as_str()).copied()
                        } else {
                            None
                        };
                        let (lt, on) = local_time(pn, when);
                        // A static group is time-invariant: pack it at one
                        // fixed time so its params compare equal from frame
                        // to frame (a shader that never reads time() still
                        // receives it).
                        let lt = if g.is_static { 0.0 } else { lt };
                        let from = self.scratch.len();
                        ops::pack(
                            pn.def,
                            &pn.id,
                            &doc.nodes[&pn.id],
                            &doc.format,
                            lt,
                            info,
                            &mut self.scratch,
                        )?;
                        self.hold_shader_clock(pn, &doc.nodes[&pn.id], g.is_static);
                        if pn.def.func == "gradient_radial" {
                            glows.insert(*ni, ops::shown(pn.def, &self.scratch[from..]));
                        }
                        if pn.gated {
                            self.scratch.push(on as u8 as f32);
                        }
                        if ops::guarded(pn.def) {
                            guards.push((*ni, from, self.scratch.len()));
                            self.scratch.extend([0.0; 4]);
                        }
                        if let Some(tables) = &pn.tables {
                            self.scratch.extend_from_slice(tables);
                        }
                    }
                    plan::ParamSlot::Run(r) => {
                        run_headers.push((*r, self.scratch.len()));
                        self.scratch.extend([0.0, 0.0]);
                    }
                    plan::ParamSlot::Value(v) => self.scratch.push(*v),
                    plan::ParamSlot::Pad(n) => self.scratch.extend(std::iter::repeat_n(0.0, *n)),
                    plan::ParamSlot::Origins => {
                        self.scratch.extend(Region::params(region.as_ref()));
                        for p in &inputs {
                            self.scratch.extend(p.origin);
                            self.scratch.push(p.scale);
                        }
                    }
                }
            }
            for (ni, from, at) in guards {
                let pn = &plan.nodes[ni];
                let glows = |n: usize| glows.get(&n).copied().filter(|_| linear(pn, &self.scratch[from..]));
                let b = subtree_bounds(plan, g, pn.inputs[0], doc, when, &res_info, &holds, &glows);
                self.scratch[at..at + 4].copy_from_slice(&b.map(|v| v as f32));
            }
            for (r, at) in run_headers {
                let run = &g.runs[r];
                let start = self.scratch.len();
                let mut shown = 0;
                for (kind, ci, layer) in &run.layers {
                    let pn = &plan.nodes[*ci];
                    let (lt, on) = local_time(pn, when);
                    // Out of its window, or nothing to lay: the background
                    // shows through, as it would without the layer.
                    if !on {
                        continue;
                    }
                    let b = subtree_bounds(plan, g, pn.inputs[0], doc, when, &res_info, &holds, &endless);
                    if b[0] >= b[2] || b[1] >= b[3] {
                        continue;
                    }
                    let lt = if g.is_static { 0.0 } else { lt };
                    let block = self.scratch.len();
                    self.scratch.push(*kind as f32);
                    ops::pack(
                        pn.def,
                        &pn.id,
                        &doc.nodes[&pn.id],
                        &doc.format,
                        lt,
                        None,
                        &mut self.scratch,
                    )?;
                    self.hold_shader_clock(pn, &doc.nodes[&pn.id], g.is_static);
                    let guard = self.scratch.len();
                    self.scratch.extend(b.map(|v| v as f32));
                    match layer {
                        codegen::LayerRef::Texture(binding) => {
                            let d = inputs[*binding].tex.desc();
                            self.scratch.extend([*binding as f32, d.width as f32, d.height as f32]);
                        }
                        codegen::LayerRef::Gen(gi) => {
                            let gn = &plan.nodes[*gi];
                            let (glt, _) = local_time(gn, when);
                            let glt = if g.is_static { 0.0 } else { glt };
                            ops::pack(
                                gn.def,
                                &gn.id,
                                &doc.nodes[&gn.id],
                                &doc.format,
                                glt,
                                None,
                                &mut self.scratch,
                            )?;
                            self.hold_shader_clock(gn, &doc.nodes[&gn.id], g.is_static);
                            if linear(pn, &self.scratch[block + 1..]) {
                                let b = intersect(b, ops::shown(gn.def, &self.scratch[guard + 4..]));
                                self.scratch[guard..guard + 4].copy_from_slice(&b.map(|v| v as f32));
                            }
                        }
                    }
                    self.scratch.resize(block + run.stride, 0.0);
                    shown += 1;
                }
                self.scratch[at] = start as f32;
                self.scratch[at + 1] = shown as f32;
            }
            match g.kind {
                GroupKind::Fused => {
                    content[gi] = intersect(
                        subtree_bounds(plan, g, g.root, doc, when, &res_info, &holds, &endless),
                        region.map_or(frame_rect, |r| r.rect(px)),
                    )
                }
                GroupKind::Render3D if flat3d::is_front(&doc.nodes[&plan.nodes[g.root].id]) => {
                    content[gi] = raster[gi].as_ref().map_or(ops::EMPTY, extent);
                }
                GroupKind::Render3D | GroupKind::Sim => content[gi] = frame_rect,
                GroupKind::Stack | GroupKind::Canvas => content[gi] = filled[gi],
                _ => {}
            }

            // A fused group that at this time only passes an input through
            // (its layers are out of their windows, or what it composites
            // over is empty here) shows that input as it is.
            alias[gi] = None;
            if g.kind == GroupKind::Fused && gi != last && !self.no_skip {
                let crossing = self.mb_frame.as_ref().is_some_and(|f| f.crosses[gi]);
                alias[gi] =
                    passthrough_group(plan, g, g.root, doc, when, &inputs, &res_info, &content).filter(|&src| {
                        // Only while nothing reuses the source's slot before the
                        // last group that reads this one (with motion blur, a
                        // later phase reads it: only a texture of its own).
                        let mut f = src;
                        while let Some(n) = alias[f] {
                            f = n;
                        }
                        if let Some(p) = &raster[f] {
                            // A blur kept at reduced resolution is only for its own
                            // readers' kernels.
                            return p.scale == px;
                        }
                        // (A texture of its own given back already.)
                        if draws_apart(&plan.groups[f]) || early.gone[f] {
                            return false;
                        }
                        if crossing {
                            return false;
                        }
                        let slot = plan.groups[f].output;
                        let last_use = (gi + 1..plan.groups.len())
                            .filter(|&k| plan.groups[k].textures.contains(&TexSource::Group(gi)))
                            .max()
                            .unwrap_or(gi);
                        !(gi + 1..=last_use).any(|k| plan.groups[k].output == slot)
                    });
                // What reads this one reads the source's texture. (Of one that
                // is sampled a later phase reads the average, but what draws
                // all samples at once keeps each: see `keep_sample`.)
                if let Some(src) = alias[gi] {
                    early.reads_through(src, gi, false, crossing, alias);
                }
                if let Some(src) = alias[gi] {
                    if std::env::var_os("ULTRAFAST_DEBUG_ALIAS").is_some() {
                        eprintln!("t={t:.3} g{gi} -> g{src} (last g{last})");
                    }
                    content[gi] = content[src];
                    self.ran[gi] = self.ran[src];
                    cache[gi] = None;
                    report.groups_cached += 1;
                    continue;
                }
            }

            // Raster geometry identity: node params, absorbed transforms, time.
            // A raster chain shows while its raster node is active; a timed
            // transform outside its window passes it through unmoved.
            let drawn_path = g.raster.as_ref().filter(|_| g.kind == GroupKind::Raster);
            // Where a raster group's output is read now (see `reach`).
            let need = match self.no_framed {
                true => None,
                false => self.needs.get(gi).copied().flatten(),
            };
            // Its texels' size, frame px.
            let texel = match drawn_path {
                Some(_) if fine[gi].0 == self.frame_no => px / fine[gi].1 as f32,
                Some(rc) => {
                    let f = self.raster_fineness(plan, gi, rc, doc, when, need, low_readers[gi].as_deref())?;
                    fine[gi] = (self.frame_no, f);
                    px / f as f32
                }
                None => px,
            };
            let raster_geo = drawn_path.map(|rc| {
                // Built on the device grid: the view's density times the
                // transforms the raster absorbed (curves flattened and glyphs
                // drawn for that size).
                let d = 1.0 / texel as f64;
                let outer = ops::Affine::scale(d, d).mul(absorbed(plan, doc, &rc.transforms, when));
                let rn = &plan.nodes[rc.node];
                let (lt, on) = local_time(rn, when);
                let key = if on {
                    geom::geometry_key(&doc.nodes[&rn.id], lt, &outer)
                } else {
                    0
                };
                (rc.node, outer, key, lt, on)
            });
            let lit = match (drawn_path, raster_geo) {
                (Some(rc), Some((rn, _, _, _, true)))
                    if plan.nodes[rn].lit.is_some() || doc.nodes.get(&plan.nodes[rn].id).is_some_and(texture::on) =>
                {
                    let d = 1.0 / texel as f64;
                    let color = [4, 5, 6, 7].map(|i| self.scratch[i]);
                    light::Paint::of(
                        plan,
                        doc,
                        rn,
                        &rc.transforms,
                        ops::Affine::scale(d, d),
                        when,
                        color,
                        &mut self.keys,
                    )
                }
                _ => None,
            };

            // Static groups rerun only when params, inputs or upstream changed.
            // The time/frame header is excluded: static means time-invariant.
            // (Only static groups own their output slot across frames, so
            // only they can be reused this way.)
            let spread = (g.kind == GroupKind::Blur).then(|| {
                let src = match g.textures[0] {
                    TexSource::Group(s) => intersect(extent(&inputs[0]), content[s]),
                    _ => extent(&inputs[0]),
                };
                let spread = Spread::of(&plan.nodes[g.root], doc, when, self.scratch[4] as f64);
                // (Compared with drawing without the reach: a frame around.)
                let (fw, fh) = (frame_rect[2], frame_rect[3]);
                let ask = if self.no_framed {
                    Some([-fw, -fh, 2.0 * fw, 2.0 * fh])
                } else {
                    need
                };
                let holds = spread.grow(src);
                let of = match g.textures[0] {
                    TexSource::Group(s) => Some(plan.groups[s].kind),
                    _ => None,
                };
                let pxd = self.view.px as f64;
                let (window, _) = reach::window(ask, spread.reach(), of, Some(holds), &doc.format, pxd);
                (src, intersect(holds, window), spread)
            });
            if g.is_static {
                let mut ids: Vec<usize> = inputs.iter().map(|p| p.tex.id()).collect();
                if let Some(r) = region {
                    ids.extend([r.x as usize, r.y as usize, r.w as usize, r.h as usize]);
                    ids.extend(self.needs.cut(gi).into_iter().flatten().map(|v| v.to_bits() as usize));
                }
                if let Some((_, r, _)) = spread {
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    r.map(f64::to_bits).hash(&mut h);
                    ids.push(h.finish() as usize);
                }
                if let Some((_, _, key, _, _)) = raster_geo {
                    ids.push(key as usize);
                    ids.push(lit.as_ref().map_or(0, |l| l.key) as usize);
                    // Read further past the frame than it was drawn.
                    use std::hash::{Hash, Hasher};
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    need.map(|r| r.map(f64::to_bits)).hash(&mut h);
                    ids.push(h.finish() as usize);
                }
                if g.kind == GroupKind::Render3D {
                    ids.push(scene_key(plan, g, doc, when) as usize);
                }
                if matches!(g.kind, GroupKind::Stack | GroupKind::Canvas) {
                    ids.extend([doc.instance as usize, doc.revision as usize]);
                }
                let upstream_ran = g
                    .textures
                    .iter()
                    .any(|ts| matches!(ts, TexSource::Group(s) if self.ran[*s]));
                if std::env::var_os("ULTRAFAST_DEBUG_CACHE").is_some() {
                    let why = match &cache[gi] {
                        _ if upstream_ran => {
                            let ups: Vec<usize> = g
                                .textures
                                .iter()
                                .filter_map(|ts| match ts {
                                    TexSource::Group(s) if self.ran[*s] => Some(*s),
                                    _ => None,
                                })
                                .collect();
                            format!("upstream ran: {ups:?}")
                        }
                        None => "first run".to_string(),
                        Some((p, _)) if p[..] != self.scratch[2..] => {
                            let k = p.iter().zip(&self.scratch[2..]).position(|(a, b)| a != b);
                            format!("params differ at {k:?} (len {} vs {})", p.len(), self.scratch.len() - 2)
                        }
                        Some((_, i)) if *i != ids => format!("inputs differ: {i:?} vs {ids:?}"),
                        _ => String::new(),
                    };
                    if !why.is_empty() {
                        eprintln!("t={t:.3} g{gi} reruns: {why}");
                    }
                }
                if !upstream_ran
                    && let Some((p, i)) = &cache[gi]
                    && p[..] == self.scratch[2..]
                    && *i == ids
                {
                    report.groups_cached += 1;
                    if g.kind != GroupKind::Fused {
                        content[gi] = filled[gi];
                    }
                    continue;
                }
                cache[gi] = Some((self.scratch[2..].to_vec(), ids));
            }

            let mut in_tex: Vec<&Texture> = inputs.iter().map(|p| &p.tex).collect();
            if g.pad_textures {
                in_tex.resize(plan::MAX_TEXTURES, &self.placeholder);
            }
            match g.kind {
                GroupKind::Raster => {
                    let (rn, outer, key, lt, on) = raster_geo.expect("raster group");
                    let geo = if on {
                        self.geometry(&plan.nodes[rn].id, doc, lt, outer, key, texel)?
                    } else {
                        Arc::new(geom::Geometry::default())
                    };
                    // A lit edge is cut by coverage a little past it.
                    let m = lit.as_ref().map_or(0.0, |l| l.margin(texel as f64));
                    let need = need.map(|r| [r[0] - m, r[1] - m, r[2] + m, r[3] + m]);
                    let past = lit.as_ref().map_or(0.0, light::Paint::past);
                    let region = self.raster_region(&geo, need, past, texel);
                    // The same geometry in the same paint over the same
                    // region as last time: its texture still holds it (text
                    // that has settled, shapes between keys, motion-blur
                    // samples of still layers).
                    let paint = {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        (key, on, region, lit.as_ref().map_or(0, |l| l.key)).hash(&mut h);
                        for v in &self.scratch[4..9] {
                            v.to_bits().hash(&mut h);
                        }
                        h.finish() | 1
                    };
                    if drawn[gi] == paint && !self.no_skip && raster[gi].is_some() {
                        content[gi] = filled[gi];
                        report.groups_cached += 1;
                        continue;
                    }
                    // (Drawn differently from last time: it moves.)
                    early.changes[gi] = drawn[gi] != 0;
                    drawn[gi] = paint;
                    let prev = raster[gi].take();
                    // Color glyphs keep their own colors and fade with the
                    // node's opacity only.
                    let opacity = doc.nodes[&plan.nodes[rn].id]
                        .params
                        .get("opacity")
                        .and_then(|p| p.eval(lt))
                        .and_then(|v| v.first().copied())
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0) as f32;
                    let placed = match &lit {
                        Some(l) => {
                            let id = &plan.nodes[rn].id;
                            self.encode_lit(id, &geo, l, prev, region, texel, doc, t, list)?
                        }
                        None => self.encode_raster(&geo, prev, opacity, region, texel, doc, t, list)?,
                    };
                    content[gi] = extent(&placed);
                    raster[gi] = Some(placed);
                    report.kernels_run += 2;
                }
                GroupKind::Particles => {
                    let prev = raster[gi].take();
                    let sprite = inputs.first().cloned();
                    let (readers, fine) = (low_readers[gi].as_deref(), &mut fine[gi]);
                    let placed = self.encode_particles(plan, gi, sprite, prev, need, readers, fine, doc, t, list)?;
                    content[gi] = extent(&placed);
                    raster[gi] = Some(placed);
                    report.kernels_run += 1;
                }
                GroupKind::Render3D => {
                    let front = flat3d::is_front(&doc.nodes[&plan.nodes[g.root].id]);
                    // Motion blur: a 3D scene is rendered only as often as
                    // it moves (about every 1.5 px on screen during the
                    // shutter); samples in between reuse the last render.
                    let plan_mb = self.mb_sample.filter(|_| !self.mb_full).map(|(s, n, tc, span)| {
                        let m = self.scene_motion_px(plan, g, doc, tc - span / 2.0, tc + span / 2.0) / px;
                        if s == 0 && std::env::var("ULTRAFAST_DEBUG_MB").is_ok() {
                            eprintln!("t={tc:.2} group {gi}: 3D moves {m:.2} px over the shutter");
                        }
                        let k = if m.is_finite() {
                            ((m / 1.5).ceil() as u32).clamp(1, n)
                        } else {
                            n
                        };
                        let bucket = |s: u32| s * k / n;
                        let first = s == 0 || bucket(s) != bucket(s - 1);
                        let at = tc - span / 2.0 + span * (bucket(s) as f64 + 0.5) / k as f64;
                        (first, at)
                    });
                    let at = match plan_mb {
                        Some((false, _)) => None,
                        Some((true, at)) => Some(at),
                        None => Some(t),
                    };
                    match at {
                        None => report.groups_cached += 1,
                        Some(at) if front => {
                            let prev = raster[gi].take();
                            let placed = self.encode_front(plan, g, &inputs, prev, doc, at, list)?;
                            content[gi] = extent(&placed);
                            raster[gi] = Some(placed);
                            report.kernels_run += 1;
                        }
                        Some(at) => {
                            let out = slots[g.output].clone();
                            self.encode_render3d(plan, g, &inputs, &out, None, doc, at, list)?;
                            report.kernels_run += 1;
                        }
                    }
                }
                GroupKind::Sim => {
                    let out = slots[g.output].clone();
                    self.encode_sim(plan, gi, &inputs, &out, doc, t, list, report)?;
                    report.kernels_run += 1;
                }
                GroupKind::Blur => {
                    // Blur only the region the source covers (plus the blur's
                    // reach), at reduced resolution for large radii.
                    let src = inputs[0].clone();
                    let (src_bounds, region, spread) = spread.expect("blur group");
                    // A texture this group borrowed is not its own to reuse.
                    let prev = raster[gi]
                        .take()
                        .filter(|_| !std::mem::replace(&mut borrowed[gi], false));
                    if local_time(&plan.nodes[g.root], when).1 {
                        // Kept at its reduced resolution when every reader can
                        // sample it there and has its kernel (not while motion
                        // blur averages it, nor for a fallback reader). Asked
                        // the way each reader will ask: an exact render waits
                        // for the reader's kernel here rather than seeing it
                        // still compiling, so the result never depends on how
                        // far the compile threads got.
                        let keep_low = self.mb_sample.is_none()
                            && low_readers[gi].as_ref().is_some_and(|rs| {
                                rs.iter()
                                    .all(|&c| matches!(self.fused_state(plan, c), KernelState::Ready(_)))
                            });
                        let (placed, b) = self.encode_blur(&src, region, &spread, prev, keep_low, doc, t, list)?;
                        raster[gi] = Some(placed);
                        content[gi] = b;
                        report.kernels_run += 2;
                    } else {
                        // Inactive: the source passes through untouched. Shown
                        // as it is when nothing writes its slot before the last
                        // reader of this group; otherwise copied, since a
                        // later group would reuse that slot first.
                        let slot = slots.iter().position(|s| s.id() == src.tex.id());
                        let last_use = (gi + 1..plan.groups.len())
                            .filter(|&k| plan.groups[k].textures.contains(&TexSource::Group(gi)))
                            .max()
                            .unwrap_or(gi);
                        let crossing = self.mb_frame.as_ref().is_some_and(|f| f.crosses[gi]);
                        let clobbered =
                            slot.is_some_and(|sl| crossing || (gi + 1..=last_use).any(|k| plan.groups[k].output == sl));
                        if clobbered {
                            let desc = src.tex.desc();
                            let tex = match prev {
                                Some(p) if p.tex.desc() == desc => p.tex,
                                other => {
                                    if let Some(p) = other {
                                        self.pool.give_back(p.tex);
                                    }
                                    self.pool.lease(&self.device, desc)?
                                }
                            };
                            list.dispatch(
                                &self.kernels.utility("k_copy"),
                                &tex,
                                &[&src.tex],
                                &header(doc, t, self.view),
                            );
                            raster[gi] = Some(Placed {
                                tex,
                                origin: src.origin,
                                scale: src.scale,
                            });
                        } else {
                            if let Some(p) = prev {
                                self.pool.give_back(p.tex);
                            }
                            raster[gi] = Some(src);
                            borrowed[gi] = true;
                            if let Some(TexSource::Group(from)) = g.textures.first() {
                                early.reads_through(*from, gi, true, crossing, alias);
                            }
                        }
                        content[gi] = src_bounds;
                    }
                }
                GroupKind::Canvas => {
                    let times = match (&self.mb_times, self.mb_sample) {
                        (Some(times), _) => times.to_vec(),
                        (None, Some((_, n, tc, span))) => sample_times(tc, span, n),
                        (None, None) => vec![t],
                    };
                    let run = match self.mb_sample {
                        Some((s, ..)) => stack_draw::Run::One(&times, s as usize),
                        None => stack_draw::Run::All(&times),
                    };
                    let onto = match gi == last {
                        true => canvas::Onto::Frame(slots[g.output].clone()),
                        false => canvas::Onto::Own(raster[gi].take().map(|p| (p, drawn[gi]))),
                    };
                    let own = self.pieces_of(plan, gi);
                    let (placed, b, number) =
                        self.encode_canvas(plan, gi, &inputs, &own, content, region, doc, run, onto, list)?;
                    if gi != last {
                        raster[gi] = Some(placed);
                        // (Kept once it is as it was in the last frame: what goes on
                        // changing is held for nothing.)
                        let same = number != 0 && shown[gi] == number;
                        early.changes[gi] = !g.is_static && !same;
                        shown[gi] = number;
                        let held = std::mem::replace(&mut drawn[gi], number) == number;
                        if held && same && !self.no_skip {
                            content[gi] = filled[gi];
                            report.groups_cached += 1;
                            continue;
                        }
                    }
                    content[gi] = b;
                    report.kernels_run += 1;
                }
                GroupKind::Fused | GroupKind::Stack => 'draw: {
                    // A group pinned for this frame (motion blur), or drawn
                    // elsewhere than the frame, renders into its own texture
                    // instead of its shared slot.
                    let held = raster[gi].take();
                    let keep = match region {
                        Some(r) => held.as_ref().is_some_and(|p| p.tex.desc() == r.desc()),
                        None => held
                            .as_ref()
                            .is_some_and(|p| p.origin == [0.0, 0.0] && p.tex.desc() == *slot_desc),
                    };
                    let held = if keep {
                        held
                    } else {
                        // (One a later phase may still read lasts the frame.)
                        match self.mb_frame.as_ref().is_some_and(|f| f.crosses[gi]) {
                            true => self.mb_release.extend(held.map(|p| p.tex)),
                            false => {
                                if let Some(p) = held {
                                    self.pool.give_back(p.tex);
                                }
                            }
                        }
                        None
                    };
                    raster[gi] = match (region, held) {
                        (Some(r), held) => Some(Placed {
                            tex: match held {
                                Some(p) => p.tex,
                                None => self.pool.lease(&self.device, r.desc())?,
                            },
                            origin: r.origin(px),
                            scale: px,
                        }),
                        (None, held) => held,
                    };
                    if raster[gi].is_none() && self.mb_frame.as_ref().is_some_and(|f| f.pinned[gi]) {
                        raster[gi] = Some(Placed {
                            tex: self.pool.lease(&self.device, *slot_desc)?,
                            origin: [0.0, 0.0],
                            scale: px,
                        });
                    }
                    let out = &match &raster[gi] {
                        Some(p) => p.tex.clone(),
                        None => {
                            let s = g.output;
                            slot_used[s] = self.frame_no;
                            if !resident[s] {
                                slots[s] = self.pool.lease(&self.device, *slot_desc)?;
                                resident[s] = true;
                                for &w in slot_groups[s].iter().filter(|&&w| w != gi) {
                                    cache[w] = None;
                                }
                            }
                            slots[s].clone()
                        }
                    };
                    if g.kind != GroupKind::Fused {
                        let times = match self.mb_sample {
                            Some((_, n, tc, span)) => sample_times(tc, span, n),
                            None => vec![t],
                        };
                        let run = match self.mb_sample {
                            Some((s, ..)) => stack_draw::Run::One(&times, s as usize),
                            None => stack_draw::Run::All(&times),
                        };
                        let b = self.encode_stack(plan, gi, &inputs, content, region, doc, run, out, list)?;
                        let b = intersect(b, region.map_or(frame_rect, |r| r.rect(px)));
                        content[gi] = b;
                        report.kernels_run += 1;
                        break 'draw;
                    }
                    // (Nothing of it shows, whatever its kernel would make of a
                    // layer without any size.)
                    let [x0, y0, x1, y1] = content[gi];
                    if x0 >= x1 || y0 >= y1 {
                        list.dispatch(&self.kernels.utility("k_clear"), out, &[], &whole(out, t));
                        report.kernels_run += 1;
                        break 'draw;
                    }
                    let state = self.fused_state(plan, gi);
                    let scale = g.coarse.and_then(|n| ops::render_scale(&doc.nodes[&plan.nodes[n].id]));
                    match state {
                        KernelState::Ready(k) if scale.is_some() => {
                            // Reduced resolution: render coarse texels, then
                            // upscale into the slot.
                            let r = scale.unwrap() as f32;
                            let v = self.view;
                            let low = TextureDesc {
                                width: ((v.w as f32 * r).ceil() as u32).max(1),
                                height: ((v.h as f32 * r).ceil() as u32).max(1),
                                format: PixelFormat::Rgba16Float,
                                cpu_readable: false,
                            };
                            let tmp = self.pool.lease(&self.device, low)?;
                            self.scratch[1] = v.px / r;
                            list.dispatch(&k, &tmp, &in_tex, &self.scratch);
                            self.scratch[1] = v.px;
                            let mut p = header(doc, t, v).to_vec();
                            p.extend([v.px, 0.0, 0.0, 0.0, 0.0, v.px / r, 1.0]);
                            list.dispatch(&self.kernels.utility("k_resample"), out, &[&tmp], &p);
                            self.pool.give_back(tmp);
                            report.kernels_run += 2;
                        }
                        KernelState::Ready(k) => {
                            list.dispatch(&k, out, &in_tex, &self.scratch);
                            report.kernels_run += 1;
                        }
                        KernelState::Pending => {
                            let left_out = match region.filter(|_| cropped) {
                                None => {
                                    self.encode_fallback(plan, gi, &inputs, out, region, doc, t, list, &res_info)?
                                }
                                // (Its parts one by one, which may lie anywhere,
                                // then as much of them as it shows.)
                                Some(r) => {
                                    let all = self.pool.lease(&self.device, *slot_desc)?;
                                    let left_out =
                                        self.encode_fallback(plan, gi, &inputs, &all, None, doc, t, list, &res_info)?;
                                    let src = Placed {
                                        tex: all.clone(),
                                        origin: r.origin(px).map(|v| -v),
                                        scale: px,
                                    };
                                    self.copy_placed(&src, out, doc, t, list)?;
                                    self.pool.give_back(all);
                                    left_out
                                }
                            };
                            report.groups_fallback += 1;
                            report.ops_left_out += left_out;
                            // A fallback result is not final: never cache it
                            // (unless no kernel is on its way).
                            if !self.op_by_op || left_out > 0 {
                                cache[gi] = None;
                            }
                        }
                        KernelState::Failed(e) => {
                            self.diagnose(&plan.nodes[g.root].id.clone(), e);
                            list.dispatch(&self.kernels.utility("k_clear"), out, &[], &whole(out, t));
                        }
                    }
                }
            }
            if let (Some(r), Some(p)) = (self.needs.cut(gi), &raster[gi]) {
                self.cut_off(p, r, t, list);
                content[gi] = intersect(content[gi], r);
            }
            filled[gi] = content[gi];
            self.ran[gi] = true;
            self.time_group(plan, gi, list)?;
        }
        let gl = plan.groups.len();
        if collect && gl > 0 && live[gl - 1] && self.mb_acc[gl - 1].is_some() {
            let out = placed_of(slots, raster, alias, gl - 1);
            self.encoding = Some(gl - 1);
            self.mb_collect(gl - 1, out, content[gl - 1], plan.groups[gl - 1].kind, doc, list)?;
        }
        if gl > 0 {
            self.free_early(&mut early, gl - 1, plan, &live, last, raster, borrowed, drawn, cache);
        }
        Ok(placed_of(slots, raster, alias, last))
    }

    /// Group `k` has run: the vector layers and blurs nothing after it reads
    /// in this pass give their textures back to the pool, for the groups
    /// after to draw in. (Not one a later phase of a motion-blurred frame
    /// reads, nor one that shows another's texture.)
    #[allow(clippy::too_many_arguments)]
    fn free_early(
        &mut self,
        early: &mut Early,
        k: usize,
        plan: &Plan,
        live: &[bool],
        out: usize,
        raster: &mut [Option<Placed>],
        borrowed: &[bool],
        drawn: &mut [u64],
        cache: &mut [Option<StaticKey>],
    ) {
        if self.keep_layers {
            return;
        }
        for s in std::mem::take(&mut early.at[k]) {
            let g = &plan.groups[s];
            let crosses = self.mb_frame.as_ref().is_some_and(|f| f.crosses[s]);
            if early.until[s] != k
                || s == out
                || !live[s]
                || borrowed[s]
                || crosses
                || !matches!(
                    g.kind,
                    GroupKind::Raster
                        | GroupKind::Blur
                        | GroupKind::Fused
                        | GroupKind::Stack
                        | GroupKind::Canvas
                        | GroupKind::Particles
                )
            {
                continue;
            }
            // Kept, while there is room, unless it is drawn anew each frame:
            // a layer that changed, a blur or composite that isn't still.
            let anew = match g.kind {
                GroupKind::Raster | GroupKind::Canvas => early.changes[s] && !self.run_up,
                _ => !g.is_static && self.ran[s],
            };
            let bytes = own_bytes(raster, borrowed, s);
            if !anew && self.keeping.keeps(s, bytes) {
                continue;
            }
            if let Some(p) = raster[s].take() {
                early.gone[s] = true;
                self.freed.push((s, bytes));
                self.pool.give_back_early(p.tex);
                drawn[s] = 0;
                cache[s] = None;
            }
        }
    }

    /// While profiling, runs what is recorded (group `gi`) and adds up how
    /// long the GPU took.
    fn time_group(&mut self, plan: &Plan, gi: usize, list: &mut CommandList) -> Result<(), RenderError> {
        if self.profile.is_none() {
            return Ok(());
        }
        let g = &plan.groups[gi];
        let ids: Vec<&str> = g.nodes.iter().map(|&n| plan.nodes[n].id.as_str()).collect();
        let names = if ids.len() > 4 {
            format!("{} +{}", ids[..3].join(" "), ids.len() - 3)
        } else {
            ids.join(" ")
        };
        let label = format!("g{gi} {:?} [{names}]", g.kind);
        let sub = std::mem::replace(list, self.device.begin()?).submit();
        // Timed now: a backend may reuse the submission's slot (and its
        // timestamps) before a later read.
        let ms = sub.wait()?.gpu_ms;
        if let Some(p) = &mut self.profile {
            let e = p.totals.entry(label).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        Ok(())
    }

    /// Under motion blur a shader's clock reads the frame's time, not the
    /// sample's (its last packed value, right after `ops::pack`), unless the
    /// shader asks to be sampled.
    fn hold_shader_clock(&mut self, pn: &plan::PlanNode, node: &ultrafast_graph::Node, is_static: bool) {
        if pn.def.name == "shader"
            && !ops::samples_motion(node)
            && let Some((_, _, tc, _)) = self.mb_sample
            && let Some(v) = self.scratch.last_mut()
        {
            *v = if is_static { 0.0 } else { local_time(pn, tc).0 as f32 };
        }
    }

    /// Gaussian blur of `src` over the region its content covers plus the
    /// blur's reach. Large radii run at 1/2..1/8 resolution (the result is
    /// band-limited anyway) and are upsampled into the output, or with
    /// `keep_low` returned at that resolution (its readers sample it).
    /// Returns the placed result and its content bounds.
    #[allow(clippy::too_many_arguments)]
    fn encode_blur(
        &mut self,
        src: &Placed,
        region: ops::Rect,
        spread: &Spread,
        prev: Option<Placed>,
        keep_low: bool,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<(Placed, ops::Rect), RenderError> {
        let r = region;
        // The region on the device grid: texels of the view's size (px
        // frame px each), so a blur at a larger size keeps its detail.
        let px = self.view.px;
        let pxd = px as f64;
        let (x0, y0) = ((r[0] / pxd).floor(), (r[1] / pxd).floor());
        let (x1, y1) = ((r[2] / pxd).ceil().max(x0 + 1.0), (r[3] / pxd).ceil().max(y0 + 1.0));
        let (rw, rh) = ((x1 - x0) as u32, (y1 - y0) as u32);
        let bucket = |v: u32| (v.div_ceil(RASTER_BUCKET) * RASTER_BUCKET).max(RASTER_BUCKET);
        let desc = |w: u32, h: u32| TextureDesc {
            width: w,
            height: h,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        // Two passes, each along one direction (frame axes, unless what it
        // blurs was turned or stretched by a transform).
        let [(s1, d1), (s2, d2)] = spread.0.map(|(s, d)| (s as f32, d.map(|v| v as f32)));
        // Downscale so each pass needs about 3 sigma of taps at >= 3 texels.
        let mut f = 1.0f32;
        while f < 8.0 && s1.min(s2) / px / (f * 2.0) >= 3.0 {
            f *= 2.0;
        }
        let out_desc = if f > 1.0 && keep_low {
            desc(bucket(rw.div_ceil(f as u32)), bucket(rh.div_ceil(f as u32)))
        } else {
            desc(bucket(rw), bucket(rh))
        };
        let out = match prev {
            Some(p) if p.tex.desc() == out_desc => p.tex,
            Some(p) => {
                self.pool.give_back(p.tex);
                self.pool.lease(&self.device, out_desc)?
            }
            None => self.pool.lease(&self.device, out_desc)?,
        };
        let blur = self.kernels.utility("k_blur_region");
        let resample = self.kernels.utility("k_resample");
        let hdr = header(doc, t, self.view);
        let (ox, oy) = ((x0 * pxd) as f32, (y0 * pxd) as f32);
        let p = |v: &[f32]| {
            let mut x = hdr.to_vec();
            x.extend_from_slice(v);
            x
        };
        let si = src.scale;
        // Texel sizes in frame px: the view's, and f of them downscaled.
        let (t1, tf) = (px, f * px);
        let scale = if f == 1.0 {
            let tmp = self.pool.lease(&self.device, out_desc)?;
            list.dispatch(
                &blur,
                &tmp,
                &[&src.tex],
                &p(&[s1, d1[0], d1[1], t1, ox, oy, src.origin[0], src.origin[1], si]),
            );
            list.dispatch(&blur, &out, &[&tmp], &p(&[s2, d2[0], d2[1], t1, ox, oy, ox, oy, t1]));
            self.pool.give_back(tmp);
            t1
        } else if keep_low {
            let b = self.pool.lease(&self.device, out_desc)?;
            list.dispatch(
                &resample,
                &out,
                &[&src.tex],
                &p(&[tf, ox, oy, src.origin[0], src.origin[1], si, 2.0]),
            );
            list.dispatch(&blur, &b, &[&out], &p(&[s1, d1[0], d1[1], tf, ox, oy, ox, oy, tf]));
            list.dispatch(&blur, &out, &[&b], &p(&[s2, d2[0], d2[1], tf, ox, oy, ox, oy, tf]));
            self.pool.give_back(b);
            tf
        } else {
            let low = desc(bucket(rw.div_ceil(f as u32)), bucket(rh.div_ceil(f as u32)));
            let a = self.pool.lease(&self.device, low)?;
            let b = self.pool.lease(&self.device, low)?;
            list.dispatch(
                &resample,
                &a,
                &[&src.tex],
                &p(&[tf, ox, oy, src.origin[0], src.origin[1], si, 2.0]),
            );
            list.dispatch(&blur, &b, &[&a], &p(&[s1, d1[0], d1[1], tf, ox, oy, ox, oy, tf]));
            list.dispatch(&blur, &a, &[&b], &p(&[s2, d2[0], d2[1], tf, ox, oy, ox, oy, tf]));
            list.dispatch(&resample, &out, &[&a], &p(&[t1, ox, oy, ox, oy, tf, 1.0]));
            self.pool.give_back(a);
            self.pool.give_back(b);
            t1
        };
        Ok((
            Placed {
                tex: out,
                origin: [ox, oy],
                scale,
            },
            [x0 * pxd, y0 * pxd, x1 * pxd, y1 * pxd],
        ))
    }

    /// Copies a placed texture into a frame-sized one (tier-0 `opacity` at 1).
    fn copy_placed(
        &self,
        src: &Placed,
        dst: &Texture,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        let k = self.kernels.tier0_kernel("opacity").map_err(RenderError::Setup)?;
        let mut p = header(doc, t, self.view).to_vec();
        // (Opacity 1, over all of `dst`, whatever it covers.)
        p.extend([1.0, 0.0, 0.0, 1.0, src.origin[0], src.origin[1], src.scale]);
        list.dispatch(&k, dst, &[&src.tex], &p);
        Ok(())
    }

    /// Runs a fused group as a chain of tier-0 kernels (one per node, through
    /// pooled temporaries) while its fused kernel compiles. Returns how many
    /// of its ops have none, and were left out (or are cut off, see
    /// [`moves_its_own`]).
    #[allow(clippy::too_many_arguments)]
    fn encode_fallback(
        &mut self,
        plan: &Plan,
        gi: usize,
        inputs: &[Placed],
        out: &Texture,
        region: Option<Region>,
        doc: &Document,
        t: f64,
        list: &mut CommandList,
        res_info: &HashMap<&str, ResourceInfo>,
    ) -> Result<usize, RenderError> {
        let g = &plan.groups[gi];
        let mut left_out = moves_its_own(plan, g) as usize;
        let desc = out.desc();
        // Temporaries sit where the output does.
        let origin = region.map_or([0.0, 0.0], |r| r.origin(self.view.px));
        let mut value: HashMap<usize, Placed> = HashMap::new();
        let mut leased = Vec::new();
        let external =
            |ts: TexSource| -> Option<Placed> { g.textures.iter().position(|x| *x == ts).map(|p| inputs[p].clone()) };
        for &ni in &g.nodes {
            let pn = &plan.nodes[ni];
            let target = if ni == g.root {
                out.clone()
            } else {
                let tex = self.pool.lease(&self.device, desc)?;
                leased.push(tex.clone());
                tex
            };
            // Inputs: inlined nodes come from temporaries, materialized ones
            // are this group's external textures.
            let port_tex: Vec<Placed> = pn
                .inputs
                .iter()
                .map(|&src| {
                    value.get(&src).cloned().unwrap_or_else(|| {
                        external(TexSource::Group(plan.group_of[src])).unwrap_or(Placed {
                            tex: self.placeholder.clone(),
                            origin: [0.0, 0.0],
                            scale: 1.0,
                        })
                    })
                })
                .collect();
            let mut p = header(doc, t, self.view).to_vec();
            let info = if ops::uses_resource(pn.def) {
                res_info.get(pn.variant.as_str()).copied()
            } else {
                None
            };
            let (lt, on) = local_time(pn, self.at(t));
            ops::pack(pn.def, &pn.id, &doc.nodes[&pn.id], &doc.format, lt, info, &mut p)?;
            if ops::guarded(pn.def) {
                p.extend(ops::UNBOUNDED.map(|v| v as f32));
            }
            // Inactive nodes pass their destination/source through, or go
            // transparent if they have none.
            if !on {
                match ops::passthrough(pn.def, port_tex.len()) {
                    Some(i) => {
                        // (In the target's own grid.)
                        let mut src = port_tex[i].clone();
                        src.origin = [src.origin[0] - origin[0], src.origin[1] - origin[1]];
                        self.copy_placed(&src, &target, doc, t, list)?
                    }
                    None => list.dispatch(&self.kernels.utility("k_clear"), &target, &[], &whole(&target, t)),
                }
                value.insert(
                    ni,
                    Placed {
                        tex: target,
                        origin,
                        scale: self.view.px,
                    },
                );
                continue;
            }
            match self.kernels.tier0(pn.def.func).cloned() {
                Some(t0) => {
                    let k = self.kernels.tier0_kernel(pn.def.func).map_err(RenderError::Setup)?;
                    let bound: Vec<Placed> = t0
                        .bindings
                        .iter()
                        .map(|&b| {
                            if b == usize::MAX {
                                external(TexSource::Resource(pn.variant.clone())).unwrap_or(Placed {
                                    tex: self.placeholder.clone(),
                                    origin: [0.0, 0.0],
                                    scale: 1.0,
                                })
                            } else {
                                port_tex[b].clone()
                            }
                        })
                        .collect();
                    p.extend(Region::params(region.as_ref()));
                    for b in &bound {
                        p.extend(b.origin);
                        p.push(b.scale);
                    }
                    let refs: Vec<&Texture> = bound.iter().map(|b| &b.tex).collect();
                    list.dispatch(&k, &target, &refs, &p);
                }
                None => {
                    left_out += 1;
                    list.dispatch(&self.kernels.utility("k_clear"), &target, &[], &whole(&target, t))
                }
            }
            value.insert(
                ni,
                Placed {
                    tex: target,
                    origin,
                    scale: self.view.px,
                },
            );
        }
        // Temporaries go back to the pool now: later frames reuse them in
        // queue order, after this frame's reads.
        for tex in leased {
            self.pool.give_back(tex);
        }
        Ok(left_out)
    }

    /// Mean squared error (8-bit sRGB units, over black) between frame `t`
    /// and `reference` (an RGBA8 sRGB texture of the frame's size), reduced
    /// on the GPU: only one partial sum per 16x16 tile is read back.
    pub fn frame_mse(&mut self, doc: &Document, t: f64, reference: &Texture) -> Result<f64, RenderError> {
        let (w, h) = self.frame_size(doc);
        let groups = (w.div_ceil(16) * h.div_ceil(16)) as usize;
        if self.diff_buf.as_ref().is_none_or(|b| b.len() < groups * 4) {
            self.diff_buf = Some(self.device.create_buffer(groups * 4, None)?);
        }
        let buf = self.diff_buf.clone().unwrap();
        let (sub, _) = self.submit_frame_with(doc, t, |o| {
            let mut p = o.header.to_vec();
            p.extend(o.origin);
            o.list.dispatch_ex(
                &o.kernels.utility("k_diff"),
                o.texture,
                &[o.texture, reference],
                &p,
                Bindings {
                    buffers: &[BufferBinding::Buffer(&buf)],
                    grid: Some((w, h)),
                    threadgroup: Some((16, 16)),
                    ..Default::default()
                },
            );
        })?;
        sub.wait()?;
        let sum: u64 = self
            .device
            .read_buffer(&buf, groups * 4)
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64)
            .sum();
        Ok(sum as f64 / (w as f64 * h as f64 * 3.0))
    }

    /// Renders frame `t` as a video without alpha shows it: flattened over
    /// black by the export's own encode (sRGB RGBA8, alpha 255). Where the
    /// document draws nothing, that is black, not see-through.
    pub fn render_opaque_rgba8(&mut self, doc: &Document, t: f64) -> Result<(Vec<u8>, FrameReport), RenderError> {
        self.render_readback(doc, t, Readback::Srgb8, true)
    }

    /// Renders frame `t`, waits, and returns tightly packed sRGB RGBA8
    /// pixels with straight alpha (transparent where nothing is drawn).
    pub fn render_rgba8(&mut self, doc: &Document, t: f64) -> Result<(Vec<u8>, FrameReport), RenderError> {
        let (sub, report) = self.submit_frame(doc, t, true)?;
        sub.wait()?;
        let mut px = self.read_export()?;
        clear_transparent(&mut px);
        Ok((px, report))
    }

    /// Renders frame `t`, waits, and returns it tightly packed as `kind`.
    /// `opaque` flattens it over black, as a video without alpha shows it;
    /// otherwise alpha is straight.
    pub fn render_readback(
        &mut self,
        doc: &Document,
        t: f64,
        kind: Readback,
        opaque: bool,
    ) -> Result<(Vec<u8>, FrameReport), RenderError> {
        let format = match kind {
            Readback::Srgb8 => PixelFormat::Rgba8Unorm,
            Readback::SrgbHalf | Readback::LinearHalf => PixelFormat::Rgba16Float,
        };
        let mode = match (kind, opaque) {
            (Readback::LinearHalf, true) => 3.0,
            (Readback::LinearHalf, false) => 2.0,
            (_, true) => 1.0,
            (_, false) => 0.0,
        };
        let (w, h) = self.frame_size(doc);
        let ex = self.export_texture(w, h, format)?;
        let (sub, report) = self.submit_frame_with(doc, t, |o| {
            let mut p = o.header.to_vec();
            p.extend(o.origin);
            p.push(mode);
            o.list
                .dispatch(&o.kernels.utility("k_encode_srgb8"), &ex, &[o.texture], &p);
        })?;
        sub.wait()?;
        let mut px = self.read_export()?;
        if kind == Readback::Srgb8 && !opaque {
            clear_transparent(&mut px);
        }
        Ok((px, report))
    }

    /// Renders frame `t` the way the player shows it: letterboxed into a
    /// `width` x `height` view with the timeline drawn over it (`hud`: on,
    /// playhead 0..1, loop in, loop out, emphasis, playing). RGBA8, sRGB.
    pub fn render_presented(
        &mut self,
        doc: &Document,
        t: f64,
        width: u32,
        height: u32,
        hud: [f32; 6],
        marks: &[([f32; 4], f32)],
    ) -> Result<Vec<u8>, RenderError> {
        let view = self.device.create_texture(TextureDesc {
            width,
            height,
            format: PixelFormat::Rgba8Unorm,
            cpu_readable: true,
        })?;
        let (fw, fh) = self.frame_size(doc);
        let (fw, fh) = (fw as f32, fh as f32);
        let (dw, dh) = (width as f32, height as f32);
        let s = (dw / fw).min(dh / fh);
        let rect = [(dw - fw * s) / 2.0, (dh - fh * s) / 2.0, fw * s, fh * s];
        let (sub, _) = self.submit_frame_with(doc, t, |o| {
            let mut p = o.header.to_vec();
            p.extend(o.origin);
            p.extend(rect);
            p.extend([dw, dh, 0.07, 0.07, 0.08]);
            p.extend(hud);
            // Edit outlines: frame-space bounds mapped into the view.
            p.push(marks.len().min(4) as f32);
            for k in 0..4 {
                match marks.get(k) {
                    Some((b, a)) => p.extend([
                        rect[0] + b[0] * s - 6.0,
                        rect[1] + b[1] * s - 6.0,
                        rect[0] + b[2] * s + 6.0,
                        rect[1] + b[3] * s + 6.0,
                        *a,
                    ]),
                    None => p.extend([0.0; 5]),
                }
            }
            o.list.dispatch_ex(
                &o.kernels.utility("k_present"),
                &view,
                &[o.texture],
                &p,
                ultrafast_gpu::Bindings {
                    grid: Some((width, height)),
                    ..Default::default()
                },
            );
        })?;
        sub.wait()?;
        Ok(self.device.readback(&view)?)
    }

    /// Reads the last exported frame. Counted as a readback.
    pub fn read_export(&self) -> Result<Vec<u8>, GpuError> {
        self.device
            .readback(self.export.as_ref().expect("no frame exported yet"))
    }
}

/// Straight-alpha RGBA8 whose alpha rounded to 0 carries no color: the
/// encoder divides color by coverage, and coverage a hair above zero (the
/// tails exact-coverage rasterization leaves along a row) would otherwise
/// paint full color into transparent pixels, invisible when composited but
/// seen as streaks by anything that reads the color channels alone.
fn clear_transparent(px: &mut [u8]) {
    for p in px.chunks_exact_mut(4) {
        if p[3] == 0 {
            p[..3].fill(0);
        }
    }
}

/// A kernel header for a utility that fills all of `out`, whatever it covers.
fn whole(out: &Texture, t: f64) -> [f32; 4] {
    let d = out.desc();
    [t as f32, 1.0, d.width as f32, d.height as f32]
}

/// Whether a group has a warp over another of its ops. Op by op, that one is
/// drawn into a picture of the size and place the output has, in its own
/// coordinates: what the warp would bring in from beside it (a glow around
/// (0, 0) that is moved to the middle) is not there.
fn moves_its_own(plan: &Plan, g: &plan::Group) -> bool {
    g.nodes.iter().any(|&n| {
        let pn = &plan.nodes[n];
        pn.def.form == ops::Form::Warp && pn.inputs.iter().any(|i| g.nodes.contains(i))
    })
}

/// A part of the frame's plane, on the grid of device texels.
#[derive(Debug, Clone, Copy)]
struct Region {
    x: i64,
    y: i64,
    w: u32,
    h: u32,
}

impl Region {
    /// The texels covering `r` (frame px; `px` a texel).
    fn on_grid(r: ops::Rect, px: f32) -> Self {
        let px = px as f64;
        if r[0] >= r[2] || r[1] >= r[3] {
            return Self {
                x: 0,
                y: 0,
                w: RASTER_BUCKET,
                h: RASTER_BUCKET,
            };
        }
        let (x, y) = ((r[0] / px).floor() as i64, (r[1] / px).floor() as i64);
        let size =
            |a: f64, o: i64| ((((a / px).ceil() as i64 - o).max(1)) as u32).div_ceil(RASTER_BUCKET) * RASTER_BUCKET;
        Self {
            x,
            y,
            w: size(r[2], x),
            h: size(r[3], y),
        }
    }

    /// The texels of the frame that `r` (frame px) is in, out to steps, when
    /// they are much fewer than all.
    fn part_of_frame(r: ops::Rect, view: View) -> Option<Self> {
        let step = RASTER_BUCKET as f64;
        let side = |lo: f64, hi: f64, most: u32| {
            let (lo, hi) = ((lo / view.px as f64).max(0.0), (hi / view.px as f64).min(most as f64));
            match lo < hi {
                true => {
                    let from = ((lo / step).floor() * step) as u32;
                    (from, (((hi / step).ceil() * step) as u32).min(most) - from)
                }
                false => (0, 0),
            }
        };
        let ((x, w), (y, h)) = (side(r[0], r[2], view.w), side(r[1], r[3], view.h));
        if w == 0 || h == 0 {
            // (It shows nothing.)
            let one = |n: u32| RASTER_BUCKET.min(n);
            return Some(Self {
                x: 0,
                y: 0,
                w: one(view.w),
                h: one(view.h),
            });
        }
        (w as u64 * h as u64 * 4 <= view.w as u64 * view.h as u64 * 3).then_some(Self {
            x: x as i64,
            y: y as i64,
            w,
            h,
        })
    }

    fn origin(&self, px: f32) -> [f32; 2] {
        [self.x as f32 * px, self.y as f32 * px]
    }

    fn rect(&self, px: f32) -> ops::Rect {
        let p = px as f64;
        let (x, y) = (self.x as f64 * p, self.y as f64 * p);
        [x, y, x + self.w as f64 * p, y + self.h as f64 * p]
    }

    fn desc(&self) -> TextureDesc {
        TextureDesc {
            width: self.w,
            height: self.h,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        }
    }

    /// What a fused kernel reads of where it draws ([`codegen::Slot::Origins`]).
    fn params(r: Option<&Self>) -> [f32; 3] {
        r.map_or([0.0; 3], |r| [r.x as f32, r.y as f32, 1.0])
    }
}

/// Kernel header: time, output texel size in frame pixels (the view's: 1
/// at the document's own size, 0.5 at twice it), frame width and height
/// (always the document's).
fn header(doc: &Document, t: f64, view: View) -> [f32; 4] {
    [t as f32, view.px, doc.format.width as f32, doc.format.height as f32]
}

/// Which groups can affect the output at time `t`: walk back from the
/// output; an inactive gated node keeps only its passthrough input alive.
fn live_groups(plan: &Plan, t: impl Into<At>, canvases: Shows) -> Vec<bool> {
    live_from(plan, t, &output_nodes(plan), canvases)
}

/// Which of its inputs a canvas shows now, by plan node; None for any other
/// node.
type Shows<'a> = &'a mut dyn FnMut(usize) -> Option<Vec<usize>>;

/// What a group draws, for people: "node `hill`", or "nodes `a`, `b` and 5
/// more". Document nodes: a vector layer alone, whatever was pushed down
/// onto it, and a copy by what it is a copy of.
fn group_label(plan: &Plan, g: &plan::Group) -> String {
    let nodes = match (&g.raster, &g.stack) {
        (Some(rc), _) => std::slice::from_ref(&rc.node),
        // (A stack can hold thousands: its first few say which it is.)
        (_, Some(_)) => &g.nodes[..g.nodes.len().min(64)],
        _ => &g.nodes[..],
    };
    let mut ids: Vec<String> = Vec::new();
    for &n in nodes {
        let id = &plan.nodes[n].id;
        let own = format!("`{}`", id.split(['/', '~']).next().unwrap_or(id));
        if !ids.contains(&own) {
            ids.push(own);
        }
    }
    match &ids[..] {
        [] => "the frame".into(),
        [one] => format!("node {one}"),
        [a, b] => format!("nodes {a} and {b}"),
        [a, b, rest @ ..] => format!("nodes {a}, {b} and {} more", rest.len()),
    }
}

/// Groups needed to evaluate `roots` (node indices) at time `t`.
fn live_from(plan: &Plan, t: impl Into<At>, roots: &[usize], canvases: Shows) -> Vec<bool> {
    live_unless(plan, t.into(), roots, |_| false, canvases).1
}

/// The node the picture is.
fn output_nodes(plan: &Plan) -> Vec<usize> {
    plan.nodes.len().checked_sub(1).into_iter().collect()
}

/// Each group's phase in a motion-blurred frame, in plan order (inputs come
/// first), given the groups `here` that are sampled for what they hold and
/// those `live` this frame. A group that reads nothing moving: 0. One
/// sampled: odd, the wave of the sampled groups it reads, or the next one
/// after anything else it reads (whose sampled inputs it then reads as
/// averages). Any other group reading something moving: even, after what it
/// reads. (One that does not run this frame is read as nothing: 0, so it
/// keeps nothing waiting.)
fn mb_phases(plan: &Plan, here: &[bool], live: &[bool]) -> Vec<u32> {
    let ng = plan.groups.len();
    let mut phase = vec![0u32; ng];
    let mut affected = vec![false; ng];
    for g in 0..ng {
        if !live[g] {
            continue;
        }
        let mut p = 0u32;
        for ts in &plan.groups[g].textures {
            let TexSource::Group(i) = *ts else { continue };
            if !affected[i] {
                continue;
            }
            let sampled_i = phase[i] % 2 == 1;
            p = p.max(match (here[g], sampled_i) {
                (true, true) | (false, false) => phase[i],
                _ => phase[i] + 1,
            });
        }
        affected[g] = here[g] || p > 0;
        phase[g] = match (affected[g], here[g]) {
            (false, _) => 0,
            (true, true) => p.max(1) | 1,
            (true, false) => p.max(2),
        };
    }
    // A moving vector layer (it reads nothing, and draws into a texture
    // of its own) can be sampled in any wave: in the first that reads
    // it, so that what reads it there takes its samples rather than its
    // average.
    let mut reader = vec![u32::MAX; ng];
    for g in (0..ng).rev() {
        if !live[g] {
            continue;
        }
        if here[g] && plan.groups[g].kind == GroupKind::Raster && reader[g] != u32::MAX && reader[g] % 2 == 1 {
            phase[g] = reader[g];
        }
        for ts in &plan.groups[g].textures {
            if let TexSource::Group(i) = *ts {
                reader[i] = reader[i].min(phase[g]);
            }
        }
    }
    phase
}

/// When a shutter opens that is open for `span`, half of that, and when it
/// closes.
fn shutter(t: f64, span: f64) -> carry::Three {
    [t - span / 2.0, t, t + span / 2.0]
}

/// The instants of a motion-blurred frame's samples.
fn sample_times(t: f64, span: f64, n: u32) -> Vec<f64> {
    (0..n)
        .map(|s| t - span / 2.0 + span * (s as f64 + 0.5) / n as f64)
        .collect()
}

/// Like [`live_groups`], without the layers faded out entirely: what an
/// `over`, a `blend` or an `opacity` shows at opacity 0, and vector layers
/// whose own opacity is 0, over the whole shutter (`times`, with `t`). Films
/// that run simulations keep them all: a simulation goes on unseen.
fn live_shown(plan: &Plan, facts: &Facts, t: f64, times: &[f64], canvases: Shows) -> Vec<bool> {
    live_shown_nodes(plan, facts, t, times, canvases).1
}

/// The same, with the nodes that show, and those that hide themselves at the
/// frame's time (whether they do at all of `times`).
#[allow(clippy::type_complexity)]
fn live_shown_nodes(
    plan: &Plan,
    facts: &Facts,
    t: f64,
    times: &[f64],
    canvases: Shows,
) -> (Vec<bool>, Vec<bool>, Vec<(usize, bool)>) {
    let simulated = plan.groups.iter().any(|g| g.kind == GroupKind::Sim);
    let roots: Vec<usize> = plan.nodes.len().checked_sub(1).into_iter().collect();
    let mut hidden = Vec::new();
    let fades = |i: usize| match facts.fades[i] {
        _ if simulated => false,
        Fades::Never => false,
        Fades::Always => true,
        Fades::While(_) => match facts.hides(plan, i, t, times) {
            None => false,
            Some(all) => {
                hidden.push((i, all));
                all
            }
        },
    };
    let (nodes, groups) = live_unless(plan, t.into(), &roots, fades, canvases);
    (nodes, groups, hidden)
}

/// Nodes and groups needed to evaluate `roots`, where a node that is `faded`
/// shows nothing of its own (a composite shows its background).
fn live_unless(
    plan: &Plan,
    t: At,
    roots: &[usize],
    mut faded: impl FnMut(usize) -> bool,
    canvases: Shows,
) -> (Vec<bool>, Vec<bool>) {
    let n = plan.nodes.len();
    let mut live = vec![false; n];
    let mut stack: Vec<u32> = roots.iter().map(|&r| r as u32).collect();
    while let Some(i) = stack.pop() {
        let i = i as usize;
        if live[i] {
            continue;
        }
        if plan.links.gated[i] && !local_time(&plan.nodes[i], t).1 {
            live[i] = true;
            let pn = &plan.nodes[i];
            if let Some(k) = ops::passthrough(pn.def, pn.inputs.len()) {
                stack.push(pn.inputs[k] as u32);
            }
            continue;
        }
        if faded(i) {
            let pn = &plan.nodes[i];
            match pn.def.name {
                // A vector layer: nothing to draw at all (unless it is what
                // was asked for).
                "path" | "text" => {
                    live[i] = roots.contains(&i);
                    continue;
                }
                // Its foreground doesn't show; the background does.
                "over" | "blend" if pn.inputs.len() == 2 => {
                    live[i] = true;
                    stack.push(pn.inputs[1] as u32);
                    continue;
                }
                "opacity" => {
                    live[i] = true;
                    continue;
                }
                _ => {}
            }
        }
        live[i] = true;
        let inputs = plan.links.inputs(i);
        match canvases(i) {
            Some(shown) => stack.extend(shown.into_iter().map(|k| inputs[k])),
            None => stack.extend_from_slice(inputs),
        }
    }
    let groups = plan.groups.iter().map(|g| g.nodes.iter().any(|&m| live[m])).collect();
    (live, groups)
}

/// Per blur group and per group of a vector layer, copies or particles, the
/// fused groups reading it when every reader samples its inputs where it needs
/// them (fused groups outside their loops, which read layer textures texel for
/// texel, blurs, stacks and canvases): such a blur can stay at the reduced
/// resolution it is computed at, such a layer be drawn finer, or coarser. Never
/// the output.
fn low_readers(plan: &Plan) -> Vec<Option<Vec<usize>>> {
    let kept = |(g, group): (usize, &plan::Group)| {
        let any = matches!(group.kind, GroupKind::Blur | GroupKind::Raster | GroupKind::Particles);
        (any && g + 1 < plan.groups.len()).then(Vec::new)
    };
    let mut out: Vec<Option<Vec<usize>>> = plan.groups.iter().enumerate().map(kept).collect();
    for (c, gr) in plan.groups.iter().enumerate() {
        let mut exact = vec![false; gr.textures.len()];
        for (_, _, l) in gr.runs.iter().flat_map(|r| &r.layers) {
            if let codegen::LayerRef::Texture(b) = l {
                exact[*b] = true;
            }
        }
        for (t, exact) in gr.textures.iter().zip(exact) {
            let TexSource::Group(g) = t else { continue };
            let Some(fused) = &mut out[*g] else { continue };
            match gr.kind {
                GroupKind::Blur | GroupKind::Stack | GroupKind::Canvas => {}
                GroupKind::Fused if !exact => {
                    if fused.last() != Some(&c) {
                        fused.push(c)
                    }
                }
                _ => out[*g] = None,
            }
        }
    }
    out
}

/// A group's output as its readers see it (through passthroughs).
fn placed_output(active: &Active, mut gi: usize) -> Placed {
    while let Some(src) = active.alias[gi] {
        gi = src;
    }
    match &active.raster[gi] {
        Some(p) => p.clone(),
        None => Placed {
            tex: active.slots[active.plan.groups[gi].output].clone(),
            origin: [0.0, 0.0],
            scale: active.view.px,
        },
    }
}

/// How far (frame px) a `transform` node moves what it shows between local
/// times l0 and l1: the largest shift of any point of the frame.
fn transform_motion_px(node: &ultrafast_graph::Node, fmt: &ultrafast_graph::Format, l0: f64, l1: f64) -> f64 {
    let [a0, a1] = [l0, l1].map(|t| ops::transform_affine(node, fmt, t));
    affine_motion_px(fmt, &a0, &a1)
}

/// How far (frame px) any point of the frame goes from under `a0` to under
/// `a1`, at most.
fn affine_motion_px(fmt: &ultrafast_graph::Format, a0: &ops::Affine, a1: &ops::Affine) -> f64 {
    let Some(back) = a0.inverse() else {
        return f64::INFINITY;
    };
    let m = a1.mul(back);
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .iter()
        .map(|&(x, y)| {
            let (u, v) = m.apply(x, y);
            (u - x).hypot(v - y)
        })
        .fold(0.0, f64::max)
}

/// How far a blur spreads what it blurs: its two passes, each a direction
/// (a unit vector in the frame) and a deviation (frame px) along it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Spread([(f64, [f64; 2]); 2]);

impl Spread {
    pub(crate) fn even(sigma: f64) -> Self {
        Self([(sigma, [1.0, 0.0]), (sigma, [0.0, 1.0])])
    }

    /// Of the blur `pn` with this `radius`, as the transforms it was pushed
    /// through scale, turn and stretch it: a round spot becomes an ellipse,
    /// which blurs along the moved axes add up to. A path's soft edge is
    /// sized by the path's own scale and turn first (`texture::OWN`).
    pub(crate) fn of(pn: &plan::PlanNode, doc: &Document, at: At, radius: f64) -> Self {
        let mut m = doc
            .nodes
            .get(&pn.id)
            .and_then(|n| texture::own(n, local_time(pn, at).0))
            .unwrap_or(ops::Affine::IDENTITY);
        for (id, chain) in &pn.under {
            if let (Some(node), Some(lt)) = (
                doc.nodes.get(id),
                ultrafast_graph::resolve_chain_at(chain, at.t, at.frame),
            ) {
                m = ops::transform_affine(node, &doc.format, lt).mul(m);
            }
        }
        let [a, b, c, d, ..] = m.0;
        let (x, y) = (a.hypot(b), c.hypot(d));
        // Turned and scaled the same both ways, a round spot stays round.
        if (x - y).abs() <= 1e-6 * x.max(y) && (a * c + b * d).abs() <= 1e-6 * x * y {
            return Self::even(radius * x);
        }
        let along = |u: f64, v: f64, len: f64, axis: [f64; 2]| {
            let dir = if len > 1e-9 { [u / len, v / len] } else { axis };
            (radius * len, dir)
        };
        Self([along(a, b, x, [1.0, 0.0]), along(c, d, y, [0.0, 1.0])])
    }

    /// The most it spreads anything, frame px.
    pub(crate) fn reach(&self) -> f64 {
        (3.0 * self.0[0].0.max(self.0[1].0)).ceil() + 2.0
    }

    /// Where what is in `r` spreads to.
    fn grow(&self, r: ops::Rect) -> ops::Rect {
        let p = self.reach();
        [r[0] - p, r[1] - p, r[2] + p, r[3] + p]
    }
}

/// The absorbed transforms of a raster chain as one affine at time `t`. A
/// timed transform outside its window passes its source through, so it adds
/// nothing.
pub(crate) fn absorbed(plan: &Plan, doc: &Document, transforms: &[usize], t: impl Into<At>) -> ops::Affine {
    let t = t.into();
    transforms.iter().fold(ops::Affine::IDENTITY, |acc, &ti| {
        let tn = &plan.nodes[ti];
        match local_time(tn, t) {
            (lt, true) => ops::transform_affine(&doc.nodes[&tn.id], &doc.format, lt).mul(acc),
            (_, false) => acc,
        }
    })
}

/// Per plan node, where its output is fully opaque at `t` ([`ops::opaque`],
/// in its own space): an inactive node shows its passthrough input, or
/// nothing.
pub(crate) fn opaque_rects(plan: &Plan, doc: &Document, t: f64) -> Vec<ops::Rect> {
    let mut out = vec![ops::EMPTY; plan.nodes.len()];
    for (i, pn) in plan.nodes.iter().enumerate() {
        let ins: Vec<ops::Rect> = pn.inputs.iter().map(|&c| out[c]).collect();
        out[i] = match (local_time(pn, t), doc.nodes.get(&pn.id)) {
            ((lt, true), Some(node)) => ops::opaque(pn.def, node, &doc.format, lt, &ins),
            ((_, true), None) => ops::EMPTY,
            ((_, false), _) => ops::passthrough(pn.def, ins.len())
                .map(|k| ins[k])
                .unwrap_or(ops::EMPTY),
        };
    }
    out
}

/// The instant something is drawn at: params are read at `t`, and windows
/// (`timing.in` and `out`) at `frame`, the frame's own time. The two differ
/// only in a motion-blur sample. A cut falls on a frame, not inside one: a
/// layer is on screen for the whole shutter or not at all.
#[derive(Clone, Copy)]
pub(crate) struct At {
    t: f64,
    frame: f64,
}

impl From<f64> for At {
    fn from(t: f64) -> Self {
        Self { t, frame: t }
    }
}

/// Local time of a node at composition time `t`, and whether it is active
/// (inside every visibility window of its timing chain).
fn local_time(n: &plan::PlanNode, at: impl Into<At>) -> (f64, bool) {
    let At { t, frame } = at.into();
    match ultrafast_graph::resolve_chain_at(&n.chain, t, frame) {
        Some(lt) => (lt, true),
        None => (t, false),
    }
}

fn pn_has(node: &ultrafast_graph::Node, param: &str) -> bool {
    node.params.contains_key(param)
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// For [`subtree_bounds`] where a glow counts as without an end.
pub(crate) fn endless(_: usize) -> Option<ops::Rect> {
    None
}

/// Whether a composite (its params as packed) adds its layer to what is below
/// as it is: where there is nothing of it, that stays the same to the last bit.
fn linear(composite: &plan::PlanNode, params: &[f32]) -> bool {
    params[composite.def.params - 1] == 0.0
}

/// Bounds of node `ni`'s output as seen inside group `g` (for guards).
/// Nodes outside the group are textures: `of` says where the one it reads as
/// its `i`-th shows anything. `glows`: where a node that is a glow does
/// ([`ops::shown`]).
#[allow(clippy::too_many_arguments)]
fn subtree_bounds(
    plan: &Plan,
    g: &plan::Group,
    ni: usize,
    doc: &Document,
    t: At,
    res_info: &HashMap<&str, ResourceInfo>,
    of: &dyn Fn(usize) -> ops::Rect,
    glows: &dyn Fn(usize) -> Option<ops::Rect>,
) -> ops::Rect {
    if !plan.in_group(plan.group_of[g.root], ni) {
        let gs = plan.group_of[ni];
        let read = g.textures.iter().position(|ts| *ts == TexSource::Group(gs));
        return read.map_or(ops::UNBOUNDED, of);
    }
    let pn = &plan.nodes[ni];
    let (lt, on) = local_time(pn, t);
    let mut buf = [ops::EMPTY; 8];
    let heap: Vec<ops::Rect>;
    let ins: &[ops::Rect] = if pn.inputs.len() <= buf.len() {
        for (k, &c) in pn.inputs.iter().enumerate() {
            buf[k] = subtree_bounds(plan, g, c, doc, t, res_info, of, glows);
        }
        &buf[..pn.inputs.len()]
    } else {
        heap = pn
            .inputs
            .iter()
            .map(|&c| subtree_bounds(plan, g, c, doc, t, res_info, of, glows))
            .collect();
        &heap
    };
    if !on {
        return ops::passthrough(pn.def, ins.len())
            .map(|i| ins[i])
            .unwrap_or(ops::EMPTY);
    }
    if let Some(shown) = glows(ni) {
        return shown;
    }
    let info = if ops::uses_resource(pn.def) {
        res_info.get(pn.variant.as_str()).copied()
    } else {
        None
    };
    ops::bounds(pn.def, &doc.nodes[&pn.id], &doc.format, lt, ins, info)
}

/// The earlier group whose output equals fused group `g`'s at `t`, when
/// all `g` would do is pass it through: inactive layers and effects pass
/// their source, a composite over an empty foreground its background.
#[allow(clippy::too_many_arguments)]
fn passthrough_group(
    plan: &Plan,
    g: &plan::Group,
    ni: usize,
    doc: &Document,
    t: At,
    inputs: &[Placed],
    res_info: &HashMap<&str, ResourceInfo>,
    content: &[ops::Rect],
) -> Option<usize> {
    if !plan.in_group(plan.group_of[g.root], ni) {
        let gs = plan.group_of[ni];
        return g.textures.contains(&TexSource::Group(gs)).then_some(gs);
    }
    let pn = &plan.nodes[ni];
    if !local_time(pn, t).1 {
        let i = ops::passthrough(pn.def, pn.inputs.len())?;
        return passthrough_group(plan, g, pn.inputs[i], doc, t, inputs, res_info, content);
    }
    if pn.def.name == "over" && pn.inputs.len() == 2 {
        let holds = |i: usize| holds(g, i, inputs, content);
        let fg = subtree_bounds(plan, g, pn.inputs[0], doc, t, res_info, &holds, &endless);
        if fg[0] >= fg[2] || fg[1] >= fg[3] {
            return passthrough_group(plan, g, pn.inputs[1], doc, t, inputs, res_info, content);
        }
    }
    None
}

/// Where the texture that group `g` reads as its `i`-th shows anything.
fn holds(g: &plan::Group, i: usize, inputs: &[Placed], content: &[ops::Rect]) -> ops::Rect {
    match g.textures[i] {
        TexSource::Group(s) => intersect(extent(&inputs[i]), content[s]),
        _ => extent(&inputs[i]),
    }
}

/// Frame extent of a placed texture.
fn extent(p: &Placed) -> ops::Rect {
    let d = p.tex.desc();
    let (x, y, s) = (p.origin[0] as f64, p.origin[1] as f64, p.scale as f64);
    [x, y, x + d.width as f64 * s, y + d.height as f64 * s]
}

fn intersect(a: ops::Rect, b: ops::Rect) -> ops::Rect {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

/// The texels two rects of texels share.
fn meet(a: [i64; 4], b: [i64; 4]) -> [i64; 4] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What grows needs textures of other sizes as it goes, and none of them again:
    /// they don't stay (a gigabyte of them did, for every worker of an export).
    /// Those it goes on to use do, and no other is made for them.
    #[test]
    fn a_pool_lets_go_of_sizes_nothing_asks_for() {
        let mut r = Renderer::new(Device::new().unwrap()).unwrap();
        let of = |width: u32| TextureDesc {
            width,
            height: 64,
            format: PixelFormat::Rgba16Float,
            cpu_readable: false,
        };
        let mut frame = |sizes: &[u32]| {
            r.pool.in_frame = true;
            let all: Vec<Texture> = (sizes.iter())
                .map(|w| r.pool.lease(&r.device, of(*w)).unwrap())
                .collect();
            all.into_iter().for_each(|t| r.pool.give_back(t));
            r.pool.trim();
            (r.pool.free_bytes, r.device.stats().textures_created)
        };
        let bytes = |sizes: &[u32]| sizes.iter().map(|w| tex_bytes(of(*w))).sum::<u64>();
        for k in 0..100 {
            let (held, _) = frame(&[32, 32, 100 + k]);
            assert!(held < bytes(&[32, 32]) + 10 * bytes(&[200]), "{held} bytes");
        }
        let (_, made) = frame(&[32, 32]);
        for _ in 0..9 {
            frame(&[32, 32]);
        }
        assert_eq!(frame(&[32, 32]), (bytes(&[32, 32]), made));
    }

    #[test]
    fn a_reveal_keyed_short_of_its_text_is_flagged() {
        let text = |reveal: &str| -> ultrafast_graph::Node {
            serde_json::from_str(&format!(r#"{{"op":"text","params":{{"text":"x","reveal":{reveal}}}}}"#)).unwrap()
        };
        // The title template's subtitle: 24 glyphs typed in.
        let typed = text(r#"{"keys":[{"t":1,"v":0},{"t":2,"v":24}]}"#);
        assert_eq!(reveal_falls_short(&typed, 24), None);
        assert_eq!(reveal_falls_short(&typed, 20), None);
        let m = reveal_falls_short(&typed, 31).unwrap();
        assert!(
            m.starts_with("text: ") && m.contains("the last 7 of its 31 glyphs never show") && m.ends_with("up to 31"),
            "{m}"
        );
        // A soft reveal needs its softness past the last glyph: type.json's
        // 33 glyphs at softness 4 stopped at 34, leaving "PU" faded and low.
        let soft = text(r#"{"keys":[{"t":0,"v":0},{"t":2,"v":34}]},"reveal_softness":4"#);
        let m = reveal_falls_short(&soft, 33).unwrap();
        assert!(
            m.contains("the last 2 of its 33 glyphs") && m.ends_with("up to 36"),
            "{m}"
        );
        assert_eq!(
            Diagnostic {
                node: "sub".into(),
                message: m
            }
            .severity(),
            "warning"
        );
        // A fixed reveal shows part of the text on purpose.
        assert_eq!(reveal_falls_short(&text("5"), 31), None);
    }
}
