//! Draws stacks ([`crate::stack`]).
//!
//! What stays on the CPU is what a document says: which layers show at the
//! frame, where their transforms put them at each sample of the blur, their
//! colors. That goes to the GPU as one list; moving outlines, cutting them
//! into tiles, coverage and compositing happen there
//! (`shaders/stack*.slang`).
//!
//! Outlines are cut into lines in their own space, and kept on the GPU: one
//! without curves once, one with curves fine enough for the size it is drawn
//! at, in small steps ([`level`]) between which nothing shows. So a shape that
//! moves or turns, or zooms a little, is the same lines under another matrix,
//! and its picture does not depend on which frames were drawn before.

use super::*;
use crate::ops::Affine;
use crate::stack::{Step, Tree};
use kurbo::BezPath;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use ultrafast_graph::{Format, Node};

/// Side of a tile, texels.
const TILE: i64 = 16;
/// Lines one threadgroup of `stack_lines` takes.
const BLOCK: usize = 64;
/// Words of the frame data's header, an item, a scope and a block
/// (stack.slang).
const HEADER: usize = 16;
const ITEM: usize = 12;
const SCOPE: usize = 8;
const BLOCK_WORDS: usize = 5;
/// A buffer of so many bytes gets a quarter of them to spare, smaller ones as
/// much again.
const LARGE: usize = 64 << 20;

/// GPU bytes one run may use for entries, pieces and marks: what needs more
/// is drawn in bands. With little memory free it makes do with less, down to
/// the second.
const SCRATCH: u64 = 768 << 20;
const LEAST_SCRATCH: u64 = 48 << 20;
/// Lines the GPU first has room for.
const HEAP_LINES: usize = 1 << 20;
/// Cuts of a changing outline kept from frame to frame.
const CUTS: usize = 96;

// Flags of an item, kinds of scopes (stack.slang, stack_tiles.slang).
const EVEN_ODD: u32 = 1;
const PICTURE: u32 = 2;
const HELD: u32 = 4;
const FILL: u32 = 8;
const FADE: u32 = 0;
const MASK: u32 = 1;
const MATTE: u32 = 2;
const SOURCE: u32 = 3;
const INVERTED: u32 = 256;
/// A block's lines are in the frame's data.
const IN_FRAME: u32 = 1 << 31;

const PUT: &str = concat!(
    include_str!("../shaders/stack.slang"),
    include_str!("../shaders/stack_put.slang")
);
const LINES: &str = concat!(
    include_str!("../shaders/stack.slang"),
    include_str!("../shaders/stack_lines.slang")
);
const ROWS: &str = concat!(
    include_str!("../shaders/stack.slang"),
    include_str!("../shaders/stack_rows.slang")
);
const TILES: &str = concat!(
    include_str!("../shaders/stack.slang"),
    include_str!("../shaders/stack_tiles.slang")
);
const SCOPED: &str = concat!(
    "#define SCOPED 1\n",
    include_str!("../shaders/stack.slang"),
    include_str!("../shaders/stack_tiles.slang")
);
const KERNELS: &[(&str, &str)] = &[
    ("stack_put", PUT),
    ("stack_lines", LINES),
    ("stack_rows", ROWS),
    ("stack_tiles", TILES),
    ("stack_tiles_scoped", SCOPED),
];

/// The kernels stacks are drawn with, for compiling ahead.
pub(crate) fn kernels() -> Vec<(String, String)> {
    KERNELS.iter().map(|(k, c)| (k.to_string(), c.to_string())).collect()
}

/// When a stack is drawn.
#[derive(Clone, Copy)]
pub(crate) enum Run<'a> {
    /// Its picture averaged over these instants.
    All(&'a [f64]),
    /// Its picture at one of them, the others to follow.
    One(&'a [f64], usize),
}

// ------------------------------------------------------------------ outlines

/// An outline's lines, ready for the GPU.
#[derive(Debug)]
struct Cut {
    id: u64,
    lines: geom::Lines,
    /// Per block of lines: the sum of their |dx| + |dy|.
    reach: Vec<f32>,
    /// Per block of lines, where they are, if they are kept exactly.
    boxes: Vec<[f64; 4]>,
    /// Per block of lines, their bounds about the middle.
    blocks: Vec<[f32; 4]>,
}

impl Cut {
    fn new(lines: geom::Lines) -> Arc<Cut> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let reach = lines
            .lines
            .chunks(BLOCK)
            .map(|b| b.iter().map(|l| (l[2] - l[0]).abs() + (l[3] - l[1]).abs()).sum())
            .collect();
        let around = |b: &[[kurbo::Point; 2]]| {
            let grown = |r: [f64; 4], p: &kurbo::Point| ops::union(r, [p.x, p.y, p.x, p.y]);
            b.iter().flatten().fold(NOWHERE, grown)
        };
        let boxes = lines.exact.chunks(BLOCK).map(around).collect();
        let bound = |r: [f32; 4], l: &[f32; 4]| {
            [
                r[0].min(l[0]).min(l[2]),
                r[1].min(l[1]).min(l[3]),
                r[2].max(l[0]).max(l[2]),
                r[3].max(l[1]).max(l[3]),
            ]
        };
        let blocks = lines
            .lines
            .chunks(BLOCK)
            .map(|b| b.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], bound))
            .collect();
        Arc::new(Cut {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            lines,
            reach,
            boxes,
            blocks,
        })
    }
}

/// Which lines an outline drawn at `stretch` device texels per unit is cut
/// into: those of the step of sizes it is in. (Pure in the stretch, and
/// nothing to be seen between two steps.)
fn level(stretch: f64) -> i32 {
    geom::size_step(stretch)
}

fn level_scale(level: i32) -> f64 {
    geom::size_of(level)
}

/// The cuts of an outline that never changes, kept from frame to frame: the
/// sizes it was seen at last.
const STILL_CUTS: usize = 4;

/// The lines of all cuts of all stacks kept from frame to frame, at most
/// (sixteen bytes each): beyond them, only what is drawn.
const CUT_LINES: usize = 4 << 20;

/// How far out of the picture (texels) a shape may go to be drawn as it is:
/// beyond, what the GPU's numbers leave out would show. The lines of larger
/// ones are cut off [`MARGIN`] texels outside the picture.
const FAR: f64 = (1u32 << 17) as f64;
const MARGIN: f64 = 64.0;

/// How large (texels, its width and height together) an outline is when its
/// lines are kept exactly for that: whatever goes [`FAR`] out of the picture
/// and is seen in it is that large. (A level stands for sizes within a
/// hundredth of it.)
const EXACT: f64 = FAR * 0.95;

/// No bounds yet.
const NOWHERE: [f64; 4] = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];

/// Where what is in its place already is put.
const HERE: &[Affine] = &[Affine::IDENTITY];

// --------------------------------------------------- what outlasts a frame

/// What is known of a stack's shape for as long as the document stays as it
/// is.
struct KeptShape {
    /// Its chain of transforms, of [`Kept::chains`].
    chain: usize,
    /// Its own placement, when that never changes.
    place: Option<Affine>,
    /// Its color (linear premultiplied, its opacity in it) and fill rule,
    /// when they never change.
    paint: Option<[f32; 5]>,
    /// Its outline never changes.
    still: bool,
    stroked: bool,
    /// Its outline last made: which it is, for which half octave of sizes
    /// (a stroke's, which are as fine as they need to be).
    outline: Option<(u64, i32, Arc<BezPath>)>,
    /// Cuts of its outline: which it is, level.
    cuts: Vec<(u64, i32, Arc<Cut>)>,
}

impl KeptShape {
    /// The lines of all its cuts.
    fn lines(&self) -> usize {
        self.cuts.iter().map(|c| c.2.lines.lines.len()).sum()
    }

    /// Which of its outlines is drawn at a level: a stroke's are as fine as
    /// they need to be, and change only every half octave.
    fn outline_for(&self, level: i32) -> i32 {
        match self.stroked {
            true => geom::strike_step(level),
            false => 0,
        }
    }
}

/// A stack's shapes and transforms.
struct Kept {
    shapes: Vec<KeptShape>,
    /// The lines it was drawn with last.
    lines: usize,
    /// The lines of all their cuts.
    cut_lines: usize,
    /// The frame it was drawn in last.
    drawn: u64,
    /// Those with more cuts than are kept.
    full: Vec<usize>,
    /// One of the plan's transform nodes for each that differs: a camera
    /// pushed down onto thousands of layers is worked out once.
    moves: Vec<usize>,
    /// Per move: several transforms are it.
    shared: Vec<bool>,
    /// Chains of them (indices into `moves`), innermost first.
    chains: Vec<Vec<usize>>,
    /// Per chain: one of them changes with time.
    changing: Vec<bool>,
    /// Per step: the opacity of its node, when that never changes.
    fades: Vec<Option<f32>>,
}

/// A path's color (linear premultiplied) and fill rule.
fn paint_of(pn: &plan::PlanNode, node: &Node, fmt: &Format, t: f64) -> Result<[f32; 5], RenderError> {
    let mut v = Vec::with_capacity(5);
    ops::pack(pn.def, &pn.id, node, fmt, t, None, &mut v)?;
    Ok([v[0], v[1], v[2], v[3], v[4]])
}

impl Kept {
    fn of(plan: &Plan, doc: &Document, tree: &Tree) -> Result<Kept, RenderError> {
        let mut moves: Vec<usize> = Vec::new();
        let mut shared: Vec<bool> = Vec::new();
        let mut named: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut chains: Vec<Vec<usize>> = Vec::new();
        let mut known: HashMap<Vec<usize>, usize> = HashMap::new();
        let mut shapes = Vec::with_capacity(tree.shapes.len());
        let same = |a: usize, b: usize| {
            let (a, b) = (&plan.nodes[a], &plan.nodes[b]);
            a.gated == b.gated && a.chain == b.chain && doc.nodes[&a.id].params == doc.nodes[&b.id].params
        };
        for rc in &tree.shapes {
            let mut chain = Vec::with_capacity(rc.transforms.len());
            for &t in &rc.transforms {
                // Copies of a transform are named after it.
                let id = &plan.nodes[t].id;
                let alike = named.entry(id.split('~').next().unwrap_or(id)).or_default();
                let m = match alike.iter().find(|&&m| same(moves[m], t)) {
                    Some(&m) => {
                        shared[m] = true;
                        m
                    }
                    None => {
                        moves.push(t);
                        shared.push(false);
                        alike.push(moves.len() - 1);
                        moves.len() - 1
                    }
                };
                chain.push(m);
            }
            let c = match known.get(&chain) {
                Some(&c) => c,
                None => {
                    chains.push(chain.clone());
                    known.insert(chain, chains.len() - 1);
                    chains.len() - 1
                }
            };
            let pn = &plan.nodes[rc.node];
            let node = &doc.nodes[&pn.id];
            shapes.push(KeptShape {
                chain: c,
                place: (!geom::placement_changes(node)).then(|| geom::placement_affine(node, 0.0)),
                paint: match ["color", "opacity"].iter().any(|k| animated(node, k)) {
                    true => None,
                    false => Some(paint_of(pn, node, &doc.format, 0.0)?),
                },
                still: !geom::outline_changes(node),
                stroked: node.params.contains_key("stroke"),
                outline: None,
                cuts: Vec::new(),
            });
        }
        let fade = |step: &Step| match step {
            Step::Layer { node, .. } | Step::Fade { node, .. } => {
                let p = doc.nodes[&plan.nodes[*node].id].params.get("opacity");
                match p {
                    None => Some(1.0),
                    Some(p) if p.is_animated() => None,
                    Some(p) => Some(p.eval(0.0).and_then(|v| v.first().copied()).map_or(1.0, |v| v as f32)),
                }
            }
            _ => Some(1.0),
        };
        let changes = |&m: &usize| {
            let node = &doc.nodes[&plan.nodes[moves[m]].id];
            node.params.values().any(|p| p.is_animated())
        };
        let changing = chains.iter().map(|c| c.iter().any(changes)).collect();
        Ok(Kept {
            shapes,
            lines: 0,
            changing,
            cut_lines: 0,
            drawn: 0,
            full: Vec::new(),
            moves,
            shared,
            chains,
            fades: tree.steps.iter().map(fade).collect(),
        })
    }
}

fn animated(node: &Node, param: &str) -> bool {
    node.params.get(param).is_some_and(|p| p.is_animated())
}

/// An outline a frame needs cut.
struct Wanted {
    shape: usize,
    /// Which outline it is (0 for one that never changes).
    key: u64,
    level: i32,
    /// The path's own time.
    time: f64,
}

impl Kept {
    fn cut(&self, shape: usize, key: u64, level: i32) -> Option<&Arc<Cut>> {
        let k = &self.shapes[shape];
        // (One without curves is the same at every level.)
        let made_for =
            |c: &(u64, i32, Arc<Cut>)| c.1 == level || c.2.lines.straight && k.outline_for(c.1) == k.outline_for(level);
        k.cuts.iter().find(|c| c.0 == key && made_for(c)).map(|c| &c.2)
    }

    /// Cuts the outlines that are not cut yet, on several threads when there
    /// are many. `most`: the lines that what it shows may come to. How many
    /// they are.
    fn make(
        &mut self,
        plan: &Plan,
        doc: &Document,
        tree: &Tree,
        shown: &[Shown],
        wanted: Vec<Wanted>,
        most: usize,
    ) -> Result<usize, RenderError> {
        // (Counted only where it matters.)
        let had = match most {
            usize::MAX => 0,
            _ => self.shown_lines(shown),
        };
        let mut seen = std::collections::HashSet::new();
        let wanted: Vec<Wanted> = wanted
            .into_iter()
            .filter(|w| self.cut(w.shape, w.key, w.level).is_none() && seen.insert((w.shape, w.key, w.level)))
            .collect();
        let left = AtomicUsize::new(most.saturating_sub(had));
        let too_many = |shape: usize| crate::raster::too_many(doc, &plan.nodes[tree.shapes[shape].node].id);
        let top = shown.iter().rev().find_map(|s| match s.what {
            What::Shape { index, .. } => Some(index),
            _ => None,
        });
        if let Some(shape) = top.filter(|_| had >= most) {
            return Err(too_many(shape));
        }
        if wanted.is_empty() {
            return Ok(had);
        }
        // (A shape's last outline may be cut again. The others of a frame, one
        // for each moment of its shutter, are not kept for it.)
        let last: HashMap<usize, usize> = wanted.iter().enumerate().map(|(i, w)| (w.shape, i)).collect();
        type Made = Result<(Option<Arc<BezPath>>, Arc<Cut>), RenderError>;
        let shapes = &self.shapes;
        let one = |(i, w): &(usize, &Wanted)| -> Made {
            // (What is told to stop cuts no more.)
            ultrafast_gpu::may_go_on()?;
            // (Of any film, one drawing comes to no more than that.)
            let room = left.load(Ordering::Relaxed).min(geom::MOST_EVER);
            if room == 0 {
                return Err(too_many(w.shape));
            }
            let k = &shapes[w.shape];
            let outline = match &k.outline {
                Some((key, l, o)) if *key == w.key && *l == k.outline_for(w.level) => o.clone(),
                _ => {
                    let pn = &plan.nodes[tree.shapes[w.shape].node];
                    let node = &doc.nodes[&pn.id];
                    geom::most_lines(room);
                    let made = geom::filled_outline(
                        &pn.id,
                        node,
                        &doc.format,
                        w.time,
                        geom::strike_size(geom::strike_step(w.level)),
                    );
                    geom::most_lines(usize::MAX);
                    // (Too many lines before any of them is made: the same
                    // answer.)
                    Arc::new(match made {
                        Err(ultrafast_geom::GeomError::Endless(_)) => return Err(too_many(w.shape)),
                        made => made?,
                    })
                }
            };
            // (Zoomed until its numbers are too large.)
            if w.level > geom::top_step(geom::reach(&outline)) {
                return Err(too_many(w.shape));
            }
            let lines = geom::cut(&outline, level_scale(w.level), room, EXACT);
            if most < usize::MAX {
                left.store(room.saturating_sub(lines.lines.len()), Ordering::Relaxed);
            }
            if lines.lines.len() >= room {
                return Err(too_many(w.shape));
            }
            // (It is cut again only if it has curves.)
            let again = last[&w.shape] == *i && !lines.straight;
            Ok((again.then_some(outline), Cut::new(lines)))
        };
        // (With a limit, one after the other: several at once could each come
        // to all that is left.)
        let threads = match wanted.len() {
            _ if most < usize::MAX => 1,
            0..32 => 1,
            _ => std::thread::available_parallelism().map_or(4, |n| n.get()).min(8),
        };
        let all: Vec<(usize, &Wanted)> = wanted.iter().enumerate().collect();
        let made: Vec<Made> = match threads {
            1 => all.iter().map(one).collect(),
            _ => {
                let part = all.len().div_ceil(threads);
                std::thread::scope(|s| {
                    let parts: Vec<_> = all
                        .chunks(part)
                        .map(|c| s.spawn(|| c.iter().map(one).collect::<Vec<Made>>()))
                        .collect();
                    parts
                        .into_iter()
                        .flat_map(|p| p.join().expect("cutting outlines"))
                        .collect()
                })
            }
        };
        let mut lines = had;
        for (w, m) in wanted.iter().zip(made) {
            let (outline, cut) = m?;
            lines += cut.lines.lines.len();
            let k = &mut self.shapes[w.shape];
            k.outline = outline.map(|o| (w.key, k.outline_for(w.level), o));
            self.cut_lines += cut.lines.lines.len();
            k.cuts.push((w.key, w.level, cut));
            match k.still {
                // (It is cut again for each size it is seen at.)
                true if k.cuts.len() > STILL_CUTS => {
                    self.cut_lines -= k.cuts.remove(0).2.lines.lines.len();
                }
                true => {}
                false if k.cuts.len() == CUTS + 1 => self.full.push(w.shape),
                false => {}
            }
        }
        debug_assert_eq!(self.cut_lines, self.shapes.iter().map(KeptShape::lines).sum::<usize>());
        Ok(lines)
    }

    /// The lines of what is cut already of `shown`.
    fn shown_lines(&self, shown: &[Shown]) -> usize {
        let of = |s: &Shown| match &s.what {
            What::Shape { index, key, level, .. } => self.cut(*index, *key, *level).map_or(0, |c| c.lines.lines.len()),
            _ => 0,
        };
        shown.iter().map(of).sum()
    }

    /// Lets go of the older cuts where there are more than are kept. (Before
    /// a frame asks for its own: it may need more than that, all at once.)
    fn trim(&mut self) {
        for s in std::mem::take(&mut self.full) {
            let cuts = &mut self.shapes[s].cuts;
            let old = cuts.drain(..cuts.len() - CUTS / 2);
            self.cut_lines -= old.map(|c| c.2.lines.lines.len()).sum::<usize>();
        }
    }

    /// Lets go of the cuts that none of `shown` is drawn with.
    fn keep_only(&mut self, shown: &[Shown]) {
        let mut used = std::collections::HashSet::new();
        for s in shown {
            if let What::Shape { index, key, level, .. } = &s.what
                && let Some(c) = self.cut(*index, *key, *level)
            {
                used.insert(c.id);
            }
        }
        self.cut_lines = 0;
        for k in &mut self.shapes {
            k.cuts.retain(|c| used.contains(&c.2.id));
            if k.cuts.is_empty() {
                k.outline = None;
            }
            self.cut_lines += k.lines();
        }
        self.full.clear();
    }
}

// ------------------------------------------------------- what a frame shows

/// A value at every sample, or one for all of them.
#[derive(Clone)]
enum Over {
    One(f32),
    Each(Vec<f32>),
}

impl Over {
    fn is(&self, v: f32) -> bool {
        match self {
            Over::One(x) => *x == v,
            Over::Each(x) => x.iter().all(|x| *x == v),
        }
    }

    fn at(&self, s: usize) -> f32 {
        match self {
            Over::One(x) => *x,
            Over::Each(x) => x[s],
        }
    }

    fn varies(&self) -> bool {
        matches!(self, Over::Each(_))
    }
}

/// A shape or picture that shows.
struct Shown {
    what: What,
    /// Its scope (0: none).
    scope: usize,
    /// How much of it shows, its own color aside.
    fade: Over,
}

enum What {
    Shape {
        index: usize,
        /// Where it is (device texels of the frame), at each sample or at
        /// all of them: of [`Found::at`].
        at: Range<usize>,
        /// Color and fill rule, the same way: of [`Found::paint`].
        paint: Range<usize>,
        /// The one sample it is for.
        only: Option<usize>,
        key: u64,
        level: i32,
    },
    Picture {
        binding: usize,
    },
    /// One color all over, at every sample or one for all.
    Fill {
        color: Vec<[f32; 4]>,
    },
}

/// A fade or a mask over several layers.
struct Scope {
    kind: u32,
    parent: usize,
    fade: Over,
}

/// A stack at the instants it is drawn at.
struct Moment<'a> {
    plan: &'a Plan,
    doc: &'a Document,
    tree: &'a Tree,
    kept: &'a Kept,
    times: &'a [f64],
    /// The frame's own time.
    frame: f64,
    /// Nodes that move during the shutter; None when nothing does.
    moving: Option<&'a [bool]>,
    /// Frame px to device texels.
    device: Affine,
    /// Only the shapes that move are looked for.
    movers: bool,
}

/// What has been found to show so far.
struct Found {
    shown: Vec<Shown>,
    scopes: Vec<Scope>,
    wanted: Vec<Wanted>,
    /// Where shapes are, and their colors.
    at: Vec<Affine>,
    paint: Vec<[f32; 5]>,
    /// Per chain, once asked for: whether it moves, and its map to device
    /// texels at each sample, or at all of them. First where it is judged by
    /// itself, then where what it carries moves.
    chains: Vec<[Option<(bool, Vec<Affine>)>; 2]>,
    /// Per move, once asked for: what it does at the frame's own time, and
    /// at each sample.
    moves: Vec<[Option<Vec<Does>>; 2]>,
    /// A shape's own times (kept for its room).
    local: Vec<f64>,
}

/// What a transform does at an instant (None: nothing, out of its window).
type Does = Option<Affine>;

impl Moment<'_> {
    fn when(&self, s: usize) -> At {
        At {
            t: self.times[s],
            frame: self.frame,
        }
    }

    /// A node's param at every sample.
    fn over(&self, node: usize, name: &str, default: f32) -> Over {
        let pn = &self.plan.nodes[node];
        let Some(p) = self.doc.nodes.get(&pn.id).and_then(|n| n.params.get(name)) else {
            return Over::One(default);
        };
        let at = |t: f64| {
            let v = p.eval(t).and_then(|v| v.first().copied());
            v.map_or(default, |v| v as f32)
        };
        if !p.is_animated() {
            return Over::One(at(0.0));
        }
        let v: Vec<f32> = (0..self.times.len())
            .map(|s| at(local_time(pn, self.when(s)).0))
            .collect();
        match v.iter().all(|x| *x == v[0]) {
            true => Over::One(v[0]),
            false => Over::Each(v),
        }
    }

    /// Whether a node shows at the frame.
    fn on(&self, node: usize) -> bool {
        let pn = &self.plan.nodes[node];
        !pn.gated || local_time(pn, self.frame).1
    }

    fn all(&self) -> Result<Found, RenderError> {
        let mut f = Found {
            shown: Vec::new(),
            scopes: vec![Scope {
                kind: FADE,
                parent: 0,
                fade: Over::One(1.0),
            }],
            wanted: Vec::new(),
            at: Vec::new(),
            paint: Vec::new(),
            chains: vec![[None, None]; self.kept.chains.len()],
            moves: vec![[None, None]; self.kept.moves.len()],
            local: Vec::new(),
        };
        self.steps(&mut f, 0, self.tree.steps.len(), 0)?;
        Ok(f)
    }

    /// The steps from `i` to `end`, in `scope`.
    fn steps(&self, f: &mut Found, mut i: usize, end: usize, scope: usize) -> Result<(), RenderError> {
        while i < end {
            i = match self.tree.steps[i] {
                Step::Shape(_) | Step::Picture(_) | Step::Fill(_) => {
                    self.leaf(f, i, scope, Over::One(1.0))?;
                    i + 1
                }
                Step::Layer { node, end } => {
                    if self.on(node) {
                        self.faded(f, node, i + 1, end, scope)?;
                    }
                    end
                }
                Step::Fade { node, end } => {
                    match self.on(node) {
                        true => self.faded(f, node, i + 1, end, scope)?,
                        false => self.steps(f, i + 1, end, scope)?,
                    }
                    end
                }
                Step::Mask { node, matte, end } => {
                    if !self.on(node) {
                        self.steps(f, i + 1, matte, scope)?;
                    } else {
                        let mode = ops::text(&self.doc.nodes[&self.plan.nodes[node].id], "mode");
                        let inverted = match mode.is_some_and(|m| m.contains("inverted")) {
                            true => INVERTED,
                            false => 0,
                        };
                        let mask = f.scope(MASK | inverted, scope, Over::One(1.0));
                        let source = f.scope(SOURCE, mask, Over::One(1.0));
                        let over = f.scope(MATTE | inverted, mask, Over::One(1.0));
                        // (The matte lies over its source, as it is looked
                        // at first.)
                        self.steps(f, i + 1, matte, source)?;
                        self.steps(f, matte, end, over)?;
                    }
                    end
                }
            };
        }
        Ok(())
    }

    /// The steps from `i` to `end`, faded by `node`'s opacity (the step before
    /// them).
    fn faded(&self, f: &mut Found, node: usize, i: usize, end: usize, scope: usize) -> Result<(), RenderError> {
        let k = match self.kept.fades[i - 1] {
            Some(v) => Over::One(v),
            None => self.over(node, "opacity", 1.0),
        };
        if k.is(0.0) {
            return Ok(());
        }
        if end == i + 1 {
            return self.leaf(f, i, scope, k);
        }
        let inside = match k.is(1.0) {
            true => scope,
            false => f.scope(FADE, scope, k),
        };
        self.steps(f, i, end, inside)
    }

    /// The shape or picture of step `i` alone.
    fn leaf(&self, f: &mut Found, i: usize, scope: usize, fade: Over) -> Result<(), RenderError> {
        match self.tree.steps[i] {
            Step::Picture(binding) => {
                f.shown.push(Shown {
                    what: What::Picture { binding },
                    scope,
                    fade,
                });
                Ok(())
            }
            Step::Fill(node) => {
                // (Nothing of it moves.)
                if self.movers || !self.on(node) {
                    return Ok(());
                }
                let pn = &self.plan.nodes[node];
                let n = &self.doc.nodes[&pn.id];
                let samples = if animated(n, "color") { self.times.len() } else { 1 };
                let mut color = Vec::with_capacity(samples);
                for s in 0..samples {
                    let mut v = Vec::with_capacity(4);
                    let t = local_time(pn, self.when(s)).0;
                    ops::pack(pn.def, &pn.id, n, &self.doc.format, t, None, &mut v)?;
                    color.push([v[0], v[1], v[2], v[3]]);
                }
                f.shown.push(Shown {
                    what: What::Fill { color },
                    scope,
                    fade,
                });
                Ok(())
            }
            Step::Shape(index) => self.shape(f, index, scope, fade),
            _ => self.steps(f, i, i + 1, scope),
        }
    }

    fn shape(&self, f: &mut Found, index: usize, scope: usize, fade: Over) -> Result<(), RenderError> {
        let rc = &self.tree.shapes[index];
        if !self.on(rc.node) {
            return Ok(());
        }
        let kept = &self.kept.shapes[index];
        let pn = &self.plan.nodes[rc.node];
        let Found { moves, local, .. } = f;
        let own = self.moving.is_some_and(|m| m[rc.node]);
        // (A shape that moves is carried along by what is above it at each
        // sample, however little that moves by itself.)
        let each = own && self.kept.changing[kept.chain];
        let chain = f.chains[kept.chain][each as usize].get_or_insert_with(|| self.chain(moves, kept.chain, each));
        let moves = chain.0 || own;
        if self.movers && !moves {
            return Ok(());
        }
        let n = if moves { self.times.len() } else { 1 };
        // (Looked up only for what changes.)
        let fixed = kept.place.is_some() && kept.paint.is_some() && kept.still;
        let node = match fixed {
            true => None,
            false => Some(&self.doc.nodes[&pn.id]),
        };
        // Its own times: at each sample when it moves, else the frame's.
        local.clear();
        match (fixed, moves) {
            (true, _) => {}
            (false, true) => local.extend((0..n).map(|s| local_time(pn, self.when(s)).0)),
            (false, false) => local.push(local_time(pn, self.frame).0),
        }
        let painted = f.paint.len();
        match (kept.paint, node) {
            (Some(p), _) => f.paint.push(p),
            (None, Some(node)) => {
                for &t in local.iter() {
                    f.paint.push(paint_of(pn, node, &self.doc.format, t)?);
                }
            }
            (None, None) => unreachable!("its color changes"),
        }
        if f.paint[painted..].iter().all(|p| p[3] == 0.0) {
            f.paint.truncate(painted);
            return Ok(());
        }
        let placed = f.at.len();
        let outer = |s: usize| chain.1[if chain.0 { s } else { 0 }];
        match (kept.place, node) {
            (Some(p), _) => f.at.extend((0..n).map(|s| outer(s).mul(p))),
            (None, Some(node)) => {
                let own = geom::Placement::of_path(node);
                let own = |t: f64| own.as_ref().map_or(Affine::IDENTITY, |p| p.at(t));
                f.at.extend(local.iter().enumerate().map(|(s, &t)| outer(s).mul(own(t))));
            }
            (None, None) => unreachable!("its placement changes"),
        }
        // Which outline it is at each of them.
        let keys: Vec<u64> = match (kept.still, node) {
            (false, Some(n)) => local.iter().map(|&t| geom::outline_key(n, t)).collect(),
            _ => Vec::new(),
        };
        let most = f.at[placed..].iter().map(|m| m.stretch().0).fold(0.0, f64::max);
        if most == f64::INFINITY {
            return Err(crate::raster::too_many(self.doc, &pn.id));
        }
        if !(most > 1e-9 && most.is_finite()) {
            f.at.truncate(placed);
            f.paint.truncate(painted);
            return Ok(());
        }
        let level = level(most);
        let (at, paint) = (placed..f.at.len(), painted..f.paint.len());
        let mut push = |only: Option<usize>, key: u64, time: f64| {
            if self.kept.cut(index, key, level).is_none() {
                f.wanted.push(Wanted {
                    shape: index,
                    key,
                    level,
                    time,
                });
            }
            f.shown.push(Shown {
                what: What::Shape {
                    index,
                    at: at.clone(),
                    paint: paint.clone(),
                    only,
                    key,
                    level,
                },
                scope,
                fade: fade.clone(),
            });
        };
        if keys.iter().all(|k| *k == keys[0]) {
            push(
                None,
                keys.first().copied().unwrap_or(0),
                local.first().copied().unwrap_or(0.0),
            );
        } else {
            for (s, &key) in keys.iter().enumerate() {
                push(Some(s), key, local[s]);
            }
        }
        Ok(())
    }

    /// Whether chain `c` moves (it does for what moves by itself: `each`), and
    /// its map to device texels: at each sample, or for all.
    fn chain(&self, moves: &mut [[Option<Vec<Does>>; 2]], c: usize, each: bool) -> (bool, Vec<Affine>) {
        let chain = &self.kept.chains[c];
        let judged = |m: &[bool]| chain.iter().any(|&k| m[self.kept.moves[k]]);
        let moving = each || self.moving.is_some_and(judged);
        for &k in chain {
            moves[k][moving as usize].get_or_insert_with(|| self.does(k, moving));
        }
        let of = |s: usize| {
            let inner = chain.iter().fold(Affine::IDENTITY, |acc, &k| {
                match moves[k][moving as usize].as_ref().expect("worked out")[s] {
                    Some(m) => m.mul(acc),
                    None => acc,
                }
            });
            self.device.mul(inner)
        };
        (moving, (0..if moving { self.times.len() } else { 1 }).map(of).collect())
    }

    /// What move `k` does: at each sample, or at the frame's own time.
    fn does(&self, k: usize, each: bool) -> Vec<Does> {
        let pn = &self.plan.nodes[self.kept.moves[k]];
        let m = ops::Transform::of(&self.doc.nodes[&pn.id], &self.doc.format);
        let of = |at: At| match local_time(pn, at) {
            (lt, true) => Some(m.at(lt)),
            (_, false) => None,
        };
        match each {
            true => (0..self.times.len()).map(|s| of(self.when(s))).collect(),
            false => vec![of(self.frame.into())],
        }
    }
}

impl Found {
    fn scope(&mut self, kind: u32, parent: usize, fade: Over) -> usize {
        self.scopes.push(Scope { kind, parent, fade });
        self.scopes.len() - 1
    }
}

// --------------------------------------------------------------- on the GPU

/// Lines on the GPU, by the cut they are.
struct Heap {
    buf: Buffer,
    room: usize,
    used: usize,
    at: HashMap<u64, usize>,
}

/// A run of rows of tiles drawn at once.
#[derive(Clone, Copy, Default)]
struct Band {
    /// Where its data starts (bytes).
    at: usize,
    first_row: usize,
    tile_rows: usize,
    /// Blocks of lines that move, and that hold still (after them).
    moving: usize,
    held: usize,
    rows: usize,
    /// Bytes.
    entries: u64,
    pieces: u64,
    marks: u64,
}

/// One frame's data for a stack, on the GPU.
#[derive(Clone)]
struct Ready {
    data: Buffer,
    bands: Vec<Band>,
    bounds: ops::Rect,
    scoped: bool,
}

/// Whether other transforms of a stack are the same as one.
#[derive(Clone, Copy, Default, PartialEq)]
enum Twin {
    #[default]
    None,
    /// It stands for them.
    First,
    /// One of them stands for it.
    Copy,
}

#[derive(Default)]
pub(crate) struct Stacks {
    /// Whether plans hold stacks.
    pub wanted: bool,
    /// Bytes one pass may use ([`SCRATCH`]).
    pub scratch: u64,
    /// The document [`Stacks::kept`] is of, as the plan it was made for.
    seen: Option<(u64, u64, u64)>,
    kept: HashMap<usize, Kept>,
    /// Per plan node: the transforms on other shapes that are the same.
    twins: Vec<Twin>,
    heap: Option<Heap>,
    entries: Option<Buffer>,
    pieces: Option<Buffer>,
    marks: Option<Buffer>,
    /// The frames' data, how much of it is this frame's, which frame that is.
    data: Option<(Buffer, usize, u64)>,
    /// Data of stacks drawn sample by sample, and which frame it is of.
    ready: (u64, HashMap<usize, Ready>),
}

impl Stacks {
    pub fn new() -> Self {
        Stacks {
            wanted: crate::stack::wanted(),
            scratch: SCRATCH,
            ..Default::default()
        }
    }

    /// Lets go of what is on the GPU.
    pub fn release(&mut self) {
        self.heap = None;
        self.entries = None;
        self.pieces = None;
        self.marks = None;
        self.data = None;
        self.ready = Default::default();
    }

    /// Forgets the document.
    pub fn forget(&mut self) {
        self.seen = None;
        self.kept.clear();
        self.twins.clear();
        self.ready = Default::default();
    }

    /// Whether plan node `i`, of a stack, is looked at for motion. `shown`:
    /// what it is on shows. (A shape that is hidden now may be the one whose
    /// transform stands for the others'.)
    pub fn looked_at(&self, i: usize, shown: bool) -> bool {
        match self.twins.get(i).copied().unwrap_or_default() {
            Twin::None => shown,
            Twin::First => true,
            Twin::Copy => false,
        }
    }

    /// The lines that stacks were drawn with last.
    pub fn lines(&self) -> usize {
        self.kept.values().map(|k| k.lines).sum()
    }

    /// GPU bytes held between frames.
    pub fn bytes(&self) -> u64 {
        self.working()
            + self.heap.as_ref().map_or(0, |h| h.buf.len() as u64)
            + self.data.as_ref().map_or(0, |d| d.0.len() as u64)
    }

    /// Those that each run uses anew.
    fn working(&self) -> u64 {
        let of = |b: &Option<Buffer>| b.as_ref().map_or(0, |b| b.len() as u64);
        of(&self.entries) + of(&self.pieces) + of(&self.marks)
    }
}

/// `buf` with room for `bytes`.
fn room(device: &Device, buf: &mut Option<Buffer>, bytes: u64) -> Result<Buffer, GpuError> {
    let bytes = bytes.max(256) as usize;
    if buf.as_ref().is_none_or(|b| b.len() < bytes) {
        // (The old one goes first: both at once may not fit.)
        *buf = None;
        // With some to spare, in no more than a kernel can read.
        let spare = (bytes + bytes / 4).next_multiple_of(1 << 16);
        let size = spare.min(device.max_buffer() as usize).max(bytes);
        *buf = Some(device.create_private_buffer(size)?);
    }
    Ok(buf.clone().expect("made"))
}

impl Renderer {
    /// Makes sure what is kept of every stack `shown` now is of this document.
    pub(crate) fn keep_stacks(&mut self, plan: &Plan, doc: &Document, shown: &[bool]) -> Result<(), RenderError> {
        let seen = Some((doc.instance, doc.revision, plan.signature));
        if self.stacks.seen != seen {
            self.stacks.forget();
            self.stacks.seen = seen;
        }
        for (gi, g) in plan.groups.iter().enumerate() {
            let Some(tree) = g.stack.as_ref().filter(|_| shown[gi]) else {
                continue;
            };
            if self.stacks.kept.contains_key(&gi) {
                continue;
            }
            let kept = Kept::of(plan, doc, tree)?;
            let moves = kept.moves.iter().copied();
            let first: HashMap<usize, bool> = moves.zip(kept.shared.iter().copied()).collect();
            self.stacks.twins.resize(plan.nodes.len(), Twin::None);
            for &t in tree.shapes.iter().flat_map(|s| &s.transforms) {
                self.stacks.twins[t] = match first.get(&t) {
                    None => Twin::Copy,
                    Some(true) => Twin::First,
                    Some(false) => Twin::None,
                };
            }
            self.stacks.kept.insert(gi, kept);
        }
        Ok(())
    }

    /// How many lines stack `gi` may be drawn with: what a film with packs has
    /// left beside its layers and its other stacks.
    fn lines_for(&self, doc: &Document, gi: usize) -> usize {
        if !doc.holds_packs() {
            return usize::MAX;
        }
        // (Its own is taken out while it is worked out.)
        debug_assert!(!self.stacks.kept.contains_key(&gi));
        crate::raster::MOST_LINES.saturating_sub(self.lines + self.stacks.lines())
    }

    /// How far (device texels) the fastest shape of the stacks `shown` now
    /// travels between the instants `at`: the shutter's start, middle and
    /// end. Measured on the corners of its outline, as far as the frame
    /// shows it.
    pub(crate) fn stacks_motion(
        &mut self,
        plan: &Plan,
        doc: &Document,
        moving: &[bool],
        shown: &[bool],
        at: [f64; 3],
    ) -> Result<f64, RenderError> {
        self.keep_stacks(plan, doc, shown)?;
        let (w, h) = (self.view.w as f64, self.view.h as f64);
        let d = 1.0 / self.view.px as f64;
        let mut most = 0.0f64;
        for (gi, g) in plan.groups.iter().enumerate() {
            let Some(tree) = g.stack.clone().filter(|_| shown[gi]) else {
                continue;
            };
            let mut kept = self.stacks.kept.remove(&gi).expect("kept");
            kept.trim();
            let found = Moment {
                plan,
                doc,
                tree: &tree,
                kept: &kept,
                times: &at,
                frame: self.frame_t,
                moving: Some(moving),
                device: Affine::scale(d, d),
                movers: true,
            }
            .all()?;
            let room = self.lines_for(doc, gi);
            kept.make(plan, doc, &tree, &found.shown, found.wanted, room)?;
            for s in &found.shown {
                let What::Shape {
                    index,
                    at,
                    only,
                    key,
                    level,
                    ..
                } = &s.what
                else {
                    continue;
                };
                // (The outline it has at the frame's own time.)
                if only.is_some_and(|o| o != 1) {
                    continue;
                }
                let (Some(cut), [a, m, z]) = (kept.cut(*index, *key, *level), &found.at[at.clone()]) else {
                    continue;
                };
                // How far the corners of box `b` go, where the frame shows it.
                let far = |b: [f64; 4]| {
                    let b = [b[0].max(0.0), b[1].max(0.0), b[2].min(w), b[3].min(h)];
                    if !(b[0] < b[2] && b[1] < b[3]) {
                        return 0.0;
                    }
                    let mut far = 0.0f64;
                    // (At zero scale it is nowhere: its growth shows in the
                    // other pairs.)
                    for (from, to) in [(a, z), (a, m), (m, z)] {
                        let Some(back) = from.inverse() else { continue };
                        let moved = to.mul(back);
                        for (x, y) in [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])] {
                            let (u, v) = moved.apply(x, y);
                            far = far.max((u - x).hypot(v - y));
                        }
                    }
                    far
                };
                // (Nothing in the larger box goes farther than its corners.)
                if far(bounds_of(cut, m)) > most {
                    most = most.max(far(tight(cut, m)));
                }
            }
            self.stacks.kept.insert(gi, kept);
        }
        Ok(most)
    }

    /// Draws stack `gi` into `out`, which shows `region` (the frame when it
    /// has none). Returns where it drew anything (frame px).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_stack(
        &mut self,
        plan: &Plan,
        gi: usize,
        inputs: &[Placed],
        content: &[ops::Rect],
        region: Option<Region>,
        doc: &Document,
        run: Run,
        out: &Texture,
        list: &mut CommandList,
    ) -> Result<ops::Rect, RenderError> {
        let (origin, size) = match region {
            Some(r) => ([r.x, r.y], [r.w, r.h]),
            None => ([0, 0], [self.view.w, self.view.h]),
        };
        let (sample, samples) = match run {
            Run::All(t) => (0, t.len()),
            Run::One(_, s) => (s, 1),
        };
        let reuse = match run {
            Run::One(..) if self.stacks.ready.0 == self.frame_no => self.stacks.ready.1.get(&gi).cloned(),
            _ => None,
        };
        let ready = match reuse {
            Some(r) => r,
            None => {
                let r = self.stack_data(plan, gi, inputs, content, origin, size, doc, run, list)?;
                if let Run::One(..) = run {
                    if self.stacks.ready.0 != self.frame_no {
                        self.stacks.ready = (self.frame_no, HashMap::new());
                    }
                    self.stacks.ready.1.insert(gi, r.clone());
                }
                r
            }
        };
        let tool = |r: &Self, name: &str| {
            let code = KERNELS.iter().find(|k| k.0 == name).expect("kernel").1;
            r.kernels.tool(name, code).map_err(RenderError::Setup)
        };
        let (lines, rows) = (tool(self, "stack_lines")?, tool(self, "stack_rows")?);
        let tiles = tool(
            self,
            if ready.scoped {
                "stack_tiles_scoped"
            } else {
                "stack_tiles"
            },
        )?;
        let mut hdr = header(doc, self.frame_t, self.view).to_vec();
        hdr.extend([sample as f32, samples as f32]);
        let heap = self.stacks.heap.as_ref().map(|h| h.buf.clone());
        // (Nothing a kernel reads may be larger than the GPU lets it read: what
        // is past that would be lost, not drawn. What blurs is then drawn a
        // blur step at a time, which needs less: see `motion_blur_phases`. A
        // driver on the CPU says 128 MB, but reads up to what it gives one
        // allocation, 2 GB: past that, pictures came out wrong.)
        let most = match self.device.is_cpu() {
            true => self.device.max_buffer().max((1 << 31) - 1),
            false => self.device.max_buffer(),
        };
        let needs = ready
            .bands
            .iter()
            .map(|b| b.entries.max(b.pieces).max(b.marks))
            .max()
            .unwrap_or(0);
        let needs = needs
            .max(heap.as_ref().map_or(0, |h| h.len() as u64))
            .max(ready.data.len() as u64);
        if needs > most {
            let tree = plan.groups[gi].stack.as_ref().expect("a stack");
            let first = tree
                .shapes
                .first()
                .map_or(String::new(), |s| plan.nodes[s.node].id.clone());
            return Err(RenderError::TooMuchAtOnce(first, needs.div_ceil(1 << 20), most >> 20));
        }
        let mut tex: Vec<&Texture> = inputs.iter().map(|p| &p.tex).collect();
        tex.resize(plan::MAX_TEXTURES, &self.placeholder);
        for band in &ready.bands {
            let entries = room(&self.device, &mut self.stacks.entries, band.entries)?;
            let pieces = room(&self.device, &mut self.stacks.pieces, band.pieces)?;
            let marks = room(&self.device, &mut self.stacks.marks, band.marks)?;
            list.clear_buffer_range(&entries, 0, band.entries as usize);
            list.clear_buffer_range(&marks, 0, band.marks as usize);
            let heap = heap.as_ref().unwrap_or(&ready.data);
            let buffers = [
                BufferBinding::Buffer(&entries),
                BufferBinding::Buffer(heap),
                BufferBinding::Buffer(&pieces),
                BufferBinding::Buffer(&marks),
                BufferBinding::From(&ready.data, band.at),
            ];
            let bind = |grid: (u32, u32), group: (u32, u32)| Bindings {
                buffers: &buffers,
                grid: Some(grid),
                threadgroup: Some(group),
            };
            for (first, blocks, n) in [(0, band.moving, samples), (band.moving, band.held, 1)] {
                // (A dispatch takes at most 65535 threadgroups across.)
                for at in (0..blocks).step_by(60_000) {
                    let count = (blocks - at).min(60_000);
                    let mut p = hdr.clone();
                    p.push((first + at) as f32);
                    let grid = ((count * BLOCK) as u32, n as u32);
                    list.dispatch_ex(&lines, &self.placeholder, &[], &p, bind(grid, (BLOCK as u32, 1)));
                }
            }
            if band.rows > 0 {
                list.dispatch_ex(
                    &rows,
                    &self.placeholder,
                    &[],
                    &hdr,
                    bind((band.rows as u32, 1), (64, 1)),
                );
            }
            let mut p = hdr.clone();
            p.push((band.first_row as i64 * TILE) as f32);
            p.extend(origin.map(|v| v as f32));
            p.resize(16, 0.0);
            for k in 0..plan::MAX_TEXTURES {
                match inputs.get(k) {
                    Some(i) => p.extend([i.origin[0], i.origin[1], i.scale]),
                    None => p.extend([0.0, 0.0, self.view.px]),
                }
            }
            let height = (size[1] as i64 - band.first_row as i64 * TILE).min(band.tile_rows as i64 * TILE);
            let grid = (size[0], height.max(1) as u32);
            list.dispatch_ex(&tiles, out, &tex, &p, bind(grid, (TILE as u32, TILE as u32)));
        }
        Ok(ready.bounds)
    }

    /// Works out what stack `gi` shows and puts it on the GPU.
    #[allow(clippy::too_many_arguments)]
    fn stack_data(
        &mut self,
        plan: &Plan,
        gi: usize,
        inputs: &[Placed],
        content: &[ops::Rect],
        origin: [i64; 2],
        size: [u32; 2],
        doc: &Document,
        run: Run,
        list: &mut CommandList,
    ) -> Result<Ready, RenderError> {
        let g = &plan.groups[gi];
        let tree = g.stack.clone().expect("a stack");
        let only: Vec<bool> = (0..plan.groups.len()).map(|k| k == gi).collect();
        self.keep_stacks(plan, doc, &only)?;
        let mut kept = self.stacks.kept.remove(&gi).expect("kept");
        kept.trim();
        let moving = self.mb_frame.as_ref().map(|f| f.moving.clone());
        let d = 1.0 / self.view.px as f64;
        let (times, samples) = match run {
            Run::All(t) => (t, t.len()),
            Run::One(t, _) => (t, 1),
        };
        let found = Moment {
            plan,
            doc,
            tree: &tree,
            kept: &kept,
            times,
            frame: self.frame_t,
            moving: moving.as_deref().map(|m| &m[..]),
            device: Affine::scale(d, d),
            movers: false,
        }
        .all()?;
        let Found {
            shown,
            scopes,
            wanted,
            at,
            paint,
            ..
        } = found;
        // (What is kept is for all stacks together. A film with packs keeps
        // only what it draws.)
        let room = self.lines_for(doc, gi);
        let others: usize = self.stacks.kept.values().map(|k| k.cut_lines).sum();
        if others + kept.cut_lines > CUT_LINES || room < usize::MAX {
            kept.keep_only(&shown);
            let gone = |k: &&mut Kept| k.drawn + 1 < self.frame_no;
            for k in self.stacks.kept.values_mut().filter(gone) {
                k.keep_only(&[]);
                k.lines = 0;
            }
        }
        kept.drawn = self.frame_no;
        kept.lines = kept.make(plan, doc, &tree, &shown, wanted, room)?;
        let frame = Frame {
            kept: &kept,
            shown: &shown,
            scopes: &scopes,
            at: &at,
            paint: &paint,
            samples,
            all: times.len(),
            origin,
            size,
            px: self.view.px as f64,
            inputs,
            content: g
                .textures
                .iter()
                .map(|t| match t {
                    TexSource::Group(s) => content[*s],
                    TexSource::Resource(_) => ops::UNBOUNDED,
                })
                .collect(),
            // Drawn sample by sample, a picture may move.
            pictures_move: matches!(run, Run::One(..)),
        };
        // (Copies of lines are not counted, but they may be no more than that.)
        let most = match room {
            usize::MAX => usize::MAX,
            _ => crate::raster::MOST_LINES,
        };
        let items = frame
            .items(most)
            .map_err(|shape| crate::raster::too_many(doc, &plan.nodes[tree.shapes[shape].node].id))?;
        // (What is told to stop leaves its items and data unmade, and goes no
        // further: a frame's data may come to much more than its pictures.)
        ultrafast_gpu::may_go_on()?;
        // (What picking and inspection read; an export asks for neither.)
        let bounds: Vec<(usize, [f64; 4])> = match self.sequential {
            true => Vec::new(),
            false => frame.placed(),
        };
        for (shape, b) in bounds {
            let id = &plan.nodes[tree.shapes[shape].node].id;
            self.bounds.insert(id.clone(), b.map(|v| v as f32));
        }
        let lines = self.heap_lines(&kept, &items, list)?;
        let free = self.device.memory_state().free() + self.stacks.working();
        let most = (
            self.device.max_buffer(),
            self.stacks.scratch.min((free / 3).max(LEAST_SCRATCH)),
        );
        let (data, bands) = frame.data(&items, &lines, most);
        ultrafast_gpu::may_go_on()?;
        let bounds = frame.bounds(&items);
        let buf = self.put_data(data, list)?;
        let ready = Ready {
            data: buf.0,
            bands: bands.into_iter().map(|b| Band { at: buf.1 + b.at, ..b }).collect(),
            bounds,
            scoped: scopes.len() > 1,
        };
        self.stacks.kept.insert(gi, kept);
        Ok(ready)
    }

    /// Where the lines of every cut `items` draw are on the GPU, put there
    /// now if they were not (changing outlines go with the frame's data).
    fn heap_lines(
        &mut self,
        kept: &Kept,
        items: &[Item],
        list: &mut CommandList,
    ) -> Result<HashMap<u64, usize>, RenderError> {
        let cuts: Vec<&Arc<Cut>> = items
            .iter()
            .filter_map(|i| i.shape.as_ref())
            .filter(|s| kept.shapes[s.index].still && matches!(s.cut, Cow::Borrowed(_)))
            .map(|s| &*s.cut)
            .collect();
        let has = |h: &Option<Heap>, id: u64| h.as_ref().is_some_and(|h| h.at.contains_key(&id));
        let new = |h: &Option<Heap>| -> Vec<&Arc<Cut>> {
            let mut seen = std::collections::HashSet::new();
            let fresh = |c: &&&Arc<Cut>| !has(h, c.id) && seen.insert(c.id);
            cuts.iter().filter(fresh).copied().collect()
        };
        let lines = |cuts: &[&Arc<Cut>]| cuts.iter().map(|c| c.lines.lines.len()).sum::<usize>();
        let mut put = new(&self.stacks.heap);
        let full = self.stacks.heap.as_ref().is_none_or(|h| h.used + lines(&put) > h.room);
        if full && !put.is_empty() {
            // Only what this frame draws is put in again.
            self.stacks.heap = None;
            put = new(&None);
            let room = match lines(&put) {
                n if n * 16 < LARGE => (n * 2).next_power_of_two().max(HEAP_LINES),
                n => n + n / 4,
            };
            // (With room to spare only as far as a kernel can read it.)
            let room = room.min((self.device.max_buffer() / 16) as usize).max(lines(&put));
            self.stacks.heap = Some(Heap {
                buf: self.device.create_private_buffer(room * 16)?,
                room,
                used: 0,
                at: HashMap::new(),
            });
        }
        let filled = match &mut self.stacks.heap {
            None => Ok(()),
            Some(heap) => {
                let mut bytes: Vec<[f32; 4]> = Vec::with_capacity(lines(&put));
                let start = heap.used;
                for c in put {
                    // (What is told to stop copies no more: see `put_lines`.)
                    if ultrafast_gpu::halted().is_some() {
                        break;
                    }
                    heap.at.insert(c.id, start + bytes.len());
                    bytes.extend_from_slice(&c.lines.lines);
                }
                heap.used += bytes.len();
                let buf = heap.buf.clone();
                self.put_lines(&buf, start, &bytes, list)
            }
        };
        if filled.is_err() {
            // (What its buffer holds is not known now: nothing is kept there.)
            self.stacks.heap = None;
        }
        filled?;
        let heap = self.stacks.heap.as_ref();
        Ok(cuts
            .iter()
            .filter_map(|c| Some((c.id, *heap?.at.get(&c.id)?)))
            .collect())
    }

    /// Copies `data` into `buf` from its float4 number `at` on.
    fn put_lines(
        &mut self,
        buf: &Buffer,
        at: usize,
        data: &[[f32; 4]],
        list: &mut CommandList,
    ) -> Result<(), RenderError> {
        if data.is_empty() {
            return Ok(());
        }
        let put = self.kernels.tool("stack_put", PUT).map_err(RenderError::Setup)?;
        for (k, part) in data.chunks(1 << 20).enumerate() {
            ultrafast_gpu::may_go_on()?;
            let to = at + (k << 20);
            let mut p = whole(&self.placeholder, 0.0).to_vec();
            p.extend([part.len() as f32, (to >> 20) as f32, (to & 0xfffff) as f32]);
            let bytes = unsafe { std::slice::from_raw_parts(part.as_ptr().cast::<u8>(), part.len() * 16) };
            list.dispatch_ex(
                &put,
                &self.placeholder,
                &[],
                &p,
                Bindings {
                    buffers: &[
                        BufferBinding::Data(&[0; 16]),
                        BufferBinding::Data(bytes),
                        BufferBinding::Buffer(buf),
                    ],
                    grid: Some((part.len() as u32, 1)),
                    threadgroup: Some((64, 1)),
                },
            );
        }
        Ok(())
    }

    /// Puts a stack's data on the GPU: the buffer it is in, and where
    /// (bytes).
    fn put_data(&mut self, mut data: Vec<u32>, list: &mut CommandList) -> Result<(Buffer, usize), RenderError> {
        data.resize(data.len().next_multiple_of(4), 0);
        let bytes = (data.len() * 4).next_multiple_of(256);
        let used = match &self.stacks.data {
            Some((_, used, frame)) if *frame == self.frame_no => *used,
            _ => 0,
        };
        // (Data put there earlier in the frame stays in the old buffer, which
        // the list keeps.)
        let fits = self.stacks.data.as_ref().is_some_and(|d| used + bytes <= d.0.len());
        let (buf, at) = match (&self.stacks.data, fits) {
            (Some(d), true) => (d.0.clone(), used),
            _ => {
                // (Not twice as much again where it is large.)
                let room = match bytes {
                    0..LARGE => (bytes * 2).next_power_of_two().max(1 << 20),
                    _ => bytes + bytes / 4,
                };
                let room = room.next_multiple_of(1 << 16).min(self.device.max_buffer() as usize);
                (self.device.create_private_buffer(room.max(bytes))?, 0)
            }
        };
        self.stacks.data = Some((buf.clone(), at + bytes, self.frame_no));
        // (Words as they are, four at a time.)
        let quads = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<[f32; 4]>(), data.len() / 4) };
        self.put_lines(&buf, at / 16, quads, list)?;
        Ok((buf, at))
    }
}

// ------------------------------------------------------------ a frame's data

/// A shape as an item.
struct ShapeItem<'a> {
    index: usize,
    cut: Cow<'a, Arc<Cut>>,
    at: &'a [Affine],
    paint: &'a [[f32; 5]],
    only: Option<usize>,
    /// How much longer its lines get, at most: |dx| + |dy| after over before.
    grow: f64,
}

/// Something a frame draws, in tiles.
struct Item<'a> {
    scope: usize,
    fade: &'a Over,
    /// The same in every sample.
    held: bool,
    /// The tiles it touches: from, to (past the last).
    tiles: [i64; 4],
    /// Its bounds, texels of the picture.
    bounds: [f64; 4],
    shape: Option<ShapeItem<'a>>,
    /// A color all over.
    fill: Option<&'a [[f32; 4]]>,
    picture: usize,
}

struct Frame<'a> {
    kept: &'a Kept,
    shown: &'a [Shown],
    scopes: &'a [Scope],
    at: &'a [Affine],
    paint: &'a [[f32; 5]],
    /// Samples drawn at once, and all there are.
    samples: usize,
    all: usize,
    origin: [i64; 2],
    size: [u32; 2],
    /// Frame px per texel.
    px: f64,
    inputs: &'a [Placed],
    content: Vec<ops::Rect>,
    pictures_move: bool,
}

/// The bounds of an outline under `m` (no smaller than it is).
fn bounds_of(cut: &Cut, m: &Affine) -> [f64; 4] {
    around(cut.lines.middle, cut.lines.half, m)
}

/// The bounds of a box under `m`: its middle, half its size.
fn around([mx, my]: [f64; 2], [hx, hy]: [f64; 2], m: &Affine) -> [f64; 4] {
    let [a, b, c, d, e, f] = m.0;
    let (x, y) = (a * mx + c * my + e, b * mx + d * my + f);
    let (rx, ry) = (a.abs() * hx + c.abs() * hy, b.abs() * hx + d.abs() * hy);
    [x - rx, y - ry, x + rx, y + ry]
}

/// The bounds of an outline under `m`, exactly.
fn tight(cut: &Cut, m: &Affine) -> [f64; 4] {
    let [a, b, c, d, ..] = m.0;
    let straight = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
    if straight || cut.lines.lines.is_empty() {
        return bounds_of(cut, m);
    }
    let [mx, my] = cut.lines.middle;
    let mut r = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    // (The lines are closed: every corner starts one.)
    for l in &cut.lines.lines {
        let (x, y) = m.apply(mx + l[0] as f64, my + l[1] as f64);
        r = [r[0].min(x), r[1].min(y), r[2].max(x), r[3].max(y)];
    }
    r
}

/// The lines of `cut` where `m` puts them, as far as a picture of `size`
/// texels at `origin` shows them. (What is above, below or to the right of it
/// is not in it, and what is to the left shows like a line straight down.)
/// It ends once they are `most`.
fn near(cut: &Cut, m: &Affine, origin: [i64; 2], size: [u32; 2], most: usize) -> Arc<Cut> {
    let lo = origin.map(|o| o as f64 - MARGIN);
    let hi = [0, 1].map(|k| origin[k] as f64 + size[k] as f64 + MARGIN);
    let middle = [0, 1].map(|k| (lo[k] + hi[k]) / 2.0);
    let left = (lo[0] - middle[0]) as f32;
    let mut lines: Vec<[f32; 4]> = Vec::new();
    let mut put = |a: (f64, f64), b: (f64, f64)| {
        if lines.len() >= most {
            return;
        }
        let f = |p: (f64, f64)| {
            let x = p.0.clamp(lo[0], hi[0]);
            [(x - middle[0]) as f32, (p.1 - middle[1]) as f32]
        };
        let (a, b) = (f(a), f(b));
        if a == b {
            return;
        }
        // (A long way down the left side is one line.)
        match lines.last_mut() {
            Some(l) if a[0] == left && b[0] == left && l[0] == left && [l[2], l[3]] == a => l[3] = b[1],
            _ => lines.push([a[0], a[1], b[0], b[1]]),
        }
    };
    let [mx, my] = cut.lines.middle;
    let seen = |k: usize| {
        let Some(b) = cut.boxes.get(k / BLOCK) else {
            return true;
        };
        let mid = |i: usize| (b[i] + b[i + 2]) / 2.0;
        let half = |i: usize| (b[i + 2] - b[i]) / 2.0;
        let r = around([mid(0), mid(1)], [half(0), half(1)], m);
        // (A little more: these are sums of large numbers.)
        let more = 1.0 + 1e-9 * r.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
        r[1] <= hi[1] + more && r[3] >= lo[1] - more && r[0] <= hi[0] + more
    };
    let mut shows = true;
    for (k, l) in cut.lines.lines.iter().enumerate() {
        // (Many at once are nowhere near it.)
        if k % BLOCK == 0 {
            shows = seen(k);
        }
        if !shows {
            continue;
        }
        let (a, b) = match cut.lines.exact.get(k) {
            Some([p, q]) => (m.apply(p.x, p.y), m.apply(q.x, q.y)),
            None => {
                let at = |x: f32, y: f32| m.apply(mx + x as f64, my + y as f64);
                (at(l[0], l[1]), at(l[2], l[3]))
            }
        };
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        if !(dx.is_finite() && dy.is_finite()) {
            continue;
        }
        // The part of it between the picture's top and bottom.
        let (mut from, mut to) = (0.0f64, 1.0f64);
        if dy != 0.0 {
            let (p, q) = ((lo[1] - a.1) / dy, (hi[1] - a.1) / dy);
            (from, to) = (from.max(p.min(q)), to.min(p.max(q)));
        } else if a.1 < lo[1] || a.1 > hi[1] {
            continue;
        }
        if from >= to {
            continue;
        }
        // Left of the picture, in its columns, right of it. (Its ends are the
        // next lines' to the last bit.)
        let at = |u: f64| match u {
            0.0 => a,
            1.0 => b,
            _ => (a.0 + dx * u, a.1 + dy * u),
        };
        let crossed = |x: f64| match dx != 0.0 {
            true => ((x - a.0) / dx).clamp(from, to),
            false => from,
        };
        let (p, q) = (crossed(lo[0]), crossed(hi[0]));
        let steps = [from, p.min(q), p.max(q), to];
        for u in steps.windows(2) {
            if u[0] < u[1] && at((u[0] + u[1]) / 2.0).0 <= hi[0] {
                put(at(u[0]), at(u[1]));
            }
        }
    }
    let half = [0, 1].map(|k| (hi[k] - lo[k]) / 2.0);
    Cut::new(geom::Lines {
        middle,
        half,
        lines,
        straight: true,
        exact: Vec::new(),
        top: i32::MAX,
        reach: lo.iter().chain(&hi).fold(0.0, |r: f64, v| r.max(v.abs())),
    })
}

/// How much longer lines get under any of `at`, at most: |dx| + |dy| after
/// over before.
fn grow(at: &[Affine]) -> f64 {
    at.iter()
        .map(|m| {
            let [a, b, c, d, ..] = m.0;
            (a.abs() + b.abs()).max(c.abs() + d.abs())
        })
        .fold(0.0, f64::max)
}

/// Where the blocks of an item's lines can be (see [`Frame::spots`]): none
/// for one that keeps them all.
type Spots = Option<Vec<[i32; 3]>>;

/// Whether block `k` can draw in tiles `t` of a band: not when it is above
/// their rows, below them, or right of them.
fn shows(spots: &Spots, k: usize, t: &[i64; 4]) -> bool {
    spots.as_ref().is_none_or(|v| {
        let [top, bottom, left] = v[k].map(i64::from);
        bottom >= t[1] && top < t[3] && left < t[2]
    })
}

/// Number of tiles that cover `n` texels.
fn tiles(n: u32) -> i64 {
    (n as i64 + TILE - 1) / TILE
}

impl<'a> Frame<'a> {
    /// Everything that shows inside the picture, from the bottom up. If the
    /// lines of shapes far larger than it, once for each moment, come to more
    /// than `most`: the shape that is too many.
    fn items(&self, most: usize) -> Result<Vec<Item<'a>>, usize> {
        let mut most = most;
        let (w, h) = (self.size[0] as f64, self.size[1] as f64);
        let mut out = Vec::with_capacity(self.shown.len());
        for s in self.shown {
            // (What is told to stop goes no further: see `stack_data`.)
            if ultrafast_gpu::halted().is_some() {
                break;
            }
            let mut item = Item {
                scope: s.scope,
                fade: &s.fade,
                held: !s.fade.varies(),
                tiles: [0; 4],
                bounds: NOWHERE,
                shape: None,
                fill: None,
                picture: 0,
            };
            match &s.what {
                What::Fill { color } => {
                    item.held &= color.len() == 1;
                    item.fill = Some(color);
                    item.bounds = [0.0, 0.0, w, h];
                }
                What::Picture { binding } => {
                    item.picture = *binding;
                    let p = &self.inputs[*binding];
                    let o = [0, 1].map(|k| self.origin[k] as f64);
                    let e = match self.pictures_move {
                        true => [0.0, 0.0, w, h],
                        false => {
                            let r = intersect(extent(p), self.content[*binding]);
                            [
                                r[0] / self.px - o[0],
                                r[1] / self.px - o[1],
                                r[2] / self.px - o[0],
                                r[3] / self.px - o[1],
                            ]
                        }
                    };
                    item.bounds = e;
                }
                What::Shape {
                    index,
                    at,
                    paint,
                    only,
                    key,
                    level,
                } => {
                    let Some(cut) = self.kept.cut(*index, *key, *level) else {
                        continue;
                    };
                    if *level > cut.lines.top {
                        return Err(*index);
                    }
                    if cut.lines.lines.is_empty() {
                        continue;
                    }
                    let (at, paint) = (&self.at[at.clone()], &self.paint[paint.clone()]);
                    // (Nor where it is put so far that its numbers come to more
                    // than that, at any moment it is drawn at.)
                    let drawn = |(s, _): &(usize, &Affine)| only.is_none_or(|o| o == *s);
                    let within = |(_, m): (usize, &Affine)| geom::placed_within(cut.lines.reach, m);
                    if !at.iter().enumerate().filter(drawn).all(within) {
                        return Err(*index);
                    }
                    item.held &= at.len() == 1 && paint.len() == 1 && only.is_none();
                    let mut far = false;
                    for (s, m) in at.iter().enumerate() {
                        if only.is_some_and(|o| o != s) {
                            continue;
                        }
                        let b = self.place(bounds_of(cut, m));
                        far |= b[0] < -FAR || b[1] < -FAR || b[2] > w + FAR || b[3] > h + FAR;
                        item.bounds = ops::union(item.bounds, b);
                    }
                    let mut shape = ShapeItem {
                        index: *index,
                        cut: Cow::Borrowed(cut),
                        at,
                        paint,
                        only: *only,
                        grow: grow(at),
                    };
                    if far {
                        // Each sample's lines, as far as the picture shows
                        // them.
                        shape.at = HERE;
                        shape.grow = 1.0;
                        for (s, m) in at.iter().enumerate() {
                            if only.is_some_and(|o| o != s) && at.len() > 1 {
                                continue;
                            }
                            if ultrafast_gpu::halted().is_some() {
                                break;
                            }
                            let bounds = self.place(bounds_of(cut, m));
                            let Some(tiles) = self.touched(bounds) else {
                                continue;
                            };
                            let here = near(cut, m, self.origin, self.size, most);
                            most = most.saturating_sub(here.lines.lines.len());
                            if most == 0 {
                                return Err(*index);
                            }
                            let shape = ShapeItem {
                                cut: Cow::Owned(here),
                                only: if at.len() > 1 { Some(s) } else { *only },
                                ..shape
                            };
                            out.push(Item {
                                tiles,
                                bounds,
                                shape: Some(shape),
                                ..item
                            });
                        }
                        continue;
                    }
                    item.shape = Some(shape);
                }
            }
            if let Some(tiles) = self.touched(item.bounds) {
                item.tiles = tiles;
                out.push(item);
            }
        }
        Ok(out)
    }

    /// For each shape that reaches out of the picture: where each block of its
    /// lines can be, wherever the samples it is drawn at put it, as tiles of the
    /// picture (top row, bottom row, left column; a texel to spare, as the
    /// GPU's numbers are coarser). A block above, below or right of the tiles
    /// a band draws adds nothing to them (one left of them does: how far in
    /// the shape is), so it is left out there, and so is the room for its
    /// pieces. Worked out from the ranges of the matrices' numbers: never
    /// less than where it is.
    fn spots(&self, items: &[Item]) -> Vec<Spots> {
        let (w, h) = (self.size[0] as f64, self.size[1] as f64);
        let edge = TILE as f64;
        let o = self.origin.map(|v| v as f64);
        let tile = |v: f64| (v / TILE as f64).floor().clamp(-1e9, 1e9) as i32;
        let span = |(a0, a1): (f64, f64), (x0, x1): (f64, f64)| {
            let p = [a0 * x0, a0 * x1, a1 * x0, a1 * x1];
            (
                p.iter().copied().fold(f64::MAX, f64::min),
                p.iter().copied().fold(f64::MIN, f64::max),
            )
        };
        let of = |i: &Item| -> Spots {
            let s = i.shape.as_ref()?;
            let b = i.bounds;
            if b[1] >= -edge && b[3] <= h + edge && b[2] <= w + edge {
                return None;
            }
            let drawn = |(n, _): &(usize, &Affine)| s.at.len() == 1 || s.only.is_none_or(|o| o == *n);
            let (mut lo, mut hi) = ([f64::MAX; 6], [f64::MIN; 6]);
            for (_, m) in s.at.iter().enumerate().filter(drawn) {
                for (k, v) in m.0.iter().enumerate() {
                    (lo[k], hi[k]) = (lo[k].min(*v), hi[k].max(*v));
                }
            }
            let [mx, my] = s.cut.lines.middle;
            let at = |k: usize| (lo[k], hi[k]);
            let blocks = s.cut.blocks.iter().map(|bb| {
                let x = (mx + bb[0] as f64, mx + bb[2] as f64);
                let y = (my + bb[1] as f64, my + bb[3] as f64);
                let (ax, cy, bx, dy) = (span(at(0), x), span(at(2), y), span(at(1), x), span(at(3), y));
                let left = ax.0 + cy.0 + lo[4] - o[0];
                let (top, bottom) = (bx.0 + dy.0 + lo[5] - o[1], bx.1 + dy.1 + hi[5] - o[1]);
                [tile(top - 1.0), tile(bottom + 1.0), tile(left - 1.0)]
            });
            Some(blocks.collect())
        };
        items.iter().map(of).collect()
    }

    /// The tiles that bounds touch, of those the picture has.
    fn touched(&self, b: [f64; 4]) -> Option<[i64; 4]> {
        let (w, h) = (self.size[0] as f64, self.size[1] as f64);
        // (Not a number, or nowhere near.)
        if !(b[0] < w && b[1] < h && b[2] > 0.0 && b[3] > 0.0) {
            return None;
        }
        let tile = |v: f64, most: i64| ((v.clamp(-1e9, 1e9) / TILE as f64).floor() as i64).clamp(0, most - 1);
        let (tw, th) = (tiles(self.size[0]), tiles(self.size[1]));
        Some([tile(b[0], tw), tile(b[1], th), tile(b[2], tw) + 1, tile(b[3], th) + 1])
    }

    /// Bounds from the frame's texels to the picture's. (A little more: the
    /// GPU's numbers are coarser.)
    fn place(&self, b: [f64; 4]) -> [f64; 4] {
        let [x, y] = self.origin.map(|o| o as f64);
        [b[0] - x - 0.02, b[1] - y - 0.02, b[2] - x + 0.02, b[3] - y + 0.02]
    }

    /// Where each shape is (frame px), in the middle of the shutter.
    fn placed(&self) -> Vec<(usize, [f64; 4])> {
        let middle = self.all / 2;
        let of = |s: &Shown| match &s.what {
            What::Shape {
                index,
                at,
                only,
                key,
                level,
                ..
            } if only.is_none_or(|o| o == middle) => {
                let cut = self.kept.cut(*index, *key, *level)?;
                let m = &self.at[at.clone()][middle.min(at.len() - 1)];
                Some((*index, tight(cut, m).map(|v| v * self.px)))
            }
            _ => None,
        };
        self.shown.iter().filter_map(of).collect()
    }

    /// Where anything is drawn, frame px.
    fn bounds(&self, items: &[Item]) -> ops::Rect {
        let mut r = ops::EMPTY;
        for i in items {
            let b = i.bounds;
            let p = |v: f64, k: usize| (v + self.origin[k] as f64) * self.px;
            r = ops::union(r, [p(b[0], 0), p(b[1], 1), p(b[2], 0), p(b[3], 1)]);
        }
        r
    }

    /// The data for the GPU, in as few bands as fit, with where each starts
    /// (bytes).
    /// `most`: bytes of one buffer, and of all of them.
    fn data(&self, items: &[Item], at: &HashMap<u64, usize>, most: (u64, u64)) -> (Vec<u32>, Vec<Band>) {
        let th = tiles(self.size[1]);
        let spots = self.spots(items);
        let mut n = 1;
        loop {
            let per = (th + n - 1) / n;
            let rows: Vec<(i64, i64)> = (0..n)
                .map(|k| (k * per, ((k + 1) * per).min(th)))
                .filter(|r| r.0 < r.1)
                .collect();
            let fits = rows.iter().all(|&r| {
                let (e, p, m) = self.needs(items, &spots, r);
                e.max(p).max(m) <= most.0 && e + p + m <= most.1
            });
            if fits || n >= th {
                // Lines that are not kept (of outlines that change) come last,
                // for all bands.
                let (mut own, mut cuts, mut words) = (HashMap::new(), Vec::new(), 0);
                for s in items.iter().filter_map(|i| i.shape.as_ref()) {
                    if !at.contains_key(&s.cut.id) && !own.contains_key(&s.cut.id) {
                        own.insert(s.cut.id, words);
                        words += s.cut.lines.lines.len() * 4;
                        cuts.push(&s.cut);
                    }
                }
                let mut data = Vec::new();
                // (What is told to stop makes no more of it: see `stack_data`.)
                let made: Option<Vec<Band>> = rows
                    .iter()
                    .map(|r| self.band(items, &spots, at, &own, *r, &mut data))
                    .collect();
                let Some(bands) = made else {
                    return (Vec::new(), Vec::new());
                };
                // (Counted from each band's start.)
                let end = data.len();
                for b in &bands {
                    let from = b.at / 4;
                    let blocks = from + data[from + 6] as usize;
                    for k in 0..b.moving + b.held {
                        let first = &mut data[blocks + k * BLOCK_WORDS + 1];
                        if *first & IN_FRAME != 0 {
                            *first += (end - from) as u32;
                        }
                    }
                }
                data.reserve_exact(words + 4);
                for c in cuts {
                    if ultrafast_gpu::halted().is_some() {
                        return (Vec::new(), Vec::new());
                    }
                    let l = &c.lines.lines;
                    data.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(l.as_ptr().cast::<u32>(), l.len() * 4)
                    });
                }
                return (data, bands);
            }
            n *= 2;
        }
    }

    /// The part of an item's tiles in rows `r`.
    fn part(i: &Item, r: (i64, i64)) -> Option<[i64; 4]> {
        let t = [i.tiles[0], i.tiles[1].max(r.0), i.tiles[2], i.tiles[3].min(r.1)];
        (t[1] < t[3]).then_some(t)
    }

    /// Room for the pieces of a block of `lines` lines that reach `reach` in
    /// all, in the tiles `t`: a line of |dx| + |dy| texels is in at most 3
    /// tiles more than it crosses the edges of, and in no more than there are
    /// on a straight way through all of `t`.
    fn pieces(lines: usize, reach: f32, grow: f64, t: &[i64; 4]) -> usize {
        let long = (reach as f64 * grow * 1.01 / TILE as f64).ceil() as usize;
        let way = (t[2] - t[0] + t[3] - t[1] - 1) as usize;
        long.saturating_add(3 * lines + 4).min(lines * way)
    }

    /// Bytes of entries, pieces and marks that rows `r` need.
    fn needs(&self, items: &[Item], spots: &[Spots], r: (i64, i64)) -> (u64, u64, u64) {
        let (mut entries, mut pieces) = (0u64, 0u64);
        let mut count = 0u64;
        for (ii, i) in items.iter().enumerate() {
            let Some(t) = Self::part(i, r) else { continue };
            count += 1;
            let Some(s) = &i.shape else { continue };
            let n = if i.held || s.only.is_some() {
                1
            } else {
                self.samples as u64
            };
            entries += n * ((t[2] - t[0]) * (t[3] - t[1])) as u64;
            let len = s.cut.lines.lines.len();
            for (k, reach) in s.cut.reach.iter().enumerate() {
                if shows(&spots[ii], k, &t) {
                    pieces += n * Self::pieces((len - k * BLOCK).min(BLOCK), *reach, s.grow, &t) as u64;
                }
            }
        }
        let marks = tiles(self.size[0]) as u64 * (r.1 - r.0) as u64 * count.div_ceil(32).max(1) * 4;
        (entries * 8, pieces * 12, marks)
    }

    /// The data of rows `r`, put at the end of `data`. `at`: where lines that
    /// are kept are, `own`: where others are among them.
    fn band(
        &self,
        items: &[Item],
        spots: &[Spots],
        at: &HashMap<u64, usize>,
        own: &HashMap<u64, usize>,
        r: (i64, i64),
        data: &mut Vec<u32>,
    ) -> Option<Band> {
        data.resize(data.len().next_multiple_of(64), 0);
        let base = data.len();
        let here: Vec<(&Item, [i64; 4])> = items.iter().filter_map(|i| Some((i, Self::part(i, r)?))).collect();
        let index: Vec<usize> = (0..items.len())
            .filter(|&k| Self::part(&items[k], r).is_some())
            .collect();
        let n = here.len();
        // Entries: those that move, one set a sample, then those that don't.
        let area = |t: &[i64; 4]| ((t[2] - t[0]) * (t[3] - t[1])) as u64;
        // (What shows in one sample only has one set, as what holds still has.)
        let once = |i: &Item| i.held || i.shape.as_ref().is_some_and(|s| s.only.is_some());
        let moving: u64 = here
            .iter()
            .filter(|(i, _)| i.shape.is_some() && !once(i))
            .map(|(_, t)| area(t))
            .sum();
        let mut next_moving = 0u64;
        let mut next_held = moving * self.samples as u64;
        let at_items = HEADER;
        let at_scopes = at_items + n * ITEM;
        let at_floats = at_scopes + self.scopes.len() * SCOPE;
        let mut items_w: Vec<u32> = Vec::with_capacity(n * ITEM);
        let mut floats: Vec<u32> = Vec::new();
        let mut blocks: [Vec<[u32; BLOCK_WORDS]>; 2] = [Vec::new(), Vec::new()];
        let mut rows: Vec<u32> = Vec::new();
        let word = |v: f32| v.to_bits();
        for (id, (i, t)) in here.iter().enumerate() {
            if ultrafast_gpu::halted().is_some() {
                return None;
            }
            let (tw, th) = (t[2] - t[0], t[3] - t[1]);
            let mut w = [0u32; ITEM];
            w[4] = t[0] as u32 | (t[1] as u32) << 16;
            w[5] = tw as u32 | (th as u32) << 16;
            w[8] = i.scope as u32;
            w[9] = rows.len() as u32;
            rows.extend(std::iter::repeat_n(id as u32, th as usize));
            let flags = if i.held { HELD } else { 0 };
            match (&i.shape, i.fill) {
                (None, Some(color)) => {
                    w[7] = flags | FILL;
                    w[2] = (at_floats + floats.len()) as u32;
                    let n = if i.held { 1 } else { self.all };
                    w[3] = if i.held { 0 } else { 4 };
                    for k in 0..n {
                        let f = i.fade.at(k);
                        let c = color[if color.len() == 1 { 0 } else { k }];
                        floats.extend(c.map(|v| word(v * f)));
                    }
                }
                (None, None) => {
                    w[7] = flags | PICTURE | (i.picture as u32) << 8;
                    w[2] = (at_floats + floats.len()) as u32;
                    match i.fade {
                        Over::One(v) => floats.push(word(*v)),
                        Over::Each(v) => {
                            w[3] = 1;
                            floats.extend(v.iter().map(|v| word(*v)));
                        }
                    }
                }
                (Some(s), _) => {
                    let each = |one: bool| if one { 1 } else { self.all };
                    let next = if once(i) { &mut next_held } else { &mut next_moving };
                    w[6] = *next as u32;
                    *next += area(t);
                    w[7] = flags | if s.paint[0][4] > 0.5 { EVEN_ODD } else { 0 };
                    if let Some(only) = s.only {
                        w[7] |= (only as u32 + 1) << 16;
                    }
                    // Its matrices, from the middle of its outline.
                    w[0] = (at_floats + floats.len()) as u32;
                    w[1] = if s.at.len() > 1 { 6 } else { 0 };
                    let [mx, my] = s.cut.lines.middle;
                    for m in s.at {
                        let [a, b, c, d, e, f] = m.0;
                        let x = a * mx + c * my + e - self.origin[0] as f64;
                        let y = b * mx + d * my + f - self.origin[1] as f64;
                        floats.extend([a, b, c, d, x, y].map(|v| word(v as f32)));
                    }
                    let one = s.paint.len() == 1 && !i.fade.varies();
                    w[2] = (at_floats + floats.len()) as u32;
                    w[3] = if one { 0 } else { 4 };
                    for k in 0..each(one) {
                        let p = &s.paint[if s.paint.len() == 1 { 0 } else { k }];
                        let f = i.fade.at(k);
                        floats.extend([p[0] * f, p[1] * f, p[2] * f, p[3] * f].map(word));
                    }
                }
            }
            items_w.extend(w);
        }
        let room_for = |s: &ShapeItem, t: &[i64; 4], k: usize| {
            let lines = (s.cut.lines.lines.len() - k * BLOCK).min(BLOCK);
            Self::pieces(lines, s.cut.reach[k], s.grow, t)
        };
        // Pieces of a block that moves are one room a sample on, but for what
        // shows in one sample only.
        let rooms = |i: &Item| if once(i) { 1 } else { self.samples as u64 };
        let all_moving: u64 = here
            .iter()
            .zip(&index)
            .filter(|((i, _), _)| !i.held)
            .filter_map(|((i, t), ii)| Some((i, i.shape.as_ref()?, t, &spots[*ii])))
            .map(|(i, s, t, spots)| {
                let shown = (0..s.cut.reach.len()).filter(|&k| shows(spots, k, t));
                shown.map(|k| room_for(s, t, k) as u64 * rooms(i)).sum::<u64>()
            })
            .sum();
        let mut piece = [0u64, all_moving];
        for (id, (i, t)) in here.iter().enumerate() {
            let Some(s) = &i.shape else { continue };
            if ultrafast_gpu::halted().is_some() {
                return None;
            }
            let len = s.cut.lines.lines.len();
            let kind = i.held as usize;
            for k in 0..s.cut.reach.len() {
                if !shows(&spots[index[id]], k, t) {
                    continue;
                }
                let lines = (len - k * BLOCK).min(BLOCK);
                let first = match at.get(&s.cut.id) {
                    Some(h) => (h + k * BLOCK) as u32,
                    None => IN_FRAME | (own[&s.cut.id] + k * BLOCK * 4) as u32,
                };
                let room = room_for(s, t, k);
                blocks[kind].push([id as u32, first, lines as u32, piece[kind] as u32, room as u32]);
                piece[kind] += room as u64 * rooms(i);
            }
        }
        let at_blocks = at_floats + floats.len();
        let at_rows = at_blocks + (blocks[0].len() + blocks[1].len()) * BLOCK_WORDS;
        let words = n.div_ceil(32).max(1);
        let mut head = [0u32; HEADER];
        head[..10].copy_from_slice(&[
            n as u32,
            words as u32,
            tiles(self.size[0]) as u32,
            moving as u32,
            at_items as u32,
            at_scopes as u32,
            at_blocks as u32,
            at_rows as u32,
            rows.len() as u32,
            r.0 as u32,
        ]);
        data.extend(head);
        data.extend(items_w);
        // Scopes: their opacities go after everything else.
        let at_fades = at_rows + rows.len();
        let mut fades: Vec<u32> = Vec::new();
        for (id, s) in self.scopes.iter().enumerate() {
            let mut path = Vec::new();
            let mut at = id;
            while at != 0 {
                path.push(at as u32);
                at = self.scopes[at].parent;
            }
            path.reverse();
            let mut w = [0u32; SCOPE];
            w[0] = s.kind;
            w[1] = path.len() as u32;
            for (k, p) in path.iter().take(4).enumerate() {
                w[2 + k] = *p;
            }
            w[6] = (at_fades + fades.len()) as u32;
            match &s.fade {
                Over::One(v) => fades.push(word(*v)),
                Over::Each(v) => {
                    w[7] = 1;
                    fades.extend(v.iter().map(|v| word(*v)));
                }
            }
            data.extend(w);
        }
        // (In pieces, asking between them: a band's blocks may come to
        // hundreds of megabytes, and what is told to stop stops soon.)
        let put = |data: &mut Vec<u32>, words: &[u32]| {
            for part in words.chunks(1 << 16) {
                if ultrafast_gpu::halted().is_some() {
                    return None;
                }
                data.extend_from_slice(part);
            }
            Some(())
        };
        put(data, &floats)?;
        drop(floats);
        let counts = [blocks[0].len(), blocks[1].len()];
        for b in blocks {
            put(data, b.as_flattened())?;
        }
        let row_count = rows.len();
        put(data, &rows)?;
        data.extend(fades);
        Some(Band {
            at: base * 4,
            first_row: r.0 as usize,
            tile_rows: (r.1 - r.0) as usize,
            moving: counts[0],
            held: counts[1],
            rows: row_count,
            entries: next_held * 8,
            pieces: piece[1] * 12,
            marks: tiles(self.size[0]) as u64 * (r.1 - r.0) as u64 * words as u64 * 4,
        })
    }
}
