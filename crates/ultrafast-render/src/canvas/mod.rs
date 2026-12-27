//! Canvases: whole scenes drawn by the GPU in one go.
//!
//! An illustrated shot is thousands of paths under many transforms, faded,
//! masked, lit and blended into one another. Drawn one by one, each of them
//! needs commands and a texture of its own, and with motion blur all of them
//! again for every sample; the GPU then waits for the thread that writes the
//! commands. A canvas is that whole tree as one thing: the CPU works out
//! where everything is at a frame ([`eval`]), and the GPU cuts the outlines
//! into small tiles and paints each tile from the top down, all of the blur's
//! samples at once ([`paint`]).
//!
//! What it paints is the same as before: exact area coverage, premultiplied
//! compositing in linear light, one light per scene, textures in the shapes'
//! own space.
//!
//! [`take`] finds what of a document can be drawn that way, right after it is
//! laid out. What can't (images, 3D, shaders ...) stays in the document, and
//! a canvas shows its picture.

mod check;
mod cuts;
mod draw;
mod eval;
mod paint;
mod painter;

pub(crate) use check::{give_up, works};
pub use check::{gpu_gave_up_on_canvases, try_canvases, try_canvases_with};
pub(crate) use draw::{Canvases, Onto, number};
pub(crate) use paint::{stop, stops};

use eval::Look;
use painter::Painter;

use super::*;
use crate::bench::Place;
use crate::carry::Three;
use cuts::{Cut, Patch};
use kernels::Kernels as KernelCache;
use kurbo::BezPath;
use ops::Form;
use std::cell::LazyCell;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, OnceLock};
use ultrafast_gpu::{GpuError, Kernel};
use ultrafast_graph::changes::{Changes, Meanwhile};
use ultrafast_graph::{Flat, Node, Nums, Param, Timing};

/// A param of a node that shows a canvas ([`ops::CANVAS`]): which of the
/// document's canvases.
const NUMBER: &str = "n";
/// How the names of a canvas's inputs end that it only puts on quads.
const ON_QUADS: &str = "q";
/// Set on one that is a vector layer by itself (under transforms and lights).
const ALONE: &str = "alone";

/// Whether the canvas `n` is a vector layer by itself: drawn wherever that is read,
/// as without canvases, past the frame's edges too if a blur spreads it in from
/// there.
pub(crate) fn alone(n: &Node) -> bool {
    n.params.contains_key(ALONE)
}

/// Whether what moves a canvas moves the picture it reads by `port` too. (One
/// on a quad stays as it was laid out: the quad moves.)
pub(crate) fn goes_along(port: &str) -> bool {
    !port.ends_with(ON_QUADS)
}
/// The fewest paths worth a canvas, in a film that has some.
const MIN_PATHS: usize = 8;
/// The fewest paths and texts of a film that has any: one with less is drawn
/// layer by layer, which is as fast.
const FEWEST: usize = 128;
/// The most steps of a canvas: what is reached by several ways is in it as
/// often. Past that, what would be in it again and again is a picture.
const MOST_STEPS: usize = 2_000_000;
/// A shared part of fewer steps than that is always copied.
const SMALL: usize = 64;
/// Which kind of what is worked out per texel (`made` in canvas_paint.slang) a
/// `shape` is.
const SHAPE: u8 = 3;
/// How deep layers may be inside one another.
const DEEPEST: usize = 180;
/// How many of those may be faded, masked or changed as one, each inside the
/// one before: as many as the shaders have room for.
const MOST_SCOPES: usize = 31;

/// Which documents are drawn on canvases (ULTRAFAST_CANVAS=0: none, 1: all
/// that can be; for comparing the two ways).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Which {
    None,
    /// Those of films with more than a few paths.
    Heavy,
    All,
}

fn which() -> Which {
    static ASKED: LazyLock<Option<Which>> = LazyLock::new(|| match std::env::var("ULTRAFAST_CANVAS").ok()?.as_str() {
        "0" => Some(Which::None),
        "1" => Some(Which::All),
        _ => None,
    });
    ASKED.unwrap_or(match ALL.load(Relaxed) || check::trying() {
        true => Which::All,
        false => Which::Heavy,
    })
}

static ALL: AtomicBool = AtomicBool::new(false);

/// Draws whatever can be on canvases from here on: small films, too. For live
/// views, and for testing.
pub fn draw_all_on_canvases() {
    ALL.store(true, Relaxed);
}

/// Whether `doc` is worth canvases, as far as it is written (or laid out).
fn worth(doc: &Document) -> bool {
    let fewest = match which() {
        Which::None => return false,
        _ if check::never() => return false,
        Which::Heavy => FEWEST,
        Which::All => MIN_PATHS,
    };
    let drawn = |n: &&Node| matches!(n.op.as_str(), "path" | "text");
    doc.nodes.values().filter(drawn).nth(fewest - 1).is_some()
}

/// Whether some of `doc` as it is written may be drawn on canvases, so it has
/// to be laid out (or names one itself, which nothing may).
pub(crate) fn used_by(doc: &Document) -> bool {
    worth(doc) || named(doc).is_some()
}

/// A node that says it is a canvas, or something else that only the renderer
/// makes.
pub(crate) fn named(doc: &Document) -> Option<&NodeId> {
    doc.nodes
        .iter()
        .find(|(_, n)| ops::HIDDEN.iter().any(|d| d.name == n.op))
        .map(|(id, _)| id)
}

// ------------------------------------------------------------------- content

/// One step of drawing a canvas; the bottom layer comes first. `clock`: when
/// it does what it does; `end`: past the last step it does it to.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Step {
    /// An outline: of [`Canvas::shapes`].
    Shape(u32),
    /// Worked out per texel: of [`Canvas::made`].
    Made(u32),
    /// A shape that is blurred: of [`Canvas::softs`].
    Soft(u32),
    /// Another group's picture, by the number of the canvas's input.
    Picture(u32),
    /// Such a picture put on a quad: of [`Canvas::pins`].
    Pin(u32),
    /// A layer that shows in its window only, faded: of [`Canvas::fades`].
    /// `apart`: some of it is blended with what is below that, in it.
    Layer {
        clock: u32,
        fade: u32,
        apart: bool,
        end: u32,
    },
    /// What it fades shows as it is outside its window.
    Fade { clock: u32, fade: u32, end: u32 },
    /// Moved: of [`Canvas::moves`].
    Move { clock: u32, what: u32, end: u32 },
    /// A layer blended with what is below it by one of [`Blend`]'s ways.
    Blend {
        clock: u32,
        fade: u32,
        how: Blend,
        end: u32,
    },
    /// Its source up to `matte`, shown where its matte (after that) is.
    Mask {
        clock: u32,
        how: Matte,
        matte: u32,
        end: u32,
    },
    /// Colors changed: of [`Canvas::ops`].
    Change { clock: u32, what: u32, end: u32 },
    /// Two layers made one by a function: the lower one up to `front`.
    Both {
        clock: u32,
        what: u32,
        front: u32,
        end: u32,
    },
    /// Lit by one of [`Canvas::ops`]. `back`: that is over the canvas, and so
    /// are the transforms from there to here: of [`Canvas::backs`].
    Light { clock: u32, what: u32, back: u32, end: u32 },
}

/// Nothing's number.
const NONE: u32 = u32::MAX;

/// How a layer is blended with what lies below it: those ways that are the
/// same sums for everything above and below (canvas_paint.slang).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Blend {
    Multiply = 1,
    Screen = 2,
    Add = 3,
    Plus = 4,
}

/// What of a matte shows its source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Matte {
    Alpha = 0,
    NotAlpha = 1,
    Luma = 2,
    NotLuma = 3,
}

impl Matte {
    /// Where its matte has nothing, neither has its source.
    fn wants(self) -> bool {
        matches!(self, Matte::Alpha | Matte::Luma)
    }
}

/// Whether what changes at `changes`, on the innermost of these clocks, is the same
/// from `from` to `to` (film seconds).
fn holds(chain: &[Timing], changes: &Changes, from: f64, to: f64) -> bool {
    match Meanwhile::of(chain, from, to) {
        Meanwhile::Off => true,
        Meanwhile::Goes(from, to) => changes.none(from, to),
        Meanwhile::Turns => false,
    }
}

/// A transform.
#[derive(Debug)]
struct Move {
    what: ops::Transform<'static>,
    changes: bool,
    /// What it does, when it never changes.
    still: ops::Affine,
}

impl Move {
    fn of(n: &Node, fmt: &ultrafast_graph::Format) -> Move {
        let t = ops::Transform::of(n, fmt).owned();
        Move {
            changes: t.changes(),
            still: t.at(0.0),
            what: t,
        }
    }
}

/// A node read for its params as it is drawn.
#[derive(Debug)]
struct Op {
    id: NodeId,
    def: &'static ops::OpDef,
    node: Arc<Node>,
    changes: bool,
    /// It makes edges, which move.
    edges: bool,
}

impl Op {
    /// Whether a param of it strays between its own times `t` (see
    /// [`eval::strays`]).
    fn strays(&self, t: Three) -> bool {
        self.changes && self.node.params.values().any(|p| eval::strays(p, t))
    }
}

/// How a layer is faded.
#[derive(Debug, Clone)]
struct Fade(Nums<'static, 1>);

impl Fade {
    fn of(n: &Node) -> Fade {
        Fade(Nums::of(n, "opacity", [1.0]).owned())
    }

    fn at(&self, t: f64) -> f32 {
        self.0.at(t)[0] as f32
    }

    /// Whether it strays between its own times `t` (see [`eval::strays`]).
    fn strays(&self, t: Three) -> bool {
        matches!(&self.0, Nums::Over(p, _) if eval::strays(p, t))
    }
}

/// A shape.
#[derive(Debug)]
struct Shape {
    id: NodeId,
    clock: u32,
    outline: Arc<Outline>,
    /// Its own move (none: a `shape`'s is in its outline).
    place: Option<geom::Placement<'static>>,
    /// Where that puts it, when it never changes.
    still: Option<ops::Affine>,
    /// Its move or its outline changes in a way that is blurred.
    moves: bool,
    /// So many show it at once that without a canvas one drawing of it is
    /// moved for all of them.
    often: bool,
    /// Its color (linear premultiplied, its opacity in it), when that never
    /// changes; else its node says.
    color: Option<[f32; 4]>,
    /// The color (linear) of these glyphs of a text, which its own opacity
    /// fades.
    tint: Option<[f32; 4]>,
    even_odd: bool,
    /// Its light can fall on it.
    lightable: bool,
    /// What it says of its light itself, and its limb: of
    /// [`Canvas::limbs`].
    lit: Option<Box<Own>>,
    /// Its node, when something of it is read as it is drawn.
    node: Option<Arc<Node>>,
    textured: bool,
}

/// What a path says of its own light.
#[derive(Debug, Default)]
struct Own {
    widths: [Option<Nums<'static, 1>>; 2],
    tones: Option<light::Own>,
    warm: bool,
    limb: Option<u32>,
}

/// An outline, and the lines it was cut into: shared by all shapes that have
/// it.
#[derive(Debug)]
pub(crate) struct Outline {
    node: Arc<Node>,
    /// It is this: some glyphs of a text.
    glyphs: Option<Arc<BezPath>>,
    /// It never changes.
    still: bool,
    /// What is known of it, if it changes in nothing but how it hangs.
    hangs: Option<geom::Hanging>,
    stroked: bool,
    /// Its line, if there is a lot of that: see [`Outline::large`].
    large: OnceLock<Option<geom::Large>>,
    kept: Mutex<Kept>,
}

#[derive(Debug, Default)]
struct Kept {
    /// Its paths last made, of those with curves: which it is, for which half
    /// octave of sizes.
    paths: Vec<(u64, i32, Arc<BezPath>)>,
    /// Cuts of it: which it is, for which sizes, where it is seen if it is cut only
    /// there, and as how manieth it was asked for last.
    cuts: HashMap<(u64, Sizes, Option<Patch>), (u64, Arc<Cut>)>,
    asked: u64,
    /// How it last changed while the shutter was open: which it was at its
    /// start, its middle and end, for which level, and where it is seen.
    bent: Vec<(([u64; 3], i32, Option<Patch>), Arc<Bent>)>,
}

/// The sizes that one cut of an outline is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Sizes {
    /// This level.
    One(i32),
    /// Those of a stroke this fine, or all: it has no curves.
    Any(i32),
}

/// How an outline changes while the shutter is open.
#[derive(Debug)]
struct Bent {
    /// Its lines at the shutter's start, its middle and end.
    cuts: [Arc<Cut>; 3],
    /// They are the same lines: each goes from where one has it to where the
    /// next does.
    alike: bool,
    /// How far (in its own space) it goes, and how far it is in the middle from
    /// halfway; none when that can't be told.
    goes: Option<[f64; 2]>,
}

/// A shape that is blurred.
#[derive(Debug)]
struct Soft {
    clock: u32,
    /// Of [`Canvas::shapes`].
    shape: u32,
    radius: Nums<'static, 1>,
    /// Its blur is sized and turned with it (`texture::OWN`).
    own: bool,
    /// Without a canvas, what moves it would move its blur.
    wide: bool,
}

/// Worked out per texel.
#[derive(Debug)]
struct Made {
    clock: u32,
    op: u32,
    /// Which kind (`made` in canvas_paint.slang); one color all over.
    kind: Option<u8>,
    moves: bool,
}

/// A picture put on a quad.
#[derive(Debug)]
struct Pin {
    clock: u32,
    /// Its node: of [`Canvas::ops`].
    op: u32,
    /// The canvas's input that shows it, laid out flat.
    picture: u32,
    /// Its corners change.
    moves: bool,
}

/// One of a canvas's inputs: a picture it shows.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    /// What of it the quads show that it is put on (none: it is put on none).
    pub on_quads: Option<ops::Rect>,
    /// From when to when it may show: before and after that every layer that has
    /// it is outside its window.
    pub shows: (f64, f64),
}

impl Input {
    fn new(on_quads: Option<ops::Rect>) -> Input {
        Input {
            on_quads,
            shows: (f64::INFINITY, f64::NEG_INFINITY),
        }
    }

    /// It may show in this time, too.
    fn may_show(&mut self, (from, to): (f64, f64)) {
        if from < to {
            self.shows = (self.shows.0.min(from), self.shows.1.max(to));
        }
    }
}

/// A scene drawn in one go.
#[derive(Debug)]
pub(crate) struct Canvas {
    pub inputs: Vec<Input>,
    steps: Vec<Step>,
    /// Timing chains; the first is none.
    clocks: Vec<Vec<Timing>>,
    moves: Vec<Move>,
    fades: Vec<Fade>,
    shapes: Vec<Shape>,
    softs: Vec<Soft>,
    made: Vec<Made>,
    pins: Vec<Pin>,
    ops: Vec<Op>,
    /// The steps that draw a part of a limb: which step, which limb; and per
    /// limb the first and the last of its steps.
    limbs: Vec<(u32, u32)>,
    spans: Vec<(u32, u32)>,
    /// The steps that draw what has no bounds of its own when it is not on a
    /// canvas (a blurred shape, a color or a gradient all over, nothing at all
    /// where a figure holds what it was not given, or a shape shown
    /// [often](Shape::often)); and how many of the transforms over each, the
    /// innermost first, move it before that.
    endless: Vec<(u32, u32)>,
    /// Transforms from a light over the canvas down to it, the outermost
    /// first: which of `moves`, on which clock.
    backs: Vec<Vec<(u32, u32)>>,
    /// When what is in it changes, on which clock. (Those transforms aren't.)
    changes: Vec<(u32, Changes)>,
    /// How many layers that are faded, masked or changed as one may be in one
    /// another, at most.
    scopes: usize,
}

impl Canvas {
    /// Whether nothing in it changes from `from` to `to` (film seconds).
    fn holds(&self, from: f64, to: f64) -> bool {
        let holds = |(clock, c): &(u32, Changes)| holds(&self.clocks[*clock as usize], c, from, to);
        self.changes.iter().all(holds)
    }

    /// Notes when the pictures in the steps from `i` to `to` may show, all of which
    /// do so from `on.0` to `on.1` at most.
    fn find_when(&mut self, mut i: usize, to: usize, on: (f64, f64)) {
        while i < to {
            let step = self.steps[i];
            i += 1;
            // (Up to `front` it shows what is in it outside its window, too: a
            // layer over another nothing, a mask its source, of two that are
            // made one the lower.)
            let (clock, front, end) = match step {
                Step::Shape(_) | Step::Soft(_) | Step::Made(_) => continue,
                Step::Picture(k) => {
                    self.inputs[k as usize].may_show(on);
                    continue;
                }
                Step::Pin(k) => {
                    self.inputs[self.pins[k as usize].picture as usize].may_show(on);
                    continue;
                }
                Step::Layer { clock, end, .. } | Step::Blend { clock, end, .. } => (clock, i as u32, end),
                Step::Mask { clock, matte, end, .. } => (clock, matte, end),
                Step::Both { clock, front, end, .. } => (clock, front, end),
                Step::Fade { end, .. }
                | Step::Move { end, .. }
                | Step::Change { end, .. }
                | Step::Light { end, .. } => (0, end, end),
            };
            let (from, past) = pushdown::window(&self.clocks[clock as usize]);
            // (A little longer: a clock in others rounds.)
            let inside = (on.0.max(from - 1e-3), on.1.min(past + 1e-3));
            self.find_when(i, front as usize, on);
            self.find_when(front as usize, end as usize, inside);
            i = end as usize;
        }
    }
}

// -------------------------------------------------------------- which nodes

/// The outline of a text's glyphs of one color, and that color if it is not the
/// text's own.
type Glyphs = (Arc<BezPath>, Option<[f32; 4]>);

/// How a node takes part in a canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Part {
    /// It doesn't: a picture.
    No,
    Path,
    /// Glyphs that stay as they are.
    Text,
    /// A blurred path.
    Soft,
    /// A canvas's picture on a quad.
    Pin,
    Made(Option<u8>),
    Over,
    Fade,
    Move,
    Blend(Blend),
    Mask(Matte),
    Change,
    Both,
    Light,
}

fn has(n: &Node, ports: &[&str]) -> bool {
    ports.iter().all(|p| n.inputs.contains_key(*p))
}

fn linear(n: &Node) -> bool {
    ops::text(n, "space").unwrap_or("linear") == "linear"
}

fn animated(n: &Node, k: &str) -> bool {
    n.params.get(k).is_some_and(Param::is_animated)
}

/// How node `n` takes part. (What says something wrong stays in the document,
/// so it is reported as ever.)
fn part(id: &str, n: &Node, fmt: &ultrafast_graph::Format) -> Part {
    // (It is no op of the plan's.)
    if n.op == TOON.name && has(n, &["source"]) {
        return Part::Light;
    }
    let Ok(def) = ops::resolve(id, n) else {
        return Part::No;
    };
    let packs = || {
        let mut v = Vec::new();
        ops::pack(def, id, n, fmt, 0.0, None, &mut v).is_ok()
    };
    let two = |a: &str, b: &str| has(n, &[a, b]) && packs();
    let one = || has(n, &["source"]) && packs();
    match def.name {
        "path" if packs() && n.inputs.is_empty() => Part::Path,
        "text" if packs() && n.inputs.is_empty() => Part::Text,
        "blur" if one() => Part::Soft,
        "corner_pin" if one() => Part::Pin,
        "solid" if packs() => Part::Made(None),
        "gradient" if packs() => Part::Made(Some(match def.func {
            "gradient_linear" => 0,
            "gradient_radial" => 1,
            _ => 2,
        })),
        "shape" if packs() => Part::Made(Some(SHAPE)),
        "checker" if packs() => Part::Made(Some(4)),
        "noise" if packs() => Part::Made(Some(5)),
        "over" if two("fg", "bg") => match linear(n) {
            true => Part::Over,
            false => Part::Both,
        },
        "opacity" if one() => Part::Fade,
        "transform" if one() => Part::Move,
        "blend" if two("fg", "bg") => match (linear(n), ops::text(n, "mode").unwrap_or("normal")) {
            (true, "normal") => Part::Over,
            (true, "multiply") => Part::Blend(Blend::Multiply),
            (true, "screen") => Part::Blend(Blend::Screen),
            (true, "add") => Part::Blend(Blend::Add),
            _ => Part::Both,
        },
        "composite" if two("fg", "bg") => match ops::text(n, "operator").unwrap_or("over") {
            "over" => Part::Over,
            "plus" => Part::Blend(Blend::Plus),
            _ => Part::Both,
        },
        "mask" if two("source", "matte") => Part::Mask(match ops::text(n, "mode").unwrap_or("alpha") {
            "alpha" => Matte::Alpha,
            "luma" => Matte::Luma,
            "luma_inverted" => Matte::NotLuma,
            _ => Matte::NotAlpha,
        }),
        "mix" if two("a", "b") => Part::Both,
        "adjust" | "levels" | "invert" | "tint" | "relight" | "threshold" | "crop" if one() => Part::Change,
        // (One that gives what is empty a color shows where nothing is.)
        "color_matrix" if one() && !animated(n, "matrix") && fills_nothing(n) => Part::Change,
        _ => Part::No,
    }
}

/// Whether the blur `n` can be drawn as part of its `source`, a path: its
/// spread is one all over, or sized and turned as the path itself is.
fn softens(n: &Node, source: &Node) -> bool {
    let has = |(_, own): &(&str, &str)| n.params.contains_key(*own);
    !texture::OWN.iter().any(has)
        || texture::OWN
            .iter()
            .all(|(k, own)| source.params.get(*k) == n.params.get(*own))
}

/// Whether a `color_matrix` leaves what is empty empty.
fn fills_nothing(n: &Node) -> bool {
    let at = |i: usize| {
        let v = n.params.get("matrix").and_then(|p| p.eval(0.0));
        v.and_then(|v| v.get(i).copied()).unwrap_or(0.0)
    };
    at(19) == 0.0
}

/// Whether what `n` makes of its source says nothing of that one's colors, but
/// where it is: no light on it is seen.
fn blind(n: &Node) -> bool {
    if n.op != "color_matrix" || animated(n, "matrix") {
        return false;
    }
    let m = n.params.get("matrix").and_then(|p| p.eval(0.0)).unwrap_or_default();
    m.len() >= 20 && (0..4).all(|r| (0..3).all(|c| m[r * 5 + c] == 0.0))
}

/// The function a change or a pair runs (canvas_paint.slang).
fn function(def: &ops::OpDef) -> u32 {
    match def.name {
        "adjust" => 0,
        "levels" => 1,
        "color_matrix" => 2,
        "invert" => 3,
        "tint" => 4,
        "relight" => 5,
        "threshold" => 6,
        "crop" => 7,
        "mask" => 0,
        "composite" => paint::COMPOSITE,
        "blend" => 2,
        "over" => 3,
        "mix" => paint::MIX,
        other => unreachable!("`{other}` is no change"),
    }
}

/// The inputs a node is made of here: (what is below, what is laid over it).
fn layers(p: Part) -> (&'static str, Option<&'static str>) {
    match p {
        Part::Over | Part::Blend(_) => ("bg", Some("fg")),
        Part::Mask(_) => ("source", Some("matte")),
        Part::Both => ("bg", Some("fg")),
        _ => ("source", None),
    }
}

fn below_and_front<'a>(n: &'a Node, p: Part) -> (&'a str, Option<&'a str>) {
    let (a, b) = match (n.op.as_str(), p) {
        ("mix", _) => ("a", Some("b")),
        _ => layers(p),
    };
    (&n.inputs[a], b.map(|b| n.inputs[b].as_str()))
}

fn leaf(p: Part) -> bool {
    matches!(
        p,
        Part::No | Part::Path | Part::Text | Part::Soft | Part::Pin | Part::Made(_)
    )
}

// ------------------------------------------------------------------ finding

/// What of a film whose picture is node `top` is no canvas's though it could be,
/// for no path is in it: its finishing looks, from there down to the last of
/// them, and all that lies under the lowest path. The looks are blended with all
/// of the picture or change it (grain, a grade; and what lies over one). A
/// kernel lays them over what the canvas shows, once a frame, as without
/// canvases: on the canvas what is below would be put aside for them at every
/// texel. What lies under all paths (a few gradients, a shader's light) is a
/// picture, which is kept while it stays as it is.
fn around(
    top: usize,
    parts: &[Part],
    all: &[Size],
    nodes: &[&Node],
    order: &[NodeId],
    index: &HashMap<&str, usize>,
) -> Vec<usize> {
    // Which nodes nothing moves (what they are made of comes first).
    let still = LazyCell::new(|| {
        let mut still = vec![false; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            still[i] = !animates(&order[i], n) && n.inputs.values().all(|s| still[index[s.as_str()]]);
        }
        still
    });
    let (mut over, mut last, mut looks) = (Vec::new(), 0, true);
    let mut at = top;
    if all[top].paths < MIN_PATHS {
        return over;
    }
    while !leaf(parts[at]) && !matches!(parts[at], Part::Move | Part::Light) {
        if all[at].paths == 0 {
            over.truncate(last);
            over.push(at);
            return over;
        }
        let look = !matches!(parts[at], Part::Over | Part::Fade);
        let (below, front) = below_and_front(nodes[at], parts[at]);
        if let Some(f) = front.map(|f| index[f]).filter(|_| looks) {
            // (What is made anew all over is a texture of the picture.)
            let texture = look && nodes[f].inputs.is_empty();
            looks = all[f].paths == 0 && (texture || still[f]);
        }
        if looks {
            over.push(at);
            if look {
                last = over.len();
            }
        }
        at = index[below];
    }
    over.truncate(last);
    over
}

/// The canvases of a laid-out document, which `flat` shows as nodes of their
/// own ([`ops::CANVAS`]) from then on.
pub(crate) fn take(flat: &mut Flat, fonts: &mut geom::Fonts, base: &Path) -> Vec<Arc<Canvas>> {
    if !worth(&flat.doc) {
        return Vec::new();
    }
    let Ok(order) = flat.doc.reachable_topo_order() else {
        // (Reported where the graph is planned.)
        return Vec::new();
    };
    let index: HashMap<&str, usize> = order.iter().enumerate().map(|(i, id)| (id.as_str(), i)).collect();
    let fmt = &flat.doc.format;
    let nodes: Vec<&Node> = order.iter().map(|id| &flat.doc.nodes[id]).collect();
    let mut parts: Vec<Part> = order.iter().zip(&nodes).map(|(id, n)| part(id, n, fmt)).collect();
    let mut texts: HashMap<usize, Vec<Glyphs>> = HashMap::new();
    for i in 0..order.len() {
        match parts[i] {
            Part::Text => match geom::text_at_rest(&order[i], nodes[i], fmt, fonts, base) {
                Some(all) => drop(texts.insert(i, all.into_iter().map(|(p, c)| (Arc::new(p), c)).collect())),
                None => parts[i] = Part::No,
            },
            // (What else a blur blurs is a picture.)
            Part::Soft => {
                let s = index[nodes[i].inputs["source"].as_str()];
                let one = match parts[s] {
                    Part::Path => true,
                    Part::Text => texts[&s].len() == 1,
                    _ => false,
                };
                if !one || !softens(nodes[i], nodes[s]) {
                    parts[i] = Part::No;
                }
            }
            // (One that shows all of its source as it lies there now and then,
            // or ever another part of it, is drawn on its own: where that is
            // read is known only where the quad is put.)
            Part::Pin => {
                let windowed = |c: &Vec<Timing>| c.iter().any(Timing::has_window);
                if animated(nodes[i], "source_rect") || flat.chains.get(&order[i]).is_some_and(windowed) {
                    parts[i] = Part::No;
                }
            }
            _ => {}
        }
    }
    // How many steps each comes to, how many paths, and how deep it is.
    let mut readers = vec![0usize; order.len()];
    for n in &nodes {
        for s in n.inputs.values() {
            readers[index[s.as_str()]] += 1;
        }
    }
    // How many paths a light over each would fall on, and which are under a
    // light, and which under none (or both, seen by several ways).
    let mut holds = vec![0usize; order.len()];
    for (i, n) in nodes.iter().enumerate() {
        holds[i] = light::lightable(n) as usize;
        for s in falls(n) {
            holds[i] = holds[i].saturating_add(holds[index[s.as_str()]]);
        }
    }
    let (mut lit, mut dark) = (vec![false; order.len()], vec![false; order.len()]);
    dark[order.len() - 1] = true;
    for (i, n) in nodes.iter().enumerate().rev() {
        let on = lit[i] || n.op == "toon";
        for (port, s) in &n.inputs {
            let s = index[s.as_str()];
            let falls = on && holds[s] > 0 && falls_by(n, port);
            lit[s] |= falls;
            dark[s] |= !falls || (dark[i] && n.op != "toon");
        }
    }
    let mut all: Vec<Size> = vec![Size::default(); order.len()];
    let mut most = usize::MAX;
    let mut looked = false;
    loop {
        for i in 0..order.len() {
            let steps = texts.get(&i).map_or(1, Vec::len);
            all[i] = Size {
                steps,
                one: steps == 1,
                paths: match parts[i] {
                    Part::Path | Part::Text | Part::Soft => 1,
                    // (What a light falls on in a picture is drawn on canvases,
                    // too, when the light is on one.)
                    Part::No | Part::Pin if lit[i] && holds[i] > 0 => {
                        falls(nodes[i]).fold(0, |n, s| all[index[s.as_str()]].paths.saturating_add(n))
                    }
                    _ => 0,
                },
                moves: match parts[i] {
                    Part::No => false,
                    Part::Made(None) => false,
                    _ => animates(&order[i], nodes[i]),
                },
                ..Default::default()
            };
            // (Of what is no canvas, a pin shows more than a flat picture
            // holds: an image's own texels, a gradient's every shade.)
            if parts[i] == Part::Pin {
                let s = index[nodes[i].inputs["source"].as_str()];
                let own = !leaf(parts[s]) && all[s].paths >= MIN_PATHS;
                let ready = match lit[i] && holds[s] > 0 {
                    true => parts[s] != Part::No && (own || !dark[i]),
                    false => own,
                };
                if !ready {
                    parts[i] = Part::No;
                }
            }
            if leaf(parts[i]) {
                continue;
            }
            let (below, front) = below_and_front(nodes[i], parts[i]);
            let (below, front) = (&all[index[below]], front.map(|f| &all[index[f]]));
            let fades = !matches!(Nums::of(nodes[i], "opacity", [1.0]), Nums::Always([1.0]));
            let mut size = Size::of(parts[i], fades, below, front);
            size.moves |= parts[i] == Part::Move && all[i].moves;
            // (Outside its window it is what is below in it, as that is.)
            size.blends |= below.blends
                && flat
                    .chains
                    .get(&order[i])
                    .is_some_and(|c| c.iter().any(Timing::has_window));
            match size.deep > DEEPEST || size.scopes > MOST_SCOPES || (readers[i] > 1 && size.steps > most) {
                true => parts[i] = Part::No,
                false => all[i] = size,
            }
        }
        if all.iter().any(|s| s.steps > MOST_STEPS) && most != SMALL {
            most = SMALL;
            continue;
        }
        if std::mem::replace(&mut looked, true) {
            break;
        }
        let around = around(index[flat.doc.output.as_str()], &parts, &all, &nodes, &order, &index);
        if around.is_empty() {
            break;
        }
        around.into_iter().for_each(|i| parts[i] = Part::No);
    }
    if limbs_apart(&order, &nodes, &parts, &index) {
        if std::env::var_os("ULTRAFAST_DEBUG_CANVAS").is_some() {
            eprintln!("no canvases: parts of a limb are in several pictures");
        }
        return Vec::new();
    }
    // Where canvases start: what is drawn to be shown, or for something that
    // is none. (Where a light falls on that, see [`Maker::lit_copy`].)
    let mut tops: Vec<usize> = Vec::new();
    let mut top = vec![false; order.len()];
    let mut start = |i: usize, tops: &mut Vec<usize>| {
        if !leaf(parts[i]) && all[i].paths >= MIN_PATHS && !std::mem::replace(&mut top[i], true) {
            tops.push(i);
        }
    };
    start(index[flat.doc.output.as_str()], &mut tops);
    for (i, n) in nodes.iter().enumerate() {
        if matches!(parts[i], Part::No | Part::Pin) && dark[i] && n.op != "toon" {
            n.inputs.values().for_each(|s| start(index[s.as_str()], &mut tops));
        }
    }
    let inside = |i: usize| match parts[i] {
        p if leaf(p) => None,
        // (Under another transform or light it is another picture.)
        Part::Move | Part::Light => None,
        p => {
            let (below, front) = below_and_front(nodes[i], p);
            Some((index[below], front.map(|f| index[f])))
        }
    };
    // How long (seconds) a node shows what it makes, and the longest that one does
    // which needs a canvas as a picture.
    let on = LazyCell::new(|| pushdown::on_screen(&flat.doc, &flat.chains));
    let long = |i: usize| {
        let open = flat
            .chains
            .get(&order[i])
            .map_or(pushdown::ALWAYS, |c| pushdown::window(c));
        let film = (open.0.max(0.0), open.1.min(fmt.duration));
        let all = on.get(&order[i]).map(|all| pushdown::within(all, film));
        all.into_iter().flatten().map(|(a, b)| b - a).sum::<f64>()
    };
    let needed = |top: usize| {
        let reads = |i: &usize| {
            let picture = matches!(parts[*i], Part::No | Part::Pin);
            picture && nodes[*i].inputs.values().any(|s| *s == order[top])
        };
        (0..order.len()).filter(reads).map(long).fold(0.0, f64::max)
    };
    // (One that is blurred for a moment is no picture for all of the film.)
    let shared = share(&mut tops, &all, inside, |top, scene| 2.0 * needed(top) >= long(scene));
    let mut apart = vec![false; order.len()];
    shared.into_iter().for_each(|i| apart[i] = true);
    if tops.is_empty() {
        return Vec::new();
    }
    let mut made = Vec::new();
    let mut plan = Making {
        todo: tops.into_iter().map(|t| (t, 0, order[t].clone())).collect(),
        ways: vec![(0, usize::MAX)],
        ..Default::default()
    };
    while let Some((t, root, name)) = plan.todo.pop_front() {
        let mut m = Maker {
            flat,
            order: &order,
            index: &index,
            nodes: &nodes,
            parts: &parts,
            texts: &texts,
            sizes: &all,
            holds: &holds,
            apart: &apart,
            top: t,
            canvas: Canvas {
                inputs: Vec::new(),
                steps: Vec::with_capacity(all[t].steps),
                clocks: vec![Vec::new()],
                moves: Vec::new(),
                fades: Vec::new(),
                shapes: Vec::new(),
                softs: Vec::new(),
                made: Vec::new(),
                pins: Vec::new(),
                ops: Vec::new(),
                limbs: Vec::new(),
                spans: Vec::new(),
                endless: Vec::new(),
                backs: Vec::new(),
                changes: Vec::new(),
                scopes: all[t].scopes,
            },
            number: made.len(),
            clocks: HashMap::new(),
            known: HashMap::new(),
            drawn: HashMap::new(),
            limbs: HashMap::new(),
            pictures: HashMap::new(),
            root,
            plan: &mut plan,
            inputs: Vec::new(),
            reads: Vec::new(),
            still: true,
            changes: BTreeMap::new(),
            over: false,
        };
        m.all(t);
        m.find_limbs();
        let Maker {
            mut canvas,
            inputs,
            reads,
            still,
            changes,
            ..
        } = m;
        canvas.changes = changes
            .into_iter()
            .map(|(clock, all)| (clock, Changes::of(all)))
            .collect();
        // (What goes on all the time is asked first.)
        canvas.changes.sort_by_key(|(_, c)| !c.is_always());
        canvas.inputs = reads.iter().map(|r| Input::new(*r)).collect();
        canvas.find_when(0, canvas.steps.len(), pushdown::ALWAYS);
        let mut params: BTreeMap<String, Param> = [(NUMBER.to_string(), Param::Number(made.len() as f64))].into();
        if still {
            params.insert(ops::STILL.into(), Param::Bool(true));
        }
        let mut one = t;
        while matches!(parts[one], Part::Move | Part::Light) {
            one = index[below_and_front(nodes[one], parts[one]).0];
        }
        if matches!(parts[one], Part::Path | Part::Text | Part::Soft) {
            params.insert(ALONE.into(), Param::Bool(true));
        }
        let port = |k: usize| format!("p{k:06}{}", if reads[k].is_some() { ON_QUADS } else { "" });
        for (k, r) in reads.iter().enumerate() {
            if let Some(r) = r {
                params.insert(port(k), Param::Vector(r.to_vec()));
            }
        }
        plan.added.push((
            name,
            Node {
                op: ops::CANVAS.name.into(),
                params,
                inputs: inputs.into_iter().enumerate().map(|(k, id)| (port(k), id)).collect(),
                ..Default::default()
            },
            None,
        ));
        made.push(canvas);
    }
    stamped(&plan, &parts, &mut made);
    // (Whose clock each has is asked before any is put in: a scene that is a canvas
    // now has none any more, and others are placed as it was.)
    let clocks: Vec<Option<Vec<Timing>>> = plan
        .added
        .iter()
        .map(|(_, _, clock)| flat.chains.get(clock.as_ref()?).cloned())
        .collect();
    for ((id, n, _), clock) in plan.added.into_iter().zip(clocks) {
        match clock {
            Some(c) => flat.chains.insert(id.clone(), c),
            None => flat.chains.remove(&id),
        };
        flat.doc.nodes.insert(id, n);
    }
    // What nothing shows any more goes.
    if let Ok(left) = flat.doc.reachable_topo_order() {
        let left: std::collections::HashSet<NodeId> = left.into_iter().collect();
        flat.doc.nodes.retain(|id, _| left.contains(id));
        flat.chains.retain(|id, _| left.contains(id));
    }
    made.into_iter().map(Arc::new).collect()
}

/// Notes the shapes shown [often](Shape::often) on the canvases `made`.
/// Without those a shape would be drawn once for each transform over it, up to
/// [`pushdown::MAX_COPIES`] at once.
fn stamped(plan: &Making, parts: &[Part], made: &mut [Canvas]) {
    let mut unlit = plan.unlit.clone();
    unlit.sort_by_key(|u| u.node);
    let many = |u: &[Unlit]| u.len() > pushdown::MAX_COPIES;
    let mut todo: Vec<(u32, Vec<Unlit>)> = unlit
        .chunk_by(|a, b| a.node == b.node)
        .filter(|u| many(u))
        .map(|u| (0, u.to_vec()))
        .collect();
    if todo.is_empty() {
        return;
    }
    // The light over each way: under each one a transform is another.
    let mut light = vec![usize::MAX; plan.ways.len()];
    for (w, &(up, i)) in plan.ways.iter().enumerate().skip(1) {
        light[w] = if parts[i] == Part::Light { i } else { light[up] };
    }
    // From the shape up, by the nearest transform: those that show the same.
    while let Some((past, uses)) = todo.pop() {
        let mut by: BTreeMap<(usize, usize), (Vec<Unlit>, pushdown::Spans)> = BTreeMap::new();
        let mut bare = 0;
        for mut u in uses {
            while u.way != 0 && parts[plan.ways[u.way].1] == Part::Light {
                u.way = plan.ways[u.way].0;
            }
            if u.way == 0 {
                bare += 1;
                continue;
            }
            let (up, t) = plan.ways[u.way];
            let (uses, spans) = by.entry((t, light[u.way])).or_default();
            spans.push(u.on);
            uses.push(Unlit { way: up, ..u });
        }
        by.values_mut().for_each(|(_, s)| pushdown::join(s, &[]));
        let spans: Vec<&pushdown::Spans> = by.values().map(|(_, s)| s).collect();
        let often = match by.len() + bare > pushdown::MAX_COPIES {
            true => pushdown::crowded(&spans),
            false => vec![false; by.len()],
        };
        for ((uses, _), often) in by.into_values().zip(often) {
            if !often {
                if many(&uses) {
                    todo.push((past + 1, uses));
                }
                continue;
            }
            for u in uses {
                let c = &mut made[u.canvas];
                for i in u.step..u.step + u.steps {
                    if let Step::Shape(k) = c.steps[i as usize] {
                        c.shapes[k as usize].often = true;
                    }
                    c.endless.push((i, past));
                }
            }
        }
    }
    made.iter_mut().for_each(|c| c.endless.sort_unstable());
}

/// Where several canvases show the same scene and each only finishes it in a
/// way of its own (one its glow, one all of it), the scene becomes the canvas:
/// it is drawn once, and what finishes it stays in the document. So does one
/// that some canvas shows with more (a film its shots, and captions over them;
/// and each shot has a glow): that one shows its picture. Returns the scenes
/// that others show so. `inside`: what a node is made of, if that is on the
/// frame just where the node is. `mostly`: whether the first of two is needed as
/// a picture for most of the time that the second shows.
fn share(
    tops: &mut Vec<usize>,
    all: &[Size],
    inside: impl Fn(usize) -> Option<(usize, Option<usize>)>,
    mostly: impl Fn(usize, usize) -> bool,
) -> Vec<usize> {
    // From a canvas down to where its paths part, past what neither has paths
    // nor moves.
    let down = |top: usize| {
        let mut way = vec![top];
        let mut at = top;
        while let Some((below, front)) = inside(at) {
            let plain = |i: usize| all[i].paths == 0 && !all[i].moves;
            at = match front {
                None => below,
                Some(f) if plain(f) => below,
                Some(f) if plain(below) => f,
                Some(_) => break,
            };
            way.push(at);
        }
        way
    };
    let once = |tops: &mut Vec<usize>| {
        let mut seen = std::collections::HashSet::new();
        tops.retain(|t| seen.insert(*t));
    };
    let ways: Vec<Vec<usize>> = tops.iter().map(|&t| down(t)).collect();
    let mut met: HashMap<usize, usize> = HashMap::new();
    for i in ways.iter().flatten() {
        *met.entry(*i).or_default() += 1;
    }
    let of = |way: &Vec<usize>| way.iter().copied().find(|i| met[i] > 1 && all[*i].steps > SMALL);
    *tops = ways.iter().map(|w| of(w).unwrap_or(w[0])).collect();
    once(tops);
    // How many canvases each node would be drawn on.
    let (mut on, mut last) = (vec![0u32; all.len()], vec![usize::MAX; all.len()]);
    for &t in tops.iter() {
        let mut todo = vec![t];
        while let Some(i) = todo.pop() {
            if std::mem::replace(&mut last[i], t) != t {
                on[i] += 1;
                todo.extend(
                    inside(i)
                        .into_iter()
                        .flat_map(|(below, front)| front.into_iter().chain([below])),
                );
            }
        }
    }
    let mut shared = Vec::new();
    for t in tops.iter_mut() {
        let scene = down(*t).into_iter().find(|&i| on[i] > 1 && all[i].steps > SMALL);
        if let Some(i) = scene.filter(|&i| mostly(*t, i)) {
            shared.push(i);
            *t = i;
        }
    }
    once(tops);
    shared
}

/// What a node comes to on a canvas.
#[derive(Debug, Clone, Copy, Default)]
struct Size {
    steps: usize,
    paths: usize,
    /// How many layers are inside one another, and how many of those are
    /// scopes.
    deep: usize,
    scopes: usize,
    /// It is one layer: faded, it is no scope.
    one: bool,
    /// Some of it is blended with what lies below it: a layer of it is one of
    /// its own.
    blends: bool,
    /// Something of it but its pictures may move.
    moves: bool,
}

impl Size {
    /// Of a node that is part `p`, from what is below and what is laid over
    /// that. `fades`: its opacity may be other than 1.
    fn of(p: Part, fades: bool, below: &Size, front: Option<&Size>) -> Size {
        // (A long way down through backgrounds is no depth.)
        let over = matches!(p, Part::Over | Part::Blend(_));
        // Whether it puts a scope around what is below, and how many around the
        // front: those the walk through its steps (eval.rs) may come to, as
        // most layers are laid straight over what is below them.
        let faded = |of: &Size| fades && !of.one;
        let (s, f) = match p {
            Part::Over => (false, front.map_or(0, |f| (f.blends || faded(f)) as usize)),
            Part::Blend(_) => (false, 1),
            Part::Fade => (faded(below), 0),
            Part::Change => (true, 0),
            Part::Mask(_) | Part::Both => (true, 2),
            _ => (false, 0),
        };
        let mut size = Size {
            steps: below.steps.saturating_add(1),
            paths: below.paths,
            deep: below.deep + !over as usize,
            scopes: below.scopes + s as usize,
            one: below.one && matches!(p, Part::Fade | Part::Move | Part::Light),
            blends: match p {
                Part::Blend(_) => true,
                Part::Mask(_) | Part::Both | Part::Change => false,
                _ => below.blends,
            },
            moves: below.moves,
        };
        if let Some(front) = front {
            size.steps = size.steps.saturating_add(front.steps);
            size.paths = size.paths.saturating_add(front.paths);
            size.deep = size.deep.max(front.deep + 1);
            size.scopes = size.scopes.max(front.scopes + f);
            size.moves |= front.moves;
        }
        size
    }
}

/// Interned things of a node.
#[derive(Default, Clone, Copy)]
struct Known {
    clock: Option<u32>,
    what: Option<u32>,
}

/// Whether a light on `n` falls on what it reads by `port`.
fn falls_by(n: &Node, port: &str) -> bool {
    light::shows(&n.op, port) && !blind(n)
}

/// Whether a light falls on parts of a limb of which some are in a picture (one
/// on a quad, say, or a blurred one) and the others aren't, or in another: what
/// it makes of each goes by the whole limb, and a canvas knows its own parts.
fn limbs_apart(order: &[NodeId], nodes: &[&Node], parts: &[Part], index: &HashMap<&str, usize>) -> bool {
    let mut limbs: HashMap<[String; 2], Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate().filter(|(_, n)| light::lightable(n)) {
        if let Some(limb) = light::limb_of(&order[i], n) {
            limbs.entry(limb).or_default().push(i);
        }
    }
    let of: HashMap<usize, usize> = limbs
        .values()
        .filter(|paths| paths.len() > 1)
        .enumerate()
        .flat_map(|(k, paths)| paths.iter().map(move |&i| (i, k)))
        .collect();
    if of.is_empty() {
        return false;
    }
    let mut has = vec![false; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        has[i] = of.contains_key(&i) || falls(n).any(|s| has[index[s.as_str()]]);
    }
    for (l, light) in nodes
        .iter()
        .enumerate()
        .filter(|(l, _)| parts[*l] == Part::Light && has[*l])
    {
        // Which parts of each limb are in which picture (`MAX`: in none).
        let mut found: HashMap<usize, HashMap<usize, Vec<usize>>> = HashMap::new();
        let mut seen = std::collections::HashSet::new();
        let mut todo = vec![(index[light.inputs["source"].as_str()], usize::MAX)];
        while let Some((i, picture)) = todo.pop() {
            if !has[i] || i == l || !seen.insert((i, picture)) {
                continue;
            }
            if let Some(&limb) = of.get(&i) {
                found.entry(limb).or_default().entry(picture).or_default().push(i);
            }
            // (Below another light, that one's.)
            if parts[i] == Part::Light {
                continue;
            }
            let apart = matches!(parts[i], Part::No | Part::Soft | Part::Pin);
            todo.extend(falls(nodes[i]).map(|s| {
                let s = index[s.as_str()];
                (s, if apart { s } else { picture })
            }));
        }
        let all = |by: &HashMap<usize, Vec<usize>>| {
            let mut all: Vec<usize> = by.values().flatten().copied().collect();
            all.sort_unstable();
            all.dedup();
            all.len()
        };
        if found
            .values()
            .any(|by| by.len() > 1 && by.values().any(|v| v.len() < all(by)))
        {
            return true;
        }
    }
    false
}

/// The inputs of `n` that a light on it falls on.
fn falls(n: &Node) -> impl Iterator<Item = &NodeId> {
    n.inputs.iter().filter(|(port, _)| falls_by(n, port)).map(|(_, s)| s)
}

/// The canvases of a document being made.
#[derive(Default)]
struct Making {
    /// Those still to be made: of which node, by which way from the light that
    /// falls on it (0: none does), and what it is called.
    todo: std::collections::VecDeque<(usize, usize, NodeId)>,
    /// Those lights fall on, by node and way; and the copies of what is read
    /// from such.
    lit: HashMap<(usize, usize), NodeId>,
    copies: HashMap<(usize, usize), NodeId>,
    /// Ways through transforms and lights to a node: the one before, the node.
    ways: Vec<(usize, usize)>,
    way_ids: HashMap<(usize, usize), usize>,
    /// Nodes to put in the document, each with whose clock it is on.
    added: Vec<(NodeId, Node, Option<NodeId>)>,
    /// Where shapes are drawn that no light falls on.
    unlit: Vec<Unlit>,
    /// The outlines that change, by node: canvases that show the same thing (a
    /// figure, and the shadow it casts) cut them once.
    change: HashMap<usize, Arc<Outline>>,
}

/// Where a shape is drawn that no light falls on.
#[derive(Debug, Clone, Copy)]
struct Unlit {
    node: usize,
    /// The way to it.
    way: usize,
    canvas: usize,
    /// The first step that draws it, and how many do.
    step: u32,
    steps: u32,
    /// When it shows.
    on: (f64, f64),
}

/// One canvas being made.
struct Maker<'a> {
    flat: &'a Flat,
    order: &'a [NodeId],
    index: &'a HashMap<&'a str, usize>,
    nodes: &'a [&'a Node],
    parts: &'a [Part],
    texts: &'a HashMap<usize, Vec<Glyphs>>,
    sizes: &'a [Size],
    /// How many paths a light over a node falls on.
    holds: &'a [usize],
    /// The scenes that are canvases of their own: see [`share`].
    apart: &'a [bool],
    /// The node the canvas starts at.
    top: usize,
    canvas: Canvas,
    number: usize,
    /// Clocks by their contents.
    clocks: HashMap<Vec<u64>, u32>,
    /// Per node: its clock, and where it is in the canvas's lists.
    known: HashMap<usize, Known>,
    /// Paths by their node (the first of a text's), and `shape`s that are drawn
    /// as paths, where they are lit.
    drawn: HashMap<usize, u32>,
    limbs: HashMap<[String; 2], u32>,
    /// Pictures, by their node, the way to it from the light that falls on it
    /// (0: none does), the transforms over it on this canvas, and whether it
    /// is put on quads.
    pictures: HashMap<Pictured, u32>,
    /// The way from its light to the canvas.
    root: usize,
    plan: &'a mut Making,
    inputs: Vec<NodeId>,
    /// Per input that is put on quads, what of it they show (x0, y0, x1, y1).
    /// (The plan reads it as a param by the input's name.)
    reads: Vec<Option<ops::Rect>>,
    /// Nothing of it changes.
    still: bool,
    /// When what is in it changes, by clock, and whether what is asked for now is
    /// over it.
    changes: BTreeMap<u32, Vec<Changes>>,
    over: bool,
}

/// Which picture: see [`Maker::pictures`].
type Pictured = (usize, usize, Vec<usize>, bool);

impl Maker<'_> {
    fn clock(&mut self, i: usize) -> u32 {
        if let Some(c) = self.known.get(&i).and_then(|k| k.clock) {
            return c;
        }
        // (Asked once for every node of it.)
        let n = self.nodes[i];
        let chain = self
            .flat
            .chains
            .get(&self.order[i])
            .map(Vec::as_slice)
            .unwrap_or_default();
        let still = !n.is_animated() && !chain.iter().any(Timing::has_window);
        self.still &= still;
        let c = match chain.is_empty() {
            true => 0,
            false => {
                let mut bits = Vec::with_capacity(chain.len() * 7);
                for t in chain {
                    let o = |v: Option<f64>| v.map_or(u64::MAX, f64::to_bits);
                    bits.extend([
                        o(t.in_point),
                        o(t.out_point),
                        t.offset.to_bits(),
                        t.speed.to_bits(),
                        o(t.loop_duration),
                        o(t.span.map(|s| s.0)),
                        o(t.span.map(|s| s.1)),
                    ]);
                }
                let list = &mut self.canvas.clocks;
                *self.clocks.entry(bits).or_insert_with(|| {
                    list.push(chain.to_vec());
                    list.len() as u32 - 1
                })
            }
        };
        self.known.entry(i).or_default().clock = Some(c);
        if !(still || self.over) {
            self.changes.entry(c).or_default().push(n.changes());
        }
        c
    }

    /// What light `i` says by itself: one that flickers never stands still.
    fn flickers(&mut self, i: usize, clock: u32) {
        if self.nodes[i].params.contains_key("flicker") {
            self.still = false;
            self.changes.entry(clock).or_default().push(Changes::always());
        }
    }

    /// Where node `i` is in one of the canvas's lists, put there now if it is
    /// not.
    fn what(&mut self, i: usize, make: impl FnOnce(&mut Self) -> u32) -> u32 {
        if let Some(w) = self.known.get(&i).and_then(|k| k.what) {
            return w;
        }
        let w = make(self);
        self.known.entry(i).or_default().what = Some(w);
        w
    }

    fn op(&mut self, i: usize) -> u32 {
        self.what(i, |m| {
            let n = m.nodes[i];
            let def = match n.op.as_str() {
                "toon" => &TOON,
                _ => ops::resolve(&m.order[i], n).expect("looked at before"),
            };
            m.canvas.ops.push(Op {
                id: m.order[i].clone(),
                def,
                node: Arc::new(n.clone()),
                changes: n.is_animated(),
                edges: matches!(def.name, "crop" | "threshold") && animates(&m.order[i], n),
            });
            m.canvas.ops.len() as u32 - 1
        })
    }

    fn fade(&mut self, i: usize) -> u32 {
        self.what(i, |m| {
            m.canvas.fades.push(Fade::of(m.nodes[i]));
            m.canvas.fades.len() as u32 - 1
        })
    }

    fn way(&mut self, from: usize, i: usize) -> usize {
        let Making { ways, way_ids, .. } = &mut *self.plan;
        *way_ids.entry((from, i)).or_insert_with(|| {
            ways.push((from, i));
            ways.len() - 1
        })
    }

    /// The transforms on the way from `from` down to `to` (none: all from its
    /// light, which comes with them), the outermost first.
    fn between(&self, from: Option<usize>, to: usize) -> (Option<usize>, Vec<usize>) {
        let (mut w, mut moves, mut light) = (to, Vec::new(), None);
        while w != 0 && from != Some(w) && light.is_none() {
            let (up, i) = self.plan.ways[w];
            match self.parts[i] {
                Part::Light if from.is_some() => {}
                Part::Light => light = Some(i),
                _ => moves.push(i),
            }
            w = up;
        }
        moves.reverse();
        (light, moves)
    }

    /// All steps of the canvas that starts at node `t`.
    fn all(&mut self, t: usize) {
        let (Some(light), moves) = self.between(None, self.root) else {
            return self.emit(t, 0, false);
        };
        let clock = self.clock(light);
        self.flickers(light, clock);
        let what = self.op(light);
        self.over = true;
        let back: Vec<(u32, u32)> = moves.iter().map(|&m| (self.moved(m), self.clock(m))).collect();
        self.over = false;
        let back = match back.is_empty() {
            true => NONE,
            false => {
                self.canvas.backs.push(back);
                self.canvas.backs.len() as u32 - 1
            }
        };
        self.canvas.steps.push(Step::Shape(0));
        self.emit(t, self.root, true);
        let end = self.canvas.steps.len() as u32;
        self.canvas.steps[0] = Step::Light { clock, what, back, end };
    }

    /// Transform `i`, in the canvas's list.
    fn moved(&mut self, i: usize) -> u32 {
        self.what(i, |m| {
            m.canvas.moves.push(Move::of(m.nodes[i], &m.flat.doc.format));
            m.canvas.moves.len() as u32 - 1
        })
    }

    /// How node `i` takes part, reached by `way`. (What another canvas draws as it
    /// is here is a picture.)
    fn part(&self, i: usize, way: usize, lit: bool) -> Part {
        let as_it_is = i != self.top && (self.root, way, lit) == (0, 0, false);
        match self.apart[i] && as_it_is {
            true => Part::No,
            false => self.parts[i],
        }
    }

    /// The steps of node `i`, reached by `way`. `lit`: a light shines on it.
    fn emit(&mut self, i: usize, way: usize, lit: bool) {
        // Down through the backgrounds: there can be thousands.
        let mut above: Vec<usize> = Vec::new();
        let mut at = i;
        while matches!(self.part(at, way, lit), Part::Over | Part::Blend(_)) {
            above.push(at);
            at = self.index[self.nodes[at].inputs["bg"].as_str()];
        }
        self.base(at, way, lit);
        for o in above.into_iter().rev() {
            let clock = self.clock(o);
            let fade = self.fade(o);
            let start = self.canvas.steps.len();
            self.canvas.steps.push(Step::Shape(0));
            let fg = self.index[self.nodes[o].inputs["fg"].as_str()];
            self.emit(fg, way, lit);
            let end = self.canvas.steps.len() as u32;
            let apart = self.sizes[fg].blends && self.part(fg, way, lit) != Part::No;
            self.canvas.steps[start] = match self.parts[o] {
                Part::Blend(how) => Step::Blend { clock, fade, how, end },
                _ => Step::Layer {
                    clock,
                    fade,
                    apart,
                    end,
                },
            };
        }
    }

    /// The steps of a node that is no layer over another.
    fn base(&mut self, i: usize, way: usize, lit: bool) {
        let n = self.nodes[i];
        let p = self.part(i, way, lit);
        let start = self.canvas.steps.len();
        match p {
            Part::Over | Part::Blend(_) => unreachable!("taken apart"),
            Part::No => {
                let k = self.picture(i, way, lit);
                self.canvas.steps.push(Step::Picture(k));
                return;
            }
            Part::Path => {
                let k = self.shape(i, false);
                if !(lit && light::lightable(n)) {
                    self.unlit(i, way, 1);
                }
                self.canvas.steps.push(Step::Shape(k));
                return;
            }
            Part::Text => {
                let first = self.shape(i, false);
                let all = first..first + self.texts[&i].len() as u32;
                self.unlit(i, way, all.len() as u32);
                self.canvas.steps.extend(all.map(Step::Shape));
                return;
            }
            Part::Soft => {
                let s = self.index[n.inputs["source"].as_str()];
                // (What a light falls on is lit, then blurred.)
                if lit && light::lightable(self.nodes[s]) {
                    let k = self.picture(i, way, lit);
                    self.canvas.steps.push(Step::Picture(k));
                    return;
                }
                let shape = self.shape(s, false);
                let clock = self.clock(i);
                let k = self.what(i, |m| {
                    m.canvas.softs.push(Soft {
                        clock,
                        shape,
                        radius: Nums::of(n, "radius", [8.0]).owned(),
                        own: texture::OWN.iter().any(|(_, own)| n.params.contains_key(*own)),
                        wide: pushdown::wide(n),
                    });
                    m.canvas.softs.len() as u32 - 1
                });
                self.canvas.steps.push(Step::Soft(k));
                return;
            }
            Part::Pin => {
                let clock = self.clock(i);
                let op = self.op(i);
                let picture = self.flat(i, way, lit);
                let moves = animated(n, "corners") || animated(n, "source_rect");
                self.canvas.pins.push(Pin {
                    clock,
                    op,
                    picture,
                    moves,
                });
                self.canvas.steps.push(Step::Pin(self.canvas.pins.len() as u32 - 1));
                return;
            }
            // (A lit shape is a path.)
            Part::Made(Some(SHAPE)) if lit && light::lightable(n) => {
                let k = self.shape(i, true);
                self.canvas.steps.push(Step::Shape(k));
                return;
            }
            Part::Made(kind) => {
                let clock = self.clock(i);
                let op = self.op(i);
                let moves = animates(&self.order[i], n);
                self.canvas.made.push(Made { clock, op, kind, moves });
                self.canvas.steps.push(Step::Made(self.canvas.made.len() as u32 - 1));
                return;
            }
            _ => {}
        }
        let clock = self.clock(i);
        let (below, front) = below_and_front(n, p);
        let below = self.index[below];
        let front = front.map(|f| self.index[f]);
        self.canvas.steps.push(Step::Shape(0));
        let step = match p {
            Part::Fade => {
                let fade = self.fade(i);
                self.emit(below, way, lit);
                Step::Fade {
                    clock,
                    fade,
                    end: self.canvas.steps.len() as u32,
                }
            }
            Part::Move => {
                let what = self.moved(i);
                let way = self.way(way, i);
                self.emit(below, way, lit);
                Step::Move {
                    clock,
                    what,
                    end: self.canvas.steps.len() as u32,
                }
            }
            Part::Light => {
                self.flickers(i, clock);
                let what = self.op(i);
                let way = self.way(way, i);
                self.emit(below, way, true);
                Step::Light {
                    clock,
                    what,
                    back: NONE,
                    end: self.canvas.steps.len() as u32,
                }
            }
            Part::Change => {
                let what = self.op(i);
                self.emit(below, way, lit && !blind(n));
                Step::Change {
                    clock,
                    what,
                    end: self.canvas.steps.len() as u32,
                }
            }
            Part::Mask(how) => {
                self.emit(below, way, lit);
                let matte = self.canvas.steps.len() as u32;
                // (What a matte is made of is not seen: it is not lit.)
                self.emit(front.expect("a matte"), way, false);
                Step::Mask {
                    clock,
                    how,
                    matte,
                    end: self.canvas.steps.len() as u32,
                }
            }
            Part::Both => {
                let what = self.op(i);
                self.emit(below, way, lit);
                let at = self.canvas.steps.len() as u32;
                self.emit(front.expect("two layers"), way, lit);
                Step::Both {
                    clock,
                    what,
                    front: at,
                    end: self.canvas.steps.len() as u32,
                }
            }
            _ => unreachable!("a leaf"),
        };
        self.canvas.steps[start] = step;
    }

    /// Notes that the next `steps` draw node `i`, unlit.
    fn unlit(&mut self, i: usize, way: usize, steps: u32) {
        let clock = self.clock(i);
        // (A shot shows for as long as its place in its sequence.)
        let mut on = pushdown::window(&self.canvas.clocks[clock as usize]);
        if let [t, ..] = self.canvas.clocks[clock as usize][..]
            && let Some((a, b)) = t.span
        {
            on = (on.0.max(a), on.1.min(b));
        }
        self.plan.unlit.push(Unlit {
            node: i,
            way,
            canvas: self.number,
            step: self.canvas.steps.len() as u32,
            steps,
            on,
        });
    }

    /// Notes where the parts of each limb are drawn, and what has no bounds.
    fn find_limbs(&mut self) {
        let c = &mut self.canvas;
        let endless = |s: &Step| match *s {
            Step::Soft(k) => c.softs[k as usize].wide,
            Step::Picture(_) => true,
            Step::Made(k) => c.made[k as usize].kind != Some(SHAPE),
            _ => false,
        };
        let all = (0..c.steps.len() as u32).filter(|&i| endless(&c.steps[i as usize]));
        c.endless = all.map(|i| (i, 0)).collect();
        c.spans = vec![(u32::MAX, 0); self.limbs.len()];
        for (i, s) in c.steps.iter().enumerate() {
            let Step::Shape(k) = s else { continue };
            if let Some(l) = c.shapes[*k as usize].lit.as_ref().and_then(|o| o.limb) {
                c.limbs.push((i as u32, l));
                let span = &mut c.spans[l as usize];
                *span = (span.0.min(i as u32), i as u32);
            }
        }
    }

    /// The picture of node `i` as it is seen at the end of `way`: its
    /// transforms go into the document, over it. `lit`: a light shines on it.
    fn picture(&mut self, i: usize, way: usize, lit: bool) -> u32 {
        let from = match lit && self.holds[i] > 0 {
            true => self.shone(way),
            false => 0,
        };
        let moves = self.between(Some(self.root), way).1;
        let key = (i, from, moves, false);
        if let Some(k) = self.pictures.get(&key) {
            return *k;
        }
        let mut id = match from {
            0 => self.order[i].clone(),
            _ => self.lit_copy(i, from),
        };
        // (Innermost first.)
        for (n, &t) in key.2.iter().rev().enumerate() {
            let mut node = self.nodes[t].clone();
            node.inputs = [("source".to_string(), id)].into();
            id = format!("{}#c{}.{}.{n}", self.order[t], self.number, self.inputs.len());
            self.plan.added.push((id.clone(), node, Some(self.order[t].clone())));
        }
        self.reads.push(None);
        self.input(key, id)
    }

    fn input(&mut self, key: Pictured, id: NodeId) -> u32 {
        self.inputs.push(id);
        let k = self.inputs.len() as u32 - 1;
        self.pictures.insert(key, k);
        k
    }

    /// The picture of what pin `i` at the end of `way` puts on its quad, as it
    /// is laid out. `lit`: a light shines on it (as it falls on the quad's
    /// plane: the transforms over the pin count, what it does itself doesn't).
    fn flat(&mut self, i: usize, way: usize, lit: bool) -> u32 {
        let n = self.nodes[i];
        let s = self.index[n.inputs["source"].as_str()];
        let from = match lit && self.holds[s] > 0 {
            true => self.shone(way),
            false => 0,
        };
        let [x, y, w, h] = ops::pinned_rect(n, &self.flat.doc.format, 0.0);
        let read = [x.min(x + w), y.min(y + h), x.max(x + w), y.max(y + h)];
        let key = (s, from, Vec::new(), true);
        if let Some(&k) = self.pictures.get(&key) {
            let r = &mut self.reads[k as usize];
            *r = r.map(|r| ops::union(r, read));
            return k;
        }
        let id = match (from, self.parts[s]) {
            (0, _) => self.order[s].clone(),
            (_, Part::No | Part::Soft | Part::Pin) => self.lit_copy(s, from),
            _ => self.on_its_own(s, from),
        };
        self.reads.push(Some(read));
        self.input(key, id)
    }

    /// `way` from the light on that falls there.
    fn shone(&mut self, way: usize) -> usize {
        let (light, moves) = self.between(None, way);
        let start = self.way(0, light.expect("a light"));
        moves.into_iter().fold(start, |w, i| self.way(w, i))
    }

    /// A copy of node `i`, a picture, for the light at the start of `way`: what
    /// that falls on in it is drawn on canvases of their own.
    fn lit_copy(&mut self, i: usize, way: usize) -> NodeId {
        if let Some(id) = self.plan.copies.get(&(i, way)) {
            return id.clone();
        }
        let id = format!("{}#l{}", self.order[i], self.plan.copies.len());
        self.plan.copies.insert((i, way), id.clone());
        let mut n = self.nodes[i].clone();
        for (port, s) in &mut n.inputs {
            let k = self.index[s.as_str()];
            if !falls_by(self.nodes[i], port) || self.holds[k] == 0 {
                continue;
            }
            *s = match self.parts[k] {
                Part::No | Part::Soft | Part::Pin => self.lit_copy(k, way),
                _ => self.on_its_own(k, way),
            };
        }
        self.plan.added.push((id.clone(), n, Some(self.order[i].clone())));
        id
    }

    /// The canvas of node `i` alone, for the light at the start of `way`.
    fn on_its_own(&mut self, i: usize, way: usize) -> NodeId {
        let Making { lit, todo, .. } = &mut *self.plan;
        let name = format!("{}#t{}", self.order[i], lit.len());
        let id = lit.entry((i, way)).or_insert_with(|| {
            todo.push_back((i, way, name.clone()));
            name
        });
        id.clone()
    }

    /// The outline of node `i`; `shape`: it is a `shape` drawn as a path.
    fn shape(&mut self, i: usize, shape: bool) -> u32 {
        if let Some(k) = self.drawn.get(&i) {
            return *k;
        }
        let k = match self.texts.get(&i) {
            Some(glyphs) => self.text(i, glyphs),
            None => self.path(i, shape),
        };
        self.drawn.insert(i, k);
        k
    }

    /// The outlines of the text `i`, one per color: the first of them.
    fn text(&mut self, i: usize, glyphs: &[Glyphs]) -> u32 {
        let first = self.canvas.shapes.len() as u32;
        let id = &self.order[i];
        let clock = self.clock(i);
        let n = Arc::new(self.nodes[i].clone());
        let place = geom::Placement::of_path(&n).map(geom::Placement::owned);
        let still = place.as_ref().filter(|p| !p.changes()).map(|p| p.at(0.0));
        let fixed = !["color", "opacity"].iter().any(|k| animated(&n, k));
        for (path, tint) in glyphs {
            let color = fixed
                .then(|| painted(id, &n, &self.flat.doc.format, 0.0, *tint))
                .and_then(Result::ok);
            self.canvas.shapes.push(Shape {
                id: id.clone(),
                clock,
                outline: Arc::new(Outline {
                    node: n.clone(),
                    glyphs: Some(path.clone()),
                    still: true,
                    hangs: None,
                    stroked: false,
                    large: OnceLock::new(),
                    kept: Default::default(),
                }),
                place: place.clone(),
                still,
                moves: animates(id, &n),
                often: false,
                color,
                tint: *tint,
                even_odd: ops::text(&n, "fill_rule") == Some("evenodd"),
                lightable: false,
                lit: None,
                node: color.is_none().then(|| n.clone()),
                textured: false,
            });
        }
        first
    }

    fn path(&mut self, i: usize, shape: bool) -> u32 {
        {
            let m = self;
            let id = &m.order[i];
            let mut n = m.nodes[i].clone();
            if shape {
                light::as_path(&mut n);
            }
            let clock = m.clock(i);
            let fmt = &m.flat.doc.format;
            let lightable = light::lightable(&n);
            let own = lightable.then(|| {
                let width = |k: &str| n.params.contains_key(k).then(|| Nums::of(&n, k, [0.0]).owned());
                let next = m.limbs.len() as u32;
                Own {
                    widths: [width("lit_width"), width("shade_width")],
                    tones: light::Own::of(&n),
                    warm: light::warm(&n),
                    limb: light::limb_of(id, &n).map(|limb| *m.limbs.entry(limb).or_insert(next)),
                }
            });
            let says =
                |o: &Own| o.limb.is_some() || o.tones.is_some() || o.warm || o.widths.iter().any(Option::is_some);
            let own = own.filter(says);
            let place = geom::Placement::of_path(&n).map(geom::Placement::owned);
            let still = match &place {
                None => Some(ops::Affine::IDENTITY),
                Some(p) if p.changes() => None,
                Some(p) => Some(p.at(0.0)),
            };
            let fixed = !["color", "opacity"].iter().any(|k| animated(&n, k));
            let color = fixed.then(|| painted(id, &n, fmt, 0.0, None)).and_then(Result::ok);
            let textured = texture::on(&n);
            let moves = animates(id, &n);
            let even_odd = ops::text(&n, "fill_rule") == Some("evenodd");
            let changes = geom::outline_changes(&n);
            m.still &= !changes;
            let n = Arc::new(n);
            let outline = match changes {
                true => m.plan.change.entry(i).or_insert_with(|| outline(&n)).clone(),
                false => outline(&n),
            };
            m.canvas.shapes.push(Shape {
                id: id.clone(),
                clock,
                outline,
                place,
                still,
                moves,
                often: false,
                color,
                tint: None,
                even_odd,
                lightable,
                lit: own.map(Box::new),
                node: (color.is_none() || textured).then(|| n.clone()),
                textured,
            });
            m.canvas.shapes.len() as u32 - 1
        }
    }
}

/// The color (linear premultiplied) of the path or text `n` at its own time
/// `t`, faded by its opacity; `tint`: of glyphs with a color of their own.
fn painted(
    id: &str,
    n: &Node,
    fmt: &ultrafast_graph::Format,
    t: f64,
    tint: Option<[f32; 4]>,
) -> Result<[f32; 4], RenderError> {
    let mut v = Vec::with_capacity(5);
    ops::pack(ops::resolve(id, n)?, id, n, fmt, t, None, &mut v)?;
    Ok(match tint {
        None => [v[0], v[1], v[2], v[3]],
        Some(c) => {
            let a = c[3] * v[3];
            [c[0] * a, c[1] * a, c[2] * a, a]
        }
    })
}

/// What a `toon` is here. (The plan never sees one.)
static TOON: ops::OpDef = ops::OpDef {
    name: "toon",
    func: "toon",
    form: Form::Object,
    ports: &["source"],
    params: 0,
};

/// Whether animating param `k` moves something that blurs.
fn moves(def: &ops::OpDef, k: &str) -> bool {
    k != "number" && k != "scramble" && !schema::moves_nothing(def.name, k)
}

/// Whether node `n` itself moves anything as it plays.
fn animates(id: &str, n: &Node) -> bool {
    n.op == TOON.name
        || ops::resolve(id, n).is_ok_and(|def| n.params.iter().any(|(k, p)| p.is_animated() && moves(def, k)))
}

/// The outlines of what was made last, by what they are.
static OUTLINES: Mutex<Option<HashMap<u64, std::sync::Weak<Outline>>>> = Mutex::new(None);

/// Params of a path that say nothing of its outline.
fn paints(k: &str) -> bool {
    geom::paints(k) || k == light::COPY_OF
}

/// Params that place a path rather than outline it.
fn places(n: &Node, k: &str) -> bool {
    !n.params.contains_key(geom::SHAPE) && matches!(k, "position" | "anchor" | "scale" | "rotation")
}

/// The outline of path `n`: the same one for all paths that have it.
fn outline(n: &Arc<Node>) -> Arc<Outline> {
    let of = |n: &'_ Node| -> Vec<(String, Param)> {
        let own = |k: &str| !paints(k) && !places(n, k);
        n.params
            .iter()
            .filter(|(k, _)| own(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    };
    let still = !geom::outline_changes(n);
    let new = || {
        Arc::new(Outline {
            node: n.clone(),
            glyphs: None,
            still,
            hangs: geom::Hanging::of(n),
            stroked: n.params.contains_key("stroke"),
            large: OnceLock::new(),
            kept: Default::default(),
        })
    };
    if !still {
        return new();
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (k, p) in n.params.iter().filter(|(k, _)| !paints(k) && !places(n, k)) {
        k.hash(&mut h);
        match p {
            Param::Text(s) => s.hash(&mut h),
            p => p
                .eval(0.0)
                .unwrap_or_default()
                .iter()
                .for_each(|v| v.to_bits().hash(&mut h)),
        }
    }
    let mut all = OUTLINES.lock().unwrap();
    let all = all.get_or_insert_with(HashMap::new);
    if all.len() > 200_000 {
        all.retain(|_, o| o.strong_count() > 0);
    }
    let known = all.entry(h.finish()).or_default();
    if let Some(o) = known.upgrade()
        && of(&o.node) == of(n)
    {
        return o;
    }
    let o = new();
    *known = Arc::downgrade(&o);
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::carry::Carried;
    use crate::{plan, reach};
    use serde_json::json;
    use ultrafast_graph::Document;

    /// A canvas of many shapes and a few pictures (blurred pairs of shapes, by
    /// their names): `a` in a layer that is open from 1 s to 2 s, `b` in two that
    /// are for a moment each; `c` is masked by `d` from 1 s on, and shows as it is
    /// before.
    fn scene() -> (Flat, Vec<Arc<Canvas>>) {
        let mut nodes = json!({"bg": {"op": "solid"}});
        let mut below = "bg".to_string();
        let mut over = |nodes: &mut serde_json::Value, fg: &str, timing: serde_json::Value| {
            let id = format!("over_{}", nodes.as_object().unwrap().len());
            nodes[&id] = json!({"op": "over", "inputs": {"fg": fg, "bg": below}, "timing": timing});
            below = id;
        };
        let shape = |x: usize| json!({"op": "path", "params": {"d": format!("M{x} 0h9v{}z", 5 + x)}});
        for i in 0..FEWEST {
            nodes[format!("s{i}")] = shape(i);
            over(&mut nodes, &format!("s{i}"), json!({}));
        }
        for (i, name) in ["a", "b", "c", "d"].iter().enumerate() {
            let [low, high, two] = ["low", "high", "two"].map(|k| format!("{name}_{k}"));
            nodes[&low] = shape(200 + i);
            nodes[&high] = shape(220 + i);
            nodes[&two] = json!({"op": "over", "inputs": {"fg": high, "bg": low}});
            nodes[*name] = json!({"op": "blur", "inputs": {"source": two}, "params": {"radius": 3}});
        }
        nodes["cut"] = json!({"op": "mask", "inputs": {"source": "c", "matte": "d"}, "timing": {"in": 1}});
        over(&mut nodes, "a", json!({"in": 1, "out": 2}));
        over(&mut nodes, "b", json!({"in": 0.2, "out": 0.3}));
        over(&mut nodes, "b", json!({"in": 1.5, "out": 1.6}));
        over(&mut nodes, "cut", json!({}));
        let doc = Document::from_json(
            &json!({"version": 1, "output": below, "nodes": nodes, "format": {"width": 320, "height": 180,
                "fps": 30, "duration": 3, "motion_blur": {"samples": 4, "shutter": 0.5}}})
            .to_string(),
        )
        .unwrap();
        let mut flat = doc.flatten().unwrap();
        let canvases = take(&mut flat, &mut geom::Fonts::new(), Path::new("."));
        assert_eq!(canvases.len(), 1);
        (flat, canvases)
    }

    #[test]
    fn a_picture_may_show_while_a_layer_that_has_it_is_open() {
        let (flat, canvases) = scene();
        let of = &flat.doc.nodes[&flat.doc.output].inputs;
        assert_eq!(of.len(), 4);
        for (name, from, to) in [
            ("a", 1.0, 2.0),
            ("b", 0.2, 1.6),
            ("c", f64::NEG_INFINITY, f64::INFINITY),
            ("d", 1.0, f64::INFINITY),
        ] {
            let k = of.values().position(|id| id == name).unwrap();
            let shows = canvases[0].inputs[k].shows;
            let near = |a: f64, b: f64| a == b || (a - b).abs() < 0.01;
            assert!(near(shows.0, from) && near(shows.1, to), "{name}: {shows:?}");
            assert!(shows.0 <= from && shows.1 >= to, "{name}: {shows:?}");
        }
    }

    /// Shapes that change, and their shadow, soft and half as high: canvases that
    /// show the same outlines cut them once.
    #[test]
    fn canvases_share_outlines_that_change() {
        let mut nodes = json!({"none": {"op": "solid", "params": {"color": "#00000000"}}});
        let mut below = "none".to_string();
        for i in 0..FEWEST {
            let (from, to) = (format!("M{i} 0h9v5z"), format!("M{i} 0h9v50z"));
            nodes[format!("s{i}")] = json!({"op": "path", "params": {"d": from, "to": to, "morph": {"expr": "t"}}});
            nodes[format!("o{i}")] = json!({"op": "over", "inputs": {"fg": format!("s{i}"), "bg": below}});
            below = format!("o{i}");
        }
        nodes["lying"] = json!({"op": "transform", "inputs": {"source": below}, "params": {"scale": [1, 0.5]}});
        nodes["shade"] = json!({"op": "blur", "inputs": {"source": "lying"}, "params": {"radius": 3}});
        nodes["all"] = json!({"op": "over", "inputs": {"fg": below, "bg": "shade"}});
        let doc = json!({"version": 1, "output": "all", "nodes": nodes,
            "format": {"width": 320, "height": 180, "fps": 30, "duration": 1, "motion_blur": {"samples": 4, "shutter": 0.5}}});
        let mut flat = Document::from_json(&doc.to_string()).unwrap().flatten().unwrap();
        let canvases = take(&mut flat, &mut geom::Fonts::new(), Path::new("."));
        let [a, b] = &canvases[..] else {
            panic!("{}", canvases.len())
        };
        assert!(a.shapes.len() >= FEWEST && b.shapes.len() >= FEWEST);
        for shape in &a.shapes {
            let same = b.shapes.iter().find(|s| s.id == shape.id).unwrap();
            assert!(!shape.outline.still && Arc::ptr_eq(&shape.outline, &same.outline));
        }
    }

    /// Which scenes are canvases of their own in a film of two shots of many shapes
    /// each, `a` for 2 s and `b` for 1 s: of the nodes `finish` adds, `a_shot` and
    /// `b_shot` are what the film shows of them, and `words` lies over it. How many
    /// shapes of `a` each canvas has, how many of `b`, and how many pictures it shows.
    fn film(finish: serde_json::Value) -> Vec<[usize; 3]> {
        let mut nodes = json!({"wall": {"op": "solid", "params": {"color": "#806040"}}});
        for shot in ["a", "b"] {
            let mut below = "wall".to_string();
            for i in 0..FEWEST {
                let [shape, over] = ["shape", "over"].map(|k| format!("{shot}_{k}{i}"));
                nodes[&shape] = json!({"op": "path", "params": {"d": format!("M{i} 0h9v{}z", 5 + i)}});
                nodes[&over] = json!({"op": "over", "inputs": {"fg": shape, "bg": below}});
                below = over;
            }
            nodes[shot] = json!({"op": "group", "inputs": {"source": below}});
        }
        nodes["film"] = json!({"op": "sequence",
            "items": [{"source": "a_shot", "duration": 2}, {"source": "b_shot", "duration": 1}]});
        for (name, node) in finish.as_object().unwrap() {
            nodes[name] = node.clone();
        }
        let out = if nodes.get("words").is_some() { "words" } else { "film" };
        let doc = json!({"version": 1, "output": out, "nodes": nodes,
            "format": {"width": 320, "height": 180, "fps": 30, "duration": 3, "motion_blur": {"samples": 4, "shutter": 0.5}}});
        let doc = Document::from_json(&doc.to_string()).unwrap();
        let mut flat = crate::builtins::with_builtins(&doc).flatten().unwrap();
        let of = |c: &Arc<Canvas>| {
            let from = |shot: &str| c.shapes.iter().filter(|s| s.id.as_str().contains(shot)).count();
            [from("/a_shape"), from("/b_shape"), c.inputs.len()]
        };
        let all = take(&mut flat, &mut geom::Fonts::new(), Path::new("."));
        let mut all: Vec<_> = all.iter().map(of).collect();
        all.sort();
        all
    }

    /// A film whose shots have a glow each: a shot is drawn once, for its glow and for
    /// the film.
    #[test]
    fn a_shot_and_its_glow_are_drawn_once() {
        let whole = FEWEST;
        let bloom = |shot: &str| json!({"op": "bloom", "inputs": {"source": shot}, "params": {"radius": 9}});
        let as_it_is = |shot: &str| json!({"op": "adjust", "inputs": {"source": shot}, "params": {"contrast": 1.1}});
        let word = json!({"op": "path", "params": {"d": "M9 9h40v9z"}, "timing": {"in": 0.5, "out": 1.5}});
        let words = json!({"op": "over", "inputs": {"fg": "word", "bg": "film"}});
        let both = |a: serde_json::Value, b: serde_json::Value| json!({"a_shot": a, "b_shot": b});
        // With nothing over them, and with words.
        let glows = both(bloom("a"), bloom("b"));
        let mut worded = glows.clone();
        worded["word"] = word;
        worded["words"] = words;
        for nodes in [glows, worded] {
            let all = film(nodes);
            let shots: Vec<_> = all.iter().filter(|c| c[0] + c[1] > 0).collect();
            assert_eq!(shots, [&[0, whole, 0], &[whole, 0, 0]], "{all:?}");
        }
        // One without a glow is drawn where it is seen.
        let one = film(both(bloom("a"), as_it_is("b")));
        let shapes: Vec<_> = one.iter().map(|c| [c[0], c[1]]).collect();
        assert_eq!(shapes, [[0, whole], [whole, 0]], "{one:?}");
        // So is one that is blurred for a moment: it is a picture only then.
        let mut moment = both(
            json!({"op": "over", "inputs": {"fg": "a_soft", "bg": "a"}}),
            as_it_is("b"),
        );
        moment["a_soft"] = json!({"op": "blur", "inputs": {"source": "a"}, "params": {"radius": 4},
            "timing": {"in": 0.5, "out": 0.6}});
        let moment = film(moment);
        assert!(moment.iter().any(|c| c[..2] == [whole, whole]), "{moment:?}");
        // And one that lies there smaller than its glow does: that is another picture.
        let mut small = both(bloom("a"), as_it_is("b"));
        small["a_shot"] = json!({"op": "over", "inputs": {"fg": "a_small", "bg": "a_glow"}});
        small["a_small"] = json!({"op": "transform", "inputs": {"source": "a"}, "params": {"scale": 0.5}});
        small["a_glow"] = bloom("a");
        let small = film(small);
        assert!(small.iter().any(|c| c[..2] == [whole, whole]), "{small:?}");
    }

    /// What is known of an outline that was cut for one size is what it is cut
    /// into for another.
    #[test]
    fn an_outline_that_changes_is_the_same_whatever_size_it_was_cut_for_before() {
        let node = |params: serde_json::Value| {
            let n: Node = serde_json::from_value(json!({"op": "path", "params": params})).unwrap();
            Arc::new(n)
        };
        // (A hem over legs, in lines; curves; a stroke; and one so long that its
        // lines are kept exactly from some size on.)
        let legs = |a: f64| json!([0, 0, 70, a, a / 2.0, -a, 0, 0, 20, 10, 0, 1, 90, 1, 0, 10]);
        let hangs = json!({"d": "M-20 -10L20 -10L24 100L-24 100Z",
            "drape": {"keys": [{"t": 0, "v": legs(0.0)}, {"t": 1, "v": legs(1.0)}]}});
        let round = json!({"d": "M0 0Q50 90 100 0T200 0Z", "to": "M0 0Q50 20 100 0T200 9Z", "morph": {"expr": "t"}});
        let line = json!({"d": "M0 0Q50 90 100 0", "to": "M0 0Q50 20 100 0", "morph": {"expr": "t"},
            "stroke": [1, 0, 0, 1], "stroke_width": 3});
        let long = json!({"d": "M0 0L9000 0L0 9000Z", "to": "M0 0L9000 50L0 9000Z", "morph": {"expr": "t"}});
        let fmt: ultrafast_graph::Format =
            serde_json::from_value(json!({"width": 320, "height": 180, "fps": 30, "duration": 1})).unwrap();
        let t = [0.2, 0.3, 0.45];
        for (name, params) in [("hangs", hangs), ("round", round), ("line", line), ("long", long)] {
            let n = node(params);
            let keys = t.map(|t| geom::outline_key(&n, t));
            assert!(geom::outline_changes(&n) && keys[0] != keys[1], "{name}");
            let id = NodeId::from(name);
            let (known, levels) = (outline(&n), [0, 7, 64, 200, 500, 300, 1]);
            for level in levels {
                let is = known.bent(keys, level, t, &fmt, &id, None).unwrap();
                let alone = outline(&n).bent(keys, level, t, &fmt, &id, None).unwrap();
                assert_eq!((is.alike, is.goes), (alone.alike, alone.goes), "{name} at {level}");
                for (a, b) in is.cuts.iter().zip(&alone.cuts) {
                    let of = |c: &cuts::Cut| format!("{:?} {:?} {}", c.lines, c.size(), c.turned);
                    assert_eq!(of(a), of(b), "{name} at {level}");
                }
            }
            // (One in lines was cut twice at the most: with and without them as
            // they are.)
            let made = known.kept.lock().unwrap().bent.len();
            assert_eq!(made <= 2, name == "hangs" || name == "long", "{name}: {made}");
        }
    }

    /// Many shapes have one outline, each at a size of its own: all these are kept from
    /// one frame to the next, and however many there are, what is still drawn with.
    #[test]
    fn the_sizes_a_crowd_has_of_an_outline_are_kept() {
        // (No other test's: those who have the same one share it.)
        let n = json!({"op": "path", "params": {"d": "M0 0Q50 91.75 100 0T200 0Z"}});
        let n: Node = serde_json::from_value(n).unwrap();
        let of = outline(&Arc::new(n));
        assert!(of.still && Arc::strong_count(&of) == 1);
        let fmt: ultrafast_graph::Format =
            serde_json::from_value(json!({"width": 320, "height": 180, "fps": 30, "duration": 1})).unwrap();
        let cut = |level: i32| of.cut(0, level, 0.0, &fmt, &NodeId::from("one"), None).unwrap();
        let sizes = || of.kept.lock().unwrap().cuts.len();
        let crowd = vec![of.clone(); 60];
        let frame = |f: i32| (0..60).map(|k| cut(60 * f + k).id).collect::<Vec<u64>>();
        // Again and again the same frame: nothing is cut twice.
        let first = frame(0);
        assert_eq!((sizes(), frame(0), frame(0)), (60, first.clone(), first.clone()));
        // Then each at another size, while the first frame's are still drawn.
        let held: Vec<_> = (0..60).map(cut).collect();
        for f in 1..9 {
            assert_ne!(frame(f), first);
        }
        assert!((60..=122).contains(&sizes()) && frame(0) == first, "{}", sizes());
        // Those that were asked for last are there; what nobody draws goes.
        drop(held);
        let last = frame(8);
        assert_eq!(last, frame(8));
        frame(7);
        assert_ne!(frame(0), first);
        // Alone it has as many as one that is zoomed at needs.
        drop(crowd);
        for level in 600..650 {
            cut(level);
        }
        assert!((12..=24).contains(&sizes()), "{}", sizes());
        // One without curves has one cut for them all.
        let n = json!({"op": "path", "params": {"d": "M0 0L50 91.75L100 3Z"}});
        let flat = outline(&Arc::new(serde_json::from_value::<Node>(n).unwrap()));
        let ids = [0, 90, 400].map(|l| flat.cut(0, l, 0.0, &fmt, &NodeId::from("flat"), None).unwrap().id);
        assert!(ids[0] == ids[1] && ids[1] == ids[2] && flat.kept.lock().unwrap().cuts.len() == 1);
    }

    /// Where a picture is read is found for those that may show, the same
    /// whichever frames were before; the others are passed over.
    #[test]
    fn pictures_in_closed_layers_are_passed_over() {
        let (flat, canvases) = scene();
        let plan = plan::compile(&flat.doc, Some(&flat.chains)).unwrap();
        let group = |name: &str| plan.groups.iter().position(|g| plan.nodes[g.root].id == name).unwrap();
        let read = |reads: &mut reach::Reads, t: f64| {
            let when = [t, t - 0.004, t + 0.004];
            let mut moves = crate::moves::Moves::default();
            reads.needs(
                &plan,
                &flat.doc,
                &canvases,
                &mut moves,
                &when,
                t,
                1.0,
                &Carried::default(),
            )
        };
        let mut going = reach::Reads::default();
        for (t, shown) in [
            (0.1, "c"),
            (0.25, "bc"),
            (0.5, "bc"),
            (1.2, "abcd"),
            (1.55, "abcd"),
            (1.8, "acd"),
            (2.5, "cd"),
            (0.1, "c"),
        ] {
            let after = read(&mut going, t);
            let alone = read(&mut reach::Reads::default(), t);
            for name in ["a", "b", "c", "d"] {
                let g = group(name);
                let is = after.larger(g) > 0.0;
                assert_eq!(is, shown.contains(name), "{name} at {t}");
                assert_eq!(after.needs[g].is_some(), is, "{name} at {t}");
                assert_eq!((after.needs[g], after.regions[g]), (alone.needs[g], alone.regions[g]));
            }
        }
    }
}
